//go:build linux

package binstate

import (
	"bytes"
	"context"
	"errors"
	"fmt"
	"hash/crc32"
	"os"

	"github.com/mihai-chiorean/dwellfsm/internal/binstate/format"
)

// This file is the ADR 0011 B.2 generation-publication engine. Slice 3
// introduced the thirteen-step protocol with an in-memory candidate; slice 4
// generalizes the same ordering to a streaming record source so compaction
// can publish under the ADR compaction scratch budget (index + a bounded
// per-identity selection + two record buffers — never a second in-memory
// copy of the whole checkpoint), and splits the engine into a prepare phase
// (steps 1–7) and a publish phase (delta carry + steps 8–13) so the live
// compactor can run the expensive phase without holding the store mutex.
// The publication ordering contract is unchanged.

// publication carries one B.2 generation publication across its two phases.
// prepare (steps 1–7) may run without the store mutex — it touches only
// generation-(g+1) names and reads immutable regions of the old generation —
// while publishLocked (delta carry + steps 8–13) requires it. holdsMu tracks
// whether the caller currently holds the store mutex so health latching
// (which mutates store state) locks exactly once in every phase.
type publication struct {
	s   *Store
	src pubSource

	fromGen uint64
	nextGen uint64
	ckName  string
	walName string

	// capturedWAL/capturedSeq freeze the old-WAL prefix whose logical
	// content the candidate checkpoint covers, and the sequence of the
	// first record after it. Records appended beyond capturedWAL by
	// concurrent Saves during an unlocked prepare are carried into the new
	// WAL by the delta passes (they are immutable once s.walSize covers
	// them: Save advances s.walSize only after the complete framed record
	// is written).
	capturedWAL int64
	capturedSeq uint64

	holdsMu bool

	// Candidate state produced by prepare.
	ckBytes         int64  // exact candidate checkpoint length
	ckCRC           uint32 // CRC-32C over every intended checkpoint byte
	walHeader       []byte // intended empty candidate WAL content
	expectedCurrent []byte
	newIndex        *format.Index

	// Delta carry state.
	candWAL         *os.File // candidate WAL, reopened for delta appends
	deltaSrcOff     int64    // next old-WAL offset to copy
	deltaSrcSeq     uint64   // next expected old-WAL record sequence
	candWALOff      int64    // append offset in the candidate WAL
	candNextSeq     uint64   // next candidate WAL record sequence
	deltaCRC        uint32   // CRC-32C over every appended delta byte
	deltaCount      uint64
	deltaSuperseded uint64

	frameBuf []byte // reusable record-framing buffer (one of the two budgeted record buffers)
	readBuf  []byte // reusable source-record read buffer (the other)
}

// latch runs fn with the store mutex held, locking only when this phase does
// not already hold it.
func (p *publication) latch(fn func()) {
	if p.holdsMu {
		fn()
		return
	}
	p.s.mu.Lock()
	fn()
	p.s.mu.Unlock()
}

// maintenance latches sticky pre-publication maintenance health and returns
// the cause. The old generation stays authoritative and ACTIVE (ADR 0011
// B.1 maintenance table).
func (p *publication) maintenance(op, file string, err error) error {
	p.latch(func() {
		p.s.maintenanceLocked(Diagnostic{Code: "maintenance", Op: "promote:" + op, File: file, Offset: -1}, err.Error())
	})
	return fmt.Errorf("binstate: publication %s: %w", op, err)
}

// poison poisons the store and returns the cause joined with
// ErrNeedsRecovery.
func (p *publication) poison(op, file string, err error) error {
	p.latch(func() {
		p.s.poisonLocked(Diagnostic{Code: "publish", Op: "promote:" + op, File: file, Offset: -1}, err.Error())
	})
	return errors.Join(fmt.Errorf("binstate: publication %s: %w", op, err), ErrNeedsRecovery)
}

// promoteLocked publishes generation s.generation+1 containing exactly recs
// through the ADR 0011 B.2 thirteen-step protocol. The caller holds the
// store mutex (or is the constructor before the store is shared). recs are
// written in digest order (full identity for collisions) with fresh
// contiguous sequences 1..N; old sequence bytes are never copied.
//
// Failure classes follow the B.1 maintenance table exactly:
//   - operational faults through step 8 leave the old generation
//     authoritative and ACTIVE with sticky maintenance health;
//   - a fully observed candidate read-back contradiction (step 7) preserves
//     old authority, creates no manifest, but atomically poisons the store;
//   - a CURRENT rename/publication-directory-sync fault leaves authority
//     uncertain and poisons;
//   - after the durable publication boundary (step 10), a descriptor
//     reopen fault poisons with the new generation authoritative, while
//     cleanup faults (steps 12–13) latch separate sticky cleanup health and
//     cannot roll publication back.
func (s *Store) promoteLocked(recs []checkpointRecord) error {
	src, err := newSliceSource(recs)
	if err != nil {
		return err
	}
	return s.publishSourceLocked(src)
}

// publishSourceLocked runs one complete publication from src with the store
// mutex held throughout (creation and the publication-engine tests; the live
// compactor instead phases the same engine around the mutex).
func (s *Store) publishSourceLocked(src pubSource) error {
	if err := s.gateLocked(); err != nil {
		return err
	}
	p := &publication{
		s:           s,
		src:         src,
		holdsMu:     true,
		capturedWAL: s.walSize,
		capturedSeq: s.nextSeq,
	}
	if err := p.begin(); err != nil {
		return err
	}
	if err := p.prepare(); err != nil {
		return err
	}
	return p.publishLocked(context.Background())
}

// begin resolves the target generation and preflights the source against the
// configured bounds (ADR 0011 flow C: "preflight configured scratch/disk
// estimates" before compaction starts). It reads store fields that only a
// publication mutates, so an unlocked caller is safe once it holds the
// single-publication guard.
func (p *publication) begin() error {
	s := p.s
	if s.generation == maxUint64 {
		return fmt.Errorf("%w: generation %d cannot advance", ErrGenerationExhausted, s.generation)
	}
	p.fromGen = s.generation
	p.nextGen = s.generation + 1
	p.ckName = checkpointFileName(p.nextGen)
	p.walName = walFileName(p.nextGen)

	// Disk preflight: the exact candidate checkpoint size is known up front
	// (header + framed records + footer) and must respect the combined
	// store byte bound before any file is created.
	candidate := int64(format.ContainerHeaderSize) + p.src.frameBytes() + int64(format.CheckpointFooterSize)
	if candidate > maxStoreBytes {
		return fmt.Errorf("%w: candidate checkpoint would be %d bytes; store byte limit is %d",
			format.ErrLimit, candidate, maxStoreBytes)
	}
	if err := p.src.preflight(s.lim); err != nil {
		return err
	}
	return nil
}

// prepare runs steps 1–7: revalidation, orphan reclamation, streaming
// candidate checkpoint write, candidate WAL creation, the candidate
// directory sync, and the full read-back verification. It touches only
// generation-(g+1) names and immutable old-generation bytes, so the live
// compactor runs it without the store mutex.
func (p *publication) prepare() error {
	s := p.s

	// Step 1: revalidate that CURRENT (or, for creation, its absence) still
	// selects exactly the manifest and data-file identities this open (or
	// the last publication) verified. A transient allowlisted read fault is
	// pre-publication maintenance (old authority stays ACTIVE, B.1); an
	// observed contradiction under the held exclusive lock means the
	// namespace this open verified no longer exists: poison.
	s.hook("promote:revalidate-current")
	if err := s.revalidateCurrent(p.fromGen); err != nil {
		if isTransientRead(err) {
			return p.maintenance("revalidate", "CURRENT", err)
		}
		return p.poison("revalidate", "CURRENT", err)
	}

	// Step 2: reclaim any unreferenced generation-(g+1) final names under
	// the A.1 identity protocol, then make their absence durable before any
	// replacement is created.
	reclaimed := false
	for _, name := range []string{p.ckName, p.walName} {
		did, err := s.reclaimOrphan(name)
		if err != nil {
			return p.maintenance("reclaim", name, err)
		}
		reclaimed = reclaimed || did
	}
	if reclaimed {
		s.hook("promote:reclaim-dirsync")
		if err := s.fs.SyncDir(s.dir); err != nil {
			return p.maintenance("reclaim-dirsync", "", wrapSync("store directory", err))
		}
	}

	// Steps 3–4: exclusively create a random same-directory temp
	// checkpoint, stream header/records/footer into it, sync, close, and
	// rename it to the final checkpoint-(g+1) name.
	if err := p.writeCandidateCheckpoint(); err != nil {
		return err
	}

	// Step 5: create the final wal-(g+1) with first sequence N+1; sync and
	// close.
	walFirstSeq := uint64(p.src.count()) + 1
	walHeader, err := s.buildWALHeaderBytes(p.nextGen, walFirstSeq)
	if err != nil {
		return err
	}
	p.walHeader = walHeader
	s.hook("promote:create-wal")
	wf, err := s.fs.CreateExclusive(s.dir, p.walName)
	if err != nil {
		return p.maintenance("create-wal", p.walName, err)
	}
	if err := s.writeSyncClose(wf, walHeader, "wal", "promote:write-wal-header", "promote:sync-wal", "promote:close-wal"); err != nil {
		return p.maintenance("write-wal", p.walName, err)
	}

	// Step 6: sync the directory, proving both finalized data-file entries
	// before a manifest can name them.
	s.hook("promote:dirsync-candidates")
	if err := s.fs.SyncDir(s.dir); err != nil {
		return p.maintenance("dirsync-candidates", "", wrapSync("store directory", err))
	}

	// The manifest bytes the publication intends: generation g+1 and the
	// verified exact checkpoint length.
	expectedCurrent, err := format.AppendCurrent(nil, format.Current{
		Generation:       p.nextGen,
		CheckpointBytes:  uint64(p.ckBytes),
		WALFirstSequence: walFirstSeq,
	})
	if err != nil {
		return err
	}
	p.expectedCurrent = expectedCurrent

	// Step 7: read both finalized candidates back to exact EOF and verify
	// everything before any manifest exists.
	s.hook("promote:readback")
	if err := p.verifyCandidates(); err != nil {
		if isTransientRead(err) {
			return p.maintenance("readback", p.ckName, err)
		}
		return p.poison("readback", p.ckName, err)
	}
	p.candWALOff = int64(len(walHeader))
	p.candNextSeq = walFirstSeq
	p.deltaSrcOff = p.capturedWAL
	p.deltaSrcSeq = p.capturedSeq
	return nil
}

// writeCandidateCheckpoint streams the candidate checkpoint into a random
// exclusive temp name — header, records in source order with fresh
// contiguous sequences 1..N, footer with the whole-file CRC — syncs, closes,
// and renames it to the final checkpoint-(g+1) name (steps 3–4). Memory
// stays within the compaction scratch budget: one framing buffer plus the
// source's own read buffer; the whole file is never assembled in memory.
// Each selected payload is delivered re-verified by the source; a source
// contradiction here poisons (the mandatory scrub already proved these
// bytes, so a contradiction means they changed under the exclusive lock),
// while destination faults stay pre-publication maintenance.
func (p *publication) writeCandidateCheckpoint() error {
	s := p.s
	tmp := ".tmp-checkpoint-" + randomNonce()
	s.hook("promote:create-tmp-checkpoint")
	f, err := s.fs.CreateExclusive(s.dir, tmp)
	if err != nil {
		return p.maintenance("create-tmp-checkpoint", tmp, err)
	}
	closeOnFault := func() { _ = f.Close() }

	count := uint64(p.src.count())
	firstSeq := uint64(1)
	if count == 0 {
		firstSeq = 0
	}
	now := s.clock().UTC()
	header, err := format.AppendContainerHeader(p.frameBuf[:0], format.ContainerHeader{
		Kind:          format.ContainerCheckpoint,
		Generation:    p.nextGen,
		CreatedSec:    now.Unix(),
		CreatedNanos:  uint32(now.Nanosecond()),
		RecordCount:   count,
		FirstSequence: firstSeq,
	})
	if err != nil {
		closeOnFault()
		return err
	}

	var off int64
	var contentCRC uint32
	write := func(b []byte) error {
		s.hook("promote:write-tmp-checkpoint")
		if err := s.fs.WriteAt(f, b, off); err != nil {
			return &destFault{err: fmt.Errorf("write checkpoint at offset %d: %w", off, err)}
		}
		contentCRC = crc32.Update(contentCRC, castagnoli, b)
		off += int64(len(b))
		return nil
	}
	if err := write(header); err != nil {
		closeOnFault()
		return p.maintenance("write-tmp-checkpoint", tmp, err)
	}
	p.frameBuf = header[:0]

	// The new generation's index is built while writing: the compaction
	// source hands back its scrub index for in-place entry retargeting
	// (no second full index — the ADR compaction scratch budget), while
	// the in-memory source gets a fresh one.
	newIndex := p.src.reuseIndex()
	if newIndex == nil {
		fresh, err := format.NewIndex(s.lim)
		if err != nil {
			closeOnFault()
			return err
		}
		newIndex = fresh
	}
	p.newIndex = newIndex

	seq := uint64(0)
	var prevDigest [16]byte
	iterErr := p.src.records(func(id format.Identity, digest [16]byte, payload []byte) error {
		seq++
		if seq > 1 && bytes.Compare(prevDigest[:], digest[:]) > 0 {
			return &srcFault{err: fmt.Errorf("%w: publication source yielded digests out of order", format.ErrCorrupt)}
		}
		prevDigest = digest
		frame, err := format.AppendRecord(p.frameBuf[:0], seq, digest, payload, s.lim)
		p.frameBuf = frame[:0]
		if err != nil {
			return &srcFault{err: err}
		}
		recOff := off
		if err := write(frame); err != nil {
			return err
		}
		var keyBuf [format.MaxFramedKeyBytes]byte
		entry := format.IndexEntry{Offset: recOff, Length: uint32(len(frame)), Sequence: seq}
		if err := newIndex.Insert(digest, id.AppendFramedKey(keyBuf[:0]), entry); err != nil {
			return &srcFault{err: err}
		}
		return nil
	})
	if iterErr != nil {
		closeOnFault()
		var dst *destFault
		var src *srcFault
		switch {
		case errors.As(iterErr, &dst):
			return p.maintenance("write-tmp-checkpoint", tmp, iterErr)
		case errors.As(iterErr, &src):
			if src.transient {
				return p.maintenance("source-read", tmp, iterErr)
			}
			return p.poison("source-read", tmp, iterErr)
		default:
			return p.maintenance("write-tmp-checkpoint", tmp, iterErr)
		}
	}
	footer, err := format.AppendCheckpointFooter(p.frameBuf[:0], format.CheckpointFooter{
		Generation:  p.nextGen,
		RecordCount: count,
		FileCRC:     contentCRC,
	})
	if err != nil {
		closeOnFault()
		return err
	}
	if err := write(footer); err != nil {
		closeOnFault()
		return p.maintenance("write-tmp-checkpoint", tmp, err)
	}
	p.frameBuf = footer[:0]
	p.ckBytes = off
	p.ckCRC = contentCRC

	s.hook("promote:sync-tmp-checkpoint")
	if err := s.fs.SyncFile(f); err != nil {
		closeOnFault()
		return p.maintenance("write-tmp-checkpoint", tmp, wrapSync("checkpoint", err))
	}
	s.hook("promote:close-tmp-checkpoint")
	if err := s.fs.CloseFile(f); err != nil {
		return p.maintenance("write-tmp-checkpoint", tmp, fmt.Errorf("close checkpoint: %w", err))
	}

	// Step 4: rename the temp to the final checkpoint-(g+1) name.
	s.hook("promote:rename-checkpoint")
	if err := s.fs.Rename(s.dir, tmp, p.ckName); err != nil {
		return p.maintenance("rename-checkpoint", p.ckName, fmt.Errorf("rename %s: %w", tmp, err))
	}
	return nil
}

// verifyCandidates reads both finalized generation-(g+1) files back to exact
// EOF and verifies them before any manifest is created (step 7, ADR 0011
// B.2): exact lengths; a sequential whole-file CRC pass over the checkpoint
// against the CRC of the intended bytes plus byte equality for the small
// WAL; and an independent scanStore pass verifying container headers, the
// checkpoint footer/file CRC, and every record's framing/CRC/contiguous
// sequence/canonical state/digest/full identity. The candidate's complete
// ordered logical identity set is proven against the preflighted source by
// a strictly-per-position framed-key comparison during that scan — the scan
// runs index-free (SkipIndex), so the read-back allocates no second index
// and the compaction scratch stays at the retargeted source index plus the
// bounded selection and record buffers. Verification descriptors are closed
// before returning — and therefore before manifest creation.
func (p *publication) verifyCandidates() error {
	s := p.s
	// The framing buffer is idle during the read-back (the candidate is
	// finalized; the delta carry re-grows it on demand): release it so the
	// scanner's own record scratch takes its slot in the two-record-buffer
	// scratch budget instead of adding a third resident record buffer.
	p.frameBuf = nil
	ckFile, ckSize, err := openWritableDataFile(s.fs, s.dir, p.ckName)
	if err != nil {
		return err
	}
	walFile, walSize, err := openWritableDataFile(s.fs, s.dir, p.walName)
	if err != nil {
		_ = ckFile.Close()
		return err
	}
	closeBoth := func() {
		_ = ckFile.Close()
		_ = walFile.Close()
	}

	err = func() error {
		if ckSize != p.ckBytes {
			return fmt.Errorf("%w: finalized checkpoint is %d bytes, wrote %d",
				format.ErrCorrupt, ckSize, p.ckBytes)
		}
		if walSize != int64(len(p.walHeader)) {
			return fmt.Errorf("%w: finalized WAL is %d bytes, wrote %d",
				format.ErrCorrupt, walSize, len(p.walHeader))
		}
		gotCRC, err := fileCRC32C(ckFile, ckSize, &p.readBuf)
		if err != nil {
			return err
		}
		if gotCRC != p.ckCRC {
			return fmt.Errorf("%w: finalized checkpoint bytes differ from the intended candidate content (crc 0x%08x, wrote 0x%08x)",
				format.ErrCorrupt, gotCRC, p.ckCRC)
		}
		gotWAL := make([]byte, len(p.walHeader))
		if n, rerr := walFile.ReadAt(gotWAL, 0); n != len(gotWAL) {
			if rerr != nil && isTransientRead(rerr) {
				return fmt.Errorf("binstate: read back %s: %w", p.walName, rerr)
			}
			return fmt.Errorf("%w: read back %s: %d of %d bytes (%v)",
				format.ErrCorrupt, p.walName, n, len(gotWAL), rerr)
		}
		if !bytes.Equal(gotWAL, p.walHeader) {
			return fmt.Errorf("%w: finalized %s bytes differ from the verified candidate content",
				format.ErrCorrupt, p.walName)
		}
		count := uint64(p.src.count())
		res, err := scanStore(
			p.expectedCurrent,
			fileSource{f: ckFile, size: ckSize},
			fileSource{f: walFile, size: walSize},
			scanConfig{
				Limits:    s.lim,
				Mode:      format.ModeWritable,
				SkipIndex: true,
				OnRecord: func(pos uint64, snap *format.Snapshot, framedKey []byte) error {
					if pos >= count {
						return fmt.Errorf("%w: candidate carries record position %d beyond the %d selected",
							format.ErrCorrupt, pos, count)
					}
					_, wantKey := p.src.keyAt(int(pos))
					if !bytes.Equal(framedKey, wantKey) {
						return fmt.Errorf("%w: candidate record at position %d carries a different identity than the selection",
							format.ErrCorrupt, pos)
					}
					_ = snap
					return nil
				},
			},
		)
		if err != nil {
			return err
		}
		if res.Disposition != OpenClean || res.WALRecords != 0 {
			return fmt.Errorf("%w: candidate scan disposition %s with %d WAL records; want clean and empty",
				format.ErrCorrupt, res.Disposition, res.WALRecords)
		}
		// Positions are unique and ordered, so full coverage of [0,count)
		// plus the per-position equality above IS the complete ordered
		// logical identity set.
		if res.CheckpointRecords != count {
			return fmt.Errorf("%w: candidate holds %d records, source selected %d",
				format.ErrCorrupt, res.CheckpointRecords, count)
		}
		return nil
	}()
	closeBoth()
	return err
}

// fileCRC32C computes the CRC-32C of exactly size bytes of f read
// sequentially through pread, reusing *buf across calls.
func fileCRC32C(f *os.File, size int64, buf *[]byte) (uint32, error) {
	const chunk = 1 << 20
	if cap(*buf) < chunk {
		*buf = make([]byte, chunk)
	}
	b := (*buf)[:chunk]
	var crc uint32
	for off := int64(0); off < size; {
		n := chunk
		if remaining := size - off; remaining < chunk {
			n = int(remaining)
		}
		got, err := f.ReadAt(b[:n], off)
		if got != n {
			if err != nil && isTransientRead(err) {
				return 0, fmt.Errorf("binstate: read back %s at offset %d: %w", f.Name(), off, err)
			}
			return 0, fmt.Errorf("%w: read back %s: %d of %d bytes at offset %d (%v)",
				format.ErrCorrupt, f.Name(), got, n, off, err)
		}
		crc = crc32.Update(crc, castagnoli, b[:n])
		off += int64(n)
	}
	return crc, nil
}

// copyDelta copies complete old-WAL records in [p.deltaSrcOff, hi) into the
// candidate WAL with fresh candidate sequences, re-verifying every frame
// against the same rules the open scan enforces before its payload is
// copied, and upserting each identity into the candidate index. hi must be
// a boundary s.walSize has covered: records below it are complete and
// immutable. Destination faults return *destFault, source contradictions
// *srcFault; both leave classification to the caller.
func (p *publication) copyDelta(hi int64) error {
	s := p.s
	if p.deltaSrcOff >= hi {
		return nil
	}
	if p.candWAL == nil {
		f, size, err := s.fs.OpenRW(s.dir, p.walName)
		if err != nil {
			return &destFault{err: fmt.Errorf("reopen candidate wal for delta: %w", err)}
		}
		if size != p.candWALOff {
			_ = f.Close()
			return &destFault{err: fmt.Errorf("%w: candidate wal is %d bytes, expected %d",
				format.ErrCorrupt, size, p.candWALOff)}
		}
		p.candWAL = f
	}
	for p.deltaSrcOff < hi {
		if p.deltaSrcSeq == 0 {
			return &srcFault{err: fmt.Errorf("%w: old WAL grew past an exhausted sequence", format.ErrSequence)}
		}
		var hdrBuf [format.RecordHeaderSize]byte
		if err := preadExact(s.wal, hdrBuf[:], p.deltaSrcOff, "wal"); err != nil {
			return err
		}
		rh, err := format.DecodeRecordHeader(hdrBuf[:], s.lim)
		if err != nil {
			return &srcFault{err: fmt.Errorf("wal record at offset %d: %w", p.deltaSrcOff, err)}
		}
		if rh.Sequence != p.deltaSrcSeq {
			return &srcFault{err: fmt.Errorf("%w: wal record at offset %d has sequence %d, want contiguous %d",
				format.ErrSequence, p.deltaSrcOff, rh.Sequence, p.deltaSrcSeq)}
		}
		frameLen := int64(format.RecordHeaderSize) + int64(rh.PayloadLength) + int64(format.RecordTrailerSize)
		if p.deltaSrcOff+frameLen > hi {
			return &srcFault{err: fmt.Errorf("%w: wal record at offset %d overruns the committed append boundary %d",
				format.ErrCorrupt, p.deltaSrcOff, hi)}
		}
		if cap(p.readBuf) < int(frameLen) {
			p.readBuf = make([]byte, frameLen)
		}
		frame := p.readBuf[:frameLen]
		if err := preadExact(s.wal, frame, p.deltaSrcOff, "wal"); err != nil {
			return err
		}
		payload := frame[format.RecordHeaderSize : format.RecordHeaderSize+int(rh.PayloadLength)]
		if err := format.VerifyRecordPayload(rh, payload); err != nil {
			return &srcFault{err: fmt.Errorf("wal record at offset %d: %w", p.deltaSrcOff, err)}
		}
		if err := format.VerifyRecordTrailer(rh, frame[frameLen-int64(format.RecordTrailerSize):]); err != nil {
			return &srcFault{err: fmt.Errorf("wal record at offset %d: %w", p.deltaSrcOff, err)}
		}
		snap, err := format.DecodeState(payload, format.DecodeStateOptions{Limits: s.lim, Mode: format.ModeWritable})
		if err != nil {
			return &srcFault{err: fmt.Errorf("wal record at offset %d: %w", p.deltaSrcOff, err)}
		}
		if err := format.VerifyRecordIdentity(rh, snap.Identity); err != nil {
			return &srcFault{err: fmt.Errorf("wal record at offset %d: %w", p.deltaSrcOff, err)}
		}

		if p.candNextSeq == 0 {
			return &srcFault{err: fmt.Errorf("%w: candidate WAL sequence exhausted during delta carry", format.ErrSequence)}
		}
		newFrame, err := format.AppendRecord(p.frameBuf[:0], p.candNextSeq, rh.KeyDigest, payload, s.lim)
		p.frameBuf = newFrame[:0]
		if err != nil {
			return &srcFault{err: err}
		}
		s.hook("promote:delta-write")
		if err := s.fs.WriteAt(p.candWAL, newFrame, p.candWALOff); err != nil {
			return &destFault{err: fmt.Errorf("delta append at candidate offset %d: %w", p.candWALOff, err)}
		}
		var keyBuf [format.MaxFramedKeyBytes]byte
		framedKey := snap.Identity.AppendFramedKey(keyBuf[:0])
		if prev, ok := p.newIndex.Lookup(rh.KeyDigest, framedKey); ok && prev.Sequence > uint64(p.src.count()) {
			p.deltaSuperseded++
		}
		if err := p.newIndex.Insert(rh.KeyDigest, framedKey, format.IndexEntry{
			Offset:   p.candWALOff,
			Length:   uint32(frameLen),
			Sequence: p.candNextSeq,
		}); err != nil {
			return &srcFault{err: err}
		}
		p.deltaCRC = crc32.Update(p.deltaCRC, castagnoli, newFrame)
		p.candWALOff += int64(len(newFrame))
		p.deltaCount++
		p.deltaSrcOff += frameLen
		if p.deltaSrcSeq == maxUint64 {
			p.deltaSrcSeq = 0
		} else {
			p.deltaSrcSeq++
		}
		if p.candNextSeq == maxUint64 {
			p.candNextSeq = 0
		} else {
			p.candNextSeq++
		}
	}
	return nil
}

// preadExact reads exactly len(b) bytes at off from the old WAL's immutable
// committed region; a shortage there is a stored-byte contradiction.
func preadExact(f *os.File, b []byte, off int64, name string) error {
	n, err := f.ReadAt(b, off)
	if n == len(b) {
		return nil
	}
	if err != nil && isTransientRead(err) {
		return &srcFault{transient: true, err: fmt.Errorf("binstate: %s: read %d bytes at offset %d: %w", name, len(b), off, err)}
	}
	return &srcFault{err: fmt.Errorf("%w: %s: read %d of %d bytes at offset %d (%v)",
		format.ErrCorrupt, name, n, len(b), off, err)}
}

// classifyDelta maps a copyDelta error onto the B.1 failure classes.
func (p *publication) classifyDelta(err error) error {
	var dst *destFault
	var src *srcFault
	switch {
	case errors.As(err, &dst):
		return p.maintenance("delta-copy", p.walName, err)
	case errors.As(err, &src) && src.transient:
		return p.maintenance("delta-copy", p.walName, err)
	case errors.As(err, &src):
		return p.poison("delta-copy", p.walName, err)
	default:
		return p.maintenance("delta-copy", p.walName, err)
	}
}

// publishLocked runs the delta carry and steps 8–13. The caller holds the
// store mutex; p.holdsMu must already be true.
func (p *publication) publishLocked(ctx context.Context) error {
	s := p.s
	_ = ctx
	if s.state != storeActive {
		// The store was poisoned or closed while this publication was in
		// its unlocked phase: abandon the candidates as orphan findings.
		p.abortDelta()
		if s.state == storeClosed {
			return ErrClosed
		}
		return ErrNeedsRecovery
	}

	// Delta carry: append every record a concurrent Save committed past the
	// captured boundary into the candidate WAL, then make the appended
	// bytes durable and prove them by read-back before any manifest exists.
	// For a fully locked publication the region is empty by construction.
	if err := p.copyDelta(s.walSize); err != nil {
		p.abortDelta()
		return p.classifyDelta(err)
	}
	if p.deltaCount > 0 {
		s.hook("promote:delta-sync")
		if err := s.fs.SyncFile(p.candWAL); err != nil {
			p.abortDelta()
			return p.maintenance("delta-sync", p.walName, wrapSync("candidate wal", err))
		}
		s.hook("promote:delta-readback")
		deltaLen := p.candWALOff - int64(len(p.walHeader))
		crc, err := regionCRC32C(p.candWAL, int64(len(p.walHeader)), deltaLen, &p.readBuf)
		if err != nil {
			p.abortDelta()
			if isTransientRead(err) {
				return p.maintenance("delta-readback", p.walName, err)
			}
			return p.poison("delta-readback", p.walName, err)
		}
		if crc != p.deltaCRC {
			p.abortDelta()
			return p.poison("delta-readback", p.walName, fmt.Errorf(
				"%w: candidate wal delta bytes differ from the intended content (crc 0x%08x, wrote 0x%08x)",
				format.ErrCorrupt, crc, p.deltaCRC,
			))
		}
	}
	if p.candWAL != nil {
		if err := s.fs.CloseFile(p.candWAL); err != nil {
			p.candWAL = nil
			return p.maintenance("delta-close", p.walName, fmt.Errorf("close candidate wal: %w", err))
		}
		p.candWAL = nil
	}

	// Final pre-manifest candidate check: both finalized files must sit at
	// exactly the verified byte lengths. The delta carry moved the WAL's
	// EOF past what step 7 proved, so the exact-EOF obligation is re-proven
	// here — a longer or shorter candidate is a fully observed
	// contradiction that must be caught BEFORE any manifest exists, with
	// old authority retained (ADR 0011 B.1 row 4), never discovered by the
	// post-publication reopen.
	s.hook("promote:premanifest-stat")
	for _, cand := range []struct {
		name string
		want int64
	}{{p.ckName, p.ckBytes}, {p.walName, p.candWALOff}} {
		f, size, err := openWritableDataFile(s.fs, s.dir, cand.name)
		if err != nil {
			if isTransientRead(err) {
				return p.maintenance("premanifest-stat", cand.name, err)
			}
			return p.poison("premanifest-stat", cand.name, err)
		}
		_ = f.Close()
		if size != cand.want {
			return p.poison("premanifest-stat", cand.name, fmt.Errorf(
				"%w: finalized candidate %s is %d bytes at manifest time, verified %d",
				format.ErrCorrupt, cand.name, size, cand.want,
			))
		}
	}

	// Step 8: exclusively create, write, sync, and close a random temp
	// manifest naming generation g+1 and the verified exact lengths.
	tmpCur := ".tmp-current-" + randomNonce()
	if err := s.writeTempFileVia(p, tmpCur, p.expectedCurrent, "current"); err != nil {
		return err
	}

	// Step 9: rename the temp manifest to CURRENT. From the moment this
	// rename is attempted, authority is uncertain until the publication
	// directory sync proves it.
	s.hook("promote:rename-current")
	if err := s.fs.Rename(s.dir, tmpCur, "CURRENT"); err != nil {
		return p.poison("rename-current", "CURRENT",
			fmt.Errorf("rename %s to CURRENT (authority uncertain): %w", tmpCur, err))
	}

	// Step 10: sync the directory — the publication boundary.
	s.hook("promote:dirsync-publication")
	if err := s.fs.SyncDir(s.dir); err != nil {
		return p.poison("dirsync-publication", "CURRENT",
			fmt.Errorf("publication directory sync (authority uncertain): %w", wrapSync("store directory", err)))
	}

	// Step 11: reopen the new generation's descriptors and retarget the
	// live object. The new generation is authoritative from step 10; a
	// failure here poisons and reopen must select the new generation.
	s.hook("promote:reopen")
	newCk, ckSize, err := openWritableDataFile(s.fs, s.dir, p.ckName)
	if err != nil {
		return p.poison("reopen", p.ckName, err)
	}
	newWAL, walSize, err := openWritableDataFile(s.fs, s.dir, p.walName)
	if err != nil {
		_ = newCk.Close()
		return p.poison("reopen", p.walName, err)
	}
	if ckSize != p.ckBytes || walSize != p.candWALOff {
		_ = newCk.Close()
		_ = newWAL.Close()
		return p.poison("reopen", p.ckName, fmt.Errorf(
			"%w: reopened candidate sizes (%d,%d) contradict verified (%d,%d)",
			format.ErrCorrupt, ckSize, walSize, p.ckBytes, p.candWALOff,
		))
	}
	newCkID, err := fileIdent(newCk)
	if err != nil {
		_ = newCk.Close()
		_ = newWAL.Close()
		return p.poison("reopen", p.ckName, err)
	}
	newWALID, err := fileIdent(newWAL)
	if err != nil {
		_ = newCk.Close()
		_ = newWAL.Close()
		return p.poison("reopen", p.walName, err)
	}
	oldCk, oldWAL := s.checkpoint, s.wal
	oldGenExisted := p.fromGen > 0
	s.checkpoint, s.wal = newCk, newWAL
	s.generation = p.nextGen
	s.index = p.newIndex
	s.ckRecords = uint64(p.src.count())
	s.nextSeq = p.candNextSeq
	s.walSize = p.candWALOff
	s.walRecords = p.deltaCount
	s.superseded = p.deltaSuperseded
	s.currentBytes = append(s.currentBytes[:0], p.expectedCurrent...)
	s.ckID, s.walID = newCkID, newWALID
	// Durable publication and live switch complete: pre-publication
	// maintenance is cleared and the automatic-retry holdoff resets
	// (ADR 0011 B.1).
	s.autoHoldoff = 0
	s.clearMaintenanceLocked()
	for _, f := range []*os.File{oldCk, oldWAL} {
		if f != nil {
			if err := f.Close(); err != nil {
				s.cleanupLocked(Diagnostic{Code: "cleanup", Op: "close-old", File: "", Offset: -1}, err.Error())
			}
		}
	}

	// Steps 12–13: remove the old generation's files and make the removals
	// durable. Failures here are separate sticky cleanup health and cannot
	// roll publication back.
	if oldGenExisted {
		for _, old := range []struct{ label, name string }{
			{"promote:unlink-old-checkpoint", checkpointFileName(p.fromGen)},
			{"promote:unlink-old-wal", walFileName(p.fromGen)},
		} {
			s.hook(old.label)
			if err := s.unlinkChecked(old.name); err != nil {
				s.cleanupLocked(Diagnostic{Code: "cleanup", Op: "unlink-old", File: old.name, Offset: -1}, err.Error())
				continue
			}
		}
		s.hook("promote:dirsync-cleanup")
		if err := s.fs.SyncDir(s.dir); err != nil {
			s.cleanupLocked(Diagnostic{Code: "cleanup", Op: "dirsync-cleanup", File: "", Offset: -1}, err.Error())
		}
	}
	s.hook("promote:done")
	return nil
}

// abortDelta closes the candidate WAL descriptor when a publication is
// abandoned mid-delta; the candidate files remain identity-checked orphan
// findings for the next publication's step-2 reclamation.
func (p *publication) abortDelta() {
	if p.candWAL != nil {
		_ = p.candWAL.Close()
		p.candWAL = nil
	}
}

// regionCRC32C computes the CRC-32C of exactly length bytes of f starting at
// off, read sequentially through pread, reusing *buf.
func regionCRC32C(f *os.File, off, length int64, buf *[]byte) (uint32, error) {
	const chunk = 1 << 20
	if cap(*buf) < chunk {
		*buf = make([]byte, chunk)
	}
	b := (*buf)[:chunk]
	var crc uint32
	end := off + length
	for off < end {
		n := chunk
		if remaining := end - off; remaining < chunk {
			n = int(remaining)
		}
		got, err := f.ReadAt(b[:n], off)
		if got != n {
			if err != nil && isTransientRead(err) {
				return 0, fmt.Errorf("binstate: read back %s at offset %d: %w", f.Name(), off, err)
			}
			return 0, fmt.Errorf("%w: read back %s: %d of %d bytes at offset %d (%v)",
				format.ErrCorrupt, f.Name(), got, n, off, err)
		}
		crc = crc32.Update(crc, castagnoli, b[:n])
		off += int64(n)
	}
	return crc, nil
}

// writeTempFileVia exclusively creates a random temp name and writes, syncs,
// and closes its full content (step 8; step 3 streams instead). Failures are
// pre-publication maintenance; a partial temp file remains an orphan finding
// and is never reused (fresh nonce per attempt).
func (s *Store) writeTempFileVia(p *publication, name string, content []byte, kind string) error {
	s.hook("promote:create-tmp-" + kind)
	f, err := s.fs.CreateExclusive(s.dir, name)
	if err != nil {
		return p.maintenance("create-tmp-"+kind, name, err)
	}
	if err := s.writeSyncClose(f, content, kind,
		"promote:write-tmp-"+kind, "promote:sync-tmp-"+kind, "promote:close-tmp-"+kind); err != nil {
		return p.maintenance("write-tmp-"+kind, name, err)
	}
	return nil
}
