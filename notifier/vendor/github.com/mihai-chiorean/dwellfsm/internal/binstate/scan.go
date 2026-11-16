package binstate

import (
	"fmt"
	"hash/crc32"
	"io"
	"math"

	"github.com/mihai-chiorean/dwellfsm/internal/binstate/format"
)

// maxStoreBytes is the ADR 0011 resource-budget default for the combined
// checkpoint + active WAL byte size, checked from stat sizes before any
// content is read. The hard implementation limit is configurable up to
// MaxInt64 for the writable store (slice 3); the read-only layer holds the
// default.
const maxStoreBytes int64 = 64 << 30

// castagnoli is the CRC-32C table for incremental whole-file checksums;
// format.Checksum is the one-shot equivalent.
var castagnoli = crc32.MakeTable(crc32.Castagnoli)

// source is the byte source the scanner reads: a file or an in-memory
// buffer. *os.File (wrapped with its stat size) and *bytes.Reader both
// satisfy it, which keeps the scanner core filesystem-free and fuzzable.
type source interface {
	io.ReaderAt
	Size() int64
}

// scanConfig parameterizes one store scan. Mode selects the A.5
// unknown-optional-TLV policy: the read-only reader scans in
// format.ModeReadOnly (verify, preserve, expose); the writable store
// (slice 3) scans the same files in format.ModeWritable and therefore
// refuses any record it could not round-trip through Save.
type scanConfig struct {
	Limits format.Limits
	Mode   format.Mode
	// SkipIndex skips building the identity index (scanResult.Index stays
	// nil) — and with it the index-based checkpoint duplicate-identity
	// check. Only the publication candidate read-back sets it (ADR 0011
	// B.2 step 7, under the compaction scratch budget): that caller
	// replaces both with its strictly-per-position OnRecord comparison
	// against the preflighted source selection, whose identities are
	// unique by construction. Every open path builds the index.
	SkipIndex bool
	// OnRecord, when set, observes every verified record in file order
	// (checkpoint records then WAL records) with its zero-based position.
	// The snapshot and scratch-backed framed key are valid only during the
	// call. A returned error aborts the scan.
	OnRecord func(pos uint64, snap *format.Snapshot, framedKey []byte) error
}

// scanResult is the outcome of a successful store scan: the verified
// manifest, the bounded identity index, and the valid-prefix accounting the
// open report exposes.
type scanResult struct {
	Current           format.Current
	Index             *format.Index
	CheckpointRecords uint64
	WALRecords        uint64
	// LastRecord is the sequence of the last valid record in the
	// generation (checkpoint or WAL); zero for an empty store.
	LastRecord uint64
	// ValidWALBytes is the byte length of the WAL's valid prefix.
	// TruncatedBytes is the physically incomplete suffix after it; non-zero
	// means the recoverable torn-tail disposition (never silent).
	ValidWALBytes  int64
	TruncatedBytes int64
	Disposition    OpenDisposition
}

// storeScan carries the per-scan state shared by the checkpoint and WAL
// passes: limits/mode, the index under construction, and reusable scratch so
// the steady-state cost per record is the decoder's owned copies only.
type storeScan struct {
	cfg      scanConfig
	current  format.Current
	index    *format.Index
	scratch  []byte
	keyBuf   []byte
	observed uint64
	res      scanResult
}

// scanStore verifies one complete generation — CURRENT, checkpoint, WAL —
// per the ADR 0011 generation-atomicity contract and builds the identity
// index. It enforces framing, exact EOF, contiguous sequence, checksums,
// canonical state, identity digests, the cross-artifact relationships
// (generation equality, record counts, WALFirstSequence = checkpoint record
// count + 1), and the ordered torn-tail-versus-corruption classification of
// the final WAL suffix. Any error means no usable result.
func scanStore(currentBuf []byte, checkpoint, wal source, cfg scanConfig) (scanResult, error) {
	if err := cfg.Limits.Validate(); err != nil {
		return scanResult{}, err
	}
	if cfg.Mode != format.ModeReadOnly && cfg.Mode != format.ModeWritable {
		return scanResult{}, fmt.Errorf("binstate: scan mode %d is not a valid mode", cfg.Mode)
	}
	cur, err := format.DecodeCurrent(currentBuf)
	if err != nil {
		return scanResult{}, fmt.Errorf("CURRENT: %w", err)
	}

	ckSize, walSize := checkpoint.Size(), wal.Size()
	if ckSize < 0 || walSize < 0 {
		return scanResult{}, fmt.Errorf("%w: negative file size (checkpoint %d, wal %d)",
			format.ErrCorrupt, ckSize, walSize)
	}
	if ckSize > maxStoreBytes || walSize > maxStoreBytes-ckSize {
		return scanResult{}, fmt.Errorf("%w: checkpoint %d + WAL %d bytes exceeds store byte limit %d",
			format.ErrLimit, ckSize, walSize, maxStoreBytes)
	}
	if uint64(ckSize) != cur.CheckpointBytes {
		return scanResult{}, fmt.Errorf("%w: CURRENT declares checkpoint byte length %d, checkpoint file is %d bytes",
			format.ErrCorrupt, cur.CheckpointBytes, ckSize)
	}

	var index *format.Index
	if !cfg.SkipIndex {
		index, err = format.NewIndex(cfg.Limits)
		if err != nil {
			return scanResult{}, err
		}
	}
	sc := &storeScan{
		cfg:     cfg,
		current: cur,
		index:   index,
		res: scanResult{
			Current:     cur,
			Index:       index,
			Disposition: OpenClean,
		},
	}
	if err := sc.scanCheckpoint(checkpoint, ckSize); err != nil {
		return scanResult{}, err
	}
	if err := sc.scanWAL(wal, walSize); err != nil {
		return scanResult{}, err
	}
	return sc.res, nil
}

// fileScanner reads one container sequentially through ReadAt, tracking the
// offset and (when enabled) the running file CRC-32C.
type fileScanner struct {
	src   source
	name  string
	size  int64
	off   int64
	crc   uint32
	crcOn bool
}

func (s *fileScanner) remaining() int64 { return s.size - s.off }

// read fills buf from the current offset or fails. The caller has already
// checked remaining(), so a short read here means the source contradicted
// its stated size (structural corruption), while a non-EOF error is the
// underlying read fault, returned unclassified.
func (s *fileScanner) read(buf []byte) error {
	n, err := s.src.ReadAt(buf, s.off)
	if n == len(buf) {
		if s.crcOn {
			s.crc = crc32.Update(s.crc, castagnoli, buf)
		}
		s.off += int64(n)
		return nil
	}
	if err != nil && err != io.EOF && err != io.ErrUnexpectedEOF {
		return fmt.Errorf("binstate: %s: read at offset %d: %w", s.name, s.off, err)
	}
	return fmt.Errorf("%w: %s: unexpected EOF at offset %d (wanted %d bytes, stated size %d)",
		format.ErrCorrupt, s.name, s.off, len(buf), s.size)
}

// scanCheckpoint verifies the checkpoint byte-exactly: header, exactly
// RecordCount framed records with contiguous sequence 1..N, the footer's
// generation/count/file-CRC agreement, and exact EOF. A checkpoint is never
// torn-tail recoverable: any shortage or trailing byte is corruption.
func (sc *storeScan) scanCheckpoint(src source, size int64) error {
	s := &fileScanner{src: src, name: "checkpoint", size: size, crcOn: true}
	var hdrBuf [format.ContainerHeaderSize]byte
	if s.remaining() < int64(len(hdrBuf)) {
		return fmt.Errorf("%w: checkpoint file is %d bytes; the container header alone is %d",
			format.ErrCorrupt, size, len(hdrBuf))
	}
	if err := s.read(hdrBuf[:]); err != nil {
		return err
	}
	h, err := format.DecodeContainerHeader(hdrBuf[:])
	if err != nil {
		return fmt.Errorf("checkpoint: %w", err)
	}
	if h.Kind != format.ContainerCheckpoint {
		return fmt.Errorf("%w: checkpoint file carries a %s container magic",
			format.ErrCorrupt, h.Kind)
	}
	if h.Generation != sc.current.Generation {
		return fmt.Errorf("%w: checkpoint header generation %d, CURRENT selects %d",
			format.ErrCorrupt, h.Generation, sc.current.Generation)
	}
	if h.RecordCount == math.MaxUint64 {
		return fmt.Errorf("%w: checkpoint record count %d cannot be continued by a WAL sequence",
			format.ErrSequence, h.RecordCount)
	}
	if sc.current.WALFirstSequence != h.RecordCount+1 {
		return fmt.Errorf("%w: CURRENT WAL first sequence %d, checkpoint record count %d requires %d",
			format.ErrCorrupt, sc.current.WALFirstSequence, h.RecordCount, h.RecordCount+1)
	}

	for i := uint64(0); i < h.RecordCount; i++ {
		recOff := s.off
		rh, payload, err := sc.readFrame(s)
		if err != nil {
			return err
		}
		if rh.Sequence != i+1 {
			return fmt.Errorf("%w: checkpoint record at offset %d has sequence %d, want contiguous %d",
				format.ErrSequence, recOff, rh.Sequence, i+1)
		}
		if err := sc.indexRecord(s.name, recOff, rh, payload, true); err != nil {
			return err
		}
	}

	fileCRC := s.crc
	s.crcOn = false
	var footBuf [format.CheckpointFooterSize]byte
	if s.remaining() < int64(len(footBuf)) {
		return fmt.Errorf("%w: checkpoint ends at offset %d without a complete footer",
			format.ErrCorrupt, s.off)
	}
	if err := s.read(footBuf[:]); err != nil {
		return err
	}
	f, err := format.DecodeCheckpointFooter(footBuf[:])
	if err != nil {
		return fmt.Errorf("checkpoint footer: %w", err)
	}
	if f.Generation != h.Generation {
		return fmt.Errorf("%w: checkpoint footer generation %d, header %d",
			format.ErrCorrupt, f.Generation, h.Generation)
	}
	if f.RecordCount != h.RecordCount {
		return fmt.Errorf("%w: checkpoint footer record count %d, header %d",
			format.ErrCorrupt, f.RecordCount, h.RecordCount)
	}
	if f.FileCRC != fileCRC {
		return fmt.Errorf("%w: checkpoint file crc 0x%08x, footer claims 0x%08x",
			format.ErrChecksum, fileCRC, f.FileCRC)
	}
	if s.remaining() != 0 {
		return fmt.Errorf("%w: %d trailing bytes after the checkpoint footer",
			format.ErrCorrupt, s.remaining())
	}
	sc.res.CheckpointRecords = h.RecordCount
	sc.res.LastRecord = h.RecordCount
	return nil
}

// scanWAL verifies the WAL header's cross-artifact relationships and then
// accepts the longest valid prefix of complete records. Classification of
// the final suffix is ordered per ADR 0011 B.3: a complete header is fully
// validated (CRC, limits, kind, sequence contiguity) before payload EOF is
// considered; a complete payload is CRC- and semantically validated before
// trailer EOF is considered. Only a physical EOF inside the final record is
// the recoverable torn tail; every verified contradiction — including a
// complete final frame with a bad checksum — is corruption.
func (sc *storeScan) scanWAL(src source, size int64) error {
	s := &fileScanner{src: src, name: "wal", size: size}
	var hdrBuf [format.ContainerHeaderSize]byte
	// The WAL header is created and synced before CURRENT can name the
	// generation (B.2 publication order), so an incomplete header is
	// corruption, not a torn tail: torn-tail recovery covers only the
	// final record suffix of the growing file.
	if s.remaining() < int64(len(hdrBuf)) {
		return fmt.Errorf("%w: WAL file is %d bytes; the container header alone is %d",
			format.ErrCorrupt, size, len(hdrBuf))
	}
	if err := s.read(hdrBuf[:]); err != nil {
		return err
	}
	h, err := format.DecodeContainerHeader(hdrBuf[:])
	if err != nil {
		return fmt.Errorf("wal: %w", err)
	}
	if h.Kind != format.ContainerWAL {
		return fmt.Errorf("%w: WAL file carries a %s container magic", format.ErrCorrupt, h.Kind)
	}
	if h.Generation != sc.current.Generation {
		return fmt.Errorf("%w: WAL header generation %d, CURRENT selects %d",
			format.ErrCorrupt, h.Generation, sc.current.Generation)
	}
	if h.FirstSequence != sc.current.WALFirstSequence {
		return fmt.Errorf("%w: WAL header first sequence %d, CURRENT declares %d",
			format.ErrCorrupt, h.FirstSequence, sc.current.WALFirstSequence)
	}

	expected := h.FirstSequence
	validEnd := s.off
	for s.remaining() != 0 {
		recOff := s.off
		if s.remaining() < int64(format.RecordHeaderSize) {
			return sc.tornTail(size, validEnd)
		}
		var recHdr [format.RecordHeaderSize]byte
		if err := s.read(recHdr[:]); err != nil {
			return err
		}
		rh, err := format.DecodeRecordHeader(recHdr[:], sc.cfg.Limits)
		if err != nil {
			// The header is physically complete, so its contradiction is
			// corruption even when it is the last bytes of the file.
			return fmt.Errorf("wal record at offset %d: %w", recOff, err)
		}
		if expected == 0 {
			// The previous record's sequence was MaxUint64: nothing can
			// legally follow it within this generation.
			return fmt.Errorf("%w: wal record at offset %d follows sequence %d, which cannot advance",
				format.ErrSequence, recOff, uint64(math.MaxUint64))
		}
		if rh.Sequence != expected {
			return fmt.Errorf("%w: wal record at offset %d has sequence %d, want contiguous %d",
				format.ErrSequence, recOff, rh.Sequence, expected)
		}
		if s.remaining() < int64(rh.PayloadLength) {
			return sc.tornTail(size, validEnd)
		}
		payload := sc.grow(int(rh.PayloadLength))
		if err := s.read(payload); err != nil {
			return err
		}
		if err := format.VerifyRecordPayload(rh, payload); err != nil {
			return fmt.Errorf("wal record at offset %d: %w", recOff, err)
		}
		// Semantic/canonical validation of the complete payload precedes
		// the trailer EOF check (B.3), so a short trailer can never
		// suppress a verified payload contradiction.
		snap, framedKey, err := sc.decodeRecordState(s.name, recOff, rh, payload)
		if err != nil {
			return err
		}
		if s.remaining() < int64(format.RecordTrailerSize) {
			return sc.tornTail(size, validEnd)
		}
		var trailer [format.RecordTrailerSize]byte
		if err := s.read(trailer[:]); err != nil {
			return err
		}
		if err := format.VerifyRecordTrailer(rh, trailer[:]); err != nil {
			return fmt.Errorf("wal record at offset %d: %w", recOff, err)
		}
		// The record is complete and fully verified from here (a torn tail
		// can no longer reclassify it): observe, then index.
		if err := sc.observeRecord(&snap, framedKey); err != nil {
			return err
		}
		if sc.index != nil {
			entry := format.IndexEntry{
				Offset:   recOff,
				Length:   uint32(format.RecordHeaderSize) + rh.PayloadLength + uint32(format.RecordTrailerSize),
				Sequence: rh.Sequence,
			}
			// WAL identity repetition is latest-state upsert semantics:
			// Insert replaces the live entry in place.
			if err := sc.index.Insert(rh.KeyDigest, framedKey, entry); err != nil {
				return fmt.Errorf("wal record at offset %d: %w", recOff, err)
			}
		}
		sc.res.WALRecords++
		sc.res.LastRecord = rh.Sequence
		validEnd = s.off
		expected++ // wraps to 0 after MaxUint64; the guard above refuses a successor
	}
	sc.res.ValidWALBytes = validEnd
	return nil
}

// tornTail records the recoverable valid-prefix disposition: the suffix
// after validEnd is physically incomplete. The read-only layer reports it
// and never truncates; TruncatedBytes counts the ignored suffix.
func (sc *storeScan) tornTail(size, validEnd int64) error {
	sc.res.Disposition = OpenRecoveredTail
	sc.res.ValidWALBytes = validEnd
	sc.res.TruncatedBytes = size - validEnd
	return nil
}

// readFrame reads one complete framed record strictly (checkpoint policy:
// any shortage is corruption, reported by read). It verifies payload CRC and
// trailer; sequence and state validation are the caller's.
func (sc *storeScan) readFrame(s *fileScanner) (format.RecordHeader, []byte, error) {
	recOff := s.off
	var recHdr [format.RecordHeaderSize]byte
	if s.remaining() < int64(len(recHdr)) {
		return format.RecordHeader{}, nil, fmt.Errorf(
			"%w: %s record at offset %d is cut off before a complete header (stated size %d)",
			format.ErrCorrupt, s.name, recOff, s.size,
		)
	}
	if err := s.read(recHdr[:]); err != nil {
		return format.RecordHeader{}, nil, err
	}
	rh, err := format.DecodeRecordHeader(recHdr[:], sc.cfg.Limits)
	if err != nil {
		return format.RecordHeader{}, nil, fmt.Errorf("%s record at offset %d: %w", s.name, recOff, err)
	}
	if s.remaining() < int64(rh.PayloadLength)+int64(format.RecordTrailerSize) {
		return format.RecordHeader{}, nil, fmt.Errorf(
			"%w: %s record at offset %d declares %d payload bytes but the file ends first",
			format.ErrCorrupt, s.name, recOff, rh.PayloadLength,
		)
	}
	payload := sc.grow(int(rh.PayloadLength))
	if err := s.read(payload); err != nil {
		return format.RecordHeader{}, nil, err
	}
	if err := format.VerifyRecordPayload(rh, payload); err != nil {
		return format.RecordHeader{}, nil, fmt.Errorf("%s record at offset %d: %w", s.name, recOff, err)
	}
	var trailer [format.RecordTrailerSize]byte
	if err := s.read(trailer[:]); err != nil {
		return format.RecordHeader{}, nil, err
	}
	if err := format.VerifyRecordTrailer(rh, trailer[:]); err != nil {
		return format.RecordHeader{}, nil, fmt.Errorf("%s record at offset %d: %w", s.name, recOff, err)
	}
	return rh, payload, nil
}

// indexRecord decodes, verifies, and indexes one complete checkpoint record.
func (sc *storeScan) indexRecord(name string, recOff int64, rh format.RecordHeader, payload []byte, checkpoint bool) error {
	snap, framedKey, err := sc.decodeRecordState(name, recOff, rh, payload)
	if err != nil {
		return err
	}
	if err := sc.observeRecord(&snap, framedKey); err != nil {
		return err
	}
	if sc.index == nil {
		return nil
	}
	if checkpoint {
		if _, ok := sc.index.Lookup(rh.KeyDigest, framedKey); ok {
			return fmt.Errorf("%w: %s record at offset %d repeats an identity already present in this checkpoint",
				ErrDuplicateCheckpointID, name, recOff)
		}
	}
	entry := format.IndexEntry{
		Offset:   recOff,
		Length:   uint32(format.RecordHeaderSize) + rh.PayloadLength + uint32(format.RecordTrailerSize),
		Sequence: rh.Sequence,
	}
	if err := sc.index.Insert(rh.KeyDigest, framedKey, entry); err != nil {
		return fmt.Errorf("%s record at offset %d: %w", name, recOff, err)
	}
	return nil
}

// observeRecord delivers one complete verified record to the OnRecord
// callback with its running zero-based position.
func (sc *storeScan) observeRecord(snap *format.Snapshot, framedKey []byte) error {
	if sc.cfg.OnRecord == nil {
		return nil
	}
	pos := sc.observed
	sc.observed++
	return sc.cfg.OnRecord(pos, snap, framedKey)
}

// decodeRecordState decodes and semantically validates one payload, verifies
// the header's identity digest against the decoded identity, and returns the
// framed index key (scratch-backed; valid until the next record).
func (sc *storeScan) decodeRecordState(name string, recOff int64, rh format.RecordHeader, payload []byte) (format.Snapshot, []byte, error) {
	snap, err := format.DecodeState(payload, format.DecodeStateOptions{
		Limits: sc.cfg.Limits,
		Mode:   sc.cfg.Mode,
	})
	if err != nil {
		return format.Snapshot{}, nil, fmt.Errorf("%s record at offset %d: %w", name, recOff, err)
	}
	if err := format.VerifyRecordIdentity(rh, snap.Identity); err != nil {
		return format.Snapshot{}, nil, fmt.Errorf("%s record at offset %d: %w", name, recOff, err)
	}
	sc.keyBuf = snap.Identity.AppendFramedKey(sc.keyBuf[:0])
	return snap, sc.keyBuf, nil
}

// grow returns a scratch slice of exactly n bytes, reusing capacity across
// records. n has already been validated against Limits.MaxRecordPayload.
func (sc *storeScan) grow(n int) []byte {
	if cap(sc.scratch) < n {
		sc.scratch = make([]byte, n)
	}
	sc.scratch = sc.scratch[:n]
	return sc.scratch
}
