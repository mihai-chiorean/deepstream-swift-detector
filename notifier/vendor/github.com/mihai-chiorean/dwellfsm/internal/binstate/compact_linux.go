//go:build linux

package binstate

import (
	"bytes"
	"context"
	"crypto/sha256"
	"fmt"
	"os"
	"sort"

	"github.com/mihai-chiorean/dwellfsm/internal/binstate/format"
)

// Compaction (ADR 0011 B.2): fold the authoritative checkpoint plus the
// complete WAL prefix into a fresh generation through the thirteen-step
// publication protocol. A compaction IS a generation publication — it always
// syncs its files and directory regardless of the store's Save policy, which
// is what keeps generation selection atomic for SyncNever under power loss.
//
// Pause discipline (the pause-budget question): the expensive phases —
// the mandatory full sequential scrub, the streaming candidate write, and
// the candidate read-back — run WITHOUT the store mutex, reading only
// regions of the old generation that are immutable once committed. Records
// that concurrent Saves append past the captured boundary are carried into
// the candidate WAL by bounded catch-up passes (still unlocked) and one
// final pass inside the publication critical section, so a Save pauses only
// for that bounded critical section, never for the whole copy. The ADR's
// open question sanctions exactly this: "implementation must move compaction
// copying out of the exclusive phase without weakening publication
// ordering."

// compactCatchUpPasses bounds the unlocked delta catch-up passes before the
// final locked pass. Each pass shrinks the remaining delta whenever copying
// outpaces the producer; a saturating producer is bounded by the locked
// final pass instead (measured, not assumed — see the compaction pause
// benchmarks).
const compactCatchUpPasses = 3

// Compact folds the store's checkpoint and WAL into a fresh generation now,
// regardless of the automatic trigger thresholds and the automatic-retry
// holdoff. It returns the publication error verbatim: maintenance-class
// failures leave the old generation authoritative and ACTIVE with sticky
// maintenance health; a verified scrub/candidate contradiction or an
// uncertain publication poisons the store and satisfies
// errors.Is(err, ErrNeedsRecovery).
//
// ctx is observed only between phases before any manifest is renamed; once
// the publication critical section begins, cancellation can no longer win.
func (s *Store) Compact(ctx context.Context) error {
	return s.compact(ctx, true)
}

// compact runs one compaction attempt. explicit distinguishes an operator
// Compact call from Save-triggered automatic maintenance (which arms the
// deterministic retry holdoff on failure).
func (s *Store) compact(ctx context.Context, explicit bool) (err error) {
	s.mu.Lock()
	if gateErr := s.gateLocked(); gateErr != nil {
		s.mu.Unlock()
		return gateErr
	}
	if s.compacting {
		s.mu.Unlock()
		return fmt.Errorf("%w: another compaction is already in flight", ErrBusy)
	}
	s.compacting = true
	p := &publication{
		s:           s,
		capturedWAL: s.walSize,
		capturedSeq: s.nextSeq,
	}
	ckSize := int64(0)
	if cur, derr := format.DecodeCurrent(s.currentBytes); derr == nil {
		ckSize = int64(cur.CheckpointBytes)
	} else {
		s.mu.Unlock()
		s.clearCompacting()
		return derr
	}
	capturedRecords := s.walRecords
	s.mu.Unlock()
	defer s.clearCompacting()
	defer func() {
		if err != nil && !explicit {
			s.armAutoHoldoff()
		}
	}()

	if cerr := ctx.Err(); cerr != nil {
		return cerr
	}

	// Mandatory pre-compaction integrity scrub (B.2): every record of the
	// authoritative checkpoint and the captured complete WAL prefix —
	// superseded records included — is re-verified with the same scanner a
	// fresh open uses, against the retained manifest bytes. A transient
	// allowlisted read fault is sticky maintenance with the old generation
	// untouched; any verified contradiction poisons the live store and
	// publishes/deletes nothing.
	src, err := p.scrubAndSelect(ckSize, capturedRecords)
	if err != nil {
		return err
	}
	p.src = src

	if err := p.begin(); err != nil {
		return err
	}
	if cerr := ctx.Err(); cerr != nil {
		return cerr
	}
	if err := p.prepare(); err != nil {
		return err
	}

	// Unlocked catch-up: drain most of the delta the concurrent Saves
	// appended while prepare ran, so the locked final pass is bounded.
	for range compactCatchUpPasses {
		if cerr := ctx.Err(); cerr != nil {
			p.abortDelta()
			return cerr
		}
		s.mu.Lock()
		hi := s.walSize
		state := s.state
		s.mu.Unlock()
		if state != storeActive {
			break // publishLocked re-checks and settles the outcome
		}
		if p.deltaSrcOff >= hi {
			break
		}
		if err := p.copyDelta(hi); err != nil {
			p.abortDelta()
			return p.classifyDelta(err)
		}
	}

	// The unlock is deferred inside the closure so a panic unwinding out of
	// the publication critical section (test boundary hooks panic by
	// design) cannot leave the store mutex held against the deferred
	// clearCompacting above.
	func() {
		s.mu.Lock()
		defer s.mu.Unlock()
		p.holdsMu = true
		defer func() { p.holdsMu = false }()
		err = p.publishLocked(ctx)
	}()
	return err
}

func (s *Store) clearCompacting() {
	s.mu.Lock()
	s.compacting = false
	s.compactDone.Broadcast()
	s.mu.Unlock()
}

// armAutoHoldoff schedules the deterministic automatic-retry holdoff after a
// failed automatic compaction attempt (bounded retry: the next automatic
// attempt waits for compactionRetryQuantum further WAL records; sticky
// maintenance health remains latched meanwhile).
func (s *Store) armAutoHoldoff() {
	s.mu.Lock()
	s.autoHoldoff = s.walRecords + compactionRetryQuantum
	s.mu.Unlock()
}

// scrubAndSelect runs the full sequential scrub over the captured frozen
// region and builds the compaction source: the bounded digest+slot selection
// sorted in digest order (full framed identity for collisions). The scrub's
// scan-built index is the selection's backing store — one index plus 20
// bytes per identity of sort scratch plus two record buffers is the whole
// compaction scratch footprint (ADR 0011 resource budget).
func (p *publication) scrubAndSelect(ckSize int64, capturedRecords uint64) (*indexSource, error) {
	s := p.s
	res, err := scanStore(
		s.currentBytes,
		fileSource{f: s.checkpoint, size: ckSize},
		fileSource{f: s.wal, size: p.capturedWAL},
		scanConfig{Limits: s.lim, Mode: format.ModeWritable},
	)
	if err != nil {
		if isTransientRead(err) {
			return nil, p.maintenance("scrub", "", err)
		}
		return nil, p.poison("scrub", "", err)
	}
	// The scrub must reproduce exactly the accounting the open (or the last
	// publication) established for the captured region; any disagreement —
	// including a torn tail inside what were committed appends — means the
	// bytes changed under the exclusive lock.
	if res.Disposition != OpenClean {
		return nil, p.poison("scrub", "", fmt.Errorf(
			"%w: scrub found a physically incomplete suffix inside the committed WAL prefix", format.ErrCorrupt,
		))
	}
	if res.WALRecords != capturedRecords {
		return nil, p.poison("scrub", "", fmt.Errorf(
			"%w: scrub counted %d WAL records, the live store committed %d",
			format.ErrCorrupt, res.WALRecords, capturedRecords,
		))
	}
	wantNext := res.LastRecord + 1
	if res.LastRecord == maxUint64 {
		wantNext = 0
	}
	if wantNext != p.capturedSeq {
		return nil, p.poison("scrub", "", fmt.Errorf(
			"%w: scrub ended at sequence %d, the live store's next sequence is %d",
			format.ErrCorrupt, res.LastRecord, p.capturedSeq,
		))
	}

	// The scrub index is compaction-private (nothing else references it),
	// so the engine may retarget it in place as the new generation's index.
	return newIndexSource(res.Index, res.CheckpointRecords, s.checkpoint, s.wal, s.lim, true), nil
}

// compactSlot is one selection element: 20 bytes per live identity, inside
// the ADR compaction scratch budget of 40 B/identity. The key and entry are
// resolved positionally from the scrub index's arena, never copied.
type compactSlot struct {
	digest [16]byte
	slot   uint32
}

// indexSource is the index-backed streaming pubSource shared by live
// compaction and the offline output-only tools (state compact/repair): a
// verified scan's index plus the digest-sorted selection, reading payloads
// back from the source generation's immutable committed regions on demand.
// retargetable marks an index the publication engine may take over as the
// new generation's index (the live compactor's scrub index, which nothing
// else references); the offline tools set it false because their index
// belongs to a caller-owned source Reader that must stay untouched.
// Every selected payload is re-verified end to end (framing, CRCs, trailer,
// canonical/semantic state, digest, full identity) immediately before it is
// copied — the B.2 "re-verifies each selected payload" requirement — through
// the same verification core Load uses, in ModeWritable, so a record the
// writer could not round-trip can never be copied.
type indexSource struct {
	index           *format.Index
	ckRecords       uint64
	checkpoint      *os.File
	wal             *os.File
	lim             format.Limits
	retargetable    bool
	selection       []compactSlot
	totalFrameBytes int64
	readBuf         []byte
}

// newIndexSource builds the digest-sorted selection over a scan-built index:
// 20 bytes of sort scratch per live identity (inside the ADR 40 B/identity
// compaction scratch budget); keys and entries stay in the index's arena and
// are resolved positionally.
func newIndexSource(index *format.Index, ckRecords uint64, checkpoint, wal *os.File, lim format.Limits, retargetable bool) *indexSource {
	src := &indexSource{
		index:        index,
		ckRecords:    ckRecords,
		checkpoint:   checkpoint,
		wal:          wal,
		lim:          lim,
		retargetable: retargetable,
		selection:    make([]compactSlot, index.Len()),
	}
	var total int64
	for i := range src.selection {
		key, entry := index.Slot(i)
		sum := sha256.Sum256(key)
		src.selection[i] = compactSlot{digest: [16]byte(sum[0:16]), slot: uint32(i)}
		total += int64(entry.Length)
	}
	src.totalFrameBytes = total
	sort.Slice(src.selection, func(a, b int) bool {
		sa, sb := &src.selection[a], &src.selection[b]
		if c := bytes.Compare(sa.digest[:], sb.digest[:]); c != 0 {
			return c < 0
		}
		ka, _ := src.index.Slot(int(sa.slot))
		kb, _ := src.index.Slot(int(sb.slot))
		return bytes.Compare(ka, kb) < 0
	})
	return src
}

func (c *indexSource) count() int { return len(c.selection) }

func (c *indexSource) frameBytes() int64 { return c.totalFrameBytes }

// preflight is a no-op: the feeding scan (the compaction scrub, or the tool
// source's full verification open) already verified every record, and
// records re-verifies each selected payload while copying.
func (c *indexSource) preflight(format.Limits) error { return nil }

func (c *indexSource) records(emit func(format.Identity, [16]byte, []byte) error) error {
	// The read buffer lives only for this copy loop: it is released at the
	// end so the candidate read-back's scanner scratch takes its slot in
	// the two-record-buffer scratch budget rather than adding to it.
	defer func() { c.readBuf = nil }()
	for i := range c.selection {
		sel := &c.selection[i]
		key, entry := c.index.Slot(int(sel.slot))
		src, name := c.checkpoint, "checkpoint"
		if entry.Sequence > c.ckRecords {
			src, name = c.wal, "wal"
		}
		snap, payload, verdict, err := readIndexedFrame(&c.readBuf, src, name, entry, c.lim, format.ModeWritable, key)
		if err != nil {
			return &srcFault{transient: verdict == readFaultTransient, err: err}
		}
		if err := emit(snap.Identity, sel.digest, payload); err != nil {
			return err
		}
	}
	return nil
}

func (c *indexSource) keyAt(i int) ([16]byte, []byte) {
	key, _ := c.index.Slot(int(c.selection[i].slot))
	return c.selection[i].digest, key
}

// reuseIndex hands a retargetable index to the publication engine for
// in-place entry rewriting: as each selected record is written, its entry is
// upserted to the candidate offset/sequence, so the new generation's index
// is the scrub index itself — no second full index is ever allocated
// (ADR 0011 compaction scratch budget: index + 40 B/identity of selection +
// two record buffers). The arena keys the selection borrows stay valid
// because retargeting only rewrites entry values. A non-retargetable source
// (the offline tools, whose index belongs to the caller's Reader) returns
// nil and the engine builds a fresh index instead — the source Reader keeps
// serving its own store whether the build succeeds or fails.
func (c *indexSource) reuseIndex() *format.Index {
	if !c.retargetable {
		return nil
	}
	return c.index
}
