package binstate

import (
	"context"
	"errors"
	"fmt"
	"iter"
	"os"
	"sync/atomic"

	"github.com/mihai-chiorean/dwellfsm/internal/binstate/format"
)

// OpenDisposition classifies a successful open. The zero value is invalid so
// a forgotten disposition can never read as Clean (ADR 0011 Appendix C).
type OpenDisposition uint8

// Open dispositions. OpenRecoveredTail means the final WAL suffix was
// physically incomplete: the valid prefix is served and the report names the
// ignored bytes. The read-only layer never truncates the file; writable
// truncation is the slice-3 store's recovery duty.
const (
	OpenUnknown OpenDisposition = iota
	OpenClean
	OpenRecoveredTail
)

func (d OpenDisposition) String() string {
	switch d {
	case OpenClean:
		return "clean"
	case OpenRecoveredTail:
		return "recovered-tail"
	default:
		return fmt.Sprintf("OpenDisposition(%d)", uint8(d))
	}
}

// OpenReport is the typed result of a successful read-only open: what the
// full-file verification proved and what it recovered. It is the internal
// precursor of the public BinaryOpenReport (ADR 0011 Appendix C).
type OpenReport struct {
	Disposition OpenDisposition
	// Generation is the generation CURRENT selects.
	Generation uint64
	// CheckpointRecords and WALRecords count the complete verified records
	// in each container; LiveIdentities counts distinct identities after
	// WAL upserts.
	CheckpointRecords uint64
	WALRecords        uint64
	LiveIdentities    int
	// LastRecord is the sequence of the last valid record in the
	// generation; zero for an empty store.
	LastRecord uint64
	// ValidWALBytes is the verified WAL prefix length. TruncatedBytes is
	// the physically incomplete suffix after it (zero unless the
	// disposition is OpenRecoveredTail).
	ValidWALBytes  int64
	TruncatedBytes int64
	// OrphanFiles counts directory entries that look like generation data
	// or temp files but are not named by CURRENT. Orphans are findings,
	// never data authority (ADR 0011 A.1).
	OrphanFiles int
	// SharedLock reports whether the shared advisory LOCK was acquired. A
	// v1 store always carries LOCK; absence means no cooperating writer
	// can exist (writable open creates LOCK before touching data), and the
	// reader proceeds unlocked rather than mutating the store by creating
	// one.
	SharedLock bool
}

// ReaderOption configures OpenReader.
type ReaderOption func(*readerOptions)

type readerOptions struct {
	limits    format.Limits
	mode      format.Mode // zero selects format.ModeReadOnly
	selectGen uint64      // non-zero: synthesize a manifest for this generation
}

// WithLimits overrides the decoder-safety limits used by the scan and every
// later Load. Zero-valued fields expand to the ADR defaults; explicit values
// must lie within the hard caps.
func WithLimits(lim format.Limits) ReaderOption {
	return func(o *readerOptions) { o.limits = lim }
}

// WithWritableScanSemantics makes the read-only open scan with the writable
// TLV policy: a record carrying an unknown optional TLV is refused
// (format.ErrUnsupportedVersion) instead of preserved. The offline
// output-only tools (`state compact`, `state repair`) open their source this
// way: rewriting records is a writer capability, so they must refuse exactly
// what a writable open refuses (ADR 0011 A.5) while still taking only the
// shared source lock (B.5) — the source is never mutated.
func WithWritableScanSemantics() ReaderOption {
	return func(o *readerOptions) { o.mode = format.ModeWritable }
}

// WithSelectedGeneration opens the named generation's checkpoint/WAL pair
// under a synthesized manifest instead of reading CURRENT (ADR 0011 B.3:
// "Missing CURRENT with exactly one complete pair: normal open still fails;
// state repair --select-generation may construct a new manifest in a new
// destination"). The selected pair must still pass the complete verification
// scan; nothing in the source directory is mutated, and the zero generation
// is invalid (normal CURRENT-driven open).
func WithSelectedGeneration(gen uint64) ReaderOption {
	return func(o *readerOptions) { o.selectGen = gen }
}

// OpenReaderResult pairs the reader with its open report. Reader is non-nil
// if and only if the error is nil, and the disposition is then Clean or
// RecoveredTail (the ADR Appendix C constructor invariant).
type OpenReaderResult struct {
	Reader *Reader
	Report OpenReport
}

// Reader is the read-only store surface (the internal precursor of the
// public OpenBinaryReader). It holds the shared advisory lock, the retained
// directory and data descriptors, and the scan-built bounded identity index.
//
// Reader deliberately does NOT implement the root StateStore interface:
// a read-only open may serve records carrying unknown optional TLVs that a
// Save could not round-trip, so it must be impossible to bind one to Runtime
// even by mistake (ADR 0011 A.5).
//
// Reader is safe for concurrent use: Load and All read through pread-style
// ReadAt on immutable-under-shared-lock files and a read-only index. Once
// any operation proves a stored-byte contradiction that the successful open
// promised could not exist, the reader latches that first fatal error and
// every later Load/All fails fast with it; Close remains available
// (the read-only analogue of the store's poison lifecycle).
type Reader struct {
	dir        *os.File
	lock       *os.File // nil when the store carries no LOCK file
	checkpoint *os.File
	wal        *os.File

	lim       format.Limits
	scanMode  format.Mode
	index     *format.Index
	ckRecords uint64
	report    OpenReport

	closed atomic.Bool
	fatal  atomic.Pointer[fatalState]
}

type fatalState struct{ err error }

// Verify opens the store read-only, runs the full-file verification scan,
// and closes it again, returning only the report. It is the library core of
// `dwellfsm state verify`.
func Verify(directory string, opts ...ReaderOption) (OpenReport, error) {
	res, err := OpenReader(directory, opts...)
	if err != nil {
		return OpenReport{}, err
	}
	report := res.Report
	if err := res.Reader.Close(); err != nil {
		return OpenReport{}, err
	}
	return report, nil
}

// Report returns the open report.
func (r *Reader) Report() OpenReport { return r.report }

// Fatal returns the first latched stored-byte contradiction, or nil while
// the reader is healthy.
func (r *Reader) Fatal() error {
	if f := r.fatal.Load(); f != nil {
		return f.err
	}
	return nil
}

// Load returns an owned copy of the latest snapshot for id, or (nil, nil)
// when the store holds no record for it — absence is not an error, and the
// zero Identity is the valid anonymous stream, never a sentinel.
//
// The indexed record is re-verified end to end before it is trusted: header
// CRC and framing, payload CRC, trailer, canonical/semantic state, identity
// digest, and full six-field identity equality — a digest collision can
// therefore never return another identity's state. A verified contradiction
// latches the reader fatal (see Reader); context cancellation and the
// transient-read allowlist do not.
func (r *Reader) Load(ctx context.Context, id format.Identity) (*format.Snapshot, error) {
	if err := r.gate(ctx); err != nil {
		return nil, err
	}
	if err := id.Validate(); err != nil {
		return nil, err
	}
	var keyBuf [format.MaxFramedKeyBytes]byte
	framedKey := id.AppendFramedKey(keyBuf[:0])
	entry, ok := r.index.Lookup(id.Digest(), framedKey)
	if !ok {
		return nil, nil
	}
	return r.loadEntry(entry, framedKey)
}

// All iterates every live identity's latest snapshot in storage order (the
// order identities were first seen by the open scan: checkpoint records in
// file order, then WAL-only identities in first-append order). Each
// snapshot is owned by the caller and re-verified exactly like Load. On the
// first error the sequence yields (nil, err) and stops.
func (r *Reader) All(ctx context.Context) iter.Seq2[*format.Snapshot, error] {
	return func(yield func(*format.Snapshot, error) bool) {
		for key, entry := range r.index.All() {
			if err := r.gate(ctx); err != nil {
				yield(nil, err)
				return
			}
			snap, err := r.loadEntry(entry, key)
			if err != nil {
				yield(nil, err)
				return
			}
			if !yield(snap, nil) {
				return
			}
		}
	}
}

// Close releases the data and directory descriptors and releases the shared
// lock last (ADR 0011 B.5 ordering). A second Close returns ErrClosed.
// Close remains available after a latched fatal error.
func (r *Reader) Close() error {
	if !r.closed.CompareAndSwap(false, true) {
		return ErrClosed
	}
	errs := make([]error, 0, 4)
	for _, f := range []*os.File{r.checkpoint, r.wal, r.dir} {
		if f != nil {
			if err := f.Close(); err != nil {
				errs = append(errs, err)
			}
		}
	}
	// The advisory lock is released by closing its descriptor; it goes
	// last so no window exists where a writer could mutate files this
	// reader still holds open for data reads.
	if r.lock != nil {
		if err := r.lock.Close(); err != nil {
			errs = append(errs, err)
		}
	}
	return errors.Join(errs...)
}

// gate rejects operations on a closed or fatally-latched reader and honors
// context cancellation at the operation boundary.
func (r *Reader) gate(ctx context.Context) error {
	if r.closed.Load() {
		return ErrClosed
	}
	if f := r.fatal.Load(); f != nil {
		return f.err
	}
	return ctx.Err()
}

// loadEntry preads and fully re-verifies the record an index entry points
// at through the shared verification core (readIndexedRecord), returning the
// owned decoded snapshot. wantKey is the length-framed identity the index
// resolved; the decoded record must carry exactly that identity or the
// index/record pairing is damaged (ErrIdentityMismatch). A verified
// stored-byte contradiction latches the reader fatal; the closed
// transient-read allowlist and a concurrently closed descriptor do not.
func (r *Reader) loadEntry(entry format.IndexEntry, wantKey []byte) (*format.Snapshot, error) {
	src := r.checkpoint
	name := "checkpoint"
	if entry.Sequence > r.ckRecords {
		src = r.wal
		name = "wal"
	}
	snap, verdict, err := readIndexedRecord(src, name, entry, r.lim, r.scanMode, wantKey)
	if err == nil {
		return snap, nil
	}
	if verdict == readFaultTransient {
		return nil, err
	}
	return nil, r.fail(err)
}

// fail latches err as the reader's first fatal contradiction and returns it.
// Every caller passes only verified stored-byte contradictions here.
func (r *Reader) fail(err error) error {
	r.fatal.CompareAndSwap(nil, &fatalState{err: err})
	return err
}
