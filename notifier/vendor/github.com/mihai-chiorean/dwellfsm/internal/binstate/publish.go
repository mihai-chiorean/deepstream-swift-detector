package binstate

import (
	"bytes"
	"fmt"
	"sort"

	"github.com/mihai-chiorean/dwellfsm/internal/binstate/format"
)

// checkpointRecord is one logical record the publication engine writes into
// checkpoint generation g+1: the encoded state payload and its identity.
type checkpointRecord struct {
	payload  []byte
	identity format.Identity
}

// pubSource supplies the records of one candidate checkpoint in digest
// order (full framed identity for collisions), deduplicated. It must be
// iterable more than once and deliver identical content each time.
type pubSource interface {
	// count returns the number of records.
	count() int
	// frameBytes returns the exact total framed byte size of all records
	// (envelope + payload + trailer per record), for the disk preflight.
	frameBytes() int64
	// preflight validates every record before the first file operation.
	// In-memory sources decode-check everything here so a caller bug
	// refuses with the store ACTIVE; the compaction source returns nil
	// because the mandatory pre-compaction scrub already verified every
	// record, and it re-verifies each selected payload inline while
	// copying.
	preflight(lim format.Limits) error
	// records yields each record's identity, key digest, and encoded state
	// payload in digest order. The payload is valid only during the yield.
	// A yield error aborts the iteration and is returned unwrapped.
	records(emit func(id format.Identity, digest [16]byte, payload []byte) error) error
	// keyAt returns record i's key digest and length-framed identity
	// without touching payloads; i is the record's position (its checkpoint
	// sequence is i+1). The key may be a borrowed view and must not be
	// retained or modified.
	keyAt(i int) ([16]byte, []byte)
	// reuseIndex returns an index the publication engine may retarget in
	// place as the new generation's index (the compaction source hands
	// back its scrub index so the candidate never allocates a second full
	// index — the ADR compaction scratch budget), or nil when the engine
	// should build a fresh one.
	reuseIndex() *format.Index
}

// destFault marks an error produced by a destination file operation inside
// the streaming candidate write, so the caller can classify it as
// pre-publication maintenance rather than a source contradiction.
type destFault struct{ err error }

func (e *destFault) Error() string { return e.err.Error() }
func (e *destFault) Unwrap() error { return e.err }

// srcFault marks an error produced while reading or re-verifying a source
// record inside the streaming candidate write. transient reports the closed
// transient-read allowlist (maintenance); everything else is a verified
// stored-byte contradiction (poison).
type srcFault struct {
	transient bool
	err       error
}

func (e *srcFault) Error() string { return e.err.Error() }
func (e *srcFault) Unwrap() error { return e.err }

// sliceSource is the in-memory pubSource used by store creation and the
// publication-engine tests: records are provided as encoded payloads, sorted
// by digest (full framed identity for collisions), and duplicate full
// identities are rejected — a checkpoint contains exactly one record per
// identity (ADR 0011 B.3).
type sliceSource struct {
	recs       []checkpointRecord
	digests    [][16]byte
	framedKeys [][]byte
}

func newSliceSource(recs []checkpointRecord) (*sliceSource, error) {
	src := &sliceSource{
		recs:       make([]checkpointRecord, len(recs)),
		digests:    make([][16]byte, len(recs)),
		framedKeys: make([][]byte, len(recs)),
	}
	order := make([]int, len(recs))
	digests := make([][16]byte, len(recs))
	keys := make([][]byte, len(recs))
	for i, rec := range recs {
		if err := rec.identity.Validate(); err != nil {
			return nil, err
		}
		order[i] = i
		digests[i] = rec.identity.Digest()
		keys[i] = rec.identity.AppendFramedKey(nil)
	}
	sort.SliceStable(order, func(a, b int) bool {
		i, j := order[a], order[b]
		if c := bytes.Compare(digests[i][:], digests[j][:]); c != 0 {
			return c < 0
		}
		return bytes.Compare(keys[i], keys[j]) < 0
	})
	for pos, i := range order {
		if pos > 0 {
			prev := order[pos-1]
			if digests[prev] == digests[i] && bytes.Equal(keys[prev], keys[i]) {
				return nil, fmt.Errorf("%w: publication input repeats one full identity", ErrDuplicateCheckpointID)
			}
		}
		src.recs[pos] = recs[i]
		src.digests[pos] = digests[i]
		src.framedKeys[pos] = keys[i]
	}
	return src, nil
}

func (s *sliceSource) count() int { return len(s.recs) }

func (s *sliceSource) frameBytes() int64 {
	var total int64
	for _, rec := range s.recs {
		total += int64(format.RecordHeaderSize) + int64(len(rec.payload)) + int64(format.RecordTrailerSize)
	}
	return total
}

// preflight validates every input before the first file operation: each
// payload must decode as valid writable state carrying exactly its declared
// identity. A caller bug therefore refuses here with the store ACTIVE,
// instead of surfacing as a candidate read-back contradiction (which
// poisons, because at that point it means bytes changed under us).
func (s *sliceSource) preflight(lim format.Limits) error {
	for _, rec := range s.recs {
		snap, err := format.DecodeState(rec.payload, format.DecodeStateOptions{Limits: lim, Mode: format.ModeWritable})
		if err != nil {
			return fmt.Errorf("publication input for %q: %w", rec.identity.TrackID, err)
		}
		if snap.Identity != rec.identity {
			return fmt.Errorf("%w: publication input payload decodes identity %q, declared %q",
				ErrIdentityMismatch, snap.Identity.TrackID, rec.identity.TrackID)
		}
	}
	return nil
}

func (s *sliceSource) records(emit func(format.Identity, [16]byte, []byte) error) error {
	for i, rec := range s.recs {
		if err := emit(rec.identity, s.digests[i], rec.payload); err != nil {
			return err
		}
	}
	return nil
}

func (s *sliceSource) keyAt(i int) ([16]byte, []byte) {
	return s.digests[i], s.framedKeys[i]
}

// reuseIndex returns nil: the in-memory source has no index to retarget, so
// the engine builds the new generation's index while writing the candidate.
func (s *sliceSource) reuseIndex() *format.Index { return nil }
