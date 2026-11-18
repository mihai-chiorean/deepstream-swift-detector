//go:build linux

package binstate

import (
	"fmt"

	"github.com/mihai-chiorean/dwellfsm/internal/binstate/format"
)

// BuildStore creates a new store at directory and publishes generation 1
// containing exactly recs through the complete B.2 publication protocol
// (fully synced, read-back-verified, CURRENT last). It is the destination
// engine of the output-only tools (`state import`): the directory must not
// already hold a store — an existing CURRENT refuses with ErrToolUsage, and
// creation never proceeds beside foreign entries — so a tool can never
// mutate an input store in place (ADR 0011 B.5 tooling table).
//
// Every record is preflight-validated (decoded in the writable mode and
// checked against its declared identity) before the first file operation,
// then re-verified by the publication's candidate read-back.
func BuildStore(directory string, recs []BuildRecord, opts ...StoreOption) (OpenStoreResult, error) {
	crecs := make([]checkpointRecord, len(recs))
	for i, rec := range recs {
		crecs[i] = checkpointRecord{payload: rec.Payload, identity: rec.Identity}
	}
	src, err := newSliceSource(crecs)
	if err != nil {
		return OpenStoreResult{}, err
	}
	return buildStoreFromSource(directory, src, opts)
}

// BuildStoreFromReader streams every live record of src — in digest order,
// re-verified end to end immediately before each copy — into a new store at
// directory, publishing generation 1 through the same protocol as
// BuildStore. It is the destination engine of `state compact` and
// `state repair`: the source reader holds only the shared lock and is never
// mutated; the payload bytes are copied verbatim under fresh checkpoint
// sequences and checksums.
//
// The reader must have been opened with WithWritableScanSemantics: rewriting
// records is a writer capability, so a reader that may serve records with
// unknown optional TLVs (which a writer cannot preserve) is refused
// (ADR 0011 A.5).
func BuildStoreFromReader(directory string, src *Reader, opts ...StoreOption) (OpenStoreResult, error) {
	if src.scanMode != format.ModeWritable {
		return OpenStoreResult{}, fmt.Errorf(
			"%w: source reader was not opened with writable scan semantics; it could serve records a writer cannot preserve",
			ErrToolUsage,
		)
	}
	if f := src.fatal.Load(); f != nil {
		return OpenStoreResult{}, f.err
	}
	if src.closed.Load() {
		return OpenStoreResult{}, ErrClosed
	}
	// The reader's index is caller-owned and must survive the build (and
	// any failed build) untouched: the source is non-retargetable, so the
	// publication engine builds the destination's index itself.
	source := newIndexSource(src.index, src.ckRecords, src.checkpoint, src.wal, src.lim, false)
	return buildStoreFromSource(directory, source, opts)
}

// buildStoreFromSource runs the creation open with an initial publication
// source: the destination must not already be a store.
func buildStoreFromSource(directory string, src pubSource, opts []StoreOption) (OpenStoreResult, error) {
	opts = append(append([]StoreOption(nil), opts...), WithCreateIfMissing(), withInitialSource(src))
	return OpenStore(directory, opts...)
}
