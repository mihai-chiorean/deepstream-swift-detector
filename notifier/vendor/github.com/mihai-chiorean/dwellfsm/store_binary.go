package dwellfsm

import (
	"context"
	"errors"
	"fmt"

	"github.com/mihai-chiorean/dwellfsm/internal/binstate"
	"github.com/mihai-chiorean/dwellfsm/internal/binstate/format"
)

// Public binary-store failure taxonomy (ADR 0011 Appendix C). Each name
// aliases the library sentinel the internal store layers latch, so
// errors.Is against the ErrBinary* name classifies every error returned by
// OpenBinaryStore, BinaryStore.Save/Load/Close, and the `dwellfsm state`
// tooling's library engine. The set is split between file-layer classes
// (lock, manifest, path, recovery) and codec classes (checksum, corrupt
// framing, limits, versioning) that surface unchanged from the format layer.
var (
	// ErrBinaryBusy reports that the store's advisory LOCK is held in a
	// conflicting mode: a second writer, or a writable open beside shared
	// read-only tooling.
	ErrBinaryBusy = binstate.ErrBusy
	// ErrBinaryManifest reports a missing or invalid CURRENT manifest;
	// generation selection is impossible and open never guesses from
	// directory contents.
	ErrBinaryManifest = binstate.ErrManifest
	// ErrBinaryPathUnsafe reports a symlinked/hard-linked/non-regular
	// store path component or managed file, refused before any read.
	ErrBinaryPathUnsafe = binstate.ErrPathUnsafe
	// ErrBinaryIdentityMismatch reports a damaged index/record pairing.
	ErrBinaryIdentityMismatch = binstate.ErrIdentityMismatch
	// ErrBinaryDuplicateCheckpointID reports one full identity occurring
	// twice in a single checkpoint.
	ErrBinaryDuplicateCheckpointID = binstate.ErrDuplicateCheckpointID
	// ErrBinaryClosed reports an operation on an already-closed store.
	ErrBinaryClosed = binstate.ErrClosed
	// ErrBinaryLockUnsupported reports a platform without the verified
	// lock/path layer (only Linux is supported; others fail closed).
	ErrBinaryLockUnsupported = binstate.ErrLockUnsupported
	// ErrBinaryNeedsRecovery reports a poisoned store: an ambiguous
	// append, failed sync, uncertain publication, or post-open stored-byte
	// contradiction. Every later Save/Load fails fast until close/reopen.
	ErrBinaryNeedsRecovery = binstate.ErrNeedsRecovery
	// ErrBinaryWrite reports a short or failed data write (poisoning).
	ErrBinaryWrite = binstate.ErrWrite
	// ErrBinarySync reports a failed file or directory sync (poisoning).
	ErrBinarySync = binstate.ErrSync
	// ErrBinaryGenerationExhausted reports a writable open of a store at
	// generation MaxUint64.
	ErrBinaryGenerationExhausted = binstate.ErrGenerationExhausted
	// ErrBinaryFilesystemUnsupported reports a writable open on a
	// filesystem outside the ADR 0011 B.4 support matrix.
	ErrBinaryFilesystemUnsupported = binstate.ErrFilesystemUnsupported
	// ErrBinaryUnsupportedVersion reports bytes written by a newer format
	// version (including unknown optional TLVs on a writable open).
	ErrBinaryUnsupportedVersion = format.ErrUnsupportedVersion
	// ErrBinaryChecksum reports a CRC-32C mismatch.
	ErrBinaryChecksum = format.ErrChecksum
	// ErrBinaryCorrupt reports corrupt structure/framing.
	ErrBinaryCorrupt = format.ErrCorrupt
	// ErrBinaryLimit reports a value exceeding a configured decoder limit.
	ErrBinaryLimit = format.ErrLimit
	// ErrBinarySequence reports an invalid or exhausted record sequence.
	ErrBinarySequence = format.ErrSequence
	// ErrBinarySnapshotInvalid reports semantically invalid snapshot state.
	ErrBinarySnapshotInvalid = format.ErrSnapshotInvalid
	// ErrBinaryNonCanonical reports a non-canonical encoding.
	ErrBinaryNonCanonical = format.ErrNonCanonical
	// ErrBinaryBadMagic reports container or record framing whose magic
	// bytes do not match any known artifact.
	ErrBinaryBadMagic = format.ErrBadMagic
	// ErrBinaryReservedBits reports reserved header bits or flags set by a
	// writer this version does not understand.
	ErrBinaryReservedBits = format.ErrReservedBits
	// ErrBinaryIdentityDigest reports a record whose stored key digest
	// contradicts its decoded identity.
	ErrBinaryIdentityDigest = format.ErrIdentityDigest
	// ErrBinaryDigestCollisionLimit reports an index digest collision
	// chain exceeding its configured bound, refused before growth.
	ErrBinaryDigestCollisionLimit = format.ErrDigestCollisionLimit
)

// BinarySyncPolicy selects the BinaryStore Save durability contract
// (ADR 0011 B.1). The zero value is invalid so a forgotten policy can never
// silently select the weaker mode; the OpenBinaryStore default (when the
// option is omitted entirely) is BinarySyncNever, matching NewJSONLStore's
// stated durability/throughput balance.
type BinarySyncPolicy uint8

// Sync policies. BinarySyncNever returns from Save once the complete record
// write reached the kernel: process crash is recoverable, power loss makes
// no availability claim (integrity only). BinarySyncAlways adds a file sync
// before Save returns, so every nil-returning Save is durable on verified
// filesystems.
const (
	BinarySyncUnknown BinarySyncPolicy = iota
	BinarySyncNever
	BinarySyncAlways
)

// BinaryOpenDisposition classifies a completed OpenBinaryStore call. The
// zero value is never a success: Store is non-nil if and only if the error
// is nil, and the disposition is then Clean or RecoveredTail (Migrated is
// reserved for the explicit copy-on-write migration tooling and is never
// produced by ordinary open). BinaryOpenRepairRequired is the one named
// failure disposition: the store's bytes hold a verified contradiction that
// only explicit offline `dwellfsm state repair` may act on.
type BinaryOpenDisposition uint8

// Open dispositions (ADR 0011 Appendix C).
const (
	BinaryOpenUnknown BinaryOpenDisposition = iota
	BinaryOpenClean
	BinaryOpenRecoveredTail
	BinaryOpenMigrated
	BinaryOpenRepairRequired
)

// BinaryFilesystemStatus reports what the B.4 filesystem gate proved for a
// writable open. Zero is never a claim.
type BinaryFilesystemStatus uint8

// Filesystem statuses. The first four values are the Appendix C enum
// verbatim: VerifiedLocal is the ext reference family;
// UnverifiedReadOnly is reserved for read-only surfaces on unverified
// filesystems (a writable OpenBinaryStore never produces it);
// Unsupported is reported only inside a failing open's report.
// UnverifiedEphemeral extends the sketch for the B.4 explicit ephemeral
// writable mode (WithBinaryEphemeralFilesystem: tmpfs/ramdisk, no
// power-loss claim), which the ADR added after the Appendix C sketch was
// drawn; it is appended after the sketch's values so their ordinals are
// exactly the accepted contract.
const (
	BinaryFilesystemUnknown BinaryFilesystemStatus = iota
	BinaryFilesystemVerifiedLocal
	BinaryFilesystemUnverifiedReadOnly
	BinaryFilesystemUnsupported
	BinaryFilesystemUnverifiedEphemeral
)

// BinaryOpenReport is the typed result of an OpenBinaryStore call
// (ADR 0011 Appendix C): what the full-file verification proved and what
// recovery did. SourceMajor/SourceMinor are non-zero only for an explicit
// migration, which no shipped path produces in v0.9.x.
type BinaryOpenReport struct {
	Disposition    BinaryOpenDisposition
	Filesystem     BinaryFilesystemStatus
	Generation     uint64
	LastRecord     uint64
	ValidWALBytes  int64
	TruncatedBytes int64
	OrphanFiles    int
	SourceMajor    uint16
	SourceMinor    uint16
	TargetMajor    uint16
	TargetMinor    uint16
}

// BinaryOpenResult pairs the store with its open report. Store is non-nil
// if and only if OpenBinaryStore returned a nil error.
type BinaryOpenResult struct {
	Store  *BinaryStore
	Report BinaryOpenReport
}

// BinaryDiagnostic is one bounded, library-owned health finding
// (ADR 0011 Appendix C). Message is a bounded copied prefix of
// library-controlled text; the store never retains or re-formats the
// originating error value.
type BinaryDiagnostic struct {
	Code       string
	Operation  string
	File       string
	Offset     int64
	Message    string
	MessageCut bool
}

// BinaryStoreHealth is the bounded store health snapshot
// (ADR 0011 Appendix C). Fatal latches the first poisoning diagnostic;
// Maintenance latches sticky pre-publication faults that did not change a
// committed Save result; Cleanup latches post-publication cleanup faults.
type BinaryStoreHealth struct {
	Poisoned             bool
	Fatal                BinaryDiagnostic
	FatalCount           uint64
	FatalCountSaturated  bool
	Maintenance          BinaryDiagnostic
	MaintenanceCount     uint64
	MaintenanceSaturated bool
	Cleanup              BinaryDiagnostic
	CleanupCount         uint64
	CleanupSaturated     bool
}

// BinaryCompactionTriggerDisabled disables one automatic compaction trigger
// dimension. A zero field means "use the ADR 0011 B.2 default", never
// "off" — disabled is always this named sentinel.
const BinaryCompactionTriggerDisabled int64 = -1

// BinaryCompactionPolicy configures the automatic compaction triggers
// (ADR 0011 B.2). Compaction runs as post-commit Save maintenance at the
// first of: WAL bytes reaching MaxWALBytes (default 256 MiB), WAL records
// reaching MaxWALRecords (default min(1,048,576, max(4,096,
// 2×MaxIndexedIdentities))), or superseded WAL records reaching
// MaxSuperseded (default max(4,096, 2×live), evaluated dynamically). Zero
// selects a default; BinaryCompactionTriggerDisabled disables a dimension;
// any other negative value fails OpenBinaryStore.
type BinaryCompactionPolicy struct {
	MaxWALBytes   int64
	MaxWALRecords int64
	MaxSuperseded int64
}

// BinaryStoreOption configures OpenBinaryStore. Options snapshot their
// configuration at open; invalid enum values fail the open rather than
// falling through to a weaker policy.
type BinaryStoreOption func(*binaryStoreOptions)

type binaryStoreOptions struct {
	syncPolicy    BinarySyncPolicy
	syncPolicySet bool
	create        bool
	ephemeral     bool
	compaction    BinaryCompactionPolicy
	compactionSet bool
}

// WithBinarySyncPolicy selects the Save durability policy. Omitting the
// option selects BinarySyncNever; passing BinarySyncUnknown or an
// out-of-range value fails OpenBinaryStore.
func WithBinarySyncPolicy(p BinarySyncPolicy) BinaryStoreOption {
	return func(o *binaryStoreOptions) {
		o.syncPolicy = p
		o.syncPolicySet = true
	}
}

// WithBinaryCreateIfMissing lets OpenBinaryStore create a missing store: an
// absent final path component becomes a 0700 directory and an empty managed
// directory receives a fully synced generation 1 through the complete B.2
// publication protocol. Without it a missing directory or manifest fails
// with ErrBinaryManifest — creation is always explicit.
func WithBinaryCreateIfMissing() BinaryStoreOption {
	return func(o *binaryStoreOptions) { o.create = true }
}

// WithBinaryEphemeralFilesystem permits a writable open on tmpfs/ramdisk
// under the ADR 0011 B.4 explicit ephemeral mode: state lives only for the
// mount's lifetime, so it is valid only with BinarySyncNever. Every other
// unsupported filesystem still fails closed.
func WithBinaryEphemeralFilesystem() BinaryStoreOption {
	return func(o *binaryStoreOptions) { o.ephemeral = true }
}

// WithBinaryCompactionPolicy overrides the automatic compaction triggers.
func WithBinaryCompactionPolicy(p BinaryCompactionPolicy) BinaryStoreOption {
	return func(o *binaryStoreOptions) {
		o.compaction = p
		o.compactionSet = true
	}
}

// BinaryStore is the compact binary snapshot/WAL StateStore (ADR 0011). It
// owns one directory holding an immutable checkpoint, an append-only WAL,
// and an atomically replaced CURRENT generation manifest, under one
// exclusive advisory writer lock.
//
// BinaryStore implements the existing StateStore interface exactly: the
// newest successfully appended snapshot for one full six-field StreamID
// wins, (nil, nil) means absent, and Close releases every descriptor with
// the lock last. Bind it to a Runtime with an explicit
// WithStateStoreBinding whose RestoreFailureMode is
// StateStoreRestoreRejectStream; the legacy one-argument WithStateStore
// helper binds StartFresh and is refused for policy reasons only by
// convention, not mechanism — the binding, not the store's concrete type,
// carries restore policy.
//
// Stored-byte contradictions observed after open atomically poison the
// whole store: every later Save/Load fails fast with
// ErrBinaryNeedsRecovery until close/reopen recovery. Transient read
// failures do not poison. Health remains available in every state.
//
// The store is experimental in v0.10.0 and release-gated.
type BinaryStore struct {
	inner *binstate.Store
	// filesystem is the B.4 gate outcome captured at OpenBinaryStore, so
	// Report() reproduces the open-time report with full fidelity.
	filesystem BinaryFilesystemStatus
}

// Compile-time interface satisfaction.
var _ StateStore = (*BinaryStore)(nil)

// OpenBinaryStore opens (or, with WithBinaryCreateIfMissing, creates) the
// binary store owning directory and takes its exclusive writer lock.
//
// The constructor invariant is exact: error == nil if and only if
// Result.Store != nil, and the disposition is then BinaryOpenClean or
// BinaryOpenRecoveredTail. Every failure — busy, permission, unsupported
// filesystem/version, bad option, corruption, repair required — returns a
// nil Store and a non-nil typed error; BinaryOpenRepairRequired is the only
// non-success disposition with a named value, set when the bytes hold a
// verified contradiction that only explicit offline repair may act on.
//
// Recovery on open follows ADR 0011 B.3 exactly: only a physically
// incomplete final WAL suffix is recoverable (truncated to the valid
// prefix, synced, and reported as BinaryOpenRecoveredTail with exact byte
// accounting). A complete frame with a bad checksum is corruption even at
// physical EOF, and mid-file damage fails closed with no resynchronization.
func OpenBinaryStore(directory string, opts ...BinaryStoreOption) (BinaryOpenResult, error) {
	var o binaryStoreOptions
	for _, opt := range opts {
		opt(&o)
	}
	inner := make([]binstate.StoreOption, 0, 4)
	syncPolicy := BinarySyncNever
	if o.syncPolicySet {
		syncPolicy = o.syncPolicy
	}
	switch syncPolicy {
	case BinarySyncNever:
		inner = append(inner, binstate.WithSyncPolicy(binstate.SyncNever))
	case BinarySyncAlways:
		inner = append(inner, binstate.WithSyncPolicy(binstate.SyncAlways))
	default:
		return BinaryOpenResult{}, fmt.Errorf("dwellfsm: OpenBinaryStore: invalid sync policy %d", syncPolicy)
	}
	if o.create {
		inner = append(inner, binstate.WithCreateIfMissing())
	}
	if o.ephemeral {
		inner = append(inner, binstate.WithEphemeralFilesystem())
	}
	if o.compactionSet {
		inner = append(inner, binstate.WithCompactionPolicy(binstate.CompactionPolicy{
			MaxWALBytes:   o.compaction.MaxWALBytes,
			MaxWALRecords: o.compaction.MaxWALRecords,
			MaxSuperseded: o.compaction.MaxSuperseded,
		}))
	}

	result, err := binstate.OpenStore(directory, inner...)
	if err != nil {
		report := BinaryOpenReport{}
		if binaryErrIsRepairRequired(err) {
			report.Disposition = BinaryOpenRepairRequired
		}
		if errors.Is(err, ErrBinaryFilesystemUnsupported) {
			report.Filesystem = BinaryFilesystemUnsupported
		}
		return BinaryOpenResult{Report: report}, err
	}
	filesystem := BinaryFilesystemVerifiedLocal
	if o.ephemeral {
		filesystem = BinaryFilesystemUnverifiedEphemeral
	}
	return BinaryOpenResult{
		Store:  &BinaryStore{inner: result.Store, filesystem: filesystem},
		Report: binaryOpenReportFrom(result.Report, filesystem),
	}, nil
}

// binaryErrIsRepairRequired classifies an open failure as a verified
// stored-byte contradiction (the RepairRequired disposition) as opposed to
// an environmental refusal (busy, permission, filesystem, options). The
// traversal is safe: every error on this path is library- or OS-owned.
func binaryErrIsRepairRequired(err error) bool {
	for _, class := range []error{
		ErrBinaryCorrupt,
		ErrBinaryChecksum,
		ErrBinarySequence,
		ErrBinaryNonCanonical,
		ErrBinarySnapshotInvalid,
		ErrBinaryDuplicateCheckpointID,
		ErrBinaryIdentityMismatch,
		ErrBinaryBadMagic,
		ErrBinaryIdentityDigest,
		ErrBinaryReservedBits,
	} {
		if errors.Is(err, class) {
			return true
		}
	}
	return false
}

func binaryOpenReportFrom(r binstate.OpenReport, filesystem BinaryFilesystemStatus) BinaryOpenReport {
	disposition := BinaryOpenUnknown
	switch r.Disposition {
	case binstate.OpenClean:
		disposition = BinaryOpenClean
	case binstate.OpenRecoveredTail:
		disposition = BinaryOpenRecoveredTail
	}
	return BinaryOpenReport{
		Disposition:    disposition,
		Filesystem:     filesystem,
		Generation:     r.Generation,
		LastRecord:     r.LastRecord,
		ValidWALBytes:  r.ValidWALBytes,
		TruncatedBytes: r.TruncatedBytes,
		OrphanFiles:    r.OrphanFiles,
		TargetMajor:    1,
		TargetMinor:    0,
	}
}

// Save appends one snapshot as a WAL upsert record under the configured
// sync policy (ADR 0011 B.1). A zero SavedAt is stamped with the store
// clock, matching JSONLStore. Validation and encode errors leave the store
// ACTIVE with no bytes written; write/sync errors are ambiguous and poison
// the store (ErrBinaryNeedsRecovery until close/reopen).
func (bs *BinaryStore) Save(ctx context.Context, snap StreamSnapshot) error {
	// The conversion is pointer-only and remains on this call's stack. The
	// internal store consumes it synchronously before returning, including
	// before releasing its append mutex for long auto-compaction copy phases.
	// A store-wide wrapper scratch lock would otherwise serialize concurrent
	// public Saves across that intentionally unlocked maintenance window.
	var converted format.Snapshot
	binarySnapshotInto(&converted, &snap)
	return bs.inner.Save(ctx, &converted)
}

// Load returns the most recently saved snapshot for id, or (nil, nil) when
// no record exists. The indexed record is re-verified end to end before it
// is trusted; a proven stored-byte contradiction poisons the store, while
// transient read faults return an ordinary error without poisoning.
func (bs *BinaryStore) Load(ctx context.Context, id StreamID) (*StreamSnapshot, error) {
	snap, err := bs.inner.Load(ctx, binaryIdentityFrom(id))
	if err != nil || snap == nil {
		return nil, err
	}
	return streamSnapshotFromBinary(snap), nil
}

// Close releases the data and directory descriptors and the exclusive lock
// last. Close on a poisoned store still releases resources but returns
// ErrBinaryNeedsRecovery joined with any close errors. A second Close
// returns ErrBinaryClosed.
func (bs *BinaryStore) Close() error {
	return bs.inner.Close()
}

// Health returns the bounded store health snapshot. It is available in
// every store state, including poisoned and closed.
func (bs *BinaryStore) Health() BinaryStoreHealth {
	h := bs.inner.Health()
	return BinaryStoreHealth{
		Poisoned:             h.Poisoned,
		Fatal:                binaryDiagnosticFrom(h.Fatal),
		FatalCount:           h.FatalCount,
		FatalCountSaturated:  h.FatalSaturated,
		Maintenance:          binaryDiagnosticFrom(h.Maintenance),
		MaintenanceCount:     h.MaintenanceCount,
		MaintenanceSaturated: h.MaintenanceSaturated,
		Cleanup:              binaryDiagnosticFrom(h.Cleanup),
		CleanupCount:         h.CleanupCount,
		CleanupSaturated:     h.CleanupSaturated,
	}
}

// Report returns the open report captured at OpenBinaryStore, including
// the B.4 filesystem status the open proved.
func (bs *BinaryStore) Report() BinaryOpenReport {
	return binaryOpenReportFrom(bs.inner.Report(), bs.filesystem)
}

func binaryDiagnosticFrom(d binstate.Diagnostic) BinaryDiagnostic {
	return BinaryDiagnostic{
		Code:       d.Code,
		Operation:  d.Op,
		File:       d.File,
		Offset:     d.Offset,
		Message:    d.Message,
		MessageCut: d.MessageCut,
	}
}

// binaryIdentityFrom converts a StreamID into the codec identity. Both are
// six raw-string fields; the strings are shared, not copied.
func binaryIdentityFrom(id StreamID) format.Identity {
	return format.Identity{
		OrgID:       id.OrgID,
		AssetID:     id.AssetID,
		CameraID:    id.CameraID,
		ZoneID:      id.ZoneID,
		ObjectClass: id.ObjectClass,
		TrackID:     id.TrackID,
	}
}

// binarySnapshotInto converts a StreamSnapshot into dst field-for-field.
// Writing into a caller-owned destination keeps the warm Save path
// allocation-free.
func binarySnapshotInto(dst *format.Snapshot, s *StreamSnapshot) {
	*dst = format.Snapshot{
		SavedAt:      s.SavedAt,
		LastFiredAt:  s.LastFiredAt,
		AbsentSince:  s.AbsentSince,
		PresentSince: s.PresentSince,
		LastSampleAt: s.LastSampleAt,

		AdapterState:   s.AdapterState,
		SmootherState:  s.SmootherState,
		EstimatorState: s.EstimatorState,

		Identity:    binaryIdentityFrom(s.StreamID),
		LastEventID: s.LastEventID,

		NaNInfSampleCount:     s.NaNInfSampleCount,
		OutOfOrderSampleCount: s.OutOfOrderSampleCount,
		ComponentFaultCount:   s.ComponentFaultCount,
		Sequence:              s.Sequence,
		EMAValue:              s.EMAValue,
		State:                 int32(s.State),
		GoneSent:              s.GoneSent,
		PreRollCount:          int64(s.PreRollCount),
		Version:               int32(s.Version),

		EvidenceAt:             s.EvidenceAt,
		LastKnownEvidenceAt:    s.LastKnownEvidenceAt,
		UnknownSince:           s.UnknownSince,
		UnknownCount:           s.UnknownCount,
		KnownRecoveryCount:     s.KnownRecoveryCount,
		InvalidValidityCount:   s.InvalidValidityCount,
		OutOfOrderUnknownCount: s.OutOfOrderUnknownCount,
		Evidence:               uint8(s.Evidence),
		HasKnownEvidence:       s.HasKnownEvidence,
	}
}

// streamSnapshotFromBinary converts a decoded codec snapshot back into the
// root snapshot. A writable store never round-trips unknown optional TLVs
// (they refuse the open per A.5), so no extension data can be dropped here.
func streamSnapshotFromBinary(s *format.Snapshot) *StreamSnapshot {
	return &StreamSnapshot{
		SavedAt:      s.SavedAt,
		LastFiredAt:  s.LastFiredAt,
		AbsentSince:  s.AbsentSince,
		PresentSince: s.PresentSince,
		LastSampleAt: s.LastSampleAt,

		AdapterState:   s.AdapterState,
		SmootherState:  s.SmootherState,
		EstimatorState: s.EstimatorState,

		StreamID: StreamID{
			OrgID:       s.Identity.OrgID,
			AssetID:     s.Identity.AssetID,
			CameraID:    s.Identity.CameraID,
			ZoneID:      s.Identity.ZoneID,
			ObjectClass: s.Identity.ObjectClass,
			TrackID:     s.Identity.TrackID,
		},
		LastEventID: s.LastEventID,

		NaNInfSampleCount:     s.NaNInfSampleCount,
		OutOfOrderSampleCount: s.OutOfOrderSampleCount,
		ComponentFaultCount:   s.ComponentFaultCount,
		Sequence:              s.Sequence,
		EMAValue:              s.EMAValue,
		State:                 State(s.State),
		GoneSent:              s.GoneSent,
		PreRollCount:          int(s.PreRollCount),
		Version:               int(s.Version),

		EvidenceAt:             s.EvidenceAt,
		LastKnownEvidenceAt:    s.LastKnownEvidenceAt,
		UnknownSince:           s.UnknownSince,
		UnknownCount:           s.UnknownCount,
		KnownRecoveryCount:     s.KnownRecoveryCount,
		InvalidValidityCount:   s.InvalidValidityCount,
		OutOfOrderUnknownCount: s.OutOfOrderUnknownCount,
		Evidence:               EvidenceStatus(s.Evidence),
		HasKnownEvidence:       s.HasKnownEvidence,
	}
}

// BinaryReaderOption configures OpenBinaryReader. The v0.10.0 surface
// defines no exported options; the variadic parameter is the Appendix C
// shape and the extension point for later read-only knobs.
type BinaryReaderOption func(*binaryReaderOptions)

type binaryReaderOptions struct{}

// BinaryReaderResult pairs the reader with its open report. Reader is
// non-nil if and only if OpenBinaryReader returned a nil error.
type BinaryReaderResult struct {
	Reader *BinaryReader
	Report BinaryOpenReport
}

// BinaryReader is the read-only binary store surface (ADR 0011
// Appendix C): shared advisory lock, full-file verification on open, and
// verified point loads. It backs library-level inspection beside the
// `dwellfsm state` tooling.
//
// BinaryReader deliberately does NOT implement StateStore — it has no
// Save — so a read-only open cannot be bound to a Runtime even by
// mistake: the read-only mode is the only one permitted to tolerate
// unknown optional TLVs per A.5, and a writable binding must never
// round-trip bytes it cannot preserve. This non-implementation is pinned
// by test.
type BinaryReader struct {
	inner *binstate.Reader
}

// OpenBinaryReader opens the binary store read-only under the shared
// advisory lock: an exclusive writer holds the store exclusively, so a
// live BinaryStore makes this ErrBinaryBusy, and a shared reader in turn
// excludes a writer for its lifetime. The same constructor invariant as
// OpenBinaryStore applies: error == nil if and only if Result.Reader is
// non-nil. The open never mutates the store — a torn final WAL suffix is
// reported as BinaryOpenRecoveredTail with exact byte accounting, but the
// file is left untouched (writable truncation is OpenBinaryStore's
// recovery duty).
func OpenBinaryReader(directory string, opts ...BinaryReaderOption) (BinaryReaderResult, error) {
	var o binaryReaderOptions
	for _, opt := range opts {
		opt(&o)
	}
	result, err := binstate.OpenReader(directory)
	if err != nil {
		report := BinaryOpenReport{}
		if binaryErrIsRepairRequired(err) {
			report.Disposition = BinaryOpenRepairRequired
		}
		return BinaryReaderResult{Report: report}, err
	}
	return BinaryReaderResult{
		Reader: &BinaryReader{inner: result.Reader},
		Report: binaryOpenReportFrom(result.Report, BinaryFilesystemUnverifiedReadOnly),
	}, nil
}

// Load returns the most recently saved snapshot for id, or (nil, nil) when
// no record exists. The indexed record is re-verified end to end before it
// is trusted; a proven stored-byte contradiction latches the reader fatal
// (later operations fail fast), while transient read faults return an
// ordinary error.
//
// A record carrying unknown optional TLV extensions (a newer state minor,
// tolerated read-only per A.5) is refused with ErrBinaryUnsupportedVersion
// rather than silently dropping the extension bytes: StreamSnapshot cannot
// represent them, and no reader may silently discard bytes. Use
// `dwellfsm state inspect/export` for those stores.
func (br *BinaryReader) Load(ctx context.Context, id StreamID) (*StreamSnapshot, error) {
	snap, err := br.inner.Load(ctx, binaryIdentityFrom(id))
	if err != nil || snap == nil {
		return nil, err
	}
	if len(snap.Extensions) > 0 {
		return nil, fmt.Errorf("%w: record for %s carries %d unknown optional extension(s) that StreamSnapshot cannot represent; use dwellfsm state inspect/export",
			ErrBinaryUnsupportedVersion, id, len(snap.Extensions))
	}
	return streamSnapshotFromBinary(snap), nil
}

// Report returns the open report captured at OpenBinaryReader.
func (br *BinaryReader) Report() BinaryOpenReport {
	return binaryOpenReportFrom(br.inner.Report(), BinaryFilesystemUnverifiedReadOnly)
}

// Close releases the descriptors and the shared advisory lock. A second
// Close returns ErrBinaryClosed.
func (br *BinaryReader) Close() error {
	return br.inner.Close()
}
