package binstate

import "errors"

// File-layer sentinel errors. Codec-layer failure classes (bad magic,
// checksum, corrupt framing, non-canonical encoding, unsupported version,
// limits, sequence, identity digest) reuse the internal/binstate/format
// sentinels so callers classify one taxonomy with errors.Is; the sentinels
// below are the failure classes that only exist at the file layer. When the
// public BinaryStore/BinaryReader API ships (slice 3+), the root package
// wraps these into the ADR 0011 ErrBinary* names.
var (
	// ErrBusy reports that the store's advisory LOCK is exclusively held —
	// a writable owner is active — so a shared read-only open must not
	// proceed (ADR 0011 ErrBinaryBusy).
	ErrBusy = errors.New("binstate: store lock is exclusively held")

	// ErrManifest reports a missing or size-invalid CURRENT manifest, or a
	// CURRENT that names a checkpoint/WAL file which does not exist:
	// generation selection is impossible and normal open never guesses from
	// directory contents (ADR 0011 ErrBinaryManifest).
	ErrManifest = errors.New("binstate: invalid store manifest")

	// ErrPathUnsafe reports a store path component or managed file that is
	// a symlink, hard link, non-regular file, or on the wrong device. The
	// open is refused before reading any content (ADR 0011
	// ErrBinaryPathUnsafe).
	ErrPathUnsafe = errors.New("binstate: unsafe store path")

	// ErrIdentityMismatch reports that an indexed entry resolved to a
	// record whose verified identity or sequence contradicts the index —
	// a damaged index/record pairing, distinct from an ordinary digest
	// collision (which full-identity comparison resolves silently)
	// (ADR 0011 ErrBinaryIdentityMismatch).
	ErrIdentityMismatch = errors.New("binstate: indexed identity mismatch")

	// ErrDuplicateCheckpointID reports one full six-field identity
	// occurring twice in a single checkpoint. WAL identity repetition is
	// legal upsert semantics; checkpoint repetition is corruption even when
	// both records' bytes agree (ADR 0011 ErrBinaryDuplicateCheckpointID).
	ErrDuplicateCheckpointID = errors.New("binstate: duplicate checkpoint identity")

	// ErrClosed reports a Load/iterate/Close call on an already-closed
	// Reader (ADR 0011 ErrBinaryClosed).
	ErrClosed = errors.New("binstate: reader is closed")

	// ErrLockUnsupported reports a platform without the tested no-follow
	// dirfd path layer and shared/exclusive advisory locking. Per the ADR
	// 0011 B.4 support matrix only Linux is implemented; other platforms
	// fail closed rather than guessing semantics (ADR 0011
	// ErrBinaryLockUnsupported).
	ErrLockUnsupported = errors.New("binstate: platform lock/path layer unsupported")

	// ErrNeedsRecovery reports a store whose append or publication reached
	// an ambiguous or contradicted state: a partial/ambiguous append, a
	// failed sync, an uncertain manifest publication, or a post-open
	// stored-byte contradiction. The store is POISONED: every later
	// Save/Load fails fast with this error, Health and Close remain
	// available, and close/reopen performs prefix recovery (ADR 0011
	// ErrBinaryNeedsRecovery).
	ErrNeedsRecovery = errors.New("binstate: store needs close/reopen recovery")

	// ErrWrite reports a short or failed data write. The append boundary is
	// ambiguous — a returned write error does not prove the record is
	// absent — so the store is poisoned (ADR 0011 ErrBinaryWrite).
	ErrWrite = errors.New("binstate: store write failed")

	// ErrSync reports a failed file or directory sync: the named object was
	// not proven durable (ADR 0011 ErrBinarySync).
	ErrSync = errors.New("binstate: store sync failed")

	// ErrGenerationExhausted reports a writable open of a store whose
	// selected generation is MaxUint64: a writable path could require
	// publishing generation g+1, and generation arithmetic is checked,
	// never wrapped. Read-only tooling remains possible (ADR 0011
	// ErrBinaryGenerationExhausted).
	ErrGenerationExhausted = errors.New("binstate: store generation exhausted")

	// ErrJSONUnrepresentable reports a stored value the shipped snapshot
	// JSON contract cannot express at all: invalid UTF-8 in a StreamID
	// field or LastEventID. JSON export always fails on it, before any
	// output is created; no flag overrides it (ADR 0011
	// ErrBinaryJSONUnrepresentable).
	ErrJSONUnrepresentable = errors.New("binstate: value is not JSON-representable")

	// ErrJSONLossy reports a stored value existing JSON can only express
	// by dropping information: a non-nil empty component blob (omitempty
	// erases presence) or an unknown optional TLV. JSON export refuses by
	// default and proceeds only under the named --allow-lossy-* flags with
	// a typed report of every affected stream/field (ADR 0011
	// ErrBinaryJSONLossy).
	ErrJSONLossy = errors.New("binstate: value cannot round-trip JSON losslessly")

	// ErrToolUsage reports an offline-tool preflight refusal before any
	// filesystem mutation: a missing input or output, source equal to
	// destination, an output that already exists, or an unsupported
	// in-place request. Repair, compact, and import are output-only — they
	// never mutate the input store in place (ADR 0011 ErrBinaryToolUsage).
	ErrToolUsage = errors.New("binstate: tool usage error")

	// ErrFilesystemUnsupported reports a writable open on a filesystem
	// outside the ADR 0011 B.4 support matrix: durability guarantees are
	// never inferred from the POSIX surface alone, so writable open fails
	// closed on network/FUSE/overlay/unverified filesystems, and tmpfs is
	// writable only in explicit ephemeral mode with SyncNever. Read-only
	// access (OpenReader) remains possible (ADR 0011
	// ErrBinaryFilesystemUnsupported).
	ErrFilesystemUnsupported = errors.New("binstate: filesystem unsupported for writable store")
)
