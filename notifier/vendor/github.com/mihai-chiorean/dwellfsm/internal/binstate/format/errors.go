package format

import "errors"

// Codec-layer sentinel errors. When the public BinaryStore API ships (slice
// 3+), the root package wraps these into the ADR 0011 ErrBinary* names; until
// then these are the authority for codec-layer failure classes. Every returned
// error wraps exactly one sentinel so callers classify with errors.Is.
var (
	// ErrBadMagic reports a wrong CURRENT, container, record, trailer, or
	// footer magic (ADR 0011 ErrBinaryBadMagic).
	ErrBadMagic = errors.New("binstate/format: bad magic")

	// ErrUnsupportedVersion reports an unknown container/envelope minor, any
	// unsupported major, a state minimum-reader requirement above this
	// reader, an unknown record kind, an unknown required TLV, or a writable
	// decode of a record whose unknown optional TLVs cannot be preserved
	// (ADR 0011 ErrBinaryUnsupportedVersion).
	ErrUnsupportedVersion = errors.New("binstate/format: unsupported version")

	// ErrReservedBits reports non-zero reserved bytes, reserved flag bits, or
	// reserved presence bits (ADR 0011 ErrBinaryReservedBits).
	ErrReservedBits = errors.New("binstate/format: reserved bits set")

	// ErrLimit reports a declared payload/blob/extension/key/index length or
	// count exceeding a configured or hard limit. It is always returned
	// before the corresponding allocation (ADR 0011 ErrBinaryLimit).
	ErrLimit = errors.New("binstate/format: limit exceeded")

	// ErrChecksum reports a CRC-32C mismatch in a complete structure
	// (ADR 0011 ErrBinaryChecksum).
	ErrChecksum = errors.New("binstate/format: checksum mismatch")

	// ErrCorrupt reports a structural framing contradiction in a complete
	// buffer: short fixed regions, trailer complement mismatch, or declared
	// lengths that do not add up (ADR 0011 ErrBinaryCorrupt). Torn-tail
	// classification is the file layer's job (slice 3): this codec only sees
	// complete buffers handed to it.
	ErrCorrupt = errors.New("binstate/format: corrupt structure")

	// ErrNonCanonical reports a decodable but non-canonical encoding:
	// nanoseconds out of range, a set presence bit decoding to the zero
	// instant, an unset bit with present bytes, blob presence/length
	// mismatch, unsorted/duplicate TLVs, or trailing bytes
	// (ADR 0011 ErrBinaryNonCanonical).
	ErrNonCanonical = errors.New("binstate/format: non-canonical encoding")

	// ErrSnapshotInvalid reports semantically invalid logical state on encode
	// or decode: bad version/state enum, non-finite EMA, negative pre-roll,
	// reserved identity separators, or an out-of-range instant
	// (ADR 0011 ErrBinarySnapshotInvalid).
	ErrSnapshotInvalid = errors.New("binstate/format: invalid snapshot")

	// ErrSequence reports a zero record sequence at the envelope layer.
	// Contiguity and duplicate checks are container-scan duties (slice 2)
	// (ADR 0011 ErrBinarySequence).
	ErrSequence = errors.New("binstate/format: invalid record sequence")

	// ErrIdentityDigest reports that a recomputed identity digest differs
	// from the digest a record header claims
	// (ADR 0011 ErrBinaryIdentityDigest).
	ErrIdentityDigest = errors.New("binstate/format: identity digest mismatch")

	// ErrDigestCollisionLimit reports that inserting one more identity under
	// a single 128-bit digest would exceed the configured collision-chain
	// cap. It is returned before any arena or chain growth
	// (ADR 0011 ErrBinaryDigestCollisionLimit).
	ErrDigestCollisionLimit = errors.New("binstate/format: digest collision chain limit")
)
