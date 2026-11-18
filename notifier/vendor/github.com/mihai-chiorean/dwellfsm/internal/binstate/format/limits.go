package format

import "fmt"

// Hard implementation limits from the ADR 0011 resource-budget table. A
// configured limit may never exceed its hard cap; raising a hard cap requires
// a new format/implementation review.
const (
	// HardMaxRecordPayload caps one record payload (default 16 MiB).
	HardMaxRecordPayload = 64 << 20
	// HardMaxComponentBlob caps one component blob (default 4 MiB).
	HardMaxComponentBlob = 32 << 20
	// HardMaxExtensionsTotal caps the whole extension area (default 4 MiB).
	HardMaxExtensionsTotal = 16 << 20
	// HardMaxLastEventID caps LastEventID bytes (default 1 KiB).
	HardMaxLastEventID = 65535
	// HardMaxIndexedIdentities caps live indexed identities (default 2^20).
	HardMaxIndexedIdentities = 16_777_216
	// HardMaxDigestChain caps identities sharing one 128-bit digest
	// (default 4).
	HardMaxDigestChain = 64

	// MaxStreamKeyBytes is the existing canonical stream-key bound: the six
	// raw identity fields plus five separator bytes. It is fixed at both
	// encode and decode and is not configurable.
	MaxStreamKeyBytes = 192
	// MaxFramedKeyBytes bounds one length-framed identity copy: six uint16
	// length prefixes (12 bytes) plus at most MaxStreamKeyBytes-5 field
	// bytes.
	MaxFramedKeyBytes = 12 + MaxStreamKeyBytes - 5
)

// Default limits (the ADR "default limit" column).
const (
	DefaultMaxRecordPayload      = 16 << 20
	DefaultMaxComponentBlob      = 4 << 20
	DefaultMaxExtensionsTotal    = 4 << 20
	DefaultMaxLastEventID        = 1024
	DefaultMaxIndexedIdentities  = 1_048_576
	DefaultMaxDigestChainEntries = 4
)

// Limits carries the configurable decoder-safety bounds checked before every
// allocation. These are safety limits, not tenant quotas. The zero value of a
// field means "use the default"; an explicit value must lie in
// [1, hard cap]. Use Validate before trusting caller-supplied values.
type Limits struct {
	// MaxRecordPayload bounds one record payload, checked from the record
	// header before payload allocation.
	MaxRecordPayload uint32
	// MaxComponentBlob bounds one component blob, checked from the fixed
	// state prefix.
	MaxComponentBlob uint32
	// MaxExtensionsTotal bounds the whole extension area, checked from the
	// fixed state prefix.
	MaxExtensionsTotal uint32
	// MaxLastEventID bounds LastEventID, checked from the fixed state prefix.
	MaxLastEventID uint32
	// MaxIndexedIdentities bounds live identities, checked before inserting
	// an index entry.
	MaxIndexedIdentities int
	// MaxDigestChain bounds entries sharing one 128-bit digest, checked
	// before collision-chain growth.
	MaxDigestChain int
}

// DefaultLimits returns the ADR default-limit column.
func DefaultLimits() Limits {
	return Limits{
		MaxRecordPayload:     DefaultMaxRecordPayload,
		MaxComponentBlob:     DefaultMaxComponentBlob,
		MaxExtensionsTotal:   DefaultMaxExtensionsTotal,
		MaxLastEventID:       DefaultMaxLastEventID,
		MaxIndexedIdentities: DefaultMaxIndexedIdentities,
		MaxDigestChain:       DefaultMaxDigestChainEntries,
	}
}

// Validate rejects any explicit limit above its hard cap or below 1 after
// zero-value default expansion, and rejects a negative count outright.
func (l Limits) Validate() error {
	n := l.normalized()
	// A fixed-size array keeps Validate allocation-free: it runs inside the
	// gated zero-alloc encode path.
	checks := [...]struct {
		name  string
		value uint64
		hard  uint64
	}{
		{"MaxRecordPayload", uint64(n.MaxRecordPayload), HardMaxRecordPayload},
		{"MaxComponentBlob", uint64(n.MaxComponentBlob), HardMaxComponentBlob},
		{"MaxExtensionsTotal", uint64(n.MaxExtensionsTotal), HardMaxExtensionsTotal},
		{"MaxLastEventID", uint64(n.MaxLastEventID), HardMaxLastEventID},
	}
	for _, c := range checks {
		if c.value == 0 || c.value > c.hard {
			return fmt.Errorf("%w: %s=%d outside [1,%d]", ErrLimit, c.name, c.value, c.hard)
		}
	}
	if n.MaxIndexedIdentities < 1 || n.MaxIndexedIdentities > HardMaxIndexedIdentities {
		return fmt.Errorf("%w: MaxIndexedIdentities=%d outside [1,%d]",
			ErrLimit, n.MaxIndexedIdentities, HardMaxIndexedIdentities)
	}
	if n.MaxDigestChain < 1 || n.MaxDigestChain > HardMaxDigestChain {
		return fmt.Errorf("%w: MaxDigestChain=%d outside [1,%d]",
			ErrLimit, n.MaxDigestChain, HardMaxDigestChain)
	}
	return nil
}

// normalized expands zero-valued fields to their defaults. Negative counts are
// preserved so Validate can reject them.
func (l Limits) normalized() Limits {
	if l.MaxRecordPayload == 0 {
		l.MaxRecordPayload = DefaultMaxRecordPayload
	}
	if l.MaxComponentBlob == 0 {
		l.MaxComponentBlob = DefaultMaxComponentBlob
	}
	if l.MaxExtensionsTotal == 0 {
		l.MaxExtensionsTotal = DefaultMaxExtensionsTotal
	}
	if l.MaxLastEventID == 0 {
		l.MaxLastEventID = DefaultMaxLastEventID
	}
	if l.MaxIndexedIdentities == 0 {
		l.MaxIndexedIdentities = DefaultMaxIndexedIdentities
	}
	if l.MaxDigestChain == 0 {
		l.MaxDigestChain = DefaultMaxDigestChainEntries
	}
	return l
}
