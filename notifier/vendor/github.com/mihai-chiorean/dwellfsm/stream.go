package dwellfsm

import (
	"crypto/sha256"
	"encoding/hex"
	"fmt"
	"strconv"
	"strings"
)

// MaxStreamKeyBytes bounds the raw byte length of StreamID.Key(). StreamID
// strings may contain invalid UTF-8; Validate enforces separators and size,
// not text encoding. The JSON snapshot boundary is intentionally narrower:
// StreamSnapshot.MarshalJSON and JSONLStore reject malformed UTF-8 rather than
// persist a replacement-character identity. Besides limiting untrusted
// wire/config cardinality, this keeps event-ID generation inside its fixed
// stack buffer on the transition hot path.
const MaxStreamKeyBytes = 192

// StreamID identifies, in one value, both the tenant a stream belongs to and
// the logical stream itself.
//
// The fields split into two groups:
//
//   - Tenancy: OrgID and AssetID. These say which customer/organization and
//     which physical asset (a store, a fridge, a site) the stream belongs to.
//     They exist so a multi-tenant deployment — ShelfWatch running many stores,
//     each with many fridges — can route, partition, and bill events without
//     parsing the stream fields. They are not part of the stream's signal; they
//     are the address of the tenant that owns it.
//
//   - Stream: CameraID, ZoneID, ObjectClass, and TrackID. These identify one
//     (camera, zone, object class) triple within an asset, optionally narrowed
//     to a single upstream track. This is the unit the FSM actually runs on.
//
// One StreamID type carries both groups deliberately: the tenancy prefix and
// the stream suffix together form a single globally unique identity, which is
// what Key, String, and the derived EventID hash over.
//
// Zero-value StreamID (all fields empty) is valid and represents a single
// anonymous stream — the v0 single-machine use case. In that mode the library
// emits events with a zero StreamID and an empty EventID; configure a Machine
// with [WithStreamID] to opt into stamped identity and deterministic EventIDs.
type StreamID struct {
	// OrgID identifies the tenant (organization/customer) that owns the stream.
	// Tenancy, not signal. E.g. "acme-foods". Empty in anonymous v0 mode.
	OrgID string
	// AssetID identifies the physical asset within the org — a store, a fridge,
	// a site. Tenancy, not signal. E.g. "store-12-fridge-3". Empty in v0 mode.
	AssetID string
	// CameraID identifies the physical camera. E.g. "cam-front-door".
	CameraID string
	// ZoneID identifies the monitoring zone within the camera's field of view.
	// E.g. "driveway", "zone-3".
	ZoneID string
	// ObjectClass is the detector class being tracked. E.g. "motorcycle", "person".
	ObjectClass string
	// TrackID is an optional per-object track identifier from an upstream tracker
	// (ByteTrack, DeepSORT). Empty string means zone-level tracking (not per-track).
	TrackID string
}

// Key returns a canonical string representation suitable for use as a map key
// and as input to hash functions. The format is stable:
//
//	"{OrgID}/{AssetID}/{CameraID}/{ZoneID}/{ObjectClass}/{TrackID}"
//
// The tenancy prefix (org/asset) precedes the stream fields
// (camera/zone/objectclass/track), so keys sort and group by tenant.
//
// [StreamID.Validate] rejects ambiguous separators: "/" is forbidden outside
// CameraID, and "|" is forbidden everywhere because it delimits EventID input.
// CameraID may embed "/" per config/fleet's "site/camera-name:model"
// convention. Treat Key output as an opaque token rather than parsing it.
func (s StreamID) Key() string {
	var b strings.Builder
	// Pre-size for the six fields plus the five separators to avoid regrowth.
	b.Grow(len(s.OrgID) + len(s.AssetID) + len(s.CameraID) +
		len(s.ZoneID) + len(s.ObjectClass) + len(s.TrackID) + 5)
	b.WriteString(s.OrgID)
	b.WriteByte('/')
	b.WriteString(s.AssetID)
	b.WriteByte('/')
	b.WriteString(s.CameraID)
	b.WriteByte('/')
	b.WriteString(s.ZoneID)
	b.WriteByte('/')
	b.WriteString(s.ObjectClass)
	b.WriteByte('/')
	b.WriteString(s.TrackID)
	return b.String()
}

// Validate checks the canonical identity contract used by Key, RuntimeConfig
// overrides, persistence compaction, and EventID generation. It does not
// require valid UTF-8; JSON persistence performs that format-specific check.
// Validate is allocation-free for valid IDs. The zero StreamID is valid.
func (s StreamID) Validate() error {
	fields := [...]struct {
		name       string
		value      string
		allowSlash bool
	}{
		{"OrgID", s.OrgID, false},
		{"AssetID", s.AssetID, false},
		{"CameraID", s.CameraID, true},
		{"ZoneID", s.ZoneID, false},
		{"ObjectClass", s.ObjectClass, false},
		{"TrackID", s.TrackID, false},
	}
	keyBytes := len(fields) - 1
	for i := range fields {
		field := fields[i]
		keyBytes += len(field.value)
		if strings.Contains(field.value, "|") || (!field.allowSlash && strings.Contains(field.value, "/")) {
			return fmt.Errorf("dwellfsm: StreamID.%s contains a reserved separator", field.name)
		}
	}
	if keyBytes > MaxStreamKeyBytes {
		return fmt.Errorf("dwellfsm: StreamID key is %d bytes; maximum is %d", keyBytes, MaxStreamKeyBytes)
	}
	return nil
}

// ParseStreamKey parses the canonical six-field form produced by
// [StreamID.Key]. CameraID may contain slashes, so parsing anchors the two
// tenancy fields on the left and the three trailing stream fields on the
// right. Legacy four-field keys are intentionally rejected.
func ParseStreamKey(key string) (StreamID, error) {
	parts := strings.Split(key, "/")
	if len(parts) < 6 {
		return StreamID{}, fmt.Errorf("dwellfsm: stream key must use canonical org/asset/camera/zone/objectclass/track form")
	}
	suffix := len(parts) - 3
	id := StreamID{
		OrgID:       parts[0],
		AssetID:     parts[1],
		CameraID:    strings.Join(parts[2:suffix], "/"),
		ZoneID:      parts[suffix],
		ObjectClass: parts[suffix+1],
		TrackID:     parts[suffix+2],
	}
	if err := id.Validate(); err != nil {
		return StreamID{}, err
	}
	return id, nil
}

// String implements fmt.Stringer. Returns the same value as Key for logging.
func (s StreamID) String() string {
	return s.Key()
}

// IsZero reports whether every field — tenancy and stream — is empty, i.e. the
// anonymous single-stream mode in which the library emits a zero StreamID and
// an empty EventID.
func (s StreamID) IsZero() bool {
	return s == StreamID{}
}

// eventIDInto computes a deterministic EventID for deduplication and idempotent
// retry, writing 32 ASCII hex characters directly into dst. The ID is the
// first 128 bits of SHA-256 over the canonical fields of the event.
//
// Inputs: StreamID canonical fields (the same org/asset/camera/zone/objectclass/track
// ordering Key() produces), Sequence (decimal), At.UnixNano() (decimal),
// Kind.String(). All fields that distinguish one event from another.
//
// The input is built with strconv.Append* into a stack-allocated buffer to
// avoid fmt.Sprintf and []byte(string) allocations on the event hot path. The
// 32-byte hex output is written into caller-provided scratch. Runtime converts
// that result to one owned string before delivery; lower-level tests may use
// the scratch form directly.
func eventIDInto(dst *[32]byte, streamID StreamID, seq uint64, atNano int64, kind EventKind) {
	// 256 bytes covers typical IDs without escaping to the heap.
	// Capacity breakdown: ~90 StreamID key (6 fields) + 20 seq + 20 nano +
	// 10 kind + separators.
	var buf [256]byte
	b := buf[:0]

	// Hash over the canonical field ordering — must match StreamID.Key().
	b = append(b, streamID.OrgID...)
	b = append(b, '/')
	b = append(b, streamID.AssetID...)
	b = append(b, '/')
	b = append(b, streamID.CameraID...)
	b = append(b, '/')
	b = append(b, streamID.ZoneID...)
	b = append(b, '/')
	b = append(b, streamID.ObjectClass...)
	b = append(b, '/')
	b = append(b, streamID.TrackID...)
	b = append(b, '|')
	b = strconv.AppendUint(b, seq, 10)
	b = append(b, '|')
	b = strconv.AppendInt(b, atNano, 10)
	b = append(b, '|')
	b = append(b, kind.String()...)

	h := sha256.Sum256(b)
	hex.Encode(dst[:], h[:16]) // 16 raw bytes -> 32 hex chars
}

// eventID is a thin wrapper kept for internal tests and any caller that still
// wants a freshly allocated string. The Runtime hot path uses eventIDInto
// directly to avoid the allocation. Returns a 32-character lowercase hex string.
func eventID(streamID StreamID, seq uint64, atNano int64, kind EventKind) string {
	var buf [32]byte
	eventIDInto(&buf, streamID, seq, atNano, kind)
	return string(buf[:])
}
