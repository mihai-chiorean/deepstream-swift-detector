package format

import (
	"crypto/sha256"
	"fmt"
	"strings"
)

// Identity mirrors dwellfsm.StreamID's six raw-string fields. Fields are raw
// Go-string bytes, not UTF-8: the shared in-process contract permits arbitrary
// bytes, and this codec must not narrow it. Validation enforces the reserved
// separators and the canonical key-byte bound only.
type Identity struct {
	OrgID       string
	AssetID     string
	CameraID    string
	ZoneID      string
	ObjectClass string
	TrackID     string
}

// Validate mirrors dwellfsm.StreamID.Validate exactly: "|" is forbidden in
// every field, "/" is forbidden outside CameraID, and the canonical key (six
// fields plus five separators) is at most MaxStreamKeyBytes. Parity with the
// root implementation is pinned by an external test. Allocation-free for
// valid identities; the zero Identity is valid (the anonymous stream).
func (id Identity) Validate() error {
	fields := [...]struct {
		name       string
		value      string
		allowSlash bool
	}{
		{"OrgID", id.OrgID, false},
		{"AssetID", id.AssetID, false},
		{"CameraID", id.CameraID, true},
		{"ZoneID", id.ZoneID, false},
		{"ObjectClass", id.ObjectClass, false},
		{"TrackID", id.TrackID, false},
	}
	keyBytes := len(fields) - 1
	for i := range fields {
		field := fields[i]
		keyBytes += len(field.value)
		if strings.Contains(field.value, "|") || (!field.allowSlash && strings.Contains(field.value, "/")) {
			return fmt.Errorf("%w: identity %s contains a reserved separator", ErrSnapshotInvalid, field.name)
		}
	}
	if keyBytes > MaxStreamKeyBytes {
		return fmt.Errorf("%w: identity key is %d bytes; maximum is %d",
			ErrLimit, keyBytes, MaxStreamKeyBytes)
	}
	return nil
}

// FramedKeyLen returns the exact length-framed key size for id: six uint16
// length prefixes plus the raw field bytes.
func (id Identity) FramedKeyLen() int {
	return 12 + len(id.OrgID) + len(id.AssetID) + len(id.CameraID) +
		len(id.ZoneID) + len(id.ObjectClass) + len(id.TrackID)
}

// AppendFramedKey appends the digest/index key input for id: six repetitions
// of `uint16 length || raw string bytes` in OrgID, AssetID, CameraID, ZoneID,
// ObjectClass, TrackID order (ADR 0011 A.3). Callers must Validate first; a
// valid identity's framed key is at most MaxFramedKeyBytes.
func (id Identity) AppendFramedKey(dst []byte) []byte {
	for _, field := range [...]string{
		id.OrgID, id.AssetID, id.CameraID, id.ZoneID, id.ObjectClass, id.TrackID,
	} {
		// Valid fields are < 188 bytes, so uint16 framing cannot truncate.
		dst = append(dst, byte(len(field)), byte(len(field)>>8))
		dst = append(dst, field...)
	}
	return dst
}

// Digest returns the record-header key digest: the first 128 bits of SHA-256
// over the length-framed identity. It is an index accelerator only — full
// identity comparison always resolves a digest hit, so a collision can never
// alias tenants. Allocation-free: the framed key is built in a stack buffer.
func (id Identity) Digest() [16]byte {
	var buf [MaxFramedKeyBytes]byte
	framed := id.AppendFramedKey(buf[:0])
	sum := sha256.Sum256(framed)
	return [16]byte(sum[0:16])
}
