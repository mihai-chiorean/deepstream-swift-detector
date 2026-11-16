package format

import (
	"encoding/binary"
	"fmt"
	"time"
)

// TLV extension mechanism (ADR 0011 A.5). Extensions are repeated TLVs:
// field_id uint16, flags uint16, length uint32, then length bytes. Field IDs
// may not repeat in one payload, TLVs are sorted by field ID, and zero-length
// TLVs are allowed. Flag bit 0 means required; all other flag bits are
// reserved zero.
const (
	tlvHeaderSize = 8

	// ExtensionFlagRequired marks a TLV a reader must understand to accept
	// the record. A reader verifies and skips an unknown optional TLV (in
	// read-only mode) but rejects an unknown required TLV in every mode.
	ExtensionFlagRequired uint16 = 1
)

// Extension is one decoded TLV. Value is an owned copy; nil and empty are
// equivalent for a zero-length TLV.
type Extension struct {
	ID    uint16
	Flags uint16
	Value []byte
}

// Required reports flag bit 0.
func (e Extension) Required() bool {
	return e.Flags&ExtensionFlagRequired != 0
}

// State schema 1.1 owns one required fixed-size observation-state extension.
// Unknown optional TLVs remain preserved only by the read-only surface.

func appendObservationStateExtension(dst []byte, s *Snapshot) []byte {
	var header [tlvHeaderSize]byte
	binary.LittleEndian.PutUint16(header[0:2], observationExtensionID)
	binary.LittleEndian.PutUint16(header[2:4], ExtensionFlagRequired)
	binary.LittleEndian.PutUint32(header[4:8], observationExtensionSize)
	dst = append(dst, header[:]...)

	var value [observationExtensionSize]byte
	value[0] = s.Evidence
	if s.HasKnownEvidence {
		value[2] = 1
	}
	binary.LittleEndian.PutUint64(value[8:16], s.UnknownCount)
	binary.LittleEndian.PutUint64(value[16:24], s.KnownRecoveryCount)
	binary.LittleEndian.PutUint64(value[24:32], s.InvalidValidityCount)
	binary.LittleEndian.PutUint64(value[32:40], s.OutOfOrderUnknownCount)
	for i, at := range [...]time.Time{s.EvidenceAt, s.LastKnownEvidenceAt, s.UnknownSince} {
		if at.IsZero() {
			continue
		}
		value[1] |= 1 << i
		off := 40 + i*timeValueSize
		binary.LittleEndian.PutUint64(value[off:off+8], uint64(at.Unix()))
		binary.LittleEndian.PutUint32(value[off+8:off+12], uint32(at.Nanosecond()))
	}
	return append(dst, value[:]...)
}

// walkExtensions validates an exact extension area WITHOUT allocating and
// invokes visit for each TLV with a sub-slice of buf (never a copy). Every
// TLV length is validated against the remaining area before slicing; IDs
// must be strictly ascending; reserved flag bits must be zero; the area
// must end exactly at a TLV boundary. It exists so callers can complete
// ALL structural and semantic validation before the first allocation
// (ADR 0011 bounded-decode rule).
func walkExtensions(buf []byte, visit func(id, flags uint16, value []byte) error) error {
	off := 0
	prev := -1
	for off < len(buf) {
		if len(buf)-off < tlvHeaderSize {
			return fmt.Errorf("%w: %d trailing extension bytes cannot hold a TLV header",
				ErrCorrupt, len(buf)-off)
		}
		id := binary.LittleEndian.Uint16(buf[off : off+2])
		flags := binary.LittleEndian.Uint16(buf[off+2 : off+4])
		length := binary.LittleEndian.Uint32(buf[off+4 : off+8])
		if flags&^ExtensionFlagRequired != 0 {
			return fmt.Errorf("%w: extension %d flags 0x%04x", ErrReservedBits, id, flags)
		}
		if uint64(length) > uint64(len(buf)-off-tlvHeaderSize) {
			return fmt.Errorf("%w: extension %d declares %d bytes with %d remaining",
				ErrCorrupt, id, length, len(buf)-off-tlvHeaderSize)
		}
		if prev >= 0 && uint16(prev) >= id {
			return fmt.Errorf("%w: extension IDs %d,%d not strictly ascending",
				ErrNonCanonical, uint16(prev), id)
		}
		if err := visit(id, flags, buf[off+tlvHeaderSize:off+tlvHeaderSize+int(length)]); err != nil {
			return err
		}
		prev = int(id)
		off += tlvHeaderSize + int(length)
	}
	return nil
}

// validateStateExtensions completes the v1 semantic refusal rules over an
// extension area with zero allocation: v1.0 defines no extension fields, so
// every TLV is unknown to this reader (A.5) — a required TLV is refused
// outright, and any TLV is refused in writable mode because a writable
// store cannot preserve it.
func validateStateExtensions(buf []byte, minor uint16, version int32, mode Mode) error {
	// Structural pass first so corruption anywhere in the area reports
	// ErrCorrupt/ErrNonCanonical with the same precedence the allocating
	// decoder historically had; only a structurally valid area proceeds to
	// the semantic refusal pass.
	if err := walkExtensions(buf, func(uint16, uint16, []byte) error { return nil }); err != nil {
		return err
	}
	foundObservation := false
	err := walkExtensions(buf, func(id, flags uint16, value []byte) error {
		if id == observationExtensionID {
			if foundObservation {
				return fmt.Errorf("%w: duplicate observation-state extension", ErrNonCanonical)
			}
			foundObservation = true
			if minor < 1 || version != 2 || flags != ExtensionFlagRequired {
				return fmt.Errorf("%w: observation-state extension requires snapshot v2 and state schema 1.1", ErrNonCanonical)
			}
			return validateObservationExtension(value)
		}
		if flags&ExtensionFlagRequired != 0 {
			return fmt.Errorf(
				"%w: extension %d is required but unknown to state schema %d.%d",
				ErrUnsupportedVersion, id, StateSchemaMajor, StateSchemaMinor,
			)
		}
		if mode == ModeWritable {
			return fmt.Errorf(
				"%w: extension %d is optional but unknown; a writable store cannot preserve it — open read-only or migrate via a capable writer",
				ErrUnsupportedVersion, id,
			)
		}
		return nil
	})
	if err != nil {
		return err
	}
	if version == 2 && !foundObservation {
		return fmt.Errorf("%w: snapshot v2 is missing required observation-state extension", ErrNonCanonical)
	}
	return nil
}

func validateObservationExtension(value []byte) error {
	if len(value) != observationExtensionSize {
		return fmt.Errorf("%w: observation-state extension is %d bytes, want %d", ErrNonCanonical, len(value), observationExtensionSize)
	}
	if value[1]&^byte(0x07) != 0 || value[2] > 1 {
		return fmt.Errorf("%w: observation-state flags are invalid", ErrReservedBits)
	}
	for _, b := range value[3:8] {
		if b != 0 {
			return fmt.Errorf("%w: observation-state reserved bytes are non-zero", ErrReservedBits)
		}
	}
	for i, name := range [...]string{"EvidenceAt", "LastKnownEvidenceAt", "UnknownSince"} {
		off := 40 + i*timeValueSize
		present := value[1]&(1<<i) != 0
		if !present {
			for _, b := range value[off : off+timeValueSize] {
				if b != 0 {
					return fmt.Errorf("%w: %s bytes set without presence", ErrNonCanonical, name)
				}
			}
			continue
		}
		sec := int64(binary.LittleEndian.Uint64(value[off : off+8]))
		nanos := binary.LittleEndian.Uint32(value[off+8 : off+12])
		if nanos > maxNanos || sec < minTimeSec || sec > maxTimeSec {
			return fmt.Errorf("%w: observation-state %s is out of range", ErrNonCanonical, name)
		}
		if time.Unix(sec, int64(nanos)).UTC().IsZero() {
			return fmt.Errorf("%w: observation-state %s presence encodes zero", ErrNonCanonical, name)
		}
	}
	return nil
}

// decodeExtensions parses a pre-validated exact extension area, copying
// values so the result does not alias buf. Callers must have run
// walkExtensions/validateStateExtensions first; structural errors here are
// therefore impossible for inputs that passed validation.
func decodeStateExtensions(buf []byte, snapshot *Snapshot) ([]Extension, error) {
	if len(buf) == 0 {
		return nil, nil
	}
	var exts []Extension
	err := walkExtensions(buf, func(id, flags uint16, value []byte) error {
		if id == observationExtensionID {
			decodeObservationExtension(value, snapshot)
			return nil
		}
		var v []byte
		if len(value) > 0 {
			v = make([]byte, len(value))
			copy(v, value)
		}
		exts = append(exts, Extension{ID: id, Flags: flags, Value: v})
		return nil
	})
	if err != nil {
		return nil, err
	}
	return exts, nil
}

func decodeObservationExtension(value []byte, s *Snapshot) {
	s.Evidence = value[0]
	s.HasKnownEvidence = value[2] != 0
	s.UnknownCount = binary.LittleEndian.Uint64(value[8:16])
	s.KnownRecoveryCount = binary.LittleEndian.Uint64(value[16:24])
	s.InvalidValidityCount = binary.LittleEndian.Uint64(value[24:32])
	s.OutOfOrderUnknownCount = binary.LittleEndian.Uint64(value[32:40])
	times := [...]*time.Time{&s.EvidenceAt, &s.LastKnownEvidenceAt, &s.UnknownSince}
	for i, target := range times {
		if value[1]&(1<<i) == 0 {
			continue
		}
		off := 40 + i*timeValueSize
		sec := int64(binary.LittleEndian.Uint64(value[off : off+8]))
		nanos := binary.LittleEndian.Uint32(value[off+8 : off+12])
		*target = time.Unix(sec, int64(nanos)).UTC()
	}
}
