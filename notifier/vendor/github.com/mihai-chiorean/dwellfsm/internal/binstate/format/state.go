package format

import (
	"bytes"
	"encoding/binary"
	"fmt"
	"math"
	"time"
)

// State payload v1.x (ADR 0011 A.4): a 104-byte fixed prefix, sparse presence
// bit-gated 12-byte time values, six raw identity fields, LastEventID, three
// component blobs, then the TLV extension area — with no alignment padding.
const (
	// StatePrefixSize is the exact fixed-prefix length of state schema v1.0.
	StatePrefixSize = 104

	// StateSchemaMajor/Minor/MinReaderMinor are the current state payload
	// versions. Unlike the container/envelope domains, a higher state minor
	// is readable when its minimum-reader requirement is satisfied and every
	// unknown TLV is optional (A.5).
	StateSchemaMajor          = 1
	StateSchemaMinor          = 1
	StateSchemaMinReaderMinor = 0
	stateSchemaLegacyMinor    = 0

	timeValueSize            = 12
	observationExtensionID   = 256
	observationExtensionSize = 76

	// Non-zero instants are bounded to UTC year 0000..9999 so every valid
	// binary instant is RFC3339/JSON-representable (A.4).
	minTimeSec = -62_167_219_200
	maxTimeSec = 253_402_300_799
)

// Presence bits (A.4). Bits 0..6 gate the sparse time values in time order,
// bits 8..10 distinguish non-nil component blobs, bit 16 stores GoneSent=true.
// All other bits are reserved zero.
const (
	presenceSavedAt          = 1 << 0
	presenceLastFiredPresent = 1 << 1
	presenceLastFiredAbsent  = 1 << 2
	presenceLastFiredGone    = 1 << 3
	presenceAbsentSince      = 1 << 4
	presencePresentSince     = 1 << 5
	presenceLastSampleAt     = 1 << 6
	presenceAdapterState     = 1 << 8
	presenceSmootherState    = 1 << 9
	presenceEstimatorState   = 1 << 10
	presenceGoneSent         = 1 << 16

	presenceKnownMask = presenceSavedAt | presenceLastFiredPresent |
		presenceLastFiredAbsent | presenceLastFiredGone | presenceAbsentSince |
		presencePresentSince | presenceLastSampleAt | presenceAdapterState |
		presenceSmootherState | presenceEstimatorState | presenceGoneSent
)

// Snapshot mirrors dwellfsm.StreamSnapshot field-for-field with explicit
// wire-width integers (this package cannot import the root package — the
// future BinaryStore imports this one). LastFiredAt is kind-indexed exactly
// like the root type: EventPresent=0, EventAbsent=1, EventGone=2. String and
// []byte fields are raw bytes; invalid UTF-8 is valid binary state. Parity
// with the root type's semantics and JSON representation is pinned by
// external tests.
type Snapshot struct {
	SavedAt      time.Time
	LastFiredAt  [3]time.Time
	AbsentSince  time.Time
	PresentSince time.Time
	LastSampleAt time.Time

	AdapterState   []byte
	SmootherState  []byte
	EstimatorState []byte

	Identity    Identity
	LastEventID string

	NaNInfSampleCount     uint64
	OutOfOrderSampleCount uint64
	ComponentFaultCount   uint64
	Sequence              uint64
	EMAValue              float64
	State                 int32
	GoneSent              bool
	PreRollCount          int64
	Version               int32

	EvidenceAt             time.Time
	LastKnownEvidenceAt    time.Time
	UnknownSince           time.Time
	UnknownCount           uint64
	KnownRecoveryCount     uint64
	InvalidValidityCount   uint64
	OutOfOrderUnknownCount uint64
	Evidence               uint8
	HasKnownEvidence       bool

	// Extensions holds the record's TLV extension area in field-ID order.
	// Extensions contains only unknown fields preserved by a read-only open.
	// The native observation-state TLV is decoded into the fields above.
	Extensions []Extension
}

// Mode selects the unknown-optional-TLV policy for DecodeState. The zero
// value is invalid so a forgotten mode cannot silently select the permissive
// policy.
type Mode uint8

// Decode modes (A.5). ModeWritable is the writable-store policy: it refuses
// any record carrying an optional TLV this schema version cannot preserve
// through Save/compaction. ModeReadOnly is the OpenBinaryReader policy: it
// verifies and preserves unknown optional TLVs.
const (
	ModeUnknown Mode = iota
	ModeWritable
	ModeReadOnly
)

// DecodeStateOptions parameterizes DecodeState. Zero-valued Limits fields
// expand to defaults; Mode must be explicit.
type DecodeStateOptions struct {
	Limits Limits
	Mode   Mode
}

// Validate checks the logical snapshot semantics shared by encode and
// decode: schema-representable version/state enums, finite EMA, non-negative
// pre-roll, valid identity, and bounded non-zero instants. It mirrors the
// root package's snapshot validation (pinned by an external parity test);
// byte-length limits are checked separately against Limits.
func (s *Snapshot) Validate() error {
	if s.Version < 0 || s.Version > 2 {
		return fmt.Errorf("%w: unsupported snapshot version %d", ErrSnapshotInvalid, s.Version)
	}
	if s.State != 0 && s.State != 1 {
		return fmt.Errorf("%w: unsupported snapshot state %d", ErrSnapshotInvalid, s.State)
	}
	if math.IsNaN(s.EMAValue) || math.IsInf(s.EMAValue, 0) {
		return fmt.Errorf("%w: snapshot EMA value must be finite, got %v", ErrSnapshotInvalid, s.EMAValue)
	}
	if s.PreRollCount < 0 {
		return fmt.Errorf("%w: snapshot pre-roll count must be >= 0, got %d", ErrSnapshotInvalid, s.PreRollCount)
	}
	if err := s.Identity.Validate(); err != nil {
		return err
	}
	for i, instant := range s.times() {
		if err := validateInstant(timeFieldNames[i], instant); err != nil {
			return err
		}
	}
	if err := s.validateObservationState(); err != nil {
		return err
	}
	return nil
}

func (s *Snapshot) validateObservationState() error {
	hasState := !s.EvidenceAt.IsZero() || !s.LastKnownEvidenceAt.IsZero() || !s.UnknownSince.IsZero() ||
		s.UnknownCount != 0 || s.KnownRecoveryCount != 0 || s.InvalidValidityCount != 0 ||
		s.OutOfOrderUnknownCount != 0 || s.Evidence != 0 || s.HasKnownEvidence
	if s.Version < 2 {
		if hasState {
			return fmt.Errorf("%w: snapshot v2 observation state requires version 2", ErrSnapshotInvalid)
		}
		return nil
	}
	if s.Evidence > 2 {
		return fmt.Errorf("%w: unsupported snapshot evidence status %d", ErrSnapshotInvalid, s.Evidence)
	}
	if s.UnknownCount == 0 {
		return fmt.Errorf("%w: snapshot v2 requires an accepted unknown observation", ErrSnapshotInvalid)
	}
	if s.KnownRecoveryCount > s.UnknownCount {
		return fmt.Errorf("%w: snapshot known recovery count exceeds unknown count", ErrSnapshotInvalid)
	}
	if s.OutOfOrderUnknownCount > s.OutOfOrderSampleCount {
		return fmt.Errorf("%w: snapshot out-of-order unknown count exceeds total out-of-order count", ErrSnapshotInvalid)
	}
	if s.Evidence == 0 {
		return fmt.Errorf("%w: snapshot v2 requires accepted observation state", ErrSnapshotInvalid)
	}
	if s.Evidence == 2 {
		if s.UnknownCount == 0 {
			return fmt.Errorf("%w: unknown snapshot has zero unknown count", ErrSnapshotInvalid)
		}
	} else if !s.UnknownSince.IsZero() {
		return fmt.Errorf("%w: known snapshot has an open unknown interval", ErrSnapshotInvalid)
	}
	if s.Evidence == 1 && !s.HasKnownEvidence {
		return fmt.Errorf("%w: known snapshot has no known evidence", ErrSnapshotInvalid)
	}
	if !s.HasKnownEvidence && !s.LastKnownEvidenceAt.IsZero() {
		return fmt.Errorf("%w: snapshot has a known-evidence timestamp without known evidence", ErrSnapshotInvalid)
	}
	if !s.EvidenceAt.IsZero() && !s.LastSampleAt.IsZero() && s.EvidenceAt.After(s.LastSampleAt) {
		return fmt.Errorf("%w: snapshot evidence time is after observation time", ErrSnapshotInvalid)
	}
	if !s.LastKnownEvidenceAt.IsZero() && !s.EvidenceAt.IsZero() && s.LastKnownEvidenceAt.After(s.EvidenceAt) {
		return fmt.Errorf("%w: snapshot last known evidence time is after evidence time", ErrSnapshotInvalid)
	}
	if s.Evidence == 1 && s.LastKnownEvidenceAt != s.EvidenceAt {
		return fmt.Errorf("%w: known snapshot component and evidence clocks differ", ErrSnapshotInvalid)
	}
	if !s.UnknownSince.IsZero() && !s.LastSampleAt.IsZero() && s.UnknownSince.After(s.LastSampleAt) {
		return fmt.Errorf("%w: snapshot unknown interval begins after observation time", ErrSnapshotInvalid)
	}
	if !s.AbsentSince.IsZero() && !s.EvidenceAt.IsZero() && s.AbsentSince.After(s.EvidenceAt) {
		return fmt.Errorf("%w: snapshot absence evidence begins after evidence time", ErrSnapshotInvalid)
	}
	for _, field := range [...]struct {
		name string
		at   time.Time
	}{{"EvidenceAt", s.EvidenceAt}, {"LastKnownEvidenceAt", s.LastKnownEvidenceAt}, {"UnknownSince", s.UnknownSince}} {
		if err := validateInstant(field.name, field.at); err != nil {
			return err
		}
	}
	return nil
}

// blobFieldNames/blobPresenceBits pair the three component-state blobs with
// their presence bits for the pre-allocation consistency check.
var blobFieldNames = [3]string{"AdapterState", "SmootherState", "EstimatorState"}
var blobPresenceBits = [3]uint64{presenceAdapterState, presenceSmootherState, presenceEstimatorState}

var timeFieldNames = [7]string{
	"SavedAt", "LastFiredAt[PRESENT]", "LastFiredAt[ABSENT]", "LastFiredAt[GONE]",
	"AbsentSince", "PresentSince", "LastSampleAt",
}

// times returns the seven sparse time fields in wire order (A.4).
func (s *Snapshot) times() [7]time.Time {
	return [7]time.Time{
		s.SavedAt,
		s.LastFiredAt[0], // EventPresent
		s.LastFiredAt[1], // EventAbsent
		s.LastFiredAt[2], // EventGone
		s.AbsentSince,
		s.PresentSince,
		s.LastSampleAt,
	}
}

func validateInstant(name string, t time.Time) error {
	if t.IsZero() {
		return nil
	}
	sec := t.Unix()
	if sec < minTimeSec || sec > maxTimeSec {
		return fmt.Errorf("%w: %s Unix seconds %d outside UTC year 0000..9999",
			ErrSnapshotInvalid, name, sec)
	}
	// No zero-instant guard is needed at encode: time.Time.IsZero is
	// instant-based, so every value carrying the zero instant — regardless of
	// location — encodes with its presence bit unset. The decoder still
	// refuses crafted bytes whose set bit carries the zero instant.
	return nil
}

// AppendState appends the canonical state payload encoding of s to dst. Every
// length is validated against lim before any byte is written; Save-side
// zero-SavedAt stamping is the store's duty (slice 3), so a zero SavedAt here
// simply encodes with its presence bit unset. Encoding is allocation-free
// when dst has sufficient capacity.
//
// Known-only v0/v1 snapshots retain byte-identical state-schema 1.0 output.
// Snapshot v2 uses state-schema 1.1 and one required observation-state TLV.
// Preserved unknown TLVs from a read-only decode remain non-writable.
func AppendState(dst []byte, s *Snapshot, lim Limits) ([]byte, error) {
	if err := lim.Validate(); err != nil {
		return dst, err
	}
	lim = lim.normalized()
	if err := s.Validate(); err != nil {
		return dst, err
	}
	if uint64(len(s.LastEventID)) > uint64(lim.MaxLastEventID) {
		return dst, fmt.Errorf("%w: LastEventID %d bytes exceeds maximum %d",
			ErrLimit, len(s.LastEventID), lim.MaxLastEventID)
	}
	for _, blob := range [...]struct {
		name  string
		value []byte
	}{
		{"AdapterState", s.AdapterState},
		{"SmootherState", s.SmootherState},
		{"EstimatorState", s.EstimatorState},
	} {
		if uint64(len(blob.value)) > uint64(lim.MaxComponentBlob) {
			return dst, fmt.Errorf("%w: %s %d bytes exceeds maximum %d",
				ErrLimit, blob.name, len(blob.value), lim.MaxComponentBlob)
		}
	}
	if len(s.Extensions) != 0 {
		return dst, fmt.Errorf(
			"%w: state schema %d.%d defines no extension fields; refusing to encode %d TLV(s) — a capable writer at a higher state minor owns extension encoding",
			ErrUnsupportedVersion, StateSchemaMajor, StateSchemaMinor, len(s.Extensions),
		)
	}
	extLen := 0
	stateMinor := uint16(stateSchemaLegacyMinor)
	minReader := uint16(0)
	if s.Version >= 2 {
		extLen = tlvHeaderSize + observationExtensionSize
		stateMinor = StateSchemaMinor
		minReader = StateSchemaMinor
	}

	times := s.times()
	presence := uint64(0)
	timeCount := 0
	for i, instant := range times {
		if !instant.IsZero() {
			presence |= 1 << i
			timeCount++
		}
	}
	if s.AdapterState != nil {
		presence |= presenceAdapterState
	}
	if s.SmootherState != nil {
		presence |= presenceSmootherState
	}
	if s.EstimatorState != nil {
		presence |= presenceEstimatorState
	}
	if s.GoneSent {
		presence |= presenceGoneSent
	}

	idLen := s.Identity.FramedKeyLen() - 12
	total := uint64(StatePrefixSize) + uint64(timeCount)*timeValueSize +
		uint64(idLen) + uint64(len(s.LastEventID)) +
		uint64(len(s.AdapterState)) + uint64(len(s.SmootherState)) +
		uint64(len(s.EstimatorState)) + uint64(extLen)
	if total > uint64(lim.MaxRecordPayload) {
		return dst, fmt.Errorf("%w: state payload %d bytes exceeds MaxRecordPayload %d",
			ErrLimit, total, lim.MaxRecordPayload)
	}

	var prefix [StatePrefixSize]byte
	binary.LittleEndian.PutUint16(prefix[0:2], StateSchemaMajor)
	binary.LittleEndian.PutUint16(prefix[2:4], stateMinor)
	binary.LittleEndian.PutUint16(prefix[4:6], minReader)
	binary.LittleEndian.PutUint16(prefix[6:8], StatePrefixSize)
	binary.LittleEndian.PutUint32(prefix[8:12], uint32(s.Version))
	binary.LittleEndian.PutUint32(prefix[12:16], uint32(s.State))
	binary.LittleEndian.PutUint64(prefix[16:24], uint64(s.PreRollCount))
	binary.LittleEndian.PutUint64(prefix[24:32], math.Float64bits(s.EMAValue))
	binary.LittleEndian.PutUint64(prefix[32:40], s.Sequence)
	binary.LittleEndian.PutUint64(prefix[40:48], s.NaNInfSampleCount)
	binary.LittleEndian.PutUint64(prefix[48:56], s.OutOfOrderSampleCount)
	binary.LittleEndian.PutUint64(prefix[56:64], s.ComponentFaultCount)
	binary.LittleEndian.PutUint64(prefix[64:72], presence)
	for i, field := range [...]string{
		s.Identity.OrgID, s.Identity.AssetID, s.Identity.CameraID,
		s.Identity.ZoneID, s.Identity.ObjectClass, s.Identity.TrackID,
	} {
		binary.LittleEndian.PutUint16(prefix[72+i*2:74+i*2], uint16(len(field)))
	}
	binary.LittleEndian.PutUint16(prefix[84:86], uint16(len(s.LastEventID)))
	// prefix[86:88] reserved: zero.
	binary.LittleEndian.PutUint32(prefix[88:92], uint32(len(s.AdapterState)))
	binary.LittleEndian.PutUint32(prefix[92:96], uint32(len(s.SmootherState)))
	binary.LittleEndian.PutUint32(prefix[96:100], uint32(len(s.EstimatorState)))
	binary.LittleEndian.PutUint32(prefix[100:104], uint32(extLen))
	dst = append(dst, prefix[:]...)

	for _, instant := range times {
		if instant.IsZero() {
			continue
		}
		var tv [timeValueSize]byte
		binary.LittleEndian.PutUint64(tv[0:8], uint64(instant.Unix()))
		binary.LittleEndian.PutUint32(tv[8:12], uint32(instant.Nanosecond()))
		dst = append(dst, tv[:]...)
	}
	dst = append(dst, s.Identity.OrgID...)
	dst = append(dst, s.Identity.AssetID...)
	dst = append(dst, s.Identity.CameraID...)
	dst = append(dst, s.Identity.ZoneID...)
	dst = append(dst, s.Identity.ObjectClass...)
	dst = append(dst, s.Identity.TrackID...)
	dst = append(dst, s.LastEventID...)
	dst = append(dst, s.AdapterState...)
	dst = append(dst, s.SmootherState...)
	dst = append(dst, s.EstimatorState...)
	if s.Version >= 2 {
		dst = appendObservationStateExtension(dst, s)
	}
	return dst, nil
}

// DecodeState validates and decodes a complete state payload. Every declared
// length is validated against opts.Limits — and their checked sum against the
// buffer — before any allocation or slicing. The returned Snapshot owns every
// byte (no aliasing of buf). The decoder finishes with the same logical
// validation the encoder applies, so a decoded snapshot is always
// semantically valid.
func DecodeState(buf []byte, opts DecodeStateOptions) (Snapshot, error) {
	if opts.Mode != ModeWritable && opts.Mode != ModeReadOnly {
		return Snapshot{}, fmt.Errorf("%w: decode mode %d is not a valid mode", ErrSnapshotInvalid, opts.Mode)
	}
	if err := opts.Limits.Validate(); err != nil {
		return Snapshot{}, err
	}
	lim := opts.Limits.normalized()
	// The whole-payload budget is enforced here too, not only at the record
	// header: DecodeState must hold the bounded-decode contract on its own,
	// before any variable-section allocation or copy.
	if uint64(len(buf)) > uint64(lim.MaxRecordPayload) {
		return Snapshot{}, fmt.Errorf("%w: state payload %d bytes exceeds MaxRecordPayload %d",
			ErrLimit, len(buf), lim.MaxRecordPayload)
	}
	if len(buf) < StatePrefixSize {
		return Snapshot{}, fmt.Errorf("%w: state payload is %d bytes; fixed prefix is %d",
			ErrCorrupt, len(buf), StatePrefixSize)
	}

	major := binary.LittleEndian.Uint16(buf[0:2])
	minor := binary.LittleEndian.Uint16(buf[2:4])
	minReader := binary.LittleEndian.Uint16(buf[4:6])
	if major != StateSchemaMajor {
		return Snapshot{}, fmt.Errorf("%w: state schema major %d; this reader supports major %d",
			ErrUnsupportedVersion, major, StateSchemaMajor)
	}
	// The minimum-reader rule depends only on the declared requirement: a
	// record demanding a newer reader is refused even if its minor field
	// (nonsensically) claims to be representable at this reader's level.
	if minReader > StateSchemaMinor {
		return Snapshot{}, fmt.Errorf(
			"%w: state schema %d.%d requires minimum reader minor %d; this reader implements minor %d — use a newer reader (read-only) or migrate via a capable writer",
			ErrUnsupportedVersion, major, minor, minReader, StateSchemaMinor,
		)
	}
	prefixLen := binary.LittleEndian.Uint16(buf[6:8])
	if prefixLen != StatePrefixSize {
		if minor > StateSchemaMinor {
			return Snapshot{}, fmt.Errorf(
				"%w: state schema %d.%d uses fixed prefix %d; this reader implements prefix %d",
				ErrUnsupportedVersion, major, minor, prefixLen, StatePrefixSize,
			)
		}
		return Snapshot{}, fmt.Errorf("%w: state fixed prefix length %d, want %d",
			ErrCorrupt, prefixLen, StatePrefixSize)
	}
	if reserved := binary.LittleEndian.Uint16(buf[86:88]); reserved != 0 {
		return Snapshot{}, fmt.Errorf("%w: state reserved bytes 0x%04x", ErrReservedBits, reserved)
	}

	presence := binary.LittleEndian.Uint64(buf[64:72])
	if unknown := presence &^ uint64(presenceKnownMask); unknown != 0 {
		return Snapshot{}, fmt.Errorf("%w: presence bits 0x%016x", ErrReservedBits, unknown)
	}
	timeCount := 0
	for bit := 0; bit < 7; bit++ {
		if presence&(1<<bit) != 0 {
			timeCount++
		}
	}

	// Gather every declared length, bound each before its checked sum, and
	// require the sum to land exactly on the buffer end — all before any
	// allocation or slicing (the ADR resource-budget failure timing).
	var idLens [6]uint16
	idTotal := uint64(0)
	for i := range idLens {
		idLens[i] = binary.LittleEndian.Uint16(buf[72+i*2 : 74+i*2])
		idTotal += uint64(idLens[i])
	}
	if idTotal+5 > MaxStreamKeyBytes {
		return Snapshot{}, fmt.Errorf("%w: identity key is %d bytes; maximum is %d",
			ErrLimit, idTotal+5, MaxStreamKeyBytes)
	}
	evLen := uint64(binary.LittleEndian.Uint16(buf[84:86]))
	if evLen > uint64(lim.MaxLastEventID) {
		return Snapshot{}, fmt.Errorf("%w: LastEventID %d bytes exceeds maximum %d",
			ErrLimit, evLen, lim.MaxLastEventID)
	}
	var blobLens [3]uint64
	for i, name := range [...]string{"AdapterState", "SmootherState", "EstimatorState"} {
		blobLens[i] = uint64(binary.LittleEndian.Uint32(buf[88+i*4 : 92+i*4]))
		if blobLens[i] > uint64(lim.MaxComponentBlob) {
			return Snapshot{}, fmt.Errorf("%w: %s %d bytes exceeds maximum %d",
				ErrLimit, name, blobLens[i], lim.MaxComponentBlob)
		}
	}
	extLen := uint64(binary.LittleEndian.Uint32(buf[100:104]))
	if extLen > uint64(lim.MaxExtensionsTotal) {
		return Snapshot{}, fmt.Errorf("%w: extension area %d bytes exceeds maximum %d",
			ErrLimit, extLen, lim.MaxExtensionsTotal)
	}
	// Each addend is individually bounded well below 2^32, so this uint64 sum
	// cannot overflow.
	total := uint64(StatePrefixSize) + uint64(timeCount)*timeValueSize + idTotal +
		evLen + blobLens[0] + blobLens[1] + blobLens[2] + extLen
	if total != uint64(len(buf)) {
		return Snapshot{}, fmt.Errorf("%w: declared lengths sum to %d bytes; payload is %d",
			ErrCorrupt, total, len(buf))
	}

	// Complete ALL remaining structural and semantic validation before the
	// first allocation (ADR 0011 bounded decode): blob presence/length
	// consistency, then a zero-alloc walk of the extension area enforcing
	// TLV framing and the v1 refusal rules. Corrupt or refusable input is
	// rejected here without allocating a single payload byte.
	for i, name := range blobFieldNames {
		if presence&blobPresenceBits[i] == 0 && blobLens[i] != 0 {
			return Snapshot{}, fmt.Errorf("%w: %s presence bit unset with length %d",
				ErrNonCanonical, name, blobLens[i])
		}
	}
	{
		idOff := StatePrefixSize + timeCount*int(timeValueSize)
		idNames := [6]string{"OrgID", "AssetID", "CameraID", "ZoneID", "ObjectClass", "TrackID"}
		keyBytes := len(idNames) - 1
		for i, n := range idLens {
			field := buf[idOff : idOff+int(n)]
			idOff += int(n)
			keyBytes += int(n)
			if bytes.IndexByte(field, '|') >= 0 || (i != 2 && bytes.IndexByte(field, '/') >= 0) {
				return Snapshot{}, fmt.Errorf("%w: identity %s contains a reserved separator", ErrSnapshotInvalid, idNames[i])
			}
		}
		if keyBytes > MaxStreamKeyBytes {
			return Snapshot{}, fmt.Errorf("%w: identity key is %d bytes; maximum is %d",
				ErrSnapshotInvalid, keyBytes, MaxStreamKeyBytes)
		}
	}
	snapshotVersion := int32(binary.LittleEndian.Uint32(buf[8:12]))
	if snapshotVersion == 2 && (minor < 1 || minReader < 1) {
		return Snapshot{}, fmt.Errorf("%w: snapshot version 2 requires state schema 1.1 with minimum reader 1", ErrNonCanonical)
	}
	if err := validateStateExtensions(buf[uint64(len(buf))-extLen:], minor, snapshotVersion, opts.Mode); err != nil {
		return Snapshot{}, err
	}

	s := Snapshot{
		Version:               int32(binary.LittleEndian.Uint32(buf[8:12])),
		State:                 int32(binary.LittleEndian.Uint32(buf[12:16])),
		PreRollCount:          int64(binary.LittleEndian.Uint64(buf[16:24])),
		EMAValue:              math.Float64frombits(binary.LittleEndian.Uint64(buf[24:32])),
		Sequence:              binary.LittleEndian.Uint64(buf[32:40]),
		NaNInfSampleCount:     binary.LittleEndian.Uint64(buf[40:48]),
		OutOfOrderSampleCount: binary.LittleEndian.Uint64(buf[48:56]),
		ComponentFaultCount:   binary.LittleEndian.Uint64(buf[56:64]),
		GoneSent:              presence&presenceGoneSent != 0,
	}
	if truncated := int64(int(s.PreRollCount)); truncated != s.PreRollCount {
		return Snapshot{}, fmt.Errorf("%w: pre-roll count %d exceeds host int range",
			ErrSnapshotInvalid, s.PreRollCount)
	}
	// Semantic scalar refusals BEFORE any allocation (ADR 0011 bounded
	// decode): everything checkable from the fixed prefix is checked here,
	// so e.g. an unsupported Version with megabyte blobs never allocates.
	if s.Version < 0 || s.Version > 2 {
		return Snapshot{}, fmt.Errorf("%w: unsupported snapshot version %d", ErrSnapshotInvalid, s.Version)
	}
	if s.State != 0 && s.State != 1 {
		return Snapshot{}, fmt.Errorf("%w: unsupported snapshot state %d", ErrSnapshotInvalid, s.State)
	}
	if math.IsNaN(s.EMAValue) || math.IsInf(s.EMAValue, 0) {
		return Snapshot{}, fmt.Errorf("%w: snapshot EMA value must be finite, got %v", ErrSnapshotInvalid, s.EMAValue)
	}
	if s.PreRollCount < 0 {
		return Snapshot{}, fmt.Errorf("%w: snapshot pre-roll count must be >= 0, got %d", ErrSnapshotInvalid, s.PreRollCount)
	}

	off := StatePrefixSize
	var times [7]time.Time
	for bit := 0; bit < 7; bit++ {
		if presence&(1<<bit) == 0 {
			continue
		}
		sec := int64(binary.LittleEndian.Uint64(buf[off : off+8]))
		nanos := binary.LittleEndian.Uint32(buf[off+8 : off+12])
		off += timeValueSize
		if nanos > maxNanos {
			return Snapshot{}, fmt.Errorf("%w: %s nanoseconds %d",
				ErrNonCanonical, timeFieldNames[bit], nanos)
		}
		if sec < minTimeSec || sec > maxTimeSec {
			return Snapshot{}, fmt.Errorf("%w: %s Unix seconds %d outside UTC year 0000..9999",
				ErrNonCanonical, timeFieldNames[bit], sec)
		}
		t := time.Unix(sec, int64(nanos)).UTC()
		if t.IsZero() {
			return Snapshot{}, fmt.Errorf("%w: %s presence bit set but value is the zero instant",
				ErrNonCanonical, timeFieldNames[bit])
		}
		times[bit] = t
	}
	s.SavedAt = times[0]
	s.LastFiredAt[0] = times[1]
	s.LastFiredAt[1] = times[2]
	s.LastFiredAt[2] = times[3]
	s.AbsentSince = times[4]
	s.PresentSince = times[5]
	s.LastSampleAt = times[6]

	takeString := func(n uint64) string {
		v := string(buf[off : off+int(n)])
		off += int(n)
		return v
	}
	s.Identity.OrgID = takeString(uint64(idLens[0]))
	s.Identity.AssetID = takeString(uint64(idLens[1]))
	s.Identity.CameraID = takeString(uint64(idLens[2]))
	s.Identity.ZoneID = takeString(uint64(idLens[3]))
	s.Identity.ObjectClass = takeString(uint64(idLens[4]))
	s.Identity.TrackID = takeString(uint64(idLens[5]))
	s.LastEventID = takeString(evLen)

	takeBlob := func(name string, present bool, n uint64) ([]byte, error) {
		defer func() { off += int(n) }()
		if !present {
			if n != 0 {
				return nil, fmt.Errorf("%w: %s presence bit unset with length %d",
					ErrNonCanonical, name, n)
			}
			return nil, nil
		}
		blob := make([]byte, n)
		copy(blob, buf[off:off+int(n)])
		return blob, nil
	}
	var err error
	if s.AdapterState, err = takeBlob("AdapterState", presence&presenceAdapterState != 0, blobLens[0]); err != nil {
		return Snapshot{}, err
	}
	if s.SmootherState, err = takeBlob("SmootherState", presence&presenceSmootherState != 0, blobLens[1]); err != nil {
		return Snapshot{}, err
	}
	if s.EstimatorState, err = takeBlob("EstimatorState", presence&presenceEstimatorState != 0, blobLens[2]); err != nil {
		return Snapshot{}, err
	}

	s.Extensions, err = decodeStateExtensions(buf[off:off+int(extLen)], &s)
	if err != nil {
		return Snapshot{}, err
	}
	// Extension refusal rules were enforced pre-allocation by
	// validateStateExtensions; s.Extensions here is already known-acceptable.

	if err := s.Validate(); err != nil {
		return Snapshot{}, err
	}
	return s, nil
}
