package format

import (
	"encoding/binary"
	"fmt"
)

// Record envelope (ADR 0011 A.3): each state upsert is
// 56-byte header || payload || 8-byte trailer. Envelope framing versions are
// independent of both the container and the state payload domains.
const (
	// RecordHeaderSize is the exact record header length.
	RecordHeaderSize = 56
	// RecordTrailerSize is the exact record trailer length.
	RecordTrailerSize = 8

	// EnvelopeMajor/Minor/MinReaderMinor are the v1.0 envelope versions. The
	// v1.0 reader rejects every unknown envelope minor (A.5).
	EnvelopeMajor          = 1
	EnvelopeMinor          = 0
	EnvelopeMinReaderMinor = 0

	// RecordKindStateUpsert is the only record kind in envelope v1.0.
	// Unknown kinds are fatal because v1.0 flags are all zero; bit 31 is the
	// future "unknown kind skippable" flag.
	RecordKindStateUpsert uint16 = 1
)

var (
	magicRecord        = [4]byte{'D', 'W', 'F', 'R'}
	magicRecordReverse = [4]byte{'R', 'F', 'W', 'D'}
)

// RecordHeader is the decoded 56-byte record header.
type RecordHeader struct {
	// Kind is RecordKindStateUpsert in v1.0.
	Kind uint16
	// PayloadLength is validated against Limits.MaxRecordPayload before the
	// caller allocates or slices the payload.
	PayloadLength uint32
	// Sequence is the non-zero record sequence; contiguity within a
	// generation is the container scanner's check (slice 2).
	Sequence uint64
	// KeyDigest is the first 128 bits of SHA-256 over the length-framed
	// StreamID. It is an index accelerator, not tenancy isolation.
	KeyDigest [16]byte
	// PayloadCRC is the CRC-32C over the payload bytes only.
	PayloadCRC uint32
}

// AppendRecord appends the complete framed record — header, payload, trailer
// — for one state upsert to dst. It validates sequence and payload length
// before writing and computes both CRCs.
func AppendRecord(dst []byte, seq uint64, keyDigest [16]byte, payload []byte, lim Limits) ([]byte, error) {
	if err := lim.Validate(); err != nil {
		return dst, err
	}
	lim = lim.normalized()
	if seq == 0 {
		return dst, fmt.Errorf("%w: record sequence must be non-zero", ErrSequence)
	}
	if uint64(len(payload)) > uint64(lim.MaxRecordPayload) {
		return dst, fmt.Errorf("%w: payload %d bytes exceeds MaxRecordPayload %d",
			ErrLimit, len(payload), lim.MaxRecordPayload)
	}
	// The header is written in place inside dst (append+make extends without
	// a temporary) so passing its bytes to Checksum cannot force a local
	// array to escape: the append-side encode path is gated allocation-free.
	start := len(dst)
	dst = append(dst, make([]byte, RecordHeaderSize)...)
	hdr := dst[start : start+RecordHeaderSize]
	copy(hdr[0:4], magicRecord[:])
	binary.LittleEndian.PutUint16(hdr[4:6], EnvelopeMajor)
	binary.LittleEndian.PutUint16(hdr[6:8], EnvelopeMinor)
	binary.LittleEndian.PutUint16(hdr[8:10], EnvelopeMinReaderMinor)
	binary.LittleEndian.PutUint16(hdr[10:12], RecordKindStateUpsert)
	// hdr[12:16] flags: zero in v1.0.
	binary.LittleEndian.PutUint32(hdr[16:20], RecordHeaderSize)
	binary.LittleEndian.PutUint32(hdr[20:24], uint32(len(payload)))
	binary.LittleEndian.PutUint64(hdr[24:32], seq)
	copy(hdr[32:48], keyDigest[:])
	binary.LittleEndian.PutUint32(hdr[52:56], Checksum(payload))
	binary.LittleEndian.PutUint32(hdr[48:52], Checksum(hdr[0:48]))

	dst = append(dst, payload...)
	var trailer [RecordTrailerSize]byte
	binary.LittleEndian.PutUint32(trailer[0:4], uint32(len(payload))^0xffffffff)
	copy(trailer[4:8], magicRecordReverse[:])
	return append(dst, trailer[:]...), nil
}

// DecodeRecordHeader validates and decodes an exactly 56-byte record header.
// PayloadLength is checked against lim before returning, so the caller never
// allocates from an unvalidated length. The payload and trailer are verified
// separately by VerifyRecordPayload and VerifyRecordTrailer once read.
func DecodeRecordHeader(buf []byte, lim Limits) (RecordHeader, error) {
	if err := lim.Validate(); err != nil {
		return RecordHeader{}, err
	}
	lim = lim.normalized()
	if len(buf) != RecordHeaderSize {
		return RecordHeader{}, fmt.Errorf("%w: record header is %d bytes, want %d",
			ErrCorrupt, len(buf), RecordHeaderSize)
	}
	if [4]byte(buf[0:4]) != magicRecord {
		return RecordHeader{}, fmt.Errorf("%w: record magic %q", ErrBadMagic, buf[0:4])
	}
	// Version before CRC, as in DecodeCurrent: a newer envelope version need
	// not keep the v1 header-CRC offset.
	major := binary.LittleEndian.Uint16(buf[4:6])
	minor := binary.LittleEndian.Uint16(buf[6:8])
	minReader := binary.LittleEndian.Uint16(buf[8:10])
	if major != EnvelopeMajor || minor != EnvelopeMinor || minReader != EnvelopeMinReaderMinor {
		return RecordHeader{}, fmt.Errorf(
			"%w: envelope version %d.%d (min reader %d); this reader supports exactly %d.%d",
			ErrUnsupportedVersion, major, minor, minReader, EnvelopeMajor, EnvelopeMinor,
		)
	}
	if got, want := binary.LittleEndian.Uint32(buf[48:52]), Checksum(buf[0:48]); got != want {
		return RecordHeader{}, fmt.Errorf("%w: record header crc 0x%08x, want 0x%08x",
			ErrChecksum, got, want)
	}
	kind := binary.LittleEndian.Uint16(buf[10:12])
	if kind != RecordKindStateUpsert {
		return RecordHeader{}, fmt.Errorf(
			"%w: record kind %d is unknown and envelope 1.0 has no skippable-kind flag",
			ErrUnsupportedVersion, kind,
		)
	}
	if flags := binary.LittleEndian.Uint32(buf[12:16]); flags != 0 {
		return RecordHeader{}, fmt.Errorf("%w: record flags 0x%08x", ErrReservedBits, flags)
	}
	if got := binary.LittleEndian.Uint32(buf[16:20]); got != RecordHeaderSize {
		return RecordHeader{}, fmt.Errorf("%w: record header length %d, want %d",
			ErrCorrupt, got, RecordHeaderSize)
	}
	h := RecordHeader{
		Kind:          kind,
		PayloadLength: binary.LittleEndian.Uint32(buf[20:24]),
		Sequence:      binary.LittleEndian.Uint64(buf[24:32]),
		KeyDigest:     [16]byte(buf[32:48]),
		PayloadCRC:    binary.LittleEndian.Uint32(buf[52:56]),
	}
	if h.Sequence == 0 {
		return RecordHeader{}, fmt.Errorf("%w: record sequence is zero", ErrSequence)
	}
	if uint64(h.PayloadLength) > uint64(lim.MaxRecordPayload) {
		return RecordHeader{}, fmt.Errorf("%w: declared payload %d bytes exceeds MaxRecordPayload %d",
			ErrLimit, h.PayloadLength, lim.MaxRecordPayload)
	}
	return h, nil
}

// VerifyRecordIdentity recomputes the digest of a decoded identity and
// compares it to the record header's key digest (ADR 0011 A.3): the scan and
// every indexed Load must apply this check, and a mismatch is corruption, not
// a new index bucket. Allocation-free.
func VerifyRecordIdentity(h RecordHeader, id Identity) error {
	if got := id.Digest(); got != h.KeyDigest {
		return fmt.Errorf("%w: recomputed identity digest %x, header claims %x",
			ErrIdentityDigest, got, h.KeyDigest)
	}
	return nil
}

// VerifyRecordPayload checks a complete payload against the already-decoded
// header: exact declared length, then payload CRC.
func VerifyRecordPayload(h RecordHeader, payload []byte) error {
	if uint64(len(payload)) != uint64(h.PayloadLength) {
		return fmt.Errorf("%w: payload is %d bytes, header declares %d",
			ErrCorrupt, len(payload), h.PayloadLength)
	}
	if got := Checksum(payload); got != h.PayloadCRC {
		return fmt.Errorf("%w: payload crc 0x%08x, want 0x%08x", ErrChecksum, got, h.PayloadCRC)
	}
	return nil
}

// VerifyRecordTrailer checks the 8-byte trailer against the header: the
// complemented payload length and the reverse magic.
func VerifyRecordTrailer(h RecordHeader, trailer []byte) error {
	if len(trailer) != RecordTrailerSize {
		return fmt.Errorf("%w: record trailer is %d bytes, want %d",
			ErrCorrupt, len(trailer), RecordTrailerSize)
	}
	if got, want := binary.LittleEndian.Uint32(trailer[0:4]), h.PayloadLength^0xffffffff; got != want {
		return fmt.Errorf("%w: trailer complemented length 0x%08x, want 0x%08x",
			ErrCorrupt, got, want)
	}
	if [4]byte(trailer[4:8]) != magicRecordReverse {
		return fmt.Errorf("%w: trailer magic %q", ErrBadMagic, trailer[4:8])
	}
	return nil
}
