package format

import (
	"encoding/binary"
	"fmt"
)

// Container header and checkpoint footer (ADR 0011 A.2).
const (
	// ContainerHeaderSize is the exact byte length of a checkpoint/WAL
	// header.
	ContainerHeaderSize = 64
	// CheckpointFooterSize is the exact byte length of a checkpoint footer.
	CheckpointFooterSize = 32

	maxNanos = 999_999_999
)

var (
	magicCheckpoint = [8]byte{'D', 'W', 'F', 'S', 'C', 'H', 'K', 0}
	magicWAL        = [8]byte{'D', 'W', 'F', 'S', 'W', 'A', 'L', 0}
	magicFooter     = [8]byte{'D', 'W', 'F', 'E', 'N', 'D', 0, 0}
)

// ContainerKind distinguishes the two container files.
type ContainerKind uint8

// Container kinds. The zero value is invalid so a forgotten kind cannot
// silently encode as either file type.
const (
	ContainerUnknown ContainerKind = iota
	ContainerCheckpoint
	ContainerWAL
)

func (k ContainerKind) String() string {
	switch k {
	case ContainerCheckpoint:
		return "checkpoint"
	case ContainerWAL:
		return "wal"
	default:
		return fmt.Sprintf("ContainerKind(%d)", uint8(k))
	}
}

// ContainerHeader is the decoded 64-byte checkpoint/WAL header. Version
// fields are v1.0 constants and are validated, not carried.
type ContainerHeader struct {
	Kind ContainerKind
	// Generation equals CURRENT's generation (cross-checked by the scanner
	// in slice 2; this codec validates only non-zero).
	Generation uint64
	// CreatedSec is signed Unix seconds; CreatedNanos is 0..999,999,999.
	CreatedSec   int64
	CreatedNanos uint32
	// RecordCount is exact for a checkpoint and zero for a growing WAL
	// (cross-checked by the scanner; not enforceable from the header alone).
	RecordCount uint64
	// FirstSequence is 1 for a non-empty checkpoint (0 when empty) and
	// CURRENT's WALFirstSequence for a WAL.
	FirstSequence uint64
}

// AppendContainerHeader appends the 64-byte v1.0 encoding of h to dst.
func AppendContainerHeader(dst []byte, h ContainerHeader) ([]byte, error) {
	var magic [8]byte
	switch h.Kind {
	case ContainerCheckpoint:
		magic = magicCheckpoint
	case ContainerWAL:
		magic = magicWAL
	default:
		return dst, fmt.Errorf("%w: container kind %d", ErrSnapshotInvalid, h.Kind)
	}
	if h.Generation == 0 {
		return dst, fmt.Errorf("%w: container generation must be non-zero", ErrSnapshotInvalid)
	}
	if h.CreatedNanos > maxNanos {
		return dst, fmt.Errorf("%w: created nanoseconds %d", ErrSnapshotInvalid, h.CreatedNanos)
	}
	if err := validateContainerCounts(h, ErrSnapshotInvalid); err != nil {
		return dst, err
	}
	var buf [ContainerHeaderSize]byte
	copy(buf[0:8], magic[:])
	binary.LittleEndian.PutUint16(buf[8:10], ContainerFormatMajor)
	binary.LittleEndian.PutUint16(buf[10:12], ContainerFormatMinor)
	binary.LittleEndian.PutUint16(buf[12:14], ContainerMinReaderMinor)
	binary.LittleEndian.PutUint16(buf[14:16], ContainerHeaderSize)
	binary.LittleEndian.PutUint64(buf[16:24], h.Generation)
	binary.LittleEndian.PutUint64(buf[24:32], uint64(h.CreatedSec))
	binary.LittleEndian.PutUint32(buf[32:36], h.CreatedNanos)
	// buf[36:40] flags: zero; no compression/encryption in v1.
	binary.LittleEndian.PutUint64(buf[40:48], h.RecordCount)
	binary.LittleEndian.PutUint64(buf[48:56], h.FirstSequence)
	binary.LittleEndian.PutUint32(buf[56:60], Checksum(buf[0:56]))
	// buf[60:64] reserved: zero.
	return append(dst, buf[:]...), nil
}

// DecodeContainerHeader validates and decodes an exactly 64-byte container
// header. The magic selects the kind; every other fixed field is byte-exact.
func DecodeContainerHeader(buf []byte) (ContainerHeader, error) {
	if len(buf) != ContainerHeaderSize {
		return ContainerHeader{}, fmt.Errorf("%w: container header is %d bytes, want %d",
			ErrCorrupt, len(buf), ContainerHeaderSize)
	}
	var kind ContainerKind
	switch [8]byte(buf[0:8]) {
	case magicCheckpoint:
		kind = ContainerCheckpoint
	case magicWAL:
		kind = ContainerWAL
	default:
		return ContainerHeader{}, fmt.Errorf("%w: container magic %q", ErrBadMagic, buf[0:8])
	}
	// Version before CRC, as in DecodeCurrent: a newer container version
	// need not keep the v1 CRC offset.
	if err := checkContainerVersion(
		kind.String(),
		binary.LittleEndian.Uint16(buf[8:10]),
		binary.LittleEndian.Uint16(buf[10:12]),
		binary.LittleEndian.Uint16(buf[12:14]),
	); err != nil {
		return ContainerHeader{}, err
	}
	if got, want := binary.LittleEndian.Uint32(buf[56:60]), Checksum(buf[0:56]); got != want {
		return ContainerHeader{}, fmt.Errorf("%w: container header crc 0x%08x, want 0x%08x",
			ErrChecksum, got, want)
	}
	if got := binary.LittleEndian.Uint16(buf[14:16]); got != ContainerHeaderSize {
		return ContainerHeader{}, fmt.Errorf("%w: container header length %d, want %d",
			ErrCorrupt, got, ContainerHeaderSize)
	}
	if flags := binary.LittleEndian.Uint32(buf[36:40]); flags != 0 {
		return ContainerHeader{}, fmt.Errorf("%w: container flags 0x%08x", ErrReservedBits, flags)
	}
	if reserved := binary.LittleEndian.Uint32(buf[60:64]); reserved != 0 {
		return ContainerHeader{}, fmt.Errorf("%w: container reserved bytes 0x%08x", ErrReservedBits, reserved)
	}
	h := ContainerHeader{
		Kind:          kind,
		Generation:    binary.LittleEndian.Uint64(buf[16:24]),
		CreatedSec:    int64(binary.LittleEndian.Uint64(buf[24:32])),
		CreatedNanos:  binary.LittleEndian.Uint32(buf[32:36]),
		RecordCount:   binary.LittleEndian.Uint64(buf[40:48]),
		FirstSequence: binary.LittleEndian.Uint64(buf[48:56]),
	}
	if h.Generation == 0 {
		return ContainerHeader{}, fmt.Errorf("%w: container generation is zero", ErrCorrupt)
	}
	if h.CreatedNanos > maxNanos {
		return ContainerHeader{}, fmt.Errorf("%w: created nanoseconds %d", ErrNonCanonical, h.CreatedNanos)
	}
	if err := validateContainerCounts(h, ErrCorrupt); err != nil {
		return ContainerHeader{}, err
	}
	return h, nil
}

// CheckpointFooter is the decoded 32-byte checkpoint footer. A checkpoint is
// invalid without it.
type CheckpointFooter struct {
	// Generation equals the header and CURRENT.
	Generation uint64
	// RecordCount equals the header and the sequential scan.
	RecordCount uint64
	// FileCRC is the CRC-32C of all header+record bytes before the footer.
	FileCRC uint32
}

// AppendCheckpointFooter appends the 32-byte v1.0 encoding of f to dst.
func AppendCheckpointFooter(dst []byte, f CheckpointFooter) ([]byte, error) {
	if f.Generation == 0 {
		return dst, fmt.Errorf("%w: footer generation must be non-zero", ErrSnapshotInvalid)
	}
	var buf [CheckpointFooterSize]byte
	copy(buf[0:8], magicFooter[:])
	binary.LittleEndian.PutUint64(buf[8:16], f.Generation)
	binary.LittleEndian.PutUint64(buf[16:24], f.RecordCount)
	binary.LittleEndian.PutUint32(buf[24:28], f.FileCRC)
	binary.LittleEndian.PutUint32(buf[28:32], Checksum(buf[0:28]))
	return append(dst, buf[:]...), nil
}

// DecodeCheckpointFooter validates and decodes an exactly 32-byte footer.
// Equality with the header/scan is the scanner's cross-check (slice 2).
func DecodeCheckpointFooter(buf []byte) (CheckpointFooter, error) {
	if len(buf) != CheckpointFooterSize {
		return CheckpointFooter{}, fmt.Errorf("%w: checkpoint footer is %d bytes, want %d",
			ErrCorrupt, len(buf), CheckpointFooterSize)
	}
	if [8]byte(buf[0:8]) != magicFooter {
		return CheckpointFooter{}, fmt.Errorf("%w: footer magic %q", ErrBadMagic, buf[0:8])
	}
	if got, want := binary.LittleEndian.Uint32(buf[28:32]), Checksum(buf[0:28]); got != want {
		return CheckpointFooter{}, fmt.Errorf("%w: footer crc 0x%08x, want 0x%08x", ErrChecksum, got, want)
	}
	f := CheckpointFooter{
		Generation:  binary.LittleEndian.Uint64(buf[8:16]),
		RecordCount: binary.LittleEndian.Uint64(buf[16:24]),
		FileCRC:     binary.LittleEndian.Uint32(buf[24:28]),
	}
	if f.Generation == 0 {
		return CheckpointFooter{}, fmt.Errorf("%w: footer generation is zero", ErrCorrupt)
	}
	return f, nil
}

// validateContainerCounts enforces the v1 cross-field rules the header
// comments promise (impossible metadata must never be emitted or accepted
// as canonical bytes, even under a valid checksum):
//   - WAL: RecordCount is always zero (growing file; exact count lives in
//     the scanner), FirstSequence is 1-based and therefore non-zero.
//   - Checkpoint: empty means RecordCount==0 with FirstSequence==0;
//     non-empty means FirstSequence==1 exactly.
func validateContainerCounts(h ContainerHeader, wrap error) error {
	switch h.Kind {
	case ContainerWAL:
		if h.RecordCount != 0 {
			return fmt.Errorf("%w: WAL header record count %d, must be zero", wrap, h.RecordCount)
		}
		if h.FirstSequence == 0 {
			return fmt.Errorf("%w: WAL first sequence is zero (sequences are 1-based)", wrap)
		}
	case ContainerCheckpoint:
		switch {
		case h.RecordCount == 0 && h.FirstSequence != 0:
			return fmt.Errorf("%w: empty checkpoint with first sequence %d, must be zero", wrap, h.FirstSequence)
		case h.RecordCount != 0 && h.FirstSequence != 1:
			return fmt.Errorf("%w: non-empty checkpoint first sequence %d, must be 1", wrap, h.FirstSequence)
		}
	}
	return nil
}
