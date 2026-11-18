package format

import (
	"encoding/binary"
	"fmt"
)

// CURRENT manifest (ADR 0011 A.1): the only authority selecting a generation.
const (
	// CurrentSize is the exact byte length of a CURRENT manifest.
	CurrentSize = 48

	// ContainerFormatMajor/Minor/MinReaderMinor are the v1.0 CURRENT and
	// checkpoint/WAL container version fields. The v1.0 reader rejects every
	// unknown container minor even when the minimum-reader field is zero
	// (A.5): the fixed headers have no v1.0 preservation mechanism.
	ContainerFormatMajor    = 1
	ContainerFormatMinor    = 0
	ContainerMinReaderMinor = 0
)

var magicCurrent = [8]byte{'D', 'W', 'F', 'S', 'C', 'U', 'R', 0}

// Current is the decoded CURRENT manifest. Version fields are constants in
// v1.0 and are validated, not carried.
type Current struct {
	// Generation is the non-zero generation both data files share.
	Generation uint64
	// CheckpointBytes is the exact byte length of the named checkpoint file.
	CheckpointBytes uint64
	// WALFirstSequence is the first record sequence of the named WAL:
	// checkpoint record count + 1.
	WALFirstSequence uint64
}

// AppendCurrent appends the 48-byte v1.0 CURRENT encoding of c to dst.
// Generation must be non-zero.
func AppendCurrent(dst []byte, c Current) ([]byte, error) {
	if c.Generation == 0 {
		return dst, fmt.Errorf("%w: CURRENT generation must be non-zero", ErrSnapshotInvalid)
	}
	if c.WALFirstSequence == 0 {
		// Sequences are 1-based (checkpoint record count + 1), so zero is
		// an impossible v1 manifest and must never become canonical bytes.
		return dst, fmt.Errorf("%w: CURRENT WAL first sequence must be non-zero", ErrSnapshotInvalid)
	}
	var buf [CurrentSize]byte
	copy(buf[0:8], magicCurrent[:])
	binary.LittleEndian.PutUint16(buf[8:10], ContainerFormatMajor)
	binary.LittleEndian.PutUint16(buf[10:12], ContainerFormatMinor)
	binary.LittleEndian.PutUint16(buf[12:14], ContainerMinReaderMinor)
	binary.LittleEndian.PutUint16(buf[14:16], CurrentSize)
	binary.LittleEndian.PutUint64(buf[16:24], c.Generation)
	binary.LittleEndian.PutUint64(buf[24:32], c.CheckpointBytes)
	binary.LittleEndian.PutUint64(buf[32:40], c.WALFirstSequence)
	// buf[40:44] flags: zero.
	binary.LittleEndian.PutUint32(buf[44:48], Checksum(buf[0:44]))
	return append(dst, buf[:]...), nil
}

// DecodeCurrent validates and decodes an exactly 48-byte CURRENT manifest.
func DecodeCurrent(buf []byte) (Current, error) {
	if len(buf) != CurrentSize {
		return Current{}, fmt.Errorf("%w: CURRENT is %d bytes, want %d", ErrCorrupt, len(buf), CurrentSize)
	}
	if [8]byte(buf[0:8]) != magicCurrent {
		return Current{}, fmt.Errorf("%w: CURRENT magic %q", ErrBadMagic, buf[0:8])
	}
	// Version is validated before the CRC: a genuinely newer container
	// version need not keep the v1 CRC offset, so checking the v1 CRC first
	// would misreport a valid future manifest as corruption and bury the
	// migration guidance. The cost is that random damage to the version
	// bytes reports unsupported-version rather than checksum.
	if err := checkContainerVersion(
		"CURRENT",
		binary.LittleEndian.Uint16(buf[8:10]),
		binary.LittleEndian.Uint16(buf[10:12]),
		binary.LittleEndian.Uint16(buf[12:14]),
	); err != nil {
		return Current{}, err
	}
	if got, want := binary.LittleEndian.Uint32(buf[44:48]), Checksum(buf[0:44]); got != want {
		return Current{}, fmt.Errorf("%w: CURRENT crc 0x%08x, want 0x%08x", ErrChecksum, got, want)
	}
	if got := binary.LittleEndian.Uint16(buf[14:16]); got != CurrentSize {
		return Current{}, fmt.Errorf("%w: CURRENT manifest length %d, want %d", ErrCorrupt, got, CurrentSize)
	}
	if flags := binary.LittleEndian.Uint32(buf[40:44]); flags != 0 {
		return Current{}, fmt.Errorf("%w: CURRENT flags 0x%08x", ErrReservedBits, flags)
	}
	c := Current{
		Generation:       binary.LittleEndian.Uint64(buf[16:24]),
		CheckpointBytes:  binary.LittleEndian.Uint64(buf[24:32]),
		WALFirstSequence: binary.LittleEndian.Uint64(buf[32:40]),
	}
	if c.Generation == 0 {
		return Current{}, fmt.Errorf("%w: CURRENT generation is zero", ErrCorrupt)
	}
	if c.WALFirstSequence == 0 {
		// Sequences are 1-based; a zero here is impossible v1 metadata even
		// with a valid checksum (see AppendCurrent).
		return Current{}, fmt.Errorf("%w: CURRENT WAL first sequence is zero", ErrCorrupt)
	}
	return c, nil
}

// checkContainerVersion enforces the A.5 container-domain rule: major must be
// 1 and minor exactly 0. An unknown minor is rejected even with a zero
// minimum-reader field, and v1.0 requires the reserved minimum-reader field
// itself to be zero because the fixed header is byte-exact.
func checkContainerVersion(domain string, major, minor, minReader uint16) error {
	if major != ContainerFormatMajor || minor != ContainerFormatMinor || minReader != ContainerMinReaderMinor {
		return fmt.Errorf(
			"%w: %s version %d.%d (min reader %d); this reader supports exactly %d.%d and cannot preserve unknown fixed-header rules — use a newer reader or copy-on-write migration",
			ErrUnsupportedVersion, domain, major, minor, minReader,
			ContainerFormatMajor, ContainerFormatMinor,
		)
	}
	return nil
}
