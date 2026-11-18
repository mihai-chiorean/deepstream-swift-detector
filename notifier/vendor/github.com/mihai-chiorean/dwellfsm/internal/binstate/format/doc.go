// Package format is the pure encode/decode layer for the accepted ADR 0011
// compact binary snapshot/WAL persistence format (format v1). It is slice 1 of
// the implementation plan (ADR 0011 Appendix F): constants, bounded
// encoder/decoder, CRC-32C framing, the CURRENT manifest, container headers,
// the record envelope, the state payload codec, the TLV extension mechanism,
// the digest/key-arena index primitives, and nothing else. It performs no
// filesystem I/O, holds no locks, and owns no store lifecycle; the scanner,
// writer, recovery, and compaction layers are later slices.
//
// # Package location
//
// ADR 0011 does not name a package path. This package is deliberately under
// internal/ because the design forbids shipping production format constants or
// public API before the full implementation passes review: the future root
// dwellfsm.BinaryStore (slice 3) and `dwellfsm state` tooling (slice 2) import
// this package, while external modules cannot. The root package will wrap this
// package's sentinel errors into the public ErrBinary* names when the API
// ships; until then every sentinel here is the codec-layer authority.
//
// This package must not import the root dwellfsm package (the root store will
// import it, so the reverse import would cycle). Snapshot therefore mirrors
// dwellfsm.StreamSnapshot field-for-field with explicit wire-width integer
// types; semantic-validation and JSON parity with the root type are pinned by
// external tests in this directory that import both packages.
//
// # Byte order and version domains
//
// All integer and IEEE-754 fields are little-endian, written and read through
// encoding/binary.LittleEndian only — the codec never reinterprets memory, so
// it is correct on any host endianness. The three version domains of ADR 0011
// Appendix A.5 are independent and never aliased: the CURRENT/container
// domain, the record-envelope domain, and the state-payload domain each carry
// their own major/minor/minimum-reader triple with their own evolution rules.
//
// # Bounded decode
//
// Every declared length and count is validated against Limits before any
// allocation or slicing, per the ADR resource-budget table. Arbitrary input
// bytes must never panic, index outside a buffer, or allocate beyond the
// configured limits; the fuzz targets in this package enforce that.
//
// CRC-32C (Castagnoli) detects accidental damage only; it is not a MAC and
// this package makes no authentication claim.
package format
