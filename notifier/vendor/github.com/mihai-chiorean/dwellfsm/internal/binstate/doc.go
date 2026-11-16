// Package binstate is the file layer of the accepted ADR 0011 compact
// binary snapshot/WAL persistence design, covering slices 2 and 3 of the
// implementation plan (ADR 0011 Appendix F).
//
// Slice 2 is the read-only layer: the full-file checkpoint/WAL scanner and
// verifier, the scan-built bounded identity index, and the OpenReader
// surface backing the future `dwellfsm state` verify/inspect/export tooling
// and the public OpenBinaryReader API. The read-only layer never mutates a
// store.
//
// Slice 3 is the writer and crash recovery: the exclusive-writer OpenStore
// surface (the internal precursor of the public OpenBinaryStore), the WAL
// append path under the B.1 sync policies, the ACTIVE/POISONED/CLOSED
// lifecycle, writable valid-prefix recovery (torn-tail truncation), and the
// thirteen-step B.2 generation publication engine that store creation — and
// later the slice-4 compactor — drive. Automatic compaction policy,
// migration/repair tooling, and the Runtime binding are slices 4 and 5.
//
// # Package location
//
// Like internal/binstate/format (slice 1), this package is deliberately
// internal: the design forbids shipping production format constants or public
// API before the full implementation passes review. When the public API
// ships, the root package wraps OpenReader as OpenBinaryReader and this
// package's sentinel errors join the public ErrBinary* names.
//
// # Generation atomicity and the torn-tail contract
//
// The scanner enforces the ADR's generation-atomicity invariant: CURRENT is
// the only authority selecting a generation, the checkpoint must be
// byte-exact (header, records, footer, file CRC, exact EOF), and the WAL is
// valid only as a prefix of complete, contiguous, checksummed records whose
// first sequence continues the checkpoint's record count. Only a physically
// incomplete final WAL suffix is recoverable (reported, never silently
// dropped); a complete frame with a bad checksum is corruption even at
// physical EOF, and classification is ordered — a complete header is
// validated (CRC, limits, sequence) before payload EOF is considered, and a
// complete payload is CRC- and semantically validated before trailer EOF is
// considered — so a short tail can never suppress an earlier verified
// contradiction.
//
// # Read-only tolerance
//
// The reader decodes state payloads in format.ModeReadOnly: a higher state
// minor whose minimum-reader requirement is satisfied is readable, and
// unknown optional TLVs are verified, preserved, and exposed on the decoded
// snapshot. Unknown required TLVs, unknown container/envelope minors, and
// every unsupported major are refused (ADR 0011 A.5). Because a read-only
// open cannot round-trip unknown bytes through Save, the Reader deliberately
// does NOT implement the root StateStore interface — it cannot be bound to
// Runtime even by mistake (the A.5 acceptance fix).
//
// # Filesystem discipline
//
// On Linux, every open is dirfd-relative with O_NOFOLLOW|O_CLOEXEC after a
// no-follow component walk; managed files must be regular, link count 1, on
// the directory's device (ADR 0011 B.5). The reader takes the shared
// advisory LOCK so it cannot run beside a writable store, and holds it for
// the reader's lifetime. The writable store takes the exclusive LOCK
// (any other holder is ErrBusy), rejects group/world-writable managed
// directories, routes every mutation through the dirfd-relative write
// layer, and reclaims candidate orphan names only under the A.1
// stat/re-stat identity protocol. Non-Linux platforms fail closed per the
// ADR B.4 support matrix.
package binstate
