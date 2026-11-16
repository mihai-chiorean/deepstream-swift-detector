// v2_binary.go — the protocol v2 binary sample plane codec.
//
// Design: docs/design/sidecar-binary-frames.md (accepted). This file is the
// bytes↔records layer only: no transport, no handle table, no session state.
// The JSON control plane (register/unregister, errors, hello) stays JSON —
// binary framing carries samples, per the dual-protocol-permanence contract
// (JSONL v1 is never deprecated; binary is a per-connection opt-in).
//
// # Wire layout (normative, little-endian throughout)
//
// Every deployment target (amd64, arm64) is little-endian; network byte
// order would buy nothing but a swap per field. Common header, 4 bytes:
//
//	[u16 len][u8 type][u8 ver]
//
// `len` counts every byte after the len field itself (type + ver + body).
// `ver` is BinaryVersion (0x02). Frame types:
//
//	0x00 CONTROL       body: one UTF-8 JSON object (v2 control schema)
//	0x01 SAMPLE        body: [u32 handle][f64 indicator][i64 at_unix_nanos][u64 client_seq]  (28 B, 32 total)
//	0x02 SAMPLE_BATCH  body: [u16 count][u16 reserved] then count × 32-byte records:
//	                         [u32 handle][u32 flags][f64 indicator][i64 at_unix_nanos][u64 client_seq]
//
// Batch records are 32 bytes (not the packed 28) for 8-byte alignment; the
// extra u32 is a flags field that MUST be zero in v2 — enforce-zero keeps
// every bit assignable later. The single SAMPLE frame has no flags field
// (the benched 32-byte layout); consequently SampleRecord surfaces no Flags
// field at all: v2 defines no flag bits, and a future version that assigns
// them will surface them then.
//
// # Failure taxonomy (two-tier, normative — design §3/§4)
//
// Frame-STRUCTURE violations are desync-class and connection-fatal: a
// length-prefixed stream has no magic byte to resync on, so any header or
// framing violation means a client codec bug and the connection must die
// (BAD_FRAME, design §4.1). All structural violations are reported as
// *FrameStructureError; classify with IsConnectionFatal. Structural means:
// truncated or oversized input, len-prefix disagreeing with the frame,
// unknown type, wrong ver, per-type len bounds, count/len mismatch,
// count == 0 or count > MaxBatchRecords, nonzero reserved, nonzero record
// flags, empty CONTROL payload.
//
// RECORD-VALUE violations are per-record and non-fatal: frame boundaries
// are intact, so a bad record is skipped, counted, and reported while the
// remaining records of a batch ARE decoded (rejecting 63 good samples for
// one bad indicator would force a double-submitting retry). These are
// reported as RecordError values: non-finite indicator, indicator outside
// [0,1], handle zero (handle 0 is reserved; the handle-table existence
// check lives in the session layer, not here).
//
// Decisions this file makes where the design leaves room (called out in
// the PR, mirrored in godoc below):
//
//   - count == 0 is a structural violation. An empty batch is a producer
//     bug; rejecting now is compatible with loosening later, not vice versa.
//   - Decoders take exactly one frame: trailing bytes after the declared
//     length are structural (the read loop owns re-framing, not the codec).
//   - at_unix_nanos accepts any i64, negatives included — v1 imposes no
//     time bounds either; ordering is the FSM's per-stream concern.
//   - Encoders validate what decoders enforce (they refuse to build frames
//     that would fail decode), so encode∘decode is total on valid records.
package protocol

import (
	"encoding/binary"
	"errors"
	"fmt"
	"math"
)

// BinaryVersion is the `ver` header byte every v2 binary frame carries.
// A future layout change bumps this so a v3 frame is detectable per-frame.
const BinaryVersion byte = 0x02

// Frame type discriminator bytes (the `type` header byte).
const (
	// FrameControl carries one UTF-8 JSON object of the v2 control
	// schema. Payload bytes are opaque to this codec; JSON decoding
	// is the session layer's job.
	FrameControl byte = 0x00
	// FrameSample is the single 32-byte sample frame.
	FrameSample byte = 0x01
	// FrameSampleBatch carries 1..MaxBatchRecords 32-byte sample records.
	FrameSampleBatch byte = 0x02
)

// Frame size constants. All sizes are total frame bytes (len prefix
// included) unless named otherwise.
const (
	// LenPrefixLen is the size of the u16 length prefix a read loop
	// consumes before it knows the rest of the frame's size.
	LenPrefixLen = 2
	// FrameHeaderLen is the common header: len prefix + type + ver.
	FrameHeaderLen = 4
	// SampleFrameLen is the exact total size of a SAMPLE frame.
	SampleFrameLen = 32
	// BatchFrameHeaderLen is the SAMPLE_BATCH fixed prefix:
	// [u16 len][u8 type][u8 ver][u16 count][u16 reserved].
	BatchFrameHeaderLen = 8
	// BatchRecordLen is the size of one SAMPLE_BATCH record.
	BatchRecordLen = 32
	// MaxBatchRecords caps SAMPLE_BATCH count (6 + 32×1024 = 32,774
	// fits the u16 len with headroom).
	MaxBatchRecords = 1024
	// MaxControlPayload is the largest CONTROL body: the u16 len minus
	// the type and ver bytes. Tighter than the 1 MiB JSONL line bound,
	// and fine — registration objects are hundreds of bytes. Oversize
	// control payloads are a producer bug.
	MaxControlPayload = 65535 - 2
	// MaxFrameLen is the largest possible total frame size any v2 frame
	// may occupy: len prefix + max u16 len. Read loops may use it to
	// size a receive buffer that fits every legal frame.
	MaxFrameLen = LenPrefixLen + 65535
)

// SampleRecord is the decoded form of one binary sample — the payload of
// a SAMPLE frame or one SAMPLE_BATCH record. It carries a u32 stream
// handle in place of the six StreamRef strings; the handle→StreamID
// binding is established by the JSON `register` control message and is
// out of scope for this codec.
//
// The batch record's on-wire u32 flags field is deliberately absent: v2
// defines no flag bits and the codec enforces zero on both encode and
// decode.
type SampleRecord struct {
	// Handle is the client-assigned dense stream handle (1..max_streams).
	// Zero is reserved and rejected as a record-value violation.
	Handle uint32
	// Indicator is the raw presence signal, finite and in [0,1].
	Indicator float64
	// AtUnixNanos is the observation wall-clock time as UTC Unix
	// nanoseconds (good through 2262). Any i64 is accepted at the codec
	// level; ordering is enforced per-stream by the FSM, as in v1.
	AtUnixNanos int64
	// ClientSeq is the per-stream producer counter (reserved idempotency
	// key for a future ack/dedup layer, design §6 Q2). Opaque here.
	ClientSeq uint64
}

// FrameStructureError reports a frame-structure violation — the
// desync-class, connection-fatal tier of the v2 failure taxonomy. Any
// error from this codec that satisfies errors.As(err, new(*FrameStructureError))
// (equivalently: IsConnectionFatal) means the byte stream can no longer be
// trusted: emit a BAD_FRAME error and close the connection (design §4.1).
// Reason is human-readable diagnostic text; programs must branch on the
// type, never the text.
type FrameStructureError struct {
	Reason string
}

func (e *FrameStructureError) Error() string {
	return "protocol: bad frame: " + e.Reason
}

// IsConnectionFatal reports whether err is a frame-structure violation
// that must kill the connection per the design's no-resync policy. False
// for per-record errors (RecordError) and for nil.
func IsConnectionFatal(err error) bool {
	var fse *FrameStructureError
	return errors.As(err, &fse)
}

// RecordReason enumerates record-value violations. The zero value is
// reserved so an uninitialized RecordError is visibly invalid.
type RecordReason uint8

const (
	_ RecordReason = iota
	// ReasonNonFinite: indicator is NaN or ±Inf.
	ReasonNonFinite
	// ReasonOutOfRange: indicator is finite but outside [0,1].
	ReasonOutOfRange
	// ReasonZeroHandle: handle is 0, the reserved never-valid handle.
	ReasonZeroHandle
)

// String returns the stable diagnostic name for the reason.
func (r RecordReason) String() string {
	switch r {
	case ReasonNonFinite:
		return "non-finite indicator"
	case ReasonOutOfRange:
		return "indicator out of range [0,1]"
	case ReasonZeroHandle:
		return "zero handle"
	default:
		return fmt.Sprintf("unknown record reason %d", uint8(r))
	}
}

// RecordError reports a record-value violation — the per-record,
// non-fatal tier of the v2 failure taxonomy. DecodeSampleBatch appends
// these to a caller-owned slice (frame decoding continues); DecodeSample
// returns one as its error. Frame boundaries are intact when a
// RecordError is reported: skip and count, do not kill the connection.
type RecordError struct {
	// Index is the record's position within its batch (0 for a single
	// SAMPLE frame).
	Index int
	// Handle is the record's wire handle as read (0 for ReasonZeroHandle).
	Handle uint32
	// Reason classifies the violation.
	Reason RecordReason
}

func (e *RecordError) Error() string {
	return fmt.Sprintf("protocol: bad record %d (handle %d): %s", e.Index, e.Handle, e.Reason)
}

// checkRecord returns the RecordReason for rec, or 0 if valid.
func checkRecord(handle uint32, indicator float64) RecordReason {
	// NaN is the only value for which both comparisons below are false,
	// but IsInf must be explicit: +Inf > 1 catches it, -Inf < 0 catches
	// it — so range checks alone would suffice for Inf; NaN needs IsNaN.
	// Keep the explicit trio for clarity; the design names NaN/Inf and
	// out-of-range as distinct reasons.
	switch {
	case handle == 0:
		return ReasonZeroHandle
	case math.IsNaN(indicator) || math.IsInf(indicator, 0):
		return ReasonNonFinite
	case indicator < 0 || indicator > 1:
		return ReasonOutOfRange
	default:
		return 0
	}
}

// structuralf builds a *FrameStructureError. Error-path only; allocates.
func structuralf(format string, args ...any) error {
	return &FrameStructureError{Reason: fmt.Sprintf(format, args...)}
}

// CheckHeaderPrefix validates the common 4-byte header BEFORE the body
// has been read: ver == BinaryVersion, known type, and the declared len
// within that type's structural bounds. Read loops MUST call this on
// the first FrameHeaderLen bytes and kill the connection on error
// before waiting for any body byte — otherwise a desynced stream (raw
// JSON after a binary upgrade, a corrupted header) would have its
// garbage interpreted as a length prefix and the loop would silently
// swallow up to 64 KiB of noise, or block for bytes that never come,
// instead of failing fast with BAD_FRAME (design §4.1: header
// violations are detected immediately, no resync).
//
// bodyLen is the number of bytes the loop must read after hdr to
// complete the frame (declared len minus the type and ver bytes).
// Checks NOT performed here (they need the body): SAMPLE_BATCH
// count/len agreement, nonzero reserved, record flags — the full-frame
// decoders own those. Zero allocations on success.
func CheckHeaderPrefix(hdr []byte) (frameType byte, bodyLen int, err error) {
	if len(hdr) < FrameHeaderLen {
		return 0, 0, structuralf("truncated header: %d bytes, need %d", len(hdr), FrameHeaderLen)
	}
	declared := int(binary.LittleEndian.Uint16(hdr[0:2]))
	typ, ver := hdr[2], hdr[3]
	if ver != BinaryVersion {
		return 0, 0, structuralf("ver 0x%02x, want 0x%02x", ver, BinaryVersion)
	}
	total := LenPrefixLen + declared // total frame bytes if the body arrives
	switch typ {
	case FrameControl:
		if total < FrameHeaderLen+1 {
			return 0, 0, structuralf("empty CONTROL payload")
		}
	case FrameSample:
		if total != SampleFrameLen {
			return 0, 0, structuralf("SAMPLE frame is %d bytes, want %d", total, SampleFrameLen)
		}
	case FrameSampleBatch:
		recBytes := total - BatchFrameHeaderLen
		switch {
		case recBytes < BatchRecordLen:
			return 0, 0, structuralf("SAMPLE_BATCH frame is %d bytes, need at least %d",
				total, BatchFrameHeaderLen+BatchRecordLen)
		case recBytes%BatchRecordLen != 0:
			return 0, 0, structuralf("SAMPLE_BATCH record bytes %d not a multiple of %d", recBytes, BatchRecordLen)
		case recBytes/BatchRecordLen > MaxBatchRecords:
			return 0, 0, structuralf("SAMPLE_BATCH holds %d records, max %d", recBytes/BatchRecordLen, MaxBatchRecords)
		}
	default:
		return 0, 0, structuralf("unknown frame type 0x%02x", typ)
	}
	return typ, total - FrameHeaderLen, nil
}

// ParseFrameHeader validates the common 4-byte header and the frame's
// structural envelope, returning the frame type and the body length
// (bytes after the header, i.e. frame[FrameHeaderLen:]).
//
// The codec's exact-frame contract: frame MUST be exactly one complete
// frame — the declared u16 len plus the 2-byte prefix must equal
// len(frame). Truncation and trailing bytes are both structural
// violations; slicing the stream into frames is the read loop's job
// (read LenPrefixLen bytes, then declared-len more, then hand the whole
// slice here).
//
// Checks performed: minimum length, exact-length match, ver ==
// BinaryVersion, known type, and per-type len bounds (SAMPLE exactly
// SampleFrameLen; SAMPLE_BATCH within header + 1..MaxBatchRecords
// records and record-aligned; CONTROL payload non-empty). Every failure
// is a *FrameStructureError. Zero allocations on success.
func ParseFrameHeader(frame []byte) (frameType byte, bodyLen int, err error) {
	if len(frame) < FrameHeaderLen {
		return 0, 0, structuralf("truncated header: %d bytes, need %d", len(frame), FrameHeaderLen)
	}
	declared := int(binary.LittleEndian.Uint16(frame[0:2]))
	if got := len(frame) - LenPrefixLen; declared != got {
		return 0, 0, structuralf("len prefix %d disagrees with frame size %d", declared, got)
	}
	// The exact-length match above makes CheckHeaderPrefix's declared-
	// length bounds equivalent to bounds on len(frame); ver/type/per-
	// type checks are shared with the read loop's header-first path.
	return CheckHeaderPrefix(frame[:FrameHeaderLen])
}

// requireType re-runs the structural envelope checks and additionally
// pins the frame type, for the type-specific decoders.
func requireType(frame []byte, want byte) error {
	typ, _, err := ParseFrameHeader(frame)
	if err != nil {
		return err
	}
	if typ != want {
		return structuralf("frame type 0x%02x, decoder wants 0x%02x", typ, want)
	}
	return nil
}

// putHeader writes the 4-byte common header. bodyLen must already be
// validated to fit u16 (len = 2 + bodyLen counts type + ver + body).
func putHeader(dst []byte, typ byte, bodyLen int) {
	binary.LittleEndian.PutUint16(dst[0:2], uint16(2+bodyLen)) //nolint:gosec // bounds pre-validated by callers
	dst[2] = typ
	dst[3] = BinaryVersion
}

// putRecordBody writes the 28-byte handle/indicator/at/seq tuple at
// dst[0:28] — the shared tail layout of SAMPLE bodies and (offset by the
// flags word) batch records.
func putRecordBody(dst []byte, rec SampleRecord) {
	binary.LittleEndian.PutUint32(dst[0:4], rec.Handle)
	binary.LittleEndian.PutUint64(dst[4:12], math.Float64bits(rec.Indicator))
	binary.LittleEndian.PutUint64(dst[12:20], uint64(rec.AtUnixNanos)) //nolint:gosec // two's-complement round-trip, not a range conversion
	binary.LittleEndian.PutUint64(dst[20:28], rec.ClientSeq)
}

// getRecordBody reads the 28-byte tuple written by putRecordBody.
func getRecordBody(src []byte) SampleRecord {
	return SampleRecord{
		Handle:      binary.LittleEndian.Uint32(src[0:4]),
		Indicator:   math.Float64frombits(binary.LittleEndian.Uint64(src[4:12])),
		AtUnixNanos: int64(binary.LittleEndian.Uint64(src[12:20])), //nolint:gosec // two's-complement round-trip
		ClientSeq:   binary.LittleEndian.Uint64(src[20:28]),
	}
}

// putBatchRecord writes one 32-byte SAMPLE_BATCH record at dst[0:32]:
// [u32 handle][u32 flags=0][f64 indicator][i64 at_unix_nanos][u64 client_seq].
// Note the flags word sits BETWEEN handle and indicator — the batch
// record is not the SAMPLE body with a prefix.
func putBatchRecord(dst []byte, rec SampleRecord) {
	binary.LittleEndian.PutUint32(dst[0:4], rec.Handle)
	binary.LittleEndian.PutUint32(dst[4:8], 0) // flags, MUST be zero in v2
	binary.LittleEndian.PutUint64(dst[8:16], math.Float64bits(rec.Indicator))
	binary.LittleEndian.PutUint64(dst[16:24], uint64(rec.AtUnixNanos)) //nolint:gosec // two's-complement round-trip
	binary.LittleEndian.PutUint64(dst[24:32], rec.ClientSeq)
}

// getBatchRecord reads the record written by putBatchRecord (flags are
// read separately by the structural pre-scan).
func getBatchRecord(src []byte) SampleRecord {
	return SampleRecord{
		Handle:      binary.LittleEndian.Uint32(src[0:4]),
		Indicator:   math.Float64frombits(binary.LittleEndian.Uint64(src[8:16])),
		AtUnixNanos: int64(binary.LittleEndian.Uint64(src[16:24])), //nolint:gosec // two's-complement round-trip
		ClientSeq:   binary.LittleEndian.Uint64(src[24:32]),
	}
}

// AppendSample appends one encoded SAMPLE frame (SampleFrameLen bytes)
// to dst and returns the extended slice, append-style. Zero allocations
// when dst has capacity.
//
// Encode validates what decode enforces: a record-value violation
// (RecordError) is returned instead of producing a frame the peer would
// have to skip.
func AppendSample(dst []byte, rec SampleRecord) ([]byte, error) {
	if reason := checkRecord(rec.Handle, rec.Indicator); reason != 0 {
		return dst, &RecordError{Handle: rec.Handle, Reason: reason}
	}
	n := len(dst)
	dst = append(dst, make([]byte, SampleFrameLen)...)
	buf := dst[n:]
	putHeader(buf, FrameSample, SampleFrameLen-FrameHeaderLen)
	putRecordBody(buf[FrameHeaderLen:], rec)
	return dst, nil
}

// DecodeSample decodes exactly one SAMPLE frame. Zero allocations on
// success.
//
// Error tiers: *FrameStructureError (connection-fatal; see
// IsConnectionFatal) for envelope violations, *RecordError (skip and
// count, Index 0) for record-value violations. On error the returned
// record is the zero SampleRecord.
func DecodeSample(frame []byte) (SampleRecord, error) {
	if err := requireType(frame, FrameSample); err != nil {
		return SampleRecord{}, err
	}
	rec := getRecordBody(frame[FrameHeaderLen:])
	if reason := checkRecord(rec.Handle, rec.Indicator); reason != 0 {
		return SampleRecord{}, &RecordError{Handle: rec.Handle, Reason: reason}
	}
	return rec, nil
}

// AppendSampleBatch appends one encoded SAMPLE_BATCH frame to dst and
// returns the extended slice. One batch is one perception tick: one
// write(2) on the producer, one Runtime.SubmitBatch on the sidecar.
// Zero allocations when dst has capacity.
//
// len(recs) must be 1..MaxBatchRecords, and every record must be valid —
// a producer asking to encode an invalid record gets the corresponding
// RecordError (with its Index set) rather than a frame the peer would
// partially reject. Record flags are written as zero, as v2 requires.
func AppendSampleBatch(dst []byte, recs []SampleRecord) ([]byte, error) {
	if len(recs) == 0 {
		return dst, structuralf("empty batch: count must be >= 1")
	}
	if len(recs) > MaxBatchRecords {
		return dst, structuralf("batch of %d records, max %d", len(recs), MaxBatchRecords)
	}
	for i := range recs {
		if reason := checkRecord(recs[i].Handle, recs[i].Indicator); reason != 0 {
			return dst, &RecordError{Index: i, Handle: recs[i].Handle, Reason: reason}
		}
	}
	total := BatchFrameHeaderLen + len(recs)*BatchRecordLen
	n := len(dst)
	dst = append(dst, make([]byte, total)...)
	buf := dst[n:]
	putHeader(buf, FrameSampleBatch, total-FrameHeaderLen)
	binary.LittleEndian.PutUint16(buf[4:6], uint16(len(recs))) //nolint:gosec // len(recs) <= MaxBatchRecords
	binary.LittleEndian.PutUint16(buf[6:8], 0)                 // reserved, MUST be zero
	for i := range recs {
		putBatchRecord(buf[BatchFrameHeaderLen+i*BatchRecordLen:], recs[i])
	}
	return dst, nil
}

// DecodeSampleBatch decodes exactly one SAMPLE_BATCH frame with the
// two-tier failure semantics of design §3:
//
//   - Structural violations (envelope per ParseFrameHeader, count field
//     disagreeing with len, count 0 or > MaxBatchRecords, nonzero
//     reserved, nonzero record flags) return a *FrameStructureError with
//     dst and bad returned unchanged — nothing from the frame may be
//     trusted, and the connection must die.
//   - Record-value violations are per-record: the offending record is
//     appended to bad as a RecordError (Index = its position) and
//     decoding continues; all valid records are appended to dst.
//
// dst and bad are caller-owned scratch, append-style — pass them with
// capacity retained across calls (s = s[:0]) for zero steady-state
// allocations; the alloc gate holds this path to 0. err is nil whenever
// the frame was structurally sound, even if every record was bad —
// callers detect per-record loss via len(bad), not err.
func DecodeSampleBatch(frame []byte, dst []SampleRecord, bad []RecordError) (recs []SampleRecord, badRecs []RecordError, err error) {
	if err := requireType(frame, FrameSampleBatch); err != nil {
		return dst, bad, err
	}
	count := int(binary.LittleEndian.Uint16(frame[4:6]))
	if want := (len(frame) - BatchFrameHeaderLen) / BatchRecordLen; count != want {
		// Covers count == 0 and count > MaxBatchRecords too:
		// ParseFrameHeader already pinned the record region to
		// 1..MaxBatchRecords whole records.
		return dst, bad, structuralf("count %d disagrees with frame size (%d records)", count, want)
	}
	if reserved := binary.LittleEndian.Uint16(frame[6:8]); reserved != 0 {
		return dst, bad, structuralf("nonzero reserved field 0x%04x", reserved)
	}
	// Structural pre-scan of record flags: nonzero flags are
	// desync-class (design §3), so no record may be delivered from a
	// frame carrying any nonzero flags — scan before appending anything.
	for i := range count {
		rec := frame[BatchFrameHeaderLen+i*BatchRecordLen:]
		if flags := binary.LittleEndian.Uint32(rec[4:8]); flags != 0 {
			return dst, bad, structuralf("record %d: nonzero flags 0x%08x", i, flags)
		}
	}
	for i := range count {
		rec := getBatchRecord(frame[BatchFrameHeaderLen+i*BatchRecordLen:])
		if reason := checkRecord(rec.Handle, rec.Indicator); reason != 0 {
			bad = append(bad, RecordError{Index: i, Handle: rec.Handle, Reason: reason})
			continue
		}
		dst = append(dst, rec)
	}
	return dst, bad, nil
}

// AppendControl appends one encoded CONTROL frame carrying payload (one
// UTF-8 JSON object of the v2 control schema) to dst and returns the
// extended slice. The codec does not inspect the payload beyond its
// size — JSON validity is the session layer's contract. Payload must be
// 1..MaxControlPayload bytes.
func AppendControl(dst []byte, payload []byte) ([]byte, error) {
	if len(payload) == 0 {
		return dst, structuralf("empty CONTROL payload")
	}
	if len(payload) > MaxControlPayload {
		return dst, structuralf("CONTROL payload %d bytes, max %d", len(payload), MaxControlPayload)
	}
	n := len(dst)
	dst = append(dst, make([]byte, FrameHeaderLen)...)
	putHeader(dst[n:], FrameControl, len(payload))
	return append(dst, payload...), nil
}

// DecodeControl decodes exactly one CONTROL frame and returns its JSON
// payload bytes. The returned slice ALIASES frame (zero-copy): it is
// valid only as long as the caller's frame buffer is not reused. All
// failures are structural (*FrameStructureError).
func DecodeControl(frame []byte) ([]byte, error) {
	if err := requireType(frame, FrameControl); err != nil {
		return nil, err
	}
	return frame[FrameHeaderLen:], nil
}
