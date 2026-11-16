// v2_control.go — the protocol v2 JSON control-plane message types.
//
// Design: docs/design/sidecar-binary-frames.md §2 ("StreamID interning").
// The control plane stays JSON in every mode — these messages ride either
// as JSONL lines (v2 JSONL session) or inside a binary CONTROL frame
// (v2 binary session; see v2_binary.go). Only the sample plane ever goes
// binary.
//
// A `register` message binds a client-assigned dense u32 handle to a full
// StreamRef once; subsequent binary sample frames carry only the handle.
// Handles are client-assigned so registration needs no round-trip: a
// producer registers and streams frames back-to-back on the in-order
// channel. `unregister` frees the slot (per-track streams churn handles).
//
// Layering: Validate here is SHAPE-only, mirroring the v1 messages —
// required keys present and non-null, version and discriminator match,
// field types fit. Handle-range admission (1..max_streams), the
// idempotent/HANDLE_IN_USE re-registration rules, and stream leases are
// session-state concerns owned by cmd/dwellfsm/transport/session; the
// wire codec cannot know max_streams and does not try.
package protocol

import (
	"encoding/json"
	"fmt"
	"unicode/utf8"
)

// Version2 is the JSON "v" field value for protocol v2 control messages.
// Distinct from BinaryVersion (the binary frame header byte, also 0x02):
// one is a JSON number on the control plane, the other a wire byte on
// the sample plane. They are both "2" by design, not by accident — one
// protocol version, two encodings.
const Version2 = 2

// Protocol v2 frame type discriminators (in addition to the v1 Type*
// constants, which remain valid in v2 sessions).
const (
	// TypeRegister binds a client-assigned handle to a StreamRef for
	// the current session.
	TypeRegister = "register"
	// TypeUnregister releases a previously registered handle.
	TypeUnregister = "unregister"
)

// Framing names for the v2 hello's "framing" field and the sidecar
// config's input[].framing admission ceiling. The empty string on a v2
// hello means FramingJSONL (framing is optional; omitting it selects a
// v2 JSONL session per the design's hello matrix).
const (
	// FramingJSONL selects line-delimited JSON for the sample plane.
	FramingJSONL = "jsonl"
	// FramingBinary selects length-prefixed binary frames for the
	// sample plane (v2_binary.go). Once a client's hello declares it,
	// that client's send direction is binary frames exclusively.
	FramingBinary = "binary"
)

// Protocol v2 error code registry, extending the v1 Code* constants.
// Session/registration errors per design §2; on a shared v1 JSONL output
// these ride in v1-enveloped error frames (strict v1 consumers skip them
// as INVALID_SCHEMA, non-fatal by design); on a session's own reverse
// direction they ride as v2 error frames.
const (
	// CodeUnknownHandle: a sample frame referenced a handle with no live
	// registration in this session. Frame skipped and counted (frame
	// boundaries are intact — a client ordering bug, not desync);
	// repeated occurrences kill the connection (session policy).
	CodeUnknownHandle = "UNKNOWN_HANDLE"
	// CodeStreamLimit: registration rejected because the handle is
	// outside 1..max_streams, or an admission cap (e.g. multi_stream)
	// would be exceeded. Recovery: fix producer configuration.
	CodeStreamLimit = "STREAM_LIMIT"
	// CodeHandleInUse: re-registration of a live handle with a
	// DIFFERENT StreamRef. The registration is ignored — silent
	// rebinding would misattribute samples. Re-registering the same
	// handle with the same StreamRef is idempotent and NOT an error.
	CodeHandleInUse = "HANDLE_IN_USE"
	// CodeStreamBusy: the StreamRef is already leased — by another live
	// session, or by this session under a different handle. Recovery:
	// wait for the holding session's teardown (or unregister).
	CodeStreamBusy = "STREAM_BUSY"
)

// HelloV2 is the protocol v2 client hello: the v1 Hello shape plus an
// optional Framing field selecting the sample-plane encoding for the
// session (design §2, hello matrix). It is always the FIRST line on the
// wire — a JSONL line even when it upgrades the session to binary
// framing, because the upgrade takes effect on the byte after the
// hello's '\n' (unilateral, no reply required).
//
// Framing semantics: "" or "jsonl" selects a v2 JSONL session (v2
// control vocabulary available; samples remain JSONL); "binary" makes
// the client's send direction length-prefixed binary frames
// exclusively, from the next byte. Any other value is INVALID_SCHEMA.
//
// The sidecar's own egress hello stays v1-shaped on stdio regardless of
// configured version; only a Unix input connection's reply hello
// mirrors the accepted session version.
type HelloV2 struct {
	V         int      `json:"v"`
	Type      string   `json:"type"`
	Protocol  string   `json:"protocol"`
	Build     string   `json:"build"`
	Supported []string `json:"supported,omitempty"`
	Framing   string   `json:"framing,omitempty"`
}

// Validate checks HelloV2 required keys and discriminators, mirroring
// the v1 Hello rules. `framing` is optional; when present it must be
// one of FramingJSONL / FramingBinary.
func (m *HelloV2) Validate(fields rawFields) error {
	if err := requireKeys(fields, "hello", "v", "type", "protocol", "build"); err != nil {
		return err
	}
	if m.V != Version2 {
		return fmt.Errorf("hello: v=%d, want %d", m.V, Version2)
	}
	if m.Type != TypeHello {
		return fmt.Errorf("hello: type=%q, want %q", m.Type, TypeHello)
	}
	if err := rejectPresentNull(fields, "hello", "supported", "framing"); err != nil {
		return err
	}
	switch m.Framing {
	case "", FramingJSONL, FramingBinary:
	default:
		return fmt.Errorf("hello: unknown framing %q (want %q or %q)", m.Framing, FramingJSONL, FramingBinary)
	}
	return nil
}

// RegisterMessage is the v2 control frame binding Handle to Stream for
// the lifetime of the session (handles are session-scoped: a reconnect
// re-registers everything; nothing survives a sidecar restart).
//
// Valid handles are 1..max_streams (config, default
// session.DefaultMaxStreams); 0 is reserved. Density is deliberate: the
// per-sample lookup is a flat array index, and clients simply count up
// from 1. The u32 width is wire headroom, not a promise that all 2^32
// values are usable.
type RegisterMessage struct {
	V      int       `json:"v"`
	Type   string    `json:"type"`
	Handle uint32    `json:"handle"`
	Stream StreamRef `json:"stream"`
}

// Validate checks RegisterMessage required keys and discriminators.
// Stream reuses the v1 wire policy verbatim: the `stream` key MUST be
// present; its six subkeys are producer-side discipline, with missing
// subkeys mapping to empty strings (the v0 anonymous-stream contract).
// Handle range is NOT checked here (shape vs. admission — see the file
// comment); the key must merely be present, non-null, and a valid u32
// (enforced by the typed unmarshal).
func (m *RegisterMessage) Validate(fields rawFields) error {
	if err := requireKeys(fields, "register", "v", "type", "handle", "stream"); err != nil {
		return err
	}
	if m.V != Version2 {
		return fmt.Errorf("register: v=%d, want %d", m.V, Version2)
	}
	if m.Type != TypeRegister {
		return fmt.Errorf("register: type=%q, want %q", m.Type, TypeRegister)
	}
	if err := validateStreamNulls(fields, "register"); err != nil {
		return err
	}
	if err := m.Stream.validate(); err != nil {
		return fmt.Errorf("register: %w", err)
	}
	return nil
}

// UnregisterMessage is the v2 control frame releasing Handle (and its
// stream lease). Producers SHOULD unregister on track death — per-track
// streams churn handles constantly.
type UnregisterMessage struct {
	V      int    `json:"v"`
	Type   string `json:"type"`
	Handle uint32 `json:"handle"`
}

// Validate checks UnregisterMessage required keys and discriminators.
func (m *UnregisterMessage) Validate(fields rawFields) error {
	if err := requireKeys(fields, "unregister", "v", "type", "handle"); err != nil {
		return err
	}
	if m.V != Version2 {
		return fmt.Errorf("unregister: v=%d, want %d", m.V, Version2)
	}
	if m.Type != TypeUnregister {
		return fmt.Errorf("unregister: type=%q, want %q", m.Type, TypeUnregister)
	}
	return nil
}

// ErrorV2 is the v2 error frame. It is the v1 Error shape plus an
// optional Handle identifying the registration or sample frame the error
// concerns (design: {"v":2,"type":"error","code":"UNKNOWN_HANDLE",
// "handle":9,...}). Handle 0 means "not handle-specific" and is omitted
// on the wire.
//
// Code may be any v1 or v2 registry code: v2 sessions still emit the v1
// codes (BAD_FRAME on a structural binary-frame violation, for one).
type ErrorV2 struct {
	V      int    `json:"v"`
	Type   string `json:"type"`
	Code   string `json:"code"`
	Msg    string `json:"msg"`
	Handle uint32 `json:"handle,omitempty"`
}

// Validate checks ErrorV2 required keys and that Code is in the union of
// the v1 and v2 registries — an unknown code on the wire is itself a
// protocol violation, as in v1. `handle` is optional.
func (m *ErrorV2) Validate(fields rawFields) error {
	if err := requireKeys(fields, "error", "v", "type", "code", "msg"); err != nil {
		return err
	}
	if m.V != Version2 {
		return fmt.Errorf("error: v=%d, want %d", m.V, Version2)
	}
	if m.Type != TypeError {
		return fmt.Errorf("error: type=%q, want %q", m.Type, TypeError)
	}
	if err := rejectPresentNull(fields, "error", "handle"); err != nil {
		return err
	}
	switch m.Code {
	case CodeBadFrame, CodeUnknownType, CodeProtocolVersion, CodeInvalidSchema,
		CodeUnknownHandle, CodeStreamLimit, CodeHandleInUse, CodeStreamBusy:
	default:
		return fmt.Errorf("error: unknown code %q", m.Code)
	}
	return nil
}

// DecodeV2Control parses one v2 JSON control-plane message — a JSONL
// line in a v2 JSONL session, the first-line v2 hello, or the payload
// of a binary CONTROL frame (DecodeControl hands over exactly these
// bytes). The returned msg is one of *HelloV2, *RegisterMessage,
// *UnregisterMessage, *ErrorV2.
//
// Scope: this is the v2 control vocabulary only. A v2 session's
// downward-tolerated v1 frames (sample lines in a v2 JSONL session,
// etc.) route through the existing v1 Decode at the session layer,
// which owns per-line version dispatch. Message types the v2 control
// plane does not define here (acks) are later PRs and decode as
// ErrUnknownType until they land.
//
// Error contract mirrors v1 Decode (errors.Is-friendly): ErrBadFrame for
// malformed UTF-8, an unpaired UTF-16 surrogate escape, or non-object input;
// ErrProtocolVersion for a missing/wrong "v" (anything but 2 — including 1:
// the caller decides whether a v1 frame belongs here before calling),
// ErrUnknownType for a missing/unknown "type", and ErrInvalidSchema for shape
// violations. Duplicate top-level keys and trailing tokens are policed exactly
// as in v1 (scanTopLevelObject).
func DecodeV2Control(data []byte) (any, error) {
	// Keep the v2 JSON control plane on the same lossless-Unicode contract as
	// v1. These checks must precede scanTopLevelObject/encoding/json so
	// malformed identity text cannot be normalized to U+FFFD and collide.
	if !utf8.Valid(data) {
		return nil, fmt.Errorf("%w: input is not valid UTF-8", ErrBadFrame)
	}
	if !validJSONUnicodeEscapes(data) {
		return nil, fmt.Errorf("%w: input contains an unpaired UTF-16 surrogate escape", ErrBadFrame)
	}

	fields, err := scanTopLevelObject(data)
	if err != nil {
		return nil, fmt.Errorf("%w: %v", ErrBadFrame, err)
	}
	if !fieldPresent(fields, "v") {
		return nil, fmt.Errorf("%w: missing \"v\"", ErrProtocolVersion)
	}
	var v int
	if err := json.Unmarshal(fields["v"], &v); err != nil {
		return nil, fmt.Errorf("%w: %q is not a valid version number: %v", ErrProtocolVersion, fields["v"], err)
	}
	if v != Version2 {
		return nil, fmt.Errorf("%w: got v=%d, want v=%d", ErrProtocolVersion, v, Version2)
	}
	if !fieldPresent(fields, "type") {
		return nil, fmt.Errorf("%w: missing \"type\"", ErrUnknownType)
	}
	var typ string
	if err := json.Unmarshal(fields["type"], &typ); err != nil {
		return nil, fmt.Errorf("%w: %q is not a valid type string: %v", ErrUnknownType, fields["type"], err)
	}

	switch typ {
	case TypeHello:
		var m HelloV2
		if err := strictUnmarshal(data, &m); err != nil {
			return nil, fmt.Errorf("%w: hello: %v", ErrInvalidSchema, err)
		}
		if err := m.Validate(fields); err != nil {
			return nil, fmt.Errorf("%w: %v", ErrInvalidSchema, err)
		}
		return &m, nil
	case TypeRegister:
		var m RegisterMessage
		if err := strictUnmarshal(data, &m); err != nil {
			return nil, fmt.Errorf("%w: register: %v", ErrInvalidSchema, err)
		}
		if err := m.Validate(fields); err != nil {
			return nil, fmt.Errorf("%w: %v", ErrInvalidSchema, err)
		}
		return &m, nil
	case TypeUnregister:
		var m UnregisterMessage
		if err := strictUnmarshal(data, &m); err != nil {
			return nil, fmt.Errorf("%w: unregister: %v", ErrInvalidSchema, err)
		}
		if err := m.Validate(fields); err != nil {
			return nil, fmt.Errorf("%w: %v", ErrInvalidSchema, err)
		}
		return &m, nil
	case TypeError:
		var m ErrorV2
		if err := strictUnmarshal(data, &m); err != nil {
			return nil, fmt.Errorf("%w: error: %v", ErrInvalidSchema, err)
		}
		if err := m.Validate(fields); err != nil {
			return nil, fmt.Errorf("%w: %v", ErrInvalidSchema, err)
		}
		return &m, nil
	default:
		return nil, fmt.Errorf("%w: %q", ErrUnknownType, typ)
	}
}
