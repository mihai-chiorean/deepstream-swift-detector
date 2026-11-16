// Package protocol defines the sidecar wire-protocol types for `dwellfsm
// serve`. Protocol version 1 is line-delimited JSON (JSONL): one UTF-8 frame
// per line, terminated by '\n'. Every frame carries a "v" version number and
// a "type" discriminator, both at the top level.
//
// The Go types in this package are the canonical schema. The companion spec
// document is docs/sidecar-protocol-v1.md — JSON tag names here match the
// spec verbatim. Non-Go clients should be able to read that document and
// write valid frames without consulting the Go source.
//
// This package is wire-format only. It deliberately has no transport,
// no batching, no compression, and no Sink integration — those live in the
// transport packages (PB-3 stdin reader, PB-4 stdout sink).
package protocol

import (
	"bytes"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"math"
	"strings"
	"time"
	"unicode/utf8"
)

// Version is the only protocol version this build speaks. Bump in lockstep
// with docs/sidecar-protocol-v1.md when a breaking wire change ships.
const Version = 1

// Frame type discriminator values. Every frame's "type" field MUST be one of
// these constants. Non-Go clients use the same string verbatim.
const (
	TypeHello  = "hello"
	TypeSample = "sample"
	TypeEvent  = "event"
	TypeAck    = "ack"
	TypeError  = "error"
)

// Event Kind strings carried in EventMessage.Kind. These match
// dwellfsm.EventKind.String() so an Event constructed from a library event
// round-trips through the wire without translation tables.
const (
	KindPresent = "PRESENT"
	KindAbsent  = "ABSENT"
	KindGone    = "GONE"
)

// Error code registry. The sidecar emits these on the error frame's Code
// field. Operators and clients match exact strings; do not localize.
const (
	// CodeBadFrame: the line is not lossless Unicode JSON (malformed UTF-8 or
	// an unpaired surrogate escape), or the top-level value is not an object.
	// Recovery: skip the line and continue.
	CodeBadFrame = "BAD_FRAME"
	// CodeUnknownType: the "type" discriminator is missing or names a frame
	// kind this build does not understand. Recovery: skip the line.
	CodeUnknownType = "UNKNOWN_TYPE"
	// CodeProtocolVersion: the "v" field does not match this build's
	// Version constant. Recovery: terminate the session; an upgrade is
	// required on one side.
	CodeProtocolVersion = "PROTOCOL_VERSION"
	// CodeInvalidSchema: the frame is well-formed JSON but a required field
	// is missing or has the wrong type for its declared "type". Recovery:
	// skip the line.
	CodeInvalidSchema = "INVALID_SCHEMA"
	// CodeConnectionLimit: a connection-oriented input transport (type:
	// unix) refused this connection because its max_connections bound is
	// reached. Sent on the refused connection's own reverse direction,
	// followed immediately by close. Recovery: back off and reconnect (a
	// slot frees when another session ends). Registered;
	// decoders predating it classify the frame as INVALID_SCHEMA and skip
	// it — non-fatal, and the close that follows is the operative signal.
	CodeConnectionLimit = "CONNECTION_LIMIT"
)

// StreamRef identifies a logical stream on the wire. Mirrors
// dwellfsm.StreamID but is kept structurally independent so the Go library
// can evolve without dragging the wire format with it.
//
// Wire policy: the top-level JSON `stream` key MUST be present on every
// sample/event frame. The decoder enforces that. Beyond that, the six
// subkeys (org_id, asset_id, camera_id, zone_id, object_class, track_id)
// are producer-side discipline only — the decoder maps missing subkeys to
// the empty string, which is the same on-wire shape as the v0
// anonymous-stream contract (StreamRef with all components empty).
// Producers SHOULD emit camera_id/zone_id/object_class/track_id for
// forward-compatibility with later versions that may tighten the rule.
//
// Tenancy fields (org_id, asset_id) mirror dwellfsm.StreamID's OrgID and
// AssetID. They are OPTIONAL and tagged omitempty.
//
// Compatibility is directional, because the decoder runs with
// DisallowUnknownFields:
//
//   - Old sender -> new receiver: safe. An old sender omits the keys; the
//     new decoder maps the absent keys to empty strings (the v0
//     single-tenant contract).
//   - New sender -> new receiver: safe. A frame carrying the keys
//     round-trips the tenant/asset identity end-to-end.
//   - New sender (with NON-EMPTY tenancy) -> OLD receiver: REJECTED. The
//     old strict decoder treats org_id/asset_id as unknown keys and fails
//     the frame as INVALID_SCHEMA. omitempty narrows this to the
//     non-empty case only (an empty value is never written, so an old
//     receiver still accepts tenancy-less frames from a new sender).
//
// The practical rule: upgrade receivers to >= v0.2.1 before any sender
// starts stamping non-empty tenancy. This is additive (no field is
// removed, renamed, retyped, or made required) and does not need a v=2
// bump, but it is not unconditionally backward compatible in the
// new-sender -> old-receiver direction.
type StreamRef struct {
	OrgID       string `json:"org_id,omitempty"`
	AssetID     string `json:"asset_id,omitempty"`
	CameraID    string `json:"camera_id"`
	ZoneID      string `json:"zone_id"`
	ObjectClass string `json:"object_class"`
	TrackID     string `json:"track_id"`
}

// validate rejects identities whose delimiter-joined canonical key would be
// ambiguous or too large for dwellfsm's allocation-free event-ID path.
func (s StreamRef) validate() error {
	fields := [...]struct {
		name       string
		value      string
		allowSlash bool
	}{
		{"org_id", s.OrgID, false},
		{"asset_id", s.AssetID, false},
		{"camera_id", s.CameraID, true},
		{"zone_id", s.ZoneID, false},
		{"object_class", s.ObjectClass, false},
		{"track_id", s.TrackID, false},
	}
	const maxKeyBytes = 192 // dwellfsm.MaxStreamKeyBytes; kept wire-package independent
	keyBytes := len(fields) - 1
	for i := range fields {
		field := fields[i]
		keyBytes += len(field.value)
		if strings.Contains(field.value, "|") || (!field.allowSlash && strings.Contains(field.value, "/")) {
			return fmt.Errorf("stream.%s contains a reserved separator", field.name)
		}
	}
	if keyBytes > maxKeyBytes {
		return fmt.Errorf("stream canonical key is %d bytes; maximum is %d", keyBytes, maxKeyBytes)
	}
	return nil
}

// Hello is the handshake frame each side emits exactly once at the start of
// a session, before any other frame. It announces the speaker's protocol
// version, build string, and the optional feature list it supports.
//
// Compatibility rule: if either side sees a Hello with a V that does not
// match its own Version constant, it MUST emit an Error frame with
// CodeProtocolVersion and terminate the session. Forward-compatible
// negotiation is reserved for protocol v2.
type Hello struct {
	V         int      `json:"v"`
	Type      string   `json:"type"`
	Protocol  string   `json:"protocol"`
	Build     string   `json:"build"`
	Supported []string `json:"supported,omitempty"`
}

// SampleMessage is the input frame fed to the sidecar by an upstream
// producer (one per detection observation). Indicator is the raw presence
// signal in [0, 1]; At is the wall-clock time of the observation; ClientSeq
// is a per-stream monotonically increasing counter the producer maintains
// for idempotency (see the spec doc).
type SampleMessage struct {
	V         int       `json:"v"`
	Type      string    `json:"type"`
	Stream    StreamRef `json:"stream"`
	Indicator float64   `json:"indicator"`
	At        time.Time `json:"at"`
	ClientSeq uint64    `json:"client_seq"`
}

// EventMessage is the output frame emitted by the sidecar on every FSM
// state transition. Field semantics mirror dwellfsm.Event:
//
//   - EventID is a deterministic 32-char hex digest the library computes
//     from the StreamID/Sequence/At/Kind tuple. Use it as the idempotency
//     key on the downstream sink.
//   - Sequence is the per-stream monotonic event counter assigned by the
//     library Runtime. Gaps indicate dropped events.
//   - ConfigRev is the RuntimeConfig revision hash active at emit time.
//   - Metadata is an opaque map populated by intermediate sinks (e.g. a
//     VLM augmenter). Nil and empty are equivalent on the wire.
//
// EMA and Raw are the smoothed and raw indicator values at the moment of
// the transition. Kind is one of KindPresent / KindAbsent / KindGone.
type EventMessage struct {
	V         int            `json:"v"`
	Type      string         `json:"type"`
	EventID   string         `json:"event_id"`
	Stream    StreamRef      `json:"stream"`
	Kind      string         `json:"kind"`
	At        time.Time      `json:"at"`
	EMA       float64        `json:"ema"`
	Raw       float64        `json:"raw"`
	Sequence  uint64         `json:"sequence"`
	ConfigRev string         `json:"config_rev"`
	Metadata  map[string]any `json:"metadata,omitempty"`
}

// Ack is the optional reply confirming the sidecar has accepted a
// sample with the given (Stream, ClientSeq) tuple. Ack is best-effort:
// producers that don't need confirmations may ignore it.
//
// Stream is required because ClientSeq is per-stream and may start at
// zero — two streams both emitting client_seq=0 would be
// indistinguishable in an ack that only echoed the counter. Carrying
// the StreamRef makes acks unambiguous for multi-stream producers.
type Ack struct {
	V         int       `json:"v"`
	Type      string    `json:"type"`
	Stream    StreamRef `json:"stream"`
	ClientSeq uint64    `json:"client_seq"`
}

// Error is the failure frame. Code is one of the Code* constants above;
// Msg is a human-readable explanation. Error frames are advisory unless
// Code is CodeProtocolVersion, which is terminal.
type Error struct {
	V    int    `json:"v"`
	Type string `json:"type"`
	Code string `json:"code"`
	Msg  string `json:"msg"`
}

// rawFields is the map of top-level key → raw JSON value captured by
// scanTopLevelObject. Used by each frame's Validate to detect both
// missing keys and explicit `null` values for required fields. Without
// the raw bytes, a payload like `{"v":1,"type":"sample","indicator":null,...}`
// would decode to indicator=0 silently (encoding/json accepts null into
// non-pointer scalars as the zero value), contradicting the spec's
// "indicator: required" table entry.
type rawFields map[string]json.RawMessage

// jsonNull is the literal byte sequence encoding/json emits for a JSON
// null. We compare against this to detect explicit nulls without
// allocating a *bool or *T pointer for every required field.
var jsonNull = []byte("null")

// requireKeys returns an error naming the first missing-or-null key
// from want. A key whose raw value is the JSON literal `null` is
// treated identically to a missing key: the spec marks these fields
// required, and `null` is not a member of the documented JSON type for
// any of them.
func requireKeys(fields rawFields, frame string, want ...string) error {
	for _, k := range want {
		raw, ok := fields[k]
		if !ok {
			return fmt.Errorf("%s: missing required field %q", frame, k)
		}
		if bytes.Equal(bytes.TrimSpace(raw), jsonNull) {
			return fmt.Errorf("%s: required field %q is null", frame, k)
		}
	}
	return nil
}

// rejectPresentNull rejects explicit null for optional typed fields. Omission
// remains valid, but the JSON schemas do not include null in these fields'
// types and encoding/json would otherwise silently map it to a Go zero value.
func rejectPresentNull(fields rawFields, frame string, keys ...string) error {
	for _, key := range keys {
		raw, ok := fields[key]
		if ok && bytes.Equal(bytes.TrimSpace(raw), jsonNull) {
			return fmt.Errorf("%s: field %q must not be null", frame, key)
		}
	}
	return nil
}

// validateStreamNulls preserves the intentionally optional StreamRef subkeys
// while rejecting a subkey explicitly set to null. Nested duplicate keys keep
// encoding/json's documented last-wins behavior; only the final typed value is
// checked here.
func validateStreamNulls(fields rawFields, frame string) error {
	var streamFields rawFields
	if err := json.Unmarshal(fields["stream"], &streamFields); err != nil {
		return fmt.Errorf("%s: stream: %w", frame, err)
	}
	return rejectPresentNull(streamFields, frame+".stream",
		"org_id", "asset_id", "camera_id", "zone_id", "object_class", "track_id")
}

// Validate checks that the Hello frame's required keys are present in
// the on-wire frame and that the discriminator matches. encoding/json
// does not enforce "required" semantics; without this check a frame
// missing `protocol` or `build` would decode silently to the zero value.
func (m *Hello) Validate(fields rawFields) error {
	if err := requireKeys(fields, "hello", "v", "type", "protocol", "build"); err != nil {
		return err
	}
	if m.V != Version {
		return fmt.Errorf("hello: v=%d, want %d", m.V, Version)
	}
	if m.Type != TypeHello {
		return fmt.Errorf("hello: type=%q, want %q", m.Type, TypeHello)
	}
	if err := rejectPresentNull(fields, "hello", "supported"); err != nil {
		return err
	}
	return nil
}

// Validate checks SampleMessage required fields by inspecting the
// observed top-level key set. Numeric fields like indicator/client_seq
// can legitimately be zero on the wire, so a key-presence check is the
// only way to enforce "required" without rejecting valid zeros.
//
// Indicator range is also enforced here: the spec says indicator is in
// [0, 1] (it's the FSM's raw presence signal). Out-of-range values
// would otherwise leak into the EMA + threshold logic and produce
// nonsense state transitions. NaN and ±Inf are also rejected — they
// pass JSON decoding as float64 sentinels but break every downstream
// numeric operation.
func (m *SampleMessage) Validate(fields rawFields) error {
	if err := requireKeys(fields, "sample", "v", "type", "stream", "indicator", "at", "client_seq"); err != nil {
		return err
	}
	if m.V != Version {
		return fmt.Errorf("sample: v=%d, want %d", m.V, Version)
	}
	if m.Type != TypeSample {
		return fmt.Errorf("sample: type=%q, want %q", m.Type, TypeSample)
	}
	if err := validateStreamNulls(fields, "sample"); err != nil {
		return err
	}
	if err := m.Stream.validate(); err != nil {
		return fmt.Errorf("sample: %w", err)
	}
	if math.IsNaN(m.Indicator) || math.IsInf(m.Indicator, 0) {
		return fmt.Errorf("sample: indicator must be finite, got %v", m.Indicator)
	}
	if m.Indicator < 0 || m.Indicator > 1 {
		return fmt.Errorf("sample: indicator %v out of range [0, 1]", m.Indicator)
	}
	return nil
}

// Validate checks EventMessage required fields. Same key-presence
// approach as Sample for the numeric fields. Kind is enumerated, so we
// also reject unknown kind strings outright.
func (m *EventMessage) Validate(fields rawFields) error {
	if err := requireKeys(fields, "event",
		"v", "type", "event_id", "stream", "kind", "at",
		"ema", "raw", "sequence", "config_rev"); err != nil {
		return err
	}
	if m.V != Version {
		return fmt.Errorf("event: v=%d, want %d", m.V, Version)
	}
	if m.Type != TypeEvent {
		return fmt.Errorf("event: type=%q, want %q", m.Type, TypeEvent)
	}
	if err := validateStreamNulls(fields, "event"); err != nil {
		return err
	}
	if err := rejectPresentNull(fields, "event", "metadata"); err != nil {
		return err
	}
	if err := m.Stream.validate(); err != nil {
		return fmt.Errorf("event: %w", err)
	}
	switch m.Kind {
	case KindPresent, KindAbsent, KindGone:
	default:
		return fmt.Errorf("event: unknown kind %q (want PRESENT/ABSENT/GONE)", m.Kind)
	}
	return nil
}

// Validate checks Ack required fields. Stream is required so multi-
// stream producers can disambiguate concurrent counter values.
// client_seq is required as a JSON key (so a frame omitting it fails
// loudly), but its value MAY be zero — some producers initialize their
// counter at 0.
func (m *Ack) Validate(fields rawFields) error {
	if err := requireKeys(fields, "ack", "v", "type", "stream", "client_seq"); err != nil {
		return err
	}
	if m.V != Version {
		return fmt.Errorf("ack: v=%d, want %d", m.V, Version)
	}
	if m.Type != TypeAck {
		return fmt.Errorf("ack: type=%q, want %q", m.Type, TypeAck)
	}
	if err := validateStreamNulls(fields, "ack"); err != nil {
		return err
	}
	if err := m.Stream.validate(); err != nil {
		return fmt.Errorf("ack: %w", err)
	}
	return nil
}

// Validate checks Error required fields. Code MUST be one of the
// documented codes — an unknown code on the wire is itself a protocol
// violation, so we reject it as INVALID_SCHEMA at parse time rather than
// letting downstream code silently bin it.
func (m *Error) Validate(fields rawFields) error {
	if err := requireKeys(fields, "error", "v", "type", "code", "msg"); err != nil {
		return err
	}
	if m.V != Version {
		return fmt.Errorf("error: v=%d, want %d", m.V, Version)
	}
	if m.Type != TypeError {
		return fmt.Errorf("error: type=%q, want %q", m.Type, TypeError)
	}
	switch m.Code {
	case CodeBadFrame, CodeUnknownType, CodeProtocolVersion, CodeInvalidSchema, CodeConnectionLimit:
	default:
		return fmt.Errorf("error: unknown code %q", m.Code)
	}
	return nil
}

// ErrUnknownType is returned by Decode when the "type" field names a frame
// kind this build does not understand (or is missing entirely). Callers
// MAY respond with an Error frame whose Code is CodeUnknownType.
var ErrUnknownType = errors.New("protocol: unknown frame type")

// ErrProtocolVersion is returned by Decode when the "v" field does not
// match this build's Version constant. Callers MUST respond with an Error
// frame whose Code is CodeProtocolVersion and terminate the session.
var ErrProtocolVersion = errors.New("protocol: unsupported version")

// ErrInvalidSchema is returned by Decode when the frame is well-formed
// JSON with a recognized "type" but a field has the wrong shape — e.g. a
// missing required field or a type mismatch caught by encoding/json.
var ErrInvalidSchema = errors.New("protocol: invalid schema")

// ErrBadFrame is returned by Decode when the input is not lossless Unicode
// JSON text (malformed UTF-8 or an unpaired UTF-16 surrogate escape) or is not
// a valid JSON object (truncated, garbage, or non-object top level).
var ErrBadFrame = errors.New("protocol: bad frame")

// Decode parses a single line-delimited JSON frame and returns the
// concrete Go value for its discriminator. The returned msg is one of
// *Hello, *SampleMessage, *EventMessage, *Ack, *Error.
//
// Error contract (errors.Is-friendly):
//
//   - ErrBadFrame:        not lossless Unicode JSON or not a JSON object at all.
//   - ErrUnknownType:     no "type" field, or unknown type string.
//   - ErrProtocolVersion: "v" field missing or != Version.
//   - ErrInvalidSchema:   typed fields don't fit the declared shape.
//
// Decode uses encoding/json with DisallowUnknownFields so a stray field
// like "metdata" (typo) fails as ErrInvalidSchema instead of being
// silently dropped. This is the right tradeoff for a service contract.
func Decode(data []byte) (any, error) {
	// JSON exchanged by the sidecar is lossless Unicode text. encoding/json
	// deliberately replaces malformed UTF-8 and unpaired surrogate escapes
	// inside strings with U+FFFD, which can collapse distinct identity byte
	// sequences onto the same StreamRef. Reject before any JSON
	// tokenization/unmarshal can perform that coercion.
	if !utf8.Valid(data) {
		return nil, fmt.Errorf("%w: input is not valid UTF-8", ErrBadFrame)
	}
	if !validJSONUnicodeEscapes(data) {
		return nil, fmt.Errorf("%w: input contains an unpaired UTF-16 surrogate escape", ErrBadFrame)
	}

	// Empty/whitespace lines are not valid frames.
	if len(bytes.TrimSpace(data)) == 0 {
		return nil, fmt.Errorf("%w: empty line", ErrBadFrame)
	}

	// Pre-scan the top-level object to (a) confirm a single JSON value
	// (no trailing tokens), (b) confirm the value is an object, (c)
	// reject duplicate top-level keys, and (d) capture the top-level
	// key → raw-value map so each frame's Validate can detect missing
	// required fields and explicit JSON nulls.
	fields, err := scanTopLevelObject(data)
	if err != nil {
		return nil, fmt.Errorf("%w: %v", ErrBadFrame, err)
	}

	// Discriminator and version checks: decode "v" and "type" out of the
	// rawFields map (not via a header struct unmarshal) so that a
	// type mismatch on these specific fields maps to the documented
	// sentinel — not BAD_FRAME, which is reserved for "the line wasn't
	// a JSON object at all." A frame like `{"v":"1",...}` is a valid
	// JSON object whose v field is the wrong JSON type; it should
	// classify as PROTOCOL_VERSION (the version we cannot understand),
	// not as a structural framing failure.
	if !fieldPresent(fields, "v") {
		return nil, fmt.Errorf("%w: missing \"v\"", ErrProtocolVersion)
	}
	var v int
	if err := json.Unmarshal(fields["v"], &v); err != nil {
		return nil, fmt.Errorf("%w: %q is not a valid version number: %v", ErrProtocolVersion, fields["v"], err)
	}
	if v != Version {
		return nil, fmt.Errorf("%w: got v=%d, want v=%d", ErrProtocolVersion, v, Version)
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
		var m Hello
		if err := strictUnmarshal(data, &m); err != nil {
			return nil, fmt.Errorf("%w: hello: %v", ErrInvalidSchema, err)
		}
		if err := m.Validate(fields); err != nil {
			return nil, fmt.Errorf("%w: %v", ErrInvalidSchema, err)
		}
		return &m, nil
	case TypeSample:
		var m SampleMessage
		if err := strictUnmarshal(data, &m); err != nil {
			return nil, fmt.Errorf("%w: sample: %v", ErrInvalidSchema, err)
		}
		if err := m.Validate(fields); err != nil {
			return nil, fmt.Errorf("%w: %v", ErrInvalidSchema, err)
		}
		return &m, nil
	case TypeEvent:
		var m EventMessage
		if err := strictUnmarshal(data, &m); err != nil {
			return nil, fmt.Errorf("%w: event: %v", ErrInvalidSchema, err)
		}
		if err := m.Validate(fields); err != nil {
			return nil, fmt.Errorf("%w: %v", ErrInvalidSchema, err)
		}
		return &m, nil
	case TypeAck:
		var m Ack
		if err := strictUnmarshal(data, &m); err != nil {
			return nil, fmt.Errorf("%w: ack: %v", ErrInvalidSchema, err)
		}
		if err := m.Validate(fields); err != nil {
			return nil, fmt.Errorf("%w: %v", ErrInvalidSchema, err)
		}
		return &m, nil
	case TypeError:
		var m Error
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

// fieldPresent reports whether key was observed on the wire AND its
// value is not JSON null. Used at the version/discriminator level so a
// missing OR null "v" both map to PROTOCOL_VERSION (terminal), and a
// missing OR null "type" both map to UNKNOWN_TYPE (skip).
func fieldPresent(fields rawFields, key string) bool {
	raw, ok := fields[key]
	if !ok {
		return false
	}
	return !bytes.Equal(bytes.TrimSpace(raw), jsonNull)
}

// scanTopLevelObject walks the JSON token stream once to enforce four
// invariants encoding/json doesn't give us for free, and returns the
// map of top-level key → raw JSON value:
//
//  1. The top-level value is a single JSON object (not an array, not a
//     scalar, not two objects on one line).
//  2. There is no trailing token after the object closes.
//  3. No top-level key appears twice — duplicate keys are a real attack
//     vector against the (peek header → decode typed) two-pass pattern,
//     where the peek sees one "type" and the typed decode sees another.
//  4. The observed key → raw-value map is returned so each frame's
//     Validate can detect (a) missing required keys, and (b) explicit
//     JSON nulls for required fields. Both cases would otherwise decode
//     to the Go zero value silently.
//
// Scope: duplicate-key rejection is top-level only. Nested duplicate
// keys (e.g. inside `stream` or `metadata`) are left to encoding/json's
// last-wins behavior. Two reasons: (a) the practical risk for this
// protocol lives at the discriminator level, and (b) recursive duplicate
// rejection would force a full hand-rolled JSON walker for marginal
// benefit. This limitation is also documented in the spec's framing
// section.
func scanTopLevelObject(data []byte) (rawFields, error) {
	dec := json.NewDecoder(bytes.NewReader(data))
	tok, err := dec.Token()
	if err != nil {
		return nil, err
	}
	delim, ok := tok.(json.Delim)
	if !ok || delim != '{' {
		return nil, fmt.Errorf("top-level value is not an object (got %v)", tok)
	}
	seen := make(rawFields, 8)
	for dec.More() {
		// Next token is a key.
		ktok, err := dec.Token()
		if err != nil {
			return nil, err
		}
		key, ok := ktok.(string)
		if !ok {
			return nil, fmt.Errorf("expected object key, got %v", ktok)
		}
		if _, dup := seen[key]; dup {
			return nil, fmt.Errorf("duplicate top-level key %q", key)
		}
		// Consume the value as raw bytes so each Validate can later
		// distinguish "key present, non-null value" from "key present,
		// JSON null" without re-parsing.
		var raw json.RawMessage
		if err := dec.Decode(&raw); err != nil {
			return nil, err
		}
		seen[key] = raw
	}
	// Consume the closing '}'.
	if _, err := dec.Token(); err != nil {
		return nil, err
	}
	// Reject trailing tokens (a second object, scalar, etc.).
	if _, err := dec.Token(); !errors.Is(err, io.EOF) {
		if err != nil {
			return nil, err
		}
		return nil, errors.New("trailing data after top-level object")
	}
	return seen, nil
}

// strictUnmarshal is encoding/json with DisallowUnknownFields. We use a
// json.Decoder so the flag is reachable; the global json.Unmarshal does not
// expose it.
//
// Trailing-token detection is handled upstream by scanTopLevelObject, which
// runs before strictUnmarshal in Decode's flow. This helper is therefore
// only responsible for the typed-shape check.
func strictUnmarshal(data []byte, v any) error {
	dec := json.NewDecoder(bytes.NewReader(data))
	dec.DisallowUnknownFields()
	return dec.Decode(v)
}
