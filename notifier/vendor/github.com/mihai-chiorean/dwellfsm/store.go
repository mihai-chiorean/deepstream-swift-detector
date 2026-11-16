package dwellfsm

import (
	"bufio"
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"log/slog"
	"os"
	"sync"
	"time"
	"unicode/utf8"
)

const compactionThreshold = 10 * 1024 * 1024 // 10 MB

// StreamSnapshot is the full durable per-stream state. It is written on
// every state-transition event so that after an OOM-kill, the process can
// restore all relevant machine-internal state and resume correctly.
//
// Schema versioning: Version=0 (or absent) means the old minimal format;
// known-only snapshots carry Version=1. Version=2 is written conditionally
// after the explicit-observation path first needs state that v1 cannot
// represent. When loading a Version=0 snapshot into
// new code the added fields are zero-valued — that is the correct backward-
// compatible behaviour (slightly degraded durability, same as before this fix).
//
// AdapterState, SmootherState, and EstimatorState are opaque byte blobs
// written by components implementing the respective Stateful* interface.
// They are omitted from JSON when nil so old snapshots decode cleanly.
//
// LastFiredAt is kind-indexed (EventPresent=0, EventAbsent=1, EventGone=2).
// The custom (Marshal|Unmarshal)JSON shim preserves the legacy wire format —
// a JSON object keyed by EventKind's integer-string ("0"/"1"/"2"), with only
// non-zero times emitted. The in-memory representation is a fixed-size array
// so the snapshot-build path is allocation-free; see runtime.go:buildSnapshot.
//
// Byte-stability invariant (PA-3): snapshots produced by runtime.buildSnapshot
// serialize byte-identically to what the old map[EventKind]time.Time field
// produced. The Marshal/Unmarshal pair preserves HTML-escape semantics
// (none — see MarshalJSON for the JSON.Encoder.SetEscapeHTML(false) plumbing).
// This byte-stability promise applies to JSON-representable values. JSON
// marshaling rejects malformed UTF-8 in every StreamID field and LastEventID
// rather than letting encoding/json replace distinct raw bytes with U+FFFD.
// One narrow asymmetry: a hand-constructed StreamSnapshot{} with a nil
// LastFiredAt map previously serialized as "last_fired_at":null; the new
// shim always emits an object ("{}" or populated). Both forms decode
// equivalently (TestStreamSnapshot_WireFormat_NullDecodes pins this);
// buildSnapshot never produced "null" because it always pre-allocated a
// non-nil map.
type StreamSnapshot struct {
	SavedAt     time.Time    `json:"saved_at"`
	LastFiredAt [3]time.Time `json:"-"`
	// AbsentSince is the wall-clock time when the FSM last entered StateAbsent
	// after a PRESENT→ABSENT transition. Zero means the machine was not absent
	// (or the snapshot predates this field).
	AbsentSince time.Time `json:"absent_since,omitempty"`
	// PresentSince is reserved for future use. Zero is the safe zero value.
	PresentSince time.Time `json:"present_since,omitempty"`
	// LastSampleAt is the wall-clock time of the last accepted sample. Used to
	// guard the out-of-order timestamp check after a restart.
	LastSampleAt time.Time `json:"last_sample_at,omitempty"`
	// AdapterState is opaque bytes written by adapters implementing StatefulAdapter.
	AdapterState []byte `json:"adapter_state,omitempty"`
	// SmootherState is opaque bytes written by smoothers implementing StatefulSmoother.
	SmootherState []byte `json:"smoother_state,omitempty"`
	// EstimatorState is opaque bytes written by estimators implementing StatefulEstimator.
	EstimatorState []byte   `json:"estimator_state,omitempty"`
	StreamID       StreamID `json:"stream_id"`
	LastEventID    string   `json:"last_event_id"`
	// NaNInfSampleCount is the cumulative count of samples dropped for being NaN or ±Inf.
	NaNInfSampleCount uint64 `json:"nan_inf_sample_count,omitempty"`
	// OutOfOrderSampleCount is the cumulative count of samples dropped for going backwards in time.
	OutOfOrderSampleCount uint64 `json:"out_of_order_sample_count,omitempty"`
	// ComponentFaultCount is the cumulative count of invalid values returned by
	// custom smoothers, estimators, and threshold adapters.
	ComponentFaultCount uint64 `json:"component_fault_count,omitempty"`
	// Sequence is the last Runtime-owned event sequence persisted for this
	// stream. Restoring it preserves monotonic event ordering across process
	// restarts and TTL/Forget eviction.
	Sequence uint64  `json:"sequence,omitempty"`
	EMAValue float64 `json:"ema_value"`
	State    State   `json:"state"`
	// GoneSent records whether EventGone has already fired for the current
	// absence period. Prevents re-firing GONE immediately after a restart.
	GoneSent bool `json:"gone_sent,omitempty"`
	// PreRollCount preserves an in-progress pre-roll gate across snapshots.
	PreRollCount int `json:"pre_roll_count,omitempty"`
	// Version is the snapshot schema version.
	//   0 (or absent): original minimal format.
	//   1: full machine state as of codex finding #3 fix.
	//   2: explicit evidence validity and the paused logical evidence clock.
	// Known-only machines continue writing byte-identical Version=1 snapshots.
	// Loading Version=0 snapshots in new code leaves new fields at zero values.
	Version int `json:"version,omitempty"`
	// EvidenceAt is the logical component/dwell time. It advances only across
	// intervals whose preceding observation was Known.
	EvidenceAt time.Time `json:"evidence_at,omitempty"`
	// LastKnownEvidenceAt is the logical time of the most recent measurement
	// pipeline update. During UNKNOWN it can precede EvidenceAt by the final
	// Known→Unknown observation interval.
	LastKnownEvidenceAt time.Time `json:"last_known_evidence_at,omitempty"`
	// UnknownSince is wall time at the start of the current UNKNOWN interval.
	// It is zero whenever Evidence is not EvidenceUnknown.
	UnknownSince           time.Time      `json:"unknown_since,omitempty"`
	UnknownCount           uint64         `json:"unknown_count,omitempty"`
	KnownRecoveryCount     uint64         `json:"known_recovery_count,omitempty"`
	InvalidValidityCount   uint64         `json:"invalid_validity_count,omitempty"`
	OutOfOrderUnknownCount uint64         `json:"out_of_order_unknown_count,omitempty"`
	Evidence               EvidenceStatus `json:"evidence,omitempty"`
	HasKnownEvidence       bool           `json:"has_known_evidence,omitempty"`
}

// streamSnapshotWire mirrors StreamSnapshot's declaration order exactly,
// substituting LastFiredAt with a pre-rendered json.RawMessage. Keeping
// declaration order identical preserves byte-stable JSON output:
// encoding/json emits fields in source order. Pre-rendering avoids the
// per-event map allocation that the encoder would otherwise pay to
// serialize a map[EventKind]time.Time (or any string-keyed substitute).
type streamSnapshotWire struct {
	SavedAt                time.Time       `json:"saved_at"`
	LastFiredAt            json.RawMessage `json:"last_fired_at"`
	AbsentSince            time.Time       `json:"absent_since,omitempty"`
	PresentSince           time.Time       `json:"present_since,omitempty"`
	LastSampleAt           time.Time       `json:"last_sample_at,omitempty"`
	AdapterState           []byte          `json:"adapter_state,omitempty"`
	SmootherState          []byte          `json:"smoother_state,omitempty"`
	EstimatorState         []byte          `json:"estimator_state,omitempty"`
	StreamID               StreamID        `json:"stream_id"`
	LastEventID            string          `json:"last_event_id"`
	NaNInfSampleCount      uint64          `json:"nan_inf_sample_count,omitempty"`
	OutOfOrderSampleCount  uint64          `json:"out_of_order_sample_count,omitempty"`
	ComponentFaultCount    uint64          `json:"component_fault_count,omitempty"`
	Sequence               uint64          `json:"sequence,omitempty"`
	EMAValue               float64         `json:"ema_value"`
	State                  State           `json:"state"`
	GoneSent               bool            `json:"gone_sent,omitempty"`
	PreRollCount           int             `json:"pre_roll_count,omitempty"`
	Version                int             `json:"version,omitempty"`
	EvidenceAt             string          `json:"evidence_at,omitempty"`
	LastKnownEvidenceAt    string          `json:"last_known_evidence_at,omitempty"`
	UnknownSince           string          `json:"unknown_since,omitempty"`
	UnknownCount           uint64          `json:"unknown_count,omitempty"`
	KnownRecoveryCount     uint64          `json:"known_recovery_count,omitempty"`
	InvalidValidityCount   uint64          `json:"invalid_validity_count,omitempty"`
	OutOfOrderUnknownCount uint64          `json:"out_of_order_unknown_count,omitempty"`
	Evidence               EvidenceStatus  `json:"evidence,omitempty"`
	HasKnownEvidence       bool            `json:"has_known_evidence,omitempty"`
}

// validateJSONStreamID rejects the one StreamID shape that JSON cannot encode
// losslessly. In-memory StreamID values deliberately remain arbitrary-byte Go
// strings; this is a JSON persistence boundary, not an identity validation
// rule. Without this guard encoding/json replaces each malformed byte sequence
// with U+FFFD, so distinct streams can collapse to one persisted identity.
func validateJSONStreamID(id StreamID) error {
	fields := [...]struct {
		name  string
		value string
	}{
		{"OrgID", id.OrgID},
		{"AssetID", id.AssetID},
		{"CameraID", id.CameraID},
		{"ZoneID", id.ZoneID},
		{"ObjectClass", id.ObjectClass},
		{"TrackID", id.TrackID},
	}
	for i := range fields {
		field := fields[i]
		if !utf8.ValidString(field.value) {
			return fmt.Errorf("dwellfsm: StreamID.%s is not valid UTF-8 for JSON persistence", field.name)
		}
	}
	return nil
}

func validateSnapshotJSONStrings(s StreamSnapshot) error {
	if err := validateJSONStreamID(s.StreamID); err != nil {
		return err
	}
	if !utf8.ValidString(s.LastEventID) {
		return errors.New("dwellfsm: StreamSnapshot.LastEventID is not valid UTF-8 for JSON persistence")
	}
	return nil
}

// validSnapshotJSONUnicodeEscapes reports whether every UTF-16 surrogate
// escape inside a JSON string is paired. encoding/json replaces unpaired
// surrogates with U+FFFD rather than reporting an error. JSON syntax beyond
// this losslessness check remains the responsibility of json.Unmarshal.
func validSnapshotJSONUnicodeEscapes(data []byte) bool {
	inString := false
	for i := 0; i < len(data); i++ {
		switch data[i] {
		case '"':
			inString = !inString
		case '\\':
			if !inString {
				continue
			}
			if i+1 >= len(data) {
				return false
			}
			i++
			if data[i] != 'u' {
				continue
			}
			if i+4 >= len(data) {
				return false
			}
			unit, ok := snapshotJSONHex4(data[i+1 : i+5])
			if !ok {
				return false
			}
			i += 4

			switch {
			case unit >= 0xd800 && unit <= 0xdbff:
				if i+6 >= len(data) || data[i+1] != '\\' || data[i+2] != 'u' {
					return false
				}
				low, valid := snapshotJSONHex4(data[i+3 : i+7])
				if !valid || low < 0xdc00 || low > 0xdfff {
					return false
				}
				i += 6
			case unit >= 0xdc00 && unit <= 0xdfff:
				return false
			}
		}
	}
	return !inString
}

func snapshotJSONHex4(data []byte) (uint16, bool) {
	if len(data) != 4 {
		return 0, false
	}
	var value uint16
	for _, c := range data {
		value <<= 4
		switch {
		case c >= '0' && c <= '9':
			value |= uint16(c - '0')
		case c >= 'a' && c <= 'f':
			value |= uint16(c-'a') + 10
		case c >= 'A' && c <= 'F':
			value |= uint16(c-'A') + 10
		default:
			return 0, false
		}
	}
	return value, true
}

// MarshalJSON renders a StreamSnapshot using the legacy wire format: the
// LastFiredAt field is a JSON object keyed by EventKind's integer-string
// ("0"/"1"/"2") with only non-zero times emitted. This matches byte-for-byte
// what the previous map[EventKind]time.Time field produced, so existing
// JSONL files on disk remain readable and old readers continue to parse
// files written by new code.
//
// The last_fired_at fragment is hand-built into a fixed-capacity []byte to
// avoid allocating a temporary map[string]time.Time on every save — which
// would defeat PA-3's allocation kill in buildSnapshot.
//
// HTML escaping is disabled to match the pre-PA-3 JSONLStore.Save path,
// which used json.Encoder.SetEscapeHTML(false). Without this, a '<', '>',
// or '&' in any user-controlled string field (StreamID, LastEventID) would
// silently re-render as \uNNNN — a real wire-format drift that
// SetEscapeHTML on the outer encoder cannot undo (Marshaler results are
// written verbatim).
//
// StreamID and LastEventID remain arbitrary-byte strings in memory, but JSON
// cannot preserve malformed UTF-8. MarshalJSON returns an error before
// producing output when any of those seven strings is not valid UTF-8. A
// genuine U+FFFD is valid and is encoded normally.
func (s StreamSnapshot) MarshalJSON() ([]byte, error) {
	if err := validateSnapshotJSONStrings(s); err != nil {
		return nil, err
	}

	// 3 entries × ~40 bytes each + delimiters fits comfortably in 128 bytes.
	// The exact upper bound is `{"0":"...","1":"...","2":"..."}` with
	// RFC3339Nano timestamps (≤30 bytes each) → < 128 bytes.
	lfa := make([]byte, 0, 128)
	lfa = append(lfa, '{')
	first := true
	for i, t := range s.LastFiredAt {
		if t.IsZero() {
			continue
		}
		// Match time.Time.MarshalJSON's strict RFC3339 validation:
		//   1) Year must lie in [0, 9999] — RFC3339 has no representation
		//      for years outside that range.
		//   2) Timezone offset hour must lie in [-23, 23] (i.e. |offset|
		//      < 24h) — RFC3339 cannot serialize a wider offset.
		// Pre-PA-3 the encoder reached both checks via reflection-driven
		// map encoding through time.Time.MarshalJSON; we replicate them
		// here so the wire contract — including error semantics — is
		// preserved exactly. See Go's appendStrictRFC3339.
		if y := t.Year(); y < 0 || y > 9999 {
			return nil, fmt.Errorf("StreamSnapshot.MarshalJSON: LastFiredAt[%d] year %d outside RFC3339 range", i, y)
		}
		if _, offsec := t.Zone(); offsec <= -86400 || offsec >= 86400 {
			return nil, fmt.Errorf("StreamSnapshot.MarshalJSON: LastFiredAt[%d] timezone hour outside of range [0,23]", i)
		}
		if !first {
			lfa = append(lfa, ',')
		}
		first = false
		lfa = append(lfa, '"')
		lfa = append(lfa, eventKindWireKey(EventKind(i))...)
		lfa = append(lfa, '"', ':', '"')
		lfa = t.AppendFormat(lfa, time.RFC3339Nano)
		lfa = append(lfa, '"')
	}
	lfa = append(lfa, '}')

	w := streamSnapshotWire{
		SavedAt:                s.SavedAt,
		LastFiredAt:            lfa,
		AbsentSince:            s.AbsentSince,
		PresentSince:           s.PresentSince,
		LastSampleAt:           s.LastSampleAt,
		AdapterState:           s.AdapterState,
		SmootherState:          s.SmootherState,
		EstimatorState:         s.EstimatorState,
		StreamID:               s.StreamID,
		LastEventID:            s.LastEventID,
		NaNInfSampleCount:      s.NaNInfSampleCount,
		OutOfOrderSampleCount:  s.OutOfOrderSampleCount,
		ComponentFaultCount:    s.ComponentFaultCount,
		Sequence:               s.Sequence,
		EMAValue:               s.EMAValue,
		State:                  s.State,
		GoneSent:               s.GoneSent,
		PreRollCount:           s.PreRollCount,
		Version:                s.Version,
		UnknownCount:           s.UnknownCount,
		KnownRecoveryCount:     s.KnownRecoveryCount,
		InvalidValidityCount:   s.InvalidValidityCount,
		OutOfOrderUnknownCount: s.OutOfOrderUnknownCount,
		Evidence:               s.Evidence,
		HasKnownEvidence:       s.HasKnownEvidence,
	}
	if s.Version >= 2 {
		var err error
		if w.EvidenceAt, err = snapshotV2TimeString("EvidenceAt", s.EvidenceAt); err != nil {
			return nil, err
		}
		if w.LastKnownEvidenceAt, err = snapshotV2TimeString("LastKnownEvidenceAt", s.LastKnownEvidenceAt); err != nil {
			return nil, err
		}
		if w.UnknownSince, err = snapshotV2TimeString("UnknownSince", s.UnknownSince); err != nil {
			return nil, err
		}
	}
	// json.Encoder is the only stdlib path that exposes SetEscapeHTML;
	// json.Marshal cannot be configured and would re-escape '<', '>', '&'
	// inside string fields. Encoder.Encode appends a trailing newline; the
	// MarshalJSON contract returns a single JSON value with no trailing
	// whitespace, so we trim it.
	var buf bytes.Buffer
	enc := json.NewEncoder(&buf)
	enc.SetEscapeHTML(false)
	if err := enc.Encode(w); err != nil {
		return nil, err
	}
	out := buf.Bytes()
	if n := len(out); n > 0 && out[n-1] == '\n' {
		out = out[:n-1]
	}
	return out, nil
}

func snapshotV2TimeString(name string, at time.Time) (string, error) {
	if at.IsZero() {
		return "", nil
	}
	if year := at.Year(); year < 0 || year > 9999 {
		return "", fmt.Errorf("StreamSnapshot.MarshalJSON: %s year %d outside RFC3339 range", name, year)
	}
	if _, offset := at.Zone(); offset <= -86400 || offset >= 86400 {
		return "", fmt.Errorf("StreamSnapshot.MarshalJSON: %s timezone hour outside of range [0,23]", name)
	}
	return at.Format(time.RFC3339Nano), nil
}

// UnmarshalJSON parses the legacy integer-string-keyed wire format. It rejects
// malformed raw UTF-8 and unpaired UTF-16 surrogate escapes before
// encoding/json can normalize them to U+FFFD; valid surrogate pairs, genuine
// U+FFFD, and double-escaped literal text remain valid. The last_fired_at field
// is decoded through a small inline map (parsed from json.RawMessage) so callers
// do not pay the cost when the field is absent. Keys outside [0,2] (the
// EventKind range) are silently ignored — same tolerance as the prior
// restoreMachineState loop in runtime.go.
func (s *StreamSnapshot) UnmarshalJSON(data []byte) error {
	if !utf8.Valid(data) {
		return errors.New("dwellfsm: StreamSnapshot JSON is not valid UTF-8")
	}
	if !validSnapshotJSONUnicodeEscapes(data) {
		return errors.New("dwellfsm: StreamSnapshot JSON contains an unpaired UTF-16 surrogate escape")
	}

	var w streamSnapshotWire
	if err := json.Unmarshal(data, &w); err != nil {
		return err
	}
	*s = StreamSnapshot{
		SavedAt:                w.SavedAt,
		AbsentSince:            w.AbsentSince,
		PresentSince:           w.PresentSince,
		LastSampleAt:           w.LastSampleAt,
		AdapterState:           w.AdapterState,
		SmootherState:          w.SmootherState,
		EstimatorState:         w.EstimatorState,
		StreamID:               w.StreamID,
		LastEventID:            w.LastEventID,
		NaNInfSampleCount:      w.NaNInfSampleCount,
		OutOfOrderSampleCount:  w.OutOfOrderSampleCount,
		ComponentFaultCount:    w.ComponentFaultCount,
		Sequence:               w.Sequence,
		EMAValue:               w.EMAValue,
		State:                  w.State,
		GoneSent:               w.GoneSent,
		PreRollCount:           w.PreRollCount,
		Version:                w.Version,
		UnknownCount:           w.UnknownCount,
		KnownRecoveryCount:     w.KnownRecoveryCount,
		InvalidValidityCount:   w.InvalidValidityCount,
		OutOfOrderUnknownCount: w.OutOfOrderUnknownCount,
		Evidence:               w.Evidence,
		HasKnownEvidence:       w.HasKnownEvidence,
	}
	if w.EvidenceAt != "" {
		at, err := time.Parse(time.RFC3339Nano, w.EvidenceAt)
		if err != nil {
			return fmt.Errorf("evidence_at: %w", err)
		}
		s.EvidenceAt = at
	}
	if w.LastKnownEvidenceAt != "" {
		at, err := time.Parse(time.RFC3339Nano, w.LastKnownEvidenceAt)
		if err != nil {
			return fmt.Errorf("last_known_evidence_at: %w", err)
		}
		s.LastKnownEvidenceAt = at
	}
	if w.UnknownSince != "" {
		at, err := time.Parse(time.RFC3339Nano, w.UnknownSince)
		if err != nil {
			return fmt.Errorf("unknown_since: %w", err)
		}
		s.UnknownSince = at
	}
	// Empty / missing last_fired_at: array stays zero-valued. Saves a map
	// allocation when restoring Version-0 snapshots that lack the field.
	if len(w.LastFiredAt) == 0 || bytes.Equal(w.LastFiredAt, []byte("null")) {
		return nil
	}
	// Pre-sized for the maximum 3 entries; this rarely escapes the stack
	// because the keys are short and Go's escape analysis can stack-allocate
	// when the consumer is local. Even when it does escape, it's bounded.
	var lfa map[string]time.Time
	if err := json.Unmarshal(w.LastFiredAt, &lfa); err != nil {
		return fmt.Errorf("last_fired_at: %w", err)
	}
	for k, t := range lfa {
		kind, ok := parseEventKindWireKey(k)
		if !ok {
			continue
		}
		s.LastFiredAt[kind] = t
	}
	return nil
}

// eventKindWireKey returns the legacy JSON map key for an EventKind. Go's
// encoding/json renders integer map keys as their decimal string form, and
// the previous map[EventKind]time.Time field relied on that — so we mirror
// it here.
func eventKindWireKey(k EventKind) string {
	switch k {
	case EventPresent:
		return "0"
	case EventAbsent:
		return "1"
	case EventGone:
		return "2"
	default:
		// Out-of-range kinds never reach MarshalJSON (the array has exactly
		// 3 slots), but be defensive.
		return ""
	}
}

// parseEventKindWireKey is the inverse of eventKindWireKey. Returns false
// for any key outside the EventKind range so the unmarshal loop can skip
// unknown entries without erroring out the entire snapshot.
func parseEventKindWireKey(s string) (EventKind, bool) {
	switch s {
	case "0":
		return EventPresent, true
	case "1":
		return EventAbsent, true
	case "2":
		return EventGone, true
	default:
		return 0, false
	}
}

// StateStore is the persistence interface. Implementations must be safe for
// concurrent use from multiple goroutines.
type StateStore interface {
	// Save persists the snapshot for the given stream. The snapshot replaces
	// any previously saved state for the same StreamID.
	Save(ctx context.Context, snap StreamSnapshot) error
	// Load returns the most recently saved snapshot for the given StreamID.
	// Returns (nil, nil) when no snapshot exists — absence is not an error.
	// If Load returns a non-nil error, Runtime ignores any accompanying snapshot
	// and starts the stream fresh.
	Load(ctx context.Context, id StreamID) (*StreamSnapshot, error)
	// Close releases any resources held by the store.
	Close() error
}

// -----------------------------------------------------------------------------
// NoopStore
// -----------------------------------------------------------------------------

// NoopStore satisfies StateStore for callers that do not want persistence.
// Save is a no-op, Load always returns (nil, nil).
type NoopStore struct{}

// Save discards the snapshot.
func (NoopStore) Save(_ context.Context, _ StreamSnapshot) error { return nil }

// Load always returns (nil, nil).
func (NoopStore) Load(_ context.Context, _ StreamID) (*StreamSnapshot, error) { return nil, nil }

// Close is a no-op.
func (NoopStore) Close() error { return nil }

// Compile-time interface satisfaction.
var _ StateStore = NoopStore{}

// -----------------------------------------------------------------------------
// JSONLStore
// -----------------------------------------------------------------------------

// JSONLStore is an append-only JSONL-backed StateStore. Each Save appends one
// JSON line to the file. Load scans from the end of the file backwards to find
// the most recent record for the requested StreamID. When the file exceeds
// compactionThreshold (10 MB), Save atomically rewrites it with only the
// latest snapshot per StreamID.
//
// Concurrent Saves are serialized by an internal mutex; performance is
// acceptable because saves happen only on state-transition events, not on
// every sample. JSONLStore is narrower than the in-memory identity contract:
// Save rejects malformed UTF-8 in StreamID or LastEventID before appending,
// and Load rejects a malformed-UTF-8 lookup identity rather than reporting a
// misleading miss. Genuine U+FFFD remains valid.
type JSONLStore struct {
	log *slog.Logger
	// bufPool reuses bytes.Buffer allocations across Save calls to reduce
	// GC pressure on the json.Marshal hot path.
	bufPool    sync.Pool
	path       string
	syncPolicy JSONLSyncPolicy
	mu         sync.Mutex
}

// JSONLSyncPolicy controls when JSONLStore asks the operating system to flush
// appended snapshots to stable storage.
type JSONLSyncPolicy uint8

const (
	// JSONLSyncNever relies on the kernel page cache. It is process-crash safe
	// after Write returns, but a machine power loss can lose recent records.
	// This is the NewJSONLStore default for backward-compatible throughput.
	JSONLSyncNever JSONLSyncPolicy = iota
	// JSONLSyncAlways calls fsync after every appended snapshot. It gives the
	// strongest power-loss durability at the cost of storage latency.
	JSONLSyncAlways
)

// NewJSONLStore opens (or creates) the JSONL file at path and returns a ready
// JSONLStore. The file is not read or validated on construction; errors surface
// on first Load.
func NewJSONLStore(path string) (*JSONLStore, error) {
	return NewJSONLStoreWithSync(path, JSONLSyncNever)
}

// NewJSONLStoreWithSync constructs a JSONLStore with an explicit power-loss
// durability policy.
func NewJSONLStoreWithSync(path string, policy JSONLSyncPolicy) (*JSONLStore, error) {
	if policy != JSONLSyncNever && policy != JSONLSyncAlways {
		return nil, fmt.Errorf("jsonlstore: invalid sync policy %d", policy)
	}
	// Ensure the file is openable/creatable now so callers get an early error.
	f, err := os.OpenFile(path, os.O_CREATE|os.O_APPEND|os.O_WRONLY, 0o644)
	if err != nil {
		return nil, fmt.Errorf("jsonlstore: open %q: %w", path, err)
	}
	if err := f.Close(); err != nil {
		return nil, fmt.Errorf("jsonlstore: close %q after create: %w", path, err)
	}
	return &JSONLStore{
		path:       path,
		syncPolicy: policy,
		log:        slog.Default().With("component", "jsonlstore"),
		bufPool: sync.Pool{
			New: func() any { return new(bytes.Buffer) },
		},
	}, nil
}

// Save appends one JSON line to the JSONL file and triggers compaction when
// the file exceeds compactionThreshold. It fails before opening the append
// path if StreamID or LastEventID cannot be represented losslessly as JSON.
func (s *JSONLStore) Save(ctx context.Context, snap StreamSnapshot) error {
	if err := ctx.Err(); err != nil {
		return err
	}
	s.mu.Lock()
	defer s.mu.Unlock()
	if err := ctx.Err(); err != nil {
		return err
	}

	if snap.SavedAt.IsZero() {
		snap.SavedAt = time.Now().UTC()
	}

	buf := s.bufPool.Get().(*bytes.Buffer)
	buf.Reset()
	enc := json.NewEncoder(buf)
	enc.SetEscapeHTML(false)
	if err := enc.Encode(snap); err != nil { // Encode appends '\n' automatically
		s.bufPool.Put(buf)
		return fmt.Errorf("jsonlstore: marshal: %w", err)
	}

	f, err := os.OpenFile(s.path, os.O_APPEND|os.O_WRONLY|os.O_CREATE, 0o644)
	if err != nil {
		s.bufPool.Put(buf)
		return fmt.Errorf("jsonlstore: open for append: %w", err)
	}
	_, werr := f.Write(buf.Bytes())
	var syncErr error
	if werr == nil && s.syncPolicy == JSONLSyncAlways {
		syncErr = f.Sync()
	}
	cerr := f.Close()
	s.bufPool.Put(buf)
	if werr != nil {
		return fmt.Errorf("jsonlstore: write: %w", werr)
	}
	if syncErr != nil {
		return fmt.Errorf("jsonlstore: sync after write: %w", syncErr)
	}
	if cerr != nil {
		return fmt.Errorf("jsonlstore: close after write: %w", cerr)
	}

	if err := s.maybeCompact(); err != nil {
		// Compaction failure is non-fatal: data is still readable, just the
		// file is larger than ideal.
		s.log.Warn("compaction failed", "err", err)
	}
	return nil
}

// Load scans the JSONL file from the end backwards and returns the most recent
// snapshot whose StreamID matches id. Returns (nil, nil) if no such record
// exists. A truncated final line is silently skipped; the second-to-last
// complete record is returned instead. An id containing malformed UTF-8 is an
// error because JSONL cannot contain that identity losslessly.
func (s *JSONLStore) Load(ctx context.Context, id StreamID) (*StreamSnapshot, error) {
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	if err := validateJSONStreamID(id); err != nil {
		return nil, fmt.Errorf("jsonlstore: load: %w", err)
	}
	s.mu.Lock()
	defer s.mu.Unlock()
	if err := ctx.Err(); err != nil {
		return nil, err
	}

	f, err := os.Open(s.path)
	if err != nil {
		if errors.Is(err, os.ErrNotExist) {
			return nil, nil
		}
		return nil, fmt.Errorf("jsonlstore: open for read: %w", err)
	}
	defer f.Close() //nolint:errcheck

	snap, err := s.loadLatestReverse(ctx, f, id)
	if err != nil {
		return nil, fmt.Errorf("jsonlstore: reverse scan: %w", err)
	}
	return snap, nil
}

// Close is a no-op for JSONLStore (the file handle is opened/closed per
// operation to keep concurrent usage straightforward).
func (s *JSONLStore) Close() error { return nil }

// Compile-time interface satisfaction.
var _ StateStore = (*JSONLStore)(nil)

// -----------------------------------------------------------------------------
// Internal helpers
// -----------------------------------------------------------------------------

// maybeCompact compacts the file if its size exceeds compactionThreshold.
// Must be called with s.mu held.
func (s *JSONLStore) maybeCompact() error {
	fi, err := os.Stat(s.path)
	if err != nil {
		return fmt.Errorf("stat: %w", err)
	}
	if fi.Size() < compactionThreshold {
		return nil
	}
	s.log.Info("compacting jsonl store", "path", s.path, "size", fi.Size())
	return s.compact()
}

// compact rewrites the JSONL file keeping only the latest snapshot per
// StreamID. It uses os.CreateTemp + os.Rename for an atomic swap so a crash
// mid-compact leaves the original file intact.
// Must be called with s.mu held.
func (s *JSONLStore) compact() error {
	f, err := os.Open(s.path)
	if err != nil {
		return fmt.Errorf("open for compact: %w", err)
	}

	// latest maps StreamID.Key() → most-recent snapshot (in file order).
	latest := make(map[string]StreamSnapshot)
	// order preserves insertion order so the output file is deterministic.
	var order []string

	scanner := bufio.NewScanner(f)
	// 4 MB per-line buffer — large snapshots with many EventKind entries.
	buf := make([]byte, 4*1024*1024)
	scanner.Buffer(buf, cap(buf))
	for scanner.Scan() {
		raw := scanner.Bytes()
		if len(bytes.TrimSpace(raw)) == 0 {
			continue
		}
		var snap StreamSnapshot
		if err := json.Unmarshal(raw, &snap); err != nil {
			continue // skip corrupt lines during compaction
		}
		key := snap.StreamID.Key()
		if _, seen := latest[key]; !seen {
			order = append(order, key)
		}
		latest[key] = snap
	}
	scanErr := scanner.Err()
	closeErr := f.Close()
	if scanErr != nil {
		return fmt.Errorf("scan during compact: %w", scanErr)
	}
	if closeErr != nil {
		return fmt.Errorf("close compact source: %w", closeErr)
	}

	// Write compacted output to a temp file in the same directory (ensures
	// same filesystem for os.Rename).
	dir := dirOf(s.path)
	tmp, err := os.CreateTemp(dir, ".dwellfsm-compact-*")
	if err != nil {
		return fmt.Errorf("create temp: %w", err)
	}
	tmpPath := tmp.Name()

	w := bufio.NewWriter(tmp)
	encErr := func() error {
		for _, key := range order {
			snap := latest[key]
			line, err := json.Marshal(snap)
			if err != nil {
				return err
			}
			if _, err := w.Write(append(line, '\n')); err != nil {
				return err
			}
		}
		return w.Flush()
	}()
	if encErr == nil {
		encErr = tmp.Sync()
	}
	closeErr = tmp.Close()
	if encErr == nil {
		encErr = closeErr
	}
	if encErr != nil {
		_ = os.Remove(tmpPath)
		return fmt.Errorf("write compact: %w", encErr)
	}

	if err := os.Rename(tmpPath, s.path); err != nil {
		_ = os.Remove(tmpPath)
		return fmt.Errorf("rename compact: %w", err)
	}
	// Persist the directory entry as well as the temp file contents. Without a
	// parent-directory sync, a power loss after Rename can still resurrect the
	// old name or lose the new one on common Unix filesystems.
	dirFile, err := os.Open(dir)
	if err != nil {
		return fmt.Errorf("open compact parent for sync: %w", err)
	}
	syncErr := dirFile.Sync()
	closeErr = dirFile.Close()
	if syncErr != nil {
		return fmt.Errorf("sync compact parent: %w", syncErr)
	}
	if closeErr != nil {
		return fmt.Errorf("close compact parent: %w", closeErr)
	}
	s.log.Info("compaction done", "path", s.path, "streams", len(latest))
	return nil
}

const reverseScanBlockSize = 64 * 1024

// loadLatestReverse scans f from its end in fixed-size blocks and stops as soon
// as it decodes the latest snapshot for id. Memory is O(block size + one JSONL
// record), independent of store size. Lines spanning block boundaries are
// assembled in tail; ordinary short lines are decoded directly from block.
//
// The caller must hold s.mu. A corrupt or crash-truncated line is skipped,
// preserving the store's existing recovery semantics.
func (s *JSONLStore) loadLatestReverse(ctx context.Context, f *os.File, id StreamID) (*StreamSnapshot, error) {
	fi, err := f.Stat()
	if err != nil {
		return nil, err
	}
	size := fi.Size()
	if size == 0 {
		return nil, nil
	}

	blockLen := reverseScanBlockSize
	if size < int64(blockLen) {
		blockLen = int(size)
	}
	block := make([]byte, blockLen)
	var tail, joined []byte

	decode := func(line []byte) (*StreamSnapshot, bool) {
		line = bytes.TrimSpace(line)
		if len(line) == 0 {
			return nil, false
		}
		var snap StreamSnapshot
		if err := json.Unmarshal(line, &snap); err != nil {
			s.log.Debug("skipping unparseable line", "err", err)
			return nil, false
		}
		if snap.StreamID == id {
			return &snap, true
		}
		return nil, false
	}

	for endOffset := size; endOffset > 0; {
		if err := ctx.Err(); err != nil {
			return nil, err
		}
		startOffset := endOffset - int64(len(block))
		if startOffset < 0 {
			startOffset = 0
		}
		n := int(endOffset - startOffset)
		read, readErr := f.ReadAt(block[:n], startOffset)
		if readErr != nil && !errors.Is(readErr, io.EOF) {
			return nil, readErr
		}
		if read != n {
			return nil, io.ErrUnexpectedEOF
		}

		lineEnd := n
		for i := n - 1; i >= 0; i-- {
			if block[i] != '\n' {
				continue
			}
			segment := block[i+1 : lineEnd]
			line := segment
			if len(tail) > 0 {
				joined = append(joined[:0], segment...)
				joined = append(joined, tail...)
				line = joined
			}
			if snap, ok := decode(line); ok {
				return snap, nil
			}
			tail = tail[:0]
			lineEnd = i
			if err := ctx.Err(); err != nil {
				return nil, err
			}
		}

		// block[:lineEnd] is the prefix of a record whose suffix is in tail.
		// Prepend it in-place where capacity permits; copy handles overlap.
		oldTailLen := len(tail)
		tail = append(tail, block[:lineEnd]...)
		copy(tail[lineEnd:], tail[:oldTailLen])
		copy(tail[:lineEnd], block[:lineEnd])
		endOffset = startOffset
	}

	if snap, ok := decode(tail); ok {
		return snap, nil
	}
	return nil, nil
}

// dirOf returns the directory component of path, or "." for a bare filename.
func dirOf(path string) string {
	for i := len(path) - 1; i >= 0; i-- {
		if path[i] == '/' || path[i] == '\\' {
			return path[:i]
		}
	}
	return "."
}
