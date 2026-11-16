// events.go — the dwellfsm-Event SSE wire shape.
//
// EventJSON is the stable, product-agnostic JSON shape emitted on
// GET /api/events/stream (served by package eventfeed). It carries no
// bike/person/fridge semantics — kind/stream_id/metadata are pure transport —
// which is exactly why the feed is reusable across detectors and scene configs.

package protocol

import (
	"time"

	"github.com/mihai-chiorean/dwellfsm"
)

// EventJSON is the wire shape of one dwellfsm transition on the event feed.
//
// Field mapping from dwellfsm.Event:
//
//	event_id   <- EventID         (empty in single-machine mode; included as "")
//	kind       <- Kind            (lowercased: "present"|"absent"|"gone")
//	stream_id  <- StreamID.String() ("///" canonical key in single-machine mode)
//	metadata   <- Metadata        (nil rendered as {} for a stable shape)
//	at         <- At              (RFC3339, nanosecond precision)
//	ema        <- EMAValue
//	raw        <- RawValue
//	sequence   <- Sequence
//	config_rev <- ConfigRev
type EventJSON struct {
	EventID   string            `json:"event_id"`
	Kind      string            `json:"kind"`
	StreamID  string            `json:"stream_id"`
	Metadata  map[string]string `json:"metadata"`
	At        string            `json:"at"`
	EMA       float64           `json:"ema"`
	Raw       float64           `json:"raw"`
	Sequence  uint64            `json:"sequence"`
	ConfigRev string            `json:"config_rev"`
}

// Event kind wire tokens.
const (
	KindPresent = "present"
	KindAbsent  = "absent"
	KindGone    = "gone"
	KindUnknown = "unknown"
)

// KindString maps a dwellfsm.EventKind to the stable lowercase wire token.
// Unknown kinds fall through to "unknown".
func KindString(k dwellfsm.EventKind) string {
	switch k {
	case dwellfsm.EventPresent:
		return KindPresent
	case dwellfsm.EventAbsent:
		return KindAbsent
	case dwellfsm.EventGone:
		return KindGone
	default:
		return KindUnknown
	}
}

// ToEventJSON converts a dwellfsm.Event into the wire shape. Metadata is copied
// defensively: dwellfsm documents that EventID is a reused view and Metadata
// may be sink-owned, and our copy may outlive the synchronous Emit call once it
// is buffered in a fan-out Hub. A nil Metadata becomes an empty (non-nil) map so
// the JSON always renders "metadata":{} rather than null.
func ToEventJSON(e dwellfsm.Event) EventJSON {
	md := make(map[string]string, len(e.Metadata))
	for k, v := range e.Metadata {
		md[k] = v
	}
	return EventJSON{
		EventID:   e.EventID,
		Kind:      KindString(e.Kind),
		StreamID:  e.StreamID.String(),
		Metadata:  md,
		At:        e.At.Format(time.RFC3339Nano),
		EMA:       e.EMAValue,
		Raw:       e.RawValue,
		Sequence:  e.Sequence,
		ConfigRev: e.ConfigRev,
	}
}
