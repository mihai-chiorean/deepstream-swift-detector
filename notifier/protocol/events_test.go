package protocol

import (
	"encoding/json"
	"testing"
	"time"

	"github.com/mihai-chiorean/dwellfsm"
)

func TestKindString(t *testing.T) {
	cases := []struct {
		kind dwellfsm.EventKind
		want string
	}{
		{dwellfsm.EventPresent, "present"},
		{dwellfsm.EventAbsent, "absent"},
		{dwellfsm.EventGone, "gone"},
		{dwellfsm.EventKind(99), "unknown"},
	}
	for _, c := range cases {
		if got := KindString(c.kind); got != c.want {
			t.Errorf("KindString(%v) = %q, want %q", c.kind, got, c.want)
		}
	}
}

// TestToEventJSON_NilMetadataRendersEmptyObject pins the stable wire shape: nil
// metadata becomes {} (never null), and the timestamp/kind tokens are fixed.
func TestToEventJSON_NilMetadataRendersEmptyObject(t *testing.T) {
	e := dwellfsm.Event{
		At:       time.Date(2026, 6, 11, 8, 30, 0, 0, time.UTC),
		Kind:     dwellfsm.EventAbsent,
		Sequence: 3,
	}
	out := ToEventJSON(e)
	if out.Metadata == nil {
		t.Fatal("Metadata is nil, want empty map")
	}
	b, err := json.Marshal(out)
	if err != nil {
		t.Fatal(err)
	}
	var raw map[string]json.RawMessage
	if err := json.Unmarshal(b, &raw); err != nil {
		t.Fatal(err)
	}
	if string(raw["metadata"]) != "{}" {
		t.Errorf("metadata JSON = %s, want {}", raw["metadata"])
	}
	if string(raw["at"]) != `"2026-06-11T08:30:00Z"` {
		t.Errorf("at JSON = %s", raw["at"])
	}
	if string(raw["kind"]) != `"absent"` {
		t.Errorf("kind JSON = %s, want \"absent\"", raw["kind"])
	}
}

// TestToEventJSON_CopiesMetadata proves the defensive copy: mutating the source
// map after conversion must not change the produced wire struct.
func TestToEventJSON_CopiesMetadata(t *testing.T) {
	src := map[string]string{"k": "v"}
	e := dwellfsm.Event{At: time.Now(), Kind: dwellfsm.EventPresent, Metadata: src}
	out := ToEventJSON(e)
	src["k"] = "mutated"
	if out.Metadata["k"] != "v" {
		t.Fatalf("metadata not copied: got %q, want v", out.Metadata["k"])
	}
}

// TestDetectionFrame_WireShape pins the camelCase tags that MUST match the Swift
// emitter (DetectionBroadcaster.swift). If this golden string changes, the wire
// contract with the detector changed — see the drift-risk note in detections.go.
