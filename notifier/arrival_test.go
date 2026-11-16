package main

import (
	"testing"
	"time"
)

func TestAnchorArrivalClassifierWithAnchorAfterStableAbsence(t *testing.T) {
	base := time.Date(2026, 8, 5, 16, 0, 0, 0, time.UTC)
	c := newAnchorArrivalClassifier(time.Minute, 30*time.Second)
	c.Observe(false, base)
	c.Observe(false, base.Add(time.Minute))
	c.Observe(true, base.Add(61*time.Second))

	got := c.Metadata(base.Add(76 * time.Second))
	if got[arrivalMetadataKey] != arrivalWithAnchor {
		t.Fatalf("arrival=%q, want %q; metadata=%v", got[arrivalMetadataKey], arrivalWithAnchor, got)
	}
	if got[arrivalDeltaSecondsKey] != "15.000" {
		t.Fatalf("arrival_delta_s=%q, want 15.000", got[arrivalDeltaSecondsKey])
	}
}

func TestAnchorArrivalClassifierStartupPresentIsExisting(t *testing.T) {
	base := time.Date(2026, 8, 5, 16, 0, 0, 0, time.UTC)
	c := newAnchorArrivalClassifier(time.Minute, 30*time.Second)
	c.Observe(true, base)

	got := c.Metadata(base.Add(15 * time.Second))
	if got[arrivalMetadataKey] != arrivalApproachExisting {
		t.Fatalf("arrival=%q, want %q; metadata=%v", got[arrivalMetadataKey], arrivalApproachExisting, got)
	}
}

func TestAnchorArrivalClassifierOcclusionDoesNotBecomeFreshArrival(t *testing.T) {
	base := time.Date(2026, 8, 5, 16, 0, 0, 0, time.UTC)
	c := newAnchorArrivalClassifier(time.Minute, 30*time.Second)
	c.Observe(false, base)
	c.Observe(false, base.Add(time.Minute))
	c.Observe(true, base.Add(61*time.Second))

	// Five seconds of authoritative ABSENT is an occlusion, not a completed
	// departure episode. Reacquisition must retain the original arrival time.
	c.Observe(false, base.Add(10*time.Minute))
	c.Observe(true, base.Add(10*time.Minute+5*time.Second))

	got := c.Metadata(base.Add(10*time.Minute + 20*time.Second))
	if got[arrivalMetadataKey] != arrivalApproachExisting {
		t.Fatalf("arrival=%q, want %q after occlusion; metadata=%v", got[arrivalMetadataKey], arrivalApproachExisting, got)
	}
}

func TestAnchorArrivalClassifierRearmsAfterGoneWindow(t *testing.T) {
	base := time.Date(2026, 8, 5, 16, 0, 0, 0, time.UTC)
	c := newAnchorArrivalClassifier(time.Minute, 30*time.Second)
	c.Observe(true, base)
	c.Observe(false, base.Add(time.Minute))
	c.Observe(false, base.Add(2*time.Minute))
	c.Observe(true, base.Add(2*time.Minute+time.Second))

	got := c.Metadata(base.Add(2*time.Minute + 16*time.Second))
	if got[arrivalMetadataKey] != arrivalWithAnchor {
		t.Fatalf("arrival=%q, want %q; metadata=%v", got[arrivalMetadataKey], arrivalWithAnchor, got)
	}
}

func TestAnchorArrivalClassifierResetRequiresFreshContinuousAbsence(t *testing.T) {
	base := time.Date(2026, 8, 5, 16, 0, 0, 0, time.UTC)
	c := newAnchorArrivalClassifier(time.Minute, 30*time.Second)
	c.Observe(false, base)
	c.Reset() // feed/scene continuity gap
	c.Observe(false, base.Add(2*time.Minute))
	c.Observe(true, base.Add(2*time.Minute+30*time.Second))

	got := c.Metadata(base.Add(2*time.Minute + 45*time.Second))
	if got[arrivalMetadataKey] != arrivalApproachExisting {
		t.Fatalf("arrival=%q, want %q after reset without fresh absence window; metadata=%v", got[arrivalMetadataKey], arrivalApproachExisting, got)
	}
}

func TestPersonAtBikeEventCarriesAnchoredArrivalMetadata(t *testing.T) {
	base := time.Date(2026, 8, 5, 16, 0, 0, 0, time.UTC)
	c := newAnchorArrivalClassifier(time.Minute, 30*time.Second)
	c.Observe(false, base)
	c.Observe(false, base.Add(time.Minute))
	c.Observe(true, base.Add(61*time.Second))
	a := &personAtBikeAlerter{arrival: c}

	ev := a.alertEvent(base.Add(76*time.Second), base.Add(61*time.Second))
	if ev.Metadata[arrivalMetadataKey] != arrivalWithAnchor {
		t.Fatalf("arrival=%q, want %q; metadata=%v", ev.Metadata[arrivalMetadataKey], arrivalWithAnchor, ev.Metadata)
	}
	if ev.Metadata["alert"] != "person_at_bike" || ev.Metadata["dwell_confirmed"] != personDwellWindow.String() {
		t.Fatalf("existing alert metadata lost: %v", ev.Metadata)
	}
	if ev.Metadata["clip.t1"] == "" || ev.Metadata["clip.t2"] == "" {
		t.Fatalf("clip range metadata lost: %v", ev.Metadata)
	}
}
