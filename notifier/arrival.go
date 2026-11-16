package main

import (
	"strconv"
	"sync"
	"time"
)

const (
	arrivalMetadataKey        = "arrival"
	arrivalWithAnchor         = "with-anchor"
	arrivalApproachExisting   = "approach-existing"
	arrivalAnchorClassKey     = "anchor_class"
	arrivalRelationshipKey    = "relationship"
	arrivalAnchorPresentAtKey = "anchor_present_at"
	arrivalDeltaSecondsKey    = "arrival_delta_s"
	arrivalWithAnchorWindow   = 30 * time.Second
)

// anchorArrivalClassifier implements dwellfsm v0.8's anchored-interaction
// metadata convention for the motorcycle watcher. A fresh motorcycle arrival
// is eligible only after the authoritative bike state has remained absent for
// a full GONE window. That product-side gate is stricter than remembering the
// latest PRESENT edge: a short detector occlusion must not turn a pedestrian
// approaching an already-parked bike into arrival=with-anchor.
type anchorArrivalClassifier struct {
	mu sync.Mutex

	stableAbsence   time.Duration
	withAnchorLimit time.Duration
	initialized     bool
	present         bool
	absentSince     time.Time
	arrivalArmed    bool
	anchorPresentAt time.Time
}

func newAnchorArrivalClassifier(stableAbsence, withAnchorLimit time.Duration) *anchorArrivalClassifier {
	return &anchorArrivalClassifier{stableAbsence: stableAbsence, withAnchorLimit: withAnchorLimit}
}

// Reset drops every continuity-dependent timestamp. Feed loss and invalid scene
// registration create an unobserved interval, so wall-clock time across either
// gap must never count toward the stable-absence gate.
func (c *anchorArrivalClassifier) Reset() {
	if c == nil {
		return
	}
	c.mu.Lock()
	c.initialized = false
	c.present = false
	c.absentSince = time.Time{}
	c.arrivalArmed = false
	c.anchorPresentAt = time.Time{}
	c.mu.Unlock()
}

// Observe consumes the same accepted, registered production presence state
// used by the alert gate. Callers must not feed frames rejected by feed/scene
// validity. Startup while PRESENT is deliberately treated as an existing
// anchor; startup while absent must prove a complete absence window first.
func (c *anchorArrivalClassifier) Observe(present bool, at time.Time) {
	if c == nil || at.IsZero() {
		return
	}
	c.mu.Lock()
	defer c.mu.Unlock()

	if !c.initialized {
		c.initialized = true
		c.present = present
		if !present {
			c.absentSince = at
		}
		return
	}

	if present {
		if !c.present && c.arrivalArmed {
			c.anchorPresentAt = at
			c.arrivalArmed = false
		}
		c.present = true
		c.absentSince = time.Time{}
		return
	}

	if c.present || c.absentSince.IsZero() {
		c.absentSince = at
	}
	c.present = false
	if !c.arrivalArmed && at.Sub(c.absentSince) >= c.stableAbsence {
		c.arrivalArmed = true
		c.anchorPresentAt = time.Time{}
	}
}

// Metadata classifies once at alert construction time. The synthetic
// PERSON_AT_BIKE event fires after a 15 s dwell, comfortably inside the 30 s
// v0.8 reference window for a normal ride-in/park/dismount sequence.
func (c *anchorArrivalClassifier) Metadata(interactionAt time.Time) map[string]string {
	metadata := map[string]string{
		arrivalMetadataKey:     arrivalApproachExisting,
		arrivalAnchorClassKey:  "motorcycle",
		arrivalRelationshipKey: "near-anchor",
	}
	if c == nil {
		return metadata
	}

	c.mu.Lock()
	presentAt := c.anchorPresentAt
	limit := c.withAnchorLimit
	c.mu.Unlock()

	if presentAt.IsZero() {
		return metadata
	}
	delta := interactionAt.Sub(presentAt)
	metadata[arrivalAnchorPresentAtKey] = presentAt.UTC().Format(time.RFC3339Nano)
	metadata[arrivalDeltaSecondsKey] = strconv.FormatFloat(delta.Seconds(), 'f', 3, 64)
	if delta >= 0 && delta <= limit {
		metadata[arrivalMetadataKey] = arrivalWithAnchor
	}
	return metadata
}
