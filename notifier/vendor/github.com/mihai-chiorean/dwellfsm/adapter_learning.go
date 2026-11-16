package dwellfsm

import (
	"encoding/json"
	"errors"
	"fmt"
	"math"
	"sync"
	"sync/atomic"
	"time"
)

// Verdict is the operator's judgment on a previously emitted event.
type Verdict int

const (
	// VerdictUnknown is the zero value; treat as a no-op if received.
	VerdictUnknown Verdict = iota
	// VerdictTruePositive means the event was correct. The adapter makes a
	// small downward nudge to allow slow drift toward higher sensitivity.
	VerdictTruePositive
	// VerdictFalsePositive means the event should not have fired. The adapter
	// raises the enter threshold to be more conservative.
	VerdictFalsePositive
)

// LearningConfig holds tuning parameters for LearningAdapter.
type LearningConfig struct {
	// LearningRate scales how much each feedback step changes the adjustment.
	// Default: 0.01.
	LearningRate float64
	// MaxAdjust clamps the learned offset to [-MaxAdjust, +MaxAdjust].
	// Default: 0.2.
	MaxAdjust float64
	// TruePositiveMargin is the amount subtracted from adjustment on a
	// TruePositive verdict. Must be non-negative. Default: 0.01 (lr * 1).
	TruePositiveMargin float64
	// RingDepth is the maximum number of recent events kept in the ring for
	// deferred Feedback attribution. Default: 256.
	RingDepth int
}

// DefaultLearningConfig returns sensible defaults for a bounded [0,1] signal.
func DefaultLearningConfig() LearningConfig {
	return LearningConfig{
		LearningRate:       0.01,
		MaxAdjust:          0.2,
		TruePositiveMargin: 0.01,
		RingDepth:          256,
	}
}

// recentEvent records the context at the moment an event fired so that a
// later Feedback call can attribute the verdict to the right operating point.
// Fields are exported so they survive JSON round-trips inside learningState.
// Field order is optimised for struct alignment (24 → 8 pointer bytes).
type recentEvent struct {
	EventID       string  `json:"id,omitempty"`
	PresenceValue float64 `json:"sv,omitempty"` // "sv" retained for snapshot compatibility
	Threshold     float64 `json:"th,omitempty"`
}

// LearningAdapter wraps a base ThresholdAdapter and shifts the thresholds via
// online gradient descent on sparse operator feedback.
//
// It is itself a ThresholdAdapter (plug in via WithThresholdAdapter).
//
// False-negative asymmetry: the operator can only label events that fired
// (false positives and true positives). Events that should have fired but
// didn't (false negatives) are invisible to this adapter. The TruePositive
// nudge provides a slow drift toward greater sensitivity but cannot substitute
// for explicit false-negative labelling.
//
// Concurrency: Observe and Thresholds are called by the Machine's goroutine;
// Feedback may be called from a separate goroutine (e.g. an HTTP handler).
// State is split across three primitives to minimise contention between the
// per-sample hot path (Observe/Thresholds) and the rare-event feedback path
// (RecordEvent/Feedback):
//
//   - baseMu serialises base-adapter calls (Observe, Thresholds, Reset). The
//     base ThresholdAdapter interface explicitly does not promise concurrency
//     safety, so we must hold a lock around every base call.
//   - ringMu guards the recent-events ring (RecordEvent and Feedback's lookup).
//     This lock is never held while calling into the base adapter.
//   - adjustmentBits is an atomic float64 (encoded via math.Float64bits) updated
//     under ringMu (Feedback is the only writer) and read lock-free by
//     Thresholds. Reset clears it via atomic.Store while holding baseMu.
//
// Lock order, when more than one is required: baseMu before ringMu. Feedback
// holds only ringMu; Observe/Thresholds hold only baseMu; Reset holds baseMu
// then ringMu (briefly, to clear the ring). This guarantees no two goroutines
// can deadlock.
//
// Field order is optimised for struct alignment.
type LearningAdapter struct {
	baseMu         sync.Mutex
	base           ThresholdAdapter
	ringMu         sync.Mutex
	ring           []recentEvent // circular buffer, length == cfg.RingDepth (guarded by ringMu)
	cfg            LearningConfig
	adjustmentBits atomic.Uint64 // math.Float64bits of the additive offset
	ringHead       int           // next write slot (guarded by ringMu)
	ringCount      int           // number of valid entries, caps at RingDepth (guarded by ringMu)
}

// NewLearningAdapter constructs a LearningAdapter wrapping base.
// Panics if base is nil.
func NewLearningAdapter(base ThresholdAdapter, cfg LearningConfig) *LearningAdapter {
	if base == nil {
		panic("dwellfsm: LearningAdapter base must not be nil")
	}
	if cfg.RingDepth < 1 {
		cfg.RingDepth = 256
	}
	if !finite(cfg.LearningRate) || cfg.LearningRate < 0 {
		panic("dwellfsm: LearningAdapter LearningRate must be finite and >= 0")
	}
	if !finite(cfg.MaxAdjust) || cfg.MaxAdjust < 0 {
		panic("dwellfsm: LearningAdapter MaxAdjust must be finite and >= 0")
	}
	if !finite(cfg.TruePositiveMargin) || cfg.TruePositiveMargin < 0 {
		panic("dwellfsm: LearningAdapter TruePositiveMargin must be finite and >= 0")
	}
	return &LearningAdapter{
		base: base,
		cfg:  cfg,
		ring: make([]recentEvent, cfg.RingDepth),
	}
}

// RecordEvent stores the context of a fired event so Feedback can attribute
// verdicts. Call this from the event sink with the EventID from the Event and
// the threshold-domain presence value and enter threshold that were active at
// fire time. Event.EMAValue is the threshold-domain value despite its
// historical field name; do not pass Machine.EMAValue when a custom
// PresenceEstimator is installed.
//
// If eventID is empty the call is a no-op.
//
// EventID is an owned immutable string, so the adapter can retain it across
// goroutine boundaries without cloning.
func (a *LearningAdapter) RecordEvent(eventID string, presenceValue, threshold float64) {
	if eventID == "" || !finite(presenceValue) || !finite(threshold) {
		return
	}
	a.ringMu.Lock()
	a.ring[a.ringHead] = recentEvent{
		EventID:       eventID,
		PresenceValue: presenceValue,
		Threshold:     threshold,
	}
	a.ringHead = (a.ringHead + 1) % a.cfg.RingDepth
	if a.ringCount < a.cfg.RingDepth {
		a.ringCount++
	}
	a.ringMu.Unlock()
}

// Feedback consumes an operator label for a previously emitted event.
//
// eventID must match the EventID field of the original Event; the adapter
// looks it up in its recent-events ring. If the event has aged out of the
// ring, ErrEventNotFound is returned and the feedback is dropped.
//
// VerdictUnknown is a no-op (returns nil).
func (a *LearningAdapter) Feedback(eventID string, verdict Verdict) error {
	if verdict == VerdictUnknown {
		return nil
	}
	if verdict != VerdictTruePositive && verdict != VerdictFalsePositive {
		return fmt.Errorf("dwellfsm: invalid learning verdict %d", verdict)
	}
	a.ringMu.Lock()
	defer a.ringMu.Unlock()

	ev, ok := a.findEvent(eventID)
	if !ok {
		return fmt.Errorf("%w: %q", ErrEventNotFound, eventID)
	}

	lr := a.cfg.LearningRate
	adj := math.Float64frombits(a.adjustmentBits.Load())
	switch verdict {
	case VerdictFalsePositive:
		// Nudge threshold upward toward the value that triggered the false alarm.
		adj += lr * (ev.PresenceValue - ev.Threshold)
	case VerdictTruePositive:
		// Tiny downward nudge: confirms current sensitivity; allows drift toward
		// being more sensitive over time.
		adj -= lr * a.cfg.TruePositiveMargin
	}
	// Clamp.
	if adj > a.cfg.MaxAdjust {
		adj = a.cfg.MaxAdjust
	}
	if adj < -a.cfg.MaxAdjust {
		adj = -a.cfg.MaxAdjust
	}
	a.adjustmentBits.Store(math.Float64bits(adj))
	return nil
}

// ErrEventNotFound is returned by Feedback when the eventID has aged out of
// the recent-events ring and can no longer be attributed.
var ErrEventNotFound = errors.New("dwellfsm: event not found in learning ring")

// findEvent locates an event by ID in the ring. Must be called with a.ringMu held.
func (a *LearningAdapter) findEvent(eventID string) (recentEvent, bool) {
	// Walk backwards from ringHead (most recent first) for expected-access
	// pattern: feedback arrives shortly after the event.
	n := a.ringCount
	for i := 0; i < n; i++ {
		idx := (a.ringHead - 1 - i + a.cfg.RingDepth) % a.cfg.RingDepth
		if a.ring[idx].EventID == eventID {
			return a.ring[idx], true
		}
	}
	return recentEvent{}, false
}

// Observe delegates to the base adapter. t is forwarded unchanged.
//
// Holds baseMu only; does not touch the ring or block Feedback.
func (a *LearningAdapter) Observe(indicator float64, t time.Time) {
	a.baseMu.Lock()
	a.base.Observe(indicator, t)
	a.baseMu.Unlock()
}

// Thresholds returns (base.enter + adjustment, base.exit + adjustment).
// Both thresholds shift by the same amount so the hysteresis band is preserved.
//
// Holds baseMu while calling base.Thresholds, then reads adjustment lock-free
// via the atomic. Does not block Feedback.
func (a *LearningAdapter) Thresholds() (enter, exit float64) {
	a.baseMu.Lock()
	bEnter, bExit := a.base.Thresholds()
	a.baseMu.Unlock()
	adj := math.Float64frombits(a.adjustmentBits.Load())
	return bEnter + adj, bExit + adj
}

// Reset clears the learned adjustment, the recent-events ring, and resets
// the base adapter atomically with respect to concurrent Feedback callers.
//
// Holds baseMu then ringMu (the only call site that holds both) and releases
// in reverse order. The atomic store of adjustment happens while both locks
// are held so a Feedback racing the reset cannot acquire ringMu in a window
// where adjustment has just been zeroed but the ring is still populated and
// then re-publish a non-zero adjustment after Reset returns. See
// TestLearningAdapter_Race_ResetVsFeedback.
func (a *LearningAdapter) Reset() {
	a.baseMu.Lock()
	a.ringMu.Lock()
	a.base.Reset()
	a.adjustmentBits.Store(0) // math.Float64bits(0) == 0
	a.ringHead = 0
	a.ringCount = 0
	// Zero the ring entries to release string references.
	for i := range a.ring {
		a.ring[i] = recentEvent{}
	}
	a.ringMu.Unlock()
	a.baseMu.Unlock()
}

// Compile-time interface assertion.
var _ ThresholdAdapter = (*LearningAdapter)(nil)

// ---- StatefulAdapter persistence interface ----------------------------------

// learningState is the JSON representation of the adapter's learned state.
// It is deliberately minimal: only adjustment and the ring are persisted.
// Field order is optimised for struct alignment (16 → 8 pointer bytes).
type learningState struct {
	Ring       []recentEvent `json:"ring,omitempty"`
	Adjustment float64       `json:"adjustment"`
	RingHead   int           `json:"ring_head"`
	RingCount  int           `json:"ring_count"`
}

// MarshalState serialises the learned adjustment and recent-events ring to
// opaque bytes suitable for storing in StreamSnapshot.AdapterState.
//
// Reads adjustment via atomic Load; takes ringMu only for ring state. The
// snapshot is consistent per-field but not necessarily a strict instant across
// (adjustment, ring) — adjustment may reflect a Feedback completed after the
// ring snapshot. This matches the prior single-mutex behaviour for restore
// purposes: any Feedback that arrives mid-marshal would be retried on the next
// snapshot anyway.
func (a *LearningAdapter) MarshalState() []byte {
	adj := math.Float64frombits(a.adjustmentBits.Load())
	a.ringMu.Lock()
	ls := learningState{
		Adjustment: adj,
		Ring:       make([]recentEvent, len(a.ring)),
		RingHead:   a.ringHead,
		RingCount:  a.ringCount,
	}
	copy(ls.Ring, a.ring)
	a.ringMu.Unlock()

	b, _ := json.Marshal(ls) // only fails on non-marshallable types; recentEvent is safe.
	return b
}

// UnmarshalState restores a previously serialised adapter state. It is the
// inverse of MarshalState. Returns an error if the bytes cannot be decoded or
// are structurally inconsistent.
//
// Restore is a single-shot operation typically called before the adapter is
// concurrently exposed; it acquires ringMu and atomically stores adjustment.
func (a *LearningAdapter) UnmarshalState(b []byte) error {
	if len(b) == 0 {
		return nil
	}
	var ls learningState
	if err := json.Unmarshal(b, &ls); err != nil {
		return fmt.Errorf("dwellfsm: LearningAdapter.UnmarshalState: %w", err)
	}
	// Validate ring indices before any mutation.
	if ls.RingCount < 0 || ls.RingCount > a.cfg.RingDepth {
		return fmt.Errorf("dwellfsm: LearningAdapter.UnmarshalState: ring_count %d out of range [0,%d]", ls.RingCount, a.cfg.RingDepth)
	}
	if ls.RingHead < 0 || ls.RingHead >= a.cfg.RingDepth {
		return fmt.Errorf("dwellfsm: LearningAdapter.UnmarshalState: ring_head %d out of range [0,%d)", ls.RingHead, a.cfg.RingDepth)
	}
	if len(ls.Ring) > a.cfg.RingDepth || ls.RingCount > len(ls.Ring) {
		return fmt.Errorf("dwellfsm: LearningAdapter.UnmarshalState: ring length %d inconsistent with count %d and depth %d", len(ls.Ring), ls.RingCount, a.cfg.RingDepth)
	}
	if !finite(ls.Adjustment) || math.Abs(ls.Adjustment) > a.cfg.MaxAdjust {
		return fmt.Errorf("dwellfsm: LearningAdapter.UnmarshalState: adjustment %v exceeds configured bound %v", ls.Adjustment, a.cfg.MaxAdjust)
	}
	for i := range ls.Ring {
		if !finite(ls.Ring[i].PresenceValue) || !finite(ls.Ring[i].Threshold) {
			return fmt.Errorf("dwellfsm: LearningAdapter.UnmarshalState: ring[%d] contains non-finite numeric state", i)
		}
	}
	a.ringMu.Lock()
	for i := range a.ring {
		a.ring[i] = recentEvent{}
	}
	copy(a.ring, ls.Ring)
	a.ringHead = ls.RingHead
	a.ringCount = ls.RingCount
	a.adjustmentBits.Store(math.Float64bits(ls.Adjustment))
	a.ringMu.Unlock()
	return nil
}
