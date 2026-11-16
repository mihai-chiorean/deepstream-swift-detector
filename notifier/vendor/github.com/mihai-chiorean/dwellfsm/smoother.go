package dwellfsm

import (
	"encoding/json"
	"fmt"
	"time"
)

// Smoother is the interface for a signal smoothing algorithm.
// EMAWrapper (the default), KalmanSmoother, HoltSmoother, and
// AsymmetricEMASmoother implement this interface. A single Machine accepts one
// via WithSmoother; a Runtime creates independently owned instances per stream
// with WithComponentFactory.
//
// Implementations need not be safe for concurrent use; the Machine
// serialises all access.
type Smoother interface {
	// UpdateAt adds one sample observed at time t and returns the new
	// smoothed value. On the first call the smoother seeds itself to the
	// raw sample.
	UpdateAt(sample float64, t time.Time) float64

	// Value returns the current smoothed value without adding a new sample.
	Value() float64

	// Reset clears the smoother to its un-seeded zero state.
	Reset()
}

// StatefulSmoother is an optional interface a Smoother may implement to
// persist its internal state across process restarts.
//
// The Runtime calls MarshalState on every snapshot save and UnmarshalState
// when restoring a Machine from the StateStore. Smoothers that do not
// implement this interface simply start cold after a restart — same behaviour
// as before this interface was introduced.
//
// MarshalState must return a self-contained byte slice that UnmarshalState can
// fully reconstruct from. Returning nil is valid (treated as "no state to
// persist"). UnmarshalState must handle nil/empty input gracefully (start
// fresh). Restore errors are surfaced by Machine.RestoreSnapshot; Runtime logs
// them and publishes a newly constructed Machine instead of partial state.
type StatefulSmoother interface {
	MarshalState() ([]byte, error)
	UnmarshalState([]byte) error
}

// EMAWrapper adapts the internal EMA type to the Smoother interface.
// It is the default Smoother used by Machine.
type EMAWrapper struct {
	ema EMA
}

// NewEMAWrapper returns an EMAWrapper configured with the given alpha and tau.
// alpha must be in (0,1]. tau controls time-aware mode (see Config.EMATimeConstant);
// when 0, fixed alpha is used. This low-level constructor does not return an
// error; callers supplying dynamic values should validate an equivalent Config
// first. Machine's default path always receives a validated Config.
func NewEMAWrapper(alpha float64, tau time.Duration) *EMAWrapper {
	return &EMAWrapper{ema: newEMA(alpha, tau)}
}

// UpdateAt implements Smoother.
func (w *EMAWrapper) UpdateAt(sample float64, t time.Time) float64 {
	return w.ema.Update(sample, t)
}

// Value implements Smoother.
func (w *EMAWrapper) Value() float64 {
	return w.ema.Value()
}

// Reset implements Smoother.
func (w *EMAWrapper) Reset() {
	w.ema.Reset()
}

// emaWrapperState is the JSON representation of EMAWrapper's runtime state.
// Only dynamic state is persisted; alpha and tau are wired at construction
// and restored by the caller (Config controls them).
type emaWrapperState struct {
	Value    float64   `json:"value"`
	LastTime time.Time `json:"last_time"`
	Seeded   bool      `json:"seeded"`
}

// MarshalState implements StatefulSmoother.
func (w *EMAWrapper) MarshalState() ([]byte, error) {
	s := emaWrapperState{
		Value:    w.ema.value,
		Seeded:   w.ema.seeded,
		LastTime: w.ema.lastTime,
	}
	b, err := json.Marshal(s)
	if err != nil {
		return nil, fmt.Errorf("dwellfsm: EMAWrapper.MarshalState: %w", err)
	}
	return b, nil
}

// UnmarshalState implements StatefulSmoother.
func (w *EMAWrapper) UnmarshalState(b []byte) error {
	if len(b) == 0 {
		return nil
	}
	var s emaWrapperState
	if err := json.Unmarshal(b, &s); err != nil {
		return fmt.Errorf("dwellfsm: EMAWrapper.UnmarshalState: %w", err)
	}
	w.ema.value = s.Value
	w.ema.seeded = s.Seeded
	w.ema.lastTime = s.LastTime
	return nil
}

// Compile-time interface assertions.
var _ Smoother = (*EMAWrapper)(nil)
var _ StatefulSmoother = (*EMAWrapper)(nil)
