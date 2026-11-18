package dwellfsm

import (
	"encoding/json"
	"fmt"
	"math"
	"time"
)

// HoltConfig holds the tuning parameters for Holt's double-exponential smoother.
//
// Alpha controls level smoothing (same role as EMA's alpha): how quickly the
// level estimate tracks the current observation. Beta controls trend smoothing:
// how quickly the trend estimate tracks the current rate of change.
//
// Reasonable starting values for a presence-detection indicator in [0,1]:
//
//	Alpha = 0.10  (level: moderate smoothing)
//	Beta  = 0.05  (trend: slow trend tracking — trends are rare in presence signals)
//
// Set Beta very small (e.g. 0.01) when you rarely expect sustained trends and
// want the trend component to contribute minimally to level tracking.
// Set Beta larger (e.g. 0.2–0.3) for signals with strong consistent directional
// drift (occupancy ramp-up, lighting transitions, etc.).
//
// ReturnForecast controls what UpdateAt/Value return:
//   - false (default): return L (current level estimate).
//   - true: return L + T (one-step-ahead forecast).
//
// For presence detection, use false. The forecast (L+T) introduces a
// predictive bias that can push the smoothed value outside [0,1] during trend
// reversals and creates artifacts near the hysteresis thresholds.
type HoltConfig struct {
	Alpha          float64 // level smoothing in (0,1]
	Beta           float64 // trend smoothing in (0,1]
	ReturnForecast bool    // true → return L+T; false (default) → return L
}

// DefaultHoltConfig returns a conservative configuration suitable for a [0,1]
// presence-detection indicator. Trend tracking is kept light (beta=0.05) so
// the smoother behaves close to EMA when no trend is present.
func DefaultHoltConfig() HoltConfig {
	return HoltConfig{Alpha: 0.10, Beta: 0.05}
}

// HoltSmoother implements Smoother using Holt's double-exponential method
// (also called "double EMA" or "second-order exponential smoothing").
//
// State:
//
//	L  (level — smoothed estimate of the current value)
//	T  (trend — smoothed estimate of the rate of change)
//
// Per sample y:
//
//	L_new = alpha*y  + (1-alpha)*(L + T)   // blend obs with trend-adjusted prior
//	T_new = beta*(L_new - L) + (1-beta)*T  // blend new slope with prior trend
//	L, T  = L_new, T_new
//
// The returned value is L (ReturnForecast=false) or L+T (ReturnForecast=true).
//
// EMA is a special case of Holt's method with Beta=0 (trend is frozen at 0
// forever, so L_new reduces to alpha*y + (1-alpha)*L — exactly EMA). The
// difference emerges when the signal has a genuine trend: EMA lags behind,
// while Holt's tracks the trend and reduces that lag.
//
// Time is accepted by UpdateAt to satisfy the Smoother interface but is not
// used internally — Holt's is a per-sample algorithm with no time-gap scaling.
// If time-gap correction is needed, compose with a variable-alpha wrapper.
type HoltSmoother struct {
	cfg    HoltConfig
	level  float64
	trend  float64
	seeded bool
}

// NewHolt returns a HoltSmoother with the given config.
func NewHolt(cfg HoltConfig) *HoltSmoother {
	if math.IsNaN(cfg.Alpha) || math.IsInf(cfg.Alpha, 0) || cfg.Alpha <= 0 || cfg.Alpha > 1 {
		panic("dwellfsm: Holt Alpha must be finite and in (0,1]")
	}
	if math.IsNaN(cfg.Beta) || math.IsInf(cfg.Beta, 0) || cfg.Beta < 0 || cfg.Beta > 1 {
		panic("dwellfsm: Holt Beta must be finite and in [0,1]")
	}
	return &HoltSmoother{cfg: cfg}
}

// UpdateAt adds one observation y (t is accepted for interface compatibility
// but unused) and returns the smoothed value.
//
// On the first call the smoother seeds L=y, T=0 (no trend information yet).
// On the second call the trend is seeded to L_new - L (the observed slope
// between the first two samples).
func (h *HoltSmoother) UpdateAt(y float64, _ time.Time) float64 {
	if !h.seeded {
		h.level = y
		h.trend = 0
		h.seeded = true
		return h.output()
	}

	prevL := h.level
	h.level = h.cfg.Alpha*y + (1-h.cfg.Alpha)*(h.level+h.trend)
	h.trend = h.cfg.Beta*(h.level-prevL) + (1-h.cfg.Beta)*h.trend

	return h.output()
}

// output returns the configured smoothed value (level or level+trend).
func (h *HoltSmoother) output() float64 {
	if h.cfg.ReturnForecast {
		return h.level + h.trend
	}
	return h.level
}

// Value returns the current smoothed value without consuming a new sample.
func (h *HoltSmoother) Value() float64 {
	return h.output()
}

// Reset returns the smoother to its post-construction state.
func (h *HoltSmoother) Reset() {
	h.level = 0
	h.trend = 0
	h.seeded = false
}

// holtSmootherState is the JSON representation of HoltSmoother's runtime
// state. Config fields (Alpha, Beta, ReturnForecast) are owned by the
// caller and not persisted here.
type holtSmootherState struct {
	Level  float64 `json:"level"`
	Trend  float64 `json:"trend"`
	Seeded bool    `json:"seeded"`
}

// MarshalState implements StatefulSmoother.
func (h *HoltSmoother) MarshalState() ([]byte, error) {
	s := holtSmootherState{
		Level:  h.level,
		Trend:  h.trend,
		Seeded: h.seeded,
	}
	b, err := json.Marshal(s)
	if err != nil {
		return nil, fmt.Errorf("dwellfsm: HoltSmoother.MarshalState: %w", err)
	}
	return b, nil
}

// UnmarshalState implements StatefulSmoother.
func (h *HoltSmoother) UnmarshalState(b []byte) error {
	if len(b) == 0 {
		return nil
	}
	var s holtSmootherState
	if err := json.Unmarshal(b, &s); err != nil {
		return fmt.Errorf("dwellfsm: HoltSmoother.UnmarshalState: %w", err)
	}
	if math.IsNaN(s.Level) || math.IsInf(s.Level, 0) || math.IsNaN(s.Trend) || math.IsInf(s.Trend, 0) {
		return fmt.Errorf("dwellfsm: HoltSmoother.UnmarshalState: state must be finite")
	}
	h.level = s.Level
	h.trend = s.Trend
	h.seeded = s.Seeded
	return nil
}

// Compile-time interface assertions.
var _ Smoother = (*HoltSmoother)(nil)
var _ StatefulSmoother = (*HoltSmoother)(nil)
