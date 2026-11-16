package dwellfsm

import (
	"encoding/json"
	"fmt"
	"math"
)

// StatefulEstimator is an optional interface a PresenceEstimator may implement
// to persist its configuration or state across process restarts.
//
// TemperatureScalingEstimator implements this interface by round-tripping its
// config (T). IdentityEstimator does not need state and does not implement it.
//
// MarshalState returns a self-contained byte slice. Returning nil is valid
// (treated as "no state to persist"). UnmarshalState must handle nil/empty
// input gracefully. Restore errors are surfaced by Machine.RestoreSnapshot;
// Runtime logs them and publishes a newly constructed Machine instead of
// partial state.
type StatefulEstimator interface {
	MarshalState() ([]byte, error)
	UnmarshalState([]byte) error
}

// PresenceEstimator converts a smoothed indicator value into a calibrated
// presence score in [0, 1] before it reaches the hysteresis thresholds.
// It sits between the Smoother and the enter/exit threshold comparison.
//
// The identity function (IdentityEstimator) is the default, preserving v0
// behavior exactly. More sophisticated implementations (temperature scaling,
// Platt scaling, small learned models) plug in here.
//
// Contract:
//   - Input is a smoothed float64, already clamped to [0, 1] by the Machine.
//   - Output should be finite and in [0,1]. The Machine defensively falls back
//     to the smoothed input for non-finite output and clamps finite overshoot.
//   - Implementations must not block or perform I/O on the hot path.
//   - Stateless preferred. Machine.Reset() does NOT call Reset on the
//     estimator; cross-sample state here leaks across logical resets.
type PresenceEstimator interface {
	// Estimate maps a smoothed indicator value to a calibrated presence score.
	// Both input and output are expected to be in [0, 1].
	Estimate(smoothed float64) float64
}

// IdentityEstimator is the default PresenceEstimator. It returns the smoothed
// indicator unchanged, preserving v0 behavior.
type IdentityEstimator struct{}

// Estimate implements PresenceEstimator. Returns smoothed as-is.
func (IdentityEstimator) Estimate(smoothed float64) float64 { return smoothed }

// TemperatureScalingEstimatorConfig holds the parameters for
// TemperatureScalingEstimator. It is a separate struct so operators can
// embed it in their own config and reload T without rebuilding the Machine.
type TemperatureScalingEstimatorConfig struct {
	// T is the temperature parameter.
	//   T = 1.0  → identity (calibrated == raw; same as IdentityEstimator).
	//   T > 1.0  → flatter / less confident (scores pushed toward 0.5).
	//   T < 1.0  → sharper / more confident (scores pushed away from 0.5).
	//
	// Must be > 0. Default: 1.0.
	T float64
}

// TemperatureScalingEstimator applies one-parameter temperature scaling
// (Guo et al. 2017) to convert a smoothed confidence score into a
// calibrated presence probability.
//
// The transformation is:
//
//	calibrated = sigmoid( logit(p) / T )
//
// where logit(p) = log(p / (1-p)) and sigmoid(x) = 1 / (1 + exp(-x)).
//
// Input values at the boundary (0 or 1) are clamped to [1e-7, 1-1e-7]
// before logit to avoid ±Inf. NaN or ±Inf inputs are passed through as 0
// (should not occur in practice because the Machine guards upstream, but
// be defensive).
//
// At T=1.0 the output equals the input within float64 rounding error.
//
// State persistence: *TemperatureScalingEstimator implements StatefulEstimator.
// Callers that want T to survive restarts should pass the estimator as a
// pointer via WithEstimator.
type TemperatureScalingEstimator struct {
	cfg TemperatureScalingEstimatorConfig
}

// NewTemperatureScalingEstimator returns a TemperatureScalingEstimator
// configured with the given parameters. T must be > 0; if T <= 0 it is
// silently clamped to 1.0 (identity) to avoid division by zero.
func NewTemperatureScalingEstimator(cfg TemperatureScalingEstimatorConfig) TemperatureScalingEstimator {
	if math.IsNaN(cfg.T) || math.IsInf(cfg.T, 0) || cfg.T <= 0 {
		cfg.T = 1.0
	}
	return TemperatureScalingEstimator{cfg: cfg}
}

// Estimate implements PresenceEstimator using temperature scaling.
func (e TemperatureScalingEstimator) Estimate(smoothed float64) float64 {
	// Guard NaN / ±Inf defensively — should be caught upstream but be safe.
	if math.IsNaN(smoothed) || math.IsInf(smoothed, 0) {
		return 0
	}
	// Clamp to open interval (0, 1) to keep logit finite.
	const eps = 1e-7
	p := smoothed
	if p < eps {
		p = eps
	}
	if p > 1-eps {
		p = 1 - eps
	}
	logit := math.Log(p / (1 - p))
	return sigmoid(logit / e.cfg.T)
}

// sigmoid computes 1 / (1 + exp(-x)).
func sigmoid(x float64) float64 {
	return 1 / (1 + math.Exp(-x))
}

// temperatureScalingState is the JSON representation persisted by
// TemperatureScalingEstimator. Only T is persisted — the estimator is
// stateless across samples.
type temperatureScalingState struct {
	T float64 `json:"t"`
}

// MarshalState implements StatefulEstimator.
func (e *TemperatureScalingEstimator) MarshalState() ([]byte, error) {
	b, err := json.Marshal(temperatureScalingState{T: e.cfg.T})
	if err != nil {
		return nil, fmt.Errorf("dwellfsm: TemperatureScalingEstimator.MarshalState: %w", err)
	}
	return b, nil
}

// UnmarshalState implements StatefulEstimator.
// A non-positive T in the snapshot is clamped to 1.0.
func (e *TemperatureScalingEstimator) UnmarshalState(b []byte) error {
	if len(b) == 0 {
		return nil
	}
	var s temperatureScalingState
	if err := json.Unmarshal(b, &s); err != nil {
		return fmt.Errorf("dwellfsm: TemperatureScalingEstimator.UnmarshalState: %w", err)
	}
	if math.IsNaN(s.T) || math.IsInf(s.T, 0) || s.T <= 0 {
		s.T = 1.0
	}
	e.cfg.T = s.T
	return nil
}

// Compile-time interface assertions.
var _ PresenceEstimator = TemperatureScalingEstimator{}
var _ StatefulEstimator = (*TemperatureScalingEstimator)(nil)
