package dwellfsm

import (
	"encoding/json"
	"fmt"
	"math"
	"time"
)

// KalmanConfig holds the tuning parameters for a 1-D scalar Kalman smoother.
//
// Process noise Q and measurement noise R are variance values (not standard
// deviations). Choose Q small relative to R when the true signal changes slowly;
// choose Q larger when the signal can jump quickly between observations.
//
// Rule of thumb starting values for a presence-detection indicator in [0,1]:
//
//	R = 0.01   (measurement noise — detector jitter is small)
//	Q = 0.001  (process noise — true presence rarely changes fast)
//
// Raise Q if the Kalman is too sluggish to follow real transitions.
// Raise R if the Kalman is too noisy (chasing measurement noise).
//
// TimeAware controls whether Q is scaled by the elapsed seconds between
// samples (dt * Q). When true, process noise accumulates proportionally to
// how much time has passed, which is physically correct for signals that
// drift with time rather than per-sample. Set false for fixed frame-rate
// sources where every sample carries equal weight.
type KalmanConfig struct {
	Q         float64 // process noise variance
	R         float64 // measurement noise variance (must be > 0)
	TimeAware bool    // scale Q by dt in seconds between samples
}

// DefaultKalmanConfig returns a conservative starting configuration suitable
// for a [0,1] presence-detection indicator at roughly 15–30 fps.
func DefaultKalmanConfig() KalmanConfig {
	return KalmanConfig{Q: 0.001, R: 0.01, TimeAware: true}
}

// KalmanSmoother implements Smoother using a 1-D scalar Kalman filter.
//
// State: x (estimated true value), P (error covariance).
//
// Per sample z:
//
//	P  = P + Q              (predict — uncertainty grows)
//	K  = P / (P + R)        (Kalman gain)
//	x  = x + K*(z - x)     (update — pull toward measurement)
//	P  = (1 - K) * P       (update — uncertainty shrinks)
//
// The Kalman gain K is adaptive: when P is large (uncertain) K approaches 1
// and the filter trusts the new measurement strongly; when P is small
// (confident) K approaches 0 and the filter ignores noisy measurements.
// Field order is optimised for struct alignment (72 → 24 pointer bytes).
type KalmanSmoother struct {
	lastTime time.Time // wall time of last sample (time-aware mode)
	cfg      KalmanConfig
	x        float64 // current estimate
	p        float64 // error covariance
	seeded   bool    // false until first sample
}

// NewKalman returns a KalmanSmoother with the given config.
// P is initialised to R (the measurement noise variance) so the first
// sample is trusted at a gain of 0.5 rather than 0.0 or 1.0.
func NewKalman(cfg KalmanConfig) *KalmanSmoother {
	if math.IsNaN(cfg.Q) || math.IsInf(cfg.Q, 0) || cfg.Q < 0 {
		panic("dwellfsm: Kalman Q must be finite and >= 0")
	}
	if math.IsNaN(cfg.R) || math.IsInf(cfg.R, 0) {
		panic("dwellfsm: Kalman R must be finite")
	}
	if cfg.R <= 0 {
		cfg.R = 1e-9 // guard against divide-by-zero
	}
	return &KalmanSmoother{
		cfg: cfg,
		p:   cfg.R, // initial covariance: assume measurement-level uncertainty
	}
}

// UpdateAt adds one observation z at time t and returns the new filtered
// estimate. On the first call the filter is seeded to z (P stays at the
// initialised value, which sets K ≈ 0.5 on the second call).
func (k *KalmanSmoother) UpdateAt(z float64, t time.Time) float64 {
	if !k.seeded {
		k.x = z
		k.seeded = true
		k.lastTime = t
		return k.x
	}

	q := k.cfg.Q
	if k.cfg.TimeAware && !t.IsZero() && !k.lastTime.IsZero() {
		dt := t.Sub(k.lastTime).Seconds()
		if dt > 0 {
			q = q * dt
		}
	}
	k.lastTime = t

	// Predict.
	k.p += q

	// Update.
	gain := k.p / (k.p + k.cfg.R)
	k.x += gain * (z - k.x)
	k.p = (1 - gain) * k.p

	return k.x
}

// Value returns the current estimate without consuming a new sample.
func (k *KalmanSmoother) Value() float64 {
	return k.x
}

// Reset returns the smoother to its post-construction state. After Reset the
// next UpdateAt call seeds the filter as if it were newly constructed.
func (k *KalmanSmoother) Reset() {
	k.x = 0
	k.p = k.cfg.R
	k.seeded = false
	k.lastTime = time.Time{}
}

// kalmanSmootherState is the JSON representation of KalmanSmoother's
// runtime state. Config fields (Q, R, TimeAware) are owned by the caller
// and not persisted here.
// Field order is optimised for struct alignment (40 → 24 pointer bytes).
type kalmanSmootherState struct {
	LastTime time.Time `json:"last_time"`
	X        float64   `json:"x"`
	P        float64   `json:"p"`
	Seeded   bool      `json:"seeded"`
}

// MarshalState implements StatefulSmoother.
func (k *KalmanSmoother) MarshalState() ([]byte, error) {
	s := kalmanSmootherState{
		X:        k.x,
		P:        k.p,
		Seeded:   k.seeded,
		LastTime: k.lastTime,
	}
	b, err := json.Marshal(s)
	if err != nil {
		return nil, fmt.Errorf("dwellfsm: KalmanSmoother.MarshalState: %w", err)
	}
	return b, nil
}

// UnmarshalState implements StatefulSmoother.
func (k *KalmanSmoother) UnmarshalState(b []byte) error {
	if len(b) == 0 {
		return nil
	}
	var s kalmanSmootherState
	if err := json.Unmarshal(b, &s); err != nil {
		return fmt.Errorf("dwellfsm: KalmanSmoother.UnmarshalState: %w", err)
	}
	if math.IsNaN(s.X) || math.IsInf(s.X, 0) || math.IsNaN(s.P) || math.IsInf(s.P, 0) || s.P < 0 {
		return fmt.Errorf("dwellfsm: KalmanSmoother.UnmarshalState: state must be finite with p >= 0")
	}
	k.x = s.X
	k.p = s.P
	k.seeded = s.Seeded
	k.lastTime = s.LastTime
	return nil
}

// Compile-time interface assertions.
var _ Smoother = (*KalmanSmoother)(nil)
var _ StatefulSmoother = (*KalmanSmoother)(nil)
