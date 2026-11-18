package dwellfsm

import (
	"math"
	"time"
)

// EWMAConfig holds tuning parameters for EWMAAdapter.
type EWMAConfig struct {
	// Alpha is the EWMA forgetting factor in (0, 1].
	// Larger values weight recent observations more (faster adaptation).
	// Smaller values weight history more (slower, smoother adaptation).
	// Default: 0.01 (approx. ~100-sample memory).
	Alpha float64
	// KEnter is the number of standard deviations above the mean for the
	// enter threshold. Default: 1.0.
	KEnter float64
	// KExit is the number of standard deviations below the mean for the
	// exit threshold. Default: 1.0.
	KExit float64
	// WarmupCount is the minimum number of observations before adaptive
	// thresholds are used. Default: 30.
	WarmupCount int
	// StaticEnter is the fallback EnterThreshold during warmup.
	StaticEnter float64
	// StaticExit is the fallback ExitThreshold during warmup.
	StaticExit float64
}

// DefaultEWMAConfig returns an EWMAConfig with sensible defaults for a
// bounded [0,1] presence-detection indicator.
func DefaultEWMAConfig(staticEnter, staticExit float64) EWMAConfig {
	return EWMAConfig{
		Alpha:       0.01,
		KEnter:      1.0,
		KExit:       1.0,
		WarmupCount: 30,
		StaticEnter: staticEnter,
		StaticExit:  staticExit,
	}
}

// EWMAAdapter implements ThresholdAdapter using exponentially-weighted mean
// and variance (Welford-style online algorithm with forgetting factor).
//
// At each step:
//
//	mean  ← (1-α)*mean  + α*x
//	var   ← (1-α)*var   + α*(x-mean)²   (using the updated mean)
//	sigma = sqrt(var)
//
// Then:
//
//	enter = mean + KEnter * sigma
//	exit  = mean - KExit  * sigma
//
// This is allocation-free and O(1) per observation.
//
// Limitation: the Gaussian assumption underlying this formulation may not
// hold for confidence-score signals, which are bounded in [0,1] and often
// right-skewed or bimodal. Use PercentileAdapter when distribution shape is
// unknown or non-Gaussian.
type EWMAAdapter struct {
	cfg  EWMAConfig
	mean float64
	vari float64 // exponentially-weighted variance
	n    int     // observation count (caps at WarmupCount for warmup check)
}

// NewEWMAAdapter constructs an EWMAAdapter. It panics when a numeric setting
// is non-finite, Alpha is outside (0,1], either K is negative, WarmupCount is
// negative, or the static threshold pair is invalid.
func NewEWMAAdapter(cfg EWMAConfig) *EWMAAdapter {
	if !finite(cfg.Alpha) || cfg.Alpha <= 0 || cfg.Alpha > 1 {
		panic("dwellfsm: EWMAAdapter Alpha must be in (0, 1]")
	}
	if !finite(cfg.KEnter) || !finite(cfg.KExit) || cfg.KEnter < 0 || cfg.KExit < 0 {
		panic("dwellfsm: EWMAAdapter KEnter and KExit must be finite and >= 0")
	}
	if cfg.WarmupCount < 0 {
		panic("dwellfsm: EWMAAdapter WarmupCount must be >= 0")
	}
	if !validThresholdPair(cfg.StaticEnter, cfg.StaticExit) {
		panic("dwellfsm: EWMAAdapter static thresholds must satisfy 0 <= exit < enter <= 1")
	}
	return &EWMAAdapter{cfg: cfg}
}

// Observe updates the EWMA mean and variance with one new indicator value.
// t is unused by this adapter.
func (a *EWMAAdapter) Observe(x float64, _ time.Time) {
	alpha := a.cfg.Alpha
	if a.n == 0 {
		// Seed with first observation.
		a.mean = x
		a.vari = 0
	} else {
		// Update mean first, then variance against the new mean.
		// Using the new mean in the variance update is the Welford-EWMA
		// convention; it avoids a lag that would otherwise inflate variance
		// estimates during fast signal transitions.
		newMean := (1-alpha)*a.mean + alpha*x
		diff := x - newMean
		a.vari = (1-alpha)*a.vari + alpha*diff*diff
		a.mean = newMean
	}
	if a.n < math.MaxInt {
		a.n++
	}
}

// Thresholds returns (enter, exit). Before WarmupCount observations, returns
// static config values. After warmup, computes mean ± k*sigma.
func (a *EWMAAdapter) Thresholds() (enter, exit float64) {
	if a.n == 0 || a.n < a.cfg.WarmupCount {
		return a.cfg.StaticEnter, a.cfg.StaticExit
	}
	sigma := math.Sqrt(a.vari)
	enter = a.mean + a.cfg.KEnter*sigma
	exit = a.mean - a.cfg.KExit*sigma
	// Clamp to [0,1] — the indicator is bounded.
	if enter > 1 {
		enter = 1
	}
	if exit < 0 {
		exit = 0
	}
	// Guard: exit must be strictly less than enter.
	if exit >= enter {
		mid := (enter + exit) / 2
		enter = mid + 1e-9
		exit = mid - 1e-9
		if exit < 0 {
			exit = 0
		}
		if enter > 1 {
			enter = 1
		}
	}
	return enter, exit
}

// Reset clears all accumulated statistics.
func (a *EWMAAdapter) Reset() {
	a.mean = 0
	a.vari = 0
	a.n = 0
}

// Compile-time interface assertion.
var _ ThresholdAdapter = (*EWMAAdapter)(nil)
