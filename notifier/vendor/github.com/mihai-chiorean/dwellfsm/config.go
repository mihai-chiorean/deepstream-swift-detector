// Package dwellfsm provides a finite-state machine for tracking the presence
// of an object in a region over time. Inputs are timestamped indicator values
// in [0.0, 1.0] (e.g. intersection-over-zone ratio). Outputs are typed events
// emitted to a pluggable MachineSink or Sink.
//
// The FSM applies three layers of signal conditioning before emitting events:
//
//  1. EMA smoothing — exponential moving average with configurable alpha.
//  2. Hysteresis — separate enter/exit thresholds to suppress chatter near
//     a single threshold value.
//  3. Dwell + rate-limit — GONE only fires after the object has been
//     continuously absent for DwellBeforeGone, and successive GONE events
//     are separated by at least one RateLimit window.
package dwellfsm

import (
	"fmt"
	"math"
	"time"

	"go.yaml.in/yaml/v3"
)

// Config holds all tunable parameters for a Machine.
// All fields have package-level defaults via DefaultConfig().
type Config struct {
	// EMAAlpha is the exponential moving average smoothing factor.
	// Must be in (0, 1]. Smaller = more smoothing, slower response.
	// Typical range: 0.02–0.15. Default: 0.05.
	//
	// When EMATimeConstant > 0, EMAAlpha is used only as a fallback for the
	// first sample (before dt is known); subsequent samples use the
	// time-aware alpha derived from EMATimeConstant.
	EMAAlpha float64 `yaml:"ema_alpha"`

	// EMATimeConstant is the time constant for time-aware EMA smoothing.
	// When > 0, the effective alpha is computed per sample as:
	//
	//   alpha(dt) = 1 - exp(-dt / EMATimeConstant)
	//
	// This makes the smoother stable across variable framerates (RTSP
	// reconnects, decoder stalls, pipeline back-pressure). At steady
	// framerate the result is numerically equivalent to fixed EMAAlpha.
	//
	// Typical value: set tau so that at the nominal framerate,
	//   1 - exp(-nominalDt/tau) ≈ EMAAlpha
	// For 20 fps (dt=50ms) and alpha=0.05: tau ≈ 975ms.
	//
	// When 0 (default), fixed EMAAlpha is used (v0 behavior preserved).
	EMATimeConstant time.Duration `yaml:"ema_time_constant"`

	// EnterThreshold is the threshold-domain presence value at which the machine
	// transitions from ABSENT to PRESENT. Must be > ExitThreshold.
	// Default: 0.25.
	EnterThreshold float64 `yaml:"enter_threshold"`

	// ExitThreshold is the threshold-domain presence value at which the machine
	// transitions from PRESENT to ABSENT. Must be < EnterThreshold.
	// Default: 0.05.
	ExitThreshold float64 `yaml:"exit_threshold"`

	// DwellBeforeGone is how long the machine must remain continuously in
	// ABSENT state before emitting an EventGone. Default: 60s.
	DwellBeforeGone time.Duration `yaml:"dwell_before_gone"`

	// RateLimit is the minimum interval between successive EventGone
	// emissions. PRESENT and ABSENT are never rate-limited. Default: 5m.
	RateLimit time.Duration `yaml:"rate_limit"`

	// PreRollRequired, if > 0, is the minimum number of consecutive samples
	// whose calibrated presence meets EnterThreshold before the hysteresis
	// crossing counts as PRESENT. Zero disables pre-roll (default).
	PreRollRequired int `yaml:"pre_roll_required"`
}

// DefaultConfig returns a Config with the field values that were proven in
// the motorcycle notifier (ioZEMAAlpha=0.05, hysteresis
// band 0.05–0.25, 60s dwell, 5m rate-limit).
func DefaultConfig() Config {
	return Config{
		EMAAlpha:        0.05,
		EnterThreshold:  0.25,
		ExitThreshold:   0.05,
		DwellBeforeGone: 60 * time.Second,
		RateLimit:       5 * time.Minute,
		PreRollRequired: 0,
	}
}

// Validate returns a non-nil error if the config is self-contradictory or
// out of range. Call before constructing a Machine.
func (c Config) Validate() error {
	if !finite(c.EMAAlpha) || c.EMAAlpha <= 0 || c.EMAAlpha > 1 {
		return fmt.Errorf("dwellfsm: EMAAlpha must be in (0,1], got %g", c.EMAAlpha)
	}
	if c.EMATimeConstant < 0 {
		return fmt.Errorf("dwellfsm: EMATimeConstant must be >= 0, got %v", c.EMATimeConstant)
	}
	if !finite(c.EnterThreshold) || c.EnterThreshold < 0 || c.EnterThreshold > 1 {
		return fmt.Errorf("dwellfsm: EnterThreshold must be finite and in [0,1], got %g", c.EnterThreshold)
	}
	if !finite(c.ExitThreshold) || c.ExitThreshold < 0 || c.ExitThreshold > 1 {
		return fmt.Errorf("dwellfsm: ExitThreshold must be finite and in [0,1], got %g", c.ExitThreshold)
	}
	if c.ExitThreshold >= c.EnterThreshold {
		return fmt.Errorf("dwellfsm: ExitThreshold (%g) must be < EnterThreshold (%g)",
			c.ExitThreshold, c.EnterThreshold)
	}
	if c.DwellBeforeGone < 0 {
		return fmt.Errorf("dwellfsm: DwellBeforeGone must be >= 0, got %v", c.DwellBeforeGone)
	}
	if c.RateLimit < 0 {
		return fmt.Errorf("dwellfsm: RateLimit must be >= 0, got %v", c.RateLimit)
	}
	if c.PreRollRequired < 0 {
		return fmt.Errorf("dwellfsm: PreRollRequired must be >= 0, got %d", c.PreRollRequired)
	}
	return nil
}

func finite(v float64) bool {
	return !math.IsNaN(v) && !math.IsInf(v, 0)
}

// ConfigFromYAML parses a YAML document into a Config, starting from
// DefaultConfig() so unset keys inherit defaults.
func ConfigFromYAML(data []byte) (Config, error) {
	c := DefaultConfig()
	if err := yaml.Unmarshal(data, &c); err != nil {
		return Config{}, fmt.Errorf("dwellfsm: YAML parse: %w", err)
	}
	return c, c.Validate()
}
