package dwellfsm

import (
	"encoding/json"
	"fmt"
	"time"
)

// AsymmetricEMAConfig holds the tuning parameters for an asymmetric EMA
// smoother: one alpha for rising samples (attack) and one for falling
// samples (release).
//
// Both alphas must be in (0,1]. There is no ordering constraint between
// them: AttackAlpha > ReleaseAlpha gives the classic presence-detection
// shape (react to arrivals quickly, decay toward absence slowly — the
// standard VAD gating asymmetry), while AttackAlpha < ReleaseAlpha inverts
// it (slow to confirm presence, quick to confirm absence).
//
// Reasonable starting values for a [0,1] presence indicator at ~20 fps:
//
//	AttackAlpha  = 0.30  (rise: ~7 frames / 0.35 s to cover 90% of a step up)
//	ReleaseAlpha = 0.02  (fall: ~114 frames / 5.7 s to shed 90% of a step down)
//
// Raise AttackAlpha toward 1 for near-instant PRESENT edges; lower
// ReleaseAlpha to make exits linger longer before the FSM sees ABSENT.
//
// Time-aware mode (per-direction time constants, the analogue of
// Config.EMATimeConstant) is deliberately deferred: it would need two taus
// plus a math.Exp on the hot path, and no variable-framerate consumer has
// asked for it yet. Until then the fixed alphas assume a roughly constant
// sample rate — same caveat as HoltSmoother.
type AsymmetricEMAConfig struct {
	AttackAlpha  float64 // alpha applied when sample > current value, in (0,1]
	ReleaseAlpha float64 // alpha applied when sample <= current value, in (0,1]
}

// DefaultAsymmetricEMAConfig returns a starting configuration for a [0,1]
// presence-detection indicator at roughly 15–30 fps: fast attack (quick
// PRESENT), slow release (lingering exit).
func DefaultAsymmetricEMAConfig() AsymmetricEMAConfig {
	return AsymmetricEMAConfig{AttackAlpha: 0.30, ReleaseAlpha: 0.02}
}

// validAlpha reports whether a is a usable smoothing factor: in (0,1].
// The positive-form comparison intentionally rejects NaN (every comparison
// with NaN is false, so NaN never satisfies a > 0).
func validAlpha(a float64) bool {
	return a > 0 && a <= 1
}

// Validate returns a non-nil error if either alpha is outside (0,1] or NaN.
func (c AsymmetricEMAConfig) Validate() error {
	if !validAlpha(c.AttackAlpha) {
		return fmt.Errorf("dwellfsm: AsymmetricEMAConfig.AttackAlpha must be in (0,1], got %g", c.AttackAlpha)
	}
	if !validAlpha(c.ReleaseAlpha) {
		return fmt.Errorf("dwellfsm: AsymmetricEMAConfig.ReleaseAlpha must be in (0,1], got %g", c.ReleaseAlpha)
	}
	return nil
}

// AsymmetricEMASmoother implements Smoother as an exponential moving average
// whose alpha depends on the direction of the update:
//
//	sample > value  →  value = (1-AttackAlpha)*value  + AttackAlpha*sample
//	sample <= value →  value = (1-ReleaseAlpha)*value + ReleaseAlpha*sample
//
// With AttackAlpha == ReleaseAlpha this is numerically identical to the
// plain fixed-alpha EMA (same arithmetic expression, bit-for-bit).
//
// When to use it vs the neighbours:
//
//   - vs plain EMA: a single alpha forces one trade-off — fast enough to
//     catch a person stepping into a doorway cam means noisy enough to
//     flicker on exits. The asymmetric split decouples the two: quick
//     entries (fast attack) AND lingering exits (slow release) at EMA cost.
//   - vs Kalman: Kalman adapts trust to *noise*, symmetrically. It will not
//     give you a directional bias. Use Kalman when the problem is uneven
//     measurement quality; use AsymmetricEMA when the problem is that
//     appearance and disappearance deserve different reaction speeds
//     (fast-moving objects, walk-through zones).
//   - vs Holt: Holt tracks sustained trends. It reduces lag in both
//     directions equally and can overshoot on reversals. AsymmetricEMA
//     never overshoots (it is a convex blend) and its lag is a deliberate,
//     per-direction choice.
//
// Time is accepted by UpdateAt to satisfy the Smoother interface but is not
// used internally; see AsymmetricEMAConfig for why time-aware mode is
// deferred. Not safe for concurrent use; the Machine serialises all access.
type AsymmetricEMASmoother struct {
	cfg    AsymmetricEMAConfig
	value  float64
	seeded bool
}

// NewAsymmetricEMA returns an AsymmetricEMASmoother with the given config,
// or an error if the config fails Validate. Unlike NewKalman/NewHolt this
// constructor returns an error: a silently-clamped alpha would invert the
// attack/release relationship the caller asked for, which is exactly the
// bug class validation exists to catch.
func NewAsymmetricEMA(cfg AsymmetricEMAConfig) (*AsymmetricEMASmoother, error) {
	if err := cfg.Validate(); err != nil {
		return nil, err
	}
	return &AsymmetricEMASmoother{cfg: cfg}, nil
}

// UpdateAt adds one sample (t is accepted for interface compatibility but
// unused) and returns the new smoothed value. On the first call the
// smoother seeds itself to the raw sample.
func (a *AsymmetricEMASmoother) UpdateAt(sample float64, _ time.Time) float64 {
	if !a.seeded {
		a.value = sample
		a.seeded = true
		return a.value
	}
	alpha := a.cfg.ReleaseAlpha
	if sample > a.value {
		alpha = a.cfg.AttackAlpha
	}
	// Shared with EMA.Update via emaStep so the equal-alphas bit-for-bit
	// equivalence holds on every architecture (FMA fusion).
	a.value = emaStep(a.value, sample, alpha)
	return a.value
}

// Value returns the current smoothed value without adding a new sample.
func (a *AsymmetricEMASmoother) Value() float64 {
	return a.value
}

// Reset returns the smoother to its post-construction (un-seeded) state.
func (a *AsymmetricEMASmoother) Reset() {
	a.value = 0
	a.seeded = false
}

// asymmetricEMAState is the JSON representation of AsymmetricEMASmoother's
// runtime state. Config fields (AttackAlpha, ReleaseAlpha) are owned by the
// caller and not persisted here.
type asymmetricEMAState struct {
	Value  float64 `json:"value"`
	Seeded bool    `json:"seeded"`
}

// MarshalState implements StatefulSmoother.
func (a *AsymmetricEMASmoother) MarshalState() ([]byte, error) {
	s := asymmetricEMAState{
		Value:  a.value,
		Seeded: a.seeded,
	}
	b, err := json.Marshal(s)
	if err != nil {
		return nil, fmt.Errorf("dwellfsm: AsymmetricEMASmoother.MarshalState: %w", err)
	}
	return b, nil
}

// UnmarshalState implements StatefulSmoother.
func (a *AsymmetricEMASmoother) UnmarshalState(b []byte) error {
	if len(b) == 0 {
		return nil
	}
	var s asymmetricEMAState
	if err := json.Unmarshal(b, &s); err != nil {
		return fmt.Errorf("dwellfsm: AsymmetricEMASmoother.UnmarshalState: %w", err)
	}
	a.value = s.Value
	a.seeded = s.Seeded
	return nil
}

// Compile-time interface assertions.
var (
	_ Smoother         = (*AsymmetricEMASmoother)(nil)
	_ StatefulSmoother = (*AsymmetricEMASmoother)(nil)
)
