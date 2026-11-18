package dwellfsm

import (
	"math"
	"time"
)

// EMA is a single-variable exponential moving average.
// It is not safe for concurrent use; the Machine serialises all access.
// Field order is optimised for struct alignment (56 → 24 pointer bytes).
type EMA struct {
	lastTime time.Time // wall time of last accepted sample (for time-aware mode)
	alpha    float64
	tau      time.Duration // time constant; 0 means fixed alpha
	value    float64
	seeded   bool
}

// newEMA returns an EMA with the given smoothing factor. alpha must be in (0,1].
// tau controls time-aware mode: when tau > 0, alpha is recomputed per sample
// as 1 - exp(-dt/tau), making the smoother stable across variable framerates.
// When tau == 0, the fixed alpha is applied uniformly (v0 behavior).
func newEMA(alpha float64, tau time.Duration) EMA {
	return EMA{alpha: alpha, tau: tau}
}

// alphaForDt returns the effective alpha for a given elapsed time.
// When tau == 0, returns the fixed configured alpha.
// When tau > 0, computes alpha = 1 - exp(-dt/tau).
func (e *EMA) alphaForDt(dt time.Duration) float64 {
	if e.tau <= 0 || dt <= 0 {
		return e.alpha
	}
	return 1 - math.Exp(-dt.Seconds()/e.tau.Seconds())
}

// emaStep computes one exponential-moving-average update:
//
//	(1-alpha)*prev + alpha*sample
//
// It is the single shared definition of the EMA recurrence, used by both
// EMA.Update and AsymmetricEMASmoother.UpdateAt. DO NOT inline this
// expression back into the callers or remove the float64 conversions:
//
// The Go spec permits the compiler to fuse a*b + c into a single FMA
// instruction per expression site (it does so on arm64 by default), and two
// textually identical expressions in different functions may be fused
// differently, producing 1-ULP disagreement. That broke the documented
// bit-for-bit equal-alphas equivalence between AsymmetricEMASmoother and the
// plain EMA on linux/arm64. The explicit float64 conversions force
// each product to be rounded to float64, which the spec guarantees prevents
// fusion across the conversion — making the result identical at every call
// site on every architecture (and matching amd64, which does not fuse by
// default, bit-for-bit). The helper still inlines; the conversions, not the
// function boundary, are what carry the guarantee.
func emaStep(prev, sample, alpha float64) float64 {
	return float64((1-alpha)*prev) + float64(alpha*sample)
}

// Update adds one sample and returns the new smoothed value.
// On the first call the EMA is seeded with the raw sample (no warm-up lag).
// t is the wall-clock time of the sample; when zero or in time-unaware mode,
// the configured fixed alpha is used.
func (e *EMA) Update(sample float64, t time.Time) float64 {
	if !e.seeded {
		e.value = sample
		e.seeded = true
		e.lastTime = t
		return e.value
	}
	var a float64
	if e.tau > 0 && !t.IsZero() && !e.lastTime.IsZero() {
		dt := t.Sub(e.lastTime)
		a = e.alphaForDt(dt)
	} else {
		a = e.alpha
	}
	e.value = emaStep(e.value, sample, a)
	e.lastTime = t
	return e.value
}

// Value returns the current smoothed value without adding a new sample.
func (e *EMA) Value() float64 {
	return e.value
}

// Reset clears the EMA to its zero state (un-seeded).
func (e *EMA) Reset() {
	e.value = 0
	e.seeded = false
	e.lastTime = time.Time{}
}
