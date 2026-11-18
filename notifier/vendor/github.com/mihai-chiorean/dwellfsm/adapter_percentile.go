package dwellfsm

import (
	"math"
	"time"
)

// PercentileConfig holds tuning parameters for PercentileAdapter.
type PercentileConfig struct {
	// WindowSize is the maximum number of indicator values retained in the
	// rolling window. Default: 1000.
	WindowSize int
	// WarmupCount is the minimum number of observations before adaptive
	// thresholds are used. Below this count, StaticEnter / StaticExit are
	// returned instead. Default: 100.
	WarmupCount int
	// EnterPercentile is the percentile (0–100) used to compute EnterThreshold.
	// Default: 60.
	EnterPercentile float64
	// ExitPercentile is the percentile (0–100) used to compute ExitThreshold.
	// Default: 20.
	ExitPercentile float64
	// StaticEnter is the fallback EnterThreshold used during warmup.
	StaticEnter float64
	// StaticExit is the fallback ExitThreshold used during warmup.
	StaticExit float64
}

// DefaultPercentileConfig returns a PercentileConfig with defaults that match
// the dwellfsm calibration CLI's recommended starting values.
func DefaultPercentileConfig(staticEnter, staticExit float64) PercentileConfig {
	return PercentileConfig{
		WindowSize:      1000,
		WarmupCount:     100,
		EnterPercentile: 60,
		ExitPercentile:  20,
		StaticEnter:     staticEnter,
		StaticExit:      staticExit,
	}
}

// PercentileAdapter implements ThresholdAdapter using a sliding ring-buffer
// window plus a percentile selection algorithm.
//
// EnterThreshold = p(EnterPercentile) of the window.
// ExitThreshold  = p(ExitPercentile)  of the window.
//
// Percentile computation uses an O(N) quickselect algorithm over a reusable
// scratch buffer. For windows ≤16 it falls back to insertion sort, which is
// faster at small N. Thresholds performs no steady-state heap allocations.
//
// During warmup (fewer than WarmupCount observations) the static config
// thresholds are returned unchanged, preserving identical behaviour to the
// non-adaptive path.
// Field order is optimised for struct alignment (56 → 8 pointer bytes).
type PercentileAdapter struct {
	buf     []float64 // ring buffer, capacity = cfg.WindowSize
	scratch []float64 // reusable quickselect workspace; same capacity as buf
	cfg     PercentileConfig
	head    int  // index of next write slot
	count   int  // observations retained (caps at WindowSize)
	filled  bool // true once the ring has wrapped at least once
}

// NewPercentileAdapter constructs a PercentileAdapter with the given config.
// It panics when the window/warmup, percentile ordering, or static fallback
// thresholds are invalid. Use DefaultPercentileConfig as the safe baseline.
func NewPercentileAdapter(cfg PercentileConfig) *PercentileAdapter {
	if cfg.WindowSize < 1 {
		panic("dwellfsm: PercentileAdapter WindowSize must be >= 1")
	}
	if cfg.WarmupCount < 0 || cfg.WarmupCount > cfg.WindowSize {
		panic("dwellfsm: PercentileAdapter WarmupCount must be in [0, WindowSize]")
	}
	if math.IsNaN(cfg.EnterPercentile) || math.IsInf(cfg.EnterPercentile, 0) ||
		math.IsNaN(cfg.ExitPercentile) || math.IsInf(cfg.ExitPercentile, 0) ||
		cfg.ExitPercentile < 0 || cfg.EnterPercentile > 100 ||
		cfg.ExitPercentile >= cfg.EnterPercentile {
		panic("dwellfsm: PercentileAdapter percentiles must satisfy 0 <= ExitPercentile < EnterPercentile <= 100")
	}
	if !validThresholdPair(cfg.StaticEnter, cfg.StaticExit) {
		panic("dwellfsm: PercentileAdapter static thresholds must satisfy 0 <= StaticExit < StaticEnter <= 1")
	}
	return &PercentileAdapter{
		cfg:     cfg,
		buf:     make([]float64, cfg.WindowSize),
		scratch: make([]float64, cfg.WindowSize),
	}
}

// Observe adds one indicator observation to the ring buffer. t is unused by
// this adapter (stored for interface compatibility only).
func (a *PercentileAdapter) Observe(indicator float64, _ time.Time) {
	a.buf[a.head] = indicator
	a.head++
	if a.head == len(a.buf) {
		a.head = 0
		a.filled = true
	}
	if a.count < a.cfg.WindowSize {
		a.count++
	}
}

// Thresholds returns (enter, exit). Before WarmupCount observations, returns
// the static config values. After warmup, computes percentiles from the window.
func (a *PercentileAdapter) Thresholds() (enter, exit float64) {
	n := a.count
	if n == 0 || n < a.cfg.WarmupCount {
		return a.cfg.StaticEnter, a.cfg.StaticExit
	}

	// Build a working copy of the active window in constructor-owned scratch.
	// quickselect mutates it, so it cannot operate directly on the live ring.
	window := a.scratch[:n]
	if !a.filled {
		copy(window, a.buf[:n])
	} else {
		// Ring is full — copy in order: [head..end] + [0..head).
		copy(window, a.buf[a.head:])
		copy(window[len(a.buf)-a.head:], a.buf[:a.head])
	}

	enter = percentile(window, a.cfg.EnterPercentile)
	exit = percentile(window, a.cfg.ExitPercentile)
	// A constant or quantized window can collapse both percentiles to the same
	// value even when their configured ranks differ. Falling back to the known-
	// valid static band preserves hysteresis and prevents a contradictory
	// PRESENT→ABSENT transition in one sample.
	if !validThresholdPair(enter, exit) {
		return a.cfg.StaticEnter, a.cfg.StaticExit
	}
	return enter, exit
}

// Reset clears the ring buffer and observation count.
func (a *PercentileAdapter) Reset() {
	for i := range a.buf {
		a.buf[i] = 0
	}
	a.head = 0
	a.count = 0
	a.filled = false
}

// Compile-time interface assertion.
var _ ThresholdAdapter = (*PercentileAdapter)(nil)

// percentile returns the p-th percentile (0–100) of data using quickselect.
// data is mutated during selection. For len(data) ≤ 16 insertion sort is used
// instead (faster at small N due to lower overhead).
func percentile(data []float64, p float64) float64 {
	n := len(data)
	if n == 0 {
		return 0
	}
	if n == 1 {
		return data[0]
	}
	// Map percentile to 0-based index.
	rank := p / 100.0 * float64(n-1)
	k := int(rank)
	if k >= n {
		k = n - 1
	}

	if n <= 16 {
		insertionSort(data)
		return data[k]
	}
	quickselect(data, k)
	return data[k]
}

// quickselect partially sorts data so that data[k] is the k-th smallest
// element (0-based). Elements before k are ≤ data[k]; elements after are ≥.
func quickselect(data []float64, k int) {
	lo, hi := 0, len(data)-1
	for lo < hi {
		pivot := data[(lo+hi)/2]
		i, j := lo, hi
		for i <= j {
			for data[i] < pivot {
				i++
			}
			for data[j] > pivot {
				j--
			}
			if i <= j {
				data[i], data[j] = data[j], data[i]
				i++
				j--
			}
		}
		if j < k {
			lo = i
		}
		if i > k {
			hi = j
		}
		if j < k && i > k {
			break
		}
	}
}

// insertionSort sorts data in-place (ascending). Used for small N.
func insertionSort(data []float64) {
	for i := 1; i < len(data); i++ {
		v := data[i]
		j := i
		for j > 0 && data[j-1] > v {
			data[j] = data[j-1]
			j--
		}
		data[j] = v
	}
}
