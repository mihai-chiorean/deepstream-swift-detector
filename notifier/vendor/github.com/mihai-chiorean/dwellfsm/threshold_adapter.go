package dwellfsm

import "time"

// ThresholdAdapter computes the current enter/exit thresholds based on
// observed calibrated presence values. It is consulted on every Machine.Update.
//
// Implementations need not be safe for concurrent use; the Machine serialises
// all access. Thresholds is queried before Observe so a sample never influences
// the threshold used to classify itself.
type ThresholdAdapter interface {
	// Thresholds returns the current (enter, exit) values.
	Thresholds() (enter, exit float64)
	// Observe consumes a calibrated presence value in [0,1] after the
	// thresholds for that sample have already been selected.
	Observe(presence float64, t time.Time)
	// Reset returns to initial state (as if no observations had been made).
	Reset()
}

// WithThresholdAdapter wires a ThresholdAdapter into the Machine.
// When set, Machine.Update calls adapter.Thresholds and then adapter.Observe on
// every accepted sample, replacing cfg.EnterThreshold / cfg.ExitThreshold for
// classification. Observe receives calibrated presence, not the raw sample.
//
// If a is nil, the option is silently ignored and static config thresholds
// continue to be used (no breaking change).
func WithThresholdAdapter(a ThresholdAdapter) MachineOption {
	return func(m *Machine) {
		if a != nil {
			m.thresholdAdapter = a
		}
	}
}
