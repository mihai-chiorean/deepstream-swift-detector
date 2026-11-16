package dwellfsm

import (
	"errors"
	"time"
)

// ObservationValidity says whether an Observation contains usable evidence.
// It is deliberately independent of State and Runtime freshness.
type ObservationValidity uint8

const (
	// ObservationKnown means Indicator is valid evidence and should pass
	// through the configured signal pipeline.
	ObservationKnown ObservationValidity = iota
	// ObservationUnknown means the source is active but cannot determine the
	// current truth. Indicator is ignored.
	ObservationUnknown
)

// EvidenceStatus describes the validity of the Machine's current evidence.
// The zero value distinguishes a pristine Machine from known absence.
type EvidenceStatus uint8

const (
	// EvidenceUnseen means no observation has been accepted.
	EvidenceUnseen EvidenceStatus = iota
	// EvidenceKnown means the most recently accepted observation was Known.
	EvidenceKnown
	// EvidenceUnknown means the source is active but its latest observation
	// could not determine truth.
	EvidenceUnknown
)

// AbsencePolicy controls what UNKNOWN does to valid absence evidence that was
// accumulated before the unknown interval. UNKNOWN wall time never counts as
// evidence under either policy.
type AbsencePolicy uint8

const (
	// AbsencePause preserves accumulated known-absence evidence. This is the
	// default and alerts sooner after evidence becomes known again.
	AbsencePause AbsencePolicy = iota
	// AbsenceReset discards accumulated known-absence evidence when UNKNOWN
	// begins. It trades up to one dwell window of latency for robustness to an
	// imperfect upstream validity classifier.
	AbsenceReset
)

var (
	// ErrInvalidAbsencePolicy reports an unsupported construction-time policy.
	ErrInvalidAbsencePolicy = errors.New("dwellfsm: invalid absence policy")
	// ErrInvalidObservationValidity identifies an Observation validity value
	// outside the closed Known/Unknown set. Machine drops and counts such an
	// observation; Runtime submission APIs use this sentinel as an error.
	ErrInvalidObservationValidity = errors.New("dwellfsm: invalid observation validity")
)

// Observation is a timestamped input whose evidence validity is explicit.
// Field order is alignment-optimised; use named-field literals.
type Observation struct {
	// At is wall/observation time. A zero value uses the Machine TimeSource.
	At time.Time
	// Indicator is the raw presence signal in [0,1] for ObservationKnown. It is
	// ignored, including when non-finite, for ObservationUnknown.
	Indicator float64
	// Validity distinguishes usable evidence from an active but unknowable
	// observation. Its zero value is ObservationKnown for compatibility.
	Validity ObservationValidity
}

// MachineStatus is an allocation-free snapshot of the Machine's truth and
// evidence-validity status. It follows Machine's single-owner concurrency
// contract and does not make concurrent access safe.
type MachineStatus struct {
	LastObservationAt      time.Time
	UnknownSince           time.Time
	UnknownCount           uint64
	KnownRecoveryCount     uint64
	InvalidValidityCount   uint64
	OutOfOrderUnknownCount uint64
	State                  State
	Evidence               EvidenceStatus
}

// WithAbsencePolicy selects the immutable UNKNOWN absence policy for a
// Machine. Unsupported values make New fail with ErrInvalidAbsencePolicy.
func WithAbsencePolicy(p AbsencePolicy) MachineOption {
	return func(m *Machine) { m.absencePolicy = p }
}

// Status returns the Machine's current truth and evidence-validity status.
func (m *Machine) Status() MachineStatus {
	return MachineStatus{
		LastObservationAt:      m.lastSampleAt,
		UnknownSince:           m.unknownSince,
		UnknownCount:           m.unknownCount,
		KnownRecoveryCount:     m.knownRecoveryCount,
		InvalidValidityCount:   m.invalidValidityCount,
		OutOfOrderUnknownCount: m.outOfOrderUnknownCount,
		State:                  m.state,
		Evidence:               m.evidenceStatus,
	}
}

// Observe feeds an explicitly valid or unknown observation to the FSM.
// Known observations behave exactly like Update. Unknown observations advance
// input ordering and evidence status but do not update components, pre-roll,
// truth, or lifecycle events; their wall duration is removed from the logical
// evidence clock used by smoothing and absence dwell.
func (m *Machine) Observe(o Observation) {
	_ = m.observe(o)
}

// observe is Observe with an internal acceptance result for Runtime.
func (m *Machine) observe(o Observation) bool {
	switch o.Validity {
	case ObservationKnown:
		return m.update(o.Indicator, o.At)
	case ObservationUnknown:
		return m.observeUnknown(o.At)
	default:
		incrementSaturating(&m.invalidValidityCount)
		return false
	}
}

// ObserveInto is the alloc-free, caller-owned-output counterpart to Observe.
// Unknown and rejected observations return zero events.
func (m *Machine) ObserveInto(o Observation, out *[2]Event) int {
	switch o.Validity {
	case ObservationKnown:
		return m.UpdateInto(Sample{At: o.At, Indicator: o.Indicator}, out)
	case ObservationUnknown:
		m.observeUnknown(o.At)
		return 0
	default:
		incrementSaturating(&m.invalidValidityCount)
		return 0
	}
}

func incrementSaturating(counter *uint64) {
	if *counter != ^uint64(0) {
		*counter = *counter + 1
	}
}
