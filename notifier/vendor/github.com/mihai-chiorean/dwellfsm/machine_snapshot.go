package dwellfsm

import (
	"errors"
	"fmt"
	"math"
	"time"
)

// MachineSnapshot is the durable state of an embedded single Machine. Stream
// contains the same StreamSnapshot used by Runtime and StateStore; Sequence is
// kept beside it because a Machine configured with WithStreamID owns its event
// counter directly rather than through Runtime stream state.
//
// Snapshot, ValidateSnapshot, and RestoreSnapshot follow Machine's sequential-
// use contract: call them from the same goroutine that owns Update. Machine
// remains intentionally lock-free.
type MachineSnapshot struct {
	Stream   StreamSnapshot `json:"stream"`
	Sequence uint64         `json:"sequence"`
}

// Snapshot captures the full Machine state without dispatching an event.
// savedAt is supplied by the caller so deterministic evaluators and production
// checkpoints can use the same clock; zero falls back to the Machine TimeSource.
func (m *Machine) Snapshot(savedAt time.Time) (snapshot MachineSnapshot, err error) {
	if m == nil {
		return MachineSnapshot{}, errors.New("dwellfsm: snapshot nil Machine")
	}
	defer func() {
		if rv := recover(); rv != nil {
			snapshot = MachineSnapshot{}
			err = fmt.Errorf("dwellfsm: snapshot component panic: %v", rv)
		}
	}()
	if savedAt.IsZero() {
		savedAt = m.now()
	}
	stream, marshalErrs := snapshotMachineState(m, m.streamID, "", savedAt.UTC())
	if marshalErrs.smoother != nil {
		return MachineSnapshot{}, fmt.Errorf("dwellfsm: snapshot smoother: %w", marshalErrs.smoother)
	}
	if marshalErrs.estimator != nil {
		return MachineSnapshot{}, fmt.Errorf("dwellfsm: snapshot estimator: %w", marshalErrs.estimator)
	}
	stream.Sequence = m.seq
	return MachineSnapshot{Stream: stream, Sequence: m.seq}, nil
}

// ValidateSnapshot checks whether snapshot can be applied to m without
// mutating the Machine. Config, sink, TimeSource, and StreamID are owned by the
// receiving Machine and are never taken from the snapshot.
func (m *Machine) ValidateSnapshot(snapshot MachineSnapshot) error {
	if m == nil {
		return errors.New("dwellfsm: restore nil Machine")
	}
	if err := validateStreamSnapshot(snapshot.Stream, m.streamID); err != nil {
		return err
	}
	if snapshot.Sequence != 0 && snapshot.Stream.Sequence != 0 && snapshot.Sequence != snapshot.Stream.Sequence {
		return fmt.Errorf("dwellfsm: snapshot sequence mismatch: outer=%d stream=%d", snapshot.Sequence, snapshot.Stream.Sequence)
	}
	return nil
}

// validateStreamSnapshot validates the state shared by embedded Machines and
// Runtime-managed Machines. Runtime Machines intentionally have a zero internal
// streamID (the Runtime stamps identity outside Machine), so their expected ID
// must be supplied explicitly instead of calling Machine.ValidateSnapshot.
func validateStreamSnapshot(snapshot StreamSnapshot, expectedID StreamID) error {
	if snapshot.Version < 0 || snapshot.Version > 2 {
		return fmt.Errorf("dwellfsm: unsupported snapshot version %d", snapshot.Version)
	}
	if snapshot.State != StateAbsent && snapshot.State != StatePresent {
		return fmt.Errorf("dwellfsm: unsupported snapshot state %d", snapshot.State)
	}
	if math.IsNaN(snapshot.EMAValue) || math.IsInf(snapshot.EMAValue, 0) {
		return fmt.Errorf("dwellfsm: snapshot EMA value must be finite, got %v", snapshot.EMAValue)
	}
	if snapshot.PreRollCount < 0 {
		return fmt.Errorf("dwellfsm: snapshot pre-roll count must be >= 0, got %d", snapshot.PreRollCount)
	}
	if err := validateObservationSnapshot(snapshot); err != nil {
		return err
	}
	if !snapshot.StreamID.IsZero() && snapshot.StreamID != expectedID {
		return fmt.Errorf("dwellfsm: snapshot stream %s does not match machine %s", snapshot.StreamID, expectedID)
	}
	return nil
}

func validateObservationSnapshot(snapshot StreamSnapshot) error {
	hasV2State := !snapshot.EvidenceAt.IsZero() || !snapshot.LastKnownEvidenceAt.IsZero() || !snapshot.UnknownSince.IsZero() ||
		snapshot.UnknownCount != 0 || snapshot.KnownRecoveryCount != 0 ||
		snapshot.InvalidValidityCount != 0 || snapshot.OutOfOrderUnknownCount != 0 ||
		snapshot.Evidence != EvidenceUnseen || snapshot.HasKnownEvidence
	if snapshot.Version < 2 {
		if hasV2State {
			return errors.New("dwellfsm: snapshot v2 observation state requires version 2")
		}
		return nil
	}

	if snapshot.Evidence != EvidenceUnseen && snapshot.Evidence != EvidenceKnown && snapshot.Evidence != EvidenceUnknown {
		return fmt.Errorf("dwellfsm: unsupported snapshot evidence status %d", snapshot.Evidence)
	}
	if snapshot.UnknownCount == 0 {
		return errors.New("dwellfsm: snapshot v2 requires an accepted unknown observation")
	}
	if snapshot.KnownRecoveryCount > snapshot.UnknownCount {
		return errors.New("dwellfsm: snapshot known recovery count exceeds unknown count")
	}
	if snapshot.OutOfOrderUnknownCount > snapshot.OutOfOrderSampleCount {
		return errors.New("dwellfsm: snapshot out-of-order unknown count exceeds total out-of-order count")
	}
	if snapshot.Evidence == EvidenceUnseen {
		return errors.New("dwellfsm: snapshot v2 requires accepted observation state")
	}
	if snapshot.Evidence == EvidenceUnknown {
		if snapshot.UnknownCount == 0 {
			return errors.New("dwellfsm: unknown snapshot has zero unknown count")
		}
	} else if !snapshot.UnknownSince.IsZero() {
		return errors.New("dwellfsm: known snapshot has an open unknown interval")
	}
	if snapshot.Evidence == EvidenceKnown && !snapshot.HasKnownEvidence {
		return errors.New("dwellfsm: known snapshot has no known evidence")
	}
	if !snapshot.HasKnownEvidence && !snapshot.LastKnownEvidenceAt.IsZero() {
		return errors.New("dwellfsm: snapshot has a known-evidence timestamp without known evidence")
	}
	if !snapshot.EvidenceAt.IsZero() && !snapshot.LastSampleAt.IsZero() && snapshot.EvidenceAt.After(snapshot.LastSampleAt) {
		return errors.New("dwellfsm: snapshot evidence time is after observation time")
	}
	if !snapshot.LastKnownEvidenceAt.IsZero() && !snapshot.EvidenceAt.IsZero() && snapshot.LastKnownEvidenceAt.After(snapshot.EvidenceAt) {
		return errors.New("dwellfsm: snapshot last known evidence time is after evidence time")
	}
	if snapshot.Evidence == EvidenceKnown && snapshot.LastKnownEvidenceAt != snapshot.EvidenceAt {
		return errors.New("dwellfsm: known snapshot component and evidence clocks differ")
	}
	if !snapshot.UnknownSince.IsZero() && !snapshot.LastSampleAt.IsZero() && snapshot.UnknownSince.After(snapshot.LastSampleAt) {
		return errors.New("dwellfsm: snapshot unknown interval begins after observation time")
	}
	if !snapshot.AbsentSince.IsZero() && !snapshot.EvidenceAt.IsZero() && snapshot.AbsentSince.After(snapshot.EvidenceAt) {
		return errors.New("dwellfsm: snapshot absence evidence begins after evidence time")
	}
	return nil
}

// RestoreSnapshot applies a snapshot produced by Snapshot to a freshly
// constructed Machine. It validates the version, state, and non-zero stream
// identity before mutation. Config, sink, TimeSource, and StreamID remain those
// of the receiving Machine.
func (m *Machine) RestoreSnapshot(snapshot MachineSnapshot) error {
	if err := m.ValidateSnapshot(snapshot); err != nil {
		return err
	}
	if err := restoreMachineState(m, &snapshot.Stream); err != nil {
		return err
	}
	m.seq = snapshot.Sequence
	if m.seq == 0 {
		m.seq = snapshot.Stream.Sequence
	}
	return nil
}

type snapshotMarshalErrors struct {
	smoother  error
	estimator error
}

// snapshotMachineState is shared by the embedded Machine API and Runtime's
// StateStore path so consumers do not need to reimplement private EMA, dwell,
// rate-limit, adapter, smoother, or estimator state.
func snapshotMachineState(m *Machine, id StreamID, lastEventID string, savedAt time.Time) (StreamSnapshot, snapshotMarshalErrors) {
	version := 1
	if m.unknownCount != 0 {
		version = 2
	}
	snap := StreamSnapshot{
		StreamID:    id,
		EMAValue:    m.EMAValue(),
		State:       m.State(),
		LastEventID: lastEventID,
		SavedAt:     savedAt.UTC(),
		Version:     version,

		GoneSent:              m.goneSent,
		PreRollCount:          m.preRollCount,
		LastSampleAt:          m.lastSampleAt,
		NaNInfSampleCount:     m.droppedNaNInf,
		OutOfOrderSampleCount: m.droppedOutOrder,
		ComponentFaultCount:   m.componentFaults,
		LastFiredAt:           m.lastFiredAt,
	}
	if version == 2 {
		snap.EvidenceAt = m.evidenceAt
		snap.LastKnownEvidenceAt = m.lastKnownEvidenceAt
		snap.UnknownSince = m.unknownSince
		snap.UnknownCount = m.unknownCount
		snap.KnownRecoveryCount = m.knownRecoveryCount
		snap.InvalidValidityCount = m.invalidValidityCount
		snap.OutOfOrderUnknownCount = m.outOfOrderUnknownCount
		snap.Evidence = m.evidenceStatus
		snap.HasKnownEvidence = m.hasKnownEvidence
	}
	if m.absentSinceSet {
		snap.AbsentSince = m.absentSince
	}
	if sa, ok := m.thresholdAdapter.(StatefulAdapter); ok {
		snap.AdapterState = sa.MarshalState()
	}
	var marshalErrs snapshotMarshalErrors
	if m.smoother != nil {
		if sm, ok := m.smoother.(StatefulSmoother); ok {
			snap.SmootherState, marshalErrs.smoother = sm.MarshalState()
		}
	}
	if se, ok := m.estimator.(StatefulEstimator); ok {
		snap.EstimatorState, marshalErrs.estimator = se.MarshalState()
	}
	return snap, marshalErrs
}
