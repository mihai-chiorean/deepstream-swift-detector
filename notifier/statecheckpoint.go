package main

import (
	"context"
	"errors"
	"fmt"
	"log/slog"
	"sync"
	"sync/atomic"
	"time"

	"github.com/mihai-chiorean/dwellfsm"
	"github.com/mihai-chiorean/swift-edge-vision/notifier/interaction"
	"github.com/mihai-chiorean/swift-edge-vision/notifier/restartcheckpoint"
	"github.com/mihai-chiorean/swift-edge-vision/notifier/restartstate"
	"github.com/mihai-chiorean/swift-edge-vision/notifier/temporal"
)

const (
	defaultStateCheckpointPath     = "/data/notifier/state-v1.json"
	defaultStateCheckpointInterval = restartcheckpoint.DefaultInterval
	defaultStateCheckpointMaxAge   = restartcheckpoint.DefaultMaxAge
	// stateCheckpointCoalesceWindow is the leading-edge
	// coalescing: the first transition's frame boundary captures immediately;
	// transitions inside the window after that capture fold into one follow-up
	// capture at the first boundary past it. It is a capture-scheduling knob,
	// not a semantic input, so it is deliberately NOT part of
	// ProductionConfigSHA256.
	stateCheckpointCoalesceWindow = time.Second
)

var errCheckpointNotReady = errors.New("checkpoint state is not backed by a current valid frame")

type notifierStateCheckpoint = restartstate.Snapshot

// checkpointWriteTrigger carries the dirty flag from the
// transition sites to the frame-boundary capture. The machine sinks fire with
// scene.spatialMu held across the whole frame and the person-alert timer fires
// on its own goroutine, so transition sites do only constant-time atomic stores
// — never capture, marshal, or disk I/O. A synchronous save from a sink would
// deadlock: checkpoint capture reacquires spatialMu.
type checkpointWriteTrigger struct {
	dirty   atomic.Bool
	pending *atomic.Int64
}

func newCheckpointWriteTrigger(disabled bool, metrics *notifierMetrics) *checkpointWriteTrigger {
	if disabled {
		return nil
	}
	trigger := &checkpointWriteTrigger{}
	if metrics != nil {
		trigger.pending = &metrics.checkpointWritePending
	}
	return trigger
}

// MarkDirty records that semantic state changed since the last capture. Safe
// from any goroutine, with any lock held; nil-safe so tests and disabled
// checkpointing need no guards at the call sites.
func (t *checkpointWriteTrigger) MarkDirty() {
	if t != nil {
		t.dirty.Store(true)
		if t.pending != nil {
			t.pending.Store(1)
		}
	}
}

// pendingCheckpointWrite is one memory-only boundary capture awaiting its
// durable write on the checkpoint writer goroutine. The slot is latest-wins:
// a newer capture supersedes an unwritten older one.
type pendingCheckpointWrite struct {
	state      notifierStateCheckpoint
	binding    restartcheckpoint.Binding
	savedAt    time.Time
	generation uint64
	capturedAt time.Time
}

type stateCheckpointManager struct {
	log                *slog.Logger
	path               string
	interval           time.Duration
	maxAge             time.Duration
	zones              *atomic.Pointer[loadedZones]
	bike               *dwellfsm.Machine
	person             *dwellfsm.Machine
	personAlert        *personAtBikeAlerter
	interaction        *interactionAlerter
	observationRuntime *motorcycleObservationRuntime
	scene              *sceneGate
	feed               *feedWatcher
	metrics            *notifierMetrics
	now                func() time.Time
	ioMu               sync.Mutex
	generation         atomic.Uint64
	configSHA256       string
	// afterCaptureHook is a deterministic test seam for invalidation races.
	afterCaptureHook func()

	// Transition-triggered saver. trigger is the dirty
	// flag set by sinks/timers; onFrameBoundary consumes it after spatialMu is
	// released, performs the memory-only capture, and hands the durable write
	// to the writer goroutine through the latest-wins pending slot.
	trigger        *checkpointWriteTrigger
	coalesceWindow time.Duration
	// The ingest path has one owner (SSE or MQTT, never both), so retaining a
	// time.Time here is race-free and preserves Go's monotonic clock component.
	// The generation prevents a continuity break from inheriting the old
	// generation's coalescing window.
	lastBoundaryCapture    time.Time
	lastBoundaryGeneration uint64
	pendingMu              sync.Mutex
	pendingWrite           *pendingCheckpointWrite
	writeSignal            chan struct{}
	// lastWriteCapture (guarded by ioMu) is the capture instant of the newest
	// durable write. It prevents a select-ordering race from replacing a
	// fresher periodic save with an older still-pending boundary capture.
	lastWriteCapture time.Time
}

func newStateCheckpointManager(
	log *slog.Logger,
	cfg config,
	zones *atomic.Pointer[loadedZones],
	bike, person *dwellfsm.Machine,
	personAlert *personAtBikeAlerter,
	interactionAlert *interactionAlerter,
	observationRuntime *motorcycleObservationRuntime,
	scene *sceneGate,
	feed *feedWatcher,
	metrics *notifierMetrics,
	trigger *checkpointWriteTrigger,
	now func() time.Time,
) *stateCheckpointManager {
	if cfg.StateCheckpointDisabled {
		return nil
	}
	if now == nil {
		now = time.Now
	}
	runtimeSemantics := temporal.RuntimeSemantics{
		ConfidenceMin: cfg.ConfidenceMin, FeedDownAfter: cfg.FeedDownAfter,
		CheckpointInterval: cfg.StateCheckpointInterval, CheckpointMaxAge: cfg.StateCheckpointMaxAge,
	}
	// Shadow remains checkpoint-compatible with today's authoritative legacy
	// machine. Active binds the selected policy and exact classifier tuning so a
	// one-switch rollback rejects snapshot-v2 state and cold-rebaselines.
	if observationRuntime != nil && observationRuntime.mode == motorcycleObservationModeActive {
		runtimeSemantics.MotorcycleObservationMode = motorcycleObservationModeActive
		runtimeSemantics.BikeAbsencePolicy = motorcycleObservationPolicy
		runtimeSemantics.ObservationClassifierSHA256 = observationRuntime.configSHA
	}
	manager := &stateCheckpointManager{
		log: log, path: cfg.StateCheckpointPath, interval: cfg.StateCheckpointInterval,
		maxAge: cfg.StateCheckpointMaxAge, zones: zones, bike: bike, person: person,
		personAlert: personAlert, interaction: interactionAlert, observationRuntime: observationRuntime, scene: scene,
		feed: feed, metrics: metrics, now: now,
		trigger: trigger, coalesceWindow: stateCheckpointCoalesceWindow,
		writeSignal:  make(chan struct{}, 1),
		configSHA256: temporal.ProductionConfigSHA256For(runtimeSemantics),
	}
	scene.checkpointInvalidator = manager.invalidate
	scene.checkpointAdmission = manager.observeCheckpointAdmission
	if feed != nil {
		feed.checkpointInvalidator = manager.invalidate
	}
	return manager
}

func (m *stateCheckpointManager) binding(z *loadedZones) restartcheckpoint.Binding {
	return restartcheckpoint.Binding{
		ConfigSHA256: m.configSHA256, ZoneSpecSHA256: z.contentHash,
	}
}

func (m *stateCheckpointManager) capture(now time.Time) (notifierStateCheckpoint, restartcheckpoint.Binding, time.Time, uint64, error) {
	if m == nil || m.scene == nil {
		return notifierStateCheckpoint{}, restartcheckpoint.Binding{}, time.Time{}, 0, errors.New("state checkpoint manager is disabled")
	}
	m.scene.spatialMu.Lock()
	defer m.scene.spatialMu.Unlock()
	// Read the continuity token before any health check or state snapshot. A
	// feed-down invalidation may run without spatialMu; commit revalidates this
	// exact token after acquiring ioMu.
	generation := m.generation.Load()
	if m.scene.frozen.Load() || m.scene.restoreAdmission.Pending() {
		return notifierStateCheckpoint{}, restartcheckpoint.Binding{}, time.Time{}, 0, errCheckpointNotReady
	}
	savedAt := now
	if m.feed != nil {
		var ok bool
		savedAt, ok = m.feed.checkpointTime(now)
		if !ok {
			return notifierStateCheckpoint{}, restartcheckpoint.Binding{}, time.Time{}, 0, errCheckpointNotReady
		}
	}
	z := m.zones.Load()
	if z == nil {
		return notifierStateCheckpoint{}, restartcheckpoint.Binding{}, time.Time{}, 0, errors.New("no loaded ZoneSpec")
	}
	bike, err := m.bike.Snapshot(savedAt)
	if err != nil {
		return notifierStateCheckpoint{}, restartcheckpoint.Binding{}, time.Time{}, 0, fmt.Errorf("snapshot bike: %w", err)
	}
	person, err := m.person.Snapshot(savedAt)
	if err != nil {
		return notifierStateCheckpoint{}, restartcheckpoint.Binding{}, time.Time{}, 0, fmt.Errorf("snapshot person: %w", err)
	}
	if m.afterCaptureHook != nil {
		m.afterCaptureHook()
	}
	return notifierStateCheckpoint{
		ZoneSpec: ackForZones(z), Bike: bike, Person: person,
		PersonAlert: m.personAlert.checkpoint(), Interaction: m.interaction.checkpoint(),
		MotorcycleObservation: m.observationRuntime.classifierCheckpoint(),
	}, m.binding(z), savedAt, generation, nil
}

func (m *stateCheckpointManager) saveNow(now time.Time) error {
	state, binding, savedAt, generation, err := m.capture(now)
	if err != nil {
		if !errors.Is(err, errCheckpointNotReady) {
			m.observeSaveFailure()
		}
		return err
	}
	return m.writeDurable(pendingCheckpointWrite{
		state: state, binding: binding, savedAt: savedAt,
		generation: generation, capturedAt: now,
	})
}

// onFrameBoundary runs on the ingest goroutine immediately after
// processSpatialFrame has released scene.spatialMu. When a transition marked
// state dirty it takes the memory-only capture — briefly reacquiring
// spatialMu, which is only safe here, at the frame boundary — and hands the
// durable write + fsync to the checkpoint writer goroutine, keeping disk I/O
// off the SSE/MQTT ingest path entirely.
func (m *stateCheckpointManager) onFrameBoundary() {
	if m == nil || m.trigger == nil || !m.trigger.dirty.Load() {
		return
	}
	now := m.now()
	currentGeneration := m.generation.Load()
	if last := m.lastBoundaryCapture; !last.IsZero() && m.lastBoundaryGeneration == currentGeneration {
		elapsed := now.Sub(last)
		if elapsed >= 0 && elapsed < m.coalesceWindow {
			// Leading-edge coalescing: the first transition captured immediately;
			// transitions inside the window stay marked and fold into ONE
			// follow-up capture at the first boundary past the window.
			return
		}
	}
	if !m.trigger.dirty.CompareAndSwap(true, false) {
		return
	}
	state, binding, savedAt, generation, err := m.capture(now)
	if err != nil {
		// Not capturable at this boundary (frozen scene, pending admission,
		// feed gap). Keep the edge marked so the first healthy boundary
		// retries; when the break was real, the invalidation path has already
		// durably removed the on-disk checkpoint.
		m.trigger.MarkDirty()
		if !errors.Is(err, errCheckpointNotReady) {
			m.observeSaveFailure()
		}
		return
	}
	// Bind the coalescing epoch to the continuity generation. If feed/scene
	// invalidation raced this capture, the next healthy generation must capture
	// immediately rather than inheriting this generation's one-second window.
	m.lastBoundaryGeneration = generation
	m.lastBoundaryCapture = now
	m.pendingMu.Lock()
	m.pendingWrite = &pendingCheckpointWrite{
		state: state, binding: binding, savedAt: savedAt,
		generation: generation, capturedAt: now,
	}
	m.pendingMu.Unlock()
	if m.metrics != nil {
		// Reassert after installing the slot. A prior in-flight write may have
		// cleared the gauge after MarkDirty while this capture was in progress.
		m.metrics.checkpointWritePending.Store(1)
	}
	select {
	case m.writeSignal <- struct{}{}:
	default:
	}
}

// flushPendingWrite makes the newest boundary capture durable. It runs only on
// the checkpoint writer goroutine, serialized with the periodic saver.
func (m *stateCheckpointManager) flushPendingWrite() {
	m.pendingMu.Lock()
	pending := m.pendingWrite
	m.pendingWrite = nil
	m.pendingMu.Unlock()
	if pending == nil {
		return
	}
	err := m.writeDurable(*pending)
	switch {
	case err == nil:
		m.refreshWritePendingMetric()
	case errors.Is(err, errCheckpointNotReady):
		// A newer periodic save or a continuity invalidation made this capture
		// obsolete. Nothing from this capture needs retrying.
		m.refreshWritePendingMetric()
	default:
		// A real encode/write/fsync failure must not shed the semantic write
		// point. Re-mark it so the next healthy frame boundary captures current
		// state and retries; the periodic floor remains an independent fallback.
		m.trigger.MarkDirty()
		m.log.Warn("state_checkpoint_transition_save_failed", "err", err.Error(), "path", m.path)
	}
}

// refreshWritePendingMetric publishes whether semantic checkpoint work remains
// anywhere between dirty marking and durable completion. Clear-before-check is
// deliberate: a concurrent MarkDirty either becomes visible to the checks or
// stores 1 after this method, so it cannot be overwritten by a stale clear.
func (m *stateCheckpointManager) refreshWritePendingMetric() {
	if m == nil || m.metrics == nil {
		return
	}
	m.metrics.checkpointWritePending.Store(0)
	if m.trigger != nil && m.trigger.dirty.Load() {
		m.metrics.checkpointWritePending.Store(1)
		return
	}
	m.pendingMu.Lock()
	hasPending := m.pendingWrite != nil
	m.pendingMu.Unlock()
	if hasPending {
		m.metrics.checkpointWritePending.Store(1)
	}
}

// writeDurable encodes and atomically fsync-replaces the checkpoint for one
// capture, revalidating the continuity generation under ioMu exactly like the
// earlier periodic-only saver, and dropping any capture older than the newest durable
// write (the writer's select can let a periodic save overtake a pending
// boundary capture; the file must never regress).
func (m *stateCheckpointManager) writeDurable(pending pendingCheckpointWrite) error {
	payload, err := restartcheckpoint.Encode(pending.savedAt, pending.binding, pending.state)
	if err != nil {
		m.observeSaveFailure()
		return err
	}
	m.ioMu.Lock()
	defer m.ioMu.Unlock()
	if pending.generation != m.generation.Load() {
		return errCheckpointNotReady
	}
	if !m.lastWriteCapture.IsZero() && !pending.capturedAt.After(m.lastWriteCapture) {
		return errCheckpointNotReady
	}
	if err := restartcheckpoint.SaveAtomic(m.path, payload); err != nil {
		m.observeSaveFailure()
		return err
	}
	m.lastWriteCapture = pending.capturedAt
	m.observeWriteLag(m.now().Sub(pending.capturedAt))
	if m.metrics != nil {
		m.metrics.checkpointSaveSuccess.Add(1)
		m.metrics.checkpointLastSavedNano.Store(pending.capturedAt.UnixNano())
		if m.metrics.checkpointRecovered.Load() != 0 {
			m.metrics.checkpointRecoveryPhase.Store(recoveryPhaseValue(m.interaction.baselineStatus()))
		}
	}
	return nil
}

// observeWriteLag records capture-time → fsync-completion latency. The Stage 4
// write-lag gate reads these: the async completion window must not
// exceed the loss window the old 500 ms cadence already accepted.
func (m *stateCheckpointManager) observeWriteLag(lag time.Duration) {
	if m == nil || m.metrics == nil || lag < 0 {
		return
	}
	m.metrics.checkpointWriteLagNano.Store(int64(lag))
	for {
		current := m.metrics.checkpointWriteLagMaxNano.Load()
		if int64(lag) <= current || m.metrics.checkpointWriteLagMaxNano.CompareAndSwap(current, int64(lag)) {
			return
		}
	}
}

func (m *stateCheckpointManager) invalidate(reason string) {
	if m == nil {
		return
	}
	if m.scene != nil {
		m.scene.rejectPendingCheckpoint()
	}
	m.clearRecoveryMetrics()
	m.ioMu.Lock()
	m.generation.Add(1)
	err := restartcheckpoint.RemoveDurable(m.path)
	m.ioMu.Unlock()
	if err != nil {
		m.observeSaveFailure()
		m.log.Error("state_checkpoint_invalidation_failed", "reason", reason, "err", err.Error(), "path", m.path)
		return
	}
	m.log.Info("state_checkpoint_invalidated", "reason", reason, "path", m.path)
}

func (m *stateCheckpointManager) observeSaveFailure() {
	if m != nil && m.metrics != nil {
		m.metrics.checkpointSaveFailure.Add(1)
	}
}

// restore verifies the complete envelope before mutating any live object. A
// rejection leaves the normal scene-gate startup path in charge: the first
// exact valid frame rebaselines every spatial state machine.
func (m *stateCheckpointManager) restore(now time.Time) error {
	if m == nil {
		return restartcheckpoint.ErrMissing
	}
	z := m.zones.Load()
	if z == nil {
		return errors.New("no loaded ZoneSpec")
	}
	// Upgrade older installations before the read-only load. PrepareParent is
	// the plain startup MkdirAll+Chmod 0700 tighten; an
	// absent checkpoint after successful preparation remains ErrMissing.
	if err := restartcheckpoint.PrepareParent(m.path); err != nil {
		m.observeRestoreError(err)
		return err
	}
	var state notifierStateCheckpoint
	savedAt, err := restartcheckpoint.Load(m.path, m.binding(z), now, m.maxAge, &state)
	if err != nil {
		m.observeRestoreError(err)
		return err
	}
	if state.ZoneSpec != ackForZones(z) {
		err := fmt.Errorf("%w: payload ZoneSpec acknowledgement mismatch", restartcheckpoint.ErrIncompatible)
		m.observeRestoreError(err)
		return err
	}
	if err := state.Validate(savedAt); err != nil {
		err := fmt.Errorf("%w: invalid state: %v", restartcheckpoint.ErrCorrupt, err)
		m.observeRestoreError(err)
		return err
	}
	if err := m.bike.ValidateSnapshot(state.Bike); err != nil {
		m.observeRestoreError(err)
		return fmt.Errorf("validate bike checkpoint: %w", err)
	}
	if err := m.person.ValidateSnapshot(state.Person); err != nil {
		m.observeRestoreError(err)
		return fmt.Errorf("validate person checkpoint: %w", err)
	}
	if err := m.observationRuntime.validatePeerSnapshot(state.Bike); err != nil {
		m.observeRestoreError(err)
		return fmt.Errorf("validate motorcycle comparison checkpoint: %w", err)
	}
	if err := m.observationRuntime.validateClassifierCheckpoint(state.MotorcycleObservation); err != nil {
		m.observeRestoreError(err)
		return fmt.Errorf("validate motorcycle observation checkpoint: %w", err)
	}

	m.scene.spatialMu.Lock()
	defer m.scene.spatialMu.Unlock()
	if err := m.bike.RestoreSnapshot(state.Bike); err != nil {
		return err
	}
	if err := m.person.RestoreSnapshot(state.Person); err != nil {
		return err
	}
	if err := m.observationRuntime.restorePeerSnapshot(state.Bike, state.MotorcycleObservation, now); err != nil {
		return err
	}
	m.personAlert.setBikePresent(m.bike.State() == dwellfsm.StatePresent)
	// Keep the recovered person deadline paused until an exact-valid detector
	// observation for this ZoneSpec has updated every restored temporal input.
	if err := m.personAlert.restoreCheckpoint(state.PersonAlert, false); err != nil {
		return err
	}
	if err := m.interaction.restoreCheckpoint(state.Interaction); err != nil {
		return err
	}
	if err := m.scene.adoptRestoredCheckpointLocked(savedAt, m.maxAge); err != nil {
		m.scene.resetSpatialState()
		err := fmt.Errorf("%w: initialize admission freshness: %v", restartcheckpoint.ErrIncompatible, err)
		m.observeRestoreError(err)
		return err
	}
	if m.metrics != nil {
		m.clearRecoveryMetrics()
		m.metrics.checkpointPending.Store(1)
	}
	return nil
}

func (m *stateCheckpointManager) observeCheckpointAdmission(resolution restartstate.AdmissionResolution) {
	if m == nil || m.metrics == nil {
		return
	}
	m.clearRecoveryMetrics()
	switch resolution.Outcome {
	case restartstate.AdmissionAdmitted:
		m.metrics.checkpointRestoreSuccess.Add(1)
		m.metrics.checkpointRecovered.Store(1)
		m.metrics.checkpointLoadedNano.Store(resolution.SavedAt.UnixNano())
		m.metrics.checkpointRecoveryPhase.Store(recoveryPhaseValue(m.interaction.baselineStatus()))
		m.log.Info("state_checkpoint_admitted", "saved_at", resolution.SavedAt.Format(time.RFC3339Nano))
	case restartstate.AdmissionExpired:
		m.metrics.checkpointRestoreStale.Add(1)
		m.log.Warn("state_checkpoint_admission_rejected", "reason", "expired", "saved_at", resolution.SavedAt.Format(time.RFC3339Nano))
	case restartstate.AdmissionBroken:
		m.metrics.checkpointRestoreRejected.Add(1)
		m.log.Warn("state_checkpoint_admission_rejected", "reason", "continuity_break", "saved_at", resolution.SavedAt.Format(time.RFC3339Nano))
	}
}

func (m *stateCheckpointManager) clearRecoveryMetrics() {
	if m == nil || m.metrics == nil {
		return
	}
	m.metrics.checkpointPending.Store(0)
	m.metrics.checkpointRecovered.Store(0)
	m.metrics.checkpointLoadedNano.Store(0)
	m.metrics.checkpointRecoveryPhase.Store(0)
}

func (m *stateCheckpointManager) observeRestoreError(err error) {
	if m == nil || m.metrics == nil {
		return
	}
	m.clearRecoveryMetrics()
	switch {
	case errors.Is(err, restartcheckpoint.ErrMissing):
		m.metrics.checkpointRestoreMissing.Add(1)
	case errors.Is(err, restartcheckpoint.ErrStale):
		m.metrics.checkpointRestoreStale.Add(1)
	case errors.Is(err, restartcheckpoint.ErrCorrupt):
		m.metrics.checkpointRestoreCorrupt.Add(1)
	default:
		m.metrics.checkpointRestoreIncompatible.Add(1)
	}
}

// run is the checkpoint writer goroutine: the unchanged periodic saver plus
// the durable half of every transition-triggered boundary capture. Both paths
// share writeDurable, so a single goroutine owns all checkpoint disk I/O.
func (m *stateCheckpointManager) run(ctx context.Context) {
	if m == nil {
		return
	}
	ticker := time.NewTicker(m.interval)
	defer ticker.Stop()
	for {
		select {
		case <-ctx.Done():
			return
		case at := <-ticker.C:
			if err := m.saveNow(at); err != nil {
				if !errors.Is(err, errCheckpointNotReady) {
					m.log.Warn("state_checkpoint_save_failed", "err", err.Error(), "path", m.path)
				}
			}
		case <-m.writeSignal:
			m.flushPendingWrite()
		}
	}
}

func recoveryPhaseValue(status interaction.BaselineStatus) int64 {
	switch status {
	case interaction.BaselineBaselining:
		return 1
	case interaction.BaselineKnown:
		return 2
	default:
		return 0
	}
}
