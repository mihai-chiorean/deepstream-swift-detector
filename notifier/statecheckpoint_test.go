package main

import (
	"bytes"
	"context"
	"errors"
	"os"
	"path/filepath"
	"strconv"
	"strings"
	"sync/atomic"
	"testing"
	"time"

	"github.com/mihai-chiorean/dwellfsm"
	"github.com/mihai-chiorean/deepstream-swift-detector/notifier/eventfeed"
	"github.com/mihai-chiorean/deepstream-swift-detector/notifier/interaction"
	"github.com/mihai-chiorean/deepstream-swift-detector/notifier/restartcheckpoint"
	"github.com/mihai-chiorean/deepstream-swift-detector/notifier/temporal"
)

type checkpointHarness struct {
	zones       *atomic.Pointer[loadedZones]
	hub         *eventfeed.Hub
	bike        *dwellfsm.Machine
	person      *dwellfsm.Machine
	personAlert *personAtBikeAlerter
	interaction *interactionAlerter
	observation *motorcycleObservationRuntime
	scene       *sceneGate
	manager     *stateCheckpointManager
	trigger     *checkpointWriteTrigger
}

func TestCheckpointRuntimeSemanticDefaultsMatchLiveConfig(t *testing.T) {
	got := temporal.DefaultRuntimeSemantics()
	if got.ConfidenceMin != defaultConfidenceMin || got.FeedDownAfter != feedDownDefault ||
		got.CheckpointInterval != defaultStateCheckpointInterval || got.CheckpointMaxAge != defaultStateCheckpointMaxAge {
		t.Fatalf("temporal defaults=%+v do not match live notifier defaults", got)
	}
}

func TestCheckpointWriteTriggerDisabledDoesNotPublishPhantomBacklog(t *testing.T) {
	metrics := &notifierMetrics{}
	if trigger := newCheckpointWriteTrigger(true, metrics); trigger != nil {
		t.Fatal("disabled checkpointing constructed a transition trigger")
	}
	if got := metrics.checkpointWritePending.Load(); got != 0 {
		t.Fatalf("disabled checkpoint write pending=%d, want 0", got)
	}

	trigger := newCheckpointWriteTrigger(false, metrics)
	trigger.MarkDirty()
	if !trigger.dirty.Load() || metrics.checkpointWritePending.Load() != 1 {
		t.Fatalf("enabled trigger dirty=%v pending=%d, want true/1", trigger.dirty.Load(), metrics.checkpointWritePending.Load())
	}
}

func newCheckpointHarness(t *testing.T, path, zoneSHA string, now func() time.Time) *checkpointHarness {
	return newCheckpointHarnessWithConfidence(t, path, zoneSHA, defaultConfidenceMin, now)
}

func newCheckpointHarnessWithConfidence(t *testing.T, path, zoneSHA string, confidence float64, now func() time.Time) *checkpointHarness {
	return newCheckpointHarnessWithMode(t, path, zoneSHA, confidence, motorcycleObservationModeOff, now)
}

func newCheckpointHarnessWithMode(t *testing.T, path, zoneSHA string, confidence float64, mode string, now func() time.Time) *checkpointHarness {
	t.Helper()
	z := &loadedZones{
		schema: zoneSpecSchema, revision: 7, cameraID: "driveway",
		contentHash: zoneSHA,
	}
	zones := &atomic.Pointer[loadedZones]{}
	zones.Store(z)
	hub := eventfeed.NewHub()
	cfg := config{
		StateCheckpointPath: path, StateCheckpointInterval: restartcheckpoint.DefaultInterval,
		StateCheckpointMaxAge: restartcheckpoint.DefaultMaxAge,
		NtfyBaseURL:           "http://127.0.0.1", NtfyTopic: "test",
		FeedDownAfter: 10 * time.Second, ConfidenceMin: confidence,
		MotorcycleObservationMode: mode,
	}
	snooze := newSnoozeState(discardLog(), now)
	metrics := &notifierMetrics{}
	trigger := &checkpointWriteTrigger{pending: &metrics.checkpointWritePending}
	bike, person, personAlert, interactionAlert, observationRuntime, err := buildMachines(discardLog(), cfg, hub, nil, nil, snooze, trigger, nil, metrics)
	if err != nil {
		t.Fatal(err)
	}
	personAlert.now = now
	personAlert.emitter = func(context.Context, dwellfsm.Event) error { return nil }
	scene := newSceneGate(discardLog(), z, bike, person, personAlert, interactionAlert, hub, nil, nil)
	manager := newStateCheckpointManager(discardLog(), cfg, zones, bike, person, personAlert, interactionAlert, observationRuntime, scene, nil, metrics, trigger, now)
	t.Cleanup(func() {
		personAlert.stop()
		interactionAlert.stop()
		snooze.stop()
	})
	return &checkpointHarness{
		zones: zones, hub: hub, bike: bike, person: person, personAlert: personAlert,
		interaction: interactionAlert, observation: observationRuntime,
		scene: scene, manager: manager, trigger: trigger,
	}
}

func TestActiveObservationModeChangesCheckpointBinding(t *testing.T) {
	base := time.Date(2026, 9, 2, 12, 0, 0, 0, time.UTC)
	zoneSHA := strings.Repeat("a", 64)
	off := newCheckpointHarnessWithMode(t, filepath.Join(t.TempDir(), "off.json"), zoneSHA, defaultConfidenceMin, motorcycleObservationModeOff, func() time.Time { return base })
	shadow := newCheckpointHarnessWithMode(t, filepath.Join(t.TempDir(), "shadow.json"), zoneSHA, defaultConfidenceMin, motorcycleObservationModeShadow, func() time.Time { return base })
	active := newCheckpointHarnessWithMode(t, filepath.Join(t.TempDir(), "active.json"), zoneSHA, defaultConfidenceMin, motorcycleObservationModeActive, func() time.Time { return base })
	if off.manager.configSHA256 != shadow.manager.configSHA256 {
		t.Fatal("shadow changed the legacy checkpoint binding")
	}
	if active.manager.configSHA256 == off.manager.configSHA256 {
		t.Fatal("active observation semantics did not change the checkpoint binding")
	}
	if active.observation == nil || active.observation.classifierCheckpoint() == nil {
		t.Fatal("active runtime omitted authoritative classifier checkpoint state")
	}
}

func TestActiveCheckpointRoundTripPreservesClassifierTrustAndRejectsOffRollback(t *testing.T) {
	base := time.Date(2026, 9, 2, 12, 0, 0, 0, time.UTC)
	clock := newFakeClock(base)
	path := filepath.Join(t.TempDir(), "notifier", "state-v1.json")
	zoneSHA := strings.Repeat("b", 64)
	source := newCheckpointHarnessWithMode(t, path, zoneSHA, defaultConfidenceMin, motorcycleObservationModeActive, clock.now)
	z := source.zones.Load()
	source.scene.spatialMu.Lock()
	validity := &sceneValidityWire{Level: "valid", Reason: "registered", ZoneSpec: ackForZones(z), Scale: 1}
	if allowed, _ := source.scene.allowFrame(z, validity, base); !allowed {
		source.scene.spatialMu.Unlock()
		t.Fatal("active checkpoint scene was not admitted")
	}
	inferenceRan := true
	box := trackerEvidenceBBoxWire{X: 10, Y: 10, W: 80, H: 80}
	source.observation.Observe(frame{FrameNum: 1, PtsNs: 1, TrackerEvidence: &trackerEvidenceWire{
		BInferDone: &inferenceRan,
		Objects: []trackerEvidenceObjectWire{{
			TrackID: "7", ClassID: classCoveredMotorcycle, DetectorConfidence: .8,
			TrackerConfidence: .9, DetectedThisFrame: true, TrackerBBox: box, DetectorBBox: &box,
		}},
		ShadowMeta: &trackerShadowMetaWire{Availability: "available"},
	}}, [][2]float64{{0, 0}, {100, 0}, {100, 100}, {0, 100}}, sceneRegistrationTransform{Scale: 1}, 1, base)
	source.scene.spatialMu.Unlock()
	if err := source.manager.saveNow(base); err != nil {
		t.Fatal(err)
	}

	var saved notifierStateCheckpoint
	if _, err := restartcheckpoint.Load(path, source.manager.binding(z), base, restartcheckpoint.DefaultMaxAge, &saved); err != nil {
		t.Fatal(err)
	}
	if saved.MotorcycleObservation == nil || !saved.MotorcycleObservation.HaveTrusted {
		t.Fatalf("active checkpoint classifier=%+v", saved.MotorcycleObservation)
	}

	restored := newCheckpointHarnessWithMode(t, path, zoneSHA, defaultConfidenceMin, motorcycleObservationModeActive, clock.now)
	if err := restored.manager.restore(base); err != nil {
		t.Fatal(err)
	}
	if !restored.observation.classifier.Snapshot().HaveTrusted {
		t.Fatal("active checkpoint restore lost classifier trust")
	}

	off := newCheckpointHarnessWithMode(t, path, zoneSHA, defaultConfidenceMin, motorcycleObservationModeOff, clock.now)
	if err := off.manager.restore(base); !errors.Is(err, restartcheckpoint.ErrIncompatible) {
		t.Fatalf("off rollback admitted active checkpoint: %v", err)
	}
}

func TestStateCheckpointUsesObservationTimeAndCannotRefreshPendingRestore(t *testing.T) {
	base := time.Date(2026, 8, 3, 12, 0, 0, 0, time.UTC)
	clock := newFakeClock(base)
	path := filepath.Join(t.TempDir(), "notifier", "state-v1.json")
	zoneSHA := strings.Repeat("a", 64)
	source := newCheckpointHarness(t, path, zoneSHA, clock.now)
	primeCheckpointHarness(t, source, base)
	feed := newFeedWatcher(discardLog(), config{FeedDownAfter: 10 * time.Second}, source.bike, source.person, nil, nil, nil, clock.now)
	observedAt := base.Add(2 * time.Second)
	feed.onFrameArrival(observedAt)
	source.manager.feed = feed
	if err := source.manager.saveNow(base.Add(3 * time.Second)); err != nil {
		t.Fatal(err)
	}

	var state notifierStateCheckpoint
	loadedAt, err := restartcheckpoint.Load(path, source.manager.binding(source.zones.Load()), base.Add(3*time.Second), restartcheckpoint.DefaultMaxAge, &state)
	if err != nil {
		t.Fatal(err)
	}
	if !loadedAt.Equal(observedAt) {
		t.Fatalf("checkpoint saved_at=%s, want last observation %s", loadedAt, observedAt)
	}

	restored := newCheckpointHarness(t, path, zoneSHA, clock.now)
	if err := restored.manager.restore(base.Add(3 * time.Second)); err != nil {
		t.Fatal(err)
	}
	if err := restored.manager.saveNow(base.Add(4 * time.Second)); !errors.Is(err, errCheckpointNotReady) {
		t.Fatalf("pending restore save err=%v, want not ready", err)
	}
}

func TestStateCheckpointRestoreAutomaticallyPreparesLegacyParentBeforeMissing(t *testing.T) {
	base := time.Date(2026, 8, 3, 12, 0, 0, 0, time.UTC)
	parent := filepath.Join(t.TempDir(), "notifier")
	if err := os.Mkdir(parent, 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.Chmod(parent, 0o755); err != nil {
		t.Fatal(err)
	}
	path := filepath.Join(parent, "state-v1.json")
	h := newCheckpointHarness(t, path, strings.Repeat("a", 64), func() time.Time { return base })
	if !h.scene.frozen.Load() {
		t.Fatal("precondition: startup scene should still be invalid/frozen")
	}
	if err := h.manager.restore(base); !errors.Is(err, restartcheckpoint.ErrMissing) || errors.Is(err, restartcheckpoint.ErrCorrupt) {
		t.Fatalf("restore after automatic parent migration err=%v, want missing only", err)
	}
	info, err := os.Stat(parent)
	if err != nil {
		t.Fatal(err)
	}
	if got := info.Mode().Perm(); got != 0o700 {
		t.Fatalf("automatically prepared parent mode=%#o, want 0700", got)
	}
	if _, err := os.Stat(path); !errors.Is(err, os.ErrNotExist) {
		t.Fatalf("restore preparation created checkpoint target: %v", err)
	}
	metrics := h.manager.metrics
	if metrics.checkpointRestoreMissing.Load() != 1 || metrics.checkpointRestoreCorrupt.Load() != 0 || metrics.checkpointSaveFailure.Load() != 0 {
		t.Fatalf("startup metrics missing=%d corrupt=%d save_failure=%d, want 1/0/0", metrics.checkpointRestoreMissing.Load(), metrics.checkpointRestoreCorrupt.Load(), metrics.checkpointSaveFailure.Load())
	}
}

func TestStateCheckpointIsDurablyInvalidatedAtSceneAndFeedBreaks(t *testing.T) {
	base := time.Date(2026, 8, 3, 12, 0, 0, 0, time.UTC)
	clock := newFakeClock(base)
	zoneSHA := strings.Repeat("a", 64)

	t.Run("scene", func(t *testing.T) {
		path := filepath.Join(t.TempDir(), "notifier", "state-v1.json")
		h := newCheckpointHarness(t, path, zoneSHA, clock.now)
		primeCheckpointHarness(t, h, base)
		if err := h.manager.saveNow(base); err != nil {
			t.Fatal(err)
		}
		z := h.zones.Load()
		h.scene.spatialMu.Lock()
		h.scene.allowFrame(z, &sceneValidityWire{Level: "invalid", Reason: "moved", ZoneSpec: ackForZones(z)}, base.Add(time.Second))
		h.scene.spatialMu.Unlock()
		if _, err := os.Stat(path); !errors.Is(err, os.ErrNotExist) {
			t.Fatalf("checkpoint after scene invalidation err=%v, want not-exist", err)
		}
	})

	t.Run("feed", func(t *testing.T) {
		path := filepath.Join(t.TempDir(), "notifier", "state-v1.json")
		h := newCheckpointHarness(t, path, zoneSHA, clock.now)
		primeCheckpointHarness(t, h, base)
		feed := newFeedWatcher(discardLog(), config{FeedDownAfter: 10 * time.Second}, h.bike, h.person, nil, nil, nil, clock.now)
		feed.checkpointInvalidator = h.manager.invalidate
		h.manager.feed = feed
		feed.onFrameArrival(base)
		if err := h.manager.saveNow(base); err != nil {
			t.Fatal(err)
		}
		feed.connectionDropped(base.Add(time.Second))
		if _, err := os.Stat(path); !errors.Is(err, os.ErrNotExist) {
			t.Fatalf("checkpoint after feed invalidation err=%v, want not-exist", err)
		}
	})
}

func TestFeedInvalidationBetweenSnapshotAndCommitCannotRewriteState(t *testing.T) {
	base := time.Date(2026, 8, 3, 12, 0, 0, 0, time.UTC)
	clock := newFakeClock(base)
	path := filepath.Join(t.TempDir(), "notifier", "state-v1.json")
	h := newCheckpointHarness(t, path, strings.Repeat("a", 64), clock.now)
	primeCheckpointHarness(t, h, base)
	feed := newFeedWatcher(discardLog(), config{FeedDownAfter: 10 * time.Second}, h.bike, h.person, nil, nil, nil, clock.now)
	feed.checkpointInvalidator = h.manager.invalidate
	h.manager.feed = feed
	feed.onFrameArrival(base)
	if err := h.manager.saveNow(base); err != nil {
		t.Fatal(err)
	}

	h.manager.afterCaptureHook = func() {
		h.manager.afterCaptureHook = nil
		feed.connectionDropped(base.Add(time.Second))
	}
	if err := h.manager.saveNow(base.Add(time.Second)); !errors.Is(err, errCheckpointNotReady) {
		t.Fatalf("raced save err=%v, want not ready", err)
	}
	if _, err := os.Stat(path); !errors.Is(err, os.ErrNotExist) {
		t.Fatalf("raced save rewrote invalidated checkpoint: stat err=%v", err)
	}
}

func primeCheckpointHarness(t *testing.T, h *checkpointHarness, base time.Time) {
	t.Helper()
	h.scene.spatialMu.Lock()
	z := h.zones.Load()
	validity := &sceneValidityWire{Level: "valid", Reason: "registered", ZoneSpec: ackForZones(z), Scale: 1}
	if allowed, _ := h.scene.allowFrame(z, validity, base); !allowed {
		h.scene.spatialMu.Unlock()
		t.Fatal("prime scene was not admitted")
	}
	h.bike.Update(.8, base)
	h.interaction.setBikePresent(true)
	h.person.Update(1, base)
	h.scene.spatialMu.Unlock()
	bike := &interaction.Object{
		Class: "covered_motorcycle", Confidence: .9,
		Box: interaction.Rect{X: 100, Y: 100, W: 200, H: 150},
	}
	person := &interaction.Object{
		Class: "person", Confidence: .9,
		Box: interaction.Rect{X: 90, Y: 100, W: 60, H: 170},
	}
	h.interaction.onFrame(interaction.Observation{At: base, Bike: bike})
	h.interaction.onFrame(interaction.Observation{At: base.Add(time.Second), Bike: bike})
	h.interaction.onFrame(interaction.Observation{At: base.Add(2 * time.Second), Bike: bike, Person: person})
	h.interaction.freeze(base.Add(2 * time.Second))
}

func TestStateCheckpointRestoresAndWaitsForExactScene(t *testing.T) {
	base := time.Date(2026, 8, 3, 12, 0, 0, 0, time.UTC)
	clock := newFakeClock(base)
	path := filepath.Join(t.TempDir(), "notifier", "state-v1.json")
	zoneSHA := strings.Repeat("a", 64)
	source := newCheckpointHarness(t, path, zoneSHA, clock.now)
	primeCheckpointHarness(t, source, base)
	savedAt := base.Add(3 * time.Second)
	clock.advance(3 * time.Second)
	if err := source.manager.saveNow(savedAt); err != nil {
		t.Fatal(err)
	}

	restored := newCheckpointHarness(t, path, zoneSHA, clock.now)
	if err := restored.manager.restore(savedAt.Add(time.Second)); err != nil {
		t.Fatal(err)
	}
	if got := restored.manager.metrics.checkpointPending.Load(); got != 1 {
		t.Fatalf("checkpoint pending=%d after decode, want 1", got)
	}
	if got := restored.manager.metrics.checkpointRestoreSuccess.Load(); got != 0 {
		t.Fatalf("restore success=%d before frame admission, want 0", got)
	}
	if restored.bike.State() != dwellfsm.StatePresent || restored.person.State() != dwellfsm.StatePresent {
		t.Fatalf("restored states bike=%v person=%v", restored.bike.State(), restored.person.State())
	}
	if !restored.interaction.engine.CandidateActive() || !restored.scene.restoreAdmission.Pending() {
		t.Fatalf("interaction/scene restore candidate=%v pending=%v", restored.interaction.engine.CandidateActive(), restored.scene.restoreAdmission.Pending())
	}
	restored.personAlert.mu.Lock()
	paused := restored.personAlert.timer == nil && !restored.personAlert.dueAt.IsZero()
	restored.personAlert.mu.Unlock()
	if !paused {
		t.Fatal("restored person timer was not paused behind scene validation")
	}

	z := restored.zones.Load()
	validity := &sceneValidityWire{Level: "valid", Reason: "registered", ZoneSpec: ackForZones(z), Scale: 1}
	if allowed, _ := restored.scene.allowFrame(z, validity, savedAt.Add(time.Second)); !allowed {
		t.Fatal("exact valid scene did not admit restored state")
	}
	if !restored.scene.restoreAdmission.Pending() {
		t.Fatal("scene acknowledgement resumed checkpoint before current state update")
	}
	restored.bike.Update(.8, savedAt.Add(time.Second))
	restored.interaction.setBikePresent(true)
	restored.person.Update(1, savedAt.Add(time.Second))
	restored.scene.admitRestoredCheckpointAfterFrame(true, savedAt.Add(time.Second))
	if restored.bike.State() != dwellfsm.StatePresent || restored.scene.restoreAdmission.Pending() {
		t.Fatal("first exact-valid scene rebaselined or retained pending flag")
	}
	if got := restored.manager.metrics.checkpointPending.Load(); got != 0 {
		t.Fatalf("checkpoint pending=%d after admission, want 0", got)
	}
	if got := restored.manager.metrics.checkpointRecovered.Load(); got != 1 {
		t.Fatalf("checkpoint recovered=%d after admission, want 1", got)
	}
	if got := restored.manager.metrics.checkpointRestoreSuccess.Load(); got != 1 {
		t.Fatalf("restore success=%d after admission, want 1", got)
	}
	restored.manager.invalidate("test_post_admission_continuity_break")
	if metrics := restored.manager.metrics; metrics.checkpointPending.Load() != 0 || metrics.checkpointRecovered.Load() != 0 || metrics.checkpointLoadedNano.Load() != 0 || metrics.checkpointRecoveryPhase.Load() != 0 || metrics.checkpointRestoreSuccess.Load() != 1 {
		t.Fatalf("post-admission invalidation metrics pending=%d recovered=%d loaded=%d phase=%d success=%d", metrics.checkpointPending.Load(), metrics.checkpointRecovered.Load(), metrics.checkpointLoadedNano.Load(), metrics.checkpointRecoveryPhase.Load(), metrics.checkpointRestoreSuccess.Load())
	}
}

func TestStateCheckpointAdmissionFreshnessBoundaryAndExpiryCleanup(t *testing.T) {
	base := time.Date(2026, 8, 3, 12, 0, 0, 0, time.UTC)
	zoneSHA := strings.Repeat("a", 64)

	t.Run("exact-max-age-admitted", func(t *testing.T) {
		clock := newFakeClock(base)
		path := filepath.Join(t.TempDir(), "notifier", "state-v1.json")
		source := newCheckpointHarness(t, path, zoneSHA, clock.now)
		z := source.zones.Load()
		validity := &sceneValidityWire{Level: "valid", Reason: "registered", ZoneSpec: ackForZones(z), Scale: 1}
		source.scene.spatialMu.Lock()
		if allowed, _ := source.scene.allowFrame(z, validity, base); !allowed {
			source.scene.spatialMu.Unlock()
			t.Fatal("source scene was not valid")
		}
		source.scene.spatialMu.Unlock()
		if err := source.manager.saveNow(base); err != nil {
			t.Fatal(err)
		}

		restored := newCheckpointHarness(t, path, zoneSHA, clock.now)
		if err := restored.manager.restore(base.Add(14 * time.Second)); err != nil {
			t.Fatal(err)
		}
		at := base.Add(restartcheckpoint.DefaultMaxAge)
		z = restored.zones.Load()
		validity = &sceneValidityWire{Level: "valid", Reason: "registered", ZoneSpec: ackForZones(z), Scale: 1}
		restored.scene.spatialMu.Lock()
		if allowed, _ := restored.scene.allowFrame(z, validity, at); !allowed {
			restored.scene.spatialMu.Unlock()
			t.Fatal("exact-boundary frame was rejected")
		}
		restored.bike.Update(0, at)
		restored.interaction.setBikePresent(false)
		restored.person.Update(0, at)
		restored.interaction.onFrame(interaction.Observation{At: at})
		restored.scene.admitRestoredCheckpointAfterFrame(true, at)
		restored.scene.spatialMu.Unlock()

		metrics := restored.manager.metrics
		if metrics.checkpointPending.Load() != 0 || metrics.checkpointRecovered.Load() != 1 || metrics.checkpointRestoreSuccess.Load() != 1 || metrics.checkpointRestoreStale.Load() != 0 {
			t.Fatalf("exact-boundary metrics pending=%d recovered=%d success=%d stale=%d", metrics.checkpointPending.Load(), metrics.checkpointRecovered.Load(), metrics.checkpointRestoreSuccess.Load(), metrics.checkpointRestoreStale.Load())
		}
		if got := metrics.checkpointLoadedNano.Load(); got != base.UnixNano() {
			t.Fatalf("admitted saved_at=%s, want %s", time.Unix(0, got), base)
		}
	})

	t.Run("older-than-max-age-rejected-before-state-update", func(t *testing.T) {
		clock := newFakeClock(base)
		path := filepath.Join(t.TempDir(), "notifier", "state-v1.json")
		source := newCheckpointHarness(t, path, zoneSHA, clock.now)
		primeCheckpointHarness(t, source, base)
		if err := source.manager.saveNow(base); err != nil {
			t.Fatal(err)
		}

		restored := newCheckpointHarness(t, path, zoneSHA, clock.now)
		if err := restored.manager.restore(base.Add(14 * time.Second)); err != nil {
			t.Fatal(err)
		}
		at := base.Add(24 * time.Second)
		z := restored.zones.Load()
		validity := &sceneValidityWire{Level: "valid", Reason: "registered", ZoneSpec: ackForZones(z), Scale: 1}
		restored.scene.spatialMu.Lock()
		if allowed, _ := restored.scene.allowFrame(z, validity, at); !allowed {
			restored.scene.spatialMu.Unlock()
			t.Fatal("fresh current frame was rejected after stale checkpoint cleanup")
		}
		if restored.bike.State() != dwellfsm.StateAbsent || restored.person.State() != dwellfsm.StateAbsent || restored.interaction.engine.CandidateActive() {
			restored.scene.spatialMu.Unlock()
			t.Fatal("expired checkpoint reached current frame state update")
		}
		restored.bike.Update(0, at)
		restored.interaction.setBikePresent(false)
		restored.person.Update(0, at)
		restored.interaction.onFrame(interaction.Observation{At: at})
		restored.scene.admitRestoredCheckpointAfterFrame(true, at)
		restored.scene.spatialMu.Unlock()

		metrics := restored.manager.metrics
		if metrics.checkpointPending.Load() != 0 || metrics.checkpointRecovered.Load() != 0 || metrics.checkpointRestoreSuccess.Load() != 0 || metrics.checkpointRestoreStale.Load() != 1 || metrics.checkpointLoadedNano.Load() != 0 || metrics.checkpointRecoveryPhase.Load() != 0 {
			t.Fatalf("expired metrics pending=%d recovered=%d success=%d stale=%d loaded=%d phase=%d", metrics.checkpointPending.Load(), metrics.checkpointRecovered.Load(), metrics.checkpointRestoreSuccess.Load(), metrics.checkpointRestoreStale.Load(), metrics.checkpointLoadedNano.Load(), metrics.checkpointRecoveryPhase.Load())
		}
		if restored.scene.restoreAdmission.Pending() {
			t.Fatal("expired checkpoint remained pending")
		}
		if _, err := os.Stat(path); !errors.Is(err, os.ErrNotExist) {
			t.Fatalf("expired checkpoint was not removed: %v", err)
		}
	})
}

func TestOverdueRestoredPersonTimerUsesAdmissionTimeAndIdentity(t *testing.T) {
	base := time.Date(2026, 8, 3, 12, 0, 0, 0, time.UTC)
	clock := newFakeClock(base)
	path := filepath.Join(t.TempDir(), "notifier", "state-v1.json")
	zoneSHA := strings.Repeat("a", 64)
	source := newCheckpointHarness(t, path, zoneSHA, clock.now)
	primeCheckpointHarness(t, source, base)
	if err := source.manager.saveNow(base.Add(2 * time.Second)); err != nil {
		t.Fatal(err)
	}

	clock.advance(14 * time.Second)
	restored := newCheckpointHarness(t, path, zoneSHA, clock.now)
	if err := restored.manager.restore(clock.now()); err != nil {
		t.Fatal(err)
	}
	sub, cancel := restored.hub.Subscribe()
	defer cancel()
	clock.advance(2 * time.Second)
	at := clock.now()
	callbackStarted := make(chan struct{})
	releaseCallback := make(chan struct{})
	released := false
	defer func() {
		if !released {
			close(releaseCallback)
		}
	}()
	restored.personAlert.beforeTimerCallback = func() {
		close(callbackStarted)
		<-releaseCallback
	}
	z := restored.zones.Load()
	validity := &sceneValidityWire{Level: "valid", Reason: "registered", ZoneSpec: ackForZones(z), Scale: 1}
	restored.scene.spatialMu.Lock()
	if allowed, _ := restored.scene.allowFrame(z, validity, at); !allowed {
		restored.scene.spatialMu.Unlock()
		t.Fatal("overdue admission frame was rejected")
	}
	restored.bike.Update(.8, at)
	restored.interaction.setBikePresent(true)
	restored.person.Update(1, at)
	restored.interaction.onFrame(interaction.Observation{At: at})
	restored.scene.admitRestoredCheckpointAfterFrame(true, at)
	restored.scene.spatialMu.Unlock()
	select {
	case <-callbackStarted:
	case <-time.After(time.Second):
		t.Fatal("overdue restored callback did not start")
	}
	// Prove event time/identity are the captured admission semantics, not a
	// second clock read when the asynchronous callback eventually runs.
	clock.advance(time.Hour)
	close(releaseCallback)
	released = true

	select {
	case event := <-sub:
		if event.Metadata["alert"] != "person_at_bike" {
			t.Fatalf("unexpected hub event: %+v", event)
		}
		if !event.At.Equal(at) {
			t.Fatalf("overdue event at=%s, want admission %s", event.At, at)
		}
		if want := "//driveway/motorcycle-buffer-zone/person/#person-at-bike-" + strconv.FormatInt(at.UnixNano(), 10); event.EventID != want {
			t.Fatalf("overdue event id=%q, want %q", event.EventID, want)
		}
	case <-time.After(time.Second):
		t.Fatal("overdue restored timer did not fire after admission")
	}
}

func TestOverdueRestoredPersonTimerCannotFireBeforeCurrentFrameUpdate(t *testing.T) {
	base := time.Date(2026, 8, 3, 12, 0, 0, 0, time.UTC)
	clock := newFakeClock(base)
	path := filepath.Join(t.TempDir(), "notifier", "state-v1.json")
	zoneSHA := strings.Repeat("a", 64)
	source := newCheckpointHarness(t, path, zoneSHA, clock.now)
	primeCheckpointHarness(t, source, base)
	if err := source.manager.saveNow(base.Add(3 * time.Second)); err != nil {
		t.Fatal(err)
	}

	// The checkpoint was saved at +3s and is still exactly within the 15s
	// freshness bound, while the original +15s person deadline is overdue.
	clock.advance(18 * time.Second)
	restored := newCheckpointHarness(t, path, zoneSHA, clock.now)
	if err := restored.manager.restore(clock.now()); err != nil {
		t.Fatal(err)
	}
	z := restored.zones.Load()
	validity := &sceneValidityWire{Level: "valid", Reason: "registered", ZoneSpec: ackForZones(z), Scale: 1}
	restored.scene.spatialMu.Lock()
	if allowed, _ := restored.scene.allowFrame(z, validity, clock.now()); !allowed {
		restored.scene.spatialMu.Unlock()
		t.Fatal("valid frame was rejected")
	}
	restored.personAlert.mu.Lock()
	timerStartedEarly := restored.personAlert.timer != nil
	restored.personAlert.mu.Unlock()
	if timerStartedEarly || !restored.scene.restoreAdmission.Pending() {
		restored.scene.spatialMu.Unlock()
		t.Fatal("overdue timer resumed before the current frame updated state")
	}
	// The current frame proves both objects absent. Its machine updates disarm
	// the old person episode before the admission gate may resume the timer.
	restored.bike.Update(0, clock.now())
	restored.interaction.setBikePresent(false)
	restored.person.Update(0, clock.now())
	restored.interaction.onFrame(interaction.Observation{At: clock.now()})
	restored.scene.admitRestoredCheckpointAfterFrame(true, clock.now())
	restored.scene.spatialMu.Unlock()
	time.Sleep(20 * time.Millisecond)
	restored.personAlert.mu.Lock()
	fired, dueAt, timer := restored.personAlert.firedCount, restored.personAlert.dueAt, restored.personAlert.timer
	restored.personAlert.mu.Unlock()
	if fired != 0 || !dueAt.IsZero() || timer != nil {
		t.Fatalf("overdue restored timer survived absent frame: fired=%d due=%s timer=%v", fired, dueAt, timer != nil)
	}
}

func TestStateCheckpointFeedGapAndBindingMismatchFailClosed(t *testing.T) {
	base := time.Date(2026, 8, 3, 12, 0, 0, 0, time.UTC)
	clock := newFakeClock(base)
	path := filepath.Join(t.TempDir(), "notifier", "state-v1.json")
	zoneSHA := strings.Repeat("a", 64)
	source := newCheckpointHarness(t, path, zoneSHA, clock.now)
	primeCheckpointHarness(t, source, base)
	if err := source.manager.saveNow(base); err != nil {
		t.Fatal(err)
	}

	mismatch := newCheckpointHarness(t, path, strings.Repeat("b", 64), clock.now)
	if err := mismatch.manager.restore(base); !errors.Is(err, restartcheckpoint.ErrIncompatible) {
		t.Fatalf("zone mismatch err=%v, want incompatible", err)
	}
	if mismatch.bike.State() != dwellfsm.StateAbsent || mismatch.person.State() != dwellfsm.StateAbsent {
		t.Fatal("binding mismatch mutated fresh machines")
	}

	restored := newCheckpointHarness(t, path, zoneSHA, clock.now)
	if err := restored.manager.restore(base); err != nil {
		t.Fatal(err)
	}
	restored.scene.spatialMu.Lock()
	restored.scene.discardRestoredCheckpointOnFeedGap()
	restored.scene.spatialMu.Unlock()
	if restored.bike.State() != dwellfsm.StateAbsent || restored.person.State() != dwellfsm.StateAbsent || restored.interaction.engine.CandidateActive() {
		t.Fatalf("feed gap retained spatial state bike=%v person=%v candidate=%v", restored.bike.State(), restored.person.State(), restored.interaction.engine.CandidateActive())
	}
	restored.personAlert.mu.Lock()
	armed := restored.personAlert.present || restored.personAlert.timer != nil
	restored.personAlert.mu.Unlock()
	if armed {
		t.Fatal("feed gap retained restored person alert")
	}

}

func TestPendingCheckpointFeedAndSceneBreakClearRecoveryMetrics(t *testing.T) {
	base := time.Date(2026, 8, 3, 12, 0, 0, 0, time.UTC)
	zoneSHA := strings.Repeat("a", 64)
	for _, breakKind := range []string{"feed", "scene", "scene-already-invalid"} {
		t.Run(breakKind, func(t *testing.T) {
			clock := newFakeClock(base)
			path := filepath.Join(t.TempDir(), "notifier", "state-v1.json")
			source := newCheckpointHarness(t, path, zoneSHA, clock.now)
			primeCheckpointHarness(t, source, base)
			if err := source.manager.saveNow(base); err != nil {
				t.Fatal(err)
			}

			restored := newCheckpointHarness(t, path, zoneSHA, clock.now)
			if err := restored.manager.restore(base); err != nil {
				t.Fatal(err)
			}
			if restored.manager.metrics.checkpointPending.Load() != 1 || restored.manager.metrics.checkpointRecovered.Load() != 0 {
				t.Fatal("decode did not expose pending-only recovery state")
			}

			switch breakKind {
			case "feed":
				feed := newFeedWatcher(discardLog(), config{FeedDownAfter: 10 * time.Second}, restored.bike, restored.person, nil, nil, nil, clock.now)
				feed.checkpointInvalidator = restored.manager.invalidate
				restored.manager.feed = feed
				feed.connectionDropped(base.Add(time.Second))
				restored.scene.spatialMu.Lock()
				restored.scene.discardRestoredCheckpointOnFeedGap()
				restored.scene.spatialMu.Unlock()
			case "scene", "scene-already-invalid":
				z := restored.zones.Load()
				if breakKind == "scene-already-invalid" {
					restored.scene.invalidAnnounced.Store(true)
				}
				restored.scene.spatialMu.Lock()
				restored.scene.allowFrame(z, &sceneValidityWire{Level: "invalid", Reason: "moved", ZoneSpec: ackForZones(z)}, base.Add(time.Second))
				restored.scene.spatialMu.Unlock()
			}

			metrics := restored.manager.metrics
			if metrics.checkpointPending.Load() != 0 || metrics.checkpointRecovered.Load() != 0 || metrics.checkpointLoadedNano.Load() != 0 || metrics.checkpointRecoveryPhase.Load() != 0 || metrics.checkpointRestoreSuccess.Load() != 0 || metrics.checkpointRestoreRejected.Load() != 1 {
				t.Fatalf("%s rejection metrics pending=%d recovered=%d loaded=%d phase=%d success=%d rejected=%d", breakKind, metrics.checkpointPending.Load(), metrics.checkpointRecovered.Load(), metrics.checkpointLoadedNano.Load(), metrics.checkpointRecoveryPhase.Load(), metrics.checkpointRestoreSuccess.Load(), metrics.checkpointRestoreRejected.Load())
			}
			if restored.scene.restoreAdmission.Pending() {
				t.Fatalf("%s break retained pending admission", breakKind)
			}
			if restored.bike.State() != dwellfsm.StateAbsent || restored.person.State() != dwellfsm.StateAbsent || restored.interaction.engine.CandidateActive() {
				t.Fatalf("%s break retained restored spatial state", breakKind)
			}
			restored.personAlert.mu.Lock()
			alertRetained := restored.personAlert.present || restored.personAlert.timer != nil || !restored.personAlert.dueAt.IsZero()
			restored.personAlert.mu.Unlock()
			if alertRetained {
				t.Fatalf("%s break retained restored person timer", breakKind)
			}
			if _, err := os.Stat(path); !errors.Is(err, os.ErrNotExist) {
				t.Fatalf("%s break did not remove checkpoint: %v", breakKind, err)
			}
		})
	}
}

func TestStateCheckpointRejectsRuntimeSemanticConfigMismatch(t *testing.T) {
	base := time.Date(2026, 8, 3, 12, 0, 0, 0, time.UTC)
	clock := newFakeClock(base)
	path := filepath.Join(t.TempDir(), "notifier", "state-v1.json")
	zoneSHA := strings.Repeat("a", 64)
	source := newCheckpointHarnessWithConfidence(t, path, zoneSHA, 0.30, clock.now)
	primeCheckpointHarness(t, source, base)
	if err := source.manager.saveNow(base); err != nil {
		t.Fatal(err)
	}

	different := newCheckpointHarnessWithConfidence(t, path, zoneSHA, 0.31, clock.now)
	if err := different.manager.restore(base); !errors.Is(err, restartcheckpoint.ErrIncompatible) {
		t.Fatalf("runtime config mismatch err=%v, want incompatible", err)
	}
	if different.bike.State() != dwellfsm.StateAbsent || different.person.State() != dwellfsm.StateAbsent {
		t.Fatal("runtime config mismatch mutated fresh machines")
	}
}

func TestStateCheckpointRejectsStaleAndCorruptBeforeMutation(t *testing.T) {
	base := time.Date(2026, 8, 3, 12, 0, 0, 0, time.UTC)
	clock := newFakeClock(base)
	path := filepath.Join(t.TempDir(), "notifier", "state-v1.json")
	zoneSHA := strings.Repeat("a", 64)
	source := newCheckpointHarness(t, path, zoneSHA, clock.now)
	primeCheckpointHarness(t, source, base)
	if err := source.manager.saveNow(base); err != nil {
		t.Fatal(err)
	}

	stale := newCheckpointHarness(t, path, zoneSHA, clock.now)
	if err := stale.manager.restore(base.Add(restartcheckpoint.DefaultMaxAge + time.Nanosecond)); !errors.Is(err, restartcheckpoint.ErrStale) {
		t.Fatalf("stale restore err=%v, want stale", err)
	}
	if stale.bike.State() != dwellfsm.StateAbsent || stale.person.State() != dwellfsm.StateAbsent {
		t.Fatal("stale checkpoint mutated machines")
	}

	payload, err := os.ReadFile(path)
	if err != nil {
		t.Fatal(err)
	}
	corrupt := bytes.Replace(payload, []byte(`"revision":7`), []byte(`"revision":8`), 1)
	if bytes.Equal(corrupt, payload) {
		t.Fatal("test corruption did not alter payload")
	}
	if err := restartcheckpoint.SaveAtomic(path, corrupt); err != nil {
		t.Fatal(err)
	}
	broken := newCheckpointHarness(t, path, zoneSHA, clock.now)
	if err := broken.manager.restore(base); !errors.Is(err, restartcheckpoint.ErrCorrupt) {
		t.Fatalf("corrupt restore err=%v, want corrupt", err)
	}
	if broken.bike.State() != dwellfsm.StateAbsent || broken.person.State() != dwellfsm.StateAbsent {
		t.Fatal("corrupt checkpoint mutated machines")
	}
}
