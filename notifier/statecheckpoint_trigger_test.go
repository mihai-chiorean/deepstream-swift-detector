// statecheckpoint_trigger_test.go — the transition-
// triggered, frame-boundary coalescing saver at the unchanged 500 ms cadence.
//
// The capture/write split creates exactly three distinct crash points, and
// each gets its own fault-injection test below:
//
//  1. kill BEFORE the boundary capture — the edge existed only in the mutated
//     machines;
//  2. kill AFTER capture and handoff to the writer but BEFORE its fsync — the
//     edge existed in a snapshot that never became durable;
//  3. kill AFTER fsync completion.
//
// Points 1 and 2 must both restore the prior on-disk checkpoint's PRE-EDGE
// state (or cold-rebaseline when none is admissible); only point 3 restores
// the edge. The process kill is simulated by simply constructing a fresh
// harness against the same checkpoint path: nothing the dead process held in
// memory (dirty flag, pending capture, unflushed write) survives, exactly as
// with a real SIGKILL.
package main

import (
	"errors"
	"os"
	"path/filepath"
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/mihai-chiorean/dwellfsm"
	"github.com/mihai-chiorean/swift-edge-vision/notifier/interaction"
	"github.com/mihai-chiorean/swift-edge-vision/notifier/restartcheckpoint"
)

// primeSceneWithBike admits the startup scene and drives only the bike
// machine PRESENT, leaving the person stream untouched so a later person edge
// is unambiguously "the edge" under test.
func primeSceneWithBike(t *testing.T, h *checkpointHarness, at time.Time) {
	t.Helper()
	h.scene.spatialMu.Lock()
	defer h.scene.spatialMu.Unlock()
	z := h.zones.Load()
	validity := &sceneValidityWire{Level: "valid", Reason: "registered", ZoneSpec: ackForZones(z), Scale: 1}
	if allowed, _ := h.scene.allowFrame(z, validity, at); !allowed {
		t.Fatal("prime scene was not admitted")
	}
	h.bike.Update(.8, at)
	h.interaction.setBikePresent(true)
}

// personEdge drives the person machine PRESENT under the frame lock: the sink
// dispatch arms the PERSON_AT_BIKE deadline and the sink tee marks the
// checkpoint dirty, exactly as one transition-bearing production frame does.
func personEdge(t *testing.T, h *checkpointHarness, at time.Time) {
	t.Helper()
	h.scene.spatialMu.Lock()
	h.person.Update(1, at)
	h.scene.spatialMu.Unlock()
	if !h.trigger.dirty.Load() {
		t.Fatal("person PRESENT edge did not mark the checkpoint dirty")
	}
}

func assertPreEdgeRestore(t *testing.T, h *checkpointHarness) {
	t.Helper()
	if h.person.State() != dwellfsm.StateAbsent {
		t.Fatalf("restored person state=%v, want pre-edge ABSENT", h.person.State())
	}
	if h.bike.State() != dwellfsm.StatePresent {
		t.Fatalf("restored bike state=%v, want pre-edge PRESENT", h.bike.State())
	}
	h.personAlert.mu.Lock()
	present, dueAt, timer := h.personAlert.present, h.personAlert.dueAt, h.personAlert.timer
	h.personAlert.mu.Unlock()
	if present || !dueAt.IsZero() || timer != nil {
		t.Fatalf("restored a phantom edge: present=%v dueAt=%s timer=%v", present, dueAt, timer != nil)
	}
}

func TestTransitionCrashBeforeBoundaryCaptureRestoresPreEdgeState(t *testing.T) {
	base := time.Date(2026, 8, 28, 12, 0, 0, 0, time.UTC)
	zoneSHA := strings.Repeat("a", 64)

	t.Run("prior-checkpoint-restores-pre-edge", func(t *testing.T) {
		clock := newFakeClock(base)
		path := filepath.Join(t.TempDir(), "notifier", "state-v1.json")
		h := newCheckpointHarness(t, path, zoneSHA, clock.now)
		primeSceneWithBike(t, h, base)
		if err := h.manager.saveNow(base); err != nil {
			t.Fatal(err)
		}
		h.trigger.dirty.Store(false) // the pre-edge state is durable and clean

		clock.advance(time.Second)
		personEdge(t, h, clock.now())
		// Crash point 1: the process dies before onFrameBoundary ran. The
		// dirty flag and the mutated machines die with it.

		clock.advance(time.Second)
		restored := newCheckpointHarness(t, path, zoneSHA, clock.now)
		if err := restored.manager.restore(clock.now()); err != nil {
			t.Fatal(err)
		}
		assertPreEdgeRestore(t, restored)
	})

	t.Run("no-admissible-prior-cold-rebaselines", func(t *testing.T) {
		clock := newFakeClock(base)
		path := filepath.Join(t.TempDir(), "notifier", "state-v1.json")
		h := newCheckpointHarness(t, path, zoneSHA, clock.now)
		primeSceneWithBike(t, h, base)
		// No durable pre-edge checkpoint exists at all.
		clock.advance(time.Second)
		personEdge(t, h, clock.now())

		clock.advance(time.Second)
		restored := newCheckpointHarness(t, path, zoneSHA, clock.now)
		if err := restored.manager.restore(clock.now()); !errors.Is(err, restartcheckpoint.ErrMissing) {
			t.Fatalf("restore err=%v, want missing (cold rebaseline)", err)
		}
		if restored.bike.State() != dwellfsm.StateAbsent || restored.person.State() != dwellfsm.StateAbsent {
			t.Fatalf("cold rebaseline mutated machines: bike=%v person=%v", restored.bike.State(), restored.person.State())
		}
	})
}

func TestTransitionCrashAfterCaptureBeforeFsyncRestoresPreEdgeState(t *testing.T) {
	// Distinct from crash point 1: here the boundary capture RAN and the
	// snapshot was handed to the writer — this test can only pass if the
	// handoff never partially publishes anything (the write layer's atomic
	// temp+rename discipline) and an unflushed capture leaves the previous
	// on-disk checkpoint untouched.
	base := time.Date(2026, 8, 28, 12, 0, 0, 0, time.UTC)
	zoneSHA := strings.Repeat("a", 64)
	clock := newFakeClock(base)
	path := filepath.Join(t.TempDir(), "notifier", "state-v1.json")
	h := newCheckpointHarness(t, path, zoneSHA, clock.now)
	primeSceneWithBike(t, h, base)
	if err := h.manager.saveNow(base); err != nil {
		t.Fatal(err)
	}
	h.trigger.dirty.Store(false)

	clock.advance(time.Second)
	personEdge(t, h, clock.now())
	captures := 0
	h.manager.afterCaptureHook = func() { captures++ }
	h.manager.onFrameBoundary()
	if captures != 1 {
		t.Fatalf("boundary captures=%d, want 1", captures)
	}
	if h.trigger.dirty.Load() {
		t.Fatal("boundary capture did not consume the dirty flag")
	}
	h.manager.pendingMu.Lock()
	handedOff := h.manager.pendingWrite != nil
	h.manager.pendingMu.Unlock()
	if !handedOff {
		t.Fatal("boundary capture was not handed to the writer")
	}
	// Crash point 2: the writer goroutine never runs flushPendingWrite — the
	// captured snapshot dies in memory before any fsync.

	// The on-disk envelope still decodes to the PRE-EDGE state.
	var onDisk notifierStateCheckpoint
	if _, err := restartcheckpoint.Load(path, h.manager.binding(h.zones.Load()), clock.now(), restartcheckpoint.DefaultMaxAge, &onDisk); err != nil {
		t.Fatal(err)
	}
	if onDisk.PersonAlert.Present || !onDisk.PersonAlert.DueAt.IsZero() {
		t.Fatalf("unfsynced capture reached disk: %+v", onDisk.PersonAlert)
	}

	clock.advance(time.Second)
	restored := newCheckpointHarness(t, path, zoneSHA, clock.now)
	if err := restored.manager.restore(clock.now()); err != nil {
		t.Fatal(err)
	}
	assertPreEdgeRestore(t, restored)
}

func TestTransitionCrashAfterFsyncRestoresEdge(t *testing.T) {
	base := time.Date(2026, 8, 28, 12, 0, 0, 0, time.UTC)
	zoneSHA := strings.Repeat("a", 64)
	clock := newFakeClock(base)
	path := filepath.Join(t.TempDir(), "notifier", "state-v1.json")
	h := newCheckpointHarness(t, path, zoneSHA, clock.now)
	primeSceneWithBike(t, h, base)
	if err := h.manager.saveNow(base); err != nil {
		t.Fatal(err)
	}
	h.trigger.dirty.Store(false)

	clock.advance(time.Second)
	edgeAt := clock.now()
	personEdge(t, h, edgeAt)
	h.manager.onFrameBoundary()
	// The durable half runs on the checkpoint writer goroutine; the 700 ms
	// advance between capture and fsync completion is the measured write lag.
	clock.advance(700 * time.Millisecond)
	h.manager.flushPendingWrite()
	// Crash point 3: the fsync completed before the kill — the edge is durable.

	wantDueAt := edgeAt.Add(personDwellWindow)
	metrics := h.manager.metrics
	if got := metrics.checkpointSaveSuccess.Load(); got != 2 {
		t.Fatalf("save successes=%d, want pre-edge + transition = 2", got)
	}
	if got := metrics.checkpointWriteLagNano.Load(); got != (700 * time.Millisecond).Nanoseconds() {
		t.Fatalf("write lag=%dns, want capture→fsync 700ms", got)
	}
	if got := metrics.checkpointWriteLagMaxNano.Load(); got != (700 * time.Millisecond).Nanoseconds() {
		t.Fatalf("max write lag=%dns, want 700ms", got)
	}

	clock.advance(time.Second)
	restored := newCheckpointHarness(t, path, zoneSHA, clock.now)
	if err := restored.manager.restore(clock.now()); err != nil {
		t.Fatal(err)
	}
	if restored.person.State() != dwellfsm.StatePresent {
		t.Fatalf("restored person state=%v, want the durable edge PRESENT", restored.person.State())
	}
	restored.personAlert.mu.Lock()
	present, dueAt, timer := restored.personAlert.present, restored.personAlert.dueAt, restored.personAlert.timer
	restored.personAlert.mu.Unlock()
	if !present || !dueAt.Equal(wantDueAt) {
		t.Fatalf("restored deadline present=%v dueAt=%s, want original %s", present, dueAt, wantDueAt)
	}
	if timer != nil {
		t.Fatal("restored deadline resumed before two-phase admission")
	}
}

func TestTransitionCapturesCoalesceLeadingEdge(t *testing.T) {
	base := time.Date(2026, 8, 28, 12, 0, 0, 0, time.UTC)
	clock := newFakeClock(base)
	path := filepath.Join(t.TempDir(), "notifier", "state-v1.json")
	h := newCheckpointHarness(t, path, strings.Repeat("a", 64), clock.now)
	primeSceneWithBike(t, h, base) // the bike edge left the flag dirty
	captures := 0
	h.manager.afterCaptureHook = func() { captures++ }

	// Leading edge: the first dirty boundary captures immediately.
	h.manager.onFrameBoundary()
	if captures != 1 || h.trigger.dirty.Load() {
		t.Fatalf("leading edge captures=%d dirty=%v, want 1/false", captures, h.trigger.dirty.Load())
	}
	// Transitions inside the ~1 s window fold; the boundaries do not capture.
	for _, advance := range []time.Duration{300 * time.Millisecond, 300 * time.Millisecond} {
		clock.advance(advance)
		h.trigger.MarkDirty()
		h.manager.onFrameBoundary()
	}
	if captures != 1 || !h.trigger.dirty.Load() {
		t.Fatalf("coalescing window captures=%d dirty=%v, want 1/true", captures, h.trigger.dirty.Load())
	}
	// First boundary past the window: exactly ONE follow-up capture.
	clock.advance(500 * time.Millisecond)
	h.manager.onFrameBoundary()
	if captures != 2 || h.trigger.dirty.Load() {
		t.Fatalf("follow-up captures=%d dirty=%v, want 2/false", captures, h.trigger.dirty.Load())
	}
	// A clean boundary captures nothing.
	h.manager.onFrameBoundary()
	if captures != 2 {
		t.Fatalf("clean boundary captured: %d", captures)
	}
	// The pending slot is latest-wins: both captures produce one durable write.
	h.manager.flushPendingWrite()
	if got := h.manager.metrics.checkpointSaveSuccess.Load(); got != 1 {
		t.Fatalf("durable writes=%d, want one latest-wins flush", got)
	}
	if got := h.manager.metrics.checkpointWritePending.Load(); got != 0 {
		t.Fatalf("write pending=%d after durable flush, want 0", got)
	}
}

func TestTransitionWriteFailureRemainsPendingAndRetries(t *testing.T) {
	base := time.Date(2026, 8, 28, 12, 0, 0, 0, time.UTC)
	clock := newFakeClock(base)
	path := filepath.Join(t.TempDir(), "notifier", "state-v1.json")
	h := newCheckpointHarness(t, path, strings.Repeat("a", 64), clock.now)
	primeSceneWithBike(t, h, base)
	h.manager.onFrameBoundary()

	// Make the target path a directory so atomic rename fails after capture.
	// The failed semantic write must be re-marked, not silently shed.
	if err := os.MkdirAll(path, 0o700); err != nil {
		t.Fatal(err)
	}
	h.manager.flushPendingWrite()
	if !h.trigger.dirty.Load() || h.manager.metrics.checkpointWritePending.Load() != 1 {
		t.Fatalf("failed write dirty=%v pending=%d, want true/1", h.trigger.dirty.Load(), h.manager.metrics.checkpointWritePending.Load())
	}
	if got := h.manager.metrics.checkpointSaveFailure.Load(); got != 1 {
		t.Fatalf("save failures=%d, want 1", got)
	}

	if err := os.Remove(path); err != nil {
		t.Fatal(err)
	}
	clock.advance(stateCheckpointCoalesceWindow)
	h.manager.onFrameBoundary()
	h.manager.flushPendingWrite()
	if h.trigger.dirty.Load() || h.manager.metrics.checkpointWritePending.Load() != 0 {
		t.Fatalf("retry dirty=%v pending=%d, want false/0", h.trigger.dirty.Load(), h.manager.metrics.checkpointWritePending.Load())
	}
	var restored notifierStateCheckpoint
	if _, err := restartcheckpoint.Load(path, h.manager.binding(h.zones.Load()), clock.now(), restartcheckpoint.DefaultMaxAge, &restored); err != nil {
		t.Fatal(err)
	}
	if restored.Bike.Stream.State != dwellfsm.StatePresent {
		t.Fatalf("retried checkpoint bike state=%v, want PRESENT", restored.Bike.Stream.State)
	}
}

func TestCoalescingWindowDoesNotCrossContinuityGeneration(t *testing.T) {
	base := time.Date(2026, 8, 28, 12, 0, 0, 0, time.UTC)
	clock := newFakeClock(base)
	path := filepath.Join(t.TempDir(), "notifier", "state-v1.json")
	h := newCheckpointHarness(t, path, strings.Repeat("a", 64), clock.now)
	primeSceneWithBike(t, h, base)
	captures := 0
	h.manager.afterCaptureHook = func() { captures++ }
	h.manager.onFrameBoundary()

	clock.advance(100 * time.Millisecond)
	h.manager.invalidate("test_continuity_break")
	h.trigger.MarkDirty()
	h.manager.onFrameBoundary()
	if captures != 2 {
		t.Fatalf("captures=%d, want immediate capture in the new continuity generation", captures)
	}
	h.manager.pendingMu.Lock()
	pending := h.manager.pendingWrite
	h.manager.pendingMu.Unlock()
	if pending == nil || pending.generation != h.manager.generation.Load() {
		t.Fatalf("pending generation=%v current=%d, want current generation", pending, h.manager.generation.Load())
	}
}

func TestCoalescingClockRollbackCapturesImmediately(t *testing.T) {
	base := time.Date(2026, 8, 28, 12, 0, 0, 0, time.UTC)
	clock := newFakeClock(base)
	h := newCheckpointHarness(t, filepath.Join(t.TempDir(), "notifier", "state-v1.json"), strings.Repeat("a", 64), clock.now)
	primeSceneWithBike(t, h, base)
	captures := 0
	h.manager.afterCaptureHook = func() { captures++ }
	h.manager.onFrameBoundary()

	// A wall-clock correction must not turn the one-second coalescing window
	// into a multi-second/minute blackout. Production time.Now values retain a
	// monotonic component; the negative-duration guard also fails open for
	// injected/test clocks that do not.
	clock.advance(-5 * time.Second)
	h.trigger.MarkDirty()
	h.manager.onFrameBoundary()
	if captures != 2 {
		t.Fatalf("captures=%d after clock rollback, want immediate second capture", captures)
	}
}

func TestFrameBoundaryKeepsEdgeMarkedWhileNotCapturable(t *testing.T) {
	base := time.Date(2026, 8, 28, 12, 0, 0, 0, time.UTC)
	clock := newFakeClock(base)
	path := filepath.Join(t.TempDir(), "notifier", "state-v1.json")
	h := newCheckpointHarness(t, path, strings.Repeat("a", 64), clock.now)
	// The startup scene is still frozen: capture must refuse, the edge must
	// stay marked for the first healthy boundary, and a not-ready boundary
	// must not count as a save failure.
	if !h.scene.frozen.Load() {
		t.Fatal("precondition: startup scene should still be frozen")
	}
	h.trigger.MarkDirty()
	h.manager.onFrameBoundary()
	if !h.trigger.dirty.Load() {
		t.Fatal("not-ready boundary dropped the edge")
	}
	h.manager.pendingMu.Lock()
	pending := h.manager.pendingWrite != nil
	h.manager.pendingMu.Unlock()
	if pending {
		t.Fatal("not-ready boundary handed a capture to the writer")
	}
	if got := h.manager.metrics.checkpointSaveFailure.Load(); got != 0 {
		t.Fatalf("save failures=%d, want 0 for a not-ready boundary", got)
	}
}

func TestStalePendingCaptureCannotRegressNewerPeriodicSave(t *testing.T) {
	// The writer's select can service the 500 ms ticker after a boundary
	// capture was handed off but before it was flushed. The stale pending
	// capture must then be dropped, never fsynced over the fresher save.
	base := time.Date(2026, 8, 28, 12, 0, 0, 0, time.UTC)
	zoneSHA := strings.Repeat("a", 64)
	clock := newFakeClock(base)
	path := filepath.Join(t.TempDir(), "notifier", "state-v1.json")
	h := newCheckpointHarness(t, path, zoneSHA, clock.now)
	primeSceneWithBike(t, h, base)
	h.trigger.dirty.Store(false)

	clock.advance(time.Second)
	personEdge(t, h, clock.now())
	h.manager.onFrameBoundary() // pending capture at +1s, not yet flushed

	clock.advance(time.Second)
	laterSaveAt := clock.now()
	if err := h.manager.saveNow(laterSaveAt); err != nil { // the ticker overtakes
		t.Fatal(err)
	}
	h.manager.flushPendingWrite() // must drop the stale capture

	var onDisk notifierStateCheckpoint
	savedAt, err := restartcheckpoint.Load(path, h.manager.binding(h.zones.Load()), clock.now(), restartcheckpoint.DefaultMaxAge, &onDisk)
	if err != nil {
		t.Fatal(err)
	}
	if !savedAt.Equal(laterSaveAt) {
		t.Fatalf("on-disk saved_at=%s, want the newer periodic save %s", savedAt, laterSaveAt)
	}
	metrics := h.manager.metrics
	if metrics.checkpointSaveSuccess.Load() != 1 || metrics.checkpointSaveFailure.Load() != 0 {
		t.Fatalf("saves success=%d failure=%d, want 1/0 (stale pending dropped silently)", metrics.checkpointSaveSuccess.Load(), metrics.checkpointSaveFailure.Load())
	}
}

func TestTransitionSitesMarkCheckpointDirty(t *testing.T) {
	base := time.Date(2026, 8, 28, 12, 0, 0, 0, time.UTC)
	clock := newFakeClock(base)
	path := filepath.Join(t.TempDir(), "notifier", "state-v1.json")
	h := newCheckpointHarness(t, path, strings.Repeat("a", 64), clock.now)
	clearAndAssert := func(site string, mutate func()) {
		t.Helper()
		h.trigger.dirty.Store(false)
		mutate()
		if !h.trigger.dirty.Load() {
			t.Fatalf("%s did not mark the checkpoint dirty", site)
		}
	}

	h.scene.spatialMu.Lock()
	z := h.zones.Load()
	validity := &sceneValidityWire{Level: "valid", Reason: "registered", ZoneSpec: ackForZones(z), Scale: 1}
	if allowed, _ := h.scene.allowFrame(z, validity, base); !allowed {
		h.scene.spatialMu.Unlock()
		t.Fatal("prime scene was not admitted")
	}
	clearAndAssert("bike machine transition", func() { h.bike.Update(.8, base) })
	h.interaction.setBikePresent(true)
	clearAndAssert("person machine transition", func() { h.person.Update(1, base) })
	h.scene.spatialMu.Unlock()

	clearAndAssert("lightning-freeze set", func() { h.interaction.freeze(base.Add(time.Second)) })

	// Candidate open: quiet same-class bike baseline, then a near person.
	bike := &interaction.Object{
		Class: "covered_motorcycle", Confidence: .9,
		Box: interaction.Rect{X: 100, Y: 100, W: 200, H: 150},
	}
	person := &interaction.Object{
		Class: "person", Confidence: .9,
		Box: interaction.Rect{X: 90, Y: 100, W: 60, H: 170},
	}
	h.interaction.onFrame(interaction.Observation{At: base.Add(3 * time.Second), Bike: bike})
	h.interaction.onFrame(interaction.Observation{At: base.Add(4 * time.Second), Bike: bike})
	clearAndAssert("interaction candidate open", func() {
		h.interaction.onFrame(interaction.Observation{At: base.Add(5 * time.Second), Bike: bike, Person: person})
	})
	if !h.interaction.engine.CandidateActive() {
		t.Fatal("candidate did not open — the trigger site was not exercised")
	}

	// Person-alert fire mutates deadline state on the timer goroutine.
	h.personAlert.mu.Lock()
	epoch := h.personAlert.epoch
	h.personAlert.mu.Unlock()
	clearAndAssert("person-alert fire", func() { h.personAlert.fire(epoch, base.Add(16*time.Second)) })
}

func TestCheckpointTriggerPathsAreRaceFree(t *testing.T) {
	// Hammer the three concurrent roles production has: transition sites
	// marking dirty (sink under the frame lock, timer goroutine), the ingest
	// goroutine's frame boundary, and the writer goroutine's periodic save +
	// pending flush. Run under -race this proves the handoff adds no data race.
	path := filepath.Join(t.TempDir(), "notifier", "state-v1.json")
	h := newCheckpointHarness(t, path, strings.Repeat("a", 64), time.Now)
	primeSceneWithBike(t, h, time.Now())

	const iterations = 150
	var wg sync.WaitGroup
	wg.Add(3)
	go func() {
		defer wg.Done()
		for i := 0; i < iterations; i++ {
			h.trigger.MarkDirty()
		}
	}()
	go func() {
		defer wg.Done()
		for i := 0; i < iterations; i++ {
			h.manager.onFrameBoundary()
		}
	}()
	go func() {
		defer wg.Done()
		for i := 0; i < iterations; i++ {
			h.manager.flushPendingWrite()
			if err := h.manager.saveNow(time.Now()); err != nil && !errors.Is(err, errCheckpointNotReady) {
				t.Errorf("saveNow: %v", err)
			}
		}
	}()
	wg.Wait()
	h.manager.flushPendingWrite()
	if h.manager.metrics.checkpointSaveFailure.Load() != 0 {
		t.Fatalf("save failures=%d, want 0", h.manager.metrics.checkpointSaveFailure.Load())
	}
	var onDisk notifierStateCheckpoint
	if _, err := restartcheckpoint.Load(path, h.manager.binding(h.zones.Load()), time.Now(), restartcheckpoint.DefaultMaxAge, &onDisk); err != nil {
		t.Fatalf("final checkpoint unreadable: %v", err)
	}
}
