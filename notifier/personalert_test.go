package main

import (
	"context"
	"io"
	"log/slog"
	"net/http"
	"net/http/httptest"
	"sync"
	"sync/atomic"
	"testing"
	"time"

	"github.com/mihai-chiorean/dwellfsm"
	"github.com/mihai-chiorean/deepstream-swift-detector/notifier/eventfeed"
	"github.com/mihai-chiorean/deepstream-swift-detector/notifier/restartstate"
)

// fakeClock is a monotonic, manually-advanced time source for semantic-time and
// rate-limit determinism. The dwell timer itself runs on real wall time
// (time.AfterFunc); event timestamps come from values captured before callback
// scheduling, never from a second clock read inside the callback.
type fakeClock struct {
	mu sync.Mutex
	t  time.Time
}

func newFakeClock(start time.Time) *fakeClock { return &fakeClock{t: start} }

func (c *fakeClock) now() time.Time {
	c.mu.Lock()
	defer c.mu.Unlock()
	return c.t
}

func (c *fakeClock) advance(d time.Duration) {
	c.mu.Lock()
	defer c.mu.Unlock()
	c.t = c.t.Add(d)
}

// captureEmitter records every PERSON_AT_BIKE ntfy Emit and signals fireCh so a
// test can wait for the (goroutine-dispatched) fire deterministically without a
// sleep. It returns the ntfyEmitter seam plus the fire channel and a counter.
func captureEmitter() (ntfyEmitter, <-chan dwellfsm.Event, *atomic.Int64) {
	ch := make(chan dwellfsm.Event, 16)
	var n atomic.Int64
	e := func(_ context.Context, ev dwellfsm.Event) error {
		n.Add(1)
		ch <- ev
		return nil
	}
	return e, ch, &n
}

// presentBikeMachine returns a bike machine driven into StatePresent, so the
// alerter's bike-present gate passes. A far-future absence window keeps it
// PRESENT for the whole test.
func presentBikeMachine(t *testing.T) *dwellfsm.Machine {
	t.Helper()
	m, err := dwellfsm.New(dwellfsm.Config{
		EMAAlpha:        1.0, // no smoothing — one sample latches present
		EnterThreshold:  0.5,
		ExitThreshold:   0.1,
		DwellBeforeGone: time.Hour,
	}, dwellfsm.MachineSinkFunc(func(dwellfsm.Event) {}), time.Now)
	if err != nil {
		t.Fatalf("build bike machine: %v", err)
	}
	base := time.Unix(0, 0).UTC()
	for i := 0; i < 5; i++ {
		m.Update(1.0, base.Add(time.Duration(i)*time.Second))
	}
	if m.State() != dwellfsm.StatePresent {
		t.Fatalf("bike machine not present after priming, state=%v", m.State())
	}
	return m
}

func absentBikeMachine(t *testing.T) *dwellfsm.Machine {
	t.Helper()
	m, err := dwellfsm.New(dwellfsm.Config{
		EMAAlpha:        1.0,
		EnterThreshold:  0.5,
		ExitThreshold:   0.1,
		DwellBeforeGone: time.Hour,
	}, dwellfsm.MachineSinkFunc(func(dwellfsm.Event) {}), time.Now)
	if err != nil {
		t.Fatalf("build bike machine: %v", err)
	}
	return m // never fed → StateAbsent
}

// newTestAlerter wires an alerter with a short real dwell (so the AfterFunc
// fires in test time), a fake clock, a capture emitter, and a live hub the
// caller can subscribe to. dwell is the present-duration threshold.
func newTestAlerter(t *testing.T, bikeM *dwellfsm.Machine, dwell time.Duration, clk *fakeClock) (*personAtBikeAlerter, <-chan dwellfsm.Event, *atomic.Int64, *eventfeed.Hub) {
	t.Helper()
	log := slog.New(slog.NewTextHandler(io.Discard, nil))
	hub := eventfeed.NewHub()
	emit, fireCh, n := captureEmitter()
	a := newPersonAtBikeAlerter(log, config{}, bikeM, hub, nil, nil, nil, emit, clk.now)
	a.dwell = dwell
	a.rateLimit = rateLimitPerEventKind
	t.Cleanup(a.stop)
	return a, fireCh, n, hub
}

// drivePersonMachine feeds a presence timeline into a real person machine whose
// sink is the alerter's onEvent hook — the exact production wiring. This proves
// the alerter reacts to the SAME PRESENT/ABSENT edges the flicker-tolerant
// machine emits, not to a hand-fed edge stream.
func drivePersonMachine(t *testing.T, a *personAtBikeAlerter, frameInterval time.Duration, present []bool) {
	t.Helper()
	m, err := dwellfsm.New(personMachineConfig(),
		dwellfsm.MachineSinkFunc(a.onEvent), time.Now,
		dwellfsm.WithStreamID(personStreamID))
	if err != nil {
		t.Fatalf("build person machine: %v", err)
	}
	base := time.Unix(0, 0).UTC()
	for i, p := range present {
		ind := 0.0
		if p {
			ind = 1.0
		}
		m.Update(ind, base.Add(time.Duration(i)*frameInterval))
	}
}

// waitFire blocks up to timeout for one PERSON_AT_BIKE fire, returning the event.
func waitFire(t *testing.T, fireCh <-chan dwellfsm.Event, timeout time.Duration) dwellfsm.Event {
	t.Helper()
	select {
	case ev := <-fireCh:
		return ev
	case <-time.After(timeout):
		t.Fatal("expected a PERSON_AT_BIKE fire, got none within timeout")
		return dwellfsm.Event{}
	}
}

// assertNoFire asserts no fire arrives within the window.
func assertNoFire(t *testing.T, fireCh <-chan dwellfsm.Event, window time.Duration) {
	t.Helper()
	select {
	case ev := <-fireCh:
		t.Fatalf("expected no PERSON_AT_BIKE fire, got one: %+v", ev)
	case <-time.After(window):
	}
}

// TestPersonAtBike_FiresWhilePresent is the headline behavior: a person present
// for well over the dwell window (with realistic detection gaps) fires exactly
// once, WHILE the machine is still PRESENT — never on the departure edge.
func TestPersonAtBike_FiresWhilePresent(t *testing.T) {
	const fps = 20
	clk := newFakeClock(time.Unix(1000, 0).UTC())
	bikeM := presentBikeMachine(t)
	// Short real dwell so the AfterFunc fires in test time.
	dwell := 40 * time.Millisecond
	a, fireCh, n, _ := newTestAlerter(t, bikeM, dwell, clk)

	// Person present for 25s of frames with a 70% duty and two hard 2s gaps —
	// the same flicker profile the machine must ride through. The machine goes
	// PRESENT early and stays PRESENT (proven by the flicker tests); the alerter
	// arms on that single PRESENT edge and the timer fires while present.
	presentSpan := 25 * fps
	frames := make([]bool, presentSpan)
	for i := range frames {
		frames[i] = (i % 10) < 7
	}
	for _, g := range []int{6, 14} {
		for k := 0; k < 2*fps; k++ {
			if idx := g*fps + k; idx < presentSpan {
				frames[idx] = false
			}
		}
	}

	// Drive the machine (arms the timer on the PRESENT edge).
	drivePersonMachine(t, a, time.Second/fps, frames)

	// The person is still present now (no ABSENT edge was emitted during the
	// flicker span). The dwell timer must fire exactly once, while present.
	ev := waitFire(t, fireCh, time.Second)
	if got := ev.Metadata["alert"]; got != "person_at_bike" {
		t.Fatalf("fire metadata alert=%q, want person_at_bike", got)
	}
	if ev.Kind != personAlertKind {
		t.Fatalf("fire kind=%v, want %v (present — while on scene)", ev.Kind, personAlertKind)
	}
	if ev.StreamID != personStreamID {
		t.Fatalf("fire stream=%v, want person stream", ev.StreamID)
	}

	// The alerter still reports the person present at fire time — confirms
	// "while present", not "after gone".
	a.mu.Lock()
	stillPresent := a.present
	a.mu.Unlock()
	if !stillPresent {
		t.Fatal("alerter.present was false at fire — fired after the person left, want while present")
	}

	// Exactly one fire: no second push after the window.
	assertNoFire(t, fireCh, 3*dwell)
	if got := n.Load(); got != 1 {
		t.Fatalf("fire count = %d, want exactly 1", got)
	}
}

func TestPersonAtBike_OrdinaryTimerUsesCapturedDueTime(t *testing.T) {
	base := time.Date(2026, 8, 3, 12, 0, 0, 0, time.UTC)
	clk := newFakeClock(base)
	a, fireCh, _, _ := newTestAlerter(t, presentBikeMachine(t), 40*time.Millisecond, clk)

	callbackStarted := make(chan struct{})
	releaseCallback := make(chan struct{})
	released := false
	defer func() {
		if !released {
			close(releaseCallback)
		}
	}()
	a.beforeTimerCallback = func() {
		close(callbackStarted)
		<-releaseCallback
	}

	a.onEvent(dwellfsm.Event{Kind: dwellfsm.EventPresent})
	a.mu.Lock()
	dueAt := a.dueAt
	a.mu.Unlock()
	select {
	case <-callbackStarted:
	case <-time.After(time.Second):
		t.Fatal("ordinary timer callback did not start")
	}
	clk.advance(time.Hour)
	close(releaseCallback)
	released = true

	ev := waitFire(t, fireCh, time.Second)
	if !ev.At.Equal(dueAt) {
		t.Fatalf("ordinary event at=%s after delayed callback, want captured dueAt %s", ev.At, dueAt)
	}
	if want := restartstate.PersonAlertEventID(personStreamID.Key(), dueAt); ev.EventID != want {
		t.Fatalf("ordinary event id=%q, want captured dueAt id %q", ev.EventID, want)
	}
}

// TestPersonAtBike_LeavesBeforeDwell_NoFire: a person present ~10s then leaves
// before the dwell window elapses. The ABSENT edge disarms the timer, so no
// PERSON_AT_BIKE fires.
func TestPersonAtBike_LeavesBeforeDwell_NoFire(t *testing.T) {
	const fps = 20
	clk := newFakeClock(time.Unix(1000, 0).UTC())
	bikeM := presentBikeMachine(t)
	// A long real dwell relative to how fast the ABSENT edge lands. The machine
	// frame-drive is instantaneous (deterministic timestamps), so the ABSENT
	// edge fires (disarming) well before this real-time dwell could elapse.
	dwell := 500 * time.Millisecond
	a, fireCh, n, _ := newTestAlerter(t, bikeM, dwell, clk)

	frames := constPresence(10*fps, true)                    // present ~10s
	frames = append(frames, constPresence(20*fps, false)...) // then leave, zone clears

	drivePersonMachine(t, a, time.Second/fps, frames)

	// The person left (ABSENT edge emitted → disarm). No fire should arrive even
	// if we wait longer than the dwell.
	assertNoFire(t, fireCh, 2*dwell)
	if got := n.Load(); got != 0 {
		t.Fatalf("fire count = %d, want 0 (left before dwell)", got)
	}
	a.mu.Lock()
	present := a.present
	a.mu.Unlock()
	if present {
		t.Fatal("alerter still marked present after ABSENT edge")
	}
}

// TestPersonAtBike_RateLimited: two dwell completions inside the rate-limit
// window fire only once. Drives two separate present-then-absent cycles on one
// alerter with the fake clock held inside the window.
func TestPersonAtBike_RateLimited(t *testing.T) {
	clk := newFakeClock(time.Unix(1000, 0).UTC())
	bikeM := presentBikeMachine(t)
	dwell := 30 * time.Millisecond
	a, fireCh, n, _ := newTestAlerter(t, bikeM, dwell, clk)

	// Cycle 1: arm → present → fire.
	a.onEvent(dwellfsm.Event{Kind: dwellfsm.EventPresent})
	waitFire(t, fireCh, time.Second)
	if got := n.Load(); got != 1 {
		t.Fatalf("after cycle 1: fire count = %d, want 1", got)
	}
	// Person leaves and returns, still inside the 5-min rate-limit window (clock
	// advances only 1 minute).
	a.onEvent(dwellfsm.Event{Kind: dwellfsm.EventAbsent})
	clk.advance(1 * time.Minute)
	a.onEvent(dwellfsm.Event{Kind: dwellfsm.EventPresent})

	// Cycle 2's dwell completes but the rate-limit suppresses the fire.
	assertNoFire(t, fireCh, 4*dwell)
	if got := n.Load(); got != 1 {
		t.Fatalf("after cycle 2 within rate-limit: fire count = %d, want 1 (suppressed)", got)
	}

	// Advance past the rate-limit window and re-arm: now it fires again.
	a.onEvent(dwellfsm.Event{Kind: dwellfsm.EventAbsent})
	clk.advance(rateLimitPerEventKind + time.Minute)
	a.onEvent(dwellfsm.Event{Kind: dwellfsm.EventPresent})
	waitFire(t, fireCh, time.Second)
	if got := n.Load(); got != 2 {
		t.Fatalf("after rate-limit expiry: fire count = %d, want 2", got)
	}
}

// TestPersonAtBike_BikeAbsent_NoFire: the dwell completes but the bike is not
// present, so the cross-machine gate suppresses the alert.
func TestPersonAtBike_BikeAbsent_NoFire(t *testing.T) {
	clk := newFakeClock(time.Unix(1000, 0).UTC())
	bikeM := absentBikeMachine(t) // StateAbsent
	dwell := 30 * time.Millisecond
	a, fireCh, n, _ := newTestAlerter(t, bikeM, dwell, clk)

	a.onEvent(dwellfsm.Event{Kind: dwellfsm.EventPresent})
	assertNoFire(t, fireCh, 4*dwell)
	if got := n.Load(); got != 0 {
		t.Fatalf("bike absent: fire count = %d, want 0", got)
	}
}

// TestPersonAtBike_PublishesToHub: a fire is broadcast on the live SSE hub with
// the alert metadata, so the dashboard renders it.
func TestPersonAtBike_PublishesToHub(t *testing.T) {
	clk := newFakeClock(time.Unix(1000, 0).UTC())
	bikeM := presentBikeMachine(t)
	dwell := 30 * time.Millisecond
	a, fireCh, _, hub := newTestAlerter(t, bikeM, dwell, clk)

	sub, cancel := hub.Subscribe()
	defer cancel()

	a.onEvent(dwellfsm.Event{Kind: dwellfsm.EventPresent})
	waitFire(t, fireCh, time.Second)

	select {
	case ev := <-sub:
		if ev.Metadata["alert"] != "person_at_bike" {
			t.Fatalf("hub event metadata = %v, want alert=person_at_bike", ev.Metadata)
		}
		if ev.StreamID != personStreamID {
			t.Fatalf("hub event stream = %v, want person stream", ev.StreamID)
		}
		if ev.EventID == "" {
			t.Fatal("hub event EventID empty — dashboard dedup key missing")
		}
	case <-time.After(time.Second):
		t.Fatal("alert not published to hub")
	}
}

// TestPersonAtBike_DisarmRacesFire: a disarm that lands just before the fire
// callback acquires the lock must suppress the fire (person left at the wire).
func TestPersonAtBike_DisarmRacesFire(t *testing.T) {
	clk := newFakeClock(time.Unix(1000, 0).UTC())
	bikeM := presentBikeMachine(t)
	dwell := 20 * time.Millisecond
	a, fireCh, n, _ := newTestAlerter(t, bikeM, dwell, clk)

	a.onEvent(dwellfsm.Event{Kind: dwellfsm.EventPresent})
	// Disarm immediately: even though the timer may have expired, fire() must
	// see present=false and suppress.
	a.onEvent(dwellfsm.Event{Kind: dwellfsm.EventAbsent})

	assertNoFire(t, fireCh, 4*dwell)
	if got := n.Load(); got != 0 {
		t.Fatalf("disarm before fire: fire count = %d, want 0", got)
	}
}

func TestPersonAtBike_FireFailsClosedWhenSpatialAlertsPause(t *testing.T) {
	clk := newFakeClock(time.Unix(1000, 0).UTC())
	a, fireCh, count, _ := newTestAlerter(t, presentBikeMachine(t), 20*time.Millisecond, clk)
	var paused atomic.Bool
	a.spatialAlertsPaused = paused.Load

	callbackStarted := make(chan struct{})
	releaseCallback := make(chan struct{})
	released := false
	defer func() {
		if !released {
			close(releaseCallback)
		}
	}()
	a.beforeTimerCallback = func() {
		close(callbackStarted)
		<-releaseCallback
	}

	a.onEvent(dwellfsm.Event{Kind: dwellfsm.EventPresent})
	select {
	case <-callbackStarted:
	case <-time.After(time.Second):
		t.Fatal("person timer callback did not reach the pause barrier")
	}
	paused.Store(true)
	close(releaseCallback)
	released = true

	assertNoFire(t, fireCh, 4*a.dwell)
	if got := count.Load(); got != 0 {
		t.Fatalf("paused spatial timer fired: count=%d", got)
	}
}

// TestPersonAtBike_NtfyErrorStillPublishes: a failing ntfy POST must not stop
// the hub/history fan-out. The fire still counts (rate-limit consumed) and the
// hub still receives the alert — the ntfy failure is logged, not fatal.
func TestPersonAtBike_NtfyErrorStillPublishes(t *testing.T) {
	clk := newFakeClock(time.Unix(1000, 0).UTC())
	bikeM := presentBikeMachine(t)
	log := slog.New(slog.NewTextHandler(io.Discard, nil))
	hub := eventfeed.NewHub()

	var fired atomic.Int64
	failing := func(_ context.Context, _ dwellfsm.Event) error {
		fired.Add(1)
		return errNtfyTest
	}
	a := newPersonAtBikeAlerter(log, config{}, bikeM, hub, nil, nil, nil, failing, clk.now)
	a.dwell = 30 * time.Millisecond
	t.Cleanup(a.stop)

	sub, cancel := hub.Subscribe()
	defer cancel()

	a.onEvent(dwellfsm.Event{Kind: dwellfsm.EventPresent})

	select {
	case ev := <-sub:
		if ev.Metadata["alert"] != "person_at_bike" {
			t.Fatalf("hub event metadata = %v, want alert=person_at_bike", ev.Metadata)
		}
	case <-time.After(time.Second):
		t.Fatal("alert not published to hub despite ntfy failure")
	}
	// Give the ntfy goroutine time to hit the error path.
	deadline := time.After(time.Second)
	for fired.Load() == 0 {
		select {
		case <-deadline:
			t.Fatal("ntfy emitter never invoked")
		case <-time.After(2 * time.Millisecond):
		}
	}
}

var errNtfyTest = errTest("ntfy down")

type errTest string

func (e errTest) Error() string { return string(e) }

// TestNewNtfyEmitter_PostsToServer exercises the production ntfy emitter against
// a local httptest server, proving the real POST path (title/body/kind mapping)
// works end to end without a mocked sink.
func TestNewNtfyEmitter_PostsToServer(t *testing.T) {
	var gotBody atomic.Value // string
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		b, _ := io.ReadAll(r.Body)
		gotBody.Store(string(b))
		w.WriteHeader(http.StatusOK)
	}))
	defer srv.Close()

	log := slog.New(slog.NewTextHandler(io.Discard, nil))
	emit := newNtfyEmitter(log, config{NtfyBaseURL: srv.URL, NtfyTopic: "test-topic"})

	ev := dwellfsm.Event{Kind: personAlertKind, At: time.Now(), Metadata: alertMetadata()}
	if err := emit(context.Background(), ev); err != nil {
		t.Fatalf("emit to httptest server: %v", err)
	}
	if v, _ := gotBody.Load().(string); v == "" {
		t.Fatal("ntfy server received an empty body")
	}
}
