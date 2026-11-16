package main

import (
	"context"
	"net/http"
	"net/http/httptest"
	"strings"
	"sync"
	"sync/atomic"
	"testing"
	"time"

	"github.com/mihai-chiorean/dwellfsm"
	"github.com/mihai-chiorean/edgelink/eventfeed"
)

// drainHub subscribes to the hub and collects every fanned-out event on a
// goroutine. The returned stop() unsubscribes and joins the collector, after
// which the returned slice is safe to read (no concurrent writer). We assert
// suppression through the hub: the event must reach it even when the ntfy push
// is suppressed, tagged suppressed=snooze.
func drainHub(t *testing.T, hub *eventfeed.Hub) (*[]dwellfsm.Event, func()) {
	t.Helper()
	ch, cancel := hub.Subscribe()
	var got []dwellfsm.Event
	done := make(chan struct{})
	go func() {
		defer close(done)
		for e := range ch {
			got = append(got, e)
		}
	}()
	stop := func() {
		cancel()
		<-done
	}
	return &got, stop
}

// testZones returns a zones pointer with a large square bike zone + buffer zone
// covering the frame, so any detection lands inside for the SSE-loop test.
func testZones() *atomic.Pointer[loadedZones] {
	poly := [][2]float64{{0, 0}, {1920, 0}, {1920, 1080}, {0, 1080}}
	var zp atomic.Pointer[loadedZones]
	zp.Store(&loadedZones{
		bikePoly:   poly,
		bufferPoly: poly,
		geomHash:   zoneGeomHash(poly, poly),
	})
	return &zp
}

// TestConsumeSSEOnce_ParsesAndEnds drives consumeSSEOnce against an httptest SSE
// server: it must skip non-data lines and unparseable frames, feed valid frames
// to the machines, and return a "stream ended" error when the server closes.
// A non-200 status is a distinct error branch. This exercises the SSE ingest
// path end-to-end (the largest previously-uncovered block).
func TestConsumeSSEOnce_ParsesAndEnds(t *testing.T) {
	// Bad status branch.
	bad := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
		w.WriteHeader(http.StatusServiceUnavailable)
	}))
	t.Cleanup(bad.Close)
	cfgBad := config{SSEURL: bad.URL}
	if err := (&spatialPipeline{log: discardLog(), cfg: cfgBad, zones: testZones()}).consumeSSEOnce(context.Background(), &frameClock{}); err == nil ||
		!strings.Contains(err.Error(), "status") {
		t.Fatalf("bad-status err = %v, want a status error", err)
	}

	// Happy path: a mix of a comment line, a valid frame, and a malformed frame,
	// then the server closes → "stream ended".
	good := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
		w.Header().Set("Content-Type", "text/event-stream")
		w.WriteHeader(http.StatusOK)
		fl, _ := w.(http.Flusher)
		_, _ = w.Write([]byte(": keep-alive comment\n\n"))
		_, _ = w.Write([]byte("data: {\"frameNum\":1,\"detections\":[{\"classId\":0,\"confidence\":0.9,\"x\":10,\"y\":10,\"w\":50,\"h\":50,\"trackId\":1}]}\n\n"))
		_, _ = w.Write([]byte("data: {not valid json}\n\n"))
		_, _ = w.Write([]byte("data: \n\n")) // empty payload
		if fl != nil {
			fl.Flush()
		}
	}))
	t.Cleanup(good.Close)

	hub := eventfeed.NewHub()
	snooze := newSnoozeState(discardLog(), time.Now)
	t.Cleanup(snooze.stop)
	bikeM, personM, _, interactionAlert, _, err := buildMachines(discardLog(), config{NtfyBaseURL: "http://127.0.0.1:0"}, hub, nil, nil, snooze, nil, nil, nil)
	if err != nil {
		t.Fatalf("buildMachines: %v", err)
	}
	t.Cleanup(interactionAlert.stop)

	cfg := config{SSEURL: good.URL, ConfidenceMin: 0.3}
	err = (&spatialPipeline{log: discardLog(), cfg: cfg, zones: testZones(), bikeM: bikeM, personM: personM, interactionAlert: interactionAlert}).consumeSSEOnce(context.Background(), &frameClock{})
	if err == nil || !strings.Contains(err.Error(), "stream ended") {
		t.Fatalf("happy-path err = %v, want 'stream ended'", err)
	}
}

// TestSnoozeSuppressesPushButRecordsEvent: while snoozed, a PERSON_AT_BIKE dwell
// completion must NOT emit an ntfy push, but the event MUST still reach the hub
// (and be tagged suppressed=snooze) so the dashboard renders it muted.
func TestSnoozeSuppressesPushButRecordsEvent(t *testing.T) {
	clk := newFakeClock(time.Unix(1000, 0).UTC())
	bikeM := presentBikeMachine(t)
	hub := eventfeed.NewHub()
	emit, fireCh, n := captureEmitter()
	snooze := newSnoozeState(discardLog(), clk.now)
	snooze.Arm(2 * time.Hour) // owner armed the ride-out snooze
	t.Cleanup(snooze.stop)

	a := newPersonAtBikeAlerter(discardLog(), config{}, bikeM, hub, nil, nil, snooze, emit, clk.now)
	a.dwell = 30 * time.Millisecond
	t.Cleanup(a.stop)

	events, stopHub := drainHub(t, hub)

	const fps = 20
	frames := constPresence(3*fps, true) // present ~3s continuous
	drivePersonMachine(t, a, time.Second/fps, frames)

	// No push while snoozed.
	assertNoFire(t, fireCh, 200*time.Millisecond)
	if got := n.Load(); got != 0 {
		t.Fatalf("ntfy emit count = %d while snoozed, want 0", got)
	}

	stopHub()
	// The event still reached the hub, tagged suppressed=snooze.
	var found bool
	for _, e := range *events {
		if e.Metadata["alert"] == "person_at_bike" {
			found = true
			if e.Metadata[suppressedMetaKey] != suppressedMetaVal {
				t.Fatalf("hub event not tagged suppressed: %+v", e.Metadata)
			}
		}
	}
	if !found {
		t.Fatal("PERSON_AT_BIKE event did not reach the hub while snoozed (must record, only push is suppressed)")
	}
}

// TestSnoozeNotActive_PushFires: the same wiring with snooze inactive fires the
// push normally and the event is NOT tagged suppressed — the control case.
func TestSnoozeNotActive_PushFires(t *testing.T) {
	clk := newFakeClock(time.Unix(1000, 0).UTC())
	bikeM := presentBikeMachine(t)
	hub := eventfeed.NewHub()
	emit, fireCh, n := captureEmitter()
	snooze := newSnoozeState(discardLog(), clk.now) // never armed
	t.Cleanup(snooze.stop)

	a := newPersonAtBikeAlerter(discardLog(), config{}, bikeM, hub, nil, nil, snooze, emit, clk.now)
	a.dwell = 30 * time.Millisecond
	t.Cleanup(a.stop)

	const fps = 20
	frames := constPresence(3*fps, true)
	drivePersonMachine(t, a, time.Second/fps, frames)

	ev := waitFire(t, fireCh, time.Second)
	if ev.Metadata[suppressedMetaKey] != "" {
		t.Fatalf("event tagged suppressed with no active snooze: %+v", ev.Metadata)
	}
	if got := n.Load(); got != 1 {
		t.Fatalf("push count = %d, want 1", got)
	}
}

// TestSnoozeClearFireRace exercises the race called out in the task: a snooze
// being cleared concurrently with an in-flight person-dwell fire. Under -race
// neither path may corrupt state. The push outcome is a legitimate function of
// ordering (snoozedAtArm may or may not be set depending on interleaving), so we
// do NOT assert it; instead we assert the invariant that ALWAYS holds — whenever
// the dwell fires, the event reaches the hub (recording is never skipped, only
// the push is ever suppressed).
func TestSnoozeClearFireRace(t *testing.T) {
	for iter := 0; iter < 50; iter++ {
		clk := newFakeClock(time.Unix(1000, 0).UTC())
		bikeM := presentBikeMachine(t)
		hub := eventfeed.NewHub()
		emit, _, n := captureEmitter()
		snooze := newSnoozeState(discardLog(), clk.now)
		snooze.Arm(time.Hour)

		events, stopHub := drainHub(t, hub)
		// Second subscriber for a deterministic quiesce: the hub ALWAYS
		// receives the alert (only the push can be suppressed), so waiting on
		// it replaces the old fixed sleep that raced the fire AfterFunc under
		// suite load and flaked.
		alertSeen, cancelAlertSeen := hub.Subscribe()

		a := newPersonAtBikeAlerter(discardLog(), config{}, bikeM, hub, nil, nil, snooze, emit, clk.now)
		a.dwell = time.Millisecond

		var wg sync.WaitGroup
		wg.Add(2)
		// Goroutine A: clear the snooze (HTTP-handler-goroutine analogue).
		go func() {
			defer wg.Done()
			snooze.Clear(snoozeReasonManual)
		}()
		// Goroutine B: drive a dwell completion (SSE + timer analogue).
		go func() {
			defer wg.Done()
			drivePersonMachine(t, a, time.Millisecond, constPresence(40, true))
		}()
		wg.Wait()
		// Wait (bounded) for the in-flight fire to land on the hub, then
		// quiesce. On timeout, fall through — the invariant check below
		// reports the miss precisely.
		deadline := time.After(2 * time.Second)
	waitAlert:
		for {
			select {
			case e := <-alertSeen:
				if e.Metadata["alert"] == "person_at_bike" {
					break waitAlert
				}
			case <-deadline:
				break waitAlert
			}
		}
		cancelAlertSeen()
		a.stop()
		snooze.stop()
		stopHub()

		// Invariant: the alert fired exactly once (the person was continuously
		// present) and reached the hub, regardless of the push/suppress outcome.
		var alertOnHub int
		for _, e := range *events {
			if e.Metadata["alert"] == "person_at_bike" {
				alertOnHub++
			}
		}
		pushes := n.Load()
		if alertOnHub == 0 {
			t.Fatalf("iter %d: alert never reached the hub (recording must never be skipped)", iter)
		}
		if pushes > int64(alertOnHub) {
			t.Fatalf("iter %d: %d pushes but only %d hub records — push must never outnumber records", iter, pushes, alertOnHub)
		}
	}
}

// TestAlertEmittersCarryActionHeader asserts the person + interaction ntfy emitters
// send the "It's me — riding out" Actions header verbatim (the button the owner
// taps). Points each emitter at an httptest server and reads the header.
func TestAlertEmittersCarryActionHeader(t *testing.T) {
	gotActions := make(chan string, 1)
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		gotActions <- r.Header.Get("Actions")
		w.WriteHeader(http.StatusOK)
	}))
	t.Cleanup(srv.Close)

	cfg := config{
		NtfyBaseURL:         srv.URL,
		NtfyTopic:           "t",
		SnoozeToken:         "notiftok", // notifier token — must NEVER be in the button URL
		SnoozeActionSecret:  "hmacsecret",
		SnoozeActionBaseURL: "http://proxy:8002/api/snooze/action",
	}

	assertHeader := func(name string, emit ntfyEmitter, ev dwellfsm.Event) {
		if err := emit(context.Background(), ev); err != nil {
			t.Fatalf("%s emit: %v", name, err)
		}
		select {
		case a := <-gotActions:
			if !strings.Contains(a, "It's me — riding out") || !strings.Contains(a, "method=POST") ||
				!strings.Contains(a, "http://proxy:8002/api/snooze/action") || !strings.Contains(a, "ticket=v1.") {
				t.Fatalf("%s Actions header wrong: %q", name, a)
			}
			// The NOTIFIER token and the raw HMAC secret must never travel in the
			// public ntfy Actions URL — only the signed ticket does.
			if strings.Contains(a, "notiftok") || strings.Contains(a, "token=") || strings.Contains(a, "hmacsecret") {
				t.Fatalf("%s Actions header leaks a secret: %q", name, a)
			}
		case <-time.After(2 * time.Second):
			t.Fatalf("%s never posted", name)
		}
	}

	assertHeader("person", newNtfyEmitter(discardLog(), cfg),
		dwellfsm.Event{Kind: personAlertKind, At: time.Now(), StreamID: personStreamID})
	assertHeader("interaction", newInteractionNtfyEmitter(discardLog(), cfg),
		dwellfsm.Event{Kind: interactionAlertKind, At: time.Now(), StreamID: personStreamID, Metadata: map[string]string{interactionSummaryKey: "observable bike-cover change"}})
}

// TestSnoozeArmedAtArmSuppressesAfterAutoRearm is the ordered version of the
// in-flight-return case codex flagged: a person dwell arms UNDER a snooze, the
// bike returns (auto-rearm CLEARS the snooze) before the dwell fires, and the
// fire must STILL be suppressed (snoozedAtArm), never sending a push for the
// ride-out's own dwell.
func TestSnoozeArmedAtArmSuppressesAfterAutoRearm(t *testing.T) {
	clk := newFakeClock(time.Unix(1000, 0).UTC())
	bikeM := presentBikeMachine(t)
	hub := eventfeed.NewHub()
	emit, fireCh, n := captureEmitter()
	snooze := newSnoozeState(discardLog(), clk.now)
	snooze.Arm(2 * time.Hour)
	// Simulate the ride-out having departed under the snooze so a return clears it.
	snooze.onBikeEvent(bikeEvent(dwellfsm.EventGone, clk.now()))
	t.Cleanup(snooze.stop)

	events, stopHub := drainHub(t, hub)

	a := newPersonAtBikeAlerter(discardLog(), config{}, bikeM, hub, nil, nil, snooze, emit, clk.now)
	// Long enough real dwell that we can clear the snooze between arm and fire.
	a.dwell = 120 * time.Millisecond
	t.Cleanup(a.stop)

	// Arm the episode (person present) WHILE snoozed.
	a.onEvent(dwellfsm.Event{Kind: dwellfsm.EventPresent, At: clk.now(), StreamID: personStreamID})
	// Bike returns → auto-rearm clears the snooze mid-episode.
	snooze.onBikeEvent(bikeEvent(dwellfsm.EventPresent, clk.now()))
	if snooze.Snoozed() {
		t.Fatal("precondition: bike return should have cleared the snooze")
	}
	// The dwell fires now with the snooze CLEARED — but snoozedAtArm must keep it
	// suppressed (no push).
	assertNoFire(t, fireCh, 300*time.Millisecond)
	if got := n.Load(); got != 0 {
		t.Fatalf("push count = %d, want 0 (episode armed under snooze)", got)
	}
	// Prove the dwell ACTUALLY fired (the test would falsely pass if the callback
	// never ran): the alerter recorded exactly one fire...
	a.mu.Lock()
	fired := a.firedCount
	a.mu.Unlock()
	if fired != 1 {
		t.Fatalf("firedCount = %d, want 1 (the dwell must fire, just suppressed)", fired)
	}
	// ...and the event reached the hub tagged suppressed=snooze (recorded, muted).
	stopHub()
	var found bool
	for _, e := range *events {
		if e.Metadata["alert"] == "person_at_bike" {
			found = true
			if e.Metadata[suppressedMetaKey] != suppressedMetaVal {
				t.Fatalf("suppressed hub event not tagged: %+v", e.Metadata)
			}
		}
	}
	if !found {
		t.Fatal("suppressed dwell did not reach the hub (must record, only push suppressed)")
	}
}

// TestSnoozeClearedBeforeArm_PushFires: the snooze is cleared BEFORE the episode
// arms, so the dwell fires normally — the ordered control for the case above.
func TestSnoozeClearedBeforeArm_PushFires(t *testing.T) {
	clk := newFakeClock(time.Unix(1000, 0).UTC())
	bikeM := presentBikeMachine(t)
	hub := eventfeed.NewHub()
	emit, fireCh, n := captureEmitter()
	snooze := newSnoozeState(discardLog(), clk.now)
	snooze.Arm(time.Hour)
	snooze.Clear(snoozeReasonManual) // cleared before any episode
	t.Cleanup(snooze.stop)

	a := newPersonAtBikeAlerter(discardLog(), config{}, bikeM, hub, nil, nil, snooze, emit, clk.now)
	a.dwell = 30 * time.Millisecond
	t.Cleanup(a.stop)

	a.onEvent(dwellfsm.Event{Kind: dwellfsm.EventPresent, At: clk.now(), StreamID: personStreamID})
	ev := waitFire(t, fireCh, time.Second)
	if ev.Metadata[suppressedMetaKey] != "" {
		t.Fatalf("event suppressed though snooze cleared before arm: %+v", ev.Metadata)
	}
	if got := n.Load(); got != 1 {
		t.Fatalf("push count = %d, want 1", got)
	}
}

// TestSnoozeAutoRearmThroughBikeSink drives the auto-rearm through the real bike
// sink (makeBikeSink → snooze.onBikeEvent), proving the wiring, not just the
// snoozeState method in isolation.
func TestSnoozeAutoRearmThroughBikeSink(t *testing.T) {
	clk := newFakeClock(time.Unix(1000, 0).UTC())
	hub := eventfeed.NewHub()
	snooze := newSnoozeState(discardLog(), clk.now)
	snooze.Arm(6 * time.Hour)
	t.Cleanup(snooze.stop)

	// NtfyBaseURL empty-ish is fine: GONE while snoozed suppresses the push, and
	// PRESENT drives the rearm — neither makes a real network call here because
	// the suppressed GONE skips the emitter and PRESENT/ABSENT never post.
	sink := makeBikeSink(discardLog(), config{NtfyBaseURL: "http://127.0.0.1:0"}, hub, nil, nil, snooze, nil)

	// A routine ABSENT edge is a no-op for the snooze (not a departure) and just
	// logs + fans out — exercises the ABSENT branch.
	sink.OnEvent(bikeEvent(dwellfsm.EventAbsent, clk.now()))
	if !snooze.Snoozed() {
		t.Fatal("ABSENT must not clear the snooze")
	}
	// GONE under snooze: no push (suppressed), went_gone set. The suppressed GONE
	// skips the emitter so no real network call is made.
	sink.OnEvent(bikeEvent(dwellfsm.EventGone, clk.now()))
	if !snooze.Snoozed() || !snooze.State().WentGone {
		t.Fatal("GONE under snooze via sink did not set went_gone / stayed snoozed")
	}
	// PRESENT (bike home): auto-rearm clears — also covers the PRESENT branch.
	clk.advance(time.Hour)
	sink.OnEvent(bikeEvent(dwellfsm.EventPresent, clk.now()))
	if snooze.Snoozed() {
		t.Fatal("bike return via sink did not auto-rearm (clear) the snooze")
	}
}

// TestBikeSinkGonePushWhenNotSnoozed covers the non-suppressed BIKE_GONE branch:
// with no active snooze, a GONE posts to ntfy. We point the sink at a local
// httptest server so the goroutine POST is observed without hitting ntfy.sh.
func TestBikeSinkGonePushWhenNotSnoozed(t *testing.T) {
	posted := make(chan string, 1)
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		posted <- r.Header.Get("Title")
		w.WriteHeader(http.StatusOK)
	}))
	t.Cleanup(srv.Close)

	clk := newFakeClock(time.Unix(1000, 0).UTC())
	hub := eventfeed.NewHub()
	snooze := newSnoozeState(discardLog(), clk.now) // not armed
	t.Cleanup(snooze.stop)

	sink := makeBikeSink(discardLog(), config{NtfyBaseURL: srv.URL, NtfyTopic: "t"}, hub, nil, nil, snooze, nil)
	sink.OnEvent(bikeEvent(dwellfsm.EventGone, clk.now()))

	select {
	case title := <-posted:
		if title != "Edge vision — bike gone" {
			t.Fatalf("bike-gone push title = %q", title)
		}
	case <-time.After(2 * time.Second):
		t.Fatal("expected a bike-gone push when not snoozed, got none")
	}
}
