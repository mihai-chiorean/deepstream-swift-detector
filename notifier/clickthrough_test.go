// clickthrough_test.go — the ntfy Click-header deep link.
//
// Every alert-class push (PERSON_AT_BIKE, INTERACTION_OBSERVED, BIKE_GONE) carries an
// ntfy Click header pointing at the dashboard with ?event=<event_id> so tapping
// the notification body deep-links to that exact event in the history view. The
// event id MUST be the same id the durable history/JSONL records carry, so the
// dashboard can find the row. These tests assert the header's presence and URL
// shape at each of the three publish sites against a local httptest ntfy, plus
// the clickURL builder's edge cases in isolation.
package main

import (
	"context"
	"net/http"
	"net/http/httptest"
	"net/url"
	"testing"
	"time"

	"github.com/mihai-chiorean/dwellfsm"
	"github.com/mihai-chiorean/edgelink/eventfeed"
)

// TestClickURL covers the builder's URL-shape contract: trailing-slash and
// existing-query bases both yield a well-formed ?event=/&event= link, the id is
// query-escaped (event ids carry a '#'), and empty inputs yield "" so the caller
// omits the header entirely.
func TestClickURL(t *testing.T) {
	tests := []struct {
		name    string
		base    string
		eventID string
		want    string
	}{
		{
			name:    "trailing slash base",
			base:    "https://dashboard.example.local/",
			eventID: "driveway/motorcycle-buffer-zone/person#person-at-bike-42",
			want:    "https://dashboard.example.local/?event=driveway%2Fmotorcycle-buffer-zone%2Fperson%23person-at-bike-42",
		},
		{
			name:    "no trailing slash base",
			base:    "http://host:8002",
			eventID: "a#b",
			want:    "http://host:8002?event=a%23b",
		},
		{
			name:    "base already has a query",
			base:    "http://host:8002/?tab=events",
			eventID: "x#y",
			want:    "http://host:8002/?tab=events&event=x%23y",
		},
		{name: "empty base", base: "", eventID: "x#y", want: ""},
		{name: "empty event id", base: "http://host/", eventID: "", want: ""},
		{name: "both empty", base: "", eventID: "", want: ""},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			if got := clickURL(tc.base, tc.eventID); got != tc.want {
				t.Fatalf("clickURL(%q, %q) = %q, want %q", tc.base, tc.eventID, got, tc.want)
			}
		})
	}
}

// captureHeaders spins an httptest ntfy that records the Click (and Actions)
// header of the single publish it receives, returning channels the caller waits
// on so no sleeps are needed.
func captureHeaders(t *testing.T) (srv *httptest.Server, click, actions <-chan string) {
	t.Helper()
	clickCh := make(chan string, 1)
	actionsCh := make(chan string, 1)
	srv = httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		clickCh <- r.Header.Get("Click")
		actionsCh <- r.Header.Get("Actions")
		w.WriteHeader(http.StatusOK)
	}))
	t.Cleanup(srv.Close)
	return srv, clickCh, actionsCh
}

// assertClickForEvent emits one alert through emit and asserts the Click header
// deep-links to ev.EventID at the configured dashboard base — the SAME id the
// durable record carries. It also asserts the ride-out Actions button coexists
// (Click and Actions are independent ntfy features and must both survive).
func assertClickForEvent(t *testing.T, name, dashboardBase string, emit ntfyEmitter, ev dwellfsm.Event, click, actions <-chan string) {
	t.Helper()
	if err := emit(context.Background(), ev); err != nil {
		t.Fatalf("%s emit: %v", name, err)
	}
	want := dashboardBase + "?event=" + url.QueryEscape(ev.EventID)
	select {
	case got := <-click:
		if got != want {
			t.Fatalf("%s Click header = %q, want %q", name, got, want)
		}
	case <-time.After(2 * time.Second):
		t.Fatalf("%s never posted", name)
	}
	// Actions (the #84 ride-out button) must still be present alongside Click.
	select {
	case a := <-actions:
		if a == "" {
			t.Fatalf("%s lost its Actions button when Click was added", name)
		}
	case <-time.After(time.Second):
		t.Fatalf("%s never reported Actions header", name)
	}
}

// TestPersonAlertCarriesClickHeader: the PERSON_AT_BIKE push deep-links to its
// own event id, and keeps the ride-out Action button.
func TestPersonAlertCarriesClickHeader(t *testing.T) {
	srv, click, actions := captureHeaders(t)
	const dash = "http://dash:8002/"
	cfg := config{
		NtfyBaseURL:         srv.URL,
		NtfyTopic:           "t",
		DashboardBaseURL:    dash,
		SnoozeActionSecret:  "hmacsecret",
		SnoozeActionBaseURL: "http://proxy:8002/api/snooze/action",
	}
	ev := dwellfsm.Event{
		Kind: personAlertKind, At: time.Now(), StreamID: personStreamID,
		EventID: personStreamID.Key() + "#person-at-bike-1721580000000000000",
	}
	assertClickForEvent(t, "person", dash, newNtfyEmitter(discardLog(), cfg), ev, click, actions)
}

// TestInteractionAlertCarriesClickHeader: the interaction push deep-links to its
// own event id, and keeps the ride-out Action button.
func TestInteractionAlertCarriesClickHeader(t *testing.T) {
	srv, click, actions := captureHeaders(t)
	const dash = "http://dash:8002/"
	cfg := config{
		NtfyBaseURL:         srv.URL,
		NtfyTopic:           "t",
		DashboardBaseURL:    dash,
		SnoozeActionSecret:  "hmacsecret",
		SnoozeActionBaseURL: "http://proxy:8002/api/snooze/action",
	}
	ev := dwellfsm.Event{
		Kind: interactionAlertKind, At: time.Now(), StreamID: personStreamID,
		Metadata: map[string]string{interactionSummaryKey: "observable bike-cover change"},
		EventID:  personStreamID.Key() + "#interaction-1721580000000000000",
	}
	assertClickForEvent(t, "interaction", dash, newInteractionNtfyEmitter(discardLog(), cfg), ev, click, actions)
}

// TestBikeGoneCarriesClickHeader drives a real BIKE_GONE through makeBikeSink
// (not snoozed) and asserts the goroutine-dispatched push carries the Click
// header keyed on the SAME EventID the FSM stamped on the event — the id the
// durable record (bikeGonePersist) preserves. BIKE_GONE has no Actions button
// (only person/interaction carry the ride-out button), so only Click is asserted.
func TestBikeGoneCarriesClickHeader(t *testing.T) {
	click := make(chan string, 1)
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		click <- r.Header.Get("Click")
		w.WriteHeader(http.StatusOK)
	}))
	t.Cleanup(srv.Close)

	const dash = "http://dash:8002/"
	clk := newFakeClock(time.Unix(1000, 0).UTC())
	hub := eventfeed.NewHub()
	snooze := newSnoozeState(discardLog(), clk.now) // not armed → push fires
	t.Cleanup(snooze.stop)

	sink := makeBikeSink(discardLog(), config{
		NtfyBaseURL:      srv.URL,
		NtfyTopic:        "t",
		DashboardBaseURL: dash,
	}, hub, nil, nil, snooze, nil)

	goneID := bikeStreamID.Key() + "#gone-1721580000000000000"
	ev := bikeEvent(dwellfsm.EventGone, clk.now())
	ev.EventID = goneID
	sink.OnEvent(ev)

	want := dash + "?event=" + url.QueryEscape(goneID)
	select {
	case got := <-click:
		if got != want {
			t.Fatalf("bike-gone Click header = %q, want %q", got, want)
		}
	case <-time.After(2 * time.Second):
		t.Fatal("expected a bike-gone push with a Click header, got none")
	}
}
