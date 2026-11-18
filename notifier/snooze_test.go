package main

import (
	"context"
	"encoding/json"
	"io"
	"log/slog"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"
	"time"

	"github.com/mihai-chiorean/dwellfsm"
	"github.com/mihai-chiorean/deepstream-swift-detector/notifier/eventfeed"
)

func discardLog() *slog.Logger { return slog.New(slog.NewTextHandler(io.Discard, nil)) }

// bikeEvent builds a minimal bike-stream event of the given kind for driving the
// snooze auto-rearm logic.
func bikeEvent(kind dwellfsm.EventKind, at time.Time) dwellfsm.Event {
	return dwellfsm.Event{Kind: kind, At: at, StreamID: bikeStreamID}
}

// --- pure state: arm / clear / snoozed --------------------------------------

func TestSnoozeArmAndClear(t *testing.T) {
	clk := newFakeClock(time.Unix(1000, 0).UTC())
	s := newSnoozeState(discardLog(), clk.now)

	if s.Snoozed() {
		t.Fatal("zero value must not be snoozed")
	}

	st := s.Arm(2 * time.Hour)
	if !st.Snoozed || !s.Snoozed() {
		t.Fatal("arm did not snooze")
	}
	if st.RemainingSec <= 0 || st.RemainingSec > int64((2*time.Hour).Seconds()) {
		t.Fatalf("remaining_sec out of range: %d", st.RemainingSec)
	}

	// Just before expiry: still snoozed.
	clk.advance(2*time.Hour - time.Second)
	if !s.Snoozed() {
		t.Fatal("must still be snoozed 1s before until")
	}
	// At/after expiry: not snoozed (deadline is authoritative, not the timer).
	clk.advance(2 * time.Second)
	if s.Snoozed() {
		t.Fatal("must not be snoozed after until")
	}

	// Re-arm then manual clear.
	s.Arm(time.Hour)
	if !s.Snoozed() {
		t.Fatal("re-arm did not snooze")
	}
	st = s.Clear(snoozeReasonManual)
	if st.Snoozed || s.Snoozed() {
		t.Fatal("clear did not un-snooze")
	}
	if st.LastReason != string(snoozeReasonManual) {
		t.Fatalf("last_reason = %q, want manual", st.LastReason)
	}
	s.stop()
}

// --- 24h cap + min clamp -----------------------------------------------------

func TestSnoozeDurationClamp(t *testing.T) {
	cases := []struct {
		name string
		in   time.Duration
		want time.Duration
	}{
		{"zero uses cap", 0, snoozeDefaultCap},
		{"negative uses cap", -5 * time.Minute, snoozeDefaultCap},
		{"below min clamps up", time.Second, snoozeMinDuration},
		{"over cap clamps down", 72 * time.Hour, snoozeDefaultCap},
		{"in range preserved", 3 * time.Hour, 3 * time.Hour},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			if got := clampDuration(tc.in); got != tc.want {
				t.Fatalf("clampDuration(%v) = %v, want %v", tc.in, got, tc.want)
			}
		})
	}

	// End-to-end: an over-cap arm's until is exactly now+cap.
	clk := newFakeClock(time.Unix(1000, 0).UTC())
	s := newSnoozeState(discardLog(), clk.now)
	st := s.Arm(100 * time.Hour)
	want := clk.now().Add(snoozeDefaultCap).Format(time.RFC3339)
	if st.Until != want {
		t.Fatalf("over-cap until = %q, want %q (capped at 24h)", st.Until, want)
	}
	s.stop()
}

// --- auto-rearm: GONE under snooze then PRESENT clears -----------------------

func TestSnoozeAutoRearmOnReturn(t *testing.T) {
	clk := newFakeClock(time.Unix(1000, 0).UTC())
	s := newSnoozeState(discardLog(), clk.now)

	s.Arm(12 * time.Hour)
	// Bike departs under the snooze.
	clk.advance(time.Minute)
	s.onBikeEvent(bikeEvent(dwellfsm.EventGone, clk.now()))
	if !s.Snoozed() {
		t.Fatal("GONE under snooze must NOT clear it (rider left, still out)")
	}
	if !s.State().WentGone {
		t.Fatal("went_gone flag not set after GONE under snooze")
	}
	// Bike returns → auto-rearm clears the snooze.
	clk.advance(30 * time.Minute)
	s.onBikeEvent(bikeEvent(dwellfsm.EventPresent, clk.now()))
	if s.Snoozed() {
		t.Fatal("return (GONE→PRESENT) must clear the snooze")
	}
	if got := s.State().LastReason; got != string(snoozeReasonReturn) {
		t.Fatalf("last_reason = %q, want bike_home", got)
	}
	s.stop()
}

// A PRESENT with no preceding GONE must NOT clear a snooze the owner armed
// before the bike left (e.g. armed while bike still present, pre-departure).
func TestSnoozeNoRearmWithoutDeparture(t *testing.T) {
	clk := newFakeClock(time.Unix(1000, 0).UTC())
	s := newSnoozeState(discardLog(), clk.now)

	s.Arm(6 * time.Hour)
	clk.advance(time.Minute)
	// A spurious PRESENT (bike never left) — must be ignored.
	s.onBikeEvent(bikeEvent(dwellfsm.EventPresent, clk.now()))
	if !s.Snoozed() {
		t.Fatal("PRESENT without a prior GONE must not clear the snooze")
	}
	// An ABSENT (not GONE) also must not count as departure.
	s.onBikeEvent(bikeEvent(dwellfsm.EventAbsent, clk.now()))
	s.onBikeEvent(bikeEvent(dwellfsm.EventPresent, clk.now()))
	if !s.Snoozed() {
		t.Fatal("ABSENT→PRESENT (no GONE) must not clear the snooze")
	}
	s.stop()
}

// A GONE that arrives AFTER the snooze already expired must not set went_gone
// (there is nothing to auto-rearm), and a later PRESENT is inert.
func TestSnoozeGoneAfterExpiryIgnored(t *testing.T) {
	clk := newFakeClock(time.Unix(1000, 0).UTC())
	s := newSnoozeState(discardLog(), clk.now)
	s.Arm(time.Minute)
	clk.advance(2 * time.Minute) // expired
	s.onBikeEvent(bikeEvent(dwellfsm.EventGone, clk.now()))
	if s.State().WentGone {
		t.Fatal("GONE after expiry must not set went_gone")
	}
	s.stop()
}

// --- hard timeout backstop ---------------------------------------------------

// The AfterFunc timeout clears the snooze once the real wall-clock duration
// elapses. Uses a tiny duration below snoozeMinDuration's clamp by driving the
// timer directly through onTimeout with a matched fake clock.
func TestSnoozeHardTimeout(t *testing.T) {
	clk := newFakeClock(time.Unix(1000, 0).UTC())
	s := newSnoozeState(discardLog(), clk.now)
	s.Arm(time.Hour)
	epoch := s.epoch

	// Not yet due: onTimeout is a no-op.
	s.onTimeout(epoch)
	if !s.Snoozed() {
		t.Fatal("timeout fired early cleared the snooze")
	}
	// Advance past until, then the timeout callback reaps it.
	clk.advance(2 * time.Hour)
	s.onTimeout(epoch)
	if s.Snoozed() {
		t.Fatal("hard timeout did not clear an expired snooze")
	}
	if got := s.State().LastReason; got != string(snoozeReasonTimeout) {
		t.Fatalf("last_reason = %q, want timeout", got)
	}
	s.stop()
}

// A stale timeout callback (from a superseded Arm) must be a no-op.
func TestSnoozeStaleTimeoutNoOp(t *testing.T) {
	clk := newFakeClock(time.Unix(1000, 0).UTC())
	s := newSnoozeState(discardLog(), clk.now)
	s.Arm(time.Hour)
	staleEpoch := s.epoch
	// Re-arm supersedes: staleEpoch is no longer current.
	s.Arm(2 * time.Hour)
	clk.advance(90 * time.Minute) // past the first until, before the second
	s.onTimeout(staleEpoch)
	if !s.Snoozed() {
		t.Fatal("stale timeout must not clear the current (re-armed) snooze")
	}
	s.stop()
}

// --- HTTP surface: token, methods, JSON --------------------------------------

// snoozeTestServer builds a server with the given token. When token=="" it runs
// in dev-open mode (allowOpen=true) so the arm/clear routes stay usable; the
// fail-closed posture is exercised separately by TestSnoozeHTTPFailClosed.
func snoozeTestServer(t *testing.T, token string) (*httptest.Server, *snoozeState) {
	t.Helper()
	return snoozeTestServerOpen(t, token, token == "")
}

func snoozeTestServerOpen(t *testing.T, token string, allowOpen bool) (*httptest.Server, *snoozeState) {
	t.Helper()
	clk := newFakeClock(time.Unix(1000, 0).UTC())
	st := newSnoozeState(discardLog(), clk.now)
	h := newSnoozeHandlers(discardLog(), st, token, allowOpen)
	mux := http.NewServeMux()
	h.register(mux)
	srv := httptest.NewServer(mux)
	t.Cleanup(srv.Close)
	t.Cleanup(st.stop)
	return srv, st
}

func TestSnoozeHTTPArmClearState(t *testing.T) {
	srv, st := snoozeTestServer(t, "")

	// GET state before arming.
	res, err := http.Get(srv.URL + "/api/snooze")
	if err != nil {
		t.Fatal(err)
	}
	var got snoozeStatus
	decode(t, res, &got)
	if got.Snoozed {
		t.Fatal("expected not snoozed initially")
	}

	// POST arm with a duration.
	res = mustPost(t, srv.URL+"/api/snooze?duration=2h")
	decode(t, res, &got)
	if !got.Snoozed || !st.Snoozed() {
		t.Fatal("arm via HTTP did not snooze")
	}

	// POST clear.
	res = mustPost(t, srv.URL+"/api/snooze/clear")
	decode(t, res, &got)
	if got.Snoozed || st.Snoozed() {
		t.Fatal("clear via HTTP did not un-snooze")
	}
}

func TestSnoozeHTTPInvalidDuration(t *testing.T) {
	srv, _ := snoozeTestServer(t, "")
	res := mustPost(t, srv.URL+"/api/snooze?duration=notaduration")
	if res.StatusCode != http.StatusBadRequest {
		t.Fatalf("bad duration status = %d, want 400", res.StatusCode)
	}
	_ = res.Body.Close()
}

func TestSnoozeHTTPTokenRejection(t *testing.T) {
	srv, st := snoozeTestServer(t, "s3cret")

	// Missing token → 403, state unchanged.
	res := mustPost(t, srv.URL+"/api/snooze?duration=1h")
	if res.StatusCode != http.StatusForbidden {
		t.Fatalf("no-token arm status = %d, want 403", res.StatusCode)
	}
	_ = res.Body.Close()
	if st.Snoozed() {
		t.Fatal("rejected arm must not snooze")
	}

	// Wrong token → 403.
	res = mustPost(t, srv.URL+"/api/snooze?duration=1h&token=wrong")
	if res.StatusCode != http.StatusForbidden {
		t.Fatalf("wrong-token arm status = %d, want 403", res.StatusCode)
	}
	_ = res.Body.Close()

	// Correct token → 200 + snoozed.
	res = mustPost(t, srv.URL+"/api/snooze?duration=1h&token=s3cret")
	if res.StatusCode != http.StatusOK {
		t.Fatalf("good-token arm status = %d, want 200", res.StatusCode)
	}
	_ = res.Body.Close()
	if !st.Snoozed() {
		t.Fatal("correct-token arm did not snooze")
	}

	// clear also requires the token.
	res = mustPost(t, srv.URL+"/api/snooze/clear")
	if res.StatusCode != http.StatusForbidden {
		t.Fatalf("no-token clear status = %d, want 403", res.StatusCode)
	}
	_ = res.Body.Close()
	if !st.Snoozed() {
		t.Fatal("rejected clear must leave the snooze armed")
	}

	// GET state is always open (no token).
	res, err := http.Get(srv.URL + "/api/snooze")
	if err != nil {
		t.Fatal(err)
	}
	if res.StatusCode != http.StatusOK {
		t.Fatalf("GET state status = %d, want 200", res.StatusCode)
	}
	_ = res.Body.Close()
}

// TestSnoozeHTTPFailClosed: with no token AND no dev opt-in, the mutating routes
// must fail closed (503) and never snooze. GET state stays available.
func TestSnoozeHTTPFailClosed(t *testing.T) {
	srv, st := snoozeTestServerOpen(t, "", false)

	res := mustPost(t, srv.URL+"/api/snooze?duration=1h")
	if res.StatusCode != http.StatusServiceUnavailable {
		t.Fatalf("no-token arm status = %d, want 503 (fail closed)", res.StatusCode)
	}
	_ = res.Body.Close()
	if st.Snoozed() {
		t.Fatal("fail-closed arm must not snooze")
	}

	res = mustPost(t, srv.URL+"/api/snooze/clear")
	if res.StatusCode != http.StatusServiceUnavailable {
		t.Fatalf("no-token clear status = %d, want 503", res.StatusCode)
	}
	_ = res.Body.Close()

	// GET state is still available.
	res, err := http.Get(srv.URL + "/api/snooze")
	if err != nil {
		t.Fatal(err)
	}
	if res.StatusCode != http.StatusOK {
		t.Fatalf("GET state = %d, want 200 even when fail-closed", res.StatusCode)
	}
	_ = res.Body.Close()
}

func TestSnoozeHTTPMethodEnforcement(t *testing.T) {
	srv, _ := snoozeTestServer(t, "")
	// GET on the arm route (POST-only) must 405 via the mux's method routing.
	res, err := http.Get(srv.URL + "/api/snooze/clear")
	if err != nil {
		t.Fatal(err)
	}
	if res.StatusCode != http.StatusMethodNotAllowed {
		t.Fatalf("GET on clear = %d, want 405", res.StatusCode)
	}
	_ = res.Body.Close()
}

// --- action header -----------------------------------------------------------

func TestSnoozeActionHeader(t *testing.T) {
	// Empty base ⇒ no button.
	if got := snoozeActionHeader("", "v1.tkt", 0); got != "" {
		t.Fatalf("empty base must yield no action, got %q", got)
	}
	h := snoozeActionHeader("http://proxy:8002/api/snooze/action", "v1.123.abc.mac", 2*time.Hour)
	if !strings.HasPrefix(h, "http, 🏍️ It's me — riding out, ") {
		t.Fatalf("action prefix wrong: %q", h)
	}
	for _, want := range []string{"method=POST", "clear=true", "ticket=v1.123.abc.mac", "duration=2h"} {
		if !strings.Contains(h, want) {
			t.Fatalf("action %q missing %q", h, want)
		}
	}
	// The ticket rides as ticket=, never token= (that's the notifier token).
	if strings.Contains(h, "token=") {
		t.Fatalf("action must not carry token= (only ticket=): %q", h)
	}
	// No ticket ⇒ no ticket param.
	h = snoozeActionHeader("http://proxy:8002/api/snooze/action", "", 0)
	if strings.Contains(h, "ticket=") {
		t.Fatalf("no ticket configured but action carries one: %q", h)
	}
}

// TestMintSnoozeTicket covers minting shape + the empty-secret path.
func TestMintSnoozeTicket(t *testing.T) {
	if got := mintSnoozeTicket("", time.Now()); got != "" {
		t.Fatalf("empty secret must mint no ticket, got %q", got)
	}
	now := time.Unix(1000, 0)
	tk := mintSnoozeTicket("secret", now)
	parts := strings.Split(tk, ".")
	if len(parts) != 4 || parts[0] != "v1" {
		t.Fatalf("ticket shape wrong: %q", tk)
	}
	// The MAC must match snoozeTicketMAC over the payload.
	payload := strings.Join(parts[:3], ".")
	if parts[3] != snoozeTicketMAC("secret", payload) {
		t.Fatalf("ticket MAC mismatch: %q", tk)
	}
	// A different secret produces a different MAC.
	if mintSnoozeTicket("other", now) == tk {
		t.Fatal("different secrets produced identical tickets")
	}
}

// --- config: snooze env wiring -----------------------------------------------

func TestLoadConfigSnoozeDefaults(t *testing.T) {
	// Clear any ambient overrides so we exercise the defaults deterministically.
	for _, k := range []string{"SNOOZE_TOKEN", "SNOOZE_ACTION_BASE_URL", "NTFY_TOPIC", "NOTIFIER_CONFIDENCE_MIN"} {
		t.Setenv(k, "")
	}
	cfg := loadConfig()
	if cfg.SnoozeToken != "" {
		t.Fatalf("SnoozeToken default = %q, want empty", cfg.SnoozeToken)
	}
	if cfg.SnoozeActionBaseURL != "" {
		t.Fatalf("SnoozeActionBaseURL default = %q", cfg.SnoozeActionBaseURL)
	}

	// Overrides are honored.
	t.Setenv("SNOOZE_TOKEN", "tok123")
	t.Setenv("SNOOZE_ACTION_BASE_URL", "http://example/api/snooze")
	cfg = loadConfig()
	if cfg.SnoozeToken != "tok123" {
		t.Fatalf("SnoozeToken override = %q", cfg.SnoozeToken)
	}
	if cfg.SnoozeActionBaseURL != "http://example/api/snooze" {
		t.Fatalf("SnoozeActionBaseURL override = %q", cfg.SnoozeActionBaseURL)
	}
	// The optional confidence floor still parses (default when unset/invalid).
	if cfg.ConfidenceMin != defaultConfidenceMin {
		t.Fatalf("ConfidenceMin = %v, want default %v", cfg.ConfidenceMin, defaultConfidenceMin)
	}

	// An explicit floor remains available for an operator who intentionally
	// wants a stricter global filter than the detector's class thresholds.
	t.Setenv("NOTIFIER_CONFIDENCE_MIN", "0.10")
	cfg = loadConfig()
	if cfg.ConfidenceMin != 0.10 {
		t.Fatalf("ConfidenceMin override = %v, want 0.10", cfg.ConfidenceMin)
	}
}

func TestEnvFloatOr(t *testing.T) {
	cases := []struct {
		name string
		set  bool
		val  string
		want float64
	}{
		{"unset uses default", false, "", 0.30},
		{"valid parses", true, "0.5", 0.5},
		{"out of range uses default", true, "2.0", 0.30},
		{"negative uses default", true, "-0.1", 0.30},
		{"garbage uses default", true, "abc", 0.30},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			if tc.set {
				t.Setenv("TEST_FLOAT_ENV", tc.val)
			} else {
				t.Setenv("TEST_FLOAT_ENV", "")
			}
			if got := envFloatOr("TEST_FLOAT_ENV", 0.30); got != tc.want {
				t.Fatalf("envFloatOr = %v, want %v", got, tc.want)
			}
		})
	}
}

// --- server wiring: runEventServer mounts the snooze routes ------------------

func TestRunEventServerMountsSnooze(t *testing.T) {
	clk := newFakeClock(time.Unix(1000, 0).UTC())
	st := newSnoozeState(discardLog(), clk.now)
	t.Cleanup(st.stop)
	handlers := newSnoozeHandlers(discardLog(), st, "", true) // dev-open for the test

	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()

	hub := eventfeed.NewHub()
	// store=nil is valid — snooze routes mount independently of the store.
	go runEventServer(ctx, discardLog(), "127.0.0.1:19399", hub, nil, &notifierMetrics{}, handlers, nil, nil, nil, nil, "", false, "")

	base := "http://127.0.0.1:19399"
	// Poll until the listener is up (bounded).
	var res *http.Response
	var err error
	for i := 0; i < 50; i++ {
		res, err = http.Get(base + "/api/snooze")
		if err == nil {
			break
		}
		time.Sleep(20 * time.Millisecond)
	}
	if err != nil {
		t.Fatalf("server never came up: %v", err)
	}
	_ = res.Body.Close()
	if res.StatusCode != http.StatusOK {
		t.Fatalf("GET /api/snooze via runEventServer = %d, want 200", res.StatusCode)
	}

	// Arm through the mounted route.
	res = mustPost(t, base+"/api/snooze?duration=1h")
	_ = res.Body.Close()
	if !st.Snoozed() {
		t.Fatal("arm via runEventServer-mounted route did not snooze")
	}
}

// newSnoozeState(nil) must default the clock to time.Now (not nil-panic).
func TestNewSnoozeStateNilClock(t *testing.T) {
	s := newSnoozeState(discardLog(), nil)
	if s.now == nil {
		t.Fatal("nil clock was not defaulted")
	}
	if s.Snoozed() {
		t.Fatal("fresh state must not be snoozed")
	}
}

// --- helpers -----------------------------------------------------------------

func mustPost(t *testing.T, url string) *http.Response {
	t.Helper()
	res, err := http.Post(url, "application/json", nil)
	if err != nil {
		t.Fatal(err)
	}
	return res
}

func decode(t *testing.T, res *http.Response, v any) {
	t.Helper()
	defer func() { _ = res.Body.Close() }()
	body, err := io.ReadAll(res.Body)
	if err != nil {
		t.Fatal(err)
	}
	if err := json.Unmarshal(body, v); err != nil {
		t.Fatalf("decode %q: %v", string(body), err)
	}
}
