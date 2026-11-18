package eventfeed

import (
	"bufio"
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

	"github.com/mihai-chiorean/deepstream-swift-detector/notifier/protocol"
)

func quietLogger() *slog.Logger {
	return slog.New(slog.NewTextHandler(io.Discard, nil))
}

// GET /api/events/stream streams a published event as a `data:` line carrying
// the expected JSON shape.
func TestEventStream_DeliversPublishedEvent(t *testing.T) {
	hub := NewHub()
	srv := httptest.NewServer(NewServer(hub, quietLogger()).Handler())
	defer srv.Close()

	ctx, cancel := context.WithTimeout(context.Background(), 5*time.Second)
	defer cancel()

	req, err := http.NewRequestWithContext(ctx, http.MethodGet, srv.URL+"/api/events/stream", nil)
	if err != nil {
		t.Fatal(err)
	}
	req.Header.Set("Accept", "text/event-stream")

	resp, err := http.DefaultClient.Do(req)
	if err != nil {
		t.Fatal(err)
	}
	defer func() { _ = resp.Body.Close() }()

	if resp.StatusCode != http.StatusOK {
		t.Fatalf("status = %d, want 200", resp.StatusCode)
	}
	if ct := resp.Header.Get("Content-Type"); !strings.HasPrefix(ct, "text/event-stream") {
		t.Fatalf("Content-Type = %q, want text/event-stream", ct)
	}

	// The handler subscribes before its first read; poll until the hub has the
	// subscriber registered, then publish.
	waitForSubscribers(t, hub, 1)

	ev := dwellfsm.Event{
		At:        time.Date(2026, 6, 11, 12, 0, 0, 0, time.UTC),
		Kind:      dwellfsm.EventGone,
		Sequence:  7,
		EMAValue:  0.123,
		RawValue:  0.456,
		ConfigRev: "rev-9",
		Metadata:  map[string]string{"note": "test"},
	}
	hub.Publish(ev)

	data := readSSEData(t, resp.Body)

	var got protocol.EventJSON
	if err := json.Unmarshal([]byte(data), &got); err != nil {
		t.Fatalf("unmarshal data line %q: %v", data, err)
	}

	if got.Kind != "gone" {
		t.Errorf("kind = %q, want gone", got.Kind)
	}
	if got.Sequence != 7 {
		t.Errorf("sequence = %d, want 7", got.Sequence)
	}
	if got.EMA != 0.123 {
		t.Errorf("ema = %v, want 0.123", got.EMA)
	}
	if got.Raw != 0.456 {
		t.Errorf("raw = %v, want 0.456", got.Raw)
	}
	if got.ConfigRev != "rev-9" {
		t.Errorf("config_rev = %q, want rev-9", got.ConfigRev)
	}
	if got.At != "2026-06-11T12:00:00Z" {
		t.Errorf("at = %q, want 2026-06-11T12:00:00Z", got.At)
	}
	if got.Metadata["note"] != "test" {
		t.Errorf("metadata[note] = %q, want test", got.Metadata["note"])
	}
}

// /healthz returns 200 "ok\n".
func TestHealthz(t *testing.T) {
	hub := NewHub()
	srv := httptest.NewServer(NewServer(hub, quietLogger()).Handler())
	defer srv.Close()

	resp, err := http.Get(srv.URL + "/healthz")
	if err != nil {
		t.Fatal(err)
	}
	defer func() { _ = resp.Body.Close() }()
	if resp.StatusCode != http.StatusOK {
		t.Fatalf("status = %d, want 200", resp.StatusCode)
	}
	b, _ := io.ReadAll(resp.Body)
	if string(b) != "ok\n" {
		t.Fatalf("body = %q, want %q", string(b), "ok\n")
	}
}

// Run binds a real listener, serves /healthz, then shuts down cleanly when its
// context is cancelled.
func TestRun_LifecycleAndHealthz(t *testing.T) {
	hub := NewHub()
	ctx, cancel := context.WithCancel(context.Background())

	srvDone := make(chan struct{})
	go func() {
		defer close(srvDone)
		Run(ctx, quietLogger(), "127.0.0.1:0", hub)
	}()

	// We can't read the chosen port from Run (it owns the listener), so this
	// test validates the shutdown path: cancel and require the goroutine returns
	// promptly.
	cancel()
	select {
	case <-srvDone:
	case <-time.After(httpShutdownTimeout + 2*time.Second):
		t.Fatal("Run did not return after context cancel")
	}
}

// A client disconnect must make the handler observe ctx.Done() and unregister
// its subscription (SubscriberCount returns to 0).
func TestEventStream_ClientDisconnectStopsHandler(t *testing.T) {
	hub := NewHub()
	srv := httptest.NewServer(NewServer(hub, quietLogger()).Handler())
	defer srv.Close()

	ctx, cancel := context.WithCancel(context.Background())
	req, _ := http.NewRequestWithContext(ctx, http.MethodGet, srv.URL+"/api/events/stream", nil)
	resp, err := http.DefaultClient.Do(req)
	if err != nil {
		t.Fatal(err)
	}
	waitForSubscribers(t, hub, 1)

	// Disconnect the client; the handler must observe ctx.Done() and
	// unregister its subscription (SubscriberCount returns to 0).
	cancel()
	_ = resp.Body.Close()

	deadline := time.Now().Add(2 * time.Second)
	for time.Now().Before(deadline) {
		if hub.SubscriberCount() == 0 {
			return
		}
		time.Sleep(10 * time.Millisecond)
	}
	t.Fatalf("handler did not unregister on disconnect; subs=%d", hub.SubscriberCount())
}

// waitForSubscribers blocks until the hub reports at least n subscribers or the
// test deadline elapses.
func waitForSubscribers(t *testing.T, h *Hub, n int) {
	t.Helper()
	deadline := time.Now().Add(2 * time.Second)
	for time.Now().Before(deadline) {
		if h.SubscriberCount() >= n {
			return
		}
		time.Sleep(5 * time.Millisecond)
	}
	t.Fatalf("hub never reached %d subscribers (have %d)", n, h.SubscriberCount())
}

// readSSEData reads the response stream until it finds the first `data: ` line
// and returns the payload after the prefix. Keepalive comment lines (`: ...`)
// are skipped.
func readSSEData(t *testing.T, body io.Reader) string {
	t.Helper()
	sc := bufio.NewScanner(body)
	sc.Buffer(make([]byte, 64*1024), 1024*1024)
	for sc.Scan() {
		line := sc.Text()
		if strings.HasPrefix(line, "data: ") {
			return strings.TrimPrefix(line, "data: ")
		}
	}
	if err := sc.Err(); err != nil {
		t.Fatalf("scan body: %v", err)
	}
	t.Fatal("stream ended before a data: line was seen")
	return ""
}
