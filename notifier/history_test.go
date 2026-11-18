package main

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"log/slog"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"sync"
	"testing"
	"time"

	"github.com/mihai-chiorean/dwellfsm"
	"github.com/mihai-chiorean/deepstream-swift-detector/notifier/eventfeed"
	"github.com/mihai-chiorean/deepstream-swift-detector/notifier/protocol"
)

func testLogger() *slog.Logger {
	return slog.New(slog.NewTextHandler(io.Discard, nil))
}

// writeJSONL writes events as JSONL to path (one protocol.EventJSON per line).
func writeJSONL(t *testing.T, path string, evs []protocol.EventJSON) {
	t.Helper()
	f, err := os.Create(path)
	if err != nil {
		t.Fatalf("create %s: %v", path, err)
	}
	defer f.Close()
	for _, e := range evs {
		b, err := json.Marshal(e)
		if err != nil {
			t.Fatalf("marshal: %v", err)
		}
		if _, err := f.Write(append(b, '\n')); err != nil {
			t.Fatalf("write: %v", err)
		}
	}
}

// readJSONL reads a JSONL event log back into a slice.
func readJSONL(t *testing.T, path string) []protocol.EventJSON {
	t.Helper()
	s, err := newEventStore(path, testLogger())
	if err != nil {
		t.Fatalf("newEventStore: %v", err)
	}
	// rotate already ran in newEventStore; read the current on-disk contents.
	s.mu.Lock()
	defer s.mu.Unlock()
	got, err := s.readAllLocked(time.Time{})
	if err != nil {
		t.Fatalf("readAllLocked: %v", err)
	}
	return got
}

func TestEventStore_AppendRoundTrip(t *testing.T) {
	dir := t.TempDir()
	path := filepath.Join(dir, "sub", "events.jsonl") // sub dir must be created
	s, err := newEventStore(path, testLogger())
	if err != nil {
		t.Fatalf("newEventStore: %v", err)
	}
	go s.run()

	now := time.Now().UTC().Truncate(time.Second)
	for i := 0; i < 3; i++ {
		s.Append(dwellfsm.Event{
			At:       now.Add(time.Duration(i) * time.Second),
			Kind:     dwellfsm.EventGone,
			StreamID: personStreamID,
		})
	}
	// Stop performs a final synchronous drain, so every Append above is on disk
	// by the time it returns.
	s.Stop()

	got := readJSONL(t, path)
	if len(got) != 3 {
		t.Fatalf("appended 3, read back %d", len(got))
	}
	for _, e := range got {
		if e.Kind != protocol.KindGone {
			t.Fatalf("kind = %q, want %q", e.Kind, protocol.KindGone)
		}
	}
}

func TestEventStore_RotateByAge(t *testing.T) {
	dir := t.TempDir()
	path := filepath.Join(dir, "events.jsonl")
	now := time.Now().UTC()

	old := protocol.EventJSON{Kind: protocol.KindGone, At: now.Add(-40 * 24 * time.Hour).Format(time.RFC3339Nano)}
	recent := protocol.EventJSON{Kind: protocol.KindGone, At: now.Add(-1 * time.Hour).Format(time.RFC3339Nano)}
	writeJSONL(t, path, []protocol.EventJSON{old, recent})

	// newEventStore rotates on construction: the 40-day-old event must be gone.
	got := readJSONL(t, path)
	if len(got) != 1 {
		t.Fatalf("after age rotate: %d events, want 1", len(got))
	}
	if got[0].At != recent.At {
		t.Fatalf("kept the wrong event: %q", got[0].At)
	}
}

func TestEventStore_RotateByCount(t *testing.T) {
	dir := t.TempDir()
	path := filepath.Join(dir, "events.jsonl")
	now := time.Now().UTC()

	// Write historyMaxEvents+50 recent events; rotation must keep the newest
	// historyMaxEvents.
	total := historyMaxEvents + 50
	evs := make([]protocol.EventJSON, total)
	for i := range evs {
		evs[i] = protocol.EventJSON{
			Kind:     protocol.KindPresent,
			Sequence: uint64(i),
			At:       now.Add(time.Duration(i) * time.Second).Format(time.RFC3339Nano),
		}
	}
	writeJSONL(t, path, evs)

	got := readJSONL(t, path)
	if len(got) != historyMaxEvents {
		t.Fatalf("after count rotate: %d events, want %d", len(got), historyMaxEvents)
	}
	// The oldest 50 must have been dropped: first kept sequence is 50.
	if got[0].Sequence != 50 {
		t.Fatalf("oldest kept sequence = %d, want 50", got[0].Sequence)
	}
}

func TestEventStore_RotateSkipsMalformed(t *testing.T) {
	dir := t.TempDir()
	path := filepath.Join(dir, "events.jsonl")
	if err := os.WriteFile(path, []byte("{not json}\n{\"kind\":\"gone\",\"at\":\""+
		time.Now().UTC().Format(time.RFC3339Nano)+"\"}\n\n"), 0o644); err != nil {
		t.Fatalf("write: %v", err)
	}
	got := readJSONL(t, path)
	if len(got) != 1 {
		t.Fatalf("malformed-tolerant read: %d events, want 1", len(got))
	}
}

func newHistoryTestServer(t *testing.T, evs []protocol.EventJSON) *eventStore {
	t.Helper()
	dir := t.TempDir()
	path := filepath.Join(dir, "events.jsonl")
	writeJSONL(t, path, evs)
	s, err := newEventStore(path, testLogger())
	if err != nil {
		t.Fatalf("newEventStore: %v", err)
	}
	return s
}

func TestServeHistory_NewestFirstAndLimit(t *testing.T) {
	now := time.Now().UTC()
	evs := make([]protocol.EventJSON, 5)
	for i := range evs {
		evs[i] = protocol.EventJSON{
			Kind:     protocol.KindGone,
			Sequence: uint64(i),
			At:       now.Add(time.Duration(i) * time.Minute).Format(time.RFC3339Nano),
		}
	}
	s := newHistoryTestServer(t, evs)

	rec := httptest.NewRecorder()
	req := httptest.NewRequest(http.MethodGet, "/api/events/history?limit=3", nil)
	s.serveHistory(rec, req)

	if rec.Code != http.StatusOK {
		t.Fatalf("status = %d, want 200", rec.Code)
	}
	var got []protocol.EventJSON
	if err := json.Unmarshal(rec.Body.Bytes(), &got); err != nil {
		t.Fatalf("unmarshal body: %v", err)
	}
	if len(got) != 3 {
		t.Fatalf("limit=3 returned %d events", len(got))
	}
	// Newest first: sequences 4, 3, 2.
	if got[0].Sequence != 4 || got[1].Sequence != 3 || got[2].Sequence != 2 {
		t.Fatalf("not newest-first: %d %d %d", got[0].Sequence, got[1].Sequence, got[2].Sequence)
	}
}

func TestServeHistory_SinceFilter(t *testing.T) {
	now := time.Now().UTC()
	evs := []protocol.EventJSON{
		{Kind: protocol.KindGone, Sequence: 1, At: now.Add(-3 * time.Hour).Format(time.RFC3339Nano)},
		{Kind: protocol.KindGone, Sequence: 2, At: now.Add(-30 * time.Minute).Format(time.RFC3339Nano)},
	}
	s := newHistoryTestServer(t, evs)

	since := now.Add(-1 * time.Hour).Format(time.RFC3339)
	rec := httptest.NewRecorder()
	req := httptest.NewRequest(http.MethodGet, "/api/events/history?since="+since, nil)
	s.serveHistory(rec, req)

	var got []protocol.EventJSON
	if err := json.Unmarshal(rec.Body.Bytes(), &got); err != nil {
		t.Fatalf("unmarshal: %v", err)
	}
	if len(got) != 1 || got[0].Sequence != 2 {
		t.Fatalf("since filter: got %d events (want 1, seq 2)", len(got))
	}
}

func TestServeHistory_BadParams(t *testing.T) {
	s := newHistoryTestServer(t, nil)
	for _, q := range []string{"?since=not-a-time", "?limit=0", "?limit=abc"} {
		rec := httptest.NewRecorder()
		req := httptest.NewRequest(http.MethodGet, "/api/events/history"+q, nil)
		s.serveHistory(rec, req)
		if rec.Code != http.StatusBadRequest {
			t.Fatalf("%s: status = %d, want 400", q, rec.Code)
		}
	}
}

func TestHistorySink_TeesToStore(t *testing.T) {
	dir := t.TempDir()
	path := filepath.Join(dir, "events.jsonl")
	s, err := newEventStore(path, testLogger())
	if err != nil {
		t.Fatalf("newEventStore: %v", err)
	}
	go s.run()

	sink := historySink(s)
	sink.OnEvent(dwellfsm.Event{At: time.Now().UTC(), Kind: dwellfsm.EventPresent, StreamID: bikeStreamID})
	sink.OnEvent(dwellfsm.Event{At: time.Now().UTC(), Kind: dwellfsm.EventGone, StreamID: bikeStreamID})

	s.Stop()

	if got := readJSONL(t, path); len(got) != 2 {
		t.Fatalf("historySink teed %d events, want 2", len(got))
	}
}

// TestEventStore_StopDrainsFinalAppend proves the store's final synchronous
// drain persists an event appended right before Stop — the pinned-
// clip amendment appended by the last worker at shutdown must never be lost.
func TestEventStore_StopDrainsFinalAppend(t *testing.T) {
	path := filepath.Join(t.TempDir(), "events.jsonl")
	s, err := newEventStore(path, testLogger())
	if err != nil {
		t.Fatalf("newEventStore: %v", err)
	}
	go s.run()

	// Append a "shutdown amendment" and immediately Stop. Stop's final drain must
	// flush it before returning.
	amendID := "b#gone#pinned-amendment"
	s.Append(dwellfsm.Event{
		At:       time.Now().UTC(),
		Kind:     dwellfsm.EventGone,
		StreamID: bikeStreamID,
		EventID:  amendID,
		Metadata: map[string]string{"clip.pinned": "true"},
	})
	s.Stop()

	got := readJSONL(t, path)
	var found bool
	for _, e := range got {
		if e.EventID == amendID && e.Metadata["clip.pinned"] == "true" {
			found = true
		}
	}
	if !found {
		t.Fatalf("shutdown amendment lost: Stop did not drain it (%d records on disk)", len(got))
	}
}

// TestEventStore_ShutdownOrdering_PinnerBeforeStore proves the main shutdown
// ordering: a pin worker that appends its amendment survives to the
// JSONL when pinner.Stop() is awaited BEFORE store.Stop(). It exercises the real
// pinner against a fake mediamtx so the amendment is produced by the same async
// path production uses.
func TestEventStore_ShutdownOrdering_PinnerBeforeStore(t *testing.T) {
	path := filepath.Join(t.TempDir(), "events.jsonl")
	store, err := newEventStore(path, testLogger())
	if err != nil {
		t.Fatalf("newEventStore: %v", err)
	}
	go store.run()

	fake := newFakeMediamtx(buildMvhdMP4(30, 1000))
	p, dir := newTestPinner(t, fake, store)

	ev := testEvent()
	p.Pin(ev, time.Now(), 30*time.Second, false)

	// The worker fetches, writes the .mp4, and Appends its amendment. Wait for the
	// pinned file to appear so the worker has definitely queued its amendment on
	// the store channel — modelling a pin that completes inside the drain window.
	waitForFile(t, dir)

	// Mirror main's shutdown ordering: drain the pinner (its worker has queued the
	// store.Append amendment), THEN stop the store (final synchronous drain). The
	// queued amendment must survive to disk. If store.Stop drained on the same
	// edge that cancelled the worker (the pre-fix bug), a later-queued amendment
	// could be lost; here Stop's final synchronous drain guarantees it persists.
	p.Stop()
	store.Stop()

	got := readJSONL(t, path)
	var amended bool
	for _, e := range got {
		if e.EventID == ev.EventID && e.Metadata[clipMetaPinned] == "true" {
			amended = true
		}
	}
	if !amended {
		t.Fatalf("pinned-clip amendment lost at shutdown: store drained before the worker appended (%d records)", len(got))
	}
}

func TestRunEventServer_HistoryRoute(t *testing.T) {
	now := time.Now().UTC()
	s := newHistoryTestServer(t, []protocol.EventJSON{
		{Kind: protocol.KindGone, Sequence: 1, At: now.Add(-10 * time.Minute).Format(time.RFC3339Nano)},
	})

	// Mount the same mux runEventServer builds and hit it via httptest.
	hub := eventfeed.NewHub()
	mux := http.NewServeMux()
	mux.Handle("/", eventfeed.NewServer(hub, testLogger()).Handler())
	mux.HandleFunc("GET /api/events/history", s.serveHistory)
	srv := httptest.NewServer(mux)
	defer srv.Close()

	resp, err := http.Get(srv.URL + "/api/events/history?limit=10")
	if err != nil {
		t.Fatalf("GET history: %v", err)
	}
	defer resp.Body.Close()
	if resp.StatusCode != http.StatusOK {
		t.Fatalf("status = %d, want 200", resp.StatusCode)
	}
	var got []protocol.EventJSON
	if err := json.NewDecoder(resp.Body).Decode(&got); err != nil {
		t.Fatalf("decode: %v", err)
	}
	if len(got) != 1 || got[0].Sequence != 1 {
		t.Fatalf("history route returned %d events (want 1, seq 1)", len(got))
	}

	// Health endpoint from the vendored handler must also be reachable.
	hresp, err := http.Get(srv.URL + "/healthz")
	if err != nil {
		t.Fatalf("GET healthz: %v", err)
	}
	defer hresp.Body.Close()
	if hresp.StatusCode != http.StatusOK {
		t.Fatalf("healthz status = %d, want 200", hresp.StatusCode)
	}
}

func TestServeHistory_EmptyStore(t *testing.T) {
	s := newHistoryTestServer(t, nil)
	rec := httptest.NewRecorder()
	req := httptest.NewRequest(http.MethodGet, "/api/events/history", nil)
	s.serveHistory(rec, req)
	if rec.Code != http.StatusOK {
		t.Fatalf("status = %d, want 200", rec.Code)
	}
	if got := rec.Body.String(); got != "[]" {
		t.Fatalf("empty store body = %q, want []", got)
	}
}

func TestEventStore_StopRejectsLateAppendsAndDrainsAccepted(t *testing.T) {
	path := filepath.Join(t.TempDir(), "events.jsonl")
	s, err := newEventStore(path, testLogger())
	if err != nil {
		t.Fatalf("newEventStore: %v", err)
	}
	go s.run()

	accepted := make(chan string, 201)
	first := protocol.EventJSON{EventID: "accepted-before-stop", At: time.Now().UTC().Format(time.RFC3339Nano)}
	if !s.appendJSON(first) {
		t.Fatal("initial append unexpectedly rejected")
	}
	accepted <- first.EventID

	start := make(chan struct{})
	var appenders sync.WaitGroup
	for i := 0; i < 200; i++ {
		appenders.Add(1)
		go func(i int) {
			defer appenders.Done()
			<-start
			id := fmt.Sprintf("racing-%d", i)
			if s.appendJSON(protocol.EventJSON{EventID: id, At: time.Now().UTC().Format(time.RFC3339Nano)}) {
				accepted <- id
			}
		}(i)
	}
	stopDone := make(chan struct{})
	go func() {
		<-start
		s.Stop()
		close(stopDone)
	}()
	close(start)
	appenders.Wait()
	<-stopDone
	close(accepted)

	if s.appendJSON(protocol.EventJSON{EventID: "late"}) {
		t.Fatal("append after Stop was admitted")
	}
	ctx, cancel := context.WithTimeout(context.Background(), time.Second)
	defer cancel()
	if err := s.appendJSONDurable(ctx, protocol.EventJSON{EventID: "late-durable"}); !errors.Is(err, errHistoryStopped) {
		t.Fatalf("durable append after Stop error=%v, want errHistoryStopped", err)
	}

	s.mu.Lock()
	persisted, err := s.readAllLocked(time.Time{})
	s.mu.Unlock()
	if err != nil {
		t.Fatalf("read history: %v", err)
	}
	persistedIDs := make(map[string]bool, len(persisted))
	for _, ev := range persisted {
		persistedIDs[ev.EventID] = true
	}
	for id := range accepted {
		if !persistedIDs[id] {
			t.Fatalf("accepted append %q was not drained", id)
		}
	}
}

func TestHistorySnapshotDoesNotBlockWriterAndHasStableBoundary(t *testing.T) {
	path := filepath.Join(t.TempDir(), "events.jsonl")
	original := protocol.EventJSON{EventID: "snapshot", At: time.Now().UTC().Format(time.RFC3339Nano)}
	writeJSONL(t, path, []protocol.EventJSON{original})
	s, err := newEventStore(path, testLogger())
	if err != nil {
		t.Fatalf("newEventStore: %v", err)
	}

	f, size, err := s.openHistorySnapshot()
	if err != nil {
		t.Fatalf("open snapshot: %v", err)
	}
	defer f.Close()

	writeDone := make(chan error, 1)
	go func() {
		writeDone <- s.writeLine(protocol.EventJSON{
			EventID: "appended-after-snapshot",
			At:      time.Now().UTC().Format(time.RFC3339Nano),
		})
	}()
	select {
	case err := <-writeDone:
		if err != nil {
			t.Fatalf("concurrent write: %v", err)
		}
	case <-time.After(time.Second):
		t.Fatal("writer blocked while snapshot remained open")
	}

	snapshotRecords, err := scanHistory(io.NewSectionReader(f, 0, size), time.Time{})
	if err != nil {
		t.Fatalf("scan snapshot: %v", err)
	}
	if len(snapshotRecords) != 1 || snapshotRecords[0].EventID != original.EventID {
		t.Fatalf("snapshot boundary changed after append: %+v", snapshotRecords)
	}
}
