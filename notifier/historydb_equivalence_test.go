package main

import (
	"context"
	"encoding/json"
	"io"
	"net/http"
	"net/http/httptest"
	"path/filepath"
	"reflect"
	"strings"
	"testing"
	"time"

	"github.com/mihai-chiorean/deepstream-swift-detector/notifier/eventfeed"
	"github.com/mihai-chiorean/deepstream-swift-detector/notifier/protocol"
)

// Switching the default backend to SQLite requires the dashboard proxy and UI to need
// zero changes: the SQLite backend's HTTP responses must be identical to the
// JSONL backend's. These tests run the same record sequence through BOTH
// backends and compare the served bytes.
//
// One divergence is intentional and asserted explicitly rather than papered
// over: the JSONL fold advances a folded record's `at` to its newest amendment
// (defect 5 — a late description reorders the History tab), while the SQLite
// schema pins `at` to the original event time. Sequences without amendments
// must therefore serve byte-identical JSON; amended sequences must agree on
// everything except the deliberately fixed `at`.

func jsonUnmarshal(b []byte, v any) error { return json.Unmarshal(b, v) }

func doServeHistory(t *testing.T, s historyStore, target string) *httptest.ResponseRecorder {
	t.Helper()
	rec := httptest.NewRecorder()
	s.serveHistory(rec, httptest.NewRequest(http.MethodGet, target, nil))
	return rec
}

func doServePending(t *testing.T, s historyStore, target string) *httptest.ResponseRecorder {
	t.Helper()
	rec := httptest.NewRecorder()
	s.servePendingDescription(rec, httptest.NewRequest(http.MethodGet, target, nil))
	return rec
}

// newBackendPair returns a JSONL store and a SQLite store, both with running
// writers, cleaned up in test order.
func newBackendPair(t *testing.T) (*eventStore, *sqliteEventStore) {
	t.Helper()
	js, err := newEventStore(filepath.Join(t.TempDir(), "events.jsonl"), testLogger())
	if err != nil {
		t.Fatalf("newEventStore: %v", err)
	}
	go js.run()
	t.Cleanup(js.Stop)
	ss := newSQLiteTestStore(t)
	return js, ss
}

func appendBoth(t *testing.T, js *eventStore, ss *sqliteEventStore, evs ...protocol.EventJSON) {
	t.Helper()
	for _, ev := range evs {
		if !js.appendJSON(ev) {
			t.Fatalf("jsonl append rejected: %s", ev.EventID)
		}
		if !ss.appendJSON(ev) {
			t.Fatalf("sqlite append rejected: %s", ev.EventID)
		}
	}
}

func equivalenceSequence(now time.Time) []protocol.EventJSON {
	at := func(d time.Duration) string { return now.Add(d).UTC().Format(time.RFC3339Nano) }
	return []protocol.EventJSON{
		// Routine present edge with the full field surface.
		{EventID: "b#present#1", Kind: protocol.KindPresent, StreamID: "driveway/bike",
			Metadata: map[string]string{}, At: at(-2 * time.Hour), EMA: 0.91, Raw: 1, Sequence: 41, ConfigRev: "r7"},
		// Alert-class person_at_bike.
		{EventID: "p#alert#1", Kind: protocol.KindPresent, StreamID: "driveway/person",
			Metadata: map[string]string{"alert": alertPersonAtBike, "path": "buffer"},
			At:       at(-90 * time.Minute), EMA: 0.7, Raw: 1, Sequence: 42, ConfigRev: "r7"},
		// Clip-bearing GONE (alert by clip range, no alert marker).
		{EventID: "b#gone#1", Kind: protocol.KindGone, StreamID: "driveway/bike",
			Metadata: map[string]string{clipMetaT1: now.Add(-61 * time.Minute).UTC().Format(time.RFC3339),
				clipMetaT2: now.Add(-59 * time.Minute).UTC().Format(time.RFC3339)},
			At: at(-time.Hour), EMA: 0.05, Raw: 0, Sequence: 43, ConfigRev: "r7"},
		// Nil metadata must serve as {} on both.
		{EventID: "b#absent#1", Kind: protocol.KindAbsent, StreamID: "driveway/bike", At: at(-30 * time.Minute)},
		// A sub-second fraction exercises the RFC3339Nano round trip.
		{EventID: "b#present#2", Kind: protocol.KindPresent, StreamID: "driveway/bike",
			Metadata: map[string]string{}, At: now.Add(-20*time.Minute - 500*time.Millisecond).UTC().Format(time.RFC3339Nano)},
		// An identical-timestamp pair exercises the newest-first tie-break
		// (JSONL: stable first-seen order; SQLite: rowid order).
		{EventID: "tie-a", Kind: protocol.KindPresent, StreamID: "driveway/person",
			Metadata: map[string]string{}, At: at(-10 * time.Minute)},
		{EventID: "tie-b", Kind: protocol.KindPresent, StreamID: "driveway/person",
			Metadata: map[string]string{}, At: at(-10 * time.Minute)},
	}
}

func TestHistoryBackends_ServeIdenticalBytes(t *testing.T) {
	js, ss := newBackendPair(t)
	now := time.Now()
	appendBoth(t, js, ss, equivalenceSequence(now)...)
	// Stop both: the final synchronous drain flushes everything, and both
	// backends keep serving reads after Stop.
	js.Stop()
	ss.Stop()

	targets := []string{
		"/api/events/history",
		"/api/events/history?limit=3",
		"/api/events/history?limit=1000",
		// An exact-timestamp since bound must be inclusive on both.
		"/api/events/history?since=" + now.Add(-time.Hour).UTC().Format(time.RFC3339),
		"/api/events/history?since=" + now.Add(-25*time.Hour).UTC().Format(time.RFC3339) + "&limit=2",
	}
	for _, target := range targets {
		jr := doServeHistory(t, js, target)
		sr := doServeHistory(t, ss, target)
		if jr.Code != sr.Code {
			t.Fatalf("%s: status jsonl=%d sqlite=%d", target, jr.Code, sr.Code)
		}
		if jc, sc := jr.Header().Get("Content-Type"), sr.Header().Get("Content-Type"); jc != sc {
			t.Fatalf("%s: content-type jsonl=%q sqlite=%q", target, jc, sc)
		}
		if jr.Body.String() != sr.Body.String() {
			t.Fatalf("%s: served bytes differ\njsonl:  %s\nsqlite: %s", target, jr.Body.String(), sr.Body.String())
		}
	}

	// The pending-description queue (undescribed alert-class work) must also
	// serve byte-identically for this amendment-free sequence.
	jr := doServePending(t, js, "/api/events/pending-description")
	sr := doServePending(t, ss, "/api/events/pending-description")
	if jr.Code != sr.Code || jr.Body.String() != sr.Body.String() {
		t.Fatalf("pending queues differ (jsonl=%d sqlite=%d)\njsonl:  %s\nsqlite: %s",
			jr.Code, sr.Code, jr.Body.String(), sr.Body.String())
	}
	var pendingIDs []string
	var pending []protocol.EventJSON
	if err := jsonUnmarshal(jr.Body.Bytes(), &pending); err != nil {
		t.Fatalf("unmarshal pending: %v", err)
	}
	for _, ev := range pending {
		pendingIDs = append(pendingIDs, ev.EventID)
	}
	if want := []string{"b#gone#1", "p#alert#1"}; !reflect.DeepEqual(pendingIDs, want) {
		t.Fatalf("pending ids=%v, want %v", pendingIDs, want)
	}
}

func TestHistoryBackends_DescriptionFailureAndRetryStayEquivalent(t *testing.T) {
	js, ss := newBackendPair(t)
	now := time.Now().UTC()
	original := alertRecord("description-job", alertInteraction, now.Add(-time.Minute), nil)
	for _, store := range []historyStore{js, ss} {
		if err := store.appendJSONDurable(context.Background(), original); err != nil {
			t.Fatalf("append original: %v", err)
		}
		orig, ok := store.newestRecord(original.EventID)
		if !ok {
			t.Fatal("original missing after durable append")
		}
		if _, err := appendDescriptionState(context.Background(), store, nil, orig,
			descriptionStatusFailed, 3, "vlm_output_length", "qwen-test", now); err != nil {
			t.Fatalf("append failed state: %v", err)
		}
	}
	for name, store := range map[string]historyStore{"jsonl": js, "sqlite": ss} {
		pending, err := store.pendingDescriptions(now.Add(-time.Hour))
		if err != nil {
			t.Fatalf("%s pending failed state: %v", name, err)
		}
		if len(pending) != 0 {
			t.Fatalf("%s terminal failed state remained pending: %+v", name, pending)
		}
	}
	if got := sqliteCount(t, ss, `SELECT described FROM events WHERE event_id = 'description-job'`); got != 1 {
		t.Fatalf("sqlite terminal marker=%d, want 1", got)
	}

	for _, store := range []historyStore{js, ss} {
		orig, _ := store.newestRecord(original.EventID)
		if _, err := appendDescriptionState(context.Background(), store, nil, orig,
			descriptionStatusPending, 0, "none", "qwen-test", now.Add(time.Second)); err != nil {
			t.Fatalf("append retry state: %v", err)
		}
	}
	for name, store := range map[string]historyStore{"jsonl": js, "sqlite": ss} {
		pending, err := store.pendingDescriptions(now.Add(-time.Hour))
		if err != nil {
			t.Fatalf("%s pending retry state: %v", name, err)
		}
		if len(pending) != 1 || pending[0].EventID != original.EventID {
			t.Fatalf("%s manual retry queue=%+v", name, pending)
		}
	}
}

// TestHistoryBackends_ImportedLegacyServesIdentical compares serving from a
// pre-existing legacy JSONL file: the JSONL store reads it in place, the
// SQLite store imports it once. The file carries only original
// records (including one with no event_id, which must serve event_id:"" on
// both) so the responses must be byte-identical.
func TestHistoryBackends_ImportedLegacyServesIdentical(t *testing.T) {
	now := time.Now().UTC()
	legacy := []protocol.EventJSON{
		{EventID: "old-1", Kind: protocol.KindGone, StreamID: "driveway/bike",
			Metadata: map[string]string{clipMetaT1: now.Add(-3 * time.Hour).Format(time.RFC3339)},
			At:       now.Add(-3 * time.Hour).Format(time.RFC3339Nano), EMA: 0.1, Raw: 0, Sequence: 9, ConfigRev: "r1"},
		{Kind: protocol.KindAbsent, StreamID: "driveway/bike", Metadata: map[string]string{"legacy": "1"},
			At: now.Add(-2 * time.Hour).Format(time.RFC3339Nano)},
		{EventID: "old-2", Kind: protocol.KindPresent, StreamID: "driveway/person",
			Metadata: map[string]string{}, At: now.Add(-time.Hour).Format(time.RFC3339Nano)},
	}
	jsonlDir := t.TempDir()
	jsonlPath := filepath.Join(jsonlDir, "events.jsonl")
	writeJSONL(t, jsonlPath, legacy)
	js, err := newEventStore(jsonlPath, testLogger())
	if err != nil {
		t.Fatalf("newEventStore: %v", err)
	}

	importDir := t.TempDir()
	importSrc := filepath.Join(importDir, "events.jsonl")
	writeJSONL(t, importSrc, legacy)
	ss, err := newSQLiteEventStore(filepath.Join(importDir, "events.db"), importSrc, testLogger())
	if err != nil {
		t.Fatalf("newSQLiteEventStore: %v", err)
	}
	t.Cleanup(func() { _ = ss.db.Close() })

	for _, target := range []string{
		"/api/events/history?since=" + now.Add(-24*time.Hour).Format(time.RFC3339),
		"/api/events/history?limit=2&since=" + now.Add(-24*time.Hour).Format(time.RFC3339),
	} {
		jr := doServeHistory(t, js, target)
		sr := doServeHistory(t, ss, target)
		if jr.Code != sr.Code || jr.Body.String() != sr.Body.String() {
			t.Fatalf("%s: jsonl=(%d,%s) sqlite=(%d,%s)", target, jr.Code, jr.Body.String(), sr.Code, sr.Body.String())
		}
	}
}

func TestHistoryBackends_EmptyStoreServesIdenticalBytes(t *testing.T) {
	js, ss := newBackendPair(t)
	js.Stop()
	ss.Stop()
	jr := doServeHistory(t, js, "/api/events/history")
	sr := doServeHistory(t, ss, "/api/events/history")
	if jr.Code != 200 || sr.Code != 200 {
		t.Fatalf("empty store status jsonl=%d sqlite=%d", jr.Code, sr.Code)
	}
	if jr.Body.String() != "[]" || sr.Body.String() != "[]" {
		t.Fatalf("empty store bodies jsonl=%q sqlite=%q, want [] on both", jr.Body.String(), sr.Body.String())
	}
}

func TestHistoryBackends_BadRequestsServeIdenticalBytes(t *testing.T) {
	js, ss := newBackendPair(t)
	js.Stop()
	ss.Stop()
	for _, target := range []string{
		"/api/events/history?since=not-a-time",
		"/api/events/history?limit=0",
		"/api/events/history?limit=abc",
	} {
		jr := doServeHistory(t, js, target)
		sr := doServeHistory(t, ss, target)
		if jr.Code != http.StatusBadRequest || sr.Code != jr.Code || jr.Body.String() != sr.Body.String() {
			t.Fatalf("%s: jsonl=(%d,%q) sqlite=(%d,%q)", target, jr.Code, jr.Body.String(), sr.Code, sr.Body.String())
		}
	}
	jr := doServePending(t, js, "/api/events/pending-description?since=nope")
	sr := doServePending(t, ss, "/api/events/pending-description?since=nope")
	if jr.Code != http.StatusBadRequest || sr.Code != jr.Code || jr.Body.String() != sr.Body.String() {
		t.Fatalf("pending bad since: jsonl=(%d,%q) sqlite=(%d,%q)", jr.Code, jr.Body.String(), sr.Code, sr.Body.String())
	}
}

// patchServer mounts a store's PATCH route the way runEventServer does, so the
// {event_id} path value is populated as in production.
func patchServer(t *testing.T, s historyStore, hub *eventfeed.Hub) *httptest.Server {
	t.Helper()
	mux := http.NewServeMux()
	mux.HandleFunc("PATCH /api/events/{event_id}/description", s.servePatchDescription(hub))
	mux.HandleFunc("GET /api/events/pending-description", s.servePendingDescription)
	srv := httptest.NewServer(mux)
	t.Cleanup(srv.Close)
	return srv
}

func doPatch(t *testing.T, srv *httptest.Server, id, body string) (*http.Response, []byte) {
	t.Helper()
	req, _ := http.NewRequest(http.MethodPatch, srv.URL+"/api/events/"+id+"/description", strings.NewReader(body))
	resp, err := http.DefaultClient.Do(req)
	if err != nil {
		t.Fatalf("PATCH %s: %v", id, err)
	}
	defer resp.Body.Close()
	body2, err := io.ReadAll(resp.Body)
	if err != nil {
		t.Fatalf("read PATCH body: %v", err)
	}
	return resp, body2
}

func TestHistoryBackends_PatchContractEquivalent(t *testing.T) {
	js, ss := newBackendPair(t)
	now := time.Now().UTC()
	orig := alertRecord("evt-eq", alertTamper, now.Add(-time.Minute), map[string]string{
		clipMetaT1: now.Add(-2 * time.Minute).Format(time.RFC3339),
	})
	appendBoth(t, js, ss, orig)
	waitForDescriptionOn(t, js, "evt-eq", false) // wait until visible (queued or flushed)
	waitForDescriptionOn(t, ss, "evt-eq", false)

	jsrv := patchServer(t, js, nil)
	ssrv := patchServer(t, ss, nil)

	// Error paths must serve identical bytes.
	for _, tc := range []struct{ id, body string }{
		{"unknown-id", `{"description":"x","model":"m"}`},
		{"evt-eq", `{"description":"","model":"m"}`},
		{"evt-eq", `{not json`},
		{"evt-eq", `{"description":"x","model":"m","interaction_verifier":{"schema":"swift-edge-vision.interaction-verifier/v1","evidence":"none","likelihood":0.1,"prompt_sha256":"` + strings.Repeat("a", 64) + `"}}`},
	} {
		jresp, jbody := doPatch(t, jsrv, tc.id, tc.body)
		sresp, sbody := doPatch(t, ssrv, tc.id, tc.body)
		if jresp.StatusCode != sresp.StatusCode || string(jbody) != string(sbody) {
			t.Fatalf("PATCH %s %s: jsonl=(%d,%q) sqlite=(%d,%q)", tc.id, tc.body,
				jresp.StatusCode, jbody, sresp.StatusCode, sbody)
		}
	}

	// The success response must agree on everything except the amendment
	// timestamp both handlers stamp with their own time.Now().
	body := `{"description":"a person crouched over the bike","model":"qwen2-vl","confidence":0.82}`
	jresp, jbody := doPatch(t, jsrv, "evt-eq", body)
	sresp, sbody := doPatch(t, ssrv, "evt-eq", body)
	if jresp.StatusCode != http.StatusOK || sresp.StatusCode != http.StatusOK {
		t.Fatalf("PATCH statuses jsonl=%d sqlite=%d", jresp.StatusCode, sresp.StatusCode)
	}
	var jAmended, sAmended protocol.EventJSON
	if err := jsonUnmarshal(jbody, &jAmended); err != nil {
		t.Fatalf("unmarshal jsonl amended: %v", err)
	}
	if err := jsonUnmarshal(sbody, &sAmended); err != nil {
		t.Fatalf("unmarshal sqlite amended: %v", err)
	}
	jAmended.At, sAmended.At = "", ""
	if !reflect.DeepEqual(jAmended, sAmended) {
		t.Fatalf("amended responses differ (At excluded)\njsonl:  %+v\nsqlite: %+v", jAmended, sAmended)
	}

	// Both queues drop the described event.
	waitForDescriptionOn(t, js, "evt-eq", true)
	waitForDescriptionOn(t, ss, "evt-eq", true)
	for name, srv := range map[string]*httptest.Server{"jsonl": jsrv, "sqlite": ssrv} {
		resp, err := http.Get(srv.URL + "/api/events/pending-description")
		if err != nil {
			t.Fatalf("%s pending: %v", name, err)
		}
		var pending []protocol.EventJSON
		if err := json.NewDecoder(resp.Body).Decode(&pending); err != nil {
			resp.Body.Close()
			t.Fatalf("%s decode pending: %v", name, err)
		}
		resp.Body.Close()
		if len(pending) != 0 {
			t.Fatalf("%s: described event still pending: %+v", name, pending)
		}
	}
}

// TestHistoryBackends_AmendedFoldEquivalentModuloOrderingFix runs the full
// original→pin→description sequence through both backends and asserts the
// folded metadata and identity agree, while the served `at` diverges exactly
// the way the SQLite backend fixes: JSONL advances to the newest amendment (reordering
// the tab), SQLite keeps the original event time.
func TestHistoryBackends_AmendedFoldEquivalentModuloOrderingFix(t *testing.T) {
	js, ss := newBackendPair(t)
	base := time.Now().UTC().Add(-2 * time.Hour)
	orig := alertRecord("straddle", alertTamper, base, map[string]string{
		clipMetaT1: base.Format(time.RFC3339), "path": "posture",
	})
	newer := protocol.EventJSON{EventID: "later-routine", Kind: protocol.KindPresent,
		StreamID: "driveway/bike", Metadata: map[string]string{},
		At: base.Add(30 * time.Minute).Format(time.RFC3339Nano)}
	pin := protocol.EventJSON{EventID: "straddle", Kind: protocol.KindPresent,
		At:       time.Now().UTC().Format(time.RFC3339Nano), // the LATE amendment
		Metadata: map[string]string{clipMetaPinned: "true"}}
	appendBoth(t, js, ss, orig, newer, pin)
	js.Stop()
	ss.Stop()

	since := base.Add(-time.Hour).Format(time.RFC3339)
	jEvents := serveHistoryJSON(t, js, "/api/events/history?since="+since)
	sEvents := serveHistoryJSON(t, ss, "/api/events/history?since="+since)
	if len(jEvents) != 2 || len(sEvents) != 2 {
		t.Fatalf("event counts jsonl=%d sqlite=%d, want 2", len(jEvents), len(sEvents))
	}

	// JSONL: the late pin advanced the alert's At past the routine edge —
	// the alert jumps to the top (defect 5). SQLite: original order holds.
	if jEvents[0].EventID != "straddle" {
		t.Fatalf("jsonl fold no longer advances At — first=%s (test premise changed?)", jEvents[0].EventID)
	}
	if sEvents[0].EventID != "later-routine" || sEvents[1].EventID != "straddle" {
		t.Fatalf("sqlite history reordered by late amendment: [%s, %s]", sEvents[0].EventID, sEvents[1].EventID)
	}
	if sEvents[1].At != orig.At {
		t.Fatalf("sqlite served At=%q, want original %q", sEvents[1].At, orig.At)
	}

	// Folded metadata and identity agree exactly.
	jFold := jEvents[0]
	sFold := sEvents[1]
	if !reflect.DeepEqual(jFold.Metadata, sFold.Metadata) {
		t.Fatalf("folded metadata differs\njsonl:  %v\nsqlite: %v", jFold.Metadata, sFold.Metadata)
	}
	jFold.At, sFold.At = "", ""
	if !reflect.DeepEqual(jFold, sFold) {
		t.Fatalf("folded records differ (At excluded)\njsonl:  %+v\nsqlite: %+v", jFold, sFold)
	}

	// The straddle contract (fold-before-filter) holds on both: an original
	// outside the pending window whose footage (clip.t1) is out of retention
	// is excluded, while the in-window semantics match pendingDescriptions'
	// jsonl behavior byte-for-byte earlier. Here the original is 2h old with
	// clip.t1 2h old, inside the 24h default: both must list it (undescribed).
	jPending, err := js.pendingDescriptions(time.Now().Add(-descriptionMaxAge))
	if err != nil {
		t.Fatalf("jsonl pending: %v", err)
	}
	sPending, err := ss.pendingDescriptions(time.Now().Add(-descriptionMaxAge))
	if err != nil {
		t.Fatalf("sqlite pending: %v", err)
	}
	if len(jPending) != 1 || len(sPending) != 1 || jPending[0].EventID != "straddle" || sPending[0].EventID != "straddle" {
		t.Fatalf("pending queues disagree: jsonl=%d sqlite=%d", len(jPending), len(sPending))
	}
	if !reflect.DeepEqual(jPending[0].Metadata, sPending[0].Metadata) {
		t.Fatalf("pending folded metadata differs\njsonl:  %v\nsqlite: %v", jPending[0].Metadata, sPending[0].Metadata)
	}
}

// waitForDescriptionOn generalizes description_test's waitForDescription over
// the backend seam: wants=false waits for the record to exist, wants=true for
// a non-empty description.
func waitForDescriptionOn(t *testing.T, s historyStore, id string, wantDescribed bool) {
	t.Helper()
	deadline := time.Now().Add(2 * time.Second)
	for time.Now().Before(deadline) {
		if ev, ok := s.newestRecord(id); ok && (!wantDescribed || hasDescription(ev)) {
			return
		}
		time.Sleep(10 * time.Millisecond)
	}
	t.Fatalf("record %s never reached the wanted state (described=%v)", id, wantDescribed)
}
