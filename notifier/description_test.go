package main

import (
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strconv"
	"strings"
	"sync"
	"sync/atomic"
	"testing"
	"time"

	"github.com/mihai-chiorean/dwellfsm"
	"github.com/mihai-chiorean/deepstream-swift-detector/notifier/eventfeed"
	"github.com/mihai-chiorean/deepstream-swift-detector/notifier/protocol"
)

// alertRecord builds an alert-class history record for the description tests.
func alertRecord(id, alert string, at time.Time, extra map[string]string) protocol.EventJSON {
	md := map[string]string{"alert": alert}
	for k, v := range extra {
		md[k] = v
	}
	return protocol.EventJSON{
		EventID:  id,
		Kind:     protocol.KindPresent,
		StreamID: personStreamID.String(),
		Metadata: md,
		At:       at.UTC().Format(time.RFC3339Nano),
	}
}

// --- descriptionRequest.validate ---

func TestDescriptionRequest_Validate(t *testing.T) {
	conf := func(f float64) *float64 { return &f }
	cases := []struct {
		name    string
		req     descriptionRequest
		wantErr bool
	}{
		{"ok, no confidence", descriptionRequest{Description: "a person", Model: "qwen2-vl"}, false},
		{"ok, confidence 0", descriptionRequest{Description: "x", Model: "m", Confidence: conf(0)}, false},
		{"ok, confidence 1", descriptionRequest{Description: "x", Model: "m", Confidence: conf(1)}, false},
		{"ok, tamper unlikely", descriptionRequest{Description: "x", Model: "m", TamperEvidence: tamperEvidenceNone, TamperLikelihood: conf(0.1)}, false},
		{"empty description", descriptionRequest{Description: "  ", Model: "m"}, true},
		{"empty model", descriptionRequest{Description: "x", Model: ""}, true},
		{"confidence < 0", descriptionRequest{Description: "x", Model: "m", Confidence: conf(-0.1)}, true},
		{"confidence > 1", descriptionRequest{Description: "x", Model: "m", Confidence: conf(1.1)}, true},
		{"tamper evidence alone", descriptionRequest{Description: "x", Model: "m", TamperEvidence: tamperEvidenceNone}, true},
		{"tamper likelihood alone", descriptionRequest{Description: "x", Model: "m", TamperLikelihood: conf(0.1)}, true},
		{"bad tamper evidence", descriptionRequest{Description: "x", Model: "m", TamperEvidence: "maybe", TamperLikelihood: conf(0.5)}, true},
		{"tamper likelihood < 0", descriptionRequest{Description: "x", Model: "m", TamperEvidence: tamperEvidenceNone, TamperLikelihood: conf(-0.1)}, true},
		{"tamper likelihood > 1", descriptionRequest{Description: "x", Model: "m", TamperEvidence: tamperEvidenceDirect, TamperLikelihood: conf(1.1)}, true},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			err := tc.req.validate()
			if (err != nil) != tc.wantErr {
				t.Fatalf("validate() err=%v, wantErr=%v", err, tc.wantErr)
			}
		})
	}
}

func TestDescriptionAttemptRequest_Validate(t *testing.T) {
	cases := []struct {
		name string
		req  descriptionAttemptRequest
		ok   bool
	}{
		{name: "valid length failure", req: descriptionAttemptRequest{Model: "qwen", FailureReason: "vlm_output_length", MaxAttempts: 3}, ok: true},
		{name: "missing model", req: descriptionAttemptRequest{FailureReason: "vlm_output_length", MaxAttempts: 3}},
		{name: "unknown reason", req: descriptionAttemptRequest{Model: "qwen", FailureReason: "raw server error", MaxAttempts: 3}},
		{name: "zero attempts", req: descriptionAttemptRequest{Model: "qwen", FailureReason: "vlm_output_length", MaxAttempts: 0}},
		{name: "unbounded attempts", req: descriptionAttemptRequest{Model: "qwen", FailureReason: "vlm_output_length", MaxAttempts: 11}},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			err := tc.req.validate()
			if (err == nil) != tc.ok {
				t.Fatalf("validate error=%v, want ok=%v", err, tc.ok)
			}
		})
	}
}

func TestVLMAlertValidity_ConservativeExtremes(t *testing.T) {
	cases := []struct {
		evidence   string
		likelihood float64
		want       string
	}{
		{tamperEvidenceNone, 0.1, alertValidityInvalidated},
		{tamperEvidenceNone, 0.4, alertValidityUnresolved},
		{tamperEvidenceAmbiguous, 0.1, alertValidityUnresolved},
		{tamperEvidenceDirect, 0.7, alertValidityUnresolved},
		{tamperEvidenceDirect, 0.9, alertValiditySupported},
	}
	for _, tc := range cases {
		if got := vlmAlertValidity(tc.evidence, tc.likelihood); got != tc.want {
			t.Errorf("validity(%q, %v)=%q, want %q", tc.evidence, tc.likelihood, got, tc.want)
		}
	}
}

// --- isAlertClass / hasDescription ---

func TestIsAlertClass(t *testing.T) {
	base := time.Unix(1000, 0).UTC()
	cases := []struct {
		name string
		ev   protocol.EventJSON
		want bool
	}{
		{"person_at_bike", alertRecord("a", alertPersonAtBike, base, nil), true},
		{"tamper_posture", alertRecord("b", alertTamper, base, nil), true},
		{
			"gone with clip",
			protocol.EventJSON{EventID: "c", Kind: protocol.KindGone, At: base.Format(time.RFC3339Nano), Metadata: map[string]string{clipMetaT1: base.Format(time.RFC3339)}},
			true,
		},
		{
			"gone without clip is not an alert",
			protocol.EventJSON{EventID: "d", Kind: protocol.KindGone, At: base.Format(time.RFC3339Nano), Metadata: map[string]string{}},
			false,
		},
		{
			"routine present is not an alert",
			protocol.EventJSON{EventID: "e", Kind: protocol.KindPresent, At: base.Format(time.RFC3339Nano), Metadata: map[string]string{}},
			false,
		},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			if got := isAlertClass(tc.ev); got != tc.want {
				t.Fatalf("isAlertClass=%v, want %v", got, tc.want)
			}
		})
	}
}

// TestFoldByID_MergesCorrections: the fold accumulates metadata across the
// append-a-correction stream so a pin (clip-only) and a PATCH (description-only)
// on the same event_id both survive, regardless of arrival order — no partial
// snapshot clobbers the others. Seeds identity from the first record.
func TestFoldByID_MergesCorrections(t *testing.T) {
	at := time.Unix(2000, 0).UTC()
	orig := alertRecord("evt-1", alertTamper, at, map[string]string{
		clipMetaT1: at.Format(time.RFC3339),
		"path":     "posture",
	})
	pin := protocol.EventJSON{EventID: "evt-1", Kind: protocol.KindPresent, At: at.Add(time.Second).Format(time.RFC3339Nano), Metadata: map[string]string{clipMetaPinned: "true"}}
	patch := protocol.EventJSON{EventID: "evt-1", Kind: protocol.KindPresent, At: at.Add(2 * time.Second).Format(time.RFC3339Nano), Metadata: map[string]string{descMetaText: "a person crouching"}}

	for name, records := range map[string][]protocol.EventJSON{
		"pin then description": {orig, pin, patch},
		"description then pin": {orig, patch, pin},
	} {
		t.Run(name, func(t *testing.T) {
			folded, order := foldByID(records)
			if len(folded) != 1 || len(order) != 1 {
				t.Fatalf("folded to %d ids (order %d), want 1", len(folded), len(order))
			}
			got := folded["evt-1"]
			// All three records' distinct metadata must be present.
			for k, want := range map[string]string{
				clipMetaT1:     at.Format(time.RFC3339),
				"path":         "posture",
				clipMetaPinned: "true",
				descMetaText:   "a person crouching",
				"alert":        alertTamper,
			} {
				if got.Metadata[k] != want {
					t.Fatalf("folded metadata[%q]=%q, want %q (correction lost)", k, got.Metadata[k], want)
				}
			}
			// The fold must not mutate the input records' metadata maps.
			if _, leaked := orig.Metadata[descMetaText]; leaked {
				t.Fatal("fold mutated the original record's metadata map")
			}
		})
	}
	// At advances to the most recently appended correction, independent of its
	// embedded timestamp. The two orders therefore deliberately end differently.
	for _, tc := range []struct {
		records []protocol.EventJSON
		wantAt  string
	}{
		{[]protocol.EventJSON{orig, pin, patch}, patch.At},
		{[]protocol.EventJSON{orig, patch, pin}, pin.At},
	} {
		folded, _ := foldByID(tc.records)
		if got := folded["evt-1"].At; got != tc.wantAt {
			t.Fatalf("folded At=%q, want newest appended %q", got, tc.wantAt)
		}
	}
}

// TestPendingDescription_FoldBeforeFilter: an alert whose ORIGINAL record falls
// just outside the since-window but whose pin amendment lands inside it must
// still surface as pending (folding runs over the whole log before the time
// filter, so the original's alert marker is not stripped). Regression guard for
// the filter-before-fold bug.
func TestPendingDescription_FoldBeforeFilter(t *testing.T) {
	now := time.Now().UTC()
	// Original alert 2h ago (outside a 1h window), pin amendment 30m ago (inside).
	orig := alertRecord("straddle", alertTamper, now.Add(-2*time.Hour), map[string]string{clipMetaT1: now.Format(time.RFC3339)})
	pin := protocol.EventJSON{
		EventID: "straddle", Kind: protocol.KindPresent,
		At:       now.Add(-30 * time.Minute).Format(time.RFC3339Nano),
		Metadata: map[string]string{clipMetaPinned: "true"},
	}
	s := newDrainingStore(t, []protocol.EventJSON{orig, pin})

	pending, err := s.pendingDescriptions(now.Add(-time.Hour))
	if err != nil {
		t.Fatalf("pendingDescriptions: %v", err)
	}
	found := false
	for _, ev := range pending {
		if ev.EventID == "straddle" {
			found = true
			if ev.Metadata["alert"] != alertTamper {
				t.Fatalf("folded record lost its alert marker: %v", ev.Metadata)
			}
		}
	}
	if !found {
		t.Fatal("alert with out-of-window original but in-window amendment not pending")
	}
}

func TestPendingDescription_RecentPinDoesNotRefreshExpiredAlert(t *testing.T) {
	now := time.Now().UTC()
	orig := alertRecord("expired-with-pin", alertTamper, now.Add(-25*time.Hour), nil)
	pin := protocol.EventJSON{
		EventID: "expired-with-pin", Kind: protocol.KindPresent,
		At:       now.Add(-time.Minute).Format(time.RFC3339Nano),
		Metadata: map[string]string{clipMetaPinned: "true"},
	}
	s := newDrainingStore(t, []protocol.EventJSON{orig, pin})

	pending, err := s.pendingDescriptions(now.Add(-descriptionMaxAge))
	if err != nil {
		t.Fatalf("pendingDescriptions: %v", err)
	}
	if len(pending) != 0 {
		t.Fatalf("recent pin refreshed expired alert: %+v", pending)
	}
}

// TestFoldByID_OverlayOnlyNonEmpty: an empty metadata value in a later record
// does not blank a value an earlier record set.
func TestFoldByID_OverlayOnlyNonEmpty(t *testing.T) {
	at := time.Unix(3000, 0).UTC()
	first := protocol.EventJSON{EventID: "e", At: at.Format(time.RFC3339Nano), Metadata: map[string]string{"k": "v"}}
	second := protocol.EventJSON{EventID: "e", At: at.Add(time.Second).Format(time.RFC3339Nano), Metadata: map[string]string{"k": ""}}
	folded, _ := foldByID([]protocol.EventJSON{first, second})
	if folded["e"].Metadata["k"] != "v" {
		t.Fatalf("empty overlay blanked the value: %q", folded["e"].Metadata["k"])
	}
}

// TestSortNewestFirst_NanosecondOrdering guards against lexical
// ordering: "…00Z" sorts AFTER the strictly-later "…00.5Z" as strings, but the
// half-second-later record must come first when sorted newest-first by time.
func TestSortNewestFirst_NanosecondOrdering(t *testing.T) {
	base := time.Date(2026, 7, 21, 12, 0, 0, 0, time.UTC)
	earlier := protocol.EventJSON{EventID: "earlier", At: base.Format(time.RFC3339Nano)}                         // ...00Z
	later := protocol.EventJSON{EventID: "later", At: base.Add(500 * time.Millisecond).Format(time.RFC3339Nano)} // ...00.5Z

	// Confirm the trap exists: lexically, earlier.At > later.At.
	if !(earlier.At > later.At) {
		t.Skip("lexical trap not present on this platform; test not meaningful")
	}
	recs := []protocol.EventJSON{earlier, later}
	sortNewestFirst(recs)
	if recs[0].EventID != "later" {
		t.Fatalf("newest-first put %q first, want later (parsed-time order)", recs[0].EventID)
	}
}

func TestKindFromWire(t *testing.T) {
	cases := map[string]dwellfsm.EventKind{
		protocol.KindGone:    dwellfsm.EventGone,
		protocol.KindAbsent:  dwellfsm.EventAbsent,
		protocol.KindPresent: dwellfsm.EventPresent,
		"unknown-token":      dwellfsm.EventPresent, // safe default
	}
	for tok, want := range cases {
		t.Run(tok, func(t *testing.T) {
			if got := kindFromWire(tok); got != want {
				t.Fatalf("kindFromWire(%q)=%v, want %v", tok, got, want)
			}
		})
	}
}

// TestAmendedToEvent_PreservesGoneKind: a described bike-GONE alert broadcasts
// with EventGone so the dashboard renders it as a departure, not a presence.
func TestAmendedToEvent_PreservesGoneKind(t *testing.T) {
	now := time.Now().UTC()
	ev := amendedToEvent(protocol.EventJSON{
		EventID:  "gone-1",
		Kind:     protocol.KindGone,
		Metadata: map[string]string{descMetaText: "the bike left the frame"},
	}, now)
	if ev.Kind != dwellfsm.EventGone {
		t.Fatalf("kind=%v, want EventGone", ev.Kind)
	}
	if ev.Metadata[descMetaText] == "" {
		t.Fatal("description metadata lost")
	}
}

// --- PATCH /api/events/{event_id}/description ---

// newDrainingStore returns a store seeded with records whose background writer is
// running, so appends made during the test land on disk. Cleanup stops it.
func newDrainingStore(t *testing.T, seed []protocol.EventJSON) *eventStore {
	t.Helper()
	path := filepath.Join(t.TempDir(), "events.jsonl")
	if len(seed) > 0 {
		writeJSONL(t, path, seed)
	}
	s, err := newEventStore(path, testLogger())
	if err != nil {
		t.Fatalf("newEventStore: %v", err)
	}
	go s.run()
	t.Cleanup(s.Stop)
	return s
}

func TestPatchDescription_AmendsAndBroadcasts(t *testing.T) {
	at := time.Now().UTC().Add(-time.Minute)
	orig := alertRecord("evt-patch", alertTamper, at, map[string]string{
		clipMetaT1: at.Format(time.RFC3339),
		clipMetaT2: at.Add(15 * time.Second).Format(time.RFC3339),
	})
	s := newDrainingStore(t, []protocol.EventJSON{orig})
	hub := eventfeed.NewHub()
	sub, unsub := hub.Subscribe()
	defer unsub()

	// Route through a mux so the {event_id} path wildcard is populated as in prod.
	mux := http.NewServeMux()
	mux.HandleFunc("PATCH /api/events/{event_id}/description", s.servePatchDescription(hub))
	muxSrv := httptest.NewServer(mux)
	defer muxSrv.Close()

	body := `{"description":"a person crouched over the bike","model":"qwen2-vl","confidence":0.82,"tamper_evidence":"none","tamper_likelihood":0.08}`
	url := muxSrv.URL + "/api/events/evt-patch/description"
	req2, _ := http.NewRequest(http.MethodPatch, url, strings.NewReader(body))
	resp2, err := http.DefaultClient.Do(req2)
	if err != nil {
		t.Fatalf("PATCH via mux: %v", err)
	}
	defer resp2.Body.Close()
	if resp2.StatusCode != http.StatusOK {
		t.Fatalf("status=%d, want 200", resp2.StatusCode)
	}
	var amended protocol.EventJSON
	if err := json.NewDecoder(resp2.Body).Decode(&amended); err != nil {
		t.Fatalf("decode response: %v", err)
	}
	if amended.EventID != "evt-patch" {
		t.Fatalf("event_id=%q, want evt-patch", amended.EventID)
	}
	if amended.Metadata[descMetaText] != "a person crouched over the bike" {
		t.Fatalf("description not stamped: %v", amended.Metadata)
	}
	if amended.Metadata[descMetaModel] != "qwen2-vl" {
		t.Fatalf("model=%q, want qwen2-vl", amended.Metadata[descMetaModel])
	}
	if amended.Metadata[descMetaConfidence] != "0.82" {
		t.Fatalf("confidence=%q, want 0.82", amended.Metadata[descMetaConfidence])
	}
	if amended.Metadata[descMetaTamperEvidence] != tamperEvidenceNone {
		t.Fatalf("tamper evidence=%q, want none", amended.Metadata[descMetaTamperEvidence])
	}
	if amended.Metadata[descMetaTamperLikelihood] != "0.08" {
		t.Fatalf("tamper likelihood=%q, want 0.08", amended.Metadata[descMetaTamperLikelihood])
	}
	if amended.Metadata[descMetaAlertValidity] != alertValidityInvalidated {
		t.Fatalf("alert validity=%q, want invalidated", amended.Metadata[descMetaAlertValidity])
	}
	// Clip range inherited from the original so the amendment is itself playable.
	if amended.Metadata[clipMetaT1] != orig.Metadata[clipMetaT1] {
		t.Fatalf("clip.t1 not inherited: %q", amended.Metadata[clipMetaT1])
	}

	// The SSE hub broadcast the amended event.
	select {
	case ev := <-sub:
		if ev.EventID != "evt-patch" || ev.Metadata[descMetaText] == "" {
			t.Fatalf("broadcast event wrong: %+v", ev)
		}
	case <-time.After(time.Second):
		t.Fatal("no SSE broadcast for the amended description")
	}

	// The amendment persisted and now supersedes the original on a history read.
	waitForDescription(t, s, "evt-patch")
}

func TestPatchDescription_RejectsTamperAssessmentOnOtherAlerts(t *testing.T) {
	at := time.Now().UTC().Add(-time.Minute)
	s := newDrainingStore(t, []protocol.EventJSON{alertRecord("person-alert", alertPersonAtBike, at, nil)})
	s.metrics = &notifierMetrics{}
	mux := http.NewServeMux()
	mux.HandleFunc("PATCH /api/events/{event_id}/description", s.servePatchDescription(nil))
	srv := httptest.NewServer(mux)
	defer srv.Close()

	req, _ := http.NewRequest(http.MethodPatch, srv.URL+"/api/events/person-alert/description",
		strings.NewReader(`{"description":"person nearby","model":"m","tamper_evidence":"none","tamper_likelihood":0.1}`))
	resp, err := http.DefaultClient.Do(req)
	if err != nil {
		t.Fatalf("PATCH: %v", err)
	}
	resp.Body.Close()
	if resp.StatusCode != http.StatusBadRequest {
		t.Fatalf("status=%d, want 400", resp.StatusCode)
	}
	if got := s.metrics.descriptionInvalid.Load(); got != 1 {
		t.Fatalf("invalid outcome=%d, want 1", got)
	}
	if ev, ok := s.newestRecord("person-alert"); !ok || hasDescription(ev) {
		t.Fatalf("rejected assessment was persisted: ok=%v event=%+v", ok, ev)
	}
}

// waitForDescription polls the store until the newest record for id carries a
// description (the append is async through the writer goroutine).
func waitForDescription(t *testing.T, s *eventStore, id string) {
	t.Helper()
	deadline := time.Now().Add(time.Second)
	for time.Now().Before(deadline) {
		if ev, ok := s.newestRecord(id); ok && hasDescription(ev) {
			return
		}
		time.Sleep(10 * time.Millisecond)
	}
	t.Fatalf("description never landed for %s", id)
}

// TestNewestRecord_SeesQueuedBeforeFlush: a record that has been Append-ed but
// not yet written by the async writer must still be found by newestRecord — the
// PATCH-racing-the-writer 404 window. The writer goroutine is deliberately NOT
// started here, so the record lives only in the in-memory recent buffer.
func TestNewestRecord_SeesQueuedBeforeFlush(t *testing.T) {
	path := filepath.Join(t.TempDir(), "events.jsonl")
	s, err := newEventStore(path, testLogger())
	if err != nil {
		t.Fatalf("newEventStore: %v", err)
	}
	// No s.run(ctx): the append sits in the channel + recent buffer, unflushed.
	now := time.Now().UTC()
	s.Append(dwellfsm.Event{
		At:       now,
		StreamID: personStreamID,
		Kind:     dwellfsm.EventPresent,
		EventID:  "queued-1",
		Metadata: map[string]string{"alert": alertTamper},
	})

	ev, ok := s.newestRecord("queued-1")
	if !ok {
		t.Fatal("newestRecord did not see the queued-but-unflushed record (404 race)")
	}
	if ev.Metadata["alert"] != alertTamper {
		t.Fatalf("queued record metadata wrong: %v", ev.Metadata)
	}
}

// TestRecentBuffer_ConcurrentAppendsRaceClean drives many concurrent appends
// (each a distinct event_id) with a running writer, plus concurrent reads, and
// asserts the race detector stays quiet and every appended id is findable. It
// guards the dedicated recentMu and the send+append atomicity.
func TestRecentBuffer_ConcurrentAppendsRaceClean(t *testing.T) {
	path := filepath.Join(t.TempDir(), "events.jsonl")
	s, err := newEventStore(path, testLogger())
	if err != nil {
		t.Fatalf("newEventStore: %v", err)
	}
	go s.run()

	const n = 200
	now := time.Now().UTC()
	var wg sync.WaitGroup
	for i := 0; i < n; i++ {
		wg.Add(1)
		go func(i int) {
			defer wg.Done()
			s.Append(dwellfsm.Event{
				At:       now.Add(time.Duration(i) * time.Millisecond),
				StreamID: personStreamID,
				Kind:     dwellfsm.EventPresent,
				EventID:  "evt-" + strconv.Itoa(i),
				Metadata: map[string]string{"alert": alertTamper},
			})
		}(i)
		if i%10 == 0 {
			wg.Add(1)
			go func() { defer wg.Done(); _, _ = s.newestRecord("evt-0") }()
		}
	}
	wg.Wait()

	// Every id must be findable (recent buffer + disk). recentCap=512 > n so none
	// evicted; the writer may or may not have flushed each, but reads union both.
	for i := 0; i < n; i++ {
		if _, ok := s.newestRecord("evt-" + strconv.Itoa(i)); !ok {
			t.Fatalf("evt-%d not found after concurrent appends", i)
		}
	}
	s.Stop()
}

func TestPatchDescription_UnknownEventID(t *testing.T) {
	s := newDrainingStore(t, nil)
	mux := http.NewServeMux()
	mux.HandleFunc("PATCH /api/events/{event_id}/description", s.servePatchDescription(nil))
	srv := httptest.NewServer(mux)
	defer srv.Close()

	body := `{"description":"x","model":"m"}`
	req, _ := http.NewRequest(http.MethodPatch, srv.URL+"/api/events/nope/description", strings.NewReader(body))
	resp, err := http.DefaultClient.Do(req)
	if err != nil {
		t.Fatalf("PATCH: %v", err)
	}
	defer resp.Body.Close()
	if resp.StatusCode != http.StatusNotFound {
		t.Fatalf("status=%d, want 404", resp.StatusCode)
	}
}

func TestPatchDescription_BadBody(t *testing.T) {
	at := time.Now().UTC().Add(-time.Minute)
	s := newDrainingStore(t, []protocol.EventJSON{alertRecord("evt-bad", alertTamper, at, nil)})
	mux := http.NewServeMux()
	mux.HandleFunc("PATCH /api/events/{event_id}/description", s.servePatchDescription(nil))
	srv := httptest.NewServer(mux)
	defer srv.Close()

	cases := []struct {
		name string
		body string
	}{
		{"empty description", `{"description":"","model":"m"}`},
		{"missing model", `{"description":"x"}`},
		{"unknown field", `{"description":"x","model":"m","foo":1}`},
		{"malformed json", `{not json`},
		{"trailing json value", `{"description":"x","model":"m"} {"second":true}`},
		{"over 16 KiB", `{"description":"x","model":"m"}` + strings.Repeat(" ", maxDescriptionBody)},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			req, _ := http.NewRequest(http.MethodPatch, srv.URL+"/api/events/evt-bad/description", strings.NewReader(tc.body))
			resp, err := http.DefaultClient.Do(req)
			if err != nil {
				t.Fatalf("PATCH: %v", err)
			}
			defer resp.Body.Close()
			if resp.StatusCode != http.StatusBadRequest {
				t.Fatalf("status=%d, want 400", resp.StatusCode)
			}
		})
	}
}

func TestPatchDescription_WriteFailureIsRetryableAndNotBroadcast(t *testing.T) {
	at := time.Now().UTC().Add(-time.Minute)
	path := filepath.Join(t.TempDir(), "events.jsonl")
	writeJSONL(t, path, []protocol.EventJSON{alertRecord("evt-write-fail", alertTamper, at, nil)})
	s, err := newEventStore(path, testLogger())
	if err != nil {
		t.Fatalf("newEventStore: %v", err)
	}
	if err := os.Chmod(path, 0o444); err != nil {
		t.Fatalf("chmod history read-only: %v", err)
	}
	t.Cleanup(func() { _ = os.Chmod(path, 0o644) })
	s.metrics = &notifierMetrics{}
	go s.run()
	t.Cleanup(s.Stop)

	hub := eventfeed.NewHub()
	sub, unsub := hub.Subscribe()
	defer unsub()
	mux := http.NewServeMux()
	mux.HandleFunc("PATCH /api/events/{event_id}/description", s.servePatchDescription(hub))
	srv := httptest.NewServer(mux)
	defer srv.Close()

	req, _ := http.NewRequest(http.MethodPatch, srv.URL+"/api/events/evt-write-fail/description",
		strings.NewReader(`{"description":"must persist","model":"m"}`))
	resp, err := http.DefaultClient.Do(req)
	if err != nil {
		t.Fatalf("PATCH: %v", err)
	}
	resp.Body.Close()
	if resp.StatusCode != http.StatusServiceUnavailable {
		t.Fatalf("status=%d, want 503", resp.StatusCode)
	}
	if got := s.metrics.descriptionPersistFailure.Load(); got != 1 {
		t.Fatalf("persist_failure outcome=%d, want 1", got)
	}
	if ev, ok := s.newestRecord("evt-write-fail"); !ok || hasDescription(ev) {
		t.Fatalf("failed correction became visible: ok=%v event=%+v", ok, ev)
	}
	select {
	case ev := <-sub:
		t.Fatalf("failed persistence was broadcast: %+v", ev)
	default:
	}
}

func TestPatchDescription_ShortWriteRollsBackBeforeRetry(t *testing.T) {
	at := time.Now().UTC().Add(-time.Minute)
	path := filepath.Join(t.TempDir(), "events.jsonl")
	writeJSONL(t, path, []protocol.EventJSON{alertRecord("evt-short", alertTamper, at, nil)})
	s, err := newEventStore(path, testLogger())
	if err != nil {
		t.Fatalf("newEventStore: %v", err)
	}
	var injected atomic.Bool
	s.writeRecord = func(f *os.File, payload []byte) (int, error) {
		if !injected.Swap(true) {
			return f.Write(payload[:len(payload)/2])
		}
		return f.Write(payload)
	}
	s.metrics = &notifierMetrics{}
	go s.run()
	t.Cleanup(s.Stop)

	mux := http.NewServeMux()
	mux.HandleFunc("PATCH /api/events/{event_id}/description", s.servePatchDescription(nil))
	srv := httptest.NewServer(mux)
	defer srv.Close()
	patch := func(description string) int {
		t.Helper()
		req, _ := http.NewRequest(http.MethodPatch, srv.URL+"/api/events/evt-short/description",
			strings.NewReader(`{"description":"`+description+`","model":"m"}`))
		resp, err := http.DefaultClient.Do(req)
		if err != nil {
			t.Fatalf("PATCH: %v", err)
		}
		resp.Body.Close()
		return resp.StatusCode
	}

	if got := patch("first attempt"); got != http.StatusServiceUnavailable {
		t.Fatalf("first status=%d, want 503", got)
	}
	if got := patch("clean retry"); got != http.StatusOK {
		t.Fatalf("retry status=%d, want 200", got)
	}

	records, err := s.readAllSnapshot(time.Time{})
	if err != nil {
		t.Fatalf("read history: %v", err)
	}
	if len(records) != 2 {
		t.Fatalf("history has %d parseable records, want original + clean retry: %+v", len(records), records)
	}
	folded, _ := foldByID(records)
	if got := folded["evt-short"].Metadata[descMetaText]; got != "clean retry" {
		t.Fatalf("durable description=%q, want clean retry", got)
	}
	if got := s.metrics.descriptionPersistFailure.Load(); got != 1 {
		t.Fatalf("persist failures=%d, want 1", got)
	}
	if got := s.metrics.descriptionSuccess.Load(); got != 1 {
		t.Fatalf("successes=%d, want 1", got)
	}
}

func TestPatchDescription_AfterStoreStopIsRetryable(t *testing.T) {
	at := time.Now().UTC().Add(-time.Minute)
	path := filepath.Join(t.TempDir(), "events.jsonl")
	writeJSONL(t, path, []protocol.EventJSON{alertRecord("evt-stopped", alertTamper, at, nil)})
	s, err := newEventStore(path, testLogger())
	if err != nil {
		t.Fatalf("newEventStore: %v", err)
	}
	s.metrics = &notifierMetrics{}
	go s.run()
	s.Stop()

	mux := http.NewServeMux()
	mux.HandleFunc("PATCH /api/events/{event_id}/description", s.servePatchDescription(nil))
	srv := httptest.NewServer(mux)
	defer srv.Close()
	req, _ := http.NewRequest(http.MethodPatch, srv.URL+"/api/events/evt-stopped/description",
		strings.NewReader(`{"description":"too late","model":"m"}`))
	resp, err := http.DefaultClient.Do(req)
	if err != nil {
		t.Fatalf("PATCH: %v", err)
	}
	resp.Body.Close()
	if resp.StatusCode != http.StatusServiceUnavailable {
		t.Fatalf("status=%d, want 503", resp.StatusCode)
	}
	if got := s.metrics.descriptionUnavailable.Load(); got != 1 {
		t.Fatalf("unavailable outcome=%d, want 1", got)
	}
}

func TestPatchDescription_QueueFullReturnsRetryableFailure(t *testing.T) {
	at := time.Now().UTC().Add(-time.Minute)
	path := filepath.Join(t.TempDir(), "events.jsonl")
	writeJSONL(t, path, []protocol.EventJSON{alertRecord("evt-full", alertTamper, at, nil)})
	s, err := newEventStore(path, testLogger())
	if err != nil {
		t.Fatalf("newEventStore: %v", err)
	}
	s.metrics = &notifierMetrics{}
	// Deliberately do not run the writer, then saturate its bounded queue.
	for i := 0; i < historyWriteBuffer; i++ {
		if ok := s.appendJSON(protocol.EventJSON{EventID: "filler-" + strconv.Itoa(i)}); !ok {
			t.Fatalf("filler %d unexpectedly rejected", i)
		}
	}

	hub := eventfeed.NewHub()
	sub, unsub := hub.Subscribe()
	defer unsub()
	mux := http.NewServeMux()
	mux.HandleFunc("PATCH /api/events/{event_id}/description", s.servePatchDescription(hub))
	srv := httptest.NewServer(mux)
	defer srv.Close()

	req, _ := http.NewRequest(http.MethodPatch, srv.URL+"/api/events/evt-full/description",
		strings.NewReader(`{"description":"retry me","model":"m"}`))
	resp, err := http.DefaultClient.Do(req)
	if err != nil {
		t.Fatalf("PATCH: %v", err)
	}
	resp.Body.Close()
	if resp.StatusCode != http.StatusServiceUnavailable {
		t.Fatalf("status=%d, want 503", resp.StatusCode)
	}
	if got := s.metrics.descriptionQueueFull.Load(); got != 1 {
		t.Fatalf("queue_full outcome=%d, want 1", got)
	}
	if ev, ok := s.newestRecord("evt-full"); !ok || hasDescription(ev) {
		t.Fatalf("rejected amendment became visible: ok=%v event=%+v", ok, ev)
	}
	select {
	case ev := <-sub:
		t.Fatalf("rejected amendment was broadcast: %+v", ev)
	default:
	}
}

func TestPatchDescription_RetryKeepsStableIdentity(t *testing.T) {
	at := time.Now().UTC().Add(-time.Minute)
	s := newDrainingStore(t, []protocol.EventJSON{alertRecord("stable-id", alertTamper, at, nil)})
	s.metrics = &notifierMetrics{}
	mux := http.NewServeMux()
	mux.HandleFunc("PATCH /api/events/{event_id}/description", s.servePatchDescription(nil))
	srv := httptest.NewServer(mux)
	defer srv.Close()

	for _, description := range []string{"first answer", "corrected answer"} {
		req, _ := http.NewRequest(http.MethodPatch, srv.URL+"/api/events/stable-id/description",
			strings.NewReader(`{"description":"`+description+`","model":"m"}`))
		resp, err := http.DefaultClient.Do(req)
		if err != nil {
			t.Fatalf("PATCH: %v", err)
		}
		var amended protocol.EventJSON
		if err := json.NewDecoder(resp.Body).Decode(&amended); err != nil {
			resp.Body.Close()
			t.Fatalf("decode: %v", err)
		}
		resp.Body.Close()
		if resp.StatusCode != http.StatusOK {
			t.Fatalf("status=%d, want 200", resp.StatusCode)
		}
		if amended.EventID != "stable-id" {
			t.Fatalf("retry changed identity to %q", amended.EventID)
		}
	}

	waitForDescription(t, s, "stable-id")
	got, ok := s.newestRecord("stable-id")
	if !ok || got.Metadata[descMetaText] != "corrected answer" {
		t.Fatalf("newest correction=%+v, want corrected answer", got)
	}
	if got.Metadata[descMetaStatus] != descriptionStatusReady {
		t.Fatalf("description status=%q, want ready", got.Metadata[descMetaStatus])
	}
	if got := s.metrics.descriptionSuccess.Load(); got != 1 {
		t.Fatalf("success outcomes=%d, want 1", got)
	}
	if got := s.metrics.descriptionRetry.Load(); got != 1 {
		t.Fatalf("retry outcomes=%d, want 1", got)
	}
	pending, err := s.pendingDescriptions(at.Add(-time.Minute))
	if err != nil {
		t.Fatalf("pendingDescriptions: %v", err)
	}
	if len(pending) != 0 {
		t.Fatalf("described stable event still pending: %+v", pending)
	}
}

func TestDescriptionAttempts_PersistTerminalStateAcrossRestartAndManualRetry(t *testing.T) {
	now := time.Now().UTC()
	path := filepath.Join(t.TempDir(), "events.jsonl")
	writeJSONL(t, path, []protocol.EventJSON{
		alertRecord("durable-failure", alertInteraction, now.Add(-time.Minute), nil),
	})

	openStore := func() *eventStore {
		t.Helper()
		s, err := newEventStore(path, testLogger())
		if err != nil {
			t.Fatalf("newEventStore: %v", err)
		}
		s.metrics = &notifierMetrics{}
		go s.run()
		return s
	}
	openServer := func(s historyStore) *httptest.Server {
		t.Helper()
		mux := http.NewServeMux()
		mux.HandleFunc("PATCH /api/events/{event_id}/description-attempt", servePatchDescriptionAttemptHandler(s, nil))
		mux.HandleFunc("POST /api/events/{event_id}/description/retry", serveRetryDescriptionHandler(s, nil))
		mux.HandleFunc("GET /api/events/pending-description", s.servePendingDescription)
		return httptest.NewServer(mux)
	}
	patchAttempt := func(base string) protocol.EventJSON {
		t.Helper()
		req, _ := http.NewRequest(http.MethodPatch, base+"/api/events/durable-failure/description-attempt",
			strings.NewReader(`{"model":"qwen-test","failure_reason":"vlm_output_length","max_attempts":3}`))
		resp, err := http.DefaultClient.Do(req)
		if err != nil {
			t.Fatalf("PATCH attempt: %v", err)
		}
		defer resp.Body.Close()
		if resp.StatusCode != http.StatusOK {
			t.Fatalf("PATCH attempt status=%d, want 200", resp.StatusCode)
		}
		var amended protocol.EventJSON
		if err := json.NewDecoder(resp.Body).Decode(&amended); err != nil {
			t.Fatalf("decode attempt: %v", err)
		}
		return amended
	}

	s := openStore()
	srv := openServer(s)
	for attempt := 1; attempt <= 3; attempt++ {
		amended := patchAttempt(srv.URL)
		if got := descriptionAttempts(amended); got != attempt {
			t.Fatalf("attempts=%d, want %d", got, attempt)
		}
		wantStatus := descriptionStatusRetryable
		if attempt == 3 {
			wantStatus = descriptionStatusFailed
		}
		if got := amended.Metadata[descMetaStatus]; got != wantStatus {
			t.Fatalf("status=%q, want %q", got, wantStatus)
		}
	}
	if pendingHas(t, srv.URL, "durable-failure") {
		t.Fatal("terminal failed work remained actionable")
	}
	srv.Close()
	s.Stop()

	// A fresh process reads the terminal state from disk; no in-memory give-up
	// map is required to keep the failed event out of the queue.
	s = openStore()
	srv = openServer(s)
	defer srv.Close()
	defer s.Stop()
	if pendingHas(t, srv.URL, "durable-failure") {
		t.Fatal("failed work re-entered queue after restart")
	}

	req, _ := http.NewRequest(http.MethodPost, srv.URL+"/api/events/durable-failure/description/retry", nil)
	resp, err := http.DefaultClient.Do(req)
	if err != nil {
		t.Fatalf("POST retry: %v", err)
	}
	defer resp.Body.Close()
	if resp.StatusCode != http.StatusOK {
		t.Fatalf("POST retry status=%d, want 200", resp.StatusCode)
	}
	var reset protocol.EventJSON
	if err := json.NewDecoder(resp.Body).Decode(&reset); err != nil {
		t.Fatalf("decode retry: %v", err)
	}
	if got := reset.Metadata[descMetaStatus]; got != descriptionStatusPending {
		t.Fatalf("reset status=%q, want pending", got)
	}
	if got := descriptionAttempts(reset); got != 0 {
		t.Fatalf("reset attempts=%d, want 0", got)
	}
	if !pendingHas(t, srv.URL, "durable-failure") {
		t.Fatal("manual retry did not restore actionable work")
	}
}

// --- GET /api/events/pending-description ---

func TestPendingDescription_ListsUndescribedAlertsOnly(t *testing.T) {
	now := time.Now().UTC()
	seed := []protocol.EventJSON{
		alertRecord("pab", alertPersonAtBike, now.Add(-3*time.Minute), nil),
		alertRecord("tamper", alertTamper, now.Add(-2*time.Minute), nil),
		// A described alert must NOT appear.
		alertRecord("described", alertTamper, now.Add(-90*time.Second), map[string]string{descMetaText: "already done"}),
		// A routine present edge is not alert-class.
		{EventID: "routine", Kind: protocol.KindPresent, At: now.Add(-time.Minute).Format(time.RFC3339Nano), Metadata: map[string]string{}},
		// A clip-bearing GONE is alert-class.
		{EventID: "gone", Kind: protocol.KindGone, At: now.Add(-30 * time.Second).Format(time.RFC3339Nano), Metadata: map[string]string{clipMetaT1: now.Format(time.RFC3339)}},
		// History outlives rolling footage; stale work must not stay actionable.
		alertRecord("rotated-out", alertTamper, now.Add(-descriptionMaxAge-time.Minute), nil),
		// A recent GONE can request footage that has already rotated out.
		{EventID: "gone-old-footage", Kind: protocol.KindGone, At: now.Format(time.RFC3339Nano), Metadata: map[string]string{clipMetaT1: now.Add(-descriptionMaxAge - time.Minute).Format(time.RFC3339)}},
	}
	s := newDrainingStore(t, seed)

	mux := http.NewServeMux()
	mux.HandleFunc("GET /api/events/pending-description", s.servePendingDescription)
	srv := httptest.NewServer(mux)
	defer srv.Close()

	resp, err := http.Get(srv.URL + "/api/events/pending-description")
	if err != nil {
		t.Fatalf("GET: %v", err)
	}
	defer resp.Body.Close()
	if resp.StatusCode != http.StatusOK {
		t.Fatalf("status=%d, want 200", resp.StatusCode)
	}
	var got []protocol.EventJSON
	if err := json.NewDecoder(resp.Body).Decode(&got); err != nil {
		t.Fatalf("decode: %v", err)
	}

	ids := map[string]bool{}
	for _, ev := range got {
		ids[ev.EventID] = true
	}
	for _, want := range []string{"pab", "tamper", "gone"} {
		if !ids[want] {
			t.Fatalf("pending queue missing %q; got %v", want, ids)
		}
	}
	for _, notWant := range []string{"described", "routine", "rotated-out", "gone-old-footage"} {
		if ids[notWant] {
			t.Fatalf("pending queue should not include %q; got %v", notWant, ids)
		}
	}
	// Newest-first ordering: "gone" (-30s) precedes "tamper" (-2m) precedes "pab".
	if len(got) >= 2 && got[0].At < got[len(got)-1].At {
		t.Fatalf("not newest-first: %s ... %s", got[0].At, got[len(got)-1].At)
	}
}

// TestPendingDescription_AfterPatchDrops: once a pending alert is described via
// PATCH, it drops out of the queue (the sidecar's work-queue closes the loop).
func TestPendingDescription_AfterPatchDrops(t *testing.T) {
	now := time.Now().UTC()
	s := newDrainingStore(t, []protocol.EventJSON{alertRecord("loop", alertTamper, now.Add(-time.Minute), nil)})

	mux := http.NewServeMux()
	mux.HandleFunc("PATCH /api/events/{event_id}/description", s.servePatchDescription(nil))
	mux.HandleFunc("GET /api/events/pending-description", s.servePendingDescription)
	srv := httptest.NewServer(mux)
	defer srv.Close()

	// Present in the queue first.
	if !pendingHas(t, srv.URL, "loop") {
		t.Fatal("alert not initially pending")
	}

	// Describe it.
	req, _ := http.NewRequest(http.MethodPatch, srv.URL+"/api/events/loop/description",
		strings.NewReader(`{"description":"done","model":"m"}`))
	resp, err := http.DefaultClient.Do(req)
	if err != nil {
		t.Fatalf("PATCH: %v", err)
	}
	resp.Body.Close()

	waitForDescription(t, s, "loop")
	if pendingHas(t, srv.URL, "loop") {
		t.Fatal("described alert still pending")
	}
}

func TestPendingDescription_BadSince(t *testing.T) {
	s := newDrainingStore(t, nil)
	mux := http.NewServeMux()
	mux.HandleFunc("GET /api/events/pending-description", s.servePendingDescription)
	srv := httptest.NewServer(mux)
	defer srv.Close()

	resp, err := http.Get(srv.URL + "/api/events/pending-description?since=not-a-time")
	if err != nil {
		t.Fatalf("GET: %v", err)
	}
	defer resp.Body.Close()
	if resp.StatusCode != http.StatusBadRequest {
		t.Fatalf("status=%d, want 400", resp.StatusCode)
	}
}

// pendingHas reports whether id is currently in the pending-description queue.
func pendingHas(t *testing.T, base, id string) bool {
	t.Helper()
	resp, err := http.Get(base + "/api/events/pending-description")
	if err != nil {
		t.Fatalf("GET pending: %v", err)
	}
	defer resp.Body.Close()
	var got []protocol.EventJSON
	if err := json.NewDecoder(resp.Body).Decode(&got); err != nil {
		t.Fatalf("decode pending: %v", err)
	}
	for _, ev := range got {
		if ev.EventID == id {
			return true
		}
	}
	return false
}
