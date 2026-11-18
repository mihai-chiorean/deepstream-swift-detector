package main

import (
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"net/url"
	"sort"
	"strings"
	"testing"
	"time"

	"github.com/mihai-chiorean/deepstream-swift-detector/notifier/presence"
	"github.com/mihai-chiorean/deepstream-swift-detector/notifier/protocol"
)

func mobileHistoryMux(api *historyV2API) *http.ServeMux {
	mux := http.NewServeMux()
	mux.HandleFunc("GET /api/events/mobile-source/v1", api.serveMobileHistoryPage)
	mux.HandleFunc("GET /api/events/mobile-source/v1/{event_key}", api.serveMobileHistoryDetail)
	return mux
}

func decodeMobileHistoryPage(t *testing.T, response *httptest.ResponseRecorder) mobileHistoryPage {
	t.Helper()
	if response.Code != http.StatusOK {
		t.Fatalf("status=%d body=%s", response.Code, response.Body.String())
	}
	var page mobileHistoryPage
	if err := json.Unmarshal(response.Body.Bytes(), &page); err != nil {
		t.Fatal(err)
	}
	return page
}

func TestMobileHistoryOccurrencePagingIsStableAndKeyOrdered(t *testing.T) {
	s := newSQLiteTestStoreStopped(t)
	base := time.Now().UTC().Add(-time.Minute).Truncate(time.Second)
	for _, id := range []string{"z-event", "a-event", "middle-event"} {
		applyHistoryRecordCommitted(t, s.db, historyV2Record(id, base, id))
	}
	applyHistoryRecordCommitted(t, s.db, historyV2Record("older", base.Add(-time.Second), "older"))
	api := newHistoryV2API(s, time.Now, defaultHistoryV2Limits)
	mux := mobileHistoryMux(api)

	first := decodeMobileHistoryPage(t, serveHistoryV2(t, mux, "/api/events/mobile-source/v1?limit=2"))
	if first.Schema != mobileHistoryPageSchema || first.NextCursor == nil || len(first.Items) != 2 {
		t.Fatalf("first page=%+v", first)
	}
	wantKeys := []string{}
	for _, id := range []string{"z-event", "a-event", "middle-event"} {
		key, _ := historyV2EventKey(id)
		wantKeys = append(wantKeys, key)
	}
	sort.Strings(wantKeys)
	for i := range first.Items {
		if first.Items[i].EventKey != wantKeys[i] {
			t.Fatalf("first keys=%q,%q want prefix=%v", first.Items[0].EventKey, first.Items[1].EventKey, wantKeys)
		}
	}

	// A new head row does not disturb traversal after the cursor tuple.
	applyHistoryRecordCommitted(t, s.db, historyV2Record("new-head", base.Add(time.Second), "new"))
	secondURL := "/api/events/mobile-source/v1?limit=2&cursor=" + url.QueryEscape(*first.NextCursor)
	second := decodeMobileHistoryPage(t, serveHistoryV2(t, mux, secondURL))
	if len(second.Items) != 2 || second.Items[0].EventKey != wantKeys[2] || second.Items[1].SourceEventID != "older" || second.NextCursor != nil {
		t.Fatalf("second page=%+v", second)
	}
	for _, item := range second.Items {
		if item.SourceEventID == "new-head" {
			t.Fatal("new head row leaked into traversal after the old cursor")
		}
	}
}

func TestMobileHistoryOccurrencePageUsesMaterializedIndexOnly(t *testing.T) {
	s := newSQLiteTestStoreStopped(t)
	rows, err := s.db.Query(`EXPLAIN QUERY PLAN `+mobileHistoryPageQuery, 0, "", "", "", "", mobileHistoryMaxLimit)
	if err != nil {
		t.Fatalf("explain mobile history page: %v", err)
	}
	defer rows.Close()
	var details []string
	for rows.Next() {
		var id, parent, unused int
		var detail string
		if err := rows.Scan(&id, &parent, &unused, &detail); err != nil {
			t.Fatal(err)
		}
		details = append(details, detail)
	}
	if err := rows.Err(); err != nil {
		t.Fatal(err)
	}
	plan := strings.Join(details, " | ")
	if !strings.Contains(plan, "events_occurrence") || strings.Contains(plan, "amendments") ||
		strings.Contains(strings.ToUpper(plan), "TEMP B-TREE") {
		t.Fatalf("unexpected mobile occurrence query plan: %s", plan)
	}
}

func TestMobileHistoryServingDoesNotReadAmendmentsJournal(t *testing.T) {
	s := newSQLiteTestStoreStopped(t)
	event := historyV2Record("materialized", time.Now().UTC().Add(-time.Minute), "exact")
	applyHistoryRecordCommitted(t, s.db, event)
	if _, err := s.db.Exec(`DROP TABLE amendments`); err != nil {
		t.Fatalf("remove audit journal after materialization: %v", err)
	}

	api := newHistoryV2API(s, time.Now, defaultHistoryV2Limits)
	sourcePageResponse := serveHistoryV2(t, historyV2Mux(api), "/api/events/history-v2")
	if sourcePageResponse.Code != http.StatusOK {
		t.Fatalf("history-v2 page depended on audit journal: status=%d body=%s", sourcePageResponse.Code, sourcePageResponse.Body.String())
	}
	sourceItems := decodeHistoryV2Items(t, decodeHistoryV2Page(t, sourcePageResponse))
	if len(sourceItems) != 1 || sourceItems[0].OccurrenceQuality != "exact" {
		t.Fatalf("history-v2 page did not use materialized identity: %+v", sourceItems)
	}
	sourceDetail := serveHistoryV2(t, historyV2Mux(api), "/api/events/history-v2/"+sourceItems[0].EventKey)
	if sourceDetail.Code != http.StatusOK {
		t.Fatalf("history-v2 detail depended on audit journal: status=%d body=%s", sourceDetail.Code, sourceDetail.Body.String())
	}
	page := decodeMobileHistoryPage(t, serveHistoryV2(t, mobileHistoryMux(api), "/api/events/mobile-source/v1"))
	if len(page.Items) != 1 || page.Items[0].SourceEventID != event.EventID || page.Items[0].OccurrenceQuality != "exact" {
		t.Fatalf("page did not use materialized identity: %+v", page.Items)
	}
	detail := serveHistoryV2(t, mobileHistoryMux(api), "/api/events/mobile-source/v1/"+page.Items[0].EventKey)
	if detail.Code != http.StatusOK {
		t.Fatalf("detail depended on audit journal: status=%d body=%s", detail.Code, detail.Body.String())
	}
}

func TestMobileHistoryCursorExpiresOnlyOnRetentionGeneration(t *testing.T) {
	s := newSQLiteTestStoreStopped(t)
	base := time.Now().UTC().Add(-time.Minute)
	applyHistoryRecordCommitted(t, s.db, historyV2Record("one", base, "one"))
	applyHistoryRecordCommitted(t, s.db, historyV2Record("two", base.Add(-time.Second), "two"))
	api := newHistoryV2API(s, time.Now, defaultHistoryV2Limits)
	mux := mobileHistoryMux(api)
	first := decodeMobileHistoryPage(t, serveHistoryV2(t, mux, "/api/events/mobile-source/v1?limit=1"))
	if first.NextCursor == nil {
		t.Fatal("expected cursor")
	}
	if _, err := s.db.Exec(`UPDATE history_meta SET retention_generation = retention_generation + 1 WHERE id = 1`); err != nil {
		t.Fatal(err)
	}
	response := serveHistoryV2(t, mux, "/api/events/mobile-source/v1?cursor="+url.QueryEscape(*first.NextCursor))
	if response.Code != http.StatusGone || historyV2ErrorCode(t, response) != "cursor_expired" {
		t.Fatalf("response=%d %s", response.Code, response.Body.String())
	}
}

func TestMobileHistoryDetailReturnsBoundedContextAndFoldedEvidence(t *testing.T) {
	s := newSQLiteTestStoreStopped(t)
	base := time.Now().UTC().Add(-time.Minute).Truncate(time.Second)
	before := historyV2Record("before", base.Add(-30*time.Second), "before")
	before.StreamID = presence.BikeStreamID.String()
	selected := historyV2Record("selected", base, "original")
	selected.StreamID = presence.PersonStreamID.String()
	for _, event := range []protocol.EventJSON{
		historyV2Record("too-early", base.Add(-3*time.Minute), "outside"), before, selected,
		historyV2Record("after", base.Add(30*time.Second), "after"),
		historyV2Record("too-late", base.Add(3*time.Minute), "outside"),
	} {
		applyHistoryRecordCommitted(t, s.db, event)
	}
	amendment := historyV2Record("selected", base.Add(time.Minute), "amended")
	amendment.Metadata["description"] = "The motorcycle left the zone."
	applyHistoryRecordCommitted(t, s.db, amendment)

	key, _ := historyV2EventKey("selected")
	response := serveHistoryV2(t, mobileHistoryMux(newHistoryV2API(s, time.Now, defaultHistoryV2Limits)), "/api/events/mobile-source/v1/"+key+"?context_before_s=120&context_after_s=120")
	if response.Code != http.StatusOK {
		t.Fatalf("status=%d body=%s", response.Code, response.Body.String())
	}
	var detail mobileHistoryDetail
	if err := json.Unmarshal(response.Body.Bytes(), &detail); err != nil {
		t.Fatal(err)
	}
	if detail.Schema != mobileHistoryDetailSchema || detail.Event.Event.Metadata["description"] == "" || detail.Event.UpdatedAt == detail.Event.OccurredAt {
		t.Fatalf("detail=%+v", detail)
	}
	if len(detail.Context) != 2 || detail.Context[0].SourceEventID != "before" || detail.Context[1].SourceEventID != "after" {
		t.Fatalf("context=%+v", detail.Context)
	}
	if detail.FSMEvidence.Quality != "reconstructed" || detail.FSMEvidence.Bike == nil || detail.FSMEvidence.Person == nil {
		t.Fatalf("fsm evidence=%+v", detail.FSMEvidence)
	}
	if detail.FSMEvidence.Bike.State != "present" || detail.FSMEvidence.Bike.Smoother.Kind != "time_aware_ema" || detail.FSMEvidence.Person.Smoother.TauSeconds != presence.PersonEMATimeConstant.Seconds() {
		t.Fatalf("fsm snapshots=%+v", detail.FSMEvidence)
	}
}

func TestMobileHistoryAlertFilterAndQueryBounds(t *testing.T) {
	s := newSQLiteTestStoreStopped(t)
	base := time.Now().UTC().Add(-time.Minute)
	applyHistoryRecordCommitted(t, s.db, historyV2Record("routine", base, "routine"))
	alert := historyV2Record("alert", base.Add(time.Second), "alert")
	alert.Metadata["alert"] = alertPersonAtBike
	applyHistoryRecordCommitted(t, s.db, alert)
	mux := mobileHistoryMux(newHistoryV2API(s, time.Now, defaultHistoryV2Limits))
	page := decodeMobileHistoryPage(t, serveHistoryV2(t, mux, "/api/events/mobile-source/v1?alert_only=true"))
	if len(page.Items) != 1 || page.Items[0].SourceEventID != "alert" {
		t.Fatalf("alert page=%+v", page)
	}
	for _, target := range []string{
		"/api/events/mobile-source/v1?limit=101",
		"/api/events/mobile-source/v1?unknown=1",
		"/api/events/mobile-source/v1/" + page.Items[0].EventKey + "?context_before_s=121",
	} {
		response := serveHistoryV2(t, mux, target)
		if response.Code != http.StatusBadRequest {
			t.Fatalf("%s status=%d body=%s", target, response.Code, response.Body.String())
		}
	}
}

func TestMobileHistoryRoutesInheritHistoryV2GateAndCredential(t *testing.T) {
	s := newSQLiteTestStoreStopped(t)
	mux := http.NewServeMux()
	registerHistoryV2Routes(mux, s, true, historyV2TestToken, time.Now)
	unauthorized := serveHistoryV2(t, mux, "/api/events/mobile-source/v1")
	if unauthorized.Code != http.StatusUnauthorized {
		t.Fatalf("unauthorized status=%d body=%s", unauthorized.Code, unauthorized.Body.String())
	}
	authorized := serveHistoryV2Authorized(t, mux, "/api/events/mobile-source/v1", historyV2TestToken)
	if authorized.Code != http.StatusOK {
		t.Fatalf("authorized status=%d body=%s", authorized.Code, authorized.Body.String())
	}

	disabledMux := http.NewServeMux()
	registerHistoryV2Routes(disabledMux, s, false, historyV2TestToken, time.Now)
	disabled := serveHistoryV2(t, disabledMux, "/api/events/mobile-source/v1")
	if disabled.Code != http.StatusNotFound {
		t.Fatalf("disabled status=%d body=%s", disabled.Code, disabled.Body.String())
	}
}
