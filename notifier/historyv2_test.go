package main

import (
	"context"
	"encoding/base64"
	"encoding/json"
	"errors"
	"fmt"
	"net/http"
	"net/http/httptest"
	"reflect"
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/mihai-chiorean/deepstream-swift-detector/notifier/protocol"
)

const historyV2TestToken = "history-v2-test-token-32-bytes-long"

func historyV2Record(id string, at time.Time, marker string) protocol.EventJSON {
	return protocol.EventJSON{
		EventID: id, Kind: protocol.KindPresent, StreamID: "driveway/bike",
		Metadata: map[string]string{"marker": marker}, At: at.UTC().Format(time.RFC3339Nano),
		EMA: 0.8, Raw: 1, Sequence: 7, ConfigRev: "cfg-1",
	}
}

func historyV2Mux(api *historyV2API) *http.ServeMux {
	mux := http.NewServeMux()
	mux.HandleFunc("GET /api/events/history-v2", api.servePage)
	mux.HandleFunc("GET /api/events/history-v2/{event_key}", api.serveDirect)
	return mux
}

func serveHistoryV2(t *testing.T, handler http.Handler, target string) *httptest.ResponseRecorder {
	t.Helper()
	recorder := httptest.NewRecorder()
	handler.ServeHTTP(recorder, httptest.NewRequest(http.MethodGet, target, nil))
	return recorder
}

func serveHistoryV2Authorized(t *testing.T, handler http.Handler, target, token string) *httptest.ResponseRecorder {
	t.Helper()
	recorder := httptest.NewRecorder()
	request := httptest.NewRequest(http.MethodGet, target, nil)
	request.Header.Set("Authorization", "Bearer "+token)
	handler.ServeHTTP(recorder, request)
	return recorder
}

func decodeHistoryV2Page(t *testing.T, recorder *httptest.ResponseRecorder) historyV2Page {
	t.Helper()
	var page historyV2Page
	if err := json.Unmarshal(recorder.Body.Bytes(), &page); err != nil {
		t.Fatalf("decode history-v2 page: %v; body=%s", err, recorder.Body.String())
	}
	return page
}

func decodeHistoryV2Items(t *testing.T, page historyV2Page) []historyV2Item {
	t.Helper()
	items := make([]historyV2Item, len(page.Items))
	for i := range page.Items {
		if err := json.Unmarshal(page.Items[i], &items[i]); err != nil {
			t.Fatalf("decode history-v2 item %d: %v", i, err)
		}
	}
	return items
}

func historyV2ErrorCode(t *testing.T, recorder *httptest.ResponseRecorder) string {
	t.Helper()
	var body historyV2TypedError
	if err := json.Unmarshal(recorder.Body.Bytes(), &body); err != nil {
		t.Fatalf("decode typed error: %v; body=%s", err, recorder.Body.String())
	}
	if body.Schema != historyV2ErrorSchema || body.Error.Code == "" {
		t.Fatalf("not a typed history-v2 error: %+v", body)
	}
	return body.Error.Code
}

func TestHistoryV2_FreshEmptyIsSourceProven(t *testing.T) {
	s := newSQLiteTestStoreStopped(t)
	api := newHistoryV2API(s, time.Now, defaultHistoryV2Limits)

	response := serveHistoryV2(t, historyV2Mux(api), "/api/events/history-v2")
	if response.Code != http.StatusOK {
		t.Fatalf("status=%d body=%s", response.Code, response.Body.String())
	}
	page := decodeHistoryV2Page(t, response)
	if page.Schema != historyV2Schema || page.Watermark != "r1:s0" || page.SnapshotToken == "" || page.NextCursor != nil {
		t.Fatalf("unexpected empty page: %+v", page)
	}
	if page.Items == nil || len(page.Items) != 0 || !strings.Contains(response.Body.String(), `"items":[]`) {
		t.Fatalf("empty proof must encode items=[]: %s", response.Body.String())
	}
}

func TestHistoryV2_FrozenPagesSurviveAmendmentAndRetention(t *testing.T) {
	s := newSQLiteTestStoreStopped(t)
	base := time.Date(2026, 8, 31, 8, 0, 0, 0, time.UTC)
	times := []time.Duration{3 * time.Minute, time.Minute, 2 * time.Minute}
	for i := 1; i <= 3; i++ {
		applyHistoryRecordCommitted(t, s.db, historyV2Record(fmt.Sprintf("evt-%d", i), base.Add(times[i-1]), fmt.Sprintf("v%d", i)))
	}
	api := newHistoryV2API(s, time.Now, defaultHistoryV2Limits)
	mux := historyV2Mux(api)

	firstResponse := serveHistoryV2(t, mux, "/api/events/history-v2?limit=1")
	first := decodeHistoryV2Page(t, firstResponse)
	if first.Watermark != "r1:s3" || first.NextCursor == nil {
		t.Fatalf("first page=%+v", first)
	}
	firstItem := decodeHistoryV2Items(t, first)[0]
	if firstItem.SourceEventID != "evt-1" || firstItem.SourceRevision != 1 || firstItem.OccurrenceQuality != "exact" {
		t.Fatalf("first item=%+v", firstItem)
	}

	amendment := historyV2Record("evt-3", base.Add(10*time.Minute), "amended")
	applyHistoryRecordCommitted(t, s.db, amendment)
	if err := s.retainPolicy(context.Background(), nil, base.Add(4*time.Minute), 24*time.Hour, 2); err != nil {
		t.Fatalf("retain: %v", err)
	}

	secondResponse := serveHistoryV2(t, mux, "/api/events/history-v2?cursor="+*first.NextCursor)
	if secondResponse.Code != http.StatusOK {
		t.Fatalf("frozen page two status=%d body=%s", secondResponse.Code, secondResponse.Body.String())
	}
	second := decodeHistoryV2Page(t, secondResponse)
	secondItem := decodeHistoryV2Items(t, second)[0]
	if second.SnapshotToken != first.SnapshotToken || second.Watermark != "r1:s3" || secondItem.SourceEventID != "evt-2" || secondItem.SourceRevision != 2 || secondItem.Event.Metadata["marker"] != "v2" {
		t.Fatalf("old snapshot moved after mutation: page=%+v item=%+v", second, secondItem)
	}
	if second.NextCursor == nil {
		t.Fatal("frozen page two lost its terminal cursor")
	}
	third := decodeHistoryV2Page(t, serveHistoryV2(t, mux, "/api/events/history-v2?cursor="+*second.NextCursor))
	thirdItem := decodeHistoryV2Items(t, third)[0]
	if thirdItem.SourceEventID != "evt-3" || thirdItem.SourceRevision != 3 || thirdItem.Event.Metadata["marker"] != "v3" {
		t.Fatalf("old amended body moved inside snapshot: %+v", thirdItem)
	}

	freshResponse := serveHistoryV2(t, mux, "/api/events/history-v2?limit=10")
	fresh := decodeHistoryV2Page(t, freshResponse)
	freshItems := decodeHistoryV2Items(t, fresh)
	if fresh.Watermark != "r2:s4" {
		t.Fatalf("fresh watermark=%q, want r2:s4", fresh.Watermark)
	}
	got := []string{}
	for _, item := range freshItems {
		got = append(got, fmt.Sprintf("%s:%d:%s", item.SourceEventID, item.SourceRevision, item.Event.Metadata["marker"]))
	}
	if want := []string{"evt-1:1:v1", "evt-3:4:amended"}; !reflect.DeepEqual(got, want) {
		t.Fatalf("fresh items=%v, want %v", got, want)
	}
	var freshAmended historyV2Item
	for _, item := range freshItems {
		if item.SourceEventID == "evt-3" {
			freshAmended = item
		}
	}
	if freshAmended.OccurredAt != base.Add(2*time.Minute).Format(time.RFC3339Nano) || freshAmended.Event.At != freshAmended.OccurredAt || freshAmended.UpdatedAt != base.Add(10*time.Minute).Format(time.RFC3339Nano) || freshAmended.SourceETag == thirdItem.SourceETag {
		t.Fatalf("amendment occurrence/etag contract violated: old=%+v fresh=%+v", thirdItem, freshAmended)
	}
}

func TestHistoryV2_TupleOrderingAndIncrementalTie(t *testing.T) {
	s := newSQLiteTestStoreStopped(t)
	base := time.Date(2026, 8, 31, 9, 0, 0, 0, time.UTC)
	applyHistoryRecordCommitted(t, s.db, historyV2Record("evt-b", base, "b"))
	applyHistoryRecordCommitted(t, s.db, historyV2Record("evt-a", base, "a"))
	if _, err := s.db.Exec(`UPDATE events SET source_revision = 2 WHERE event_id IN ('evt-a','evt-b')`); err != nil {
		t.Fatalf("make revision tie: %v", err)
	}
	api := newHistoryV2API(s, time.Now, defaultHistoryV2Limits)
	mux := historyV2Mux(api)

	full := decodeHistoryV2Items(t, decodeHistoryV2Page(t, serveHistoryV2(t, mux, "/api/events/history-v2")))
	if got := []string{full[0].SourceEventID, full[1].SourceEventID}; !reflect.DeepEqual(got, []string{"evt-a", "evt-b"}) {
		t.Fatalf("tuple order=%v", got)
	}
	incremental := decodeHistoryV2Items(t, decodeHistoryV2Page(t, serveHistoryV2(t, mux, "/api/events/history-v2?after_source_revision=2&after_event_id=evt-a")))
	if len(incremental) != 1 || incremental[0].SourceEventID != "evt-b" {
		t.Fatalf("incremental tie page=%+v", incremental)
	}
}

func TestHistoryV2_BatchedSourceScanFreezesCompleteGeneration(t *testing.T) {
	s := newSQLiteTestStoreStopped(t)
	base := time.Date(2026, 8, 31, 10, 0, 0, 0, time.UTC)
	tx, err := s.db.Begin()
	if err != nil {
		t.Fatalf("begin seed: %v", err)
	}
	for i := range historyV2MaxLimit + 1 {
		event := historyV2Record(fmt.Sprintf("evt-%03d", i), base.Add(time.Duration(i)*time.Millisecond), fmt.Sprint(i))
		if err := applyHistoryRecord(tx, event); err != nil {
			_ = tx.Rollback()
			t.Fatalf("seed event %d: %v", i, err)
		}
	}
	if err := tx.Commit(); err != nil {
		t.Fatalf("commit seed: %v", err)
	}
	api := newHistoryV2API(s, time.Now, defaultHistoryV2Limits)
	mux := historyV2Mux(api)
	first := decodeHistoryV2Page(t, serveHistoryV2(t, mux, "/api/events/history-v2?limit=500"))
	if first.Watermark != "r1:s501" || len(first.Items) != 500 || first.NextCursor == nil {
		t.Fatalf("first batched page watermark=%q items=%d next=%v", first.Watermark, len(first.Items), first.NextCursor)
	}
	second := decodeHistoryV2Page(t, serveHistoryV2(t, mux, "/api/events/history-v2?cursor="+*first.NextCursor))
	items := decodeHistoryV2Items(t, second)
	if second.Watermark != first.Watermark || second.SnapshotToken != first.SnapshotToken || second.NextCursor != nil || len(items) != 1 || items[0].SourceRevision != 501 || items[0].SourceEventID != "evt-500" {
		t.Fatalf("terminal batched page=%+v items=%+v", second, items)
	}
}

func TestHistoryV2_CursorValidationExpirationAndRestartLoss(t *testing.T) {
	s := newSQLiteTestStoreStopped(t)
	base := time.Now().UTC()
	applyHistoryRecordCommitted(t, s.db, historyV2Record("evt-1", base, "1"))
	applyHistoryRecordCommitted(t, s.db, historyV2Record("evt-2", base.Add(time.Second), "2"))
	now := base
	api := newHistoryV2API(s, func() time.Time { return now }, defaultHistoryV2Limits)
	mux := historyV2Mux(api)

	bad := serveHistoryV2(t, mux, "/api/events/history-v2?cursor=not-a-token")
	if bad.Code != http.StatusBadRequest || historyV2ErrorCode(t, bad) != "invalid_history_cursor" {
		t.Fatalf("malformed cursor response=%d %s", bad.Code, bad.Body.String())
	}
	unknownToken := base64.RawURLEncoding.EncodeToString(make([]byte, 24))
	unknown := serveHistoryV2(t, mux, "/api/events/history-v2?cursor="+unknownToken)
	if unknown.Code != http.StatusGone || historyV2ErrorCode(t, unknown) != "cursor_expired" {
		t.Fatalf("unknown cursor response=%d %s", unknown.Code, unknown.Body.String())
	}

	first := decodeHistoryV2Page(t, serveHistoryV2(t, mux, "/api/events/history-v2?limit=1"))
	if first.NextCursor == nil {
		t.Fatal("missing next cursor")
	}
	restarted := newHistoryV2API(s, func() time.Time { return now }, defaultHistoryV2Limits)
	lost := serveHistoryV2(t, historyV2Mux(restarted), "/api/events/history-v2?cursor="+*first.NextCursor)
	if lost.Code != http.StatusGone || historyV2ErrorCode(t, lost) != "cursor_expired" {
		t.Fatalf("restart-lost cursor response=%d %s", lost.Code, lost.Body.String())
	}

	now = now.Add(31 * time.Second)
	expired := serveHistoryV2(t, mux, "/api/events/history-v2?cursor="+*first.NextCursor)
	if expired.Code != http.StatusGone || historyV2ErrorCode(t, expired) != "cursor_expired" {
		t.Fatalf("expired cursor response=%d %s", expired.Code, expired.Body.String())
	}
}

func TestHistoryV2_SnapshotTTLStartsAfterCompletedBuild(t *testing.T) {
	s := newSQLiteTestStoreStopped(t)
	base := time.Date(2026, 9, 1, 12, 0, 0, 0, time.UTC)
	applyHistoryRecordCommitted(t, s.db, historyV2Record("evt-1", base, "1"))
	applyHistoryRecordCommitted(t, s.db, historyV2Record("evt-2", base.Add(time.Second), "2"))

	now := base
	limits := defaultHistoryV2Limits
	store := newHistoryV2SnapshotStore(func() time.Time { return now }, limits, func() (string, error) {
		// Token allocation happens after the frozen database read. Advancing the
		// clock here deterministically models a build that took longer than the
		// TTL without relying on a slow test.
		now = now.Add(limits.ttl + time.Second)
		return randomHistoryV2Token()
	})
	snapshot, err := store.buildOrAcquire(context.Background(), s, historyV2Query{limit: 1})
	if err != nil {
		t.Fatalf("build delayed snapshot: %v", err)
	}
	cursor := snapshot.cursors[1]
	if cursor == "" {
		t.Fatal("delayed snapshot has no cursor")
	}
	store.release(snapshot)
	pageTwo, offset, err := store.acquireCursor(cursor)
	if err != nil {
		t.Fatalf("freshly admitted delayed snapshot expired immediately: %v", err)
	}
	if pageTwo != snapshot || offset != 1 {
		t.Fatalf("cursor resolved snapshot=%p offset=%d, want %p/1", pageTwo, offset, snapshot)
	}
	store.release(pageTwo)
}

func TestHistoryV2_ByteAndAdmissionCaps(t *testing.T) {
	s := newSQLiteTestStoreStopped(t)
	base := time.Now().UTC()
	large := historyV2Record("large", base, strings.Repeat("x", 512))
	applyHistoryRecordCommitted(t, s.db, large)
	applyHistoryRecordCommitted(t, s.db, historyV2Record("small", base.Add(time.Second), "small"))

	tiny := defaultHistoryV2Limits
	tiny.maxTokenBytes = 128
	tiny.maxAggregateBytes = 256
	tooLarge := serveHistoryV2(t, historyV2Mux(newHistoryV2API(s, time.Now, tiny)), "/api/events/history-v2")
	if tooLarge.Code != http.StatusServiceUnavailable || historyV2ErrorCode(t, tooLarge) != "history_snapshot_too_large" {
		t.Fatalf("byte cap response=%d %s", tooLarge.Code, tooLarge.Body.String())
	}

	limits := defaultHistoryV2Limits
	limits.maxTokens = 1
	store := newHistoryV2SnapshotStore(time.Now, limits, randomHistoryV2Token)
	first, err := store.buildOrAcquire(context.Background(), s, historyV2Query{limit: 1})
	if err != nil {
		t.Fatalf("first admission: %v", err)
	}
	oldCursor := first.cursors[1]
	if oldCursor == "" {
		t.Fatal("first bounded snapshot has no cursor")
	}
	_, err = store.buildOrAcquire(context.Background(), s, historyV2Query{afterRevision: 1, afterEventID: "large", limit: 1})
	if !errors.Is(err, errHistoryV2SnapshotCapacity) {
		t.Fatalf("second admission error=%v, want capacity", err)
	}
	store.release(first)
	second, err := store.buildOrAcquire(context.Background(), s, historyV2Query{afterRevision: 1, afterEventID: "large", limit: 1})
	if err != nil {
		t.Fatalf("idle LRU admission: %v", err)
	}
	store.release(second)
	if _, _, err := store.acquireCursor(oldCursor); !errors.Is(err, errHistoryV2CursorExpired) {
		t.Fatalf("evicted LRU cursor error=%v, want expired", err)
	}
	if tokens, bytes := store.historyV2SnapshotStats(); tokens != 1 || bytes <= 0 || bytes > limits.maxAggregateBytes {
		t.Fatalf("snapshot bounds tokens=%d bytes=%d", tokens, bytes)
	}

	aggregateLimits := defaultHistoryV2Limits
	aggregateLimits.maxTokens = 3
	aggregateStore := newHistoryV2SnapshotStore(time.Now, aggregateLimits, randomHistoryV2Token)
	aggregateFirst, err := aggregateStore.buildOrAcquire(context.Background(), s, historyV2Query{limit: 1})
	if err != nil {
		t.Fatalf("aggregate first admission: %v", err)
	}
	aggregateStore.limits.maxAggregateBytes = aggregateFirst.bytes + 1
	if _, err := aggregateStore.buildOrAcquire(context.Background(), s, historyV2Query{afterRevision: 1, afterEventID: "large", limit: 1}); !errors.Is(err, errHistoryV2SnapshotCapacity) {
		t.Fatalf("aggregate admission error=%v, want capacity", err)
	}
	aggregateStore.release(aggregateFirst)
}

func TestHistoryV2_ConcurrentIdenticalRequestsCoalesce(t *testing.T) {
	s := newSQLiteTestStoreStopped(t)
	base := time.Now().UTC()
	for i := range 20 {
		applyHistoryRecordCommitted(t, s.db, historyV2Record(fmt.Sprintf("evt-%02d", i), base.Add(time.Duration(i)*time.Second), fmt.Sprint(i)))
	}
	api := newHistoryV2API(s, time.Now, defaultHistoryV2Limits)
	mux := historyV2Mux(api)

	const workers = 24
	type result struct {
		status    int
		token     string
		schema    string
		code      string
		retryable bool
		err       string
	}
	results := make(chan result, workers)
	var wg sync.WaitGroup
	for range workers {
		wg.Add(1)
		go func() {
			defer wg.Done()
			response := httptest.NewRecorder()
			mux.ServeHTTP(response, httptest.NewRequest(http.MethodGet, "/api/events/history-v2?limit=7", nil))
			got := result{status: response.Code}
			if response.Code == http.StatusServiceUnavailable {
				var body historyV2TypedError
				if err := json.Unmarshal(response.Body.Bytes(), &body); err != nil {
					got.err = err.Error()
				} else {
					got.schema = body.Schema
					got.code = body.Error.Code
					got.retryable = body.Error.Retryable
				}
				results <- got
				return
			}
			if response.Code != http.StatusOK {
				got.err = response.Body.String()
				results <- got
				return
			}
			var page historyV2Page
			if err := json.Unmarshal(response.Body.Bytes(), &page); err != nil {
				got.err = err.Error()
				results <- got
				return
			}
			got.token = page.SnapshotToken
			results <- got
		}()
	}
	wg.Wait()
	close(results)
	var first string
	successes := 0
	for got := range results {
		if got.err != "" {
			t.Fatalf("concurrent request status=%d failed: %s", got.status, got.err)
		}
		if got.status == http.StatusServiceUnavailable {
			if got.schema != historyV2ErrorSchema || got.code != "history_response_capacity" || !got.retryable {
				t.Fatalf("capacity response schema=%q code=%q retryable=%v", got.schema, got.code, got.retryable)
			}
			continue
		}
		if got.status != http.StatusOK {
			t.Fatalf("concurrent request status=%d", got.status)
		}
		successes++
		if first == "" {
			first = got.token
		}
		if got.token != first {
			t.Fatalf("identical successful requests did not coalesce: %q vs %q", first, got.token)
		}
	}
	if successes == 0 {
		t.Fatal("all concurrent requests were rejected; want at least one successful response")
	}
	if count, _ := api.snapshots.historyV2SnapshotStats(); count != 1 {
		t.Fatalf("snapshot count=%d, want 1", count)
	}
}

type historyV2DeadlineWriter struct {
	header   http.Header
	started  chan struct{}
	startOne sync.Once
	mu       sync.Mutex
	deadline time.Time
	status   int
}

func newHistoryV2DeadlineWriter() *historyV2DeadlineWriter {
	return &historyV2DeadlineWriter{header: make(http.Header), started: make(chan struct{})}
}

func (w *historyV2DeadlineWriter) Header() http.Header { return w.header }

func (w *historyV2DeadlineWriter) WriteHeader(status int) { w.status = status }

func (w *historyV2DeadlineWriter) SetWriteDeadline(deadline time.Time) error {
	w.mu.Lock()
	w.deadline = deadline
	w.mu.Unlock()
	return nil
}

func (w *historyV2DeadlineWriter) Write(_ []byte) (int, error) {
	w.startOne.Do(func() { close(w.started) })
	w.mu.Lock()
	deadline := w.deadline
	w.mu.Unlock()
	if deadline.IsZero() {
		return 0, errors.New("history-v2 test writer received no write deadline")
	}
	timer := time.NewTimer(time.Until(deadline))
	defer timer.Stop()
	<-timer.C
	return 0, context.DeadlineExceeded
}

func TestHistoryV2_SlowWriterDeadlineReleasesResponseAndSnapshot(t *testing.T) {
	s := newSQLiteTestStoreStopped(t)
	applyHistoryRecordCommitted(t, s.db, historyV2Record("slow-writer", time.Now().UTC(), "blocked"))
	limits := defaultHistoryV2Limits
	limits.maxResponses = 1
	limits.responseTimeout = 100 * time.Millisecond
	api := newHistoryV2API(s, time.Now, limits)
	mux := historyV2Mux(api)

	writer := newHistoryV2DeadlineWriter()
	done := make(chan struct{})
	go func() {
		defer close(done)
		mux.ServeHTTP(writer, httptest.NewRequest(http.MethodGet, "/api/events/history-v2", nil))
	}()

	select {
	case <-writer.started:
	case <-time.After(time.Second):
		t.Fatal("slow writer never reached response body")
	}
	capacity := serveHistoryV2(t, mux, "/api/events/history-v2")
	if capacity.Code != http.StatusServiceUnavailable || historyV2ErrorCode(t, capacity) != "history_response_capacity" {
		t.Fatalf("concurrent response status=%d body=%s", capacity.Code, capacity.Body.String())
	}
	select {
	case <-done:
	case <-time.After(time.Second):
		t.Fatal("slow writer was not released by its deadline")
	}
	if slots := len(api.responseSlots); slots != 0 {
		t.Fatalf("response slots=%d after deadline, want 0", slots)
	}
	api.snapshots.mu.Lock()
	for token, snapshot := range api.snapshots.snapshots {
		if snapshot.inUse != 0 {
			api.snapshots.mu.Unlock()
			t.Fatalf("snapshot %q inUse=%d after deadline, want 0", token, snapshot.inUse)
		}
	}
	api.snapshots.mu.Unlock()

	recovered := serveHistoryV2(t, mux, "/api/events/history-v2")
	if recovered.Code != http.StatusOK {
		t.Fatalf("request after deadline status=%d body=%s", recovered.Code, recovered.Body.String())
	}
}

func TestHistoryV2_ResponseAdmissionIsBounded(t *testing.T) {
	s := newSQLiteTestStoreStopped(t)
	limits := defaultHistoryV2Limits
	limits.maxResponses = 2
	api := newHistoryV2API(s, time.Now, limits)
	api.responseSlots <- struct{}{}
	api.responseSlots <- struct{}{}
	t.Cleanup(func() {
		<-api.responseSlots
		<-api.responseSlots
	})

	response := serveHistoryV2(t, historyV2Mux(api), "/api/events/history-v2")
	if response.Code != http.StatusServiceUnavailable || historyV2ErrorCode(t, response) != "history_response_capacity" {
		t.Fatalf("response capacity status=%d body=%s", response.Code, response.Body.String())
	}
}

func TestHistoryV2_DirectLookupIsAuthoritative(t *testing.T) {
	s := newSQLiteTestStoreStopped(t)
	base := time.Now().UTC()
	applyHistoryRecordCommitted(t, s.db, historyV2Record("evt/direct#1", base, "original"))
	api := newHistoryV2API(s, time.Now, defaultHistoryV2Limits)
	mux := historyV2Mux(api)
	items := decodeHistoryV2Items(t, decodeHistoryV2Page(t, serveHistoryV2(t, mux, "/api/events/history-v2")))
	if len(items) != 1 {
		t.Fatalf("items=%d, want 1", len(items))
	}
	for _, want := range items {
		response := serveHistoryV2(t, mux, "/api/events/history-v2/"+want.EventKey)
		if response.Code != http.StatusOK {
			t.Fatalf("direct %q status=%d body=%s", want.EventKey, response.Code, response.Body.String())
		}
		var got historyV2Item
		if err := json.Unmarshal(response.Body.Bytes(), &got); err != nil {
			t.Fatalf("decode direct: %v", err)
		}
		if !reflect.DeepEqual(got, want) {
			t.Fatalf("direct item differs\n got: %+v\nwant: %+v", got, want)
		}
	}

	missingKey := base64.RawURLEncoding.EncodeToString([]byte("definitely-missing"))
	missing := serveHistoryV2(t, mux, "/api/events/history-v2/"+missingKey)
	if missing.Code != http.StatusNotFound || historyV2ErrorCode(t, missing) != "event_not_found" {
		t.Fatalf("missing response=%d %s", missing.Code, missing.Body.String())
	}

	// Go's non-strict base64 decoder accepts YR/YS/YT as aliases for the
	// canonical one-byte key YQ. Aliases are client input errors, never source
	// corruption or alternate identities.
	applyHistoryRecordCommitted(t, s.db, historyV2Record("a", base.Add(time.Second), "canonical"))
	alias := serveHistoryV2(t, mux, "/api/events/history-v2/YR")
	if alias.Code != http.StatusBadRequest || historyV2ErrorCode(t, alias) != "invalid_event_key" {
		t.Fatalf("noncanonical key response=%d %s", alias.Code, alias.Body.String())
	}
}

func TestHistoryV2_ImportedRowsUseStableLegacyFallback(t *testing.T) {
	base := time.Now().UTC().Add(-time.Hour).Truncate(time.Second)
	legacy := []protocol.EventJSON{historyV2Record("legacy-id", base, "imported")}
	dir := t.TempDir()
	jsonlPath := dir + "/events.jsonl"
	writeJSONL(t, jsonlPath, legacy)
	s, err := newSQLiteEventStore(dir+"/events.db", jsonlPath, testLogger())
	if err != nil {
		t.Fatalf("import legacy history: %v", err)
	}
	t.Cleanup(func() { _ = s.db.Close() })
	api := newHistoryV2API(s, time.Now, defaultHistoryV2Limits)
	mux := historyV2Mux(api)
	items := decodeHistoryV2Items(t, decodeHistoryV2Page(t, serveHistoryV2(t, mux, "/api/events/history-v2")))
	if len(items) != 1 {
		t.Fatalf("imported items=%d, want 1", len(items))
	}
	for _, item := range items {
		if item.OccurrenceQuality != "legacy_fallback" {
			t.Fatalf("imported item claimed exact occurrence: %+v", item)
		}
		if item.EventKey == "" || item.SourceETag == "" {
			t.Fatalf("imported item lacks stable identity: %+v", item)
		}
	}
	freshAPI := newHistoryV2API(s, time.Now, defaultHistoryV2Limits)
	freshItems := decodeHistoryV2Items(t, decodeHistoryV2Page(t, serveHistoryV2(t, historyV2Mux(freshAPI), "/api/events/history-v2")))
	for i := range items {
		if items[i].EventKey != freshItems[i].EventKey || items[i].SourceETag != freshItems[i].SourceETag {
			t.Fatalf("legacy identity changed across process-local snapshot stores: old=%+v fresh=%+v", items[i], freshItems[i])
		}
	}

	noIDDir := t.TempDir()
	noIDPath := noIDDir + "/events.jsonl"
	writeJSONL(t, noIDPath, []protocol.EventJSON{historyV2Record("", base.Add(time.Second), "imported-noid")})
	noIDStore, err := newSQLiteEventStore(noIDDir+"/events.db", noIDPath, testLogger())
	if err != nil {
		t.Fatalf("import no-id history: %v", err)
	}
	t.Cleanup(func() { _ = noIDStore.db.Close() })
	noIDResponse := serveHistoryV2(t, historyV2Mux(newHistoryV2API(noIDStore, time.Now, defaultHistoryV2Limits)), "/api/events/history-v2")
	if noIDResponse.Code != http.StatusServiceUnavailable || historyV2ErrorCode(t, noIDResponse) != "history_source_identity_unavailable" {
		t.Fatalf("no-id source response=%d %s", noIDResponse.Code, noIDResponse.Body.String())
	}
}

func TestHistoryV2_MalformedRetainedRowFailsClosed(t *testing.T) {
	s := newSQLiteTestStoreStopped(t)
	if _, err := s.db.Exec(`
		INSERT INTO events(event_id, at, kind, stream, updated_at, source_revision, metadata)
		VALUES('bad-row', 'not-a-time', 'present', 'driveway/bike', 'still-not-a-time', 0, '{bad')
	`); err != nil {
		t.Fatalf("insert malformed row: %v", err)
	}
	api := newHistoryV2API(s, time.Now, defaultHistoryV2Limits)
	mux := historyV2Mux(api)
	page := serveHistoryV2(t, mux, "/api/events/history-v2")
	if page.Code != http.StatusServiceUnavailable || historyV2ErrorCode(t, page) != "history_source_malformed" {
		t.Fatalf("malformed page response=%d %s", page.Code, page.Body.String())
	}
	key := base64.RawURLEncoding.EncodeToString([]byte("bad-row"))
	direct := serveHistoryV2(t, mux, "/api/events/history-v2/"+key)
	if direct.Code != http.StatusServiceUnavailable || historyV2ErrorCode(t, direct) != "history_source_malformed" {
		t.Fatalf("malformed direct response=%d %s", direct.Code, direct.Body.String())
	}
}

func TestHistoryV2_RevisionTupleQueryUsesExactIndex(t *testing.T) {
	s := newSQLiteTestStoreStopped(t)
	rows, err := s.db.Query(`EXPLAIN QUERY PLAN `+historyV2SourceQuery, 0, "", 100, historyV2MaxLimit)
	if err != nil {
		t.Fatalf("explain history-v2 source query: %v", err)
	}
	defer rows.Close()
	var details []string
	for rows.Next() {
		var id, parent, unused int
		var detail string
		if err := rows.Scan(&id, &parent, &unused, &detail); err != nil {
			t.Fatalf("scan plan: %v", err)
		}
		details = append(details, detail)
	}
	plan := strings.Join(details, " | ")
	if !strings.Contains(plan, "events_source_revision") || strings.Contains(strings.ToUpper(plan), "TEMP B-TREE") {
		t.Fatalf("unexpected tuple query plan: %s", plan)
	}
}

func TestHistoryV2_RouteGateAndLegacyBytes(t *testing.T) {
	s := newSQLiteTestStoreStopped(t)
	applyHistoryRecordCommitted(t, s.db, historyV2Record("legacy-proof", time.Now().UTC(), "same"))
	legacyBefore := doServeHistory(t, s, "/api/events/history?limit=10")

	mux := http.NewServeMux()
	mux.HandleFunc("GET /api/events/history", s.serveHistory)
	registerHistoryV2Routes(mux, s, true, historyV2TestToken, time.Now)
	legacyAfter := serveHistoryV2(t, mux, "/api/events/history?limit=10")
	if legacyAfter.Code != legacyBefore.Code || !reflect.DeepEqual(legacyAfter.Header(), legacyBefore.Header()) || legacyAfter.Body.String() != legacyBefore.Body.String() {
		t.Fatalf("legacy route changed\nbefore: %d %#v %s\nafter:  %d %#v %s", legacyBefore.Code, legacyBefore.Header(), legacyBefore.Body.String(), legacyAfter.Code, legacyAfter.Header(), legacyAfter.Body.String())
	}

	disabledMux := http.NewServeMux()
	registerHistoryV2Routes(disabledMux, s, false, "", time.Now)
	disabled := serveHistoryV2(t, disabledMux, "/api/events/history-v2")
	if disabled.Code != http.StatusNotFound {
		t.Fatalf("disabled route status=%d, want 404", disabled.Code)
	}

	jsonl, err := newEventStore(t.TempDir()+"/events.jsonl", testLogger())
	if err != nil {
		t.Fatalf("new JSONL store: %v", err)
	}
	jsonlMux := http.NewServeMux()
	registerHistoryV2Routes(jsonlMux, jsonl, true, historyV2TestToken, time.Now)
	unavailable := serveHistoryV2Authorized(t, jsonlMux, "/api/events/history-v2", historyV2TestToken)
	if unavailable.Code != http.StatusServiceUnavailable || historyV2ErrorCode(t, unavailable) != "history_v2_unavailable" {
		t.Fatalf("JSONL v2 response=%d %s", unavailable.Code, unavailable.Body.String())
	}

	authMux := http.NewServeMux()
	registerHistoryV2Routes(authMux, s, true, historyV2TestToken, time.Now)
	unauthorized := serveHistoryV2(t, authMux, "/api/events/history-v2")
	if unauthorized.Code != http.StatusUnauthorized || historyV2ErrorCode(t, unauthorized) != "history_v2_unauthorized" {
		t.Fatalf("unauthorized v2 response=%d %s", unauthorized.Code, unauthorized.Body.String())
	}
	authorized := serveHistoryV2Authorized(t, authMux, "/api/events/history-v2", historyV2TestToken)
	if authorized.Code != http.StatusOK {
		t.Fatalf("authorized v2 response=%d %s", authorized.Code, authorized.Body.String())
	}

	missingAuthMux := http.NewServeMux()
	registerHistoryV2Routes(missingAuthMux, s, true, "short", time.Now)
	missingAuth := serveHistoryV2Authorized(t, missingAuthMux, "/api/events/history-v2", "short")
	if missingAuth.Code != http.StatusServiceUnavailable || historyV2ErrorCode(t, missingAuth) != "history_v2_auth_unavailable" {
		t.Fatalf("missing auth config response=%d %s", missingAuth.Code, missingAuth.Body.String())
	}
}

func TestHistoryV2_QueryAdmissionIsStrict(t *testing.T) {
	s := newSQLiteTestStoreStopped(t)
	mux := historyV2Mux(newHistoryV2API(s, time.Now, defaultHistoryV2Limits))
	for _, target := range []string{
		"/api/events/history-v2?limit=0",
		"/api/events/history-v2?limit=501",
		"/api/events/history-v2?after_source_revision=1",
		"/api/events/history-v2?cursor=x&limit=1",
		"/api/events/history-v2?unknown=1",
	} {
		response := serveHistoryV2(t, mux, target)
		if response.Code != http.StatusBadRequest {
			t.Fatalf("%s status=%d body=%s", target, response.Code, response.Body.String())
		}
	}
	ahead := serveHistoryV2(t, mux, "/api/events/history-v2?after_source_revision=1&after_event_id=evt")
	if ahead.Code != http.StatusConflict || historyV2ErrorCode(t, ahead) != "history_source_cursor_ahead" {
		t.Fatalf("ahead cursor response=%d %s", ahead.Code, ahead.Body.String())
	}
}

func TestLoadConfig_HistoryV2DefaultOffAndExplicitOn(t *testing.T) {
	t.Setenv("HISTORY_V2_ENABLED", "")
	t.Setenv("HISTORY_V2_TOKEN", "")
	if loadConfig().HistoryV2Enabled {
		t.Fatal("history-v2 enabled by default")
	}
	t.Setenv("HISTORY_V2_ENABLED", "1")
	t.Setenv("HISTORY_V2_TOKEN", historyV2TestToken)
	if cfg := loadConfig(); !cfg.HistoryV2Enabled || cfg.HistoryV2Token != historyV2TestToken {
		t.Fatal("HISTORY_V2_ENABLED=1 did not enable history-v2")
	}
}
