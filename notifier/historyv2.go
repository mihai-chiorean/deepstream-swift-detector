// historyv2.go exposes the immutable SQLite source-sync surface consumed by
// builder-side projections and optional derivatives. Its
// revision-ordered page is not the occurrence-ordered mobile inbox.
// It is deliberately additive and dark by default: the legacy history route
// and the JSONL default do not pass through any of this code.
package main

import (
	"context"
	"crypto/rand"
	"crypto/sha256"
	"crypto/subtle"
	"database/sql"
	"encoding/base64"
	"encoding/json"
	"errors"
	"fmt"
	"net/http"
	"net/url"
	"strconv"
	"strings"
	"sync"
	"time"
	"unicode/utf8"

	"github.com/mihai-chiorean/edgelink/protocol"
)

const (
	historyV2Schema       = "swift-edge-vision.history-v2-page/v1"
	historyV2ItemSchema   = "swift-edge-vision.history-v2-item/v1"
	historyV2ErrorSchema  = "swift-edge-vision.error/v1"
	historyV2DefaultLimit = 500
	historyV2MaxLimit     = 500
	historyV2AuthMinBytes = 32
	historyV2AuthMaxBytes = 256
)

var defaultHistoryV2Limits = historyV2Limits{
	maxTokens:         2,
	ttl:               30 * time.Second,
	maxTokenBytes:     32 << 20,
	maxAggregateBytes: 64 << 20,
	maxResponses:      2,
	responseTimeout:   30 * time.Second,
}

type historyV2Limits struct {
	maxTokens         int
	ttl               time.Duration
	maxTokenBytes     int64
	maxAggregateBytes int64
	maxResponses      int
	responseTimeout   time.Duration
}

type historyV2Watermark struct {
	retentionGeneration int64
	sourceHighWatermark int64
}

func (w historyV2Watermark) String() string {
	return fmt.Sprintf("r%d:s%d", w.retentionGeneration, w.sourceHighWatermark)
}

type historyV2Item struct {
	Schema            string             `json:"schema"`
	EventKey          string             `json:"event_key"`
	SourceEventID     string             `json:"source_event_id"`
	SourceRevision    int64              `json:"source_revision"`
	SourceETag        string             `json:"source_etag"`
	OccurredAt        string             `json:"occurred_at"`
	UpdatedAt         string             `json:"updated_at"`
	OccurrenceQuality string             `json:"occurrence_quality"`
	Event             protocol.EventJSON `json:"event"`
}

type historyV2Page struct {
	Schema        string            `json:"schema"`
	SnapshotToken string            `json:"snapshot_token"`
	Watermark     string            `json:"watermark"`
	NextCursor    *string           `json:"next_cursor"`
	Items         []json.RawMessage `json:"items"`
}

type historyV2TypedError struct {
	Schema string                 `json:"schema"`
	Error  historyV2ErrorResource `json:"error"`
}

type historyV2ErrorResource struct {
	Code      string `json:"code"`
	Message   string `json:"message"`
	Retryable bool   `json:"retryable"`
}

func writeHistoryV2JSON(w http.ResponseWriter, status int, v any) {
	body, err := json.Marshal(v)
	if err != nil {
		status = http.StatusInternalServerError
		body = []byte(`{"schema":"swift-edge-vision.error/v1","error":{"code":"encoding_failed","message":"response encoding failed","retryable":true}}`)
	}
	w.Header().Set("Content-Type", "application/json")
	w.Header().Set("Cache-Control", "no-store")
	w.WriteHeader(status)
	_, _ = w.Write(body)
}

func writeHistoryV2Error(w http.ResponseWriter, status int, code, message string, retryable bool) {
	writeHistoryV2JSON(w, status, historyV2TypedError{
		Schema: historyV2ErrorSchema,
		Error: historyV2ErrorResource{
			Code: code, Message: message, Retryable: retryable,
		},
	})
}

type historyV2API struct {
	store           *sqliteEventStore
	snapshots       *historyV2SnapshotStore
	responseSlots   chan struct{}
	responseTimeout time.Duration
}

func registerHistoryV2Routes(mux *http.ServeMux, store historyStore, enabled bool, authToken string, now func() time.Time) {
	if !enabled {
		return
	}
	sqliteStore, _ := store.(*sqliteEventStore)
	api := newHistoryV2API(sqliteStore, now, defaultHistoryV2Limits)
	mux.HandleFunc("GET /api/events/history-v2", authorizeHistoryV2(authToken, api.servePage))
	mux.HandleFunc("GET /api/events/history-v2/{event_key}", authorizeHistoryV2(authToken, api.serveDirect))
	registerMobileHistoryRoutes(mux, api, authToken)
}

func newHistoryV2API(store *sqliteEventStore, now func() time.Time, limits historyV2Limits) *historyV2API {
	if now == nil {
		now = time.Now
	}
	maxResponses := limits.maxResponses
	if maxResponses < 1 {
		maxResponses = 1
	}
	responseTimeout := limits.responseTimeout
	if responseTimeout <= 0 {
		responseTimeout = 30 * time.Second
	}
	return &historyV2API{
		store:           store,
		snapshots:       newHistoryV2SnapshotStore(now, limits, randomHistoryV2Token),
		responseSlots:   make(chan struct{}, maxResponses),
		responseTimeout: responseTimeout,
	}
}

func validHistoryV2AuthToken(token string) bool {
	if len(token) < historyV2AuthMinBytes || len(token) > historyV2AuthMaxBytes {
		return false
	}
	for _, b := range []byte(token) {
		if b < 0x21 || b > 0x7e {
			return false
		}
	}
	return true
}

func authorizeHistoryV2(token string, next http.HandlerFunc) http.HandlerFunc {
	if !validHistoryV2AuthToken(token) {
		return func(w http.ResponseWriter, _ *http.Request) {
			writeHistoryV2Error(w, http.StatusServiceUnavailable, "history_v2_auth_unavailable", "history-v2 source authentication is not configured", false)
		}
	}
	expected := []byte("Bearer " + token)
	return func(w http.ResponseWriter, r *http.Request) {
		values := r.Header.Values("Authorization")
		if len(values) != 1 || subtle.ConstantTimeCompare([]byte(values[0]), expected) != 1 {
			w.Header().Set("WWW-Authenticate", "Bearer")
			writeHistoryV2Error(w, http.StatusUnauthorized, "history_v2_unauthorized", "history-v2 source authentication failed", false)
			return
		}
		next(w, r)
	}
}

func (a *historyV2API) beginResponse(w http.ResponseWriter, r *http.Request) (*http.Request, func(), bool) {
	select {
	case a.responseSlots <- struct{}{}:
	default:
		writeHistoryV2Error(w, http.StatusServiceUnavailable, "history_response_capacity", "history-v2 response capacity is temporarily exhausted", true)
		return r, func() {}, false
	}
	controller := http.NewResponseController(w)
	_ = controller.SetWriteDeadline(time.Now().Add(a.responseTimeout))
	ctx, cancel := context.WithTimeout(r.Context(), a.responseTimeout)
	cleanup := func() {
		cancel()
		_ = controller.SetWriteDeadline(time.Time{})
		<-a.responseSlots
	}
	return r.WithContext(ctx), cleanup, true
}

func (a *historyV2API) servePage(w http.ResponseWriter, r *http.Request) {
	if a.store == nil {
		writeHistoryV2Error(w, http.StatusServiceUnavailable, "history_v2_unavailable", "history-v2 requires the SQLite history backend", true)
		return
	}
	r, finish, admitted := a.beginResponse(w, r)
	if !admitted {
		return
	}
	defer finish()

	query, queryErr := parseHistoryV2Query(r.URL.Query())
	if queryErr != nil {
		writeHistoryV2Error(w, http.StatusBadRequest, "invalid_history_query", queryErr.Error(), false)
		return
	}

	var (
		snapshot *historyV2Snapshot
		offset   int
		err      error
	)
	if query.cursor != "" {
		if !validHistoryV2Opaque(query.cursor) {
			writeHistoryV2Error(w, http.StatusBadRequest, "invalid_history_cursor", "cursor is malformed", false)
			return
		}
		snapshot, offset, err = a.snapshots.acquireCursor(query.cursor)
	} else {
		snapshot, err = a.snapshots.buildOrAcquire(r.Context(), a.store, query)
	}
	if err != nil {
		a.writeSnapshotError(w, err)
		return
	}
	defer a.snapshots.release(snapshot)

	page := snapshot.page(offset)
	writeHistoryV2JSON(w, http.StatusOK, page)
}

func (a *historyV2API) writeSnapshotError(w http.ResponseWriter, err error) {
	switch {
	case errors.Is(err, errHistoryV2CursorExpired):
		writeHistoryV2Error(w, http.StatusGone, "cursor_expired", "history snapshot expired or was evicted", true)
	case errors.Is(err, errHistoryV2SnapshotTooLarge):
		writeHistoryV2Error(w, http.StatusServiceUnavailable, "history_snapshot_too_large", "history snapshot exceeds the encoded byte limit", true)
	case errors.Is(err, errHistoryV2SnapshotCapacity):
		writeHistoryV2Error(w, http.StatusServiceUnavailable, "history_snapshot_capacity", "history snapshot capacity is temporarily exhausted", true)
	case errors.Is(err, errHistoryV2MalformedSource):
		writeHistoryV2Error(w, http.StatusServiceUnavailable, "history_source_malformed", "history contains a malformed retained row", true)
	case errors.Is(err, errHistoryV2IdentityUnavailable):
		writeHistoryV2Error(w, http.StatusServiceUnavailable, "history_source_identity_unavailable", "a retained legacy row has no authoritative event identity", false)
	case errors.Is(err, errHistoryV2SourceCursorAhead):
		writeHistoryV2Error(w, http.StatusConflict, "history_source_cursor_ahead", "source cursor is ahead of the durable history watermark", false)
	default:
		writeHistoryV2Error(w, http.StatusServiceUnavailable, "history_source_unavailable", "history snapshot could not be read", true)
	}
}

func (a *historyV2API) serveDirect(w http.ResponseWriter, r *http.Request) {
	if a.store == nil {
		writeHistoryV2Error(w, http.StatusServiceUnavailable, "history_v2_unavailable", "history-v2 requires the SQLite history backend", true)
		return
	}
	r, finish, admitted := a.beginResponse(w, r)
	if !admitted {
		return
	}
	defer finish()
	if len(r.URL.Query()) != 0 {
		writeHistoryV2Error(w, http.StatusBadRequest, "invalid_event_key", "direct history lookup accepts no query parameters", false)
		return
	}
	eventKey := r.PathValue("event_key")
	if !validHistoryV2EventKey(eventKey) {
		writeHistoryV2Error(w, http.StatusBadRequest, "invalid_event_key", "event_key is malformed", false)
		return
	}
	item, found, err := lookupHistoryV2Item(r.Context(), a.store.db, eventKey)
	if err != nil {
		a.writeSnapshotError(w, err)
		return
	}
	if !found {
		writeHistoryV2Error(w, http.StatusNotFound, "event_not_found", "event is not retained", false)
		return
	}
	writeHistoryV2JSON(w, http.StatusOK, item)
}

type historyV2Query struct {
	afterRevision int64
	afterEventID  string
	limit         int
	cursor        string
}

func parseHistoryV2Query(values url.Values) (historyV2Query, error) {
	q := historyV2Query{limit: historyV2DefaultLimit}
	allowed := map[string]bool{
		"after_source_revision": true,
		"after_event_id":        true,
		"limit":                 true,
		"cursor":                true,
	}
	for key, entries := range values {
		if !allowed[key] || len(entries) != 1 {
			return q, fmt.Errorf("unexpected or repeated query parameter %q", key)
		}
	}
	if values.Has("cursor") {
		if len(values) != 1 || values.Get("cursor") == "" {
			return q, fmt.Errorf("cursor requests may contain only one non-empty cursor")
		}
		q.cursor = values.Get("cursor")
		return q, nil
	}
	if values.Has("after_source_revision") != values.Has("after_event_id") {
		return q, fmt.Errorf("after_source_revision and after_event_id must be supplied together")
	}
	if values.Has("after_source_revision") {
		revision, err := strconv.ParseInt(values.Get("after_source_revision"), 10, 64)
		if err != nil || revision < 0 {
			return q, fmt.Errorf("after_source_revision must be a non-negative integer")
		}
		q.afterRevision = revision
		q.afterEventID = values.Get("after_event_id")
		if len(q.afterEventID) > 4096 || !utf8.ValidString(q.afterEventID) {
			return q, fmt.Errorf("after_event_id must be valid UTF-8 and at most 4096 bytes")
		}
	}
	if values.Has("limit") {
		limit, err := strconv.Atoi(values.Get("limit"))
		if err != nil || limit < 1 || limit > historyV2MaxLimit {
			return q, fmt.Errorf("limit must be between 1 and %d", historyV2MaxLimit)
		}
		q.limit = limit
	}
	return q, nil
}

func randomHistoryV2Token() (string, error) {
	var raw [24]byte
	if _, err := rand.Read(raw[:]); err != nil {
		return "", err
	}
	return base64.RawURLEncoding.EncodeToString(raw[:]), nil
}

func validHistoryV2Opaque(value string) bool {
	if len(value) != 32 {
		return false
	}
	decoded, err := base64.RawURLEncoding.Strict().DecodeString(value)
	return err == nil && len(decoded) == 24 && base64.RawURLEncoding.EncodeToString(decoded) == value
}

func validHistoryV2EventKey(value string) bool {
	if value == "" || len(value) > 512 {
		return false
	}
	decoded, err := base64.RawURLEncoding.Strict().DecodeString(value)
	return err == nil && len(decoded) > 0 && utf8.Valid(decoded) && base64.RawURLEncoding.EncodeToString(decoded) == value
}

var (
	errHistoryV2CursorExpired       = errors.New("history-v2 cursor expired")
	errHistoryV2SnapshotTooLarge    = errors.New("history-v2 snapshot too large")
	errHistoryV2SnapshotCapacity    = errors.New("history-v2 snapshot capacity")
	errHistoryV2MalformedSource     = errors.New("history-v2 malformed source")
	errHistoryV2IdentityUnavailable = errors.New("history-v2 source identity unavailable")
	errHistoryV2SourceCursorAhead   = errors.New("history-v2 source cursor ahead")
)

type historyV2SnapshotKey struct {
	afterRevision int64
	afterEventID  string
	limit         int
	watermark     string
}

type historyV2Snapshot struct {
	token     string
	key       historyV2SnapshotKey
	items     []json.RawMessage
	cursors   map[int]string
	bytes     int64
	createdAt time.Time
	lastUsed  time.Time
	expiresAt time.Time
	inUse     int
}

func (s *historyV2Snapshot) page(offset int) historyV2Page {
	end := offset + s.key.limit
	if end > len(s.items) {
		end = len(s.items)
	}
	items := s.items[offset:end]
	if items == nil {
		items = []json.RawMessage{}
	}
	var next *string
	if end < len(s.items) {
		cursor := s.cursors[end]
		next = &cursor
	}
	return historyV2Page{
		Schema: historyV2Schema, SnapshotToken: s.token,
		Watermark: s.key.watermark, NextCursor: next, Items: items,
	}
}

type historyV2CursorRef struct {
	snapshot *historyV2Snapshot
	offset   int
}

type historyV2SnapshotStore struct {
	mu             sync.Mutex
	now            func() time.Time
	limits         historyV2Limits
	token          func() (string, error)
	snapshots      map[string]*historyV2Snapshot
	cursors        map[string]historyV2CursorRef
	aggregateBytes int64
}

func newHistoryV2SnapshotStore(now func() time.Time, limits historyV2Limits, token func() (string, error)) *historyV2SnapshotStore {
	return &historyV2SnapshotStore{
		now: now, limits: limits, token: token,
		snapshots: make(map[string]*historyV2Snapshot),
		cursors:   make(map[string]historyV2CursorRef),
	}
}

func (s *historyV2SnapshotStore) buildOrAcquire(ctx context.Context, dbStore *sqliteEventStore, q historyV2Query) (*historyV2Snapshot, error) {
	s.mu.Lock()
	defer s.mu.Unlock()
	lookupAt := s.now()
	s.purgeExpiredIdle(lookupAt)

	tx, err := dbStore.db.BeginTx(ctx, &sql.TxOptions{ReadOnly: true})
	if err != nil {
		return nil, err
	}
	defer func() { _ = tx.Rollback() }()

	watermark, err := readHistoryV2Watermark(tx)
	if err != nil {
		return nil, err
	}
	if q.afterRevision > watermark.sourceHighWatermark {
		return nil, errHistoryV2SourceCursorAhead
	}
	key := historyV2SnapshotKey{
		afterRevision: q.afterRevision, afterEventID: q.afterEventID,
		limit: q.limit, watermark: watermark.String(),
	}
	for _, snapshot := range s.snapshots {
		if snapshot.key == key && lookupAt.Before(snapshot.expiresAt) {
			snapshot.inUse++
			snapshot.lastUsed = lookupAt
			return snapshot, nil
		}
	}

	items, encodedBytes, err := buildHistoryV2Items(ctx, tx, q.afterRevision, q.afterEventID, watermark.sourceHighWatermark, s.limits.maxTokenBytes)
	if err != nil {
		return nil, err
	}
	if err := tx.Commit(); err != nil {
		return nil, err
	}
	if encodedBytes > s.limits.maxTokenBytes {
		return nil, errHistoryV2SnapshotTooLarge
	}
	token, err := s.uniqueToken(nil)
	if err != nil {
		return nil, err
	}
	localCursors := make(map[int]string)
	reserved := map[string]bool{token: true}
	for offset := q.limit; offset < len(items); offset += q.limit {
		cursor, err := s.uniqueToken(reserved)
		if err != nil {
			return nil, err
		}
		reserved[cursor] = true
		localCursors[offset] = cursor
	}
	// The TTL begins only after the complete frozen generation and all opaque
	// cursors exist. A slow but successful SQLite read must not return page one
	// with a token that already expired while it was being constructed.
	admittedAt := s.now()
	s.purgeExpiredIdle(admittedAt)
	if !s.makeCapacity(encodedBytes) {
		return nil, errHistoryV2SnapshotCapacity
	}
	snapshot := &historyV2Snapshot{
		token: token, key: key, items: items, bytes: encodedBytes,
		createdAt: admittedAt, lastUsed: admittedAt, expiresAt: admittedAt.Add(s.limits.ttl),
		inUse: 1, cursors: make(map[int]string),
	}
	for offset, cursor := range localCursors {
		snapshot.cursors[offset] = cursor
		s.cursors[cursor] = historyV2CursorRef{snapshot: snapshot, offset: offset}
	}
	s.snapshots[token] = snapshot
	s.aggregateBytes += encodedBytes
	return snapshot, nil
}

func (s *historyV2SnapshotStore) uniqueToken(reserved map[string]bool) (string, error) {
	for range 8 {
		token, err := s.token()
		if err != nil {
			return "", err
		}
		_, snapshotCollision := s.snapshots[token]
		_, cursorCollision := s.cursors[token]
		if !snapshotCollision && !cursorCollision && !reserved[token] {
			return token, nil
		}
	}
	return "", fmt.Errorf("allocate unique history-v2 token")
}

func (s *historyV2SnapshotStore) acquireCursor(cursor string) (*historyV2Snapshot, int, error) {
	s.mu.Lock()
	defer s.mu.Unlock()
	now := s.now()
	s.purgeExpiredIdle(now)
	ref, ok := s.cursors[cursor]
	if !ok || !now.Before(ref.snapshot.expiresAt) {
		return nil, 0, errHistoryV2CursorExpired
	}
	ref.snapshot.inUse++
	ref.snapshot.lastUsed = now
	return ref.snapshot, ref.offset, nil
}

func (s *historyV2SnapshotStore) release(snapshot *historyV2Snapshot) {
	if snapshot == nil {
		return
	}
	s.mu.Lock()
	defer s.mu.Unlock()
	if snapshot.inUse > 0 {
		snapshot.inUse--
	}
	snapshot.lastUsed = s.now()
	s.purgeExpiredIdle(snapshot.lastUsed)
}

func (s *historyV2SnapshotStore) purgeExpiredIdle(now time.Time) {
	for _, snapshot := range s.snapshots {
		if snapshot.inUse == 0 && !now.Before(snapshot.expiresAt) {
			s.remove(snapshot)
		}
	}
}

func (s *historyV2SnapshotStore) makeCapacity(bytes int64) bool {
	if bytes > s.limits.maxTokenBytes || bytes > s.limits.maxAggregateBytes {
		return false
	}
	for len(s.snapshots) >= s.limits.maxTokens || s.aggregateBytes+bytes > s.limits.maxAggregateBytes {
		var oldest *historyV2Snapshot
		for _, candidate := range s.snapshots {
			if candidate.inUse != 0 {
				continue
			}
			if oldest == nil || candidate.lastUsed.Before(oldest.lastUsed) {
				oldest = candidate
			}
		}
		if oldest == nil {
			return false
		}
		s.remove(oldest)
	}
	return true
}

func (s *historyV2SnapshotStore) remove(snapshot *historyV2Snapshot) {
	if current, ok := s.snapshots[snapshot.token]; !ok || current != snapshot {
		return
	}
	delete(s.snapshots, snapshot.token)
	for _, cursor := range snapshot.cursors {
		delete(s.cursors, cursor)
	}
	s.aggregateBytes -= snapshot.bytes
}

func readHistoryV2Watermark(tx *sql.Tx) (historyV2Watermark, error) {
	var watermark historyV2Watermark
	err := tx.QueryRow(`SELECT retention_generation, source_high_watermark FROM history_meta WHERE id = 1`).
		Scan(&watermark.retentionGeneration, &watermark.sourceHighWatermark)
	if err != nil {
		return watermark, fmt.Errorf("read history-v2 watermark: %w", err)
	}
	if watermark.retentionGeneration < 1 || watermark.sourceHighWatermark < 0 {
		return watermark, fmt.Errorf("%w: invalid history-v2 watermark", errHistoryV2MalformedSource)
	}
	return watermark, nil
}

const historyV2SourceQuery = `
	SELECT event_id, at, updated_at, source_revision, kind, stream,
	       occurrence_exact, ema, raw, sequence, config_rev, metadata
	FROM events
	WHERE (source_revision, event_id) > (?, ?)
	  AND source_revision <= ?
	ORDER BY source_revision ASC, event_id ASC
	LIMIT ?`

func buildHistoryV2Items(ctx context.Context, tx *sql.Tx, afterRevision int64, afterEventID string, highWatermark int64, maxBytes int64) ([]json.RawMessage, int64, error) {
	items := make([]json.RawMessage, 0, historyV2DefaultLimit)
	var encodedBytes int64 = 2 // enclosing array brackets
	cursorRevision, cursorEventID := afterRevision, afterEventID
	for {
		rows, err := tx.QueryContext(ctx, historyV2SourceQuery, cursorRevision, cursorEventID, highWatermark, historyV2MaxLimit)
		if err != nil {
			return nil, 0, err
		}
		batchCount := 0
		for rows.Next() {
			item, err := scanHistoryV2Item(rows.Scan)
			if err != nil {
				_ = rows.Close()
				return nil, 0, err
			}
			encoded, err := json.Marshal(item)
			if err != nil {
				_ = rows.Close()
				return nil, 0, fmt.Errorf("encode history-v2 item: %w", err)
			}
			encodedBytes += int64(len(encoded) + 1)
			if encodedBytes > maxBytes {
				_ = rows.Close()
				return nil, encodedBytes, errHistoryV2SnapshotTooLarge
			}
			items = append(items, json.RawMessage(encoded))
			cursorRevision, cursorEventID = item.SourceRevision, item.SourceEventID
			batchCount++
		}
		if err := rows.Err(); err != nil {
			_ = rows.Close()
			return nil, 0, err
		}
		if err := rows.Close(); err != nil {
			return nil, 0, err
		}
		if batchCount < historyV2MaxLimit {
			break
		}
	}
	if items == nil {
		items = []json.RawMessage{}
	}
	return items, encodedBytes, nil
}

type historyV2Scanner func(...any) error

func scanHistoryV2Item(scan historyV2Scanner) (historyV2Item, error) {
	var (
		sourceEventID, occurredStored, updatedStored string
		sourceRevision                               int64
		kind, stream, configRev, metadata            string
		occurrenceExact                              int
		ema, raw                                     float64
		sequence                                     int64
	)
	if err := scan(&sourceEventID, &occurredStored, &updatedStored, &sourceRevision,
		&kind, &stream, &occurrenceExact, &ema, &raw, &sequence, &configRev, &metadata); err != nil {
		if errors.Is(err, sql.ErrNoRows) {
			return historyV2Item{}, err
		}
		return historyV2Item{}, fmt.Errorf("%w: scan retained row: %v", errHistoryV2MalformedSource, err)
	}
	if sourceEventID == "" || !utf8.ValidString(sourceEventID) || sourceRevision < 0 || sequence < 0 ||
		(occurrenceExact != 0 && occurrenceExact != 1) {
		return historyV2Item{}, fmt.Errorf("%w: invalid source identity or revision", errHistoryV2MalformedSource)
	}
	if strings.HasPrefix(sourceEventID, noIDKeyPrefix) {
		return historyV2Item{}, errHistoryV2IdentityUnavailable
	}
	occurredAt, err := strictHistoryV2Time(occurredStored)
	if err != nil {
		return historyV2Item{}, err
	}
	updatedAt, err := strictHistoryV2Time(updatedStored)
	if err != nil {
		return historyV2Item{}, err
	}
	md := map[string]string{}
	if metadata != "" {
		if err := json.Unmarshal([]byte(metadata), &md); err != nil || md == nil {
			return historyV2Item{}, fmt.Errorf("%w: invalid metadata", errHistoryV2MalformedSource)
		}
	}
	event := protocol.EventJSON{
		EventID: sourceEventID, Kind: kind, StreamID: stream, Metadata: md,
		At: occurredAt, EMA: ema, Raw: raw, Sequence: uint64(sequence), ConfigRev: configRev,
	}
	quality := "legacy_fallback"
	if occurrenceExact == 1 {
		quality = "exact"
	}
	eventKey, err := historyV2EventKey(sourceEventID)
	if err != nil {
		return historyV2Item{}, err
	}
	item := historyV2Item{
		Schema: historyV2ItemSchema, EventKey: eventKey,
		SourceEventID: sourceEventID, SourceRevision: sourceRevision,
		OccurredAt: occurredAt, UpdatedAt: updatedAt, OccurrenceQuality: quality,
		Event: event,
	}
	item.SourceETag, err = sourceETag(item)
	if err != nil {
		return historyV2Item{}, err
	}
	return item, nil
}

func strictHistoryV2Time(stored string) (string, error) {
	parsed, err := time.Parse(time.RFC3339Nano, stored)
	if err != nil {
		return "", fmt.Errorf("%w: invalid timestamp", errHistoryV2MalformedSource)
	}
	return parsed.UTC().Format(time.RFC3339Nano), nil
}

func historyV2EventKey(sourceEventID string) (string, error) {
	key := base64.RawURLEncoding.EncodeToString([]byte(sourceEventID))
	if len(key) > 512 {
		return "", fmt.Errorf("%w: event identity exceeds key limit", errHistoryV2MalformedSource)
	}
	return key, nil
}

func sourceETag(item historyV2Item) (string, error) {
	item.SourceETag = ""
	canonical, err := json.Marshal(item)
	if err != nil {
		return "", fmt.Errorf("%w: encode source etag: %v", errHistoryV2MalformedSource, err)
	}
	digest := sha256.Sum256(canonical)
	return "sha256-" + base64.RawURLEncoding.EncodeToString(digest[:]), nil
}

func lookupHistoryV2Item(ctx context.Context, db *sql.DB, eventKey string) (historyV2Item, bool, error) {
	decoded, err := base64.RawURLEncoding.Strict().DecodeString(eventKey)
	if err != nil {
		return historyV2Item{}, false, err
	}
	tx, err := db.BeginTx(ctx, &sql.TxOptions{ReadOnly: true})
	if err != nil {
		return historyV2Item{}, false, err
	}
	defer func() { _ = tx.Rollback() }()
	row := tx.QueryRowContext(ctx, `SELECT event_id, at, updated_at, source_revision, kind, stream, occurrence_exact, ema, raw, sequence, config_rev, metadata FROM events WHERE event_id = ?`, string(decoded))
	item, scanErr := scanHistoryV2Item(row.Scan)
	switch {
	case scanErr == nil:
		if item.EventKey != eventKey {
			return historyV2Item{}, false, fmt.Errorf("%w: event key mismatch", errHistoryV2MalformedSource)
		}
		if err := tx.Commit(); err != nil {
			return historyV2Item{}, false, err
		}
		return item, true, nil
	case !errors.Is(scanErr, sql.ErrNoRows):
		return historyV2Item{}, false, scanErr
	}
	if err := tx.Commit(); err != nil {
		return historyV2Item{}, false, err
	}
	return historyV2Item{}, false, nil
}

// historyV2SnapshotStats is test-only visibility kept as a method rather than
// exported metrics so the dark endpoint adds no production metrics contract.
func (s *historyV2SnapshotStore) historyV2SnapshotStats() (tokens int, bytes int64) {
	s.mu.Lock()
	defer s.mu.Unlock()
	return len(s.snapshots), s.aggregateBytes
}
