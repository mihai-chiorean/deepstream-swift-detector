package main

import (
	"bytes"
	"context"
	"database/sql"
	"encoding/base64"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net/http"
	"net/url"
	"strconv"
	"strings"
	"time"

	"github.com/mihai-chiorean/deepstream-swift-detector/notifier/presence"
)

const (
	mobileHistoryPageSchema   = "swift-edge-vision.mobile-event-source-page/v1"
	mobileHistoryDetailSchema = "swift-edge-vision.mobile-event-source-detail/v1"
	mobileHistoryMaxLimit     = 100
	mobileHistoryContextMax   = 2 * time.Minute
	mobileHistoryContextRows  = 200
)

type mobileHistoryPage struct {
	Schema              string          `json:"schema"`
	RetentionGeneration int64           `json:"retention_generation"`
	NextCursor          *string         `json:"next_cursor"`
	Items               []historyV2Item `json:"items"`
}

type mobileHistoryDetail struct {
	Schema      string            `json:"schema"`
	Event       historyV2Item     `json:"event"`
	Context     []historyV2Item   `json:"context"`
	FSMEvidence mobileFSMEvidence `json:"fsm_evidence"`
}

type mobileFSMEvidence struct {
	Quality              string                        `json:"quality"`
	CapturedAt           *string                       `json:"captured_at"`
	ReconstructionWindow mobileFSMReconstructionWindow `json:"reconstruction_window"`
	Reason               string                        `json:"reason"`
	Bike                 *mobileMachineSnapshot        `json:"bike"`
	Person               *mobileMachineSnapshot        `json:"person"`
	Shadow               any                           `json:"shadow"`
	ZoneSpecSHA256       *string                       `json:"zone_spec_sha256"`
}

type mobileFSMReconstructionWindow struct {
	From string `json:"from"`
	To   string `json:"to"`
}

type mobileMachineSnapshot struct {
	State    string            `json:"state"`
	EMA      float64           `json:"ema"`
	Raw      float64           `json:"raw"`
	Sequence uint64            `json:"sequence"`
	Smoother mobileFSMSmoother `json:"smoother"`
}

type mobileFSMSmoother struct {
	Kind       string  `json:"kind"`
	Alpha      float64 `json:"alpha"`
	TauSeconds float64 `json:"tau_seconds"`
}

type mobileHistoryCursor struct {
	Version             int    `json:"v"`
	RetentionGeneration int64  `json:"g"`
	OccurredAt          string `json:"at"`
	EventKey            string `json:"key"`
	AlertOnly           bool   `json:"alert_only"`
}

const mobileHistoryPageQuery = `
SELECT event_id, at, updated_at, source_revision, kind, stream, occurrence_exact, ema, raw, sequence, config_rev, metadata
FROM events
WHERE event_key IS NOT NULL AND event_id NOT GLOB 'noid:*'
  AND (? = 0 OR is_alert = 1)
  AND (? = '' OR at < ? OR (at = ? AND event_key > ?))
ORDER BY at DESC, event_key ASC
LIMIT ?`

type mobileHistoryQuery struct {
	limit     int
	alertOnly bool
	cursor    *mobileHistoryCursor
}

func registerMobileHistoryRoutes(mux *http.ServeMux, api *historyV2API, authToken string) {
	mux.HandleFunc("GET /api/events/mobile-source/v1", authorizeHistoryV2(authToken, api.serveMobileHistoryPage))
	mux.HandleFunc("GET /api/events/mobile-source/v1/{event_key}", authorizeHistoryV2(authToken, api.serveMobileHistoryDetail))
}

func (a *historyV2API) serveMobileHistoryPage(w http.ResponseWriter, r *http.Request) {
	if a.store == nil {
		writeHistoryV2Error(w, http.StatusServiceUnavailable, "mobile_history_unavailable", "mobile history requires the SQLite history backend", true)
		return
	}
	r, finish, admitted := a.beginResponse(w, r)
	if !admitted {
		return
	}
	defer finish()
	query, err := parseMobileHistoryQuery(r.URL.Query())
	if err != nil {
		writeHistoryV2Error(w, http.StatusBadRequest, "invalid_mobile_history_query", err.Error(), false)
		return
	}
	page, err := queryMobileHistoryPage(r.Context(), a.store.db, query)
	if errors.Is(err, errHistoryV2CursorExpired) {
		writeHistoryV2Error(w, http.StatusGone, "cursor_expired", "mobile history cursor expired after retention", false)
		return
	}
	if err != nil {
		writeHistoryV2Error(w, http.StatusServiceUnavailable, "mobile_history_unavailable", "mobile history could not be read", true)
		return
	}
	writeHistoryV2JSON(w, http.StatusOK, page)
}

func (a *historyV2API) serveMobileHistoryDetail(w http.ResponseWriter, r *http.Request) {
	if a.store == nil {
		writeHistoryV2Error(w, http.StatusServiceUnavailable, "mobile_history_unavailable", "mobile history requires the SQLite history backend", true)
		return
	}
	r, finish, admitted := a.beginResponse(w, r)
	if !admitted {
		return
	}
	defer finish()
	eventKey := r.PathValue("event_key")
	if !validHistoryV2EventKey(eventKey) {
		writeHistoryV2Error(w, http.StatusBadRequest, "invalid_event_key", "event_key is malformed", false)
		return
	}
	before, after, err := parseMobileHistoryContext(r.URL.Query())
	if err != nil {
		writeHistoryV2Error(w, http.StatusBadRequest, "invalid_mobile_history_query", err.Error(), false)
		return
	}
	detail, found, err := queryMobileHistoryDetail(r.Context(), a.store.db, eventKey, before, after)
	if err != nil {
		writeHistoryV2Error(w, http.StatusServiceUnavailable, "mobile_history_unavailable", "mobile history detail could not be read", true)
		return
	}
	if !found {
		writeHistoryV2Error(w, http.StatusNotFound, "event_not_found", "event is not retained", false)
		return
	}
	writeHistoryV2JSON(w, http.StatusOK, detail)
}

func parseMobileHistoryQuery(values url.Values) (mobileHistoryQuery, error) {
	q := mobileHistoryQuery{limit: 50}
	for key := range values {
		if key != "limit" && key != "cursor" && key != "alert_only" {
			return q, fmt.Errorf("unsupported query parameter %q", key)
		}
	}
	if raw := values.Get("limit"); raw != "" {
		limit, err := strconv.Atoi(raw)
		if err != nil || limit < 1 || limit > mobileHistoryMaxLimit {
			return q, fmt.Errorf("limit must be between 1 and %d", mobileHistoryMaxLimit)
		}
		q.limit = limit
	}
	rawAlertOnly := values.Get("alert_only")
	if rawAlertOnly != "" {
		value, err := strconv.ParseBool(rawAlertOnly)
		if err != nil {
			return q, fmt.Errorf("alert_only must be true or false")
		}
		q.alertOnly = value
	}
	if raw := values.Get("cursor"); raw != "" {
		cursor, err := decodeMobileHistoryCursor(raw)
		if err != nil || (rawAlertOnly != "" && cursor.AlertOnly != q.alertOnly) {
			return q, fmt.Errorf("cursor is malformed or belongs to a different query")
		}
		q.alertOnly = cursor.AlertOnly
		q.cursor = &cursor
	}
	return q, nil
}

func parseMobileHistoryContext(values url.Values) (time.Duration, time.Duration, error) {
	for key := range values {
		if key != "context_before_s" && key != "context_after_s" {
			return 0, 0, fmt.Errorf("unsupported query parameter %q", key)
		}
	}
	parse := func(name string) (time.Duration, error) {
		raw := values.Get(name)
		if raw == "" {
			return mobileHistoryContextMax, nil
		}
		seconds, err := strconv.Atoi(raw)
		if err != nil || seconds < 0 || seconds > int(mobileHistoryContextMax/time.Second) {
			return 0, fmt.Errorf("%s must be between 0 and %d", name, int(mobileHistoryContextMax/time.Second))
		}
		return time.Duration(seconds) * time.Second, nil
	}
	before, err := parse("context_before_s")
	if err != nil {
		return 0, 0, err
	}
	after, err := parse("context_after_s")
	return before, after, err
}

func encodeMobileHistoryCursor(cursor mobileHistoryCursor) (string, error) {
	body, err := json.Marshal(cursor)
	if err != nil {
		return "", err
	}
	return base64.RawURLEncoding.EncodeToString(body), nil
}

func decodeMobileHistoryCursor(raw string) (mobileHistoryCursor, error) {
	var cursor mobileHistoryCursor
	if len(raw) > 2048 {
		return cursor, fmt.Errorf("cursor is too long")
	}
	body, err := base64.RawURLEncoding.Strict().DecodeString(raw)
	if err != nil {
		return cursor, err
	}
	decoder := json.NewDecoder(bytes.NewReader(body))
	decoder.DisallowUnknownFields()
	if err := decoder.Decode(&cursor); err != nil {
		return cursor, err
	}
	if err := ensureHistoryJSONEOF(decoder); err != nil {
		return cursor, err
	}
	if cursor.Version != 1 || cursor.RetentionGeneration < 1 || cursor.OccurredAt == "" || !validHistoryV2EventKey(cursor.EventKey) {
		return cursor, fmt.Errorf("invalid cursor fields")
	}
	if _, err := time.Parse(time.RFC3339Nano, cursor.OccurredAt); err != nil {
		return cursor, fmt.Errorf("invalid cursor time")
	}
	return cursor, nil
}

func ensureHistoryJSONEOF(decoder *json.Decoder) error {
	var extra any
	err := decoder.Decode(&extra)
	if errors.Is(err, io.EOF) {
		return nil
	}
	if err == nil {
		return fmt.Errorf("extra JSON value")
	}
	return err
}

func queryMobileHistoryPage(ctx context.Context, db *sql.DB, query mobileHistoryQuery) (mobileHistoryPage, error) {
	tx, err := db.BeginTx(ctx, &sql.TxOptions{ReadOnly: true})
	if err != nil {
		return mobileHistoryPage{}, err
	}
	defer func() { _ = tx.Rollback() }()
	watermark, err := readHistoryV2Watermark(tx)
	if err != nil {
		return mobileHistoryPage{}, err
	}
	if query.cursor != nil && query.cursor.RetentionGeneration != watermark.retentionGeneration {
		return mobileHistoryPage{}, errHistoryV2CursorExpired
	}
	var cursorAt, cursorKey string
	if query.cursor != nil {
		cursorAt, cursorKey = normalizeHistoryAt(query.cursor.OccurredAt), query.cursor.EventKey
	}
	rows, err := tx.QueryContext(ctx, mobileHistoryPageQuery,
		boolToInt(query.alertOnly), cursorAt, cursorAt, cursorAt, cursorKey, query.limit+1)
	if err != nil {
		return mobileHistoryPage{}, err
	}
	defer rows.Close()
	items := make([]historyV2Item, 0, query.limit+1)
	for rows.Next() {
		item, err := scanHistoryV2Item(rows.Scan)
		if err != nil {
			return mobileHistoryPage{}, err
		}
		items = append(items, item)
	}
	if err := rows.Err(); err != nil {
		return mobileHistoryPage{}, err
	}
	var next *string
	if len(items) > query.limit {
		last := items[query.limit-1]
		cursor, err := encodeMobileHistoryCursor(mobileHistoryCursor{
			Version: 1, RetentionGeneration: watermark.retentionGeneration,
			OccurredAt: last.OccurredAt, EventKey: last.EventKey, AlertOnly: query.alertOnly,
		})
		if err != nil {
			return mobileHistoryPage{}, err
		}
		next = &cursor
		items = items[:query.limit]
	}
	if err := tx.Commit(); err != nil {
		return mobileHistoryPage{}, err
	}
	return mobileHistoryPage{Schema: mobileHistoryPageSchema, RetentionGeneration: watermark.retentionGeneration, NextCursor: next, Items: items}, nil
}

func queryMobileHistoryDetail(ctx context.Context, db *sql.DB, eventKey string, before, after time.Duration) (mobileHistoryDetail, bool, error) {
	decodedEventID, err := base64.RawURLEncoding.Strict().DecodeString(eventKey)
	if err != nil {
		return mobileHistoryDetail{}, false, err
	}
	tx, err := db.BeginTx(ctx, &sql.TxOptions{ReadOnly: true})
	if err != nil {
		return mobileHistoryDetail{}, false, err
	}
	defer func() { _ = tx.Rollback() }()
	event, err := scanHistoryV2Item(tx.QueryRowContext(ctx, `
SELECT event_id, at, updated_at, source_revision, kind, stream, occurrence_exact, ema, raw, sequence, config_rev, metadata
FROM events WHERE event_id = ? AND event_key = ? AND event_id NOT GLOB 'noid:*'`, string(decodedEventID), eventKey).Scan)
	if errors.Is(err, sql.ErrNoRows) {
		return mobileHistoryDetail{}, false, nil
	}
	if err != nil {
		return mobileHistoryDetail{}, false, err
	}
	anchor, err := time.Parse(time.RFC3339Nano, event.OccurredAt)
	if err != nil {
		return mobileHistoryDetail{}, false, err
	}
	rows, err := tx.QueryContext(ctx, `
SELECT event_id, at, updated_at, source_revision, kind, stream, occurrence_exact, ema, raw, sequence, config_rev, metadata
FROM events
WHERE event_key IS NOT NULL AND event_key != ? AND event_id NOT GLOB 'noid:*'
  AND at >= ? AND at <= ?
ORDER BY at ASC, event_key ASC
LIMIT ?`, eventKey, normalizeHistoryTime(anchor.Add(-before)), normalizeHistoryTime(anchor.Add(after)), mobileHistoryContextRows)
	if err != nil {
		return mobileHistoryDetail{}, false, err
	}
	defer rows.Close()
	contextItems := make([]historyV2Item, 0, 16)
	for rows.Next() {
		item, err := scanHistoryV2Item(rows.Scan)
		if err != nil {
			return mobileHistoryDetail{}, false, err
		}
		contextItems = append(contextItems, item)
	}
	if err := rows.Err(); err != nil {
		return mobileHistoryDetail{}, false, err
	}
	if err := tx.Commit(); err != nil {
		return mobileHistoryDetail{}, false, err
	}
	return mobileHistoryDetail{
		Schema: mobileHistoryDetailSchema, Event: event, Context: contextItems,
		FSMEvidence: reconstructMobileFSMEvidence(event, contextItems, anchor, before, after),
	}, true, nil
}

func reconstructMobileFSMEvidence(selected historyV2Item, contextItems []historyV2Item, anchor time.Time, before, after time.Duration) mobileFSMEvidence {
	evidence := mobileFSMEvidence{
		Quality: "reconstructed",
		ReconstructionWindow: mobileFSMReconstructionWindow{
			From: anchor.Add(-before).UTC().Format(time.RFC3339Nano),
			To:   anchor.Add(after).UTC().Format(time.RFC3339Nano),
		},
		Reason: "Reconstructed from durable state transitions; in-flight dwell clocks and shadow state were not captured.",
	}
	items := append(append(make([]historyV2Item, 0, len(contextItems)+1), contextItems...), selected)
	for _, item := range items {
		at, err := time.Parse(time.RFC3339Nano, item.OccurredAt)
		if err != nil || at.After(anchor) {
			continue
		}
		state := "unknown"
		switch item.Event.Kind {
		case "present":
			state = "present"
		case "absent", "gone":
			state = "absent"
		}
		snapshot := &mobileMachineSnapshot{
			State: state, EMA: item.Event.EMA, Raw: item.Event.Raw, Sequence: item.Event.Sequence,
		}
		switch item.Event.StreamID {
		case presence.BikeStreamID.String():
			snapshot.Smoother = mobileFSMSmoother{Kind: "time_aware_ema", Alpha: presence.EMAAlpha, TauSeconds: presence.BikeEMATimeConstant.Seconds()}
			evidence.Bike = snapshot
		case presence.PersonStreamID.String():
			snapshot.Smoother = mobileFSMSmoother{Kind: "time_aware_ema", Alpha: presence.EMAAlpha, TauSeconds: presence.PersonEMATimeConstant.Seconds()}
			evidence.Person = snapshot
		}
	}
	if len(selected.Event.ConfigRev) == 64 && strings.IndexFunc(selected.Event.ConfigRev, func(r rune) bool {
		return !((r >= '0' && r <= '9') || (r >= 'a' && r <= 'f'))
	}) == -1 {
		evidence.ZoneSpecSHA256 = &selected.Event.ConfigRev
	}
	return evidence
}
