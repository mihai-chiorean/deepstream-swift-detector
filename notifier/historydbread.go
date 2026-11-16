// historydbread.go — indexed read paths for the SQLite history store.
// Every reader that used to pay the whole-file parse + fold now
// runs an indexed query against the materialized events table:
//
//   - GET /api/events/history      → range scan on events_at, newest-first.
//   - GET /api/events/pending-description and the 30 s metrics ticker → the
//     events_pending partial index (is_alert=1 AND described=0), with the
//     clip-retention filter applied in Go so the served queue is byte-identical
//     to the JSONL backend's (clip.t1 can both expire a recent GONE and keep an
//     out-of-window original actionable — see pendingDescriptionStates).
//   - PATCH's event lookup         → primary-key select + the pending map for
//     the enqueue→commit read-your-writes window.
//
// The amendments journal is deliberately absent from every query here.
package main

import (
	"database/sql"
	"encoding/json"
	"errors"
	"net/http"
	"strconv"
	"strings"
	"time"

	"github.com/mihai-chiorean/edgelink/protocol"
)

// historyEventColumns is the served projection of an events row.
const historyEventColumns = `event_id, at, kind, stream, ema, raw, sequence, config_rev, metadata`

// pendingHistoryQuery is the describe-sidecar's queue query. The `at >= ?`
// bound (callers pass "" for "all") keeps the exact shape whose plan was
// verified at design time: SEARCH events USING INDEX events_pending (at>?).
const pendingHistoryQuery = `SELECT ` + historyEventColumns +
	` FROM events WHERE is_alert = 1 AND described = 0 AND at >= ? ORDER BY at DESC, rowid ASC`

// scanHistoryEventRow maps one events row back to the wire shape. The
// synthetic noid:<seq> key serves as the empty event_id it stands for, and the
// stored lexical timestamp serves as RFC3339Nano.
func scanHistoryEventRow(scan func(dest ...any) error) (protocol.EventJSON, error) {
	var (
		eventID, at, kind, stream, configRev, metadata string
		ema, raw                                       float64
		sequence                                       int64
	)
	if err := scan(&eventID, &at, &kind, &stream, &ema, &raw, &sequence, &configRev, &metadata); err != nil {
		return protocol.EventJSON{}, err
	}
	if strings.HasPrefix(eventID, noIDKeyPrefix) {
		eventID = ""
	}
	return protocol.EventJSON{
		EventID:   eventID,
		Kind:      kind,
		StreamID:  stream,
		Metadata:  unmarshalHistoryMetadata(metadata),
		At:        servedHistoryAt(at),
		EMA:       ema,
		Raw:       raw,
		Sequence:  uint64(sequence),
		ConfigRev: configRev,
	}, nil
}

// serveHistory handles GET /api/events/history?since=<RFC3339>&limit=<n> for
// the SQLite backend. Parameter validation, defaults, and the response shape
// mirror (*eventStore).serveHistory exactly (the cross-backend equivalence
// test compares served bytes); only the data path differs — an indexed range
// scan instead of a full-file fold. Rows come back newest-first with the
// insertion rowid as the tie-break, matching the JSONL fold's stable
// first-seen ordering for equal timestamps.
func (s *sqliteEventStore) serveHistory(w http.ResponseWriter, r *http.Request) {
	q := r.URL.Query()

	since := time.Now().Add(-24 * time.Hour)
	if v := q.Get("since"); v != "" {
		t, err := parseHistoryTime(v)
		if err != nil {
			http.Error(w, "invalid since (want RFC3339)", http.StatusBadRequest)
			return
		}
		since = t
	}

	limit := historyDefaultLimit
	if v := q.Get("limit"); v != "" {
		n, err := strconv.Atoi(v)
		if err != nil || n < 1 {
			http.Error(w, "invalid limit", http.StatusBadRequest)
			return
		}
		if n > historyMaxLimit {
			n = historyMaxLimit
		}
		limit = n
	}

	rows, err := s.db.Query(
		`SELECT `+historyEventColumns+` FROM events WHERE at >= ? ORDER BY at DESC, rowid ASC LIMIT ?`,
		normalizeHistoryTime(since), limit,
	)
	if err != nil {
		s.countReadError()
		s.log.Warn("event history read failed", "err", err.Error())
		http.Error(w, "history read error", http.StatusInternalServerError)
		return
	}
	defer rows.Close()
	events := []protocol.EventJSON{}
	for rows.Next() {
		ev, scanErr := scanHistoryEventRow(rows.Scan)
		if scanErr != nil {
			s.countReadError()
			s.log.Warn("event history read failed", "err", scanErr.Error())
			http.Error(w, "history read error", http.StatusInternalServerError)
			return
		}
		events = append(events, ev)
	}
	if err := rows.Err(); err != nil {
		s.countReadError()
		s.log.Warn("event history read failed", "err", err.Error())
		http.Error(w, "history read error", http.StatusInternalServerError)
		return
	}

	body, err := json.Marshal(events)
	if err != nil {
		body = []byte("[]")
	}
	h := w.Header()
	h.Set("Content-Type", "application/json")
	h.Set("Cache-Control", "no-cache")
	w.WriteHeader(http.StatusOK)
	_, _ = w.Write(body)
}

// newestRecord returns the folded record for eventID: the materialized events
// row overlaid with any records still in the enqueue→commit window (the
// pending map), applying the same non-empty-keys-win rule the write-time fold
// uses. `at` stays the original event time throughout — a pending amendment
// never advances it. The synthetic noid keyspace is refused so an
// uncorrelatable legacy record can never be addressed (the JSONL fold's NUL-
// byte keys were equally unreachable).
func (s *sqliteEventStore) newestRecord(eventID string) (protocol.EventJSON, bool) {
	if eventID == "" || strings.HasPrefix(eventID, noIDKeyPrefix) {
		return protocol.EventJSON{}, false
	}
	// Snapshot the pending map BEFORE the database query. A record leaves the
	// map only after its commit attempt, so with this ordering a record that
	// was admitted before this call is guaranteed visible in at least one of
	// the two sources — pending-then-DB closes the commit-boundary window where
	// DB-then-pending could 404 a record that committed (and left the map)
	// between the two reads. A record seen in BOTH (committed after the
	// snapshot) is harmlessly overlaid twice: the fold is idempotent.
	s.mu.Lock()
	entries := make([]sqliteAppend, len(s.pending[eventID]))
	copy(entries, s.pending[eventID])
	s.mu.Unlock()

	row := s.db.QueryRow(`SELECT `+historyEventColumns+` FROM events WHERE event_id = ?`, eventID)
	acc, err := scanHistoryEventRow(row.Scan)
	found := err == nil
	if err != nil && !errors.Is(err, sql.ErrNoRows) {
		// A real read failure must not serve a partial pending-only fold; fail
		// the lookup exactly as the JSONL path fails a scan (the caller 404s
		// and the sidecar retries the same event_id later).
		s.countReadError()
		s.log.Warn("description newest read failed", "err", err.Error())
		return protocol.EventJSON{}, false
	}

	if !found {
		if len(entries) == 0 {
			return protocol.EventJSON{}, false
		}
		// Seed identity from the first queued record, exactly as foldByID seeds
		// from the first appended record.
		seed := entries[0].event
		acc = seed
		md := make(map[string]string, len(seed.Metadata))
		for k, v := range seed.Metadata {
			md[k] = v
		}
		acc.Metadata = md
		entries = entries[1:]
	}
	for _, entry := range entries {
		for k, v := range entry.event.Metadata {
			if v != "" {
				acc.Metadata[k] = v
			}
		}
	}
	return acc, true
}

// pendingDescriptionStates returns unresolved alert-class work, newest-first,
// via the events_pending partial index. EnqueuedAt is simply the original
// event time (`at` never advances), which is the exact semantics the JSONL
// path hand-restored with its second full-log pass. The retention filter is
// the JSONL implementation verbatim: footage availability follows clip.t1 when
// parseable, else the original alert time.
func (s *sqliteEventStore) pendingDescriptionStates(minAt time.Time) ([]pendingDescription, error) {
	rows, err := s.db.Query(pendingHistoryQuery, "")
	if err != nil {
		s.countReadError()
		return nil, err
	}
	defer rows.Close()

	out := make([]pendingDescription, 0, 8)
	for rows.Next() {
		ev, scanErr := scanHistoryEventRow(rows.Scan)
		if scanErr != nil {
			s.countReadError()
			return nil, scanErr
		}
		enqueuedAt, parseErr := time.Parse(time.RFC3339Nano, ev.At)
		if parseErr != nil {
			enqueuedAt = time.Time{}
		}
		// Retention follows the requested footage, not the timestamp of the
		// newest folded correction. clip.t1 may precede a GONE alert by hours;
		// without it, the original alert time is the best available bound.
		retentionAt := enqueuedAt
		if clipAt, clipErr := time.Parse(time.RFC3339Nano, ev.Metadata[clipMetaT1]); clipErr == nil {
			retentionAt = clipAt
		}
		if !minAt.IsZero() && !retentionAt.IsZero() && retentionAt.Before(minAt) {
			continue
		}
		out = append(out, pendingDescription{Event: ev, EnqueuedAt: enqueuedAt, Status: descriptionStatus(ev)})
	}
	if err := rows.Err(); err != nil {
		s.countReadError()
		return nil, err
	}
	return out, nil
}

// pendingDescriptions is the VLM sidecar's public work queue (the same
// projection the JSONL backend serves).
func (s *sqliteEventStore) pendingDescriptions(minAt time.Time) ([]protocol.EventJSON, error) {
	states, err := s.pendingDescriptionStates(minAt)
	if err != nil {
		return nil, err
	}
	out := make([]protocol.EventJSON, 0, len(states))
	for _, state := range states {
		out = append(out, state.Event)
	}
	return out, nil
}
