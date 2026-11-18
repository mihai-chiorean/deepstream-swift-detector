// historybackend.go — the durable event-history backend seam.
//
// EVENTS_HISTORY_BACKEND selects "jsonl" (default, history.go) or "sqlite"
// (historydb.go). Every consumer uses the historyStore interface.
package main

import (
	"context"
	"log/slog"
	"net/http"
	"time"

	"github.com/mihai-chiorean/dwellfsm"
	"github.com/mihai-chiorean/deepstream-swift-detector/notifier/eventfeed"
	"github.com/mihai-chiorean/deepstream-swift-detector/notifier/protocol"
)

// History backend selector values (EVENTS_HISTORY_BACKEND).
const (
	historyBackendJSONL  = "jsonl"
	historyBackendSQLite = "sqlite"
)

// resolveHistoryBackend normalizes the EVENTS_HISTORY_BACKEND env value.
// Unknown values normalize to "jsonl" — the proven default — so a typo can
// never silently switch the durable history engine (mirrors
// resolveDetectionsTransport).
func resolveHistoryBackend(v string) string {
	if v == historyBackendSQLite {
		return historyBackendSQLite
	}
	return historyBackendJSONL
}

// historyStore is the durable event-history surface:
//
//   - *eventStore (history.go): JSONL log with a query-time fold. Default.
//   - *sqliteEventStore (historydb.go): SQLite WAL with a materialized fold.
//
// Contract: Append is O(1) and never blocks the ingest path;
// appendJSONDurable reports the actual commit outcome within ctx; Stop() closes
// admission and then drains synchronously (call it after every appending
// worker has stopped).
type historyStore interface {
	// Append queues an event for durable persistence. Non-blocking, best-effort.
	Append(e dwellfsm.Event)
	// appendJSONDurable admits a wire-shaped record and waits (bounded by ctx)
	// for the writer's real disk outcome. Retries are safe under a stable
	// event_id.
	appendJSONDurable(ctx context.Context, ev protocol.EventJSON) error
	// newestRecord returns the folded (all-corrections-merged) record for
	// eventID, or false if none exists.
	newestRecord(eventID string) (protocol.EventJSON, bool)
	// pendingDescriptionStates returns undescribed alert-class work with its
	// enqueue timestamp, newest-first. pendingDescriptions is the public
	// projection of the same query.
	pendingDescriptionStates(minAt time.Time) ([]pendingDescription, error)
	pendingDescriptions(minAt time.Time) ([]protocol.EventJSON, error)
	// HTTP surface mounted by runEventServer. Response shapes are part of the
	// dashboard/sidecar contract and MUST be identical across implementations.
	serveHistory(w http.ResponseWriter, r *http.Request)
	servePatchDescription(hub *eventfeed.Hub) http.HandlerFunc
	servePendingDescription(w http.ResponseWriter, r *http.Request)
	// run drains the append queue until Stop; started on its own goroutine.
	run()
	// Stop atomically rejects new admissions, performs the final synchronous
	// drain, and blocks until it completes. Idempotent.
	Stop()
	// setMetrics wires the shared atomic counters (optional; nil-safe).
	setMetrics(m *notifierMetrics)
	storeMetrics() *notifierMetrics
	storeLog() *slog.Logger
	// queueMetrics reports writer-queue depth/capacity and shed records for the
	// /metrics exposition.
	queueMetrics() (depth, capacity, dropped uint64)
}

// --- *eventStore (JSONL) adapters ---
//
// These live here rather than in history.go so the JSONL store's own machinery
// stays untouched during the migration; they only expose existing state.

func (s *eventStore) setMetrics(m *notifierMetrics) {
	if s != nil {
		s.metrics = m
	}
}

func (s *eventStore) storeMetrics() *notifierMetrics {
	if s == nil {
		return nil
	}
	return s.metrics
}

func (s *eventStore) storeLog() *slog.Logger {
	if s == nil {
		return nil
	}
	return s.log
}

func (s *eventStore) queueMetrics() (depth, capacity, dropped uint64) {
	if s == nil {
		return 0, 0, 0
	}
	return uint64(len(s.ch)), uint64(cap(s.ch)), s.dropped.Load()
}
