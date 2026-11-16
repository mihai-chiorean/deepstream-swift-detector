// historybackend.go — the durable event-history backend seam.
//
// EVENTS_HISTORY_BACKEND selects the storage engine behind the notifier's
// durable event history: "jsonl" (the default — the existing append-only JSONL
// store in history.go, byte-for-byte unchanged) or "sqlite" (the WAL-mode
// SQLite store in historydb.go). Every consumer — the machine sinks, the clip
// pinner, the feed/scene gates, the HTTP routes, and the metrics refresher —
// speaks the historyStore interface, so the engines swap without touching the
// alert path.
package main

import (
	"context"
	"log/slog"
	"net/http"
	"time"

	"github.com/mihai-chiorean/dwellfsm"
	"github.com/mihai-chiorean/edgelink/eventfeed"
	"github.com/mihai-chiorean/edgelink/protocol"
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

// historyStore is the durable event-history surface the rest of the notifier
// consumes. Two implementations exist during the JSONL → SQLite migration:
//
//   - *eventStore (history.go): the JSONL log + query-time fold. Default.
//   - *sqliteEventStore (historydb.go): SQLite WAL, materialized fold,
//     alert-class no-shed admission.
//
// The contract every implementation must keep: Append is O(1) and never blocks
// the caller (the FSM/SSE hot path); appendJSONDurable reports the actual disk
// outcome within the caller's context so the description PATCH ack stays
// durable-or-retryable; Stop() is an admission barrier followed by a final
// synchronous drain (callers order it AFTER every Append-ing worker quiesces).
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
