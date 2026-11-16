// history.go — durable dwell-event history: JSONL persistence + a REST endpoint.
//
// The live SSE feed (GET /api/events/stream, served by the vendored eventfeed
// package) is ephemeral: a dashboard that connects sees only events emitted
// while it is connected. This file adds durability so the dashboard's History
// tab has something to show after a reconnect or a notifier restart.
//
//   - eventStore appends every emitted dwellfsm event — the SAME JSON shape the
//     SSE hub broadcasts (protocol.EventJSON) — to a JSONL file on the
//     persistent /data volume, one event per line.
//   - historySink is the dwellfsm.MachineSink that tees events into the store; it
//     is composed alongside the ntfy + hub sinks in buildMachines.
//   - GET /api/events/history?since=<RFC3339>&limit=<n> reads the JSONL tail,
//     filters by time, and returns a newest-first JSON array.
//   - On startup the store rotates the file: events older than historyMaxAge or
//     beyond historyMaxEvents (newest-kept) are dropped.
//
// The store writes on a dedicated goroutine fed by a bounded channel, so the
// per-event Append call never blocks the single-goroutine SSE→dwellfsm loop
// (drop-newest on a full buffer, mirroring the hub's own backpressure policy).
package main

import (
	"bufio"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"log/slog"
	"net/http"
	"os"
	"path/filepath"
	"strconv"
	"sync"
	"sync/atomic"
	"time"

	"github.com/mihai-chiorean/dwellfsm"
	"github.com/mihai-chiorean/edgelink/eventfeed"
	"github.com/mihai-chiorean/edgelink/protocol"
)

const (
	// historyMaxEvents caps the retained event count (newest kept) at rotation.
	historyMaxEvents = 10_000
	// historyMaxAge caps retained event age at rotation.
	historyMaxAge = 30 * 24 * time.Hour
	// historyWriteBuffer bounds the append channel. A full buffer means the
	// writer goroutine has fallen behind (unexpected for local disk at dwell-
	// event rates); the newest event is dropped rather than stalling the FSM.
	historyWriteBuffer = 256
	// historyDefaultLimit / historyMaxLimit bound the ?limit= query param.
	historyDefaultLimit = 200
	historyMaxLimit     = 1000
)

// eventStore is an append-only JSONL event log with a background writer.
//
// Construct with newEventStore (which opens the file and rotates it). Feed it
// with Append (non-blocking). Close it via the context passed to run.
type eventStore struct {
	path string
	log  *slog.Logger

	ch chan historyAppend

	// metrics is optional so the store remains usable in focused tests and when
	// observability is disabled. All observations are atomic and never add I/O
	// or waiting to the event append hot path.
	metrics *notifierMetrics

	// writeRecord is a fault-injection seam for short-write tests. Production
	// leaves it nil and uses (*os.File).Write. writePoisoned fails future writes
	// closed if a partial append cannot be rolled back to a known-good boundary.
	writeRecord   func(*os.File, []byte) (int, error)
	writePoisoned atomic.Bool

	// stop is closed by Stop() to tell the run loop to drain and exit. It is
	// distinct from the process-wide shutdown context so the store can be drained
	// LATE — after the pin workers that append amendments have finished — rather
	// than on the same SIGINT edge that cancels those workers. done is closed by
	// run when it has fully drained, so Stop() can wait for the final drain.
	stop   chan struct{}
	done   chan struct{}
	stopMu sync.Once

	// mu guards file writes and the reader in serveHistory so a concurrent
	// rotate/append never interleaves with a read of the same file.
	mu sync.Mutex

	// recentMu guards recent. It is DELIBERATELY separate from mu: mu is held
	// during disk writes and full history scans, and Append must never block on
	// those (the drop-newest contract protects the FSM hot path). A dedicated,
	// only-ever-briefly-held mutex keeps appendJSON's buffer write O(1) and off
	// the disk-I/O critical section.
	recentMu  sync.Mutex
	accepting bool

	// recent is a bounded, in-order buffer of the most recently QUEUED records,
	// captured synchronously in appendJSON before the async writer flushes them.
	// Reads (fold/newestRecord) append it after the on-disk records so a PATCH
	// arriving between an alert's Append and the writer's flush still sees the
	// event instead of 404ing. Bounded by recentCap (drop-oldest).
	recent []protocol.EventJSON

	dropped atomic.Uint64
}

type historyAppend struct {
	event protocol.EventJSON
	// ack is non-nil only for callers whose success response promises that the
	// record reached the JSONL file. It is buffered so a timed-out HTTP caller
	// never strands the single writer while reporting the eventual outcome.
	ack chan error
}

var (
	errHistoryQueueFull = errors.New("event history queue full")
	errHistoryStopped   = errors.New("event history stopped")
)

// recentCap bounds the in-memory recently-queued buffer. Dwell events are rare;
// a few hundred covers any plausible Append→flush lag without unbounded growth.
const recentCap = 512

// newEventStore ensures the parent directory exists, rotates any existing log,
// and returns a store ready to accept Append calls. It does not start the
// writer goroutine — call run for that.
func newEventStore(path string, log *slog.Logger) (*eventStore, error) {
	if err := os.MkdirAll(filepath.Dir(path), 0o755); err != nil {
		return nil, fmt.Errorf("create history dir: %w", err)
	}
	s := &eventStore{
		path:      path,
		log:       log,
		ch:        make(chan historyAppend, historyWriteBuffer),
		stop:      make(chan struct{}),
		done:      make(chan struct{}),
		accepting: true,
	}
	if err := s.rotate(time.Now()); err != nil {
		// Rotation failure is non-fatal: log and continue with the existing
		// file. A corrupt/oversized log is better than no history at all, and
		// the next successful rotation will trim it.
		log.Warn("event history rotate failed", "err", err.Error(), "path", path)
	}
	return s, nil
}

// Append queues an event for durable persistence. Non-blocking: on a full
// buffer the event is dropped (and counted) rather than stalling the caller,
// which runs on the FSM hot path. Safe to call from the SSE loop goroutine.
func (s *eventStore) Append(e dwellfsm.Event) {
	_ = s.appendJSON(protocol.ToEventJSON(e))
}

// appendJSON queues an already-wire-shaped record for persistence, sharing the
// same bounded channel + drop-newest backpressure as Append. Used by the
// description-amendment path, which builds a protocol.EventJSON directly (it
// inherits the original record's stream/kind without reconstructing dwellfsm's
// StreamID struct). It reports whether the record was admitted so retrying
// callers never receive a false success after a drop. Non-blocking; safe for
// concurrent callers.
func (s *eventStore) appendJSON(ev protocol.EventJSON) bool {
	return s.enqueue(historyAppend{event: ev}) == nil
}

// appendJSONDurable admits a record without waiting for queue capacity, then
// waits (bounded by ctx) for the history writer's actual disk outcome. A retry
// after timeout is safe because corrections retain the same event_id and fold.
func (s *eventStore) appendJSONDurable(ctx context.Context, ev protocol.EventJSON) error {
	item := historyAppend{event: ev, ack: make(chan error, 1)}
	if err := s.enqueue(item); err != nil {
		return err
	}
	select {
	case err := <-item.ack:
		return err
	case <-ctx.Done():
		return ctx.Err()
	}
}

func (s *eventStore) enqueue(item historyAppend) error {
	// Hold recentMu across BOTH the channel send and the buffer append so the two
	// orderings agree: without this, two concurrent appends could persist to disk
	// as [A,B] (channel/writer order) yet enter recent as [B,A], and the fold would
	// then pick the wrong record as newest. recentMu is not held during any disk
	// I/O, so this does not reintroduce hot-path blocking. The send stays
	// non-blocking (drop-newest) — a record not admitted is never mirrored.
	s.recentMu.Lock()
	defer s.recentMu.Unlock()
	if !s.accepting {
		return errHistoryStopped
	}
	select {
	case s.ch <- item:
		// Ordinary hot-path records are visible to readers before async flush,
		// closing the alert→PATCH 404 window. Acknowledged records deliberately
		// are not mirrored: their caller waits for disk, and exposing one before
		// a failed write would make a 503 correction look successfully applied.
		if item.ack == nil {
			s.recent = append(s.recent, item.event)
			if len(s.recent) > recentCap {
				s.recent = s.recent[len(s.recent)-recentCap:]
			}
		}
		return nil
	default:
		s.dropped.Add(1)
		return errHistoryQueueFull
	}
}

// recentSnapshot returns a copy of the in-memory recently-queued records, in
// order. Callers append it after the on-disk records before folding, so records
// still in flight to the writer are visible; foldByID merges any that already
// reached disk by their event_id.
func (s *eventStore) recentSnapshot() []protocol.EventJSON {
	s.recentMu.Lock()
	defer s.recentMu.Unlock()
	if len(s.recent) == 0 {
		return nil
	}
	out := make([]protocol.EventJSON, len(s.recent))
	copy(out, s.recent)
	return out
}

// run drains the append channel to disk until Stop() is called. One event per
// line, flushed per write (dwell events are rare; latency matters more than
// throughput). It intentionally runs off its OWN stop signal, not the process
// shutdown context, so the store keeps accepting amendments while the pin
// workers are still finishing; Stop() is called AFTER those workers drain (see
// main), guaranteeing the last worker's Append survives to disk. On stop it
// performs a final synchronous drain of the buffered channel, then closes
// s.done. Safe to call once; run is started on its own goroutine.
func (s *eventStore) run() {
	defer close(s.done)
	for {
		select {
		case <-s.stop:
			// Final synchronous drain of any buffered events before returning.
			// By the time Stop() closes s.stop, all pin workers have finished
			// appending (main orders pinner.Stop() before store.Stop()), so this
			// drain sees every amendment they queued.
			for {
				select {
				case item := <-s.ch:
					s.writeAndAck(item)
				default:
					if d := s.dropped.Load(); d > 0 {
						s.log.Warn("event history dropped events (writer backpressure)", "count", d)
					}
					return
				}
			}
		case item := <-s.ch:
			s.writeAndAck(item)
		}
	}
}

func (s *eventStore) writeAndAck(item historyAppend) {
	err := s.writeLine(item.event)
	if item.ack != nil {
		item.ack <- err
	}
}

// Stop signals the run loop to perform its final drain and blocks until that
// drain completes (s.done closed). Idempotent; safe on a nil store (no-op).
// Callers MUST invoke Stop only after every Append-ing worker (e.g. the clip
// pinner) has finished, so the final drain captures their last amendments.
func (s *eventStore) Stop() {
	if s == nil {
		return
	}
	s.stopMu.Do(func() {
		// Serialize with enqueue: after accepting flips false, no append can race
		// behind the final drain. Anything admitted before this barrier is already
		// in ch and will be written before run closes done.
		s.recentMu.Lock()
		s.accepting = false
		s.recentMu.Unlock()
		close(s.stop)
	})
	<-s.done
}

// writeLine appends and syncs one JSONL record. Errors are logged and returned
// to acknowledgement-bearing callers; ordinary FSM appends remain best effort
// and never take down the notifier.
func (s *eventStore) writeLine(ev protocol.EventJSON) error {
	if s.writePoisoned.Load() {
		return errors.New("event history write disabled after failed rollback")
	}
	line, err := json.Marshal(ev)
	if err != nil {
		s.log.Warn("event history marshal failed", "err", err.Error())
		return fmt.Errorf("marshal history: %w", err)
	}
	s.mu.Lock()
	defer s.mu.Unlock()
	f, err := os.OpenFile(s.path, os.O_APPEND|os.O_CREATE|os.O_WRONLY, 0o644)
	if err != nil {
		s.log.Warn("event history open failed", "err", err.Error(), "path", s.path)
		return fmt.Errorf("open history: %w", err)
	}
	info, err := f.Stat()
	if err != nil {
		_ = f.Close()
		s.log.Warn("event history stat failed", "err", err.Error())
		return fmt.Errorf("stat history: %w", err)
	}
	preAppendSize := info.Size()
	payload := append(line, '\n')
	writeRecord := s.writeRecord
	if writeRecord == nil {
		writeRecord = func(f *os.File, b []byte) (int, error) { return f.Write(b) }
	}
	n, writeErr := writeRecord(f, payload)
	if writeErr != nil || n != len(payload) {
		cause := writeErr
		if cause == nil {
			cause = io.ErrShortWrite
		}
		truncateErr := f.Truncate(preAppendSize)
		var rollbackSyncErr error
		if truncateErr == nil {
			rollbackSyncErr = f.Sync()
		}
		closeErr := f.Close()
		if truncateErr != nil || rollbackSyncErr != nil || closeErr != nil {
			s.writePoisoned.Store(true)
			rollbackErr := errors.Join(truncateErr, rollbackSyncErr, closeErr)
			s.log.Error(
				"event history partial-write rollback failed; writes disabled",
				"write_err", cause.Error(),
				"rollback_err", rollbackErr.Error(),
				"pre_append_size", preAppendSize,
				"written", n,
			)
			return fmt.Errorf("write history: %w; rollback failed: %v", cause, rollbackErr)
		}
		s.log.Warn(
			"event history partial write rolled back",
			"err", cause.Error(),
			"pre_append_size", preAppendSize,
			"written", n,
			"expected", len(payload),
		)
		return fmt.Errorf("write history: %w", cause)
	}
	if err := f.Sync(); err != nil {
		_ = f.Close()
		s.log.Warn("event history sync failed", "err", err.Error())
		return fmt.Errorf("sync history: %w", err)
	}
	if err := f.Close(); err != nil {
		s.log.Warn("event history close failed", "err", err.Error())
		return fmt.Errorf("close history: %w", err)
	}
	return nil
}

// rotate trims the log to at most historyMaxEvents (newest kept) and drops any
// event older than historyMaxAge. It rewrites the file atomically (temp file +
// rename). A missing file is a no-op. Malformed lines are dropped.
func (s *eventStore) rotate(now time.Time) error {
	s.mu.Lock()
	defer s.mu.Unlock()

	kept, err := s.readAllLocked(now.Add(-historyMaxAge))
	if err != nil {
		return err
	}
	if len(kept) > historyMaxEvents {
		kept = kept[len(kept)-historyMaxEvents:]
	}

	tmp := s.path + ".tmp"
	f, err := os.OpenFile(tmp, os.O_CREATE|os.O_TRUNC|os.O_WRONLY, 0o644)
	if err != nil {
		return fmt.Errorf("open temp: %w", err)
	}
	w := bufio.NewWriter(f)
	for _, ev := range kept {
		line, mErr := json.Marshal(ev)
		if mErr != nil {
			continue
		}
		if _, wErr := w.Write(append(line, '\n')); wErr != nil {
			f.Close()
			return fmt.Errorf("write temp: %w", wErr)
		}
	}
	if err := w.Flush(); err != nil {
		f.Close()
		return fmt.Errorf("flush temp: %w", err)
	}
	if err := f.Close(); err != nil {
		return fmt.Errorf("close temp: %w", err)
	}
	if err := os.Rename(tmp, s.path); err != nil {
		return fmt.Errorf("rename temp: %w", err)
	}
	s.log.Info("event history rotated", "kept", len(kept), "path", s.path)
	return nil
}

// readAllLocked reads every JSONL record from the log in file order (oldest
// first), skipping malformed lines and any record whose At timestamp is before
// minAt (zero minAt keeps everything). Caller must hold s.mu. A missing file
// returns (nil, nil).
func (s *eventStore) readAllLocked(minAt time.Time) ([]protocol.EventJSON, error) {
	f, err := os.Open(s.path)
	if err != nil {
		if errors.Is(err, os.ErrNotExist) {
			return nil, nil
		}
		return nil, fmt.Errorf("open history: %w", err)
	}
	defer f.Close()
	return scanHistory(f, minAt)
}

func scanHistory(r io.Reader, minAt time.Time) ([]protocol.EventJSON, error) {
	var out []protocol.EventJSON
	sc := bufio.NewScanner(r)
	// A single event line is tiny, but leave generous headroom.
	sc.Buffer(make([]byte, 0, 64*1024), 1<<20)
	for sc.Scan() {
		b := sc.Bytes()
		if len(b) == 0 {
			continue
		}
		var ev protocol.EventJSON
		if json.Unmarshal(b, &ev) != nil {
			continue // tolerate malformed lines
		}
		if !minAt.IsZero() {
			at, perr := time.Parse(time.RFC3339Nano, ev.At)
			if perr == nil && at.Before(minAt) {
				continue
			}
		}
		out = append(out, ev)
	}
	if err := sc.Err(); err != nil {
		return nil, fmt.Errorf("scan history: %w", err)
	}
	return out, nil
}

// readAllSnapshot captures a stable byte boundary while holding the writer
// mutex, then releases it before reading/parsing. Every writer uses one
// append+sync under the same mutex, so the captured size always ends on a
// complete record. Later appends are excluded by the SectionReader boundary and
// cannot be delayed by a slow full-history fold.
func (s *eventStore) readAllSnapshot(minAt time.Time) ([]protocol.EventJSON, error) {
	f, size, err := s.openHistorySnapshot()
	if err != nil || f == nil {
		return nil, err
	}
	defer f.Close()
	return scanHistory(io.NewSectionReader(f, 0, size), minAt)
}

func (s *eventStore) openHistorySnapshot() (*os.File, int64, error) {
	s.mu.Lock()
	defer s.mu.Unlock()
	f, err := os.Open(s.path)
	if err != nil {
		if errors.Is(err, os.ErrNotExist) {
			return nil, 0, nil
		}
		return nil, 0, fmt.Errorf("open history snapshot: %w", err)
	}
	info, err := f.Stat()
	if err != nil {
		_ = f.Close()
		return nil, 0, fmt.Errorf("stat history snapshot: %w", err)
	}
	return f, info.Size(), nil
}

// parseHistoryTime parses a since= query value, accepting RFC3339 and the
// nanosecond variant the store writes (records are stamped RFC3339Nano). Shared
// by the history and pending-description endpoints.
func parseHistoryTime(v string) (time.Time, error) {
	if t, err := time.Parse(time.RFC3339, v); err == nil {
		return t, nil
	}
	return time.Parse(time.RFC3339Nano, v)
}

// serveHistory handles GET /api/events/history?since=<RFC3339>&limit=<n>.
// It returns a newest-first JSON array of persisted events, filtered to those
// at or after `since` (default: last 24h) and capped at `limit`
// (default historyDefaultLimit, max historyMaxLimit).
func (s *eventStore) serveHistory(w http.ResponseWriter, r *http.Request) {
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

	// Fold the append-a-correction stream to one record per event_id (the newest
	// clip/description metadata merged in), so the History tab shows a single
	// enriched row per event rather than the original plus every amendment. The
	// fold runs over the whole log before the `since` filter so an original just
	// outside the window is still merged with its in-window amendments.
	events, err := s.foldedSince(since)
	if err != nil {
		s.log.Warn("event history read failed", "err", err.Error())
		http.Error(w, "history read error", http.StatusInternalServerError)
		return
	}
	// Newest-first by PARSED timestamp (RFC3339Nano is not lexically ordered).
	// foldedSince returns first-seen order, so the stable sort has a deterministic
	// tie-break rather than randomized map order.
	sortNewestFirst(events)
	if len(events) > limit {
		events = events[:limit]
	}
	if events == nil {
		// Marshal an empty slice as [] rather than null for a stable shape.
		events = []protocol.EventJSON{}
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

// historySink returns a dwellfsm.MachineSink that appends every event to the
// store. It is composed alongside the ntfy and hub sinks (teeSink) so the
// durable log carries the full present/absent/gone stream, matching the live
// SSE feed exactly.
func historySink(s historyStore) dwellfsm.MachineSink {
	return dwellfsm.MachineSinkFunc(s.Append)
}

// runEventServer serves the event feed on addr and blocks until ctx is
// cancelled. It composes the vendored eventfeed handler (GET
// /api/events/stream + GET /healthz) with this package's durable history route
// (GET /api/events/history), so a single :9093 listener fronts both the live
// SSE feed and the persisted history the dashboard's History tab reads.
//
// eventfeed.Run cannot be extended in place (its mux is private to the vendored
// package), so this reimplements the same listen/shutdown shape and mounts the
// vendored handler under the additional route.
func runEventServer(ctx context.Context, log *slog.Logger, addr string, hub *eventfeed.Hub, store historyStore, metrics *notifierMetrics, snooze *snoozeHandlers, feed *feedWatcher, zonesAPI *zoneAPI, asymmetricShadow *asymmetricEMAShadow, observationRuntime *motorcycleObservationRuntime, eventsDir string, historyV2Enabled bool, historyV2Token string) {
	mux := http.NewServeMux()
	// Override the vendored process-only health endpoint with end-to-end detector
	// ingest health. The more-specific pattern wins over the "/" mount below.
	mux.HandleFunc("GET /healthz", notifierHealthHandlerWithScene(feed, zonesAPI, time.Now))
	// Prometheus-compatible atomic snapshots. This route is always present so
	// history-disabled startup is itself observable (zero queue capacity).
	mux.HandleFunc("GET /metrics", metricsHandler(metrics, store, asymmetricShadow, time.Now))
	// Observer-only smoother experiment. The endpoint is always present so an
	// operator can distinguish disabled from missing/failed instrumentation.
	mux.HandleFunc("GET /api/presence/asymmetric-ema-shadow", asymmetricEMAShadowHandler(asymmetricShadow))
	// The exact shadow/active comparison and current UNKNOWN duration. Always
	// present so off is distinguishable from missing instrumentation.
	mux.HandleFunc("GET /api/presence/motorcycle-observation", motorcycleObservationHandler(observationRuntime, time.Now))
	// Vendored SSE feed mounted as-is.
	mux.Handle("/", eventfeed.NewServer(hub, log).Handler())
	// Ride-out snooze API (POST /api/snooze[/clear], GET /api/snooze). Always
	// mounted — snooze state is independent of the durable store. The method-
	// qualified patterns do not overlap the store's history routes.
	if snooze != nil {
		snooze.register(mux)
	}
	if zonesAPI != nil {
		zonesAPI.register(mux)
	}
	// Durable history + the VLM sidecar's description hooks (this package). All
	// gated on a live store: with history disabled there is nothing to read or
	// amend, so the routes are simply absent (404 from the vendored mux's "/").
	if store != nil {
		store.setMetrics(metrics)
		mux.HandleFunc("GET /api/events/history", store.serveHistory)
		mux.HandleFunc("PATCH /api/events/{event_id}/description", store.servePatchDescription(hub))
		mux.HandleFunc("PATCH /api/events/{event_id}/description-attempt", servePatchDescriptionAttemptHandler(store, hub))
		mux.HandleFunc("POST /api/events/{event_id}/description/retry", serveRetryDescriptionHandler(store, hub))
		mux.HandleFunc("GET /api/events/pending-description", store.servePendingDescription)
	}
	registerHistoryV2Routes(mux, store, historyV2Enabled, historyV2Token, time.Now)
	// Pinned clip files: serve the retained faststart .mp4 by event_id
	// so the dashboard can prefer it over the fragmented /clips/get stream. Gated
	// on a configured events dir; path-sanitized in servePinnedClip.
	if eventsDir != "" {
		mux.HandleFunc("GET /api/events/pinned/{event_id}", servePinnedClip(eventsDir, log))
	}

	srv := &http.Server{
		Addr:              addr,
		Handler:           mux,
		ReadHeaderTimeout: 10 * time.Second,
	}

	metricsCtx, stopMetrics := context.WithCancel(ctx)
	defer stopMetrics()
	if store != nil {
		go runPendingMetrics(metricsCtx, store, metrics, pendingMetricsRefreshInterval)
	}

	errCh := make(chan error, 1)
	go func() {
		log.Info("events_http_listening", "addr", addr)
		errCh <- srv.ListenAndServe()
	}()

	select {
	case <-ctx.Done():
		shutdownCtx, cancel := context.WithTimeout(context.Background(), 3*time.Second)
		defer cancel()
		if err := srv.Shutdown(shutdownCtx); err != nil {
			log.Warn("events_http_shutdown_error", "err", err.Error())
			if closeErr := srv.Close(); closeErr != nil {
				log.Warn("events_http_force_close_error", "err", closeErr.Error())
			}
		} else {
			log.Info("events_http_shutdown_clean")
		}
	case err := <-errCh:
		if err != nil && !errors.Is(err, http.ErrServerClosed) {
			log.Error("events_http_failed", "err", err.Error(), "addr", addr)
		}
	}
}

func notifierHealthHandler(feed *feedWatcher, now func() time.Time) http.HandlerFunc {
	return notifierHealthHandlerWithScene(feed, nil, now)
}

func notifierHealthHandlerWithScene(feed *feedWatcher, zonesAPI *zoneAPI, now func() time.Time) http.HandlerFunc {
	if now == nil {
		now = time.Now
	}
	return func(w http.ResponseWriter, _ *http.Request) {
		w.Header().Set("Content-Type", "text/plain; charset=utf-8")
		if feed == nil {
			http.Error(w, "unhealthy: feed_not_configured", http.StatusServiceUnavailable)
			return
		}
		if zonesAPI != nil {
			if reason := sceneHealthReason(zonesAPI.scene); reason != "" {
				http.Error(w, "unhealthy: "+reason+" "+sceneSummary(zonesAPI.scene, zonesAPI.zones.Load()), http.StatusServiceUnavailable)
				return
			}
		}
		snapshot := feed.health(now())
		if !snapshot.healthy {
			message := fmt.Sprintf("unhealthy: %s", snapshot.reason)
			if snapshot.hasLastFrame {
				message += fmt.Sprintf(
					" last_frame_age=%s",
					snapshot.lastFrameAge.Round(time.Millisecond),
				)
			}
			http.Error(
				w,
				message,
				http.StatusServiceUnavailable,
			)
			return
		}
		_, _ = fmt.Fprintln(w, "ok")
	}
}
