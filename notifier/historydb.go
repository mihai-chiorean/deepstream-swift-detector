// historydb.go — SQLite-backed durable event history.
//
// One WAL-mode database (default /data/notifier/events.db) accessed through
// github.com/ncruces/go-sqlite3 (CGO-free, wasm2go-translated SQLite) holds two
// tables:
//
//   - amendments: an INSERT-only journal — every original record and every
//     amendment (clip pin, description, verifier), raw payload plus a source
//     tag. Never read on any serving path; it is the append-a-correction audit
//     record and the -export-jsonl source.
//   - events: the materialized fold, one row per event_id. `at` is the
//     ORIGINAL event time and is never advanced by amendments (the History
//     ordering fix); `updated_at` tracks the latest amendment; is_alert and
//     described are computed at write time so the pending-description queue and
//     the metrics ticker become partial-index queries.
//
// The writer stays a dedicated goroutine behind the same bounded channel shape
// as the JSONL store, but batch-commits each drain as ONE transaction (one WAL
// fsync under synchronous=FULL). Admission splits by record class: routine
// present/absent edges keep the documented shed-and-count contract; alert-class
// records (isAlertClass) are never shed — a full channel diverts them into a
// mutex-guarded overflow the writer drains after the channel. Admission stays
// O(1) and never blocks the ingest loop.
//
// Read-your-writes for the PATCH-races-writer window comes from a small pending
// map (event_id → queued records, added at enqueue, removed after the commit
// attempt) consulted by the primary-key lookup — replacing the JSONL store's
// 512-record recent mirror.
package main

import (
	"context"
	"database/sql"
	"encoding/json"
	"errors"
	"fmt"
	"log/slog"
	"net/http"
	"os"
	"path/filepath"
	"sort"
	"strconv"
	"strings"
	"sync"
	"sync/atomic"
	"time"

	"github.com/mihai-chiorean/dwellfsm"
	"github.com/mihai-chiorean/edgelink/eventfeed"
	"github.com/mihai-chiorean/edgelink/protocol"

	// Registers the "sqlite3" database/sql driver (AOT wasm2go SQLite core;
	// builds under CGO_ENABLED=0 with no toolchain change).
	_ "github.com/ncruces/go-sqlite3/driver"
)

// historyDBSchema is the current SQLite history schema. events_pending is the
// describe-sidecar's queue and the metrics ticker's source; events_at serves
// the dashboard's range scan. source_revision and history_meta are the durable
// synchronization foundation for history-v2; occurrence_exact materializes
// whether the original timestamp came from the live journal rather than a
// legacy import. The legacy serving path ignores these columns and remains
// byte-compatible with the JSONL backend.
const historyDBSchema = `
CREATE TABLE IF NOT EXISTS events (          -- the materialized fold; what every read hits
  event_id    TEXT PRIMARY KEY,
  event_key   TEXT,            -- base64url identity used by occurrence-order paging
  at          TEXT NOT NULL,   -- ORIGINAL event time; never advanced by amendments
  kind        TEXT NOT NULL,
  stream      TEXT NOT NULL,
  is_alert    INTEGER NOT NULL DEFAULT 0,  -- isAlertClass computed at insert
  described   INTEGER NOT NULL DEFAULT 0,  -- description work terminal (ready or failed)
  updated_at  TEXT NOT NULL,               -- latest amendment time (UI "activity")
  source_revision INTEGER NOT NULL DEFAULT 0, -- latest committed amendment seq
  occurrence_exact INTEGER NOT NULL DEFAULT 0 CHECK (occurrence_exact IN (0, 1)),
  ema REAL, raw REAL, sequence INTEGER, config_rev TEXT,
  metadata    TEXT NOT NULL               -- folded metadata, JSON
);
CREATE INDEX IF NOT EXISTS events_at ON events(at);
CREATE INDEX IF NOT EXISTS events_pending ON events(at) WHERE is_alert = 1 AND described = 0;
CREATE INDEX IF NOT EXISTS events_source_revision ON events(source_revision, event_id);
CREATE UNIQUE INDEX IF NOT EXISTS events_occurrence ON events(at DESC, event_key ASC);

CREATE TABLE IF NOT EXISTS amendments (      -- append-only journal; the audit record; never read on any serving path
  seq       INTEGER PRIMARY KEY AUTOINCREMENT,
  event_id  TEXT NOT NULL,
  at        TEXT NOT NULL,
  source    TEXT NOT NULL,     -- 'original' | 'clip_pin' | 'description' | 'verifier' | 'import'
  payload   TEXT NOT NULL      -- the raw record/amendment, JSON, exactly as offered
);
CREATE INDEX IF NOT EXISTS amendments_original_event
  ON amendments(event_id) WHERE source = 'original';

CREATE TABLE IF NOT EXISTS history_meta (
  id                    INTEGER PRIMARY KEY CHECK (id = 1),
  source_high_watermark INTEGER NOT NULL CHECK (source_high_watermark >= 0),
  retention_generation  INTEGER NOT NULL CHECK (retention_generation >= 1)
);
`

// Journal source tags for the amendments table.
const (
	amendSourceOriginal         = "original"
	amendSourceClipPin          = "clip_pin"
	amendSourceDescription      = "description"
	amendSourceDescriptionState = "description_state"
	amendSourceVerifier         = "verifier"
	amendSourceImport           = "import"
)

// historyDBDSN builds the SQLite DSN: WAL journaling, synchronous=FULL
// (COMMIT implies a WAL fsync — the PATCH ack contract's durability), and a
// 5 s busy timeout for reader/checkpoint contention. busy_timeout comes FIRST:
// DSN pragmas run in order on every new connection, and journal_mode(wal)
// itself takes a lock — with the timeout set last, a connection opened while
// another one still holds the file (e.g. the discarded writer conn of a
// commit that Stop() cancelled mid-flight) fails the open outright instead of
// waiting its turn.
func historyDBDSN(path string) string {
	return "file:" + path + "?_pragma=busy_timeout(5000)&_pragma=journal_mode(wal)&_pragma=synchronous(full)"
}

// historyAtLayout is the stored form of every timestamp column: UTC,
// fixed-width nanosecond fraction. Unlike RFC3339Nano (which drops trailing
// zeros and preserves local offsets), this form is LEXICALLY ordered, so the
// `at` indexes order and range-filter correctly with plain string comparison.
// Serving re-formats to RFC3339Nano (see servedHistoryAt), which round-trips
// byte-for-byte for the UTC timestamps the notifier writes.
const historyAtLayout = "2006-01-02T15:04:05.000000000Z07:00"

// normalizeHistoryAt converts a record timestamp to the stored lexical form. An
// unparseable value is stored raw — it cannot be ordered, matching the JSONL
// scanner's tolerance for malformed legacy timestamps.
func normalizeHistoryAt(at string) string {
	t, err := time.Parse(time.RFC3339Nano, at)
	if err != nil {
		return at
	}
	return t.UTC().Format(historyAtLayout)
}

// normalizeHistoryTime formats a query bound in the stored lexical form.
func normalizeHistoryTime(t time.Time) string {
	return t.UTC().Format(historyAtLayout)
}

// servedHistoryAt maps a stored timestamp back to the wire form
// (RFC3339Nano). Stored values are UTC, so this is lossless for records the
// notifier wrote; legacy non-UTC imports serve as the equivalent UTC instant.
func servedHistoryAt(stored string) string {
	t, err := time.Parse(time.RFC3339Nano, stored)
	if err != nil {
		return stored
	}
	return t.UTC().Format(time.RFC3339Nano)
}

// noIDKeyPrefix keys legacy records that carry no event_id. Each is a distinct
// singleton under "noid:<journal seq>", mirroring foldKey's synthetic
// per-position key. The prefix is stripped back to "" on every serving path,
// and PATCH lookups refuse it so an uncorrelatable record can never be amended.
const noIDKeyPrefix = "noid:"

// historyRetentionInterval schedules the periodic DELETE-based trim (the same
// 30-day / 10k policy the JSONL rotation enforced, no longer boot-only).
const historyRetentionInterval = 24 * time.Hour

// historyDBSchemaVersion is stamped into PRAGMA user_version. A database
// carrying a NEWER version than this build supports fails the constructor
// closed (downgrade protection); future migrations key off the stored value.
const historyDBSchemaVersion = 4

// Failed-commit retry policy (alert-class loss requires process
// death, which covers transient SQLITE_BUSY/I-O/commit failures too — a failed
// batch retains its alert-class records and re-attempts with capped backoff).
const (
	historyRetryInitialBackoff = 250 * time.Millisecond
	historyRetryMaxBackoff     = 5 * time.Second
)

// Shutdown durability: an orderly Stop() must not discard accepted alerts
// after one failed commit. The final drain retries with short backoff
// (100/200/400 ms — bounded so shutdown stays snappy), and anything STILL
// uncommitted spills to an emergency JSONL sidecar (<db>.lost-alerts.jsonl,
// appended + fsynced) so the records survive even when SQLite itself is the
// thing that is broken.
const (
	historyShutdownRetries   = 3
	historyShutdownRetryBase = 100 * time.Millisecond
	// historyShutdownDeadline bounds the ENTIRE final drain (all attempts
	// included): SQLite's 5 s busy timeout is per statement, so without a
	// wall-clock cap a wedged database could hold the drain past the
	// orchestrator's stop grace and the spill would never execute.
	historyShutdownDeadline = 5 * time.Second
	// historyCommitAttemptTimeout bounds every individual commit attempt,
	// run-loop and drain alike: stuck filesystem I/O (beyond SQLITE_BUSY,
	// which busy_timeout already bounds) must never wedge the writer
	// goroutine permanently — a timed-out attempt fails, the alert-class
	// records go to the retry hold, and the loop keeps serving.
	historyCommitAttemptTimeout = 30 * time.Second
)

// historyLostAlertsSuffix names the emergency spill file beside the database.
const historyLostAlertsSuffix = ".lost-alerts.jsonl"

// sqliteAppend is one queued record. seq is the admission order across the
// channel AND the overflow, so the writer can restore a total order before
// folding (two same-id amendments must overlay in admission order even when
// one traveled through the overflow).
type sqliteAppend struct {
	seq   uint64
	event protocol.EventJSON
	// ack is non-nil only for callers whose success response promises the
	// record COMMITTED (description PATCH). Buffered so a timed-out HTTP caller
	// never strands the writer.
	ack chan error
}

// sqliteEventStore implements historyStore on the two-table SQLite schema.
type sqliteEventStore struct {
	db   *sql.DB
	path string
	log  *slog.Logger

	ch chan sqliteAppend

	// mu guards admission state: accepting, seq, overflow, pending, and the
	// metrics pointer. It is held only for O(1) map/slice/channel operations —
	// never across database I/O — so Append keeps the hot-path contract.
	mu        sync.Mutex
	accepting bool
	seq       uint64
	// overflow holds alert-class records admitted while the channel was full
	// (the no-shed policy). Unbounded in principle, bounded in
	// practice by alert rarity; observable via history_alert_overflow.
	overflow []sqliteAppend
	// pending is the read-your-writes map: event_id → records enqueued but not
	// yet past their commit attempt. Only non-acknowledged records are held
	// (an acked amendment must not look applied before its 200), matching the
	// JSONL recent-mirror policy.
	pending map[string][]sqliteAppend

	metrics *notifierMetrics

	// commitFn is the batch-write seam: nil selects writeBatch. Tests inject
	// failures here to exercise the retained-alert retry path; it is set only
	// before run() starts, never concurrently.
	commitFn func(ctx context.Context, conn *sql.Conn, batch []sqliteAppend) error

	stop   chan struct{}
	done   chan struct{}
	stopMu sync.Once

	dropped atomic.Uint64
	// overflowLen mirrors len(overflow) for tests.
	overflowLen atomic.Int64
	// alertsInFlight counts every admitted alert-class record from admission
	// until its commit attempt RESOLVES (committed, handed back to an acked
	// caller, or spilled at shutdown) — records held for retry stay counted.
	// It backs the history_alert_overflow gauge, so the backlog can never
	// read zero while an alert sits in the channel, the overflow, a blocked
	// in-flight transaction, or the retry hold.
	alertsInFlight atomic.Int64
}

// newSQLiteEventStore opens (creating if needed) the events database, applies
// the schema, one-shot imports a legacy JSONL log if present
// (see historydbmigrate.go), and runs the boot-time retention trim. It does
// not start the writer goroutine — call run for that. jsonlPath may be "" to
// disable the import probe (tests).
func newSQLiteEventStore(dbPath, jsonlPath string, log *slog.Logger) (*sqliteEventStore, error) {
	if err := os.MkdirAll(filepath.Dir(dbPath), 0o755); err != nil {
		return nil, fmt.Errorf("create history dir: %w", err)
	}
	db, err := sql.Open("sqlite3", historyDBDSN(dbPath))
	if err != nil {
		return nil, fmt.Errorf("open history db: %w", err)
	}
	// Small fixed pool: the writer goroutine pins one connection for its
	// transactions; the remainder serves reads. Each connection is an
	// independent SQLite instance with its own linear memory, so a small pool
	// bounds RSS on the 8 GB board.
	db.SetMaxOpenConns(3)
	db.SetMaxIdleConns(3)
	// Schema versioning: refuse a database stamped by a NEWER notifier (its
	// schema may not be readable here); stamp the current version otherwise.
	var schemaVer int
	if err := db.QueryRow(`PRAGMA user_version`).Scan(&schemaVer); err != nil {
		_ = db.Close()
		return nil, fmt.Errorf("read history schema version: %w", err)
	}
	if schemaVer > historyDBSchemaVersion {
		_ = db.Close()
		return nil, fmt.Errorf("history db %s has schema v%d, newer than supported v%d — refusing to open (rollback artifact? run the newer notifier or restore from -export-jsonl)", dbPath, schemaVer, historyDBSchemaVersion)
	}
	if err := initializeHistoryDB(db, schemaVer); err != nil {
		_ = db.Close()
		return nil, err
	}
	s := &sqliteEventStore{
		db:        db,
		path:      dbPath,
		log:       log,
		ch:        make(chan sqliteAppend, historyWriteBuffer),
		pending:   make(map[string][]sqliteAppend),
		stop:      make(chan struct{}),
		done:      make(chan struct{}),
		accepting: true,
	}
	// Surface an existing emergency spill loudly: it is the reconciliation
	// artifact of a failed shutdown drain, and silence would defeat it.
	if fi, err := os.Stat(dbPath + historyLostAlertsSuffix); err == nil {
		log.Warn("emergency alert spill from a previous shutdown exists — reconcile and remove it",
			"path", dbPath+historyLostAlertsSuffix, "bytes", fi.Size())
	}
	if jsonlPath != "" {
		if err := s.importLegacyJSONL(jsonlPath); err != nil {
			// Fail closed: a botched import must be seen and fixed, not papered
			// over by silently serving an empty history while the frozen JSONL
			// still holds the only copy of 30 days of records.
			_ = db.Close()
			return nil, fmt.Errorf("import legacy history: %w", err)
		}
	}
	if err := s.retain(context.Background(), nil, time.Now()); err != nil {
		// Retention failure is non-fatal, matching the JSONL rotate policy: an
		// oversized history is better than none, and the daily trim retries.
		log.Warn("event history retention failed", "err", err.Error(), "path", dbPath)
	}
	return s, nil
}

// Close stops the writer and closes the database pool. Production leaves the
// pool open for the process lifetime (WAL recovers cleanly at next open);
// tests use Close for file-descriptor hygiene.
func (s *sqliteEventStore) Close() {
	s.Stop()
	_ = s.db.Close()
}

// --- admission ---

// Append queues an event for durable persistence. Non-blocking; safe to call
// from the SSE/MQTT ingest goroutine.
func (s *sqliteEventStore) Append(e dwellfsm.Event) {
	_ = s.appendJSON(protocol.ToEventJSON(e))
}

// appendJSON queues an already-wire-shaped record, reporting whether it was
// admitted (mirrors (*eventStore).appendJSON).
func (s *sqliteEventStore) appendJSON(ev protocol.EventJSON) bool {
	return s.enqueue(ev, nil) == nil
}

// appendJSONDurable admits a record, then waits (bounded by ctx) for the
// writer's actual commit outcome. A retry after timeout is safe because
// corrections retain the same event_id and the overlay is idempotent.
func (s *sqliteEventStore) appendJSONDurable(ctx context.Context, ev protocol.EventJSON) error {
	ack := make(chan error, 1)
	if err := s.enqueue(ev, ack); err != nil {
		return err
	}
	select {
	case err := <-ack:
		return err
	case <-ctx.Done():
		return ctx.Err()
	}
}

// enqueue is the single admission point. O(1), never blocks: the channel send
// is non-blocking, and a full channel either sheds a routine record (counted —
// the documented backpressure contract) or diverts an alert-class record into
// the no-shed overflow. Holding mu across the send keeps the channel order,
// the seq order, and the pending-map order in agreement.
func (s *sqliteEventStore) enqueue(ev protocol.EventJSON, ack chan error) error {
	s.mu.Lock()
	defer s.mu.Unlock()
	if !s.accepting {
		return errHistoryStopped
	}
	s.seq++
	item := sqliteAppend{seq: s.seq, event: ev, ack: ack}
	alert := isAlertClass(ev)
	admitted := false
	select {
	case s.ch <- item:
		admitted = true
	default:
	}
	if !admitted {
		if !alert {
			s.dropped.Add(1)
			return errHistoryQueueFull
		}
		s.overflow = append(s.overflow, item)
		s.overflowLen.Store(int64(len(s.overflow)))
	}
	if alert {
		// Counted from ADMISSION, not from the writer's bookkeeping: the
		// gauge must show the backlog even while the very first transaction
		// is blocked in flight. mu is held; publish a fresh Load so
		// concurrent adjustAlertBacklog publications can never be
		// overwritten by a staler value.
		s.alertsInFlight.Add(1)
		if s.metrics != nil {
			s.metrics.historyAlertOverflow.Store(s.alertsInFlight.Load())
		}
	}
	if ack == nil && ev.EventID != "" {
		s.pending[ev.EventID] = append(s.pending[ev.EventID], item)
	}
	return nil
}

// --- writer ---

// run drains the append queue into one transaction per drain until Stop() is
// called, then commits the final batch. It deliberately runs off its OWN stop
// signal (not the process context) so the store keeps accepting amendments
// until main explicitly stops it AFTER the pin workers drain — the same
// pinner-before-store ordering the JSONL store documents. The daily retention
// trim also runs here so there is exactly one writer.
//
// Failed commits retain their alert-class records (alert loss
// requires process death, transient commit failures included): retained
// records are merged ahead of newer arrivals — collect restores total seq
// order — and re-attempted on the next arrival or a capped-backoff timer,
// whichever fires first.
func (s *sqliteEventStore) run() {
	defer close(s.done)
	ctx := context.Background()
	// Dedicated writer connection: transactions never contend with the read
	// pool for a connection, and SQLite's single-writer lock is held by one
	// known conn. Falls back to pool transactions if pinning fails.
	conn, err := s.db.Conn(ctx)
	if err != nil {
		s.log.Warn("event history writer connection pin failed; using pool", "err", err.Error())
		conn = nil
	} else {
		defer conn.Close()
	}
	retention := time.NewTicker(historyRetentionInterval)
	defer retention.Stop()
	// runCtx is cancelled the moment Stop() fires, so a commit ALREADY IN
	// FLIGHT when shutdown begins is aborted (database/sql rolls the
	// transaction back on cancellation) instead of running out its 30 s
	// per-attempt bound before the writer can even see s.stop — the whole
	// Stop() wall clock is then dominated by the 5 s drain deadline. An
	// attempt that fails while runCtx is already cancelled resolves NOTHING
	// (see commitBatch's deferOnCancel): the whole batch is carried intact
	// into the drain (whose own context is deliberately NOT derived from
	// runCtx), which gets first crack at committing it before the spill —
	// select may pick a queued record over the closed stop channel, and an
	// orderly Stop must not shed on that race. Caveat, stated
	// honestly: context abortion is only as good as the driver's honoring
	// of cancellation mid-statement; the drain deadline + spill bound
	// shutdown regardless for any attempt that does return.
	runCtx, cancelRun := context.WithCancel(ctx)
	defer cancelRun()
	go func() {
		<-s.stop
		cancelRun()
	}()
	var held []sqliteAppend // alert-class records from failed commits, awaiting retry
	backoff := historyRetryInitialBackoff
	for {
		var retry <-chan time.Time
		if len(held) > 0 {
			retry = time.After(backoff)
		}
		select {
		case <-s.stop:
			// Final synchronous drain: by the time Stop() closes s.stop the
			// admission barrier is up, so everything admitted is already in the
			// channel, the overflow, or held. An orderly Stop must not discard
			// accepted alerts after ONE failed commit: retry with short bounded
			// backoff, then spill anything still uncommitted to the emergency
			// JSONL sidecar. The WHOLE drain runs under a deadline — SQLite's
			// 5 s busy timeout applies per statement, so unbounded attempts
			// could outlive the orchestrator's stop grace and the spill would
			// never run; the deadline context also aborts an in-flight
			// transaction (database/sql rolls it back on cancellation), so the
			// spill always gets its turn before SIGKILL territory.
			dctx, cancel := context.WithTimeout(ctx, historyShutdownDeadline)
			lost := s.commitBatch(dctx, conn, s.collect(held, nil), false)
			for attempt := 0; len(lost) > 0 && attempt < historyShutdownRetries && dctx.Err() == nil; attempt++ {
				time.Sleep(historyShutdownRetryBase << attempt)
				lost = s.commitBatch(dctx, conn, s.collect(lost, nil), false)
			}
			cancel()
			if len(lost) > 0 {
				s.spillLostAlerts(lost)
			}
			if d := s.dropped.Load(); d > 0 {
				s.log.Warn("event history dropped events (writer backpressure)", "count", d)
			}
			return
		case item := <-s.ch:
			held = s.commitBatch(runCtx, conn, s.collect(held, &item), true)
			backoff = nextHistoryRetryBackoff(backoff, len(held) > 0)
		case <-retry:
			held = s.commitBatch(runCtx, conn, s.collect(held, nil), true)
			backoff = nextHistoryRetryBackoff(backoff, len(held) > 0)
		case now := <-retention.C:
			if err := s.retain(ctx, conn, now); err != nil {
				s.log.Warn("event history retention failed", "err", err.Error(), "path", s.path)
			}
		}
	}
}

// spillLostAlerts is the emergency durable fallback of the shutdown drain:
// append the raw records as JSONL beside the database, fsync the file AND its
// parent directory (first creation must survive a crash), so an alert that
// could not be committed through a broken SQLite still exists on disk for
// operator reconciliation (the runbook surfaces it; the constructor warns at
// the next start). Only reached after the bounded shutdown retries are
// exhausted. The guarantee is CONDITIONAL: the spill shares the database's
// filesystem, so a disk-full/read-only/I-O outage can fail it too — that
// terminal loss is logged with the event IDs, never silent. Spilled (or
// terminally lost) records resolve the alert-backlog counter: they have left
// the store either way.
func (s *sqliteEventStore) spillLostAlerts(lost []sqliteAppend) {
	defer s.adjustAlertBacklog(-int64(len(lost)))
	ids := make([]string, 0, len(lost))
	for _, item := range lost {
		ids = append(ids, item.event.EventID)
	}
	path := s.path + historyLostAlertsSuffix
	f, err := os.OpenFile(path, os.O_CREATE|os.O_APPEND|os.O_WRONLY, 0o600)
	if err != nil {
		s.log.Error("event history alert records LOST at shutdown (commit failed and spill open failed)",
			"count", len(lost), "event_ids", strings.Join(ids, ","), "spill_err", err.Error())
		return
	}
	ok := true
	for _, item := range lost {
		b, mErr := json.Marshal(item.event)
		if mErr != nil {
			ok = false
			continue
		}
		if _, wErr := f.Write(append(b, '\n')); wErr != nil {
			ok = false
			break
		}
	}
	if sErr := f.Sync(); sErr != nil {
		ok = false
	}
	if cErr := f.Close(); cErr != nil {
		ok = false
	}
	// Directory fsync so a first-creation rename survives a crash — same
	// discipline as every atomic writer in this repo.
	if dir, dErr := os.Open(filepath.Dir(path)); dErr == nil {
		if sErr := dir.Sync(); sErr != nil {
			ok = false
		}
		_ = dir.Close()
	} else {
		ok = false
	}
	if ok {
		s.log.Error("event history alerts spilled at shutdown (final commits failed); reconcile from spill file",
			"count", len(lost), "event_ids", strings.Join(ids, ","), "spill", path)
	} else {
		s.log.Error("event history alert records LOST at shutdown (commit failed and spill incomplete)",
			"count", len(lost), "event_ids", strings.Join(ids, ","), "spill", path)
	}
}

// nextHistoryRetryBackoff doubles toward the cap while commits keep failing
// and resets once one succeeds.
func nextHistoryRetryBackoff(cur time.Duration, stillFailing bool) time.Duration {
	if !stillFailing {
		return historyRetryInitialBackoff
	}
	next := cur * 2
	if next > historyRetryMaxBackoff {
		next = historyRetryMaxBackoff
	}
	return next
}

// collect gathers everything queued — retained records from failed commits,
// the channel, then the alert overflow — and restores total admission order by
// seq so same-id amendments overlay in the order they were accepted.
//
// The channel drain and the overflow take happen under ONE hold of the
// admission mutex (enqueue's channel send is under the same mutex), so the
// batch is an atomic snapshot of the queue: nothing can be admitted between
// the two, which is what guarantees a batch never commits a seq while a lower
// seq remains queued for a later batch (cross-transaction fold ordering).
func (s *sqliteEventStore) collect(held []sqliteAppend, first *sqliteAppend) []sqliteAppend {
	batch := make([]sqliteAppend, 0, len(held)+8)
	batch = append(batch, held...)
	if first != nil {
		batch = append(batch, *first)
	}
	s.mu.Lock()
	for drained := false; !drained; {
		select {
		case item := <-s.ch:
			batch = append(batch, item)
		default:
			drained = true
		}
	}
	if len(s.overflow) > 0 {
		batch = append(batch, s.overflow...)
		s.overflow = nil
		s.overflowLen.Store(0)
		// No gauge change: alertsInFlight counts admission → commit
		// resolution, and moving records into the in-flight batch resolves
		// nothing yet.
	}
	s.mu.Unlock()
	sort.Slice(batch, func(i, j int) bool { return batch[i].seq < batch[j].seq })
	return batch
}

// commitBatch writes the batch in one transaction (one WAL fsync under
// synchronous=FULL), then resolves the pending map and delivers per-record
// acks. On a failed commit the batch is partitioned instead of discarded:
//
//   - ack-bearing records (description PATCH) get the error — their caller's
//     contract is durable-or-retryable, and a retry reuses the same event_id;
//   - alert-class records WITHOUT an ack are returned for retry (never lost
//     short of process death) and stay in the pending map, still in-flight;
//   - routine records are shed and counted, the same documented backpressure
//     contract admission applies.
//
// Pending entries are removed for everything except the retained records, so
// reads reflect database truth plus what is genuinely still in flight.
//
// deferOnCancel is set on the run-loop paths (whose context is cancelled the
// moment Stop() fires): a failure there while ctx is already cancelled means
// shutdown raced the attempt, not that the database rejected it — select can
// legitimately pick a queued record over the closed stop channel. Resolving
// anything on that evidence would shed routine records and error acked callers
// that the final drain (which runs under its OWN context) is about to commit,
// so instead the WHOLE batch — routine and ack-bearing included, acks still
// attached, pending entries and backlog untouched — is handed back intact for
// the drain. The drain itself passes deferOnCancel=false: when ITS deadline
// expires the partition below is final, and the spill invariant (spilled
// records are alert-class, ack-free) holds.
func (s *sqliteEventStore) commitBatch(ctx context.Context, conn *sql.Conn, batch []sqliteAppend, deferOnCancel bool) (retained []sqliteAppend) {
	if len(batch) == 0 {
		return nil
	}
	commit := s.commitFn
	if commit == nil {
		commit = s.writeBatch
	}
	// Per-attempt bound (see historyCommitAttemptTimeout): database/sql
	// rolls the transaction back on context expiry, so a stuck attempt
	// resolves as a failure instead of wedging the writer.
	actx, cancel := context.WithTimeout(ctx, historyCommitAttemptTimeout)
	err := commit(actx, conn, batch)
	cancel()
	if err != nil && deferOnCancel && ctx.Err() != nil {
		return batch
	}
	retainedSeqs := map[uint64]bool{}
	if err != nil {
		for _, item := range batch {
			if item.ack == nil && isAlertClass(item.event) {
				retained = append(retained, item)
				retainedSeqs[item.seq] = true
			} else if item.ack == nil {
				s.dropped.Add(1)
			}
		}
		s.log.Warn("event history batch commit failed",
			"err", err.Error(), "records", len(batch), "alerts_retained", len(retained))
		if m := s.storeMetrics(); m != nil {
			m.historyDBWriteErrors.Add(1)
		}
	}
	s.mu.Lock()
	for _, item := range batch {
		if item.ack != nil || item.event.EventID == "" || retainedSeqs[item.seq] {
			continue
		}
		entries := s.pending[item.event.EventID]
		for i, entry := range entries {
			if entry.seq == item.seq {
				entries = append(entries[:i], entries[i+1:]...)
				break
			}
		}
		if len(entries) == 0 {
			delete(s.pending, item.event.EventID)
		} else {
			s.pending[item.event.EventID] = entries
		}
	}
	s.mu.Unlock()
	// Resolve the alert backlog counter: every alert-class record whose
	// attempt RESOLVED here (committed, or handed back to its acked caller)
	// leaves the count; retained records stay counted until they commit.
	resolvedAlerts := int64(0)
	for _, item := range batch {
		if isAlertClass(item.event) && !retainedSeqs[item.seq] {
			resolvedAlerts++
		}
	}
	if resolvedAlerts > 0 {
		s.adjustAlertBacklog(-resolvedAlerts)
	}
	for _, item := range batch {
		if item.ack != nil {
			item.ack <- err // buffered(1): never blocks on a timed-out caller
		}
	}
	return retained
}

// adjustAlertBacklog moves the admission→resolution alert counter and
// republishes the gauge. Callers must NOT hold s.mu (enqueue publishes
// inline instead, under its existing hold).
func (s *sqliteEventStore) adjustAlertBacklog(delta int64) {
	s.alertsInFlight.Add(delta)
	// Publish a FRESH Load under the same mutex enqueue publishes under:
	// storing the Add's return value outside the lock could overwrite a
	// newer concurrent publication with a stale count (gauge stuck at zero
	// while an alert is pending — review round 4).
	s.mu.Lock()
	if s.metrics != nil {
		s.metrics.historyAlertOverflow.Store(s.alertsInFlight.Load())
	}
	s.mu.Unlock()
}

func (s *sqliteEventStore) writeBatch(ctx context.Context, conn *sql.Conn, batch []sqliteAppend) error {
	tx, err := s.beginTx(ctx, conn)
	if err != nil {
		return fmt.Errorf("begin history batch: %w", err)
	}
	for _, item := range batch {
		if err := applyHistoryRecord(tx, item.event); err != nil {
			_ = tx.Rollback()
			return err
		}
	}
	if err := tx.Commit(); err != nil {
		return fmt.Errorf("commit history batch: %w", err)
	}
	return nil
}

func (s *sqliteEventStore) beginTx(ctx context.Context, conn *sql.Conn) (*sql.Tx, error) {
	if conn != nil {
		tx, err := conn.BeginTx(ctx, nil)
		if err == nil {
			return tx, nil
		}
		// The pinned connection is an optimization, not a requirement: on ANY
		// begin failure fall through to the pool. In particular, an attempt
		// that Stop() cancelled mid-commit (see run's runCtx) leaves the
		// pinned conn in one of two zombie shapes depending on how the race
		// with database/sql's async rollback lands — permanently discarded
		// (every later use returns ErrConnDone) or still inside the aborted
		// transaction ("cannot start a transaction within a transaction")
		// until the rollback lands. Either way the drain and the retry paths
		// must not burn their bounded attempts against it; the pool opens a
		// live connection whose busy_timeout waits out the zombie's lock. If
		// the database itself is broken, the pool fails with the real error.
	}
	return s.db.BeginTx(ctx, nil)
}

// applyHistoryRecord folds one record into the two tables: a journal INSERT
// plus either an events INSERT (first record for the id) or an UPDATE of the
// folded columns using exactly foldByID's overlay rule — non-empty metadata
// keys from the later record win, identity and `at` stay from the original,
// updated_at advances monotonically. The journal's AUTOINCREMENT sequence is
// the source revision and is stamped on the fold plus the global high
// watermark in the same transaction. Runs inside the caller's transaction.
func applyHistoryRecord(tx *sql.Tx, ev protocol.EventJSON) error {
	payload, err := json.Marshal(ev)
	if err != nil {
		return fmt.Errorf("marshal history record: %w", err)
	}
	normAt := normalizeHistoryAt(ev.At)

	if ev.EventID == "" {
		// Uncorrelatable legacy shape: journal it, then materialize a distinct
		// singleton row under the synthetic noid:<seq> key (mirrors foldKey).
		res, err := tx.Exec(
			`INSERT INTO amendments(event_id, at, source, payload) VALUES(?,?,?,?)`,
			"", normAt, amendSourceOriginal, string(payload),
		)
		if err != nil {
			return fmt.Errorf("journal no-id record: %w", err)
		}
		seq, err := res.LastInsertId()
		if err != nil {
			return fmt.Errorf("no-id journal seq: %w", err)
		}
		if err := insertHistoryEventRow(tx, noIDKeyPrefix+strconv.FormatInt(seq, 10), normAt, seq, ev); err != nil {
			return err
		}
		return advanceHistoryHighWatermark(tx, seq)
	}

	var (
		kind, stream, configRev, metadata, storedAt, updatedAt string
		ema, raw                                               float64
		seqNo                                                  int64
	)
	err = tx.QueryRow(
		`SELECT at, kind, stream, ema, raw, sequence, config_rev, metadata, updated_at FROM events WHERE event_id = ?`,
		ev.EventID,
	).Scan(&storedAt, &kind, &stream, &ema, &raw, &seqNo, &configRev, &metadata, &updatedAt)
	switch {
	case errors.Is(err, sql.ErrNoRows):
		res, err := tx.Exec(
			`INSERT INTO amendments(event_id, at, source, payload) VALUES(?,?,?,?)`,
			ev.EventID, normAt, amendSourceOriginal, string(payload),
		)
		if err != nil {
			return fmt.Errorf("journal original: %w", err)
		}
		revision, err := res.LastInsertId()
		if err != nil {
			return fmt.Errorf("original journal seq: %w", err)
		}
		if err := insertHistoryEventRow(tx, ev.EventID, normAt, revision, ev); err != nil {
			return err
		}
		return advanceHistoryHighWatermark(tx, revision)
	case err != nil:
		return fmt.Errorf("fold lookup: %w", err)
	}

	res, err := tx.Exec(
		`INSERT INTO amendments(event_id, at, source, payload) VALUES(?,?,?,?)`,
		ev.EventID, normAt, classifyAmendmentSource(ev.Metadata), string(payload),
	)
	if err != nil {
		return fmt.Errorf("journal amendment: %w", err)
	}
	revision, err := res.LastInsertId()
	if err != nil {
		return fmt.Errorf("amendment journal seq: %w", err)
	}
	md := unmarshalHistoryMetadata(metadata)
	for k, v := range ev.Metadata {
		if v != "" {
			md[k] = v
		}
	}
	folded := protocol.EventJSON{Kind: kind, Metadata: md}
	mdJSON, err := json.Marshal(md)
	if err != nil {
		return fmt.Errorf("marshal folded metadata: %w", err)
	}
	if _, err := tx.Exec(
		`UPDATE events SET is_alert = ?, described = ?, updated_at = ?, source_revision = ?, metadata = ? WHERE event_id = ?`,
		boolToInt(isAlertClass(folded)), boolToInt(descriptionResolved(folded)),
		monotonicHistoryAt(updatedAt, normAt), revision, string(mdJSON), ev.EventID,
	); err != nil {
		return fmt.Errorf("fold update: %w", err)
	}
	return advanceHistoryHighWatermark(tx, revision)
}

// insertHistoryEventRow materializes an original record. is_alert and the
// legacy-named `described` terminal-work flag are computed here, once, instead
// of on every read.
func insertHistoryEventRow(tx *sql.Tx, key, normAt string, sourceRevision int64, ev protocol.EventJSON) error {
	md := ev.Metadata
	if md == nil {
		// The fold always serves a non-nil metadata map (rendered as {}), so a
		// nil-metadata record materializes the same way.
		md = map[string]string{}
	}
	mdJSON, err := json.Marshal(md)
	if err != nil {
		return fmt.Errorf("marshal metadata: %w", err)
	}
	eventKey, err := historyV2EventKey(key)
	if err != nil {
		return fmt.Errorf("encode event key: %w", err)
	}
	if _, err := tx.Exec(
		`INSERT INTO events(event_id, event_key, at, kind, stream, is_alert, described, updated_at, source_revision, occurrence_exact, ema, raw, sequence, config_rev, metadata)
		 VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)`,
		key, eventKey, normAt, ev.Kind, ev.StreamID,
		boolToInt(isAlertClass(ev)), boolToInt(descriptionResolved(ev)),
		normAt, sourceRevision, boolToInt(!strings.HasPrefix(key, noIDKeyPrefix)),
		ev.EMA, ev.Raw, int64(ev.Sequence), ev.ConfigRev, string(mdJSON),
	); err != nil {
		return fmt.Errorf("insert event row: %w", err)
	}
	return nil
}

// monotonicHistoryAt preserves updated_at as a non-decreasing event-time hint.
// source_revision, not updated_at, is the authoritative mutation order. When a
// malformed legacy timestamp is involved, prefer the parseable value; if both
// are malformed keep the existing value rather than let a retry rewrite it.
func monotonicHistoryAt(existing, candidate string) string {
	existingTime, existingErr := time.Parse(time.RFC3339Nano, existing)
	candidateTime, candidateErr := time.Parse(time.RFC3339Nano, candidate)
	switch {
	case existingErr == nil && candidateErr == nil:
		if candidateTime.After(existingTime) {
			return candidate
		}
		return existing
	case existingErr != nil && candidateErr == nil:
		return candidate
	default:
		return existing
	}
}

// classifyAmendmentSource derives the journal's coarse audit tag from the
// amendment's own metadata. It is a best-effort label for forensics — never
// read on a serving path — so the ambiguity of a description retry that
// inherits earlier verifier keys is accepted and documented here.
func classifyAmendmentSource(md map[string]string) string {
	switch {
	case md[descMetaVerifierStatus] != "" || md[descMetaTamperEvidence] != "":
		return amendSourceVerifier
	case strings.TrimSpace(md[descMetaText]) != "":
		return amendSourceDescription
	case md[descMetaStatus] != "":
		return amendSourceDescriptionState
	default:
		return amendSourceClipPin
	}
}

func unmarshalHistoryMetadata(raw string) map[string]string {
	md := map[string]string{}
	if raw != "" {
		_ = json.Unmarshal([]byte(raw), &md)
	}
	if md == nil {
		md = map[string]string{}
	}
	return md
}

func boolToInt(b bool) int {
	if b {
		return 1
	}
	return 0
}

// --- retention ---

// retain applies the 30-day / 10k-record policy as page-granular DELETEs (no
// whole-file rewrite), then drops journal rows whose folded event is gone.
// Runs at boot and daily on the writer goroutine; conn may be nil (boot).
func (s *sqliteEventStore) retain(ctx context.Context, conn *sql.Conn, now time.Time) error {
	return s.retainPolicy(ctx, conn, now, historyMaxAge, historyMaxEvents)
}

func (s *sqliteEventStore) retainPolicy(ctx context.Context, conn *sql.Conn, now time.Time, maxAge time.Duration, maxEvents int) error {
	tx, err := s.beginTx(ctx, conn)
	if err != nil {
		return fmt.Errorf("begin retention: %w", err)
	}
	defer func() { _ = tx.Rollback() }()

	cutoff := normalizeHistoryTime(now.Add(-maxAge))
	byAge, err := tx.Exec(`DELETE FROM events WHERE at < ?`, cutoff)
	if err != nil {
		return fmt.Errorf("retention by age: %w", err)
	}
	byCount, err := tx.Exec(
		`DELETE FROM events WHERE event_id IN (
		   SELECT event_id FROM events ORDER BY at DESC, rowid DESC LIMIT -1 OFFSET ?
		 )`, maxEvents)
	if err != nil {
		return fmt.Errorf("retention by count: %w", err)
	}
	aged, err := byAge.RowsAffected()
	if err != nil {
		return fmt.Errorf("count age-retained events: %w", err)
	}
	capped, err := byCount.RowsAffected()
	if err != nil {
		return fmt.Errorf("count capped events: %w", err)
	}
	if aged > 0 || capped > 0 {
		res, err := tx.Exec(`UPDATE history_meta SET retention_generation = retention_generation + 1 WHERE id = 1`)
		if err != nil {
			return fmt.Errorf("advance retention generation: %w", err)
		}
		rows, err := res.RowsAffected()
		if err != nil {
			return fmt.Errorf("check retention generation: %w", err)
		}
		if rows != 1 {
			return fmt.Errorf("advance retention generation: metadata singleton missing")
		}
	}
	// Journal follows the fold: a journal row whose event row was trimmed is
	// past the retention horizon too. No-id journal rows map to their events
	// row via the synthetic noid:<seq> key.
	if _, err := tx.Exec(
		`DELETE FROM amendments WHERE event_id != '' AND event_id NOT IN (SELECT event_id FROM events)`,
	); err != nil {
		return fmt.Errorf("retention journal: %w", err)
	}
	if _, err := tx.Exec(
		`DELETE FROM amendments WHERE event_id = '' AND NOT EXISTS (
		   SELECT 1 FROM events WHERE events.event_id = 'noid:' || amendments.seq
		 )`,
	); err != nil {
		return fmt.Errorf("retention no-id journal: %w", err)
	}
	if err := tx.Commit(); err != nil {
		return fmt.Errorf("commit retention: %w", err)
	}
	if aged > 0 || capped > 0 {
		s.log.Info("event history retained", "trimmed_by_age", aged, "trimmed_by_count", capped, "path", s.path)
	}
	return nil
}

// --- lifecycle ---

// Stop atomically rejects new admissions, signals the writer's final drain,
// and blocks until it resolves — commit, or (after the bounded deadline and
// retries) the emergency alert spill. Idempotent; safe on a nil store.
// Callers MUST invoke Stop only after every Append-ing worker (e.g. the clip
// pinner) has finished, so the last batch captures their final amendments —
// the same contract as the JSONL store.
func (s *sqliteEventStore) Stop() {
	if s == nil {
		return
	}
	s.stopMu.Do(func() {
		s.mu.Lock()
		s.accepting = false
		s.mu.Unlock()
		close(s.stop)
	})
	<-s.done
}

func (s *sqliteEventStore) setMetrics(m *notifierMetrics) {
	if s == nil {
		return
	}
	s.mu.Lock()
	s.metrics = m
	s.mu.Unlock()
}

func (s *sqliteEventStore) storeMetrics() *notifierMetrics {
	if s == nil {
		return nil
	}
	s.mu.Lock()
	defer s.mu.Unlock()
	return s.metrics
}

func (s *sqliteEventStore) storeLog() *slog.Logger {
	if s == nil {
		return nil
	}
	return s.log
}

func (s *sqliteEventStore) queueMetrics() (depth, capacity, dropped uint64) {
	if s == nil {
		return 0, 0, 0
	}
	return uint64(len(s.ch)), uint64(cap(s.ch)), s.dropped.Load()
}

func (s *sqliteEventStore) countReadError() {
	if m := s.storeMetrics(); m != nil {
		m.historyDBReadErrors.Add(1)
	}
}

// storageStats reports the database footprint for /metrics: bytes on disk
// (events.db plus its -wal sidecar) and journal rows. Storage is
// age-limited and OBSERVED, not hard-bounded: the 10k retention cap bounds
// folded EVENTS only — every committed correction adds a journal row for as
// long as its event is retained, and WAL auto-checkpointing is a bound only
// while checkpoints can actually run. The EXPECTED rate is a few amendments
// per alert; these gauges are the monitor for that expected-rate assumption
// (sustained growth is an incident, not noise). Sampled by the 30 s metrics
// refresher, never on the scrape path. journalRows is -1 when the count
// query fails.
func (s *sqliteEventStore) storageStats() (dbBytes int64, journalRows int64) {
	for _, p := range []string{s.path, s.path + "-wal"} {
		if fi, err := os.Stat(p); err == nil {
			dbBytes += fi.Size()
		}
	}
	if err := s.db.QueryRow(`SELECT COUNT(*) FROM amendments`).Scan(&journalRows); err != nil {
		s.countReadError()
		return dbBytes, -1
	}
	return dbBytes, journalRows
}

// interface conformance (servePatchDescription/servePendingDescription reuse
// the shared backend-independent handler bodies in description.go).
var _ historyStore = (*sqliteEventStore)(nil)
var _ historyStore = (*eventStore)(nil)

func (s *sqliteEventStore) servePatchDescription(hub *eventfeed.Hub) http.HandlerFunc {
	return servePatchDescriptionHandler(s, hub)
}

func (s *sqliteEventStore) servePendingDescription(w http.ResponseWriter, r *http.Request) {
	servePendingDescriptionHandler(s, w, r)
}
