// historydb.go — SQLite-backed durable event history.
//
// One WAL-mode database (github.com/ncruces/go-sqlite3, CGO-free) with two
// tables:
//
//   - amendments: INSERT-only journal of every record and amendment (clip pin,
//     description, verifier) with a source tag. Never read on a serving path;
//     it is the audit record and the -export-jsonl source.
//   - events: the materialized fold, one row per event_id. `at` is the
//     original event time and never moves; `updated_at` tracks the latest
//     amendment. is_alert and described are computed at write time for
//     partial-index queries.
//
// A single writer goroutine drains a bounded channel and commits each drain
// as one transaction. Routine present/absent edges are shed (and counted) when
// the channel is full; alert-class records are never shed and go to a
// mutex-guarded overflow the writer drains next. Admission is O(1) and never
// blocks ingest.
//
// A pending map (event_id → queued records) gives read-your-writes to the
// primary-key lookup between enqueue and commit.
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
	"github.com/mihai-chiorean/deepstream-swift-detector/notifier/eventfeed"
	"github.com/mihai-chiorean/deepstream-swift-detector/notifier/protocol"

	// Registers the "sqlite3" driver; builds with CGO_ENABLED=0.
	_ "github.com/ncruces/go-sqlite3/driver"
)

// historyDBSchema is the current SQLite schema. events_pending serves the
// description queue and metrics; events_at serves range scans.
// source_revision and history_meta support the v2 sync API;
// occurrence_exact records whether `at` came from the live journal rather
// than an import.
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

// historyDBDSN builds the SQLite DSN: WAL, synchronous=FULL (COMMIT implies a
// WAL fsync), and a 5 s busy timeout. busy_timeout must come first: pragmas
// run in order, and journal_mode(wal) itself takes a lock, so a later timeout
// would make an open fail instead of wait.
func historyDBDSN(path string) string {
	return "file:" + path + "?_pragma=busy_timeout(5000)&_pragma=journal_mode(wal)&_pragma=synchronous(full)"
}

// historyAtLayout is the stored timestamp form: UTC with a fixed-width
// nanosecond fraction, so string comparison orders it (RFC3339Nano does not).
// servedHistoryAt converts back to RFC3339Nano for the wire.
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

// historyRetentionInterval schedules the periodic trim (30 days / 10k events).
const historyRetentionInterval = 24 * time.Hour

// historyDBSchemaVersion is stamped into PRAGMA user_version. A database with
// a newer version fails the constructor (downgrade protection).
const historyDBSchemaVersion = 4

// Failed-commit retry backoff for retained alert-class records.
const (
	historyRetryInitialBackoff = 250 * time.Millisecond
	historyRetryMaxBackoff     = 5 * time.Second
)

// Shutdown: the final drain retries with short backoff, then spills anything
// uncommitted to <db>.lost-alerts.jsonl (appended and fsynced).
const (
	historyShutdownRetries   = 3
	historyShutdownRetryBase = 100 * time.Millisecond
	// historyShutdownDeadline bounds the whole final drain; busy_timeout is
	// per statement, so without it the spill might never run.
	historyShutdownDeadline = 5 * time.Second
	// historyCommitAttemptTimeout bounds each commit attempt so stuck I/O
	// cannot wedge the writer; a timed-out attempt is treated as a failure.
	historyCommitAttemptTimeout = 30 * time.Second
)

// historyLostAlertsSuffix names the emergency spill file beside the database.
const historyLostAlertsSuffix = ".lost-alerts.jsonl"

// sqliteAppend is one queued record. seq is the admission order across the
// channel and the overflow, so same-id amendments fold in admission order.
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

	// mu guards accepting, seq, overflow, pending and metrics. It is held only
	// for O(1) operations, never across database I/O.
	mu        sync.Mutex
	accepting bool
	seq       uint64
	// overflow holds alert-class records admitted while the channel was full.
	// Bounded in practice by alert rarity; see history_alert_overflow.
	overflow []sqliteAppend
	// pending maps event_id → records enqueued but not yet past their commit
	// attempt, for read-your-writes. Acked records are excluded so an amendment
	// does not look applied before its 200.
	pending map[string][]sqliteAppend

	metrics *notifierMetrics

	// commitFn replaces writeBatch in tests. Set before run() starts.
	commitFn func(ctx context.Context, conn *sql.Conn, batch []sqliteAppend) error

	stop   chan struct{}
	done   chan struct{}
	stopMu sync.Once

	dropped atomic.Uint64
	// overflowLen mirrors len(overflow) for tests.
	overflowLen atomic.Int64
	// alertsInFlight counts admitted alert-class records until their commit
	// resolves (committed, returned to an acked caller, or spilled); records
	// held for retry stay counted. It backs history_alert_overflow.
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
	// Small fixed pool: the writer pins one connection and the rest serve
	// reads. Each connection is a separate SQLite instance, so the pool size
	// bounds memory.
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
	// Surface an existing emergency spill from a failed shutdown drain.
	if fi, err := os.Stat(dbPath + historyLostAlertsSuffix); err == nil {
		log.Warn("emergency alert spill from a previous shutdown exists — reconcile and remove it",
			"path", dbPath+historyLostAlertsSuffix, "bytes", fi.Size())
	}
	if jsonlPath != "" {
		if err := s.importLegacyJSONL(jsonlPath); err != nil {
			// Fail closed: serving an empty history would hide a botched import
			// while the JSONL file holds the only copy.
			_ = db.Close()
			return nil, fmt.Errorf("import legacy history: %w", err)
		}
	}
	if err := s.retain(context.Background(), nil, time.Now()); err != nil {
		// Retention failure is non-fatal; the daily trim retries.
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
		// Counted from admission so the gauge shows a backlog even while the
		// first transaction is blocked. Publish a fresh Load under mu.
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

// run drains the queue into one transaction per drain until Stop, then
// commits the final batch. It uses its own stop signal rather than the process
// context so it accepts amendments until main stops it after the pin workers.
// Daily retention trimming also runs here, keeping one writer.
//
// Alert-class records from a failed commit are retained, merged ahead of
// newer arrivals in seq order, and retried on the next arrival or a capped
// backoff timer.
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
	// runCtx is cancelled when Stop fires, aborting an in-flight commit
	// instead of letting it run out its 30 s bound. A batch whose attempt
	// fails after cancellation is handed intact to the final drain (see
	// commitBatch's deferOnCancel). This relies on the driver honoring
	// cancellation; the drain deadline and spill bound shutdown regardless.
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
			// Final drain: the admission barrier is up, so everything admitted
			// is in the channel, the overflow, or held. Retry with bounded
			// backoff, then spill what remains to the emergency JSONL sidecar.
			// The whole drain runs under a deadline because busy_timeout applies
			// per statement; the deadline also aborts an in-flight transaction
			// so the spill always runs.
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

// spillLostAlerts appends records that the shutdown drain could not commit to
// a JSONL file beside the database, fsyncing the file and its directory. The
// constructor warns on the next start. The spill shares the database's
// filesystem and can fail too; that loss is logged with the event IDs.
// Spilled or lost records leave the alert-backlog counter either way.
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

// collect gathers retained records, the channel, then the alert overflow, and
// sorts by seq so same-id amendments apply in admission order. The channel and
// overflow are taken under one hold of the admission mutex, so a batch never
// commits a seq while a lower one is still queued.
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

// commitBatch writes the batch in one transaction, then resolves the pending
// map and delivers acks. On failure the batch is partitioned:
//
//   - ack-bearing records (description PATCH) get the error; the caller
//     retries under the same event_id;
//   - ack-free alert-class records are returned for retry and stay pending;
//   - routine records are shed and counted.
//
// With deferOnCancel (run-loop paths), a failure after ctx is cancelled means
// shutdown raced the attempt, so the whole batch is returned untouched for
// the final drain. The drain passes false, making its partition final; spilled
// records are therefore always alert-class and ack-free.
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
	// Publish a fresh Load under the mutex enqueue uses, so a stale count
	// cannot overwrite a newer one.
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
		// On any begin failure fall back to the pool. A commit cancelled by
		// Stop can leave the pinned conn discarded or still inside the aborted
		// transaction; the pool's fresh connection waits out its lock.
	}
	return s.db.BeginTx(ctx, nil)
}

// applyHistoryRecord folds one record into both tables inside the caller's
// transaction: a journal INSERT plus an events INSERT or UPDATE using
// foldByID's overlay rule (later non-empty metadata wins; identity and `at`
// stay; updated_at only advances). The journal sequence is stamped as the
// source revision and the global high watermark.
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
// amendment's metadata. Forensics only; never read on a serving path.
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
	// Drop journal rows whose event row was trimmed (no-id rows map via
	// noid:<seq>).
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
// Call it only after every appending worker (e.g. the clip pinner) has
// finished, so the last batch includes their final amendments.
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

// storageStats reports bytes on disk (db plus -wal) and journal rows for
// /metrics. Retention caps folded events only; journal rows grow with
// amendments for as long as their event is retained, so these gauges are the
// monitor for that growth. Sampled by the metrics refresher, never on scrape.
// journalRows is -1 when the count fails.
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
