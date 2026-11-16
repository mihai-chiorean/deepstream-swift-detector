package main

import (
	"bufio"
	"context"
	"database/sql"
	"errors"
	"fmt"
	"net/http"
	"net/http/httptest"
	"os"
	"os/exec"
	"path/filepath"
	"strconv"
	"strings"
	"sync"
	"sync/atomic"
	"testing"
	"time"

	"github.com/mihai-chiorean/dwellfsm"
	"github.com/mihai-chiorean/edgelink/protocol"
)

// newSQLiteTestStore opens a store in a temp dir with the writer goroutine
// running. Cleanup stops the writer (final drain) and closes the pool.
func newSQLiteTestStore(t *testing.T) *sqliteEventStore {
	t.Helper()
	s := newSQLiteTestStoreStopped(t)
	go s.run()
	return s
}

// newSQLiteTestStoreStopped opens a store WITHOUT starting the writer, for
// tests that need records to stay queued. Cleanup closes the pool directly
// (Stop would block forever waiting on a writer that never ran) unless the
// test started run() itself, in which case Close is safe and idempotent.
func newSQLiteTestStoreStopped(t *testing.T) *sqliteEventStore {
	t.Helper()
	path := filepath.Join(t.TempDir(), "events.db")
	s, err := newSQLiteEventStore(path, "", testLogger())
	if err != nil {
		t.Fatalf("newSQLiteEventStore: %v", err)
	}
	t.Cleanup(func() {
		select {
		case <-s.done:
			// writer already exited (test called Stop/Close)
		default:
		}
		_ = s.db.Close()
	})
	return s
}

// waitSQLiteDrained waits until everything enqueued has been through its
// commit attempt: channel empty, overflow empty, pending map empty. Only valid
// for workloads of event_id-bearing, non-acknowledged records (the pending map
// tracks exactly those).
func waitSQLiteDrained(t *testing.T, s *sqliteEventStore) {
	t.Helper()
	deadline := time.Now().Add(2 * time.Second)
	for time.Now().Before(deadline) {
		s.mu.Lock()
		pending := len(s.pending)
		overflow := len(s.overflow)
		s.mu.Unlock()
		if len(s.ch) == 0 && overflow == 0 && pending == 0 {
			return
		}
		time.Sleep(5 * time.Millisecond)
	}
	t.Fatal("sqlite writer did not drain in time")
}

func sqliteCount(t *testing.T, s *sqliteEventStore, query string, args ...any) int {
	t.Helper()
	var n int
	if err := s.db.QueryRow(query, args...).Scan(&n); err != nil {
		t.Fatalf("count query %q: %v", query, err)
	}
	return n
}

// --- Stage 0 driver acceptance checks ---

func TestSQLiteHistory_DriverPragmas(t *testing.T) {
	s := newSQLiteTestStoreStopped(t)
	var journalMode string
	if err := s.db.QueryRow("PRAGMA journal_mode").Scan(&journalMode); err != nil {
		t.Fatalf("journal_mode: %v", err)
	}
	if journalMode != "wal" {
		t.Fatalf("journal_mode=%q, want wal", journalMode)
	}
	var synchronous int
	if err := s.db.QueryRow("PRAGMA synchronous").Scan(&synchronous); err != nil {
		t.Fatalf("synchronous: %v", err)
	}
	if synchronous != 2 { // 2 == FULL: COMMIT implies a WAL fsync (the PATCH ack contract)
		t.Fatalf("synchronous=%d, want 2 (FULL)", synchronous)
	}
	var busy int
	if err := s.db.QueryRow("PRAGMA busy_timeout").Scan(&busy); err != nil {
		t.Fatalf("busy_timeout: %v", err)
	}
	if busy != 5000 {
		t.Fatalf("busy_timeout=%d, want 5000", busy)
	}
}

func TestSQLiteHistory_PendingQueryUsesPartialIndex(t *testing.T) {
	s := newSQLiteTestStoreStopped(t)
	rows, err := s.db.Query("EXPLAIN QUERY PLAN "+pendingHistoryQuery, "")
	if err != nil {
		t.Fatalf("explain: %v", err)
	}
	defer rows.Close()
	var plan []string
	for rows.Next() {
		var id, parent, notused int
		var detail string
		if err := rows.Scan(&id, &parent, &notused, &detail); err != nil {
			t.Fatalf("scan plan: %v", err)
		}
		plan = append(plan, detail)
	}
	joined := strings.Join(plan, " | ")
	if !strings.Contains(joined, "events_pending") {
		t.Fatalf("pending query plan does not use the events_pending partial index: %s", joined)
	}
}

// TestSQLiteHistory_CrashRecoveryMidBatch simulates process death between
// BEGIN and COMMIT: a helper process commits one batch, opens a second
// transaction with rows applied but uncommitted, and is SIGKILLed. Reopening
// the database must recover cleanly with exactly the committed batch present.
func TestSQLiteHistory_CrashRecoveryMidBatch(t *testing.T) {
	dbPath := filepath.Join(t.TempDir(), "events.db")
	cmd := exec.Command(os.Args[0], "-test.run=TestSQLiteCrashHelperProcess$")
	cmd.Env = append(os.Environ(), "SQLITE_CRASH_HELPER=1", "SQLITE_CRASH_DB="+dbPath)
	stdout, err := cmd.StdoutPipe()
	if err != nil {
		t.Fatalf("stdout pipe: %v", err)
	}
	cmd.Stderr = os.Stderr
	if err := cmd.Start(); err != nil {
		t.Fatalf("start helper: %v", err)
	}
	sc := bufio.NewScanner(stdout)
	txOpen := false
	for sc.Scan() {
		line := sc.Text()
		if strings.Contains(line, "CRASH_HELPER_TX_OPEN") {
			txOpen = true
			break
		}
	}
	if !txOpen {
		_ = cmd.Process.Kill()
		_ = cmd.Wait()
		t.Fatal("helper never reported an open mid-batch transaction")
	}
	if err := cmd.Process.Kill(); err != nil {
		t.Fatalf("kill helper: %v", err)
	}
	_ = cmd.Wait() // exit status is the kill signal; ignored

	// Reopen: WAL recovery must yield exactly the committed batch, no
	// corruption.
	db, err := sql.Open("sqlite3", historyDBDSN(dbPath))
	if err != nil {
		t.Fatalf("reopen: %v", err)
	}
	defer db.Close()
	var integrity string
	if err := db.QueryRow("PRAGMA integrity_check").Scan(&integrity); err != nil {
		t.Fatalf("integrity_check: %v", err)
	}
	if integrity != "ok" {
		t.Fatalf("integrity_check=%q, want ok", integrity)
	}
	var events int
	if err := db.QueryRow("SELECT COUNT(*) FROM events").Scan(&events); err != nil {
		t.Fatalf("count events: %v", err)
	}
	if events != 3 {
		t.Fatalf("recovered %d events, want the 3 committed before the crash", events)
	}
	var uncommitted int
	if err := db.QueryRow("SELECT COUNT(*) FROM events WHERE event_id = 'crash-uncommitted'").Scan(&uncommitted); err != nil {
		t.Fatalf("count uncommitted: %v", err)
	}
	if uncommitted != 0 {
		t.Fatal("uncommitted mid-batch record survived the crash")
	}
}

// TestSQLiteCrashHelperProcess is the crash-drill child (see above). It only
// runs when re-executed with SQLITE_CRASH_HELPER=1.
func TestSQLiteCrashHelperProcess(t *testing.T) {
	if os.Getenv("SQLITE_CRASH_HELPER") != "1" {
		t.Skip("crash-recovery helper process; not a standalone test")
	}
	dbPath := os.Getenv("SQLITE_CRASH_DB")
	db, err := sql.Open("sqlite3", historyDBDSN(dbPath))
	if err != nil {
		t.Fatalf("open: %v", err)
	}
	if _, err := db.Exec(historyDBSchema); err != nil {
		t.Fatalf("schema: %v", err)
	}
	if _, err := db.Exec(`INSERT INTO history_meta(id, source_high_watermark, retention_generation) VALUES(1, 0, 1)`); err != nil {
		t.Fatalf("history metadata: %v", err)
	}
	now := time.Now().UTC()
	record := func(id string, i int) protocol.EventJSON {
		return protocol.EventJSON{
			EventID: id, Kind: protocol.KindPresent, StreamID: "driveway/person",
			At:       now.Add(time.Duration(i) * time.Second).Format(time.RFC3339Nano),
			Metadata: map[string]string{"alert": alertPersonAtBike},
		}
	}
	tx, err := db.Begin()
	if err != nil {
		t.Fatalf("begin batch 1: %v", err)
	}
	for i := 0; i < 3; i++ {
		if err := applyHistoryRecord(tx, record("crash-committed-"+strconv.Itoa(i), i)); err != nil {
			t.Fatalf("apply committed record: %v", err)
		}
	}
	if err := tx.Commit(); err != nil {
		t.Fatalf("commit batch 1: %v", err)
	}
	fmt.Println("CRASH_HELPER_COMMITTED")

	tx2, err := db.Begin()
	if err != nil {
		t.Fatalf("begin batch 2: %v", err)
	}
	if err := applyHistoryRecord(tx2, record("crash-uncommitted", 10)); err != nil {
		t.Fatalf("apply uncommitted record: %v", err)
	}
	fmt.Println("CRASH_HELPER_TX_OPEN")
	os.Stdout.Sync()
	time.Sleep(30 * time.Second) // parent SIGKILLs us mid-batch
	_ = tx2.Rollback()           // unreachable; silences the linter
}

// --- admission policy: no-shed for alert class, shed-and-count for routine ---

func TestSQLiteHistory_AlertNeverShedRoutineShedAndCounted(t *testing.T) {
	s := newSQLiteTestStoreStopped(t)
	metrics := &notifierMetrics{}
	s.setMetrics(metrics)
	now := time.Now().UTC()

	// Saturate the bounded channel with routine records (writer not running).
	for i := 0; i < historyWriteBuffer; i++ {
		ok := s.appendJSON(protocol.EventJSON{
			EventID: "routine-" + strconv.Itoa(i), Kind: protocol.KindPresent,
			At: now.Add(time.Duration(i) * time.Millisecond).Format(time.RFC3339Nano),
		})
		if !ok {
			t.Fatalf("routine filler %d unexpectedly rejected", i)
		}
	}

	// A routine record on a full channel keeps the documented shed-and-count
	// contract.
	if err := s.enqueue(protocol.EventJSON{EventID: "routine-shed", Kind: protocol.KindPresent,
		At: now.Format(time.RFC3339Nano)}, nil); !errors.Is(err, errHistoryQueueFull) {
		t.Fatalf("routine on full channel err=%v, want errHistoryQueueFull", err)
	}
	if got := s.dropped.Load(); got != 1 {
		t.Fatalf("dropped=%d, want 1", got)
	}

	// An alert-class record is NEVER shed: it must land in the overflow.
	alert := protocol.EventJSON{
		EventID: "bike-gone-durable", Kind: protocol.KindGone, StreamID: "driveway/bike",
		At:       now.Format(time.RFC3339Nano),
		Metadata: map[string]string{clipMetaT1: now.Format(time.RFC3339)},
	}
	if !s.appendJSON(alert) {
		t.Fatal("alert-class record was shed on a full channel")
	}
	if got := s.overflowLen.Load(); got != 1 {
		t.Fatalf("overflow length=%d, want 1", got)
	}
	if got := metrics.historyAlertOverflow.Load(); got != 1 {
		t.Fatalf("history_alert_overflow gauge=%d, want 1", got)
	}

	// Start the writer: channel drains first, then the overflow, one
	// transaction per drain; everything admitted must be committed.
	go s.run()
	waitSQLiteDrained(t, s)
	s.Stop()

	if got := sqliteCount(t, s, `SELECT COUNT(*) FROM events`); got != historyWriteBuffer+1 {
		t.Fatalf("committed %d events, want %d (all admitted, none extra)", got, historyWriteBuffer+1)
	}
	if got := sqliteCount(t, s, `SELECT COUNT(*) FROM events WHERE event_id = 'bike-gone-durable'`); got != 1 {
		t.Fatal("alert-class overflow record did not reach the database")
	}
	if got := sqliteCount(t, s, `SELECT COUNT(*) FROM events WHERE event_id = 'routine-shed'`); got != 0 {
		t.Fatal("shed routine record unexpectedly persisted")
	}
	if got := metrics.historyAlertOverflow.Load(); got != 0 {
		t.Fatalf("overflow gauge=%d after drain, want 0", got)
	}
	_, _, dropped := s.queueMetrics()
	if dropped != 1 {
		t.Fatalf("queueMetrics dropped=%d, want 1", dropped)
	}
}

// TestSQLiteHistory_OverflowPreservesAdmissionOrderPerEvent proves two
// same-id amendments overlay in admission order even when one travels through
// the overflow while the other re-enters the drained channel.
func TestSQLiteHistory_OverflowPreservesAdmissionOrderPerEvent(t *testing.T) {
	s := newSQLiteTestStoreStopped(t)
	now := time.Now().UTC()
	orig := protocol.EventJSON{
		EventID: "ordered", Kind: protocol.KindPresent,
		At:       now.Format(time.RFC3339Nano),
		Metadata: map[string]string{"alert": alertPersonAtBike, "k": "first"},
	}
	if !s.appendJSON(orig) {
		t.Fatal("original rejected")
	}
	// Fill the remaining channel slots.
	for i := 0; i < historyWriteBuffer-1; i++ {
		s.appendJSON(protocol.EventJSON{EventID: "filler-" + strconv.Itoa(i), Kind: protocol.KindPresent,
			At: now.Format(time.RFC3339Nano)})
	}
	// First amendment overflows (channel full, alert-class by inheritance).
	amendA := protocol.EventJSON{EventID: "ordered", Kind: protocol.KindPresent,
		At:       now.Add(time.Second).Format(time.RFC3339Nano),
		Metadata: map[string]string{"alert": alertPersonAtBike, "k": "second"}}
	if !s.appendJSON(amendA) {
		t.Fatal("first amendment rejected")
	}
	// Drain one slot by hand so the NEXT admission takes the channel while the
	// earlier amendment still sits in the overflow — the order inversion the
	// writer must repair by seq.
	item := <-s.ch
	amendB := protocol.EventJSON{EventID: "ordered", Kind: protocol.KindPresent,
		At:       now.Add(2 * time.Second).Format(time.RFC3339Nano),
		Metadata: map[string]string{"alert": alertPersonAtBike, "k": "third"}}
	if !s.appendJSON(amendB) {
		t.Fatal("second amendment rejected")
	}
	// Put the hand-drained item through the writer path too: re-queue is not
	// possible (order), so commit it first exactly as the writer would have.
	tx, err := s.db.Begin()
	if err != nil {
		t.Fatalf("begin: %v", err)
	}
	if err := applyHistoryRecord(tx, item.event); err != nil {
		t.Fatalf("apply hand-drained: %v", err)
	}
	if err := tx.Commit(); err != nil {
		t.Fatalf("commit hand-drained: %v", err)
	}
	s.mu.Lock() // drop its pending entry as commitBatch would
	entries := s.pending[item.event.EventID]
	for i, e := range entries {
		if e.seq == item.seq {
			entries = append(entries[:i], entries[i+1:]...)
			break
		}
	}
	if len(entries) == 0 {
		delete(s.pending, item.event.EventID)
	} else {
		s.pending[item.event.EventID] = entries
	}
	s.mu.Unlock()

	go s.run()
	waitSQLiteDrained(t, s)
	s.Stop()

	got, ok := s.newestRecord("ordered")
	if !ok {
		t.Fatal("ordered event missing")
	}
	if got.Metadata["k"] != "third" {
		t.Fatalf("metadata overlay k=%q, want %q (admission order violated across overflow)", got.Metadata["k"], "third")
	}
}

// --- pending map: read-your-writes for the enqueue→commit window ---

func TestSQLiteHistory_PendingMapReadYourWrites(t *testing.T) {
	s := newSQLiteTestStoreStopped(t)
	now := time.Now().UTC()
	orig := protocol.EventJSON{
		EventID: "queued-1", Kind: protocol.KindPresent, StreamID: personStreamID.String(),
		At:       now.Format(time.RFC3339Nano),
		Metadata: map[string]string{"alert": alertTamper},
	}
	// Writer not running: the record lives only in the pending map.
	if !s.appendJSON(orig) {
		t.Fatal("append rejected")
	}
	ev, ok := s.newestRecord("queued-1")
	if !ok {
		t.Fatal("newestRecord did not see the queued-but-uncommitted record (404 race)")
	}
	if ev.Metadata["alert"] != alertTamper {
		t.Fatalf("queued record metadata wrong: %v", ev.Metadata)
	}
	// A queued amendment folds onto the queued original with the
	// non-empty-keys-win overlay.
	s.appendJSON(protocol.EventJSON{EventID: "queued-1", Kind: protocol.KindPresent,
		At:       now.Add(time.Second).Format(time.RFC3339Nano),
		Metadata: map[string]string{clipMetaPinned: "true", "alert": ""}})
	ev, ok = s.newestRecord("queued-1")
	if !ok || ev.Metadata[clipMetaPinned] != "true" || ev.Metadata["alert"] != alertTamper {
		t.Fatalf("queued fold wrong: ok=%v metadata=%v", ok, ev.Metadata)
	}

	// After commit the same fold must come from the database and the map must
	// be empty.
	go s.run()
	waitSQLiteDrained(t, s)
	s.mu.Lock()
	pendingLen := len(s.pending)
	s.mu.Unlock()
	if pendingLen != 0 {
		t.Fatalf("pending map holds %d entries after commit, want 0", pendingLen)
	}
	ev, ok = s.newestRecord("queued-1")
	if !ok || ev.Metadata[clipMetaPinned] != "true" || ev.Metadata["alert"] != alertTamper {
		t.Fatalf("committed fold wrong: ok=%v metadata=%v", ok, ev.Metadata)
	}
	if ev.At != orig.At {
		t.Fatalf("folded At=%q, want original %q (amendments must not advance at)", ev.At, orig.At)
	}
	s.Stop()
}

// TestSQLiteHistory_ConcurrentAppendsRaceClean mirrors the JSONL recent-mirror
// race test: concurrent appends and PK lookups with a running writer must be
// race-free and every id findable throughout.
func TestSQLiteHistory_ConcurrentAppendsRaceClean(t *testing.T) {
	s := newSQLiteTestStore(t)
	const n = 200
	now := time.Now().UTC()
	var wg sync.WaitGroup
	for i := 0; i < n; i++ {
		wg.Add(1)
		go func(i int) {
			defer wg.Done()
			s.Append(dwellfsm.Event{
				At:       now.Add(time.Duration(i) * time.Millisecond),
				StreamID: personStreamID,
				Kind:     dwellfsm.EventPresent,
				EventID:  "evt-" + strconv.Itoa(i),
				Metadata: map[string]string{"alert": alertTamper},
			})
		}(i)
		if i%10 == 0 {
			wg.Add(1)
			go func() { defer wg.Done(); _, _ = s.newestRecord("evt-0") }()
		}
	}
	wg.Wait()
	for i := 0; i < n; i++ {
		if _, ok := s.newestRecord("evt-" + strconv.Itoa(i)); !ok {
			t.Fatalf("evt-%d not found after concurrent appends", i)
		}
	}
	s.Stop()
}

// --- ordering fix: a late amendment does not reorder history ---

func TestSQLiteHistory_LateAmendmentDoesNotReorderHistory(t *testing.T) {
	s := newSQLiteTestStore(t)
	base := time.Date(2026, 8, 20, 12, 0, 0, 0, time.UTC)
	older := protocol.EventJSON{
		EventID: "older-alert", Kind: protocol.KindGone, StreamID: bikeStreamID.String(),
		At:       base.Format(time.RFC3339Nano),
		Metadata: map[string]string{clipMetaT1: base.Format(time.RFC3339)},
	}
	newer := protocol.EventJSON{
		EventID: "newer-routine", Kind: protocol.KindPresent, StreamID: bikeStreamID.String(),
		At:       base.Add(10 * time.Minute).Format(time.RFC3339Nano),
		Metadata: map[string]string{},
	}
	s.appendJSON(older)
	s.appendJSON(newer)
	// The description lands 20 minutes late — the exact defect-5 scenario.
	s.appendJSON(protocol.EventJSON{EventID: "older-alert", Kind: protocol.KindGone,
		At:       base.Add(30 * time.Minute).Format(time.RFC3339Nano),
		Metadata: map[string]string{descMetaText: "a late description"}})
	waitSQLiteDrained(t, s)

	events := serveHistoryJSON(t, s, "/api/events/history?since="+base.Add(-time.Hour).Format(time.RFC3339))
	if len(events) != 2 {
		t.Fatalf("history has %d events, want 2", len(events))
	}
	if events[0].EventID != "newer-routine" || events[1].EventID != "older-alert" {
		t.Fatalf("late amendment reordered history: [%s, %s]", events[0].EventID, events[1].EventID)
	}
	if events[1].At != older.At {
		t.Fatalf("amended event At=%q, want original %q", events[1].At, older.At)
	}
	if events[1].Metadata[descMetaText] != "a late description" {
		t.Fatal("amendment metadata lost from the folded row")
	}
	// updated_at advances so "latest activity" stays available to the UI.
	var updatedAt string
	if err := s.db.QueryRow(`SELECT updated_at FROM events WHERE event_id = 'older-alert'`).Scan(&updatedAt); err != nil {
		t.Fatalf("updated_at: %v", err)
	}
	if want := normalizeHistoryAt(base.Add(30 * time.Minute).Format(time.RFC3339Nano)); updatedAt != want {
		t.Fatalf("updated_at=%q, want %q", updatedAt, want)
	}
	s.Stop()
}

// --- retention ---

func TestSQLiteHistory_RetentionTrimsByAgeAndCount(t *testing.T) {
	s := newSQLiteTestStore(t)
	now := time.Now().UTC()
	// One ancient record (beyond maxAge), one no-id ancient record, and four
	// recent ones; count cap of 3 must additionally trim the oldest recent.
	s.appendJSON(protocol.EventJSON{EventID: "ancient", Kind: protocol.KindGone,
		At: now.Add(-40 * 24 * time.Hour).Format(time.RFC3339Nano)})
	s.appendJSON(protocol.EventJSON{Kind: protocol.KindGone, // legacy no-id
		At: now.Add(-39 * 24 * time.Hour).Format(time.RFC3339Nano)})
	for i := 0; i < 4; i++ {
		s.appendJSON(protocol.EventJSON{EventID: "recent-" + strconv.Itoa(i), Kind: protocol.KindPresent,
			At: now.Add(time.Duration(i-4) * time.Hour).Format(time.RFC3339Nano)})
	}
	// An amendment on a survivor so its journal rows must survive too.
	s.appendJSON(protocol.EventJSON{EventID: "recent-3", Kind: protocol.KindPresent,
		At: now.Format(time.RFC3339Nano), Metadata: map[string]string{clipMetaPinned: "true"}})
	waitSQLiteDrained(t, s)
	s.Stop()

	if err := s.retainPolicy(context.Background(), nil, now, 30*24*time.Hour, 3); err != nil {
		t.Fatalf("retain: %v", err)
	}
	if got := sqliteCount(t, s, `SELECT COUNT(*) FROM events`); got != 3 {
		t.Fatalf("events after retention=%d, want 3", got)
	}
	for _, gone := range []string{"ancient", "recent-0"} {
		if got := sqliteCount(t, s, `SELECT COUNT(*) FROM events WHERE event_id = ?`, gone); got != 0 {
			t.Fatalf("%s should have been trimmed", gone)
		}
	}
	if got := sqliteCount(t, s, `SELECT COUNT(*) FROM events WHERE event_id LIKE 'noid:%'`); got != 0 {
		t.Fatal("ancient no-id record should have been trimmed")
	}
	// Journal follows the fold: survivors keep their rows (original+amendment),
	// trimmed events lose theirs, including the no-id journal row.
	if got := sqliteCount(t, s, `SELECT COUNT(*) FROM amendments WHERE event_id = 'recent-3'`); got != 2 {
		t.Fatalf("survivor journal rows=%d, want 2", got)
	}
	if got := sqliteCount(t, s, `SELECT COUNT(*) FROM amendments WHERE event_id IN ('ancient','recent-0') OR event_id = ''`); got != 0 {
		t.Fatalf("trimmed events left %d journal rows", got)
	}
}

// --- shutdown contract (mirrors the JSONL store's tests) ---

func TestSQLiteHistory_StopDrainsFinalAppend(t *testing.T) {
	s := newSQLiteTestStore(t)
	amendID := "b#gone#pinned-amendment"
	s.Append(dwellfsm.Event{
		At:       time.Now().UTC(),
		Kind:     dwellfsm.EventGone,
		StreamID: bikeStreamID,
		EventID:  amendID,
		Metadata: map[string]string{"clip.pinned": "true"},
	})
	s.Stop() // final drain = commit the last batch
	if got := sqliteCount(t, s, `SELECT COUNT(*) FROM events WHERE event_id = ?`, amendID); got != 1 {
		t.Fatal("shutdown amendment lost: Stop did not commit it")
	}
}

func TestSQLiteHistory_StopRejectsLateAppendsAndDrainsAccepted(t *testing.T) {
	s := newSQLiteTestStore(t)
	accepted := make(chan string, 201)
	first := protocol.EventJSON{EventID: "accepted-before-stop", At: time.Now().UTC().Format(time.RFC3339Nano)}
	if !s.appendJSON(first) {
		t.Fatal("initial append unexpectedly rejected")
	}
	accepted <- first.EventID

	start := make(chan struct{})
	var appenders sync.WaitGroup
	for i := 0; i < 200; i++ {
		appenders.Add(1)
		go func(i int) {
			defer appenders.Done()
			<-start
			id := fmt.Sprintf("racing-%d", i)
			if s.appendJSON(protocol.EventJSON{EventID: id, At: time.Now().UTC().Format(time.RFC3339Nano)}) {
				accepted <- id
			}
		}(i)
	}
	stopDone := make(chan struct{})
	go func() {
		<-start
		s.Stop()
		close(stopDone)
	}()
	close(start)
	appenders.Wait()
	<-stopDone
	close(accepted)

	if s.appendJSON(protocol.EventJSON{EventID: "late"}) {
		t.Fatal("append after Stop was admitted")
	}
	ctx, cancel := context.WithTimeout(context.Background(), time.Second)
	defer cancel()
	if err := s.appendJSONDurable(ctx, protocol.EventJSON{EventID: "late-durable"}); !errors.Is(err, errHistoryStopped) {
		t.Fatalf("durable append after Stop error=%v, want errHistoryStopped", err)
	}

	for id := range accepted {
		if got := sqliteCount(t, s, `SELECT COUNT(*) FROM events WHERE event_id = ?`, id); got != 1 {
			t.Fatalf("accepted append %q was not drained", id)
		}
	}
}

// TestSQLiteHistory_ShutdownOrdering_PinnerBeforeStore reproduces main's
// pinner-before-store ordering (FINDING #4) against the SQLite backend: a pin
// worker's amendment queued during the drain window must be committed by
// Stop's final batch.
func TestSQLiteHistory_ShutdownOrdering_PinnerBeforeStore(t *testing.T) {
	store := newSQLiteTestStore(t)
	fake := newFakeMediamtx(buildMvhdMP4(30, 1000))
	p, dir := newTestPinner(t, fake, store)

	ev := testEvent()
	p.Pin(ev, time.Now(), 30*time.Second, false)
	waitForFile(t, dir)

	p.Stop()
	store.Stop()

	amended, ok := store.newestRecord(ev.EventID)
	if !ok || amended.Metadata[clipMetaPinned] != "true" {
		t.Fatalf("pinned-clip amendment lost at shutdown: ok=%v metadata=%v", ok, amended.Metadata)
	}
}

// --- ack semantics under a stalled writer ---

// TestSQLiteHistory_DurableAppendTimesOutRetryably: an alert-class amendment
// admitted through the overflow while the writer is stalled must fail the 2 s
// durability window with the caller's context error — retryable, never a
// false success — and must still commit once the writer drains.
func TestSQLiteHistory_DurableAppendTimesOutRetryably(t *testing.T) {
	s := newSQLiteTestStoreStopped(t)
	now := time.Now().UTC()
	amend := protocol.EventJSON{
		EventID: "stalled", Kind: protocol.KindPresent,
		At:       now.Format(time.RFC3339Nano),
		Metadata: map[string]string{"alert": alertPersonAtBike},
	}
	ctx, cancel := context.WithTimeout(context.Background(), 50*time.Millisecond)
	defer cancel()
	if err := s.appendJSONDurable(ctx, amend); !errors.Is(err, context.DeadlineExceeded) {
		t.Fatalf("stalled durable append err=%v, want context deadline", err)
	}
	// The record was admitted (channel had room); once the writer runs the
	// commit lands and a retry of the same event_id stays idempotent.
	go s.run()
	s.Stop()
	if got := sqliteCount(t, s, `SELECT COUNT(*) FROM events WHERE event_id = 'stalled'`); got != 1 {
		t.Fatal("timed-out durable append never committed")
	}
}

// --- PATCH ack durability + retry idempotence ---

// TestSQLiteHistory_PatchAckDurableBeforeResponse proves the 2 s ack contract
// under synchronous=FULL: by the time the PATCH handler answers 200, the
// amendment transaction is COMMITTED and visible to an entirely separate
// database handle. A retry with the same event_id journals a second amendment
// and idempotently re-folds.
func TestSQLiteHistory_PatchAckDurableBeforeResponse(t *testing.T) {
	s := newSQLiteTestStore(t)
	metrics := &notifierMetrics{}
	s.setMetrics(metrics)
	now := time.Now().UTC()
	s.appendJSON(protocol.EventJSON{
		EventID: "evt-durable", Kind: protocol.KindPresent, StreamID: personStreamID.String(),
		Metadata: map[string]string{"alert": alertTamper}, At: now.Add(-time.Minute).Format(time.RFC3339Nano),
	})
	waitSQLiteDrained(t, s)

	srv := patchServer(t, s, nil)
	// A completely independent handle: what it sees is on disk, not in a cache
	// shared with the store.
	other, err := sql.Open("sqlite3", historyDBDSN(s.path))
	if err != nil {
		t.Fatalf("second handle: %v", err)
	}
	defer other.Close()

	patch := func(text string) {
		t.Helper()
		resp, _ := doPatch(t, srv, "evt-durable", `{"description":"`+text+`","model":"m"}`)
		if resp.StatusCode != 200 {
			t.Fatalf("PATCH status=%d, want 200", resp.StatusCode)
		}
		var described int
		var desc string
		if err := other.QueryRow(
			`SELECT described, json_extract(metadata, '$.description') FROM events WHERE event_id = 'evt-durable'`,
		).Scan(&described, &desc); err != nil {
			t.Fatalf("second-handle read: %v", err)
		}
		if described != 1 || desc != text {
			t.Fatalf("200 answered before the amendment was durable: described=%d desc=%q want %q", described, desc, text)
		}
	}
	patch("first answer")
	patch("corrected answer")

	var amendments int
	if err := other.QueryRow(`SELECT COUNT(*) FROM amendments WHERE event_id = 'evt-durable'`).Scan(&amendments); err != nil {
		t.Fatalf("journal count: %v", err)
	}
	if amendments != 3 { // original + two description amendments
		t.Fatalf("journal rows=%d, want 3 (original + both PATCHes)", amendments)
	}
	if got := metrics.descriptionSuccess.Load(); got != 1 {
		t.Fatalf("success outcomes=%d, want 1", got)
	}
	if got := metrics.descriptionRetry.Load(); got != 1 {
		t.Fatalf("retry outcomes=%d, want 1", got)
	}
	// Only description-tagged journal rows beyond the original.
	if got := sqliteCount(t, s, `SELECT COUNT(*) FROM amendments WHERE event_id = 'evt-durable' AND source = ?`, amendSourceDescription); got != 2 {
		t.Fatalf("description-tagged journal rows=%d, want 2", got)
	}
	s.Stop()
}

// --- metrics exposition through the backend seam ---

func TestSQLiteHistory_MetricsExposition(t *testing.T) {
	s := newSQLiteTestStoreStopped(t)
	metrics := &notifierMetrics{}
	s.setMetrics(metrics)
	metrics.historyAlertOverflow.Store(2)
	metrics.historyDBWriteErrors.Store(3)
	metrics.historyDBReadErrors.Store(4)
	s.dropped.Store(5)
	s.appendJSON(protocol.EventJSON{EventID: "queued", At: time.Now().UTC().Format(time.RFC3339Nano)})

	rec := httptestNewMetricsRecorder(t, metrics, s)
	for _, want := range []string{
		"sev_notifier_history_queue_depth 1",
		"sev_notifier_history_queue_capacity 256",
		"sev_notifier_history_dropped_total 5",
		"sev_notifier_history_alert_overflow 2",
		`sev_notifier_history_db_errors_total{op="write"} 3`,
		`sev_notifier_history_db_errors_total{op="read"} 4`,
	} {
		if !strings.Contains(rec, want) {
			t.Errorf("metrics body missing %q", want)
		}
	}
}

// --- helpers shared with the equivalence tests ---

func httpTestNewRecorderBody(t *testing.T, h func(w http.ResponseWriter, r *http.Request), target string) string {
	t.Helper()
	rec := httptest.NewRecorder()
	h(rec, httptest.NewRequest(http.MethodGet, target, nil))
	return rec.Body.String()
}

func httptestNewMetricsRecorder(t *testing.T, metrics *notifierMetrics, store historyStore) string {
	t.Helper()
	return httpTestNewRecorderBody(t, metricsHandler(metrics, store, nil, nil), "/metrics")
}

func serveHistoryJSON(t *testing.T, s historyStore, target string) []protocol.EventJSON {
	t.Helper()
	rec := doServeHistory(t, s, target)
	if rec.Code != 200 {
		t.Fatalf("GET %s status=%d body=%s", target, rec.Code, rec.Body.String())
	}
	var got []protocol.EventJSON
	if err := jsonUnmarshal(rec.Body.Bytes(), &got); err != nil {
		t.Fatalf("unmarshal history: %v", err)
	}
	return got
}

// --- timestamp normalization ---

func TestNormalizeHistoryAt_RoundTripsAndOrders(t *testing.T) {
	// A UTC RFC3339Nano timestamp round-trips byte-for-byte through
	// store-then-serve.
	for _, at := range []string{
		"2026-07-21T12:00:00Z",
		"2026-07-21T12:00:00.5Z",
		"2026-07-21T12:00:00.123456789Z",
	} {
		if got := servedHistoryAt(normalizeHistoryAt(at)); got != at {
			t.Fatalf("round trip %q -> %q", at, got)
		}
	}
	// The lexical trap RFC3339Nano has ("…00Z" > "…00.5Z" as strings) is gone
	// in the stored form.
	earlier := normalizeHistoryAt("2026-07-21T12:00:00Z")
	later := normalizeHistoryAt("2026-07-21T12:00:00.5Z")
	if !(earlier < later) {
		t.Fatalf("stored form not lexically ordered: %q vs %q", earlier, later)
	}
	// Offsets normalize to the same instant in UTC.
	if got := normalizeHistoryAt("2026-07-21T14:00:00+02:00"); got != normalizeHistoryAt("2026-07-21T12:00:00Z") {
		t.Fatalf("offset normalization: %q", got)
	}
	// Unparseable input passes through unchanged (stored raw, served raw).
	if got := normalizeHistoryAt("garbage"); got != "garbage" {
		t.Fatalf("unparseable normalize: %q", got)
	}
	if got := servedHistoryAt("garbage"); got != "garbage" {
		t.Fatalf("unparseable serve: %q", got)
	}
}

func TestResolveHistoryBackend_UnknownFallsBackToJSONL(t *testing.T) {
	cases := map[string]string{
		"":       historyBackendJSONL,
		"jsonl":  historyBackendJSONL,
		"sqlite": historyBackendSQLite,
		"SQLITE": historyBackendJSONL, // exact match only; typos stay on the proven default
		"bolt":   historyBackendJSONL,
	}
	for in, want := range cases {
		if got := resolveHistoryBackend(in); got != want {
			t.Fatalf("resolveHistoryBackend(%q)=%q, want %q", in, got, want)
		}
	}
}

// --- review follow-ups (#179): failed-commit retention, cross-batch ordering,
// --- false-404 window, clip-pin classification, schema version, footprint ---

// TestSQLiteHistory_FailedCommitRetainsAlertsAndRetries proves the no-shed
// guarantee covers transient commit failures: a failed transaction sheds
// routine records (documented contract), fails PATCH acks retryably, and
// RETAINS alert-class records for capped-backoff retry — committed once the
// database recovers, and visible via the pending map throughout.
func TestSQLiteHistory_FailedCommitRetainsAlertsAndRetries(t *testing.T) {
	s := newSQLiteTestStoreStopped(t)
	metrics := &notifierMetrics{}
	s.setMetrics(metrics)
	now := time.Now().UTC()

	var failures atomic.Int32
	failures.Store(2) // first two commit attempts fail, then the real writer runs
	s.commitFn = func(ctx context.Context, conn *sql.Conn, batch []sqliteAppend) error {
		if failures.Add(-1) >= 0 {
			return errors.New("injected commit failure")
		}
		return s.writeBatch(ctx, conn, batch)
	}

	alert := protocol.EventJSON{
		EventID: "alert-retained", Kind: protocol.KindPresent,
		At:       now.Format(time.RFC3339Nano),
		Metadata: map[string]string{"alert": alertPersonAtBike},
	}
	routine := protocol.EventJSON{
		EventID: "routine-in-failed-batch", Kind: protocol.KindPresent,
		At: now.Format(time.RFC3339Nano),
	}
	if !s.appendJSON(alert) || !s.appendJSON(routine) {
		t.Fatal("admission rejected")
	}

	ackErr := make(chan error, 1)
	go func() {
		ctx, cancel := context.WithTimeout(context.Background(), 2*time.Second)
		defer cancel()
		ackErr <- s.appendJSONDurable(ctx, protocol.EventJSON{
			EventID: "acked-amendment", Kind: protocol.KindPresent,
			At:       now.Format(time.RFC3339Nano),
			Metadata: map[string]string{descMetaText: "desc"},
		})
	}()

	go s.run()

	// The PATCH ack must surface the first failure retryably, not hang.
	select {
	case err := <-ackErr:
		if err == nil {
			t.Fatal("durable append reported success from a failed commit")
		}
	case <-time.After(2 * time.Second):
		t.Fatal("durable append did not resolve on commit failure")
	}

	// While commits fail, the retained alert must stay readable (in-flight).
	if _, ok := s.newestRecord("alert-retained"); !ok {
		t.Fatal("retained alert invisible during the failure window")
	}

	// After the injected failures pass, the alert must be committed by retry.
	deadline := time.Now().Add(5 * time.Second)
	for time.Now().Before(deadline) {
		if sqliteCount(t, s, `SELECT COUNT(*) FROM events WHERE event_id = 'alert-retained'`) == 1 {
			break
		}
		time.Sleep(20 * time.Millisecond)
	}
	if got := sqliteCount(t, s, `SELECT COUNT(*) FROM events WHERE event_id = 'alert-retained'`); got != 1 {
		t.Fatal("alert record lost to a transient commit failure")
	}
	if got := sqliteCount(t, s, `SELECT COUNT(*) FROM events WHERE event_id = 'routine-in-failed-batch'`); got != 0 {
		t.Fatal("routine record from failed batch unexpectedly persisted")
	}
	if got := s.dropped.Load(); got == 0 {
		t.Fatal("routine record in failed batch was not counted as shed")
	}
	if got := metrics.historyDBWriteErrors.Load(); got != 2 {
		t.Fatalf("historyDBWriteErrors=%d, want 2", got)
	}
	s.Stop()
}

// TestSQLiteHistory_CrossBatchOrderingUnderConcurrentAdmission stresses the
// atomic queue snapshot: across every committed batch, all seqs in batch N
// must precede all seqs in batch N+1 — the invariant that keeps same-id folds
// applying in admission order across transaction boundaries.
func TestSQLiteHistory_CrossBatchOrderingUnderConcurrentAdmission(t *testing.T) {
	s := newSQLiteTestStoreStopped(t)
	var (
		batchMu sync.Mutex
		ranges  [][2]uint64 // min, max seq per committed batch
	)
	s.commitFn = func(ctx context.Context, conn *sql.Conn, batch []sqliteAppend) error {
		lo, hi := batch[0].seq, batch[0].seq
		for _, item := range batch {
			if item.seq < lo {
				lo = item.seq
			}
			if item.seq > hi {
				hi = item.seq
			}
		}
		batchMu.Lock()
		ranges = append(ranges, [2]uint64{lo, hi})
		batchMu.Unlock()
		return s.writeBatch(ctx, conn, batch)
	}
	go s.run()

	now := time.Now().UTC().Format(time.RFC3339Nano)
	var wg sync.WaitGroup
	for g := 0; g < 4; g++ {
		wg.Add(1)
		go func(g int) {
			defer wg.Done()
			for i := 0; i < 250; i++ {
				md := map[string]string(nil)
				if i%3 == 0 { // alert-class: overflow path under pressure
					md = map[string]string{"alert": alertPersonAtBike}
				}
				s.appendJSON(protocol.EventJSON{
					EventID: fmt.Sprintf("ord-%d-%d", g, i), Kind: protocol.KindPresent,
					At: now, Metadata: md,
				})
			}
		}(g)
	}
	wg.Wait()
	waitSQLiteDrained(t, s)
	s.Stop()

	batchMu.Lock()
	defer batchMu.Unlock()
	if len(ranges) < 2 {
		t.Skipf("only %d batches observed; ordering property vacuous", len(ranges))
	}
	for i := 1; i < len(ranges); i++ {
		if ranges[i][0] <= ranges[i-1][1] {
			t.Fatalf("batch %d range [%d,%d] overlaps batch %d range [%d,%d]: a newer batch committed a seq not after every earlier one",
				i, ranges[i][0], ranges[i][1], i-1, ranges[i-1][0], ranges[i-1][1])
		}
	}
}

// TestSQLiteHistory_NewestRecordNeverFalse404InFlight hammers the
// commit-boundary window: once appendJSON returns, newestRecord for that id
// must succeed no matter where the writer is in its commit/pending-removal
// sequence (pending-first read ordering).
func TestSQLiteHistory_NewestRecordNeverFalse404InFlight(t *testing.T) {
	s := newSQLiteTestStore(t)
	now := time.Now().UTC().Format(time.RFC3339Nano)
	for i := 0; i < 300; i++ {
		id := "flight-" + strconv.Itoa(i)
		if !s.appendJSON(protocol.EventJSON{EventID: id, Kind: protocol.KindPresent, At: now}) {
			continue // channel momentarily full: shed routine, skip
		}
		if _, ok := s.newestRecord(id); !ok {
			t.Fatalf("false 404 for admitted record %s", id)
		}
	}
	s.Stop()
}

// TestClipPinAmendmentInheritsAlertClass proves the pin amendment for a
// person/interaction alert carries the original's alert marker and therefore
// takes the no-shed overflow, not the routine shed path, under pressure.
func TestClipPinAmendmentInheritsAlertClass(t *testing.T) {
	s := newSQLiteTestStoreStopped(t)
	now := time.Now().UTC()
	// Saturate the channel so admission pressure is real.
	for i := 0; i < historyWriteBuffer; i++ {
		s.appendJSON(protocol.EventJSON{EventID: "fill-" + strconv.Itoa(i),
			Kind: protocol.KindPresent, At: now.Format(time.RFC3339Nano)})
	}
	p := &clipPinner{store: s}
	p.amendHistory(dwellfsm.Event{
		At: now, StreamID: dwellfsm.StreamID{CameraID: "driveway", ZoneID: "person"}, Kind: dwellfsm.EventPresent,
		EventID: "person-alert-1",
		Metadata: map[string]string{
			"alert":    alertPersonAtBike,
			clipMetaT1: now.Format(time.RFC3339),
			clipMetaT2: now.Add(30 * time.Second).Format(time.RFC3339),
		},
	}, "/data/events/person-alert-1.mp4", false, false, true)
	if got := s.overflowLen.Load(); got != 1 {
		t.Fatalf("pin amendment for a person alert took the shed path (overflow=%d, dropped=%d)",
			got, s.dropped.Load())
	}
	s.mu.Lock()
	amended := s.overflow[0].event
	s.mu.Unlock()
	if amended.Metadata["alert"] != alertPersonAtBike {
		t.Fatal("pin amendment did not carry the alert marker forward")
	}
}

// TestSQLiteHistory_SchemaVersionGuard: the store stamps user_version and
// refuses a database stamped by a newer notifier.
func TestSQLiteHistory_SchemaVersionGuard(t *testing.T) {
	path := filepath.Join(t.TempDir(), "events.db")
	s, err := newSQLiteEventStore(path, "", testLogger())
	if err != nil {
		t.Fatalf("first open: %v", err)
	}
	var ver int
	if err := s.db.QueryRow(`PRAGMA user_version`).Scan(&ver); err != nil {
		t.Fatalf("user_version: %v", err)
	}
	if ver != historyDBSchemaVersion {
		t.Fatalf("user_version=%d, want %d", ver, historyDBSchemaVersion)
	}
	if _, err := s.db.Exec(`PRAGMA user_version = 99`); err != nil {
		t.Fatalf("stamp future version: %v", err)
	}
	_ = s.db.Close()
	if _, err := newSQLiteEventStore(path, "", testLogger()); err == nil {
		t.Fatal("open succeeded on a db stamped by a newer schema version")
	} else if !strings.Contains(err.Error(), "newer than supported") {
		t.Fatalf("unexpected error for future schema: %v", err)
	}
}

// TestSQLiteHistory_StorageStatsExposed: the footprint gauges answer the
// journal/WAL byte-bound review follow-up.
func TestSQLiteHistory_StorageStatsExposed(t *testing.T) {
	s := newSQLiteTestStore(t)
	now := time.Now().UTC().Format(time.RFC3339Nano)
	s.appendJSON(protocol.EventJSON{EventID: "stat-1", Kind: protocol.KindPresent, At: now})
	s.appendJSON(protocol.EventJSON{EventID: "stat-1", Kind: protocol.KindPresent, At: now,
		Metadata: map[string]string{"k": "v"}})
	waitSQLiteDrained(t, s)
	dbBytes, journalRows := s.storageStats()
	if dbBytes <= 0 {
		t.Fatalf("dbBytes=%d, want > 0", dbBytes)
	}
	if journalRows != 2 {
		t.Fatalf("journalRows=%d, want 2", journalRows)
	}
	// The scrape path is atomic-loads-only: the gauges are populated by the
	// 30 s refresher, not by the handler.
	metrics := &notifierMetrics{}
	s.setMetrics(metrics)
	refreshPendingMetrics(s, metrics, time.Now())
	if got := metrics.historyDBBytes.Load(); got != dbBytes && got <= 0 {
		t.Fatalf("refresher sampled dbBytes=%d, want > 0", got)
	}
	if got := metrics.historyJournalRows.Load(); got != 2 {
		t.Fatalf("refresher sampled journalRows=%d, want 2", got)
	}
	rec := httptest.NewRecorder()
	metricsHandler(metrics, s, nil, time.Now)(rec, httptest.NewRequest("GET", "/metrics", nil))
	body := rec.Body.String()
	if !strings.Contains(body, "sev_notifier_history_db_bytes") ||
		!strings.Contains(body, "sev_notifier_history_journal_rows") {
		t.Fatal("metrics exposition missing history footprint gauges")
	}
	s.Stop()
}

// TestSQLiteHistory_ShutdownRetriesThenSpillsAlerts: an orderly Stop() retries
// the final drain, and only after bounded retries spills still-uncommitted
// alerts to the emergency JSONL sidecar — never silently discarding them.
func TestSQLiteHistory_ShutdownRetriesThenSpillsAlerts(t *testing.T) {
	now := time.Now().UTC().Format(time.RFC3339Nano)
	alert := protocol.EventJSON{
		EventID: "shutdown-alert", Kind: protocol.KindPresent, At: now,
		Metadata: map[string]string{"alert": alertPersonAtBike},
	}

	// (a) database permanently broken: alert must land in the spill file.
	s := newSQLiteTestStoreStopped(t)
	s.commitFn = func(context.Context, *sql.Conn, []sqliteAppend) error {
		return errors.New("db permanently broken")
	}
	if !s.appendJSON(alert) {
		t.Fatal("alert rejected")
	}
	go s.run()
	s.Stop()
	spill := s.path + historyLostAlertsSuffix
	data, err := os.ReadFile(spill)
	if err != nil {
		t.Fatalf("spill file missing after failed shutdown drain: %v", err)
	}
	if !strings.Contains(string(data), "shutdown-alert") {
		t.Fatalf("spill file does not contain the alert: %q", data)
	}

	// (b) one transient failure: the shutdown retry commits, no spill.
	s2 := newSQLiteTestStoreStopped(t)
	var failOnce atomic.Bool
	failOnce.Store(true)
	s2.commitFn = func(ctx context.Context, conn *sql.Conn, batch []sqliteAppend) error {
		if failOnce.CompareAndSwap(true, false) {
			return errors.New("transient")
		}
		return s2.writeBatch(ctx, conn, batch)
	}
	if !s2.appendJSON(alert) {
		t.Fatal("alert rejected")
	}
	go s2.run()
	s2.Stop()
	if got := sqliteCount(t, s2, `SELECT COUNT(*) FROM events WHERE event_id = 'shutdown-alert'`); got != 1 {
		t.Fatal("shutdown retry did not commit the alert after a transient failure")
	}
	if _, err := os.Stat(s2.path + historyLostAlertsSuffix); !errors.Is(err, os.ErrNotExist) {
		t.Fatalf("spill file exists despite successful shutdown retry (stat err=%v)", err)
	}
}

// TestSQLiteHistory_HeldBacklogVisibleInGauge: during a database outage the
// alert-backlog gauge must reflect the writer-held retry records — it can
// never read zero while accepted alerts are waiting out the outage.
func TestSQLiteHistory_HeldBacklogVisibleInGauge(t *testing.T) {
	s := newSQLiteTestStoreStopped(t)
	metrics := &notifierMetrics{}
	s.setMetrics(metrics)
	var broken atomic.Bool
	broken.Store(true)
	s.commitFn = func(ctx context.Context, conn *sql.Conn, batch []sqliteAppend) error {
		if broken.Load() {
			return errors.New("outage")
		}
		return s.writeBatch(ctx, conn, batch)
	}
	now := time.Now().UTC().Format(time.RFC3339Nano)
	if !s.appendJSON(protocol.EventJSON{
		EventID: "held-visible", Kind: protocol.KindPresent, At: now,
		Metadata: map[string]string{"alert": alertPersonAtBike},
	}) {
		t.Fatal("alert rejected")
	}
	go s.run()

	deadline := time.Now().Add(3 * time.Second)
	for time.Now().Before(deadline) && metrics.historyAlertOverflow.Load() < 1 {
		time.Sleep(5 * time.Millisecond)
	}
	if got := metrics.historyAlertOverflow.Load(); got < 1 {
		t.Fatalf("alert backlog gauge=%d during outage, want >= 1", got)
	}

	broken.Store(false)
	deadline = time.Now().Add(5 * time.Second)
	for time.Now().Before(deadline) {
		if metrics.historyAlertOverflow.Load() == 0 &&
			sqliteCount(t, s, `SELECT COUNT(*) FROM events WHERE event_id = 'held-visible'`) == 1 {
			break
		}
		time.Sleep(20 * time.Millisecond)
	}
	if got := metrics.historyAlertOverflow.Load(); got != 0 {
		t.Fatalf("alert backlog gauge=%d after recovery, want 0", got)
	}
	if got := sqliteCount(t, s, `SELECT COUNT(*) FROM events WHERE event_id = 'held-visible'`); got != 1 {
		t.Fatal("held alert not committed after recovery")
	}
	s.Stop()
}

// TestSQLiteHistory_BacklogVisibleWhileFirstCommitBlocked: the gauge counts
// from ADMISSION, so an alert sitting inside a blocked first transaction —
// no overflow, no held backlog yet — still shows as backlog.
func TestSQLiteHistory_BacklogVisibleWhileFirstCommitBlocked(t *testing.T) {
	s := newSQLiteTestStoreStopped(t)
	metrics := &notifierMetrics{}
	s.setMetrics(metrics)
	gate := make(chan struct{})
	var gateOnce sync.Once
	s.commitFn = func(ctx context.Context, conn *sql.Conn, batch []sqliteAppend) error {
		<-gate // first (and every) commit blocks until released
		return s.writeBatch(ctx, conn, batch)
	}
	now := time.Now().UTC().Format(time.RFC3339Nano)
	if !s.appendJSON(protocol.EventJSON{
		EventID: "in-flight-visible", Kind: protocol.KindPresent, At: now,
		Metadata: map[string]string{"alert": alertPersonAtBike},
	}) {
		t.Fatal("alert rejected")
	}
	if got := metrics.historyAlertOverflow.Load(); got != 1 {
		t.Fatalf("gauge=%d immediately after admission, want 1", got)
	}
	go s.run()
	// Give the writer time to pull the record into the blocked commit: the
	// gauge must STILL read 1 with the channel drained and no overflow/held.
	deadline := time.Now().Add(2 * time.Second)
	for time.Now().Before(deadline) && len(s.ch) != 0 {
		time.Sleep(5 * time.Millisecond)
	}
	if got := metrics.historyAlertOverflow.Load(); got != 1 {
		t.Fatalf("gauge=%d while commit blocked in flight, want 1", got)
	}
	gateOnce.Do(func() { close(gate) })
	deadline = time.Now().Add(3 * time.Second)
	for time.Now().Before(deadline) && metrics.historyAlertOverflow.Load() != 0 {
		time.Sleep(10 * time.Millisecond)
	}
	if got := metrics.historyAlertOverflow.Load(); got != 0 {
		t.Fatalf("gauge=%d after commit resolved, want 0", got)
	}
	s.Stop()
}

// TestSQLiteHistory_ShutdownDrainDeadlineForcesSpill: a database wedged
// through the whole shutdown drain cannot hold Stop() past the deadline —
// the spill must still run before an orchestrator would SIGKILL.
func TestSQLiteHistory_ShutdownDrainDeadlineForcesSpill(t *testing.T) {
	s := newSQLiteTestStoreStopped(t)
	s.commitFn = func(ctx context.Context, conn *sql.Conn, batch []sqliteAppend) error {
		if deadline, ok := ctx.Deadline(); !ok || time.Until(deadline) > 2*historyShutdownDeadline {
			// Run-loop attempt (per-attempt 30 s bound): fail fast so the
			// record lands in the retry hold and the writer reaches Stop.
			return errors.New("wedged")
		}
		<-ctx.Done() // shutdown-drain attempt: block until the drain deadline
		return ctx.Err()
	}
	now := time.Now().UTC().Format(time.RFC3339Nano)
	if !s.appendJSON(protocol.EventJSON{
		EventID: "deadline-spill", Kind: protocol.KindPresent, At: now,
		Metadata: map[string]string{"alert": alertPersonAtBike},
	}) {
		t.Fatal("alert rejected")
	}
	go s.run()
	start := time.Now()
	s.Stop()
	if took := time.Since(start); took > historyShutdownDeadline+3*time.Second {
		t.Fatalf("Stop took %v — the drain deadline did not bound shutdown", took)
	}
	data, err := os.ReadFile(s.path + historyLostAlertsSuffix)
	if err != nil {
		t.Fatalf("spill missing after deadline-bounded drain: %v", err)
	}
	if !strings.Contains(string(data), "deadline-spill") {
		t.Fatalf("spill does not contain the alert: %q", data)
	}
}

// TestSQLiteHistory_StopBoundsAnInFlightCommit: Stop() must bound the WHOLE
// shutdown — including a commit already blocked in flight when it fires. The
// run-loop attempt's context is cancelled by Stop, the drain gets its own
// deadline, and the spill still runs.
func TestSQLiteHistory_StopBoundsAnInFlightCommit(t *testing.T) {
	s := newSQLiteTestStoreStopped(t)
	inFlight := make(chan struct{}, 4)
	s.commitFn = func(ctx context.Context, conn *sql.Conn, batch []sqliteAppend) error {
		select {
		case inFlight <- struct{}{}:
		default:
		}
		<-ctx.Done() // blocks until run-loop cancel (Stop) or drain deadline
		return ctx.Err()
	}
	now := time.Now().UTC().Format(time.RFC3339Nano)
	if !s.appendJSON(protocol.EventJSON{
		EventID: "stop-in-flight", Kind: protocol.KindPresent, At: now,
		Metadata: map[string]string{"alert": alertPersonAtBike},
	}) {
		t.Fatal("alert rejected")
	}
	go s.run()
	// Wait until the writer is demonstrably INSIDE the blocked commit.
	select {
	case <-inFlight:
	case <-time.After(2 * time.Second):
		t.Fatal("writer never entered the in-flight commit")
	}
	start := time.Now()
	s.Stop()
	if took := time.Since(start); took > historyShutdownDeadline+3*time.Second {
		t.Fatalf("Stop took %v with a commit in flight — the stop cancellation did not bound it", took)
	}
	data, err := os.ReadFile(s.path + historyLostAlertsSuffix)
	if err != nil {
		t.Fatalf("spill missing after in-flight-bounded stop: %v", err)
	}
	if !strings.Contains(string(data), "stop-in-flight") {
		t.Fatalf("spill does not contain the alert: %q", data)
	}
}

// TestSQLiteHistory_AlertGaugeConsistentUnderConcurrentAdmission hammers
// concurrent alert admission against writer resolution: the gauge must end at
// exactly zero once everything drains (a stale cross-publication would leave
// it nonzero — or zero mid-flight, caught by -race ordering).
func TestSQLiteHistory_AlertGaugeConsistentUnderConcurrentAdmission(t *testing.T) {
	s := newSQLiteTestStore(t)
	metrics := &notifierMetrics{}
	s.setMetrics(metrics)
	now := time.Now().UTC().Format(time.RFC3339Nano)
	var wg sync.WaitGroup
	for g := 0; g < 4; g++ {
		wg.Add(1)
		go func(g int) {
			defer wg.Done()
			for i := 0; i < 200; i++ {
				s.appendJSON(protocol.EventJSON{
					EventID: fmt.Sprintf("gauge-%d-%d", g, i), Kind: protocol.KindPresent, At: now,
					Metadata: map[string]string{"alert": alertPersonAtBike},
				})
			}
		}(g)
	}
	wg.Wait()
	waitSQLiteDrained(t, s)
	deadline := time.Now().Add(3 * time.Second)
	for time.Now().Before(deadline) && metrics.historyAlertOverflow.Load() != 0 {
		time.Sleep(10 * time.Millisecond)
	}
	if got := metrics.historyAlertOverflow.Load(); got != 0 {
		t.Fatalf("gauge=%d after full drain, want 0 (stale concurrent publication)", got)
	}
	if got := s.alertsInFlight.Load(); got != 0 {
		t.Fatalf("alertsInFlight=%d after full drain, want 0", got)
	}
	s.Stop()
}

// TestImportLostAlertsRecoversSpill: the -import-lost-alerts one-shot replays
// the emergency spill through the normal fold path, archives the file, and is
// a no-op when nothing is left to recover.
func TestImportLostAlertsRecoversSpill(t *testing.T) {
	s := newSQLiteTestStoreStopped(t)
	s.commitFn = func(context.Context, *sql.Conn, []sqliteAppend) error {
		return errors.New("db broken through shutdown")
	}
	now := time.Now().UTC().Format(time.RFC3339Nano)
	if !s.appendJSON(protocol.EventJSON{
		EventID: "recover-me", Kind: protocol.KindPresent, At: now,
		Metadata: map[string]string{"alert": alertPersonAtBike, "k": "v"},
	}) {
		t.Fatal("alert rejected")
	}
	go s.run()
	s.Stop()
	if _, err := os.Stat(s.path + historyLostAlertsSuffix); err != nil {
		t.Fatalf("expected spill after broken shutdown: %v", err)
	}
	_ = s.db.Close()

	if err := importLostAlertSpill(s.path, testLogger()); err != nil {
		t.Fatalf("importLostAlertSpill: %v", err)
	}
	// The spill must be archived, the record folded into the database.
	if _, err := os.Stat(s.path + historyLostAlertsSuffix); !errors.Is(err, os.ErrNotExist) {
		t.Fatalf("spill not archived after recovery (err=%v)", err)
	}
	matches, _ := filepath.Glob(s.path + historyLostAlertsSuffix + ".recovered.*")
	if len(matches) != 1 {
		t.Fatalf("expected one .recovered archive, got %v", matches)
	}
	s2, err := newSQLiteEventStore(s.path, "", testLogger())
	if err != nil {
		t.Fatalf("reopen: %v", err)
	}
	defer func() { _ = s2.db.Close() }()
	if got := sqliteCount(t, s2, `SELECT COUNT(*) FROM events WHERE event_id = 'recover-me'`); got != 1 {
		t.Fatal("recovered alert not folded into the database")
	}
	// Second run: nothing to recover, clean no-op.
	if err := importLostAlertSpill(s.path, testLogger()); err != nil {
		t.Fatalf("second import not a no-op: %v", err)
	}
}

// TestSQLiteHistory_CancelledStopRaceDefersWholeBatch pins the shutdown race
// fixed after review round 4: Stop() cancels the run-loop context, but select
// can still hand the writer a queued record over the closed stop channel. That
// attempt fails on the already-cancelled context — evidence of the race, not
// of a database rejection — so commitBatch (deferOnCancel=true) must return
// the WHOLE batch untouched: no routine shed, no error delivered to acked
// callers, pending map and alert backlog intact. The final drain then commits
// everything under its own context.
func TestSQLiteHistory_CancelledStopRaceDefersWholeBatch(t *testing.T) {
	s := newSQLiteTestStoreStopped(t)
	s.metrics = &notifierMetrics{}
	now := time.Now().UTC()

	routine := protocol.EventJSON{EventID: "routine", Kind: protocol.KindPresent, At: now.Format(time.RFC3339Nano), Metadata: map[string]string{}}
	if !s.appendJSON(routine) || !s.appendJSON(alertRecord("alert", alertTamper, now, nil)) {
		t.Fatal("admission unexpectedly rejected")
	}
	ack := make(chan error, 1)
	if err := s.enqueue(alertRecord("acked", alertTamper, now, nil), ack); err != nil {
		t.Fatalf("acked enqueue: %v", err)
	}

	cancelled, cancel := context.WithCancel(context.Background())
	cancel()
	held := s.commitBatch(cancelled, nil, s.collect(nil, nil), true)

	if len(held) != 3 {
		t.Fatalf("held=%d records, want the whole batch of 3", len(held))
	}
	acks := 0
	for _, item := range held {
		if item.ack != nil {
			acks++
		}
	}
	if acks != 1 {
		t.Fatalf("held batch carries %d acks, want the caller's channel still attached", acks)
	}
	select {
	case err := <-ack:
		t.Fatalf("acked caller got %v before the drain resolved the record", err)
	default:
	}
	if got := s.dropped.Load(); got != 0 {
		t.Fatalf("dropped=%d, want 0 — the race must not shed routine records", got)
	}
	s.mu.Lock()
	pendingIDs := len(s.pending)
	s.mu.Unlock()
	if pendingIDs != 2 { // routine + alert; the acked record never enters pending
		t.Fatalf("pending ids=%d, want 2 (reads must keep seeing the in-flight records)", pendingIDs)
	}
	if got := s.metrics.historyAlertOverflow.Load(); got != 2 {
		t.Fatalf("alert backlog gauge=%d, want 2 — nothing was resolved", got)
	}

	// The drain (deferOnCancel=false, live context) finishes the job.
	if lost := s.commitBatch(context.Background(), nil, held, false); len(lost) != 0 {
		t.Fatalf("drain retained %d records, want a clean commit", len(lost))
	}
	select {
	case err := <-ack:
		if err != nil {
			t.Fatalf("drain delivered ack error %v, want nil", err)
		}
	default:
		t.Fatal("drain committed but never delivered the caller's ack")
	}
	for _, id := range []string{"routine", "alert", "acked"} {
		if got := sqliteCount(t, s, `SELECT COUNT(*) FROM events WHERE event_id = ?`, id); got != 1 {
			t.Fatalf("%s: rows=%d, want 1 after the drain", id, got)
		}
	}
	if got := s.metrics.historyAlertOverflow.Load(); got != 0 {
		t.Fatalf("alert backlog gauge=%d, want 0 after the drain resolved everything", got)
	}
}
