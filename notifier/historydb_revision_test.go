package main

import (
	"context"
	"database/sql"
	"path/filepath"
	"strings"
	"testing"
	"time"

	"github.com/mihai-chiorean/deepstream-swift-detector/notifier/protocol"
)

const historyDBSchemaV1 = `
CREATE TABLE events (
  event_id TEXT PRIMARY KEY,
  at TEXT NOT NULL,
  kind TEXT NOT NULL,
  stream TEXT NOT NULL,
  is_alert INTEGER NOT NULL DEFAULT 0,
  described INTEGER NOT NULL DEFAULT 0,
  updated_at TEXT NOT NULL,
  ema REAL, raw REAL, sequence INTEGER, config_rev TEXT,
  metadata TEXT NOT NULL
);
CREATE INDEX events_at ON events(at);
CREATE INDEX events_pending ON events(at) WHERE is_alert = 1 AND described = 0;
CREATE TABLE amendments (
  seq INTEGER PRIMARY KEY AUTOINCREMENT,
  event_id TEXT NOT NULL,
  at TEXT NOT NULL,
  source TEXT NOT NULL,
  payload TEXT NOT NULL
);
`

func historyMeta(t *testing.T, db *sql.DB) (highWatermark, retentionGeneration int64) {
	t.Helper()
	if err := db.QueryRow(`SELECT source_high_watermark, retention_generation FROM history_meta WHERE id = 1`).
		Scan(&highWatermark, &retentionGeneration); err != nil {
		t.Fatalf("read history_meta: %v", err)
	}
	return highWatermark, retentionGeneration
}

func applyHistoryRecordCommitted(t *testing.T, db *sql.DB, ev protocol.EventJSON) {
	t.Helper()
	tx, err := db.Begin()
	if err != nil {
		t.Fatalf("begin history record: %v", err)
	}
	if err := applyHistoryRecord(tx, ev); err != nil {
		_ = tx.Rollback()
		t.Fatalf("apply history record: %v", err)
	}
	if err := tx.Commit(); err != nil {
		t.Fatalf("commit history record: %v", err)
	}
}

func TestSQLiteHistory_FreshSchemaV4(t *testing.T) {
	s := newSQLiteTestStoreStopped(t)
	var version int
	if err := s.db.QueryRow(`PRAGMA user_version`).Scan(&version); err != nil {
		t.Fatalf("user_version: %v", err)
	}
	if version != 4 {
		t.Fatalf("user_version=%d, want 4", version)
	}
	var sourceRevisionDefault int
	if err := s.db.QueryRow(`SELECT dflt_value FROM pragma_table_info('events') WHERE name = 'source_revision'`).
		Scan(&sourceRevisionDefault); err != nil {
		t.Fatalf("source_revision column: %v", err)
	}
	if sourceRevisionDefault != 0 {
		t.Fatalf("source_revision default=%d, want 0", sourceRevisionDefault)
	}
	var occurrenceExactDefault int
	if err := s.db.QueryRow(`SELECT dflt_value FROM pragma_table_info('events') WHERE name = 'occurrence_exact'`).
		Scan(&occurrenceExactDefault); err != nil {
		t.Fatalf("occurrence_exact column: %v", err)
	}
	if occurrenceExactDefault != 0 {
		t.Fatalf("occurrence_exact default=%d, want 0", occurrenceExactDefault)
	}
	high, generation := historyMeta(t, s.db)
	if high != 0 || generation != 1 {
		t.Fatalf("fresh history_meta=(%d,%d), want (0,1)", high, generation)
	}
}

func TestSQLiteHistory_MigratesV1RevisionsAndNonRegressingWatermark(t *testing.T) {
	dbPath := filepath.Join(t.TempDir(), "events.db")
	db, err := sql.Open("sqlite3", historyDBDSN(dbPath))
	if err != nil {
		t.Fatalf("open v1 db: %v", err)
	}
	if _, err := db.Exec(historyDBSchemaV1 + `PRAGMA user_version = 1;`); err != nil {
		t.Fatalf("create v1 schema: %v", err)
	}
	base := time.Now().UTC().Add(-time.Hour)
	originalAt := normalizeHistoryAt(base.Format(time.RFC3339Nano))
	laterAt := normalizeHistoryAt(base.Add(10 * time.Minute).Format(time.RFC3339Nano))
	backdatedAt := normalizeHistoryAt(base.Add(5 * time.Minute).Format(time.RFC3339Nano))
	for _, row := range []struct {
		id, at string
	}{
		{"evt-1", originalAt},
		{"evt-1", laterAt},
		{"", backdatedAt},
		{"deleted-high", laterAt},
	} {
		if _, err := db.Exec(`INSERT INTO amendments(event_id, at, source, payload) VALUES(?,?,?, '{}')`, row.id, row.at, amendSourceImport); err != nil {
			t.Fatalf("insert v1 amendment: %v", err)
		}
	}
	if _, err := db.Exec(`DELETE FROM amendments WHERE event_id = 'deleted-high'`); err != nil {
		t.Fatalf("delete high journal row: %v", err)
	}
	if _, err := db.Exec(`
		INSERT INTO events(event_id, at, kind, stream, is_alert, described, updated_at, metadata)
		VALUES('evt-1', ?, 'present', 'driveway/bike', 0, 0, ?, '{}'),
		      ('noid:3', ?, 'absent', 'driveway/bike', 0, 0, ?, '{}')
	`, originalAt, backdatedAt, backdatedAt, backdatedAt); err != nil {
		t.Fatalf("insert v1 events: %v", err)
	}
	if err := db.Close(); err != nil {
		t.Fatalf("close v1 db: %v", err)
	}

	s, err := newSQLiteEventStore(dbPath, "", testLogger())
	if err != nil {
		t.Fatalf("migrate v1 db: %v", err)
	}
	t.Cleanup(func() { _ = s.db.Close() })
	var version int
	if err := s.db.QueryRow(`PRAGMA user_version`).Scan(&version); err != nil || version != 4 {
		t.Fatalf("user_version=(%d,%v), want (4,nil)", version, err)
	}
	var revision int64
	var updatedAt string
	if err := s.db.QueryRow(`SELECT source_revision, updated_at FROM events WHERE event_id = 'evt-1'`).Scan(&revision, &updatedAt); err != nil {
		t.Fatalf("read migrated event: %v", err)
	}
	if revision != 2 {
		t.Fatalf("evt-1 source_revision=%d, want 2", revision)
	}
	var eventKey string
	if err := s.db.QueryRow(`SELECT event_key FROM events WHERE event_id = 'evt-1'`).Scan(&eventKey); err != nil {
		t.Fatalf("read migrated event key: %v", err)
	}
	wantEventKey, _ := historyV2EventKey("evt-1")
	if eventKey != wantEventKey {
		t.Fatalf("event_key=%q, want %q", eventKey, wantEventKey)
	}
	if updatedAt != laterAt {
		t.Fatalf("evt-1 updated_at=%q, want monotonic max %q", updatedAt, laterAt)
	}
	if err := s.db.QueryRow(`SELECT source_revision FROM events WHERE event_id = 'noid:3'`).Scan(&revision); err != nil {
		t.Fatalf("read migrated noid: %v", err)
	}
	if revision != 3 {
		t.Fatalf("noid:3 source_revision=%d, want 3", revision)
	}
	high, generation := historyMeta(t, s.db)
	if high != 4 || generation != 1 {
		t.Fatalf("migrated history_meta=(%d,%d), want (4,1)", high, generation)
	}
}

func TestSQLiteHistory_MigratesV2OccurrenceKeys(t *testing.T) {
	dbPath := filepath.Join(t.TempDir(), "events.db")
	db, err := sql.Open("sqlite3", historyDBDSN(dbPath))
	if err != nil {
		t.Fatal(err)
	}
	if _, err := db.Exec(historyDBSchemaV1 + `PRAGMA user_version = 1;`); err != nil {
		t.Fatal(err)
	}
	tx, err := db.Begin()
	if err != nil {
		t.Fatal(err)
	}
	if err := migrateHistoryDBV1ToV2(tx); err != nil {
		_ = tx.Rollback()
		t.Fatal(err)
	}
	if _, err := tx.Exec(`PRAGMA user_version = 2`); err != nil {
		_ = tx.Rollback()
		t.Fatal(err)
	}
	if err := tx.Commit(); err != nil {
		t.Fatal(err)
	}
	base := normalizeHistoryTime(time.Now().UTC().Add(-time.Minute))
	if _, err := db.Exec(`INSERT INTO amendments(event_id, at, source, payload) VALUES('event-v2', ?, 'original', '{}')`, base); err != nil {
		t.Fatal(err)
	}
	if _, err := db.Exec(`INSERT INTO events(event_id, at, kind, stream, updated_at, source_revision, metadata) VALUES('event-v2', ?, 'present', 'driveway/bike', ?, 1, '{}')`, base, base); err != nil {
		t.Fatal(err)
	}
	if _, err := db.Exec(`UPDATE history_meta SET source_high_watermark = 1 WHERE id = 1`); err != nil {
		t.Fatal(err)
	}
	if err := db.Close(); err != nil {
		t.Fatal(err)
	}

	s, err := newSQLiteEventStore(dbPath, "", testLogger())
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { _ = s.db.Close() })
	var version int
	var eventKey string
	if err := s.db.QueryRow(`SELECT event_key FROM events WHERE event_id = 'event-v2'`).Scan(&eventKey); err != nil {
		t.Fatal(err)
	}
	if err := s.db.QueryRow(`PRAGMA user_version`).Scan(&version); err != nil {
		t.Fatal(err)
	}
	want, _ := historyV2EventKey("event-v2")
	var occurrenceExact int
	if err := s.db.QueryRow(`SELECT occurrence_exact FROM events WHERE event_id = 'event-v2'`).Scan(&occurrenceExact); err != nil {
		t.Fatal(err)
	}
	if version != 4 || eventKey != want || occurrenceExact != 1 {
		t.Fatalf("migration version=%d event_key=%q exact=%d, want 4/%q/1", version, eventKey, occurrenceExact, want)
	}
}

func TestSQLiteHistory_MigratesV3OccurrenceProvenanceAtomically(t *testing.T) {
	dbPath := filepath.Join(t.TempDir(), "events.db")
	db, err := sql.Open("sqlite3", historyDBDSN(dbPath))
	if err != nil {
		t.Fatal(err)
	}
	if _, err := db.Exec(historyDBSchemaV1 + `PRAGMA user_version = 1;`); err != nil {
		t.Fatal(err)
	}
	tx, err := db.Begin()
	if err != nil {
		t.Fatal(err)
	}
	if err := migrateHistoryDBV1ToV2(tx); err != nil {
		_ = tx.Rollback()
		t.Fatal(err)
	}
	if err := migrateHistoryDBV2ToV3(tx); err != nil {
		_ = tx.Rollback()
		t.Fatal(err)
	}
	if _, err := tx.Exec(`PRAGMA user_version = 3`); err != nil {
		_ = tx.Rollback()
		t.Fatal(err)
	}
	if err := tx.Commit(); err != nil {
		t.Fatal(err)
	}
	base := normalizeHistoryTime(time.Now().UTC().Add(-time.Minute))
	for _, row := range []struct {
		id, source string
	}{
		{"native", amendSourceOriginal},
		{"legacy", amendSourceImport},
	} {
		res, err := db.Exec(`INSERT INTO amendments(event_id, at, source, payload) VALUES(?,?,?, '{}')`, row.id, base, row.source)
		if err != nil {
			t.Fatal(err)
		}
		revision, err := res.LastInsertId()
		if err != nil {
			t.Fatal(err)
		}
		key, _ := historyV2EventKey(row.id)
		if _, err := db.Exec(`
			INSERT INTO events(event_id, event_key, at, kind, stream, updated_at, source_revision, metadata)
			VALUES(?, ?, ?, 'present', 'driveway/bike', ?, ?, '{}')
		`, row.id, key, base, base, revision); err != nil {
			t.Fatal(err)
		}
	}
	if _, err := db.Exec(`UPDATE history_meta SET source_high_watermark = 2 WHERE id = 1`); err != nil {
		t.Fatal(err)
	}
	if err := db.Close(); err != nil {
		t.Fatal(err)
	}

	s, err := newSQLiteEventStore(dbPath, "", testLogger())
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { _ = s.db.Close() })
	var nativeExact, legacyExact, version int
	if err := s.db.QueryRow(`SELECT occurrence_exact FROM events WHERE event_id = 'native'`).Scan(&nativeExact); err != nil {
		t.Fatal(err)
	}
	if err := s.db.QueryRow(`SELECT occurrence_exact FROM events WHERE event_id = 'legacy'`).Scan(&legacyExact); err != nil {
		t.Fatal(err)
	}
	if err := s.db.QueryRow(`PRAGMA user_version`).Scan(&version); err != nil {
		t.Fatal(err)
	}
	if nativeExact != 1 || legacyExact != 0 || version != 4 {
		t.Fatalf("migrated provenance native=%d legacy=%d version=%d, want 1/0/4", nativeExact, legacyExact, version)
	}
}

func TestSQLiteHistory_V3ToV4MigrationFailureRollsBack(t *testing.T) {
	dbPath := filepath.Join(t.TempDir(), "events.db")
	db, err := sql.Open("sqlite3", historyDBDSN(dbPath))
	if err != nil {
		t.Fatal(err)
	}
	if _, err := db.Exec(historyDBSchemaV1 + `PRAGMA user_version = 1;`); err != nil {
		t.Fatal(err)
	}
	tx, err := db.Begin()
	if err != nil {
		t.Fatal(err)
	}
	if err := migrateHistoryDBV1ToV2(tx); err != nil {
		_ = tx.Rollback()
		t.Fatal(err)
	}
	if err := migrateHistoryDBV2ToV3(tx); err != nil {
		_ = tx.Rollback()
		t.Fatal(err)
	}
	if _, err := tx.Exec(`
		CREATE INDEX amendments_original_event ON events(event_id);
		PRAGMA user_version = 3;
	`); err != nil {
		_ = tx.Rollback()
		t.Fatal(err)
	}
	if err := tx.Commit(); err != nil {
		t.Fatal(err)
	}
	if err := db.Close(); err != nil {
		t.Fatal(err)
	}

	if _, err := newSQLiteEventStore(dbPath, "", testLogger()); err == nil {
		t.Fatal("migration unexpectedly succeeded with conflicting index")
	}
	db, err = sql.Open("sqlite3", historyDBDSN(dbPath))
	if err != nil {
		t.Fatal(err)
	}
	defer db.Close()
	var version, columns int
	if err := db.QueryRow(`PRAGMA user_version`).Scan(&version); err != nil {
		t.Fatal(err)
	}
	if err := db.QueryRow(`SELECT COUNT(*) FROM pragma_table_info('events') WHERE name = 'occurrence_exact'`).Scan(&columns); err != nil {
		t.Fatal(err)
	}
	if version != 3 || columns != 0 {
		t.Fatalf("failed migration left version=%d occurrence_exact columns=%d, want 3/0", version, columns)
	}
}

func TestSQLiteHistory_MigrationFailureIsAtomic(t *testing.T) {
	dbPath := filepath.Join(t.TempDir(), "events.db")
	db, err := sql.Open("sqlite3", historyDBDSN(dbPath))
	if err != nil {
		t.Fatalf("open v1 db: %v", err)
	}
	if _, err := db.Exec(historyDBSchemaV1 + `
		CREATE TABLE history_meta(unexpected TEXT);
		PRAGMA user_version = 1;
	`); err != nil {
		t.Fatalf("create malformed v1 schema: %v", err)
	}
	_ = db.Close()
	if _, err := newSQLiteEventStore(dbPath, "", testLogger()); err == nil {
		t.Fatal("migration unexpectedly succeeded")
	}

	db, err = sql.Open("sqlite3", historyDBDSN(dbPath))
	if err != nil {
		t.Fatalf("reopen failed migration: %v", err)
	}
	defer db.Close()
	var version int
	if err := db.QueryRow(`PRAGMA user_version`).Scan(&version); err != nil || version != 1 {
		t.Fatalf("user_version=(%d,%v), want unchanged v1", version, err)
	}
	var columns int
	if err := db.QueryRow(`SELECT COUNT(*) FROM pragma_table_info('events') WHERE name = 'source_revision'`).Scan(&columns); err != nil {
		t.Fatalf("inspect rolled-back schema: %v", err)
	}
	if columns != 0 {
		t.Fatal("failed migration left source_revision behind")
	}
}

func TestSQLiteHistory_V4ReopenRejectsMissingMetadataWithoutMutation(t *testing.T) {
	dbPath := filepath.Join(t.TempDir(), "events.db")
	s, err := newSQLiteEventStore(dbPath, "", testLogger())
	if err != nil {
		t.Fatalf("open fresh store: %v", err)
	}
	applyHistoryRecordCommitted(t, s.db, protocol.EventJSON{
		EventID: "retained", Kind: protocol.KindPresent, StreamID: "driveway/bike",
		At: time.Now().UTC().Format(time.RFC3339Nano),
	})
	if err := s.db.Close(); err != nil {
		t.Fatalf("close fresh store: %v", err)
	}

	db, err := sql.Open("sqlite3", historyDBDSN(dbPath))
	if err != nil {
		t.Fatalf("open for corruption fixture: %v", err)
	}
	if _, err := db.Exec(`DELETE FROM history_meta`); err != nil {
		t.Fatalf("delete metadata singleton: %v", err)
	}
	if err := db.Close(); err != nil {
		t.Fatalf("close corruption fixture: %v", err)
	}

	if _, err := newSQLiteEventStore(dbPath, "", testLogger()); err == nil {
		t.Fatal("v4 reopen repaired missing metadata instead of failing closed")
	} else if !strings.Contains(err.Error(), "singleton missing") {
		t.Fatalf("unexpected reopen error: %v", err)
	}

	db, err = sql.Open("sqlite3", historyDBDSN(dbPath))
	if err != nil {
		t.Fatalf("reopen after rejected startup: %v", err)
	}
	defer db.Close()
	var events, metadata, version int
	if err := db.QueryRow(`SELECT COUNT(*) FROM events`).Scan(&events); err != nil {
		t.Fatalf("count retained events: %v", err)
	}
	if err := db.QueryRow(`SELECT COUNT(*) FROM history_meta`).Scan(&metadata); err != nil {
		t.Fatalf("count metadata rows: %v", err)
	}
	if err := db.QueryRow(`PRAGMA user_version`).Scan(&version); err != nil {
		t.Fatalf("read schema version: %v", err)
	}
	if events != 1 || metadata != 0 || version != 4 {
		t.Fatalf("rejected reopen mutated db: events=%d metadata=%d version=%d", events, metadata, version)
	}
}

func TestSQLiteHistory_V4ReopenRejectsWatermarkBehindRetainedRevision(t *testing.T) {
	dbPath := filepath.Join(t.TempDir(), "events.db")
	s, err := newSQLiteEventStore(dbPath, "", testLogger())
	if err != nil {
		t.Fatalf("open fresh store: %v", err)
	}
	applyHistoryRecordCommitted(t, s.db, protocol.EventJSON{
		EventID: "retained", Kind: protocol.KindPresent, StreamID: "driveway/bike",
		At: time.Now().UTC().Format(time.RFC3339Nano),
	})
	if _, err := s.db.Exec(`UPDATE history_meta SET source_high_watermark = 0 WHERE id = 1`); err != nil {
		t.Fatalf("lower high watermark: %v", err)
	}
	if err := s.db.Close(); err != nil {
		t.Fatalf("close corrupt store: %v", err)
	}

	if _, err := newSQLiteEventStore(dbPath, "", testLogger()); err == nil {
		t.Fatal("v4 reopen accepted watermark behind retained revision")
	} else if !strings.Contains(err.Error(), "behind retained source revision") {
		t.Fatalf("unexpected reopen error: %v", err)
	}
}

func TestSQLiteHistory_V4ReopenRejectsWatermarkAheadOfAllocatorWithoutMutation(t *testing.T) {
	dbPath := filepath.Join(t.TempDir(), "events.db")
	s, err := newSQLiteEventStore(dbPath, "", testLogger())
	if err != nil {
		t.Fatalf("open fresh store: %v", err)
	}
	if _, err := s.db.Exec(`UPDATE history_meta SET source_high_watermark = 5 WHERE id = 1`); err != nil {
		t.Fatalf("raise high watermark: %v", err)
	}
	if err := s.db.Close(); err != nil {
		t.Fatalf("close corrupt store: %v", err)
	}

	if _, err := newSQLiteEventStore(dbPath, "", testLogger()); err == nil {
		t.Fatal("v4 reopen accepted watermark ahead of allocator")
	} else if !strings.Contains(err.Error(), "does not match allocated source revision") {
		t.Fatalf("unexpected reopen error: %v", err)
	}

	db, err := sql.Open("sqlite3", historyDBDSN(dbPath))
	if err != nil {
		t.Fatalf("reopen after rejected startup: %v", err)
	}
	defer db.Close()
	var highWatermark, events int
	if err := db.QueryRow(`SELECT source_high_watermark FROM history_meta WHERE id = 1`).Scan(&highWatermark); err != nil {
		t.Fatalf("read high watermark: %v", err)
	}
	if err := db.QueryRow(`SELECT COUNT(*) FROM events`).Scan(&events); err != nil {
		t.Fatalf("count events: %v", err)
	}
	if highWatermark != 5 || events != 0 {
		t.Fatalf("rejected reopen mutated db: watermark=%d events=%d", highWatermark, events)
	}
}

func TestSQLiteHistory_V1MigrationOrdersVariableFractionalTimestampsChronologically(t *testing.T) {
	dbPath := filepath.Join(t.TempDir(), "events.db")
	db, err := sql.Open("sqlite3", historyDBDSN(dbPath))
	if err != nil {
		t.Fatalf("open v1 db: %v", err)
	}
	if _, err := db.Exec(historyDBSchemaV1 + `PRAGMA user_version = 1;`); err != nil {
		t.Fatalf("create v1 schema: %v", err)
	}
	// Relative to now so the rows stay inside the store's 30-day retention.
	day := time.Now().UTC().Add(-time.Hour).Truncate(time.Second)
	originalAt := day.Format(time.RFC3339)
	laterFractionalAt := day.Add(500 * time.Millisecond).Format(time.RFC3339Nano)
	for _, at := range []string{originalAt, laterFractionalAt} {
		if _, err := db.Exec(`INSERT INTO amendments(event_id, at, source, payload) VALUES('fractional', ?, 'import', '{}')`, at); err != nil {
			t.Fatalf("insert v1 amendment: %v", err)
		}
	}
	if _, err := db.Exec(`
		INSERT INTO events(event_id, at, kind, stream, is_alert, described, updated_at, metadata)
		VALUES('fractional', ?, 'present', 'driveway/bike', 0, 0, ?, '{}')
	`, originalAt, originalAt); err != nil {
		t.Fatalf("insert v1 event: %v", err)
	}
	if err := db.Close(); err != nil {
		t.Fatalf("close v1 db: %v", err)
	}

	s, err := newSQLiteEventStore(dbPath, "", testLogger())
	if err != nil {
		t.Fatalf("migrate v1 db: %v", err)
	}
	defer s.db.Close()
	var updatedAt string
	if err := s.db.QueryRow(`SELECT updated_at FROM events WHERE event_id = 'fractional'`).Scan(&updatedAt); err != nil {
		t.Fatalf("read migrated updated_at: %v", err)
	}
	if updatedAt != laterFractionalAt {
		t.Fatalf("updated_at=%q, want chronologically later %q", updatedAt, laterFractionalAt)
	}
}

func TestSQLiteHistory_RevisionsAndUpdatedAtAreMonotonic(t *testing.T) {
	s := newSQLiteTestStoreStopped(t)
	base := time.Now().UTC().Truncate(time.Second)
	for _, at := range []time.Time{
		base,
		base.Add(10 * time.Minute),
		base.Add(10 * time.Minute),
		base.Add(5 * time.Minute),
	} {
		applyHistoryRecordCommitted(t, s.db, protocol.EventJSON{
			EventID: "evt-monotonic", Kind: protocol.KindPresent, StreamID: "driveway/bike",
			At: at.Format(time.RFC3339Nano), Metadata: map[string]string{"seen": at.Format(time.RFC3339Nano)},
		})
	}
	var occurredAt, updatedAt string
	var revision int64
	if err := s.db.QueryRow(`SELECT at, updated_at, source_revision FROM events WHERE event_id = 'evt-monotonic'`).
		Scan(&occurredAt, &updatedAt, &revision); err != nil {
		t.Fatalf("read folded revision: %v", err)
	}
	if occurredAt != normalizeHistoryAt(base.Format(time.RFC3339Nano)) {
		t.Fatalf("occurred_at changed to %q", occurredAt)
	}
	if updatedAt != normalizeHistoryAt(base.Add(10*time.Minute).Format(time.RFC3339Nano)) {
		t.Fatalf("updated_at=%q, want monotonic maximum", updatedAt)
	}
	if revision != 4 {
		t.Fatalf("source_revision=%d, want latest journal seq 4", revision)
	}
	high, _ := historyMeta(t, s.db)
	if high != revision {
		t.Fatalf("high watermark=%d, want %d", high, revision)
	}
}

func TestSQLiteHistory_NoIDRevisionUsesSyntheticSequence(t *testing.T) {
	s := newSQLiteTestStoreStopped(t)
	applyHistoryRecordCommitted(t, s.db, protocol.EventJSON{
		Kind: protocol.KindAbsent, StreamID: "driveway/bike", At: time.Now().UTC().Format(time.RFC3339Nano),
	})
	var key string
	var revision int64
	if err := s.db.QueryRow(`SELECT event_id, source_revision FROM events`).Scan(&key, &revision); err != nil {
		t.Fatalf("read no-id revision: %v", err)
	}
	if key != "noid:1" || revision != 1 {
		t.Fatalf("no-id row=(%q,%d), want (noid:1,1)", key, revision)
	}
}

func TestSQLiteHistory_JSONLImportStampsFoldRevisions(t *testing.T) {
	dir := t.TempDir()
	jsonlPath, _ := importFixture(t, dir)
	s, err := newSQLiteEventStore(filepath.Join(dir, "events.db"), jsonlPath, testLogger())
	if err != nil {
		t.Fatalf("import JSONL: %v", err)
	}
	t.Cleanup(func() { _ = s.db.Close() })

	for _, want := range []struct {
		id       string
		revision int64
	}{
		{"noid:1", 1},
		{"evt-2", 3},
		{"evt-1", 5},
	} {
		var got int64
		if err := s.db.QueryRow(`SELECT source_revision FROM events WHERE event_id = ?`, want.id).Scan(&got); err != nil {
			t.Fatalf("read imported revision %s: %v", want.id, err)
		}
		if got != want.revision {
			t.Fatalf("imported %s revision=%d, want %d", want.id, got, want.revision)
		}
	}
	high, generation := historyMeta(t, s.db)
	if high != 5 || generation != 1 {
		t.Fatalf("imported history_meta=(%d,%d), want (5,1)", high, generation)
	}
}

func TestSQLiteHistory_RolledBackWriteDoesNotAdvanceWatermark(t *testing.T) {
	s := newSQLiteTestStoreStopped(t)
	tx, err := s.db.Begin()
	if err != nil {
		t.Fatalf("begin: %v", err)
	}
	if err := applyHistoryRecord(tx, protocol.EventJSON{
		EventID: "rolled-back", Kind: protocol.KindPresent, At: time.Now().UTC().Format(time.RFC3339Nano),
	}); err != nil {
		t.Fatalf("apply: %v", err)
	}
	if err := tx.Rollback(); err != nil {
		t.Fatalf("rollback: %v", err)
	}
	high, generation := historyMeta(t, s.db)
	if high != 0 || generation != 1 {
		t.Fatalf("history_meta after rollback=(%d,%d), want (0,1)", high, generation)
	}
	if got := sqliteCount(t, s, `SELECT COUNT(*) FROM events`); got != 0 {
		t.Fatalf("rolled-back events=%d, want 0", got)
	}
}

func TestSQLiteHistory_RetentionGenerationAndWatermarkSurviveRestart(t *testing.T) {
	dir := t.TempDir()
	dbPath := filepath.Join(dir, "events.db")
	s, err := newSQLiteEventStore(dbPath, "", testLogger())
	if err != nil {
		t.Fatalf("open store: %v", err)
	}
	now := time.Now().UTC()
	for i := 0; i < 3; i++ {
		applyHistoryRecordCommitted(t, s.db, protocol.EventJSON{
			EventID: "retain-" + string(rune('a'+i)), Kind: protocol.KindPresent,
			At: now.Add(time.Duration(i) * time.Second).Format(time.RFC3339Nano),
		})
	}
	highBefore, generationBefore := historyMeta(t, s.db)
	if err := s.retainPolicy(context.Background(), nil, now.Add(48*time.Hour), 24*time.Hour, 10); err != nil {
		t.Fatalf("retain events: %v", err)
	}
	highAfter, generationAfter := historyMeta(t, s.db)
	if highAfter != highBefore || generationAfter != generationBefore+1 {
		t.Fatalf("after event retention meta=(%d,%d), want (%d,%d)", highAfter, generationAfter, highBefore, generationBefore+1)
	}

	// A journal-only cleanup must not claim that the retained event set changed.
	if _, err := s.db.Exec(`INSERT INTO amendments(seq, event_id, at, source, payload) VALUES(?, 'orphan', ?, 'import', '{}')`, highBefore, normalizeHistoryAt(now.Format(time.RFC3339Nano))); err != nil {
		t.Fatalf("insert orphan journal row: %v", err)
	}
	if err := s.retainPolicy(context.Background(), nil, now.Add(48*time.Hour), 24*time.Hour, 10); err != nil {
		t.Fatalf("journal-only retain: %v", err)
	}
	_, generationAfterJournal := historyMeta(t, s.db)
	if generationAfterJournal != generationAfter {
		t.Fatalf("journal-only cleanup advanced generation %d -> %d", generationAfter, generationAfterJournal)
	}
	if err := s.db.Close(); err != nil {
		t.Fatalf("close store: %v", err)
	}

	reopened, err := newSQLiteEventStore(dbPath, "", testLogger())
	if err != nil {
		t.Fatalf("reopen store: %v", err)
	}
	defer reopened.db.Close()
	highRestarted, generationRestarted := historyMeta(t, reopened.db)
	if highRestarted != highBefore || generationRestarted != generationAfter {
		t.Fatalf("restart meta=(%d,%d), want (%d,%d)", highRestarted, generationRestarted, highBefore, generationAfter)
	}
}

func TestSQLiteHistory_RevisionScanUsesIndex(t *testing.T) {
	s := newSQLiteTestStoreStopped(t)
	rows, err := s.db.Query(`EXPLAIN QUERY PLAN
		SELECT event_id FROM events
		WHERE source_revision > ?
		ORDER BY source_revision ASC, event_id ASC
		LIMIT ?`, 0, 500)
	if err != nil {
		t.Fatalf("explain revision scan: %v", err)
	}
	defer rows.Close()
	var plan []string
	for rows.Next() {
		var id, parent, notused int
		var detail string
		if err := rows.Scan(&id, &parent, &notused, &detail); err != nil {
			t.Fatalf("scan query plan: %v", err)
		}
		plan = append(plan, detail)
	}
	joined := strings.Join(plan, " | ")
	if !strings.Contains(joined, "events_source_revision") {
		t.Fatalf("revision scan does not use events_source_revision: %s", joined)
	}
}

func TestSQLiteHistory_MobileDetailLookupUsesPrimaryKeyIndex(t *testing.T) {
	s := newSQLiteTestStoreStopped(t)
	rows, err := s.db.Query(`EXPLAIN QUERY PLAN
		SELECT event_id FROM events
		WHERE event_id = ? AND event_key = ? AND event_id NOT GLOB 'noid:*'`, "event-1", "ZXZlbnQtMQ")
	if err != nil {
		t.Fatalf("explain mobile detail lookup: %v", err)
	}
	defer rows.Close()
	var plan []string
	for rows.Next() {
		var id, parent, notused int
		var detail string
		if err := rows.Scan(&id, &parent, &notused, &detail); err != nil {
			t.Fatalf("scan query plan: %v", err)
		}
		plan = append(plan, detail)
	}
	joined := strings.Join(plan, " | ")
	if !strings.Contains(joined, "sqlite_autoindex_events_1") {
		t.Fatalf("mobile detail lookup does not use events primary key: %s", joined)
	}
}
