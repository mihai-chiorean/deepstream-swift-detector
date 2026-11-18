package main

import (
	"encoding/json"
	"os"
	"path/filepath"
	"reflect"
	"strings"
	"testing"
	"time"

	"github.com/mihai-chiorean/deepstream-swift-detector/notifier/protocol"
)

// importFixture builds the import golden fixture: originals, a pin amendment,
// a description amendment, a routine edge, and a legacy record with no
// event_id, plus one malformed line the scanner must tolerate.
func importFixture(t *testing.T, dir string) (string, []protocol.EventJSON) {
	t.Helper()
	// Relative to now so the fixture stays inside the store's 30-day retention.
	base := time.Now().UTC().Add(-time.Hour).Truncate(time.Second)
	records := []protocol.EventJSON{
		// Legacy no-id record first (foldKey position 0).
		{Kind: protocol.KindGone, StreamID: "driveway/bike",
			Metadata: map[string]string{"legacy": "1"},
			At:       base.Format(time.RFC3339Nano)},
		// Alert original with clip range.
		{EventID: "evt-1", Kind: protocol.KindPresent, StreamID: "driveway/person",
			Metadata: map[string]string{"alert": alertTamper, clipMetaT1: base.Format(time.RFC3339), "path": "posture"},
			At:       base.Add(time.Minute).Format(time.RFC3339Nano), EMA: 0.8, Raw: 1, Sequence: 5, ConfigRev: "r3"},
		// Routine edge.
		{EventID: "evt-2", Kind: protocol.KindPresent, StreamID: "driveway/bike",
			Metadata: map[string]string{}, At: base.Add(2 * time.Minute).Format(time.RFC3339Nano)},
		// Pin amendment for evt-1.
		{EventID: "evt-1", Kind: protocol.KindPresent, StreamID: "driveway/person",
			Metadata: map[string]string{clipMetaPinned: "true", clipMetaPinnedPath: "/data/events/evt-1.mp4"},
			At:       base.Add(3 * time.Minute).Format(time.RFC3339Nano)},
		// Description amendment for evt-1.
		{EventID: "evt-1", Kind: protocol.KindPresent, StreamID: "driveway/person",
			Metadata: map[string]string{descMetaText: "a person crouching", descMetaModel: "qwen2-vl"},
			At:       base.Add(4 * time.Minute).Format(time.RFC3339Nano)},
	}
	path := filepath.Join(dir, "events.jsonl")
	writeJSONL(t, path, records)
	f, err := os.OpenFile(path, os.O_APPEND|os.O_WRONLY, 0o644)
	if err != nil {
		t.Fatalf("append malformed line: %v", err)
	}
	if _, err := f.WriteString("{not json}\n"); err != nil {
		t.Fatalf("write malformed line: %v", err)
	}
	if err := f.Close(); err != nil {
		t.Fatalf("close fixture: %v", err)
	}
	return path, records
}

func TestSQLiteImport_GoldenFixtureMatchesFoldByID(t *testing.T) {
	dir := t.TempDir()
	jsonlPath, records := importFixture(t, dir)
	dbPath := filepath.Join(dir, "events.db")
	s, err := newSQLiteEventStore(dbPath, jsonlPath, testLogger())
	if err != nil {
		t.Fatalf("newSQLiteEventStore: %v", err)
	}
	t.Cleanup(func() { _ = s.db.Close() })

	// The frozen source: renamed only after the successful commit.
	if _, err := os.Stat(jsonlPath); !os.IsNotExist(err) {
		t.Fatal("source jsonl still present after successful import")
	}
	if _, err := os.Stat(jsonlPath + historyMigratedSuffix); err != nil {
		t.Fatalf("events.jsonl.migrated missing: %v", err)
	}

	// Journal: one row per parseable record, in file order, tagged import,
	// payload byte-identical to the record's JSON.
	rows, err := s.db.Query(`SELECT event_id, source, payload FROM amendments ORDER BY seq ASC`)
	if err != nil {
		t.Fatalf("read journal: %v", err)
	}
	var journal []struct{ id, source, payload string }
	for rows.Next() {
		var r struct{ id, source, payload string }
		if err := rows.Scan(&r.id, &r.source, &r.payload); err != nil {
			t.Fatalf("scan journal: %v", err)
		}
		journal = append(journal, r)
	}
	rows.Close()
	if len(journal) != len(records) {
		t.Fatalf("journal rows=%d, want %d", len(journal), len(records))
	}
	for i, r := range journal {
		if r.source != amendSourceImport {
			t.Fatalf("journal row %d source=%q, want import", i, r.source)
		}
		want, _ := json.Marshal(records[i])
		if r.payload != string(want) {
			t.Fatalf("journal row %d payload=%s, want %s", i, r.payload, want)
		}
	}

	// Materialized fold: byte-match the foldByID oracle. foldByID's advanced
	// At maps to updated_at; the row's own at is the ORIGINAL record's time.
	folded, order := foldByID(records)
	if got := sqliteCount(t, s, `SELECT COUNT(*) FROM events`); got != len(order) {
		t.Fatalf("events rows=%d, want %d folded", got, len(order))
	}

	// evt-1: identity from the original, metadata from the full fold.
	oracle := folded["evt-1"]
	var (
		at, kind, stream, configRev, metadata, updatedAt string
		isAlert, described                               int
		ema, raw                                         float64
		seqNo                                            int64
	)
	err = s.db.QueryRow(`SELECT at, kind, stream, is_alert, described, updated_at, ema, raw, sequence, config_rev, metadata
		FROM events WHERE event_id = 'evt-1'`).
		Scan(&at, &kind, &stream, &isAlert, &described, &updatedAt, &ema, &raw, &seqNo, &configRev, &metadata)
	if err != nil {
		t.Fatalf("read evt-1: %v", err)
	}
	if at != normalizeHistoryAt(records[1].At) {
		t.Fatalf("evt-1 at=%q, want original %q", at, normalizeHistoryAt(records[1].At))
	}
	if updatedAt != normalizeHistoryAt(oracle.At) {
		t.Fatalf("evt-1 updated_at=%q, want folded newest %q", updatedAt, normalizeHistoryAt(oracle.At))
	}
	if kind != oracle.Kind || stream != oracle.StreamID || ema != oracle.EMA || raw != oracle.Raw ||
		uint64(seqNo) != oracle.Sequence || configRev != oracle.ConfigRev {
		t.Fatalf("evt-1 identity differs from foldByID seed: %s %s %g %g %d %s", kind, stream, ema, raw, seqNo, configRev)
	}
	gotMD := unmarshalHistoryMetadata(metadata)
	if !reflect.DeepEqual(gotMD, oracle.Metadata) {
		t.Fatalf("evt-1 folded metadata\n got: %v\nwant: %v", gotMD, oracle.Metadata)
	}
	if isAlert != 1 || described != 1 {
		t.Fatalf("evt-1 flags is_alert=%d described=%d, want 1/1", isAlert, described)
	}

	// The no-id record: a singleton under noid:<its journal seq> (position 0
	// in the file → journal seq 1), served with event_id "".
	if got := sqliteCount(t, s, `SELECT COUNT(*) FROM events WHERE event_id = 'noid:1'`); got != 1 {
		t.Fatal("legacy no-id record not materialized under noid:<seq>")
	}
	events := serveHistoryJSON(t, s, "/api/events/history?since="+time.Now().UTC().Add(-24*time.Hour).Format(time.RFC3339))
	var legacyServed bool
	for _, ev := range events {
		if ev.Metadata["legacy"] == "1" {
			legacyServed = true
			if ev.EventID != "" {
				t.Fatalf("legacy record served with event_id=%q, want empty", ev.EventID)
			}
		}
	}
	if !legacyServed {
		t.Fatal("legacy no-id record missing from served history")
	}

	// A PATCH can never address the synthetic keyspace.
	if _, ok := s.newestRecord("noid:1"); ok {
		t.Fatal("synthetic noid key reachable through newestRecord")
	}

	// Idempotence: a second boot (jsonl gone, db populated) must not re-import.
	s2, err := newSQLiteEventStore(dbPath, jsonlPath, testLogger())
	if err != nil {
		t.Fatalf("second boot: %v", err)
	}
	if got := sqliteCount(t, s2, `SELECT COUNT(*) FROM amendments`); got != len(records) {
		t.Fatalf("second boot changed journal rows: %d", got)
	}
	_ = s2.db.Close()

	// A jsonl file reappearing next to a populated db is left alone: no
	// re-import, no rename.
	writeJSONL(t, jsonlPath, records[:1])
	s3, err := newSQLiteEventStore(dbPath, jsonlPath, testLogger())
	if err != nil {
		t.Fatalf("third boot: %v", err)
	}
	if got := sqliteCount(t, s3, `SELECT COUNT(*) FROM amendments`); got != len(records) {
		t.Fatalf("populated db re-imported: journal rows=%d", got)
	}
	if _, err := os.Stat(jsonlPath); err != nil {
		t.Fatal("stray jsonl was renamed despite populated db")
	}
	_ = s3.db.Close()
}

// TestSQLiteImport_FailureLeavesSourceAndRetries: a failed import must leave
// the source un-renamed, fail the constructor (history disabled, loudly), and
// retry cleanly at the next boot once the source is readable.
func TestSQLiteImport_FailureLeavesSourceAndRetries(t *testing.T) {
	dir := t.TempDir()
	jsonlPath := filepath.Join(dir, "events.jsonl")
	// A directory at the source path makes the scan fail after open.
	if err := os.Mkdir(jsonlPath, 0o755); err != nil {
		t.Fatalf("mkdir: %v", err)
	}
	dbPath := filepath.Join(dir, "events.db")
	if _, err := newSQLiteEventStore(dbPath, jsonlPath, testLogger()); err == nil {
		t.Fatal("constructor succeeded despite unreadable import source")
	}
	if _, err := os.Stat(jsonlPath + historyMigratedSuffix); !os.IsNotExist(err) {
		t.Fatal("failed import renamed the source")
	}

	// Replace with a real log: the empty-events guard retries the import.
	if err := os.Remove(jsonlPath); err != nil {
		t.Fatalf("remove dir: %v", err)
	}
	records := []protocol.EventJSON{{EventID: "retry-1", Kind: protocol.KindGone,
		At: time.Now().UTC().Format(time.RFC3339Nano)}}
	writeJSONL(t, jsonlPath, records)
	s, err := newSQLiteEventStore(dbPath, jsonlPath, testLogger())
	if err != nil {
		t.Fatalf("retry boot: %v", err)
	}
	t.Cleanup(func() { _ = s.db.Close() })
	if got := sqliteCount(t, s, `SELECT COUNT(*) FROM events WHERE event_id = 'retry-1'`); got != 1 {
		t.Fatal("import did not retry after a failed first attempt")
	}
	if _, err := os.Stat(jsonlPath + historyMigratedSuffix); err != nil {
		t.Fatal("successful retry did not freeze the source")
	}
}

// TestExportHistoryJSONL: the -export-jsonl escape hatch replays the journal's
// payload column in seq order — the append-a-correction stream the previous
// image can fold — and refuses to overwrite an existing file.
func TestExportHistoryJSONL(t *testing.T) {
	s := newSQLiteTestStore(t)
	now := time.Now().UTC()
	orig := protocol.EventJSON{EventID: "exp-1", Kind: protocol.KindPresent, StreamID: "driveway/person",
		Metadata: map[string]string{"alert": alertTamper}, At: now.Format(time.RFC3339Nano)}
	amend := protocol.EventJSON{EventID: "exp-1", Kind: protocol.KindPresent,
		Metadata: map[string]string{descMetaText: "described"}, At: now.Add(time.Second).Format(time.RFC3339Nano)}
	s.appendJSON(orig)
	s.appendJSON(amend)
	waitSQLiteDrained(t, s)
	s.Stop()

	outPath := filepath.Join(t.TempDir(), "events.jsonl")
	if err := exportHistoryJSONL(s.path, outPath, testLogger()); err != nil {
		t.Fatalf("export: %v", err)
	}
	raw, err := os.ReadFile(outPath)
	if err != nil {
		t.Fatalf("read export: %v", err)
	}
	lines := strings.Split(strings.TrimRight(string(raw), "\n"), "\n")
	if len(lines) != 2 {
		t.Fatalf("export lines=%d, want 2", len(lines))
	}
	for i, want := range []protocol.EventJSON{orig, amend} {
		wantJSON, _ := json.Marshal(want)
		if lines[i] != string(wantJSON) {
			t.Fatalf("export line %d=%s, want %s", i, lines[i], wantJSON)
		}
	}
	// The old store must fold the export exactly as it folded the live stream.
	folded, order := foldByID([]protocol.EventJSON{orig, amend})
	if len(order) != 1 || folded["exp-1"].Metadata[descMetaText] != "described" {
		t.Fatal("exported stream does not fold to the described record")
	}

	if err := exportHistoryJSONL(s.path, outPath, testLogger()); err == nil {
		t.Fatal("export overwrote an existing file")
	}
}
