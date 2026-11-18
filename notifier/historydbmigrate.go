// historydbmigrate.go — the one-shot JSONL → SQLite import
// that runs at first boot with EVENTS_HISTORY_BACKEND=sqlite, and the
// -export-jsonl rollback escape hatch that re-emits the journal as JSONL.
package main

import (
	"bufio"
	"database/sql"
	"encoding/json"
	"errors"
	"fmt"
	"log/slog"
	"os"
	"time"

	"github.com/mihai-chiorean/deepstream-swift-detector/notifier/protocol"
)

// historyMigratedSuffix marks the frozen legacy log after a successful import.
// The file is kept as the rollback artifact: renaming it back to events.jsonl
// restores the JSONL history.
const historyMigratedSuffix = ".migrated"

// importLegacyJSONL imports the JSONL log via scanHistory and foldByID: each
// parseable record becomes a journal row (source=import, file order) and the
// fold becomes events rows with the original `at`.
//
// It runs only while the events table is empty, in one transaction, and
// renames the source to events.jsonl.migrated only after commit, so a crash
// either retries at next boot or has already finished.
func (s *sqliteEventStore) importLegacyJSONL(jsonlPath string) error {
	if _, err := os.Stat(jsonlPath); err != nil {
		if errors.Is(err, os.ErrNotExist) {
			return nil // nothing to import
		}
		return fmt.Errorf("probe legacy history: %w", err)
	}
	var existing int
	if err := s.db.QueryRow(`SELECT COUNT(*) FROM events`).Scan(&existing); err != nil {
		return fmt.Errorf("probe events table: %w", err)
	}
	if existing > 0 {
		// Already imported (or live data present): never import twice. The
		// stray legacy file is left alone for the operator.
		return nil
	}

	f, err := os.Open(jsonlPath)
	if err != nil {
		return fmt.Errorf("open legacy history: %w", err)
	}
	records, err := scanHistory(f, time.Time{})
	closeErr := f.Close()
	if err != nil {
		return fmt.Errorf("scan legacy history: %w", err)
	}
	if closeErr != nil {
		return fmt.Errorf("close legacy history: %w", closeErr)
	}

	tx, err := s.db.Begin()
	if err != nil {
		return fmt.Errorf("begin import: %w", err)
	}
	defer func() { _ = tx.Rollback() }()

	// Journal every raw record in file order (the append order IS the
	// chronological authority, exactly as foldByID documents).
	seqs := make([]int64, len(records))
	latestRevision := make(map[string]int64, len(records))
	latestAt := make(map[string]string, len(records))
	for i, ev := range records {
		payload, mErr := json.Marshal(ev)
		if mErr != nil {
			return fmt.Errorf("marshal import record %d: %w", i, mErr)
		}
		res, iErr := tx.Exec(
			`INSERT INTO amendments(event_id, at, source, payload) VALUES(?,?,?,?)`,
			ev.EventID, normalizeHistoryAt(ev.At), amendSourceImport, string(payload),
		)
		if iErr != nil {
			return fmt.Errorf("journal import record %d: %w", i, iErr)
		}
		if seqs[i], iErr = res.LastInsertId(); iErr != nil {
			return fmt.Errorf("import journal seq: %w", iErr)
		}
		key := foldKey(ev, i)
		latestRevision[key] = seqs[i]
		normAt := normalizeHistoryAt(ev.At)
		if previous, ok := latestAt[key]; ok {
			latestAt[key] = monotonicHistoryAt(previous, normAt)
		} else {
			latestAt[key] = normAt
		}
	}

	// Materialize the fold. foldByID seeds identity from the first record per
	// id and advances its At to the newest contributor — which is precisely
	// updated_at in the new schema; the row's `at` comes from the first record.
	folded, orderKeys := foldByID(records)
	firstIdx := make(map[string]int, len(folded))
	for i, ev := range records {
		key := foldKey(ev, i)
		if _, ok := firstIdx[key]; !ok {
			firstIdx[key] = i
		}
	}
	for _, key := range orderKeys {
		fe := folded[key]
		first := records[firstIdx[key]]
		rowKey := fe.EventID
		if rowKey == "" {
			// Legacy no-id record: a distinct singleton under its own journal
			// seq, mirroring foldKey's per-position key.
			rowKey = noIDKeyPrefix + fmt.Sprintf("%d", seqs[firstIdx[key]])
		}
		mdJSON, mErr := json.Marshal(fe.Metadata)
		if mErr != nil {
			return fmt.Errorf("marshal folded metadata: %w", mErr)
		}
		eventKey, keyErr := historyV2EventKey(rowKey)
		if keyErr != nil {
			return fmt.Errorf("encode imported event key %q: %w", rowKey, keyErr)
		}
		if _, iErr := tx.Exec(
			`INSERT INTO events(event_id, event_key, at, kind, stream, is_alert, described, updated_at, source_revision, occurrence_exact, ema, raw, sequence, config_rev, metadata)
			 VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)`,
			rowKey, eventKey, normalizeHistoryAt(first.At), fe.Kind, fe.StreamID,
			boolToInt(isAlertClass(fe)), boolToInt(hasDescription(fe)),
			latestAt[key], latestRevision[key], 0, fe.EMA, fe.Raw, int64(fe.Sequence), fe.ConfigRev, string(mdJSON),
		); iErr != nil {
			return fmt.Errorf("materialize folded event %q: %w", rowKey, iErr)
		}
	}
	if len(seqs) > 0 {
		if err := advanceHistoryHighWatermark(tx, seqs[len(seqs)-1]); err != nil {
			return fmt.Errorf("import high watermark: %w", err)
		}
	}
	if err := tx.Commit(); err != nil {
		return fmt.Errorf("commit import: %w", err)
	}

	// Freeze the source only after the durable commit. A failed rename is not
	// fatal: the populated events table blocks any re-import, and the file
	// stays for the operator.
	migrated := jsonlPath + historyMigratedSuffix
	if err := os.Rename(jsonlPath, migrated); err != nil {
		s.log.Warn("legacy history freeze rename failed", "err", err.Error(), "path", jsonlPath)
	} else {
		s.log.Info("legacy history imported", "records", len(records), "folded", len(orderKeys), "frozen", migrated)
	}
	return nil
}

// exportHistoryJSONL (-export-jsonl) replays the amendments journal in seq
// order as JSONL, which the JSONL store can fold. It refuses to overwrite an
// existing file and writes temp+rename so a partial export never looks
// complete.
func exportHistoryJSONL(dbPath, outPath string, log *slog.Logger) error {
	if _, err := os.Stat(outPath); err == nil {
		return fmt.Errorf("refusing to overwrite existing %s", outPath)
	} else if !errors.Is(err, os.ErrNotExist) {
		return fmt.Errorf("probe export target: %w", err)
	}
	if _, err := os.Stat(dbPath); err != nil {
		return fmt.Errorf("history db: %w", err)
	}
	db, err := sql.Open("sqlite3", historyDBDSN(dbPath))
	if err != nil {
		return fmt.Errorf("open history db: %w", err)
	}
	defer db.Close()

	rows, err := db.Query(`SELECT payload FROM amendments ORDER BY seq ASC`)
	if err != nil {
		return fmt.Errorf("read journal: %w", err)
	}
	defer rows.Close()

	tmp := outPath + ".tmp"
	f, err := os.OpenFile(tmp, os.O_CREATE|os.O_TRUNC|os.O_WRONLY, 0o644)
	if err != nil {
		return fmt.Errorf("open export temp: %w", err)
	}
	w := bufio.NewWriter(f)
	records := 0
	for rows.Next() {
		var payload string
		if err := rows.Scan(&payload); err != nil {
			f.Close()
			return fmt.Errorf("scan journal row: %w", err)
		}
		if _, err := w.WriteString(payload + "\n"); err != nil {
			f.Close()
			return fmt.Errorf("write export: %w", err)
		}
		records++
	}
	if err := rows.Err(); err != nil {
		f.Close()
		return fmt.Errorf("read journal: %w", err)
	}
	if err := w.Flush(); err != nil {
		f.Close()
		return fmt.Errorf("flush export: %w", err)
	}
	if err := f.Sync(); err != nil {
		f.Close()
		return fmt.Errorf("sync export: %w", err)
	}
	if err := f.Close(); err != nil {
		return fmt.Errorf("close export: %w", err)
	}
	if err := os.Rename(tmp, outPath); err != nil {
		return fmt.Errorf("finalize export: %w", err)
	}
	log.Info("history_exported", "records", records, "db", dbPath, "out", outPath)
	return nil
}

// importLostAlertSpill (-import-lost-alerts), run with the notifier stopped,
// re-applies <db>.lost-alerts.jsonl through the normal journal+fold path in one
// transaction, then renames the spill to .recovered.<unix>. The fold is
// idempotent, so a record that also reached the database only adds a journal
// row. A missing spill is a no-op; any error leaves the spill in place.
func importLostAlertSpill(dbPath string, log *slog.Logger) error {
	spill := dbPath + historyLostAlertsSuffix
	f, err := os.Open(spill)
	if err != nil {
		if errors.Is(err, os.ErrNotExist) {
			log.Info("no lost-alerts spill present; nothing to recover", "path", spill)
			return nil
		}
		return fmt.Errorf("open spill: %w", err)
	}
	var records []protocol.EventJSON
	scanner := bufio.NewScanner(f)
	scanner.Buffer(make([]byte, 0, 64*1024), 1024*1024)
	line := 0
	for scanner.Scan() {
		line++
		text := scanner.Text()
		if text == "" {
			continue
		}
		var ev protocol.EventJSON
		if uErr := json.Unmarshal([]byte(text), &ev); uErr != nil {
			_ = f.Close()
			return fmt.Errorf("spill line %d unparseable (inspect by hand before retrying): %w", line, uErr)
		}
		records = append(records, ev)
	}
	scanErr := scanner.Err()
	if cErr := f.Close(); cErr != nil && scanErr == nil {
		scanErr = cErr
	}
	if scanErr != nil {
		return fmt.Errorf("read spill: %w", scanErr)
	}
	if len(records) == 0 {
		log.Info("lost-alerts spill is empty; renaming without import", "path", spill)
		return os.Rename(spill, spill+fmt.Sprintf(".recovered.%d", time.Now().Unix()))
	}

	s, err := newSQLiteEventStore(dbPath, "", log)
	if err != nil {
		return fmt.Errorf("open history db: %w", err)
	}
	defer func() { _ = s.db.Close() }()
	tx, err := s.db.Begin()
	if err != nil {
		return fmt.Errorf("begin recovery: %w", err)
	}
	defer func() { _ = tx.Rollback() }()
	for i, ev := range records {
		if aErr := applyHistoryRecord(tx, ev); aErr != nil {
			return fmt.Errorf("apply spilled record %d (%s): %w", i, ev.EventID, aErr)
		}
	}
	if err := tx.Commit(); err != nil {
		return fmt.Errorf("commit recovery: %w", err)
	}
	recovered := spill + fmt.Sprintf(".recovered.%d", time.Now().Unix())
	if err := os.Rename(spill, recovered); err != nil {
		log.Warn("recovery committed but spill rename failed; remove it by hand", "path", spill, "err", err.Error())
	}
	log.Info("lost_alerts_recovered", "records", len(records), "db", dbPath, "archived", recovered)
	return nil
}
