package main

import (
	"database/sql"
	"fmt"
)

// initializeHistoryDB creates the current schema or migrates a supported older
// schema in one transaction. user_version is advanced last, so a failed
// ALTER/backfill never advertises a schema that was only partly applied.
func initializeHistoryDB(db *sql.DB, schemaVer int) error {
	tx, err := db.Begin()
	if err != nil {
		return fmt.Errorf("begin history schema migration: %w", err)
	}
	defer func() { _ = tx.Rollback() }()

	switch schemaVer {
	case 0:
		var existing int
		if err := tx.QueryRow(`SELECT COUNT(*) FROM sqlite_master WHERE type = 'table' AND name = 'events'`).Scan(&existing); err != nil {
			return fmt.Errorf("probe unversioned history schema: %w", err)
		}
		if existing == 0 {
			if _, err := tx.Exec(historyDBSchema); err != nil {
				return fmt.Errorf("create history schema: %w", err)
			}
			if err := insertInitialHistoryMeta(tx); err != nil {
				return err
			}
		} else if err := migrateHistoryDBV1ToV2(tx); err != nil {
			// A v1 process could create the tables and die before stamping
			// user_version. Treat that recoverable shape as v1.
			return err
		} else if err := migrateHistoryDBV2ToV3(tx); err != nil {
			return err
		} else if err := migrateHistoryDBV3ToV4(tx); err != nil {
			return err
		}
	case 1:
		if err := migrateHistoryDBV1ToV2(tx); err != nil {
			return err
		}
		if err := migrateHistoryDBV2ToV3(tx); err != nil {
			return err
		}
		if err := migrateHistoryDBV3ToV4(tx); err != nil {
			return err
		}
	case 2:
		if err := validateHistoryDBV2(tx); err != nil {
			return err
		}
		if err := migrateHistoryDBV2ToV3(tx); err != nil {
			return err
		}
		if err := migrateHistoryDBV3ToV4(tx); err != nil {
			return err
		}
	case 3:
		if err := validateHistoryDBV2(tx); err != nil {
			return err
		}
		if err := validateHistoryDBV3(tx); err != nil {
			return err
		}
		if err := migrateHistoryDBV3ToV4(tx); err != nil {
			return err
		}
	case historyDBSchemaVersion:
		// A stamped database must be self-consistent. Never repair or recreate
		// metadata here: resetting its watermark could make retained events look
		// like a complete empty source snapshot and reuse an old composite token.
		if err := validateHistoryDBV2(tx); err != nil {
			return err
		}
		if err := validateHistoryDBV3(tx); err != nil {
			return err
		}
		if err := validateHistoryDBV4(tx); err != nil {
			return err
		}
	default:
		return fmt.Errorf("history schema v%d cannot be migrated by v%d", schemaVer, historyDBSchemaVersion)
	}

	if schemaVer < historyDBSchemaVersion {
		if _, err := tx.Exec(`PRAGMA user_version = 4`); err != nil {
			return fmt.Errorf("stamp history schema version: %w", err)
		}
	}
	if err := tx.Commit(); err != nil {
		return fmt.Errorf("commit history schema migration: %w", err)
	}
	return nil
}

// migrateHistoryDBV3ToV4 materializes occurrence-time provenance on each
// folded event. The append-only journal remains the audit record, but serving
// paths no longer rescan it to distinguish native records from legacy imports.
// The partial index makes the one-time correlated backfill an indexed lookup;
// the migration transaction and version-last stamp preserve retry/rollback
// safety if the device loses power before commit.
func migrateHistoryDBV3ToV4(tx *sql.Tx) error {
	if _, err := tx.Exec(`
		ALTER TABLE events ADD COLUMN occurrence_exact INTEGER NOT NULL DEFAULT 0
		  CHECK (occurrence_exact IN (0, 1));
		CREATE INDEX amendments_original_event
		  ON amendments(event_id) WHERE source = 'original';
		UPDATE events
		SET occurrence_exact = CASE
		  WHEN event_id NOT GLOB 'noid:*'
		   AND EXISTS (
		     SELECT 1 FROM amendments a
		     WHERE a.event_id = events.event_id AND a.source = 'original'
		   )
		  THEN 1 ELSE 0
		END;
	`); err != nil {
		return fmt.Errorf("materialize history occurrence provenance: %w", err)
	}
	return validateHistoryDBV4(tx)
}

func validateHistoryDBV4(tx *sql.Tx) error {
	var invalid int
	if err := tx.QueryRow(`
		SELECT COUNT(*) FROM events
		WHERE occurrence_exact IS NULL OR occurrence_exact NOT IN (0, 1)
	`).Scan(&invalid); err != nil {
		return fmt.Errorf("validate history occurrence provenance: %w", err)
	}
	if invalid != 0 {
		return fmt.Errorf("validate history occurrence provenance: %d invalid rows", invalid)
	}
	return nil
}

func migrateHistoryDBV2ToV3(tx *sql.Tx) error {
	if _, err := tx.Exec(`ALTER TABLE events ADD COLUMN event_key TEXT`); err != nil {
		return fmt.Errorf("add history event key: %w", err)
	}
	rows, err := tx.Query(`SELECT event_id FROM events`)
	if err != nil {
		return fmt.Errorf("read history event identities: %w", err)
	}
	var eventIDs []string
	for rows.Next() {
		var eventID string
		if err := rows.Scan(&eventID); err != nil {
			_ = rows.Close()
			return fmt.Errorf("scan history event identity: %w", err)
		}
		eventIDs = append(eventIDs, eventID)
	}
	if err := rows.Err(); err != nil {
		_ = rows.Close()
		return fmt.Errorf("read history event identities: %w", err)
	}
	if err := rows.Close(); err != nil {
		return fmt.Errorf("close history event identities: %w", err)
	}
	for _, eventID := range eventIDs {
		eventKey, err := historyV2EventKey(eventID)
		if err != nil {
			return fmt.Errorf("encode history event identity: %w", err)
		}
		if _, err := tx.Exec(`UPDATE events SET event_key = ? WHERE event_id = ?`, eventKey, eventID); err != nil {
			return fmt.Errorf("backfill history event key: %w", err)
		}
	}
	if _, err := tx.Exec(`CREATE UNIQUE INDEX events_occurrence ON events(at DESC, event_key ASC)`); err != nil {
		return fmt.Errorf("index history occurrence order: %w", err)
	}
	return validateHistoryDBV3(tx)
}

func validateHistoryDBV3(tx *sql.Tx) error {
	var invalid int
	if err := tx.QueryRow(`SELECT COUNT(*) FROM events WHERE event_key IS NULL OR event_key = ''`).Scan(&invalid); err != nil {
		return fmt.Errorf("validate history event keys: %w", err)
	}
	if invalid != 0 {
		return fmt.Errorf("validate history event keys: %d invalid rows", invalid)
	}
	return nil
}

func insertInitialHistoryMeta(tx *sql.Tx) error {
	if _, err := tx.Exec(`
		INSERT INTO history_meta(id, source_high_watermark, retention_generation)
		VALUES(1, 0, 1)
	`); err != nil {
		return fmt.Errorf("initialize history metadata: %w", err)
	}
	return nil
}

func validateHistoryDBV2(tx *sql.Tx) error {
	rows, err := tx.Query(`SELECT id, source_high_watermark, retention_generation FROM history_meta`)
	if err != nil {
		return fmt.Errorf("validate history metadata: %w", err)
	}
	defer rows.Close()
	var id, highWatermark, retentionGeneration int64
	if !rows.Next() {
		if err := rows.Err(); err != nil {
			return fmt.Errorf("validate history metadata: %w", err)
		}
		return fmt.Errorf("validate history metadata: singleton missing")
	}
	if err := rows.Scan(&id, &highWatermark, &retentionGeneration); err != nil {
		return fmt.Errorf("validate history metadata row: %w", err)
	}
	if rows.Next() {
		return fmt.Errorf("validate history metadata: expected exactly one row")
	}
	if err := rows.Err(); err != nil {
		return fmt.Errorf("validate history metadata: %w", err)
	}
	if err := rows.Close(); err != nil {
		return fmt.Errorf("close history metadata validation rows: %w", err)
	}
	if id != 1 || highWatermark < 0 || retentionGeneration < 1 {
		return fmt.Errorf("validate history metadata: invalid singleton id=%d watermark=%d generation=%d", id, highWatermark, retentionGeneration)
	}

	var minRevision, maxRevision int64
	if err := tx.QueryRow(`
		SELECT COALESCE(MIN(source_revision), 0), COALESCE(MAX(source_revision), 0)
		FROM events
	`).Scan(&minRevision, &maxRevision); err != nil {
		return fmt.Errorf("validate history revisions: %w", err)
	}
	if minRevision < 0 {
		return fmt.Errorf("validate history revisions: negative source revision %d", minRevision)
	}
	if highWatermark < maxRevision {
		return fmt.Errorf("validate history metadata: watermark %d is behind retained source revision %d", highWatermark, maxRevision)
	}
	var maxAllocatedRevision int64
	if err := tx.QueryRow(`
		SELECT MAX(
		  COALESCE((SELECT MAX(seq) FROM amendments), 0),
		  COALESCE((SELECT seq FROM sqlite_sequence WHERE name = 'amendments'), 0)
		)
	`).Scan(&maxAllocatedRevision); err != nil {
		return fmt.Errorf("validate allocated history revisions: %w", err)
	}
	if highWatermark != maxAllocatedRevision {
		return fmt.Errorf("validate history metadata: watermark %d does not match allocated source revision %d", highWatermark, maxAllocatedRevision)
	}
	return nil
}

func migrateHistoryDBV1ToV2(tx *sql.Tx) error {
	if _, err := tx.Exec(`ALTER TABLE events ADD COLUMN source_revision INTEGER NOT NULL DEFAULT 0`); err != nil {
		return fmt.Errorf("add history source revision: %w", err)
	}
	if _, err := tx.Exec(`CREATE INDEX events_source_revision ON events(source_revision, event_id)`); err != nil {
		return fmt.Errorf("index history source revision: %w", err)
	}
	if _, err := tx.Exec(`
		CREATE TABLE history_meta (
		  id                    INTEGER PRIMARY KEY CHECK (id = 1),
		  source_high_watermark INTEGER NOT NULL CHECK (source_high_watermark >= 0),
		  retention_generation  INTEGER NOT NULL CHECK (retention_generation >= 1)
		);
		INSERT INTO history_meta(id, source_high_watermark, retention_generation) VALUES(1, 0, 1);
	`); err != nil {
		return fmt.Errorf("create history metadata: %w", err)
	}

	// Every retained ordinary row takes the latest journal sequence for its
	// event identity. A legacy no-id row is already keyed by its original
	// journal sequence, which remains stable even if its journal row was
	// removed by an interrupted old retention pass.
	if _, err := tx.Exec(`
		UPDATE events
		SET source_revision = CASE
		  WHEN event_id GLOB 'noid:[0-9]*'
		    THEN CAST(substr(event_id, length('noid:') + 1) AS INTEGER)
		  ELSE COALESCE((SELECT MAX(a.seq) FROM amendments a WHERE a.event_id = events.event_id), 0)
		END
	`); err != nil {
		return fmt.Errorf("backfill history source revisions: %w", err)
	}

	// Repair the old fold's last-write timestamp semantics while migrating:
	// source_revision records write order; updated_at is the chronological
	// maximum event/amendment timestamp and can no longer regress on a
	// backdated retry. This comparison must be parsed rather than lexical:
	// RFC3339Nano permits variable fractional width, so ...00Z sorts after the
	// chronologically later ...00.5Z as plain SQLite TEXT.
	if err := backfillMonotonicHistoryUpdatedAt(tx); err != nil {
		return err
	}

	// sqlite_sequence is the non-regressing authority after journal retention:
	// AUTOINCREMENT never reuses a deleted high sequence. Folded revisions are
	// included for recovery from a partially-completed historic cleanup.
	if _, err := tx.Exec(`
		UPDATE history_meta
		SET source_high_watermark = MAX(
		  source_high_watermark,
		  COALESCE((SELECT MAX(seq) FROM amendments), 0),
		  COALESCE((SELECT MAX(source_revision) FROM events), 0),
		  COALESCE((SELECT seq FROM sqlite_sequence WHERE name = 'amendments'), 0)
		)
		WHERE id = 1
	`); err != nil {
		return fmt.Errorf("seed history high watermark: %w", err)
	}
	return nil
}

func backfillMonotonicHistoryUpdatedAt(tx *sql.Tx) error {
	rows, err := tx.Query(`
		SELECT e.event_id, e.updated_at, a.at
		FROM events e
		JOIN amendments a ON a.event_id = e.event_id
		WHERE e.event_id NOT GLOB 'noid:*'
		ORDER BY e.event_id, a.seq
	`)
	if err != nil {
		return fmt.Errorf("read history timestamps for backfill: %w", err)
	}
	latest := make(map[string]string)
	for rows.Next() {
		var eventID, updatedAt, amendmentAt string
		if err := rows.Scan(&eventID, &updatedAt, &amendmentAt); err != nil {
			_ = rows.Close()
			return fmt.Errorf("scan history timestamp for backfill: %w", err)
		}
		if previous, ok := latest[eventID]; ok {
			latest[eventID] = monotonicHistoryAt(previous, amendmentAt)
		} else {
			latest[eventID] = monotonicHistoryAt(updatedAt, amendmentAt)
		}
	}
	if err := rows.Err(); err != nil {
		_ = rows.Close()
		return fmt.Errorf("read history timestamps for backfill: %w", err)
	}
	if err := rows.Close(); err != nil {
		return fmt.Errorf("close history timestamp backfill rows: %w", err)
	}
	for eventID, updatedAt := range latest {
		if _, err := tx.Exec(`UPDATE events SET updated_at = ? WHERE event_id = ?`, updatedAt, eventID); err != nil {
			return fmt.Errorf("backfill monotonic history timestamp for %q: %w", eventID, err)
		}
	}
	return nil
}

func advanceHistoryHighWatermark(tx *sql.Tx, revision int64) error {
	res, err := tx.Exec(`
		UPDATE history_meta
		SET source_high_watermark = MAX(source_high_watermark, ?)
		WHERE id = 1
	`, revision)
	if err != nil {
		return fmt.Errorf("advance history high watermark: %w", err)
	}
	rows, err := res.RowsAffected()
	if err != nil {
		return fmt.Errorf("check history high watermark: %w", err)
	}
	if rows != 1 {
		return fmt.Errorf("advance history high watermark: metadata singleton missing")
	}
	return nil
}
