// ShmCaptureRegistry.swift — detector-side SHM capture lifetime.
//
// Tracks every `/dev/sev-shm/sev-frames-<UUID>.bin` file the detector
// produces and is responsible for deleting it under two paths:
//
//   1. Consumer-done — `DELETE /api/shm/{uuid}` calls `markDone(uuid:)`. The
//      registry removes the file and drops the entry.
//
//   2. TTL fallback — every 30 s the Detector wakes the sweeper, which calls
//      `sweepExpired(nowNs:ttlNs:)`. Entries older than `SHM_CAPTURE_TTL_S`
//      (default 900 s) are removed from disk and the registry.
//
// Producer-side lease writer.
//   On every `register(uuid:path:createdNs:)` call the registry writes a
//   companion `sev-frames-<UUID>.lease` JSON file next to the `.bin`. The
//   shm-janitor uses this file to distinguish live captures (producer still
//   running) from orphaned ones (detector crashed without cleanup). The lease
//   file is kept fresh by an async heartbeat task that calls `utimes(2)` on
//   the file every 30 s for the lifetime of the session. On `markDone()` or
//   `sweepExpired()` the `.lease` file is unlinked alongside the `.bin`.
//
//   Lease JSON schema:
//     {
//       "uuid":           "<uuid-string>",
//       "created_at_ms":  <wall-ms-since-epoch>,
//       "size_bytes":     0,           // populated by C shim after finalize
//       "producer_pid":   <pid>,
//       "ttl_ms":         900000
//     }
//
// Cold-start reconcile:
//   `restoreFromDisk()` is the one place that handles startup recovery. It
//   reads the snapshot JSON, lists the shm directory, and reconciles:
//     - files on disk not in registry  → added with mtime as createdNs
//     - registry entries with no file  → dropped silently (some other tool
//                                        removed the file before we restarted)
//   The resulting state is persisted before the call returns so the next
//   process restart sees the reconciled view.
//
// Concurrency:
//   Implemented as an `actor` so the HTTP handler, the TTL sweeper, and the
//   shm-write hook can all touch the registry without explicit locking. All
//   file I/O happens inside the actor's executor; the call sites are not
//   sensitive to the small synchronous cost.
//
// Persistence:
//   The snapshot file (`/data/spool/shm-registry.json` by default) is written
//   atomically (write `.tmp`, fsync, rename) so an OOM-kill mid-write does
//   not truncate the registry. Writes are throttled to `snapshotIntervalNs`.

#if canImport(Glibc)
    import Glibc
#elseif canImport(Musl)
    import Musl
#endif

import Foundation
import Logging

// MARK: - Public types

/// A single SHM capture entry recorded by the detector.
public struct ShmCaptureEntry: Sendable, Codable, Equatable {
    public let uuid: UUID
    public let path: String
    /// Monotonic-clock nanoseconds at which the entry was registered.
    /// Used for TTL math. (Stored values survive snapshot/restore; on cold
    /// start the reconciler substitutes a value derived from the file's
    /// `mtime` translated into the live monotonic clock.)
    public let createdNs: UInt64

    public init(uuid: UUID, path: String, createdNs: UInt64) {
        self.uuid = uuid
        self.path = path
        self.createdNs = createdNs
    }
}

/// Errors thrown by `markDone(uuid:)`.
public enum ShmRegistryError: Error, Sendable, Equatable {
    case notFound
    case deleteFailed(errno: Int32)
}

// MARK: - Snapshot on-disk schema

private struct ShmRegistrySnapshot: Codable {
    let version: Int
    let savedAt: String
    let entries: [ShmCaptureEntry]

    static let currentVersion = 1
}

// MARK: - ShmCaptureRegistry actor

/// Tracks live `sev-frames-*.bin` files produced by the SHM ring writer
/// and reclaims them via consumer-done callback or TTL sweep.
public actor ShmCaptureRegistry {

    // MARK: Configuration

    /// Path to the snapshot JSON file. Default `/data/spool/shm-registry.json`.
    private let snapshotPath: String

    /// Directory the SHM ring writer writes capture files into. Used at
    /// cold start to reconcile registry vs filesystem. Files are matched by
    /// the `sev-frames-<uuid>.bin` glob.
    private let captureDir: String

    /// Minimum interval between two snapshot writes. Default 30 s. Snapshot
    /// writes are throttled so a high-traffic register/markDone cycle does
    /// not pound the disk.
    private let snapshotIntervalNs: UInt64

    // MARK: State

    private var entries: [UUID: ShmCaptureEntry]
    private var lastSnapshotNs: UInt64
    private var dirtySinceLastSnapshot: Bool

    /// per-session lease heartbeat tasks. Keyed by UUID so we can
    /// cancel the heartbeat on markDone / sweep without cancelling unrelated tasks.
    private var leaseHeartbeats: [UUID: Task<Void, Never>] = [:]

    private let logger: Logger

    // MARK: Init

    public init(
        snapshotPath: String = "/data/spool/shm-registry.json",
        captureDir: String = "/dev/sev-shm",
        snapshotIntervalNs: UInt64 = 30_000_000_000
    ) {
        self.snapshotPath = snapshotPath
        self.captureDir = captureDir
        self.snapshotIntervalNs = snapshotIntervalNs
        self.entries = [:]
        self.lastSnapshotNs = 0
        self.dirtySinceLastSnapshot = false
        self.logger = Logger(label: "ShmCaptureRegistry")
    }

    // MARK: Public API

    /// Register a freshly-started capture. Called from the SHM start hook
    /// after `sev_shm_writer_start_capture` succeeds. Idempotent for the
    /// same UUID (last write wins — should not happen in practice because
    /// the C writer rejects a second concurrent capture).
    ///
    /// writes a companion `.lease` file and starts a 30 s heartbeat
    /// task that touches the lease mtime for the lifetime of the session.
    public func register(uuid: UUID, path: String, createdNs: UInt64) {
        entries[uuid] = ShmCaptureEntry(uuid: uuid, path: path, createdNs: createdNs)
        dirtySinceLastSnapshot = true
        logger.debug("registered capture", metadata: [
            "uuid": "\(uuid.uuidString)",
            "path": "\(path)",
        ])

        // write the initial lease file and start the heartbeat.
        let leasePath = leasePath(for: path)
        writeLeaseFile(uuid: uuid, path: leasePath, createdNs: createdNs)
        startLeaseHeartbeat(uuid: uuid, leasePath: leasePath)

        // Best-effort throttled snapshot. Failure is logged but non-fatal.
        let now = monotonicNowNs()
        writeSnapshotIfDue(nowNs: now)
    }

    /// Consumer-done callback: delete the file + drop the entry.
    /// Throws `notFound` if the UUID is unknown; `deleteFailed` if the file
    /// existed in the registry but `unlink` returned an error other than
    /// ENOENT. (ENOENT collapses to success — somebody already deleted it.)
    public func markDone(uuid: UUID) throws {
        guard let entry = entries[uuid] else {
            throw ShmRegistryError.notFound
        }
        do {
            try deleteFile(at: entry.path)
        } catch let e as ShmRegistryError {
            // Keep the entry around so a retry has something to work with.
            throw e
        } catch {
            throw ShmRegistryError.deleteFailed(errno: -1)
        }
        // cancel heartbeat + unlink the companion lease file.
        cancelLeaseHeartbeat(uuid: uuid)
        deleteLeaseFile(for: entry.path)

        entries.removeValue(forKey: uuid)
        dirtySinceLastSnapshot = true
        logger.info("markDone removed capture", metadata: [
            "uuid": "\(uuid.uuidString)",
            "path": "\(entry.path)",
        ])
        let now = monotonicNowNs()
        writeSnapshotIfDue(nowNs: now)
    }

    /// TTL sweep. Deletes every entry whose `createdNs` is older than
    /// `nowNs - ttlNs`. Returns the count of entries deleted (whether or
    /// not the underlying `unlink` succeeded). The sweeper logs and skips
    /// individual file errors so one bad path doesn't stop the loop.
    @discardableResult
    public func sweepExpired(nowNs: UInt64, ttlNs: UInt64) -> Int {
        var deleted = 0
        var swept: [UUID] = []
        for (uuid, entry) in entries {
            let age = nowNs >= entry.createdNs ? nowNs - entry.createdNs : 0
            if age >= ttlNs {
                swept.append(uuid)
            }
        }
        for uuid in swept {
            guard let entry = entries[uuid] else { continue }
            do {
                try deleteFile(at: entry.path)
            } catch {
                logger.warning("sweep: unlink failed; dropping entry anyway", metadata: [
                    "uuid": "\(uuid.uuidString)",
                    "path": "\(entry.path)",
                    "error": "\(error)",
                ])
            }
            // cancel heartbeat + unlink lease file on sweep.
            cancelLeaseHeartbeat(uuid: uuid)
            deleteLeaseFile(for: entry.path)

            entries.removeValue(forKey: uuid)
            deleted += 1
        }
        if deleted > 0 {
            dirtySinceLastSnapshot = true
            writeSnapshotIfDue(nowNs: nowNs)
        }
        return deleted
    }

    /// Stable snapshot of every live entry. Sorted by `createdNs` (oldest
    /// first) so the JSON `/api/shm` view is deterministic for human eyes
    /// and tests.
    public func snapshot() -> [ShmCaptureEntry] {
        entries.values.sorted { a, b in
            if a.createdNs != b.createdNs { return a.createdNs < b.createdNs }
            return a.uuid.uuidString < b.uuid.uuidString
        }
    }

    /// Cold-start reconcile. Called once during Detector boot, before the
    /// HTTP server starts serving. Reads the snapshot (if any), lists the
    /// capture dir, and reconciles:
    ///   - Disk file not in registry  → add (createdNs = file mtime).
    ///   - Registry entry not on disk → drop.
    /// Persists the reconciled state before returning.
    public func restoreFromDisk() {
        // 1. Read snapshot. Missing file = clean start.
        if let data = try? Data(contentsOf: URL(fileURLWithPath: snapshotPath)),
           let snap = try? JSONDecoder().decode(ShmRegistrySnapshot.self, from: data) {
            if snap.version == ShmRegistrySnapshot.currentVersion {
                for e in snap.entries {
                    entries[e.uuid] = e
                }
                logger.info("restored shm registry from snapshot", metadata: [
                    "path": "\(snapshotPath)",
                    "entries": "\(snap.entries.count)",
                ])
            } else {
                logger.warning("shm-registry version mismatch — ignoring", metadata: [
                    "saved": "\(snap.version)",
                    "current": "\(ShmRegistrySnapshot.currentVersion)",
                ])
            }
        }

        // 2. Reconcile against filesystem.
        var onDisk: [UUID: (path: String, createdNs: UInt64)] = [:]
        for (uuid, path, createdNs) in listCaptureDir() {
            onDisk[uuid] = (path, createdNs)
        }

        // 2a. Files on disk not yet registered → add with mtime.
        for (uuid, info) in onDisk where entries[uuid] == nil {
            entries[uuid] = ShmCaptureEntry(
                uuid: uuid, path: info.path, createdNs: info.createdNs
            )
            logger.info("reconciled orphan capture into registry", metadata: [
                "uuid": "\(uuid.uuidString)",
                "path": "\(info.path)",
            ])
        }
        // 2b. Registry entries with no file on disk → drop.
        let staleUUIDs = entries.keys.filter { onDisk[$0] == nil }
        for uuid in staleUUIDs {
            entries.removeValue(forKey: uuid)
            logger.info("dropped registry entry with missing file", metadata: [
                "uuid": "\(uuid.uuidString)",
            ])
        }

        // 3. Persist reconciled view immediately (bypass throttle so the
        //    snapshot reflects reality even if we crash a microsecond later).
        dirtySinceLastSnapshot = true
        writeSnapshotNow()
        lastSnapshotNs = monotonicNowNs()
    }

    /// Force-write the snapshot (e.g. on graceful shutdown). Mostly useful
    /// for tests.
    public func flushSnapshot() {
        writeSnapshotNow()
    }

    // MARK: - Test helpers (intentionally not @testable-only — actors)

    /// Inject an entry directly. Used by tests to set up the TTL fixture.
    /// Not safe for production callers; production code goes through
    /// `register(uuid:path:createdNs:)`.
    internal func _testInsert(_ entry: ShmCaptureEntry) {
        entries[entry.uuid] = entry
        dirtySinceLastSnapshot = true
    }

    /// Returns whether the given UUID is currently registered. Used by tests.
    internal func _testContains(_ uuid: UUID) -> Bool {
        entries[uuid] != nil
    }

    // MARK: - Lease file helpers

    /// Derive the `.lease` path from a `.bin` path by replacing the suffix.
    private func leasePath(for binPath: String) -> String {
        if binPath.hasSuffix(".bin") {
            return String(binPath.dropLast(4)) + ".lease"
        }
        return binPath + ".lease"
    }

    /// Write the initial lease JSON file. Best-effort: failure is logged and
    /// the bin session continues normally — a missing lease just means the
    /// janitor treats the session as unconfirmed-live.
    private func writeLeaseFile(uuid: UUID, path: String, createdNs: UInt64) {
        // Wall-clock ms at registration time.
        let createdAtMs = Int64(wallClockNs() / 1_000_000)
        let pid = Int(getpid())
        let ttlMs = 900_000  // matches default SHM_CAPTURE_TTL_S = 900 s

        // Hand-rolled JSON to avoid a Foundation JSONEncoder allocation per register.
        let json = "{\"uuid\":\"\(uuid.uuidString)\",\"created_at_ms\":\(createdAtMs),\"size_bytes\":0,\"producer_pid\":\(pid),\"ttl_ms\":\(ttlMs)}\n"
        writeStringAtomic(json, toPath: path)
        logger.debug("lease written", metadata: ["lease": "\(path)"])
    }

    /// Spawn a background Task that touches the lease file mtime every 30 s.
    /// The task runs until cancelled (via `cancelLeaseHeartbeat`) or until
    /// the process exits. Uses `utimes(2)` to update mtime without opening
    /// the file — avoids any read-write churn on the spool volume.
    private func startLeaseHeartbeat(uuid: UUID, leasePath: String) {
        leaseHeartbeats[uuid]?.cancel()
        leaseHeartbeats[uuid] = Task.detached { [logger] in
            while !Task.isCancelled {
                // 30 s heartbeat — matches the janitor's staleness window.
                try? await Task.sleep(for: .seconds(30))
                guard !Task.isCancelled else { break }
                // utimes(path, nil) sets atime+mtime to current wall time.
                let rc = leasePath.withCString { utimes($0, nil) }
                if rc != 0 {
                    let e = errno
                    if e == ENOENT {
                        // File already gone — nothing to heartbeat.
                        break
                    }
                    logger.warning("lease heartbeat utimes failed", metadata: [
                        "lease": "\(leasePath)",
                        "errno": "\(e)",
                    ])
                }
            }
        }
    }

    /// Cancel the heartbeat task for a given UUID. Idempotent.
    private func cancelLeaseHeartbeat(uuid: UUID) {
        leaseHeartbeats[uuid]?.cancel()
        leaseHeartbeats.removeValue(forKey: uuid)
    }

    /// Unlink the `.lease` companion file. Idempotent — ENOENT is silently
    /// ignored because the session may have been finalized before this runs.
    private func deleteLeaseFile(for binPath: String) {
        let lease = leasePath(for: binPath)
        let rc = unlink(lease)
        if rc != 0 {
            let e = errno
            if e != ENOENT {
                logger.warning("lease unlink failed", metadata: [
                    "lease": "\(lease)",
                    "errno": "\(e)",
                ])
            }
        }
    }

    /// Atomic string write: open O_CREAT|O_WRONLY|O_TRUNC, write, close.
    /// Writes via tmp + rename(2) so a crashed producer mid-write leaves no
    /// torn lease JSON. Doesn't fsync — lease is advisory metadata, but the
    /// rename gives us atomic-publish semantics either way.
    private func writeStringAtomic(_ s: String, toPath path: String) {
        // Ensure parent dir exists.
        let parent = (path as NSString).deletingLastPathComponent
        if !parent.isEmpty {
            mkdirRecursive(parent, mode: 0o755)
        }
        // Tmp file in same directory so rename(2) is atomic on the same fs.
        let tmp = path + ".tmp.\(getpid())"
        let fd = open(tmp, O_WRONLY | O_CREAT | O_TRUNC, 0o644)
        guard fd >= 0 else {
            let e = errno
            logger.warning("lease open failed", metadata: [
                "path": "\(tmp)", "errno": "\(e)",
            ])
            return
        }
        var writeOK = true
        let _ = s.withCString { ptr -> Int in
            let len = strlen(ptr)
            let n = write(fd, ptr, len)
            if n != Int(len) { writeOK = false }
            return n
        }
        _ = close(fd)
        guard writeOK else {
            _ = unlink(tmp)
            logger.warning("lease short write", metadata: ["path": "\(tmp)"])
            return
        }
        if rename(tmp, path) != 0 {
            let e = errno
            _ = unlink(tmp)
            logger.warning("lease rename failed", metadata: [
                "from": "\(tmp)", "to": "\(path)", "errno": "\(e)",
            ])
        }
    }

    // MARK: - Internals

    /// Wraps `FileManager.removeItem`. ENOENT collapses to success (idempotent).
    private func deleteFile(at path: String) throws {
        let rc = unlink(path)
        if rc == 0 { return }
        let e = errno
        if e == ENOENT { return }
        throw ShmRegistryError.deleteFailed(errno: e)
    }

    /// Lists `<captureDir>/sev-frames-<uuid>.bin` files and returns
    /// `(uuid, fullPath, mtimeNs)` triples. Skips entries whose stem does
    /// not parse as a UUID. Monotonic-clock-equivalent of mtime is
    /// computed as `now_mono - (now_wall - mtime_wall)` so TTL math stays
    /// consistent across cold start.
    private func listCaptureDir() -> [(UUID, String, UInt64)] {
        var out: [(UUID, String, UInt64)] = []
        guard let dir = opendir(captureDir) else { return out }
        defer { closedir(dir) }

        let nowMono = monotonicNowNs()
        let nowWall = wallClockNs()

        while let ent = readdir(dir) {
            let name = withUnsafePointer(to: ent.pointee.d_name) { ptr -> String in
                ptr.withMemoryRebound(to: CChar.self, capacity: 256) { c in
                    String(cString: c)
                }
            }
            guard name.hasPrefix("sev-frames-"), name.hasSuffix(".bin") else { continue }
            let stem = String(name.dropFirst("sev-frames-".count).dropLast(".bin".count))
            guard let uuid = UUID(uuidString: stem) else { continue }
            let fullPath = "\(captureDir)/\(name)"
            var st = stat()
            guard stat(fullPath, &st) == 0 else { continue }
            let mtimeWallNs = UInt64(st.st_mtim.tv_sec) * 1_000_000_000
                + UInt64(st.st_mtim.tv_nsec)
            // Convert wall-mtime to a synthetic monotonic timestamp so the
            // TTL comparison `nowMono - createdNs >= ttlNs` still works.
            // If the wall clock jumped backwards, fall back to nowMono so
            // we don't accidentally treat the file as ancient or future.
            let createdMonoNs: UInt64
            if nowWall >= mtimeWallNs && nowMono >= nowWall - mtimeWallNs {
                createdMonoNs = nowMono - (nowWall - mtimeWallNs)
            } else {
                createdMonoNs = nowMono
            }
            out.append((uuid, fullPath, createdMonoNs))
        }
        return out
    }

    /// Snapshot write throttled by `snapshotIntervalNs`. Caller passes the
    /// current monotonic time so this doesn't re-read the clock on the hot
    /// `register` path.
    private func writeSnapshotIfDue(nowNs: UInt64) {
        guard dirtySinceLastSnapshot else { return }
        let elapsed = nowNs >= lastSnapshotNs ? nowNs - lastSnapshotNs : 0
        if lastSnapshotNs == 0 || elapsed >= snapshotIntervalNs {
            writeSnapshotNow()
            lastSnapshotNs = nowNs
        }
    }

    /// Atomic snapshot write: encode → write `.tmp` → fsync → rename.
    private func writeSnapshotNow() {
        let snap = ShmRegistrySnapshot(
            version: ShmRegistrySnapshot.currentVersion,
            savedAt: ISO8601DateFormatter().string(from: Date()),
            entries: entries.values.sorted {
                if $0.createdNs != $1.createdNs { return $0.createdNs < $1.createdNs }
                return $0.uuid.uuidString < $1.uuid.uuidString
            }
        )

        let encoder = JSONEncoder()
        encoder.outputFormatting = [.sortedKeys, .prettyPrinted]
        guard let bytes = try? encoder.encode(snap) else {
            logger.error("shm-registry encode failed; snapshot skipped")
            return
        }

        // Ensure parent dir exists.
        let parent = (snapshotPath as NSString).deletingLastPathComponent
        if !parent.isEmpty {
            mkdirRecursive(parent, mode: 0o755)
        }

        let tmp = snapshotPath + ".tmp"
        // Write + fsync + rename. We open(2) directly so we control fsync.
        let fd = open(tmp, O_WRONLY | O_CREAT | O_TRUNC, 0o644)
        if fd < 0 {
            let e = errno
            logger.error("shm-registry tmp open failed", metadata: [
                "tmp": "\(tmp)",
                "errno": "\(e)",
                "strerror": "\(String(cString: strerror(e)))",
            ])
            return
        }
        defer { _ = close(fd) }

        let written: Int = bytes.withUnsafeBytes { raw -> Int in
            var total = 0
            let base = raw.baseAddress!
            while total < bytes.count {
                let n = write(fd, base.advanced(by: total), bytes.count - total)
                if n < 0 {
                    if errno == EINTR { continue }
                    return -1
                }
                if n == 0 { break }
                total += n
            }
            return total
        }
        if written != bytes.count {
            logger.error("shm-registry tmp write short or failed", metadata: [
                "written": "\(written)",
                "expected": "\(bytes.count)",
            ])
            return
        }
        // fsync the data before rename so a crash between rename and a
        // later background flush doesn't leave us with a zero-length file.
        _ = fsync(fd)

        if rename(tmp, snapshotPath) != 0 {
            let e = errno
            logger.error("shm-registry rename failed", metadata: [
                "errno": "\(e)",
                "strerror": "\(String(cString: strerror(e)))",
            ])
            return
        }
        dirtySinceLastSnapshot = false
    }

    private nonisolated func mkdirRecursive(_ p: String, mode: mode_t) {
        let parts = p.split(separator: "/", omittingEmptySubsequences: true)
        var built = p.hasPrefix("/") ? "" : "."
        for x in parts {
            built += "/\(x)"
            _ = mkdir(built, mode)
        }
    }
}

// MARK: - Clock helpers

@inline(__always)
private func monotonicNowNs() -> UInt64 {
    var ts = timespec()
    clock_gettime(CLOCK_MONOTONIC, &ts)
    return UInt64(ts.tv_sec) * 1_000_000_000 + UInt64(ts.tv_nsec)
}

@inline(__always)
private func wallClockNs() -> UInt64 {
    var ts = timespec()
    clock_gettime(CLOCK_REALTIME, &ts)
    return UInt64(ts.tv_sec) * 1_000_000_000 + UInt64(ts.tv_nsec)
}

/// Public monotonic-clock helper for callers that need to register a
/// capture with a freshly-stamped `createdNs`.
public func shmCaptureRegistryMonotonicNs() -> UInt64 {
    monotonicNowNs()
}
