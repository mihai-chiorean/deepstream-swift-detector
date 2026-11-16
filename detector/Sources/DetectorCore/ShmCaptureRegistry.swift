// Lifetime of the `sev-frames-<UUID>.bin` capture files the detector writes.
//
// A file is deleted when its consumer calls `DELETE /api/shm/{uuid}`
// (`markDone`) or when it outlives SHM_CAPTURE_TTL_S (`sweepExpired`). Next to
// each `.bin` the registry keeps a `.lease` JSON file whose mtime is refreshed
// every 30 s, so an external cleaner can tell a live capture from one orphaned
// by a crash:
//
//   {"uuid": "...", "created_at_ms": <wall ms>, "size_bytes": 0,
//    "producer_pid": <pid>, "ttl_ms": 900000}
//
// The registry is persisted to a JSON snapshot (tmp, fsync, rename), throttled
// to `snapshotIntervalNs`. At startup `restoreFromDisk()` reconciles the
// snapshot with the capture directory.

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
    /// Monotonic ns at registration. For files found on disk at startup it is
    /// derived from the file's mtime (see `listCaptureDir`).
    public let createdNs: UInt64

    public init(uuid: UUID, path: String, createdNs: UInt64) {
        self.uuid = uuid
        self.path = path
        self.createdNs = createdNs
    }
}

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

public actor ShmCaptureRegistry {

    // MARK: Configuration

    private let snapshotPath: String
    private let captureDir: String
    /// Minimum interval between snapshot writes.
    private let snapshotIntervalNs: UInt64

    // MARK: State

    private var entries: [UUID: ShmCaptureEntry]
    private var lastSnapshotNs: UInt64
    private var dirtySinceLastSnapshot: Bool

    /// One lease heartbeat per capture, cancelled when the capture is removed.
    private var leaseHeartbeats: [UUID: Task<Void, Never>] = [:]

    private let logger: Logger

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

    /// Called after `sev_shm_writer_start_capture` succeeds. Writes the lease
    /// and starts its heartbeat. Re-registering a UUID replaces the entry.
    public func register(uuid: UUID, path: String, createdNs: UInt64) {
        entries[uuid] = ShmCaptureEntry(uuid: uuid, path: path, createdNs: createdNs)
        dirtySinceLastSnapshot = true
        logger.debug("registered capture", metadata: [
            "uuid": "\(uuid.uuidString)",
            "path": "\(path)",
        ])

        let leasePath = leasePath(for: path)
        writeLeaseFile(uuid: uuid, path: leasePath, createdNs: createdNs)
        startLeaseHeartbeat(uuid: uuid, leasePath: leasePath)

        let now = monotonicNowNs()
        writeSnapshotIfDue(nowNs: now)
    }

    /// Deletes the capture and its lease. A missing file counts as deleted.
    /// On `deleteFailed` the entry is kept so the caller can retry.
    public func markDone(uuid: UUID) throws {
        guard let entry = entries[uuid] else {
            throw ShmRegistryError.notFound
        }
        do {
            try deleteFile(at: entry.path)
        } catch let e as ShmRegistryError {
            throw e
        } catch {
            throw ShmRegistryError.deleteFailed(errno: -1)
        }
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

    /// Removes entries at least `ttlNs` old and returns how many. An entry is
    /// dropped even when its unlink fails; the failure is logged.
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

    /// Entries oldest first, ties broken by UUID, for a deterministic `/api/shm`.
    public func snapshot() -> [ShmCaptureEntry] {
        entries.values.sorted { a, b in
            if a.createdNs != b.createdNs { return a.createdNs < b.createdNs }
            return a.uuid.uuidString < b.uuid.uuidString
        }
    }

    /// Called once at startup, before the HTTP server serves. Files on disk
    /// that the snapshot lacks are added; snapshot entries without a file are
    /// dropped. The result is persisted before returning.
    public func restoreFromDisk() {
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

        var onDisk: [UUID: (path: String, createdNs: UInt64)] = [:]
        for (uuid, path, createdNs) in listCaptureDir() {
            onDisk[uuid] = (path, createdNs)
        }

        for (uuid, info) in onDisk where entries[uuid] == nil {
            entries[uuid] = ShmCaptureEntry(
                uuid: uuid, path: info.path, createdNs: info.createdNs
            )
            logger.info("reconciled orphan capture into registry", metadata: [
                "uuid": "\(uuid.uuidString)",
                "path": "\(info.path)",
            ])
        }
        let staleUUIDs = entries.keys.filter { onDisk[$0] == nil }
        for uuid in staleUUIDs {
            entries.removeValue(forKey: uuid)
            logger.info("dropped registry entry with missing file", metadata: [
                "uuid": "\(uuid.uuidString)",
            ])
        }

        dirtySinceLastSnapshot = true
        writeSnapshotNow()
        lastSnapshotNs = monotonicNowNs()
    }

    /// Writes the snapshot now, ignoring the throttle.
    public func flushSnapshot() {
        writeSnapshotNow()
    }

    // MARK: - Test helpers

    /// Inserts without writing a lease or starting a heartbeat.
    internal func _testInsert(_ entry: ShmCaptureEntry) {
        entries[entry.uuid] = entry
        dirtySinceLastSnapshot = true
    }

    internal func _testContains(_ uuid: UUID) -> Bool {
        entries[uuid] != nil
    }

    // MARK: - Lease file helpers

    private func leasePath(for binPath: String) -> String {
        if binPath.hasSuffix(".bin") {
            return String(binPath.dropLast(4)) + ".lease"
        }
        return binPath + ".lease"
    }

    /// Best effort: a failure is logged and the capture continues without a lease.
    private func writeLeaseFile(uuid: UUID, path: String, createdNs: UInt64) {
        let createdAtMs = Int64(wallClockNs() / 1_000_000)
        let pid = Int(getpid())
        let ttlMs = 900_000  // matches default SHM_CAPTURE_TTL_S = 900 s

        let json = "{\"uuid\":\"\(uuid.uuidString)\",\"created_at_ms\":\(createdAtMs),\"size_bytes\":0,\"producer_pid\":\(pid),\"ttl_ms\":\(ttlMs)}\n"
        writeStringAtomic(json, toPath: path)
        logger.debug("lease written", metadata: ["lease": "\(path)"])
    }

    /// Refreshes the lease mtime with `utimes(2)` every 30 s until cancelled or
    /// until the lease file disappears.
    private func startLeaseHeartbeat(uuid: UUID, leasePath: String) {
        leaseHeartbeats[uuid]?.cancel()
        leaseHeartbeats[uuid] = Task.detached { [logger] in
            while !Task.isCancelled {
                try? await Task.sleep(for: .seconds(30))
                guard !Task.isCancelled else { break }
                let rc = leasePath.withCString { utimes($0, nil) }
                if rc != 0 {
                    let e = errno
                    if e == ENOENT {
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

    private func cancelLeaseHeartbeat(uuid: UUID) {
        leaseHeartbeats[uuid]?.cancel()
        leaseHeartbeats.removeValue(forKey: uuid)
    }

    /// A missing lease is not an error.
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

    /// Writes a temp file in the same directory and renames it over `path`, so
    /// readers never see a torn lease. No fsync: the lease is advisory.
    private func writeStringAtomic(_ s: String, toPath path: String) {
        let parent = (path as NSString).deletingLastPathComponent
        if !parent.isEmpty {
            mkdirRecursive(parent, mode: 0o755)
        }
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

    /// `unlink`, treating ENOENT as success.
    private func deleteFile(at path: String) throws {
        let rc = unlink(path)
        if rc == 0 { return }
        let e = errno
        if e == ENOENT { return }
        throw ShmRegistryError.deleteFailed(errno: e)
    }

    /// `(uuid, path, createdNs)` for each `sev-frames-<uuid>.bin`. The mtime is
    /// mapped onto the monotonic clock as `nowMono - (nowWall - mtime)`.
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
            // An mtime in the future, or older than the monotonic epoch,
            // falls back to now.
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

    private func writeSnapshotIfDue(nowNs: UInt64) {
        guard dirtySinceLastSnapshot else { return }
        let elapsed = nowNs >= lastSnapshotNs ? nowNs - lastSnapshotNs : 0
        if lastSnapshotNs == 0 || elapsed >= snapshotIntervalNs {
            writeSnapshotNow()
            lastSnapshotNs = nowNs
        }
    }

    /// Write `.tmp`, fsync, rename.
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

        let parent = (snapshotPath as NSString).deletingLastPathComponent
        if !parent.isEmpty {
            mkdirRecursive(parent, mode: 0o755)
        }

        let tmp = snapshotPath + ".tmp"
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

/// The clock `createdNs` is measured on.
public func shmCaptureRegistryMonotonicNs() -> UInt64 {
    monotonicNowNs()
}
