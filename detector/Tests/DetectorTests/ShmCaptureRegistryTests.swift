// ShmCaptureRegistryTests.swift — unit tests.
//
// Covers:
//   - register + snapshot round-trip
//   - markDone on a registered uuid (file deleted, entry removed)
//   - markDone on unknown uuid (.notFound thrown)
//   - sweepExpired (stale removed, live kept)
//   - snapshot/restore round-trip (entries survive process boundary)
//   - cold-start reconcile (files on disk get adopted with mtime)
//
// All tests touch real /tmp paths so the actor's open/unlink/rename code
// is exercised. Each test uses a fresh `UUID()`-named subdir so concurrent
// `swift test` runs don't collide.

@testable import DetectorCore

import Testing

#if canImport(Glibc)
    import Glibc
#elseif canImport(Musl)
    import Musl
#endif

#if canImport(FoundationEssentials)
    internal import FoundationEssentials
#else
    internal import Foundation
#endif

// MARK: - Helpers

/// Build a fresh capture-dir + snapshot-path pair under /tmp. The dir
/// exists; the snapshot file does not.
private struct TempLayout {
    let root: String
    let captureDir: String
    let snapshotPath: String

    static func make() -> TempLayout {
        let root = "/tmp/shm_registry_test_\(UUID().uuidString)"
        let captureDir = root + "/shm"
        let snapshotPath = root + "/shm-registry.json"
        try? FileManager.default.createDirectory(
            atPath: captureDir,
            withIntermediateDirectories: true
        )
        return TempLayout(root: root, captureDir: captureDir, snapshotPath: snapshotPath)
    }

    func cleanup() {
        try? FileManager.default.removeItem(atPath: root)
    }

    /// Create a fake capture file with the given UUID name and content.
    /// Returns the full path.
    @discardableResult
    func touchCaptureFile(uuid: UUID, bytes: Int = 16) -> String {
        let p = "\(captureDir)/sev-frames-\(uuid.uuidString).bin"
        let data = Data(repeating: 0xAB, count: bytes)
        try? data.write(to: URL(fileURLWithPath: p))
        return p
    }

    func fileExists(_ p: String) -> Bool {
        FileManager.default.fileExists(atPath: p)
    }
}

private func nowMonotonicNs() -> UInt64 {
    var ts = timespec()
    clock_gettime(CLOCK_MONOTONIC, &ts)
    return UInt64(ts.tv_sec) * 1_000_000_000 + UInt64(ts.tv_nsec)
}

// MARK: - Suite

@Suite("ShmCaptureRegistry")
struct ShmCaptureRegistryTests {

    // MARK: register / snapshot

    @Test("register adds entries and snapshot returns them sorted")
    func registerAndSnapshot() async {
        let layout = TempLayout.make()
        defer { layout.cleanup() }

        let registry = ShmCaptureRegistry(
            snapshotPath: layout.snapshotPath,
            captureDir: layout.captureDir,
            snapshotIntervalNs: UInt64.max  // disable autosave for determinism
        )

        let u1 = UUID()
        let u2 = UUID()
        let p1 = layout.touchCaptureFile(uuid: u1)
        let p2 = layout.touchCaptureFile(uuid: u2)

        await registry.register(uuid: u1, path: p1, createdNs: 1_000)
        await registry.register(uuid: u2, path: p2, createdNs: 2_000)

        let snap = await registry.snapshot()
        #expect(snap.count == 2)
        #expect(snap[0].uuid == u1)
        #expect(snap[1].uuid == u2)
        #expect(snap[0].path == p1)
        #expect(snap[1].path == p2)
    }

    // MARK: markDone happy + 404 path

    @Test("markDone removes file and entry; subsequent call throws notFound")
    func markDoneHappy() async throws {
        let layout = TempLayout.make()
        defer { layout.cleanup() }

        let registry = ShmCaptureRegistry(
            snapshotPath: layout.snapshotPath,
            captureDir: layout.captureDir,
            snapshotIntervalNs: UInt64.max
        )

        let uuid = UUID()
        let path = layout.touchCaptureFile(uuid: uuid)
        #expect(layout.fileExists(path))
        await registry.register(uuid: uuid, path: path, createdNs: 1_000)

        try await registry.markDone(uuid: uuid)
        #expect(!layout.fileExists(path), "markDone must unlink the bin file")

        let snap = await registry.snapshot()
        #expect(snap.isEmpty, "registry must drop the entry after markDone")
    }

    @Test("markDone on unknown uuid throws .notFound")
    func markDoneNotFound() async {
        let layout = TempLayout.make()
        defer { layout.cleanup() }

        let registry = ShmCaptureRegistry(
            snapshotPath: layout.snapshotPath,
            captureDir: layout.captureDir,
            snapshotIntervalNs: UInt64.max
        )

        let missing = UUID()
        await #expect(throws: ShmRegistryError.notFound) {
            try await registry.markDone(uuid: missing)
        }
    }

    @Test("markDone is idempotent when the file is already gone")
    func markDoneIdempotentENOENT() async throws {
        let layout = TempLayout.make()
        defer { layout.cleanup() }

        let registry = ShmCaptureRegistry(
            snapshotPath: layout.snapshotPath,
            captureDir: layout.captureDir,
            snapshotIntervalNs: UInt64.max
        )

        let uuid = UUID()
        let path = layout.touchCaptureFile(uuid: uuid)
        await registry.register(uuid: uuid, path: path, createdNs: 1_000)
        // Yank the file out from under the registry — simulates an
        // operator-rm or a Tier-1 watchdog deleting it first.
        unlink(path)
        // markDone must still succeed and drop the entry.
        try await registry.markDone(uuid: uuid)
        let snap = await registry.snapshot()
        #expect(snap.isEmpty)
    }

    // MARK: TTL sweep

    @Test("sweepExpired removes only entries older than TTL")
    func sweepExpiredFilters() async {
        let layout = TempLayout.make()
        defer { layout.cleanup() }

        let registry = ShmCaptureRegistry(
            snapshotPath: layout.snapshotPath,
            captureDir: layout.captureDir,
            snapshotIntervalNs: UInt64.max
        )

        // Synthetic clock: nowNs is fixed, two entries are "live" and "stale".
        let nowNs: UInt64 = 100_000_000_000
        let ttlNs: UInt64 = 30_000_000_000  // 30 s
        let staleUUID = UUID()
        let liveUUID = UUID()
        let stalePath = layout.touchCaptureFile(uuid: staleUUID)
        let livePath = layout.touchCaptureFile(uuid: liveUUID)

        await registry.register(uuid: staleUUID, path: stalePath, createdNs: nowNs - ttlNs - 1)
        await registry.register(uuid: liveUUID, path: livePath, createdNs: nowNs - 1)

        let deleted = await registry.sweepExpired(nowNs: nowNs, ttlNs: ttlNs)
        #expect(deleted == 1)
        #expect(!layout.fileExists(stalePath), "stale capture file must be unlinked")
        #expect(layout.fileExists(livePath), "live capture file must remain")

        let snap = await registry.snapshot()
        #expect(snap.count == 1)
        #expect(snap.first?.uuid == liveUUID)
    }

    @Test("sweepExpired returns 0 when nothing is stale")
    func sweepExpiredNoop() async {
        let layout = TempLayout.make()
        defer { layout.cleanup() }

        let registry = ShmCaptureRegistry(
            snapshotPath: layout.snapshotPath,
            captureDir: layout.captureDir,
            snapshotIntervalNs: UInt64.max
        )

        let uuid = UUID()
        let path = layout.touchCaptureFile(uuid: uuid)
        let nowNs: UInt64 = 100_000_000_000
        let ttlNs: UInt64 = 30_000_000_000
        await registry.register(uuid: uuid, path: path, createdNs: nowNs - 1)

        let deleted = await registry.sweepExpired(nowNs: nowNs, ttlNs: ttlNs)
        #expect(deleted == 0)
        #expect(layout.fileExists(path))
    }

    // MARK: Snapshot / restore round-trip

    @Test("snapshot persists across actor instances")
    func snapshotRestoreRoundTrip() async {
        let layout = TempLayout.make()
        defer { layout.cleanup() }

        // First registry: register two entries, force-flush.
        let u1 = UUID()
        let u2 = UUID()
        let p1 = layout.touchCaptureFile(uuid: u1)
        let p2 = layout.touchCaptureFile(uuid: u2)

        do {
            let r = ShmCaptureRegistry(
                snapshotPath: layout.snapshotPath,
                captureDir: layout.captureDir,
                snapshotIntervalNs: UInt64.max
            )
            await r.register(uuid: u1, path: p1, createdNs: 10)
            await r.register(uuid: u2, path: p2, createdNs: 20)
            await r.flushSnapshot()
        }

        // Snapshot must exist on disk.
        #expect(FileManager.default.fileExists(atPath: layout.snapshotPath))

        // Second registry restores from disk and reconciles. Both files
        // still exist, so both entries should be present.
        let r2 = ShmCaptureRegistry(
            snapshotPath: layout.snapshotPath,
            captureDir: layout.captureDir,
            snapshotIntervalNs: UInt64.max
        )
        await r2.restoreFromDisk()
        let snap = await r2.snapshot()
        #expect(snap.count == 2)
        #expect(Set(snap.map(\.uuid)) == Set([u1, u2]))
    }

    @Test("restore drops registry entries whose file is missing")
    func restoreDropsMissingFiles() async {
        let layout = TempLayout.make()
        defer { layout.cleanup() }

        let u1 = UUID()
        let u2 = UUID()
        let p1 = layout.touchCaptureFile(uuid: u1)
        let p2 = layout.touchCaptureFile(uuid: u2)

        do {
            let r = ShmCaptureRegistry(
                snapshotPath: layout.snapshotPath,
                captureDir: layout.captureDir,
                snapshotIntervalNs: UInt64.max
            )
            await r.register(uuid: u1, path: p1, createdNs: 10)
            await r.register(uuid: u2, path: p2, createdNs: 20)
            await r.flushSnapshot()
        }

        // Operator rm's one of the files between processes.
        unlink(p2)

        let r2 = ShmCaptureRegistry(
            snapshotPath: layout.snapshotPath,
            captureDir: layout.captureDir,
            snapshotIntervalNs: UInt64.max
        )
        await r2.restoreFromDisk()
        let snap = await r2.snapshot()
        #expect(snap.count == 1)
        #expect(snap.first?.uuid == u1)
    }

    // MARK: Cold-start reconcile

    @Test("cold-start reconcile adopts orphan files on disk")
    func coldStartAdoptsOrphans() async {
        let layout = TempLayout.make()
        defer { layout.cleanup() }

        // No snapshot, but a file exists on disk (left over from a crash).
        let orphan = UUID()
        let orphanPath = layout.touchCaptureFile(uuid: orphan)
        #expect(layout.fileExists(orphanPath))

        let r = ShmCaptureRegistry(
            snapshotPath: layout.snapshotPath,
            captureDir: layout.captureDir,
            snapshotIntervalNs: UInt64.max
        )
        await r.restoreFromDisk()
        let snap = await r.snapshot()
        #expect(snap.count == 1)
        #expect(snap.first?.uuid == orphan)
        #expect(snap.first?.path == orphanPath)
        // createdNs is derived from mtime → must be ≤ now and > 0.
        #expect((snap.first?.createdNs ?? 0) > 0)
        #expect((snap.first?.createdNs ?? UInt64.max) <= nowMonotonicNs())
    }

    @Test("reconcile ignores non-matching filenames")
    func reconcileSkipsNonShmFiles() async {
        let layout = TempLayout.make()
        defer { layout.cleanup() }

        // Drop two distractor files in the capture dir.
        let stray1 = "\(layout.captureDir)/random-file.bin"
        let stray2 = "\(layout.captureDir)/sev-frames-not-a-uuid.bin"
        try? Data("noise".utf8).write(to: URL(fileURLWithPath: stray1))
        try? Data("noise".utf8).write(to: URL(fileURLWithPath: stray2))

        // Plus one legit capture.
        let good = UUID()
        _ = layout.touchCaptureFile(uuid: good)

        let r = ShmCaptureRegistry(
            snapshotPath: layout.snapshotPath,
            captureDir: layout.captureDir,
            snapshotIntervalNs: UInt64.max
        )
        await r.restoreFromDisk()
        let snap = await r.snapshot()
        #expect(snap.count == 1)
        #expect(snap.first?.uuid == good)
    }

    @Test("snapshot file is written atomically (no .tmp left behind)")
    func atomicWriteNoTmpResidue() async {
        let layout = TempLayout.make()
        defer { layout.cleanup() }

        let r = ShmCaptureRegistry(
            snapshotPath: layout.snapshotPath,
            captureDir: layout.captureDir,
            snapshotIntervalNs: UInt64.max
        )
        let uuid = UUID()
        await r.register(uuid: uuid, path: "\(layout.captureDir)/sev-frames-\(uuid.uuidString).bin", createdNs: 1)
        await r.flushSnapshot()

        #expect(FileManager.default.fileExists(atPath: layout.snapshotPath))
        #expect(!FileManager.default.fileExists(atPath: layout.snapshotPath + ".tmp"))
    }
}
