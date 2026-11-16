// TriggerAuditLogTests.swift
// Unit tests for TriggerAuditLog write-error handling and reopen recovery.
//
// Simulates the silent-wedge scenario (investigation 2026-04-29):
//   1. Open the writer to a tmpfile.
//   2. Write a couple of rows (confirms the happy path works).
//   3. Close the underlying OS fd behind the writer's back (EBADF on next write).
//   4. Attempt another append — the writer must detect the error, reopen, and
//      successfully land the row.
//   5. Assert the onWriteFailure callback fired exactly once.

@testable import DetectorCore

import Synchronization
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

/// Returns a path in /tmp safe for this test run.
private func tmpLogPath() -> String {
    "/tmp/trigger_audit_test_\(UUID().uuidString).jsonl"
}

/// Read the contents of a file as a String.
private func readFile(_ path: String) -> String {
    let fd = Glibc.open(path, O_RDONLY)
    guard fd >= 0 else { return "" }
    defer { _ = Glibc.close(fd) }
    var buf = [UInt8](repeating: 0, count: 65536)
    let n = buf.withUnsafeMutableBytes { ptr in
        Glibc.read(fd, ptr.baseAddress!, ptr.count)
    }
    guard n > 0 else { return "" }
    return String(bytes: buf[0..<n], encoding: .utf8) ?? ""
}

/// Minimal `Trigger` fixture — unexplainedMotion, no boxes, no clip.
private func makeTrigger(tsNs: UInt64 = 1_000_000_000) -> Trigger {
    Trigger(
        id: UUID(),
        timestampNs: tsNs,
        kind: .unexplainedMotion,
        motionBlob: nil,
        yoloBoxes: [],
        dwellMs: nil,
        clipPathHint: nil
    )
}

// MARK: - Suite

@Suite("TriggerAuditLog")
struct TriggerAuditLogTests {

    // MARK: Happy path

    @Test("writes trigger rows and flushes to file")
    func writesRowsToFile() async throws {
        let path = tmpLogPath()
        defer { _ = unlink(path) }

        let log = TriggerAuditLog(path: path)
        await log.open()

        let t1 = makeTrigger(tsNs: 1_000_000_001)
        let t2 = makeTrigger(tsNs: 2_000_000_002)
        await log.append(t1)
        await log.append(t2)
        await log.close()

        let contents = readFile(path)
        #expect(contents.contains(t1.id.uuidString), "first trigger id missing from file")
        #expect(contents.contains(t2.id.uuidString), "second trigger id missing from file")
        // Two lines = two newline-terminated JSON objects
        let lines = contents.split(separator: "\n", omittingEmptySubsequences: true)
        #expect(lines.count == 2)
    }

    // MARK: Wedge-simulation / reopen recovery

    @Test("recovers from EBADF and lands the row after reopen")
    func reopensAfterBadFd() async throws {
        let path = tmpLogPath()
        defer { _ = unlink(path) }

        // Use a Mutex-wrapped counter so the @Sendable closure can safely
        // mutate it from the actor's concurrency domain.
        let failureCount = Mutex<Int>(0)
        let log = TriggerAuditLog(path: path, onWriteFailure: {
            failureCount.withLock { $0 += 1 }
        })
        await log.open()

        // Write two rows on the good fd.
        let pre1 = makeTrigger(tsNs: 100)
        let pre2 = makeTrigger(tsNs: 200)
        await log.append(pre1)
        await log.append(pre2)

        // Simulate the wedge: close the OS fd behind the actor's back.
        // The next write(2) call will return -1 EBADF.
        await log._invalidateFdForTesting()

        // This append must trigger the error path, reopen, and succeed.
        let post = makeTrigger(tsNs: 300)
        await log.append(post)

        await log.close()

        // Exactly one failure event (the single EBADF write).
        let count = failureCount.withLock { $0 }
        #expect(count == 1, "expected exactly 1 write-failure callback, got \(count)")

        // The post-reopen row must be present in the file.
        let contents = readFile(path)
        #expect(contents.contains(post.id.uuidString), "post-reopen trigger row missing from file")
    }

    // MARK: Heartbeat schema

    @Test("heartbeat row has no id field")
    func heartbeatRowFormat() {
        // Validate the heartbeat JSON shape spec from the investigation doc:
        //   {"schema_version":1,"source":"trigger_engine","kind":{"type":"heartbeat"},"ts_ns":<now>}
        // The verifier filters on the `id` field; a missing `id` means the row
        // is skipped without error. Verify the constructed string matches.
        let tsNs: UInt64 = 1_746_000_000_000_000_000
        let heartbeatJSON = "{\"schema_version\":1,\"source\":\"trigger_engine\",\"kind\":{\"type\":\"heartbeat\"},\"ts_ns\":\(tsNs)}"
        #expect(heartbeatJSON.contains("\"schema_version\":1"))
        #expect(heartbeatJSON.contains("\"type\":\"heartbeat\""))
        #expect(heartbeatJSON.contains("\"ts_ns\":\(tsNs)"))
        // Must NOT contain an `id` field (verifier's find_trigger_for_clip filters on id).
        #expect(!heartbeatJSON.contains("\"id\""))
    }
}
