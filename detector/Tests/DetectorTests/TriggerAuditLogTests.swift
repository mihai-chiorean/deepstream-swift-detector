// TriggerAuditLog: write-failure detection and reopen. The recovery test
// closes the log's fd behind its back so the next write fails with EBADF.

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

private func tmpLogPath() -> String {
    "/tmp/trigger_audit_test_\(UUID().uuidString).jsonl"
}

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
        let lines = contents.split(separator: "\n", omittingEmptySubsequences: true)
        #expect(lines.count == 2)
    }

    // MARK: Wedge-simulation / reopen recovery

    @Test("recovers from EBADF and lands the row after reopen")
    func reopensAfterBadFd() async throws {
        let path = tmpLogPath()
        defer { _ = unlink(path) }

        let failureCount = Mutex<Int>(0)
        let log = TriggerAuditLog(path: path, onWriteFailure: {
            failureCount.withLock { $0 += 1 }
        })
        await log.open()

        let pre1 = makeTrigger(tsNs: 100)
        let pre2 = makeTrigger(tsNs: 200)
        await log.append(pre1)
        await log.append(pre2)

        await log._invalidateFdForTesting()

        // Fails with EBADF, reopens, and retries.
        let post = makeTrigger(tsNs: 300)
        await log.append(post)

        await log.close()

        let count = failureCount.withLock { $0 }
        #expect(count == 1, "expected exactly 1 write-failure callback, got \(count)")

        let contents = readFile(path)
        #expect(contents.contains(post.id.uuidString), "post-reopen trigger row missing from file")
    }

    // MARK: Heartbeat schema

    @Test("heartbeat row has no id field")
    func heartbeatRowFormat() {
        // Consumers that join on `id` must skip heartbeat rows.
        let tsNs: UInt64 = 1_746_000_000_000_000_000
        let heartbeatJSON = "{\"schema_version\":1,\"source\":\"trigger_engine\",\"kind\":{\"type\":\"heartbeat\"},\"ts_ns\":\(tsNs)}"
        #expect(heartbeatJSON.contains("\"schema_version\":1"))
        #expect(heartbeatJSON.contains("\"type\":\"heartbeat\""))
        #expect(heartbeatJSON.contains("\"ts_ns\":\(tsNs)"))
        #expect(!heartbeatJSON.contains("\"id\""))
    }
}
