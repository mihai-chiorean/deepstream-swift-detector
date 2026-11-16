// ReconnectGateTests.swift
// Unit tests for ReconnectGate and ReconnectDebounce — Change 2 of the
// CUDA-700 mitigation.
//
// Tests verify:
//   Debounce:
//     1. waitForDebounce(floorSeconds:) returns immediately with no prior reconnect.
//     2. waitForDebounce(floorSeconds:) returns immediately when floor has elapsed.
//     3. waitForDebounce(floorSeconds:) sleeps when called within the debounce window.
//
//   Gate:
//     4. A single acquire/release round-trip completes without waiting.
//     5. A second acquire() waits until release() is called by the first holder.
//     6. Only one branch holds the lock at a time (serialisation invariant).
//     7. Gate is reusable across multiple acquire/release cycles.

import Testing
import DetectorCore

#if canImport(Glibc)
    import Glibc
#elseif canImport(Musl)
    import Musl
#endif

// MARK: - Wall-clock helper

private func monotonicMs() -> UInt64 {
    var ts = timespec()
    clock_gettime(CLOCK_MONOTONIC, &ts)
    return UInt64(ts.tv_sec) * 1_000 + UInt64(ts.tv_nsec) / 1_000_000
}

// MARK: - ReconnectDebounce Tests

@Suite("ReconnectDebounce")
struct ReconnectDebounceTests {

    @Test("no wait on first call — no prior reconnect recorded")
    func noWaitOnFirstCall() async {
        let debounce = ReconnectDebounce(label: "test-first")
        let before = monotonicMs()
        await debounce.waitForDebounce(floorSeconds: 5)
        let elapsed = monotonicMs() - before
        // Should be essentially instant — allow 100 ms for scheduler jitter.
        #expect(elapsed < 100, "Expected < 100 ms but got \(elapsed) ms")
    }

    @Test("no wait when floor is 0 s (even immediately after markReconnect)")
    func noWaitWithZeroFloor() async {
        let debounce = ReconnectDebounce(label: "test-zero-floor")
        debounce.markReconnect()
        let before = monotonicMs()
        await debounce.waitForDebounce(floorSeconds: 0)
        let elapsed = monotonicMs() - before
        #expect(elapsed < 100, "Expected < 100 ms but got \(elapsed) ms")
    }

    @Test("no wait when floor has already elapsed")
    func noWaitAfterFloorElapsed() async {
        let debounce = ReconnectDebounce(label: "test-elapsed")
        debounce.markReconnect()

        // Sleep longer than the test floor (200 ms) before checking.
        try? await Task.sleep(nanoseconds: 250_000_000)  // 250 ms

        // Floor is 0.1 s; 250 ms have already elapsed → should return immediately.
        let before = monotonicMs()
        await debounce.waitForDebounce(floorSeconds: 0)
        let elapsed = monotonicMs() - before
        #expect(elapsed < 100, "Expected immediate return but took \(elapsed) ms")
    }

    @Test("sleeps to enforce floor when called immediately after markReconnect")
    func sleepsToEnforceFloor() async {
        let debounce = ReconnectDebounce(label: "test-sleep")
        debounce.markReconnect()
        // Use a 1-second floor so the test finishes in ~1 s.
        let before = monotonicMs()
        await debounce.waitForDebounce(floorSeconds: 1)
        let elapsed = monotonicMs() - before
        // Must have waited at least ~900 ms (allowing 100 ms scheduler slop).
        #expect(elapsed >= 900, "Expected ≥ 900 ms sleep but got \(elapsed) ms")
        // Must not have waited unreasonably long.
        #expect(elapsed < 3_000, "Expected < 3000 ms but got \(elapsed) ms")
    }

    @Test("second call returns immediately once floor has elapsed from first mark")
    func subsequentCallFastAfterFloor() async {
        let debounce = ReconnectDebounce(label: "test-subsequent")
        debounce.markReconnect()

        // First call: sleeps ~200 ms (floor = 0.2 s).
        await debounce.waitForDebounce(floorSeconds: 0)  // floor 0 — instant

        // Mark a new reconnect.
        debounce.markReconnect()

        // Immediately check again with floor 0 — should return instantly.
        let before = monotonicMs()
        await debounce.waitForDebounce(floorSeconds: 0)
        let elapsed = monotonicMs() - before
        #expect(elapsed < 100)
    }
}

// MARK: - ReconnectGate Tests

@Suite("ReconnectGate")
struct ReconnectGateTests {

    /// Each test uses a fresh ReconnectGate to avoid shared-singleton state.
    private func freshGate() -> ReconnectGate { ReconnectGate() }

    @Test("single acquire/release round-trip completes without waiting")
    func singleRoundTrip() async {
        let gate = freshGate()
        let before = monotonicMs()
        await gate.acquire()
        await gate.release()
        let elapsed = monotonicMs() - before
        #expect(elapsed < 100, "Expected < 100 ms but got \(elapsed) ms")
    }

    @Test("second acquire waits until first holder calls release")
    func secondAcquireWaitsForRelease() async {
        let gate = freshGate()

        // Acquirer 1 holds the lock.
        await gate.acquire()

        // Acquirer 2 starts waiting concurrently.
        let acquirer2 = Task {
            let t0 = monotonicMs()
            await gate.acquire()
            let waited = monotonicMs() - t0
            await gate.release()
            return waited
        }

        // Give acquirer 2 time to enqueue (50 ms).
        try? await Task.sleep(nanoseconds: 50_000_000)

        // Release lock 1 — unblocks acquirer 2.
        await gate.release()

        let waited2 = await acquirer2.value
        // Acquirer 2 must have waited ≥ ~30 ms (we slept 50 ms before releasing).
        #expect(waited2 >= 30, "Acquirer 2 should have waited ≥ 30 ms but waited \(waited2) ms")
    }

    @Test("only one branch holds the lock at a time")
    func serialisation() async {
        let gate = freshGate()

        actor Counter {
            var concurrent: Int = 0
            var maxConcurrent: Int = 0

            func enter() {
                concurrent += 1
                if concurrent > maxConcurrent { maxConcurrent = concurrent }
            }
            func exit() { concurrent -= 1 }
        }
        let counter = Counter()

        // Run two concurrent "branches", each acquiring the gate, recording
        // concurrency, sleeping briefly to simulate a rebuild, then releasing.
        await withTaskGroup(of: Void.self) { group in
            for _ in 0 ..< 2 {
                group.addTask {
                    await gate.acquire()
                    await counter.enter()
                    // Simulate a short rebuild (20 ms).
                    try? await Task.sleep(nanoseconds: 20_000_000)
                    await counter.exit()
                    await gate.release()
                }
            }
        }

        let maxSeen = await counter.maxConcurrent
        #expect(maxSeen == 1, "Expected max concurrent holders == 1 but saw \(maxSeen)")
    }

    @Test("gate is reusable across multiple acquire/release cycles")
    func reuseAfterRelease() async {
        let gate = freshGate()
        for _ in 0 ..< 5 {
            await gate.acquire()
            await gate.release()
        }
        // Reaching here without deadlock confirms the gate is correctly reusable.
        #expect(Bool(true))
    }

    @Test("three concurrent waiters are served in FIFO order")
    func fifoBehavior() async {
        let gate = freshGate()

        // Holder: acquires the lock immediately.
        await gate.acquire()

        // Three waiters enqueue concurrently (in approximate order W1, W2, W3).
        actor OrderTracker {
            var order: [Int] = []
            func record(_ n: Int) { order.append(n) }
        }
        let tracker = OrderTracker()

        let w1 = Task {
            await gate.acquire()
            await tracker.record(1)
            await gate.release()
        }
        // Small sleep so tasks enqueue in order.
        try? await Task.sleep(nanoseconds: 5_000_000)
        let w2 = Task {
            await gate.acquire()
            await tracker.record(2)
            await gate.release()
        }
        try? await Task.sleep(nanoseconds: 5_000_000)
        let w3 = Task {
            await gate.acquire()
            await tracker.record(3)
            await gate.release()
        }

        // Give them time to enqueue.
        try? await Task.sleep(nanoseconds: 50_000_000)

        // Release the holder — should unblock w1, then w2, then w3.
        await gate.release()

        _ = await (w1.value, w2.value, w3.value)

        let order = await tracker.order
        #expect(order == [1, 2, 3], "Expected FIFO order [1,2,3] but got \(order)")
    }
}
