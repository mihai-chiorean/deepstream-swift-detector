// ReconnectDebounce (minimum spacing between rebuilds) and ReconnectGate
// (one pipeline rebuild at a time, FIFO).

import Testing
import DetectorCore

#if canImport(Glibc)
    import Glibc
#elseif canImport(Musl)
    import Musl
#endif

private func monotonicMs() -> UInt64 {
    var ts = timespec()
    clock_gettime(CLOCK_MONOTONIC, &ts)
    return UInt64(ts.tv_sec) * 1_000 + UInt64(ts.tv_nsec) / 1_000_000
}

@Suite("ReconnectDebounce")
struct ReconnectDebounceTests {

    @Test("no wait on first call — no prior reconnect recorded")
    func noWaitOnFirstCall() async {
        let debounce = ReconnectDebounce(label: "test-first")
        let before = monotonicMs()
        await debounce.waitForDebounce(floorSeconds: 5)
        let elapsed = monotonicMs() - before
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

        try? await Task.sleep(nanoseconds: 250_000_000)

        let before = monotonicMs()
        await debounce.waitForDebounce(floorSeconds: 0)
        let elapsed = monotonicMs() - before
        #expect(elapsed < 100, "Expected immediate return but took \(elapsed) ms")
    }

    @Test("sleeps to enforce floor when called immediately after markReconnect")
    func sleepsToEnforceFloor() async {
        let debounce = ReconnectDebounce(label: "test-sleep")
        debounce.markReconnect()
        let before = monotonicMs()
        await debounce.waitForDebounce(floorSeconds: 1)
        let elapsed = monotonicMs() - before
        #expect(elapsed >= 900, "Expected ≥ 900 ms sleep but got \(elapsed) ms")
        #expect(elapsed < 3_000, "Expected < 3000 ms but got \(elapsed) ms")
    }

    @Test("second call returns immediately once floor has elapsed from first mark")
    func subsequentCallFastAfterFloor() async {
        let debounce = ReconnectDebounce(label: "test-subsequent")
        debounce.markReconnect()

        await debounce.waitForDebounce(floorSeconds: 0)
        debounce.markReconnect()

        let before = monotonicMs()
        await debounce.waitForDebounce(floorSeconds: 0)
        let elapsed = monotonicMs() - before
        #expect(elapsed < 100)
    }
}

@Suite("ReconnectGate")
struct ReconnectGateTests {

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

        await gate.acquire()

        let acquirer2 = Task {
            let t0 = monotonicMs()
            await gate.acquire()
            let waited = monotonicMs() - t0
            await gate.release()
            return waited
        }

        try? await Task.sleep(nanoseconds: 50_000_000)
        await gate.release()

        let waited2 = await acquirer2.value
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

        // Two branches each hold the gate across a simulated 20 ms rebuild.
        await withTaskGroup(of: Void.self) { group in
            for _ in 0 ..< 2 {
                group.addTask {
                    await gate.acquire()
                    await counter.enter()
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
        #expect(Bool(true))
    }

    @Test("three concurrent waiters are served in FIFO order")
    func fifoBehavior() async {
        let gate = freshGate()

        await gate.acquire()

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
        // The sleeps stagger enqueue order; they are not a hard guarantee.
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

        try? await Task.sleep(nanoseconds: 50_000_000)

        await gate.release()

        _ = await (w1.value, w2.value, w3.value)

        let order = await tracker.order
        #expect(order == [1, 2, 3], "Expected FIFO order [1,2,3] but got \(order)")
    }
}
