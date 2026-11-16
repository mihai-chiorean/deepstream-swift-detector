// ReconnectGateConcurrencyTests.swift
// Debounce math (injected clock) and ReconnectGate ownership, timeout and
// cancellation semantics.
//
// The gate tests never use a sleep to order events: they poll the gate's own
// waiter count. Real time only appears as the short timeouts under test.

import Synchronization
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

// MARK: - ReconnectDebounce

@Suite("ReconnectDebounce remainingDelay")
struct ReconnectDebounceMathTests {

    private let sec: UInt64 = 1_000_000_000

    @Test("no delay before the first reconnect is recorded")
    func noDelayBeforeFirstMark() {
        let debounce = ReconnectDebounce()
        #expect(debounce.remainingDelay(now: 0, floorSeconds: 5) == .zero)
        #expect(debounce.remainingDelay(now: 123 * sec, floorSeconds: 5) == .zero)
    }

    @Test("full floor remains immediately after a mark")
    func fullFloorRightAfterMark() {
        var debounce = ReconnectDebounce()
        debounce.markReconnect(now: 100 * sec)
        #expect(debounce.remainingDelay(now: 100 * sec, floorSeconds: 5) == .seconds(5))
    }

    @Test("remaining delay shrinks as the injected clock advances")
    func remainingShrinksWithClock() {
        var debounce = ReconnectDebounce()
        debounce.markReconnect(now: 100 * sec)
        #expect(debounce.remainingDelay(now: 102 * sec, floorSeconds: 5) == .seconds(3))
        #expect(
            debounce.remainingDelay(now: 104 * sec + 250_000_000, floorSeconds: 5)
                == .milliseconds(750)
        )
        #expect(
            debounce.remainingDelay(now: 100 * sec + 1, floorSeconds: 5)
                == .nanoseconds(5 * 1_000_000_000 - 1)
        )
    }

    @Test("no delay once the floor has elapsed, including exactly at the floor")
    func noDelayAfterFloor() {
        var debounce = ReconnectDebounce()
        debounce.markReconnect(now: 100 * sec)
        #expect(debounce.remainingDelay(now: 105 * sec, floorSeconds: 5) == .zero)
        #expect(debounce.remainingDelay(now: 500 * sec, floorSeconds: 5) == .zero)
    }

    @Test("a zero floor never delays")
    func zeroFloor() {
        var debounce = ReconnectDebounce()
        debounce.markReconnect(now: 100 * sec)
        #expect(debounce.remainingDelay(now: 100 * sec, floorSeconds: 0) == .zero)
    }

    @Test("a clock reading before the mark counts as zero elapsed, not underflow")
    func clockBehindMark() {
        var debounce = ReconnectDebounce()
        debounce.markReconnect(now: 100 * sec)
        #expect(debounce.remainingDelay(now: 90 * sec, floorSeconds: 5) == .seconds(5))
    }

    @Test("marking again restarts the floor")
    func remarkRestartsFloor() {
        var debounce = ReconnectDebounce()
        debounce.markReconnect(now: 100 * sec)
        debounce.markReconnect(now: 110 * sec)
        #expect(debounce.remainingDelay(now: 112 * sec, floorSeconds: 5) == .seconds(3))
    }

    @Test("is a Sendable value type: copies are independent")
    func valueSemantics() {
        func requireSendable<T: Sendable>(_: T.Type) {}
        requireSendable(ReconnectDebounce.self)

        var original = ReconnectDebounce()
        let copy = original
        original.markReconnect(now: 100 * sec)
        #expect(copy.remainingDelay(now: 100 * sec, floorSeconds: 5) == .zero)
        #expect(original.remainingDelay(now: 100 * sec, floorSeconds: 5) == .seconds(5))
    }
}

// MARK: - ReconnectGate

/// Shareable mutable state for tasks (`Mutex` itself is noncopyable).
private final class Locked<Value: Sendable>: Sendable {
    private let mutex: Mutex<Value>
    init(_ value: Value) { mutex = Mutex(value) }
    func withLock<R: Sendable>(_ body: (inout Value) -> R) -> R { mutex.withLock { body(&$0) } }
}

/// Poll the gate's own queue until it holds `count` waiters. Ordering by state,
/// not by sleeping a guessed duration.
private func waitForWaiters(_ gate: ReconnectGate, _ count: Int) async {
    let deadline = monotonicMs() + 5_000
    while true {
        let have = await gate.waiterCount
        if have == count { return }
        if monotonicMs() > deadline {
            Issue.record("gate never reached \(count) waiters (has \(have))")
            return
        }
        await Task.yield()
    }
}

@Suite("ReconnectGate ownership, timeout, cancellation")
struct ReconnectGateConcurrencyTests {

    private let longTimeout: Duration = .seconds(60)

    @Test("an expired waiter is not granted; the next release hands the gate to a live waiter",
          .timeLimit(.minutes(1)))
    func expiredWaiterIsNotGranted() async {
        let gate = ReconnectGate()
        #expect(await gate.acquire() == .granted)

        // B expires while the holder is still inside.
        let expired = await gate.acquire(timeout: .milliseconds(30))
        #expect(expired == .timedOut)
        #expect(await gate.waiterCount == 0)

        // C queues afterwards with a long timeout.
        let c = Task { await gate.acquire(timeout: longTimeout) }
        await waitForWaiters(gate, 1)

        await gate.release()
        #expect(await c.value == .granted)

        // C owns the gate: a further acquire must still be refused. The expired
        // waiter's non-grant must not have freed the lock under the holder.
        #expect(await gate.acquire(timeout: .milliseconds(30)) == .timedOut)

        await gate.release()
        #expect(await gate.acquire(timeout: .milliseconds(30)) == .granted)
    }

    @Test("each release hands ownership to exactly one waiter, FIFO", .timeLimit(.minutes(1)))
    func exactlyOneOwnerPerRelease() async {
        let gate = ReconnectGate()
        #expect(await gate.acquire() == .granted)

        let order = Locked<[Int]>([])
        var tasks: [Task<ReconnectGateAcquisition, Never>] = []
        for n in 1 ... 3 {
            tasks.append(Task {
                let r = await gate.acquire(timeout: longTimeout)
                if r == .granted { order.withLock { $0.append(n) } }
                return r
            })
            await waitForWaiters(gate, n)  // fixes the enqueue order
        }

        await gate.release()
        #expect(await tasks[0].value == .granted)
        #expect(await gate.waiterCount == 2, "one release must wake exactly one waiter")
        #expect(order.withLock { $0 } == [1])

        await gate.release()
        #expect(await tasks[1].value == .granted)
        #expect(await gate.waiterCount == 1)

        await gate.release()
        #expect(await tasks[2].value == .granted)
        #expect(await gate.waiterCount == 0)
        #expect(order.withLock { $0 } == [1, 2, 3])

        await gate.release()
        #expect(await gate.acquire(timeout: .milliseconds(30)) == .granted)
    }

    @Test("never two owners at once under contention", .timeLimit(.minutes(1)))
    func mutualExclusionUnderContention() async {
        let gate = ReconnectGate()
        let state = Locked<(inside: Int, maxInside: Int)>((0, 0))
        let granted = Locked<Int>(0)

        await withTaskGroup(of: Void.self) { group in
            for _ in 0 ..< 25 {
                group.addTask {
                    guard await gate.acquire(timeout: longTimeout) == .granted else { return }
                    state.withLock { s in
                        s.inside += 1
                        s.maxInside = max(s.maxInside, s.inside)
                    }
                    await Task.yield()
                    state.withLock { $0.inside -= 1 }
                    granted.withLock { $0 += 1 }
                    await gate.release()
                }
            }
        }
        #expect(state.withLock { $0.maxInside } == 1)
        #expect(granted.withLock { $0 } == 25)
    }

    @Test("release skips a waiter whose deadline passed before its timer ran", .timeLimit(.minutes(1)))
    func releaseSkipsExpiredDeadline() async {
        // Injected clock; the real timers (60 s) never fire during the test.
        let clock = Locked<ContinuousClock.Instant>(.now)
        let gate = ReconnectGate(now: { clock.withLock { $0 } })
        #expect(await gate.acquire() == .granted)

        let b = Task { await gate.acquire(timeout: .seconds(10)) }
        await waitForWaiters(gate, 1)
        let c = Task { await gate.acquire(timeout: .seconds(60)) }
        await waitForWaiters(gate, 2)

        // B's deadline passes; its timer task has not run.
        clock.withLock { $0 = $0 + .seconds(11) }
        await gate.release()

        #expect(await b.value == .timedOut)
        #expect(await c.value == .granted)
        #expect(await gate.waiterCount == 0)

        // C owns the gate; B's expiry did not free it.
        #expect(await gate.acquire(timeout: .milliseconds(30)) == .timedOut)
        await gate.release()
        #expect(await gate.acquire(timeout: .milliseconds(30)) == .granted)
    }

    @Test("release frees the gate when every queued waiter has expired", .timeLimit(.minutes(1)))
    func releaseWithOnlyExpiredWaiters() async {
        let clock = Locked<ContinuousClock.Instant>(.now)
        let gate = ReconnectGate(now: { clock.withLock { $0 } })
        #expect(await gate.acquire() == .granted)
        let b = Task { await gate.acquire(timeout: .seconds(10)) }
        await waitForWaiters(gate, 1)
        clock.withLock { $0 = $0 + .seconds(11) }
        await gate.release()
        #expect(await b.value == .timedOut)
        #expect(await gate.acquire(timeout: .milliseconds(30)) == .granted)
    }

    @Test("a waiter times out without any release", .timeLimit(.minutes(1)))
    func timeoutFiresWithoutRelease() async {
        let gate = ReconnectGate()
        #expect(await gate.acquire() == .granted)  // holder never releases

        let start = monotonicMs()
        let result = await gate.acquire(timeout: .milliseconds(50))
        let elapsed = monotonicMs() - start

        #expect(result == .timedOut)
        #expect(elapsed >= 40, "returned after \(elapsed) ms, before the 50 ms timeout")
        #expect(await gate.waiterCount == 0, "the timed-out waiter must leave the queue")
    }

    @Test("cancelling a waiting task removes it and resumes it as cancelled", .timeLimit(.minutes(1)))
    func cancellationRemovesWaiter() async {
        let gate = ReconnectGate()
        #expect(await gate.acquire() == .granted)

        let waiter = Task { await gate.acquire(timeout: longTimeout) }
        await waitForWaiters(gate, 1)

        waiter.cancel()
        #expect(await waiter.value == .cancelled)
        #expect(await gate.waiterCount == 0)

        // The cancelled waiter must not receive the next hand-off.
        await gate.release()
        #expect(await gate.acquire(timeout: .milliseconds(30)) == .granted)
    }

    @Test("an already-cancelled task neither waits nor takes the gate", .timeLimit(.minutes(1)))
    func preCancelledAcquire() async {
        let gate = ReconnectGate()
        let task = Task {
            while !Task.isCancelled { await Task.yield() }
            return await gate.acquire(timeout: longTimeout)
        }
        task.cancel()
        #expect(await task.value == .cancelled)
        #expect(await gate.acquire(timeout: .milliseconds(30)) == .granted)
    }

    @Test("release without a holder does not make the gate double-grantable", .timeLimit(.minutes(1)))
    func strayReleaseIgnored() async {
        let gate = ReconnectGate()
        await gate.release()
        #expect(await gate.acquire() == .granted)
        #expect(await gate.acquire(timeout: .milliseconds(30)) == .timedOut)
    }

    @Test("timeout racing release resumes every waiter exactly once", .timeLimit(.minutes(2)))
    func timeoutRaceWithRelease() async {
        // A double resume traps in CheckedContinuation; a leaked one hangs the
        // task and trips the time limit.
        for _ in 0 ..< 200 {
            let gate = ReconnectGate()
            #expect(await gate.acquire() == .granted)
            let waiter = Task { await gate.acquire(timeout: .milliseconds(1)) }
            await Task.yield()
            await gate.release()
            let result = await waiter.value
            #expect(result == .granted || result == .timedOut)
            if result == .granted { await gate.release() }
            #expect(await gate.waiterCount == 0)
        }
    }
}
