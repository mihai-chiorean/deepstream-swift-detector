// Reconnect pacing for pipeline readers.
//
// Rebuilding a DeepStream pipeline allocates a new nvinfer engine and buffer
// pool before the previous teardown's memory is reclaimed, so rebuilds are
// rate-limited per reader (ReconnectDebounce) and serialized process-wide
// (ReconnectGate).
//
//   let delay = reconnectDebounce.remainingDelay(now: reconnectGateNow())
//   if delay > .zero { try? await Task.sleep(for: delay) }
//   guard await ReconnectGate.shared.acquire() == .granted else { /* retry */ }
//   reconnectDebounce.markReconnect(now: reconnectGateNow())
//   try startPipeline(...)
//   await ReconnectGate.shared.release()

import Logging

#if canImport(Glibc)
    import Glibc
#elseif canImport(Musl)
    import Musl
#endif

// MARK: - Configuration

public enum Constants {
    /// Minimum gap (s) between rebuilds of one reader. RECONNECT_DEBOUNCE_SECONDS.
    public static let reconnectDebounceSeconds: UInt64 =
        UInt64(envInt("RECONNECT_DEBOUNCE_SECONDS") ?? 5)

    /// Longest one `ReconnectGate.acquire()` waits before returning `.timedOut`.
    /// RECONNECT_LOCK_TIMEOUT_SECONDS.
    public static let reconnectLockTimeoutSeconds: UInt64 =
        UInt64(envInt("RECONNECT_LOCK_TIMEOUT_SECONDS") ?? 30)

    private static func envInt(_ key: String) -> Int? {
        guard let ptr = getenv(key) else { return nil }
        return Int(String(cString: ptr))
    }
}

// MARK: - ReconnectGate

public enum ReconnectGateAcquisition: Sendable, Equatable {
    /// The caller owns the gate and must call `release()` once.
    case granted
    /// The wait expired. The caller does not own the gate: no rebuild, no `release()`.
    case timedOut
    /// The calling task was cancelled. Same ownership rules as `.timedOut`.
    case cancelled
}

/// Serializes pipeline rebuilds: one owner at a time, FIFO waiters.
///
/// Each waiter has an id and a timer. Grant, timeout and cancellation all
/// resolve by removing the waiter by id, and only the path that removes it
/// resumes its continuation, so each is resumed exactly once. `release()` hands
/// ownership to exactly one waiter.
public actor ReconnectGate {

    // MARK: Shared singleton

    public static let shared = ReconnectGate()

    /// Tests create their own gates; production uses `shared`.
    private let now: @Sendable () -> ContinuousClock.Instant

    /// `now` is injectable so tests can pass a deadline without sleeping.
    public init(now: @escaping @Sendable () -> ContinuousClock.Instant = { .now }) {
        self.now = now
    }

    // MARK: State

    private struct Waiter {
        let id: UInt64
        let continuation: CheckedContinuation<ReconnectGateAcquisition, Never>
        let timer: Task<Void, Never>
        /// Absolute expiry. `release()` checks it so a waiter whose timer task
        /// has not run yet is still never granted.
        let deadline: ContinuousClock.Instant
    }

    /// True while an owner holds the gate, including during a hand-off.
    private var locked: Bool = false
    private var nextWaiterID: UInt64 = 0
    private var waiters: [Waiter] = []

    private let logger = Logger(label: "ReconnectGate")

    /// Queued waiters; for tests and diagnostics.
    public var waiterCount: Int { waiters.count }

    // MARK: Lock acquisition / release

    /// Returns `.granted` at once if the gate is free; otherwise suspends until
    /// ownership is handed over, `timeout` elapses, or the task is cancelled.
    /// Only `.granted` means the caller owns the gate.
    @discardableResult
    public func acquire(
        timeout: Duration = .seconds(Int64(Constants.reconnectLockTimeoutSeconds))
    ) async -> ReconnectGateAcquisition {
        if Task.isCancelled { return .cancelled }
        guard locked else {
            locked = true
            return .granted
        }

        let id = nextWaiterID
        nextWaiterID &+= 1

        return await withTaskCancellationHandler {
            await withCheckedContinuation { (continuation: CheckedContinuation<ReconnectGateAcquisition, Never>) in
                // Cancelled between the check above and registration.
                if Task.isCancelled {
                    continuation.resume(returning: .cancelled)
                    return
                }
                let deadline = now() + timeout
                let timer = Task { [weak self] in
                    do { try await Task.sleep(for: timeout) } catch { return }
                    await self?.expire(id)
                }
                waiters.append(Waiter(id: id, continuation: continuation, timer: timer, deadline: deadline))
            }
        } onCancel: {
            Task { await self.cancel(id) }
        }
    }

    /// Call after the rebuild, whether it succeeded or failed. Only the task
    /// whose `acquire()` returned `.granted` may call it.
    public func release() {
        guard locked else {
            logger.warning("ReconnectGate: release() called while not held; ignored")
            return
        }
        // Grant the first waiter that has not expired; resolve expired ones as
        // timed out (their timer may simply not have run yet).
        while !waiters.isEmpty {
            let next = waiters.removeFirst()
            next.timer.cancel()
            if next.deadline <= now() {
                next.continuation.resume(returning: .timedOut)
                continue
            }
            // `locked` stays true: ownership moves directly to `next`.
            next.continuation.resume(returning: .granted)
            return
        }
        locked = false
    }

    // MARK: Private helpers

    private func expire(_ id: UInt64) {
        guard let waiter = remove(id) else { return }
        logger.warning(
            "ReconnectGate: acquire timed out; caller must not rebuild",
            metadata: ["waiters": "\(waiters.count)"]
        )
        waiter.continuation.resume(returning: .timedOut)
    }

    private func cancel(_ id: UInt64) {
        guard let waiter = remove(id) else { return }
        waiter.continuation.resume(returning: .cancelled)
    }

    private func remove(_ id: UInt64) -> Waiter? {
        guard let index = waiters.firstIndex(where: { $0.id == id }) else { return nil }
        let waiter = waiters.remove(at: index)
        waiter.timer.cancel()
        return waiter
    }
}

// MARK: - ReconnectDebounce

/// Per-reader rebuild timestamp, owned by the reader actor.
///
/// A plain value: it reads no clock and never sleeps. The actor passes `now`
/// (see `reconnectGateNow()`), sleeps for `remainingDelay`, then calls
/// `markReconnect(now:)`, so state stays on the actor and tests inject a clock.
public struct ReconnectDebounce: Sendable {

    /// Monotonic ns of the last rebuild; nil until the first `markReconnect`.
    private var lastReconnectNs: UInt64?

    public init() {}

    /// Time left before the next rebuild may start; `.zero` if none has been
    /// recorded or the floor has passed. Called before the exponential backoff,
    /// so the floor holds even when the backoff is short.
    public func remainingDelay(
        now: UInt64,
        floorSeconds: UInt64 = Constants.reconnectDebounceSeconds
    ) -> Duration {
        guard let last = lastReconnectNs else { return .zero }
        let floorNs = floorSeconds &* 1_000_000_000
        let elapsed = now > last ? now - last : 0
        guard elapsed < floorNs else { return .zero }
        return .nanoseconds(Int64(clamping: floorNs - elapsed))
    }

    /// Call immediately before the rebuild, so the floor is measured from the
    /// rebuild rather than from the error that caused it.
    public mutating func markReconnect(now: UInt64) {
        lastReconnectNs = now
    }
}

// MARK: - Monotonic clock helper

/// CLOCK_MONOTONIC nanoseconds, immune to wall-clock steps.
public func reconnectGateNow() -> UInt64 {
    var ts = timespec()
    clock_gettime(CLOCK_MONOTONIC, &ts)
    return UInt64(ts.tv_sec) * 1_000_000_000 + UInt64(ts.tv_nsec)
}
