// Reconnect pacing for pipeline readers.
//
// Rebuilding a DeepStream pipeline allocates a new nvinfer engine and buffer
// pool before the previous teardown's memory is reclaimed, so rebuilds are
// rate-limited per reader (ReconnectDebounce) and serialized process-wide
// (ReconnectGate).
//
//   await reconnectDebounce.waitForDebounce()
//   await ReconnectGate.shared.acquire()
//   reconnectDebounce.markReconnect()
//   try startPipeline(...)
//   await ReconnectGate.shared.release()

import Logging

#if canImport(Glibc)
    import Glibc
#elseif canImport(Musl)
    import Musl
#endif

// MARK: - Configuration

extension Constants {
    /// Minimum gap (s) between rebuilds of one reader. RECONNECT_DEBOUNCE_SECONDS.
    public static let reconnectDebounceSeconds: UInt64 =
        UInt64(envInt("RECONNECT_DEBOUNCE_SECONDS") ?? 5)

    /// Age (s) after which a queued waiter is no longer granted the gate. It is
    /// checked only inside `release()`; nothing wakes a waiter on a timer.
    /// RECONNECT_LOCK_TIMEOUT_SECONDS.
    public static let reconnectLockTimeoutSeconds: UInt64 =
        UInt64(envInt("RECONNECT_LOCK_TIMEOUT_SECONDS") ?? 30)
}

// MARK: - ReconnectGate

/// Serializes pipeline rebuilds: one holder at a time, FIFO waiters.
///
/// Waiters resume only when the holder calls `release()`. If the holder never
/// releases, waiters stay suspended; there is no timeout wakeup and no
/// cancellation. At `release()`, waiters queued longer than
/// `reconnectLockTimeoutSeconds` are resumed *without* the lock, and the first
/// younger waiter is resumed as the new holder, so an expired waiter can
/// rebuild concurrently with the holder, and its own later `release()` clears
/// the lock while the holder is still inside.
public actor ReconnectGate {

    // MARK: Shared singleton

    public static let shared = ReconnectGate()

    /// Tests create their own gates; production uses `shared`.
    public init() {}

    // MARK: State

    private var locked: Bool = false

    /// FIFO waiters with their monotonic enqueue time (ns).
    private var waiters: [(continuation: CheckedContinuation<Void, Never>, enqueuedNs: UInt64)] = []

    private let logger = Logger(label: "ReconnectGate")

    // MARK: Lock acquisition / release

    public func acquire() async {
        guard locked else {
            locked = true
            return
        }
        let enqueuedNs = currentNs()
        await withCheckedContinuation { continuation in
            waiters.append((continuation: continuation, enqueuedNs: enqueuedNs))
        }
        // Resumed by release(), either as the new holder or, if expired,
        // without the gate.
    }

    /// Call after the rebuild, whether it succeeded or failed.
    public func release() {
        locked = false
        resumeNextWaiter()
    }

    // MARK: Private helpers

    private func resumeNextWaiter() {
        let timeoutNs = Constants.reconnectLockTimeoutSeconds * 1_000_000_000
        let nowNs = currentNs()

        while !waiters.isEmpty {
            let waiter = waiters.removeFirst()
            let waited = nowNs > waiter.enqueuedNs ? nowNs - waiter.enqueuedNs : 0

            if waited < timeoutNs {
                locked = true
                waiter.continuation.resume()
                return
            } else {
                // Expired: resumed without the lock. The caller cannot tell and
                // proceeds as if it held the gate.
                logger.warning(
                    "ReconnectGate: waiter timed out, resuming without lock",
                    metadata: ["waitedSeconds": "\(waited / 1_000_000_000)"]
                )
                waiter.continuation.resume()
            }
        }
    }
}

// MARK: - ReconnectDebounce

/// Per-reader rebuild timestamp and the sleep that enforces the debounce floor.
///
/// The `@unchecked Sendable` is not compiler-verified and the class has no lock.
/// `markReconnect()` runs on the owning reader actor, but the `async`
/// `waitForDebounce` methods are nonisolated, so they read `lastReconnectNs` on
/// the global executor. It is race-free only because the one owning reader
/// awaits each call before making the next.
public final class ReconnectDebounce: @unchecked Sendable {

    private var lastReconnectNs: UInt64 = 0
    private let logger: Logger

    public init(label: String) {
        self.logger = Logger(label: "ReconnectDebounce[\(label)]")
    }

    /// Sleeps until `reconnectDebounceSeconds` have passed since `markReconnect()`.
    /// Called before the exponential backoff, so the floor applies even when the
    /// backoff is short.
    public func waitForDebounce() async {
        await waitForDebounce(floorSeconds: Constants.reconnectDebounceSeconds)
    }

    public func waitForDebounce(floorSeconds: UInt64) async {
        let floorNs = floorSeconds * 1_000_000_000
        guard lastReconnectNs > 0 else { return }

        let nowNs = currentNs()
        let elapsed = nowNs > lastReconnectNs ? nowNs - lastReconnectNs : 0
        guard elapsed < floorNs else { return }

        let remaining = floorNs - elapsed
        logger.info(
            "Reconnect debounce: sleeping to enforce floor",
            metadata: [
                "floorSeconds": "\(Constants.reconnectDebounceSeconds)",
                "remainingMs": "\(remaining / 1_000_000)",
            ]
        )
        try? await Task.sleep(nanoseconds: remaining)
    }

    /// Call immediately before the rebuild, so the floor is measured from the
    /// rebuild rather than from the error that caused it.
    public func markReconnect() {
        lastReconnectNs = currentNs()
    }
}

// MARK: - Monotonic clock helper

/// CLOCK_MONOTONIC nanoseconds, immune to wall-clock steps.
func reconnectGateNow() -> UInt64 {
    var ts = timespec()
    clock_gettime(CLOCK_MONOTONIC, &ts)
    return UInt64(ts.tv_sec) * 1_000_000_000 + UInt64(ts.tv_nsec)
}

private func currentNs() -> UInt64 { reconnectGateNow() }
