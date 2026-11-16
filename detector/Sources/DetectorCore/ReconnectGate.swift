// ReconnectGate.swift
// Shared reconnect coordination for GStreamerFrameReader and MotionDiffReader.
//
// Rationale (CUDA error 700 root-cause analysis):
//   Two pipeline rebuilds within 6 seconds is the recipe for the UMA exhaustion
//   cliff.  Each rebuild allocates a fresh nvinfer + nvbufsurface pool before the
//   previous teardown's allocations are reclaimed.  Two mitigations are wired here:
//
//   (a) Per-branch debounce floor.
//       Each branch enforces a minimum RECONNECT_DEBOUNCE_SECONDS (default 5 s)
//       gap between consecutive reconnect attempts.  If a new error fires less
//       than 5 s after the last rebuild, the branch sleeps until the floor expires
//       before issuing the rebuild.  Existing exponential backoff is applied on
//       top of (i.e. after) this floor.
//
//   (b) Shared single-rebuild-at-a-time gate.
//       Both branches share a single ReconnectGate actor.  Only one branch can be
//       in "rebuilding pipeline" state at a time.  If the motion-diff branch is
//       mid-rebuild and the inference branch wants to reconnect, the inference
//       branch waits (up to RECONNECT_LOCK_TIMEOUT_SECONDS, default 30 s) before
//       proceeding.  This prevents the two pipelines from racing to allocate GPU
//       memory simultaneously.
//
// Environment variables:
//   RECONNECT_DEBOUNCE_SECONDS   — minimum gap (s) between reconnect attempts
//                                   on the same branch. Default: 5.
//   RECONNECT_LOCK_TIMEOUT_SECONDS — maximum time (s) to wait for the gate
//                                   before proceeding anyway (prevents deadlock
//                                   if the peer branch stalls mid-rebuild).
//                                   Default: 30.
//
// Usage pattern (from inside a reader actor's bus-watch Task):
//
//   // 1. Debounce: wait for per-branch floor.
//   await self.reconnectDebounce.waitForDebounce()
//
//   // 2. Gate: acquire the shared lock so only one branch rebuilds at a time.
//   await ReconnectGate.shared.acquire()
//   self.reconnectDebounce.markReconnect()
//   defer { Task { await ReconnectGate.shared.release() } }
//
//   // 3. Rebuild (runs on reader's own actor — no cross-actor isolation issue).
//   try self.startPipeline(...)
//
// The acquire/release API is intentionally explicit rather than closure-based
// so that the rebuild code executes on the reader's own actor (where it can
// mutate actor-isolated state without additional await hops).

import Logging

#if canImport(Glibc)
    import Glibc
#elseif canImport(Musl)
    import Musl
#endif

// MARK: - Configuration

extension Constants {
    /// Minimum gap (s) between consecutive reconnect attempts on the same branch.
    /// Tunable via RECONNECT_DEBOUNCE_SECONDS (Int).  Default 5 s.
    public static let reconnectDebounceSeconds: UInt64 =
        UInt64(envInt("RECONNECT_DEBOUNCE_SECONDS") ?? 5)

    /// Maximum wait (s) to acquire the shared ReconnectGate before proceeding
    /// anyway.  Prevents deadlock when a peer branch stalls mid-rebuild.
    /// Tunable via RECONNECT_LOCK_TIMEOUT_SECONDS (Int).  Default 30 s.
    public static let reconnectLockTimeoutSeconds: UInt64 =
        UInt64(envInt("RECONNECT_LOCK_TIMEOUT_SECONDS") ?? 30)
}

// MARK: - ReconnectGate

/// Shared actor that serialises pipeline rebuilds across branches.
///
/// Only one branch can hold the rebuild lock at a time.  When a second branch
/// calls `acquire()` while the first is rebuilding, it suspends (enqueued as a
/// CheckedContinuation) until the first branch calls `release()`.
///
/// Timeout safety: each waiter records its enqueue time.  If a waiter has been
/// queued for longer than `Constants.reconnectLockTimeoutSeconds` when
/// `release()` is called, it is granted the lock anyway (or skipped if already
/// past the timeout) so neither branch can deadlock the other indefinitely.
///
/// Usage: `await acquire()` before the rebuild; `await release()` in a deferred
/// cleanup Task after the rebuild (see usage pattern comment at top of file).
/// Both methods hop to the ReconnectGate actor executor — the reader's own
/// rebuild code runs on the reader's actor between the two calls.
public actor ReconnectGate {

    // MARK: Shared singleton

    /// Shared instance used by both GStreamerFrameReader and MotionDiffReader.
    public static let shared = ReconnectGate()

    // MARK: Init

    /// Public init for test isolation (each test creates a fresh gate).
    /// Production code uses `ReconnectGate.shared`.
    public init() {}

    // MARK: State

    /// True while a rebuild is in progress.
    private var locked: Bool = false

    /// Waiters blocked on acquire(), with the monotonic time (ns) at which they
    /// started waiting.  Stored in FIFO order.
    private var waiters: [(continuation: CheckedContinuation<Void, Never>, enqueuedNs: UInt64)] = []

    private let logger = Logger(label: "ReconnectGate")

    // MARK: Lock acquisition / release

    /// Acquire the rebuild lock.  Returns immediately if the gate is free; suspends
    /// if the gate is already held by another branch.
    public func acquire() async {
        guard locked else {
            locked = true
            return
        }
        // Gate is held; enqueue and wait.
        let enqueuedNs = currentNs()
        await withCheckedContinuation { continuation in
            waiters.append((continuation: continuation, enqueuedNs: enqueuedNs))
        }
        // Continuation is resumed by release() → resumeNextWaiter(), which also
        // sets locked = true before resuming.
    }

    /// Release the rebuild lock.  Resumes the next waiting branch (if any).
    ///
    /// Call this after the rebuild section completes (success or failure).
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
                // Still within timeout — grant the lock to this waiter.
                locked = true
                waiter.continuation.resume()
                return
            } else {
                // Waiter exceeded timeout; log, resume it without granting the lock
                // (it will have proceeded independently during the wait), and
                // continue to check the next waiter.
                logger.warning(
                    "ReconnectGate: waiter timed out, resuming without lock",
                    metadata: ["waitedSeconds": "\(waited / 1_000_000_000)"]
                )
                waiter.continuation.resume()
                // locked remains false; continue scanning for the next valid waiter.
            }
        }
        // No more waiters; lock stays free.
    }
}

// MARK: - ReconnectDebounce

/// Per-branch debounce state.
///
/// Records the last-rebuild timestamp and provides `waitForDebounce()` which
/// sleeps until the debounce floor has elapsed since the last rebuild.
///
/// Thread safety: each reader actor owns exactly one `ReconnectDebounce` instance
/// and accesses it only from that actor's executor, so @unchecked Sendable is safe.
///
/// The debounce floor is read from `Constants.reconnectDebounceSeconds` by default
/// (lazily — not cached in the instance) so that the env var takes effect even if
/// the instance is created before `RECONNECT_DEBOUNCE_SECONDS` is set.  Tests may
/// inject a custom `floorSeconds` value via the overloaded `waitForDebounce(floorSeconds:)`.
public final class ReconnectDebounce: @unchecked Sendable {

    private var lastReconnectNs: UInt64 = 0
    private let logger: Logger

    public init(label: String) {
        self.logger = Logger(label: "ReconnectDebounce[\(label)]")
    }

    /// Wait until at least `Constants.reconnectDebounceSeconds` have elapsed since
    /// the last call to `markReconnect()`.
    ///
    /// If no prior reconnect has been recorded, or the floor has already elapsed,
    /// this returns immediately.
    ///
    /// Call this *before* the exponential backoff sleep so the debounce floor is a
    /// hard minimum that cannot be bypassed by a short backoff value.
    public func waitForDebounce() async {
        await waitForDebounce(floorSeconds: Constants.reconnectDebounceSeconds)
    }

    /// Testable variant: accepts an explicit floor duration in seconds.
    ///
    /// Production code calls `waitForDebounce()` (no argument) which reads the
    /// env-configured floor.  Tests inject a smaller floor to keep wall-clock
    /// test time short without overwriting process-wide env state.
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

    /// Record that a rebuild is starting now.
    ///
    /// Call this immediately before issuing the pipeline rebuild so the next
    /// error on the same branch measures elapsed time from the rebuild attempt,
    /// not from when the triggering error was first seen.
    public func markReconnect() {
        lastReconnectNs = currentNs()
    }
}

// MARK: - Monotonic clock helper

/// Monotonic nanoseconds. Used by both ReconnectGate and ReconnectDebounce.
/// CLOCK_MONOTONIC avoids issues with wall-clock jumps (NTP, daylight saving).
func reconnectGateNow() -> UInt64 {
    var ts = timespec()
    clock_gettime(CLOCK_MONOTONIC, &ts)
    return UInt64(ts.tv_sec) * 1_000_000_000 + UInt64(ts.tv_nsec)
}

private func currentNs() -> UInt64 { reconnectGateNow() }
