// FrameLoopWatchdogTests.swift
// Unit tests for FrameLoopWatchdog — frame-loop stall detection.
//
// Tests verify:
//   1. Happy path: recordSample() called regularly → watchdog does NOT fire.
//   2. Stall path: recordSample() called once then stops → watchdog fires after timeout.
//   3. Startup grace: no recordSample() ever called → watchdog must NOT fire,
//      even past the timeout. (First-sample-initialises policy; see rationale in
//      FrameLoopWatchdog.swift.)
//   4. Rebuild grace: the old cycle's timestamp and late samples cannot fire the
//      watchdog while the replacement pipeline is starting.
//   5. Replacement first-frame grace has a bounded deadline.
//   6. Replacement startup failure invokes the fail-fast supervisor path.
//   7. Default exit code: watchdogExitCode is 99 (not 0), so the container supervisor will
//      respawn the container instead of treating the exit as intentional shutdown.

import Testing
import DetectorCore
import Synchronization

#if canImport(Glibc)
    import Glibc
#elseif canImport(Musl)
    import Musl
#endif

// MARK: - FrameLoopWatchdog Tests

@Suite("FrameLoopWatchdog")
struct FrameLoopWatchdogTests {

    // MARK: Test 1 — Happy path: no fire when samples arrive regularly

    /// Register recordSample() calls every 100 ms for 1 second with a 2-second
    /// timeout.  The watchdog must NOT fire.
    ///
    /// Wall-clock budget: ~1 s (10 × 100 ms sample loop) + 200 ms slack.
    @Test("no fire when samples arrive within timeout window")
    func happyPathNoFire() async {
        let watchdog = FrameLoopWatchdog(label: "test-happy")
        // Mutex<Bool> is Sendable; safe to capture in the onTimeout closure.
        let fired = Mutex(false)

        // Start the watchdog polling loop with a 2-second timeout.
        let watchdogTask = Task {
            await watchdog.start(timeoutSeconds: 2, onTimeout: {
                fired.withLock { $0 = true }
            })
        }

        // Send samples every 100 ms for 1 second (well within the 2 s timeout).
        for _ in 0 ..< 10 {
            watchdog.recordSample()
            try? await Task.sleep(nanoseconds: 100_000_000)  // 100 ms
        }

        // Give the watchdog one more poll opportunity (200 ms) to potentially
        // (incorrectly) fire after the sample loop ends.
        try? await Task.sleep(nanoseconds: 200_000_000)

        watchdogTask.cancel()
        #expect(!fired.withLock { $0 }, "Watchdog should NOT have fired with regular samples (every 100 ms, 2 s timeout)")
    }

    // MARK: Test 2 — Stall path: fire after samples stop

    /// Call recordSample() once, then stop.  The watchdog must fire once the
    /// timeout elapses.
    ///
    /// Timeout = 1 s; poll interval = 5 s (private constant in FrameLoopWatchdog).
    /// We wait 7 s to guarantee at least one poll cycle fires after the 1 s timeout.
    ///
    /// Wall-clock budget: ~7 s.
    @Test("fires after stall when first sample recorded then stops")
    func firesAfterStall() async {
        let watchdog = FrameLoopWatchdog(label: "test-stall")
        let fired = Mutex(false)

        // Start watchdog with 1-second timeout.
        let watchdogTask = Task {
            await watchdog.start(timeoutSeconds: 1, onTimeout: {
                fired.withLock { $0 = true }
            })
        }

        // Record a single sample to exit startup grace.
        watchdog.recordSample()

        // Wait long enough for the poll loop to wake up and detect the stall.
        // Poll interval is 5 s; timeout is 1 s; total wait 7 s ensures detection.
        try? await Task.sleep(nanoseconds: 7_000_000_000)

        watchdogTask.cancel()
        #expect(fired.withLock { $0 }, "Watchdog should have fired after stall (1 s timeout, 7 s elapsed with no samples)")
    }

    // MARK: Test 3 — Startup grace: no fire if no sample ever arrives

    /// Do not call recordSample() at all.  With a 1-second timeout and a wait
    /// of 7 seconds, the watchdog must NOT fire.
    ///
    /// Policy rationale (also in FrameLoopWatchdog.swift):
    ///   The watchdog guards "WAS producing, then stopped" — not "never started."
    ///   If the pipeline never produces frames, the existing bus-error / reconnect
    ///   path handles recovery (GStreamer emits EOS or rtspsrc "not-linked" errors
    ///   within seconds of a pipeline start failure).  Firing on zero-sample startup
    ///   would race with the reconnect path and cause double-exit on normal slow-start.
    ///
    /// Wall-clock budget: ~7 s.
    @Test("startup grace: no fire if no sample ever arrives")
    func startupGraceNoFire() async {
        let watchdog = FrameLoopWatchdog(label: "test-grace")
        let fired = Mutex(false)

        // Start watchdog with 1-second timeout.
        let watchdogTask = Task {
            await watchdog.start(timeoutSeconds: 1, onTimeout: {
                fired.withLock { $0 = true }
            })
        }

        // Intentionally do NOT call recordSample() — simulate a pipeline that
        // never started producing frames.

        // Wait well past the timeout + one full poll interval (5 s poll + 1 s timeout + 1 s slack).
        try? await Task.sleep(nanoseconds: 7_000_000_000)

        watchdogTask.cancel()
        #expect(!fired.withLock { $0 }, "Watchdog must NOT fire when no sample has ever been recorded (startup grace)")
    }

    // MARK: Test 4 — Rebuild lifecycle

    @Test("intentional rebuild ignores old samples and rearms on replacement sample")
    func rebuildLifecycle() async {
        let watchdog = FrameLoopWatchdog(label: "test-rebuild")
        let fired = Mutex(false)
        let watchdogTask = Task {
            await watchdog.start(
                timeoutSeconds: 1,
                pollInterval: .milliseconds(25),
                onTimeout: { fired.withLock { $0 = true } }
            )
        }

        // Simulate the last frame of the old pipeline, followed by EOS teardown.
        watchdog.recordSample()
        #expect(watchdog.lastSampleAge() != nil)
        watchdog.suspendMonitoring()

        // A late callback racing with teardown must not re-arm the old cycle.
        watchdog.recordSample()
        #expect(watchdog.lastSampleAge() == nil)
        try? await Task.sleep(for: .milliseconds(1_100))
        #expect(!fired.withLock { $0 },
            "Watchdog must remain suspended through teardown and reconnect backoff")

        // Starting the replacement pipeline restores first-sample grace. A slow
        // first frame must not inherit the old pipeline's timestamp.
        watchdog.armForNextSample(startupTimeout: .seconds(2))
        try? await Task.sleep(for: .milliseconds(1_100))
        #expect(!fired.withLock { $0 },
            "Watchdog must wait for the replacement pipeline's first sample")

        // Once the replacement produces a sample, an actual subsequent stall
        // must still fire normally.
        watchdog.recordSample()
        try? await Task.sleep(for: .milliseconds(1_100))
        #expect(fired.withLock { $0 },
            "Watchdog must detect a real stall after the replacement pipeline starts")

        watchdogTask.cancel()
    }

    // MARK: Test 5 — Replacement first-frame deadline

    @Test("replacement pipeline must produce its first sample before deadline")
    func replacementFirstFrameDeadline() async {
        let watchdog = FrameLoopWatchdog(label: "test-first-frame-deadline")
        let failures = Mutex(0)
        let watchdogTask = Task {
            await watchdog.start(
                timeoutSeconds: 5,
                pollInterval: .milliseconds(20),
                onTimeout: { failures.withLock { $0 += 1 } }
            )
        }

        watchdog.suspendMonitoring()
        watchdog.armForNextSample(startupTimeout: .milliseconds(200))
        try? await Task.sleep(for: .milliseconds(350))

        #expect(failures.withLock { $0 } == 1,
            "A replacement pipeline with no first sample must fail fast once")
        watchdog.recordSample()
        try? await Task.sleep(for: .milliseconds(50))
        #expect(failures.withLock { $0 } == 1,
            "Late samples after the startup deadline must not re-arm the watchdog")

        watchdogTask.cancel()
    }

    // MARK: Test 6 — Replacement startup failure

    @Test("replacement pipeline start failure invokes fail-fast exactly once")
    func replacementStartFailure() {
        let watchdog = FrameLoopWatchdog(label: "test-rebuild-failure")
        let failures = Mutex(0)

        watchdog.armForNextSample()
        watchdog.replacementPipelineStartFailed(onFailure: {
            failures.withLock { $0 += 1 }
        })

        #expect(failures.withLock { $0 } == 1)
        #expect(watchdog.lastSampleAge() == nil)

        // A late callback or duplicate failure report cannot re-arm or invoke
        // the exit handler twice.
        watchdog.recordSample()
        watchdog.replacementPipelineStartFailed(onFailure: {
            failures.withLock { $0 += 1 }
        })
        #expect(failures.withLock { $0 } == 1)
        #expect(watchdog.lastSampleAge() == nil)
    }

    // MARK: Test 7 — Default exit code is 99 (supervisor restart)

    /// Verify that the production exit code constant is 99, not 0.
    ///
    /// Background: the container supervisor treats exit(0) as intentional shutdown and does
    /// NOT respawn the container.  Any non-zero exit code triggers the abnormal-exit
    /// hook which restarts the container.  This test guards against the constant
    /// drifting back to 0 (the bug observed 2026-05-04 via journalctl showing
    /// "Task exited ... exit_code 0" with no subsequent restart).
    ///
    /// We test the public constant rather than calling exit() in the test.
    @Test("default exit code is 99 so the supervisor restarts on watchdog fire")
    func defaultExitCodeIs99() {
        #expect(FrameLoopWatchdog.watchdogExitCode == 99,
                "watchdogExitCode must be 99; exit(0) silently disables the supervisor restart")
        #expect(FrameLoopWatchdog.watchdogExitCode != 0,
                "exit(0) is treated as intentional shutdown — the supervisor will not restart the container")
    }
}
