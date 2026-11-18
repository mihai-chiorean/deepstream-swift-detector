// FrameLoopWatchdog: stall detection, first-sample grace, rebuild handling
// and the supervisor exit code.

import Testing
import DetectorCore
import Synchronization

#if canImport(Glibc)
    import Glibc
#elseif canImport(Musl)
    import Musl
#endif

@Suite("FrameLoopWatchdog")
struct FrameLoopWatchdogTests {

    @Test("no fire when samples arrive within timeout window")
    func happyPathNoFire() async {
        let watchdog = FrameLoopWatchdog(label: "test-happy")
        let fired = Mutex(false)

        let watchdogTask = Task {
            await watchdog.start(timeoutSeconds: 2, onTimeout: {
                fired.withLock { $0 = true }
            })
        }

        for _ in 0 ..< 10 {
            watchdog.recordSample()
            try? await Task.sleep(nanoseconds: 100_000_000)  // 100 ms
        }

        try? await Task.sleep(nanoseconds: 200_000_000)

        watchdogTask.cancel()
        #expect(!fired.withLock { $0 }, "Watchdog should NOT have fired with regular samples (every 100 ms, 2 s timeout)")
    }

    /// Uses the default 5 s poll interval, so the 7 s wait covers one poll
    /// after the 1 s timeout.
    @Test("fires after stall when first sample recorded then stops")
    func firesAfterStall() async {
        let watchdog = FrameLoopWatchdog(label: "test-stall")
        let fired = Mutex(false)

        let watchdogTask = Task {
            await watchdog.start(timeoutSeconds: 1, onTimeout: {
                fired.withLock { $0 = true }
            })
        }

        // One sample ends startup grace.
        watchdog.recordSample()

        try? await Task.sleep(nanoseconds: 7_000_000_000)

        watchdogTask.cancel()
        #expect(fired.withLock { $0 }, "Watchdog should have fired after stall (1 s timeout, 7 s elapsed with no samples)")
    }

    /// The watchdog guards a pipeline that was producing and stopped; a pipeline
    /// that never starts is left to the bus-error / reconnect path.
    @Test("startup grace: no fire if no sample ever arrives")
    func startupGraceNoFire() async {
        let watchdog = FrameLoopWatchdog(label: "test-grace")
        let fired = Mutex(false)

        let watchdogTask = Task {
            await watchdog.start(timeoutSeconds: 1, onTimeout: {
                fired.withLock { $0 = true }
            })
        }

        try? await Task.sleep(nanoseconds: 7_000_000_000)

        watchdogTask.cancel()
        #expect(!fired.withLock { $0 }, "Watchdog must NOT fire when no sample has ever been recorded (startup grace)")
    }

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

        // Last frame of the old pipeline, then teardown.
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

        watchdog.recordSample()
        try? await Task.sleep(for: .milliseconds(1_100))
        #expect(fired.withLock { $0 },
            "Watchdog must detect a real stall after the replacement pipeline starts")

        watchdogTask.cancel()
    }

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

        // A late sample or a second failure report must not re-arm or re-invoke.
        watchdog.recordSample()
        watchdog.replacementPipelineStartFailed(onFailure: {
            failures.withLock { $0 += 1 }
        })
        #expect(failures.withLock { $0 } == 1)
        #expect(watchdog.lastSampleAge() == nil)
    }

    /// A supervisor treats exit(0) as an intentional shutdown and does not restart.
    @Test("default exit code is 99 so the supervisor restarts on watchdog fire")
    func defaultExitCodeIs99() {
        #expect(FrameLoopWatchdog.watchdogExitCode == 99,
                "watchdogExitCode must be 99; exit(0) silently disables the supervisor restart")
        #expect(FrameLoopWatchdog.watchdogExitCode != 0,
                "exit(0) is treated as intentional shutdown — the supervisor will not restart the container")
    }
}
