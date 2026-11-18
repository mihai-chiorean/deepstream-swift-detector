// Exits the process when frames stop arriving with no bus error to report it:
// the appsink callback goes silent while the process and its HTTP heartbeat
// stay up. CUDAWatchdog cannot see this case.
//
// Startup policy:
//   - Initial process startup has no deadline. Monitoring starts with the first
//     sample; a pipeline that never produces a frame is left to the bus-error
//     reconnect path.
//   - Around a rebuild, the reconnect path suspends monitoring before teardown
//     and arms it just before the replacement starts. The replacement must
//     produce its first sample within `replacementStartupTimeoutSeconds`,
//     because the old bus is gone and nothing else would notice.
//
// Timeouts call `_Exit(99)` rather than `exit(99)`: atexit handlers and C++
// destructors can abort on a corrupted heap, turning the exit into a signal the
// supervisor does not restart.

import Logging
import Synchronization

#if canImport(Glibc)
    import Glibc
#elseif canImport(Musl)
    import Musl
#endif

// MARK: - FrameLoopWatchdog

/// A class rather than an actor so the GStreamer streaming thread can call
/// `recordSample()` synchronously. All mutable state is behind one `Mutex`.
public final class FrameLoopWatchdog: @unchecked Sendable {

    // MARK: - Configuration

    /// Default timeout in seconds; overridden by FRAME_WATCHDOG_TIMEOUT_SECONDS.
    public static let defaultTimeoutSeconds: Int = {
        guard let ptr = getenv("FRAME_WATCHDOG_TIMEOUT_SECONDS"),
              let v = Int(String(cString: ptr)), v > 0 else {
            return 30
        }
        return v
    }()

    /// Motion-diff branch timeout; MOTION_DIFF_WATCHDOG_TIMEOUT_SECONDS. That
    /// watchdog ticks on every appsink frame, before the motion gates, so it
    /// shares the inference default.
    public static let motionDiffTimeoutSeconds: Int = {
        guard let ptr = getenv("MOTION_DIFF_WATCHDOG_TIMEOUT_SECONDS"),
              let v = Int(String(cString: ptr)), v > 0 else {
            return defaultTimeoutSeconds
        }
        return v
    }()

    /// Maximum wait for the first sample from a replacement pipeline.
    public static let replacementStartupTimeoutSeconds: Int = {
        guard let ptr = getenv("FRAME_WATCHDOG_REPLACEMENT_STARTUP_TIMEOUT_SECONDS"),
              let v = Int(String(cString: ptr)), v > 0 else {
            return 60
        }
        return v
    }()

    /// Non-zero so the supervisor treats the exit as a failure and restarts.
    public static let watchdogExitCode: Int32 = 99

    // MARK: - State

    private enum MonitoringState: Sendable {
        /// No deadline until the first sample.
        case initialStartup
        /// Intentional teardown/backoff; late callbacks from the old pipeline are ignored.
        case suspended
        /// A replacement pipeline must produce its first sample before this deadline.
        case awaitingReplacementFirstSample(
            armedAt: ContinuousClock.Instant,
            deadline: ContinuousClock.Instant
        )
        case monitoring(lastSample: ContinuousClock.Instant)
        case timedOut
    }

    /// Shared by the streaming thread, the reconnect path and the polling task.
    private let state = Mutex<MonitoringState>(.initialStartup)

    private let logger: Logger
    private let label: String

    public init(label: String) {
        self.label = label
        self.logger = Logger(label: "FrameLoopWatchdog[\(label)]")
    }

    // MARK: - Hot path

    /// Called on every frame from the streaming thread; must not block.
    @inline(__always)
    public func recordSample() {
        let now = ContinuousClock.now
        state.withLock { state in
            switch state {
            case .initialStartup, .awaitingReplacementFirstSample, .monitoring:
                state = .monitoring(lastSample: now)
            case .suspended, .timedOut:
                break
            }
        }
    }

    // MARK: - Pipeline lifecycle

    /// Call before intentional teardown. Late samples from the old pipeline
    /// are ignored.
    public func suspendMonitoring() {
        state.withLock { $0 = .suspended }
    }

    /// Call immediately before starting a replacement pipeline.
    public func armForNextSample(
        startupTimeout: Duration = .seconds(FrameLoopWatchdog.replacementStartupTimeoutSeconds)
    ) {
        let now = ContinuousClock.now
        state.withLock {
            $0 = .awaitingReplacementFirstSample(
                armedAt: now,
                deadline: now.advanced(by: startupTimeout)
            )
        }
    }

    /// Exits when a replacement pipeline cannot be constructed. With no pipeline
    /// and no bus left, waiting out the startup deadline would only add downtime.
    public func replacementPipelineStartFailed(
        onFailure: @escaping @Sendable () -> Void = { _Exit(FrameLoopWatchdog.watchdogExitCode) }
    ) {
        let shouldInvoke = state.withLock { state -> Bool in
            if case .timedOut = state { return false }
            state = .timedOut
            return true
        }
        guard shouldInvoke else { return }

        logger.critical(
            "[Detector] replacement pipeline failed to start, exiting for clean restart",
            metadata: ["source": "\(label)"]
        )
        onFailure()
    }

    // MARK: - Settle-window query

    /// Age of the last sample, or nil when not monitoring. The RTSP settle
    /// window uses it to decide whether frames resumed after a transient error.
    public func lastSampleAge() -> Duration? {
        let last = state.withLock { state -> ContinuousClock.Instant? in
            guard case .monitoring(let lastSample) = state else { return nil }
            return lastSample
        }
        guard let last else { return nil }
        return ContinuousClock.now - last
    }

    // MARK: - Polling loop

    /// Polls until a timeout fires or the task is cancelled. Tests inject
    /// `onTimeout` and a short `pollInterval`.
    public func start(
        timeoutSeconds: Int = FrameLoopWatchdog.defaultTimeoutSeconds,
        pollInterval: Duration = .seconds(5),
        onTimeout: @escaping @Sendable () -> Void = { _Exit(FrameLoopWatchdog.watchdogExitCode) }
    ) async {
        let timeoutDuration = Duration.seconds(timeoutSeconds)

        logger.info(
            "[Detector] frame-loop watchdog started",
            metadata: [
                "source": "\(label)",
                "timeoutSeconds": "\(timeoutSeconds)",
            ]
        )

        while !Task.isCancelled {
            try? await Task.sleep(for: pollInterval)
            guard !Task.isCancelled else { break }

            enum TimeoutCause {
                case frameStall(elapsed: Duration)
                case replacementStartup(elapsed: Duration, timeout: Duration)
            }

            let cause = state.withLock { state -> TimeoutCause? in
                let now = ContinuousClock.now
                switch state {
                case .monitoring(let lastSample):
                    let elapsed = now - lastSample
                    guard elapsed >= timeoutDuration else { return nil }
                    state = .timedOut
                    return .frameStall(elapsed: elapsed)

                case .awaitingReplacementFirstSample(let armedAt, let deadline):
                    guard now >= deadline else { return nil }
                    state = .timedOut
                    return .replacementStartup(
                        elapsed: now - armedAt,
                        timeout: deadline - armedAt
                    )

                case .initialStartup, .suspended, .timedOut:
                    return nil
                }
            }

            // The state transition above and suspendMonitoring() share the
            // mutex; whichever ran first decides.
            guard let cause else { continue }

            switch cause {
            case .frameStall(let elapsed):
                logger.critical(
                    "[Detector] frame-loop watchdog fired after \(timeoutSeconds)s, exiting for clean restart",
                    metadata: [
                        "source": "\(label)",
                        "elapsedSeconds": "\(Int(elapsed.components.seconds))",
                        "timeoutSeconds": "\(timeoutSeconds)",
                    ]
                )
            case .replacementStartup(let elapsed, let timeout):
                logger.critical(
                    "[Detector] replacement pipeline produced no first sample, exiting for clean restart",
                    metadata: [
                        "source": "\(label)",
                        "elapsedSeconds": "\(Int(elapsed.components.seconds))",
                        "timeoutSeconds": "\(Int(timeout.components.seconds))",
                    ]
                )
            }

            onTimeout()
            // Reached only when a test's onTimeout returns.
            break
        }
    }
}
