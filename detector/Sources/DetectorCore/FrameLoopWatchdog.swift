// FrameLoopWatchdog.swift
// Fail-fast watchdog for the "FPS=0 wedge" — frames stop flowing while the
// detector process stays up, heartbeat ticking, rtspsrc sockets stuck in
// CLOSE-WAIT to go2rtc.
//
// # Problem it solves
//
// The existing CUDAWatchdog catches bus ERROR/WARNING messages.  The FPS=0 wedge
// has no GStreamer bus error: the appsink / pad-probe callback simply stops firing.
// No GStreamer error, no bus message, no CUDAWatchdog hit.  The process looks
// alive from outside (HTTP heartbeat responds) but produces zero detections.
//
// # Design
//
// The watchdog observes a monotonic "last sample time" that is bumped on every
// incoming frame. A polling Task wakes up every `pollInterval` and checks whether
// the gap since the last sample exceeds `timeoutSeconds`. During an intentional
// pipeline rebuild, monitoring is suspended and then re-armed by the first sample
// from the replacement pipeline. On timeout it logs a structured line and calls
// `onTimeout()` (defaults to `_Exit(99)`).
//
// # Startup-grace policy (chosen variant: first-sample initialises)
//
// Initial process startup has no frame deadline: the watchdog will NOT fire until
// at least one `recordSample()` call has been received. Rationale:
//   - If the pipeline never produces frames at all, the existing bus-error /
//     reconnect path (GStreamer EOS or rtspsrc "not-linked" error on the bus)
//     handles recovery via CUDAWatchdog / ReconnectGate. Those paths fire within
//     seconds of pipeline start.  The frame-loop watchdog adding a parallel 30-s
//     countdown on top provides no benefit and creates a risk of double-exit.
//   - The wedge we're guarding against is "WAS producing, then stopped":
//     appsink was firing, then silently froze.  A nil initial state naturally
//     encodes that distinction.
//   - Consequence: an initially misconfigured pipeline that never produces a frame will
//     NOT be caught by this watchdog.  That case is intentionally left to the
//     existing reconnect machinery.  This is the correct separation of concerns.
//
// Replacement startup is different: teardown has removed the old pipeline and
// its bus, so a successful asynchronous state change that never yields a frame
// could otherwise sit at zero FPS forever. Replacement first-sample grace is
// therefore bounded by `replacementStartupTimeoutSeconds`.
//
// # Relationship to ReconnectGate
//
// The ReconnectGate handles bus-error → reconnect coordination.  This watchdog
// handles the complementary case: no bus error, appsink silent.  They are
// coordinated at the rebuild boundary: the reconnect path suspends this watchdog
// before teardown and arms it for the replacement pipeline immediately before
// startup. The old pipeline's timestamp must never carry into a replacement cycle.
//
// # Exit code
//
// `_Exit(99)` — same exit code (99) as CUDAWatchdog.  We use _Exit (POSIX
// immediate exit, skips atexit handlers and C++ destructors) rather than plain
// exit() to survive heap corruption during cleanup.  In one incident,
// exit(99) triggered glibc's "corrupted size vs. prev_size" heap consistency
// check inside atexit, causing SIGABRT.  The supervisor saw a signal-derived exit
// code instead of 99 and suppressed the restart.  _Exit(99) bypasses that path.
//
// # Usage
//
//   // Create once (e.g. inside a stream class):
//   let watchdog = FrameLoopWatchdog()
//
//   // Hook into every frame-arrival callback (synchronous, very cheap):
//   watchdog.recordSample()
//
//   // Start the polling loop (one-shot Task; lives until process exit):
//   Task { await watchdog.start() }
//
// # Tests
//
// Inject `onTimeout:` to avoid process death in unit tests.

import Logging
import Synchronization

#if canImport(Glibc)
    import Glibc
#elseif canImport(Musl)
    import Musl
#endif

// MARK: - FrameLoopWatchdog

/// Watchdog that fires if no `recordSample()` call is received within
/// `timeoutSeconds` after the first sample has been observed.
///
/// Thread-safety: `recordSample()` updates mutex-protected state, so it is safe to call
/// from the GStreamer streaming thread (C callback context) without any actor
/// hop. The polling loop runs inside a Task and reads the same state.
///
/// Marked as a class (not actor) so callers can call `recordSample()` without
/// `await` from hot paths (GStreamer streaming thread).  Internal state is
/// protected by `Mutex` where mutation is required.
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

    /// Timeout for the motion-diff branch; overridden by
    /// MOTION_DIFF_WATCHDOG_TIMEOUT_SECONDS.
    ///
    /// The motion-diff watchdog is ticked once per valid appsink frame, before
    /// semantic motion-area and rate gates. It therefore shares the inference
    /// watchdog's 30-second default while retaining an independent override.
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

    /// Exit code used by the default `onTimeout` closure.
    ///
    /// Must be non-zero so the container supervisor treats the exit as abnormal and
    /// respawns the container.  exit(0) is treated as intentional shutdown
    /// and suppresses the respawn — that is the bug this constant guards against.
    public static let watchdogExitCode: Int32 = 99

    // MARK: - State

    private enum MonitoringState: Sendable {
        /// Initial process startup remains under the existing unbounded grace policy.
        case initialStartup
        /// Intentional teardown/backoff; late callbacks from the old pipeline are ignored.
        case suspended
        /// A replacement pipeline must produce its first sample before this deadline.
        case awaitingReplacementFirstSample(
            armedAt: ContinuousClock.Instant,
            deadline: ContinuousClock.Instant
        )
        /// The active pipeline has produced a sample and is now subject to the timeout.
        case monitoring(lastSample: ContinuousClock.Instant)
        /// Timeout won the lifecycle race and the handler is being invoked.
        case timedOut
    }

    /// Access is serialised via `Mutex` because the GStreamer callback, reconnect
    /// path, settle-window query, and polling Task all touch this state.
    private let state = Mutex<MonitoringState>(.initialStartup)

    private let logger: Logger
    private let label: String

    // MARK: - Init

    /// - Parameter label: Human-readable source name for log metadata.
    public init(label: String) {
        self.label = label
        self.logger = Logger(label: "FrameLoopWatchdog[\(label)]")
    }

    // MARK: - Hot path

    /// Record that a frame sample just arrived.
    ///
    /// Called on every GStreamer streaming-thread callback.  Must not allocate
    /// or block.  Mutex acquisition is a single compare-and-swap on the fast
    /// path with no contention.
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

    /// Suspend timeout monitoring before intentional pipeline teardown.
    ///
    /// Samples racing in from the old pipeline after this call are ignored.
    public func suspendMonitoring() {
        state.withLock { $0 = .suspended }
    }

    /// Prepare for a replacement pipeline immediately before it starts.
    ///
    /// The timeout remains in startup grace until the replacement pipeline's
    /// first sample calls `recordSample()`.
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

    /// Fail fast when a replacement pipeline cannot be constructed.
    ///
    /// Once teardown has removed the old pipeline there is no bus left to
    /// trigger another rebuild, and first-sample grace has no deadline. Exiting
    /// lets the process supervisor restart the complete detector instead of
    /// leaving a live process at zero FPS.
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

    /// Returns how long ago the last frame sample was received, or nil if no
    /// sample has ever been recorded (pipeline never produced any frames).
    ///
    /// Used by the RTSP settle-window logic to test whether the pipeline
    /// self-recovered after a transient rtspsrc bus error:
    ///
    ///     if let age = watchdog.lastSampleAge(), age < .seconds(resumeSeconds) {
    ///         // frames resumed — skip rebuild
    ///     }
    ///
    /// Thread-safe: reads the same Mutex as `recordSample()` and `start()`.
    /// Non-blocking: safe to call from any async context or from a Task.
    public func lastSampleAge() -> Duration? {
        let last = state.withLock { state -> ContinuousClock.Instant? in
            guard case .monitoring(let lastSample) = state else { return nil }
            return lastSample
        }
        guard let last else { return nil }
        return ContinuousClock.now - last
    }

    // MARK: - Polling loop

    /// Start the watchdog polling loop.  Returns only if Task is cancelled.
    ///
    /// Call once per watchdog instance from a long-lived Task:
    ///
    ///     Task { await watchdog.start() }
    ///
    /// Parameters:
    ///   - timeoutSeconds: Stall duration that triggers `onTimeout`.  Defaults to
    ///     `Self.defaultTimeoutSeconds` (env-overridable via
    ///     `FRAME_WATCHDOG_TIMEOUT_SECONDS`).
    ///   - pollInterval: How often the watchdog checks for a stall. The shorter
    ///     test override avoids multi-second sleeps without changing production.
    ///   - onTimeout: Called when the stall threshold is exceeded.  Defaults to
    ///     `_Exit(watchdogExitCode)` (exit code 99, POSIX immediate exit).
    ///     _Exit bypasses atexit handlers and C++ destructors, surviving heap
    ///     corruption that would abort plain exit() — see 2026-05-06 incident.
    ///     Inject a test double to avoid process death in tests.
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

            // Linearize timeout against suspendMonitoring(). Whichever
            // transition acquired the mutex first owns this lifecycle edge.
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
            // If onTimeout did not exit (test injection), break to avoid repeated calls.
            break
        }
    }
}
