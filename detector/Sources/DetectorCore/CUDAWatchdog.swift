// CUDAWatchdog.swift
// Fail-fast watchdog for CUDA error 700 (cudaErrorIllegalAddress).
//
// Rationale:
//   In one observed incident the process limped 13 minutes between the first CUDA 700 and the
//   SwiftNIO fatal that finally killed it.  Every frame in that window
//   produces broken telemetry; the CUDA context is permanently poisoned.
//   The container runtime's restart policy restarts the container on non-zero
//   exit codes, so the fix is: detect the first 700 in a GStreamer bus
//   error/warning message and exit immediately with code 99.
//
// Signal detection:
//   The CUDA 700 manifests as GStreamer ERROR or WARNING bus messages whose
//   text contains one of these substrings:
//     - "cudaErrorIllegalAddress"       (canonical error name)
//     - "error: 700"                    (CUDA numeric, lower-case "error:")
//     - "err_no:700"                    (TRT/Myelin format seen in logs)
//     - "Cuda Driver (an illegal memory access"  (CUDA Driver API wording)
//
//   Routine disconnect errors (404 Not Found, EOS, rtspsrc RTCP) do NOT
//   match any of these patterns, so false-positive exits are not a concern.
//
// Exit injection:
//   The watchdog calls `onCUDAFatal` instead of `_Exit()` directly.
//   Production code passes `{ _Exit(99) }` (_Exit skips atexit/destructors,
//   surviving heap corruption that would abort a plain exit() call — see
//   an incident where exit(99) triggered glibc's
//   "corrupted size vs. prev_size" check during atexit cleanup, causing
//   SIGABRT instead of exit code 99 and suppressing the container restart).
//   Tests inject a closure that records the call without terminating the process.
//
// Usage:
//   Call `CUDAWatchdog.check(message:onCUDAFatal:logger:)` from both
//   GStreamerFrameReader and MotionDiffReader bus message handlers,
//   passing every ERROR and WARNING message text.

import Logging

#if canImport(Glibc)
    import Glibc
#elseif canImport(Musl)
    import Musl
#endif

// MARK: - CUDAWatchdog

public enum CUDAWatchdog {

    // MARK: CUDA-700 signal patterns

    /// Substrings that indicate a CUDA 700 (cudaErrorIllegalAddress) cascade.
    ///
    /// These are tight enough that no routine GStreamer error message matches
    /// them.  Specifically:
    ///   - "404 Not Found", "Connection refused", "Not-linked", "End of stream"
    ///     do not contain any of these tokens.
    ///   - Myelin stream-destroy errors ("Error 700 destroying stream") are
    ///     deliberately excluded because they are *downstream* symptoms.  The
    ///     patterns below capture the root CUDA surface-allocation failure.
    public static let cudaFatalSignals: [String] = [
        "cudaErrorIllegalAddress",
        "error: 700",
        "err_no:700",
        "Cuda Driver (an illegal memory access",
    ]

    // MARK: Message inspection

    /// Returns the first matching signal substring if `message` indicates a
    /// CUDA 700 fatal condition, or nil if the message is routine.
    ///
    /// Case-sensitive comparison — the CUDA library error strings are fixed.
    public static func isCUDAFatal(_ message: String) -> String? {
        for signal in cudaFatalSignals {
            if message.contains(signal) {
                return signal
            }
        }
        return nil
    }

    // MARK: Bus message hook

    /// Called from the GStreamer bus-poll loop for every ERROR or WARNING message.
    ///
    /// If `message` matches a CUDA-700 signal:
    ///   1. Logs a structured `[Detector] CUDA fatal — exiting for clean restart` line.
    ///   2. Calls `onCUDAFatal()` (which is `_Exit(99)` in production).
    ///
    /// If `message` is routine (404, EOS, RTSP disconnect, etc.) this is a no-op.
    ///
    /// Parameters:
    ///   - message: The text of the GStreamer bus ERROR or WARNING message.
    ///   - source: A label for the calling reader (used in log metadata).
    ///   - logger: The caller's logger instance.
    ///   - onCUDAFatal: Closure called on match; defaults to `_Exit(99)`.
    ///     _Exit (POSIX immediate exit) bypasses atexit handlers and C++ destructors,
    ///     surviving any heap corruption that would cause plain exit() to SIGABRT
    ///     (2026-05-06 incident: glibc "corrupted size vs. prev_size" during cleanup).
    ///     Inject a test double to avoid process death in unit tests.
    public static func check(
        message: String,
        source: String,
        logger: Logger,
        onCUDAFatal: () -> Void = { _Exit(99) }
    ) {
        guard let matched = isCUDAFatal(message) else { return }

        logger.critical(
            "[Detector] CUDA fatal — exiting for clean restart",
            metadata: [
                "source": "\(source)",
                "matchedSignal": "\(matched)",
                "busMessage": "\(message)",
            ]
        )

        onCUDAFatal()
    }
}
