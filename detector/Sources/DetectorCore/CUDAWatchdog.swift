// Exits on the first CUDA error 700 (cudaErrorIllegalAddress) seen in a
// GStreamer ERROR or WARNING bus message. The CUDA context is unusable after a
// 700, and every later frame produces bad results, so the process exits with 99
// via `_Exit` (see FrameLoopWatchdog) and the supervisor restarts it.

import Logging

#if canImport(Glibc)
    import Glibc
#elseif canImport(Musl)
    import Musl
#endif

// MARK: - CUDAWatchdog

public enum CUDAWatchdog {

    /// Case-sensitive substrings for the CUDA runtime, TensorRT and driver
    /// spellings of error 700. Myelin's "Error 700 destroying stream" is a later
    /// symptom of the same failure and is not matched.
    public static let cudaFatalSignals: [String] = [
        "cudaErrorIllegalAddress",
        "error: 700",
        "err_no:700",
        "Cuda Driver (an illegal memory access",
    ]

    /// The matching signal, or nil.
    public static func isCUDAFatal(_ message: String) -> String? {
        for signal in cudaFatalSignals {
            if message.contains(signal) {
                return signal
            }
        }
        return nil
    }

    /// Called for every bus ERROR and WARNING message. On a match, logs and
    /// calls `onCUDAFatal`; tests inject one that does not exit.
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
