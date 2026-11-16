// Suppresses motion triggers during whole-frame lighting changes (IR-cut
// switching, cloud cover, headlight sweeps). While the background model adapts,
// the foreground mask covers most of the frame; real motion covers a fraction.
//
// An episode starts when fgPixelCount / totalPixels exceeds `threshold` and ends
// once the ratio has stayed below it for `holdDurationNs`, so one clear frame in
// the middle of a change does not reopen the gate. During an episode
// TriggerEngine drops motion events and DetectionBroadcaster adds
// "global_change":true to the SSE payload; the field is absent otherwise.
// Logs once at episode start and once at episode end.

import Logging

#if canImport(Glibc)
    import Glibc
#elseif canImport(Musl)
    import Musl
#endif

#if canImport(FoundationEssentials)
    internal import FoundationEssentials
#else
    internal import Foundation
#endif

// MARK: - GlobalChangeGuard

public actor GlobalChangeGuard {

    /// Foreground ratio in (0, 1) that marks a global-change frame.
    /// GLOBAL_CHANGE_THRESHOLD.
    public static let threshold: Float = {
        guard let ptr = getenv("GLOBAL_CHANGE_THRESHOLD"),
              let v = Float(String(cString: ptr)),
              v > 0, v < 1 else { return 0.80 }
        return v
    }()

    /// Quiet time before an episode ends. GLOBAL_CHANGE_HOLD_MS.
    public static let holdDurationNs: UInt64 = {
        guard let ptr = getenv("GLOBAL_CHANGE_HOLD_MS"),
              let v = UInt64(String(cString: ptr)) else { return 2_000_000_000 }
        return v * 1_000_000
    }()

    // MARK: Episode state

    /// True during an episode, including its hold period.
    private(set) public var isActive: Bool = false

    private var lastGlobalFrameNs: UInt64 = 0
    /// Valid only while `isActive`.
    private var episodeStartNs: UInt64 = 0

    private let logger: Logger

    public init() {
        self.logger = Logger(label: "global-change")
    }

    /// Call once per MotionEvent. Returns true when the event falls inside an
    /// episode and should not trigger. Events without pixel totals never do.
    @discardableResult
    public func evaluate(_ event: MotionEvent) -> Bool {
        guard event.totalPixels > 0 else { return false }

        let nowNs = monotonicNs()
        let ratio = Float(event.fgPixelCount) / Float(event.totalPixels)
        let isFrame = ratio > Self.threshold

        if isFrame {
            let wasActive = isActive
            if !wasActive {
                isActive = true
                episodeStartNs = nowNs
                logger.info("[global-change] episode_start", metadata: [
                    "fg": "\(event.fgPixelCount)/\(event.totalPixels)",
                    "ratio": .string(String(format: "%.3f", ratio)),
                    "threshold": .string(String(format: "%.3f", Self.threshold)),
                ])
            }
            lastGlobalFrameNs = nowNs
            return true
        }

        if isActive {
            let quietNs = nowNs >= lastGlobalFrameNs ? nowNs - lastGlobalFrameNs : 0
            if quietNs >= Self.holdDurationNs {
                let durationMs = (nowNs >= episodeStartNs ? nowNs - episodeStartNs : 0) / 1_000_000
                isActive = false
                logger.info("[global-change] episode_end", metadata: [
                    "duration_ms": "\(durationMs)",
                ] as Logger.Metadata)
                return false
            }
            return true
        }

        return false
    }
}

// MARK: - Monotonic clock

private func monotonicNs() -> UInt64 {
    var ts = timespec()
    clock_gettime(CLOCK_MONOTONIC, &ts)
    return UInt64(ts.tv_sec) * 1_000_000_000 + UInt64(ts.tv_nsec)
}
