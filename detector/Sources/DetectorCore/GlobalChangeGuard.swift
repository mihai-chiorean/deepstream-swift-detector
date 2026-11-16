// GlobalChangeGuard.swift
// Lightning-guard: suppresses motion-triggered events during whole-frame lighting
// changes (IR-cut day/night flips, sun/cloud swings, headlight sweeps).
//
// Rationale (Frigate-inspired):
//   Whole-frame illumination changes — IR-cut flip at dusk/dawn (~2x/day),
//   passing cloud cover, headlight sweeps — are NOT motion.  When the EWMA
//   background model hasn't converged to the new lighting level, the motion-diff
//   foreground mask briefly saturates: fg/total → 1.0.  This produces a motion
//   storm (large blobs everywhere) that:
//     • wakes the TriggerEngine with false MotionEvents, causing jitter
//     • can spoof the notifier's TAMPER h/w signal
//     • causes track-drop events as YOLO confidence degrades mid-flip
//
//   Real motion is LOCAL: a single person or vehicle activates a fraction of the
//   320×180 tap frame.  A whole-frame change activates most or all of it.
//
// Signal source:
//   MotionEvent.fgPixelCount / totalPixels — the ratio computed by the C shim
//   from the EWMA foreground mask (same pass that does blob detection).
//
// Episode semantics:
//   A "global-change episode" begins when fg/total > threshold on any MotionEvent.
//   It ends when the ratio has been below threshold continuously for at least
//   holdDurationNs (default 2 s) — the hold prevents a single clear frame
//   mid-flip from prematurely reopening the gate.
//
//   During an episode and its hold:
//     (a) TriggerEngine suppresses the MotionEvent (doesn't wake the trigger path).
//     (b) DetectionBroadcaster adds "global_change":true to the SSE JSON payload.
//
//   "global_change" is absent (not false) in the SSE payload when the guard is
//   inactive.  The notifier codes defensively: absent = normal operation.
//
// Logging:
//   One log line per episode at episode start; one at episode end.
//   NOT one per frame (noisy).  Format:
//     [global-change] episode_start frame=N fg=X/57600 ratio=0.95
//     [global-change] episode_end  duration_ms=2340
//
// Env config:
//   GLOBAL_CHANGE_THRESHOLD — float in (0, 1); default 0.80
//   GLOBAL_CHANGE_HOLD_MS   — hold duration ms; default 2000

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

/// Actor that classifies MotionEvents as global-change frames and tracks episode
/// state.  Thread-safe: callers await isGlobalChange(_:) on each MotionEvent
/// before deciding whether to suppress it.
public actor GlobalChangeGuard {

    // MARK: Constants

    /// fg/total ratio above which a frame is classified as global-change.
    /// Default 0.80 (80% of tap pixels are foreground).
    /// Tunable via GLOBAL_CHANGE_THRESHOLD env var.
    public static let threshold: Float = {
        guard let ptr = getenv("GLOBAL_CHANGE_THRESHOLD"),
              let v = Float(String(cString: ptr)),
              v > 0, v < 1 else { return 0.80 }
        return v
    }()

    /// Duration (ns) the ratio must remain below threshold before the episode ends.
    /// Default 2 s. Tunable via GLOBAL_CHANGE_HOLD_MS env var.
    public static let holdDurationNs: UInt64 = {
        guard let ptr = getenv("GLOBAL_CHANGE_HOLD_MS"),
              let v = UInt64(String(cString: ptr)) else { return 2_000_000_000 }
        return v * 1_000_000
    }()

    // MARK: Episode state

    /// True when a global-change episode is active or within the hold period.
    private(set) public var isActive: Bool = false

    /// Monotonic timestamp (ns) of the last frame that crossed the threshold.
    private var lastGlobalFrameNs: UInt64 = 0

    /// Monotonic timestamp (ns) when the current episode began.  Only valid
    /// when isActive is true.
    private var episodeStartNs: UInt64 = 0

    private let logger: Logger

    // MARK: Init

    public init() {
        self.logger = Logger(label: "global-change")
    }

    // MARK: Public API

    /// Evaluate a MotionEvent.  Returns true if the frame is a global-change
    /// frame (or is within the hold period after one), and the caller should
    /// suppress motion-triggering.
    ///
    /// Call once per MotionEvent.  Mutates internal episode state and emits
    /// log lines at episode start/end.
    @discardableResult
    public func evaluate(_ event: MotionEvent) -> Bool {
        guard event.totalPixels > 0 else { return false }

        let nowNs = monotonicNs()
        let ratio = Float(event.fgPixelCount) / Float(event.totalPixels)
        let isFrame = ratio > Self.threshold

        if isFrame {
            // Frame crosses threshold: mark/extend the episode.
            let wasActive = isActive
            if !wasActive {
                // Episode start.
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

        // Frame is below threshold.
        if isActive {
            // Check if hold has expired.
            let quietNs = nowNs >= lastGlobalFrameNs ? nowNs - lastGlobalFrameNs : 0
            if quietNs >= Self.holdDurationNs {
                // Episode ends.
                let durationMs = (nowNs >= episodeStartNs ? nowNs - episodeStartNs : 0) / 1_000_000
                isActive = false
                logger.info("[global-change] episode_end", metadata: [
                    "duration_ms": "\(durationMs)",
                ] as Logger.Metadata)
                return false
            }
            // Still within hold: keep suppressing.
            return true
        }

        return false
    }
}

// MARK: - Wall-clock helper

private func monotonicNs() -> UInt64 {
    var ts = timespec()
    clock_gettime(CLOCK_MONOTONIC, &ts)
    return UInt64(ts.tv_sec) * 1_000_000_000 + UInt64(ts.tv_nsec)
}
