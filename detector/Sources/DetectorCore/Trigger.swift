// Trigger.swift
// TriggerEngine output types and tunables. Triggers go to the audit log and
// an in-process stream; alerts and clips are owned by the notifier.

#if canImport(Glibc)
    import Glibc
#elseif canImport(Musl)
    import Musl
#endif

#if canImport(FoundationEssentials)
    public import FoundationEssentials
#else
    public import Foundation
#endif

// MARK: - TriggerKind

public enum TriggerKind: Sendable, Hashable {
    /// Motion blob spatially + temporally correlated with a YOLO person or vehicle.
    case correlated(class: String)
    /// Large motion blob with no YOLO correlate within ±1 s.
    case unexplainedMotion
    /// Not emitted by the engine.
    case lostTrack(trackId: Int)
}

// MARK: - Trigger

public struct Trigger: Sendable {
    public let id: UUID
    /// Wall-clock ns since the Unix epoch when the trigger was built.
    public let timestampNs: UInt64
    public let kind: TriggerKind
    /// Nil for lostTrack.
    public let motionBlob: MotionEvent?
    /// Correlated detections; empty for unexplainedMotion.
    public let yoloBoxes: [Detection]
    /// One person/vehicle detection per track from the engine's recent-box
    /// window, which can include subjects missing from the trigger frame.
    public let recentYoloBoxes: [Detection]
    /// Milliseconds since the correlated track was first seen.
    public let dwellMs: UInt64?
    /// Always nil; kept for the audit-log schema.
    public let clipPathHint: String?

    public init(
        id: UUID,
        timestampNs: UInt64,
        kind: TriggerKind,
        motionBlob: MotionEvent?,
        yoloBoxes: [Detection],
        recentYoloBoxes: [Detection] = [],
        dwellMs: UInt64?,
        clipPathHint: String?
    ) {
        self.id = id
        self.timestampNs = timestampNs
        self.kind = kind
        self.motionBlob = motionBlob
        self.yoloBoxes = yoloBoxes
        self.recentYoloBoxes = recentYoloBoxes
        self.dwellMs = dwellMs
        self.clipPathHint = clipPathHint
    }
}

// MARK: - TrackPersistence

/// Track-persistence state. `consecutiveFrames` counts every frame the track
/// appeared in and is not reset by gaps; an entry expires after
/// `Constants.trackExpiryNs` without an observation.
public struct TrackPersistence: Sendable {
    public var consecutiveFrames: Int
    public var lastSeenNs: UInt64
    public var firstSeenNs: UInt64
}

// MARK: - Constants

public enum Constants {
    /// TRIGGER_MIN_IOU.
    public static let minTriggerIoU: Float = envFloat("TRIGGER_MIN_IOU") ?? 0.1

    /// Maximum motion-to-box time difference (ms). TRIGGER_TEMPORAL_SLACK_MS.
    public static let maxTemporalSlackMs: UInt64 = envUInt64("TRIGGER_TEMPORAL_SLACK_MS") ?? 1000

    /// Frames a track must appear in before it can trigger. TRIGGER_MIN_TRACK_FRAMES.
    public static let minTrackFrames: Int = envInt("TRIGGER_MIN_TRACK_FRAMES") ?? 5

    /// Minimum blob area (source-frame px) for .unexplainedMotion.
    /// TRIGGER_LARGE_BLOB_PX, else MOTION_MIN_BLOB_AREA (the C emit gate in
    /// sev_motion_diff.c), else 5000. Falling back to the C value keeps the
    /// two gates equal when only one is set.
    public static let largeBlobAreaPx: Int =
        envInt("TRIGGER_LARGE_BLOB_PX")
        ?? envInt("MOTION_MIN_BLOB_AREA")
        ?? 5000

    public static let motionRingWindowNs: UInt64 = 2_000_000_000  // 2 s

    public static let yoloRingWindowNs: UInt64 = 2_000_000_000  // 2 s

    public static let trackExpiryNs: UInt64 = 60_000_000_000  // 60 s

    public static let clipPrerollNs: UInt64 = 3_000_000_000  // 3 s

    public static let clipMaxDurationNs: UInt64 = 12_000_000_000  // 12 s

    /// Motion-quiet time that ends a capture. Long enough that the pauses in a
    /// person's walk do not end it early; clipMaxDurationNs still caps it.
    public static let clipMotionQuietNs: UInt64 = 5_000_000_000  // 5 s

    // MARK: - SHM ring

    /// SHM_RING_ENABLED. When false, no shm_sink branch or SEVShmWriter exists.
    public static let shmRingEnabled: Bool = envBool("SHM_RING_ENABLED")

    /// Per-trigger .bin directory. SHM_RING_OUTPUT_DIR.
    public static let shmRingOutputDir: String =
        envString("SHM_RING_OUTPUT_DIR") ?? "/dev/sev-shm"

    /// Frames held in RAM. At 5,961,600 B per frame, 75 frames is about 447 MB.
    /// SHM_RING_RAM_FRAMES.
    public static let shmRingRamFrames: Int = envInt("SHM_RING_RAM_FRAMES") ?? 75

    /// Frame rate written after the preroll flush. SHM_RING_SAMPLE_FPS.
    public static let shmRingSampleFPS: Int = envInt("SHM_RING_SAMPLE_FPS") ?? 5

    // MARK: - Debounce cooldowns
    //
    // After a trigger fires, later triggers of the same kind are suppressed for
    // the cooldown window, measured in wall-clock time at emission.

    /// TRIGGER_COOLDOWN_UNEXPLAINED_MS, default 5000. Motion events arrive up
    /// to every ~200 ms during a lighting change, and each emitted trigger can
    /// start a capture, so a short window fills storage.
    public static let cooldownUnexplainedMotionNs: UInt64 =
        (envUInt64("TRIGGER_COOLDOWN_UNEXPLAINED_MS") ?? 5_000) * 1_000_000

    /// TRIGGER_COOLDOWN_CORRELATED_MS, default 1000. The engine keys cooldowns
    /// by TriggerKind, so each correlated class is debounced separately.
    public static let cooldownCorrelatedNs: UInt64 =
        (envUInt64("TRIGGER_COOLDOWN_CORRELATED_MS") ?? 1_000) * 1_000_000

    /// TRIGGER_COOLDOWN_TINKER_MS, default 10 min. Not used by the engine.
    public static let cooldownTinkerNs: UInt64 =
        (envUInt64("TRIGGER_COOLDOWN_TINKER_MS") ?? 600_000) * 1_000_000

    /// TRIGGER_COOLDOWN_THEFT_MS, default 5 min. Not used by the engine.
    public static let cooldownTheftSuspectedNs: UInt64 =
        (envUInt64("TRIGGER_COOLDOWN_THEFT_MS") ?? 300_000) * 1_000_000

    /// TRIGGER_COOLDOWN_VISITOR_MS, default 2 min. Not used by the engine.
    public static let cooldownVisitorNs: UInt64 =
        (envUInt64("TRIGGER_COOLDOWN_VISITOR_MS") ?? 120_000) * 1_000_000

    public static func cooldownNs(for kind: TriggerKind) -> UInt64 {
        switch kind {
        case .unexplainedMotion:
            return cooldownUnexplainedMotionNs
        case .correlated:
            return cooldownCorrelatedNs
        case .lostTrack:
            return 0
        }
    }

    // MARK: - Lightning guard (GlobalChangeGuard)

    /// Mirrors GlobalChangeGuard.threshold (GLOBAL_CHANGE_THRESHOLD, default 0.80).
    public static var globalChangeThreshold: Float { GlobalChangeGuard.threshold }

    /// Mirrors GlobalChangeGuard.holdDurationNs (GLOBAL_CHANGE_HOLD_MS, default 2 s).
    public static var globalChangeHoldDurationNs: UInt64 { GlobalChangeGuard.holdDurationNs }

    // MARK: Env helpers

    static func envFloat(_ key: String) -> Float? {
        guard let ptr = getenv(key) else { return nil }
        return Float(String(cString: ptr))
    }

    static func envUInt64(_ key: String) -> UInt64? {
        guard let ptr = getenv(key) else { return nil }
        return UInt64(String(cString: ptr))
    }

    static func envInt(_ key: String) -> Int? {
        guard let ptr = getenv(key) else { return nil }
        return Int(String(cString: ptr))
    }

    static func envString(_ key: String) -> String? {
        guard let ptr = getenv(key) else { return nil }
        return String(cString: ptr)
    }

    /// "1", "true" or "yes", case-insensitive.
    static func envBool(_ key: String) -> Bool {
        guard let ptr = getenv(key) else { return false }
        let v = String(cString: ptr).lowercased()
        return v == "1" || v == "true" || v == "yes"
    }
}
