// Trigger.swift
// Data types for the TriggerEngine output.
//
// Trigger is written to the detector's legacy audit log and yielded to its
// in-process trigger stream. Production alerts and clips are owned by the Go
// notifier and MediaMTX.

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
    /// Track disappeared after persistent presence (reserved for future use).
    case lostTrack(trackId: Int)
}

// MARK: - Trigger

public struct Trigger: Sendable {
    public let id: UUID
    /// Nanoseconds since Unix epoch at the moment the trigger fired.
    public let timestampNs: UInt64
    public let kind: TriggerKind
    /// Motion blob that caused or qualified the trigger.  Nil for lostTrack.
    public let motionBlob: MotionEvent?
    /// YOLO detections that were spatially + temporally correlated.  Empty for unexplainedMotion.
    public let yoloBoxes: [Detection]
    /// Person/vehicle YOLO detections seen anywhere in the yoloRing window
    /// (~±1s around the trigger). For fast-moving subjects (bikes, runners)
    /// that cross frame in <500ms, the exact trigger frame often shows nothing
    /// even though YOLO saw them just before/after. Consumed by the vlm-verifier
    /// filter to avoid false-rejecting valid VLM person_* observations.
    public let recentYoloBoxes: [Detection]
    /// How many milliseconds this track was present before the trigger fired.
    public let dwellMs: UInt64?
    /// Legacy compatibility field. The retired detector-owned MP4 path no
    /// longer populates it; production clip URLs come from the notifier.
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

/// Per-track frame-presence window used by the track-persistence filter.
///
/// A trigger is held until the track has been observed in ≥ N consecutive
/// frames.  Entries expire after `Constants.trackExpiryNs` nanoseconds with
/// no observation.
public struct TrackPersistence: Sendable {
    public var consecutiveFrames: Int
    public var lastSeenNs: UInt64
    public var firstSeenNs: UInt64
}

// MARK: - Constants

public enum Constants {
    /// Minimum IoU between a motion blob bbox and a YOLO box to be "correlated".
    /// Tunable via TRIGGER_MIN_IOU (Float).
    public static let minTriggerIoU: Float = envFloat("TRIGGER_MIN_IOU") ?? 0.1

    /// Maximum temporal difference (ms) between a motion event and a YOLO box
    /// for them to count as correlated.
    /// Tunable via TRIGGER_TEMPORAL_SLACK_MS (UInt64).
    public static let maxTemporalSlackMs: UInt64 = envUInt64("TRIGGER_TEMPORAL_SLACK_MS") ?? 1000

    /// Minimum number of consecutive frames a track must have been seen before
    /// the trigger is allowed to fire.
    /// Tunable via TRIGGER_MIN_TRACK_FRAMES (Int).
    public static let minTrackFrames: Int = envInt("TRIGGER_MIN_TRACK_FRAMES") ?? 5

    /// Motion blob area (px, source-frame space) above which an unexplained-
    /// motion trigger fires when no YOLO correlate is found.
    ///
    /// Resolution order (first match wins):
    ///   1. TRIGGER_LARGE_BLOB_PX  — Swift-specific override
    ///   2. MOTION_MIN_BLOB_AREA   — shared with the C appsink gate; setting
    ///      this one knob tunes both the C emit path and this Swift check.
    ///   3. Hard default: 5000 source-frame px
    ///
    /// Background: the C shim (sev_motion_diff.c) already gates on
    /// MOTION_MIN_BLOB_AREA before calling sev_motion_appsink_entry, so no
    /// MotionEvent with area_px < MOTION_MIN_BLOB_AREA ever reaches Swift.
    /// This Swift check is therefore a belt-and-suspenders guard for the
    /// unexplainedMotion path: it prevents a future C-side change from silently
    /// opening the gate here.  The two values MUST be identical in steady state
    /// — callers who set MOTION_MIN_BLOB_AREA without also setting
    /// TRIGGER_LARGE_BLOB_PX used to get a mismatch (Swift defaulted to 5000
    /// regardless); this resolution order closes that gap.
    public static let largeBlobAreaPx: Int =
        envInt("TRIGGER_LARGE_BLOB_PX")
        ?? envInt("MOTION_MIN_BLOB_AREA")
        ?? 5000

    /// How long (ns) to keep motion events in the ring before discarding.
    public static let motionRingWindowNs: UInt64 = 2_000_000_000  // 2 s

    /// How long (ns) to keep YOLO box history per track.
    public static let yoloRingWindowNs: UInt64 = 2_000_000_000  // 2 s (covers ±1 s either side)

    /// Track entries with no observation older than this (ns) are expired.
    public static let trackExpiryNs: UInt64 = 60_000_000_000  // 60 s

    /// Clip pre-roll before the trigger timestamp.
    public static let clipPrerollNs: UInt64 = 3_000_000_000  // 3 s

    /// Maximum clip duration after trigger timestamp.
    public static let clipMaxDurationNs: UInt64 = 12_000_000_000  // 12 s

    /// Motion-quiet window required to close a clip.
    /// bumped from 1.5 s → 5 s to capture full pedestrian
    /// walk-throughs. Was cutting clips at ~3 s when a person was mid-frame
    /// — the brief between-stride motion gaps tripped the bail too eagerly.
    /// Cost: average clip slightly larger; clipMaxDurationNs (12 s) still
    /// hard-caps the upper bound.
    public static let clipMotionQuietNs: UInt64 = 5_000_000_000  // 5 s

    // MARK: - SHM Ring constants
    //
    // Gate: SHM_RING_ENABLED=1 must be set for any SHM activity.
    // When unset, no GStreamer branch is added and no SEVShmWriter is created.

    /// When true, the shm_sink GStreamer branch and SEVShmWriter are activated.
    /// Controlled by SHM_RING_ENABLED env var (default false).
    public static let shmRingEnabled: Bool = envBool("SHM_RING_ENABLED")

    /// Directory for per-trigger .bin files.
    /// Tunable via SHM_RING_OUTPUT_DIR.
    public static let shmRingOutputDir: String =
        envString("SHM_RING_OUTPUT_DIR") ?? "/dev/sev-shm"

    /// Number of frames to keep in the RAM ring buffer.
    /// At 75 × 5,961,600 B ≈ 447 MB — within the Nano's headroom.
    /// Tunable via SHM_RING_RAM_FRAMES (Int).
    public static let shmRingRamFrames: Int = envInt("SHM_RING_RAM_FRAMES") ?? 75

    /// Approximate write rate (fps) for sampled frames during a live capture.
    /// After preroll flush, push_frame writes one frame every
    /// 1_000_000_000 / shmRingSampleFPS nanoseconds.
    /// Tunable via SHM_RING_SAMPLE_FPS (Int).
    public static let shmRingSampleFPS: Int = envInt("SHM_RING_SAMPLE_FPS") ?? 5

    // MARK: - Debounce cooldowns (Epic 9 table)
    //
    // After a trigger of a given kind fires, same-kind triggers on the same
    // stream are suppressed for the cooldown window.  The first trigger of
    // each burst always passes through.

    /// Cooldown window (ns) for `.unexplainedMotion` triggers.
    ///
    /// MIT-XXX trigger-flood fix: raised default from 500 ms → 5000 ms.
    /// At 500 ms the EWMA blast (events every ~200 ms from the C rate cap)
    /// leaked one trigger every 500 ms into the clip path — 2/sec × 5 MB clips
    /// saturated the disk and wedged the detector within 30 s.  5 s is a
    /// comfortable inter-event floor for real motion events without sacrificing
    /// meaningful coverage: a continuous 5-min intrusion still fires ~60 triggers.
    /// Correlated (YOLO-class) triggers use a shorter separate cooldown.
    ///
    /// Override at runtime: TRIGGER_COOLDOWN_UNEXPLAINED_MS=5000 (ms).
    /// To restore old sensitivity for testing: TRIGGER_COOLDOWN_UNEXPLAINED_MS=500.
    public static let cooldownUnexplainedMotionNs: UInt64 =
        (envUInt64("TRIGGER_COOLDOWN_UNEXPLAINED_MS") ?? 5_000) * 1_000_000

    /// Cooldown window (ns) for `.correlated` triggers (any class).
    /// Tunable via TRIGGER_COOLDOWN_CORRELATED_MS.  Default 1000 ms.
    ///
    /// MIT-XXX trigger-flood fix: raised from 500 ms → 1000 ms.
    /// Correlated triggers fire per unique YOLO class; a motorcycle crossing
    /// the driveway typically produces a 3-5 s burst at 20 fps. 1 s keeps
    /// the burst to one trigger per camera pass while remaining responsive
    /// enough that a second pass a few seconds later still fires.
    /// Override at runtime: TRIGGER_COOLDOWN_CORRELATED_MS=1000 (ms).
    public static let cooldownCorrelatedNs: UInt64 =
        (envUInt64("TRIGGER_COOLDOWN_CORRELATED_MS") ?? 1_000) * 1_000_000

    /// Cooldown window (ns) for `tinker`-class triggers.
    /// Tunable via TRIGGER_COOLDOWN_TINKER_MS.  Default 10 min.
    public static let cooldownTinkerNs: UInt64 =
        (envUInt64("TRIGGER_COOLDOWN_TINKER_MS") ?? 600_000) * 1_000_000

    /// Cooldown window (ns) for `theftSuspected`-class triggers.
    /// Tunable via TRIGGER_COOLDOWN_THEFT_MS.  Default 5 min.
    public static let cooldownTheftSuspectedNs: UInt64 =
        (envUInt64("TRIGGER_COOLDOWN_THEFT_MS") ?? 300_000) * 1_000_000

    /// Cooldown window (ns) for `visitor`-class triggers.
    /// Tunable via TRIGGER_COOLDOWN_VISITOR_MS.  Default 2 min.
    public static let cooldownVisitorNs: UInt64 =
        (envUInt64("TRIGGER_COOLDOWN_VISITOR_MS") ?? 120_000) * 1_000_000

    /// Returns the per-kind cooldown window in nanoseconds.
    /// Used by TriggerEngine's debouncer.  `.correlated` uses a single bucket
    /// per class string so different vehicle classes don't suppress each other.
    public static func cooldownNs(for kind: TriggerKind) -> UInt64 {
        switch kind {
        case .unexplainedMotion:
            return cooldownUnexplainedMotionNs
        case .correlated:
            return cooldownCorrelatedNs
        case .lostTrack:
            return 0  // No cooldown for lostTrack — it fires once per track disappearance.
        }
    }

    // MARK: - Lightning guard (GlobalChangeGuard)

    /// fg/total ratio threshold above which a MotionEvent frame is classified as
    /// a whole-frame global illumination change.  See GlobalChangeGuard.swift.
    ///
    /// Exposed here for unit-test introspection and documentation; the guard
    /// reads GlobalChangeGuard.threshold directly from env.
    ///
    /// Default: 0.80.  Tunable via GLOBAL_CHANGE_THRESHOLD env var.
    public static var globalChangeThreshold: Float { GlobalChangeGuard.threshold }

    /// Hold duration (ns) after the last global-change frame before the episode
    /// is considered closed.  Default: 2 s.  Tunable via GLOBAL_CHANGE_HOLD_MS.
    public static var globalChangeHoldDurationNs: UInt64 { GlobalChangeGuard.holdDurationNs }

    // MARK: Private env helpers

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

    /// Returns true when the env var is set to "1", "true", or "yes" (case-insensitive).
    static func envBool(_ key: String) -> Bool {
        guard let ptr = getenv(key) else { return false }
        let v = String(cString: ptr).lowercased()
        return v == "1" || v == "true" || v == "yes"
    }
}
