// SharedTypes.swift
// Value types that cross from the pipeline into DetectorCore. Keep this file
// free of GStreamer, GLib and DeepStream imports so it stays testable.

// MARK: - Detection

/// One nvinfer + nvtracker detection in source-frame pixels (top-left origin).
public struct Detection: Sendable {
    public var x: Float
    public var y: Float
    public var width: Float
    public var height: Float
    /// Index into labels.txt.
    public var classId: Int
    public var confidence: Float
    /// Nil when the C shim reports the UINT64_MAX "unassigned" sentinel.
    /// Tracker IDs start at 0, so 0 is a real ID.
    public var trackId: Int?
    public var frameNum: Int

    public init(
        x: Float, y: Float,
        width: Float, height: Float,
        classId: Int,
        confidence: Float,
        trackId: Int?,
        frameNum: Int
    ) {
        self.x = x; self.y = y
        self.width = width; self.height = height
        self.classId = classId
        self.confidence = confidence
        self.trackId = trackId
        self.frameNum = frameNum
    }
}

// MARK: - TrackerEvidence

/// One entry per NvDsObjectMeta the C shim walks, emitted only when
/// TRACKER_EVIDENCE_MODE=observe. It does not infer DeepStream's
/// ACTIVE/INACTIVE state: an object with no detector match may still be ACTIVE.
public struct TrackerEvidence: Sendable {
    public struct Bbox: Sendable, Equatable {
        public var x: Float
        public var y: Float
        public var w: Float
        public var h: Float

        public init(x: Float, y: Float, w: Float, h: Float) {
            self.x = x; self.y = y; self.w = w; self.h = h
        }
    }

    /// Same convention as `Detection.trackId`.
    public var trackId: UInt64?
    public var classId: Int
    /// NvDsObjectMeta.confidence; nvtracker writes -0.1 when no detector
    /// object was associated this frame.
    public var detectorConfidence: Float
    /// NvDsObjectMeta.tracker_confidence.
    public var trackerConfidence: Float
    public var detectedThisFrame: Bool
    /// tracker_bbox_info.org_bbox_coords, not the clipped rect_params box.
    public var trackerBbox: Bbox
    /// detector_bbox_info.org_bbox_coords; nil when detectedThisFrame is false.
    public var detectorBbox: Bbox?

    public init(
        trackId: UInt64?,
        classId: Int,
        detectorConfidence: Float,
        trackerConfidence: Float,
        detectedThisFrame: Bool,
        trackerBbox: Bbox,
        detectorBbox: Bbox?
    ) {
        self.trackId = trackId
        self.classId = classId
        self.detectorConfidence = detectorConfidence
        self.trackerConfidence = trackerConfidence
        self.detectedThisFrame = detectedThisFrame
        self.trackerBbox = trackerBbox
        self.detectorBbox = detectorBbox
    }
}

/// Raw DeepStream 7.1 state carried by NVDS_TRACKER_SHADOW_LIST_META.
/// Object metadata does not expose this state; callers must never synthesize
/// `.active` from an NvDsObjectMeta entry.
public enum TrackerRawState: Int32, Sendable, Equatable, CaseIterable {
    case active = 1
    case inactive = 2
    case tentative = 3
    case projected = 4

    public var wireName: String {
        switch self {
        case .active: "active"
        case .inactive: "inactive"
        case .tentative: "tentative"
        case .projected: "projected"
        }
    }
}

/// Malformed and truncated metadata fail closed and carry no tracks.
public enum TrackerShadowMetaAvailability: String, Sendable, Equatable, CaseIterable {
    case available
    case missing
    case malformed
    case truncated
}

public struct RawTrackerShadowEvidence: Sendable, Equatable {
    public var trackId: UInt64
    public var classId: Int
    public var sourceId: UInt32
    public var frameNum: UInt32
    public var trackerState: TrackerRawState
    public var trackerConfidence: Float
    /// NvDsTargetMiscDataFrame.age: total track age in frames.
    public var totalAgeFrames: UInt32
    public var bbox: TrackerEvidence.Bbox
    /// Border clipping visibility, not an occlusion score. Nil while the
    /// DeepStream `outputVisibility` producer is disabled.
    public var borderVisibility: Float?

    public init(
        trackId: UInt64,
        classId: Int,
        sourceId: UInt32,
        frameNum: UInt32,
        trackerState: TrackerRawState,
        trackerConfidence: Float,
        totalAgeFrames: UInt32,
        bbox: TrackerEvidence.Bbox,
        borderVisibility: Float?
    ) {
        self.trackId = trackId
        self.classId = classId
        self.sourceId = sourceId
        self.frameNum = frameNum
        self.trackerState = trackerState
        self.trackerConfidence = trackerConfidence
        self.totalAgeFrames = totalAgeFrames
        self.bbox = bbox
        self.borderVisibility = borderVisibility
    }
}

public struct TrackerShadowEvidence: Sendable, Equatable {
    public struct Track: Sendable, Equatable {
        public var raw: RawTrackerShadowEvidence
        /// Locally derived only for consecutive raw INACTIVE observations.
        /// Resets on frame gaps, unavailable metadata, pipeline restart, a
        /// non-INACTIVE raw state, or object-meta reconfirmation.
        public var consecutiveInactiveFrames: UInt32

        public init(raw: RawTrackerShadowEvidence, consecutiveInactiveFrames: UInt32) {
            self.raw = raw
            self.consecutiveInactiveFrames = consecutiveInactiveFrames
        }
    }

    public var availability: TrackerShadowMetaAvailability
    public var tracks: [Track]

    public init(availability: TrackerShadowMetaAvailability, tracks: [Track] = []) {
        self.availability = availability
        self.tracks = availability == .available ? tracks : []
    }
}

// MARK: - FrameTiming

/// Component latencies from NVDS_LATENCY_MEASUREMENT_META; all 0 unless
/// NVDS_ENABLE_COMPONENT_LATENCY_MEASUREMENT is set. -1 marks a missing value.
public struct FrameTiming: Sendable {
    public var decodeMs: Double
    public var streammuxMs: Double
    public var inferenceMs: Double
    /// streammuxMs + inferenceMs.
    public var preprocessMs: Double
    public var postprocessMs: Double
    public var ptsNs: Int64
    /// ptsNs * 90 / 1_000_000. Not the RTP header timestamp; never use it to
    /// match an overlay to a video frame.
    public var rtpTimestamp90k: Int64
    /// NvDsFrameMeta.frame_num, so frames without detections still carry one.
    public var frameNum: Int64
    /// NvDsFrameMeta.bInferDone: 0 when nvinfer skipped the frame.
    public var bInferDone: Int32
    /// Observe-only identity from the source RTP header, carried through the
    /// pipeline. Not serialized.
    public var rawRTPIdentity: RawRTPFrameIdentity

    public init(
        decodeMs: Double, streammuxMs: Double, inferenceMs: Double,
        preprocessMs: Double, postprocessMs: Double,
        ptsNs: Int64, rtpTimestamp90k: Int64, frameNum: Int64 = -1,
        bInferDone: Int32 = -1,
        rawRTPIdentity: RawRTPFrameIdentity = .unavailable()
    ) {
        self.decodeMs = decodeMs; self.streammuxMs = streammuxMs
        self.inferenceMs = inferenceMs; self.preprocessMs = preprocessMs
        self.postprocessMs = postprocessMs
        self.ptsNs = ptsNs; self.rtpTimestamp90k = rtpTimestamp90k
        self.frameNum = frameNum
        self.bInferDone = bInferDone
        self.rawRTPIdentity = rawRTPIdentity
    }
}

// MARK: - DetectionFrame

public struct DetectionFrame: Sendable {
    public let detections: [Detection]
    public let frameLatencyNs: UInt64
    public let timing: FrameTiming
    /// Includes tracker-only objects; `detections` is unaffected by it.
    public let trackerEvidence: [TrackerEvidence]
    /// Raw tracker states from the shadow-list batch meta, kept separate so
    /// ACTIVE is never inferred when that metadata is unavailable.
    public let trackerShadowEvidence: TrackerShadowEvidence?

    public init(
        detections: [Detection], frameLatencyNs: UInt64, timing: FrameTiming,
        trackerEvidence: [TrackerEvidence] = [],
        trackerShadowEvidence: TrackerShadowEvidence? = nil
    ) {
        self.detections = detections
        self.frameLatencyNs = frameLatencyNs
        self.timing = timing
        self.trackerEvidence = trackerEvidence
        self.trackerShadowEvidence = trackerShadowEvidence
    }
}

// MARK: - MotionEvent

/// The largest motion blob in one 320×180 tap frame, rescaled by the C shim
/// to source-frame pixels.
public struct MotionEvent: Sendable {
    /// Seconds since the Unix epoch.
    public var t: Double
    public var blobBbox: BlobBbox
    public var areaPx: Int
    public var peakIntensity: UInt8
    /// Foreground pixels in the tap frame, for GlobalChangeGuard. 0 means unset.
    public var fgPixelCount: Int
    /// Pixels in the tap frame. 0 means unset.
    public var totalPixels: Int

    public struct BlobBbox: Sendable {
        public var x: Float
        public var y: Float
        public var w: Float
        public var h: Float

        public init(x: Float, y: Float, w: Float, h: Float) {
            self.x = x; self.y = y; self.w = w; self.h = h
        }
    }

    public init(
        t: Double,
        blobBbox: BlobBbox,
        areaPx: Int,
        peakIntensity: UInt8,
        fgPixelCount: Int = 0,
        totalPixels: Int = 0
    ) {
        self.t = t
        self.blobBbox = blobBbox
        self.areaPx = areaPx
        self.peakIntensity = peakIntensity
        self.fgPixelCount = fgPixelCount
        self.totalPixels = totalPixels
    }
}
