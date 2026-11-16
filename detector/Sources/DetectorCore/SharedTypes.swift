// SharedTypes.swift
// Detection, MotionEvent, FrameTiming, and DetectionFrame — shared types used
// by TriggerEngine and testable without CGStreamer.
//
// The Detector executable imports DetectorCore, so these types are visible
// there as public.  GStreamerFrameReader.swift and MotionDiffReader.swift no
// longer redefine them — they rely on this module instead.
//
// Keep this file free of any GStreamer, glib, or DeepStream imports.

// MARK: - Detection

/// A single object detection produced by nvinfer + nvtracker.
///
/// Coordinates are in source-frame pixel space (top-left origin), as reported
/// by nvtracker. trackId is nil when the object has not yet been confirmed by
/// the tracker (trackerId == UINT64_MAX from the C shim); real IDs start at 0.
public struct Detection: Sendable {
    /// Top-left corner x coordinate (source-frame pixels).
    public var x: Float
    /// Top-left corner y coordinate (source-frame pixels).
    public var y: Float
    /// Bounding box width (pixels).
    public var width: Float
    /// Bounding box height (pixels).
    public var height: Float
    /// Class index (0-based) from the model's label set (labels.txt), as
    /// reported by nvinfer + custom bbox parser. See
    /// `TriggerEngine.className(for:)` for the canonical id↔name mapping.
    public var classId: Int
    /// Detection confidence score (0–1), from the YOLO26 custom bbox parser.
    public var confidence: Float
    /// Optional tracker-assigned identity; nil when the C shim reports the
    /// UINT64_MAX "unassigned" sentinel. Tracker IDs start at 0.
    public var trackId: Int?
    /// Pipeline frame number (monotonically increasing per stream).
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

/// Per-object tracker evidence extracted alongside the detections
/// (object-metadata observer mode).
///
/// One entry per NvDsObjectMeta the C shim walks. An object without a detector
/// association this frame may still be an ACTIVE tracker-only object; this
/// surface deliberately does not infer DeepStream's ACTIVE/INACTIVE state.
/// The evidence reaches the wire only when TRACKER_EVIDENCE_MODE=observe;
/// nothing in the detector consumes it.
public struct TrackerEvidence: Sendable {
    /// Axis-aligned bbox in source-frame pixel space (top-left origin).
    public struct Bbox: Sendable, Equatable {
        public var x: Float
        public var y: Float
        public var w: Float
        public var h: Float

        public init(x: Float, y: Float, w: Float, h: Float) {
            self.x = x; self.y = y; self.w = w; self.h = h
        }
    }

    /// Tracker-assigned identity; nil when the C shim reports the UINT64_MAX
    /// "unassigned" sentinel. Tracker IDs start at 0 (same as Detection).
    public var trackId: UInt64?
    /// Class index, same schema as Detection.classId.
    public var classId: Int
    /// Detector confidence as reported in NvDsObjectMeta.confidence. nvtracker
    /// writes its -0.1 sentinel here when no detector object was associated
    /// this frame. That sentinel alone does not identify an INACTIVE/shadow
    /// track.
    public var detectorConfidence: Float
    /// NvDCF's own state-estimation confidence
    /// (NvDsObjectMeta.tracker_confidence) — a separate signal from the
    /// detector confidence above.
    public var trackerConfidence: Float
    /// True when the detector produced a bbox for this object this frame;
    /// false when no detector bbox is attached. This says nothing by itself
    /// about whether the tracker state is ACTIVE or INACTIVE.
    public var detectedThisFrame: Bool
    /// Raw tracker bbox (NvDsObjectMeta.tracker_bbox_info.org_bbox_coords),
    /// distinct from the clipped display/legacy bbox in rect_params.
    public var trackerBbox: Bbox
    /// Raw detector bbox (detector_bbox_info.org_bbox_coords). nil when
    /// detectedThisFrame is false.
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

/// Why authoritative tracker shadow-list evidence is or is not available for
/// one frame. Missing includes normal metadata-pool omission. Malformed and
/// truncated are fail-closed validation outcomes; neither carries tracks.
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

/// Per-frame component latency values extracted from DeepStream's
/// NVDS_LATENCY_MEASUREMENT_META batch user-metas.
///
/// All fields are 0 when NVDS_ENABLE_COMPONENT_LATENCY_MEASUREMENT is not set.
/// ptsNs is -1 when the buffer carries no PTS (GST_CLOCK_TIME_NONE).
public struct FrameTiming: Sendable {
    public var decodeMs: Double
    public var streammuxMs: Double
    public var inferenceMs: Double
    /// streammuxMs + inferenceMs. Kept for backwards-compat (monitor.html).
    public var preprocessMs: Double
    public var postprocessMs: Double
    /// Buffer PTS in nanoseconds. -1 if not available.
    public var ptsNs: Int64
    /// Legacy diagnostic: ptsNs * 90 / 1_000_000. This is not a raw RTP
    /// header timestamp and must never authorize an overlay draw.
    public var rtpTimestamp90k: Int64
    /// NvDsFrameMeta.frame_num, carried at frame level so zero-detection
    /// frames still report a real frame number. -1 if not available.
    public var frameNum: Int64
    /// NvDsFrameMeta.bInferDone: 1 when nvinfer ran inference on this frame,
    /// 0 when it skipped (interval > 0 frame skipping). Constant 1 today at
    /// interval=0; exported as an evidence-quality guard.
    /// -1 if not available (no frame meta) — evidence unavailable.
    public var bInferDone: Int32
    /// Dark (observe-only) evidence read from the source RTP header and correlated
    /// through parser, decoder, nvstreammux, inference, and tracker. It is not
    /// serialized until relay epoch/equality qualification lands separately.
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

/// One frame's output: detection list + end-to-end pipeline latency.
public struct DetectionFrame: Sendable {
    public let detections: [Detection]
    public let frameLatencyNs: UInt64
    public let timing: FrameTiming
    /// one object-level evidence entry per object the C shim walked,
    /// tracker-only objects included. The legacy `detections` array remains
    /// unchanged; this observer never removes objects from it.
    /// Broadcast only when TRACKER_EVIDENCE_MODE=observe; no alerting path
    /// reads it. Empty on frames built by older call sites.
    public let trackerEvidence: [TrackerEvidence]
    /// Authoritative state records from DS7.1 shadow-list batch user meta.
    /// Separate from trackerEvidence/NvDsObjectMeta so ACTIVE is never
    /// fabricated when the raw tracker state is unavailable.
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

/// A whole-frame motion detection from the low-res tap branch.
///
/// Coordinates are in source-frame pixel space (top-left origin), scaled back
/// from the 320×180 tap by the C shim before yielding to Swift.
/// Only the largest blob per frame is emitted.
public struct MotionEvent: Sendable {
    /// Wall-clock time of the buffer (seconds since Unix epoch).
    public var t: Double
    /// Bounding box of the largest detected blob in source-frame pixels.
    public var blobBbox: BlobBbox
    /// Blob area in source-frame pixels (post-rescale). Primary noise gate.
    public var areaPx: Int
    /// Peak absolute luma difference within the blob (0–255).
    public var peakIntensity: UInt8
    /// Total foreground pixels in the 320×180 tap frame (before source-frame rescale).
    /// Used by GlobalChangeGuard to classify whole-frame lighting changes.
    /// Value of 0 means the field was not populated (older C shim).
    public var fgPixelCount: Int
    /// Total pixels in the tap frame (320×180 = 57 600).
    /// Provided by the C shim alongside fgPixelCount for the fg/total ratio.
    /// Value of 0 means the field was not populated (older C shim).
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
