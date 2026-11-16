// GStreamerFrameReader.swift
// Unified single-pipeline RTSP reader.
//
// Pipeline (one RTSP source/decode path → tee → three branches):
//
//   # Production default (RTSP_SOURCE_BIN=legacy):
//   rtspsrc → rtph264depay → h264parse
//     → nvv4l2decoder name=dec num-extra-surfaces=4
//     → tee name=t
//
//   # Dark reconnect experiment (RTSP_SOURCE_BIN=nvurisrcbin):
//   nvurisrcbin (internal rtspsrc + depay + NVDEC, reconnect interval 5 s)
//     → tee name=t
//
//   # Branch 1 — DeepStream inference (non-leaky; detection is primary)
//   t. ! queue max-size-buffers=4 leaky=no
//      ! m.sink_0 nvstreammux name=m batch-size=1 width=1920 height=1080
//                live-source=1 batched-push-timeout=40000 nvbuf-memory-type=0
//                buffer-pool-size=8
//      ! nvinfer config-file-path=/app/nvinfer_config.txt
//      ! nvtracker name=sev_tracker ...
//      ! fakesink sync=false async=false
//
//   # Branch 2 — Motion EWMA appsink (320×180 NV12, always present)
//   t. ! queue max-size-buffers=2 leaky=downstream
//      ! nvvideoconvert nvbuf-memory-type=0 output-buffers=4
//      ! capsfilter caps=video/x-raw,format=NV12,width=320,height=180
//      ! appsink name=motion_sink emit-signals=false sync=false drop=true max-buffers=2
//
//   # Branch 3 — SHM 1080p NV12 appsink  [SHM_RING_ENABLED=1]
//   t. ! queue max-size-buffers=2 leaky=downstream
//      ! nvvideoconvert nvbuf-memory-type=0 output-buffers=4
//      ! capsfilter caps=video/x-raw,format=NV12,width=1920,height=1080
//      ! appsink name=shm_sink emit-signals=true sync=false drop=true max-buffers=2
//
// T-merge rationale (CUDA error 700 root-cause analysis):
//   Two rtspsrc instances racing to rebuild their nvbufsurface pools simultaneously
//   was the proximate cause of the CUDA-700 UMA exhaustion cascade. One rtspsrc
//   means one rebuild, one pool, one bus-watch loop. ReconnectGate.shared.acquire()
//   is still called (no-op when there is only one pipeline) so the gate remains
//   compiled in as cheap insurance if a second pipeline is ever reintroduced.
//
// Concurrency contract:
//   GStreamer streaming thread → @convention(c) probe → DetectionStream.ingest()
//   GStreamer streaming thread → @convention(c) appsink entry → MotionStream.ingest()
//   Both AsyncStream.Continuation.yield() calls are Sendable-safe from any thread.
//   The actor-isolated reader uses Unmanaged retain/release to keep the two stream
//   objects alive for exactly one pipeline cycle.
//
// Teardown order per cycle:
//   1. Remove detection pad probe (sev_gst_pad_remove_probe via shim)
//   2. Transition pipeline to GST_STATE_NULL (drains streaming threads)
//   3. Release retained DetectionStream box
//   4. Release retained MotionStream box
//   5. gst_object_unref pipeline + tracker element + appsink elements
//
// RTSP settle window (CUDA-700 prevention):
//   Most rtspsrc bus errors are transient (go2rtc briefly returns 404 on a path
//   rotation). Rebuilding the pipeline for every transient is what triggers the cascade.
//   When a bus error fires (not EOS) the reader enters "settling" state and waits
//   RTSP_SETTLE_WINDOW_SECONDS (default 10 s). If the inference watchdog reports
//   frames resumed (lastSampleAge() < RTSP_SETTLE_RESUME_SECONDS = 5 s), the rebuild
//   is cancelled. Otherwise teardown + rebuild proceed as before.
//
//   EOS is NOT debounced — EOS means the source legitimately ended; rebuild immediately.
//   The settle window MUST be < FRAME_WATCHDOG_TIMEOUT_SECONDS (30 s). 10 s leaves 20 s.
//   nvurisrcbin converts watched child RTSP errors into warnings and reconnects its
//   internal source/decode chain, so routine reconnects do not enter this outer loop.

import CGStreamer
import DetectorCore
import Logging
import Synchronization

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

// MARK: - DetectionStream

/// Bridges the C pad-probe callback to an AsyncStream<DetectionFrame>.
///
/// The instance is heap-allocated and retained for the lifetime of the
/// GStreamer pipeline via `Unmanaged.passRetained`. Calling `finish()` ends
/// the stream; `ingest` feeds detections from the streaming thread.
///
/// Swift 6 note: `continuation` is Sendable; `ingest` can be called safely
/// from the GStreamer streaming thread without actor hops. The class is
/// marked @unchecked Sendable to cross the isolation boundary.
private struct TrackerShadowObserverRuntimeState: Sendable {
    var observer = TrackerShadowEvidenceObserver()
    var lastTransitionLogNs: UInt64 = 0
    var suppressedTransitionLogs: UInt64 = 0
}

final class DetectionStream: @unchecked Sendable {

    private let continuation: AsyncStream<DetectionFrame>.Continuation
    let stream: AsyncStream<DetectionFrame>
    let trackerEvidenceObserve: Bool
    let rawRTPCorrelationObserve: Bool
    let streamName: String
    let rawRTPCorrelationCounters: [RawRTPCorrelationReason: CounterMetric]
    private let trackerShadowState = Mutex(TrackerShadowObserverRuntimeState())
    private let logger = Logger(label: "TrackerShadowObserver")

    /// Frame-loop watchdog for the inference branch.
    /// Set once by UnifiedPipelineReader.runWithReconnect() after the stream is
    /// created; nil until then. Access from C streaming thread is safe —
    /// FrameLoopWatchdog.recordSample() uses an internal Mutex.
    var watchdog: FrameLoopWatchdog?

    init(
        trackerEvidenceObserve: Bool = false,
        rawRTPCorrelationObserve: Bool = false,
        streamName: String = "unknown"
    ) {
        self.trackerEvidenceObserve = trackerEvidenceObserve
        self.rawRTPCorrelationObserve = rawRTPCorrelationObserve
        self.streamName = streamName
        self.rawRTPCorrelationCounters = rawRTPCorrelationObserve
            ? Dictionary(uniqueKeysWithValues: RawRTPCorrelationReason.allCases.map { reason in
                (
                    reason,
                    rawRTPCorrelationFramesCounter(
                        stream: streamName,
                        status: reason == .none ? "valid" : "unavailable",
                        reason: reason.wireName
                    )
                )
            })
            : [:]
        var cap: AsyncStream<DetectionFrame>.Continuation!
        self.stream = AsyncStream(bufferingPolicy: .bufferingNewest(4)) { cap = $0 }
        self.continuation = cap
    }

    /// Called from the C probe callback on the GStreamer streaming thread.
    /// Safe to call from any thread — AsyncStream.Continuation is Sendable.
    func ingest(
        _ detections: [Detection],
        trackerEvidence: [TrackerEvidence] = [],
        trackerShadowEvidence: TrackerShadowEvidence? = nil,
        frameLatencyNs: UInt64,
        timing: FrameTiming
    ) {
        watchdog?.recordSample()
        continuation.yield(DetectionFrame(
            detections: detections,
            frameLatencyNs: frameLatencyNs,
            timing: timing,
            trackerEvidence: trackerEvidence,
            trackerShadowEvidence: trackerShadowEvidence
        ))
    }

    func observeTrackerShadow(
        frameNum: UInt32,
        availability: TrackerShadowMetaAvailability,
        rawTracks: [RawTrackerShadowEvidence],
        objectEvidence: [TrackerEvidence]
    ) -> TrackerShadowEvidence {
        let result = trackerShadowState.withLock { state in
            state.observer.observe(
                frameNum: frameNum,
                availability: availability,
                rawTracks: rawTracks,
                objectEvidence: objectEvidence
            )
        }
        logTrackerTransitions(result.transitions)
        return result.evidence
    }

    /// One DetectionStream survives outer pipeline rebuilds, so its derived
    /// counters must be reset explicitly at every new pipeline cycle.
    func resetTrackerShadowObserver() {
        guard trackerEvidenceObserve else { return }
        trackerShadowState.withLock { state in
            state.observer.reset()
            state.lastTransitionLogNs = 0
            state.suppressedTransitionLogs = 0
        }
    }

    private func logTrackerTransitions(_ transitions: [TrackerShadowTransition]) {
        guard let first = transitions.first else { return }
        let now = trackerObserverMonotonicNs()
        let decision = trackerShadowState.withLock { state -> (Bool, UInt64) in
            if state.lastTransitionLogNs == 0 || now &- state.lastTransitionLogNs >= 1_000_000_000 {
                let suppressed = state.suppressedTransitionLogs
                state.lastTransitionLogNs = now
                state.suppressedTransitionLogs = 0
                return (true, suppressed)
            }
            state.suppressedTransitionLogs &+= UInt64(transitions.count)
            return (false, 0)
        }
        guard decision.0 else { return }
        logger.info("Tracker shadow evidence transition", metadata: [
            "transition": "\(trackerTransitionDescription(first))",
            "transition_count": "\(transitions.count)",
            "suppressed_since_last": "\(decision.1)",
        ])
    }

    /// Finish the stream (called on final teardown — NOT on reconnect).
    func finish() {
        continuation.finish()
    }
}

private func trackerObserverMonotonicNs() -> UInt64 {
    var ts = timespec()
    clock_gettime(CLOCK_MONOTONIC, &ts)
    return UInt64(ts.tv_sec) &* 1_000_000_000 &+ UInt64(ts.tv_nsec)
}

private func trackerTransitionDescription(_ transition: TrackerShadowTransition) -> String {
    switch transition {
    case .availability(let from, let to):
        return "availability:\(from?.rawValue ?? "none")->\(to.rawValue)"
    case .frameGap(let previous, let current):
        return "frame_gap:\(previous)->\(current)"
    case .state(let key, let from, let to):
        return "state:class=\(key.classId),track=\(key.trackId),\(from?.wireName ?? "none")->\(to.wireName)"
    case .reconfirmedByObjectMeta(let key):
        return "reconfirmed_by_object_meta:class=\(key.classId),track=\(key.trackId)"
    case .noLongerReported(let key):
        return "no_longer_reported:class=\(key.classId),track=\(key.trackId)"
    }
}

// MARK: - MotionStream

/// Bridges the C appsink callback to an AsyncStream<MotionEvent>.
///
/// Lifecycle mirrors DetectionStream:
///   - Created once; NOT finished on reconnect.
///   - `Unmanaged.passRetained` in startPipeline(), released in teardown.
///   - `finish()` is called only on final shutdown.
///
/// @unchecked Sendable: continuation is Sendable; ingest() is safe from any thread.
final class MotionStream: @unchecked Sendable {

    private let continuation: AsyncStream<MotionEvent>.Continuation
    private let sceneLumaContinuation: AsyncStream<SceneLumaFrame>.Continuation
    private let imageQualityLumaContinuation: AsyncStream<SceneLumaFrame>.Continuation
    /// Long-lived stream. Iterate this; it survives reconnect cycles.
    let stream: AsyncStream<MotionEvent>
    /// Sparse luma samples for camera-displacement registration. Buffering one
    /// prevents a slow matcher from ever backpressuring the GStreamer thread.
    let sceneLumaStream: AsyncStream<SceneLumaFrame>
    /// Independent sparse samples for the observer-only image-quality monitor.
    let imageQualityLumaStream: AsyncStream<SceneLumaFrame>
    /// Diagnostic counter; intentionally non-atomic — a missed log here is
    /// fine since we only need "events are firing" signal, not exact counts.
    private nonisolated(unsafe) var eventCount: UInt64 = 0
    private let logger = Logger(label: "MotionStream")

    /// Frame-loop watchdog for the motion-diff branch. It is ticked by
    /// `recordFrame()` for every valid appsink frame, not by semantic events.
    /// Set once by UnifiedPipelineReader.runWithReconnect() after the stream is created;
    /// nil until then. Access from C streaming thread is safe —
    /// FrameLoopWatchdog.recordSample() uses an internal Mutex.
    var watchdog: FrameLoopWatchdog?

    init() {
        var cap: AsyncStream<MotionEvent>.Continuation!
        self.stream = AsyncStream(bufferingPolicy: .bufferingNewest(4)) { cap = $0 }
        self.continuation = cap
        var lumaCap: AsyncStream<SceneLumaFrame>.Continuation!
        self.sceneLumaStream = AsyncStream(bufferingPolicy: .bufferingNewest(1)) { lumaCap = $0 }
        self.sceneLumaContinuation = lumaCap
        var qualityCap: AsyncStream<SceneLumaFrame>.Continuation!
        self.imageQualityLumaStream = AsyncStream(bufferingPolicy: .bufferingNewest(1)) { qualityCap = $0 }
        self.imageQualityLumaContinuation = qualityCap
    }

    /// Called from the C appsink callback for every valid decoded motion frame.
    /// Keeping this separate from `ingest` prevents quiet scenes from looking
    /// like a stalled branch when no blob passes MOTION_MIN_BLOB_AREA.
    func recordFrame() {
        watchdog?.recordSample()
    }

    /// Called only when the C motion gate emits a semantic motion event.
    /// AsyncStream.Continuation.yield is thread-safe; no lock needed.
    func ingest(_ event: MotionEvent) {
        let n = eventCount &+ 1
        eventCount = n
        // Log the first 5 events after a fresh start (proof of life), then
        // every 60th (~once every ~2s at 30 fps) so steady-state isn't silent.
        if n <= 5 || n % 60 == 0 {
            logger.info("MotionEvent", metadata: [
                "n": "\(n)",
                "area_px": "\(event.areaPx)",
                "peak": "\(event.peakIntensity)",
                "bbox": "\(Int(event.blobBbox.x)),\(Int(event.blobBbox.y)),\(Int(event.blobBbox.w))x\(Int(event.blobBbox.h))",
            ])
        }
        continuation.yield(event)
    }

    /// Called synchronously while the C shim's NV12 buffer is mapped. Copying
    /// 57.6 KiB once per registration interval makes the yielded frame owned.
    func ingestSceneLuma(
        _ luma: UnsafePointer<UInt8>,
        width: Int,
        height: Int,
        monotonicSeconds: Double,
        foregroundFraction: Double,
        foregroundMask: UnsafePointer<UInt8>? = nil,
        foregroundMaskCount: Int = 0,
        forImageQuality: Bool = false
    ) {
        let count = width * height
        guard width > 0, height > 0, count <= 1_048_576 else { return }
        let owned = Array(UnsafeBufferPointer(start: luma, count: count))
        let ownedForegroundMask: [UInt8]?
        if let foregroundMask,
           foregroundMaskCount == count {
            ownedForegroundMask = Array(UnsafeBufferPointer(
                start: foregroundMask,
                count: foregroundMaskCount
            ))
        } else {
            ownedForegroundMask = nil
        }
        let frame = SceneLumaFrame(
            width: width,
            height: height,
            pixels: owned,
            monotonicSeconds: monotonicSeconds,
            foregroundFraction: foregroundFraction,
            foregroundMask: ownedForegroundMask
        )
        if forImageQuality {
            imageQualityLumaContinuation.yield(frame)
        } else {
            sceneLumaContinuation.yield(frame)
        }
    }

    /// Finish the stream. Called on final shutdown only — NOT on reconnect.
    func finish() {
        continuation.finish()
        sceneLumaContinuation.finish()
        imageQualityLumaContinuation.finish()
    }
}

// MARK: - @convention(c) detection probe entry point

private func streamEpochBinding(
    from cBinding: SEVStreamEpochBinding
) -> StreamEpochBinding {
    var valueStorage = cBinding.value
    let bytes = withUnsafeBytes(of: &valueStorage) { rawBytes -> [UInt8] in
        if let terminator = rawBytes.firstIndex(of: 0) {
            return Array(rawBytes[..<terminator])
        }
        return Array(rawBytes)
    }
    let value = bytes.isEmpty ? nil : String(decoding: bytes, as: UTF8.self)
    guard let status = StreamEpochStatus(rawValue: cBinding.status),
          let reason = StreamEpochReason(rawValue: cBinding.reason)
    else {
        return StreamEpochBinding(
            status: .invalid,
            reason: .malformed,
            value: value
        )
    }
    return StreamEpochBinding(status: status, reason: reason, value: value)
}

/// GStreamer streaming-thread callback. Must be a free function with C linkage.
///
/// userData is a retained `DetectionStream` pointer (Unmanaged.passRetained
/// in `UnifiedPipelineReader.startPipeline()`). We use `takeUnretainedValue()` because
/// the object is retained until `teardownPipeline()` calls `release()` on the stored box.
@_cdecl("sev_detection_probe_entry")
func sevDetectionProbeEntry(
    count: Int32,
    dets: UnsafePointer<SEVDetection>?,
    shadowMeta: SEVShadowMetaResult,
    shadowTracks: UnsafePointer<SEVShadowTrack>?,
    frameLatencyNs: UInt64,
    cTiming: SEVFrameTiming,
    userData: UnsafeMutableRawPointer?
) {
    guard let userData else { return }
    let ds = Unmanaged<DetectionStream>.fromOpaque(userData).takeUnretainedValue()

    let n = Int(count)
    var copy = [Detection]()
    copy.reserveCapacity(n)
    var evidence = [TrackerEvidence]()
    if ds.trackerEvidenceObserve {
        evidence.reserveCapacity(n)
    }

    if let dets {
        for i in 0 ..< n {
            let d = dets[i]
            let evidenceTrackId = d.trackerId == UInt64.max ? nil : d.trackerId
            let legacyTrackId = d.trackerId == UInt64.max ? nil : Int(d.trackerId)
            let detected = d.detectedThisFrame != 0
            // Observer mode is additive: preserve the legacy detections array
            // exactly, including tracker-only ACTIVE objects already emitted
            // by nvtracker. A missing detector association is evidence, not a
            // shadow/INACTIVE classification.
            copy.append(Detection(
                x: d.left,
                y: d.top,
                width: d.width,
                height: d.height,
                classId: Int(d.classId),
                confidence: d.confidence,
                trackId: legacyTrackId,
                frameNum: Int(d.frameNum)
            ))
            if ds.trackerEvidenceObserve {
                evidence.append(TrackerEvidence(
                    trackId: evidenceTrackId,
                    classId: Int(d.classId),
                    detectorConfidence: d.confidence,
                    trackerConfidence: d.trackerConfidence,
                    detectedThisFrame: detected,
                    trackerBbox: TrackerEvidence.Bbox(
                        x: d.trackLeft, y: d.trackTop,
                        w: d.trackWidth, h: d.trackHeight
                    ),
                    detectorBbox: detected
                        ? TrackerEvidence.Bbox(
                            x: d.detLeft, y: d.detTop, w: d.detWidth, h: d.detHeight
                        )
                        : nil
                ))
            }
        }
    }

    var trackerShadowEvidence: TrackerShadowEvidence?
    if ds.trackerEvidenceObserve {
        let availability: TrackerShadowMetaAvailability
        switch shadowMeta.status {
        case 0: availability = .available
        case 1: availability = .missing
        case 3: availability = .truncated
        default: availability = .malformed
        }

        var rawShadow = [RawTrackerShadowEvidence]()
        var effectiveAvailability = availability
        if availability == .available {
            let shadowCount = max(0, Int(shadowMeta.count))
            rawShadow.reserveCapacity(shadowCount)
            if shadowCount > 0, shadowTracks == nil {
                effectiveAvailability = .malformed
            } else if let shadowTracks {
                for i in 0 ..< shadowCount {
                    let raw = shadowTracks[i]
                    guard let state = TrackerRawState(rawValue: raw.trackerState) else {
                        effectiveAvailability = .malformed
                        rawShadow.removeAll(keepingCapacity: true)
                        break
                    }
                    rawShadow.append(RawTrackerShadowEvidence(
                        trackId: raw.trackerId,
                        classId: Int(raw.classId),
                        sourceId: raw.sourceId,
                        frameNum: raw.frameNum,
                        trackerState: state,
                        trackerConfidence: raw.trackerConfidence,
                        totalAgeFrames: raw.totalAgeFrames,
                        bbox: .init(
                            x: raw.left, y: raw.top,
                            w: raw.width, h: raw.height
                        ),
                        borderVisibility: raw.hasBorderVisibility != 0
                            ? raw.borderVisibility
                            : nil
                    ))
                }
            }
        }

        if cTiming.frameNum >= 0, cTiming.frameNum <= Int64(UInt32.max) {
            trackerShadowEvidence = ds.observeTrackerShadow(
                frameNum: UInt32(cTiming.frameNum),
                availability: effectiveAvailability,
                rawTracks: effectiveAvailability == .available ? rawShadow : [],
                objectEvidence: evidence
            )
        } else {
            trackerShadowEvidence = TrackerShadowEvidence(availability: .missing)
        }
    }

    let ptsNs = cTiming.ptsNs
    let rtpTs90k: Int64 = ptsNs >= 0
        ? (ptsNs / 1_000_000) * 90 + (ptsNs % 1_000_000) * 90 / 1_000_000
        : -1
    let rawStatus = cTiming.rawRTPIdentity.status
    let rawReason = (rawStatus == 0 || rawStatus == 1)
        ? RawRTPCorrelationReason(rawValue: cTiming.rawRTPIdentity.reason)
            ?? .invalidPacket
        : .invalidPacket
    let epochBinding = streamEpochBinding(
        from: cTiming.rawRTPIdentity.streamEpoch
    )
    let rawRTPIdentity: RawRTPFrameIdentity
    if cTiming.rawRTPIdentity.status == 1, rawReason == .none {
        rawRTPIdentity = RawRTPFrameIdentity(
            timestamp90k: cTiming.rawRTPIdentity.timestamp90k,
            ssrc: cTiming.rawRTPIdentity.ssrc,
            markerSeen: cTiming.rawRTPIdentity.markerSeen != 0,
            packetCount: cTiming.rawRTPIdentity.packetCount,
            reason: .none,
            streamEpoch: epochBinding
        )
    } else {
        // A C status/reason combination outside the documented invariant is
        // itself invalid evidence; do not expose an unavailable "none" result.
        rawRTPIdentity = RawRTPFrameIdentity(
            timestamp90k: cTiming.rawRTPIdentity.timestamp90k == 0
                ? nil : cTiming.rawRTPIdentity.timestamp90k,
            ssrc: cTiming.rawRTPIdentity.ssrc == 0
                ? nil : cTiming.rawRTPIdentity.ssrc,
            markerSeen: cTiming.rawRTPIdentity.markerSeen != 0,
            packetCount: cTiming.rawRTPIdentity.packetCount,
            reason: rawReason == .none ? .invalidPacket : rawReason,
            streamEpoch: epochBinding
        )
    }
    if ds.rawRTPCorrelationObserve {
        ds.rawRTPCorrelationCounters[rawRTPIdentity.reason]?.inc()
    }
    let timing = FrameTiming(
        decodeMs: cTiming.decode_ms,
        streammuxMs: cTiming.streammux_ms,
        inferenceMs: cTiming.inference_ms,
        preprocessMs: cTiming.preprocess_ms,
        postprocessMs: cTiming.postprocess_ms,
        ptsNs: ptsNs,
        rtpTimestamp90k: rtpTs90k,
        frameNum: cTiming.frameNum,
        bInferDone: cTiming.bInferDone,
        rawRTPIdentity: rawRTPIdentity
    )

    ds.ingest(
        copy,
        trackerEvidence: evidence,
        trackerShadowEvidence: trackerShadowEvidence,
        frameLatencyNs: frameLatencyNs,
        timing: timing
    )
}

// MARK: - @convention(c) motion appsink entry point

/// Per-frame liveness callback from the C appsink shim. This fires before
/// motion-area and rate gates, so a quiet scene still proves branch health.
@_cdecl("sev_motion_frame_entry")
func sevMotionFrameEntry(userData: UnsafeMutableRawPointer?) {
    guard let userData else { return }
    let ms = Unmanaged<MotionStream>.fromOpaque(userData).takeUnretainedValue()
    ms.recordFrame()
}

/// GStreamer streaming-thread callback. Must be a free function with C linkage.
///
/// userData is a retained MotionStream pointer (Unmanaged.passRetained in
/// startPipeline()). We use takeUnretainedValue() because the retain is held
/// until teardown calls release() on the stored box.
///
/// Teardown safety: teardownPipeline() transitions the pipeline to GST_STATE_NULL
/// before releasing retainedMotionBox. gst_element_set_state(NULL) drains the
/// streaming thread; the callback cannot run concurrently after that call returns.
///
/// The C shim (sev_motion_diff.c) is responsible for:
///   1. Calling gst_app_sink_pull_sample.
///   2. Mapping the buffer (system memory only).
///   3. Running EWMA background subtraction on the luma plane.
///   4. Running blob detection; filling SEVMotionEvent with the largest blob.
///   5. Unmapping + unreffing the sample.
///
/// This Swift entry point is called by the shim after step 5.
@_cdecl("sev_motion_appsink_entry")
func sevMotionAppsinkEntry(
    event: UnsafePointer<SEVMotionEvent>?,
    userData: UnsafeMutableRawPointer?
) {
    guard let event, let userData else { return }
    let ms = Unmanaged<MotionStream>.fromOpaque(userData).takeUnretainedValue()

    let e = event.pointee
    let motionEvent = MotionEvent(
        t: e.t_sec,
        blobBbox: MotionEvent.BlobBbox(
            x: e.bbox_x,
            y: e.bbox_y,
            w: e.bbox_w,
            h: e.bbox_h
        ),
        areaPx: Int(e.area_px),
        peakIntensity: e.peak_intensity,
        fgPixelCount: Int(e.fg_count),
        totalPixels: Int(e.total_pixels)
    )

    ms.ingest(motionEvent)
}

@_cdecl("sev_scene_luma_entry")
func sevSceneLumaEntry(
    luma: UnsafePointer<UInt8>?,
    width: Int32,
    height: Int32,
    monotonicSeconds: Double,
    foregroundCount: Int32,
    totalPixels: Int32,
    userData: UnsafeMutableRawPointer?
) {
    guard let luma, let userData, width > 0, height > 0 else { return }
    let ms = Unmanaged<MotionStream>.fromOpaque(userData).takeUnretainedValue()
    ms.ingestSceneLuma(
        luma,
        width: Int(width),
        height: Int(height),
        monotonicSeconds: monotonicSeconds,
        foregroundFraction: totalPixels > 0
            ? Double(foregroundCount) / Double(totalPixels) : 0
    )
}

@_cdecl("sev_image_quality_luma_entry")
func sevImageQualityLumaEntry(
    luma: UnsafePointer<UInt8>?,
    width: Int32,
    height: Int32,
    monotonicSeconds: Double,
    foregroundCount: Int32,
    totalPixels: Int32,
    foregroundMask: UnsafePointer<UInt8>?,
    foregroundMaskCount: Int32,
    userData: UnsafeMutableRawPointer?
) {
    guard let luma, let userData, width > 0, height > 0 else { return }
    let ms = Unmanaged<MotionStream>.fromOpaque(userData).takeUnretainedValue()
    ms.ingestSceneLuma(
        luma,
        width: Int(width),
        height: Int(height),
        monotonicSeconds: monotonicSeconds,
        foregroundFraction: totalPixels > 0
            ? Double(foregroundCount) / Double(totalPixels) : 0,
        foregroundMask: foregroundMask,
        foregroundMaskCount: Int(foregroundMaskCount),
        forImageQuality: true
    )
}

// MARK: - ReconnectTrigger

/// Signals why a pipeline cycle ended.
enum ReconnectTrigger: Sendable {
    case eos
    case error(String)
}

// MARK: - RTSPSettleState

/// State machine for the RTSP error settle window.
///
/// Transitions:
///   idle → settling  : rtspsrc bus error received; settle Task launched.
///   settling → idle  : frames resumed during window; rebuild cancelled.
///   settling → rebuilding : settle window expired; rebuild proceeds.
///   rebuilding → idle : rebuild attempt completes (success or failure).
enum RTSPSettleState {
    case idle
    case settling(Task<Void, Never>)
    case rebuilding
}

// MARK: - Settle-window configuration

func rtspSettleWindowSeconds() -> UInt64 {
    guard let ptr = getenv("RTSP_SETTLE_WINDOW_SECONDS"),
          let v = UInt64(String(cString: ptr)), v > 0 else { return 10 }
    return v
}

func rtspSettleResumeSeconds() -> UInt64 {
    guard let ptr = getenv("RTSP_SETTLE_RESUME_SECONDS"),
          let v = UInt64(String(cString: ptr)), v > 0 else { return 5 }
    return v
}

// MARK: - UnifiedPipelineReader

/// Actor that owns the single-source DeepStream pipeline and exposes:
///   - detectionStream: AsyncStream<DetectionFrame>  (inference branch)
///   - motionStream: AsyncStream<MotionEvent>        (motion-diff branch)
///   - shmWriter: ShmRingWriter?                     (SHM ring writer, when enabled)
///
/// One pipeline, one bus-watch loop, and one source/decode path. All three
/// branches (inference, motion, optional SHM) share that path. Legacy outer
/// reconnects tear down all three; the dark nvurisrcbin experiment is intended
/// to reset only its internal source path while keeping downstream inference.
///
/// Replaces GStreamerFrameReader (inference only) + MotionDiffReader (motion+SHM).
actor UnifiedPipelineReader {

    // MARK: Configuration

    let stream: StreamConfig
    let trackerEvidenceObserve: Bool
    let rawRTPCorrelationObserve: Bool

    // MARK: Pipeline state

    private var pipeline: UnsafeMutablePointer<GstElement>?
    private var nvtrackerElement: UnsafeMutablePointer<GstElement>?
    private var motionSinkElement: UnsafeMutablePointer<GstElement>?
    private var shmSinkElement: UnsafeMutablePointer<GstElement>?

    // Long-lived streams: created once, NOT finished on reconnect.
    private var detectionStream: DetectionStream?
    private var motionStream: MotionStream?

    // Unmanaged retain/release boxes for the C callbacks.
    private var retainedDetectionBox: UnsafeMutableRawPointer?
    private var retainedMotionBox: UnsafeMutableRawPointer?

    private var probeId: gulong = 0
    private var rawRTPProbeHandle: UnsafeMutableRawPointer?
    private var gstInited = false
    private var isRunning = false
    private let logger: Logger
    private let rtspSourceConfiguration: RTSPSourceConfiguration

    /// SHM ring writer. Non-nil when SHM_RING_ENABLED=1.
    /// Created once in runWithReconnect(); survives reconnect cycles.
    var shmWriter: ShmRingWriter?

    private let reconnectDebounce = ReconnectDebounce(label: "unified-pipeline")
    private var settleState: RTSPSettleState = .idle
    private var reconnectBackoffSeconds: UInt64 = 2
    private let maxReconnectBackoffSeconds: UInt64 = 30

    // MARK: Init

    init(
        stream: StreamConfig,
        trackerEvidenceObserve: Bool = false,
        rawRTPCorrelationObserve: Bool = false
    ) {
        self.stream = stream
        self.trackerEvidenceObserve = trackerEvidenceObserve
        self.rawRTPCorrelationObserve = rawRTPCorrelationObserve
        self.logger = Logger(label: "UnifiedPipeline[\(stream.name)]")
        self.rtspSourceConfiguration = RTSPSourceConfiguration(
            environment: ProcessInfo.processInfo.environment
        )
    }

    // MARK: Reconnect loop

    /// Run the unified pipeline with automatic EOS/error reconnect.
    ///
    /// Returns (detectionStream, motionStream). The caller iterates both
    /// independently; they survive reconnect cycles without re-subscribing.
    ///
    /// Parameters mirror GStreamerFrameReader.runWithReconnect() exactly so
    /// Detector.swift's call site needs only mechanical wiring changes.
    func runWithReconnect(
        fpsGauge: GaugeMetric,
        reconnectsCounter: CounterMetric,
        onCycleStart: @escaping @Sendable () -> Void,
        onTeardown: (@Sendable () async -> Void)? = nil
    ) async throws -> (
        detections: AsyncStream<DetectionFrame>,
        motion: AsyncStream<MotionEvent>,
        sceneLuma: AsyncStream<SceneLumaFrame>,
        imageQualityLuma: AsyncStream<SceneLumaFrame>
    ) {

        if !gstInited {
            setupPluginEnvironment()
            gst_init(nil, nil)
            scanPluginPaths()
            gst_update_registry()
            gstInited = true
        }

        // Create long-lived streams once.
        let ds: DetectionStream
        if let existing = detectionStream {
            ds = existing
        } else {
            let fresh = DetectionStream(
                trackerEvidenceObserve: trackerEvidenceObserve,
                rawRTPCorrelationObserve: rawRTPCorrelationObserve,
                streamName: stream.name
            )
            self.detectionStream = fresh
            ds = fresh
        }

        let ms: MotionStream
        if let existing = motionStream {
            ms = existing
        } else {
            let fresh = MotionStream()
            self.motionStream = fresh
            ms = fresh
        }

        // Attach watchdogs once (survive reconnects).
        if ds.watchdog == nil {
            let wd = FrameLoopWatchdog(label: "inference[\(stream.name)]")
            ds.watchdog = wd
            Task { await wd.start() }
        }
        if ms.watchdog == nil {
            let wd = FrameLoopWatchdog(label: "motion-diff[\(stream.name)]")
            ms.watchdog = wd
            Task { await wd.start(timeoutSeconds: FrameLoopWatchdog.motionDiffTimeoutSeconds) }
        }

        // Create the SHM ring writer once when SHM_RING_ENABLED=1.
        if Constants.shmRingEnabled && shmWriter == nil {
            let outputDir = Constants.shmRingOutputDir
            let ramFrames = UInt32(max(1, Constants.shmRingRamFrames))
            let sampleFPS = UInt32(max(1, Constants.shmRingSampleFPS))
            shmWriter = ShmRingWriter(
                width: 1920,
                height: 1080,
                ramFrames: ramFrames,
                outputDir: outputDir,
                sampleFPS: sampleFPS
            )
            if shmWriter == nil {
                logger.error("ShmRingWriter creation failed — SHM capture disabled")
            } else {
                logger.info("ShmRingWriter created", metadata: [
                    "ramFrames": "\(ramFrames)",
                    "outputDir": "\(outputDir)",
                    "sampleFPS": "\(sampleFPS)",
                ])
            }
        }

        // Log effective pipeline params.
        let shmRingEnabled = Constants.shmRingEnabled
        let poolSize = envInt("MOTION_DIFF_POOL_SIZE", default: 4)
        for warning in rtspSourceConfiguration.warnings {
            logger.warning("\(warning)")
        }
        logger.info("Unified pipeline params", metadata: [
            "SHM_RING_ENABLED":      "\(shmRingEnabled)",
            "MOTION_DIFF_POOL_SIZE": "\(poolSize)",
            "MOTION_LUMA_THRESHOLD": "\(envInt("MOTION_LUMA_THRESHOLD", default: 20))",
            "MOTION_MIN_BLOB_AREA":  "\(envInt("MOTION_MIN_BLOB_AREA", default: 500))",
            "MOTION_EWMA_ALPHA":     "\(envString("MOTION_EWMA_ALPHA", default: "0.05"))",
            "RTSP_SOURCE_BIN":        "\(rtspSourceConfiguration.mode.rawValue)",
            "RAW_RTP_CORRELATION_MODE": rawRTPCorrelationObserve ? "observe" : "off",
            "NVURI_RECONNECT_INTERVAL_SECONDS": "\(rtspSourceConfiguration.reconnectIntervalSeconds)",
        ])

        // Start the first pipeline cycle.
        ds.resetTrackerShadowObserver()
        onCycleStart()
        try startPipeline(ds: ds, ms: ms)
        isRunning = true
        reconnectBackoffSeconds = 2
        logger.info("DeepStream unified pipeline started (cycle 0)", metadata: [
            "stream": "\(stream.name)",
        ])

        // Bus-watch / reconnect loop. Inherits actor isolation.
        Task {
            while !Task.isCancelled {
                try? await Task.sleep(nanoseconds: 500_000_000)
                guard !Task.isCancelled else { break }

                let trigger = self.pollBus()
                guard let trigger else { continue }

                switch self.settleState {
                case .settling, .rebuilding:
                    self.logger.debug(
                        "rtspsrc error while settle/rebuild in progress — absorbed",
                        metadata: ["stream": "\(self.stream.name)"]
                    )
                    continue
                case .idle:
                    break
                }

                switch trigger {
                case .eos:
                    self.logger.warning("Pipeline EOS detected — will reconnect", metadata: [
                        "stream": "\(self.stream.name)",
                        "backoffSeconds": "\(self.reconnectBackoffSeconds)",
                    ])
                    await self.executeRebuild(
                        ds: ds, ms: ms,
                        fpsGauge: fpsGauge,
                        reconnectsCounter: reconnectsCounter,
                        onCycleStart: onCycleStart,
                        onTeardown: onTeardown
                    )

                case .error(let msg):
                    CUDAWatchdog.check(
                        message: msg,
                        source: "unified[\(self.stream.name)]",
                        logger: self.logger
                    )

                    let settleWindowSec = rtspSettleWindowSeconds()
                    let resumeSec = rtspSettleResumeSeconds()
                    let watchdog = self.detectionStream?.watchdog

                    self.logger.info(
                        "rtspsrc error — settle window starting",
                        metadata: [
                            "stream": "\(self.stream.name)",
                            "error": "\(msg)",
                            "settleWindowSeconds": "\(settleWindowSec)",
                            "resumeSeconds": "\(resumeSec)",
                        ]
                    )

                    let settleTask = Task { [weak self] in
                        try? await Task.sleep(nanoseconds: settleWindowSec * 1_000_000_000)
                        guard !Task.isCancelled else { return }

                        if let wd = watchdog,
                           let age = wd.lastSampleAge(),
                           age < .seconds(Int(resumeSec)) {
                            await self?.logger.info(
                                "RTSP error settled — frames resumed, no rebuild needed",
                                metadata: [
                                    "stream": "\(self?.stream.name ?? "?")",
                                    "lastFrameAgeSec": "\(Int(age.components.seconds))",
                                ]
                            )
                            await self?.clearSettleState()
                            return
                        }

                        await self?.logger.warning(
                            "rtspsrc settle window expired — proceeding to rebuild",
                            metadata: [
                                "stream": "\(self?.stream.name ?? "?")",
                                "settleWindowSeconds": "\(settleWindowSec)",
                            ]
                        )
                        await self?.executeRebuild(
                            ds: ds, ms: ms,
                            fpsGauge: fpsGauge,
                            reconnectsCounter: reconnectsCounter,
                            onCycleStart: onCycleStart,
                            onTeardown: onTeardown
                        )
                    }

                    self.settleState = .settling(settleTask)
                }
            }
        }

        return (ds.stream, ms.stream, ms.sceneLumaStream, ms.imageQualityLumaStream)
    }

    private func clearSettleState() {
        settleState = .idle
    }

    private func executeRebuild(
        ds: DetectionStream,
        ms: MotionStream,
        fpsGauge: GaugeMetric,
        reconnectsCounter: CounterMetric,
        onCycleStart: @escaping @Sendable () -> Void,
        onTeardown: (@Sendable () async -> Void)?
    ) async {
        settleState = .rebuilding

        ds.watchdog?.suspendMonitoring()
        ms.watchdog?.suspendMonitoring()
        self.teardownPipeline()
        self.isRunning = false

        fpsGauge.set(0)
        reconnectsCounter.inc()

        if let teardown = onTeardown {
            await teardown()
        }

        await self.reconnectDebounce.waitForDebounce()
        guard !Task.isCancelled else {
            settleState = .idle
            return
        }

        let sleepNs = reconnectBackoffSeconds * 1_000_000_000
        reconnectBackoffSeconds = min(reconnectBackoffSeconds * 2, maxReconnectBackoffSeconds)

        try? await Task.sleep(nanoseconds: sleepNs)
        guard !Task.isCancelled else {
            settleState = .idle
            return
        }

        // ReconnectGate is effectively a no-op now (only one pipeline), but kept
        // compiled in so a future second pipeline immediately gets serialisation.
        await ReconnectGate.shared.acquire()
        self.reconnectDebounce.markReconnect()
        self.logger.info("Rebuild lock acquired", metadata: ["stream": "\(self.stream.name)"])

        do {
            ds.resetTrackerShadowObserver()
            onCycleStart()
            ds.watchdog?.armForNextSample()
            ms.watchdog?.armForNextSample()
            try self.startPipeline(ds: ds, ms: ms)
            self.isRunning = true
            reconnectBackoffSeconds = 2
            self.logger.info("Unified pipeline rebuild started — awaiting first frame", metadata: [
                "stream": "\(self.stream.name)",
            ])
        } catch {
            self.logger.error("Unified pipeline rebuild failed — exiting for supervisor restart", metadata: [
                "stream": "\(self.stream.name)",
                "error": "\(error)",
            ])
            if let watchdog = ds.watchdog {
                watchdog.replacementPipelineStartFailed()
            } else {
                _Exit(FrameLoopWatchdog.watchdogExitCode)
            }
        }

        await ReconnectGate.shared.release()
        self.logger.info("Rebuild lock released", metadata: ["stream": "\(self.stream.name)"])

        settleState = .idle
    }

    /// Stop the reconnect loop and finish both streams.
    func stopReconnecting() {
        isRunning = false
        detectionStream?.finish()
        detectionStream?.resetTrackerShadowObserver()
        detectionStream = nil
        motionStream?.finish()
        motionStream = nil
        if case .settling(let task) = settleState {
            task.cancel()
        }
        settleState = .idle
        teardownPipeline()
        logger.info("Unified pipeline stopped (reconnect mode)", metadata: [
            "stream": "\(stream.name)",
        ])
    }

    // MARK: Private — single pipeline cycle

    /// Start one pipeline cycle: parse → find elements → install callbacks → PLAYING.
    ///
    /// Precondition: gst_init has been called. `ds` and `ms` are the long-lived streams.
    private func startPipeline(ds: DetectionStream, ms: MotionStream) throws {
        let pipelineString = try buildPipelineString()
        logger.info("Launching unified DeepStream pipeline", metadata: [
            "pipeline": "\(pipelineString)",
        ])

        var error: UnsafeMutablePointer<GError>?
        guard let parsed = gst_parse_launch(pipelineString, &error) else {
            let message = error.flatMap { String(cString: $0.pointee.message) } ?? "unknown"
            if let err = error { g_error_free(err) }
            throw GStreamerError.parseFailed(message)
        }
        if let err = error {
            logger.warning("gst_parse_launch warning: \(String(cString: err.pointee.message))")
            g_error_free(err)
        }

        self.pipeline = parsed
        let bin = sev_gst_bin_cast(parsed)

        if rawRTPCorrelationObserve {
            rawRTPProbeHandle = sev_install_raw_rtp_identity_probes(parsed)
            if rawRTPProbeHandle == nil {
                logger.warning(
                    "Raw RTP correlation unavailable for this source cycle",
                    metadata: ["sourceMode": "\(rtspSourceConfiguration.mode.rawValue)"]
                )
            }
        }

        // -- Detection branch setup --
        guard let tracker = gst_bin_get_by_name(bin, "sev_tracker") else {
            if let rawRTPProbeHandle {
                sev_remove_raw_rtp_identity_probes(rawRTPProbeHandle)
                self.rawRTPProbeHandle = nil
            }
            gst_element_set_state(parsed, GST_STATE_NULL)
            gst_object_unref(UnsafeMutableRawPointer(parsed))
            self.pipeline = nil
            throw GStreamerError.elementNotFound("sev_tracker")
        }
        self.nvtrackerElement = tracker

        let detBox = Unmanaged.passRetained(ds).toOpaque()
        self.retainedDetectionBox = detBox

        let id = sev_install_detection_probe(
            tracker,
            "src",
            trackerEvidenceObserve ? 1 : 0,
            rawRTPCorrelationObserve ? 1 : 0,
            { count, dets, shadowMeta, shadowTracks, frameLatencyNs, cTiming, userData in
                sevDetectionProbeEntry(
                    count: count,
                    dets: dets,
                    shadowMeta: shadowMeta,
                    shadowTracks: shadowTracks,
                    frameLatencyNs: frameLatencyNs,
                    cTiming: cTiming,
                    userData: userData
                )
            },
            detBox
        )
        self.probeId = id
        if id == 0 {
            logger.error("Failed to install detection probe on nvtracker src pad")
        }

        // -- Motion appsink setup --
        guard let motionSink = gst_bin_get_by_name(bin, "motion_sink") else {
            // Clean up detection resources before throwing.
            if let rawRTPProbeHandle {
                sev_remove_raw_rtp_identity_probes(rawRTPProbeHandle)
                self.rawRTPProbeHandle = nil
            }
            Unmanaged<DetectionStream>.fromOpaque(detBox).release()
            self.retainedDetectionBox = nil
            self.probeId = 0
            gst_object_unref(UnsafeMutableRawPointer(tracker))
            self.nvtrackerElement = nil
            gst_element_set_state(parsed, GST_STATE_NULL)
            gst_object_unref(UnsafeMutableRawPointer(parsed))
            self.pipeline = nil
            throw GStreamerError.elementNotFound("motion_sink")
        }
        self.motionSinkElement = motionSink

        let motionBox = Unmanaged.passRetained(ms).toOpaque()
        self.retainedMotionBox = motionBox
        sev_motion_diff_install_callback(motionSink, motionBox)

        // -- SHM ring sink setup (when enabled) --
        if Constants.shmRingEnabled, let writer = shmWriter {
            if let shmSink = gst_bin_get_by_name(bin, "shm_sink") {
                self.shmSinkElement = shmSink
                sev_shm_sink_install_callback(shmSink, writer.rawWriter)
                logger.info("shm_sink callback installed")
            } else {
                logger.error("shm_sink element not found in pipeline — SHM capture disabled for this cycle")
            }
        }

        // -- Transition to PLAYING --
        let stateChange = gst_element_set_state(parsed, GST_STATE_PLAYING)
        guard stateChange != GST_STATE_CHANGE_FAILURE else {
            // Stop callbacks and drain streaming threads before releasing refs.
            if let rawRTPProbeHandle {
                sev_remove_raw_rtp_identity_probes(rawRTPProbeHandle)
                self.rawRTPProbeHandle = nil
            }
            gst_element_set_state(parsed, GST_STATE_NULL)
            gst_object_unref(UnsafeMutableRawPointer(parsed))
            self.pipeline = nil
            gst_object_unref(UnsafeMutableRawPointer(motionSink))
            self.motionSinkElement = nil
            Unmanaged<MotionStream>.fromOpaque(motionBox).release()
            self.retainedMotionBox = nil
            gst_object_unref(UnsafeMutableRawPointer(tracker))
            self.nvtrackerElement = nil
            Unmanaged<DetectionStream>.fromOpaque(detBox).release()
            self.retainedDetectionBox = nil
            self.probeId = 0
            if let shmSink = shmSinkElement {
                gst_object_unref(UnsafeMutableRawPointer(shmSink))
                self.shmSinkElement = nil
            }
            throw GStreamerError.stateChangeFailed("PLAYING")
        }

    }

    /// Tear down the current pipeline cycle.
    ///
    /// Teardown order (critical for thread safety):
    ///   1. Remove detection pad probe.
    ///   2. Transition pipeline to GST_STATE_NULL (drains ALL streaming threads).
    ///   3. Unref element handles.
    ///   4. Release retained boxes. Safe: streaming threads exited in step 2.
    ///   5. Unref pipeline.
    ///
    /// Does NOT finish either stream — that is reserved for stopReconnecting().
    private func teardownPipeline() {
        // 1. Remove correlation/detection probes so streaming threads stop
        //    touching their retained contexts before pipeline teardown.
        if let rawRTPProbeHandle {
            sev_remove_raw_rtp_identity_probes(rawRTPProbeHandle)
            self.rawRTPProbeHandle = nil
        }
        if let tracker = nvtrackerElement, probeId != 0 {
            let pad = gst_element_get_static_pad(tracker, "src")
            if let pad {
                gst_pad_remove_probe(pad, probeId)
                gst_object_unref(UnsafeMutableRawPointer(pad))
            }
            self.probeId = 0
        }

        // 2. Transition to NULL (synchronous — drains all streaming threads for
        //    all branches in one call, including the motion appsink thread).
        if let p = pipeline {
            gst_element_set_state(p, GST_STATE_NULL)
            gst_object_unref(UnsafeMutableRawPointer(p))
            self.pipeline = nil
        }

        // 3 & 4. Unref elements and release retained boxes.
        if let tracker = nvtrackerElement {
            gst_object_unref(UnsafeMutableRawPointer(tracker))
            self.nvtrackerElement = nil
        }
        if let sink = motionSinkElement {
            gst_object_unref(UnsafeMutableRawPointer(sink))
            self.motionSinkElement = nil
        }
        if let shmSink = shmSinkElement {
            gst_object_unref(UnsafeMutableRawPointer(shmSink))
            self.shmSinkElement = nil
        }
        // Release detection box (balances passRetained in startPipeline).
        if let box = retainedDetectionBox {
            Unmanaged<DetectionStream>.fromOpaque(box).release()
            retainedDetectionBox = nil
        }

        // Release motion box (balances passRetained in startPipeline).
        if let box = retainedMotionBox {
            Unmanaged<MotionStream>.fromOpaque(box).release()
            retainedMotionBox = nil
        }
    }

    /// Non-blocking bus poll. Returns a ReconnectTrigger if an EOS or ERROR
    /// message is available, nil if the bus is clean.
    ///
    private func pollBus() -> ReconnectTrigger? {
        guard let pipeline else { return nil }
        var message: UnsafeMutablePointer<CChar>? = nil
        let result = sev_gst_bus_pop_error(pipeline, &message)
        switch result {
        case 1:
            let msg: String
            if let m = message {
                msg = String(cString: m)
                g_free(m)
            } else {
                msg = "unknown error"
            }

            return .error(msg)
        case 2:
            return .eos
        default:
            return nil
        }
    }

    // MARK: Private — pipeline construction

    /// Resolve the tracker config path from the TRACKER_VARIANT env var.
    ///
    /// Accepted values: nvdcf (default), nvsort, nvdeepsort.
    private func trackerConfigPath() throws -> String {
        let rawVariant: String
        if let ptr = getenv("TRACKER_VARIANT") {
            rawVariant = String(cString: ptr).lowercased()
        } else {
            rawVariant = "nvdcf"
        }

        switch rawVariant {
        case "nvsort":
            logger.info("Tracker variant: NvSORT (Kalman-only, no visual features)", metadata: [
                "trackerConfig": "/app/tracker_config_nvsort.yml",
            ])
            return "/app/tracker_config_nvsort.yml"
        case "nvdeepsort":
            logger.info("Tracker variant: NvDeepSORT (ResNet50 ReID CNN, Market-1501)", metadata: [
                "trackerConfig": "/app/tracker_config_nvdeepsort.yml",
            ])
            return "/app/tracker_config_nvdeepsort.yml"
        case "nvdcf", "":
            if trackerEvidenceObserve {
                let materialization = try TrackerEvidenceConfigMaterializer.materialize(
                    basePath: "/app/tracker_config.yml",
                    effectivePath: "/tmp/sev-tracker-observe.yml"
                )
                logger.info("Tracker observer config materialized", metadata: [
                    "base_path": "\(materialization.basePath)",
                    "effective_path": "\(materialization.effectivePath)",
                    "base_sha256": "\(materialization.baseSHA256)",
                    "effective_sha256": "\(materialization.effectiveSHA256)",
                ])
                return materialization.effectivePath
            }
            logger.info("Tracker variant: NvDCF (visual features + DCF correlation filter)", metadata: [
                "trackerConfig": "/app/tracker_config.yml",
            ])
            return "/app/tracker_config.yml"
        default:
            logger.warning(
                "Unknown TRACKER_VARIANT — falling back to nvdcf",
                metadata: ["TRACKER_VARIANT": "\(rawVariant)"]
            )
            return "/app/tracker_config.yml"
        }
    }

    /// Build the unified GStreamer pipeline description string.
    ///
    /// One selected source/decode prefix → tee → three unchanged branches.
    ///
    /// Branch 1 (inference): non-leaky queue → nvstreammux → nvinfer → nvtracker → fakesink.
    ///   Detection metadata exits via pad probe on nvtracker src pad.
    ///   Non-leaky: dropping inference frames is worse than brief decoder back-pressure.
    ///   FrameLoopWatchdog (30 s) is the safety net if inference stalls.
    ///
    /// Branch 2 (motion): leaky queue → nvvideoconvert → 320×180 NV12 → appsink (motion_sink).
    ///   Always present; MOTION_DIFF_ENABLED does not gate it.
    ///
    /// Branch 3 (shm): leaky queue → nvvideoconvert → 1080p NV12 → appsink (shm_sink).
    ///   Gated on SHM_RING_ENABLED=1.
    ///
    /// Property names verified empirically via gst-inspect-1.0 on DeepStream 7.1
    ///:
    ///   nvstreammux:    buffer-pool-size  (not pool-size)
    ///   nvvideoconvert: output-buffers    (not pool-size; min-buffers does not exist)
    ///   nvv4l2decoder:  num-extra-surfaces
    private func buildPipelineString() throws -> String {
        let url = stream.url
        let trackerConfig = try trackerConfigPath()
        let poolSize = envInt("MOTION_DIFF_POOL_SIZE", default: 4)
        let shmRingEnabled = Constants.shmRingEnabled
        let sourcePrefix = rtspSourceConfiguration.pipelinePrefix(url: url)

        // Branch 3: SHM full-res NV12 appsink.
        // NV12 is VIC-native on L4T r36.5 — requesting RGB causes NvVicCompose failure.
        // The C shim converts NV12→RGB in software. See MotionDiffReader.swift comment history.
        let shmBranch: String
        if shmRingEnabled {
            shmBranch = """
            t. ! queue max-size-buffers=2 leaky=downstream \
               ! nvvideoconvert nvbuf-memory-type=0 output-buffers=\(poolSize) \
               ! capsfilter caps=video/x-raw,format=NV12,width=1920,height=1080 \
               ! appsink name=shm_sink emit-signals=true sync=false drop=true max-buffers=2
            """
        } else {
            shmBranch = ""
        }

        let inferenceBranch = try DeepStreamInferenceChainDescription.build(
            sourcePrefix: "t.",
            muxName: "m",
            trackerName: "sev_tracker",
            liveSource: true,
            nvinferConfigPath: "/app/nvinfer_config.txt",
            trackerConfigPath: trackerConfig,
            trackerLibraryPath: "/opt/nvidia/deepstream/deepstream/lib/libnvds_nvmultiobjecttracker.so"
        )

        return """
        \(sourcePrefix) \
        \(inferenceBranch) \
        t. ! queue max-size-buffers=2 leaky=downstream \
           ! nvvideoconvert nvbuf-memory-type=0 output-buffers=\(poolSize) \
           ! capsfilter caps=video/x-raw,format=NV12,width=320,height=180 \
           ! appsink name=motion_sink emit-signals=false sync=false max-buffers=2 drop=true \
        \(shmBranch)
        """
    }

    private func setupPluginEnvironment() {
        let pluginPaths = [
            "/usr/lib/gstreamer-1.0",
            "/usr/share/nvidia-container-passthrough/usr/lib/aarch64-linux-gnu/gstreamer-1.0",
            "/usr/lib/aarch64-linux-gnu/gstreamer-1.0",
        ]
        let currentPluginPath: String = {
            guard let ptr = getenv("GST_PLUGIN_PATH") else { return "" }
            return String(cString: ptr)
        }()
        var combined = currentPluginPath
        for path in pluginPaths where !combined.contains(path) {
            combined = combined.isEmpty ? path : "\(combined):\(path)"
        }
        setenv("GST_PLUGIN_PATH", combined, 1)
        setenv("GST_PLUGIN_SCANNER", "", 1)
        setenv("GST_REGISTRY_UPDATE", "yes", 1)
    }

    private func scanPluginPaths() {
        let pluginPaths = [
            "/usr/lib/gstreamer-1.0",
            "/usr/share/nvidia-container-passthrough/usr/lib/aarch64-linux-gnu/gstreamer-1.0",
            "/usr/lib/aarch64-linux-gnu/gstreamer-1.0",
        ]
        for path in pluginPaths {
            let found = sev_gst_registry_scan_path(path)
            logger.info("GStreamer plugin scan", metadata: [
                "path": "\(path)",
                "pluginsFound": "\(found)",
            ])
        }
    }

    // MARK: Private — env helpers

    private func envInt(_ key: String, `default` fallback: Int) -> Int {
        guard let ptr = getenv(key), let v = Int(String(cString: ptr)) else { return fallback }
        return v
    }

    private func envString(_ key: String, `default` fallback: String) -> String {
        guard let ptr = getenv(key) else { return fallback }
        return String(cString: ptr)
    }

    private func envBool(_ key: String, `default` fallback: Bool) -> Bool {
        guard let ptr = getenv(key) else { return fallback }
        let v = String(cString: ptr).lowercased()
        return v == "1" || v == "true" || v == "yes" || v == "on"
    }
}

// MARK: - GStreamerReader (Sendable wrapper — detection + motion)

/// `Sendable` wrapper that exposes both the detection stream and the motion stream.
///
/// This is the primary public surface used by Detector.swift. The motion stream
/// was previously owned by MotionDiffReaderWrapper; it now lives here because both
/// streams share the same GStreamer pipeline (T-merge).
struct GStreamerReader: Sendable {
    private let reader: UnifiedPipelineReader

    init(
        stream: StreamConfig,
        trackerEvidenceMode: TrackerEvidenceMode = .off,
        rawRTPCorrelationMode: RawRTPCorrelationMode = .off,
        overlayIdentityMode: OverlayIdentityMode = .off
    ) {
        self.reader = UnifiedPipelineReader(
            stream: stream,
            trackerEvidenceObserve: trackerEvidenceMode == .observe,
            rawRTPCorrelationObserve: rawRTPCorrelationMode == .observe
                || overlayIdentityMode == .shadow
        )
    }

    /// Ask the motion tap for one extra owned-luma sample. The detector uses
    /// this only through the bounded scene-validity confirmation scheduler;
    /// the C shim coalesces concurrent requests and leaves periodic cadence
    /// unchanged.
    func requestSceneValiditySample() {
        sev_scene_luma_request_sample()
    }

    /// Start the unified pipeline with automatic EOS/error reconnect.
    ///
    /// Returns (detectionStream, motionStream). Both streams are long-lived and
    /// survive reconnect cycles — existing subscribers need not re-subscribe.
    ///
    /// - Parameter onTeardown: Called after each pipeline teardown (reconnect path).
    ///   Pass `triggerEngine.clearTrackState` to flush stale track IDs.
    func startWithReconnect(
        fpsGauge: GaugeMetric,
        reconnectsCounter: CounterMetric,
        onCycleStart: @escaping @Sendable () -> Void,
        onTeardown: (@Sendable () async -> Void)? = nil
    ) async throws -> (
        detections: AsyncStream<DetectionFrame>,
        motion: AsyncStream<MotionEvent>,
        sceneLuma: AsyncStream<SceneLumaFrame>,
        imageQualityLuma: AsyncStream<SceneLumaFrame>
    ) {
        try await reader.runWithReconnect(
            fpsGauge: fpsGauge,
            reconnectsCounter: reconnectsCounter,
            onCycleStart: onCycleStart,
            onTeardown: onTeardown
        )
    }

    /// Build the SHM capture callbacks suitable for injecting into TriggerEngine.
    ///
    /// Returns (shmCaptureStart, shmCaptureFinalize) when SHM_RING_ENABLED=1 and
    /// the ShmRingWriter was created successfully; returns (nil, nil) otherwise.
    func makeShmCallbacks() async -> (
        start: (@Sendable (String, UInt64) -> Bool)?,
        finalize: (@Sendable () -> String?)?
    ) {
        guard Constants.shmRingEnabled else { return (nil, nil) }
        guard let writer = await reader.shmWriter else { return (nil, nil) }
        let startFn: @Sendable (String, UInt64) -> Bool = { uuid, startNs in
            writer.startCapture(triggerUUID: uuid, startNs: startNs)
        }
        let finalizeFn: @Sendable () -> String? = {
            writer.finalizeCapture()
        }
        return (startFn, finalizeFn)
    }

    /// Stop the reconnect loop and finish both streams.
    func stopReconnecting() async {
        await reader.stopReconnecting()
    }
}

// MARK: - GStreamerError

enum GStreamerError: Error, CustomStringConvertible {
    case parseFailed(String)
    case elementNotFound(String)
    case stateChangeFailed(String)
    case notStarted

    var description: String {
        switch self {
        case .parseFailed(let m): return "GStreamer parse failed: \(m)"
        case .elementNotFound(let n): return "GStreamer element not found: \(n)"
        case .stateChangeFailed(let s): return "GStreamer state change failed: \(s)"
        case .notStarted: return "GStreamer pipeline not started"
        }
    }
}
