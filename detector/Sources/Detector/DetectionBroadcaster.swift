// DetectionBroadcaster.swift
// Fan-out actor that distributes detection frames to N WebSocket clients.
//
// Design mirrors MJPEGSidecar: a per-client continuation map. The caller
// (runStreamDetectionLoop) is the SOLE consumer of DetectionStream and calls
// distribute(_:) on each frame. This avoids the dual-consumer problem that
// would arise from giving the broadcaster its own background loop over the
// same AsyncStream.
//
// Slow clients get stale frames dropped (AsyncStream bufferingNewest(4) per
// client). A slow client CANNOT block the detector: distribute() yields to
// each client's per-client AsyncStream continuation without awaiting delivery.
//
// WebSocket message schema (JSON):
//   {
//     "frameNum": 42,
//     "ptsNs": 1234567890,
//     "rtpTimestamp90k": 111111111,
//     "timestampMs": 1713301234567,
//     "detections": [
//       {"classId": 2, "confidence": 0.87, "x": 100, "y": 200,
//        "w": 150, "h": 80, "trackId": 3}
//     ],                      ← "trackId" is ABSENT while the tracker has not
//                               assigned an ID; IDs start at 0
//     "global_change": true   ← present and true ONLY during a lighting-change episode
//   }
//
// global_change field (lightning guard):
//   When GlobalChangeGuard is wired in and reports an active episode (IR-cut
//   day/night flip, headlight sweep, cloud cover swing), "global_change":true
//   is appended to the JSON payload.  The field is ABSENT (not false) when the
//   guard is inactive or when no guard is configured.  The notifier codes
//   defensively: absent = normal operation.
//
// trackerEvidence block:
//   {
//     "trackerEvidence": {
//       "bInferDone": true,
//       "objects": [
//         {"trackId": "3", "classId": 1, "detectorConfidence": 0.8700,
//          "trackerConfidence": 0.9100, "detectedThisFrame": true,
//          "trackerBbox": {"x":100,"y":200,"w":150,"h":80},
//          "detectorBbox": {"x":101,"y":199,"w":149,"h":82}}
//       ]
//     }
//   }
//   Appended (additively, at the end) ONLY in observe mode. One entry per
//   NvDsObjectMeta. detectedThisFrame=false means no detector association; it
//   does not classify tracker state as ACTIVE/INACTIVE. The legacy detections
//   array is unchanged in both modes. Fail-closed: the whole block is omitted
//   when the frame carried no NvDsFrameMeta (bInferDone unavailable). Tracker
//   IDs are decimal strings so JavaScript preserves the full UInt64 range.
//
// rtpTimestamp90k is the legacy ptsNs * 90 / 1_000_000 diagnostic. It is -1
// when ptsNs is -1. It is NOT a raw RTP-header timestamp and must never enable
// zero-calibration matching or authorize a box draw. In
// OVERLAY_IDENTITY_MODE=shadow, schema v2 adds an atomically paired relay epoch
// and raw source RTP timestamp when valid, or an explicit unavailable/invalid
// status without the tuple. Shadow mode never authorizes rendering.
//
// ptsNs is -1 when the buffer carried no GStreamer PTS (GST_CLOCK_TIME_NONE).
// timestampMs is wall-clock milliseconds at probe time (Swift side).
//
import DetectorCore
import Logging

#if canImport(FoundationEssentials)
    internal import FoundationEssentials
#else
    internal import Foundation
#endif

// MARK: - GlobalChangeGuard access helper

// The broadcaster needs a non-isolated snapshot of the guard's `isActive`
// flag so it can include "global_change":true in the SSE payload.
// Because `isActive` is actor-isolated, we retrieve it in `distribute()`
// which is itself actor-isolated, then pass the Bool into the pure
// `encodeFrame(_:globalChange:)` helper.
// No await is needed here — we read the cached Bool value inside the actor.

// MARK: - DetectionClientID

/// Opaque per-WebSocket-client identifier.
struct DetectionClientID: Hashable, Sendable {
    let value: UInt64
}

// MARK: - DetectionBroadcaster

/// Actor that receives detection frames from the detection loop and fans them
/// out as JSON to N WebSocket clients.
///
/// The caller (runStreamDetectionLoop) is the sole consumer of DetectionStream.
/// On each frame it calls `distribute(_:)`, which serialises the frame to JSON
/// and yields it to every subscribed client's per-client AsyncStream.
///
/// Lifecycle:
///   - Create before the pipeline starts.
///   - Each WebSocket connection calls `subscribe()` and receives an
///     `AsyncStream<String>` of JSON messages.
///   - The handler MUST call `unsubscribe(id:)` when the connection closes.
///   - `stop()` finishes all client streams.
actor DetectionBroadcaster {

    private let logger: Logger

    // MARK: Client registry

    private var nextClientID: UInt64 = 0
    private var clients: [DetectionClientID: AsyncStream<String>.Continuation] = [:]

    // MARK: Lightning guard

    /// When set, the broadcaster checks isActive on each distribute() call and
    /// includes "global_change":true in the SSE JSON when an episode is active.
    private let globalChangeGuard: GlobalChangeGuard?
    private let sceneValidityChecker: SceneValidityChecker?
    private let imageQualityMonitor: ImageQualityMonitor?

    // MARK: MQTT dual-publish 

    /// When set (DETECTIONS_MQTT=1), every encoded frame string — the exact
    /// bytes yielded to SSE clients — is also teed to the MQTT publisher.
    /// enqueue is nonisolated and non-blocking (bufferingNewest(4)), so a
    /// stalled broker can never block distribute() or the detection loop.
    private let mqttPublisher: MQTTDetectionsPublisher?

    // MARK: Tracker-evidence observer

    /// In `.observe` mode each frame payload gains the additive
    /// "trackerEvidence" block. In `.off` mode the encoded bytes are identical
    /// to a build without the observer — the feature ships dark.
    private let trackerEvidenceMode: TrackerEvidenceMode
    private let overlayIdentityMode: OverlayIdentityMode

    // MARK: Init

    init(
        globalChangeGuard: GlobalChangeGuard? = nil,
        sceneValidityChecker: SceneValidityChecker? = nil,
        imageQualityMonitor: ImageQualityMonitor? = nil,
        mqttPublisher: MQTTDetectionsPublisher? = nil,
        trackerEvidenceMode: TrackerEvidenceMode = .off,
        overlayIdentityMode: OverlayIdentityMode = .off
    ) {
        self.logger = Logger(label: "DetectionBroadcaster")
        self.globalChangeGuard = globalChangeGuard
        self.sceneValidityChecker = sceneValidityChecker
        self.imageQualityMonitor = imageQualityMonitor
        self.mqttPublisher = mqttPublisher
        self.trackerEvidenceMode = trackerEvidenceMode
        self.overlayIdentityMode = overlayIdentityMode
    }

    // MARK: Public API

    /// Distribute one detection frame to all subscribed WebSocket clients.
    ///
    /// Called from the detection loop on every frame. Non-blocking: each client
    /// continuation uses .bufferingNewest(4) so stale frames are dropped
    /// without blocking the caller.
    ///
    /// If a GlobalChangeGuard is wired in and its episode is active, the JSON
    /// payload includes "global_change":true so downstream consumers (notifier,
    /// dashboard) can distinguish lighting-change frames from real motion.
    func distribute(_ frame: DetectionFrame) async {
        // With MQTT dual-publish enabled the frame must be encoded even when
        // no SSE client is subscribed; without it, keep the original
        // no-clients fast path.
        guard !clients.isEmpty || mqttPublisher != nil else { return }
        // Read the guard's isActive flag (actor-isolated property access).
        // This await hops to the guard's actor executor for one property read
        // and returns immediately — negligible latency vs. the per-frame SSE
        // serialisation that follows.
        let globalChange: Bool
        if let g = globalChangeGuard {
            globalChange = await g.isActive
        } else {
            globalChange = false
        }
        let sceneValidity = await sceneValidityChecker?.snapshot()
        let imageQuality = await imageQualityMonitor?.snapshot()
        let json = DetectionFramePayloadEncoder.encode(
            frame,
            globalChange: globalChange,
            sceneValidity: sceneValidity,
            imageQuality: imageQuality,
            trackerEvidenceMode: trackerEvidenceMode,
            overlayIdentityMode: overlayIdentityMode
        )
        for continuation in clients.values {
            continuation.yield(json)
        }
        // MQTT dual-publish: tee the SAME encoded string to MQTT. The
        // snapshot rides along so the publisher can derive its retained
        // state topics (scene_validity / zones_ack) without re-reading the
        // checker. Non-blocking by construction.
        mqttPublisher?.enqueue(
            frameJSON: json,
            sceneValidity: sceneValidity,
            imageQuality: imageQuality
        )
    }

    /// Subscribe a new WebSocket client. Returns (id, AsyncStream<String>).
    ///
    /// Each message is a JSON string per the schema above.
    /// The caller MUST call `unsubscribe(id:)` when the WebSocket closes.
    func subscribe() -> (id: DetectionClientID, messages: AsyncStream<String>) {
        let id = DetectionClientID(value: nextClientID)
        nextClientID &+= 1

        let (stream, continuation) = AsyncStream<String>.makeStream(
            bufferingPolicy: .bufferingNewest(4)
        )
        clients[id] = continuation

        logger.info("Detection WebSocket client subscribed", metadata: [
            "clientID": "\(id.value)",
            "total": "\(clients.count)",
        ])

        return (id, stream)
    }

    /// Unsubscribe a client and finish its AsyncStream.
    func unsubscribe(id: DetectionClientID) {
        clients[id]?.finish()
        clients.removeValue(forKey: id)

        logger.info("Detection WebSocket client unsubscribed", metadata: [
            "clientID": "\(id.value)",
            "remaining": "\(clients.count)",
        ])
    }

    /// Finish all client streams (call when the pipeline stops).
    func stop() {
        for continuation in clients.values {
            continuation.finish()
        }
        clients.removeAll()
        // End the MQTT frame stream: its run() task publishes retained
        // "offline" and disconnects.
        mqttPublisher?.finish()
        logger.info("Detection broadcaster stopped")
    }

}
