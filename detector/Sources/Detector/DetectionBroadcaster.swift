// DetectionBroadcaster.swift
// Encodes each detection frame once (DetectionFramePayloadEncoder) and fans the
// JSON string out to SSE subscribers and, when enabled, the MQTT publisher.
// Each SSE subscriber retains the newest four frames; a slow client loses
// frames rather than holding up the detection loop.
//
// Payload fields worth knowing:
//   - "trackId" is absent until the tracker assigns an ID; IDs start at 0.
//   - "global_change": true appears only during a lighting-change episode;
//     the field is absent otherwise.
//   - "trackerEvidence" is appended only in TRACKER_EVIDENCE_MODE=observe, and
//     omitted when the frame carried no NvDsFrameMeta. Tracker IDs there are
//     decimal strings so JavaScript keeps the full UInt64 range.
//   - "ptsNs" is -1 when the buffer had no PTS. "rtpTimestamp90k" is derived
//     from ptsNs, not read from an RTP header, and must not be used to match
//     frames to RTP packets.

import DetectorCore
import Logging

#if canImport(FoundationEssentials)
    internal import FoundationEssentials
#else
    internal import Foundation
#endif

// MARK: - DetectionClientID

/// Identifies one SSE subscriber.
struct DetectionClientID: Hashable, Sendable {
    let value: UInt64
}

// MARK: - DetectionBroadcaster

/// The detection loop calls `distribute(_:)` per frame. Each SSE connection
/// calls `subscribe()` and must call `unsubscribe(id:)` when it closes.
actor DetectionBroadcaster {

    private let logger: Logger

    private var nextClientID: UInt64 = 0
    private var clients: [DetectionClientID: AsyncStream<String>.Continuation] = [:]

    private let globalChangeGuard: GlobalChangeGuard?
    private let sceneValidityChecker: SceneValidityChecker?
    private let imageQualityMonitor: ImageQualityMonitor?

    /// Receives the same encoded string as SSE. `enqueue` is nonisolated and
    /// yields into a bufferingNewest(4) stream without awaiting the broker.
    private let mqttPublisher: MQTTDetectionsPublisher?

    private let trackerEvidenceMode: TrackerEvidenceMode
    private let overlayIdentityMode: OverlayIdentityMode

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

    /// Awaits snapshots from the guard and the two checkers (each an actor
    /// hop), encodes once, then yields to every subscriber without waiting.
    func distribute(_ frame: DetectionFrame) async {
        // Skip encoding only when nothing would receive the frame.
        guard !clients.isEmpty || mqttPublisher != nil else { return }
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
        // The snapshots feed the publisher's retained state topics.
        mqttPublisher?.enqueue(
            frameJSON: json,
            sceneValidity: sceneValidity,
            imageQuality: imageQuality
        )
    }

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

    func unsubscribe(id: DetectionClientID) {
        clients[id]?.finish()
        clients.removeValue(forKey: id)

        logger.info("Detection WebSocket client unsubscribed", metadata: [
            "clientID": "\(id.value)",
            "remaining": "\(clients.count)",
        ])
    }

    /// Finishes every subscriber stream and the MQTT frame stream.
    func stop() {
        for continuation in clients.values {
            continuation.finish()
        }
        clients.removeAll()
        // The publisher then sends its retained "offline" and disconnects.
        mqttPublisher?.finish()
        logger.info("Detection broadcaster stopped")
    }

}
