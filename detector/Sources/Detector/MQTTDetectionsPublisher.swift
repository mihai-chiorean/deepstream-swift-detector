// MQTTDetectionsPublisher.swift
// Publishes the same encoded frames the SSE clients receive to MQTT
// (enabled by DETECTIONS_MQTT=1). Topics under <prefix>:
//
//   detections            per-frame JSON, QoS 0, not retained
//   state/scene_validity  retained, republished only on change
//   state/image_quality   retained, republished only on change
//   state/zones_ack       retained, republished only on change
//   health/detector       retained "online" on connect; the LWT and a clean
//                         shutdown both leave "offline" (a graceful DISCONNECT
//                         discards the will, so shutdown publishes it itself)
//
// The health topic supplements, but does not replace, the notifier's
// stale-frame timer as the liveness signal.

import DetectorCore
import Logging
import MQTTNIO
import NIOCore

#if canImport(FoundationEssentials)
    internal import FoundationEssentials
#else
    internal import Foundation
#endif

// MARK: - Config

/// Read from DETECTIONS_MQTT, MQTT_BROKER_HOST, MQTT_BROKER_PORT,
/// MQTT_TOPIC_PREFIX and MQTT_CLIENT_ID. A second detector on the same broker
/// needs both its own client ID (a duplicate ID evicts the existing session and
/// fires its LWT) and its own topic prefix.
struct MQTTDetectionsConfig: Sendable {
    let host: String
    let port: Int
    let topicPrefix: String
    let clientID: String

    var detectionsTopic: String { "\(topicPrefix)/detections" }
    var sceneValidityTopic: String { "\(topicPrefix)/state/scene_validity" }
    var imageQualityTopic: String { "\(topicPrefix)/state/image_quality" }
    var zonesAckTopic: String { "\(topicPrefix)/state/zones_ack" }
    var healthTopic: String { "\(topicPrefix)/health/detector" }

    /// Returns nil unless DETECTIONS_MQTT=1.
    static func fromEnvironment(
        _ env: [String: String] = ProcessInfo.processInfo.environment
    ) -> MQTTDetectionsConfig? {
        guard env["DETECTIONS_MQTT"] == "1" else { return nil }
        return MQTTDetectionsConfig(
            host: env["MQTT_BROKER_HOST"] ?? "127.0.0.1",
            port: env["MQTT_BROKER_PORT"].flatMap { Int($0) } ?? 1883,
            topicPrefix: env["MQTT_TOPIC_PREFIX"] ?? "sev/camera",
            clientID: env["MQTT_CLIENT_ID"] ?? "sev-detector"
        )
    }
}

// MARK: - MQTTDetectionsPublisher

/// Owns the MQTT session. DetectionBroadcaster calls `enqueue` per frame and
/// `finish` on stop; exactly one task runs `run()`, which reconnects with
/// backoff from 1 s to 30 s.
actor MQTTDetectionsPublisher {

    /// The SSE payload plus the snapshots the retained topics derive from.
    struct Payload: Sendable {
        let frameJSON: String
        let sceneValidity: SceneValiditySnapshot?
        let imageQuality: ImageQualitySnapshot?
    }

    private let logger: Logger
    private let config: MQTTDetectionsConfig
    private let frames: AsyncStream<Payload>
    private nonisolated let framesContinuation: AsyncStream<Payload>.Continuation

    // Change tracking for retained topics: the struct compare is a pre-filter,
    // the serialized (sortedKeys) string decides. Cleared on every connect.
    private var lastSceneValiditySnapshot: SceneValiditySnapshot?
    private var lastSceneValidityPayload: String?
    private var lastZonesAckPayload: String?
    private var lastImageQualitySnapshot: ImageQualitySnapshot?
    private var lastImageQualityPayload: String?

    init(config: MQTTDetectionsConfig) {
        self.logger = Logger(label: "MQTTDetectionsPublisher")
        self.config = config
        // Same policy as each SSE client: a stalled broker drops old frames
        // and never blocks the detection loop.
        let (stream, continuation) = AsyncStream<Payload>.makeStream(
            bufferingPolicy: .bufferingNewest(4)
        )
        self.frames = stream
        self.framesContinuation = continuation
    }

    // MARK: Detection-loop API

    /// Synchronous; never waits on the broker. When the publisher is behind,
    /// the oldest buffered frame is dropped and counted.
    nonisolated func enqueue(
        frameJSON: String,
        sceneValidity: SceneValiditySnapshot?,
        imageQuality: ImageQualitySnapshot?
    ) {
        let result = framesContinuation.yield(
            Payload(
                frameJSON: frameJSON,
                sceneValidity: sceneValidity,
                imageQuality: imageQuality
            )
        )
        if case .dropped = result {
            mqttDroppedCounter.inc()
        }
    }

    /// Ends the frame stream; run() then publishes "offline" and disconnects.
    nonisolated func finish() {
        framesContinuation.finish()
    }

    // MARK: Publisher loop

    /// Connects with a retained "offline" will, publishes "online", then
    /// publishes frames until the stream finishes. Any failure reconnects;
    /// frames that arrive while disconnected are shed by the bounded buffer.
    func run() async {
        let client = MQTTClient(
            host: config.host,
            port: config.port,
            identifier: config.clientID,
            eventLoopGroupProvider: .createNew,
            configuration: .init(
                version: .v3_1_1,
                keepAliveInterval: .seconds(30),
                connectTimeout: .seconds(10)
            )
        )

        var iterator = frames.makeAsyncIterator()
        var backoff = Duration.seconds(1)
        let maxBackoff = Duration.seconds(30)
        var connectedOnce = false

        connectLoop: while !Task.isCancelled {
            do {
                _ = try await client.connect(
                    cleanSession: true,
                    will: (
                        topicName: config.healthTopic,
                        payload: ByteBuffer(string: "offline"),
                        qos: .atMostOnce,
                        retain: true
                    )
                )
                try await client.publish(
                    to: config.healthTopic,
                    payload: ByteBuffer(string: "online"),
                    qos: .atMostOnce,
                    retain: true
                )
            } catch {
                if Task.isCancelled { break connectLoop }
                mqttConnectedGauge.set(0)
                logger.warning("MQTT connect failed; retrying", metadata: [
                    "host": "\(config.host):\(config.port)",
                    "backoff": "\(backoff)",
                    "error": "\(error)",
                ])
                try? await Task.sleep(for: backoff)
                backoff = min(backoff * 2, maxBackoff)
                continue connectLoop
            }

            mqttConnectedGauge.set(1)
            if connectedOnce {
                mqttReconnectsCounter.inc()
            } else {
                connectedOnce = true
            }
            backoff = .seconds(1)
            // Republish retained state on every connect, in case the broker
            // lost its retained store.
            lastSceneValiditySnapshot = nil
            lastSceneValidityPayload = nil
            lastZonesAckPayload = nil
            lastImageQualitySnapshot = nil
            lastImageQualityPayload = nil
            logger.info("MQTT connected", metadata: [
                "host": "\(config.host):\(config.port)",
                "topic": "\(config.detectionsTopic)",
            ])

            while true {
                guard let payload = await iterator.next() else {
                    // A clean DISCONNECT discards the will, so publish
                    // "offline" explicitly.
                    try? await client.publish(
                        to: config.healthTopic,
                        payload: ByteBuffer(string: "offline"),
                        qos: .atMostOnce,
                        retain: true
                    )
                    break connectLoop
                }
                do {
                    try await publishRetainedStateIfChanged(payload.sceneValidity, client: client)
                    try await publishRetainedImageQualityIfChanged(
                        payload.imageQuality,
                        client: client
                    )
                    try await client.publish(
                        to: config.detectionsTopic,
                        payload: ByteBuffer(string: payload.frameJSON),
                        qos: .atMostOnce,
                        retain: false
                    )
                    mqttPublishedCounter.inc()
                } catch {
                    // Drop this frame and rebuild the session after backoff.
                    mqttConnectedGauge.set(0)
                    mqttDroppedCounter.inc()
                    if Task.isCancelled { break connectLoop }
                    logger.warning("MQTT publish failed; reconnecting", metadata: [
                        "backoff": "\(backoff)",
                        "error": "\(error)",
                    ])
                    try? await Task.sleep(for: backoff)
                    backoff = min(backoff * 2, maxBackoff)
                    continue connectLoop
                }
            }
        }

        mqttConnectedGauge.set(0)
        try? await client.disconnect()
        try? client.syncShutdownGracefully()
        logger.info("MQTT publisher stopped")
    }

    // MARK: Retained state

    /// Publishes scene_validity and zones_ack (its zone_spec block) only when
    /// the serialized value changed. Errors propagate so the session is rebuilt.
    private func publishRetainedStateIfChanged(
        _ snapshot: SceneValiditySnapshot?,
        client: MQTTClient
    ) async throws {
        guard let snapshot else { return }
        if snapshot == lastSceneValiditySnapshot,
           lastSceneValidityPayload != nil,
           lastZonesAckPayload != nil {
            return
        }
        lastSceneValiditySnapshot = snapshot

        let encoder = JSONEncoder()
        encoder.outputFormatting = [.sortedKeys]
        guard
            let sceneData = try? encoder.encode(snapshot),
            let scenePayload = String(data: sceneData, encoding: .utf8),
            let ackData = try? encoder.encode(snapshot.zoneSpec),
            let ackPayload = String(data: ackData, encoding: .utf8)
        else {
            logger.warning("MQTT retained-state encode failed; state topics not updated")
            return
        }

        if scenePayload != lastSceneValidityPayload {
            try await client.publish(
                to: config.sceneValidityTopic,
                payload: ByteBuffer(string: scenePayload),
                qos: .atMostOnce,
                retain: true
            )
            lastSceneValidityPayload = scenePayload
        }
        if ackPayload != lastZonesAckPayload {
            try await client.publish(
                to: config.zonesAckTopic,
                payload: ByteBuffer(string: ackPayload),
                qos: .atMostOnce,
                retain: true
            )
            lastZonesAckPayload = ackPayload
        }
    }

    private func publishRetainedImageQualityIfChanged(
        _ snapshot: ImageQualitySnapshot?,
        client: MQTTClient
    ) async throws {
        guard let snapshot else { return }
        if snapshot == lastImageQualitySnapshot, lastImageQualityPayload != nil {
            return
        }
        lastImageQualitySnapshot = snapshot
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.sortedKeys]
        guard let data = try? encoder.encode(snapshot),
              let payload = String(data: data, encoding: .utf8) else {
            logger.warning("MQTT image-quality encode failed; retained state not updated")
            return
        }
        guard payload != lastImageQualityPayload else { return }
        try await client.publish(
            to: config.imageQualityTopic,
            payload: ByteBuffer(string: payload),
            qos: .atMostOnce,
            retain: true
        )
        lastImageQualityPayload = payload
    }
}
