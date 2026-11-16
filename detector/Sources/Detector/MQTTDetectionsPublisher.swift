// MQTTDetectionsPublisher.swift
// dual-publish the detections stream to MQTT beside SSE.
//
// The detection loop's encoded frame string (DetectionBroadcaster.encodeFrame
// output — the SAME bytes the SSE clients receive) is teed here and published
// to the mosquitto broker on the Nano:
//
//   sev/camera/detections            per-frame JSON, QoS 0, not retained
//   sev/camera/state/scene_validity  retained; frame's scene_validity block,
//                                     republished only when it changes
//   sev/camera/state/image_quality   retained; observer-only view usability,
//                                     republished only when it changes
//   sev/camera/state/zones_ack       retained; exact ZoneSpec acknowledgement,
//                                     republished only when it changes
//   sev/camera/health/detector       retained "online" on connect; the LWT
//                                     publishes retained "offline" on session
//                                     death, and a clean shutdown publishes
//                                     "offline" explicitly (a graceful MQTT
//                                     DISCONNECT discards the will)
//
// Dark by default: nothing is constructed unless DETECTIONS_MQTT=1. The SSE
// path is untouched either way.
//
// The detection loop NEVER blocks on the broker: `enqueue` is a nonisolated,
// synchronous yield into an AsyncStream with .bufferingNewest(4) — the same
// slow-consumer semantics the SSE path applies per client
// (DetectionBroadcaster.subscribe) — so a stalled or absent broker only drops
// stale frames. All connect/reconnect/publish awaiting happens on this actor's
// own `run()` task, with capped exponential backoff (1 s → 30 s, mirroring the
// notifier's reconnect policy).
//
// Health-topic semantics are deliberately thin: the LWT
// is a faster *supplement* for consumers; the notifier's 30 s stale-frame
// timer remains the liveness authority. No timestamps, no pipeline state —
// just "online"/"offline".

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

/// Env-driven configuration for the MQTT dual-publish leg.
///
///   DETECTIONS_MQTT    "1" enables the publisher (default: off — Phase 1 dark)
///   MQTT_BROKER_HOST   broker host (default 127.0.0.1 — same-host mosquitto)
///   MQTT_BROKER_PORT   broker port (default 1883)
///   MQTT_TOPIC_PREFIX  topic prefix (default "sev/camera", i.e.
///                      <prefix>/<camera>; the notifier uses the same names)
///   MQTT_CLIENT_ID     broker session identity (default
///                      "sev-detector"). Client IDs are session keys:
///                      the broker takes over — disconnects — an existing
///                      session when a new client connects with the same ID,
///                      firing that session's LWT. A future shadow/canary
///                      detector must therefore run with its own
///                      MQTT_CLIENT_ID, or it would evict the production
///                      publisher and retain "offline" on the health topic —
///                      AND its own MQTT_TOPIC_PREFIX (e.g.
///                      sev/camera-shadow): a unique ID alone still
///                      publishes detections/state/LWT onto the production
///                      topics the notifier consumes after cutover.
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

    /// Returns nil unless DETECTIONS_MQTT=1 — the publisher must not exist,
    /// let alone dial, when the flag is off.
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

/// Actor that owns the detector's MQTT session: bounded frame buffering,
/// connect with LWT, retained state-on-change, reconnect with capped backoff.
///
/// Lifecycle:
///   - Construct when `MQTTDetectionsConfig.fromEnvironment()` is non-nil.
///   - Pass to DetectionBroadcaster (which tees each encoded frame via
///     `enqueue`) and start ONE `run()` task.
///   - `finish()` (called from DetectionBroadcaster.stop) ends the stream;
///     run() then publishes retained "offline" and disconnects.
actor MQTTDetectionsPublisher {

    /// One frame's worth of work: the exact SSE payload string plus the
    /// snapshot the encoder already read, from which the retained state
    /// topics are derived.
    struct Payload: Sendable {
        let frameJSON: String
        let sceneValidity: SceneValiditySnapshot?
        let imageQuality: ImageQualitySnapshot?
    }

    private let logger: Logger
    private let config: MQTTDetectionsConfig
    private let frames: AsyncStream<Payload>
    private nonisolated let framesContinuation: AsyncStream<Payload>.Continuation

    // Retained-state change tracking. The struct compare is a cheap pre-filter;
    // the serialized string compare is the publish authority (sortedKeys makes
    // it deterministic). All are cleared on every (re)connect so a broker that
    // lost its retained store converges on the next frame.
    private var lastSceneValiditySnapshot: SceneValiditySnapshot?
    private var lastSceneValidityPayload: String?
    private var lastZonesAckPayload: String?
    private var lastImageQualitySnapshot: ImageQualitySnapshot?
    private var lastImageQualityPayload: String?

    init(config: MQTTDetectionsConfig) {
        self.logger = Logger(label: "MQTTDetectionsPublisher")
        self.config = config
        // Mirror the SSE per-client policy: keep the newest 4 frames, drop the
        // oldest beyond that. A wedged broker session can therefore never grow
        // memory or delay the detection loop.
        let (stream, continuation) = AsyncStream<Payload>.makeStream(
            bufferingPolicy: .bufferingNewest(4)
        )
        self.frames = stream
        self.framesContinuation = continuation
    }

    // MARK: Detection-loop API (nonisolated, non-blocking)

    /// Tee one encoded frame. Called by DetectionBroadcaster.distribute with
    /// the same string it yields to SSE clients. Synchronous and lock-free
    /// from the caller's perspective; drops (and counts) the oldest buffered
    /// frame when the publisher is behind.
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

    /// Finish the frame stream (pipeline stop). run() drains, publishes
    /// retained "offline", and disconnects.
    nonisolated func finish() {
        framesContinuation.finish()
    }

    // MARK: Publisher loop

    /// Runs for the life of the process: connect (LWT retained "offline",
    /// then retained "online"), publish frames as they arrive, reconnect with
    /// capped backoff on any failure. Frames arriving while disconnected are
    /// shed by the bounded buffer — QoS 0 newest-wins end to end.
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
            // Republish retained state on every (re)connect: cheap, and heals
            // a broker restart that lost its persisted retained store.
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
                    // Stream finished (pipeline stop / task cancelled): the
                    // session is going away on purpose, so mark the detector
                    // offline explicitly — a clean DISCONNECT discards the LWT.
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
                    // This frame is shed (QoS 0 spirit) and the session is
                    // rebuilt. Backoff applies before the reconnect attempt.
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

    /// Publish the retained scene_validity / zones_ack topics when — and only
    /// when — their serialized value differs from the last published one. The
    /// snapshot is the same value encodeFrame embeds in the frame payload;
    /// zones_ack is its zone_spec block (the detector's exact ZoneSpec
    /// acknowledgement). Errors propagate so a broken session tears down and
    /// the reconnect path republishes both.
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
