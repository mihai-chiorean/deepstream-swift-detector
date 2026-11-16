// HTTPServer.swift
// Plain HTTP/1.1 API on port 9090: metrics, health/readiness, zone status and
// reload, the SSE detection stream, VLM descriptions and the SHM capture
// registry. Video is served by go2rtc, not by the detector.

import DetectorCore
import Hummingbird
import Logging
import NIOCore
import HTTPTypes

#if canImport(FoundationEssentials)
    internal import FoundationEssentials
#else
    internal import Foundation
#endif

// MARK: - DetectorState

/// Shared mutable state that the HTTP server reads from the detection pipeline.
actor DetectorState: Sendable {
    struct Readiness: Sendable {
        let ready: Bool
        let expectedStreams: Int
        let recentStreams: Int
        let staleStreams: [String]
    }

    private(set) var detectionBroadcaster: DetectionBroadcaster?
    private var frameReadiness: StreamReadinessTracker

    init(expectedStreams: [String]) {
        self.frameReadiness = StreamReadinessTracker(expectedStreams: expectedStreams)
    }

    func setDetectionBroadcaster(_ broadcaster: DetectionBroadcaster) {
        self.detectionBroadcaster = broadcaster
    }

    func recordFrame(stream: String, at instant: ContinuousClock.Instant = .now) {
        frameReadiness.recordFrame(stream: stream, at: instant)
    }

    func readiness(maxFrameAge: Duration = .seconds(15)) -> Readiness {
        let snapshot = frameReadiness.snapshot(at: .now, maxFrameAge: maxFrameAge)
        return Readiness(
            ready: detectionBroadcaster != nil && snapshot.hasRecentFramesForAllStreams,
            expectedStreams: snapshot.expectedStreams,
            recentStreams: snapshot.recentStreams,
            staleStreams: snapshot.staleStreams
        )
    }
}

private struct DetectorHealthResponse: Encodable {
    let status: String
    let timestamp: String
    let expectedStreams: Int
    let recentStreams: Int
    let staleStreams: [String]
    let zoneSpec: ZoneSpecAcknowledgement
    let sceneValidity: SceneValiditySnapshot
    let imageQuality: ImageQualitySnapshot

    enum CodingKeys: String, CodingKey {
        case status
        case timestamp
        case expectedStreams = "expected_streams"
        case recentStreams = "recent_streams"
        case staleStreams = "stale_streams"
        case zoneSpec = "zone_spec"
        case sceneValidity = "scene_validity"
        case imageQuality = "image_quality"
    }
}

private struct SceneSampleRequestResponse: Encodable {
    let requested: Bool
    let previousSampledAtMonotonicSeconds: Double?

    enum CodingKeys: String, CodingKey {
        case requested
        case previousSampledAtMonotonicSeconds = "previous_sampled_at_monotonic_seconds"
    }
}

// MARK: - AllOriginsMiddleware

struct AllOriginsMiddleware<Context: RequestContext>: RouterMiddleware {
    func handle(
        _ request: Request,
        context: Context,
        next: (Request, Context) async throws -> Response
    ) async throws -> Response {
        var response = try await next(request, context)
        response.headers[.accessControlAllowOrigin] = "*"
        response.headers[.accessControlAllowMethods] = "GET, POST, DELETE, OPTIONS"
        response.headers[.accessControlAllowHeaders] = "Content-Type"
        return response
    }
}

// MARK: - SSE event type

/// One item of the merged SSE writer stream: an encoded frame or a keepalive.
private enum SSEEvent: Sendable {
    case data(String)
    case keepalive
}

/// Escapes only the characters RFC 8259 requires inside a JSON string.
private func jsonEscape(_ s: String) -> String {
    var out = ""
    out.reserveCapacity(s.utf8.count)
    for ch in s.unicodeScalars {
        switch ch.value {
        case 0x22: out += "\\\"" // "
        case 0x5C: out += "\\\\" // \
        case 0x08: out += "\\b"
        case 0x0C: out += "\\f"
        case 0x0A: out += "\\n"
        case 0x0D: out += "\\r"
        case 0x09: out += "\\t"
        case 0..<0x20:
            out += String(format: "\\u%04x", ch.value)
        default:
            out.unicodeScalars.append(ch)
        }
    }
    return out
}

// MARK: - Router builder

func buildRouter(
    state: DetectorState,
    metrics: MetricsRegistry,
    vlmClient: VLMClient,
    shmRegistry: ShmCaptureRegistry,
    sceneZonesStore: SceneZonesStore,
    sceneValidityChecker: SceneValidityChecker,
    imageQualityMonitor: ImageQualityMonitor
) -> Router<BasicRequestContext> {

    let router = Router(context: BasicRequestContext.self)
    router.middlewares.add(AllOriginsMiddleware())

    router.get("metrics") { _, _ -> Response in
        let body = metrics.render()
        var headers = HTTPFields()
        headers[.contentType] = "text/plain; version=0.0.4; charset=utf-8"
        return Response(
            status: .ok,
            headers: headers,
            body: ResponseBody(byteBuffer: ByteBuffer(string: body))
        )
    }

    // Health and readiness both report frame flow.
    @Sendable func healthResponse() async throws -> Response {
        let readiness = await state.readiness()
        let validity = await sceneValidityChecker.snapshot()
        let imageQuality = await imageQualityMonitor.snapshot()
        let payload = DetectorHealthResponse(
            status: readiness.ready && validity.level == .valid ? "ready" : "degraded",
            timestamp: Date().ISO8601Format(),
            expectedStreams: readiness.expectedStreams,
            recentStreams: readiness.recentStreams,
            staleStreams: readiness.staleStreams,
            zoneSpec: sceneZonesStore.acknowledgement(),
            sceneValidity: validity,
            imageQuality: imageQuality
        )
        let json = try JSONEncoder().encode(payload)
        var headers = HTTPFields()
        headers[.contentType] = "application/json"
        return Response(
            status: readiness.ready ? .ok : .serviceUnavailable,
            headers: headers,
            body: ResponseBody(byteBuffer: ByteBuffer(bytes: json))
        )
    }
    router.get("health") { _, _ async throws -> Response in try await healthResponse() }
    router.get("healthz") { _, _ async throws -> Response in try await healthResponse() }
    router.get("readyz") { _, _ async throws -> Response in try await healthResponse() }

    // Zone reload is explicit and monotonic: SceneZonesStore rejects a file
    // whose revision is not newer than the loaded one.
    router.get("api/zones/status") { _, _ async throws -> Response in
        let payload = await sceneValidityChecker.snapshot()
        let json = try JSONEncoder().encode(payload)
        var headers = HTTPFields()
        headers[.contentType] = "application/json"
        return Response(
            status: .ok,
            headers: headers,
            body: ResponseBody(byteBuffer: ByteBuffer(bytes: json))
        )
    }
    router.get("api/zones/registration") { _, _ async throws -> Response in
        let report = await sceneValidityChecker.registrationReport()
        let json = try JSONEncoder().encode(report)
        var headers = HTTPFields()
        headers[.contentType] = "application/json"
        return Response(
            status: .ok,
            headers: headers,
            body: ResponseBody(byteBuffer: ByteBuffer(bytes: json))
        )
    }
    router.post("api/zones/registration/sample") { _, _ async throws -> Response in
        let previous = await sceneValidityChecker.snapshot().sampledAtMonotonicSeconds
        let requested = await sceneValidityChecker.requestImmediateSample()
        let payload = SceneSampleRequestResponse(
            requested: requested,
            previousSampledAtMonotonicSeconds: previous
        )
        let json = try JSONEncoder().encode(payload)
        var headers = HTTPFields()
        headers[.contentType] = "application/json"
        return Response(
            status: requested ? .accepted : .serviceUnavailable,
            headers: headers,
            body: ResponseBody(byteBuffer: ByteBuffer(bytes: json))
        )
    }
    router.post("api/zones/reload") { _, _ async throws -> Response in
        let previous = sceneZonesStore.acknowledgement()
        do {
            let ack = try sceneZonesStore.reload()
            let payload: SceneValiditySnapshot
            if ack.contentSha256 != previous.contentSha256 {
                let updatedZones = sceneZonesStore.snapshot()
                payload = await sceneValidityChecker.updateZoneSpec(updatedZones)
                await imageQualityMonitor.updateZoneSpec(updatedZones)
            } else {
                payload = await sceneValidityChecker.snapshot()
            }
            let json = try JSONEncoder().encode(payload)
            var headers = HTTPFields()
            headers[.contentType] = "application/json"
            return Response(
                status: .ok,
                headers: headers,
                body: ResponseBody(byteBuffer: ByteBuffer(bytes: json))
            )
        } catch {
            let body = "{\"error\":\"\(jsonEscape(String(describing: error)))\"}"
            var headers = HTTPFields()
            headers[.contentType] = "application/json"
            return Response(
                status: .badRequest,
                headers: headers,
                body: ResponseBody(byteBuffer: ByteBuffer(string: body))
            )
        }
    }

    // Video comes from go2rtc; /stream redirects to its WHEP endpoint.
    router.get("stream") { _, _ -> Response in
        var headers = HTTPFields()
        headers[.location] = "/webrtc/relayed/whep"
        return Response(
            status: .movedPermanently,
            headers: headers,
            body: ResponseBody(byteBuffer: ByteBuffer(string: ""))
        )
    }

    // Server-Sent Events: one `data: <frame JSON>` event per detection frame,
    // plus a `: keepalive` comment every 15 s. The writer is not Sendable, so
    // only this closure writes to it; two producer tasks feed a merged stream.
    router.get("api/detections/stream") { _, _ -> Response in
        var headers = HTTPFields()
        headers[.contentType] = "text/event-stream"
        headers[.cacheControl] = "no-cache"
        // Asks nginx-style reverse proxies not to buffer the stream.
        headers[HTTPField.Name("X-Accel-Buffering")!] = "no"

        let body = ResponseBody(contentLength: nil) { writer in
            guard let broadcaster = await state.detectionBroadcaster else {
                try await writer.finish(nil)
                return
            }

            let (clientID, messageStream) = await broadcaster.subscribe()

            // A slow socket drops the oldest queued events instead of
            // growing the buffer.
            let (events, eventsCont) = AsyncStream<SSEEvent>.makeStream(
                bufferingPolicy: .bufferingNewest(8)
            )

            let fwdMessages = Task {
                for await msg in messageStream {
                    eventsCont.yield(.data(msg))
                }
                eventsCont.finish()
            }

            let fwdTicks = Task {
                while !Task.isCancelled {
                    try? await Task.sleep(nanoseconds: 15 * 1_000_000_000)
                    if Task.isCancelled { break }
                    eventsCont.yield(.keepalive)
                }
            }

            // Some proxies only report the connection open after a first byte.
            do {
                try await writer.write(ByteBuffer(string: ": connected\n\n"))

                for await ev in events {
                    switch ev {
                    case .data(let json):
                        try await writer.write(ByteBuffer(string: "data: \(json)\n\n"))
                    case .keepalive:
                        try await writer.write(ByteBuffer(string: ": keepalive\n\n"))
                    }
                }
            } catch {
                // TCP drop or client close — normal. Fall through to teardown.
            }

            fwdMessages.cancel()
            fwdTicks.cancel()
            await broadcaster.unsubscribe(id: clientID)
            try? await writer.finish(nil)
        }

        return Response(status: .ok, headers: headers, body: body)
    }

    router.get("api/vlm_descriptions") { _, _ -> Response in
        let descriptions = await vlmClient.getRecentDescriptions()
        let encoder = JSONEncoder()
        encoder.dateEncodingStrategy = .iso8601
        let wrapper = VLMDescriptionsResponse(
            count: descriptions.count,
            descriptions: descriptions
        )
        let data = (try? encoder.encode(wrapper)) ?? Data("{}".utf8)
        var headers = HTTPFields()
        headers[.contentType] = "application/json"
        return Response(
            status: .ok,
            headers: headers,
            body: ResponseBody(byteBuffer: ByteBuffer(bytes: data))
        )
    }

    router.get("api/vlm_status") { _, _ -> Response in
        let available = await vlmClient.available
        let json = "{\"available\":\(available)}"
        var headers = HTTPFields()
        headers[.contentType] = "application/json"
        return Response(
            status: .ok,
            headers: headers,
            body: ResponseBody(byteBuffer: ByteBuffer(string: json))
        )
    }

    // Live SHM capture entries, oldest first.
    router.get("api/shm") { _, _ -> Response in
        let entries = await shmRegistry.snapshot()
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.sortedKeys]
        let wrapper = ShmRegistrySnapshotResponse(
            count: entries.count,
            entries: entries.map(ShmRegistryEntryResponse.init)
        )
        let data = (try? encoder.encode(wrapper)) ?? Data("{}".utf8)
        var headers = HTTPFields()
        headers[.contentType] = "application/json"
        return Response(
            status: .ok,
            headers: headers,
            body: ResponseBody(byteBuffer: ByteBuffer(bytes: data))
        )
    }

    // A consumer calls this when it has finished reading a capture; the file
    // is deleted and the entry dropped. 204 (also when the file is already
    // gone), 400 bad UUID, 404 unknown UUID, 500 unlink failure.
    router.delete("api/shm/:uuid") { _, context -> Response in
        let uuidStr = (try? context.parameters.require("uuid", as: String.self)) ?? ""
        guard let uuid = UUID(uuidString: uuidStr) else {
            var headers = HTTPFields()
            headers[.contentType] = "application/json"
            return Response(
                status: .badRequest,
                headers: headers,
                body: ResponseBody(byteBuffer: ByteBuffer(string: "{\"error\":\"invalid_uuid\"}"))
            )
        }
        do {
            try await shmRegistry.markDone(uuid: uuid)
            return Response(
                status: .noContent,
                body: ResponseBody(byteBuffer: ByteBuffer(string: ""))
            )
        } catch ShmRegistryError.notFound {
            var headers = HTTPFields()
            headers[.contentType] = "application/json"
            return Response(
                status: .notFound,
                headers: headers,
                body: ResponseBody(byteBuffer: ByteBuffer(string: "{\"error\":\"not_found\"}"))
            )
        } catch {
            var headers = HTTPFields()
            headers[.contentType] = "application/json"
            return Response(
                status: .internalServerError,
                headers: headers,
                body: ResponseBody(byteBuffer: ByteBuffer(string: "{\"error\":\"delete_failed\"}"))
            )
        }
    }

    return router
}

// MARK: - VLM response types

private struct VLMDescriptionsResponse: Encodable {
    let count: Int
    let descriptions: [VLMDescription]
}

// MARK: - SHM response types

/// `createdNs` is a string: JSON clients that parse numbers as doubles would
/// lose precision on 64-bit nanosecond timestamps.
private struct ShmRegistryEntryResponse: Encodable {
    let uuid: String
    let path: String
    let createdNs: UInt64

    init(_ e: ShmCaptureEntry) {
        self.uuid = e.uuid.uuidString
        self.path = e.path
        self.createdNs = e.createdNs
    }
}

private struct ShmRegistrySnapshotResponse: Encodable {
    let count: Int
    let entries: [ShmRegistryEntryResponse]
}

// MARK: - Server entry point

func startHTTPServer(
    state: DetectorState,
    metrics: MetricsRegistry,
    vlmClient: VLMClient,
    shmRegistry: ShmCaptureRegistry,
    sceneZonesStore: SceneZonesStore,
    sceneValidityChecker: SceneValidityChecker,
    imageQualityMonitor: ImageQualityMonitor,
    port: Int = 9090
) async throws {
    var logger = Logger(label: "detector.http")
    logger.logLevel = .info

    let router = buildRouter(
        state: state,
        metrics: metrics,
        vlmClient: vlmClient,
        shmRegistry: shmRegistry,
        sceneZonesStore: sceneZonesStore,
        sceneValidityChecker: sceneValidityChecker,
        imageQualityMonitor: imageQualityMonitor
    )

    // Plain HTTP/1.1 without TLS: the detector serves a trusted LAN only.
    let app = Application(
        router: router,
        configuration: .init(
            address: .hostname("0.0.0.0", port: port)
        ),
        logger: logger
    )

    logger.info(
        "HTTP/1.1 server listening (plain, no TLS)",
        metadata: ["address": "0.0.0.0:\(port)"]
    )

    try await app.runService()
}
