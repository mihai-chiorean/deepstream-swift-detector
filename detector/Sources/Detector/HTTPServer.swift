// HTTPServer.swift
// HTTP server for the Swift DeepStream detector.
//
// Exposes:
//   GET /metrics                      - Prometheus text format metrics
//   GET /health                       - JSON health check
//   GET /stream                       - 301 redirect to /webrtc/relayed/whep (WHEP endpoint)
//   GET /api/detections/stream        - Server-Sent Events: per-frame detection JSON over HTTP/1.1
//   GET /api/vlm_descriptions         - Recent VLM descriptions
//   GET /api/vlm_status               - VLM service availability
//   GET /api/shm                      - JSON list of live SHM capture registry entries
//   DELETE /api/shm/{uuid}            - Consumer-done callback for a SHM capture
//
// Stage 2: The /stream MJPEG endpoint is replaced by a 301 redirect to
// the go2rtc WebRTC endpoint. The MJPEGSidecar and valve wiring are gone.
// Video is delivered by go2rtc via WebRTC (browsers reach go2rtc directly);
// the detector only publishes detections.
//
// Transport: plain HTTP/1.1, no TLS. The detector runs on a trusted LAN;
// clients (e.g. a dashboard backend) connect directly.
//
// /api/detections/stream: SSE endpoint consumed by the dashboard EventSource.
// Each detection frame is emitted as one SSE event:
//
//     data: {"frameNum":42,"ptsNs":...,"detections":[...]}\n\n
//
// The double newline is the SSE event separator. A `: keepalive\n\n`
// comment is sent every 15 s so idle intermediaries don't close us.
//
// Streaming pattern: ResponseBody(contentLength: nil) { writer in ... }
// is the canonical Hummingbird 2.x form for unbounded streams. The writer
// is `inout any ResponseBodyWriter` and is NOT Sendable, so all writes
// happen on the closure's stack frame; two producer tasks (broadcaster
// forwarder + 15 s keepalive timer) push `SSEEvent` values into a merged
// AsyncStream that the single consumer loop drains into the writer.
// Disconnects (write error, cancellation, broadcaster stop) flow into a
// `defer` that unsubscribes the client.
//
// Port: 9090 (matching Python detector default)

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

    // MARK: Detection broadcaster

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

/// Internal merged-stream marker for the SSE writer loop.
/// `.data` carries an already-encoded detection JSON string.
/// `.keepalive` is emitted by the timer task and writes a `: keepalive\n\n` comment.
private enum SSEEvent: Sendable {
    case data(String)
    case keepalive
}

/// Escape a string for inclusion as a JSON string value.
/// Only escapes the characters that must be escaped per RFC 8259.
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

    // ------------------------------------------------------------------
    // GET /metrics  - Prometheus text exposition format
    // ------------------------------------------------------------------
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

    // ------------------------------------------------------------------
    // GET /health, /healthz, /readyz - frame-flow readiness
    // ------------------------------------------------------------------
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

    // ------------------------------------------------------------------
    // GET/POST /api/zones/{status,reload} — authoritative ZoneSpec ack.
    // Reload is explicit and monotonic; a changed file with the same/older
    // revision is rejected by SceneZonesStore.
    // ------------------------------------------------------------------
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

    // ------------------------------------------------------------------
    // GET /stream  - 301 redirect to WHEP WebRTC endpoint
    //
    // Stage 2: MJPEG is gone. Anything still hitting /stream is redirected
    // to the go2rtc WebRTC endpoint. RTCPeerConnection clients should POST
    // directly to go2rtc's WebRTC API.
    // ------------------------------------------------------------------
    router.get("stream") { _, _ -> Response in
        var headers = HTTPFields()
        headers[.location] = "/webrtc/relayed/whep"
        return Response(
            status: .movedPermanently,
            headers: headers,
            body: ResponseBody(byteBuffer: ByteBuffer(string: ""))
        )
    }

    // ------------------------------------------------------------------
    // GET /api/detections/stream  - Server-Sent Events
    //
    // SSE endpoint consumed by the dashboard EventSource. Each detection
    // frame is emitted as one SSE event:
    //
    //     data: {"frameNum":42,"ptsNs":...,"detections":[...]}\n\n
    //
    // A `: keepalive\n\n` comment is sent every 15 s so idle
    // intermediaries don't close us. The writer stays on the closure stack
    // (never captured by a Task) so the inout existential is safe.
    // ------------------------------------------------------------------
    router.get("api/detections/stream") { _, _ -> Response in
        var headers = HTTPFields()
        headers[.contentType] = "text/event-stream"
        headers[.cacheControl] = "no-cache"
        // Nginx-style hint: don't buffer the response. A reverse proxy doesn't
        // buffer either, but this is the conventional SSE belt-and-braces.
        headers[HTTPField.Name("X-Accel-Buffering")!] = "no"

        let body = ResponseBody(contentLength: nil) { writer in
            guard let broadcaster = await state.detectionBroadcaster else {
                try await writer.finish(nil)
                return
            }

            let (clientID, messageStream) = await broadcaster.subscribe()

            // Merged event channel: keepalive ticks + detection JSON payloads.
            // bufferingNewest(8) protects against a slow TCP socket; old
            // detection frames are dropped before the keepalive timer can
            // starve.
            let (events, eventsCont) = AsyncStream<SSEEvent>.makeStream(
                bufferingPolicy: .bufferingNewest(8)
            )

            // Producer 1: forward detection JSON messages.
            let fwdMessages = Task {
                for await msg in messageStream {
                    eventsCont.yield(.data(msg))
                }
                eventsCont.finish()
            }

            // Producer 2: 15 s keepalive ticks.
            let fwdTicks = Task {
                while !Task.isCancelled {
                    try? await Task.sleep(nanoseconds: 15 * 1_000_000_000)
                    if Task.isCancelled { break }
                    eventsCont.yield(.keepalive)
                }
            }

            // Initial comment primes the stream: some proxies/browsers only
            // surface the connection as "open" once a first byte arrives.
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

            // Teardown: stop producers, unsubscribe, finish the writer.
            fwdMessages.cancel()
            fwdTicks.cancel()
            await broadcaster.unsubscribe(id: clientID)
            try? await writer.finish(nil)
        }

        return Response(status: .ok, headers: headers, body: body)
    }

    // ------------------------------------------------------------------
    // GET /api/vlm_descriptions  - Recent VLM descriptions
    // ------------------------------------------------------------------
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

    // ------------------------------------------------------------------
    // GET /api/vlm_status  - VLM service availability
    // ------------------------------------------------------------------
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

    // ------------------------------------------------------------------
    // GET /api/shm  - JSON list of live SHM capture registry entries
    //
    // Debug / introspection endpoint for the SHM capture registry. Returns the current set
    // of capture entries the detector is tracking, sorted oldest-first.
    // Consumers (verifier, dashboards) can poll this to discover live
    // captures without scanning the directory.
    // ------------------------------------------------------------------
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

    // ------------------------------------------------------------------
    // DELETE /api/shm/{uuid}  - Consumer-done callback
    //
    // The SHM verifier (or any other consumer) calls this once it has
    // finished reading the capture file. The detector deletes the file
    // and drops the registry entry. ENOENT on the file is treated as
    // success — somebody else (operator, TTL sweep) got there first.
    //
    // Returns:
    //   204 No Content  - file deleted (or already gone)
    //   400 Bad Request - uuid path component is not a valid UUID
    //   404 Not Found   - uuid is not in the registry
    //   500 Internal    - unlink failed with a non-ENOENT errno
    // ------------------------------------------------------------------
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

/// Mirrors `ShmCaptureEntry` with `createdNs` exposed as a string-encoded
/// number to avoid any JSON-int-precision footgun for 64-bit timestamps.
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

    // Plain HTTP/1.1 — no TLS, no ALPN, no HTTP/2.
    // The detector runs on a trusted LAN; a single trusted backend is the only
    // client. TLS earns nothing here.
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
