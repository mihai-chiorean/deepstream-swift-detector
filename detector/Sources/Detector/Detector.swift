// Detector.swift
// Entry point: loads configuration, starts one pipeline reader per stream, and
// wires its streams to the trigger engine, the scene and image-quality
// checkers, the SSE/MQTT broadcaster, and the HTTP server on :9090.

import ArgumentParser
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

/// Monotonic clock used for sweeper TTL math.
private func monotonicNowNs() -> UInt64 {
    var ts = timespec()
    clock_gettime(CLOCK_MONOTONIC, &ts)
    return UInt64(ts.tv_sec) * 1_000_000_000 + UInt64(ts.tv_nsec)
}

@inline(__always)
private func redirectStdioToFile(_ path: String) {
    let fd = open(path, O_WRONLY | O_CREAT | O_APPEND, 0o644)
    guard fd >= 0 else { return }
    let marker = "\n=== Detector starting (pid \(getpid())) ===\n"
    _ = marker.withCString { cstr in write(fd, cstr, strlen(cstr)) }
    _ = dup2(fd, 1)
    _ = dup2(fd, 2)
    close(fd)
}

// MARK: - SHM registry sweeper config

private func shmCaptureTTLNs() -> UInt64 {
    let envSecs = ProcessInfo.processInfo.environment["SHM_CAPTURE_TTL_S"].flatMap(Double.init)
    let secs = envSecs ?? 900.0
    return UInt64(max(1.0, secs) * 1_000_000_000)
}

private let shmSweepIntervalSecs: Int = 30

private func shmRegistrySnapshotIntervalNs() -> UInt64 {
    let envSecs = ProcessInfo.processInfo.environment["SHM_REGISTRY_SNAPSHOT_INTERVAL_S"].flatMap(Double.init)
    let secs = envSecs ?? 30.0
    return UInt64(max(1.0, secs) * 1_000_000_000)
}

private func shmRegistryPath() -> String {
    ProcessInfo.processInfo.environment["SHM_REGISTRY_PATH"] ?? "/data/spool/shm-registry.json"
}

private func imageQualityProfilePath() -> String {
    ProcessInfo.processInfo.environment["IMAGE_QUALITY_PROFILE_PATH"]
        ?? "/data/scene/image-quality.json"
}

@main
struct Detector: AsyncParsableCommand {

    static let configuration = CommandConfiguration(
        abstract: "DeepStream object detector — nvinfer + nvtracker in-pipeline edition"
    )

    @Option(name: .long, help: "Path to streams.json configuration")
    var streamsPath: String = "/app/streams.json"

    @Option(name: .long, help: "HTTP server port")
    var port: Int = 9090

    @Option(name: .long, help: "VLM server URL (llama.cpp sidecar — currently disabled)")
    var vlmURL: String = "http://127.0.0.1:8090"

    func run() async throws {
        redirectStdioToFile("/var/cache/detector/detector.log")

        var logger = Logger(label: "detector")
        logger.logLevel = .info

        let streamsConfig = try StreamsConfig.load(from: streamsPath)
        let enabledStreams = streamsConfig.streams.filter(\.enabled)

        guard !enabledStreams.isEmpty else {
            logger.error("No enabled streams found in \(streamsPath)")
            return
        }

        logger.info("Loaded \(enabledStreams.count) stream(s)", metadata: [
            "streams": "\(enabledStreams.map(\.name))",
        ])

        let vlmClient = VLMClient(baseURL: vlmURL)
        let trackFinalizer = TrackFinalizer(vlmClient: vlmClient)

        // One guard per process, shared by every stream: with several cameras,
        // a lighting change on one marks frames from all of them.
        let globalChangeGuard = GlobalChangeGuard()

        // A missing or invalid ZoneSpec is a startup error rather than a
        // detector running against unknown geometry.
        let zonesPath = ProcessInfo.processInfo.environment["SCENE_ZONES_PATH"]
            ?? "/data/scene/zones.json"
        let sceneZonesStore = try SceneZonesStore(path: zonesPath)
        let sceneValidityChecker = SceneValidityChecker(zones: sceneZonesStore.snapshot())
        let qualityProfilePath = imageQualityProfilePath()
        let qualityProfiles: ImageQualityProfileSet?
        do {
            let data = try Data(contentsOf: URL(fileURLWithPath: qualityProfilePath))
            qualityProfiles = try JSONDecoder().decode(ImageQualityProfileSet.self, from: data)
            logger.info("Image-quality profile loaded", metadata: [
                "path": "\(qualityProfilePath)",
            ])
        } catch {
            qualityProfiles = nil
            logger.warning("Image-quality observer has no valid profile; decisions inhibited", metadata: [
                "path": "\(qualityProfilePath)",
                "error": "\(error)",
            ])
        }
        let imageQualityMonitor = ImageQualityMonitor(
            zones: sceneZonesStore.snapshot(),
            profiles: qualityProfiles
        )
        let zoneAck = sceneZonesStore.acknowledgement()
        logger.info("Authoritative ZoneSpec loaded", metadata: [
            "path": "\(zonesPath)",
            "revision": "\(zoneAck.revision)",
            "content_sha256": "\(zoneAck.contentSha256)",
        ])

        // DETECTIONS_MQTT=1 also publishes the SSE payload bytes to MQTT.
        let mqttPublisher: MQTTDetectionsPublisher?
        if let mqttConfig = MQTTDetectionsConfig.fromEnvironment() {
            mqttPublisher = MQTTDetectionsPublisher(config: mqttConfig)
            logger.info("MQTT detections dual-publish enabled", metadata: [
                "broker": "\(mqttConfig.host):\(mqttConfig.port)",
                "topic_prefix": "\(mqttConfig.topicPrefix)",
                "client_id": "\(mqttConfig.clientID)",
            ])
        } else {
            mqttPublisher = nil
            logger.info("MQTT detections dual-publish disabled (set DETECTIONS_MQTT=1 to enable)")
        }

        // TRACKER_EVIDENCE_MODE=observe appends a "trackerEvidence" block to
        // each payload; the other fields are unchanged.
        let trackerEvidenceMode = try TrackerEvidenceMode(
            environment: ProcessInfo.processInfo.environment
        )
        if trackerEvidenceMode == .observe {
            logger.info("Tracker-evidence observer enabled (TRACKER_EVIDENCE_MODE=observe)")
        } else {
            logger.info("Tracker-evidence observer disabled (TRACKER_EVIDENCE_MODE=off or unset)")
        }

        // RAW_RTP_CORRELATION_MODE=observe installs the RTP correlator; it adds
        // no payload fields of its own.
        let rawRTPCorrelationMode = try RawRTPCorrelationMode(
            environment: ProcessInfo.processInfo.environment
        )
        logger.info(
            rawRTPCorrelationMode == .observe
                ? "Raw RTP frame correlation observer enabled"
                : "Raw RTP frame correlation observer disabled",
            metadata: [
                "RAW_RTP_CORRELATION_MODE": rawRTPCorrelationMode == .observe
                    ? "observe" : "off"
            ]
        )

        let overlayIdentityMode = try OverlayIdentityMode(
            environment: ProcessInfo.processInfo.environment
        )
        logger.info(
            overlayIdentityMode == .shadow
                ? "Detection-frame v2 identity shadow enabled"
                : "Detection-frame identity publication disabled",
            metadata: ["OVERLAY_IDENTITY_MODE": "\(overlayIdentityMode.rawValue)"]
        )

        let rawRTPQualificationTraceMode = try RawRTPQualificationTraceMode(
            environment: ProcessInfo.processInfo.environment
        )
        let rawRTPQualificationTrace: RawRTPQualificationTraceWriter?
        switch rawRTPQualificationTraceMode {
        case .off:
            rawRTPQualificationTrace = nil
        case .bounded(let maxFrames):
            guard rawRTPCorrelationMode == .observe else {
                throw RawRTPQualificationTraceError(
                    "bounded qualification trace requires RAW_RTP_CORRELATION_MODE=observe"
                )
            }
            rawRTPQualificationTrace = try RawRTPQualificationTraceWriter(
                maxFrames: maxFrames
            )
            logger.warning("Bounded raw RTP qualification trace enabled", metadata: [
                "max_frames": "\(maxFrames)",
                "path": "\(RawRTPQualificationTraceWriter.outputPath)",
            ])
        }

        let detectorState = DetectorState(expectedStreams: enabledStreams.map(\.name))
        let broadcaster = DetectionBroadcaster(
            globalChangeGuard: globalChangeGuard,
            sceneValidityChecker: sceneValidityChecker,
            imageQualityMonitor: imageQualityMonitor,
            mqttPublisher: mqttPublisher,
            trackerEvidenceMode: trackerEvidenceMode,
            overlayIdentityMode: overlayIdentityMode
        )
        await detectorState.setDetectionBroadcaster(broadcaster)
        logger.info("Detection broadcaster created")

        // Ends when DetectionBroadcaster.stop() finishes the frame stream.
        let mqttTask = mqttPublisher.map { publisher in
            Task { await publisher.run() }
        }

        let shmRegistry = ShmCaptureRegistry(
            snapshotPath: shmRegistryPath(),
            captureDir: Constants.shmRingOutputDir,
            snapshotIntervalNs: shmRegistrySnapshotIntervalNs()
        )
        await shmRegistry.restoreFromDisk()
        let reconciled = await shmRegistry.snapshot()
        logger.info("SHM capture registry restored", metadata: [
            "entries": "\(reconciled.count)",
            "snapshot_path": "\(shmRegistryPath())",
            "capture_dir": "\(Constants.shmRingOutputDir)",
            "ttl_s": "\(shmCaptureTTLNs() / 1_000_000_000)",
        ])

        let httpTask = Task {
            do {
                try await startHTTPServer(
                    state: detectorState,
                    metrics: metrics,
                    vlmClient: vlmClient,
                    shmRegistry: shmRegistry,
                    sceneZonesStore: sceneZonesStore,
                    sceneValidityChecker: sceneValidityChecker,
                    imageQualityMonitor: imageQualityMonitor,
                    port: port
                )
            } catch {
                logger.critical("HTTP server failed: \(error)")
            }
        }

        logger.info("HTTP server starting on port \(port)")

        let sweeperLogger = logger
        let sweeperTask = Task {
            while !Task.isCancelled {
                try? await Task.sleep(for: .seconds(shmSweepIntervalSecs))
                if Task.isCancelled { break }
                let ttlNs = shmCaptureTTLNs()
                let nowNs = monotonicNowNs()
                let n = await shmRegistry.sweepExpired(nowNs: nowNs, ttlNs: ttlNs)
                if n > 0 {
                    sweeperLogger.info("shm-registry: swept \(n) expired captures (TTL=\(ttlNs / 1_000_000_000)s)")
                }
            }
        }

        let taskLogger = logger
        await withTaskGroup(of: Void.self) { group in
            for stream in enabledStreams {
                group.addTask {
                    await runStreamDetectionLoop(
                        stream: stream,
                        detectorState: detectorState,
                        broadcaster: broadcaster,
                        trackFinalizer: trackFinalizer,
                        shmRegistry: shmRegistry,
                        sceneZonesStore: sceneZonesStore,
                        sceneValidityChecker: sceneValidityChecker,
                        imageQualityMonitor: imageQualityMonitor,
                        globalChangeGuard: globalChangeGuard,
                        trackerEvidenceMode: trackerEvidenceMode,
                        rawRTPCorrelationMode: rawRTPCorrelationMode,
                        overlayIdentityMode: overlayIdentityMode,
                        rawRTPQualificationTrace: rawRTPQualificationTrace,
                        logger: taskLogger
                    )
                }
            }
            await group.waitForAll()
        }

        sweeperTask.cancel()
        await shmRegistry.flushSnapshot()
        // broadcaster.stop() already ended the frame stream. Cancel as well:
        // a publisher stuck in connect-retry backoff never sees the stream end.
        if let mqttTask {
            mqttTask.cancel()
            _ = await mqttTask.value
        }
        httpTask.cancel()
    }
}

// MARK: - FPS window state

private struct FPSWindow: Sendable {
    var frameCount: UInt64 = 0
    var windowStart: ContinuousClock.Instant = ContinuousClock.now
}

// MARK: - Per-stream detection loop

private func runStreamDetectionLoop(
    stream: StreamConfig,
    detectorState: DetectorState,
    broadcaster: DetectionBroadcaster,
    trackFinalizer: TrackFinalizer,
    shmRegistry: ShmCaptureRegistry,
    sceneZonesStore: SceneZonesStore,
    sceneValidityChecker: SceneValidityChecker,
    imageQualityMonitor: ImageQualityMonitor,
    globalChangeGuard: GlobalChangeGuard,
    trackerEvidenceMode: TrackerEvidenceMode,
    rawRTPCorrelationMode: RawRTPCorrelationMode,
    overlayIdentityMode: OverlayIdentityMode,
    rawRTPQualificationTrace: RawRTPQualificationTraceWriter?,
    logger: Logger
) async {
    var logger = logger
    logger[metadataKey: "stream"] = "\(stream.name)"

    let fps = fpsGauge(stream: stream.name)
    let reconnects = reconnectsTotalCounter(stream: stream.name)
    let framesProcessed = framesProcessedCounter(stream: stream.name)
    let activeTracks = activeTracksGauge(stream: stream.name)
    let activePersonTracks = activePersonTracksGauge(stream: stream.name)
    let shadowAvailabilityCounters = Dictionary(
        uniqueKeysWithValues: TrackerShadowMetaAvailability.allCases.map {
            ($0, trackerShadowMetaFramesCounter(stream: stream.name, availability: $0.rawValue))
        }
    )
    let shadowStateGauges = Dictionary(
        uniqueKeysWithValues: TrackerRawState.allCases.map {
            ($0, trackerShadowTracksGauge(stream: stream.name, state: $0.wireName))
        }
    )
    let personClassId = 3  // "person" in labels.txt.
    let interFrameInterval = interFrameIntervalHistogram(stream: stream.name)
    let decodeLatency = decodeLatencyHistogram(stream: stream.name)
    let streammuxLatency = streammuxLatencyHistogram(stream: stream.name)
    let inferenceLatency = inferenceLatencyHistogram(stream: stream.name)
    let preprocessLatency = preprocessLatencyHistogram(stream: stream.name)
    let postprocessLatency = postprocessLatencyHistogram(stream: stream.name)

    var classCounterCache: [String: CounterMetric] = [:]
    var previousTrackerIds = Set<Int>()

    let fpsWindow = Mutex(FPSWindow())

    let reader = GStreamerReader(
        stream: stream,
        trackerEvidenceMode: trackerEvidenceMode,
        rawRTPCorrelationMode: rawRTPCorrelationMode,
        overlayIdentityMode: overlayIdentityMode
    )

    logger.info("Starting DeepStream unified detection loop (with reconnect)")

    do {
        // MOTION_DIFF_ENABLED gates only the SHM capture callbacks. The motion
        // stream always feeds TriggerEngine, which drives GlobalChangeGuard.
        let motionWrapper = MotionDiffReaderWrapper.makeIfEnabled(stream: stream, reader: reader)
        var shmCaptureStart: (@Sendable (String, UInt64) -> Bool)? = nil
        var shmCaptureFinalize: (@Sendable () -> String?)? = nil
        if let mw = motionWrapper {
            let shmCallbacks = await mw.makeShmCallbacks()
            // Register each started capture for TTL cleanup.
            if let rawStart = shmCallbacks.start {
                let outDir = Constants.shmRingOutputDir
                shmCaptureStart = { uuidStr, startNs in
                    let ok = rawStart(uuidStr, startNs)
                    if ok, let uuid = UUID(uuidString: uuidStr) {
                        let path = "\(outDir)/sev-frames-\(uuidStr).bin"
                        let createdNs = shmCaptureRegistryMonotonicNs()
                        Task {
                            await shmRegistry.register(
                                uuid: uuid, path: path, createdNs: createdNs)
                        }
                    }
                    return ok
                }
                shmCaptureFinalize = shmCallbacks.finalize
                logger.info("SHM ring enabled; trigger engine wired with shmCapture callbacks + lifetime registry")
            }
        }

        let (triggerDetections, triggerDetectionsCont) = AsyncStream<DetectionFrame>.makeStream(
            bufferingPolicy: .bufferingNewest(16)
        )
        let auditLog = TriggerAuditLog(onWriteFailure: { auditWritesFailedCounter.inc() })
        await auditLog.open()
        await auditLog.startHeartbeat()

        // The engine needs the motion stream, which exists only once the
        // pipeline has started, so the teardown hook is filled in afterwards.
        // The reader's bus loop is already running by then, and nothing orders
        // its first teardown against the assignment below. A teardown that
        // runs first skips clearTrackState(); the engine has not started
        // run() at that point and holds no track state.
        let teardownCallback = Mutex<(@Sendable () async -> Void)?>(nil)
        let (detectionStream, motionStream, sceneLumaStream, imageQualityLumaStream) = try await reader.startWithReconnect(
            fpsGauge: fps,
            reconnectsCounter: reconnects,
            onCycleStart: {
                fpsWindow.withLock { w in
                    w.frameCount = 0
                    w.windowStart = ContinuousClock.now
                }
            },
            onTeardown: {
                let fn = teardownCallback.withLock { $0 }
                if let fn { await fn() }
            }
        )

        let triggerEngine = TriggerEngine(
            detections: triggerDetections,
            motion: motionStream,
            auditLog: auditLog,
            shmCaptureStart: shmCaptureStart,
            shmCaptureFinalize: shmCaptureFinalize,
            sceneZonesStore: sceneZonesStore,
            sceneValiditySnapshot: { await sceneValidityChecker.snapshot() },
            globalChangeGuard: globalChangeGuard
        )

        teardownCallback.withLock { $0 = { await triggerEngine.clearTrackState() } }

        let triggerRunTask = Task { await triggerEngine.run() }
        await sceneValidityChecker.configureRapidRechecks {
            reader.requestSceneValiditySample()
        }
        let sceneValidityTask = Task {
            for await frame in sceneLumaStream {
                let snapshot = await sceneValidityChecker.evaluate(frame)
                logger.info("Scene registration sample", metadata: [
                    "level": "\(snapshot.level.rawValue)",
                    "reason": "\(snapshot.reason)",
                    "revision": "\(snapshot.zoneSpec.revision)",
                    "confident_landmarks": "\(snapshot.confidentLandmarks)",
                    "translation_px": "\(snapshot.translationX),\(snapshot.translationY)",
                    "rotation_degrees": "\(snapshot.rotationDegrees)",
                    "scale": "\(snapshot.scale)",
                ])
            }
        }
        let imageQualityTask = Task {
            let stateGauges = Dictionary(
                uniqueKeysWithValues: ImageQualityLevel.allCases.map {
                    ($0, imageQualityStateGauge(level: $0.rawValue))
                }
            )
            var previousSnapshot = await imageQualityMonitor.snapshot()
            for await frame in imageQualityLumaStream {
                let directGlobalChange = frame.foregroundFraction
                    > Double(GlobalChangeGuard.threshold)
                let guardGlobalChange = await globalChangeGuard.isActive
                let evaluationStarted = ContinuousClock.now
                let snapshot = await imageQualityMonitor.evaluate(
                    frame,
                    globalChange: directGlobalChange || guardGlobalChange
                )
                recordImageQualityObservation(
                    snapshot,
                    previous: previousSnapshot,
                    stateGauges: stateGauges,
                    evaluationDurationSeconds: durationSeconds(
                        ContinuousClock.now - evaluationStarted
                    ),
                    logger: logger
                )
                previousSnapshot = snapshot
            }
        }
        let triggerLogTask = Task {
            for await trig in await triggerEngine.triggers {
                logger.info("Trigger fired", metadata: [
                    "id": "\(trig.id)",
                    "kind": "\(trig.kind)",
                ])
            }
        }

        // Sole consumer of detectionStream. Reconnects do not finish the
        // stream, so this loop ends only at shutdown.
        for await frame in detectionStream {
            await detectorState.recordFrame(stream: stream.name)
            triggerDetectionsCont.yield(frame)

            let detections = frame.detections
            if let rawRTPQualificationTrace {
                switch rawRTPQualificationTrace.record(
                    stream: stream.name,
                    frameNum: frame.timing.frameNum,
                    ptsNs: frame.timing.ptsNs,
                    detectionCount: detections.count,
                    bInferDone: frame.timing.bInferDone,
                    identity: frame.timing.rawRTPIdentity
                ) {
                case .completed(let frameCount):
                    logger.info("Raw RTP qualification trace complete", metadata: [
                        "frames": "\(frameCount)",
                        "path": "\(RawRTPQualificationTraceWriter.outputPath)",
                    ])
                case .failed(let message):
                    logger.error("Raw RTP qualification trace failed", metadata: [
                        "error": "\(message)",
                        "path": "\(RawRTPQualificationTraceWriter.outputPath)",
                    ])
                case .written, .inactive:
                    break
                }
            }
            let currentTrackerIds = Set(detections.compactMap(\.trackId))
            let disappearedIds = previousTrackerIds.subtracting(currentTrackerIds)
            for goneId in disappearedIds {
                await trackFinalizer.submitDisappeared(trackId: goneId)
            }
            previousTrackerIds = currentTrackerIds

            await broadcaster.distribute(frame)  // async: reads GlobalChangeGuard.isActive

            framesProcessed.inc()

            activeTracks.set(Double(currentTrackerIds.count))
            let currentPersonTrackerIds = Set(
                detections.lazy
                    .filter { $0.classId == personClassId }
                    .compactMap(\.trackId)
            )
            activePersonTracks.set(Double(currentPersonTrackerIds.count))
            if let shadow = frame.trackerShadowEvidence {
                shadowAvailabilityCounters[shadow.availability]?.inc()
                let counts = Dictionary(grouping: shadow.tracks, by: { $0.raw.trackerState })
                    .mapValues(\.count)
                for state in TrackerRawState.allCases {
                    shadowStateGauges[state]?.set(Double(counts[state, default: 0]))
                }
            }
            if frame.frameLatencyNs > 0 {
                interFrameInterval.observe(Double(frame.frameLatencyNs) / 1_000_000.0)
            }

            let t = frame.timing
            if t.decodeMs > 0 { decodeLatency.observe(t.decodeMs) }
            if t.streammuxMs > 0 { streammuxLatency.observe(t.streammuxMs) }
            if t.inferenceMs > 0 { inferenceLatency.observe(t.inferenceMs) }
            if t.preprocessMs > 0 { preprocessLatency.observe(t.preprocessMs) }
            if t.postprocessMs > 0 { postprocessLatency.observe(t.postprocessMs) }

            var classCounts: [Int: Int] = [:]
            for det in detections {
                classCounts[det.classId, default: 0] += 1
            }
            for (classId, count) in classCounts {
                let className = "class_\(classId)"
                let counter: CounterMetric
                if let cached = classCounterCache[className] {
                    counter = cached
                } else {
                    let handle = detectionsTotalCounter(stream: stream.name, class_: className)
                    classCounterCache[className] = handle
                    counter = handle
                }
                counter.inc(by: Double(count))
            }

            fpsWindow.withLock { w in
                w.frameCount += 1
                let now = ContinuousClock.now
                let elapsed = durationSeconds(now - w.windowStart)
                if elapsed >= 1.0 {
                    fps.set(Double(w.frameCount) / elapsed)
                    w.frameCount = 0
                    w.windowStart = now
                }
            }
        }

        // Detection stream ended: signal trigger engine inputs are done.
        triggerDetectionsCont.finish()
        _ = await triggerRunTask.value
        sceneValidityTask.cancel()
        _ = await sceneValidityTask.value
        imageQualityTask.cancel()
        _ = await imageQualityTask.value
        await sceneValidityChecker.cancelRapidRechecks()
        triggerLogTask.cancel()
        await auditLog.close()
    } catch {
        logger.error("Failed to start DeepStream pipeline: \(error)")
    }

    logger.warning("Detection loop ended for stream \(stream.name)")
    await broadcaster.stop()
    await reader.stopReconnecting()
}

private func durationSeconds(_ d: Duration) -> Double {
    let c = d.components
    return Double(c.seconds) + Double(c.attoseconds) / 1_000_000_000_000_000_000
}

private func recordImageQualityObservation(
    _ snapshot: ImageQualitySnapshot,
    previous: ImageQualitySnapshot,
    stateGauges: [ImageQualityLevel: GaugeMetric],
    evaluationDurationSeconds: Double,
    logger: Logger
) {
    imageQualityObservationDurationGauge.set(evaluationDurationSeconds)
    for level in ImageQualityLevel.allCases {
        stateGauges[level]?.set(snapshot.level == level ? 1 : 0)
    }
    imageQualityObservationsCounter(
        level: snapshot.level.rawValue,
        reason: snapshot.reason.rawValue
    ).inc()
    if previous.level == .good, snapshot.level != .good {
        imageQualityEpisodesCounter.inc()
    }
    if let features = snapshot.features {
        imageQualityLumaMedianGauge.set(features.lumaP50)
        imageQualityContrastRatioGauge.set(features.contrastRatio)
        imageQualityGradientRatioGauge.set(features.gradientRatio)
        imageQualityAffectedTilesGauge.set(features.affectedTileFraction)
        imageQualityDarkFractionGauge.set(features.darkClippedFraction)
        imageQualityBrightFractionGauge.set(features.brightClippedFraction)
    }
    imageQualityWholeFrameForegroundGauge.set(
        snapshot.wholeFrameForegroundFraction ?? .nan
    )
    imageQualityCriticalRegionForegroundGauge.set(
        snapshot.criticalRegionForegroundFraction ?? .nan
    )
    if let sampledAt = snapshot.sampledAtUnixSeconds {
        imageQualityLastSampleUnixGauge.set(sampledAt)
    }
    if previous.level != snapshot.level || previous.reason != snapshot.reason {
        let wholeForeground = snapshot.wholeFrameForegroundFraction
            .map { String($0) } ?? "unavailable"
        let criticalForeground = snapshot.criticalRegionForegroundFraction
            .map { String($0) } ?? "unavailable"
        logger.info("Image-quality state changed", metadata: [
            "level": "\(snapshot.level.rawValue)",
            "reason": "\(snapshot.reason.rawValue)",
            "profile": "\(snapshot.profile ?? "none")",
            "whole_frame_foreground_fraction": "\(wholeForeground)",
            "critical_region_foreground_fraction": "\(criticalForeground)",
        ])
    }
}
