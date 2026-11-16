// TriggerEngine.swift
// Correlates motion events with tracked YOLO boxes and emits Trigger events.
//
// Experimental: alerts come from the downstream presence state machines, not
// from here. The engine stays because it consumes the motion stream that
// drives GlobalChangeGuard and writes the trigger audit log.
//
// A motion event yields:
//   - .correlated(class:) for each class whose box overlaps the blob
//     (IoU >= minTriggerIoU, or centroids within the larger diagonal), was
//     seen within maxTemporalSlackMs, and whose track has persisted for
//     minTrackFrames frames;
//   - .unexplainedMotion when the blob area is >= largeBlobAreaPx and no box
//     correlates.
// Each kind has its own cooldown (Constants.cooldownNs(for:)). Suppressed
// triggers are still written to the audit log with gated="debounce".
//
// The engine is an actor; run() drains the two input streams in parallel
// child tasks, so there is no ordering between a frame and a motion event
// that were produced at the same time.

#if canImport(Glibc)
    import Glibc
#elseif canImport(Musl)
    import Musl
#endif

import Logging

#if canImport(FoundationEssentials)
    internal import FoundationEssentials
#else
    internal import Foundation
#endif

// MARK: - Stamped YOLO box

/// A Detection with the wall-clock time (ns since epoch) it was ingested.
private struct StampedDetection: Sendable {
    let detection: Detection
    let timestampNs: UInt64
}

// MARK: - TriggerEngine

public actor TriggerEngine {

    // MARK: Inputs / outputs

    private let detections: AsyncStream<DetectionFrame>
    private let motion: AsyncStream<MotionEvent>
    private let auditLog: TriggerAuditLog

    /// Suppresses motion triggers during whole-frame illumination changes. Shared
    /// with DetectionBroadcaster so SSE frames carry "global_change" for the same
    /// episodes.
    private let globalChangeGuard: GlobalChangeGuard?

    // MARK: SHM ring callbacks

    /// (triggerUUID, prerollCutoffNs) -> started. Nil unless SHM_RING_ENABLED.
    private let shmCaptureStart: (@Sendable (String, UInt64) -> Bool)?

    /// Finalizes the capture; returns the file path, or nil on error.
    private let shmCaptureFinalize: (@Sendable () -> String?)?

    public let triggers: AsyncStream<Trigger>
    private let triggerContinuation: AsyncStream<Trigger>.Continuation

    // MARK: Ring buffers

    private var motionRing: [MotionEvent] = []

    private var yoloRing: [Int: [StampedDetection]] = [:]

    /// Keyed by tracker ID. Untracked detections (trackId == nil) never enter.
    private var trackPersistence: [Int: TrackPersistence] = [:]

    // MARK: Debounce state

    /// Wall-clock time (ns) of the last emitted trigger per kind.
    private var lastFiredNs: [TriggerKind: UInt64] = [:]

    /// Zones for the audit log's `zones` field; the field is omitted when both
    /// are nil. The store, when present, wins and supports hot reload.
    private let sceneZones: SceneZones?
    private let sceneZonesStore: SceneZonesStore?
    /// Registration result used to map observed footpoints back into the
    /// authored zone coordinates.
    private let sceneValiditySnapshot: (@Sendable () async -> SceneValiditySnapshot?)?

    private let logger: Logger

    /// Detection frames ingested so far. Tests use it to order the two inputs,
    /// which run() otherwise consumes concurrently.
    internal private(set) var ingestedFrameCount = 0

    /// Wall clock (ns) for ingestion and debounce. Tests replace it.
    private var now: @Sendable () -> UInt64 = currentTimeNs

    internal func setClock(_ clock: @escaping @Sendable () -> UInt64) {
        now = clock
    }

    // MARK: Init

    public init(
        detections: AsyncStream<DetectionFrame>,
        motion: AsyncStream<MotionEvent>,
        auditLog: TriggerAuditLog,
        shmCaptureStart: (@Sendable (String, UInt64) -> Bool)? = nil,
        shmCaptureFinalize: (@Sendable () -> String?)? = nil,
        sceneZones: SceneZones? = nil,
        sceneZonesStore: SceneZonesStore? = nil,
        sceneValiditySnapshot: (@Sendable () async -> SceneValiditySnapshot?)? = nil,
        globalChangeGuard: GlobalChangeGuard? = nil
    ) {
        self.detections = detections
        self.motion = motion
        self.auditLog = auditLog
        self.shmCaptureStart = shmCaptureStart
        self.shmCaptureFinalize = shmCaptureFinalize
        self.sceneZones = sceneZones
        self.sceneZonesStore = sceneZonesStore
        self.sceneValiditySnapshot = sceneValiditySnapshot
        self.globalChangeGuard = globalChangeGuard
        self.logger = Logger(label: "TriggerEngine")
        let (stream, continuation) = AsyncStream<Trigger>.makeStream(
            bufferingPolicy: .bufferingNewest(16)
        )
        self.triggers = stream
        self.triggerContinuation = continuation
    }

    // MARK: - Run

    /// Consumes both input streams in parallel. Returns when both have finished,
    /// then finishes `triggers`.
    public func run() async {
        await withTaskGroup(of: Void.self) { group in
            group.addTask { [detections] in
                for await frame in detections {
                    await self.ingestDetectionFrame(frame)
                }
            }
            group.addTask { [motion] in
                for await event in motion {
                    await self.ingestMotionEvent(event)
                }
            }
            await group.waitForAll()
        }
        triggerContinuation.finish()
        logger.info("TriggerEngine: both input streams finished")
    }

    // MARK: - Reconnect support

    /// Drops per-track state from the previous pipeline cycle. Call between
    /// teardown and rebuild: a new nvtracker reuses low track IDs, which must
    /// not inherit another object's persistence count. Debounce state is kept so
    /// a burst that straddles a reconnect still respects the cooldown.
    public func clearTrackState() {
        let cleared = trackPersistence.count
        trackPersistence.removeAll(keepingCapacity: true)
        yoloRing.removeAll(keepingCapacity: true)
        logger.info("TriggerEngine: track state cleared on reconnect", metadata: [
            "clearedEntries": "\(cleared)",
        ])
    }

    // MARK: - Detection frame ingestion

    private func ingestDetectionFrame(_ frame: DetectionFrame) {
        defer { ingestedFrameCount += 1 }
        let nowNs = now()
        expireTrackPersistence(nowNs: nowNs)
        evictYoloRing(nowNs: nowNs)

        for det in frame.detections {
            guard let trackId = det.trackId else { continue }
            guard isPersonOrVehicle(classId: det.classId) else { continue }

            let stamped = StampedDetection(detection: det, timestampNs: nowNs)
            yoloRing[trackId, default: []].append(stamped)

            if var p = trackPersistence[trackId] {
                p.consecutiveFrames += 1
                p.lastSeenNs = nowNs
                trackPersistence[trackId] = p
            } else {
                trackPersistence[trackId] = TrackPersistence(
                    consecutiveFrames: 1,
                    lastSeenNs: nowNs,
                    firstSeenNs: nowNs
                )
            }
        }
    }

    // MARK: - Motion event ingestion

    private func ingestMotionEvent(_ event: MotionEvent) async {
        // During a global illumination change the event is dropped before it
        // enters the motion ring.
        if let guard_ = globalChangeGuard {
            let suppress = await guard_.evaluate(event)
            if suppress { return }
        }

        let nowNs = now()
        evictMotionRing(nowNs: nowNs)
        motionRing.append(event)

        let correlated = correlatedDetections(for: event, nowNs: nowNs)

        // At most one .correlated trigger per class per motion event.
        var emittedClasses = Set<String>()
        for det in correlated {
            guard let trackId = det.trackId else { continue }
            guard let p = trackPersistence[trackId],
                  p.consecutiveFrames >= Constants.minTrackFrames else { continue }

            let cls = className(for: det.classId)
            guard !emittedClasses.contains(cls) else { continue }
            emittedClasses.insert(cls)

            let dwell = UInt64(nowNs - p.firstSeenNs) / 1_000_000  // ns → ms
            let trigger = makeTrigger(
                kind: .correlated(class: cls),
                blob: event,
                boxes: [det],
                dwell: dwell,
                nowNs: nowNs
            )
            await fire(trigger)
        }

        if event.areaPx >= Constants.largeBlobAreaPx && correlated.isEmpty {
            let trigger = makeTrigger(
                kind: .unexplainedMotion,
                blob: event,
                boxes: [],
                dwell: nil,
                nowNs: nowNs
            )
            await fire(trigger)
        }
    }

    // MARK: - Correlation

    private func correlatedDetections(
        for event: MotionEvent,
        nowNs: UInt64
    ) -> [Detection] {
        let slackNs = Constants.maxTemporalSlackMs * 1_000_000
        var result: [Detection] = []

        for (_, ring) in yoloRing {
            for stamped in ring {
                let det = stamped.detection
                let diff = absDiff(stamped.timestampNs, motionEventNs(event))
                guard diff <= slackNs else { continue }

                if spatiallyCorrelated(blob: event.blobBbox, box: det) {
                    result.append(det)
                }
            }
        }
        return result
    }

    /// IoU >= minTriggerIoU, or centroid distance <= the larger diagonal.
    private func spatiallyCorrelated(
        blob: MotionEvent.BlobBbox,
        box det: Detection
    ) -> Bool {
        let iou = computeIoU(
            ax: blob.x, ay: blob.y, aw: blob.w, ah: blob.h,
            bx: det.x, by: det.y, bw: det.width, bh: det.height
        )
        if iou >= Constants.minTriggerIoU { return true }

        let blobCx = blob.x + blob.w / 2
        let blobCy = blob.y + blob.h / 2
        let boxCx = det.x + det.width / 2
        let boxCy = det.y + det.height / 2
        let dx = blobCx - boxCx
        let dy = blobCy - boxCy
        let dist = (dx * dx + dy * dy).squareRoot()

        let blobDiag = (blob.w * blob.w + blob.h * blob.h).squareRoot()
        let boxDiag = (det.width * det.width + det.height * det.height).squareRoot()
        return dist <= max(blobDiag, boxDiag)
    }

    // MARK: - IoU

    private func computeIoU(
        ax: Float, ay: Float, aw: Float, ah: Float,
        bx: Float, by: Float, bw: Float, bh: Float
    ) -> Float {
        let ix1 = max(ax, bx)
        let iy1 = max(ay, by)
        let ix2 = min(ax + aw, bx + bw)
        let iy2 = min(ay + ah, by + bh)
        let iw = max(0, ix2 - ix1)
        let ih = max(0, iy2 - iy1)
        let intersection = iw * ih
        guard intersection > 0 else { return 0 }
        let union = aw * ah + bw * bh - intersection
        guard union > 0 else { return 0 }
        return intersection / union
    }

    // MARK: - Ring eviction

    private func evictMotionRing(nowNs: UInt64) {
        let cutoff = nowNs > Constants.motionRingWindowNs
            ? nowNs - Constants.motionRingWindowNs
            : 0
        motionRing.removeAll { motionEventNs($0) < cutoff }
    }

    private func evictYoloRing(nowNs: UInt64) {
        let cutoff = nowNs > Constants.yoloRingWindowNs
            ? nowNs - Constants.yoloRingWindowNs
            : 0
        for key in yoloRing.keys {
            yoloRing[key]?.removeAll { $0.timestampNs < cutoff }
            if yoloRing[key]?.isEmpty == true { yoloRing.removeValue(forKey: key) }
        }
    }

    private func expireTrackPersistence(nowNs: UInt64) {
        let expiry = Constants.trackExpiryNs
        for (id, p) in trackPersistence {
            if nowNs > p.lastSeenNs && (nowNs - p.lastSeenNs) > expiry {
                trackPersistence.removeValue(forKey: id)
            }
        }
    }

    // MARK: - Motion ring query (SHM capture)

    /// Latest motion-event time (ns) after `afterNs`, or nil.
    func lastMotionEventNs(after afterNs: UInt64) -> UInt64? {
        motionRing
            .map { motionEventNs($0) }
            .filter { $0 > afterNs }
            .max()
    }

    // MARK: - Helpers

    private func makeTrigger(
        kind: TriggerKind,
        blob: MotionEvent?,
        boxes: [Detection],
        dwell: UInt64?,
        nowNs: UInt64
    ) -> Trigger {
        let id = UUID()
        // Every person/vehicle track in the ring window, one entry per track: a
        // fast subject may be absent from the exact trigger frame but present
        // elsewhere in the clip.
        var seenTrackIds = Set<Int>()
        var recent: [Detection] = []
        for (_, ring) in yoloRing {
            for stamped in ring {
                let det = stamped.detection
                guard isPersonOrVehicle(classId: det.classId) else { continue }
                if let tid = det.trackId {
                    if seenTrackIds.contains(tid) { continue }
                    seenTrackIds.insert(tid)
                }
                recent.append(det)
            }
        }
        return Trigger(
            id: id,
            timestampNs: nowNs,
            kind: kind,
            motionBlob: blob,
            yoloBoxes: boxes,
            recentYoloBoxes: recent,
            dwellMs: dwell,
            clipPathHint: nil
        )
    }

    /// Applies the per-kind cooldown, then yields the trigger. With SHM capture
    /// configured, every emitted trigger starts a capture that ends after
    /// clipMotionQuietNs without motion or at clipMaxDurationNs; the audit row
    /// is appended once the capture finishes.
    private func fire(_ trigger: Trigger) async {
        let nowNs = trigger.timestampNs
        let cooldown = Constants.cooldownNs(for: trigger.kind)

        // Computed once so the suppressed and emitted audit rows agree. No zones
        // configured -> field absent; configured but no match -> "zones":[].
        let zonesSnapshot = sceneZonesStore?.snapshot() ?? sceneZones
        let validitySnapshot: SceneValiditySnapshot?
        if let sceneValiditySnapshot {
            validitySnapshot = await sceneValiditySnapshot()
        } else {
            validitySnapshot = nil
        }
        let extras: AuditLogExtras? = zonesSnapshot.map { zones in
            AuditLogExtras(zones: Self.auditZoneNames(
                detections: trigger.yoloBoxes,
                zones: zones,
                sceneValidity: validitySnapshot
            ))
        }

        if cooldown > 0, let lastNs = lastFiredNs[trigger.kind] {
            let elapsed = nowNs >= lastNs ? nowNs - lastNs : 0
            if elapsed < cooldown {
                Task { await auditLog.append(trigger, gated: "debounce", extras: extras) }
                logger.debug("Trigger suppressed (debounce)", metadata: [
                    "id": "\(trigger.id)",
                    "kind": "\(trigger.kind)",
                    "elapsed_ms": "\(elapsed / 1_000_000)",
                    "cooldown_ms": "\(cooldown / 1_000_000)",
                ])
                return
            }
        }

        // Anchor the cooldown now, not after the capture task below finishes.
        lastFiredNs[trigger.kind] = nowNs
        triggerContinuation.yield(trigger)
        logger.info("Trigger fired", metadata: [
            "id": "\(trigger.id)",
            "kind": "\(trigger.kind)",
        ])

        let shmStartCallback = shmCaptureStart
        let shmFinalizeCallback = shmCaptureFinalize
        let shmEnabled = Constants.shmRingEnabled

        let triggerNs = trigger.timestampNs
        let triggerID = trigger.id
        let triggerForAudit = trigger
        let extrasCopy = extras

        Task {
            var shmClipPath: String? = nil

            if shmEnabled, let startFn = shmStartCallback, let finalizeFn = shmFinalizeCallback {
                let prerollStart = triggerNs > Constants.clipPrerollNs
                    ? triggerNs - Constants.clipPrerollNs
                    : 0
                let uuidStr = triggerID.uuidString
                let started = startFn(uuidStr, prerollStart)

                if started {
                    // Poll every 250 ms until motion is quiet or the hard cap.
                    let hardCapNs = triggerNs + Constants.clipMaxDurationNs
                    var lastMotionNs: UInt64 = triggerNs
                    while true {
                        try? await Task.sleep(for: .milliseconds(250))
                        let recentNs = self.lastMotionEventNs(after: triggerNs)
                        if let t = recentNs { lastMotionNs = t }
                        let wallNs = currentTimeNs()
                        let quietElapsed = wallNs >= lastMotionNs ? wallNs - lastMotionNs : 0
                        if quietElapsed >= Constants.clipMotionQuietNs {
                            break
                        }
                        if wallNs >= hardCapNs {
                            break
                        }
                    }
                    shmClipPath = finalizeFn()
                    if let path = shmClipPath {
                        self.logger.info("SHM capture finalized", metadata: [
                            "id": "\(triggerID)",
                            "path": "\(path)",
                        ])
                    } else {
                        self.logger.error("SHM capture finalize failed", metadata: [
                            "id": "\(triggerID)",
                        ])
                    }
                }
            }

            await auditLog.append(triggerForAudit, shmClipPath: shmClipPath, extras: extrasCopy)

        }
    }

    /// Stable audit-zone membership in the authored reference coordinate
    /// system. Valid registration maps observed footpoints through the inverse
    /// similarity, covering guarded automatic translation, rotation, and scale.
    static func auditZoneNames(
        detections: [Detection],
        zones: SceneZones,
        sceneValidity: SceneValiditySnapshot?
    ) -> [String] {
        let registeredValidity = sceneValidity.flatMap { validity in
            validity.level == .valid && validity.zoneSpec == ZoneSpecAcknowledgement(zones)
                ? validity
                : nil
        }
        var seen = Set<Zone>()
        for detection in detections {
            let observed = PixelPoint.footpoint(
                x: detection.x, y: detection.y,
                width: detection.width, height: detection.height
            )
            let reference: PixelPoint
            if let registeredValidity {
                // A malformed transform must not silently fall back to observed
                // coordinates and claim reference-zone membership.
                guard let registered = registeredValidity.referencePoint(forObserved: observed) else {
                    continue
                }
                reference = registered
            } else {
                reference = observed
            }
            seen.formUnion(zones.zoneMembership(forFootpoint: reference))
        }
        // Enum case order, so output is deterministic.
        return Zone.allCases.compactMap { seen.contains($0) ? $0.rawValue : nil }
    }

    /// Nanoseconds since Unix epoch from a MotionEvent's wall-clock Double.
    private func motionEventNs(_ e: MotionEvent) -> UInt64 {
        UInt64(max(0, e.t) * 1_000_000_000)
    }

    private func absDiff(_ a: UInt64, _ b: UInt64) -> UInt64 {
        a >= b ? a - b : b - a
    }

    /// Class IDs follow labels.txt. Motorcycles, person, bicycle and vehicles
    /// can trigger; the remaining classes cannot.
    private func isPersonOrVehicle(classId: Int) -> Bool {
        switch classId {
        case 0, 1, 3, 4, 5, 7, 8: return true
        default: return false
        }
    }

    private func className(for classId: Int) -> String {
        switch classId {
        case 0:  return "covered_motorcycle"
        case 1:  return "uncovered_motorcycle"
        case 2:  return "garbage_bin"
        case 3:  return "person"
        case 4:  return "bicycle"
        case 5:  return "car"
        case 6:  return "fire_hydrant"
        case 7:  return "truck"
        case 8:  return "bus"
        case 9:  return "dog"
        case 10: return "cat"
        default: return "unknown"
        }
    }
}

// MARK: - Wall clock

private func currentTimeNs() -> UInt64 {
    var ts = timespec()
    clock_gettime(CLOCK_REALTIME, &ts)
    return UInt64(ts.tv_sec) * 1_000_000_000 + UInt64(ts.tv_nsec)
}
