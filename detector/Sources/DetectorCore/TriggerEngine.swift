// TriggerEngine.swift
// Consumes DetectionFrame + MotionEvent streams, emits Trigger events.
//
// EXPERIMENTAL, not used for alerting. Alerts come from the downstream
// presence state machines that consume the detections stream. The engine is
// kept because it consumes the motion stream that drives GlobalChangeGuard
// and writes the trigger audit log.
//
// Correlation model (Epic 3.1):
//   For each MotionEvent, look back at the YOLO box ring for the past ±1 s.
//   A YOLO box (class person or vehicle) is "correlated" when:
//     (a) IoU(blob, box) ≥ Constants.minTriggerIoU, OR
//         centroid distance ≤ max(blob_diag, box_diag)
//     AND
//     (b) |motion_event.t − box_timestampNs / 1e9| ≤ maxTemporalSlackMs / 1000
//
// Track persistence filter (Epic 3.2):
//   A correlated trigger fires only when the track has been seen in ≥ N
//   consecutive frames.  Track ID 0 (unconfirmed) never satisfies persistence.
//   Persistence entries expire after Constants.trackExpiryNs.
//
// Unexplained-motion fallback (Epic 3.3):
//   When blob.areaPx ≥ Constants.largeBlobAreaPx AND no YOLO box is correlated
//   within ±1 s → emit .unexplainedMotion.  Fires alongside .correlated when
//   both criteria are satisfied.
//
// Reconnect contract (Part 2):
//   clearTrackState() nukes trackPersistence + yoloRing so stale
//   IDs from a dead pipeline cycle cannot cause false-positive triggers on the
//   next cycle.  GStreamerFrameReader's reconnect loop calls this between teardown
//   and pipeline rebuild — see GStreamerFrameReader.swift "Reconnect design".
//
// Debounce / cooldown (Epic 9):
//   fire() maintains a per-kind timestamp of the last fired trigger.  If the
//   elapsed time since the last fire of the same kind is less than the
//   configured cooldown, the trigger is suppressed (not yielded, not clipped).
//   The audit log still receives every suppressed trigger so the full event
//   history is preserved.  Suppression is scoped to this engine instance, which
//   corresponds to one stream, so two streams can fire the same kind
//   simultaneously without interfering.
//
//   Cooldown defaults (env-var overrideable, see Constants):
//     .unexplainedMotion  → 500 ms   (eliminates the trigger storm)
//     .correlated         → 500 ms
//     .lostTrack          →   0 ms   (fires once per track; no burst possible)
//
// Trigger gating:
//   Debounce is the only gate that suppresses trigger emission.
//     Suppresses trigger emission entirely.  gated="debounce" in audit.
//
// SHM ring capture:
//   When SHM_RING_ENABLED=1 and shmCaptureStart / shmCaptureFinalize callbacks
//   are injected at init time, fire() starts a per-trigger RAM-ring capture
//   under /dev/sev-shm/. The SHM path uses an adaptive motion-quiet bail
//   (250 ms poll, 5 s quiet OR 12 s hard cap). After
//   finalize, the bin path is appended to the audit row as shm_clip_path.
//
// Concurrency:
//   TriggerEngine is an actor.  The two input streams are consumed in
//   parallel tasks inside `run()`.  All ring-buffer and state mutations happen
//   on the actor's executor — no additional locks needed.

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

/// A Detection with the wall-clock timestamp (ns since epoch) at which it was
/// observed.  Stored in the per-track ring buffer.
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

    /// Lightning guard — suppresses motion-triggering during global illumination
    /// changes (IR-cut day/night flips, headlight sweeps).  Shared with the
    /// DetectionBroadcaster so that the SSE JSON payload carries "global_change":true
    /// for the same frames the trigger path is suppressing.
    /// Nil when GLOBAL_CHANGE_ENABLED is not "1" (default on, guard is always
    /// created by the caller).
    private let globalChangeGuard: GlobalChangeGuard?

    // MARK: SHM ring callbacks

    /// Called on trigger fire (after debounce) to begin a per-trigger RAM-ring
    /// capture.  Signature: (triggerUUIDString, prerollCutoffNs) -> Bool.
    /// Nil when SHM_RING_ENABLED is not set.
    private let shmCaptureStart: (@Sendable (String, UInt64) -> Bool)?

    /// Called after the motion-quiet bail to finalize the per-trigger file.
    /// Signature: () -> String?  (returns the absolute file path or nil on error).
    /// Nil when SHM_RING_ENABLED is not set.
    private let shmCaptureFinalize: (@Sendable () -> String?)?

    /// Long-lived trigger stream.  Mirrors DetectionBroadcaster's AsyncStream pattern.
    public let triggers: AsyncStream<Trigger>
    private let triggerContinuation: AsyncStream<Trigger>.Continuation

    // MARK: Ring buffers

    /// Recent motion events (last Constants.motionRingWindowNs).
    private var motionRing: [MotionEvent] = []

    /// Per-track YOLO box history (last Constants.yoloRingWindowNs).
    private var yoloRing: [Int: [StampedDetection]] = [:]

    /// Track persistence state.  Key = trackId (tracker IDs start at 0;
    /// detections without an assigned ID carry trackId == nil and never enter).
    private var trackPersistence: [Int: TrackPersistence] = [:]

    // MARK: Debounce state (Epic 9)

    /// Records the wall-clock timestamp (ns) of the most recent trigger that
    /// was allowed through for each TriggerKind.  Suppression check in fire()
    /// compares `currentTimeNs() - lastFiredNs[kind]` against the cooldown.
    ///
    /// Keyed by TriggerKind (Hashable).  Missing key = never fired = allow.
    private var lastFiredNs: [TriggerKind: UInt64] = [:]

    /// Optional v2 scene-zone lookup. When present, fire() enriches
    /// every audit-log row with a `zones` field listing the zones the trigger's
    /// detections' footpoints fell into. Nil means SCENE_ZONES_PATH /
    /// SCENE_ZONES_JSON is unset; the audit log omits the field entirely.
    private let sceneZones: SceneZones?
    /// When present, this is the authoritative hot-reloadable snapshot. The
    /// immutable `sceneZones` argument remains for focused tests and callers
    /// that do not need runtime reload.
    private let sceneZonesStore: SceneZonesStore?
    /// Current registration snapshot from the detector-owned checker. Audit
    /// membership uses its accepted small translation to map observed
    /// footpoints back into the authored ZoneSpec coordinate system.
    private let sceneValiditySnapshot: (@Sendable () async -> SceneValiditySnapshot?)?

    private let logger: Logger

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

    /// Consume both input streams in parallel.  Returns when either stream
    /// finishes (i.e. on pipeline shutdown).
    public func run() async {
        await withTaskGroup(of: Void.self) { group in
            group.addTask { [detections] in
                for await frame in detections {
                    await self.ingestDetectionFrame(frame)
                }
            }
            group.addTask { [motion] in
                for await event in motion {
                    await self.ingestMotionEvent(event)  // always async (may await globalChangeGuard)
                }
            }
            await group.waitForAll()
        }
        triggerContinuation.finish()
        logger.info("TriggerEngine: both input streams finished")
    }

    // MARK: - Reconnect support (Part 2)

    /// Nuke all per-track state accumulated from the previous pipeline cycle.
    ///
    /// Must be called between pipeline teardown and pipeline rebuild so that
    /// track IDs assigned by the previous nvtracker instance (which restart from
    /// low values after reconnect) do not match the persistence counts of
    /// different objects from the prior cycle — avoiding false-positive triggers.
    ///
    /// Also clears yoloRing because stale detections from the dead cycle would
    /// skew temporal correlation for events arriving on the new cycle.
    ///
    /// Debounce state is intentionally retained across reconnects so that a
    /// burst that straddles a reconnect does not bypass the cooldown window.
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
        let nowNs = currentTimeNs()
        expireTrackPersistence(nowNs: nowNs)
        evictYoloRing(nowNs: nowNs)

        for det in frame.detections {
            guard let trackId = det.trackId else { continue }
            guard isPersonOrVehicle(classId: det.classId) else { continue }

            let stamped = StampedDetection(detection: det, timestampNs: nowNs)
            yoloRing[trackId, default: []].append(stamped)

            // Update track persistence.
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
        // Lightning guard: evaluate the global-change signal FIRST.
        // If fg/total > threshold (or we are within the hold period after a spike),
        // skip the motion-trigger path entirely.  The guard itself is responsible
        // for logging one line per episode start/end.
        if let guard_ = globalChangeGuard {
            let suppress = await guard_.evaluate(event)
            if suppress { return }
        }

        let nowNs = currentTimeNs()
        evictMotionRing(nowNs: nowNs)
        motionRing.append(event)

        // Collect correlated YOLO boxes.
        let correlated = correlatedDetections(for: event, nowNs: nowNs)

        // Emit .correlated triggers (one per unique track that passes persistence).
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

        // Emit .unexplainedMotion when blob is large and no YOLO correlate exists.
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

    /// Returns all YOLO detections in the ring that are spatially + temporally
    /// correlated with the given motion event.
    private func correlatedDetections(
        for event: MotionEvent,
        nowNs: UInt64
    ) -> [Detection] {
        let slackNs = Constants.maxTemporalSlackMs * 1_000_000
        var result: [Detection] = []

        for (_, ring) in yoloRing {
            for stamped in ring {
                // Temporal gate.
                let det = stamped.detection
                let diff = absDiff(stamped.timestampNs, motionEventNs(event))
                guard diff <= slackNs else { continue }

                // Spatial gate: IoU threshold OR centroid proximity.
                if spatiallyCorrelated(blob: event.blobBbox, box: det) {
                    result.append(det)
                }
            }
        }
        return result
    }

    /// Returns true when blob and box satisfy the spatial correlation criteria.
    ///
    /// Criteria (OR):
    ///   IoU(blob, box) ≥ Constants.minTriggerIoU
    ///   centroid distance ≤ max(blob_diag, box_diag)
    private func spatiallyCorrelated(
        blob: MotionEvent.BlobBbox,
        box det: Detection
    ) -> Bool {
        let iou = computeIoU(
            ax: blob.x, ay: blob.y, aw: blob.w, ah: blob.h,
            bx: det.x, by: det.y, bw: det.width, bh: det.height
        )
        if iou >= Constants.minTriggerIoU { return true }

        // Centroid proximity fallback.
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

    // MARK: - Motion ring query (used by optional SHM capture)

    /// Returns the timestamp (ns) of the most-recent motion event in the ring
    /// that arrived after `afterNs`, or nil if no such event exists.
    ///
    /// Actor-isolated: safe to call from within the fire() SHM task via `await`.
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
        // Snapshot person/vehicle detections from the yoloRing window (~±1s).
        // Fast-moving subjects (bikes, runners) crossing the frame in <500ms
        // may not be present at the exact trigger ms even though YOLO saw them
        // earlier or later. Including them here lets the post-hoc filter in
        // vlm-verifier verify against the clip window, not a single
        // frame. De-dup by trackId to avoid emitting the same track many times.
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

    /// Emit a trigger, applying per-kind debounce.
    ///
    /// Gate 1 (debounce) suppresses trigger emission entirely — the trigger is
    /// audited with gated="debounce" and not yielded to the stream.
    ///
    /// SHM ring path:
    ///   When shmCaptureStart/shmCaptureFinalize are injected and SHM_RING_ENABLED
    ///   is set, the SHM capture path uses a motion-quiet adaptive window and
    ///   flushes immediately on finalize.
    ///   SHM capture fires on every debounce-passing trigger.
    ///
    private func fire(_ trigger: Trigger) async {
        let nowNs = trigger.timestampNs
        let cooldown = Constants.cooldownNs(for: trigger.kind)

        // ── v2 v0: zone enrichment for the audit log ───────
        //
        // Computed once per fire() so both the debounce-gated and the
        // post-async append paths emit the same zones for a given trigger.
        // Nil sceneZones -> nil extras -> "zones" field is absent in the
        // emitted JSON. Non-nil sceneZones with no box matches -> "zones":[].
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

        // ── Gate 1: per-kind debounce — suppresses trigger emission entirely ──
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

        // ── Trigger fires: yield to stream, record debounce anchor ───────────
        //
        // All triggers that pass debounce are emitted unconditionally. The audit
        // append is deferred until the optional SHM capture finishes. We still
        // update the debounce anchor immediately here so
        // the engine doesn't emit a second trigger during the async window.
        lastFiredNs[trigger.kind] = nowNs
        triggerContinuation.yield(trigger)
        logger.info("Trigger fired", metadata: [
            "id": "\(trigger.id)",
            "kind": "\(trigger.kind)",
        ])

        // ── SHM ring capture ─────────────────────────────
        //
        // Start a SHM capture for every debounce-passing trigger. The SHM
        // verifier (task 2.2) will make its own sampling decision from the bin.
        //
        // Preroll cutoff: trigger.timestampNs - clipPrerollNs.
        let shmStartCallback = shmCaptureStart
        let shmFinalizeCallback = shmCaptureFinalize
        let shmEnabled = Constants.shmRingEnabled

        // ── Async task: optional SHM capture + audit append ─────────────────
        //
        // The task captures copies of all closure/value references it needs;
        // actor-isolated state is accessed via `await self.*`.
        let triggerNs = trigger.timestampNs
        let triggerID = trigger.id
        let triggerForAudit = trigger
        let extrasCopy = extras

        Task {
            // ── SHM capture path ─────────────────────────────────────────────
            var shmClipPath: String? = nil

            if shmEnabled, let startFn = shmStartCallback, let finalizeFn = shmFinalizeCallback {
                let prerollStart = triggerNs > Constants.clipPrerollNs
                    ? triggerNs - Constants.clipPrerollNs
                    : 0
                let uuidStr = triggerID.uuidString
                let started = startFn(uuidStr, prerollStart)

                if started {
                    // Adaptive motion-quiet wait (250 ms poll, quiet window or
                    // 12 s hard cap).
                    let hardCapNs = triggerNs + Constants.clipMaxDurationNs
                    var lastMotionNs: UInt64 = triggerNs
                    while true {
                        try? await Task.sleep(for: .milliseconds(250))
                        let recentNs = self.lastMotionEventNs(after: triggerNs)
                        if let t = recentNs { lastMotionNs = t }
                        let wallNs = currentTimeNs()
                        let quietElapsed = wallNs >= lastMotionNs ? wallNs - lastMotionNs : 0
                        if quietElapsed >= Constants.clipMotionQuietNs {
                            break  // Motion settled for the configured quiet window
                        }
                        if wallNs >= hardCapNs {
                            break  // Hard cap reached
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

            // ── Audit log (now that we have shmClipPath) ─────────────────────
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
        // Stable order: enum case order. Tests + monitor.html expect deterministic.
        return Zone.allCases.compactMap { seen.contains($0) ? $0.rawValue : nil }
    }

    /// Nanoseconds since Unix epoch from a MotionEvent's wall-clock Double.
    private func motionEventNs(_ e: MotionEvent) -> UInt64 {
        UInt64(max(0, e.t) * 1_000_000_000)
    }

    private func absDiff(_ a: UInt64, _ b: UInt64) -> UInt64 {
        a >= b ? a - b : b - a
    }

    /// Class IDs for the 11-class label set in labels.txt:
    /// 0=covered_motorcycle, 1=uncovered_motorcycle, 2=garbage_bin, 3=person, 4=bicycle,
    /// 5=car, 6=fire_hydrant, 7=truck, 8=bus, 9=dog, 10=cat.
    /// Classes 2/6/9/10 are untrained-empty placeholders; weights are COCO-inherited zeros.
    ///
    /// Trigger set: both motorcycle variants + person + vehicles.
    /// fire_hydrant, garbage_bin, and animals are not approach-triggers.
    /// Old 10-class set was {0=motorcycle, 2=person, 3=bicycle, 4=car, 6=truck, 7=bus};
    /// new 11-class equivalent: {0=covered_moto, 1=uncovered_moto, 3=person, 4=bicycle, 5=car, 7=truck, 8=bus}.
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

// MARK: - Wall-clock helper (nonisolated, safe to call from actor context)

private func currentTimeNs() -> UInt64 {
    var ts = timespec()
    clock_gettime(CLOCK_REALTIME, &ts)
    return UInt64(ts.tv_sec) * 1_000_000_000 + UInt64(ts.tv_nsec)
}
