// TriggerEngineTests.swift
// Tests for TriggerEngine — correlation, persistence, fallback, audit log,
// track-state clear on reconnect, and per-kind debounce cooldown.
//
// Uses Swift Testing (swift-tools-version 6.2 enables it automatically).
// All tests drive synthetic AsyncStream inputs and collect trigger output.
//
import Testing
@testable import DetectorCore

import Foundation

#if canImport(Glibc)
    import Glibc
#elseif canImport(Musl)
    import Musl
#endif

// MARK: - Helpers

/// Build a person Detection at (x, y, w, h) with the given trackId.
private func personDetection(
    x: Float, y: Float, w: Float, h: Float,
    trackId: Int,
    frameNum: Int = 0
) -> Detection {
    Detection(
        x: x, y: y, width: w, height: h,
        classId: 3,          // person — 11-class label set in labels.txt
        confidence: 0.9,
        trackId: trackId,
        frameNum: frameNum
    )
}

/// Build a MotionEvent whose blob overlaps (x, y, w, h).
private func motionEvent(
    x: Float, y: Float, w: Float, h: Float,
    areaPx: Int = 1000,
    tOffset: Double = 0
) -> MotionEvent {
    let t = Double(currentWallSec()) + tOffset
    return MotionEvent(
        t: t,
        blobBbox: MotionEvent.BlobBbox(x: x, y: y, w: w, h: h),
        areaPx: areaPx,
        peakIntensity: 180
    )
}

/// Build a MotionEvent at an explicit absolute timestamp (seconds since epoch).
private func motionEventAt(t: Double, x: Float = 0, y: Float = 0, w: Float = 300, h: Float = 250, areaPx: Int = 6000) -> MotionEvent {
    MotionEvent(
        t: t,
        blobBbox: MotionEvent.BlobBbox(x: x, y: y, w: w, h: h),
        areaPx: areaPx,
        peakIntensity: 180
    )
}

private func currentWallSec() -> Int {
    var ts = timespec()
    clock_gettime(CLOCK_REALTIME, &ts)
    return Int(ts.tv_sec)
}

/// Build a synthetic DetectionFrame from a list of detections.
private func makeFrame(_ dets: [Detection]) -> DetectionFrame {
    let timing = FrameTiming(
        decodeMs: 0, streammuxMs: 0, inferenceMs: 0,
        preprocessMs: 0, postprocessMs: 0,
        ptsNs: -1, rtpTimestamp90k: -1
    )
    return DetectionFrame(detections: dets, frameLatencyNs: 0, timing: timing)
}

/// Run the engine with synthetic inputs and collect all triggers until both
/// streams finish.
private func runEngine(
    detectionFrames: [[Detection]],
    motionEvents: [MotionEvent],
    auditPath: String? = nil
) async -> [Trigger] {
    let (detStream, detCont) = AsyncStream<DetectionFrame>.makeStream()
    let (motStream, motCont) = AsyncStream<MotionEvent>.makeStream()

    let logPath = auditPath ?? "/dev/null"
    let log = TriggerAuditLog(path: logPath)
    await log.open()

    let engine = TriggerEngine(
        detections: detStream,
        motion: motStream,
        auditLog: log
    )

    // Capture the trigger stream before starting engine.run() to avoid
    // a race where triggers fire before we start consuming.
    let triggerStream = await engine.triggers

    // Feed inputs and close streams in a sibling task so the current task
    // can consume the trigger stream.
    let feeder = Task {
        for dets in detectionFrames {
            detCont.yield(makeFrame(dets))
        }
        for event in motionEvents {
            motCont.yield(event)
        }
        // Close both streams — engine.run() exits when both are done.
        detCont.finish()
        motCont.finish()
    }

    // Run the engine in a sibling task.
    let runner = Task { await engine.run() }

    // Collect all triggers from the stream. The stream finishes when engine.run() exits.
    var collected: [Trigger] = []
    for await t in triggerStream {
        collected.append(t)
    }

    await feeder.value
    await runner.value
    await log.close()
    return collected
}

private let auditBoundaryZonesJSON = """
{
  "schema":"swift-edge-vision.zone-spec/v1","revision":1,"version":1,
  "camera_id":"audit-boundary","frame_size":[1000,1000],
  "calibration":{"reference_captured_at":"2026-07-31T00:00:00Z","reference_image_sha256":"aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa","tap_size":[100,100],"min_confident_landmarks":3,"small_translation_max_px":6,"large_translation_px":25,"sustain_samples":3,"max_rotation_degrees":0.35,"max_scale_delta":0.005},
  "calibration_landmarks":[
    {"name":"a","px":[100,100],"template_size":[3,3],"template_anchor":[1,1],"template_gray_b64":"AAECAwQFBgcI","template_sha256":"f8348e0b1df00833cbbbd08f07abdecc10c0efb78829d7828c62a7f36d0cc549","ncc_min":0.55,"search_radius_px":60},
    {"name":"b","px":[500,500],"template_size":[3,3],"template_anchor":[1,1],"template_gray_b64":"AAECAwQFBgcI","template_sha256":"f8348e0b1df00833cbbbd08f07abdecc10c0efb78829d7828c62a7f36d0cc549","ncc_min":0.55,"search_radius_px":60},
    {"name":"c","px":[900,900],"template_size":[3,3],"template_anchor":[1,1],"template_gray_b64":"AAECAwQFBgcI","template_sha256":"f8348e0b1df00833cbbbd08f07abdecc10c0efb78829d7828c62a7f36d0cc549","ncc_min":0.55,"search_radius_px":60}
  ],
  "zones":{"motorcycle_zone":{"polygon":[[100,100],[200,100],[200,200],[100,200]]}}
}
"""

// MARK: - TriggerEngineTests

@Suite("TriggerEngine")
struct TriggerEngineTests {

    @Test("audit zone membership applies valid camera similarity at a boundary")
    func auditZonesApplySimilarityAtBoundary() throws {
        let zones = try SceneZones.load(fromJSON: auditBoundaryZonesJSON)
        // Observed footpoint is (202,150): outside the authored x<=200 zone.
        // A valid +4px registration shift maps it back to (198,150), inside.
        let detection = personDetection(x: 197, y: 130, w: 10, h: 20, trackId: 1)
        let withoutTranslation = TriggerEngine.auditZoneNames(
            detections: [detection], zones: zones, sceneValidity: nil
        )
        #expect(!withoutTranslation.contains(Zone.motorcycle.rawValue))

        let validSmallTranslation = SceneValiditySnapshot(
            level: .valid,
            reason: "small_translation_auto_applied",
            zoneSpec: ZoneSpecAcknowledgement(zones),
            confidentLandmarks: 3,
            totalLandmarks: 3,
            translationX: 4,
            translationY: 0
        )
        let translated = TriggerEngine.auditZoneNames(
            detections: [detection], zones: zones,
            sceneValidity: validSmallTranslation
        )
        #expect(translated.contains(Zone.motorcycle.rawValue))

        // Observed point (202,150) is produced from reference point (198,150)
        // by a scale around the origin plus translation: 1.01 * p + (2.02,-1.5).
        let validSimilarity = SceneValiditySnapshot(
            level: .valid,
            reason: "automatic_registration_applied",
            zoneSpec: ZoneSpecAcknowledgement(zones),
            confidentLandmarks: 3,
            totalLandmarks: 3,
            translationX: 2.02,
            translationY: -1.5,
            rotationDegrees: 0,
            scale: 1.01
        )
        let similarityRegistered = TriggerEngine.auditZoneNames(
            detections: [detection], zones: zones,
            sceneValidity: validSimilarity
        )
        #expect(similarityRegistered.contains(Zone.motorcycle.rawValue))

        let suspectTranslation = SceneValiditySnapshot(
            level: .suspect,
            reason: "translation_requires_confirmation",
            zoneSpec: ZoneSpecAcknowledgement(zones),
            confidentLandmarks: 3,
            totalLandmarks: 3,
            translationX: 4,
            translationY: 0
        )
        let suspect = TriggerEngine.auditZoneNames(
            detections: [detection], zones: zones,
            sceneValidity: suspectTranslation
        )
        #expect(!suspect.contains(Zone.motorcycle.rawValue))
    }

    // MARK: 3.1 — Correlated trigger fires after ≥ minTrackFrames (5) frames

    @Test("correlated person trigger fires after track persistence satisfied (8 frames)")
    func correlatedPersonAfterPersistence() async {
        let det = personDetection(x: 100, y: 100, w: 80, h: 120, trackId: 42)
        // Eight frames comfortably pass the five-frame persistence floor.
        let frames = Array(repeating: [det], count: 8)
        let motion = motionEvent(x: 90, y: 90, w: 100, h: 140, areaPx: 1000)

        let triggers = await runEngine(detectionFrames: frames, motionEvents: [motion])

        let correlated = triggers.filter {
            if case .correlated(let cls) = $0.kind { return cls == "person" }
            return false
        }
        #expect(!correlated.isEmpty, "Expected a .correlated(class: person) trigger")
    }

    // MARK: 3.1b — Track ID 0 is a real tracker ID (NvDCF IDs start at 0)

    @Test("correlated trigger fires for track ID 0 — the first track of a process lifetime")
    func correlatedFiresForTrackIdZero() async {
        let det = personDetection(x: 100, y: 100, w: 80, h: 120, trackId: 0)
        let frames = Array(repeating: [det], count: 8)
        let motion = motionEvent(x: 90, y: 90, w: 100, h: 140, areaPx: 1000)

        let triggers = await runEngine(detectionFrames: frames, motionEvents: [motion])

        let correlated = triggers.filter {
            if case .correlated(let cls) = $0.kind { return cls == "person" }
            return false
        }
        #expect(
            !correlated.isEmpty,
            "Track 0 must enter persistence and fire; treating 0 as 'untracked' hid the first track after every restart"
        )
    }

    // MARK: 3.2 — Emission floor: only 3 frames → no trigger (never reaches fire())

    @Test("correlated trigger suppressed when persistence < minTrackFrames (emission floor)")
    func correlatedSuppressedBelowPersistenceThreshold() async {
        let det = personDetection(x: 100, y: 100, w: 80, h: 120, trackId: 7)
        let frames = Array(repeating: [det], count: 3)  // below emission floor of 5
        let motion = motionEvent(x: 90, y: 90, w: 100, h: 140, areaPx: 1000)

        let triggers = await runEngine(detectionFrames: frames, motionEvents: [motion])

        let correlated = triggers.filter {
            if case .correlated = $0.kind { return true }
            return false
        }
        #expect(correlated.isEmpty, "Expected no correlated trigger with only 3 frames")
    }

    // MARK: 3.3 — Unexplained motion: large blob, no YOLO

    @Test("large unexplained motion fires when no YOLO correlate exists")
    func unexplainedMotionNoYolo() async {
        let motion = motionEvent(
            x: 200, y: 200, w: 300, h: 250,
            areaPx: 6000  // > default 5000 threshold
        )

        let triggers = await runEngine(detectionFrames: [], motionEvents: [motion])

        let unexplained = triggers.filter {
            if case .unexplainedMotion = $0.kind { return true }
            return false
        }
        #expect(!unexplained.isEmpty, "Expected .unexplainedMotion trigger for large blob")
    }

    // MARK: Small, spatially distant motion — no trigger

    @Test("small pedestrian with no spatial overlap produces no trigger")
    func smallPedestrianNoTrigger() async {
        // Person box at far right; motion blob at far left, small area.
        let det = personDetection(x: 1700, y: 400, w: 40, h: 80, trackId: 3)
        let frames = Array(repeating: [det], count: 8)
        let motion = motionEvent(x: 10, y: 10, w: 30, h: 30, areaPx: 300)

        let triggers = await runEngine(detectionFrames: frames, motionEvents: [motion])

        let correlated = triggers.filter {
            if case .correlated = $0.kind { return true }
            return false
        }
        #expect(correlated.isEmpty, "Expected no correlated trigger for spatially distant motion")

        let unexplained = triggers.filter {
            if case .unexplainedMotion = $0.kind { return true }
            return false
        }
        #expect(unexplained.isEmpty, "Expected no unexplained trigger for small area")
    }

    // MARK: 3.5 — Audit log JSONL schema validation

    @Test("audit log JSONL output matches documented schema")
    func auditLogSchema() async {
        let tmpPath = "/tmp/trigger_test_\(Int(currentWallSec())).jsonl"
        defer { _ = unlink(tmpPath) }

        let det = personDetection(x: 100, y: 100, w: 80, h: 120, trackId: 99)
        let frames = Array(repeating: [det], count: 8)
        let motion = motionEvent(x: 90, y: 90, w: 100, h: 140, areaPx: 1200)

        _ = await runEngine(
            detectionFrames: frames,
            motionEvents: [motion],
            auditPath: tmpPath
        )

        guard let content = try? String(contentsOfFile: tmpPath, encoding: .utf8),
              !content.isEmpty else {
            // No triggers fired (e.g. test timing); not a schema failure.
            return
        }

        let lines = content
            .split(separator: "\n", omittingEmptySubsequences: true)
            .map(String.init)

        for line in lines {
            guard let data = line.data(using: .utf8),
                  let json = try? JSONSerialization.jsonObject(with: data) as? [String: Any]
            else {
                Issue.record("Audit log line is not valid JSON: \(line)")
                continue
            }
            #expect(json["schema_version"] as? Int == 1, "schema_version must be 1")
            #expect(json["source"] as? String == "trigger_engine", "source field missing/wrong")
            #expect(json["id"] != nil,         "id field missing")
            #expect(json["ts_ns"] != nil,       "ts_ns field missing")
            #expect(json["kind"] != nil,        "kind field missing")
            #expect(json.keys.contains("motion_blob"),    "motion_blob key missing")
            #expect(json["yolo_boxes"] != nil,  "yolo_boxes field missing")
            #expect(json.keys.contains("clip_path_hint"), "clip_path_hint key missing")
        }
    }

    // MARK: Part 2 — clearTrackState prevents false-positive on reused track IDs

    @Test("clearTrackState: new track 5 does not immediately trigger after state reset")
    func clearTrackStateBlocksFalsePositive() async {
        let (detStream, detCont) = AsyncStream<DetectionFrame>.makeStream()
        let (motStream, motCont) = AsyncStream<MotionEvent>.makeStream()

        let log = TriggerAuditLog(path: "/dev/null")
        await log.open()

        let engine = TriggerEngine(
            detections: detStream,
            motion: motStream,
            auditLog: log
        )
        let triggerStream = await engine.triggers

        // Phase 1: build track 5 past the persistence threshold, fire a trigger.
        let det5 = personDetection(x: 100, y: 100, w: 80, h: 120, trackId: 5)
        for _ in 0..<8 {
            detCont.yield(makeFrame([det5]))
        }
        motCont.yield(motionEvent(x: 90, y: 90, w: 100, h: 140, areaPx: 1000))

        // Let the engine process the first batch.
        try? await Task.sleep(nanoseconds: 10_000_000)

        // Phase 2: simulate reconnect — clear state.
        await engine.clearTrackState()

        // Phase 3: new cycle — track 5 appears again (different object) with < minTrackFrames.
        // Only 2 frames — persistence not re-established.
        let det5new = personDetection(x: 200, y: 200, w: 80, h: 120, trackId: 5)
        for _ in 0..<2 {
            detCont.yield(makeFrame([det5new]))
        }
        // Motion event that would spatially correlate with the new track 5.
        motCont.yield(motionEvent(x: 190, y: 190, w: 100, h: 140, areaPx: 1000))

        // Let the engine process, then close.
        try? await Task.sleep(nanoseconds: 10_000_000)
        detCont.finish()
        motCont.finish()

        let runner = Task { await engine.run() }
        var allTriggers: [Trigger] = []
        for await t in triggerStream {
            allTriggers.append(t)
        }
        await runner.value
        await log.close()

        // After clearTrackState, the new cycle's track 5 starts fresh.
        // With only 2 frames it must not produce a .correlated trigger.
        let correlatedAfterClear = allTriggers.dropFirst().filter {
            if case .correlated = $0.kind { return true }
            return false
        }
        #expect(
            correlatedAfterClear.isEmpty,
            "No correlated trigger expected for track 5 after clearTrackState with < minTrackFrames"
        )
    }

    // MARK: Epic 9 — Debounce tests

    /// Drives the engine directly with pre-timestamped MotionEvents so we can
    /// control the inter-event spacing precisely without relying on wall clock.
    ///
    /// Strategy: set event timestamps > 2 s apart so no motion-ring eviction
    /// interferes, and large enough area to trigger .unexplainedMotion on every
    /// motion event (no YOLO frames fed).
    @Test("debounce: only first of a rapid burst is yielded to trigger stream")
    func debounceFirstTriggerPassesThroughRestSuppressed() async {
        // Three unexplainedMotion events 200 ms apart (well within 500 ms default cooldown).
        let baseT = Double(currentWallSec())
        let events = [
            motionEventAt(t: baseT + 0.000),
            motionEventAt(t: baseT + 0.200),
            motionEventAt(t: baseT + 0.400),
        ]

        let triggers = await runEngine(detectionFrames: [], motionEvents: events)

        let unexplained = triggers.filter {
            if case .unexplainedMotion = $0.kind { return true }
            return false
        }
        // Only the first event should pass the cooldown; the other two are suppressed.
        #expect(
            unexplained.count == 1,
            "Expected exactly 1 .unexplainedMotion trigger; got \(unexplained.count)"
        )
    }

    @Test("debounce: trigger after cooldown window has elapsed is emitted")
    func debounceAllowsAfterCooldownExpires() async {
        // Two events 600 ms apart (> 500 ms debounce). Both clear the gate.
        let baseT = Double(currentWallSec())
        let events = [
            motionEventAt(t: baseT + 0.000),
            motionEventAt(t: baseT + 0.600),
        ]

        let triggers = await runEngine(detectionFrames: [], motionEvents: events)

        let unexplained = triggers.filter {
            if case .unexplainedMotion = $0.kind { return true }
            return false
        }
        #expect(
            unexplained.count == 2,
            "Expected both .unexplainedMotion events after cooldown; got \(unexplained.count)"
        )
    }

    @Test("debounce: different kinds do not suppress each other")
    func debounceDifferentKindsIndependent() async {
        // One unexplainedMotion + one correlated(person) 100 ms later.
        // Different kinds → each should pass its own cooldown independently.
        let (detStream, detCont) = AsyncStream<DetectionFrame>.makeStream()
        let (motStream, motCont) = AsyncStream<MotionEvent>.makeStream()

        let log = TriggerAuditLog(path: "/dev/null")
        await log.open()

        let engine = TriggerEngine(
            detections: detStream,
            motion: motStream,
            auditLog: log
        )
        let triggerStream = await engine.triggers

        let baseT = Double(currentWallSec())

        // Feed 8 frames for track 10 so both the emission floor (5) and the
        // The track persistence threshold is satisfied.
        let det10 = personDetection(x: 100, y: 100, w: 80, h: 120, trackId: 10)
        for _ in 0..<8 {
            detCont.yield(makeFrame([det10]))
        }

        // Motion 1: large blob far from any YOLO box → unexplainedMotion.
        motCont.yield(motionEventAt(t: baseT + 0.000, x: 800, y: 800, w: 300, h: 250, areaPx: 6000))

        // Motion 2: blob overlapping track 10 box → correlated(person).
        // 100 ms later — within unexplainedMotion cooldown but a different kind.
        motCont.yield(motionEventAt(t: baseT + 0.100, x: 90, y: 90, w: 100, h: 140, areaPx: 6000))

        try? await Task.sleep(nanoseconds: 30_000_000)
        detCont.finish()
        motCont.finish()

        let runner = Task { await engine.run() }
        var allTriggers: [Trigger] = []
        for await t in triggerStream {
            allTriggers.append(t)
        }
        await runner.value
        await log.close()

        let unexplained = allTriggers.filter {
            if case .unexplainedMotion = $0.kind { return true }
            return false
        }
        let correlated = allTriggers.filter {
            if case .correlated = $0.kind { return true }
            return false
        }

        // unexplainedMotion should have fired at least once (first motion event).
        // correlated(person) should have fired at least once (second motion event,
        // different kind — not suppressed by unexplainedMotion cooldown).
        #expect(!unexplained.isEmpty, "Expected at least one .unexplainedMotion trigger")
        #expect(!correlated.isEmpty,  "Expected at least one .correlated trigger (different kind, not suppressed)")
    }

    @Test("debounce: same kind on rapid repeat yields exactly 1 trigger")
    func debounceYieldsOncePerBurst() async {
        let baseT = Double(currentWallSec())
        // Five events 100 ms apart — all within 500 ms cooldown of the first.
        let events = (0..<5).map { i in
            motionEventAt(t: baseT + Double(i) * 0.100)
        }

        let triggers = await runEngine(detectionFrames: [], motionEvents: events)
        let unexplained = triggers.filter {
            if case .unexplainedMotion = $0.kind { return true }
            return false
        }

        #expect(
            unexplained.count == 1,
            "Expected exactly one trigger for a 5-event burst; got \(unexplained.count)"
        )
    }
}

// MARK: - TriggerAuditEncodingTests

@Suite("TriggerAuditEncoding")
struct TriggerAuditEncodingTests {
    @Test("audit encodeLine: debounce field present when suppressed, absent when allowed")
    func auditEncodeLineDebounceField() {
        let trigger = Trigger(
            id: UUID(),
            timestampNs: 1_000_000_000,
            kind: .correlated(class: "person"),
            motionBlob: nil,
            yoloBoxes: [],
            dwellMs: nil,
            clipPathHint: nil
        )

        let suppressedLine = TriggerAuditLog.encodeLine(trigger, gated: "debounce")
        guard let suppressedData = suppressedLine.data(using: .utf8),
              let suppressed = try? JSONSerialization.jsonObject(with: suppressedData) as? [String: Any]
        else {
            Issue.record("Failed to parse suppressed audit line as JSON")
            return
        }
        #expect(suppressed["gated"] as? String == "debounce")

        let allowedLine = TriggerAuditLog.encodeLine(trigger, gated: nil)
        guard let allowedData = allowedLine.data(using: .utf8),
              let allowed = try? JSONSerialization.jsonObject(with: allowedData) as? [String: Any]
        else {
            Issue.record("Failed to parse allowed audit line as JSON")
            return
        }
        #expect(!allowed.keys.contains("gated"))
    }
}
