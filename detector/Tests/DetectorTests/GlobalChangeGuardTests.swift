// GlobalChangeGuardTests.swift
// Unit tests for GlobalChangeGuard — lightning-guard threshold classification.
//
// These tests drive GlobalChangeGuard.evaluate(_:) directly with synthetic
// MotionEvents that have known fgPixelCount/totalPixels ratios, and assert
// the episode lifecycle (start, active, hold, end).
//
// Manual-verification note for IR-cut events:
//   IR-cut flips happen at dusk (~sunset) and dawn (~sunrise) — roughly twice
//   daily.  When the guard fires, the log should show:
//
//     [global-change] episode_start fg=54321/57600 ratio=0.943 threshold=0.800
//     ... (frames where fg/total > 0.80 continue; log is quiet per-frame) ...
//     [global-change] episode_end duration_ms=2450
//
//   On those frames the SSE payload from DetectionBroadcaster will include
//   "global_change":true.  To observe:
//     $ journalctl -u detector -f | grep 'global-change'
//     $ curl -sN http://device:9090/api/detections/stream | grep global_change
//
//   The notifier treats "global_change":true as a lighting event and skips
//   the TAMPER h/w signal path.  Field absent = normal detection.

import Testing
import DetectorCore

#if canImport(Glibc)
    import Glibc
#elseif canImport(Musl)
    import Musl
#endif

// MARK: - Helpers

/// Build a MotionEvent with explicit fg/total pixel counts.
/// areaPx and other fields don't matter for GlobalChangeGuard tests.
private func motionEventWithFG(fg: Int, total: Int = 57600) -> MotionEvent {
    MotionEvent(
        t: 0,
        blobBbox: MotionEvent.BlobBbox(x: 0, y: 0, w: 100, h: 100),
        areaPx: 1000,
        peakIntensity: 200,
        fgPixelCount: fg,
        totalPixels: total
    )
}

// MARK: - GlobalChangeGuardTests

@Suite("GlobalChangeGuard")
struct GlobalChangeGuardTests {

    // MARK: Threshold classification

    @Test("event with fg/total > threshold is classified as global-change")
    func aboveThresholdIsGlobalChange() async {
        let guard_ = GlobalChangeGuard()
        // Default threshold is 0.80; use 0.90 (51 840 / 57 600).
        let event = motionEventWithFG(fg: 51840)
        let result = await guard_.evaluate(event)
        #expect(result == true, "fg/total=0.90 > 0.80 threshold must be classified as global-change")
        #expect(await guard_.isActive == true, "episode must be active after first global-change frame")
    }

    @Test("event with fg/total < threshold is NOT classified as global-change")
    func belowThresholdIsNotGlobalChange() async {
        let guard_ = GlobalChangeGuard()
        // 0.50 ratio — well below 0.80 threshold.
        let event = motionEventWithFG(fg: 28800)
        let result = await guard_.evaluate(event)
        #expect(result == false, "fg/total=0.50 < 0.80 must not be classified as global-change")
        #expect(await guard_.isActive == false, "no episode should be active")
    }

    @Test("event with totalPixels=0 returns false (guard not populated by C shim)")
    func zeroTotalPixelsReturnsFalse() async {
        let guard_ = GlobalChangeGuard()
        // Older shim or test fixture that didn't populate the field.
        let event = MotionEvent(
            t: 0,
            blobBbox: MotionEvent.BlobBbox(x: 0, y: 0, w: 100, h: 100),
            areaPx: 1000,
            peakIntensity: 200,
            fgPixelCount: 0,
            totalPixels: 0
        )
        let result = await guard_.evaluate(event)
        #expect(result == false, "totalPixels=0 must return false (unpopulated field)")
    }

    // MARK: Episode lifecycle

    @Test("episode becomes active on first above-threshold frame and stays active")
    func episodeBeginsAndStaysActive() async {
        let guard_ = GlobalChangeGuard()

        // Frame 1 — starts the episode.
        let e1 = motionEventWithFG(fg: 50000)
        let r1 = await guard_.evaluate(e1)
        #expect(r1 == true)
        #expect(await guard_.isActive == true)

        // Frame 2 — also above threshold; episode still active.
        let e2 = motionEventWithFG(fg: 52000)
        let r2 = await guard_.evaluate(e2)
        #expect(r2 == true)
        #expect(await guard_.isActive == true)
    }

    @Test("hold period: episode stays active within holdDurationNs after last above-threshold frame")
    func holdPeriodKeepsEpisodeActive() async {
        // Use a very short hold for the test so we don't wait real time.
        // We do this by setting GLOBAL_CHANGE_HOLD_MS=500 before the guard is
        // created.  Swift static lets are lazy — the guard reads the env at
        // its own init, but GlobalChangeGuard.holdDurationNs is read from the
        // static lazy computed property on init of *each* guard instance.
        //
        // NOTE: because GlobalChangeGuard.holdDurationNs is a static let that
        // is read once at process startup, we can't easily override it per-test
        // without process restart.  Instead we test the hold semantics by
        // evaluating a below-threshold frame immediately after an above-threshold
        // one, which must return true (hold has not expired — zero time has passed).
        let guard_ = GlobalChangeGuard()

        // Prime the episode.
        let eHigh = motionEventWithFG(fg: 50000)
        _ = await guard_.evaluate(eHigh)
        #expect(await guard_.isActive == true)

        // Immediately evaluate a below-threshold frame.  Wall-clock time hasn't
        // advanced (< holdDurationNs of 2 s), so the episode must still be active.
        let eLow = motionEventWithFG(fg: 1000)  // 0.017 ratio — below threshold
        let r = await guard_.evaluate(eLow)
        #expect(r == true, "hold period must keep episode active immediately after last high frame")
        #expect(await guard_.isActive == true)
    }

    // MARK: Integration with TriggerEngine

    @Test("TriggerEngine suppresses MotionEvent when GlobalChangeGuard is active")
    func triggerEngineSupressesMotionOnGlobalChange() async {
        // Build a guard that is already in an active episode.
        let guard_ = GlobalChangeGuard()

        // Prime the episode by evaluating a high-fg event.
        let highFGEvent = motionEventWithFG(fg: 50000)  // 0.868 > 0.80
        _ = await guard_.evaluate(highFGEvent)
        #expect(await guard_.isActive == true)

        let (detStream, detCont) = AsyncStream<DetectionFrame>.makeStream()
        let (motStream, motCont) = AsyncStream<MotionEvent>.makeStream()

        let log = TriggerAuditLog(path: "/dev/null")
        await log.open()

        let engine = TriggerEngine(
            detections: detStream,
            motion: motStream,
            auditLog: log,
            globalChangeGuard: guard_
        )
        let triggerStream = await engine.triggers

        // Feed 8 frames of a persistent person track.
        let det = Detection(
            x: 100, y: 100, width: 80, height: 120,
            classId: 3,  // person
            confidence: 0.9,
            trackId: 42,
            frameNum: 0
        )
        let timing = FrameTiming(
            decodeMs: 0, streammuxMs: 0, inferenceMs: 0,
            preprocessMs: 0, postprocessMs: 0,
            ptsNs: -1, rtpTimestamp90k: -1
        )
        for _ in 0..<8 {
            detCont.yield(DetectionFrame(detections: [det], frameLatencyNs: 0, timing: timing))
        }

        // Feed a MotionEvent that would normally trigger (large blob, overlapping box).
        // Because the guard is active, TriggerEngine must suppress it.
        let motEvent = MotionEvent(
            t: Double(currentWallSecForTest()),
            blobBbox: MotionEvent.BlobBbox(x: 90, y: 90, w: 100, h: 140),
            areaPx: 6000,
            peakIntensity: 180,
            fgPixelCount: 50000,  // still above threshold — guard stays active
            totalPixels: 57600
        )
        motCont.yield(motEvent)

        try? await Task.sleep(nanoseconds: 30_000_000)  // let engine process

        detCont.finish()
        motCont.finish()

        let runner = Task { await engine.run() }
        var collected: [Trigger] = []
        for await t in triggerStream {
            collected.append(t)
        }
        await runner.value
        await log.close()

        #expect(
            collected.isEmpty,
            "TriggerEngine must emit no triggers when GlobalChangeGuard is active; got \(collected.count)"
        )
    }

    @Test("TriggerEngine fires normally when no GlobalChangeGuard is set")
    func triggerEngineFiresWithoutGuard() async {
        let (detStream, detCont) = AsyncStream<DetectionFrame>.makeStream()
        let (motStream, motCont) = AsyncStream<MotionEvent>.makeStream()

        let log = TriggerAuditLog(path: "/dev/null")
        await log.open()

        // No guard — nil default.
        let engine = TriggerEngine(
            detections: detStream,
            motion: motStream,
            auditLog: log
        )
        let triggerStream = await engine.triggers

        let det = Detection(
            x: 100, y: 100, width: 80, height: 120,
            classId: 3, confidence: 0.9,
            trackId: 77, frameNum: 0
        )
        let timing = FrameTiming(
            decodeMs: 0, streammuxMs: 0, inferenceMs: 0,
            preprocessMs: 0, postprocessMs: 0,
            ptsNs: -1, rtpTimestamp90k: -1
        )
        for _ in 0..<8 {
            detCont.yield(DetectionFrame(detections: [det], frameLatencyNs: 0, timing: timing))
        }

        let motEvent = MotionEvent(
            t: Double(currentWallSecForTest()),
            blobBbox: MotionEvent.BlobBbox(x: 90, y: 90, w: 100, h: 140),
            areaPx: 6000,
            peakIntensity: 180,
            fgPixelCount: 0,   // not populated — totalPixels=0 → guard returns false
            totalPixels: 0
        )
        motCont.yield(motEvent)

        try? await Task.sleep(nanoseconds: 30_000_000)
        detCont.finish()
        motCont.finish()

        let runner = Task { await engine.run() }
        var collected: [Trigger] = []
        for await t in triggerStream {
            collected.append(t)
        }
        await runner.value
        await log.close()

        // A correlated trigger should fire (person track + overlapping motion).
        let correlated = collected.filter {
            if case .correlated(let cls) = $0.kind { return cls == "person" }
            return false
        }
        #expect(
            !correlated.isEmpty,
            "TriggerEngine must fire normally when no guard is configured"
        )
    }

    // MARK: SSE payload shape
    //
    // DetectionBroadcaster lives in the Detector executableTarget and cannot be
    // imported by DetectorTests.  The SSE JSON shape is verified manually:
    //
    //   Active episode:
    //     curl -sN http://device:9090/api/detections/stream \
    //       | grep '"global_change":true'
    //     → data: {"frameNum":...,"detections":[...],"global_change":true}
    //
    //   No episode:
    //     → data: {"frameNum":...,"detections":[...]}
    //     (field absent — notifier treats absent as normal operation)
    //
    // The encodeFrame implementation is in DetectionBroadcaster.swift and the
    // logic is reviewed there: when globalChange==true, ",\"global_change\":true"
    // is appended before the closing brace.
}

// MARK: - Clock helper (avoids importing TriggerEngine internals)

private func currentWallSecForTest() -> Int {
    var ts = timespec()
    clock_gettime(CLOCK_REALTIME, &ts)
    return Int(ts.tv_sec)
}
