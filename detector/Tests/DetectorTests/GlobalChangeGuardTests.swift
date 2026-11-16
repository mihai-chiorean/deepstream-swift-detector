// GlobalChangeGuardTests.swift
// Threshold classification and episode lifecycle for GlobalChangeGuard, driven
// with MotionEvents of known fg/total ratios, plus its effect on TriggerEngine.

import Testing
import DetectorCore

#if canImport(Glibc)
    import Glibc
#elseif canImport(Musl)
    import Musl
#endif

// MARK: - Helpers

/// The guard reads only fgPixelCount / totalPixels.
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
        // 51 840 / 57 600 = 0.90, above the default 0.80.
        let event = motionEventWithFG(fg: 51840)
        let result = await guard_.evaluate(event)
        #expect(result == true, "fg/total=0.90 > 0.80 threshold must be classified as global-change")
        #expect(await guard_.isActive == true, "episode must be active after first global-change frame")
    }

    @Test("event with fg/total < threshold is NOT classified as global-change")
    func belowThresholdIsNotGlobalChange() async {
        let guard_ = GlobalChangeGuard()
        let event = motionEventWithFG(fg: 28800)
        let result = await guard_.evaluate(event)
        #expect(result == false, "fg/total=0.50 < 0.80 must not be classified as global-change")
        #expect(await guard_.isActive == false, "no episode should be active")
    }

    @Test("event with totalPixels=0 returns false (guard not populated by C shim)")
    func zeroTotalPixelsReturnsFalse() async {
        let guard_ = GlobalChangeGuard()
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

        let e1 = motionEventWithFG(fg: 50000)
        let r1 = await guard_.evaluate(e1)
        #expect(r1 == true)
        #expect(await guard_.isActive == true)

        let e2 = motionEventWithFG(fg: 52000)
        let r2 = await guard_.evaluate(e2)
        #expect(r2 == true)
        #expect(await guard_.isActive == true)
    }

    @Test("hold period: episode stays active within holdDurationNs after last above-threshold frame")
    func holdPeriodKeepsEpisodeActive() async {
        // holdDurationNs is read from the environment once per process, so
        // this checks only that a low frame right after a high one is held.
        let guard_ = GlobalChangeGuard()

        let eHigh = motionEventWithFG(fg: 50000)
        _ = await guard_.evaluate(eHigh)
        #expect(await guard_.isActive == true)

        let eLow = motionEventWithFG(fg: 1000)
        let r = await guard_.evaluate(eLow)
        #expect(r == true, "hold period must keep episode active immediately after last high frame")
        #expect(await guard_.isActive == true)
    }

    // MARK: Integration with TriggerEngine

    @Test("TriggerEngine suppresses MotionEvent when GlobalChangeGuard is active")
    func triggerEngineSupressesMotionOnGlobalChange() async {
        let guard_ = GlobalChangeGuard()
        let highFGEvent = motionEventWithFG(fg: 50000)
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
        let runner = Task { await engine.run() }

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
        await engine.waitForIngestedFrames(8)

        // Would trigger on its own; the active guard drops it.
        let motEvent = MotionEvent(
            t: Double(currentWallSecForTest()),
            blobBbox: MotionEvent.BlobBbox(x: 90, y: 90, w: 100, h: 140),
            areaPx: 6000,
            peakIntensity: 180,
            fgPixelCount: 50000,
            totalPixels: 57600
        )
        motCont.yield(motEvent)
        detCont.finish()
        motCont.finish()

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

        let engine = TriggerEngine(
            detections: detStream,
            motion: motStream,
            auditLog: log
        )
        let triggerStream = await engine.triggers
        let runner = Task { await engine.run() }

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
        await engine.waitForIngestedFrames(8)

        let motEvent = MotionEvent(
            t: Double(currentWallSecForTest()),
            blobBbox: MotionEvent.BlobBbox(x: 90, y: 90, w: 100, h: 140),
            areaPx: 6000,
            peakIntensity: 180,
            fgPixelCount: 0,
            totalPixels: 0
        )
        motCont.yield(motEvent)
        detCont.finish()
        motCont.finish()

        var collected: [Trigger] = []
        for await t in triggerStream {
            collected.append(t)
        }
        await runner.value
        await log.close()

        let correlated = collected.filter {
            if case .correlated(let cls) = $0.kind { return cls == "person" }
            return false
        }
        #expect(
            !correlated.isEmpty,
            "TriggerEngine must fire normally when no guard is configured"
        )
    }
}

// MARK: - Clock helper

private func currentWallSecForTest() -> Int {
    var ts = timespec()
    clock_gettime(CLOCK_REALTIME, &ts)
    return Int(ts.tv_sec)
}
