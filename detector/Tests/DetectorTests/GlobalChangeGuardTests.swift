// GlobalChangeGuardTests.swift
// Threshold classification and episode lifecycle for GlobalChangeGuard, driven
// with MotionEvents of known fg/total ratios.

import Testing
import DetectorCore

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
}
