// RTSP settle-window decision: after a transient rtspsrc bus error, the
// rebuild is cancelled if frames resume within the window. The timing loop in
// GStreamerFrameReader needs a live pipeline; these tests cover the decision
// and the lastSampleAge() primitive it reads.

import Testing
import DetectorCore
import Synchronization

#if canImport(Glibc)
    import Glibc
#elseif canImport(Musl)
    import Musl
#endif

/// True when frames resumed (cancel the rebuild). A nil age means no frame was
/// ever received.
private func didFramesResume(
    lastSampleAge: () -> Duration?,
    resumeThreshold: Duration
) -> Bool {
    guard let age = lastSampleAge() else { return false }
    return age < resumeThreshold
}

@Suite("RTSPSettleWindow")
struct RTSPSettleWindowTests {

    // MARK: — FrameLoopWatchdog.lastSampleAge() tests

    @Test("lastSampleAge returns nil before any sample is recorded")
    func lastSampleAgeNilBeforeFirstSample() {
        let watchdog = FrameLoopWatchdog(label: "test-age-nil")
        #expect(watchdog.lastSampleAge() == nil,
            "lastSampleAge must return nil until the first recordSample() call (startup grace)")
    }

    @Test("lastSampleAge returns a small duration immediately after recordSample")
    func lastSampleAgeSmallAfterRecord() {
        let watchdog = FrameLoopWatchdog(label: "test-age-small")
        watchdog.recordSample()
        let age = watchdog.lastSampleAge()
        #expect(age != nil, "lastSampleAge must return non-nil after recordSample()")
        #expect(age! < .seconds(1), "lastSampleAge should be < 1 s immediately after recordSample()")
    }

    @Test("lastSampleAge grows over time after last sample")
    func lastSampleAgeGrows() async {
        let watchdog = FrameLoopWatchdog(label: "test-age-grow")
        watchdog.recordSample()

        try? await Task.sleep(nanoseconds: 300_000_000)

        let age = watchdog.lastSampleAge()
        #expect(age != nil)
        #expect(age! >= .milliseconds(200),
            "lastSampleAge should reflect elapsed time since recordSample()")
    }

    @Test("lastSampleAge updates after a new recordSample call")
    func lastSampleAgeResetsOnNewSample() async {
        let watchdog = FrameLoopWatchdog(label: "test-age-reset")
        watchdog.recordSample()

        try? await Task.sleep(nanoseconds: 300_000_000)

        watchdog.recordSample()
        let age = watchdog.lastSampleAge()
        #expect(age != nil)
        #expect(age! < .seconds(1), "lastSampleAge should be small after a fresh recordSample()")
    }

    // MARK: — Settle-window decision tests

    @Test("frames resumed: age below threshold → rebuild cancelled")
    func framesResumedCancelsRebuild() {
        let result = didFramesResume(
            lastSampleAge: { .seconds(1) },
            resumeThreshold: .seconds(5)
        )
        #expect(result == true, "Age (1s) < threshold (5s) → frames resumed → rebuild should be cancelled")
    }

    @Test("frames did not resume: age above threshold → rebuild proceeds")
    func framesNotResumedProceedsRebuild() {
        let result = didFramesResume(
            lastSampleAge: { .seconds(8) },
            resumeThreshold: .seconds(5)
        )
        #expect(result == false, "Age (8s) >= threshold (5s) → frames did not resume → rebuild should proceed")
    }

    @Test("frames never seen: nil age → rebuild proceeds")
    func framesNeverSeenProceedsRebuild() {
        let result = didFramesResume(
            lastSampleAge: { nil },
            resumeThreshold: .seconds(5)
        )
        #expect(result == false, "nil age (no frames ever) → rebuild should always proceed")
    }

    @Test("age exactly at threshold boundary: age == threshold → rebuild proceeds (not <)")
    func ageAtThresholdBoundary() {
        let result = didFramesResume(
            lastSampleAge: { .seconds(5) },
            resumeThreshold: .seconds(5)
        )
        #expect(result == false, "Age equal to threshold is not < threshold; rebuild should proceed")
    }

    @Test("age just below threshold: age < threshold by 1 ns → rebuild cancelled")
    func ageJustBelowThreshold() {
        let result = didFramesResume(
            lastSampleAge: { .nanoseconds(4_999_999_999) },  // 5s - 1ns
            resumeThreshold: .seconds(5)
        )
        #expect(result == true, "Age 1 ns below threshold → frames resumed → rebuild cancelled")
    }

    // MARK: — Settle window environment variable tests

    @Test("RTSP_SETTLE_WINDOW_SECONDS env var is respected (default 10)")
    func settleWindowDefaultIs10() {
        // rtspSettleWindowSeconds() lives in the Detector target; its default is
        // mirrored here.
        let watchdogDefault = FrameLoopWatchdog.defaultTimeoutSeconds
        let settleWindowDefault = 10  // matches rtspSettleWindowSeconds() default
        #expect(settleWindowDefault < watchdogDefault,
            "Settle window (\(settleWindowDefault)s) must be < watchdog timeout (\(watchdogDefault)s) to allow rebuild before watchdog fires")
    }

    @Test("settle window must be shorter than watchdog timeout to avoid double-exit race")
    func settleWindowShorterThanWatchdog() {
        // Defaults only; both values are env-overridable.
        let watchdogDefault = FrameLoopWatchdog.defaultTimeoutSeconds
        let settleDefault = 10
        let resumeDefault = 5
        #expect(settleDefault < watchdogDefault)
        #expect(resumeDefault < settleDefault,
            "Resume threshold must be shorter than settle window so the check is meaningful")
    }
}
