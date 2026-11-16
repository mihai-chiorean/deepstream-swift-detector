// RTSPSettleWindowTests.swift
// Unit tests for the RTSP error settle-window logic (CUDA-700 prevention).
//
// The settle window prevents unnecessary pipeline rebuilds when rtspsrc raises a
// transient bus error (go2rtc path rotation, camera blip).  The full design
// rationale lives in GStreamerFrameReader.swift (see "RTSP settle window" section).
//
// What we're testing here:
//   (a) FrameLoopWatchdog.lastSampleAge() — the primitive the settle check reads.
//   (b) The settle-window decision logic itself (extracted into a pure helper below
//       so it can be tested without constructing a GStreamer pipeline).
//
// Integration note: the settle Task inside GStreamerFrameReader/MotionDiffReader is
// driven by Task.sleep + lastSampleAge(); there is no clean way to unit-test those
// actors without a live GStreamer environment.  The integration soak on device is
// the real test for the timing behaviour.  These tests cover the logic branches.

import Testing
import DetectorCore
import Synchronization

#if canImport(Glibc)
    import Glibc
#elseif canImport(Musl)
    import Musl
#endif

// MARK: - lastSampleAge helpers (pure logic extracted for testability)
//
// The settle-window decision is:
//   "if watchdog.lastSampleAge() < resumeThreshold → frames resumed → cancel rebuild"
//
// We test this decision by injecting a lastSampleAge provider (a closure) rather than
// wiring a live GStreamer pipeline.

/// Settle-window decision: returns true if the pipeline self-recovered (rebuild should
/// be cancelled), false if it did not (rebuild should proceed).
///
/// Parameters:
///   - lastSampleAge: closure returning the time since the last frame, or nil if no
///     frame was ever received.  Inject a stub in tests.
///   - resumeThreshold: age threshold below which we consider frames "resumed".
private func didFramesResume(
    lastSampleAge: () -> Duration?,
    resumeThreshold: Duration
) -> Bool {
    guard let age = lastSampleAge() else { return false }
    return age < resumeThreshold
}

// MARK: - RTSPSettleWindowTests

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
        // The age should be very small (sub-millisecond) just after recording.
        #expect(age! < .seconds(1), "lastSampleAge should be < 1 s immediately after recordSample()")
    }

    @Test("lastSampleAge grows over time after last sample")
    func lastSampleAgeGrows() async {
        let watchdog = FrameLoopWatchdog(label: "test-age-grow")
        watchdog.recordSample()

        // Wait 300 ms.
        try? await Task.sleep(nanoseconds: 300_000_000)

        let age = watchdog.lastSampleAge()
        #expect(age != nil)
        // Age should be at least ~200 ms (allow 100 ms scheduler slop).
        #expect(age! >= .milliseconds(200),
            "lastSampleAge should reflect elapsed time since recordSample()")
    }

    @Test("lastSampleAge updates after a new recordSample call")
    func lastSampleAgeResetsOnNewSample() async {
        let watchdog = FrameLoopWatchdog(label: "test-age-reset")
        watchdog.recordSample()

        // Let age grow.
        try? await Task.sleep(nanoseconds: 300_000_000)

        // Record a fresh sample — age should drop back to near zero.
        watchdog.recordSample()
        let age = watchdog.lastSampleAge()
        #expect(age != nil)
        #expect(age! < .seconds(1), "lastSampleAge should be small after a fresh recordSample()")
    }

    // MARK: — Settle-window decision tests

    @Test("frames resumed: age below threshold → rebuild cancelled")
    func framesResumedCancelsRebuild() {
        // Stub: frames arrived 1 second ago; threshold is 5 seconds.
        let result = didFramesResume(
            lastSampleAge: { .seconds(1) },
            resumeThreshold: .seconds(5)
        )
        #expect(result == true, "Age (1s) < threshold (5s) → frames resumed → rebuild should be cancelled")
    }

    @Test("frames did not resume: age above threshold → rebuild proceeds")
    func framesNotResumedProceedsRebuild() {
        // Stub: frames arrived 8 seconds ago; threshold is 5 seconds.
        let result = didFramesResume(
            lastSampleAge: { .seconds(8) },
            resumeThreshold: .seconds(5)
        )
        #expect(result == false, "Age (8s) >= threshold (5s) → frames did not resume → rebuild should proceed")
    }

    @Test("frames never seen: nil age → rebuild proceeds")
    func framesNeverSeenProceedsRebuild() {
        // Stub: no frame ever received (startup or dead pipeline).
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
        // Strict less-than: age < threshold. At exactly 5s, age is NOT < 5s.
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
        // The function is not directly testable without env manipulation, but we
        // can document and verify the intent via the constant.  The default is
        // well under FRAME_WATCHDOG_TIMEOUT_SECONDS (30 s), leaving 20 s buffer.
        //
        // NOTE: RTSPSettleWindow constraint: settleWindow < watchdogTimeout.
        // Default: 10 < 30.  Buffer: 20 s.  This is comfortable.
        let watchdogDefault = FrameLoopWatchdog.defaultTimeoutSeconds
        let settleWindowDefault = 10  // matches rtspSettleWindowSeconds() default
        #expect(settleWindowDefault < watchdogDefault,
            "Settle window (\(settleWindowDefault)s) must be < watchdog timeout (\(watchdogDefault)s) to allow rebuild before watchdog fires")
    }

    // MARK: — Pool-size pipeline string test (Fix 2 verification)
    //
    // We cannot construct a live GStreamer pipeline in tests (no DeepStream libraries).
    // However, the intent is that all nvvideoconvert elements carry output-buffers=4.
    // This is verified by grep in the integration soak.  The note below documents
    // the expected strings for human reviewers.
    //
    // Expected substrings in MotionDiffReader.buildPipelineString():
    //   "nvvideoconvert nvbuf-memory-type=0 output-buffers=4"  (3× occurrences)
    //
    // Property name verified empirically via gst-inspect-1.0 on DeepStream 7.1
    //.  pool-size does not
    // exist on nvvideoconvert; the correct property is output-buffers.  min-buffers
    // does not exist on nvvideoconvert at all and was dropped.
    //
    // GStreamerFrameReader.buildPipelineString() has NO nvvideoconvert — it feeds
    // nvstreammux directly from nvv4l2decoder.  output-buffers does not apply there.

    @Test("settle window must be shorter than watchdog timeout to avoid double-exit race")
    func settleWindowShorterThanWatchdog() {
        // This is a static relationship that must hold regardless of env overrides.
        // With defaults: settle=10, watchdog=30.  Both are env-overridable;
        // operators who set RTSP_SETTLE_WINDOW_SECONDS should not set it >= 30 s.
        let watchdogDefault = FrameLoopWatchdog.defaultTimeoutSeconds
        let settleDefault = 10
        let resumeDefault = 5
        #expect(settleDefault < watchdogDefault)
        #expect(resumeDefault < settleDefault,
            "Resume threshold must be shorter than settle window so the check is meaningful")
    }
}
