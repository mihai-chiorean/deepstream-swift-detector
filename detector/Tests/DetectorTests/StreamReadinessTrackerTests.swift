import DetectorCore
import Testing

@Suite("StreamReadinessTracker")
struct StreamReadinessTrackerTests {
    private let clock = ContinuousClock()

    @Test("missing streams are stale")
    func missingStreamsAreStale() {
        let tracker = StreamReadinessTracker(expectedStreams: ["driveway", "side"])
        let snapshot = tracker.snapshot(at: clock.now, maxFrameAge: .seconds(15))

        #expect(snapshot.expectedStreams == 2)
        #expect(snapshot.recentStreams == 0)
        #expect(snapshot.staleStreams == ["driveway", "side"])
        #expect(!snapshot.hasRecentFramesForAllStreams)
    }

    @Test("all recent streams are ready")
    func allRecentStreamsAreReady() {
        let now = clock.now
        var tracker = StreamReadinessTracker(expectedStreams: ["driveway", "side"])
        tracker.recordFrame(stream: "driveway", at: now - .seconds(14))
        tracker.recordFrame(stream: "side", at: now)

        let snapshot = tracker.snapshot(at: now, maxFrameAge: .seconds(15))

        #expect(snapshot.recentStreams == 2)
        #expect(snapshot.staleStreams.isEmpty)
        #expect(snapshot.hasRecentFramesForAllStreams)
    }

    @Test("frames older than the threshold are stale")
    func oldFramesAreStale() {
        let now = clock.now
        var tracker = StreamReadinessTracker(expectedStreams: ["driveway", "side"])
        tracker.recordFrame(stream: "driveway", at: now - .seconds(16))
        tracker.recordFrame(stream: "side", at: now - .seconds(15))

        let snapshot = tracker.snapshot(at: now, maxFrameAge: .seconds(15))

        #expect(snapshot.recentStreams == 1)
        #expect(snapshot.staleStreams == ["driveway"])
    }

    @Test("unknown stream frames do not satisfy readiness")
    func unknownStreamsAreIgnored() {
        let now = clock.now
        var tracker = StreamReadinessTracker(expectedStreams: ["driveway"])
        tracker.recordFrame(stream: "unknown", at: now)

        let snapshot = tracker.snapshot(at: now, maxFrameAge: .seconds(15))

        #expect(snapshot.recentStreams == 0)
        #expect(snapshot.staleStreams == ["driveway"])
    }
}
