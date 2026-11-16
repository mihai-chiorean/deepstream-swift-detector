/// Tracks whether every configured input stream has produced a recent frame.
///
/// Time is supplied by the caller so readiness is deterministic in tests and
/// uses a monotonic clock in production.
public struct StreamReadinessTracker: Sendable {
    public struct Snapshot: Sendable, Equatable {
        public let expectedStreams: Int
        public let recentStreams: Int
        public let staleStreams: [String]

        public var hasRecentFramesForAllStreams: Bool {
            staleStreams.isEmpty
        }
    }

    private let expectedStreams: Set<String>
    private var lastFrameAt: [String: ContinuousClock.Instant] = [:]

    public init(expectedStreams: [String]) {
        self.expectedStreams = Set(expectedStreams)
    }

    public mutating func recordFrame(
        stream: String,
        at instant: ContinuousClock.Instant
    ) {
        guard expectedStreams.contains(stream) else { return }
        lastFrameAt[stream] = instant
    }

    public func snapshot(
        at now: ContinuousClock.Instant,
        maxFrameAge: Duration
    ) -> Snapshot {
        let staleStreams = expectedStreams.filter { stream in
            guard let lastFrame = lastFrameAt[stream] else { return true }
            return now - lastFrame > maxFrameAge
        }.sorted()

        return Snapshot(
            expectedStreams: expectedStreams.count,
            recentStreams: expectedStreams.count - staleStreams.count,
            staleStreams: staleStreams
        )
    }
}
