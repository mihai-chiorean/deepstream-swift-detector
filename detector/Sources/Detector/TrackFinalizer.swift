// Receives tracker-ID disappearances and logs them. The VLM description hook is
// dormant: describing a track needs a crop from the NVMM surface, which is not
// implemented, so VLMClient.describeDisabled(trackId:) returns nil and no
// request is sent.

import Logging

// MARK: - FinalizedTrackRecord

private struct FinalizedTrackRecord: Sendable {
    let trackId: Int
}

// MARK: - TrackFinalizer

actor TrackFinalizer {

    private let vlmClient: VLMClient
    private let logger: Logger

    init(vlmClient: VLMClient) {
        self.vlmClient = vlmClient
        self.logger = Logger(label: "TrackFinalizer")
    }

    func submitDisappeared(trackId: Int) async {
        logger.info("Track finalized", metadata: [
            "trackId": "\(trackId)",
        ])

        _ = await vlmClient.describeDisabled(trackId: trackId)
    }
}
