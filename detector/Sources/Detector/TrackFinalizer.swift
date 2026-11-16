// TrackFinalizer.swift
// Bridges the nvtracker ID-disappearance signal and the VLM client.
//
// When the Detector loop detects that a tracker ID has disappeared (the object
// left the scene), it calls submitDisappeared(trackId:), which logs the event.
//
// VLM hook status: dormant. Describing a finalized track needs a crop of the
// object, and crop extraction (mapping the NVMM surface with NvBufSurfaceMap at
// finalization time) is not implemented. Until it is, this component only logs
// and calls VLMClient.describeDisabled(trackId:), which returns nil; no request
// is ever sent to a VLM server.

import Logging

// MARK: - FinalizedTrackRecord

/// Metadata record for a finalized track (no frame bytes — VLM crop deferred).
private struct FinalizedTrackRecord: Sendable {
    let trackId: Int
}

// MARK: - TrackFinalizer

/// Manages VLM description requests for finalized tracks.
///
/// Currently operates in metadata-only mode: VLM requests are no-ops returning
/// an error until the NvBufSurfaceMap crop path is implemented.
actor TrackFinalizer {

    private let vlmClient: VLMClient
    private let logger: Logger

    init(vlmClient: VLMClient) {
        self.vlmClient = vlmClient
        self.logger = Logger(label: "TrackFinalizer")
    }

    // MARK: Public API

    /// Notify that a tracker ID has disappeared from the detection stream.
    ///
    /// This is the entry point for track finalization. The VLM hook is dormant
    /// (no crop extraction), so this method only logs the event.
    ///
    /// - Parameter trackId: The nvtracker-assigned object ID that disappeared.
    func submitDisappeared(trackId: Int) async {
        logger.info("Track finalized", metadata: [
            "trackId": "\(trackId)",
        ])

        // Dormant hook: always returns nil. With crop extraction in place this
        // would become a call to vlmClient.describe(jpegData:prompt:trackId:label:).
        _ = await vlmClient.describeDisabled(trackId: trackId)
    }
}
