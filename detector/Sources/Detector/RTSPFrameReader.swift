// RTSPFrameReader.swift
// Retained for StreamConfig and StreamsConfig definitions used by GStreamerFrameReader.
//
// The RTSPFrameReader actor (FFmpeg subprocess RTSP decode) has been removed.
// The DeepStream pipeline in GStreamerFrameReader.swift handles RTSP decode
// via rtspsrc + nvv4l2decoder in-pipeline.

internal import Foundation
import Logging

// MARK: - StreamConfig

/// Matches one entry in streams.json.
struct StreamConfig: Codable, Sendable {
    let name: String
    let url: String
    let enabled: Bool

    init(name: String, url: String, enabled: Bool = true) {
        self.name = name
        self.url = url
        self.enabled = enabled
    }
}

// MARK: - StreamsConfig

/// Top-level container that matches the streams.json format.
struct StreamsConfig: Codable, Sendable {
    let streams: [StreamConfig]

    /// Load and decode streams.json from the given file-system path.
    ///
    /// When the `RTSP_URL` environment variable is set and non-empty it wins:
    /// the result is a single enabled stream named "camera1" with that URL,
    /// and streams.json is not required to exist.
    static func load(
        from path: String,
        environment: [String: String] = ProcessInfo.processInfo.environment
    ) throws -> StreamsConfig {
        if let rtspURL = environment["RTSP_URL"], !rtspURL.isEmpty {
            return StreamsConfig(streams: [StreamConfig(name: "camera1", url: rtspURL)])
        }
        let url = URL(fileURLWithPath: path)
        let data = try Data(contentsOf: url)
        return try JSONDecoder().decode(StreamsConfig.self, from: data)
    }
}
