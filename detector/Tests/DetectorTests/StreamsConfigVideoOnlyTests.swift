// StreamsConfigVideoOnlyTests.swift
// Guards the checked-in streams.json against a regression: the
// detector's RTSP source must request video only from the go2rtc relay.
//
// Background: the relay's plain stream carries a PCMA audio RTP track. When
// rtspsrc adds the audio pad, the pipeline segfaults during startup
// (gst_pad_push → rtpbin → gst_element_add_pad → pad-added signal →
// _gst_element_error_printf → strlen → SIGSEGV). Requesting `?video` makes
// go2rtc omit the audio track from the SDP, so the audio pad is never created.
//

import Testing
@testable import DetectorCore

#if canImport(FoundationEssentials)
    internal import FoundationEssentials
#else
    internal import Foundation
#endif

// MARK: - Minimal local mirror of the streams.json schema
//
// StreamsConfig/StreamConfig live in the Detector executable target, which the
// DetectorTests target cannot import (it links DetectorCore only). Decoding
// with local structs keeps this test Foundation-only, and decoding with
// `JSONDecoder` mirrors the production load path (StreamsConfig.load(from:)).

private struct StreamEntry: Decodable {
    let name: String
    let url: String
    let enabled: Bool
}

private struct StreamsFile: Decodable {
    let streams: [StreamEntry]
}

// MARK: - Helpers

/// Parses the query-item names of an RTSP URL string without Foundation's
/// URL/URLComponents (not available under FoundationEssentials). Names are the
/// bare tokens before any '=' — go2rtc's `?video` filter is such a bare token.
/// A URL without a '?' (or with an empty query) yields no items.
private func queryItemNames(of urlString: String) -> [String] {
    guard let separator = urlString.firstIndex(of: "?") else { return [] }
    let query = urlString[urlString.index(after: separator)...]
    guard !query.isEmpty else { return [] }
    return query.split(separator: "&").map {
        $0.split(separator: "=", maxSplits: 1).first.map(String.init) ?? String($0)
    }
}

private func loadCheckedInStreams() throws -> StreamsFile {
    let testFile = URL(fileURLWithPath: #filePath)
    let packageRoot = testFile
        .deletingLastPathComponent()
        .deletingLastPathComponent()
        .deletingLastPathComponent()
    let data = try Data(contentsOf: packageRoot.appendingPathComponent("streams.json"))
    return try JSONDecoder().decode(StreamsFile.self, from: data)
}

/// Whether the URL targets the local go2rtc relay, the only origin that
/// understands the `?video` query filter. Other hosts (e.g. direct camera
/// RTSP) must not be constrained.
private func isRelayURL(_ urlString: String) -> Bool {
    guard let schemeEnd = urlString.range(of: "://") else { return false }
    let authority = urlString[schemeEnd.upperBound...].prefix { !$0.isWhitespace && $0 != "/" && $0 != "?" }
    let hostPort = authority.split(separator: "@").last ?? ""
    return hostPort == "go2rtc:8554" || hostPort == "127.0.0.1:8554"
}

// MARK: - Tests

@Test("streams.json relay URLs request video only")
func relayStreamsRequestVideoOnly() throws {
    let file = try loadCheckedInStreams()

    #expect(!file.streams.isEmpty, "streams.json must declare at least one stream")

    for stream in file.streams where stream.enabled {
        guard isRelayURL(stream.url) else { continue }

        let items = queryItemNames(of: stream.url)
        #expect(
            items.contains("video"),
            "Stream \(stream.name) must request ?video from the relay; url: \(stream.url)"
        )
        #expect(
            !items.contains("audio"),
            "Stream \(stream.name) must not request audio from the relay; url: \(stream.url)"
        )
    }
}

@Test("queryItemNames handles edge cases")
func queryItemNamesEdgeCases() {
    #expect(queryItemNames(of: "rtsp://go2rtc:8554/camera?video") == ["video"])
    #expect(queryItemNames(of: "rtsp://go2rtc:8554/camera?video&audio") == ["video", "audio"])
    #expect(queryItemNames(of: "rtsp://go2rtc:8554/camera?audio&video") == ["audio", "video"])
    #expect(queryItemNames(of: "rtsp://go2rtc:8554/camera").isEmpty)
    #expect(queryItemNames(of: "rtsp://go2rtc:8554/camera?").isEmpty)
}
