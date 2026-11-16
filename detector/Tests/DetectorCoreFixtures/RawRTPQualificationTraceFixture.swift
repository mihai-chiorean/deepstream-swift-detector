import Foundation

@main
struct RawRTPQualificationTraceFixture {
    static func main() throws {
        try configurationContract()
        try boundedWriterContract()
        try runtimeFailureContract()
        print("RawRTPQualificationTraceFixture: PASS")
    }

    private static func configurationContract() throws {
        let off = try RawRTPQualificationTraceMode(environment: [:])
        let bounded = try RawRTPQualificationTraceMode(environment: [
            "RAW_RTP_QUALIFICATION_TRACE_MODE": "bounded",
            "RAW_RTP_QUALIFICATION_TRACE_MAX_FRAMES": "2",
        ])
        assert(off == .off)
        assert(bounded == .bounded(maxFrames: 2))
        do {
            _ = try RawRTPQualificationTraceMode(environment: [
                "RAW_RTP_QUALIFICATION_TRACE_MODE": "bounded",
                "RAW_RTP_QUALIFICATION_TRACE_MAX_FRAMES": "2401",
            ])
            assertionFailure("oversized trace limit was accepted")
        } catch is RawRTPQualificationTraceError {}
    }

    private static func boundedWriterContract() throws {
        let path = temporaryPath()
        defer { try? FileManager.default.removeItem(atPath: path) }
        let writer = try RawRTPQualificationTraceWriter(maxFrames: 2, path: path)
        let valid = RawRTPFrameIdentity(
            timestamp90k: UInt32.max,
            ssrc: 0xfedcba98,
            markerSeen: true,
            packetCount: 4,
            reason: .none
        )
        assert(writer.record(
            stream: "camera1", frameNum: 10, ptsNs: 1_000,
            detectionCount: 0, bInferDone: 1, identity: valid
        ) == .written(frameCount: 1))
        assert(writer.record(
            stream: "camera1", frameNum: 11, ptsNs: 2_000,
            detectionCount: 3, bInferDone: 1, identity: .unavailable(.ambiguous)
        ) == .completed(frameCount: 2))
        assert(writer.record(
            stream: "camera1", frameNum: 12, ptsNs: 3_000,
            detectionCount: 1, bInferDone: 1, identity: valid
        ) == .inactive)

        let lines = try String(contentsOfFile: path, encoding: .utf8)
            .split(separator: "\n")
        assert(lines.count == 2)
        let first = try jsonObject(lines[0])
        assert((first["timestamp90k"] as? NSNumber)?.uint64Value == UInt64(UInt32.max))
        assert(first["detectionCount"] as? Int == 0)
        let second = try jsonObject(lines[1])
        assert(second["reason"] as? String == "ambiguous")
        assert(second["timestamp90k"] == nil)
        assert(second["ssrc"] == nil)
    }

    private static func runtimeFailureContract() throws {
        let path = temporaryPath()
        defer { try? FileManager.default.removeItem(atPath: path) }
        let writer = try RawRTPQualificationTraceWriter(maxFrames: 1, path: path)
        writer._invalidateFileDescriptorForTesting()
        let result = writer.record(
            stream: "camera1", frameNum: 1, ptsNs: 1,
            detectionCount: 0, bInferDone: 1,
            identity: .unavailable(.missingPacket)
        )
        guard case .failed = result else {
            assertionFailure("runtime write failure was not terminal")
            return
        }
        assert(writer.record(
            stream: "camera1", frameNum: 2, ptsNs: 2,
            detectionCount: 0, bInferDone: 1,
            identity: .unavailable(.missingPacket)
        ) == .inactive)
    }

    private static func jsonObject(_ line: Substring) throws -> [String: Any] {
        try JSONSerialization.jsonObject(with: Data(line.utf8)) as! [String: Any]
    }

    private static func temporaryPath() -> String {
        FileManager.default.temporaryDirectory
            .appendingPathComponent("raw-rtp-trace-\(UUID().uuidString).jsonl")
            .path
    }
}
