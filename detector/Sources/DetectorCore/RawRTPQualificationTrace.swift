#if canImport(Glibc)
    import Glibc
#elseif canImport(Darwin)
    import Darwin
#endif

import Synchronization

#if canImport(FoundationEssentials)
    internal import FoundationEssentials
#else
    internal import Foundation
#endif

public enum RawRTPQualificationTraceMode: Sendable, Equatable {
    case off
    case bounded(maxFrames: Int)

    public static let maximumFrames = 2_400

    public init(environment: [String: String]) throws {
        let rawMode = environment["RAW_RTP_QUALIFICATION_TRACE_MODE"]
        let rawLimit = environment["RAW_RTP_QUALIFICATION_TRACE_MAX_FRAMES"]
        switch rawMode {
        case nil, "off":
            self = .off
        case "bounded":
            guard let rawLimit, let limit = Int(rawLimit),
                  (1 ... Self.maximumFrames).contains(limit)
            else {
                throw RawRTPQualificationTraceError(
                    "RAW_RTP_QUALIFICATION_TRACE_MAX_FRAMES must be 1..."
                        + "\(Self.maximumFrames) in bounded mode"
                )
            }
            self = .bounded(maxFrames: limit)
        case let raw?:
            throw RawRTPQualificationTraceError(
                "invalid RAW_RTP_QUALIFICATION_TRACE_MODE=\(raw); expected off or bounded"
            )
        }
    }
}

public struct RawRTPQualificationTraceError:
    Error, Sendable, Equatable, CustomStringConvertible
{
    public let description: String

    public init(_ description: String) {
        self.description = description
    }
}

public enum RawRTPQualificationTraceWriteResult: Sendable, Equatable {
    case written(frameCount: Int)
    case completed(frameCount: Int)
    case failed(String)
    case inactive
}

private struct RawRTPQualificationTraceRecord: Encodable {
    let schema: String
    let stream: String
    let frameNum: Int64
    let ptsNs: Int64
    let detectionCount: Int
    let bInferDone: Int32
    let status: String
    let reason: String
    let timestamp90k: UInt32?
    let ssrc: UInt32?
    let packetCount: UInt32
    let markerSeen: Bool
}

/// Qualification-only JSONL sink called by the asynchronous frame consumer
/// after the GStreamer callback yields. It is absent in ordinary production.
/// Bounded mode closes the descriptor at its frame limit so a forgotten flag
/// cannot grow the file indefinitely.
public final class RawRTPQualificationTraceWriter: @unchecked Sendable {
    public static let outputPath = "/data/log/detector/raw-rtp-qualification.jsonl"

    private struct State {
        var fd: Int32
        var writtenFrames = 0
        var terminal = false
        var failure: String?
    }

    private let maxFrames: Int
    private let state: Mutex<State>
    private let encoder: JSONEncoder

    public init(maxFrames: Int, path: String = outputPath) throws {
        guard (1 ... RawRTPQualificationTraceMode.maximumFrames).contains(maxFrames) else {
            throw RawRTPQualificationTraceError(
                "qualification trace maxFrames must be 1..."
                    + "\(RawRTPQualificationTraceMode.maximumFrames)"
            )
        }
        let fd = open(path, O_WRONLY | O_CREAT | O_TRUNC | O_CLOEXEC, mode_t(0o600))
        guard fd >= 0 else {
            throw RawRTPQualificationTraceError(
                "cannot open raw RTP qualification trace at \(path): \(errnoDescription())"
            )
        }
        self.maxFrames = maxFrames
        self.state = Mutex(State(fd: fd))
        self.encoder = JSONEncoder()
        self.encoder.outputFormatting = [.sortedKeys, .withoutEscapingSlashes]
    }

    deinit {
        state.withLock { current in
            if current.fd >= 0 {
                _ = close(current.fd)
                current.fd = -1
            }
        }
    }

    public func record(
        stream: String,
        frameNum: Int64,
        ptsNs: Int64,
        detectionCount: Int,
        bInferDone: Int32,
        identity: RawRTPFrameIdentity
    ) -> RawRTPQualificationTraceWriteResult {
        state.withLock { current in
            guard !current.terminal else { return .inactive }

            let record = RawRTPQualificationTraceRecord(
                schema: "swift-edge-vision.raw-rtp-qualification/v1",
                stream: stream,
                frameNum: frameNum,
                ptsNs: ptsNs,
                detectionCount: detectionCount,
                bInferDone: bInferDone,
                status: identity.isCorrelated ? "valid" : "unavailable",
                reason: identity.reason.wireName,
                timestamp90k: identity.timestamp90k,
                ssrc: identity.ssrc,
                packetCount: identity.packetCount,
                markerSeen: identity.markerSeen
            )

            do {
                var bytes = try encoder.encode(record)
                bytes.append(0x0a)
                try writeAll(bytes, to: current.fd)
            } catch {
                let message = String(describing: error)
                current.failure = message
                current.terminal = true
                if current.fd >= 0 {
                    _ = close(current.fd)
                    current.fd = -1
                }
                return .failed(message)
            }

            current.writtenFrames += 1
            guard current.writtenFrames == maxFrames else {
                return .written(frameCount: current.writtenFrames)
            }

            if fsync(current.fd) < 0 {
                let message = "fsync failed: \(errnoDescription())"
                current.failure = message
                current.terminal = true
                _ = close(current.fd)
                current.fd = -1
                return .failed(message)
            }
            _ = close(current.fd)
            current.fd = -1
            current.terminal = true
            return .completed(frameCount: current.writtenFrames)
        }
    }

    func _invalidateFileDescriptorForTesting() {
        state.withLock { current in
            guard current.fd >= 0 else { return }
            _ = close(current.fd)
            current.fd = -1
        }
    }
}

private func writeAll(_ data: Data, to fd: Int32) throws {
    try data.withUnsafeBytes { rawBuffer in
        guard let base = rawBuffer.baseAddress else { return }
        var offset = 0
        while offset < rawBuffer.count {
            let result = write(fd, base.advanced(by: offset), rawBuffer.count - offset)
            if result < 0, errno == EINTR { continue }
            guard result > 0 else {
                throw RawRTPQualificationTraceError(
                    "trace write failed: \(errnoDescription())"
                )
            }
            offset += result
        }
    }
}

private func errnoDescription() -> String {
    String(cString: strerror(errno))
}
