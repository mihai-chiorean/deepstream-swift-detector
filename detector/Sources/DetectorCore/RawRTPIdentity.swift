/// Dark-only configuration for the raw RTP/AU correlator.
public enum RawRTPCorrelationMode: Sendable, Equatable {
    case off
    case observe

    public init(environment: [String: String]) throws {
        switch environment["RAW_RTP_CORRELATION_MODE"] {
        case nil, "off": self = .off
        case "observe": self = .observe
        case let raw?:
            throw RawRTPCorrelationConfigurationError(
                "invalid RAW_RTP_CORRELATION_MODE=\(raw); expected off or observe"
            )
        }
    }
}

public struct RawRTPCorrelationConfigurationError:
    Error, Sendable, Equatable, CustomStringConvertible
{
    public let description: String

    public init(_ description: String) {
        self.description = description
    }
}

/// Additive detection-frame identity publication. `shadow` publishes the v2
/// envelope for qualification; it does not authorize any renderer.
public enum OverlayIdentityMode: String, Sendable, Equatable {
    case off
    case shadow

    public init(environment: [String: String]) throws {
        switch environment["OVERLAY_IDENTITY_MODE"] {
        case nil, "off": self = .off
        case "shadow": self = .shadow
        case let raw?:
            throw RawRTPCorrelationConfigurationError(
                "invalid OVERLAY_IDENTITY_MODE=\(raw); expected off or shadow"
            )
        }
    }
}

public enum StreamEpochStatus: Int32, Sendable, Equatable {
    case unavailable = 0
    case valid = 1
    case invalid = 2
}

public enum StreamEpochReason: Int32, Sendable, Equatable {
    case missing = 0
    case none = 1
    case malformed = 2
    case multiple = 3
    case conflicting = 4
    case unsupported = 5
}

public struct StreamEpochBinding: Sendable, Equatable {
    public let status: StreamEpochStatus
    public let reason: StreamEpochReason
    public let value: String?

    public init(status: StreamEpochStatus, reason: StreamEpochReason, value: String?) {
        self.status = status
        self.reason = reason
        self.value = value
    }

    public static func unavailable(_ reason: StreamEpochReason = .missing) -> Self {
        .init(status: .unavailable, reason: reason, value: nil)
    }
}

/// Bounded diagnostic reasons. None of these are an overlay authorization:
/// authority additionally requires a relay-owned epoch and end-to-end relay
/// equality, which intentionally remain out of scope here.
public enum RawRTPCorrelationReason: Int32, Sendable, CaseIterable, Hashable {
    case none = 0
    case disabled = 1
    case missingPacket = 2
    case invalidPacket = 3
    case missingPTS = 4
    case ambiguous = 5
    case discontinuity = 6
    case unalignedAccessUnit = 7

    public var wireName: String {
        switch self {
        case .none: "none"
        case .disabled: "disabled"
        case .missingPacket: "missing_packet"
        case .invalidPacket: "invalid_packet"
        case .missingPTS: "missing_pts"
        case .ambiguous: "ambiguous"
        case .discontinuity: "discontinuity"
        case .unalignedAccessUnit: "unaligned_access_unit"
        }
    }
}

public struct RawRTPFrameIdentity: Sendable, Equatable {
    public let timestamp90k: UInt32?
    public let ssrc: UInt32?
    public let markerSeen: Bool
    public let packetCount: UInt32
    public let reason: RawRTPCorrelationReason
    public let streamEpoch: StreamEpochBinding

    public var isCorrelated: Bool {
        timestamp90k != nil && ssrc != nil && reason == .none
    }

    public init(
        timestamp90k: UInt32?,
        ssrc: UInt32?,
        markerSeen: Bool,
        packetCount: UInt32,
        reason: RawRTPCorrelationReason,
        streamEpoch: StreamEpochBinding = .unavailable()
    ) {
        self.timestamp90k = timestamp90k
        self.ssrc = ssrc
        self.markerSeen = markerSeen
        self.packetCount = packetCount
        self.reason = reason
        self.streamEpoch = streamEpoch
    }

    public static func unavailable(
        _ reason: RawRTPCorrelationReason = .disabled,
        streamEpoch: StreamEpochBinding = .unavailable()
    ) -> Self {
        .init(
            timestamp90k: nil,
            ssrc: nil,
            markerSeen: false,
            packetCount: 0,
            reason: reason,
            streamEpoch: streamEpoch
        )
    }
}

public enum OverlayIdentityStatus: String, Sendable, Equatable {
    case valid
    case unavailable
    case invalid
}

public struct OverlayFrameIdentity: Sendable, Equatable {
    public let status: OverlayIdentityStatus
    public let streamEpoch: String?
    public let sourceRtpTimestamp90k: UInt32?

    public init(
        status: OverlayIdentityStatus,
        streamEpoch: String? = nil,
        sourceRtpTimestamp90k: UInt32? = nil
    ) {
        self.status = status
        self.streamEpoch = streamEpoch
        self.sourceRtpTimestamp90k = sourceRtpTimestamp90k
    }
}

public enum OverlayFrameIdentityNormalizer {
    public static func normalize(_ identity: RawRTPFrameIdentity) -> OverlayFrameIdentity {
        let epochResult: (status: OverlayIdentityStatus, value: String?)
        switch identity.streamEpoch.status {
        case .valid:
            guard identity.streamEpoch.reason == .none,
                  let epoch = identity.streamEpoch.value,
                  isUUIDv4(epoch)
            else {
                return OverlayFrameIdentity(status: .invalid)
            }
            epochResult = (.valid, epoch)
        case .unavailable:
            guard identity.streamEpoch.reason == .missing
                    || identity.streamEpoch.reason == .unsupported,
                  identity.streamEpoch.value == nil
            else {
                return OverlayFrameIdentity(status: .invalid)
            }
            epochResult = (.unavailable, nil)
        case .invalid:
            return OverlayFrameIdentity(status: .invalid)
        }

        let rawStatus: OverlayIdentityStatus
        if identity.reason == .none {
            guard identity.timestamp90k != nil, identity.ssrc != nil else {
                return OverlayFrameIdentity(status: .invalid)
            }
            rawStatus = .valid
        } else {
            guard identity.timestamp90k == nil, identity.ssrc == nil else {
                return OverlayFrameIdentity(status: .invalid)
            }
            switch identity.reason {
            case .disabled, .missingPacket, .missingPTS:
                rawStatus = .unavailable
            case .invalidPacket, .ambiguous, .discontinuity, .unalignedAccessUnit:
                rawStatus = .invalid
            case .none:
                rawStatus = .invalid
            }
        }

        guard rawStatus != .invalid else {
            return OverlayFrameIdentity(status: .invalid)
        }
        guard rawStatus == .valid, epochResult.status == .valid,
              let epoch = epochResult.value,
              let timestamp = identity.timestamp90k
        else {
            return OverlayFrameIdentity(status: .unavailable)
        }
        return OverlayFrameIdentity(
            status: .valid,
            streamEpoch: epoch,
            sourceRtpTimestamp90k: timestamp
        )
    }

    private static func isUUIDv4(_ value: String) -> Bool {
        let bytes = Array(value.utf8)
        guard bytes.count == 36 else { return false }
        for (index, byte) in bytes.enumerated() {
            if index == 8 || index == 13 || index == 18 || index == 23 {
                guard byte == 45 else { return false }
            } else {
                let isDigit = byte >= 48 && byte <= 57
                let isLowerHex = byte >= 97 && byte <= 102
                let isUpperHex = byte >= 65 && byte <= 70
                guard isDigit || isLowerHex || isUpperHex else { return false }
            }
        }
        guard bytes[14] == 52 else { return false }
        return bytes[19] == 56 || bytes[19] == 57
            || bytes[19] == 65 || bytes[19] == 66
            || bytes[19] == 97 || bytes[19] == 98
    }
}
