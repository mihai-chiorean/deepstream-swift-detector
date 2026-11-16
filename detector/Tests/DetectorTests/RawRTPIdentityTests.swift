import Testing
import Foundation

@testable import DetectorCore

@Test
func rawRTPModeDefaultsOffAndObserveIsExplicit() throws {
    #expect(try RawRTPCorrelationMode(environment: [:]) == .off)
    #expect(try RawRTPCorrelationMode(environment: [
        "RAW_RTP_CORRELATION_MODE": "off"
    ]) == .off)
    #expect(try RawRTPCorrelationMode(environment: [
        "RAW_RTP_CORRELATION_MODE": "observe"
    ]) == .observe)
}

@Test(arguments: ["", "on", "true", "active", "typo"])
func rawRTPModeRejectsUnknownValues(_ value: String) {
    #expect(throws: RawRTPCorrelationConfigurationError.self) {
        try RawRTPCorrelationMode(environment: [
            "RAW_RTP_CORRELATION_MODE": value
        ])
    }
}

@Test
func overlayIdentityModeDefaultsOffAndShadowIsExplicit() throws {
    #expect(try OverlayIdentityMode(environment: [:]) == .off)
    #expect(try OverlayIdentityMode(environment: [
        "OVERLAY_IDENTITY_MODE": "off"
    ]) == .off)
    #expect(try OverlayIdentityMode(environment: [
        "OVERLAY_IDENTITY_MODE": "shadow"
    ]) == .shadow)
}

@Test(arguments: ["", "on", "true", "active", "typo"])
func overlayIdentityModeRejectsUnknownValues(_ value: String) {
    #expect(throws: RawRTPCorrelationConfigurationError.self) {
        try OverlayIdentityMode(environment: ["OVERLAY_IDENTITY_MODE": value])
    }
}

private let testEpoch = "3b12f1df-5232-4804-897e-917bf397618a"

private func identityFrame(
    timestamp: UInt32,
    ssrc: UInt32? = 0x12345678,
    epoch: StreamEpochBinding? = nil
) -> DetectionFrame {
    DetectionFrame(
        detections: [],
        frameLatencyNs: 0,
        timing: FrameTiming(
            decodeMs: 0,
            streammuxMs: 0,
            inferenceMs: 0,
            preprocessMs: 0,
            postprocessMs: 0,
            ptsNs: 1_000_000_000,
            rtpTimestamp90k: 90_000,
            frameNum: 17,
            bInferDone: 1,
            rawRTPIdentity: RawRTPFrameIdentity(
                timestamp90k: timestamp,
                ssrc: ssrc,
                markerSeen: true,
                packetCount: 4,
                reason: .none,
                streamEpoch: epoch ?? StreamEpochBinding(
                    status: .valid,
                    reason: .none,
                    value: testEpoch
                )
            )
        )
    )
}

@Test
func correlatedRawIdentityDoesNotPrematurelyChangeWireSchema() {
    let frame = identityFrame(timestamp: 0xfffffff0)

    let json = DetectionFramePayloadEncoder.encode(
        frame,
        overlayIdentityMode: .off,
        timestampMs: 123
    )
    #expect(json == #"{"frameNum":17,"ptsNs":1000000000,"rtpTimestamp90k":90000,"timestampMs":123,"detections":[]}"#)
    #expect(!json.contains("sourceRtpTimestamp90k"))
    #expect(!json.contains("streamEpoch"))
    #expect(!json.contains("overlayIdentityStatus"))
    #expect(!json.contains("ssrc"))
}

@Test(arguments: [
    UInt32(0), UInt32(0x7fff_ffff), UInt32(0x8000_0000), UInt32.max,
])
func shadowV2PreservesUnsignedRTPRange(_ timestamp: UInt32) {
    let json = DetectionFramePayloadEncoder.encode(
        identityFrame(timestamp: timestamp),
        overlayIdentityMode: .shadow,
        timestampMs: 123
    )

    #expect(json.contains(#""schema":"swift-edge-vision.detection-frame/v2""#))
    #expect(json.contains(#""overlayIdentityStatus":"valid""#))
    #expect(json.contains(#""streamEpoch":"3b12f1df-5232-4804-897e-917bf397618a""#))
    #expect(json.contains(#""sourceRtpTimestamp90k":\#(timestamp)"#))
    #expect(json.contains(#""detections":[]"#))
    #expect(!json.lowercased().contains("ssrc"))
}

@Test
func shadowV2RejectsPartialIdentityAndOmitsTuple() {
    let json = DetectionFramePayloadEncoder.encode(
        identityFrame(timestamp: 42, ssrc: nil),
        overlayIdentityMode: .shadow,
        timestampMs: 123
    )

    #expect(json.contains(#""overlayIdentityStatus":"invalid""#))
    #expect(!json.contains("streamEpoch"))
    #expect(!json.contains("sourceRtpTimestamp90k"))
    #expect(!json.lowercased().contains("ssrc"))
}

@Test
func shadowV2SeparatesUnavailableFromMalformedEpoch() {
    let unavailable = DetectionFramePayloadEncoder.encode(
        identityFrame(
            timestamp: 42,
            epoch: .unavailable(.missing)
        ),
        overlayIdentityMode: .shadow,
        timestampMs: 123
    )
    #expect(unavailable.contains(#""overlayIdentityStatus":"unavailable""#))
    #expect(!unavailable.contains("streamEpoch"))

    let malformed = DetectionFramePayloadEncoder.encode(
        identityFrame(
            timestamp: 42,
            epoch: StreamEpochBinding(
                status: .valid,
                reason: .none,
                value: "not-a-uuid"
            )
        ),
        overlayIdentityMode: .shadow,
        timestampMs: 123
    )
    #expect(malformed.contains(#""overlayIdentityStatus":"invalid""#))
    #expect(!malformed.contains("streamEpoch"))
}

@Test
func shadowV2LegacyProjectionMatchesV1() throws {
    let frame = identityFrame(timestamp: UInt32.max)
    let v1 = DetectionFramePayloadEncoder.encode(
        frame,
        overlayIdentityMode: .off,
        timestampMs: 123
    )
    let v2 = DetectionFramePayloadEncoder.encode(
        frame,
        overlayIdentityMode: .shadow,
        timestampMs: 123
    )

    func projected(_ json: String) throws -> Data {
        var object = try #require(
            JSONSerialization.jsonObject(with: Data(json.utf8)) as? [String: Any]
        )
        object.removeValue(forKey: "schema")
        object.removeValue(forKey: "overlayIdentityStatus")
        object.removeValue(forKey: "streamEpoch")
        object.removeValue(forKey: "sourceRtpTimestamp90k")
        return try JSONSerialization.data(withJSONObject: object, options: [.sortedKeys])
    }

    #expect(try projected(v2) == projected(v1))
}

@Test
func rawRTPIdentityRequiresFieldsAndNoFailureReason() {
    #expect(RawRTPFrameIdentity(
        timestamp90k: 1,
        ssrc: 2,
        markerSeen: false,
        packetCount: 1,
        reason: .none
    ).isCorrelated)
    #expect(!RawRTPFrameIdentity.unavailable(.ambiguous).isCorrelated)
}
