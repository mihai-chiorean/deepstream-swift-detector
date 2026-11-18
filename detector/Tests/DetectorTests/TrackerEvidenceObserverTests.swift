import Foundation
import Testing
@testable import DetectorCore

private func observerFrame(
    bInferDone: Int32 = 1,
    trackerID: UInt64 = 9_007_199_254_740_993
) -> DetectionFrame {
    let trackerOnlyLegacyDetection = Detection(
        x: 10, y: 20, width: 30, height: 40,
        classId: 1,
        confidence: -0.1,
        trackId: 7,
        frameNum: 42
    )
    let evidence = TrackerEvidence(
        trackId: trackerID,
        classId: 1,
        detectorConfidence: -0.1,
        trackerConfidence: 0.75,
        detectedThisFrame: false,
        trackerBbox: .init(x: 11, y: 21, w: 31, h: 41),
        detectorBbox: nil
    )
    let timing = FrameTiming(
        decodeMs: 0,
        streammuxMs: 0,
        inferenceMs: 0,
        preprocessMs: 0,
        postprocessMs: 0,
        ptsNs: 1_000,
        rtpTimestamp90k: 90,
        frameNum: 42,
        bInferDone: bInferDone
    )
    return DetectionFrame(
        detections: [trackerOnlyLegacyDetection],
        frameLatencyNs: 0,
        timing: timing,
        trackerEvidence: [evidence]
    )
}

@Test("observer off preserves the exact legacy frame bytes")
func trackerEvidenceObserverOffLegacyBytes() {
    let json = DetectionFramePayloadEncoder.encode(
        observerFrame(),
        trackerEvidenceMode: .off,
        timestampMs: 123
    )

    #expect(json == #"{"frameNum":42,"ptsNs":1000,"rtpTimestamp90k":90,"timestampMs":123,"detections":[{"classId":1,"confidence":-0.1000,"x":10,"y":20,"w":30,"h":40,"trackId":7}]}"#)
}

@Test("observer output is additive and tracker IDs remain lossless")
func trackerEvidenceObserverAdditiveShape() throws {
    let legacy = DetectionFramePayloadEncoder.encode(
        observerFrame(),
        trackerEvidenceMode: .off,
        timestampMs: 123
    )
    let observed = DetectionFramePayloadEncoder.encode(
        observerFrame(),
        trackerEvidenceMode: .observe,
        timestampMs: 123
    )

    #expect(observed.hasPrefix(String(legacy.dropLast())))
    let object = try #require(
        try JSONSerialization.jsonObject(with: Data(observed.utf8)) as? [String: Any]
    )
    let trackerEvidence = try #require(object["trackerEvidence"] as? [String: Any])
    #expect(trackerEvidence["bInferDone"] as? Bool == true)
    let objects = try #require(trackerEvidence["objects"] as? [[String: Any]])
    let first = try #require(objects.first)
    #expect(first["trackId"] as? String == "9007199254740993")
    #expect(first["detectedThisFrame"] as? Bool == false)
    #expect(first["detectorBbox"] == nil)
    let trackerBbox = try #require(first["trackerBbox"] as? [String: Any])
    #expect(trackerBbox["x"] as? Int == 11)
    #expect(trackerBbox["w"] as? Int == 31)
}

@Test("missing frame metadata omits the complete evidence block")
func trackerEvidenceMissingFrameMetaFailsClosed() {
    let json = DetectionFramePayloadEncoder.encode(
        observerFrame(bInferDone: -1),
        trackerEvidenceMode: .observe,
        timestampMs: 123
    )
    #expect(!json.contains("trackerEvidence"))
}

@Test(arguments: [
    ["TRACKER_EVIDENCE_MODE": "typo"],
    ["TRACKER_EVIDENCE_MODE": ""],
    ["TRACKER_EVIDENCE_MODE": "observe", "TRACKER_VARIANT": "nvsort"],
    ["TRACKER_EVIDENCE_MODE": "observe", "TRACKER_VARIANT": "nvdeepsort"],
])
func trackerEvidenceInvalidConfigurationFailsLoudly(environment: [String: String]) {
    #expect(throws: TrackerEvidenceConfigurationError.self) {
        try TrackerEvidenceMode(environment: environment)
    }
}

@Test
func trackerEvidenceValidConfiguration() throws {
    #expect(try TrackerEvidenceMode(environment: [:]) == .off)
    #expect(try TrackerEvidenceMode(environment: ["TRACKER_EVIDENCE_MODE": "off"]) == .off)
    #expect(try TrackerEvidenceMode(environment: ["TRACKER_EVIDENCE_MODE": "observe"]) == .observe)
    #expect(try TrackerEvidenceMode(environment: [
        "TRACKER_EVIDENCE_MODE": "observe",
        "TRACKER_VARIANT": "NVDCF",
    ]) == .observe)
}

private let canonicalNvDCFConfig = """
%YAML:1.0
BaseConfig:
  minDetectorConfidence: 0.0
TargetManagement:
  maxTargetsPerStream: 150
VisualTracker:
  visualTrackerType: 1
  useColorNames: 1

"""

@Test("observer config changes only outputShadowTracks and is idempotent")
func trackerEvidenceConfigMaterialization() throws {
    let effective = try TrackerEvidenceConfigMaterializer.effectiveContent(
        from: canonicalNvDCFConfig
    )
    #expect(effective == canonicalNvDCFConfig.replacingOccurrences(
        of: "TargetManagement:\n",
        with: "TargetManagement:\n  outputShadowTracks: 1\n"
    ))
    #expect(try TrackerEvidenceConfigMaterializer.effectiveContent(from: effective) == effective)
}

@Test(arguments: [
    canonicalNvDCFConfig.replacingOccurrences(of: "TargetManagement:\n", with: ""),
    canonicalNvDCFConfig + "TargetManagement:\n  maxTargetsPerStream: 1\n",
    canonicalNvDCFConfig.replacingOccurrences(
        of: "TargetManagement:\n",
        with: "TargetManagement:\n  outputShadowTracks: 0\n"
    ),
    canonicalNvDCFConfig.replacingOccurrences(
        of: "  maxTargetsPerStream: 150\n",
        with: "  outputShadowTracks: 1\n  outputShadowTracks: 1\n"
    ),
    canonicalNvDCFConfig.replacingOccurrences(of: "visualTrackerType: 1", with: "visualTrackerType: 0"),
])
func trackerEvidenceConfigRejectsAmbiguousOrIncompatibleYAML(config: String) {
    #expect(throws: TrackerEvidenceConfigurationError.self) {
        try TrackerEvidenceConfigMaterializer.effectiveContent(from: config)
    }
}

@Test("materialization reports stable base/effective hashes")
func trackerEvidenceConfigHashes() throws {
    let directory = FileManager.default.temporaryDirectory
        .appendingPathComponent("sev-tracker-config-\(UUID().uuidString)")
    try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: false)
    defer { try? FileManager.default.removeItem(at: directory) }
    let base = directory.appendingPathComponent("tracker.yml")
    let effective = directory.appendingPathComponent("tracker-observe.yml")
    try Data(canonicalNvDCFConfig.utf8).write(to: base)

    let first = try TrackerEvidenceConfigMaterializer.materialize(
        basePath: base.path,
        effectivePath: effective.path
    )
    let second = try TrackerEvidenceConfigMaterializer.materialize(
        basePath: base.path,
        effectivePath: effective.path
    )
    #expect(first == second)
    #expect(first.baseSHA256.count == 64)
    #expect(first.effectiveSHA256.count == 64)
    #expect(first.baseSHA256 != first.effectiveSHA256)
}

private func rawShadow(
    frame: UInt32,
    state: TrackerRawState = .inactive,
    trackId: UInt64 = 7,
    classId: Int = 1
) -> RawTrackerShadowEvidence {
    RawTrackerShadowEvidence(
        trackId: trackId,
        classId: classId,
        sourceId: 0,
        frameNum: frame,
        trackerState: state,
        trackerConfidence: 0.6,
        totalAgeFrames: 40,
        bbox: .init(x: 10, y: 20, w: 30, h: 40),
        borderVisibility: nil
    )
}

private func objectEvidence(trackId: UInt64 = 7, classId: Int = 1) -> TrackerEvidence {
    TrackerEvidence(
        trackId: trackId,
        classId: classId,
        detectorConfidence: 0.5,
        trackerConfidence: 0.8,
        detectedThisFrame: true,
        trackerBbox: .init(x: 10, y: 20, w: 30, h: 40),
        detectorBbox: .init(x: 10, y: 20, w: 30, h: 40)
    )
}

@Test("consecutive inactive count resets on gaps and unavailable metadata")
func trackerShadowInactiveLifecycle() {
    var observer = TrackerShadowEvidenceObserver()
    let first = observer.observe(
        frameNum: 10, availability: .available,
        rawTracks: [rawShadow(frame: 10)], objectEvidence: []
    )
    let second = observer.observe(
        frameNum: 11, availability: .available,
        rawTracks: [rawShadow(frame: 11)], objectEvidence: []
    )
    let gap = observer.observe(
        frameNum: 13, availability: .available,
        rawTracks: [rawShadow(frame: 13)], objectEvidence: []
    )
    _ = observer.observe(
        frameNum: 14, availability: .missing,
        rawTracks: [], objectEvidence: []
    )
    let afterMissing = observer.observe(
        frameNum: 15, availability: .available,
        rawTracks: [rawShadow(frame: 15)], objectEvidence: []
    )

    #expect(first.evidence.tracks.first?.consecutiveInactiveFrames == 1)
    #expect(second.evidence.tracks.first?.consecutiveInactiveFrames == 2)
    #expect(gap.evidence.tracks.first?.consecutiveInactiveFrames == 1)
    #expect(gap.transitions.contains(.frameGap(previous: 11, current: 13)))
    #expect(afterMissing.evidence.tracks.first?.consecutiveInactiveFrames == 1)
}

@Test("object-meta reconfirmation and pipeline restart clear inactive history")
func trackerShadowReconfirmationAndRestart() {
    var observer = TrackerShadowEvidenceObserver()
    _ = observer.observe(
        frameNum: 20, availability: .available,
        rawTracks: [rawShadow(frame: 20)], objectEvidence: []
    )
    let reconfirmed = observer.observe(
        frameNum: 21, availability: .available,
        rawTracks: [], objectEvidence: [objectEvidence()]
    )
    let key = TrackerShadowKey(classId: 1, trackId: 7)
    #expect(reconfirmed.transitions.contains(.reconfirmedByObjectMeta(key: key)))
    #expect(reconfirmed.evidence.tracks.isEmpty)

    _ = observer.observe(
        frameNum: 22, availability: .available,
        rawTracks: [rawShadow(frame: 22)], objectEvidence: []
    )
    observer.reset()
    let restarted = observer.observe(
        frameNum: 0, availability: .available,
        rawTracks: [rawShadow(frame: 0)], objectEvidence: []
    )
    #expect(restarted.evidence.tracks.first?.consecutiveInactiveFrames == 1)
    #expect(!restarted.transitions.contains { transition in
        if case .frameGap = transition { return true }
        return false
    })
}

@Test("raw non-inactive states never gain an inactive count")
func trackerShadowRawStatesStayRaw() {
    var observer = TrackerShadowEvidenceObserver()
    for (index, state) in TrackerRawState.allCases.filter({ $0 != .inactive }).enumerated() {
        let frame = UInt32(index)
        let result = observer.observe(
            frameNum: frame,
            availability: .available,
            rawTracks: [rawShadow(frame: frame, state: state)],
            objectEvidence: []
        )
        #expect(result.evidence.tracks.first?.raw.trackerState == state)
        #expect(result.evidence.tracks.first?.consecutiveInactiveFrames == 0)
    }
}

@Test("shadow wire output carries raw provenance and total age")
func trackerShadowWireShape() throws {
    var frame = observerFrame()
    var observer = TrackerShadowEvidenceObserver()
    let shadow = observer.observe(
        frameNum: 42,
        availability: .available,
        rawTracks: [rawShadow(frame: 42)],
        objectEvidence: frame.trackerEvidence
    ).evidence
    frame = DetectionFrame(
        detections: frame.detections,
        frameLatencyNs: frame.frameLatencyNs,
        timing: frame.timing,
        trackerEvidence: frame.trackerEvidence,
        trackerShadowEvidence: shadow
    )
    let json = DetectionFramePayloadEncoder.encode(
        frame, trackerEvidenceMode: .observe, timestampMs: 123
    )
    let object = try #require(
        try JSONSerialization.jsonObject(with: Data(json.utf8)) as? [String: Any]
    )
    let trackerEvidence = try #require(object["trackerEvidence"] as? [String: Any])
    let shadowMeta = try #require(trackerEvidence["shadowMeta"] as? [String: Any])
    #expect(shadowMeta["availability"] as? String == "available")
    let tracks = try #require(shadowMeta["tracks"] as? [[String: Any]])
    #expect(tracks.first?["trackerState"] as? String == "inactive")
    #expect(tracks.first?["rawTrackerState"] as? Int == 2)
    #expect(tracks.first?["totalAgeFrames"] as? Int == 40)
    #expect(tracks.first?["consecutiveInactiveFrames"] as? Int == 1)
}
