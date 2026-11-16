import Foundation
import Crypto

/// Dark-mode configuration for the tracker-evidence observer.
public enum TrackerEvidenceMode: Sendable, Equatable {
    case off
    case observe

    /// Parse the environment strictly so an operator typo cannot silently
    /// disable the observer. Observe mode currently has NvDCF-only semantics.
    public init(environment: [String: String]) throws {
        switch environment["TRACKER_EVIDENCE_MODE"] {
        case nil, "off":
            self = .off
        case "observe":
            let trackerVariant = (environment["TRACKER_VARIANT"] ?? "nvdcf").lowercased()
            guard trackerVariant.isEmpty || trackerVariant == "nvdcf" else {
                throw TrackerEvidenceConfigurationError(
                    "TRACKER_EVIDENCE_MODE=observe requires TRACKER_VARIANT=nvdcf; got \(trackerVariant)"
                )
            }
            self = .observe
        case let raw?:
            throw TrackerEvidenceConfigurationError(
                "invalid TRACKER_EVIDENCE_MODE=\(raw); expected off or observe"
            )
        }
    }
}

public struct TrackerEvidenceConfigurationError: Error, Sendable, Equatable, CustomStringConvertible {
    public let description: String

    public init(_ description: String) {
        self.description = description
    }
}

public struct TrackerConfigMaterialization: Sendable, Equatable {
    public let basePath: String
    public let effectivePath: String
    public let baseSHA256: String
    public let effectiveSHA256: String
}

/// Deterministically derives the observer NvDCF YAML from the canonical file.
/// The only permitted semantic change is
/// TargetManagement.outputShadowTracks: 1.
public enum TrackerEvidenceConfigMaterializer {
    public static func effectiveContent(from canonical: String) throws -> String {
        guard !canonical.contains("\r") else {
            throw TrackerEvidenceConfigurationError("tracker YAML must use LF line endings")
        }

        var lines = canonical.split(separator: "\n", omittingEmptySubsequences: false).map(String.init)
        let hadTrailingNewline = canonical.hasSuffix("\n")
        if hadTrailingNewline, lines.last == "" { lines.removeLast() }

        var targetSections: [Int] = []
        var visualSections: [Int] = []
        for (index, line) in lines.enumerated() {
            guard isTopLevelSection(line) else { continue }
            let name = uncommented(line).dropLast().trimmingCharacters(in: .whitespaces)
            if name == "TargetManagement" { targetSections.append(index) }
            if name == "VisualTracker" { visualSections.append(index) }
        }
        guard targetSections.count == 1 else {
            throw TrackerEvidenceConfigurationError(
                "expected exactly one TargetManagement section; found \(targetSections.count)"
            )
        }
        guard visualSections.count == 1 else {
            throw TrackerEvidenceConfigurationError(
                "expected exactly one VisualTracker section; found \(visualSections.count)"
            )
        }

        let targetRange = sectionBodyRange(start: targetSections[0], lines: lines)
        let shadowKeys = targetRange.filter {
            keyValue(lines[$0])?.key == "outputShadowTracks"
        }
        guard shadowKeys.count <= 1 else {
            throw TrackerEvidenceConfigurationError("duplicate TargetManagement.outputShadowTracks")
        }
        if let keyIndex = shadowKeys.first {
            guard keyValue(lines[keyIndex])?.value == "1" else {
                throw TrackerEvidenceConfigurationError(
                    "incompatible TargetManagement.outputShadowTracks; expected 1"
                )
            }
        }

        // Validate every section against the unmodified input before inserting
        // the observer key. This keeps section indexes stable and makes the
        // single permitted edit easy to audit.
        let visualRange = sectionBodyRange(start: visualSections[0], lines: lines)
        let visualTypes = visualRange.compactMap { index -> String? in
            guard let pair = keyValue(lines[index]), pair.key == "visualTrackerType" else { return nil }
            return pair.value
        }
        guard visualTypes == ["1"] else {
            throw TrackerEvidenceConfigurationError(
                "observer requires exactly one VisualTracker.visualTrackerType: 1 (NvDCF)"
            )
        }
        if shadowKeys.isEmpty {
            lines.insert("  outputShadowTracks: 1", at: targetSections[0] + 1)
        }

        let rendered = lines.joined(separator: "\n")
        return hadTrailingNewline ? rendered + "\n" : rendered
    }

    public static func materialize(
        basePath: String,
        effectivePath: String
    ) throws -> TrackerConfigMaterialization {
        let baseData = try Data(contentsOf: URL(fileURLWithPath: basePath))
        guard let canonical = String(data: baseData, encoding: .utf8) else {
            throw TrackerEvidenceConfigurationError("tracker YAML is not valid UTF-8")
        }
        let rendered = try effectiveContent(from: canonical)
        let effectiveData = Data(rendered.utf8)
        try effectiveData.write(to: URL(fileURLWithPath: effectivePath), options: .atomic)
        return TrackerConfigMaterialization(
            basePath: basePath,
            effectivePath: effectivePath,
            baseSHA256: sha256Hex(baseData),
            effectiveSHA256: sha256Hex(effectiveData)
        )
    }

    private static func uncommented(_ line: String) -> String {
        String(line.split(separator: "#", maxSplits: 1, omittingEmptySubsequences: false)[0])
            .trimmingCharacters(in: .whitespaces)
    }

    private static func isTopLevelSection(_ line: String) -> Bool {
        guard let first = line.first, first != " ", first != "\t" else { return false }
        return uncommented(line).hasSuffix(":")
    }

    private static func sectionBodyRange(start: Int, lines: [String]) -> Range<Int> {
        var end = start + 1
        while end < lines.count, !isTopLevelSection(lines[end]) { end += 1 }
        return (start + 1)..<end
    }

    private static func keyValue(_ line: String) -> (key: String, value: String)? {
        guard line.first == " " || line.first == "\t" else { return nil }
        let body = uncommented(line)
        guard let colon = body.firstIndex(of: ":") else { return nil }
        let key = body[..<colon].trimmingCharacters(in: .whitespaces)
        let value = body[body.index(after: colon)...].trimmingCharacters(in: .whitespaces)
        return (key, value)
    }

    private static func sha256Hex(_ data: Data) -> String {
        SHA256.hash(data: data).map { String(format: "%02x", $0) }.joined()
    }
}

public struct TrackerShadowKey: Hashable, Sendable, Equatable {
    public let classId: Int
    public let trackId: UInt64
}

public enum TrackerShadowTransition: Sendable, Equatable {
    case availability(TrackerShadowMetaAvailability?, TrackerShadowMetaAvailability)
    case frameGap(previous: UInt32, current: UInt32)
    case state(key: TrackerShadowKey, from: TrackerRawState?, to: TrackerRawState)
    case reconfirmedByObjectMeta(key: TrackerShadowKey)
    case noLongerReported(key: TrackerShadowKey)
}

public struct TrackerShadowObservationResult: Sendable, Equatable {
    public let evidence: TrackerShadowEvidence
    public let transitions: [TrackerShadowTransition]
}

/// Pure, pipeline-lifecycle-owned derivation over raw DeepStream evidence.
/// It measures consecutive INACTIVE observations only; it does not predict
/// boxes, invent ACTIVE states, or turn metadata absence into physical absence.
public struct TrackerShadowEvidenceObserver: Sendable {
    private var previousFrame: UInt32?
    private var previousAvailability: TrackerShadowMetaAvailability?
    private var previousStates: [TrackerShadowKey: TrackerRawState] = [:]
    private var inactiveCounts: [TrackerShadowKey: UInt32] = [:]

    public init() {}

    public mutating func reset() {
        previousFrame = nil
        previousAvailability = nil
        previousStates.removeAll(keepingCapacity: true)
        inactiveCounts.removeAll(keepingCapacity: true)
    }

    public mutating func observe(
        frameNum: UInt32,
        availability: TrackerShadowMetaAvailability,
        rawTracks: [RawTrackerShadowEvidence],
        objectEvidence: [TrackerEvidence]
    ) -> TrackerShadowObservationResult {
        var transitions: [TrackerShadowTransition] = []
        if previousAvailability != availability {
            transitions.append(.availability(previousAvailability, availability))
        }

        if let previousFrame, frameNum != previousFrame &+ 1 {
            transitions.append(.frameGap(previous: previousFrame, current: frameNum))
            previousStates.removeAll(keepingCapacity: true)
            inactiveCounts.removeAll(keepingCapacity: true)
        }
        self.previousFrame = frameNum
        self.previousAvailability = availability

        guard availability == .available else {
            previousStates.removeAll(keepingCapacity: true)
            inactiveCounts.removeAll(keepingCapacity: true)
            return TrackerShadowObservationResult(
                evidence: TrackerShadowEvidence(availability: availability),
                transitions: transitions
            )
        }

        let objectKeys = Set(objectEvidence.compactMap { object -> TrackerShadowKey? in
            guard let trackId = object.trackId else { return nil }
            return TrackerShadowKey(classId: object.classId, trackId: trackId)
        })
        for key in objectKeys where previousStates[key] != nil || inactiveCounts[key] != nil {
            transitions.append(.reconfirmedByObjectMeta(key: key))
            previousStates.removeValue(forKey: key)
            inactiveCounts.removeValue(forKey: key)
        }

        var currentStates: [TrackerShadowKey: TrackerRawState] = [:]
        var enriched: [TrackerShadowEvidence.Track] = []
        enriched.reserveCapacity(rawTracks.count)
        for raw in rawTracks {
            let key = TrackerShadowKey(classId: raw.classId, trackId: raw.trackId)
            let prior = previousStates[key]
            if prior != raw.trackerState {
                transitions.append(.state(key: key, from: prior, to: raw.trackerState))
            }
            currentStates[key] = raw.trackerState

            let inactiveCount: UInt32
            if raw.trackerState == .inactive {
                inactiveCount = inactiveCounts[key, default: 0] &+ 1
                inactiveCounts[key] = inactiveCount
            } else {
                inactiveCount = 0
                inactiveCounts.removeValue(forKey: key)
            }
            enriched.append(.init(raw: raw, consecutiveInactiveFrames: inactiveCount))
        }

        for key in previousStates.keys
        where currentStates[key] == nil && !objectKeys.contains(key) {
            transitions.append(.noLongerReported(key: key))
            inactiveCounts.removeValue(forKey: key)
        }
        previousStates = currentStates
        return TrackerShadowObservationResult(
            evidence: TrackerShadowEvidence(availability: .available, tracks: enriched),
            transitions: transitions
        )
    }
}

/// Per-frame JSON encoder shared by SSE and MQTT. Keeping it in DetectorCore
/// makes the dark-mode byte contract and additive observer shape executable
/// regression tests rather than review-only claims.
public enum DetectionFramePayloadEncoder {
    public static func encode(
        _ frame: DetectionFrame,
        globalChange: Bool = false,
        sceneValidity: SceneValiditySnapshot? = nil,
        imageQuality: ImageQualitySnapshot? = nil,
        trackerEvidenceMode: TrackerEvidenceMode = .off,
        overlayIdentityMode: OverlayIdentityMode = .off,
        timestampMs: Int64? = nil
    ) -> String {
        let nowMs = timestampMs ?? Int64(Date().timeIntervalSince1970 * 1000)
        let frameNum = frame.timing.frameNum >= 0
            ? frame.timing.frameNum
            : Int64(frame.detections.first?.frameNum ?? 0)
        let ptsNs = frame.timing.ptsNs
        let rtpTs = frame.timing.rtpTimestamp90k

        var json: String
        switch overlayIdentityMode {
        case .off:
            // This literal is the production v1 byte contract. Keep this path
            // isolated so an unset/off flag cannot change one byte.
            json = "{\"frameNum\":\(frameNum),\"ptsNs\":\(ptsNs),\"rtpTimestamp90k\":\(rtpTs),\"timestampMs\":\(nowMs),\"detections\":["
        case .shadow:
            let identity = OverlayFrameIdentityNormalizer.normalize(
                frame.timing.rawRTPIdentity
            )
            json = "{\"schema\":\"swift-edge-vision.detection-frame/v2\",\"overlayIdentityStatus\":\"\(identity.status.rawValue)\""
            if identity.status == .valid,
               let epoch = identity.streamEpoch,
               let sourceTimestamp = identity.sourceRtpTimestamp90k {
                json += ",\"streamEpoch\":\"\(epoch)\",\"sourceRtpTimestamp90k\":\(sourceTimestamp)"
            }
            json += ",\"frameNum\":\(frameNum),\"ptsNs\":\(ptsNs),\"rtpTimestamp90k\":\(rtpTs),\"timestampMs\":\(nowMs),\"detections\":["
        }

        for (i, det) in frame.detections.enumerated() {
            if i > 0 { json += "," }
            json += "{"
            json += "\"classId\":\(det.classId),"
            json += "\"confidence\":\(String(format: "%.4f", det.confidence)),"
            json += "\"x\":\(Int(det.x)),"
            json += "\"y\":\(Int(det.y)),"
            json += "\"w\":\(Int(det.width)),"
            json += "\"h\":\(Int(det.height))"
            if let tid = det.trackId {
                json += ",\"trackId\":\(tid)"
            }
            json += "}"
        }

        json += "]"
        if globalChange {
            json += ",\"global_change\":true"
        }
        if let sceneValidity,
           let encoded = try? JSONEncoder().encode(sceneValidity),
           let encodedString = String(data: encoded, encoding: .utf8) {
            json += ",\"scene_validity\":\(encodedString)"
        }
        if let imageQuality,
           let encoded = try? JSONEncoder().encode(imageQuality),
           let encodedString = String(data: encoded, encoding: .utf8) {
            json += ",\"image_quality\":\(encodedString)"
        }
        if trackerEvidenceMode == .observe, frame.timing.bInferDone >= 0 {
            json += ",\"trackerEvidence\":{\"bInferDone\":\(frame.timing.bInferDone != 0),\"objects\":["
            for (i, evidence) in frame.trackerEvidence.enumerated() {
                if i > 0 { json += "," }
                json += "{"
                if let trackID = evidence.trackId {
                    // Decimal strings retain all UInt64 identities in JavaScript.
                    json += "\"trackId\":\"\(trackID)\","
                }
                json += "\"classId\":\(evidence.classId),"
                json += "\"detectorConfidence\":\(String(format: "%.4f", evidence.detectorConfidence)),"
                json += "\"trackerConfidence\":\(String(format: "%.4f", evidence.trackerConfidence)),"
                json += "\"detectedThisFrame\":\(evidence.detectedThisFrame),"
                json += "\"trackerBbox\":{\"x\":\(Int(evidence.trackerBbox.x)),\"y\":\(Int(evidence.trackerBbox.y)),\"w\":\(Int(evidence.trackerBbox.w)),\"h\":\(Int(evidence.trackerBbox.h))}"
                if let detectorBbox = evidence.detectorBbox {
                    json += ",\"detectorBbox\":{\"x\":\(Int(detectorBbox.x)),\"y\":\(Int(detectorBbox.y)),\"w\":\(Int(detectorBbox.w)),\"h\":\(Int(detectorBbox.h))}"
                }
                json += "}"
            }
            json += "],\"shadowMeta\":"
            let shadow = frame.trackerShadowEvidence
                ?? TrackerShadowEvidence(availability: .missing)
            json += "{\"availability\":\"\(shadow.availability.rawValue)\",\"tracks\":["
            for (i, track) in shadow.tracks.enumerated() {
                if i > 0 { json += "," }
                let raw = track.raw
                json += "{\"trackId\":\"\(raw.trackId)\","
                json += "\"classId\":\(raw.classId),"
                json += "\"sourceId\":\(raw.sourceId),"
                json += "\"frameNum\":\(raw.frameNum),"
                json += "\"trackerState\":\"\(raw.trackerState.wireName)\","
                json += "\"rawTrackerState\":\(raw.trackerState.rawValue),"
                json += "\"trackerConfidence\":\(String(format: "%.4f", raw.trackerConfidence)),"
                json += "\"totalAgeFrames\":\(raw.totalAgeFrames),"
                json += "\"consecutiveInactiveFrames\":\(track.consecutiveInactiveFrames),"
                json += "\"bbox\":{\"x\":\(Int(raw.bbox.x)),\"y\":\(Int(raw.bbox.y)),\"w\":\(Int(raw.bbox.w)),\"h\":\(Int(raw.bbox.h))}"
                if let visibility = raw.borderVisibility {
                    json += ",\"borderVisibility\":\(String(format: "%.4f", visibility))"
                }
                json += "}"
            }
            json += "]}}"
        }
        json += "}"
        return json
    }
}
