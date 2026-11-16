import Crypto
import Foundation
import Synchronization

public struct DetectorReplayArtifact: Sendable, Equatable {
  public let role: String
  public let name: String
  public let sha256: String
  public let byteCount: UInt64

  public init(role: String, name: String, sha256: String, byteCount: UInt64) {
    self.role = role
    self.name = name
    self.sha256 = sha256
    self.byteCount = byteCount
  }
}

public struct DetectorReplayProvenance: Sendable, Equatable {
  public static let schema = "swift-edge-vision.detector-replay/v2"

  public let fixtureID: String
  public let sourceCommitLabel: String
  public let expectedFrameCount: UInt64
  public let stallTimeoutSeconds: UInt64
  public let drainTimeoutSeconds: UInt64
  public let artifacts: [DetectorReplayArtifact]
  public let runtimeLabels: [String: String]

  public init(
    fixtureID: String,
    sourceCommitLabel: String,
    expectedFrameCount: UInt64,
    stallTimeoutSeconds: UInt64,
    drainTimeoutSeconds: UInt64,
    artifacts: [DetectorReplayArtifact],
    runtimeLabels: [String: String]
  ) {
    self.fixtureID = fixtureID
    self.sourceCommitLabel = sourceCommitLabel
    self.expectedFrameCount = expectedFrameCount
    self.stallTimeoutSeconds = stallTimeoutSeconds
    self.drainTimeoutSeconds = drainTimeoutSeconds
    self.artifacts = artifacts
    self.runtimeLabels = runtimeLabels
  }
}

public enum DetectorReplayError: Error, Sendable, Equatable, CustomStringConvertible {
  case invalidConfiguration(String)
  case invalidEvidence(String)

  public var description: String {
    switch self {
    case .invalidConfiguration(let message), .invalidEvidence(let message):
      message
    }
  }
}

public enum DetectorReplayFileIdentity {
  public static func artifact(role: String, path: String) throws -> DetectorReplayArtifact {
    let attributes = try FileManager.default.attributesOfItem(atPath: path)
    guard let size = attributes[.size] as? NSNumber else {
      throw DetectorReplayError.invalidConfiguration("missing byte count for \(path)")
    }
    return DetectorReplayArtifact(
      role: role,
      name: URL(fileURLWithPath: path).lastPathComponent,
      sha256: try sha256(path: path),
      byteCount: size.uint64Value
    )
  }

  public static func sha256(path: String) throws -> String {
    let handle = try FileHandle(forReadingFrom: URL(fileURLWithPath: path))
    defer { try? handle.close() }
    var hasher = SHA256()
    while true {
      let data = try handle.read(upToCount: 1_048_576) ?? Data()
      if data.isEmpty { break }
      hasher.update(data: data)
    }
    return hasher.finalize().map { String(format: "%02x", $0) }.joined()
  }

  public static func matches(_ expected: DetectorReplayArtifact, path: String) throws -> Bool {
    try artifact(role: expected.role, path: path) == expected
  }
}

/// Incremental hash of exactly the bytes written through the already-open
/// trace file descriptor. The footer is deliberately excluded.
public struct DetectorReplayRecordHasher {
  private var hasher = SHA256()

  public init() {}

  public mutating func append(line: String) -> Data {
    let data = Data((line + "\n").utf8)
    append(bytes: data)
    return data
  }

  public mutating func append(bytes: Data) {
    hasher.update(data: bytes)
  }

  public mutating func finalize() -> String {
    hasher.finalize().map { String(format: "%02x", $0) }.joined()
  }
}

public struct DetectorReplayOutputProgress: Sendable, Equatable {
  public let writtenFrameCount: UInt64
  public let writeInFlight: Bool
  public let failure: String?

  public init(writtenFrameCount: UInt64, writeInFlight: Bool, failure: String?) {
    self.writtenFrameCount = writtenFrameCount
    self.writeInFlight = writeInFlight
    self.failure = failure
  }
}

/// Serializes trace bytes without making the write lock the progress lock.
/// A blocked filesystem write therefore cannot prevent the replay watchdog
/// from observing zero progress and starting bounded pipeline teardown.
public final class DetectorReplayOutputCoordinator: @unchecked Sendable {
  private struct WriterState {
    var recordsHasher = DetectorReplayRecordHasher()
  }

  private struct StatusState {
    var writtenFrameCount: UInt64 = 0
    var activeWrites: UInt64 = 0
    var failure: String?
    var closed = false
  }

  private let writeBytes: @Sendable (Data) throws -> Void
  private let writer = Mutex(WriterState())
  private let status = Mutex(StatusState())

  public init(writeBytes: @escaping @Sendable (Data) throws -> Void) {
    self.writeBytes = writeBytes
  }

  public var progress: DetectorReplayOutputProgress {
    status.withLock {
      DetectorReplayOutputProgress(
        writtenFrameCount: $0.writtenFrameCount,
        writeInFlight: $0.activeWrites != 0,
        failure: $0.failure
      )
    }
  }

  public func recordFailure(_ message: String) {
    status.withLock {
      if $0.failure == nil { $0.failure = message }
    }
  }

  public func write(line: String, countsFrame: Bool) throws {
    try status.withLock { state in
      guard !state.closed else {
        throw DetectorReplayError.invalidEvidence("trace output is already finalized")
      }
      guard state.failure == nil else {
        throw DetectorReplayError.invalidEvidence("trace output already failed")
      }
      state.activeWrites &+= 1
    }
    defer {
      status.withLock { $0.activeWrites &-= 1 }
    }

    let bytes = Data((line + "\n").utf8)
    do {
      try writer.withLock { state in
        try writeBytes(bytes)
        state.recordsHasher.append(bytes: bytes)
      }
      if countsFrame {
        status.withLock { $0.writtenFrameCount &+= 1 }
      }
    } catch {
      recordFailure(String(describing: error))
      throw error
    }
  }

  /// Must only be called after pipeline drain is proven. It fails immediately
  /// instead of waiting on the writer lock if any callback is still in flight.
  public func closeAndFinalizeHash() throws -> String {
    try status.withLock { state in
      guard !state.closed else {
        throw DetectorReplayError.invalidEvidence("trace output finalized more than once")
      }
      guard state.activeWrites == 0 else {
        throw DetectorReplayError.invalidEvidence(
          "trace output cannot finalize while a callback write is active")
      }
      state.closed = true
    }
    return writer.withLock { $0.recordsHasher.finalize() }
  }
}

public enum DetectorReplayFinalizationDisposition: Sendable, Equatable {
  case finalize
  case abandonIncompleteOutput
}

public enum DetectorReplayFinalizationPolicy {
  public static func disposition(drainProven: Bool) -> DetectorReplayFinalizationDisposition {
    drainProven ? .finalize : .abandonIncompleteOutput
  }
}

public struct DetectorReplayInferenceConfigMaterialization: Sendable, Equatable {
  public let basePath: String
  public let effectivePath: String
  public let baseSHA256: String
  public let effectiveSHA256: String
}

/// Derives the replay nvinfer config from the canonical production config.
/// Only artifact paths change; every inference parameter and threshold remains
/// byte-for-byte inherited from production.
public enum DetectorReplayInferenceConfigMaterializer {
  public static func effectiveContent(
    from canonical: String,
    enginePath: String,
    labelsPath: String,
    parserPath: String
  ) throws -> String {
    guard !canonical.contains("\r") else {
      throw DetectorReplayError.invalidConfiguration("nvinfer config must use LF line endings")
    }
    guard
      [enginePath, labelsPath, parserPath].allSatisfy({
        !$0.isEmpty && !$0.contains("\0") && !$0.contains("\n") && !$0.contains("\r")
      })
    else {
      throw DetectorReplayError.invalidConfiguration(
        "nvinfer artifact paths must be non-empty single-line strings")
    }
    let replacements = [
      "model-engine-file": enginePath,
      "labelfile-path": labelsPath,
      "custom-lib-path": parserPath,
    ]
    var counts = Dictionary(uniqueKeysWithValues: replacements.keys.map { ($0, 0) })
    var inPropertySection = false
    var lines = canonical.split(separator: "\n", omittingEmptySubsequences: false).map(String.init)
    let hadTrailingNewline = canonical.hasSuffix("\n")
    if hadTrailingNewline, lines.last == "" { lines.removeLast() }

    for index in lines.indices {
      let trimmed = lines[index].trimmingCharacters(in: .whitespaces)
      if trimmed.hasPrefix("[") && trimmed.hasSuffix("]") {
        inPropertySection = trimmed == "[property]"
        continue
      }
      guard inPropertySection, !trimmed.hasPrefix("#"), let equals = trimmed.firstIndex(of: "=")
      else {
        continue
      }
      let key = String(trimmed[..<equals]).trimmingCharacters(in: .whitespaces)
      guard let value = replacements[key] else { continue }
      counts[key, default: 0] += 1
      lines[index] = "\(key)=\(value)"
    }

    for key in replacements.keys.sorted() where counts[key] != 1 {
      throw DetectorReplayError.invalidConfiguration(
        "expected exactly one [property] \(key); found \(counts[key, default: 0])"
      )
    }
    let rendered = lines.joined(separator: "\n")
    return hadTrailingNewline ? rendered + "\n" : rendered
  }

  public static func materialize(
    basePath: String,
    effectivePath: String,
    enginePath: String,
    labelsPath: String,
    parserPath: String
  ) throws -> DetectorReplayInferenceConfigMaterialization {
    let baseData = try Data(contentsOf: URL(fileURLWithPath: basePath))
    guard let canonical = String(data: baseData, encoding: .utf8) else {
      throw DetectorReplayError.invalidConfiguration("nvinfer config is not valid UTF-8")
    }
    let effective = try effectiveContent(
      from: canonical,
      enginePath: enginePath,
      labelsPath: labelsPath,
      parserPath: parserPath
    )
    try Data(effective.utf8).write(
      to: URL(fileURLWithPath: effectivePath),
      options: .atomic
    )
    return DetectorReplayInferenceConfigMaterialization(
      basePath: basePath,
      effectivePath: effectivePath,
      baseSHA256: try DetectorReplayFileIdentity.sha256(path: basePath),
      effectiveSHA256: try DetectorReplayFileIdentity.sha256(path: effectivePath)
    )
  }
}

/// The nvinfer/nvtracker branch shared by production and DetectorReplay. The
/// source and lifecycle differ, while model/tracker ordering and pool settings
/// have one executable declaration that tests can compare in live/offline mode.
public enum DeepStreamInferenceChainDescription {
  public static func build(
    sourcePrefix: String,
    muxName: String,
    trackerName: String,
    liveSource: Bool,
    nvinferConfigPath: String,
    trackerConfigPath: String,
    trackerLibraryPath: String
  ) throws -> String {
    let paths = [nvinferConfigPath, trackerConfigPath, trackerLibraryPath]
    guard
      paths.allSatisfy({
        !$0.isEmpty && !$0.contains("\0") && !$0.contains("\n") && !$0.contains("\r")
      })
    else {
      throw DetectorReplayError.invalidConfiguration(
        "pipeline paths must be non-empty single-line strings")
    }
    let validElementName = { (value: String) in
      !value.isEmpty && value.allSatisfy { $0.isLetter || $0.isNumber || $0 == "_" }
    }
    guard !sourcePrefix.isEmpty,
      !sourcePrefix.contains("\0"),
      !sourcePrefix.contains("\n"),
      !sourcePrefix.contains("\r"),
      validElementName(muxName), validElementName(trackerName)
    else {
      throw DetectorReplayError.invalidConfiguration(
        "invalid DeepStream chain source or element name")
    }
    return """
      \(sourcePrefix) ! queue max-size-buffers=4 leaky=no \
         ! \(muxName).sink_0 nvstreammux name=\(muxName) batch-size=1 width=1920 height=1080 \
             live-source=\(liveSource ? 1 : 0) batched-push-timeout=40000 nvbuf-memory-type=0 buffer-pool-size=8 \
         ! nvinfer config-file-path=\(quote(nvinferConfigPath)) \
         ! nvtracker name=\(trackerName) \
             ll-config-file=\(quote(trackerConfigPath)) \
             ll-lib-file=\(quote(trackerLibraryPath)) \
         ! fakesink sync=false async=false
      """
  }

  private static func quote(_ value: String) -> String {
    let escaped =
      value
      .replacingOccurrences(of: "\\", with: "\\\\")
      .replacingOccurrences(of: "\"", with: "\\\"")
    return "\"\(escaped)\""
  }
}

public enum DetectorReplayPipelineDescription {
  public static func build(
    inputPath: String,
    nvinferConfigPath: String,
    trackerConfigPath: String,
    trackerLibraryPath: String
  ) throws -> String {
    guard !inputPath.isEmpty,
      !inputPath.contains("\0"), !inputPath.contains("\n"), !inputPath.contains("\r")
    else {
      throw DetectorReplayError.invalidConfiguration(
        "input path must be a non-empty single-line string")
    }
    let quotedInput =
      inputPath
      .replacingOccurrences(of: "\\", with: "\\\\")
      .replacingOccurrences(of: "\"", with: "\\\"")
    let source =
      "filesrc location=\"\(quotedInput)\" ! qtdemux ! h264parse ! nvv4l2decoder name=replay_decoder num-extra-surfaces=4"
    return try DeepStreamInferenceChainDescription.build(
      sourcePrefix: source,
      muxName: "replay_mux",
      trackerName: "replay_tracker",
      liveSource: false,
      nvinferConfigPath: nvinferConfigPath,
      trackerConfigPath: trackerConfigPath,
      trackerLibraryPath: trackerLibraryPath
    )
  }
}

public struct DetectorReplayTraceSummary: Sendable, Equatable {
  public let terminalOutcome: DetectorReplayTerminalOutcome
  public let admissionFailures: [String]
  public let expectedFrameCount: UInt64
  public let frameCount: UInt64
  public let firstFrameNum: Int64?
  public let lastFrameNum: Int64?
  public let firstPtsNs: Int64?
  public let lastPtsNs: Int64?
  public let frameGapCount: UInt64
  public let duplicateFrameCount: UInt64
  public let outOfOrderFrameCount: UInt64
  public let duplicatePtsCount: UInt64
  public let outOfOrderPtsCount: UInt64
  public let missingFrameMetaCount: UInt64
  public let missingPtsCount: UInt64
  public let inferSkippedCount: UInt64
  public let unavailableFrameCount: UInt64
  public let shadowAvailabilityCounts: [String: UInt64]

  public var isLossless: Bool {
    terminalOutcome == .cleanEOS
      && admissionFailures.isEmpty
      && frameCount == expectedFrameCount
      && firstFrameNum == 0
      && frameGapCount == 0
      && duplicateFrameCount == 0
      && outOfOrderFrameCount == 0
      && duplicatePtsCount == 0
      && outOfOrderPtsCount == 0
      && missingFrameMetaCount == 0
      && missingPtsCount == 0
      && inferSkippedCount == 0
      && unavailableFrameCount == 0
  }
}

public enum DetectorReplayTerminalOutcome: String, Sendable, Equatable, Codable {
  case cleanEOS = "eos"
  case pipelineError = "pipeline_error"
  case stall = "stall"
  case drainTimeout = "drain_timeout"
}

/// Pure no-progress watchdog state. The runtime supplies monotonic nanoseconds;
/// wall clock never enters replay evidence.
public struct DetectorReplayProgressMonitor: Sendable, Equatable {
  private let timeoutNs: UInt64
  private var lastFrameCount: UInt64
  private var lastProgressNs: UInt64

  public init(timeoutNs: UInt64, initialFrameCount: UInt64 = 0, startedAtNs: UInt64) {
    self.timeoutNs = timeoutNs
    self.lastFrameCount = initialFrameCount
    self.lastProgressNs = startedAtNs
  }

  public mutating func isStalled(frameCount: UInt64, nowNs: UInt64) -> Bool {
    if frameCount != lastFrameCount {
      lastFrameCount = frameCount
      lastProgressNs = nowNs
      return false
    }
    guard nowNs >= lastProgressNs else {
      lastProgressNs = nowNs
      return false
    }
    return nowNs - lastProgressNs >= timeoutNs
  }
}

/// Stateful canonical encoder. One instance belongs to exactly one fresh
/// replay process and is called synchronously from the nvtracker pad probe.
public struct DetectorReplayTraceState: Sendable {
  private let expectedFrameCount: UInt64
  private var frameCount: UInt64 = 0
  private var firstFrameNum: Int64?
  private var lastFrameNum: Int64?
  private var firstPtsNs: Int64?
  private var lastPtsNs: Int64?
  private var frameGapCount: UInt64 = 0
  private var duplicateFrameCount: UInt64 = 0
  private var outOfOrderFrameCount: UInt64 = 0
  private var duplicatePtsCount: UInt64 = 0
  private var outOfOrderPtsCount: UInt64 = 0
  private var missingFrameMetaCount: UInt64 = 0
  private var missingPtsCount: UInt64 = 0
  private var inferSkippedCount: UInt64 = 0
  private var unavailableFrameCount: UInt64 = 0
  private var shadowAvailabilityCounts: [String: UInt64] = [:]

  public init(expectedFrameCount: UInt64) {
    self.expectedFrameCount = expectedFrameCount
  }

  public mutating func encodeFrame(_ frame: DetectionFrame) throws -> String {
    let frameNum = frame.timing.frameNum
    let ptsNs = frame.timing.ptsNs
    let shadow = frame.trackerShadowEvidence ?? TrackerShadowEvidence(availability: .missing)
    var unavailableReasons: [String] = []

    if frameNum < 0 {
      missingFrameMetaCount &+= 1
      unavailableReasons.append("frame_meta_missing")
    } else {
      if firstFrameNum == nil { firstFrameNum = frameNum }
      if let previous = lastFrameNum {
        if frameNum == previous {
          duplicateFrameCount &+= 1
        } else if frameNum < previous {
          outOfOrderFrameCount &+= 1
        } else if frameNum > previous + 1 {
          frameGapCount &+= UInt64(frameNum - previous - 1)
          lastFrameNum = frameNum
        } else {
          lastFrameNum = frameNum
        }
      } else {
        lastFrameNum = frameNum
      }
    }

    if ptsNs < 0 {
      missingPtsCount &+= 1
      unavailableReasons.append("pts_missing")
    } else {
      if firstPtsNs == nil { firstPtsNs = ptsNs }
      if let previous = lastPtsNs {
        if ptsNs == previous {
          duplicatePtsCount &+= 1
        } else if ptsNs < previous {
          outOfOrderPtsCount &+= 1
        } else {
          lastPtsNs = ptsNs
        }
      } else {
        lastPtsNs = ptsNs
      }
    }

    if frame.timing.bInferDone != 1 {
      inferSkippedCount &+= 1
      unavailableReasons.append(
        frame.timing.bInferDone < 0 ? "infer_meta_missing" : "infer_not_run")
    }
    shadowAvailabilityCounts[shadow.availability.rawValue, default: 0] &+= 1
    if shadow.availability != .available {
      unavailableReasons.append("shadow_meta_\(shadow.availability.rawValue)")
    }
    if !unavailableReasons.isEmpty { unavailableFrameCount &+= 1 }
    frameCount &+= 1

    return try DetectorReplayTraceEncoder.frame(
      frame,
      shadow: shadow,
      availability: unavailableReasons.isEmpty ? "AVAILABLE" : "UNAVAILABLE",
      unavailableReasons: unavailableReasons.sorted()
    )
  }

  public func summary(
    terminalOutcome: DetectorReplayTerminalOutcome,
    admissionFailures: [String] = []
  ) -> DetectorReplayTraceSummary {
    DetectorReplayTraceSummary(
      terminalOutcome: terminalOutcome,
      admissionFailures: admissionFailures.sorted(),
      expectedFrameCount: expectedFrameCount,
      frameCount: frameCount,
      firstFrameNum: firstFrameNum,
      lastFrameNum: lastFrameNum,
      firstPtsNs: firstPtsNs,
      lastPtsNs: lastPtsNs,
      frameGapCount: frameGapCount,
      duplicateFrameCount: duplicateFrameCount,
      outOfOrderFrameCount: outOfOrderFrameCount,
      duplicatePtsCount: duplicatePtsCount,
      outOfOrderPtsCount: outOfOrderPtsCount,
      missingFrameMetaCount: missingFrameMetaCount,
      missingPtsCount: missingPtsCount,
      inferSkippedCount: inferSkippedCount,
      unavailableFrameCount: unavailableFrameCount,
      shadowAvailabilityCounts: shadowAvailabilityCounts
    )
  }
}

public enum DetectorReplayTraceEncoder {
  public static func header(_ provenance: DetectorReplayProvenance) throws -> String {
    let artifacts = try sortedCanonical(
      provenance.artifacts.map {
        ArtifactRecord(role: $0.role, name: $0.name, sha256: $0.sha256, byteCount: $0.byteCount)
      })
    return try encode(
      HeaderRecord(
        type: "header",
        schema: DetectorReplayProvenance.schema,
        fixtureID: provenance.fixtureID,
        sourceCommitLabel: provenance.sourceCommitLabel,
        expectedFrameCount: provenance.expectedFrameCount,
        stallTimeoutSeconds: provenance.stallTimeoutSeconds,
        drainTimeoutSeconds: provenance.drainTimeoutSeconds,
        pipeline:
          "filesrc>qtdemux>h264parse>nvv4l2decoder>nvstreammux(live-source=0)>nvinfer>nvtracker>metadata-shim",
        trackerEvidenceMode: "observe",
        freshProcessRequired: true,
        artifacts: artifacts,
        runtimeLabels: provenance.runtimeLabels
      ))
  }

  fileprivate static func frame(
    _ frame: DetectionFrame,
    shadow: TrackerShadowEvidence,
    availability: String,
    unavailableReasons: [String]
  ) throws -> String {
    let detections = try sortedCanonical(
      frame.detections.map { detection in
        DetectionRecord(
          classID: detection.classId,
          confidence: try exact(detection.confidence),
          x: try exact(detection.x),
          y: try exact(detection.y),
          width: try exact(detection.width),
          height: try exact(detection.height),
          trackID: detection.trackId.map(String.init)
        )
      })
    let objects = try sortedCanonical(
      frame.trackerEvidence.map { object in
        TrackerObjectRecord(
          classID: object.classId,
          trackID: object.trackId.map(String.init),
          detectorConfidence: try exact(object.detectorConfidence),
          trackerConfidence: try exact(object.trackerConfidence),
          detectedThisFrame: object.detectedThisFrame,
          detectorBbox: try object.detectorBbox.map(bbox),
          trackerBbox: try bbox(object.trackerBbox)
        )
      })
    let tracks = try sortedCanonical(
      shadow.tracks.map { track in
        let raw = track.raw
        return ShadowTrackRecord(
          classID: raw.classId,
          trackID: String(raw.trackId),
          sourceID: raw.sourceId,
          frameNum: raw.frameNum,
          trackerState: raw.trackerState.wireName,
          rawTrackerState: raw.trackerState.rawValue,
          trackerConfidence: try exact(raw.trackerConfidence),
          totalAgeFrames: raw.totalAgeFrames,
          consecutiveInactiveFrames: track.consecutiveInactiveFrames,
          bbox: try bbox(raw.bbox),
          borderVisibility: try raw.borderVisibility.map(exact)
        )
      })
    return try encode(
      FrameRecord(
        type: "frame",
        frameNum: frame.timing.frameNum,
        ptsNs: frame.timing.ptsNs,
        bInferDone: frame.timing.bInferDone < 0 ? nil : frame.timing.bInferDone != 0,
        observationAvailability: availability,
        unavailableReasons: unavailableReasons,
        detections: detections,
        trackerObjects: objects,
        shadowMeta: ShadowMetaRecord(availability: shadow.availability.rawValue, tracks: tracks)
      ))
  }

  public static func footer(
    summary: DetectorReplayTraceSummary,
    recordsSHA256: String
  ) throws -> String {
    try encode(
      FooterRecord(
        type: "footer",
        terminalOutcome: summary.terminalOutcome.rawValue,
        admissionFailures: summary.admissionFailures,
        expectedFrameCount: summary.expectedFrameCount,
        frameCount: summary.frameCount,
        firstFrameNum: summary.firstFrameNum,
        lastFrameNum: summary.lastFrameNum,
        firstPtsNs: summary.firstPtsNs,
        lastPtsNs: summary.lastPtsNs,
        frameGapCount: summary.frameGapCount,
        duplicateFrameCount: summary.duplicateFrameCount,
        outOfOrderFrameCount: summary.outOfOrderFrameCount,
        duplicatePtsCount: summary.duplicatePtsCount,
        outOfOrderPtsCount: summary.outOfOrderPtsCount,
        missingFrameMetaCount: summary.missingFrameMetaCount,
        missingPtsCount: summary.missingPtsCount,
        inferSkippedCount: summary.inferSkippedCount,
        unavailableFrameCount: summary.unavailableFrameCount,
        shadowAvailabilityCounts: summary.shadowAvailabilityCounts,
        recordsSHA256: recordsSHA256,
        lossless: summary.isLossless
      ))
  }

  private static func encode<T: Encodable>(_ value: T) throws -> String {
    let encoder = JSONEncoder()
    encoder.outputFormatting = [.sortedKeys, .withoutEscapingSlashes]
    let data = try encoder.encode(value)
    guard let result = String(data: data, encoding: .utf8) else {
      throw DetectorReplayError.invalidEvidence("canonical JSON is not UTF-8")
    }
    return result
  }

  private static func exact(_ value: Float) throws -> Double {
    guard value.isFinite else {
      throw DetectorReplayError.invalidEvidence("non-finite DeepStream float")
    }
    // Float32 is exactly representable as Double. JSONEncoder emits a decimal
    // that round-trips through Double and back to the identical Float bit pattern.
    return Double(value)
  }

  private static func bbox(_ value: TrackerEvidence.Bbox) throws -> BboxRecord {
    BboxRecord(
      x: try exact(value.x), y: try exact(value.y),
      width: try exact(value.w), height: try exact(value.h)
    )
  }

  /// Sorting by canonical serialized bytes makes every serialized field part
  /// of the order. Identical keys imply byte-identical records, so their
  /// relative order cannot affect the resulting frame bytes.
  private static func sortedCanonical<T: Encodable>(_ records: [T]) throws -> [T] {
    try records.map { record in
      (record: record, key: try encode(record))
    }.sorted { $0.key < $1.key }.map(\.record)
  }

  private struct ArtifactRecord: Encodable {
    let role: String
    let name: String
    let sha256: String
    let byteCount: UInt64
  }
  private struct HeaderRecord: Encodable {
    let type: String
    let schema: String
    let fixtureID: String
    let sourceCommitLabel: String
    let expectedFrameCount: UInt64
    let stallTimeoutSeconds: UInt64
    let drainTimeoutSeconds: UInt64
    let pipeline: String
    let trackerEvidenceMode: String
    let freshProcessRequired: Bool
    let artifacts: [ArtifactRecord]
    let runtimeLabels: [String: String]
  }
  private struct BboxRecord: Encodable {
    let x: Double
    let y: Double
    let width: Double
    let height: Double
  }
  private struct DetectionRecord: Encodable {
    let classID: Int
    let confidence: Double
    let x: Double
    let y: Double
    let width: Double
    let height: Double
    let trackID: String?
  }
  private struct TrackerObjectRecord: Encodable {
    let classID: Int
    let trackID: String?
    let detectorConfidence: Double
    let trackerConfidence: Double
    let detectedThisFrame: Bool
    let detectorBbox: BboxRecord?
    let trackerBbox: BboxRecord
  }
  private struct ShadowTrackRecord: Encodable {
    let classID: Int
    let trackID: String
    let sourceID: UInt32
    let frameNum: UInt32
    let trackerState: String
    let rawTrackerState: Int32
    let trackerConfidence: Double
    let totalAgeFrames: UInt32
    let consecutiveInactiveFrames: UInt32
    let bbox: BboxRecord
    let borderVisibility: Double?
  }
  private struct ShadowMetaRecord: Encodable {
    let availability: String
    let tracks: [ShadowTrackRecord]
  }
  private struct FrameRecord: Encodable {
    let type: String
    let frameNum: Int64
    let ptsNs: Int64
    let bInferDone: Bool?
    let observationAvailability: String
    let unavailableReasons: [String]
    let detections: [DetectionRecord]
    let trackerObjects: [TrackerObjectRecord]
    let shadowMeta: ShadowMetaRecord
  }
  private struct FooterRecord: Encodable {
    let type: String
    let terminalOutcome: String
    let admissionFailures: [String]
    let expectedFrameCount: UInt64
    let frameCount: UInt64
    let firstFrameNum: Int64?
    let lastFrameNum: Int64?
    let firstPtsNs: Int64?
    let lastPtsNs: Int64?
    let frameGapCount: UInt64
    let duplicateFrameCount: UInt64
    let outOfOrderFrameCount: UInt64
    let duplicatePtsCount: UInt64
    let outOfOrderPtsCount: UInt64
    let missingFrameMetaCount: UInt64
    let missingPtsCount: UInt64
    let inferSkippedCount: UInt64
    let unavailableFrameCount: UInt64
    let shadowAvailabilityCounts: [String: UInt64]
    let recordsSHA256: String
    let lossless: Bool
  }
}
