import ArgumentParser
import CGStreamer
import DetectorCore
internal import Foundation
import Synchronization

#if canImport(Glibc)
  import Glibc
#elseif canImport(Musl)
  import Musl
#endif

@main
struct DetectorReplay: ParsableCommand {
  static let configuration = CommandConfiguration(
    abstract:
      "Lossless file replay through the production chain on a qualified non-production Orin"
  )

  @Option(name: .long, help: "Stable fixture identifier written into the trace header")
  var fixtureID: String

  @Option(
    name: .long, help: "Operator-supplied source commit label; binary SHA-256 is authoritative")
  var sourceCommit: String

  @Option(name: .long, help: "Input H.264 MP4 path")
  var input: String

  @Option(name: .long, help: "New JSONL output path; existing files are rejected")
  var output: String

  @Option(name: .long, help: "Expected decoded-frame count established independently with ffprobe")
  var expectedFrameCount: Int

  @Option(name: .long, help: "Production TensorRT engine path")
  var engine: String

  @Option(name: .long, help: "Production YOLO parser shared-library path")
  var parser: String

  @Option(name: .long, help: "Production label-file path")
  var labels: String

  @Option(name: .long, help: "Canonical production nvinfer config path")
  var nvinferConfig: String

  @Option(name: .long, help: "Canonical production NvDCF config path")
  var trackerConfig: String

  @Option(name: .long, help: "ZoneSpec bound to this fixture")
  var zoneSpec: String

  @Option(name: .long, help: "NvMultiObjectTracker library used by nvtracker")
  var trackerLibrary: String =
    "/opt/nvidia/deepstream/deepstream/lib/libnvds_nvmultiobjecttracker.so"

  @Option(name: .long, help: "Executable to hash; defaults to this process")
  var binaryPath: String = "/proc/self/exe"

  @Option(name: .long)
  var deepstreamVersion: String

  @Option(name: .long)
  var jetpackVersion: String

  @Option(name: .long)
  var cudaVersion: String

  @Option(name: .long)
  var tensorrtVersion: String

  @Option(name: .long, help: "Fail after this many seconds without a newly written frame")
  var stallTimeoutSeconds: Int = 120

  @Option(name: .long, help: "Bound for proving the GStreamer pipeline reached NULL")
  var drainTimeoutSeconds: Int = 10

  mutating func validate() throws {
    guard expectedFrameCount > 0 else {
      throw ValidationError("--expected-frame-count must be positive")
    }
    guard (1...3600).contains(stallTimeoutSeconds) else {
      throw ValidationError("--stall-timeout-seconds must be between 1 and 3600")
    }
    guard (1...60).contains(drainTimeoutSeconds) else {
      throw ValidationError("--drain-timeout-seconds must be between 1 and 60")
    }
    let requiredStrings = [
      fixtureID, sourceCommit, input, output, engine, parser, labels,
      nvinferConfig, trackerConfig, zoneSpec, trackerLibrary, binaryPath,
      deepstreamVersion, jetpackVersion, cudaVersion, tensorrtVersion,
    ]
    guard requiredStrings.allSatisfy({ !$0.isEmpty }) else {
      throw ValidationError("all replay identity and runtime options must be non-empty")
    }
  }

  func run() throws {
    let fileManager = FileManager.default
    let tempDirectory = fileManager.temporaryDirectory
      .appendingPathComponent("sev-detector-replay-\(getpid())", isDirectory: true)
    try fileManager.createDirectory(
      at: tempDirectory,
      withIntermediateDirectories: false,
      attributes: [.posixPermissions: 0o700]
    )
    var preserveTemporaryDirectory = false
    defer {
      if !preserveTemporaryDirectory { try? fileManager.removeItem(at: tempDirectory) }
    }

    let effectiveNvinferPath = tempDirectory.appendingPathComponent("nvinfer-replay.txt").path
    let effectiveTrackerPath = tempDirectory.appendingPathComponent("tracker-observe.yml").path
    let inference = try DetectorReplayInferenceConfigMaterializer.materialize(
      basePath: nvinferConfig,
      effectivePath: effectiveNvinferPath,
      enginePath: engine,
      labelsPath: labels,
      parserPath: parser
    )
    let tracker = try TrackerEvidenceConfigMaterializer.materialize(
      basePath: trackerConfig,
      effectivePath: effectiveTrackerPath
    )

    let artifactSources = [
      ReplayArtifactSource(role: "source_video", path: input),
      ReplayArtifactSource(role: "replay_binary", path: binaryPath),
      ReplayArtifactSource(role: "tensorrt_engine", path: engine),
      ReplayArtifactSource(role: "bbox_parser", path: parser),
      ReplayArtifactSource(role: "labels", path: labels),
      ReplayArtifactSource(role: "nvinfer_config_canonical", path: nvinferConfig),
      ReplayArtifactSource(role: "nvinfer_config_effective", path: effectiveNvinferPath),
      ReplayArtifactSource(role: "tracker_config_canonical", path: trackerConfig),
      ReplayArtifactSource(role: "tracker_config_effective", path: effectiveTrackerPath),
      ReplayArtifactSource(role: "zone_spec", path: zoneSpec),
      ReplayArtifactSource(role: "nvtracker_library", path: trackerLibrary),
    ]
    var artifacts = try artifactSources.map { source in
      try DetectorReplayFileIdentity.artifact(role: source.role, path: source.path)
    }
    artifacts.sort { ($0.role, $0.name) < ($1.role, $1.name) }

    guard
      artifacts.first(where: { $0.role == "nvinfer_config_canonical" })?.sha256
        == inference.baseSHA256,
      artifacts.first(where: { $0.role == "nvinfer_config_effective" })?.sha256
        == inference.effectiveSHA256,
      artifacts.first(where: { $0.role == "tracker_config_canonical" })?.sha256
        == tracker.baseSHA256,
      artifacts.first(where: { $0.role == "tracker_config_effective" })?.sha256
        == tracker.effectiveSHA256
    else {
      throw DetectorReplayError.invalidConfiguration(
        "materialized config identity changed while preparing replay")
    }

    let provenance = DetectorReplayProvenance(
      fixtureID: fixtureID,
      sourceCommitLabel: sourceCommit,
      expectedFrameCount: UInt64(expectedFrameCount),
      stallTimeoutSeconds: UInt64(stallTimeoutSeconds),
      drainTimeoutSeconds: UInt64(drainTimeoutSeconds),
      artifacts: artifacts,
      runtimeLabels: [
        "cuda": cudaVersion,
        "deepstream": deepstreamVersion,
        "jetpack": jetpackVersion,
        "tensorrt": tensorrtVersion,
      ]
    )
    let sink = try ReplaySink(outputPath: output, provenance: provenance)
    let description = try DetectorReplayPipelineDescription.build(
      inputPath: input,
      nvinferConfigPath: effectiveNvinferPath,
      trackerConfigPath: effectiveTrackerPath,
      trackerLibraryPath: trackerLibrary
    )

    configureGStreamerPlugins(
      registryPath: tempDirectory.appendingPathComponent("gst-registry.bin").path)
    gst_init(nil, nil)
    gst_update_registry()

    // Construction stays inside the catch so a parse or probe-install failure
    // still reaches sink.finish and retains a lossless=false footer. With no
    // pipeline there are no streaming callbacks, so the drain is vacuously
    // proven.
    var pipeline: ReplayPipeline?
    let terminal: ReplayPipelineTerminal
    do {
      let constructed = try ReplayPipeline(description: description, sink: sink)
      pipeline = constructed
      try constructed.start()
      terminal = constructed.waitForTerminal(
        stallTimeoutNs: UInt64(stallTimeoutSeconds) * 1_000_000_000)
    } catch {
      terminal = ReplayPipelineTerminal(
        outcome: .pipelineError,
        detail: "pipeline construction or start failed: \(error)"
      )
    }
    let drained =
      pipeline?.stop(timeoutNs: UInt64(drainTimeoutSeconds) * 1_000_000_000) ?? true
    guard DetectorReplayFinalizationPolicy.disposition(drainProven: drained) == .finalize else {
      // The streaming callback may still own the writer lock or be using the
      // private configs/registry. Do not finalize, rehash, release, or remove
      // any of that state; process exit is the safe reclamation boundary.
      preserveTemporaryDirectory = true
      throw DetectorReplayError.invalidEvidence(
        "pipeline NULL transition timed out; output is incomplete and has no footer; "
          + "retained replay runtime state at \(tempDirectory.path) until process exit"
      )
    }
    let admissionFailures = verifyArtifactStability(
      sources: artifactSources,
      expected: artifacts
    )
    let summary = try sink.finish(
      terminalOutcome: terminal.outcome,
      admissionFailures: admissionFailures
    )

    guard summary.isLossless else {
      throw DetectorReplayError.invalidEvidence(
        "replay preserved an ineligible trace (terminal \(summary.terminalOutcome.rawValue), "
          + "frames \(summary.frameCount)/\(summary.expectedFrameCount), "
          + "gaps \(summary.frameGapCount), duplicates \(summary.duplicateFrameCount), "
          + "out-of-order \(summary.outOfOrderFrameCount), unavailable \(summary.unavailableFrameCount)); "
          + "the JSONL footer is retained with lossless=false; \(terminal.detail)"
      )
    }
    writeStandardError(
      "DetectorReplay complete: \(summary.frameCount) lossless frames -> \(output)")
  }
}

private struct ReplayArtifactSource {
  let role: String
  let path: String
}

private func verifyArtifactStability(
  sources: [ReplayArtifactSource],
  expected: [DetectorReplayArtifact]
) -> [String] {
  let expectedByRole = Dictionary(uniqueKeysWithValues: expected.map { ($0.role, $0) })
  return sources.sorted { $0.role < $1.role }.compactMap { source in
    guard let identity = expectedByRole[source.role] else {
      return "artifact_identity_missing:\(source.role)"
    }
    do {
      return try DetectorReplayFileIdentity.matches(identity, path: source.path)
        ? nil
        : "artifact_changed:\(source.role)"
    } catch {
      return "artifact_unreadable:\(source.role)"
    }
  }
}

private struct ReplayPipelineTerminal {
  let outcome: DetectorReplayTerminalOutcome
  let detail: String
}

private struct ReplaySinkStorage {
  var observer = TrackerShadowEvidenceObserver()
  var trace: DetectorReplayTraceState
  var finished = false
}

/// Synchronous pad-probe sink. Backpressure is intentional offline: a slow
/// filesystem must slow the pipeline, never silently drop evidence. Progress
/// and failure state use a separate mutex so the watchdog remains responsive
/// while this callback is blocked in a write.
private final class ReplaySink: @unchecked Sendable {
  private let handle: FileHandle
  private let output: DetectorReplayOutputCoordinator
  private let storage: Mutex<ReplaySinkStorage>

  init(outputPath: String, provenance: DetectorReplayProvenance) throws {
    let fd = open(
      outputPath,
      O_WRONLY | O_CREAT | O_EXCL | O_CLOEXEC | O_NOFOLLOW,
      mode_t(S_IRUSR | S_IWUSR)
    )
    guard fd >= 0 else {
      throw DetectorReplayError.invalidConfiguration(
        "cannot create output \(outputPath): \(String(cString: strerror(errno)))"
      )
    }
    let outputHandle = FileHandle(fileDescriptor: fd, closeOnDealloc: true)
    self.handle = outputHandle
    self.output = DetectorReplayOutputCoordinator { bytes in
      try outputHandle.write(contentsOf: bytes)
    }
    do {
      let header = try DetectorReplayTraceEncoder.header(provenance)
      try output.write(line: header, countsFrame: false)
    } catch {
      try? handle.close()
      throw error
    }
    self.storage = Mutex(
      ReplaySinkStorage(
        trace: DetectorReplayTraceState(expectedFrameCount: provenance.expectedFrameCount)
      ))
  }

  var progress: DetectorReplayOutputProgress { output.progress }

  func ingest(
    count: Int32,
    detections: UnsafePointer<SEVDetection>?,
    shadowMeta: SEVShadowMetaResult,
    shadowTracks: UnsafePointer<SEVShadowTrack>?,
    timing: SEVFrameTiming
  ) {
    guard output.progress.failure == nil else { return }
    do {
      try storage.withLock { state in
        guard !state.finished else { return }
        let frame = try decodeFrame(
          count: count,
          detections: detections,
          shadowMeta: shadowMeta,
          shadowTracks: shadowTracks,
          timing: timing,
          observer: &state.observer
        )
        let line = try state.trace.encodeFrame(frame)
        try output.write(line: line, countsFrame: true)
      }
    } catch {
      output.recordFailure(String(describing: error))
    }
  }

  func finish(
    terminalOutcome: DetectorReplayTerminalOutcome,
    admissionFailures: [String]
  ) throws -> DetectorReplayTraceSummary {
    let progress = output.progress
    var failures = admissionFailures
    if progress.failure != nil { failures.append("sink_failure") }
    let summary = try storage.withLock { state in
      guard !state.finished else {
        throw DetectorReplayError.invalidEvidence("trace sink finalized more than once")
      }
      state.finished = true
      return state.trace.summary(
        terminalOutcome: terminalOutcome,
        admissionFailures: failures
      )
    }
    let recordsSHA256 = try output.closeAndFinalizeHash()
    try handle.synchronize()
    let footer = try DetectorReplayTraceEncoder.footer(
      summary: summary,
      recordsSHA256: recordsSHA256
    )
    try handle.write(contentsOf: Data((footer + "\n").utf8))
    try handle.synchronize()
    try handle.close()
    return summary
  }

  private func decodeFrame(
    count: Int32,
    detections: UnsafePointer<SEVDetection>?,
    shadowMeta: SEVShadowMetaResult,
    shadowTracks: UnsafePointer<SEVShadowTrack>?,
    timing: SEVFrameTiming,
    observer: inout TrackerShadowEvidenceObserver
  ) throws -> DetectionFrame {
    // sev_nvds_flatten fills a fixed 300-slot buffer and stops silently at
    // capacity, so a frame reporting exactly 300 objects cannot prove its
    // list is complete — and both fresh-process runs would truncate
    // identically, hiding the loss from the byte-identity gate. Fail closed
    // at the cap.
    guard count >= 0, count < 300 else {
      if count >= 300 {
        throw DetectorReplayError.invalidEvidence(
          "object list reached the metadata-shim flatten capacity (\(count)); "
            + "completeness is unprovable")
      }
      throw DetectorReplayError.invalidEvidence(
        "metadata shim returned invalid object count \(count)")
    }
    guard count == 0 || detections != nil else {
      throw DetectorReplayError.invalidEvidence("metadata shim returned objects without storage")
    }

    var legacy = [Detection]()
    var objects = [TrackerEvidence]()
    legacy.reserveCapacity(Int(count))
    objects.reserveCapacity(Int(count))
    if let detections {
      for index in 0..<Int(count) {
        let raw = detections[index]
        let trackID = raw.trackerId == UInt64.max ? nil : raw.trackerId
        let legacyTrackID: Int?
        if let trackID {
          guard let exact = Int(exactly: trackID) else {
            throw DetectorReplayError.invalidEvidence(
              "tracker ID \(trackID) cannot be represented by the production legacy Detection type"
            )
          }
          legacyTrackID = exact
        } else {
          legacyTrackID = nil
        }
        let detectedThisFrame = raw.detectedThisFrame != 0
        legacy.append(
          Detection(
            x: raw.left, y: raw.top, width: raw.width, height: raw.height,
            classId: Int(raw.classId), confidence: raw.confidence,
            trackId: legacyTrackID, frameNum: Int(raw.frameNum)
          ))
        objects.append(
          TrackerEvidence(
            trackId: trackID,
            classId: Int(raw.classId),
            detectorConfidence: raw.confidence,
            trackerConfidence: raw.trackerConfidence,
            detectedThisFrame: detectedThisFrame,
            trackerBbox: .init(
              x: raw.trackLeft, y: raw.trackTop,
              w: raw.trackWidth, h: raw.trackHeight
            ),
            detectorBbox: detectedThisFrame
              ? .init(x: raw.detLeft, y: raw.detTop, w: raw.detWidth, h: raw.detHeight)
              : nil
          ))
      }
    }

    let rawAvailability: TrackerShadowMetaAvailability
    switch shadowMeta.status {
    case 0: rawAvailability = .available
    case 1: rawAvailability = .missing
    case 3: rawAvailability = .truncated
    default: rawAvailability = .malformed
    }
    var effectiveAvailability = rawAvailability
    var rawShadow = [RawTrackerShadowEvidence]()
    if rawAvailability == .available {
      let shadowCount = Int(shadowMeta.count)
      if shadowCount < 0 || shadowCount > 300 || (shadowCount > 0 && shadowTracks == nil) {
        effectiveAvailability = .malformed
      } else if let shadowTracks {
        rawShadow.reserveCapacity(shadowCount)
        for index in 0..<shadowCount {
          let raw = shadowTracks[index]
          guard let trackerState = TrackerRawState(rawValue: raw.trackerState) else {
            effectiveAvailability = .malformed
            rawShadow.removeAll(keepingCapacity: true)
            break
          }
          rawShadow.append(
            RawTrackerShadowEvidence(
              trackId: raw.trackerId,
              classId: Int(raw.classId),
              sourceId: raw.sourceId,
              frameNum: raw.frameNum,
              trackerState: trackerState,
              trackerConfidence: raw.trackerConfidence,
              totalAgeFrames: raw.totalAgeFrames,
              bbox: .init(x: raw.left, y: raw.top, w: raw.width, h: raw.height),
              borderVisibility: raw.hasBorderVisibility != 0 ? raw.borderVisibility : nil
            ))
        }
      }
    }

    let shadowEvidence: TrackerShadowEvidence
    if timing.frameNum >= 0, timing.frameNum <= Int64(UInt32.max) {
      shadowEvidence =
        observer.observe(
          frameNum: UInt32(timing.frameNum),
          availability: effectiveAvailability,
          rawTracks: effectiveAvailability == .available ? rawShadow : [],
          objectEvidence: objects
        ).evidence
    } else {
      shadowEvidence = TrackerShadowEvidence(availability: .missing)
    }
    let ptsNs = timing.ptsNs
    let rtpTimestamp90k =
      ptsNs >= 0
      ? (ptsNs / 1_000_000) * 90 + (ptsNs % 1_000_000) * 90 / 1_000_000
      : -1
    return DetectionFrame(
      detections: legacy,
      frameLatencyNs: 0,
      timing: FrameTiming(
        decodeMs: 0, streammuxMs: 0, inferenceMs: 0,
        preprocessMs: 0, postprocessMs: 0,
        ptsNs: ptsNs, rtpTimestamp90k: rtpTimestamp90k,
        frameNum: timing.frameNum, bInferDone: timing.bInferDone
      ),
      trackerEvidence: objects,
      trackerShadowEvidence: shadowEvidence
    )
  }
}

@_cdecl("sev_detector_replay_probe_entry")
private func detectorReplayProbeEntry(
  count: Int32,
  detections: UnsafePointer<SEVDetection>?,
  shadowMeta: SEVShadowMetaResult,
  shadowTracks: UnsafePointer<SEVShadowTrack>?,
  frameLatencyNs: UInt64,
  timing: SEVFrameTiming,
  userData: UnsafeMutableRawPointer?
) {
  _ = frameLatencyNs
  guard let userData else { return }
  let sink = Unmanaged<ReplaySink>.fromOpaque(userData).takeUnretainedValue()
  sink.ingest(
    count: count,
    detections: detections,
    shadowMeta: shadowMeta,
    shadowTracks: shadowTracks,
    timing: timing
  )
}

private final class ReplayPipeline {
  private let sink: ReplaySink
  private var pipeline: UnsafeMutablePointer<GstElement>?
  private var tracker: UnsafeMutablePointer<GstElement>?
  private var probeID: gulong = 0
  private var retainedSink: UnsafeMutableRawPointer?
  private var stopped = false
  private var teardownProven = false

  init(description: String, sink: ReplaySink) throws {
    self.sink = sink
    var error: UnsafeMutablePointer<GError>?
    guard let parsed = gst_parse_launch(description, &error) else {
      let message = error.map { String(cString: $0.pointee.message) } ?? "unknown parse failure"
      if let error { g_error_free(error) }
      throw DetectorReplayError.invalidConfiguration("GStreamer parse failed: \(message)")
    }
    if let error {
      let message = String(cString: error.pointee.message)
      g_error_free(error)
      gst_object_unref(UnsafeMutableRawPointer(parsed))
      throw DetectorReplayError.invalidConfiguration(
        "GStreamer parse warning treated as fatal: \(message)")
    }
    pipeline = parsed
    guard let replayTracker = gst_bin_get_by_name(sev_gst_bin_cast(parsed), "replay_tracker")
    else {
      stop()
      throw DetectorReplayError.invalidConfiguration("replay_tracker element missing after parse")
    }
    tracker = replayTracker

    let retained = Unmanaged.passRetained(sink).toOpaque()
    retainedSink = retained
    probeID = sev_install_detection_probe(
      replayTracker,
      "src",
      1,
      0,
      detectorReplayProbeEntry,
      retained
    )
    guard probeID != 0 else {
      stop()
      throw DetectorReplayError.invalidConfiguration("failed to install replay_tracker src probe")
    }
  }

  deinit { _ = stop() }

  func start() throws {
    guard let pipeline else {
      throw DetectorReplayError.invalidConfiguration("replay pipeline was already stopped")
    }
    guard gst_element_set_state(pipeline, GST_STATE_PLAYING) != GST_STATE_CHANGE_FAILURE else {
      throw DetectorReplayError.invalidConfiguration("replay pipeline failed to enter PLAYING")
    }
  }

  func waitForTerminal(stallTimeoutNs: UInt64) -> ReplayPipelineTerminal {
    guard let pipeline else {
      return ReplayPipelineTerminal(
        outcome: .pipelineError,
        detail: "replay pipeline was already stopped"
      )
    }
    var monitor = DetectorReplayProgressMonitor(
      timeoutNs: stallTimeoutNs,
      startedAtNs: monotonicNowNs()
    )
    while true {
      let progress = sink.progress
      if let failure = progress.failure {
        return ReplayPipelineTerminal(
          outcome: .pipelineError,
          detail: "trace sink failed: \(failure)"
        )
      }
      var message: UnsafeMutablePointer<CChar>?
      switch sev_gst_bus_pop_error(pipeline, &message) {
      case 1:
        let detail = message.map { String(cString: $0) } ?? "unknown GStreamer error"
        if let message { g_free(message) }
        return ReplayPipelineTerminal(outcome: .pipelineError, detail: detail)
      case 2:
        return ReplayPipelineTerminal(outcome: .cleanEOS, detail: "clean EOS")
      default:
        if monitor.isStalled(
          frameCount: progress.writtenFrameCount,
          nowNs: monotonicNowNs()
        ) {
          return ReplayPipelineTerminal(
            outcome: .stall,
            detail: "no written-frame progress within the configured bound"
          )
        }
        usleep(10_000)
      }
    }
  }

  @discardableResult
  func stop(timeoutNs: UInt64 = 10_000_000_000) -> Bool {
    guard !stopped else { return teardownProven }
    stopped = true
    if let pipeline, sev_gst_set_null_and_wait(pipeline, guint64(timeoutNs)) == 0 {
      // Deliberately retain the pipeline, probe, and callback context until
      // process exit. An unproved drain is an admission failure; releasing
      // these pointers could race a still-running streaming callback.
      return false
    }
    if let tracker, probeID != 0 {
      if let pad = gst_element_get_static_pad(tracker, "src") {
        gst_pad_remove_probe(pad, probeID)
        gst_object_unref(UnsafeMutableRawPointer(pad))
      }
      probeID = 0
    }
    if let tracker {
      gst_object_unref(UnsafeMutableRawPointer(tracker))
      self.tracker = nil
    }
    if let retainedSink {
      Unmanaged<ReplaySink>.fromOpaque(retainedSink).release()
      self.retainedSink = nil
    }
    if let pipeline {
      gst_object_unref(UnsafeMutableRawPointer(pipeline))
      self.pipeline = nil
    }
    teardownProven = true
    return true
  }
}

private func configureGStreamerPlugins(registryPath: String) {
  let pluginPaths = [
    "/usr/lib/gstreamer-1.0",
    "/usr/share/nvidia-container-passthrough/usr/lib/aarch64-linux-gnu/gstreamer-1.0",
    "/usr/lib/aarch64-linux-gnu/gstreamer-1.0",
  ]
  let current = getenv("GST_PLUGIN_PATH").map { String(cString: $0) } ?? ""
  let combined = pluginPaths.reduce(into: current) { result, path in
    guard !result.split(separator: ":").contains(Substring(path)) else { return }
    result = result.isEmpty ? path : "\(result):\(path)"
  }
  setenv("GST_PLUGIN_PATH", combined, 1)
  setenv("GST_PLUGIN_SCANNER", "", 1)
  setenv("GST_REGISTRY", registryPath, 1)
  setenv("GST_REGISTRY_UPDATE", "yes", 1)
}

private func monotonicNowNs() -> UInt64 {
  UInt64(gst_util_get_timestamp())
}

private func writeStandardError(_ message: String) {
  try? FileHandle.standardError.write(contentsOf: Data((message + "\n").utf8))
}

// MARK: - Unreachable motion-branch entry points
//
// Kept in main.swift: SwiftPM parses a single-file executable as a library,
// which @main requires; a second source file would break that.
//
// CGStreamer's motion branch (sev_motion_diff.c) calls these Swift entry
// points, which the Detector target defines. The replay pipeline never builds
// the motion branch, so they are unreachable here. With a dynamic Swift
// stdlib the linker drops the motion code and never asks for them; with
// --static-swift-stdlib (the JetPack 7.2.1 image) it keeps that code and the
// link fails without definitions. Trap if one is ever reached: replay output
// from a pipeline that grew a motion branch would not be the production chain.

@_cdecl("sev_motion_appsink_entry")
func detectorReplayUnreachableMotionEvent(
  event: UnsafePointer<SEVMotionEvent>?,
  userData: UnsafeMutableRawPointer?
) {
  fatalError("DetectorReplay: motion branch callback reached; replay has no motion branch")
}

@_cdecl("sev_motion_frame_entry")
func detectorReplayUnreachableMotionFrame(userData: UnsafeMutableRawPointer?) {
  fatalError("DetectorReplay: motion frame callback reached; replay has no motion branch")
}

@_cdecl("sev_scene_luma_entry")
func detectorReplayUnreachableSceneLuma(
  luma: UnsafePointer<UInt8>?,
  width: Int32,
  height: Int32,
  monotonicSeconds: Double,
  foregroundCount: Int32,
  totalPixels: Int32,
  userData: UnsafeMutableRawPointer?
) {
  fatalError("DetectorReplay: scene luma callback reached; replay has no motion branch")
}

@_cdecl("sev_image_quality_luma_entry")
func detectorReplayUnreachableImageQualityLuma(
  luma: UnsafePointer<UInt8>?,
  width: Int32,
  height: Int32,
  monotonicSeconds: Double,
  foregroundCount: Int32,
  totalPixels: Int32,
  foregroundMask: UnsafePointer<UInt8>?,
  foregroundMaskCount: Int32,
  userData: UnsafeMutableRawPointer?
) {
  fatalError("DetectorReplay: image quality callback reached; replay has no motion branch")
}
