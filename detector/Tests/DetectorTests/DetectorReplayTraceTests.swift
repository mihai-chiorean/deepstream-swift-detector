import Dispatch
import Foundation
import Testing

@testable import DetectorCore

private let replayNvinferConfig = """
  [property]
  gpu-id=0
  model-engine-file=/app/original.engine
  labelfile-path=/app/original-labels.txt
  interval=0
  custom-lib-path=/app/lib/original-parser.so
  parse-bbox-func-name=NvDsInferParseYolo26

  [class-attrs-all]
  pre-cluster-threshold=0.45

  """

@Test("replay nvinfer materialization changes artifact paths only")
func replayNvinferMaterialization() throws {
  let effective = try DetectorReplayInferenceConfigMaterializer.effectiveContent(
    from: replayNvinferConfig,
    enginePath: "/e/engine.plan",
    labelsPath: "/e/labels.txt",
    parserPath: "/e/parser.so"
  )
  #expect(effective.contains("model-engine-file=/e/engine.plan"))
  #expect(effective.contains("labelfile-path=/e/labels.txt"))
  #expect(effective.contains("custom-lib-path=/e/parser.so"))
  #expect(effective.contains("interval=0"))
  #expect(effective.contains("pre-cluster-threshold=0.45"))
  #expect(!effective.contains("/app/original"))
}

@Test("replay nvinfer materialization rejects missing and duplicate bindings")
func replayNvinferMaterializationRejectsAmbiguity() {
  #expect(throws: DetectorReplayError.self) {
    try DetectorReplayInferenceConfigMaterializer.effectiveContent(
      from: replayNvinferConfig.replacingOccurrences(of: "custom-lib-path", with: "other-path"),
      enginePath: "/e", labelsPath: "/l", parserPath: "/p"
    )
  }
  #expect(throws: DetectorReplayError.self) {
    try DetectorReplayInferenceConfigMaterializer.effectiveContent(
      from: replayNvinferConfig.replacingOccurrences(
        of: "custom-lib-path=/app/lib/original-parser.so\n",
        with: "custom-lib-path=/app/lib/original-parser.so\ncustom-lib-path=/second.so\n"
      ),
      enginePath: "/e", labelsPath: "/l", parserPath: "/p"
    )
  }
}

@Test("replay pipeline is finite, non-live, non-leaky, and source-only")
func replayPipelineContract() throws {
  let pipeline = try DetectorReplayPipelineDescription.build(
    inputPath: #"/e/a clip "quoted".mp4"#,
    nvinferConfigPath: "/e/infer.txt",
    trackerConfigPath: "/e/tracker.yml",
    trackerLibraryPath: "/e/tracker.so"
  )
  #expect(pipeline.contains("filesrc"))
  #expect(pipeline.contains("qtdemux"))
  #expect(pipeline.contains("nvv4l2decoder"))
  #expect(pipeline.contains("nvstreammux"))
  #expect(pipeline.contains("live-source=0"))
  #expect(pipeline.contains("! nvinfer config-file-path="))
  #expect(pipeline.contains("nvtracker name=replay_tracker"))
  #expect(pipeline.contains("fakesink sync=false async=false"))
  #expect(pipeline.contains("leaky=no"))
  #expect(!pipeline.contains("rtspsrc"))
  #expect(!pipeline.contains("appsink"))
  #expect(!pipeline.contains("tee name="))
  #expect(pipeline.contains(#"location="/e/a clip \"quoted\".mp4""#))

  let live = try DeepStreamInferenceChainDescription.build(
    sourcePrefix: "t.", muxName: "m", trackerName: "sev_tracker",
    liveSource: true,
    nvinferConfigPath: "/e/infer.txt",
    trackerConfigPath: "/e/tracker.yml",
    trackerLibraryPath: "/e/tracker.so"
  )
  for invariant in [
    "queue max-size-buffers=4 leaky=no",
    "batch-size=1 width=1920 height=1080",
    "batched-push-timeout=40000 nvbuf-memory-type=0 buffer-pool-size=8",
    "fakesink sync=false async=false",
  ] {
    #expect(pipeline.contains(invariant))
    #expect(live.contains(invariant))
  }
  #expect(live.contains("live-source=1"))
}

private func replayFrame(
  frameNum: Int64,
  ptsNs: Int64,
  bInferDone: Int32 = 1,
  availability: TrackerShadowMetaAvailability = .available,
  reversed: Bool = false
) -> DetectionFrame {
  let detections = [
    Detection(
      x: 20.1234567, y: 30, width: 40, height: 50, classId: 3, confidence: 0.8, trackId: 9,
      frameNum: Int(frameNum)),
    Detection(
      x: 10, y: 20, width: 30, height: 40, classId: 0, confidence: 0.2, trackId: 7,
      frameNum: Int(frameNum)),
  ]
  let objects = [
    TrackerEvidence(
      trackId: 9, classId: 3, detectorConfidence: 0.8, trackerConfidence: 0.9,
      detectedThisFrame: true,
      trackerBbox: .init(x: 20, y: 30, w: 40, h: 50),
      detectorBbox: .init(x: 21, y: 31, w: 39, h: 49)
    ),
    TrackerEvidence(
      trackId: 7, classId: 0, detectorConfidence: -0.1, trackerConfidence: 0.6,
      detectedThisFrame: false,
      trackerBbox: .init(x: 10, y: 20, w: 30, h: 40), detectorBbox: nil
    ),
  ]
  let raw = RawTrackerShadowEvidence(
    trackId: 7, classId: 0, sourceId: 0, frameNum: UInt32(max(0, frameNum)),
    trackerState: .inactive, trackerConfidence: 0.6, totalAgeFrames: 40,
    bbox: .init(x: 10, y: 20, w: 30, h: 40), borderVisibility: nil
  )
  return DetectionFrame(
    detections: reversed ? detections.reversed() : detections,
    frameLatencyNs: 999,
    timing: FrameTiming(
      decodeMs: 99, streammuxMs: 99, inferenceMs: 99,
      preprocessMs: 99, postprocessMs: 99,
      ptsNs: ptsNs, rtpTimestamp90k: 0,
      frameNum: frameNum, bInferDone: bInferDone
    ),
    trackerEvidence: reversed ? objects.reversed() : objects,
    trackerShadowEvidence: TrackerShadowEvidence(
      availability: availability,
      tracks: availability == .available
        ? [.init(raw: raw, consecutiveInactiveFrames: 1)]
        : []
    )
  )
}

private func evidenceFrame(
  detections: [Detection],
  objects: [TrackerEvidence],
  tracks: [TrackerShadowEvidence.Track]
) -> DetectionFrame {
  DetectionFrame(
    detections: detections,
    frameLatencyNs: 0,
    timing: FrameTiming(
      decodeMs: 0, streammuxMs: 0, inferenceMs: 0,
      preprocessMs: 0, postprocessMs: 0,
      ptsNs: 100, rtpTimestamp90k: 0,
      frameNum: 0, bInferDone: 1
    ),
    trackerEvidence: objects,
    trackerShadowEvidence: TrackerShadowEvidence(availability: .available, tracks: tracks)
  )
}

@Test("canonical replay JSON ignores list order, latency, and wall clock")
func replayCanonicalFrameBytes() throws {
  var first = DetectorReplayTraceState(expectedFrameCount: 1)
  var second = DetectorReplayTraceState(expectedFrameCount: 1)
  let lineA = try first.encodeFrame(replayFrame(frameNum: 0, ptsNs: 128_000_000))
  let lineB = try second.encodeFrame(replayFrame(frameNum: 0, ptsNs: 128_000_000, reversed: true))
  #expect(lineA == lineB)
  #expect(!lineA.contains("timestamp"))
  #expect(!lineA.contains("decodeMs"))

  let object = try #require(
    try JSONSerialization.jsonObject(with: Data(lineA.utf8)) as? [String: Any]
  )
  #expect(object["frameNum"] as? Int == 0)
  #expect(object["observationAvailability"] as? String == "AVAILABLE")
  let trackerObjects = try #require(object["trackerObjects"] as? [[String: Any]])
  #expect(trackerObjects.map { $0["trackID"] as? String } == ["7", "9"])
}

@Test("Float32 evidence round-trips without decimal precision loss")
func replayFloatEvidenceIsExact() throws {
  let probe = Float(bitPattern: 0x3eaa_aaab)
  let detection = Detection(
    x: probe, y: probe, width: probe, height: probe,
    classId: 0, confidence: probe, trackId: 1, frameNum: 0
  )
  let object = TrackerEvidence(
    trackId: 1, classId: 0,
    detectorConfidence: probe, trackerConfidence: probe,
    detectedThisFrame: true,
    trackerBbox: .init(x: probe, y: probe, w: probe, h: probe),
    detectorBbox: .init(x: probe, y: probe, w: probe, h: probe)
  )
  let shadow = TrackerShadowEvidence.Track(
    raw: RawTrackerShadowEvidence(
      trackId: 1, classId: 0, sourceId: 0, frameNum: 0,
      trackerState: .inactive, trackerConfidence: probe, totalAgeFrames: 2,
      bbox: .init(x: probe, y: probe, w: probe, h: probe),
      borderVisibility: probe
    ),
    consecutiveInactiveFrames: 1
  )
  var trace = DetectorReplayTraceState(expectedFrameCount: 1)
  let line = try trace.encodeFrame(
    evidenceFrame(detections: [detection], objects: [object], tracks: [shadow]))
  let root = try #require(
    try JSONSerialization.jsonObject(with: Data(line.utf8)) as? [String: Any])
  let serializedDetection = try #require((root["detections"] as? [[String: Any]])?.first)
  let serializedObject = try #require((root["trackerObjects"] as? [[String: Any]])?.first)
  let shadowMeta = try #require(root["shadowMeta"] as? [String: Any])
  let serializedShadow = try #require((shadowMeta["tracks"] as? [[String: Any]])?.first)

  for field in ["confidence", "x", "y", "width", "height"] {
    let number = try #require(serializedDetection[field] as? NSNumber)
    #expect(Float(number.doubleValue).bitPattern == probe.bitPattern)
  }
  for field in ["detectorConfidence", "trackerConfidence"] {
    let number = try #require(serializedObject[field] as? NSNumber)
    #expect(Float(number.doubleValue).bitPattern == probe.bitPattern)
  }
  for boxName in ["detectorBbox", "trackerBbox"] {
    let box = try #require(serializedObject[boxName] as? [String: Any])
    for field in ["x", "y", "width", "height"] {
      let number = try #require(box[field] as? NSNumber)
      #expect(Float(number.doubleValue).bitPattern == probe.bitPattern)
    }
  }
  for field in ["trackerConfidence", "borderVisibility"] {
    let number = try #require(serializedShadow[field] as? NSNumber)
    #expect(Float(number.doubleValue).bitPattern == probe.bitPattern)
  }
  let shadowBox = try #require(serializedShadow["bbox"] as? [String: Any])
  for field in ["x", "y", "width", "height"] {
    let number = try #require(shadowBox[field] as? NSNumber)
    #expect(Float(number.doubleValue).bitPattern == probe.bitPattern)
  }
}

@Test("canonical ordering resolves collisions in every evidence collection")
func replayOrderingUsesEverySerializedField() throws {
  let detections = [
    Detection(
      x: 1, y: 2, width: 3, height: 4, classId: 0, confidence: 0.2, trackId: 7, frameNum: 0),
    Detection(
      x: 1, y: 2, width: 3, height: 4, classId: 0, confidence: 0.8, trackId: 7, frameNum: 0),
  ]
  let objects = [
    TrackerEvidence(
      trackId: 7, classId: 0, detectorConfidence: 0.2, trackerConfidence: 0.3,
      detectedThisFrame: false,
      trackerBbox: .init(x: 1, y: 2, w: 3, h: 4), detectorBbox: nil),
    TrackerEvidence(
      trackId: 7, classId: 0, detectorConfidence: 0.8, trackerConfidence: 0.9,
      detectedThisFrame: true,
      trackerBbox: .init(x: 1, y: 2, w: 30, h: 40),
      detectorBbox: .init(x: 5, y: 6, w: 7, h: 8)),
  ]
  let tracks = [
    TrackerShadowEvidence.Track(
      raw: RawTrackerShadowEvidence(
        trackId: 7, classId: 0, sourceId: 0, frameNum: 0,
        trackerState: .active, trackerConfidence: 0.3, totalAgeFrames: 10,
        bbox: .init(x: 1, y: 2, w: 3, h: 4), borderVisibility: nil),
      consecutiveInactiveFrames: 0),
    TrackerShadowEvidence.Track(
      raw: RawTrackerShadowEvidence(
        trackId: 7, classId: 0, sourceId: 0, frameNum: 0,
        trackerState: .inactive, trackerConfidence: 0.9, totalAgeFrames: 20,
        bbox: .init(x: 1, y: 2, w: 30, h: 40), borderVisibility: 0.5),
      consecutiveInactiveFrames: 2),
  ]
  var forward = DetectorReplayTraceState(expectedFrameCount: 1)
  var reverse = DetectorReplayTraceState(expectedFrameCount: 1)
  let lineA = try forward.encodeFrame(
    evidenceFrame(detections: detections, objects: objects, tracks: tracks))
  let lineB = try reverse.encodeFrame(
    evidenceFrame(
      detections: detections.reversed(),
      objects: objects.reversed(),
      tracks: tracks.reversed()))
  #expect(lineA == lineB)
}

@Test("trace records unavailable evidence but fails lossless admission")
func replayUnavailableEvidenceFailsClosed() throws {
  var trace = DetectorReplayTraceState(expectedFrameCount: 1)
  let line = try trace.encodeFrame(
    replayFrame(
      frameNum: 0,
      ptsNs: 128_000_000,
      bInferDone: 0,
      availability: .missing
    ))
  let summary = trace.summary(terminalOutcome: .cleanEOS)
  #expect(line.contains(#""observationAvailability":"UNAVAILABLE""#))
  #expect(line.contains("infer_not_run"))
  #expect(line.contains("shadow_meta_missing"))
  #expect(summary.frameCount == 1)
  #expect(summary.unavailableFrameCount == 1)
  #expect(!summary.isLossless)
}

@Test("trace detects gaps, duplicates, out-of-order frames, and non-monotonic PTS")
func replayContinuityAudit() throws {
  var trace = DetectorReplayTraceState(expectedFrameCount: 5)
  _ = try trace.encodeFrame(replayFrame(frameNum: 0, ptsNs: 100))
  _ = try trace.encodeFrame(replayFrame(frameNum: 2, ptsNs: 200))
  _ = try trace.encodeFrame(replayFrame(frameNum: 2, ptsNs: 200))
  _ = try trace.encodeFrame(replayFrame(frameNum: 1, ptsNs: 150))
  _ = try trace.encodeFrame(replayFrame(frameNum: 3, ptsNs: 300))
  let summary = trace.summary(terminalOutcome: .cleanEOS)
  #expect(summary.frameGapCount == 1)
  #expect(summary.duplicateFrameCount == 1)
  #expect(summary.outOfOrderFrameCount == 1)
  #expect(summary.duplicatePtsCount == 1)
  #expect(summary.outOfOrderPtsCount == 1)
  #expect(!summary.isLossless)
}

@Test("late pipeline error rejects a complete frame sequence")
func replayLatePipelineErrorFailsAdmission() throws {
  var trace = DetectorReplayTraceState(expectedFrameCount: 1)
  _ = try trace.encodeFrame(replayFrame(frameNum: 0, ptsNs: 100))
  let summary = trace.summary(terminalOutcome: .pipelineError)
  let footer = try DetectorReplayTraceEncoder.footer(
    summary: summary,
    recordsSHA256: String(repeating: "d", count: 64)
  )
  #expect(summary.frameCount == summary.expectedFrameCount)
  #expect(!summary.isLossless)
  #expect(footer.contains(#""terminalOutcome":"pipeline_error""#))
  #expect(footer.contains(#""lossless":false"#))
}

@Test(
  "non-EOS terminal outcomes reject admission",
  arguments: [
    DetectorReplayTerminalOutcome.stall,
    DetectorReplayTerminalOutcome.drainTimeout,
  ])
func replayTerminalOutcomesFailClosed(outcome: DetectorReplayTerminalOutcome) throws {
  var trace = DetectorReplayTraceState(expectedFrameCount: 1)
  _ = try trace.encodeFrame(replayFrame(frameNum: 0, ptsNs: 100))
  #expect(!trace.summary(terminalOutcome: outcome).isLossless)
}

@Test("artifact drift rejects an otherwise clean replay")
func replayArtifactDriftFailsAdmission() throws {
  var trace = DetectorReplayTraceState(expectedFrameCount: 1)
  _ = try trace.encodeFrame(replayFrame(frameNum: 0, ptsNs: 100))
  let summary = trace.summary(
    terminalOutcome: .cleanEOS,
    admissionFailures: ["artifact_changed:source_video"]
  )
  #expect(!summary.isLossless)
  #expect(summary.admissionFailures == ["artifact_changed:source_video"])
}

@Test("no-progress monitor uses a bounded monotonic interval")
func replayProgressMonitor() {
  var monitor = DetectorReplayProgressMonitor(timeoutNs: 100, startedAtNs: 1_000)
  let beforeTimeout = monitor.isStalled(frameCount: 0, nowNs: 1_099)
  let progressResets = monitor.isStalled(frameCount: 1, nowNs: 2_000)
  let beforeResetTimeout = monitor.isStalled(frameCount: 1, nowNs: 2_099)
  let atTimeout = monitor.isStalled(frameCount: 1, nowNs: 2_100)
  let clockReversalResets = monitor.isStalled(frameCount: 1, nowNs: 500)
  #expect(!beforeTimeout)
  #expect(!progressResets)
  #expect(!beforeResetTimeout)
  #expect(atTimeout)
  #expect(!clockReversalResets)
}

@Test("blocked trace write leaves watchdog progress independently readable")
func replayBlockedWriterLeavesProgressReadable() throws {
  let writeEntered = DispatchSemaphore(value: 0)
  let releaseWrite = DispatchSemaphore(value: 0)
  let writeFinished = DispatchSemaphore(value: 0)
  let progressRead = DispatchSemaphore(value: 0)
  let output = DetectorReplayOutputCoordinator { _ in
    writeEntered.signal()
    releaseWrite.wait()
  }

  DispatchQueue.global().async {
    try? output.write(line: "frame", countsFrame: true)
    writeFinished.signal()
  }
  let entered = writeEntered.wait(timeout: .now() + .seconds(2))
  #expect(entered == .success)

  DispatchQueue.global().async {
    _ = output.progress
    progressRead.signal()
  }
  let readableWhileBlocked = progressRead.wait(timeout: .now() + .seconds(1))
  #expect(readableWhileBlocked == .success)

  var watchdog = DetectorReplayProgressMonitor(timeoutNs: 100, startedAtNs: 0)
  let stalled = watchdog.isStalled(frameCount: 0, nowNs: 100)
  #expect(stalled)
  #expect(
    DetectorReplayFinalizationPolicy.disposition(drainProven: false)
      == .abandonIncompleteOutput)

  releaseWrite.signal()
  let finished = writeFinished.wait(timeout: .now() + .seconds(2))
  #expect(finished == .success)
  #expect(output.progress.writtenFrameCount == 1)
  #expect(!output.progress.writeInFlight)
  var expectedHasher = DetectorReplayRecordHasher()
  _ = expectedHasher.append(line: "frame")
  #expect(try output.closeAndFinalizeHash() == expectedHasher.finalize())
}

@Test("trace write failure is visible without advancing progress")
func replayWriterFailureIsTerminal() {
  struct TestWriteError: Error {}
  let output = DetectorReplayOutputCoordinator { _ in throw TestWriteError() }
  #expect(throws: TestWriteError.self) {
    try output.write(line: "frame", countsFrame: true)
  }
  #expect(output.progress.writtenFrameCount == 0)
  #expect(output.progress.failure != nil)
  #expect(!output.progress.writeInFlight)
}

@Test("header and footer are canonical across caller artifact order")
func replayCanonicalHeaderAndFooter() throws {
  let artifactA = DetectorReplayArtifact(
    role: "source_video", name: "clip.mp4", sha256: String(repeating: "a", count: 64), byteCount: 10
  )
  let artifactB = DetectorReplayArtifact(
    role: "engine", name: "model.plan", sha256: String(repeating: "b", count: 64), byteCount: 20)
  let first = DetectorReplayProvenance(
    fixtureID: "fixture", sourceCommitLabel: "abc123", expectedFrameCount: 1,
    stallTimeoutSeconds: 120, drainTimeoutSeconds: 10,
    artifacts: [artifactA, artifactB],
    runtimeLabels: ["cuda": "12.6", "deepstream": "7.1"]
  )
  let second = DetectorReplayProvenance(
    fixtureID: "fixture", sourceCommitLabel: "abc123", expectedFrameCount: 1,
    stallTimeoutSeconds: 120, drainTimeoutSeconds: 10,
    artifacts: [artifactB, artifactA],
    runtimeLabels: ["deepstream": "7.1", "cuda": "12.6"]
  )
  #expect(try DetectorReplayTraceEncoder.header(first) == DetectorReplayTraceEncoder.header(second))

  var trace = DetectorReplayTraceState(expectedFrameCount: 1)
  _ = try trace.encodeFrame(replayFrame(frameNum: 0, ptsNs: 100))
  let footer = try DetectorReplayTraceEncoder.footer(
    summary: trace.summary(terminalOutcome: .cleanEOS),
    recordsSHA256: String(repeating: "c", count: 64)
  )
  #expect(footer.contains(#""lossless":true"#))
  #expect(footer.contains(#""recordsSHA256":"cccc"#))
}

@Test("streaming artifact hash is stable and records bytes")
func replayArtifactHash() throws {
  let directory = FileManager.default.temporaryDirectory
    .appendingPathComponent("sev-replay-hash-\(UUID().uuidString)")
  try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: false)
  defer { try? FileManager.default.removeItem(at: directory) }
  let file = directory.appendingPathComponent("artifact.bin")
  try Data("abc".utf8).write(to: file)
  let artifact = try DetectorReplayFileIdentity.artifact(role: "test", path: file.path)
  #expect(artifact.byteCount == 3)
  #expect(artifact.sha256 == "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad")
  #expect(try DetectorReplayFileIdentity.matches(artifact, path: file.path))
  try Data("abd".utf8).write(to: file)
  #expect(try !DetectorReplayFileIdentity.matches(artifact, path: file.path))
}

@Test("record hash covers exactly the bytes written before the footer")
func replayRecordHasher() throws {
  var hasher = DetectorReplayRecordHasher()
  let bytes = hasher.append(line: "header") + hasher.append(line: "frame")
  let directory = FileManager.default.temporaryDirectory
    .appendingPathComponent("sev-replay-record-hash-\(UUID().uuidString)")
  try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: false)
  defer { try? FileManager.default.removeItem(at: directory) }
  let file = directory.appendingPathComponent("records.jsonl")
  try bytes.write(to: file)
  let fileHash = try DetectorReplayFileIdentity.sha256(path: file.path)
  #expect(hasher.finalize() == fileHash)
}
