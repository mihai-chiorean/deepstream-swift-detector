# A tour of the Swift code

This page is for readers who know Swift and want to see how it hosts a
DeepStream pipeline. It walks through six excerpts from the detector, in the
order data flows: C metadata, C callbacks, async streams, the scene-validity
math, the concurrency boundaries, and replay. The excerpts are trimmed (`...`
marks an elision) but otherwise copied from the source. Each one links to its
file.

The package is [`detector/Package.swift`](../detector/Package.swift). It has a
compiled C target (`CGStreamer`), a GStreamer-free Swift library
(`DetectorCore`), and two executables (`Detector`, `DetectorReplay`). All Swift
targets use `.swiftLanguageMode(.v6)`.

## 1. A module map, and a C shim that flattens DeepStream metadata

DeepStream describes each frame as linked lists of C structs:
`NvDsBatchMeta → NvDsFrameMeta → NvDsObjectMeta`, chained through GLib
`GList`s. The detector does not wrap that in Swift. A C target exposes plain
headers through a module map
([`module.modulemap`](../detector/Sources/CGStreamer/module.modulemap)):

```c
module CGStreamer [system] {
    header "shim.h"
    header "nvds_shim.h"
    ...
    header "sev_motion_diff.h"
    link "gstreamer-1.0"
    link "gstapp-1.0"
    ...
    link "nvdsgst_meta"
    link "nvds_meta"
    export *
}
```

A short C function walks the lists and writes into a flat struct that Swift
imports as an ordinary value type
([`nvds_shim.c`](../detector/Sources/CGStreamer/nvds_shim.c),
[`nvds_shim.h`](../detector/Sources/CGStreamer/nvds_shim.h)):

```c
// nvds_shim.h: the boundary is positional, so layout drift fails the build.
_Static_assert(sizeof(SEVDetection) == 80, "SEVDetection ABI drift");
_Static_assert(offsetof(SEVDetection, trackerId) == 24, "SEVDetection trackerId offset drift");

// nvds_shim.c
int sev_nvds_flatten(GstBuffer *buf, SEVDetection *out, int maxOut) {
    ...
    NvDsBatchMeta *bm = gst_buffer_get_nvds_batch_meta(buf);
    if (!bm) return 0;
    int count = 0;
    for (NvDsMetaList *fl = bm->frame_meta_list;
         fl != NULL && count < maxOut; fl = fl->next) {
        NvDsFrameMeta *fm = (NvDsFrameMeta *)fl->data;
        if (!fm) continue;
        for (NvDsMetaList *ol = fm->obj_meta_list;
             ol != NULL && count < maxOut; ol = ol->next) {
            NvDsObjectMeta *om = (NvDsObjectMeta *)ol->data;
            if (!om) continue;
            out[count].classId    = om->class_id;
            out[count].confidence = om->confidence;
            out[count].left       = om->rect_params.left;
            ...
            out[count].trackerId  = om->object_id;
            count++;
        }
    }
    return count;
}
```

Swift's C importer handles flat structs of scalars well, and GLib lists,
unions and DeepStream's macros less well. Keeping the walk in C means Swift
sees a `SEVDetection` with `Float` and `UInt64` fields and nothing else. The
function never maps the buffer, so no pixels are touched. The layout is the
contract, so the `_Static_assert`s turn a misplaced field into a build failure
rather than shifted bounding boxes.

## 2. C calls Swift through `@_cdecl`

The motion branch is the reverse direction. An `appsink` delivers 320×180 NV12
frames to C on the GStreamer streaming thread. C does the per-pixel work (an
EWMA background model and connected-component blobs) and then calls *into*
Swift. Every five minutes it also passes the luma plane so the scene check can
run ([`sev_motion_diff.c`](../detector/Sources/CGStreamer/sev_motion_diff.c)):

```c
// sev_motion_diff.c, inside the appsink new-sample callback, buffer still mapped
if (scene_sample.should_sample) {
    sev_scene_luma_entry(
        luma, MOTION_W, MOTION_H, t_sec, sampled_fg_count, MOTION_PIXELS, user_data
    );
}
```

The header declares `sev_scene_luma_entry` as an ordinary C prototype. The
definition is Swift
([`GStreamerFrameReader.swift`](../detector/Sources/Detector/GStreamerFrameReader.swift)):

```swift
@_cdecl("sev_scene_luma_entry")
func sevSceneLumaEntry(
    luma: UnsafePointer<UInt8>?,
    width: Int32,
    height: Int32,
    monotonicSeconds: Double,
    foregroundCount: Int32,
    totalPixels: Int32,
    userData: UnsafeMutableRawPointer?
) {
    guard let luma, let userData, width > 0, height > 0 else { return }
    let ms = Unmanaged<MotionStream>.fromOpaque(userData).takeUnretainedValue()
    ms.ingestSceneLuma(
        luma,
        width: Int(width),
        height: Int(height),
        monotonicSeconds: monotonicSeconds,
        foregroundFraction: totalPixels > 0
            ? Double(foregroundCount) / Double(totalPixels) : 0
    )
}

// MotionStream.ingestSceneLuma, still on the GStreamer thread:
let owned = Array(UnsafeBufferPointer(start: luma, count: count))
```

`userData` is a `MotionStream` that the pipeline actor passed to C with `Unmanaged.passRetained`. The callback uses
`takeUnretainedValue()` because the retain belongs to the pipeline's lifetime,
not to the call. The `luma` pointer is valid only while C holds the buffer
mapped, so the first thing Swift does is copy 57,600 bytes into an owned
`[UInt8]`. From then on it is a normal value. Teardown sets the pipeline to
`GST_STATE_NULL`, which drains the streaming thread, *before* it releases the
retained object, so the callback can never see a freed `MotionStream`. Structs
cross by `const` pointer rather than by value, which keeps the calling
convention unambiguous as fields are added.

## 3. From a pad probe to an `AsyncStream`

The inference branch works the same way through a pad probe on the tracker's
source pad. The pipeline actor installs it with a non-capturing closure, which
Swift converts to a C function pointer. The object behind `userData` turns
callbacks into an `AsyncStream`
([`GStreamerFrameReader.swift`](../detector/Sources/Detector/GStreamerFrameReader.swift)):

```swift
final class DetectionStream: @unchecked Sendable {
    private let continuation: AsyncStream<DetectionFrame>.Continuation
    let stream: AsyncStream<DetectionFrame>
    ...
    init(...) {
        ...
        var cap: AsyncStream<DetectionFrame>.Continuation!
        self.stream = AsyncStream(bufferingPolicy: .bufferingNewest(4)) { cap = $0 }
        self.continuation = cap
    }

    /// Called from the C probe callback on the GStreamer streaming thread.
    func ingest(_ detections: [Detection], ..., frameLatencyNs: UInt64, timing: FrameTiming) {
        watchdog?.recordSample()
        continuation.yield(DetectionFrame(detections: detections, ...))
    }
}

// UnifiedPipelineReader.startPipeline()
let detBox = Unmanaged.passRetained(ds).toOpaque()
let id = sev_install_detection_probe(
    tracker, "src", trackerEvidenceObserve ? 1 : 0, rawRTPCorrelationObserve ? 1 : 0,
    { count, dets, shadowMeta, shadowTracks, frameLatencyNs, cTiming, userData in
        sevDetectionProbeEntry(count: count, dets: dets, ..., userData: userData)
    },
    detBox
)
```

The streaming thread must never wait on Swift concurrency, so the only thing
it does is `yield`. `.bufferingNewest(4)` is a
choice about what to lose: if the consumer falls behind, it skips stale frames,
and GStreamer is never backpressured by Swift. The streams outlive pipeline
rebuilds. A reconnect swaps the GStreamer graph underneath, while the
`for await frame in detectionStream` loop in `Detector.swift` keeps running.
The class is `@unchecked Sendable` because it is shared with a C thread the
compiler cannot see. Its state is a `Sendable` continuation, a `Mutex`, and a
watchdog whose own state is `Mutex`-protected.

## 4. Scene validity: NCC, a parabolic refine, and a similarity fit

[`SceneValidityChecker.swift`](../detector/Sources/DetectorCore/SceneValidityChecker.swift)
checks that the zones still line up with the scene. For each 16×16 landmark
template it scans a window of about ±14 tap pixels, scoring each position by
zero-normalized cross-correlation, then refines the peak:

```swift
private static func parabolicOffset(left: Double, center: Double, right: Double) -> Double {
    let denominator = left - 2 * center + right
    guard abs(denominator) > 1e-9 else { return 0 }
    return min(1, max(-1, 0.5 * (left - right) / denominator))
}

/// Tiny RANSAC for the bounded landmark set. ...
private static func fitRobustSimilarity(
    _ matches: [Match], hypothesisResidualLimit: Double, finalResidualLimit: Double
) -> RobustSimilarity? {
    guard matches.count >= 2 else { return nil }
    var best: RobustSimilarity?
    for first in 0..<(matches.count - 1) {
        for second in (first + 1)..<matches.count {
            guard let hypothesis = fitSimilarity([matches[first], matches[second]]) else { continue }
            ...
            let inliers = matches.filter { match in
                let px = a * match.sourceX - b * match.sourceY + hypothesis.tx
                let py = b * match.sourceX + a * match.sourceY + hypothesis.ty
                return hypot(px - match.matchedX, py - match.matchedY) <= hypothesisResidualLimit
            }
            guard let candidate = trimmedRobustSimilarity(
                inliers, residualLimit: finalResidualLimit
            ) else { continue }
            // keep the candidate with the most inliers, then the smallest residual
            ...
        }
    }
    return best
}
```

Each landmark pair proposes a translation,
rotation and scale. The hypothesis with the most inliers wins, and
`trimmedRobustSimilarity` drops the worst residual until the rest fit within
the limit. With a handful of landmarks the search is exhaustive rather than random. `fitSimilarity` is the
closed-form least-squares fit. It treats points as complex numbers, so
rotation and scale fall out of `atan2` and `hypot`. Fitting one coherent
transform, not per-landmark offsets, keeps a single false match on repeated
texture from passing as a camera move.

Too few confident matches is not treated as evidence of displacement:

```swift
guard confident.count >= c.minConfidentLandmarks else {
    // Low NCC is deliberately an observability failure, not evidence of
    // displacement. Lighting/IR and occlusion therefore cannot latch an
    // invalid-camera diagnosis.
    ...
    return setSuspect(reason: "landmark_evidence_unavailable", ...)
}
```

The thresholds come from the zone spec. In
[`scene-zones/example.json`](../detector/scene-zones/example.json) they are, in
1080p source pixels:

- **Valid.** Under 7 px of shift, 0.35° of rotation and 0.5% of scale. The
  checker maps detections back into reference coordinates itself and reports
  `small_translation_auto_applied`.
- **Suspect.** A shift between 7 and 25 px. It becomes **invalid** if it holds
  for 3 samples.
- **Invalid.** Anything larger, immediately.

Registration runs every five minutes on a 320×180 luma sample. The checker is
a pure-Swift actor with value-type inputs and snapshots and no GStreamer
dependency. (Its tests still run inside the DeepStream build image, because
`swift test` builds the whole package, C shim included.)

## 5. Actor and `Sendable` boundaries

The concurrency design has three layers. The first is a C streaming thread
that only yields. The second is `Sendable` values that cross from it. The third
is actors that own state. The values are plain structs
([`SceneValidityChecker.swift`](../detector/Sources/DetectorCore/SceneValidityChecker.swift)):

```swift
public struct SceneLumaFrame: Sendable, Equatable {
    public let width: Int
    public let height: Int
    public let pixels: [UInt8]
    public let monotonicSeconds: Double
    public let foregroundFraction: Double
    public let foregroundMask: [UInt8]?
    ...
}

public actor SceneValidityChecker {
    private var zones: SceneZones
    private var current: SceneValiditySnapshot
    private var displacementStreak = 0
    ...
    public func evaluate(_ frame: SceneLumaFrame) -> SceneValiditySnapshot { ... }
}
```

The pipeline is owned by `actor UnifiedPipelineReader`, which holds the raw
`GstElement` pointers and the retained `Unmanaged` boxes. The rest of the
program gets a `Sendable` struct that wraps it. In `Detector.swift`, wiring a
stream to its consumer is a few lines
([`Detector.swift`](../detector/Sources/Detector/Detector.swift)):

```swift
let sceneValidityTask = Task {
    for await frame in sceneLumaStream {
        let snapshot = await sceneValidityChecker.evaluate(frame)
        logger.info("Scene registration sample", metadata: [
            "level": "\(snapshot.level.rawValue)",
            "reason": "\(snapshot.reason)",
            ...
        ])
    }
}
```

The motion stream is consumed the same way: one task per stream hands every
`MotionEvent` to `GlobalChangeGuard`, an actor that tracks the lighting-change
episode and logs when it starts and ends. The detection broadcaster and the
image-quality task read `isActive` from the same instance
([`Detector.swift`](../detector/Sources/Detector/Detector.swift)):

```swift
let motionGuardTask = Task {
    for await event in motionStream {
        _ = await globalChangeGuard.evaluate(event)
    }
}
```

Every Swift target compiles in Swift 6 language mode, so the compiler checks
these boundaries except where it is told not to. The two stream bridges are
`@unchecked Sendable` because a C thread holds them. `FrameLoopWatchdog` is
too, and guards its state with a `Mutex` because it is called from both sides.
Two exceptions are not compiler-checked and not lock-protected:
`ReconnectDebounce` is `@unchecked Sendable` although its async methods are
nonisolated, so it is race-free only while its one owning reader awaits each
call before the next; and a log-throttling counter in
`GStreamerFrameReader.swift` is `nonisolated(unsafe)` and is incremented from
the streaming thread without synchronization. Raw pointers never leave the
pipeline actor. Snapshots such as
`SceneValiditySnapshot` are `Sendable` and `Codable`, so the same value feeds
the SSE payload, the MQTT retained state topic and the logs.

## 6. `DetectorReplay`: production inference on recorded footage

Live cameras do not repeat themselves, so changes to the model, tracker
config or metadata path are tested by replay. `DetectorReplay` is a second
executable. It decodes an MP4 through the *same* inference chain description
as production and writes one JSONL record per decoded frame
([`DetectorReplay/main.swift`](../detector/Sources/DetectorReplay/main.swift),
[`DetectorReplayTrace.swift`](../detector/Sources/DetectorCore/DetectorReplayTrace.swift)):

```swift
let source =
  "filesrc location=\"\(quotedInput)\" ! qtdemux ! h264parse ! nvv4l2decoder name=replay_decoder num-extra-surfaces=4"
return try DeepStreamInferenceChainDescription.build(
  sourcePrefix: source,
  muxName: "replay_mux",
  trackerName: "replay_tracker",
  liveSource: false,
  ...
)

// CGStreamer's motion branch (sev_motion_diff.c) calls these Swift entry
// points, which the Detector target defines. The replay pipeline never builds
// the motion branch, so they are unreachable here. ...
// --static-swift-stdlib (the JetPack 7.2.1 image) it keeps that code and the
// link fails without definitions. Trap if one is ever reached: ...
@_cdecl("sev_motion_appsink_entry")
func detectorReplayUnreachableMotionEvent(
  event: UnsafePointer<SEVMotionEvent>?,
  userData: UnsafeMutableRawPointer?
) {
  fatalError("DetectorReplay: motion branch callback reached; replay has no motion branch")
}
```

`DeepStreamInferenceChainDescription` is the
single declaration of the `nvstreammux → nvinfer → nvtracker` branch.
Production builds it with `sourcePrefix: "t."` and `liveSource: true`. Replay
builds it from `filesrc` with `liveSource: false`. Replay results therefore
describe the production chain rather than a lookalike. Replay refuses to
overwrite output, requires an independently established frame count, and
records the SHA-256 of the binary and config files in the trace header. The
`fatalError` stubs exist because with `--static-swift-stdlib` the linker keeps
the unused motion code, which then needs definitions; a trap makes any call
to them visible.
