# swift-edge-vision

A Swift host process for a DeepStream/TensorRT edge-vision pipeline on NVIDIA
Jetson Orin. NVIDIA's stack moves the pixels: hardware decode, TensorRT
inference, the NvDCF tracker. Swift owns the control plane and the product
logic: it builds and supervises the GStreamer graph, turns DeepStream metadata
into typed values, checks that the camera still points where the detection
zones assume it does, and serves the result over HTTP, Server-Sent Events and
MQTT. It runs around the clock on a Jetson Orin Nano 8 GB watching a driveway
camera, built in Swift 6 language mode with the official swift.org toolchain.

This repository is a curated public copy of that system. It contains the Swift
detector, the Go service that decides alerts, and a Docker Compose deployment.
Model weights and some private pieces are not included; see
[Not included](#not-included).

## Architecture

```mermaid
flowchart LR
    cam["IP camera<br/>(RTSP, H.264)"] --> relay["go2rtc relay<br/>(video only)"]
    relay --> src

    subgraph det["detector (one Swift process)"]
        direction TB
        src["rtspsrc → h264parse"] --> dec["nvv4l2decoder<br/>(one NVDEC decode)"]
        dec --> tee{{tee}}
        tee --> mux["nvstreammux"]
        mux --> infer["nvinfer<br/>TensorRT YOLO"]
        infer --> trk["nvtracker<br/>NvDCF"]
        trk --> shim["pad probe → C shim<br/>flattens NvDsBatchMeta"]
        tee --> conv["nvvideoconvert<br/>320×180 NV12 luma tap"]
        conv --> motion["appsink → C motion diff<br/>(EWMA + blobs)"]
        shim --> swift["Swift: AsyncStreams, actors<br/>scene validity · lighting guard<br/>watchdogs · reconnect · HTTP/SSE"]
        motion -- "@_cdecl callbacks" --> swift
    end

    swift -- "detections (MQTT)" --> broker["mosquitto"]
    broker --> notifier["Go notifier<br/>(dwell state machines)"]
    notifier --> ntfy["ntfy push"]
```

In the default configuration, full-resolution frames never leave the NVIDIA
side. On the inference branch Swift only sees metadata. The motion branch hands
Swift a short summary of each frame, plus two kinds of 320×180 luma samples
(57,600 bytes each): one every five minutes for the scene check, and one every
15 seconds for image-quality classification (`IMAGE_QUALITY_INTERVAL_SECONDS`).
An optional shared-memory branch (`SHM_RING_ENABLED=1`, off by default) copies
1920×1080 NV12 frames out of the pipeline for experimental clip capture.
[docs/architecture.md](docs/architecture.md) covers the pipeline, threading
model and data flow in more detail.

## What the Swift does

If you want to read code, start with [docs/swift-tour.md](docs/swift-tour.md).
It walks through six excerpts. In summary:

- **C interop through module maps, no wrapper libraries.** GStreamer and
  DeepStream come in through a compiled C target,
  [`CGStreamer`](detector/Sources/CGStreamer/module.modulemap). A small shim,
  [`nvds_shim.c`](detector/Sources/CGStreamer/nvds_shim.c), walks
  `NvDsBatchMeta → NvDsFrameMeta → NvDsObjectMeta` and copies the fields Swift
  needs into a flat, fixed-layout struct (`SEVDetection`), with
  `_Static_assert`s on its size and offsets. Swift never touches a `GList`.
- **`@_cdecl` callbacks from C into Swift.** The C motion detector
  ([`sev_motion_diff.c`](detector/Sources/CGStreamer/sev_motion_diff.c)) runs on
  the GStreamer streaming thread and calls Swift functions exported with C
  linkage (`sev_motion_appsink_entry`, `sev_scene_luma_entry`, ...), defined in
  [`GStreamerFrameReader.swift`](detector/Sources/Detector/GStreamerFrameReader.swift).
  The Swift object behind the callback crosses as an opaque pointer via
  `Unmanaged`, and teardown order guarantees it outlives the streaming thread.
- **`AsyncStream` and actors.** Each callback copies what it needs into an
  owned `Sendable` value and yields it into an `AsyncStream` with a
  `.bufferingNewest` policy, so a slow consumer drops stale frames instead of
  backpressuring GStreamer. The pipeline itself is owned by an actor
  (`UnifiedPipelineReader`). Fan-out to SSE clients
  ([`DetectionBroadcaster`](detector/Sources/Detector/DetectionBroadcaster.swift))
  and MQTT publishing are actors too.
- **Scene validity by landmark registration.**
  [`SceneValidityChecker`](detector/Sources/DetectorCore/SceneValidityChecker.swift)
  answers one question on a five-minute cadence: do the detection zones still
  line up with the scene? It searches for 16×16 grayscale landmark templates
  within about ±14 pixels of the 320×180 tap, scores them by normalized
  cross-correlation, refines the best position to sub-pixel accuracy with a
  parabolic fit, and fits a similarity transform (translation, rotation,
  scale). The fit is RANSAC-style: every landmark pair proposes a hypothesis,
  the one with the most inliers wins, and the worst residual is trimmed until
  the rest agree. The result is `valid`, `suspect` or `invalid`. Small shifts
  are applied automatically by mapping detections back into the zones'
  reference coordinates. Too few confident landmarks (night IR, a parked car)
  is `suspect`, never `invalid`. It is a pure-Swift actor with value-type
  inputs and snapshots, and has no GStreamer dependency.
- **[`GlobalChangeGuard`](detector/Sources/DetectorCore/GlobalChangeGuard.swift).**
  When most of the luma tap turns foreground at once (an IR-cut flip at dusk, a
  headlight sweep), that is a lighting change, not motion. The guard opens an
  episode and holds it for two seconds after the frame settles, and every
  detection frame published during an episode carries `"global_change": true`.
- **Watchdogs and a reconnect gate.**
  [`FrameLoopWatchdog`](detector/Sources/DetectorCore/FrameLoopWatchdog.swift)
  catches the case where frames stop but nothing errors, and
  [`CUDAWatchdog`](detector/Sources/DetectorCore/CUDAWatchdog.swift) catches a
  poisoned CUDA context. Both exit with a known code so the container restarts.
  [`ReconnectGate`](detector/Sources/DetectorCore/ReconnectGate.swift) and an
  RTSP settle window keep transient relay errors from turning into back-to-back
  pipeline rebuilds, which on an 8 GB unified-memory board can exhaust GPU
  memory.
- **[`DetectorReplay`](detector/Sources/DetectorReplay/main.swift).** A second
  executable that pushes a recorded MP4 through the same
  `nvstreammux → nvinfer → nvtracker → shim` chain as production (the
  pipeline description is built by shared code) and writes one JSONL record
  per decoded frame. Use it to test changes on recorded footage.
- **Serving.** Hummingbird on SwiftNIO serves `/healthz`, Prometheus-style
  `/metrics`, and an SSE detection stream
  ([`HTTPServer.swift`](detector/Sources/Detector/HTTPServer.swift)).
  [mqtt-nio](https://github.com/swift-server-community/mqtt-nio) publishes the
  same frame bytes to MQTT
  ([`MQTTDetectionsPublisher.swift`](detector/Sources/Detector/MQTTDetectionsPublisher.swift)),
  with retained state topics and a last-will message.
- **Swift 6 strict concurrency.** Every Swift target builds in Swift 6 language
  mode. Where the compiler is told to trust the code, the reason is written
  down. That is the case for a handful of `@unchecked Sendable` classes: the
  stream bridges that a C thread holds, plus a few types such as the frame
  watchdog that guard their own state with a lock.

### What Swift does not do

To be clear about the split: Swift does not decide when to alert. The detector
turns video into per-frame facts it can stand behind: detections, tracks, the
scene-validity state and the lighting-change flag. The
[Go notifier](notifier/) consumes those frames and runs the dwell and presence
state machines that decide what reaches a phone through ntfy. It also pauses
zone-based alerts whenever scene validity is anything other than `valid`. The
detector still contains an older Swift trigger engine, but nothing downstream
uses its output.

## Build

The detector builds natively on arm64, inside NVIDIA's DeepStream 9.1 image,
with the official swift.org toolchain. There is no cross-compilation and no
custom Swift SDK. The headers the C shim compiles against are the ones it runs
against. See [`detector/Dockerfile.jp721`](detector/Dockerfile.jp721).

- The build stage is `FROM nvcr.io/nvidia/deepstream:9.1-samples-multiarch`,
  pinned by digest.
- It uses the swift.org Swift 6.2.3 tarball for Ubuntu 24.04 aarch64. The build
  fails unless the GPG signature verifies against the swift.org 6.x release
  key **and** the tarball matches a pinned SHA-256.
- The compile command is
  `swift build -c release --static-swift-stdlib -Xswiftc -use-ld=lld`, plus
  plain `-Xcc -I` / `-Xlinker -L` flags for the GStreamer, GLib and DeepStream
  include and library directories.
- The runtime stage is the same DeepStream image plus the binaries, so no Swift
  runtime is installed.

Build on any arm64 Linux host with Docker and buildx. A Jetson works, and so
does an arm64 server.

The pure-Swift parts (`DetectorCore`, including `SceneValidityChecker`, the
zone types and the watchdogs) have no GStreamer dependency. The Swift Testing
suite only exercises `DetectorCore`, but `swift test` builds every target in
the package, including the C shim, so the tests run inside the DeepStream build
image. See [`detector/README.md`](detector/README.md#tests) for the command.

## Numbers

In April 2026 I compared this Swift host with a Python/pyds host running the
same DeepStream graph on JetPack 6 / DeepStream 7.1: same camera, same TensorRT
engine, same tracker, same pad-probe location, both at about 21 fps. Process
CPU for the Swift host was **about 26.6% of one core**, against **about 52.1%**
for Python. Both figures are 5-minute steady-state means, and two independent
samples reproduced the roughly 1.9x ratio. The gap appears to come from the
metadata path: fixed-size structs through a C shim against pyds walking the
same metadata under the GIL.

That is one workload, one stream and one graph, measured in April. It has not
been re-run on JetPack 7.2.1 / DeepStream 9.1. The full write-up is in
[The hard part of Swift on Jetson was not Swift](https://mihaichiorean.com/blog/hard-part-of-swift-on-jetson/).

## Quick start

See [`deploy/README.md`](deploy/README.md). In short:

1. Use a Jetson Orin on JetPack 7.2.1 with Docker and the NVIDIA container
   toolkit.
2. Copy `deploy/.env.example` to `deploy/.env` and set `RTSP_URL` to your
   camera stream, for example `rtsp://camera.example:554/stream1`. No camera
   URL is hardcoded anywhere.
3. Bring your own model. You need a YOLO26-style end-to-end ONNX: one output
   tensor of shape `[1, 300, 6]` (`x1, y1, x2, y2, confidence, class_id`), with
   classes matching [`detector/labels.txt`](detector/labels.txt). The TensorRT
   engine is built on the device, inside the detector image, with the
   TensorRT version that will load it.
4. Run `cd deploy && docker compose up -d` (or
   `docker compose -f deploy/compose.yaml up -d` from the repository root).
   Then check `/healthz` and the SSE stream on the detector's port.

## Status

- The detector has been in daily use on one camera since early 2026.
- It has run on stock JetPack 7.2.1 (L4T r39.2.1, CUDA 13.2) with DeepStream
  9.1 since 2026-10-18. Moving from DeepStream 7.1 needed one Swift change, a
  hardcoded tracker library path, and the C shim compiled unchanged against the
  new headers.
- The published Dockerfile pins Swift 6.2.3 and uses SwiftPM's defaults.
  Swift 6.4.2 is being evaluated separately. That work replaces `@_cdecl`
  with the official `@c` attribute (SE-0495).
- **Open item from the 6.4.2 experiment.** With SwiftPM's new default build
  system (Swift Build) and this project's build flags (static stdlib, lld, C
  targets compiled against headers inside a vendor image), both binaries
  compiled and linked, but `Detector` crashed at startup. The same code built
  with `--build-system native` worked. The root cause is not yet known. Given
  how unusual this setup is, the fault may be in our flags rather than in
  Swift Build. Until a reduced repro exists this is an observation, not a bug
  report.

Earlier versions ran on a different Jetson OS with a custom Swift SDK. Since
October 2026 the detector runs on stock JetPack.

## Not included

- **Model weights.** Bring your own YOLO26-style end-to-end ONNX matching
  `labels.txt`. The model used in production was trained on private footage of
  a private property.
- **The iPhone app.** It is a SwiftUI client for reviewing alerts, playing
  clips and editing zones. It is not ready to publish yet and will follow later.
- **The clip and recording layer** and the **VLM description service**. Both
  are separate services in the private deployment, with their own hardware and
  privacy assumptions.
- **Real zone polygons and landmark templates.** They describe a real property.
  The zone-spec format is documented by the code in
  [`SceneZones.swift`](detector/Sources/DetectorCore/SceneZones.swift).

## Repository layout

| Path | Contents |
|------|----------|
| [`detector/`](detector/) | Swift package: the `Detector` and `DetectorReplay` executables, the `DetectorCore` library, the `CGStreamer` C shims, the YOLO26 bbox parser, and the image Dockerfile |
| [`notifier/`](notifier/) | Go service that consumes detection frames and decides alerts |
| [`deploy/`](deploy/) | Docker Compose for the relay, broker, detector and notifier, plus `.env.example` |
| [`docs/`](docs/) | [Architecture](docs/architecture.md) and [Swift tour](docs/swift-tour.md) |

## License

Apache-2.0. See [LICENSE](LICENSE). Any vendored or NVIDIA-sample-derived
files keep their upstream notices.
