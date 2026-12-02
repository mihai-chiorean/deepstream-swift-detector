# deepstream-swift-detector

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
[docs/architecture.md](docs/architecture.md) covers the pipeline, threading
model and data flow in more detail.

## What the Swift does

Start with [docs/swift-tour.md](docs/swift-tour.md). It walks through the C
interop, the `@_cdecl` callbacks and their lifetimes, bounded `AsyncStream`s,
actor and `Sendable` boundaries, scene registration and replay.

### What Swift does not do

To be clear about the split: Swift does not decide when to alert. The detector
turns video into per-frame facts it can stand behind: detections, tracks, the
scene-validity state and the lighting-change flag. The
[Go notifier](notifier/) consumes those frames and runs the dwell and presence
state machines that decide what reaches a phone through ntfy. It also pauses
zone-based alerts whenever scene validity is anything other than `valid`.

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

## Requirements

| | Needed | Tested with |
|---|---|---|
| Board | Jetson Orin (compute capability 8.7) | Jetson Orin Nano 8 GB |
| OS | JetPack 7.2.1 (L4T r39.2.1), which is Ubuntu 24.04 | L4T R39.2.1, kernel 6.8.12-tegra |
| Docker | Docker Engine with BuildKit, plus the Compose v2 plugin | Docker 29.1.3, Compose 2.40.3 |
| GPU in containers | NVIDIA Container Toolkit with a CDI spec | 1.19.1, `nvidia-ctk cdi list` shows `nvidia.com/gpu=all` |
| Disk | About 30 GB free where Docker keeps its data | Base image: 6.4 GB to download, 16.6 GB unpacked. The build adds about 7 GB of build cache. |
| Memory | The image build peaked under 1 GB with `BUILD_JOBS=2`. The TensorRT engine build needs more than 1.6 GB free. | See [`deploy/README.md`](deploy/README.md#what-it-costs) |
| Network | Anonymous pulls from `nvcr.io` and Docker Hub, downloads from `download.swift.org` and GitHub | |
| Input | An RTSP camera (H.264), or the sample video for a first run | |
| Model | Your own YOLO26-style end-to-end ONNX. No weights are shipped. | Stock `yolo26n` export, see below |

Older JetPack releases are not supported by this Dockerfile. The April 2026
tag targets JetPack 6.

## Quick start

[`deploy/README.md`](deploy/README.md) is the full walkthrough, with the
expected output of each step. In short:

1. Clone this repository on the Jetson (`sudo apt install git` if it is
   missing) and `cd deploy`.
2. Copy `.env.example` to `.env`. For a real camera, set `RTSP_URL` to its
   stream, for example `rtsp://camera.example:554/stream1`. No camera URL is
   hardcoded anywhere. Without a camera, leave the placeholder and follow
   [Try it without a camera](deploy/README.md#try-it-without-a-camera).
3. Bring your own model. You need a YOLO26-style end-to-end ONNX: one output
   tensor of shape `[1, 300, 6]` (`x1, y1, x2, y2, confidence, class_id`), with
   classes matching [`detector/labels.txt`](detector/labels.txt). With
   Ultralytics that is `yolo export model=<weights>.pt format=onnx
   end2end=True`; the flag matters, see
   [the model step](deploy/README.md#setup). The TensorRT engine is built on
   the device, inside the detector image, with the TensorRT version that will
   load it.
4. Run `docker compose build`, then build the engine once with
   `docker compose run --rm --no-deps detector /app/build-engine.sh`, then
   `docker compose up -d`.

### What you should see

```sh
curl -s localhost:9090/healthz
curl -s localhost:9090/metrics | grep ^deepstream_fps
curl -sN localhost:9090/api/detections/stream
```

- `/healthz` returns JSON with `"status": "ready"` once frames flow and the
  camera view matches the zone file. With the example zone file it says
  `"degraded"`, because the synthetic landmarks cannot match a real scene;
  detections still flow.
- `deepstream_fps{stream="camera1"}` sits near the camera's frame rate.
- The detections stream prints one `data: {...}` line per frame, with a
  `detections` array.

If the detector container shows `Restarting (78)` in `docker compose ps`, the
TensorRT engine has not been built yet; `docker compose logs detector` says so.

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
| [`deploy/`](deploy/) | Docker Compose for the relay, broker, detector and notifier, plus `.env.example` and a no-camera sample overlay |
| [`docs/`](docs/) | [Architecture](docs/architecture.md) and [Swift tour](docs/swift-tour.md) |

## Earlier version

The April 2026 proof of concept (JetPack 6, DeepStream 7.1, cross-compiled
Swift) is tagged [`april-2026`](https://github.com/mihai-chiorean/deepstream-swift-detector/tree/april-2026).

## Getting help

Open an issue at
<https://github.com/mihai-chiorean/deepstream-swift-detector/issues>. Please
include the board, the output of `cat /etc/nv_tegra_release`,
`docker version` and `docker compose version`, the step that failed, and the
relevant log: `docker compose logs detector`, `deploy/engine-cache/detector.log`
or the newest `deploy/engine-cache/engine-build-*.log`. Remove camera URLs and
ntfy topics first.

## License

Apache-2.0. See [LICENSE](LICENSE). Any vendored or NVIDIA-sample-derived
files keep their upstream notices.
