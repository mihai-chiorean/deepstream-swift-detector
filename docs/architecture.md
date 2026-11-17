# Architecture

One camera, four containers on one Jetson Orin, and a division of labour:
NVIDIA's stack handles pixels, Swift handles facts about the pixels, and Go
decides what deserves a notification.

## Services

| Service | Language | Role |
|---------|----------|------|
| go2rtc relay | (third-party) | The only client of the camera's RTSP stream. It re-serves the stream locally, filtered to video only. |
| detector | Swift + C | Decodes, runs inference and tracking, checks scene validity, and publishes one JSON frame per decoded frame over SSE and MQTT. Live delivery is best effort: each SSE client and the MQTT publisher sit behind a bounded buffer that keeps the newest frames and drops older ones when a consumer falls behind. Serves `/healthz` and `/metrics`. |
| mosquitto | (third-party) | MQTT broker for detection frames and retained state topics. |
| notifier | Go | Consumes detection frames, runs dwell and presence state machines, and posts alerts to ntfy. |

The camera accepts only a limited number of RTSP sessions, so the relay is its
single consumer. The detector asks the relay for video only. Requesting the
audio track as well once crashed GStreamer's `rtspsrc` at startup, inside C on
the pad-added path, with no Swift frames in the backtrace. A unit test now
checks that the relay URLs in the checked-in `streams.json` request video only.
A URL supplied at runtime through `RTSP_URL` is not validated, so it must
include `?video` (or otherwise exclude audio) itself.

## The GStreamer graph

The graph is built as a single launch string
([`GStreamerFrameReader.swift`](../detector/Sources/Detector/GStreamerFrameReader.swift)).
It has one RTSP source and one hardware decode, and a `tee` feeds two
branches:

```text
rtspsrc → rtph264depay → h264parse → nvv4l2decoder → tee
  ├─ queue (non-leaky) → nvstreammux (batch 1, 1920×1080, live)
  │     → nvinfer (TensorRT YOLO, custom bbox parser)
  │     → nvtracker (NvDCF) → fakesink
  │        ▲ buffer probe on the tracker's src pad
  └─ queue (leaky) → nvvideoconvert → 320×180 NV12 → appsink
           ▲ new-sample callback (C motion diff)
```

- **Inference branch.** `nvinfer` runs a YOLO26-style end-to-end model, which
  has no NMS. A small C++ parser
  ([`nvdsparsebbox_yolo26.cpp`](../detector/Sources/CNvdsParser/nvdsparsebbox_yolo26.cpp))
  decodes its `[1, 300, 6]` output tensor. The queue is non-leaky because
  detection is the primary product.
- **Motion branch.** The queue is leaky because motion is advisory. The
  `appsink` has `drop=true`, so a slow callback loses frames instead of
  stalling the decoder.

The `nvstreammux → nvinfer → nvtracker` portion is declared once, in
`DeepStreamInferenceChainDescription`, and reused by `DetectorReplay` with a
`filesrc` source. Replay and production therefore run the same chain.

## Threading model

There are two kinds of threads, and the boundary between them is deliberately
narrow.

**GStreamer streaming threads (C).** These are owned by GStreamer. The tracker
pad probe runs on one, and the motion `appsink` callback runs on another. Code
on these threads:

- reads metadata or maps a small system-memory buffer;
- copies what it needs into a flat C struct or an owned Swift value;
- calls `continuation.yield(...)` on an `AsyncStream`, or ticks a
  `Mutex`-guarded watchdog timestamp.

It never awaits, never takes an actor hop, and never blocks on a consumer.
Every stream uses `.bufferingNewest(n)`, so a slow consumer loses old values
and GStreamer never waits on Swift.

**Swift concurrency (the cooperative pool).** Everything else runs here:

| Owner | Kind | State it owns |
|-------|------|---------------|
| `UnifiedPipelineReader` | actor | The `GstElement` pointers, the probe id, the retained `Unmanaged` boxes, and the bus-poll / reconnect loop |
| `SceneValidityChecker` | actor | The zone spec, landmark templates, and displacement and recovery streaks |
| `GlobalChangeGuard` | actor | The lighting-change episode state |
| `DetectionBroadcaster` | actor | SSE client continuations. It encodes each frame once and fans it out |
| `MQTTDetectionsPublisher` | actor | The MQTT connection, reconnect backoff, and the last published retained state |
| `ReconnectGate` | actor | A process-wide rebuild lock. A waiter queued past the timeout is released without the lock at the next `release()` |
| motion guard task | task | `for await event in motionStream`, passing every motion event to `GlobalChangeGuard` |
| main detection loop | task | `for await frame in detectionStream`, the sole consumer of detections |

The C/Swift lifetime rule: `Unmanaged.passRetained` when the pipeline starts.
On teardown, the order is:

1. remove the probe;
2. set the pipeline to `GST_STATE_NULL`, which returns only after the
   streaming threads have drained;
3. `release()` the retained objects.

The streams themselves are created once and survive reconnects, so consumers
never re-subscribe.

All Swift targets build in Swift 6 language mode. The places that opt out of
checking are a few commented `@unchecked Sendable` classes and one
`nonisolated(unsafe)` log counter that the streaming thread increments without
synchronization. The classes are the two stream bridges that a C thread holds,
`Mutex`-guarded helpers such as the frame watchdog, and `ReconnectDebounce`,
which has no lock and relies on its one owning reader not overlapping calls.

## Data flow

1. **Per frame (inference branch).** The probe flattens `NvDsBatchMeta` into
   up to 300 `SEVDetection` structs plus per-component latency. The Swift
   entry converts them to `[Detection]` and yields a `DetectionFrame`. This
   fires even for zero detections, because a frame with no objects is
   information.
2. **Per frame (motion branch).** C updates an EWMA background model, labels
   connected foreground blobs, and calls Swift with the largest blob and the
   foreground pixel count. A Swift task passes each event to `GlobalChangeGuard`,
   which turns a mostly-foreground frame into a two-second "lighting change"
   episode.
3. **Every 300 s (configurable), plus on-demand rechecks.** C hands Swift the
   320×180 luma plane. `SceneValidityChecker` registers the landmarks and
   updates the `valid` / `suspect` / `invalid` snapshot.
4. **Publishing.** For each detection frame the broadcaster encodes one JSON
   object. It contains frame number, timestamps, detections with optional
   `trackId`, `"global_change": true` during a lighting episode, and the
   scene-validity block. The same bytes go to SSE clients
   (`/api/detections/stream`) and to MQTT. Scene validity and the zone-spec
   acknowledgement are also published as retained topics. The detector's
   health topic uses an MQTT last will.
5. **Deciding.** The notifier takes frames from MQTT or SSE and runs dwell
   state machines per zone. It freezes those machines while frames carry
   `global_change`, and it drops zone-based decisions unless scene validity
   is `valid` and the detector acknowledges the exact zone spec the notifier
   loaded (schema, revision and content hash). Alerts go to ntfy.

## Failure handling

| Failure | Detection | Response |
|---------|-----------|----------|
| Transient relay error (for example a brief 404) | GStreamer bus error | Enter a 10 s settle window. If frames resume, cancel the rebuild. Otherwise tear down and rebuild, with a 5 s debounce floor and the shared `ReconnectGate`. |
| Source ended | EOS on the bus | Rebuild immediately. |
| Frames stop with no error ("FPS = 0 wedge") | `FrameLoopWatchdog`: no sample for 30 s after the first sample | `_Exit(99)`. The container restart policy brings it back. |
| CUDA error 700 (context poisoned) | `CUDAWatchdog` matches bus error or warning text | `_Exit(99)` on first sight, because every later frame would be wrong. |
| Camera bumped or moved | `SceneValidityChecker` | Small shift: auto-applied. Larger or sustained shift: `suspect` or `invalid`, and the notifier pauses zone alerts. |
| Lighting flip or headlight sweep | `GlobalChangeGuard` | Frames are flagged `global_change`. The notifier freezes its state machines for the episode and a short cooldown, so a flash cannot reset a dwell or create a phantom. |
| Broker down | MQTT publish fails | Frames are dropped (`bufferingNewest`), the publisher reconnects with capped backoff, and SSE is unaffected. |

Back-to-back pipeline rebuilds on an 8 GB unified-memory Orin can allocate a
second set of inference buffers before the first is reclaimed. This is why
rebuilds are debounced and gated rather than simply retried.

## Build and runtime image

The detector image is built natively on arm64, `FROM` NVIDIA's DeepStream 9.1
image, with the official swift.org toolchain (GPG- and SHA-256-verified),
`--static-swift-stdlib`, and lld. The runtime stage is the same DeepStream
image plus the `Detector` and `DetectorReplay` binaries and the bbox parser.
The TensorRT engine is not part of the image. It is built on the device, inside
the image, from your ONNX model, so the TensorRT that builds it is the
TensorRT that loads it. See
[`detector/Dockerfile.jp721`](../detector/Dockerfile.jp721) and
[`deploy/README.md`](../deploy/README.md).
