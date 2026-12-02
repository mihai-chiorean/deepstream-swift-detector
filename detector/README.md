# detector

A Swift 6 object detector for NVIDIA Jetson Orin. It runs one DeepStream
GStreamer pipeline per camera and publishes per-frame detections over HTTP
(Server-Sent Events) and, optionally, MQTT.

```
rtspsrc → NVDEC decode → tee ─┬─ nvinfer (TensorRT YOLO26) → nvtracker (NvDCF) → pad probe → Swift
                              └─ 320×180 NV12 luma tap → sev_motion_diff.c → @_cdecl Swift entry points
```

What the Swift side does with those two branches:

- **Detections.** A C shim flattens DeepStream `NvDsBatchMeta` into plain
  structs. Swift turns them into `DetectionFrame`s and fans them out to SSE
  clients and the MQTT publisher (mqtt-nio).
- **Scene validity.** `SceneValidityChecker` registers landmark templates
  (normalized cross-correlation) against the luma tap. It reports whether the
  camera has moved relative to the zone spec.
- **Global-change guard.** `GlobalChangeGuard` flags frame-wide luma changes,
  such as IR-cut flips or lightning, so that downstream consumers can ignore
  those frames.
- **Watchdogs.** A frame-loop watchdog and a CUDA error-700 watchdog exit
  with code 99, and the container's restart policy restarts the process. A
  reconnect gate serializes pipeline rebuilds.
- **Image quality.** An observer classifies the view as good, degraded or
  unusable, using an optional per-camera profile.
- **`DetectorReplay`.** A second executable runs a recorded H.264 MP4 through
  the same nvinfer + nvtracker chain and writes a lossless JSONL trace.

Alerting happens downstream, in the notifier.

## Build

The image targets JetPack 7.2.1 (L4T r39.2.1), DeepStream 9.1, TensorRT 10.16
and CUDA 13.2. It is a multi-stage build on a digest-pinned DeepStream image.
The Swift 6.2.3 toolchain comes from swift.org, checked against a vendored
GPG key and a pinned SHA-256. Both products are linked with
`--static-swift-stdlib` and lld.

Build on an arm64 host from this directory:

```sh
docker buildx build -f Dockerfile.jp721 --platform linux/arm64 \
  -t swift-edge-vision/detector:dev .
```

`--target build` stops after compiling `Detector`, `DetectorReplay` and the
bbox parser (`Sources/CNvdsParser`).

`docker buildx` is a separate plugin, and Ubuntu's `docker.io` package (what
a JetPack 7.2.1 board typically has) does not include it. Without it, build
through Compose instead, which needs no plugin: `cd ../deploy && docker
compose build detector`. The compile step takes about 14 minutes on an Orin
Nano with `--build-arg BUILD_JOBS=2` (the default is 8 jobs).

## Bring your own model

The repository ships no weights.

1. Export a YOLO26-style end-to-end (NMS-free) ONNX model. Its output must be
   `[1, 300, 6]`, laid out as `x1, y1, x2, y2, confidence, class_id` in input
   pixels.
   With Ultralytics: `yolo export model=<weights>.pt format=onnx
   end2end=True`. Without `end2end=True` the export can come out as
   `[1, 84, 8400]`, which the parser rejects.
   [`deploy/README.md`](../deploy/README.md#setup) has the full commands and
   a way to try a stock model without editing the files below.
2. Edit `labels.txt`: one class name per line, in the model's class-id order.
   The order must match the model, or every label will be wrong. Keep
   `covered_motorcycle` at id 0, `uncovered_motorcycle` at id 1 and `person`
   at id 3: the notifier hard-codes those three ids (`notifier/main.go`), so a
   model with a different class order needs a matching notifier change.
3. In `nvinfer_config.txt`, set `num-detected-classes` and `infer-dims` to
   match the model. Adjust the per-class thresholds (`[class-attrs-N]`) to
   suit your classes.
4. Mount the model at `/models/model.onnx`, or point `ONNX_PATH` at another
   path inside the container.
5. Build the TensorRT engine once, on the device, from the `deploy/`
   directory:
   ```sh
   cd ../deploy
   docker compose run --rm --no-deps detector /app/build-engine.sh
   ```
   The engine is written to `/var/cache/detector/model_fp16.engine`, so mount
   `/var/cache/detector` as a volume (the compose file mounts
   `deploy/engine-cache/` there). By default the script accepts only compute
   capability 8.7 (Orin); set `EXPECT_COMPUTE_CAPABILITY` to change that, or
   set it empty to skip the check.

If the engine is missing, the entrypoint exits with code 78 and prints these
steps.

## Configuration

| Variable | Default | Meaning |
|---|---|---|
| `RTSP_URL` | unset | Camera stream. If set, it replaces `streams.json` with one stream named `camera1`. Use a video-only URL: an audio track crashes `rtspsrc` at startup. With go2rtc, append `?video`. |
| `--streams-path` (flag) | `/app/streams.json` | Stream list, used when `RTSP_URL` is unset. The checked-in file points at `rtsp://go2rtc:8554/camera?video`. |
| `ONNX_PATH` | `/models/model.onnx` | Model read by `build-engine.sh`. Set it in the container environment (the compose file does), not in `detector.env`. |
| `SCENE_ZONES_PATH` | `/app/scene-zones/example.json` in the image; compose sets `/data/scene/zones.json` | Zone spec (`swift-edge-vision.zone-spec/v1`). Replace it with your camera's polygons and landmark templates; see [`deploy/README.md`](../deploy/README.md). A missing or invalid file stops the detector at startup. |
| `IMAGE_QUALITY_PROFILE_PATH` | `/data/scene/image-quality.json` | Optional image-quality profile. Without one, quality decisions are inhibited. |
| `DETECTIONS_MQTT` | `0` | Set to `1` to publish each frame to MQTT as well as SSE. |
| `MQTT_BROKER_HOST` / `MQTT_BROKER_PORT` | `127.0.0.1` / `1883` | Broker. |
| `MQTT_TOPIC_PREFIX` | `sev/camera` | Topics are `<prefix>/detections`, `<prefix>/state/...` and so on. |
| `MQTT_CLIENT_ID` | `sev-detector` | Broker session ID. Give each detector instance its own. |
| `TRACKER_VARIANT` | `nvdcf` | `nvdcf` (`tracker_config.yml`) or `nvsort` (`tracker_config_nvsort.yml`). |
| `MOTION_LUMA_THRESHOLD` | `25` | Per-pixel luma delta that counts as motion. |
| `MOTION_MIN_BLOB_AREA` | `5000` | Minimum blob area (source pixels) for a motion event. |
| `MOTION_MAX_EVENTS_PER_SECOND` | `1` | Rate limit on motion events. |
| `MOTION_EWMA_ALPHA` | built-in | Background EWMA weight. |
| `MOTION_DIFF_WATCHDOG_TIMEOUT_SECONDS` | `30` | Restarts the process if the motion branch stalls. |
| `SCENE_VALIDITY_INTERVAL_SECONDS` | `300` | Landmark registration cadence. |
| `IMAGE_QUALITY_INTERVAL_SECONDS` | `15` | Cadence of the luma samples used for image-quality classification. |
| `GLOBAL_CHANGE_THRESHOLD` / `GLOBAL_CHANGE_HOLD_MS` | built-in | Global-change guard tuning. |
| `FRAME_WATCHDOG_TIMEOUT_SECONDS` | built-in | Exits with code 99 if no frames arrive. |
| `TRACKER_EVIDENCE_MODE`, `RAW_RTP_CORRELATION_MODE`, `OVERLAY_IDENTITY_MODE` | off | Observe-only diagnostics. |

Variables read by the `Detector` process can also go in
`/data/detector/detector.env`, which the entrypoint sources (with allexport)
just before it starts the process.

How the engine and model paths fit together: `nvinfer_config.txt` always loads
`/app/model.engine`, a symlink baked into the image that points at
`/var/cache/detector/model_fp16.engine`. `build-engine.sh` writes that file
from `ONNX_PATH`. To use a different model, change `ONNX_PATH` (or replace the
mounted file) and rebuild with `--force`; the engine file name and location
stay fixed. The entrypoint reads `ONNX_PATH` and `DETECTOR_ENGINE_PATH`
before it sources `detector.env`, and `build-engine.sh` never sources it, so
setting those two in `detector.env` has no effect. `DETECTOR_ENGINE_PATH` only
moves where the entrypoint and `build-engine.sh` look and write; `nvinfer` keeps
loading `/app/model.engine`, so leave it at its default.

## Ports and endpoints

The detector listens on port 9090:

- `GET /healthz` (also `/health`, `/readyz`): JSON health, per-stream.
- `GET /metrics`: Prometheus text format.
- `GET /api/detections/stream`: SSE, one JSON object per frame, plus a
  `global_change` flag.
- `GET /api/zones/status`, `GET /api/zones/registration`,
  `POST /api/zones/registration/sample`, `POST /api/zones/reload`: the zone
  spec and scene registration.

## Tests

The Swift Testing suite (`Tests/DetectorTests`) covers `DetectorCore`: the
scene checker, the zone types, the watchdogs and the global-change guard are plain
Swift with no GStreamer dependency. `swift test` still builds every target in
the package, including the `CGStreamer` C shim, so run it inside the
DeepStream build image, with the same include flags as the release build:

```sh
docker buildx build -f Dockerfile.jp721 --platform linux/arm64 \
  --target build --load -t swift-edge-vision/detector-build .
docker run --rm swift-edge-vision/detector-build swift test \
  -Xswiftc -use-ld=lld \
  -Xcc -I/usr/include/gstreamer-1.0 \
  -Xcc -I/usr/include/glib-2.0 \
  -Xcc -I/usr/lib/aarch64-linux-gnu/glib-2.0/include \
  -Xcc -I/opt/nvidia/deepstream/deepstream/sources/includes \
  -Xlinker -L/opt/nvidia/deepstream/deepstream/lib
```

Add `--filter SceneValidity` (or another suite name) to run one suite. The C
units have their own scripts in `scripts/test-*.sh`. Some of those scripts need
the GStreamer or DeepStream headers.

## License

Apache-2.0 (`LICENSE.txt`). `Sources/CNvdsParser` follows NVIDIA's
DeepStream custom-parser interface.
