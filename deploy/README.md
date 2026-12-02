# deploy

A Docker Compose stack that runs the whole pipeline on one Jetson:

```
camera --RTSP--> go2rtc --RTSP--> detector --MQTT--> mosquitto --MQTT--> notifier --> ntfy
```

| Service | What it does | Port (host, loopback by default) |
|---|---|---|
| `go2rtc` | The only RTSP client of the camera. Restreams it as `rtsp://go2rtc:8554/camera`. | `1984` (UI/API), `8554` (RTSP) |
| `mosquitto` | MQTT broker for detections. Reachable only inside the compose network. | none |
| `detector` | Swift + DeepStream + TensorRT detector, built from `../detector`. | `9090` |
| `notifier` | Go alert state machines, built from `../notifier`. Sends ntfy pushes. | `9093` |

## Prerequisites

- A Jetson Orin running **JetPack 7.2.1** (L4T r39.2.1; check with
  `cat /etc/nv_tegra_release`). Tested on an Orin Nano 8 GB.
- **Docker Engine** with the **Compose** v2 plugin. Tested with Docker 29.1.3
  and Compose 2.40.3 from the Ubuntu 24.04 packages (`docker.io`,
  `docker-compose-v2`). `docker compose build` uses BuildKit; the separate
  `docker buildx` plugin is not needed for the steps on this page.
- **git**, to clone the repository on the Jetson. JetPack does not always
  have it: `sudo apt install git`.
- **About 30 GB of free disk** where Docker stores its data
  (`docker info --format '{{.DockerRootDir}}'`), and internet access to
  `nvcr.io`, Docker Hub, `download.swift.org` and GitHub. No NGC login is
  needed. See [What it costs](#what-it-costs).
- The **NVIDIA Container Toolkit** with **CDI** enabled, so that
  `devices: [nvidia.com/gpu=all]` works. Check with `nvidia-ctk cdi list`. It
  should list `nvidia.com/gpu=all`. If it doesn't, generate the spec:
  `sudo nvidia-ctk cdi generate --output=/etc/cdi/nvidia.yaml`.
- A camera with an RTSP stream (H.264). For a first run without one, see
  [Try it without a camera](#try-it-without-a-camera).
- A YOLO26-style end-to-end ONNX detection model. This repository ships no
  weights. Step 2 below shows how to export one.

The compose file publishes host ports 1984, 8554, 9090 and 9093. If something
on the Jetson already uses one of them (Prometheus also defaults to 9090), set
`GO2RTC_API_PORT`, `GO2RTC_RTSP_PORT`, `DETECTOR_PORT` or `NOTIFIER_PORT` in
`.env` and use that port in the `curl` commands below.

## Setup

All commands run from this directory (`deploy/`).

1. **Configure.**

   ```sh
   cp .env.example .env
   ```

   Set `RTSP_URL` to your camera's URL. Set `NTFY_TOPIC` to a long random
   topic name, and subscribe to that topic in the ntfy app.

2. **Model.** Put your ONNX export at `models/model.onnx` (or wherever
   `MODELS_DIR` points). The detector sees it at `/models/model.onnx`.

   The model must have a single output of shape `[1, 300, 6]`. With
   [Ultralytics](https://docs.ultralytics.com/) (its code and pretrained
   weights are AGPL-3.0; check that this suits your use), export on any
   machine with Python:

   ```sh
   pip install ultralytics onnx onnxslim
   yolo export model=yolo26n.pt format=onnx imgsz=640 end2end=True
   ```

   Keep `end2end=True`. Without it, Ultralytics 8.4 exported the same weights
   with a `[1, 84, 8400]` output, which the detector's parser rejects. The
   export prints the output shape; you can also check the file:

   ```sh
   python3 -c "import onnx; m = onnx.load('yolo26n.onnx'); print([[d.dim_value for d in o.type.tensor_type.shape.dim] for o in m.graph.output])"
   # [[1, 300, 6]]
   ```

   The label file and the `nvinfer` settings are copied into the detector
   image when it is built, so make them match your model **before step 4**:
   edit [`../detector/labels.txt`](../detector/labels.txt) (class names in
   class-id order) and, in
   [`../detector/nvinfer_config.txt`](../detector/nvinfer_config.txt),
   `num-detected-classes` and `infer-dims` (`3;640;640` for the export above;
   the file ships with `3;1280;1280`). Rebuild the image after changing them.
   The notifier's alert rules expect the class ids of the shipped label set;
   see [`../detector/README.md`](../detector/README.md#bring-your-own-model).

3. **Zones.** The detector and the notifier read the same zone file,
   `data/scene/zones.json`. Start from the example:

   ```sh
   mkdir -p data/scene
   cp ../detector/scene-zones/example.json data/scene/zones.json
   ```

   The example's polygons and landmark templates are synthetic. The stack
   starts with them, but on a real camera the landmarks never match, scene
   validity stays `suspect`, and the notifier keeps zone-based (spatial)
   alerts paused. Set the file up for your camera as described in
   [Zones for a real camera](#zones-for-a-real-camera) before you rely on
   alerts.

4. **Build the images.**

   ```sh
   docker compose build
   ```

   The first build downloads NVIDIA's DeepStream image (6.4 GB compressed)
   and the Swift toolchain, then compiles about 900 units. On an Orin Nano
   the compile step alone took 14 minutes with two jobs. The Dockerfile
   defaults to eight parallel jobs; if the board runs short of memory, use
   `docker compose build --build-arg BUILD_JOBS=2`. It ends with:

   ```
    notifier  Built
    detector  Built
   ```

   `docker images` then lists `swift-edge-vision/detector:local` (16.6 GB,
   nearly all of it the DeepStream base) and
   `swift-edge-vision/notifier:local` (about 200 MB).

5. **Build the TensorRT engine, once.** TensorRT engines aren't portable
   across GPUs or TensorRT versions, so the engine is built on the device,
   inside the detector image. The result lands in `engine-cache/`. The build
   takes several minutes. The detector won't start without an engine.

   ```sh
   docker compose run --rm --no-deps detector /app/build-engine.sh
   ```

   It prints two lines straight away and then stays quiet while TensorRT
   works. Allow ten minutes or more for a nano-sized model at 640×640, and
   longer at 1280×1280:

   ```
   build-engine: TensorRT 10.16.1.11-1+cuda13.2, ONNX /models/model.onnx (<sha256>)
   build-engine: building FP16 engine, workspace 2048M; log /var/cache/detector/engine-build-<UTC>.log
   ```

   Follow the progress with `tail -f engine-cache/engine-build-*.log`. On
   success the last line is `build-engine: installed
   /var/cache/detector/model_fp16.engine (<sha256>)` and
   `engine-cache/model_fp16.engine` exists.

   The engine build is the most memory-hungry step. On an 8 GB board, stop
   other GPU and memory-heavy workloads first: with about 2 GB free it used
   more than 1.6 GB before it had finished. If the build is killed, delete
   the leftover `engine-cache/model_fp16.engine.tmp-*` file.

   After you replace the model, add `--force` to rebuild.

6. **Start.**

   ```sh
   docker compose up -d
   docker compose ps
   ```

   All four services should be `Up`. A detector that shows
   `Restarting (78)` has no engine: run step 5, and read
   `docker compose logs detector` for the reason. Then check the detector:

   ```sh
   curl -s localhost:9090/healthz
   curl -s localhost:9090/metrics | grep ^deepstream_fps
   curl -sN localhost:9090/api/detections/stream
   ```

   `/healthz` reports `"status": "degraded"` with the example zone file and
   `"ready"` once the zone file matches your camera. `deepstream_fps` should
   sit near the camera's frame rate, and the detections stream prints one
   `data: {...}` JSON line per frame. The notifier logs `mqtt_connected` at
   startup, and `ntfy_disabled` if `NTFY_TOPIC` is empty.

## Try it without a camera

You can run the detector on a looping video file before you point it at a
camera. The DeepStream image the detector is built on already contains
NVIDIA's sample clips, and `compose.sample.yaml` makes the relay serve one of
them in place of a camera. This path uses a stock YOLO26n COCO model, so it
needs no changes to `labels.txt` or `nvinfer_config.txt`: the overlay mounts
[`sample/labels.txt`](sample/labels.txt) and
[`sample/nvinfer_config.txt`](sample/nvinfer_config.txt) (80 classes,
640×640) over the ones in the image.

1. Do steps 1, 3 and 4 above. In `.env`, leave `RTSP_URL` at its placeholder.
2. Export the stock model as shown in step 2 and copy it to
   `models/model.onnx`. Skip the edits to `labels.txt` and
   `nvinfer_config.txt`.
3. Copy a sample clip (1080p H.264, 48 seconds) out of the detector image:

   ```sh
   docker compose run --rm --no-deps detector \
     cp /opt/nvidia/deepstream/deepstream/samples/streams/sample_1080p_h264.mp4 /data/sample.mp4
   ```

   It lands in `data/sample.mp4`. Any H.264 MP4 of your own works too.
4. Build the engine (step 5 above), then start everything except the
   notifier:

   ```sh
   docker compose -f compose.yaml -f compose.sample.yaml up -d go2rtc mosquitto detector
   ```

5. Check the relay first, then the detector as in step 6:

   ```sh
   curl -s localhost:1984/api/streams
   # {"camera":{"producers":[{"url":"ffmpeg:/media/sample.mp4#video=copy"}],"consumers":null}}
   ```

   Once the detector connects, `consumers` is no longer `null`. The clip shows
   road traffic, so the detections are mostly `car` and `person`. `/healthz`
   stays `"degraded"`: the example zone file's landmarks are synthetic.

The notifier is left out because its rules are written for the class ids of
the shipped label set (`covered_motorcycle` 0, `uncovered_motorcycle` 1,
`person` 3). COCO numbers its classes differently (`person` is 0), so its
alerts would be meaningless on this model.

To stop: `docker compose -f compose.yaml -f compose.sample.yaml down`.

## What it costs

Measured on a Jetson Orin Nano 8 GB (JetPack 7.2.1, NVMe storage) that was
running another GPU workload at the same time:

| Step | Time | Disk | Memory |
|---|---|---|---|
| Pull the DeepStream base image | depends on your connection | 6.4 GB download, 16.6 GB unpacked | |
| `docker compose build` (detector, `BUILD_JOBS=2`) | 17.5 min, of which 14 min is `swift build` | about 4.5 GB while building, about 7 GB of build cache afterwards | under 1 GB |
| `docker compose build` (notifier) | under 1 min | 200 MB image | |
| Engine build (YOLO26n, 640×640, FP16) | more than 6 min (stopped before it finished, to protect the other workload) | | more than 1.6 GB |
| Relay, broker and notifier at idle | | | about 35 MB together |

`docker builder prune` frees the build cache once the images are built.

## Zones for a real camera

The zone file (`swift-edge-vision.zone-spec/v1`, parsed by
[`SceneZones.swift`](../detector/Sources/DetectorCore/SceneZones.swift)) holds
two things: zone polygons, and calibration landmarks the detector uses to
prove the camera has not moved since the polygons were drawn.

The steps below need `ffmpeg`, `python3`, `curl` and `jq` on the machine where
you run them. A stock JetPack install may lack `ffmpeg`:
`sudo apt install ffmpeg jq`.

1. **Grab a reference frame** from the relay, at the camera's full
   resolution (the `frame_size` in the file, 1920×1080 in the example):

   ```sh
   ffmpeg -rtsp_transport tcp -i 'rtsp://127.0.0.1:8554/camera?video' \
     -frames:v 1 reference.png
   ```

2. **Draw the polygons** on that frame, in its pixel coordinates, and put them
   under `zones`. The notifier needs `motorcycle_zone` and
   `motorcycle_buffer_zone`. A detection's zone is decided by its footpoint
   (bottom-centre of the box).

3. **Capture landmark templates.** The detector matches landmarks on a
   320×180 luma (grayscale) tap of the stream (`calibration.tap_size`). It
   does not export that tap, so approximate it from the reference frame:

   ```sh
   ffmpeg -i reference.png -vf scale=320:180,format=gray -f rawvideo tap.gray
   ```

   Pick at least three (up to 16) static, textured points spread across the
   frame: corners of fixed structures, not foliage, sky or places where cars
   park. For each, cut a 16×16 patch out of `tap.gray` and record its SHA-256:

   ```python
   import base64, hashlib, json
   TAP_W, TAP_H, FRAME_W, FRAME_H, SIZE = 320, 180, 1920, 1080, 16
   tap = open("tap.gray", "rb").read()

   def landmark(name, px, py):           # px, py: integer frame pixels
       cx, cy = px * TAP_W / FRAME_W, py * TAP_H / FRAME_H
       left, top = round(cx - SIZE / 2), round(cy - SIZE / 2)
       patch = bytes(tap[(top + r) * TAP_W + left + c]
                     for r in range(SIZE) for c in range(SIZE))
       return {"name": name, "px": [px, py],
               "template_size": [SIZE, SIZE],
               "template_anchor": [cx - left, cy - top],
               "template_gray_b64": base64.b64encode(patch).decode(),
               "template_sha256": hashlib.sha256(patch).hexdigest(),
               "ncc_min": 0.55, "search_radius_px": 84}

   print(json.dumps([landmark("landmark_a", 480, 240)], indent=2))
   ```

   Put the results in `calibration_landmarks`. Set
   `calibration.min_confident_landmarks` (at least 3, at most the number of
   landmarks), and set `calibration.reference_image_sha256` to
   `sha256sum reference.png` as a record of which frame you used. The
   detector checks each template's bytes against its SHA-256 and rejects
   flat (zero-variance) patches.

4. **Raise `revision`** whenever you change the file; a change without a
   higher revision is rejected. Then reload both services
   (`curl -X POST localhost:9090/api/zones/reload` and
   `curl -X POST localhost:9093/api/zones/reload`) or restart them.

5. **Check the result.** Force a registration sample, then read the state:

   ```sh
   curl -s -X POST localhost:9090/api/zones/registration/sample
   curl -s localhost:9090/healthz | jq .scene_validity
   curl -s localhost:9090/api/zones/registration   # per-landmark scores
   curl -s localhost:9093/api/zones/status         # the notifier's gate
   ```

   `scene_validity.level` should be `valid`. If it is `suspect` with
   `landmark_evidence_unavailable`, too few landmarks scored above `ncc_min`:
   check the per-landmark scores and recapture or replace the weak ones. The
   ffmpeg scaling is not identical to the detector's `nvvideoconvert`, which
   normalised cross-correlation mostly tolerates, but a low score is a reason
   to try a more distinctive point.

There is no escape hatch. A zone file with fewer than three landmarks, or a
`min_confident_landmarks` below 3, fails validation, and the detector refuses
to start with an invalid or missing zone file. The notifier fails closed: it
pauses zone-based alerts for any frame whose `scene_validity` is missing, is
not `valid`, or acknowledges a different zone file than the one the notifier
loaded, and it sends a camera-scene notification when such a pause starts.
While validity is not `valid`, `/healthz` also reports `"status": "degraded"`.

## Where to look

| What | How |
|---|---|
| Detector health | `curl -s localhost:9090/healthz` |
| Detector metrics (`deepstream_fps` should sit near the camera frame rate) | `curl -s localhost:9090/metrics` |
| Live detections | `curl -sN localhost:9090/api/detections/stream` |
| Relay status and preview | `http://localhost:1984/`. Under `/api/streams`, the `camera` producer's byte counters should keep advancing. |
| Notifier metrics | `curl -s localhost:9093/metrics` |
| Recent alerts | `curl -s 'localhost:9093/api/events/history?limit=10'` |
| Why the detector restarts | `docker compose ps` shows `Restarting (78)` for a configuration error (no engine, no model) and `Restarting (99)` after a watchdog exit. `docker compose logs detector` has the entrypoint's message. |
| Detector logs | The detector redirects its stdout and stderr to `/var/cache/detector/detector.log`, which is `engine-cache/detector.log` on the host: `tail -f engine-cache/detector.log`, or `docker compose exec detector tail -f /var/cache/detector/detector.log`. `docker compose logs detector` only shows the entrypoint's messages from before the process starts, such as a missing engine. |
| Notifier logs | `docker compose logs -f notifier` |

To reach these ports from another machine, set `PUBLISH_ADDR=0.0.0.0` in
`.env`. None of them has authentication, so do this only on a network you
trust.

## Notes

- The detector reads `rtsp://go2rtc:8554/camera?video`. The `?video` is
  deliberate. Without it, go2rtc also offers the camera's audio track, and an
  audio track crashes GStreamer's `rtspsrc` at pipeline startup.
- Only the `go2rtc` service receives your `RTSP_URL`. The detector's
  `RTSP_URL` is fixed to the relay in `compose.yaml`.
- The detector is capped at 5 GiB of memory plus 5 GiB of swap, with
  `oom_score_adj: 300`. The positive score makes the kernel more likely to
  pick the detector if the board runs out of memory, so the largest,
  restartable container goes before host processes. The other services have
  small memory caps.
- Alert logic, rules, and notifier settings are documented in
  [`../notifier/README.md`](../notifier/README.md).
