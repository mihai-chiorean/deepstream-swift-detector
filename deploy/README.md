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

- A Jetson Orin running **JetPack 7.2.1**.
- **Docker Engine** with the **Compose** plugin.
- The **NVIDIA Container Toolkit** with **CDI** enabled, so that
  `devices: [nvidia.com/gpu=all]` works. Check with `nvidia-ctk cdi list`. It
  should list `nvidia.com/gpu=all`. If it doesn't, generate the spec:
  `sudo nvidia-ctk cdi generate --output=/etc/cdi/nvidia.yaml`.
- A camera with an RTSP stream.
- A YOLO26-style end-to-end ONNX detection model. This repository ships no
  weights.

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

5. **Build the TensorRT engine, once.** TensorRT engines aren't portable
   across GPUs or TensorRT versions, so the engine is built on the device,
   inside the detector image. The result lands in `engine-cache/`. The build
   takes several minutes. The detector won't start without an engine.

   ```sh
   docker compose run --rm --no-deps detector /app/build-engine.sh
   ```

   After you replace the model, add `--force` to rebuild.

6. **Start.**

   ```sh
   docker compose up -d
   ```

## Zones for a real camera

The zone file (`swift-edge-vision.zone-spec/v1`, parsed by
[`SceneZones.swift`](../detector/Sources/DetectorCore/SceneZones.swift)) holds
two things: zone polygons, and calibration landmarks the detector uses to
prove the camera has not moved since the polygons were drawn.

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
