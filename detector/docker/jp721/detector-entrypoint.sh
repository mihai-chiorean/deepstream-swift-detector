#!/bin/sh
# Runtime entrypoint for the JetPack 7.2.1 / DeepStream 9.1 detector image
# (Dockerfile.jp721). It sources the optional /data/detector/detector.env with
# allexport, then execs the Detector so its exit code reaches Docker's
# restart policy.
#
# It refuses to start, with exit code 78 (EX_CONFIG), when the TensorRT engine
# is missing. The engine is never baked into the image: TensorRT plans are
# tied to the exact TensorRT version and GPU, so the engine is built on the
# device inside this image (/app/build-engine.sh) from your ONNX model
# (/models/model.onnx) and cached in /var/cache/detector. nvinfer has no
# onnx-file in nvinfer_config.txt, so it cannot rebuild the engine itself and
# would fail later with an opaque error.
set -eu

ENV_FILE=${DETECTOR_ENV_FILE:-/data/detector/detector.env}
ENGINE=${DETECTOR_ENGINE_PATH:-/var/cache/detector/model_fp16.engine}
ONNX=${ONNX_PATH:-/models/model.onnx}
CACHE_DIR=${DETECTOR_CACHE_DIR:-/var/cache/detector}
LOG_DIR=${DETECTOR_LOG_DIR:-/data/log/detector}
DETECTOR_BIN=${DETECTOR_BIN:-/app/Detector}

# Test for existence before sourcing: POSIX sh exits on a failed `.` even in
# an `|| true` list. Bare KEY= lines need allexport to reach the Detector.
set -a
if [ -f "$ENV_FILE" ]; then
    . "$ENV_FILE"
fi
set +a

if [ ! -s "$ENGINE" ]; then
    if [ ! -s "$ONNX" ]; then
        cat >&2 <<MSG
detector: FATAL: no model. Neither a TensorRT engine ($ENGINE)
detector: nor an ONNX model ($ONNX) was found.
detector: This image ships no weights. Mount your YOLO26-style end-to-end ONNX
detector: (output [1, 300, 6]) at $ONNX, make labels.txt and
detector: nvinfer_config.txt match it, then build the engine once:
detector:   docker compose run --rm --no-deps detector /app/build-engine.sh
detector: Refusing to start without an engine (exit 78).
MSG
        exit 78
    fi
    cat >&2 <<MSG
detector: FATAL: TensorRT engine not found or empty: $ENGINE
detector: The engine is built on this device, inside this image, with the
detector: TensorRT that loads it. Build it once from $ONNX
detector: (about 5-10 minutes on an Orin Nano), then start the detector:
detector:   docker compose run --rm --no-deps detector /app/build-engine.sh
detector: Refusing to start without an engine (exit 78).
MSG
    exit 78
fi

case "${TRACKER_VARIANT:-nvdcf}" in
    nvdeepsort|NVDEEPSORT|NvDeepSORT)
        echo "detector: FATAL: TRACKER_VARIANT=nvdeepsort is not supported in this image (no ReID model is shipped). Use nvdcf or nvsort." >&2
        exit 78
        ;;
esac

mkdir -p "$CACHE_DIR" "$LOG_DIR"
exec "$DETECTOR_BIN" "$@"
