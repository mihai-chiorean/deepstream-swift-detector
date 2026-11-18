#!/bin/sh
# Build the FP16 TensorRT engine for the detector from your own ONNX model,
# inside the JetPack 7.2.1 detector image, on the device that will run it.
#
# TensorRT plans are not portable across TensorRT versions or GPUs, so this
# must run on the target Jetson with this image's TensorRT. It refuses to
# install an engine built for a compute capability other than
# EXPECT_COMPUTE_CAPABILITY (default 8.7, Jetson Orin; set it empty to skip).
#
# Usage (detector stopped, ONNX mounted at /models/model.onnx):
#   docker compose run --rm --no-deps detector /app/build-engine.sh [--force]
#
# Output (in the engine cache, /var/cache/detector):
#   model_fp16.engine        the engine
#   model_fp16.engine.json   provenance
#   engine-build-<UTC>.log   full trtexec logs
set -eu

ONNX=${ONNX_PATH:-/models/model.onnx}
CACHE_DIR=${DETECTOR_CACHE_DIR:-/var/cache/detector}
ENGINE=${DETECTOR_ENGINE_PATH:-$CACHE_DIR/model_fp16.engine}
WORKSPACE_MB=${ENGINE_WORKSPACE_MB:-2048}
EXPECT_CC=${EXPECT_COMPUTE_CAPABILITY-8.7}
TRTEXEC=${TRTEXEC:-/usr/src/tensorrt/bin/trtexec}

force=0
for arg in "$@"; do
    case "$arg" in
        --force) force=1 ;;
        -h|--help) sed -n '2,18p' "$0"; exit 0 ;;
        *) echo "build-engine: unknown argument: $arg" >&2; exit 64 ;;
    esac
done

die() { echo "build-engine: ERROR: $*" >&2; exit 1; }

[ -x "$TRTEXEC" ] || die "trtexec not found at $TRTEXEC"
[ -s "$ONNX" ] || die "ONNX model not found: $ONNX (mount your model there, or set ONNX_PATH)"
mkdir -p "$CACHE_DIR"
[ -w "$CACHE_DIR" ] || die "$CACHE_DIR is not writable (is the detector-cache bind mounted?)"
if [ -e "$ENGINE" ] && [ "$force" -ne 1 ]; then
    die "$ENGINE already exists; pass --force to rebuild it"
fi

stamp=$(date -u +%Y%m%dT%H%M%SZ)
log="$CACHE_DIR/engine-build-$stamp.log"
tmp="$ENGINE.tmp-$stamp"
trap 'rm -f "$tmp"' EXIT HUP INT TERM

trt_version=$(dpkg-query -W -f='${Version}' libnvinfer10 2>/dev/null || echo unknown)
onnx_sha=$(sha256sum "$ONNX" | cut -d' ' -f1)
echo "build-engine: TensorRT $trt_version, ONNX $ONNX ($onnx_sha)"
echo "build-engine: building FP16 engine, workspace ${WORKSPACE_MB}M; log $log"

"$TRTEXEC" \
    --onnx="$ONNX" \
    --fp16 \
    --memPoolSize=workspace:${WORKSPACE_MB}M \
    --saveEngine="$tmp" \
    >"$log" 2>&1 || { tail -n 30 "$log" >&2; die "trtexec build failed (see $log)"; }

cc=$(sed -n 's/.*Compute Capability: *\([0-9.]*\).*/\1/p' "$log" | head -n1)
device=$(sed -n 's/.*Selected Device: *\(.*\)$/\1/p' "$log" | head -n1)
[ -n "$cc" ] || die "could not read the compute capability from the trtexec log"
if [ -n "$EXPECT_CC" ] && [ "$cc" != "$EXPECT_CC" ]; then
    die "engine was built for compute capability $cc ($device), expected $EXPECT_CC; not installing it"
fi
[ -s "$tmp" ] || die "trtexec reported success but wrote no engine"

echo "build-engine: verifying the engine loads and runs ($device, sm $cc)"
"$TRTEXEC" --loadEngine="$tmp" --iterations=20 --warmUp=500 --duration=0 \
    >>"$log" 2>&1 || { tail -n 30 "$log" >&2; die "engine failed to load (see $log)"; }

engine_sha=$(sha256sum "$tmp" | cut -d' ' -f1)
mv -f "$tmp" "$ENGINE"
trap - EXIT HUP INT TERM
cat >"$ENGINE.json" <<JSON
{
  "engine": "$(basename "$ENGINE")",
  "engine_sha256": "$engine_sha",
  "onnx": "$(basename "$ONNX")",
  "onnx_sha256": "$onnx_sha",
  "tensorrt": "$trt_version",
  "device": "$device",
  "compute_capability": "$cc",
  "precision": "fp16",
  "workspace_mb": $WORKSPACE_MB,
  "image": "${DETECTOR_IMAGE_REF:-unknown}",
  "built_utc": "$stamp"
}
JSON
grep -E 'GPU Compute Time|Throughput' "$log" | tail -n 2 || true
echo "build-engine: installed $ENGINE ($engine_sha)"
