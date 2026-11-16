#!/bin/sh
set -eu

detector_dir=$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)
test_binary=$(mktemp /tmp/sev-motion-heartbeat.XXXXXX)
trap 'rm -f "$test_binary"' EXIT HUP INT TERM

compiler=${CC:-cc}
if ! command -v "$compiler" >/dev/null 2>&1; then
    compiler=clang
fi

"$compiler" -std=c11 -D_POSIX_C_SOURCE=200809L -Wall -Wextra -Werror \
    -I"$detector_dir/Sources/CGStreamer" \
    $(pkg-config --cflags gstreamer-1.0 gstreamer-app-1.0) \
    "$detector_dir/Tests/CMotionFrameHeartbeatTests/MotionFrameHeartbeatTests.c" \
    "$detector_dir/Sources/CGStreamer/sev_motion_diff.c" \
    "$detector_dir/Sources/CGStreamer/scene_sample_cadence.c" \
    $(pkg-config --libs gstreamer-1.0 gstreamer-app-1.0) \
    -lm \
    -o "$test_binary"

"$test_binary"
