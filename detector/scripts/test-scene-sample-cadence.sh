#!/bin/sh
set -eu

detector_dir=$(CDPATH='' cd -- "$(dirname -- "$0")/.." && pwd)
test_binary=$(mktemp "${TMPDIR:-/tmp}/scene-sample-cadence.XXXXXX")
cleanup() {
    rm -f -- "$test_binary"
}
trap cleanup EXIT HUP INT TERM

"${CC:-cc}" \
    -std=c11 -Wall -Wextra -Werror -pedantic \
    -I"$detector_dir/Sources/CGStreamer" \
    "$detector_dir/Sources/CGStreamer/scene_sample_cadence.c" \
    "$detector_dir/Tests/CGStreamer/scene_sample_cadence_test.c" \
    -o "$test_binary"
"$test_binary"
