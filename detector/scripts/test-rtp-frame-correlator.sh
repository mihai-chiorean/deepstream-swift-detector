#!/bin/sh
set -eu

script_dir=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
project_dir=$(CDPATH= cd -- "$script_dir/.." && pwd)
tmp_dir=$(mktemp -d)
trap 'rm -rf "$tmp_dir"' EXIT HUP INT TERM

cc -std=c11 -Wall -Wextra -Werror \
  -I"$project_dir/Sources/CGStreamer" \
  "$project_dir/Sources/CGStreamer/rtp_frame_correlator.c" \
  "$project_dir/Tests/CGStreamerFixtures/RTPFrameCorrelatorTests.c" \
  -o "$tmp_dir/rtp-frame-correlator-tests"

"$tmp_dir/rtp-frame-correlator-tests"
