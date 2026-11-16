#!/bin/sh
set -eu

repo_dir=$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)
test_bin=$(mktemp "${TMPDIR:-/tmp}/rtp-stream-epoch.XXXXXX")
trap 'rm -f "$test_bin"' EXIT HUP INT TERM

cc \
  -std=c11 \
  -Wall -Wextra -Werror \
  -fsanitize=address,undefined \
  -I "$repo_dir/Sources/CGStreamer" \
  "$repo_dir/Sources/CGStreamer/rtp_stream_epoch.c" \
  "$repo_dir/Tests/CGStreamerFixtures/RTPStreamEpochTests.c" \
  -o "$test_bin"

ASAN_OPTIONS=detect_leaks=1 "$test_bin"
