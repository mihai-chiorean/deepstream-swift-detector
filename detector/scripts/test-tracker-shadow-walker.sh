#!/bin/sh
set -eu

detector_root=$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)
# Usage: scripts/test-tracker-shadow-walker.sh [DeepStream include dir]
sdk_include=${1:-${DS_ROOT:-/opt/nvidia/deepstream/deepstream}/sources/includes}

if [ ! -f "$sdk_include/nvds_tracker_meta.h" ]; then
  echo "DeepStream nvds_tracker_meta.h not found at $sdk_include" >&2
  exit 2
fi

fixture_tmp=$(mktemp -d /tmp/sev-shadow-walker.XXXXXX)
trap 'rm -rf "$fixture_tmp"' EXIT HUP INT TERM

cc -std=c11 -Wall -Wextra -Werror \
  -I "$detector_root/Sources/CGStreamer" \
  -I "$sdk_include" \
  "$detector_root/Sources/CGStreamer/tracker_shadow_walker.c" \
  "$detector_root/Tests/CGStreamerFixtures/TrackerShadowWalkerTests.c" \
  -lm -o "$fixture_tmp/tracker-shadow-walker-tests"

"$fixture_tmp/tracker-shadow-walker-tests"
echo "tracker shadow walker fixtures: PASS"
