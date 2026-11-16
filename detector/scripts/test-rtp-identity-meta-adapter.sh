#!/bin/sh
set -eu

detector_root=$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)

fixture_tmp=$(mktemp -d /tmp/sev-rtp-meta-adapter.XXXXXX)
trap 'rm -rf "$fixture_tmp"' EXIT HUP INT TERM

glib_flags=$(pkg-config --cflags --libs glib-2.0)

# shellcheck disable=SC2086
cc -std=c11 -Wall -Wextra -Werror \
  -fsanitize=address,undefined -fno-omit-frame-pointer \
  -I "$detector_root/Tests/CGStreamerFixtures/include" \
  -I "$detector_root/Sources/CGStreamer" \
  "$detector_root/Sources/CGStreamer/rtp_identity_meta_adapter.c" \
  "$detector_root/Tests/CGStreamerFixtures/RTPIdentityMetaAdapterTests.c" \
  $glib_flags \
  -o "$fixture_tmp/rtp-identity-meta-adapter-tests"

ASAN_OPTIONS=detect_leaks=1 "$fixture_tmp/rtp-identity-meta-adapter-tests"
