#!/bin/sh
set -eu

detector_root=$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)
fixture_tmp=$(mktemp -d /tmp/sev-rtp-trace.XXXXXX)
trap 'rm -rf "$fixture_tmp"' EXIT HUP INT TERM

swiftc \
  "$detector_root/Sources/DetectorCore/RawRTPIdentity.swift" \
  "$detector_root/Sources/DetectorCore/RawRTPQualificationTrace.swift" \
  "$detector_root/Tests/DetectorCoreFixtures/RawRTPQualificationTraceFixture.swift" \
  -o "$fixture_tmp/raw-rtp-qualification-trace-tests"

"$fixture_tmp/raw-rtp-qualification-trace-tests"
