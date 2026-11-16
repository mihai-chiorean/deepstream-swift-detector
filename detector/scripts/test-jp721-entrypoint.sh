#!/bin/sh
# Boundary test for the JetPack 7.2.1 image entrypoint: what Docker observes
# is the exit code and whether the Detector was exec'd at all.
#   - engine missing or empty -> exit 78, Detector never runs, stderr says why
#   - TRACKER_VARIANT=nvdeepsort -> exit 78 (no ReID model in this image)
#   - engine present -> Detector's own exit code reaches Docker
#   - detector.env present -> sourced with allexport before exec
set -eu

script_dir=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
entrypoint=${1:-"$script_dir/../docker/jp721/detector-entrypoint.sh"}

root=$(mktemp -d)
trap 'rm -rf "$root"' EXIT HUP INT TERM
stub="$root/Detector"
ran="$root/ran"
printf '%s\n' '#!/bin/sh' \
    ": > \"$ran\"" \
    'if [ "${EXPECT_ENV_FILE:-0}" = 1 ] && [ "${SEV_TEST_MARKER:-}" != loaded ]; then exit 72; fi' \
    'exit 99' >"$stub"
chmod +x "$stub"

run() {
    rm -f "$ran"
    set +e
    env -u TRACKER_VARIANT \
        DETECTOR_ENV_FILE="$root/detector.env" \
        DETECTOR_ENGINE_PATH="$root/cache/model.engine" \
        DETECTOR_CACHE_DIR="$root/cache" \
        DETECTOR_LOG_DIR="$root/log" \
        DETECTOR_BIN="$stub" \
        "$@" /bin/sh "$entrypoint" 2>"$root/stderr"
    status=$?
    set -e
}

fail() { echo "FAIL: $*" >&2; cat "$root/stderr" >&2; exit 1; }

run env
[ "$status" -eq 78 ] || fail "missing engine: exit $status, expected 78"
[ ! -e "$ran" ] || fail "missing engine: Detector was started"
grep -q "build-engine.sh" "$root/stderr" || fail "missing engine: no build instruction on stderr"

mkdir -p "$root/cache"
: >"$root/cache/model.engine"
run env
[ "$status" -eq 78 ] || fail "empty engine: exit $status, expected 78"
[ ! -e "$ran" ] || fail "empty engine: Detector was started"

printf 'plan' >"$root/cache/model.engine"
run env TRACKER_VARIANT=nvdeepsort
[ "$status" -eq 78 ] || fail "nvdeepsort: exit $status, expected 78"
[ ! -e "$ran" ] || fail "nvdeepsort: Detector was started"

run env
[ "$status" -eq 99 ] || fail "engine present: exit $status, expected Detector's 99"
[ -e "$ran" ] || fail "engine present: Detector did not run"

printf '%s\n' 'SEV_TEST_MARKER=loaded' >"$root/detector.env"
run env EXPECT_ENV_FILE=1
[ "$status" -eq 99 ] || fail "env file: exit $status, expected 99 (env file not exported?)"

echo "jp721 entrypoint contract passed (missing/empty engine, nvdeepsort, exit propagation, env file)"
