#!/usr/bin/env bash
# gpu-multi/build.sh -- build the campaign tree and FAIL LOUDLY, so an arm can never run a stale binary.
#
#   build.sh            # incremental build of llama-cli (the arm's only dependency)
#   build.sh all        # the whole default target set
#
# Why this exists: `cmake --build ... | grep ... | tail -3` returns the status of `tail`, so on 2026-12-04 a
# compile error was reported as success and the next arm silently measured the PREVIOUS binary.
set -euo pipefail

TREE=${TREE:-$HOME/llama.cpp}
BUILD_DIR=${BUILD_DIR:-build-rocm}
TARGET=${1:-llama-cli}
LOG=${BUILD_LOG:-/tmp/build-$TARGET.log}

cd "$TREE"
if ! cmake --build "$BUILD_DIR" --target "$TARGET" -j "${JOBS:-16}" > "$LOG" 2>&1; then
    echo "BUILD FAILED -- $LOG" >&2
    grep -E "error:|Error [0-9]" "$LOG" | head -10 >&2
    exit 1
fi
echo "build ok: $TREE/$BUILD_DIR $TARGET -> $(date -r "$BUILD_DIR/bin/llama-cli" '+%Y-%m-%d %H:%M:%S')"
