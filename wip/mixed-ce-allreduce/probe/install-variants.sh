#!/usr/bin/env bash
# wip/mixed-ce-allreduce/probe/install-variants.sh -- install the per-arch backend libraries the loader
# expects, from the builds this campaign just made.
#
# WHY IT EXISTS: `load_backend()` silently SKIPS a library whose `ggml_backend_score()` is 0, and a stale
# `libggml-hip-<arch>.so` left in a build's `bin/` is therefore invisible until a mixed split "loads but has one
# device" (or none).  That cost an hour at the start of this campaign (README §7.4) and an hour at r454.  Run this
# after EVERY rebuild of either view.
#
# It refuses a library that is not a DL MODULE (no `ggml_backend_init`), which is what a
# `GGML_BACKEND_DL=OFF` reconfigure of the same build dir silently produces -- the other half of that trap.
set -euo pipefail

LLAMA="${LLAMA:-$HOME/llama.cpp}"
LOCAL_BUILD="${LOCAL_BUILD:-$LLAMA/build-dl}"
LOCAL_ARCH="${LOCAL_ARCH:-gfx1201}"
SECOND_BUILD="${SECOND_BUILD:-$LLAMA/build-gfx1036}"
SECOND_ARCH="${SECOND_ARCH:-gfx1036}"

install_one() {
    local src="$1" name="$2"
    if [ ! -f "$src" ]; then
        echo "FAIL: no $src" >&2
        exit 1
    fi
    # NB: not `nm ... | grep -q` -- with `set -o pipefail`, grep -q exiting on the first match SIGPIPEs nm and the
    # pipeline then reports failure, i.e. the check would fail on a library that is perfectly fine.
    local syms
    syms="$(nm -D --defined-only "$src" 2>/dev/null || true)"
    if ! grep -q ' T ggml_backend_init' <<<"$syms"; then
        echo "FAIL: $src is not a GGML_BACKEND_DL module (no ggml_backend_init) -- reconfigure that build dir with" \
             "-DGGML_BACKEND_DL=ON -DGGML_NATIVE=OFF -DGGML_CPU_ALL_VARIANTS=ON" >&2
        exit 1
    fi
    install -m755 "$src" "$LOCAL_BUILD/bin/$name"
    echo "  installed $LOCAL_BUILD/bin/$name  <- $src  ($(du -h "$src" | cut -f1))"
}

# A mixed run's comm is hosted by the library that owns the FIRST device, which on this box is the iGPU's: a
# change to ggml-cuda.cu that is rebuilt in only ONE view therefore leaves the HOST of every mixed arm stale and
# the arm silently graded against the previous build.  `--build` rebuilds both views first (the trap that cost
# this campaign two rebuild cycles).
if [ "${1:-}" = "--build" ]; then
    for d in "$LOCAL_BUILD" "$SECOND_BUILD"; do
        echo "building $d (target ggml-hip) ..."
        ( cd "$LLAMA" && cmake --build "$d" --config Release -j "${JOBS:-12}" --target ggml-hip >/dev/null ) || {
            echo "FAIL: build of $d failed -- NOT installing (a stale library is worse than none)" >&2
            exit 1
        }
    done
fi

echo "installing the per-arch variant libraries:"
install_one "$LOCAL_BUILD/bin/libggml-hip.so"  "libggml-hip-$LOCAL_ARCH.so"
install_one "$SECOND_BUILD/bin/libggml-hip.so" "libggml-hip-$SECOND_ARCH.so"
echo
echo "check (a mixed view must list BOTH architectures):"
HIP_VISIBLE_DEVICES=0,3 "$LOCAL_BUILD/bin/llama-cli" --list-devices 2>&1 | tail -4 || true
