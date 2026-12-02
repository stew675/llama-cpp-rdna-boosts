#!/usr/bin/env bash
# Arch-variant backend gate (r401): one backend library per arch, and only the ones a machine needs opened.
#
# WHY THIS EXISTS
#   A fat multi-arch HIP backend library cannot link past ~2 GiB: x86-64 has no 64-bit TLS relocation, so
#   `.got` must be reachable from every TLS-referencing instruction, and the ARCH COUNT is what pushes it
#   out (`INVARIANTS.md` r401: 757 MB per 2 arches; the 8-arch link died on `R_X86_64_GOTTPOFF ... references
#   'ggml_cuda_fa_had'`).  The delivery therefore ships ONE backend library per arch
#   (`libggml-hip-gfx1201.so`, ...).  Each library records the arch list it was compiled for
#   (`GGML_CUDA_DEVICE_ARCHES`, derived from `CMAKE_HIP_ARCHITECTURES`), filters the DEVICE TABLE in
#   `ggml_cuda_init()` so its whole index space holds only served devices, and reports how many it can serve
#   through `ggml_backend_score()`.  `libggml-hip-arch.so` -- HIP's runtime API only, no kernels, so it
#   registers no fat binary -- tells the loader which architectures are visible, and
#   `ggml_backend_load_all_variants()` opens ONLY `libggml-hip-<arch>.so` for those.
#
#   That last part is not an optimisation.  Opening a HIP backend library registers device code and closing
#   one unregisters it (the reason upstream's registry refuses to unload a live backend), and "probe each
#   candidate's score, keep the best" was measured to break the surviving library's launches with
#   `ROCm error: invalid device function` once three candidates were opened-and-closed (`INVARIANTS.md`
#   r401).  Selecting by probe never opens what it does not need.
#
#   Three things can silently break that, and this is the only instrument for all three:
#     1. the arch filter stops filtering -> a foreign library exposes the local GPU, and the first kernel
#        launch aborts with `ROCm error: invalid kernel file` (issue #158/#404's class, moved to load time);
#     2. the loader regresses to "load only the best one" -> a mixed box silently loses every GPU but one;
#     3. the filter filters too much -> the local GPU disappears and the process runs on the CPU (slow, and
#        a TEXT oracle alone cannot see it -- which is why every arm also counts the devices).
#
# ARMS
#   arm 1 `match-only`    only the local arch's library:            exactly 1 ROCm device, text hash H
#   arm 2 `mixed`         local + a FOREIGN arch's library:         still 1 device and text hash H
#   arm 2c `census`       the loader's "arch probe: visible ... -> opening ..." line, when the log carries it
#   arm 3 `foreign-only`  NON-VACUITY: only the foreign library:    0 ROCm devices.  This is the arm that
#                         proves the arch filter is what excludes in arms 1-2, not something else
#   arm 4 `plain`         no variants, the plain `libggml-hip.so`:  1 device and text hash H (upstream's
#                         fallback path, i.e. a normal source build, is untouched)
#   arm 5 `union`         needs TWO supported GPU architectures in one box; SKIPPED (never PASSed) without one
#
# USAGE
#   ./scripts/gate-arch-variants.sh [--build DIR] [--foreign-lib PATH] [--foreign-arch ARCH]
#                                  [--model FILE] [--devices N] [--gpu N] [--keep]
#     --build DIR       a GGML_BACKEND_DL=ON build tree (default ~/llama.cpp/build-dl).  The local arch is
#                       read from the build's own compile line, never assumed.
#     --foreign-lib     a `libggml-hip*.so` built for a DIFFERENT arch (default: the first of
#                       ~/llama.cpp/build-gfx1100/bin/libggml-hip.so*).  Build one with:
#                         BUILD_DIR=build-gfx1100 EXTRA_CMAKE_FLAGS='-DGPU_TARGETS=gfx1100 -DAMDGPU_TARGETS=gfx1100' \
#                           ~/bin/build-llama-rocm
#     --foreign-arch    that library's arch (default: from its file name, else gfx1100)
#     --model FILE      model for the text arms (default: $MODEL, else the 4B Q8_0 under /llm/models)
#     --devices N       devices the local arm expects (default 1); the gate pins HIP_VISIBLE_DEVICES
#     --gpu N           which HIP device ordinal to pin (default 0)
#     --keep            keep the scratch directory and its logs
#
# NOTE ON arm 2c.  ggml's INFO is emitted by `ggml_backend_load_all()` during parameter parsing, before
# llama-cli attaches its ggml log callback, so the line is often absent from a llama-cli log and always
# absent from `--list-devices`.  The gate therefore treats it as a bonus (SKIP, never PASS) -- the device
# counts and the text hashes are the load-bearing checks, and arm 3 is the non-vacuity one.
#
# Exit: 0 = every arm passed (a SKIPped union arm does not fail), 1 = an arm failed, 2 = prerequisite.
set -uo pipefail

REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
BUILD="$HOME/llama.cpp/build-dl"
FOREIGN_LIB=""
FOREIGN_ARCH=""
MODEL="${MODEL:-}"
DEVICES=1
GPU=0
KEEP=0
FAILED=0

usage() { sed -n '2,/^set -uo pipefail$/p' "$0" | sed '$d' | sed 's/^# \{0,1\}//'; }
die()  { echo "gate-arch-variants: $*" >&2; exit 2; }
fail() { echo "  FAIL $*" >&2; FAILED=1; }

while [ $# -gt 0 ]; do
    case "$1" in
        --build)        BUILD="$2"; shift 2 ;;
        --foreign-lib)  FOREIGN_LIB="$2"; shift 2 ;;
        --foreign-arch) FOREIGN_ARCH="$2"; shift 2 ;;
        --model)        MODEL="$2"; shift 2 ;;
        --devices)      DEVICES="$2"; shift 2 ;;
        --gpu)          GPU="$2"; shift 2 ;;
        --keep)         KEEP=1; shift ;;
        -h|--help)      usage; exit 0 ;;
        *) die "unknown argument: $1 (try --help)" ;;
    esac
done

[ -d "$BUILD" ] || die "no build tree at $BUILD (--build)"
FLAGS="$BUILD/ggml/src/ggml-hip/CMakeFiles/ggml-hip.dir/flags.make"
[ -f "$FLAGS" ] || die "no $FLAGS -- $BUILD did not build the ggml-hip target"
grep -q '^GGML_BACKEND_DL:BOOL=ON' "$BUILD/CMakeCache.txt" 2>/dev/null \
    || die "$BUILD is not a GGML_BACKEND_DL=ON build (that is the configuration the images ship)"

# the local arch, straight out of the compile line
LOCAL_ARCH="$(sed -n 's/.*-DGGML_CUDA_DEVICE_ARCHES=\\"\{0,1\}\([a-z0-9;,_]*\).*/\1/p' "$FLAGS" | head -1 | cut -d, -f1)"
[ -n "$LOCAL_ARCH" ] || die "this build carries no GGML_CUDA_DEVICE_ARCHES define (it is set from CMAKE_HIP_ARCHITECTURES)"
case "$LOCAL_ARCH" in gfx*) ;; *) die "unexpected arch '$LOCAL_ARCH' in $FLAGS" ;; esac

BIN="$BUILD/bin"
[ -x "$BIN/llama-cli" ] || die "no llama-cli in $BIN"
if [ -f "$BIN/libggml-hip-$LOCAL_ARCH.so" ]; then
    LOCAL_LIB="$BIN/libggml-hip-$LOCAL_ARCH.so"
elif [ -f "$BIN/libggml-hip.so" ]; then
    LOCAL_LIB="$BIN/libggml-hip.so"      # a DL build names it plainly
else
    die "no libggml-hip.so and no libggml-hip-$LOCAL_ARCH.so in $BIN"
fi

[ -n "$FOREIGN_LIB" ] || FOREIGN_LIB="$(ls -1 "$HOME"/llama.cpp/build-gfx1100/bin/libggml-hip.so* 2>/dev/null | head -1)"
[ -f "$FOREIGN_LIB" ] || die "no foreign-arch backend library (--foreign-lib); see this file's header for the one-liner that builds one"
if [ -z "$FOREIGN_ARCH" ]; then
    FOREIGN_ARCH="$(basename "$FOREIGN_LIB" | grep -oE 'gfx[0-9]+' | head -1)"
    FOREIGN_ARCH="${FOREIGN_ARCH:-gfx1100}"
fi
[ "$FOREIGN_ARCH" != "$LOCAL_ARCH" ] || die "foreign arch $FOREIGN_ARCH == local arch $LOCAL_ARCH: pass a library built for ANOTHER arch"

if [ -z "$MODEL" ]; then
    for c in /llm/models/Qwen3.5/4B/Q8_0/Qwen3.5-4B-Q8_0.gguf; do
        [ -f "$c" ] && MODEL="$c" && break
    done
fi
[ -n "$MODEL" ] && [ -f "$MODEL" ] || die "no model (--model FILE, or MODEL=...); default looked for the 4B Q8_0 under /llm/models"

# the scratch view must live on the build's filesystem so the binaries can be HARDLINKED: the loader resolves
# `get_executable_path()` through /proc/self/exe, so a SYMLINKED llama-cli keeps searching the real build dir
# and every arm would grade that directory instead of the arm's own view (found the hard way -- arm 3 passed
# vacuously).  A hardlink is a real file at $WORK with the same inode, so /proc/self/exe lands in $WORK.
WORKROOT="${WORKROOT:-$HOME/.cache/rdna-boosts}"
mkdir -p "$WORKROOT" || die "cannot create $WORKROOT"
WORK="$(mktemp -d "$WORKROOT/gate-arch-variants.XXXXXX")" || die "mktemp failed"
cleanup() {
    if [ "$KEEP" -eq 1 ] || [ "$FAILED" -ne 0 ]; then
        echo "  logs kept in $WORK"
    else
        rm -rf "$WORK"
    fi
}
trap cleanup EXIT

# a scratch view of the build's binaries: everything except the hip backend library, which each arm places
for f in "$BIN"/*; do
    case "$(basename "$f")" in libggml-hip*) continue ;; esac
    ln "$f" "$WORK/$(basename "$f")" 2>/dev/null || cp -P "$f" "$WORK/$(basename "$f")"
done

devices() { # $1 = log file; how many ROCm devices llama-cli enumerates
    grep -cE '^[[:space:]]*ROCm[0-9]+:' "$1"
}
enumerate() { # $1 = log file
    HIP_VISIBLE_DEVICES="$GPU" timeout 600 "$WORK/llama-cli" --list-devices > "$1" 2>&1
}
generate() { # $1 = log file
    HIP_VISIBLE_DEVICES="$GPU" timeout 600 "$WORK/llama-cli" \
        -m "$MODEL" -ngl 99 -c 2048 -p "The capital of France is" -n 8 \
        --seed 42 --temp 0 --no-display-prompt --single-turn > "$1" 2>&1
}
text_hash() { python3 "$REPO_DIR/scripts/extract-generated.py" "$1" | sha256sum | cut -c1-12; }
place() { # $1 = local | foreign | plain   [$2 = mixed -> also place the foreign library]
    rm -f "$WORK"/libggml-hip*
    case "$1" in
        local)   cp -P "$LOCAL_LIB"   "$WORK/libggml-hip-$LOCAL_ARCH.so" ;;
        foreign) cp -P "$FOREIGN_LIB" "$WORK/libggml-hip-$FOREIGN_ARCH.so" ;;
        plain)   cp -P "$LOCAL_LIB"   "$WORK/libggml-hip.so" ;;
    esac
    [ "${2:-}" = mixed ] && cp -P "$FOREIGN_LIB" "$WORK/libggml-hip-$FOREIGN_ARCH.so"
    return 0
}

echo "==> arch-variant gate: local arch $LOCAL_ARCH, build $BUILD"
echo "    model $(basename "$MODEL"), ${DEVICES} expected device(s), GPU ordinal $GPU"
echo "    local lib $(basename "$LOCAL_LIB"), foreign lib $(basename "$FOREIGN_LIB") [$FOREIGN_ARCH]"

# ---- arm 1: the local architecture's library alone ---------------------------------------------
place local
enumerate "$WORK/a1.dev"; generate "$WORK/a1.txt"
d1="$(devices "$WORK/a1.dev")"
if [ "$d1" -ne "$DEVICES" ]; then
    fail "arm 1 (match-only): $d1 ROCm device(s), expected $DEVICES"
else
    H="$(text_hash "$WORK/a1.txt")"
    echo "  PASS arm 1 match-only: $d1 device(s), text $H"
fi
H="${H:-$(text_hash "$WORK/a1.txt" 2>/dev/null || echo unknown)}"

# ---- arm 2: the image's configuration -- the local library plus a foreign one ------------------
place local mixed
enumerate "$WORK/a2.dev"; generate "$WORK/a2.txt"
d2="$(devices "$WORK/a2.dev")"; h2="$(text_hash "$WORK/a2.txt")"
if [ "$d2" -ne "$DEVICES" ]; then
    fail "arm 2 (mixed libraries): $d2 ROCm device(s), expected $DEVICES -- a foreign library must not expose the device"
elif [ "$h2" != "$H" ]; then
    fail "arm 2 (mixed libraries): text changed ($h2 != $H) -- the foreign library was not inert"
else
    echo "  PASS arm 2 mixed libraries: $d2 device(s), text $h2"
fi
# arm 2c: the loader's own count, when the log carries it (see the header's note)
HIP_VISIBLE_DEVICES="$GPU" timeout 600 "$WORK/llama-cli" \
    -m "$MODEL" -ngl 99 -c 512 -p "hi" -n 2 --temp 0 --no-display-prompt --single-turn -lv 4 \
    > "$WORK/a2c.log" 2>&1
if grep -q 'arch probe: visible' "$WORK/a2c.log"; then
    n_loaded="$(grep -o 'libggml-hip-[a-z0-9]*\.so' "$WORK/a2c.log" | sort -u | wc -l)"
    if [ "${n_loaded:-0}" -eq 1 ]; then
        echo "  PASS arm 2c census: the loader opened exactly one backend ($(grep -o 'libggml-hip-[a-z0-9]*\.so' "$WORK/a2c.log" | tail -1))"
    else
        fail "arm 2c census: the loader opened ${n_loaded:-?} backend libraries, expected 1 (never open what the probe did not ask for)"
    fi
else
    echo "  SKIP arm 2c census: no 'arch probe: visible' line in the -lv 4 log (see this file's header)"
fi

# ---- arm 3: the foreign library alone (NON-VACUITY) -------------------------------------------
place foreign
enumerate "$WORK/a3.dev"
d3="$(devices "$WORK/a3.dev")"
if [ "$d3" -ne 0 ]; then
    fail "arm 3 (foreign-only): $d3 ROCm device(s) exposed by a foreign-arch library -- the arch filter is not filtering"
else
    echo "  PASS arm 3 foreign-only (non-vacuity): 0 ROCm device(s), as the arch filter must"
fi

# ---- arm 4: the plain-name fallback (upstream's path, what a source build produces) ------------
place plain
enumerate "$WORK/a4.dev"; generate "$WORK/a4.txt"
d4="$(devices "$WORK/a4.dev")"; h4="$(text_hash "$WORK/a4.txt")"
if [ "$d4" -ne "$DEVICES" ]; then
    fail "arm 4 (plain libggml-hip.so): $d4 ROCm device(s), expected $DEVICES -- the plain-name fallback is broken"
elif [ "$h4" != "$H" ]; then
    fail "arm 4 (plain libggml-hip.so): text changed ($h4 != $H)"
else
    echo "  PASS arm 4 plain-name fallback: $d4 device(s), text $h4"
fi

# ---- arm 5: the union (needs two architectures in one box) ------------------------------------
all="$(HIP_VISIBLE_DEVICES= "$WORK/llama-cli" --list-devices 2>/dev/null | grep -cE '^[[:space:]]*ROCm[0-9]+:')"
if [ "${all:-0}" -ge 2 ]; then
    echo "  SKIP arm 5 union: $all device(s) visible, but this gate cannot establish which ARCHITECTURES they are;"
    echo "         a mixed-arch box is needed to prove the union (two registries, both GPUs used) -- not PASSed unproven"
else
    echo "  SKIP arm 5 union: one GPU on this box -- the union path needs two architectures (never PASSed unproven)"
fi

echo
if [ "$FAILED" -ne 0 ]; then
    echo "FAIL: at least one arm failed"
    exit 1
fi
echo "OK: arch variants -- one library per arch, the device table excludes foreign devices, the loader opens"
echo "    only what the arch probe asks for, and the plain-name fallback still works."
