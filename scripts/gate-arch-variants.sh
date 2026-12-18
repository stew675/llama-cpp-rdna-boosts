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
#   arm 6 `names`         two libraries that BOTH serve a device here (the local arch plus a second
#                         VISIBLE arch, e.g. an iGPU beside the cards): every device name must be UNIQUE
#                         across the two registries and selectable with `-dev`.  Issue #413: a per-arch
#                         library renumbers the devices it serves from zero, so two libraries in one
#                         process both reported `ROCm0` and `ggml_backend_dev_by_name()` (FIRST match) made
#                         the second library's first device unreachable.  SKIPPED (never PASSed) when no
#                         library in the build serves a second visible architecture.  A GGML_CUDA_DEVICES
#                         emulation is out of scope by design: a virtual device shares its physical GPU
#                         and keeps a position-based name on purpose.
#   arm 7 `offset-table`  issue #415: a filtered table whose ONE served device is NOT runtime ORDINAL 0.
#                         The box's devices are exposed with an unserved one FIRST, so the local library
#                         serves ordinal 1 as its table position 0 -- the reporter's shape (his iGPU is
#                         HIP 0, his card HIP 1) and the shape in which r401..r409 aborted at model load
#                         with `ROCm error: invalid configuration argument`: `ggml_cuda_get_device()`
#                         answered the ORDINAL, callers index `info.devices[]` by TABLE POSITION, and entry
#                         1 of a one-entry table is a garbage `warp_size` (0) -- a zero-width block.  Arm 7
#                         requires one enumerated device named `ROCm1`, a completed decode and text hash H.
#                         SKIPPED (never PASSed) when no second architecture is visible, since the reorder
#                         then cannot make the served device's ordinal differ from its position.  This is
#                         the arm that grades the TABLE, not just the names: arms 1-6 all run with the
#                         served device at ordinal 0, where an ordinal and a position agree.
#   arm 8 `mixed-split`   a TENSOR split across two libraries (issue #453): the split loads and decodes, and the
#                         comm decision is explicit in the census -- a NAMED transport (`multi-ar` or `mixedce`)
#                         with the served proof that belongs to it, or a reason no domain was created.  Whichever
#                         transport the build chose, the OTHER one must show no served call: `transport=multi-ar`
#                         with a `mixedce` census line FAILs, and `transport=mixedce` without one FAILs, so a
#                         module that is loaded and never serves cannot pass.  `GGML_CUDA_AR_MIXED_CE=0` is the
#                         non-vacuity arm (its own line, no comm domain, no census) and a mid-run LATCH is a FAIL,
#                         because a latched run was served by the butterfly and grades nothing.  The RATE is
#                         printed, never asserted (this box cannot grade the comm's rate, README sec 7.4), and
#                         THE TEXT IS NOT AN ORACLE here: a mixed pair's greedy text is not reproducible across
#                         process starts (README sec 7.5).  Its PREMISE (a supported mixed split) does not hold
#                         when the second rank is an INTEGRATED device: the r490 guard refuses that shape by
#                         default, the arm SKIPs and names arm 11 -- see arm 11's note.
#   arm 10 `transport`    the TRANSPORT LADDER of a mixed split, one run per rung, each graded by the census and
#                         none of them by text: the module present reads `transport=multi-ar` and mixedce serves
#                         nothing; the module renamed away reads `transport=mixedce` and mixedce DOES serve; the
#                         module path overridden to a file that does not exist reads `transport=mixedce` too (the
#                         same rung without touching the tree, and it names the override branch);
#                         `GGML_CUDA_AR_MIXED_CE=0` creates NO comm domain at all (the butterfly), so the ladder is
#                         not vacuous at either end.  SKIPPED without a module in the build view
#   arm 11 `igpu-rank`    an INTEGRATED (APU) device whose ARCHITECTURE this delivery does not validate, as a
#                         SECONDARY rank of a row (`-sm tensor`) split, is REFUSED by default (TODO #455,
#                         `INVARIANTS.md` r490).  A validated APU (gfx1151) is a split rank like any other and is
#                         not refused.  The default path must exit
#                         non-zero naming the integrated rank, `-sm layer` and the override; the override
#                         (`LLAMA_TENSOR_SPLIT_ALLOW_INTEGRATED=1`) must LOAD and print its own line, and the
#                         `-sm layer` control must load with no guard line.  Every run is LOAD-ONLY
#                         (`-n 0 --no-warmup`) on purpose: the defect is in a split PREFILL, so the faulting
#                         shape is never executed here.  SKIPPED (never PASSed) when the box has no integrated
#                         device to place at rank 1.
#   arm 9 `mixedce`       the arm's ARITHMETIC and its kill switch on ONE architecture, via
#                         GGML_CUDA_AR_COMM_STREAM=1: text hash H == the default chain's, the census must name the
#                         arm and its rank count, the kill switch must print no census and still read H, and the
#                         fp32 wire control must reach the arm.  It does NOT reach the per-rank public-API path:
#                         on one architecture every rank is still this library's backend (README sec 7.7)
#
# USAGE
#   ./scripts/gate-arch-variants.sh [--build DIR] [--foreign-lib PATH] [--foreign-arch ARCH]
#                                  [--second-lib PATH] [--second-arch ARCH]
#                                  [--model FILE] [--devices N] [--gpu N] [--keep]
#     --build DIR       a GGML_BACKEND_DL=ON build tree (default ~/llama.cpp/build-dl).  The local arch is
#                       read from the build's own compile line, never assumed.
#     --foreign-lib     a `libggml-hip*.so` built for a DIFFERENT arch (default: the first of
#                       ~/llama.cpp/build-gfx1100/bin/libggml-hip.so*).  It must be a GGML_BACKEND_DL=ON
#                       library (it exports `ggml_backend_init`/`ggml_backend_score`; a GGML_BACKEND_DL=OFF
#                       build produces a library the DL loader cannot open, which would make arms 2/3 vacuous):
#                         BUILD_DIR=build-gfx1100 \
#                           EXTRA_CMAKE_FLAGS='-DGGML_BACKEND_DL=ON -DGGML_NATIVE=OFF -DGPU_TARGETS=gfx1100 -DAMDGPU_TARGETS=gfx1100' \
#                           ~/bin/build-llama-rocm
#     --foreign-arch    that library's arch (default: from its file name, else gfx1100)
#     --second-arch     arm 6's library arch when its file name carries no `gfx` token
#     --second-lib      a `libggml-hip*.so` for the SECOND arch arm 6 uses, when that arch's library lives
#                       outside the build's bin/ (arm 6 otherwise scans $BUILD/bin for a `libggml-hip-gfx*.so`
#                       other than the local arch).  The arch comes from the file name, or from --second-arch
#                       for a plainly named library (a source build names it `libggml-hip.so`).  Build the
#                       iGPU's library from the same tree with:
#                         BUILD_DIR=build-gfx1036 FA_QUANTS='f16-f16' \
#                           EXTRA_CMAKE_FLAGS='-DGGML_BACKEND_DL=ON -DGGML_NATIVE=OFF -DGGML_CPU_ALL_VARIANTS=ON \
#                             -DGPU_TARGETS=gfx1036 -DAMDGPU_TARGETS=gfx1036' ~/bin/build-llama-rocm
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
SECOND_ARG=""
SECOND_ARCH_ARG=""
MODEL="${MODEL:-}"
DEVICES=1
GPU=0
KEEP=0
FAILED=0

usage() { sed -n '2,/^set -uo pipefail$/p' "$0" | sed '$d' | sed 's/^# \{0,1\}//'; }
die()  { echo "gate-arch-variants: $*" >&2; exit 2; }
fail() { echo "  FAIL $*" >&2; FAILED=1; }
# A backend library the DL loader can actually open: a GGML_BACKEND_DL=OFF library has no
# ggml_backend_init/ggml_backend_score, so dlopen/dlsym rejects it and an arm using it is vacuous
# (arm 3 read 0 devices even with a working arch filter, and arm 2 never loaded the foreign library).
dl_backend_ok() {
    [ -f "$1" ] || return 1
    # no `grep -q` before a pipe under `set -o pipefail`: nm dies on SIGPIPE after the match
    nm -D "$1" 2>/dev/null | grep -E ' T ggml_backend_init$' >/dev/null || return 1
    nm -D "$1" 2>/dev/null | grep -E ' T ggml_backend_score$' >/dev/null || return 1
    return 0
}

while [ $# -gt 0 ]; do
    case "$1" in
        --build)        BUILD="$2"; shift 2 ;;
        --foreign-lib)  FOREIGN_LIB="$2"; shift 2 ;;
        --foreign-arch) FOREIGN_ARCH="$2"; shift 2 ;;
        --second-lib)   SECOND_ARG="$2"; shift 2 ;;
        --second-arch)  SECOND_ARCH_ARG="$2"; shift 2 ;;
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
dl_backend_ok "$FOREIGN_LIB" || die "foreign library $FOREIGN_LIB is not a GGML_BACKEND_DL=ON backend library (no ggml_backend_init/ggml_backend_score): it cannot be loaded, so arms 2/3 would be vacuous"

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
    # arm 10 renames the collective module away for one rung.  Restore it here as well, so an interrupted gate
    # never leaves a build view without its module (the arm also restores it inline, before it can fail).
    local m="$WORK/libggml-multi-ar.so"
    if [ -e "$m.absent" ] && [ ! -e "$m" ]; then mv "$m.absent" "$m"; fi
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
    env -u ROCR_VISIBLE_DEVICES env -u ROCR_VISIBLE_DEVICES HIP_VISIBLE_DEVICES="$GPU" HSA_DISABLE_COREDUMP_ON_EXCEPTION=1 timeout 600 "$WORK/llama-cli" --list-devices > "$1" 2>&1
}
# EVERY invocation unsets the OTHER pin as well (`env -u ROCR_VISIBLE_DEVICES` for a pinned arm, and both for the
# unpinned ones): ROCr honours ROCR_VISIBLE_DEVICES and HIP maps HIP_VISIBLE_DEVICES onto it, so an inherited
# `ROCR_VISIBLE_DEVICES=0` in the caller's shell silently overrode this gate's own pin -- measured 2026-12-11
# (r490): arm 7 read "no ROCm-capable device is detected" with HIP_VISIBLE_DEVICES=1,0 while
# ROCR_VISIBLE_DEVICES=0 was set, and arms 6-11 SKIPped themselves as if the box had one architecture.
# every VISIBLE device, for the two-registry arms.  `env -u`, never `HIP_VISIBLE_DEVICES=`: an EMPTY value
# means "no devices" to ROCr (`ROCm error: no ROCm-capable device is detected`), so the empty form made the
# old arm 5 read 0 devices on every box and skip itself unconditionally (found while writing arm 6).
# BOTH pins, always: ROCr honours `ROCR_VISIBLE_DEVICES` and HIP maps `HIP_VISIBLE_DEVICES` onto it, so an
# inherited `ROCR_VISIBLE_DEVICES=0` in the caller's shell silently hid the second GPU from every "every VISIBLE
# device" enumeration -- measured 2026-12-11 (r490): with it set, the arch probe reported 'gfx1100' alone and
# arms 6-11 SKIPped themselves on a box that has a discrete card AND an iGPU.
enumerate_all() { # $1 = log file
    env -u HIP_VISIBLE_DEVICES -u ROCR_VISIBLE_DEVICES HSA_DISABLE_COREDUMP_ON_EXCEPTION=1 timeout 600 "$WORK/llama-cli" --list-devices > "$1" 2>&1
}
dev_names() { # $1 = a --list-devices log -> one device name per line
    awk '/^[[:space:]]*ROCm[0-9]+:/ { n = $1; sub(/:$/, "", n); print n }' "$1"
}
generate() { # $1 = log file
    env -u ROCR_VISIBLE_DEVICES env -u ROCR_VISIBLE_DEVICES HIP_VISIBLE_DEVICES="$GPU" HSA_DISABLE_COREDUMP_ON_EXCEPTION=1 timeout 600 "$WORK/llama-cli" \
        -m "$MODEL" -ngl 99 -c 2048 -p "The capital of France is" -n 8 \
        --seed 42 --temp 0 --no-display-prompt --single-turn > "$1" 2>&1
}
text_hash() { python3 "$REPO_DIR/scripts/extract-generated.py" "$1" | sha256sum | cut -c1-12; }
# The ARCH PROBE (`libggml-hip-arch.so`, r401) belongs to the view, not to the build: it is the library the loader
# opens to ask which architectures are visible, and WITHOUT it `ggml_backend_load_all_variants` never filters at all
# (an empty arch list means "serve every device"), so an arm would grade a loader that took a different path from
# the one an image takes.  It matches the variant pattern and the loader excludes it by name, so placing it is safe.
# Its absence is also why arm 2c used to SKIP on every run (it looks for the loader's own `arch probe: visible`
# line) and why an earlier version of this gate could not tell the filter from its absence.
place_probe() {
    local probe="$BUILD/bin/libggml-hip-arch.so"
    [ -f "$probe" ] && cp -L "$probe" "$WORK/libggml-hip-arch.so"
    return 0
}
place() { # $1 = local | foreign | plain   [$2 = mixed -> also place the foreign library]
    rm -f "$WORK"/libggml-hip*
    case "$1" in
        local)   cp -L "$LOCAL_LIB"   "$WORK/libggml-hip-$LOCAL_ARCH.so" ;;
        foreign) cp -L "$FOREIGN_LIB" "$WORK/libggml-hip-$FOREIGN_ARCH.so" ;;
        plain)   cp -L "$LOCAL_LIB"   "$WORK/libggml-hip.so" ;;
    esac
    [ "${2:-}" = mixed ] && cp -L "$FOREIGN_LIB" "$WORK/libggml-hip-$FOREIGN_ARCH.so"
    place_probe
    return 0
}

# The architectures the loader's probe reported visible (empty when the view carries no probe)
visible_arches() { # $1 = a log file
    sed -n "s/.*arch probe: visible '\([^']*\)'.*/\1/p" "$1" | head -1
}

echo "==> arch-variant gate: local arch $LOCAL_ARCH, build $BUILD"
echo "    model $(basename "$MODEL"), ${DEVICES} expected device(s), GPU ordinal $GPU"
echo "    local lib $(basename "$LOCAL_LIB"), foreign lib $(basename "$FOREIGN_LIB") [$FOREIGN_ARCH]"

# ---- arm 1: the local architecture's library alone ---------------------------------------------
#
# ARMS 1, 3, 4 AND 9 ALL ASSUME A BOX WITH ONE VISIBLE ARCHITECTURE, and that assumption is checked here rather than
# left to fail as if the code were at fault (campaign README sec 9.16, register item H).  Each of them needs the LOCAL
# library to be able to serve every device in `--devices` -- true on a two-cards-of-one-arch box, false on a
# one-card-per-arch box, where the local library legitimately serves one device, a foreign library legitimately
# exposes its own, and the plain-name fallback serves one too.  Read the loader's own answer (the probe's
# `arch probe: visible '...'` line) instead of inferring it: `ONE_ARCH_BOX=1` means exactly one visible architecture
# and it is the local one, i.e. the four arms are constructible.
place local
enumerate "$WORK/a1.dev"; generate "$WORK/a1.txt"
VISIBLE_ARCHES="$(visible_arches "$WORK/a1.dev")"
ONE_ARCH_BOX=0
case "$VISIBLE_ARCHES" in
    "$LOCAL_ARCH") ONE_ARCH_BOX=1 ;;
esac
if [ -z "$VISIBLE_ARCHES" ]; then
    echo "  NOTE: the view carries no arch probe ($BUILD/bin/libggml-hip-arch.so) -- the loader's arch filter is inert"
    echo "        for every arm, and arms 1/3/4/9 cannot be graded (they need to know which architectures are visible)"
fi
d1="$(devices "$WORK/a1.dev")"
if [ "$ONE_ARCH_BOX" -ne 1 ]; then
    echo "  SKIP arm 1 match-only: this box exposes '${VISIBLE_ARCHES:-?}' -- the arm's premise (one visible"
    echo "       architecture, the local one) does not hold; it needs a box whose local library serves $DEVICES device(s)"
    echo "       (never PASSed unproven)"
    H="$(text_hash "$WORK/a1.txt" 2>/dev/null || echo unknown)"
elif [ "$d1" -ne "$DEVICES" ]; then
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
env -u ROCR_VISIBLE_DEVICES HIP_VISIBLE_DEVICES="$GPU" HSA_DISABLE_COREDUMP_ON_EXCEPTION=1 timeout 600 "$WORK/llama-cli" \
    -m "$MODEL" -ngl 99 -c 512 -p "hi" -n 2 --temp 0 --no-display-prompt --single-turn -lv 4 \
    > "$WORK/a2c.log" 2>&1
if grep -q 'arch probe: visible' "$WORK/a2c.log"; then
    # HOW MANY the loader must open is a property of the VIEW and the BOX, not the constant 1: a library is opened
    # when the probe says its architecture is visible.  Arm 2's view carries the local library plus a foreign one, so
    # on a one-card-per-arch box BOTH are visible and TWO open -- which is the filter working, and it read as a
    # failure while this arm expected 1 (the same one-arch-box assumption arms 1/3/4 carried).  Count the view's
    # libraries whose arch the probe reports instead.
    a2c_expect=0
    for lib in "$WORK"/libggml-hip-*.so; do
        a2c_arch="$(basename "$lib" .so)"; a2c_arch="${a2c_arch#libggml-hip-}"
        case "$a2c_arch" in arch) continue ;; esac
        for v in $VISIBLE_ARCHES; do
            [ "$v" = "$a2c_arch" ] && a2c_expect=$(( a2c_expect + 1 ))
        done
    done
    n_loaded="$(grep -o 'libggml-hip-[a-z0-9]*\.so' "$WORK/a2c.log" | sort -u | wc -l)"
    if [ "${n_loaded:-0}" -eq "$a2c_expect" ]; then
        echo "  PASS arm 2c census: the loader opened ${n_loaded} of the view's libraries, exactly the $a2c_expect whose"
        echo "       architecture is visible ('${VISIBLE_ARCHES:-?}'): $(grep -o 'libggml-hip-[a-z0-9]*\.so' "$WORK/a2c.log" | sort -u | paste -sd' ' -)"
    else
        fail "arm 2c census: the loader opened ${n_loaded:-?} backend libraries, expected $a2c_expect for the visible arch(es) '${VISIBLE_ARCHES:-?}' (never open what the probe did not ask for)"
    fi
else
    echo "  SKIP arm 2c census: no 'arch probe: visible' line in the -lv 4 log (the view carries no probe, or the"
    echo "       loader never reached the probe path -- see this file's header)"
fi

# ---- arm 3: the foreign library alone (NON-VACUITY) -------------------------------------------
place foreign
enumerate "$WORK/a3.dev"
d3="$(devices "$WORK/a3.dev")"
if [ "$ONE_ARCH_BOX" -ne 1 ]; then
    echo "  SKIP arm 3 foreign-only: the foreign architecture is VISIBLE here ('${VISIBLE_ARCHES:-?}'), so that library"
    echo "       legitimately serves its own device ($d3 exposed) -- the arm's premise is a box where it is not visible"
    echo "       (never PASSed unproven)"
elif [ "$d3" -ne 0 ]; then
    fail "arm 3 (foreign-only): $d3 ROCm device(s) exposed by a foreign-arch library -- the arch filter is not filtering"
else
    echo "  PASS arm 3 foreign-only (non-vacuity): 0 ROCm device(s), as the arch filter must"
fi

# ---- arm 4: the plain-name fallback (upstream's path, what a source build produces) ------------
place plain
enumerate "$WORK/a4.dev"; generate "$WORK/a4.txt"
d4="$(devices "$WORK/a4.dev")"; h4="$(text_hash "$WORK/a4.txt")"
if [ "$ONE_ARCH_BOX" -ne 1 ]; then
    echo "  SKIP arm 4 plain-name fallback: the plain library serves one architecture, so on this box it serves $d4 of"
    echo "       $DEVICES device(s) by construction -- the arm needs a box where that library serves them all"
    echo "       (never PASSed unproven)"
elif [ "$d4" -ne "$DEVICES" ]; then
    fail "arm 4 (plain libggml-hip.so): $d4 ROCm device(s), expected $DEVICES -- the plain-name fallback is broken"
elif [ "$h4" != "$H" ]; then
    fail "arm 4 (plain libggml-hip.so): text changed ($h4 != $H)"
else
    echo "  PASS arm 4 plain-name fallback: $d4 device(s), text $h4"
fi

# ---- arm 5: the union (needs two architectures in one box) ------------------------------------
enumerate_all "$WORK/a5.dev"
all="$(devices "$WORK/a5.dev")"
if [ "${all:-0}" -ge 2 ]; then
    echo "  SKIP arm 5 union: $all device(s) visible, but this gate cannot establish which ARCHITECTURES they are;"
    echo "         a mixed-arch box is needed to prove the union (two registries, both GPUs used) -- not PASSed unproven"
else
    echo "  SKIP arm 5 union: one GPU on this box -- the union path needs two architectures (never PASSed unproven)"
fi

# ---- arm 6: two libraries that BOTH serve a device (issue #413) --------------------------------
# Place two variant libraries whose architectures are both present here and require the device NAMES to be
# unique and selectable.  Before the fix each library numbered its served devices from its own filtered
# table, so both reported `ROCm0`: the reporter's `ROCm0: ... 760M` beside `ROCm0: ... R9700`, with
# `ggml_backend_dev_by_name()`'s first-match rule making the second library's first device unreachable
# (`-dev ROCm1` -> "invalid device" on a box with one card per architecture).
second_try=()
if [ -n "$SECOND_ARG" ]; then
    second_try=( "$SECOND_ARG" )
else
    for cand in "$BIN"/libggml-hip-gfx*.so; do
        [ -f "$cand" ] || continue
        a="$(basename "$cand" | grep -oE 'gfx[0-9]+' | head -1)"
        [ -n "$a" ] && [ "$a" != "$LOCAL_ARCH" ] && second_try+=( "$cand" )
    done
fi
SECOND_LIB=""
SECOND_ARCH=""
for cand in "${second_try[@]:-}"; do
    [ -f "$cand" ] || continue
    if ! dl_backend_ok "$cand"; then
        [ -n "$SECOND_ARG" ] && die "--second-lib $cand is not a GGML_BACKEND_DL=ON backend library (no ggml_backend_init/ggml_backend_score): it cannot be loaded"
        continue
    fi
    a="$(basename "$cand" | grep -oE 'gfx[0-9]+' | head -1)"
    [ -n "$a" ] || a="$SECOND_ARCH_ARG"
    [ -n "$a" ] || continue
    rm -f "$WORK"/libggml-hip*
    cp -L "$cand" "$WORK/libggml-hip-$a.so"
    # the ARCH PROBE must be in the view too: without it `ggml_backend_load_all_variants` has an EMPTY visible-arch
    # list, so it opens no variant library at all and the candidate enumerates "(none)" -- which read as "this
    # library serves no visible device" and SKIPped arms 6-11 on every box whose second library lives OUTSIDE the
    # build's bin/ (the `--second-lib` case this gate documents).  Measured 2026-12-11 (r490).
    place_probe
    enumerate_all "$WORK/a6.cand"
    if [ "$(devices "$WORK/a6.cand")" -ge 1 ]; then
        SECOND_LIB="$cand"; SECOND_ARCH="$a"
        break
    fi
done
if [ -z "$SECOND_LIB" ]; then
    echo "  SKIP arm 6 names: no library in this build serves a SECOND architecture visible on this box"
    echo "         (build one for the iGPU's arch, or pass --second-lib) -- never PASSed unproven"
else
    rm -f "$WORK"/libggml-hip*
    cp -L "$LOCAL_LIB"  "$WORK/libggml-hip-$LOCAL_ARCH.so"
    cp -L "$SECOND_LIB" "$WORK/libggml-hip-$SECOND_ARCH.so"
    place_probe
    enumerate_all "$WORK/a6.dev"
    n6="$(devices "$WORK/a6.dev")"
    names6="$(dev_names "$WORK/a6.dev")"
    nnames6="$(printf '%s\n' "$names6" | grep -c . )"
    dupes6="$(printf '%s\n' "$names6" | sort | uniq -d | tr '\n' ' ')"
    if [ "$n6" -lt 2 ]; then
        fail "arm 6 names: $n6 device(s) with two served-arch libraries placed -- vacuous, it cannot grade names"
    elif [ -n "$dupes6" ]; then
        fail "arm 6 names: duplicate device name(s) '$dupes6' -- two libraries number their devices from their own table position, so those devices cannot be selected by name (issue #413)"
    elif [ "$nnames6" -ne "$n6" ]; then
        fail "arm 6 names: $n6 device(s) but $nnames6 name(s) parsed out of $WORK/a6.dev"
    else
        unselectable=""
        for nm in $names6; do
            env -u HIP_VISIBLE_DEVICES -u ROCR_VISIBLE_DEVICES HSA_DISABLE_COREDUMP_ON_EXCEPTION=1 timeout 600 "$WORK/llama-cli" -dev "$nm" --list-devices > "$WORK/a6.$nm.log" 2>&1 \
                || unselectable="$unselectable $nm"
        done
        if [ -n "$unselectable" ]; then
            fail "arm 6 names: -dev rejects$unselectable -- a device that cannot be named is unreachable"
        else
            echo "  PASS arm 6 names: $n6 device(s) over 2 arch libraries ($LOCAL_ARCH + $SECOND_ARCH),"
            echo "       every name unique and selectable: $(echo $names6 | tr ' ' ',')"
        fi
    fi
fi

# ---- arm 7: a filtered table whose ONE served device is not ordinal 0 (issue #415) --------------
# Everything above runs with the served device at runtime ordinal 0, where an ordinal and a table position
# agree -- which is exactly why r401..r409 shipped a crash a homogeneous box could not see.  Expose the box's
# devices with an UNSERVED one first: the local library then serves a single device whose table position is 0
# while the runtime ordinal is 1 (the reporter's shape: iGPU at HIP 0, card at HIP 1), so any caller that
# confuses the two indexes `info.devices[1]` on a one-entry table.  Pre-fix that aborts at model load with
# `ROCm error: invalid configuration argument` (a garbage `warp_size` of 0, i.e. a zero-width block); the arm
# requires one enumerated device, a COMPLETED decode and the same text H.
# The box's device LIST has to be read with a library placed for every visible arch, or each library's own filter
# hides the devices this arm needs to know about: with only the local library in the view, an unserved device is
# not merely unserved, it is not listed at all.  So reuse arm 6's second-arch library for the enumeration, then
# place the local library alone for the arm itself.
if [ -n "${SECOND_LIB:-}" ]; then
    rm -f "$WORK"/libggml-hip*
    cp -L "$LOCAL_LIB"  "$WORK/libggml-hip-$LOCAL_ARCH.so"
    cp -L "$SECOND_LIB" "$WORK/libggml-hip-$SECOND_ARCH.so"
    place_probe
    enumerate_all "$WORK/a7.all"
fi
place local
a7_served=""
a7_unserved=""
while read -r a7_name a7_arch; do
    [ -n "$a7_name" ] || continue
    case "$a7_arch" in
        "$LOCAL_ARCH") [ -n "$a7_served" ]   || a7_served="$a7_name" ;;
        *)             [ -n "$a7_unserved" ] || a7_unserved="$a7_name" ;;
    esac
done <<EOF
$(awk '/^[[:space:]]*ROCm[0-9]+:/ {
           name = $1; sub(/:$/, "", name);
           arch = "";
           if (match($0, /\(gfx[0-9a-z]+\)/)) { arch = substr($0, RSTART + 1, RLENGTH - 2); }
           print name, arch;
       }' "$WORK/a7.all" 2>/dev/null)
EOF
if [ -z "$a7_served" ] || [ -z "$a7_unserved" ]; then
    echo "  SKIP arm 7 offset-table: this box does not expose two architectures to place in order"
    echo "         (needs two VISIBLE devices of different arch AND a library for the second, to list them) -- never PASSed unproven"
else
    # an unserved device FIRST, so the local library's one served device is runtime ordinal 1
    a7_vis="${a7_unserved#ROCm},${a7_served#ROCm}"
    env -u ROCR_VISIBLE_DEVICES env -u ROCR_VISIBLE_DEVICES HIP_VISIBLE_DEVICES="$a7_vis" HSA_DISABLE_COREDUMP_ON_EXCEPTION=1 timeout 600 "$WORK/llama-cli" --list-devices > "$WORK/a7.dev" 2>&1
    a7_n="$(devices "$WORK/a7.dev")"
    a7_name="$(dev_names "$WORK/a7.dev" | head -1)"
    env -u ROCR_VISIBLE_DEVICES env -u ROCR_VISIBLE_DEVICES HIP_VISIBLE_DEVICES="$a7_vis" HSA_DISABLE_COREDUMP_ON_EXCEPTION=1 timeout 600 "$WORK/llama-cli" \
        -m "$MODEL" -ngl 99 -c 2048 -p "The capital of France is" -n 8 \
        --seed 42 --temp 0 --no-display-prompt --single-turn > "$WORK/a7.txt" 2>&1
    a7_rc=$?
    a7_hash="$(text_hash "$WORK/a7.txt" 2>/dev/null || echo unknown)"
    if [ "$a7_n" -ne 1 ]; then
        fail "arm 7 offset-table: $a7_n ROCm device(s) with HIP_VISIBLE_DEVICES=$a7_vis, expected 1 -- the arch filter did not reduce the table"
    elif [ "$a7_name" != "ROCm1" ]; then
        fail "arm 7 offset-table: the one served device is named '$a7_name', expected 'ROCm1' (it is the second visible ordinal) -- the name must carry the runtime id, see arm 6"
    elif [ "$a7_rc" -ne 0 ] || grep -q 'ROCm error\|GGML_ASSERT\|GGML_ABORT' "$WORK/a7.txt"; then
        fail "arm 7 offset-table: the decode FAILED (exit $a7_rc) with the served device at runtime ordinal 1 -- the table position and the runtime ordinal are being confused (issue #415): $(grep -m1 'ROCm error\|GGML_ASSERT' "$WORK/a7.txt")"
    elif [ "$a7_hash" != "$H" ]; then
        fail "arm 7 offset-table: text changed ($a7_hash != $H) with the served device at runtime ordinal 1"
    else
        echo "  PASS arm 7 offset-table: 1 device named $a7_name served at table position 0 / runtime ordinal 1"
        echo "       (an unserved $a7_unserved placed first), decode completed, text $a7_hash"
    fi
fi

# ---- arm 8: a TENSOR split across two libraries (issue #453) -----------------------------------
# `-sm tensor` wraps the split in a Meta device whose comm layer is supplied by ONE backend library, and a rank
# another library owns cannot be driven by that library's kernels.  The history in one line each: pre-r453 the
# comm indexed a foreign rank in its OWN device table (ranks on the wrong GPUs, or the reporter's `-ts 1/2/2`
# aborting); r453 refused the comm and took the generic per-device all-reduce (correct, ~16x slow); r454 served
# it with an RCCL ring, which upstream does not validate for a mixed communicator; r46x serves it with `mixedce`
# -- every per-rank step through the rank's own public backend API, the chunk exchange as a peer DMA, and RCCL
# nowhere in the path.
#
# WHAT THIS ARM REQUIRES, and what it must NOT do:
#   * the split LOADS and DECODES with no abort, on the tensor split AND on a `-sm layer` control over the same
#     two devices.  That is the pre-r453 crash class and it is still the load-bearing check;
#   * the comm decision is EXPLICIT: a `mixed-architecture comm domain` line NAMING the transport
#     (`multi-ar` with the module, `mixedce` without it) -- or a `no comm domain:` line saying why none was
#     created.  A run that reports neither is vacuous;
#   * the named transport is the one that actually SERVED: `multi-ar` requires ZERO `mixedce` census lines and
#     zero module-decline warnings, and `mixedce` requires at least one census line.  This is the check that
#     stops a loaded-but-idle module from passing (its own row in arm 10's ladder);
#   * a transport never changes mid-run.  `mixedce` latching to the butterfly and the module declining both mean
#     the run was served by something else, so it cannot grade the chosen transport -- and this arm says that
#     instead of passing;
#   * `GGML_CUDA_AR_MIXED_CE=0` restores the butterfly: its own kill-switch line, and NO mixedce census line at
#     all.  That is the non-vacuity arm;
#   * the RATE is PRINTED, never asserted.  On this box the collective is ~7 % of the step because the iGPU's
#     compute dominates it, so a rate threshold here would grade the box, not the arm (README sec 7.4: the census
#     is this shape's oracle).  Both numbers are printed so a regression is visible in the log;
#   * THE TEXT IS NOT AN ORACLE HERE and must not be asserted.  A mixed pair's greedy text is not reproducible
#     across process starts, on the unmodified butterfly too: measured on this gate's own model, six starts of
#     this exact command gave four different hashes.  This arm asserted `text == H` before the campaign measured
#     that, and the assertion was a latent flake whose failure message blamed the cross-library wire.
a8_supported=0
if [ -n "${SECOND_LIB:-}" ] && [ -n "${a7_served:-}" ] && [ -n "${a7_unserved:-}" ]; then
    rm -f "$WORK"/libggml-hip*
    cp -L "$LOCAL_LIB"  "$WORK/libggml-hip-$LOCAL_ARCH.so"
    cp -L "$SECOND_LIB" "$WORK/libggml-hip-$SECOND_ARCH.so"
    place_probe
    a8_devs="$a7_served,$a7_unserved"
    # r490 (TODO #455): when the second rank is an INTEGRATED device the loader REFUSES this shape by default, and
    # it faults when it is forced -- so this box's pair is not a supported mixed split and arms 8/10 must not
    # pretend to grade one.  Probe it with the default path and SKIP; arm 11 grades the refusal itself.  A box
    # whose second rank is DISCRETE (the reporter's V620, the delivery's validated pair) is unaffected.
    env -u HIP_VISIBLE_DEVICES -u ROCR_VISIBLE_DEVICES HSA_DISABLE_COREDUMP_ON_EXCEPTION=1 \
        timeout 600 "$WORK/llama-cli" -m "$MODEL" -ngl 99 -c 256 -n 0 --no-warmup -p x \
        -sm tensor -ts 1/1 -dev "$a8_devs" -lv 4 > "$WORK/a8.probe.txt" 2>&1
    if grep -q 'does not validate as a split rank, and it is not supported as' "$WORK/a8.probe.txt"; then
        echo "  SKIP arm 8 mixed-split: this box's second rank is an INTEGRATED device the delivery does not validate, so the r490 guard REFUSES"
        echo "       this shape by default (it faults in a split prefill on this record) -- arm 11 grades the"
        echo "       refusal; a mixed split is only a supported shape with a DISCRETE second rank"
    else
        a8_supported=1
    fi
fi
if [ "$a8_supported" -eq 1 ]; then
    # r490 (TODO #455): this shape is REFUSED by default when the second rank is an INTEGRATED device, so an arm
    # that grades its TRANSPORT has to run it under the documented override.  Arm 11 grades the refusal itself;
    # the two arms are complementary and neither replaces the other.
    a8_allow="LLAMA_TENSOR_SPLIT_ALLOW_INTEGRATED=1"
    # the rate arm: -n 32, no -lv (a census arm is a separate run, and its INFO lines would land in this stream)
    env -u HIP_VISIBLE_DEVICES -u ROCR_VISIBLE_DEVICES HSA_DISABLE_COREDUMP_ON_EXCEPTION=1 $a8_allow timeout 1200 "$WORK/llama-cli" -m "$MODEL" -ngl 99 -c 2048 -fit off \
        -p "The capital of France is" -n 32 --seed 42 --temp 0 --no-display-prompt --single-turn \
        -sm tensor -ts 1/1 -dev "$a8_devs" > "$WORK/a8.tensor.txt" 2>&1
    a8_trc=$?
    env -u HIP_VISIBLE_DEVICES -u ROCR_VISIBLE_DEVICES HSA_DISABLE_COREDUMP_ON_EXCEPTION=1 $a8_allow GGML_CUDA_AR_MIXED_CE=0 timeout 1200 "$WORK/llama-cli" -m "$MODEL" -ngl 99 \
        -c 2048 -fit off -p "The capital of France is" -n 32 --seed 42 --temp 0 --no-display-prompt \
        --single-turn -sm tensor -ts 1/1 -dev "$a8_devs" > "$WORK/a8.off.txt" 2>&1
    a8_orc=$?
    env -u HIP_VISIBLE_DEVICES -u ROCR_VISIBLE_DEVICES HSA_DISABLE_COREDUMP_ON_EXCEPTION=1 $a8_allow timeout 1200 "$WORK/llama-cli" -m "$MODEL" -ngl 99 -c 2048 -fit off \
        -p "The capital of France is" -n 8 --seed 42 --temp 0 --no-display-prompt --single-turn \
        -sm layer -dev "$a8_devs" > "$WORK/a8.layer.txt" 2>&1
    a8_lrc=$?
    env -u HIP_VISIBLE_DEVICES -u ROCR_VISIBLE_DEVICES HSA_DISABLE_COREDUMP_ON_EXCEPTION=1 $a8_allow timeout 1200 "$WORK/llama-cli" -m "$MODEL" -ngl 99 -c 2048 -fit off \
        -p "The capital of France is" -n 4 --seed 42 --temp 0 --no-display-prompt --single-turn \
        -sm tensor -ts 1/1 -dev "$a8_devs" -lv 4 > "$WORK/a8.census.txt" 2>&1
    a8_crc=$?
    env -u HIP_VISIBLE_DEVICES -u ROCR_VISIBLE_DEVICES HSA_DISABLE_COREDUMP_ON_EXCEPTION=1 $a8_allow GGML_CUDA_AR_MIXED_CE=0 timeout 1200 "$WORK/llama-cli" -m "$MODEL" -ngl 99 \
        -c 2048 -fit off -p "The capital of France is" -n 4 --seed 42 --temp 0 --no-display-prompt \
        --single-turn -sm tensor -ts 1/1 -dev "$a8_devs" -lv 4 > "$WORK/a8.off.census.txt" 2>&1
    a8_ocrc=$?
    a8_domainline="$(grep -m1 'mixed-architecture comm domain' "$WORK/a8.census.txt")"
    a8_transport="$(sed -n 's/.*transport=\([a-z-]*\).*/\1/p' <<<"$a8_domainline")"
    a8_domain="$(grep -c 'mixed-architecture comm domain' "$WORK/a8.census.txt")"
    a8_mcecensus="$(grep -cE 'allreduce_mixed_ce: census:' "$WORK/a8.census.txt")"
    a8_moddecl="$(cat "$WORK/a8.tensor.txt" "$WORK/a8.census.txt" | grep -c 'the collective module declined')"
    a8_mcelatch="$(cat "$WORK/a8.tensor.txt" "$WORK/a8.census.txt" | grep -c 'mixedce declined at')"
    a8_nodomain="$(grep -c 'no comm domain:' "$WORK/a8.census.txt")"
    a8_offwrap="$(grep -c 'GGML_CUDA_AR_MIXED_CE=0 --' "$WORK/a8.off.census.txt")"
    a8_offserved="$(grep -cE 'allreduce_mixed_ce: census:' "$WORK/a8.off.census.txt")"
    a8_offdomain="$(grep -c 'mixed-architecture comm domain' "$WORK/a8.off.census.txt")"
    # both transports name their rank count on the domain line; only mixedce prints the wire and the rank table
    a8_ranks="$(sed -n 's/.*comm domain: \([0-9][0-9]*\) rank(s).*/\1/p' <<<"$a8_domainline")"
    a8_wire="$(grep -m1 -oE '(bf16|fp32) wire' "$WORK/a8.census.txt")"
    a8_rate="$(sed -n 's/.*Generation: *\([0-9][0-9.]*\) *t\/s.*/\1/p' "$WORK/a8.tensor.txt" | tail -1)"
    a8_offrate="$(sed -n 's/.*Generation: *\([0-9][0-9.]*\) *t\/s.*/\1/p' "$WORK/a8.off.txt" | tail -1)"
    if grep -q 'GGML_ASSERT\|GGML_ABORT\|invalid device function\|unsupported type' "$WORK/a8.tensor.txt"; then
        fail "arm 8 mixed-split: the tensor split over ($LOCAL_ARCH + $SECOND_ARCH) aborted -- $(grep -m1 'GGML_ASSERT\|GGML_ABORT\|invalid device function\|unsupported type' "$WORK/a8.tensor.txt") (issue #453)"
    elif [ "$a8_lrc" -ne 0 ] || [ "$a8_trc" -ne 0 ] || [ "$a8_crc" -ne 0 ] || [ "$a8_orc" -ne 0 ] || [ "$a8_ocrc" -ne 0 ]; then
        fail "arm 8 mixed-split: exit status layer=$a8_lrc tensor=$a8_trc census=$a8_crc off=$a8_orc off-census=$a8_ocrc (all must be 0; 124/137 = a hang)"
    elif [ "$a8_nodomain" -ne 0 ]; then
        echo "  SKIP arm 8 mixed-split: no comm domain was created on this box -- $(grep -m1 'no comm domain:' "$WORK/a8.census.txt")"
    elif [ "$a8_domain" -eq 0 ] || [ -z "$a8_transport" ]; then
        fail "arm 8 mixed-split: the census names no transport for a 2-library split -- vacuous, the arm cannot grade the comm (issue #453)"
    elif [ "$a8_moddecl" -ne 0 ] || [ "$a8_mcelatch" -ne 0 ]; then
        fail "arm 8 mixed-split: the transport CHANGED mid-run ($a8_moddecl module decline(s), $a8_mcelatch mixedce latch(es)), so the run did not grade transport=$a8_transport: $(cat "$WORK/a8.tensor.txt" "$WORK/a8.census.txt" | grep -m1 'declined' | sed 's/.*declined/declined/')"
    elif [ "${a8_ranks:-0}" -lt 2 ]; then
        fail "arm 8 mixed-split: the domain line names ${a8_ranks:-?} rank(s) for a 2-device split"
    elif [ "$a8_transport" = multi-ar ] && [ "$a8_mcecensus" -ne 0 ]; then
        fail "arm 8 mixed-split: the census says transport=multi-ar but mixedce served $a8_mcecensus call(s) -- the module was loaded and did NOT serve this run"
    elif [ "$a8_transport" = mixedce ] && [ "$a8_mcecensus" -eq 0 ]; then
        fail "arm 8 mixed-split: the census says transport=mixedce but no mixedce census line follows -- the transport was named and never served"
    elif [ "$a8_transport" = mixedce ] && [ -z "$a8_wire" ]; then
        fail "arm 8 mixed-split: mixedce served this split and the census names no wire"
    elif [ "$a8_offwrap" -eq 0 ]; then
        fail "arm 8 mixed-split: GGML_CUDA_AR_MIXED_CE=0 did not take -- its own line is missing, so the control arm graded the same path as the arm"
    elif [ "$a8_offserved" -ne 0 ] || [ "$a8_offdomain" -ne 0 ]; then
        fail "arm 8 mixed-split: GGML_CUDA_AR_MIXED_CE=0 printed $a8_offdomain comm-domain and $a8_offserved mixedce census line(s) -- the kill switch is not non-vacuous"
    else
        echo "  PASS arm 8 mixed-split: -sm tensor over $a8_devs ($LOCAL_ARCH + $SECOND_ARCH) served by transport=$a8_transport,"
        echo "       $a8_ranks rank(s)${a8_wire:+, $a8_wire}, no abort, no transport change; the butterfly control decodes too"
        echo "       served proof: $a8_mcecensus mixedce census line(s) under transport=$a8_transport" \
             "$(if [ "$a8_transport" = multi-ar ]; then echo '(0 = the module served every call, no fallthrough)'; else echo '(>=1 = the fallback really served)'; fi)"
        echo "       rate (printed, NOT asserted -- this box cannot grade the comm's rate, README sec 7.4):"
        echo "         mixed split ${a8_rate:-?} t/s tg32   butterfly ${a8_offrate:-?} t/s tg32"
        echo "         (a 0.0 is a start that generated no token -- the same non-reproducibility, and the second"
        echo "          reason a threshold here would grade the box instead of the arm)"
        echo "       text NOT graded: a mixed pair's greedy text is not reproducible across starts"
    fi
elif [ -z "${SECOND_LIB:-}" ] || [ -z "${a7_served:-}" ] || [ -z "${a7_unserved:-}" ]; then
    echo "  SKIP arm 8 mixed-split: needs a SECOND-arch library that serves a visible device (arm 6's), never PASSed unproven"
fi

# ---- arm 9: mixedce's ARITHMETIC and its kill switch on one architecture (issue #453 follow-up) ------
# A real per-rank public-API exchange needs two LIBRARIES that each serve a device -- arm 8's box.
# `GGML_CUDA_AR_COMM_STREAM=1` (DIAGNOSTIC.md) stands in everywhere else: it runs a single-architecture split
# through `mixedce` for every size, with every rank marked foreign in the rank table, so the arm's arithmetic and
# its bookkeeping can be graded on an ordinary multi-GPU box.
#
# WHAT IT DOES NOT GRADE (README sec 7.7) -- and must not be described as grading: on one architecture every
# rank's backend is still THIS library's, so `mce_kern` is still nameable and the per-rank steps run this
# library's own native kernels.  The census says so itself: it prints `n/n rank(s) event-ordered` while marking
# every rank `*`.  The `*` is the rank TABLE, not the mechanics.  Only arm 8 reaches the graph/event path.
#
# The oracle here IS the text, because a single-architecture pair's text is stable: measured 6/6 starts, and equal
# to the default chain's 3/3, on this gate's own model.  Three arms, and the census proves each one ran: the
# default (bf16 wire, text == H), the kill switch (no census at all, still H), and the fp32 wire control.
#
# EVERY ARM ALSO SETS `GGML_CUDA_AR_MODULE=0`, and that is what keeps this arm about `mixedce`.  COMM_STREAM=1
# marks every rank foreign, so the domain is MIXED, so the collective module opens and serves it (measured: the
# census reads `transport=multi-ar (libggml-multi-ar.so, ABI 1)` with COMM_STREAM=1 alone).  That is the transport
# the delivery prefers and it is correct, but it is arm 8's and arm 10's subject; an arm that claims to grade
# mixedce's arithmetic has to name the transport it grades.
if [ "$ONE_ARCH_BOX" -ne 1 ]; then
    echo "  SKIP arm 9 mixedce: COMM_STREAM=1 needs $DEVICES device(s) of ONE architecture, and this box exposes"
    echo "       '${VISIBLE_ARCHES:-?}' -- one card per architecture, so no such split exists here (never PASSed unproven)"
elif [ "$DEVICES" -ge 2 ]; then
    place local
    # `-ts 1/1 -dev <the local arch's devices>`: the arm runs a TENSOR split, and without an explicit pair the
    # scheduler picks devices itself -- measured on a two-library box, it picks one served device, no comm domain is
    # created, and the arm then graded the default chain while reporting FAIL (arm 8 has always passed them).
    a9_devs="$(dev_names "$WORK/a1.dev" | head -n "$DEVICES" | paste -sd, -)"
    env -u ROCR_VISIBLE_DEVICES env -u ROCR_VISIBLE_DEVICES HIP_VISIBLE_DEVICES="$GPU" GGML_CUDA_AR_MODULE=0 GGML_CUDA_AR_COMM_STREAM=1 timeout 1200 "$WORK/llama-cli" \
        -m "$MODEL" -ngl 99 -c 2048 -fit off -p "The capital of France is" -n 8 \
        --seed 42 --temp 0 --no-display-prompt --single-turn -sm tensor -ts 1/1 -dev "$a9_devs" > "$WORK/a9.txt" 2>&1
    a9_rc=$?
    env -u ROCR_VISIBLE_DEVICES env -u ROCR_VISIBLE_DEVICES HIP_VISIBLE_DEVICES="$GPU" GGML_CUDA_AR_MODULE=0 GGML_CUDA_AR_COMM_STREAM=1 GGML_CUDA_AR_MIXED_CE=0 timeout 1200 \
        "$WORK/llama-cli" -m "$MODEL" -ngl 99 -c 2048 -fit off -p "The capital of France is" -n 8 \
        --seed 42 --temp 0 --no-display-prompt --single-turn -sm tensor -ts 1/1 -dev "$a9_devs" > "$WORK/a9.off.txt" 2>&1
    a9_orc=$?
    env -u ROCR_VISIBLE_DEVICES env -u ROCR_VISIBLE_DEVICES HIP_VISIBLE_DEVICES="$GPU" GGML_CUDA_AR_MODULE=0 GGML_CUDA_AR_COMM_STREAM=1 timeout 1200 "$WORK/llama-cli" \
        -m "$MODEL" -ngl 99 -c 2048 -fit off -p "The capital of France is" -n 4 \
        --seed 42 --temp 0 --no-display-prompt --single-turn -sm tensor -ts 1/1 -dev "$a9_devs" -lv 4 > "$WORK/a9.census.txt" 2>&1
    a9_crc=$?
    env -u ROCR_VISIBLE_DEVICES env -u ROCR_VISIBLE_DEVICES HIP_VISIBLE_DEVICES="$GPU" GGML_CUDA_AR_MODULE=0 GGML_CUDA_AR_COMM_STREAM=1 GGML_CUDA_AR_MIXED_CE=0 timeout 1200 \
        "$WORK/llama-cli" -m "$MODEL" -ngl 99 -c 2048 -fit off -p "The capital of France is" -n 4 \
        --seed 42 --temp 0 --no-display-prompt --single-turn -sm tensor -ts 1/1 -dev "$a9_devs" -lv 4 > "$WORK/a9.off.census.txt" 2>&1
    a9_ocrc=$?
    env -u ROCR_VISIBLE_DEVICES env -u ROCR_VISIBLE_DEVICES HIP_VISIBLE_DEVICES="$GPU" GGML_CUDA_AR_MODULE=0 GGML_CUDA_AR_COMM_STREAM=1 GGML_CUDA_AR_MIXED_CE_WIRE=fp32 \
        timeout 1200 "$WORK/llama-cli" -m "$MODEL" -ngl 99 -c 2048 -fit off -p "The capital of France is" -n 4 \
        --seed 42 --temp 0 --no-display-prompt --single-turn -sm tensor -ts 1/1 -dev "$a9_devs" -lv 4 > "$WORK/a9.fp32.txt" 2>&1
    a9_frc=$?
    a9_th="$(text_hash "$WORK/a9.txt" 2>/dev/null || echo unknown)"
    a9_oth="$(text_hash "$WORK/a9.off.txt" 2>/dev/null || echo unknown)"
    a9_comm="$(grep -c 'mixed-architecture comm domain' "$WORK/a9.census.txt")"
    a9_served="$(grep -cE 'allreduce_mixed_ce: census:' "$WORK/a9.census.txt")"
    a9_ranks="$(sed -n 's/.*census: call [0-9]*, \([0-9][0-9]*\) rank(s).*/\1/p' "$WORK/a9.census.txt" | head -1)"
    a9_wire="$(grep -m1 -oE '(bf16|fp32) wire' "$WORK/a9.census.txt")"
    a9_offwrap="$(grep -c 'GGML_CUDA_AR_MIXED_CE=0 --' "$WORK/a9.off.census.txt")"
    a9_offserved="$(grep -cE 'allreduce_mixed_ce: census:' "$WORK/a9.off.census.txt")"
    a9_fp32="$(grep -m1 -oE 'fp32 wire' "$WORK/a9.fp32.txt")"
    a9_modoff="$(grep -c 'GGML_CUDA_AR_MODULE=0 -- the collective module is disabled' "$WORK/a9.census.txt")"
    a9_module="$(grep -c 'transport=multi-ar' "$WORK/a9.census.txt")"
    if [ "$a9_rc" -ne 0 ] || [ "$a9_orc" -ne 0 ] || [ "$a9_crc" -ne 0 ] || [ "$a9_ocrc" -ne 0 ] || [ "$a9_frc" -ne 0 ]; then
        fail "arm 9 mixedce: exit $a9_rc/$a9_orc/$a9_crc/$a9_ocrc/$a9_frc with GGML_CUDA_AR_COMM_STREAM=1 on $DEVICES device(s)"
    elif [ "$a9_comm" -eq 0 ] || [ "$a9_served" -eq 0 ]; then
        fail "arm 9 mixedce: the comm domain was NOT created, or served no call -- vacuous, the arm graded the default chain"
    elif [ "$a9_th" != "$H" ]; then
        fail "arm 9 mixedce: text changed ($a9_th != $H) -- mixedce's bf16 wire must read the default chain's text"
    elif [ "$a9_oth" != "$H" ]; then
        fail "arm 9 mixedce: the butterfly control read $a9_oth != $H -- the kill switch is not a like-for-like control"
    elif [ "$a9_offwrap" -eq 0 ] || [ "$a9_offserved" -ne 0 ]; then
        fail "arm 9 mixedce: GGML_CUDA_AR_MIXED_CE=0 printed $a9_offserved mixedce census line(s) (its own line: $a9_offwrap) -- the kill switch is not non-vacuous"
    elif [ "${a9_ranks:-0}" -ne "$DEVICES" ]; then
        fail "arm 9 mixedce: the census names ${a9_ranks:-?} rank(s), expected $DEVICES"
    elif [ "$a9_modoff" -eq 0 ] || [ "$a9_module" -ne 0 ]; then
        fail "arm 9 mixedce: the census does not show GGML_CUDA_AR_MODULE=0 taking (its own line: $a9_modoff, transport=multi-ar lines: $a9_module) -- this arm would be grading the module"
    elif [ -z "$a9_fp32" ]; then
        fail "arm 9 mixedce: GGML_CUDA_AR_MIXED_CE_WIRE=fp32 never reached the arm -- the census names no fp32 wire, so the wire control is inert"
    else
        echo "  PASS arm 9 mixedce: $a9_ranks rank(s) of one library, $a9_wire, text $a9_th == $H,"
        echo "       kill switch non-vacuous (0 censuses under =0, its own line present), wire control reaches fp32,"
        echo "       and GGML_CUDA_AR_MODULE=0 keeps the module out of this arm's path (its own line present, no multi-ar)"
        echo "       (this arm grades the ARITHMETIC: arm 8 is the one that reaches the per-rank public API)"
    fi
else
    echo "  SKIP arm 9 mixedce: needs 2 devices of the local arch (--devices 2 --gpu 0,1), never PASSed unproven"
fi

# ---- arm 10: the TRANSPORT LADDER of a mixed split (issue #453) --------------------------------------
# Arm 8 grades whichever transport the build chose.  This arm grades the CHOICE itself, one run per rung, and it
# is the arm that makes "the module is loaded but does not serve" a FAILURE rather than a silent pass:
#   present   the module is where the loader looks            -> transport=multi-ar, mixedce serves NOTHING
#   absent    the module file is renamed away                 -> transport=mixedce, mixedce DOES serve
#   override  GGML_CUDA_AR_MODULE names a file that is not    -> transport=mixedce, the census names the path
#             there (the same rung WITHOUT touching the tree)
#   kill      GGML_CUDA_AR_MIXED_CE=0                         -> NO comm domain at all (the butterfly)
# No text is asserted, for arm 8's reason: a mixed pair's greedy text is not reproducible across starts.  Every
# rung must LOAD and DECODE, and each is graded on its own census line.  The ladder is non-vacuous at both ends:
# rung 1 and rung 2 must read DIFFERENT transports, and the kill rung must create no domain at all.
if [ "$a8_supported" -ne 1 ]; then
    echo "  SKIP arm 10 transport: arm 8's premise does not hold on this box (no supported mixed split: see arm 8/11)"
elif [ -n "${SECOND_LIB:-}" ] && [ -n "${a7_served:-}" ] && [ -n "${a7_unserved:-}" ]; then
    a10_module="$WORK/libggml-multi-ar.so"
    if [ ! -f "$a10_module" ]; then
        echo "  SKIP arm 10 transport: no collective module ($(basename "$a10_module")) in this build view -- a build"
        echo "       without it exercises the fallback only, which arm 8 already grades"
    else
        a10_devs="$a7_served,$a7_unserved"
        # arm 9 replaced the view with one library: put BOTH back, and leave the module where it was
        rm -f "$WORK"/libggml-hip*
        cp -L "$LOCAL_LIB"  "$WORK/libggml-hip-$LOCAL_ARCH.so"
        cp -L "$SECOND_LIB" "$WORK/libggml-hip-$SECOND_ARCH.so"
        place_probe
        a10_run() { # $1 = log, $2.. = the run's environment
            local log="$1"; shift
            # LLAMA_TENSOR_SPLIT_ALLOW_INTEGRATED=1: arm 8's reason -- the r490 guard refuses an INTEGRATED
            # secondary rank by default, and this arm grades the TRANSPORT of that shape (arm 11 grades the refusal)
            env -u HIP_VISIBLE_DEVICES -u ROCR_VISIBLE_DEVICES HSA_DISABLE_COREDUMP_ON_EXCEPTION=1 \
                LLAMA_TENSOR_SPLIT_ALLOW_INTEGRATED=1 "$@" timeout 1200 "$WORK/llama-cli" -m "$MODEL" -ngl 99 \
                -c 2048 -fit off -p "The capital of France is" -n 4 --seed 42 --temp 0 \
                --no-display-prompt --single-turn -sm tensor -ts 1/1 -dev "$a10_devs" -lv 4 > "$log" 2>&1
            echo $?
        }
        a10_prc="$(a10_run "$WORK/a10.present.txt")"
        mv "$a10_module" "$a10_module.absent" || fail "arm 10 transport: cannot rename the module away ($a10_module)"
        a10_arc="$(a10_run "$WORK/a10.absent.txt")"
        mv "$a10_module.absent" "$a10_module"   # restore BEFORE anything else can fail
        a10_orc="$(a10_run "$WORK/a10.override.txt" GGML_CUDA_AR_MODULE=/nonexistent/libggml-multi-ar.so)"
        a10_krc="$(a10_run "$WORK/a10.kill.txt" GGML_CUDA_AR_MIXED_CE=0)"
        a10_p="$(grep -m1 'mixed-architecture comm domain' "$WORK/a10.present.txt")"
        a10_a="$(grep -m1 'mixed-architecture comm domain' "$WORK/a10.absent.txt")"
        a10_o="$(grep -m1 'mixed-architecture comm domain' "$WORK/a10.override.txt")"
        a10_p_tr="$(sed -n 's/.*transport=\([a-z-]*\).*/\1/p' <<<"$a10_p")"
        a10_a_tr="$(sed -n 's/.*transport=\([a-z-]*\).*/\1/p' <<<"$a10_a")"
        a10_o_tr="$(sed -n 's/.*transport=\([a-z-]*\).*/\1/p' <<<"$a10_o")"
        a10_p_mce="$(grep -cE 'allreduce_mixed_ce: census:' "$WORK/a10.present.txt")"
        a10_a_mce="$(grep -cE 'allreduce_mixed_ce: census:' "$WORK/a10.absent.txt")"
        a10_o_mce="$(grep -cE 'allreduce_mixed_ce: census:' "$WORK/a10.override.txt")"
        a10_p_decl="$(grep -c 'the collective module declined' "$WORK/a10.present.txt")"
        a10_o_path="$(grep -c '/nonexistent/libggml-multi-ar.so' "$WORK/a10.override.txt")"
        a10_k_kill="$(grep -c 'GGML_CUDA_AR_MIXED_CE=0 --' "$WORK/a10.kill.txt")"
        a10_k_dom="$(grep -c 'mixed-architecture comm domain' "$WORK/a10.kill.txt")"
        a10_k_mce="$(grep -cE 'allreduce_mixed_ce: census:' "$WORK/a10.kill.txt")"
        a10_abort="$(cat "$WORK"/a10.*.txt | grep -c 'GGML_ASSERT\|GGML_ABORT\|invalid device function\|unsupported type')"
        if [ "$a10_abort" -ne 0 ]; then
            fail "arm 10 transport: a rung aborted -- $(cat "$WORK"/a10.*.txt | grep -m1 'GGML_ASSERT\|GGML_ABORT\|invalid device function\|unsupported type')"
        elif [ "$a10_prc" -ne 0 ] || [ "$a10_arc" -ne 0 ] || [ "$a10_orc" -ne 0 ] || [ "$a10_krc" -ne 0 ]; then
            fail "arm 10 transport: exit status present=$a10_prc absent=$a10_arc override=$a10_orc kill=$a10_krc (every rung must decode)"
        elif [ "$a10_p_tr" != multi-ar ]; then
            fail "arm 10 transport: with the module present the census reads transport='${a10_p_tr:-none}', expected multi-ar -- the default discovery path did not find $(basename "$a10_module")"
        elif [ "$a10_p_mce" -ne 0 ] || [ "$a10_p_decl" -ne 0 ]; then
            fail "arm 10 transport: transport=multi-ar, but $a10_p_mce mixedce census line(s) and $a10_p_decl decline(s) -- the module was loaded and did NOT serve (a loaded-but-idle module must never pass)"
        elif [ "$a10_a_tr" != mixedce ] || [ "$a10_a_mce" -eq 0 ]; then
            fail "arm 10 transport: with the module renamed away the census reads transport='${a10_a_tr:-none}' and $a10_a_mce mixedce census line(s) -- the fallback did not take over"
        elif [ "$a10_o_tr" != mixedce ] || [ "$a10_o_mce" -eq 0 ] || [ "$a10_o_path" -eq 0 ]; then
            fail "arm 10 transport: GGML_CUDA_AR_MODULE overrode transport to '${a10_o_tr:-none}' ($a10_o_mce mixedce census, $a10_o_path path line(s)) -- the override branch is not the absent-module rung"
        elif [ "$a10_k_kill" -eq 0 ] || [ "$a10_k_dom" -ne 0 ] || [ "$a10_k_mce" -ne 0 ]; then
            fail "arm 10 transport: GGML_CUDA_AR_MIXED_CE=0 printed $a10_k_dom comm-domain and $a10_k_mce mixedce census line(s) (its own line: $a10_k_kill) -- the non-vacuity rung is not inert"
        else
            echo "  PASS arm 10 transport: present -> transport=$a10_p_tr (0 mixedce censuses, 0 declines),"
            echo "       renamed away -> transport=$a10_a_tr ($a10_a_mce censuses), path override -> transport=$a10_o_tr,"
            echo "       GGML_CUDA_AR_MIXED_CE=0 -> no comm domain (0 domain lines, 0 censuses, the butterfly)"
            echo "       every rung loaded and decoded; text NOT graded (arm 8's reason, README sec 7.5)"
        fi
    fi
else
    echo "  SKIP arm 10 transport: needs arm 8's two-library box, never PASSed unproven"
fi

# ---- arm 11: an INTEGRATED rank of a row split is REFUSED (TODO #455) --------------------------
# A row (`-sm tensor`) split that puts an INTEGRATED (APU) device in a SECONDARY rank faults in a split
# prefill on the box this was measured on: `mul_mat_q` on the APU rank stores past its compute buffer into
# process memory the GPU holds no mapping for (`HSA_STATUS_ERROR_MEMORY_FAULT`), 3 of 5 fresh processes at
# `-ub 64`, on Q8_0 and IQ3_S alike, and 4 of 4 with `HIP_LAUNCH_BLOCKING=1`.  It is not the delivery's
# peer-copy admission, its transports, its graphs, its fusions, its async input or its pinned memory (all
# refuted on that record, `INVARIANTS.md` r490), so the loader REFUSES the shape by default and offers
# `-sm layer`.  This arm is the instrument for that rule, and it grades FOUR things, none by text:
#   * the box can construct the shape at all: an allow-override probe must name an INTEGRATED device as rank 1.
#     Without it the arm SKIPs -- a box whose second rank is discrete has nothing to grade, and a silent pass
#     there would claim coverage this gate does not have.
#   * the DEFAULT path refuses: non-zero exit AND the refusal naming `-sm layer` AND no GPU fault in the log.
#   * the override is not vacuous: with `LLAMA_TENSOR_SPLIT_ALLOW_INTEGRATED=1` the same command LOADS (exit 0)
#     and prints the allow line -- so the refusal is the guard, not a broken command line.
#   * the control still works: `-sm layer` over the same two devices loads, exit 0, and carries no guard line.
# Every run is LOAD-ONLY (`-n 0 --no-warmup`): the defect is in prefill, so a load is what this arm may run.
# The faulting shape is never executed here, deliberately -- running it would fault the box, not grade it.
if [ -n "${SECOND_LIB:-}" ]; then
    rm -f "$WORK"/libggml-hip*
    cp -L "$LOCAL_LIB"  "$WORK/libggml-hip-$LOCAL_ARCH.so"
    cp -L "$SECOND_LIB" "$WORK/libggml-hip-$SECOND_ARCH.so"
    place_probe
    enumerate_all "$WORK/a11.dev"
    a11_names="$(dev_names "$WORK/a11.dev")"
    a11_n="$(devices "$WORK/a11.dev")"
    a11_run() { # $1 = log, $2 = dev list, $3 = env assignment or "", $4.. = CLI args
        local log="$1" devs="$2" senv="$3"; shift 3
        env -u HIP_VISIBLE_DEVICES -u ROCR_VISIBLE_DEVICES HSA_DISABLE_COREDUMP_ON_EXCEPTION=1 ${senv} \
            timeout 600 "$WORK/llama-cli" -m "$MODEL" -ngl 99 \
            -c 256 -n 0 --no-warmup -p x --seed 42 --temp 0 -lv 4 -dev "$devs" "$@" > "$log" 2>&1
        echo $?
    }
    # which ORDER puts an INTEGRATED device at rank 1?  The probe runs the shape under the override, so it can
    # only say so; it never executes a prefill (load-only) and it must load (exit 0) or the arm is unbuildable.
    a11_devs=""
    a11_prc=1
    if [ "$a11_n" -eq 2 ]; then
        for a11_try in "$(sed -n 1p <<<"$a11_names"),$(sed -n 2p <<<"$a11_names")" \
                        "$(sed -n 2p <<<"$a11_names"),$(sed -n 1p <<<"$a11_names")"; do
            a11_prc="$(a11_run "$WORK/a11.probe.txt" "$a11_try" LLAMA_TENSOR_SPLIT_ALLOW_INTEGRATED=1 -sm tensor -ts 1/1)"
            if [ "$a11_prc" -eq 0 ] && grep -q 'rank 1 (.*) of this row split is an INTEGRATED device' "$WORK/a11.probe.txt"; then
                a11_devs="$a11_try"
                break
            fi
            a11_prc=1
        done
    fi
    if [ -z "$a11_devs" ]; then
        echo "  SKIP arm 11 igpu-rank: this box offers no UNVALIDATED INTEGRATED device as a SECOND rank of a row"
        echo "       split ($a11_n visible device(s)) -- the arm is never PASSed unproven"
    else
        a11_rrc="$(a11_run "$WORK/a11.refuse.txt" "$a11_devs" "" -sm tensor -ts 1/1)"
        a11_arc="$(a11_run "$WORK/a11.allow.txt"  "$a11_devs" LLAMA_TENSOR_SPLIT_ALLOW_INTEGRATED=1 -sm tensor -ts 1/1)"
        a11_lrc="$(a11_run "$WORK/a11.layer.txt"  "$a11_devs" "" -sm layer -ts 1/1)"
        a11_refusal="$(grep -c 'does not validate as a split rank, and it is not supported as a SECONDARY rank' "$WORK/a11.refuse.txt")"
        a11_refuse_smlayer="$(grep -c 'use -sm layer with the same -dev/--tensor-split' "$WORK/a11.refuse.txt")"
        a11_refuse_allow="$(grep -c 'LLAMA_TENSOR_SPLIT_ALLOW_INTEGRATED=1 to run it anyway' "$WORK/a11.refuse.txt")"
        a11_allow_line="$(grep -c 'running it anyway' "$WORK/a11.allow.txt")"
        a11_allow_refusal="$(grep -c 'does not validate as a split rank, and it is not supported as a SECONDARY rank' "$WORK/a11.allow.txt")"
        a11_layer_guard="$(grep -c 'of this row split is an INTEGRATED device' "$WORK/a11.layer.txt")"
        # the RUNTIME fault lines only: the guard's own message names `HSA_STATUS_ERROR_MEMORY_FAULT` on purpose,
        # so matching the bare string graded the refusal text as a fault (found on this gate's first r490 run).
        a11_gpufault="$(cat "$WORK"/a11.*.txt | grep -c 'Queue error - HSA_STATUS_ERROR_MEMORY_FAULT\|Memory access fault by GPU node\|an illegal memory access')"
        if [ "$a11_gpufault" -ne 0 ]; then
            fail "arm 11 igpu-rank: a load-only run FAULTED the GPU ($a11_gpufault line(s)) -- the guard must refuse before any split work: $(grep -m1 'Queue error - HSA_STATUS_ERROR_MEMORY_FAULT\|Memory access fault by GPU node\|an illegal memory access' "$WORK"/a11.*.txt)"
        elif [ "$a11_rrc" -eq 0 ]; then
            fail "arm 11 igpu-rank: the default path ACCEPTED an INTEGRATED secondary rank of a row split (exit 0) -- the r490 guard did not fire (TODO #455)"
        elif [ "$a11_refusal" -eq 0 ]; then
            fail "arm 11 igpu-rank: the default path failed (exit $a11_rrc) without naming the INTEGRATED rank -- an unrelated failure, not the guard"
        elif [ "$a11_refuse_smlayer" -eq 0 ] || [ "$a11_refuse_allow" -eq 0 ]; then
            fail "arm 11 igpu-rank: the refusal does not offer the ways forward (-sm layer: $a11_refuse_smlayer, the override: $a11_refuse_allow)"
        elif [ "$a11_arc" -ne 0 ] || [ "$a11_allow_line" -eq 0 ] || [ "$a11_allow_refusal" -ne 0 ]; then
            fail "arm 11 igpu-rank: LLAMA_TENSOR_SPLIT_ALLOW_INTEGRATED=1 did not take the override (exit $a11_arc, allow line(s) $a11_allow_line, refusal line(s) $a11_allow_refusal) -- the arm is vacuous without it"
        elif [ "$a11_lrc" -ne 0 ] || [ "$a11_layer_guard" -ne 0 ]; then
            fail "arm 11 igpu-rank: the -sm layer control did not load cleanly (exit $a11_lrc, $a11_layer_guard guard line(s))"
        else
            echo "  PASS arm 11 igpu-rank: -dev $a11_devs -sm tensor REFUSED (exit $a11_rrc) naming the INTEGRATED"
            echo "       rank, -sm layer and the override; the override loads (exit 0, its own line);"
            echo "       -sm layer over the same two devices loads (exit 0) with no guard line; no GPU fault on any run"
        fi
    fi
else
    echo "  SKIP arm 11 igpu-rank: needs the two-library view arm 8 uses (--second-lib), never PASSed unproven"
fi

echo
if [ "$FAILED" -ne 0 ]; then
    echo "FAIL: at least one arm failed"
    exit 1
fi
echo "OK: arch variants -- one library per arch, the device table excludes foreign devices, the loader opens"
echo "    only what the arch probe asks for, the plain-name fallback still works, two libraries that serve"
echo "    devices side by side expose unique, selectable device names, a filtered table whose served device is"
echo "    not runtime ordinal 0 decodes instead of aborting, a mixed-library tensor split is served by the"
echo "    transport its census names (the module with mixedce as the fallback) with a non-vacuous kill switch,"
echo "    the transport ladder flips with the module's presence and is inert without it, mixedce's"
echo "    arithmetic reads the default chain's text, and an UNVALIDATED INTEGRATED secondary rank of a row split is"
echo "    refused by default with its override and its -sm layer control proved (TODO #455)."
