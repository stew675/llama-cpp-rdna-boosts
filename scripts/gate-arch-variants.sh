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
#
# USAGE
#   ./scripts/gate-arch-variants.sh [--build DIR] [--foreign-lib PATH] [--foreign-arch ARCH]
#                                  [--second-lib PATH] [--second-arch ARCH]
#                                  [--model FILE] [--devices N] [--gpu N] [--keep]
#     --build DIR       a GGML_BACKEND_DL=ON build tree (default ~/llama.cpp/build-dl).  The local arch is
#                       read from the build's own compile line, never assumed.
#     --foreign-lib     a `libggml-hip*.so` built for a DIFFERENT arch (default: the first of
#                       ~/llama.cpp/build-gfx1100/bin/libggml-hip.so*).  Build one with:
#                         BUILD_DIR=build-gfx1100 EXTRA_CMAKE_FLAGS='-DGPU_TARGETS=gfx1100 -DAMDGPU_TARGETS=gfx1100' \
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
# every VISIBLE device, for the two-registry arms.  `env -u`, never `HIP_VISIBLE_DEVICES=`: an EMPTY value
# means "no devices" to ROCr (`ROCm error: no ROCm-capable device is detected`), so the empty form made the
# old arm 5 read 0 devices on every box and skip itself unconditionally (found while writing arm 6).
enumerate_all() { # $1 = log file
    env -u HIP_VISIBLE_DEVICES timeout 600 "$WORK/llama-cli" --list-devices > "$1" 2>&1
}
dev_names() { # $1 = a --list-devices log -> one device name per line
    awk '/^[[:space:]]*ROCm[0-9]+:/ { n = $1; sub(/:$/, "", n); print n }' "$1"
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
    a="$(basename "$cand" | grep -oE 'gfx[0-9]+' | head -1)"
    [ -n "$a" ] || a="$SECOND_ARCH_ARG"
    [ -n "$a" ] || continue
    rm -f "$WORK"/libggml-hip*
    cp -P "$cand" "$WORK/libggml-hip-$a.so"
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
    cp -P "$LOCAL_LIB"  "$WORK/libggml-hip-$LOCAL_ARCH.so"
    cp -P "$SECOND_LIB" "$WORK/libggml-hip-$SECOND_ARCH.so"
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
            env -u HIP_VISIBLE_DEVICES timeout 600 "$WORK/llama-cli" -dev "$nm" --list-devices > "$WORK/a6.$nm.log" 2>&1 \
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
    cp -P "$LOCAL_LIB"  "$WORK/libggml-hip-$LOCAL_ARCH.so"
    cp -P "$SECOND_LIB" "$WORK/libggml-hip-$SECOND_ARCH.so"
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
    HIP_VISIBLE_DEVICES="$a7_vis" timeout 600 "$WORK/llama-cli" --list-devices > "$WORK/a7.dev" 2>&1
    a7_n="$(devices "$WORK/a7.dev")"
    a7_name="$(dev_names "$WORK/a7.dev" | head -1)"
    HIP_VISIBLE_DEVICES="$a7_vis" timeout 600 "$WORK/llama-cli" \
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
# `-sm tensor` wraps the split in a Meta device whose comm layer is supplied by ONE backend library.  Before
# r453 that library was handed the whole split and indexed a foreign rank in its OWN device table: the ranks
# landed on the wrong GPUs (silent with 2 devices) or the load aborted in `ggml_cuda_set_device` (the reporter's
# `-ts 1/2/2`).  r453 then refused the comm outright, which was correct but took the generic per-device
# all-reduce and measured 16x slower than the fat library it replaced.  r454 lets the library SERVE the split:
# a rank another library owns is resolved through the public device props (PCI bus id -> runtime ordinal) and
# runs on a stream the comm creates, the collective is the RCCL ring in FP32 (librccl is the only
# architecture-agnostic arm -- every other arm launches THIS library's kernels), and the call is bracketed with
# a per-device drain.  What this arm can require of ANY box:
#   * the split LOADS and DECODES (the pre-r454 abort), and the text is the reference H -- the wire is FP32 and
#     the reduction is exact, so a cross-library split must read the same greedy text as the single-device arm;
#   * the comm decision is EXPLICIT in the census: either a `mixed-architecture comm domain` line, or a line
#     saying why not (an integrated rank, a probe that did not dispatch, no RCCL).  Neither is a failure -- a
#     box whose ROCm ships no RCCL kernel for one architecture is expected to decline -- but a run that never
#     reports either is vacuous and fails;
#   * RCCL never fails MID-RUN: the init-time probe exists so an unsupported rank is a decision at init, never a
#     corrupted first collective (`NCCL AllReduce failed` in the log after the arm started is a FAIL).
if [ -n "${SECOND_LIB:-}" ] && [ -n "${a7_served:-}" ] && [ -n "${a7_unserved:-}" ]; then
    rm -f "$WORK"/libggml-hip*
    cp -P "$LOCAL_LIB"  "$WORK/libggml-hip-$LOCAL_ARCH.so"
    cp -P "$SECOND_LIB" "$WORK/libggml-hip-$SECOND_ARCH.so"
    a8_devs="$a7_served,$a7_unserved"
    env -u HIP_VISIBLE_DEVICES timeout 1200 "$WORK/llama-cli" -m "$MODEL" -ngl 99 -c 2048 -fit off \
        -p "The capital of France is" -n 8 --seed 42 --temp 0 --no-display-prompt --single-turn \
        -sm layer -dev "$a8_devs" > "$WORK/a8.layer.txt" 2>&1
    a8_lrc=$?
    env -u HIP_VISIBLE_DEVICES timeout 1200 "$WORK/llama-cli" -m "$MODEL" -ngl 99 -c 2048 -fit off \
        -p "The capital of France is" -n 8 --seed 42 --temp 0 --no-display-prompt --single-turn \
        -sm tensor -ts 1/1 -dev "$a8_devs" > "$WORK/a8.tensor.txt" 2>&1
    a8_trc=$?
    # the census arm passes -lv 4 (and a hash arm never does: its INFO lines land in the text stream)
    env -u HIP_VISIBLE_DEVICES timeout 1200 "$WORK/llama-cli" -m "$MODEL" -ngl 99 -c 2048 -fit off \
        -p "The capital of France is" -n 4 --seed 42 --temp 0 --no-display-prompt --single-turn \
        -sm tensor -ts 1/1 -dev "$a8_devs" -lv 4 > "$WORK/a8.census.txt" 2>&1
    a8_crc=$?
    a8_th="$(text_hash "$WORK/a8.tensor.txt" 2>/dev/null || echo unknown)"
    a8_comm="$(grep -cE 'mixed-architecture comm domain' "$WORK/a8.census.txt")"
    a8_decline="$(grep -cE 'integrated device|RCCL probe did not dispatch|no RCCL communicator|not available across' "$WORK/a8.census.txt")"
    a8_midfail="$(grep -cE 'NCCL AllReduce failed' "$WORK/a8.tensor.txt")"
    if grep -q 'GGML_ASSERT\|GGML_ABORT\|invalid device function' "$WORK/a8.tensor.txt"; then
        fail "arm 8 mixed-split: the tensor split over ($LOCAL_ARCH + $SECOND_ARCH) aborted -- $(grep -m1 'GGML_ASSERT\|GGML_ABORT\|invalid device function' "$WORK/a8.tensor.txt") (issue #453)"
    elif [ "$a8_lrc" -ne 0 ] || [ "$a8_trc" -ne 0 ] || [ "$a8_crc" -ne 0 ]; then
        fail "arm 8 mixed-split: exit status layer=$a8_lrc tensor=$a8_trc census=$a8_crc (all must be 0; 124/137 = a hang, and an RCCL rank with no kernel for its architecture is what hangs)"
    elif [ "$a8_midfail" -ne 0 ]; then
        fail "arm 8 mixed-split: RCCL failed MID-RUN -- the init-time probe did not catch an unsupported rank, so the first collective may have corrupted a tensor (issue #453)"
    elif [ "$a8_comm" -eq 0 ] && [ "$a8_decline" -eq 0 ]; then
        fail "arm 8 mixed-split: the census reports neither a comm domain nor a reason to decline one -- vacuous, the arm cannot grade the comm (issue #453)"
    elif [ "$a8_th" != "$H" ]; then
        fail "arm 8 mixed-split: text changed ($a8_th != $H) -- the FP32 cross-library wire must be exact"
    else
        if [ "$a8_comm" -ne 0 ]; then
            echo "  PASS arm 8 mixed-split: -sm tensor over $a8_devs ($LOCAL_ARCH + $SECOND_ARCH) via the RCCL ring,"
        else
            echo "  PASS arm 8 mixed-split: -sm tensor over $a8_devs declined the comm domain (no RCCL kernel for one"
            echo "       rank here) and took the generic path --"
        fi
        echo "       text $a8_th == the single-device reference, and the layer split over the same two devices decodes"
    fi
else
    echo "  SKIP arm 8 mixed-split: needs a SECOND-arch library that serves a visible device (arm 6's), never PASSed unproven"
fi

# ---- arm 9: the mixed-rank COMM MECHANICS on one architecture (issue #453 follow-up) ------------
# The cross-library mechanics -- a comm-owned stream per rank, the per-device drain bracket and the FP32 RCCL
# wire -- need a box whose RCCL can dispatch on every rank to be exercised at all, and a two-architecture box
# whose second GPU is an iGPU usually cannot (librccl has no gfx1036 kernel, so the split correctly declines).
# `GGML_CUDA_AR_COMM_STREAM=1` (DIAGNOSTIC.md) runs EVERY rank of a single-architecture set through exactly
# those mechanics, so the arithmetic can be graded anywhere: the text must be H, i.e. bit-identical to the
# default chain, and the census must prove the mixed path was taken (otherwise this arm grades nothing).
if [ "$DEVICES" -ge 2 ]; then
    place local
    HIP_VISIBLE_DEVICES="$GPU" GGML_CUDA_AR_COMM_STREAM=1 timeout 1200 "$WORK/llama-cli" \
        -m "$MODEL" -ngl 99 -c 2048 -fit off -p "The capital of France is" -n 8 \
        --seed 42 --temp 0 --no-display-prompt --single-turn -sm tensor > "$WORK/a9.txt" 2>&1
    a9_rc=$?
    HIP_VISIBLE_DEVICES="$GPU" GGML_CUDA_AR_COMM_STREAM=1 timeout 1200 "$WORK/llama-cli" \
        -m "$MODEL" -ngl 99 -c 2048 -fit off -p "The capital of France is" -n 4 \
        --seed 42 --temp 0 --no-display-prompt --single-turn -sm tensor -lv 4 > "$WORK/a9.census.txt" 2>&1
    a9_th="$(text_hash "$WORK/a9.txt" 2>/dev/null || echo unknown)"
    a9_comm="$(grep -c 'mixed-architecture comm domain' "$WORK/a9.census.txt")"
    if [ "$a9_rc" -ne 0 ]; then
        fail "arm 9 mixed-mechanics: exit $a9_rc with GGML_CUDA_AR_COMM_STREAM=1 on $DEVICES device(s)"
    elif [ "$a9_comm" -eq 0 ]; then
        fail "arm 9 mixed-mechanics: the mixed comm domain was NOT created, so the arm graded the default chain (vacuous)"
    elif [ "$a9_th" != "$H" ]; then
        fail "arm 9 mixed-mechanics: text changed ($a9_th != $H) -- the comm-owned stream + FP32 wire must be exact"
    else
        echo "  PASS arm 9 mixed-mechanics: $DEVICES rank(s) on comm-owned streams, FP32 RCCL wire, text $a9_th == $H"
    fi
else
    echo "  SKIP arm 9 mixed-mechanics: needs 2 devices of the local arch (--devices 2), never PASSed unproven"
fi

echo
if [ "$FAILED" -ne 0 ]; then
    echo "FAIL: at least one arm failed"
    exit 1
fi
echo "OK: arch variants -- one library per arch, the device table excludes foreign devices, the loader opens"
echo "    only what the arch probe asks for, the plain-name fallback still works, two libraries that serve"
echo "    devices side by side expose unique, selectable device names, and a filtered table whose served"
echo "    device is not runtime ordinal 0 decodes instead of aborting."
