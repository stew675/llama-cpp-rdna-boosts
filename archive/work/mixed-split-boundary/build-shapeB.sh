#!/usr/bin/env bash
# wip/mixed-split-boundary/build-shapeB.sh -- build SHAPE B (one backend library per architecture) plus the
# cross-architecture collective module, from one campaign tree, and install the variant names the loader expects.
#
# WHY A SCRIPT AND NOT A LINE IN THE README: a mixed run's comm layer is hosted by the library that owns the FIRST
# device, and the module is opened from NEXT TO that library.  Three artefacts therefore have to be current at the
# same time or an arm silently grades the previous build -- the trap that cost the archived campaign two rebuild
# cycles, and a third when the module landed (archive/work/mixed-ce-allreduce/README.md sec 13.0, 14.2 finding (f)).
# This script builds all three and refuses to install anything after a failed build.
#
# It does NOT touch the shape-A reference build (`~/llama.cpp/build-rocm`): the whole point of this campaign is to
# compare a mixed pair against a fat 2-arch library, and a rebuilt reference is not a reference.
#
# usage:
#   build-shapeB.sh [--build] [--install] [--check]
#     --build     configure + build build-dl (gfx1201), build-gfx1100 (gfx1100) and build-multi-ar (both)
#     --install   copy the variant names + the module into build-dl/bin
#     --check     print what the build views currently carry (arch list, module arches, install state)
#
# env: LLAMA (tree, default ~/llama-split), ROCM (default /opt/rocm-10.2.0-gfx120X), JOBS (default 16),
#      LOCAL_ARCH (gfx1201), SECOND_ARCH (gfx1100)
set -euo pipefail

LLAMA="${LLAMA:-$HOME/llama-split}"
ROCM="${ROCM:-/opt/rocm-10.2.0-gfx120X}"
JOBS="${JOBS:-16}"
LOCAL_ARCH="${LOCAL_ARCH:-gfx1201}"
SECOND_ARCH="${SECOND_ARCH:-gfx1100}"
LOCAL_BUILD="${LOCAL_BUILD:-$LLAMA/build-dl}"
SECOND_BUILD="${SECOND_BUILD:-$LLAMA/build-$SECOND_ARCH}"
MODULE_BUILD="${MODULE_BUILD:-$LLAMA/build-multi-ar}"
HIPCXX="$ROCM/lib/llvm/bin/clang"
ISYSTEM="-isystem$ROCM/include"

die() { echo "FAIL: $*" >&2; exit 1; }

# The include-order guard from ~/bin/build-llama-rocm, repeated here because this script configures cmake itself.
# Without it clang's own --hip-path puts /usr/include (Fedora's ROCm 7.1) in front of the 10.2 headers and the
# build either fails loudly (10.2) or silently compiles the wrong headers (7.14) -- a whole campaign was graded
# against the wrong headers once.
guard_include_order() {
    local b="$LLAMA/$1"
    local mk="$b/ggml/src/ggml-hip/CMakeFiles/ggml-hip.dir/flags.make"
    [ -f "$mk" ] || die "$mk not found after configure of $b"
    grep -qF -- "$ISYSTEM" "$mk" || die "$mk does not carry $ISYSTEM -- HIP headers would resolve from /usr/include"
    local resolved
    # NB: the probe's output is captured WHOLE and grepped afterwards.  `... | grep -m1` under `set -o pipefail`
    # reports the compiler's SIGPIPE as a failed pipeline, i.e. the guard fires on a build that is perfectly fine
    # (the same trap archive/work/mixed-ce-allreduce/probe/install-variants.sh records for `nm | grep -q`).
    resolved=$(printf '#include <hip/hip_bf16.h>\n' | "${HIPCXX}++" -x hip -E -H "$ISYSTEM" - 2>&1 || true)
    resolved=$(grep -m1 'hip_bf16\.h' <<<"$resolved" || true)
    [ -n "$resolved" ] || die "could not probe the HIP include order for $b"
    case "$resolved" in
        *"$ROCM/include/hip/hip_bf16.h"*) ;;
        *) die "<hip/hip_bf16.h> resolves via '${resolved#. }' for $b" ;;
    esac
}

configure() { # $1 = build dir, $2 = arch list, rest = extra defines
    local dir="$1"; shift
    local archs="$1"; shift
    echo "==> configure $dir   AMDGPU_TARGETS=$archs"
    # HIPCXX is what picks the HIP compiler.  /opt/rocm is a symlink to the 10.1.0 tree on this box, so leaving it
    # to cmake's discovery silently configured a 10.2 build against the 10.1 clang -- exactly the mixed-toolchain
    # failure ~/bin/build-llama-rocm's own guard exists to catch.
    ROCM_PATH="$ROCM" HIP_PATH="$ROCM" HIPCXX="$HIPCXX" cmake -S "$LLAMA" -B "$LLAMA/$dir" \
        -DGGML_RPC=1 \
        -DGGML_HIP=ON \
        -DGGML_NATIVE=OFF \
        -DGGML_HIP_RCCL=1 \
        -DHIP_PLATFORM=amd \
        -DGGML_HIP_GRAPHS=ON \
        -DGPU_TARGETS="$archs" \
        -DAMDGPU_TARGETS="$archs" \
        -DGGML_BACKEND_DL=ON \
        -DGGML_CPU_ALL_VARIANTS=ON \
        -DLLAMA_BUILD_TESTS=OFF \
        -DCMAKE_C_COMPILER="$ROCM/lib/llvm/bin/clang" \
        -DCMAKE_CXX_COMPILER="$ROCM/lib/llvm/bin/clang++" \
        -DCMAKE_BUILD_TYPE=Release \
        -DCMAKE_INSTALL_RPATH="\$ORIGIN:$ROCM/lib" \
        -DCMAKE_BUILD_WITH_INSTALL_RPATH=ON \
        -DCMAKE_HIP_FLAGS="$ISYSTEM" \
        -DCMAKE_HIP_COMPILER_LAUNCHER=ccache \
        -DCMAKE_C_COMPILER_LAUNCHER=ccache \
        -DCMAKE_CXX_COMPILER_LAUNCHER=ccache \
        "$@" > "$LLAMA/$dir.configure.log" 2>&1 || { tail -20 "$LLAMA/$dir.configure.log" >&2; die "configure of $dir failed"; }
    guard_include_order "$dir"
}

build() { # $1 = build dir, $2.. = targets
    local dir="$1"; shift
    echo "==> build $dir   targets: ${*:-all}"
    ( cd "$LLAMA" && cmake --build "$dir" --config Release -j "$JOBS" ${*:+--target "$@"} ) \
        > "$LLAMA/$dir.build.log" 2>&1 || { tail -30 "$LLAMA/$dir.build.log" >&2; die "build of $dir failed (log: $LLAMA/$dir.build.log)"; }
}

do_build() {
    [ -d "$LLAMA" ] || die "no campaign tree at $LLAMA"
    [ -x "$HIPCXX" ] || die "no HIP compiler at $HIPCXX"
    # 1. the executables + the LOCAL architecture's library (the one that hosts a mixed run's comm)
    configure build-dl "$LOCAL_ARCH"
    build build-dl
    # 2. the FOREIGN architecture's library: ggml-hip only, its own build directory
    configure "build-$SECOND_ARCH" "$SECOND_ARCH"
    build "build-$SECOND_ARCH" ggml-hip
    # 3. the collective module: ONE build for the WHOLE arch list
    configure build-multi-ar "$LOCAL_ARCH;$SECOND_ARCH"
    build build-multi-ar ggml-multi-ar
    echo "==> build done"
    # INSTALL IS PART OF --build, deliberately: the view the loader uses is a COPY, so a build that is not
    # installed silently grades the previous libraries.  That trap is why the archived campaign kept three
    # artefacts in lockstep by hand and lost two rebuild cycles to it.
    do_install
}

# A library that is not a DL module (no ggml_backend_init) is what a GGML_BACKEND_DL=OFF reconfigure silently
# produces, and the loader then SKIPS it with a score of 0 -- which looks exactly like "the second device is
# missing".  Refuse it here rather than debugging it in an arm.
install_one() {
    local src="$1" name="$2" syms
    [ -f "$src" ] || die "no $src"
    syms="$(nm -D --defined-only "$src" 2>/dev/null || true)"
    grep -q ' T ggml_backend_init' <<<"$syms" \
        || die "$src is not a GGML_BACKEND_DL module (no ggml_backend_init) -- reconfigure that build dir"
    install -m755 "$src" "$LOCAL_BUILD/bin/$name"
    echo "  installed bin/$name  <- $src  ($(du -h "$src" | cut -f1))"
}

do_install() {
    local mod="$MODULE_BUILD/bin/libggml-multi-ar.so"
    [ -f "$mod" ] || die "no module at $mod -- build it first (--build)"
    install_one "$LOCAL_BUILD/bin/libggml-hip.so"            "libggml-hip-$LOCAL_ARCH.so"
    install_one "$SECOND_BUILD/bin/libggml-hip.so"           "libggml-hip-$SECOND_ARCH.so"
    install -m755 "$mod" "$LOCAL_BUILD/bin/libggml-multi-ar.so"
    echo "  installed bin/libggml-multi-ar.so  <- $mod  ($(du -h "$mod" | cut -f1))"
    # `libggml-hip-arch.so` is the ARCH PROBE the loader opens to learn which architectures are visible; without
    # it every variant that matches the pattern is opened on every start (r401's open-and-close rule).
    if [ -f "$LOCAL_BUILD/bin/libggml-hip-arch.so" ]; then
        echo "  arch probe present: bin/libggml-hip-arch.so"
    else
        echo "  WARNING: no bin/libggml-hip-arch.so -- the loader will open every variant on every start"
    fi
    do_check
}

module_arches() {
    local m="$1"
    [ -f "$m" ] || { echo "?"; return; }
    local out
    out="$( "$ROCM/lib/llvm/bin/llvm-objdump" --offloading "$m" 2>/dev/null \
        | grep -oE 'hip[^ ]*--gfx[0-9a-z]+' | sed 's/.*--//' | sort -u | tr '\n' ' ' )"
    echo "${out:-<none found>}"
}

do_check() {
    echo "==> state"
    local f
    for d in "$LOCAL_BUILD" "$SECOND_BUILD" "$MODULE_BUILD"; do
        f="$LLAMA/$d/ggml/src/ggml-hip/CMakeFiles/ggml-hip.dir/flags.make"
        if [ -f "$f" ]; then
            printf "  %-22s arch list: %s\n" "$(basename "$d")" \
                "$(grep -o -- '-DGGML_CUDA_DEVICE_ARCHES=[^ ]*' "$f" | head -1 | sed -E 's/.*ARCHES="?([^"]*)"?/\1/')"
        fi
    done
    printf "  %-22s module arches: %s\n" "build-multi-ar" "$(module_arches "$MODULE_BUILD/bin/libggml-multi-ar.so")"
    echo "  installed in $LOCAL_BUILD/bin:"
    ( cd "$LOCAL_BUILD/bin" 2>/dev/null && ls -1 libggml-hip-gfx*.so libggml-multi-ar.so libggml-hip-arch.so 2>/dev/null \
        | sed 's/^/    /' ) || true
    local n
    n=$( ( cd "$LOCAL_BUILD/bin" 2>/dev/null && ls -1 libggml-hip-gfx*.so 2>/dev/null ) | wc -l )
    [ "$n" -ge 2 ] || echo "  NOTE: $n variant library(ies) installed -- a mixed arm needs 2"
}

action=""
for a in "$@"; do
    case "$a" in
        --build)   action="build" ;;
        --install) action="install" ;;
        --check)   action="check" ;;
        --build-install) action="buildinstall" ;;
        -h|--help) sed -n '2,30p' "$0"; exit 0 ;;
        *) die "unknown argument: $a" ;;
    esac
done
case "$action" in
    build)        do_build ;;
    install)      do_install ;;
    check)        do_check ;;
    buildinstall) do_build ;;
    "")           do_check ;;
esac
