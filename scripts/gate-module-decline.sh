#!/usr/bin/env bash
# scripts/gate-module-decline.sh -- the collective module must DECLINE a rank whose architecture it
# does not carry, instead of aborting on it (TODO #463, @slavap's "flat fail" on issue #453).
#
# WHY THIS GATE AND NOT A TEXT ARM.  The defect is a process abort from inside a kernel launch, so no text hash and no
# rate can see it: the arm that fails produces no output at all.  What CAN be graded is the DECISION, and this box can
# construct both sides of it -- a module built for the local architecture only is exactly what BUILDING.md's hardcoded
# arch list produces on a mixed box:
#
#   arm GOOD      the two-arch module (`build-multi-ar`): the mixed domain must be SERVED by it
#                 (`transport=multi-ar`, a teardown census, no decline line)
#   arm DEGRADED  the same source built with `AMDGPU_TARGETS=<local arch>` only: the module must be REFUSED at init
#                 with a line naming the architecture it lacks, the domain must fall back to `mixedce`, and the
#                 process must EXIT 0 with a completed run
#   arm RESTORE   the two-arch module again, so the box is left in its graded state (a second run of arm GOOD)
#
# The negative arm is also the positive arm's non-vacuity check: a gate that cannot fail is not a gate.
#
# usage: gate-module-decline.sh [--model FILE] [--keep] [--no-build]
#   --model FILE   model for the arms (default: the dense 27B the campaign grades with)
#   --keep         leave the degraded module installed (default: restore the two-arch one)
#   --no-build     do not rebuild the two-arch module; install whatever build-multi-ar already holds
#
# env: LLAMA (tree, default ~/llama-split), ROCM (default /opt/rocm-10.2.0-gfx120X), JOBS (16),
#      LOCAL_ARCH (gfx1201), SECOND_ARCH (gfx1100), HIP_VISIBLE_DEVICES (must expose the mixed pair).
set -uo pipefail

LLAMA="${LLAMA:-$HOME/llama-split}"
ROCM="${ROCM:-/opt/rocm-10.2.0-gfx120X}"
JOBS="${JOBS:-16}"
LOCAL_ARCH="${LOCAL_ARCH:-gfx1201}"
SECOND_ARCH="${SECOND_ARCH:-gfx1100}"
BUILD="${BUILD:-$LLAMA/build-dl}"           # the hosting library and the executables (already installed)
MODULE_BUILD="$LLAMA/build-multi-ar"        # the two-arch module
DEGRADED_BUILD="$LLAMA/build-multi-ar-$LOCAL_ARCH"
MODEL="${MODEL:-/llm/models/Qwen3.8/27B/Q5_K/Qwen3.8-27B-UD-Q5_K_M.gguf}"
PROMPT="${PROMPT:-$HOME/llama-cpp-rdna-boosts/prompts/reasoning.txt}"
KEEP=0
DO_BUILD=1
while [ $# -gt 0 ]; do
    case "$1" in
        --model) MODEL="$2"; shift 2 ;;
        --keep) KEEP=1; shift ;;
        --no-build) DO_BUILD=0; shift ;;
        -h|--help) sed -n '2,30p' "$0"; exit 0 ;;
        *) echo "unknown argument: $1" >&2; exit 2 ;;
    esac
done

LOG_DIR="${LOG_DIR:-/tmp/module-decline-gate}"
mkdir -p "$LOG_DIR"
FAIL=0
pass() { printf '  PASS  %s\n' "$*"; }
fail() { printf '  FAIL  %s\n' "$*"; FAIL=1; }
say()  { printf '%s\n' "$*"; }

hipcxx="$ROCM/lib/llvm/bin/clang"
isystem="-isystem$ROCM/include"
# Depend mode + namespace: see scripts/scratch-tree.sh (issue #659).
export CCACHE_DEPEND="${CCACHE_DEPEND:-1}"
export CCACHE_NAMESPACE="${CCACHE_NAMESPACE:-rdna-boosts-hip-depend}"

build_module() { # $1 = build dir, $2 = arch list
    local dir="$1" archs="$2"
    mkdir -p "$dir"
    say "==> configure $(basename "$dir")   AMDGPU_TARGETS=$archs"
    ROCM_PATH="$ROCM" HIP_PATH="$ROCM" HIPCXX="$hipcxx" cmake -S "$LLAMA" -B "$dir" \
        -DGGML_RPC=1 -DGGML_HIP=ON -DGGML_NATIVE=OFF -DGGML_HIP_RCCL=1 -DHIP_PLATFORM=amd \
        -DGGML_HIP_GRAPHS=ON -DGPU_TARGETS="$archs" -DAMDGPU_TARGETS="$archs" \
        -DGGML_BACKEND_DL=ON -DGGML_CPU_ALL_VARIANTS=ON -DLLAMA_BUILD_TESTS=OFF \
        -DCMAKE_C_COMPILER="$ROCM/lib/llvm/bin/clang" -DCMAKE_CXX_COMPILER="$ROCM/lib/llvm/bin/clang++" \
        -DCMAKE_BUILD_TYPE=Release -DCMAKE_INSTALL_RPATH="\$ORIGIN:$ROCM/lib" \
        -DCMAKE_BUILD_WITH_INSTALL_RPATH=ON -DCMAKE_HIP_FLAGS="$isystem" \
        -DCMAKE_HIP_COMPILER_LAUNCHER=ccache -DCMAKE_C_COMPILER_LAUNCHER=ccache \
        -DCMAKE_CXX_COMPILER_LAUNCHER=ccache \
        > "$dir.configure.log" 2>&1 || { tail -15 "$dir.configure.log" >&2; return 1; }
    say "==> build $(basename "$dir")   target: ggml-multi-ar"
    ( cd "$LLAMA" && cmake --build "$dir" --config Release -j "$JOBS" --target ggml-multi-ar ) \
        > "$dir.build.log" 2>&1 || { tail -20 "$dir.build.log" >&2; return 1; }
}

module_of() { echo "$1/bin/libggml-multi-ar.so"; }

# What the module ANSWERS -- the gate grades the answer, not what its fatbin happens to hold.
arches_of() {
    python3 - "$1" <<'PY'
import ctypes, sys
try:
    lib = ctypes.CDLL(sys.argv[1])
except OSError as e:
    print("<cannot load: %s>" % e); sys.exit(0)
try:
    fn = lib.ggml_multi_ar_arches
except AttributeError:
    print("<does not answer, pre-#463 module>"); sys.exit(0)
fn.restype = ctypes.c_char_p
print(fn().decode() or "<empty>")
PY
}

install_module() { install -m755 "$1" "$BUILD/bin/libggml-multi-ar.so"; }

# One arm: run the mixed pair at -lv 4 (a CENSUS arm, never a text arm) and grade what it printed.
run_arm() { # $1 = tag, $2 = expected transport, $3 = the decline line is expected (0|1)
    local tag="$1" want="$2" want_decline="$3"
    local log="$LOG_DIR/$tag.log"
    say "==> arm $tag   (expect transport=$want, decline line: $want_decline)"
    HIP_VISIBLE_DEVICES="${HIP_VISIBLE_DEVICES:-0,1}" timeout 900 "$BUILD/bin/llama-cli" \
        -m "$MODEL" -ngl 99 -sm tensor -ts 1/1 -dev ROCm0,ROCm1 -f "$PROMPT" -n 8 \
        --seed 42 --temp 0 --single-turn --no-display-prompt -lv 4 > "$log" 2>&1
    local rc=$?
    if [ "$rc" -eq 0 ]; then pass "$tag: exit 0 (no abort)"; else fail "$tag: exit $rc"; fi

    local transport
    transport="$(grep -o 'transport=[a-z-]*' "$log" | head -1 | cut -d= -f2)"
    if [ "$transport" = "$want" ]; then
        pass "$tag: transport=$transport"
    else
        fail "$tag: transport='$transport' (wanted '$want')"
    fi

    if grep -q 'does not carry' "$log"; then
        if [ "$want_decline" = "1" ]; then
            pass "$tag: $(grep -m1 -o "does not carry [^ ]* (it covers '[^']*')" "$log")"
        else
            fail "$tag: the decline fired on a module that carries every rank's architecture"
        fi
    else
        if [ "$want_decline" = "1" ]; then
            fail "$tag: no decline line -- the module was accepted (it would abort on the first launch)"
        else
            pass "$tag: no decline line"
        fi
    fi

    if [ "$want" = "multi-ar" ]; then
        if grep -qE 'collective\(s\) served by the collective module' "$log"; then
            pass "$tag: $(grep -m1 -oE '[0-9]+ collective\(s\) served by the collective module' "$log")"
        else
            fail "$tag: the module served nothing (no teardown census)"
        fi
    else
        if grep -qE 'per-rank exchange|copy-engine shape|mixedce' "$log"; then
            pass "$tag: the per-rank exchange served the domain"
        else
            fail "$tag: fell back, but nothing shows the fallback served a call"
        fi
    fi

    if grep -qE '\[ Prompt:' "$log"; then pass "$tag: the run completed"; else fail "$tag: no prompt footer"; fi
}

# A MIXED CONFIGURATION IS A PRECONDITION, NOT A FAILURE.  The gate grades a collective between two devices of
# DIFFERENT architectures, so a host with one card (or with N cards of one architecture) has nothing to grade.  That
# is a SKIP with its reason named and exit 2 -- never a FAIL -- so a one-architecture box, or a CI runner with no GPU
# at all, can run the whole gate set and read "not applicable here" instead of a red arm.  A box with the pair is
# where it grades (a multi-architecture host; this fleet's `radix` is one).
mixed_pair_available() { # prints the distinct architectures it sees; returns 1 when fewer than two
    local devs
    devs="$(HIP_VISIBLE_DEVICES="${HIP_VISIBLE_DEVICES:-0,1}" "$BUILD/bin/llama-cli" --list-devices 2>/dev/null \
            | grep -oE '\((gfx[0-9a-z]+)\)' | tr -d '()' | sort -u | tr '\n' ' ')"
    MIXED_ARCHES="$devs"
    [ "$(printf '%s\n' $devs | grep -c .)" -ge 2 ]
}

say "==> gate-module-decline (TODO #463)"
[ -x "$BUILD/bin/llama-cli" ] || { echo "no llama-cli in $BUILD/bin" >&2; exit 2; }
[ -f "$MODEL" ] || { echo "no model at $MODEL" >&2; exit 2; }
if ! mixed_pair_available; then
    echo "SKIP -- a mixed configuration is not available on this host: it needs two VISIBLE devices of two different"
    echo "       architectures and this host exposes '${MIXED_ARCHES:-none}'.  Nothing is graded, and this is not a"
    echo "       failure: run it on a multi-architecture box (this fleet's radix is one)."
    exit 2
fi

if [ "$DO_BUILD" = "1" ]; then
    build_module "$MODULE_BUILD" "$LOCAL_ARCH;$SECOND_ARCH" || { echo "the two-arch module did not build" >&2; exit 2; }
fi
say "  two-arch module announces: $(arches_of "$(module_of "$MODULE_BUILD")")"

install_module "$(module_of "$MODULE_BUILD")"
run_arm good multi-ar 0

say "==> building the DEGRADED module ($LOCAL_ARCH only)"
build_module "$DEGRADED_BUILD" "$LOCAL_ARCH" || { echo "the degraded module did not build" >&2; exit 2; }
say "  degraded module announces: $(arches_of "$(module_of "$DEGRADED_BUILD")")"
install_module "$(module_of "$DEGRADED_BUILD")"
run_arm degraded mixedce 1

if [ "$KEEP" = "0" ]; then
    say "==> restoring the two-arch module"
    install_module "$(module_of "$MODULE_BUILD")"
    run_arm restore multi-ar 0
else
    say "==> --keep: the degraded module stays installed in $BUILD/bin"
fi

say ""
if [ "$FAIL" -eq 0 ]; then
    say "PASS -- the module declines a rank it has no code object for, names the architecture, and the domain keeps"
    say "        serving the collective through the per-rank exchange (logs: $LOG_DIR)"
    exit 0
fi
say "FAIL -- see $LOG_DIR/ for the arms' logs"
exit 1
