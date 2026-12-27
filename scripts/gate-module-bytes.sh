#!/usr/bin/env bash
# scripts/gate-module-bytes.sh -- the collective module's ARITHMETIC, exactly, on a pair whose two
# ranks are DIFFERENT architectures (campaign register item D).
#
# WHY A GATE AND NOT A TEXT ARM.  Every arm that graded the module until now graded the pair: a rate, a census, or a
# model-level KLD against the butterfly.  None of them says a *fatbin* is right -- a two-rank sum that rounds
# differently is still a plausible answer, and a text hash cannot see one element in a million.  So this gate drives
# the module's own C ABI on the pair and compares the result against an EXACT expectation, computed on the host with
# the wire's own rounding:
#
#   * the two ranks must hold byte-identical results (an all-reduce's defining property -- fp32 addition of the two
#     staged operands is commutative, so a wrong rank/stream pairing or a wrong wire shows up here);
#   * every element must equal one of the roundings the delivery documents, exactly.  The 4 MB arm must read the
#     single-exchange form's `bf16(bf16(a) + bf16(b))`; the 256 KB arm takes the internal pipeline, whose staged
#     operands are summed in fp32 with no final rounding (measured, not assumed -- see the probe's comment).
#
# A wrong kernel for either architecture matches NEITHER rounding and fails.  That is what makes this the only
# instrument that can grade the gfx1100 side on this fleet: `radix` holds one card per architecture, `soar` is three
# gfx1201s and `fingon` is one gfx1100, so "the module against the per-arch library on two cards of the same
# non-gfx1201 architecture, then cmp" is not constructible anywhere here.
#
# usage: gate-module-bytes.sh [--build DIR] [--ne N[,N...]] [--wire bf16|q8] [--keep]
#   --build DIR   the DL build whose bin/ carries the module (default ~/llama-split/build-dl)
#   --ne LIST     sizes to grade (default: the probe's own pair, 4 MB and 256 KB)
#   --wire WIRE   wire to select on the module: bf16 (default) or q8 (the opt-in lossy 8-bit wire, TODO #495)
#   --keep        keep the built probe and its log
#
# env: LLAMA (tree, default ~/llama-split), ROCM (default /opt/rocm-10.2.0-gfx120X), HIP_VISIBLE_DEVICES (must expose
#      the pair; default 0,1), PROBE_OUT (where to build, default a mktemp dir)
#
# exit: 0 PASS, 1 FAIL, 2 SKIP (no pair / the module refused the rank set -- never counted as a pass).
set -uo pipefail

REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
LLAMA="${LLAMA:-$HOME/llama-split}"
ROCM="${ROCM:-/opt/rocm-10.2.0-gfx120X}"
BUILD="${BUILD:-$LLAMA/build-dl}"
NE=""
WIRE="bf16"
KEEP=0
while [ $# -gt 0 ]; do
    case "$1" in
        --build) BUILD="$2"; shift ;;
        --ne)    NE="$2"; shift ;;
        --wire)  WIRE="$2"; shift ;;
        --keep)  KEEP=1 ;;
        -h|--help) sed -n '2,32p' "$0"; exit 0 ;;
        *) echo "unknown argument: $1" >&2; exit 1 ;;
    esac
    shift
done

MODULE="$BUILD/bin/libggml-multi-ar.so"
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

[ -f "$MODULE" ] || { echo "SKIP: no module at $MODULE"; exit 2; }
CXX="$ROCM/lib/llvm/bin/clang++"
[ -x "$CXX" ] || { echo "FAIL: no HIP compiler at $CXX"; exit 1; }
if ! mixed_pair_available; then
    echo "SKIP -- a mixed configuration is not available on this host: it needs two VISIBLE devices of two different"
    echo "       architectures and this host exposes '${MIXED_ARCHES:-none}'.  Nothing is graded, and this is not a"
    echo "       failure: run it on a multi-architecture box (this fleet's radix is one)."
    exit 2
fi

OUT="${PROBE_OUT:-$(mktemp -d)}"
mkdir -p "$OUT"
PROBE="$OUT/module-bytes"
# The include-order guard (~/bin/build-llama-rocm's, repeated here): without it `/usr/include/hip` (Fedora's ROCm 7.1)
# is searched before the 10.2 headers and the probe builds against the wrong tree.
"$CXX" -O2 -std=c++17 -ffp-contract=off -D__HIP_PLATFORM_AMD__ "-isystem$ROCM/include" \
    -I "$LLAMA/ggml/src/ggml-cuda" -I "$LLAMA/ggml/include" \
    "$REPO_DIR/scripts/module-bytes-probe.cpp" -o "$PROBE" \
    -L"$ROCM/lib" -lamdhip64 > "$OUT/build.log" 2>&1 || {
        tail -20 "$OUT/build.log" >&2
        echo "FAIL: the probe did not build"
        exit 1
    }

echo "==> module-bytes (register item D)"
echo "    module $MODULE   wire=$WIRE"
echo "    pair   HIP_VISIBLE_DEVICES=${HIP_VISIBLE_DEVICES:-0,1}"
args=(--wire "$WIRE")
if [ -n "$NE" ]; then
    IFS=',' read -r -a sizes <<< "$NE"
    for n in "${sizes[@]}"; do args+=(--ne "$n"); done
fi
HIP_VISIBLE_DEVICES="${HIP_VISIBLE_DEVICES:-0,1}" "$PROBE" "$MODULE" "${args[@]}" 2>&1 | tee "$OUT/probe.log"
rc="${PIPESTATUS[0]}"

case "$rc" in
    0) echo "PASS -- every element of both forms equals an exact documented rounding, and the two ranks' bytes agree"
       [ "$KEEP" -eq 1 ] || rm -rf "$OUT" ;;
    2) echo "SKIP -- the module could not serve this pair (see the log); nothing was graded"
       echo "        log: $OUT/probe.log" ;;
    *) echo "FAIL -- the module's arithmetic does not match the documented rounding (log: $OUT/probe.log)"
       echo "        a rank that disagrees with its peer is the exchange; a value that matches no rounding is a kernel" ;;
esac
exit "$rc"
