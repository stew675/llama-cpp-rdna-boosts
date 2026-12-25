#!/usr/bin/env bash
# RDNA few-waves matmul occupancy gate (gate 80; contributor PR #636, r633).
#
# WHY THIS EXISTS
#   Two matmul kernels have bit-identical variants compiled for fewer waves per SIMD and more VGPRs:
#     * the 9..16-column few-row MMQ WMMA kernel on RDNA3_0, RDNA3_5 and RDNA4 (9 waves for Q4_K/Q5_K/IQ4_NL,
#       6 for Q6_K);
#     * the 1..8-column Q4_K MMVQ kernel on RDNA3_0 (6 waves, large dense matrices; 4 rows/block from 6 columns).
#   Both are codegen-only, so a selection that stopped firing reads the same text as one that runs.  The
#   presence-only census GGML_CUDA_RDNA_FEW_WAVES_LOG=1 and its kill switch GGML_CUDA_RDNA_FEW_WAVES=0 are the
#   non-vacuity oracle; the op matrix, the width probe and the greedy text are the bit-identity checks.
#
# WHAT IT CHECKS
#   census default   -lv 4 with the log switch prints `rdna-few-waves: mmq_few_wmma ...`; on gfx1100 also
#                    `rdna-few-waves: mmvq_q4k_wide ...` (and no MMVQ line on the other arches)
#   census off       GGML_CUDA_RDNA_FEW_WAVES=0 prints no `rdna-few-waves:` line
#   op matrix        test-backend-ops -o MUL_MAT type_a=q4_K/q5_K/q6_K/iq4_nl passes in both arms
#   width probe      test-logits-width-probe (P=4096, ub=512, KV=iq4_nl) PASS in both arms with the same arm hashes
#   text (optional)  if the DFlash drafter exists, Glimmer Q4_K_XL + draft-dflash2 n_max 15 reads one greedy hash
#                    across both arms (W=16 few-row WMMA); DRAFTER="" skips this arm
#   every arm exits 0 and the GPU journal is clean (--no-faults skips)
#
# Usage: ./gate-rdna-few-waves.sh [--no-faults] [--keep]
# Env:   LLAMA_CLI (default ~/llama.cpp/build-rocm/bin/llama-cli), BIN, MODEL, DRAFTER, PROMPT, PROMPT_DFLASH,
#        GPU (default 0), NGEN (96)
# Exit:  0 = PASS, 1 = FAIL, 2 = prerequisite.
set -uo pipefail
REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
LLAMA_CLI="${LLAMA_CLI:-$HOME/llama.cpp/build-rocm/bin/llama-cli}"
BIN="${BIN:-$(dirname "$LLAMA_CLI")}"
MODEL="${MODEL:-/llm/models/Glimmer-1.5/30B/Q4_K_XL/Muse-Glimmer-1.5-30B-UD-Q4_K_XL.gguf}"
DRAFTER="${DRAFTER-/llm/models/Glimmer-1.5/30B/Q4_K_XL/dflash-Muse-Glimmer-1.5-30B-Q4_K_M.gguf}"
PROMPT="${PROMPT:-$REPO_DIR/prompts/prose-rdna-boosts.txt}"
PROMPT_DFLASH="${PROMPT_DFLASH:-$REPO_DIR/prompts/code-python.txt}"
GPU="${GPU:-0}"
NGEN="${NGEN:-96}"
FAULTS=1
KEEP=0
while [ $# -gt 0 ]; do
    case "$1" in
        --no-faults) FAULTS=0; shift ;;
        --keep) KEEP=1; shift ;;
        -h|--help) sed -n '2,/^set -uo pipefail/p' "$0" | sed '$d'; exit 0 ;;
        *) echo "unknown argument: $1" >&2; exit 2 ;;
    esac
done
die() { echo "ERROR: $*" >&2; exit 2; }
[ -x "$LLAMA_CLI" ] || die "no llama-cli at $LLAMA_CLI"
[ -x "$BIN/test-backend-ops" ] || die "no test-backend-ops in $BIN"
[ -x "$BIN/test-logits-width-probe" ] || die "no test-logits-width-probe in $BIN"
[ -f "$MODEL" ] || die "no model at $MODEL"
[ -f "$PROMPT" ] || die "no prompt at $PROMPT"
TMP="${KEEPOUT:-$(mktemp -d)}"
mkdir -p "$TMP"
cleanup() { [ "$KEEP" = 1 ] || rm -rf "$TMP"; }
trap cleanup EXIT
SINCE="$(date -d '-1 second' '+%Y-%m-%d %H:%M:%S' 2>/dev/null || true)"
FAILED=0
fail() { echo "FAIL: $*" >&2; FAILED=1; }
pass() { echo "PASS: $*"; }
need() { grep -Eq "$1" "$2" && pass "$3" || fail "$3"; }
forbid() { grep -Eq "$1" "$2" && fail "$3" || pass "$3"; }
echo "==> RDNA few-waves gate (gate 80)"
echo "    cli=$LLAMA_CLI model=$MODEL drafter=${DRAFTER:-<off>} gpu=$GPU logs=$TMP"

census_arm() { # tag env...
    local tag="$1"; shift
    env HIP_VISIBLE_DEVICES="$GPU" GGML_CUDA_RDNA_FEW_WAVES_LOG=1 "$@" timeout 300 "$LLAMA_CLI" \
        -m "$MODEL" -ngl 99 -fa on -ctk q8_0 -ctv q8_0 -c 4096 -b 16 -ub 16 \
        -p "The capital of France is" -n 1 --single-turn --no-display-prompt -lv 4 > "$TMP/$tag.log" 2>&1
}
census_arm on
[ $? -eq 0 ] || fail "census default arm exit"
need 'rdna-few-waves: mmq_few_wmma type=.* max_waves=(6|9)' "$TMP/on.log" "default prints mmq_few_wmma census"
ARCH="$(grep -oE 'gfx[0-9]{4}' "$TMP/on.log" | head -1)"
echo "    arch=${ARCH:-unknown}"
if [ "$ARCH" = "gfx1100" ]; then
    need 'rdna-few-waves: mmvq_q4k_wide ncols=.* rows_per_block=.* max_waves=6' "$TMP/on.log" "gfx1100 prints mmvq_q4k_wide census"
else
    forbid 'rdna-few-waves: mmvq_q4k_wide' "$TMP/on.log" "mmvq_q4k_wide is RDNA3_0-only (inert on $ARCH)"
fi
census_arm off GGML_CUDA_RDNA_FEW_WAVES=0
[ $? -eq 0 ] || fail "census off arm exit"
forbid 'rdna-few-waves:' "$TMP/off.log" "kill switch prints no few-waves census"

echo "-- op matrix (q4_K/q5_K/q6_K/iq4_nl, on/off)"
for t in q4_K q5_K q6_K iq4_nl; do
    for arm in on off; do
        if [ "$arm" = off ]; then ENV_OFF="GGML_CUDA_RDNA_FEW_WAVES=0"; else ENV_OFF=""; fi
        if env HIP_VISIBLE_DEVICES="$GPU" $ENV_OFF timeout 300 "$BIN/test-backend-ops" test -o MUL_MAT -p "type_a=$t" > "$TMP/op-${t}-$arm.log" 2>&1 \
                && grep -q 'tests passed' "$TMP/op-${t}-$arm.log"; then
            pass "MUL_MAT $t $arm"
        else
            fail "MUL_MAT $t $arm"
        fi
    done
done

echo "-- width probe (P=4096, ub=512, KV=iq4_nl, on/off)"
for arm in on off; do
    if [ "$arm" = off ]; then ENV_OFF="GGML_CUDA_RDNA_FEW_WAVES=0"; else ENV_OFF=""; fi
    if env HIP_VISIBLE_DEVICES="$GPU" KV=iq4_nl FA=1 $ENV_OFF timeout 600 "$BIN/test-logits-width-probe" \
            "$MODEL" "$PROMPT" 4096 512 > "$TMP/probe-$arm.log" 2>&1 \
            && grep -q '^width_purity=PASS' "$TMP/probe-$arm.log"; then
        pass "width probe $arm PASS"
    else
        fail "width probe $arm"
    fi
done
if diff -q <(grep '^arm=' "$TMP/probe-on.log") <(grep '^arm=' "$TMP/probe-off.log") >/dev/null 2>&1; then
    pass "width probe arm hashes identical on/off"
else
    fail "width probe hashes differ on/off"
fi

if [ -n "$DRAFTER" ] && [ -f "$DRAFTER" ] && [ -f "$PROMPT_DFLASH" ]; then
    echo "-- DFlash greedy text (W=16 few-row WMMA, on/off)"
    for arm in on off; do
        if [ "$arm" = off ]; then ENV_OFF="GGML_CUDA_RDNA_FEW_WAVES=0"; else ENV_OFF=""; fi
        env HIP_VISIBLE_DEVICES="$GPU" ROCBLAS_USE_HIPBLASLT=0 $ENV_OFF timeout 600 "$LLAMA_CLI" \
            -m "$MODEL" -md "$DRAFTER" --spec-type draft-dflash2 --spec-draft-n-max 15 \
            -ngl 99 -c 4096 -fa on -ctk q8_0 -ctv q8_0 --temp 0 --seed 42 -n "$NGEN" \
            -f "$PROMPT_DFLASH" --no-display-prompt --single-turn > "$TMP/dflash-$arm.log" 2>&1 \
            || fail "DFlash text $arm exit"
    done
    H_ON="$(python3 "$REPO_DIR/scripts/extract-generated.py" "$TMP/dflash-on.log" 2>/dev/null | sed -nE 's/.*sha=([0-9a-f]+).*/\1/p')"
    H_OFF="$(python3 "$REPO_DIR/scripts/extract-generated.py" "$TMP/dflash-off.log" 2>/dev/null | sed -nE 's/.*sha=([0-9a-f]+).*/\1/p')"
    echo "    hashes: on=$H_ON off=$H_OFF"
    if [ -n "$H_ON" ] && [ "$H_ON" = "$H_OFF" ]; then
        pass "DFlash greedy text identical ($H_ON)"
    else
        fail "DFlash greedy text differs or is empty"
    fi
else
    echo "SKIP: DFlash text arm (no drafter at ${DRAFTER:-<unset>})"
fi

if [ "$FAULTS" = 1 ] && [ -x "$REPO_DIR/scripts/check-gpu-faults.sh" ]; then
    if bash "$REPO_DIR/scripts/check-gpu-faults.sh" --since "$SINCE" --quiet; then
        pass "GPU journal clean"
    else
        fail "GPU faults in the run window"
    fi
fi

if [ "$FAILED" = 0 ]; then
    echo "PASS (gate 80)"
    exit 0
else
    echo "FAIL (gate 80)"
    exit 1
fi
