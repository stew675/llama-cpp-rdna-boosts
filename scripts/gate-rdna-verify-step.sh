#!/usr/bin/env bash
# RDNA verify-step savings gate (gate 85; contributor PR #644, r640).
#
# WHY THIS EXISTS
#   Three bit-identical verify/ prefill-step savings:
#     * RDNA3_0: neighbouring dense MUL_MATs sharing src1 at 9..16 columns run as ONE wide few-row WMMA
#       launch with src1 quantized once (GGML_CUDA_MMQ_FEW_MULTI=0, also off with GGML_CUDA_RDNA_FEW_WAVES=0);
#     * RDNA3_0: Q4_K MMVQ at 7..8 columns on large matrices repacks the activation once per graph into
#       block_q8_1x2_half records and runs a 1-warp 4-rows/block kernel (GGML_CUDA_MMVQ_X2_HALF=0, also off
#       with GGML_CUDA_RDNA_FEW_WAVES=0);
#     * all arches: the derived single-sequence FA kq bitmap is built once per mask per graph evaluation
#       and shared by the layers (GGML_CUDA_FA_KQ_DERIVED_REUSE=0).
#   All three are bit-identical, so a mechanism that stopped firing reads the same text: the presence-only
#   censuses (GGML_CUDA_RDNA_FEW_WAVES_LOG=1 and GGML_CUDA_FA_KQ_BLOCKS_CENSUS=1's derived line) and the
#   per-switch controls are the non-vacuity oracle; the op matrix, width probe and greedy text are exactness.
#
# WHAT IT CHECKS
#   census W16       default -lv 4 logs `rdna-few-waves: mmq_few_wmma ...`; on gfx1100, gfx1151 and gfx1201
#                    also `rdna-few-waves: mmq_few_multi type=... n=2 ncols=...`; other arches must NOT log
#                    mmq_few_multi (RDNA3/RDNA4 only since r690 + the gfx1151 admit); GGML_CUDA_MMQ_FEW_MULTI=0
#                    drops it; GGML_CUDA_RDNA_FEW_WAVES=0 prints no `rdna-few-waves:` line at all
#   census W8        on gfx1100 `rdna-few-waves: mmvq_q4k_x2_half ncols=8 ...`; GGML_CUDA_MMVQ_X2_HALF=0
#                    drops it and restores `mmvq_q4k_wide ...`; other arches must NOT log x2_half
#   derived census   with GGML_CUDA_FA_KQ_BLOCKS_CENSUS=1 a single-sequence prefill logs
#                    `FA_KQ_DERIVED_CENSUS ... reuse=on calls=N built=1 reused=M` (M>0);
#                    GGML_CUDA_FA_KQ_DERIVED_REUSE=0 logs `reuse=off ... built=0 reused=0 declined off=N`
#   op matrix        test-backend-ops `MUL_MAT type_a=q4_K` (incl. the large-matrix cases) passes default
#                    and all-switches-off; `FLASH_ATTN_EXT -p derived=1` passes both derived arms
#   width probe      test-logits-width-probe (P=4096, ub=512, KV=iq4_nl) PASS in both arms with identical
#                    `arm=` hashes
#   text (optional)  if the DFlash drafter exists, Glimmer Q4_K_XL + draft-dflash2 n_max 15 reads one
#                    greedy hash across default and all-switches-off
#   cache key        on a model with mixed Q4_K/Q5_K (DS4) and Q6_K/IQ4_NL (D4) projections, a 16-token
#                    raw prompt through the few-row WMMA path must read the same greedy text as
#                    GGML_CUDA_RDNA_FEW_WAVES=0 (r698: the q8_1 cache key now carries the DS layout)
#   every arm exits 0 and the GPU journal is clean (--no-faults skips)
#
# Usage: ./gate-rdna-verify-step.sh [--no-faults] [--keep]
# Env:   LLAMA_CLI, BIN, MODEL, MODEL_FA, MODEL_MIX, LLAMA_COMPLETION, DRAFTER, PROMPT, PROMPT_DFLASH, GPU (default 0), NGEN (96)
# Exit:  0 = PASS, 1 = FAIL, 2 = prerequisite.
set -uo pipefail
REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
LLAMA_CLI="${LLAMA_CLI:-$HOME/llama.cpp/build-rocm/bin/llama-cli}"
BIN="${BIN:-$(dirname "$LLAMA_CLI")}"
MODEL="${MODEL:-/llm/models/Glimmer-1.5/30B/Q4_K_XL/Muse-Glimmer-1.5-30B-UD-Q4_K_XL.gguf}"
MODEL_FA="${MODEL_FA:-/llm/models/Qwen3.5/4B/Q8_0/Qwen3.5-4B-Q8_0.gguf}"
[ -f "$MODEL_FA" ] || MODEL_FA="$MODEL"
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
[ -f "$MODEL_FA" ] || die "no FA census model at $MODEL_FA"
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
echo "==> RDNA verify-step gate (gate 85)"
echo "    cli=$LLAMA_CLI model=$MODEL model_fa=$MODEL_FA drafter=${DRAFTER:-<off>} gpu=$GPU logs=$TMP"

W16_PROMPT="The quick brown fox jumps over the lazy dog, and then it runs away into the forest to find food and rest for a while."

census_arm() { # tag ub env...
    local tag="$1"; local ub="$2"; shift 2
    env HIP_VISIBLE_DEVICES="$GPU" GGML_CUDA_RDNA_FEW_WAVES_LOG=1 "$@" timeout 300 "$LLAMA_CLI" \
        -m "$MODEL" -ngl 99 -fa on -ctk q8_0 -ctv q8_0 -c 4096 -b "$ub" -ub "$ub" \
        -p "$W16_PROMPT" -n 1 --temp 0 --seed 42 --single-turn --no-display-prompt -lv 4 > "$TMP/$tag.log" 2>&1
}
census_arm w16_on 16
[ $? -eq 0 ] || fail "census W16 default arm exit"
ARCH="$(grep -oE 'gfx[0-9]{4}' "$TMP/w16_on.log" | head -1)"
echo "    arch=${ARCH:-unknown}"
need 'rdna-few-waves: mmq_few_wmma type=.* max_waves=(6|9)' "$TMP/w16_on.log" "default prints mmq_few_wmma census"
case "$ARCH" in
    gfx1100|gfx1151|gfx1201)
        need 'rdna-few-waves: mmq_few_multi type=.* n=[23] ncols=(9|1[0-6])' "$TMP/w16_on.log" "$ARCH prints mmq_few_multi census (W16)" ;;
    *)
        forbid 'rdna-few-waves: mmq_few_multi' "$TMP/w16_on.log" "mmq_few_multi is RDNA3/RDNA4-only (inert on $ARCH)" ;;
esac
census_arm w16_multi_off 16 GGML_CUDA_MMQ_FEW_MULTI=0
[ $? -eq 0 ] || fail "census W16 mmq_few_multi=0 arm exit"
forbid 'rdna-few-waves: mmq_few_multi' "$TMP/w16_multi_off.log" "GGML_CUDA_MMQ_FEW_MULTI=0 suppresses mmq_few_multi"
census_arm w16_fw_off 16 GGML_CUDA_RDNA_FEW_WAVES=0
[ $? -eq 0 ] || fail "census W16 RDNA_FEW_WAVES=0 arm exit"
forbid 'rdna-few-waves:' "$TMP/w16_fw_off.log" "GGML_CUDA_RDNA_FEW_WAVES=0 suppresses every rdna-few-waves line"

census_arm w8_on 8
[ $? -eq 0 ] || fail "census W8 default arm exit"
if [ "$ARCH" = "gfx1100" ]; then
    need 'rdna-few-waves: mmvq_q4k_x2_half ncols=8 rows_per_block=4 max_waves=6' "$TMP/w8_on.log" "gfx1100 prints mmvq_q4k_x2_half census (W8)"
else
    forbid 'rdna-few-waves: mmvq_q4k_x2_half' "$TMP/w8_on.log" "mmvq_q4k_x2_half is RDNA3_0-only (inert on $ARCH)"
fi
census_arm w8_x2_off 8 GGML_CUDA_MMVQ_X2_HALF=0
[ $? -eq 0 ] || fail "census W8 MMVQ_X2_HALF=0 arm exit"
forbid 'rdna-few-waves: mmvq_q4k_x2_half' "$TMP/w8_x2_off.log" "GGML_CUDA_MMVQ_X2_HALF=0 suppresses mmvq_q4k_x2_half"
if [ "$ARCH" = "gfx1100" ]; then
    need 'rdna-few-waves: mmvq_q4k_wide ncols=8' "$TMP/w8_x2_off.log" "gfx1100 MMVQ_X2_HALF=0 restores mmvq_q4k_wide ncols=8"
fi

echo "-- derived FA kq bitmap census (single-sequence prefill)"
for arm in on off; do
    if [ "$arm" = off ]; then E="GGML_CUDA_FA_KQ_DERIVED_REUSE=0"; else E=""; fi
    env HIP_VISIBLE_DEVICES="$GPU" GGML_CUDA_FA_KQ_BLOCKS_CENSUS=1 $E timeout 300 "$LLAMA_CLI" \
        -m "$MODEL_FA" -ngl 99 -fa on -c 512 -b 512 -ub 128 \
        -p "The capital of France is Paris, a city on the Seine. The quick brown fox jumps over the lazy dog and then runs into the forest to find food and rest for a while." \
        -n 1 --temp 0 --seed 42 --single-turn --no-display-prompt -lv 4 > "$TMP/derived-$arm.log" 2>&1 \
        || fail "derived census $arm exit"
done
need 'FA_KQ_DERIVED_CENSUS .*reuse=on calls=[1-9][0-9]* built=[1-9][0-9]* reused=[1-9][0-9]* declined off=0' "$TMP/derived-on.log" "derived reuse default builds and reuses across layers"
need 'FA_KQ_DERIVED_CENSUS .*reuse=off calls=[1-9][0-9]* built=0 reused=0 declined off=[1-9][0-9]*' "$TMP/derived-off.log" "derived kill switch counts the calls and declines every one"

echo "-- op matrix (q4_K MUL_MAT, derived FLASH_ATTN_EXT; default vs switches off)"
for arm in on off; do
    if [ "$arm" = off ]; then ENV_OFF="GGML_CUDA_MMQ_FEW_MULTI=0 GGML_CUDA_FA_KQ_DERIVED_REUSE=0 GGML_CUDA_MMVQ_X2_HALF=0"; else ENV_OFF=""; fi
    if env HIP_VISIBLE_DEVICES="$GPU" $ENV_OFF timeout 400 "$BIN/test-backend-ops" test -o MUL_MAT -p type_a=q4_K > "$TMP/mm-q4k-$arm.log" 2>&1 \
            && grep -q 'tests passed' "$TMP/mm-q4k-$arm.log"; then
        pass "MUL_MAT q4_K $arm"
    else
        fail "MUL_MAT q4_K $arm"
    fi
    if env HIP_VISIBLE_DEVICES="$GPU" $ENV_OFF timeout 300 "$BIN/test-backend-ops" test -o FLASH_ATTN_EXT -p 'derived=1' > "$TMP/fa-derived-$arm.log" 2>&1 \
            && grep -q 'tests passed' "$TMP/fa-derived-$arm.log"; then
        pass "FLASH_ATTN_EXT derived $arm"
    else
        fail "FLASH_ATTN_EXT derived $arm"
    fi
done

echo "-- width probe (P=4096, ub=512, KV=iq4_nl, default vs all switches off)"
for arm in on off; do
    if [ "$arm" = off ]; then ENV_OFF="GGML_CUDA_MMQ_FEW_MULTI=0 GGML_CUDA_FA_KQ_DERIVED_REUSE=0 GGML_CUDA_MMVQ_X2_HALF=0"; else ENV_OFF=""; fi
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
    echo "-- DFlash greedy text (W=16 few-row WMMA + derived mask, default vs all switches off)"
    for arm in on off; do
        if [ "$arm" = off ]; then ENV_OFF="GGML_CUDA_MMQ_FEW_MULTI=0 GGML_CUDA_FA_KQ_DERIVED_REUSE=0 GGML_CUDA_MMVQ_X2_HALF=0"; else ENV_OFF=""; fi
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

echo "-- mixed-layout q8_1 cache key (few-row WMMA at 16 tokens, default vs RDNA_FEW_WAVES=0)"
MIX_MODEL="${MODEL_MIX:-/llm/models/Qwen3.8/27B/Q4_K_M/Qwen3.8-27B-UD-Q4_K_M.gguf}"
COMPLETION="${LLAMA_COMPLETION:-$BIN/llama-completion}"
if [ -x "$COMPLETION" ] && [ -f "$MIX_MODEL" ]; then
    for arm in on off; do
        if [ "$arm" = off ]; then E="GGML_CUDA_RDNA_FEW_WAVES=0"; else E=""; fi
        env HIP_VISIBLE_DEVICES="$GPU" $E timeout 300 "$COMPLETION" \
            -m "$MIX_MODEL" -ngl 99 -sm none -p "The capital of France is the city of" \
            -n 16 --seed 42 --temp 0 --no-display-prompt --single-turn > "$TMP/mix-$arm.log" 2> "$TMP/mix-$arm.err" \
            || fail "mixed-layout cache $arm exit"
    done
    if [ -s "$TMP/mix-on.log" ] && cmp -s "$TMP/mix-on.log" "$TMP/mix-off.log"; then
        pass "mixed-layout q8_1 cache key: default text == RDNA_FEW_WAVES=0"
    else
        fail "mixed-layout q8_1 cache key: default text differs from RDNA_FEW_WAVES=0 (or empty)"
    fi
else
    echo "SKIP: mixed-layout q8_1 cache arm (no llama-completion at $COMPLETION or no model at $MIX_MODEL)"
fi

if [ "$FAULTS" = 1 ] && [ -x "$REPO_DIR/scripts/check-gpu-faults.sh" ]; then
    if bash "$REPO_DIR/scripts/check-gpu-faults.sh" --since "$SINCE" --quiet; then
        pass "GPU journal clean"
    else
        fail "GPU journal has faults since $SINCE"
    fi
else
    echo "SKIP: GPU journal fault check (--no-faults)"
fi

if [ "$FAILED" -eq 0 ]; then
    echo "GATE 85: PASS"
    exit 0
else
    echo "GATE 85: FAIL"
    exit 1
fi
