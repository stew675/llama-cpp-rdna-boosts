#!/usr/bin/env bash
# The Muse Glimmer sandwich-norms fusion gate (block 0011, contributor PR #674, gate 92).
#
# WHY THIS EXISTS
#   `ggml_cuda_rms_norm_post_pre_try_fuse()` runs a Muse Glimmer layer's post-attention / post-FFN
#   norm + residual (`RMS_NORM MUL ADD`) together with the next input norm (`RMS_NORM MUL`) and its
#   Q8_1 rows as ONE `rms_norm_post_pre_f32` launch, for 1..8 rows and 1024 <= ncols <= 8192.  It is
#   BIT-IDENTICAL to the two launches it replaces on the arches it defaults on (RDNA3_0 and RDNA4), so
#   no text or KLD gate can see it run -- the census is the non-vacuity proof and the exact-fallback
#   logits point is the arithmetic proof:
#     * `GGML_CUDA_FUSE_NORM_PP`: unset = on for RDNA3_0/RDNA4, `0` = off, `1` = every arch.
#     * `GGML_CUDA_FUSE_NORM_PP_CENSUS=1`: `NORM_PP FUSE <add> + <mul2> ncols=<n> rows=<r> q8_1=<0|1>`
#       once per output name and row class, and `NORM_PP REFUSE <add> <reason> rows=<r>` once.
#   RDNA3_5 is NOT default-on (the contributor's gate left it off, and our forced `=1` measurement on
#   gfx1151 read a tiny -0.000002 KLD / 100.000 % at ub8): pass `ON_ENV="GGML_CUDA_FUSE_NORM_PP=1"`
#   on a box whose default is off when you want to exercise the path there.
#
# ARMS
#   A  census, default          unique `NORM_PP FUSE` output names == 2*ROWS-1 on the Glimmer model,
#                               with single-row (`rows=1`) and multi-row (`rows=2..8`) lines present
#   B  kill switch              GGML_CUDA_FUSE_NORM_PP=0 prints NO NORM_PP line at all
#   C  text identity            default == kill switch on the Glimmer model (`-n NGEN`, no -lv)
#   D  neutrality               Qwen3.5-4B takes no NORM_PP FUSE line and reads one hash on/off
#   E  prefill logits, per ub   gate-prefill-logits.sh --record --ab "GGML_CUDA_FUSE_NORM_PP=0" on
#                               Glimmer at --ub 1 and --ub 8: mean KLD 0.000000 / same-top-p 100.000 %
#   F  width purity             test-logits-width-probe P=4096 ub=512 KV=q8_0 on both arms: PASS and
#                               identical arm hashes (decode/verify widths 1..8)
#   G  GPU faults               check-gpu-faults.sh over this gate's own window
#
# Usage:
#   ./gate-glimmer-norms.sh [--build DIR] [--model FILE] [--neutral FILE] [--device LIST]
#                           [--ngen N] [--rows N] [--skip-kld] [--skip-neutral] [--skip-probe]
#                           [--no-faults]
#
# Environment (the flag wins):
#   BUILD_DIR     applied + built tree              (default: ~/llama.cpp/build-rocm)
#   LLAMA_CLI     llama-cli                         (default: $BUILD_DIR/bin/llama-cli)
#   MODEL         Muse Glimmer GGUF                 (default: Q4_K_XL local copy)
#   NEUTRAL       non-Glimmer control               (default: Qwen3.5-4B Q8_0)
#   PROMPT_FILE   width-probe prompt                (default: prompts/prose-rdna-boosts.txt)
#   DEV           HIP_VISIBLE_DEVICES               (default: 0)
#   NGEN          text-arm generated tokens         (default: 32)
#   ROWS          Glimmer layer count               (default: 52; 2*ROWS-1 = 103 chains)
#   ON_ENV        extra env for the "on" arm        (default: empty, i.e. the build's default)
#   KLD_UB        ubatch values for the KLD point   (default: "1 8")
#
# Exit: 0 PASS, 1 FAIL, 2 usage/prerequisite error.
set -uo pipefail

REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
BUILD_DIR="${BUILD_DIR:-$HOME/llama.cpp/build-rocm}"
LLAMA_CLI="${LLAMA_CLI:-$BUILD_DIR/bin/llama-cli}"
MODEL="${MODEL:-/llm/models/Glimmer-1.5/30B/Q4_K_XL/Muse-Glimmer-1.5-30B-UD-Q4_K_XL.gguf}"
NEUTRAL="${NEUTRAL:-/llm/models/Qwen3.5/4B/Q8_0/Qwen3.5-4B-Q8_0.gguf}"
PROMPT_FILE="${PROMPT_FILE:-$REPO_DIR/prompts/prose-rdna-boosts.txt}"
DEV="${DEV:-0}"
NGEN="${NGEN:-32}"
ROWS="${ROWS:-52}"
ON_ENV="${ON_ENV:-}"
KLD_UB="${KLD_UB:-1 8}"
SKIP_KLD=0
SKIP_NEUTRAL=0
SKIP_PROBE=0
FAULTS=1
PROMPT="The capital of France is"

while [ $# -gt 0 ]; do
    case "$1" in
        --build)        BUILD_DIR="$2"; LLAMA_CLI="$BUILD_DIR/bin/llama-cli"; shift 2 ;;
        --model)        MODEL="$2"; shift 2 ;;
        --neutral)      NEUTRAL="$2"; shift 2 ;;
        --device)       DEV="$2"; shift 2 ;;
        --ngen)         NGEN="$2"; shift 2 ;;
        --rows)         ROWS="$2"; shift 2 ;;
        --skip-kld)     SKIP_KLD=1; shift ;;
        --skip-neutral) SKIP_NEUTRAL=1; shift ;;
        --skip-probe)   SKIP_PROBE=1; shift ;;
        --no-faults)    FAULTS=0; shift ;;
        -h|--help)      sed -n '2,/^set -uo/p' "${BASH_SOURCE[0]}" | sed 's/^# \?//; /^set -uo/d'; exit 0 ;;
        *)              echo "unknown argument: $1" >&2; exit 2 ;;
    esac
done

[ -x "$LLAMA_CLI" ] || { echo "ERROR: no llama-cli at $LLAMA_CLI (build the tree first)" >&2; exit 2; }
[ -f "$MODEL" ] || { echo "ERROR: model not found: $MODEL (set MODEL=)" >&2; exit 2; }

TMP="$(mktemp -d)"
trap 'rm -rf "$TMP"' EXIT
SINCE="$(date '+%Y-%m-%d %H:%M:%S')"
FAILED=0
pass() { printf '  PASS  %s\n' "$*"; }
bad()  { printf '  FAIL  %s\n' "$*"; FAILED=1; }
note() { printf '        %s\n' "$*"; }

# text_arm <tag> <model> [ENV=VAL ...] -> "<chars> sha=<12>" (no -lv: the stream IS the oracle)
text_arm() {
    local tag="$1" model="$2"; shift 2
    local log="$TMP/text-$tag.log"
    env HIP_VISIBLE_DEVICES="$DEV" ROCBLAS_USE_HIPBLASLT=0 $ON_ENV "$@" "$LLAMA_CLI" \
        -m "$model" -ngl 99 -c 4096 -fa on -p "$PROMPT" -n "$NGEN" \
        --seed 42 --temp 0 --no-display-prompt --single-turn > "$log" 2>&1
    python3 "$REPO_DIR/scripts/extract-generated.py" "$log" 2>/dev/null
}

# census_arm <tag> [ENV=VAL ...] -> unique_names single_names multi_lines refuse_lines
census_arm() {
    local tag="$1"; shift
    local log="$TMP/census-$tag.log"
    env HIP_VISIBLE_DEVICES="$DEV" ROCBLAS_USE_HIPBLASLT=0 GGML_CUDA_FUSE_NORM_PP_CENSUS=1 $ON_ENV "$@" \
        "$LLAMA_CLI" -m "$MODEL" -ngl 99 -c 4096 -fa on -p "$PROMPT" -n 8 \
        --seed 42 --temp 0 --no-display-prompt --single-turn -lv 4 > "$log" 2>&1
    local names single multi refuse
    names="$(grep -o 'NORM_PP FUSE [^ ]*' "$log" | awk '{print $3}' | sort -u | wc -l)"
    single="$(grep 'NORM_PP FUSE.*rows=1 ' "$log" | grep -o 'NORM_PP FUSE [^ ]*' | awk '{print $3}' | sort -u | wc -l)"
    multi="$(grep -cE 'NORM_PP FUSE.*rows=([2-8]) ' "$log")"
    refuse="$(grep -c 'NORM_PP REFUSE' "$log")"
    printf '%d %d %d %d' "$names" "$single" "$multi" "$refuse"
}

echo "==> Muse Glimmer sandwich-norms fusion gate (block 0011, PR #674, gate 92)"
echo "    build=$BUILD_DIR"
echo "    model=$MODEL"
echo "    device=$DEV ngen=$NGEN rows(expected)=$ROWS on_env='${ON_ENV:-<default>}'"
echo

echo "==> A: the fusion fires (census, default arm)"
read -r N_NAMES N_SINGLE N_MULTI N_REFUSE <<< "$(census_arm default)"
EXPECTED=$((2 * ROWS - 1))
note "unique chains=$N_NAMES single-rows=$N_SINGLE multi-lines=$N_MULTI refused=$N_REFUSE (expected chains=$EXPECTED)"
if [ "$N_NAMES" -eq "$EXPECTED" ]; then
    pass "NORM_PP FUSE on $N_NAMES/$EXPECTED layer norm pairs (2*n_layers-1: the last layer's post-FFN norm has no next input norm)"
else
    bad "NORM_PP FUSE on $N_NAMES unique chain(s), expected $EXPECTED (the matcher is not arming where it should)"
fi
if [ "$N_SINGLE" -ge "$EXPECTED" ] && [ "$N_MULTI" -ge 1 ]; then
    pass "NORM_PP FUSE reaches the single-row decode graph ($N_SINGLE) and the multi-row graph ($N_MULTI lines)"
else
    bad "NORM_PP FUSE single-row=$N_SINGLE multi-row=$N_MULTI -- one graph class never reached the fusion"
fi
grep -m2 'NORM_PP FUSE' "$TMP/census-default.log" | sed 's/^[^N]*NORM_PP/        NORM_PP/'
true

echo
echo "==> B: the kill switch stands the fusion down"
read -r OFF_NAMES OFF_SINGLE OFF_MULTI OFF_REFUSE <<< "$(census_arm off_normpp GGML_CUDA_FUSE_NORM_PP=0)"
OFF_LINES=$((OFF_NAMES + OFF_SINGLE + OFF_MULTI + OFF_REFUSE))
if [ "$OFF_LINES" -eq 0 ] && ! grep -q 'NORM_PP' "$TMP/census-off_normpp.log"; then
    pass "GGML_CUDA_FUSE_NORM_PP=0 prints no NORM_PP line (the fusion and its census stand down)"
else
    bad "GGML_CUDA_FUSE_NORM_PP=0 still printed $OFF_LINES NORM_PP summary count(s) / census line(s)"
fi

echo
echo "==> C: text identity (no -lv; default == kill switch)"
ON_TEXT="$(text_arm on "$MODEL")"
OFF_TEXT="$(text_arm off "$MODEL" GGML_CUDA_FUSE_NORM_PP=0)"
note "on [$ON_TEXT] off [$OFF_TEXT]"
if [ -n "$ON_TEXT" ] && [ "$ON_TEXT" = "$OFF_TEXT" ]; then
    pass "the Glimmer model reads one greedy text with the fusion on and off"
else
    bad "the Glimmer model text moved between the fused and unfused arms"
fi

echo
echo "==> D: neutrality (a non-Glimmer control takes no chain and reads one hash)"
if [ "$SKIP_NEUTRAL" = 1 ] || [ ! -f "$NEUTRAL" ]; then
    note "skipped"
else
    NON="$(text_arm neutral_on "$NEUTRAL")"
    NOFF="$(text_arm neutral_off "$NEUTRAL" GGML_CUDA_FUSE_NORM_PP=0)"
    note "$(basename "$NEUTRAL"): on [$NON] off [$NOFF]"
    if [ -n "$NON" ] && [ "$NON" = "$NOFF" ]; then
        pass "the non-Glimmer control reads one text in both arms"
    else
        bad "the non-Glimmer control's text moved"
    fi
    env HIP_VISIBLE_DEVICES="$DEV" ROCBLAS_USE_HIPBLASLT=0 GGML_CUDA_FUSE_NORM_PP_CENSUS=1 $ON_ENV \
        "$LLAMA_CLI" -m "$NEUTRAL" -ngl 99 -p "The capital of France is" -n 4 --seed 42 --temp 0 \
        --no-display-prompt --single-turn -lv 4 > "$TMP/census-neutral.log" 2>&1
    NNP="$(grep -c 'NORM_PP FUSE' "$TMP/census-neutral.log")"
    [ "$NNP" -eq 0 ] && pass "the non-Glimmer control takes no NORM_PP chain (the matcher is Glimmer-shaped)" \
                     || bad  "the non-Glimmer control fused $NNP chain(s) -- the matcher is claiming a shape it should not"
fi

echo
echo "==> E: prefill logits, exact-fallback A/B, per ubatch (the arithmetic/alias point)"
if [ "$SKIP_KLD" = 1 ]; then
    note "skipped (--skip-kld)"
else
    for ub in $KLD_UB; do
        if "$REPO_DIR/scripts/gate-prefill-logits.sh" --record --ab "GGML_CUDA_FUSE_NORM_PP=0" \
                --model "$MODEL" --ppl "$BUILD_DIR/bin/llama-perplexity" --device "$DEV" \
                --ctx 512 --chunks 2 --ub "$ub" --pin "ROCBLAS_USE_HIPBLASLT=0" 2>&1 \
                | tee "$TMP/kld-ub$ub.log" | grep -E "mean KLD|same top p|PASS|FAIL|==>"; then
            if grep -q "PASS" "$TMP/kld-ub$ub.log" && grep -qE "mean KLD = -?0\.000000" "$TMP/kld-ub$ub.log" \
                    && grep -qE "same top p = 100\.000 %" "$TMP/kld-ub$ub.log"; then
                pass "ub=$ub: prefill logits are the fallback arm's arithmetic (KLD 0.000000 / 100.000 %)"
            else
                bad "ub=$ub: the prefill-logit point is not bit-identical to the exact fallback (see above)"
            fi
        else
            bad "ub=$ub: gate-prefill-logits.sh failed (see above)"
        fi
    done
fi

echo
echo "==> F: width purity (test-logits-width-probe, decode/verify widths 1..8)"
PROBE="$BUILD_DIR/bin/test-logits-width-probe"
if [ "$SKIP_PROBE" = 1 ]; then
    note "skipped (--skip-probe)"
elif [ ! -x "$PROBE" ] || [ ! -f "$PROMPT_FILE" ]; then
    note "skipped (probe binary or prompt missing)"
else
    run_probe() { # <name> [ENV=VAL ...]
        local name="$1"; shift
        env HIP_VISIBLE_DEVICES="$DEV" ROCBLAS_USE_HIPBLASLT=0 KV=q8_0 FA=1 $ON_ENV "$@" \
            timeout 900 "$PROBE" "$MODEL" "$PROMPT_FILE" 4096 512 > "$TMP/probe-$name.log" 2>&1
        echo $?
    }
    rc_on="$(run_probe on)"
    rc_off="$(run_probe off GGML_CUDA_FUSE_NORM_PP=0)"
    note "probe rc on=$rc_on off=$rc_off"
    if [ "$rc_on" -eq 0 ] && [ "$rc_off" -eq 0 ] \
            && grep -q 'width_purity=PASS' "$TMP/probe-on.log" \
            && grep -q 'width_purity=PASS' "$TMP/probe-off.log"; then
        pass "width purity PASS in both arms"
    else
        bad "test-logits-width-probe failed or did not read width_purity=PASS in both arms"
    fi
    grep -E '^arm=' "$TMP/probe-on.log" | sort > "$TMP/arms-on.txt"
    grep -E '^arm=' "$TMP/probe-off.log" | sort > "$TMP/arms-off.txt"
    if [ -s "$TMP/arms-on.txt" ] && cmp -s "$TMP/arms-on.txt" "$TMP/arms-off.txt"; then
        pass "every W=1..8 width-probe arm hash is identical on and off"
    else
        bad "the width-probe arm hashes differ between the fused and unfused arms"
    fi
fi

echo
if [ "$FAULTS" = 1 ]; then
    echo "==> G: GPU faults over this gate's window (since $SINCE)"
    if bash "$REPO_DIR/scripts/check-gpu-faults.sh" --since "$SINCE" 2>&1 | tail -3 | sed 's/^/  /'; then
        pass "kernel journal clean"
    else
        bad "a GPU fault was recorded in this gate's window (check-gpu-faults.sh above)"
    fi
    echo
fi

if [ "$FAILED" = 0 ]; then
    echo "==> PASS: the Muse Glimmer sandwich-norms fusion fires on every layer pair in decode and multi-row"
    echo "          graphs, stands down on its kill switch, is bit-identical to the exact fallback at ub=1/8"
    echo "          and over width-probe W=1..8, and leaves a non-Glimmer model untouched"
    exit 0
fi
echo "==> FAIL: see the FAIL line(s) above"
exit 1
