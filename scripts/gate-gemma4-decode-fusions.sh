#!/usr/bin/env bash
# The gemma4 decode-fusion gate (block 11, contributor PR #396).
#
# WHY THIS EXISTS
#   Two default-on matchers in the fusion extension claim a gemma4 layer's decode graph, and neither is
#   visible to any other gate: both are BIT-IDENTICAL, so same-seed text and prefill logits read the same
#   on a build where they never fire, and the only other place they show up is a throughput number that
#   moves slowly:
#     1. `ggml_cuda_qk_pair_k_at` + the QK rotation now look PAST a plain RMS_NORM (gemma4 normalizes V
#        with `RMS_NORM` and no weight MUL between the Q chain and the K chain).  With the extension off,
#        the matcher takes that V norm for the K chain, `can_fuse` declines and the Q/K pair never arms on
#        ANY gemma4 layer (measured: 30/30 miss); the rotation stops at it too, which also costs the V
#        projection its row concat with Q.
#     2. `ggml_cuda_rms_norm3_try_fuse` runs gemma4's FFN tail -- three chained RMS norms (each with its
#        MUL, the second and third with the residual ADD) plus the layer-scale MUL -- as ONE launch where
#        the per-op matchers would run four.
#   Both are fused kernels whose output may REUSE an input's memory (see the aliasing rule in norm.cu), so
#   a wrong alias rule would be a wrong answer at some ubatch, not a crash -- the prefill-logit point below
#   is what sees that, and the exact-fallback A/B makes it readable.  That rule is also why the arms run on
#   BOTH split modes: a `-sm tensor` graph is cut into per-device subgraphs, and an alias that is safe on
#   one device's stream is not obviously safe across a split.
#
#   The census arms are the non-vacuity proof.  A matcher that silently stops matching reads the same text
#   as one that runs, so every claim above is checked against a line the matcher itself prints:
#     `GGML_CUDA_QK_PAIR_CENSUS=1`    -> `QK_PAIR ARM <q> k=<k> skip_plain=<0|1>` (once per Q chain)
#     `GGML_CUDA_FUSE_NORM3_CENSUS=1` -> `NORM3 FUSE <out> nodes=<n> rows=<r> ncols=<c> graph=<single|multi>`
#                                        (once per output node and graph class)
#   Both are INFO, so a census arm is `-lv 4`; every TEXT arm here runs with no `-lv` at all (a text arm at
#   `-lv 3` interleaves the per-slot statistics block into the stream and cannot be hashed -- AGENTS.md).
#
# ARMS
#   A  census, default              QK_PAIR ARM == the layer count, NORM3 FUSE == the layer count, and the
#                                   chain fires in BOTH graph classes (single-row decode, multi-row
#                                   verify/prefill) -> the fusions fire, and the prefill shape reaches them
#   B  matcher-only                 GGML_CUDA_QK_ROTATE=0 (rotation off, extension on): >= 1 arm with
#                                   `skip_plain=1` -- proves the MATCHER's half, because with the rotation on
#                                   the plain V norm is already in front of the Q chain and `skip_plain=0`
#   C  kill switches                GGML_CUDA_ROPE_QK_PAIR_SKIP_PLAIN=0 -> 0 QK arms;
#                                   GGML_CUDA_FUSE_NORM3=0 -> 0 NORM3 lines (a kill switch that leaves the
#                                   path live is not a switch)
#   D  text identity, per split     default == both-off == each single switch off, on the MoE gemma4 (both
#                                   matchers fire) and on a dense gemma4, for `-sm layer` AND `-sm tensor`;
#                                   the tensor arm also re-reads the census (the matchers must fire in a
#                                   SPLIT graph too, not only on one device)
#   E  neutrality                   a non-gemma4 model reads one hash in both arms, takes no norm3 chain,
#                                   and arms its Q/K pairs with `skip_plain=0` only -- the extension is inert
#                                   where the plain-V-norm shape does not exist
#   F  prefill logits, per split    `gate-prefill-logits.sh --record --ab "<both off>"` on the gemma4 point:
#                                   the exact-fallback arm IS the pre-change code, so its mean KLD must be
#                                   0.000000 / 100.000 %.  A tensor split gets its own base (the gate folds
#                                   `--sm`/`--device` into the base name), because a base recorded on one
#                                   split is not a reference for another.
#   G  GPU faults                   check-gpu-faults.sh over this gate's own window
#
# Usage:
#   ./gate-gemma4-decode-fusions.sh [--build DIR] [--model FILE] [--dense FILE] [--neutral FILE]
#                                   [--device LIST] [--splits "layer tensor"] [--ngen N] [--rows N]
#                                   [--skip-kld] [--skip-neutral] [--no-faults]
#
# Environment (the flag wins):
#   BUILD_DIR   the applied + built tree            (default: ~/llama.cpp/build-rocm)
#   LLAMA_CLI   llama-cli                          (default: $BUILD_DIR/bin/llama-cli)
#   MODEL       the MoE gemma4 the matchers fire on (default: the first /llm/models/Gemma4/26B-A4B/Q8_0/*.gguf)
#   DENSE       a dense gemma4 for the tail chain   (default: the first /llm/models/Gemma4/12B/Q8_0/*.gguf)
#   NEUTRAL     a non-gemma4 control                (default: the first /llm/models/Qwen3.5/4B/Q8_0/*.gguf)
#   DEV         HIP_VISIBLE_DEVICES                 (default: 0,1,2 -- the MoE gemma4 is 25 GiB)
#   SPLITS      split modes to judge                (default: "layer tensor"; `tensor` needs >= 2 devices)
#   NGEN        text-arm generated tokens           (default: 128)
#   ROWS        the layer count the census asserts  (default: 30, gemma4-26B-A4B)
#   KLD_AB      the exact-fallback spec             (default: both kill switches off)
#
# An `mtp-*` / `*-MTP-*` GGUF is a NextN DRAFT HEAD, loaded alongside a target with `-md` -- never a target
# model, and never a gate arm's model (the release ladder's MTP arm passes one as `-md`).
#
# Exit: 0 PASS, 1 FAIL, 2 usage/prerequisite error.
set -uo pipefail

REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
BUILD_DIR="${BUILD_DIR:-$HOME/llama.cpp/build-rocm}"
LLAMA_CLI="${LLAMA_CLI:-$BUILD_DIR/bin/llama-cli}"
MODEL="${MODEL:-}"
DENSE="${DENSE:-}"
NEUTRAL="${NEUTRAL:-}"
DEV="${DEV:-0,1,2}"
SPLITS="${SPLITS:-layer tensor}"
NGEN="${NGEN:-128}"
ROWS="${ROWS:-30}"
SKIP_KLD=0
SKIP_NEUTRAL=0
FAULTS=1
KLD_AB="GGML_CUDA_FUSE_NORM3=0 GGML_CUDA_ROPE_QK_PAIR_SKIP_PLAIN=0"
PROMPT="Write a short paragraph about the history of the printing press."

while [ $# -gt 0 ]; do
    case "$1" in
        --build)        BUILD_DIR="$2"; LLAMA_CLI="$BUILD_DIR/bin/llama-cli"; shift 2 ;;
        --model)        MODEL="$2"; shift 2 ;;
        --dense)        DENSE="$2"; shift 2 ;;
        --neutral)      NEUTRAL="$2"; shift 2 ;;
        --device)       DEV="$2"; shift 2 ;;
        --splits)       SPLITS="$2"; shift 2 ;;
        --ngen)         NGEN="$2"; shift 2 ;;
        --rows)         ROWS="$2"; shift 2 ;;
        --skip-kld)     SKIP_KLD=1; shift ;;
        --skip-neutral) SKIP_NEUTRAL=1; shift ;;
        --no-faults)    FAULTS=0; shift ;;
        -h|--help)      sed -n '2,/^set -uo/p' "${BASH_SOURCE[0]}" | sed 's/^# \?//; /^set -uo/d'; exit 0 ;;
        *)              echo "unknown argument: $1" >&2; exit 2 ;;
    esac
done

[ -x "$LLAMA_CLI" ] || { echo "ERROR: no llama-cli at $LLAMA_CLI (build the tree first)" >&2; exit 2; }
[ -n "$MODEL" ]   || MODEL="$(ls -1 /llm/models/Gemma4/26B-A4B/Q8_0/*.gguf 2>/dev/null | grep -v mmproj | grep -vi mtp | head -1)"
[ -n "$DENSE" ]   || DENSE="$(ls -1 /llm/models/Gemma4/12B/Q8_0/*.gguf 2>/dev/null | grep -v mmproj | grep -vi mtp | head -1)"
[ -n "$NEUTRAL" ] || NEUTRAL="$(ls -1 /llm/models/Qwen3.5/4B/Q8_0/*.gguf 2>/dev/null | grep -v mmproj | grep -vi mtp | head -1)"
[ -f "$MODEL" ] || { echo "ERROR: the MoE gemma4 model was not found (set MODEL=)" >&2; exit 2; }

TMP="$(mktemp -d)"
trap 'rm -rf "$TMP"' EXIT
SINCE="$(date '+%Y-%m-%d %H:%M:%S')"
FAILED=0
pass() { printf '  PASS  %s\n' "$*"; }
bad()  { printf '  FAIL  %s\n' "$*"; FAILED=1; }
note() { printf '        %s\n' "$*"; }

# text_arm <tag> <split> <model> [ENV=VAL ...] -> "<chars> sha=<12>" from the generated stream (no -lv)
text_arm() {
    local tag="$1" sm="$2" model="$3"; shift 3
    local log="$TMP/text-$tag-$sm.log"
    env HIP_VISIBLE_DEVICES="$DEV" "$@" "$LLAMA_CLI" -m "$model" -ngl 99 -sm "$sm" \
        -p "$PROMPT" -n "$NGEN" --seed 42 --temp 0 --no-display-prompt --single-turn \
        > "$log" 2>&1
    python3 "$REPO_DIR/scripts/extract-generated.py" "$log" 2>/dev/null
}

# census_arm <tag> <split> [ENV=VAL ...] -> "<qk arms> <norm3 chains> <norm3 layers> <single> <multi> <plain-skips>"
census_arm() {
    local tag="$1" sm="$2"; shift 2
    local log="$TMP/census-$tag-$sm.log"
    env HIP_VISIBLE_DEVICES="$DEV" GGML_CUDA_QK_PAIR_CENSUS=1 GGML_CUDA_FUSE_NORM3_CENSUS=1 "$@" \
        "$LLAMA_CLI" -m "$MODEL" -ngl 99 -sm "$sm" -p "The capital of France is" -n 4 \
        --seed 42 --temp 0 --no-display-prompt --single-turn -lv 4 > "$log" 2>&1
    local qk n3 n3l s m sp
    qk="$(grep -c 'QK_PAIR ARM'    "$log")"
    n3="$(grep -c 'NORM3 FUSE'     "$log")"
    n3l="$(grep -o 'NORM3 FUSE [^ ]*' "$log" | awk '{print $3}' | sort -u | wc -l)"
    s="$(grep -c 'NORM3 FUSE .*graph=single' "$log")"
    m="$(grep -c 'NORM3 FUSE .*graph=multi'  "$log")"
    sp="$(grep -c 'QK_PAIR ARM .*skip_plain=1' "$log")"
    printf '%d %d %d %d %d %d' "$qk" "$n3" "$n3l" "$s" "$m" "$sp"
}

echo "==> gemma4 decode-fusion gate (block 11, PR #396)"
echo "    build=$BUILD_DIR"
echo "    model=$MODEL"
echo "    device=$DEV splits=[$SPLITS] ngen=$NGEN rows(expected)=$ROWS"
echo

echo "==> A: the fusions fire (census, default arm, -sm layer)"
read -r QK N3 N3L N3S N3M SP <<< "$(census_arm default layer)"
[ "$QK"  -eq "$ROWS" ] && pass "QK_PAIR ARM on $QK/$ROWS layers (the pair arms on every gemma4 layer)" \
                        || bad  "QK_PAIR ARM on $QK layer(s), expected $ROWS -- the pair is not arming where it should"
[ "$N3L" -eq "$ROWS" ] && pass "NORM3 FUSE on all $N3L/$ROWS layers" \
                        || bad  "NORM3 FUSE on $N3L layer(s), expected $ROWS"
if [ "$N3S" -ge 1 ] && [ "$N3M" -ge 1 ]; then
    pass "NORM3 FUSE in both graph classes: $N3S single-row (decode) and $N3M multi-row (verify/prefill)"
else
    bad "NORM3 FUSE single=$N3S multi=$N3M -- one graph class never reached the fusion"
fi
grep -m2 'NORM3 FUSE' "$TMP/census-default-layer.log" | sed 's/^[^N]*NORM3/        NORM3/'
true

echo
echo "==> B: the matcher's own half (rotation off, extension on)"
read -r QK_B N3_B N3L_B S_B M_B SP_B <<< "$(census_arm rotate_off layer GGML_CUDA_QK_ROTATE=0)"
[ "$SP_B" -ge 1 ] && pass "skip_plain=1 on $SP_B chain(s) with GGML_CUDA_QK_ROTATE=0 (the plain-V-norm path itself works)" \
                  || bad  "no skip_plain=1 arm with the rotation off -- the matcher half is unreachable/vacuous"

echo
echo "==> C: the kill switches"
read -r QK_C N3_C N3L_C S_C M_C SP_C <<< "$(census_arm qk_off layer GGML_CUDA_ROPE_QK_PAIR_SKIP_PLAIN=0)"
[ "$QK_C" -eq 0 ] && pass "GGML_CUDA_ROPE_QK_PAIR_SKIP_PLAIN=0 prints no QK_PAIR ARM line (the pair really stands down)" \
                  || bad  "GGML_CUDA_ROPE_QK_PAIR_SKIP_PLAIN=0 still arms $QK_C pair(s)"
read -r QK_D N3_D N3L_D S_D M_D SP_D <<< "$(census_arm n3_off layer GGML_CUDA_FUSE_NORM3=0)"
[ "$N3_D" -eq 0 ] && pass "GGML_CUDA_FUSE_NORM3=0 prints no NORM3 FUSE line (the chain really stands down)" \
                  || bad  "GGML_CUDA_FUSE_NORM3=0 still fuses $N3_D chain(s)"

echo
echo "==> D: text identity per split (no -lv: the stream IS the oracle)"
for sm in $SPLITS; do
    ON="$(text_arm moe_on "$sm" "$MODEL")"
    OFF="$(text_arm moe_off "$sm" "$MODEL" GGML_CUDA_FUSE_NORM3=0 GGML_CUDA_ROPE_QK_PAIR_SKIP_PLAIN=0)"
    N3OFF="$(text_arm moe_n3off "$sm" "$MODEL" GGML_CUDA_FUSE_NORM3=0)"
    QKOFF="$(text_arm moe_qkoff "$sm" "$MODEL" GGML_CUDA_ROPE_QK_PAIR_SKIP_PLAIN=0)"
    note "-sm $sm MoE gemma4: on [$ON] off [$OFF] norm3-off [$N3OFF] qk-off [$QKOFF]"
    if [ -n "$ON" ] && [ "$ON" = "$OFF" ] && [ "$ON" = "$N3OFF" ] && [ "$ON" = "$QKOFF" ]; then
        pass "-sm $sm: the MoE gemma4 reads one text in all four arms"
    else
        bad "-sm $sm: the MoE gemma4 text moved between arms"
    fi
    read -r QK_T N3_T N3L_T S_T M_T SP_T <<< "$(census_arm tensor "$sm")"
    if [ "$QK_T" -ge 1 ] && [ "$N3L_T" -ge 1 ]; then
        pass "-sm $sm: both matchers fire in a SPLIT graph too ($QK_T pair(s), $N3L_T norm3 layer(s))"
    else
        bad "-sm $sm: the census is empty in a split graph ($QK_T pair(s), $N3L_T norm3 layer(s)) -- layering is device-dependent"
    fi
    if [ -n "$DENSE" ] && [ -f "$DENSE" ]; then
        DON="$(text_arm dense_on "$sm" "$DENSE")"
        DOFF="$(text_arm dense_off "$sm" "$DENSE" GGML_CUDA_FUSE_NORM3=0 GGML_CUDA_ROPE_QK_PAIR_SKIP_PLAIN=0)"
        note "-sm $sm dense gemma4: on [$DON] off [$DOFF]"
        if [ -n "$DON" ] && [ "$DON" = "$DOFF" ]; then
            pass "-sm $sm: the dense gemma4 reads one text in both arms"
        else
            bad "-sm $sm: the dense gemma4 text moved between arms"
        fi
    fi
done

echo
echo "==> E: neutrality (a model with no plain V norm)"
if [ "$SKIP_NEUTRAL" = 1 ] || [ -z "$NEUTRAL" ] || [ ! -f "$NEUTRAL" ]; then
    note "skipped"
else
    NON="$(text_arm neutral_on layer "$NEUTRAL")"
    NOFF="$(text_arm neutral_off layer "$NEUTRAL" GGML_CUDA_FUSE_NORM3=0 GGML_CUDA_ROPE_QK_PAIR_SKIP_PLAIN=0)"
    note "$(basename "$NEUTRAL"): on [$NON] off [$NOFF]"
    if [ -n "$NON" ] && [ "$NON" = "$NOFF" ]; then
        pass "the non-gemma4 control reads one text in both arms"
    else
        bad "the non-gemma4 control's text moved"
    fi
    env HIP_VISIBLE_DEVICES="0" GGML_CUDA_QK_PAIR_CENSUS=1 GGML_CUDA_FUSE_NORM3_CENSUS=1 \
        "$LLAMA_CLI" -m "$NEUTRAL" -ngl 99 -p "The capital of France is" -n 4 --seed 42 --temp 0 \
        --no-display-prompt --single-turn -lv 4 > "$TMP/census-neutral.log" 2>&1
    NC="$(grep -c 'NORM3 FUSE' "$TMP/census-neutral.log")"
    NP="$(grep -c 'QK_PAIR ARM .*skip_plain=1' "$TMP/census-neutral.log")"
    NQ="$(grep -c 'QK_PAIR ARM' "$TMP/census-neutral.log")"
    [ "$NC" -eq 0 ] && pass "the non-gemma4 control takes no norm3 chain (gemma4's tail shape is what the matcher needs)" \
                    || bad  "the non-gemma4 control fused $NC norm3 chain(s) -- the matcher is not gemma4-shaped"
    [ "$NP" -eq 0 ] && pass "the non-gemma4 control arms $NQ Q/K pair(s), none past a plain norm (the extension is inert there)" \
                    || bad  "the plain-norm skip fired $NP time(s) on a model with no plain V norm -- the test is not what it claims"
fi

echo
echo "==> F: prefill logits, exact-fallback A/B, per split (the aliasing/interaction point)"
if [ "$SKIP_KLD" = 1 ]; then
    note "skipped (--skip-kld)"
else
    for sm in $SPLITS; do
        if "$REPO_DIR/scripts/gate-prefill-logits.sh" --record --ab "$KLD_AB" --model "$MODEL" \
                --ppl "$BUILD_DIR/bin/llama-perplexity" --device "$DEV" --sm "$sm" 2>&1 \
                | tee "$TMP/kld-$sm.log" | grep -E "mean KLD|same top p|PASS|FAIL|==>"; then
            if grep -q "PASS" "$TMP/kld-$sm.log" && grep -qE "mean KLD = -?0\.000000" "$TMP/kld-$sm.log"; then
                pass "-sm $sm: prefill logits are the fallback arm's arithmetic (KLD 0.000000)"
            else
                bad "-sm $sm: the prefill-logit point is not bit-identical to the exact fallback (see above)"
            fi
        else
            bad "-sm $sm: gate-prefill-logits.sh failed (see above)"
        fi
    done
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
    echo "==> PASS: the gemma4 decode fusions fire in both graph classes and both split modes, stand down on"
    echo "          their kill switches, are bit-identical to the exact fallback, and leave a non-gemma4"
    echo "          model untouched"
    exit 0
fi
echo "==> FAIL: see the FAIL line(s) above"
exit 1
