#!/usr/bin/env bash
# The gemma4 decode-fusion gate (block 11, contributor PR #396 and PR #402).
#
# WHY THIS EXISTS
#   Matchers in the fusion extension claim a gemma4 layer's decode graph, and none is visible to
#   any other gate: they are BIT-IDENTICAL, so same-seed text and prefill logits read the same on a
#   build where they never fire, and the only other place they show up is a throughput number that
#   moves slowly:
#     1. `ggml_cuda_qk_pair_k_at` + the QK rotation now look PAST a plain RMS_NORM (gemma4 normalizes V
#        with `RMS_NORM` and no weight MUL between the Q chain and the K chain).  With the extension off,
#        the matcher takes that V norm for the K chain, `can_fuse` declines and the Q/K pair never arms on
#        ANY gemma4 layer.
#     2. `ggml_cuda_rms_norm3_try_fuse` runs gemma4's FFN tail -- three chained RMS norms (each with its
#        MUL, the second and third with the residual ADD) plus the layer-scale MUL -- as ONE launch where
#        the per-op matchers would run four.
#     3. (PR #402) `ggml_cuda_rms_norm_hub_try_fuse` runs the attention tail -- the post-attention norm +
#        residual, the router input, and the two FFN input norms with their Q8_1 rows -- as one launch;
#        `graph_optimize` moves those two FFN input norms behind the router MUL so it can match at all
#        (`NORM_HUB ORDER`).
#     4. (PR #402) the plain V norm is deferred behind the Q chain so V, K and Q project in one launch
#        (`GGML_CUDA_QK_DEFER_PLAIN`), and the pair launch itself normalizes the raw V row for heads of
#        at most 256 columns (`VNORM FOLD`) instead of letting it take its own launch.
#     5. (PR #402) `rms_norm3_f32` also runs the NEXT layer's input norm and its Q8_1 rows for one row
#        (`NORM4 FUSE`).
#   Every one is a fused kernel whose output may REUSE an input's memory (see the aliasing rules in
#   norm.cu and the V-norm range check), so a wrong alias rule would be a wrong answer at some ubatch,
#   not a crash -- the prefill-logit point below is what sees that, and the exact-fallback A/B makes it
#   readable.  That rule is also why the arms run on BOTH split modes: a `-sm tensor` graph is cut into
#   per-device subgraphs, and an alias that is safe on one device's stream is not obviously safe across a
#   split.
#
#   The census arms are the non-vacuity proof.  A matcher that silently stops matching reads the same text
#   as one that runs, so every claim above is checked against a line the matcher itself prints:
#     `GGML_CUDA_QK_PAIR_CENSUS=1`    -> `QK_PAIR ARM <q> k=<k> skip_plain=<0|1>` (once per Q chain) and
#                                        `VNORM FOLD <v>` (once per layer whose V norm the pair takes)
#     `GGML_CUDA_FUSE_NORM3_CENSUS=1` -> `NORM3 FUSE <out> nodes=<n> rows=<r> ncols=<c> graph=<single|multi>`
#                                        (once per output node and graph class)
#     `GGML_CUDA_FUSE_NORM_HUB_CENSUS=1` -> `NORM_HUB FUSE <h> ncols=<n> q8_1=<a><b>` (once per layer) and
#                                        `NORM_HUB ORDER <h> from=<i> to=<j>` (per graph build, so count
#                                        UNIQUE names -- the reorder runs before the common logger is
#                                        installed on the first graph, which is why it must not dedupe)
#     `GGML_CUDA_FUSE_NORM4_CENSUS=1` -> `NORM4 FUSE <d> ncols=<n> rows=<r> q8_1=<0|1> graph=<...>`
#   All are INFO, so a census arm is `-lv 4`; every TEXT arm here runs with no `-lv` at all (a text arm at
#   `-lv 3` interleaves the per-slot statistics block into the stream and cannot be hashed -- AGENTS.md).
#
# ARMS
#   A  census, default              NORM3 FUSE == the layer count in both graph classes; the Q/K pair arms on
#                                   every layer in BOTH of its shapes now -- `skip_plain=0` in the multi-row
#                                   graph and `skip_plain=1` in the decode graph, because #402's deferral puts
#                                   the plain V norm behind the Q chain (before #402 decode read
#                                   `skip_plain=0`, the rotation moved the norm in front)
#   A2 the #402 fusions            NORM_HUB FUSE >= 1 with NORM_HUB ORDER covering the same layers, and
#                                   NORM4 FUSE / VNORM FOLD >= 1 -> the three new launches really fire
#   B  matcher-only                 GGML_CUDA_QK_ROTATE=0 (rotation off, extension on): >= 1 arm with
#                                   `skip_plain=1` -- proves the MATCHER's half independently of the rotation
#   C  kill switches                GGML_CUDA_ROPE_QK_PAIR_SKIP_PLAIN=0 -> 0 QK arms; GGML_CUDA_FUSE_NORM3=0
#                                   -> 0 NORM3 lines; GGML_CUDA_FUSE_NORM_HUB=0 -> 0 NORM_HUB lines (the
#                                   reorder and the hub are ONE switch); GGML_CUDA_FUSE_NORM4=0 -> 0 NORM4
#                                   lines; GGML_CUDA_QK_PAIR_VNORM=0 -> 0 VNORM lines; GGML_CUDA_QK_DEFER_PLAIN=0
#                                   -> 0 `skip_plain=1` arms (a kill switch that leaves the path live is not a
#                                   switch)
#   D  text identity, per split     default == all-off == each single switch off, on the MoE gemma4 (every
#                                   matcher fires) for `-sm layer` AND `-sm tensor`; the tensor arm also
#                                   re-reads the census (the matchers must fire in a SPLIT graph too)
#   E  neutrality                   a non-gemma4 model reads one hash in both arms, takes no norm3/hub/norm4
#                                   chain and no V fold, and arms its Q/K pairs with `skip_plain=0` only
#   F  prefill logits, per split    `gate-prefill-logits.sh --record --ab "<all off>"` on the gemma4 point:
#                                   the exact-fallback arm IS the pre-change code, so its mean KLD must be
#                                   0.000000 / 100.000 %.  The #402 fusions are 1-token only, so this arm
#                                   is the proof they never reach a multi-row graph.  Every arm here pins
#                                   `MOE_EXPERT_HEATMAP=load`: the sidecar is WRITTEN at exit, so two processes
#                                   of an unpinned arm seed a different arena, which selects a different MoE
#                                   kernel set (GREEDY-PURITY.md §89) -- measured once as a 0.001035 KLD on
#                                   `-sm tensor` with an unpinned arm and 0.000000 with the pin.  Every arm here pins
#                                   `MOE_EXPERT_HEATMAP=load`: the sidecar is WRITTEN at exit, so two processes
#                                   of an unpinned arm seed a different arena, which selects a different MoE
#                                   kernel set (GREEDY-PURITY.md §89) -- measured once as a 0.001035 KLD on
#                                   `-sm tensor` with an unpinned arm, 0.000000 with the pin.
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
KLD_AB="GGML_CUDA_FUSE_NORM3=0 GGML_CUDA_ROPE_QK_PAIR_SKIP_PLAIN=0 GGML_CUDA_FUSE_NORM_HUB=0 GGML_CUDA_QK_DEFER_PLAIN=0 GGML_CUDA_QK_PAIR_VNORM=0 GGML_CUDA_FUSE_NORM4=0"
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
    env HIP_VISIBLE_DEVICES="$DEV" MOE_EXPERT_HEATMAP=load "$@" "$LLAMA_CLI" -m "$model" -ngl 99 -sm "$sm" \
        -p "$PROMPT" -n "$NGEN" --seed 42 --temp 0 --no-display-prompt --single-turn \
        > "$log" 2>&1
    python3 "$REPO_DIR/scripts/extract-generated.py" "$log" 2>/dev/null
}

# census_arm <tag> <split> [ENV=VAL ...] -> "<qk arms> <norm3 chains> <norm3 layers> <single> <multi> <plain-skips>"
census_arm() {
    local tag="$1" sm="$2"; shift 2
    local log="$TMP/census-$tag-$sm.log"
    env HIP_VISIBLE_DEVICES="$DEV" MOE_EXPERT_HEATMAP=load GGML_CUDA_QK_PAIR_CENSUS=1 GGML_CUDA_FUSE_NORM3_CENSUS=1 "$@" \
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

# hub_census_arm <tag> <split> [ENV=VAL ...] -> "<order-unique> <hub> <norm4> <vnorm> <qk-direct> <qk-plain>"
#   The #402 censuses.  NORM_HUB ORDER prints per GRAPH BUILD (it runs in graph_optimize, before the common
#   logger is installed on the first graph, and it must not dedupe or the first graph's lines are lost), so
#   its count is the number of UNIQUE layer names.
hub_census_arm() {
    local tag="$1" sm="$2"; shift 2
    local log="$TMP/hubcensus-$tag-$sm.log"
    env HIP_VISIBLE_DEVICES="$DEV" MOE_EXPERT_HEATMAP=load GGML_CUDA_FUSE_NORM_HUB_CENSUS=1 GGML_CUDA_FUSE_NORM4_CENSUS=1 \
        GGML_CUDA_QK_PAIR_CENSUS=1 GGML_CUDA_FUSE_NORM3_CENSUS=1 "$@" \
        "$LLAMA_CLI" -m "$MODEL" -ngl 99 -sm "$sm" -p "The capital of France is" -n 4 \
        --seed 42 --temp 0 --no-display-prompt --single-turn -lv 4 > "$log" 2>&1
    local ord hub n4 vn qd qp
    ord="$(grep -o 'NORM_HUB ORDER [^ ]*' "$log" | awk '{print $3}' | sort -u | wc -l)"
    hub="$(grep -o 'NORM_HUB FUSE [^ ]*'  "$log" | awk '{print $3}' | sort -u | wc -l)"
    n4="$(grep  -o 'NORM4 FUSE [^ ]*'     "$log" | awk '{print $3}' | sort -u | wc -l)"
    vn="$(grep  -o 'VNORM FOLD [^ ]*'     "$log" | awk '{print $3}' | sort -u | wc -l)"
    qd="$(grep -c 'QK_PAIR ARM .*skip_plain=0' "$log")"
    qp="$(grep -c 'QK_PAIR ARM .*skip_plain=1' "$log")"
    printf '%d %d %d %d %d %d' "$ord" "$hub" "$n4" "$vn" "$qd" "$qp"
}

echo "==> gemma4 decode-fusion gate (block 11, PR #396 + PR #402)"
echo "    build=$BUILD_DIR"
echo "    model=$MODEL"
echo "    device=$DEV splits=[$SPLITS] ngen=$NGEN rows(expected)=$ROWS"
echo

echo "==> A: the fusions fire (census, default arm, -sm layer)"
read -r QK N3 N3L N3S N3M SP <<< "$(census_arm default layer)"
if [ "$QK" -eq $((2 * ROWS)) ] && [ "$SP" -eq "$ROWS" ]; then
    pass "QK_PAIR ARM on $ROWS/$ROWS layers in BOTH shapes ($((QK - SP)) direct in the multi-row graph, $SP past the plain V norm in decode)"
elif [ "$QK" -eq "$ROWS" ]; then
    bad  "QK_PAIR ARM on $QK layer(s) with $SP past the plain norm -- expected $ROWS direct AND $ROWS plain: #402's V-norm deferral is not reaching the decode graph (pre-#402 behaviour)"
else
    bad  "QK_PAIR ARM on $QK layer(s) ($SP plain), expected $((2 * ROWS)) -- the pair is not arming where it should"
fi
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
echo "==> A2: the PR #402 fusions fire (census, default arm, -sm layer)"
read -r HORD HHUB HN4 HVN HQD HQP <<< "$(hub_census_arm default layer)"
[ "$HHUB" -ge 1 ] && pass "NORM_HUB FUSE on $HHUB layer(s) (the attention tail is one launch)" \
                  || bad  "no NORM_HUB FUSE line -- the attention-tail hub never armed"
[ "$HORD" -eq "$HHUB" ] && pass "NORM_HUB ORDER moved a pair on the same $HORD layer(s) the hub fused (the reorder is what makes it match)" \
                         || bad  "NORM_HUB ORDER on $HORD layer(s) but the hub fused $HHUB -- the reorder and the matcher disagree"
[ "$HN4" -ge 1 ] && pass "NORM4 FUSE on $HN4 layer(s) (the next layer's input norm rides the norm3 launch)" \
                 || bad  "no NORM4 FUSE line -- the next-layer input norm fold never armed"
[ "$HVN" -ge 1 ] && pass "VNORM FOLD on $HVN layer(s) (heads of at most 256 columns; the 512-wide global heads keep their launch)" \
                 || bad  "no VNORM FOLD line -- the pair launch never normalized the raw V row"
grep -m2 'NORM_HUB FUSE' "$TMP/hubcensus-default-layer.log" | sed 's/^[^N]*NORM_HUB/        NORM_HUB/'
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
# The #402 switches.  GGML_CUDA_FUSE_NORM_HUB=0 is ONE switch for the graph_optimize reorder AND the hub: its
# arm must show no NORM_HUB ORDER line either (a reorder that still runs would move nodes for nothing).
read -r O_HUB H_HUB N4_HUB VN_HUB QD_HUB QP_HUB <<< "$(hub_census_arm hub_off layer GGML_CUDA_FUSE_NORM_HUB=0)"
[ "$H_HUB" -eq 0 ] && [ "$O_HUB" -eq 0 ] && pass "GGML_CUDA_FUSE_NORM_HUB=0 prints no NORM_HUB ORDER/FUSE line (reorder and hub both stand down)" \
                  || bad  "GGML_CUDA_FUSE_NORM_HUB=0 still reordered $O_HUB layer(s) and/or fused $H_HUB (the switch is not the pair)"
read -r O_N4 H_N4 N4_OFF VN_N4 QD_N4 QP_N4 <<< "$(hub_census_arm n4_off layer GGML_CUDA_FUSE_NORM4=0)"
[ "$N4_OFF" -eq 0 ] && pass "GGML_CUDA_FUSE_NORM4=0 prints no NORM4 FUSE line (the next-layer norm stands down)" \
                    || bad  "GGML_CUDA_FUSE_NORM4=0 still fuses $N4_OFF next-layer norm(s)"
read -r O_VN H_VN N4_VN VN_OFF QD_VN QP_VN <<< "$(hub_census_arm vnorm_off layer GGML_CUDA_QK_PAIR_VNORM=0)"
[ "$VN_OFF" -eq 0 ] && pass "GGML_CUDA_QK_PAIR_VNORM=0 prints no VNORM FOLD line (the pair never normalizes the V row)" \
                    || bad  "GGML_CUDA_QK_PAIR_VNORM=0 still folds $VN_OFF V norm(s)"
read -r O_DP H_DP N4_DP VN_DP QD_DP QP_DP <<< "$(hub_census_arm defer_off layer GGML_CUDA_QK_DEFER_PLAIN=0)"
[ "$QP_DP" -eq 0 ] && pass "GGML_CUDA_QK_DEFER_PLAIN=0 prints no skip_plain=1 arm (the decode graph goes back to the rotation's order)" \
                   || bad  "GGML_CUDA_QK_DEFER_PLAIN=0 still reaches the plain-norm arm $QP_DP time(s) -- not the pre-#402 order"

echo
echo "==> D: text identity per split (no -lv: the stream IS the oracle)"
ALL_OFF="GGML_CUDA_FUSE_NORM3=0 GGML_CUDA_ROPE_QK_PAIR_SKIP_PLAIN=0 GGML_CUDA_FUSE_NORM_HUB=0 GGML_CUDA_QK_DEFER_PLAIN=0 GGML_CUDA_QK_PAIR_VNORM=0 GGML_CUDA_FUSE_NORM4=0"
for sm in $SPLITS; do
    ON="$(text_arm moe_on "$sm" "$MODEL")"
    OFF="$(text_arm moe_off "$sm" "$MODEL" $ALL_OFF)"
    N3OFF="$(text_arm moe_n3off "$sm" "$MODEL" GGML_CUDA_FUSE_NORM3=0)"
    QKOFF="$(text_arm moe_qkoff "$sm" "$MODEL" GGML_CUDA_ROPE_QK_PAIR_SKIP_PLAIN=0)"
    HUBNOFF="$(text_arm moe_huboff "$sm" "$MODEL" GGML_CUDA_FUSE_NORM_HUB=0)"
    DPOFF="$(text_arm moe_deferoff "$sm" "$MODEL" GGML_CUDA_QK_DEFER_PLAIN=0)"
    VNOFF="$(text_arm moe_vnoff "$sm" "$MODEL" GGML_CUDA_QK_PAIR_VNORM=0)"
    N4OFF="$(text_arm moe_n4off "$sm" "$MODEL" GGML_CUDA_FUSE_NORM4=0)"
    note "-sm $sm MoE gemma4: on [$ON] all-off [$OFF] norm3-off [$N3OFF] qk-off [$QKOFF]"
    note "                           hub-off [$HUBNOFF] defer-off [$DPOFF] vnorm-off [$VNOFF] norm4-off [$N4OFF]"
    if [ -n "$ON" ] && [ "$ON" = "$OFF" ] && [ "$ON" = "$N3OFF" ] && [ "$ON" = "$QKOFF" ] && \
            [ "$ON" = "$HUBNOFF" ] && [ "$ON" = "$DPOFF" ] && [ "$ON" = "$VNOFF" ] && [ "$ON" = "$N4OFF" ]; then
        pass "-sm $sm: the MoE gemma4 reads one text in all eight arms"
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
        DOFF="$(text_arm dense_off "$sm" "$DENSE" $ALL_OFF)"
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
    NOFF="$(text_arm neutral_off layer "$NEUTRAL" $ALL_OFF)"
    note "$(basename "$NEUTRAL"): on [$NON] off [$NOFF]"
    if [ -n "$NON" ] && [ "$NON" = "$NOFF" ]; then
        pass "the non-gemma4 control reads one text in both arms"
    else
        bad "the non-gemma4 control's text moved"
    fi
    env HIP_VISIBLE_DEVICES="0" MOE_EXPERT_HEATMAP=load GGML_CUDA_QK_PAIR_CENSUS=1 GGML_CUDA_FUSE_NORM3_CENSUS=1 \
        GGML_CUDA_FUSE_NORM_HUB_CENSUS=1 GGML_CUDA_FUSE_NORM4_CENSUS=1 \
        "$LLAMA_CLI" -m "$NEUTRAL" -ngl 99 -p "The capital of France is" -n 4 --seed 42 --temp 0 \
        --no-display-prompt --single-turn -lv 4 > "$TMP/census-neutral.log" 2>&1
    NC="$(grep -c 'NORM3 FUSE' "$TMP/census-neutral.log")"
    NP="$(grep -c 'QK_PAIR ARM .*skip_plain=1' "$TMP/census-neutral.log")"
    NQ="$(grep -c 'QK_PAIR ARM' "$TMP/census-neutral.log")"
    NH="$(grep -c 'NORM_HUB FUSE' "$TMP/census-neutral.log")"
    N4N="$(grep -c 'NORM4 FUSE' "$TMP/census-neutral.log")"
    NV="$(grep -c 'VNORM FOLD' "$TMP/census-neutral.log")"
    [ "$NC" -eq 0 ] && pass "the non-gemma4 control takes no norm3 chain (gemma4's tail shape is what the matcher needs)" \
                    || bad  "the non-gemma4 control fused $NC norm3 chain(s) -- the matcher is not gemma4-shaped"
    [ "$NH" -eq 0 ] && [ "$N4N" -eq 0 ] && [ "$NV" -eq 0 ] \
        && pass "the non-gemma4 control takes no hub, no next-layer norm and no V fold (all three are gemma4-shaped)" \
        || bad  "the non-gemma4 control fused hub=$NH norm4=$N4N vnorm=$NV -- a matcher is claiming a shape it should not"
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
                --ppl "$BUILD_DIR/bin/llama-perplexity" --device "$DEV" --sm "$sm" \
                --pin "MOE_EXPERT_HEATMAP=load" 2>&1 \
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
