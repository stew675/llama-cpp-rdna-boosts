#!/usr/bin/env bash
# MoE arena fit / identity-graduation gate (gate 78; PRs #627 + #628).
#
# WHY THIS EXISTS
#   The default-on MoE slot planner has two mechanisms that no earlier gate reaches:
#     * non-cliff arena fit (MOE_EXPERT_CACHE_NONCLIFF, default on) replaces the old
#       drop-to-0-slots cliff when a device is a few percent short of full residency;
#     * identity graduation (MOE_EXPERT_CACHE_SIZING_PROMOTE_ID, default on) lifts the
#       legacy n_experts-1 planner cap on near-full (>= 80 %) layers within a bounded
#       prior-loss budget (MOE_EXPERT_CACHE_SIZING_PROMOTE_MAX_LOSS_PP, default 0.15 pp).
#   Both are value-neutral (exact expert reads), so text alone cannot see them: the
#   census + kill-switch delta is the oracle, and the greedy text equality is the
#   safety check.
#
# WHAT IT CHECKS  (default shape: Flash-Next GSQ-RCO-IQ3_S + shared Q4_K_M MTP, 2 GPUs,
#                 -sm layer -c 32768 -b/-ub 6144 -cmoe -lme auto; a near-full arena)
#   census default      L1 sizing line has promote_id=on and promoted > 0
#   census promote_off  MOE_EXPERT_CACHE_SIZING_PROMOTE_ID=0 has promote_id=off promoted=0
#                       and a strictly smaller identity count (non-vacuity)
#   census noncliff     MOE_EXPERT_CACHE_SIZING=0 has "non-cliff arena fit ... zero_layers=0"
#                       and NO legacy "identity-aware placement ... dropped to 0"
#   census legacy       + MOE_EXPERT_CACHE_NONCLIFF=0 has the legacy drop-to-0 line and
#                       NO non-cliff line (negative control)
#   HARD text           default == promote_off == noncliff == legacy greedy hash (no -lv)
#   HARD reserve tier   the default -lv 4 census prints the MTP draft reserve estimate with
#                       compute 384 (PR #627's narrow-ubatch tier at ctx 32768)
#   HARD                every arm exits 0, produces non-empty text; GPU journal clean
#
# Usage: ./gate-moe-sizing.sh [--no-faults] [--keep]
# Env:   LLAMA_CLI, MODEL, MD_MODEL, PROMPT, GPU (default 0,1), CTX, NGEN
# Exit:  0 = PASS, 1 = FAIL, 2 = prerequisite error.
set -uo pipefail
REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
LLAMA_CLI="${LLAMA_CLI:-$HOME/llama.cpp/build-rocm/bin/llama-cli}"
MODEL="${MODEL:-/llm/models/Qwen3.8/Flash-Next/GSQ-RCO-IQ3_S/Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-00001-of-00002.gguf}"
MD_MODEL="${MD_MODEL:-/llm/models/Qwen3.8/Flash-Next/GSQ-RCO-IQ3_S/mtp-Qwen3.8-Flash-Next-shared-Q4_K_M.gguf}"
PROMPT="${PROMPT:-$REPO_DIR/prompts/prose-rdna-boosts.txt}"
GPU="${GPU:-0,1}"
CTX="${CTX:-32768}"
NGEN="${NGEN:-16}"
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
[ -f "$MODEL" ] || die "no model at $MODEL"
[ -f "$MD_MODEL" ] || die "no MTP draft at $MD_MODEL"
[ -f "$PROMPT" ] || die "no prompt at $PROMPT"
TMP="${KEEPOUT:-$(mktemp -d)}"
mkdir -p "$TMP"
cleanup() { [ "$KEEP" = 1 ] || rm -rf "$TMP"; }
trap cleanup EXIT
SINCE="$(date -d '-1 second' '+%Y-%m-%d %H:%M:%S' 2>/dev/null || true)"
FAILED=0
fail() { echo "FAIL: $*" >&2; FAILED=1; }
pass() { echo "PASS: $*"; }
PROMPT_TEXT="$(cat "$PROMPT")"
echo "==> MoE sizing gate (gate 78; non-cliff fit + identity graduation)"
echo "    cli=$LLAMA_CLI model=$MODEL md=$MD_MODEL gpu=$GPU ctx=$CTX n=$NGEN logs=$TMP"

run_arm() { # tag spec lv extra_env...
    local tag="$1" spec="$2" lv="$3"; shift 3
    env HIP_VISIBLE_DEVICES="$GPU" MOE_EXPERT_HEATMAP=load ROCBLAS_USE_HIPBLASLT=0 OMP_WAIT_POLICY=PASSIVE KMP_BLOCKTIME=0 "$@" \
        timeout 900 "$LLAMA_CLI" -m "$MODEL" -md "$MD_MODEL" -ngl 99 -sm layer -c "$CTX" -b 6144 -ub 6144 \
        -fa on -cmoe -lme auto -t 8 --spec-type draft-mtp --spec-draft-n-max 3 --spec-draft-p-min 0 \
        -p "$PROMPT_TEXT" -n "$spec" --seed 42 --temp 0 --single-turn --no-display-prompt $lv > "$TMP/$tag.log" 2>&1
}
hash_of() { python3 "$REPO_DIR/scripts/extract-generated.py" "$TMP/$1.log" 2>/dev/null | sed -nE 's/.*sha=([0-9a-f]+).*/\1/p'; }
need() { grep -Eq "$1" "$2" && pass "$3" || fail "$3"; }
forbid() { grep -Eq "$1" "$2" && fail "$3" || pass "$3"; }

# --- census arms (-lv 4, n=1) -------------------------------------------------------------
run_arm def_c 1 "-lv 4"
[ $? -eq 0 ] || fail "default census arm exit"
run_arm poff_c 1 "-lv 4" MOE_EXPERT_CACHE_SIZING_PROMOTE_ID=0
[ $? -eq 0 ] || fail "promote_off census arm exit"
run_arm nc_c 1 "-lv 4" MOE_EXPERT_CACHE_SIZING=0
[ $? -eq 0 ] || fail "noncliff census arm exit"
run_arm leg_c 1 "-lv 4" MOE_EXPERT_CACHE_SIZING=0 MOE_EXPERT_CACHE_NONCLIFF=0
[ $? -eq 0 ] || fail "legacy census arm exit"

need 'L1 marginal-mass sizing .*promote_id=on promoted=[1-9][0-9]*' "$TMP/def_c.log" "default promotes >0 layers"
DEF_ID=$(sed -nE 's/.*L1 marginal-mass sizing.*identity=([0-9]+) .*/\1/p' "$TMP/def_c.log" | head -1)
POFF_ID=$(sed -nE 's/.*L1 marginal-mass sizing.*identity=([0-9]+) .*/\1/p' "$TMP/poff_c.log" | head -1)
need 'L1 marginal-mass sizing .*promote_id=off promoted=0' "$TMP/poff_c.log" "kill switch sets promote_id=off promoted=0"
if [ -n "$DEF_ID" ] && [ -n "$POFF_ID" ] && [ "$DEF_ID" -gt "$POFF_ID" ]; then
    pass "default identity $DEF_ID > promote_off identity $POFF_ID"
else
    fail "identity delta (default=$DEF_ID promote_off=$POFF_ID)"
fi
need 'non-cliff arena fit .*zero_layers=0' "$TMP/nc_c.log" "non-cliff fit: zero_layers=0"
forbid 'identity-aware placement: .*dropped to 0' "$TMP/nc_c.log" "non-cliff suppresses legacy drop-to-0"
need 'identity-aware placement: .*dropped to 0' "$TMP/leg_c.log" "legacy NONCLIFF=0 restores drop-to-0"
forbid 'non-cliff arena fit' "$TMP/leg_c.log" "legacy NONCLIFF=0 skips non-cliff planner"
need 'common_draft_reserve_estimate: draft reserve estimate .*compute 384' "$TMP/def_c.log" "MTP narrow-ubatch reserve tier (compute 384)"

# --- text arms (no -lv) -------------------------------------------------------------------
for arm in def poff nc leg; do
    case "$arm" in
        def)  run_arm "$arm" "$NGEN" "" ;; 
        poff) run_arm "$arm" "$NGEN" "" MOE_EXPERT_CACHE_SIZING_PROMOTE_ID=0 ;;
        nc)   run_arm "$arm" "$NGEN" "" MOE_EXPERT_CACHE_SIZING=0 ;;
        leg)  run_arm "$arm" "$NGEN" "" MOE_EXPERT_CACHE_SIZING=0 MOE_EXPERT_CACHE_NONCLIFF=0 ;;
    esac
    [ $? -eq 0 ] || fail "$arm text arm exit"
done
H_DEF=$(hash_of def); H_POFF=$(hash_of poff); H_NC=$(hash_of nc); H_LEG=$(hash_of leg)
echo "    hashes: default=$H_DEF promote_off=$H_POFF noncliff=$H_NC legacy=$H_LEG"
if [ -n "$H_DEF" ] && [ "$H_DEF" = "$H_POFF" ] && [ "$H_DEF" = "$H_NC" ] && [ "$H_DEF" = "$H_LEG" ]; then
    pass "all four arms read one greedy hash ($H_DEF)"
else
    fail "greedy text differs across arms"
fi

if [ "$FAULTS" = 1 ] && [ -x "$REPO_DIR/scripts/check-gpu-faults.sh" ]; then
    if "$REPO_DIR/scripts/check-gpu-faults.sh" --since "$SINCE" --log "$TMP/def.log" --log "$TMP/def_c.log" --log "$TMP/nc.log" --log "$TMP/leg.log" >/dev/null 2>&1; then
        pass "GPU journal clean"
    else
        fail "GPU faults (run scripts/check-gpu-faults.sh for detail)"
    fi
fi
if [ "$FAILED" = 0 ]; then echo "GATE 78 PASS"; exit 0; else echo "GATE 78 FAIL"; exit 1; fi
