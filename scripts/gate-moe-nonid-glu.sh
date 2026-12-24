#!/usr/bin/env bash
# MoE non-identity GLU decode fusion gate (gate 79; PR #629).
#
# WHY THIS EXISTS
#   The decode gate+up+GLU fusion (`mul_mat_vec_q_moe`) used to require BOTH routed tables to be
#   identity (fully resident): a partial expert arena stood the fusion down and ran the per-op
#   chain.  PR #629 threads each lane's own slot remap through the fused kernel (`gate_ids` /
#   `gate_ids_stride`), so a non-identity table with a published remap also takes the fused path;
#   `GGML_CUDA_MOE_NONID_GLU=0` restores the pre-change identity-only guard.
#
#   The fusion is value-neutral (the fused launch reads the same arena bytes and remap ids as the
#   per-op chain), so greedy text alone cannot see it: the decode census `mmvq_glu=<in_place>/<staged>`
#   is the oracle, and the kill-switch delta is the non-vacuity check.
#
# WHAT IT CHECKS  (one host-expert shape: Qwen3.6-35B-A3B UD-Q4_K_M, 1 GPU, -ncmoe 24,
#                 explicit 2048 MiB arena, pinned heat prior)
#   HARD census default  -lv 4 reads `decode MoE fusions: ... mmvq_glu=<N>/...` with N > 0 and
#                        `mixed_lanes=0`
#   HARD census kill     GGML_CUDA_MOE_NONID_GLU=0 reads `mixed_lanes=0` and a STRICTLY SMALLER
#                        in-place count (non-vacuity: the default really fused non-identity tables)
#   HARD text            default == kill switch greedy hash (no -lv), non-empty
#   HARD                 every arm exits 0; GPU journal clean
#
# Usage: ./gate-moe-nonid-glu.sh [--no-faults] [--keep]
# Env:   LLAMA_CLI, MODEL, PROMPT, GPU (default 0), CTX (4096), NGEN (32), CACHE_MIB (2048)
# Exit:  0 = PASS, 1 = FAIL, 2 = prerequisite error.
set -uo pipefail
REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
LLAMA_CLI="${LLAMA_CLI:-$HOME/llama.cpp/build-rocm/bin/llama-cli}"
MODEL="${MODEL:-/llm/models/Qwen3.6/35B-A3B/Q4_K_M/Qwen3.6-35B-A3B-UD-Q4_K_M.gguf}"
PROMPT="${PROMPT:-$REPO_DIR/prompts/prose-rdna-boosts.txt}"
GPU="${GPU:-0}"
CTX="${CTX:-4096}"
NGEN="${NGEN:-32}"
CACHE_MIB="${CACHE_MIB:-2048}"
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
echo "==> MoE non-identity GLU decode fusion gate (gate 79)"
echo "    cli=$LLAMA_CLI model=$MODEL gpu=$GPU ctx=$CTX n=$NGEN cache=${CACHE_MIB}MiB logs=$TMP"

run_arm() { # tag spec lv extra_env...
    local tag="$1" spec="$2" lv="$3"; shift 3
    env HIP_VISIBLE_DEVICES="$GPU" MOE_EXPERT_HEATMAP=load ROCBLAS_USE_HIPBLASLT=0 \
        MOE_EXPERT_CACHE_MIB="$CACHE_MIB" OMP_WAIT_POLICY=PASSIVE KMP_BLOCKTIME=0 "$@" \
        timeout 600 "$LLAMA_CLI" -m "$MODEL" -ngl 99 -sm layer -ncmoe 24 -c "$CTX" -b 512 -ub 512 \
        -fa on -t 8 -p "$PROMPT_TEXT" -n "$spec" --seed 42 --temp 0 --single-turn --no-display-prompt $lv > "$TMP/$tag.log" 2>&1
}
hash_of() { python3 "$REPO_DIR/scripts/extract-generated.py" "$TMP/$1.log" 2>/dev/null | sed -nE 's/.*sha=([0-9a-f]+).*/\1/p'; }
need() { grep -Eq "$1" "$2" && pass "$3" || fail "$3"; }

# --- census arms (-lv 4) --------------------------------------------------------------------
run_arm def_c 8 "-lv 4"
[ $? -eq 0 ] || fail "default census arm exit"
run_arm kill_c 8 "-lv 4" GGML_CUDA_MOE_NONID_GLU=0
[ $? -eq 0 ] || fail "kill-switch census arm exit"
need 'MoE expert cache:' "$TMP/def_c.log" "expert cache census present"
need 'decode MoE fusions: .*mmvq_glu=[1-9][0-9]*/[0-9]+ .*mixed_lanes=0' "$TMP/def_c.log" "default mmvq_glu in_place > 0, mixed_lanes=0"
need 'decode MoE fusions: .*mixed_lanes=0' "$TMP/kill_c.log" "kill switch mixed_lanes=0"
DEF_IN=$(sed -nE 's/.*decode MoE fusions: .*mmvq_glu=([0-9]+)\/[0-9]+ .*/\1/p' "$TMP/def_c.log" | head -1)
KILL_IN=$(sed -nE 's/.*decode MoE fusions: .*mmvq_glu=([0-9]+)\/[0-9]+ .*/\1/p' "$TMP/kill_c.log" | head -1)
if [ -n "$DEF_IN" ] && [ -n "$KILL_IN" ] && [ "$DEF_IN" -gt "$KILL_IN" ]; then
    pass "default mmvq_glu in_place $DEF_IN > kill switch $KILL_IN"
else
    fail "mmvq_glu in_place delta (default=$DEF_IN kill=$KILL_IN)"
fi

# --- text arms (no -lv) ---------------------------------------------------------------------
run_arm def "$NGEN" ""
[ $? -eq 0 ] || fail "default text arm exit"
run_arm kill "$NGEN" "" GGML_CUDA_MOE_NONID_GLU=0
[ $? -eq 0 ] || fail "kill-switch text arm exit"
H_DEF=$(hash_of def); H_KILL=$(hash_of kill)
echo "    hashes: default=$H_DEF kill=$H_KILL"
if [ -n "$H_DEF" ] && [ "$H_DEF" = "$H_KILL" ]; then
    pass "default == kill switch greedy hash ($H_DEF)"
else
    fail "greedy text differs between default and kill switch"
fi

if [ "$FAULTS" = 1 ] && [ -x "$REPO_DIR/scripts/check-gpu-faults.sh" ]; then
    if "$REPO_DIR/scripts/check-gpu-faults.sh" --since "$SINCE" --log "$TMP/def.log" --log "$TMP/def_c.log" \
            --log "$TMP/kill.log" --log "$TMP/kill_c.log" >/dev/null 2>&1; then
        pass "GPU journal clean"
    else
        fail "GPU faults (run scripts/check-gpu-faults.sh for detail)"
    fi
fi
if [ "$FAILED" = 0 ]; then echo "GATE 79 PASS"; exit 0; else echo "GATE 79 FAIL"; exit 1; fi
