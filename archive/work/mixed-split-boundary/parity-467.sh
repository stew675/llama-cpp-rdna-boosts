#!/usr/bin/env bash
# parity-467.sh -- interleaved mixed-vs-one-library parity table on radix (r467 promotion retest).
# Every pair is MIXED then FAT, adjacent, both cards pinned to their tuned DPM state.  Absolute rates are NOT
# comparable across sessions (INVARIANTS r464); only the within-pair ratio is the measurement.
set -uo pipefail

LLAMA="${LLAMA:-$HOME/llama-split}"
MIX="$LLAMA/build-dl/bin/llama-bench"
FAT="$LLAMA/build-fat-dl/bin/llama-bench"
MOE=/llm/models/Qwen4/35B-A3B/Q8_0/Qwen4-35B-A3B-Q8_0-00001-of-00002.gguf
DENSE=/llm/models/Qwen3.8/27B/Q5_K/Qwen3.8-27B-UD-Q5_K_M.gguf
OUT="${OUT:-$HOME/.cache/rdna-boosts/mixed-467}"
mkdir -p "$OUT"
COMMON=(-dev ROCm0/ROCm1 -ts 1/1 -ngl 99 -b 2048 -fa auto -o md)

run() { # run <tag> <bin> <env...> -- <bench args...>
    local tag="$1" bin="$2"; shift 2
    local envs=()
    while [ "$1" != "--" ]; do envs+=("$1"); shift; done
    shift
    echo "### $tag  ($(basename "$bin"))  ${envs[*]}  $*" | tee -a "$OUT/table.log"
    env HIP_VISIBLE_DEVICES=0,1 "${envs[@]}" timeout 1800 "$bin" "$@" 2>&1 \
        | grep -E '^\|' | tail -n +3 | tee -a "$OUT/table.log"
    echo | tee -a "$OUT/table.log"
}

arm() { # arm <name> <env...> -- <args>   ; runs MIXED then FAT
    local name="$1"; shift
    local envs=()
    while [ "$1" != "--" ]; do envs+=("$1"); shift; done
    shift
    run "$name MIX" "$MIX" "${envs[@]}" -- "$@"
    run "$name FAT" "$FAT" "${envs[@]}" -- "$@"
}

: > "$OUT/table.log"

# --- MoE, fully resident, -sm tensor -------------------------------------------------------------
MOE_ARGS=(-m "$MOE" -sm tensor -ncmoe 0 -lzm off -ub 2048)
arm moe_pp2048_seqpar_on  -- "${MOE_ARGS[@]}" -p 2048 -n 0 -r 3
arm moe_pp2048_seqpar_off LLAMA_SEQPAR=0 -- "${MOE_ARGS[@]}" -p 2048 -n 0 -r 3
arm moe_pp8192_seqpar_on  -- "${MOE_ARGS[@]}" -p 8192 -n 0 -r 2
arm moe_pp8192_seqpar_off LLAMA_SEQPAR=0 -- "${MOE_ARGS[@]}" -p 8192 -n 0 -r 2
arm moe_tg128             -- "${MOE_ARGS[@]}" -p 0 -n 128 -r 3

# --- MoE, -sm layer ------------------------------------------------------------------------------
LAYER_ARGS=(-m "$MOE" -sm layer -ncmoe 0 -lzm off -ub 2048)
arm moe_layer_pp2048 -- "${LAYER_ARGS[@]}" -p 2048 -n 0 -r 3
arm moe_layer_tg128  -- "${LAYER_ARGS[@]}" -p 0 -n 128 -r 3

# --- MoE, HOST experts (expert bank in the host tier; residency prior pinned) ---------------------
HOST_ARGS=(-m "$MOE" -sm tensor -ncmoe 39 -lzm off -ub 2048)
arm moe_host_pp2048 MOE_EXPERT_HEATMAP=load LLAMA_SEQPAR=0 -- "${HOST_ARGS[@]}" -p 2048 -n 0 -r 2
arm moe_host_pp8192 MOE_EXPERT_HEATMAP=load LLAMA_SEQPAR=0 -- "${HOST_ARGS[@]}" -p 8192 -n 0 -r 2

# --- dense 27B Q5_K_M ---------------------------------------------------------------------------
DENSE_ARGS=(-m "$DENSE" -sm tensor -ub 2048)
arm dense_pp2048 -- "${DENSE_ARGS[@]}" -p 2048 -n 0 -r 3
arm dense_tg256  -- "${DENSE_ARGS[@]}" -p 0 -n 256 -r 3

echo "done: $OUT/table.log"
