#!/usr/bin/env bash
# s3/run.sh -- ONE arm, ONE process.  Prints "label | prefill/decode rates | log".
#
#   run.sh LABEL PROMPT NTOK [ENV=VAL ...] [-- extra cli args ...]
#
# The campaign's habits, encoded so an arm cannot drift: HIP_VISIBLE_DEVICES=0 (this box has one
# R9700), no -lv on a rate arm (RATE_LV overrides for a census arm), --single-turn, timeout, one arm
# at a time.  Model/ctx/window come from the environment so a shape is set once per block of arms:
#   MODEL CTX WINDOW NCMOE LME PROMPT_NOTE
set -euo pipefail

LABEL=$1; PROMPT=$2; NTOK=${3:-8}; shift 3

ENVS=()
while [[ $# -gt 0 && $1 == *=* && $1 != --* ]]; do ENVS+=("$1"); shift; done
[[ ${#} -gt 0 && $1 == "--" ]] && shift
ARGS=("$@")

LLAMA=${LLAMA:-$HOME/llama.cpp/build-rocm/bin/llama-cli}
MODEL=${MODEL:-/llm/models/Qwen3.8/Flash-Next/GSQ-IQ3_XXS/Qwen3.8-Flash-Next-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf}
CTX=${CTX:-8192}
WINDOW=${WINDOW:-0}
NCMOE=${NCMOE:-48}
LME=${LME:-mirror}
LOG=${LOG:-$HOME/.cache/rdna-boosts/s3logs/$LABEL.log}
LV=${RATE_LV:-}
UB=${UB:-}
B=${B:-}
if [[ -n $UB ]]; then ARGS+=(-ub "$UB"); fi
if [[ -n $B  ]]; then ARGS+=(-b  "$B");  fi
export HIP_VISIBLE_DEVICES=${HIP_VISIBLE_DEVICES:-0}

mkdir -p "$(dirname "$LOG")"
env "${ENVS[@]:-IGNORE=1}" timeout 900 "$LLAMA" \
    -m "$MODEL" -ngl 99 -fa on -ctk q8_0 -ctv q8_0 \
    -c "$CTX" -n "$NTOK" -f "$PROMPT" \
    -ncmoe "$NCMOE" -lme "$LME" -ot 'per_layer_token_embd.*=CPU' \
    --kv-window "$WINDOW" --temp 0 --seed 42 \
    --no-display-prompt --single-turn $LV "${ARGS[@]}" > "$LOG" 2>&1

line=$(grep -o '\[ Prompt:.*\]' "$LOG" | tail -1)
printf '%-30s | %-34s | %s\n' "$LABEL" "${line:-NO-RATE}" "$LOG"
