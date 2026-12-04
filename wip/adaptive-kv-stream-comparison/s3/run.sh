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
# The expert-residency PRIOR must be identical in every arm, or the arms are not comparable: the Flash-Next
# family writes its `.moe-heatmap` sidecar back at teardown (measured: mtime advanced on every arm), so a
# W=0 arm and a W=8192 arm seed DIFFERENT expert sets and the second arm starts from what the first learned
# (INVARIANTS §89: residency selects the MoE kernel set).  `load` = load + seed, never write; the sidecar is
# also chmod 444 so a run that forgets this cannot mutate it.  Override with HEATMAP=1 for a deliberate
# warm-start experiment.
HEATMAP=${HEATMAP:-load}
if [[ $HEATMAP == load ]]; then ENVS+=(MOE_EXPERT_HEATMAP=load); fi
# The host expert tier's own residency policy, from the model's `runme`: WITHOUT these two, an expert miss is
# served from a page cache that is evicting a 71 GB model on a 93 GB box, and the same arm reads 45.0 or 50.6 t/s
# depending on what was cached (measured: identical hit/reach counters, identical arena, 12 % apart).  With them,
# 50.6 twice.  A rate arm on this shape is unreadable without them.
# LOAD MODE IS A RATE VARIABLE, not a load-time detail: `-lm dio` costs the STAGED arm 24.7 -> 16.5 t/s at 63 k
# (fill rate and wait exposure unchanged: it degrades the copy engine's concurrency with compute) and 5 % of
# prefill, while leaving the no-stage baseline at 15.3.  The delivery's Flash-Next `runme` uses `-lm dio`, so this
# is a finding, not a preference -- but for measurement the default is `mmap` (= the CLI's `auto`).
LOADMODE=${LOADMODE:-mmap}
LAZYMODE=${LAZYMODE:-mlockr}
ARGS+=(-lm "$LOADMODE" -lzm "$LAZYMODE")

mkdir -p "$(dirname "$LOG")"
# A dense model has no host expert tier: LME="" skips the three host-expert options (and the recipe's
# heatmap pin, which only means anything with an expert cache).
HE_ARGS=()
if [[ -n ${LME:-} ]]; then HE_ARGS=(-ncmoe "$NCMOE" -lme "$LME" -ot 'per_layer_token_embd.*=CPU'); fi
env "${ENVS[@]:-IGNORE=1}" timeout 1800 "$LLAMA" \
    -m "$MODEL" -ngl 99 -fa on -ctk q8_0 -ctv q8_0 \
    -c "$CTX" -n "$NTOK" -f "$PROMPT" \
    "${HE_ARGS[@]}" \
    --kv-window "$WINDOW" --temp 0 --seed 42 \
    --no-display-prompt --single-turn $LV "${ARGS[@]}" > "$LOG" 2>&1

line=$(grep -o '\[ Prompt:.*\]' "$LOG" | tail -1)
printf '%-30s | %-34s | %s\n' "$LABEL" "${line:-NO-RATE}" "$LOG"
