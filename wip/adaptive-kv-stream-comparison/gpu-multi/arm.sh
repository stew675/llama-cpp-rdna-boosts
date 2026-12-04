#!/usr/bin/env bash
# gpu-multi/arm.sh -- ONE arm, ONE process, on a chosen device set and split mode.
#
#   arm.sh LABEL MODEL CTX WINDOW NTOK UB B DEVICES SM [ENV=VAL ...] [-- extra cli args]
#
# The multi-GPU continuation of s3/run.sh: the same six pins, plus an explicit device set and
# `--split-mode`, because on this box every campaign number so far is a single-device one.
#
#   MOE=1        host-expert shape (adds -ncmoe/-lme/-ot and the heatmap pin); MOE=0 for the dense 27B
#   RATE_LV      passed through (a text/rate arm takes NO -lv; a census arm takes -lv 4)
#   PROMPT       prompt file (default prose12 = 63 015 tokens)
#   LOADMODE     default mmap (S3.9: the mapped family needs no LLAMA_LOAD_ANON_MLOCK)
#
# Prints one TSV row: label model devices sm window ntok prefill decode prompt_tok text_sha log
set -euo pipefail

LABEL=$1; MODEL=$2; CTX=$3; WINDOW=$4; NTOK=$5; UB=$6; B=$7; DEVICES=$8; SM=$9; shift 9

ENVS=()
while [[ $# -gt 0 && $1 == *=* && $1 != --* ]]; do ENVS+=("$1"); shift; done
[[ ${#} -gt 0 && $1 == -- ]] && shift
ARGS=("$@")

LLAMA=${LLAMA:-$HOME/llama.cpp/build-rocm/bin/llama-cli}
PROMPT=${PROMPT:-$HOME/.cache/rdna-boosts/s3prompts/prose12.txt}

# STALE-BINARY GUARD: refuse to measure a binary older than the sources it is built from.  A build piped into
# `grep` reports the status of `grep`, so a compile error once ran an arm on the previous binary (2026-12-04).
if [[ ${ARM_ALLOW_STALE:-0} != 1 ]]; then
    src_root=$(cd "$(dirname "$LLAMA")/../.." && pwd)
    newer=$(find "$src_root/src" "$src_root/ggml/src" -type f \( -name '*.cu' -o -name '*.cuh' -o -name '*.cpp' -o -name '*.h' \) \
            -newer "$LLAMA" -print -quit 2>/dev/null || true)
    if [[ -n $newer ]]; then
        echo "STALE BINARY: $newer is newer than $LLAMA -- run gpu-multi/build.sh first" >&2
        exit 2
    fi
fi
LOG=${LOG:-$HOME/.cache/rdna-boosts/s3logs/$LABEL.log}
LV=${RATE_LV:-}
LOADMODE=${LOADMODE:-mmap}
LAZYMODE=${LAZYMODE:-mlockr}
MOE=${MOE:-0}
EXTRACT=$HOME/llama-cpp-rdna-boosts/scripts/extract-generated.py

export HIP_VISIBLE_DEVICES=$DEVICES
export ROCBLAS_USE_HIPBLASLT=${ROCBLAS_USE_HIPBLASLT:-}

HE_ARGS=()
if [[ $MOE == 1 ]]; then
    # The expert-residency PRIOR: the family advances its .moe-heatmap at teardown, so every arm must seed
    # from the same frozen map (the harness file is chmod 444, sha256 checked by the driver).
    ENVS+=(MOE_EXPERT_HEATMAP=load)
    HE_ARGS=(-ncmoe "${NCMOE:-48}" -lme "${LME:-mirror}" -ot 'per_layer_token_embd.*=CPU')
fi

mkdir -p "$(dirname "$LOG")"
env "${ENVS[@]:-IGNORE=1}" timeout 3600 "$LLAMA" \
    -m "$MODEL" -ngl 99 -fa on -ctk q8_0 -ctv q8_0 \
    -c "$CTX" -n "$NTOK" -f "$PROMPT" \
    "${HE_ARGS[@]}" \
    --kv-window "$WINDOW" --temp 0 --seed 42 \
    --no-display-prompt --single-turn $LV \
    -lm "$LOADMODE" -lzm "$LAZYMODE" \
    -ub "$UB" -b "$B" \
    --split-mode "$SM" \
    "${ARGS[@]}" > "$LOG" 2>&1

line=$(grep -o '\[ Prompt:.*\]' "$LOG" | tail -1 || true)
pre=$(sed -n 's/.*\[ Prompt: \([0-9.]*\) t\/s.*/\1/p' <<<"${line:-}" | tail -1)
gen=$(sed -n 's/.*Generation: \([0-9.]*\) t\/s.*/\1/p' <<<"${line:-}" | tail -1)
ntok_p=$(sed -n 's/.*| Generation:.*//p' <<<"${line:-}" | sed -n 's/.*Prompt: \([0-9]*\).*/\1/p')
hash=$(python3 "$EXTRACT" "$LOG" 2>/dev/null | tr -d '\n' || true)
printf '%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\n' \
    "$LABEL" "$(basename "$MODEL" .gguf)" "$DEVICES" "$SM" "$WINDOW" "$NTOK" \
    "${pre:-NA}" "${gen:-NA}" "${ntok_p:-NA}" "${hash:-NA}" "$LOG"
