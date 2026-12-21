#!/bin/bash
set -u
name="$1"; shift
BIN=/home/stew675/llama.cpp/build-rocm/bin/llama-cli
MODEL=/llm/models/Glimmer-1.5/30B/Q4_K_XL/Muse-Glimmer-1.5-30B-UD-Q4_K_XL.gguf
DRAFT=/llm/models/Glimmer-1.5/30B/Q4_K_XL/dflash-Muse-Glimmer-1.5-30B-Q4_K_M.gguf
PROMPT=/home/stew675/llama-cpp-rdna-boosts/prompts/prose-rdna-boosts.txt
envs=()
args=()
while [ $# -gt 0 ]; do
  case "$1" in
    -c) args+=("$1" "$2"); shift 2;;
    *) if [[ "$1" == *=* && "$1" != -* ]]; then envs+=("$1"); else args+=("$1"); fi; shift;;
  esac
done
env "${envs[@]}" HIP_VISIBLE_DEVICES=0 timeout 300 "$BIN" \
  -m "$MODEL" -md "$DRAFT" \
  --spec-type draft-dflash2 --spec-draft-n-max 15 --draft-p-min 0 \
  -ngl 999 --n-gpu-layers-draft 999 \
  -c 393216 -b 2048 -ub 1024 -ctk q8_0 -ctv q8_0 -fa on -np 1 -t 8 \
  --temp 1.0 --seed 42 -f "$PROMPT" -n 512 \
  --no-display-prompt --single-turn -lv 4 "${args[@]}" > "/tmp/bench592-$name.log" 2>&1
rc=$?
echo "=== $name rc=$rc ==="
grep -E "slot print_timing: id  0 \| task 0 \| (prompt eval time|       eval time|    graphs reused|draft acceptance)|statistics    draft-dflash2|ROCm0 compute buffer size|draft.*cache|KV buffer size" "/tmp/bench592-$name.log" | tail -18
