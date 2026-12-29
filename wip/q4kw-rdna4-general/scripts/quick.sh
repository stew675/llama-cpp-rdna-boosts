#!/bin/bash
set -u
name="$1"; shift
BIN="${BIN:-/home/stew675/llama.cpp/build-rocm/bin/llama-cli}"
NMAX="${NMAX:-15}"
CTK="${CTK:-q8_0}"
CTV="${CTV:-q8_0}"
TEMP="${TEMP:-1.0}"
MODEL=/llm/models/Glimmer-1.5/30B/Q4_K_XL/Muse-Glimmer-1.5-30B-UD-Q4_K_XL.gguf
DRAFT=/llm/models/Glimmer-1.5/30B/Q4_K_XL/dflash-Muse-Glimmer-1.5-30B-Q4_K_M.gguf
PROMPT=/home/stew675/llama-cpp-rdna-boosts/prompts/prose-rdna-boosts.txt
env -u TEMP "$@" HIP_VISIBLE_DEVICES=0 timeout 120 "$BIN" \
  -m "$MODEL" -md "$DRAFT" \
  --spec-type draft-dflash2 --spec-draft-n-max "$NMAX" --draft-p-min 0 \
  -ngl 999 --n-gpu-layers-draft 999 \
  -c 8192 -b 2048 -ub 1024 -ctk "$CTK" -ctv "$CTV" -fa on -np 1 -t 8 \
  --temp "$TEMP" --seed 42 -f "$PROMPT" -n 128 \
  --no-display-prompt --single-turn -lv 4 > "/tmp/quick592-$name.log" 2>&1
rc=$?
eval_line=$(grep -E "slot print_timing: id  0 \| task 0 \|        eval time" "/tmp/quick592-$name.log" | tail -1)
stat_line=$(grep -E "statistics    draft-dflash2" "/tmp/quick592-$name.log" | tail -1)
echo "=== $name n=$NMAX rc=$rc ==="
echo "$eval_line"
echo "$stat_line"
