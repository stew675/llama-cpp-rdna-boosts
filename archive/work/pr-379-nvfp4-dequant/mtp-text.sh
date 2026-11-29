#!/usr/bin/env bash
# MTP four-axis TEXT arm (no -lv at all: the clean stream extract-generated.py needs), r381 vs r382,
# dense 27B Q8_0, two devices, -n 3000, temp 0, seed 42 -- exactly the acceptance run's flags minus -lv.
# Plus the plain-vs-draft purity spot check on the P axis for each build.
set -uo pipefail
M=/llm/models/Qwen3.8/27B/Q8_0/Qwen3.8-27B-Q8_0.gguf
B=/home/stew675/llama.cpp/build-rocm
R=/home/stew675/llama-cpp-rdna-boosts
OUT=/home/stew675/pr379-arm/logs
mkdir -p "$OUT"
axis_prompt() { case "$1" in P) echo prose-rdna-boosts.txt ;; C) echo code-python.txt ;;
    K) echo recall.txt ;; R) echo reasoning.txt ;; esac; }
axis_rea() { [ "$1" = R ] && echo on || echo off; }
run() { # arm spec axis
    local arm="$1" spec="$2" axis="$3"
    local dir="$B/bin-r381"; [ "$arm" = r382 ] && dir="$B/bin"
    local log="$OUT/mtptext-$arm-$spec-$axis.log"
    HIP_VISIBLE_DEVICES=0,1 GGML_CUDA_DISABLE_GRAPHS=0 timeout 2400 "$dir/llama-cli" \
        --model "$M" --fit false --top-k 20 --threads 8 --parallel 1 \
        --top-p 0.95 --min-p 0.001 --predict 3000 --load-mode mlock \
        --cache-ram 16384 --ctx-size 102400 --flash-attn auto --temperature 0.0 \
        --batch-size 1024 --ubatch-size 1024 --n-gpu-layers all \
        --cache-type-k bf16 --cache-type-v bf16 --ctx-checkpoints 64 \
        --reasoning-budget 65536 --reasoning-preserve --repeat-penalty 1.0 \
        --presence-penalty 1.5 --seed 42 --single-turn \
        --reasoning "$(axis_rea "$axis")" --spec-type "$spec" \
        -f "$R/prompts/$(axis_prompt "$axis")" > "$log" 2>&1
    printf '%-4s %-9s %-2s  %s\n' "$arm" "$spec" "$axis" "$(python3 "$R/scripts/extract-generated.py" "$log")"
}
echo "build spec axis | text (no -lv)"
for arm in r381 r382; do for axis in P C K R; do run "$arm" draft-mtp "$axis"; done; done
echo "== purity: draft-mtp vs none (P axis) =="
for arm in r381 r382; do run "$arm" none P; done
