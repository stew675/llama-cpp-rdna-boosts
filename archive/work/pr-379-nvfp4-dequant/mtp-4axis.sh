#!/usr/bin/env bash
# Adaptive-MTP four-axis gate (MANIFESTS release gate 2, benchmarks/mtp-adaptive-methodology.md),
# r381 vs r382 on the dense 27B Q8_0, TWO devices (layer split: 102400 ctx does not fit one card), ROCm 10.2.
#
# What is compared across the two builds: the generated text per axis (must be byte-identical), the
# draft acceptance (temperature 0, so it must be identical too) and t/s (must not regress).
# Protocol A's plain-vs-draft purity spot check is run on the P axis per build.
set -uo pipefail
M=/llm/models/Qwen3.8/27B/Q8_0/Qwen3.8-27B-Q8_0.gguf
B=/home/stew675/llama.cpp/build-rocm
R=/home/stew675/llama-cpp-rdna-boosts
OUT=/home/stew675/pr379-arm/logs
mkdir -p "$OUT"
axis_prompt() { case "$1" in
    P) echo prose-rdna-boosts.txt ;; C) echo code-python.txt ;;
    K) echo recall.txt ;; R) echo reasoning.txt ;; esac; }
axis_rea() { [ "$1" = R ] && echo on || echo off; }

run() { # build spec axis
    local arm="$1" spec="$2" axis="$3"
    local dir="$B/bin-r381"; [ "$arm" = r382 ] && dir="$B/bin"
    local log="$OUT/mtp-$arm-$spec-$axis.log"
    HIP_VISIBLE_DEVICES=0,1 GGML_CUDA_DISABLE_GRAPHS=0 timeout 2400 "$dir/llama-cli" \
        --model "$M" --fit false --top-k 20 --threads 8 --parallel 1 \
        --top-p 0.95 --min-p 0.001 --predict 3000 --load-mode mlock \
        --cache-ram 16384 --ctx-size 102400 --flash-attn auto --temperature 0.0 \
        --batch-size 1024 --ubatch-size 1024 --n-gpu-layers all \
        --cache-type-k bf16 --cache-type-v bf16 --ctx-checkpoints 64 \
        --reasoning-budget 65536 --reasoning-preserve --repeat-penalty 1.0 \
        --presence-penalty 1.5 --seed 42 --single-turn -lv 4 \
        --reasoning "$(axis_rea "$axis")" --spec-type "$spec" \
        -f "$R/prompts/$(axis_prompt "$axis")" > "$log" 2>&1
    local h; h=$(python3 "$R/scripts/extract-generated.py" "$log" 2>/dev/null)
    local acc rate
    acc=$(grep -oE 'n_drafted: +[0-9]+ +n_accept: +[0-9]+|draft acceptance[^,]*' "$log" | tail -1)
    rate=$(grep -oE '\[ Prompt: [0-9.]+ t/s \| Generation: [0-9.]+ t/s \]' "$log" | tail -1)
    printf '%-4s %-4s %-10s %-34s %-40s %s\n' "$arm" "$spec" "$axis" "$h" "${acc:-<no acceptance line>}" "${rate:-<no rate>}"
}

echo "== tree: $(git -C "$R" rev-parse --short HEAD) ; build r381=$(git -C /home/stew675/llama.cpp rev-parse --short 5f16ee8fe) =="
echo "build spec axis|text|acceptance|rate"
for arm in r381 r382; do
    for axis in P C K R; do run "$arm" draft-mtp "$axis"; done
done
echo "== plain-vs-draft purity spot check (P axis) =="
for arm in r381 r382; do run "$arm" none P; done
