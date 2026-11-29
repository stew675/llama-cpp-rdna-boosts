#!/usr/bin/env bash
# PR #379 A/B on gfx1201: stock r381 vs r381+0001+0002, NVFP4 dense MMB FORCED (RDNA4's default
# mask excludes nvfp4, so without the forcing both arms run MMQ and the comparison is vacuous).
set -uo pipefail
M=/llm/models/Qwen3.8/27B/NVFP4-Q8_0/Qwen3.8-27B-NVFP4-Q8_0.gguf
B=/home/stew675/llama.cpp/build-rocm
LOGS=/home/stew675/pr379-arm/logs
FORCE="GGML_CUDA_MMB_TYPES=nvfp4 GGML_CUDA_MMB_DENSE_TYPES=nvfp4"
run_bench() { # $1=tag $2=bindir $3=extra-env
    local tag="$1" bin="$2" extra="$3"
    # shellcheck disable=SC2086
    env HIP_VISIBLE_DEVICES=0 $extra timeout 1800 "$bin/llama-bench" -m "$M" -ngl 99 -fa 1 -r 3 \
        -p 512,2048 -n 0 -ub 512 -ctk q8_0 -ctv q8_0 -o md > "$LOGS/bench-$tag.log" 2>&1
    echo "--- $tag ---"
    grep -E "^\|" "$LOGS/bench-$tag.log" | tail -3
}
run_bench stock-forced   "$B/bin-r381" "$FORCE"
run_bench patched-forced "$B/bin"      "$FORCE"
run_bench patched-fallback "$B/bin"    "$FORCE GGML_CUDA_MMB_FP4_PERM=0"
run_bench stock-default  "$B/bin-r381" ""
run_bench patched-default "$B/bin"     ""
