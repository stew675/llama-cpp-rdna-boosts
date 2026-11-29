#!/usr/bin/env bash
# gfx1201 text arm: stock r381 vs r381+PR, in the default arm (NVFP4 -> MMQ on RDNA4) and in the
# MMB-forced arm (where the patch is live).  3 repeats per side; extracted with the delivery's script.
set -uo pipefail
M=/llm/models/Qwen3.8/27B/NVFP4-Q8_0/Qwen3.8-27B-NVFP4-Q8_0.gguf
B=/home/stew675/llama.cpp/build-rocm
R=/home/stew675/llama-cpp-rdna-boosts
P="$(python3 - <<'EOF'
print(" ".join("Entry %d: the north upper primary bearing at station %d was inspected by crew %d on day %d." % (i, i*7 % 9000, i % 97, i % 365) for i in range(300)))
EOF
)"
run() { # tag bindir extra
    local tag="$1" bin="$2" extra="$3"
    for r in 1 2 3; do
        # shellcheck disable=SC2086
        env HIP_VISIBLE_DEVICES=0 $extra timeout 1800 "$bin/llama-cli" -m "$M" -ngl 99 -fa on -p "$P" -n 48 \
            --seed 42 --temp 0 --no-display-prompt --single-turn > /tmp/t-$tag-$r.log 2>/dev/null
        echo "$tag run$r: $(python3 "$R/scripts/extract-generated.py" /tmp/t-$tag-$r.log)"
    done
}
echo "== default arm (NVFP4 on MMQ) =="
run stock-default   "$B/bin-r381" ""
run patched-default "$B/bin"      ""
echo "== MMB-forced arm (NVFP4 on MMB: the patch is live) =="
FORCE="GGML_CUDA_MMB_TYPES=nvfp4 GGML_CUDA_MMB_DENSE_TYPES=nvfp4"
run stock-forced   "$B/bin-r381" "$FORCE"
run patched-forced "$B/bin"      "$FORCE"
echo "== patched fallback arm (PERM=0 = the old code) =="
run patched-fallback "$B/bin" "$FORCE GGML_CUDA_MMB_FP4_PERM=0"
