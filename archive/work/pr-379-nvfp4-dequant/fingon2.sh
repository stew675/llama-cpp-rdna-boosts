#!/usr/bin/env bash
# fingon follow-up: (1) the exactness microtest compiled for gfx1100, (2) a proper text arm via the
# delivery's extractor with 3 repeats per side, so a spread can be told from a difference.
set -uo pipefail
LOG=/tmp/pr379-fingon2.log
exec > >(tee -a "$LOG") 2>&1
echo "=== start $(date) ==="
M=/llm/models/Qwen3.8/27B/NVFP4-Q8_0/Qwen3.8-27B-NVFP4-Q8_0.gguf
B="$HOME/llama.cpp/build-rocm"
R="$HOME/llama-cpp-rdna-boosts"

echo "=== microtest on gfx1100 (the LUT/perm/pack codegen is not the same as gfx12) ==="
cd /tmp && ROCM=/opt/rocm-10.2.0-gfx1100
"$ROCM/lib/llvm/bin/clang++" -x hip --offload-arch=gfx1100 -O3 -o microtest-gfx1100 /tmp/microtest.cpp 2>/dev/null
if [ -x microtest-gfx1100 ]; then HIP_VISIBLE_DEVICES=0 timeout 600 ./microtest-gfx1100; else echo "MICROTEST BUILD FAILED"; fi

echo "=== text arm: 3 repeats per side, extracted with the delivery's script ==="
P="$(python3 - <<'EOF'
print(" ".join("Entry %d: the north upper primary bearing at station %d was inspected by crew %d on day %d." % (i, i*7 % 9000, i % 97, i % 365) for i in range(300)))
EOF
)"
for arm in stock patched; do
    d="$B/bin-r381"; [ "$arm" = patched ] && d="$B/bin-pr379"
    for r in 1 2 3; do
        HIP_VISIBLE_DEVICES=0 timeout 1800 "$d/llama-cli" -m "$M" -ngl 99 -fa on -p "$P" -n 48 --seed 42 --temp 0 \
            --no-display-prompt --single-turn > /tmp/t-$arm-$r.log 2>/dev/null
        echo "$arm run$r: $(python3 "$R/scripts/extract-generated.py" /tmp/t-$arm-$r.log)"
    done
done
echo "=== done $(date) ==="
