#!/usr/bin/env bash
# halo follow-up: microtest on gfx1151, a 3-repeat extracted text arm per side, and the decode claim
# (tg128 must be unchanged: MMB is gated by mmb_min_t = 512, so decode never reaches it).
set -uo pipefail
LOG=/tmp/pr379-halo2.log
exec > >(tee -a "$LOG") 2>&1
echo "=== start $(date) ==="
M=/llm/models/Qwen3.8/27B/NVFP4-Q8_0/Qwen3.8-27B-NVFP4-Q8_0.gguf
B="$HOME/llama.cpp/build-rocm"
R="$HOME/llama-cpp-rdna-boosts"

echo "=== microtest on gfx1151 ==="
cd /tmp && ROCM=/opt/rocm-10.2.0-gfx1151
"$ROCM/lib/llvm/bin/clang++" -x hip --offload-arch=gfx1151 -O3 -o microtest-gfx1151 /tmp/microtest.cpp 2>/dev/null
if [ -x microtest-gfx1151 ]; then HIP_VISIBLE_DEVICES=0 timeout 900 ./microtest-gfx1151; else echo "MICROTEST BUILD FAILED"; fi

echo "=== decode arm (tg128), stock vs patched ==="
for arm in stock patched; do
    d="$B/bin-r381"; [ "$arm" = patched ] && d="$B/bin-pr379"
    echo "--- $arm ---"
    HIP_VISIBLE_DEVICES=0 timeout 1800 "$d/llama-bench" -m "$M" -ngl 99 -fa 1 -r 3 -p 0 -n 128 \
        -ub 512 -ctk q8_0 -ctv q8_0 -o md 2>&1 | grep -E "tg128" | tail -1
done

echo "=== text arm: 3 repeats per side, extracted ==="
P="$(python3 - <<'EOF'
print(" ".join("Entry %d: the north upper primary bearing at station %d was inspected by crew %d on day %d." % (i, i*7 % 9000, i % 97, i % 365) for i in range(300)))
EOF
)"
for arm in stock patched; do
    d="$B/bin-r381"; [ "$arm" = patched ] && d="$B/bin-pr379"
    for r in 1 2 3; do
        HIP_VISIBLE_DEVICES=0 timeout 1800 "$d/llama-cli" -m "$M" -ngl 99 -fa on -p "$P" -n 48 --seed 42 --temp 0 \
            --no-display-prompt --single-turn > /tmp/ht-$arm-$r.log 2>/dev/null
        echo "$arm run$r: $(python3 "$R/scripts/extract-generated.py" /tmp/ht-$arm-$r.log)"
    done
done
echo "=== done $(date) ==="
