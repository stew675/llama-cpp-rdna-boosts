#!/usr/bin/env bash
# PR #379 on fingon (gfx1100, RX 7900 XTX): the platform where NVFP4 MMB is DEFAULT ON, so this is
# the delivery-relevant A/B.  Stock r381 vs r381+0001+0002, no env forcing at all.
set -uo pipefail
LOG=/tmp/pr379-fingon.log
exec > >(tee -a "$LOG") 2>&1
echo "=== start $(date) ==="
cd "$HOME/llama.cpp" || exit 1
git fetch -q origin rdna-boosts || { echo "FETCH FAILED"; exit 1; }
git checkout -q -f origin/rdna-boosts || exit 1
echo "rev=$(git rev-parse --short HEAD) tree=$(git rev-parse HEAD^{tree})"
echo "CLEAN: $(git status --porcelain | wc -l) modified"
echo "=== build stock ==="
timeout 3600 "$HOME/bin/build-llama-rocm" > /tmp/pr379-build-stock.log 2>&1 || { echo "BUILD stock FAILED"; tail -20 /tmp/pr379-build-stock.log; exit 1; }
rm -rf build-rocm/bin-r381 && cp -a build-rocm/bin build-rocm/bin-r381 && echo "kept bin-r381"
echo "=== am the PR ==="
git checkout -q -b pr379-arm || exit 1
git am -3 /tmp/0001-*.patch /tmp/0002-*.patch || { echo "AM FAILED"; git am --abort; exit 1; }
echo "rev=$(git rev-parse --short HEAD)"
echo "=== build patched ==="
timeout 3600 "$HOME/bin/build-llama-rocm" > /tmp/pr379-build-patched.log 2>&1 || { echo "BUILD patched FAILED"; tail -20 /tmp/pr379-build-patched.log; exit 1; }
rm -rf build-rocm/bin-pr379 && cp -a build-rocm/bin build-rocm/bin-pr379 && echo "kept bin-pr379"

M=/llm/models/Qwen3.8/27B/NVFP4-Q8_0/Qwen3.8-27B-NVFP4-Q8_0.gguf
B="$HOME/llama.cpp/build-rocm"
echo "=== census: does NVFP4 take MMB by DEFAULT on gfx1100? ==="
HIP_VISIBLE_DEVICES=0 GGML_CUDA_MMB_LOG=1 timeout 900 "$B/bin-r381/llama-bench" -m "$M" -ngl 99 -fa 1 -r 1 -p 512 -n 0 -ub 512 -ctk q8_0 -ctv q8_0 2>&1 | grep -E "MMB_CFG|MMB_DENSE.*nvfp4" | head -6
echo "=== bench: default env, stock vs patched ==="
for arm in stock patched; do
    d="$B/bin-r381"; [ "$arm" = patched ] && d="$B/bin-pr379"
    echo "--- $arm ---"
    HIP_VISIBLE_DEVICES=0 timeout 1800 "$d/llama-bench" -m "$M" -ngl 99 -fa 1 -r 3 -p 512,2048 -n 0 -ub 512 -ctk q8_0 -ctv q8_0 -o md 2>&1 | grep -E "^\| qwen|pp512|pp2048" | tail -3
done
echo "=== text: same-seed greedy, long prompt (prefill reaches MMB) ==="
P="$(python3 - <<'EOF'
print(" ".join("Entry %d: the north upper primary bearing at station %d was inspected by crew %d on day %d." % (i, i*7 % 9000, i % 97, i % 365) for i in range(300)))
EOF
)"
for arm in stock patched; do
    d="$B/bin-r381"; [ "$arm" = patched ] && d="$B/bin-pr379"
    HIP_VISIBLE_DEVICES=0 timeout 1800 "$d/llama-cli" -m "$M" -ngl 99 -fa on -p "$P" -n 48 --seed 42 --temp 0 --no-display-prompt --single-turn > /tmp/pr379-text-$arm.txt 2>/tmp/pr379-text-$arm.err
    echo "$arm: $(sha256sum /tmp/pr379-text-$arm.txt | cut -c1-32)  bytes=$(wc -c < /tmp/pr379-text-$arm.txt)"
done
if cmp -s /tmp/pr379-text-stock.txt /tmp/pr379-text-patched.txt; then echo "TEXT: IDENTICAL"; else echo "TEXT: DIFFERS"; diff <(head -c 400 /tmp/pr379-text-stock.txt) <(head -c 400 /tmp/pr379-text-patched.txt) | head -10; fi
echo "=== done $(date) ==="
