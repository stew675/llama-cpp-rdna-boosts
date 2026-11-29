#!/usr/bin/env bash
# PR #379 on halo (gfx1151, RDNA3_5): the OTHER platform where NVFP4 MMB is DEFAULT ON (non-RDNA4
# weight-type mask).  Waits for any in-flight build to finish first, then A/Bs stock r381 vs
# r381+0001+0002 with NO env forcing, plus the bit-identity KLD arm (patched default vs its own
# GGML_CUDA_MMB_FP4_PERM=0 fallback).
set -uo pipefail
LOG=/tmp/pr379-halo.log
exec > >(tee -a "$LOG") 2>&1
echo "=== start $(date) ==="

# never touch a tree that is being built
for _ in $(seq 1 240); do
    if ! pgrep -f "cmake --build|gmake -f Makefile" >/dev/null 2>&1; then break; fi
    echo "waiting for the in-flight build to finish ($(date +%H:%M:%S))"
    sleep 60
done
if pgrep -f "cmake --build|gmake -f Makefile" >/dev/null 2>&1; then echo "BUILD STILL RUNNING after 4h; abort"; exit 1; fi

cd "$HOME/llama.cpp" || exit 1
git checkout -q 5f16ee8fe || { echo "checkout 5f16ee8fe FAILED"; exit 1; }
echo "rev=$(git rev-parse --short HEAD) tree=$(git rev-parse HEAD^{tree})"
echo "CLEAN: $(git status --porcelain | wc -l) modified"
[ -x build-rocm/bin/llama-bench ] || { echo "no build-rocm/bin/llama-bench"; exit 1; i=1; }
rm -rf build-rocm/bin-r381 && cp -a build-rocm/bin build-rocm/bin-r381 && echo "kept bin-r381"

echo "=== am the PR ==="
git checkout -q -B pr379-arm 5f16ee8fe || exit 1
git am -3 /tmp/0001-*.patch /tmp/0002-*.patch || { echo "AM FAILED"; git am --abort; exit 1; }
echo "rev=$(git rev-parse --short HEAD)"
echo "=== build patched (incremental: one .cu) ==="
timeout 3600 "$HOME/bin/build-llama-rocm" > /tmp/pr379-build-patched.log 2>&1 \
    || { echo "BUILD patched FAILED"; tail -20 /tmp/pr379-build-patched.log; exit 1; }
rm -rf build-rocm/bin-pr379 && cp -a build-rocm/bin build-rocm/bin-pr379 && echo "kept bin-pr379"

M=/llm/models/Qwen3.8/27B/NVFP4-Q8_0/Qwen3.8-27B-NVFP4-Q8_0.gguf
B="$HOME/llama.cpp/build-rocm"
echo "=== census: does NVFP4 take MMB by DEFAULT on gfx1151? ==="
HIP_VISIBLE_DEVICES=0 GGML_CUDA_MMB_LOG=1 timeout 1800 "$B/bin-r381/llama-bench" -m "$M" -ngl 99 -fa 1 -r 1 -p 512 -n 0 -ub 512 -ctk q8_0 -ctv q8_0 2>&1 | grep -E "MMB_CFG|MMB_DENSE.*nvfp4" | head -5
echo "=== bench: default env, stock vs patched (r 3) ==="
for arm in stock patched; do
    d="$B/bin-r381"; [ "$arm" = patched ] && d="$B/bin-pr379"
    echo "--- $arm ---"
    HIP_VISIBLE_DEVICES=0 timeout 3600 "$d/llama-bench" -m "$M" -ngl 99 -fa 1 -r 3 -p 512,2048 -n 0 -ub 512 -ctk q8_0 -ctv q8_0 -o md 2>&1 | grep -E "pp512|pp2048" | tail -2
done
echo "=== text: same-seed greedy, long prompt (prefill reaches MMB) ==="
P="$(python3 - <<'EOF'
print(" ".join("Entry %d: the north upper primary bearing at station %d was inspected by crew %d on day %d." % (i, i*7 % 9000, i % 97, i % 365) for i in range(300)))
EOF
)"
for arm in stock patched; do
    d="$B/bin-r381"; [ "$arm" = patched ] && d="$B/bin-pr379"
    HIP_VISIBLE_DEVICES=0 timeout 3600 "$d/llama-cli" -m "$M" -ngl 99 -fa on -p "$P" -n 48 --seed 42 --temp 0 --no-display-prompt --single-turn > /tmp/pr379-text-$arm.txt 2>/tmp/pr379-text-$arm.err
    echo "$arm: $(sha256sum /tmp/pr379-text-$arm.txt | cut -c1-32)  bytes=$(wc -c < /tmp/pr379-text-$arm.txt)"
done
if cmp -s /tmp/pr379-text-stock.txt /tmp/pr379-text-patched.txt; then echo "TEXT: IDENTICAL"; else echo "TEXT: DIFFERS"; fi
echo "=== done $(date) ==="
