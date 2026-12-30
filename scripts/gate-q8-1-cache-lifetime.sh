#!/usr/bin/env bash
# Q8_1 cache lifetime gate (gate 82; GitHub issue #642, @zbldr).
#
# WHY THIS EXISTS
#   The MUL_MAT_ID sort/scatter fallback in ggml/src/ggml-cuda/mm.cu builds stack-local
#   per-expert views (`src0_slice`, `src1_slice`, `dst_slice`) over transient pool buffers and
#   calls the dense ggml_cuda_mul_mat() dispatcher for each expert.  With the delivery's Q8_1
#   activation cache, a dense MMVQ launch keyed that transient stack tensor (and its dead root
#   pointer) into ctx.q8_1_cache.  The inserting node is skipped by q8_1_cache_invalidate_written
#   via old_count, so a LATER graph node walked the dead stack slot's `view_src` and SIGSEGV'd
#   (gfx1101 report: `mov 0xf8(%r12),%r13` with r12 = 0x4 inside the stack slot).
#
#   Since r635 the fallback passes allow_q8_1_cache=false and takes the uncached pool-scratch
#   path, and cache entries resolve/store their root tensor and root data at insertion time so
#   invalidation never dereferences a cached tensor pointer.  The fix changes no arithmetic: the
#   Q8_1 scratch is quantized from the same src1 bytes and the same kernels consume it.
#
# WHAT IT CHECKS
#   perplexity   the reporter's exact llama-perplexity shape on Qwen4-35B-A3B GSQ-RCO-IQ3_XXS
#                (`-c 1024 --chunks 1 -b 4096 -ub 512 -fa on -ngl 99 -ncmoe 7 -ctk q4_0 -ctv q4_0
#                --host-experts pinned --load-mode dio -t 6`) must exit 0, print a `Final estimate:
#                PPL = ...` line, and log no `q8_1 source out of range` / abort / signal death.
#   cli 2x       two fresh same-seed greedy llama-cli starts with the same offload/flags must exit 0,
#                generate non-empty identical text, and not fault.
#   offset views `test-backend-ops -o MUL_MAT_OFFSET_VIEWS` must pass every case (r654, PR #661): two
#                MUL_MATs of one quantized weight on two offset views of one parent in one graph must
#                not share a cache entry (pre-fix 0/24).
#   arena grow   `test-logits-width-probe` with `GGML_CUDA_Q8_1_ARENA_MIB=1` (r700, PR #688): the arena's
#                grow-and-copy path runs repeatedly in a short run; the probe must read width_purity=PASS in
#                both arms and its row hashes must equal the default-32 MiB arm.  Pre-fix the copy is not
#                ordered with the non-blocking streams: the probe fails width purity (Glimmer 30B Q4_K_XL,
#                q8_0 KV, P=256, ~58 growths).
#   faults       the GPU journal over the run window is clean (--no-faults skips).
#
#   The PRE-FIX build fails the perplexity arm with exit 139 (SIGSEGV) on this shape.  A missing
#   model / corpus / binary is a prerequisite error (exit 2), never a vacuous PASS.
#
# Usage: ./gate-q8-1-cache-lifetime.sh [--no-faults] [--keep]
# Env:   LLAMA_PPL (default ~/llama.cpp/build-rocm/bin/llama-perplexity),
#        LLAMA_CLI (default ~/llama.cpp/build-rocm/bin/llama-cli), BIN,
#        TEST_BACKEND_OPS (default $BIN/test-backend-ops), MODEL, MODEL_ALT,
#        PROBE (default $BIN/test-logits-width-probe), ARENA_MODEL, ARENA_PROMPT,
#        PPL_FILE (default /llm/models/wikitext-2-raw/wiki.test.raw), GPU (default 0), NGEN (24),
#        EXTRA_ARGS, KEEPOUT, TIMEOUT.
# Exit:  0 = PASS, 1 = FAIL, 2 = prerequisite.
set -uo pipefail
REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
LLAMA_CLI="${LLAMA_CLI:-$HOME/llama.cpp/build-rocm/bin/llama-cli}"
BIN="${BIN:-$(dirname "$LLAMA_CLI")}"
LLAMA_PPL="${LLAMA_PPL:-$BIN/llama-perplexity}"
TBO="${TEST_BACKEND_OPS:-$BIN/test-backend-ops}"
PROBE="${PROBE:-$BIN/test-logits-width-probe}"
MODEL="${MODEL:-/llm/models/Qwen4/35B-A3B/GSQ-RCO-IQ3_XXS/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf}"
MODEL_ALT="${MODEL_ALT:-$MODEL}"
ARENA_MODEL="${ARENA_MODEL:-/llm/models/Glimmer-1.5/30B/Q4_K_XL/Muse-Glimmer-1.5-30B-UD-Q4_K_XL.gguf}"
ARENA_PROMPT="${ARENA_PROMPT:-$REPO_DIR/prompts/prose-rdna-boosts.txt}"
PPL_FILE="${PPL_FILE:-/llm/models/wikitext-2-raw/wiki.test.raw}"
GPU="${GPU:-0}"
NGEN="${NGEN:-24}"
EXTRA_ARGS="${EXTRA_ARGS:-}"
TIMEOUT="${TIMEOUT:-300}"
FAULTS=1
KEEP=0
while [ $# -gt 0 ]; do
    case "$1" in
        --no-faults) FAULTS=0; shift ;;
        --keep) KEEP=1; shift ;;
        -h|--help) sed -n '2,/^set -uo pipefail/p' "$0" | sed '$d'; exit 0 ;;
        *) echo "usage: $0 [--no-faults] [--keep]" >&2; exit 2 ;;
    esac
done
die() { echo "ERROR: $*" >&2; exit 2; }
[ -x "$LLAMA_CLI" ] || die "no llama-cli at $LLAMA_CLI"
[ -x "$LLAMA_PPL" ] || die "no llama-perplexity at $LLAMA_PPL"
[ -x "$TBO" ] || die "no test-backend-ops at $TBO"
[ -x "$PROBE" ] || die "no test-logits-width-probe at $PROBE"
[ -f "$MODEL" ] || die "no model at $MODEL"
[ -f "$MODEL_ALT" ] || die "no model at $MODEL_ALT"
[ -f "$ARENA_MODEL" ] || die "no arena-grow model at $ARENA_MODEL"
[ -f "$ARENA_PROMPT" ] || die "no arena-grow prompt at $ARENA_PROMPT"
[ -f "$PPL_FILE" ] || die "no perplexity corpus at $PPL_FILE"
TMP="${KEEPOUT:-$(mktemp -d)}"
mkdir -p "$TMP"
cleanup() { [ "$KEEP" = 1 ] || rm -rf "$TMP"; }
trap cleanup EXIT
SINCE="$(date -d '-1 second' '+%Y-%m-%d %H:%M:%S' 2>/dev/null || true)"
FAILED=0
fail() { echo "FAIL: $*" >&2; FAILED=1; }
pass() { echo "PASS: $*"; }
echo "==> Q8_1 cache lifetime gate (gate 82)"
echo "    cli=$LLAMA_CLI ppl=$LLAMA_PPL model=$(basename "$MODEL") gpu=$GPU logs=$TMP"

# The reporter's offload/KV/FA shape: MUL_MAT_ID falls to the per-expert sort/scatter fallback
# whose stack-local src1_slice used to enter q8_1_cache.
SHAPE=(
    -ngl 99 -ncmoe 7 -fa on -ctk q4_0 -ctv q4_0
    --host-experts pinned --load-mode dio -t 6
)

echo "-- perplexity arm (reporter shape, 1 chunk)"
env HIP_VISIBLE_DEVICES="$GPU" HSA_DISABLE_COREDUMP_ON_EXCEPTION=1 \
    timeout "$TIMEOUT" "$LLAMA_PPL" \
    -m "$MODEL" -f "$PPL_FILE" -c 1024 --chunks 1 -b 4096 -ub 512 \
    "${SHAPE[@]}" ${EXTRA_ARGS} > "$TMP/ppl.log" 2>&1
PPL_RC=$?
if [ "$PPL_RC" -eq 0 ]; then
    pass "perplexity arm exit 0"
else
    fail "perplexity arm exit $PPL_RC (pre-fix SIGSEGV = 139)"
fi
if grep -Eq 'Final estimate: PPL = [0-9]' "$TMP/ppl.log"; then
    pass "perplexity arm produced $(grep -E 'Final estimate: PPL =' "$TMP/ppl.log" | tail -1)"
else
    fail "perplexity arm printed no Final estimate PPL line"
fi
if grep -Eq 'q8_1 source out of range|Segmentation fault|core dumped|GGML_ASSERT|GGML_ABORT|Aborted' "$TMP/ppl.log"; then
    fail "perplexity arm logged a fault/abort"
else
    pass "perplexity arm log clean"
fi

echo "-- cli arms (same offload shape, two fresh greedy starts)"
for arm in a b; do
    env HIP_VISIBLE_DEVICES="$GPU" HSA_DISABLE_COREDUMP_ON_EXCEPTION=1 \
        ROCBLAS_USE_HIPBLASLT=0 MOE_EXPERT_HEATMAP=load \
        timeout "$TIMEOUT" "$LLAMA_CLI" \
        -m "$MODEL_ALT" "${SHAPE[@]}" -c 1024 -b 4096 -ub 512 \
        -p "The capital of France is" -n "$NGEN" --seed 42 --temp 0 \
        --no-display-prompt --single-turn ${EXTRA_ARGS} > "$TMP/cli-$arm.log" 2>&1
    RC=$?
    if [ "$RC" -eq 0 ]; then
        pass "cli $arm exit 0"
    else
        fail "cli $arm exit $RC"
    fi
    if grep -Eq 'q8_1 source out of range|Segmentation fault|core dumped|GGML_ASSERT|GGML_ABORT|Aborted' "$TMP/cli-$arm.log"; then
        fail "cli $arm logged a fault/abort"
    else
        pass "cli $arm log clean"
    fi
done
H_A="$(python3 "$REPO_DIR/scripts/extract-generated.py" "$TMP/cli-a.log" 2>/dev/null | sed -nE 's/.*sha=([0-9a-f]+).*/\1/p')"
H_B="$(python3 "$REPO_DIR/scripts/extract-generated.py" "$TMP/cli-b.log" 2>/dev/null | sed -nE 's/.*sha=([0-9a-f]+).*/\1/p')"
echo "    hashes: a=${H_A:-<empty>} b=${H_B:-<empty>}"
if [ -n "$H_A" ] && [ "$H_A" = "$H_B" ]; then
    pass "two fresh cli starts read one greedy hash ($H_A)"
else
    fail "two fresh cli starts differ or generated no text"
fi

echo "-- offset-view key walk arm (test-backend-ops MUL_MAT_OFFSET_VIEWS)"
env HIP_VISIBLE_DEVICES="$GPU" HSA_DISABLE_COREDUMP_ON_EXCEPTION=1 \
    timeout "$TIMEOUT" "$TBO" -o MUL_MAT_OFFSET_VIEWS > "$TMP/offset.log" 2>&1
RC=$?
OFFSET_SUMMARY="$(grep -Eo '[0-9]+/[0-9]+ tests passed' "$TMP/offset.log" | head -1 || true)"
if [ "$RC" -eq 0 ] && [ -n "$OFFSET_SUMMARY" ]; then
    pass "offset-view key walk arm: $OFFSET_SUMMARY"
else
    fail "offset-view key walk arm failed (rc $RC; pre-r654 0/24)"
fi

echo "-- arena-grow width-purity arm (GGML_CUDA_Q8_1_ARENA_MIB=1 vs default 32 MiB)"
for arm in default arena1; do
    if [ "$arm" = arena1 ]; then E="GGML_CUDA_Q8_1_ARENA_MIB=1"; else E=""; fi
    env HIP_VISIBLE_DEVICES="$GPU" KV=q8_0 FA=1 ROCBLAS_USE_HIPBLASLT=0 $E \
        timeout 600 "$PROBE" "$ARENA_MODEL" "$ARENA_PROMPT" 256 512 > "$TMP/arena-$arm.log" 2>&1
    RC=$?
    if [ "$RC" -eq 0 ] && grep -q '^width_purity=PASS' "$TMP/arena-$arm.log" && \
            grep -q '^arm=flat width_purity=PASS' "$TMP/arena-$arm.log" && \
            grep -q '^arm=boundary width_purity=PASS' "$TMP/arena-$arm.log"; then
        pass "arena-grow width probe $arm PASS"
    else
        fail "arena-grow width probe $arm failed (rc $RC; pre-fix arena1 reads width_purity=FAIL)"
    fi
done
if diff -q <(grep '^arm=.*row0_row1_hashes' "$TMP/arena-default.log") \
           <(grep '^arm=.*row0_row1_hashes' "$TMP/arena-arena1.log") >/dev/null 2>&1; then
    pass "arena-grow arm hashes identical to the default 32 MiB arena"
else
    fail "arena-grow arm hashes differ from the default 32 MiB arena"
fi

if [ "$FAULTS" = 1 ] && [ -x "$REPO_DIR/scripts/check-gpu-faults.sh" ]; then
    if bash "$REPO_DIR/scripts/check-gpu-faults.sh" --since "$SINCE" --quiet; then
        pass "GPU journal clean"
    else
        fail "GPU faults in the run window"
    fi
fi

if [ "$FAILED" = 0 ]; then
    echo "PASS (gate 82)"
    exit 0
else
    echo "FAIL (gate 82)"
    exit 1
fi
