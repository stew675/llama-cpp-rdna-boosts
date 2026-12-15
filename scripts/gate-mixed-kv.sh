#!/usr/bin/env bash
# Mixed K/V cache gate -- block `0004`'s dispatch (PR #312, @mjohanning99; optional block `0101` from r288 to
# r513, block 17 in r287, and folded into the FA family layer's code at r513 with the pair list unchanged).
#
# It is NOT a default release gate, and since r513 the reason is structural rather than a packaging choice:
# the dispatch is in the default set but the mixed PAIRS are not in the delivery's `GGML_CUDA_FA_QUANTS`
# default (seven diagonal pairs), so a release build compiles no mixed instance, the context gate refuses
# every mixed pair, and every arm here would be vacuous.  This gate therefore needs a SECOND build of the
# same tree with `-DGGML_CUDA_FA_QUANTS=<the 7 default diagonals>;q8_0-q4_0;q8_0-q5_1`:
#
#   bash scripts/gate-mixed-kv.sh --build        # builds the FA quant set the pair needs, then runs the arms
#
# Without `--build` the gate refuses a default build rather than print a vacuous PASS.  The quant list names
# only LIVE types -- r443 retired `q4_1`/`q5_0`, so neither can be a diagonal or a mixed operand (a stale name
# is a configure error).
#
# WHY THIS EXISTS:
#   Optional block 0101 lets a q8_0 K cache be paired with a q4_0 or q5_1 V cache on a model whose
#   attention layers are all 256-wide, reading each operand through its own dequant arm instead of
#   staging both through the whole-cache F16 scratch.  It touches three things that can drift
#   INDEPENDENTLY (the tile instantiation, the F16-scratch allocator, the RDNA4 band predicate) and
#   the delivery has broken exactly this contract three times (the missing q4_0 arm, the mixed-K/V
#   NaNs, the missing RDNA2 bf16 scratch).  The gate therefore proves the kernel CONTRACT against the
#   CPU reference, then the width-purity contract, then that both cache arms run and that the pairs
#   the code cannot serve are still refused -- not just that a run completes.
#
# THE ARMS (all required unless --quick):
#   1. test-backend-ops -o FLASH_ATTN_EXT, three settings: the default (native read), the staged
#      kill-switch (GGML_CUDA_FA_KV_MIXED=0) and all-staged (GGML_CUDA_FA_KV_NATIVE=0), plus
#      test-backend-ops -o FLASH_ATTN_QSA (the op-matrix oracle covering mixed K=q8_0 / V=q4_0|q5_1
#      on both the VEC decode/verify path and the QSA3 packed-block WMMA pack kernels).  It builds
#      mixed pairs directly, which bypasses the context gate -- that is how the original NaN was
#      found -- so it is the oracle for both the tile and QSA contracts.
#   2. W=1..8 width purity (test-logits-width-probe) for q8_0/q8_0 and each mixed pair, at the
#      requested split.  Every row must be bit-identical to W=8 (maxdiff 0): a mixed pair is a new
#      kernel family, and the verify width may not select a different reduction order.
#   3. A real load + greedy decode for q8_0/q8_0 (the same-type control) and each mixed pair, so the
#      context gate, the graph and the launcher are exercised together (the op test never builds a
#      KV cache).
#   4. The non-256 refusal and the qwen4exp QSA/QSA3 mixed-KV arm:
#      - A model whose heads are not 256-wide (--other-model) must still fail at context creation
#        with the "models require the same K and V cache types" message; a refusal that does not
#        fire is a FAIL.
#      - A qwen4exp model (--qsa-model) now supports native mixed K=q8_0 with V=q4_0 or q5_1 in
#        both QSA decode and QSA3 packed prefill (when the pair is compiled into GGML_CUDA_FA_QUANTS),
#        so this arm exercises the supported mixed pairs on --qsa-model and verifies that context
#        creation succeeds with no CPU FlashAttention fallback and produces greedy tokens.
#      **Both models are DEFAULTED** (override with --other-model / --qsa-model): a MISSING file is
#      a FAIL, and --no-refusals skips the refusal check (counted as SKIPPED, denying a clean
#      "N/N PASS" verdict).
#   5. check-gpu-faults.sh over the gate's own window.
#
# USAGE:
#   ./gate-mixed-kv.sh [options]
#     --model FILE       model with 256-wide attention heads (default: the 27B Q4_K_M)
#     --prompt FILE      prompt for the width probe / text arm (default: prompts/prose-rdna-boosts.txt)
#     --device LIST      HIP_VISIBLE_DEVICES for the width/text arms (default: 0,1,2)
#     --split MODE       0 = none, otherwise SPLIT=<MODE> for the probe and -sm MODE (default: tensor)
#     --p N / --ub N     width-probe prompt / ubatch (default: 1500 / 512)
#     --other-model FILE a model whose attention heads are NOT all 256-wide, for the refusal arm
#                        (default: the Ling-3.0-tiny on this box)
#     --qsa-model FILE   a qwen4exp model, for the QSA/QSA3 mixed-KV arm (default: Qwen3.8-Flash-Next
#                        GSQ-RCO-IQ3_XXS)
#     --no-refusals      skip the non-256 refusal arm on purpose; it is counted as SKIPPED and the
#                        verdict is printed as PASS (INCOMPLETE)
#     --quick            skip 1's staged arms and 2's individual pairs (the fast smoke)
#     --no-faults        skip the kernel-journal check (a box with no readable journal)
#   Environment: BUILD (default ~/llama.cpp/build-rocm), ROCM_DIR, JOBS are not used here.
#
# Exit: 0 all arms pass, 1 a check failed, 2 usage/prereq error.
set -uo pipefail

REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
BUILD="${BUILD:-$HOME/llama.cpp/build-rocm}"
MODEL="${MODEL:-/llm/models/Qwen3.8/27B/Q4_K_M/Qwen3.8-27B-UD-Q4_K_M.gguf}"
PROMPT="${PROMPT:-$REPO_DIR/prompts/prose-rdna-boosts.txt}"
DEVICE="${DEVICE:-0,1,2}"
SPLIT="${SPLIT:-tensor}"
P="${P:-1500}"
UB="${UB:-512}"
# The two REFUSAL models are DEFAULTED, not opt-in: an unpassed model used to make the arm a silent
# no-op that was not counted, so a run could print "N/N PASS" without ever exercising arm 4 (r328's
# record reads 12/12 for exactly that reason).  A missing file FAILS; --no-refusals is the explicit
# opt-out and it is counted, so the verdict says INCOMPLETE instead of N/N.
OTHER_MODEL="${OTHER_MODEL:-/llm/models/Ling/3.0-tiny/IQ4_NL/Ling-3.0-tiny-IQ4_NL.gguf}"
QSA_MODEL="${QSA_MODEL:-/llm/models/Qwen3.8/Flash-Next/GSQ-IQ3_XXS/Qwen3.8-Flash-Next-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf}"
QUICK=0
FAULTS=1
NO_REFUSALS=0
BUILDIT=0
LLAMA_SRC="${LLAMA_SRC:-$HOME/llama-scratch}"      # the OPTIONAL-applied tree (gate 47 applies it there)
MIXED_BUILD_DIR="${MIXED_BUILD_DIR:-build-rocm-mixedkv}"
# The FA quant set this artifact needs: the delivery's default diagonals PLUS its two mixed pairs.  Naming a
# retired type here is a configure error, which is the point (`AGENTS.md` T-6): r443 retired `q4_1`/`q5_0`, so
# neither can appear as a diagonal or as a mixed operand.  Derived from the delivery's own default in
# `ggml/CMakeLists.txt` so the two cannot drift.
MIXED_QUANTS="${MIXED_QUANTS:-q4_0-q4_0;q5_1-q5_1;q8_0-q8_0;bf16-bf16;f16-f16;iq4_nl-iq4_nl;f8_e4m3-f8_e4m3;q8_0-q4_0;q8_0-q5_1}"

usage() { sed -n '2,/^set -uo/p' "${BASH_SOURCE[0]}" | sed 's/^# \?//; /^set -uo/d'; exit "${1:-0}"; }
while [ $# -gt 0 ]; do
    case "$1" in
        --model)       MODEL="$2"; shift 2 ;;
        --prompt)      PROMPT="$2"; shift 2 ;;
        --device)      DEVICE="$2"; shift 2 ;;
        --split)       SPLIT="$2"; shift 2 ;;
        --p)           P="$2"; shift 2 ;;
        --ub)          UB="$2"; shift 2 ;;
        --other-model) OTHER_MODEL="$2"; shift 2 ;;
        --qsa-model)   QSA_MODEL="$2"; shift 2 ;;
        --quick)       QUICK=1; shift ;;
        --no-refusals) NO_REFUSALS=1; shift ;;
        --no-faults)   FAULTS=0; shift ;;
        --build)       BUILDIT=1; shift ;;
        -h|--help)     usage 0 ;;
        *) echo "gate-mixed-kv: unknown argument '$1'" >&2; usage 2 ;;
    esac
done

BIN="$BUILD/bin"
CLI="$BIN/llama-cli"
OPS="$BIN/test-backend-ops"
PROBE="$BIN/test-logits-width-probe"
for f in "$CLI" "$OPS" "$PROBE"; do
    [ -x "$f" ] || { echo "gate-mixed-kv: missing $f (build $BUILD)" >&2; exit 2; }
done
[ -f "$MODEL" ]  || { echo "gate-mixed-kv: no model $MODEL" >&2; exit 2; }
[ -f "$PROMPT" ] || { echo "gate-mixed-kv: no prompt $PROMPT" >&2; exit 2; }

FIRST_DEV="${DEVICE%%,*}"
t0="$(date '+%Y-%m-%d %H:%M:%S')"

# ---- 0. the BUILD must be able to exercise the mixed pairs at all ------------
#
# With the default `GGML_CUDA_FA_QUANTS` (the seven diagonal pairs, r433; nine from r404 to r432) the three
# mixed pairs are compiled OUT
# (`-DGGML_CUDA_FA_Q8_0_Q4_0=0`), so 0101 refuses the pair (it is UNSUPPORTED, not staged) and NO arm of this
# gate tests the feature -- a "PASS" there is vacuous and the width-purity arms fail.  Before that refusal the
# f16-staging fallback ABORTED with `HSA_STATUS_ERROR_MEMORY_FAULT` in `dequantize_block<..., dequantize_q4_0>`
# at head 256 on gfx1201 and the process then spun (measured 2026-12-04: 32 min at 100 % CPU).  So refuse a
# default-quants build HERE: a vacuous PASS and a wedged run are both worse than no verdict
# (`MANIFESTS.md` gate 7 names the arms; the artifact that used to carry this code is gone).
CACHE_DIR="$BUILD"
[ -f "$CACHE_DIR/CMakeCache.txt" ] || CACHE_DIR="$(dirname "$BUILD")"
if [ -f "$CACHE_DIR/CMakeCache.txt" ]; then
    quants="$(sed -n 's/^GGML_CUDA_FA_QUANTS:STRING=//p' "$CACHE_DIR/CMakeCache.txt" | head -1)"
    missing=""
    for pair in q8_0-q4_0 q8_0-q5_1; do
        case ";$quants;" in *";$pair;"*) ;; *) missing="$missing $pair" ;; esac
    done
    if [ -n "$missing" ]; then
        echo "gate-mixed-kv: this build cannot exercise the mixed K/V pairs -- GGML_CUDA_FA_QUANTS lacks$missing" >&2
        echo "  ($CACHE_DIR/CMakeCache.txt: GGML_CUDA_FA_QUANTS=$quants)" >&2
        echo "  the context gate refuses an uncompiled mixed pair (it is UNSUPPORTED, so the op takes the CPU backend), which" >&2
        echo "  makes every arm here vacuous or failing." >&2
        if [ "$BUILDIT" = 0 ]; then
            echo "  Pass --build to have this gate build the mixed-pair configuration (it is a SECOND build:" >&2
            echo "  the pair's tile TUs are not in the delivery's default FA quant list, by design), or do it by hand:" >&2
            echo "    cd $LLAMA_SRC && EXTRA_CMAKE_FLAGS='-DGGML_CUDA_FA_QUANTS=$MIXED_QUANTS' \\" >&2
            echo "      BUILD_DIR=$MIXED_BUILD_DIR ~/bin/build-llama-rocm" >&2
            echo "    BUILD=$LLAMA_SRC/$MIXED_BUILD_DIR $0" >&2
            exit 2
        fi
        echo "  --build: building $LLAMA_SRC with GGML_CUDA_FA_QUANTS=$MIXED_QUANTS into $MIXED_BUILD_DIR" >&2
        if [ ! -d "$LLAMA_SRC/ggml" ]; then
            echo "gate-mixed-kv: no llama.cpp tree at $LLAMA_SRC (set LLAMA_SRC)" >&2
            exit 2
        fi
        # The tree must already be the OPTIONAL-applied one -- apply it with gate 47, which also proves it builds.
        ( cd "$LLAMA_SRC" && EXTRA_CMAKE_FLAGS="-DGGML_CUDA_FA_QUANTS=$MIXED_QUANTS" \
              BUILD_DIR="$MIXED_BUILD_DIR" ~/bin/build-llama-rocm ) || {
            echo "gate-mixed-kv: the artifact build failed" >&2; exit 2; }
        BUILD="$LLAMA_SRC/$MIXED_BUILD_DIR"
        BIN="$BUILD/bin"
        CLI="$BIN/llama-cli"; OPS="$BIN/test-backend-ops"; PROBE="$BIN/test-logits-width-probe"
        for f in "$CLI" "$OPS" "$PROBE"; do
            [ -x "$f" ] || { echo "gate-mixed-kv: missing $f (build $BUILD)" >&2; exit 2; }
        done
        echo "  --build: using BUILD=$BUILD"
    fi
fi

FAIL=0
CHECKS=0
SKIPPED=0
pass() { CHECKS=$((CHECKS+1)); printf '  PASS  %s\n' "$*"; }
fail() { CHECKS=$((CHECKS+1)); FAIL=$((FAIL+1)); printf '  FAIL  %s\n' "$*" >&2; }
skip() { CHECKS=$((CHECKS+1)); SKIPPED=$((SKIPPED+1)); printf '  SKIP  %s\n' "$*"; }

echo "==> mixed K/V gate (block 0004's dispatch -- run on a build that LISTS the mixed pairs)"
echo "    build=$BUILD"
echo "    model=$MODEL"
echo "    prompt=$PROMPT (P=$P ub=$UB)  device=$DEVICE split=${SPLIT:-none}"
echo

# ---- 1. the op-level contract, on the first device ----------------------------
if [ "$QUICK" = 0 ]; then
    for arm in default mixed0 native0; do
        envs=()
        case "$arm" in
            mixed0)  envs=(GGML_CUDA_FA_KV_MIXED=0) ;;
            native0) envs=(GGML_CUDA_FA_KV_NATIVE=0) ;;
        esac
        log="$(mktemp)"
        if HIP_VISIBLE_DEVICES="$FIRST_DEV" env "${envs[@]}" timeout 2400 \
                "$OPS" test -o FLASH_ATTN_EXT >"$log" 2>&1; then
            # The line is "  7021/7021 tests passed"; require a clean N/N (not just any pass line)
            # and a case-sensitive FAIL/NaN (the log's own "alloc failures"/"fail-soft" must not match).
            line="$(grep -oE '[0-9]+/[0-9]+ tests passed' "$log" | tail -1)"
            if [ -n "$line" ] && ! grep -qE 'FAIL|NaN' "$log" && \
                    awk -F'[/ ]' '{exit !($1 == $2 && $1 > 0)}' <<<"$line"; then
                pass "FLASH_ATTN_EXT ($arm) $line"
            else
                fail "FLASH_ATTN_EXT ($arm): no clean N/N pass (${line:-none})"
            fi
        else
            fail "FLASH_ATTN_EXT ($arm) exited non-zero (log $log)"
        fi
        [ "$FAIL" = 0 ] || { echo "    log: $log"; break; }
        rm -f "$log"
    done
    if [ "$FAIL" = 0 ]; then
        log="$(mktemp)"
        if HIP_VISIBLE_DEVICES="$FIRST_DEV" timeout 1800 \
                "$OPS" test -o FLASH_ATTN_QSA >"$log" 2>&1; then
            line="$(grep -oE '[0-9]+/[0-9]+ tests passed' "$log" | tail -1)"
            if [ -n "$line" ] && ! grep -qE 'FAIL|NaN' "$log" && \
                    awk -F'[/ ]' '{exit !($1 == $2 && $1 > 0)}' <<<"$line"; then
                pass "FLASH_ATTN_QSA (mixed K8V4/K8V5_1 + QSA3 pack oracle) $line"
            else
                fail "FLASH_ATTN_QSA: no clean N/N pass (${line:-none})"
            fi
        else
            fail "FLASH_ATTN_QSA exited non-zero (log $log)"
        fi
        [ "$FAIL" = 0 ] && rm -f "$log" || echo "    log: $log"
    fi
fi

# ---- 2. width purity for the same-type control and each reachable pair --------
pairs="q8_0 q5_1 q4_0"
[ "$QUICK" = 1 ] && pairs="q5_1"
for kvv in $pairs; do
    log="$(mktemp)"
    if HIP_VISIBLE_DEVICES="$DEVICE" SPLIT="$SPLIT" FA=1 KV=q8_0 KVV="$kvv" \
            timeout 1800 "$PROBE" "$MODEL" "$PROMPT" "$P" "$UB" >"$log" 2>&1; then
        if grep -q 'width_purity=PASS' "$log"; then
            pass "width purity q8_0/$kvv (W=1..8, split=${SPLIT:-none})"
        else
            fail "width purity q8_0/$kvv: no PASS line (log $log)"
        fi
    else
        fail "width purity q8_0/$kvv exited non-zero (log $log)"
    fi
    [ "$FAIL" = 0 ] || { echo "    log: $log"; break; }
    rm -f "$log"
done

# ---- 3. a real load + greedy decode for the control and each pair -------------
# The text hash is not compared to a stock build (the cache type moves the numerics); the point is
# that the context gate, the launcher and the graph accept the pair, and that the run produces text.
text_pairs="$pairs"
for kvv in $text_pairs; do
    log="$(mktemp)"
    args=()
    [ -n "$SPLIT" ] && args=(-sm "$SPLIT")
    if HIP_VISIBLE_DEVICES="$DEVICE" timeout 900 "$CLI" -m "$MODEL" -ngl 99 "${args[@]}" \
            -fa on --cache-type-k q8_0 --cache-type-v "$kvv" -c 8192 \
            -f "$PROMPT" -n 32 --seed 42 --temp 0 --no-display-prompt --single-turn \
            >"$log" 2>&1; then
        if grep -q 'models require the same K and V cache types' "$log"; then
            fail "text q8_0/$kvv was refused (the pair should be accepted; log $log)"
        else
            pass "text q8_0/$kvv (32 greedy tokens)"
        fi
    else
        fail "text q8_0/$kvv exited non-zero (log $log)"
    fi
    [ "$FAIL" = 0 ] || { echo "    log: $log"; break; }
    rm -f "$log"
done

# ---- 4. non-256 refusal and qwen4exp QSA/QSA3 mixed-KV arm -------------------
refusal() {
    local model="$1" why="$2"
    if [ ! -f "$model" ]; then
        fail "refusal ($why): no model $model -- pass --other-model, or --no-refusals to skip this arm on purpose"
        return
    fi
    log="$(mktemp)"
    HIP_VISIBLE_DEVICES="$FIRST_DEV" timeout 300 "$CLI" -m "$model" -ngl 99 -fa on \
        --cache-type-k q8_0 --cache-type-v q5_1 -c 4096 -p "hi" -n 1 --temp 0 \
        --no-display-prompt --single-turn >"$log" 2>&1
    if grep -q 'models require the same K and V cache types' "$log"; then
        pass "refusal ($why)"
    else
        fail "refusal ($why): the mixed pair was NOT refused (log $log)"
    fi
    rm -f "$log"
}
qsa_mixed() {
    local model="$1"
    if [ ! -f "$model" ]; then
        fail "qwen4exp QSA mixed-KV: no model $model -- pass --qsa-model"
        return
    fi
    local qsa_pairs="q4_0 q5_1"
    [ "$QUICK" = 1 ] && qsa_pairs="q4_0"
    local args=()
    [ -n "$SPLIT" ] && args=(-sm "$SPLIT")
    for kvv in $qsa_pairs; do
        log="$(mktemp)"
        if HIP_VISIBLE_DEVICES="$DEVICE" timeout 900 "$CLI" -m "$model" -ngl 99 "${args[@]}" \
                -fa on --cache-type-k q8_0 --cache-type-v "$kvv" -c 8192 \
                -f "$PROMPT" -n 32 --seed 42 --temp 0 --no-display-prompt --single-turn -lv 2 \
                >"$log" 2>&1; then
            if grep -q 'models require the same K and V cache types' "$log"; then
                fail "qwen4exp QSA q8_0/$kvv was refused (should be accepted; log $log)"
            elif grep -q 'flash attention is assigned to device CPU' "$log"; then
                fail "qwen4exp QSA q8_0/$kvv silently fell back to CPU flash attention (log $log)"
            else
                pass "qwen4exp QSA q8_0/$kvv (32 greedy tokens, GPU native)"
            fi
        else
            fail "qwen4exp QSA q8_0/$kvv exited non-zero (log $log)"
        fi
        [ "$FAIL" = 0 ] && rm -f "$log" || { echo "    log: $log"; break; }
    done
}
if [ "$NO_REFUSALS" = 1 ]; then
    skip "refusal (heads not 256-wide) -- --no-refusals"
else
    refusal "$OTHER_MODEL" "heads not 256-wide"
fi
qsa_mixed "$QSA_MODEL"

# ---- 5. the kernel journal ---------------------------------------------------
if [ "$FAULTS" = 1 ] && [ -x "$REPO_DIR/scripts/check-gpu-faults.sh" ]; then
    if "$REPO_DIR/scripts/check-gpu-faults.sh" --since "$t0" --quiet; then
        pass "kernel journal clean since $t0"
    else
        fail "kernel journal reports a GPU fault since $t0"
    fi
fi

echo
if [ "$FAIL" = 0 ]; then
    if [ "$SKIPPED" -gt 0 ]; then
        echo "==> PASS (INCOMPLETE): $CHECKS checks, $SKIPPED SKIPPED -- this is NOT a full gate run"
    else
        echo "==> PASS: $CHECKS/$CHECKS checks"
    fi
    exit 0
fi
if [ "$SKIPPED" -gt 0 ]; then
    echo "==> FAIL: $FAIL of $CHECKS checks failed ($SKIPPED skipped)" >&2
else
    echo "==> FAIL: $FAIL of $CHECKS checks failed" >&2
fi
exit 1
