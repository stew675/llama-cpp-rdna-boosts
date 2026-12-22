#!/usr/bin/env bash
# Used-expert bitmap gate (issue #398, @DanoPTT): the bitmap's MEMORY TYPE, and that its used test is not
# allowed to move an answer.
#
# WHY THIS EXISTS
#   The r345 optimisation replaces the gather's per-block routing scan with one bitmap, built by
#   `moe_cache_gather_mask_kernel` with an `atomicOr` and read by `moe_cache_gather_kernel`, on the same
#   stream.  On gfx1201 + Windows + HIP the bitmap's contents are intermittently LOST while the async-input
#   batch uploads are pending on the other stream (about 1 start in 4 on the reporter's shape): the gather
#   then reads zeros, skips every row of an expert that IS routed, and the layer consumes stale bytes --
#   NaN prefill from the first full `-ub 8192` ubatch.  Host-issued writes to the buffer were watched and
#   ruled out (±4 KB over every memset/init/set/async-input copy, 0 hits), the stream order is correct
#   (`wall_clock64` stamps), and the ids and the batch kernel's arguments are intact.  What fixes it is the
#   memory type: the same 64 B allocated FINE-GRAINED never fails (14/14 starts), `hipDeviceMallocUncached`
#   still does (1/4) and a private per-gather buffer still does (6/8).  Since r407 the bitmap is allocated
#   `hipExtMallocWithFlags(..., hipDeviceMallocFinegrained)` on HIP.
#
#   The failure is a driver coherence bug that does not reproduce on this box (gfx1201 + Linux: the shape
#   reads clean text in every visit), so no arm here can CAUSE it.  What a gate can do is pin the two things
#   a future refactor could silently break:
#     (a) the bitmap is allocated in the FINE-GRAINED type on a default run -- dropping the flag re-opens
#         the reporter's bug, and nothing else in the tree would notice (`hipExtMallocWithFlags` and
#         `cudaMalloc` return the same kind of pointer, and the answer does not move on Linux);
#     (b) the memory type and the used test are ANSWER-NEUTRAL: the same greedy text with the bitmap in
#         device memory (`MOE_GATHER_MASK_FINE=0`) and with no bitmap at all (`MOE_GATHER_MASK=0`, the
#         per-block scan the bitmap replaces).  This is the exact-fallback property MANIFESTS.md gate 21
#         asserts for `MOE_GATHER_MASK`; it is re-asserted here because the allocation changed.
#
# WHAT IT CHECKS
#   One host-expert shape whose prefill really takes the bitmap (the used test only runs above
#   `k_gather_mask_min_scan_ids` = 1e8 routed ids: `n_experts * n_split * n_used * n_tok`, i.e. a ~1k-token
#   ubatch on a 512-expert / 10-used table), three arms, same-seed greedy text:
#     ref     the shipped default (fine-grained bitmap on HIP)
#     coarse  MOE_GATHER_MASK_FINE=0            (the A/B: the plain `cudaMalloc`)
#     scan    MOE_GATHER_MASK=0                 (no bitmap; the per-block routing scan)
#   HARD  * `ref`, `coarse` and `scan` generate byte-identical greedy text (a memory type and a used test
#           may not move an answer; the scan is the exact fallback the bitmap replaces)
#   HARD  * `ref` is NOT VACUOUS: the exit census reports `device gather: N calls (... M by the used-expert
#           bitmap)` with M > 0, and the allocation line names fine-grained memory.  A shape below the
#           threshold would pass a text-only check while proving nothing -- the arm would be the scan three
#           times, which is exactly how a vacuous gate reads green.
#   HARD  * the kill switch is real and is what ran: `coarse` names DEVICE memory and still reads the same
#           text, and `scan` reports 0 calls by the bitmap
#   HARD  * no `fine-grained allocation ... failed` warning on `ref`: the fallback is for a platform whose
#           driver refuses the fine-grained pool, and it must be LOUD when it happens, never the silent arm
#     * no arm aborts
#   INFO  the bitmap's word count, the gather census and the throughput per arm
#
#   Since r599 `MOE_PREFILL_GATHER_STAGE_USED` (default 1) delegates eligible pageable pool-backed prefill
#   gathers to `moe_cache_stage_used_table`, bypassing `moe_cache_gather_host` and its used-expert bitmap
#   entirely (the r599 run read `delegated_from_gather=282` and zero `device gather:` lines).  A gate that
#   left the default on would pass its text checks while proving nothing about the bitmap, so every arm pins
#   `MOE_PREFILL_GATHER_STAGE_USED=0` to exercise the legacy gather path this gate grades.
#
# Usage:
#   ./gate-gather-mask.sh [--keep] [--no-faults]
#
# Environment:
#   LLAMA_CLI   llama-cli binary     (default: ~/llama.cpp/build-rocm/bin/llama-cli)
#   MODEL       GGUF                 (default: Qwen3.8-Flash-Next GSQ-RCO IQ3_XXS shard 1 -- it has the
#                                     persisted heat prior next to it, which the text oracle needs)
#   PROMPT_FILE the prompt           (default: prompts/prose-rdna-boosts.txt, 5246 tokens: one `-ub 1024`
#                                     chunk is above the bitmap's 1e8-id threshold)
#   GPU         HIP device index     (default: 0)
#   CTX / UB / BATCH / NCMOE / LIMIT_FRAC / NGEN / EXTRA_ARGS -- the shape's knobs
#   HEATMAP     MOE_EXPERT_HEATMAP   (default: load -- the persisted prior is an INPUT and a writable one is
#                                     rewritten per run, so the arms would otherwise be compared across
#                                     different priors; see `GREEDY-PURITY.md` §89)
#   KEEPOUT     dir for the per-arm logs (default: mktemp -d)
#
# Exit: 0 = pass, 1 = fail, 2 = usage/startup error.
set -uo pipefail

REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
LLAMA_CLI="${LLAMA_CLI:-$HOME/llama.cpp/build-rocm/bin/llama-cli}"
MODEL="${MODEL:-/llm/models/Qwen3.8/Flash-Next/GSQ-IQ3_XXS/Qwen3.8-Flash-Next-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf}"
PROMPT_FILE="${PROMPT_FILE:-$REPO_DIR/prompts/prose-rdna-boosts.txt}"
GPU="${GPU:-0}"
CTX="${CTX:-8192}"
UB="${UB:-1024}"
BATCH="${BATCH:-2048}"
NCMOE="${NCMOE:-48}"
LIMIT_FRAC="${LIMIT_FRAC:-40}"
NGEN="${NGEN:-32}"
EXTRA_ARGS="${EXTRA_ARGS:-}"
KEEPOUT="${KEEPOUT:-$(mktemp -d)}"
mkdir -p "$KEEPOUT"

KEEP=0
FAULTS=1
for a in "$@"; do
    case "$a" in
        --keep) KEEP=1 ;;
        --no-faults) FAULTS=0 ;;
        -h|--help) sed -n '2,/^set -uo/p' "$0" | sed 's/^# \{0,1\}//; /^set -uo/d'; exit 0 ;;
        *) echo "usage: $0 [--keep] [--no-faults]" >&2; exit 2 ;;
    esac
done
GATE_SINCE_TS="$(date -d '-1 second' '+%Y-%m-%d %H:%M:%S' 2>/dev/null || true)"

[ -x "$LLAMA_CLI" ]   || { echo "ERROR: no llama-cli at $LLAMA_CLI" >&2; exit 2; }
[ -f "$MODEL" ]       || { echo "ERROR: no model at $MODEL" >&2; exit 2; }
[ -f "$PROMPT_FILE" ] || { echo "ERROR: no prompt file at $PROMPT_FILE" >&2; exit 2; }

CHECKS=0
FAILED=0
fail() { echo "FAIL  $*"; FAILED=$((FAILED + 1)); }
ok()   { echo "  ok  $*"; }
hard() { CHECKS=$((CHECKS + 1)); }

# One run per arm per purpose.  Two runs, because the -lv is picked by the arm and never by habit
# (`AGENTS.md` -> Verify): the TEXT arm takes no -lv at all (the same stream carries the generated text), and
# the CENSUS arm takes -lv 4 (the bitmap line and the exit census are LLAMA_LOG_INFO, which the common logger
# maps up one notch).  -lv 3 would pollute the text AND still hide the census.
run_arm() {
    local arm="$1"; shift
    local dir="$KEEPOUT/$arm"
    mkdir -p "$dir"
    echo "==> arm $arm${*:+ ($*)}"
    env "$@" HIP_VISIBLE_DEVICES="$GPU" ROCBLAS_USE_HIPBLASLT=0 MOE_HOST_LIMIT_FRAC="$LIMIT_FRAC" \
        MOE_EXPERT_HEATMAP="${HEATMAP:-load}" MOE_PREFILL_GATHER_STAGE_USED=0 \
        timeout 3600 "$LLAMA_CLI" -v -m "$MODEL" --fit off -ngl all --n-cpu-moe "$NCMOE" \
        --load-mode mmap --lazy-mode on -c "$CTX" -np 1 -fa on -ctk q8_0 -ctv q8_0 \
        -b "$BATCH" -ub "$UB" -t 8 --jinja --spec-type none \
        -f "$PROMPT_FILE" -n "$NGEN" --temp 0 --seed 42 --single-turn --no-display-prompt \
        $EXTRA_ARGS > "$dir/out.txt" 2> "$dir/err.txt"
    local rc=$?
    if [ $rc -ne 0 ]; then
        fail "$arm: llama-cli exited $rc"
        tail -5 "$dir/err.txt" | sed 's/^/      /'
        return 1
    fi
    # the same arm again at -lv 4, for the census only; its text is discarded by construction.
    env "$@" HIP_VISIBLE_DEVICES="$GPU" ROCBLAS_USE_HIPBLASLT=0 MOE_HOST_LIMIT_FRAC="$LIMIT_FRAC" \
        MOE_EXPERT_HEATMAP="${HEATMAP:-load}" MOE_PREFILL_GATHER_STAGE_USED=0 \
        timeout 3600 "$LLAMA_CLI" -v -m "$MODEL" --fit off -ngl all --n-cpu-moe "$NCMOE" \
        --load-mode mmap --lazy-mode on -c "$CTX" -np 1 -fa on -ctk q8_0 -ctv q8_0 \
        -b "$BATCH" -ub "$UB" -t 8 --jinja --spec-type none -lv 4 \
        -f "$PROMPT_FILE" -n 1 --temp 0 --seed 42 --single-turn --no-display-prompt \
        $EXTRA_ARGS > /dev/null 2> "$dir/census.txt"
    local rc2=$?
    if [ $rc2 -ne 0 ]; then
        fail "$arm: the census run exited $rc2"
        tail -5 "$dir/census.txt" | sed 's/^/      /'
        return 1
    fi
    return 0
}

text_hash() { python3 "$REPO_DIR/scripts/extract-generated.py" "$KEEPOUT/$1/out.txt"; }
text_only() { python3 "$REPO_DIR/scripts/extract-generated.py" "$KEEPOUT/$1/out.txt" --text > "$KEEPOUT/$1/text.txt"; }
# `gather_mask_get: used-expert bitmap 16 word(s) in fine-grained memory (issue #398)`
mask_type()  { sed -n 's/.*used-expert bitmap [0-9][0-9]* word(s) in \(.*\) memory.*/\1/p' "$KEEPOUT/$1/census.txt" | tail -1; }
mask_words() { sed -n 's/.*used-expert bitmap \([0-9][0-9]*\) word(s).*/\1/p' "$KEEPOUT/$1/census.txt" | tail -1; }
# `device gather: N calls (N pool-backed, M by the used-expert bitmap), ...`
gather_by_bitmap() { sed -n 's/.*device gather: [0-9][0-9]* calls ([0-9][0-9]* pool-backed, \([0-9][0-9]*\) by the used-expert bitmap).*/\1/p' "$KEEPOUT/$1/census.txt" | tail -1; }
gather_calls()     { sed -n 's/.*device gather: \([0-9][0-9]*\) calls.*/\1/p' "$KEEPOUT/$1/census.txt" | tail -1; }
gt0() { [ -n "${1:-}" ] && awk "BEGIN{exit !(${1} + 0 > 0)}"; }

# ---- the arms ---------------------------------------------------------------------------------------
run_arm ref    || exit 2
run_arm coarse MOE_GATHER_MASK_FINE=0 || exit 2
run_arm scan   MOE_GATHER_MASK=0      || exit 2
for a in ref coarse scan; do text_only "$a"; done

REF_HASH="$(text_hash ref)"
echo "==> text: ref $(text_hash ref)"

# ---- HARD: identical greedy text -----------------------------------------------------------------------
# The bitmap only decides WHICH experts are copied, and a correct bitmap selects exactly the set the scan
# selects, so all three arms must produce one text.  The memory type is not allowed to be visible in the
# answer either: `MOE_GATHER_MASK_FINE=0` moves 64 B from a fine-grained allocation to a plain one.
for a in coarse scan; do
    hard
    h="$(text_hash "$a")"
    if [ "$h" = "$REF_HASH" ]; then
        ok "$a: byte-identical to ref ($h)"
    else
        fail "$a: text differs from ref ($h against $REF_HASH) -- the used test or the bitmap's memory type moved an answer"
        diff <(cat "$KEEPOUT/ref/text.txt") <(cat "$KEEPOUT/$a/text.txt") | head -8 | sed 's/^/      /'
    fi
done

# ---- HARD: the arm is not vacuous ----------------------------------------------------------------------
# A shape below `k_gather_mask_min_scan_ids` would take the SCAN in all three arms: the text check would pass
# while measuring nothing.  So `ref` must prove the bitmap ran (M > 0), and the allocation line must name the
# fine-grained type -- the flag this gate exists to pin.
hard
words="$(mask_words ref)"; bymask="$(gather_by_bitmap ref)"; calls="$(gather_calls ref)"; mtype="$(mask_type ref)"
if gt0 "$bymask" && [ -n "$words" ] && [ "$mtype" = "fine-grained" ]; then
    ok "ref: bitmap ${words} word(s) in FINE-GRAINED memory, ${bymask} of ${calls} gathers served by it (the arm is not vacuous)"
else
    fail "ref: bitmap words '${words}', memory '${mtype}', gathers by the bitmap '${bymask}' of '${calls}' (want a fine-grained bitmap and M > 0: raise UB / PROMPT_FILE until the used test runs)"
fi

# ---- HARD: the kill switch is real, and it is the arm that ran ------------------------------------------
hard
mtype="$(mask_type coarse)"; bymask="$(gather_by_bitmap coarse)"
if [ "$mtype" = "device" ] && gt0 "$bymask"; then
    ok "coarse (MOE_GATHER_MASK_FINE=0): bitmap in DEVICE memory and still used (${bymask} gathers) -- the A/B really moved the memory type"
else
    fail "coarse (MOE_GATHER_MASK_FINE=0): memory '${mtype}', gathers by the bitmap '${bymask}' (want 'device' and M > 0)"
fi
hard
bymask="$(gather_by_bitmap scan)"; mtype="$(mask_type scan)"
if [ -z "$mtype" ] && [ "${bymask:-x}" = "0" ]; then
    ok "scan (MOE_GATHER_MASK=0): no bitmap allocated and 0 gathers served by it -- the switch really restores the per-block scan"
else
    fail "scan (MOE_GATHER_MASK=0): memory '${mtype}', gathers by the bitmap '${bymask}' (want no allocation line and 0)"
fi

# ---- HARD: the fallback did not run silently ------------------------------------------------------------
hard
if grep -q 'fine-grained allocation of' "$KEEPOUT/ref/census.txt"; then
    fail "ref: the fine-grained allocation FAILED and the run silently used device memory -- the #398 workaround is not in force on this platform:"
    grep -m2 'fine-grained allocation of' "$KEEPOUT/ref/census.txt" | sed 's/^/      /'
else
    ok "ref: no fine-grained-allocation fallback (the shipped allocation type is what ran)"
fi

# ---- HARD: no abort ------------------------------------------------------------------------------------
for a in ref coarse scan; do
    hard
    if grep -qE 'GGML_ASSERT|terminate called|what\(\):|HAVE_ABORT' "$KEEPOUT/$a/census.txt"; then
        fail "$a aborted"
        grep -m3E 'GGML_ASSERT|terminate called|what\(\):' "$KEEPOUT/$a/census.txt" | sed 's/^/      /'
    else
        ok "$a: no abort"
    fi
done

echo
if [ "$FAULTS" -eq 1 ] && [ -x "$REPO_DIR/scripts/check-gpu-faults.sh" ]; then
    hard
    since_args=()
    [ -n "$GATE_SINCE_TS" ] && since_args=(--since "$GATE_SINCE_TS")
    log_args=()
    for f in "$KEEPOUT"/*/*.txt; do [ -f "$f" ] && log_args+=(--log "$f"); done
    if out="$("$REPO_DIR/scripts/check-gpu-faults.sh" "${since_args[@]}" "${log_args[@]}" 2>&1)"; then
        ok "GPU faults: kernel journal (since ${GATE_SINCE_TS:-start}) and every arm log clean"
    else
        fail "GPU faults:"; echo "$out" | sed 's/^/      /'
    fi
fi

echo
echo "==> $((CHECKS - FAILED))/$CHECKS checks passed"
for a in ref coarse scan; do
    printf "    %-7s %-52s %s\n" "$a" "$(text_hash "$a")" \
        "$(grep -o 'Prompt: [0-9.]* t/s | Generation: [0-9.]* t/s' "$KEEPOUT/$a/out.txt" | tail -1)"
done
echo "    logs: $KEEPOUT"
[ "$KEEP" -eq 1 ] || echo "    (--keep keeps them; the gate removed nothing either way)"

if [ "$FAILED" -gt 0 ]; then
    echo "GATE FAILED: $FAILED of $CHECKS checks"
    exit 1
fi
echo "GATE PASSED"
exit 0
