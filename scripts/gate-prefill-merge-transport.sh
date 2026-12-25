#!/usr/bin/env bash
# The PREFILL up+gate MERGE transport-capacity gate (GitHub issue #641, r637).
#
# WHY THIS EXISTS
#   Since r619 the scheduler merges a same-layer prefill routed up+gate pair into ONE split so the
#   backend's pair fusion (`pair=`) can fire.  The slab's H2D transport unit was still sized from the
#   largest SINGLE host-expert table, so the merged split's pipeline buffer (both tables) exceeded the
#   transport region's per-slot capacity (`region / depth`).  `h2d_stage_buffer` served slot 0 at its real
#   (oversized) length, which consumed the region, and slot 1 failed with
#       transport region exhausted: ... this slot wants ... MiB (slots=N)
#       a ... MiB pipeline buffer exceeds the transport region's per-slot capacity (...)
#   then every merged split fell back to the scheduler's SERIAL whole-table upload.  Pre-fix on the
#   reporter's Flash-Next shape (`-ub 8192`, host experts, partial arena) that cost 12-18 % prefill;
#   reproduced here on Qwen3.6-35B-A3B UD-Q4_K_M at `-c 16384 -ub 8192`, `MOE_EXPERT_CACHE_MIB=4096`:
#   transport unit 210 MiB (largest single table) against a 288 MiB merged pipeline buffer, region 420 MiB
#   (slot capacity 210 MiB), prompt eval 3686 t/s pre-fix.
#
# WHAT IT CHECKS
#   A. The default `-lv 4` mechanism arm must:
#        - exit 0 and log NO `transport region exhausted` / `per-slot capacity` refusal;
#        - print the pipeline staging line with a non-empty host-weight split set and buffer count > 0;
#        - print `transport buffer: <unit> MiB` with unit >= the pipeline buffer size (pair-aware unit);
#        - show the merged split really ran and fused: the `prefill MoE fusions` line must report
#          `pair=<in>/<staged>` with `<staged> > 0`.
#      The pre-fix build fails the first and third checks and logs `pair=0/78` only after serial fallback.
#   B. A two-ubatch prompt (> the 8192 ubatch) is the reach: the first wide ubatch gathers (nothing to
#      overlap yet), the second stages through the pipeline and hits the capacity check.
#   C. Text is the correctness oracle: the default arm and `GGML_SCHED_PREFILL_MOE_MERGE=0` must read
#      ONE greedy hash (no `-lv` on the hash arms).  The transport change is layout-only.
#   D. GPU journal clean over the run window (`--no-faults` skips).
#
# Usage: ./gate-prefill-merge-transport.sh [--no-faults] [--keep]
# Env:   LLAMA_CLI (default ~/llama.cpp/build-rocm/bin/llama-cli),
#        MODEL (default Qwen3.6-35B-A3B UD-Q4_K_M), PROMPT (default prompts/prose-rdna-boosts.txt,
#        concatenated with itself to exceed the 8192 ubatch), GPU (default 0), TIMEOUT (default 300).
# Exit:  0 = PASS, 1 = FAIL, 2 = prerequisite.
set -uo pipefail
REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
LLAMA_CLI="${LLAMA_CLI:-$HOME/llama.cpp/build-rocm/bin/llama-cli}"
MODEL="${MODEL:-/llm/models/Qwen3.6/35B-A3B/Q4_K_M/Qwen3.6-35B-A3B-UD-Q4_K_M.gguf}"
PROMPT="${PROMPT:-$REPO_DIR/prompts/prose-rdna-boosts.txt}"
GPU="${GPU:-0}"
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
[ -f "$MODEL" ] || die "no model at $MODEL"
[ -f "$PROMPT" ] || die "no prompt at $PROMPT"
TMP="${KEEPOUT:-$(mktemp -d)}"
mkdir -p "$TMP"
cleanup() { [ "$KEEP" = 1 ] || rm -rf "$TMP"; }
trap cleanup EXIT
cat "$PROMPT" "$PROMPT" > "$TMP/prompt2.txt"
SINCE="$(date -d '-1 second' '+%Y-%m-%d %H:%M:%S' 2>/dev/null || true)"
FAILED=0
fail() { echo "FAIL: $*" >&2; FAILED=1; }
pass() { echo "PASS: $*"; }
echo "==> prefill MoE merge transport gate (gate 83)"
echo "    cli=$LLAMA_CLI model=$(basename "$MODEL") gpu=$GPU logs=$TMP"

SHAPE=(
    -m "$MODEL" -ngl all --n-cpu-moe 40 --load-mode mmap
    -c 16384 -fa on -ctk q8_0 -ctv q8_0 -b 8192 -ub 8192 -t 16 --cache-ram 0
    -f "$TMP/prompt2.txt" -n 1 --seed 42 --temp 0 --no-display-prompt --single-turn
)
BASE_ENV=(
    HIP_VISIBLE_DEVICES="$GPU" HSA_DISABLE_COREDUMP_ON_EXCEPTION=1
    ROCBLAS_USE_HIPBLASLT=0 MOE_EXPERT_HEATMAP=load
    GGML_CUDA_SLAB_HEADROOM_MIB=2048 MOE_HOST_LIMIT_FRAC=85 MOE_EXPERT_CACHE_MIB=4096
)

run_arm() {
    local name="$1"; shift
    local -a extra_env=()
    local -a extra_cli=()
    while [ $# -gt 0 ]; do
        case "$1" in
            env:*) extra_env+=("${1#env:}") ;;
            *)     extra_cli+=("$1") ;;
        esac
        shift
    done
    env "${BASE_ENV[@]}" "${extra_env[@]}" timeout "$TIMEOUT" "$LLAMA_CLI" "${SHAPE[@]}" "${extra_cli[@]}" > "$TMP/$name.log" 2>&1
    local rc=$?
    if [ "$rc" -eq 0 ]; then
        pass "$name exit 0"
    else
        fail "$name exit $rc"
    fi
    if grep -Eq 'GGML_ASSERT|GGML_ABORT|Segmentation fault|core dumped|Aborted|Error:' "$TMP/$name.log"; then
        fail "$name logged a fault/abort/error"
    else
        pass "$name log clean of faults/aborts"
    fi
    return 0
}

echo "-- mechanism arm (default merge, -lv 4)"
run_arm mech -lv 4
if grep -q 'transport region exhausted' "$TMP/mech.log"; then
    fail "transport region exhausted (merged pipeline buffer overgrew the region)"
else
    pass "no transport region exhausted warning"
fi
if grep -q "exceeds the transport region's per-slot capacity" "$TMP/mech.log"; then
    fail "pipeline buffer exceeds the transport region's per-slot capacity"
else
    pass "merged pipeline buffer fits the transport region's per-slot capacity"
fi
PIPE_LINE="$(grep -m1 'pipeline staging: .*host-weight split' "$TMP/mech.log" || true)"
if [ -n "$PIPE_LINE" ]; then
    PIPE_SPLITS="$(sed -nE 's/.*pipeline staging: ([0-9]+) host-weight split.*/\1/p' <<<"$PIPE_LINE")"
    PIPE_BUFS="$(sed -nE 's/.*host-weight split\(s\), ([0-9]+) buffer\(s\).*/\1/p' <<<"$PIPE_LINE")"
    PIPE_MIB="$(sed -nE 's/.*buffer\(s\) of ([0-9.]+) MiB.*/\1/p' <<<"$PIPE_LINE")"
    echo "    pipeline: splits=${PIPE_SPLITS:-?} bufs=${PIPE_BUFS:-?} buffer=${PIPE_MIB:-?} MiB"
    if [ "${PIPE_SPLITS:-0}" -gt 0 ] && [ "${PIPE_BUFS:-0}" -gt 0 ] && [ -n "${PIPE_MIB:-}" ]; then
        pass "pipeline staged a non-empty host-weight split set (${PIPE_SPLITS} splits, ${PIPE_BUFS} buffer(s) of ${PIPE_MIB} MiB)"
    else
        fail "pipeline staging line is missing its split/buffer/bytes (arm vacuous)"
    fi
else
    PIPE_MIB=""
    fail "no 'pipeline staging: ... host-weight split' line (staging not reached)"
fi
TR_LINE="$(grep -m1 'transport buffer:' "$TMP/mech.log" || true)"
TR_MIB="$(sed -nE 's/.*transport buffer: ([0-9]+) MiB.*/\1/p' <<<"$TR_LINE")"
if [ -n "${TR_MIB:-}" ] && [ -n "${PIPE_MIB:-}" ]; then
    echo "    transport unit=${TR_MIB} MiB, merged pipeline buffer=${PIPE_MIB} MiB"
    if awk -v u="$TR_MIB" -v p="$PIPE_MIB" 'BEGIN{exit !(u + 0.001 >= p)}'; then
        pass "transport unit covers the merged split set (${TR_MIB} >= ${PIPE_MIB} MiB)"
    else
        fail "transport unit ${TR_MIB} MiB is below the merged pipeline buffer ${PIPE_MIB} MiB (issue #641)"
    fi
else
    fail "could not read both 'transport buffer:' and pipeline buffer MiB"
fi
FUSION_LINE="$(grep -m1 'prefill MoE fusions:' "$TMP/mech.log" || true)"
PAIR_STAGED="$(sed -nE 's/.*pair=([0-9]+)\/([0-9]+).*/\2/p' <<<"$FUSION_LINE")"
if [ -n "${PAIR_STAGED:-}" ] && [ "$PAIR_STAGED" -gt 0 ]; then
    pass "merged split pair fusion active while staged (pair=.../${PAIR_STAGED})"
else
    fail "no staged prefill pair fusion reported (pair=<in>/<staged> = ${PAIR_STAGED:-missing}; merged split may have been stood down)"
fi
if grep -Eq 'pipeline: stage_buffer\([0-9]+, .*\) returned NULL' "$TMP/mech.log"; then
    fail "a pipeline stage_buffer fill was refused (serial fallback)"
else
    pass "no stage_buffer fill refusal"
fi

echo "-- text arms (default vs merge off, no -lv for hash)"
run_arm text_on
run_arm text_off env:GGML_SCHED_PREFILL_MOE_MERGE=0
H_ON="$(python3 "$REPO_DIR/scripts/extract-generated.py" "$TMP/text_on.log" 2>/dev/null | sed -nE 's/.*sha=([0-9a-f]+).*/\1/p')"
H_OFF="$(python3 "$REPO_DIR/scripts/extract-generated.py" "$TMP/text_off.log" 2>/dev/null | sed -nE 's/.*sha=([0-9a-f]+).*/\1/p')"
echo "    hashes: default=${H_ON:-<empty>} merge_off=${H_OFF:-<empty>}"
if [ -n "$H_ON" ] && [ "$H_ON" = "$H_OFF" ]; then
    pass "default and merge-off greedy text identical ($H_ON)"
else
    fail "default vs merge-off greedy text differ or generated no text"
fi

if [ "$FAULTS" = 1 ] && [ -x "$REPO_DIR/scripts/check-gpu-faults.sh" ]; then
    if bash "$REPO_DIR/scripts/check-gpu-faults.sh" --since "$SINCE" --quiet; then
        pass "GPU journal clean"
    else
        fail "GPU faults in the run window"
    fi
fi

if [ "$FAILED" = 0 ]; then
    echo "PASS (gate 83)"
    exit 0
else
    echo "FAIL (gate 83)"
    exit 1
fi
