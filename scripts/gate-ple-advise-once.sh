#!/usr/bin/env bash
# Host-PLE WILLNEED-once gate (r423, contributor PR #427): the qwen4exp host gather's page marks.
#
# WHY THIS EXISTS
#   `llm_graph_input_ple::set_input()`'s host path called `madvise(MADV_WILLNEED)` once per gathered row group:
#   a 2048-token ubatch gathers ~33k rows over a 10-27 GiB table, and once those pages are resident the calls
#   change nothing while costing 15-25 ms of host time each ubatch (they sit on the critical path ahead of the
#   gather fan-out, i.e. while the GPUs are idle between ubatches).  Since r423 the prompt-sized batches mark one
#   bit per page and give each page once, and the marks are FORGOTTEN whenever the kernel reports file-page
#   reclaim (`pgsteal_file`, or the `pgsteal_*` sum on an older kernel, plus `page_cache_drop`, in
#   `/proc/vmstat`) since the previous batch, or cannot report it -- so a box short of RAM keeps the per-row path
#   that `archive/work/ple-residency` measured as load-bearing (removing it costs 40 % of prefill).  Decode steps keep the
#   per-row call.
#
#   Two things a future refactor can silently break, and neither is visible in an answer:
#     (a) the marks are consulted at all (a mark that is never read, a threshold that no batch reaches, or a
#         model whose PLE table ends up on a device all read the same text as the working path);
#     (b) the RECLAIM RESET is gone.  A page marked once can be reclaimed; without the reset the next gather
#         takes a synchronous fault per row instead of one batched hint, which is a SLOWDOWN under memory
#         pressure and is invisible everywhere else.  The gate cannot create RAM pressure on every box, but it
#         can pin the reset's non-vacuity (the first batch always resets, because the stored counter starts at
#         UINT64_MAX) and the counter function's presence.
#
# WHAT IT CHECKS
#   One qwen4exp shape whose PLE table really sits in host memory (the default arm: nothing forces the placement,
#   so a box that serves it from VRAM fails the non-vacuity check loudly instead of passing green).
#     ref     the shipped default                    (marks on)
#     off     LLAMA_PLE_ADVISE_ONCE=0                (the per-row path everywhere: the A/B)
#     dec     the shipped default, a prompt far below the 4096-row cut (a decode-shaped arm)
#     decoff  LLAMA_PLE_ADVISE_ONCE=0 on the same small prompt (the cut is what makes decode inert)
#   HARD  * `ref`, `off` and `dec` generate byte-identical greedy text.  A residency hint may not move an answer;
#           this is the whole claim of the change (`bit-identical`).
#   HARD  * `ref` is NOT VACUOUS: the census reports `calls skipped > 0`, and at least one `ple gather:` line has
#           >= 4096 rows (the batch size that reaches the marked path).  A shape or a placement that never marks
#           anything would pass a text-only check while proving nothing.
#   HARD  * the marks are forgotten after reclaim: `ref`'s census reports `resets after reclaim >= 1` -- the first
#           prompt batch always resets (ple_reclaim_seen starts at UINT64_MAX), so this is the one arm that can
#           prove the counter is read at all.
#   HARD  * the kill switch is real and is what ran: `off` reports `calls skipped == 0` and at least 1.25x `ref`'s
#           madvise calls (measured 1.52x: 84 848 against 55 772 on a 5268-token prompt).
#   HARD  * the decode cut still holds: `dec` (marks ON, prompt below 4096 rows) reports `calls skipped == 0`
#           a decode step must never pay the /proc read.
#   HARD  * no arm aborts; optional GPU-fault check (`--no-faults` skips it).
#   INFO  the per-arm census and the prompt/generation rates.
#
# Usage:
#   ./gate-ple-advise-once.sh [--keep] [--no-faults] [--self-test]
#
# Environment:
#   LLAMA_CLI   the binary          (default: ~/llama.cpp/build-rocm/bin/llama-cli)
#   MODEL       a qwen4exp GGUF     (default: Qwen4-35B-A3B Q8_0 shard 1)
#   PROMPT_FILE the prompt          (default: prompts/prose-rdna-boosts.txt, 5268 tokens = three `-ub 2048`
#                                    ubatches, every one of them above the 4096-row cut)
#   DEC_PROMPT  the decode arm's prompt (default: a six-token sentence)
#   GPU         HIP device list     (default: 0,1,2 -- the default model is 60 GB with its PLE on the host)
#   SPLIT       --split-mode        (default: layer)
#   CTX / UB / BATCH / NGEN / EXTRA_ARGS -- the shape's knobs
#   HEATMAP     MOE_EXPERT_HEATMAP  (default: load -- residency selects the MoE kernel set and the set is not
#                                    bit-identical, so a writable prior makes the arms incomparable;
#                                    `GREEDY-PURITY.md` §89)
#   KEEPOUT     dir for the per-arm logs (default: mktemp -d)
#
# Exit: 0 = pass, 1 = fail, 2 = usage/prerequisite error.
set -uo pipefail

REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
LLAMA_CLI="${LLAMA_CLI:-$HOME/llama.cpp/build-rocm/bin/llama-cli}"
MODEL="${MODEL:-/llm/models/Qwen4/35B-A3B/Q8_0/Qwen4-35B-A3B-Q8_0-00001-of-00002.gguf}"
PROMPT_FILE="${PROMPT_FILE:-$REPO_DIR/prompts/prose-rdna-boosts.txt}"
DEC_PROMPT="${DEC_PROMPT:-The capital of France is}"
GPU="${GPU:-0,1,2}"
SPLIT="${SPLIT:-layer}"
CTX="${CTX:-16384}"
UB="${UB:-2048}"
BATCH="${BATCH:-2048}"
NGEN="${NGEN:-32}"
EXTRA_ARGS="${EXTRA_ARGS:-}"
KEEPOUT="${KEEPOUT:-$(mktemp -d)}"
mkdir -p "$KEEPOUT"

KEEP=0
FAULTS=1
SELFTEST=0
for a in "$@"; do
    case "$a" in
        --keep) KEEP=1 ;;
        --no-faults) FAULTS=0 ;;
        --self-test) SELFTEST=1 ;;
        -h|--help) sed -n '2,/^set -uo/p' "$0" | sed 's/^# \{0,1\}//; /^set -uo/d'; exit 0 ;;
        *) echo "usage: $0 [--keep] [--no-faults] [--self-test]" >&2; exit 2 ;;
    esac
done
GATE_SINCE_TS="$(date -d '-1 second' '+%Y-%m-%d %H:%M:%S' 2>/dev/null || true)"

CHECKS=0
FAILED=0
fail() { echo "FAIL  $*"; FAILED=$((FAILED + 1)); }
ok()   { echo "  ok  $*"; }
hard() { CHECKS=$((CHECKS + 1)); }
gt0() { [ -n "${1:-}" ] && awk "BEGIN{exit !(${1} + 0 > 0)}"; }
ge()  { [ -n "${1:-}" ] && [ -n "${2:-}" ] && awk "BEGIN{exit !(${1} + 0 >= ${2} + 0)}"; }

# ---- census parsing ------------------------------------------------------------------------------------
# `~llama_model_qwen4exp: PLE advise census: N madvise calls, M calls skipped (page given already), R resets after reclaim`
cen_calls()   { sed -n 's/.*PLE advise census: \([0-9][0-9]*\) madvise calls.*/\1/p'   "$KEEPOUT/$1/census.txt" | tail -1; }
cen_skipped() { sed -n 's/.*madvise calls, \([0-9][0-9]*\) calls skipped.*/\1/p'       "$KEEPOUT/$1/census.txt" | tail -1; }
cen_resets()  { sed -n 's/.*\([0-9][0-9]*\) resets after reclaim.*/\1/p'              "$KEEPOUT/$1/census.txt" | tail -1; }
# `set_input: ple gather: 32768 rows, 8 threads, direct=1` -- the largest prompt-sized batch the arm saw
gather_rows() { sed -n 's/.*ple gather: \([0-9][0-9]*\) rows.*/\1/p' "$KEEPOUT/$1/census.txt" | sort -n | tail -1; }
text_hash()   { python3 "$REPO_DIR/scripts/extract-generated.py" "$KEEPOUT/$1/out.txt"; }
text_only()   { python3 "$REPO_DIR/scripts/extract-generated.py" "$KEEPOUT/$1/out.txt" --text > "$KEEPOUT/$1/text.txt"; }

# ---- the comparison predicates, shared by the arms and --self-test --------------------------------------
# (a) a marked arm must skip something: skipped > 0
p_marks_used()   { gt0 "$1"; }
# (b) the kill switch must restore MORE calls than the marked arm: off >= 1.25 * ref
p_switch_bites() { [ -n "${1:-}" ] && [ -n "${2:-}" ] && awk "BEGIN{exit !($1 + 0 >= 1.25 * ($2 + 0))}"; }

if [ "$SELFTEST" -eq 1 ]; then
    # The gate must be able to REJECT the defect it exists for.  Feed the predicates the pre-amendment census
    # (never a mark, so nothing is ever skipped and the two arms read the same call count) and require every one
    # of them to reject it; then feed them the shipped build's census and require every one to accept.
    st_failed=0
    if p_marks_used 0; then echo "SELFTEST FAIL: 'skipped > 0' accepted skipped=0"; st_failed=1; fi
    if p_switch_bites 55772 55772; then echo "SELFTEST FAIL: 'off >= 1.25 x ref' accepted two equal call counts"; st_failed=1; fi
    if ! p_marks_used 29076; then echo "SELFTEST FAIL: 'skipped > 0' rejected skipped=29076"; st_failed=1; fi
    if ! p_switch_bites 84848 55772; then echo "SELFTEST FAIL: 'off >= 1.25 x ref' rejected 84848 against 55772"; st_failed=1; fi
    if [ "$st_failed" -ne 0 ]; then echo "SELFTEST FAILED"; exit 1; fi
    echo "SELFTEST PASSED: the pre-amendment census is rejected and the shipped census is accepted"
    exit 0
fi

[ -x "$LLAMA_CLI" ]   || { echo "ERROR: no llama-cli at $LLAMA_CLI" >&2; exit 2; }
[ -f "$MODEL" ]       || { echo "ERROR: no model at $MODEL" >&2; exit 2; }
[ -f "$PROMPT_FILE" ] || { echo "ERROR: no prompt file at $PROMPT_FILE" >&2; exit 2; }

# One TEXT run per arm (no -lv at all: the same stream carries the generated text) and one CENSUS run per arm
# (-lv 4: the gather line is LLAMA_LOG_INFO and the census is a teardown fprintf, and BOTH land inside a
# llama-cli single-turn text span -- `extract-generated.py` only drops `<time> <LEVEL> <tag>` lines, so a census
# must never be hashed).  `AGENTS.md` -> Verify, the -lv table.
run_arm() {
    local arm="$1" prompt="$2"; shift 2
    local dir="$KEEPOUT/$arm"
    mkdir -p "$dir"
    echo "==> arm $arm${*:+ ($*)}"
    env "$@" HIP_VISIBLE_DEVICES="$GPU" ROCBLAS_USE_HIPBLASLT=0 MOE_EXPERT_HEATMAP="${HEATMAP:-load}" \
        timeout 3600 "$LLAMA_CLI" -m "$MODEL" -ngl 99 -sm "$SPLIT" -fa on -c "$CTX" -ub "$UB" -b "$BATCH" \
        --seed 42 --temp 0 -n "$NGEN" --no-display-prompt --single-turn $EXTRA_ARGS \
        -p "$prompt" > "$dir/out.txt" 2> "$dir/err.txt"
    local rc=$?
    if [ $rc -ne 0 ]; then
        fail "$arm: llama-cli exited $rc"
        tail -5 "$dir/err.txt" | sed 's/^/      /'
        return 1
    fi
    env "$@" HIP_VISIBLE_DEVICES="$GPU" ROCBLAS_USE_HIPBLASLT=0 MOE_EXPERT_HEATMAP="${HEATMAP:-load}" \
        LLAMA_PLE_DEBUG=1 LLAMA_PLE_CENSUS=1 \
        timeout 3600 "$LLAMA_CLI" -m "$MODEL" -ngl 99 -sm "$SPLIT" -fa on -c "$CTX" -ub "$UB" -b "$BATCH" \
        --seed 42 --temp 0 -n 1 --no-display-prompt --single-turn -lv 4 $EXTRA_ARGS \
        -p "$prompt" > /dev/null 2> "$dir/census.txt"
    local rc2=$?
    if [ $rc2 -ne 0 ]; then
        fail "$arm: the census run exited $rc2"
        tail -5 "$dir/census.txt" | sed 's/^/      /'
        return 1
    fi
    return 0
}

PROMPT_TEXT="$(cat "$PROMPT_FILE")"
run_arm ref    "$PROMPT_TEXT"                || exit 2
run_arm off    "$PROMPT_TEXT" LLAMA_PLE_ADVISE_ONCE=0 || exit 2
run_arm dec    "$DEC_PROMPT"                 || exit 2
run_arm decoff "$DEC_PROMPT"  LLAMA_PLE_ADVISE_ONCE=0 || exit 2
for a in ref off dec decoff; do text_only "$a"; done

REF_HASH="$(text_hash ref)"
DEC_HASH="$(text_hash dec)"
echo "==> text: ref $REF_HASH | dec $DEC_HASH"

# ---- HARD: one text per prompt ---------------------------------------------------------------------------
# The change only decides WHICH pages are hinted, never which bytes are read, so the text cannot move -- unless
# the gather is reading the wrong row, which is the failure a page mark could plausibly cause.  Two pairs,
# because the two prompts have two different texts: the prompt-sized arm (ref/off) and the decode arm
# (dec/decoff).
for pair in off:ref decoff:dec; do
    a="${pair%%:*}"; b="${pair##*:}"
    hard
    ha="$(text_hash "$a")"; hb="$(text_hash "$b")"
    if [ "$ha" = "$hb" ]; then
        ok "$a: byte-identical to $b ($ha)"
    else
        fail "$a: text differs from $b ($ha against $hb) -- a residency hint moved an answer"
        diff <(cat "$KEEPOUT/$b/text.txt") <(cat "$KEEPOUT/$a/text.txt") | head -8 | sed 's/^/      /'
    fi
done

# ---- HARD: the arm is not vacuous ----------------------------------------------------------------------
ref_calls="$(cen_calls ref)"; ref_skip="$(cen_skipped ref)"; ref_reset="$(cen_resets ref)"; ref_rows="$(gather_rows ref)"
hard
if [ -z "$ref_rows" ]; then
    fail "ref: no 'ple gather:' line at all -- this arm never took the HOST PLE path (the model's per_layer_token_embd is on a device, or the model has no PLE), so the gate would be vacuous.  Run it on a qwen4exp arm whose table is host-resident"
elif ! ge "$ref_rows" 4096; then
    fail "ref: the largest gathered batch is ${ref_rows} rows, below the 4096-row cut -- no batch reaches the marked path (raise UB or use PROMPT_FILE)"
elif p_marks_used "$ref_skip"; then
    ok "ref: ${ref_skip} of $((ref_calls + ref_skip)) calls skipped, largest batch ${ref_rows} rows (the marks are used: the arm is not vacuous)"
else
    fail "ref: ${ref_calls} calls and skipped '${ref_skip}' -- nothing was ever skipped, so the marks are not being consulted (threshold, placement or a broken bitmap)"
fi

# ---- HARD: the reclaim reset is live --------------------------------------------------------------------
hard
if ge "$ref_reset" 1; then
    ok "ref: ${ref_reset} reset(s) after reclaim -- the marks are forgotten from the kernel counter (the memory-pressure path is wired)"
else
    fail "ref: 'resets after reclaim' reads '${ref_reset}' -- the first prompt batch must reset (the stored counter starts at UINT64_MAX), so the reclaim reset is not running"
fi

# ---- HARD: the kill switch is real, and it is the arm that ran ------------------------------------------
off_calls="$(cen_calls off)"; off_skip="$(cen_skipped off)"; off_reset="$(cen_resets off)"
hard
if [ "${off_skip:-x}" = "0" ] && p_switch_bites "$off_calls" "$ref_calls"; then
    ok "off (LLAMA_PLE_ADVISE_ONCE=0): ${off_calls} calls, 0 skipped, $(awk "BEGIN{printf \"%.2fx\", $off_calls / ($ref_calls + 0)}") ref's count -- the switch really restores the per-row path"
else
    fail "off (LLAMA_PLE_ADVISE_ONCE=0): calls '${off_calls}', skipped '${off_skip}' against ref's '${ref_calls}'/'${ref_skip}' (want 0 skipped and >= 1.25x ref's calls)"
fi
hard
if [ "${off_reset:-x}" = "0" ]; then
    ok "off: 0 resets -- with the marks off there is no bitmap to clear (the counter's non-vacuity is ref's alone)"
else
    fail "off: 'resets after reclaim' reads '${off_reset}' (want 0: the kill-switch arm never allocates the bitmap)"
fi

# ---- HARD: the decode cut still holds ------------------------------------------------------------------
dec_calls="$(cen_calls dec)"; dec_skip="$(cen_skipped dec)"; dec_rows="$(gather_rows dec)"
decoff_calls="$(cen_calls decoff)"; decoff_skip="$(cen_skipped decoff)"
hard
if [ "${dec_skip:-x}" = "0" ] && gt0 "$dec_calls" && [ -n "$dec_rows" ] && awk "BEGIN{exit !($dec_rows + 0 < 4096)}"; then
    ok "dec: ${dec_calls} calls and 0 skipped at a ${dec_rows}-row batch -- a decode step keeps the per-row path (no /proc read)"
else
    fail "dec: calls '${dec_calls}', skipped '${dec_skip}' at ${dec_rows:-0} rows (want calls > 0, 0 skipped, and every batch below the 4096-row cut: otherwise the arm does not test the cut at all)"
fi
hard
if [ "${decoff_skip:-x}" = "0" ] && [ "${decoff_calls:-x}" = "${dec_calls:-y}" ]; then
    ok "decoff (below the cut, marks off): ${decoff_calls} calls, 0 skipped -- identical to dec, i.e. the switch is INERT below the cut"
else
    fail "decoff: calls '${decoff_calls}', skipped '${decoff_skip}' against dec's '${dec_calls}'/'${dec_skip}' (want the same call count: below the cut the marks are never consulted)"
fi

# ---- HARD: no abort ------------------------------------------------------------------------------------
for a in ref off dec decoff; do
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
echo
for a in ref off dec decoff; do
    printf "    %-4s %-22s %s\n" "$a" "$(text_hash "$a")" \
        "$(printf 'calls=%s skipped=%s resets=%s batch=%s | %s' "$(cen_calls "$a")" "$(cen_skipped "$a")" \
             "$(cen_resets "$a")" "$(gather_rows "$a")" \
             "$(grep -o 'Prompt: [0-9.]* t/s | Generation: [0-9.]* t/s' "$KEEPOUT/$a/out.txt" | tail -1)")"
done
echo "    logs: $KEEPOUT"
[ "$KEEP" -eq 1 ] || echo "    (--keep keeps them; the gate removed nothing either way)"

if [ "$FAILED" -gt 0 ]; then
    echo "GATE FAILED: $FAILED of $CHECKS checks"
    exit 1
fi
echo "GATE PASSED"
exit 0
