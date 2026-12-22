#!/usr/bin/env bash
# The hybrid n-gram + draft-mtp* EMA arbiter gate (gate 75; block 0013 + block 0014 amendment, r600,
# contributor PR #586).
#
# WHY THIS EXISTS
#   When an n-gram speculator and draft-mtp* are configured together in --spec-type, the legacy code
#   gave every n-gram hit unconditional precedence.  A weak n-gram match then preempts a much better
#   MTP draft and costs decode throughput (measured here on Qwen3.8-27B UD-Q4_K_XL, ngram-simple
#   size_n 4 size_m 6 + draft-mtp n_max 4: -9 % generation on code and prose).  LLAMA_SPEC_HYBRID_ARBITER
#   (default 1, kill switch 0) adds an EMA arbiter comparing the n-gram draft's expected accepted
#   tokens against draft-mtp*'s per-position acceptance EMA.  Because it is default-on, a text arm
#   alone cannot grade it: the arbiter-off arm reads the SAME greedy text and would pass trivially.
#   The census is the non-vacuity oracle, plus the recovery and no-regression rate checks.
#
# WHAT IT CHECKS
#   HARD  * every arm exits cleanly and (unless --no-faults) the GPU journal is clean;
#   HARD  * same-seed greedy text is byte-identical across PURE (draft-mtp only), ARBITER=0 (legacy
#           ngram-simple + draft-mtp) and DEFAULT (arbiter on) on two prompts (code-python and
#           prose-rdna-boosts) -- the arbiter is drafter-selection only and must not move a token;
#   HARD  * recovery: on BOTH prompts the default arm's Generation t/s is at least MIN_GAIN (1.02) x
#           the arbiter-off arm's (measured r600: code 87.3 vs 79.9 = 1.093, prose 66.8 vs 61.0 =
#           1.095).  A build without the arbiter reads ratio ~1.0 and fails;
#   HARD  * census non-vacuity (-lv 4, code-python): the default arm logs `hybrid_arbiter: enabled`,
#           its summary has ngram_preempt_skipped > 0 and mtp_wins > 0 (the arbiter really declined
#           weak n-gram candidates and really let MTP draft); ARBITER=0 logs `disabled via
#           LLAMA_SPEC_HYBRID_ARBITER=0` and no summary; PURE logs no hybrid_arbiter line at all;
#   HARD  * recall retention (ngram-mod nm45 + draft-mtp-adaptive on recall.txt): all three arms
#           read one text, the default arm is within MIN_RECALL (0.95) of the arbiter-off rate
#           (measured 382.4 vs 380.9 t/s), and its census has ngram_wins > 0 -- the arbiter must
#           keep using high-acceptance long n-gram drafts, not suppress them in favour of MTP.
#
# Usage: ./gate-spec-hybrid-arbiter.sh [--no-faults] [--keep]
#   --no-faults   skip scripts/check-gpu-faults.sh
#   --keep        keep the work directory and print it
#
# Environment:
#   MODEL         target GGUF (default Qwen3.8-27B UD-Q4_K_XL, embedded MTP head -- do NOT pass -md)
#   LLAMA_CLI     llama-cli binary (default ~/llama.cpp/build-rocm/bin/llama-cli)
#   DEVICES       HIP_VISIBLE_DEVICES (default 0)
#   N             generated tokens per prompt arm (default 400)
#   CTX           context size (default 16384)
#   MIN_GAIN      minimum default/off generation ratio on code and prose (default 1.02)
#   MIN_RECALL    minimum default/off generation ratio on recall (default 0.95)
#   PORT / no server arm
#
# Exit: 0 PASS, 1 FAIL, 2 usage/setup error.
set -uo pipefail

REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
MODEL="${MODEL:-/llm/models/Qwen3.8/27B/Q4_K_XL/Qwen3.8-27B-UD-Q4_K_XL.gguf}"
LLAMA_CLI="${LLAMA_CLI:-$HOME/llama.cpp/build-rocm/bin/llama-cli}"
DEVICES="${DEVICES:-0}"
N="${N:-400}"
CTX="${CTX:-16384}"
MIN_GAIN="${MIN_GAIN:-1.02}"
MIN_RECALL="${MIN_RECALL:-0.95}"
EXTRACT="$REPO_DIR/scripts/extract-generated.py"
FAULTS=1
KEEP=0

while [ $# -gt 0 ]; do
    case "$1" in
        --no-faults) FAULTS=0; shift ;;
        --keep)      KEEP=1; shift ;;
        -h|--help)   sed -n '2,/^set -uo/p' "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//; /^set -uo/d'; exit 0 ;;
        *) echo "ERROR: unknown argument: $1" >&2; exit 2 ;;
    esac
done

[ -x "$LLAMA_CLI" ] || { echo "ERROR: llama-cli not found/executable: $LLAMA_CLI" >&2; exit 2; }
[ -f "$MODEL" ]     || { echo "ERROR: model not found: $MODEL" >&2; exit 2; }
command -v python3 >/dev/null || { echo "ERROR: python3 is required" >&2; exit 2; }
[ -f "$EXTRACT" ]   || { echo "ERROR: missing $EXTRACT" >&2; exit 2; }
for p in code-python prose-rdna-boosts recall; do
    [ -f "$REPO_DIR/prompts/$p.txt" ] || { echo "ERROR: missing prompt $p.txt" >&2; exit 2; }
done

WORK="$(mktemp -d "${TMPDIR:-/tmp}/rdna-hybrid-arbiter.XXXXXX")" || exit 2
cleanup() {
    if [ "$KEEP" -eq 0 ]; then rm -rf "$WORK"; else echo "kept: $WORK"; fi
}
trap cleanup EXIT
GATE_SINCE_TS="$(date -d '-1 second' '+%Y-%m-%d %H:%M:%S' 2>/dev/null || true)"

PASS=0; FAIL=0; SKIP=0
ok()   { PASS=$((PASS+1)); printf 'PASS  %s\n' "$*"; }
bad()  { FAIL=$((FAIL+1)); printf 'FAIL  %s\n' "$*"; }
skip() { SKIP=$((SKIP+1)); printf 'SKIP  %s\n' "$*"; }

# run <tag> <spec args> <prompt file> <lv|none> <extra env...>
# writes $WORK/<tag>.log and sets R_HASH / R_TPS
run_arm() {
    local tag="$1" spec="$2" prompt="$3" lv="$4"; shift 4
    local log="$WORK/$tag.log"
    local lvarg=()
    [ "$lv" != "none" ] && lvarg=(-lv "$lv")
    # shellcheck disable=SC2086
    timeout 600 env HIP_VISIBLE_DEVICES="$DEVICES" ROCBLAS_USE_HIPBLASLT=0 "$@" \
        "$LLAMA_CLI" -m "$MODEL" -ngl 99 -sm layer -c "$CTX" -n "$N" --seed 42 --temp 0 \
        --no-display-prompt --single-turn --reasoning off $spec "${lvarg[@]}" \
        -p "$(cat "$REPO_DIR/prompts/$prompt.txt")" > "$log" 2>&1
    local rc=$?
    if [ "$rc" -eq 124 ]; then bad "$tag timed out"; return 1; fi
    if [ "$rc" -ne 0 ]; then bad "$tag exited $rc"; return 1; fi
    if grep -qE 'GGML_ASSERT|terminate called|Segmentation fault|Aborted|core dumped' "$log"; then
        bad "$tag aborted"; return 1
    fi
    R_TPS="$(grep -oE 'Generation: [0-9]+(\.[0-9]+)?' "$log" | tail -1 | awk '{print $2}')"
    R_HASH=""
    if [ "$lv" = "none" ]; then
        R_HASH="$("$EXTRACT" "$log" 2>/dev/null || true)"
        [ -n "$R_HASH" ] || { bad "$tag: text hash extraction failed"; return 1; }
    fi
    return 0
}

# ---- 1. code-python and prose: purity + recovery ------------------------------------------------
for prompt in code-python prose-rdna-boosts; do
    run_arm "${prompt}-pure" "--spec-type draft-mtp --spec-draft-n-max 4" "$prompt" none \
        || continue
    pure_hash="$R_HASH"; pure_tps="$R_TPS"
    run_arm "${prompt}-off" "--spec-type ngram-simple,draft-mtp --spec-ngram-simple-size-n 4 --spec-ngram-simple-size-m 6 --spec-draft-n-max 4" "$prompt" none \
        LLAMA_SPEC_HYBRID_ARBITER=0 || continue
    off_hash="$R_HASH"; off_tps="$R_TPS"
    run_arm "${prompt}-on" "--spec-type ngram-simple,draft-mtp --spec-ngram-simple-size-n 4 --spec-ngram-simple-size-m 6 --spec-draft-n-max 4" "$prompt" none \
        || continue
    on_hash="$R_HASH"; on_tps="$R_TPS"

    if [ "$pure_hash" = "$off_hash" ] && [ "$off_hash" = "$on_hash" ]; then
        ok "$prompt text identical across pure/off/on: $pure_hash"
    else
        bad "$prompt text differs: pure=$pure_hash off=$off_hash on=$on_hash"
    fi
    ratio="$(awk -v a="$on_tps" -v b="$off_tps" 'BEGIN { printf "%.4f", (b > 0 ? a / b : 0) }')"
    if awk -v r="$ratio" -v m="$MIN_GAIN" 'BEGIN { exit !(r >= m) }'; then
        ok "$prompt recovery: on $on_tps t/s vs off $off_tps t/s (x$ratio >= $MIN_GAIN, pure $pure_tps)"
    else
        bad "$prompt recovery: on $on_tps t/s vs off $off_tps t/s (x$ratio < $MIN_GAIN)"
    fi
done

# ---- 2. census non-vacuity (code-python, -lv 4) --------------------------------------------------
run_arm "census-pure" "--spec-type draft-mtp --spec-draft-n-max 4" code-python 4 || true
if [ -f "$WORK/census-pure.log" ]; then
    if grep -q 'hybrid_arbiter' "$WORK/census-pure.log"; then
        bad "census: pure draft-mtp logged a hybrid_arbiter line"
    else
        ok "census: pure draft-mtp is inert (no hybrid_arbiter line)"
    fi
fi

run_arm "census-off" "--spec-type ngram-simple,draft-mtp --spec-ngram-simple-size-n 4 --spec-ngram-simple-size-m 6 --spec-draft-n-max 4" code-python 4 \
    LLAMA_SPEC_HYBRID_ARBITER=0 || true
if [ -f "$WORK/census-off.log" ]; then
    if grep -q 'hybrid_arbiter: disabled via LLAMA_SPEC_HYBRID_ARBITER=0' "$WORK/census-off.log" \
       && ! grep -q 'hybrid_arbiter: ngram_wins=' "$WORK/census-off.log"; then
        ok "census: LLAMA_SPEC_HYBRID_ARBITER=0 logs disabled and no summary"
    else
        bad "census: ARBITER=0 arm missing the disabled line or logged a summary"
    fi
fi

run_arm "census-on" "--spec-type ngram-simple,draft-mtp --spec-ngram-simple-size-n 4 --spec-ngram-simple-size-m 6 --spec-draft-n-max 4" code-python 4 || true
if [ -f "$WORK/census-on.log" ]; then
    if grep -q 'hybrid_arbiter: enabled (ngram + draft-mtp' "$WORK/census-on.log"; then
        ok "census: default arm logs hybrid_arbiter enabled"
    else
        bad "census: default arm did not log hybrid_arbiter enabled"
    fi
    stats_line="$(grep 'hybrid_arbiter: ngram_wins=' "$WORK/census-on.log" | tail -1 || true)"
    if [ -n "$stats_line" ]; then
        skips="$(printf '%s' "$stats_line" | sed -n 's/.*ngram_preempt_skipped=\([0-9]*\).*/\1/p')"
        mtp_wins="$(printf '%s' "$stats_line" | sed -n 's/.*mtp_wins=\([0-9]*\).*/\1/p')"
        if [ "${skips:-0}" -gt 0 ] && [ "${mtp_wins:-0}" -gt 0 ]; then
            ok "census: default arm really skipped weak n-gram drafts and used MTP (skipped=$skips mtp_wins=$mtp_wins)"
        else
            bad "census: default arm is vacuous (skipped=${skips:-?} mtp_wins=${mtp_wins:-?})"
        fi
    else
        bad "census: default arm has no hybrid_arbiter summary line"
    fi
fi

# ---- 3. recall retention: ngram-mod nm45 + draft-mtp-adaptive -------------------------------------
REC_SPEC="--spec-type ngram-mod,draft-mtp-adaptive --spec-ngram-mod-n-match 45 --spec-draft-n-max 9 --spec-draft-n-start 9"
PURE_SPEC="--spec-type draft-mtp-adaptive --spec-draft-n-max 9"
run_arm "recall-pure" "$PURE_SPEC" recall none || true
if [ -f "$WORK/recall-pure.log" ]; then
    rp_hash="$R_HASH"
else
    rp_hash=""
fi
run_arm "recall-off" "$REC_SPEC" recall none LLAMA_SPEC_HYBRID_ARBITER=0 || true
if [ -f "$WORK/recall-off.log" ]; then
    ro_hash="$R_HASH"; ro_tps="$R_TPS"
else
    ro_hash=""; ro_tps=0
fi
run_arm "recall-on" "$REC_SPEC" recall none || true
if [ -f "$WORK/recall-on.log" ]; then
    rn_hash="$R_HASH"; rn_tps="$R_TPS"
else
    rn_hash=""; rn_tps=0
fi

if [ -n "$rp_hash" ] && [ "$rp_hash" = "$ro_hash" ] && [ "$ro_hash" = "$rn_hash" ]; then
    ok "recall text identical across pure/off/on: $rp_hash"
else
    bad "recall text differs: pure=$rp_hash off=$ro_hash on=$rn_hash"
fi
ratio="$(awk -v a="$rn_tps" -v b="$ro_tps" 'BEGIN { printf "%.4f", (b > 0 ? a / b : 0) }')"
if awk -v r="$ratio" -v m="$MIN_RECALL" 'BEGIN { exit !(r >= m) }'; then
    ok "recall retention: on $rn_tps t/s vs off $ro_tps t/s (x$ratio >= $MIN_RECALL)"
else
    bad "recall retention: on $rn_tps t/s vs off $ro_tps t/s (x$ratio < $MIN_RECALL)"
fi
run_arm "recall-census" "$REC_SPEC" recall 4 || true
if [ -f "$WORK/recall-census.log" ]; then
    stats_line="$(grep 'hybrid_arbiter: ngram_wins=' "$WORK/recall-census.log" | tail -1 || true)"
    ngram_wins="$(printf '%s' "$stats_line" | sed -n 's/.*ngram_wins=\([0-9]*\).*/\1/p')"
    if [ "${ngram_wins:-0}" -gt 0 ]; then
        ok "recall census: arbiter kept high-acceptance n-gram drafts (ngram_wins=$ngram_wins)"
    else
        bad "recall census: arbiter never chose n-gram (ngram_wins=${ngram_wins:-?})"
    fi
fi

# ---- 4. GPU journal ------------------------------------------------------------------------------
if [ "$FAULTS" -eq 1 ] && [ -n "$GATE_SINCE_TS" ] && [ -x "$REPO_DIR/scripts/check-gpu-faults.sh" ]; then
    if "$REPO_DIR/scripts/check-gpu-faults.sh" --since "$GATE_SINCE_TS" > "$WORK/gpu-faults.log" 2>&1; then
        ok "GPU journal clean since $GATE_SINCE_TS"
    else
        bad "GPU journal reports a fault since $GATE_SINCE_TS (see $WORK/gpu-faults.log)"
    fi
else
    skip "GPU journal check"
fi

echo "==> hybrid-arbiter gate: $PASS passed, $FAIL failed, $SKIP skipped"
[ "$FAIL" -eq 0 ]
