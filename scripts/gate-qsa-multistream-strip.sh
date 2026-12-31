#!/usr/bin/env bash
# The QSA multi-stream prefill query-strip gate (gate 96, r716, contributor PR #704).
#
# WHY THIS EXISTS
#   qwen4exp's QSA prefill indexer is scored in query strips of at most LLAMA_QSA_SCORE_STRIP
#   tokens (default 1024).  Until r716 the strip applied only to a single stream; a multi-stream
#   prefill (n_stream > 1, i.e. a non-unified KV cache with several sequences in one ubatch, such
#   as a `-np 2` server without `--kv-unified`) scored the whole n_tps-wide batch and materialised
#   the full-width score/relu intermediates (e.g. ~281 MiB of compute buffer saved at 131K `-np 2`).
#   Enabling the strip there means every per-strip input is now a NON-CONTIGUOUS view: q_pos,
#   q_col and blk_tail are leading-token views of full-width [n_tokens, n_stream] roots (the stream
#   stride is the root's full token count, not the strip's n_query), blk_idx is a row view, and
#   the F16 4D mask / F32 3D bias additive views carry the same full token stride.  The CUDA and CPU
#   INDEXER_TOPK kernels therefore derive every stream stride from the tensor's real nb[1..3]
#   instead of assuming `s * n_tps`.  Causal block trimming stays single-stream only
#   (mssa_position_prefix requires n_stream == 1), so a multi-stream strip is scored at full block
#   width and is mathematically identical to the unstripped scorer.
#
#   The kill switch is LLAMA_QSA_SCORE_STRIP_MULTISTREAM=0 (default ON; also obeys
#   LLAMA_QSA_SCORE_STRIP=0).
#
# WHAT IT CHECKS
#   A. UNIT ORACLE.  `test-qsa-multistream-strip` (CPU-only) must PASS and `--falsify` must return
#      1.  Besides the policy/model checks it runs the REAL ggml-cpu INDEXER_TOPK op on the
#      production non-contiguous views (derived visibility, F16 4D mask view, F32 3D bias view)
#      and requires byte-identical output to the same op on contiguous copies of the same logical
#      inputs -- the pre-patch ops.cpp fails it (measured: additive_mode=0 mismatch).
#   B. OP MATRIX.  `test-backend-ops -o INDEXER_TOPK` must pass on the GPU backend, including the
#      three new non-contiguous strided-view cases (17 cases on this tree; 14 before r716), and
#      `LIGHTNING_INDEXER` must stay green (the per-strip support probe is now shaped by n_query).
#   C. KLD + CENSUS (main multi-strip shape).  `gate-prefill-logits.sh --ab
#      "LLAMA_QSA_SCORE_STRIP_MULTISTREAM=0"` on a non-unified two-stream qwen4exp ubatch with
#      n_tps=2048 (ctx 4096, chunks 2, -b 8192, -ub 4096) must read bit-identical prefill logits
#      (mean KLD <= 0.000001 (signed, the repo exact-row rule), same-top-p >= 99.99 %), and the gate's kept logs must show the
#      candidate built `n_tps=2048 n_stream=2 strip=1024 strips=2` while the kill-switch arm built
#      `strip=2048 strips=1` (non-vacuity: the point reaches the new path and the switch moves it).
#   D. TAIL-STRIP ARM.  The same point at -ub 2050 gives n_tps=1025 (strips 1024 + 1, a tail strip
#      shorter than 128 tokens and the gfx12 small-n_query kernel branch) -- a second KLD check
#      asserting the same exactness and the candidate's `strip=1024 strips=2` census against the
#      kill-switch `strip=1025 strips=1`.
#   E. GPU FAULTS.  `check-gpu-faults.sh` over the gate's window and every kept log.
#
# Usage:
#   ./scripts/gate-qsa-multistream-strip.sh [--quick] [--no-faults]
#     --quick      run A + B + C only (skip the tail arm)

set -uo pipefail

REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
. "$REPO_DIR/scripts/rocmlib.sh"

QUICK=0
FAULTS=1
for arg in "$@"; do
    case "$arg" in
        --quick)     QUICK=1 ;;
        --no-faults) FAULTS=0 ;;
        -h|--help)   sed -n '2,/^set -uo/p' "$0" | sed 's/^# \{0,1\}//; /^set -uo/d'; exit 0 ;;
        *) echo "unknown argument: $arg" >&2; exit 1 ;;
    esac
done

PPL="${PPL:-$HOME/llama.cpp/build-rocm/bin/llama-perplexity}"
OP_TEST="${OP_TEST:-$(dirname "$PPL")/test-backend-ops}"
UNIT_TEST="${UNIT_TEST:-$(dirname "$PPL")/test-qsa-multistream-strip}"
MODEL="${MODEL:-/llm/models/Qwen4/35B-A3B/IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf}"
GPU="${GPU:-0}"
BACKEND="${BACKEND:-ROCm0}"
BASE_DIR="${BASE_DIR:-$HOME/.cache/rdna-boosts/gates/qsa-multistream-strip}"
EXTRA="${EXTRA:--b 8192 --no-kv-unified -ncmoe 40}"
PINS="${PINS:-ROCBLAS_USE_HIPBLASLT=0,MOE_EXPERT_HEATMAP=load,LLAMA_QSA_SCORE_STRIP_DEBUG=1}"

GATE_SINCE_TS="$(date '+%Y-%m-%d %H:%M:%S')"
OUT="$(mktemp -d "${TMPDIR:-/tmp}/gate-qsa-ms.XXXXXX")"
trap '[ "${KEEP:-0}" = 1 ] || rm -rf "$OUT"' EXIT

fails=0
pass() { echo "  PASS  $*"; }
fail() { echo "  HARD  $*"; fails=$((fails + 1)); }

echo "== gate-qsa-multistream-strip (gate 96, PR #704) =="
echo "ppl    : $PPL"
echo "model  : $MODEL"
echo "extra  : $EXTRA"
echo "pins   : $PINS"
echo

if [ ! -x "$UNIT_TEST" ]; then
    echo "ERROR: unit test missing: $UNIT_TEST" >&2; exit 2
fi
if [ ! -x "$OP_TEST" ]; then
    echo "ERROR: op test missing: $OP_TEST" >&2; exit 2
fi
if [ ! -f "$MODEL" ]; then
    echo "ERROR: model missing: $MODEL" >&2; exit 2
fi

# ---------------------------------------------------------------------------
# A. unit oracle (CPU-only production op + policy)
# ---------------------------------------------------------------------------
echo "==> A. test-qsa-multistream-strip"
if "$UNIT_TEST" > "$OUT/unit.log" 2>&1; then
    pass "A1: unit oracle PASS"
else
    fail "A1: unit oracle failed (log $OUT/unit.log)"
    sed 's/^/    /' "$OUT/unit.log" | tail -10
fi
if "$UNIT_TEST" --falsify > "$OUT/unit-falsify.log" 2>&1; then
    fail "A2: --falsify returned 0 (the negative control is vacuous)"
else
    pass "A2: --falsify returned non-zero (stride corruption is caught)"
fi

# ---------------------------------------------------------------------------
# B. op matrix
# ---------------------------------------------------------------------------
echo
echo "==> B. op matrix"
run_op() {
    local op="$1" want="$2" log="$3"
    if HIP_VISIBLE_DEVICES="$GPU" timeout 600 "$OP_TEST" -b "$BACKEND" -o "$op" > "$log" 2>&1; then
        local ratio
        ratio="$(sed -n 's/^ *\([0-9][0-9]*\)\/\([0-9][0-9]*\) tests passed$/\1 \2/p' "$log" | tail -1)"
        local p n
        read -r p n <<< "$ratio"
        if [ -z "${p:-}" ] || [ "$p" != "$n" ] || [ "$p" -lt "$want" ]; then
            fail "B: $op passed $p/$n (want at least $want, all passing)"
            return 1
        fi
        pass "B: $op $p/$p (>= $want)"
        return 0
    fi
    fail "B: $op failed (log $log)"
    tail -20 "$log" | sed 's/^/    /'
    return 1
}
run_op INDEXER_TOPK 17 "$OUT/op_indexer.log" || true
run_op LIGHTNING_INDEXER 374 "$OUT/op_li.log" || true

# ---------------------------------------------------------------------------
# C/D. KLD + non-vacuity census
# ---------------------------------------------------------------------------
run_kld_arm() { # $1=label $2=ub $3=pin $4=want_base_census $5=want_cand_census
    local label="$1" ub="$2" pin="$3" wbase="$4" wcand="$5"
    local logs="$OUT/$label"
    local logf="$OUT/$label.gate.log"
    local kld="${label}_kld"
    echo
    echo "==> $label: non-unified two-stream qwen4exp ub=$ub, KLD vs LLAMA_QSA_SCORE_STRIP_MULTISTREAM=0"
    if env LOGDIR="$logs" KEEP=1 timeout 1200 "$REPO_DIR/scripts/gate-prefill-logits.sh" \
        --ab "LLAMA_QSA_SCORE_STRIP_MULTISTREAM=0" \
        --base-dir "$BASE_DIR" --model "$MODEL" --kv q8_0 --ctx 4096 --chunks 2 --ub "$ub" \
        --extra "$EXTRA" --pin "$pin" --keep > "$logf" 2>&1; then
        local mk st
        mk="$(sed -n 's/^ *mean KLD = *\([-0-9.][0-9.]*\).*/\1/p' "$logf" | tail -1)"
        st="$(sed -n 's/^ *same top p = *\([0-9.][0-9.]*\) *%.*/\1/p' "$logf" | tail -1)"
        if [ -n "$mk" ] && [ -n "$st" ] && \
           awk -v k="$mk" -v t="$st" 'BEGIN { exit !(k <= 0.000001 && t >= 99.99) }'; then
            pass "$label: KLD exact: mean $mk / same-top-p $st %"
        else
            fail "$label: KLD not bit-identical: mean=${mk:-?} same-top-p=${st:-?} % (log $logf)"
            tail -25 "$logf" | sed 's/^/    /'
        fi
    else
        fail "$label: gate-prefill-logits failed (log $logf)"
        tail -30 "$logf" | sed 's/^/    /'
    fi
    local base_log="$logs/base-record.log"
    local cand_log="$logs/candidate-compare.log"
    if [ -f "$cand_log" ] && grep -Fq "$wcand" "$cand_log"; then
        pass "$label: candidate census reached the stripped multi-stream graph: $wcand"
    else
        fail "$label: candidate log lacks census '$wcand' (non-vacuity) -- $cand_log"
        [ -f "$cand_log" ] && grep -F "QSA query strip" "$cand_log" | sort -u | head -6 | sed 's/^/    /'
    fi
    if [ -f "$base_log" ] && grep -Fq "$wbase" "$base_log"; then
        pass "$label: kill-switch arm census restored the unstripped graph: $wbase"
    else
        fail "$label: base log lacks census '$wbase' -- $base_log"
        [ -f "$base_log" ] && grep -F "QSA query strip" "$base_log" | sort -u | head -6 | sed 's/^/    /'
    fi
}

run_kld_arm main 4096 "$PINS" \
    "QSA query strip: n_tps=2048 n_stream=2 strip=2048 strips=1" \
    "QSA query strip: n_tps=2048 n_stream=2 strip=1024 strips=2"

if [ "$QUICK" = 0 ]; then
    run_kld_arm tail 2050 "LLAMA_QSA_DENSE_SHORTCUT=0,$PINS" \
        "QSA query strip: n_tps=1025 n_stream=2 strip=1025 strips=1" \
        "QSA query strip: n_tps=1025 n_stream=2 strip=1024 strips=2"
else
    echo
    echo "SKIP  D: --quick"
fi

# ---------------------------------------------------------------------------
# E. GPU faults
# ---------------------------------------------------------------------------
if [ "$FAULTS" = 1 ]; then
    echo
    echo "==> E. GPU faults"
    log_args=()
    for f in "$OUT"/*.log "$OUT"/*/*.log; do
        [ -f "$f" ] && log_args+=(--log "$f")
    done
    if "$REPO_DIR/scripts/check-gpu-faults.sh" --since "$GATE_SINCE_TS" "${log_args[@]}" |
        sed 's/^/    /'; then
        pass "E: no GPU fault in the gate's window or any arm's log"
    else
        fail "E: a GPU fault was recorded during this gate's arms"
    fi
fi

echo
if [ "$fails" -eq 0 ]; then
    echo "PASS: multi-stream QSA query stripping is bit-identical to the unstripped scorer, the"
    echo "      non-contiguous view strides are pinned by the CPU oracle and the GPU op matrix, and"
    echo "      the kill switch really moves the graph."
    exit 0
fi
echo "FAIL: $fails check(s) failed -- logs in $OUT"
exit 1
