#!/usr/bin/env bash
# Cost-record and contract gate for the opt-in RDNA3_0 Q4_K strips weight layout
# (block 0012 + seams 0014/0016/0018/0019, GGML_CUDA_Q4K_STRIPS=1, PR #715, register @briansp2020,
# layout credit @kazuho MIT).
#
# WHY THIS EXISTS
#   `GGML_CUDA_Q4K_STRIPS=1` repacks large uniform-scale dense Q4_K matrices in place into 16-row strips.
#   It is a beneficial but NON-BIT-IDENTICAL arm below 128 tokens (sudot4 at 1..8 tokens, INT8-WMMA at
#   9..127; from 128 tokens the exact INT8 tile gives the same bits as Q4_K), so under the default-on
#   numeric policy it ships OPT-IN DEFAULT OFF behind a cost-record gate.  The arm is RDNA3_0 (gfx1100/
#   gfx1101/gfx1102), one GPU, K >= 4096, >= 16M weights, and it does not combine with Q4KW (a repacked
#   matrix no longer has the Q4_K layout Q4KW reads).  On every other arch it must be inert.
#
# WHAT IT CHECKS
#   1. DEFAULT ARM (HARD)       text with the env unset is stable across RUNS, identical to `=0`, and a
#                               `-lv 4` default arm prints no `llama_model_q4k_strips:` line.
#   2. MECHANISM + ARCH SCOPE   `=1 -lv 4` prints the repack line and classifies the box:
#                               * RDNA3_0: >0 of N large Q4_K tensors repacked; the strips arm is
#                                 repeatable run to run (it may differ from stock below 128 tokens, so
#                                 stock == strips is NOT asserted); width probe P=256 and P=4096 PASS;
#                                 test-q4k-strips passes 21/21 on five shapes (105/105, op oracle).
#                               * non-RDNA3_0: 0 of N large Q4_K tensors repacked and the text is
#                                 byte-identical to default (the arm is inert, not merely absent).
#   3. KLD COST RECORD (RDNA3_0, unless --skip-kld)   delegated to scripts/gate-prefill-logits.sh:
#                               * ub1024 >=128-token point must read exact (mean KLD <= 0.000001,
#                                 same-top-p >= 99.99 %);
#                               * ub8 reaching point records the lossy width cost (reported; fails only
#                                 past COST_CEIL_KLD, default 0.05).
#   4. GPU journal clean (--no-faults skips) and every arm log scanned for abort/assert/fault lines.
#
# Usage:
#   ./gate-q4k-strips.sh [--no-faults] [--skip-kld] [--keep]
# Environment:
#   LLAMA_CLI       llama-cli path         (default ~/llama.cpp/build-rocm/bin/llama-cli)
#   BIN             binary dir             (default dirname of LLAMA_CLI)
#   MODEL           model gguf             (default Glimmer 1.5 30B UD-Q4_K_XL; RDNA3_0 needs >0 repacked)
#   PROMPT          text prompt            (default prompts/prose-rdna-boosts.txt)
#   TEST_STRIPS     test-q4k-strips path   (default $BIN/test-q4k-strips)
#   GPU             HIP_VISIBLE_DEVICES    (default 0)
#   CTX             text-arm context       (default 8192)
#   NGEN            generated tokens       (default 32)
#   RUNS            repeat runs            (default 2)
#   BASE_DIR        KLD base directory     (default ~/.cache/rdna-boosts/gates/q4k-strips)
#   COST_CEIL_KLD   catastrophic KLD ceiling (default 0.05)
#   KEEPOUT         log dir                (default mktemp -d)
#   TIME_LIMIT      per-run timeout seconds (default 600)
set -uo pipefail
REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
LLAMA_CLI="${LLAMA_CLI:-$HOME/llama.cpp/build-rocm/bin/llama-cli}"
BIN="${BIN:-$(dirname "$LLAMA_CLI")}"
MODEL="${MODEL:-/llm/models/Glimmer-1.5/30B/Q4_K_XL/Muse-Glimmer-1.5-30B-UD-Q4_K_XL.gguf}"
PROMPT="${PROMPT:-$REPO_DIR/prompts/prose-rdna-boosts.txt}"
TEST_STRIPS="${TEST_STRIPS:-$BIN/test-q4k-strips}"
GPU="${GPU:-0}"
CTX="${CTX:-8192}"
NGEN="${NGEN:-32}"
RUNS="${RUNS:-2}"
BASE_DIR="${BASE_DIR:-$HOME/.cache/rdna-boosts/gates/q4k-strips}"
COST_CEIL_KLD="${COST_CEIL_KLD:-0.05}"
TIME_LIMIT="${TIME_LIMIT:-600}"
FAULTS=1
SKIP_KLD=0
KEEP=0
while [ $# -gt 0 ]; do
    case "$1" in
        --no-faults) FAULTS=0; shift ;;
        --skip-kld)  SKIP_KLD=1; shift ;;
        --keep)      KEEP=1; shift ;;
        -h|--help)   sed -n '2,/^set -uo pipefail/p' "$0" | sed '$d'; exit 0 ;;
        *) echo "unknown argument: $1" >&2; exit 2 ;;
    esac
done
die() { echo "ERROR: $*" >&2; exit 2; }
[ -x "$LLAMA_CLI" ] || die "no llama-cli at $LLAMA_CLI"
[ -f "$MODEL" ] || die "no model at $MODEL"
[ -f "$PROMPT" ] || die "no prompt at $PROMPT"
[ -x "$TEST_STRIPS" ] || die "no test-q4k-strips at $TEST_STRIPS (build the tests target)"
TMP="${KEEPOUT:-$(mktemp -d)}"
mkdir -p "$TMP"
cleanup() { [ "$KEEP" = 1 ] || rm -rf "$TMP"; }
trap cleanup EXIT
SINCE="$(date -d '-1 second' '+%Y-%m-%d %H:%M:%S' 2>/dev/null || true)"
FAILED=0
fail() { echo "FAIL: $*" >&2; FAILED=1; }
pass() { echo "PASS: $*"; }
need() { grep -Eq "$1" "$2" && pass "$3" || fail "$3"; }
forbid() { grep -Eq "$1" "$2" && fail "$3" || pass "$3"; }
hash_of() { python3 "$REPO_DIR/scripts/extract-generated.py" "$1" 2>/dev/null | sed -nE 's/.*sha=([0-9a-f]+).*/\1/p'; }
scan_log() { # tag log
    if grep -Eq 'GGML_ASSERT|Aborted|SIGSEGV|Segmentation fault|page fault|invalid kernel|HIP error' "$2"; then
        fail "$1 log carries an abort/assert/fault line"
    else
        pass "$1 log clean"
    fi
}
run_cli() { # tag env promptfile n lv(0|4) extra args...
    local tag="$1" envs="$2" lv="$3"; shift 3
    local lvargs=(); [ "$lv" = 4 ] && lvargs=(-lv 4)
    # shellcheck disable=SC2086
    env HIP_VISIBLE_DEVICES="$GPU" ROCBLAS_USE_HIPBLASLT=0 $envs timeout "$TIME_LIMIT" "$LLAMA_CLI" \
        -m "$MODEL" -ngl 99 -fa on -ctk q8_0 -ctv q8_0 -c "$CTX" \
        -f "$PROMPT" -n "$NGEN" --seed 42 --temp 0 --no-display-prompt --single-turn \
        "${lvargs[@]}" "$@" > "$TMP/$tag.log" 2>&1
}

echo "==> Q4_K strips gate (gate 99)"
echo "    cli=$LLAMA_CLI model=$MODEL gpu=$GPU runs=$RUNS logs=$TMP"

# ---- 1. default arm: stable, == =0, silent ---------------------------------
for r in $(seq 1 "$RUNS"); do
    run_cli "default$r" "" 0 || fail "default arm $r exit"
    scan_log "default$r" "$TMP/default$r.log"
done
HDEF="$(hash_of "$TMP/default1.log")"
[ -n "$HDEF" ] || fail "default arm produced no text hash"
for r in $(seq 2 "$RUNS"); do
    hr="$(hash_of "$TMP/default$r.log")"
    [ "$hr" = "$HDEF" ] && pass "default repeat $r == $HDEF" || fail "default repeat $r differs ($hr vs $HDEF)"
done
run_cli "zero" "GGML_CUDA_Q4K_STRIPS=0" 0 || fail "GGML_CUDA_Q4K_STRIPS=0 exit"
scan_log "zero" "$TMP/zero.log"
HZ="$(hash_of "$TMP/zero.log")"
[ "$HZ" = "$HDEF" ] && pass "default == GGML_CUDA_Q4K_STRIPS=0 ($HDEF)" || fail "GGML_CUDA_Q4K_STRIPS=0 text differs ($HZ vs $HDEF)"
# short -lv 4 arm to read the default-silence line without loading the long prompt
env HIP_VISIBLE_DEVICES="$GPU" ROCBLAS_USE_HIPBLASLT=0 timeout "$TIME_LIMIT" "$LLAMA_CLI" \
    -m "$MODEL" -ngl 99 -fa on -ctk q8_0 -ctv q8_0 -c 1024 -p "The capital of France is" -n 1 \
    --seed 42 --temp 0 --no-display-prompt --single-turn -lv 4 > "$TMP/default_lv4.log" 2>&1 || fail "default -lv 4 exit"
scan_log "default_lv4" "$TMP/default_lv4.log"
forbid 'llama_model_q4k_strips:' "$TMP/default_lv4.log" "default -lv 4 is silent (no repack line)"

# ---- 2. enabled arm: mechanism + arch scope --------------------------------
env HIP_VISIBLE_DEVICES="$GPU" ROCBLAS_USE_HIPBLASLT=0 GGML_CUDA_Q4K_STRIPS=1 timeout "$TIME_LIMIT" "$LLAMA_CLI" \
    -m "$MODEL" -ngl 99 -fa on -ctk q8_0 -ctv q8_0 -c 1024 -p "The capital of France is" -n 1 \
    --seed 42 --temp 0 --no-display-prompt --single-turn -lv 4 > "$TMP/on_lv4.log" 2>&1 || fail "enabled -lv 4 exit"
scan_log "on_lv4" "$TMP/on_lv4.log"
ARCH="$(grep -oE 'gfx[0-9]{4}' "$TMP/on_lv4.log" | head -1)"
echo "    arch=${ARCH:-unknown}"
LINE="$(grep -m1 'llama_model_q4k_strips:' "$TMP/on_lv4.log" || true)"
[ -n "$LINE" ] && pass "enabled arm prints the repack line: $LINE" || fail "enabled arm printed no llama_model_q4k_strips line"
NREP="$(printf '%s\n' "$LINE" | sed -nE 's/.*: ([0-9]+) of ([0-9]+) large.*/\1/p')"
NLARGE="$(printf '%s\n' "$LINE" | sed -nE 's/.*: ([0-9]+) of ([0-9]+) large.*/\2/p')"
IS_RDNA30=0
case "$ARCH" in gfx1100|gfx1101|gfx1102) IS_RDNA30=1 ;; esac

if [ "$IS_RDNA30" = 1 ]; then
    [ -n "$NREP" ] && [ "$NREP" -gt 0 ] && [ "$NREP" -le "$NLARGE" ] \
        && pass "RDNA3_0 repacked $NREP of $NLARGE large Q4_K tensors (non-vacuous)" \
        || fail "RDNA3_0 repacked nothing ($NREP of $NLARGE) -- the arm is vacuous"
    # repeatable strips text (stock == strips is not asserted: <128 tokens is a different rounding)
    for r in $(seq 1 "$RUNS"); do
        run_cli "strips$r" "GGML_CUDA_Q4K_STRIPS=1" 0 || fail "strips arm $r exit"
        scan_log "strips$r" "$TMP/strips$r.log"
    done
    HSTR="$(hash_of "$TMP/strips1.log")"
    [ -n "$HSTR" ] && pass "strips greedy text $HSTR" || fail "strips arm produced no text hash"
    for r in $(seq 2 "$RUNS"); do
        hr="$(hash_of "$TMP/strips$r.log")"
        [ "$hr" = "$HSTR" ] && pass "strips repeat $r == $HSTR" || fail "strips repeat $r differs ($hr vs $HSTR)"
    done
    # op oracle: 5 shapes x 21 checks
    for shp in "4096 4096" "4096 6656" "6656 4096" "6656 19968" "19968 6656"; do
        tag="op_$(echo "$shp" | tr ' ' x)"
        if env HIP_VISIBLE_DEVICES="$GPU" timeout "$TIME_LIMIT" "$TEST_STRIPS" $shp > "$TMP/$tag.log" 2>&1 \
                && grep -q '21/21 passed' "$TMP/$tag.log"; then
            pass "test-q4k-strips $shp 21/21"
        else
            fail "test-q4k-strips $shp failed"
        fi
        scan_log "$tag" "$TMP/$tag.log"
    done
    # width probe at short and long prefixes
    if [ -x "$BIN/test-logits-width-probe" ]; then
        for P in 256 4096; do
            if env HIP_VISIBLE_DEVICES="$GPU" GGML_CUDA_Q4K_STRIPS=1 timeout "$TIME_LIMIT" \
                    "$BIN/test-logits-width-probe" "$MODEL" "$PROMPT" "$P" 512 > "$TMP/probe-$P.log" 2>&1 \
                    && grep -q '^width_purity=PASS' "$TMP/probe-$P.log"; then
                pass "width probe P=$P PASS"
            else
                fail "width probe P=$P failed"
            fi
            scan_log "probe-$P" "$TMP/probe-$P.log"
        done
    else
        fail "no test-logits-width-probe at $BIN"
    fi

    # ---- 3. KLD cost record (delegated) ------------------------------------
    if [ "$SKIP_KLD" = 0 ]; then
        echo "-- KLD ub1024 (>=128-token exact path)"
        if env HIP_VISIBLE_DEVICES="$GPU" timeout 1200 "$REPO_DIR/scripts/gate-prefill-logits.sh" \
                --record --ab "" --candidate-env "GGML_CUDA_Q4K_STRIPS=1" \
                --model "$MODEL" --kv q8_0 --ctx 512 --chunks 4 --ub 1024 \
                --max-kld 0.000001 --min-top-p 99.99 \
                --base-dir "$BASE_DIR" --pin ROCBLAS_USE_HIPBLASLT=0 > "$TMP/kld1024.log" 2>&1; then
            pass "KLD ub1024 exact: $(grep -m1 'mean KLD' "$TMP/kld1024.log" | tr -s ' ') / $(grep -m1 'same top p' "$TMP/kld1024.log" | tr -s ' ')"
        else
            fail "KLD ub1024 point failed (see $TMP/kld1024.log)"
        fi
        echo "-- KLD ub8 (1..8-token sudot4 cost record)"
        if env HIP_VISIBLE_DEVICES="$GPU" timeout 1200 "$REPO_DIR/scripts/gate-prefill-logits.sh" \
                --record --ab "" --candidate-env "GGML_CUDA_Q4K_STRIPS=1" \
                --model "$MODEL" --kv q8_0 --ctx 512 --chunks 4 --ub 8 \
                --max-kld "$COST_CEIL_KLD" --min-top-p 0 \
                --base-dir "$BASE_DIR" --pin ROCBLAS_USE_HIPBLASLT=0 > "$TMP/kld8.log" 2>&1; then
            pass "KLD ub8 cost record: $(grep -m1 'mean KLD' "$TMP/kld8.log" | tr -s ' ') / $(grep -m1 'same top p' "$TMP/kld8.log" | tr -s ' ')"
        else
            fail "KLD ub8 cost record failed or exceeded ceiling $COST_CEIL_KLD (see $TMP/kld8.log)"
        fi
    else
        echo "SKIP: KLD arms (--skip-kld)"
    fi
else
    # non-RDNA3_0: the env must be inert (0 repacked) and the text must equal default
    [ -n "$NREP" ] && [ "$NREP" = 0 ] \
        && pass "non-RDNA3_0 inert: 0 of $NLARGE repacked ($ARCH)" \
        || fail "non-RDNA3_0 repacked $NREP tensors -- arch gate failed"
    run_cli "strips_inert" "GGML_CUDA_Q4K_STRIPS=1" 0 || fail "strips inert arm exit"
    scan_log "strips_inert" "$TMP/strips_inert.log"
    HI="$(hash_of "$TMP/strips_inert.log")"
    [ "$HI" = "$HDEF" ] && pass "non-RDNA3_0 strips text == default ($HDEF)" || fail "non-RDNA3_0 strips text differs ($HI vs $HDEF)"
    # the op test must self-skip off RDNA3_0 rather than fail
    if env HIP_VISIBLE_DEVICES="$GPU" timeout 120 "$TEST_STRIPS" 4096 4096 > "$TMP/op_skip.log" 2>&1 \
            && grep -q '^SKIP:' "$TMP/op_skip.log"; then
        pass "test-q4k-strips self-skips off RDNA3_0"
    else
        fail "test-q4k-strips did not self-skip off RDNA3_0"
    fi
    echo "SKIP: KLD arms (feature inert on $ARCH)"
fi

# ---- 4. GPU journal --------------------------------------------------------
if [ "$FAULTS" = 1 ] && [ -x "$REPO_DIR/scripts/check-gpu-faults.sh" ]; then
    if bash "$REPO_DIR/scripts/check-gpu-faults.sh" --since "$SINCE" --quiet; then
        pass "GPU journal clean"
    else
        fail "GPU faults in the run window"
    fi
fi

if [ "$FAILED" = 0 ]; then
    echo "PASS (gate 99)"
    exit 0
else
    echo "FAIL (gate 99)"
    exit 1
fi
