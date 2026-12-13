#!/usr/bin/env bash
# Cost-record and contract gate for the opt-in RDNA4 FWHT-256 / 1x256 signed-int8 WMMA dense GEMM
# and fused dense SwiGLU (block 0006, GGML_CUDA_MMB_I8=1; contributor PR #497, @zhq445078388).
#
# WHY THIS EXISTS
#   `GGML_CUDA_MMB_I8=1` serves RDNA4 (gfx1200/gfx1201) quantized dense prefill -- Q4_K, Q5_K, Q6_K,
#   Q8_0, IQ4_XS, IQ4_NL -- with a wave32 256-point Walsh-Hadamard rotation of BOTH operands along K
#   followed by 1x256 symmetric signed int8 quantization into v_wmma_i32_16x16x16_iu8, plus a fused
#   gate+up+SwiGLU tile.  One int32 rescale per 256 K-elements is what buys the speed (+29.0 / +74.3 /
#   +33.2 % pp2048 on Q8_0 / Q6_K / UD-Q4_K_M, 1 device, ROCBLAS_USE_HIPBLASLT=0 pinned); the SECOND
#   quantization it performs on already-quantized weights is what it costs -- mean KLD 0.000833 /
#   0.000915 / 0.002775 and same-top-p 97.569 / 98.000 / 97.804 % against the exact path, measured on
#   the point below.  That is an order of magnitude closer to exact than E4M3 (`MMB_FP8`, 0.007219 /
#   0.007471 / 0.008889 and 94.471 / 94.157 / 95.176 % at the same point) and it is still short of the
#   0.005 / 98.0 % DEFAULT floor at two of three points, so the arm CAN NEVER BE A DEFAULT either.
#   It is therefore governed by a COST-RECORD gate, exactly like its sibling `gate-mmb-fp8.sh`: the
#   default arm must stay bit-identical and silent, and the enabled arm records what it costs.
#
# WHAT IT CHECKS
#   1. DEFAULT ARM (HARD)          greedy text with `GGML_CUDA_MMB_I8` unset is run-to-run stable,
#                                  matches `GGML_CUDA_MMB_I8=0` byte for byte (and `BASELINE_CLI` /
#                                  `EXPECTED_SHA` when given), emits NO census line under
#                                  `GGML_CUDA_MMB_LOG=1`.
#   2. MECHANISM + KILL-SWITCH ORDER (HARD, on RDNA4)
#                                  `I8=1` -> `gemms > 0` and `glu_pairs > 0`; `I8=1 I8_GLU=0` -> `glu=0`,
#                                  `glu_pairs=0`, `dense > 0`; `MMB=0 I8=1` -> `mmb=0`, `gemms=0`,
#                                  `mmb_off > 0`, and the DEFAULT greedy text.
#                                  The same run classifies the box: `gemms > 0` => RDNA4,
#                                  `gemms == 0 && non_rdna4 > 0` => section 6 applies instead.
#   3. FUSED GLU == UNFUSED CHAIN (HARD, on RDNA4)
#                                  `I8=1` vs `I8=1 I8_GLU=0` at the KLD point: mean KLD <= CHAIN_MAX_KLD
#                                  and same-top-p >= CHAIN_MIN_TOPP, with `glu_pairs > 0` on the fused arm
#                                  and `0` on the unfused one (a vacuous pair reads identical text).
#   4. SHORT PROMPT (< MIN_T) INERT (HARD)
#                                  `I8=1 MMB_LOG=1` on a <= 31-token prompt: default text and NO line.
#   5. COST RECORD (records; ceiling only)  for each present model, `gate-prefill-logits.sh` records the
#                                  base from THIS build's default arm and compares `MMB_I8=1` against it,
#                                  printing mean KLD / same-top-p and the census.  Fails only on a crash,
#                                  a vacuous `gemms=0` on RDNA4, or KLD > COST_CEIL_KLD.
#   6. NON-RDNA4 INERT (HARD when the box is not RDNA4)
#                                  `I8=1` produces the default text and `gemms=0` with `non_rdna4 > 0`.
#   7. MULTI-GPU `-sm tensor` (HARD when >= 2 GPUs)  default text == `I8=0`; on RDNA4 the arm reports
#                                  `gemms > 0` on EVERY rank.
#
# THE KLD ARMS ARE DELEGATED, ON PURPOSE.  Sections 3 and 5 call `scripts/gate-prefill-logits.sh`
# instead of reimplementing `--kl-divergence`: one instrument, one base-file bookkeeping (the ROCm-line
# pin, the corpus hash, the tmpfs refusal, the `.meta` compatibility check) and one place to fix a
# parsing bug.  The cost arm passes `--max-kld 999 --min-top-p 0` so that the instrument RECORDS a
# value it would otherwise refuse -- the purity verdict for this arm is settled (it is not a default)
# and what this gate owes is the number.
#
# Usage:
#   ./gate-mmb-i8.sh [--no-faults] [--skip-kld]
# Environment:
#   LLAMA_CLI       llama-cli path         (default: ~/llama.cpp/build-rocm/bin/llama-cli)
#   LLAMA_PPL       llama-perplexity path  (default: sibling of LLAMA_CLI)
#   BASELINE_CLI    optional pre-amendment llama-cli for the default-arm identity assertion
#   EXPECTED_SHA    optional 12-hex sha of that build's prose output
#   MODEL           primary model for the text/chain/short/multi-GPU arms
#                   (default: /llm/models/Qwen3.8/27B/Q8_0/Qwen3.8-27B-Q8_0.gguf)
#   MODEL_Q4K/_Q5K/_Q6K/_Q80/_IQ4XS/_IQ4NL   cost-record models; a type whose file is absent is SKIPPED
#                   and the run SAYS so (the arm serves six layouts and Q5_K/IQ4_XS/IQ4_NL are exactly
#                   what `MMB_FP8` declines on a dynamic quant -- the census names them, so read it)
#   GPU             primary HIP_VISIBLE_DEVICES (default: 0)
#   ARMS            multi-GPU arms, space-separated, form `<devs>:<sm>` (default: `0,2:tensor 0,1,2:tensor`
#                   filtered by the GPU count)
#   RUNS            repeats for the default stability check (default: 2)
#   NGEN            generated tokens for the text arms (default: 24)
#   CTX             context size for the text arms (default: 8192)
#   KLD_CTX/KLD_CHUNKS/KLD_UB   the KLD point (default: 512 / 10 / 2048)
#   COST_CEIL_KLD   catastrophic ceiling on a recorded KLD (default: 0.05)
#   CHAIN_MAX_KLD   fused-GLU vs unfused-chain limit (default: 0.00005)
#   CHAIN_MIN_TOPP  ... and its same-top-p floor (default: 99.99)
#   PROMPT_FILE     long prose prompt      (default: prompts/recall.txt)
#   SHORT_PROMPT    short prompt (< 128 tokens)
#   EXTRA_ARGS      extra llama-cli args   (default: `-ngl 99 -fa on -b 2048 -ub 2048`)
#   KEEPOUT         log directory          (default: mktemp -d)
#   TIME_LIMIT      per-run timeout in seconds (default: 1800)
#   --no-faults     skip check-gpu-faults.sh
#   --skip-kld      skip sections 3 and 5 (text + census arms only)
#
# Recorded numbers are only comparable inside this environment: every arm pins
# HIP_VISIBLE_DEVICES and ROCBLAS_USE_HIPBLASLT=0 itself (a fresh-process prefill comparison is
# otherwise a library lottery -- INVARIANTS.md r44 / GREEDY-PURITY.md S44), and the box must be idle
# (a desktop session moves a multi-slot timing arm by 12-15 %).  The KLD point is ctx 512 / 10 chunks /
# -ub 2048, the point the PR #488 and PR #497 reviews both used.
set -uo pipefail

REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
LLAMA_CLI="${LLAMA_CLI:-$HOME/llama.cpp/build-rocm/bin/llama-cli}"
LLAMA_PPL="${LLAMA_PPL:-$(dirname "$LLAMA_CLI")/llama-perplexity}"
BASELINE_CLI="${BASELINE_CLI:-}"
EXPECTED_SHA="${EXPECTED_SHA:-}"

MODEL="${MODEL:-/llm/models/Qwen3.8/27B/Q8_0/Qwen3.8-27B-Q8_0.gguf}"
MODEL_Q4K="${MODEL_Q4K:-/llm/models/Qwen3.8/27B/Q4_K_M/Qwen3.8-27B-UD-Q4_K_M.gguf}"
MODEL_Q5K="${MODEL_Q5K:-/llm/models/Qwen3.8/27B/Q5_K/Qwen3.8-27B-UD-Q5_K_M.gguf}"
MODEL_Q6K="${MODEL_Q6K:-/llm/models/Qwen3.8/27B/Q6_K/Qwen3.8-27B-Q6_K.gguf}"
MODEL_Q80="${MODEL_Q80:-$MODEL}"
MODEL_IQ4NL="${MODEL_IQ4NL:-/llm/models/Qwen3.8/27B/IQ4_NL/Qwen3.8-27B-IQ4_NL.gguf}"
MODEL_IQ4XS="${MODEL_IQ4XS:-/llm/models/Qwen3.8/27B/IQ4_XS/Qwen3.8-27B-IQ4_XS.gguf}"

GPU="${GPU:-0}"
ARMS="${ARMS:-}"
RUNS="${RUNS:-2}"
NGEN="${NGEN:-24}"
CTX="${CTX:-8192}"
KLD_CTX="${KLD_CTX:-512}"
KLD_CHUNKS="${KLD_CHUNKS:-10}"
KLD_UB="${KLD_UB:-2048}"
COST_CEIL_KLD="${COST_CEIL_KLD:-0.05}"
CHAIN_MAX_KLD="${CHAIN_MAX_KLD:-0.00005}"
CHAIN_MIN_TOPP="${CHAIN_MIN_TOPP:-99.99}"
PROMPT_FILE="${PROMPT_FILE:-$REPO_DIR/prompts/recall.txt}"
SHORT_PROMPT="${SHORT_PROMPT:-Explain in two clear sentences why deterministic greedy decoding matters for regression testing.}"
EXTRA_ARGS="${EXTRA_ARGS:--ngl 99 -fa on -b 2048 -ub 2048}"
KEEPOUT="${KEEPOUT:-$(mktemp -d)}"
TIME_LIMIT="${TIME_LIMIT:-1800}"
KLD_BASE_DIR="${KLD_BASE_DIR:-$HOME/.cache/rdna-boosts/gates/mmb-i8}"

FAULTS=1; RUN_KLD=1
for a in "$@"; do
    case "$a" in
        --no-faults) FAULTS=0 ;;
        --skip-kld)  RUN_KLD=0 ;;
        -h|--help)   sed -n '2,/^set -uo/p' "$0" | sed 's/^# \{0,1\}//; /^set -uo/d'; exit 0 ;;
        *) echo "unknown option: $a" >&2; exit 2 ;;
    esac
done

[ "$RUNS" -ge 2 ] || { echo "ERROR: RUNS must be >= 2" >&2; exit 2; }
[ -x "$LLAMA_CLI" ] || { echo "ERROR: no llama-cli at $LLAMA_CLI" >&2; exit 2; }
[ -x "$LLAMA_PPL" ] || { echo "ERROR: no llama-perplexity at $LLAMA_PPL" >&2; exit 2; }
[ -f "$MODEL" ]      || { echo "ERROR: no model at $MODEL" >&2; exit 2; }
[ -f "$PROMPT_FILE" ]|| { echo "ERROR: missing PROMPT_FILE $PROMPT_FILE" >&2; exit 2; }
PROMPT_TEXT="$(cat "$PROMPT_FILE")"
mkdir -p "$KEEPOUT" "$KLD_BASE_DIR"

GATE_SINCE_TS="$(date -d '-1 second' '+%Y-%m-%d %H:%M:%S' 2>/dev/null || true)"
PASS=0; FAIL=0; SKIP=0; HARD_FAIL=0
ok()   { PASS=$((PASS+1)); printf '  PASS  %s\n' "$*"; }
bad()  { FAIL=$((FAIL+1)); HARD_FAIL=1; printf '  FAIL  %s\n' "$*"; }
skip() { SKIP=$((SKIP+1)); printf '  SKIP  %s\n' "$*"; }

# run_cli LOG DEV EXTRA_ENV... -- one llama-cli text/census run, text-hashable unless -lv is present.
run_cli() {
    local log="$1" dev="$2"; shift 2
    env "$@" HIP_VISIBLE_DEVICES="$dev" ROCBLAS_USE_HIPBLASLT=0 \
        timeout "$TIME_LIMIT" "$LLAMA_CLI" -m "$MODEL" -c "$CTX" $EXTRA_ARGS \
        -p "$PROMPT_TEXT" -n "$NGEN" --seed 42 --temp 0 --no-display-prompt --single-turn \
        >"$log" 2>&1
}
text_of() { python3 "$REPO_DIR/scripts/extract-generated.py" "$1" 2>/dev/null | sed -n 's/.*sha=\([0-9a-f]*\).*/\1/p'; }
census()  { grep 'MMB_I8_CENSUS' "$1" 2>/dev/null | head -1; }
# Every field read goes through the CENSUS line, never the whole log: `MMB_CFG` (printed under the same
# GGML_CUDA_MMB_LOG=1) also carries a `glu=1` for the block's own GLU fuser, and a whole-log grep reads
# THAT instead -- measured: it made `I8_GLU=0` look like it had not stood down.
cnt()     { census "$2" | grep -o "[ (=]$1=[0-9]*" | head -1 | sed "s/^[ (=]//" | cut -d= -f2; }

echo "==> gate-mmb-i8.sh -- opt-in RDNA4 FWHT-256/1x256 int8 dense GEMM + fused SwiGLU (GGML_CUDA_MMB_I8)"
echo "    cli=$LLAMA_CLI"
echo "    model=$MODEL  dev=$GPU  ngen=$NGEN runs=$RUNS  kld point=ctx $KLD_CTX/ch $KLD_CHUNKS/ub $KLD_UB"
echo "    logs=$KEEPOUT"

# ---------------------------------------------------------------- 1. default arm
echo
echo "==> 1. default arm (GGML_CUDA_MMB_I8 unset)"
run_cli "$KEEPOUT/def1.log" "$GPU"
D1="$(text_of "$KEEPOUT/def1.log")"
run_cli "$KEEPOUT/def2.log" "$GPU"
D2="$(text_of "$KEEPOUT/def2.log")"
run_cli "$KEEPOUT/def0.log" "$GPU" GGML_CUDA_MMB_I8=0
D0="$(text_of "$KEEPOUT/def0.log")"
[ -n "$D1" ] || bad "1.1 default arm produced no hashable text"
if [ -n "$D1" ] && [ "$D1" = "$D2" ]; then ok "1.1 default arm stable across $RUNS runs (sha=$D1)"; else bad "1.1 default arm not stable ($D1 vs $D2)"; fi
if [ "$D1" = "$D0" ]; then ok "1.2 GGML_CUDA_MMB_I8=0 == unset, byte for byte"; else bad "1.2 GGML_CUDA_MMB_I8=0 moved the text ($D1 vs $D0)"; fi
if [ -n "$BASELINE_CLI" ] && [ -x "$BASELINE_CLI" ]; then
    env HIP_VISIBLE_DEVICES="$GPU" ROCBLAS_USE_HIPBLASLT=0 timeout "$TIME_LIMIT" \
        "$BASELINE_CLI" -m "$MODEL" -c "$CTX" $EXTRA_ARGS -p "$PROMPT_TEXT" -n "$NGEN" \
        --seed 42 --temp 0 --no-display-prompt --single-turn >"$KEEPOUT/base.log" 2>&1
    B0="$(text_of "$KEEPOUT/base.log")"
    if [ "$D1" = "$B0" ]; then ok "1.3 default arm == pre-amendment build ($BASELINE_CLI)"; else bad "1.3 default arm differs from the pre-amendment build ($D1 vs $B0)"; fi
else
    skip "1.3 pre-amendment build identity (BASELINE_CLI not given)"
fi
if [ -n "$EXPECTED_SHA" ]; then
    if [ "$D1" = "$EXPECTED_SHA" ]; then ok "1.4 default arm == EXPECTED_SHA $EXPECTED_SHA"; else bad "1.4 default arm $D1 != EXPECTED_SHA $EXPECTED_SHA"; fi
fi
run_cli "$KEEPOUT/def.log" "$GPU" GGML_CUDA_MMB_LOG=1
if [ -z "$(census "$KEEPOUT/def.log")" ]; then ok "1.5 default arm emits NO MMB_I8_CENSUS line under MMB_LOG=1"; else bad "1.5 default arm printed a census line"; fi

# ---------------------------------------------------------------- 2. mechanism + kill order
echo
echo "==> 2. mechanism, kill-switch order, and the box's arch"
run_cli "$KEEPOUT/on.log" "$GPU" GGML_CUDA_MMB_I8=1 GGML_CUDA_MMB_LOG=1
C_ON="$(census "$KEEPOUT/on.log")"
G_ON="$(cnt gemms "$KEEPOUT/on.log")"; GP_ON="$(cnt glu_pairs "$KEEPOUT/on.log")"
NONRDNA="$(cnt non_rdna4 "$KEEPOUT/on.log")"
RDNA4=0; [ -n "$G_ON" ] && [ "$G_ON" -gt 0 ] && RDNA4=1
if [ "$RDNA4" = 1 ]; then
    printf '    census: %s\n' "$C_ON"
    ok "2.1 I8=1 fires: gemms=$G_ON glu_pairs=$GP_ON -> this box is RDNA4"
elif [ -n "$NONRDNA" ] && [ "$NONRDNA" -gt 0 ]; then
    skip "2.1 not an RDNA4 box (gemms=0, non_rdna4=$NONRDNA) -> section 6 grades inertness"
else
    bad "2.1 I8=1 fired nothing and reported no non_rdna4 fallback (census: '${C_ON:-none}')"
fi
if [ "$RDNA4" = 1 ]; then
    run_cli "$KEEPOUT/noglu.log" "$GPU" GGML_CUDA_MMB_I8=1 GGML_CUDA_MMB_I8_GLU=0 GGML_CUDA_MMB_LOG=1
    GD="$(cnt dense "$KEEPOUT/noglu.log")"; GP="$(cnt glu_pairs "$KEEPOUT/noglu.log")"; GL="$(cnt glu "$KEEPOUT/noglu.log")"
    if [ "${GL:-1}" = 0 ] && [ "${GP:-1}" = 0 ] && [ "${GD:-0}" -gt 0 ]; then
        ok "2.2 I8_GLU=0 keeps the dense GEMMs (dense=$GD) and stops only the fused lane (glu=0, glu_pairs=0)"
    else
        bad "2.2 I8_GLU=0 did not isolate the fused lane (glu=${GL:-?} glu_pairs=${GP:-?} dense=${GD:-?})"
    fi
    run_cli "$KEEPOUT/mmb0.log" "$GPU" GGML_CUDA_MMB=0 GGML_CUDA_MMB_I8=1 GGML_CUDA_MMB_LOG=1
    GZ="$(cnt gemms "$KEEPOUT/mmb0.log")"; MO="$(cnt mmb_off "$KEEPOUT/mmb0.log")"; MB="$(cnt mmb "$KEEPOUT/mmb0.log")"
    if [ "${GZ:-1}" = 0 ] && [ "${MO:-0}" -gt 0 ]; then ok "2.3 MMB=0 stops the arm as well (mmb=${MB:-?} gemms=0 mmb_off=$MO)"; else bad "2.3 MMB=0 left the arm on (gemms=${GZ:-?} mmb_off=${MO:-0})"; fi
    # The census needs -lv 4, and -lv 4 is NOT a text arm (common's per-slot block lands inside the
    # stream), so restoring the text is a SECOND, census-free run: two runs, two questions.
    run_cli "$KEEPOUT/mmb0txt.log" "$GPU" GGML_CUDA_MMB=0 GGML_CUDA_MMB_I8=1
    run_cli "$KEEPOUT/mmb0def.log" "$GPU" GGML_CUDA_MMB=0
    T1="$(text_of "$KEEPOUT/mmb0txt.log")"; T2="$(text_of "$KEEPOUT/mmb0def.log")"
    if [ -n "$T1" ] && [ "$T1" = "$T2" ]; then ok "2.4 MMB=0 I8=1 text == MMB=0 default text (sha=$T1)"; else bad "2.4 MMB=0 I8=1 text differs from the MMB=0 default ($T1 vs $T2)"; fi
fi

# ---------------------------------------------------------------- 3. fused GLU == unfused chain
echo
echo "==> 3. fused gate+up+SwiGLU == the unfused chain (KLD)"
if [ "$RUN_KLD" = 0 ]; then
    skip "3 skipped (--skip-kld)"
elif [ "$RDNA4" != 1 ]; then
    skip "3 not an RDNA4 box"
else
    LOG3="$KEEPOUT/chain.log"
    if "$REPO_DIR/scripts/gate-prefill-logits.sh" \
            --ppl "$LLAMA_PPL" --base-dir "$KLD_BASE_DIR/chain" --model "$MODEL" \
            --ctx "$KLD_CTX" --chunks "$KLD_CHUNKS" --ub "$KLD_UB" \
            --pin "ROCBLAS_USE_HIPBLASLT=0" --allow-base-mismatch \
            --ab "GGML_CUDA_MMB_I8=1 GGML_CUDA_MMB_I8_GLU=0" \
            --candidate-env "GGML_CUDA_MMB_I8=1" >"$LOG3" 2>&1; then
        K3="$(sed -n 's/.*mean KLD = \([-0-9.]*\).*/\1/p' "$LOG3" | head -1)"
        T3="$(sed -n 's/.*same top p = \([0-9.]*\).*/\1/p' "$LOG3" | head -1)"
        ok "3.1 fused GLU vs unfused chain: mean KLD $K3 / same-top-p $T3 % (limits $CHAIN_MAX_KLD / $CHAIN_MIN_TOPP)"
    else
        k3="$(sed -n 's/.*mean KLD = \([-0-9.]*\).*/\1/p' "$LOG3" | head -1)"
        t3="$(sed -n 's/.*same top p = \([0-9.]*\).*/\1/p' "$LOG3" | head -1)"
        bad "3.1 fused GLU diverges from the unfused chain (mean KLD ${k3:-?} / same-top-p ${t3:-?} %; log $LOG3)"
    fi
    if grep -q 'glu_pairs=[1-9]' "$KEEPOUT/on.log"; then ok "3.2 the fused lane really ran (glu_pairs=$GP_ON)"; else bad "3.2 fused lane never ran -- the pair is vacuous"; fi
fi

# ---------------------------------------------------------------- 4. short prompt inert
echo
echo "==> 4. short prompt (< GGML_CUDA_MMB_I8_MIN_T) inert"
SHORT_LOG="$KEEPOUT/short.log"
env GGML_CUDA_MMB_I8=1 GGML_CUDA_MMB_LOG=1 HIP_VISIBLE_DEVICES="$GPU" ROCBLAS_USE_HIPBLASLT=0 \
    timeout "$TIME_LIMIT" "$LLAMA_CLI" -m "$MODEL" -c "$CTX" $EXTRA_ARGS -p "$SHORT_PROMPT" -n "$NGEN" \
    --seed 42 --temp 0 --no-display-prompt --single-turn >"$SHORT_LOG" 2>&1
env HIP_VISIBLE_DEVICES="$GPU" ROCBLAS_USE_HIPBLASLT=0 timeout "$TIME_LIMIT" \
    "$LLAMA_CLI" -m "$MODEL" -c "$CTX" $EXTRA_ARGS -p "$SHORT_PROMPT" -n "$NGEN" \
    --seed 42 --temp 0 --no-display-prompt --single-turn >"$KEEPOUT/short_def.log" 2>&1
S_ON="$(text_of "$SHORT_LOG")"; S_DEF="$(text_of "$KEEPOUT/short_def.log")"
if [ -n "$S_ON" ] && [ "$S_ON" = "$S_DEF" ]; then ok "4.1 short prompt text identical under I8=1 (sha=$S_ON)"; else bad "4.1 short prompt text moved ($S_ON vs $S_DEF)"; fi
if [ -z "$(census "$SHORT_LOG")" ]; then ok "4.2 short prompt emits NO census line (the arm never launched)"; else bad "4.2 short prompt printed a census line"; fi

# ---------------------------------------------------------------- 5. cost record
echo
echo "==> 5. cost record against the exact path (this build's default arm)"
if [ "$RUN_KLD" = 0 ]; then
    skip "5 skipped (--skip-kld)"
elif [ "$RDNA4" != 1 ]; then
    skip "5 not an RDNA4 box"
else
    for pair in "Q4_K:$MODEL_Q4K" "Q5_K:$MODEL_Q5K" "Q6_K:$MODEL_Q6K" "Q8_0:$MODEL_Q80" "IQ4_XS:$MODEL_IQ4XS" "IQ4_NL:$MODEL_IQ4NL"; do
        t="${pair%%:*}"; m="${pair#*:}"
        if [ ! -f "$m" ]; then skip "5 $(printf '%-7s' "$t") no model file ($m) -- the arm's cost on this layout is UNKNOWN, not zero"; continue; fi
        bd="$KLD_BASE_DIR/cost-$(echo "$t" | tr -d '[_]')"
        log="$KEEPOUT/cost-$t.log"
        if ! "$REPO_DIR/scripts/gate-prefill-logits.sh" --record \
                --ppl "$LLAMA_PPL" --base-dir "$bd" --model "$m" \
                --ctx "$KLD_CTX" --chunks "$KLD_CHUNKS" --ub "$KLD_UB" \
                --pin "ROCBLAS_USE_HIPBLASLT=0" --allow-base-mismatch >"$log" 2>&1; then
            bad "5 $(printf '%-7s' "$t") could not record the exact base (log $log)"; continue
        fi
        if ! "$REPO_DIR/scripts/gate-prefill-logits.sh" \
                --ppl "$LLAMA_PPL" --base-dir "$bd" --model "$m" \
                --ctx "$KLD_CTX" --chunks "$KLD_CHUNKS" --ub "$KLD_UB" \
                --pin "ROCBLAS_USE_HIPBLASLT=0" --allow-base-mismatch \
                --max-kld 999 --min-top-p 0 \
                --candidate-env "GGML_CUDA_MMB_I8=1" >>"$log" 2>&1; then
            bad "5 $(printf '%-7s' "$t") the enabled arm crashed or diverged past the ceiling (log $log)"; continue
        fi
        k="$(sed -n 's/.*mean KLD = \([-0-9.]*\).*/\1/p' "$log" | tail -1)"
        p="$(sed -n 's/.*same top p = \([0-9.]*\).*/\1/p' "$log" | tail -1)"
        # census for this model, so the record says WHICH layouts the arm actually served
        env GGML_CUDA_MMB_I8=1 GGML_CUDA_MMB_LOG=1 HIP_VISIBLE_DEVICES="$GPU" ROCBLAS_USE_HIPBLASLT=0 \
            timeout "$TIME_LIMIT" "$LLAMA_CLI" -m "$m" -c 2048 $EXTRA_ARGS -p "$PROMPT_TEXT" -n 4 \
            --seed 42 --temp 0 --no-display-prompt --single-turn -lv 4 >"$KEEPOUT/census-$t.log" 2>&1
        cz="$(census "$KEEPOUT/census-$t.log")"
        printf '  REC   %-7s mean KLD %s / same-top-p %s %%\n' "$t" "${k:-?}" "${p:-?}"
        [ -n "$cz" ] && printf '        %s\n' "$cz"
        awk -v k="${k:-0}" -v c="$COST_CEIL_KLD" 'BEGIN{exit (k>c)?1:0}' \
            && ok "5 $(printf '%-7s' "$t") recorded within the catastrophic ceiling ($COST_CEIL_KLD)" \
            || bad "5 $(printf '%-7s' "$t") mean KLD $k > ceiling $COST_CEIL_KLD"
        if [ -n "$cz" ] && [ "$(cnt gemms "$KEEPOUT/census-$t.log")" = 0 ]; then
            bad "5 $(printf '%-7s' "$t") recorded a KLD but the arm served no GEMM on this file -- vacuous"
        fi
    done
    echo "  NOTE  this is a COST RECORD, not a purity verdict: the arm is opt-in and can never be a default,"
    echo "        and a value that reads near 0.005 / 98.0 % is the ARM's measured cost, not a pass."
fi

# ---------------------------------------------------------------- 6. non-RDNA4 inertness
echo
echo "==> 6. non-RDNA4 (gfx1100 / gfx1150 / gfx1151) inertness"
if [ "$RDNA4" = 1 ]; then
    skip "6 this box IS RDNA4 -- run the gate again on gfx1100/gfx1151 to grade inertness"
else
    if [ "$(text_of "$KEEPOUT/on.log")" = "$D1" ]; then ok "6.1 I8=1 text == default text on a non-RDNA4 box"; else bad "6.1 I8=1 moved the text on a non-RDNA4 box"; fi
    if [ "${G_ON:-1}" = 0 ] && [ "${NONRDNA:-0}" -gt 0 ]; then ok "6.2 census gemms=0 with non_rdna4=$NONRDNA"; else bad "6.2 census did not report the non-RDNA4 decline"; fi
fi

# ---------------------------------------------------------------- 7. multi-GPU tensor split
echo
echo "==> 7. multi-GPU -sm tensor"
NGPU="$(ls /dev/dri/renderD* 2>/dev/null | wc -l)"
[ -n "$ARMS" ] || ARMS="0,2:tensor 0,1,2:tensor"
ANY_ARM=0
for arm in $ARMS; do
    devs="${arm%%:*}"; sm="${arm#*:}"
    need="$(echo "$devs" | tr ',' '\n' | wc -l)"
    if [ "$NGPU" -lt "$need" ]; then skip "7 arm $devs:$sm needs $need GPUs, box reports $NGPU"; continue; fi
    ANY_ARM=1; tag="$(echo "$devs" | tr ',' '_')"
    L="$KEEPOUT/tensor-$tag.log"
    env HIP_VISIBLE_DEVICES="$devs" ROCBLAS_USE_HIPBLASLT=0 timeout "$TIME_LIMIT" \
        "$LLAMA_CLI" -m "$MODEL" -c "$CTX" $EXTRA_ARGS -sm "$sm" -mg 0 -p "$PROMPT_TEXT" -n "$NGEN" \
        --seed 42 --temp 0 --no-display-prompt --single-turn >"$L" 2>&1
    T_OFF="$(text_of "$L")"
    env GGML_CUDA_MMB_I8=1 HIP_VISIBLE_DEVICES="$devs" ROCBLAS_USE_HIPBLASLT=0 timeout "$TIME_LIMIT" \
        "$LLAMA_CLI" -m "$MODEL" -c "$CTX" $EXTRA_ARGS -sm "$sm" -mg 0 -p "$PROMPT_TEXT" -n "$NGEN" \
        --seed 42 --temp 0 --no-display-prompt --single-turn >"$KEEPOUT/tensor-on-$tag.log" 2>&1
    T_ON="$(text_of "$KEEPOUT/tensor-on-$tag.log")"
    if [ -n "$T_OFF" ] && [ "$T_OFF" = "$T_ON" ]; then ok "7.1 $devs -sm $sm: I8=1 text == default (sha=$T_ON)"; else bad "7.1 $devs -sm $sm: I8=1 moved the text ($T_ON vs $T_OFF)"; fi
    if [ "$RDNA4" = 1 ]; then
        env GGML_CUDA_MMB_I8=1 GGML_CUDA_MMB_LOG=1 HIP_VISIBLE_DEVICES="$devs" ROCBLAS_USE_HIPBLASLT=0 \
            timeout "$TIME_LIMIT" "$LLAMA_CLI" -m "$MODEL" -c "$CTX" $EXTRA_ARGS -sm "$sm" -mg 0 \
            -p "$PROMPT_TEXT" -n 4 --seed 42 --temp 0 --no-display-prompt --single-turn -lv 4 \
            >"$KEEPOUT/tensor-census-$tag.log" 2>&1
        nlines="$(grep -c 'MMB_I8_CENSUS' "$KEEPOUT/tensor-census-$tag.log")"
        if [ "${nlines:-0}" -ge "$need" ] && ! grep 'MMB_I8_CENSUS' "$KEEPOUT/tensor-census-$tag.log" | grep -q 'gemms=0 '; then
            ok "7.2 $devs -sm $sm: census on $nlines/$need rank(s), every rank served GEMMs"
        else
            bad "7.2 $devs -sm $sm: census on ${nlines:-0}/$need rank(s), or a rank served nothing"
        fi
    fi
done
[ "$ANY_ARM" = 1 ] || skip "7 no multi-GPU arm could run on this box"

# ---------------------------------------------------------------- faults + summary
if [ "$FAULTS" = 1 ] && [ -x "$REPO_DIR/scripts/check-gpu-faults.sh" ] && [ -n "$GATE_SINCE_TS" ]; then
    echo
    if "$REPO_DIR/scripts/check-gpu-faults.sh" --since "$GATE_SINCE_TS" 2>&1 | tail -3; then
        ok "8 GPU fault scan clean over this gate's window (since $GATE_SINCE_TS)"
    else
        bad "8 GPU faults found in this gate's window"
    fi
fi

echo
echo "==> $PASS passed, $FAIL failed, $SKIP skipped"
if [ "$HARD_FAIL" != 0 ]; then echo "==> FAIL: gate-mmb-i8"; exit 1; fi
echo "==> PASS: gate-mmb-i8"
