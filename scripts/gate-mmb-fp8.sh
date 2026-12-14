#!/usr/bin/env bash
# Cost-record and contract gate for opt-in RDNA4 FP8 E4M3 WMMA dense GEMM & fused SwiGLU
# (block 0006, GGML_CUDA_MMB_FP8=1; contributor PR #488).
#
# WHY THIS EXISTS
#   `GGML_CUDA_MMB_FP8=1` accelerates RDNA4 (gfx1200/gfx1201) dense quantized prefill (Q4_K, Q6_K,
#   Q8_0) via native 16x16x16 FP8 E4M3 WMMA (+23..+37 % on Q6_K/Q8_0/Q4_K_M, +55 % vs MMQ).
#   Because E4M3 weight + activation quantization exceeds the delivery's 0.005 mean-KLD / 98.0 %
#   same-top-p purity limit (~0.0053-0.0076 KLD, ~94.5-95.8 % top-p), the feature MUST remain
#   OFF by default and is governed by a COST-RECORD gate rather than a purity gate:
#     * the default arm (switch unset / =0) must stay bit-identical and silent;
#     * the enabled arm records its measured KLD / same-top-p cost across Q4_K, Q6_K, and Q8_0;
#     * the fused gate+up+SwiGLU lane must reproduce its unfused per-op FP8 chain;
#     * kill-switch order, short-prompt (< 128 tokens) inertness, multi-GPU -sm tensor, and
#       non-RDNA4 (gfx1100/gfx1151) inertness must all hold non-vacuously.
#
# WHAT IT CHECKS
#   1. DEFAULT ARM (HARD)
#      Greedy text on `prompts/prose-rdna-boosts.txt` (NO `-lv`) with `GGML_CUDA_MMB_FP8` unset
#      is run-to-run stable, matches `GGML_CUDA_MMB_FP8=0` (and `BASELINE_CLI` / `EXPECTED_SHA`
#      if provided) byte for byte, and emits NO `MMB_FP8_CENSUS` line under `GGML_CUDA_MMB_LOG=1`.
#   2. MECHANISM & KILL-SWITCH ORDER (HARD, on RDNA4)
#      * `GGML_CUDA_MMB_FP8=1 GGML_CUDA_MMB_LOG=1`: emits `MMB_FP8_CENSUS` with `gemms > 0` and
#        `glu_pairs > 0`.
#      * `GGML_CUDA_MMB_FP8=1 GGML_CUDA_MMB_FP8_GLU=0 GGML_CUDA_MMB_LOG=1`: keeps `dense > 0`,
#        sets `glu=0` and `glu_pairs=0`.
#      * `GGML_CUDA_MMB=0 GGML_CUDA_MMB_FP8=1 GGML_CUDA_MMB_LOG=1`: stops FP8 completely
#        (`mmb=0`, `gemms=0`, `fallback` `mmb_off > 0`) and restores default greedy text.
#   3. COST-RECORD ARM — ALL THREE WEIGHT TYPES (Q4_K, Q6_K, Q8_0)
#      For each present model (`MODEL_Q4K`, `MODEL_Q6K`, `MODEL_Q80`), runs `llama-perplexity
#      --kl-divergence` (default `FP8=0` base vs `GGML_CUDA_MMB_FP8=1`, ctx 512, 10 chunks,
#      `-b 2048 -ub 2048`) and records mean KLD, same-top-p, and per-type `MMB_FP8_CENSUS` counts.
#      Fails only on crash, vacuous `gemms=0` (on RDNA4), or catastrophic KLD > `COST_CEIL_KLD`.
#   4. CHAIN EQUIVALENCE — FUSED GLU vs UN-FUSED FP8 CHAIN (HARD, on RDNA4)
#      Compares `GGML_CUDA_MMB_FP8=1 GGML_CUDA_MMB_FP8_GLU=1` against
#      `GGML_CUDA_MMB_FP8=1 GGML_CUDA_MMB_FP8_GLU=0` via `llama-perplexity --kl-divergence`
#      (mean KLD <= `CHAIN_MAX_KLD`, same top-p >= `CHAIN_MIN_TOPP`) and verifies `glu_pairs > 0`
#      vs `glu_pairs=0`.
#   5. SHORT PROMPT (< 128 TOKENS) INERTNESS (HARD)
#      Prompt below `GGML_CUDA_MMB_FP8_MIN_T` (128) with `GGML_CUDA_MMB_FP8=1 GGML_CUDA_MMB_LOG=1`
#      produces byte-identical greedy text to default AND emits NO `MMB_FP8_CENSUS` line.
#   6. MULTI-GPU `-sm tensor` (2 DEVICES AND 3 DEVICES, HARD when GPUs present)
#      Prefill + decode/verify batch under `-sm tensor` on 2-device and (if present) 3-device arms:
#      default arm matches `GGML_CUDA_MMB_FP8=0`; on RDNA4, `GGML_CUDA_MMB_FP8=1 GGML_CUDA_MMB_LOG=1`
#      reports `MMB_FP8_CENSUS` with `gemms > 0` on every rank.
#   7. OTHER ARCHITECTURES — gfx1100 / gfx1150 / gfx1151 (HARD, on non-RDNA4)
#      When the detected GPU is NOT RDNA4, asserts `GGML_CUDA_MMB_FP8=1` produces byte-identical
#      greedy text to default and emits `gemms=0` (with `non_rdna4 > 0` under `GGML_CUDA_MMB_LOG=1`).
#
# Usage:
#   ./gate-mmb-fp8.sh [--no-faults] [--skip-kld]
# Environment:
#   LLAMA_CLI       llama-cli path          (default: ~/llama.cpp/build-rocm/bin/llama-cli)
#   LLAMA_PPL       llama-perplexity path   (default: sibling llama-perplexity of LLAMA_CLI)
#   BASELINE_CLI    optional pre-patch llama-cli to assert default-arm identity against
#   EXPECTED_SHA    optional 12-hex sha of pre-patch prose output on the default arm
#   MODEL           primary model for text/chain/short/multi-GPU arms
#                   (default: /llm/models/Qwen3.8/27B/Q8_0/Qwen3.8-27B-Q8_0.gguf)
#   MODEL_Q4K       Q4_K model for cost-record arm
#                   (default: /llm/models/Qwen3.8/27B/Q4_K_M/Qwen3.8-27B-Q4_K_M.gguf)
#   MODEL_Q6K       Q6_K model for cost-record arm
#                   (default: /llm/models/Qwen3.8/27B/Q6_K/Qwen3.8-27B-Q6_K.gguf)
#   MODEL_Q80       Q8_0 model for cost-record arm (default: $MODEL)
#   MODEL_Q5K       Q5_K model for cost-record arm
#   MODEL_IQ4NL     IQ4_NL model for cost-record arm
#   MODEL_IQ4XS     IQ4_XS model for cost-record arm
#   (all three are skipped when the file is absent, and the run then SAYS so)
#   GPU             primary HIP_VISIBLE_DEVICES (default: 0)
#   ARMS            multi-GPU arms `<devs>:tensor`, space-separated (default: derived from GPU count)
#   FORCE_ARCH      override arch detection (`rdna4` or `other`, default: auto-detect)
#   RUNS            repeats for default stability check (default: 2)
#   NGEN            generated tokens for text arms (default: 24)
#   CTX             context size for text arms (default: 8192)
#   KLD_CTX         context size for KLD/cost arms (default: 512)
#   KLD_CHUNKS      chunks for KLD/cost arms (default: 10)
#   COST_CEIL_KLD   catastrophic ceiling on recorded E4M3 KLD (default: 0.05)
#   the cost arm covers every weight type the arm serves (Q4_K, Q5_K, Q6_K, Q8_0, IQ4_XS, IQ4_NL) and skips a
#   type whose model file is absent
#
# ENVIRONMENT (recorded numbers are only comparable within it):
#   every arm pins ROCBLAS_USE_HIPBLASLT=0 and HIP_VISIBLE_DEVICES itself, because a fresh-process
#   prefill comparison is otherwise a library lottery (INVARIANTS.md, GREEDY-PURITY.md S44).
#   The cost point is ctx 512 / 10 chunks, the same point the PR #488 review recorded.
#   **The Q4_K_M row is a property of the FILE, not only of the kernel**: a dynamic quant
#   (UD-Q4_K_M) carries Q5_K/IQ4_NL/IQ4_XS layers that mmb_fp8_wtype_ok() declines, so its gain and
#   its cost are both smaller than a pure Q4_K/Q6_K file's.  The cost arm prints the census line for
#   exactly this reason -- read `declined_type=` before comparing two runs.
#   CHAIN_MAX_KLD   max KLD for fused GLU vs unfused FP8 chain (default: 0.0005)
#   CHAIN_MIN_TOPP  min same-top-p (%) for fused GLU vs unfused FP8 chain (default: 99.5)
#   PROMPT_FILE     long prose prompt (default: prompts/prose-rdna-boosts.txt)
#   SHORT_PROMPT    short prompt < 128 tokens (default: short deterministic prose string)
#   EXTRA_ARGS      extra llama-cli args (default: -ngl 99 -fa on -b 2048 -ub 2048)
#   KEEPOUT         log directory (default: mktemp -d)
#   TIME_LIMIT      per-run timeout in seconds (default: 1800)
#   --no-faults     skip check-gpu-faults.sh
#   --skip-kld      skip llama-perplexity cost/chain KLD arms (text + census arms only)
set -uo pipefail

REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
LLAMA_CLI="${LLAMA_CLI:-$HOME/llama.cpp/build-rocm/bin/llama-cli}"
LLAMA_PPL="${LLAMA_PPL:-$(dirname "$LLAMA_CLI")/llama-perplexity}"
BASELINE_CLI="${BASELINE_CLI:-}"
EXPECTED_SHA="${EXPECTED_SHA:-}"

MODEL="${MODEL:-/llm/models/Qwen3.8/27B/Q8_0/Qwen3.8-27B-Q8_0.gguf}"
MODEL_Q4K="${MODEL_Q4K:-/llm/models/Qwen3.8/27B/Q4_K_M/Qwen3.8-27B-UD-Q4_K_M.gguf}"
MODEL_Q6K="${MODEL_Q6K:-/llm/models/Qwen3.8/27B/Q6_K/Qwen3.8-27B-Q6_K.gguf}"
MODEL_Q80="${MODEL_Q80:-$MODEL}"
MODEL_Q5K="${MODEL_Q5K:-/llm/models/Qwen3.8/27B/Q5_K/Qwen3.8-27B-UD-Q5_K_M.gguf}"
MODEL_IQ4NL="${MODEL_IQ4NL:-/llm/models/Qwen3.8/27B/IQ4_NL/Qwen3.8-27B-IQ4_NL.gguf}"
MODEL_IQ4XS="${MODEL_IQ4XS:-/llm/models/phi-4/IQ4_XS/phi-4-IQ4_XS.gguf}"

GPU="${GPU:-0}"
FORCE_ARCH="${FORCE_ARCH:-}"
RUNS="${RUNS:-2}"
NGEN="${NGEN:-24}"
CTX="${CTX:-8192}"
KLD_CTX="${KLD_CTX:-512}"
KLD_CHUNKS="${KLD_CHUNKS:-10}"
COST_CEIL_KLD="${COST_CEIL_KLD:-0.05}"
CHAIN_MAX_KLD="${CHAIN_MAX_KLD:-0.0005}"
CHAIN_MIN_TOPP="${CHAIN_MIN_TOPP:-99.5}"
PROMPT_FILE="${PROMPT_FILE:-$REPO_DIR/prompts/prose-rdna-boosts.txt}"
SHORT_PROMPT="${SHORT_PROMPT:-Explain in two clear sentences why deterministic greedy decoding matters for regression testing.}"
EXTRA_ARGS="${EXTRA_ARGS:--ngl 99 -fa on -b 2048 -ub 2048}"
KEEPOUT="${KEEPOUT:-$(mktemp -d)}"
TIME_LIMIT="${TIME_LIMIT:-1800}"

FAULTS=1
RUN_KLD=1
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
[ -f "$MODEL" ] || { echo "ERROR: no model at $MODEL" >&2; exit 2; }
if [ -f "$PROMPT_FILE" ]; then
    PROMPT_TEXT="$(cat "$PROMPT_FILE")"
else
    echo "ERROR: missing PROMPT_FILE $PROMPT_FILE" >&2; exit 2
fi
mkdir -p "$KEEPOUT"

GATE_SINCE_TS="$(date -d '-1 second' '+%Y-%m-%d %H:%M:%S' 2>/dev/null || true)"
fails=0
skips=0
note() { echo "    $*"; }
fail() { echo "FAIL: $*"; fails=$((fails + 1)); }
skip() { echo "SKIP: $*"; skips=$((skips + 1)); }

# Detect whether GPU $GPU is RDNA4 (gfx1200/gfx1201) or another architecture (gfx1100/gfx1150/gfx1151/...).
detect_arch() {
    if [ -n "$FORCE_ARCH" ]; then
        echo "$FORCE_ARCH"
        return
    fi
    local devinfo=""
    devinfo="$(HIP_VISIBLE_DEVICES="$GPU" "$LLAMA_CLI" --list-devices 2>&1 || true)"
    if echo "$devinfo" | grep -qiE 'gfx120[01]'; then
        echo "rdna4"
        return
    fi
    if command -v rocminfo >/dev/null 2>&1; then
        if rocminfo 2>/dev/null | grep -qiE 'gfx120[01]'; then
            echo "rdna4"
            return
        fi
    fi
    echo "other"
}
ARCH_CLASS="$(detect_arch)"

# Derive multi-GPU tensor arms from the HIP device list unless ARMS is set.  Counting
# /sys/class/drm would count the iGPU (gfx1036 on the primary box), which this build cannot serve:
# an arm that enumerates it aborts at load with `ROCm error: invalid kernel file`, which looks like a
# defect in the change under test and is not one (AGENTS.md, the device-pin rule).
if [ -z "${ARMS:-}" ]; then
    devlist="$(env -u HIP_VISIBLE_DEVICES "$LLAMA_CLI" --list-devices 2>/dev/null || true)"
    case "$ARCH_CLASS" in
        rdna4) n_gpu="$(printf '%s\n' "$devlist" | grep -cE '^  ROCm[0-9]+:.*gfx120[01]')" ;;
        *)     n_gpu=0 ;;   # the multi-GPU arms are the RDNA4 kernel's; another arch only proves inertness
    esac
    n_gpu="${n_gpu:-0}"
    if   [ "$n_gpu" -ge 3 ]; then ARMS="0,2:tensor 0,1,2:tensor"
    elif [ "$n_gpu" -eq 2 ]; then ARMS="0,1:tensor"
    else                          ARMS=""
    fi
    [ "$n_gpu" -lt 3 ] && [ -n "$ARMS" ] && note "only $n_gpu served device(s): the 3-device arm is skipped"
fi

echo "==> MMB FP8 dense GEMM & fused SwiGLU cost-record gate (block 0006, PR #488)"
echo "    cli=$LLAMA_CLI"
echo "    ppl=$LLAMA_PPL (run_kld=$RUN_KLD)"
echo "    model=$MODEL"
echo "    arch=$ARCH_CLASS  gpu=$GPU  multi_arms='${ARMS:-none}'  runs=$RUNS  ngen=$NGEN  ctx=$CTX"
echo "    logs=$KEEPOUT"

run_cli() { # TAG CLI_BIN MODEL_PATH DEVS SPLIT PROMPT_STR VERBOSE ENV...
    local tag="$1" cli="$2" mdl="$3" devs="$4" split="$5" pstr="$6" verbose="$7"; shift 7
    local log="$KEEPOUT/$tag.log"
    local split_args=() verb_args=()
    [ -n "$split" ] && split_args=(-sm "$split")
    [ "$verbose" = 1 ] && verb_args=(-lv 4)
    ( export HIP_VISIBLE_DEVICES="$devs" ROCBLAS_USE_HIPBLASLT=0
      env "$@" timeout "$TIME_LIMIT" "$cli" -m "$mdl" "${split_args[@]}" $EXTRA_ARGS \
          -c "$CTX" -p "$pstr" -n "$NGEN" --seed 42 --temp 0 "${verb_args[@]}" \
          --no-display-prompt --single-turn ) > "$log" 2>&1
    local rc=$?
    local out
    out="$(python3 "$REPO_DIR/scripts/extract-generated.py" "$log" 2>/dev/null || true)"
    [ -n "$out" ] || out="FAILED rc=$rc"
    echo "$out"
}

sha_of()   { echo "$1" | awk '{print $3}' | sed 's/sha=//'; }
chars_of() { echo "$1" | awk '{print $1}'; }
failed()   { case "$1" in FAILED*) return 0 ;; *) return 1 ;; esac; }

census_lines() { grep '^MMB_FP8_CENSUS ' "$1" 2>/dev/null || true; }
census_count() { local n; n="$(grep -c '^MMB_FP8_CENSUS ' "$1" 2>/dev/null || true)"; echo "${n:-0}"; }
census_field() { # LOG FIELD_NAME -> sum across lines
    awk -v k="$2" '/^MMB_FP8_CENSUS / {
        for (i = 1; i <= NF; i++) {
            if (index($i, k "=") == 1) {
                v = substr($i, length(k) + 2)
                sub(/[^0-9].*/, "", v)
                s += v + 0
            }
        }
    } END { print s + 0 }' "$1" 2>/dev/null
}
census_sub() { # LOG SUBKEY (e.g. mmb_off, non_rdna4, q4k) inside fallback(...) or dense(...)
    awk -v k="$2" '/^MMB_FP8_CENSUS / {
        if (match($0, k "=[0-9]+")) {
            v = substr($0, RSTART + length(k) + 1, RLENGTH - length(k) - 1)
            s += v + 0
        }
    } END { print s + 0 }' "$1" 2>/dev/null
}

# Parse mean KLD and same-top-p from llama-perplexity --kl-divergence output.
parse_kld_summary() { # LOG -> prints "<mean_kld> <same_topp>"
    python3 - "$1" << 'PYEOF'
import re, sys
txt = open(sys.argv[1], encoding="utf-8", errors="replace").read()
m_kld = re.search(r"Mean\s+KLD\s*[:=]\s*([-+]?\d+(?:\.\d+)?)", txt, re.I)
if not m_kld:
    # fallback: final summary row of KLD table
    rows = re.findall(r"^\s*\d+\s+\S+\s+\S+\s+([-+]?\d+\.\d+)\s+\S+\s+(\d+\.\d+)\s*%", txt, re.M)
    if rows:
        kld = rows[-1][0]
        topp = rows[-1][1]
        print(f"{kld} {topp}")
        sys.exit(0)
m_top = re.search(r"Same\s+top\s*p\s*[:=]\s*(\d+(?:\.\d+)?)", txt, re.I)
kld = m_kld.group(1) if m_kld else "NA"
topp = m_top.group(1) if m_top else "NA"
print(f"{kld} {topp}")
PYEOF
}

# ----------------------------------------------------------------------------
# 1. Default arm: switch off, prose prompt, NO -lv, bit-identical + no census
# ----------------------------------------------------------------------------
echo
echo "-- 1. default arm (GGML_CUDA_MMB_FP8 unset vs =0, prose prompt, no -lv)"
def_sha=""; def_chars=""
for i in $(seq 1 "$RUNS"); do
    r="$(run_cli "default-r$i" "$LLAMA_CLI" "$MODEL" "$GPU" "" "$PROMPT_TEXT" 0)"
    if failed "$r"; then fail "default repeat $i did not complete ($r)"; continue; fi
    if [ -z "$def_sha" ]; then
        def_sha="$(sha_of "$r")"; def_chars="$(chars_of "$r")"
    elif [ "$(sha_of "$r")" != "$def_sha" ] || [ "$(chars_of "$r")" != "$def_chars" ]; then
        fail "default arm unstable across repeats ($r vs $def_chars chars sha=$def_sha)"
    fi
done
note "default arm: $def_chars chars sha=$def_sha ($RUNS repeats)"

if [ -n "$EXPECTED_SHA" ] && [ "$def_sha" != "$EXPECTED_SHA" ]; then
    fail "default arm sha=$def_sha != EXPECTED_SHA=$EXPECTED_SHA"
fi
if [ -n "$BASELINE_CLI" ] && [ -x "$BASELINE_CLI" ]; then
    rb="$(run_cli "baseline-prepatch" "$BASELINE_CLI" "$MODEL" "$GPU" "" "$PROMPT_TEXT" 0)"
    if failed "$rb"; then
        fail "BASELINE_CLI did not complete ($rb)"
    elif [ "$(sha_of "$rb")" != "$def_sha" ] || [ "$(chars_of "$rb")" != "$def_chars" ]; then
        fail "default arm ($def_chars/$def_sha) differs from pre-patch BASELINE_CLI ($rb)"
    else
        note "matches pre-patch BASELINE_CLI byte for byte ($def_sha)"
    fi
fi

# Explicit GGML_CUDA_MMB_FP8=0 must match default AND (a separate MMB_LOG=1 run) print NO MMB_FP8_CENSUS.
# Two runs, two questions: the default Q8_0 path emits its own raw MMB_Q80_CENSUS line at teardown under
# MMB_LOG=1, and a raw diagnostic line inside a hashed text run would pollute the extracted text (AGENTS.md
# Verify: hash with no -lv/census, then repeat for the numbers).
r0_txt="$(run_cli "fp8-off-txt" "$LLAMA_CLI" "$MODEL" "$GPU" "" "$PROMPT_TEXT" 0 GGML_CUDA_MMB_FP8=0)"
r0="$(run_cli "fp8-off-log" "$LLAMA_CLI" "$MODEL" "$GPU" "" "$PROMPT_TEXT" 0 GGML_CUDA_MMB_FP8=0 GGML_CUDA_MMB_LOG=1)"
if failed "$r0_txt"; then
    fail "GGML_CUDA_MMB_FP8=0 arm did not complete ($r0_txt)"
elif [ "$(sha_of "$r0_txt")" != "$def_sha" ]; then
    fail "GGML_CUDA_MMB_FP8=0 sha=$(sha_of "$r0_txt") != default sha=$def_sha"
elif failed "$r0"; then
    fail "GGML_CUDA_MMB_FP8=0 MMB_LOG=1 arm did not complete ($r0)"
elif [ "$(census_count "$KEEPOUT/fp8-off-log.log")" != "0" ]; then
    fail "GGML_CUDA_MMB_FP8=0 emitted MMB_FP8_CENSUS (must restore old census)"
else
    note "GGML_CUDA_MMB_FP8=0: matches default ($def_sha), 0 MMB_FP8_CENSUS lines"
fi

# ----------------------------------------------------------------------------
# 2. Mechanism & kill-switch order (RDNA4 vs non-RDNA4)
# ----------------------------------------------------------------------------
echo
echo "-- 2. mechanism & kill-switch order (arch=$ARCH_CLASS)"
r_on="$(run_cli "fp8-on-log" "$LLAMA_CLI" "$MODEL" "$GPU" "" "$PROMPT_TEXT" 0 GGML_CUDA_MMB_FP8=1 GGML_CUDA_MMB_LOG=1)"
if failed "$r_on"; then
    fail "GGML_CUDA_MMB_FP8=1 arm did not complete ($r_on)"
else
    c_lines="$(census_lines "$KEEPOUT/fp8-on-log.log")"
    gemms_on="$(census_field "$KEEPOUT/fp8-on-log.log" gemms)"
    glu_on="$(census_field "$KEEPOUT/fp8-on-log.log" glu_pairs)"
    note "FP8=1 census: ${c_lines:-<none>}"
    if [ "$ARCH_CLASS" = "rdna4" ]; then
        [ "$gemms_on" -gt 0 ] || fail "RDNA4 GGML_CUDA_MMB_FP8=1 reported gemms=0 (vacuous arm)"
        [ "$glu_on" -gt 0 ]   || fail "RDNA4 GGML_CUDA_MMB_FP8=1 reported glu_pairs=0 (default GLU=1 did not fire)"
        # DECODE IS UNTOUCHED, and `short_t` is the only non-vacuity evidence for it: the arm's own
        # min_t rule must decline the token-at-a-time GEMMs, so a run with a decode tail must count them.
        st_on="$(census_sub "$KEEPOUT/fp8-on-log.log" short_t)"
        [ "$st_on" -gt 0 ] || fail "RDNA4 GGML_CUDA_MMB_FP8=1 reported short_t=0: the decode/verify band was not declined, so decode is not provably untouched"
        note "decode/verify band declined (short_t=$st_on), so decode stays on the pre-existing kernels"
        # THE OTHER DIRECTION IS OWED HERE.  This box is RDNA4, so the gfx1100/gfx1151 inertness arm
        # cannot run on it; the delivery validates those devices, so the arm is recorded owed rather
        # than passed by absence.
        note "OWED: non-RDNA4 (gfx1100/gfx1151) inertness is NOT run on an RDNA4 box -- run this gate there with LLAMA_CLI pointing at a build of the same tree"

        # GGML_CUDA_MMB_FP8_GLU=0 keeps dense GEMM and stops only the fused lane
        r_noglu="$(run_cli "fp8-noglu-log" "$LLAMA_CLI" "$MODEL" "$GPU" "" "$PROMPT_TEXT" 0 \
            GGML_CUDA_MMB_FP8=1 GGML_CUDA_MMB_FP8_GLU=0 GGML_CUDA_MMB_LOG=1)"
        if failed "$r_noglu"; then
            fail "GGML_CUDA_MMB_FP8_GLU=0 arm did not complete ($r_noglu)"
        else
            dense_ng="$(census_field "$KEEPOUT/fp8-noglu-log.log" dense)"
            glu_ng="$(census_field "$KEEPOUT/fp8-noglu-log.log" glu_pairs)"
            note "FP8=1 GLU=0 census: $(census_lines "$KEEPOUT/fp8-noglu-log.log")"
            [ "$dense_ng" -gt 0 ] || fail "GGML_CUDA_MMB_FP8_GLU=0 reported dense=0"
            [ "$glu_ng" -eq 0 ]   || fail "GGML_CUDA_MMB_FP8_GLU=0 still launched glu_pairs=$glu_ng"
        fi

        # GGML_CUDA_MMB=0 must stop the FP8 path as well
        r_mmboff="$(run_cli "fp8-mmboff-log" "$LLAMA_CLI" "$MODEL" "$GPU" "" "$PROMPT_TEXT" 0 \
            GGML_CUDA_MMB=0 GGML_CUDA_MMB_FP8=1 GGML_CUDA_MMB_LOG=1)"
        if failed "$r_mmboff"; then
            fail "GGML_CUDA_MMB=0 GGML_CUDA_MMB_FP8=1 did not complete ($r_mmboff)"
        else
            gemms_mo="$(census_field "$KEEPOUT/fp8-mmboff-log.log" gemms)"
            fb_mo="$(census_sub "$KEEPOUT/fp8-mmboff-log.log" mmb_off)"
            note "MMB=0 FP8=1 census: $(census_lines "$KEEPOUT/fp8-mmboff-log.log")"
            [ "$gemms_mo" -eq 0 ] || fail "GGML_CUDA_MMB=0 failed to disable FP8 (gemms=$gemms_mo)"
            [ "$fb_mo" -gt 0 ]    || fail "GGML_CUDA_MMB=0 did not report fallback mmb_off > 0"
        fi
    else
        # Non-RDNA4 (gfx1100 / gfx1150 / gfx1151): switch must do nothing
        fb_arch="$(census_sub "$KEEPOUT/fp8-on-log.log" non_rdna4)"
        [ "$gemms_on" -eq 0 ] || fail "non-RDNA4 ($ARCH_CLASS) launched FP8 gemms=$gemms_on (must be 0)"
        [ "$(sha_of "$r_on")" = "$def_sha" ] || fail "non-RDNA4 ($ARCH_CLASS) FP8=1 text ($(sha_of "$r_on")) != default ($def_sha)"
        # `non_rdna4=0` here is EXPECTED and not a gap: on gfx1151/gfx1100 the delivery's pre-existing MMB
        # tile already serves these GEMMs (MMB is on by default there), so ggml_cuda_mul_mat never reaches
        # the FP8 decline path that would count it.  The claim being graded is inertness, and it holds
        # whether the count is 0 or not.
        note "non-RDNA4 ($ARCH_CLASS): inert, text identical ($def_sha), gemms=0, non_rdna4_fallbacks=$fb_arch"
    fi
fi

# ----------------------------------------------------------------------------
# 3. Short prompt (< 128 tokens): inert, identical text, NO census line
# ----------------------------------------------------------------------------
echo
echo "-- 3. short prompt (< 128 tokens): inert, identical text, NO census line"
rs_def="$(run_cli "short-def" "$LLAMA_CLI" "$MODEL" "$GPU" "" "$SHORT_PROMPT" 0)"
rs_fp8="$(run_cli "short-fp8" "$LLAMA_CLI" "$MODEL" "$GPU" "" "$SHORT_PROMPT" 0 GGML_CUDA_MMB_FP8=1 GGML_CUDA_MMB_LOG=1)"
if failed "$rs_def" || failed "$rs_fp8"; then
    fail "short-prompt arm did not complete (def='$rs_def' fp8='$rs_fp8')"
elif [ "$(sha_of "$rs_def")" != "$(sha_of "$rs_fp8")" ]; then
    fail "short prompt (<128 tokens) moved text: def=$rs_def vs fp8=$rs_fp8"
elif [ "$(census_count "$KEEPOUT/short-fp8.log")" != "0" ]; then
    fail "short prompt (<128 tokens) emitted MMB_FP8_CENSUS (must be silent): $(census_lines "$KEEPOUT/short-fp8.log")"
else
    note "short prompt: identical text ($(sha_of "$rs_def")), 0 MMB_FP8_CENSUS lines"
fi

# ----------------------------------------------------------------------------
# 4. Cost-record arm (Q4_K, Q6_K, Q8_0) + Chain equivalence (GLU=1 vs GLU=0)
# ----------------------------------------------------------------------------
if [ "$RUN_KLD" -eq 1 ] && [ "$ARCH_CLASS" = "rdna4" ]; then
    echo
    echo "-- 4. cost-record arm (Q4_K, Q6_K, Q8_0) & chain equivalence (GLU=1 vs GLU=0)"
    if [ ! -x "$LLAMA_PPL" ]; then
        skip "llama-perplexity not found at $LLAMA_PPL -- skipping KLD cost & chain arms"
    else
        # 4a. Cost-record across all 3 weight types
        tested_types=0
        for pair in "q4k:$MODEL_Q4K" "q5k:$MODEL_Q5K" "q6k:$MODEL_Q6K" "q80:$MODEL_Q80" \
                    "iq4xs:$MODEL_IQ4XS" "iq4nl:$MODEL_IQ4NL"; do
            wtag="${pair%%:*}"
            wmdl="${pair#*:}"
            if [ ! -f "$wmdl" ]; then
                note "[$wtag] model not present ($wmdl) -- skipped"
                continue
            fi
            tested_types=$((tested_types + 1))
            base_kld="$KEEPOUT/cost-$wtag-base.kld"
            rm -f "$base_kld"
            ( export HIP_VISIBLE_DEVICES="$GPU" ROCBLAS_USE_HIPBLASLT=0
              timeout "$TIME_LIMIT" "$LLAMA_PPL" -m "$wmdl" -f "$PROMPT_FILE" \
                  -c "$KLD_CTX" --chunks "$KLD_CHUNKS" -b 2048 -ub 2048 -ngl 99 -fa on \
                  --kl-divergence-base "$base_kld" ) > "$KEEPOUT/cost-$wtag-base.log" 2>&1
            if [ $? -ne 0 ] || [ ! -f "$base_kld" ]; then
                fail "cost arm [$wtag]: base recording failed"
                continue
            fi
            ( export HIP_VISIBLE_DEVICES="$GPU" ROCBLAS_USE_HIPBLASLT=0
              GGML_CUDA_MMB_FP8=1 GGML_CUDA_MMB_LOG=1 \
              timeout "$TIME_LIMIT" "$LLAMA_PPL" -m "$wmdl" -f "$PROMPT_FILE" \
                  -c "$KLD_CTX" --chunks "$KLD_CHUNKS" -b 2048 -ub 2048 -ngl 99 -fa on \
                  --kl-divergence --kl-divergence-base "$base_kld" ) > "$KEEPOUT/cost-$wtag-fp8.log" 2>&1
            rc_k=$?
            rm -f "$base_kld"
            if [ "$rc_k" -ne 0 ]; then
                fail "cost arm [$wtag]: FP8 KLD run failed (rc=$rc_k)"
                continue
            fi
            g_k="$(census_field "$KEEPOUT/cost-$wtag-fp8.log" gemms)"
            g_ty="$(census_sub "$KEEPOUT/cost-$wtag-fp8.log" "$wtag")"
            read -r mean_kld same_topp <<< "$(parse_kld_summary "$KEEPOUT/cost-$wtag-fp8.log")"
            note "[$wtag] COST RECORD: mean_KLD=$mean_kld  same_top_p=${same_topp}%  $(census_lines "$KEEPOUT/cost-$wtag-fp8.log")"
            if [ "$g_k" -le 0 ]; then
                fail "cost arm [$wtag]: gemms=0 on RDNA4 (vacuous)"
            elif [ "$g_ty" -le 0 ]; then
                # the file was found but this TYPE never reached the kernel: a mixed quant whose layers are
                # other types, so the row would grade something else.  Say it rather than record it as this type.
                note "cost arm [$wtag]: no $wtag launches in the census (the file is a mixed quant) -- row recorded as informational only"
            elif [ "$mean_kld" = "NA" ]; then
                fail "cost arm [$wtag]: could not parse Mean KLD from log"
            elif ! python3 -c "import sys; sys.exit(0 if float('$mean_kld') <= float('$COST_CEIL_KLD') else 1)"; then
                fail "cost arm [$wtag]: mean KLD $mean_kld exceeded catastrophic ceiling $COST_CEIL_KLD"
            fi
        done
        [ "$tested_types" -gt 0 ] || skip "no cost-record models found (MODEL_Q4K/MODEL_Q6K/MODEL_Q80)"

        # 4b. Chain equivalence: fused GLU=1 vs unfused GLU=0 on primary MODEL
        chain_base="$KEEPOUT/chain-glu0.kld"
        rm -f "$chain_base"
        ( export HIP_VISIBLE_DEVICES="$GPU" ROCBLAS_USE_HIPBLASLT=0
          GGML_CUDA_MMB_FP8=1 GGML_CUDA_MMB_FP8_GLU=0 GGML_CUDA_MMB_LOG=1 \
          timeout "$TIME_LIMIT" "$LLAMA_PPL" -m "$MODEL" -f "$PROMPT_FILE" \
              -c "$KLD_CTX" --chunks "$KLD_CHUNKS" -b 2048 -ub 2048 -ngl 99 -fa on \
              --kl-divergence-base "$chain_base" ) > "$KEEPOUT/chain-glu0.log" 2>&1
        rc0=$?
        if [ "$rc0" -ne 0 ] || [ ! -f "$chain_base" ]; then
            fail "chain equivalence: GLU=0 base failed (rc=$rc0)"
        else
            ( export HIP_VISIBLE_DEVICES="$GPU" ROCBLAS_USE_HIPBLASLT=0
              GGML_CUDA_MMB_FP8=1 GGML_CUDA_MMB_FP8_GLU=1 GGML_CUDA_MMB_LOG=1 \
              timeout "$TIME_LIMIT" "$LLAMA_PPL" -m "$MODEL" -f "$PROMPT_FILE" \
                  -c "$KLD_CTX" --chunks "$KLD_CHUNKS" -b 2048 -ub 2048 -ngl 99 -fa on \
                  --kl-divergence --kl-divergence-base "$chain_base" ) > "$KEEPOUT/chain-glu1.log" 2>&1
            rc1=$?
            rm -f "$chain_base"
            if [ "$rc1" -ne 0 ]; then
                fail "chain equivalence: GLU=1 comparison failed (rc=$rc1)"
            else
                glu0_p="$(census_field "$KEEPOUT/chain-glu0.log" glu_pairs)"
                glu1_p="$(census_field "$KEEPOUT/chain-glu1.log" glu_pairs)"
                read -r c_kld c_topp <<< "$(parse_kld_summary "$KEEPOUT/chain-glu1.log")"
                note "chain equivalence (GLU=1 vs GLU=0): mean_KLD=$c_kld same_top_p=${c_topp}% glu_pairs=$glu1_p vs $glu0_p"
                [ "$glu0_p" -eq 0 ] || fail "chain equivalence: GLU=0 launched glu_pairs=$glu0_p"
                [ "$glu1_p" -gt 0 ] || fail "chain equivalence: GLU=1 launched glu_pairs=0"
                if [ "$c_kld" = "NA" ] || [ "$c_topp" = "NA" ]; then
                    fail "chain equivalence: could not parse KLD/top-p"
                elif ! python3 -c "import sys; sys.exit(0 if float('$c_kld') <= float('$CHAIN_MAX_KLD') and float('$c_topp') >= float('$CHAIN_MIN_TOPP') else 1)"; then
                    fail "chain equivalence out of tolerance: mean_KLD=$c_kld (max $CHAIN_MAX_KLD), same_top_p=$c_topp% (min $CHAIN_MIN_TOPP%)"
                fi
            fi
        fi
    fi
elif [ "$RUN_KLD" -eq 1 ]; then
    note "non-RDNA4 ($ARCH_CLASS): skipping RDNA4 cost-record & chain-equivalence KLD arms"
fi

# ----------------------------------------------------------------------------
# 5. Multi-GPU -sm tensor arms (2 devices and 3 devices when present)
# ----------------------------------------------------------------------------
if [ -n "$ARMS" ]; then
    echo
    echo "-- 5. multi-GPU -sm tensor arms ($ARMS)"
    for arm in $ARMS; do
        devs="${arm%%:*}"; split="${arm##*:}"
        atag="$(echo "${devs}_${split}" | tr ',' '_')"
        n_ranks="$(echo "$devs" | awk -F',' '{print NF}')"
        r_mdef="$(run_cli "mg-$atag-def" "$LLAMA_CLI" "$MODEL" "$devs" "$split" "$PROMPT_TEXT" 0)"
        r_moff="$(run_cli "mg-$atag-off" "$LLAMA_CLI" "$MODEL" "$devs" "$split" "$PROMPT_TEXT" 0 GGML_CUDA_MMB_FP8=0)"
        r_mon="$(run_cli  "mg-$atag-on"  "$LLAMA_CLI" "$MODEL" "$devs" "$split" "$PROMPT_TEXT" 0 GGML_CUDA_MMB_FP8=1 GGML_CUDA_MMB_LOG=1)"
        if failed "$r_mdef" || failed "$r_moff" || failed "$r_mon"; then
            fail "multi-GPU $arm failed to complete (def='$r_mdef' off='$r_moff' on='$r_mon')"
            continue
        fi
        if [ "$(sha_of "$r_mdef")" != "$(sha_of "$r_moff")" ]; then
            fail "multi-GPU $arm default ($(sha_of "$r_mdef")) != FP8=0 ($(sha_of "$r_moff"))"
        fi
        if [ "$ARCH_CLASS" = "rdna4" ]; then
            n_cen="$(census_count "$KEEPOUT/mg-$atag-on.log")"
            g_tot="$(census_field "$KEEPOUT/mg-$atag-on.log" gemms)"
            note "multi-GPU $arm: def=$(sha_of "$r_mdef") fp8=$(sha_of "$r_mon") ranks_logged=$n_cen/$n_ranks total_gemms=$g_tot"
            [ "$n_cen" -ge "$n_ranks" ] || fail "multi-GPU $arm logged $n_cen/$n_ranks MMB_FP8_CENSUS lines"
            [ "$g_tot" -gt 0 ]          || fail "multi-GPU $arm reported total gemms=0 on RDNA4"
        else
            g_tot="$(census_field "$KEEPOUT/mg-$atag-on.log" gemms)"
            [ "$g_tot" -eq 0 ] || fail "multi-GPU $arm on non-RDNA4 launched gemms=$g_tot"
            [ "$(sha_of "$r_mon")" = "$(sha_of "$r_mdef")" ] || fail "multi-GPU $arm on non-RDNA4 moved text"
            note "multi-GPU $arm (non-RDNA4): inert, identical text ($(sha_of "$r_mdef")), gemms=0"
        fi
    done
fi

# ----------------------------------------------------------------------------
# 6. GPU faults check
# ----------------------------------------------------------------------------
if [ "$FAULTS" -eq 1 ] && [ -x "$REPO_DIR/scripts/check-gpu-faults.sh" ]; then
    echo
    echo "==> GPU faults"
    since_args=()
    [ -n "$GATE_SINCE_TS" ] && since_args=(--since "$GATE_SINCE_TS")
    log_args=()
    for f in "$KEEPOUT"/*.log; do [ -f "$f" ] && log_args+=(--log "$f"); done
    if out="$("$REPO_DIR/scripts/check-gpu-faults.sh" "${since_args[@]}" "${log_args[@]}" 2>&1)"; then
        echo "    PASS: no GPU fault in kernel journal or arm logs"
    else
        echo "    FAIL: GPU fault recorded:"; echo "$out" | sed 's/^/      /'
        fails=$((fails + 1))
    fi
fi

echo
if [ "$fails" -ne 0 ]; then
    echo "FAIL: $fails check(s) failed (see $KEEPOUT)"
    exit 1
fi
if [ "$skips" -ne 0 ]; then
    echo "SKIP: $skips arm(s) skipped (see $KEEPOUT)"
    exit 2
fi
echo "PASS: default arm bit-identical, cost recorded, chain equivalent, kill-switches & inertness verified (see $KEEPOUT)"
exit 0
