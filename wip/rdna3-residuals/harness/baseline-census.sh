#!/usr/bin/env bash
# rdna3-residuals — record a model pack's text anchor, mechanism census and a
# short llama-bench baseline on one box (R7b).
#
# Not part of the delivery and not applied by any release; this is a
# campaign-side harness so a later session does not re-anchor ad hoc.
#
# Usage:
#   baseline-census.sh --name NAME --model FILE [--extra "ARGS"] [--out FILE]
#
# Environment:
#   LLAMA_CLI     default ~/llama.cpp/build-rocm/bin/llama-cli
#   LLAMA_BENCH   default ~/llama.cpp/build-rocm/bin/llama-bench
#   GPU           HIP_VISIBLE_DEVICES for the arms (default 0)
#   BENCH_R       llama-bench repetitions (default 2; never run benchmarks in parallel)
#
# Pins always applied to every arm: ROCBLAS_USE_HIPBLASLT=0, MOE_EXPERT_HEATMAP=load
# (a fresh-process comparison needs both; GREEDY-PURITY §44/§89).
set -uo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_DIR="$(cd "$SCRIPT_DIR/../../.." && pwd)"
LLAMA_CLI="${LLAMA_CLI:-$HOME/llama.cpp/build-rocm/bin/llama-cli}"
LLAMA_BENCH="${LLAMA_BENCH:-$HOME/llama.cpp/build-rocm/bin/llama-bench}"
GPU="${GPU:-0}"
BENCH_R="${BENCH_R:-2}"

NAME="" MODEL="" EXTRA="" OUT=""
while [ $# -gt 0 ]; do
    case "$1" in
        --name)  NAME="$2"; shift 2 ;;
        --model) MODEL="$2"; shift 2 ;;
        --extra) EXTRA="$2"; shift 2 ;;
        --out)   OUT="$2"; shift 2 ;;
        -h|--help) sed -n '2,/^set -uo/p' "$0" | sed 's/^# \{0,1\}//; /^set -uo/d'; exit 0 ;;
        *) echo "unknown argument: $1" >&2; exit 2 ;;
    esac
done
[ -n "$NAME" ] && [ -n "$MODEL" ] || { echo "usage: $0 --name NAME --model FILE [--extra ARGS] [--out FILE]" >&2; exit 2; }
[ -f "$MODEL" ] || { echo "ERROR: model not found: $MODEL" >&2; exit 2; }
[ -x "$LLAMA_CLI" ] || { echo "ERROR: llama-cli not executable: $LLAMA_CLI" >&2; exit 2; }
command -v python3 >/dev/null || { echo "ERROR: python3 required" >&2; exit 2; }

TMP="$(mktemp -d)"
trap 'rm -rf "$TMP"' EXIT
PROMPT_FILE="$REPO_DIR/prompts/prose-rdna-boosts.txt"
PROMPT_SHA="$(sha256sum "$PROMPT_FILE" | awk '{print $1}')"
PROMPT_BYTES="$(stat -c %s "$PROMPT_FILE")"

# arch / served device table (unpinned: the r401 filter drops an unserved device)
ARCH="$(env -u HIP_VISIBLE_DEVICES -u ROCR_VISIBLE_DEVICES "$LLAMA_CLI" --list-devices 2>/dev/null | grep -o 'gfx[0-9]*' | head -1)"
DEVCOUNT="$(env -u HIP_VISIBLE_DEVICES -u ROCR_VISIBLE_DEVICES "$LLAMA_CLI" --list-devices 2>/dev/null | grep -cE '^[[:space:]]*ROCm[0-9]+:')"
REL_VER="$(python3 -c 'import json;print(json.load(open("'"$REPO_DIR"'/release.json"))["release"])' 2>/dev/null || echo unknown)"
REL_TREE="$(python3 -c 'import json;print(json.load(open("'"$REPO_DIR"'/release.json"))["tree"])' 2>/dev/null || echo unknown)"
MODEL_SIZE="$(stat -Lc %s "$MODEL")"

COMMON=(-m "$MODEL" -ngl 99 -fa on -ctk q8_0 -ctv q8_0 -b 2048 -ub 512)
# shellcheck disable=SC2086
run_cli() { # $1 = log, rest = args
    local log="$1"; shift
    env HIP_VISIBLE_DEVICES="$GPU" ROCBLAS_USE_HIPBLASLT=0 MOE_EXPERT_HEATMAP=load \
        timeout 1800 "$LLAMA_CLI" "${COMMON[@]}" $EXTRA "$@" > "$log" 2>&1
}

BLOCK_START=$(wc -l < /dev/null)

# 1. text anchor (no -lv; extract-generated.py needs the clean stream)
run_cli "$TMP/text.log" -c 8192 -f "$PROMPT_FILE" -n 16 --seed 42 --temp 0 --no-display-prompt --single-turn
TEXT_RC=$?
TEXT="$(python3 "$REPO_DIR/scripts/extract-generated.py" "$TMP/text.log" 2>/dev/null)"
BUILD="$(sed -n 's/^build *: *//p' "$TMP/text.log" | head -1)"

# 2. mechanism census (-lv 4; GGML_CUDA_MMB_LOG carries the MMB censuses, CONV_DEBUG the conv folds, Q4KW_CENSUS the
#    Q4KW shape classes; the -lv 4 threshold is what makes llama/ggml INFO visible)
env HIP_VISIBLE_DEVICES="$GPU" ROCBLAS_USE_HIPBLASLT=0 MOE_EXPERT_HEATMAP=load \
    GGML_CUDA_MMB_LOG=1 GGML_CUDA_CONV_DEBUG=1 GGML_CUDA_Q4KW_CENSUS=1 \
    timeout 1800 "$LLAMA_CLI" "${COMMON[@]}" $EXTRA -c 512 -b 512 -ub 512 \
    -p "The capital of France is" -n 4 --seed 42 --temp 0 \
    --no-display-prompt --single-turn -lv 4 > "$TMP/census.log" 2>&1
CENSUS_RC=$?

# 3. short llama-bench baseline (exclusive; never beside another benchmark)
if [ -x "$LLAMA_BENCH" ]; then
    env HIP_VISIBLE_DEVICES="$GPU" ROCBLAS_USE_HIPBLASLT=0 MOE_EXPERT_HEATMAP=load \
        timeout 1800 "$LLAMA_BENCH" "${COMMON[@]}" $EXTRA -p 512 -n 64 -r "$BENCH_R" \
        > "$TMP/bench.log" 2>&1
    BENCH_RC=$?
else
    BENCH_RC=127
fi

{
    echo "## $NAME"
    echo "- box: $(hostname)  arch: ${ARCH:-unknown}  served_devices: ${DEVCOUNT:-?}"
    echo "- build: ${BUILD:-unknown}  release: $REL_VER  tree: $REL_TREE"
    echo "- model: $MODEL  size: $MODEL_SIZE bytes"
    echo "- prompt: prompts/prose-rdna-boosts.txt  bytes: $PROMPT_BYTES  sha256: $PROMPT_SHA"
    echo "- pins: HIP_VISIBLE_DEVICES=$GPU ROCBLAS_USE_HIPBLASLT=0 MOE_EXPERT_HEATMAP=load  extra: '${EXTRA:-<none>}'"
    echo "- text: rc=$TEXT_RC  ${TEXT:-<no output>}"
    echo "- census: rc=$CENSUS_RC"
    grep -E "MMB_CFG |MMB_ROUTED_EXACT_CENSUS |PLE_CONV_DIRECT |GDN_CONV_DIRECT |hc up: |hc_gate_mix: |Q4KW CENSUS |qsa3 |derived_vis|qsa_indexer|lightning_indexer|LIGHTNING_INDEXER|INDEXER|router |NEMOCHONK_STEP6|GGML_CUDA_MMB_ROUTED" "$TMP/census.log" 2>/dev/null \
        | tr -d '\r' | sed 's/^[^A-Za-z]*/[&]/' | sed 's/^\[[^]]*\]//' | sed 's/^/    /' | sort -u | head -40
    echo "- bench: rc=$BENCH_RC"
    if [ "$BENCH_RC" -eq 0 ]; then
        grep -E "pp512|tg64" "$TMP/bench.log" | sed 's/^/    /'
    fi
} > "$TMP/out.md"
if [ -n "$OUT" ]; then
    mkdir -p "$(dirname "$OUT")"
    cat "$TMP/out.md" >> "$OUT"
else
    cat "$TMP/out.md"
fi
