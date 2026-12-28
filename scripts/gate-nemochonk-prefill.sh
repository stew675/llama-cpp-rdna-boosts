#!/usr/bin/env bash
# NemoChonk prefill: -sm tensor attention/indexer split, derived-mask prefill, top-k filter,
# Q8_0 WMMA prefill indexer and sparse tile 8-head threshold (gate 93, r684, contributor PR #682).
#
# WHY THIS EXISTS
#   PR #682 (seven patches) adapts NemoChonk prefill for long contexts: the top-k filter (0001), no packed
#   kq mask in prefill + per-token indexer scoring on a tensor split (0002/0006), the shared-memory bitmap
#   sparse-list build (0003), the Q8_0 sparse-tile 8-head threshold (0004), the query-head tensor-split
#   attention (0005), and the Q8_0 WMMA indexer in prefill (0007).  All of it is default ON with kill
#   switches, and the exact (bit-identical) mechanisms are 0001, 0002/0006 and 0003; 0004, 0005 and 0007 are
#   kernel-family switches.  The censuses are the only oracle that the tensor split and the derived-mask
#   prefill indexer really ran; the KLD points pin the arithmetic (tight for exact, default limits with a
#   same-kernel ubatch control for family switches).
#
# WHAT IT CHECKS  (every criterion HARD; 0 = PASS)
#   Censuses (`LLAMA_NC_TP_CENSUS=1 -lv 4`, Nano UD-Q4_K_XL, pinned `MOE_EXPERT_HEATMAP=load
#   ROCBLAS_USE_HIPBLASLT=0`, `-ncmoe 40 -lme mirror`, a >= 64-token prompt):
#     * 2 GPUs `-sm tensor` default:
#         `NemoChonk tensor-split attention: nc_attn_split=1 tp_attn=1`
#         `NemoChonk indexer prefill: derived=1 tokens=<T> devs=2 split=1 ...` with T >= 64
#     * 2 GPUs `-sm tensor` `LLAMA_NC_TP_ATTN=0`:
#         `NemoChonk tensor-split attention: nc_attn_split=0 tp_attn=0`
#     * 2 GPUs `-sm tensor` `LLAMA_NC_TP_INDEXER=0`:
#         `NemoChonk indexer prefill: derived=1 tokens=<T> devs=1 split=0 ...`
#     * 1 GPU default: `NemoChonk indexer prefill: derived=1 tokens=<T> devs=1 split=0 ...`
#     * absence: `LLAMA_NEMOCHONK_DERIVED_MASK=0` prints NO `NemoChonk indexer prefill:` line, and
#       `GGML_CUDA_LIGHTNING_INDEXER4_Q8=0` prints NO `NemoChonk indexer prefill:` line (the filtered
#       path is taken instead of the derived dense-parts path).
#   KLD points (bases under `~/.cache/rdna-boosts/gates/pr682/`; recorded on the final tree against the
#   switch arm in the base meta; re-recorded automatically only if a base file is missing):
#     * 0001 top-k filter, exact: ctx 16384, chunks 1, ub 1024, 1 GPU, q8_0, vs `GGML_CUDA_TOP_K_FILTER=0`:
#       tight limits mean KLD <= 0.000001, same-top-p >= 99.99 %.
#     * 0002/0006 derived kq mask + per-device indexer token slices, exact: ctx 8192, chunks 1, 2 GPUs
#       `-sm tensor`, F16 KV, vs `LLAMA_NEMOCHONK_DERIVED_MASK=0`: tight limits; plus the ctx 2048
#       point vs `LLAMA_NEMOCHONK_DERIVED_MASK=0` and vs `LLAMA_NC_TP_INDEXER=0`: tight limits.
#     * 0007 Q8_0 prefill WMMA indexer, family-switch: ctx 8192, chunks 1, ub 1024 / control ub 512,
#       1 GPU, q8_0, vs `GGML_CUDA_LIGHTNING_INDEXER4_Q8=0`; default limits (0.005 / 98.0 %).
#     * 0005 query-head tensor-split attention, family-switch: ctx 8192, chunks 1, ub 1024 / control
#       ub 512, 2 GPUs `-sm tensor`, q8_0, vs `LLAMA_NC_TP_ATTN=0`; default limits.
#     * 0004 sparse tile 8-head threshold on RDNA4 Q8_0, family-switch: ctx 3072, chunks 1, ub 8 /
#       control ub 4, 2 GPUs `-sm tensor`, q8_0, vs `GGML_CUDA_FA_TILE_Q8_SPARSE=0`; default limits.
#   * no abort/assert/signal in any arm; GPU journal clean over the gate window (`--no-faults` skips).
#
# Usage: ./scripts/gate-nemochonk-prefill.sh [--no-faults] [--no-kld]
# Env:   LLAMA_CLI, LLAMA_PPL, MODEL, PROMPT_MED, GPU1, GPU2, KLD_BASE_DIR, TIMEOUT, KLD_TIMEOUT
# Exit:  0 = PASS, 1 = FAIL, 2 = prerequisite error.
set -uo pipefail
REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
BUILD_DIR="${BUILD_DIR:-$HOME/llama.cpp/build-rocm}"
LLAMA_CLI="${LLAMA_CLI:-$BUILD_DIR/bin/llama-cli}"
LLAMA_PPL="${LLAMA_PPL:-$BUILD_DIR/bin/llama-perplexity}"
MODEL="${MODEL:-/llm/models/NemoChonk/Nano-95B-A7B-Preview/UD-Q4_K_XL/NemoChonk-Nano-95B-A7B-Preview-UD-Q4_K_XL-00001-of-00002.gguf}"
PROMPT_MED="${PROMPT_MED:-The quick brown fox jumps over the lazy dog. Pack my box with five dozen liquor jugs. How vexingly quick daft zebras jump! Sphinx of black quartz, judge my vow. The five boxing wizards jump quickly. Bright vixens jump; dozy fowl quack. Jackdaws love my big sphinx of quartz. We promptly judged antique ivory buckles for the next prize. A wizard's job is to vex chumps quickly in fog. Watch Jeopardy, Alex Trebek's fun TV quiz game. The ocean is deep and blue, and sunsets glow red because of scattering in the atmosphere.}"
GPU1="${GPU1:-0}"
GPU2="${GPU2:-0,1}"
KLD_BASE_DIR="${KLD_BASE_DIR:-$HOME/.cache/rdna-boosts/gates/pr682}"
TIMEOUT="${TIMEOUT:-900}"
KLD_TIMEOUT="${KLD_TIMEOUT:-1800}"
FAULTS=1
RUN_KLD=1
for arg in "$@"; do
    case "$arg" in
        --no-faults) FAULTS=0 ;;
        --no-kld)    RUN_KLD=0 ;;
        -h|--help)   sed -n '2,/^set -uo/p' "$0" | sed 's/^# \{0,1\}//; /^set -uo/d'; exit 0 ;;
        *) echo "unknown argument: $arg" >&2; exit 2 ;;
    esac
done
die() { echo "ERROR: $*" >&2; exit 2; }
[ -x "$LLAMA_CLI" ] || die "no llama-cli at $LLAMA_CLI"
[ -f "$MODEL" ] || die "no model at $MODEL"
[ -x "$REPO_DIR/scripts/gate-prefill-logits.sh" ] || die "missing scripts/gate-prefill-logits.sh"
[ -x "$REPO_DIR/scripts/check-gpu-faults.sh" ] || die "missing scripts/check-gpu-faults.sh"

WORK="$(mktemp -d "${TMPDIR:-/tmp}/gate-nemochonk-prefill.XXXXXX")"
cleanup() { rm -rf "$WORK"; }
trap cleanup EXIT
SINCE="$(date -d '-1 second' '+%Y-%m-%d %H:%M:%S' 2>/dev/null || true)"
FAILS=0
pass() { printf 'PASS  %s\n' "$*"; }
fail() { printf 'FAIL  %s\n' "$*"; FAILS=$((FAILS + 1)); }
info() { printf '      %s\n' "$*"; }

PIN="MOE_EXPERT_HEATMAP=load ROCBLAS_USE_HIPBLASLT=0"
echo "==> NemoChonk prefill gate (r684, PR #682)"
echo "    cli=$LLAMA_CLI model=$(basename "$MODEL") kld_base=$KLD_BASE_DIR"

# ---- 1. LLAMA_NC_TP_CENSUS arms -------------------------------------------------------------
run_census() { # name gpu tensor(1|0) envs
    local name="$1" gpu="$2" tensor="$3" envs="$4"
    local log="$WORK/$name.log"
    local -a targs=()
    [ "$tensor" = 1 ] && targs=(-sm tensor -mg 0)
    # shellcheck disable=SC2086
    env $envs HIP_VISIBLE_DEVICES="$gpu" $PIN HSA_DISABLE_COREDUMP_ON_EXCEPTION=1 \
        timeout "$TIMEOUT" "$LLAMA_CLI" -m "$MODEL" \
        -ngl 99 -ncmoe 40 -lme mirror -fa on -ctk q8_0 -ctv q8_0 --load-mode dio \
        -b 4096 -ub 4096 -t 8 --seed 42 --temp 0 --single-turn --no-display-prompt \
        "${targs[@]}" -p "$PROMPT_MED" -n 8 -c 4096 -lv 4 >"$log" 2>&1
    printf '%s' "$?" > "$WORK/$name.rc"
    printf '%s' "$log" > "$WORK/$name.path"
}
rc_of() { cat "$WORK/$1.rc"; }
log_of() { cat "$WORK/$1.path"; }

run_census census-2gpu-default   "$GPU2" 1 "LLAMA_NC_TP_CENSUS=1"
run_census census-2gpu-noattn    "$GPU2" 1 "LLAMA_NC_TP_CENSUS=1 LLAMA_NC_TP_ATTN=0"
run_census census-2gpu-noindexer "$GPU2" 1 "LLAMA_NC_TP_CENSUS=1 LLAMA_NC_TP_INDEXER=0"
run_census census-1gpu-default   "$GPU1" 0 "LLAMA_NC_TP_CENSUS=1"
run_census census-derived-off    "$GPU1" 0 "LLAMA_NC_TP_CENSUS=1 LLAMA_NEMOCHONK_DERIVED_MASK=0"
run_census census-q8-off         "$GPU1" 0 "LLAMA_NC_TP_CENSUS=1 GGML_CUDA_LIGHTNING_INDEXER4_Q8=0"

for arm in census-2gpu-default census-2gpu-noattn census-2gpu-noindexer \
           census-1gpu-default census-derived-off census-q8-off; do
    if [ "$(rc_of "$arm")" = 0 ]; then pass "$arm exit 0"; else fail "$arm exit $(rc_of "$arm")"; fi
    if grep -qE "GGML_ASSERT|terminate called|Segmentation fault|Aborted|ROCm error" "$(log_of "$arm")"; then
        fail "$arm aborted/faulted (see $(log_of "$arm"))"
    fi
done

L_DEF="$(log_of census-2gpu-default)"
L_NOA="$(log_of census-2gpu-noattn)"
L_NOI="$(log_of census-2gpu-noindexer)"
L_1G="$(log_of census-1gpu-default)"
L_DOFF="$(log_of census-derived-off)"
L_Q8OFF="$(log_of census-q8-off)"

grep -qE "NemoChonk tensor-split attention: nc_attn_split=1 tp_attn=1" "$L_DEF" \
    && pass "2-GPU default attention census: nc_attn_split=1 tp_attn=1" \
    || fail "2-GPU default missing 'nc_attn_split=1 tp_attn=1' ($L_DEF)"

grep -qE "NemoChonk tensor-split attention: nc_attn_split=0 tp_attn=0" "$L_NOA" \
    && pass "LLAMA_NC_TP_ATTN=0 attention census: nc_attn_split=0 tp_attn=0" \
    || fail "LLAMA_NC_TP_ATTN=0 missing 'nc_attn_split=0 tp_attn=0' ($L_NOA)"

IDX_LINE="$(grep -m1 'NemoChonk indexer prefill:' "$L_DEF" || true)"
if printf '%s\n' "$IDX_LINE" | grep -qE "derived=1 tokens=[0-9]+ devs=2 split=1 "; then
    TOK="$(printf '%s\n' "$IDX_LINE" | sed -nE 's/.*tokens=([0-9]+).*/\1/p')"
    if [ -n "$TOK" ] && [ "$TOK" -ge 64 ]; then
        pass "2-GPU default indexer census: derived=1 tokens=$TOK devs=2 split=1"
    else
        fail "2-GPU default indexer census tokens=$TOK is below the 64-token split domain ($L_DEF)"
    fi
else
    fail "2-GPU default missing 'derived=1 ... devs=2 split=1' indexer census ($L_DEF)"
fi

grep -qE "NemoChonk indexer prefill: derived=1 tokens=[0-9]+ devs=1 split=0 " "$L_NOI" \
    && pass "LLAMA_NC_TP_INDEXER=0 indexer census: devs=1 split=0" \
    || fail "LLAMA_NC_TP_INDEXER=0 missing 'derived=1 ... devs=1 split=0' ($L_NOI)"

grep -qE "NemoChonk indexer prefill: derived=1 tokens=[0-9]+ devs=1 split=0 " "$L_1G" \
    && pass "1-GPU default indexer census: derived=1 ... devs=1 split=0" \
    || fail "1-GPU default missing derived indexer census ($L_1G)"

grep -q "NemoChonk indexer prefill:" "$L_DOFF" \
    && fail "LLAMA_NEMOCHONK_DERIVED_MASK=0 still logged the derived prefill indexer census ($L_DOFF)" \
    || pass "LLAMA_NEMOCHONK_DERIVED_MASK=0 logs no derived prefill indexer census"

grep -q "NemoChonk indexer prefill:" "$L_Q8OFF" \
    && fail "GGML_CUDA_LIGHTNING_INDEXER4_Q8=0 still logged the derived prefill indexer census ($L_Q8OFF)" \
    || pass "GGML_CUDA_LIGHTNING_INDEXER4_Q8=0 logs no derived prefill indexer census"

# ---- 2. KLD points --------------------------------------------------------------------------
kld_run() { # label base_file mode(argument tail...)
    local label="$1"; shift
    local base="$1"; shift
    local -a args=(--base "$base" --model "$MODEL" --ppl "$LLAMA_PPL" "$@")
    [ "$FAULTS" = 0 ] && args+=(--no-faults)
    if [ ! -f "$base" ]; then
        info "base missing ($base) -- recording it with the switch arm"
        # The caller passes the record form via KLD_RECORD_ARGS (--record --ab "<env>").
        if ! timeout "$KLD_TIMEOUT" "$REPO_DIR/scripts/gate-prefill-logits.sh" \
                "${args[@]}" "${KLD_RECORD_ARGS[@]}" > "$WORK/$label.log" 2>&1; then
            fail "$label KLD base record/compare failed"
            tail -8 "$WORK/$label.log" | sed 's/^/      /'
            return
        fi
    else
        if ! timeout "$KLD_TIMEOUT" "$REPO_DIR/scripts/gate-prefill-logits.sh" \
                "${args[@]}" > "$WORK/$label.log" 2>&1; then
            fail "$label KLD point failed"
            tail -8 "$WORK/$label.log" | sed 's/^/      /'
            return
        fi
    fi
    if grep -q "==> PASS:" "$WORK/$label.log"; then
        local kld top
        kld="$(sed -nE 's/^    mean KLD = ([-0-9.]+).*/\1/p' "$WORK/$label.log" | tail -1)"
        top="$(sed -nE 's/^    same top p = ([-0-9.]+) %.*/\1/p' "$WORK/$label.log" | tail -1)"
        pass "$label KLD PASS (mean KLD $kld / same-top-p $top %)"
    else
        fail "$label KLD point did not PASS"
        tail -8 "$WORK/$label.log" | sed 's/^/      /'
    fi
}

if [ "$RUN_KLD" = 1 ]; then
    mkdir -p "$KLD_BASE_DIR" 2>/dev/null || die "cannot create KLD base dir $KLD_BASE_DIR"
    KLD_COMMON_EXTRA=(-ncmoe 40 -lme mirror)
    # 0001 top-k filter -- exact, single GPU, ctx 16384, q8_0.
    KLD_RECORD_ARGS=(--record --ab "GGML_CUDA_TOP_K_FILTER=0")
    kld_run kld-0001-topk "$KLD_BASE_DIR/0001-topk-ctx16384.kld" \
        --kv q8_0 --ctx 16384 --chunks 1 --ub 1024 --device "$GPU1" \
        --extra "${KLD_COMMON_EXTRA[*]}" --pin "$PIN" \
        --max-kld 0.000001 --min-top-p 99.99
    # 0002/0006 derived kq mask + indexer token slices -- exact, 2 GPUs tensor, F16 KV, ctx 8192.
    KLD_RECORD_ARGS=(--record --ab "LLAMA_NEMOCHONK_DERIVED_MASK=0")
    kld_run kld-0002-0006-derived "$KLD_BASE_DIR/0002-0006-2gpu-f16.kld" \
        --kv f16 --ctx 8192 --chunks 1 --ub 1024 --device "$GPU2" --sm tensor \
        --extra "${KLD_COMMON_EXTRA[*]}" --pin "$PIN" \
        --max-kld 0.000001 --min-top-p 99.99
    # 0002/0006 ctx 2048 exact: derived mask and indexer token slices.
    kld_run kld-derived-ctx2048 "$KLD_BASE_DIR/derived-2gpu-ctx2048.kld" \
        --kv f16 --ctx 2048 --chunks 1 --ub 2048 --device "$GPU2" --sm tensor \
        --extra "${KLD_COMMON_EXTRA[*]}" --pin "$PIN" \
        --max-kld 0.000001 --min-top-p 99.99
    KLD_RECORD_ARGS=(--record --ab "LLAMA_NC_TP_INDEXER=0")
    kld_run kld-tpidx-ctx2048 "$KLD_BASE_DIR/tpidx-2gpu-ctx2048.kld" \
        --kv f16 --ctx 2048 --chunks 1 --ub 2048 --device "$GPU2" --sm tensor \
        --extra "${KLD_COMMON_EXTRA[*]}" --pin "$PIN" \
        --max-kld 0.000001 --min-top-p 99.99
    # 0007 Q8_0 WMMA prefill indexer -- family-switch, 1 GPU, ctx 8192, ub 1024 vs control ub 512.
    KLD_RECORD_ARGS=(--record --ab "GGML_CUDA_LIGHTNING_INDEXER4_Q8=0" --family-switch --control-ub 512)
    kld_run kld-0007-q8-indexer "$KLD_BASE_DIR/0007-ctx8192.kld" \
        --kv q8_0 --ctx 8192 --chunks 1 --ub 1024 --control-ub 512 --family-switch \
        --device "$GPU1" --extra "${KLD_COMMON_EXTRA[*]}" --pin "$PIN"
    # 0005 query-head tensor-split attention -- family-switch, 2 GPUs tensor, ctx 8192,
    # ub 1024 vs control ub 512.
    KLD_RECORD_ARGS=(--record --ab "LLAMA_NC_TP_ATTN=0" --family-switch --control-ub 512)
    kld_run kld-0005-attn-split "$KLD_BASE_DIR/0005-2gpu-ctx8192.kld" \
        --kv q8_0 --ctx 8192 --chunks 1 --ub 1024 --control-ub 512 --family-switch \
        --device "$GPU2" --sm tensor --extra "${KLD_COMMON_EXTRA[*]}" --pin "$PIN"
    # 0004 sparse tile 8-head threshold on RDNA4 Q8_0 -- family-switch, 2 GPUs tensor, ctx 3072,
    # ub 8 vs control ub 4.
    KLD_RECORD_ARGS=(--record --ab "GGML_CUDA_FA_TILE_Q8_SPARSE=0" --family-switch --control-ub 4)
    kld_run kld-0004-tile8 "$KLD_BASE_DIR/0004-2gpu-ctx3072.kld" \
        --kv q8_0 --ctx 3072 --chunks 1 --ub 8 --control-ub 4 --family-switch \
        --device "$GPU2" --sm tensor --extra "${KLD_COMMON_EXTRA[*]}" --pin "$PIN"
else
    info "--no-kld: skipping the five KLD point groups"
fi

# ---- 3. journal -----------------------------------------------------------------------------
if [ "$FAULTS" = 1 ]; then
    logs=()
    for f in "$WORK"/*.log; do [ -f "$f" ] && logs+=(--log "$f"); done
    if "$REPO_DIR/scripts/check-gpu-faults.sh" --since "$SINCE" "${logs[@]}" >/dev/null 2>&1; then
        pass "GPU journal clean"
    else
        fail "GPU faults (run scripts/check-gpu-faults.sh for detail)"
    fi
else
    info "--no-faults: skipping journal scan"
fi

if [ "$FAILS" = 0 ]; then echo "GATE 93 PASS"; exit 0; else echo "GATE 93 FAIL"; exit 1; fi
