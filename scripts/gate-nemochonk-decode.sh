#!/usr/bin/env bash
# NemoChonk decode-width fused lightning indexer + kv_rows sparse attention gate (gate 91, r667).
#
# WHY THIS EXISTS
#   r657 had disabled the fused filtered indexer below 64 tokens (its token-row grid collapsed to one
#   block per layer) and fallen back to a dense top-k mask + dense attention over the whole KV cache at
#   decode/verify width (the RDNA4 sparse MMA needs ncols >= 16).  That made deep-context decode
#   O(n_kv) and made the MTP verify-width multiplier lose to plain decode at 131K/262K.  r667 adds a
#   decode-width (tokens <= 7) warp-cooperative fused indexer path (sample / filter / parallel merge /
#   sorted ballot select) and routes n_tokens <= 8 through the existing kv_rows + compact-mask sparse
#   attention form, skipping the 2048-element rows argsort when the fused select already emitted the
#   rows ascending.  Both switches are default ON with a kill switch:
#     LLAMA_NEMOCHONK_DECODE_INDEXER=0  restores the dense reference indexer at decode width (exact A/B)
#     LLAMA_NEMOCHONK_DECODE_SPARSE=0   restores the dense top-k mask + dense attention fallback
#                                       (a kernel-family switch: the greedy text may differ on a near tie);
#                                       F16 K/V at decode width uses the sparse tile kernel over the dense
#                                       top-k mask (r671); Q8_0 K/V on RDNA4 does too (r680) and keeps
#                                       kv_rows on other arches or under GGML_CUDA_FA_TILE_Q8_SPARSE=0
#     GGML_CUDA_LIGHTNING_INDEXER4_Q8=0 restores the r667 filtered decode indexer on RDNA4 Q8_0 keys
#                                       (default r680: the WMMA4 Q8_0 dense path at tokens <= 8)
#
# WHAT IT CHECKS  (every criterion HARD; 0 = PASS)
#   * `default` short prompt (Q4_K_XL, `-lme mirror`, pinned MOE_EXPERT_HEATMAP=load
#     ROCBLAS_USE_HIPBLASLT=0, no -lv): exit 0, greedy text `593 chars sha=6ef84c3c8334`.
#   * 8K prompt anchor (`-f prompt-8192.txt -n 20`): `110 chars sha=c9756d944848`.
#   * 131K prompt anchor (`-f prompt-131072.txt -n 64`): `329 chars sha=271c568b23d5` (the decode band is
#     really reached: n_kv > top_k = 2048).
#   * 131K `-n 512` arms (text arms, no -lv):
#       - `default` == `noindexer` (`LLAMA_NEMOCHONK_DECODE_INDEXER=0`) -- the fused decode indexer is
#         exact;
#       - `nospares` (`LLAMA_NEMOCHONK_DECODE_SPARSE=0`) == `bothoff` -- the sparse kill switch restores
#         the pre-r667 dense-attention path, and its text DIFFERS from `default` on this point (the
#         near-tie the family switch flips; the non-vacuity check that the sparse switch reaches the
#         arithmetic).  A gate that cannot see the switch is not a gate.
#   * `-lv 4` census non-vacuity (`LLAMA_NEMOCHONK_INDEXER_TOPK_CENSUS=1 GGML_CUDA_DISABLE_GRAPHS=1`,
#     8K prompt + 16 tokens): with `GGML_CUDA_LIGHTNING_INDEXER4_Q8=0` (the r667 filtered path) `default`
#     logs a DECODE-WIDTH `indexer-topk census: n_kv=... n_tokens=4` (and/or `n_tokens=1`) plus a
#     `rows=4`/`rows=1` line; `LLAMA_NEMOCHONK_DECODE_INDEXER=0` logs NO decode-width (n_tokens <= 7)
#     census line (only the prefill n_tokens=8188 one).  On RDNA4 the default Q8_0 indexer takes the
#     WMMA4 dense path at decode width, so the default arm logs no decode-width indexer census line
#     (non-RDNA4 keeps the r667 path).  Graph capture is disabled because the census synchronises the
#     stream (the op skips its host-side census under capture).
#   * Q8_0 sparse-tile census non-vacuity (r680): `LLAMA_NEMOCHONK_SPARSE_TOPK_CENSUS=1` on RDNA4 logs
#     a decode-width `sparse FA census: ... ncols1=1` line by default and none under
#     `GGML_CUDA_FA_TILE_Q8_SPARSE=0`; other arches keep kv_rows and log none.
#   * F16 K/V decode/verify arms (r671): the 8K `-n 20` default anchor `110 chars sha=c9756d944848` and
#     `LLAMA_NEMOCHONK_DECODE_SPARSE=0` `105 chars sha=6dc6594e5d70`; the two differ (non-vacuity of the
#     decode-sparse kill switch on F16), and the `LLAMA_NEMOCHONK_SPARSE_TOPK_CENSUS=1` `-lv 4` arm logs a
#     decode-width sparse-FA census line (`n_tokens <= 8`, `ncols1=1`) by default and none under `=0`.
#   * short-prefill sparse-direct window (r683, contributor PR #681): a 3584-token prefill at `-ub 1024`
#     (the 2049..4095-cell forward passes) against the dense top-k mask (`LLAMA_NEMOCHONK_SPARSE_ATTN=0`)
#     must be rounding-level (mean KLD <= 0.0005, same-top-p >= 99.5 %).  The graph may hand the top-k
#     list to FLASH_ATTN_EXT only where the RDNA4 head-256 sparse MMA kernel reads it; the pre-fix build
#     reads 0.001276 / 98.437 % here because those passes attended to every visible cell.
#   * no abort/assert/signal in any arm; GPU journal clean over the gate window (`--no-faults` skips).
#
# Usage: ./scripts/gate-nemochonk-decode.sh [--no-faults] [--keep]
# Env:   LLAMA_CLI, MODEL, PROMPT_SHORT, PROMPT_8K, PROMPT_131K, GPU, TIMEOUT
# Exit:  0 = PASS, 1 = FAIL, 2 = prerequisite error.
set -uo pipefail
REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
LLAMA_CLI="${LLAMA_CLI:-$HOME/llama.cpp/build-rocm/bin/llama-cli}"
MODEL="${MODEL:-/llm/models/NemoChonk/Nano-95B-A7B-Preview/Q4_K_XL/NemoChonk-Nano-95B-A7B-Preview-UD-Q4_K_XL-00001-of-00002.gguf}"
PROMPT_SHORT="${PROMPT_SHORT:-Write three short sentences about the ocean.}"
PROMPT_8K="${PROMPT_8K:-$REPO_DIR/archive/work/nemochonk-followup/prompts/prompt-8192.txt}"
PROMPT_131K="${PROMPT_131K:-$REPO_DIR/archive/work/nemochonk-followup/prompts/prompt-131072.txt}"
GPU="${GPU:-0}"
TIMEOUT="${TIMEOUT:-900}"
FAULTS=1
KEEP=0
for arg in "$@"; do
    case "$arg" in
        --no-faults) FAULTS=0 ;;
        --keep)      KEEP=1 ;;
        -h|--help)   sed -n '2,/^set -uo/p' "$0" | sed 's/^# \{0,1\}//; /^set -uo/d'; exit 0 ;;
        *) echo "unknown argument: $arg" >&2; exit 2 ;;
    esac
done
die() { echo "ERROR: $*" >&2; exit 2; }
[ -x "$LLAMA_CLI" ] || die "no llama-cli at $LLAMA_CLI"
[ -f "$MODEL" ] || die "no model at $MODEL"
[ -f "$PROMPT_8K" ] || die "no 8K prompt at $PROMPT_8K"
[ -f "$PROMPT_131K" ] || die "no 131K prompt at $PROMPT_131K"
[ -x "$REPO_DIR/scripts/extract-generated.py" ] || die "missing scripts/extract-generated.py"

WORK="$(mktemp -d "${TMPDIR:-/tmp}/gate-decode.XXXXXX")"
cleanup() { if [ "$KEEP" = 1 ]; then echo "kept: $WORK"; else rm -rf "$WORK"; fi; }
trap cleanup EXIT
SINCE="$(date -d '-1 second' '+%Y-%m-%d %H:%M:%S' 2>/dev/null || true)"
FAILS=0
pass() { printf 'PASS  %s\n' "$*"; }
fail() { printf 'FAIL  %s\n' "$*"; FAILS=$((FAILS + 1)); }
info() { printf '      %s\n' "$*"; }

run_arm() { # name envs lv args...
    local name="$1" envs="$2" lv="$3"
    shift 3
    local log="$WORK/$name.log"
    local -a lv_args=()
    [ "$lv" = 4 ] && lv_args=(-lv 4)
    # shellcheck disable=SC2086
    env $envs HIP_VISIBLE_DEVICES="$GPU" MOE_EXPERT_HEATMAP=load ROCBLAS_USE_HIPBLASLT=0 \
        HSA_DISABLE_COREDUMP_ON_EXCEPTION=1 \
        timeout "$TIMEOUT" "$LLAMA_CLI" -m "$MODEL" \
        -ngl 99 -ncmoe 40 -lme mirror -fa on -ctk q8_0 -ctv q8_0 --load-mode dio \
        -b 8192 -ub 8192 -t 8 --seed 42 --temp 0 --single-turn --no-display-prompt \
        "${lv_args[@]}" "$@" >"$log" 2>&1
    printf '%s' "$?" > "$WORK/$name.rc"
    printf '%s' "$log" > "$WORK/$name.path"
    return 0
}
run_arm_f16() { # name envs lv args...
    local name="$1" envs="$2" lv="$3"
    shift 3
    local log="$WORK/$name.log"
    local -a lv_args=()
    [ "$lv" = 4 ] && lv_args=(-lv 4)
    # shellcheck disable=SC2086
    env $envs HIP_VISIBLE_DEVICES="$GPU" MOE_EXPERT_HEATMAP=load ROCBLAS_USE_HIPBLASLT=0 \
        HSA_DISABLE_COREDUMP_ON_EXCEPTION=1 \
        timeout "$TIMEOUT" "$LLAMA_CLI" -m "$MODEL" \
        -ngl 99 -ncmoe 40 -lme mirror -fa on -ctk f16 -ctv f16 --load-mode dio \
        -b 8192 -ub 8192 -t 8 --seed 42 --temp 0 --single-turn --no-display-prompt \
        "${lv_args[@]}" "$@" >"$log" 2>&1
    printf '%s' "$?" > "$WORK/$name.rc"
    printf '%s' "$log" > "$WORK/$name.path"
    return 0
}
rc_of() { cat "$WORK/$1.rc"; }
log_of() { cat "$WORK/$1.path"; }
summary_of() { python3 "$REPO_DIR/scripts/extract-generated.py" "$(log_of "$1")" 2>/dev/null | tail -1; }
hash_of() { summary_of "$1" | sed -nE 's/.*sha=([0-9a-f]+).*/\1/p'; }
chars_of() { summary_of "$1" | sed -nE 's/^([0-9]+) chars.*/\1/p'; }

DEVINFO="$(HIP_VISIBLE_DEVICES="$GPU" "$LLAMA_CLI" --list-devices 2>&1 | head -5 || true)"
IS_RDNA4=0
echo "$DEVINFO" | grep -qE 'gfx12[0-9][0-9]' && IS_RDNA4=1
echo "==> NemoChonk decode-width indexer + sparse attention gate (r667/r680)"
echo "    cli=$LLAMA_CLI model=$(basename "$MODEL") gpu=$GPU rdna4=$IS_RDNA4"

# ---- 1. short prompt, 8K anchor, 131K n=64 anchor ------------------------------------------
run_arm short-default "" "" -p "$PROMPT_SHORT" -n 128 -b 4096 -ub 4096 -c 4096
run_arm short-noindexer "LLAMA_NEMOCHONK_DECODE_INDEXER=0" "" -p "$PROMPT_SHORT" -n 128 -b 4096 -ub 4096 -c 4096
run_arm short-nospares "LLAMA_NEMOCHONK_DECODE_SPARSE=0" "" -p "$PROMPT_SHORT" -n 128 -b 4096 -ub 4096 -c 4096
run_arm 8k-default "" "" -f "$PROMPT_8K" -n 20 -c 16384
run_arm 131k-64 "" "" -f "$PROMPT_131K" -n 64 -c 262144

# ---- 2. 131K n=512 switch arms (sparse is a family switch: non-vacuity is the text move) ----
run_arm 131k-default   "" "" -f "$PROMPT_131K" -n 512 -c 262144
run_arm 131k-noindexer "LLAMA_NEMOCHONK_DECODE_INDEXER=0" "" -f "$PROMPT_131K" -n 512 -c 262144
run_arm 131k-nospares  "LLAMA_NEMOCHONK_DECODE_SPARSE=0" "" -f "$PROMPT_131K" -n 512 -c 262144
run_arm 131k-bothoff   "LLAMA_NEMOCHONK_DECODE_INDEXER=0 LLAMA_NEMOCHONK_DECODE_SPARSE=0" "" -f "$PROMPT_131K" -n 512 -c 262144

# ---- 3. decode-width indexer census non-vacuity (graphs off: the census syncs the stream) ---
# r680: the RDNA4 default Q8_0 indexer is the WMMA dense path, so the r667 filtered decode-indexer
# census arms pin GGML_CUDA_LIGHTNING_INDEXER4_Q8=0 to reach it; the unpinned arm shows the default.
run_arm census-default "LLAMA_NEMOCHONK_INDEXER_TOPK_CENSUS=1 GGML_CUDA_DISABLE_GRAPHS=1" 4 -f "$PROMPT_8K" -n 16 -c 16384
run_arm census-filtered "LLAMA_NEMOCHONK_INDEXER_TOPK_CENSUS=1 GGML_CUDA_DISABLE_GRAPHS=1 GGML_CUDA_LIGHTNING_INDEXER4_Q8=0" 4 -f "$PROMPT_8K" -n 16 -c 16384
run_arm census-off     "LLAMA_NEMOCHONK_INDEXER_TOPK_CENSUS=1 LLAMA_NEMOCHONK_DECODE_INDEXER=0 GGML_CUDA_DISABLE_GRAPHS=1 GGML_CUDA_LIGHTNING_INDEXER4_Q8=0" 4 -f "$PROMPT_8K" -n 16 -c 16384
run_arm q8-census-default "LLAMA_NEMOCHONK_SPARSE_TOPK_CENSUS=1 GGML_CUDA_DISABLE_GRAPHS=1" 4 -f "$PROMPT_8K" -n 16 -c 16384
run_arm q8-census-off     "LLAMA_NEMOCHONK_SPARSE_TOPK_CENSUS=1 GGML_CUDA_DISABLE_GRAPHS=1 GGML_CUDA_FA_TILE_Q8_SPARSE=0" 4 -f "$PROMPT_8K" -n 16 -c 16384

# ---- 4. F16 K/V decode/verify arms (r671: sparse tile kernel over the dense top-k mask) -----
run_arm_f16 f16-8k-default "" "" -f "$PROMPT_8K" -n 20 -c 16384
run_arm_f16 f16-8k-nospares "LLAMA_NEMOCHONK_DECODE_SPARSE=0" "" -f "$PROMPT_8K" -n 20 -c 16384
run_arm_f16 f16-census-default   "LLAMA_NEMOCHONK_SPARSE_TOPK_CENSUS=1 GGML_CUDA_DISABLE_GRAPHS=1" 4 -f "$PROMPT_8K" -n 16 -c 16384
run_arm_f16 f16-census-nospares  "LLAMA_NEMOCHONK_SPARSE_TOPK_CENSUS=1 LLAMA_NEMOCHONK_DECODE_SPARSE=0 GGML_CUDA_DISABLE_GRAPHS=1" 4 -f "$PROMPT_8K" -n 16 -c 16384

for arm in short-default short-noindexer short-nospares 8k-default 131k-64 \
           131k-default 131k-noindexer 131k-nospares 131k-bothoff census-default census-filtered census-off \
           q8-census-default q8-census-off \
           f16-8k-default f16-8k-nospares f16-census-default f16-census-nospares; do
    if [ "$(rc_of "$arm")" = 0 ]; then pass "$arm exit 0"; else fail "$arm exit $(rc_of "$arm")"; fi
    if grep -qE "GGML_ASSERT|terminate called|Segmentation fault|Aborted|ROCm error" "$(log_of "$arm")"; then
        fail "$arm aborted/faulted (see $(log_of "$arm"))"
    fi
done

# text anchors
SA="$(summary_of short-default)"
[ "$SA" = "593 chars sha=6ef84c3c8334" ] && pass "short prompt anchor: $SA" || fail "short prompt anchor moved: '$SA' (expect 593 chars sha=6ef84c3c8334)"
EA="$(summary_of 8k-default)"
[ "$EA" = "110 chars sha=c9756d944848" ] && pass "8K prompt anchor: $EA" || fail "8K prompt anchor moved: '$EA' (expect 110 chars sha=c9756d944848)"
KA="$(summary_of 131k-64)"
[ "$KA" = "329 chars sha=271c568b23d5" ] && pass "131K n=64 anchor: $KA" || fail "131K n=64 anchor moved: '$KA' (expect 329 chars sha=271c568b23d5)"

# short-prompt switch arms: text must be identical (n_kv < top_k in this arm and the sparse form
# still selects the causal set)
SH_DEF="$(hash_of short-default)"
for arm in short-noindexer short-nospares; do
    h="$(hash_of "$arm")"
    if [ -n "$h" ] && [ "$h" = "$SH_DEF" ]; then pass "$arm short text identical ($h)"; else fail "$arm short text moved ($h vs ${SH_DEF:-none})"; fi
done

# 131K n=512 arms
H_DEF="$(hash_of 131k-default)"
H_IDX="$(hash_of 131k-noindexer)"
H_NOS="$(hash_of 131k-nospares)"
H_OFF="$(hash_of 131k-bothoff)"
if [ -n "$H_DEF" ] && [ "$H_DEF" = "$H_IDX" ]; then
    pass "131K default == noindexer ($H_DEF): fused decode indexer is exact"
else
    fail "131K default ($H_DEF) != noindexer ($H_IDX): the decode indexer A/B moved the text"
fi
if [ -n "$H_NOS" ] && [ "$H_NOS" = "$H_OFF" ]; then
    pass "131K nospares == bothoff ($H_NOS): sparse kill switch restores the pre-r667 path"
else
    fail "131K nospares ($H_NOS) != bothoff ($H_OFF)"
fi
if [ -n "$H_NOS" ] && [ "$H_NOS" != "$H_DEF" ]; then
    pass "131K default ($H_DEF) != nospares ($H_NOS): the decode sparse switch reaches the arithmetic (non-vacuity)"
else
    fail "131K default and nospares read the same text: the decode sparse switch is inert at this point"
fi

# decode-width census non-vacuity (r667 filtered path pinned with GGML_CUDA_LIGHTNING_INDEXER4_Q8=0)
CLOG="$(log_of census-filtered)"
OLOG="$(log_of census-off)"
WLOG="$(log_of census-default)"
if grep -qE "indexer-topk census: n_kv=[0-9]+ n_tokens=([1-7]) " "$CLOG"; then
    pass "filtered path logs a decode-width indexer-topk census line ($(grep -oE 'n_kv=[0-9]+ n_tokens=([1-7]) ' "$CLOG" | tail -1))"
else
    fail "GGML_CUDA_LIGHTNING_INDEXER4_Q8=0 logged no decode-width indexer-topk census line (see $CLOG)"
fi
if grep -qE "indexer-topk census: rows=[0-9]+" "$CLOG"; then
    pass "filtered path logs indexer-topk rows census ($(grep -oE 'rows=[0-9]+' "$CLOG" | tr '\n' ' '))"
else
    fail "filtered path logged no indexer-topk rows census"
fi
if grep -qE "indexer-topk census: n_kv=[0-9]+ n_tokens=([1-7]) " "$OLOG"; then
    fail "LLAMA_NEMOCHONK_DECODE_INDEXER=0 still logged a decode-width indexer-topk census line"
else
    pass "LLAMA_NEMOCHONK_DECODE_INDEXER=0 logs no decode-width indexer census (dense reference)"
fi
grep -qE "indexer-topk census: n_kv=[0-9]+ n_tokens=8188 " "$OLOG" && pass "census-off still reached prefill width (n_tokens=8188)" || fail "census-off did not reach prefill width"
# r680 default indexer path: RDNA4 Q8_0 WMMA dense at decode width -> no decode-width indexer census
# line on the default arm; non-RDNA4 stays on the r667 filtered path and logs one.
if [ "$IS_RDNA4" = 1 ]; then
    if grep -qE "indexer-topk census: n_kv=[0-9]+ n_tokens=([1-7]) " "$WLOG"; then
        fail "RDNA4 default logged a decode-width indexer-topk census line (Q8_0 WMMA dense path not taken?)"
    else
        pass "RDNA4 default logs no decode-width indexer-topk census (Q8_0 WMMA dense path; switch=0 restores filtered)"
    fi
else
    if grep -qE "indexer-topk census: n_kv=[0-9]+ n_tokens=([1-7]) " "$WLOG"; then
        pass "non-RDNA4 default logs a decode-width indexer-topk census line (r667 filtered path)"
    else
        fail "non-RDNA4 default logged no decode-width indexer-topk census line"
    fi
fi
# r680 Q8_0 sparse tile census non-vacuity (RDNA4 only; other arches keep kv_rows)
QCLOG="$(log_of q8-census-default)"
QOLOG="$(log_of q8-census-off)"
if [ "$IS_RDNA4" = 1 ]; then
    if grep -qE "sparse FA census: n_kv=[0-9]+ n_tokens=([1-8]) .*ncols1=1" "$QCLOG"; then
        pass "Q8_0 RDNA4 default logs a decode-width sparse-FA census line ($(grep -E 'sparse FA census: n_kv=[0-9]+ n_tokens=([1-8]) ' "$QCLOG" | tail -1 | sed -E 's/.*n_tokens=([0-9]+).*ncols1=([0-9]+).*/n_tokens=\1 ncols1=\2/'))"
    else
        fail "Q8_0 RDNA4 default logged no decode-width sparse-FA census line (see $QCLOG)"
    fi
    if grep -qE "sparse FA census: n_kv=[0-9]+ n_tokens=([1-8]) .*ncols1=1" "$QOLOG"; then
        fail "Q8_0 GGML_CUDA_FA_TILE_Q8_SPARSE=0 still logged a decode-width sparse-FA census line"
    else
        pass "Q8_0 GGML_CUDA_FA_TILE_Q8_SPARSE=0 logs no decode-width sparse-FA census (kv_rows path)"
    fi
else
    if grep -qE "sparse FA census: n_kv=[0-9]+ n_tokens=([1-8]) .*ncols1=1" "$QCLOG"; then
        fail "non-RDNA4 logged a decode-width Q8_0 sparse-FA census line (Q8_0 sparse tile is RDNA4 only)"
    else
        pass "non-RDNA4 default logs no decode-width Q8_0 sparse-FA census (arch-gated, kv_rows path)"
    fi
fi

# F16 arms (r671)
F16A="$(summary_of f16-8k-default)"
[ "$F16A" = "110 chars sha=c9756d944848" ] && pass "F16 8K default anchor: $F16A" || fail "F16 8K default anchor moved: '$F16A' (expect 110 chars sha=c9756d944848)"
F16N="$(summary_of f16-8k-nospares)"
[ "$F16N" = "105 chars sha=6dc6594e5d70" ] && pass "F16 8K nospares anchor: $F16N" || fail "F16 8K nospares anchor moved: '$F16N' (expect 105 chars sha=6dc6594e5d70)"
F16H="$(hash_of f16-8k-default)"; F16NH="$(hash_of f16-8k-nospares)"
if [ -n "$F16H" ] && [ -n "$F16NH" ] && [ "$F16H" != "$F16NH" ]; then
    pass "F16 default ($F16H) != nospares ($F16NH): the decode sparse switch reaches F16 arithmetic"
else
    fail "F16 default ($F16H) and nospares ($F16NH) read the same text: the F16 sparse path is inert"
fi
F16CLOG="$(log_of f16-census-default)"
F16OLOG="$(log_of f16-census-nospares)"
if grep -qE "sparse FA census: n_kv=[0-9]+ n_tokens=([1-8]) .*ncols1=1" "$F16CLOG"; then
    pass "F16 default logs a decode-width sparse-FA census line ($(grep -E 'sparse FA census: n_kv=[0-9]+ n_tokens=([1-8]) ' "$F16CLOG" | tail -1 | sed -E 's/.*n_tokens=([0-9]+).*ncols1=([0-9]+).*/n_tokens=\1 ncols1=\2/'))"
else
    fail "F16 default logged no decode-width sparse-FA census line (see $F16CLOG)"
fi
if grep -qE "sparse FA census: n_kv=[0-9]+ n_tokens=([1-8]) .*ncols1=1" "$F16OLOG"; then
    fail "F16 LLAMA_NEMOCHONK_DECODE_SPARSE=0 still logged a decode-width sparse-FA census line"
else
    pass "F16 LLAMA_NEMOCHONK_DECODE_SPARSE=0 logs no decode-width sparse-FA census (dense fallback)"
fi

# ---- 5. short-prefill sparse-direct window (r683, PR #681) ----------------------------------
KLD_ROOT="${XDG_CACHE_HOME:-$HOME/.cache}/rdna-boosts"
mkdir -p "$KLD_ROOT" 2>/dev/null || true
KLD_WORK="$(mktemp -d "$KLD_ROOT/gate91-kld.XXXXXX" 2>/dev/null || true)"
if [ -n "$KLD_WORK" ] && [ -x "$REPO_DIR/scripts/gate-prefill-logits.sh" ]; then
    if timeout "$TIMEOUT" "$REPO_DIR/scripts/gate-prefill-logits.sh" \
            --record --ab "LLAMA_NEMOCHONK_SPARSE_ATTN=0" --base "$KLD_WORK/short-prefill.kld" \
            --model "$MODEL" --kv q8_0 --ctx 3584 --chunks 1 --ub 1024 \
            --device "$GPU" --extra "-ncmoe 40 -lme mirror" --threads 8 \
            --pin "MOE_EXPERT_HEATMAP=load ROCBLAS_USE_HIPBLASLT=0" \
            --max-kld 0.0005 --min-top-p 99.5 > "$WORK/short-prefill-kld.log" 2>&1; then
        pass "short-prefill n_kv 2049..4095 (3584 tokens, -ub 1024) matches the dense top-k mask (mean KLD <= 0.0005, same-top-p >= 99.5 %)"
    else
        fail "short-prefill sparse-direct window diverged from the dense top-k mask (see $WORK/short-prefill-kld.log)"
        tail -8 "$WORK/short-prefill-kld.log" | sed 's/^/      /'
    fi
    rm -rf "$KLD_WORK"
else
    fail "short-prefill KLD arm could not run (scripts/gate-prefill-logits.sh or cache dir missing)"
fi

if [ "$FAULTS" = 1 ] && [ -x "$REPO_DIR/scripts/check-gpu-faults.sh" ]; then
    logs=()
    for f in "$WORK"/*.log; do logs+=(--log "$f"); done
    if "$REPO_DIR/scripts/check-gpu-faults.sh" --since "$SINCE" "${logs[@]}" >/dev/null 2>&1; then
        pass "GPU journal clean"
    else
        fail "GPU faults (run scripts/check-gpu-faults.sh for detail)"
    fi
fi
if [ "$FAILS" = 0 ]; then echo "GATE 91 PASS"; exit 0; else echo "GATE 91 FAIL"; exit 1; fi
