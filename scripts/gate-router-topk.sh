#!/usr/bin/env bash
# The router MUL_MAT + topk-moe verify-width fold and shared-expert-down co-launch gate
# (gate 76, contributor PR #608, register @briansp2020; extended by PR #651, register @zhq445078388).
#
# WHAT IT CHECKS
#   HARD (1 x gfx1201, Qwen3.6-35B-A3B UD-Q4_K_M, MTP-3): `GGML_CUDA_ROUTER_TOPK_LOG=1` must
#         report folded 256-expert launches at T=4 for both F32 and BF16 routers, plus the padded
#         1-token fold; `GGML_CUDA_ROUTER_TOPK=0` must report no folded line; default and
#         `GGML_CUDA_ROUTER_TOPK=0` must read one greedy text; the co-launch switch must be inert
#         on this 256-expert model (no `GGML_CUDA_ROUTER_TOPK_SHEXP_DOWN:` line with LOG on).
#   HARD (2 x gfx1201, Flash-Next Q4_K_XL, -sm tensor --n-cpu-moe 42, MTP-3): the census must
#         report the folded 512-expert T=4 F32 router launch and the default must report the
#         shared-expert-down co-launch firing; `GGML_CUDA_ROUTER_TOPK_SHEXP_DOWN=0` must remove
#         that line; `GGML_CUDA_ROUTER_TOPK_SHEXP_DOWN_EXT=0` must retain the legacy co-launch;
#         default, `_SHEXP_DOWN_EXT=0`, `_SHEXP_DOWN=0` and `GGML_CUDA_ROUTER_TOPK=0` must read
#         one greedy text; `GGML_CUDA_ROUTER_TOPK_SHEXP_CHECK=1` (graphs off) must report at
#         least one call per device with 0 mismatched words in both the down output and the
#         router outputs.
#   HARD (2 x gfx1201, Flash-Next GSQ-RCO-IQ3_S, -sm tensor --n-cpu-moe 24, MTP-3): the extended
#         admission's 512-expert BF16-router / IQ4_NL-down co-launch must fire (the census shows
#         folded T=4 BF16 and the default co-launch line); `_SHEXP_DOWN_EXT=0` must stand the
#         extended co-launch down; `_SHEXP_DOWN=0` and `GGML_CUDA_ROUTER_TOPK=0` must stand the
#         whole co-launch down; default, `_SHEXP_DOWN_EXT=0`, `_SHEXP_DOWN=0` and `ROUTER_TOPK=0`
#         must read one greedy text; the check arm must report 0 mismatched words on both
#         devices.
#   HARD (r712, PR #700): the 5..8-token verify fold.  With MTP-5 the 256-expert Qwen3.6 arm
#         (F32+BF16 routers) and the 512-expert BF16 Flash-Next arm must log `T 6 ...: folded`;
#         `GGML_CUDA_VERIFY_FOLDS_WIDE=0` must log `T 6 -: plain topk` instead and the two arms
#         must read the same greedy text.
#   HARD: `check-gpu-faults.sh` clean over the gate's window (--no-faults skips).
#
# Usage: ./gate-router-topk.sh [--no-faults]
# Env: BUILD_DIR, LLAMA_CLI, MODEL_MOE, MODEL_FN, MTP_FN, MODEL_EXT, MTP_EXT, NCMOE_FN, NCMOE_EXT,
#      GPU, GPU2, PROMPT, NGEN, KEEPOUT, TIME_LIMIT
set -uo pipefail
REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
BUILD_DIR="${BUILD_DIR:-$HOME/llama.cpp/build-rocm}"
LLAMA_CLI="${LLAMA_CLI:-$BUILD_DIR/bin/llama-cli}"
MODEL_MOE="${MODEL_MOE:-/llm/models/Qwen3.6/35B-A3B/Q4_K_M/Qwen3.6-35B-A3B-UD-Q4_K_M.gguf}"
MODEL_FN="${MODEL_FN:-/llm/models/Qwen3.8/Flash-Next/Q4_K_XL/Qwen3.8-Flash-Next-UD-Q4_K_XL-00001-of-00004.gguf}"
MTP_FN="${MTP_FN:-/llm/models/Qwen3.8/Flash-Next/Q4_K_XL/mtp-Qwen3.8-Flash-Next-shared-Q4_K_M.gguf}"
MODEL_EXT="${MODEL_EXT:-/llm/models/Qwen3.8/Flash-Next/GSQ-RCO-IQ3_S/Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-00001-of-00002.gguf}"
MTP_EXT="${MTP_EXT:-/llm/models/Qwen3.8/Flash-Next/GSQ-RCO-IQ3_S/mtp-Qwen3.8-Flash-Next-shared-Q4_K_M.gguf}"
NCMOE_FN="${NCMOE_FN:-42}"
NCMOE_EXT="${NCMOE_EXT:-24}"
GPU="${GPU:-0}"
GPU2="${GPU2:-0,1}"
PROMPT="${PROMPT:-Write a short paragraph explaining why the sky is blue and why sunsets are red.}"
PROMPT_FN="${PROMPT_FN:-The capital of France is}"
NGEN="${NGEN:-24}"
KEEPOUT="${KEEPOUT:-$(mktemp -d)}"
TIME_LIMIT="${TIME_LIMIT:-900}"

FAULTS=1
for a in "$@"; do case "$a" in --no-faults) FAULTS=0;; -h|--help) sed -n '2,/^set -uo/p' "$0" | sed 's/^# \{0,1\}//; /^set -uo/d'; exit 0;; *) echo "unknown option: $a" >&2; exit 2;; esac; done
GATE_SINCE_TS="$(date -d '-1 second' '+%Y-%m-%d %H:%M:%S' 2>/dev/null || true)"
mkdir -p "$KEEPOUT"
fails=0
fail(){ echo "FAIL: $*"; fails=$((fails+1)); }
ok(){ echo "ok    $*"; }
sha(){ python3 "$REPO_DIR/scripts/extract-generated.py" "$1" 2>/dev/null | awk '{print $3}'; }
[ -x "$LLAMA_CLI" ] || { echo "ERROR: no llama-cli at $LLAMA_CLI" >&2; exit 2; }
for f in "$MODEL_MOE" "$MODEL_FN" "$MTP_FN" "$MODEL_EXT" "$MTP_EXT"; do [ -f "$f" ] || { echo "ERROR: missing model $f" >&2; exit 2; }; done

echo "==> router + topk-moe verify fold and shexp co-launch gate (gate 76)"

echo "-- Qwen3.6-35B-A3B UD-Q4_K_M, 1 GPU, MTP-3 (BF16 router layer + 256 experts)"
run_moe5(){ # <tag> <extra env...>  (MTP-5: a 6-token verify pass, the PR #700 wide band)
    local tag=$1; shift
    HIP_VISIBLE_DEVICES="$GPU" timeout "$TIME_LIMIT" env ROCBLAS_USE_HIPBLASLT=0 MOE_EXPERT_HEATMAP=load "$@" \
        "$LLAMA_CLI" -m "$MODEL_MOE" -ngl 99 -sm layer -fa on -c 4096 -p "$PROMPT" -n "$NGEN" \
        --seed 42 --temp 0 --no-display-prompt --single-turn --spec-type draft-mtp --spec-draft-n-max 5 \
        > "$KEEPOUT/$tag.log" 2>&1
    echo $?
}
run_moe(){ # <tag> <extra env...>
    local tag=$1; shift
    HIP_VISIBLE_DEVICES="$GPU" timeout "$TIME_LIMIT" env ROCBLAS_USE_HIPBLASLT=0 MOE_EXPERT_HEATMAP=load "$@" \
        "$LLAMA_CLI" -m "$MODEL_MOE" -ngl 99 -sm layer -fa on -c 4096 -p "$PROMPT" -n "$NGEN" \
        --seed 42 --temp 0 --no-display-prompt --single-turn --spec-type draft-mtp --spec-draft-n-max 3 \
        > "$KEEPOUT/$tag.log" 2>&1
    echo $?
}
rc=$(run_moe moe_cen GGML_CUDA_ROUTER_TOPK_LOG=1); [ "$rc" = 0 ] || fail "Qwen3.6 census arm failed rc=$rc"
grep -q 'n_experts 256 T 4 f32: folded' "$KEEPOUT/moe_cen.log" && ok "census: 256-expert T=4 F32 fold fires" || fail "census missing 256-expert T=4 F32 fold"
grep -q 'n_experts 256 T 4 bf16: folded' "$KEEPOUT/moe_cen.log" && ok "census: 256-expert T=4 BF16 fold fires" || fail "census missing 256-expert T=4 BF16 fold"
grep -q 'n_experts 256 T 1 f32: folded.*(padded)' "$KEEPOUT/moe_cen.log" && ok "census: padded 1-token F32 fold fires" || fail "census missing padded 1-token F32 fold"
if grep -q 'GGML_CUDA_ROUTER_TOPK_SHEXP_DOWN:' "$KEEPOUT/moe_cen.log"; then fail "co-launch fired on a 256-expert model"; else ok "co-launch inert on 256 experts"; fi
rc=$(run_moe moe_off GGML_CUDA_ROUTER_TOPK=0 GGML_CUDA_ROUTER_TOPK_LOG=1); [ "$rc" = 0 ] || fail "Qwen3.6 ROUTER_TOPK=0 arm failed rc=$rc"
if grep -q ': folded ' "$KEEPOUT/moe_off.log"; then fail "ROUTER_TOPK=0 still folded a router launch"; else ok "ROUTER_TOPK=0 stands the fold down"; fi
rc=$(run_moe moe_def); [ "$rc" = 0 ] || fail "Qwen3.6 default arm failed rc=$rc"
rc=$(run_moe moe_no GGML_CUDA_ROUTER_TOPK=0); [ "$rc" = 0 ] || fail "Qwen3.6 off text arm failed rc=$rc"
h_def=$(sha "$KEEPOUT/moe_def.log"); h_off=$(sha "$KEEPOUT/moe_no.log")
if [ -n "$h_def" ] && [ "$h_def" = "$h_off" ]; then ok "Qwen3.6 MTP-3 default == ROUTER_TOPK=0 text ($h_def)"; else fail "Qwen3.6 text differs default=$h_def off=$h_off"; fi
rc=$(run_moe5 moe5_cen GGML_CUDA_ROUTER_TOPK_LOG=1); [ "$rc" = 0 ] || fail "Qwen3.6 MTP-5 census arm failed rc=$rc"
grep -q 'n_experts 256 T 6 f32: folded' "$KEEPOUT/moe5_cen.log" && ok "census: 256-expert T=6 F32 fold fires" || fail "census missing 256-expert T=6 F32 fold"
grep -q 'n_experts 256 T 6 bf16: folded' "$KEEPOUT/moe5_cen.log" && ok "census: 256-expert T=6 BF16 fold fires" || fail "census missing 256-expert T=6 BF16 fold"
rc=$(run_moe5 moe5_wideoff_cen GGML_CUDA_ROUTER_TOPK_LOG=1 GGML_CUDA_VERIFY_FOLDS_WIDE=0); [ "$rc" = 0 ] || fail "Qwen3.6 MTP-5 wide-off census arm failed rc=$rc"
if grep -qE 'n_experts 256 T (5|6|7|8) .*: folded' "$KEEPOUT/moe5_wideoff_cen.log"; then fail "VERIFY_FOLDS_WIDE=0 still folded a 5..8-token 256-expert router"; else ok "256-expert VERIFY_FOLDS_WIDE=0 stands the T=6 fold down"; fi
grep -q 'n_experts 256 T 6 -: plain topk' "$KEEPOUT/moe5_wideoff_cen.log" && ok "wide=0 runs T=6 as plain topk" || fail "wide=0 did not run T=6 as plain topk"
rc=$(run_moe5 moe5_def); [ "$rc" = 0 ] || fail "Qwen3.6 MTP-5 default text arm failed rc=$rc"
rc=$(run_moe5 moe5_wideoff GGML_CUDA_VERIFY_FOLDS_WIDE=0); [ "$rc" = 0 ] || fail "Qwen3.6 MTP-5 wide-off text arm failed rc=$rc"
h5_def=$(sha "$KEEPOUT/moe5_def.log"); h5_off=$(sha "$KEEPOUT/moe5_wideoff.log")
if [ -n "$h5_def" ] && [ "$h5_def" = "$h5_off" ]; then ok "Qwen3.6 MTP-5 default == VERIFY_FOLDS_WIDE=0 text ($h5_def)"; else fail "Qwen3.6 MTP-5 text differs default=$h5_def wideoff=$h5_off"; fi

echo "-- Flash-Next Q4_K_XL, 2 GPUs -sm tensor --n-cpu-moe $NCMOE_FN, MTP-3 (512 experts, F32 router + Q8_0 shexp)"
run_fn(){ # <tag> <extra env...>
    local tag=$1; shift
    HIP_VISIBLE_DEVICES="$GPU2" timeout "$TIME_LIMIT" env ROCBLAS_USE_HIPBLASLT=0 GGML_CUDA_SLAB_HEADROOM_MIB=4096 MOE_EXPERT_HEATMAP=load "$@" \
        "$LLAMA_CLI" -m "$MODEL_FN" -ngl 99 -sm tensor -mg 0 -fa on -c 4096 --n-cpu-moe "$NCMOE_FN" \
        -p "$PROMPT_FN" -n "$NGEN" --seed 42 --temp 0 --no-display-prompt --single-turn \
        --spec-type draft-mtp -md "$MTP_FN" -ngld 99 --spec-draft-n-max 3 \
        > "$KEEPOUT/$tag.log" 2>&1
    echo $?
}
rc=$(run_fn fn_cen GGML_CUDA_ROUTER_TOPK_LOG=1); [ "$rc" = 0 ] || fail "Flash-Next census arm failed rc=$rc"
grep -q 'n_experts 512 T 4 f32: folded' "$KEEPOUT/fn_cen.log" && ok "census: 512-expert T=4 F32 fold fires" || fail "census missing 512-expert T=4 F32 fold"
grep -q 'GGML_CUDA_ROUTER_TOPK_SHEXP_DOWN: .* co-launched' "$KEEPOUT/fn_cen.log" && ok "census: shexp down co-launch fires by default" || fail "census missing shexp co-launch line"
rc=$(run_fn fn_shexp_off GGML_CUDA_ROUTER_TOPK_LOG=1 GGML_CUDA_ROUTER_TOPK_SHEXP_DOWN=0); [ "$rc" = 0 ] || fail "Flash-Next SHEXP_DOWN=0 arm failed rc=$rc"
if grep -q 'GGML_CUDA_ROUTER_TOPK_SHEXP_DOWN: .* co-launched' "$KEEPOUT/fn_shexp_off.log"; then fail "SHEXP_DOWN=0 still reported a co-launch"; else ok "SHEXP_DOWN=0 stands the co-launch down"; fi
rc=$(run_fn fn_ext_off_cen GGML_CUDA_ROUTER_TOPK_LOG=1 GGML_CUDA_ROUTER_TOPK_SHEXP_DOWN_EXT=0); [ "$rc" = 0 ] || fail "Flash-Next SHEXP_DOWN_EXT=0 census arm failed rc=$rc"
grep -q 'GGML_CUDA_ROUTER_TOPK_SHEXP_DOWN: .* co-launched' "$KEEPOUT/fn_ext_off_cen.log" && ok "SHEXP_DOWN_EXT=0 retains the legacy Q8_0/F32/T4 co-launch" || fail "SHEXP_DOWN_EXT=0 removed the legacy co-launch"
rc=$(run_fn fn_def); [ "$rc" = 0 ] || fail "Flash-Next default text arm failed rc=$rc"
rc=$(run_fn fn_ext0 GGML_CUDA_ROUTER_TOPK_SHEXP_DOWN_EXT=0); [ "$rc" = 0 ] || fail "Flash-Next SHEXP_DOWN_EXT=0 text arm failed rc=$rc"
rc=$(run_fn fn_shexp0 GGML_CUDA_ROUTER_TOPK_SHEXP_DOWN=0); [ "$rc" = 0 ] || fail "Flash-Next SHEXP_DOWN=0 text arm failed rc=$rc"
rc=$(run_fn fn_off GGML_CUDA_ROUTER_TOPK=0); [ "$rc" = 0 ] || fail "Flash-Next ROUTER_TOPK=0 text arm failed rc=$rc"
h1=$(sha "$KEEPOUT/fn_def.log"); h2=$(sha "$KEEPOUT/fn_ext0.log"); h3=$(sha "$KEEPOUT/fn_shexp0.log"); h4=$(sha "$KEEPOUT/fn_off.log")
if [ -n "$h1" ] && [ "$h1" = "$h2" ] && [ "$h1" = "$h3" ] && [ "$h1" = "$h4" ]; then ok "Flash-Next Q4_K_XL MTP-3 default == EXT=0 == SHEXP_DOWN=0 == ROUTER_TOPK=0 text ($h1)"; else fail "Flash-Next Q4_K_XL text differs default=$h1 ext0=$h2 shexp0=$h3 off=$h4"; fi
rc=$(run_fn fn_chk GGML_CUDA_ROUTER_TOPK_SHEXP_CHECK=1 GGML_CUDA_DISABLE_GRAPHS=1); [ "$rc" = 0 ] || fail "Flash-Next check arm failed rc=$rc"
grep -a 'GGML_CUDA_ROUTER_TOPK_SHEXP_CHECK dev 0:' "$KEEPOUT/fn_chk.log" | grep -q 'down 0, router 0' && ok "co-launch check dev 0: 0 mismatched words" || fail "co-launch check dev 0 missing/failed"
grep -a 'GGML_CUDA_ROUTER_TOPK_SHEXP_CHECK dev 1:' "$KEEPOUT/fn_chk.log" | grep -q 'down 0, router 0' && ok "co-launch check dev 1: 0 mismatched words" || fail "co-launch check dev 1 missing/failed"

echo "-- Flash-Next GSQ-RCO-IQ3_S, 2 GPUs -sm tensor --n-cpu-moe $NCMOE_EXT, MTP-3 (512 experts, BF16 router + IQ4_NL/Q8_0 shexp)"
run_ext5(){ # <tag> <extra env...>  (MTP-5: 6-token verify pass, PR #700 wide band)
    local tag=$1; shift
    HIP_VISIBLE_DEVICES="$GPU2" timeout "$TIME_LIMIT" env ROCBLAS_USE_HIPBLASLT=0 GGML_CUDA_SLAB_HEADROOM_MIB=4096 MOE_EXPERT_HEATMAP=load "$@" \
        "$LLAMA_CLI" -m "$MODEL_EXT" -ngl 99 -sm tensor -mg 0 -fa on -c 4096 --n-cpu-moe "$NCMOE_EXT" \
        -p "$PROMPT_FN" -n "$NGEN" --seed 42 --temp 0 --no-display-prompt --single-turn \
        --spec-type draft-mtp -md "$MTP_EXT" -ngld 99 --spec-draft-n-max 5 \
        > "$KEEPOUT/$tag.log" 2>&1
    echo $?
}
run_ext(){ # <tag> <extra env...>
    local tag=$1; shift
    HIP_VISIBLE_DEVICES="$GPU2" timeout "$TIME_LIMIT" env ROCBLAS_USE_HIPBLASLT=0 GGML_CUDA_SLAB_HEADROOM_MIB=4096 MOE_EXPERT_HEATMAP=load "$@" \
        "$LLAMA_CLI" -m "$MODEL_EXT" -ngl 99 -sm tensor -mg 0 -fa on -c 4096 --n-cpu-moe "$NCMOE_EXT" \
        -p "$PROMPT_FN" -n "$NGEN" --seed 42 --temp 0 --no-display-prompt --single-turn \
        --spec-type draft-mtp -md "$MTP_EXT" -ngld 99 --spec-draft-n-max 3 \
        > "$KEEPOUT/$tag.log" 2>&1
    echo $?
}
rc=$(run_ext ext_cen GGML_CUDA_ROUTER_TOPK_LOG=1); [ "$rc" = 0 ] || fail "Flash-Next EXT census arm failed rc=$rc"
grep -q 'n_experts 512 T 4 bf16: folded' "$KEEPOUT/ext_cen.log" && ok "census: 512-expert T=4 BF16 fold fires" || fail "census missing 512-expert T=4 BF16 fold"
grep -q 'n_experts 512 T 1 bf16: folded' "$KEEPOUT/ext_cen.log" && ok "census: 512-expert T=1 BF16 fold fires" || fail "census missing 512-expert T=1 BF16 fold"
grep -q 'GGML_CUDA_ROUTER_TOPK_SHEXP_DOWN: .* co-launched' "$KEEPOUT/ext_cen.log" && ok "census: extension shexp down co-launch fires by default" || fail "census missing extension shexp co-launch line"
rc=$(run_ext ext_shexp_off GGML_CUDA_ROUTER_TOPK_LOG=1 GGML_CUDA_ROUTER_TOPK_SHEXP_DOWN=0); [ "$rc" = 0 ] || fail "Flash-Next EXT SHEXP_DOWN=0 arm failed rc=$rc"
if grep -q 'GGML_CUDA_ROUTER_TOPK_SHEXP_DOWN: .* co-launched' "$KEEPOUT/ext_shexp_off.log"; then fail "EXT SHEXP_DOWN=0 still reported a co-launch"; else ok "EXT SHEXP_DOWN=0 stands the co-launch down"; fi
rc=$(run_ext ext_ext_off_cen GGML_CUDA_ROUTER_TOPK_LOG=1 GGML_CUDA_ROUTER_TOPK_SHEXP_DOWN_EXT=0); [ "$rc" = 0 ] || fail "Flash-Next EXT SHEXP_DOWN_EXT=0 census arm failed rc=$rc"
if grep -q 'GGML_CUDA_ROUTER_TOPK_SHEXP_DOWN: .* co-launched' "$KEEPOUT/ext_ext_off_cen.log"; then fail "EXT SHEXP_DOWN_EXT=0 still reported a co-launch"; else ok "EXT SHEXP_DOWN_EXT=0 stands the extended co-launch down"; fi
rc=$(run_ext ext_def); [ "$rc" = 0 ] || fail "Flash-Next EXT default text arm failed rc=$rc"
rc=$(run_ext ext_ext0 GGML_CUDA_ROUTER_TOPK_SHEXP_DOWN_EXT=0); [ "$rc" = 0 ] || fail "Flash-Next EXT EXT=0 text arm failed rc=$rc"
rc=$(run_ext ext_shexp0 GGML_CUDA_ROUTER_TOPK_SHEXP_DOWN=0); [ "$rc" = 0 ] || fail "Flash-Next EXT SHEXP_DOWN=0 text arm failed rc=$rc"
rc=$(run_ext ext_off GGML_CUDA_ROUTER_TOPK=0); [ "$rc" = 0 ] || fail "Flash-Next EXT ROUTER_TOPK=0 text arm failed rc=$rc"
e1=$(sha "$KEEPOUT/ext_def.log"); e2=$(sha "$KEEPOUT/ext_ext0.log"); e3=$(sha "$KEEPOUT/ext_shexp0.log"); e4=$(sha "$KEEPOUT/ext_off.log")
if [ -n "$e1" ] && [ "$e1" = "$e2" ] && [ "$e1" = "$e3" ] && [ "$e1" = "$e4" ]; then ok "Flash-Next GSQ-RCO-IQ3_S MTP-3 default == EXT=0 == SHEXP_DOWN=0 == ROUTER_TOPK=0 text ($e1)"; else fail "Flash-Next GSQ-RCO-IQ3_S text differs default=$e1 ext0=$e2 shexp0=$e3 off=$e4"; fi
rc=$(run_ext ext_chk GGML_CUDA_ROUTER_TOPK_SHEXP_CHECK=1 GGML_CUDA_DISABLE_GRAPHS=1); [ "$rc" = 0 ] || fail "Flash-Next EXT check arm failed rc=$rc"
grep -a 'GGML_CUDA_ROUTER_TOPK_SHEXP_CHECK dev 0:' "$KEEPOUT/ext_chk.log" | grep -q 'down 0, router 0' && ok "EXT co-launch check dev 0: 0 mismatched words" || fail "EXT co-launch check dev 0 missing/failed"
grep -a 'GGML_CUDA_ROUTER_TOPK_SHEXP_CHECK dev 1:' "$KEEPOUT/ext_chk.log" | grep -q 'down 0, router 0' && ok "EXT co-launch check dev 1: 0 mismatched words" || fail "EXT co-launch check dev 1 missing/failed"
rc=$(run_ext5 ext5_cen GGML_CUDA_ROUTER_TOPK_LOG=1); [ "$rc" = 0 ] || fail "Flash-Next EXT MTP-5 census arm failed rc=$rc"
grep -q 'n_experts 512 T 6 bf16: folded' "$KEEPOUT/ext5_cen.log" && ok "census: 512-expert T=6 BF16 fold fires" || fail "census missing 512-expert T=6 BF16 fold"
rc=$(run_ext5 ext5_wideoff_cen GGML_CUDA_ROUTER_TOPK_LOG=1 GGML_CUDA_VERIFY_FOLDS_WIDE=0); [ "$rc" = 0 ] || fail "Flash-Next EXT MTP-5 wide-off census arm failed rc=$rc"
if grep -qE 'n_experts 512 T (5|6|7|8) .*: folded' "$KEEPOUT/ext5_wideoff_cen.log"; then fail "EXT VERIFY_FOLDS_WIDE=0 still folded a 5..8-token router"; else ok "EXT 512-expert VERIFY_FOLDS_WIDE=0 stands the T=6 fold down"; fi
grep -q 'n_experts 512 T 6 -: plain topk' "$KEEPOUT/ext5_wideoff_cen.log" && ok "EXT wide=0 runs T=6 as plain topk" || fail "EXT wide=0 did not run T=6 as plain topk"
rc=$(run_ext5 ext5_def); [ "$rc" = 0 ] || fail "Flash-Next EXT MTP-5 default text arm failed rc=$rc"
rc=$(run_ext5 ext5_wideoff GGML_CUDA_VERIFY_FOLDS_WIDE=0); [ "$rc" = 0 ] || fail "Flash-Next EXT MTP-5 wide-off text arm failed rc=$rc"
e5_def=$(sha "$KEEPOUT/ext5_def.log"); e5_off=$(sha "$KEEPOUT/ext5_wideoff.log")
if [ -n "$e5_def" ] && [ "$e5_def" = "$e5_off" ]; then ok "EXT MTP-5 default == VERIFY_FOLDS_WIDE=0 text ($e5_def)"; else fail "EXT MTP-5 text differs default=$e5_def wideoff=$e5_off"; fi

if [ "$FAULTS" = 1 ] && [ -x "$REPO_DIR/scripts/check-gpu-faults.sh" ]; then
    if timeout 120 bash "$REPO_DIR/scripts/check-gpu-faults.sh" --since "$GATE_SINCE_TS" >/dev/null 2>&1; then ok "no GPU fault in gate window"; else fail "GPU fault in gate window"; fi
fi
echo
if [ "$fails" -ne 0 ]; then echo "RESULT: FAIL ($fails failure(s); logs in $KEEPOUT)"; exit 1; fi
echo "RESULT: PASS (logs in $KEEPOUT)"
