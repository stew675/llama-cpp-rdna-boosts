#!/usr/bin/env bash
# The GDN MTP verify-step launch folds gate (gate 70, contributor PR #534, register @briansp2020).
#
# WHY THIS EXISTS
#   On the rs_replay path with --spec-type draft-mtp a GDN layer's verify step ran several
#   small launches around the short conv: the transposing CONT, the history/window gathers,
#   the tail store, the gate/beta projection chain, the pending-input gathers and the output
#   gated norm.  The eight folds of PR #534 move them into the window-form conv launch (and
#   the GDN launch's norm finisher).  Each is bit-identical, so a text hash cannot see a fold
#   that silently stops matching, and a wrong overlap/lifetime rule is a plausible shift only
#   a mechanism+census+bit-identity arm sees.
#
# WHAT IT CHECKS
#   HARD (Qwen4, draft-mtp): the -lv 4 census must report gdn_conv_row folded >0,
#   gdn_front_gb folded >0 with gather batches copied >0, and a verify-width
#   (tokens > 1) gdn_ng: line; each kill switch must stand its own fold down
#   (WIN/TAIL/ROW, FRONT_Q8GB, FRONT_Q8GB_ROWS, NG_REPLAY -- the last one only governs
#   the verify-width replay scan, so the decode tokens 1 line legitimately remains) --
#   two arms that both fire are the same arm; the default and all-switches-off
#   greedy texts (no -lv on a text arm) must be one hash.
#   HARD (Flash-Next, 2 GPUs -sm tensor, draft-mtp, optional when the model is present): the
#   F32 arms must fire (gdn_front_gb folded/copied >0), FRONT_GB_ROWS=0 must drop the copied
#   count to 0, FRONT_GB=0 must drop the fold to 0, and the default/all-off texts must match.
#   HARD: no abort; check-gpu-faults.sh clean over the gate's window.
#
# Usage: ./gate-gdn-verify-folds.sh [--no-faults]
# Env: BUILD_DIR, LLAMA_CLI, MODEL_Q4, GPU, F32_MODEL, F32_MTP, F32_GPUS, F32_NCMOE,
#      NGEN, F32_NGEN, KEEPOUT, TIME_LIMIT, F32_ARM
set -uo pipefail
REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
BUILD_DIR="${BUILD_DIR:-$HOME/llama.cpp/build-rocm}"
LLAMA_CLI="${LLAMA_CLI:-$BUILD_DIR/bin/llama-cli}"
MODEL_Q4="${MODEL_Q4:-/llm/models/Qwen4/35B-A3B/Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf}"
F32_MODEL="${F32_MODEL:-/llm/models/Qwen3.8/Flash-Next/IQ4_XS/Qwen3.8-Flash-Next-UD-IQ4_XS-00001-of-00004.gguf}"
F32_MTP="${F32_MTP:-/llm/models/Qwen3.8/Flash-Next/IQ4_XS/mtp-Qwen3.8-Flash-Next-shared-Q4_K_M.gguf}"
GPU="${GPU:-0}"
F32_GPUS="${F32_GPUS:-0,1}"
F32_NCMOE="${F32_NCMOE:-24}"
NGEN="${NGEN:-32}"
F32_NGEN="${F32_NGEN:-16}"
F32_ARM="${F32_ARM:-1}"
KEEPOUT="${KEEPOUT:-$(mktemp -d)}"
TIME_LIMIT="${TIME_LIMIT:-900}"
FAULTS=1
for a in "$@"; do case "$a" in --no-faults) FAULTS=0;; -h|--help) sed -n '2,/^set -uo/p' "$0" | sed 's/^# \{0,1\}//; /^set -uo/d'; exit 0;; *) echo "unknown option: $a" >&2; exit 2;; esac; done
mkdir -p "$KEEPOUT"
GATE_SINCE_TS="$(date -d '-1 second' '+%Y-%m-%d %H:%M:%S' 2>/dev/null || true)"
fails=0; skips=0
fail(){ echo "FAIL  $*"; fails=$((fails+1)); }
ok(){ echo "ok    $*"; }
skip(){ echo "SKIP  $*"; skips=$((skips+1)); }
[ -x "$LLAMA_CLI" ] || { echo "ERROR: no llama-cli at $LLAMA_CLI" >&2; exit 2; }
OFF="GGML_CUDA_GDN_CONV_REPLAY_WIN=0 GGML_CUDA_GDN_CONV_REPLAY_TAIL=0 GGML_CUDA_GDN_CONV_REPLAY_ROW=0 GGML_CUDA_GDN_FRONT_GB=0 GGML_CUDA_GDN_NG_REPLAY=0 GGML_CUDA_GDN_FRONT_Q8GB=0 GGML_CUDA_GDN_FRONT_Q8GB_ROWS=0 GGML_CUDA_GDN_FRONT_GB_ROWS=0"
sha(){ python3 "$REPO_DIR/scripts/extract-generated.py" "$1" 2>/dev/null | awk '{print $3}'; }
run_q4(){
    local tag=$1 n=$2 verbose=$3; shift 3
    local log="$KEEPOUT/$tag"; local v=(); [ "$verbose" = 1 ] && v=(-lv 4)
    ( export HIP_VISIBLE_DEVICES="$GPU" ROCBLAS_USE_HIPBLASLT=0
      env "$@" timeout "$TIME_LIMIT" "$LLAMA_CLI" -m "$MODEL_Q4" -ngl 99 -fa on -c 4096 -b 2048 -ub 512 \
        --spec-type draft-mtp --spec-draft-n-max 3 -n "$n" --temp 0 --seed 42 --single-turn --no-display-prompt \
        -p "The capital of France is Paris, and the capital of Germany is Berlin." "${v[@]}" ) > "$log" 2>&1
    echo "$log"
}
cen_q4(){ # tag ENV... -> prints "<row_folded> <fgb_folded> <fgb_copied> <ng>"
    local tag=$1; shift
    local log; log=$(run_q4 "cen-$tag" 8 1 GGML_CUDA_GDN_CONV_REPLAY_ROW_LOG=1 GGML_CUDA_GDN_FRONT_GB_LOG=1 GGML_CUDA_GDN_NG_LOG=1 "$@")
    grep -q 'gdn_conv_row:' "$log" || echo "NO_ROW_LOG"
    local rf ff fc ng
    rf=$(grep 'gdn_conv_row:' "$log" | sed -n 's/.*: \([0-9][0-9]*\) folded.*/\1/p' | sort -n | tail -1); rf=${rf:-0}
    ff=$(grep 'gdn_front_gb:' "$log" | sed -n 's/.*: \([0-9][0-9]*\) folded.*/\1/p' | sort -n | tail -1); ff=${ff:-0}
    fc=$(grep 'gdn_front_gb:' "$log" | sed -n 's/.*, \([0-9][0-9]*\) gather batches copied.*/\1/p' | sort -n | tail -1); fc=${fc:-0}
    ng=$(grep -cE 'gdn_ng: .* tokens ([2-9]|[1-9][0-9]+) ' "$log")
    echo "$log $rf $ff $fc $ng"
}
if [ ! -f "$MODEL_Q4" ]; then echo "ERROR: no Qwen4 model at $MODEL_Q4" >&2; exit 2; fi
echo "==> GDN MTP verify-step launch folds gate (PR #534)"
echo "    cli=$LLAMA_CLI model=$MODEL_Q4 logs=$KEEPOUT"
read -r log rf ff fc ng < <(cen_q4 default X=1)
[ "$rf" -gt 0 ] && ok "row fold fired (max folded=$rf)" || fail "row fold did not fire ($log)"
[ "$ff" -gt 0 ] && ok "front Q8_0 gate/beta fold fired (max folded=$ff)" || fail "front Q8_0 fold did not fire ($log)"
[ "$fc" -gt 0 ] && ok "pending-input gathers copied by the conv launch ($fc)" || fail "pending gathers were not copied ($log)"
[ "$ng" -gt 0 ] && ok "GDN launch produced the gated norm (gdn_ng lines=$ng)" || fail "gdn_ng line absent ($log)"
check_zero(){ local name=$1 envv=$2 field=$3; local l rf ff fc ng; read -r l rf ff fc ng < <(cen_q4 "$name" "$envv"); local v; case "$field" in row) v=$rf;; fgb) v=$ff;; copied) v=$fc;; ng) v=$ng;; esac; [ "$v" = 0 ] && ok "$name: $field dropped to 0 (switch is real)" || fail "$name: $field=$v (expected 0; switch vacuous or fold leaked) $l"; }
check_zero win0 GGML_CUDA_GDN_CONV_REPLAY_WIN=0 row
check_zero tail0 GGML_CUDA_GDN_CONV_REPLAY_TAIL=0 row
check_zero row0 GGML_CUDA_GDN_CONV_REPLAY_ROW=0 row
check_zero q8gb0 GGML_CUDA_GDN_FRONT_Q8GB=0 fgb
check_zero rows0 GGML_CUDA_GDN_FRONT_Q8GB_ROWS=0 copied
check_zero ng0 GGML_CUDA_GDN_NG_REPLAY=0 ng
log_on=$(run_q4 text-on "$NGEN" 0 X=1); log_off=$(run_q4 text-off "$NGEN" 0 $OFF)
h_on=$(sha "$log_on"); h_off=$(sha "$log_off")
if [ -n "$h_on" ] && [ "$h_on" = "$h_off" ]; then ok "Qwen4 MTP text identical default == all switches off ($h_on)"; else fail "Qwen4 text differs: on=${h_on:-none} off=${h_off:-none}"; fi
# Optional F32 arm (separate F32 ssm_alpha/beta, Flash-Next 2x tensor)
if [ "$F32_ARM" = 1 ]; then
    if [ ! -f "$F32_MODEL" ] || [ ! -f "$F32_MTP" ]; then
        skip "F32 arm: model or MTP head not present ($F32_MODEL)"
    else
        run_f32(){
            local tag=$1 n=$2 verbose=$3; shift 3
            local log="$KEEPOUT/$tag"; local v=(); [ "$verbose" = 1 ] && v=(-lv 4)
            ( export HIP_VISIBLE_DEVICES="$F32_GPUS" ROCBLAS_USE_HIPBLASLT=0 MOE_EXPERT_HEATMAP=load
              env "$@" timeout "$TIME_LIMIT" "$LLAMA_CLI" -m "$F32_MODEL" -md "$F32_MTP" -ngl 99 -sm tensor \
                --n-cpu-moe "$F32_NCMOE" -fa on -c 4096 -b 2048 -ub 512 --spec-type draft-mtp --spec-draft-n-max 3 \
                -n "$n" --temp 0 --seed 42 --single-turn --no-display-prompt \
                -p "The capital of France is Paris, and the capital of Germany is Berlin." "${v[@]}" ) > "$log" 2>&1
            echo "$log"
        }
        cen_f32(){ local tag=$1; shift; local log; log=$(run_f32 "cenf32-$tag" 8 1 GGML_CUDA_GDN_FRONT_GB_LOG=1 "$@"); local ff fc; ff=$(grep 'gdn_front_gb:' "$log" | sed -n 's/.*: \([0-9][0-9]*\) folded.*/\1/p' | sort -n | tail -1); ff=${ff:-0}; fc=$(grep 'gdn_front_gb:' "$log" | sed -n 's/.*, \([0-9][0-9]*\) gather batches copied.*/\1/p' | sort -n | tail -1); fc=${fc:-0}; echo "$log $ff $fc"; }
        read -r l ff fc < <(cen_f32 default X=1)
        [ "$ff" -gt 0 ] && ok "F32 front gate/beta fold fired (folded=$ff)" || fail "F32 front fold did not fire ($l)"
        [ "$fc" -gt 0 ] && ok "F32 pending gathers copied ($fc)" || fail "F32 pending gathers not copied ($l)"
        read -r l ffa0 fca0 < <(cen_f32 gb0 GGML_CUDA_GDN_FRONT_GB=0)
        [ "$ffa0" = 0 ] && ok "FRONT_GB=0 stands the F32 fold down" || fail "FRONT_GB=0: folded=$ffa0 (switch vacuous) $l"
        read -r l ffr0 fcr0 < <(cen_f32 rows0 GGML_CUDA_GDN_FRONT_GB_ROWS=0)
        [ "$ffr0" -gt 0 ] && [ "$fcr0" = 0 ] && ok "FRONT_GB_ROWS=0 keeps the fold and drops copied to 0" || fail "FRONT_GB_ROWS=0: folded=$ffr0 copied=$fcr0 $l"
        log_on=$(run_f32 text-on "$F32_NGEN" 0 X=1); log_off=$(run_f32 text-off "$F32_NGEN" 0 $OFF)
        h_on=$(sha "$log_on"); h_off=$(sha "$log_off")
        if [ -n "$h_on" ] && [ "$h_on" = "$h_off" ]; then ok "Flash-Next MTP text identical default == all switches off ($h_on)"; else fail "Flash-Next text differs: on=${h_on:-none} off=${h_off:-none}"; fi
    fi
fi
if [ "$FAULTS" = 1 ] && [ -x "$REPO_DIR/scripts/check-gpu-faults.sh" ]; then
    if [ -n "$GATE_SINCE_TS" ]; then
        if bash "$REPO_DIR/scripts/check-gpu-faults.sh" --since "$GATE_SINCE_TS" >/dev/null 2>&1; then ok "no GPU fault in gate window"; else fail "GPU fault in gate window"; fi
    fi
fi
echo
if [ "$fails" -ne 0 ]; then echo "RESULT: FAIL (logs in $KEEPOUT)"; exit 1; fi
if [ "$skips" -ne 0 ]; then echo "RESULT: PASS with $skips SKIP (logs in $KEEPOUT)"; exit 2; fi
echo "RESULT: PASS (logs in $KEEPOUT)"
