#!/usr/bin/env bash
# The Qwen4-35B-A3B GDN fold gate (r465, contributor PR #444) -- gate 62.
#
# WHY THIS EXISTS
#   r465 folds three launches out of a qwen4exp GDN layer, and NONE of them is visible to a text hash when it
#   silently stops matching (it just runs the chain again), while a *wrong* fold is a plausible shift that
#   only a bit-identity arm sees.  The existing GDN gates do not reach them: `gate-gdn-epi.sh` drives the
#   merged `ssm_beta_alpha` gate / beta launch (Q8_0 / F32 / K-quant arms), not the conv + gate / beta one
#   launch that r465 adds on top of it, and `gate-gdn-norm-gate.sh` drives the SILU models' norm + gate fold,
#   not the SIGMOID one the GDN *launch* now produces.
#
# WHAT IT CHECKS
#   HARD  * `convgd` arm: with `GGML_CUDA_GDN_EPI_LOG=1` the DEFAULT arm must log
#           `gdn_epi: conv + gate_beta_merged one launch` at the decode width, and
#           `GGML_CUDA_FUSE_GDN_CONV_GATE_BETA=0` must NOT log it while still logging the plain
#           `gdn_epi: gate_beta_merged` line -- ON and OFF are each other's non-vacuity check.
#           Requires a qwen4exp GGUF whose `ssm_beta_alpha` is BF16 (the fold's only arm: a Q8_0 gate / beta
#           weight keeps the mmvq launch and the default arm logs the Q8_0 merged line instead).
#   HARD  * `ng` arm: with `GGML_CUDA_GDN_NG_LOG=1` the DEFAULT arm must log `gdn_ng: <node> tokens N heads H`
#           at the decode width, and `GGML_CUDA_FUSE_GDN_NG=0` must log nothing -- a fold that declines is the
#           defect this arm exists for.
#   HARD  * per arm and per ubatch (2, 4, 512: the verify band, its 8-token neighbour and the prefill band)
#           the ON text is byte-identical to the OFF text.  Both folds keep the arithmetic, so the oracle is
#           byte identity, not a tolerance.  There is no `-ub 1` llama-cli arm: `llama-cli -b 1` aborts in
#           `common.cpp`'s `get_sub_batch` (pre-existing, see `gate-gdn-norm-gate.sh`).
#   HARD  * no abort, and `scripts/check-gpu-faults.sh` clean over this gate's own window.
#   INFO  * generation t/s per arm, so the win is visible in the record -- NOT gated on.
#
# WHAT IT CANNOT FORCE
#   (a) The fold's allocator holds: `ggml_cuda_gdn_conv_norm_hold_until` / `..._gate_beta_hold_until` are
#       layout decisions, so this gate sees their effect (the mechanism firing on a box where the allocator
#       would otherwise have moved the outputs) but not the hold itself; the kill-switch arms
#       (`GGML_CUDA_GDN_CONV_NORM_HOLD=0`) are the A/B for that.
#   (b) gfx1151 / gfx1100 / NVIDIA: no runner here.  The PR's own gfx1100 arm was 2.6 % on the Q4_K_M class;
#       a halo arm is owed before the release record calls the win reproduced.
#
# Usage:
#   ./gate-gdn-folds.sh [--no-faults] [--keep]
#
# Environment:
#   BUILD_DIR     llama.cpp build tree            (default: ~/llama.cpp/build-rocm)
#   LLAMA_CLI     llama-cli                       (default: $BUILD_DIR/bin/llama-cli)
#   MODEL_BF16    merged-BF16-ssm_beta_alpha GGUF (default: the r465 re-quant, Q8_0-bf16ba)
#   MODEL_Q8      qwen4exp GGUF with a Q8_0 merged weight (default: Qwen4-35B-A3B Q8_0)
#   UB_LIST       text sweep                      (default: "2 4 512")
#   NGEN          generated tokens                (default: 40)
#   GPU           HIP_VISIBLE_DEVICES             (default: 0)
#   CONVGB_ARM=0 / NG_ARM=0                       skip that arm
#   TIME_LIMIT    per llama-cli timeout           (default: 1200 s)
#   KEEPOUT       dir for the logs                (default: mktemp -d)
set -uo pipefail

REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
BUILD_DIR="${BUILD_DIR:-$HOME/llama.cpp/build-rocm}"
LLAMA_CLI="${LLAMA_CLI:-$BUILD_DIR/bin/llama-cli}"
MODEL_BF16="${MODEL_BF16:-/llm/models/Qwen4/35B-A3B/Q8_0-bf16ba/Qwen4-35B-A3B-Q8_0-bf16ba.gguf}"
MODEL_Q8="${MODEL_Q8:-/llm/models/Qwen4/35B-A3B/Q8_0/Qwen4-35B-A3B-Q8_0-00001-of-00002.gguf}"
UB_LIST="${UB_LIST:-2 4 512}"
NGEN="${NGEN:-40}"
PROMPT="${PROMPT:-The capital of France is Paris, and the capital of Germany is Berlin. Explain, in a few sentences, why river crossings decided where the first cities of Europe were built.}"
GPU="${GPU:-0}"
DEVS="${DEVS:-ROCm0}"
SM="${SM:-}"
TIME_LIMIT="${TIME_LIMIT:-1200}"
KEEPOUT="${KEEPOUT:-$(mktemp -d)}"
CONVGB_ARM="${CONVGB_ARM:-1}"
NG_ARM="${NG_ARM:-1}"
FAULTS=1
KEEP=0
for arg in "$@"; do
    case "$arg" in
        --no-faults) FAULTS=0 ;;
        --keep)      KEEP=1 ;;
        -h|--help)   sed -n '2,60p' "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//'; exit 0 ;;
        *) echo "gate-gdn-folds: unknown argument: $arg" >&2; exit 2 ;;
    esac
done
GATE_SINCE_TS="$(date -d '-1 second' '+%Y-%m-%d %H:%M:%S' 2>/dev/null || true)"
mkdir -p "$KEEPOUT"

FAIL=0
fail() { echo "FAIL  $*"; FAIL=1; }
ok()   { echo "ok    $*"; }
skip() { echo "SKIP  $*"; }

[ -x "$LLAMA_CLI" ] || { echo "gate-gdn-folds: no llama-cli at $LLAMA_CLI" >&2; exit 2; }

# one arm: tag, ubatch, extra env assignments; prints the log path
run_arm() {
    local tag=$1 ub=$2; shift 2
    local log="$KEEPOUT/$tag-ub$ub"
    HIP_VISIBLE_DEVICES="$GPU" timeout "$TIME_LIMIT" env "$@" "$LLAMA_CLI" -m "${MODEL_ARM}" -ngl 99 \
        -dev "$DEVS" ${SM:+-sm "$SM"} -fa on -c 4096 -b 4096 -ub "$ub" -n "$NGEN" -t 15 --temp 0 --single-turn \
        --no-display-prompt -p "$PROMPT" > "$log.log" 2> "$log.err"
    local rc=$?
    [ $rc -eq 0 ] || fail "$tag ub$ub: llama-cli exit $rc"
    echo "$log"
}

text_sha() { python3 "$REPO_DIR/scripts/extract-generated.py" "$1.log" 2>/dev/null | awk '{print $3}'; }
tps()      { grep -o "Generation: [0-9.]*" "$1.log" | tail -1 | awk '{print $2}'; }

arm_convgd() {
    local model=$1 label=$2
    echo "-- conv + merged gate / beta one launch ($label)"
    MODEL_ARM="$model"
    local on off
    on=$(run_arm "convgd-on-$label" 2 GGML_CUDA_GDN_EPI_LOG=1)
    off=$(run_arm "convgd-off-$label" 2 GGML_CUDA_GDN_EPI_LOG=1 GGML_CUDA_FUSE_GDN_CONV_GATE_BETA=0)
    grep -q "gdn_epi: conv + gate_beta_merged one launch" "$on.err" \
        && ok "ON arm logs the conv + gate_beta one launch" \
        || fail "ON arm did NOT log 'conv + gate_beta_merged one launch' (the fold declined: this is the defect)"
    grep -q "gdn_epi: conv + gate_beta_merged one launch" "$off.err" \
        && fail "OFF arm also logged the conv + gate_beta one launch (the switch is vacuous)" \
        || ok "OFF arm leaves the fold off"
    grep -q "gdn_epi: gate_beta_merged" "$off.err" \
        && ok "OFF arm still runs the plain merged launch (the arm is not vacuous)" \
        || fail "OFF arm logged no merged gate / beta launch at all (the model does not reach this fold)"
    local ub sha_on sha_off
    for ub in $UB_LIST; do
        MODEL_ARM="$model"
        on=$(run_arm "convgd-ts-on-$label" "$ub")
        off=$(run_arm "convgd-ts-off-$label" "$ub" GGML_CUDA_FUSE_GDN_CONV_GATE_BETA=0)
        sha_on=$(text_sha "$on"); sha_off=$(text_sha "$off")
        if [ -n "$sha_on" ] && [ "$sha_on" = "$sha_off" ]; then
            ok "ub$ub text identical on/off ($sha_on, $(tps "$on") t/s on)"
        else
            fail "ub$ub text differs: on=${sha_on:-none} off=${sha_off:-none}"
        fi
    done
}

arm_ng() {
    local model=$1 label=$2
    echo "-- the GDN output norm produced by the GDN launch ($label)"
    MODEL_ARM="$model"
    local on off
    on=$(run_arm "ng-on-$label" 2 GGML_CUDA_GDN_NG_LOG=1)
    off=$(run_arm "ng-off-$label" 2 GGML_CUDA_GDN_NG_LOG=1 GGML_CUDA_FUSE_GDN_NG=0)
    grep -q "gdn_ng: " "$on.err" \
        && ok "ON arm logs the GDN-launch norm ($(grep -o 'gdn_ng: .*' "$on.err" | head -1))" \
        || fail "ON arm logged no 'gdn_ng:' line (the fold declined: this is the defect)"
    grep -q "gdn_ng: " "$off.err" \
        && fail "OFF arm also logged 'gdn_ng:' (the switch is vacuous)" \
        || ok "OFF arm leaves the fold off"
    local ub sha_on sha_off
    for ub in $UB_LIST; do
        MODEL_ARM="$model"
        on=$(run_arm "ng-ts-on-$label" "$ub")
        off=$(run_arm "ng-ts-off-$label" "$ub" GGML_CUDA_FUSE_GDN_NG=0)
        sha_on=$(text_sha "$on"); sha_off=$(text_sha "$off")
        if [ -n "$sha_on" ] && [ "$sha_on" = "$sha_off" ]; then
            ok "ub$ub text identical on/off ($sha_on, $(tps "$on") t/s on)"
        else
            fail "ub$ub text differs: on=${sha_on:-none} off=${sha_off:-none}"
        fi
    done
}

if [ "$CONVGB_ARM" = 1 ]; then
    if [ ! -f "$MODEL_BF16" ]; then
        skip "convgd: no merged-BF16-ssm_beta_alpha GGUF at $MODEL_BF16 (the fold's only arm; MODEL_BF16=...)"
    else
        arm_convgd "$MODEL_BF16" "bf16ba"
    fi
fi
if [ "$NG_ARM" = 1 ]; then
    [ -f "$MODEL_Q8" ] && arm_ng "$MODEL_Q8" "q8" || skip "ng: no model at $MODEL_Q8"
fi

if [ "$FAULTS" = 1 ]; then
    logs=(); for f in "$KEEPOUT"/*.log; do logs+=(--log "$f"); done
    if bash "$REPO_DIR/scripts/check-gpu-faults.sh" --since "$GATE_SINCE_TS" "${logs[@]}" >/dev/null 2>&1; then
        ok "no GPU fault in this gate's logs / journal window"
    else
        fail "a GPU fault was found in this gate's window (run check-gpu-faults.sh by hand)"
    fi
fi

echo
if [ $FAIL -ne 0 ]; then
    echo "RESULT: FAIL (logs in $KEEPOUT)"
    exit 1
fi
echo "RESULT: PASS (logs in $KEEPOUT)"
[ "$KEEP" = 1 ] || echo "        (rerun with --keep to inspect; the dir is left in place either way)"
