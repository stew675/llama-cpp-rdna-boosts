#!/usr/bin/env bash
# The PLE depthwise-conv fold's identity gate (block 0007, r441; contributor PR #437).
#
# WHY THIS EXISTS
#   A qwen4exp PLE layer builds
#       CONCAT(state | x^T) -> 4 dilated tap CONTs -> MUL/ADD chain -> SILU
#   and the CUDA backend replaces that window with one kernel (`ple-conv.cu`: `write_tail` fills the concat's
#   tail at the CONCAT node, `ggml_cuda_ple_conv_direct` runs the taps + SILU from `state`/`x`).  The
#   matcher is `ple_conv_check`.  The gate's reference arm is the PLE-only off arm: the shared
#   `GGML_CUDA_DISABLE_CONV_FUSION=1` switch stands down the GDN conv fold too (gdn-conv.cu), and on a
#   GDN-hybrid model a numeric difference there can flip a greedy near-tie and read as a PLE fold
#   mismatch (r707, campaign R6: `GGML_CUDA_FUSE_GDN_CONV_DECODE=0`/`_NORM=0` moved a Flash-Next text
#   while both PLE switches did not, and a ub1 GDN point reads KLD 0.000601 / 98.810 % against the
#   chain).  This gate only asks about the PLE fold, so its reference uses `GGML_CUDA_PLE_CONV_MIN_T`
#   at a value the short prompt can never reach -- the full unfused PLE conv chain, with the GDN conv
#   folds left at their defaults in both arms.
#
#   r441 (contributor PR #437) widens the fold in two ways that a text hash CANNOT see, which is why this
#   gate exists rather than relying on a coherence arm:
#     * `from_concat` -- on the Qwen4-35B-A3B graph the conv-state update CPY writes the state buffer
#       before the first tap, so the matcher declined (the kernel would read the NEW state as history).
#       When that is the only hazard the match now reads its window from the CONCAT instead (the tail
#       writer fills the whole concat, before the state CPY in graph order), with the same zero bound.
#     * the `T >= 256` limit is gone (`GGML_CUDA_PLE_CONV_MIN_T`, default 1), so DECODE takes the fold.
#       The limit was prefill-only by accident, not for correctness, and the zero guard covers T < H + 1.
#   Both are bit-identical by construction (same per-element `ple_mul_rn`/`ple_add_rn`, same silu), so:
#
# WHAT IT CHECKS (per device arm)
#   HARD  * the fused arm really fired: with `GGML_CUDA_CONV_DEBUG=1` its log carries `PLE_CONV_DIRECT`
#           (a -lv-free run: the line is a direct stderr write, not a llama log record).
#   HARD  * the reference arm (`GGML_CUDA_PLE_CONV_MIN_T=2147483647`, PLE-only: the fold declines at every
#           T) does NOT carry it -- otherwise both arms ran the same path and the comparison below is
#           vacuous.
#   HARD  * the fused text == the reference text, byte for byte, and both are run-to-run STABLE over
#           `RUNS >= 3` repeats per arm.  The conv-fold class has a documented run-to-run instability on a
#           multi-device split (`MANIFESTS.md` gate 16, TODO #75), so a single repeat is not evidence.
#   HARD  * `GGML_CUDA_PLE_CONV_FROM_CONCAT=0` (the pre-r441 matcher) reproduces the reference text AND
#           does not fire at this shape -- the non-vacuity of the new mode: it is what opened the decode
#           graph, so at a short prompt there is nothing left to match.
#   HARD  * `GGML_CUDA_PLE_CONV_MIN_T=256` (the pre-r441 limit) reproduces the reference text and does not
#           fire either -- the non-vacuity of the minimum-T change.
#   INFO  * the mechanism line's own shape (`C= T= H= ... tail_from=`) is echoed, so a future re-shape of
#           the graph is visible in the record.
#
#   The prompt is deliberately short (`NGEN` tokens): at a >256-token prefill the pre-r441 limit was not
#   the blocker, so a long arm would make both switch arms fire and prove nothing.
#
# Usage:
#   ./gate-ple-conv.sh [--no-faults]
# Environment:
#   MODEL        a qwen4exp GGUF whose PLE conv reaches the fold (default: the local Qwen4-35B-A3B Q8_0)
#   LLAMA_CLI    llama-cli          (default: ~/llama.cpp/build-rocm/bin/llama-cli)
#   GPU          HIP_VISIBLE_DEVICES for the single-device default arm (default: 0)
#   ARMS         device arms, `<devices>[:tensor|layer]`, space separated (default: derived from the box)
#   RUNS         repeats per fused/reference arm (default: 3, never below 2)
#   NGEN         generated tokens    (default: 64)
#   CTX          context size        (default: 8192)
#   PROMPT       the prompt string   (default: below)
#   EXTRA_ARGS   extra llama-cli args (default: -ngl 99 -fa on)
#   KEEPOUT      dir for the logs    (default: mktemp -d)
#   TIME_LIMIT   per-run timeout     (default: 1800 s)
#   --no-faults  skip the kernel-journal fault check
set -uo pipefail

REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
LLAMA_CLI="${LLAMA_CLI:-$HOME/llama.cpp/build-rocm/bin/llama-cli}"
MODEL="${MODEL:-/llm/models/Qwen4/35B-A3B/Q8_0/Qwen4-35B-A3B-Q8_0-00001-of-00002.gguf}"
GPU="${GPU:-0}"
RUNS="${RUNS:-3}"
NGEN="${NGEN:-64}"
CTX="${CTX:-8192}"
PROMPT="${PROMPT:-Write a short paragraph about the Eiffel Tower.}"
EXTRA_ARGS="${EXTRA_ARGS:--ngl 99 -fa on}"
KEEPOUT="${KEEPOUT:-$(mktemp -d)}"
TIME_LIMIT="${TIME_LIMIT:-1800}"

FAULTS=1
for a in "$@"; do
    case "$a" in
        --no-faults) FAULTS=0 ;;
        -h|--help)   sed -n '2,/^set -uo/p' "$0" | sed 's/^# \{0,1\}//; /^set -uo/d'; exit 0 ;;
        *) echo "unknown option: $a" >&2; exit 2 ;;
    esac
done

# The expert-cache residency prior is an INPUT to greedy text (GREEDY-PURITY.md §89): a host-expert MoE
# arm that lets the heat map learn writes a new state at exit, so the next fresh process reads a
# different prior and the "bit-identical" arms disagree for a reason unrelated to the PLE conv fold.
# Pin the frozen load (the same pin gate-hc-fusions.sh / gate-prefill-logits.sh carry) unless the caller
# overrides it deliberately.
export MOE_EXPERT_HEATMAP="${MOE_EXPERT_HEATMAP:-load}"

# PLE-only off arm (see the header): the GDN conv fold is deliberately NOT disabled here.
PLE_OFF_ENV="${PLE_OFF_ENV:-GGML_CUDA_PLE_CONV_MIN_T=2147483647}"

[ "$RUNS" -ge 2 ] || { echo "ERROR: RUNS must be >= 2 (a single repeat is not evidence for this class)" >&2; exit 2; }
[ -x "$LLAMA_CLI" ] || { echo "ERROR: no llama-cli at $LLAMA_CLI" >&2; exit 2; }
[ -f "$MODEL" ] || { echo "ERROR: no model at $MODEL" >&2; exit 2; }
mkdir -p "$KEEPOUT"

GATE_SINCE_TS="$(date -d '-1 second' '+%Y-%m-%d %H:%M:%S' 2>/dev/null || true)"
fails=0
note() { echo "    $*"; }
fail() { echo "FAIL: $*"; fails=$((fails + 1)); }

# device arms: this family's GGUFs are big (the default model is a 57 GiB Q8_0), so a multi-card box takes
# every split it can hold and a single-card box takes the one arm it has.  ARMS overrides.
# Count the SERVED devices (the r401 arch filter drops an unserved device such as fingon's gfx1036 iGPU from
# the table, issue #401): /sys/class/drm/card* counts every PCI card, which put a phantom second device into
# the arm labels on a single-gfx1100 box (both arms still ran on the one served card -- misleading, not a
# defect; campaign R6b).  Fall back to the DRM card count only if the CLI table is unavailable.
if [ -z "${ARMS:-}" ]; then
    n="$(env -u HIP_VISIBLE_DEVICES -u ROCR_VISIBLE_DEVICES HSA_DISABLE_COREDUMP_ON_EXCEPTION=1 \
         timeout 60 "$LLAMA_CLI" --list-devices 2>/dev/null | grep -cE '^[[:space:]]*ROCm[0-9]+:')"
    if ! [ "${n:-0}" -ge 1 ] 2>/dev/null; then
        n="$(ls /sys/class/drm 2>/dev/null | grep -cE '^card[0-9]+$' || echo 1)"
    fi
    if   [ "$n" -ge 3 ]; then ARMS="$GPU,1:tensor $GPU,1,2:tensor $GPU,1,2:layer"
    elif [ "$n" -eq 2 ]; then ARMS="$GPU,1:tensor $GPU,1:layer"
    else                     ARMS="$GPU"
    fi
fi

echo "==> PLE conv fold gate (block 0007, r441)"
echo "    cli=$LLAMA_CLI"
echo "    model=$MODEL"
echo "    arms='$ARMS'  runs=$RUNS  ngen=$NGEN  ctx=$CTX  extra='$EXTRA_ARGS'  served=${n:-override}"
echo "    ROCBLAS_USE_HIPBLASLT=0 MOE_EXPERT_HEATMAP=$MOE_EXPERT_HEATMAP  reference='$PLE_OFF_ENV'"
echo "    logs=$KEEPOUT"

run() { # TAG DEVICES SPLIT DEBUG PROMPT_N ENV...  -> prints "<chars> chars sha=<12>"
    local tag="$1" devs="$2" split="$3" dbg="$4" n="$5"; shift 5
    local log="$KEEPOUT/$tag.log"
    local split_args=()
    [ -n "$split" ] && split_args=(-sm "$split")
    ( export HIP_VISIBLE_DEVICES="$devs" ROCBLAS_USE_HIPBLASLT=0
      [ "$dbg" = 1 ] && export GGML_CUDA_CONV_DEBUG=1
      env "$@" timeout "$TIME_LIMIT" "$LLAMA_CLI" -m "$MODEL" "${split_args[@]}" $EXTRA_ARGS \
          -c "$CTX" -p "$PROMPT" -n "$n" --seed 42 --temp 0 \
          --no-display-prompt --single-turn ) > "$log" 2>&1
    local rc=$?
    local out
    out="$(python3 "$REPO_DIR/scripts/extract-generated.py" "$log" 2>/dev/null)"
    [ -n "$out" ] || out="FAILED rc=$rc"
    echo "$out"
}
sha_of()  { echo "$1" | awk '{print $3}' | sed 's/sha=//'; }
chars_of(){ echo "$1" | awk '{print $1}'; }
failed()  { case "$1" in FAILED*) return 0 ;; *) return 1 ;; esac; }
direct_ran() { grep -q 'PLE_CONV_DIRECT ' "$1"; }

for arm in $ARMS; do
    devs="${arm%%:*}"; split=""
    case "$arm" in *:*) split="${arm##*:}" ;; esac
    atag="$(echo "${devs}${split:+_$split}" | tr ',' '_')"
    echo
    echo "-- arm $devs${split:+ -sm $split}"

    # 1. mechanism: the fused arm fires, the reference arm does not
    r="$(run "mech-on-$atag"  "$devs" "$split" 1 8)"
    failed "$r" && fail "$arm: the mechanism arm did not complete"
    if direct_ran "$KEEPOUT/mech-on-$atag.log"; then
        note "mechanism: $(sed -n 's/.*PLE_CONV_DIRECT //p' "$KEEPOUT/mech-on-$atag.log" | head -1)"
    else
        fail "$arm: the default arm logged no PLE_CONV_DIRECT -- the conv fold did not fire (vacuous arm)"
    fi
    r="$(run "mech-off-$atag" "$devs" "$split" 1 8 $PLE_OFF_ENV)"
    failed "$r" && fail "$arm: the reference mechanism arm did not complete"
    if direct_ran "$KEEPOUT/mech-off-$atag.log"; then
        fail "$arm: $PLE_OFF_ENV still logged PLE_CONV_DIRECT -- the reference arm ran the fused path (vacuous)"
    fi

    # 2. bit-identity + run-to-run stability (RUNS repeats per arm)
    ref_sha=""; ref_chars=""
    for i in $(seq 1 "$RUNS"); do
        t="$(run "ref-$atag-r$i" "$devs" "$split" 0 "$NGEN" $PLE_OFF_ENV)"
        if failed "$t"; then fail "$arm: reference repeat $i did not complete"; continue; fi
        if [ -z "$ref_sha" ]; then ref_sha="$(sha_of "$t")"; ref_chars="$(chars_of "$t")"
        elif [ "$(sha_of "$t")" != "$ref_sha" ] || [ "$(chars_of "$t")" != "$ref_chars" ]; then
            fail "$arm: the REFERENCE arm is not run-to-run stable ($(chars_of "$t")/$(sha_of "$t") vs $ref_chars/$ref_sha) -- multi-device conv-fold instability, see MANIFESTS gate 16"
        fi
    done
    [ -n "$ref_sha" ] || { fail "$arm: no reference text"; continue; }
    for i in $(seq 1 "$RUNS"); do
        t="$(run "fused-$atag-r$i" "$devs" "$split" 0 "$NGEN")"
        if failed "$t"; then fail "$arm: fused repeat $i did not complete"; continue; fi
        if [ "$(sha_of "$t")" != "$ref_sha" ] || [ "$(chars_of "$t")" != "$ref_chars" ]; then
            fail "$arm: the fused fold is NOT bit-identical to its reference path ($(chars_of "$t") chars $(sha_of "$t") vs $ref_chars $ref_sha)"
        fi
    done
    note "text: $ref_chars chars $ref_sha == reference, $RUNS fused + $RUNS reference runs"

    # 3. the two switches that the fold's widening introduced (each must be inert in the text)
    for spec in "fromconcat:GGML_CUDA_PLE_CONV_FROM_CONCAT=0" "mint256:GGML_CUDA_PLE_CONV_MIN_T=256"; do
        sw="${spec%%:*}"; ev="${spec#*:}"
        t="$(run "sw-$sw-$atag" "$devs" "$split" 1 "$NGEN" "$ev")"
        if failed "$t"; then fail "$arm: the $sw arm did not complete"; continue; fi
        [ "$(sha_of "$t")" = "$ref_sha" ] && [ "$(chars_of "$t")" = "$ref_chars" ] \
            || fail "$arm: $ev moved the text ($(chars_of "$t")/$(sha_of "$t") vs $ref_chars/$ref_sha)"
        if direct_ran "$KEEPOUT/sw-$sw-$atag.log"; then
            fail "$arm: $ev still logged PLE_CONV_DIRECT at an 8-token run -- the switch does not restore the pre-r441 matcher (the arm is vacuous)"
        fi
        note "$sw: text identical, no PLE_CONV_DIRECT at 8 tokens (as pre-r441)"
    done
done

if [ "$FAULTS" -eq 1 ] && [ -x "$REPO_DIR/scripts/check-gpu-faults.sh" ]; then
    echo
    echo "==> GPU faults"
    since_args=()
    [ -n "$GATE_SINCE_TS" ] && since_args=(--since "$GATE_SINCE_TS")
    log_args=()
    for f in "$KEEPOUT"/*.log; do [ -f "$f" ] && log_args+=(--log "$f"); done
    if out="$("$REPO_DIR/scripts/check-gpu-faults.sh" "${since_args[@]}" "${log_args[@]}" 2>&1)"; then
        echo "    PASS: no GPU fault in the kernel journal (since ${GATE_SINCE_TS:-start}) or the arm logs"
    else
        echo "    FAIL: a GPU fault was recorded during the arms:"; echo "$out" | sed 's/^/      /'
        fails=$((fails + 1))
    fi
fi

echo
if [ "$fails" -ne 0 ]; then
    echo "FAIL: $fails check(s) failed (see $KEEPOUT)"
    exit 1
fi
echo "PASS: the PLE conv fold fires, is bit-identical to its reference path over $RUNS repeats per arm, and both r441 switches are inert"
exit 0
