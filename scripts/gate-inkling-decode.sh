#!/usr/bin/env bash
# The Inkling 2 decode gate (r430, contributor PR #429): the depth-mix preload, the loop controller's in-place message
# view, the FILL+PAD pair, and the two RDNA3_0 launch-shape items (two rows per block, and the wave-band pad).
#
# WHY THIS EXISTS
#   All five changes are BIT-IDENTICAL by construction (same lanes/order/sums for the depth mix; the message read
#   through the view's strides instead of through a copy; the same constant + copy + zeros for the fill and the pad;
#   independent rows for the two-row rule; empty blocks for the pad).  That is exactly the class `GREEDY-PURITY.md`
#   §116 (r411) exists for: a fusion that stopped MATCHING, or a rule that stopped firing, reads the same text as one
#   that runs -- so text identity alone can never confirm the arm ran.  The censuses are the observation:
#     * `GGML_CUDA_FUSE_TRACE=1` -> `FUSE_TRACE DEPTH_MIX_PRE`, `FUSE_TRACE LOOP_CTRL_MSG_VIEW`, `FUSE_TRACE FILL_PAD`
#       (WARN, so `-lv 2`; the gate runs its census arm at `-lv 4`, which shows them too);
#     * `GGML_MMVQ_RDNA3_TWO_ROWS_TRACE=1` -> `MMVQ_RDNA3_TWO_ROWS ...` (INFO, `-lv 4`);
#     * `GGML_CUDA_GRID_STALL_PAD_DEBUG=1` -> `grid-stall-pad: mmvq_rdna3_wave_pad ...` (INFO, `-lv 4`).
#   The architecture split is the second claim: 0001 defaults ON on RDNA3_0 / RDNA3_5 / RDNA4 and OFF everywhere else;
#   0004/0005 are RDNA3_0 ONLY.  A gate that only ran on one box would leave "inert where the code says it is inert"
#   unproved in one direction, so section D asserts the RDNA3_0 arms on a gfx1100 box and the ABSENCE of both census
#   lines on any other arch.
#
#   Section A is the text oracle (5 arms, one hash, on the model the box can hold); B is the census non-vacuity, per
#   switch, plus the non-Inkling control's inertness; C is the op oracle against the CPU backend (the depth mix is the
#   one op here that runs OUTSIDE the fusions, so `test-backend-ops` reaches it directly); D is the arch split.
#
#   A per-call byte compare of `depth_mix_pre_f32` against `depth_mix_f32` (3097 calls, 0 mismatches on gfx1201) was
#   the reviewer's instrument for the bit-identity claim; it is a test-only patch, so it is recorded in `WORKLOG.md`
#   rather than run here -- `DEPTH_MIX`'s CPU-reference arm (section C) is the standing op-level check.
#
# Usage:
#   ./gate-inkling-decode.sh [--no-faults]
# Environment:
#   BUILD_DIR    llama.cpp build tree               (default: ~/llama.cpp/build-rocm)
#   LS_BIN       llama-cli                          (default: $BUILD_DIR/bin/llama-cli)
#   TBO          test-backend-ops                   (default: $BUILD_DIR/bin/test-backend-ops)
#   MODEL        the Inkling GGUF the box can hold  (default: Inkling-2-Mini Q8_0 on >= 32 GiB, else Q4_K_M)
#   MODEL_RDNA3  the Inkling GGUF a gfx1100 box can hold (default: the Q4_K_M path; section D refuses without it)
#   CONTROL      a non-Inkling GGUF for the inertness arm (default: gemma-4-26B-A4B Q8_0)
#   PROMPT       prompt file (default: prompts/prose-rdna-boosts.txt, the shipped 5246-token prompt)
#   NGEN         generated tokens (default: 48)
#   GPU          the device pin (default: 0)
#   A_ARM / B_ARM / C_ARM / D_ARM   0 skips that section (default: all 1)
#   KEEPOUT      dir for logs                        (default: mktemp -d)
#   TIME_LIMIT   per-run timeout (default: 1200 s)
set -uo pipefail

REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
BUILD_DIR="${BUILD_DIR:-$HOME/llama.cpp/build-rocm}"
LS_BIN="${LS_BIN:-$BUILD_DIR/bin/llama-cli}"
TBO="${TBO:-$BUILD_DIR/bin/test-backend-ops}"
MODEL="${MODEL:-/llm/models/Inkling-2-Mini/Q8_0/Inkling-2-Mini-Q8_0.gguf}"
MODEL_RDNA3="${MODEL_RDNA3:-/llm/models/Inkling-2-Mini/Q4_K_M/Inkling-2-Mini-UD-Q4_K_M.gguf}"
CONTROL="${CONTROL:-/llm/models/Gemma4/26B-A4B/Q8_0/gemma-4-26B-A4B-it-Q8_0.gguf}"
PROMPT="${PROMPT:-$REPO_DIR/prompts/prose-rdna-boosts.txt}"
NGEN="${NGEN:-48}"
GPU="${GPU:-0}"
KEEPOUT="${KEEPOUT:-$(mktemp -d)}"
TIME_LIMIT="${TIME_LIMIT:-1200}"

A_ARM="${A_ARM:-1}"
B_ARM="${B_ARM:-1}"
C_ARM="${C_ARM:-1}"
D_ARM="${D_ARM:-1}"

FAULTS=1
while [ $# -gt 0 ]; do
    case "$1" in
        --no-faults) FAULTS=0; shift ;;
        -h|--help)   sed -n '2,/^set -uo/p' "$0" | sed 's/^# \{0,1\}//; /^set -uo/d'; exit 0 ;;
        *) echo "usage: $0 [--no-faults]" >&2; exit 2 ;;
    esac
done

fails=0
fail() { echo "FAIL: $*"; fails=$((fails + 1)); }
note() { echo "    $*"; }

echo "==> Inkling 2 decode gate (PR #429: depth mix, loop-controller message view, FILL+PAD, RDNA3_0 mmvq items)"
echo "    build=$BUILD_DIR"
echo "    logs=$KEEPOUT"
[ -r "$PROMPT" ] || { echo "FATAL: no prompt at $PROMPT" >&2; exit 2; }
[ -x "$LS_BIN" ] || { echo "FATAL: no llama-cli at $LS_BIN" >&2; exit 2; }
mkdir -p "$KEEPOUT"
PROMPT_TEXT="$(cat "$PROMPT")"

GATE_SINCE_TS="$(date -d '-1 second' '+%Y-%m-%d %H:%M:%S' 2>/dev/null || true)"

run_text() { # <tag> <model> <env...>: prints the generated-text hash
    local tag="$1" model="$2"; shift 2
    env "$@" HIP_VISIBLE_DEVICES="$GPU" timeout "$TIME_LIMIT" "$LS_BIN" -m "$model" -ngl 99 \
        -p "$PROMPT_TEXT" -n "$NGEN" --seed 42 --temp 0 --no-display-prompt --single-turn \
        > "$KEEPOUT/text_$tag.log" 2>&1
    python3 "$REPO_DIR/scripts/extract-generated.py" "$KEEPOUT/text_$tag.log" | tail -1
}

run_census() { # <tag> <model>: one -lv 4 run with every census/diagnostic switch on
    local tag="$1" model="$2"
    env GGML_CUDA_FUSE_TRACE=1 GGML_MMVQ_RDNA3_TWO_ROWS_TRACE=1 GGML_CUDA_GRID_STALL_PAD_DEBUG=1 \
        HIP_VISIBLE_DEVICES="$GPU" timeout "$TIME_LIMIT" "$LS_BIN" -m "$model" -ngl 99 \
        -p "The capital of France is" -n 8 --seed 42 --temp 0 --no-display-prompt --single-turn -lv 4 \
        > "$KEEPOUT/census_$tag.log" 2>&1
}
count() { grep -cE "$2" "$KEEPOUT/census_$1.log" 2>/dev/null || true; }

# The default model's census run is also the arch probe: it is one cheap run we need anyway, and it reads the arch of
# the SELECTED device out of the run's own init line (a bare rocminfo lists every agent and ignores the pin --
# gate-grid-stall-pad.sh B0's lesson).
run_census def "$MODEL"
ARCH="$(grep -m1 -oE 'gfx[0-9]+[a-z]*' "$KEEPOUT/census_def.log" || true)"
[ -n "$ARCH" ] || ARCH="(unknown)"
echo "    arch=$ARCH  model=$MODEL  control=$CONTROL"

# -----------------------------------------------------------------------------------------------------
# A. one text, five arms: the three fuse switches, each alone and all together
# -----------------------------------------------------------------------------------------------------
if [ "$A_ARM" -eq 1 ]; then
    echo
    echo "==> A. same-seed greedy text: default vs each fuse switch off vs all off (model=$MODEL)"
    h_def="$(run_text def        "$MODEL")"
    note "default                     $h_def"
    for sw in GGML_CUDA_DEPTH_MIX_PRE GGML_CUDA_LOOP_CTRL_MSG_VIEW GGML_CUDA_FUSE_FILL_PAD; do
        h="$(run_text "off_$sw" "$MODEL" "$sw=0")"
        note "$sw=0  $h"
        [ "$h" = "$h_def" ] || fail "text moved with $sw=0 ($h against $h_def)"
    done
    h_all="$(run_text alloff "$MODEL" GGML_CUDA_DEPTH_MIX_PRE=0 GGML_CUDA_LOOP_CTRL_MSG_VIEW=0 \
                GGML_CUDA_FUSE_FILL_PAD=0 GGML_MMVQ_RDNA3_TWO_ROWS=0 GGML_CUDA_RDNA3_WAVE_PAD=0)"
    note "all five off                $h_all"
    [ "$h_all" = "$h_def" ] || fail "text moved with every switch off ($h_all against $h_def)"
    # the forced-on depth mix on an arch whose default is off (the escape hatch must be one arm, not a new kernel)
    if [ "$ARCH" = "gfx1151" ] || [ "$ARCH" = "gfx1100" ]; then
        h_forced="$(run_text forced "$MODEL" GGML_CUDA_DEPTH_MIX_PRE=1)"
        note "GGML_CUDA_DEPTH_MIX_PRE=1   $h_forced"
        [ "$h_forced" = "$h_def" ] || fail "text moved with GGML_CUDA_DEPTH_MIX_PRE=1 ($h_forced against $h_def)"
    fi
fi

# -----------------------------------------------------------------------------------------------------
# B. the censuses fire in the default arm, each switch suppresses exactly its own line, and the
#    non-Inkling control takes none of them (the matchers are arch-independent, so a control is required)
# -----------------------------------------------------------------------------------------------------
if [ "$B_ARM" -eq 1 ]; then
    echo
    echo "==> B. census non-vacuity: FUSE_TRACE / MMVQ_RDNA3_TWO_ROWS / mmvq_rdna3_wave_pad"
    present=0
    for line in "FUSE_TRACE DEPTH_MIX_PRE" "FUSE_TRACE LOOP_CTRL_MSG_VIEW" "FUSE_TRACE FILL_PAD"; do
        n="$(count def "$line")"
        note "default: $line  ($n)"
        if [ "${n:-0}" -gt 0 ]; then present=$((present + 1)); else fail "the default arm never reached '$line'"; fi
    done
    # the control must be inert: it is not an Inkling model, so no matcher may fire on it
    run_census control "$CONTROL"
    for line in "FUSE_TRACE DEPTH_MIX_PRE" "FUSE_TRACE LOOP_CTRL_MSG_VIEW" "FUSE_TRACE FILL_PAD"; do
        n="$(count control "$line")"
        note "control: $line  ($n)"
        [ "${n:-0}" -eq 0 ] || fail "the non-Inkling control fired '$line' ($n lines): the matcher is not arch-bound"
    done
    for sw in DEPTH_MIX_PRE:GGML_CUDA_DEPTH_MIX_PRE LOOP_CTRL_MSG_VIEW:GGML_CUDA_LOOP_CTRL_MSG_VIEW \
              FILL_PAD:GGML_CUDA_FUSE_FILL_PAD; do
        line="FUSE_TRACE ${sw%%:*}"; envvar="${sw##*:}"
        env "$envvar=0" GGML_CUDA_FUSE_TRACE=1 HIP_VISIBLE_DEVICES="$GPU" timeout "$TIME_LIMIT" "$LS_BIN" \
            -m "$MODEL" -ngl 99 -p "The capital of France is" -n 8 --seed 42 --temp 0 --no-display-prompt \
            --single-turn -lv 4 > "$KEEPOUT/census_off_$envvar.log" 2>&1
        n="$(grep -cE "$line" "$KEEPOUT/census_off_$envvar.log" || true)"
        note "$envvar=0: $line  (${n:-0})"
        [ "${n:-0}" -eq 0 ] || fail "$envvar=0 did not suppress '$line' ($n lines)"
    done
fi

# -----------------------------------------------------------------------------------------------------
# C. the op oracle: the depth mix (used by the op path, not only by the fusion) against the CPU reference
# -----------------------------------------------------------------------------------------------------
if [ "$C_ARM" -eq 1 ]; then
    echo
    echo "==> C. test-backend-ops: DEPTH_MIX / LOOP_CTRL / PAD / FILL vs the CPU backend"
    if [ ! -x "$TBO" ]; then
        fail "test-backend-ops not executable: $TBO"
    else
        for op in DEPTH_MIX LOOP_CTRL PAD FILL; do
            HIP_VISIBLE_DEVICES="$GPU" timeout "$TIME_LIMIT" "$TBO" -o "$op" > "$KEEPOUT/tbo_$op.log" 2>&1
            rc=$?
            passed="$(sed 's/\x1b\[[0-9;]*m//g' "$KEEPOUT/tbo_$op.log" | grep -oE '[0-9]+/[0-9]+ tests passed' | tail -1)"
            note "$op: exit $rc  ${passed:-no summary}"
            [ "$rc" -eq 0 ] || fail "$op failed (exit $rc)"
            [ -n "$passed" ] || fail "$op printed no test summary"
        done
    fi
fi

# -----------------------------------------------------------------------------------------------------
# D. the arch split: 0004/0005 fire on RDNA3_0 only, and 0001's default follows the arch
# -----------------------------------------------------------------------------------------------------
if [ "$D_ARM" -eq 1 ]; then
    echo
    echo "==> D. arch split (arch=$ARCH)"
    case "$ARCH" in
        gfx1100|gfx1101|gfx1102)
            if [ ! -r "$MODEL_RDNA3" ]; then
                fail "a gfx1100 box needs MODEL_RDNA3 (an Inkling GGUF that fits 24 GiB; 0004/0005 are RDNA3_0-only)"
            else
                run_census rdna3 "$MODEL_RDNA3"
                n2="$(count rdna3 'MMVQ_RDNA3_TWO_ROWS')"
                np="$(count rdna3 'mmvq_rdna3_wave_pad')"
                note "two-row rule      ${n2:-0} line(s)"
                note "wave-band pad     ${np:-0} line(s)"
                [ "${n2:-0}" -gt 0 ] || fail "the two-row rule never fired on an RDNA3_0 box"
                [ "${np:-0}" -gt 0 ] || fail "the wave-band pad never fired on an RDNA3_0 box"
                h="$(run_text rdna3_def "$MODEL_RDNA3")"
                h2="$(run_text rdna3_off "$MODEL_RDNA3" GGML_MMVQ_RDNA3_TWO_ROWS=0 GGML_CUDA_RDNA3_WAVE_PAD=0)"
                note "text default / both off   $h  /  $h2"
                [ "$h" = "$h2" ] || fail "text moved with GGML_MMVQ_RDNA3_TWO_ROWS=0 GGML_CUDA_RDNA3_WAVE_PAD=0"
            fi
            ;;
        *)
            # every other HIP arch: both items are arch-gated OFF, so neither census line may appear
            n2="$(count def 'MMVQ_RDNA3_TWO_ROWS')"
            np="$(count def 'mmvq_rdna3_wave_pad')"
            note "two-row rule      ${n2:-0} line(s) (must be 0 off RDNA3_0)"
            note "wave-band pad     ${np:-0} line(s) (must be 0 off RDNA3_0)"
            [ "${n2:-0}" -eq 0 ] || fail "the RDNA3_0 two-row rule fired on $ARCH"
            [ "${np:-0}" -eq 0 ] || fail "the RDNA3_0 wave-band pad fired on $ARCH"
            ;;
    esac
fi

# -----------------------------------------------------------------------------------------------------
# the fault check
# -----------------------------------------------------------------------------------------------------
if [ "$FAULTS" -eq 1 ] && [ -x "$REPO_DIR/scripts/check-gpu-faults.sh" ]; then
    echo
    echo "==> GPU faults (since ${GATE_SINCE_TS:-the start of the journal})"
    since_args=()
    [ -n "$GATE_SINCE_TS" ] && since_args=(--since "$GATE_SINCE_TS")
    log_args=()
    for f in "$KEEPOUT"/*.log; do [ -f "$f" ] && log_args+=(--log "$f"); done
    "$REPO_DIR/scripts/check-gpu-faults.sh" "${since_args[@]}" "${log_args[@]}" |
        sed 's/^/    /' || fail "a GPU fault was recorded during the arms"
fi

echo
if [ "$fails" -eq 0 ]; then
    echo "PASS: the five r430 items - one text across the switches, every census firing, the op oracle green, and the"
    echo "      RDNA3_0-only items inert on $ARCH"
    exit 0
fi
echo "FAIL: $fails check(s) failed -- logs in $KEEPOUT"
exit 1
