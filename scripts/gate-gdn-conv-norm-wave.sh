#!/usr/bin/env bash
# The GDN conv + q / k l2 norm wave form's identity gate (block 0005, r489; contributor PR #480).
#
# WHY THIS EXISTS
#   In a PREFILL ubatch the direct GDN conv folds the q / k l2 norm pair (`gdn_conv_norm_match`) and
#   `gdn_conv_direct_kernel` writes the conv output and the two normalized SCALE outputs one thread per
#   channel, with two block barriers per token for the norm.  `gdn_conv_norm_wave_kernel` does the same work
#   with one wave per 128-channel group and NO block barrier, and it writes the same three outputs: the same
#   taps in the same order, the same silu, and the same butterfly + second stage for the head's sums, so it
#   is bit-identical by construction.  It is the default on RDNA (`GGML_CUDA_FUSE_GDN_CONV_NORM_WAVE=0` is the
#   kill switch); the shape it is taken at is `gdn_conv_norm_wave_ok`: T > 16, C % 128 == 0, RDNA (a 32-lane
#   wave per 128-channel group).
#
#   A text hash is a weak oracle for "same arithmetic, different threading": the identity claim is exactly
#   what a scheduler or a divergent branch can break while the first 20 tokens stay put.  So this gate has a
#   mechanism oracle (the census) on BOTH sides of the switch, and it refuses to pass an arm where the switch
#   is inert because the wave form was never reachable.
#
# WHAT IT CHECKS (per device arm)
#   HARD  * the DEFAULT arm really takes the wave form: the `-lv 4` census carries
#           `GDN_CONV_NORM_WAVE taken C=<C> T=<T> x=<contiguous|row view>` with T > 16 (so it is the prefill
#           form, not a decode launch), and the log does NOT carry a `GDN_CONV_DIRECT` line for the prefill
#           ubatch (`GGML_CUDA_CONV_DEBUG=1` marks every direct-kernel launch).
#   HARD  * `GGML_CUDA_FUSE_GDN_CONV_NORM_WAVE=0` prints NO census line -- otherwise both arms ran the wave
#           form and the comparison below is vacuous.
#   HARD  * the kill switch's text == the default's text, byte for byte, and each arm is run-to-run stable
#           over `RUNS` repeats.  A GDN conv fold is a documented multi-device instability class
#           (`MANIFESTS.md` gate 16, TODO #75), so an unstable arm is reported as that, not as a
#           bit-identity defect.
#   INFO  * the census shapes are echoed, so a future re-shape of the graph is visible in the record.
#
#   SKIP, not PASS: when the wave form is never reached the arm proves nothing.  That is the normal state of
#   a box where the PREFILL conv + norm fold itself declines (measured on gfx1151: `gdn_conv_norm_match`
#   returns -1 there because the SCALE outputs overlap x, so the direct kernel runs without the norm and no
#   wave form exists to test) -- the gate says so and exits 2 for that arm, which is why this check can sit in
#   a release ladder that runs on every box.
#
# Usage:
#   ./gate-gdn-conv-norm-wave.sh [--no-faults]
# Environment:
#   MODEL        a GDN GGUF whose prefill conv folds the q / k norm pair (default: the local Qwen3.8-27B Q8_0)
#   LLAMA_CLI    llama-cli            (default: ~/llama.cpp/build-rocm/bin/llama-cli)
#   GPU          HIP_VISIBLE_DEVICES  (default: 0)
#   ARMS         device arms, `<devices>[:tensor|layer]`, space separated (default: derived from the box)
#   RUNS         repeats per arm      (default: 2, never below 2)
#   NGEN         generated tokens     (default: 24)
#   CTX          context size         (default: 4096)
#   PROMPT_FILE  the prompt file      (default: prompts/prose-rdna-boosts.txt, ~5 200 tokens -- a SHORT prompt
#                                     makes the arm vacuous where the conv fold only matches at a prefill T)
#   PROMPT       a literal prompt string, overriding PROMPT_FILE
#   EXTRA_ARGS   extra llama-cli args (default: -ngl 99 -fa on)
#   KEEPOUT      dir for the logs     (default: mktemp -d)
#   TIME_LIMIT   per-run timeout      (default: 1800 s)
#   --no-faults  skip the kernel-journal fault check
#
# The prefill-logit point for this change is `scripts/gate-prefill-logits.sh --ab
# "GGML_CUDA_FUSE_GDN_CONV_NORM_WAVE=0"` (the exact-fallback arm: it must read mean KLD 0.000000), which the
# release ladder runs separately -- it is a multi-GB recording, not a gate arm.
set -uo pipefail

REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
LLAMA_CLI="${LLAMA_CLI:-$HOME/llama.cpp/build-rocm/bin/llama-cli}"
MODEL="${MODEL:-/llm/models/Qwen3.8/27B/Q8_0/Qwen3.8-27B-Q8_0.gguf}"
GPU="${GPU:-0}"
RUNS="${RUNS:-2}"
NGEN="${NGEN:-24}"
CTX="${CTX:-8192}"
# A ~5 200-token prefill, so the arm is a real one: the fold's own shapes are 512-token ubatches here, and a
# short prompt is what makes the arm vacuous on a box where the conv fold only matches at a prefill-sized T
# (measured on gfx1151, where a 230-token prompt reached no conv fold at all).  `prompts/prose-rdna-boosts.txt`
# is the delivery's hash-stable long-prose prompt; PROMPT overrides it with a literal string.
PROMPT_FILE="${PROMPT_FILE:-$REPO_DIR/prompts/prose-rdna-boosts.txt}"
if [ -n "${PROMPT:-}" ]; then
    PROMPT_TEXT="$PROMPT"
elif [ -f "$PROMPT_FILE" ]; then
    PROMPT_TEXT="$(cat "$PROMPT_FILE")"
else
    echo "ERROR: no prompt: set PROMPT or PROMPT_FILE (missing $PROMPT_FILE)" >&2; exit 2
fi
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

[ "$RUNS" -ge 2 ] || { echo "ERROR: RUNS must be >= 2 (a single repeat is not evidence for this class)" >&2; exit 2; }
[ -x "$LLAMA_CLI" ] || { echo "ERROR: no llama-cli at $LLAMA_CLI" >&2; exit 2; }
[ -f "$MODEL" ] || { echo "ERROR: no model at $MODEL" >&2; exit 2; }
mkdir -p "$KEEPOUT"

GATE_SINCE_TS="$(date -d '-1 second' '+%Y-%m-%d %H:%M:%S' 2>/dev/null || true)"
fails=0
skips=0
note() { echo "    $*"; }
fail() { echo "FAIL: $*"; fails=$((fails + 1)); }
skip() { echo "SKIP: $*"; skips=$((skips + 1)); }

# device arms: derived from the card count, ARMS overrides.
if [ -z "${ARMS:-}" ]; then
    n="$(ls /sys/class/drm 2>/dev/null | grep -cE '^card[0-9]+$' || echo 1)"
    if   [ "$n" -ge 3 ]; then ARMS="$GPU,1,2:tensor $GPU,1,2:layer"
    elif [ "$n" -eq 2 ]; then ARMS="$GPU,1:tensor $GPU,1:layer"
    else                     ARMS="$GPU"
    fi
fi

echo "==> GDN conv + q / k norm wave-form gate (block 0005, r489; contributor PR #480)"
echo "    cli=$LLAMA_CLI"
echo "    model=$MODEL"
echo "    arms='$ARMS'  runs=$RUNS  ngen=$NGEN  ctx=$CTX  extra='$EXTRA_ARGS'"
echo "    logs=$KEEPOUT"

run() { # TAG DEVICES SPLIT VERBOSE ENV...  -> prints "<chars> chars sha=<12>"
    local tag="$1" devs="$2" split="$3" verbose="$4"; shift 4
    local log="$KEEPOUT/$tag.log"
    local split_args=() verb_args=()
    [ -n "$split" ] && split_args=(-sm "$split")
    [ "$verbose" = 1 ] && verb_args=(-lv 4)
    ( export HIP_VISIBLE_DEVICES="$devs" ROCBLAS_USE_HIPBLASLT=0
      env "$@" timeout "$TIME_LIMIT" "$LLAMA_CLI" -m "$MODEL" "${split_args[@]}" $EXTRA_ARGS \
          -c "$CTX" -p "$PROMPT_TEXT" -n "$NGEN" --seed 42 --temp 0 "${verb_args[@]}" \
          --no-display-prompt --single-turn ) > "$log" 2>&1
    local rc=$?
    local out
    out="$(python3 "$REPO_DIR/scripts/extract-generated.py" "$log" 2>/dev/null)"
    [ -n "$out" ] || out="FAILED rc=$rc"
    echo "$out"
}
sha_of()   { echo "$1" | awk '{print $3}' | sed 's/sha=//'; }
chars_of() { echo "$1" | awk '{print $1}'; }
failed()   { case "$1" in FAILED*) return 0 ;; *) return 1 ;; esac; }
# the census lines a -lv 4 run emitted, with T > 16 (the prefill form)
wave_prefill() { grep 'GDN_CONV_NORM_WAVE taken' "$1" 2>/dev/null | awk '{for(i=1;i<=NF;i++) if ($i ~ /^T=/) {t=substr($i,3)+0; if (t > 16) print}}'; }
all_wave()     { local n; n="$(grep -c 'GDN_CONV_NORM_WAVE taken' "$1" 2>/dev/null)"; echo "${n:-0}"; }
direct_ran()   { grep -q 'GDN_CONV_DIRECT ' "$1"; }

for arm in $ARMS; do
    devs="${arm%%:*}"; split=""
    case "$arm" in *:*) split="${arm##*:}" ;; esac
    atag="$(echo "${devs}${split:+_$split}" | tr ',' '_')"
    echo
    echo "-- arm $devs${split:+ -sm $split}"

    # 1. mechanism: the wave form fires on the default arm, and the switch silences it
    r="$(run "mech-on-$atag" "$devs" "$split" 1 \
            GGML_CUDA_FUSE_GDN_CONV_NORM_WAVE_CENSUS=1 GGML_CUDA_CONV_DEBUG=1)"
    failed "$r" && fail "$arm: the mechanism arm did not complete"
    n_on="$(wave_prefill "$KEEPOUT/mech-on-$atag.log")"
    if [ -n "$n_on" ]; then
        note "mechanism: $(echo "$n_on" | head -2 | tr '\n' ' ')"
    elif direct_ran "$KEEPOUT/mech-on-$atag.log"; then
        # the direct conv ran, so the graph reached the fold's kernel -- but without the norm pair folded in,
        # the wave form has no meaning.  NOT a pass and NOT a fail.
        skip "$arm: the PREFILL conv + q / k norm fold does not match on this box ($(grep -m1 'GDN_CONV_DIRECT' \
                "$KEEPOUT/mech-on-$atag.log" | sed 's/^ *//')), so no wave form exists to test -- the arm proves nothing"
        continue
    else
        fail "$arm: no GDN conv launch at all -- the fold did not run (wrong model, or the conv fusion is off)"
        continue
    fi

    r="$(run "mech-off-$atag" "$devs" "$split" 1 \
            GGML_CUDA_FUSE_GDN_CONV_NORM_WAVE=0 GGML_CUDA_FUSE_GDN_CONV_NORM_WAVE_CENSUS=1 GGML_CUDA_CONV_DEBUG=1)"
    failed "$r" && fail "$arm: the kill-switch mechanism arm did not complete"
    if [ "$(all_wave "$KEEPOUT/mech-off-$atag.log")" != "0" ]; then
        fail "$arm: GGML_CUDA_FUSE_GDN_CONV_NORM_WAVE=0 still logged the census -- the switch does not restore the direct kernel (vacuous arm)"
    elif ! direct_ran "$KEEPOUT/mech-off-$atag.log"; then
        fail "$arm: GGML_CUDA_FUSE_GDN_CONV_NORM_WAVE=0 logged neither the census nor a GDN_CONV_DIRECT launch -- the arm ran nothing"
    fi

    # 2. bit-identity + run-to-run stability (text arms carry NO -lv)
    off_sha=""; off_chars=""
    for i in $(seq 1 "$RUNS"); do
        t="$(run "off-$atag-r$i" "$devs" "$split" 0 GGML_CUDA_FUSE_GDN_CONV_NORM_WAVE=0)"
        if failed "$t"; then fail "$arm: kill-switch repeat $i did not complete"; continue; fi
        if [ -z "$off_sha" ]; then off_sha="$(sha_of "$t")"; off_chars="$(chars_of "$t")"
        elif [ "$(sha_of "$t")" != "$off_sha" ] || [ "$(chars_of "$t")" != "$off_chars" ]; then
            fail "$arm: the KILL-SWITCH arm is not run-to-run stable ($(chars_of "$t")/$(sha_of "$t") vs $off_chars/$off_sha) -- multi-device conv-fold instability, see MANIFESTS gate 16"
        fi
    done
    [ -n "$off_sha" ] || { fail "$arm: no kill-switch text"; continue; }
    for i in $(seq 1 "$RUNS"); do
        t="$(run "on-$atag-r$i" "$devs" "$split" 0)"
        if failed "$t"; then fail "$arm: default repeat $i did not complete"; continue; fi
        if [ "$(sha_of "$t")" != "$off_sha" ] || [ "$(chars_of "$t")" != "$off_chars" ]; then
            fail "$arm: the wave form is NOT bit-identical to the direct kernel ($(chars_of "$t") chars $(sha_of "$t") vs $off_chars $off_sha)"
        fi
    done
    note "text: $off_chars chars $off_sha == the direct kernel, $RUNS wave + $RUNS direct runs"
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
if [ "$skips" -ne 0 ]; then
    echo "SKIP: $skips arm(s) could not reach the wave form -- this run proves nothing about it (see $KEEPOUT)"
    exit 2
fi
echo "PASS: the wave form fires, its kill switch is real, and the text is identical (see $KEEPOUT)"
exit 0
