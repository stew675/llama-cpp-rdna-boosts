#!/usr/bin/env bash
# The REPEATED-LAYER (loop) LAYER SPLIT gate (issue #420, r427).
#
# WHY THIS EXISTS
#   A model whose architecture runs a set of layers more than once (inkling2_loop, nanbeige, metis16)
#   gives every pass its own KV cache slot over SHARED weights: Inkling 2 Mini has 24 blocks, `loop.start`
#   6 and `loop.end` 18, and 3 passes, so `n_layer_all` is 24 + 2*(18-6) = 48 cache slots.  The layer
#   split used to divide those 48 SLOTS, so a default 50:50 split of two cards put slots 0-23 -- every one
#   of the 24 weight layers, then the output layer -- on the first card, and slots 24-47 (passes 2 and 3
#   of blocks 6-17, whose weights live on the first card) on the second.  The second card then held only
#   KV/conv state and read every weight over the link, and the first card ran the whole model.
#
#   Measured on gfx1201 x2 (r426 tree, Inkling-2-Mini Q8_0, q8_0 KV, `-fit off`, llama-bench pp2048/tg128
#   at depth 0): 940 t/s prompt / 18.7 t/s decode, against 1718 / 39.4 on ONE card -- and the second
#   test's 6.4 GiB compute buffer did not even allocate (`failed to allocate ROCm0 buffer`).  With the
#   placement fixed: 1580 / 35.5, model bytes 13.9 GiB + 12.2 GiB (was 25.6 GiB + 0.5 GiB).  A layer
#   split cannot make a single sequence faster than one card (the layers are a serial chain, and each
#   split boundary costs a copy plus a synchronize), so the win is that the pair matches one card and a
#   file that does not fit one card fits two.
#
#   The same slot-space counting also broke `-ngl` and `tensor-split` (they divided 48 slots, not 24
#   weight layers) and `-ncmoe` (its tail bound asked for `blk.36..47` on a 24-block file, so `-ncmoe 12`
#   hosted NOTHING, silently).  All three now count the weight layers; every architecture that visits each
#   layer once reports `layer_weights(il) == il`, so its placement, its `-ngl`, its `tensor-split` and its
#   `-ncmoe` are untouched.
#
# WHAT IT CHECKS
#   A. PLACEMENT (the fix's own claim, from `-lv 5`).  On a two-card layer split the gate fails unless
#        - every `slot N reads weights layer M on device D` line names the SAME device as that layer's
#          own `layer M assigned to device` line (no cache slot on a card that does not hold its weights);
#        - the model bytes really are split: the SMALLER card's model buffer is at least 25 % of the
#          larger one's (a 12/12 layer split of two identical cards is ~50/50; the pre-fix placement is
#          25.6 GiB against 0.5 GiB);
#        - `LLAMA_LAYER_WEIGHTS=0` (the pre-r427 placement, DIAGNOSTIC.md §42) is CONCENTRATED: the
#          smaller card holds < 5 % of the larger one's bytes, i.e. the check above is not vacuous.
#   B. THE ATTENTION DEVICE.  With the weights and the cache of a layer on different cards, llama.cpp's
#      fused-op probe prints `resolve_fused_ops: layer N is assigned to device ROCm1 but Flash Attention
#      is assigned to device ROCm0 (usually due to missing support)` and stands the FA down.  The fixed
#      arm must print NONE (Flash Attention `enabled`) and the kill-switch arm must print at least one --
#      the mechanism, not just the byte counts.
#   C. `-ngl` AND `-ts` COUNT WEIGHT LAYERS.  `-ngl 13` must report `offloaded 13/25 layers to GPU` (24
#      layers + the output layer), put the slots of the last 12 layers plus the output on a device, and
#      leave the slots of layers 0-11 on the CPU.  The default split's partition, re-expressed as
#      `-ts <per-card unit counts>`, must place exactly the same units and generate the same text: that
#      is the text oracle (two spellings of ONE placement), and it is what a slot-space `-ts` breaks.
#   D. TEXT.  The default split must read ONE text across N repeats, and it must equal the `-ts` arm of
#      section C.  The 1-device arm and the kill-switch arm are PRINTED, not compared: greedy text is a
#      per-device-count reference here (the 2-device default and the 1-device arm already differ on
#      prompts/reasoning.txt at `-n 48` on the fixed tree, and both are correct).
#   E. No GPU fault in the kernel journal over this gate's own arms (check-gpu-faults.sh).
#
#   `FULL_ARM=0` skips section D (a quick structural run); `A_ARM=0` ... `D_ARM=0` skip one section.
#
# Usage:
#   ./gate-loop-layer-split.sh
# Environment:
#   BUILD_DIR    llama.cpp build tree      (default: ~/llama.cpp/build-rocm)
#   LLAMA_CLI    llama-cli                 (default: $BUILD_DIR/bin/llama-cli)
#   MODEL        a GGUF whose arch loops   (default: Inkling-2-Mini Q8_0, inkling2_loop)
#   PROMPT       prompt file               (default: prompts/prose-rdna-boosts.txt)
#   CTX          context size              (default: 8192, must exceed the prompt)
#   NGEN         generated tokens          (default: 64)
#   REPEATS      text repeats per arm      (default: 2)
#   GPUS         HIP_VISIBLE_DEVICES, TWO devices are required (default: 0,1)
#   EXTRA_ARGS   extra llama-cli args      (default: "-ngl 99")
#   KEEPOUT      dir for the logs          (default: mktemp -d)
#   TIME_LIMIT   per llama-cli timeout     (default: 900 s)
#   --no-faults  skip the kernel-journal fault check (a box with no readable kernel log)
set -uo pipefail

REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
BUILD_DIR="${BUILD_DIR:-$HOME/llama.cpp/build-rocm}"
LLAMA_CLI="${LLAMA_CLI:-$BUILD_DIR/bin/llama-cli}"
MODEL="${MODEL:-/llm/models/Inkling-2-Mini/Q8_0/Inkling-2-Mini-Q8_0.gguf}"
PROMPT="${PROMPT:-$REPO_DIR/prompts/prose-rdna-boosts.txt}"
CTX="${CTX:-8192}"
NGEN="${NGEN:-64}"
REPEATS="${REPEATS:-2}"
GPUS="${GPUS:-0,1}"
EXTRA_ARGS="${EXTRA_ARGS:--ngl 99}"
KEEPOUT="${KEEPOUT:-$(mktemp -d)}"
TIME_LIMIT="${TIME_LIMIT:-900}"

A_ARM="${A_ARM:-1}"
B_ARM="${B_ARM:-1}"
C_ARM="${C_ARM:-1}"
D_ARM="${D_ARM:-1}"
FULL_ARM="${FULL_ARM:-1}"

fails=0
fail() { echo "FAIL: $*"; fails=$((fails + 1)); }
note() { echo "    $*"; }

GATE_SINCE_TS="$(date -d '-1 second' '+%Y-%m-%d %H:%M:%S' 2>/dev/null || true)"

FAULTS=1
for a in "$@"; do
    case "$a" in
        --no-faults) FAULTS=0 ;;
        -h|--help) sed -n '2,/^set -uo/p' "$0" | sed 's/^# \{0,1\}//; /^set -uo/d'; exit 0 ;;
        *) echo "usage: $0 [--no-faults]" >&2; exit 2 ;;
    esac
done

echo "==> repeated-layer layer-split gate (issue #420)"
echo "    build=$BUILD_DIR"
echo "    model=$MODEL"
echo "    gpus=$GPUS logs=$KEEPOUT"
mkdir -p "$KEEPOUT"

if [ ! -x "$LLAMA_CLI" ]; then echo "FAIL: llama-cli not executable: $LLAMA_CLI" >&2; exit 2; fi
if [ ! -f "$MODEL" ];      then echo "FAIL: model not found: $MODEL" >&2; exit 2; fi
if [ ! -f "$PROMPT" ];     then echo "FAIL: prompt not found: $PROMPT" >&2; exit 2; fi
if [ "$(echo "$GPUS" | awk -F, '{print NF}')" -ne 2 ]; then
    echo "FAIL: GPUS must name exactly TWO devices (a layer split needs two cards), got '$GPUS'" >&2
    exit 2
fi

# One armed llama-cli run.  `-lv 5` is the probe level: the placement lines are DEBUG (5) and llama's
# `offloaded N/M` line is INFO (4).  A TEXT arm passes no `-lv` at all -- verbose logging interleaves
# statistics lines into the stream scripts/extract-generated.py hashes.
#   run <gpus> <name> <ngen> <verbose|""> [extra llama-cli args...] [-- env assignments...]
run() {
    local gpus="$1" name="$2" ngen="$3" verbose="$4"; shift 4
    local cli_args=() envs=() seen_env=0
    for a in "$@"; do
        if [ "$a" = "--" ]; then seen_env=1; continue; fi
        if [ "$seen_env" -eq 1 ]; then envs+=("$a"); else cli_args+=("$a"); fi
    done
    # shellcheck disable=SC2086
    env "${envs[@]}" MOE_EXPERT_HEATMAP=0 HIP_VISIBLE_DEVICES="$gpus" \
        timeout "$TIME_LIMIT" "$LLAMA_CLI" -m "$MODEL" -c "$CTX" $EXTRA_ARGS \
        -f "$PROMPT" -n "$ngen" --seed 42 --temp 0 --no-display-prompt --single-turn -fit off \
        $verbose "${cli_args[@]}" > "$KEEPOUT/$name.log" 2>&1
    local rc=$?
    if [ "$rc" -ne 0 ]; then fail "arm '$name' exited $rc (log: $KEEPOUT/$name.log)"; fi
    return $rc
}

# `<n> chars sha=<h>` for a text arm, via the delivery's own extractor (a naive sed slice does not
# reproduce the hashes).
extract() {
    python3 "$REPO_DIR/scripts/extract-generated.py" "$KEEPOUT/$1.log" 2>/dev/null |
        sed -n 's/^\([0-9]*\) chars sha=\([0-9a-f]*\)$/\1 \2/p' | head -1
}

# `slot N reads weights layer M on device D` -> "N M D" on stdout
slot_lines() { sed -n 's/.*load_tensors: slot *\([0-9]*\) reads weights layer *\([0-9]*\) on device \(.*\)$/\1 \2 \3/p' "$1"; }
# `layer N assigned to device D, is_swa = ...` -> "N D" on stdout
layer_lines() { sed -n 's/.*load_tensors: layer *\([0-9]*\) assigned to device \(.*\), is_swa = .*$/\1 \2/p' "$1"; }
# model buffer MiB for one device from a -lv 4/5 log
model_mib() { sed -n "s/.*load_tensors: *\($1\) model buffer size = *\([0-9.]*\) MiB.*/\2/p" "$2" | head -1; }

echo
echo "==> A. placement: two cards, default -sm layer split"
run "$GPUS" probe_fix  1 "-lv 5"
run "$GPUS" probe_off  1 "-lv 5" -- LLAMA_LAYER_WEIGHTS=0

if [ "$A_ARM" -eq 1 ]; then
    for name in probe_fix probe_off; do
        if [ ! -s "$KEEPOUT/$name.log" ]; then fail "probe '$name' produced no log"; continue; fi
        # every slot must sit on the device that holds its weights (and the models must HAVE slots)
        n_slots=0
        while read -r il ip dev; do
            n_slots=$((n_slots + 1))
            wdev="$(layer_lines "$KEEPOUT/$name.log" | awk -v n="$ip" '$1 == n { print $2; exit }')"
            if [ -z "$wdev" ]; then
                fail "$name: slot $il reads weights layer $ip, which has no placement line"
            elif [ "$dev" != "$wdev" ]; then
                fail "$name: slot $il (weights layer $ip) is on $dev but its weights are on $wdev"
            fi
        done < <(slot_lines "$KEEPOUT/$name.log")
        if [ "$name" = probe_off ] && [ "$n_slots" -eq 0 ]; then
            note "probe_off: the kill switch disables the slot log too (one hook), so this arm is judged by its bytes"
        else
            note "$name: $n_slots looped cache slots checked against their weights layer"
            [ "$n_slots" -ge 1 ] || fail "$name: no looped cache slot was logged: the model does not repeat layers (set MODEL)"
        fi

        d0_bytes="$(model_mib ROCm0 "$KEEPOUT/$name.log")"
        d1_bytes="$(model_mib ROCm1 "$KEEPOUT/$name.log")"
        note "$name: model buffer ROCm0=${d0_bytes:-none} MiB ROCm1=${d1_bytes:-none} MiB"
        if [ -z "$d0_bytes" ] || [ -z "$d1_bytes" ]; then
            fail "$name: a device has no model buffer line (the split was not observable)"
            continue
        fi
        # ratio of the smaller card to the larger, in percent, without bc
        pct="$(awk -v a="$d0_bytes" -v b="$d1_bytes" 'BEGIN { m = (a > b) ? a : b; n = (a > b) ? b : a; printf "%d", (m > 0) ? (100*n/m) : 0 }')"
        if [ "$name" = probe_fix ]; then
            # the fix's claim: the weights really are on BOTH cards (a 12/12 split of identical cards is
            # ~50/50; a heterogeneous pair is whatever the free-memory split says, hence the loose floor)
            [ "$pct" -ge 25 ] || fail "the default split left the smaller card only ${pct} % of the larger one's model bytes: the weights are not spread over both cards"
            note "  -> smaller card carries ${pct} % of the larger one's model bytes"
        else
            # the pre-fix placement is concentrated: 25.6 GiB against 0.5 GiB on gfx1201
            [ "$pct" -lt 5 ] || fail "LLAMA_LAYER_WEIGHTS=0 did not reproduce the pre-r427 placement (${pct} % on the smaller card): the placement check would be vacuous"
            note "  -> kill switch: smaller card carries ${pct} % (pre-r427 placement, as expected)"
        fi
    done

    # the loop must really be present: a model with no repeated slots would make this gate vacuous
    fix_slots="$(slot_lines "$KEEPOUT/probe_fix.log" | wc -l)"
    [ "${fix_slots:-0}" -ge 1 ] || fail "the model has no repeated cache slots: this gate needs a looping arch (set MODEL)"
fi

echo
echo "==> B. the attention really runs on the weights' device (fused-op probe)"
if [ "$B_ARM" -eq 1 ]; then
    fa_fix="$(grep -c 'is assigned to device .* but Flash Attention is assigned to device' "$KEEPOUT/probe_fix.log" 2>/dev/null || true)"
    fa_off="$(grep -c 'is assigned to device .* but Flash Attention is assigned to device' "$KEEPOUT/probe_off.log" 2>/dev/null || true)"
    fa_on_fix="$(grep -c 'resolve_fused_ops: Flash Attention enabled' "$KEEPOUT/probe_fix.log" 2>/dev/null || true)"
    note "probe_fix: $fa_fix cross-device FA warning(s), Flash Attention enabled line(s): $fa_on_fix"
    note "probe_off: $fa_off cross-device FA warning(s) (the pre-r427 placement)"
    [ "${fa_fix:-0}" -eq 0 ] || fail "the fixed placement still assigns Flash Attention to a different device than the layer ($fa_fix warning(s))"
    [ "${fa_on_fix:-0}" -ge 1 ] || fail "the fixed arm never reported Flash Attention enabled: the probe is vacuous"
    [ "${fa_off:-0}" -ge 1 ] || fail "the kill-switch arm printed no cross-device FA warning: section A's byte check is the only non-vacuity left (was the probe reached?)"
fi

echo
echo "==> C. -ngl and -ts count WEIGHT layers, not cache slots"
ngl_per_card=""
if [ "$C_ARM" -eq 1 ]; then
    run "$GPUS" probe_ngl 1 "-lv 5" -ngl 13

    off_lines="$(sed -n 's/.*load_tensors: offloaded \([0-9]*\)\/\([0-9]*\) layers to GPU.*/\1 \2/p' "$KEEPOUT/probe_ngl.log" | head -1)"
    note "probe_ngl (-ngl 13): offloaded '${off_lines:-<none>}'"
    if [ -z "$off_lines" ]; then
        fail "-ngl 13 printed no 'offloaded N/M layers' line"
    else
        set -- $off_lines
        [ "$1" = "13" ] || fail "-ngl 13 reported ${1} layers: -ngl must count weight layers (24 + the output layer = 25 units)"
        [ "$2" = "25" ] || fail "-ngl 13 reported a total of ${2} units: a 24-block loop model has 25 (the pre-r427 count was 49 cache slots)"
    fi
    # layers 0..11 must be on the CPU (13 units offloaded = the last 12 + output), layers 12..23 on a device
    while read -r il ip dev; do
        if [ "$ip" -lt 12 ] && [ "$dev" != "CPU" ]; then
            fail "-ngl 13 placed slot $il (weights layer $ip) on $dev; layer $ip is outside the offloaded 13 units"
        elif [ "$ip" -ge 12 ] && [ "$dev" = "CPU" ]; then
            fail "-ngl 13 left slot $il (weights layer $ip) on the CPU; layer $ip is inside the offloaded 13 units"
        fi
    done < <(slot_lines "$KEEPOUT/probe_ngl.log")

    # the default partition, re-expressed as -ts unit counts, must be the SAME partition
    d0_name="$(layer_lines "$KEEPOUT/probe_fix.log" | awk '{ print $2 }' | head -1)"
    d1_name="$(layer_lines "$KEEPOUT/probe_fix.log" | awk -v d="$d0_name" '$2 != d { print $2; exit }')"
    n_units="$(layer_lines "$KEEPOUT/probe_fix.log" | wc -l)"     # n_layer_place + 1 (the output unit)
    n0="$(layer_lines "$KEEPOUT/probe_fix.log" | awk -v d="$d0_name" '$2 == d { c++ } END { print c + 0 }')"
    n1=$((n_units - n0))
    note "default partition: $n0 unit(s) on $d0_name, $n1 on ${d1_name:-<one device>}, $n_units total"
    if [ -z "${d1_name:-}" ] || [ "$n0" -le 0 ] || [ "$n1" -le 0 ]; then
        fail "the default split did not place units on both cards ($n0/$n1) -- this box cannot exercise the arm"
    else
        ngl_per_card="$n0,$n1"
    fi
fi

echo
echo "==> D. text: one placement, two spellings"
if [ "$D_ARM" -eq 1 ] && [ "$A_ARM" -eq 1 ]; then
    if [ -z "$ngl_per_card" ]; then
        fail "no default partition to re-express as -ts: section D is unreadable"
    else
        run "$GPUS" text_one  "$NGEN" ""
        run "0"    text_solo "$NGEN" ""
        run "$GPUS" text_off  "$NGEN" "" -- LLAMA_LAYER_WEIGHTS=0
        shas=()
        for rep in $(seq 1 "$REPEATS"); do
            run "$GPUS" "text_def_$rep"  "$NGEN" ""
            run "$GPUS" "text_ts_$rep"   "$NGEN" "" -ts "$ngl_per_card"
            read -r dc dsha < <(extract "text_def_$rep")
            read -r tc tsha < <(extract "text_ts_$rep")
            note "repeat $rep: default=${dc:-0} chars sha=${dsha:-none}   -ts $ngl_per_card=${tc:-0} chars sha=${tsha:-none}"
            [ -n "${dsha:-}" ] || fail "repeat $rep: the default split produced no text"
            [ "${dsha:-}" = "${tsha:-}" ] || fail "repeat $rep: '-ts $ngl_per_card' (the same partition, in weight units) read a different text: -ts is not interpreted in weight space"
            shas+=("${dsha:-none}")
        done
        if [ "$(printf '%s\n' "${shas[@]}" | sort -u | wc -l)" -ne 1 ]; then
            fail "the default split read more than one text across $REPEATS repeats (${shas[*]})"
        fi
        read -r oc osha < <(extract text_one)
        read -r sc ssha_1 < <(extract text_solo)
        read -r fc fsha_off < <(extract text_off)
        note "for the record (NOT compared -- greedy text is a per-device-count reference):"
        note "  1 device=${sc:-0} chars sha=${ssha_1:-none}"
        note "  2 devices, default split=${oc:-0} chars sha=${osha:-none}"
        note "  2 devices, LLAMA_LAYER_WEIGHTS=0=${fc:-0} chars sha=${fsha_off:-none}"
    fi
elif [ "$D_ARM" -eq 1 ]; then
    note "section D skipped: it needs section A's partition"
fi

if [ "$FULL_ARM" -eq 0 ]; then note "FULL_ARM=0: sections that need the text arms were skipped"; fi

if [ "$FAULTS" -eq 1 ] && [ -x "$REPO_DIR/scripts/check-gpu-faults.sh" ]; then
    echo
    echo "==> E. GPU faults (since ${GATE_SINCE_TS:-the journal start})"
    since_args=()
    [ -n "${GATE_SINCE_TS:-}" ] && since_args=(--since "$GATE_SINCE_TS")
    log_args=()
    for f in "$KEEPOUT"/*.log; do [ -f "$f" ] && log_args+=(--log "$f"); done
    "$REPO_DIR/scripts/check-gpu-faults.sh" "${since_args[@]}" "${log_args[@]}" |
        sed 's/^/    /' || fail "a GPU fault was recorded during this gate's arms"
fi

echo
if [ "$fails" -eq 0 ]; then
    echo "PASS: the layer split places every looped cache slot with the weights it reads"
    exit 0
fi
echo "FAILED: $fails check(s) failed (logs: $KEEPOUT)"
exit 1
