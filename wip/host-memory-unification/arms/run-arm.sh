#!/usr/bin/env bash
# One arm of a `host-memory-unification` rate measurement: ONE process, /proc + sysfs sampling, the two rates,
# the generated-text hash, and the process's own page fingerprint (the shape's visible evidence).
#
# Adapted from `archive/work/adaptive-kv-stream-comparison/lm/probe.sh` (README §4: reuse the recipe, do not
# re-invent it).  What it keeps from there -- one arm per process, never two at once, no `-lv` on a rate arm,
# `HIP_VISIBLE_DEVICES` pinned, the process page fingerprint -- and what it drops: everything the load-mode
# campaign needed that this one does not read.
#
#   MODEL=... WINDOW=8192 LM=none EXTRA_ENV="LLAMA_LOAD_RING=owned" ./run-arm.sh <name> [llama-cli args...]
#
# Env: LLAMA MODEL PROMPT N CTX UB WINDOW LM SAMPLE_S CARD, plus EXTRA_ENV (a shell-quoted env assignment list,
# which is what an arm's SHAPE is) and the llama-cli args after <name>.
set -uo pipefail
here=$(cd "$(dirname "$0")" && pwd)
campaign=$(cd "$here/.." && pwd)
delivery=$(cd "$campaign/../.." && pwd)
name=${1:?usage: run-arm.sh <name> [llama-cli args...]}
shift
mkdir -p "$campaign/logs"

LLAMA=${LLAMA:-$HOME/llama.cpp/build-rocm/bin/llama-cli}
MODEL=${MODEL:-/llm/models/Qwen3.8/27B/Q4_K_XL/Qwen3.8-27B-UD-Q4_K_XL.gguf}
PROMPT=${PROMPT:-$HOME/.cache/rdna-boosts/s3prompts/prose12.txt}
N=${N:-64}
CTX=${CTX:-131072}
UB=${UB:-1024}
WINDOW=${WINDOW-8192}
LM=${LM:-none}
SAMPLE_S=${SAMPLE_S:-2}
CARD=${CARD:-all}

export HIP_VISIBLE_DEVICES=${HIP_VISIBLE_DEVICES:-0}
# shellcheck disable=SC2086
if [ -n "${EXTRA_ENV:-}" ]; then export ${EXTRA_ENV}; fi

args=(-m "$MODEL" -ngl 99 -fa on -ctk q8_0 -ctv q8_0 -c "$CTX" -n "$N" -f "$PROMPT"
      --temp 0 --seed 42 --no-display-prompt --single-turn -lm "$LM")
if [ -n "$WINDOW" ]; then args+=(--kv-window "$WINDOW"); fi
if [ -n "${UB:-}" ]; then args+=(-ub "$UB" -b "$UB"); fi
if [ -n "${LV:-}" ]; then args+=(-lv "$LV"); fi

log="$campaign/logs/$name.log"
smp="$campaign/logs/$name.samples"
: > "$smp"
{
    printf '# arm      %s\n' "$name"
    printf '# shape    LM=%s WINDOW=%s EXTRA_ENV=%s\n' "$LM" "$WINDOW" "${EXTRA_ENV:-}"
    printf '# cmd      %s' "$LLAMA"
    printf ' %q' "${args[@]}" "$@"
    printf '\n# started  %s\n' "$(date -Is)"
} > "$log"

sample() {
    local pid=$1 rss lck pin swap anon huge gtt vram    rss=$(awk '/^VmRSS:/{print $2}'    /proc/$pid/status 2>/dev/null)
    lck=$(awk '/^VmLck:/{print $2}'    /proc/$pid/status 2>/dev/null)
    pin=$(awk '/^VmPin:/{print $2}'    /proc/$pid/status 2>/dev/null)
    swap=$(awk '/^VmSwap:/{print $2}'  /proc/$pid/status 2>/dev/null)
    read -r anon huge < <(awk '/^RssAnon:/{a=$2} /^AnonHugePages:/{h=$2} END{print a+0, h+0}' /proc/$pid/smaps_rollup 2>/dev/null)
    # CARD names ONE card (the archive's recipe) but this box enumerates them card1..card4 and the HIP ordinal
    # does not match the DRM name, so the default is `all`: every card's two host extents, so the arm that pays
    # the GTT/VRAM cost is visible without guessing which ordinal is which.
    gtt=$(for d in /sys/class/drm/card*/device/mem_info_gtt_used; do
              [ -r "$d" ] || continue
              c=$(basename "$(dirname "$(dirname "$d")")")
              printf '%s:%s ' "$c" "$(cat "$d" 2>/dev/null)"
          done)
    vram=$(for d in /sys/class/drm/card*/device/mem_info_vram_used; do
              [ -r "$d" ] || continue
              c=$(basename "$(dirname "$(dirname "$d")")")
              printf '%s:%s ' "$c" "$(cat "$d" 2>/dev/null)"
          done)
    printf '%s rss_kb=%s rssanon_kb=%s anonhuge_kb=%s vmlck_kb=%s vmpin_kb=%s vmswap_kb=%s gtt=%s vram=%s\n' \
        "$(date +%H:%M:%S)" "${rss:-0}" "${anon:-0}" "${huge:-0}" "${lck:-0}" "${pin:-0}" "${swap:-0}" "${gtt:-0}" "${vram:-0}" >> "$smp"
    # Optional driver-level column: the card's own MCLK/SCLK and GPU load (debugfs `amdgpu_pm_info`).  A rate
    # difference that is a CLOCK difference is not a memory-provenance effect, and only this reads it.
    if [ -n "${CLOCK_PCI:-}" ]; then
        local info mclk sclk load
        info=$(sudo -n cat "/sys/kernel/debug/dri/$CLOCK_PCI/amdgpu_pm_info" 2>/dev/null)
        mclk=$(printf '%s' "$info" | sed -n 's/^[[:space:]]*\([0-9]*\) MHz (MCLK)/\1/p' | head -1)
        sclk=$(printf '%s' "$info" | sed -n 's/^[[:space:]]*\([0-9]*\) MHz (SCLK)/\1/p' | head -1)
        load=$(printf '%s' "$info" | sed -n 's/^GPU Load: \([0-9]*\) %/\1/p' | head -1)
        printf '%s mclk=%s sclk=%s gpuload=%s\n' "$(date +%H:%M:%S)" "${mclk:-?}" "${sclk:-?}" "${load:-?}" >> "$campaign/logs/$name.clocks"
    fi
}

echo "== $name: LM=$LM WINDOW=$WINDOW ${EXTRA_ENV:-}" >&2
"$LLAMA" "${args[@]}" "$@" >> "$log" 2>&1 &
pid=$!
while kill -0 $pid 2>/dev/null; do sample $pid; sleep "$SAMPLE_S"; done
wait $pid; rc=$?
printf '# rc       %s\n# ended    %s\n' "$rc" "$(date -Is)" >> "$log"

rates=$(grep -oE "(Prompt|Generation): [0-9.]+ t/s" "$log" | tr '\n' ' ')
load=$(grep -oE "load time = +[0-9.]+ ms" "$log" | head -1)
# the load's WALL time, from the log's own per-line timestamps (`MM.SS.mmm.uuu` since process start): the end of
# the model load is when the server reports the model loaded.  A rate arm's log has no `load time` line (that is
# a `-lv 4` perf print), and this is the same clock for every arm.
load_s=$(awk '
    function secs(t,  a) { split(t, a, "."); return a[1]*60 + a[2] + a[3]/1000 + a[4]/1000000 }
    /server_run_i: model loaded/ { printf "%.2f", secs($1); exit }
' "$log")
shape=$(grep -oE "async upload ring: .*" "$log" | head -1)
text=$(python3 "$delivery/scripts/extract-generated.py" "$log" 2>/dev/null)
echo "rc=$rc  $rates ${load} load_s=${load_s:-?}  $text"
[ -n "$shape" ] && echo "           $shape"
exit $rc
