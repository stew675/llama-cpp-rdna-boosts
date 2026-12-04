#!/usr/bin/env bash
# HANDOVER-LOADMODE experiment 1's instrument: run ONE arm of the `--load-mode` A/B and sample the
# process's / the driver's host-memory state while it decodes, so a difference is MECHANICAL (a page
# count, a pin, a GTT extent) rather than a rate.
#
#   ./probe.sh <name> [llama-cli args...]
#
# Writes logs/<name>.log (the run) and logs/<name>.samples (a sample per line, every SAMPLE_S seconds).
# Env: MODEL PROMPT N CTX UB WINDOW, plus anything llama-cli should see (pass through).
#
# Why each column (see PROGRESS.md §S3.6/§S3.7): `mmap` vs `none` differ in ONE mechanical thing -- whether
# the model file is a file-backed mapping -- so the columns that can name the lever are the process's page
# fingerprint (RssAnon/RssFile/AnonHugePages/ShmemPmdMapped/VmLck/VmPin/VmSwap) and the driver's two
# host-memory extents (GTT used, VRAM used).  A rate difference with IDENTICAL columns is not this lever.
set -uo pipefail
here=$(cd "$(dirname "$0")" && pwd)
name=$1; shift
mkdir -p "$here/logs"

LLAMA=${LLAMA:-$HOME/llama.cpp/build-rocm/bin/llama-cli}
MODEL=${MODEL:-/llm/models/Qwen3.8/27B/Q4_K_XL/Qwen3.8-27B-UD-Q4_K_XL.gguf}
PROMPT=${PROMPT:-$HOME/.cache/rdna-boosts/s3prompts/prose12.txt}
N=${N:-64}
CTX=${CTX:-131072}
WINDOW=${WINDOW-8192}
SAMPLE_S=${SAMPLE_S:-2}
CARD=${CARD:-card0}

export HIP_VISIBLE_DEVICES=${HIP_VISIBLE_DEVICES:-0}

args=(-m "$MODEL" -ngl 99 -fa on -ctk q8_0 -ctv q8_0 -c "$CTX" -n "$N" -f "$PROMPT"
      --temp 0 --seed 42 --no-display-prompt --single-turn)
if [ -n "$WINDOW" ]; then args+=(--kv-window "$WINDOW"); fi
[ -n "${UB:-}" ] && args+=(-ub "$UB" -b "$UB")

log="$here/logs/$name.log"
smp="$here/logs/$name.samples"
: > "$smp"

sample() {
    local pid=$1
    local st anon file huge shpmd lck pin swap rss gtt vram
    st=$(sed -n 's/^VmRSS:[[:space:]]*\([0-9]*\).*/\1/p;s/^VmLck:[[:space:]]*\([0-9]*\).*/L\1/p' /proc/$pid/status 2>/dev/null | tr '\n' ' ')
    rss=$(awk '/^VmRSS:/{print $2}' /proc/$pid/status 2>/dev/null)
    lck=$(awk '/^VmLck:/{print $2}' /proc/$pid/status 2>/dev/null)
    pin=$(awk '/^VmPin:/{print $2}' /proc/$pid/status 2>/dev/null)
    swap=$(awk '/^VmSwap:/{print $2}' /proc/$pid/status 2>/dev/null)
    read -r anon file huge shpmd < <(awk '/^RssAnon:/{a=$2}/^RssFile:/{f=$2}/^AnonHugePages:/{h=$2}/^ShmemPmdMapped:/{s=$2}END{print a+0, f+0, h+0, s+0}' /proc/$pid/smaps_rollup 2>/dev/null)
    gtt=$(cat /sys/class/drm/$CARD/device/mem_info_gtt_used 2>/dev/null)
    vram=$(cat /sys/class/drm/$CARD/device/mem_info_vram_used 2>/dev/null)
    printf '%s rss_kb=%s rssanon_kb=%s rssfile_kb=%s anonhuge_kb=%s shmempmd_kb=%s vmlck_kb=%s vmpin_kb=%s vmswap_kb=%s gtt=%s vram=%s\n' \
        "$(date +%H:%M:%S)" "${rss:-0}" "${anon:-0}" "${file:-0}" "${huge:-0}" "${shpmd:-0}" "${lck:-0}" "${pin:-0}" "${swap:-0}" "${gtt:-0}" "${vram:-0}" >> "$smp"
}

echo "== $name: $(printf '%q ' "${args[@]}") $*" >&2
"$LLAMA" "${args[@]}" "$@" > "$log" 2>&1 &
pid=$!
while kill -0 $pid 2>/dev/null; do sample $pid; sleep "$SAMPLE_S"; done
wait $pid; rc=$?
echo "rc=$rc" >> "$smp"
grep -oE "(Prompt|Generation): [0-9.]+ t/s" "$log" | tr '\n' ' ' >&2; echo >&2
