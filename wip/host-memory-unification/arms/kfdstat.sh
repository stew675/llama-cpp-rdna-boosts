#!/usr/bin/env bash
# What the KFD exposes about a live process: sample /sys/kernel/debug/kfd/proc/<pid>/ every second while
# an arm decodes.  The handover (HANDOVER-LOADMODE.md §3) says this box has no `stats` file; that was read
# with no KFD context live, so check again *during* a run.
#   ./kfdstat.sh <name> [llama-cli args...]
set -uo pipefail
here=$(cd "$(dirname "$0")/.." && pwd)   # campaign root: logs go beside run-arm.sh's
name=$1; shift
mkdir -p "$here/logs"
LLAMA=${LLAMA:-$HOME/llama.cpp/build-rocm/bin/llama-cli}
MODEL=${MODEL:-/llm/models/Qwen3.8/27B/Q4_K_XL/Qwen3.8-27B-UD-Q4_K_XL.gguf}
PROMPT=${PROMPT:-$HOME/.cache/rdna-boosts/s3prompts/prose12.txt}
export HIP_VISIBLE_DEVICES=${HIP_VISIBLE_DEVICES:-0}
"$LLAMA" -m "$MODEL" -ngl 99 -fa on -ctk q8_0 -ctv q8_0 -c 131072 -n "${N:-256}" -f "$PROMPT" \
    --kv-window "${WINDOW-8192}" --temp 0 --seed 42 --no-display-prompt --single-turn "$@" \
    > "$here/logs/$name.log" 2>&1 &
pid=$!
out="$here/logs/$name.kfd"
: > "$out"
while kill -0 $pid 2>/dev/null; do
    for d in $(sudo -n ls /sys/kernel/debug/kfd/proc/ 2>/dev/null); do
        # the KFD dir is per-PROCESS (tgid), our child is in it under its own tgid
        printf '== %s pid-dir=%s files: %s\n' "$(date +%H:%M:%S)" "$d" \
            "$(sudo -n ls /sys/kernel/debug/kfd/proc/$d 2>/dev/null | tr '\n' ' ')" >> "$out"
        for f in $(sudo -n ls /sys/kernel/debug/kfd/proc/$d 2>/dev/null); do
            printf -- '-- %s:\n' "$f" >> "$out"
            sudo -n cat "/sys/kernel/debug/kfd/proc/$d/$f" 2>/dev/null | head -40 >> "$out"
        done
    done
    sleep 2
done
wait $pid
grep -oE "Generation: [0-9.]+ t/s" "$here/logs/$name.log"
