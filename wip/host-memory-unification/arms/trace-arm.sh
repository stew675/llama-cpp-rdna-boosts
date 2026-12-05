#!/usr/bin/env bash
# ONE profiled arm: the SAME llama-cli command `run-arm.sh` builds, wrapped in `rocprofv3 --kernel-trace
# --memory-copy-trace`, so the archived engine-level instrument (`archive/work/adaptive-kv-stream-comparison/
# lm/overlap.py`, `decodewin.py`) can be pointed at it.  Glue only: the arguments, the pins and the recipe are
# run-arm.sh's and the archive's (lm/README.md), nothing here is a new instrument.
#
# The RATE this run prints is NOT a rate arm (profiling perturbs it, and this is not where a rate is quoted);
# it is recorded so a trace can be matched to the class it was taken in.
#
#   MODEL=... LM=none EXTRA_ENV="LLAMA_LOAD_RING=pool" ./trace-arm.sh <name> [llama-cli args...]
#
# Traces are ~100-200 MB per arm and go to $TRACE_DIR (default ~/.cache/rdna-boosts/hmu-traces), NEVER /tmp
# (tmpfs on these boxes).  Summarise with overlap.py / decodewin.py, then prune.
set -uo pipefail
here=$(cd "$(dirname "$0")" && pwd)
campaign=$(cd "$here/.." && pwd)
name=${1:?usage: trace-arm.sh <name> [llama-cli args...]}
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
TRACE_DIR=${TRACE_DIR:-$HOME/.cache/rdna-boosts/hmu-traces}
ROCPROF=${ROCPROF:-/opt/rocm-10.2.0-gfx120X/bin/rocprofv3}

export HIP_VISIBLE_DEVICES=${HIP_VISIBLE_DEVICES:-0}
# shellcheck disable=SC2086
if [ -n "${EXTRA_ENV:-}" ]; then export ${EXTRA_ENV}; fi
mkdir -p "$TRACE_DIR"

args=(-m "$MODEL" -ngl 99 -fa on -ctk q8_0 -ctv q8_0 -c "$CTX" -n "$N" -f "$PROMPT"
      --temp 0 --seed 42 --no-display-prompt --single-turn -lm "$LM")
if [ -n "$WINDOW" ]; then args+=(--kv-window "$WINDOW"); fi
if [ -n "${UB:-}" ]; then args+=(-ub "$UB" -b "$UB"); fi

log="$campaign/logs/$name.log"
{
    printf '# traced arm %s\n' "$name"
    printf '# shape    LM=%s WINDOW=%s EXTRA_ENV=%s\n' "$LM" "$WINDOW" "${EXTRA_ENV:-}"
    printf '# started  %s\n' "$(date -Is)"
} > "$log"

echo "== trace $name: LM=$LM ${EXTRA_ENV:-} -> $TRACE_DIR/${name}_{kernel,memory_copy}_trace.csv" >&2
timeout 1800 "$ROCPROF" --kernel-trace --memory-copy-trace -f csv -o "$TRACE_DIR/$name" -- \
    "$LLAMA" "${args[@]}" "$@" >> "$log" 2>&1
rc=$?
printf '# rc       %s\n# ended    %s\n' "$rc" "$(date -Is)" >> "$log"
rates=$(grep -oE "(Prompt|Generation): [0-9.]+ t/s" "$log" | tr '\n' ' ')
echo "rc=$rc $rates"
ls -la "$TRACE_DIR/${name}_"*trace.csv 2>/dev/null | awk '{print "   ", $5, $9}'
exit $rc
