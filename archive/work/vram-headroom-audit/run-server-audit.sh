#!/usr/bin/env bash
# run-server-audit.sh -- audit a llama-server run for PER-SESSION (per-request) VRAM growth.
#
#   SERVER_ARGS_FROM_RUNME=1 ./run-server-audit.sh name -- <llama-server args...>
#
# What it does: starts llama-server under the hipalloc interposer with the slab census on, waits for
# /health, then sends one request per prompt with `cache_prompt: false` (so every request is a genuinely
# new session -- the prompt cache would otherwise replay it), and after each request records the free
# VRAM window.  The point is the SERIES: a bounded design returns to its baseline after each request.
#
# Env: HIP_VISIBLE_DEVICES, MIN_KIB, FREE_HZ (as for run-audit.sh)
#      OUTDIR (default ~/.cache/rdna-boosts/allocaudit), PORT (default 8099)
#      PROMPTS  space-separated token counts (default "8192 16384 8192 32768 8192")
#      WAIT_S   readiness timeout in seconds (default 900 -- a 70 GiB host-expert load is slow)
set -u
HERE=$(cd "$(dirname "$0")" && pwd)
BIN=${BIN:-$HOME/llama.cpp/build-rocm/bin}
OUTDIR=${OUTDIR:-$HOME/.cache/rdna-boosts/allocaudit}
MIN_KIB=${MIN_KIB:-512}
FREE_HZ=${FREE_HZ:-25}
PORT=${PORT:-8099}
WAIT_S=${WAIT_S:-900}
PROMPTS=${PROMPTS:-"8192 16384 8192 32768 8192"}
PROMPT_FILE=${PROMPT_FILE:-$OUTDIR/prose-80k.txt}

if [ $# -lt 3 ] || [ "$2" != "--" ]; then
    sed -n '2,20p' "$0" | sed 's/^# \{0,1\}//'
    exit 2
fi
NAME=$1
shift 2

mkdir -p "$OUTDIR"
TRACE="$OUTDIR/$NAME.trace.tsv"
LOG="$OUTDIR/$NAME.log"
SERIES="$OUTDIR/$NAME.series.txt"
rm -f "$TRACE" "$LOG" "$SERIES"

[ -f "$PROMPT_FILE" ] || { echo "missing prompt corpus $PROMPT_FILE"; exit 2; }

echo "=== arm $NAME (server)"
echo "    trace:  $TRACE"
echo "    log:    $LOG"
echo "    series: $SERIES"

free_vram_mib() {
    # the LAST free-VRAM sample the interposer wrote for device 0 -- the same reading, and the same instant,
    # as the allocation events around it (rocm-smi is coarse and its field layout differs between versions)
    awk -F'\t' '$1=="F" && $4==0 {v=$5} END {printf "%d", (v=="" ? -1 : v)}' "$TRACE" 2>/dev/null
}

LD_PRELOAD="$HERE/hipalloc-trace.so" \
HIPALLOC_TRACE_OUT="$TRACE" \
HIPALLOC_TRACE_MIN_KIB="$MIN_KIB" \
HIPALLOC_TRACE_FREE_HZ="$FREE_HZ" \
GGML_CUDA_SLAB_STATS=1 \
    "$BIN/llama-server" "$@" >"$LOG" 2>&1 &
PID=$!
trap 'kill -TERM $PID 2>/dev/null; wait $PID 2>/dev/null' EXIT

echo "--- waiting for /health (pid $PID, up to ${WAIT_S}s)"
for _ in $(seq 1 "$WAIT_S"); do
    if ! kill -0 "$PID" 2>/dev/null; then
        echo "!!! server died during load -- tail of the log:"; tail -25 "$LOG"; exit 1
    fi
    if curl -sf "http://127.0.0.1:$PORT/health" >/dev/null 2>&1; then break; fi
    sleep 1
done
if ! curl -sf "http://127.0.0.1:$PORT/health" >/dev/null 2>&1; then
    echo "!!! /health never came up"; tail -25 "$LOG"; exit 1
fi

REST=$(free_vram_mib)
echo "--- server ready: free VRAM ${REST} MiB (baseline)"
printf "%-8s %-10s %-10s %-10s %-10s\n" request tokens free_before free_after serialized >>"$SERIES"

i=0
for n in $PROMPTS; do
    i=$((i+1))
    before=$(free_vram_mib)
    # a prompt of exactly `n` tokens: the corpus is ~5.2k tokens per copy, so take a byte slice
    bytes=$(( n * 257184 / 83936 ))
    head -c "$bytes" "$PROMPT_FILE" | iconv -f utf-8 -t utf-8 -c > "$OUTDIR/.req.txt"
    # the body goes through a FILE: a single argv entry is capped at 128 KiB (MAX_ARG_STRLEN), so a prompt
    # longer than ~44k tokens could not be passed as `-d "$body"` at all -- execve failed and curl was never
    # run (the harness reported exit 126 and the request never reached the server).
    jq -n --rawfile p "$OUTDIR/.req.txt" --argjson n "$n" \
        '{prompt: $p, n_predict: 4, temperature: 0, cache_prompt: false, stream: false}' \
        > "$OUTDIR/.body.json"
    t0=$(date +%s)
    resp=$(curl -s --max-time 900 -H 'Content-Type: application/json' \
        --data-binary "@$OUTDIR/.body.json" "http://127.0.0.1:$PORT/completion")
    rc=$?
    dt=$(( $(date +%s) - t0 ))
    after=$(free_vram_mib)
    ok=$(echo "$resp" | jq -r 'if .content then "ok" else (.error // "no-content") end' 2>/dev/null || echo parse-fail)
    printf "%-8s %-10s %-10s %-10s %-10ss\n" "$i" "$n" "$before" "$after" "$dt" >>"$SERIES"
    echo "--- req $i: ${n} tokens, ${dt}s, free ${before} -> ${after} MiB, result=${ok} (curl $rc)"
    rm -f "$OUTDIR/.req.txt" "$OUTDIR/.body.json"
    sleep 2
done

echo "--- stopping the server"
kill -TERM "$PID" 2>/dev/null
wait "$PID" 2>/dev/null
trap - EXIT

echo
echo "=== series (free VRAM in MiB before/after each request -- a ratchet is the answer)"
cat "$SERIES"
echo
echo "=== the delivery's own census (last lines):"
grep -a "SLAB_STATS" "$LOG" | tail -4
echo
echo "=== library / big allocations seen during the run (symbolize for the callers):"
"$HERE/symbolize.py" "$TRACE" --min-mib 8 --top 12 2>&1 | sed -n '/free-VRAM timeline/,$p' | head -30
