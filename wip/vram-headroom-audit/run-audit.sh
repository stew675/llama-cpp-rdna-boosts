#!/usr/bin/env bash
# run-audit.sh -- run ONE arm under the hipalloc interposer + the delivery's own slab census.
#
#   ./run-audit.sh <name> -- <llama-cli args...>
#
# Env:
#   BIN      build bin dir           (default ~/llama.cpp/build-rocm/bin)
#   OUTDIR   trace/log directory     (default ~/.cache/rdna-boosts/allocaudit)
#   MIN_KIB  smallest allocation logged (default 1024)
#   FREE_HZ  free-VRAM sampler rate  (default 25; 0 = off -- keep it off for a timing arm)
#   EXTRA_ENV  extra VAR=VAL pairs for the run, space separated, quoted
#
# Produces  $OUTDIR/<name>.trace.tsv  and  $OUTDIR/<name>.log
# Then:  ./symbolize.py $OUTDIR/<name>.trace.tsv
set -u
HERE=$(cd "$(dirname "$0")" && pwd)
BIN=${BIN:-$HOME/llama.cpp/build-rocm/bin}
OUTDIR=${OUTDIR:-$HOME/.cache/rdna-boosts/allocaudit}
MIN_KIB=${MIN_KIB:-1024}
FREE_HZ=${FREE_HZ:-25}
EXTRA_ENV=${EXTRA_ENV:-}

if [ $# -lt 3 ] || [ "$2" != "--" ]; then
    sed -n '2,16p' "$0" | sed 's/^# \{0,1\}//'
    exit 2
fi
NAME=$1
shift 2

mkdir -p "$OUTDIR"
TRACE="$OUTDIR/$NAME.trace.tsv"
LOG="$OUTDIR/$NAME.log"
rm -f "$TRACE" "$LOG"

echo "=== arm $NAME"
echo "    trace: $TRACE"
echo "    log:   $LOG"
echo "    args:  $*"

# shellcheck disable=SC2086
env $EXTRA_ENV \
    LD_PRELOAD="$HERE/hipalloc-trace.so" \
    HIPALLOC_TRACE_OUT="$TRACE" \
    HIPALLOC_TRACE_MIN_KIB="$MIN_KIB" \
    HIPALLOC_TRACE_FREE_HZ="$FREE_HZ" \
    GGML_CUDA_SLAB_STATS=1 \
    "$BIN/llama-cli" "$@" >"$LOG" 2>&1
rc=$?

echo "=== exit $rc"
echo "--- slab census (the delivery's own accounting):"
grep -E "SLAB_(STATS|INIT|WIDE_AUX|DECLINE)" "$LOG" | tail -8
echo "--- generated text footer:"
grep -E "^\[ Prompt:|Generation:" "$LOG" | tail -2
echo "--- trace:"
grep -c '^A' "$TRACE" | sed 's/^/     allocation events logged: /'
tail -1 "$TRACE"
exit $rc
