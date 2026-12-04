#!/usr/bin/env bash
# s3/sweep-ub.sh -- the ubatch sweep: does the transport that wins depend on the graph width?
#
# For each (window, ub): default transport (and its decision line), forced gather (FILL_RATIO=1.0,
# carve kept) and forced stage (FILL_RATIO=100, carve kept) -- so the three arms differ in ONE thing,
# the decision.  Every arm at -lv 4 so the census is readable; that costs ~1-3 % of rate and is the
# same cost in all three arms.
set -uo pipefail
cd "$(dirname "$0")"
P=${PROMPT:-$HOME/.cache/rdna-boosts/s3prompts/prose4.txt}
N=${N:-8}
LINES=${LINES:-"512 1024 2048 4096 8192"}
WINDOWS=${WINDOWS:-"0 8192"}
export MODEL=${MODEL:-/llm/models/Qwen3.8/Flash-Next/GSQ-IQ3_XXS/Qwen3.8-Flash-Next-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf}
export CTX=${CTX:-32768} NCMOE=${NCMOE:-48} LME=${LME:-mirror} RATE_LV='-lv 4'

printf '%-8s %-6s %-9s %-9s %-9s %-9s %s\n' ub window transport prefill decode expMiB ratio choice
for W in $WINDOWS; do
  for U in $LINES; do
    for T in default gather stage; do
      export WINDOW=$W UB=$U B=$(( U > 2048 ? U : 2048 ))
      case $T in
        default) EXTRA=() ;; gather) EXTRA=(GGML_SCHED_STAGE_FILL_RATIO=1.0) ;;
        stage)   EXTRA=(GGML_SCHED_STAGE_FILL_RATIO=100) ;;
      esac
      L="sw-ub$U-W$W-$T"
      ./run.sh "$L" "$P" "$N" "${EXTRA[@]}" >/dev/null
      LOGF=$HOME/.cache/rdna-boosts/s3logs/$L.log
      pf=$(grep -o 'Prompt: [0-9.]*' "$LOGF" | tail -1 | awk '{print $2}')
      de=$(grep -o 'Generation: [0-9.]*' "$LOGF" | tail -1 | awk '{print $2}')
      dec=$(grep -o "exposed [0-9.]* MiB / [0-9]* tok" "$LOGF" | head -1 | awk '{print $2}')
      rat=$(grep -o "= [0-9.]*x vs [0-9.]*x -> [A-Za-z]*" "$LOGF" | head -1 | awk '{print $2}')
      cho=$(grep -o "= [0-9.]*x vs [0-9.]*x -> [A-Za-z]*" "$LOGF" | head -1 | awk '{print $5}')
      printf '%-8s %-6s %-9s %-9s %-9s %-9s %-6s %s\n' "$U" "$W" "$T" "${pf:-ERR}" "${de:--}" "${dec:--}" "${rat:--}" "${cho:--}"
    done
  done
done
