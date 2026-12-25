#!/usr/bin/env bash
# Unified load/lazy-mode gate (r581, block 0012): text identity + mechanism census across the mode x transport
# matrix, bounded eviction/prefetch-drop, cap decline, pageable fallback, env/CLI precedence and unported fallback.
#
# WHAT IT CHECKS (per model; default Qwen4 35B-A3B Q8_0 and Qwen3.8 Flash-Next IQ3_XXS)
#   text arms (no -lv; same-seed greedy text must be byte-identical across every arm):
#     off          --lazy-mode off                       manager bypassed, ordinary tensor under --load-mode
#     auto         --lazy-mode auto                      default (> threshold): unbounded mapped transport
#     auto-below   --lazy-mode auto --lazy-threshold 30000  bypass below threshold
#     on           --lazy-mode on                        unbounded mapped transport
#     bounded      --lazy-mode on --lazy-size 64         bounded row pool (budget 67108864 B)
#     buffered     --lazy-mode on --load-mode buffered   unbounded buffered manager
#     dio          --lazy-mode on --load-mode dio        unbounded buffered manager (unbounded has no hard bound to defend)
#     dio_bounded  --lazy-mode on --load-mode dio --lazy-size 64  bounded unbuffered manager (hard read bound)
#     cap-decline  --lazy-mode on --lazy-size 200000     headroom decline -> unbounded mapped, warned
#     precedence   LLAMA_LAZY_SIZE_MIB=200 + --lazy-size 64  CLI wins, budget 67108864 B
#     noprefetch   LLAMA_PLE_NOPREFETCH=1 --lazy-mode on --lazy-size 64  prefetch/drop census 0, text same
#     pageable     ulimit -l 0 + bounded                  mlock refused, pageable pool, text same
#   long arm (32k ctx, 92 KB in-domain corpus):
#     long off vs long on --lazy-size 4: same text, bounded census evictions > 0, drops > 0, 0 errors/fallbacks
#   unported-arch fallback: if UNPORTED_MODEL is set and exists, --lazy-mode on --load-mode buffered must load and
#     decode with the same text as off (explicit mapping/whole-load fallback warning, not the qwen4exp manager).
#
# Usage:
#   ./scripts/gate-lazy-mode.sh [--keep] [--no-faults] [--quick]
#
# Environment:
#   LLAMA_CLI   default ~/llama.cpp/build-rocm/bin/llama-cli
#   MODEL       first model (default Qwen4-35B-A3B Q8_0 shard 1)
#   MODEL2      second model (default Qwen3.8 Flash-Next IQ3_XXS shard 1; set empty to skip)
#   GPU         HIP_VISIBLE_DEVICES (default 0,1,2)
#   KEEPOUT     log directory (default mktemp -d)
#   UNPORTED_MODEL  optional gemma4/deepseek41/hy_v4_flash GGUF for the unported-arch arm
#
# Exit: 0 = pass, 1 = fail, 2 = usage/prerequisite error.
set -uo pipefail

REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
LLAMA_CLI="${LLAMA_CLI:-$HOME/llama.cpp/build-rocm/bin/llama-cli}"
MODEL="${MODEL:-/llm/models/Qwen4/35B-A3B/Q8_0/Qwen4-35B-A3B-Q8_0-00001-of-00002.gguf}"
MODEL2="${MODEL2-/llm/models/Qwen3.8/Flash-Next/GSQ-IQ3_XXS/Qwen3.8-Flash-Next-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf}"
PROMPT_FILE="${PROMPT_FILE:-$REPO_DIR/prompts/prose-rdna-boosts.txt}"
LONG_PROMPT="${LONG_PROMPT:-$REPO_DIR/prompts/kld-corpus-35b-in-domain.txt}"
GPU="${GPU:-0,1,2}"
CTX="${CTX:-8192}"
UB="${UB:-6144}"
BATCH="${BATCH:-6144}"
NGEN="${NGEN:-16}"
KEEPOUT="${KEEPOUT:-$(mktemp -d)}"
UNPORTED_MODEL="${UNPORTED_MODEL:-}"
mkdir -p "$KEEPOUT"

KEEP=0; FAULTS=1; QUICK=0
for a in "$@"; do
    case "$a" in
        --keep) KEEP=1 ;;
        --no-faults) FAULTS=0 ;;
        --quick) QUICK=1 ;;
        -h|--help) sed -n '2,/^set -uo/p' "$0" | sed 's/^# \{0,1\}//; /^set -uo/d'; exit 0 ;;
        *) echo "usage: $0 [--keep] [--no-faults] [--quick]" >&2; exit 2 ;;
    esac
done
GATE_SINCE_TS="$(date -d '-1 second' '+%Y-%m-%d %H:%M:%S' 2>/dev/null || true)"

CHECKS=0; FAILED=0
hard() { CHECKS=$((CHECKS + 1)); }
fail() { echo "FAIL  $*"; FAILED=$((FAILED + 1)); }
ok()   { echo "  ok  $*"; }
gt0()  { [ -n "${1:-}" ] && awk "BEGIN{exit !(${1} + 0 > 0)}"; }
eq()   { [ -n "${1:-}" ] && [ -n "${2:-}" ] && [ "$1" = "$2" ]; }

[ -x "$LLAMA_CLI" ] || { echo "ERROR: no llama-cli at $LLAMA_CLI" >&2; exit 2; }
[ -f "$PROMPT_FILE" ] || { echo "ERROR: no prompt at $PROMPT_FILE" >&2; exit 2; }

hash_text() { python3 "$REPO_DIR/scripts/extract-generated.py" "$1" 2>/dev/null; }

# One TEXT run (no -lv) and one CENSUS run (-lv 4, -n 1) per arm.
run_arm() {
    local tag="$1" model="$2" prompt="$3" ctx="$4" ngen="$5" ulimit_l="$6" envs="$7" flags="$8"
    local dir="$tag"; mkdir -p "$dir"
    local pre=()
    [ -n "$ulimit_l" ] && pre=(bash -c "ulimit -l $ulimit_l; exec \"\$@\"" bash)
    echo "==> $tag ($envs $flags)"
    # shellcheck disable=SC2086
    "${pre[@]}" env $envs HIP_VISIBLE_DEVICES="$GPU" ROCBLAS_USE_HIPBLASLT=0 MOE_EXPERT_HEATMAP=load \
        timeout 3600 "$LLAMA_CLI" -m "$model" -ngl 99 -sm layer -fa on -c "$ctx" -b "$BATCH" -ub "$UB" \
        --seed 42 --temp 0 -n "$ngen" --no-display-prompt --single-turn $flags \
        -p "$prompt" > "$dir/out.txt" 2> "$dir/err.txt"
    local rc=$?
    if [ $rc -ne 0 ]; then fail "$tag: text run exited $rc"; tail -4 "$dir/err.txt" | sed 's/^/      /'; return 1; fi
    # shellcheck disable=SC2086
    "${pre[@]}" env $envs HIP_VISIBLE_DEVICES="$GPU" ROCBLAS_USE_HIPBLASLT=0 MOE_EXPERT_HEATMAP=load \
        timeout 3600 "$LLAMA_CLI" -m "$model" -ngl 99 -sm layer -fa on -c "$ctx" -b "$BATCH" -ub "$UB" \
        --seed 42 --temp 0 -n 1 --no-display-prompt --single-turn -lv 4 $flags \
        -p "$prompt" > /dev/null 2> "$dir/census.txt"
    rc=$?
    if [ $rc -ne 0 ]; then fail "$tag: census run exited $rc"; tail -4 "$dir/census.txt" | sed 's/^/      /'; return 1; fi
    HASH="$(hash_text "$dir/out.txt")"
    echo "    text=$HASH"
    return 0
}

census_val() { # tag key
    sed -n "s/.*PLE manager census: \([0-9][0-9]*\) hits, \([0-9][0-9]*\) misses, \([0-9][0-9]*\) bytes read, \([0-9][0-9]*\) prefetched, \([0-9][0-9]*\) prefetch dropped, \([0-9][0-9]*\) evictions, \([0-9][0-9]*\) fallbacks, \([0-9][0-9]*\) errors, budget \([0-9][0-9]*\) bytes.*/\1 \2 \3 \4 \5 \6 \7 \8 \9/p" "$1/census.txt" | tail -1 | awk -v k="$2" '{print $((k))}'
}
manager_line() { grep -m1 'unified PLE manager active' "$1/census.txt" || true; }
has_census() { grep -q 'PLE manager census:' "$1/census.txt"; }

run_model() {
    local name="$1" model="$2"; local base="$KEEPOUT/$name"; mkdir -p "$base"
    [ -f "$model" ] || { echo "SKIP: $name model not found at $model"; return 0; }
    local prompt; prompt="$(cat "$PROMPT_FILE")"
    local -A H=()
    for spec in \
        "off::--lazy-mode off" \
        "auto::--lazy-mode auto" \
        "auto_below::--lazy-mode auto --lazy-threshold 30000" \
        "on::--lazy-mode on" \
        "bounded::--lazy-mode on --lazy-size 64" \
        "buffered::--lazy-mode on --load-mode buffered" \
        "dio::--lazy-mode on --load-mode dio" \
        "dio_bounded::--lazy-mode on --load-mode dio --lazy-size 64" \
        "cap_decline::--lazy-mode on --lazy-size 200000" \
        "precedence:LLAMA_LAZY_SIZE_MIB=200:--lazy-mode on --lazy-size 64" \
        "noprefetch:LLAMA_PLE_NOPREFETCH=1:--lazy-mode on --lazy-size 64" \
        "pageable::--lazy-mode on --lazy-size 64"; do
        local tag="${spec%%:*}"; local rest="${spec#*:}"
        local envs="${rest%%:*}"; local flags="${rest#*:}"
        local ul=""; [ "$tag" = pageable ] && ul="0"
        run_arm "$base/$tag" "$model" "$prompt" "$CTX" "$NGEN" "$ul" "$envs" "$flags" || return 1
        H[$tag]="$HASH"
    done
    # text identity against off
    for tag in auto auto_below on bounded buffered dio dio_bounded cap_decline precedence noprefetch pageable; do
        hard
        if eq "${H[$tag]}" "${H[off]}"; then ok "$name text $tag == off"; else fail "$name text $tag != off (${H[$tag]} vs ${H[off]})"; fi
    done
    # mechanism
    hard; if ! has_census "$base/off"; then ok "$name off: no manager census (bypassed)"; else fail "$name off: manager census present"; fi
    hard; if ! has_census "$base/auto_below"; then ok "$name auto-below: manager bypassed"; else fail "$name auto_below: manager active despite threshold"; fi
    hard; if manager_line "$base/auto" | grep -q 'unbounded, mapped transport'; then ok "$name auto: unbounded mapped transport"; else fail "$name auto: expected unbounded mapped transport ($(manager_line "$base/auto"))"; fi
    hard; if manager_line "$base/on" | grep -q 'unbounded, mapped transport'; then ok "$name on: unbounded mapped transport"; else fail "$name on: expected unbounded mapped transport"; fi
    hard; local b_budget; b_budget="$(census_val "$base/bounded" 9)"
    if eq "$b_budget" "67108864"; then ok "$name bounded: budget 67108864"; else fail "$name bounded: budget '$b_budget' != 67108864"; fi
    hard; if manager_line "$base/bounded" | grep -q 'bounded.*transport buffered'; then ok "$name bounded: bounded buffered"; else fail "$name bounded: loader line $(manager_line "$base/bounded")"; fi
    hard; if gt0 "$(census_val "$base/bounded" 4)"; then ok "$name bounded: prefetched > 0 (non-vacuous)"; else fail "$name bounded: prefetched=0 (vacuous)"; fi
    hard; if manager_line "$base/buffered" | grep -q 'unbounded, budget unbounded, transport buffered'; then ok "$name buffered: unbounded buffered"; else fail "$name buffered: $(manager_line "$base/buffered")"; fi
    hard; if manager_line "$base/dio" | grep -q 'unbounded, budget unbounded, transport buffered'; then ok "$name dio: unbounded buffered (issue #650)"; else fail "$name dio: $(manager_line "$base/dio")"; fi
    hard; if manager_line "$base/dio_bounded" | grep -q 'bounded.*transport unbuffered'; then ok "$name dio-bounded: bounded unbuffered"; else fail "$name dio_bounded: $(manager_line "$base/dio_bounded")"; fi
    hard; if eq "$(census_val "$base/dio_bounded" 9)" "67108864"; then ok "$name dio-bounded: budget 67108864"; else fail "$name dio_bounded: budget $(census_val "$base/dio_bounded" 9)"; fi
    hard; if grep -q 'DECLINED.*exceeds 90% of available host memory' "$base/cap_decline/census.txt"; then ok "$name cap-decline: warned"; else fail "$name cap_decline: no headroom decline warning"; fi
    hard; if manager_line "$base/cap_decline" | grep -q 'unbounded, mapped transport'; then ok "$name cap-decline: fell back to unbounded mapped"; else fail "$name cap_decline: no unbounded mapped fallback"; fi
    hard; if eq "$(census_val "$base/precedence" 9)" "67108864"; then ok "$name precedence: CLI --lazy-size 64 wins over env 200"; else fail "$name precedence: budget $(census_val "$base/precedence" 9)"; fi
    hard; if eq "$(census_val "$base/noprefetch" 4)" "0" && eq "$(census_val "$base/noprefetch" 5)" "0"; then ok "$name noprefetch: prefetched/drops 0"; else fail "$name noprefetch: prefetched=$(census_val "$base/noprefetch" 4) drops=$(census_val "$base/noprefetch" 5)"; fi
    hard; if manager_line "$base/pageable" | grep -q 'pageable'; then ok "$name pageable: arena pageable under RLIMIT_MEMLOCK=0"; else fail "$name pageable: expected pageable ($(manager_line "$base/pageable"))"; fi

    if [ "$QUICK" -eq 0 ] && [ -f "$LONG_PROMPT" ]; then
        local lprompt; lprompt="$(cat "$LONG_PROMPT")"
        run_arm "$base/long_off" "$model" "$lprompt" 32768 16 "" "" "--lazy-mode off" || return 1
        local loff="$HASH"
        run_arm "$base/long_bounded" "$model" "$lprompt" 32768 16 "" "" "--lazy-mode on --lazy-size 4" || return 1
        local lb="$HASH"
        hard; if eq "$lb" "$loff"; then ok "$name long text == off"; else fail "$name long text != off ($lb vs $loff)"; fi
        hard; if gt0 "$(census_val "$base/long_bounded" 6)" && gt0 "$(census_val "$base/long_bounded" 5)"; then ok "$name long: evictions/drops > 0 (non-vacuous)"; else fail "$name long: evictions=$(census_val "$base/long_bounded" 6) drops=$(census_val "$base/long_bounded" 5)"; fi
        hard; if eq "$(census_val "$base/long_bounded" 9)" "4194304" && eq "$(census_val "$base/long_bounded" 7)" "0" && eq "$(census_val "$base/long_bounded" 8)" "0"; then ok "$name long: budget 4 MiB, 0 fallbacks/errors"; else fail "$name long: budget=$(census_val "$base/long_bounded" 9) fb=$(census_val "$base/long_bounded" 7) err=$(census_val "$base/long_bounded" 8)"; fi
    fi
    if [ -n "$UNPORTED_MODEL" ] && [ -f "$UNPORTED_MODEL" ]; then
        run_arm "$base/unp_off" "$UNPORTED_MODEL" "$prompt" "$CTX" "$NGEN" "" "" "--lazy-mode off" || return 1
        local uoff="$HASH"
        run_arm "$base/unp_on" "$UNPORTED_MODEL" "$prompt" "$CTX" "$NGEN" "" "" "--lazy-mode on --load-mode buffered" || return 1
        hard; if eq "$HASH" "$uoff"; then ok "unported text == off"; else fail "unported text != off"; fi
    else
        echo "SKIP: unported-arch arm (set UNPORTED_MODEL to a gemma4/deepseek41/hy_v4_flash GGUF)"
    fi
}

run_model qwen4 "$MODEL" || exit 2
[ -n "$MODEL2" ] && { run_model flashnext "$MODEL2" || exit 2; }

if [ "$FAULTS" -eq 1 ] && [ -x "$REPO_DIR/scripts/check-gpu-faults.sh" ]; then
    hard
    if "$REPO_DIR/scripts/check-gpu-faults.sh" --since "$GATE_SINCE_TS" >/dev/null 2>&1; then ok "GPU journal clean"; else fail "GPU fault since $GATE_SINCE_TS"; fi
fi

echo
if [ "$FAILED" -eq 0 ]; then
    echo "gate-lazy-mode: PASS ($CHECKS checks)"
    [ "$KEEP" -eq 0 ] && rm -rf "$KEEPOUT"
    exit 0
fi
echo "gate-lazy-mode: FAIL ($FAILED failed of $CHECKS checks); logs in $KEEPOUT"
exit 1
