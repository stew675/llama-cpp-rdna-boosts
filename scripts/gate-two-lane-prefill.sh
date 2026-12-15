#!/usr/bin/env bash
# Two-lane prefill gate -- delivery block `0019` (`--two-lane-prefill` / `-tlp`).
#
# NOTE (r535): two-lane prefill was PROMOTED from optional block `0100` into the default delivery as
# official block `0019`.  Run this gate on the normal default build:
#
#   bash scripts/gate-two-lane-prefill.sh                   # this gate, on the delivery build
#
# It is the feature's gate: the arm gate refuses the layouts that cannot pair, and the enabled path is
# reached only by the `--two-lane-prefill` / `-tlp` option (default off).
#
# WHY THIS EXISTS (TODO #390, r502)
#   The pair shares its BACKENDS between the two lanes (`sched_a->backends[i] == sched_b->backends[i]`), so
#   every piece of state that hangs off a backend is shared: the H2D staging slots (`stage_buffer` etc., one
#   set per backend, which is why the pipeline is a SINGLE-lane transport and the pair turns it off), and --
#   the one that matters here -- the routed host-expert engine: its arena, the per-table expert -> slot maps,
#   the in-place admission and the take-over promises are per DEVICE state with a host-side residency policy,
#   with no notion of a lane.  Two interleaved lanes therefore both admit experts into ONE arena and both
#   rewrite the ids a consumer reads.
#
#   That is why the pair is REFUSED on a host-expert / cache-managed tier by the arm gate
#   (`--two-lane-prefill (-tlp) ignored (... host_experts = 1)`, widened at r502 so upstream's `--moe-cache-mib`
#   engine counts too).  The refusal is not caution: with it removed (the r502 negative control) the tier
#   reads -11.8 % at `-ub 2048` (6107/6123 vs 6907/6933 t/s, pinned) and the bench shapes ABORT
#   (`GGML_ASSERT(id >= 0 && id < n_expert)` in the scheduler's ids readback) with real GPU page faults in the
#   kernel journal.  Before r502 the item's re-entry recipe ("partition the staging slots per lane and make the
#   ids readback lane-local") was incomplete: the stage slots are only one of the shared structures, and the
#   arena is the one that cannot be partitionined (a second one does not fit in VRAM).
#
# WHAT IT CHECKS
#   arm `engaged`          the ONE reachable layout (`-sm layer` + any `-ot`, which disables the scheduler's
#                          pipeline parallelism) with `--two-lane-prefill` / `-tlp`
#                            HARD  the census reads `two-lane prefill enabled` AND
#                                  `pair decided: splits a=N b=N, interleaved=1`
#                            HARD  greedy text (no `-lv`) is ONE hash across lanes 1 and 2
#   arm `refused-tensor`   `-sm tensor`: `ignored (n_gpu = 1, ...)`, no enable line
#   arm `refused-hostexp`  `-ncmoe N`: `ignored (... host_experts = 1)`, no enable line, and the greedy text is
#                          the single-lane text (the refusal must not change the answer)
#   arm `refused-moecache` `--moe-cache-mib` + `-ncmoe`: since r507 `--moe-cache-mib` translates to
#                          `MOE_EXPERT_CACHE_MIB_TOTAL` (it no longer sets `cparams.moe_cache_size`, so the
#                          upstream engine is C-API-only and `moe_cache = 1` is not reachable from the CLI); the
#                          cache-managed host tier it sizes is still refused with `host_experts = 1`
#   HARD  `scripts/check-gpu-faults.sh --since` is clean over the gate's own window: an arm that faults but
#         still prints the expected line is the defect, not a pass
#   --self-test            the build under test is the PRE-FIX artifact (no refusal).  The gate must REJECT it
#                          (the host-expert arm arms the pair), which is what makes the refusal arms
#                          non-vacuous; the verdict is printed as SELF-TEST PASS.
#
# USAGE
#   ./gate-two-lane-prefill.sh [options]
#     --model FILE       MoE model with a host-expert tier available (default: Qwen3.6-35B-A3B Q8_0)
#     --prompt FILE      prompt for the text/census arms (default: prompts/prose-rdna-boosts.txt)
#     --device LIST      HIP_VISIBLE_DEVICES (default: 0,1,2 -- a pair needs >= 2 non-CPU backends)
#     --ngen N           generated tokens per text arm (default: 16)
#     --ncmoe N          the host-expert arm's `-ncmoe` (default: 40)
#     --moe-cache-mib N  the cache-managed host-tier arm's `--moe-cache-mib` (default: 8192; must clear the
#                        2048 MiB/device floor on the device count)
#     --build DIR        build directory holding bin/llama-cli (default: ~/llama.cpp/build-rocm;
#                        override with --build or BUILD=)
#     --self-test        expect the PRE-FIX (no-refusal) artifact and require the gate to reject it
#     --keep             keep the logs (they are printed on failure)
#     --no-faults        skip the kernel-journal check (a box with no readable journal)
#   Environment: BUILD, ROCM_DIR, JOBS are not used here.
#
# Exit: 0 pass, 1 a check failed, 2 usage/prerequisite error.
set -uo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO="$(cd "$HERE/.." && pwd)"

BUILD="${BUILD:-$HOME/llama.cpp/build-rocm}"
MODEL="${MODEL:-/llm/models/Qwen3.6/35B-A3B/Q8_0/Qwen3.6-35B-A3B-Q8_0.gguf}"
PROMPT="${PROMPT:-$REPO/prompts/prose-rdna-boosts.txt}"
DEVICE="${DEVICE:-0,1,2}"
NGEN="${NGEN:-16}"
NCMOE="${NCMOE:-40}"
MOECACHE_MIB="${MOECACHE_MIB:-8192}"
CTX="${CTX:-8192}"
B="${B:-2048}"
UB="${UB:-2048}"
THREADS="${THREADS:-16}"
# The two pins a cross-process host-expert text comparison owes: the residency prior (GREEDY-PURITY.md §89)
# and the BLAS library (INVARIANTS.md r44/§44).
PIN="${PIN:-MOE_EXPERT_HEATMAP=load ROCBLAS_USE_HIPBLASLT=0}"
TIMEOUT="${TIMEOUT:-1800}"
FAULTS=1
SELF_TEST=0
KEEP="${KEEP:-0}"
OT='blk\.0\.attn_q\.weight=ROCm0'   # placement-neutral: it only turns the scheduler's pipeline parallelism off

while [ $# -gt 0 ]; do
    case "$1" in
        --model)         MODEL="$2"; shift 2 ;;
        --prompt)        PROMPT="$2"; shift 2 ;;
        --device)        DEVICE="$2"; shift 2 ;;
        --ngen)          NGEN="$2"; shift 2 ;;
        --ncmoe)         NCMOE="$2"; shift 2 ;;
        --moe-cache-mib) MOECACHE_MIB="$2"; shift 2 ;;
        --build)         BUILD="$2"; shift 2 ;;
        --self-test)     SELF_TEST=1; shift ;;
        --keep)          KEEP=1; shift ;;
        --no-faults)     FAULTS=0; shift ;;
        -h|--help) sed -n '2,/^set -uo pipefail/p' "$0" | sed '$d'; exit 0 ;;
        *) echo "unknown argument: $1" >&2; exit 2 ;;
    esac
done

die() { echo "ERROR: $*" >&2; exit 2; }
CLI="$BUILD/bin/llama-cli"
[ -x "$CLI" ] || die "llama-cli not executable: $CLI (set --build or BUILD=; build the delivery set first)"
[ -f "$MODEL" ] || die "model not found: $MODEL (set --model)"
[ -f "$PROMPT" ] || die "prompt not found: $PROMPT (set --prompt)"
[ -x "$HERE/extract-generated.py" ] || die "missing $HERE/extract-generated.py"

LOGDIR="${LOGDIR:-$(mktemp -d)}"
mkdir -p "$LOGDIR"
SINCE="$(date -d '-1 second' '+%Y-%m-%d %H:%M:%S' 2>/dev/null || true)"
cleanup() { [ "$KEEP" -eq 1 ] || rm -rf "$LOGDIR"; }
trap cleanup EXIT

NFAIL=0
NCHECK=0
ok()   { NCHECK=$((NCHECK+1)); echo "  ok   $*"; }
bad()  { NCHECK=$((NCHECK+1)); NFAIL=$((NFAIL+1)); echo "  FAIL $*"; }
note() { echo "  ...  $*"; }

echo "==> two-lane prefill gate (delivery block 0019, TODO #390 / r502)"
echo "    cli    = $CLI"
echo "    model  = $MODEL"
echo "    prompt = $PROMPT (sha256=$(sha256sum "$PROMPT" | awk '{print substr($1,1,16)}')...)"
echo "    gpu=$DEVICE  -c $CTX -b $B -ub $UB  -n $NGEN  -ncmoe $NCMOE  moe-cache $MOECACHE_MIB MiB"
echo "    pins   = $PIN"
echo "    logs   = $LOGDIR"
[ "$SELF_TEST" -eq 1 ] && echo "    MODE   = --self-test (the build must be the PRE-FIX artifact; the gate must REJECT it)"

# run NAME LANES VERBOSE EXTRA...   -> $LOGDIR/NAME.log ; echoes the greedy hash for a text arm
run() {
    local name="$1" lanes="$2" verbose="$3"; shift 3
    local out="$LOGDIR/$name.log"
    local lv=()
    # AGENTS.md (the -lv table): a text/hash arm takes NO -lv; a census/mechanism arm takes -lv 4.
    [ "$verbose" = "1" ] && lv=( -lv 4 )
    local rc=0
    # HSA_DISABLE_COREDUMP_ON_EXCEPTION: a GPU fault otherwise writes a `gpucore.<pid>.gpu` in the CWD -- 60-72
    # GiB, per fault (it filled this box's /home once).  The fault itself is still caught (the journal check),
    # only the dump is off; run the gate from a directory you do not mind a dump in.
    local tlp=()
    case "$lanes" in
        2|long)  tlp=( --two-lane-prefill ) ;;
        short)   tlp=( -tlp ) ;;
        0|1)     ;;
        *) die "run(): unknown lanes value '$lanes'" ;;
    esac
    timeout "$TIMEOUT" env HIP_VISIBLE_DEVICES="$DEVICE" $PIN \
        GGML_SCHED_PAIR_DEBUG=1 HSA_DISABLE_COREDUMP_ON_EXCEPTION=1 \
        "$CLI" -m "$MODEL" -f "$PROMPT" -ngl 99 -fa on \
            -c "$CTX" -b "$B" -ub "$UB" -n "$NGEN" --seed 42 --temp 0 \
            --threads "$THREADS" --no-warmup --single-turn --no-display-prompt \
            "${lv[@]}" "${tlp[@]}" "$@" >"$out" 2>&1 || rc=$?
    printf '%s\n' "$rc" > "$LOGDIR/$name.rc"
    echo "$out"
}

hash_of() {   # the greedy text hash of a no--lv arm (empty on a failed/absent run)
    [ -s "$1" ] || return 0
    "$HERE/extract-generated.py" "$1" 2>/dev/null | awk '{print $3}'
}

have()  { grep -qF "$2" "$1" 2>/dev/null; }
hasnt() { ! grep -qF "$2" "$1" 2>/dev/null; }
rc_ok() { [ "$(cat "$LOGDIR/$1.rc" 2>/dev/null || echo 99)" = "0" ]; }

# --- arm 1: the reachable layout ENGAGES -------------------------------------------------------------
LAYOUT_OT=( -sm layer -ot "$OT" )
echo "-- arm engaged: -sm layer -ot '$OT', --two-lane-prefill census + text default vs -tlp"
log=$(run engaged-census 2 1 "${LAYOUT_OT[@]}")
rc_ok engaged-census || bad "engaged/census: llama-cli exited $(cat "$LOGDIR/engaged-census.rc") -- see $log"
have "$log" "two-lane prefill enabled" \
    && ok "engaged/census: 'two-lane prefill enabled'" \
    || bad "engaged/census: no 'two-lane prefill enabled' line (the pair never armed -- the arms below would be vacuous)"
grep -qE "pair decided: splits a=[0-9]+ b=[0-9]+, interleaved=1" "$log" \
    && ok "engaged/census: 'pair decided: ... interleaved=1'" \
    || bad "engaged/census: no interleaved pair decision ($(grep -m1 'pair decided' "$log" || echo 'none; is the batch wide enough to split?'))"

log1=$(run engaged-l1 1 0 "${LAYOUT_OT[@]}")
log2=$(run engaged-l2 short 0 "${LAYOUT_OT[@]}")
h1=$(hash_of "$log1"); h2=$(hash_of "$log2")
if rc_ok engaged-l1 && rc_ok engaged-l2 && [ -n "$h1" ] && [ "$h1" = "$h2" ]; then
    ok "engaged/text: default == -tlp ($h1)"
else
    bad "engaged/text: default ($h1, rc $(cat "$LOGDIR/engaged-l1.rc" 2>/dev/null)) != -tlp ($h2, rc $(cat "$LOGDIR/engaged-l2.rc" 2>/dev/null))"
fi

# --- arms 2-4: the layouts that must be REFUSED ------------------------------------------------------
# arm NAME LANES EXTRA... ; checks the refusal line, the absence of the enable line, and (for the host-expert
# arm) that both lane settings read ONE text -- a refusal that changes the answer is not a refusal.
refusal_arm() {
    local name="$1" want="$2" text_oracle="$3"; shift 3
    local cen te1 te2
    cen=$(run "$name-census" 2 1 "$@")
    rc_ok "$name-census" && ok "$name/census: run completed" || bad "$name/census: llama-cli exited $(cat "$LOGDIR/$name-census.rc")"
    have "$cen" "$want" && ok "$name/census: '$want'" \
        || bad "$name/census: no '$want' line (the pair was not refused: $(grep -m1 'two-lane-prefill' "$cen" || echo 'no two-lane-prefill refusal line at all'))"
    hasnt "$cen" "two-lane prefill enabled" && ok "$name/census: no 'two-lane prefill enabled'" \
        || bad "$name/census: the pair ARMED on a layout it must refuse"
    if [ "$text_oracle" = "1" ]; then
        te1=$(run "$name-l1" 1 0 "$@")
        te2=$(run "$name-l2" 2 0 "$@")
        local a b
        a=$(hash_of "$te1"); b=$(hash_of "$te2")
        if rc_ok "$name-l1" && rc_ok "$name-l2" && [ -n "$a" ] && [ "$a" = "$b" ]; then
            ok "$name/text: default == requested ($a)"
        else
            bad "$name/text: default ($a) != requested ($b)"
        fi
    fi
}

echo "-- arm refused-tensor: -sm tensor (one Meta backend), --two-lane-prefill"
refusal_arm refused-tensor "n_gpu = 1" 0 -sm tensor

echo "-- arm refused-hostexp: -ncmoe $NCMOE, --two-lane-prefill"
refusal_arm refused-hostexp "host_experts = 1" 1 -sm layer -ncmoe "$NCMOE" -ot "$OT"

echo "-- arm refused-moecache: --moe-cache-mib $MOECACHE_MIB + -ncmoe $NCMOE (cache-managed host tier), --two-lane-prefill"
refusal_arm refused-moecache "host_experts = 1" 1 -sm layer -ncmoe "$NCMOE" -ot "$OT" --moe-cache-mib "$MOECACHE_MIB"

# --- the fault check: an arm that faults but prints the right line is the defect ---------------------
if [ "$FAULTS" -eq 1 ]; then
    if "$HERE/check-gpu-faults.sh" --since "$SINCE" >"$LOGDIR/faults.log" 2>&1; then
        ok "no GPU fault in the kernel journal over this gate's window"
    else
        bad "GPU FAULT during the gate -- see $LOGDIR/faults.log (a refusal that still faults is not a refusal)"
    fi
else
    note "fault check skipped (--no-faults)"
fi

# --- verdict ------------------------------------------------------------------------------------------
echo
if [ "$SELF_TEST" -eq 1 ]; then
    # The point of --self-test: on the PRE-FIX build (no refusal) the host-expert and moe-cache arms must
    # show the pair ARMING.  Any check of those two arms that passed is a check that cannot see the defect.
    if grep -qF "two-lane prefill enabled" "$LOGDIR/refused-hostexp-census.log" 2>/dev/null ||
       grep -qF "two-lane prefill enabled" "$LOGDIR/refused-moecache-census.log" 2>/dev/null; then
        echo "SELF-TEST PASS: the pre-fix build arms the pair on the host-expert / cache-managed tier, i.e. the"
        echo "                refusal arms would catch it ($NFAIL of $NCHECK checks failed as expected)."
        exit 0
    fi
    echo "SELF-TEST FAIL: the build under test did NOT arm the pair on the refused tier -- it is not the pre-fix"
    echo "                artifact (or the arm never reached the gate), so this run proves nothing.  Logs: $LOGDIR"
    KEEP=1
    exit 1
fi

if [ "$NFAIL" -eq 0 ]; then
    echo "PASS: $NCHECK/$NCHECK checks -- the pair engages in the one reachable layout and is REFUSED on the"
    echo "      tensor, host-expert and cache-managed tiers, with the text oracle clean and no GPU fault."
    exit 0
fi
echo "FAIL: $NFAIL of $NCHECK checks failed.  Logs: $LOGDIR (kept)"
KEEP=1
exit 1
