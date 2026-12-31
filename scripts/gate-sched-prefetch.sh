#!/usr/bin/env bash
# Scheduler prefetch gate: the post-compute half of the split-input prefetch (issue #434, r458).
#
# WHY THIS EXISTS
#   The scheduler prefetches the next split's host-destined inputs with `get_tensor_async` and one event, so the
#   next split waits on a copy that is already in flight instead of synchronizing the source device per input.
#   Before r458 that pass DECLINED every input the current split produces -- which is exactly the shape of a CPU
#   split in a routed-MoE graph, because the GPU split before it produces the routed input.  Each such input then
#   took `ggml_backend_synchronize(source)` plus a blocking copy in `ggml_backend_sched_copy_input`, i.e. 16 full
#   source-device drains per decoded token on an 8-layer `-ncmoe` shape; r458 adds a second prefetch pass that
#   runs after the split's compute is enqueued and covers those inputs with the same one event.
#
# WHAT THIS GATE PROVES (and what it does not)
#   * PROVES the second pass FIRES and that it changes nothing else: `GGML_SCHED_PREFETCH_LOG=1` must print at
#     least one `prefetched N input(s), D of them after the split's compute` line with D > 0 on the hosted-expert
#     arms, and every line must read `0 of them after` with `GGML_SCHED_PREFETCH_AFTER=0` (the pre-r458 arm) --
#     so a green text comparison cannot be a comparison of two identical runs.
#   * PROVES the answer does not move: the default and the `GGML_SCHED_PREFETCH_AFTER=0` arm must read ONE
#     same-seed greedy text on the 1-device hosted shape, on the same shape with the expert cache ON (the default
#     path), on the 2-device `-sm tensor` shape and on a dense control with no CPU split at all.
#   * Since r459 the TENSOR-SPLIT arm is graded like the others, and it is the arm that caught the r458 cut's own
#     regression: a Meta backend used to refuse the window of a VIEW of a just-computed tensor
#     (`GGML_BACKEND_SPLIT_AXIS_UNKNOWN`), so r458 declined it there.  `ggml_backend_meta_split_plan` now plans that
#     window against the base, so section B must see the pass FIRE -- through the Meta backend, at a prefill width
#     (the r458 cut aborted only there) -- and read the same text.
#   * DOES NOT assert a rate.  The win is a host-stall removal and is shape-dependent (r458: +12.2 % tg on
#     Qwen3.6-35B-A3B Q4_K_M `-ncmoe 8`, +1.1 % on a qwen4exp Q8_0 2-device `-ncmoe 8` whose decode step is
#     dominated by the PLE host gather); the rate pair belongs in the benchmarks record, not in a gate that has
#     to be green on a noisy box.  What the gate pins is the mechanism and the neutrality.
#
# USAGE
#   ./gate-sched-prefetch.sh                       # default: Qwen3.6-35B-A3B Q4_K_M, 1 device + 0,2
#   MODEL=... NCMOE=16 ./gate-sched-prefetch.sh
#   KEEPOUT=/tmp/keep ./gate-sched-prefetch.sh     # keep the logs
#
# ENV: LLAMA_CLI (default ~/llama.cpp/build-rocm/bin/llama-cli), MODEL, DENSE, DEV (default 0), DEV2 (default 0,2),
#      NCMOE (default 8), NGEN (default 192), PROMPT (default prompts/code-python.txt), KEEPOUT, SKIP_META=1.
# Exit: 0 = PASS, 1 = FAIL, 2 = usage/prerequisite error.

set -uo pipefail

REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
LLAMA_CLI="${LLAMA_CLI:-$HOME/llama.cpp/build-rocm/bin/llama-cli}"
MODEL="${MODEL:-/llm/models/Qwen3.6/35B-A3B/Q4_K_M/Qwen3.6-35B-A3B-UD-Q4_K_M.gguf}"
DENSE="${DENSE:-/llm/models/Qwen3.5/4B/Q8_0/Qwen3.5-4B-Q8_0.gguf}"
DEV="${DEV:-0}"
DEV2="${DEV2:-0,2}"
NCMOE="${NCMOE:-8}"
NGEN="${NGEN:-192}"
PROMPT="${PROMPT:-$REPO_DIR/prompts/code-python.txt}"
SKIP_META="${SKIP_META:-0}"
KEEPOUT="${KEEPOUT:-$(mktemp -d)}"

START="$(date '+%Y-%m-%d %H:%M:%S')"

fails=0
pass() { printf 'PASS  %s\n' "$*"; }
fail() { printf 'FAIL  %s\n' "$*"; fails=$((fails + 1)); }
info() { printf 'INFO  %s\n' "$*"; }
die()  { echo "gate-sched-prefetch: $*" >&2; exit 2; }

[ -x "$LLAMA_CLI" ] || die "no llama-cli at $LLAMA_CLI"
[ -f "$MODEL" ]     || die "no model at $MODEL"
[ -f "$PROMPT" ]    || die "no prompt at $PROMPT"
mkdir -p "$KEEPOUT" || die "cannot create $KEEPOUT"

# One load, one generation.  `MOE_EXPERT_CACHE_MIB=0` + `GGML_MOE_HOST_OFFLOAD=0` is the plain CPU-expert
# placement the fix reaches (issue #434's own configuration); `MOE_HOST_POOL_PIN`/`-lme` are left alone so the
# hosted set resolves the way a consumer's does.  `-lv 4` only on the census arm (it pollutes the text stream).
run_arm() {   # run_arm <tag> <after 0|1> <dev> <shape: hosted|hosted_cache|dense> <lv 0|4> [extra...]
    local tag=$1 after=$2 dev=$3 shape=$4 lv=$5; shift 5
    local -a envs=(HIP_VISIBLE_DEVICES="$dev" ROCBLAS_USE_HIPBLASLT=0 MOE_EXPERT_HEATMAP=load)
    local -a args=(-m "$MODEL" -ngl 99 -fa on -ctk q8_0 -ctv q8_0 -f "$PROMPT" -n "$NGEN"
                   --seed 42 --temp 0 --no-display-prompt --single-turn)
    case "$shape" in
        hosted)       envs+=(MOE_EXPERT_CACHE_MIB=0 GGML_MOE_HOST_OFFLOAD=0); args+=(-ncmoe "$NCMOE") ;;
        hosted_cache) args+=(-ncmoe "$NCMOE") ;;
        hosted_meta)  envs+=(MOE_EXPERT_CACHE_MIB=0 GGML_MOE_HOST_OFFLOAD=0); args+=(-ncmoe "$NCMOE" -sm tensor) ;;
        dense)        args=(-m "$DENSE" -ngl 99 -fa on -f "$PROMPT" -n "$NGEN" --seed 42 --temp 0
                            --no-display-prompt --single-turn) ;;
        *) die "unknown shape $shape" ;;
    esac
    [ "$after" = 1 ] && envs+=(GGML_SCHED_PREFETCH_AFTER=1) || envs+=(GGML_SCHED_PREFETCH_AFTER=0)
    [ "$lv" = 4 ] && { args+=(-lv 4); envs+=(GGML_SCHED_PREFETCH_LOG=1); }
    # one combined stream: the generated text AND the logs live in one file, which is what
    # scripts/extract-generated.py expects (it drops llama's own log lines from the span)
    env "${envs[@]}" timeout -s KILL 1800 "$LLAMA_CLI" "${args[@]}" "$@" \
        >"$KEEPOUT/$tag.out" 2>&1
    echo $?
}

hash_of() { python3 "$REPO_DIR/scripts/extract-generated.py" "$KEEPOUT/$1.out" 2>/dev/null | sed -n 's/.*sha=//p'; }
len_of()  { python3 "$REPO_DIR/scripts/extract-generated.py" "$KEEPOUT/$1.out" 2>/dev/null | sed -n 's/^\([0-9]*\).*/\1/p'; }
# the census: `<n> input(s), <d> of them after the split's compute` -> total inputs and after-compute inputs
deferred_of() { grep -ho "prefetched [0-9]* input(s), [0-9]* of them after" "$KEEPOUT/$1.out" 2>/dev/null | \
                sed -n 's/.*, \([0-9]*\) of them after/\1/p' | awk '{s+=$1} END {print s+0}'; }

echo "== scheduler prefetch gate (issue #434, r458)"
echo "   cli=$LLAMA_CLI"
echo "   model=$MODEL  dense=$DENSE  ncmoe=$NCMOE  ngen=$NGEN"
echo "   devices: $DEV (layer) / $DEV2 (tensor)   logs=$KEEPOUT"

# ---- section A: the 1-device hosted shape, the class the fix reaches ------------------------------------------
if run_arm A_ref 1 "$DEV" hosted 0 >/dev/null; then :; else fail "A ref run (exit $?)"; fi
run_arm A_off 0 "$DEV" hosted 0 >/dev/null || fail "A off run"
run_arm A_ref_c 1 "$DEV" hosted 4 >/dev/null || fail "A ref census run"
run_arm A_off_c 0 "$DEV" hosted 4 >/dev/null || fail "A off census run"

a_ref=$(hash_of A_ref); a_off=$(hash_of A_off)
info "A text: after=$a_ref  off=$a_off  (${#a_ref} / ${#a_off} hex chars)"
if [ -n "$a_ref" ] && [ "$a_ref" = "$a_off" ]; then pass "A same-seed greedy text identical (after == off)"
else fail "A same-seed greedy text differs (after=$a_ref off=$a_off)"; fi
if [ -n "$(len_of A_ref)" ] && [ "$(len_of A_ref)" -gt 400 ]; then pass "A text length $(len_of A_ref) chars (non-trivial generation)"
else fail "A generation is too short to judge ($(len_of A_ref) chars)"; fi

a_def=$(deferred_of A_ref_c); a_def0=$(deferred_of A_off_c)
info "A census: after-compute prefetched inputs per graph: default=$a_def  GGML_SCHED_PREFETCH_AFTER=0=$a_def0"
if [ "${a_def:-0}" -gt 0 ]; then pass "A the post-compute prefetch FIRES on the hosted shape ($a_def input(s))"
else fail "A the post-compute prefetch never fired -- the arm is vacuous (no CPU split?)"; fi
if [ "${a_def0:-1}" -eq 0 ]; then pass "A GGML_SCHED_PREFETCH_AFTER=0 reproduces the pre-r458 pass (0 after the compute)"
else fail "A the kill switch did not restore the pre-r458 pass ($a_def0 after the compute)"; fi

# ---- section B: the same shape under a tensor split (the Meta backend's get_tensor_async) ---------------------
if [ "$SKIP_META" = 1 ]; then
    info "B skipped (SKIP_META=1)"
else
    # B's text arm is a PREFILL-width graph on purpose: the r458 cut's declination aborted only there
    run_arm B_ref 1 "$DEV2" hosted_meta 0 >/dev/null || fail "B ref run"
    run_arm B_off 0 "$DEV2" hosted_meta 0 >/dev/null || fail "B off run"
    run_arm B_ref_c 1 "$DEV2" hosted_meta 4 >/dev/null || fail "B ref census run"
    b_ref=$(hash_of B_ref); b_off=$(hash_of B_off)
    info "B text (-sm tensor): after=$b_ref  off=$b_off"
    if [ -n "$b_ref" ] && [ "$b_ref" = "$b_off" ]; then pass "B same-seed greedy text identical under -sm tensor"
    else fail "B same-seed greedy text differs under -sm tensor (after=$b_ref off=$b_off)"; fi
    b_def=$(deferred_of B_ref_c)
    info "B census: after-compute prefetched inputs per graph: default=$b_def"
    if [ "${b_def:-0}" -gt 0 ]; then pass "B the post-compute prefetch fires through the Meta backend ($b_def input(s))"
    else fail "B vacuous under -sm tensor: a Meta backend took no deferred copy (the r458 cut's declination is back)"; fi
fi

# ---- section C: the DEFAULT path (expert cache on) must not move ---------------------------------------------
run_arm C_ref 1 "$DEV" hosted_cache 0 >/dev/null || fail "C ref run"
run_arm C_off 0 "$DEV" hosted_cache 0 >/dev/null || fail "C off run"
c_ref=$(hash_of C_ref); c_off=$(hash_of C_off)
info "C text (expert cache on, the default path): after=$c_ref  off=$c_off"
if [ -n "$c_ref" ] && [ "$c_ref" = "$c_off" ]; then pass "C same-seed greedy text identical on the default path"
else fail "C the default path's text moved (after=$c_ref off=$c_off)"; fi

# ---- section D: a dense control with no CPU split: the change must be inert ----------------------------------
run_arm D_ref 1 "$DEV" dense 0 >/dev/null || fail "D ref run"
run_arm D_off 0 "$DEV" dense 0 >/dev/null || fail "D off run"
run_arm D_ref_c 1 "$DEV" dense 4 >/dev/null || fail "D ref census run"
d_ref=$(hash_of D_ref); d_off=$(hash_of D_off)
info "D text (dense control): after=$d_ref  off=$d_off"
if [ -n "$d_ref" ] && [ "$d_ref" = "$d_off" ]; then pass "D dense control text identical"
else fail "D dense control text moved (after=$d_ref off=$d_off)"; fi
d_def=$(deferred_of D_ref_c)
info "D census: after-compute prefetched inputs per graph: $d_def"
if [ "${d_def:-1}" -eq 0 ]; then pass "D inert on a dense graph (no CPU split, nothing deferred)"
else fail "D the dense control reached the post-compute prefetch ($d_def) -- the control is not a control"; fi

# ---- GPU faults ---------------------------------------------------------------------------------------------
if [ -x "$REPO_DIR/scripts/check-gpu-faults.sh" ]; then
    if "$REPO_DIR/scripts/check-gpu-faults.sh" --since "$START" >"$KEEPOUT/gpu-faults.out" 2>&1; then
        pass "no GPU fault in this gate's journal window"
    else
        fail "GPU fault reported: $(tail -3 "$KEEPOUT/gpu-faults.out" | tr '\n' ' ')"
    fi
fi

echo
if [ "$fails" -eq 0 ]; then
    echo "SCHED_PREFETCH=PASS"
    exit 0
fi
echo "SCHED_PREFETCH=FAIL ($fails check(s) failed)"
exit 1
