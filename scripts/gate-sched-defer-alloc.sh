#!/usr/bin/env bash
# Scheduler multi-device alloc-sync deferral gate: GGML_SCHED_DEFER_ALLOC_SYNC (default ON, kill switch =0).
#
# WHY THIS EXISTS (contributor PR #696, r705; 3-GPU fix r721, TODO #512 retired)
#   ggml_backend_sched_alloc_splits() synchronizes every backend on a multi-device scheduler before a graph
#   re-point, even when buffers did not grow.  With -sm layer the full sync serializes pipeline stages.
#   GGML_SCHED_DEFER_ALLOC_SYNC (default ON; =0 restores the full sync) skips that sync when no buffer grows and
#   the scheduler is not Meta, and makes the two blocking split-input copy fallbacks wait for every recorded
#   copy-slot event on their destination backend while the deferral is active.  Waiting all copy-slot events
#   (not a whole-backend synchronize) covers every in-flight graph without waiting the cross-device event the
#   current graph has already queued on that stream -- the r705 full-backend sync serialized the pipeline stages
#   on 3+ devices and caused the 3-GPU Flash-Next decode regression (TODO #512, fixed r721).
#
# WHAT THIS GATE PROVES
#   * Default ON: the unset/default arm and GGML_SCHED_DEFER_ALLOC_SYNC=1 both print exactly one activation line
#     `skipped the multi-device sync on a non-growing re-point (N async device(s))` on a 2/3-device -sm layer
#     scheduler; GGML_SCHED_DEFER_ALLOC_SYNC=0 prints none (kill switch) and restores the full sync.
#   * Bit-neutrality: same-seed greedy text is byte-identical across default / =0 / =1 on the 2-device -sm layer
#     arm and the 1-device control, and across default / =0 / =1 on the 2-device -sm tensor arm.
#   * Inert outside the active condition: the census line is ABSENT on 1 device and on -sm tensor (Meta backend),
#     and the 2-device -sm tensor text is unchanged.
#   * If a 3rd served GPU is available: the default and =1 arms activate with `(3 async device(s))`, read the
#     same text, and a decode-rate check (`llama-bench` tg128, default ON vs =0) must be within RATE_MIN_PCT
#     (default 90 %) -- the r705 full-backend-sync bug read -17..-20 % here.
#   * GPU kernel journal clean over the gate window (`--no-faults` skips).
#
# USAGE
#   ./gate-sched-defer-alloc.sh [--no-faults] [--keep]
# Env: LLAMA_CLI, LLAMA_BENCH, MODEL, PROMPT, GPU1 (default 0), GPU2 (default 0,1), GPU3 (default 0,1,2), CTX, B, UB,
#      NGEN, BENCH_P, BENCH_N, BENCH_R, RATE_MIN_PCT, TIMEOUT, KEEPOUT
# Exit: 0 PASS, 1 FAIL, 2 usage/prerequisite error.
set -uo pipefail

REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
LLAMA_CLI="${LLAMA_CLI:-$HOME/llama.cpp/build-rocm/bin/llama-cli}"
LLAMA_BENCH="${LLAMA_BENCH:-$(dirname "$LLAMA_CLI")/llama-bench}"
MODEL="${MODEL:-/llm/models/Qwen3.5/4B/Q8_0/Qwen3.5-4B-Q8_0.gguf}"
PROMPT="${PROMPT:-$REPO_DIR/prompts/code-python.txt}"
GPU1="${GPU1:-0}"
GPU2="${GPU2:-0,1}"
GPU3="${GPU3:-0,1,2}"
CTX="${CTX:-4096}"
B="${B:-512}"
UB="${UB:-512}"
NGEN="${NGEN:-32}"
BENCH_P="${BENCH_P:-64}"
BENCH_N="${BENCH_N:-128}"
BENCH_R="${BENCH_R:-2}"
RATE_MIN_PCT="${RATE_MIN_PCT:-90}"
TIMEOUT="${TIMEOUT:-600}"
KEEPOUT="${KEEPOUT:-}"
FAULTS=1
KEEP=0

for arg in "$@"; do
    case "$arg" in
        --no-faults) FAULTS=0 ;;
        --keep)      KEEP=1 ;;
        -h|--help)   sed -n '2,/^set -uo/p' "$0" | sed 's/^# \{0,1\}//; /^set -uo/d'; exit 0 ;;
        *) echo "gate-sched-defer-alloc: unknown argument: $arg" >&2; exit 2 ;;
    esac
done

die() { echo "gate-sched-defer-alloc: $*" >&2; exit 2; }
[ -x "$LLAMA_CLI" ] || die "no llama-cli at $LLAMA_CLI"
[ -x "$LLAMA_BENCH" ] || die "no llama-bench at $LLAMA_BENCH"
[ -f "$MODEL" ]     || die "no model at $MODEL"
[ -f "$PROMPT" ]    || die "no prompt at $PROMPT"
[ -x "$REPO_DIR/scripts/extract-generated.py" ] || die "missing scripts/extract-generated.py"
[ -x "$REPO_DIR/scripts/check-gpu-faults.sh" ] || die "missing scripts/check-gpu-faults.sh"

if [ -n "$KEEPOUT" ]; then mkdir -p "$KEEPOUT" || die "cannot create $KEEPOUT"; else KEEPOUT="$(mktemp -d)"; fi
cleanup() { [ "$KEEP" -eq 1 ] || rm -rf "$KEEPOUT"; }
trap cleanup EXIT

SINCE="$(date -d '-1 second' '+%Y-%m-%d %H:%M:%S' 2>/dev/null || true)"
FAILS=0
pass() { printf 'PASS  %s\n' "$*"; }
fail() { printf 'FAIL  %s\n' "$*"; FAILS=$((FAILS + 1)); }
info() { printf 'INFO  %s\n' "$*"; }
skip() { printf 'SKIP  %s\n' "$*"; }

# count the ROCm devices the chosen visibility list yields
DEVCOUNT="$(HIP_VISIBLE_DEVICES="$GPU3" "$LLAMA_CLI" --list-devices 2>&1 | grep -cE '^[[:space:]]*ROCm[0-9]+:' || true)"
DEVCOUNT="${DEVCOUNT:-0}"
HAVE2=0; [ "$DEVCOUNT" -ge 2 ] && HAVE2=1
HAVE3=0; [ "$DEVCOUNT" -ge 3 ] && HAVE3=1

echo "==> scheduler alloc-sync deferral gate (PR #696, r705; r721 default ON, gate 95)"
echo "    cli=$LLAMA_CLI  bench=$LLAMA_BENCH  model=$(basename "$MODEL")  served_devices=$DEVCOUNT"
echo "    gpu1=$GPU1 gpu2=$GPU2 gpu3=$GPU3  logs=$KEEPOUT"

# run_arm <tag> <gpu> <defer:unset|0|1> <split:layer|tensor> <lv:0|4>
run_arm() {
    local tag="$1" gpu="$2" defer="$3" sm="$4" lv="$5"
    local -a envs=(HIP_VISIBLE_DEVICES="$gpu" ROCBLAS_USE_HIPBLASLT=0 MOE_EXPERT_HEATMAP=load
                   HSA_DISABLE_COREDUMP_ON_EXCEPTION=1)
    [ "$defer" != unset ] && envs+=(GGML_SCHED_DEFER_ALLOC_SYNC="$defer")
    local -a args=(-m "$MODEL" -ngl 99 -sm "$sm" -c "$CTX" -b "$B" -ub "$UB"
                   -n "$NGEN" --seed 42 --temp 0 --no-display-prompt --single-turn -f "$PROMPT")
    [ "$lv" = 4 ] && args+=(-lv 4)
    ( cd "$KEEPOUT" && env "${envs[@]}" timeout "$TIMEOUT" "$LLAMA_CLI" "${args[@]}" \
        >"$KEEPOUT/$tag.out" 2>&1 )
    local rc=$?
    echo "$rc" > "$KEEPOUT/$tag.rc"
    return 0
}
rc_of()    { cat "$KEEPOUT/$1.rc"; }
hash_of()  { python3 "$REPO_DIR/scripts/extract-generated.py" "$KEEPOUT/$1.out" 2>/dev/null | sed -n 's/.*sha=//p'; }
chars_of() { python3 "$REPO_DIR/scripts/extract-generated.py" "$KEEPOUT/$1.out" 2>/dev/null | sed -n 's/^\([0-9]*\).*/\1/p'; }
census_of(){ grep -h "GGML_SCHED_DEFER_ALLOC_SYNC: skipped the multi-device sync" "$KEEPOUT/$1.out" 2>/dev/null; }
census_n() { census_of "$1" | wc -l | tr -d ' '; }

# ---- 1-device control: default ON must be inert (no skip, same text) -----------------------------------------
run_arm d1_default "$GPU1" unset layer 0
run_arm d1_zero    "$GPU1" 0     layer 0
run_arm d1_on      "$GPU1" 1     layer 0
run_arm d1_default_lv "$GPU1" unset layer 4
run_arm d1_on_lv   "$GPU1" 1     layer 4
for a in d1_default d1_zero d1_on d1_default_lv d1_on_lv; do
    [ "$(rc_of "$a")" = 0 ] && pass "$a exit 0" || fail "$a exit $(rc_of "$a")"
done
h1_def="$(hash_of d1_default)"; h1_z="$(hash_of d1_zero)"; h1_on="$(hash_of d1_on)"
if [ -n "$h1_def" ] && [ "$h1_def" = "$h1_z" ] && [ "$h1_def" = "$h1_on" ]; then pass "1-device text identical (default == =0 == =1)"
else fail "1-device text differs (default=$h1_def zero=$h1_z on=$h1_on)"; fi
if [ "$(census_n d1_default_lv)" -eq 0 ] && [ "$(census_n d1_on_lv)" -eq 0 ]; then pass "1-device default/=1 print no deferral census (inert)"
else fail "1-device printed the deferral census (skip must require >1 async device)"; fi

# ---- 2-device -sm layer: the feature's target ---------------------------------------------------------------
if [ "$HAVE2" != 1 ]; then
    skip "2-device arms skipped: only $DEVCOUNT ROCm device(s) visible"
else
    run_arm d2_default   "$GPU2" unset layer 0
    run_arm d2_off       "$GPU2" 0     layer 0
    run_arm d2_on        "$GPU2" 1     layer 0
    run_arm d2_default_lv "$GPU2" unset layer 4
    run_arm d2_off_lv    "$GPU2" 0     layer 4
    run_arm d2_on_lv     "$GPU2" 1     layer 4
    for a in d2_default d2_off d2_on d2_default_lv d2_off_lv d2_on_lv; do
        [ "$(rc_of "$a")" = 0 ] && pass "$a exit 0" || fail "$a exit $(rc_of "$a")"
    done
    h2d="$(hash_of d2_default)"; h2o="$(hash_of d2_off)"; h2n="$(hash_of d2_on)"
    info "2-device layer text: default=$h2d off=$h2o on=$h2n ($(chars_of d2_on) chars)"
    if [ -n "$h2d" ] && [ "$h2d" = "$h2o" ] && [ "$h2d" = "$h2n" ]; then
        pass "2-device -sm layer text identical across default / =0 / =1"
    else
        fail "2-device -sm layer text differs (default=$h2d off=$h2o on=$h2n)"
    fi
    if [ "$(census_n d2_off_lv)" -eq 0 ]; then
        pass "2-device =0 prints no deferral census (kill switch truthful)"
    else
        fail "2-device =0 printed the deferral census (kill switch must restore the full sync)"
    fi
    c2d="$(census_n d2_default_lv)"; c2n="$(census_n d2_on_lv)"
    if [ "$c2d" -eq 1 ] && census_of d2_default_lv | grep -q "(2 async device(s))"; then
        pass "2-device default prints exactly one deferral census: 2 async device(s)"
    else
        fail "2-device default deferral census count=$c2d (want 1 with '2 async device(s)'): $(census_of d2_default_lv | head -1)"
    fi
    if [ "$c2n" -eq 1 ] && census_of d2_on_lv | grep -q "(2 async device(s))"; then
        pass "2-device =1 prints exactly one deferral census: 2 async device(s)"
    else
        fail "2-device =1 deferral census count=$c2n (want 1 with '2 async device(s)'): $(census_of d2_on_lv | head -1)"
    fi

    # ---- 2-device -sm tensor: Meta backend must stay on the full-sync path -----------------------------------
    run_arm t2_default "$GPU2" unset tensor 0
    run_arm t2_off    "$GPU2" 0 tensor 0
    run_arm t2_on     "$GPU2" 1 tensor 0
    run_arm t2_default_lv "$GPU2" unset tensor 4
    run_arm t2_on_lv  "$GPU2" 1 tensor 4
    for a in t2_default t2_off t2_on t2_default_lv t2_on_lv; do
        [ "$(rc_of "$a")" = 0 ] && pass "$a exit 0" || fail "$a exit $(rc_of "$a")"
    done
    ht_def="$(hash_of t2_default)"; ht_off="$(hash_of t2_off)"; ht_on="$(hash_of t2_on)"
    if [ -n "$ht_def" ] && [ "$ht_def" = "$ht_off" ] && [ "$ht_def" = "$ht_on" ]; then pass "2-device -sm tensor text identical (default == =0 == =1)"
    else fail "2-device -sm tensor text differs (default=$ht_def off=$ht_off on=$ht_on)"; fi
    if [ "$(census_n t2_default_lv)" -eq 0 ] && [ "$(census_n t2_on_lv)" -eq 0 ]; then
        pass "2-device -sm tensor default/=1 print no deferral census (Meta stays full-sync)"
    else
        fail "2-device -sm tensor printed the deferral census (Meta must not skip)"
    fi
fi

# ---- 3-device -sm layer: opt-in works, text identical, decode rate must not regress --------------------------
if [ "$HAVE3" != 1 ]; then
    skip "3-device arm skipped: only $DEVCOUNT ROCm device(s) visible"
else
    run_arm d3_default "$GPU3" unset layer 0
    run_arm d3_off     "$GPU3" 0     layer 0
    run_arm d3_on      "$GPU3" 1     layer 0
    run_arm d3_default_lv "$GPU3" unset layer 4
    run_arm d3_off_lv  "$GPU3" 0     layer 4
    run_arm d3_on_lv   "$GPU3" 1     layer 4
    for a in d3_default d3_off d3_on d3_default_lv d3_off_lv d3_on_lv; do
        [ "$(rc_of "$a")" = 0 ] && pass "$a exit 0" || fail "$a exit $(rc_of "$a")"
    done
    h3d="$(hash_of d3_default)"; h3o="$(hash_of d3_off)"; h3n="$(hash_of d3_on)"
    if [ -n "$h3d" ] && [ "$h3d" = "$h3o" ] && [ "$h3d" = "$h3n" ]; then
        pass "3-device -sm layer text identical across default / =0 / =1"
    else
        fail "3-device -sm layer text differs (default=$h3d off=$h3o on=$h3n)"
    fi
    c3d="$(census_n d3_default_lv)"; c3n="$(census_n d3_on_lv)"
    if [ "$c3d" -eq 1 ] && census_of d3_default_lv | grep -q "(3 async device(s))"; then
        pass "3-device default prints exactly one deferral census: 3 async device(s)"
    else
        fail "3-device default deferral census count=$c3d (want 1 with '3 async device(s)'): $(census_of d3_default_lv | head -1)"
    fi
    if [ "$c3n" -eq 1 ] && census_of d3_on_lv | grep -q "(3 async device(s))"; then
        pass "3-device =1 prints exactly one deferral census: 3 async device(s)"
    else
        fail "3-device =1 deferral census count=$c3n (want 1 with '3 async device(s)'): $(census_of d3_on_lv | head -1)"
    fi
    if [ "$(census_n d3_off_lv)" -eq 0 ]; then
        pass "3-device =0 prints no deferral census (kill switch truthful)"
    else
        fail "3-device =0 printed the deferral census (kill switch must restore the full sync)"
    fi

    # decode rate: the r705 full-backend synchronize cost 17..20 % here; the fix keeps ==0 parity
    bench_tg() {
        local tag="$1" defer="$2"
        local -a envs=(HIP_VISIBLE_DEVICES="$GPU3" ROCBLAS_USE_HIPBLASLT=0 MOE_EXPERT_HEATMAP=load)
        [ "$defer" != unset ] && envs+=(GGML_SCHED_DEFER_ALLOC_SYNC="$defer")
        ( cd "$KEEPOUT" && env "${envs[@]}" timeout "$TIMEOUT" "$LLAMA_BENCH" \
            -m "$MODEL" -ngl 99 -sm layer -b "$B" -ub "$UB" -p "$BENCH_P" -n "$BENCH_N" -r "$BENCH_R" \
            >"$KEEPOUT/$tag.out" 2>&1 )
        echo $? > "$KEEPOUT/$tag.rc"
    }
    bench_tg b3_off 0
    bench_tg b3_def unset
    for a in b3_off b3_def; do
        [ "$(rc_of "$a")" = 0 ] && pass "$a exit 0" || fail "$a exit $(rc_of "$a")"
    done
    rate_of() {
        sed -n 's/.*| *tg[0-9][0-9]* *| *\([0-9][0-9.]*\).*/\1/p' "$KEEPOUT/$1.out" | tail -1
    }
    r_off="$(rate_of b3_off)"; r_def="$(rate_of b3_def)"
    info "3-device layer tg$BENCH_N: =0=$r_off t/s  default=$r_def t/s  (min ${RATE_MIN_PCT}%)"
    if [ -n "$r_off" ] && [ -n "$r_def" ] && python3 -c 'import sys; off=float(sys.argv[1]); on=float(sys.argv[2]); pct=float(sys.argv[3]); sys.exit(0 if off > 0 and on*100.0/off >= pct else 1)' "$r_off" "$r_def" "$RATE_MIN_PCT"; then
        pass "3-device -sm layer decode rate within threshold (default >= ${RATE_MIN_PCT}% of =0)"
    else
        fail "3-device -sm layer decode rate regressed (off=$r_off default=$r_def, want >= ${RATE_MIN_PCT}%)"
    fi
fi

# ---- GPU journal ---------------------------------------------------------------------------------------------
if [ "$FAULTS" = 1 ]; then
    if "$REPO_DIR/scripts/check-gpu-faults.sh" --since "$SINCE" --quiet; then
        pass "GPU kernel journal clean over the gate window"
    else
        fail "GPU kernel journal reported faults over the gate window"
    fi
else
    info "GPU journal check skipped (--no-faults)"
fi

echo "==> gate-sched-defer-alloc: $([ "$FAILS" -eq 0 ] && echo PASS || echo "FAIL ($FAILS)")"
[ "$FAILS" -eq 0 ]
