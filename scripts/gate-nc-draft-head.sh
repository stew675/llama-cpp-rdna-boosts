#!/usr/bin/env bash
# NemoChonk separate MTP draft head in-memory requantization gate (gate 102, r742, block 0012 + 0019).
#
# WHY THIS EXISTS
#   LLAMA_NC_DRAFT_HEAD=q3_K|q4_K|q5_K|q6_K requantizes the NemoChonk separate MTP draft file's
#   output.weight (Q8_0, 262144 rows) to a smaller k-quant while the draft file is loaded, saving
#   192 MiB per device on a 2-GPU split and shortening every draft pass.  The target verifies every
#   draft with its own head, so greedy text is unchanged; draft proposals (hence acceptance) may
#   change and the option is opt-in default OFF (lossy by construction).  The GGUF on disk is never
#   modified; the generic loader seam is llama_model_tensor_convert_on_load / _has_converted in
#   src/llama-loader-convert.h.
#
# WHAT IT CHECKS  (every criterion HARD; 0 = PASS)
#   * default text arm (no -lv): greedy hash H0; default -lv 4 census logs NO `converted from` line
#     and no LLAMA_NC_DRAFT_HEAD warning.
#   * q4_K text arm (no -lv): greedy hash == H0 (the draft head may not move the model's text).
#   * q4_K -lv 4 census: logs `output.weight converted from q8_0 to q4_K (816 -> 432 MiB)` and a
#     `draft acceptance` line; both arms exit 0 with no abort/assert/fault line.
#   * bogus value (-lv 4): logs `LLAMA_NC_DRAFT_HEAD=bogus ignored (expected ...)`, no conversion
#     line, exit 0.
#   * CPU-draft arm (`-ngld 0`, q4_K, no -lv) greedy text == H0, and its -lv 4 census logs the
#     conversion line (the CPU buffer path also loads the converted tensor).
#   * optional PREFIX_BIN (pre-fix build): its q4_K arm must NOT log a conversion line (negative
#     control for the census) and its greedy text == H0.
#   * GPU journal clean over the gate window (`--no-faults` skips).
#
# Usage: ./scripts/gate-nc-draft-head.sh [--no-faults] [--keep]
# Env:   LLAMA_CLI  (default ~/llama.cpp/build-rocm/bin/llama-cli)
#        MODEL      (default NemoChonk Nano-95B-A7B-Preview UD-Q4_K_XL shard 1)
#        DRAFTER    (default the same directory's separate mtp Q8_0 file)
#        PROMPT     (default "The capital of France is")
#        GPUS       (default 0,2 -- 2x R9700 full offload; use 0 on a single-GPU/APU box)
#        SPLIT_MODE (default tensor; set none for a single GPU)
#        CTX        (default 2048), NGEN (default 32), TIMEOUT (default 600)
#        EXTRA_ARGS optional extra llama-cli arguments (e.g. "-ncmoe 40 -lme mirror" on a single small card)
#        CPU_ARM    set 0 to skip the CPU-draft (-ngld 0) arms (an APU box whose -ngld 0 aborts on the off arm too)
#        PREFIX_BIN optional pre-fix llama-cli binary (negative control)
#        KEEPOUT    optional output directory (with --keep)
#        FAULTS     set 0 to skip the GPU journal check (default 1)
# Exit:  0 = PASS, 1 = FAIL, 2 = prerequisite error.
set -uo pipefail
REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
. "$REPO_DIR/scripts/rocmlib.sh"
LLAMA_CLI="${LLAMA_CLI:-$HOME/llama.cpp/build-rocm/bin/llama-cli}"
MODEL="${MODEL:-/llm/models/NemoChonk/Nano-95B-A7B-Preview/UD-Q4_K_XL/NemoChonk-Nano-95B-A7B-Preview-UD-Q4_K_XL-00001-of-00002.gguf}"
DRAFTER="${DRAFTER:-$(dirname "$MODEL")/mtp-NemoChonk-Nano-95B-A7B-Preview-Q8_0.gguf}"
PROMPT="${PROMPT:-The capital of France is}"
GPUS="${GPUS:-0,2}"
SPLIT_MODE="${SPLIT_MODE:-tensor}"
CTX="${CTX:-2048}"
NGEN="${NGEN:-32}"
TIMEOUT="${TIMEOUT:-600}"
PREFIX_BIN="${PREFIX_BIN:-}"
KEEPOUT="${KEEPOUT:-}"
FAULTS="${FAULTS:-1}"
EXTRA_ARGS="${EXTRA_ARGS:-}"
CPU_ARM="${CPU_ARM:-1}"
KEEP=0
while [ $# -gt 0 ]; do
    case "$1" in
        --no-faults) FAULTS=0; shift ;;
        --keep)      KEEP=1; shift ;;
        -h|--help)   sed -n '2,/^set -uo pipefail/p' "$0" | sed '$d' | sed 's/^# \{0,1\}//'; exit 0 ;;
        *) echo "unknown argument: $1" >&2; exit 2 ;;
    esac
done
die() { echo "ERROR: $*" >&2; exit 2; }
[ -x "$LLAMA_CLI" ] || die "no llama-cli at $LLAMA_CLI"
[ -f "$MODEL" ] || die "no model at $MODEL"
[ -f "$DRAFTER" ] || die "no drafter at $DRAFTER"
[ -x "$REPO_DIR/scripts/extract-generated.py" ] || die "missing scripts/extract-generated.py"
if [ -n "$PREFIX_BIN" ]; then
    [ -x "$PREFIX_BIN" ] || die "PREFIX_BIN is not executable: $PREFIX_BIN"
fi
WORK="${KEEPOUT:-$(mktemp -d "${TMPDIR:-/tmp}/gate-nc-draft-head.XXXXXX")}"
mkdir -p "$WORK"
cleanup() { if [ "$KEEP" = 1 ]; then echo "kept: $WORK"; else rm -rf "$WORK"; fi; }
trap cleanup EXIT
SINCE="$(date -d '-1 second' '+%Y-%m-%d %H:%M:%S' 2>/dev/null || true)"
LD_PATH="$(rocm_ld_library_path "$LLAMA_CLI")"
FAILS=0
pass() { printf 'PASS  %s\n' "$*"; }
fail() { printf 'FAIL  %s\n' "$*"; FAILS=$((FAILS + 1)); }
info() { printf '      %s\n' "$*"; }

run_arm() { # name bin envs lv extra args...
    local name="$1" bin="$2" envs="$3" lv="$4"; shift 4
    local log="$WORK/$name.log"
    local -a lv_args=()
    [ "$lv" = 4 ] && lv_args=(-lv 4)
    local -a extra=()
    # shellcheck disable=SC2206
    [ -n "$EXTRA_ARGS" ] && extra=($EXTRA_ARGS)
    # shellcheck disable=SC2086
    env LD_LIBRARY_PATH="$LD_PATH" HIP_VISIBLE_DEVICES="$GPUS" \
        HSA_DISABLE_COREDUMP_ON_EXCEPTION=1 $envs \
        timeout "$TIMEOUT" "$bin" -m "$MODEL" -md "$DRAFTER" \
        -ngl 99 -ngld 99 -sm "$SPLIT_MODE" -fa on -ctk q8_0 -ctv q8_0 \
        -c "$CTX" -b 512 -ub 512 --spec-type draft-mtp --spec-draft-n-max 3 \
        -p "$PROMPT" -n "$NGEN" --seed 42 --temp 0 \
        --no-display-prompt --single-turn "${extra[@]}" "${lv_args[@]}" "$@" >"$log" 2>&1
    printf '%s' "$?" > "$WORK/$name.rc"
    return 0
}
cpu_arm() { # name envs lv
    local name="$1" envs="$2" lv="$3"
    local log="$WORK/$name.log"
    local -a lv_args=()
    [ "$lv" = 4 ] && lv_args=(-lv 4)
    local -a extra=()
    # shellcheck disable=SC2206
    [ -n "$EXTRA_ARGS" ] && extra=($EXTRA_ARGS)
    # shellcheck disable=SC2086
    env LD_LIBRARY_PATH="$LD_PATH" HIP_VISIBLE_DEVICES="$GPUS" \
        HSA_DISABLE_COREDUMP_ON_EXCEPTION=1 $envs \
        timeout "$TIMEOUT" "$LLAMA_CLI" -m "$MODEL" -md "$DRAFTER" \
        -ngl 99 -ngld 0 -sm "$SPLIT_MODE" -fa on -ctk q8_0 -ctv q8_0 \
        -c "$CTX" -b 512 -ub 512 --spec-type draft-mtp --spec-draft-n-max 3 \
        -p "$PROMPT" -n "$NGEN" --seed 42 --temp 0 \
        --no-display-prompt --single-turn "${extra[@]}" "${lv_args[@]}" >"$log" 2>&1
    printf '%s' "$?" > "$WORK/$name.rc"
    return 0
}
rc_of() { cat "$WORK/$1.rc"; }
hash_of() {
    python3 "$REPO_DIR/scripts/extract-generated.py" "$WORK/$1.log" 2>/dev/null \
        | sed -nE 's/.*sha=([0-9a-f]+).*/\1/p'
}
scan_log() { # arm
    if grep -qE "GGML_ASSERT|terminate called|Segmentation fault|Aborted|ROCm error|invalid kernel file|page fault" "$WORK/$1.log"; then
        fail "$1 log carries an abort/assert/fault line"
    else
        pass "$1 log clean"
    fi
}

echo "==> NemoChonk draft-head requantization gate (gate 102)"
echo "    cli=$LLAMA_CLI model=$(basename "$MODEL") drafter=$(basename "$DRAFTER") gpus=$GPUS split=$SPLIT_MODE logs=$WORK"

# ---- 1. default text and q4_K text --------------------------------------------------------------
run_arm default "$LLAMA_CLI" "" ""
run_arm q4k     "$LLAMA_CLI" "LLAMA_NC_DRAFT_HEAD=q4_K" ""
for arm in default q4k; do
    [ "$(rc_of "$arm")" = 0 ] && pass "$arm exit 0" || fail "$arm exit $(rc_of "$arm")"
    scan_log "$arm"
done
H0="$(hash_of default)"
HQ="$(hash_of q4k)"
info "greedy hashes: default=${H0:-?} q4_K=${HQ:-?}"
if [ -n "$H0" ] && [ "$H0" = "$HQ" ]; then
    pass "default == q4_K greedy text ($H0)"
else
    fail "default greedy text ($H0) != q4_K ($HQ) (purity violation)"
fi

# ---- 2. censuses -------------------------------------------------------------------------------
run_arm default_census "$LLAMA_CLI" "" 4
run_arm q4k_census     "$LLAMA_CLI" "LLAMA_NC_DRAFT_HEAD=q4_K" 4
run_arm bogus_census   "$LLAMA_CLI" "LLAMA_NC_DRAFT_HEAD=bogus" 4
for arm in default_census q4k_census bogus_census; do
    [ "$(rc_of "$arm")" = 0 ] && pass "$arm exit 0" || fail "$arm exit $(rc_of "$arm")"
    scan_log "$arm"
done
if ! grep -qF 'converted from' "$WORK/default_census.log"; then
    pass "default logs no conversion line"
else
    fail "default unexpectedly logs a conversion line"
fi
if grep -qE 'output\.weight converted from q8_0 to q4_K \(816 -> 432 MiB\)' "$WORK/q4k_census.log"; then
    pass "q4_K logs output.weight converted from q8_0 to q4_K (816 -> 432 MiB)"
else
    fail "q4_K conversion census missing or wrong"
fi
if grep -qE 'draft acceptance = [0-9.]+' "$WORK/q4k_census.log"; then
    pass "q4_K arm logged draft acceptance ($(grep -oE 'draft acceptance = [0-9.]+' "$WORK/q4k_census.log" | tail -1))"
else
    fail "q4_K arm logged no draft acceptance line"
fi
if grep -qF 'LLAMA_NC_DRAFT_HEAD=bogus ignored (expected q3_K, q4_K, q5_K or q6_K)' "$WORK/bogus_census.log"; then
    pass "bogus value warns and is ignored"
else
    fail "bogus value did not log the expected ignored warning"
fi
if ! grep -qF 'converted from' "$WORK/bogus_census.log"; then
    pass "bogus value performs no conversion"
else
    fail "bogus value unexpectedly converted a tensor"
fi

# ---- 3. CPU-draft arm --------------------------------------------------------------------------
if [ "$CPU_ARM" = 1 ]; then
    cpu_arm cpu       "LLAMA_NC_DRAFT_HEAD=q4_K" ""
    cpu_arm cpu_census "LLAMA_NC_DRAFT_HEAD=q4_K" 4
    for arm in cpu cpu_census; do
        [ "$(rc_of "$arm")" = 0 ] && pass "$arm exit 0" || fail "$arm exit $(rc_of "$arm")"
        scan_log "$arm"
    done
    HC="$(hash_of cpu)"
    if [ -n "$H0" ] && [ "$H0" = "$HC" ]; then
        pass "CPU draft (-ngld 0) greedy text == default ($H0)"
    else
        fail "CPU draft greedy text ($HC) != default ($H0)"
    fi
    if grep -qE 'output\.weight converted from q8_0 to q4_K' "$WORK/cpu_census.log"; then
        pass "CPU draft census logs the conversion"
    else
        fail "CPU draft census did not log the conversion"
    fi
else
    info "SKIP CPU-draft arm (CPU_ARM=0)"
fi

# ---- 4. optional pre-fix negative control ------------------------------------------------------
if [ -n "$PREFIX_BIN" ]; then
    info "prefix control: $PREFIX_BIN"
    run_arm prefix_default "$PREFIX_BIN" "" ""
    run_arm prefix_q4k     "$PREFIX_BIN" "LLAMA_NC_DRAFT_HEAD=q4_K" 4
    [ "$(rc_of prefix_default)" = 0 ] && pass "pre-fix default exit 0" || fail "pre-fix default exit $(rc_of prefix_default)"
    P0="$(hash_of prefix_default)"
    if [ -n "$H0" ] && [ "$H0" = "$P0" ]; then
        pass "pre-fix default greedy text == fixed default ($H0)"
    else
        fail "pre-fix default text ($P0) != fixed default ($H0)"
    fi
    if [ "$(rc_of prefix_q4k)" = 0 ] && ! grep -qF 'converted from' "$WORK/prefix_q4k.log"; then
        pass "pre-fix q4_K arm logs no conversion (negative control)"
    else
        fail "pre-fix q4_K arm unexpectedly logs a conversion or fails (rc=$(rc_of prefix_q4k))"
    fi
fi

# ---- 5. GPU journal ----------------------------------------------------------------------------
if [ "$FAULTS" = 1 ] && [ -x "$REPO_DIR/scripts/check-gpu-faults.sh" ]; then
    logs=()
    for f in "$WORK"/*.log; do logs+=(--log "$f"); done
    if "$REPO_DIR/scripts/check-gpu-faults.sh" --since "$SINCE" "${logs[@]}" >/dev/null 2>&1; then
        pass "GPU journal clean"
    else
        fail "GPU faults (run scripts/check-gpu-faults.sh for detail)"
    fi
fi

if [ "$FAILS" = 0 ]; then echo "GATE 102 PASS"; exit 0; else echo "GATE 102 FAIL ($FAILS failure(s))"; exit 1; fi
