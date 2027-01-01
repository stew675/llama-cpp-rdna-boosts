#!/usr/bin/env bash
# Host-allocation RLIMIT_MEMLOCK fallback gate (gate 98, GitHub issue #714, block 0001, r726).
#
# WHY THIS EXISTS
#   The r715 unified host allocator (ggml/src/ggml-host-alloc.cpp) gives DEVICE/DEVICE_RO buffers an
#   anonymous mmap + MADV_HUGEPAGE + mlock + HostRegister shape on POSIX.  On a normal Linux box
#   RLIMIT_MEMLOCK is far below the host token-embedding buffer and the host-expert pool tables, so
#   mlock fails.  Before r726 the allocator logged a WARN and continued with HostRegister only, which
#   is NOT a pin on ROCm (rocm-systems #14771): the pages stay reclaimable, the GPU/host prefill
#   reads re-fault them, and `cpu_sys` plus `sched_yield` jump (reporter: 2.0-4.5x cpu_sys, 81x
#   sched_yield against r703; strace showed 171 mlock calls, 33 failing).  The box's unlimited
#   RLIMIT_MEMLOCK masked the defect during r715 validation.
#
#   r726 adds a finite-RLIMIT preflight for non-growable DEVICE allocations (choose the backend's
#   driver pinned pool up front, `using the driver pinned pool` at -lv 4), makes lock_extent()
#   report failure, retries a fixed mapping that still fails to lock through the driver pool, and
#   makes the deferred-pin path return false instead of serving an unlocked device-accessible range.
#   CPU-only LOCKED allocations and growable reservations keep their best-effort unlocked arm.
#
# WHAT THIS GATE PROVES (gate 98)
#   HARD  * finite arm (`ulimit -l 1024`, 1 MiB) exits 0, logs ZERO `could not mlock` warnings, and
#           selects the driver pinned pool (`using the driver pinned pool` > 0) including the
#           loader's `cuda-host` buffer.  The pre-fix build logs `could not mlock` and no driver
#           selection (the optional PREFIX_BIN control asserts that failure).
#   HARD  * slack arm (`ulimit -l 1048576`, 1 GiB) exits 0, logs zero warnings and ZERO driver
#           fallbacks -- the preflight does not divert allocations that really fit RLIMIT_MEMLOCK.
#   HARD  * same-seed greedy text (prompt/NGEN below) is byte-identical between the finite arm and
#           the slack arm: the backing change does not move arithmetic.
#   INFO  * optional PREFIX_BIN runs the finite census arm on a pre-fix binary and requires the
#           old warning path (non-vacuity control for this gate).
#
# USAGE
#   ./scripts/gate-host-alloc-mlock.sh [--no-faults] [--keep]
# Env: LLAMA_CLI (default ~/llama.cpp/build-rocm/bin/llama-cli),
#      MODEL (default Qwen3.5-4B Q8_0, falling back to Qwen3.5-9B Q8_0 if the 4B file is absent),
#      GPU (default 0), LIMIT_KB (default 1024), SLACK_KB (default 1048576),
#      PROMPT, NGEN (default 20), TIMEOUT (default 300), PREFIX_BIN (optional pre-fix control),
#      KEEPOUT (default mktemp -d)
# Exit: 0 PASS, 1 FAIL, 2 usage/prerequisite error.
set -uo pipefail

REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
. "$(dirname "${BASH_SOURCE[0]}")/rocmlib.sh"
LLAMA_CLI="${LLAMA_CLI:-$HOME/llama.cpp/build-rocm/bin/llama-cli}"
if [ -z "${MODEL:-}" ]; then
    if [ -f /llm/models/Qwen3.5/4B/Q8_0/Qwen3.5-4B-Q8_0.gguf ]; then
        MODEL=/llm/models/Qwen3.5/4B/Q8_0/Qwen3.5-4B-Q8_0.gguf
    else
        MODEL=/llm/models/Qwen3.5/9B/Q8_0/Qwen3.5-9B-Q8_0.gguf
    fi
fi
GPU="${GPU:-0}"
LIMIT_KB="${LIMIT_KB:-1024}"
SLACK_KB="${SLACK_KB:-1048576}"
PROMPT="${PROMPT:-The capital of France is}"
NGEN="${NGEN:-20}"
TIMEOUT="${TIMEOUT:-300}"
KEEPOUT="${KEEPOUT:-}"
FAULTS=1
KEEP=0

for arg in "$@"; do
    case "$arg" in
        --no-faults) FAULTS=0 ;;
        --keep)      KEEP=1 ;;
        -h|--help)   sed -n '2,/^set -uo/p' "$0" | sed 's/^# \{0,1\}//; /^set -uo/d'; exit 0 ;;
        *) echo "gate-host-alloc-mlock: unknown argument: $arg" >&2; exit 2 ;;
    esac
done

die() { echo "gate-host-alloc-mlock: $*" >&2; exit 2; }
[ -x "$LLAMA_CLI" ] || die "no llama-cli at $LLAMA_CLI"
[ -f "$MODEL" ]     || die "no model at $MODEL (set MODEL=...)"
command -v python3 >/dev/null 2>&1 || die "python3 is required"
[ -x "$REPO_DIR/scripts/extract-generated.py" ] || die "missing scripts/extract-generated.py"
if [ -n "${PREFIX_BIN:-}" ]; then
    [ -x "$PREFIX_BIN" ] || die "PREFIX_BIN is not executable: $PREFIX_BIN"
fi

if [ -n "$KEEPOUT" ]; then mkdir -p "$KEEPOUT" || die "cannot create $KEEPOUT"; else KEEPOUT="$(mktemp -d)"; fi
cleanup() { [ "$KEEP" -eq 1 ] || rm -rf "$KEEPOUT"; }
trap cleanup EXIT

GATE_SINCE_TS="$(date -d '-1 second' '+%Y-%m-%d %H:%M:%S' 2>/dev/null || true)"
FAILS=0
LOGS=()
pass() { printf 'PASS  %s\n' "$*"; }
fail() { printf 'FAIL  %s\n' "$*"; FAILS=$((FAILS + 1)); }
info() { printf 'INFO  %s\n' "$*"; }

LDPATH="$(rocm_ld_library_path "$LLAMA_CLI")"
common_env=(LD_LIBRARY_PATH="$LDPATH" HIP_VISIBLE_DEVICES="$GPU" HSA_DISABLE_COREDUMP_ON_EXCEPTION=1)
LAST_RC=0
LAST_LOG=""

# run_census <tag> <binary> <limit_kb>: -lv 4 load + 1 token, the mechanism arm.
run_census() {
    local tag="$1" bin="$2" kb="$3"
    local log="$KEEPOUT/$tag.log"
    (
        ulimit -l "$kb" || exit 97
        timeout "$TIMEOUT" env "${common_env[@]}" "$bin" \
            -m "$MODEL" -ngl 99 -p "hi" -n 1 --seed 42 --temp 0 \
            --single-turn --no-display-prompt -lv 4 > "$log" 2>&1
    )
    LAST_RC=$?
    LAST_LOG="$log"
    LOGS+=("$log")
}

# run_text <tag> <binary> <limit_kb>: clean-stream text arm (no -lv).
run_text() {
    local tag="$1" bin="$2" kb="$3"
    local log="$KEEPOUT/$tag.log"
    (
        ulimit -l "$kb" || exit 97
        timeout "$TIMEOUT" env "${common_env[@]}" "$bin" \
            -m "$MODEL" -ngl 99 -p "$PROMPT" -n "$NGEN" --seed 42 --temp 0 \
            --single-turn --no-display-prompt > "$log" 2>&1
    )
    LAST_RC=$?
    LAST_LOG="$log"
    LOGS+=("$log")
}

n_warn() { grep -c "could not mlock" "$1" 2>/dev/null || true; }
n_fb()   { grep -c "using the driver pinned pool" "$1" 2>/dev/null || true; }
hash_of() {
    python3 "$REPO_DIR/scripts/extract-generated.py" "$1" 2>/dev/null \
        | sed -E 's/.*sha=//' | tr -d '[:space:]'
}

echo "=== host-alloc RLIMIT_MEMLOCK fallback gate  $(date -Is)"
echo "    bin=$LLAMA_CLI  model=$MODEL  limit=${LIMIT_KB} KiB  slack=${SLACK_KB} KiB"

# ------------------------------------------------------------------ finite limit: must fall back
run_census finite-census "$LLAMA_CLI" "$LIMIT_KB"
if [ "$LAST_RC" -eq 0 ]; then
    pass "finite-census exits 0 (ulimit -l $LIMIT_KB)"
else
    fail "finite-census rc=$LAST_RC (ulimit -l $LIMIT_KB, see $LAST_LOG)"
fi
warn=$(n_warn "$LAST_LOG")
fb=$(n_fb "$LAST_LOG")
if [ "$warn" -eq 0 ]; then
    pass "finite-census: 0 mlock warnings"
else
    fail "finite-census: $warn 'could not mlock' warning(s) -- an unpinned registered range was served"
fi
if [ "$fb" -gt 0 ]; then
    pass "finite-census: driver pinned pool selected ($fb allocation(s))"
else
    fail "finite-census: no 'using the driver pinned pool' line (preflight did not run)"
fi
if grep -qE "cuda-host: mlock of .* using the driver pinned pool" "$LAST_LOG"; then
    pass "finite-census: loader cuda-host buffer used the driver pinned pool"
else
    fail "finite-census: no cuda-host driver-pool selection line"
fi

# ------------------------------------------------------------------ slack limit: must stay POSIX
run_census slack-census "$LLAMA_CLI" "$SLACK_KB"
if [ "$LAST_RC" -eq 0 ]; then
    pass "slack-census exits 0 (ulimit -l $SLACK_KB)"
else
    fail "slack-census rc=$LAST_RC (ulimit -l $SLACK_KB, see $LAST_LOG)"
fi
warn=$(n_warn "$LAST_LOG")
fb=$(n_fb "$LAST_LOG")
if [ "$warn" -eq 0 ]; then
    pass "slack-census: 0 mlock warnings"
else
    fail "slack-census: $warn unexpected mlock warning(s)"
fi
if [ "$fb" -eq 0 ]; then
    pass "slack-census: 0 driver-pool fallbacks (preflight left a fitting allocation on POSIX)"
else
    fail "slack-census: $fb driver-pool fallback(s) despite a sufficient RLIMIT_MEMLOCK"
fi

# ------------------------------------------------------------------ text identity across backings
run_text finite-text "$LLAMA_CLI" "$LIMIT_KB"
fin_rc=$LAST_RC; fin_log=$LAST_LOG
run_text slack-text "$LLAMA_CLI" "$SLACK_KB"
slack_rc=$LAST_RC; slack_log=$LAST_LOG
if [ "$fin_rc" -eq 0 ] && [ "$slack_rc" -eq 0 ]; then
    pass "text arms exit 0 (finite=$fin_rc slack=$slack_rc)"
else
    fail "text arms failed (finite=$fin_rc slack=$slack_rc)"
fi
hfin=$(hash_of "$fin_log")
hslack=$(hash_of "$slack_log")
if [ -n "$hfin" ] && [ "$hfin" = "$hslack" ]; then
    pass "same-seed greedy text identical across driver-fallback and POSIX arms ($hfin)"
else
    fail "text mismatch: finite='$hfin' slack='$hslack'"
fi
info "text hashes: finite=$hfin slack=$hslack"

# ------------------------------------------------------------------ optional pre-fix control
if [ -n "${PREFIX_BIN:-}" ]; then
    run_census prefix-census "$PREFIX_BIN" "$LIMIT_KB"
    warn=$(n_warn "$LAST_LOG")
    if [ "$warn" -gt 0 ]; then
        pass "PREFIX_BIN control reproduces the pre-fix mlock failure ($warn warning(s))"
    else
        fail "PREFIX_BIN control logged no 'could not mlock' warning -- the gate is vacuous on it"
    fi
fi

# ------------------------------------------------------------------ GPU journals
if [ "$FAULTS" -eq 1 ]; then
    fault_args=(--since "$GATE_SINCE_TS")
    for l in "${LOGS[@]}"; do fault_args+=(--log "$l"); done
    if "$REPO_DIR/scripts/check-gpu-faults.sh" "${fault_args[@]}" --quiet; then
        pass "GPU journal clean"
    else
        fail "GPU journal reports a fault"
    fi
fi

echo "=== host-alloc RLIMIT_MEMLOCK fallback gate: $((FAILS == 0 ? 0 : 1)) failure(s)"
exit $((FAILS == 0 ? 0 : 1))
