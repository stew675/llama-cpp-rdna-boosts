#!/usr/bin/env bash
# Prefill cpu_sys / sched_yield regression gate (gate 100, GitHub issue #714 follow-up, blocks 0012 + 0016, r732).
#
# WHY THIS EXISTS
#   The first #714 fix (r726, gate 98) made a DEVICE host allocation fall back to the driver pinned pool
#   when RLIMIT_MEMLOCK was finite.  The reporter's follow-up showed the prefill regression remained:
#   on a Qwen4 PLE model with `--lazy-mode on` and host experts (`-ncmoe 8 -lme auto`), r715/r722 still
#   read `cpu_sys` 2.0-4.5x and `sched_yield` 60-81x against r703, even with mlock unlimited.
#   The remaining cause was the PLE gather scratch (`qwen4exp_host_scratch` in qwen4exp.cpp): it was a
#   graph-input member, so every ubatch whose graph could not reuse freed and re-allocated a DEVICE-scope
#   host buffer (`hipHostUnregister` + `hipHostRegister`).  `hipHostUnregister` waits on the GPU work in
#   flight via a polling loop that calls `sched_yield`, so every prefill ubatch serialized the host behind
#   the device and burned system CPU.  r732 makes the scratch model-owned (persistent across graph-input
#   objects) and mutex-guarded; r703's pageable vector did not call HIP on free.
#
# WHAT THIS MEASURES (two passes per arm)
#   1. Untraced pass: one fresh ~32k-token prefill + 32-token decode through /completion, recording
#      exact `cpu_sys_ms_delta` from /proc/<pid>/stat (no ptrace distortion), plus prefill throughput
#      and `could not mlock` warnings.
#   2. Syscall pass: the same workload with exact `sched_yield` / `mlock` (and error count) / `munlock`
#      counts.  Uses `strace -f -c` when available, otherwise a tiny LD_PRELOAD interposer built with
#      the system C compiler (same counts, no ptrace required).
#
# HARD ASSERTIONS
#   * Both BASE_BIN and CAND_BIN load and complete both passes (rc == 0), and neither logs a missing
#     q4_0 FlashAttention pair (a CPU-attention fallback would make the timing arm meaningless).
#   * CAND_BIN logs 0 `could not mlock` warnings and 0 mlock syscall errors (keeps gate 98's invariant).
#   * CAND_BIN untraced `cpu_sys_ms_delta` <= MAX_SYS_RATIO * BASE_BIN (default 1.30x), or the delta is
#     below MIN_SYS_DELTA_MS (default 200 ms).
#   * CAND_BIN `sched_yield` <= MAX_YIELD_ABS (default 20000) AND <= MAX_YIELD_RATIO * BASE_BIN (3.0x).
#
# Both arms run with OMP_WAIT_POLICY=PASSIVE KMP_BLOCKTIME=0 and RLIMIT_MEMLOCK=LIMIT_KB (default 128 MiB):
# the first removes the OpenMP worker spin that otherwise dominates sched_yield on OpenMP builds (it is a
# harness pin applied to both arms, not a product setting); the second keeps the finite-limit allocation
# shape the reporter used (gate 98 covers the fallback itself).
#
# USAGE
#   MODEL=/path/to/model.gguf BASE_BIN=/path/to/base/bin CAND_BIN=/path/to/cand/bin \
#     ./scripts/gate-prefill-cpusys.sh [--no-faults] [--keep]
#
# Env:
#   BASE_BIN, CAND_BIN    directories containing llama-server (required)
#   BASE_LABEL, CAND_LABEL labels for output (default: base, cand)
#   MODEL                 Qwen4 GGUF model path (default: the local GSQ-RCO-IQ3_XXS file if present)
#   GPU                   HIP_VISIBLE_DEVICES (default: 0)
#   PORT                  scratch port (default: 55900)
#   REPEATS               prompt repeat count (~32k tokens at 1950; default: 1950)
#   LIMIT_KB              RLIMIT_MEMLOCK in KiB for the server arms (default: 131072 = 128 MiB)
#   MAX_SYS_RATIO         max cand/base untraced cpu_sys ratio (default: 1.30)
#   MIN_SYS_DELTA_MS      ignore cpu_sys ratio if (cand - base) < this ms (default: 200)
#   MAX_YIELD_RATIO       max cand/base sched_yield ratio (default: 3.0)
#   MAX_YIELD_ABS         max absolute cand sched_yield count (default: 20000)
#   N_CPU_MOE             -ncmoe value (default: 8)
#   CTX_SIZE              -c value (default: 196608)
#   KV_TYPE               -ctk/-ctv value (default: q4_0)
#   EXTRA_ARGS            optional extra llama-server flags
#   MANAGE_ROUTER         set 1 to stop/restore user llama-router.service (default: 0)
#   KEEPOUT               optional output directory (kept if --keep)
#   FAULTS                set 0 to skip the GPU journal check (default: 1)
#
# Exit: 0 PASS, 1 FAIL, 2 usage/prerequisite error.
set -uo pipefail

REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
. "$REPO_DIR/scripts/rocmlib.sh"
BASE_BIN="${BASE_BIN:-}"
CAND_BIN="${CAND_BIN:-}"
BASE_LABEL="${BASE_LABEL:-base}"
CAND_LABEL="${CAND_LABEL:-cand}"
if [ -z "${MODEL:-}" ]; then
    for _m in \
        /llm/models/Qwen4/35B-A3B/GSQ-RCO-IQ3_XXS/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf \
        /llm/models/Qwen4/35B-A3B/IQ3_S/Qwen4-35B-A3B-GSQ-RCO-IQ3_S-00001-of-00002.gguf \
        /llm/models/Qwen4/35B-A3B/GSQ-RCO-IQ3_S/Qwen4-35B-A3B-GSQ-RCO-IQ3_S-00001-of-00002.gguf; do
        if [ -f "$_m" ]; then MODEL="$_m"; break; fi
    done
fi
GPU="${GPU:-0}"
ROCM_LD="${ROCM_LD:-}"
PORT="${PORT:-55900}"
REPEATS="${REPEATS:-1950}"
LIMIT_KB="${LIMIT_KB:-131072}"
MAX_SYS_RATIO="${MAX_SYS_RATIO:-1.30}"
MIN_SYS_DELTA_MS="${MIN_SYS_DELTA_MS:-200}"
MAX_YIELD_RATIO="${MAX_YIELD_RATIO:-3.0}"
MAX_YIELD_ABS="${MAX_YIELD_ABS:-20000}"
N_CPU_MOE="${N_CPU_MOE:-8}"
CTX_SIZE="${CTX_SIZE:-196608}"
KV_TYPE="${KV_TYPE:-q4_0}"
EXTRA_ARGS="${EXTRA_ARGS:-}"
MANAGE_ROUTER="${MANAGE_ROUTER:-0}"
KEEPOUT="${KEEPOUT:-}"
FAULTS="${FAULTS:-1}"
KEEP=0

for arg in "$@"; do
    case "$arg" in
        --keep)      KEEP=1 ;;
        --no-faults) FAULTS=0 ;;
        -h|--help)   sed -n '2,/^set -uo/p' "$0" | sed 's/^# \{0,1\}//; /^set -uo/d'; exit 0 ;;
        *) echo "gate-prefill-cpusys: unknown argument: $arg" >&2; exit 2 ;;
    esac
done

die() { echo "gate-prefill-cpusys: $*" >&2; exit 2; }
[ -n "$BASE_BIN" ] && [ -x "$BASE_BIN/llama-server" ] || die "set BASE_BIN to a directory with executable llama-server"
[ -n "$CAND_BIN" ] && [ -x "$CAND_BIN/llama-server" ] || die "set CAND_BIN to a directory with executable llama-server"
[ -n "$MODEL" ]    && [ -f "$MODEL" ]                 || die "set MODEL to an existing GGUF file"
command -v python3 >/dev/null 2>&1 || die "python3 is required"
command -v curl    >/dev/null 2>&1 || die "curl is required"

if [ -n "$KEEPOUT" ]; then mkdir -p "$KEEPOUT" || die "cannot create $KEEPOUT"; else KEEPOUT="$(mktemp -d)"; fi
FAILS=0
SPID=""

pass() { printf 'PASS  %s\n' "$*"; }
fail() { printf 'FAIL  %s\n' "$*"; FAILS=$((FAILS + 1)); }
info() { printf 'INFO  %s\n' "$*"; }

GATE_SINCE_TS="$(date -d '-1 second' '+%Y-%m-%d %H:%M:%S' 2>/dev/null || true)"
stop_srv() {
    pkill -TERM -f -- "--port $PORT" 2>/dev/null || true
    for _ in 1 2 3 4 5 6 7 8 9 10 11 12; do
        pgrep -f -- "--port $PORT" >/dev/null 2>&1 || break
        sleep 1
    done
    if [ -n "$SPID" ]; then
        wait "$SPID" 2>/dev/null || true
        SPID=""
    fi
    sleep 2
}

cleanup() {
    stop_srv || true
    if [ "$MANAGE_ROUTER" -eq 1 ]; then
        systemctl --user start llama-router.service 2>/dev/null || true
    fi
    [ "$KEEP" -eq 1 ] || rm -rf "$KEEPOUT"
}
trap cleanup EXIT

if [ "$MANAGE_ROUTER" -eq 1 ]; then
    export XDG_RUNTIME_DIR="${XDG_RUNTIME_DIR:-/run/user/1000}"
    export DBUS_SESSION_BUS_ADDRESS="${DBUS_SESSION_BUS_ADDRESS:-unix:path=/run/user/1000/bus}"
    systemctl --user stop llama-router.service 2>/dev/null || true
    sleep 3
fi

# Trace instrument: strace when available, otherwise a tiny preload counter (same counts).
USE_STRACE=0
if command -v strace >/dev/null 2>&1; then USE_STRACE=1; fi
PRELOAD_SO=""
if [ "$USE_STRACE" -eq 0 ]; then
    command -v cc >/dev/null 2>&1 || command -v gcc >/dev/null 2>&1 || die "need strace or a C compiler (gcc/cc) for the syscall-count pass"
    CC_BIN="$(command -v cc || command -v gcc)"
    cat > "$KEEPOUT/counters.c" <<'CEOF'
#define _GNU_SOURCE
#include <dlfcn.h>
#include <stdio.h>
#include <stdlib.h>
#include <stdatomic.h>
#include <unistd.h>
static int (*r_yield)(void);
static int (*r_mlock)(const void *, size_t);
static int (*r_munlock)(const void *, size_t);
static atomic_long ny, nm, nme, nmu;
int sched_yield(void) { if (!r_yield) r_yield = dlsym(RTLD_NEXT, "sched_yield"); atomic_fetch_add(&ny, 1); return r_yield(); }
int mlock(const void *p, size_t n) { if (!r_mlock) r_mlock = dlsym(RTLD_NEXT, "mlock"); atomic_fetch_add(&nm, 1); int r = r_mlock(p, n); if (r != 0) atomic_fetch_add(&nme, 1); return r; }
int munlock(const void *p, size_t n) { if (!r_munlock) r_munlock = dlsym(RTLD_NEXT, "munlock"); atomic_fetch_add(&nmu, 1); return r_munlock(p, n); }
__attribute__((destructor)) static void dump(void) {
    const char *o = getenv("COUNTER_OUT");
    if (!o) return;
    FILE *f = fopen(o, "w");
    if (!f) return;
    fprintf(f, "COUNT sched_yield=%ld mlock=%ld err=%ld munlock=%ld\n",
            atomic_load(&ny), atomic_load(&nm), atomic_load(&nme), atomic_load(&nmu));
    fclose(f);
}
CEOF
    "$CC_BIN" -O2 -shared -fPIC -o "$KEEPOUT/counters.so" "$KEEPOUT/counters.c" -ldl || die "failed to build the syscall counter preload"
    PRELOAD_SO="$KEEPOUT/counters.so"
fi

build_srv_args() {
    SRV_ARGS=(
        --host 127.0.0.1 --port "$PORT" -lv 2
        -m "$MODEL"
        --cache-ram 0 --swa-checkpoints 8
        --ctx-size "$CTX_SIZE" --cache-type-k "$KV_TYPE" --cache-type-v "$KV_TYPE"
        --flash-attn on --fit off --n-gpu-layers 99 --n-cpu-moe "$N_CPU_MOE" -lme auto
        --parallel 1 --load-mode dio --presence-penalty 1.5 --min-p 0.01 --lazy-mode on
        --spec-type draft-mtp --spec-draft-n-max 3 --draft-p-min 0.65 --spec-draft-mtp-vocab auto
        --ubatch-size 512 --batch-size 4096 --spec-draft-n-ubatch 128 --reasoning-effort xhigh
    )
    if [ -n "$EXTRA_ARGS" ]; then
        # shellcheck disable=SC2206
        SRV_ARGS+=($EXTRA_ARGS)
    fi
}

# run_pass <label> <bin_dir> <traced: 0|1>
run_pass() {
    local label="$1" bin="$2" traced="$3"
    local tag="${label}.$([ "$traced" -eq 1 ] && echo traced || echo untraced)"
    local slog="$KEEPOUT/${tag}.srv.log"
    local sout="$KEEPOUT/${tag}.strace.txt"
    local cout="$KEEPOUT/${tag}.counters.txt"
    local mjson="$KEEPOUT/${tag}.metrics.json"
    rm -f "$slog" "$sout" "$cout" "$mjson"

    local ldp
    ldp="$(rocm_ld_library_path "$bin/llama-server")"
    if [ -n "$ROCM_LD" ]; then ldp="$ldp:$ROCM_LD"; fi

    build_srv_args
    local prefix=()
    local extra_env=(
        "OMP_WAIT_POLICY=PASSIVE" "KMP_BLOCKTIME=0"
        "HIP_VISIBLE_DEVICES=$GPU"
        "HIP_FORCE_DEV_KERNARG=1" "GPU_MAX_HW_QUEUES=2"
        "GGML_CUDA_SLAB=0"
        "MOE_EXPERT_CACHE_SIZE_AT_PRIME=0" "MOE_EXPERT_CACHE_MIB=1344"
        "GGML_CUDA_MMB_I8=1" "GGML_CUDA_QSA3=0"
    )
    if [ "$traced" -eq 1 ]; then
        if [ "$USE_STRACE" -eq 1 ]; then
            prefix=(strace -f -c -e trace=sched_yield,mlock,munlock -o "$sout")
        else
            extra_env+=("LD_PRELOAD=$PRELOAD_SO" "COUNTER_OUT=$cout")
        fi
    fi

    (
        ulimit -l "$LIMIT_KB" 2>/dev/null || true
        exec env LD_LIBRARY_PATH="$ldp" "${extra_env[@]}" "${prefix[@]}" \
            "$bin/llama-server" "${SRV_ARGS[@]}"
    ) </dev/null >>"$slog" 2>&1 &
    SPID=$!

    local ready=0
    for _ in $(seq 1 120); do
        kill -0 "$SPID" 2>/dev/null || break
        if [ "$(curl -s -o /dev/null -w '%{http_code}' "http://127.0.0.1:$PORT/health")" = "200" ]; then
            ready=1; break
        fi
        sleep 2
    done
    if [ "$ready" != "1" ]; then
        PASS_RC=1
        stop_srv
        return 1
    fi
    if grep -q 'converting K and V to f16' "$slog" 2>/dev/null; then
        echo "gate-prefill-cpusys: the build has no $KV_TYPE FlashAttention pair (CPU-attention fallback); rebuild with GGML_CUDA_FA_QUANTS including ${KV_TYPE}-${KV_TYPE}" >&2
        PASS_RC=97
        stop_srv
        return 97
    fi

    local srvpid
    if [ "$traced" -eq 1 ] && [ "$USE_STRACE" -eq 1 ]; then
        srvpid="$(pgrep -n -f -- "$bin/llama-server --host 127.0.0.1 --port $PORT" || true)"
    else
        srvpid="$SPID"
    fi
    if [ -z "$srvpid" ]; then
        PASS_RC=1
        stop_srv
        return 1
    fi

    python3 - "$PORT" "$tag" "$srvpid" "$REPEATS" "$mjson" <<'PY'
import json, os, sys, time, urllib.request
port, tag, pid, repeats, out = int(sys.argv[1]), sys.argv[2], int(sys.argv[3]), int(sys.argv[4]), sys.argv[5]
hz = os.sysconf(os.sysconf_names["SC_CLK_TCK"])
def read_stat(p):
    with open(f"/proc/{p}/stat") as f:
        rest = f.read().rsplit(")", 1)[1].split()
    return int(rest[11]), int(rest[12])
prompt = f"GATE_PREFILL_{tag}_32K: " + (
    "Module analysis verifies cache alignment, memory layout, and sparse routing invariants across layers. " * repeats
)
body = json.dumps({"prompt": prompt, "n_predict": 32, "temperature": 0, "seed": 42, "ignore_eos": True}).encode()
req = urllib.request.Request(f"http://127.0.0.1:{port}/completion", data=body, headers={"Content-Type": "application/json"})
u0, s0 = read_stat(pid)
t0 = time.monotonic()
with urllib.request.urlopen(req, timeout=600) as r:
    data = json.loads(r.read().decode())
wall_ms = (time.monotonic() - t0) * 1000.0
u1, s1 = read_stat(pid)
tm = data.get("timings", {})
with open(out, "w") as f:
    json.dump({
        "prompt_n": int(tm.get("prompt_n", 0)),
        "pp_tps": float(tm.get("prompt_per_second", 0.0)),
        "tg_tps": float(tm.get("predicted_per_second", 0.0)),
        "wall_ms": wall_ms,
        "cpu_user_ms": (u1 - u0) * 1000.0 / hz,
        "cpu_sys_ms": (s1 - s0) * 1000.0 / hz,
    }, f)
PY
    PASS_RC=$?
    stop_srv

    PASS_WARN="$(grep -c 'could not mlock' "$slog" 2>/dev/null || true)"
    PASS_MJSON="$mjson"
    PASS_SOUT="$sout"
    PASS_COUT="$cout"
    PASS_LOG="$slog"
}

read_metrics() {
    python3 - "$1" <<'PY'
import json, sys
m = json.load(open(sys.argv[1]))
print(f"{m['prompt_n']} {m['pp_tps']:.1f} {m['tg_tps']:.1f} {m['cpu_sys_ms']:.0f} {m['cpu_user_ms']:.0f}")
PY
}

read_counts() {
    if [ "$USE_STRACE" -eq 1 ]; then
        python3 - "$1" <<'PY'
import sys
syscalls = {"sched_yield": (0, 0), "mlock": (0, 0), "munlock": (0, 0)}
with open(sys.argv[1]) as f:
    for line in f:
        parts = line.split()
        if not parts:
            continue
        name = parts[-1]
        if name in syscalls:
            if len(parts) == 5:
                syscalls[name] = (int(parts[3]), 0)
            elif len(parts) == 6:
                syscalls[name] = (int(parts[3]), int(parts[4]))
print(f"{syscalls['sched_yield'][0]} {syscalls['mlock'][0]} {syscalls['mlock'][1]} {syscalls['munlock'][0]}")
PY
    else
        python3 - "$1" <<'PY'
import sys
vals = {"sched_yield": 0, "mlock": 0, "err": 0, "munlock": 0}
for line in open(sys.argv[1]):
    if line.startswith("COUNT "):
        for kv in line.split()[1:]:
            if "=" in kv:
                k, v = kv.split("=", 1)
                if k in vals: vals[k] = int(v)
print(f"{vals['sched_yield']} {vals['mlock']} {vals['err']} {vals['munlock']}")
PY
    fi
}

echo "=== prefill cpu_sys / sched_yield regression gate  $(date -Is)"
echo "    base=$BASE_LABEL ($BASE_BIN)  cand=$CAND_LABEL ($CAND_BIN)"
echo "    model=$MODEL  ncmoe=$N_CPU_MOE  ctx=$CTX_SIZE  kv=$KV_TYPE  limit=${LIMIT_KB} KiB"
echo "    thresholds: cpu_sys_ratio<=${MAX_SYS_RATIO}x (min_delta=${MIN_SYS_DELTA_MS}ms)  sched_yield_ratio<=${MAX_YIELD_RATIO}x  sched_yield_abs<=${MAX_YIELD_ABS}  counts=$([ "$USE_STRACE" -eq 1 ] && echo strace || echo preload)"

run_pass "$BASE_LABEL" "$BASE_BIN" 0 || die "base untraced pass failed (rc=$PASS_RC)"
read -r B_N B_PP B_TG B_SYS B_USR <<< "$(read_metrics "$PASS_MJSON")"
B_WARN="$PASS_WARN"; B_LOG="$PASS_LOG"
run_pass "$BASE_LABEL" "$BASE_BIN" 1 || die "base syscall pass failed (rc=$PASS_RC)"
B_LOG="$PASS_LOG"
read -r B_YIELD B_MLOCK B_MLOCK_ERR B_MUNLOCK <<< "$(read_counts "$([ "$USE_STRACE" -eq 1 ] && echo "$PASS_SOUT" || echo "$PASS_COUT")")"
info "base ($BASE_LABEL): n=$B_N pp=$B_PP tg=$B_TG cpu_sys=${B_SYS}ms cpu_user=${B_USR}ms sched_yield=$B_YIELD mlock=${B_MLOCK}(err=$B_MLOCK_ERR) munlock=$B_MUNLOCK warn=$B_WARN"

run_pass "$CAND_LABEL" "$CAND_BIN" 0 || die "cand untraced pass failed (rc=$PASS_RC)"
read -r C_N C_PP C_TG C_SYS C_USR <<< "$(read_metrics "$PASS_MJSON")"
C_WARN="$PASS_WARN"
run_pass "$CAND_LABEL" "$CAND_BIN" 1 || die "cand syscall pass failed (rc=$PASS_RC)"
read -r C_YIELD C_MLOCK C_MLOCK_ERR C_MUNLOCK <<< "$(read_counts "$([ "$USE_STRACE" -eq 1 ] && echo "$PASS_SOUT" || echo "$PASS_COUT")")"
C_LOG="$PASS_LOG"
info "cand ($CAND_LABEL): n=$C_N pp=$C_PP tg=$C_TG cpu_sys=${C_SYS}ms cpu_user=${C_USR}ms sched_yield=$C_YIELD mlock=${C_MLOCK}(err=$C_MLOCK_ERR) munlock=$C_MUNLOCK warn=$C_WARN"

if [ "$C_WARN" -eq 0 ] && [ "$C_MLOCK_ERR" -eq 0 ]; then
    pass "cand: 0 'could not mlock' warnings and 0 mlock syscall errors"
else
    fail "cand: warn=$C_WARN mlock_err=$C_MLOCK_ERR"
fi

SYS_DELTA=$((C_SYS - B_SYS))
SYS_RAT="$(python3 -c "print(f'{$C_SYS / max($B_SYS, 1):.2f}')")"
SYS_OK="$(python3 -c "print(1 if ($SYS_DELTA < $MIN_SYS_DELTA_MS or $C_SYS <= max($B_SYS, 1) * $MAX_SYS_RATIO) else 0)")"
if [ "$SYS_OK" -eq 1 ]; then
    pass "cpu_sys (untraced) ratio ${SYS_RAT}x <= ${MAX_SYS_RATIO}x (${C_SYS}ms vs ${B_SYS}ms, delta=${SYS_DELTA}ms)"
else
    fail "cpu_sys (untraced) regression: ${SYS_RAT}x > ${MAX_SYS_RATIO}x (${C_SYS}ms vs ${B_SYS}ms, delta=+${SYS_DELTA}ms)"
fi

Y_RAT="$(python3 -c "print(f'{$C_YIELD / max($B_YIELD, 1):.1f}')")"
Y_OK="$(python3 -c "print(1 if ($C_YIELD <= $MAX_YIELD_ABS and $C_YIELD <= max($B_YIELD, 1) * $MAX_YIELD_RATIO) else 0)")"
if [ "$Y_OK" -eq 1 ]; then
    pass "sched_yield ${C_YIELD} (${Y_RAT}x base ${B_YIELD}, <= ${MAX_YIELD_ABS} & <= ${MAX_YIELD_RATIO}x)"
else
    fail "sched_yield spike: ${C_YIELD} (${Y_RAT}x base ${B_YIELD}; limits: <= ${MAX_YIELD_ABS} & <= ${MAX_YIELD_RATIO}x)"
fi

if [ "$FAULTS" -eq 1 ] && [ -x "$REPO_DIR/scripts/check-gpu-faults.sh" ]; then
    if "$REPO_DIR/scripts/check-gpu-faults.sh" --since "$GATE_SINCE_TS" --log "$B_LOG" --log "$C_LOG" >/dev/null 2>&1; then
        pass "GPU journal / arm logs clean"
    else
        fail "GPU faults recorded during the gate (run scripts/check-gpu-faults.sh --since \"$GATE_SINCE_TS\" --log $B_LOG --log $C_LOG)"
    fi
fi

echo "=== gate-prefill-cpusys: $FAILS failure(s)"
exit $((FAILS == 0 ? 0 : 1))
