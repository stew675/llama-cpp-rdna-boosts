#!/usr/bin/env bash
# CPU-miss MoE expert pool gate (gate 87; contributor PR #645, r642).
#
# WHY THIS EXISTS
#   The CPU-miss MoE expert pool (`MOE_CPU_MISS_POOL`) offloads a share of host-expert
#   MoE misses to an AVX2/scalar CPU worker pool through a < 64 KiB mapped doorbell
#   page, with GPU-side devremap partitioning and fused glu_q8/red_dst delegation.
#   The feature shipped DEFAULT OFF (opt-in) at r642: active CPU arithmetic differs
#   from the GPU kernels, so greedy purity is intentionally not guaranteed while it
#   is active, and the automatic PCIe/CPU calibration still needs follow-up work
#   (`archive/work/pr-645-moe-cpu-miss-pool-r635/RESOLUTION.md`, `wip/moe-cpu-overlap/`).
#
#   The feature is DISCRETE-GPU only (it is dormant by design on an integrated / GTT
#   arena), so this gate requires a discrete device and is not applicable on an APU.
#
#   This gate pins two things that a later cut could silently break:
#     * the shipped default is INERT: neither the default arm nor the explicit
#       `MOE_CPU_MISS_POOL=0` arm may arm the pool or print any `moe_cpu_pool:`
#       census, and their same-seed greedy text must be byte-identical;
#     * the opt-in arm really runs and completes cleanly: `moe_cpu_pool: dev N armed`,
#       `moe_cpu_pool: batches=N jobs=M ... gpu_timeouts=0 gpu_overflows=0` with
#       N > 0 and M > 0, exit 0, non-empty text, and a clean GPU journal.
#   The opt-in arm uses an explicit `MOE_CPU_MISS_POOL_PCIE_FRAC` so the gate tests
#   the execution path deterministically rather than the still-evolving auto policy.
#
# WHAT IT CHECKS (one partial-arena host-expert shape: Qwen3.6-35B-A3B UD-Q4_K_M,
#                 1 GPU, -ncmoe 40, 1024 MiB arena, pinned heat prior)
#   HARD default census  -lv 4 prints NO `moe_cpu_pool:` line (kill-switch/off was checked too)
#   HARD explicit off    `MOE_CPU_MISS_POOL=0` prints NO `moe_cpu_pool:` line
#   HARD default text    default greedy hash == explicit-off greedy hash, non-empty
#   HARD opt-in census   `MOE_CPU_MISS_POOL=auto MOE_CPU_MISS_POOL_PCIE_FRAC=0.2` prints
#                        `moe_cpu_pool: dev N armed` and `moe_cpu_pool: batches=B jobs=J ...`
#                        with B > 0, J > 0, gpu_timeouts=0, gpu_overflows=0
#   HARD opt-in text     exits 0 and prints a non-empty generated text (its hash is
#                        reported; divergence from off is EXPECTED and not a failure)
#   HARD                 every arm exits 0; GPU journal clean (`--no-faults` skips)
#
# Usage: ./gate-moe-cpu-pool.sh [--no-faults] [--keep]
# Env:   LLAMA_CLI, MODEL, PROMPT, GPU (default 0), CTX (2048), NGEN (32), CACHE_MIB (1024)
# Exit:  0 = PASS, 1 = FAIL, 2 = prerequisite error.
set -uo pipefail
REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
LLAMA_CLI="${LLAMA_CLI:-$HOME/llama.cpp/build-rocm/bin/llama-cli}"
MODEL="${MODEL:-/llm/models/Qwen3.6/35B-A3B/Q4_K_M/Qwen3.6-35B-A3B-UD-Q4_K_M.gguf}"
PROMPT="${PROMPT:-$REPO_DIR/prompts/code-python.txt}"
GPU="${GPU:-0}"
CTX="${CTX:-2048}"
NGEN="${NGEN:-32}"
CACHE_MIB="${CACHE_MIB:-1024}"
FAULTS=1
KEEP=0
while [ $# -gt 0 ]; do
    case "$1" in
        --no-faults) FAULTS=0; shift ;;
        --keep) KEEP=1; shift ;;
        -h|--help) sed -n '2,/^set -uo pipefail/p' "$0" | sed '$d'; exit 0 ;;
        *) echo "unknown argument: $1" >&2; exit 2 ;;
    esac
done
die() { echo "ERROR: $*" >&2; exit 2; }
[ -x "$LLAMA_CLI" ] || die "no llama-cli at $LLAMA_CLI"
[ -f "$MODEL" ] || die "no model at $MODEL"
[ -f "$PROMPT" ] || die "no prompt at $PROMPT"
TMP="${KEEPOUT:-$(mktemp -d)}"
mkdir -p "$TMP"
cleanup() { [ "$KEEP" = 1 ] || rm -rf "$TMP"; }
trap cleanup EXIT
SINCE="$(date -d '-1 second' '+%Y-%m-%d %H:%M:%S' 2>/dev/null || true)"
FAILED=0
fail() { echo "FAIL: $*" >&2; FAILED=1; }
pass() { echo "PASS: $*"; }
PROMPT_TEXT="$(cat "$PROMPT")"
echo "==> CPU-miss MoE expert pool gate (gate 87)"
echo "    cli=$LLAMA_CLI model=$MODEL gpu=$GPU ctx=$CTX n=$NGEN cache=${CACHE_MIB}MiB logs=$TMP"

run_arm() { # tag lv env...
    local tag="$1" lv="$2"; shift 2
    local -a envs=("$@")
    local -a flags=()
    [ -n "$lv" ] && flags=(-lv 4)
    if [ "${#envs[@]}" -gt 0 ]; then
        env -u MOE_CPU_MISS_POOL HIP_VISIBLE_DEVICES="$GPU" MOE_EXPERT_HEATMAP=load ROCBLAS_USE_HIPBLASLT=0 \
            MOE_EXPERT_CACHE_MIB="$CACHE_MIB" OMP_WAIT_POLICY=PASSIVE KMP_BLOCKTIME=0 "${envs[@]}" \
            timeout 600 "$LLAMA_CLI" -m "$MODEL" -ngl 99 -sm layer -ncmoe 40 -c "$CTX" -b 512 -ub 512 \
            -fa on -t 8 -p "$PROMPT_TEXT" -n "$NGEN" --seed 42 --temp 0 --single-turn --no-display-prompt "${flags[@]}" \
            > "$TMP/$tag.out" 2> "$TMP/$tag.log"
    else
        env -u MOE_CPU_MISS_POOL HIP_VISIBLE_DEVICES="$GPU" MOE_EXPERT_HEATMAP=load ROCBLAS_USE_HIPBLASLT=0 \
            MOE_EXPERT_CACHE_MIB="$CACHE_MIB" OMP_WAIT_POLICY=PASSIVE KMP_BLOCKTIME=0 \
            timeout 600 "$LLAMA_CLI" -m "$MODEL" -ngl 99 -sm layer -ncmoe 40 -c "$CTX" -b 512 -ub 512 \
            -fa on -t 8 -p "$PROMPT_TEXT" -n "$NGEN" --seed 42 --temp 0 --single-turn --no-display-prompt "${flags[@]}" \
            > "$TMP/$tag.out" 2> "$TMP/$tag.log"
    fi
}
hash_of() { python3 "$REPO_DIR/scripts/extract-generated.py" "$TMP/$1.out" 2>/dev/null | sed -nE 's/.*sha=([0-9a-f]+).*/\1/p'; }
need() { grep -Eq "$1" "$TMP/$2.log" && pass "$3" || fail "$3"; }
forbid() { grep -Eq "$1" "$TMP/$2.log" && fail "$3" || pass "$3"; }

# --- default and explicit-off census arms (-lv 4) ------------------------------------------
run_arm def_c "-lv 4"; [ $? -eq 0 ] || fail "default census arm exit"
run_arm off_c "-lv 4" MOE_CPU_MISS_POOL=0; [ $? -eq 0 ] || fail "explicit-off census arm exit"
forbid 'moe_cpu_pool:' def_c "default arm prints NO moe_cpu_pool census"
forbid 'moe_cpu_pool:' off_c "MOE_CPU_MISS_POOL=0 prints NO moe_cpu_pool census"

# --- opt-in census arm (-lv 4) -------------------------------------------------------------
run_arm on_c "-lv 4" MOE_CPU_MISS_POOL=auto MOE_CPU_MISS_POOL_PCIE_FRAC=0.2
[ $? -eq 0 ] || fail "opt-in census arm exit"
need 'moe_cpu_pool: dev [0-9]+ armed' on_c "opt-in arm reports armed"
need 'moe_cpu_pool: batches=[1-9][0-9]* jobs=[1-9][0-9]* .*gpu_timeouts=0 gpu_overflows=0 avx2=' on_c \
     "opt-in arm ran batches/jobs > 0 with zero timeouts/overflows"
forbid 'failed_flag=1|invalid doorbell request|fail-closed fault' on_c "opt-in arm has no doorbell fault"
need 'moe_cpu_pool: batches=' on_c "opt-in arm prints the exit census"

# --- text arms (no -lv) --------------------------------------------------------------------
run_arm def ""; [ $? -eq 0 ] || fail "default text arm exit"
run_arm off "" MOE_CPU_MISS_POOL=0; [ $? -eq 0 ] || fail "explicit-off text arm exit"
run_arm on "" MOE_CPU_MISS_POOL=auto MOE_CPU_MISS_POOL_PCIE_FRAC=0.2; [ $? -eq 0 ] || fail "opt-in text arm exit"
H_DEF=$(hash_of def); H_OFF=$(hash_of off); H_ON=$(hash_of on)
echo "    hashes: default=$H_DEF off=$H_OFF opt-in=$H_ON"
if [ -n "$H_DEF" ] && [ "$H_DEF" = "$H_OFF" ]; then
    pass "default == explicit-off greedy hash ($H_DEF)"
else
    fail "default and explicit-off greedy text differ (H_DEF=$H_DEF H_OFF=$H_OFF)"
fi
if [ -n "$H_ON" ]; then
    pass "opt-in arm produced non-empty text ($H_ON)"
else
    fail "opt-in arm produced no extractable text"
fi
if [ -n "$H_ON" ] && [ "$H_ON" != "$H_OFF" ]; then
    echo "    NOTE: opt-in greedy text differs from off (expected: CPU/GPU arithmetic differs while active)"
fi

if [ "$FAULTS" = 1 ] && [ -x "$REPO_DIR/scripts/check-gpu-faults.sh" ]; then
    if "$REPO_DIR/scripts/check-gpu-faults.sh" --since "$SINCE" \
            --log "$TMP/def_c.log" --log "$TMP/off_c.log" --log "$TMP/on_c.log" \
            --log "$TMP/def.log" --log "$TMP/off.log" --log "$TMP/on.log" >/dev/null 2>&1; then
        pass "GPU journal clean"
    else
        fail "GPU faults (run scripts/check-gpu-faults.sh for detail)"
    fi
fi
if [ "$FAILED" = 0 ]; then echo "GATE 87 PASS"; exit 0; else echo "GATE 87 FAIL"; exit 1; fi
