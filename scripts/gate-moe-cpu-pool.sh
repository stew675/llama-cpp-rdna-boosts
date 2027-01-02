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
#   HARD auto pregate    `MOE_CPU_MISS_POOL=auto` (no explicit PCIE_FRAC) starts dormant:
#                        `dev N pregate_dormant_init`, `pregate_admits=0 pregate_cpu_bench_calls=0`,
#                        no `armed`/`batches=`/`cpu_bench=` and no doorbell fault (r731, PR #716)
#   HARD legacy auto     `MOE_CPU_PREGATE_DISABLE=1` restores the immediate auto oracle: arms,
#                        runs the startup CPU micro-bench and prints no doorbell fault (PR #657)
#   HARD pregate admit   low-threshold `MOE_CPU_PREGATE_L2_*` arm admits `tier=L2`
#                        (`pregate_admits=1 pregate_cpu_bench_calls=1`, one lazy `cpu_bench=`)
#   HARD fault fallback  `MOE_CPU_MISS_POOL_INJECT_FAULT=timeout|invalid|overflow` with
#                        explicit PCIE_FRAC=0.2 must log `gpu_fallbacks=N>0`, the matching
#                        `status=6|1|4` line, and read the SAME greedy hash as the default/off
#                        arm (true GPU fallback recomputes delegated rows 0-ULP; PR #657)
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

run_arm() { # tag lv env...   (EXTRA_FLAGS="-lme 2" adds arm-specific CLI args)
    local tag="$1" lv="$2"; shift 2
    local -a envs=("$@")
    local -a flags=()
    local -a extra=()
    [ -n "$lv" ] && flags=(-lv 4)
    if [ -n "${EXTRA_FLAGS:-}" ]; then read -r -a extra <<< "$EXTRA_FLAGS"; fi
    if [ "${#envs[@]}" -gt 0 ]; then
        env -u MOE_CPU_MISS_POOL HIP_VISIBLE_DEVICES="$GPU" MOE_EXPERT_HEATMAP=load ROCBLAS_USE_HIPBLASLT=0 \
            MOE_EXPERT_CACHE_MIB="$CACHE_MIB" OMP_WAIT_POLICY=PASSIVE KMP_BLOCKTIME=0 "${envs[@]}" \
            timeout 600 "$LLAMA_CLI" -m "$MODEL" -ngl 99 -sm layer -ncmoe 40 "${extra[@]}" -c "$CTX" -b 512 -ub 512 \
            -fa on -t 8 -p "$PROMPT_TEXT" -n "$NGEN" --seed 42 --temp 0 --single-turn --no-display-prompt "${flags[@]}" \
            > "$TMP/$tag.out" 2> "$TMP/$tag.log"
    else
        env -u MOE_CPU_MISS_POOL HIP_VISIBLE_DEVICES="$GPU" MOE_EXPERT_HEATMAP=load ROCBLAS_USE_HIPBLASLT=0 \
            MOE_EXPERT_CACHE_MIB="$CACHE_MIB" OMP_WAIT_POLICY=PASSIVE KMP_BLOCKTIME=0 \
            timeout 600 "$LLAMA_CLI" -m "$MODEL" -ngl 99 -sm layer -ncmoe 40 "${extra[@]}" -c "$CTX" -b 512 -ub 512 \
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

# --- v8 L3 in-place + async promotion arms (r737, contributor PR #718): -lme 2 forces a partial
# pinned L2 complement so delegated misses are L3 pageable-master reads; they must run L3 jobs,
# promote L3->L2, stay fault-free, and be suppressed by MOE_CPU_V8_L3_INPLACE=0.
EXTRA_FLAGS="-lme 2" run_arm l3_c "-lv 4" MOE_CPU_MISS_POOL=auto MOE_CPU_MISS_POOL_PCIE_FRAC=0.2
[ $? -eq 0 ] || fail "v8 L3 in-place census arm exit"
need 'moe_cpu_pool: v8 l3_inplace_jobs=[1-9][0-9]*' l3_c "v8 L3 in-place arm runs L3 jobs"
need 'l3_promote_ok=[1-9][0-9]*' l3_c "v8 L3 in-place arm promotes L3->L2"
need 'l3_fault_latched=0' l3_c "v8 L3 in-place arm has no latched fault"
forbid 'failed_flag=1|invalid doorbell request|fail-closed fault' l3_c "v8 L3 in-place arm has no doorbell fault"

EXTRA_FLAGS="-lme 2" run_arm l3_off_c "-lv 4" MOE_CPU_MISS_POOL=auto MOE_CPU_MISS_POOL_PCIE_FRAC=0.2 MOE_CPU_V8_L3_INPLACE=0
[ $? -eq 0 ] || fail "v8 L3 kill-switch census arm exit"
need 'moe_cpu_pool: batches=' l3_off_c "v8 L3 kill-switch arm still runs the L2 pool"
forbid 'v8 l3_inplace_jobs=' l3_off_c "MOE_CPU_V8_L3_INPLACE=0 suppresses the L3 path"

EXTRA_FLAGS="-lme 2" run_arm l3_inj_t_c "-lv 4" MOE_CPU_MISS_POOL=auto MOE_CPU_MISS_POOL_PCIE_FRAC=0.2 MOE_CPU_MISS_POOL_INJECT_FAULT=timeout
[ $? -eq 0 ] || fail "v8 L3 timeout-injection census arm exit"
need 'v8 L3 fault latched \(sync_rescue_fb_flag\)' l3_inj_t_c "v8 L3 timeout latches the fault"
need 'v8 sync-rescue recovered|l3_host_rescues=[1-9][0-9]*' l3_inj_t_c "v8 L3 timeout executes host rescue"
need 'l3_fault_latched=1' l3_inj_t_c "v8 L3 timeout census records the latch"

# --- auto pregate dormant, legacy auto oracle (pregate disabled) and pregate admission ---------
run_arm auto_c "-lv 4" MOE_CPU_MISS_POOL=auto
[ $? -eq 0 ] || fail "auto-pregate dormant census arm exit"
need 'moe_cpu_pool: dev [0-9]+ pregate_dormant_init' auto_c "auto arm starts in pregate_dormant_init"
need 'pregate_admits=0 pregate_cpu_bench_calls=0' auto_c "auto pregate arm stayed dormant (0 admits / 0 bench)"
forbid 'moe_cpu_pool: dev [0-9]+ armed' auto_c "auto pregate arm does not arm workers"
forbid 'moe_cpu_pool: batches=' auto_c "auto pregate arm ran no CPU pool batches"
forbid 'cpu_bench=' auto_c "auto pregate arm deferred the startup micro-bench"
forbid 'failed_flag=1|invalid doorbell request|fail-closed fault' auto_c "auto pregate arm has no doorbell fault"

run_arm auto_legacy_c "-lv 4" MOE_CPU_MISS_POOL=auto MOE_CPU_PREGATE_DISABLE=1
[ $? -eq 0 ] || fail "legacy auto-oracle census arm exit"
need 'moe_cpu_pool: dev [0-9]+ armed' auto_legacy_c "legacy auto-oracle arm reports armed"
need 'cpu_bench=[0-9]+\.[0-9]+ GB/s' auto_legacy_c "legacy auto-oracle startup CPU micro-bench ran"
forbid 'failed_flag=1|invalid doorbell request|fail-closed fault' auto_legacy_c "legacy auto-oracle arm has no doorbell fault"

run_arm auto_admit_c "-lv 4" MOE_CPU_MISS_POOL=auto \
    MOE_CPU_PREGATE_L2_MIN_CUM_MIB=1 MOE_CPU_PREGATE_L2_MIN_MIB_PER_TOK=0 \
    MOE_CPU_PREGATE_L2_EXCESS_MIB=1 MOE_CPU_PREGATE_L2_MIN_GAIN=0
[ $? -eq 0 ] || fail "pregate low-threshold admission arm exit"
need 'moe_cpu_pool: dev [0-9]+ pregate_admit tier=L2' auto_admit_c "low-threshold pregate arm admits tier=L2"
need 'pregate_admits=1 pregate_cpu_bench_calls=1' auto_admit_c "low-threshold pregate arm records one lazy admit/bench"
need 'cpu_bench=[0-9]+\.[0-9]+ GB/s' auto_admit_c "low-threshold pregate arm ran the lazy CPU micro-bench"
forbid 'failed_flag=1|invalid doorbell request|fail-closed fault' auto_admit_c "low-threshold pregate arm has no doorbell fault"

run_arm inj_t_c "-lv 4" MOE_CPU_MISS_POOL=auto MOE_CPU_MISS_POOL_PCIE_FRAC=0.2 MOE_CPU_MISS_POOL_INJECT_FAULT=timeout
[ $? -eq 0 ] || fail "fault-injection timeout census arm exit"
need 'status=6' inj_t_c "timeout injection reports status=6"
need 'moe_cpu_pool: gpu_fallbacks=[1-9][0-9]*' inj_t_c "timeout injection runs the GPU fallback"

run_arm inj_i_c "-lv 4" MOE_CPU_MISS_POOL=auto MOE_CPU_MISS_POOL_PCIE_FRAC=0.2 MOE_CPU_MISS_POOL_INJECT_FAULT=invalid
[ $? -eq 0 ] || fail "fault-injection invalid census arm exit"
need 'status=1' inj_i_c "invalid injection reports status=1"
need 'moe_cpu_pool: gpu_fallbacks=[1-9][0-9]*' inj_i_c "invalid injection runs the GPU fallback"

run_arm inj_o_c "-lv 4" MOE_CPU_MISS_POOL=auto MOE_CPU_MISS_POOL_PCIE_FRAC=0.2 MOE_CPU_MISS_POOL_INJECT_FAULT=overflow
[ $? -eq 0 ] || fail "fault-injection overflow census arm exit"
need 'status=4' inj_o_c "overflow injection reports status=4"
need 'moe_cpu_pool: gpu_fallbacks=[1-9][0-9]*' inj_o_c "overflow injection runs the GPU fallback"

# --- text arms (no -lv) --------------------------------------------------------------------
run_arm def ""; [ $? -eq 0 ] || fail "default text arm exit"
run_arm off "" MOE_CPU_MISS_POOL=0; [ $? -eq 0 ] || fail "explicit-off text arm exit"
run_arm on "" MOE_CPU_MISS_POOL=auto MOE_CPU_MISS_POOL_PCIE_FRAC=0.2; [ $? -eq 0 ] || fail "opt-in text arm exit"
run_arm inj_t "" MOE_CPU_MISS_POOL=auto MOE_CPU_MISS_POOL_PCIE_FRAC=0.2 MOE_CPU_MISS_POOL_INJECT_FAULT=timeout
[ $? -eq 0 ] || fail "fault-injection timeout text arm exit"
run_arm inj_i "" MOE_CPU_MISS_POOL=auto MOE_CPU_MISS_POOL_PCIE_FRAC=0.2 MOE_CPU_MISS_POOL_INJECT_FAULT=invalid
[ $? -eq 0 ] || fail "fault-injection invalid text arm exit"
run_arm inj_o "" MOE_CPU_MISS_POOL=auto MOE_CPU_MISS_POOL_PCIE_FRAC=0.2 MOE_CPU_MISS_POOL_INJECT_FAULT=overflow
[ $? -eq 0 ] || fail "fault-injection overflow text arm exit"
EXTRA_FLAGS="-lme 2" run_arm l3 "" MOE_CPU_MISS_POOL=auto MOE_CPU_MISS_POOL_PCIE_FRAC=0.2
[ $? -eq 0 ] || fail "v8 L3 in-place text arm exit"
EXTRA_FLAGS="-lme 2" run_arm l3_inj_t "" MOE_CPU_MISS_POOL=auto MOE_CPU_MISS_POOL_PCIE_FRAC=0.2 MOE_CPU_MISS_POOL_INJECT_FAULT=timeout
[ $? -eq 0 ] || fail "v8 L3 timeout-injection text arm exit"
H_DEF=$(hash_of def); H_OFF=$(hash_of off); H_ON=$(hash_of on)
H_IT=$(hash_of inj_t); H_II=$(hash_of inj_i); H_IO=$(hash_of inj_o)
H_L3=$(hash_of l3); H_L3IT=$(hash_of l3_inj_t)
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
for pair in "timeout:$H_IT" "invalid:$H_II" "overflow:$H_IO"; do
    name="${pair%%:*}"; h="${pair#*:}"
    if [ -n "$h" ] && [ "$h" = "$H_OFF" ]; then
        pass "fault-injection $name greedy hash == off (true GPU fallback is 0-ULP)"
    else
        fail "fault-injection $name greedy text differs from off (H_OFF=$H_OFF got=$h)"
    fi
done
if [ -n "$H_L3" ]; then
    pass "v8 L3 in-place arm produced non-empty text ($H_L3)"
else
    fail "v8 L3 in-place arm produced no extractable text"
fi
if [ -n "$H_L3IT" ]; then
    pass "v8 L3 timeout-injection text arm produced non-empty text ($H_L3IT)"
else
    fail "v8 L3 timeout-injection text arm produced no extractable text"
fi

if [ "$FAULTS" = 1 ] && [ -x "$REPO_DIR/scripts/check-gpu-faults.sh" ]; then
    if "$REPO_DIR/scripts/check-gpu-faults.sh" --since "$SINCE" \
            --log "$TMP/def_c.log" --log "$TMP/off_c.log" --log "$TMP/on_c.log" \
            --log "$TMP/auto_c.log" --log "$TMP/auto_legacy_c.log" --log "$TMP/auto_admit_c.log" --log "$TMP/inj_t_c.log" --log "$TMP/inj_i_c.log" --log "$TMP/inj_o_c.log" \
            --log "$TMP/l3_c.log" --log "$TMP/l3_off_c.log" --log "$TMP/l3_inj_t_c.log" \
            --log "$TMP/def.log" --log "$TMP/off.log" --log "$TMP/on.log" \
            --log "$TMP/inj_t.log" --log "$TMP/inj_i.log" --log "$TMP/inj_o.log" \
            --log "$TMP/l3.log" --log "$TMP/l3_inj_t.log" >/dev/null 2>&1; then
        pass "GPU journal clean"
    else
        fail "GPU faults (run scripts/check-gpu-faults.sh for detail)"
    fi
fi
if [ "$FAILED" = 0 ]; then echo "GATE 87 PASS"; exit 0; else echo "GATE 87 FAIL"; exit 1; fi
