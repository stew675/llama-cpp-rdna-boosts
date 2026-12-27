#!/usr/bin/env bash
# Partial pinned-master MoE expert-cache device-remap gate (GitHub issue #653).
#
# WHY THIS EXISTS
#   A PARTIAL pinned host-expert master (`--host-experts pinned`, `--moe-cache-mib N` smaller than the
#   host-expert set) used to take the sync-free mirror device-remap path.  That path encodes every
#   non-resident expert as a "cold" id in one map built a call BEFORE the residency policy sees the current
#   routing, so an admission-rejected miss is read in place from the pinned host master over PCIe inside the
#   MoE kernel a call late.  Under a multi-token MTP verify batch every token warp reads the same host expert
#   and the promoted resident lags an extra call; on the reporter's 16 GiB gfx1101 shape that measured
#   -18..-22 % decode against the eager/ClassLRU baseline.  The fix routes a partial pinned master through the
#   sub-mirror miss/repair path instead: the -1 miss sentinel is detected on the CURRENT routing, the policy
#   runs on that routing, and admitted experts are in their arena slots before the GEMM (a rejected cold miss
#   is still representable as `slots + expert`).  Since r667 the same sub-mirror current-routing repair also
#   covers a PARTIAL covering host pool (`-lme mirror` / `--host-experts pool`: the pool's host side covers
#   the whole set, but the device arena's `slots < n_experts`), gated by `MOE_HOST_POOL_PARTIAL_REPAIR`
#   (default 1, `=0` restores the pre-r667 asynchronous cold map that seeded pool cold ids for every
#   non-resident expert).
#
# WHAT IT CHECKS  (every criterion HARD; 0 = PASS)
#   * `default` (plain no-slab fallback: `GGML_CUDA_SLAB_MIN_ARENA_MIB=999999` + `--moe-cache-mib 576`,
#     Qwen4-35B-A3B IQ4_XS embedded MTP, `--spec-type draft-mtp --spec-draft-n-max 3`, `-ncmoe 7
#     --host-experts pinned`): exits 0 with non-empty text; the `-lv 4` census shows the plain fallback
#     (`falling back to the plain`), `MoE expert cache` with tables > 0, `device remap: N tables served`
#     with N > 0, and `device remap sub-mirror: ... submirror_repairs=K ...` with K > 0 and
#     `submirror_fallbacks=0` -- i.e. a partial pinned master now repairs on the current routing.
#     A draft-acceptance line proves the MTP verify batch really ran; no abort/assert/signal.
#   * `submirror-off` (`GGML_MOE_DEVREMAP_SUBMIRROR=0`): the sub-mirror path is suppressed (no
#     `device remap sub-mirror:` line) and the eager path serves the same greedy text.
#   * `devremap-off` (`GGML_MOE_DEVREMAP=0`) and `cold-off` (`MOE_EXPERT_CACHE_COLD_UVA=0`): both read the
#     SAME greedy text as `default` -- the fix is value-neutral (same expert bytes, different placement path).
#   * `pool` arms (r667, covering host pool `-lme mirror` with the same partial arena 576 MiB on the same
#     model: `pool-default-text` / `pool-default-census`): the `-lv 4` census shows the pool layout is a
#     covering MIRROR and `device remap sub-mirror: ... submirror_repairs=K ...` with K > 0 and
#     `submirror_fallbacks=0`; `pool-repair-off-census` (`MOE_HOST_POOL_PARTIAL_REPAIR=0`) prints NO
#     `device remap sub-mirror:` line (the pre-r667 async cold map is restored); and `pool-default-text` /
#     `pool-repair-off-text` read the SAME greedy text as `default` (value-neutral).
#   * `prefix` (only when PREFIX_BIN is executable): the PRE-FIX binary on the same census arm must FAIL the
#     mechanism criterion (no `submirror_repairs=K>0` for the partial pinned master).  A missing PREFIX_BIN is
#     reported as INFO, not a vacuous PASS.
#   * GPU journal clean over the gate window (`--no-faults` skips the journal check).
#
# Usage: ./scripts/gate-moe-devremap-partial.sh [--no-faults] [--keep]
# Env:   LLAMA_CLI, PREFIX_BIN, MODEL, PROMPT, GPU, CTX, NGEN, NCMOE, CACHE_MIB, TIMEOUT
# Exit:  0 = PASS, 1 = FAIL, 2 = prerequisite error.
set -uo pipefail
REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
LLAMA_CLI="${LLAMA_CLI:-$HOME/llama.cpp/build-rocm/bin/llama-cli}"
PREFIX_BIN="${PREFIX_BIN:-${PRE_FIX_BIN:-}}"
MODEL="${MODEL:-/llm/models/Qwen4/35B-A3B/IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf}"
PROMPT="${PROMPT:-$REPO_DIR/prompts/code-python.txt}"
GPU="${GPU:-0}"
CTX="${CTX:-8192}"
NGEN="${NGEN:-64}"
NCMOE="${NCMOE:-7}"
CACHE_MIB="${CACHE_MIB:-576}"
TIMEOUT="${TIMEOUT:-600}"
FAULTS=1
KEEP=0
for arg in "$@"; do
    case "$arg" in
        --no-faults) FAULTS=0 ;;
        --keep)      KEEP=1 ;;
        -h|--help)   sed -n '2,/^set -uo/p' "$0" | sed 's/^# \{0,1\}//; /^set -uo/d'; exit 0 ;;
        *) echo "unknown argument: $arg" >&2; exit 2 ;;
    esac
done
die() { echo "ERROR: $*" >&2; exit 2; }
[ -x "$LLAMA_CLI" ] || die "no llama-cli at $LLAMA_CLI"
[ -f "$MODEL" ]     || die "no model at $MODEL (set MODEL to a Qwen4-35B-A3B MoE GGUF with an embedded MTP head)"
[ -f "$PROMPT" ]    || die "no prompt at $PROMPT"
[ -x "$REPO_DIR/scripts/extract-generated.py" ] || die "missing scripts/extract-generated.py"

WORK="$(mktemp -d "${TMPDIR:-/tmp}/gate-653.XXXXXX")"
cleanup() { if [ "$KEEP" = 1 ]; then echo "kept: $WORK"; else rm -rf "$WORK"; fi; }
trap cleanup EXIT
SINCE="$(date -d '-1 second' '+%Y-%m-%d %H:%M:%S' 2>/dev/null || true)"
FAILS=0
pass() { printf 'PASS  %s\n' "$*"; }
fail() { printf 'FAIL  %s\n' "$*"; FAILS=$((FAILS + 1)); }
info() { printf '      %s\n' "$*"; }

PROMPT_TEXT="$(cat "$PROMPT")"
run_one() { # name bin envs lv
    local name="$1" bin="$2" envs="$3" lv="$4"
    shift 4
    local log="$WORK/$name.log"
    local -a lv_args=()
    [ "$lv" = 4 ] && lv_args=(-lv 4)
    # shellcheck disable=SC2086
    env $envs HIP_VISIBLE_DEVICES="$GPU" MOE_EXPERT_HEATMAP=load ROCBLAS_USE_HIPBLASLT=0 \
        GGML_CUDA_SLAB_MIN_ARENA_MIB=999999 HSA_DISABLE_COREDUMP_ON_EXCEPTION=1 \
        timeout "$TIMEOUT" "$bin" -m "$MODEL" -c "$CTX" -ctk q4_0 -ctv q4_0 -fa on -ngl 99 \
        -ncmoe "$NCMOE" --host-experts pinned -ub 512 -b 4096 --moe-cache-mib "$CACHE_MIB" \
        --spec-type draft-mtp --spec-draft-n-max 3 --spec-draft-p-min 0.65 --spec-draft-n-ubatch 128 \
        -p "$PROMPT_TEXT" -n "$NGEN" --seed 42 --temp 0 --single-turn --no-display-prompt -t 8 \
        ${lv_args[@]} "$@" >"$log" 2>&1
    printf '%s' "$?" > "$WORK/$name.rc"
    printf '%s' "$log" > "$WORK/$name.path"
    return 0
}
run_pool() { # name bin envs lv  (covering host pool: -lme mirror instead of --host-experts pinned)
    local name="$1" bin="$2" envs="$3" lv="$4"
    shift 4
    local log="$WORK/$name.log"
    local -a lv_args=()
    [ "$lv" = 4 ] && lv_args=(-lv 4)
    # shellcheck disable=SC2086
    env $envs HIP_VISIBLE_DEVICES="$GPU" MOE_EXPERT_HEATMAP=load ROCBLAS_USE_HIPBLASLT=0 \
        GGML_CUDA_SLAB_MIN_ARENA_MIB=999999 HSA_DISABLE_COREDUMP_ON_EXCEPTION=1 \
        timeout "$TIMEOUT" "$bin" -m "$MODEL" -c "$CTX" -ctk q4_0 -ctv q4_0 -fa on -ngl 99 \
        -ncmoe "$NCMOE" -lme mirror -ub 512 -b 4096 --moe-cache-mib "$CACHE_MIB" \
        --spec-type draft-mtp --spec-draft-n-max 3 --spec-draft-p-min 0.65 --spec-draft-n-ubatch 128 \
        -p "$PROMPT_TEXT" -n "$NGEN" --seed 42 --temp 0 --single-turn --no-display-prompt -t 8 \
        ${lv_args[@]} "$@" >"$log" 2>&1
    printf '%s' "$?" > "$WORK/$name.rc"
    printf '%s' "$log" > "$WORK/$name.path"
    return 0
}
rc_of() { cat "$WORK/$1.rc"; }
log_of() { cat "$WORK/$1.path"; }
hash_of() {
    python3 "$REPO_DIR/scripts/extract-generated.py" "$(log_of "$1")" 2>/dev/null | sed -nE 's/.*sha=([0-9a-f]+).*/\1/p' | tail -1
}
gen_of() {
    grep -oE 'Generation: +[0-9.]+ t/s' "$(log_of "$1")" | tail -1 | grep -oE '[0-9.]+' || true
}

echo "==> partial pinned-master MoE devremap gate (issue #653)"
echo "    cli=$LLAMA_CLI model=$(basename "$MODEL") gpu=$GPU ctx=$CTX n=$NGEN ncmoe=$NCMOE cache=$CACHE_MIB"

# default: text + census
run_one default-text "$LLAMA_CLI" "" ""
run_one default-census "$LLAMA_CLI" "" 4
for arm in default-text default-census; do
    if [ "$(rc_of "$arm")" = 0 ]; then pass "$arm exit 0"; else fail "$arm exit $(rc_of "$arm")"; fi
    if grep -qE "GGML_ASSERT|terminate called|Segmentation fault|Aborted" "$(log_of "$arm")"; then
        fail "$arm aborted (see $(log_of "$arm"))"
    fi
done
T_DEF="$(hash_of default-text)"
if [ -n "$T_DEF" ]; then pass "default produced text sha=$T_DEF"; else fail "default produced no extractable text"; fi
CLOG="$(log_of default-census)"
grep -q "falling back to the plain" "$CLOG" && pass "plain no-slab fallback reached" || fail "default did not reach the plain fallback"
grep -qE "MoE expert cache:.*tables=[1-9][0-9]*" "$CLOG" && pass "expert cache tables > 0" || fail "no expert-cache tables census"
grep -qE "device remap: [1-9][0-9]* tables served" "$CLOG" && pass "device remap served tables" || fail "device remap did not serve tables"
SM_LINE="$(grep -E "device remap sub-mirror:" "$CLOG" | tail -1 || true)"
if printf '%s' "$SM_LINE" | grep -qE "submirror_repairs=[1-9][0-9]*"; then
    pass "partial pinned master uses current-routing sub-mirror repair ($(printf '%s' "$SM_LINE" | sed -E 's/.*(submirror_hits=[0-9]+ submirror_repairs=[0-9]+ submirror_fallbacks=[0-9]+).*/\1/'))"
else
    fail "default did not repair the partial pinned master on the current routing (sub-mirror line: '${SM_LINE:-none}')"
fi
if [ -n "$SM_LINE" ] && printf '%s' "$SM_LINE" | grep -qE "submirror_fallbacks=0 "; then
    pass "no sub-mirror fallbacks"
else
    fail "sub-mirror fallbacks (line: '${SM_LINE:-none}')"
fi
grep -qE "draft acceptance = [0-9.]+" "$CLOG" && pass "MTP verify batch ran (draft acceptance present)" || fail "no draft acceptance line"

# kill-switch / equivalence arms (text must be byte-identical)
run_one submirror-off "$LLAMA_CLI" "GGML_MOE_DEVREMAP_SUBMIRROR=0" ""
run_one submirror-off-census "$LLAMA_CLI" "GGML_MOE_DEVREMAP_SUBMIRROR=0" 4
run_one devremap-off "$LLAMA_CLI" "GGML_MOE_DEVREMAP=0" ""
run_one cold-off "$LLAMA_CLI" "MOE_EXPERT_CACHE_COLD_UVA=0" ""
if grep -q "device remap sub-mirror:" "$(log_of submirror-off-census)"; then
    fail "GGML_MOE_DEVREMAP_SUBMIRROR=0 did not suppress the sub-mirror path"
else
    pass "GGML_MOE_DEVREMAP_SUBMIRROR=0 suppresses the sub-mirror path (eager fallback)"
fi
for arm in submirror-off devremap-off cold-off; do
    if [ "$(rc_of "$arm")" != 0 ]; then
        fail "$arm exit $(rc_of "$arm")"
        continue
    fi
    h="$(hash_of "$arm")"
    if [ -n "$h" ] && [ "$h" = "$T_DEF" ]; then
        pass "$arm text identical ($h)"
    else
        fail "$arm text moved ($h vs ${T_DEF:-none})"
    fi
done

# ---- covering host pool partial table (r667: MOE_HOST_POOL_PARTIAL_REPAIR) ----
run_pool pool-default-text      "$LLAMA_CLI" "" ""
run_pool pool-default-census    "$LLAMA_CLI" "" 4
run_pool pool-repair-off-text   "$LLAMA_CLI" "MOE_HOST_POOL_PARTIAL_REPAIR=0" ""
run_pool pool-repair-off-census "$LLAMA_CLI" "MOE_HOST_POOL_PARTIAL_REPAIR=0" 4
for arm in pool-default-text pool-default-census pool-repair-off-text pool-repair-off-census; do
    if [ "$(rc_of "$arm")" = 0 ]; then pass "$arm exit 0"; else fail "$arm exit $(rc_of "$arm")"; fi
    if grep -qE "GGML_ASSERT|terminate called|Segmentation fault|Aborted" "$(log_of "$arm")"; then
        fail "$arm aborted (see $(log_of "$arm"))"
    fi
done
PCLOG="$(log_of pool-default-census)"
grep -qE "host pool layout .*MIRROR" "$PCLOG" && pass "covering host pool layout is a MIRROR" || fail "pool arm did not resolve a covering host pool"
PSM_LINE="$(grep -E "device remap sub-mirror:" "$PCLOG" | tail -1 || true)"
if printf '%s' "$PSM_LINE" | grep -qE "submirror_repairs=[1-9][0-9]*"; then
    pass "partial covering pool uses current-routing sub-mirror repair ($(printf '%s' "$PSM_LINE" | sed -E 's/.*(submirror_hits=[0-9]+ submirror_repairs=[0-9]+ submirror_fallbacks=[0-9]+).*/\1/'))"
else
    fail "default did not repair the partial covering pool on the current routing (sub-mirror line: '${PSM_LINE:-none}')"
fi
if [ -n "$PSM_LINE" ] && printf '%s' "$PSM_LINE" | grep -qE "submirror_fallbacks=0 "; then
    pass "covering pool: no sub-mirror fallbacks"
else
    fail "covering pool: sub-mirror fallbacks (line: '${PSM_LINE:-none}')"
fi
if grep -q "device remap sub-mirror:" "$(log_of pool-repair-off-census)"; then
    fail "MOE_HOST_POOL_PARTIAL_REPAIR=0 did not suppress the sub-mirror path on the covering pool"
else
    pass "MOE_HOST_POOL_PARTIAL_REPAIR=0 restores the async cold map (no sub-mirror line)"
fi
for arm in pool-default-text pool-repair-off-text; do
    h="$(hash_of "$arm")"
    if [ -n "$h" ] && [ "$h" = "$T_DEF" ]; then
        pass "$arm text identical ($h)"
    else
        fail "$arm text moved ($h vs ${T_DEF:-none})"
    fi
done

# pre-fix negative control when a binary is supplied
if [ -n "$PREFIX_BIN" ] && [ -x "$PREFIX_BIN" ]; then
    run_one prefix-census "$PREFIX_BIN" "" 4
    PLOG="$(log_of prefix-census)"
    if grep -qE "device remap sub-mirror:.*submirror_repairs=[1-9][0-9]*" "$PLOG"; then
        fail "PRE-FIX binary unexpectedly used current-routing sub-mirror repair for the partial pinned master"
    else
        pass "PRE-FIX binary fails the mechanism criterion (negative control)"
    fi
else
    info "PREFIX_BIN not set/executable: pre-fix negative control skipped (submirror-off arm is the in-tree control)"
fi

# timing is reported only (a timing threshold is never a gate on a noisy desktop box)
info "generation t/s: default=$(gen_of default-text) submirror-off=$(gen_of submirror-off) devremap-off=$(gen_of devremap-off) cold-off=$(gen_of cold-off)"

if [ "$FAULTS" = 1 ] && [ -x "$REPO_DIR/scripts/check-gpu-faults.sh" ]; then
    logs=()
    for f in "$WORK"/*.log; do logs+=(--log "$f"); done
    if "$REPO_DIR/scripts/check-gpu-faults.sh" --since "$SINCE" "${logs[@]}" >/dev/null 2>&1; then
        pass "GPU journal clean"
    else
        fail "GPU faults (run scripts/check-gpu-faults.sh for detail)"
    fi
fi
if [ "$FAILS" = 0 ]; then echo "GATE 88 PASS"; exit 0; else echo "GATE 88 FAIL"; exit 1; fi
