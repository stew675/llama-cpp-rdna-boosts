#!/usr/bin/env bash
# The MoE cache translation gate (`--moe-cache-mib` -> this delivery's expert arena), GitHub issue #494.
#
# WHY THIS EXISTS
#   Upstream's `--moe-cache-mib` sizes upstream's `llama_moe_cache` across the devices as a TOTAL.  With this
#   delivery applied that engine is DORMANT since r507 (`common/arg.cpp` no longer sets
#   `cparams.moe_cache_size`, the only gate on its construction) and the option is TRANSLATED onto the
#   delivery's arena, whose budget is PER DEVICE (`MOE_EXPERT_CACHE_MIB`): the total is divided across the
#   devices that hold host-resident expert bytes in proportion to those bytes, REFUSED below 2048 MiB/device
#   with the arithmetic in the message, and an explicit `MOE_EXPERT_CACHE_MIB` still wins (per device, with a
#   warning).  `--moe-cache-cpu-share` is ACCEPTED AND IGNORED with a warning that names
#   `GGML_OP_OFFLOAD_MIN_BATCH` and prints its current value: this delivery decides which routed work the CPU
#   does by WORKLOAD SIZE, per device, never by expert.
#
#   The defect this fixes: before r507 the pair `--moe-cache-mib` + `--moe-cache-cpu-share > 0` built
#   upstream's CPU arm, whose routing ids carry -1 for every expert that arm does not compute, and this
#   delivery's scheduler used-expert readback asserted on them -- `ggml-backend.cpp`:
#   `GGML_ASSERT(id >= 0 && id < n_expert)`, exit 134 (a host-side assert: the GPU journal stays clean).
#   The reporter's shape is the `control-neg` arm below, run against the PRE-FIX binary (`PREFIX_BIN`): it MUST
#   fail, or this gate is vacuous (the same shape as `gate-cublas-residency.sh`'s pre-r496 control).
#
# WHAT IT CHECKS  (every criterion is HARD; 0 = PASS)
#   * NOTICES, visible WITHOUT `-lv`.  They are `fprintf(stderr)` on purpose: `common_params_parse_ex()`
#     installs `params.verbosity` as the common log threshold at the START of parsing and `llama-cli`'s default
#     is ERROR, so a LOG_WRN emitted from a parse handler is FILTERED (measured on r506: `-c 64 -c 64` prints no
#     DEPRECATED line, `-lv 2 -c 64 -c 64` does).  A notice that reinterprets the operator's command line has to
#     be visible by default.  The share notice must name `GGML_OP_OFFLOAD_MIN_BATCH` and print its CURRENT
#     value, which is asserted twice (the default 32, and 64 through the env) so a hardcoded number fails.
#   * `default`: the delivery's `-lv 4` census shows `tables>0` on a device, and its greedy text is the
#     reference hash T0.  Everything below is compared against it, so a build whose cache never ran cannot
#     pass the arms that expect it to.
#   * `mib`, `mib-env`: the translation line prints the total and one share per device; every device's census
#     budget EQUALS the share the translation printed for it; the cache is on (`tables>0`); the text is T0.
#   * `mib0`: `--moe-cache-mib 0` DISABLES the cache (no `tables=` line at all), does not abort, text T0.
#   * `small` / `small-env` (issue #640): sub-2048 MiB budgets are SUPPORTED, not refused: `--moe-cache-mib
#     576` and `MOE_EXPERT_CACHE_MIB=576` must run, show the arena ON at that budget (the slab floor follows
#     an explicit small budget), and read T0.  `tiny-refuse` pins the 64 MiB/device technical minimum with
#     the arithmetic in its refusal.
#   * `mib-both`: an explicit `MOE_EXPERT_CACHE_MIB` wins over the command line (per-device budget = the env
#     value, and BOTH notices are printed), text T0.
#   * `nkvo` (issue #655): `--moe-cache-mib` with `--no-kv-offload` must run (exit 0), translate, keep the arena
#     ON and print no abort.  `--no-kv-offload` changes the kernels, so this arm does not compare text to T0.
#   * `decline-auto` / `fallback-small` (section G): with the slab forced to decline at the cache-floor test
#     (`GGML_CUDA_SLAB_MIN_ARENA_MIB=999999`), the AUTO budget keeps the #136 streaming fallback (cache
#     disabled, no raw arena), while an EXPLICIT small budget falls back to the plain no-slab path and STILL
#     gets its bounded raw-arena cache (the issue #640 tight-VRAM path).  Issue #663 adds the other decline:
#     when the slab cannot even be CREATED because its reserve plus two chunks do not fit, an AUTO budget
#     falls back to the plain no-slab automatic arena instead of disabling the cache (`G-auto-fit`); only a
#     creatable slab that cannot host work + the cache floor streams.  All arms read T0, so the fallback
#     changes residency only, never the answer.
#   * `mib-3dev` (`-sm layer`, 3 devices): the division is proportional -- the shares sum to the total to
#     within one MiB per device and each clears the 2048 MiB floor -- the census agrees per device, and the
#     text equals the SAME shape without the option (`default-3dev`).
#   * `tensor` (`-sm tensor`, 2 devices): the division reaches a TENSOR split at all -- the weighting source is
#     each real device's host-expert bytes, which is the thing that had to be verified (the index-based
#     `llama_model_moe_host_expert_bytes()` reads 0 behind the Meta device) -- and the text equals the same
#     shape without the option (`default-tensor`).
#   * `ids-neg`: with `GGML_SCHED_IDS_NEGATIVE_INJECT=4` the readback SKIPS negative ids, counts them per table
#     (`negative routing ids skipped`, count>0) and stages the same experts (text T0).  This is the only arm
#     that reaches the tolerant half at all: with the engine dormant, a delivery run emits no negative id, so
#     the skip would otherwise be unexercised.
#   * `ids-neg-bisect`: `GGML_SCHED_IDS_NEGATIVE=0` restores the assert, and the injector really reaches it
#     (the arm MUST abort) -- the in-fix negative control for the tolerant half, and the proof that the
#     injector is not a no-op.
#   * `control-neg`: the PRE-FIX binary on the reporter's shape MUST fail (exit != 0 and the assert).
#   SKIP conditions (exit 3, never a vacuous PASS): no `PREFIX_BIN` binary to run `control-neg` with, or a
#   `default` arm that prints no MoE cache census at all (the pre-change build).
#
# WHAT TEXT CANNOT GRADED HERE: the option's effect is invisible in generated text (residency is value-neutral
#   by construction, and the two engines read one greedy text), so the `-lv 4` census lines are the oracle and
#   the text arms are the regression guard.  `-lv 3` is banned in this tree and takes no part below.
#
# Usage:
#   ./gate-moe-cache-cli.sh [--no-prefix] [--keep]
#
# Environment:
#   CLI          the build under test              (default: ~/llama.cpp/build-rocm/bin/llama-cli)
#   PREFIX_BIN   the PRE-r507 llama-cli            (default: ~/.cache/rdna-boosts/pre-fix-r506/llama-cli;
#                                                    provisioned at r607 by applying tag v19-8e821c729-r506's
#                                                    patch set at base 8e821c729 and copying build/bin/)
#   MODEL        a MoE GGUF with host-resident experts (default: Qwen3.6-35B-A3B Q4_K_M on this box)
#   DEVICES      1-device arm's HIP_VISIBLE_DEVICES (default: 0)
#   DEVICES_3    the 3-device arm's list           (default: 0,1,2)
#   DEVICES_2    the 2-device tensor arm's list    (default: 0,1)
#   TOTAL_MIB    the total the 1-device arms ask for (default: 6000)
#   TOTAL_3_MIB  the total the 3-device arm asks for (default: 12288)
#   TOTAL_T_MIB  the total the tensor arm asks for   (default: 8192)
#   ENV_MIB      the explicit per-device value used by `mib-both` (default: 4096)
#   CTX          context size for every arm         (default: 4096)
#   NGEN         generated tokens per text arm      (default: 24)
#   EXTRA        extra args for every llama-cli arm
#
# Exit: 0 = PASS, 1 = FAIL (a criterion), 2 = usage/prerequisite error, 3 = SKIP (no negative control / the
#       build predates the census).
set -uo pipefail

REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

CLI="${CLI:-$HOME/llama.cpp/build-rocm/bin/llama-cli}"
PREFIX_BIN="${PREFIX_BIN:-$HOME/.cache/rdna-boosts/pre-fix-r506/llama-cli}"
MODEL="${MODEL:-/llm/models/Qwen3.6/35B-A3B/Q4_K_M/Qwen3.6-35B-A3B-UD-Q4_K_M.gguf}"
DEVICES="${DEVICES:-0}"
DEVICES_2="${DEVICES_2:-0,1}"
DEVICES_3="${DEVICES_3:-0,1,2}"
TOTAL_MIB="${TOTAL_MIB:-6000}"
SMALL_MIB="${SMALL_MIB:-576}"
TOTAL_3_MIB="${TOTAL_3_MIB:-12288}"
TOTAL_T_MIB="${TOTAL_T_MIB:-8192}"
ENV_MIB="${ENV_MIB:-4096}"
CTX="${CTX:-4096}"
NGEN="${NGEN:-24}"
EXTRA="${EXTRA:-}"
PROMPT="The capital of France is"
HEAT_PRIOR="${HEAT_PRIOR:-load}"

RUN_PREFIX=1
KEEP=0
for arg in "$@"; do
    case "$arg" in
        --no-prefix) RUN_PREFIX=0 ;;
        --keep)      KEEP=1 ;;
        -h|--help)   sed -n '2,/^set -uo/p' "$0" | sed 's/^# \{0,1\}//; /^set -uo/d'; exit 0 ;;
        *) echo "usage: $0 [--no-prefix] [--keep]" >&2; exit 2 ;;
    esac
done

[ -x "$CLI" ]   || { echo "ERROR: no llama-cli at $CLI" >&2; exit 2; }
[ -f "$MODEL" ] || { echo "ERROR: no model at $MODEL" >&2; exit 2; }
[ -x "$REPO_DIR/scripts/extract-generated.py" ] || { echo "ERROR: missing scripts/extract-generated.py" >&2; exit 2; }

WORK="$(mktemp -d "${TMPDIR:-/tmp}/gate-moe-cache-cli.XXXXXX")"
cleanup() { if [ "$KEEP" = "0" ]; then rm -rf "$WORK"; else echo "kept: $WORK"; fi; }
trap cleanup EXIT

FAILS=0
pass() { printf 'PASS  %s\n' "$*"; }
fail() { printf 'FAIL  %s\n' "$*"; FAILS=$((FAILS + 1)); }
info() { printf '      %s\n' "$*"; }
# note: the `ids-neg-bisect` and `control-neg` arms abort BY DESIGN, and bash reports a signal-terminated
# foreground child ("Aborted") on stderr.  That line is the expected result of those two arms; the grader
# reads the exit code and the assert, not the shell's notice.

# one llama-cli invocation.  $1 = arm name, $2 = HIP_VISIBLE_DEVICES, $3 = extra env (space separated K=V),
# the rest = extra args.  A text arm passes no -lv (the generated text is in the same stream).
run_arm() {
    local name="$1" hv="$2" envs="$3"; shift 3
    local log="$WORK/$name.log"
    # shellcheck disable=SC2086
    env $envs HIP_VISIBLE_DEVICES="$hv" MOE_EXPERT_HEATMAP="$HEAT_PRIOR" ROCBLAS_USE_HIPBLASLT=0 \
        HSA_DISABLE_COREDUMP_ON_EXCEPTION=1 \
        timeout "${TIMEOUT:-600}" "$CLI" -m "$MODEL" --cpu-moe --load-mode none --ctx-size "$CTX" \
        -p "$PROMPT" -n "$NGEN" --seed 42 --temp 0 --no-display-prompt --single-turn \
        ${EXTRA} "$@" >"$log" 2>&1
    local rc=$?
    printf '%s' "$rc" > "$WORK/$name.rc"
    printf '%s' "$log" > "$WORK/$name.path"
    return 0   # the caller grades rc; a non-zero here is data, not a script error
}

text_hash() { "$REPO_DIR/scripts/extract-generated.py" "$WORK/$1.log" 2>/dev/null; }
rc_of()     { cat "$WORK/$1.rc"; }

echo "gate-moe-cache-cli: CLI=$CLI"
echo "                     PREFIX_BIN=$PREFIX_BIN"
echo "                     MODEL=$(basename "$MODEL"), ctx=$CTX, total(1dev)=$TOTAL_MIB MiB"

# -----------------------------------------------------------------------------------------------------------
# section A: the parse-time notices (no model load: -h parses every argument before it prints usage)
# -----------------------------------------------------------------------------------------------------------
notices() {   # $1 = the env assignments, the rest = args; prints stderr of a parse-only run
    local envs="$1"; shift
    # shellcheck disable=SC2086
    env $envs HSA_DISABLE_COREDUMP_ON_EXCEPTION=1 timeout 120 "$CLI" "$@" -h 2>&1 >/dev/null
}

echo "--- A: parse-time notices (no model load)"
A_OUT="$(notices "" "--moe-cache-mib" "$TOTAL_MIB" "--moe-cache-cpu-share" "1.0")"
if printf '%s' "$A_OUT" | grep -q "^warn: --moe-cache-mib $TOTAL_MIB sizes this delivery's MoE expert cache"; then
    pass "A1 the total notice is printed at parse time (visible without -lv)"
else
    fail "A1 no total notice for --moe-cache-mib $TOTAL_MIB"; info "$(printf '%s' "$A_OUT" | head -2)"
fi
if printf '%s' "$A_OUT" | grep -q "GGML_OP_OFFLOAD_MIN_BATCH, currently 32 rows"; then
    pass "A2 the share notice names GGML_OP_OFFLOAD_MIN_BATCH and its default value (32)"
else
    fail "A2 the share notice does not name GGML_OP_OFFLOAD_MIN_BATCH with its value"
fi
A64_OUT="$(notices "GGML_OP_OFFLOAD_MIN_BATCH=64" "--moe-cache-cpu-share" "1.0")"
if printf '%s' "$A64_OUT" | grep -q "GGML_OP_OFFLOAD_MIN_BATCH, currently 64 rows"; then
    pass "A3 the share notice prints the CURRENT value, not a constant (env=64 reads 64)"
else
    fail "A3 the share notice does not follow GGML_OP_OFFLOAD_MIN_BATCH (env=64)"
fi
A0_OUT="$(notices "" "--moe-cache-cpu-share" "0")"
if printf '%s' "$A0_OUT" | grep -q "moe-cache-cpu-share"; then
    fail "A4 --moe-cache-cpu-share 0 must be silent (it is a no-op, not a request)"
else
    pass "A4 --moe-cache-cpu-share 0 prints nothing (no-op)"
fi
AB_OUT="$(notices "MOE_EXPERT_CACHE_MIB=$ENV_MIB" "--moe-cache-mib" "$TOTAL_MIB")"
if printf '%s' "$AB_OUT" | grep -q "MOE_EXPERT_CACHE_MIB=$ENV_MIB is set and WINS over --moe-cache-mib"; then
    pass "A5 the precedence notice says the environment wins"
else
    fail "A5 no precedence notice for an explicit MOE_EXPERT_CACHE_MIB over --moe-cache-mib"
fi
# an unparseable MOE_EXPERT_CACHE_MIB_TOTAL is reported by the BACKEND on first use (not at arg parsing), so
# it is graded in section E (E4) on a real run, where its buffered notice is flushed (issue #332).

# -----------------------------------------------------------------------------------------------------------
# section B: the 1-device arms
# -----------------------------------------------------------------------------------------------------------
echo "--- B: 1-device arms (HIP_VISIBLE_DEVICES=$DEVICES)"

run_arm B-default "$DEVICES" ""
run_arm B-default-census "$DEVICES" "" -lv 4
if [ "$(rc_of B-default)" != "0" ]; then
    fail "B0 'default' did not run (exit $(rc_of B-default)); see $WORK/B-default.log"
else
    T0="$(text_hash B-default)"
    pass "B0 default runs: ${T0:-<no text>}"
fi
if grep -qE "device [0-9]+: tables=[1-9][0-9]* " "$WORK/B-default-census.log"; then
    pass "B1 default census shows the arena running (tables>0)"
    info "$(grep -oE "device [0-9]+: tables=.*\(budget [0-9]+ MiB/device\)" "$WORK/B-default-census.log" | head -1)"
else
    echo "SKIP: the build prints no MoE cache census (pre-change build?) -- $WORK/B-default-census.log" >&2
    exit 3
fi

# mib: the translation
run_arm B-mib-census "$DEVICES" "" --moe-cache-mib "$TOTAL_MIB" -lv 4
run_arm B-mib "$DEVICES" "" --moe-cache-mib "$TOTAL_MIB"
if ! grep -q "MOE_EXPERT_CACHE_MIB_TOTAL: $TOTAL_MIB MiB total -> $TOTAL_MIB MiB on 1 device(s)" \
        "$WORK/B-mib-census.log"; then
    fail "B2 the translation line is missing: '$TOTAL_MIB MiB total -> $TOTAL_MIB MiB on 1 device(s)'"
    info "$(grep -o "MOE_EXPERT_CACHE_MIB_TOTAL:.*" "$WORK/B-mib-census.log" | head -1)"
else
    pass "B2 the translation line shows the total divided onto the device(s)"
fi
if grep -qE "device [0-9]+: tables=[1-9][0-9]* .*\(budget $TOTAL_MIB MiB/device\)" "$WORK/B-mib-census.log"; then
    pass "B3 the arena took the translated share ($TOTAL_MIB MiB/device) and is ON (tables>0)"
else
    fail "B3 the census budget is not the translated share ($TOTAL_MIB MiB/device)"; \
        info "$(grep -oE "device [0-9]+: tables=.*\(budget [0-9]+ MiB/device\)" "$WORK/B-mib-census.log" | head -1)"
fi
if [ "$(text_hash B-mib)" = "${T0:-x}" ]; then
    pass "B4 --moe-cache-mib $TOTAL_MIB reads the default text"
else
    fail "B4 --moe-cache-mib $TOTAL_MIB moved the text ($(text_hash B-mib) vs ${T0:-x})"
fi

# mib-env: the option's own env spelling
run_arm B-mibenv-census "$DEVICES" "LLAMA_ARG_MOE_CACHE_MIB=$TOTAL_MIB" -lv 4
run_arm B-mibenv "$DEVICES" "LLAMA_ARG_MOE_CACHE_MIB=$TOTAL_MIB"
if grep -q "MOE_EXPERT_CACHE_MIB_TOTAL: $TOTAL_MIB MiB total -> $TOTAL_MIB MiB on 1 device(s)" \
        "$WORK/B-mibenv-census.log"; then
    pass "B5 LLAMA_ARG_MOE_CACHE_MIB translates like the flag"
else
    fail "B5 the env spelling did not reach the translation"
fi
if [ "$(text_hash B-mibenv)" = "${T0:-x}" ]; then
    pass "B6 the env spelling reads the default text"
else
    fail "B6 the env spelling moved the text"
fi

# small budgets (issue #640): below the old 2048 MiB/device floor, still supported
run_arm B-small-census "$DEVICES" "" --moe-cache-mib "$SMALL_MIB" -lv 4
run_arm B-small "$DEVICES" "" --moe-cache-mib "$SMALL_MIB"
if [ "$(rc_of B-small-census)" = "0" ]         && grep -q "MOE_EXPERT_CACHE_MIB_TOTAL: $SMALL_MIB MiB total -> $SMALL_MIB MiB on 1 device(s)" \
            "$WORK/B-small-census.log" \
        && grep -qE "device [0-9]+: tables=[1-9][0-9]* .*\(budget $SMALL_MIB MiB/device\)" \
            "$WORK/B-small-census.log"; then
    pass "B6a --moe-cache-mib $SMALL_MIB (sub-2048) runs with the arena ON at $SMALL_MIB MiB/device"
else
    fail "B6a --moe-cache-mib $SMALL_MIB did not run/resolve at the small budget (exit $(rc_of B-small-census))"
    info "$(grep -o "MOE_EXPERT_CACHE_MIB_TOTAL:.*\|device [0-9]*: tables=.*" "$WORK/B-small-census.log" | tail -2)"
fi
if [ "$(text_hash B-small)" = "${T0:-x}" ]; then
    pass "B6b --moe-cache-mib $SMALL_MIB reads the default text"
else
    fail "B6b --moe-cache-mib $SMALL_MIB moved the text ($(text_hash B-small) vs ${T0:-x})"
fi
run_arm B-smallenv-census "$DEVICES" "MOE_EXPERT_CACHE_MIB=$SMALL_MIB" -lv 4
run_arm B-smallenv "$DEVICES" "MOE_EXPERT_CACHE_MIB=$SMALL_MIB"
if [ "$(rc_of B-smallenv-census)" = "0" ] \
        && grep -qE "device [0-9]+: tables=[1-9][0-9]* .*\(budget $SMALL_MIB MiB/device\)" \
            "$WORK/B-smallenv-census.log"; then
    pass "B6c MOE_EXPERT_CACHE_MIB=$SMALL_MIB (sub-2048) runs with the arena ON"
else
    fail "B6c MOE_EXPERT_CACHE_MIB=$SMALL_MIB did not run/resolve"
fi
if [ "$(text_hash B-smallenv)" = "${T0:-x}" ]; then
    pass "B6d MOE_EXPERT_CACHE_MIB=$SMALL_MIB reads the default text"
else
    fail "B6d MOE_EXPERT_CACHE_MIB=$SMALL_MIB moved the text"
fi
run_arm B-tinyrefuse "$DEVICES" "" --moe-cache-mib 63
if [ "$(rc_of B-tinyrefuse)" != "0" ] && grep -q "below the 64 MiB/device" "$WORK/B-tinyrefuse.log"; then
    pass "B6e a budget below the 64 MiB/device technical minimum is refused with the floor named"
else
    fail "B6e --moe-cache-mib 63 was not refused at the 64 MiB/device floor (exit $(rc_of B-tinyrefuse))"
fi

# mib0: 0 disables
run_arm B-mib0 "$DEVICES" "" --moe-cache-mib 0
if [ "$(rc_of B-mib0)" = "0" ] && ! grep -q "device [0-9]\+: tables=" "$WORK/B-mib0.log"; then
    pass "B7 --moe-cache-mib 0 disables the cache (no arena census, no abort)"
else
    fail "B7 --moe-cache-mib 0 did not disable the cache cleanly (exit $(rc_of B-mib0))"
fi
if [ "$(text_hash B-mib0)" = "${T0:-x}" ]; then
    pass "B8 the cache-off arm reads the default text"
else
    fail "B8 --moe-cache-mib 0 moved the text"
fi

# mib-both: the environment wins
run_arm B-both-census "$DEVICES" "MOE_EXPERT_CACHE_MIB=$ENV_MIB" --moe-cache-mib "$TOTAL_MIB" -lv 4
run_arm B-both "$DEVICES" "MOE_EXPERT_CACHE_MIB=$ENV_MIB" --moe-cache-mib "$TOTAL_MIB"
if grep -qE "device [0-9]+: tables=[1-9][0-9]* .*\(budget $ENV_MIB MiB/device\)" "$WORK/B-both-census.log" \
        && ! grep -q "MOE_EXPERT_CACHE_MIB_TOTAL: $TOTAL_MIB MiB total ->" "$WORK/B-both-census.log"; then
    pass "B9 an explicit MOE_EXPERT_CACHE_MIB wins over the command line (budget $ENV_MIB, no translation)"
else
    fail "B9 the explicit per-device budget did not win"; \
        info "$(grep -oE "device [0-9]+: tables=.*\)|MOE_EXPERT_CACHE_MIB_TOTAL:.*" "$WORK/B-both-census.log" | head -2)"
fi
if [ "$(text_hash B-both)" = "${T0:-x}" ]; then
    pass "B10 the precedence arm reads the default text"
else
    fail "B10 the precedence arm moved the text"
fi

# share: accepted and ignored
run_arm B-share0 "$DEVICES" "" --moe-cache-cpu-share 0
run_arm B-share1 "$DEVICES" "" --moe-cache-cpu-share 1.0
if [ "$(text_hash B-share0)" = "${T0:-x}" ] && [ "$(text_hash B-share1)" = "${T0:-x}" ]; then
    pass "B11 --moe-cache-cpu-share 0 and 1.0 both read the default text (accepted and ignored)"
else
    fail "B11 a --moe-cache-cpu-share arm moved the text"
fi

# nkvo: issue #655 -- --no-kv-offload with --moe-cache-mib > 0 must not abort.  The delivery arena serves
# the cache (upstream llama_moe_cache is dormant); the scheduler split fix is covered by test-sched-nosplit.
run_arm B-nkvo-census "$DEVICES" "" --moe-cache-mib "$TOTAL_MIB" --no-kv-offload -lv 4
run_arm B-nkvo "$DEVICES" "" --moe-cache-mib "$TOTAL_MIB" --no-kv-offload
if [ "$(rc_of B-nkvo-census)" = "0" ] \
        && grep -q "MOE_EXPERT_CACHE_MIB_TOTAL: $TOTAL_MIB MiB total -> $TOTAL_MIB MiB on 1 device(s)" \
            "$WORK/B-nkvo-census.log" \
        && grep -qE "device [0-9]+: tables=[1-9][0-9]* .*\(budget $TOTAL_MIB MiB/device\)" \
            "$WORK/B-nkvo-census.log" \
        && ! grep -q "GGML_ASSERT\|GGML_ABORT\|selected in the same split" "$WORK/B-nkvo-census.log"; then
    pass "B12 --moe-cache-mib with --no-kv-offload runs, translates and keeps the arena ON (issue #655)"
else
    fail "B12 --moe-cache-mib with --no-kv-offload failed or disabled the arena (exit $(rc_of B-nkvo-census))"
    info "$(grep -o "MOE_EXPERT_CACHE_MIB_TOTAL:.*\|device [0-9]*: tables=.*\|GGML_ASSERT\|GGML_ABORT" "$WORK/B-nkvo-census.log" | tail -3)"
fi
if [ "$(rc_of B-nkvo)" = "0" ] && [ -n "$(text_hash B-nkvo)" ]; then
    pass "B13 the --no-kv-offload command shape exits 0 and generates text"
else
    fail "B13 the --no-kv-offload command shape failed (exit $(rc_of B-nkvo))"
fi

# -----------------------------------------------------------------------------------------------------------
# section C: the division on a split (3 devices, -sm layer) -- the proportional shares
# -----------------------------------------------------------------------------------------------------------
echo "--- C: 3-device -sm layer arm (HIP_VISIBLE_DEVICES=$DEVICES_3)"
run_arm C-default "$DEVICES_3" "" -sm layer
run_arm C-mib-census "$DEVICES_3" "" -sm layer --moe-cache-mib "$TOTAL_3_MIB" -lv 4
run_arm C-mib "$DEVICES_3" "" -sm layer --moe-cache-mib "$TOTAL_3_MIB"

CLINE="$(grep -o "MOE_EXPERT_CACHE_MIB_TOTAL: $TOTAL_3_MIB MiB total -> [0-9 /]* MiB on 3 device(s)" \
            "$WORK/C-mib-census.log" | head -1)"
if [ -n "$CLINE" ]; then
    pass "C1 the total is divided onto 3 devices: ${CLINE#*total -> }"
    # the shares must sum to the total (floor division loses < 1 MiB per device) and clear the floor
    SHARES="$(printf '%s' "$CLINE" | sed 's/.*total -> //; s/ MiB on.*//; s| / |\n|g')"
    SUM=0; MIN=0
    while read -r s; do [ -z "$s" ] && continue; SUM=$((SUM + s)); [ "$s" -lt "$MIN" ] || MIN="$s"; done <<< "$SHARES"
    if [ "$SUM" -le "$TOTAL_3_MIB" ] && [ "$SUM" -ge $((TOTAL_3_MIB - 3)) ]; then
        pass "C2 the shares sum to the total ($SUM of $TOTAL_3_MIB, floor division)"
    else
        fail "C2 the shares do not sum to the total ($SUM vs $TOTAL_3_MIB)"
    fi
    if [ "$MIN" -ge 2048 ]; then
        pass "C3 every share clears the 2048 MiB/device floor (smallest $MIN MiB)"
    else
        fail "C3 a share is below the floor ($MIN MiB)"
    fi
    # the census must agree with the translation, device by device
    IDX=0; CENSUS_OK=1
    while read -r s; do
        [ -z "$s" ] && continue
        grep -qE "device $IDX: tables=[1-9][0-9]* .*\(budget $s MiB/device\)" "$WORK/C-mib-census.log" || CENSUS_OK=0
        IDX=$((IDX + 1))
    done <<< "$SHARES"
    if [ "$CENSUS_OK" = "1" ] && [ "$IDX" -ge 2 ]; then
        pass "C4 each device's census budget is the share the translation printed"
    else
        fail "C4 the census disagrees with the translation"; \
            info "$(grep -oE "device [0-9]+: tables=.*\(budget [0-9]+ MiB/device\)" "$WORK/C-mib-census.log" | head -3)"
    fi
else
    fail "C1 no 3-device translation line"; info "$(grep -o "MOE_EXPERT_CACHE_MIB_TOTAL:.*" "$WORK/C-mib-census.log" | head -1)"
fi
if [ -n "$(text_hash C-default)" ] && [ "$(text_hash C-mib)" = "$(text_hash C-default)" ]; then
    pass "C5 the 3-device arm reads the same text as the same shape without the option"
else
    fail "C5 the 3-device arm moved the text ($(text_hash C-mib) vs $(text_hash C-default))"
fi

# -----------------------------------------------------------------------------------------------------------
# section D: the tensor split (2 devices) -- the weighting source on a Meta device
# -----------------------------------------------------------------------------------------------------------
echo "--- D: 2-device -sm tensor arm (HIP_VISIBLE_DEVICES=$DEVICES_2)"
run_arm D-default "$DEVICES_2" "" -sm tensor
run_arm D-mib-census "$DEVICES_2" "" -sm tensor --moe-cache-mib "$TOTAL_T_MIB" -lv 4
run_arm D-mib "$DEVICES_2" "" -sm tensor --moe-cache-mib "$TOTAL_T_MIB"
if grep -q "MOE_EXPERT_CACHE_MIB_TOTAL: $TOTAL_T_MIB MiB total -> [0-9]\+ / [0-9]\+ MiB on 2 device(s)" \
        "$WORK/D-mib-census.log"; then
    pass "D1 the division runs on a tensor split (the map is per real device there too)"
    info "$(grep -o "MOE_EXPERT_CACHE_MIB_TOTAL:.*" "$WORK/D-mib-census.log" | head -1)"
else
    fail "D1 no 2-device translation line on -sm tensor"; \
        info "$(grep -o "MOE_EXPERT_CACHE_MIB_TOTAL:.*" "$WORK/D-mib-census.log" | head -1)"
fi
if grep -qE "device [01]: tables=[1-9][0-9]* " "$WORK/D-mib-census.log"; then
    pass "D2 the arena is ON on the tensor split (tables>0)"
else
    fail "D2 no device shows tables>0 on the tensor split"
fi
if [ -n "$(text_hash D-default)" ] && [ "$(text_hash D-mib)" = "$(text_hash D-default)" ]; then
    pass "D3 the tensor arm reads the same text as the same shape without the option"
else
    fail "D3 the tensor arm moved the text ($(text_hash D-mib) vs $(text_hash D-default))"
fi

# -----------------------------------------------------------------------------------------------------------
# section E: the tolerant readback (the ids < 0 skip) and its bisect arm
# -----------------------------------------------------------------------------------------------------------
echo "--- E: the negative-id readback arms (1 device)"
run_arm E-inj "$DEVICES" "MOE_EXPERT_CACHE_MIB=0 GGML_SCHED_IDS_NEGATIVE_INJECT=4"
run_arm E-inj-census "$DEVICES" "MOE_EXPERT_CACHE_MIB=0 GGML_SCHED_IDS_NEGATIVE_INJECT=4" -lv 4
if grep -q "negative routing ids skipped" "$WORK/E-inj-census.log"; then
    pass "E1 the readback skips negative ids and counts them"
    info "$(grep -m1 -o "negative routing ids skipped:.*so far" "$WORK/E-inj-census.log")"
else
    fail "E1 no 'negative routing ids skipped' census line with the injector on"
fi
if [ "$(text_hash E-inj)" = "${T0:-x}" ]; then
    pass "E2 skipping negative ids is answer-neutral (the default text)"
else
    fail "E2 the injector moved the text ($(text_hash E-inj) vs ${T0:-x})"
fi
run_arm E-bisect "$DEVICES" "MOE_EXPERT_CACHE_MIB=0 GGML_SCHED_IDS_NEGATIVE=0 GGML_SCHED_IDS_NEGATIVE_INJECT=1"
if [ "$(rc_of E-bisect)" != "0" ] && grep -q "GGML_ASSERT(id >= 0 && id < n_expert) failed" "$WORK/E-bisect.log"; then
    pass "E3 GGML_SCHED_IDS_NEGATIVE=0 restores the assert, and the injector reaches it (the non-vacuity control)"
else
    fail "E3 the bisect arm did not abort on the injected id (exit $(rc_of E-bisect))"
fi
# the backend's own notice for an unparseable total (parse-only cannot see it: it is emitted on first use)
run_arm E-autototal "$DEVICES" "MOE_EXPERT_CACHE_MIB_TOTAL=auto_" -lv 4
if grep -q "is not a size in MiB" "$WORK/E-autototal.log"; then
    pass "E4 a non-numeric total is reported and reads as 0 (the MOE_EXPERT_CACHE_MIB=auto trap)"
else
    fail "E4 an unparseable MOE_EXPERT_CACHE_MIB_TOTAL was not reported"
fi

# -----------------------------------------------------------------------------------------------------------
# section F: the pre-fix negative control (the reporter's shape)
# -----------------------------------------------------------------------------------------------------------
echo "--- F: the pre-fix negative control"
if [ "$RUN_PREFIX" = "0" ]; then
    info "F0 skipped by --no-prefix: this gate has NOT been given its negative control"
else
    if [ ! -x "$PREFIX_BIN" ]; then
        echo "SKIP: no PRE-FIX llama-cli at $PREFIX_BIN (the control-neg arm cannot run; a missing control is" >&2
        echo "      never a vacuous PASS.  Point PREFIX_BIN at the pre-r507 build's bin/llama-cli.)" >&2
        exit 3
    fi
    env MOE_EXPERT_CACHE_MIB=0 HSA_DISABLE_COREDUMP_ON_EXCEPTION=1 HIP_VISIBLE_DEVICES="$DEVICES" \
        timeout "${TIMEOUT:-600}" "$PREFIX_BIN" -m "$MODEL" --cpu-moe --load-mode none --ctx-size "$CTX" \
        -p "$PROMPT" -n 8 --seed 42 --temp 0 --no-display-prompt --single-turn \
        --moe-cache-mib 1024 --moe-cache-cpu-share 1.0 >"$WORK/F-control.log" 2>&1
    FRC=$?
    if [ "$FRC" != "0" ] && grep -q "GGML_ASSERT(id >= 0 && id < n_expert) failed" "$WORK/F-control.log"; then
        pass "F0 the pre-fix build FAILS on the reporter's shape (exit $FRC, the readback assert)"
    else
        fail "F0 the pre-fix build did NOT fail (exit $FRC); the control is not reproducing, so this gate proves nothing"
        info "$(grep -m1 "GGML_ASSERT\|abort" "$WORK/F-control.log")"
    fi
    # and the SAME shape on the build under test must now run (the engine is dormant, no CPU arm is built)
    run_arm F-fixed "$DEVICES" "MOE_EXPERT_CACHE_MIB=0" --moe-cache-mib 1024 --moe-cache-cpu-share 1.0
    if [ "$(rc_of F-fixed)" = "0" ] && [ "$(text_hash F-fixed)" = "${T0:-x}" ]; then
        pass "F1 the same shape on the build under test runs and reads the default text"
    else
        fail "F1 the reporter's shape still fails on the build under test (exit $(rc_of F-fixed))"
    fi
fi

# -----------------------------------------------------------------------------------------------------------
# section G: the tight-VRAM no-slab fallback (issue #640)
#   A forced slab decline (GGML_CUDA_SLAB_MIN_ARENA_MIB=999999) is the deterministic stand-in for a card
#   with too little free VRAM for the slab.  AUTO keeps streaming (#136); an EXPLICIT small budget takes
#   the plain raw-arena path and keeps its bounded cache.
# -----------------------------------------------------------------------------------------------------------
echo "--- G: slab-decline fallbacks"
run_arm G-auto-env "$DEVICES" "GGML_CUDA_SLAB_MIN_ARENA_MIB=999999"
if [ "$(rc_of G-auto-env)" = "0" ] \
        && grep -q "disabling the MoE expert cache and STREAMING" "$WORK/G-auto-env.log" \
        && ! grep -q "device [0-9]\+: tables=" "$WORK/G-auto-env.log" \
        && ! grep -q "falling back to the plain" "$WORK/G-auto-env.log"; then
    pass "G1 an AUTO budget keeps the streaming fallback on a slab decline (no raw arena)"
else
    fail "G1 the AUTO slab-decline fallback changed (exit $(rc_of G-auto-env))"
fi
if [ "$(text_hash G-auto-env)" = "${T0:-x}" ]; then
    pass "G2 the streaming fallback reads the default text"
else
    fail "G2 the streaming fallback moved the text"
fi
run_arm G-small-census "$DEVICES" "GGML_CUDA_SLAB_MIN_ARENA_MIB=999999" --moe-cache-mib "$SMALL_MIB" -lv 4
run_arm G-small "$DEVICES" "GGML_CUDA_SLAB_MIN_ARENA_MIB=999999" --moe-cache-mib "$SMALL_MIB"
if [ "$(rc_of G-small-census)" = "0" ] \
        && grep -q "falling back to the plain" "$WORK/G-small-census.log" \
        && grep -qE "device [0-9]+: tables=[1-9][0-9]* .*\(budget $SMALL_MIB MiB/device\)" \
            "$WORK/G-small-census.log" \
        && ! grep -q "disabling the MoE expert cache and STREAMING" "$WORK/G-small-census.log"; then
    pass "G3 an explicit small budget falls back to the plain no-slab path with its cache ON"
else
    fail "G3 the explicit-small-budget slab-decline fallback did not keep the cache (exit $(rc_of G-small-census))"
    info "$(grep -oE "falling back|disabling the MoE|device [0-9]+: tables=.*" "$WORK/G-small-census.log" | tail -3)"
fi
if [ "$(text_hash G-small)" = "${T0:-x}" ]; then
    pass "G4 the plain-path small fallback reads the default text"
else
    fail "G4 the plain-path small fallback moved the text"
fi
run_arm G-smallenv-census "$DEVICES" "GGML_CUDA_SLAB_MIN_ARENA_MIB=999999 MOE_EXPERT_CACHE_MIB=$SMALL_MIB" -lv 4
if [ "$(rc_of G-smallenv-census)" = "0" ] \
        && grep -q "falling back to the plain" "$WORK/G-smallenv-census.log" \
        && grep -qE "device [0-9]+: tables=[1-9][0-9]* .*\(budget $SMALL_MIB MiB/device\)" \
            "$WORK/G-smallenv-census.log"; then
    pass "G5 the explicit per-device small env budget takes the same plain fallback"
else
    fail "G5 the explicit per-device small env budget did not take the plain fallback"
fi
# Issue #663: a slab that cannot be CREATED at all (reserve + two chunks exceed free VRAM) with the AUTO
# budget must take the plain no-slab arena instead of disabling the cache.  A huge headroom forces only the
# slab's own fit (the preflight does not read headroom), so the cache stays enabled until slab creation.
run_arm G-autofit-census "$DEVICES" "GGML_CUDA_SLAB_HEADROOM_MIB=999999" -lv 4
run_arm G-autofit "$DEVICES" "GGML_CUDA_SLAB_HEADROOM_MIB=999999"
if [ "$(rc_of G-autofit-census)" = "0" ] \
        && grep -q "falling back to the plain" "$WORK/G-autofit-census.log" \
        && grep -q "automatic raw expert-cache arena" "$WORK/G-autofit-census.log" \
        && grep -qE "device [0-9]+: tables=[1-9][0-9]* " "$WORK/G-autofit-census.log" \
        && ! grep -q "disabling the MoE expert cache and STREAMING" "$WORK/G-autofit-census.log"; then
    pass "G6 an AUTO budget falls back to the plain no-slab arena when the slab cannot be created"
else
    fail "G6 the AUTO slab-creation shortfall did not fall back to the plain arena (exit $(rc_of G-autofit-census))"
    info "$(grep -oE "falling back|disabling the MoE|device [0-9]+: tables=.*" "$WORK/G-autofit-census.log" | tail -3)"
fi
if [ "$(text_hash G-autofit)" = "${T0:-x}" ]; then
    pass "G7 the AUTO plain-path fallback reads the default text"
else
    fail "G7 the AUTO plain-path fallback moved the text"
fi

echo
if [ "$FAILS" = "0" ]; then
    echo "PASS  gate-moe-cache-cli: all criteria met ($CLI)"
    exit 0
fi
echo "FAIL  gate-moe-cache-cli: $FAILS criteria failed (logs: $WORK)"
exit 1
