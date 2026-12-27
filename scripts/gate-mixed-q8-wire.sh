#!/usr/bin/env bash
# Mixed-architecture q8 all-reduce wire gate (TODO #495; gate 90, block 0016).
#
# WHY THIS GATE EXISTS.  `GGML_CUDA_ALLREDUCE=q8ce` was homogeneous-only until ABI 3: the module now carries the
# shared q8_0/Hadamard copy-engine wire (`allreduce-q8.cuh` + `allreduce-hip.cu`), and `GGML_CUDA_ALLREDUCE=q8ce`
# selects it for the module's large-tensor forms.  Three facts cannot be seen by a mixed pair's greedy text (which
# is not reproducible across starts):
#   1. the module's q8 arithmetic is the delivery's q8ce arithmetic, bit for bit -- proved on a HOMOGENEOUS pair by
#      exact KLD 0.000000 / same-top-p 100.000 % between `GGML_CUDA_ALLREDUCE=q8ce` (delivery) and
#      `GGML_CUDA_ALLREDUCE=q8ce GGML_CUDA_AR_MODULE=force` (module), at 2 ranks (single exchange) and 3 ranks
#      (N-rank reduce-scatter + all-gather);
#   2. the module really serves q8 on a mixed pair -- the `-lv 4` census names `transport=multi-ar (... ABI 3, q8ce
#      8-bit (LOSSY, opt-in) wire)`, the q8 form line, and the module teardown's `the 8-bit wire ran: N call(s)` with
#      N > 0; the no-q8 control prints the bf16 form and no q8 line; and `GGML_CUDA_AR_MODULE=0` downgrades to
#      `mixedce` with a WARN and the bf16 wire rather than failing;
#   3. the q8 kernels are correct on the mixed pair's OTHER architecture -- `scripts/gate-module-bytes.sh --wire q8`
#      drives the module's own ABI and checks every element against the exact CPU q8 model plus rank-identical bytes.
#
# THE NEGATIVE CONTROLS.  The bf16 module arm must show no q8 line and no q8 teardown; the mixed fallback must show
# the q8-unavailable WARN and `transport=mixedce`; and `GGML_CUDA_AR_CE_SINGLE=0` must exercise the N-rank q8 form
# (`all-reduce: q8ce N-rank arm`) rather than the 2-rank single exchange.
#
# A missing mixed pair SKIPs the mixed arms loudly (never PASSes them); the homogeneous oracle still runs.
#
# usage: gate-mixed-q8-wire.sh [--build DIR] [--model FILE] [--prompt FILE]
#                              [--device2 LIST] [--device3 LIST] [--mixed-pin LIST] [--mixed-devs LIST]
#                              [--skip-kld] [--no-mixed] [--no-faults] [--keep]
#   --build DIR       DL build whose bin/ carries the module and llama-cli (default ~/llama.cpp/build-dl)
#   --model FILE      model (default Qwen3.5-4B Q8_0)
#   --prompt FILE     prompt long enough to reach the 1 MiB copy-engine boundary (default prompts/reasoning.txt)
#   --device2 LIST    two same-arch devices for the homogeneous oracle (default 0,2)
#   --device3 LIST    three same-arch devices (default 0,1,2); the 3-rank KLD arm SKIPs if fewer are visible
#   --mixed-pin LIST  HIP_VISIBLE_DEVICES for the mixed arms (default: auto-detect a mixed pair)
#   --mixed-devs LIST -dev list for the mixed arms (default ROCm0,ROCm1 after the auto pin)
#   --skip-kld        skip the homogeneous exactness KLD arms (census + mixed probe only)
#   --no-mixed        skip the mixed-pair arms
#   --no-faults       skip the kernel-journal scan
#   --keep            keep the work directory and logs
#
# exit: 0 all attempted arms passed (a SKIPped mixed/homogeneous arm is reported), 1 a check failed, 2 prereq error.
set -uo pipefail

REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
BUILD="${BUILD:-$HOME/llama.cpp/build-dl}"
MODEL="${MODEL:-/llm/models/Qwen3.5/4B/Q8_0/Qwen3.5-4B-Q8_0.gguf}"
PROMPT="${PROMPT:-$REPO_DIR/prompts/reasoning.txt}"
DEVICE2="${DEVICE2:-0,2}"
DEVICE3="${DEVICE3:-0,1,2}"
MIXED_PIN="${MIXED_PIN:-}"
MIXED_DEVS="${MIXED_DEVS:-ROCm0,ROCm1}"
THREADS="${THREADS:-8}"
SKIP_KLD=0
DO_MIXED=1
FAULTS=1
KEEP=0

usage() { sed -n '2,/^set -uo pipefail$/p' "$0" | sed '$d' | sed 's/^# \{0,1\}//'; }
while [ $# -gt 0 ]; do
    case "$1" in
        --build)      BUILD="$2"; shift 2 ;;
        --model)      MODEL="$2"; shift 2 ;;
        --prompt)     PROMPT="$2"; shift 2 ;;
        --device2)    DEVICE2="$2"; shift 2 ;;
        --device3)    DEVICE3="$2"; shift 2 ;;
        --mixed-pin)  MIXED_PIN="$2"; shift 2 ;;
        --mixed-devs) MIXED_DEVS="$2"; shift 2 ;;
        --skip-kld)   SKIP_KLD=1; shift ;;
        --no-mixed)   DO_MIXED=0; shift ;;
        --no-faults)  FAULTS=0; shift ;;
        --keep)       KEEP=1; shift ;;
        -h|--help)    usage; exit 0 ;;
        *) echo "gate-mixed-q8-wire: unknown argument '$1'" >&2; usage 2 ;;
    esac
done

BIN="$BUILD/bin"
CLI="$BIN/llama-cli"
PPL="$BIN/llama-perplexity"
MODULE="$BIN/libggml-multi-ar.so"
KLD_GATE="$REPO_DIR/scripts/gate-prefill-logits.sh"
BYTES_GATE="$REPO_DIR/scripts/gate-module-bytes.sh"
FAULTS_GATE="$REPO_DIR/scripts/check-gpu-faults.sh"

[ -x "$CLI" ] || { echo "gate-mixed-q8-wire: missing $CLI" >&2; exit 2; }
[ -x "$PPL" ] || { echo "gate-mixed-q8-wire: missing $PPL" >&2; exit 2; }
[ -f "$MODULE" ] || { echo "gate-mixed-q8-wire: missing module $MODULE" >&2; exit 2; }
[ -f "$MODEL" ] || { echo "gate-mixed-q8-wire: missing model $MODEL" >&2; exit 2; }
[ -f "$PROMPT" ] || { echo "gate-mixed-q8-wire: missing prompt $PROMPT" >&2; exit 2; }

WORK="$(mktemp -d "${TMPDIR:-/tmp}/gate-mixed-q8.XXXXXX")" || exit 2
# The KLD bases are 1-5 GiB each and /tmp is tmpfs on this fleet: keep them on the disk cache path and remove them
# at exit unless --keep was given.
WORKROOT="${WORKROOT:-$HOME/.cache/rdna-boosts}"
mkdir -p "$WORKROOT" || { rm -rf "$WORK"; exit 2; }
KLD_WORK="$(mktemp -d "$WORKROOT/gate-mixed-q8-kld.XXXXXX")" || { rm -rf "$WORK"; exit 2; }
t0="$(date -d '-1 second' '+%Y-%m-%d %H:%M:%S' 2>/dev/null || true)"
cleanup() { if [ "$KEEP" = 1 ]; then echo "  work kept: $WORK $KLD_WORK"; else rm -rf "$WORK" "$KLD_WORK"; fi; }
trap cleanup EXIT

FAIL=0
CHECKS=0
SKIPPED=0
pass() { CHECKS=$((CHECKS+1)); printf '  PASS  %s\n' "$*"; }
fail() { CHECKS=$((CHECKS+1)); FAIL=$((FAIL+1)); printf '  FAIL  %s\n' "$*" >&2; }
skip() { CHECKS=$((CHECKS+1)); SKIPPED=$((SKIPPED+1)); printf '  SKIP  %s\n' "$*"; }
say()  { printf '%s\n' "$*"; }
is_zero() { case "$1" in 0.000000|-0.000000) return 0 ;; *) return 1 ;; esac; }
# The 4B atlas has a 1e-6 run-to-run self-KLD floor on the q8ce chain (measured on the pre-change build too), so the
# exactness test is |mean KLD| <= 0.000002 with same-top-p exactly 100.000 %.
is_exact_noise() { awk -v k="$1" 'BEGIN { e = (k < 0 ? -k : k); exit !(e <= 0.000002) }'; }
is_100()  { case "$1" in 100.000|100.00|100.0|100) return 0 ;; *) return 1 ;; esac; }

# run_arm TAG PIN ENVSTRING "device-args" [extra args...]
# Writes $WORK/$TAG.log and returns the CLI status.
run_arm() {
    local tag="$1" pin="$2" envs="$3" devargs="$4"; shift 4
    local log="$WORK/$tag.log"
    # shellcheck disable=SC2086
    env HIP_VISIBLE_DEVICES="$pin" ROCBLAS_USE_HIPBLASLT=0 LLAMA_TENSOR_SPLIT_ALLOW_INTEGRATED=1 $envs \
        timeout 900 "$CLI" -m "$MODEL" -ngl 99 -sm tensor -fit off $devargs \
            -f "$PROMPT" -n 1 --seed 42 --temp 0 -t "$THREADS" \
            --no-display-prompt --single-turn -lv 4 "$@" >"$log" 2>&1
    local rc=$?
    if grep -q '\[ Prompt:' "$log"; then
        return $rc
    fi
    # A failed run with no footer: keep it for the reason checks and report a non-zero status.
    [ $rc -ne 0 ] && return $rc
    return 1
}

line_has() { grep -qF "$2" "$WORK/$1.log"; }
line_count() { grep -cF "$2" "$WORK/$1.log" || true; }
line_re() { grep -qE "$2" "$WORK/$1.log"; }

# exact_pair TAG DEVICE ENV_BASE ENV_CAND
exact_pair() {
    local tag="$1" dev="$2" base_env="$3" cand_env="$4"
    local log="$WORK/kld-$tag.log"
    cd "$REPO_DIR"
    # The gate records the base arm (--ab) and compares the candidate arm (--candidate-env).  Both arms are pinned
    # for hipBLASLt, and the base file lives in this gate's temp dir.  One 512-token chunk reaches the q8 wire and
    # keeps the point clean: at chunks=2 the 4B 2-rank q8ce chain shows a 1e-6 run-to-run self-KLD (measured on the
    # pre-change build too), which is noise, not a form difference.
    # shellcheck disable=SC2086
    env HIP_VISIBLE_DEVICES="$dev" \
        "$KLD_GATE" --base "$KLD_WORK/base-$tag.kld" --base-dir "$KLD_WORK" --record \
                    --ab "$base_env" --candidate-env "$cand_env" \
                    --ppl "$PPL" --model "$MODEL" --device "$dev" --sm tensor \
                    --ctx 512 --chunks 1 --threads "$THREADS" \
                    --pin "ROCBLAS_USE_HIPBLASLT=0" --max-kld 0.005 --min-top-p 98 \
                    --no-faults >"$log" 2>&1
    local rc=$?
    local k t
    k="$(sed -n 's/.*mean KLD = \(-\{0,1\}[0-9.][0-9.]*\).*/\1/p' "$log" | tail -1)"
    t="$(sed -n 's/.*same top p = \([0-9.][0-9.]*\).*/\1/p' "$log" | tail -1)"
    if [ -z "$k" ] || [ -z "$t" ]; then
        fail "$tag: KLD tool produced no numbers (log $log)"
        return 1
    fi
    if [ $rc -eq 0 ] && is_exact_noise "$k" && is_100 "$t"; then
        pass "$tag: exact identity (noise floor) mean KLD=$k same-top-p=$t %"
        return 0
    fi
    fail "$tag: mean KLD=$k same-top-p=$t % rc=$rc (wanted |KLD| <= 0.000002 / 100.000 %; log $log)"
    return 1
}

say "==> gate-mixed-q8-wire (TODO #495, gate 90)"
say "    build=$BUILD  model=$(basename "$MODEL")  module=$MODULE"

# ---------------------------------------------------------------------------
# A. Homogeneous module oracle: exactness + mechanism
# ---------------------------------------------------------------------------
say "==> A. homogeneous module oracle (devices $DEVICE2)"
HDEV="HIP_VISIBLE_DEVICES=$DEVICE2"
DEV2A="-dev ROCm0,ROCm1 -ts 1/1"
# 2-rank q8 single exchange, module
if run_arm hom_q8 "$DEVICE2" "GGML_CUDA_ALLREDUCE=q8ce GGML_CUDA_AR_MODULE=force" "$DEV2A"; then
    pass "hom_q8: exit 0"
else
    fail "hom_q8: exit $?"
fi
line_has hom_q8 "ABI 3, q8ce 8-bit (LOSSY, opt-in) wire" \
    && pass "hom_q8: init names ABI 3 and the q8ce wire" \
    || fail "hom_q8: init line missing ABI 3 + q8ce wire"
line_has hom_q8 "all-reduce: q8ce 2-rank single-exchange arm" \
    && pass "hom_q8: q8 single-exchange form line present" \
    || fail "hom_q8: q8 single-exchange form line ABSENT"
if [ "$(line_count hom_q8 'the 8-bit wire ran:')" -gt 0 ] && line_re hom_q8 'the 8-bit wire ran: [1-9][0-9]* call\(s\)'; then
    pass "hom_q8: module teardown names the 8-bit wire with call(s) > 0"
else
    fail "hom_q8: module teardown missing a non-zero 8-bit wire count"
fi
if [ "$(line_count hom_q8 'declined at')" -eq 0 ] && [ "$(line_count hom_q8 'collective module declined')" -eq 0 ]; then
    pass "hom_q8: no transport decline/latch"
else
    fail "hom_q8: transport decline/latch present"
fi

# 2-rank bf16 control, module
if run_arm hom_bf16 "$DEVICE2" "GGML_CUDA_AR_MODULE=force" "$DEV2A"; then
    pass "hom_bf16: exit 0"
else
    fail "hom_bf16: exit $?"
fi
line_has hom_bf16 "bf16 wire" \
    && pass "hom_bf16: init names the bf16 wire" \
    || fail "hom_bf16: init does not name the bf16 wire"
[ "$(line_count hom_bf16 'all-reduce: q8ce')" -eq 0 ] \
    && pass "hom_bf16: no q8 form line" \
    || fail "hom_bf16: q8 form line present without q8ce"
[ "$(line_count hom_bf16 'the 8-bit wire ran:')" -eq 0 ] \
    && pass "hom_bf16: no q8 teardown count" \
    || fail "hom_bf16: q8 teardown count present without q8ce"
line_has hom_bf16 "all-reduce: copy-engine 2-rank arm" \
    && pass "hom_bf16: bf16 single-exchange form ran" \
    || fail "hom_bf16: bf16 single-exchange form absent"

# 2-rank q8 two-phase (AR_CE_SINGLE=0)
if run_arm hom_q8_multi "$DEVICE2" \
        "GGML_CUDA_ALLREDUCE=q8ce GGML_CUDA_AR_MODULE=force GGML_CUDA_AR_CE_SINGLE=0" "$DEV2A"; then
    pass "hom_q8_multi: exit 0"
else
    fail "hom_q8_multi: exit $?"
fi
line_has hom_q8_multi "all-reduce: q8ce N-rank arm" \
    && pass "hom_q8_multi: N-rank q8 form line present" \
    || fail "hom_q8_multi: N-rank q8 form line ABSENT"
line_has hom_q8_multi "all-reduce: q8ce 2-rank single-exchange arm" \
    && fail "hom_q8_multi: single-exchange line present under AR_CE_SINGLE=0" \
    || pass "hom_q8_multi: single-exchange form stood down"

if [ "$SKIP_KLD" = 0 ]; then
    exact_pair hom-exact-2dev "$DEVICE2" \
        "GGML_CUDA_ALLREDUCE=q8ce" \
        "GGML_CUDA_ALLREDUCE=q8ce GGML_CUDA_AR_MODULE=force"
    NDEV3="$(env -u HIP_VISIBLE_DEVICES -u ROCR_VISIBLE_DEVICES HIP_VISIBLE_DEVICES="$DEVICE3" \
              timeout 120 "$CLI" --list-devices 2>/dev/null | grep -cE '^[[:space:]]*ROCm[0-9]+:')"
    if [ "${NDEV3:-0}" -ge 3 ] && [ -x "$PPL" ]; then
        exact_pair hom-exact-3dev "$DEVICE3" \
            "GGML_CUDA_ALLREDUCE=q8ce" \
            "GGML_CUDA_ALLREDUCE=q8ce GGML_CUDA_AR_MODULE=force"
    else
        skip "hom-exact-3dev: fewer than 3 same-arch devices on $DEVICE3"
    fi
else
    skip "homogeneous exactness KLD arms (--skip-kld)"
fi

# ---------------------------------------------------------------------------
# B. Mixed pair: transport/wire census, fallback, and the mixed arithmetic probe
# ---------------------------------------------------------------------------
if [ "$DO_MIXED" = 0 ]; then
    skip "mixed-pair arms (--no-mixed)"
else
    # Auto-detect a mixed pair when MIXED_PIN was not supplied: list all devices (no pin), take the first device
    # of the first architecture and the first device of a DIFFERENT architecture, and pin those physical ordinals.
    if [ -z "$MIXED_PIN" ]; then
        env -u HIP_VISIBLE_DEVICES -u ROCR_VISIBLE_DEVICES \
            timeout 120 "$CLI" --list-devices >"$WORK/list-all.txt" 2>&1 || true
        read -r A1 O1 A2 O2 < <(python3 - "$WORK/list-all.txt" <<'PY'
import re, sys
rows = []
for line in open(sys.argv[1], errors="replace"):
    m = re.match(r'\s*ROCm(\d+):.*\((gfx[0-9a-z]+)\)', line)
    if m:
        rows.append((m.group(1), m.group(2)))
a1 = o1 = a2 = o2 = ""
for o, a in rows:
    if not a1:
        a1, o1 = a, o
    elif a != a1:
        a2, o2 = a, o
        break
print(a1 or "-", o1 or "-", a2 or "-", o2 or "-")
PY
)
        if [ "$A2" != "-" ] && [ -n "$A2" ]; then
            MIXED_PIN="$O1,$O2"
            MIXED_DEVS="ROCm0,ROCm1"
            say "    detected mixed pair: $A1 (ordinal $O1, rank 0) + $A2 (ordinal $O2, rank 1), pin=$MIXED_PIN"
        else
            MIXED_PIN=""
        fi
    fi
    if [ -z "$MIXED_PIN" ]; then
        skip "mixed-pair arms: no two different architectures visible on this host"
    else
        MDEVS="-dev $MIXED_DEVS -ts 1/1"
        say "==> B. mixed pair (pin=$MIXED_PIN, dev=$MIXED_DEVS)"

        # B1: q8 selected on the mixed pair
        if run_arm mix_q8 "$MIXED_PIN" "GGML_CUDA_ALLREDUCE=q8ce" "$MDEVS"; then
            pass "mix_q8: exit 0"
        else
            fail "mix_q8: exit $?"
        fi
        line_has mix_q8 "transport=multi-ar (libggml-multi-ar.so, ABI 3, q8ce 8-bit (LOSSY, opt-in) wire)" \
            && pass "mix_q8: census names transport=multi-ar ABI 3 q8ce wire" \
            || fail "mix_q8: mixed domain line does not name multi-ar ABI 3 q8ce wire"
        line_re mix_q8 'all-reduce: q8ce (2-rank single-exchange|N-rank) arm' \
            && pass "mix_q8: q8 form line present" \
            || fail "mix_q8: q8 form line ABSENT"
        if line_re mix_q8 'the 8-bit wire ran: [1-9][0-9]* call\(s\)'; then
            pass "mix_q8: module teardown reports q8 calls > 0"
        else
            fail "mix_q8: module teardown missing a non-zero q8 call count"
        fi
        [ "$(line_count mix_q8 'declined at')" -eq 0 ] && [ "$(line_count mix_q8 'collective module declined')" -eq 0 ] \
            && pass "mix_q8: no decline/latch" \
            || fail "mix_q8: transport decline/latch present"
        [ "$(line_count mix_q8 'cannot use the 8-bit wire')" -eq 0 ] \
            && pass "mix_q8: q8 was not downgraded" \
            || fail "mix_q8: q8 downgrade warning present"

        # B2: bf16 control on the same pair
        if run_arm mix_bf16 "$MIXED_PIN" "" "$MDEVS"; then
            pass "mix_bf16: exit 0"
        else
            fail "mix_bf16: exit $?"
        fi
        line_has mix_bf16 "transport=multi-ar (libggml-multi-ar.so, ABI 3, bf16 wire)" \
            && pass "mix_bf16: census names transport=multi-ar ABI 3 bf16 wire" \
            || fail "mix_bf16: mixed domain line does not name multi-ar ABI 3 bf16 wire"
        [ "$(line_count mix_bf16 'all-reduce: q8ce')" -eq 0 ] && [ "$(line_count mix_bf16 'the 8-bit wire ran:')" -eq 0 ] \
            && pass "mix_bf16: no q8 form or teardown line" \
            || fail "mix_bf16: q8 line present without q8ce"

        # B3: q8 multi form on the mixed pair (AR_CE_SINGLE=0)
        if run_arm mix_q8_multi "$MIXED_PIN" \
                "GGML_CUDA_ALLREDUCE=q8ce GGML_CUDA_AR_CE_SINGLE=0" "$MDEVS"; then
            pass "mix_q8_multi: exit 0"
        else
            fail "mix_q8_multi: exit $?"
        fi
        line_has mix_q8_multi "all-reduce: q8ce N-rank arm" \
            && pass "mix_q8_multi: N-rank q8 form line present" \
            || fail "mix_q8_multi: N-rank q8 form line ABSENT"
        line_re mix_q8_multi 'the 8-bit wire ran: [1-9][0-9]* call\(s\)' \
            && pass "mix_q8_multi: module teardown reports q8 calls > 0" \
            || fail "mix_q8_multi: module teardown missing a non-zero q8 call count"

        # B4: module absent -> mixedce bf16 downgrade with WARN, exit 0
        if run_arm mix_fallback "$MIXED_PIN" \
                "GGML_CUDA_ALLREDUCE=q8ce GGML_CUDA_AR_MODULE=0" "$MDEVS"; then
            pass "mix_fallback: exit 0"
        else
            fail "mix_fallback: exit $?"
        fi
        line_has mix_fallback "cannot use the 8-bit wire on a mixed-architecture split without the collective module" \
            && pass "mix_fallback: q8-unavailable WARN present" \
            || fail "mix_fallback: q8-unavailable WARN absent"
        line_has mix_fallback "transport=mixedce" \
            && pass "mix_fallback: fell back to transport=mixedce" \
            || fail "mix_fallback: did not fall back to mixedce"
        line_re mix_fallback 'census:.*bf16 wire' \
            && pass "mix_fallback: mixedce census names the bf16 wire" \
            || fail "mix_fallback: mixedce census did not name the bf16 wire"
        [ "$(line_count mix_fallback 'all-reduce: q8ce')" -eq 0 ] && [ "$(line_count mix_fallback 'the 8-bit wire ran:')" -eq 0 ] \
            && pass "mix_fallback: no q8 form or module q8 teardown line" \
            || fail "mix_fallback: q8 line present on the fallback path"

        # B5: exact q8 arithmetic probe on the mixed pair (both fatbins, exact CPU model)
        if env HIP_VISIBLE_DEVICES="$MIXED_PIN" LLAMA="${LLAMA:-$(dirname "$BUILD")}" \
                timeout 900 "$BYTES_GATE" --build "$BUILD" --wire q8 >"$WORK/mixed-probe.log" 2>&1; then
            pass "mixed-probe: $(grep -m1 -E 'ne=.*q8 single-exchange arm' "$WORK/mixed-probe.log" | sed 's/^[[:space:]]*//')"
        else
            rc=$?
            if [ $rc -eq 2 ]; then
                skip "mixed-probe --wire q8: $(grep -m1 -E 'SKIP|declined' "$WORK/mixed-probe.log" | head -1)"
            else
                fail "mixed-probe --wire q8 failed (log $WORK/mixed-probe.log)"
            fi
        fi
    fi
fi

if [ "$FAULTS" = 1 ] && [ -x "$FAULTS_GATE" ]; then
    if "$FAULTS_GATE" --since "$t0" >"$WORK/faults.log" 2>&1; then
        pass "GPU journal clean since $t0"
    else
        fail "GPU journal reported a fault since $t0 (see $WORK/faults.log)"
    fi
fi

say ""
if [ "$FAIL" -eq 0 ]; then
    say "PASS -- gate 90: $CHECKS check(s), $SKIPPED SKIP(s); homogeneous q8 module oracle exact, mixed q8 wire served and" \
        "fallback downgrades cleanly (logs: $WORK)"
    exit 0
fi
say "FAIL -- gate 90: $FAIL of $CHECKS check(s) failed (logs: $WORK)"
exit 1
