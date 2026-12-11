#!/usr/bin/env bash
# MoE residency reproducibility gate (the r473 defect): a greedy text must be a function of the pinned
# state (build + heatmap + arena), not of the run instance, when a speculator is armed on a partial
# expert-cache arena.
#
# WHY THIS EXISTS
#   At `MOE_EXPERT_CACHE_MIB=8192` (~35 % of the Qwen3.6-35B-A3B expert set) with `--spec-type draft-mtp`,
#   one build read a DIFFERENT greedy text on every fresh process (measured on r470/r472: 8 distinct texts
#   in 8 runs at `-n 300`).  The same build is stable at 12288 and at the auto arena (both ~59 %), and
#   plain decode (`--spec-type none`) is stable even at 8192.  Every cache-side instrument matched (hit /
#   fill / cold census, draft acceptance) while the tokens moved, and the defect survived
#   `MOE_EXPERT_CACHE_MIB=0` -- so it was NOT the cache.  It was the MTP draft's catch-up ingest state: the
#   default HOST h-rows path is not reproducible under host-expert offload, while the device h-rows path
#   (`LLAMA_MTP_DEV_ROWS=1`, the r473 default) reads one text.  `INVARIANTS.md` r471 item 4 is the record;
#   `benchmarks/2026-12-11-mtp-host-rows-repro.md` is the measurement.
#
#   No earlier gate can see this class: a text oracle has to run the SAME build N times at the pressure
#   threshold with the speculator armed.  `gate-mtp-dev-rows.sh` proves the arms are distinct and text-
#   neutral; `gate-spec-purity.sh` compares one plain run against one draft-mtp run; neither repeats the
#   pressure arm.
#
# WHAT IT CHECKS
#   arm `claim`     `MOE_EXPERT_CACHE_MIB=8192`, `--spec-type draft-mtp`, N (default 8) identical runs
#                   HARD every run exits 0, produces text, and ALL N hashes are IDENTICAL
#   arm `pressure`  the same arm at `MOE_EXPERT_CACHE_MIB=12288` (a stable arena), 2 runs
#                   HARD one hash, and it EQUALS `claim`'s (the stable arena is the reference text)
#   arm `trigger`   `MOE_EXPERT_CACHE_MIB=8192` + `--spec-type none` (no speculator), 2 runs
#                   HARD one hash, and it EQUALS `claim`'s (speculation is the trigger, not the prompt)
#   census           one `-lv 4` run at the claim arm
#                   HARD `evictions=` > 0 (the arena really churned: the pressure arm is not vacuous) and a
#                        `draft acceptance` line (the speculator really ran)
#   HARD scripts/check-gpu-faults.sh reads the kernel journal clean over this gate's window
#   INFO every run's hash, generated length and the claim arm's hit/fill/eviction census
#
#   The oracle is deliberately WITHIN one build: a cross-build text difference is a different claim, and a
#   cross-arena difference is expected (residency is an input to greedy text, GREEDY-PURITY.md §89).  What
#   this gate pins is the one thing the delivery owes: the same state, run twice, is the same answer.
#
# Usage:
#   arm `rows-host` `LLAMA_MTP_DEV_ROWS=0` (the host h-rows readback, the pre-r473 path and the arm a Windows/HIP
#                   consumer opts into, issue #318) at the claim arena, HOST_REPEATS runs
#                   HARD   every run produces text, and ALL of them read the CLAIM text (the two h-rows paths are
#                          text-neutral by design, and `gate-mtp-dev-rows.sh` makes the same claim on one run each).
#                          Before the ingest barrier this arm read a different text per fresh process while the
#                          target's own logits moved, and NO arm of this gate could see it: every other arm runs the
#                          device default, so the path r473 replaced had no gate at all.
#                   The barrier's kill switch is `LLAMA_MTP_INGEST_SYNC=0` in the environment, which must make this
#                   arm FAIL -- that is the negative control (INVARIANTS.md 261210.021).
#
#   ./gate-moe-residency-repro.sh [--repeats N] [--rows-host-only] [--keep] [--no-faults] [--quick]
#
# Environment:
#   LLAMA_CLI   llama-cli binary  (default: ~/llama.cpp/build-rocm/bin/llama-cli)
#   MODEL       the in-model-MTP MoE GGUF (default: Qwen3.6-35B-A3B Q8_0)
#   PROMPT      the prompt file   (default: prompts/prose-rdna-boosts.txt, sha256-pinned there)
#   ARENA       the claim arena    (default: 8192, MiB per device)
#   STABLE      the control arena  (default: 12288)
#   NCMOE       host-resident MoE layers (default: 24)
#   LME         --limit-host-experts     (default: 8)
#   NGEN        generated tokens   (default: 300)
#   GPU         HIP device index   (default: 0)
#   REPEATS     claim-arm runs     (default: 8; must be >= 4)
#   HOST_REPEATS rows-host-arm runs (default: 4; must be >= 4 -- the defect spread on every run of that arm, so 4
#                                     is enough to show it, and the arm exists only to keep the barrier honest)
#
# Exit: 0 = PASS, 1 = FAIL (spread or control mismatch), 2 = usage/prerequisite error.
set -uo pipefail

REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
LLAMA_CLI="${LLAMA_CLI:-$HOME/llama.cpp/build-rocm/bin/llama-cli}"
MODEL="${MODEL:-/llm/models/Qwen3.6/35B-A3B/Q8_0/Qwen3.6-35B-A3B-Q8_0.gguf}"
PROMPT="${PROMPT:-$REPO_DIR/prompts/prose-rdna-boosts.txt}"
ARENA="${ARENA:-8192}"
STABLE="${STABLE:-12288}"
NCMOE="${NCMOE:-24}"
LME="${LME:-8}"
NGEN="${NGEN:-300}"
GPU="${GPU:-0}"
REPEATS="${REPEATS:-8}"
HOST_REPEATS="${HOST_REPEATS:-4}"
ROWS_HOST_ONLY=0
KEEP=0
FAULTS=1

while [ $# -gt 0 ]; do
    case "$1" in
        --repeats)   REPEATS="$2"; shift 2 ;;
        --keep)      KEEP=1; shift ;;
        --no-faults) FAULTS=0; shift ;;
        --quick)     REPEATS=4; shift ;;
        --rows-host-only) ROWS_HOST_ONLY=1; shift ;;
        -h|--help)   sed -n '2,/^set -uo pipefail/p' "$0" | sed '$d'; exit 0 ;;
        *) echo "unknown argument: $1" >&2; exit 2 ;;
    esac
done

die()  { echo "ERROR: $*" >&2; exit 2; }
fail() { echo "FAIL: $*" >&2; FAILED=1; }
pass() { echo "PASS: $*"; }

[ -x "$LLAMA_CLI" ] || die "no llama-cli at $LLAMA_CLI (set LLAMA_CLI)"
[ -f "$MODEL" ]     || die "no model at $MODEL (set MODEL)"
[ -f "$PROMPT" ]    || die "no prompt at $PROMPT (set PROMPT)"
case "$REPEATS" in ''|*[!0-9]*) die "--repeats must be a number" ;; esac
[ "$REPEATS" -ge 4 ] || die "--repeats must be >= 4 (fewer cannot show a spread)"
case "$HOST_REPEATS" in ''|*[!0-9]*) die "HOST_REPEATS must be a number" ;; esac
[ "$HOST_REPEATS" -ge 4 ] || die "HOST_REPEATS must be >= 4 (fewer cannot show a spread)"

TMP="${KEEPOUT:-$(mktemp -d)}"
mkdir -p "$TMP"
cleanup() { [ "$KEEP" = 1 ] || rm -rf "$TMP"; }
trap cleanup EXIT
SINCE="$(date -d '-1 second' '+%Y-%m-%d %H:%M:%S' 2>/dev/null || true)"

FAILED=0
PROMPT_TEXT="$(cat "$PROMPT")"

echo "==> MoE residency reproducibility gate (r473; MTP host-row ingest)"
echo "    cli=$LLAMA_CLI"
echo "    model=$MODEL"
echo "    gpu=$GPU  -ncmoe $NCMOE  -lme $LME  claim=$ARENA MiB  stable=$STABLE MiB  -n $NGEN  repeats=$REPEATS"
echo "    logs=$TMP"

# one fresh process.  8192/12288 are per device; the heatmap prior is pinned (residency is an input,
# GREEDY-PURITY.md §89) and the library is pinned (a fresh-process comparison, INVARIANTS §44).
run_one() { # tag arena spec lv
    local tag="$1" arena="$2" spec="$3" lv="${4:-}"
    echo "==> $tag (arena=$arena spec=$spec${lv:+ $lv}${ROWS_ENV[*]:+ ${ROWS_ENV[*]}})"
    env HIP_VISIBLE_DEVICES="$GPU" MOE_EXPERT_CACHE_MIB="$arena" "${ROWS_ENV[@]}" \
        MOE_EXPERT_HEATMAP=load ROCBLAS_USE_HIPBLASLT=0 OMP_WAIT_POLICY=PASSIVE KMP_BLOCKTIME=0 \
        timeout 900 "$LLAMA_CLI" -m "$MODEL" -ngl 99 -sm layer -c 32768 -b 2048 -ub 2048 \
        -ctk f16 -ctv f16 -fa auto -ncmoe "$NCMOE" --limit-host-experts "$LME" -t 8 \
        --spec-type "$spec" --spec-draft-n-max 3 --spec-draft-p-min 0 \
        -p "$PROMPT_TEXT" -n "$NGEN" --seed 42 --temp 0 --single-turn --no-display-prompt \
        $lv > "$TMP/$tag.log" 2>&1
}

hash_of() { python3 "$REPO_DIR/scripts/extract-generated.py" "$TMP/$1.log" 2>/dev/null | sed -nE "s/.*sha=([0-9a-f]+).*/\1/p"; }
distinct() { printf '%s\n' "$@" | sort -u | wc -l; }

ROWS_ENV=()   # per-arm extra env, reset after every arm

# ---- arm `claim`: N fresh processes at the pressure threshold, speculator armed --------------------
CLAIM_HASHES=()
CLAIM_RUNS="$REPEATS"
[ "$ROWS_HOST_ONLY" = 1 ] && CLAIM_RUNS=1   # rows-host-only: one run, only to name the expected text
for r in $(seq 1 "$CLAIM_RUNS"); do
    if ! run_one "claim-$r" "$ARENA" draft-mtp; then
        fail "claim run $r exited non-zero (see $TMP/claim-$r.log)"
        continue
    fi
    h="$(hash_of "claim-$r")"
    if [ -z "$h" ]; then
        fail "claim run $r produced no extractable text"
        continue
    fi
    CLAIM_HASHES+=("$h")
    echo "    claim-$r: $h"
done

if [ "$ROWS_HOST_ONLY" = 1 ]; then
    :   # no claim verdict in rows-host-only mode
elif [ "${#CLAIM_HASHES[@]}" -ne "$REPEATS" ]; then
    fail "only ${#CLAIM_HASHES[@]}/$REPEATS claim runs produced text"
elif [ "$(distinct "${CLAIM_HASHES[@]}")" -ne 1 ]; then
    fail "claim: $REPEATS runs of ONE build read $(distinct "${CLAIM_HASHES[@]}") DIFFERENT texts at $ARENA MiB (not reproducible)"
else
    pass "claim: $REPEATS/$REPEATS runs read ONE text (${CLAIM_HASHES[0]}) at $ARENA MiB with draft-mtp"
fi
CLAIM="${CLAIM_HASHES[0]:-}"

# ---- arm `rows-host`: the HOST h-rows readback must read the claim text -----------------------------
# The two h-rows paths are text-neutral by design (gate-mtp-dev-rows.sh asserts that on one run each); this arm
# asserts it on repeated fresh processes at the pressure arena, which is where the host path used to spread.
if [ "$ROWS_HOST_ONLY" = 1 ] && [ -z "$CLAIM" ]; then
    CLAIM="$(hash_of "claim-1")"   # --rows-host-only: take the claim text from the first claim run
fi
ROWS_HASHES=()
ROWS_ENV=(LLAMA_MTP_DEV_ROWS=0)
for r in $(seq 1 "$HOST_REPEATS"); do
    if ! run_one "rows-host-$r" "$ARENA" draft-mtp; then
        fail "rows-host run $r exited non-zero (see $TMP/rows-host-$r.log)"
        continue
    fi
    h="$(hash_of "rows-host-$r")"
    [ -n "$h" ] || { fail "rows-host run $r produced no extractable text"; continue; }
    ROWS_HASHES+=("$h")
    echo "    rows-host-$r: $h"
done
ROWS_ENV=()
if [ "${#ROWS_HASHES[@]}" -ne "$HOST_REPEATS" ]; then
    fail "only ${#ROWS_HASHES[@]}/$HOST_REPEATS rows-host runs produced text"
elif [ "$(distinct "${ROWS_HASHES[@]}")" -ne 1 ]; then
    fail "rows-host: $HOST_REPEATS runs read $(distinct "${ROWS_HASHES[@]}") DIFFERENT texts at $ARENA MiB on the HOST h-rows path (LLAMA_MTP_DEV_ROWS=0)"
elif [ -n "$CLAIM" ] && [ "${ROWS_HASHES[0]}" != "$CLAIM" ]; then
    fail "rows-host: the HOST path read ${ROWS_HASHES[0]} but the device path reads $CLAIM (the paths must be text-neutral)"
else
    pass "rows-host: $HOST_REPEATS/$HOST_REPEATS runs read the claim text (${ROWS_HASHES[0]}) on the HOST h-rows path"
fi

if [ "$ROWS_HOST_ONLY" = 1 ]; then
    echo
    if [ "$FAILED" -eq 0 ]; then echo "==> PASS: rows-host only"; exit 0; fi
    echo "==> FAIL: rows-host only"; exit 1
fi

# ---- arm `pressure`: the stable arena must read the claim text --------------------------------------
STABLE_HASHES=()
for r in 1 2; do
    run_one "pressure-$r" "$STABLE" draft-mtp || { fail "pressure run $r exited non-zero"; continue; }
    h="$(hash_of "pressure-$r")"
    [ -n "$h" ] || { fail "pressure run $r produced no text"; continue; }
    STABLE_HASHES+=("$h")
    echo "    pressure-$r: $h"
done
if [ "${#STABLE_HASHES[@]}" -eq 2 ] && [ "$(distinct "${STABLE_HASHES[@]}")" -eq 1 ] && [ "${STABLE_HASHES[0]}" = "$CLAIM" ]; then
    pass "pressure: $STABLE MiB reads the claim text (${STABLE_HASHES[0]})"
else
    fail "pressure: $STABLE MiB read ${STABLE_HASHES[*]:-<no text>} (expected one text equal to claim '${CLAIM:-<none>}')"
fi

# ---- arm `trigger`: no speculator at the claim arena must read the same text ------------------------
NONE_HASHES=()
for r in 1 2; do
    run_one "trigger-$r" "$ARENA" none || { fail "trigger run $r exited non-zero"; continue; }
    h="$(hash_of "trigger-$r")"
    [ -n "$h" ] || { fail "trigger run $r produced no text"; continue; }
    NONE_HASHES+=("$h")
    echo "    trigger-$r: $h"
done
if [ "${#NONE_HASHES[@]}" -eq 2 ] && [ "$(distinct "${NONE_HASHES[@]}")" -eq 1 ] && [ "${NONE_HASHES[0]}" = "$CLAIM" ]; then
    pass "trigger: --spec-type none reads the claim text (${NONE_HASHES[0]}) -- speculation is the trigger"
else
    fail "trigger: --spec-type none read ${NONE_HASHES[*]:-<no text>} (expected one text equal to claim '${CLAIM:-<none>}')"
fi

# ---- census: the arena really churned and the speculator really ran --------------------------------
run_one "census" "$ARENA" draft-mtp "-lv 4"
CENSUS="$(grep -oE 'MoE expert cache: h=[0-9.]+ \([0-9]+/[0-9]+ reaches\), fills=[0-9]+ evictions=[0-9]+' "$TMP/census.log" | tail -1)"
EVICT="$(printf '%s' "$CENSUS" | sed -nE 's/.*evictions=([0-9]+).*/\1/p')"
if [ -z "$CENSUS" ]; then
    fail "census: no 'MoE expert cache:' line (the cache never sized -- the pressure arm is vacuous)"
elif [ -z "$EVICT" ] || [ "$EVICT" -eq 0 ]; then
    fail "census: evictions=0 at $ARENA MiB -- the arena did not churn, so the pressure arm is vacuous ($CENSUS)"
else
    pass "census: the arena churned ($CENSUS)"
fi
if grep -q "draft acceptance" "$TMP/census.log"; then
    pass "census: the speculator ran ($(grep -oE 'draft acceptance = [0-9.]+' "$TMP/census.log" | tail -1))"
else
    fail "census: no draft-acceptance line -- the speculator never drafted"
fi

# ---- the journal, over this gate's own window ------------------------------------------------------
if [ "$FAULTS" = 1 ]; then
    if [ -x "$REPO_DIR/scripts/check-gpu-faults.sh" ]; then
        FAULT_ARGS=()
        for f in "$TMP"/claim-*.log "$TMP"/pressure-*.log; do FAULT_ARGS+=(--log "$f"); done
        if "$REPO_DIR/scripts/check-gpu-faults.sh" --since "$SINCE" "${FAULT_ARGS[@]}" > "$TMP/faults.log" 2>&1; then
            pass "no GPU faults in the kernel journal over this gate's window"
        else
            fail "GPU faults reported (see $TMP/faults.log)"
            sed -n '1,20p' "$TMP/faults.log" >&2
        fi
    else
        echo "note: scripts/check-gpu-faults.sh not executable, fault check skipped"
    fi
fi

echo
if [ "$FAILED" -eq 0 ]; then
    echo "==> PASS: one build, $REPEATS runs, one text at $ARENA MiB (and the controls agree)"
    exit 0
fi
echo "==> FAIL: the greedy text is not reproducible (see above)"
exit 1
