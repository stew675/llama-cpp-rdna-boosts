#!/usr/bin/env bash
# q8ce 2-rank single-exchange gate (contributor PR #493, @zhq445078388).
#
# WHY THIS EXISTS:
#   Until r504 nothing in `scripts/` mentioned `q8ce` at all, so the 8-bit copy-engine wire -- an OPT-IN,
#   deliberately LOSSY arm -- had a benchmark record and no instrument.  The change this gate was written for
#   (#493) makes one existing wire serve a *different form* at `n == 2`, and every arm a text hash can see is
#   blind to it: the wire already diverges from the `ce` chain, so "the text still matches" says nothing, and a
#   form swap inside one rank-count is invisible at another rank count by construction.  The instruments that
#   CAN see it are (a) the prefill-logit KLD between its two forms, (b) the `-lv 4` census, which is the only
#   place the form is named, and (c) the `n >= 3` / non-q8ce arms, whose job is to be BIT-IDENTICAL -- that is
#   the "untouched" claim, and it needs an oracle, not a reading.
#
# WHAT THE FORM IS:
#   `GGML_CUDA_ALLREDUCE=q8ce` stages each rank's contribution as q8_0 blocks of Hadamard-rotated values.  Until
#   #493 it ran the general n-rank phases (quantize own -> reduce-scatter -> RE-quantize the reduced chunk ->
#   all-gather -> dequantize): two q8 roundings per element and two peer transfers.  The 2-rank single-exchange
#   form quantizes each rank's whole contribution ONCE, moves it in ONE peer transfer, and both ranks dequantize
#   own + peer and sum in FP32 -- one rounding, one transfer, and the FP32 sum is commutative, so cross-rank
#   identity holds.  `GGML_CUDA_AR_CE_SINGLE=0` restores the two-phase form; the form requires exactly 2 ranks.
#
# THE ARMS (all required unless --skip-kld / --no-timing):
#   A. 2 ranks (`--device 0,2`, `-sm tensor`), the FORMS:
#      A1  the q8ce default (single exchange) vs the PRE-change `q8ce` base: mean KLD must be NON-ZERO (the form
#          really swapped) and within the wire's own 0.005 limit.  A zero here means the patch did not reach the
#          reduction.  The "before" arm is `q8ce`, NOT `q8ce + AR_CE_SINGLE=0`: the switch is a different STATE,
#          and using it as the before arm would report the switch's own effect as the change's.
#      A2  `GGML_CUDA_AR_CE_SINGLE=0` vs the PRE-change `q8ce + AR_CE_SINGLE=0` base: must be EXACTLY
#          0.000000 / 100.000 % -- the kill switch restores the pre-change behaviour bit for bit.  (The switch is
#          inert WITHIN the q8ce wire, before and after: measured 0.000000 / 100.000 % against the `q8ce` base on
#          either side, which is the r272 invariant holding; it does move the point only when the arms being
#          compared differ in the wire itself.)
#      A NOTE ON THE BASE ARM: it is part of the POINT.  At the gate point `q8ce` vs the DEFAULT chain reads
#      0.000583 / 98.196 % and `q8ce` vs `GGML_CUDA_ALLREDUCE=ce` reads 0.000923 / 97.294 % (the auto chain keeps
#      the internal pipeline for decode-sized tensors), so every base file here is named for its own arm.  The
#      r504 record's 98.196 -> 98.549 % pair is ABOVE the 98.0 % same-top-p floor; the vs-`ce` 97.294 % pair is
#      the one below it (TODO #474 wording correction).
#      A3  the census: the default `-lv 4` run must print
#          `all-reduce: q8ce 2-rank single-exchange arm -- ONE peer transfer ...` (absent = FAIL, loudly: that
#          line is the ONLY non-vacuity evidence a value-neutral-looking change has) plus the wire's own
#          `copy-engine arm with the 8-bit wire` line; the `AR_CE_SINGLE=0` run must print the wire line and
#          NOT the form line.
#   B. 3 ranks (`--device 0,1,2`): the change must be INERT.  q8ce vs the 3-rank q8ce base must be EXACTLY
#      0.000000 / 100.000 %, and the same-seed greedy text must match the recorded reference.  The form is
#      `n == 2` only, so a non-zero number here means it leaked into the n-rank path.
#   C. the chain the delivery ships: the default split-mode chain AND `GGML_CUDA_ALLREDUCE=ce`, 2 ranks, must be
#      bit-identical to the pre-patch reference -- KLD EXACTLY 0.000000 and identical same-seed greedy text.
#   D. the publishable numbers (skip with --no-timing; a timing arm needs an IDLE box): mean KLD / same-top-p of
#      both forms against the `ce` base, and `llama-bench -p 2048` for `ce`, `q8ce` and `q8ce + AR_CE_SINGLE=0`
#      on the 2-rank tensor split, `-b 2048 -ub 2048 -r 3`.
#
# THE REFERENCES ARE RECORDED FROM THE PREVIOUS RELEASE'S BUILD (`--record`), because "bit-identical to before"
# is a claim about a build that no longer exists in the tree.  Run this gate's `--record` on the old build once
# (it writes the KLD bases under $BASE_DIR and the text hashes to $REF), then run the gate on the new build.
# `--record` records and STOPS -- the compare arms of a pre-patch build would read 0.000000 everywhere and the
# census arm would fail on a form that does not exist yet, which is the correct answer and not a useful verdict.
#
# NOTE ON THE ABSOLUTE NUMBERS: q8ce vs `ce` sits BELOW the 98.0 % same-top-p floor on this box at the gate point
# (0.000923 / 97.294 % on r503; the wired form reaches 0.000840 / 97.647 %), while the vs-default-chain pair is
# 0.000583 / 98.196 % (above the floor).  Either way this gate does NOT judge the wire against the floor -- the
# wire is a documented opt-in approximation whose reference is the lossless bf16 chain.  The floor is only quoted,
# so a record never grows a claim it cannot support.
#
# USAGE:
#   ./gate-q8ce-single.sh [options]
#     --record              record the KLD bases + the text reference from THIS build, then exit 0
#                           (run it on the PREVIOUS release's build; it overwrites what is there)
#     --build DIR           the build to test (default $HOME/llama.cpp/build-rocm)
#     --model FILE          default: the 27B Q8_0
#     --prompt FILE         default: prompts/prose-rdna-boosts.txt
#     --device2 LIST        the 2-rank device set (default 0,2 -- the x8 pair)
#     --device3 LIST        the 3-rank device set (default 0,1,2)
#     --ctx N               default 512 ;  --chunks N default 10 (the point the r503 record used)
#     --kv TYPE             default f16
#     --base-dir DIR        where the KLD bases live (default ~/.cache/rdna-boosts/gates/q8ce-single)
#     --skip-kld            skip arms A1/A2/B/C's KLD points (text + census only; the verdict says INCOMPLETE)
#     --no-timing           skip arm D (a timing arm is exclusive and needs an idle box)
#     --quick               --skip-kld --no-timing
#     --no-faults           skip the kernel-journal check (a box with no readable kernel log)
#   Environment: ROCBLAS_USE_HIPBLASLT is pinned to 0 for every KLD/text arm (INVARIANTS §44), T=<threads>.
#
# Exit: 0 all arms pass, 1 a check failed, 2 usage/prereq error.
set -uo pipefail

REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
BUILD="${BUILD:-$HOME/llama.cpp/build-rocm}"
MODEL="${MODEL:-/llm/models/Qwen3.8/27B/Q8_0/Qwen3.8-27B-Q8_0.gguf}"
PROMPT="${PROMPT:-$REPO_DIR/prompts/prose-rdna-boosts.txt}"
DEVICE2="${DEVICE2:-0,2}"
DEVICE3="${DEVICE3:-0,1,2}"
CTX="${CTX:-512}"
CHUNKS="${CHUNKS:-10}"
KV="${KV:-f16}"
BASE_DIR="${BASE_DIR:-$HOME/.cache/rdna-boosts/gates/q8ce-single}"
THREADS="${THREADS:-8}"
RECORD=0
SKIP_KLD=0
TIMING=1
FAULTS=1

usage() { sed -n '2,/^set -uo pipefail/p' "${BASH_SOURCE[0]}" | sed 's/^# \?//; /^set -uo pipefail/d'; exit "${1:-0}"; }

while [ $# -gt 0 ]; do
    case "$1" in
        --record)    RECORD=1; shift ;;
        --build)     BUILD="$2"; shift 2 ;;
        --model)     MODEL="$2"; shift 2 ;;
        --prompt)    PROMPT="$2"; shift 2 ;;
        --device2)   DEVICE2="$2"; shift 2 ;;
        --device3)   DEVICE3="$2"; shift 2 ;;
        --ctx)       CTX="$2"; shift 2 ;;
        --chunks)    CHUNKS="$2"; shift 2 ;;
        --kv)        KV="$2"; shift 2 ;;
        --base-dir)  BASE_DIR="$2"; shift 2 ;;
        --skip-kld)  SKIP_KLD=1; shift ;;
        --no-timing) TIMING=0; shift ;;
        --quick)     SKIP_KLD=1; TIMING=0; shift ;;
        --no-faults) FAULTS=0; shift ;;
        -h|--help)   usage 0 ;;
        *) echo "gate-q8ce-single: unknown argument '$1'" >&2; usage 2 ;;
    esac
done

BIN="$BUILD/bin"
CLI="$BIN/llama-cli"
PPL="$BIN/llama-perplexity"
BENCH="$BIN/llama-bench"
KLD_GATE="$REPO_DIR/scripts/gate-prefill-logits.sh"
EXTRACT="$REPO_DIR/scripts/extract-generated.py"
REF="$BASE_DIR/text-reference.tsv"

[ -x "$CLI" ] || { echo "gate-q8ce-single: missing $CLI (build $BUILD)" >&2; exit 2; }
[ -x "$PPL" ] || { echo "gate-q8ce-single: missing $PPL (build $BUILD)" >&2; exit 2; }
[ -x "$KLD_GATE" ] || { echo "gate-q8ce-single: missing $KLD_GATE" >&2; exit 2; }
[ -x "$EXTRACT" ] || { echo "gate-q8ce-single: missing $EXTRACT" >&2; exit 2; }
[ -f "$MODEL" ]  || { echo "gate-q8ce-single: no model $MODEL" >&2; exit 2; }
[ -f "$PROMPT" ] || { echo "gate-q8ce-single: no prompt $PROMPT" >&2; exit 2; }
mkdir -p "$BASE_DIR" || { echo "gate-q8ce-single: cannot create $BASE_DIR" >&2; exit 2; }

# Every fresh-process comparison pins the hipBLASLt lottery off (INVARIANTS §44); it is part of the POINT, and the
# KLD tool folds the pin into the base's metadata so a pinned base is never compared against an unpinned run.
PINS="ROCBLAS_USE_HIPBLASLT=0"

# The arms, as data.  `key`, the KLD base file, the arm the BASE was recorded with, and the point.
#   A1/A2/B/C's bases come from `--record`; D2's (`ce`) is the same file C' compares against.
# THE BASE ARM IS PART OF THE POINT: at this point `q8ce` vs the DEFAULT chain reads 0.000583 and `q8ce` vs
# `GGML_CUDA_ALLREDUCE=ce` reads 0.000923 (the auto chain keeps the internal pipeline for decode-sized tensors),
# so a figure is meaningless without the arm it was measured against.  Each base file is named for its arm.
BASE_2DEV_CE="2dev-ce.kld"          # arm: GGML_CUDA_ALLREDUCE=ce
BASE_2DEV_Q8OFF="2dev-q8off.kld"    # arm: GGML_CUDA_ALLREDUCE=q8ce GGML_CUDA_AR_CE_SINGLE=0
BASE_2DEV_Q8="2dev-q8ce.kld"        # arm: GGML_CUDA_ALLREDUCE=q8ce (the PRE-change form)
BASE_2DEV_DEF="2dev-default.kld"    # arm: <default> (auto: the copy-engine chain)
BASE_3DEV_Q8="3dev-q8ce.kld"        # arm: GGML_CUDA_ALLREDUCE=q8ce, 3 ranks

ARM_ENV_CE="GGML_CUDA_ALLREDUCE=ce"
ARM_ENV_Q8="GGML_CUDA_ALLREDUCE=q8ce"
ARM_ENV_Q8OFF="GGML_CUDA_ALLREDUCE=q8ce GGML_CUDA_AR_CE_SINGLE=0"

KEEPOUT="$(mktemp -d)"
t0="$(date -d '-1 second' '+%Y-%m-%d %H:%M:%S' 2>/dev/null || true)"
cleanup() { [ "${KEEP:-0}" = 1 ] || rm -rf "$KEEPOUT"; }
trap cleanup EXIT

FAIL=0
CHECKS=0
SKIPPED=0
pass() { CHECKS=$((CHECKS+1)); printf '  PASS  %s\n' "$*"; }
fail() { CHECKS=$((CHECKS+1)); FAIL=$((FAIL+1)); printf '  FAIL  %s\n' "$*" >&2; }
skip() { CHECKS=$((CHECKS+1)); SKIPPED=$((SKIPPED+1)); printf '  SKIP  %s\n' "$*"; }
note() { printf '        %s\n' "$*"; }

# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------
# kld POINT-TAG BASE-FILE CANDIDATE-ENV DEVICE-LIST [--record]
#   Runs gate-prefill-logits.sh (the repo's KLD contract: base metadata, ROCm-line pinning, its own fault
#   window) and echoes "<mean kld> <same top p>" on stdout.  The gate's absolute limits are relaxed to the
#   wire's own 0.005 / no top-p floor: this gate judges the DIFFERENCE between two forms, and the wire's
#   absolute distance from the bf16 reference is a documented, opt-in approximation (see the header).
kld() {
    local tag="$1" base="$2" env="$3" dev="$4"; shift 4
    local log="$KEEPOUT/kld-$tag.log"
    # shellcheck disable=SC2086  # $env is an intended word-split K=V list
    env HIP_VISIBLE_DEVICES="$dev" \
        "$KLD_GATE" --base "$BASE_DIR/$base" --device "$dev" --sm tensor \
                    --ctx "$CTX" --chunks "$CHUNKS" --kv "$KV" --pin "$PINS" \
                    --model "$MODEL" --ppl "$PPL" --threads "$THREADS" \
                    --max-kld 0.005 --min-top-p 0 \
                    ${env:+--candidate-env "$env"} "$@" >"$log" 2>&1
    local rc=$?
    local k t
    # the tool prints `-0.000000` for a numerically-negative rounding difference, so the sign is part of the number
    k="$(sed -n 's/.*mean KLD = \(-\{0,1\}[0-9.][0-9.]*\).*/\1/p' "$log" | tail -1)"
    t="$(sed -n 's/.*same top p = \([0-9.][0-9.]*\).*/\1/p' "$log" | tail -1)"
    if [ -z "$k" ] || [ -z "$t" ]; then
        echo "    (kld $tag: no numbers; log $log)" >&2
        KEEP=1
        return 1
    fi
    printf '%s %s\n' "$k" "$t"
    return $rc
}

# text_arm TAG DEVICE-LIST ENVS -> "<chars> sha=<hash>" and the raw log at $KEEPOUT/text-TAG.log
# ENVS is a K=V string and is word-split INSIDE, on purpose: passing a multi-word env as one quoted argument
# makes `env` set a single variable whose value contains the rest (`GGML_CUDA_ALLREDUCE='q8ce ...=0'`), which the
# binary accepts as an unknown arm and quietly falls back to the butterfly -- a silently vacuous arm.
text_arm() {
    local tag="$1" dev="$2" envs="${3:-}"
    local log="$KEEPOUT/text-$tag.log"
    # shellcheck disable=SC2086  # $envs is an intended word-split K=V list
    env HIP_VISIBLE_DEVICES="$dev" ROCBLAS_USE_HIPBLASLT=0 $envs \
        timeout 1800 "$CLI" -m "$MODEL" -ngl 99 -sm tensor -c 8192 -fa on \
            -f "$PROMPT" -n 32 --seed 42 --temp 0 -t "$THREADS" \
            --no-display-prompt --single-turn >"$log" 2>&1
    if [ $? -ne 0 ] || ! grep -q '\[ Prompt:' "$log"; then
        echo "    (text $tag: no generation footer; log $log)" >&2
        KEEP=1
        return 1
    fi
    "$EXTRACT" "$log"
}

hash_of() { sed -n 's/.*sha=\([0-9a-f]*\).*/\1/p'; }
# the KLD tool prints a negative rounding difference as `-0.000000`; both spellings are "bit-identical"
is_zero() { case "$1" in 0.000000|-0.000000) return 0 ;; *) return 1 ;; esac; }

# census TAG DEVICE-LIST ENVS -> the count of the form line and of the wire line in a -lv 4 run
FORM_LINE='all-reduce: q8ce 2-rank single-exchange arm'
WIRE_LINE='copy-engine arm with the 8-bit wire'
census_run() {
    local tag="$1" dev="$2" envs="${3:-}"
    local log="$KEEPOUT/census-$tag.log"
    # shellcheck disable=SC2086  # $envs is an intended word-split K=V list (see text_arm)
    env HIP_VISIBLE_DEVICES="$dev" ROCBLAS_USE_HIPBLASLT=0 $envs \
        timeout 1800 "$CLI" -m "$MODEL" -ngl 99 -sm tensor -c 8192 -fa on -lv 4 \
            -f "$PROMPT" -n 8 --seed 42 --temp 0 -t "$THREADS" \
            --no-display-prompt --single-turn >"$log" 2>&1
    if [ $? -ne 0 ]; then
        echo "    0 0"
        echo "    (census $tag: run failed; log $log)" >&2
        KEEP=1
        return 1
    fi
    # An `unknown GGML_CUDA_ALLREDUCE value` warning means the arm never ran: fail loudly rather than count zeros.
    if grep -q 'unknown GGML_CUDA_ALLREDUCE value' "$log"; then
        echo "    (census $tag: the arm was REJECTED by the runtime; log $log)" >&2
        KEEP=1
        return 1
    fi
    printf '%s %s\n' "$(grep -c "$FORM_LINE" "$log")" "$(grep -c "$WIRE_LINE" "$log")"
}

# ---------------------------------------------------------------------------
# --record: the references come from the PREVIOUS release's build
# ---------------------------------------------------------------------------
if [ "$RECORD" = 1 ]; then
    echo "==> recording the q8ce single-exchange references from THIS build"
    echo "    build=$BUILD  model=$(basename "$MODEL")  ctx=$CTX chunks=$CHUNKS kv=$KV"
    echo "    bases -> $BASE_DIR   text reference -> $REF"
    echo "    (run this on the build the change is measured AGAINST, i.e. the previous release tree)"
    echo
    rc=0
    # The four KLD bases.  Each is recorded with its OWN arm, then self-compared (0.000000 = harness self-test).
    # NOTE: `--record` alone records the DEFAULT arm -- the base's OWN arm is set by `--ab`, and a base recorded
    # with the wrong arm is a silently wrong reference (measured: a first cut of this script recorded all four
    # bases with the default chain, which made the q8ce points read 0.000583 against every one of them).
    rec_pair() { # tag base env dev
        local tag="$1" base="$2" env="$3" dev="$4" out
        echo "  -- base '$tag'  arm='${env:-<default>}'  device=$dev"
        if ! out="$(kld "$tag" "$base" "$env" "$dev" --record --ab "$env")"; then
            fail "record '$tag' failed (see $KEEPOUT/kld-$tag.log)"
            return 1
        fi
        local k t; k="${out% *}"; t="${out#* }"
        [ -f "$BASE_DIR/$base" ] || { fail "record '$tag': no base file written"; return 1; }
        note "base written; self-compare (arm vs itself): mean KLD $k  same top p $t %"
        pass "recorded '$tag'"
        return 0
    }
    rec_pair 2dev-ce    "$BASE_2DEV_CE"    "$ARM_ENV_CE"    "$DEVICE2" || rc=1
    rec_pair 2dev-q8off "$BASE_2DEV_Q8OFF" "$ARM_ENV_Q8OFF" "$DEVICE2" || rc=1
    rec_pair 2dev-q8ce  "$BASE_2DEV_Q8"    "$ARM_ENV_Q8"    "$DEVICE2" || rc=1
    rec_pair 2dev-def   "$BASE_2DEV_DEF"   ""               "$DEVICE2" || rc=1
    rec_pair 3dev-q8    "$BASE_3DEV_Q8"    "$ARM_ENV_Q8"    "$DEVICE3" || rc=1

    # The text reference: same-seed greedy text, one hash per arm, is the "untouched" oracle for arms B/C.
    echo
    echo "  -- text reference (32 greedy tokens, -sm tensor, no -lv)"
    tmp="$KEEPOUT/text-ref.tsv"
    : > "$tmp"
    text_pair() { # tag dev envs
        local tag="$1" dev="$2" envs="${3:-}"
        local out h c
        if ! out="$(text_arm "$tag" "$dev" "$envs")"; then
            fail "text reference '$tag' failed"
            return 1
        fi
        h="$(printf '%s' "$out" | hash_of)"
        c="${out%% *}"
        [ -n "$h" ] || { fail "text reference '$tag': could not parse a hash"; return 1; }
        printf '%s\t%s\t%s\n' "$tag" "$h" "$c" >> "$tmp"
        note "$tag: $c chars sha=$h"
        pass "recorded text '$tag'"
    }
    text_pair 2dev-default "$DEVICE2"                || rc=1
    text_pair 2dev-ce      "$DEVICE2" "$ARM_ENV_CE"  || rc=1
    text_pair 3dev-default "$DEVICE3"                || rc=1
    text_pair 3dev-q8ce    "$DEVICE3" "$ARM_ENV_Q8"  || rc=1
    if [ "$rc" = 0 ] && [ -s "$tmp" ]; then
        {
            echo "# q8ce single-exchange TEXT reference -- recorded $(date -u +%Y-%m-%dT%H:%M:%SZ) on $(hostname -s)"
            echo "# arm<TAB>sha256[:12]<TAB>chars   (the arms below must be BIT-IDENTICAL to these)"
            echo "# re-record ONLY from the build a change is measured against, never from the changed build"
            cat "$tmp"
        } > "$REF"
        echo
        echo "    wrote $REF"
    else
        rm -f "$REF"
    fi
    echo
    echo "==> $([ "$rc" = 0 ] && echo 'RECORDED' || echo 'RECORD FAILED')"
    exit "$rc"
fi

# ---------------------------------------------------------------------------
# prerequisites for a compare run
# ---------------------------------------------------------------------------
if [ "$SKIP_KLD" = 0 ]; then
    missing=""
    for b in "$BASE_2DEV_CE" "$BASE_2DEV_Q8OFF" "$BASE_2DEV_Q8" "$BASE_2DEV_DEF" "$BASE_3DEV_Q8"; do
        [ -f "$BASE_DIR/$b" ] || missing="$missing $b"
    done
    if [ -n "$missing" ]; then
        echo "gate-q8ce-single: missing KLD base(s) under $BASE_DIR:$missing" >&2
        echo "  record them from the build this change is measured against (the PREVIOUS release tree):" >&2
        echo "    $0 --record            # on the old build" >&2
        echo "  or pass --skip-kld to run only the text and census arms (the verdict says INCOMPLETE)." >&2
        exit 2
    fi
fi
if [ ! -s "$REF" ]; then
    echo "gate-q8ce-single: no text reference $REF -- record it from the pre-change build: $0 --record" >&2
    exit 2
fi
ref_get() { awk -F'\t' -v t="$1" '$1==t {print $2}' "$REF" | head -1; }
for t in 2dev-default 2dev-ce 3dev-default 3dev-q8ce; do
    [ -n "$(ref_get "$t")" ] || { echo "gate-q8ce-single: $REF has no '$t' row" >&2; exit 2; }
done

echo "==> q8ce 2-rank single-exchange gate (contributor PR #493)"
echo "    build=$BUILD"
echo "    model=$(basename "$MODEL")  prompt=$(basename "$PROMPT")"
echo "    KLD point: ctx=$CTX chunks=$CHUNKS kv=$KV pin=$PINS"
echo "    2-rank device set=$DEVICE2   3-rank device set=$DEVICE3"
echo "    bases=$BASE_DIR   text reference=$REF"
echo "    timing arm: $([ "$TIMING" = 1 ] && echo 'ON (needs an idle box)' || echo 'off')"
echo
uptime_note="$(uptime 2>/dev/null)"
[ "$TIMING" = 1 ] && note "box load: ${uptime_note##*load average:}"

# ---------------------------------------------------------------------------
# A. 2 ranks: the two FORMS
# ---------------------------------------------------------------------------
echo "-- A. 2 ranks ($DEVICE2, -sm tensor): the single-exchange form vs the two-phase form"
if [ "$SKIP_KLD" = 1 ]; then
    skip "A1 q8ce single-exchange KLD vs the PRE-change q8ce base (--skip-kld)"
    skip "A2 q8ce two-phase (AR_CE_SINGLE=0) KLD vs its PRE-change base (--skip-kld)"
else
    # A1: the change itself -- the PRE-change `q8ce` arm (2dev-q8ce.kld) is the only honest "before": the
    # AR_CE_SINGLE=0 base is a different switch STATE, and mixing the two would report the switch as the change.
    # Non-zero is REQUIRED: a form swap that reads 0.000000 did not happen.
    if out="$(kld a1-single "$BASE_2DEV_Q8" "$ARM_ENV_Q8" "$DEVICE2")"; then
        k="${out% *}"; t="${out#* }"
        note "q8ce, single exchange, vs the PRE-change q8ce base: mean KLD $k  same top p $t %"
        if awk -v k="$k" 'BEGIN { exit !(k+0 > 0.0000005) }'; then
            pass "A1 the single-exchange form DIVERGES from the pre-change wire (mean KLD $k)"
        else
            fail "A1 the q8ce default reads mean KLD $k against the pre-change q8ce base: the form did not serve"
        fi
    else
        fail "A1 the single-exchange KLD run failed"
    fi
    # A2: the kill switch's contract -- AR_CE_SINGLE=0 must reproduce the PRE-change q8ce+off arm exactly.
    if out="$(kld a2-off "$BASE_2DEV_Q8OFF" "$ARM_ENV_Q8OFF" "$DEVICE2")"; then
        k="${out% *}"; t="${out#* }"
        note "q8ce + AR_CE_SINGLE=0: mean KLD $k  same top p $t %"
        if is_zero "$k" && [ "$t" = "100.000" ]; then
            pass "A2 GGML_CUDA_AR_CE_SINGLE=0 restores the pre-change two-phase wire bit for bit"
        else
            fail "A2 GGML_CUDA_AR_CE_SINGLE=0 reads $k / $t % against its pre-change base (expected 0.000000 / 100.000)"
        fi
    else
        fail "A2 the kill-switch KLD run failed"
    fi
fi

# A3: the census.  The form line is the only non-vacuity evidence; it must be PRESENT by default and ABSENT
# under the kill switch (that is how the two-phase arm names itself), and the wire line must be there in both.
if read -r f1 w1 <<<"$(census_run single "$DEVICE2" "$ARM_ENV_Q8")"; then :; fi
if read -r f2 w2 <<<"$(census_run two-phase "$DEVICE2" "$ARM_ENV_Q8OFF")"; then :; fi
if [ "${f1:-0}" -ge 1 ] && [ "${w1:-0}" -ge 1 ]; then
    pass "A3 default arm names the form ('$FORM_LINE') and the 8-bit wire"
elif [ "${w1:-0}" -ge 1 ]; then
    fail "A3 the 8-bit wire ran but NOT the single-exchange form -- the form line is absent, so this run proves nothing (log $KEEPOUT/census-single.log)"
else
    fail "A3 the q8ce 8-bit wire did not run at all (no '$WIRE_LINE' line; log $KEEPOUT/census-single.log)"
fi
if [ "${w2:-0}" -ge 1 ] && [ "${f2:-0}" -eq 0 ]; then
    pass "A3 AR_CE_SINGLE=0 keeps the 8-bit wire and does NOT name the single-exchange form"
else
    fail "A3 AR_CE_SINGLE=0: wire=$([ "${w2:-0}" -ge 1 ] && echo yes || echo NO) form-line=$([ "${f2:-0}" -eq 0 ] && echo absent || echo PRESENT) -- the kill switch did not restore the two-phase form"
fi

# ---------------------------------------------------------------------------
# B. 3 ranks: the form is n == 2 only, so this must be inert
# ---------------------------------------------------------------------------
echo
echo "-- B. 3 ranks ($DEVICE3, -sm tensor): must be INERT"
if [ "$SKIP_KLD" = 1 ]; then
    skip "B1 3-rank q8ce KLD vs the pre-change 3-rank q8ce base (--skip-kld)"
else
    if out="$(kld b1-3dev "$BASE_3DEV_Q8" "$ARM_ENV_Q8" "$DEVICE3")"; then
        k="${out% *}"; t="${out#* }"
        note "3-rank q8ce: mean KLD $k  same top p $t %"
        if is_zero "$k" && [ "$t" = "100.000" ]; then
            pass "B1 the 3-rank q8ce path is bit-identical to the pre-change build"
        else
            fail "B1 the 3-rank q8ce path MOVED (mean KLD $k / top-p $t %): the form leaked out of n == 2"
        fi
    else
        fail "B1 the 3-rank KLD run failed"
    fi
fi
if out="$(text_arm 3dev-q8ce "$DEVICE3" "$ARM_ENV_Q8")"; then
    h="$(printf '%s' "$out" | hash_of)"; want="$(ref_get 3dev-q8ce)"
    note "3-rank q8ce text: $out"
    if [ "$h" = "$want" ]; then
        pass "B2 3-rank q8ce greedy text is unchanged (sha=$h)"
    else
        fail "B2 3-rank q8ce greedy text MOVED (sha=$h, reference $want)"
    fi
else
    fail "B2 the 3-rank text arm failed"
fi

# ---------------------------------------------------------------------------
# C. the chains the delivery actually ships: untouched
# ---------------------------------------------------------------------------
echo
echo "-- C. the shipped chain and GGML_CUDA_ALLREDUCE=ce: must be untouched"
if [ "$SKIP_KLD" = 1 ]; then
    skip "C1 default chain KLD vs the pre-change base (--skip-kld)"
    skip "C2 GGML_CUDA_ALLREDUCE=ce KLD vs the pre-change base (--skip-kld)"
else
    if out="$(kld c1-default "$BASE_2DEV_DEF" "" "$DEVICE2")"; then
        k="${out% *}"; t="${out#* }"
        note "default chain (2 ranks): mean KLD $k  same top p $t %"
        is_zero "$k" && [ "$t" = "100.000" ] \
            && pass "C1 the default chain is bit-identical to the pre-change build" \
            || fail "C1 the default chain MOVED (mean KLD $k / top-p $t %)"
    else
        fail "C1 the default-chain KLD run failed"
    fi
    if out="$(kld c2-ce "$BASE_2DEV_CE" "$ARM_ENV_CE" "$DEVICE2")"; then
        k="${out% *}"; t="${out#* }"
        note "GGML_CUDA_ALLREDUCE=ce (2 ranks): mean KLD $k  same top p $t %"
        is_zero "$k" && [ "$t" = "100.000" ] \
            && pass "C2 GGML_CUDA_ALLREDUCE=ce is bit-identical to the pre-change build" \
            || fail "C2 GGML_CUDA_ALLREDUCE=ce MOVED (mean KLD $k / top-p $t %)"
    else
        fail "C2 the ce KLD run failed"
    fi
fi
if out="$(text_arm 2dev-default "$DEVICE2")"; then
    h="$(printf '%s' "$out" | hash_of)"; want="$(ref_get 2dev-default)"
    note "default chain text: $out"
    [ "$h" = "$want" ] && pass "C3 default-chain greedy text is unchanged (sha=$h)" \
                       || fail "C3 default-chain greedy text MOVED (sha=$h, reference $want)"
else
    fail "C3 the default-chain text arm failed"
fi
if out="$(text_arm 2dev-ce "$DEVICE2" "$ARM_ENV_CE")"; then
    h="$(printf '%s' "$out" | hash_of)"; want="$(ref_get 2dev-ce)"
    note "ce text: $out"
    [ "$h" = "$want" ] && pass "C4 GGML_CUDA_ALLREDUCE=ce greedy text is unchanged (sha=$h)" \
                       || fail "C4 GGML_CUDA_ALLREDUCE=ce greedy text MOVED (sha=$h, reference $want)"
else
    fail "C4 the ce text arm failed"
fi

# ---------------------------------------------------------------------------
# D. the publishable numbers (a timing arm: exclusive, idle box)
# ---------------------------------------------------------------------------
echo
if [ "$TIMING" = 0 ]; then
    echo "-- D. publishable numbers: SKIPPED (--no-timing)"
    skip "D the publishable numbers (KLD vs ce + pp2048 per arm)"
else
    echo "-- D. publishable numbers (KLD against the ce base, then pp2048)"
    # D1: the wire's cost against the lossless reference, both forms.
    if [ "$SKIP_KLD" = 0 ]; then
        if out="$(kld d1-q8-vs-ce "$BASE_2DEV_CE" "$ARM_ENV_Q8" "$DEVICE2")"; then
            k="${out% *}"; t="${out#* }"
            note "q8ce single exchange vs ce: mean KLD $k  same top p $t %"
            awk -v k="$k" 'BEGIN { exit !(k+0 <= 0.005) }' \
                && pass "D1 the single-exchange wire stays within the wire's 0.005 KLD limit ($k)" \
                || fail "D1 the single-exchange wire reads mean KLD $k against ce (> 0.005)"
        else
            fail "D1 the q8ce-vs-ce KLD run failed"
        fi
        if out="$(kld d2-q8off-vs-ce "$BASE_2DEV_CE" "$ARM_ENV_Q8OFF" "$DEVICE2")"; then
            note "q8ce two phase       vs ce: mean KLD ${out% *}  same top p ${out#* } %"
            pass "D2 the two-phase wire's cost against ce recorded"
        else
            fail "D2 the two-phase-vs-ce KLD run failed"
        fi
    else
        skip "D1/D2 KLD vs ce (--skip-kld)"
    fi
    # D3: pp2048, one run per arm, csv parsed.  -r 3, and the box must be idle (this arm is exclusive).
    bench_ts() { # tag env  -> "<avg t/s> <stddev>"
        local tag="$1" env="$2" log="$KEEPOUT/bench-$1.jsonl"
        # shellcheck disable=SC2086
        env HIP_VISIBLE_DEVICES="$DEVICE2" ROCBLAS_USE_HIPBLASLT=0 $env \
            timeout 3600 "$BENCH" -m "$MODEL" -p 2048 -n 0 -b 2048 -ub 2048 \
                -ngl 99 -sm tensor -fa on -t "$THREADS" -r 3 -o jsonl >"$log" 2>"$KEEPOUT/bench-$1.err"
        if [ $? -ne 0 ]; then
            echo ""
            return 1
        fi
        # jsonl, one object per test: take the pp2048/tg0 row's avg_ts.  NOT the csv: its `gpu_info` field holds a
        # comma, so a naive -F',' split shifts every column after it and reads the wrong number (measured).
        python3 - "$log" <<'PY'
import json, sys
for line in open(sys.argv[1]):
    line = line.strip()
    if not line:
        continue
    d = json.loads(line)
    if int(d.get("n_prompt", 0)) == 2048 and int(d.get("n_gen", 1)) == 0:
        print("%s %s" % (d.get("avg_ts", ""), d.get("stddev_ts", "")))
        break
PY
    }
    declare -A ts=()
    for arm in ce q8 q8off; do
        case "$arm" in
            ce)    envs="$ARM_ENV_CE" ;;
            q8)    envs="$ARM_ENV_Q8" ;;
            q8off) envs="$ARM_ENV_Q8OFF" ;;
        esac
        if out="$(bench_ts "$arm" "$envs")" && [ -n "$out" ]; then
            ts[$arm]="${out% *}"; sd="${out#* }"
            label="$([ "$arm" = ce ] && echo 'ce (lossless bf16 wire)' || { [ "$arm" = q8 ] && echo 'q8ce single exchange' || echo 'q8ce two phase (AR_CE_SINGLE=0)'; })"
            printf '  pp2048  2 ranks  %-32s %8.2f +- %s t/s\n' "$label" "${ts[$arm]}" "$sd"
        else
            fail "D3 llama-bench pp2048 arm '$arm' failed (see $KEEPOUT/bench-$arm.err)"
        fi
    done
    if [ -n "${ts[ce]:-}" ] && [ -n "${ts[q8]:-}" ]; then
        awk -v a="${ts[q8]}" -v b="${ts[ce]}" 'BEGIN { printf "        single exchange vs ce: %+.1f %%\n", (a/b-1)*100 }'
        if [ -n "${ts[q8off]:-}" ]; then
            awk -v a="${ts[q8]}" -v b="${ts[q8off]}" 'BEGIN { printf "        single exchange vs two phase: %+.1f %%\n", (a/b-1)*100 }'
        fi
        pass "D3 pp2048 measured per arm (release gate table)"
    fi
fi

# ---------------------------------------------------------------------------
# the kernel journal, over this gate's own window
# ---------------------------------------------------------------------------
if [ "$FAULTS" = 1 ] && [ -x "$REPO_DIR/scripts/check-gpu-faults.sh" ]; then
    echo
    since_args=()
    [ -n "$t0" ] && since_args=(--since "$t0")
    if "$REPO_DIR/scripts/check-gpu-faults.sh" "${since_args[@]}" --quiet; then
        pass "kernel journal clean since ${t0:-start}"
    else
        fail "the kernel journal reports a GPU fault since ${t0:-start}"
    fi
fi

echo
if [ "$FAIL" -eq 0 ]; then
    if [ "$SKIPPED" -gt 0 ]; then
        echo "==> PASS (INCOMPLETE): $CHECKS checks, $SKIPPED SKIPPED -- this is NOT a full gate run"
    else
        echo "==> PASS: $CHECKS/$CHECKS checks"
    fi
    [ "${KEEP:-0}" = 1 ] && echo "    logs kept in $KEEPOUT"
    exit 0
fi
echo "==> FAIL: $FAIL of $CHECKS checks failed ($SKIPPED skipped)" >&2
echo "    logs in $KEEPOUT (set KEEP=1 to keep them on success too)" >&2
KEEP=1
exit 1
