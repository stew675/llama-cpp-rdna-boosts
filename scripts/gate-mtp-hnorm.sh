#!/usr/bin/env bash
# qwen4exp MTP h-norm FORM gate (`LLAMA_MTP_HNORM_GROUPED`, GitHub issue #454).
#
# WHY THIS EXISTS
#   The MTP head's hidden-state norm has two defensible forms and the delivery ships the GROUPED one by default
#   (r461), keeping upstream's whole-width form behind a kill switch:
#     * the GROUPED form, the DEFAULT: one RMS per hyper-connection stream, then the `[hc_dim]` gamma over the
#       flattened row -- `build_hc_mix`'s normalisation of a hyper-connection input;
#     * the WHOLE-WIDTH form, `LLAMA_MTP_HNORM_GROUPED=0`: one RMS over the full `hc*n_embd` row, then the same
#       gamma -- upstream 0a069810e / #33778, the form vLLM and SGLang use.  It was the delivery's default from
#       r450 (D203) until r461.
#   Neither form is a bug: which one wins is a property of the HEAD FILE, so the choice is a default plus a kill
#   switch, never a correctness switch.  The r461 measurement (issue #454, @briansp2020's report and this box's
#   four-axis arms) reads the grouped form ahead on both heads available here; their older Qwen4 head preferred
#   upstream's form, which is why the kill switch exists at all.
#
#   What must stay true, and what nothing else checks:
#     * the DEFAULT run is the GROUPED arm and the kill switch really restores upstream's whole-width form
#       (otherwise the default silently drifts back, or the switch is dead code);
#     * NEITHER form can move the target's text.  The norm is on the DRAFT's own input, so a different form only
#       proposes different drafts and the target verifies every token -- but a text arm is the only thing that can
#       catch a graph that wired the norm into the target by mistake, and `--spec-type none` is the reference;
#     * the two forms must not propose the same drafts, so their draft acceptance numbers must differ.  Without
#       this check two dead arms read one text and pass.
#
# WHAT IT CHECKS
#   HARD  * no arm aborts (GGML_ASSERT / terminate / segfault / ROCm error), and scripts/check-gpu-faults.sh reads
#           the kernel journal clean over this gate's own window (skipped with --no-faults)
#   HARD  * the DEFAULT arm's `-lv 4` log says `the GROUPED per-stream form`, and the `LLAMA_MTP_HNORM_GROUPED=0`
#           arm's says `the WHOLE-WIDTH form`, per model
#   HARD  * `--spec-type none` == the default form == the kill-switch form, greedy text byte-identical per model,
#           with no `-lv` on a text arm (AGENTS.md's `-lv` table)
#   HARD  * the two forms' draft acceptance rates differ (non-vacuity).  Which is higher is NOT gated: it belongs
#           to the head file
#   INFO  generation t/s per arm, so the form's cost on this platform is visible in the record (not gated)
#
#   A model that does not reach the MTP graph (no usable `nextn` head) is SKIPped rather than passed vacuously:
#   the gate refuses a run whose census never printed the draft statistics.
#
# Usage:
#   ./gate-mtp-hnorm.sh [--keep] [--no-faults] [--devices 0,1,2] [--model GGUF] [--model-add GGUF]
#
# Environment:
#   LLAMA_CLI       llama-cli binary  (default: ~/llama.cpp/build-rocm/bin/llama-cli)
#   MODEL           first model       (default: Qwen4-35B-A3B Q8_0 on this box)
#   MODELS_EXTRA    extra models, space separated (each must carry an MTP head)
#   MTP             --spec-draft-model for every arm (an external head GGUF, e.g. Flash-Next's)
#   PROMPT          prose prompt      (default: prompts/prose-rdna-boosts.txt, sha256-pinned there)
#   NGEN            generated tokens  (default: 300; a draft-acceptance reading needs a few hundred rounds)
#   CTX             -c                (default: 32768)
#   NMAX            --spec-draft-n-max (default: 3; the purity promise holds to 7)
#   DEVICES         HIP_VISIBLE_DEVICES (default: 0,1,2, i.e. the tensor split the form was measured on)
#   EXTRA           extra llama-cli args (e.g. "--n-cpu-moe 40 --limit-host-experts mirror")
#
# Exit: 0 = PASS, 1 = FAIL (gate), 2 = usage/prerequisite error, 3 = SKIP (no model reached the MTP graph).
set -uo pipefail

REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
LLAMA_CLI="${LLAMA_CLI:-$HOME/llama.cpp/build-rocm/bin/llama-cli}"
MODELS=("${MODEL:-/llm/models/Qwen4/35B-A3B/Q8_0/Qwen4-35B-A3B-Q8_0-00001-of-00002.gguf}")
for m in ${MODELS_EXTRA:-}; do MODELS+=("$m"); done
MTP="${MTP:-}"
PROMPT="${PROMPT:-$REPO_DIR/prompts/prose-rdna-boosts.txt}"
NGEN="${NGEN:-300}"
CTX="${CTX:-32768}"
NMAX="${NMAX:-3}"
DEVICES="${DEVICES:-0,1,2}"
EXTRA="${EXTRA:-}"
KEEP=0
FAULTS=1
while [ $# -gt 0 ]; do
    case "$1" in
        --keep)      KEEP=1; shift ;;
        --no-faults) FAULTS=0; shift ;;
        --devices)   DEVICES="$2"; shift 2 ;;
        --model)     MODELS=("$2"); shift 2 ;;
        --model-add) MODELS+=("$2"); shift 2 ;;
        -h|--help)   sed -n '2,/^set -uo pipefail/p' "$0" | sed '$d'; exit 0 ;;
        *) echo "unknown argument: $1" >&2; exit 2 ;;
    esac
done

[ -x "$LLAMA_CLI" ] || { echo "ERROR: no llama-cli at $LLAMA_CLI" >&2; exit 2; }
[ -f "$PROMPT" ]    || { echo "ERROR: no prompt at $PROMPT" >&2; exit 2; }
for m in "${MODELS[@]}"; do
    [ -f "$m" ] || { echo "ERROR: no model at $m" >&2; exit 2; }
done
[ -z "$MTP" ] || [ -f "$MTP" ] || { echo "ERROR: no draft head at $MTP" >&2; exit 2; }

WORK="$(mktemp -d "${TMPDIR:-/tmp}/gate-mtp-hnorm.XXXXXX")"
cleanup() { if [ "$KEEP" = 1 ]; then echo "kept: $WORK"; else rm -rf "$WORK"; fi; }
trap cleanup EXIT

FAILS=0
fail() { echo "  FAIL  $*"; FAILS=$((FAILS + 1)); }
pass() { echo "  ok    $*"; }
info() { echo "  info  $*"; }

GROUP_LINE='the GROUPED per-stream form'
WIDE_LINE='the WHOLE-WIDTH form'
start_ts=$(date '+%Y-%m-%d %H:%M:%S')

text_of() { "$REPO_DIR/scripts/extract-generated.py" "$1"; }
acc_of()  { grep -oE 'draft acceptance = [0-9.]+' "$1" | tail -1 | awk '{print $4}'; }
gen_of()  { grep -oE 'Generation: +[0-9.]+ t/s' "$1" | tail -1 | grep -oE '[0-9.]+'; }

seen_models=0
for model in "${MODELS[@]}"; do
    tag="$(basename "$model" | sed 's/\.gguf$//; s/-00001-of-00002//')"
    echo "== $tag"

    BASE=(--model "$model" --fit off -ngl all -sm tensor -c "$CTX" -b 1024 -ub 1024
          -ctk bf16 -ctv bf16 --temp 0 --seed 42 --single-turn --no-display-prompt
          --spec-draft-n-max "$NMAX" --load-mode dio)
    [ -n "$MTP" ] && BASE+=(--spec-draft-model "$MTP")
    [ -n "$EXTRA" ] && BASE+=($EXTRA)

    run_arm() { # $1 = log, $2 = spec-type, $3 = form (default|wide), $4 = lv
        local log="$1" spec="$2" form="$3" lv="$4"
        local -a lv_args=()
        [ "$lv" = 4 ] && lv_args=(-lv 4)
        if [ "$form" = wide ]; then
            HIP_VISIBLE_DEVICES="$DEVICES" LLAMA_MTP_HNORM_GROUPED=0 \
                "$LLAMA_CLI" "${BASE[@]}" "${lv_args[@]}" \
                --spec-type "$spec" --prompt "$(cat "$PROMPT")" > "$log" 2>&1
        else
            env -u LLAMA_MTP_HNORM_GROUPED HIP_VISIBLE_DEVICES="$DEVICES" \
                "$LLAMA_CLI" "${BASE[@]}" "${lv_args[@]}" \
                --spec-type "$spec" --prompt "$(cat "$PROMPT")" > "$log" 2>&1
        fi
        if grep -qiE 'GGML_ASSERT|terminate called|Segmentation fault|ROCm error|HIP error' "$log"; then
            fail "an arm aborted ($log)"
            return 1
        fi
        return 0
    }

    run_arm "$WORK/$tag-plain.log"  none       default 0 || continue
    run_arm "$WORK/$tag-def.log"    draft-mtp  default 0 || continue
    run_arm "$WORK/$tag-wide.log"   draft-mtp  wide    0 || continue
    run_arm "$WORK/$tag-def.cen"    draft-mtp  default 4 || continue
    run_arm "$WORK/$tag-wide.cen"   draft-mtp  wide    4 || continue

    # the drafter must have RUN before any arm is graded: a model that cannot draft (no `nextn` head, or an
    # external head that does not belong to it) produces no draft statistics and no footer, and grading it would
    # report a form failure for a harness setup mistake
    acc_def=$(acc_of "$WORK/$tag-def.cen")
    acc_wide=$(acc_of "$WORK/$tag-wide.cen")
    if [ -z "$acc_def" ] || [ -z "$acc_wide" ]; then
        echo "  SKIP  $tag: the MTP drafter never ran (no draft statistics) -- point MODEL at a model with an MTP head"
        continue
    fi
    seen_models=$((seen_models + 1))

    ok_all=1
    h_plain=$(text_of "$WORK/$tag-plain.log")
    h_def=$(text_of   "$WORK/$tag-def.log")
    h_wide=$(text_of  "$WORK/$tag-wide.log")
    if [ "$h_plain" = "$h_def" ] && [ "$h_def" = "$h_wide" ]; then
        pass "plain == default (grouped) == kill switch (whole-width): $h_plain"
    else
        fail "the target's text moved: plain $h_plain, default $h_def, whole-width $h_wide"
        ok_all=0
    fi

    if grep -qF "$GROUP_LINE" "$WORK/$tag-def.cen"; then
        pass "the DEFAULT arm is the grouped form (census)"
    else
        fail "the DEFAULT arm is not the grouped form -- the default drifted"
        ok_all=0
    fi
    if grep -qF "$WIDE_LINE" "$WORK/$tag-wide.cen"; then
        pass "LLAMA_MTP_HNORM_GROUPED=0 restored upstream's whole-width form (census)"
    else
        fail "LLAMA_MTP_HNORM_GROUPED=0 did not reach the whole-width form -- the kill switch is dead code"
        ok_all=0
    fi

    gen_def=$(gen_of "$WORK/$tag-def.log")
    gen_wide=$(gen_of "$WORK/$tag-wide.log")
    gen_plain=$(gen_of "$WORK/$tag-plain.log")
    if awk -v a="$acc_def" -v b="$acc_wide" 'BEGIN { exit (a == b) ? 0 : 1 }'; then
        fail "both forms read the same draft acceptance ($acc_def): the arm is vacuous"
        ok_all=0
    else
        pass "draft acceptance moves between the forms: grouped $acc_def, whole-width $acc_wide"
    fi
    info "generation t/s (not gated): plain ${gen_plain:-?}, grouped ${gen_def:-?}, whole-width ${gen_wide:-?}"
done

if [ "$seen_models" = 0 ]; then
    echo "SKIP: no model reached the MTP draft graph -- this gate refuses to pass vacuously" >&2
    exit 3
fi

if [ "$FAILS" != 0 ]; then
    echo "FAIL: $FAILS check(s) failed"
    exit 1
fi

if [ "$FAULTS" = 1 ] && [ -x "$REPO_DIR/scripts/check-gpu-faults.sh" ]; then
    if ! "$REPO_DIR/scripts/check-gpu-faults.sh" --since "$start_ts" > "$WORK/faults.txt" 2>&1; then
        echo "FAIL: a real GPU fault was logged during this gate:"
        sed 's/^/  /' "$WORK/faults.txt"
        exit 1
    fi
    pass "no GPU fault in the kernel journal over this gate's window"
fi

echo "PASS: $seen_models model(s) -- the grouped form is the default, the kill switch restores upstream's, and neither moves the text"
exit 0
