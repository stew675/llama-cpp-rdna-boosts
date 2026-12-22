#!/usr/bin/env bash
# The MoE weighted-reduction arithmetic + fold-precedence gate (block 10, r324, contributor PR #335).
#
# WHY THIS EXISTS
#   The expert weighted reduction has TWO implementations of one arithmetic, and a precedence rule between the
#   reduction's own fold and the MUL-only down fold:
#     * the standalone `moe_weighted_reduction_f32_vec4` / `_f32` kernels (the prefill/verify band, and every
#       shape the fold declines), and
#     * `mul_mat_vec_q_moe`'s fold (`fusion.red_dst`), where the last expert lane of a row block sums the block's
#       rows so the down `MUL_MAT_ID` and the reduction are ONE launch.
#   Both used to contract `sum + (x * scale) * w` into an fma, which no unfused graph does -- so both differed
#   from the graph's MUL / VIEW / ADD chain at rounding level, and the delivery's MoE decode text was NOT the
#   chain's text (measured on qwen35moe / qwen3moe / gemma4).  They are now both exact (`#pragma clang fp
#   contract(off)`) behind ONE knob, and the reduction fold takes precedence over the MUL-only fold instead of
#   being disqualified by it.  Three properties make this ungatable by anything else:
#     * `test-backend-ops` dispatches each op against a FLOAT reference and never goes through the fusion
#       dispatcher, so it cannot see WHICH path ran, and it cannot see the fold at all;
#     * the coherence text arms alone cannot attribute a difference -- the two arithmetics can agree on one
#       prompt by luck, and the precedence swap moves no token on a shape where the fold already ran -- so the
#       arms need a CENSUS to be non-vacuous;
#     * the pairing is a documented correctness contract (`ENVIRONMENT.md`: the fold computes "in
#       `moe_weighted_reduction`'s own order **and expression**").  Two independent knobs would let the fold and
#       the kernel it replaces disagree, and a bisect would blame the wrong one -- which is why there is one.
#
# WHAT IT CHECKS (one binary, env-gated arms)
#   A. MECHANISM.  `GGML_CUDA_MWR_DEBUG=1` names the arithmetic (`MWR EXACT exact|contracted`) and every decision
#      (`MWR FOLD`, `MWR FOLD ASIDE`, `MWR FOLD DECLINE`, plus the pre-existing `MWR FUSED` for the standalone
#      kernel).  The DEFAULT arm must read `exact`, `MWR FOLD >= 1`, `MWR FOLD ASIDE == MWR FOLD` (every site the
#      fold serves has the MUL-only fold stepping back for it) and `MWR FOLD DECLINE == 0` (the serve predicate
#      refused nothing on a model whose n_embd is inside the counter span).  `GGML_CUDA_MWR_FOLD_FIRST=0` must
#      read `ASIDE == 0` with FEWER `FOLD` lines -- the old precedence, proven rather than assumed.
#   B. THE ARITHMETIC (the claim).  Four same-seed greedy text arms on the MoE model:
#        unfused    = GGML_CUDA_DISABLE_MOE_DOWN_FOLD=1 GGML_CUDA_MWR_FOLD=0 GGML_CUDA_DISABLE_MWR=1
#                     GGML_CUDA_DISABLE_FUSED_ADDMUL=1  (the graph's own MUL / VIEW / ADD chain: THE ORACLE)
#        default    must EQUAL `unfused`.
#                   SPREAD-AWARE (`TODO` #412): `default == unfused` is a PURITY claim between two
#                   implementations, so the arm under test gets ONE run and the ORACLE gets `REPEATS` re-runs on
#                   a mismatch -- it passes iff its text is one of the oracle's basins.  Weak is still not
#                   enough on its own: the KLD point in arm E is the arithmetic's real oracle.
#        before     = GGML_CUDA_MWR_EXACT=0 GGML_CUDA_MWR_FOLD_FIRST=0 must EQUAL the recorded `BEFORE_HASH`
#                   -- the two kill switches together are a stable, distinct, reproducible text.  The anchor is the
#                   PRE-FOLD-ARITHMETIC reference and it was RE-BASELINED AT r382 (2026-11-29): it was recorded at
#                   r323 and the arm's text legitimately moved over the ~59 revisions in between, so a text
#                   equality against r323 could no longer hold on any build (the pristine r382 reference reads the
#                   new value too).  See `record:` below for the evidence that this is an aged anchor and not a
#                   broken revert -- and note that the revert's REAL claim is carried by the checks around it:
#                   `default == unfused` (the fold is bit-identical to the chain it replaces) and
#                   `contracted != default` (the knob is live).  This arm is the regression detector on top.
#        contracted = GGML_CUDA_MWR_EXACT=0 alone must DIFFER from `default`: the sum really moves with the knob,
#                   so the equality above is not passing on a knob that does nothing.
#      `before != default` is the non-vacuity check: a shape on which the two arithmetics agree reads one hash
#      four times and every equality passes for free.
#   C. INERTNESS.  A DENSE model (no MoE op at all) must read the same text in the default and the kill-switch
#      arms -- the change is unreachable there, and a difference would mean it reached something it should not.
#      Spread-aware like B (`TODO` #412): the dense DEFAULT arm is the reference for this pair, and D (the
#      host-expert shape) and F (the scaled down) use their UNFUSED arm the same way.  The recorded `BEFORE_HASH`
#      anchor in B is the one arm that cannot be basin-compared (a recorded constant cannot be re-run): if it ever
#      moves, the honest answers are "bisect the unfused path" or "deliberately re-baseline", which is what its
#      failure message says.
#   D. THE HOST-EXPERT SHAPE.  The decode MoE down fold is one of the gate-less `moe_cache_fusion_serve()` call
#      sites (GREEDY-PURITY.md §101), so `default == unfused` runs once more on a `-ncmoe` host-expert config
#      with the residency prior and the BLAS library pinned -- without both pins that shape is not an oracle
#      (INVARIANTS.md r44/r310, GREEDY-PURITY.md §89).
#   F. THE SCALED DOWN (issue #408).  A model whose down projection carries a weight scale (`ffn_down_exps.scale`:
#      every gemma4 MoE quant here) folds the same reduction over an output the graph would have scaled with an
#      in-place post-pass, so the fold owes that operand itself.  `default == unfused` runs again on that model,
#      and the census must name the scale form (`MRW FOLD <name> (weight scale: per-expert)`) -- without that
#      line the arm is vacuous, because a scale-free model reads the same text on a fold that drops the scale
#      only when the scale is 1.0 (it is not: gemma4's is 0.98..1.02 per expert, and dropping it moved decode
#      PPL by 25 %).  This shape is the ONLY one of the delivery's models on which the fold's operand exists.
#   E. THE PREFILL POINT (only with `--kld`).  `gate-prefill-logits.sh --ab "<the unfused env>"` at `-ub 512`
#      must read mean KLD 0.000000 / same-top-p 100.000 %: the standalone kernels ARE the prefill path, and this
#      is the instrument that sees a uniform prefill shift the coherence arms cannot.
#   A GPU-fault scan over this gate's own window closes it (`scripts/check-gpu-faults.sh --since`).
#
#   NOT covered: a warp-64 device (CDNA -- `mwr_fold_serve_ok()`'s first condition, which is why the fold
#   DECLINES there instead of mis-serving), a model with n_embd above 2*GGML_CUDA_MOE_RED_CNT-2 = 8190, an
#   `ne[3] != 1` graph, and every non-AMD backend (nvcc ignores the pragma, so both variants compile to the
#   contracted one there and the precedence default is OFF outside `GGML_USE_HIP` by design).  The `MWR FOLD
#   DECLINE` assertion is the check that would catch a regression in the first three; on this box it can only
#   prove that nothing is refused.
#
# Usage:
#   ./gate-mwr-exact.sh [--kld] [--no-faults]
# Environment:
#   BUILD_DIR      llama.cpp build tree        (default: ~/llama.cpp/build-rocm)
#   LLAMA_CLI      llama-cli                   (default: $BUILD_DIR/bin/llama-cli)
#   MODEL          MoE model                   (default: Qwen3.6-35B-A3B UD-Q4_K_M)
#   DENSE_MODEL    dense model (inertness arm) (default: Qwen3.5-4B Q8_0)
#   PROMPT         prompt file                 (default: prompts/prose-rdna-boosts.txt)
#   NGEN           generated tokens            (default: 256)
#   CTX            context size (>= the prompt + NGEN; the shipped prompt is ~5246 tokens)  (default: 8192)
#   GPU            HIP_VISIBLE_DEVICES         (default: 0)
#   NCMOE          --n-cpu-moe, host-expert arm(default: 40)
#   BEFORE_HASH    the pre-fold-arithmetic text anchor (default: 175fec3fe943, see `record:` below)
#   SCALED_MODEL   a MoE model whose down carries a weight scale (arm F; skipped when absent)
#                                              (default: gemma4 26B-A4B QAT UD-Q4_K_XL)
#   KEEPOUT        log dir                     (default: mktemp -d)
#   TIME_LIMIT     per llama-cli timeout       (default: 1800)
#
# record: BEFORE_HASH 175fec3fe943 (885 chars) = Qwen3.6-35B-A3B UD-Q4_K_M, prompts/prose-rdna-boosts.txt,
#         -n 256, --seed 42 --temp 0, 1 GPU, ROCBLAS_USE_HIPBLASLT=0, **r590** (re-measured 2026-12-22 while
#         reviewing PR #601 / r591).  RE-BASELINED at r591 from 7bc800478d8e (877 chars, r487): the stock r590
#         build (`9bb833378`, tree `02583055faddabba762c6cfd6025ef18a80206bc`) reads 175fec3fe943 on this arm AND
#         `b3a7772c21b4` on the default arm, the same texts the r591 tree reads, so the move is NOT the PR #601
#         folds (the gate's `default == unfused` arm passes on both trees).  The r591 review's evidence:
#           * stock r590 and the r591 tree both read before=175fec3fe943 / default=b3a7772c21b4, so this change
#             moved nothing on the arm;
#           * `default == unfused` (990 chars b3a7772c21b4) passes on the same runs, i.e. the fold is still
#             bit-identical to the chain it replaces;
#           * `GGML_CUDA_MWR_EXACT=0` alone reads 660938b3dbcd != default (the knob is live);
#           * the dense model (1160 chars 18d8b09cd3d3) is unmoved;
#           * arms D (990 chars b3a7772c21b4) and F (975 chars 6aa9a8265ab2) still read default == unfused;
#           * the census still reads exact, fold=163 aside=163 decline=0, and FOLD_FIRST=0 fold=0 aside=0.
#         The aged anchors between r487 and r590 are from later delivery changes (numerics/folds already shipped
#         after r487), not the r591 fold; no unfused-path change was found or claimed.
#         The r487 record, kept for the archive:
#         BEFORE_HASH 7bc800478d8e (877 chars) = Qwen3.6-35B-A3B UD-Q4_K_M, prompts/prose-rdna-boosts.txt,
#         -n 256, --seed 42 --temp 0, 1 GPU, ROCBLAS_USE_HIPBLASLT=0, **r487**.  RE-BASELINED 2026-12-11 from
#         d6c6f8229956 (862 chars) by the r487 ROUTER fix, and BISECTED rather than assumed: the pre-fix build of
#         the same tree (the `wt_sum` butterfly restored, nothing else) reads d6c6f8229956 again and the whole
#         gate PASSES on it, so the mover is the fused top-k MoE router's gating-weight summation reaching this
#         arm's arithmetic through the model's expert path -- a router fix legitimately moves a MoE text anchor
#         (`WORKLOG.md` 261211.016).  The same evidence the r382 re-baseline required was re-checked here:
#           * the arm's output is coherent text (877 chars), not degraded;
#           * `default == unfused` (656524bf0387) still passes on the same runs, i.e. the fold is still
#             bit-identical to the chain it replaces;
#           * the dense model (18d8b09cd3d3) is unmoved, so the change is the MoE path and not the fold machinery;
#           * arms E (host-expert, 656524bf0387) and F (scaled down, 8f02ded919ca) still read
#             `default == unfused`.
#         The older record, kept for the archive:
#         -n 256, --seed 42 --temp 0, 1 GPU, ROCBLAS_USE_HIPBLASLT=0, **r382** (build a3ca9de0a).
#         RE-BASELINED 2026-11-29 (patch-restructure, TODO #399) from bd111389f051, which was recorded at r323
#         (build bdd7fc6ee).  Why: the arm read d6c6f8229956 on every build tested, INCLUDING the pristine r382
#         reference measured directly (`bin-r382-ref`), so the anchor had aged -- the pre-fold-arithmetic text
#         moved somewhere in the ~59 revisions between r323 and r382, through changes that are not under test here.
#         Evidence it is an aged anchor and not a broken revert, all re-checked at the re-baseline:
#           * the arm's output is COHERENT text (a normal greedy continuation of the prompt, 862 chars), not
#             degraded output:
#           * `default == unfused` passes on the same runs (the fold is bit-identical to the chain it replaces);
#           * `contracted (EXACT=0 alone) != default` passes (the arithmetic knob is live, so the revert is real);
#           * the census still reads `fold=163 aside=163 decline=0` -- the fold serves exactly what the MUL-only
#             fold steps back for, and the two switches take the fold away (fold=0 aside=0).
#         A future move means one of two things, and they are not the same: a REAL change to the unfused path (then
#         this is a finding, bisect it) or a re-baseline this script owed (then re-record here with the same
#         evidence).  Never re-record to make a moved hash pass.
#
# Exit: 0 PASS, 1 FAIL, 2 usage/prerequisite error.
set -uo pipefail

REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
. "$(dirname "${BASH_SOURCE[0]}")/textbasin.sh"
BUILD_DIR="${BUILD_DIR:-$HOME/llama.cpp/build-rocm}"
LLAMA_CLI="${LLAMA_CLI:-$BUILD_DIR/bin/llama-cli}"
MODEL="${MODEL:-/llm/models/Qwen3.6/35B-A3B/Q4_K_M/Qwen3.6-35B-A3B-UD-Q4_K_M.gguf}"
DENSE_MODEL="${DENSE_MODEL:-/llm/models/Qwen3.5/4B/Q8_0/Qwen3.5-4B-Q8_0.gguf}"
SCALED_MODEL="${SCALED_MODEL:-/llm/models/Gemma4/26B-A4B-QAT/gemma-4-26B-A4B-it-qat-UD-Q4_K_XL.gguf}"
PROMPT="${PROMPT:-$REPO_DIR/prompts/prose-rdna-boosts.txt}"
NGEN="${NGEN:-256}"
REPEATS="${REPEATS:-3}"   # the ORACLE arm's basin budget on a text mismatch (`TODO` #412, textbasin.sh)
CTX="${CTX:-8192}"
GPU="${GPU:-0}"
NCMOE="${NCMOE:-40}"
BEFORE_HASH="${BEFORE_HASH:-175fec3fe943}"
KEEPOUT="${KEEPOUT:-$(mktemp -d)}"
TIME_LIMIT="${TIME_LIMIT:-1800}"
DO_KLD=0
FAULTS=1
for a in "$@"; do
    case "$a" in
        --kld)        DO_KLD=1 ;;
        --no-faults)  FAULTS=0 ;;
        -h|--help)    sed -n '2,/^set -uo/p' "$0" | sed 's/^# \{0,1\}//; /^set -uo/d'; exit 0 ;;
        *) echo "usage: $0 [--kld] [--no-faults]" >&2; exit 2 ;;
    esac
done

fails=0
fail() { echo "FAIL: $*"; fails=$((fails + 1)); }
note() { echo "    $*"; }

# the unfused graph: every delivery fusion of the MoE down / weighted reduction off, so the graph's own
# MUL -> VIEW -> ADD chain runs.  This is the oracle every equality below is graded against.
UNFUSED="GGML_CUDA_DISABLE_MOE_DOWN_FOLD=1 GGML_CUDA_MWR_FOLD=0 GGML_CUDA_DISABLE_MWR=1 GGML_CUDA_DISABLE_FUSED_ADDMUL=1"
# the pre-fold arithmetic AND precedence together: the two kill switches must reproduce the recorded anchor
# (BEFORE_HASH -- re-baselined at r382; see `record:` in the header for what that anchor is and is not)
BEFORE="GGML_CUDA_MWR_EXACT=0 GGML_CUDA_MWR_FOLD_FIRST=0"

GATE_SINCE_TS="$(date -d '-1 second' '+%Y-%m-%d %H:%M:%S' 2>/dev/null || true)"

echo "==> MoE weighted-reduction arithmetic + fold precedence (block 10)"
echo "    build=$BUILD_DIR"
echo "    moe  =$MODEL"
echo "    dense=$DENSE_MODEL"
echo "    prompt=$PROMPT (-n $NGEN)"
echo "    logs =$KEEPOUT"
mkdir -p "$KEEPOUT"
[ -x "$LLAMA_CLI" ]   || { echo "FAIL: llama-cli not executable: $LLAMA_CLI" >&2; exit 2; }
[ -f "$MODEL" ]       || { echo "FAIL: model not found: $MODEL" >&2; exit 2; }
[ -f "$DENSE_MODEL" ] || { echo "FAIL: dense model not found: $DENSE_MODEL" >&2; exit 2; }
[ -f "$PROMPT" ]      || { echo "FAIL: prompt not found: $PROMPT" >&2; exit 2; }

extract() { # <log> -> "<chars> <sha>" of the generated text, via the delivery's own extractor
    python3 "$REPO_DIR/scripts/extract-generated.py" "$1" 2>/dev/null |
        sed -n 's/^\([0-9]*\) chars sha=\([0-9a-f]*\)$/\1 \2/p' | head -1
}

# run_arm <name> <gpu> <env K=V list> -- <llama-cli args...>
run_arm() {
    local name="$1" gpu="$2" envs="$3"; shift 3
    [ "${1:-}" = "--" ] && shift
    # shellcheck disable=SC2086  # $envs is an intended word-split K=V list
    env $envs HIP_VISIBLE_DEVICES="$gpu" timeout "$TIME_LIMIT" "$LLAMA_CLI" "$@" > "$KEEPOUT/$name.log" 2>&1
    return $?
}

# the census kinds are counted separately: "MWR FOLD " is a prefix of the two qualifiers, so subtract them.
c_count() { grep -cF -- "$2" "$1" 2>/dev/null || true; }

TEXT_ARGS=(-m "$MODEL" -ngl 99 -fa 1 -c "$CTX" -f "$PROMPT" -n "$NGEN" --seed 42 --temp 0
           -t 8 --no-display-prompt --single-turn)

# ---------------------------------------------------------------- A. the mechanism
echo
echo "==> A. the census: which arithmetic, and which fold ran"
run_arm cen_default "$GPU" "GGML_CUDA_MWR_DEBUG=1" -- "${TEXT_ARGS[@]}" -lv 4
run_arm cen_first0  "$GPU" "GGML_CUDA_MWR_DEBUG=1 GGML_CUDA_MWR_FOLD_FIRST=0" -- "${TEXT_ARGS[@]}" -lv 4
run_arm cen_exact0  "$GPU" "GGML_CUDA_MWR_DEBUG=1 GGML_CUDA_MWR_EXACT=0" -- "${TEXT_ARGS[@]}" -lv 4

arm_def="$(sed -n 's/^.*MWR EXACT \([a-z]*\).*$/\1/p' "$KEEPOUT/cen_default.log" | head -1)"
arm_old="$(sed -n 's/^.*MWR EXACT \([a-z]*\).*$/\1/p' "$KEEPOUT/cen_first0.log"  | head -1)"
arm_ctr="$(sed -n 's/^.*MWR EXACT \([a-z]*\).*$/\1/p' "$KEEPOUT/cen_exact0.log"  | head -1)"
fold_all="$(c_count "$KEEPOUT/cen_default.log" 'MWR FOLD ')"
fold_asd="$(c_count "$KEEPOUT/cen_default.log" 'MWR FOLD ASIDE ')"
fold_dec="$(c_count "$KEEPOUT/cen_default.log" 'MWR FOLD DECLINE ')"
fold_def=$(( ${fold_all:-0} - ${fold_asd:-0} - ${fold_dec:-0} ))
fold_all0="$(c_count "$KEEPOUT/cen_first0.log" 'MWR FOLD ')"
fold_asd0="$(c_count "$KEEPOUT/cen_first0.log" 'MWR FOLD ASIDE ')"
fold_def0=$(( ${fold_all0:-0} - ${fold_asd0:-0} ))
note "default      : arithmetic=${arm_def:-<none>} fold=$fold_def aside=$fold_asd decline=$fold_dec"
note "FOLD_FIRST=0 : arithmetic=${arm_old:-<none>} fold=$fold_def0 aside=$fold_asd0"
note "EXACT=0      : arithmetic=${arm_ctr:-<none>}"

if [ -z "${arm_def:-}" ]; then
    fail "no 'MWR EXACT' census line: the run never reached the reduction (a MoE model? is GGML_CUDA_MWR_DEBUG honoured?)"
else
    [ "$arm_def" = exact ] || fail "the default arm's arithmetic is '$arm_def', not 'exact' (is GGML_CUDA_MWR_EXACT set in the environment?)"
fi
# FOLD_FIRST only moves the precedence: the arithmetic must stay exact in that arm
[ "${arm_old:-}" = exact ] || fail "GGML_CUDA_MWR_FOLD_FIRST=0 changed the ARITHMETIC (read '${arm_old:-<none>}', want 'exact'): the precedence switch must not touch the sum"
[ "${arm_ctr:-}" = contracted ] || fail "GGML_CUDA_MWR_EXACT=0 did not name the contracted arm (read '${arm_ctr:-<none>}')"
if [ "${fold_def:-0}" -lt 1 ]; then
    fail "MWR FOLD = 0: the reduction fold never served a node, so B and D would compare two unfused graphs (vacuous)"
elif [ "${fold_asd:-0}" -ne "${fold_def:-1}" ]; then
    fail "MWR FOLD ASIDE ($fold_asd) != MWR FOLD ($fold_def): a served site did not have the MUL-only fold step back, or the reverse"
else
    note "all $fold_def folded sites had the MUL-only down fold step back for them"
fi
if [ "${fold_dec:-1}" -ne 0 ]; then
    fail "MWR FOLD DECLINE = $fold_dec: the serve predicate refused a matched node (warp-64 device, n_embd > 8190, non-contiguous down output, or ne[3] != 1)"
fi
if [ "${fold_asd0:-1}" -ne 0 ]; then
    fail "GGML_CUDA_MWR_FOLD_FIRST=0 still stepped aside ($fold_asd0 sites): the kill switch does not restore the old precedence"
elif [ "${fold_def0:-0}" -ge "${fold_def:-1}" ]; then
    fail "GGML_CUDA_MWR_FOLD_FIRST=0 served $fold_def0 sites against $fold_def with it on: the precedence change is inert on this shape"
else
    note "old precedence restored: fold $fold_def0 (was $fold_def), aside $fold_asd0"
fi

# ---------------------------------------------------------------- B. the arithmetic
echo
echo "==> B. same-seed greedy text: the default must reproduce the unfused chain"
run_arm text_unfused "$GPU" "$UNFUSED" -- "${TEXT_ARGS[@]}"
run_arm text_default "$GPU" ""        -- "${TEXT_ARGS[@]}"
run_arm text_before  "$GPU" "$BEFORE" -- "${TEXT_ARGS[@]}"
run_arm text_ctract  "$GPU" "GGML_CUDA_MWR_EXACT=0" -- "${TEXT_ARGS[@]}"
read -r u_chars u_sha < <(extract "$KEEPOUT/text_unfused.log")
read -r y_chars y_sha < <(extract "$KEEPOUT/text_default.log")
read -r b_chars b_sha < <(extract "$KEEPOUT/text_before.log")
read -r c_chars c_sha < <(extract "$KEEPOUT/text_ctract.log")
note "unfused (oracle): ${u_chars:-?} chars ${u_sha:-<none>}"
note "default (exact) : ${y_chars:-?} chars ${y_sha:-<none>}"
note "before (=0,=0)  : ${b_chars:-?} chars ${b_sha:-<none>}   (anchor $BEFORE_HASH)"
note "exact=0 only    : ${c_chars:-?} chars ${c_sha:-<none>}"

if [ -z "${u_sha:-}" ] || [ -z "${y_sha:-}" ]; then
    fail "an arm produced no text (logs: $KEEPOUT/text_*.log)"
else
    # spread-aware: the ORACLE (the unfused chain) gets the repeat budget, the default arm gets one run
    or_n=0
    unfused_again() { # prints one sha of the unfused oracle; non-zero if the arm failed
        or_n=$((or_n + 1))
        run_arm "text_unfused_b$or_n" "$GPU" "$UNFUSED" -- "${TEXT_ARGS[@]}" || return 1
        extract "$KEEPOUT/text_unfused_b$or_n.log" | awk '{print $2}'
    }
    if text_basin_check "default vs unfused" "$u_sha" "$y_sha" "$REPEATS" unfused_again; then
        note "default == unfused chain: the fold is bit-identical to the chain it replaces"
    else
        fail "the default arm does NOT reproduce the unfused chain (default=${y_sha:-none} unfused basins=${TEXTBASIN_BASINS:-$u_sha}): the fold and/or the standalone kernel still contract"
    fi
fi
if [ "$b_sha" != "$BEFORE_HASH" ]; then
    fail "the two kill switches do not reproduce the recorded pre-fold-arithmetic text (read ${b_sha:-none}, anchor $BEFORE_HASH): either the unfused path moved (bisect it) or this anchor needs a deliberate re-baseline (see \`record:\` in the header)"
else
    note "GGML_CUDA_MWR_EXACT=0 GGML_CUDA_MWR_FOLD_FIRST=0 == the anchor (before=$BEFORE_HASH)"
fi
if [ "$b_sha" = "$y_sha" ]; then
    fail "the before and default arms read the same text: this shape cannot see the arithmetic, so every equality above is vacuous"
fi
if [ "$c_sha" = "$y_sha" ]; then
    fail "GGML_CUDA_MWR_EXACT=0 alone changed no token on this shape: the knob is inert here, so the fold's sum is not what this arm measures"
else
    note "GGML_CUDA_MWR_EXACT=0 alone reads its own text: the sum really moves with the knob"
fi

# ---------------------------------------------------------------- C. dense inertness
echo
echo "==> C. a dense model must not move (the change is unreachable there)"
DENSE_ARGS=(-m "$DENSE_MODEL" -ngl 99 -fa 1 -c "$CTX" -f "$PROMPT" -n "$NGEN" --seed 42 --temp 0
            -t 8 --no-display-prompt --single-turn)
run_arm dense_default "$GPU" ""        -- "${DENSE_ARGS[@]}"
run_arm dense_before  "$GPU" "$BEFORE" -- "${DENSE_ARGS[@]}"
read -r d1_chars d1_sha < <(extract "$KEEPOUT/dense_default.log")
read -r d2_chars d2_sha < <(extract "$KEEPOUT/dense_before.log")
note "dense default: ${d1_chars:-?} chars ${d1_sha:-<none>}"
note "dense before : ${d2_chars:-?} chars ${d2_sha:-<none>}"
if [ -z "${d1_sha:-}" ] || [ -z "${d2_sha:-}" ]; then
    fail "a dense arm produced no text (logs: $KEEPOUT/dense_*.log)"
else
    dn_n=0
    dense_again() { # the DENSE default arm is the reference here: neither arm has a MoE op to compare against
        dn_n=$((dn_n + 1))
        run_arm "dense_default_b$dn_n" "$GPU" "" -- "${DENSE_ARGS[@]}" || return 1
        extract "$KEEPOUT/dense_default_b$dn_n.log" | awk '{print $2}'
    }
    if text_basin_check "dense default vs before" "$d1_sha" "$d2_sha" "$REPEATS" dense_again; then
        note "dense: identical"
    else
        fail "the dense arm's text moved with the MoE reduction switches (default=${d1_sha:-none} before=${d2_sha:-none})"
    fi
fi

# ---------------------------------------------------------------- D. the host-expert shape
echo
echo "==> D. the host-expert shape (the fold is a gate-less moe_cache_fusion_serve() site, GREEDY-PURITY §101)"
HE_ARGS=(-m "$MODEL" -ngl 99 -fa 1 -c 8192 -f "$PROMPT" -n "$NGEN" -ncmoe "$NCMOE" --host-experts pool
         --seed 42 --temp 0 -t 8 --no-display-prompt --single-turn)
PIN="ROCBLAS_USE_HIPBLASLT=0 MOE_EXPERT_HEATMAP=load"
run_arm he_default "$GPU" "$PIN"          -- "${HE_ARGS[@]}"
run_arm he_unfused "$GPU" "$PIN $UNFUSED" -- "${HE_ARGS[@]}"
read -r h1_chars h1_sha < <(extract "$KEEPOUT/he_default.log")
read -r h2_chars h2_sha < <(extract "$KEEPOUT/he_unfused.log")
note "host-expert default: ${h1_chars:-?} chars ${h1_sha:-<none>}"
note "host-expert unfused: ${h2_chars:-?} chars ${h2_sha:-<none>}"
if [ -z "${h1_sha:-}" ] || [ -z "${h2_sha:-}" ]; then
    fail "a host-expert arm produced no text (logs: $KEEPOUT/he_*.log -- check the pool builds and the pins)"
else
    he_n=0
    he_unfused_again() { # the pinned unfused host-expert arm is the reference (`MOE_EXPERT_HEATMAP=load`)
        he_n=$((he_n + 1))
        run_arm "he_unfused_b$he_n" "$GPU" "$PIN $UNFUSED" -- "${HE_ARGS[@]}" || return 1
        extract "$KEEPOUT/he_unfused_b$he_n.log" | awk '{print $2}'
    }
    if text_basin_check "host-expert default vs unfused" "$h2_sha" "$h1_sha" "$REPEATS" he_unfused_again; then
        note "host-expert: default == unfused chain"
    else
        fail "the host-expert arm does not reproduce its unfused chain (default=${h1_sha:-none} unfused=${h2_sha:-none})"
    fi
fi

# ---------------------------------------------------------------- F. the scaled down
echo
echo "==> F. a SCALED down projection (the fold must apply the matmul's own weight scale, issue #408)"
if [ ! -f "$SCALED_MODEL" ]; then
    note "SKIPPED: no scaled model at $SCALED_MODEL (set SCALED_MODEL to run this arm)"
else
    SCALED_ARGS=(-m "$SCALED_MODEL" -ngl 99 -fa 1 -c "$CTX" -f "$PROMPT" -n "$NGEN" --seed 42 --temp 0
                 -t 8 --no-display-prompt --single-turn)
    run_arm sc_census  "$GPU" "GGML_CUDA_MWR_DEBUG=1" -- "${SCALED_ARGS[@]}" -lv 4
    run_arm sc_default "$GPU" ""        -- "${SCALED_ARGS[@]}"
    run_arm sc_unfused "$GPU" "$UNFUSED" -- "${SCALED_ARGS[@]}"
    sc_fold="$(c_count "$KEEPOUT/sc_census.log" 'MWR FOLD ')"
    sc_asid="$(c_count "$KEEPOUT/sc_census.log" 'MWR FOLD ASIDE ')"
    sc_fold=$(( ${sc_fold:-0} - ${sc_asid:-0} ))
    sc_pt="$(c_count "$KEEPOUT/sc_census.log" 'weight scale: per-tensor)')"
    sc_pe="$(c_count "$KEEPOUT/sc_census.log" 'weight scale: per-expert)')"
    read -r s1_chars s1_sha < <(extract "$KEEPOUT/sc_default.log")
    read -r s2_chars s2_sha < <(extract "$KEEPOUT/sc_unfused.log")
    note "scaled model: $(basename "$SCALED_MODEL")"
    note "census      : fold=$sc_fold (weight scale per-tensor=$sc_pt per-expert=$sc_pe)"
    note "default     : ${s1_chars:-?} chars ${s1_sha:-<none>}"
    note "unfused     : ${s2_chars:-?} chars ${s2_sha:-<none>}"
    if [ "${sc_fold:-0}" -lt 1 ]; then
        fail "the scaled down never folded (fold=0): arm F compares two unfused graphs and sees nothing"
    elif [ $(( ${sc_pt:-0} + ${sc_pe:-0} )) -lt 1 ]; then
        fail "the scaled model folded, but no served site named a weight scale: the model has no down scale (arm F is vacuous on it)"
    elif [ -z "${s1_sha:-}" ] || [ -z "${s2_sha:-}" ]; then
        fail "a scaled arm produced no text (logs: $KEEPOUT/sc_*.log)"
    else
        sc_n=0
        sc_unfused_again() {
            sc_n=$((sc_n + 1))
            run_arm "sc_unfused_b$sc_n" "$GPU" "$UNFUSED" -- "${SCALED_ARGS[@]}" || return 1
            extract "$KEEPOUT/sc_unfused_b$sc_n.log" | awk '{print $2}'
        }
        if text_basin_check "scaled down default vs unfused" "$s2_sha" "$s1_sha" "$REPEATS" sc_unfused_again; then
            note "scaled down: default == unfused chain, with the scale applied by the fold"
        else
            fail "the folded scaled down does NOT reproduce the unfused chain (default=${s1_sha:-none} unfused basins=${TEXTBASIN_BASINS:-$s2_sha}): the fold is running without the matmul's weight scale"
        fi
    fi
fi

# ---------------------------------------------------------------- E. the prefill point
if [ "$DO_KLD" -eq 1 ]; then
    echo
    echo "==> E. prefill logits: gate-prefill-logits.sh --ab \"<the unfused env>\""
    if PPL="$(dirname "$LLAMA_CLI")/llama-perplexity"; BUILD_DIR="$BUILD_DIR" UB=512 CHUNKS=10 \
        "$REPO_DIR/scripts/gate-prefill-logits.sh" --ppl "$PPL" --model "$MODEL" --ab "$UNFUSED" \
        > "$KEEPOUT/kld.log" 2>&1; then
        note "$(sed -n 's/^ *mean KLD = \(.*\)$/KLD \1/p;s/^ *same top p = \(.*\)$/top-p \1/p' "$KEEPOUT/kld.log" | tr '\n' ' ')"
    else
        fail "the prefill-logit A/B against the unfused chain failed (log: $KEEPOUT/kld.log)"
    fi
fi

# ---------------------------------------------------------------- faults
if [ "$FAULTS" -eq 1 ] && [ -x "$REPO_DIR/scripts/check-gpu-faults.sh" ]; then
    echo
    echo "==> GPU faults (since ${GATE_SINCE_TS:-the journal start})"
    since_args=()
    [ -n "${GATE_SINCE_TS:-}" ] && since_args=(--since "$GATE_SINCE_TS")
    log_args=()
    for f in "$KEEPOUT"/*.log; do [ -f "$f" ] && log_args+=(--log "$f"); done
    "$REPO_DIR/scripts/check-gpu-faults.sh" "${since_args[@]}" "${log_args[@]}" |
        sed 's/^/    /' || fail "a GPU fault was recorded during this gate's arms"
fi

echo
if [ "$fails" -eq 0 ]; then
    echo "PASS: the reduction fold computes the unfused chain's arithmetic (including a scaled down's own weight"
    echo "      scale), takes precedence over the MUL-only down fold, and both kill switches reproduce the recorded"
    echo "      anchor text ($BEFORE_HASH)"
    exit 0
fi
echo "FAILED: $fails check(s) -- see $KEEPOUT"
exit 1
