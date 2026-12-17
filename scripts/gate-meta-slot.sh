#!/usr/bin/env bash
# The Meta backend VIEW SLOT identity gate (GitHub issue #430, r424).
#
# WHY THIS EXISTS
#   A `-sm tensor` multi-device is ONE "Meta" backend over the sub-devices, and the views llama builds over a
#   tensor that lives in a MODEL (Meta) buffer -- a merged-layout GGUF's `hc_*_down_inject` slice is the one the
#   delivery creates per graph, in `build_hc_mix` -- are registered in a per-BUFFER "compute" container keyed by
#   the view's ADDRESS.  A buffer is shared by every context built on that model, so the registration is only
#   sound when one graph at a time is live per container; the backend therefore keeps a rotating PAIR of
#   containers per VIEW SLOT, and a slot must identify ONE context.
#
#   Until r424 the slot was derived from a ROLE: `alt ? 1 : 0`, where `alt` selects a context's second
#   scheduler.  A target context plus an in-model MTP draft context is TWO contexts and, on the ordinary path,
#   both post slot 0 -- so the two graphs shared one pair of containers.  The addresses a graph-local view is
#   registered at are recycled by the next graph of the same shape, so the pointer-keyed lookup SUCCEEDS and
#   hands back the other graph's per-device tensors: silently the wrong device pointers.  Measured on
#   Qwen4-35B-A3B Q8_0 (a post-#31028 merged-layout file: `hc_attn_down_inject`, no separate `hc_attn_inject`)
#   + `--spec-type draft-mtp` on 2 devices `-sm tensor`: the target's hc mixers read the draft's per-device
#   weight slices and the output collapses into repeated tokens from the first verify step ("The isT isT isT"),
#   while the same run is coherent on `-sm layer` (no Meta backend), without a speculator, and with
#   `LLAMA_FUSED_HC_MIX=0` (the chain creates no view of a model-buffer tensor, so no registration happens).
#   A repaired build reads the plain text byte for byte.  GitHub issue #430; `INVARIANTS.md` r424; the
#   mechanism was already recorded as the withdrawn block 17's defect class (`INVARIANTS.md` r355-wip item 1,
#   `wip/prefill-decode-arms-v2/steps/STEP-4-...` + `STEP-7e-...`), which is where the fix comes from.
#
# WHAT IT CHECKS (one seed-42 greedy prompt, `--spec-draft-n-max 2`, bf16 KV, no `-lv` on any arm)
#   A. THE CLAIM: `draft-mtp` (the shipped default, fused mixer) is reachable from `plain` (no speculator), both
#      with every switch at its default.  A speculator may not change the model's own text, and the only
#      difference between these two arms is that a draft context exists -- which is precisely the condition that
#      made the target's hc views resolve through the draft's containers.
#   B. THE SAME CLAIM WITH THE FUSION OFF: `draft-mtp` + `LLAMA_FUSED_HC_MIX=0` is reachable from `plain` +
#      `LLAMA_FUSED_HC_MIX=0`.  This is the proof that the fix is not "make the chain the only coherent arm":
#      the chain configuration is coherent too, and the default keeps the fusion.  (Deliberately NOT "the fused
#      arm == the chain": the fused mixer is a DOCUMENTED NUMERIC ARM against the chain -- its inject half is the
#      fused band dot where the chain uses the lora GEMM (`INVARIANTS.md` r309) -- so those two texts separate at
#      length on a correct build; the gate reports their hashes as INFO, never as a criterion.)
#   C. NON-VACUITY: `LLAMA_META_VIEW_SLOT_ROLE=1` (the pre-fix role-derived slot, a bug-reproduction
#      diagnostic) must DIVERGE from every basin A and B found.  An arm that cannot be made to fail proves
#      nothing, and this is the control that a green A/B is not vacuous -- no pre-fix binary is needed.
#
# THE COMPARISON IS SPREAD-AWARE (`scripts/textbasin.sh`, `-n 256`).
#   The fused hc mixer is a DOCUMENTED NUMERIC ARM against the chain, not an alias: its inject half is the fused
#   band dot where the chain uses the lora GEMM (`INVARIANTS.md` r309), so at the delivery's own `gate-hc-fusions`
#   prompt and `-n 64` the two arms read DIFFERENT texts (311 vs 337 chars, Qwen4 Q8_0, `-sm tensor`) while both
#   are correct.  A byte-equality oracle at that length would therefore be a near-tie coin flip, which is the
#   trap `INVARIANTS.md` r400 names ("a single-run plain != draft is NOT evidence").  So the arms are compared as
#   BASINS: the reference gets `--repeats N` runs, the arm under test one, and the chain is a reference for B,
#   not a bit-exact target.  The DEFECT is not near-tie shaped either -- it collapses the text from the first
#   verify step (`The isT isT isT`, 105 chars against 156) and lands in none of the reference's basins.
#
# THE MODEL MUST BE A MERGED-LAYOUT hyper-connection GGUF
#   The arm is vacuous on a separate-tensor file (no `hc_*_down_inject`, so no per-graph model-weight views) and
#   on anything without hyper-connections.  The gate greps the file for `hc_attn_down_inject` and for the
#   ABSENCE of `blk.0.hc_attn_inject`, and refuses (exit 2) rather than pass vacuously.
#
# Usage: ./gate-meta-slot.sh [--model M.gguf] [--devices 0,2] [--build DIR] [--keep DIR] [--n N] [--repeats N]
#                            [--no-fault-check]
#   --model    a merged-layout qwen4exp GGUF (default /llm/models/Qwen4/35B-A3B/Q8_0/Qwen4-35B-A3B-Q8_0-00001-of-00002.gguf)
#   --devices  two served devices for the tensor split (default 0,2).  `-sm tensor` needs >= 2.
#   --build    the llama.cpp checkout holding build-rocm (default: ../llama.cpp, then $HOME/llama.cpp)
#   --keep     keep the logs in DIR (default: a fresh temp dir under ~/.cache/rdna-boosts/gates)
#   --n        generated tokens per arm (default 256: the length r400 measured the spread as live at, and long
#              enough that a near-tie flip cannot pass for the defect)
#   --repeats  the basin repeat budget for the reference arms (default 3)
# Exit: 0 PASS, 1 FAIL, 2 usage/setup error (missing model/binary/2 devices, or a non-merged-layout model).
set -euo pipefail

REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
. "$REPO_DIR/scripts/textbasin.sh"

MODEL="/llm/models/Qwen4/35B-A3B/Q8_0/Qwen4-35B-A3B-Q8_0-00001-of-00002.gguf"
DEVICES="0,2"
BUILD=""
KEEP=""
FAULTS=1
REPEATS=3
N=256

while [ $# -gt 0 ]; do
    case "$1" in
        --model)   MODEL="$2"; shift 2 ;;
        --devices) DEVICES="$2"; shift 2 ;;
        --build)   BUILD="$2"; shift 2 ;;
        --keep)    KEEP="$2"; shift 2 ;;
        --n)       N="$2"; shift 2 ;;
        --repeats) REPEATS="$2"; shift 2 ;;
        --no-fault-check) FAULTS=0; shift ;;
        -h|--help) sed -n '2,40p' "$0"; exit 0 ;;
        *) echo "unknown argument: $1" >&2; exit 2 ;;
    esac
done

if [ -z "$BUILD" ]; then
    for d in "$REPO_DIR/../llama.cpp" "$HOME/llama.cpp"; do
        [ -x "$d/build-rocm/bin/llama-cli" ] && { BUILD="$d"; break; }
    done
fi
CLI="$BUILD/build-rocm/bin/llama-cli"
[ -x "$CLI" ]                     || { echo "no llama-cli at '$CLI' (--build DIR)" >&2; exit 2; }
[ -f "$MODEL" ]                   || { echo "no model at '$MODEL' (--model FILE)" >&2; exit 2; }

n_dev=$(awk -F, '{print NF}' <<< "$DEVICES")
[ "$n_dev" -ge 2 ] || { echo "--devices needs at least 2 devices for a tensor split (got '$DEVICES')" >&2; exit 2; }

# a merged-layout hc file is the only shape this arm can reach (see the header)
if ! LC_ALL=C grep -q "hc_attn_down_inject" "$MODEL" 2>/dev/null; then
    echo "REFUSED: '$MODEL' has no 'hc_attn_down_inject' tensor, so it is not a merged-layout hyper-connection" >&2
    echo "         GGUF and this arm would be vacuous (no per-graph model-weight views are created)." >&2
    exit 2
fi
if LC_ALL=C grep -q "blk\.0\.hc_attn_inject" "$MODEL" 2>/dev/null; then
    echo "REFUSED: '$MODEL' carries separate 'hc_attn_inject' tensors, so it is the separate-tensor layout and" >&2
    echo "         this arm would be vacuous (use a post-#31028 converter output)." >&2
    exit 2
fi

if [ -z "$KEEP" ]; then
    KEEP="$HOME/.cache/rdna-boosts/gates/meta-slot-$(date +%Y%m%d-%H%M%S)"
fi
mkdir -p "$KEEP"

fails=0
fail() { echo "FAIL: $*" >&2; fails=$((fails + 1)); }

GATE_SINCE_TS="$(date '+%Y-%m-%d %H:%M:%S')"

# one arm: $1 = log name, $2 = env assignments, $3 = extra llama-cli args
run_arm() {
    local name="$1" envs="$2" extra="$3"
    echo "==> arm $name"
    # shellcheck disable=SC2086
    env HIP_VISIBLE_DEVICES="$DEVICES" $envs timeout 3600 "$CLI" \
        -m "$MODEL" -ngl 99 -sm tensor -c 4096 -b 2048 -ub 512 \
        -ctk bf16 -ctv bf16 $extra \
        -p "The capital of France is" -n "$N" --seed 42 --temp 0 \
        --no-display-prompt --single-turn > "$KEEP/$name.log" 2>&1 || {
            fail "arm $name exited non-zero (see $KEEP/$name.log)"; return 1; }
    python3 "$REPO_DIR/scripts/extract-generated.py" "$KEEP/$name.log" > "$KEEP/$name.hash"
    echo "    $(cat "$KEEP/$name.hash")"
}

hash_of() { cut -d' ' -f1,3 "$KEEP/$1.hash"; }
text_of() { python3 "$REPO_DIR/scripts/extract-generated.py" "$KEEP/$1.log" --text; }

echo "==> Meta view-slot identity gate"
echo "    model:   $MODEL"
echo "    devices: $DEVICES   build: $BUILD   n: $N"
echo "    logs:    $KEEP"
echo

run_arm plain       ""                            "--spec-type none"
run_arm mtp_fused   ""                            "--spec-type draft-mtp --spec-draft-n-max 2"
run_arm plain_chain   "LLAMA_FUSED_HC_MIX=0"      "--spec-type none"
run_arm mtp_chain     "LLAMA_FUSED_HC_MIX=0"      "--spec-type draft-mtp --spec-draft-n-max 2"
# HOP-11 (upstream #34202) lets a draft context allocate its graphs in its target's compute buffers; the
# role slot alone no longer reaches the per-context Meta view-container collision when sharing is on, so
# the pre-fix reproduction arm also disables the sharing (the fixed default arms above keep it on).
run_arm mtp_role      "LLAMA_META_VIEW_SLOT_ROLE=1 LLAMA_SHARE_COMPUTE_BUFFERS=0" "--spec-type draft-mtp --spec-draft-n-max 2"

# the reference arms re-run: one sha on stdout, nothing else
ref_plain()       { run_arm plain_again       ""                        "--spec-type none" >/dev/null 2>&1; sha_of plain_again; }
ref_plain_chain() { run_arm plain_chain_again "LLAMA_FUSED_HC_MIX=0"    "--spec-type none" >/dev/null 2>&1; sha_of plain_chain_again; }

sha_of() { hash_of "$1" | sed -E 's/.*sha=//'; }

PLAIN_BASINS=""
CHAIN_BASINS=""

echo
echo "==> A. the speculator does not change the model's own text (default switches, fused mixer)"
if text_basin_check "A(plain)" "$(sha_of plain)" "$(sha_of mtp_fused)" "$REPEATS" ref_plain; then
    echo "    PASS: $(hash_of mtp_fused)  [plain basins: ${TEXTBASIN_BASINS}]"
    PLAIN_BASINS="$TEXTBASIN_BASINS"
else
    fail "draft-mtp's text is not reachable from the plain arm: the target's own text moved"
fi

echo "==> B. the same claim with LLAMA_FUSED_HC_MIX=0 (the fix is not 'the chain is the only coherent arm')"
if text_basin_check "B(plain_chain)" "$(sha_of plain_chain)" "$(sha_of mtp_chain)" "$REPEATS" ref_plain_chain; then
    echo "    PASS: $(hash_of mtp_chain)  [plain-chain basins: ${TEXTBASIN_BASINS}]"
    CHAIN_BASINS="$TEXTBASIN_BASINS"
else
    fail "draft-mtp's text is not reachable from the plain arm with the fusion off"
fi

echo "    INFO: the fused mixer vs the chain (a documented NUMERIC arm pair, not a criterion):"
echo "          fused $(hash_of mtp_fused) | chain $(hash_of mtp_chain)"

echo "==> C. non-vacuity: the pre-fix role-derived slot must DIVERGE from every basin above"
ROLE_SHA="$(sha_of mtp_role)"
role_bad=0
for b in ${PLAIN_BASINS:-} ${CHAIN_BASINS:-}; do
    [ "$b" = "$ROLE_SHA" ] && role_bad=1
done
if [ "$role_bad" -eq 1 ]; then
    fail "LLAMA_META_VIEW_SLOT_ROLE=1 read a text the delivery's arms also produce ($(hash_of mtp_role)): this gate"
    fail "cannot see the defect it exists for (wrong model, or the shared-container mechanism no longer bites)"
elif [ -z "${PLAIN_BASINS:-}${CHAIN_BASINS:-}" ]; then
    fail "no reference basins were collected, so the non-vacuity arm has nothing to be measured against"
else
    echo "    PASS: the shared-slot arm reads $(hash_of mtp_role), none of the reference basins"
fi

if [ "$FAULTS" -eq 1 ] && [ -x "$REPO_DIR/scripts/check-gpu-faults.sh" ]; then
    echo
    echo "==> GPU faults (since $GATE_SINCE_TS)"
    log_args=()
    for f in "$KEEP"/*.log; do [ -f "$f" ] && log_args+=(--log "$f"); done
    "$REPO_DIR/scripts/check-gpu-faults.sh" --since "$GATE_SINCE_TS" "${log_args[@]}" | sed 's/^/    /' ||
        fail "a GPU fault was recorded during this gate's arms"
fi

echo
if [ "$fails" -eq 0 ]; then
    echo "PASS: a target + an in-model MTP draft on a 2-device '-sm tensor' split reads the model's own greedy"
    echo "      text, with the fused mixer (the shipped default) and with LLAMA_FUSED_HC_MIX=0, and the pre-fix"
    echo "      shared view slot still fails the same comparison."
    exit 0
fi
echo "FAIL: $fails check(s) failed -- logs in $KEEP"
exit 1
