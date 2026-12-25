#!/usr/bin/env bash
# The H2D FILL-KEEPUP gate (issues #388 / #389, r381).
#
# WHY THIS EXISTS
#   The staged transport's whole advantage is the copy engine's overlap: it only pays if the fill can HIDE
#   behind the prefill's compute.  The policy priced that with the 512 MiB H2D bandwidth calibration, which
#   measures the link's ceiling -- but a staged fill does not move 512 MiB, it moves ONE DMA per host run of
#   experts (~2 MiB on this model class) and the copy engine serializes them, so what a fill achieves is
#   `piece / (latency + piece/bandwidth)`:
#
#     box                       512 MiB ceiling   fill at 2 MiB   staged vs gather (field shape)
#     R9700, PCIe 5.0 x16            28.8 GB/s       19.4 GB/s    staging +19 % (the delivery's arms)
#     R9700, M.2 x4 (14.5 GB/s)      14.4 GB/s       11.6 GB/s    staging +34 %
#     the reporter's (PCIe 3.0 x16)  12.5-13.3        ~7.9 GB/s   staging -10..-38 %
#
#   Two boxes 8 % apart on the ceiling fill 1.5x apart, and that decides the transport.  On the reporter's
#   box the fill is the prefill's critical path, and the region the transport carved had to be paid for twice:
#   once as arena evicted during the prefill, once as the arena refill after the drop (issue #389: the short
#   decode after a long prefill is 21 % slow against r368, which had no region at all).
#
#   r381 therefore measures the fill's own rate at the model-load preflight (`ggml_cuda_device_h2d_fill_gbps`,
#   5 pinned 2 MiB copies, median) and, below a floor (`GGML_SCHED_STAGE_FILL_GBPS`, default 10 GB/s), CARVES
#   NOTHING: the r362 zero-carve layout stands and the gather is the transport.  Above the floor nothing
#   changes -- every existing decision is preserved, which is what makes this a gate rather than a re-tuning.
#
# WHAT IT CHECKS
#   A. THE PROBE RAN AND ITS NUMBER IS PRINTED, in every arm (the fill rate, the copy size, the floor).
#   B. THE DECLINE, forced by raising the floor above this box's own measured fill rate
#      (`GGML_SCHED_STAGE_FILL_GBPS=999`): the run must
#        - read `BELOW it` on the fill check and `transport_req=0.00 GiB` at `SLAB_INIT`;
#        - print the selector's OWN reason (`no H2D staging region is carved ... every host table gathers`),
#          which is the line issue #388 asked for at `-lv 4` without the debug variable;
#        - reach the NO-PYRAMID layout: `work=` at the wide drop must be smaller by at least the region plus
#          the cushion, and the prefill's total eviction must be materially smaller;
#        - produce text byte-identical to the default arm.
#   C. THE KILL SWITCH (`GGML_SCHED_STAGE_FILL_KEEPUP=0`) restores the pre-r381 behaviour: the region is
#      carved again and the default arm's own decision is read -- i.e. the test is the thing that declined,
#      not something else.
#   D. NON-VACUITY: the default arm must have CARVED (a zero `transport_req` there would make B's comparison
#      meaningless on this box), and the default arm's own transport decision line must be present.
#
#   Text is the oracle for correctness; the layout numbers are the oracle for the mechanism.  Both transports
#   are bit-identical by construction (the campaign's own arms), so a text difference means the change is
#   wrong, not that the transport changed.
#
#   E. THE STAGE-SLOT EVENT OWNERSHIP (r442, contributor PR #438).  Section A-D are ONE device, where a single
#      backend owns every stage slot and the free/done events can only ever be its own.  On a LAYER split each
#      backend has its own slot memory but the pipeline's slot INDEX is shared, so with an ODD depth (3) slot
#      `b` is filled alternately by the two devices' backends.  The pre-r442 code recorded a consuming split's
#      FREE event on `pipe_backend[b]` -- the backend of the buffer's last SUCCESSFUL fill -- and waited a
#      fill on the same name, so on a layer split it (a) waited on an event of the OTHER device (a spurious
#      serialization that also does not order against its own slot's last reader) and (b) after a REFUSED fill,
#      recorded device A's event on device B's stream: `hipEventRecord` "invalid resource handle", at the
#      first long prompt.  Both are fixed by naming the recording/consuming backend.
#
#      The arms are `-sm layer` on TWO devices, a host-expert MoE shape, depth pinned to 3 (the depth that
#      exposes it), pipeline on and `GGML_SCHED_PIPELINE=0`.  What this section CAN see: the pipeline really
#      ran at depth 3 with host-weight splits (non-vacuity), the pinned depth did not change an answer, and no
#      GPU fault.  What it CANNOT see, by the maintainer's decision (2026-12-06): the refused-fill condition
#      itself, which needs a per-device fault latch the delivery deliberately does not ship -- the review
#      exercised it with a scratch-build injection (a refused `stage_buffer` on one device) and reproduced the
#      abort on the pre-fix build; `INVARIANTS.md` r442 carries that record.  Do not "simplify" E to the
#      single-device arms: on one device every arm of it is vacuous.
#
#   F. THE FLOOR IS PER DEVICE, AND A DECLINE WINS OVER THE PAIR (`TODO` #471, r500).  Arms A-D exercise the
#      latch on ONE card, and B forces EVERY device to decline, so the latch never has to disagree with itself.
#      Pre-r500 the verdict was one bit for the whole process (`g_transport_fill_verdict`, first device to ask
#      wins and the rest are never probed), so on a MIXED-LINK pair the region was carved whenever the FAST card
#      came first in the enumeration -- and the same card alone at the same floor declined.  The arm is two
#      cards with different measured fills and a floor between them:
#        - each card's fill is measured ALONE first (the gate derives the floor from the two numbers, so it
#          works on any pair rather than hard-coding this box's 20 / 11.4);
#        - the PAIR at that floor must read `transport_req=0.00 GiB` on EVERY device (the slow card's decline is
#          process-wide), with `BELOW it` printed at least once;
#        - non-vacuity, three ways: the FAST card ALONE at that floor must still CARVE, the SLOW card alone must
#          decline (that IS the defect, and the pre-fix build reads `carved` on the pair instead), and the PAIR
#          at `GGML_SCHED_STAGE_FILL_GBPS=1` must carve on both (so a zero answer in the arm above is the
#          floor's, not the shape's);
#        - the pair's text at that floor must equal the pair's text with `GGML_SCHED_STAGE_FILL_KEEPUP=0`.
#      A homogeneous box (the two cards' fills within `MIX_MIN_DIFF` percent) cannot reach the arm: it is
#      SKIPPED with that number, never passed vacuously.
#
#   G. THE TENSOR SPLIT CONSUMES ITS STAGED SLOTS IN PLACE (`TODO` #388, r501).  The Meta backend's
#      `stage_input` form used to pay one extra device-to-device copy per staged chunk: it copied each device's
#      ring slot into the split input because the in-place redirect was believed unsafe for a host-offloaded
#      expert table whose consumer resolves through the expert cache.  The measurement found two things: the
#      drain/restore pair was scoped INSIDE the meta backend's `needs_rebuild` block, so the consumer always saw
#      the restored, never-filled pointer (which is what made every in-place attempt wrong), and the cache really
#      does answer for such a table, so in place needs a CACHE-side identity view of the slot, not a pointer
#      swap.  The arms (two devices, `-sm tensor`, host-expert MoE, a deliberately partial arena so the tables are
#      slot-remapped and the fill is real):
#        - the DEFAULT consume arm must register a view for every staged chunk and the cache must SERVE them
#          (`staged in-place: set=N served=M declined=0`, N>0 and M>0) and say so at `-lv 4`;
#        - the kill switch `GGML_STAGE_META_INPLACE=0` must restore the drain copy (`set=0`, the other line),
#          i.e. the arm below is the mechanism and not an accident;
#        - all three arms (in-place, kill switch, gather) must generate ONE text, which is the correctness
#          claim: the consume form changes no value.  A box whose fill is below the floor carves no region and
#          cannot reach this arm: it is SKIPPED with that reason, never passed.
#
#   H. THE SLAB-INACTIVE HEADROOM CAP (r632, contributor PR #637).  On a non-slab transport the scheduler's
#      pipeline depth is capped against live free VRAM minus the optional-allocation floor (the same 768 MiB
#      default / GGML_CUDA_OPTIONAL_ALLOC_MIN_FREE_MIB ladder as `optional_alloc_within_free_cap`, auto-raised
#      by GGML_CUDA_LOW_FREE_MIB / GGML_CUDA_MIN_FREE_MIB), degrading cleanly to 0 buffers (serial/gather) and
#      re-enabling when headroom returns.  `GGML_CUDA_SLAB=0` + a partial expert cache reaches the non-slab
#      pipeline without a Windows WDDM host; a high `GGML_CUDA_OPTIONAL_ALLOC_MIN_FREE_MIB` forces the cap:
#        - the UNCAPPED arm must stage (pipeline census N host-weight split(s), depth > 0);
#        - the CAPPED arm must print `pipeline staging depth capped ... -> 0` with `falling back to
#          serial/gather path` and must NOT print the staging census;
#        - `GGML_SCHED_PIPE_WDDM_CAP=0` must restore the legacy depth (no `capped` line, staging census present)
#          and the optional floor still refuses the actual allocation (the pre-existing guard is still the
#          allocation oracle);
#        - all three arms must generate ONE text.
#
# USAGE
#   scripts/gate-stage-keepup.sh            # GPU0 (or HIP_VISIBLE_DEVICES) for A-D/H, LAYER_DEV (0,2) for E,
#                                           # MIX_DEV (0,1) for F, G_DEV (0,2) for G
#   DEV=1 scripts/gate-stage-keepup.sh      # the slow-link card: the arm A-D was written on
#   MIX_DEV=0,2 scripts/gate-stage-keepup.sh  # a different mixed pair
#   SECTIONS=F scripts/gate-stage-keepup.sh   # one section only (a release runs all of them)
#   KEEP=1 keeps the arms' logs.
#
# Model: the field Flash-Next IQ3_XXS tree (the shape every transport measurement in this delivery uses) for
# A-D.  It needs ~40 GB of RAM for the pinned pool; a box that cannot hold it must skip this gate, not shrink
# it.  Section E needs a host-expert MoE model on TWO devices and REFUSES (a FAIL, not a skip) without one:
# `LAYER_MODEL` (default the Qwen3.6-35B-A3B UD-Q4_K_M file), `LAYER_DEV` (default `0,2`), `LAYER_CACHE_MIB`
# (default 2048 -- a fully resident table is served in place and never staged).  Section H uses `H_MODEL`
# (default `LAYER_MODEL`) on one device `H_DEV` (default 0) with `GGML_CUDA_SLAB=0`.
set -uo pipefail

HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
DEV=${DEV:-0}
PORT_TAG=$$
OUT=${OUT:-$(mktemp -d /tmp/gate-stage-keepup.XXXXXX)}
MODEL_DIR=${MODEL_DIR:-/llm/models/Qwen3.8/Flash-Next/GSQ-IQ3_XXS}
MODEL=${MODEL:-$MODEL_DIR/Qwen3.8-Flash-Next-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf}
CLI=${CLI:-$HOME/llama.cpp/build-rocm/bin/llama-cli}
PROMPT=${PROMPT:-$HERE/prompts/prose-rdna-boosts.txt}
# Section E's own shape: a host-expert MoE model under a two-device `-sm layer` split, its own devices and a
# small expert-cache budget (a fully resident table is served IN PLACE and never staged, which would make the
# arm vacuous).  LAYER_DEV must name TWO devices.
LAYER_MODEL=${LAYER_MODEL:-/llm/models/Qwen3.6/35B-A3B/Q4_K_M/Qwen3.6-35B-A3B-UD-Q4_K_M.gguf}
LAYER_DEV=${LAYER_DEV:-0,2}
LAYER_CTX=${LAYER_CTX:-16384}
LAYER_UB=${LAYER_UB:-4096}
LAYER_GEN=${LAYER_GEN:-48}
LAYER_CACHE_MIB=${LAYER_CACHE_MIB:-2048}
# Section F's pair: two cards with DIFFERENT fill rates (the gate measures both and puts the floor between them).
# `MIX_MIN_DIFF` is the percentage gap below which the pair is not "mixed" and F is skipped.
MIX_DEV=${MIX_DEV:-0,1}
MIX_MIN_DIFF=${MIX_MIN_DIFF:-10}
# Section G's tensor-split shape: two devices, a host-expert MoE, and an arena small enough that the tables are
# PARTIAL (a fully resident identity table is served in place and never staged, which would make the arm
# vacuous).  It reuses section E's model rather than A-D's: G needs `--host-experts pinned` (a POOL-backed table
# gathers unconditionally, which would make the arm vacuous) and the field model's pinned master is ~40 GiB, so
# the small MoE keeps the gate affordable.  `G_DEV` must name TWO devices, and the ubatch must be wide enough for
# the transport region to be carved (a 2048-wide shape never carves it on this box, and then nothing stages).
G_MODEL=${G_MODEL:-$LAYER_MODEL}
G_DEV=${G_DEV:-0,2}
G_CACHE_MIB=${G_CACHE_MIB:-2048}
G_NCMOE=${G_NCMOE:-40}
# Section H's slab-inactive cap shape: one device, pinned host experts, a partial expert cache, slab disabled.
H_MODEL=${H_MODEL:-$LAYER_MODEL}
H_DEV=${H_DEV:-0}
H_CTX=${H_CTX:-12288}
H_UB=${H_UB:-2048}
H_GEN=${H_GEN:-8}
H_CACHE_MIB=${H_CACHE_MIB:-2048}
H_FLOOR_MIB=${H_FLOOR_MIB:-30000}
G_CTX=${G_CTX:-16384}
G_UB=${G_UB:-4096}
G_GEN=${G_GEN:-32}
GEN=${GEN:-24}
# How many layers keep their experts on the HOST for the A-D arms (the field shape: `-ncmoe 47`).  The pinned
# pool is sized from it, so a box with less spare RAM can lower this rather than fail the gate; the assertions
# are structural (the probe fired, the decline carved nothing, the layout lost the region, the text is one hash).
NCMOE=${NCMOE:-47}
# Which sections to run (`ABCD E F`, space or as one word).  A release runs all of them; the selector exists for a
# box that cannot reach one (F is SKIPPED, never passed, on a homogeneous pair) and for a negative control on a
# scratch build, where re-running A-E buys nothing.
SECTIONS=${SECTIONS:-A B C D E F G H}
want() { case " ${SECTIONS//,/ } " in *" $1 "*) return 0 ;; esac; return 1; }
CTX=${CTX:-8192}
UB=${UB:-2048}

fail=0
say()  { printf '%s\n' "$*"; }
ok()   { printf '  PASS  %s\n' "$*"; }
bad()  { printf '  FAIL  %s\n' "$*"; fail=1; }

[ -x "$CLI" ]  || { say "FATAL: no llama-cli at $CLI"; exit 2; }
[ -s "$MODEL" ] || { say "FATAL: no model at $MODEL"; exit 2; }
[ -s "$PROMPT" ] || { say "FATAL: no prompt at $PROMPT"; exit 2; }

say "gate-stage-keepup: HIP_VISIBLE_DEVICES=$DEV  model=$(basename "$MODEL")  -c $CTX -ub $UB -n $GEN"
say "  logs: $OUT"

# One arm.  $1 = tag, rest = ENV=V assignments.  Two runs per arm: the text run (no -lv, the hash) and the
# census run (-lv 4, the numbers).  AGENTS.md: a hash and a census are two runs.  The caller may set
# `RUN_DEV` (the HIP_VISIBLE_DEVICES list for this arm) and `RUN_TEXT=0` (census run only -- for an arm that
# only asks a LAYOUT question, where a second run would buy nothing).
run_arm() {
    local tag=$1; shift
    local tlog="$OUT/$tag.text.log" clog="$OUT/$tag.log"
    local rdev="${RUN_DEV:-$DEV}"
    local common=(-m "$MODEL" --fit off -ngl all --n-cpu-moe "$NCMOE" --host-experts pool --load-mode auto
                  --lazy-mode on -c "$CTX" -b "$UB" -ub "$UB" -fa on -ctk q8_0 -ctv q8_0 -t 8
                  --cache-ram 0 --temp 0 --seed 42 -n "$GEN" -f "$PROMPT"
                  --single-turn --no-display-prompt --no-warmup)
    local trc=0
    if [ "${RUN_TEXT:-1}" != 0 ]; then
        ( cd "$MODEL_DIR" && env HIP_VISIBLE_DEVICES="$rdev" MOE_HOST_POOL_RAM_PCT=85 MOE_HOST_LIMIT_FRAC=85 \
            GGML_CUDA_SLAB_HEADROOM_MIB=1536 MOE_GATHER_NSPLIT=4 MOE_EXPERT_HEATMAP=0 \
            GGML_CUDA_SLAB_STATS=1 "$@" \
            timeout 420 "$CLI" "${common[@]}" > "$tlog" 2>&1 )
        trc=$?
    fi
    ( cd "$MODEL_DIR" && env HIP_VISIBLE_DEVICES="$rdev" MOE_HOST_POOL_RAM_PCT=85 MOE_HOST_LIMIT_FRAC=85 \
        GGML_CUDA_SLAB_HEADROOM_MIB=1536 MOE_GATHER_NSPLIT=4 MOE_EXPERT_HEATMAP=0 \
        GGML_CUDA_SLAB_STATS=1 "$@" \
        timeout 420 "$CLI" "${common[@]}" -lv 4 > "$clog" 2>&1 )
    local crc=$?
    if [ $trc -ne 0 ] || [ $crc -ne 0 ]; then
        say "  [$tag] llama-cli exit $trc/$crc (see $OUT/$tag.*.log)"
    fi
    printf '%s' "$tag"
}

# --- helpers over a census log ---------------------------------------------------------------------------
# the fill probe's own number (GB/s), or empty
probe_gbps()  { sed -nE 's/.*H2D FILL rate calibration: ([0-9.]+) GB\/s.*/\1/p' "$1" | head -1; }
# SLAB_INIT transport_req in GiB
transport_req() { grep -oE 'transport_req=[0-9.]+ GiB' "$1" | head -1 | grep -oE '[0-9.]+'; }
# every `SLAB_INIT dev=N` transport_req, as `dev=N:x` tokens (a PAIR arm must answer for BOTH devices)
transport_req_all() {
    sed -nE 's/^.*SLAB_INIT dev=([0-9]+).*transport_req=([0-9.]+) GiB.*$/dev=\1:\2/p' "$1" | tr '\n' ' '
}
# how many devices a SLAB_INIT line answered for
slab_devs() { grep -cE 'SLAB_INIT dev=[0-9]+' "$1"; }
# work= at the LAST wide-drop, in MiB
wide_work()   { grep -E 'SLAB_STATS wide-drop' "$1" | tail -1 | grep -oE 'work=[0-9.]+ MiB' | grep -oE '[0-9.]+'; }
# total MiB the prefill's slab evictions took
evicted_mib() { grep -oE 'evicted [0-9.]+ MiB' "$1" | grep -oE '[0-9.]+' | awk '{s+=$1} END {printf "%d", s+0}'; }
# the arms' decision lines
decisions()   { grep -cE 'transport: (fill|exposed|no H2D)' "$1"; }
staged_decisions() { grep -c 'transport: .*-> STAGE' "$1"; }
declined_lines()   { grep -c 'no H2D staging region is carved' "$1"; }

text_hash() {
    local t; t=$("$HERE/scripts/extract-generated.py" "$1" 2>/dev/null)
    printf '%s' "${t##*sha=}"
}

# Section E's arm: the same two runs (text, then census), on the layer-split shape.  Depth pinned to 3 and the
# expert cache budget small, so the pipeline really fills and the fills are per-device backend slots.
run_layer_arm() {
    local tag=$1; shift
    local tlog="$OUT/$tag.text.log" clog="$OUT/$tag.log"
    local common=(-m "$LAYER_MODEL" -sm layer -ngl 99 --n-cpu-moe 99 -c "$LAYER_CTX" -b "$LAYER_UB"
                  -ub "$LAYER_UB" -f "$PROMPT" -n "$LAYER_GEN" --seed 42 --temp 0
                  --single-turn --no-display-prompt)
    env HIP_VISIBLE_DEVICES="$LAYER_DEV" MOE_EXPERT_CACHE_MIB="$LAYER_CACHE_MIB" MOE_EXPERT_HEATMAP=0 \
        GGML_SCHED_PIPELINE_BUFS=3 "$@" timeout 600 "$CLI" "${common[@]}" > "$tlog" 2>&1
    local trc=$?
    env HIP_VISIBLE_DEVICES="$LAYER_DEV" MOE_EXPERT_CACHE_MIB="$LAYER_CACHE_MIB" MOE_EXPERT_HEATMAP=0 \
        GGML_SCHED_PIPELINE_BUFS=3 "$@" timeout 600 "$CLI" "${common[@]}" -lv 4 > "$clog" 2>&1
    local crc=$?
    if [ $trc -ne 0 ] || [ $crc -ne 0 ]; then
        say "  [$tag] llama-cli exit $trc/$crc (see $OUT/$tag.*.log)"
    fi
    printf '%s' "$tag"
}

# Section H's arm: the same two runs (text, then census) on the slab-inactive shape.
run_cap_arm() {
    local tag=$1; shift
    local tlog="$OUT/$tag.text.log" clog="$OUT/$tag.log"
    local common=(-m "$H_MODEL" --fit off -ngl 99 --n-cpu-moe 40 --host-experts pinned
                  -c "$H_CTX" -b "$H_UB" -ub "$H_UB" -fa on -ctk q8_0 -ctv q8_0 -t 8
                  -f "$PROMPT" -n "$H_GEN" --seed 42 --temp 0 --single-turn --no-display-prompt)
    env HIP_VISIBLE_DEVICES="$H_DEV" GGML_CUDA_SLAB=0 MOE_EXPERT_CACHE_MIB="$H_CACHE_MIB" \
        MOE_EXPERT_HEATMAP=0 "$@" timeout 300 "$CLI" "${common[@]}" > "$tlog" 2>&1
    local trc=$?
    env HIP_VISIBLE_DEVICES="$H_DEV" GGML_CUDA_SLAB=0 MOE_EXPERT_CACHE_MIB="$H_CACHE_MIB" \
        MOE_EXPERT_HEATMAP=0 "$@" timeout 300 "$CLI" "${common[@]}" -lv 4 > "$clog" 2>&1
    local crc=$?
    if [ $trc -ne 0 ] || [ $crc -ne 0 ]; then
        say "  [$tag] llama-cli exit $trc/$crc (see $OUT/$tag.*.log)"
    fi
    printf '%s' "$tag"
}

# Section G's arm: the same two runs (text, then census) on a TWO-DEVICE `-sm tensor` shape.  The transport is
# forced per arm (`GGML_SCHED_DEVGATHER`), and the expert cache's arena is deliberately partial so the tables are
# slot-remapped (a fully resident identity table is served in place and never staged).
run_split_arm() {
    local tag=$1; shift
    local tlog="$OUT/$tag.text.log" clog="$OUT/$tag.log"
    local common=(-m "$G_MODEL" --fit off -ngl all --n-cpu-moe "$G_NCMOE" --host-experts pinned
                  -lme mirror --lazy-mode off -sm tensor -c "$G_CTX" -b "$G_UB" -ub "$G_UB"
                  -fa on -ctk q8_0 -ctv q8_0 -t 8 -f "$PROMPT" -n "$G_GEN" --seed 42 --temp 0
                  --single-turn --no-display-prompt)
    env HIP_VISIBLE_DEVICES="$G_DEV" MOE_EXPERT_CACHE_MIB="$G_CACHE_MIB" MOE_EXPERT_HEATMAP=0 \
        "$@" timeout 900 "$CLI" "${common[@]}" > "$tlog" 2>&1
    local trc=$?
    env HIP_VISIBLE_DEVICES="$G_DEV" MOE_EXPERT_CACHE_MIB="$G_CACHE_MIB" MOE_EXPERT_HEATMAP=0 \
        "$@" timeout 900 "$CLI" "${common[@]}" -lv 4 > "$clog" 2>&1
    local crc=$?
    if [ $trc -ne 0 ] || [ $crc -ne 0 ]; then
        say "  [$tag] llama-cli exit $trc/$crc (see $OUT/$tag.*.log)"
    fi
    printf '%s' "$tag"
}

# Section G's census: `set=<n> served=<n> declined=<n>` from the expert cache's exit report, split into its parts.
# "$1" = the field (set|served|declined), "$2" = the log.
pv_field() { sed -nE "s/.*staged in-place: set=([0-9]+) served=([0-9]+) declined=([0-9]+).*/\1 \2 \3/p" "$2" |
    awk -v f="$1" '{print (f=="set"?$1:(f=="served"?$2:$3))}'; }

say ""
if want A; then
say "--- arm A: default (this box's own fill rate decides)"
A=$(run_arm default)

say "--- arm B: the decline forced (GGML_SCHED_STAGE_FILL_GBPS=999, i.e. above this box's fill rate)"
B=$(run_arm declined GGML_SCHED_STAGE_FILL_GBPS=999)

say "--- arm C: the test disabled (GGML_SCHED_STAGE_FILL_KEEPUP=0, the pre-r381 rule)"
C=$(run_arm keepup-off GGML_SCHED_STAGE_FILL_KEEPUP=0)

say ""
say "--- A. the probe ran, in every arm"
pa=$(probe_gbps "$OUT/$A.log"); pb=$(probe_gbps "$OUT/$B.log"); pc=$(probe_gbps "$OUT/$C.log")
say "    fill rate: A=${pa:-?} B=${pb:-?} C=${pc:-?} GB/s at 2 MiB"
# Arm C is the kill switch: it must NOT probe (asserted in section C), so only A and B are checked here.
for x in "$pa" "$pb"; do
    if [ -z "$x" ] || ! awk -v v="$x" 'BEGIN{exit !(v>0)}'; then bad "an arm printed no fill-rate calibration"; fi
done
grep -q 'transport fill check' "$OUT/$A.log" && ok "the fill check is reported (A)" \
    || bad "the fill check line is missing (A)"

say ""
say "--- B. the decline is real and its reason is printed"
rack=$(transport_req "$OUT/$A.log"); rb=$(transport_req "$OUT/$B.log"); rck=$(transport_req "$OUT/$C.log")
say "    SLAB_INIT transport_req: A=$rack B=$rb C=$rck GiB"
awk -v v="${rb:-1}" 'BEGIN{exit !(v==0)}' && ok "the declined arm carved NO transport region" \
    || bad "the declined arm still carved $(printf '%s' "${rb:-?}") GiB"
grep -q 'BELOW it' "$OUT/$B.log" && ok "the fill check fired BELOW the floor (B)" \
    || bad "the fill check did not fire in the declined arm"
[ "$(declined_lines "$OUT/$B.log")" -gt 0 ] \
    && ok "the selector printed its own reason at -lv 4 (no debug variable needed)" \
    || bad "the selector's no-region reason is missing (issue #388's doc note)"

wa=$(wide_work "$OUT/$A.log"); wb=$(wide_work "$OUT/$B.log"); wc=$(wide_work "$OUT/$C.log")
ea=$(evicted_mib "$OUT/$A.log"); eb=$(evicted_mib "$OUT/$B.log"); ec=$(evicted_mib "$OUT/$C.log")
say "    SLAB_STATS wide-drop work=: A=${wa:-?} B=${wb:-?} C=${wc:-?} MiB"
say "    prefill slab evictions:     A=${ea} B=${eb} C=${ec} MiB"
# The region plus its cushion must leave the layout: 1408 + 256 on the delivery's own shapes, so require at
# least 1024 MiB of headroom to stay well clear of the band/cushion rounding.
if [ -n "${wa:-}" ] && [ -n "${wb:-}" ]; then
    awk -v a="$wa" -v b="$wb" 'BEGIN{exit !(a-b >= 1024)}' \
        && ok "the declined arm reached the no-pyramid layout ($wa -> $wb MiB, >= 1024 MiB)" \
        || bad "the declined arm's layout is not the no-pyramid one ($wa -> $wb MiB)"
fi
awk -v a="${ea:-0}" -v b="${eb:-0}" 'BEGIN{exit !(b < a)}' \
    && ok "the declined prefill evicted less arena ($ea -> $eb MiB)" \
    || bad "the declined prefill did not evict less ($ea -> $eb MiB)"

say ""
say "--- C. the kill switch restores the pre-r381 behaviour"
awk -v v="${rck:-0}" 'BEGIN{exit !(v>0)}' && ok "GGML_SCHED_STAGE_FILL_KEEPUP=0 carves again ($rck GiB)" \
    || bad "the kill-switch arm carved nothing ($rck) -- the test is not what declined"
grep -q 'transport fill check' "$OUT/$C.log" && bad "the kill-switch arm still ran the fill check" \
    || ok "the kill-switch arm skipped the probe entirely"

say ""
say "--- D. non-vacuity on THIS box"
awk -v v="${rack:-0}" 'BEGIN{exit !(v>0)}' && ok "the default arm carved ($rack GiB), so B's comparison is real" \
    || bad "the default arm carved nothing on this box: B cannot distinguish anything"
[ "$(decisions "$OUT/$A.log")" -gt 0 ] && ok "the default arm's transport decision is logged ($(decisions "$OUT/$A.log") lines)" \
    || bad "the default arm logged no transport decision"
say "    A's staged decisions: $(staged_decisions "$OUT/$A.log")  (informational: this box's own verdict)"

say ""
say "--- text oracle: all three arms must generate the SAME text"
ha=$(text_hash "$OUT/$A.text.log"); hb=$(text_hash "$OUT/$B.text.log"); hc=$(text_hash "$OUT/$C.text.log")
say "    A=$ha B=$hb C=$hc"
if [ -n "$ha" ] && [ "$ha" = "$hb" ] && [ "$ha" = "$hc" ]; then
    ok "identical text across default / declined / kill-switch"
else
    bad "the arms' text differs (the transport must not change a value)"
fi
fi   # SECTIONS: A-D

if want E; then
say ""
say "--- E. the stage-slot event ownership on a LAYER split (2 devices, depth 3, r442 / PR #438)"
# One device cannot see this class: a single backend owns every slot, so its own event is always the right one.
# Two devices + an ODD pinned depth + a host-expert MoE shape is the configuration that alternates the slot's
# owner between the two backends' slot memories.
if [ ! -s "$LAYER_MODEL" ]; then
    bad "no layer-split model at $LAYER_MODEL (set LAYER_MODEL): a vacuous E is worse than none, so this REFUSES"
else
    E1=$(run_layer_arm e-on)
    E2=$(run_layer_arm e-pipe-off GGML_SCHED_PIPELINE=0)
    say "    model=$(basename "$LAYER_MODEL")  devices=$LAYER_DEV  depth=3 (GGML_SCHED_PIPELINE_BUFS)"

    # non-vacuity: the pipeline must really have run, at the pinned depth, over host-weight splits
    epipe=$(sed -nE 's/.*pipeline staging: ([0-9]+) host-weight split\(s\), ([0-9]+) buffer\(s\).*/\1 \2/p' "$OUT/$E1.log" | head -1)
    enh=${epipe% *}; edepth=${epipe#* }
    say "    pipeline census: ${enh:-?} host-weight split(s), ${edepth:-?} buffer(s)"
    if [ -n "${enh:-}" ] && [ "${enh:-0}" -gt 0 ] && [ "${edepth:-0}" = 3 ]; then
        ok "the pipeline staged $enh host-weight split(s) at the pinned depth 3"
    else
        bad "the pipeline did not stage at depth 3 (census '${epipe:-missing}'): E is vacuous on this shape"
    fi
    ndev=$(grep -oE 'using device (ROCm|CUDA)[0-9]+' "$OUT/$E1.log" | sort -u | wc -l)
    [ "${ndev:-0}" -ge 2 ] && ok "the model loaded on $ndev devices (a LAYER split, not one backend)" \
        || bad "the model loaded on ${ndev:-0} device(s): the layer-split shape was not reached"

    he1=$(text_hash "$OUT/$E1.text.log"); he2=$(text_hash "$OUT/$E2.text.log")
    say "    text: pipeline-on=$he1  pipeline-off=$he2"
    if [ -n "$he1" ] && [ "$he1" = "$he2" ]; then
        ok "identical text with the pipeline on and off (the transport must not change a value)"
    else
        bad "the pipeline changed the text ($he1 vs $he2) -- the ordering, not the transport, moved a value"
    fi

    if "$HERE/scripts/check-gpu-faults.sh" --quiet --since "1 hour ago" \
            --log "$OUT/$E1.text.log" --log "$OUT/$E1.log" \
            --log "$OUT/$E2.text.log" --log "$OUT/$E2.log" >/dev/null 2>&1; then
        ok "no GPU fault in either arm (kernel journal + both logs)"
    else
        bad "a GPU fault was recorded during E (run scripts/check-gpu-faults.sh --since '1 hour ago' by hand)"
    fi
fi
fi   # SECTIONS: E

if want F; then
say ""
say "--- F. the floor is PER DEVICE and a decline wins over the pair (TODO #471 / r500)"
# Two cards with different fills, and a floor between them.  The gate measures each card ALONE first and derives
# the floor, so the arm is reachable on any mixed pair instead of hard-coding this box's numbers.
ndev=$(HIP_VISIBLE_DEVICES="$MIX_DEV" "$CLI" --list-devices 2>/dev/null | grep -cE '^[[:space:]]+(ROCm|CUDA)[0-9]+:')
if [ "${ndev:-0}" -lt 2 ]; then
    say "    SKIP: MIX_DEV=$MIX_DEV names ${ndev:-0} device(s) -- a mixed-link pair needs two." \
        "This arm is NOT passed."
else
    mdev0=${MIX_DEV%%,*}
    mdev1=${MIX_DEV#*,}; mdev1=${mdev1%%,*}
    RUN_TEXT=0 RUN_DEV="$mdev0" F0=$(run_arm mix-card-a GGML_SCHED_STAGE_FILL_GBPS=1)
    RUN_TEXT=0 RUN_DEV="$mdev1" F1=$(run_arm mix-card-b GGML_SCHED_STAGE_FILL_GBPS=1)
    f0=$(probe_gbps "$OUT/$F0.log"); f1=$(probe_gbps "$OUT/$F1.log")
    say "    card $mdev0 fills ${f0:-?} GB/s, card $mdev1 fills ${f1:-?} GB/s (each measured alone)"
    if [ -z "${f0:-}" ] || [ -z "${f1:-}" ]; then
        bad "a card did not print its fill rate, so no floor can be placed between them"
    elif awk -v a="$f0" -v b="$f1" -v d="$MIX_MIN_DIFF" \
            'BEGIN{lo=(a<b?a:b); hi=(a<b?b:a); exit !(hi > 0 && (hi-lo)/hi*100.0 < d)}'; then
        say "    SKIP: the two cards fill within ${MIX_MIN_DIFF} % of each other (a homogeneous box cannot reach" \
            "this arm).  F is NOT passed."
    else
        # The floor: the midpoint between the two measured fills (integer GB/s, kept strictly between them).
        floor=$(awk -v a="$f0" -v b="$f1" 'BEGIN{printf "%d", int((a+b)/2.0)}')
        lo=$(awk -v a="$f0" -v b="$f1" 'BEGIN{print (a<b?a:b)}')
        hi=$(awk -v a="$f0" -v b="$f1" 'BEGIN{print (a<b?b:a)}')
        if awk -v f="$floor" -v lo="$lo" -v hi="$hi" 'BEGIN{exit !(f > lo && f < hi)}'; then
            say "    floor = $floor GB/s (between $lo and $hi)"
            # the fast card is the one with the higher fill; it must be the one that keeps alone.
            if awk -v a="$f0" -v b="$f1" 'BEGIN{exit !(a >= b)}'; then fastdev=$mdev0; slowdev=$mdev1; fastf=$f0;
                                                          else fastdev=$mdev1; slowdev=$mdev0; fastf=$f1; fi
            RUN_TEXT=1 RUN_DEV="$MIX_DEV" MIX=$(run_arm mix-pair GGML_SCHED_STAGE_FILL_GBPS=$floor)
            RUN_TEXT=1 RUN_DEV="$MIX_DEV" MIXOFF=$(run_arm mix-pair-keepup-off GGML_SCHED_STAGE_FILL_GBPS=$floor \
                                                        GGML_SCHED_STAGE_FILL_KEEPUP=0)
            RUN_TEXT=0 RUN_DEV="$MIX_DEV" MIXLOW=$(run_arm mix-pair-lowfloor GGML_SCHED_STAGE_FILL_GBPS=1)
            RUN_TEXT=0 RUN_DEV="$fastdev" MIXFAST=$(run_arm mix-fast-alone GGML_SCHED_STAGE_FILL_GBPS=$floor)
            RUN_TEXT=0 RUN_DEV="$slowdev" MIXSLOW=$(run_arm mix-slow-alone GGML_SCHED_STAGE_FILL_GBPS=$floor)

            say "    pair@$floor transport_req: $(transport_req_all "$OUT/$MIX.log")"
            say "    pair@1     transport_req: $(transport_req_all "$OUT/$MIXLOW.log")"
            say "    fast($fastdev) alone: $(transport_req_all "$OUT/$MIXFAST.log")   slow($slowdev) alone: $(transport_req_all "$OUT/$MIXSLOW.log")"
            nmixdev=$(slab_devs "$OUT/$MIX.log")
            if [ "${nmixdev:-0}" -ge 2 ]; then
                ok "the pair arm really ran on $nmixdev devices"
            else
                bad "the pair arm answered for ${nmixdev:-0} device(s): F would be vacuous"
            fi
            # 1. the slow card's decline must win process-wide: EVERY device reads 0.00.
            if [ "${nmixdev:-0}" -ge 1 ] && \
               ! grep -E 'SLAB_INIT dev=[0-9]+' "$OUT/$MIX.log" | grep -qvE 'transport_req=0\.00 GiB'; then
                ok "the pair carved NO transport region on either device (a decline wins)"
            else
                bad "the pair still carved somewhere: $(transport_req_all "$OUT/$MIX.log") (the slow card's decline did not win)"
            fi
            grep -q 'BELOW it' "$OUT/$MIX.log" \
                && ok "the slow card's fill check fired BELOW the floor on the pair" \
                || bad "no device reported BELOW it on the pair: the slow card was not probed"
            # 2. non-vacuity: the SHAPE carves at a floor under both cards, so the zero above is the floor's.
            if [ "$(slab_devs "$OUT/$MIXLOW.log")" -ge 2 ] && \
               ! grep -E 'SLAB_INIT dev=[0-9]+' "$OUT/$MIXLOW.log" | grep -qE 'transport_req=0\.00 GiB'; then
                ok "the same pair at a floor under both cards carves on every device"
            else
                bad "the pair carved nothing even at GGML_SCHED_STAGE_FILL_GBPS=1: the shape never reached the transport"
            fi
            # 3. non-vacuity: the FAST card alone at that floor keeps (so the floor is between the cards).
            rf=$(transport_req "$OUT/$MIXFAST.log")
            awk -v v="${rf:-0}" 'BEGIN{exit !(v>0)}' \
                && ok "the fast card ALONE at $floor GB/s still carves ($rf GiB): the floor is between the cards" \
                || bad "the fast card alone carved nothing at $floor GB/s (${rf:-?} GiB): the floor is not between the cards"
            # 4. non-vacuity: the SLOW card alone declines -- this is the pre-fix build's pair answer.
            rs=$(transport_req "$OUT/$MIXSLOW.log")
            awk -v v="${rs:-1}" 'BEGIN{exit !(v==0)}' \
                && ok "the slow card ALONE at $floor GB/s declines (0.00 GiB) -- and the pair now does too" \
                || bad "the slow card alone carved ${rs:-?} GiB at $floor GB/s, so this box is not mixed at this floor"
            # 5. text: the transport must not change a value.
            hm=$(text_hash "$OUT/$MIX.text.log"); ho=$(text_hash "$OUT/$MIXOFF.text.log")
            say "    text: pair@$floor=$hm  pair@$floor+keepup-off=$ho"
            if [ -n "$hm" ] && [ "$hm" = "$ho" ]; then
                ok "identical text across the pair's floor and kill-switch arms"
            else
                bad "the pair's text differs between the floor and kill-switch arms ($hm vs $ho)"
            fi
        else
            bad "could not place a floor between the two cards (${f0:-?} / ${f1:-?} GB/s)"
        fi
    fi
fi
fi   # SECTIONS: F

if want G; then
say ""
say "--- G. the tensor split consumes its staged slots IN PLACE (TODO #388, r501)"
gndev=$(HIP_VISIBLE_DEVICES="$G_DEV" "$CLI" --list-devices 2>/dev/null | grep -cE '^[[:space:]]+(ROCm|CUDA)[0-9]+:')
if [ ! -s "$G_MODEL" ]; then
    bad "no tensor-split model at $G_MODEL (set G_MODEL): a vacuous G is worse than none, so this REFUSES"
elif [ "${gndev:-0}" -lt 2 ]; then
    bad "G_DEV=$G_DEV names ${gndev:-0} device(s): the Meta staged transport needs a TWO-DEVICE -sm tensor split"
else
    GIN=$(run_split_arm g-inplace GGML_SCHED_DEVGATHER=0)
    GDR=$(run_split_arm g-inplace-off GGML_SCHED_DEVGATHER=0 GGML_STAGE_META_INPLACE=0)
    GGA=$(run_split_arm g-gather GGML_SCHED_DEVGATHER=2)
    say "    devices=$G_DEV  model=$(basename "$G_MODEL")  arena=${G_CACHE_MIB} MiB/device  -c $G_CTX -ub $G_UB"

    gset=$(pv_field set "$OUT/$GIN.log"); gsrv=$(pv_field served "$OUT/$GIN.log")
    gdec=$(pv_field declined "$OUT/$GIN.log")
    say "    in-place census: set=${gset:-?} served=${gsrv:-?} declined=${gdec:-?}"
    if [ -z "${gset:-}" ]; then
        bad "no 'staged in-place' census in the arm: this build's transport drains every slot (pre-r501), so the" \
            "in-place consume is absent rather than unmeasured"
    elif [ "${gset:-0}" -gt 0 ] && [ "${gsrv:-0}" -gt 0 ]; then
        ok "every staged chunk registered an identity view and the cache SERVED it ($gset set / $gsrv served)"
    elif grep -q 'BELOW it' "$OUT/$GIN.log"; then
        say "    SKIP: this box's staged fill is BELOW the floor, so no region was carved and nothing staged." \
            "G is NOT passed."
    else
        bad "the staged transport never engaged on this shape (set=${gset:-missing} served=${gsrv:-missing}):" \
            "G would be vacuous, so it fails rather than passes"
    fi
    grep -q 'consumed IN PLACE' "$OUT/$GIN.log" \
        && ok "the transport reports the in-place consume at -lv 4" \
        || bad "the transport's in-place line is missing (the drain form may still be the default)"

    gset0=$(pv_field set "$OUT/$GDR.log"); gsrv0=$(pv_field served "$OUT/$GDR.log")
    say "    kill-switch census: set=${gset0:-?} served=${gsrv0:-?}"
    if [ "${gset0:-x}" = "0" ] && [ "${gsrv0:-x}" = "0" ]; then
        ok "GGML_STAGE_META_INPLACE=0 restores the drain copy (no views registered, none served)"
    else
        bad "the kill switch did not restore the drain (set=${gset0:-?} served=${gsrv0:-?})"
    fi
    grep -q 'consumed by a device-to-device drain copy' "$OUT/$GDR.log" \
        && ok "the kill-switch arm says it drains" \
        || bad "the kill-switch arm did not report the drain form"

    hi=$(text_hash "$OUT/$GIN.text.log"); hd=$(text_hash "$OUT/$GDR.text.log"); hg=$(text_hash "$OUT/$GGA.text.log")
    say "    text: in-place=$hi  drain=$hd  gather=$hg"
    if [ -n "$hi" ] && [ "$hi" = "$hd" ] && [ "$hi" = "$hg" ]; then
        ok "identical text across the in-place, drain and gather arms (a consume form changes no value)"
    else
        bad "the arms' text differs ($hi / $hd / $hg): the consume form changed a value"
    fi
fi
fi   # SECTIONS: G

if want H; then
say ""
say "--- H. the slab-inactive headroom cap degrades to serial/gather cleanly (r632 / PR #637)"
if [ ! -s "$H_MODEL" ]; then
    bad "no cap-arm model at $H_MODEL (set H_MODEL): a vacuous H is worse than none, so this REFUSES"
else
    H_OK=$(run_cap_arm h-uncapped)
    H_CA=$(run_cap_arm h-capped GGML_CUDA_OPTIONAL_ALLOC_MIN_FREE_MIB="$H_FLOOR_MIB")
    H_OF=$(run_cap_arm h-cap-off GGML_CUDA_OPTIONAL_ALLOC_MIN_FREE_MIB="$H_FLOOR_MIB" GGML_SCHED_PIPE_WDDM_CAP=0)
    say "    model=$(basename "$H_MODEL")  device=$H_DEV  slab=0  cache=${H_CACHE_MIB} MiB  floor-arm=${H_FLOOR_MIB} MiB"
    uh=$(sed -nE 's/.*pipeline staging: ([0-9]+) host-weight split\(s\), ([0-9]+) buffer\(s\).*/\1 \2/p' "$OUT/$H_OK.log" | head -1)
    uh_n=${uh% *}; uh_d=${uh#* }
    if [ -n "${uh_n:-}" ] && [ "${uh_n:-0}" -gt 0 ] && [ "${uh_d:-0}" -gt 0 ]; then
        ok "the uncapped slab-inactive arm staged ($uh_n host-weight split(s), $uh_d buffer(s))"
    else
        bad "the uncapped slab-inactive arm did not stage (census '${uh:-missing}'): H would be vacuous"
    fi
    grep -q 'pipeline staging depth capped' "$OUT/$H_CA.log" \
        && ok "the capped arm reports the depth cap" \
        || bad "the capped arm did not print the depth cap"
    grep -q 'falling back to serial/gather path' "$OUT/$H_CA.log" \
        && ok "the capped arm names the serial/gather fallback" \
        || bad "the capped arm did not name the serial/gather fallback"
    if grep -q 'pipeline staging: [0-9].*host-weight split' "$OUT/$H_CA.log"; then
        bad "the capped arm still printed a staging census (expected depth 0 / no staging ring)"
    else
        ok "the capped arm did not stage (depth 0)"
    fi
    if grep -q 'pipeline staging depth capped' "$OUT/$H_OF.log"; then
        bad "GGML_SCHED_PIPE_WDDM_CAP=0 still capped the depth"
    else
        ok "GGML_SCHED_PIPE_WDDM_CAP=0 restores the legacy depth (no cap)"
    fi
    oh=$(sed -nE 's/.*pipeline staging: ([0-9]+) host-weight split\(s\), ([0-9]+) buffer\(s\).*/\1 \2/p' "$OUT/$H_OF.log" | head -1)
    oh_n=${oh% *}; oh_d=${oh#* }
    if [ -n "${oh_n:-}" ] && [ "${oh_n:-0}" -gt 0 ] && [ "${oh_d:-0}" -gt 0 ]; then
        ok "the kill-switch arm keeps the legacy staging depth ($oh_n host-weight split(s), $oh_d buffer(s))"
    else
        bad "the kill-switch arm has no legacy staging census ('${oh:-missing}')"
    fi
    grep -q 'optional device allocation refused' "$OUT/$H_OF.log" \
        && ok "the pre-existing optional-allocation floor still refused the over-headroom fill (kill-switch arm)" \
        || bad "the kill-switch arm did not show the optional floor refusing the allocation"
    h0=$(text_hash "$OUT/$H_OK.text.log"); hc=$(text_hash "$OUT/$H_CA.text.log"); ho=$(text_hash "$OUT/$H_OF.text.log")
    say "    text: uncapped=$h0  capped=$hc  cap-off=$ho"
    if [ -n "$h0" ] && [ "$h0" = "$hc" ] && [ "$h0" = "$ho" ]; then
        ok "identical text across uncapped / capped / kill-switch (the depth decision changes no value)"
    else
        bad "the arms' text differs ($h0 / $hc / $ho): the depth cap changed a value"
    fi
fi
fi   # SECTIONS: H

say ""
if [ $fail -eq 0 ]; then
    say "gate-stage-keepup: PASS"
    [ "${KEEP:-0}" = 1 ] || rm -rf "$OUT"
    exit 0
fi
say "gate-stage-keepup: FAIL (logs kept in $OUT)"
exit 1
