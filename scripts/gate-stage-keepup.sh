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
# USAGE
#   scripts/gate-stage-keepup.sh            # GPU0 (or HIP_VISIBLE_DEVICES) for A-D, LAYER_DEV (0,2) for E
#   DEV=1 scripts/gate-stage-keepup.sh      # the slow-link card: the arm A-D was written on
#   KEEP=1 keeps the arms' logs.
#
# Model: the field Flash-Next IQ3_XXS tree (the shape every transport measurement in this delivery uses) for
# A-D.  It needs ~40 GB of RAM for the pinned pool; a box that cannot hold it must skip this gate, not shrink
# it.  Section E needs a host-expert MoE model on TWO devices and REFUSES (a FAIL, not a skip) without one:
# `LAYER_MODEL` (default the Qwen3.6-35B-A3B UD-Q4_K_M file), `LAYER_DEV` (default `0,2`), `LAYER_CACHE_MIB`
# (default 2048 -- a fully resident table is served in place and never staged).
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
GEN=${GEN:-24}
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
# census run (-lv 4, the numbers).  AGENTS.md: a hash and a census are two runs.
run_arm() {
    local tag=$1; shift
    local tlog="$OUT/$tag.text.log" clog="$OUT/$tag.log"
    local common=(-m "$MODEL" --fit off -ngl all --n-cpu-moe 47 --host-experts pool --load-mode auto
                  --lazy-mode on -c "$CTX" -b "$UB" -ub "$UB" -fa on -ctk q8_0 -ctv q8_0 -t 8
                  --cache-ram 0 --temp 0 --seed 42 -n "$GEN" -f "$PROMPT"
                  --single-turn --no-display-prompt --no-warmup)
    ( cd "$MODEL_DIR" && env HIP_VISIBLE_DEVICES="$DEV" MOE_HOST_POOL_RAM_PCT=85 MOE_HOST_LIMIT_FRAC=85 \
        GGML_CUDA_SLAB_HEADROOM_MIB=1536 MOE_GATHER_NSPLIT=4 MOE_EXPERT_HEATMAP=0 \
        GGML_CUDA_SLAB_STATS=1 "$@" \
        timeout 420 "$CLI" "${common[@]}" > "$tlog" 2>&1 )
    local trc=$?
    ( cd "$MODEL_DIR" && env HIP_VISIBLE_DEVICES="$DEV" MOE_HOST_POOL_RAM_PCT=85 MOE_HOST_LIMIT_FRAC=85 \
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

say ""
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

say ""
if [ $fail -eq 0 ]; then
    say "gate-stage-keepup: PASS"
    [ "${KEEP:-0}" = 1 ] || rm -rf "$OUT"
    exit 0
fi
say "gate-stage-keepup: FAIL (logs kept in $OUT)"
exit 1
