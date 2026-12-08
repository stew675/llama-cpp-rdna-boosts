#!/usr/bin/env bash
# Recurrent-state graph shape gate -- GitHub issue #418, upstream ggml-org/llama.cpp#33399.
#
# WHY THIS EXISTS
#   `build_rs` emits three copies per recurrent state tensor: the `rs_z` fill, the move of the gathered
#   states into their cells, and the copy of the extra states.  Upstream #30139 (`7b74cb92d`) made the
#   readers read the cache in place and, to hold the graph's SHAPE constant under `GGML_SCHED_NO_REALLOC`,
#   emits the move's `CPY` even when the move set has no rows -- so a hybrid's graph carries a dead copy per
#   state tensor, and a graph that is BUILT pays for it (~0.5 us per node of host work).  On Qwen3.8-27B that
#   was 288 of the reserve graph's nodes and 867 of an in-place decode graph's; a speculator rebuilds its
#   verify graph whenever the draft width changes, which is why the loss showed up as ~1 % tg with `draft-mtp`
#   and not on plain decode.
#
#   The delivery now emits a no-op only when it has rows (block `0012`), and the fix moves NO number: a
#   zero-row copy is nothing on the device.  So the claim is exactly two things -- the node count DROPS, and
#   every text is unchanged -- and neither can be seen by any other gate: no text arm can see a node count,
#   and a node count cannot see a wrong state.
#
#   It is also the class where the fix has a CRASH mode: an input no node consumes is never allocated, so
#   `rs_s_copy`'s host fill (five call sites, four of them in the hybrid wrappers) aborts in
#   `ggml_backend_buffer_is_host` on the first in-place ubatch unless it guards the null buffer.  Every arm
#   here therefore fails on an abort, and the pre-fix tree is this gate's negative control.
#
# ARMS
#   A  default                                   (the fix; the empty copies are not emitted)
#   B  `LLAMA_RS_KEEP_EMPTY_COPY=1`              (upstream's constant shape -- the A/B and the
#                                                 `GGML_SCHED_NO_REALLOC` fallback)
#   C  `GGML_FORCE_N_RS_SEQ=4` (`--ub 512`)      the SNAPSHOT engine (`from_cache == false`), where the
#                                                 readers read the gathered states instead of the cache
#   D  `--spec-type draft-mtp --spec-draft-n-max 3`  a speculator's verify graph
#   E  `-sm tensor` across `MULTI_DEVICES`       a split graph, on a MoE hybrid
#
#   A/B run on the primary model (one device); C/D on `MODEL_ALT`; E on `MODEL_MULTI`.  Every text arm runs
#   both sides of the switch.
#
# CONTRACT (HARD)
#   1. B's reserve graph is `>= 200` nodes larger than A's, and B's in-place decode graph (the
#      `sched_graph_realloc` line) is `>= 200` larger than A's.  The second is the non-vacuity check: a model
#      that never reads its states in place only loses the extra-state copy, and an arm whose decode graph
#      does not move never reached the path this gate exists for.
#   2. Every text arm reads ONE hash across the two sides of the switch (the same-seed greedy span).
#   3. No arm aborts, and the GPU journal is clean (`scripts/check-gpu-faults.sh` when present).
#   4. REFUSE (exit 2) a model that is not recurrent or hybrid -- `llama_memory_recurrent:` must appear in
#      the `-lv 4` load line, or every arm is vacuous.
#
#   `--self-test` runs the node-count check with the sides SWAPPED (`A` = keep, `B` = default): checks 1 and 2
#   must then FAIL, which is what proves they are reading the graph.
#
# COST: ~11 model loads, ~4-6 min on gfx1201 with the defaults (19 GB + 4 GB + 37 GB files).
# Exit: 0 PASS, 1 a failed check, 2 usage/prerequisite error.
set -uo pipefail

REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
HOME_DIR="${HOME:-/root}"

BUILD="${BUILD:-$HOME_DIR/llama.cpp/build-rocm}"
MODEL="${MODEL:-/llm/models/Qwen3.8/27B/Q5_K_XL/Qwen3.8-27B-UD-Q5_K_XL.gguf}"
MODEL_ALT="${MODEL_ALT:-/llm/models/Qwen3.5/4B/Q8_0/Qwen3.5-4B-Q8_0.gguf}"
MODEL_MULTI="${MODEL_MULTI:-/llm/models/Qwen3.6/35B-A3B/Q8_0/Qwen3.6-35B-A3B-Q8_0.gguf}"
PROMPT="${PROMPT:-$REPO_DIR/prompts/prose-rdna-boosts.txt}"
NGEN="${NGEN:-64}"
DEV="${DEV:-0}"
MULTI_DEVICES="${MULTI_DEVICES:-0,1,2}"
KEEP=""
TMP="$(mktemp -d)"
SELF=0
MIN_NODES="${MIN_NODES:-200}"

usage() { sed -n '2,/^set -uo/p' "${BASH_SOURCE[0]}" | sed 's/^# \?//; /^set -uo/d'; exit "${1:-0}"; }
while [ $# -gt 0 ]; do
    case "$1" in
        --build)         BUILD="$2"; shift 2 ;;
        --model)         MODEL="$2"; shift 2 ;;
        --model-alt)     MODEL_ALT="$2"; shift 2 ;;
        --model-multi)   MODEL_MULTI="$2"; shift 2 ;;
        --prompt)        PROMPT="$2"; shift 2 ;;
        --n)             NGEN="$2"; shift 2 ;;
        --device)        DEV="$2"; shift 2 ;;
        --multi-devices) MULTI_DEVICES="$2"; shift 2 ;;
        --self-test)     SELF=1; shift ;;
        -h|--help)       usage 0 ;;
        -*) echo "ERROR: unknown option: $1 (try --help)" >&2; exit 2 ;;
        *)  echo "ERROR: unexpected argument: $1 (try --help)" >&2; exit 2 ;;
    esac
done

CLI="$BUILD/bin/llama-cli"
[ -x "$CLI" ] || { echo "ERROR: no llama-cli at $CLI (--build)" >&2; exit 2; }
[ -r "$MODEL" ] || { echo "ERROR: model not readable: $MODEL" >&2; exit 2; }
[ -r "$PROMPT" ] || { echo "ERROR: prompt not readable: $PROMPT" >&2; exit 2; }

KEEP=1; DEF=0
if [ "$SELF" -eq 1 ]; then KEEP=0; DEF=1; fi

FAIL=0
fail() { echo "FAIL: $*" >&2; FAIL=1; }
pass() { echo "PASS: $*"; }

# arm_env <side> -- the two sides of the switch
arm_env() { echo "LLAMA_RS_KEEP_EMPTY_COPY=$([ "$1" = keep ] && echo "$KEEP" || echo "$DEF")"; }

run() { # <tag> <env...> -- <cli args...>; echoes the log path
    local tag="$1"; shift
    local envs="$1"; shift
    local log="$TMP/$tag.log"
    # shellcheck disable=SC2086
    env $envs timeout 7200 "$CLI" "$@" > "$log" 2>&1
    echo "$log"
}

text_of() { python3 "$REPO_DIR/scripts/extract-generated.py" "$1" 2>/dev/null; }

no_abort() { # log tag
    if grep -qE "GGML_ASSERT|terminate called|Segmentation fault|Aborted|failed to init model" "$1"; then
        fail "$2: abort (see $1)"; return 1
    fi
}

nodes_reserve() { grep -oE "sched_reserve: graph \(pp bs=[0-9]+, tg bs=[0-9]+\): nodes = [0-9]+" "$1" | head -1 | grep -oE "[0-9]+$"; }
nodes_decode()  { grep -oE "sched_graph_realloc: graph reallocation: nodes = [0-9]+" "$1" | head -1 | grep -oE "[0-9]+$"; }

echo "==> recurrent-state empty-copy gate (issue #418, upstream #33399)"
echo "    build=$BUILD"
echo "    model=$(basename "$MODEL")  alt=$(basename "$MODEL_ALT")  multi=$(basename "$MODEL_MULTI")"
echo "    prompt=$(basename "$PROMPT")  n=$NGEN  device=$DEV  multi=$MULTI_DEVICES"
[ "$SELF" -eq 1 ] && echo "    SELF-TEST: the two sides are SWAPPED; the node-count checks must fail"

# ---- 1/2: the node count (both sides, the primary model at -lv 4) -----------------------
declare -A R_NODES D_NODES
for side in default keep; do
    log="$(run "nodes-$side" "$(arm_env $side) HIP_VISIBLE_DEVICES=$DEV" \
        -m "$MODEL" -ngl 99 -fa on -f "$PROMPT" -n 8 --seed 42 --temp 0 \
        --no-display-prompt --single-turn -lv 4)"
    no_abort "$log" "nodes-$side" || continue
    if ! grep -q "llama_memory_recurrent:" "$log"; then
        echo "ERROR: $(basename "$MODEL") has no recurrent state ('llama_memory_recurrent:' absent) -- every" >&2
        echo "       arm of this gate would be vacuous.  Pass a recurrent or hybrid model with --model." >&2
        exit 2
    fi
    R_NODES[$side]="$(nodes_reserve "$log")"
    D_NODES[$side]="$(nodes_decode "$log")"
    echo "    $side: reserve=${R_NODES[$side]:-?} nodes, in-place decode=${D_NODES[$side]:-?} nodes"
done

for kind in R D; do
    declare -n N="${kind}_NODES"
    case "$kind" in R) what="reserve graph";; D) what="in-place decode graph";; esac
    if [ -z "${N[default]:-}" ] || [ -z "${N[keep]:-}" ]; then
        fail "$what: a node count is missing (reserve=${N[default]:-?}/${N[keep]:-?})"
        continue
    fi
    delta=$(( N[keep] - N[default] ))
    if [ "$delta" -ge "$MIN_NODES" ]; then
        pass "$what: keep-empty-copy ${N[keep]} -> default ${N[default]} nodes (-$delta)"
    else
        fail "$what: the default arm saves $delta nodes (< $MIN_NODES); keep=${N[keep]} default=${N[default]}"
    fi
done
unset -n N

# the decode graph must have been REACHED (non-vacuity): a run that never rebuilt a graph cannot show the
# in-place path at all
if [ -z "${D_NODES[default]:-}" ]; then
    fail "no 'sched_graph_realloc' line: the decode graph was never rebuilt, so the in-place path was not read"
fi

# ---- 3: the texts ----------------------------------------------------------------------
text_arm() { # <tag> <model> <env> <cli args...>
    local tag="$1" model="$2" envs="$3"; shift 3
    local a b
    a="$(run "$tag.keep"  "$envs $(arm_env keep)"  -m "$model" "$@")" || return 1
    b="$(run "$tag.default" "$envs $(arm_env default)" -m "$model" "$@")" || return 1
    no_abort "$a" "$tag.keep" || return 1
    no_abort "$b" "$tag.default" || return 1
    local ha hb
    ha="$(text_of "$a")"; hb="$(text_of "$b")"
    if [ -z "$ha" ] || [ -z "$hb" ]; then fail "$tag: no generated span in one arm ($a / $b)"; return 1; fi
    if [ "$ha" = "$hb" ]; then pass "$tag: $ha"; else fail "$tag: keep=[$ha] default=[$hb]"; fi
}

COMMON=(-ngl 99 -fa on -f "$PROMPT" -n "$NGEN" --seed 42 --temp 0 --no-display-prompt --single-turn)

text_arm dense-1dev "$MODEL" "HIP_VISIBLE_DEVICES=$DEV" "${COMMON[@]}"
text_arm dense-q8kv "$MODEL" "HIP_VISIBLE_DEVICES=$DEV" "${COMMON[@]}" -ctk q8_0 -ctv q8_0 -ub 512
text_arm snapshot   "$MODEL_ALT" "HIP_VISIBLE_DEVICES=$DEV GGML_FORCE_N_RS_SEQ=4" "${COMMON[@]}" -ub 512
text_arm mtp        "$MODEL_ALT" "HIP_VISIBLE_DEVICES=$DEV" "${COMMON[@]}" --spec-type draft-mtp --spec-draft-n-max 3
text_arm moe-tensor "$MODEL_MULTI" "HIP_VISIBLE_DEVICES=$MULTI_DEVICES" "${COMMON[@]}" -sm tensor

# ---- 4: the GPU journal ----------------------------------------------------------------
if [ -x "$REPO_DIR/scripts/check-gpu-faults.sh" ]; then
    if "$REPO_DIR/scripts/check-gpu-faults.sh" --since "30 min ago" > "$TMP/faults.log" 2>&1; then
        pass "GPU journal clean"
    else
        fail "GPU journal has a fault (see $TMP/faults.log)"
    fi
fi

echo
if [ "$SELF" -eq 1 ]; then
    # the swapped sides ARE the pre-fix tree's shape: the gate must reject them
    if [ "$FAIL" -eq 1 ]; then echo "SELF-TEST=PASS (the gate rejected the pre-fix shape; logs: $TMP)"; exit 0; fi
    echo "SELF-TEST=FAIL (the gate accepted the pre-fix shape)" >&2
    exit 1
fi
if [ "$FAIL" -eq 0 ]; then
    echo "RS_EMPTY_COPY=PASS (logs: $TMP)"
    exit 0
fi
echo "RS_EMPTY_COPY=FAIL (logs: $TMP)" >&2
exit 1
