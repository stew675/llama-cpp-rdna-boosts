#!/usr/bin/env bash
# QSA derived-visibility multi-sequence purity gate (issue #445).
#
# WHY THIS EXISTS
#   qwen4exp's QSA sparse attention can DERIVE a cell's visibility from two compact keys instead of
#   reading the packed kq mask: a cell carries `cell_vis[cell]`, a query token carries `q_vis[token]`, a
#   cell is visible iff `0 <= cell_vis[cell] <= q_vis[token]`.  The mask holds exactly 0.0h / -INFINITY at
#   the same positions, so the two forms are a drop-in equivalence and the derived one saves ~800 MiB of
#   compute buffer -- it is the default for every qwen4exp batch.
#
#   The derived keys were filled PER STREAM and a stream is not a sequence.  A unified KV cache
#   (`--kv-unified`, the server's multi-slot default) holds every sequence of the ubatch in ONE stream,
#   and the split concatenates each sequence's tokens into that one ubatch, so `seq_of_stream` was the
#   ubatch's FIRST token's sequence: every other sequence's cells were marked foreign (-1) and the first
#   sequence's cells became visible to all of them.  A token then read another sequence's context.  The
#   reporters saw it as answers that talked about a peer request's prompt (@overdoingism, gfx1201, MTP-3
#   verify batches; @mrkucuk, gfx1100, whose logits-level S-tokens-x-W-sequences table also cleared the
#   MTP of blame: any multi-sequence ubatch wider than the 8-token dense decode band reads the first
#   sequence's cells, verify or plain decode or prefill chunk).
#
#   Text undercounts this class of defect -- a lost or gained far-context cell only moves an answer when
#   the answer leans on it -- so this gate is a LOGITS gate: no text, no sampling, no judgement.
#
# WHAT IT CHECKS
#   `tests/test-qsa-multiseq-purity.cpp` prefills each of S sequences on its own region of a corpus, then
#   decodes S x W teacher-forced tokens as ONE batch (the shape that reaches the derived path: more than
#   the 8-token dense decode band) and prints a hash of every row's logits.  Each shape is run twice, in
#   two processes because the switch is read once per process:
#
#     derived  GGML_QSA_DERIVED_VIS unset (1)   -- the delivery default: cell_vis/q_vis/q_vis_col
#     mask     GGML_QSA_DERIVED_VIS=0           -- the uploaded mask, the REFERENCE (it carries each
#                                                  token's own seq_has, so it cannot leak)
#
#   HARD  * every row's logits hash is IDENTICAL between the two arms, for every shape.  Not "close": the
#           two forms carry the same values and the same fp16 constants, so the reference build reads the
#           same numbers.  On the pre-fix tree (r450, tree a82e836ba) the 4x4 shape read 12 of its 16 rows
#           different and moved 4 top-1 tokens -- and sequence 0's rows were pure, which is the signature
#           of `seq_of_stream` being sequence 0.
#   HARD  * the derived arm is NOT VACUOUS: its census must report `census derived_vis=1 multiseq=1` on
#           every multi-sequence shape, i.e. the derived form was built AND the batch really carried more
#           than one sequence column.  A batch that fell back to the mask (a coupled token) would print
#           the same hashes twice and prove nothing.
#   HARD  * the switch is real: the reference arm's census reports `derived_vis=0`.
#   HARD  * `joint_rows` is the shape's S*W (a decode that silently split the batch would hash fewer rows).
#   INFO  the joint hash and the row count per shape and arm.
#
# Usage:
#   ./gate-qsa-multiseq-purity.sh [--keep] [--share-only]
#
# Environment:
#   LLAMA_TEST  the probe binary      (default: ~/llama.cpp/build-rocm/bin/test-qsa-multiseq-purity)
#   MODEL       a qwen4exp GGUF       (default: Qwen4-35B-A3B Q8_0 shard 1)
#   PROMPT      the corpus            (default: prompts/kld-corpus-35b-in-domain.txt, 25.7k tokens --
#                                      the probe needs S*(P+W)+8 and gives every sequence its own region)
#   SHAPES      `;`-separated "S W P" triples (default: 4 4 2048;10 1 2048;2 512 2048;4 256 2048;2 4 2048;2 1 2048)
#               the 10x1 arm is a plain multi-slot decode (no draft, ten busy slots); the 2x512 / 4x256
#               arms are prefill-sized and reach the qsa3 packed-block WMMA kernel on a gqa-12 model; the
#               2x4 / 2x1 arms are the <=8-token verify-band shapes (n_tokens <= QSA_DECODE_BAND)
#   SHARE       1 = also run the shared-prefix arm (one prefill + llama_memory_seq_cp, so every cell
#               belongs to every sequence: the case only a per-sequence column can express)
#   KV          the K/V cache type    (default q8_0, the reporters' cache; f16 is the second arm)
#   GPU         HIP_VISIBLE_DEVICES   (default 0,1,2 -- a 35B Q8_0 needs the multi-device split)
#   UB / NGL    the probe's n_ubatch / n_gpu_layers (default: the probe's own)
#
# exit: 0 all shapes PASS; 1 otherwise.

set -u -o pipefail

cd "$(dirname "$0")/.."

KEEP=0
SHARE_ONLY=0
for arg in "$@"; do
    case "$arg" in
        --keep)       KEEP=1 ;;
        --share-only) SHARE_ONLY=1 ;;
        -h|--help)    sed -n '2,60p' "$0" | sed 's/^# \{0,1\}//'; exit 0 ;;
        *) echo "unknown argument: $arg" >&2; exit 1 ;;
    esac
done

LLAMA_TEST="${LLAMA_TEST:-$HOME/llama.cpp/build-rocm/bin/test-qsa-multiseq-purity}"
MODEL="${MODEL:-/llm/models/Qwen4/35B-A3B/Q8_0/Qwen4-35B-A3B-Q8_0-00001-of-00002.gguf}"
PROMPT="${PROMPT:-prompts/kld-corpus-35b-in-domain.txt}"
KV="${KV:-q8_0}"
GPU="${GPU:-0,1,2}"
export HIP_VISIBLE_DEVICES="$GPU"
export KV
# the <=8-token arms must reach the QSA sparse scorer/derived-cache path on gfx1201 too (the dense decode
# policy would otherwise take them below the indexer selection width); override the env to test another arm.
export LLAMA_QSA_DENSE_DECODE_UNTIL="${LLAMA_QSA_DENSE_DECODE_UNTIL:-0}"
[ -n "${UB:-}" ]  && export UB
[ -n "${NGL:-}" ] && export NGL

SHAPES="${SHAPES:-"4 4 2048;10 1 2048;2 512 2048;4 256 2048;2 4 2048;2 1 2048"}"
WANT_SHARE="${SHARE:-1}"   # check_shape sets SHARE per arm, so the request is kept separately

OUT=$(mktemp -d "${TMPDIR:-/tmp}/gate-qsa-multiseq.XXXXXX")
trap '[ "$KEEP" = 1 ] || rm -rf "$OUT"' EXIT

fail=0
pass=0
pass_note() { echo "  PASS  $*"; pass=$((pass + 1)); }
hard()      { echo "  HARD  $*"; fail=$((fail + 1)); }
info()      { echo "  info  $*"; }

echo "== gate-qsa-multiseq-purity (issue #445) =="
echo "probe  : $LLAMA_TEST"
echo "model  : $MODEL"
echo "prompt : $PROMPT"
echo "kv     : $KV   gpu: $GPU"
echo

[ -x "$LLAMA_TEST" ] || { echo "the probe is missing: $LLAMA_TEST" >&2; exit 1; }
[ -f "$MODEL" ]      || { echo "no model at $MODEL" >&2; exit 1; }
[ -f "$PROMPT" ]     || { echo "no corpus at $PROMPT" >&2; exit 1; }

# one arm: run the probe and keep the row hashes, the joint hash and the census
run_arm() { # $1 = shape tag, $2 = S W P, $3 = derived(1) | mask(0)
    local tag="$1" shp="$2" arm="$3"
    local log="$OUT/${tag}.$([ "$arm" = 1 ] && echo derived || echo mask).log"
    local env_prefix=()
    [ "$arm" = 0 ] && env_prefix=(GGML_QSA_DERIVED_VIS=0)
    # shellcheck disable=SC2086
    if ! env "${env_prefix[@]}" timeout 3600 "$LLAMA_TEST" "$MODEL" "$PROMPT" $shp > "$log" 2>&1; then
        echo "DECODE-FAILED"
        return
    fi
    echo "$log"
}

check_shape() { # $1 = label, $2 = "S W P", $3 = SHARE flag
    local label="$1" shp="$2" share="$3"
    local s w p
    read -r s w p <<< "$shp"
    local tag="${label}_${s}x${w}_p${p}"
    local want_rows=$((s * w))

    echo "-- $label  S=$s W=$w P=$p  (joint rows $want_rows)$([ "$share" = 1 ] && echo '  [shared prefix]')"

    local dlog mlog
    export SHARE="$share"
    dlog=$(run_arm "$tag" "$shp" 1)
    mlog=$(run_arm "$tag" "$shp" 0)
    export SHARE=0

    if [ "$dlog" = "DECODE-FAILED" ] || [ "$mlog" = "DECODE-FAILED" ]; then
        hard "$tag: the probe failed to run (see the logs under $OUT)"
        return
    fi

    local dhash mhash drows mrows
    dhash=$(sed -n 's/.*joint_hash=//p' "$dlog")
    mhash=$(sed -n 's/.*joint_hash=//p' "$mlog")
    drows=$(sed -n 's/^joint_rows=\([0-9]*\).*/\1/p' "$dlog")
    mrows=$(sed -n 's/^joint_rows=\([0-9]*\).*/\1/p' "$mlog")

    [ "$drows" = "$want_rows" ] || hard "$tag: the derived arm decoded $drows rows, expected $want_rows (the batch was split)"
    [ "$mrows" = "$want_rows" ] || hard "$tag: the reference arm decoded $mrows rows, expected $want_rows"

    # the census: the derived form must have been BUILT, and with more than one sequence column
    if grep -q '^census derived_vis=1 multiseq=1$' "$dlog"; then
        pass_note "$tag: the derived visibility really served this batch (derived_vis=1 multiseq=1)"
    else
        hard "$tag: the derived arm did not report 'derived_vis=1 multiseq=1' (vacuous: see $(basename "$dlog"))"
    fi
    if grep -q '^census derived_vis=0' "$mlog"; then
        pass_note "$tag: the reference arm really took the uploaded mask"
    else
        hard "$tag: the reference arm did not report derived_vis=0 (the switch did not reach the graph)"
    fi

    # the oracle: every row, bit for bit
    local drow mrow
    drow=$(sed -n 's/^row=.*hash=//p' "$dlog")
    mrow=$(sed -n 's/^row=.*hash=//p' "$mlog")
    local n_rows
    n_rows=$(printf '%s\n' "$drow" | grep -c .)
    if [ "$drow" = "$mrow" ] && [ "$n_rows" = "$want_rows" ]; then
        pass_note "$tag: all $n_rows rows bit-identical to the uploaded mask (joint ${dhash})"
    else
        local n_diff
        n_diff=$(diff <(printf '%s\n' "$drow") <(printf '%s\n' "$mrow") | grep -c '^<')
        hard "$tag: $n_diff of $n_rows rows differ from the uploaded mask (derived ${dhash:-?} vs mask ${mhash:-?})"
        paste <(printf '%s\n' "$drow") <(printf '%s\n' "$mrow") | awk '$1 != $2 { printf "        row %2d  derived %s  mask %s\n", NR-1, $1, $2 }' | head -8
    fi
    info "$tag: joint derived ${dhash:-?} / mask ${mhash:-?}"
    echo
}

if [ "$SHARE_ONLY" = 1 ]; then
    WANT_SHARE=1
    check_shape shared "4 4 2048" 1
else
    # one arm per shape; every one of them must have S*W > the 8-token dense decode band
    IFS=';' read -r -a ARMS <<< "$SHAPES"
    for a in "${ARMS[@]}"; do
        check_shape multiseq "$(echo "$a" | tr -s ' ' | sed 's/^ *//; s/ *$//')" 0
    done
    if [ "$WANT_SHARE" = 1 ]; then
        check_shape shared "4 4 2048" 1
    fi
fi

echo "== $pass checks passed, $fail HARD failures =="
[ "$fail" = 0 ] || { echo "GATE FAIL"; exit 1; }
echo "GATE PASS"
