#!/usr/bin/env bash
# Embeddings-read gate -- the width contract between a model's graph and every reader (TODO #394, r486).
#
# WHY THIS EXISTS:
#   `llama_context::decode` reads the embedding output with a row width.  It used to take that width from
#   `hparams.n_embd_out()` -- the model's DECLARED output width -- while the graph tensor it copies from is
#   `n_embd` wide on a model that declares its output width for its wide nextn hidden instead (qwen4exp / hc
#   and deepseek4: `hc_mult x n_embd`, measured 8192 vs 2048 on Qwen4-35B-A3B).  The two differ, so:
#     * at more than one output token the read asked `n_outputs x n_embd_out` floats of a tensor holding
#       `n_outputs x n_embd` and ggml's device-side bounds check aborted the request ("tensor read out of
#       bounds", an abort at the warm-up batch, i.e. the server never even answered); and
#     * at ONE output token it did not abort and silently handed out `hc_mult` tensor rows as one embedding.
#   The delivery had NO embeddings coverage at all (no gate, no arm), which is why nothing caught it.  This
#   gate is that coverage: it asserts the width the wire actually carries, on both pooling families and on a
#   control model where the two widths are equal (so a "fix" that moves a normal model is caught too).
#
# THE ORACLE IS THE WIDTH, NOT THE TEXT:  an embeddings answer has no greedy text to hash, and the values
#   themselves move with any kernel change.  What must hold is that the row the API/HTTP layer hands out is the
#   width the model's graph produced -- so every arm parses the vector LENGTH out of the /embedding response and
#   compares it to the model's own `n_embd` (parsed from the loader's `print_info` line, not hard-coded).
#
# THE ARMS:
#   1. qwen4exp/hc, pooling none, a MULTI-token prompt: no abort, one row per prompt token, width == n_embd.
#      (The pre-fix tree aborts here -- it never answers.)
#   2. qwen4exp/hc, pooling none, a ONE-token prompt: width == n_embd.  (The silent arm: pre-fix this returns
#      `hc_mult` rows' worth of floats as if they were one row, and no abort marks it.)
#   3. qwen4exp/hc, pooling MEAN: width == n_embd (the pooled reader had the same over-read, with a wrong
#      per-sequence offset on top).
#   4. the CONTROL: a model whose `n_embd_out == n_embd`, pooling none, multi-token: width == n_embd and one row
#      per token -- the fix must not move a model it was never about.
#   Non-vacuity: arm 1's model must really declare `n_embd_out != n_embd`, or the gate reports SKIP rather than
#   a PASS that proves nothing.
#
# Usage:
#   scripts/gate-embeddings.sh                 # all arms
#   scripts/gate-embeddings.sh --quick         # arms 1 + 2 only (the abort + the silent read)
#   EMBD_MODEL=<qwen4exp.gguf> EMBD_CONTROL=<dense.gguf> scripts/gate-embeddings.sh
#
# Env: BUILD (default ~/llama.cpp/build-rocm), DEVICES (HIP_VISIBLE_DEVICES, default 0), PORT.
# A model that is a split GGUF is passed by its `-00001-of-0000N.gguf` part, as llama.cpp expects.

set -u

BUILD="${BUILD:-$HOME/llama.cpp/build-rocm}"
BIN="$BUILD/bin"
SRV="$BIN/llama-server"
CLI="$BIN/llama-cli"
DEVICES="${DEVICES:-0}"
PORT="${PORT:-18095}"
QUICK=0
for arg in "$@"; do
    case "$arg" in
        --quick) QUICK=1 ;;
        -h|--help) sed -n '2,45p' "$0" | sed 's/^# \{0,1\}//'; exit 0 ;;
        *) echo "gate-embeddings: unknown argument: $arg" >&2; exit 2 ;;
    esac
done

for f in "$SRV" "$CLI"; do
    [ -x "$f" ] || { echo "gate-embeddings: missing $f (BUILD=$BUILD)" >&2; exit 2; }
done

# A qwen4exp/hc model: n_embd_out = hc_mult x n_embd, so its graph embeds narrower than it declares.  Override
# with EMBD_MODEL; the default is this box's shape.
MODEL="${EMBD_MODEL:-/llm/models/Qwen4/35B-A3B/Q4_K_M/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf}"
# A control whose two widths are equal (any ordinary dense model).
CONTROL="${EMBD_CONTROL:-/llm/models/Qwen3.5/4B/Q8_0/Qwen3.5-4B-Q8_0.gguf}"

FAIL=0
CHECKS=0
SKIPPED=0
pass() { CHECKS=$((CHECKS+1)); printf '  PASS  %s\n' "$*"; }
fail() { CHECKS=$((CHECKS+1)); FAIL=$((FAIL+1)); printf '  FAIL  %s\n' "$*" >&2; }
skip() { CHECKS=$((CHECKS+1)); SKIPPED=$((SKIPPED+1)); printf '  SKIP  %s\n' "$*"; }
die()  { printf 'gate-embeddings: %s\n' "$*" >&2; exit 2; }

# model_widths <model> -> "n_embd n_embd_out" (both from the loader's own print_info, so nothing is hard-coded)
model_widths() {
    local m="$1" log
    log="$(mktemp)"
    HIP_VISIBLE_DEVICES="$DEVICES" timeout 900 "$CLI" -m "$m" -ngl 99 -n 0 --single-turn -p x -lv 4 >"$log" 2>&1
    local ne neout
    ne="$(    sed -n 's/.*print_info: n_embd  *=[[:space:]]*\([0-9][0-9]*\).*/\1/p' "$log" | head -1)"
    neout="$( sed -n 's/.*print_info: n_embd_out  *=[[:space:]]*\([0-9][0-9]*\).*/\1/p' "$log" | head -1)"
    rm -f "$log"
    printf '%s %s\n' "${ne:-0}" "${neout:-0}"
}

# embd_request <model> <pooling> <prompt> -> prints "rows=<n> width=<w>" (or ERR), never raises.
# Starts a server, posts one /embedding, reports the shape, stops the server.  `-lv 4` is safe here: the
# answer travels over HTTP, so the log's verbosity cannot pollute it.
embd_request() {
    local m="$1" pooling="$2" prompt="$3" log srv rows width
    log="$(mktemp)"
    HIP_VISIBLE_DEVICES="$DEVICES" "$SRV" -m "$m" -ngl 99 --embeddings --pooling "$pooling" \
        -c 4096 -b 512 -ub 512 --port "$PORT" --host 127.0.0.1 -lv 4 >"$log" 2>&1 &
    srv=$!
    local i up=0
    for i in $(seq 1 300); do
        if curl -sf "http://127.0.0.1:$PORT/health" >/dev/null 2>&1; then up=1; break; fi
        kill -0 "$srv" 2>/dev/null || break
        sleep 1
    done
    if [ "$up" = 0 ]; then
        printf 'ERR the server did not come up (an abort at the warm-up batch?)\n'
        grep -m2 -E 'GGML_ASSERT|terminate called|tensor read out of bounds' "$log" \
            | sed 's/^/      /' >&2
        kill "$srv" 2>/dev/null; wait "$srv" 2>/dev/null; rm -f "$log"
        return 0
    fi
    local out
    out="$(EMBD_PORT="$PORT" EMBD_PROMPT="$prompt" python3 - <<'PY'
import json, os, urllib.request
body = json.dumps({"content": os.environ["EMBD_PROMPT"]}).encode()
req  = urllib.request.Request("http://127.0.0.1:%s/embedding" % os.environ["EMBD_PORT"], body,
                              {"Content-Type": "application/json"})
try:
    with urllib.request.urlopen(req, timeout=900) as f:
        d = json.loads(f.read())
    emb = d[0].get("embedding") if isinstance(d, list) else d.get("embedding")
    if not emb:
        print("ERR no embedding in the response")
    elif isinstance(emb[0], list):
        print("rows=%d width=%d" % (len(emb), len(emb[0])))
    else:
        print("rows=1 width=%d" % len(emb))
except Exception as e:
    print("ERR %s" % e)
PY
)"
    kill "$srv" 2>/dev/null; wait "$srv" 2>/dev/null
    if grep -qE 'GGML_ASSERT|terminate called' "$log"; then
        out="$out (the log carries an abort)"
    fi
    rm -f "$log"
    printf '%s\n' "$out"
}

parse_rows()  { sed -n 's/^rows=\([0-9][0-9]*\) width=.*/\1/p' <<<"$1"; }
parse_width() { sed -n 's/^rows=[0-9][0-9]* width=\([0-9][0-9]*\)$/\1/p' <<<"$1"; }

[ -f "$MODEL" ]   || die "no qwen4exp model at $MODEL (set EMBD_MODEL)"
[ -f "$CONTROL" ] || die "no control model at $CONTROL (set EMBD_CONTROL)"

read -r M_EMBD M_OUT <<<"$(model_widths "$MODEL")"
read -r C_EMBD C_OUT <<<"$(model_widths "$CONTROL")"

echo "==> embeddings width gate (TODO #394)"
echo "    build=$BUILD  device=$DEVICES  port=$PORT"
echo "    hc model: $MODEL (n_embd=$M_EMBD n_embd_out=$M_OUT)"
echo "    control : $CONTROL (n_embd=$C_EMBD n_embd_out=$C_OUT)"
echo

if [ "$M_EMBD" = 0 ] || [ "$M_OUT" = 0 ]; then
    die "could not read the hc model's widths (n_embd=$M_EMBD n_embd_out=$M_OUT)"
fi
if [ "$M_OUT" = "$M_EMBD" ]; then
    skip "the hc model declares n_embd_out == n_embd ($M_OUT): this gate cannot see the class on it"
else
    # ---- 1. multi-token, pooling none: the abort arm, and the width -------------------------------
    PROMPT="Hello world, this is a test of the embeddings endpoint."
    r="$(embd_request "$MODEL" none "$PROMPT")"
    rows="$(parse_rows "$r")"; width="$(parse_width "$r")"
    if [ -z "$width" ]; then
        fail "arm 1 (none, multi-token): $r"
    else
        if [ "$width" != "$M_EMBD" ]; then
            fail "arm 1 (none, multi-token): width $width, expected the graph's $M_EMBD (n_embd_out is $M_OUT)"
        elif [ "$rows" -lt 2 ]; then
            fail "arm 1 (none, multi-token): $rows row(s) for a multi-token prompt"
        else
            pass "arm 1 (none, multi-token): $rows rows x $width -- one row per token, the graph's width"
        fi
    fi

    # ---- 2. one-token, pooling none: the SILENT arm ------------------------------------------------
    if [ "$FAIL" = 0 ] || [ "$QUICK" = 1 ]; then
        r="$(embd_request "$MODEL" none "Hello")"
        width="$(parse_width "$r")"
        if [ -z "$width" ]; then
            fail "arm 2 (none, one token): $r"
        elif [ "$width" != "$M_EMBD" ]; then
            fail "arm 2 (none, one token): width $width, expected $M_EMBD -- the silent over-read is back"
        else
            pass "arm 2 (none, one token): width $width (the silent arm: pre-fix it hands out $M_OUT floats)"
        fi
    fi

    # ---- 3. pooled ----------------------------------------------------------------------------------
    if [ "$QUICK" = 0 ] && [ "$FAIL" = 0 ]; then
        r="$(embd_request "$MODEL" mean "$PROMPT")"
        width="$(parse_width "$r")"
        if [ -z "$width" ]; then
            fail "arm 3 (mean pooling): $r"
        elif [ "$width" != "$M_EMBD" ]; then
            fail "arm 3 (mean pooling): width $width, expected $M_EMBD"
        else
            pass "arm 3 (mean pooling): one row of $width"
        fi
    fi
fi

# ---- 4. the control: a model whose two widths are equal must not move -------------------------------
if [ "$QUICK" = 0 ] && [ "$FAIL" = 0 ]; then
    if [ "$C_EMBD" = 0 ] || [ "$C_EMBD" != "$C_OUT" ]; then
        skip "the control declares n_embd=$C_EMBD n_embd_out=$C_OUT (not a same-width model)"
    else
        r="$(embd_request "$CONTROL" none "Hello world, this is a test of the embeddings endpoint.")"
        rows="$(parse_rows "$r")"; width="$(parse_width "$r")"
        if [ -z "$width" ]; then
            fail "arm 4 (control, none): $r"
        elif [ "$width" != "$C_EMBD" ] || [ "$rows" -lt 2 ]; then
            fail "arm 4 (control, none): $rows rows x $width, expected >=2 rows x $C_EMBD"
        else
            pass "arm 4 (control, none): $rows rows x $width -- a same-width model is unchanged"
        fi
    fi
fi

echo
if [ "$FAIL" != 0 ]; then
    echo "FAIL: $FAIL of $CHECKS check(s) failed" >&2
    exit 1
fi
if [ "$SKIPPED" != 0 ]; then
    echo "PASS ($CHECKS checks, $SKIPPED skipped -- see the SKIP lines; the arms that ran are green)"
    exit 0
fi
echo "PASS ($CHECKS checks)"
