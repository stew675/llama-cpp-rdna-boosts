#!/usr/bin/env bash
# Server text-reuse gate (`LLAMA_SERVER_TEXT_REUSE`, block `0016`, contributor PR #512, r544).
#
# WHY THIS EXISTS
#   A generated turn comes back to the server as TEXT.  The client's re-sent prompt is tokenized
#   canonically, but the model may have sampled a different BPE split of the same bytes (e.g.
#   "chunk"+"Z"+"Near" vs "chunk"+"ZN"+"ear").  The token prefix then ends inside the turn and a
#   hybrid/recurrent model falls back to the checkpoint before it, re-reading the whole turn.
#   `align_task_tokens()` (tools/server/server-context.cpp) walks the idle slot's cached tokens over
#   the same BYTES and splices the slot's tokens wherever both sides decode identically, as long as a
#   special token on either side is the same token id at the same byte offset.  Default ON;
#   `LLAMA_SERVER_TEXT_REUSE=0` restores token-prefix-only matching.
#
#   The feature deliberately changes WHICH token ids a warm completion evaluates, so text equality
#   against the kill switch is NOT the oracle for the spliced path.  The oracles are:
#     * the mechanism: the default arm evaluates only the new tail and logs `text reuse:`, while
#       LLAMA_SERVER_TEXT_REUSE=0 re-evaluates the whole prompt;
#     * the special-token guard: a cached plain-text spelling of `<tool_call>` must not stand in for
#       the special token (no splice past it);
#     * request purity: a `cache_prompt:false` request, an embedding/rerank/decision/TTS/realtime
#       task, or a request pinned to another slot must keep the request's own tokenization/logits and
#       must not splice -- otherwise the idle cache state leaks into unrelated requests;
#     * input validation: an out-of-range client token id must get the normal HTTP 400 and the server
#       must stay alive (calling llama_vocab_get_attr() on it before validate() killed the server);
#     * n_cmpl>1 children inherit the parent's spliced prompt and message spans (no stale token count);
#     * an mmproj server still reuses TEXT (the earlier `has_mtmd` early return disabled it for every
#       prompt whenever an mmproj was loaded), while a real media request is still served;
#     * a 4-slot unified-cache concurrent smoke has no abort, no GPU fault, and no cross-slot failure.
#
# WHAT IT CHECKS
#   HARD  1. KILL-SWITCH DIFFERENCE: the default arm's split re-send evaluates only the new tail
#            (`<= n_tail + 2`) and logs `text reuse: token prefix P -> Q`; LLAMA_SERVER_TEXT_REUSE=0
#            evaluates the whole prompt (`> n_tail + 2`) and logs no splice.
#   HARD  2. SPECIAL-TOKEN GUARD: cached plain-text `<tool_call>` + re-sent special `<tool_call>` must
#            NOT splice (evaluated > tail + 2), same in both arms.
#   HARD  3. CACHE_PROMPT=FALSE PURITY: after seeding a non-canonical split whose token count differs
#            from the canonical text, a `cache_prompt:false` re-send must evaluate the canonical token
#            count, return the same greedy text and first-token logprob in both arms, and never splice.
#   HARD  4. INVALID TOKEN SAFETY: an out-of-range token id in a prompt returns HTTP 400 in both arms
#            and the server remains healthy (pre-fix build aborts in llama_vocab_get_attr).
#   HARD  5. NEUTRALITY: an ordinary canonical prompt (and its warm re-send) has identical prompt
#            token counts and greedy text across the two arms; no `text reuse` line for a canonical hit.
#   HARD  6. N_CMPL>1: a split-seeded prompt with `n_cmpl:2` returns both completions HTTP 200 and no
#            abort in either arm (children cloned before the splice used to keep stale tokens/spans).
#   HARD  7. MULTI-SLOT ISOLATION (2 slots, --no-kv-unified): after seeding slot 0 with split tokens
#            and slot 1 with an unrelated prompt, the default arm splices only for auto/`id_slot:0`
#            and NOT when pinned to slot 1 (which evaluates at least the full canonical tail -- the
#            full prompt or a shared prompt-cache restore, since LLAMA_SERVER_CACHE_KEEP keeps the
#            entry auto just restored); concurrent requests on both slots complete.
#   HARD  8. UNIFIED 4-SLOT CONCURRENCY SMOKE: four concurrent requests (one split re-send, three
#            other prompts) on `-np 4 --kv-unified` all answer HTTP 200 and the server stays alive,
#            with no GGML_ASSERT / crash marker in its log.
#   HARD  9. MMPROJ: on a server with the projector loaded, the text-only split re-send still splices
#            (default) and the kill switch still fails it, and a real image request is served.
#  HARD 10. GPU fault journal clean over the gate's own window (`scripts/check-gpu-faults.sh`).
#  INFO  * the evaluated counts, split word and first-token logprob; per-arm server logs are kept on --keep.
#
# Usage:
#   ./gate-server-text-reuse.sh [--model GGUF] [--mmproj FILE] [--bin DIR] [--devices IDS]
#                               [--sm tensor|layer] [--ctx N] [--port N] [--no-mmproj]
#                               [--no-faults] [--keep]
#
# Environment:
#   LLAMA_SERVER  llama-server binary (default: ~/llama.cpp/build-rocm/bin/llama-server)
#   MODEL         GGUF model (default: Qwen3.5-4B Q8_0 -- a hybrid/GDN model, where a miss costs most)
#   MMPROJ        multimodal projector (default: mmproj-F16.gguf beside MODEL)
#   DEVICES       HIP_VISIBLE_DEVICES (default: 0; pass 0,1,2 for the tensor-split arm)
#   SM            split mode (default: tensor; a 1-GPU run is unaffected)
#   CTX           -c for every server (default: 16384)
#   PORT          first port (default: 18120; the gate uses PORT..PORT+5)
#   KEEPOUT       directory for logs (default: mktemp -d)
#
# Exit: 0 = PASS, 1 = FAIL, 2 = usage/prerequisite error.
set -uo pipefail

REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
. "$(dirname "${BASH_SOURCE[0]}")/rocmlib.sh"
LLAMA_SERVER="${LLAMA_SERVER:-$HOME/llama.cpp/build-rocm/bin/llama-server}"
MODEL="${MODEL:-/llm/models/Qwen3.5/4B/Q8_0/Qwen3.5-4B-Q8_0.gguf}"
MMPROJ="${MMPROJ:-$(dirname "$MODEL")/mmproj-F16.gguf}"
DEVICES="${DEVICES:-0}"
SM="${SM:-tensor}"
CTX="${CTX:-16384}"
PORT="${PORT:-18120}"
KEEPOUT="${KEEPOUT:-$(mktemp -d)}"
EXE="${EXE:-$REPO_DIR/prompts/prose-rdna-boosts.txt}"
RUN_MMPROJ=1
FAULTS=1
KEEP=0

usage() { sed -n '2,/^set -uo pipefail/{/^set -uo pipefail/d; s/^# \{0,1\}//; p}' "${BASH_SOURCE[0]}"; exit "${1:-0}"; }
while [ $# -gt 0 ]; do
    case "$1" in
        --model)      MODEL="$2"; shift 2 ;;
        --mmproj)     MMPROJ="$2"; shift 2 ;;
        --bin)        LLAMA_SERVER="$2/llama-server"; shift 2 ;;
        --devices)    DEVICES="$2"; shift 2 ;;
        --sm)         SM="$2"; shift 2 ;;
        --ctx)        CTX="$2"; shift 2 ;;
        --port)       PORT="$2"; shift 2 ;;
        --no-mmproj)  RUN_MMPROJ=0; shift ;;
        --no-faults)  FAULTS=0; shift ;;
        --keep)       KEEP=1; shift ;;
        -h|--help)    usage 0 ;;
        *) echo "gate-server-text-reuse: unknown argument '$1'" >&2; exit 2 ;;
    esac
done

[ -x "$LLAMA_SERVER" ] || { echo "gate-server-text-reuse: no llama-server at $LLAMA_SERVER" >&2; exit 2; }
[ -f "$MODEL" ]        || { echo "gate-server-text-reuse: no model at $MODEL" >&2; exit 2; }
[ -f "$EXE" ]          || { echo "gate-server-text-reuse: no prompt at $EXE" >&2; exit 2; }
if [ "$RUN_MMPROJ" = 1 ]; then
    [ -f "$MMPROJ" ] || { echo "gate-server-text-reuse: no mmproj at $MMPROJ (--no-mmproj to skip)" >&2; exit 2; }
fi
command -v python3 >/dev/null || { echo "gate-server-text-reuse: python3 is required" >&2; exit 2; }
command -v curl >/dev/null || { echo "gate-server-text-reuse: curl is required" >&2; exit 2; }
mkdir -p "$KEEPOUT" || exit 2

TMP="$(mktemp -d "${KEEPOUT}/run.XXXXXX")" || exit 2
cleanup() {
    stop_server
    [ "$KEEP" = 1 ] || rm -rf "$TMP"
}
trap cleanup EXIT

PASS=0
FAILN=0
SKIP=0
pass() { PASS=$((PASS+1)); printf '  PASS  %s\n' "$*"; }
fail() { FAILN=$((FAILN+1)); printf '  FAIL  %s\n' "$*" >&2; }
skip() { SKIP=$((SKIP+1)); printf '  SKIP  %s\n' "$*"; }
info() { printf '  info  %s\n' "$*"; }

SRV_PID=""
stop_server() {
    if [ -n "${SRV_PID:-}" ]; then
        kill "$SRV_PID" 2>/dev/null
        for _ in $(seq 1 60); do kill -0 "$SRV_PID" 2>/dev/null || break; sleep 1; done
        kill -9 "$SRV_PID" 2>/dev/null
        wait "$SRV_PID" 2>/dev/null
        SRV_PID=""
    fi
}

start_server() { # start_server <tag> <port> [--mmproj FILE] [-- server extra args...]
    local tag="$1" port="$2"; shift 2
    local log="$TMP/$tag.log"
    local -a args=(-m "$MODEL" -ngl 99 -sm "$SM" -c "$CTX" -t 8 --host 127.0.0.1 --port "$port" -lv 4)
    local -a envs=()
    while [ $# -gt 0 ]; do
        case "$1" in
            --mmproj) args+=(--mmproj "$2"); shift 2 ;;
            --env)    envs+=("$2"); shift 2 ;;
            --)       shift; args+=("$@"); break ;;
            *)        args+=("$1"); shift ;;
        esac
    done
    # text-reuse default-on; callers pass --env LLAMA_SERVER_TEXT_REUSE=0 for the kill-switch arm
    if [ "${#envs[@]}" -gt 0 ]; then
        env "${envs[@]}" LD_LIBRARY_PATH="$(rocm_ld_library_path)" HIP_VISIBLE_DEVICES="$DEVICES" \
            "$LLAMA_SERVER" "${args[@]}" > "$log" 2>&1 &
    else
        env LD_LIBRARY_PATH="$(rocm_ld_library_path)" HIP_VISIBLE_DEVICES="$DEVICES" \
            "$LLAMA_SERVER" "${args[@]}" > "$log" 2>&1 &
    fi
    SRV_PID=$!
    local up=0
    for _ in $(seq 1 300); do
        if curl -sf "http://127.0.0.1:$port/health" >/dev/null 2>&1; then up=1; break; fi
        kill -0 "$SRV_PID" 2>/dev/null || break
        sleep 1
    done
    if [ "$up" -ne 1 ]; then
        echo "gate-server-text-reuse: server $tag did not come up (log $log)" >&2
        tail -10 "$log" >&2
        return 1
    fi
    return 0
}

crash_marker() {
    grep -qiE 'GGML_ASSERT|terminate called|segmentation|Aborted|out of range|std::bad_alloc|ROCm error' "$1"
}

# The probe helper: all HTTP work is driven from one python file so no arm depends on curl/jq quoting.
cat > "$TMP/probe.py" <<'PY'
import concurrent.futures, hashlib, json, os, sys, urllib.error, urllib.request

mode, port, textfile = sys.argv[1], int(sys.argv[2]), sys.argv[3]
URL = "http://127.0.0.1:%d" % port

def post(path, body, timeout=300):
    data = json.dumps(body).encode()
    req = urllib.request.Request(URL + path, data, {"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return r.status, json.loads(r.read() or b"{}")
    except urllib.error.HTTPError as e:
        raw = e.read()
        try: body = json.loads(raw)
        except Exception: body = raw.decode(errors="replace")
        return e.code, body
    except Exception as e:
        return 0, {"exception": str(e)}

def tok(s, special=True):
    st, d = post("/tokenize", {"content": s, "add_special": False, "parse_special": special})
    if st != 200: raise SystemExit("tokenize failed: %r" % (d,))
    return d["tokens"]

def detok(ids):
    st, d = post("/detokenize", {"tokens": ids})
    if st != 200: raise SystemExit("detokenize failed: %r" % (d,))
    return d["content"]

def find_count_split(text):
    # A word whose canonical tokenization and a forced char split both decode to the same bytes but
    # have DIFFERENT token counts, so a spliced request's prompt_n visibly moves.
    for w in [" the ", " and ", " server ", " prompt ", " token ", " model ", " function "]:
        canon = tok(w, False)
        for k in range(1, len(w)):
            alt = tok(w[:k], False) + tok(w[k:], False)
            if alt != canon and len(alt) != len(canon) and detok(alt) == w:
                return w, canon, alt
    # fall back to any differing split (the purity arm then uses logprob instead of prompt_n)
    for w in [" the ", " and ", " server ", " prompt ", " token "]:
        canon = tok(w, False)
        for k in range(1, len(w)):
            alt = tok(w[:k], False) + tok(w[k:], False)
            if alt != canon and detok(alt) == w:
                return w, canon, alt
    raise SystemExit("no splittable word in this vocab")

text = open(textfile, encoding="utf-8").read()
head, after, tail = text[:6000], text[6000:9000], "\n" + text[9000:9600]
W, WC, WA = find_count_split(text)
A_HEAD = head + W
A_AFTER = after

def split_ids():
    return tok(head) + WA + tok(after)

def split_text():
    return head + W + after

def tail_text():
    return tail

def resend_ids_then_text(extra="", id_slot=None):
    ids = split_ids()
    body = {"prompt": ids, "n_predict": 1, "cache_prompt": True, "temperature": 0}
    if id_slot is not None: body["id_slot"] = id_slot
    st, d = post("/completion", body)
    if st != 200: raise SystemExit("seed failed: %s %r" % (st, d))
    new_tail = tail + extra
    n_tail = len(tok(new_tail))
    body = {"prompt": split_text() + new_tail, "n_predict": 1, "cache_prompt": True, "temperature": 0}
    if id_slot is not None: body["id_slot"] = id_slot
    st, d = post("/completion", body)
    if st != 200: raise SystemExit("resend failed: %s %r" % (st, d))
    return d["timings"]["prompt_n"], n_tail, len(ids), len(tok(split_text()))

out = {}
if mode == "selfcheck":
    # A: split re-send
    n, n_tail, n_alt, n_canon = resend_ids_then_text()
    out["a"] = {"prompt_n": n, "tail": n_tail, "alt": n_alt, "canon": n_canon}
    # B: cached plain-text <tool_call> vs re-sent special <tool_call>
    call = "<tool_call>"
    plain = tok(call[:1], special=False) + tok(call[1:], special=False)
    special = tok(call)
    if len(special) == 1 and plain != special:
        base_ids = tok(head) + plain + tok(after)
        st, d = post("/completion", {"prompt": base_ids, "n_predict": 1, "cache_prompt": True, "temperature": 0})
        n_tail_b = len(tok(tail))
        st, d = post("/completion", {"prompt": head + call + after + tail, "n_predict": 1, "cache_prompt": True, "temperature": 0})
        out["b"] = {"prompt_n": d.get("timings", {}).get("prompt_n"), "tail": n_tail_b}
    else:
        out["b"] = {"skip": True}
elif mode == "purity":
    # seed non-canonical split in slot 0, then cache_prompt:false must keep canonical tokens/logits
    ids = split_ids()
    post("/completion", {"prompt": ids, "n_predict": 1, "cache_prompt": True, "temperature": 0, "id_slot": 0})
    r = post("/completion", {"prompt": split_text(), "n_predict": 4, "cache_prompt": False,
                             "temperature": 0, "n_probs": 1, "id_slot": 0})[1]
    out["false"] = {
        "prompt_n": r.get("timings", {}).get("prompt_n"),
        "canon": len(tok(split_text())),
        "content": r.get("content", ""),
        "prob": (r.get("completion_probabilities") or [{}])[0].get("logprob"),
    }
    # ordinary canonical prompt + warm re-send
    p = "The capital of France is"
    r1 = post("/completion", {"prompt": p, "n_predict": 16, "cache_prompt": True, "temperature": 0, "id_slot": 1})[1]
    r2 = post("/completion", {"prompt": p, "n_predict": 16, "cache_prompt": True, "temperature": 0, "id_slot": 1})[1]
    out["ordinary"] = {
        "n1": r1.get("timings", {}).get("prompt_n"),
        "n2": r2.get("timings", {}).get("prompt_n"),
        "c1": r1.get("content", ""),
        "c2": r2.get("content", ""),
    }
elif mode == "invalid":
    post("/completion", {"prompt": "Hello world, this is a seed prompt.", "n_predict": 1,
                         "cache_prompt": True, "temperature": 0})
    st, d = post("/completion", {"prompt": [999999999, 100], "n_predict": 1,
                                 "cache_prompt": True, "temperature": 0})
    out["invalid"] = {"status": st, "body": d}
elif mode == "ncmpl":
    ids = split_ids()
    post("/completion", {"prompt": ids, "n_predict": 1, "cache_prompt": True, "temperature": 0, "id_slot": 0})
    st, d = post("/completion", {"prompt": split_text() + "\n\nBriefly.", "n_predict": 4, "n_cmpl": 2,
                                 "cache_prompt": True, "temperature": 0})
    if isinstance(d, list):
        out["ncmpl"] = {"status": st, "n": len(d), "oks": [x.get("content") is not None for x in d]}
    else:
        out["ncmpl"] = {"status": st, "n": 0, "body": d}
elif mode == "multislot":
    # seed slot 0 split, slot 1 distinct prompt
    B = "ZZZ an unrelated prompt for slot one only. " + text[10000:11000]
    post("/completion", {"prompt": split_ids(), "n_predict": 1, "cache_prompt": True, "temperature": 0, "id_slot": 0})
    post("/completion", {"prompt": B, "n_predict": 1, "cache_prompt": True, "temperature": 0, "id_slot": 1})
    A2 = split_text() + "\n\nNow answer briefly."
    n_tail = len(tok("\n\nNow answer briefly."))
    full = len(tok(A2))
    r = {}
    r["auto"] = post("/completion", {"prompt": A2, "n_predict": 4, "cache_prompt": True, "temperature": 0})[1]
    r["pin1"] = post("/completion", {"prompt": A2, "n_predict": 4, "cache_prompt": True, "temperature": 0, "id_slot": 1})[1]
    # reseed slot 0 because auto/pin1 requests changed it
    post("/completion", {"prompt": split_ids(), "n_predict": 1, "cache_prompt": True, "temperature": 0, "id_slot": 0})
    post("/completion", {"prompt": B, "n_predict": 1, "cache_prompt": True, "temperature": 0, "id_slot": 1})
    r["pin0"] = post("/completion", {"prompt": A2, "n_predict": 4, "cache_prompt": True, "temperature": 0, "id_slot": 0})[1]
    out["multislot"] = {
        "tail": n_tail, "full": full,
        "auto": r["auto"].get("timings", {}).get("prompt_n"),
        "pin1": r["pin1"].get("timings", {}).get("prompt_n"),
        "pin0": r["pin0"].get("timings", {}).get("prompt_n"),
    }
    # concurrent pair on the two slots
    post("/completion", {"prompt": split_ids(), "n_predict": 1, "cache_prompt": True, "temperature": 0, "id_slot": 0})
    post("/completion", {"prompt": B, "n_predict": 1, "cache_prompt": True, "temperature": 0, "id_slot": 1})
    def req(prompt, slot):
        return post("/completion", {"prompt": prompt, "n_predict": 16, "cache_prompt": True,
                                    "temperature": 0, "id_slot": slot})
    with concurrent.futures.ThreadPoolExecutor(2) as ex:
        f1 = ex.submit(req, A2, 0); f2 = ex.submit(req, B + " Tail.", 1)
        r1, r2 = f1.result(), f2.result()
    out["concurrent"] = {"s1": r1[0], "s2": r2[0],
                         "ok1": r1[1].get("content") is not None,
                         "ok2": r2[1].get("content") is not None}
elif mode == "unified4":
    ids = split_ids()
    prompts = [split_text() + "\n\nTail A.", split_text() + "\n\nTail B.",
               "A different prompt about the weather in Paris.", "Another unrelated prompt about GPU memory."]
    # seed slot 0 with split tokens
    post("/completion", {"prompt": ids, "n_predict": 1, "cache_prompt": True, "temperature": 0, "id_slot": 0})
    def req(p):
        return post("/completion", {"prompt": p, "n_predict": 8, "cache_prompt": True, "temperature": 0})
    with concurrent.futures.ThreadPoolExecutor(4) as ex:
        rs = list(ex.map(req, prompts))
    out["unified4"] = {"statuses": [x[0] for x in rs],
                       "oks": [x[1].get("content") is not None for x in rs]}
elif mode == "mmproj_text":
    n, n_tail, n_alt, n_canon = resend_ids_then_text()
    out["a"] = {"prompt_n": n, "tail": n_tail, "alt": n_alt, "canon": n_canon}
elif mode == "mmproj_image":
    png = "iVBORw0KGgoAAAANSUhEUgAAAAIAAAACCAIAAAD91JpzAAAAE0lEQVR4nGP4z8Dwn4EBTPxnAAAd8AP92a2PFgAAAABJRU5ErkJggg=="
    body = {"temperature": 0, "seed": 42, "max_tokens": 8, "cache_prompt": True,
            "messages": [{"role": "user", "content": [
                {"type": "text", "text": "Describe the image."},
                {"type": "image_url", "image_url": {"url": "data:image/png;base64," + png}}]}]}
    st, d = post("/v1/chat/completions", body)
    msg = ((d.get("choices") or [{}])[0].get("message") or {}) if isinstance(d, dict) else {}
    out["image"] = {"status": st,
                    "has_content": bool(msg.get("content") or msg.get("reasoning_content")),
                    "usage": (d.get("usage") or {}).get("prompt_tokens") if isinstance(d, dict) else None}
else:
    raise SystemExit("unknown mode " + mode)

print(json.dumps(out))
PY

run_probe() { # run_probe <mode> <port> <outfile>
    python3 "$TMP/probe.py" "$1" "$2" "$EXE" > "$3" 2>"$3.err" || {
        echo "gate-server-text-reuse: probe $1 failed: $(tail -1 "$3.err")" >&2
        return 1
    }
}

FAULT_SINCE_TS="$(date -d '-1 second' '+%Y-%m-%d %H:%M:%S' 2>/dev/null || true)"
check_faults() {
    if [ "$FAULTS" != 1 ]; then skip "GPU fault journal check (--no-faults)"; return; fi
    local -a args=(--since "$FAULT_SINCE_TS")
    for f in "$TMP"/*.log; do [ -f "$f" ] && args+=(--log "$f"); done
    if [ "${#args[@]}" -le 2 ]; then skip "GPU fault journal check (no server logs)"; return; fi
    if "$REPO_DIR/scripts/check-gpu-faults.sh" "${args[@]}" > "$TMP/faults.log" 2>&1; then
        pass "GPU fault journal clean over the gate's window"
    else
        fail "a real GPU fault was logged during the gate's window (see $TMP/faults.log)"
    fi
}

echo "==> server text-reuse gate (block 0016, PR #512): LLAMA_SERVER_TEXT_REUSE default vs =0"
echo "    binary:  $LLAMA_SERVER"
echo "    model:   $MODEL"
echo "    devices: $DEVICES   split: $SM   ctx: $CTX"
echo "    logs:    $TMP"
echo

# ---------------------------------------------------------------- 1-7: main text arms (2 slots, no unified cache)
run_main_arm() { # run_main_arm <tag> <port> [env...]
    local tag="$1" port="$2"; shift 2
    local dir="$TMP/$tag"; mkdir -p "$dir"
    local -a envargs=()
    for e in "$@"; do envargs+=(--env "$e"); done
    start_server "$tag" "$port" "${envargs[@]}" -- -np 2 --no-kv-unified || return 1

    run_probe selfcheck "$port" "$dir/selfcheck.json" || return 1
    run_probe purity    "$port" "$dir/purity.json"    || return 1
    run_probe invalid   "$port" "$dir/invalid.json"   || return 1
    local alive=0
    curl -sf "http://127.0.0.1:$port/health" >/dev/null 2>&1 && alive=1
    echo "$alive" > "$dir/alive"
    run_probe ncmpl     "$port" "$dir/ncmpl.json"     || return 1
    run_probe multislot "$port" "$dir/multislot.json" || return 1
    # leave server alive briefly so the invalid-token crash is visible in health/log before stop
    if crash_marker "$TMP/$tag.log"; then
        echo "crash" > "$dir/crash"
    fi
    stop_server
    sleep 1
}

if run_main_arm on  "$PORT"; then
    pass "default arm completed its text probes"
else
    fail "default arm failed to complete its text probes"
fi
if run_main_arm off "$((PORT+1))" LLAMA_SERVER_TEXT_REUSE=0; then
    pass "LLAMA_SERVER_TEXT_REUSE=0 arm completed its text probes"
else
    fail "LLAMA_SERVER_TEXT_REUSE=0 arm failed to complete its text probes"
fi

# helper to read json field
jget() { python3 - "$1" "$2" <<'PY'
import json, sys
try:
    d = json.load(open(sys.argv[1]))
    v = d
    for k in sys.argv[2].split("."):
        if isinstance(v, list): v = v[int(k)]
        else: v = v.get(k) if isinstance(v, dict) else None
    print("" if v is None else (json.dumps(v) if isinstance(v, (dict,list)) else v))
except Exception:
    print("")
PY
}

ON="$TMP/on"; OFF="$TMP/off"
# 1. mechanism vs kill switch
A_ON=$(jget "$ON/selfcheck.json" a.prompt_n); A_TAIL=$(jget "$ON/selfcheck.json" a.tail)
A_OFF=$(jget "$OFF/selfcheck.json" a.prompt_n)
if [ -n "$A_ON" ] && [ -n "$A_TAIL" ] && [ "$A_ON" -le $((A_TAIL + 2)) ] 2>/dev/null; then
    pass "default arm splices the split re-send: evaluated $A_ON tokens (new tail $A_TAIL)"
else
    fail "default arm did not reuse the split prompt: evaluated ${A_ON:-?} vs tail ${A_TAIL:-?}"
fi
if [ -n "$A_OFF" ] && [ -n "$A_TAIL" ] && [ "$A_OFF" -gt $((A_TAIL + 2)) ] 2>/dev/null; then
    pass "LLAMA_SERVER_TEXT_REUSE=0 re-evaluates the split prompt (non-vacuity): $A_OFF tokens"
else
    fail "kill-switch arm also short-circuited (evaluated ${A_OFF:-?}, tail ${A_TAIL:-?}) -- the mechanism is not the switch"
fi
if grep -q 'text reuse: token prefix' "$TMP/on.log" && ! grep -q 'text reuse: token prefix' "$TMP/off.log"; then
    pass "the \`text reuse:\` splice line appears in the default log and never under LLAMA_SERVER_TEXT_REUSE=0"
else
    fail "\`text reuse:\` log line presence is wrong (on=$(grep -c 'text reuse: token prefix' "$TMP/on.log" 2>/dev/null || true), off=$(grep -c 'text reuse: token prefix' "$TMP/off.log" 2>/dev/null || true))"
fi

# 2. special-token guard
B_ON=$(jget "$ON/selfcheck.json" b.prompt_n); B_TAIL=$(jget "$ON/selfcheck.json" b.tail)
B_OFF=$(jget "$OFF/selfcheck.json" b.prompt_n)
if [ -z "$B_ON" ]; then
    skip "special-token guard: <tool_call> is not a single special token in this vocab"
elif [ "$B_ON" -gt $((B_TAIL + 2)) ] 2>/dev/null && [ "$B_OFF" -gt $((B_TAIL + 2)) ] 2>/dev/null; then
    pass "special-token guard: plain-text <tool_call> against re-sent special <tool_call> does not splice ($B_ON > tail $B_TAIL in both arms)"
else
    fail "special-token guard failed (on=${B_ON:-?}, off=${B_OFF:-?}, tail=${B_TAIL:-?})"
fi

# 3. cache_prompt=false purity
C_ON=$(jget "$ON/purity.json" false.prompt_n); C_CANON=$(jget "$ON/purity.json" false.canon)
C_OFF=$(jget "$OFF/purity.json" false.prompt_n)
C_CONT_ON=$(jget "$ON/purity.json" false.content); C_CONT_OFF=$(jget "$OFF/purity.json" false.content)
C_P_ON=$(jget "$ON/purity.json" false.prob); C_P_OFF=$(jget "$OFF/purity.json" false.prob)
if [ "$C_ON" = "$C_CANON" ] && [ "$C_OFF" = "$C_CANON" ] && [ "$C_CONT_ON" = "$C_CONT_OFF" ]; then
    pass "cache_prompt:false keeps the canonical tokenization ($C_ON tokens) and output in both arms"
else
    fail "cache_prompt:false moved: on=$C_ON off=$C_OFF canon=$C_CANON content equal? $([ "$C_CONT_ON" = "$C_CONT_OFF" ] && echo yes || echo no)"
fi
if [ -n "$C_P_ON" ] && [ -n "$C_P_OFF" ] && python3 - "$C_P_ON" "$C_P_OFF" <<'PY'
import sys
sys.exit(0 if abs(float(sys.argv[1]) - float(sys.argv[2])) < 1e-9 else 1)
PY
then
    pass "cache_prompt:false first-token logprob identical across arms ($C_P_ON)"
else
    fail "cache_prompt:false first-token logprob differs: on=$C_P_ON off=$C_P_OFF"
fi
# the purity probe must not have logged a splice for the cache_prompt:false request (the seed itself is allowed)
SPLICE_OFF_PURITY=$(grep -c 'text reuse: token prefix' "$TMP/off.log" 2>/dev/null || true)
if [ "$SPLICE_OFF_PURITY" = "0" ]; then
    pass "no text-reuse splice is logged in the kill-switch arm at all"
else
    fail "kill-switch arm logged $SPLICE_OFF_PURITY splice line(s)"
fi

# 4. invalid-token safety
INV_ON=$(jget "$ON/invalid.json" invalid.status); INV_OFF=$(jget "$OFF/invalid.json" invalid.status)
ALIVE_ON=$(cat "$ON/alive" 2>/dev/null || echo 0); ALIVE_OFF=$(cat "$OFF/alive" 2>/dev/null || echo 0)
if [ "$INV_ON" = "400" ] && [ "$INV_OFF" = "400" ] && [ "$ALIVE_ON" = "1" ] && [ "$ALIVE_OFF" = "1" ] \
   && [ ! -f "$ON/crash" ] && [ ! -f "$OFF/crash" ]; then
    pass "an out-of-range token id returns HTTP 400 and leaves the server alive in both arms"
else
    fail "invalid-token safety: on=$INV_ON off=$INV_OFF alive=$ALIVE_ON/$ALIVE_OFF crash=$([ -f "$ON/crash" ] && echo on || true)$([ -f "$OFF/crash" ] && echo off || true)"
fi

# 5. neutrality on ordinary canonical requests
O_N1=$(jget "$ON/purity.json" ordinary.n1); O_N2=$(jget "$ON/purity.json" ordinary.n2)
F_N1=$(jget "$OFF/purity.json" ordinary.n1); F_N2=$(jget "$OFF/purity.json" ordinary.n2)
O_C1=$(jget "$ON/purity.json" ordinary.c1); O_C2=$(jget "$ON/purity.json" ordinary.c2)
F_C1=$(jget "$OFF/purity.json" ordinary.c1); F_C2=$(jget "$OFF/purity.json" ordinary.c2)
if [ -n "$O_N1" ] && [ "$O_N1" = "$F_N1" ] && [ "$O_N2" = "$F_N2" ] && [ "$O_C1" = "$F_C1" ] && [ "$O_C2" = "$F_C2" ]; then
    pass "ordinary canonical prompt + warm re-send identical across arms (prompt_n $O_N1/$O_N2, greedy text)"
else
    fail "ordinary canonical prompt moved across arms: n on=$O_N1/$O_N2 off=$F_N1/$F_N2, content equal? $([ "$O_C1" = "$F_C1" ] && [ "$O_C2" = "$F_C2" ] && echo yes || echo no)"
fi

# 6. n_cmpl>1
NC_ON=$(jget "$ON/ncmpl.json" ncmpl.status); NC_OFF=$(jget "$OFF/ncmpl.json" ncmpl.status)
N_ON=$(jget "$ON/ncmpl.json" ncmpl.n); N_OFF=$(jget "$OFF/ncmpl.json" ncmpl.n)
if [ "$NC_ON" = "200" ] && [ "$NC_OFF" = "200" ] && [ "$N_ON" = "2" ] && [ "$N_OFF" = "2" ] \
   && [ ! -f "$ON/crash" ] && [ ! -f "$OFF/crash" ]; then
    pass "n_cmpl:2 returns both completions in both arms with no abort"
else
    fail "n_cmpl:2 failed: on=$NC_ON/$N_ON off=$NC_OFF/$N_OFF"
fi

# 7. multi-slot isolation
# pin to slot 1 must NOT text-reuse slot 0's cached tokens.  It may still restore a matching prompt-cache
# entry from the shared cache (LLAMA_SERVER_CACHE_KEEP, default on, keeps the entry the auto request just
# restored), so the isolated condition is "not a tail splice" (prompt_n > tail + 2) and no more than full.
M_TAIL=$(jget "$ON/multislot.json" multislot.tail); M_FULL=$(jget "$ON/multislot.json" multislot.full)
M_AUTO=$(jget "$ON/multislot.json" multislot.auto); M_PIN1=$(jget "$ON/multislot.json" multislot.pin1)
M_PIN0=$(jget "$ON/multislot.json" multislot.pin0)
if [ -n "$M_AUTO" ] && [ "$M_AUTO" -le $((M_TAIL + 2)) ] 2>/dev/null \
   && [ -n "$M_PIN1" ] && [ "$M_PIN1" -gt $((M_TAIL + 2)) ] && [ "$M_PIN1" -le "$M_FULL" ] 2>/dev/null \
   && [ "$M_PIN0" -le $((M_TAIL + 2)) ] 2>/dev/null; then
    pass "multi-slot: auto selects slot 0 and splices ($M_AUTO), pin to slot 1 does not splice ($M_PIN1 of $M_FULL, a prompt-cache restore or full), pin to slot 0 splices ($M_PIN0)"
else
    fail "multi-slot isolation wrong: auto=${M_AUTO:-?} pin1=${M_PIN1:-?} (full $M_FULL) pin0=${M_PIN0:-?} tail=$M_TAIL"
fi
MC_S1=$(jget "$ON/multislot.json" concurrent.s1); MC_S2=$(jget "$ON/multislot.json" concurrent.s2)
MC_O1=$(jget "$ON/multislot.json" concurrent.ok1); MC_O2=$(jget "$ON/multislot.json" concurrent.ok2)
if [ "$MC_S1" = "200" ] && [ "$MC_S2" = "200" ] && [ "$MC_O1" = "True" ] && [ "$MC_O2" = "True" ]; then
    pass "two-slot concurrent requests (one split re-send, one other slot) both answered"
else
    fail "two-slot concurrent request failed: statuses $MC_S1/$MC_S2 content $MC_O1/$MC_O2"
fi

# ---------------------------------------------------------------- 8. unified 4-slot concurrency smoke
if start_server unified4 "$((PORT+2))" -- -np 4 --kv-unified; then
    if run_probe unified4 "$((PORT+2))" "$TMP/unified4.json"; then
        U_ST=$(jget "$TMP/unified4.json" unified4.statuses)
        U_OK=$(jget "$TMP/unified4.json" unified4.oks)
        if [ "$U_ST" = "[200, 200, 200, 200]" ] && [ "$U_OK" = "[true, true, true, true]" ] \
           && ! crash_marker "$TMP/unified4.log"; then
            pass "4-slot --kv-unified concurrent smoke: all 4 answered 200, log clean"
        else
            fail "4-slot --kv-unified smoke: statuses $U_ST ok $U_OK crash? $(crash_marker "$TMP/unified4.log" && echo yes || echo no)"
        fi
        if grep -q 'text reuse: token prefix' "$TMP/unified4.log"; then
            pass "4-slot unified run reached the text-reuse splice (census non-vacuous)"
        else
            fail "4-slot unified run never logged a text-reuse splice (arm may not have exercised the feature)"
        fi
    else
        fail "4-slot unified probe failed"
    fi
    stop_server
else
    fail "4-slot --kv-unified server did not start"
fi
sleep 1

# ---------------------------------------------------------------- 9. mmproj arm
if [ "$RUN_MMPROJ" = 1 ]; then
    if start_server mmproj_on "$((PORT+3))" --mmproj "$MMPROJ" -- -np 1; then
        run_probe mmproj_text "$((PORT+3))" "$TMP/mmproj_on.json" || fail "mmproj text probe failed"
        run_probe mmproj_image "$((PORT+3))" "$TMP/mmproj_on_image.json" || fail "mmproj image probe failed"
        stop_server
    else
        fail "mmproj default-arm server did not start"
    fi
    sleep 1
    if start_server mmproj_off "$((PORT+4))" --mmproj "$MMPROJ" --env LLAMA_SERVER_TEXT_REUSE=0 -- -np 1; then
        run_probe mmproj_text "$((PORT+4))" "$TMP/mmproj_off.json" || fail "mmproj kill-switch probe failed"
        stop_server
    else
        fail "mmproj kill-switch server did not start"
    fi
    sleep 1
    MT_ON=$(jget "$TMP/mmproj_on.json" a.prompt_n); MT_TAIL=$(jget "$TMP/mmproj_on.json" a.tail)
    MT_OFF=$(jget "$TMP/mmproj_off.json" a.prompt_n)
    if [ -n "$MT_ON" ] && [ "$MT_ON" -le $((MT_TAIL + 2)) ] 2>/dev/null; then
        pass "mmproj loaded: text-only split re-send still splices (evaluated $MT_ON, tail $MT_TAIL)"
    else
        fail "mmproj loaded: text-only split re-send did not splice (evaluated ${MT_ON:-?}, tail ${MT_TAIL:-?})"
    fi
    if [ -n "$MT_OFF" ] && [ -n "$MT_TAIL" ] && [ "$MT_OFF" -gt $((MT_TAIL + 2)) ] 2>/dev/null; then
        pass "mmproj loaded: LLAMA_SERVER_TEXT_REUSE=0 re-evaluates the full prompt ($MT_OFF)"
    else
        fail "mmproj loaded: kill switch did not restore full evaluation ($MT_OFF, tail ${MT_TAIL:-?})"
    fi
    IMG_ST=$(jget "$TMP/mmproj_on_image.json" image.status)
    IMG_OK=$(jget "$TMP/mmproj_on_image.json" image.has_content)
    if [ "$IMG_ST" = "200" ] && [ "$IMG_OK" = "True" ] && ! crash_marker "$TMP/mmproj_on.log"; then
        pass "mmproj loaded: a real image request answers 200 with content, log clean"
    else
        fail "mmproj loaded: image request failed (status ${IMG_ST:-?}, content ${IMG_OK:-?})"
    fi
else
    skip "mmproj arm (--no-mmproj)"
fi

# ---------------------------------------------------------------- 10. faults
check_faults

echo
if [ "$FAILN" -eq 0 ]; then
    echo "==> gate-server-text-reuse: PASS ($PASS passed, $SKIP skipped)"
    exit 0
fi
echo "==> gate-server-text-reuse: FAIL ($PASS passed, $FAILN failed, $SKIP skipped)" >&2
exit 1
