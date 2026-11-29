#!/usr/bin/env bash
# Long-context endpoint triage: is a "corruption" report a defect, or an out-of-distribution completion?
#
# WHY THIS EXISTS (issue #398, 2026-11-29): a raw `/completion` on an INSTRUCT model that ends with
# "Reply with only the codename, nothing else." stops with EOS (n_gen=1, empty text, EOS at p ~ 0.99).
# That is the model ending its turn, not a broken prefill. Read as a kernel bug it looks exactly like
# one: deterministic per prompt length, and the outcome flips with length, so it produces a "band map"
# that moves with the batch size and between builds. It cost a day here and it is the same false
# positive that the whole of ggml-org/llama.cpp#30884's EOS table is made of (the reporter's own
# first comment on that issue has the chat-endpoint control that disproves it).
#
# THE RULE: a long-context "corruption" claim is only a bug when it reproduces through the endpoint that
# is correct for the model:
#   * an INSTRUCT model: `/v1/chat/completions` (the template is part of the computation);
#   * a BASE model written for continuation (e.g. the Flash-Next L1 arm): raw `/completion`, where an
#     EOS is not the failure mode anyway - the real signature is repeated garbage ('//////', a NaN) or
#     null logprobs.
# A raw-`/completion` EOS on an instruct model is a completion, not a defect.
#
# Usage: ./check-long-ctx-triage.sh [options]
#   --server PATH     llama-server (default: $HOME/llama.cpp/build-rocm/bin/llama-server)
#   --model PATH      GGUF (default: the 27B UD-Q4_K_M the upstream report uses)
#   --n "100 200 ..." paragraph counts to sweep (default: "100 200 300 500 877" = 10k..87k tokens)
#   --expect STR      the answer a correct chat turn must contain (default AMBERFROST9317)
#   --dev IDX         HIP_VISIBLE_DEVICES (default 0)
#   --ub N            ubatch size (default 288, the upstream report's)
#   --ctk/--ctv TYPE  KV types (default f16, the upstream report's)
#   --rawgen N        tokens to ask the raw arm for (default 32)
#   --keep DIR        keep the generated prompts and the per-length JSON here
#
# Exit: 0 when every chat-endpoint length answered; 1 when a chat length did not (a real candidate:
# capture the log, then bisect the kernels); 2 on a usage/setup error.
#
# It never reads or writes a heat map, never enables a diagnostic env, and leaves the tree untouched.
set -uo pipefail
HERE=$(dirname "$(readlink -f "$0")")
SERVER=${LLAMA_SERVER:-$HOME/llama.cpp/build-rocm/bin/llama-server}
MODEL=${MODEL:-/llm/models/Qwen3.8/27B/Q4_K_M/Qwen3.8-27B-UD-Q4_K_M.gguf}
NS=${NS:-"100 200 300 500 877"}
EXPECT=${EXPECT:-AMBERFROST9317}
DEV=${DEV:-0}
UB=${UB:-288}
CTK=${CTK:-f16}
CTV=${CTV:-f16}
RAWGEN=${RAWGEN:-32}
KEEP=${KEEP:-}
PORT=${PORT:-8131}

while [ $# -gt 0 ]; do
    case "$1" in
        --server) SERVER=$2; shift 2 ;;
        --model)  MODEL=$2; shift 2 ;;
        --n)      NS=$2; shift 2 ;;
        --expect) EXPECT=$2; shift 2 ;;
        --dev)    DEV=$2; shift 2 ;;
        --ub)     UB=$2; shift 2 ;;
        --ctk)    CTK=$2; shift 2 ;;
        --ctv)    CTV=$2; shift 2 ;;
        --rawgen) RAWGEN=$2; shift 2 ;;
        --keep)   KEEP=$2; shift 2 ;;
        -h|--help) sed -n '2,40p' "$0"; exit 0 ;;
        *) echo "unknown argument: $1" >&2; exit 2 ;;
    esac
done

[ -x "$SERVER" ] || { echo "no server at $SERVER" >&2; exit 2; }
[ -f "$MODEL" ]  || { echo "no model at $MODEL" >&2; exit 2; }

WORK=$(mktemp -d "${TMPDIR:-/tmp}/lctx-triage.XXXXXX")
SPID=
cleanup() { [ -n "$SPID" ] && kill -INT "$SPID" 2>/dev/null; wait "$SPID" 2>/dev/null; [ -n "$KEEP" ] && cp -a "$WORK/." "$KEEP/"; rm -rf "$WORK"; }
trap cleanup EXIT

for n in $NS; do "$HERE/gen-prompt.py" "$n" "$WORK/p$n.txt" >/dev/null; done

echo "== server: $SERVER"
echo "== model:  $MODEL"
echo "== sweep:  N = $NS  (-ub $UB, -ctk $CTK -ctv $CTV, dev $DEV)"
echo

HIP_VISIBLE_DEVICES=$DEV "$SERVER" -m "$MODEL" \
  -ngl 99 -c 100000 -b 2048 -ub "$UB" -fa on -ctk "$CTK" -ctv "$CTV" \
  --port "$PORT" --no-ui --parallel 1 --fit off > "$WORK/server.log" 2>&1 &
SPID=$!
ready=0
for _ in $(seq 1 300); do
    kill -0 "$SPID" 2>/dev/null || { echo "server died:"; tail -5 "$WORK/server.log"; exit 2; }
    case "$(curl -s -m 2 "http://127.0.0.1:$PORT/health" || true)" in
        *'"ok"'*) ready=1; break ;;
    esac
    sleep 1
done
[ "$ready" = 1 ] || { echo "server never became healthy" >&2; exit 2; }

python3 - "$WORK" "$PORT" "$NS" "$EXPECT" "$RAWGEN" <<'PY'
import json, sys, urllib.request

work, port, ns, expect, rawgen = sys.argv[1], sys.argv[2], sys.argv[3].split(), sys.argv[4], int(sys.argv[5])

def post(path, body):
    req = urllib.request.Request(f"http://127.0.0.1:{port}{path}", json.dumps(body).encode(),
                                {"Content-Type": "application/json"})
    return json.load(urllib.request.urlopen(req, timeout=7200))

print(f"{'prompt_n':>9}  {'raw':<28}  chat")
print("-" * 78)
bad = 0
for n in ns:
    prompt = open(f"{work}/p{n}.txt", encoding="utf-8").read()

    # 1. raw /completion: the mode that produces the false positive on an instruct model.
    raw = post("/completion", {"prompt": prompt, "n_predict": rawgen, "temperature": 0, "top_k": 1,
                               "cache_prompt": False, "logprobs": 5})
    raw_n = raw["timings"]["prompt_n"]
    raw_stop = raw.get("stop_type")
    raw_text = (raw.get("content") or "").strip()
    raw_desc = (f"EOS after {raw['timings']['predicted_n']} tok" if raw_stop == "eos" and not raw_text
                else f"{raw['timings']['predicted_n']} tok {raw_text[:10]!r}")

    # 2. the template endpoint: for an instruct model this is the correct computation.
    chat = post("/v1/chat/completions", {"messages": [{"role": "user", "content": prompt}],
                                         "temperature": 0, "max_tokens": 64, "cache_prompt": False,
                                         "chat_template_kwargs": {"enable_thinking": False}})
    choice = chat["choices"][0]
    content = (choice["message"].get("content") or "").strip()
    chat_ok = expect in content
    chat_desc = ("OK " + content[:24].replace("\n", " ")) if chat_ok else (f"FAIL{choice['finish_reason']} " + content[:24].replace("\n", " "))
    if not chat_ok:
        bad += 1
    print(f"{raw_n:>9}  {raw_desc:<28}  {chat_desc}")

    json.dump({"n": n, "raw": raw, "chat": chat}, open(f"{work}/n{n}.json", "w"))

print("-" * 78)
print(f"{bad} of {len(ns)} chat-endpoint lengths failed.")
if bad == 0:
    print("VERDICT: the chat endpoint answered at every length. Any raw-EOS above is the instruct")
    print("         model ending its turn, not a prefill defect. This is NOT a corruption report.")
    print("         (A real one shows repeated garbage or null logprobs through the correct endpoint.)")
else:
    print("VERDICT: at least one chat-endpoint length failed. That IS a candidate corruption:")
    print("         keep this log (--keep DIR), then bisect the kernels on that length.")
sys.exit(0 if bad == 0 else 1)
PY
