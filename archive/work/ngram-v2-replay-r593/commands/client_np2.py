#!/usr/bin/env python3
"""Two sequences at once: the server runs -np 2 --no-kv-unified; each pair of requests is sent at the same moment,
one pinned to slot 0 and one to slot 1. Greedy, thinking off, 512 tokens.

Usage: client_np2.py PORT ARM OUT.jsonl PROMPT...
Pairs: every prompt against itself (both slots verify the same text in one step), then each prompt against the next.
One JSON line per request, with the slot, the partner prompt, the text hash and the per-request draft counts.
"""
import hashlib, json, sys, threading, time, urllib.request

port, arm, out = sys.argv[1:4]; paths = sys.argv[4:]

def chat(path, slot, res):
    body = {"messages": [{"role": "user", "content": open(path).read()}], "temperature": 0, "top_k": 1,
            "max_tokens": 512, "seed": 1, "chat_template_kwargs": {"enable_thinking": False}, "id_slot": slot,
            "cache_prompt": False}
    req = urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    try:
        r = json.load(urllib.request.urlopen(req, timeout=900))
        text = r["choices"][0]["message"].get("content") or ""; t = r.get("timings", {})
        res[slot] = {"text_sha": hashlib.sha256(text.encode()).hexdigest()[:12], "n_gen": t.get("predicted_n"),
                     "tg_tps": round(t.get("predicted_per_second", 0), 2), "draft_n": t.get("draft_n"),
                     "draft_acc": t.get("draft_n_accepted")}
    except Exception as ex:
        res[slot] = {"error": repr(ex)}

pairs = [(p, p) for p in paths] + [(paths[i], paths[(i + 1) % len(paths)]) for i in range(len(paths))]
with open(out, "a") as fo:
    for a, b in pairs:
        res = {}; th = [threading.Thread(target=chat, args=(a, 0, res)), threading.Thread(target=chat, args=(b, 1, res))]
        for t in th: t.start()
        for t in th: t.join()
        for slot, path, other in ((0, a, b), (1, b, a)):
            d = {"arm": arm, "slot": slot, "prompt": path.rsplit("/", 1)[-1], "partner": other.rsplit("/", 1)[-1], **res[slot]}
            fo.write(json.dumps(d) + "\n"); fo.flush(); print(json.dumps(d), flush=True)
