#!/usr/bin/env python3
"""Send each prompt once to a running llama-server and write one JSON line per prompt.

Usage: client.py PORT ARM OUT.jsonl PROMPT...
Greedy (temperature 0), thinking off, 512 new tokens, so arms can be compared token for token.
"""
import hashlib, json, sys, time, urllib.request

port, arm, out = sys.argv[1], sys.argv[2], sys.argv[3]
with open(out, "a") as fo:
    for path in sys.argv[4:]:
        body = {
            "messages": [{"role": "user", "content": open(path).read()}],
            "temperature": 0, "top_k": 1, "max_tokens": 512, "seed": 1,
            "chat_template_kwargs": {"enable_thinking": False},
        }
        req = urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions",
                                     data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
        t0 = time.time()
        r = json.load(urllib.request.urlopen(req, timeout=900))
        wall = time.time() - t0
        text = r["choices"][0]["message"].get("content") or ""
        t = r.get("timings", {})
        rec = {
            "arm": arm, "prompt": path.rsplit("/", 1)[-1], "wall_s": round(wall, 2),
            "n_prompt": t.get("prompt_n"), "pp_tps": round(t.get("prompt_per_second", 0), 1),
            "n_gen": t.get("predicted_n"), "tg_tps": round(t.get("predicted_per_second", 0), 2),
            "draft_n": t.get("draft_n"), "draft_acc": t.get("draft_n_accepted"),
            "text_sha": hashlib.sha256(text.encode()).hexdigest()[:12], "text_len": len(text),
        }
        fo.write(json.dumps(rec) + "\n"); fo.flush()
        print(json.dumps(rec), flush=True)
