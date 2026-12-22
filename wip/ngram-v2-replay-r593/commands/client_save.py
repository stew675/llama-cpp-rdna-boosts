#!/usr/bin/env python3
"""client.py plus the full text: each prompt once, greedy, thinking off, 1024 new tokens. One JSON line per prompt
(with the decode time, so the cost per target step can be computed) and the text in TEXTDIR/ARM/PROMPT.

Usage: client_save.py PORT ARM OUT.jsonl TEXTDIR PROMPT...
"""
import hashlib, json, os, sys, time, urllib.request

port, arm, out, tdir = sys.argv[1:5]
os.makedirs(f"{tdir}/{arm}", exist_ok=True)
with open(out, "a") as fo:
    for path in sys.argv[5:]:
        body = {"messages": [{"role": "user", "content": open(path).read()}], "temperature": 0, "top_k": 1,
                "max_tokens": 1024, "seed": 1, "chat_template_kwargs": {"enable_thinking": False}, "cache_prompt": False}
        req = urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions", data=json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json"})
        t0 = time.time(); r = json.load(urllib.request.urlopen(req, timeout=900)); wall = time.time() - t0
        text = r["choices"][0]["message"].get("content") or ""; t = r.get("timings", {})
        name = path.rsplit("/", 1)[-1]
        open(f"{tdir}/{arm}/{name}", "w").write(text)
        rec = {"arm": arm, "prompt": name, "wall_s": round(wall, 2), "n_gen": t.get("predicted_n"),
               "eval_ms": round(t.get("predicted_ms", 0), 1), "tg_tps": round(t.get("predicted_per_second", 0), 2),
               "draft_n": t.get("draft_n"), "draft_acc": t.get("draft_n_accepted"),
               "text_sha": hashlib.sha256(text.encode()).hexdigest()[:12], "text_len": len(text)}
        fo.write(json.dumps(rec) + "\n"); fo.flush(); print(json.dumps(rec), flush=True)
