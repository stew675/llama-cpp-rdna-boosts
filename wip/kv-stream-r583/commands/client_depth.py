#!/usr/bin/env python3
"""Speed by depth: send growing prefixes of one long text (each request reuses the cache of the one before), each
followed by the same question; greedy, thinking off, 256 new tokens. One JSON line per depth.

Usage: client_depth.py PORT ARM OUT.jsonl LONGTEXT DEPTH_TOKENS...
"""
import json, sys, time, urllib.request

port, arm, out, longtext = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4]
depths = [int(d) for d in sys.argv[5:]]
Q = ("\n\n---\nAbove is C++ source code. Without repeating it, explain in a few sentences what the last function "
     "in the text does, then write a short Python sketch of the same logic.")
text = open(longtext, encoding="utf-8", errors="replace").read()

def post(path, body, timeout):
    req = urllib.request.Request(f"http://127.0.0.1:{port}{path}", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    return json.load(urllib.request.urlopen(req, timeout=timeout))

# chars per token on a 400K-char sample, to cut prefixes at about the wanted depth
ratio = 400000 / len(post("/tokenize", {"content": text[:400000]}, 300)["tokens"])
with open(out, "a") as fo:
    for d in depths:
        body = {
            "messages": [{"role": "user", "content": text[: int(d * ratio)] + Q}],
            "temperature": 0, "top_k": 1, "max_tokens": 256, "seed": 1,
            "chat_template_kwargs": {"enable_thinking": False}, "cache_prompt": True,
        }
        t0 = time.time()
        try:
            r = post("/v1/chat/completions", body, 3600)
        except Exception as e:
            rec = {"arm": arm, "depth": d, "error": str(e)[:300]}
            fo.write(json.dumps(rec) + "\n"); fo.flush(); print(json.dumps(rec), flush=True)
            break
        t = r.get("timings", {})
        rec = {
            "arm": arm, "depth": d, "wall_s": round(time.time() - t0, 1), "n_ctx_used": r.get("usage", {}).get("prompt_tokens"),
            "n_prompt_new": t.get("prompt_n"), "pp_tps": round(t.get("prompt_per_second", 0), 1),
            "n_gen": t.get("predicted_n"), "tg_tps": round(t.get("predicted_per_second", 0), 2),
            "draft_n": t.get("draft_n"), "draft_acc": t.get("draft_n_accepted"),
            "text_len": len(r["choices"][0]["message"].get("content") or ""),
        }
        fo.write(json.dumps(rec) + "\n"); fo.flush()
        print(json.dumps(rec), flush=True)
