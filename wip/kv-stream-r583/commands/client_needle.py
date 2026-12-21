#!/usr/bin/env python3
"""Recall at depth: code words are planted in one long text at fixed token positions; at each depth the prefix up
to that depth is sent (each request reuses the cache of the one before) with a question about every planted word
that lies inside it. Greedy, thinking off. One JSON line per question, with the answer text, so sparse attention
(BasinKV) can be scored against exact attention (kv-stream) on the same text.

Usage: client_needle.py PORT ARM OUT.jsonl LONGTEXT DEPTH_TOKENS...
"""
import json, sys, time, urllib.request

port, arm, out, longtext = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4]
depths = [int(d) for d in sys.argv[5:]]
text = open(longtext, encoding="utf-8", errors="replace").read()

# token position, module number, code word (words chosen to be unlikely in C++ source)
NEEDLES = [(4000, 17, "PELICAN"), (40000, 42, "SAFFRON"), (90000, 63, "GLACIER"),
           (150000, 88, "TAMARIND"), (230000, 95, "OBSIDIAN")]

def post(path, body, timeout):
    req = urllib.request.Request(f"http://127.0.0.1:{port}{path}", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    return json.load(urllib.request.urlopen(req, timeout=timeout))

ratio = 400000 / len(post("/tokenize", {"content": text[:400000]}, 300)["tokens"])

# plant every needle once, at the start of a line near its position, so all depths share one text
planted = text
for pos, mod, word in sorted(NEEDLES, reverse=True):
    c = int(pos * ratio)
    c = planted.rfind("\n", 0, c) + 1
    planted = planted[:c] + f"// NOTE: the deployment code word for module {mod} is {word}.\n" + planted[c:]

with open(out, "a") as fo:
    for d in depths:
        prefix = planted[: int(d * ratio)]
        for pos, mod, word in NEEDLES:
            if pos > d - 1000:
                continue
            q = (f"\n\n---\nSomewhere in the text above, a comment gives the deployment code word for module {mod}. "
                 f"What is that code word? Answer with the word only.")
            body = {"messages": [{"role": "user", "content": prefix + q}], "temperature": 0, "top_k": 1,
                    "max_tokens": 16, "seed": 1, "chat_template_kwargs": {"enable_thinking": False}, "cache_prompt": True}
            t0 = time.time()
            try:
                r = post("/v1/chat/completions", body, 3600)
            except Exception as e:
                rec = {"arm": arm, "depth": d, "needle_pos": pos, "error": str(e)[:300]}
                fo.write(json.dumps(rec) + "\n"); fo.flush(); print(json.dumps(rec), flush=True)
                sys.exit(1)
            ans = (r["choices"][0]["message"].get("content") or "").strip()
            rec = {"arm": arm, "depth": d, "needle_pos": pos, "want": word, "answer": ans[:80],
                   "ok": word.lower() in ans.lower(), "wall_s": round(time.time() - t0, 1),
                   "n_ctx_used": r.get("usage", {}).get("prompt_tokens")}
            fo.write(json.dumps(rec) + "\n"); fo.flush(); print(json.dumps(rec), flush=True)
        # the depth test's own coding question, answer kept for a word-by-word comparison with exact attention
        q = ("\n\n---\nAbove is C++ source code. Without repeating it, explain in a few sentences what the last function "
             "in the text does, then write a short Python sketch of the same logic.")
        body = {"messages": [{"role": "user", "content": prefix + q}], "temperature": 0, "top_k": 1,
                "max_tokens": 192, "seed": 1, "chat_template_kwargs": {"enable_thinking": False}, "cache_prompt": True}
        try:
            r = post("/v1/chat/completions", body, 3600)
            rec = {"arm": arm, "depth": d, "code_answer": r["choices"][0]["message"].get("content") or ""}
        except Exception as e:
            rec = {"arm": arm, "depth": d, "error": str(e)[:300]}
        fo.write(json.dumps(rec) + "\n"); fo.flush(); print(json.dumps(rec)[:200], flush=True)
