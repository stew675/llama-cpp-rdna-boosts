#!/usr/bin/env python3
"""Next-token agreement with exact attention, at depth. Takes the exact-attention coding answers from run31 (the
NEEDLE run's n-ours-q8 arm) and feeds each one to this server one token at a time after the same long prefix: every
step is a one-token batch (a generation step, where BasinKV attends sparsely), and the server's top token is compared
with the token exact attention chose. One JSON line per depth: steps, agreements, and the lengths of the agreeing runs.

Usage: client_agree.py PORT ARM OUT.jsonl LONGTEXT NEEDLE31.jsonl DEPTH_TOKENS...
"""
import json, sys, urllib.request

port, arm, out, longtext, needle = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4], sys.argv[5]
depths = [int(d) for d in sys.argv[6:]]

def post(path, body, timeout):
    req = urllib.request.Request(f"http://127.0.0.1:{port}{path}", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    return json.load(urllib.request.urlopen(req, timeout=timeout))

# the same planted text and question as client_needle.py, so the prefix is exactly what run31 answered
NEEDLES = [(4000, 17, "PELICAN"), (40000, 42, "SAFFRON"), (90000, 63, "GLACIER"),
           (150000, 88, "TAMARIND"), (230000, 95, "OBSIDIAN")]
Q = ("\n\n---\nAbove is C++ source code. Without repeating it, explain in a few sentences what the last function "
     "in the text does, then write a short Python sketch of the same logic.")
text = open(longtext, encoding="utf-8", errors="replace").read()
ratio = 400000 / len(post("/tokenize", {"content": text[:400000]}, 300)["tokens"])
planted = text
for pos, mod, word in sorted(NEEDLES, reverse=True):
    c = planted.rfind("\n", 0, int(pos * ratio)) + 1
    planted = planted[:c] + f"// NOTE: the deployment code word for module {mod} is {word}.\n" + planted[c:]

exact = {}
for line in open(needle):
    r = json.loads(line)
    if r.get("arm", "").startswith("n-ours") and "code_answer" in r:
        exact[r["depth"]] = r["code_answer"]

with open(out, "a") as fo:
    for d in depths:
        if d not in exact:
            continue
        prompt = post("/apply-template", {"messages": [{"role": "user", "content": planted[: int(d * ratio)] + Q}],
                                          "chat_template_kwargs": {"enable_thinking": False}}, 300)["prompt"]
        toks = post("/tokenize", {"content": exact[d], "with_pieces": True}, 300)["tokens"]
        pieces = [t["piece"] for t in toks]
        agree, runs, run = 0, [], 0
        for i in range(len(pieces)):
            body = {"prompt": prompt + "".join(pieces[:i]), "n_predict": 1, "temperature": 0, "top_k": 1,
                    "cache_prompt": True, "seed": 1}
            got = post("/completion", body, 3600).get("content", "")
            if got == pieces[i]:
                agree += 1; run += 1
            else:
                runs.append(run); run = 0
        runs.append(run)
        rec = {"arm": arm, "depth": d, "steps": len(pieces), "agree": agree,
               "rate": round(agree / max(1, len(pieces)), 4), "runs": runs}
        fo.write(json.dumps(rec) + "\n"); fo.flush(); print(json.dumps(rec), flush=True)
