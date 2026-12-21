# client_text.py PORT ARM PROMPT_FILE N[,N...] OUT.jsonl: one greedy chat completion (template, reasoning on, as stew's gate runs reasoning.txt); records the
# text hash, length, decode speed and the server's draft counts (from /slots, when it reports them)
import json, sys, hashlib, urllib.request, time
port, arm, pf, ns, out = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4], sys.argv[5]
prompt = open(pf).read()
def post(path, body):
    r = urllib.request.Request(f"http://127.0.0.1:{port}{path}", data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    return json.load(urllib.request.urlopen(r, timeout=3600))
for n in [int(x) for x in ns.split(',')]:
    t = time.time()
    r = post("/v1/chat/completions", {"messages": [{"role": "user", "content": prompt}], "max_tokens": n,
             "temperature": 0, "top_k": 1, "seed": 42, "cache_prompt": False, "logprobs": True, "top_logprobs": 1, "chat_template_kwargs": {"enable_thinking": True}})
    m = r["choices"][0]["message"]; txt = (m.get("reasoning_content") or "") + "\n---\n" + (m.get("content") or ""); tm = r.get("timings", {})
    lp = [c.get("logprob") for c in ((r["choices"][0].get("logprobs") or {}).get("content") or [])]
    rec = {"arm": arm, "prompt": pf.rsplit("/", 1)[-1], "n": n, "chars": len(txt), "sha": hashlib.sha256(txt.encode()).hexdigest()[:12],
           "tg_tps": round(tm.get("predicted_per_second", 0), 2), "drafted": tm.get("draft_n"), "accepted": tm.get("draft_n_accepted"),
           "wall_s": round(time.time() - t, 1), "lp_sha": hashlib.sha256(repr(lp).encode()).hexdigest()[:12], "lp": lp}
    print(json.dumps(rec)); open(out, "a").write(json.dumps(rec) + "\n")
