# mtpshort.py PORT: short-context speculation benchmark. Greedy (sha), prose chat, code chat (x2 each), then 2 concurrent chats.
import hashlib, json, sys, threading, urllib.request
port = sys.argv[1]
def post(path, body):
    req = urllib.request.Request("http://127.0.0.1:%s%s" % (port, path), data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    return json.load(urllib.request.urlopen(req, timeout=900))
def acc(t): return "%s/%s" % (t.get("draft_n_accepted"), t.get("draft_n"))
g = post("/completion", {"prompt": "Write a detailed technical explanation of how a hash table handles collisions, with examples in C.",
                         "n_predict": 400, "temperature": 0, "top_k": 1, "cache_prompt": False})
print("greedy: sha %s %.1f t/s draft %s" % (hashlib.sha256(g["content"].encode()).hexdigest()[:12], g["timings"]["predicted_per_second"], acc(g["timings"])), flush=True)
P = {"prose": "Write a 300-word explanation of how a heat pump works.",
     "code": "Write a Python function that parses an INI file into nested dicts, with error handling and a short docstring."}
for name, p in P.items():
    out = []
    for k in range(2):
        t = post("/v1/chat/completions", {"messages": [{"role": "user", "content": p}], "max_tokens": 600})["timings"]
        out.append("%d tok %.1f t/s draft %s" % (t["predicted_n"], t["predicted_per_second"], acc(t)))
    print("%s: %s" % (name, " | ".join(out)), flush=True)
res = [None, None]
def run(i): res[i] = post("/v1/chat/completions", {"messages": [{"role": "user", "content": list(P.values())[i]}], "max_tokens": 600})["timings"]
th = [threading.Thread(target=run, args=(i,)) for i in range(2)]; [t.start() for t in th]; [t.join() for t in th]
print("concurrent 2: " + " | ".join("%.1f t/s draft %s" % (r["predicted_per_second"], acc(r)) for r in res) +
      " | sum %.1f" % sum(r["predicted_per_second"] for r in res), flush=True)
