# pdecs.py PORT NREC NGEN MODE: streamed greedy decode with per-token arrival times.  MODE fresh = new prompt + NGEN in one
# request (cache_prompt false); cache = prime the prompt (n_predict 1) then NGEN from the cache in a second request.
# Prints t/s per 64-token window, so a slowdown right after the prefill shows where it sits.
import hashlib, json, sys, time, urllib.request
port, nrec, ngen, mode = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), sys.argv[4]
body = " ".join("Record %d: the shipment of %d crates left depot %d on day %d." % (i, (i * 7) % 97, i % 13, i % 31) for i in range(nrec))
prompt = body + "\nList the depots that appear most often and explain your reasoning in detail."
def req(n, cache, stream):
    return urllib.request.Request("http://127.0.0.1:%s/completion" % port, data=json.dumps({"prompt": prompt, "n_predict": n, "temperature": 0, "top_k": 1, "cache_prompt": cache, "ignore_eos": True, "stream": stream}).encode(), headers={"Content-Type": "application/json"})
if mode == "cache":
    json.load(urllib.request.urlopen(req(1, True, False), timeout=3600))
r = urllib.request.urlopen(req(ngen, mode == "cache", True), timeout=3600)
ts, txt, timings = [], [], None
for line in r:
    line = line.decode().strip()
    if not line.startswith("data: "):
        continue
    d = json.loads(line[6:])
    now = time.time()
    if d.get("content"):
        n = len(d.get("tokens", [])) or 1
        ts.extend([now] * n); txt.append(d["content"])
    if d.get("stop"):
        timings = d.get("timings"); break
w = 64; win = []
for k in range(w, len(ts) + 1, w):
    dt = ts[k - 1] - ts[k - w] if k > w else None
    win.append("%.0f" % ((w - 1) / dt) if dt else "-")
first = (ts[w - 1] - ts[0]) if len(ts) >= w else 0
print("pdecs %s: %d tok, windows of %d (t/s): %s | first %d tok %.2f s | server %.1f t/s | sha %s" % (mode, len(ts), w, " ".join(win[1:]) if len(win) > 1 else "", w, first, timings["predicted_per_second"] if timings else -1, hashlib.sha256("".join(txt).encode()).hexdigest()[:12]), flush=True)
