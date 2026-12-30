# pause.py PORT: a KV pool that is too small for the requests for the requests with two replies, so requests are paused and resumed while others read prompts
import json, sys, threading, time, urllib.error, urllib.request
P = sys.argv[1]; res = []; bad = []
def post(path, body): return urllib.request.urlopen(urllib.request.Request(f"http://127.0.0.1:{P}{path}", json.dumps(body).encode(), {"Content-Type": "application/json"}), timeout=900)
def text(tag, n): return "".join(f"Log {tag} entry {i}: pump {i*7%991} pressure checked, filter {i*13%977} replaced, valve notes filed by crew {i%17}. " for i in range(n))
per = len(json.load(post("/tokenize", {"content": text("A", 200)}))["tokens"]) / 200
def client(c):  # client 0: two replies per request (n_cmpl 2), which the admission and the full-pool stop leave alone; the others: prompts to read
    sizes = [(24000, 60), (18000, 40), (9000, 30), (21000, 50), (6000, 20)]
    for i in range(4 if c == 0 else 14):
        p, g = (14000, 5000) if c == 0 else sizes[(c + i) % 5]; t = time.time()
        try:
            r = json.load(post("/completion", dict(prompt=text(f"{c}-{i}", int(p / per)), n_predict=g, n_cmpl=2 if c == 0 else 1, temperature=0, ignore_eos=True)))
            n = [x["timings"]["predicted_n"] for x in (r if isinstance(r, list) else [r])]
            (res if all(x == g for x in n) else bad).append((c, i, p, n, g, round(time.time() - t, 1)))
        except urllib.error.HTTPError as e: bad.append((c, i, p, e.read().decode()[:120]))
        except Exception as e: bad.append((c, i, p, repr(e)[:120]))
seen = [0, 0, 0]; stop = [False]
def m():
    while not stop[0]:
        try:
            s = json.load(urllib.request.urlopen(f"http://127.0.0.1:{P}/slots", timeout=5)); seen[0] += 1
        except Exception: seen[2] += 1
        time.sleep(0.2)
w = threading.Thread(target=m); w.start(); th = [threading.Thread(target=client, args=(c,)) for c in range(3)]; t0 = time.time()
for x in th: x.start(); time.sleep(0.5)
[x.join() for x in th]; stop[0] = True; w.join()
print(f"   {len(res)} requests complete, {len(bad)} bad {bad[:3]}, {time.time()-t0:.0f} s, longest {max([r[5] for r in res] or [0])} s, slot polls failed {seen[2]}")
for l in urllib.request.urlopen(f"http://127.0.0.1:{P}/metrics").read().decode().split("\n"):
    if "preempt" in l and not l.startswith("#"): print("   " + l)
