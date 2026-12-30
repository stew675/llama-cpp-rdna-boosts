# order.py PORT: prompt order of llama-server with several prompts waiting (one shared KV pool, 4 slots); time to first token per request
import json, sys, threading, time, urllib.request
P = sys.argv[1]
def post(path, body):
    return urllib.request.urlopen(urllib.request.Request(f"http://127.0.0.1:{P}{path}", json.dumps(body).encode(), {"Content-Type": "application/json"}), timeout=900)
def req(prompt, n_predict, slot, out, key):
    t0 = time.time(); first = None; last = {}
    for l in post("/completion", dict(prompt=prompt, n_predict=n_predict, id_slot=slot, stream=True, cache_prompt=True, temperature=0, top_k=1, ignore_eos=True)):
        if not l.startswith(b"data: "): continue
        last = json.loads(l[6:])
        if first is None and last.get("content"): first = time.time() - t0
    t = last.get("timings", {}); out[key] = (first or -1, time.time() - t0, t.get("prompt_n"), t.get("predicted_n"))
def text(tag, n):
    return "".join(f"Log {tag} entry {i}: pump {i*7%991} pressure checked, filter {i*13%977} replaced, valve notes filed by crew {i%17}. " for i in range(n))
per = len(json.load(post("/tokenize", {"content": text("A", 200)}))["tokens"]) / 200
def T(tag, tokens): return text(tag, int(tokens / per))
def run(jobs):  # (delay, prompt, n_predict, slot, key)
    out = {}; th = []
    for d, *a in jobs:
        time.sleep(d); th.append(threading.Thread(target=req, args=(a[0], a[1], a[2], out, a[3]))); th[-1].start()
    [x.join() for x in th]; return out
def show(name, o):
    for k, (f, w, p, g) in o.items(): print(f"   {name} | {k}: read {p}, first token {f:.1f} s", flush=True)
N = 100000
for tag, cold, warm in (("A", 0, 3), ("C", 3, 0)):
    w = T(tag, N); run([(0, w, 4, warm, "w")])
    show(f"follow-up on slot {warm}, cold prompt on slot {cold}", run([(0, T(tag + "x", N), 20, cold, "cold prompt"), (3, w + T(tag + "y", 1600), 20, warm, "follow-up")]))
show("new 10K prompt on slot 3, cold prompt on slot 0", run([(0, T("G", N), 20, 0, "cold prompt"), (3, T("H", 10000), 20, 3, "10K prompt")]))
show("two cold prompts, 1 s apart", run([(0, T("I", N), 20, 0, "slot 0"), (1, T("J", N), 20, 1, "slot 1")]))
for slot in (0, 3):  # 5K prompts on the other three slots without a break for 150 s, a 60K prompt on this one
    o = {}; t0 = time.time(); done = [False]
    def feed(s):
        i = 0
        while not done[0] and time.time() - t0 < 150: i += 1; req(T(f"S{slot}{s}-{i}", 5000), 1, s, o, f"{s}-{i}")
    th = [threading.Thread(target=feed, args=(s,)) for s in range(4) if s != slot]; [x.start() for x in th]; time.sleep(1)
    r = {}; req(T(f"L{slot}", 60000), 5, slot, r, "l"); done[0] = True; [x.join() for x in th]
    f = sorted(v[0] for v in o.values())
    print(f"   60K prompt on slot {slot}, 5K prompts on the other three for up to 150 s | 60K prompt: first token {r['l'][0]:.1f} s; {len(f)} 5K prompts: median {f[len(f)//2]:.1f} s, max {f[-1]:.1f} s", flush=True)
