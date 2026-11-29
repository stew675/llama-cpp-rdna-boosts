#!/usr/bin/env python3
# PR #380 repro probe: with cache_idle_slots ON, lazy idle slots OFF, unified KV: does a prompt-cache
# restore of slot A fail (whole prompt re-processed) while idle slot B still holds its cells?
# Usage: repro.py PORT
import json, sys, random, urllib.request

port = sys.argv[1]
A_ = "pump valve filter gauge sensor relay bearing rotor stator flange gasket impeller coupling manifold actuator".split()
B_ = "inspected replaced calibrated cleaned tightened lubricated tested rebuilt adjusted logged flagged measured".split()

def text(seed, nwords, tail=""):
    R = random.Random(seed)
    w = []
    while len(w) < nwords:
        w.append("Entry %d: the %s at station %d was %s by crew %d on day %d, reading %.2f." % (
            len(w), R.choice(A_), R.randrange(9000), R.choice(B_), R.randrange(97), R.randrange(365), R.random()*500))
    return " ".join(w) + tail

def req(prompt, slot, ngen=8):
    body = json.dumps({"prompt": prompt, "n_predict": ngen, "temperature": 0, "top_k": 1,
                       "cache_prompt": True, "id_slot": slot}).encode()
    r = json.load(urllib.request.urlopen(urllib.request.Request(
        "http://127.0.0.1:%s/completion" % port, data=body,
        headers={"Content-Type": "application/json"}), timeout=3600))
    t = r["timings"]
    return r.get("tokens_evaluated", 0), t["prompt_n"], t["prompt_ms"]/1000.0, t["prompt_per_second"], r["content"][:40]

# probe the word->token ratio once
_, pn, *_ = req(text(1, 200), 0, ngen=1)
ratio = pn / 200.0
print("probe: 200 words -> %d tokens (ratio %.3f)" % (pn, ratio), flush=True)

target = int(sys.argv[2]) if len(sys.argv) > 2 else 30000
W = int(target / ratio)
print("target %d tokens -> %d words per prompt" % (target, W), flush=True)

p1 = text(11, W)
p2 = text(22, W)
p1b = p1 + "\n\n" + text(33, int(2000/ratio))  # turn 2 of agent A: ~2K more tokens

for name, p, slot in (("A turn1", p1, 0), ("B turn1", p2, 1), ("A turn2", p1b, 0)):
    ctx, pn, ps, pps, out = req(p, slot)
    print("%-8s slot %d: ctx %6d, prefilled %6d tokens in %6.2f s (%6.0f t/s)  %r" % (
        name, slot, ctx, pn, ps, pps, out), flush=True)
