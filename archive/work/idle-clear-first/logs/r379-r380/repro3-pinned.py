#!/usr/bin/env python3
# PR #380 probe, second arm: A holds ~40K cells idle, B's 30K prompt arrives -> does r379 purge A (losing its
# state, so A's next turn re-prefills everything) instead of saving+clearing it before B's prefill/restore?
# Usage: repro2.py PORT A1_tokens B1_tokens EXTRA_tokens
import json, sys, random, urllib.request

port, ta, tb, te = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4])
A_ = "pump valve filter gauge sensor relay bearing rotor stator flange gasket impeller coupling manifold actuator".split()
B_ = "inspected replaced calibrated cleaned tightened lubricated tested rebuilt adjusted logged flagged measured".split()

def text(seed, nwords):
    R = random.Random(seed); w = []
    while len(w) < nwords:
        w.append("Entry %d: the %s at station %d was %s by crew %d on day %d, reading %.2f." % (
            len(w), R.choice(A_), R.randrange(9000), R.choice(B_), R.randrange(97), R.randrange(365), R.random()*500))
    return " ".join(w)

def req(prompt, slot, ngen=8):
    body = json.dumps({"prompt": prompt, "n_predict": ngen, "temperature": 0, "top_k": 1,
                       "cache_prompt": True, "id_slot": slot}).encode()
    r = json.load(urllib.request.urlopen(urllib.request.Request(
        "http://127.0.0.1:%s/completion" % port, data=body,
        headers={"Content-Type": "application/json"}), timeout=3600))
    t = r["timings"]
    return r.get("tokens_evaluated", 0), t["prompt_n"], t["prompt_ms"]/1000.0, t["prompt_per_second"]

_, pn, _, _ = req(text(1, 200), 0, ngen=1)
ratio = pn / 200.0
print("word->token ratio %.3f" % ratio, flush=True)
W = lambda t: int(t / ratio)

p1  = text(11, W(ta))
p2  = text(22, W(tb))
p1b = p1 + "\n\n" + text(33, W(te))   # A's next turn: its context plus ~EXTRA new tokens

for name, p, slot in (("A turn1", p1, 0), ("B turn1", p2, 1), ("A turn2", p1b, 0)):
    ctx, pn, ps, pps = req(p, slot)
    print("%-8s slot %d: ctx %6d, prefilled %6d tokens in %6.2f s (%6.0f t/s)" % (name, slot, ctx, pn, ps, pps), flush=True)
