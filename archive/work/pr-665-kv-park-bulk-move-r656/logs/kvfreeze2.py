# kvfreeze.py PORT TOKENS ROUNDS: short chat B, then long chat A next to it, B ends first; then A alone. Prints the wait of A's lone turn.
import json, sys, threading, time, urllib.request
P, N, R = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
def chat(m, n, seed=1, ev=None):
    t0 = time.time(); r = urllib.request.urlopen(urllib.request.Request(f"http://127.0.0.1:{P}/v1/chat/completions", json.dumps({"messages": m, "max_tokens": n, "temperature": 0, "top_k": 1, "seed": seed, "stream": True, "reasoning_effort": "low"}).encode(), {"Content-Type": "application/json"}), timeout=3000)
    first = None; txt = ""
    for l in r:
        if not l.startswith(b"data: {"): continue
        for c in json.loads(l[6:]).get("choices", []):
            d = c["delta"]; x = d.get("content") or d.get("reasoning_content")
            if x and ev: ev.set()
            if x: first = first or time.time() - t0; txt += d.get("content") or ""
    return first or -1, time.time() - t0, txt
log = "".join(f"Entry {k}: pump pressure normal, filter {k % 7} checked, valve {k % 13} inspected, vault code {k * 7919 % 100003}.\n" for k in range(N // 27))
A = [{"role": "user", "content": log + "\nWhat is the vault code in entry 77? Answer briefly."}]
f, t, x = chat(A, 300); print(f"   A first turn: first token {f:.1f} s | {x[:60]!r}", flush=True); A.append({"role": "assistant", "content": x})
for r in range(R):
    B = [{"role": "user", "content": f"Round {r}. Write a 300-word story about the number {r}. " + "Keep it plain. " * 200}]
    A.append({"role": "user", "content": f"What is the vault code in entry {100 + r}? Then describe the log in about 200 words."})
    out = {}; ev = threading.Event()
    tb = threading.Thread(target=lambda: out.update(b=chat(B, 400, ev=ev))); ta = threading.Thread(target=lambda: out.update(a=chat(A, 900)))
    tb.start(); ev.wait(60); ta.start(); tb.join(); ta.join()
    A.append({"role": "assistant", "content": out["a"][2]}); A.append({"role": "user", "content": f"What is the vault code in entry {200 + r}? Answer briefly."})
    f, t, x = chat(A, 300); A.append({"role": "assistant", "content": x}); want = str((200 + r) * 7919 % 100003); w2 = str((100 + r) * 7919 % 100003)
    print(f"   round {r}: A next to B {out['a'][0]:.1f} s to first token, code {'ok' if w2 in out['a'][2] else 'WRONG'} | A alone {f:.1f} s to first token, code {'ok' if want in x else 'WRONG'}", flush=True)
    if w2 not in out["a"][2]: print("      want", w2, "got", repr(out["a"][2][:300]), flush=True)
    if want not in x: print("      alone want", want, "got", repr(x[:300]), flush=True)
