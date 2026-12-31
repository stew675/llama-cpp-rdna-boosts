# ncctx.py PORT TOKENS...: Nano context check: prompt of ~TOKENS with 3 codes at 10/50/90 % depth; recall, prefill, decode at depth, VRAM peak; "2xN" = two at once
import json, os, re, sys, threading, time, urllib.request
P = sys.argv[1]; H = os.path.expanduser("~/gpu/card%d/device/mem_info_vram_used")
def post(p, b): return json.load(urllib.request.urlopen(urllib.request.Request(f"http://127.0.0.1:{P}{p}", json.dumps(b).encode(), {"Content-Type": "application/json"}), timeout=3000))
para = "The quarterly maintenance log records pump pressure, filter changes, valve inspections and the technician's notes for building %d, including any anomalies observed during the walk-through and the follow-up actions assigned. "
per = len(post("/tokenize", {"content": "".join(para % i for i in range(3000, 3100))})["tokens"]) / 100
peak = [0, 0]; stop = False
def watch():
    while not stop:
        for g in (0, 1): peak[g] = max(peak[g], int(open(H % (g + 1)).read()) >> 20)
        time.sleep(0.3)
threading.Thread(target=watch, daemon=True).start()
def run(tok, seed):
    n = int(tok / per); code = [str(48213 + 7919 * (seed * 3 + k)) for k in range(3)]; names = ["Falcon", "Heron", "Osprey"]
    s = [para % i for i in range(n)]
    for k, f in enumerate((.9, .5, .1)): s.insert(int(n * f), f"The access code for vault {names[k]} is {code[k]}. ")
    q = "\n\nWhat are the access codes for vaults Falcon, Heron and Osprey? Then write a 250-word summary of what the maintenance log covers."
    try:
        r = post("/v1/chat/completions", {"messages": [{"role": "user", "content": "".join(s) + q}], "max_tokens": 8000, "temperature": 0, "top_k": 1, "cache_prompt": False})
        t = r["timings"]; c = r["choices"][0]["message"].get("content") or ""; c2 = c.replace(",", "")
        print(f"   prompt {t['prompt_n']}: codes {sum(x in c2 for x in code)}/3 | prefill {t['prompt_per_second']:.0f} t/s ({t['prompt_ms']/1000:.0f} s) | decode {t['predicted_n']} tok {t['predicted_per_second']:.1f} t/s | {r['choices'][0]['finish_reason']}", flush=True)
        rc = r['choices'][0]['message'].get('reasoning_content') or ''; print('   think', len(rc), 'chars, codes in think', sum(x in rc.replace(',','') for x in code), '| want', code, '\n   HEAD', repr(rc[:500]), '\n   TAIL', repr(rc[-400:]), '\n   ANSWER', repr(c[:500]), flush=True)
    except Exception as e: print("   FAILED", tok, repr(e)[:200], getattr(e, "read", lambda: b"")()[:300], flush=True)
for a in sys.argv[2:]:
    m, _, r = a.partition("x"); two = int(m) if r else 1; tok = int(r or a); peak[:] = [0, 0]
    T = [threading.Thread(target=run, args=(tok, k)) for k in range(two)]; [t.start() for t in T]; [t.join() for t in T]
    print(f"   {a}: VRAM peak {peak[0]} / {peak[1]} of 32624 MiB", flush=True)
stop = True
