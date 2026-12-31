# chatfu.py PORT: ~6K-token conversation, then 12 short follow-ups (one sentence each), greedy, cache on.  Prints new tokens and prompt ms per turn (medians over the last 9), one sha
import hashlib, json, statistics as S, sys, urllib.request
P = sys.argv[1]
def chat(m):
    b = {"messages": m, "max_tokens": 700, "temperature": 0, "top_k": 1, "cache_prompt": True}
    r = json.load(urllib.request.urlopen(urllib.request.Request(f"http://127.0.0.1:{P}/v1/chat/completions", json.dumps(b).encode(), {"Content-Type": "application/json"}), timeout=600))
    return r["timings"], (r["choices"][0]["message"].get("content") or "", r["choices"][0]["message"].get("reasoning_content") or "", r["choices"][0]["finish_reason"])
Q = ["Which one is the slowest?", "Why do you think so?", "Name one more.", "Is that common?", "What would you check first?", "Shorter, please."]
rows, txt, fin = [], [], []
for c in range(2):
    m = [{"role": "user", "content": "".join(f"Log {i} (c{c}): service {i%23} restarted worker {i%7} after a health check. " for i in range(300)) + "\nSummarize."}]
    t, (a, rc, fr) = chat(m); txt.append((a, rc)); fin.append(fr)
    for k in range(6):
        m += [{"role": "assistant", "content": a}, {"role": "user", "content": Q[k]}]
        t, (a, rc, fr) = chat(m); txt.append((a, rc)); fin.append(fr); rows.append((t["prompt_n"], round(t["prompt_ms"], 1)))
print("turns", rows); L = rows[3:]
h = lambda x: hashlib.sha256(x.encode()).hexdigest()[:6]
print("median new tokens %d, prompt %.1f ms | answers empty %d of %d, finish %s" % (S.median(x[0] for x in L), S.median(x[1] for x in L), sum(not a for a, _ in txt), len(txt), sorted(set(fin))))
print("per turn text " + " ".join(h(a + "|" + r) for a, r in txt))
