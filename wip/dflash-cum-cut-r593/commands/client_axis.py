# client_axis.py PORT ARM OUT.jsonl N PROMPT_DIR: stew's four-axis protocol on one server (benchmarks/mtp-adaptive-methodology.md):
# reasoning (thinking on), prose, code, recall (thinking off); greedy, N generated tokens; text hash, t/s, drafts
import json, sys, hashlib, urllib.request, time
port, arm, out, n, pdir = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4]), sys.argv[5]
AX = [("reasoning", "reasoning.txt", True), ("prose", "prose-rdna-boosts.txt", False), ("code", "code-python.txt", False), ("recall", "recall.txt", False)]
for axis, f, think in AX:
    body = {"messages": [{"role": "user", "content": open(f"{pdir}/{f}").read()}], "max_tokens": n, "temperature": 0, "top_k": 1,
            "seed": 42, "cache_prompt": False, "chat_template_kwargs": {"enable_thinking": think}}
    req = urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions", data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    t0 = time.time(); r = json.load(urllib.request.urlopen(req, timeout=3600))
    m = r["choices"][0]["message"]; txt = (m.get("reasoning_content") or "") + "\n---\n" + (m.get("content") or ""); tm = r.get("timings", {})
    rec = {"arm": arm, "axis": axis, "n": n, "n_gen": tm.get("predicted_n"), "chars": len(txt), "sha": hashlib.sha256(txt.encode()).hexdigest()[:12],
           "tg_tps": round(tm.get("predicted_per_second", 0), 2), "draft_n": tm.get("draft_n"), "draft_acc": tm.get("draft_n_accepted"), "wall_s": round(time.time() - t0, 1)}
    print(json.dumps(rec)); open(out, "a").write(json.dumps(rec) + "\n")
