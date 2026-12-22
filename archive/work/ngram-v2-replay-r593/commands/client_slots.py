#!/usr/bin/env python3
"""Slot save and restore under a drafter: one slot (-np 1, --slot-save-path set), greedy, thinking off, 512 tokens.

Usage: client_slots.py PORT ARM OUT.jsonl PROMPT OTHER_PROMPT
Steps: fresh P; repeat P (reuses its own cache: the control); save slot 0; OTHER (overwrites the slot); restore;
P again (must reuse the restored cache and give the control's text); erase; P again (fresh after erase).
One JSON line per step, with the text hash, cache_n (prompt tokens taken from the cache) and the draft counts.
"""
import hashlib, json, sys, time, urllib.request

port, arm, out, p_path, q_path = sys.argv[1:6]
P, Q = open(p_path).read(), open(q_path).read()

def post(path, body, timeout=900):
    req = urllib.request.Request(f"http://127.0.0.1:{port}{path}", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    return json.load(urllib.request.urlopen(req, timeout=timeout))

def chat(content):
    r = post("/v1/chat/completions", {
        "messages": [{"role": "user", "content": content}], "temperature": 0, "top_k": 1, "max_tokens": 512,
        "seed": 1, "chat_template_kwargs": {"enable_thinking": False}, "cache_prompt": True, "id_slot": 0})
    text = r["choices"][0]["message"].get("content") or ""; t = r.get("timings", {})
    return {"text_sha": hashlib.sha256(text.encode()).hexdigest()[:12], "n_prompt": t.get("prompt_n"),
            "cache_n": t.get("cache_n"), "n_gen": t.get("predicted_n"), "tg_tps": round(t.get("predicted_per_second", 0), 2),
            "draft_n": t.get("draft_n"), "draft_acc": t.get("draft_n_accepted")}

fname = f"{arm}.bin"
with open(out, "a") as fo:
    def rec(step, d):
        d = {"arm": arm, "step": step, **d}; fo.write(json.dumps(d) + "\n"); fo.flush(); print(json.dumps(d), flush=True)
    rec("fresh", chat(P))
    rec("repeat", chat(P))
    s = post("/slots/0?action=save", {"filename": fname}); rec("save", {"n_saved": s.get("n_saved"), "bytes": s.get("n_written")})
    rec("other", chat(Q))
    r = post("/slots/0?action=restore", {"filename": fname}); rec("restore", {"n_restored": r.get("n_restored"), "bytes": r.get("n_read")})
    rec("after-restore", chat(P))
    e = post("/slots/0?action=erase", {}); rec("erase", {"n_erased": e.get("n_erased")})
    rec("after-erase", chat(P))
