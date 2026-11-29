#!/usr/bin/env python3
# Default-config (lazy idle slots ON) server text identity arm: a handful of greedy requests over the API,
# hashed, so the same script run against two builds says whether the DEFAULT path moved.  Usage: defaulttext.py PORT
import hashlib, json, sys, urllib.request

port = sys.argv[1]
prompts = [
    "The capital of France is",
    "Explain in one sentence why the sky is blue.",
    "def fibonacci(n):",
    "List three prime numbers greater than 100, comma separated.",
]
n = 0
for rnd in (1, 2):
    for i, p in enumerate(prompts):
        body = json.dumps({"prompt": p, "n_predict": 32, "temperature": 0, "top_k": 1,
                           "cache_prompt": True}).encode()
        r = json.load(urllib.request.urlopen(urllib.request.Request(
            "http://127.0.0.1:%s/completion" % port, data=body,
            headers={"Content-Type": "application/json"}), timeout=600))
        h = hashlib.sha256(r["content"].encode()).hexdigest()[:16]
        print("round %d req %d: sha %s  %r" % (rnd, i, h, r["content"][:48]))
        n += 1
print("requests:", n)
