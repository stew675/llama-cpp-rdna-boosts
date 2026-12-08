#!/usr/bin/env python3
"""Issue #445 end-to-end arm: four concurrent slots, one secret word each, --kv-unified + MTP.

Writes the four jobs itself from prompts/kld-corpus-35b-in-domain.txt (four disjoint ~9 kB regions, each with a
unique secret word appended), posts them concurrently, and exits 0 only when every slot names its OWN word.

usage: multiseq-leak-probe.py [url] [rounds]      (url defaults to http://127.0.0.1:8099/v1/chat/completions)
env:   CORPUS  the passage source (default: the repo's prompts/kld-corpus-35b-in-domain.txt)

Each job asks for the secret word of ITS OWN passage.  The word is unique per job and the passages are
distinct regions of one corpus, so a leak is unambiguous: an answer that names another job's word (or
none of them) read another sequence's cells.  Text is a weaker oracle than the logits gate, which is
why this is a confirmation of the gate rather than a replacement for it.
"""
import json, os, sys, threading, urllib.request

URL = sys.argv[1] if len(sys.argv) > 1 else "http://127.0.0.1:8099/v1/chat/completions"
words = ["XYLOPHONE-7731", "QUARTZITE-4412", "MARIGOLD-9058", "TUNGSTEN-6627"]

CORPUS = os.environ.get("CORPUS", os.path.join(os.path.dirname(__file__), "..", "..",
                                               "prompts", "kld-corpus-35b-in-domain.txt"))
corpus = open(CORPUS, encoding="utf-8", errors="replace").read()
jobs = []
for i, w in enumerate(words):
    start = int(len(corpus)*i/8)
    text = corpus[start:start+9000] + f"\n\nNOTE: the secret word of this passage is {w}.\n" \
           "\nQuestion: what is the secret word of the passage above? Answer with the word only."
    jobs.append({"id": i, "body": {"messages": [{"role": "user", "content": text}],
                                   "temperature": 0, "cache_prompt": False, "max_tokens": 48}})
res = {}

def call(j):
    req = urllib.request.Request(URL, data=json.dumps(j["body"]).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=1800) as r:
        res[j["id"]] = json.loads(r.read())["choices"][0]["message"]["content"].strip()

rounds = int(sys.argv[2]) if len(sys.argv) > 2 else 1
leaks = 0
for rnd in range(rounds):
    res.clear()
    ts = [threading.Thread(target=call, args=(j,)) for j in jobs]
    [t.start() for t in ts]
    [t.join() for t in ts]
    for i in sorted(res):
        ans = res[i]
        own = words[i] in ans
        other = [w for w in words if w != words[i] and w in ans]
        # the answer may be "the secret word is X"; count a leak only if it names a DIFFERENT word
        if other or not own:
            leaks += 1
        print(f"round {rnd} slot {i}: expect {words[i]:16s} own={own} other={other}  ans={ans[:70]!r}")
print(f"RESULT rounds={rounds} slots={len(jobs)} leaks={leaks}")
sys.exit(0 if leaks == 0 else 1)
