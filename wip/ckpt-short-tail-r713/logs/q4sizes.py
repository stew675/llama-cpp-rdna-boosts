#!/usr/bin/env python3
# q4sizes.py PORT MARKFILE: fresh raw /completion prompts of increasing size (cache_prompt false, n_predict 1), 3 each;
# prints prompt_n / prompt_ms per request and appends "MARK sNNN_k <epoch>" / "MARK end" lines to MARKFILE.
import json, sys, time, urllib.request
port, mf = int(sys.argv[1]), sys.argv[2]
word = "alpha bravo charlie delta echo foxtrot golf hotel india juliet kilo lima mike november oscar papa ".split()
def mark(tag):
    with open(mf, "a") as f: f.write("MARK %s %.6f\n" % (tag, time.time()))
for n in (4, 16, 17, 24, 64, 128, 370, 1024):
    for k in range(3):
        text = " ".join(word[(i * 7 + k * 3 + n) % len(word)] for i in range(n))
        mark("s%04d_%d" % (n, k))
        b = {"prompt": text, "n_predict": 1, "cache_prompt": False, "temperature": 0}
        r = json.load(urllib.request.urlopen(urllib.request.Request("http://127.0.0.1:%d/completion" % port,
            data=json.dumps(b).encode(), headers={"Content-Type": "application/json"}), timeout=600))
        tm = r["timings"]
        print("size %4d try %d: prompt_n %5d prompt_ms %8.2f (%.3f ms/tok)" % (n, k, tm["prompt_n"], tm["prompt_ms"], tm["prompt_ms"] / max(1, tm["prompt_n"])))
mark("end")
