import json, re, subprocess, sys
idx = json.load(open("/tmp/blockidx.json"))
blk = sys.argv[1]
out = subprocess.run(["git","status","--porcelain"], capture_output=True, text=True).stdout
conf = [l[3:] for l in out.splitlines() if l[:2] in ("UU","AA","DU","UD","AU","UA")]
single, multi = [], []
for f in conf:
    own = idx.get(f)
    (single if own == [blk] else multi).append((f, own))
for f, own in single:
    subprocess.run(["git","checkout","0407e1800","--",f], check=True)
    subprocess.run(["git","add",f], check=True)
    print("TAKE-T   ", f)
for f, own in multi:
    print("HAND     ", f, "blocks:", ",".join(own or ["?"]))
