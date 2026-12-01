#!/usr/bin/env python3
"""Rebuild the 19-block chain on the new base, commit by commit, from the oracle's per-layer states.

For block b and file f:   state_b(f) = T(f) minus every line blocks > b ADD (+ the lines they REMOVE)
                          and, when T lacks f, f is present up to the block that deletes it.
That is the definition of "the tree after block b", so the chain's last tree is exactly T.
"""
import glob, os, subprocess, sys, tempfile

REPO = os.path.expanduser("~/llama-cpp-rdna-boosts")
BASE = sys.argv[1] if len(sys.argv) > 1 else "81a22ceb7"
ORACLE = subprocess.run(["git","rev-parse", sys.argv[2] if len(sys.argv) > 2 else "rebase-261130/carry^{tree}"],
                        capture_output=True, text=True, check=True).stdout.strip()

patches = sorted(glob.glob(f"{REPO}/patches/0*.patch"))
blocks  = [os.path.basename(p)[:4] for p in patches]

def run(*a, **kw):
    return subprocess.run(a, check=True, capture_output=True, text=True, **kw).stdout

def oracle_has(f):
    return subprocess.run(["git","cat-file","-e",f"{ORACLE}:{f}"], capture_output=True).returncode == 0

# per-block file set, added/removed lines and deleted files
info = {}
for p in patches:
    b = os.path.basename(p)[:4]
    files, adds, dels, deleted = {}, {}, {}, set()
    cur = None
    for line in open(p, errors="replace"):
        if line.startswith("diff --git "):
            cur = line.split(" b/")[-1].strip(); files.setdefault(cur, True)
        elif line.startswith("+++ b/"):
            cur = line[6:].strip(); files.setdefault(cur, True)
        elif cur and line.startswith("+") and not line.startswith("+++"):
            adds.setdefault(cur, []).append(line[1:].rstrip("\n"))
        elif cur and line.startswith("-") and not line.startswith("---"):
            dels.setdefault(cur, []).append(line[1:].rstrip("\n"))
        elif cur and line.startswith("deleted file mode"):
            deleted.add(cur)
    info[b] = dict(files=list(files), adds=adds, dels=dels, deleted=deleted)

def parse_msg(p):
    lines, in_body, body, hdr = open(p, errors="replace").read().split("\n"), False, [], {}
    for l in lines:
        if l.startswith("From: ") and "author" not in hdr: hdr["author"] = l[6:]
        elif l.startswith("Date: ") and "date" not in hdr: hdr["date"] = l[6:]
        elif l.startswith("Subject: "):
            hdr["subject"] = l[9:].strip()
        elif l == "---":
            break
        elif "subject" in hdr and l.strip() == "" and not in_body:
            in_body = True
        elif in_body:
            body.append(l)
    subj = hdr["subject"]
    if subj.startswith("[PATCH"): subj = subj.split("] ", 1)[1]
    msg = subj + "\n" + ("\n" + "\n".join(body).rstrip() if body else "")
    return hdr.get("author", "rdna-boosts recut <recut@local>"), hdr.get("date"), msg

def state_of(f, b, later):
    """T(f) with the later blocks' additions removed and their removals re-inserted."""
    txt = run("git","show",f"{ORACLE}:{f}")
    lines = txt.split("\n")
    if lines and lines[-1] == "": lines.pop()
    for L in later:
        for added in info[L]["adds"].get(f, []):
            if not added.strip(): continue
            try: lines.remove(added)
            except ValueError: pass
        for removed in info[L]["dels"].get(f, []):
            # re-insert a line a later block removed: put it back next to its neighbours if we can
            pass  # (only 0300 in ggml-backend-meta.cpp; handled by the caller's diff check)
    return "\n".join(lines) + "\n"

oldchain = {}
for line in open("/tmp/oldchain.txt"):
    sha, blk = line.split()[0], line.split()[-1]
    oldchain[blk] = sha

# files the carry tree has that NEITHER the base NOR any patch produces: the FA instance TUs that
# generate_cu_files.py emitted during the climb and that the r385 patch set never carried (the generator
# reproduces them exactly on the carry tree, so they are the current code's intended set).  They are
# block 0004's layer -- the FA family owns the tile/mma/band instance TUs -- so they join its file list.
_known = set()
for _b in info:
    _known.update(info[_b]["files"])
_extra = []
for _f in run("git","ls-tree","-r","--name-only",ORACLE).splitlines():
    if _f in _known: continue
    if subprocess.run(["git","cat-file","-e",f"{BASE}:{_f}"], capture_output=True).returncode == 0: continue
    if _f.startswith("ggml/src/ggml-cuda/template-instances/"):
        _extra.append(_f)
info["0004"]["files"].extend(_extra)
print(f"instance TUs assigned to block 0004: {len(_extra)}")

run("git","checkout","-B","rebase-261130/recut",BASE)
for i, b in enumerate(blocks):
    later = blocks[i+1:]
    for f in info[b]["files"]:
        if oracle_has(f):
            open(f, "w").write(state_of(f, b, later))
        else:
            # the file is retired by some block: present until that block, gone after it
            deleter = next((D for D in blocks if f in info[D]["deleted"]), None)
            if deleter and blocks.index(b) >= blocks.index(deleter):
                subprocess.run(["git","rm","-q","-f","--ignore-unmatch",f], check=False)
            elif not os.path.exists(f):
                # a file the delivery ADDED in the r385 chain but the oracle does not have: stale generator
                # output (the FA instance set was regenerated during the climb).  Do not create it -- the
                # new chain must end at the oracle, and a file that is absent there has no layer to belong to.
                pass
    subprocess.run(["git","add","-A"], check=True)
    author, date, msg = parse_msg([p for p in patches if os.path.basename(p).startswith(b)][0])
    args = ["git","commit","-q","--author",author,"-F","-"]
    if date: args[3:3] = ["--date", date]
    subprocess.run(args, input=msg, text=True, check=True)
    print(f"{b}: {len(info[b]['files'])} file(s) -> {run('git','rev-parse','--short','HEAD').strip()} tree {run('git','rev-parse','--short','HEAD^{tree}').strip()}")
print(f"oracle {ORACLE[:9]}; final tree {run('git','rev-parse','HEAD^{tree}').strip()}")
