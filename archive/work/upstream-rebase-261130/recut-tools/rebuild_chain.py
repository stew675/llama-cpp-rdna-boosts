#!/usr/bin/env python3
"""Rebuild the 19-block chain on the new base, commit by commit, from the oracle's per-layer states.

THE METHOD (r400, supersedes the line-subtraction rebuild)
---------------------------------------------------------
The r385 chain is the authoritative per-layer partition (one coherent layer per commit: it was written by
hand, and `check-block-closure.py` reads 0 on it), so each delivery line of the new tree INHERITS the block
that introduced its counterpart in the old tree.  Ownership is computed by a forward walk over the old
chain's per-block file states (an introducer map, not `git blame`, which answers "who touched it last" -- a
MOVE in block 0014 would otherwise read as 0014 "introducing" a function block 0001 defines).

This is a line-FILTER of the oracle's own text, never a text rewrite: every state is a subsequence of the
final tree, so a re-cut cannot lose a definition (the trap `TRAPS.md` T-2 records for `git merge-file`, which
was tried here first and did drop them).  A delivery line whose text the port changed matches nothing in the
old tree and is placed by the SYMBOL it defines, then by the carry-only rule, then by its nearest neighbour.

"""
import difflib, glob, os, re, subprocess, sys
from collections import Counter

REPO = os.path.expanduser("~/llama-cpp-rdna-boosts")
BASE = sys.argv[1] if len(sys.argv) > 1 else "81a22ceb7"
ORACLE = subprocess.run(["git","rev-parse", sys.argv[2] if len(sys.argv) > 2 else "rebase-261130/carry^{tree}"],
                        capture_output=True, text=True, check=True).stdout.strip()
# The r385 REFERENCE set: the committed `patches/` of release v18-d35dc4d9e-r385, exported once from the old
# chain (its 19 commits still exist in ~/llama.cpp).  The delivery's own patches/ is an OUTPUT of this script
# -- reading it back would feed the previous re-cut's partition in as if it were history.
R385_PATCHES = os.path.expanduser("~/.cache/rdna-boosts/recut/r385-patches")

_FA_INST = "ggml/src/ggml-cuda/template-instances/"

# ---- the owner table (D114, HANDOFF-r400.md 2.1) ------------------------------------------------------
OWNER = {
    "ggml/src/ggml-cuda/common.cuh":       "0001",
    "ggml/src/ggml-cuda/mmq-few.cu":       "0007",
    "ggml/src/ggml-musa/CMakeLists.txt":   "0004",
    "scripts/hip/gcn-cdna-metrics.py":     "0004",
    "src/llama-model.cpp":                 "0012",
    # the D108 refresh's helper (`static inline bool llm_split_mode_is_tensor_like`): block 0012's
    # `llama-model.cpp` gate calls it, so 0012 has to introduce it too -- a use at 0012 of a definition
    # added by the TEMPORARY block 0300 is a closure inversion, and D114's rule is "the block that owns the
    # file", which for the definition is `llama-impl.h`.
    "src/llama-impl.h":                    "0012",
}
# A delivery line cannot precede the layer that DEFINES the symbol it names.  The walk places every line
# mechanically, but two lines with identical text are one thing difflib cannot tell apart: `fattn.cu` calls
# `ggml_cuda_fattn_band_wmma_applies(cc, dst)` twice (lines 414 and 426), the old tree carried the call once,
# and the second copy matched a block-0000-owned line.  This table is the explicit decision for that class --
# it can only move a line LATER, so it can never introduce a new inversion.
FLOOR = {
    "ggml_cuda_fattn_band_wmma_applies": "0004",
}

DELETE = {
    "ggml/src/ggml-cuda/fusion.cu":  "0011",   # T-45: block 0011 is the ONE dispatcher
    "ggml/src/ggml-cuda/fusion.cuh": "0011",
}
# The r385 generator's per-(head) tile instances: the base has them, the oracle and every patch do not (the
# typed `fattn-tile-instance-{type_K}-{type_V}-dkq..` set replaced them).  Stale output; the replacement set
# is block 0004's layer, so the retirement lands there too.
for _q, _v in ((40,40), (64,64), (72,72), (80,80), (96,96), (112,112), (128,128),
               (192,128), (256,256), (320,256), (512,512), (576,512)):
    DELETE[f"{_FA_INST}fattn-tile-instance-f16-f16-dkq{_q}-dv{_v}.cu"] = "0004"

patches = sorted(glob.glob(f"{R385_PATCHES}/0*.patch"))
blocks = []
for _p in patches:
    _m = re.search(r"rdna-boosts: block (\d{4}):", open(_p, errors="replace").read(4000))
    if not _m:
        sys.exit(f"cannot read the block number from {_p}")
    blocks.append(_m.group(1))
if len(blocks) != 19:
    sys.exit(f"the r385 reference set must be 19 patches (found {len(blocks)} in {R385_PATCHES})")
IDX = {b: i for i, b in enumerate(blocks)}

def run(*a, **kw):
    return subprocess.run(a, check=True, capture_output=True, text=True, **kw).stdout

def oracle_has(f):
    return subprocess.run(["git","cat-file","-e",f"{ORACLE}:{f}"], capture_output=True).returncode == 0

def base_has(f):
    return subprocess.run(["git","cat-file","-e",f"{BASE}:{f}"], capture_output=True).returncode == 0

def blob_lines(rev, f):
    txt = subprocess.run(["git","show",f"{rev}:{f}"], capture_output=True, text=True).stdout
    ends_nl = txt.endswith("\n")
    lines = txt.split("\n")
    if ends_nl: lines.pop()
    return lines, ends_nl

# per-block file set, added/removed lines and deleted files (from the r385 REFERENCE set)
info = {}
PATCH_OF = {}
for p, b in zip(patches, blocks):
    PATCH_OF[b] = p
    files, adds, dels, deleted = {}, {}, {}, set()
    cur = None
    for line in open(p, errors="replace"):
        if line.startswith("diff --git "):
            cur = line.split(" b/")[-1].strip(); files.setdefault(cur, True); continue
        if line.startswith("+++ b/"):
            cur = line[6:].strip(); files.setdefault(cur, True); continue
        if line.startswith("deleted file mode"): deleted.add(cur); continue
        if line.startswith(("index ","--- ","@@","new file mode","similarity index","rename ")): continue
        if cur and line.startswith("+"): adds.setdefault(cur, []).append(line[1:].rstrip("\n"))
        elif cur and line.startswith("-"): dels.setdefault(cur, []).append(line[1:].rstrip("\n"))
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

_AUTOJUNK_LIMIT = 2000
def _matcher(a, b):
    """difflib with its junk heuristic above a size limit: `autojunk=False` is quadratic-with-no-pruning on
    C/C++ source (the most frequent 'lines' are `}`, `{`, blank and `#endif`), which is the whole cost here."""
    return difflib.SequenceMatcher(None, a, b, autojunk=min(len(a), len(b)) > _AUTOJUNK_LIMIT)

# ---- the old chain -----------------------------------------------------------------------------------
OLD = {}
if os.path.exists("/tmp/oldchain.txt"):
    for _l in open("/tmp/oldchain.txt"):
        _sha, _blk = _l.split()[0], _l.split()[-1]
        _full = subprocess.run(["git","rev-parse","--verify",_sha+"^{commit}"], capture_output=True, text=True)
        if _full.returncode == 0:
            OLD[_blk] = _full.stdout.strip()
if len(OLD) != 19:
    sys.exit(f"need the r385 chain's 19 commits (found {len(OLD)}); see /tmp/oldchain.txt")
OLD_TIP = OLD[blocks[-1]]

_old_tree = set(run("git","ls-tree","-r","--name-only",OLD_TIP).splitlines())
def old_has(f):
    return f in _old_tree

_oracle_cache = {}
_oracle_lines_cache = {}
def oracle_lines(f):
    if f not in _oracle_lines_cache:
        ls = oracle_text(f).split("\n")
        if ls and ls[-1] == "": ls.pop()
        _oracle_lines_cache[f] = ls
    return _oracle_lines_cache[f]

def oracle_text(f):
    if f not in _oracle_cache:
        _oracle_cache[f] = subprocess.run(["git","show",f"{ORACLE}:{f}"], capture_output=True, text=True).stdout
    return _oracle_cache[f]

_old_lines_cache = {}
def _old_lines(b, f):
    txt = old_state(b, f)
    if txt is None: return None
    ls = txt.split("\n")
    if ls and ls[-1] == "": ls.pop()
    return ls

_state_cache = {}
def old_state(b, f):
    """the lines of f at old-chain block b as text, or None when the file does not exist there."""
    k = (b, f)
    if k not in _state_cache:
        r = subprocess.run(["git","show",f"{OLD[b]}:{f}"], capture_output=True, text=True)
        _state_cache[k] = r.stdout if r.returncode == 0 else None
    return _state_cache[k]

_alladds = {}
for b in info:
    for f, ls in info[b]["adds"].items():
        _alladds.setdefault(f, []).extend(ls)

def carry_only(f):
    """lines of oracle(f) that neither the base nor any r385 patch produces (a merge resolution wrote them)."""
    o = oracle_text(f).split("\n")
    if o and o[-1] == "": o.pop()
    c = Counter(o)
    if base_has(f):
        c -= Counter(blob_lines(BASE, f)[0])
    c -= Counter(_alladds.get(f, []))
    out = []
    for line, n in c.items():
        if n > 0: out.extend([line] * n)
    return out

# ---- carry-only content: WHICH block owns it ---------------------------------------------------------
# A line the r385 patches never carried has no layer, and the merge base cannot see it, so it would land in
# the first block that touches its file ("first toucher").  Each such line is placed by the block that
# introduces the SYMBOL it mentions (a definition-shaped `+` line in the r385 reference set), taking the
# LATEST such block -- a use must not precede its definition.  A line that mentions no known symbol inherits
# the nearest placed line in the file, then the file's OWNER row.
_DEF_RE = re.compile(r"^(?:static\s+|inline\s+|constexpr\s+|extern\s+)*"
                     r"(?:void|bool|int|float|double|char|size_t|int8_t|int16_t|int32_t|int64_t|"
                     r"uint8_t|uint16_t|uint32_t|uint64_t|struct\s+\w+|enum\s+\w+|class\s+\w+|"
                     r"union\s+\w+|[A-Za-z_]\w*_t|[A-Za-z_]\w*(?:<[^>]*>)?)\s+[*&]*\s*([A-Za-z_]\w*)\s*[(=;\[]")
_INTRO = {}
def _index_definitions():
    for b in blocks:
        for f, adds in info[b]["adds"].items():
            for line in adds:
                t = line.strip()
                if not t or t.startswith(("//", "/*", "*")): continue
                names = []
                m = re.match(r"#define\s+([A-Za-z_]\w*)", t)
                if m: names.append(m.group(1))
                else:
                    m = _DEF_RE.match(t)
                    if m: names.append(m.group(1))
                    m = re.match(r"(?:struct|class|enum|union)\s+([A-Za-z_]\w*)\s*\{?", t)
                    if m: names.append(m.group(1))
                for n in names:
                    if n not in _INTRO:      # FIRST introducer; the per-line rule below takes the latest
                        _INTRO[n] = b
_index_definitions()

def _ids(line):
    return [t for t in re.findall(r"[A-Za-z_]\w*", line) if len(t) >= 4]

_carry_cache = {}
_SYMDEF = {}          # a carry-only DEFINITION's owner, globally (a use may be in another file)
def _file_layers(f):
    """(earliest, latest) r385 layer that touches f; the file's own layer band."""
    t = [b for b in blocks if f in info[b]["files"]]
    if not t: return blocks[0], blocks[0]
    return min(t, key=lambda b: IDX[b]), max(t, key=lambda b: IDX[b])

def carry_owners(f):
    """(mask, owners): per oracle line, is it content no r385 patch carries, and which block owns it.

    A carry-only DEFINITION takes its file's earliest layer (a definition before its uses is harmless; after
    them it is the inversion this checker reports), and every carry-only USE of that symbol takes at least
    the definition's block -- `max` over the r385 introducers it names and the definitions it names.  That
    keeps a use from preceding what it calls, which is the whole failure mode of "first toucher".
    """
    if f in _carry_cache:
        return _carry_cache[f]
    o = oracle_lines(f)
    budget = Counter(carry_only(f))
    mask = [False] * len(o)
    idxs = []
    for i, line in enumerate(o):
        if budget.get(line, 0) > 0:
            budget[line] -= 1
            mask[i] = True
            idxs.append(i)
    earliest, latest = _file_layers(f)
    own = [None] * len(o)
    for i in idxs:                                   # definitions first (a use may precede its definition)
        for n in def_names(o[i]):
            owner = OWNER.get(f) or _SYMDEF.get(n) or earliest
            _SYMDEF.setdefault(n, owner)
            own[i] = owner
            break
    for i in idxs:
        if own[i] is not None: continue
        cands = [_INTRO[n] for n in _ids(o[i]) if n in _INTRO]
        cands += [_SYMDEF[n] for n in _ids(o[i]) if n in _SYMDEF]
        if cands:
            own[i] = max(cands, key=lambda b: IDX[b])
        else:
            own[i] = OWNER.get(f) or latest
    _carry_cache[f] = (mask, own)
    return _carry_cache[f]

# ---- introducer attribution along the old chain ------------------------------------------------------
# `git blame` answers "who touched this line LAST", and the r385 partition wants "who INTRODUCED it": block
# 0014 MOVES a function block 0001 introduced, blame then says 0014, and a block-0001 commit that no longer
# introduces the definition reads as a closure inversion.  The forward walk below keeps the introducer: a line
# that survives a block unchanged keeps its owner, and a line an edit re-inserts with the SAME text inherits
# its nearest previous occurrence's owner (move-aware).
# The old chain was cut against this base: its content there is UPSTREAM text, owned by no delivery block.
# Seeding the walk with it is what keeps `src/llama-context.cpp`'s untouched body out of block 0000.
OLD_BASE = "d35dc4d9e"

_owner_cache = {}
def old_owner_map(f):
    """(old_tip lines, introducer block per line; None = upstream text, present from the base)."""
    if f in _owner_cache:
        return _owner_cache[f]
    _b = subprocess.run(["git","show",f"{OLD_BASE}:{f}"], capture_output=True, text=True)
    if _b.returncode == 0:
        prev = _b.stdout.split("\n")
        if prev and prev[-1] == "": prev.pop()
        own = [None] * len(prev)
    else:
        prev, own = None, []
    for b in blocks:
        cur = _old_lines(b, f)
        if cur is None:
            prev, own = None, []
            continue
        if prev is None:
            own = [b] * len(cur)
        else:
            new = [None] * len(cur)
            for _m in _matcher(prev, cur).get_matching_blocks():
                a, b_, size = _m[0], _m[1], _m[2]
                for k in range(size):
                    new[b_ + k] = own[a + k]
            pos = {}
            for i, t in enumerate(prev):
                pos.setdefault(t, []).append(i)
            for i in range(len(cur)):
                if new[i] is None:
                    cands = pos.get(cur[i])
                    new[i] = own[min(cands, key=lambda j: abs(j - i))] if cands else b
            own = new
        prev = cur
    _owner_cache[f] = (prev, own)
    return _owner_cache[f]

def def_names(line):
    """the symbol a definition-shaped line introduces, if any."""
    t = line.strip()
    if not t or t.startswith(("//", "/*", "*", "#include", "#endif", "#else")): return []
    m = re.match(r"#define\s+([A-Za-z_]\w*)", t)
    if m: return [m.group(1)]
    out = []
    m = _DEF_RE.match(t)
    if m: out.append(m.group(1))
    m = re.match(r"(?:struct|class|enum|union)\s+([A-Za-z_]\w*)\s*\{?$", t)
    if m: out.append(m.group(1))
    return out

_def_cache = {}
def old_def_owner(f):
    """symbol -> the block that introduced its DEFINITION in the old chain (for rewritten definitions)."""
    if f in _def_cache:
        return _def_cache[f]
    ot, own = old_owner_map(f)
    out = {}
    for i, line in enumerate(ot or []):
        for n in def_names(line):
            out.setdefault(n, own[i])
    _def_cache[f] = out
    return out

_own_cache = {}
def owners_of(f):
    """the owning block of every oracle line of f (None = upstream/base text, present from the base)."""
    if f in _own_cache:
        return _own_cache[f]
    O = oracle_lines(f)
    ot, ol = old_owner_map(f)
    if ot is None or len(ot) != len(ol):
        _own_cache[f] = None
        return None
    own = [None] * len(O)
    for _m in _matcher(O, ot).get_matching_blocks():
        a, b_, size = _m[0], _m[1], _m[2]
        for k in range(size):
            own[a + k] = ol[b_ + k]
    # a line that matches nothing in the old tree -- upstream rewrote the region, or the port changed the
    # line's text -- is placed by the SYMBOL it defines (the old chain knows who introduced that symbol),
    # then by the carry-only rule, then by its nearest placed neighbour.
    dfo = old_def_owner(f)
    mask, co = carry_owners(f)
    for i, line in enumerate(O):
        names = def_names(line)
        if own[i] is None:
            for n in names:
                if n in dfo:
                    own[i] = dfo[n]; break
        if mask[i] and co[i] is not None:
            own[i] = co[i]
    base_lines = blob_lines(BASE, f)[0] if base_has(f) else []
    dnew = [False] * len(O)
    for tag, _i1, _i2, j1, j2 in _matcher(base_lines, O).get_opcodes():
        if tag in ("insert", "replace"):
            for j in range(j1, j2): dnew[j] = True
    placed = [i for i, o in enumerate(own) if o is not None]
    for i in range(len(O)):
        if own[i] is None and dnew[i] and placed:
            own[i] = own[min(placed, key=lambda j: abs(j - i))]
    for i, line in enumerate(O):
        if own[i] is None: continue
        need = [b for n, b in FLOOR.items() if n in line and IDX[b] > IDX[own[i]]]
        if need:
            own[i] = max(need, key=lambda b: IDX[b])
    _own_cache[f] = own
    return own

# ---- files with no r385 counterpart: the FA instance TUs ---------------------------------------------
# Present in the carry tree, absent from the base and from every r385 patch, and `generate_cu_files.py` run
# in the carry tree reproduces them exactly -- they are the current code's intended set (the r385 patch set
# predates the per-pair type set).  They are block 0004's layer (the FA family owns tile/mma/band instances).
_known = set()
for _b in info:
    _known.update(info[_b]["files"])
NEWFILE = {}
for _f in run("git","ls-tree","-r","--name-only",ORACLE).splitlines():
    if _f in _known or _f in DELETE or old_has(_f): continue
    if base_has(_f): continue
    if _f.startswith(_FA_INST):
        NEWFILE[_f] = "0004"
print(f"instance TUs assigned to block 0004: {sum(1 for f, b in NEWFILE.items() if b == '0004')}")
for _f, _b in OWNER.items():
    NEWFILE.setdefault(_f, _b) if not old_has(_f) else None

# ---- the state of a file after block b ---------------------------------------------------------------
def state_of(f, b):
    idx = IDX[b]
    if not oracle_has(f):
        return None                                # retired: absent from the oracle, deleted at its layer
    own = owners_of(f)
    if own is None:
        # no counterpart in the old chain at all: the whole file is one layer's (the instance TUs)
        return oracle_text(f) if IDX[NEWFILE.get(f, "0000")] <= idx else None
    O = oracle_lines(f)
    keep = [i for i, o in enumerate(own) if o is None or IDX[o] <= idx]
    if not keep:
        return None
    txt = [O[i] for i in keep]
    ends_nl = oracle_text(f).endswith("\n")
    return "\n".join(txt) + ("\n" if ends_nl else "")

for _f, _b in DELETE.items():
    if not base_has(_f):
        sys.exit(f"DELETE row for a file the base does not have: {_f}")
    if oracle_has(_f):
        sys.exit(f"DELETE row for a file the oracle still has: {_f}")

# ---- the candidate file set: every file any block's commit can change ---------------------------------
cand = set()
for _b in info:
    cand.update(info[_b]["files"])
cand.update(OWNER)
cand.update(NEWFILE)
cand.update(DELETE)
cand = sorted(cand)
print(f"candidate files: {len(cand)}")

_exp = os.environ.get("EXPLAIN")     # EXPLAIN=<file>:<symbol> -- print the ownership of every line naming it
if _exp:
    _f, _sym = _exp.rsplit(":", 1)
    _own = owners_of(_f)
    _mask, _co = carry_owners(_f)
    for _i, _l in enumerate(oracle_lines(_f)):
        if _sym in _l:
            print(f"line {_i+1:6d} own={_own[_i] if _own else None} carry={_mask[_i]} :: {_l.strip()[:100]}")
    sys.exit(0)

for _f in cand:                       # index every carry-only definition before any state is built
    if oracle_has(_f) and old_has(_f):
        carry_owners(_f)

run("git","checkout","-B","rebase-261130/recut",BASE)
for i, b in enumerate(blocks):
    deleted_here = []
    for f in cand:
        if f in DELETE:
            if DELETE[f] == b and os.path.exists(f):
                subprocess.run(["git","rm","-q","-f","--ignore-unmatch",f], check=True); deleted_here.append(f)
            continue
        if not oracle_has(f):
            # retired by an r385 patch: present (as the base has it) until that layer, gone after it
            deleter = next((D for D in blocks if f in info[D]["deleted"]), None)
            if deleter and i >= IDX[deleter] and os.path.exists(f):
                subprocess.run(["git","rm","-q","-f","--ignore-unmatch",f], check=False); deleted_here.append(f)
            continue
        txt = state_of(f, b)
        if txt is None:
            continue                               # created by a later layer
        open(f, "w").write(txt)
    subprocess.run(["git","add","-A"], check=True)
    if subprocess.run(["git","diff","--cached","--quiet"]).returncode == 0:
        sys.exit(f"block {b} changes nothing -- the reconstruction lost this layer")
    author, date, msg = parse_msg(PATCH_OF[b])
    args = ["git","commit","-q","--author",author,"-F","-"]
    if date: args[3:3] = ["--date", date]
    subprocess.run(args, input=msg, text=True, check=True)
    print(f"{b}: {run('git','rev-parse','--short','HEAD').strip()} tree {run('git','rev-parse','--short','HEAD^{tree}').strip()}"
          + (f"  [rm {len(deleted_here)}]" if deleted_here else ""), flush=True)

final = run("git","rev-parse","HEAD^{tree}").strip()
print(f"oracle {ORACLE[:9]}  final tree {final}")
print("TREE ORACLE: " + ("MATCH" if ORACLE.startswith(final) else "*** MISMATCH ***"))
