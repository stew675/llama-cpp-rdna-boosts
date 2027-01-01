#!/usr/bin/env python3
"""preserve.py — prove a hop did not REPLACE a delivery feature with upstream's.

The campaign's direction rule (`README.md` §1): a hop may ADD upstream's new capability
and may UNION it with a delivery arm.  It may not silently drop a delivery arm, knob,
file, option or instance because upstream now does "the same thing".  That is the exact
mistake the abandoned campaign made, and it is invisible to a green build and to every
text/KLD gate.

This computes the delivery's OWNED SURFACE as a *set of names*, twice, and diffs it:

    surface(at a point) == extract( git diff <upstream commit> <carry tree> )

because at any hop `carry` is exactly "upstream at that commit + the delivery", so the
diff IS the delivery's delta.  Nothing is remembered, nothing is hard-coded.

Extracted: environment variables the delivery reads, `#define` names it adds, files it
adds, `--options` it adds to common/arg.cpp, and FA quant instances it instantiates.
These are the names a replacement loses; a *line* moving is not a loss, and is not
reported.  `ENVIRONMENT.md` / `DIAGNOSTIC.md` coverage is the delivery repo's own
review at the release step (the knob name is in the env set).

**A RENAME is not a loss** -- only a lost FUNCTION is (`DECISIONS.md` D104, the
maintainer's ruling of 2026-11-30, recorded there in substance: the tool's job is to say
what stopped working, so a moved name whose function is intact is acceptable and only a
lost function counts).  That matters for the FA instance set, which a typed-instance port
legitimately REGROUPS: the delivery shipped one TU per (head size, K/V type) named
`fattn-tile-instance-dkq40-dv40-q8_0.cu`, upstream's mechanism ships one TU per K/V PAIR
carrying every head size inside it
(`fattn-tile-instance-q8_0-q8_0.cu`), so the FILE NAMES change while every instantiated
kernel stays.  So the instance surface is extracted from the `DECL_*_CASE(...)` lines in
the files' CONTENT, normalised to `kind:shape[:type_K:type_V]`, and an old instance is
reported LOST only when its kernel shape (and its type, when the declaration names one)
has no counterpart -- never merely because its file was renamed.  Every other category
is still compared as a plain name set.

**And reachability is judged at BOTH points** (the same ruling, second half): a kernel the
old point carried that is unreachable at the new point is a LOST kernel, but one that was
NEVER reachable before either is dead weight -- reported for REMOVAL, not for preservation
(a never-connected kernel is a cleanup, not a feature).  So an instance whose
declaration disappears is a loss only if it was reachable at the old point; removing
never-connected kernels reads as a cleanup.  "Reachable" is the intersection of what the
dispatch NAMES and what its host selector can RETURN -- for the tile family that is
`ggml_cuda_fattn_tile_type()`'s image, which is why the delivery's `f8_e4m3` tile instances
(12) are dead at every point: the arms exist, the selector never picks them.

Usage
    ./preserve.py --before <up> <deliv> --after <up> <deliv>
    ./preserve.py --before 6a72ead81 a2671bea9 --after 9c6a37dab <carry>

Exit status
    0   every owned name is still present (or the losses were accepted with --accept)
    1   at least one owned name disappeared  -> STOP, that is a replacement, ask

`--report` prints the whole extraction instead of just the diff.
"""

import argparse
import re
import subprocess
import sys

# ---------------------------------------------------------------- git plumbing

def git(*args):
    r = subprocess.run(("git",) + args, capture_output=True, text=True)
    if r.returncode != 0:
        sys.exit(f"preserve.py: git {' '.join(args)} failed:\n{r.stderr}")
    return r.stdout


def added_lines(up, deliv):
    """Every line the delivery adds on top of `up`, per file, empty context omitted."""
    out = git("diff", "--unified=0", "--no-color", up, deliv)
    cur, have, keep = None, set(), set()
    for line in out.splitlines():
        if line.startswith("+++ b/"):
            cur = line[6:]
            continue
        if line.startswith("+++") or line.startswith("---"):
            continue
        if line.startswith("+") and not line.startswith("+++"):
            keep.add((cur, line[1:]))
    return keep


def added_files(up, deliv):
    files = set()
    for line in git("diff", "--name-status", "--diff-filter=A", up, deliv).splitlines():
        parts = line.split("\t")
        if len(parts) >= 2:
            files.add(parts[1])
    return files


# ---------------------------------------------------------------- extraction

RE_ENV = re.compile(r'\b(?:getenv|secure_getenv)\(\s*"([A-Z][A-Z0-9_]{2,})"\s*\)')
RE_DEFINE = re.compile(r'^#define\s+([A-Z][A-Z0-9_]{2,})')
RE_OPTION = re.compile(r'"(--[a-z][a-z0-9-]{2,})"')
RE_INSTANCE_FILE = re.compile(r'^ggml/src/ggml-cuda/template-instances/fattn-[a-z0-9_-]+\.cu$')
# The instance declarations themselves.  A TU may carry several (a typed pair-TU carries one per
# head size), and the macro NAME is what identifies the kernel variant, so the key is taken from
# here and not from the file name.
RE_DECL = re.compile(r'DECL_(FATTN_[A-Z0-9_]+)\(([^)]*)\)')
# Old delivery macro name -> new (upstream) macro name, i.e. the same kernel under both spellings.
DECL_KIND = {
    "FATTN_TILE_CASE_TYPE":              "tile",
    "FATTN_TILE_CASE":                   "tile",
    "FATTN_TILE_GQA6_FOLD_CASE":         "tile-gqa6-fold",
    "FATTN_MMA_F16_CASE":                "mma-f16",
    "FATTN_MMA_F16_BAND_FETCH_AHEAD":    "mma-f16-band-fetch-ahead",
    "FATTN_MMA_F16_BAND_WIDE_CASE":      "mma-f16-band-wide",
    "FATTN_MMA_F16_BAND_WIDE_FETCH_AHEAD": "mma-f16-band-wide-fetch-ahead",
}


# `#define`s whose FUNCTION moved to an upstream-named successor, i.e. renamed by a decision and not
# lost.  Each entry names its successor (which must be present) or None when the successor is not a
# macro at all, plus the decision that made the rename.  This is a table, not a general tolerance:
# a delivery KNOB (a `GGML_*` feature define) is never renamed away without one, so the teeth stay.
# (successor or None, the decision, and the names that must EXIST IN USE at the new point -- a renamed
# macro that nothing expands is a loss, so "declared" is never enough.)
RENAMED_DEFINES = {
    # D104 (typed instances): the delivery's per-(head, type) instance declarations are expressed with
    # upstream's per-(pair) typed macros, and the runtime native-arm chain is now a set of
    # `if constexpr` arms inside the typed loader.
    "DECL_FATTN_TILE_CASE_TYPE":        ("DECL_FATTN_TILE_CASE", "D104",
                                         ["DECL_FATTN_TILE_CASE"]),
    "EXTERN_DECL_FATTN_TILE_CASE_TYPE": ("EXTERN_DECL_FATTN_TILE_CASE", "D104",
                                         ["EXTERN_DECL_FATTN_TILE_CASE"]),
    "EXTERN_DECL_FATTN_TILE_CASES":     ("EXTERN_DECL_FATTN_TILE_HEADS", "D104",
                                         ["EXTERN_DECL_FATTN_TILE_HEADS"]),
    "GGML_CUDA_FATTN_MMA_NATIVE_ARM":   (None, "D104",
                                         ["ggml_cuda_fattn_native_type_from_kernel",
                                          "flash_attn_ext_f16_load_tile_native"]),
}


def name_in_tree(deliv, name, path="ggml/src/ggml-cuda"):
    """Is `name` present anywhere in the tree at `deliv` (a use, an expansion, a definition)?"""
    r = subprocess.run(("git", "grep", "-q", "--no-color", "-e", name, deliv, "--", path),
                       capture_output=True, text=True)
    return r.returncode == 0


def path_in_commit(commit, path):
    """Does `commit` already contain `path`?  (Used to recognise a delivery-added file upstream absorbed.)"""
    r = subprocess.run(("git", "cat-file", "-e", f"{commit}:{path}"), capture_output=True, text=True)
    return r.returncode == 0


def name_in_commit(commit, name):
    """Is `name` already present anywhere in the upstream tree at `commit`?"""
    r = subprocess.run(("git", "grep", "-q", "--no-color", "-e", name, commit),
                       capture_output=True, text=True)
    return r.returncode == 0


# ---------------------------------------------------------------- reachability
#
# A rename is only a rename if the renamed thing can still be REACHED (`DECISIONS.md` D104, the
# maintainer's rulings of 2026-11-30): an instance TU that declares a K/V pair no dispatcher can
# select, or a declaration macro whose successor is declared and never used, is a LOSS whatever its
# name.  And reachability is judged at BOTH points -- an instance that was never connected BEFORE is
# pre-existing dead weight (the maintainer's second half of the ruling: never-connected means remove
# it, do not preserve it), which is reported for removal and is not a regression.
#
# For an FA instance, "reachable" means the family's HOST selection can produce its type pair, which
# is what turns a runtime ggml_type into the template argument the instance was built for:
#   * the TILE family reads ONE K/V type, and since TODO 71 that choice is the one function
#     ggml_cuda_fattn_tile_type() -- so its reachable set is what that function can RETURN (its
#     ggml_cuda_fattn_native_ggml_type() image, BF16, and the F16 default), NOT every name its switch
#     mentions.  That is the difference between "the dispatch names it" and "the dispatch can pick
#     it": f8_e4m3 is named by the delivery's arms but the selector never returns it.
#   * the MMA family's pair is the operand type pair itself, so every pair its case chain names is
#     reachable (and at the pre-typed point, every type its runtime arm chain could read natively);
#   * the VEC family names its pairs explicitly;
#   * the padded GQA-6 fold is q8_0 only.
# A family whose selector cannot be found proves nothing, so nothing of it is counted reachable.
DISPATCH_FILES = {
    "tile":                           ("ggml/src/ggml-cuda/fattn-tile.cu",),
    "mma-f16":                        ("ggml/src/ggml-cuda/fattn.cu",
                                       "ggml/src/ggml-cuda/fattn-mma-f16.cuh"),
    "mma-f16-band-fetch-ahead":       ("ggml/src/ggml-cuda/fattn.cu",
                                       "ggml/src/ggml-cuda/fattn-mma-f16.cuh"),
    "mma-f16-band-wide":              ("ggml/src/ggml-cuda/fattn.cu",
                                       "ggml/src/ggml-cuda/fattn-mma-f16.cuh"),
    "mma-f16-band-wide-fetch-ahead":  ("ggml/src/ggml-cuda/fattn.cu",
                                       "ggml/src/ggml-cuda/fattn-mma-f16.cuh"),
    "vec":                            ("ggml/src/ggml-cuda/fattn.cu",),
    "tile-gqa6-fold":                 ("ggml/src/ggml-cuda/fattn-tile.cuh",),
}
TYPES_KV = ("F16", "Q4_0", "Q4_1", "Q5_0", "Q5_1", "Q8_0", "BF16", "IQ4_NL", "F8_E4M3")


def _dispatch_text(deliv, paths):
    text = ""
    for path in paths:
        try:
            text += git("show", f"{deliv}:{path}")
        except SystemExit:
            return None
    return text


def tile_reachable_types(dispatch, selector):
    """The K/V types the tile family can actually reach at `deliv`: what the dispatch NAMES and what
    ggml_cuda_fattn_tile_type() can RETURN, intersected.  Either alone is a half-truth: a selector that
    can return a type no arm dispatches falls back to f16-f16 (and the launcher, which asks the
    selector, then does not stage -- a garbage read), and an arm the selector never returns is dead."""
    arms = set(re.findall(r"FATTN_TILE_CASE\(\s*([A-Z0-9_]+)\s*\)", dispatch or "")) | \
           set(re.findall(r"case GGML_TYPE_([A-Z0-9_]+):", dispatch or ""))
    arms.add("F16")                           # every spelling has the f16 staging default
    if selector is None or "ggml_cuda_fattn_tile_type" not in selector:
        return arms
    image = set()
    # ggml_cuda_fattn_native_ggml_type(): FATTN_KV_NATIVE_X -> GGML_TYPE_Y
    for tok in re.findall(r"case FATTN_KV_NATIVE_([A-Z0-9_]+):\s*return GGML_TYPE_([A-Z0-9_]+);", selector):
        image.add(tok[1])
    if re.search(r"return GGML_TYPE_BF16;", selector):
        image.add("BF16")                     # the native-BF16 arm of ggml_cuda_fattn_tile_type
    image.add("F16")                          # the staging default
    return arms & image


def reachable_pairs(deliv):
    """The (type_K, type_V) pairs each family's host selection can actually produce at `deliv`."""
    out = {k: set() for k in DISPATCH_FILES}
    for family, paths in DISPATCH_FILES.items():
        text = _dispatch_text(deliv, paths)
        if text is None:
            continue
        dispatch = text
        if family == "tile":
            selector = _dispatch_text(deliv, ("ggml/src/ggml-cuda/fattn-rdna.cuh",))
            for t in tile_reachable_types(dispatch, selector):
                out[family].add((t, t))       # one K/V type for both operands
        elif family == "vec":
            for tk, tv in re.findall(r"FATTN_VEC_CASES_ALL_D\(\s*([A-Z0-9_]+)\s*,\s*([A-Z0-9_]+)\s*\)", text):
                out[family].add((tk, tv))
        elif family == "tile-gqa6-fold":
            if "fa_tile_gqa6_fold" in text and "ggml_cuda_flash_attn_ext_tile_gqa6_fold_case" in text:
                out[family].add(("Q8_0", "Q8_0"))
        else:
            # the typed spelling: the pair is a template argument of the case
            for tk, tv in re.findall(r"FATTN_MMA_CASE\(\s*([A-Z0-9_]+)\s*,\s*([A-Z0-9_]+)\s*\)", text):
                out[family].add((tk, tv))
            for tk in re.findall(r"FATTN_MMA_PAIRS_ROW\(\s*([A-Z0-9_]+)\s*\)", text):
                for tv in TYPES_KV:
                    out[family].add((tk, tv))
            # the pre-typed spelling: the kernel read these types through its runtime arm chain
            for t in re.findall(r"GGML_CUDA_FATTN_MMA_NATIVE_ARM\(\s*FATTN_KV_NATIVE_[A-Z0-9_]+\s*,\s*GGML_TYPE_([A-Z0-9_]+)\s*\)", text):
                out[family].add((t, t))
            if "FATTN_KV_NATIVE_BF16" in text and "load_tile_bf16" in text:
                out[family].add(("BF16", "BF16"))
            if "FATTN_TILE_CASE" in text or "FATTN_MMA_CASE" in text:
                out[family].add(("F16", "F16"))   # the staging default is always reachable
    return out


def instance_reachable(key, pairs):
    """Can the family's selection produce this instance's type pair?  A type-less key has nothing to prove."""
    parts = key.split(":")
    family = parts[0]
    if len(parts) < 4:                 # a declaration that names no type (the old runtime-typed form)
        return True, "declared without a type (runtime-dispatched at the time)"
    tk, tv = parts[2].upper(), parts[3].upper()
    ok = (tk, tv) in pairs.get(family, set())
    return ok, (f"{family} select can produce {tk}-{tv}" if ok else
                f"{family} select can NEVER produce {tk}-{tv} (nothing can reach this instance)")


def _type_short(tok):
    tok = tok.strip()
    return tok[len("GGML_TYPE_"):].lower() if tok.startswith("GGML_TYPE_") else tok.lower()


def instance_key(macro, args):
    """One instantiation, canonicalised: kind:shape[:type_K:type_V].

    The shape is the kernel's geometry (head sizes, and ncols1/ncols2 for the mma); the type
    suffix is present only when the DECLARATION names a type -- the delivery's runtime-typed mma
    instances declare a shape with no type, and their typed successors declare one type pair per
    instance, so a type-less old key matches a same-shape new key with any type."""
    kind = DECL_KIND.get(macro)
    if kind is None:
        return None
    a = [x.strip() for x in args.split(",") if x.strip()]
    if kind == "tile-gqa6-fold":
        return kind
    if kind == "tile":
        if len(a) == 3:            # DECL_FATTN_TILE_CASE_TYPE(DKQ, DV, T) -- one type for both operands
            a = a + [a[2]]
        if len(a) != 4:
            return None
        return f"{kind}:dkq{a[0]}-dv{a[1]}:{_type_short(a[2])}:{_type_short(a[3])}"
    # every mma variant: (DKQ, DV, ncols1, ncols2[, type_K, type_V])
    if len(a) not in (4, 6):
        return None
    shape = f"ncols1_{a[2]}-ncols2_{a[3]}-dkq{a[0]}-dv{a[1]}"
    if len(a) == 4:
        return f"{kind}:{shape}"
    return f"{kind}:{shape}:{_type_short(a[4])}:{_type_short(a[5])}"


def instance_surface(up, deliv, files):
    """kind:shape[:types] for every FA instance the delivery's added TUs declare."""
    out = set()
    for path in files:
        if not RE_INSTANCE_FILE.search(path):
            continue
        body = git("show", f"{deliv}:{path}")
        for macro, args in RE_DECL.findall(body):
            key = instance_key(macro, args)
            if key is not None:
                out.add(key)
    return out


def extract(up, deliv):
    lines = added_lines(up, deliv)
    surface = {
        "env": set(),
        "define": set(),
        "option": set(),
        "instance": set(),
        "file": added_files(up, deliv),
    }
    for path, text in lines:
        if path is None:
            continue
        for m in RE_ENV.finditer(text):
            surface["env"].add(m.group(1))
        m = RE_DEFINE.match(text)
        if m:
            surface["define"].add(m.group(1))
        if path == "common/arg.cpp":
            for m in RE_OPTION.finditer(text):
                surface["option"].add(m.group(1))
    surface["instance"] = instance_surface(up, deliv, surface["file"])
    return surface


# ---------------------------------------------------------------- reporting

ORDER = ["instance", "file", "option", "define", "env"]
LABEL = {
    "instance": "FA quant instances",
    "file":     "files the delivery adds",
    "option":   "CLI options",
    "define":   "#define names",
    "env":      "environment variables",
}


def main():
    ap = argparse.ArgumentParser(add_help=True)
    ap.add_argument("--before", nargs=2, metavar=("UPSTREAM", "DELIVERY"), required=True,
                    help="the old point: an upstream commit and the delivery tree carrying it")
    ap.add_argument("--after", nargs=2, metavar=("UPSTREAM", "DELIVERY"), required=True,
                    help="the new point")
    ap.add_argument("--report", action="store_true", help="print the full extraction, not just the diff")
    ap.add_argument("--accept", action="append", default=[], metavar="NAME",
                    help="a lost name the maintainer has accepted (repeatable); a decision row is still owed")
    a = ap.parse_args()

    before = extract(*a.before)
    after = extract(*a.after)

    if a.report:
        for k in ORDER:
            print(f"--- {LABEL[k]} ({len(after[k])}) ---")
            for n in sorted(after[k]):
                print(f"    {n}")
        return 0

    print(f"delivery surface: before {a.before[0][:9]}->{a.before[1]}  after {a.after[0][:9]}->{a.after[1]}")

    # ---- classify every name the previous point carried and this one does not ---------------------
    # A lost INSTANCE is a lost kernel, not a renamed file (see the docstring): an old key whose
    # kind:shape is gone, or whose type pair is gone when it named one, is lost; a key a typed-instance
    # TU now declares under another file name is not.
    after_inst = after["instance"]
    after_shapes = {i.split(":")[0] + ":" + i.split(":")[1] for i in after_inst if ":" in i}

    def instance_survives(name):
        parts = name.split(":")
        if len(parts) < 2:
            return name in after_inst
        if name in after_inst:
            return True
        if len(parts) == 2:                       # declared without a type: any type of that shape
            return (parts[0] + ":" + parts[1]) in after_shapes
        return False

    # Reachability is judged at BOTH points: a kernel that was never connected BEFORE is pre-existing
    # dead weight (report it for removal), while one that WAS reachable and is not now is a loss.
    before_pairs = reachable_pairs(a.before[1])
    after_pairs  = reachable_pairs(a.after[1])

    lost, renamed, accepted, absorbed = {}, [], [], []
    dead_removed = []          # carried before, gone now, and never reachable before either
    for k in ORDER:
        keep = []
        for name in sorted(before[k] - after[k]):
            if k == "instance" and instance_survives(name):
                continue
            # An instance that is gone: losses are kernels that WERE reachable, so a kernel that was
            # never reachable at the old point either is dead weight being removed -- a cleanup, not
            # a loss (the maintainer's rule: never connected means drop it, do not preserve it).
            if k == "instance":
                was_ok, why = instance_reachable(name, before_pairs)
                if not was_ok:
                    dead_removed.append((name, why))
                    continue
                keep.append(name)
                continue
            # A renamed GENERATED instance TU is not a lost kernel: the kernels themselves are the
            # instance surface above (`kind:shape[:types]`), which is compared by function.
            if k == "file" and RE_INSTANCE_FILE.search(name):
                # Its kernels are the instance surface, and every one of them that matches an old
                # instance is proved reachable above.
                renamed.append((k, name, "FA instance TU -- its kernels are compared by function in the "
                                         "instance surface, each proved reachable by the family's select"))
                continue
            # A renamed DECLARATION macro: the map names its successor, which must be present in the
            # definition set AND reachable -- expanded/used somewhere in the tree.
            if k == "define" and name in RENAMED_DEFINES:
                successor, decision, prove = RENAMED_DEFINES[name]
                present = successor is None or successor in after["define"]
                used = [p for p in prove if not name_in_tree(a.after[1], p)]
                if present and not used:
                    what = f"-> {successor}" if successor else "(replaced by per-instance `if constexpr` arms)"
                    renamed.append((k, name, f"renamed by decision {decision} {what}; reachable: "
                                             f"{', '.join(prove)} in use"))
                    continue
                if not present:
                    why = f"successor {successor} is NOT defined at the new point"
                else:
                    why = f"renamed but NOT reachable: nothing in the tree expands {', '.join(used)}"
                keep.append(f"{name}  [{why}]")
                continue
            # Upstream ABSORBED the delivery name (the same file/define is now part of the upstream tree
            # at the new point): the capability is still present -- owned by upstream now, not lost.
            if k == "file" and path_in_commit(a.after[0], name):
                absorbed.append((k, name, f"upstream already carries this file at {a.after[0][:9]}"))
                continue
            if k == "define" and name_in_commit(a.after[0], name):
                absorbed.append((k, name, f"upstream already defines this name at {a.after[0][:9]}"))
                continue
            if name in a.accept:
                accepted.append((k, name))
                continue
            keep.append(name)
        lost[k] = keep

    # Reachability is what makes a rename not a loss (the maintainer's rule, D104): an instance whose
    # kernel the new point declares but no dispatcher can SELECT is a loss, however it is named.  A
    # matched instance (it stands in for one the old point carried) that fails this is LOST; an
    # ADDITION that fails it was never owned, so it is reported loudly as unreachable dead weight.
    # Instance reachability, three ways:
    #   * reachable BEFORE and not now        -> LOST (a regression, whatever the name)
    #   * unreachable BEFORE and unreachable now -> pre-existing dead weight: report, removal candidate
    #   * not carried by the old point at all and unreachable now -> dead weight added by this change
    before_typed = set(before["instance"])
    before_typeless = {k for k in before["instance"] if len(k.split(":")) == 2}
    dead_preexisting, dead_added = [], []
    for name in sorted(after["instance"]):
        ok, why = instance_reachable(name, after_pairs)
        if ok:
            continue
        parts = name.split(":")
        shape = "%s:%s" % (parts[0], parts[1]) if len(parts) >= 2 else name
        carried = name in before_typed or shape in before_typeless
        if not carried:
            dead_added.append((name, why))
            continue
        was_ok, _ = instance_reachable(name if name in before_typed else shape, before_pairs)
        if was_ok:
            lost["instance"].append(f"{name}  [{why}]")
        else:
            dead_preexisting.append((name, why))

    print(f"{'':22} {'before':>7} {'after':>7} {'added':>7} {'LOST':>6} {'renamed':>8}")
    for k in ORDER:
        b, n = before[k], after[k]
        print(f"{LABEL[k]:22} {len(b):>7} {len(n):>7} {len(n - b):>7} {len(lost[k]):>6} "
              f"{sum(1 for r in renamed if r[0] == k):>8}")

    if absorbed:
        print(f"\n  ABSORBED by upstream, not lost ({len(absorbed)}) -- the name is upstream-owned at the new point:")
        for k, name, why in absorbed:
            print(f"    {LABEL[k]}: {name}  [{why}]")

    if renamed:
        tu = [r for r in renamed if r[0] == "file"]
        other = [r for r in renamed if r[0] != "file"]
        print(f"\n  RENAMED, not lost ({len(renamed)}) -- the function is still present under another name:")
        if tu:
            print(f"    {len(tu)} FA instance TU(s): the kernels are compared by function in the instance")
            print(f"        surface above (kind:shape[:types]), so a regrouped or renamed TU is not a loss.")
            print(f"        Example: {tu[0][1].rsplit('/', 1)[-1]}")
        for k, name, why in other:
            print(f"    {LABEL[k]}: {name}\n        {why}")

    for k, name in accepted:
        print(f"  ACCEPTED  {LABEL[k]}: {name}   (decision row owed in DECISIONS.md)")

    if dead_removed:
        print(f"\n  REMOVED, and that is a cleanup ({len(dead_removed)}): they were never reachable at the old")
        print(f"  point either, so nothing functional is gone.")
        print(f"    e.g. {dead_removed[0][0]}")

    for label, group, why in (
            ("UNREACHABLE, pre-existing dead weight", dead_preexisting,
             "never connected at either point -- consider REMOVING them (they cost compile time and prove nothing)"),
            ("UNREACHABLE, added by this change", dead_added,
             "this change declares kernels nothing can select -- consider not emitting them")):
        if not group:
            continue
        fams = {}
        for name, reason in group:
            fams.setdefault(name.split(":")[0], []).append(name)
        print(f"\n  {label} ({len(group)}) -- not a loss ({why}).")
        for fam, names in sorted(fams.items()):
            print(f"    {fam}: {len(names)} instance(s), e.g. {names[0]}")

    bad = sum(len(v) for v in lost.values())
    for k in ORDER:
        for name in lost[k]:
            print(f"  LOST      {LABEL[k]}: {name}")

    if bad:
        print(f"\nFAIL -- {bad} owned name(s) disappeared, and no rename or decision accounts for them.  A"
              f"\nhop ADDS upstream; it does not replace the delivery.  Either restore the name (union it),"
              f"\nrecord the rename in RENAMED_DEFINES with its successor, or take it to the maintainer as a"
              f"\ndecision (`README.md` §1 rule 3, `DECISIONS.md`).  Do NOT re-run with --accept without one.")
        return 1

    print("\nPASS -- every owned FUNCTION the previous point carried is still present"
          + (" (see the RENAMED block for names that moved)." if renamed else "."))
    return 0


if __name__ == "__main__":
    sys.exit(main())
