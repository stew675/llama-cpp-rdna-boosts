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
maintainer's ruling of 2026-11-30: the tool exists "to highlight what is lost.  If they
are not really lost, but rather renamed, then that's acceptable, because it's not a true
loss.  It's only an issue if the functionality is lost").  That matters for the FA
instance set, which a typed-instance port legitimately REGROUPS: the delivery shipped one
TU per (head size, K/V type) named `fattn-tile-instance-dkq40-dv40-q8_0.cu`, upstream's
mechanism ships one TU per K/V PAIR carrying every head size inside it
(`fattn-tile-instance-q8_0-q8_0.cu`), so the FILE NAMES change while every instantiated
kernel stays.  So the instance surface is extracted from the `DECL_*_CASE(...)` lines in
the files' CONTENT, normalised to `kind:shape[:type_K:type_V]`, and an old instance is
reported LOST only when its kernel shape (and its type, when the declaration names one)
has no counterpart -- never merely because its file was renamed.  Every other category
is still compared as a plain name set.

Usage
    ./preserve.py --before <up> <deliv> --after <up> <deliv>
    ./preserve.py --before 919794500 rebase-261130/carry --after 81a22ceb7 rebase-261130/carry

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


# ---------------------------------------------------------------- reachability
#
# A rename is only a rename if the renamed thing can still be REACHED: an instance TU that declares a
# K/V pair no dispatcher can select, or a declaration macro whose successor is declared and never
# used, is a LOSS whatever its name (`DECISIONS.md` D104, the maintainer's ruling of 2026-11-30).  So
# every tolerated rename is proved reachable against the tree, and an unprovable one is reported LOST.
#
# For an FA instance that means the family's HOST selection chain names its type pair -- the chain is
# what turns a runtime ggml_type into the template argument the instance was built for:
#   * the tile family reads ONE K/V type, so its select is the diagonal test FATTN_TILE_CASE(T) in
#     fattn-tile.cu (tile_type == GGML_TYPE_T);
#   * the mma family names every pair it can reach with FATTN_MMA_CASE(TK, TV), the 81 pairs being
#     written as the 9 FATTN_MMA_PAIRS_ROW(TK) rows plus the 9 diagonal FATTN_MMA_CASE(T, T) arms;
#   * the vec family names its pairs with FATTN_VEC_CASES_ALL_D(TK, TV);
#   * the padded GQA-6 fold is q8_0 only.
# A family whose selection chain cannot be found proves nothing, so its rename is NOT tolerated.
DISPATCH_FILES = {
    "tile":                ("ggml/src/ggml-cuda/fattn-tile.cu",),
    "mma-f16":             ("ggml/src/ggml-cuda/fattn.cu",),
    "mma-f16-band-fetch-ahead":       ("ggml/src/ggml-cuda/fattn.cu",),
    "mma-f16-band-wide":              ("ggml/src/ggml-cuda/fattn.cu",),
    "mma-f16-band-wide-fetch-ahead":  ("ggml/src/ggml-cuda/fattn.cu",),
    "vec":                 ("ggml/src/ggml-cuda/fattn.cu",),
    "tile-gqa6-fold":      ("ggml/src/ggml-cuda/fattn-tile.cuh",),
}


def _dispatch_text(deliv, paths):
    text = ""
    for path in paths:
        try:
            text += git("show", f"{deliv}:{path}")
        except SystemExit:
            return None
    return text


def selectable_pairs(deliv):
    """The (type_K, type_V) pairs each family's host selection chain can name at `deliv`."""
    out = {k: set() for k in DISPATCH_FILES}
    for family, paths in DISPATCH_FILES.items():
        text = _dispatch_text(deliv, paths)
        if text is None:
            deliv_ok = False
            continue
        if family == "tile":
            # one K/V type for both operands: the diagonal arms of the runtime select
            for tk in re.findall(r"FATTN_TILE_CASE\(\s*([A-Z0-9_]+)\s*\)", text):
                out[family].add((tk, tk))
        elif family == "vec":
            for tk, tv in re.findall(r"FATTN_VEC_CASES_ALL_D\(\s*([A-Z0-9_]+)\s*,\s*([A-Z0-9_]+)\s*\)", text):
                out[family].add((tk, tv))
        elif family == "tile-gqa6-fold":
            if "fa_tile_gqa6_fold" in text and "FATTN_TILE_GQA6_FOLD" in text:
                out[family].add(("Q8_0", "Q8_0"))
        else:
            for tk, tv in re.findall(r"FATTN_MMA_CASE\(\s*([A-Z0-9_]+)\s*,\s*([A-Z0-9_]+)\s*\)", text):
                out[family].add((tk, tv))
            # FATTN_MMA_PAIRS_ROW(TK) expands over every TV of TYPES_KV (all nine names appear in the
            # FATTN_MMA_CASE(TK, TV) arms of the row macro), so the row is a full 9-pair row.
            for tk in re.findall(r"FATTN_MMA_PAIRS_ROW\(\s*([A-Z0-9_]+)\s*\)", text):
                for tv in ("F16", "Q4_0", "Q4_1", "Q5_0", "Q5_1", "Q8_0", "BF16", "IQ4_NL", "F8_E4M3"):
                    out[family].add((tk, tv))
    return out


def instance_reachable(key, pairs):
    """Can the family's select name this instance's type pair?  Type-less keys prove nothing to prove."""
    parts = key.split(":")
    family = parts[0]
    if len(parts) < 4:                 # a declaration that names no type (the old runtime-typed form)
        return True, "declared without a type (runtime-dispatched at the time)"
    tk, tv = parts[2].upper(), parts[3].upper()
    ok = (tk, tv) in pairs.get(family, set())
    return ok, (f"{family} select names {tk}-{tv}" if ok else
                f"{family} select does NOT name {tk}-{tv} (the dispatcher cannot reach this instance)")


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

    # Reachability: the family's host select must be able to NAME each instance's type pair, and a
    # renamed declaration macro's successor must be USED (see the reachability block).  Proved here once.
    pairs = selectable_pairs(a.after[1])

    lost, renamed, accepted = {}, [], []
    for k in ORDER:
        keep = []
        for name in sorted(before[k] - after[k]):
            if k == "instance" and instance_survives(name):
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
            if name in a.accept:
                accepted.append((k, name))
                continue
            keep.append(name)
        lost[k] = keep

    # Reachability is what makes a rename not a loss (the maintainer's rule, D104): an instance whose
    # kernel the new point declares but no dispatcher can SELECT is a loss, however it is named.  A
    # matched instance (it stands in for one the old point carried) that fails this is LOST; an
    # ADDITION that fails it was never owned, so it is reported loudly as unreachable dead weight.
    # An instance the old point carried and the new one declares but cannot reach is a LOST kernel; an
    # unreachable ADDITION (a pair/type the old point never had) is dead weight, reported separately.
    before_typed = set(before["instance"])
    before_typeless = {k for k in before["instance"] if len(k.split(":")) == 2}
    unreachable_new = []
    for name in sorted(after["instance"]):
        ok, why = instance_reachable(name, pairs)
        if ok:
            continue
        parts = name.split(":")
        shape = "%s:%s" % (parts[0], parts[1]) if len(parts) >= 2 else name
        if name in before_typed or shape in before_typeless:
            lost["instance"].append(f"{name}  [{why}]")
        else:
            unreachable_new.append((name, why))

    print(f"{'':22} {'before':>7} {'after':>7} {'added':>7} {'LOST':>6} {'renamed':>8}")
    for k in ORDER:
        b, n = before[k], after[k]
        print(f"{LABEL[k]:22} {len(b):>7} {len(n):>7} {len(n - b):>7} {len(lost[k]):>6} "
              f"{sum(1 for r in renamed if r[0] == k):>8}")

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

    if unreachable_new:
        fams = {}
        for name, why in unreachable_new:
            fams.setdefault(name.split(":")[0], []).append(name)
        print(f"\n  DECLARED BUT UNREACHABLE ({len(unreachable_new)}) -- not a loss (the old point never")
        print(f"  carried them), but dead weight: no dispatcher can select these.")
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
