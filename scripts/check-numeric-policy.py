#!/usr/bin/env python3
"""check-numeric-policy.py -- validate the default-on numeric register (validate-set.sh check 14).

The register `scripts/numeric-defaults.tsv` is the machine-readable half of AGENTS.md's
"Default-on numeric policy": one row per default-on numeric mechanism with the exact gate command,
gate mode, base/control PPL, recorded mean KLD / same-top-p, hard-vs-reported severity and any
exception decision.

Rules checked:
  * every row has all columns and valid class/gate_mode/severity; ids are unique;
  * a default-on mechanism (class != opt-in) whose recorded reaching point exceeds 0.005 mean KLD
    or falls below 98.0 % same-top-p MUST be an explicit `exception` with a non-empty `decision`
    naming the maintainer decision record -- exact/family-switch rows may not exceed the limits;
  * `exact` rows must be bit-identical (mean KLD <= 0.000001 and same-top-p >= 99.99 %);
  * `family-switch` and `exception` rows must carry numeric base_ppl and control_ppl (not `same`
    or `n/a`); exact rows may say `same` because bit-identity implies identical PPL;
  * opt-in rows are exempt from the over-limit rule but still need numeric/as-of data.
"""
import argparse, math, sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
DEFAULT = HERE / "numeric-defaults.tsv"
COLS = ["id","mechanism","knob","class","gate_mode","command","base_ppl","control_ppl","mean_kld","same_top_p","severity","decision"]
CLASSES = {"exact","family-switch","exception","opt-in"}
SEVERITIES = {"hard","reported"}
MODES = {"--ab","--candidate-env","--family-switch","--record","canonical","pinned","text"}
KLD_LIMIT = 0.005
TOPP_FLOOR = 98.0
EXACT_KLD = 0.000001
EXACT_TOPP = 99.99

def fnum(v):
    try:
        x=float(v)
        return x if math.isfinite(x) else None
    except Exception:
        return None

def check_text(text, fail):
    lines=[l.rstrip("\n") for l in text.splitlines() if l.strip() and not l.lstrip().startswith("#")]
    if not lines:
        fail("empty register"); return 0
    hdr=lines[0].split("\t")
    if hdr != COLS:
        fail(f"header mismatch: got {hdr}"); return 0
    seen=set(); n=0
    for ln,line in enumerate(lines[1:],2):
        f=line.split("\t")
        if len(f) != len(COLS):
            fail(f"line {ln}: expected {len(COLS)} columns, got {len(f)}"); continue
        r=dict(zip(COLS,f)); rid=r["id"]; n+=1
        if not rid or rid in seen:
            fail(f"line {ln}: empty or duplicate id '{rid}'")
        seen.add(rid)
        for k in COLS:
            if not r[k].strip():
                fail(f"line {ln} ({rid}): empty column {k}")
        if r["class"] not in CLASSES:
            fail(f"line {ln} ({rid}): bad class '{r['class']}'")
        if r["severity"] not in SEVERITIES:
            fail(f"line {ln} ({rid}): bad severity '{r['severity']}'")
        if r["gate_mode"] not in MODES:
            fail(f"line {ln} ({rid}): bad gate_mode '{r['gate_mode']}'")
        kld=fnum(r["mean_kld"]); top=fnum(r["same_top_p"])
        if kld is None or top is None:
            fail(f"line {ln} ({rid}): mean_kld/same_top_p must be numeric")
            continue
        cls=r["class"]
        if cls == "exact":
            if kld > EXACT_KLD or top < EXACT_TOPP:
                fail(f"line {ln} ({rid}): class=exact requires bit-identity (kld<=0.000001, top-p>=99.99), got {kld} / {top}")
        if cls in ("family-switch","exception"):
            for pcol in ("base_ppl","control_ppl"):
                if fnum(r[pcol]) is None:
                    fail(f"line {ln} ({rid}): class={cls} requires numeric {pcol}, got '{r[pcol]}'")
        if cls == "exception":
            if r["decision"] in ("-","n/a","none"):
                fail(f"line {ln} ({rid}): class=exception requires a decision record in 'decision'")
        if cls != "opt-in" and (kld > KLD_LIMIT or top < TOPP_FLOOR):
            if cls != "exception" or r["decision"] in ("-","n/a","none"):
                fail(f"line {ln} ({rid}): default-on mechanism over limits ({kld} / {top}) must be class=exception with a recorded decision")
    return n

def self_test():
    base="id\tmechanism\tknob\tclass\tgate_mode\tcommand\tbase_ppl\tcontrol_ppl\tmean_kld\tsame_top_p\tseverity\tdecision\n"
    good=base+("t1\tm\tk\texact\t--ab\tgate\tsame\tsame\t0.000000\t100.000\thard\t-\n"
               "t2\tm\tk\tfamily-switch\t--family-switch\tgate\t1.2345\t1.2340\t0.001000\t99.000\thard\t-\n"
               "t3\tm\tk\texception\t--ab\tgate\t2.0\t2.0\t0.010000\t97.000\thard\tINVARIANTS.md r99\n"
               "t4\tm\tk\topt-in\t--ab\tgate\t2.0\t2.0\t0.010000\t97.000\treported\trecord\n")
    bad_exact=base+"t1\tm\tk\texact\t--ab\tgate\tsame\tsame\t0.010000\t95.000\thard\t-\n"
    bad_over=base+"t1\tm\tk\tfamily-switch\t--family-switch\tgate\t1.2\t1.2\t0.010000\t95.000\thard\t-\n"
    bad_ppl=base+"t1\tm\tk\tfamily-switch\t--family-switch\tgate\tnot-recorded\t1.2\t0.001000\t99.000\thard\t-\n"
    def ok(text):
        errs=[]
        check_text(text, errs.append)
        return not errs, errs
    tests=[("good",good,True),("exact-over",bad_exact,False),("over-no-exception",bad_over,False),("missing-ppl",bad_ppl,False)]
    rc=0
    for name,text,want in tests:
        got,errs=ok(text)
        print(f"  self-test {name}: {'OK' if got==want else 'FAIL'} ({len(errs)} error(s))")
        for e in errs: print("    "+e)
        if got!=want: rc=1
    return rc

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--file", default=str(DEFAULT))
    ap.add_argument("--self-test", action="store_true")
    a=ap.parse_args()
    if a.self_test:
        return self_test()
    try:
        text=Path(a.file).read_text()
    except OSError as e:
        print(f"check-numeric-policy: ERROR: {e}", file=sys.stderr); return 2
    errs=[]; n=check_text(text, errs.append)
    if errs:
        for e in errs: print("check-numeric-policy: FAIL: "+e, file=sys.stderr)
        return 1
    print(f"check-numeric-policy: OK ({n} registered default-on numeric row(s), all default-on over-limit rows name an exception or stay inside 0.005 / 98.0 %)")
    return 0

if __name__ == "__main__":
    sys.exit(main())
