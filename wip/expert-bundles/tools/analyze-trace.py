#!/usr/bin/env python3
"""Trace analysis for the expert-bundles campaign (stdlib only).

Reads a `MOE_EXPERT_TRACE` v1 file and reports the Stage 1 questions:
  * unique experts per table per token / decode-verify record (dedup gain);
  * per-expert row-count distribution in the decode band;
  * adjacent-ID run lengths (all unique experts and simulated cache misses);
  * miss/hit rate vs arena slots and per-table skew;
  * how often sibling up/down expert tables disagree in residency.

It reuses the parser/cache model from `scripts/moe-trace-replay.py` so the
shipped-policy arithmetic and the `.moe-heatmap` (MHT2 decode band) loader stay
identical to the delivery's own replayer.  This is a measurement tool only.
"""

import argparse
import collections
import importlib.util
import os
import statistics
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
REPLAY = os.path.join(REPO, "scripts", "moe-trace-replay.py")


def load_replay():
    spec = importlib.util.spec_from_file_location("moe_trace_replay", REPLAY)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def run_lengths(sorted_ids):
    if not sorted_ids:
        return []
    out = []
    start = prev = sorted_ids[0]
    for x in sorted_ids[1:]:
        if x == prev + 1:
            prev = x
        else:
            out.append(prev - start + 1)
            start = prev = x
    out.append(prev - start + 1)
    return out


def fmt_counter(c):
    return ", ".join("%s:%s" % (k, c[k]) for k in sorted(c))


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("trace")
    ap.add_argument("--heatmap", default="")
    ap.add_argument("--arena-mib", type=float, default=19214.0)
    ap.add_argument("--slots", type=int, default=0,
                    help="override per-table slots instead of deriving from --arena-mib")
    ap.add_argument("--period", type=int, default=32)
    ap.add_argument("--admit", default="touch", choices=["always", "value", "touch"])
    ap.add_argument("--touch", type=int, default=2)
    ap.add_argument("--sweep", action="store_true", help="print hit/miss curve over slot counts")
    ap.add_argument("--sweep-slots", default="64,96,128,160,192,215,256,320,384,512")
    args = ap.parse_args(argv)

    mod = load_replay()
    tables, recs = mod.parse(args.trace, mass_band="all")
    passes = mod.segment_passes(recs)

    active_keys = set((r.layer, r.role) for r in recs if r.band == "D")
    active_bytes = sum(tables[k].expert_bytes for k in active_keys if k in tables)
    if args.slots:
        slots = args.slots
    else:
        slots = int(args.arena_mib * 1048576.0 / active_bytes) if active_bytes else 0
    print("trace: %s" % args.trace)
    print("tables: %d total, %d active in decode; experts=%d; arena_mib=%.1f -> slots/table=%d"
          % (len(tables), len(active_keys), sorted(set(t.n_experts for t in tables.values()))[0],
             args.arena_mib, slots))
    print("records: %d (P=%d D=%d), passes=%d"
          % (len(recs), sum(1 for r in recs if r.band == "P"),
             sum(1 for r in recs if r.band == "D"), len(passes)))

    by = collections.Counter((r.band, r.n_tok) for r in recs)
    print("records by band,n_tok: %s" % ", ".join("%s/T%d:%d" % (b, t, c)
                                                   for (b, t), c in sorted(by.items())))

    # --- unique experts / dedup gain ---
    for band in ("D", "P"):
        for nt in sorted(set(r.n_tok for r in recs if r.band == band)):
            rows = [r for r in recs if r.band == band and r.n_tok == nt]
            uniq = [len(set(r.ids)) for r in rows]
            raw = [r.n_tok * r.n_used for r in rows]
            ratio = [u / r if r else 0.0 for u, r in zip(uniq, raw)]
            print("%s n_tok=%d: records=%d unique/table mean=%.2f min=%d max=%d raw=%d mean_uniqueness=%.3f dedup_saved=%.1f%%"
                  % (band, nt, len(rows), statistics.mean(uniq), min(uniq), max(uniq),
                     raw[0], statistics.mean(ratio), 100.0 * (1.0 - statistics.mean(ratio))))

    # --- rows per unique expert (decode) ---
    rows_per = collections.Counter()
    for r in recs:
        if r.band != "D":
            continue
        rows_per.update(collections.Counter(r.ids).values())
    total_obs = sum(rows_per.values())
    total_rows = sum(k * v for k, v in rows_per.items())
    mean_rows = total_rows / total_obs if total_obs else 0.0
    print("decode rows/unique expert: unique_obs=%d rows=%d mean=%.3f dist=%s"
          % (total_obs, total_rows, mean_rows, fmt_counter(rows_per)))

    # --- adjacent runs among all unique decode experts (upper bound) ---
    all_runs = []
    for r in recs:
        if r.band == "D":
            all_runs.extend(run_lengths(sorted(set(r.ids))))
    if all_runs:
        c = collections.Counter(all_runs)
        ge2 = sum(v for k, v in c.items() if k >= 2)
        print("all unique decode experts adjacent runs: n=%d mean=%.3f max=%d runs>=2=%d (%.2f%%) dist=%s"
              % (len(all_runs), statistics.mean(all_runs), max(all_runs), ge2, 100.0 * ge2 / len(all_runs),
                 fmt_counter(c)))

    # --- simulate shipped cache (uniform slots, sidecar-seeded) ---
    sidecar = None
    if args.heatmap:
        sidecar = mod.load_heat_sidecar(args.heatmap, band="decode")
        if not sidecar:
            sys.exit("could not read heat sidecar: %s" % args.heatmap)
        matched = sum(1 for k in active_keys if len(sidecar.get(k) or []) == tables[k].n_experts)
        print("heat sidecar: %s (%d/%d active tables matched)" % (args.heatmap, matched, len(active_keys)))

    states = {}
    for k in active_keys:
        t = tables[k]
        states[k] = mod.TableState(t, slots)
    if sidecar:
        prior = mod.seed_prior(tables, passes, "sidecar", sidecar=sidecar, mass_band="decode")
        mod.apply_seed(states, tables, prior)

    miss_runs = []
    miss_records = 0
    miss_total = 0
    div_pass_total = 0
    div_pass_equal = 0
    div_symdiff = []
    div_route_total = 0
    div_route_xor = 0
    per_table_misses = collections.Counter()
    per_table_hits = collections.Counter()

    def sibling_key(k):
        layer, role = k
        if "up_exps" in role:
            return (layer, role.replace("up_exps", "down_exps"))
        if "down_exps" in role:
            return (layer, role.replace("down_exps", "up_exps"))
        return None

    for p in passes:
        if not p or p[0].band != "D" or p[0].n_tok > 64:
            continue
        # group contiguous records by layer so up/down residency is compared before
        # either sibling's access updates its table in this pass
        i = 0
        while i < len(p):
            layer = p[i].layer
            j = i
            while j < len(p) and p[j].layer == layer:
                j += 1
            group = p[i:j]
            # residency divergence for sibling up/down on this layer
            keys = set((r.layer, r.role) for r in group)
            for k in keys:
                sk = sibling_key(k)
                if sk not in states:
                    continue
                a = set(states[k].expert_slot)
                b = set(states[sk].expert_slot)
                div_pass_total += 1
                if a == b:
                    div_pass_equal += 1
                union = a | b
                if union:
                    div_symdiff.append(len(a ^ b) / len(union))
            # routed-expert residency divergence on the union of ids in this layer group
            sibling_checked = set()
            for r in group:
                k = (r.layer, r.role)
                sk = sibling_key(k)
                if sk not in states or k in sibling_checked:
                    continue
                sibling_checked.add(k)
                # compare the two tables on the ids routed to this sibling
                ids = sorted(set(r.ids))
                a = set(states[k].expert_slot)
                b = set(states[sk].expert_slot)
                for e in ids:
                    div_route_total += 1
                    if (e in a) != (e in b):
                        div_route_xor += 1
            # misses and access for each record
            for r in group:
                k = (r.layer, r.role)
                st = states.get(k)
                t = tables.get(k)
                if st is None or t is None:
                    continue
                ids_valid = [e for e in r.ids if 0 <= e < t.n_experts]
                uniq = sorted(set(ids_valid))
                miss = [e for e in uniq if e not in st.expert_slot]
                if miss:
                    miss_records += 1
                    miss_total += len(miss)
                    miss_runs.extend(run_lengths(miss))
                mod.decay_call(st, r.n_used, args.period)
                protect = set(ids_valid)
                for e in ids_valid:
                    mod.access(st, e, args.period, args.admit, args.touch, protect=protect)
            i = j
    hits = sum(s.hits for s in states.values())
    misses = sum(s.misses for s in states.values())
    reaches = hits + misses
    h = hits / reaches if reaches else 0.0
    print("simulated shipped (uniform slots=%d, sidecar=%s): h=%.4f hits=%d misses=%d"
          % (slots, bool(sidecar), h, hits, misses))
    if miss_runs:
        c = collections.Counter(miss_runs)
        ge2 = sum(v for k, v in c.items() if k >= 2)
        print("miss adjacent runs: miss_records=%d miss_experts=%d runs=%d mean=%.3f max=%d runs>=2=%d (%.2f%%) dist=%s"
              % (miss_records, miss_total, len(miss_runs), statistics.mean(miss_runs), max(miss_runs),
                 ge2, 100.0 * ge2 / len(miss_runs), fmt_counter(c)))
    elif miss_records == 0:
        print("miss adjacent runs: no misses under this seed/slots")
    if div_pass_total:
        print("up/down residency: passes-layers=%d equal=%d (%.2f%%) mean_symdiff=%.4f"
              % (div_pass_total, div_pass_equal, 100.0 * div_pass_equal / div_pass_total,
                 statistics.mean(div_symdiff) if div_symdiff else 0.0))
        print("up/down routed-expert xor: checked=%d xor=%d (%.2f%% of routed expert checks)"
              % (div_route_total, div_route_xor,
                 100.0 * div_route_xor / div_route_total if div_route_total else 0.0))
    # per-table skew (miss rate spread across active tables)
    rates = []
    for k, st in states.items():
        r = st.hits + st.misses
        if r:
            rates.append((st.hits / r, k))
    if rates:
        rates.sort()
        print("per-table hit rate: min=%.3f %s; max=%.3f %s; median=%.3f"
              % (rates[0][0], rates[0][1], rates[-1][0], rates[-1][1],
                 statistics.median(x for x, _ in rates)))

    if args.sweep:
        print("\nslots/table sweep (shipped uniform replay, same sidecar):")
        print("slots  h       misses   miB/tok")
        for s in [int(x) for x in args.sweep_slots.split(",") if x.strip()]:
            sts = {k: mod.TableState(tables[k], s) for k in active_keys}
            if sidecar:
                mod.apply_seed(sts, tables, mod.seed_prior(tables, passes, "sidecar", sidecar=sidecar,
                                                           mass_band="decode"))
            for p in passes:
                if not p or p[0].band != "D" or p[0].n_tok > 64:
                    continue
                for r in p:
                    k = (r.layer, r.role)
                    st = sts.get(k)
                    t = tables.get(k)
                    if st is None or t is None:
                        continue
                    ids_valid = [e for e in r.ids if 0 <= e < t.n_experts]
                    mod.decay_call(st, r.n_used, args.period)
                    protect = set(ids_valid)
                    for e in ids_valid:
                        mod.access(st, e, args.period, args.admit, args.touch, protect=protect)
            hh = sum(x.hits for x in sts.values())
            mm = sum(x.misses for x in sts.values())
            cold = sum(x.cold for x in sts.values())
            fills = sum(x.fills for x in sts.values())
            bytes_tot = sum((x.fills + x.cold) * tables[k].expert_bytes for k, x in sts.items())
            # decode tokens = sum of n_tok per scored pass (one pass = one model sweep)
            dtok = sum(p[0].n_tok for p in passes if p and p[0].band == "D" and p[0].n_tok <= 64)
            print("%5d  %.4f  %7d  %.2f" % (s, hh / (hh + mm) if hh + mm else 0.0, mm,
                                            bytes_tot / dtok / 1048576.0 if dtok else 0.0))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
