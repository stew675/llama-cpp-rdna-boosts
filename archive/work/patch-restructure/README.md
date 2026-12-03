> **ARCHIVED 2026-12-03 — closed; this is not an open `wip/` campaign any more.**  The restructure shipped as
> the 19 LAYER blocks of `v18-919794500-r383`: a block is a layer, one TU may receive hunks from several
> blocks, and the closure property reads 0 (`patches/BLOCK-CLOSURE-ALLOW.tsv` has had no rows since r383).
> The checker this campaign wrote is `scripts/check-block-closure.py` (`validate-set.sh` check 11), and
> `LAYER-MAP.md` §7 / `INVENTORY-tools/` are the block-numbering decision and the per-line ownership
> instrument that `AGENTS.md` and `patches/README.md` cite — those citations point here.  `TASKS.md` T7 is the
> session close-out on the day the chain was cut, not open work; the numbers it lists are historical.

# CAMPAIGN — patch-set restructure: foundations, not a web of patches

**Status:** **IN PROGRESS — T1, T2 accepted; T3 executed; T4 is the next task.**  Read
[`COLD-START.md`](COLD-START.md) first; it is the resume point.  **Created 2026-11-29.** Supersedes nothing; it is the successor to
`wip/upstream-rebase-261129/` (now **PARKED**, kept as the reference that drives this campaign's decisions).

Sibling files in this directory — read them in this order:

| file | what it is |
|---|---|
| **`COLD-START.md`** | **the resume point — read this first: where the campaign stands, the rules this session established (R3), and T4's expert-cache step in execution detail** |
| `README.md` | this charter: why, scope, the model, what "done" means, risks |
| `TASKS.md` | the ordered task list; **task 1 is the pristine r382 reference point** and blocks everything |
| `FOUNDATIONS.md` | the layer model: which existing content becomes which foundation, and the one rule that defines it |
| `SEAMS.md` | the seam design — how a delivery block may touch an upstream file, generalised from the one place the delivery already did it right |
| `INVENTORY.md` | the **measured** evidence: contention map, the dependency-closure violations found rung by rung, sizes, ownership candidates |
| `ACCEPTANCE.md` | the oracle: bit-identity against the pristine r382 reference, and the symbol-set check that proves nothing was lost |
| `check-block-closure.py` | the checker this campaign must ship (prototype; task 6 finishes it) |

---

## 1. Why this campaign exists

The r383 re-base (`wip/upstream-rebase-261129/`) climbed blocks **in numeric order** and produced a clear,
measured verdict after ten rungs: **the cost of a rung is now dominated by the delivery's own internal
coupling, not by upstream's changes.**

The evidence is in `INVENTORY.md`. In one line each:

* **Block 09 cannot build alone.** Its `moe-expert-cache.cu` is byte-identical to the r382 file and *uses*
  `arena_bytes_delta`, `g_arena_dev_bytes_mirror`, `g_res_host_mirror` (block **15**),
  `ggml_cuda_moe_transport_decide` (block **12**), `ggml_cuda_device_h2d_gbps` (block **10**'s header, which
  is not even present in the ladder tree) — and defines none of them. This is not a merge artefact; it is
  the delivery's own source.
* **Block 06 uses two block-10 symbols** (hoisted at R06 as `f44aedc73`).
* **`GGML_SCHED_STAGE_SLOTS` is defined by no patch at all**, yet block 09's scheduler struct sizes three
  arrays with it.
* **15 of the 19 blocks touch `ggml-cuda.cu`; 11 touch `common/arg.cpp` and 11 touch
  `src/llama-context.cpp`** — 134 of 574 touched files are touched by more than one block (`INVENTORY.md`).
* The same code is **authored in one file, moved in a later block, and moved again by upstream**: block 08
  writes fusion arms into `ggml-cuda.cu`, block 10 relocates them to `ggml-cuda-try-fuse.cu`, and upstream
  relocates that whole region to `fusion.cu`. Measured at R08: 508 of block 08's 652 `ggml-cuda.cu` lines
  belonged in `fusion.cu`.

So the patch set is a **web**: block *N* is a layer over blocks 1..N-1 as a *set*, not as a stack. A re-base
must therefore re-derive the web every time, and each rung's gates are partly vacuous because the arms they
test land three blocks later (R09's three `gate-*-vacuous-by-construction` readings are this symptom).

**The delivery also already proved the fix in one area.** `ggml-cuda/mmvq-rdna.cuh` — added long before this
campaign — says:

> *"These helpers own the delivery's RDNA policy only; each returns 0 when the table_id/type is not ours, so
> mmvq.cu can call them at the top of its upstream-derived selector and otherwise leave upstream's own logic
> untouched. That keeps our rebase surface to a single call line instead of a rewrite of
> calc_nwarps()/calc_rows_per_block()."*

That is the target design, stated by the delivery itself. It exists in exactly one area. This campaign
generalises it to the whole delivery.

## 2. What this campaign is

**Restructure the delivery patch set into a stack of foundations**, so that

1. **no block depends on any later block** — mechanically checkable, and enforced by a checker that ships
   with this campaign (`check-block-closure.py`, task 6);
2. **every touch of an upstream-owned file is a seam**: delivery code lives in delivery-owned TUs and
   headers, and the upstream file receives a small, stable, greppable set of call lines (`SEAMS.md`);
3. the patch set **applies to the pristine upstream base in order, with no reordering, no hoisting and no
   "combined rungs"** — which is the property the r383 re-base discovered it needed the hard way.

**Behaviour must not change.** This is a *restructure*, not a re-tune: the acceptance criterion is
**bit-identity against the pristine r382 reference** (`ACCEPTANCE.md`). Not "the gates pass" — the same
hashes, the same KLD of exactly `0.000000`, the same width-probe verdict, and a **symbol-set equality check**
that no delivery code was dropped while moving it.

## 3. What this campaign is NOT

* **Not a re-base.** The target is `release.json.base` = `919794500`, the same upstream point the r382 set
  was cut against. Re-basing onto a new upstream is the *follow-up* campaign
  `wip/upstream-rebase-r383-restructured/`, and doing it second is deliberate: on an unchanged base a
  restructure has a **bit-identity oracle**, which no re-base step can ever have.
* **Not a feature change, a cleanup, a simplification, or a rename spree.** A file that moves keeps its
  bytes. A function that moves keeps its body. `AGENTS.md` rule 13 and the standing directive in
  `HANDOVER-R08.md`/`HANDOVER-R09.md` apply in full: this campaign may not "tidy" a 3× win away.
* **Not a block-count decision.** `v<N>-` / `release.json.n_blocks` / the block numbering is the
  maintainer's (`AGENTS.md` rule 14). This campaign proposes the *layer → block* mapping and the maintainer
  approves the resulting numbering before the re-cut.
* **Not permission to touch `optional/`, `beta/`, `wip/` content or the fork** before the acceptance run.

## 4. The foundations model (the one rule)

A **foundation** is a layer *F(k)* that may reference only *F(0..k-1)*. Concretely, `FOUNDATIONS.md` splits the
delivery into ~8 layers, roughly:

```
F0  ggml core plumbing        ggml.h/ggml.c/ggml-alloc/ggml-backend(+impl): the iface slots, the scheduler's
                              generic transport hooks, the alloc-dep/optimize params.  Everything calls DOWN.
F1  CUDA backend scaffolding  common.cuh delivery additions, the context/pool/slab/arena, graph optimize,
                              the one dispatcher extension point.  NO kernels.
F2  quantize / dispatch API   quantize.cu/.cuh (type_src1, n_chunks, glu/swiglu), mmq/mmvq/mmvf signatures.
F3  kernel families           one TU family each, cross-family calls forbidden except DOWN into F1/F2:
                              FA (tile/mma/band/native-KV), GDN, MoE (MMB, topk-moe, weighted reduction),
                              norm/norm-gated, unary, ple-conv, gdn-conv, set-rows, expert-cache, slab/arena.
F4  the fusion extension      ONE delivery TU + call-line seams in upstream's fusion.cu.  Arms only; no
                              kernels, no new mechanism.
F5  model / loader / graph    llama-model, llama-graph, llama-context, llama-cparams, llama-ext.
F6  runtime features          streamed KV, the UMA GTT store, the server, the speculator, CLI/args.
F7  docs + env catalogues     ENVIRONMENT.md / DIAGNOSTIC.md / generated tool docs.
```

The rule — **no earlier layer may reference a later layer's symbol, header, struct field, `#define`, option
or env var** — is the whole point: it is what makes each block independently applicable *and independently
testable*, so a rung's gates are never vacuous.

## 5. Deliverable

1. The **pristine r382 reference** reproduced, built, snapshotted and recorded (task 1, mandatory first).
2. A **layer → content map** in `FOUNDATIONS.md`, complete enough that the maintainer can approve the block
   numbering before any re-cut.
3. A re-cut patch set in `patches/` that a) applies strictly in order to `919794500`, b) passes
   `scripts/validate-set.sh`, c) passes the closure checker with **zero** violations, d) is **bit-identical**
   to the reference per `ACCEPTANCE.md`.
4. `check-block-closure.py` shipped and wired into `scripts/validate-set.sh` (so this cannot regress).
5. New `AGENTS.md`/`INVARIANTS.md` rules: the layer rule, the seam rule, and the closure check — and
   `TODO` #397 (the block-layer hoist) closed as *done by construction*.
6. The follow-up re-base campaign started from the restructured set.

## 6. Risks, and how they are contained

| risk | containment |
|---|---|
| **A "restructure" quietly changes behaviour** | `ACCEPTANCE.md`: bit-identity (hashes, KLD exactly 0, width probe) *plus* a symbol-set equality check. Any difference is a finding, not a rounding error |
| **A 3× win is "simplified" away while moving it** | the standing directive; verbatim moves only; op-level A/B for anything whose shape changes; the symbol-set check catches deletions |
| **The re-cut is a second, unvalidated artifact** | the reference is built from the *pristine* set first, and the restructured set must match it; `bin-r382-ref` stays until the campaign closes |
| **Scope explosion (this is 19 patches)** | `TASKS.md` is layered: the foundations land first and each layer is accepted on its own against the reference |
| **Block renumbering churn in docs** | the layer map is approved (rule 14) *before* the re-cut; docs are updated once, from the approved map |
| **The park leaves two campaigns able to diverge** | `wip/CAMPAIGNS.md` records that `upstream-rebase-261129` is PARKED and read-only; all new work cites the restructure campaign |

## 7. Relationship to the parked campaign

`wip/upstream-rebase-261129/` is **parked as the reference point** for decisions here, and it is valuable in
three specific ways:

* **`INVENTORY.md` in this directory is derived from it** — the violation list, the seam anti-patterns and the
  contention map are its measured output, not guesses.
* **R00–R08 on branch `rebase-r383` is a working reference implementation** of ~half the delivery *in
  upstream's idiom*, built and gate-green. When this campaign has to decide "what should the F3 FA seam look
  like", the answer is already written there (and `RUNGS.md` says what it cost).
* **Its trap list is the checklist** for the re-cut: `merge-file` losing one side's hunks, dropped helper
  definitions behind surviving call sites, `static`/default-argument drift, positional struct initialisers
  shifting when a field is inserted.

Nothing in the parked campaign is deleted. It stops being the ladder and becomes the **evidence file**.
