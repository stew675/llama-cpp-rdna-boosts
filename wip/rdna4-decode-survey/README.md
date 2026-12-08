# RDNA4 decode survey — a backlog of independently derived items (SEED campaign)

**Status: OPEN — a scoping campaign. Nothing here is in `patches/`, nothing is applied to any `llama.cpp` checkout,
no block is proposed, and no `TODO.md` handle is taken.** Seeded 2026-12-08 after a survey of an independent RDNA4
fork (see [`SOURCE.md`](SOURCE.md)). Its own revision track is `-wip`; it never consumes a delivery revision.

## 0. Why this exists, and the rule it exists under

A third-party fork (`kr4ckhe4d/llama.cpp`, branch `qwen4-decode`, 65 commits by one author) was reviewed as a
*reading*, not as a candidate. It targets two model families the delivery already ships work on (Inkling 2 and
qwen4exp), it is **independent** of the delivery (nothing in it references this repo, and nothing of ours is in it),
and its per-commit discipline is close enough to ours that its *questions* are worth inheriting.

**The rule (the maintainer's instruction, 2026-12-08): use that work as a source of inspiration, not as a source of
code.**  Everything below is therefore phrased as a question we answer with our own instrument, on our own tree,
against our own gates. No hunk, kernel, launcher, dispatcher table or matcher from the surveyed branch is to be
copied, adapted or re-ported — including the small ones. If an item converges on a mechanism someone else already
shipped, the item is still ours to design and measure, and the credit register is updated on its own terms (§6).

**What the survey is worth, and what it is not.** Its numbers are evidence that a mechanism exists and roughly what
class of win it is; they are **never** a delivery result. The branch sits on upstream `aa16847d7`, which is **50
upstream commits ahead of our base**, is measured on one R9700 box, is RDNA4-only by construction, and its first
commit changes the numerics outright. Any item that quotes one of its numbers must re-earn it here first.

**Deliberately out of scope.** The survey also surfaced an *upstream* interaction that will matter whenever the
delivery climbs past the allocator work in that 50-commit window. The maintainer's call (2026-12-08) is that **the
next re-base campaign owns it** — it uses the same procedure, and the interaction is visible from the same reading.
Do not seed a second campaign for it here; the one thing this campaign owes it is the instrument in `I2`, which lets
a re-base *see* the class at all.

Read next: [`SOURCE.md`](SOURCE.md) (what the fork is, how it is built, what we independently converged on and what
we do not take), then [`ITEMS.md`](ITEMS.md) (the register: ten items, each with its own oracle and definition of
done).

## 1. The working method (every item, without exception)

An item in this campaign is not a feature request. It is a **measurement followed by a decision**, and it is only
"done" when it has either a measured win with a gate, or a measured refutation. Each item's `ITEMS.md` section
carries the oracle it owes; the method is the delivery's own, restated because these items start from somebody
else's claim:

1. **Start from our tree, not from theirs.** The first artifact of an item is a number measured on the current
   release, on one of the validated arches. If our tree already contains the mechanism (several do — `SOURCE.md` §4
   lists the ones the survey *confirmed* rather than taught), the item closes at that measurement.
2. **Declare the oracle before writing code.** Text identity, KLD, an op-level error, a launch census — named up
   front, in the item's section. A claim without an oracle is not an item.
3. **Bit-exact, or gated and priced.** A fusion that moves the numerics is not adopted because it is faster; if it is
   ever adopted it carries a KLD point against the fused arm it replaces *and* against the reference it was already
   drifting from. This is the "quality first, speed second" rule, and it is why the survey's first Inkling commit and
   its `-ub 512` reshape are listed as non-transferable in `SOURCE.md` §5.
4. **A census, always.** Every bit-identical mechanism owes a non-vacuity line, because a matcher that stopped
   matching reads the same text as one that runs (`GREEDY-PURITY.md` §116). `I1` and `I2` exist to stop this being a
   per-item afterthought.
5. **A kill switch that only turns things off.** Default-on where it is measured and beneficial; the variable exists
   for A/B, bisect and debug (`AGENTS.md` → Default-on policy).
6. **Keep the instrument when the item closes.** A refuted item keeps its harness and its numbers, so the next
   session does not re-derive the same "no".

## 2. The register at a glance

| tier | id | item | kind of win | blocks? |
|---|---|---|---|---|
| **A — instruments** | `I1` | a whole-graph, CPU-reference **value oracle per fused pattern** (the half of §116 we do not have) | quality | test TUs only; amendment, ask |
| A | `I2` | a **fusion-liveness census table** per model class / arch / token width, recorded and diffable | quality | repo tooling |
| A | `I6` | **one aggregated "decode paths off"** switch expression for A/B and bisect arms | ergonomics | diagnostic surface |
| A | `I8` | a **long-prompt graph-update robustness arm** (multi-token capture, N repeats) | crash class | none if it passes |
| **B — fusion and launch work** | `I3` | **Inkling 2 decode: a ranked launch census first**, then fold the top bit-transparent items | decode, large | block `0011`; ask |
| B | `I7` | a **small-K matvec shape sweep** at the shapes our own fusions now create | decode tuning | block `0003`; ask |
| B | `I9` | **Qwen4 QSA layer: how many launches does the k-pool write still cost?** | decode | block `0010`; ask |
| B | `I10` | **MoE layer launch census**: is the shared-expert structure still two launches per layer? (may be closed) | decode, uncertain | block `0006`/`0010`; ask |
| **C — needs a decision** | `I4` | **the QSA dense-decode crossover**: gfx1201 is pinned to *dense at every depth* by a constant measured **2026-09-07**; both sides of that comparison have been reworked since (the gfx1151 arm of the same table was already revised 64K → 32K). Re-measure the constant on 1/2/3 devices. The *sparse path* is not the question — the delivery ships it | decode at depth, large | one constant + its record; maintainer |
| C | `I5` | **long-context ubatch memory**: price the relative-position-bias chain in our slab model, then choose an allocator saving or a new op | memory, unlocks prefill at depth | structural; maintainer |

Ordering within a tier is the order to try them in, and the reason `I1`/`I2` sit first is that three of the eight
later items are *bit-identical by construction*, which is exactly the class no text arm can resolve.

## 3. Definition of done, per outcome

* **Win** → the item's own gate is added or extended, `gate-evidence.sh` records the PASS against the release tree,
  the kill switch and its census are catalogued (`ENVIRONMENT.md` / `DIAGNOSTIC.md`, same section numbers), the
  delivery change is cut into the block that owns the code **after the maintainer's go-ahead**, and the item's
  section records the numbers and the tree they were measured on.
* **Refutation** → the numbers and the harness stay in the item's section, the item is marked `CLOSED (refuted)`
  with the reason, and (if it was a claim on our tree) the relevant `INVARIANTS.md` entry is corrected in the same
  change.
* **Needs a decision** (`I4`, `I5`) → stop at the decision. A green ladder, a large measured win, or a finished
  prototype is **not** approval to create, retire or renumber a block (`AGENTS.md` → *Report findings before
  shipping*).

## 4. The hazards this campaign has already paid for, in other campaigns

Recorded here so an item's author does not re-pay them:

* **A fusion that stopped matching is invisible to text.** (§116, `INVARIANTS.md` r383/R05, r411.) Hence `I1`/`I2`
  before any of `I3`, `I7`, `I9`, `I10`.
* **An end-to-end A/B is blind to a kernel that is a small fraction of a step.** The r383 R05 lesson: use an
  *op-level* instrument (`test-backend-ops perf`, a kernel census, a VGPR/LDS read) on the shapes the code serves.
  Every item in tier B owes this, not a `llama-bench` delta.
* **A dispatch change is not bit-identical even at constant `ncols`** — `ncols1` feeds `ntiles_x` →
  `blocks_per_wave` → `pick_parallel_blocks`, so the number of partial KV blocks moves. If `I4` ever changes a
  dispatch, it is a `gate-prefill-logits.sh --family-switch` item with a same-kernel control, not a "same ncols"
  item.
* **A shape rule is only right for a region.** `I7` is the band-uniformity rule (`GREEDY-PURITY.md` §118): a win at
  7..8 columns belongs in a band-uniform knob, never in where the MMVQ/MMQ boundary falls.
* **A per-start difference is the library, not the change.** Any fresh-process comparison in these items needs
  `ROCBLAS_USE_HIPBLASLT=0` on that run only (§44), and a MoE arm pins the residency prior.
* **`/tmp` is tmpfs.** Any base or dump an item produces goes to `~/.cache/rdna-boosts/`.

## 5. What this campaign will not do

* It will not apply, check out, port, diff-apply, or vendor any part of the surveyed branch. `SOURCE.md` exists so
  the reading is *filed*, not so the tree is *borrowed*.
* It will not quote the surveyed branch's tok/s as our result, our baseline, or a target.
* It will not take a fusion that changes the numerics without its own KLD point (the survey ships two; `SOURCE.md`
  §5 names them).
* It will not relax an existing test tolerance to make a fused arm pass. The survey did that once, defensibly, on its
  own oracle; our oracle is equivalence to the unfused chain, so the situation does not arise and must not be
  manufactured.
* It will not touch a block — create, retire, renumber, or move a feature across a boundary — without the
  maintainer's explicit approval, and a tier-B item's "win" is not that approval.

## 6. Credit, if an item ever lands

The items are derived questions, so nothing here is owed on the strength of the reading alone. If an item lands and
its *design* reproduces a specific mechanism or diagnosis that came from the surveyed branch, the credit register
gets a row in the delivery's own form (`CONTRIBUTORS.md`, `register` or `suggested` — a layer block rarely earns a
trailer; `AGENTS.md` → *Credit for external contributions*) and `scripts/check-credit.sh` enforces the mechanical
half. The decision is the reviewer's, and it is recorded at the landing, not here.
