> **ARCHIVED 2026-12-03 — closed unstarted; this is not an open `wip/` campaign any more.**  It was written to
> consume the restructured set and its layer map, and it was superseded before it started: the re-base that
> followed the restructure is `upstream-rebase-261130/`'s climb, delivered at r400.  Nothing here was executed.
> It is kept as the record of the directive and the procedure that were planned.

# CAMPAIGN — re-base the RESTRUCTURED patch set onto the new upstream

**Status:** OPEN, not started. **Blocked by** `wip/patch-restructure/` (T1–T7 must be accepted first: this
campaign consumes the restructured patch set *and* its layer map).

**Supersedes** `wip/upstream-rebase-261129/` as the ladder. That campaign is **PARKED** and becomes the
reference/evidence file — read it, do not climb it.

---

## 0. THE DIRECTIVES — read before touching anything

### 0.1 The standing directive (reproduced verbatim from `HANDOVER-R08.md`/`HANDOVER-R09.md`, and it must be
reproduced in every handover this campaign writes)

> **One of the primary features of the delivery repo is OPTIMIZED NATIVE BF16 SUPPORT for all RDNA3 / RDNA3.5 /
> RDNA4 architectures** (stated in `AGENTS.md` and `INVARIANTS.md`).  The delivery repo exists to **override
> upstream's inefficiencies**.  When rebasing, delivery code may be dropped **only** for something that is
> **functionally AND performance-wise identical**.  Almost always, when the delivery repo has something in it,
> it is there because it performs **up to 3× faster** than the upstream version.  Blindly dropping a delivery
> change without verifying why it exists is precisely the wrong thing to do.

1. **A delivery override is presumed load-bearing.** The burden of proof is on the *removal*.
2. **Prefer a union to a choice.** If both forms can coexist — a second matcher, a second arm, a widened
   signature with defaults, a guarded branch — keep both and let the measurement decide.
3. **Never resolve a region by "take ours" or "take theirs" wholesale.** Enumerate the differing lines;
   classify *union* / *delivery wins (reason)* / *upstream superset (proof)*.
4. **Removal needs an op-level read** on the shapes the code serves (`test-backend-ops perf`, a kernel
   census, a VGPR/LDS read) — not an end-to-end `llama-bench`, and never a gate ladder alone.
5. **If it cannot be measured here, it is OWED — never assumed.** Keep the code, record the debt.
6. **A delivery arm that cannot fire yet is still kept.** Its helpers may belong to a later layer; that is a
   *hoist*, not a deletion.
7. **BF16 is a first-class requirement, not an optimisation to trade away.**

### 0.2 The port-don't-drop rule (this campaign's own directive, from the maintainer)

> **The goal is always to make the delivery patches able to be applied to upstream, and port the delivery
> changes as necessary — not to drop them and replace with upstream.**  Dropping delivery patch changes is
> almost ALWAYS the wrong thing to do.

Concretely, a conflict is resolved by:

1. taking **upstream's structure** (its file, its idiom, its call order);
2. **re-expressing the delivery's behaviour inside that structure**, verbatim where the code allows;
3. keeping any delivery-specific predicate, guard or band rule even if upstream has "better" ones;
4. recording the seam so the *next* re-base is a one-line move (`SEAMS.md` §4).

**The slab/arena system is the canonical example and the test of this rule.** `ggml-cuda-slab.cu`,
`ggml-cuda-arena.cu`, the pool stack, the expert store and the transport region are the delivery's
performance foundation — the thing that lets an APU hold an expert set in one registered region and a discrete
card stream it. **Upstream has no equivalent.** A re-base must never "modernise" them away, never substitute
an upstream allocation path, and never accept a slower layout because upstream's is newer. If upstream's
structure cannot host them, the answer is a seam and a delivery TU — not a deletion.

## 1. Why this campaign runs *second*

Because the restructure gives this campaign an oracle it cannot make for itself: the restructured set is
**bit-identical** to `bin-r382-ref` on an unchanged base, so every behavioural difference after the re-base is
attributable to upstream — not to a semi-random mix of "moved code" and "ported code". The parked campaign
demonstrated the alternative: at R05 a *placement* change cost up to 8× while every gate stayed green, and it
took an op-level A/B to see it.

## 2. What "done" looks like

The restructured patch set applies **strictly, in order, with zero content conflicts** to the new upstream
point, with every upstream touch being an anchored seam line. Where upstream has moved or rewritten a seam's
host function, the work is "re-place the anchor" — and where upstream's *mechanism* has genuinely changed, the
delivery's behaviour is re-expressed inside it, measured, and recorded. The delivery gains no lost symbol
(`ACCEPTANCE.md` §3 symbol-set check) and no changed number outside noise.

## 3. Tasks

### T1 — Fresh pristine reference at the new upstream point  ·  MANDATORY FIRST
Exactly the `wip/patch-restructure/TASKS.md` T1 procedure, but against the **new** upstream commit, and with
one addition: record the **upstream diff summary** (`git log --oneline <old base>..<new base>`, file-level
counts) so the campaign starts with a scope estimate rather than discovering it rung by rung. Snapshot
`bin-<newrev>-upstream-base` built from *upstream with no delivery patches* (needs `-DGGML_HIP_NO_VMM=ON` if
the VMM base blocker still bites — `HANDOVER-R08.md` trap 7).

### T2 — Apply the restructured set and census the damage
`scripts/apply-all.sh` against the new base. Expected outcome: most blocks apply; the failures are *seam
anchors*, not content conflicts — that is the restructure's payoff, and it is measurable: count the hunks
that fail, per layer.

### T3 — Re-place the seam anchors, layer by layer (F0 → F7)
Never reorder. For each failing anchor: find where upstream's function lives now, re-place the one line, build,
and confirm the delivery arm still fires (census arm at `-lv 4`). If an anchor's host function was **split or
renamed**, the seam follows it (`SEAMS.md` §3); if it was **removed**, that is a maintainer finding, not a
silent deletion.

### T4 — Port the genuinely changed mechanisms
Only where upstream replaced a mechanism the delivery re-expressed itself on. For each: measure upstream's
version and the delivery's **at op level on the shapes the code serves**, keep the faster, and record both
numbers. The parked campaign's `DECISIONS.md` is the precedent list (D1/D1a FA loader and BF16 arithmetic,
D2 one dispatcher, D9/D10 matcher merges, D11 mma instantiation model, D14 row-list loader).

### T5 — Gates
The full ladder per `MANIFESTS.md` on gfx1201, plus the reference arms of `ACCEPTANCE.md` §2 (text, BF16 K/V,
q8_0 K/V, GDN, MoE host-expert, prefill-logit KLD, width probe, `MUL_MAT_ID`, FA op count). Every delivery arm
must be shown to **fire** (a census line), not merely to compile: a ported arm that stops firing is the
failure mode this campaign exists to avoid.

### T6 — Release mechanics
`scripts/make-patches.sh` from a canonical fork at the new base, `make-release.sh` (never hand-edit hashes),
`validate-set.sh`, `check-rung-file-sets.py` per rung **and** on the set, `check-block-closure.py` (must be
**zero** — the restructure's property must survive the re-base), `optional/` re-cut +
`gate-optional-build.sh` (gate 47) + `gate-mixed-kv.sh`, the three generated docs
(`scripts/check-gen-docs.sh`), `fork-refresh.sh --build --gates --push` (personal fork only), and the off-host
container build + `--verify-only`.

### T7 — Record
`WORKLOG.md` top entry, `INVARIANTS.md` amendments, `patches/README.md` per-block notes by layer,
`CONTRIBUTORS.md` rows, `wip/CAMPAIGNS.md`, `release.json` via `make-release.sh`, and the zero-tombstone
cleanup of anything the climb orphaned.

## 4. Traps carried forward (all measured in the parked campaign)

1. **`git merge-file` can silently drop one side's hunks.** Always grep every relocated/ported symbol back by
   name; a dropped *definition* behind a surviving call site builds green only by luck.
2. **Signature drift is where the silent bugs live**: parameter order changes, a `bool` return becoming
   `void`, a `static` becoming shared, a default argument present in two declarations.
3. **Positional struct initialisers shift** when a field is inserted mid-struct — append, always.
4. **A `#define` nobody owns** (`GGML_SCHED_STAGE_SLOTS`) compiles only because a comment says "8".
5. **Placement is not free**: an 8× loss can hide behind identical text and an unchanged `llama-bench`.
6. **A gate can be vacuous**: if the arm it tests belongs to a later block, a green reading means nothing.
   Report `fused=0 declined=0` and `error: invalid argument: --host-experts` as *vacuous*, never as pass.
7. **Never stub a delivery mechanism to get a green build** — stubbing the transport selector or the fill
   probe trades exactly the throughput this campaign protects.
