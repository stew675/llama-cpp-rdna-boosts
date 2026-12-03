> **ARCHIVED 2026-12-03 — closed; this is not an open `wip/` campaign any more.**  The ladder was carried to
> `A262` and then stopped being the method: the r400 re-base carried the layer set onto `81a22ceb7` as 19
> patches and compared the resulting tree against this campaign's `carry` oracle, which is the artifact the
> ladder existed to produce (`v18-81a22ceb7-r400`).  `LEDGER.md` (to `A262`), `DECISIONS.md`
> (`D102`-`D112`), `TRAPS.md` and `recut-tools/` are the record of the hops and of the two re-cut findings the
> probe left.  The status line below is the state on the day it was parked.

# CAMPAIGN — re-base the r383 delivery set onto the 2026-11-30 upstream snapshot, by ping-pong ladder

**Status:** OPEN, starting 2026-11-30 (`WORKLOG.md` 261130.003).  Owner: the maintainer.
**Supersedes — as a PROCEDURE — both earlier re-base campaigns** (`wip/upstream-rebase-261129/`, PARKED at
R09 and abandoned, and `wip/upstream-rebase-r383-restructured/`, which never started).  Neither is climbed
again.  They are kept **for their trap lists and their measured mechanism facts only** — see
[`TRAPS.md`](TRAPS.md).  **Do not copy their method.**

---

## 0. THE DIRECTIVE — the maintainer's standing instruction, binding on every step

Stated in substance (the record paraphrases decisions; it does not quote them — see `AGENTS.md` →
*Editing the docs*).  The delivery repo diverges from upstream on purpose in a long list of areas — kernel
fusion, BF16, adaptive MTP, tensor split, hybrid all-reduce, chunked GDN, flash attention, MMQ quant types,
host-resident MoE, qwen4exp, streaming KV and more — and on essentially none of them does the maintainer expect
upstream's version to be faster or more numerically correct.  Where the two disagree, **the delivery's behaviour
wins** unless a measurement says otherwise.

The goal is a **functional union of the feature set** that keeps the delivery's performance and numeric
properties.  The delivery is an overlay that has been built to co-exist; where two competing scheduling sites
exist, make **one** union in which the delivery's approach has priority, and use upstream's feature only where
the delivery has no functional equivalent.  **Dropping delivery code is never a resolution on its own — ask
first.**

The ladder procedure the maintainer set for the campaign, again in substance:

1. Start from a pristine delivery tree with the whole set applied.
2. Fast-forward upstream commits one at a time until a conflict appears that cannot be resolved in a few lines.
3. Move a pristine upstream branch up to the commit where that conflict happens.
4. Apply the delivery patches one at a time onto it, resolving at each application.
5. Validate every delivery feature.
6. When everything is green, re-cut the set at the new baseline and commit.
7. If the tip is not reached yet, go back to step 2.

### 0.1 THE DIRECTION — the one rule that decides every conflict

> **We are ADDING upstream's new features to the delivery.  We are not replacing the delivery's features
> with upstream's.**

The abandoned campaign failed **on this rule**, not on its tooling: it kept re-expressing the delivery's
mechanisms in upstream's idiom until upstream's code stood where the delivery's had been, and one such
"cleaner" substitution cost up to **8×** on attention-heavy prefill while every text hash, the FA op matrix,
the prefill-KLD gate and the whole gate ladder stayed green (`TRAPS.md` T-30).  That is what this campaign
must not repeat.

Operationally, the rules this campaign runs on:

1. **Union beats choice — and union is the answer for ~90 % of conflicts.**  A second matcher, a second arm, a
   widened signature with a default, a guarded branch, an extra table row, a new enum value: keep both.  A
   real *choice* exists only when the two cannot coexist in one translation unit — and then the delivery's
   mechanism is kept and upstream's **capability** is added to it (`PROCEDURE.md` §0).
2. **A delivery override is presumed load-bearing.**  The burden of proof is on the *removal*, and the
   evidence bar is `AGENTS.md` rule 13: an **op-level** read on the shapes the code serves
   (`test-backend-ops perf`, a kernel census, a VGPR/LDS read) — never an end-to-end `llama-bench`, never a
   gate ladder.
3. **Never resolve a region wholesale** (`--ours` / `--theirs` on a file, a whole-file `merge-file` take, or
   "take upstream's version and re-apply our diff").  Enumerate the differing lines and classify each:
   `added upstream capability` · `union` · `decision D1xx`.
4. **BF16 is a first-class requirement**, not an optimisation to trade.  Native BF16 K/V *and* BF16 arithmetic
   are both in scope (`TRAPS.md` T-32).
5. **Anything unmeasurable here is OWED, never assumed.**  Keep the delivery code, open a `TODO` row, and say
   so in the ledger.  (No RDNA3_0/RDNA2/NVIDIA box is attached to this campaign.)

### 0.2 The guard that makes rule 0.1 mechanical

A replacement is **invisible** to a green build, an identical text hash and a passing gate ladder — which is
why the abandoned campaign did not notice its own.  So a replacement is detected by a name set instead:

```
wip/upstream-rebase-261130/preserve.py --before <upstream_before> <carry_before> \
                                       --after  <upstream_after>  <carry_after>
```

It extracts the delivery's owned surface from `git diff <upstream> <carry>` — **484 environment variables,
365 added files, 154 `#define`s, 13 CLI options, 261 FA quant instances** at campaign start — and **fails** if
any FUNCTION the previous point carried has disappeared.  A dropped kernel goes with its `#define`; a dropped
knob goes with its `getenv`; a dropped instantiation is a dropped kernel.  Negative-controlled 2026-11-30, and
re-controlled 2026-11-30 for the typed-instance port: the FA instance surface is now read from the
`DECL_*_CASE(...)` lines in the TUs' **content** (`kind:shape[:type_K:type_V]`) instead of from their file
names, so a REGROUPED or renamed instance TU (D104's per-(head,type) → per-(pair) files) is reported as
RENAMED, not LOST, while a genuinely vanished kernel (the negative control removes one pair TU) still fails
with its 12 lost instances.  A renamed declaration macro is named in the script's `RENAMED_DEFINES` table with
its successor and the decision that made the rename — a delivery KNOB is never renamed away without one.

**Run it at every hop.  A `LOST` line is a stop, not a warning.**  A `RENAMED` line is not a failure, but it
is not free either: the tool only prints it once it has PROVED the rename reachable — for an FA instance that
its family's host select can still produce its type pair, for a renamed macro that its successor is really in
use in the tree.  A rename nothing can reach is reported `LOST`, which is the point of the check.  Reachability
is judged at **both** points, so the tool also names the dead weight: an instance that was never reachable at
either point (the delivery's 12 `f8_e4m3` tile TUs) is reported for **removal**, not preserved, and removing it
reads as a cleanup rather than a loss.

### 0.3 The two things that must never happen

* **Never stub a delivery mechanism to make a build go green** (the transport selector, the fill probe, the
  slab/arena, the FA loader).  A stub trades exactly the throughput the delivery exists to protect.
* **Never drop a delivery arm because upstream "does it now".**  Upstream landing a feature is *item 0 of the
  decision list*, not an answer.  Ask first (`AGENTS.md` → *Report findings before shipping*).

---

## 1. The two reference points this campaign moves between

| what | where | value at campaign start |
|---|---|---|
| the delivery set being re-based | `release.json` | `v18-919794500-r383`, 19 default blocks (18 official + `0300`), tree `585cce84e` |
| the old base | `release.json.base` | **`919794500`** (2026-11-19) |
| the new upstream snapshot | `~/llama.cpp` `master` (ff'd to `origin/master`, the personal fork's mirror of `ggml-org/llama.cpp`) | **`81a22ceb7`** (2026-11-30) |
| the upstream delta to carry | `git log 919794500..81a22ceb7` | **269 commits**, 1 285 files, +124 502/−44 349 |
| files the delivery touches | `git diff --name-only 919794500 rebase-261130/carry` | 587 |
| **files both sides touch** | intersection | **146** |
| **upstream commits that collide** | at least one of those 146 | **148 of 269** |

Re-derive all of it with [`scope.sh`](scope.sh) — never quote these numbers after the snapshot moves.
The full ordered collision list is [`CONFLICT-MAP.tsv`](CONFLICT-MAP.tsv); the per-block surface is
[`BLOCK-SURFACE.tsv`](BLOCK-SURFACE.tsv); the reading of both is [`SCOPE.md`](SCOPE.md).

**A note on the size.** 269 commits and 146 shared files is not a "re-base"; it is a *merge of two
codebases that both moved*.  The old campaign died of exactly this — it tried to re-derive the whole
union in one upward pass and lost the tree's placement.  The ping-pong exists so that each hop carries
**one upstream step at a time** and the patch set is re-cut **only at the points where the union has to be
re-decided**.

---

## 2. The mechanism — two phases, three branches, one oracle

### Phase A — CARRY (the user's steps 1-2)

`rebase-261130/carry` starts as the pristine r383 delivery tree (`f584ff670`, tree `585cce84e` =
`release.json.tree`) and upstream `master`'s commits are merged into it **one commit at a time, in order**:

```
git merge --no-ff <upstream commit>          # clean -> next commit
git merge --no-ff <upstream commit>          # a few lines -> resolve, commit, next commit
git merge --no-ff <upstream commit>          # STRUCTURAL -> see below
```

This is cheap: most of the 121 non-colliding commits merge clean, and the colliding ones are usually one
table entry, one enum value or one guard (`TRAPS.md` T-1 is the archetype: upstream adds a parameter-table
row, the delivery keeps its own table — add the row).

**When a merge is structural, do NOT abandon it.**  Resolve it on `carry` by hand, *once*, at merge
granularity — that is the finest-grained place the decision lives.  Then re-cut (§Phase B) **with that
resolved merge as the oracle.**  This is the single most important idea in the campaign: the hard decision
is made once, and the re-cut is then a *mechanical re-attribution* of an already-known-good tree.

### Phase B — RE-CUT (the user's steps 3-6)

```
git checkout -B rebase-261130/recut <stop commit P>      # pristine upstream, no delivery code
git am -3 ../../llama-cpp-rdna-boosts/patches/0000-*.patch   # then 0001 ... 0017, then 0300
```

One block at a time, resolving each block's conflicts **against the oracle**:

> **THE TREE ORACLE.**  Let `T` = `git rev-parse rebase-261130/carry^{tree}` at the resolved stop commit P.
> The re-cut is finished when `git rev-parse rebase-261130/recut^{tree}` **equals `T` exactly.**
> `git diff T` must be empty.

That converts "resolve the same union twice" into "distribute a known tree over 19 layers".  Where a block
conflicts, the answer is already computed at file level; the only judgement left is *which block owns which
hunk* — and that is answered by the layer map (`wip/patch-restructure/LAYER-MAP.md` §3/§4) plus
`check-block-closure.py`.  Files that fail to apply at all are taken from `T` and then trimmed back into
the block that owns the code.

Then, in this order (each one is a gate on the re-cut, not a formality):

1. **tree == T** (byte equality; the primary oracle);
2. **block closure == 0** — `python3 scripts/check-block-closure.py` (the r383 restructure's property; it
   read **0** at campaign start and must survive the re-cut);
3. **file-set reconciliation** — `scripts/check-rung-file-sets.py` on the set, with a
   `patches/FILE-SET-RETIREMENTS.tsv` decision row for every *deliberate* disappearance;
4. **build** the set (`~/bin/build-llama-rocm`, the `all` profile) — one build of the set, never per-block;
5. **validate** to the hop's tier ([`PROCEDURE.md`](PROCEDURE.md) §5);
6. **re-cut the artifacts** — `scripts/make-patches.sh`, `scripts/make-release.sh`, `scripts/validate-set.sh`,
   then commit.

### Phase C — RESUME (step 7)

`rebase-261130/carry` is reset to the re-cut tip (its tree is `T`, so the branch content is unchanged — only
its base moves), and Phase A resumes from **P+1**.  The patch set is now cut at P, so the next hop's
conflicts are only the ones P+1.. introduced.  That is the ping-pong: **the ladder's expensive rung is paid
only at the points where the union is genuinely re-decided.**

### The branches

| branch (in `~/llama.cpp`) | role | invariant |
|---|---|---|
| `master` | pristine upstream mirror, ff'd to `origin/master` | **never** carries delivery code |
| `rebase-261130/carry` | pristine delivery tree + upstream commits merged in, one at a time | tree at any commit is a *valid delivery tree*; it is the oracle |
| `rebase-261130/recut` | pristine upstream at P + the 19 blocks applied in order | tree must equal `carry`'s tree at P |
| `rdna-boosts` | the released fork branch (untouched until a release is cut) | == `release.json.tip` |

A re-cut is **not** a release.  `rdna-boosts` is force-pushed, the container images are published and
`WORKLOG.md` gets its release entry only when the campaign reaches the *final* tip and the full gate ladder
is green.

---

## 3. What counts as a STRUCTURAL stop (the definition the ladder runs on)

A phase-A merge is **structural** — stop carrying, resolve it as a decision, then re-cut — when any of:

* **(S1) Mechanism replacement.**  Upstream replaced the mechanism the delivery re-expresses itself on
  (the FA data loader, the GDN state model, the fusion dispatcher, the async-input ring, a quant-scale
  representation).  The two cannot both be "the" mechanism, so a decision is owed.
* **(S2) No home.**  The refactor leaves a delivery arm with nowhere to live — its call site, its predicate
  or its instantiation set no longer exists.
* **(S3) Deletion pressure.**  Any resolution would delete, stub or disable a delivery arm.
* **(S4) Breadth.**  More than ~20 conflicted hunks, or >3 files with *semantic* (non-adjacent) conflicts, or
  a conflict inside a file the delivery rewrote wholesale (the slab/arena, the FA loader, `mmb.cu`, the
  fusion dispatcher).
* **(S5) Unmeasurable arm.**  The resolution needs an A/B that cannot be run on this box to choose between
  two arms.  (Keep both, record the debt, **do not stop the ladder** — this one is a `TODO` row, not a hop.)
* **(S6) Upstream owns the seam.**  The delivery's seam line is gone and the behaviour must be re-placed
  inside a function that no longer has the same shape.

Anything else — a table row, an enum value, a renamed parameter, a moved `#include`, a new `bool` argument
with a default, a new `GGML_TYPE` in a switch, a doc line — is **mechanical**: resolve in-rung, record one
line in the ledger, continue.

**When in doubt which side of the line you are on, ask.**  A five-line question costs a minute; a wrong
in-rung decision costs a hop.

---

## 4. "Done" — the campaign's exit criteria

1. `rebase-261130/carry` is at the upstream tip (`81a22ceb7` or whatever `master` has become), and every
   upstream commit is an ancestor of it.
2. `rebase-261130/recut` at the same base carries the 19 blocks in order, with **tree equality** to `carry`.
3. `patches/` regenerated from that chain; `release.json` regenerated by `make-release.sh`; `validate-set.sh`
   green on a fresh tarball; closure **0**; file-set reconciliation clean (or with decision rows).
4. The **full** `MANIFESTS.md` release ladder green on gfx1201, every delivery arm shown to **fire**
   (a census line, not merely to compile), and the prefill-logit KLD inside its limit.
5. Every *retired* delivery item has a maintainer decision, a `TODO` row, or a measured A/B — nothing is
   silently gone.  `CONTRIBUTORS.md`, `patches/README.md`, `INVARIANTS.md`, `ENVIRONMENT.md` /
   `DIAGNOSTIC.md`, `WORKLOG.md` all updated by the release step.
6. `optional/` re-cut onto the new tree + `gate-optional-build.sh`; the fork branch refreshed
   (`fork-refresh.sh --build --gates --push`); the off-host container build verified with `--verify-only`.

---

## 5. Files in this campaign

| file | what |
|---|---|
| `README.md` | this — the directive, the direction rule, the procedure, the structural-stop definition, done criteria |
| [`PROCEDURE.md`](PROCEDURE.md) | the command-level operating manual: the three conflict questions, the hop loop, the re-cut recipe + tree oracle, validation tiers, ledger row format, recovery |
| [`COLD-START.md`](COLD-START.md) | how a new session resumes in five minutes, plus the "this looks broken but is not" table |
| [`SCOPE.md`](SCOPE.md) | the measured census, the ordered collision map read out, the per-block surface, the nine structural hot spots |
| [`CONFLICT-MAP.tsv`](CONFLICT-MAP.tsv) | generated: every colliding upstream commit with its ordinal, date, file count, delta |
| [`BLOCK-SURFACE.tsv`](BLOCK-SURFACE.tsv) | generated: per block, the files it shares with the upstream delta and that file's upstream churn |
| [`scope.sh`](scope.sh) | regenerates both TSVs (read-only; no branch, no build, no GPU) |
| [`preserve.py`](preserve.py) | **the direction guard** — fails a hop that loses an owned delivery name (§0.2) |
| [`TRAPS.md`](TRAPS.md) | the trap list — carried from the abandoned campaign **as traps only**, plus the measured mechanism facts that must not be re-derived |
| [`DECISIONS.md`](DECISIONS.md) | the decision register (`D100`+; the old campaign's `D1`-`D17` are cited as *evidence*, never as rulings) |
| [`LEDGER.md`](LEDGER.md) | the hop ledger: one row per merge step / re-cut / validation, newest at the bottom |

## 6. Related campaign documents this one does NOT duplicate

* `wip/patch-restructure/LAYER-MAP.md` — **which layer owns what**, and the block numbering.  The re-cut's
  per-hunk attribution question is answered there.
* `wip/patch-restructure/SEAMS.md` — the anchored seam lines and where they live.
* `wip/patch-restructure/ACCEPTANCE.md` — the reference arms, the symbol-set check, the acceptance tests.
* `AGENTS.md` — policy (rules 12, 13, 14, 15 in particular), `MANIFESTS.md` — the gate contract.
