# CAMPAIGN — re-base the r545 delivery set onto the 2026-12-16 upstream snapshot, by ping-pong ladder

**Status:** OPEN, opened 2026-12-16 (`WORKLOG.md` 261216.008). Owner: the maintainer.
**Branch:** delivery repo work is on `rebase-261216` (keep `main` stable; merge back at the very end).
**Supersedes — as a PROCEDURE — `archive/work/upstream-rebase-261206/`.** That campaign produced the r450
re-cut at `8e821c729` and is closed; its `TRAPS.md`, `PROCEDURE.md`, `DECISIONS.md` and `HOP-PLAN.md` remain
the record of *its* climb. Its traps are binding and are referenced from [`TRAPS.md`](TRAPS.md) here, not
re-derived.

---

## 0. THE DIRECTIVE — the maintainer's standing instruction, binding on every step

The delivery diverges from upstream deliberately in a long list of areas — kernel fusion, BF16, adaptive MTP,
tensor split, hybrid all-reduce, chunked GDN, flash attention, MMQ quant types, host-resident MoE, qwen4exp,
streaming KV and more — and on essentially none of them is upstream's version expected to be faster or more
numerically correct. **Where they disagree, the delivery wins unless a measurement says otherwise.** The goal
is a **functional union** of the feature set that preserves the delivery's performance and numeric properties.

The delivery is an overlay built to co-exist. Where two competing scheduling sites exist, make **one** union in
which the delivery's approach has priority, and use upstream's feature only where the delivery has no
functional equivalent.

**Dropping delivery code is never a resolution on its own — stop and ask first.**

### 0.1 THE DIRECTION — the one rule that decides every conflict

> **We are ADDING upstream's new features to the delivery. We are not replacing the delivery's features
> with upstream's.**

This is the rule the abandoned 261129 campaign failed on, not its tooling: it kept re-expressing the delivery's
mechanisms in upstream's idiom until upstream's code stood where the delivery's had been, and one such
substitution cost up to **8×** on attention-heavy prefill while every text hash, the FA op matrix, the
prefill-KLD gate and the whole gate ladder stayed green (`archive/work/upstream-rebase-261130/TRAPS.md` T-30).
Operationally:

1. **Union beats choice — and union is the answer for ~90 % of conflicts.** Second matcher, second arm,
   widened signature with a default, guarded branch, extra table row, new enum value: keep both. A real
   *choice* exists only where the two cannot coexist in one translation unit — and then keep the delivery's
   mechanism and add upstream's **capability** to it (`PROCEDURE.md` §0).
2. **A delivery override is presumed load-bearing.** The burden of proof is on the removal, and the evidence
   bar is `AGENTS.md` rule 13: an **op-level** read on the shapes the code serves (`test-backend-ops perf`, a
   kernel census, a VGPR/LDS read) — never an end-to-end `llama-bench`, never a gate ladder.
3. **Never resolve a region wholesale** (`--ours` / `--theirs` on a file, a whole-file `merge-file` take, or
   "take upstream's version and re-apply our diff"). Enumerate the differing lines and classify each:
   `added upstream capability` · `union` · `decision D3xx`.
4. **BF16 is a first-class requirement**, not a tradable optimisation. Native BF16 K/V *and* BF16 arithmetic
   are both in scope. This delta adds upstream BF16 work in several places — union it with the delivery's, do
   not let an upstream BF16 guard narrow a delivery BF16 path.
5. **Anything unmeasurable here is OWED, never assumed.** Keep the delivery code, record the owed A/B in the
   ledger and `TODO.md` (ask first per `AGENTS.md` rule 16), and say so.

### 0.2 The guard that makes rule 0.1 mechanical

A replacement is invisible to a green build, an identical text hash and a passing gate ladder. So it is
detected by a name set instead, at **every hop**:

```bash
archive/work/upstream-rebase-261216/tools/preserve.py \
    --before <prev upstream point> <prev carry tip> \
    --after  <this upstream point> <this carry tip>
```

It extracts the delivery's owned surface from `git diff <upstream> <carry>` — environment variables, added
files, `#define`s, CLI options, FA quant instances — and **fails** if any FUNCTION the previous point carried
has disappeared. **A `LOST` line is a stop, not a warning.** `RENAMED` is tolerated only when reachability is
proved; `UNREACHABLE DEAD WEIGHT` is a cleanup, not a loss.

---

## 1. The two reference points

| what | where | value |
|---|---|---|
| the delivery set being re-based | `release.json` | **`v20-8e821c729-r545`**, 21 default blocks (20 official `0000`–`0019` + temporary `0300`), 0 optional, tip `5c0a68813`, tree `263860adbb3ed340387c919573c44a448387682d` |
| the old base | `release.json.base` | **`8e821c729`** (2026-12-06) |
| the new upstream snapshot | `~/llama.cpp` `origin/master` (the personal fork's mirror of `ggml-org/llama.cpp`) | **`c4b6890f8`** (2026-12-16) |
| **the upstream delta to carry** | `git log --reverse 8e821c729..c4b6890f8` | **348 commits**, 1 535 files, +243 228 / −36 857 |
| files the delivery touches | `git diff --name-only 8e821c729 5c0a68813` | **1 443** |
| **files both sides touch** | intersection, [`CONFLICT-MAP.tsv`](CONFLICT-MAP.tsv) | **146** |
| **upstream commits that collide** | at least one of those 146 | **201 of 348** |
| **wholesale-merge conflicts** | `git merge-tree --write-tree 5c0a68813 c4b6890f8` | **53 content + 2 modify/delete** (`fusion.cu`/`fusion.cuh`), [`work/wholesale-merge-conflicts.txt`](work/wholesale-merge-conflicts.txt) |

Re-derive all of it with [`tools/scope.py`](tools/scope.py). The ordered hop split is
[`HOP-PLAN.md`](HOP-PLAN.md) / [`HOP-PLAN.tsv`](HOP-PLAN.tsv).

**Conflict density — the top shared files** (full list in `CONFLICT-MAP.tsv`):

| file | delivery blocks | upstream hits |
|---|---|---:|
| `tests/test-backend-ops.cpp` | `0000,0001,0004,0006,0007,0010,0012` | 54 |
| `ggml/src/ggml-vulkan/ggml-vulkan.cpp` | `0000` | 31 |
| `ggml/src/ggml-cuda/fusion.cu` | `0011` (**deleted by delivery**) | 18 |
| `src/llama-context.cpp` | `0000,0001,0012,0013,0016,0019,0300` | 14 |
| `ggml/src/ggml-sycl/ggml-sycl.cpp` | `0000` | 14 |
| `ggml/src/ggml-cuda/ggml-cuda.cu` | 17 blocks | 13 |
| `src/llama-moe-cache.cpp` | `0003,0300` | 10 |
| `tools/server/server-context.cpp` | `0000,0016,0018` | 10 |
| `src/models/qwen4exp.cpp` | `0000,0007,0010,0012,0014,0016` | 7 |
| `ggml/src/ggml-cuda/common.cuh` | 7 blocks (**upstream splits it**) | 6 |

---

## 2. The three named risks for this delta

### (a) Block `0301` — already retired, verify it stays retired

`0301` (Qwen4, upstream PR #33626) was retired at the **previous** re-base (r444,
`archive/work/upstream-rebase-261206/DECISIONS.md` D201): its two `qwen4exp.cpp` adaptations were ported into
block `0010`, a `patches/FILE-SET-RETIREMENTS.tsv` row was added, and `release.json` has carried
`n_temporary: 1` (only `0300`) since. **There is no `0301` in `patches/` today.** This campaign's job on that
front is to confirm it stays retired and that upstream's new Qwen4 work merges into block `0010` / the
delivery's `qwen4exp.cpp` (risk (c)), not to delete a block again.

### (b) Upstream's MoE cache stays separate from the delivery's

Upstream's host-side expert cache (`src/llama-moe-cache.cpp`, now +1 791/−167 across 10 commits in this delta,
including pipelined direct I/O and the new "scratch space as MOE cache during decode") is a **different engine**
from the delivery's CUDA-side slab/expert cache (`ggml/src/ggml-cuda/moe-expert-cache.{cu,h}`, block `0008`).
**Two engines stay two engines** (`DECISIONS.md` D302, carried from D202): keep upstream's engine whole and
separate; `--moe-cache-mib` stays default off so upstream's engine is dormant and the delivery's CUDA cache is
the primary default path; do not route the delivery's expert access through it, share its residency policy, or
let it change `-lme`/`--host-experts` placement. The delivery's own two adaptations to upstream's file
(`llm_split_mode_is_tensor_like(model.split_mode())` for `-sm relaxed-tensor`, and the `GGML_OP_RESHAPE`
cross-check on `sel`) must survive. Watch also `b3f8560b5` ("Optimize MUL_MAT_ID for MOE cache") which touches
the CUDA matmul path — inspect carefully whether it is upstream's engine's internals or a delivery-path
interaction.

### (c) `qwen4exp` deep changes: delivery wins, measure genuine additions

Upstream touches `src/models/qwen4exp.cpp` in 7 commits and rewrote parts of the qwen4 family; the delivery
rewrote the file heavily (+2 757/−403). Key upstream commits to watch: `218c576c8` (fused QKV fix),
`d820375bd` (`ggml_conv_2d_dw_direct` for the PLE conv — collides with the delivery's PLE conv fold),
`d521ac526` (QSA attention through K/V row lists), `60322a5cc` (hc norm on layer device), `e80a04cbb`
(hc_pre weights inside kernel), `b046a8d2d` (Hadamard-folded weights), `6d44fea7e` (Dflash2 support),
`e24105dc9` (Qwen4 DFlash draft vocabulary export), `c0c90515a` (sanity checks). **The default is the
delivery's work**; upstream changes that are genuine additions to a shape are adopted only on an op-level /
four-axis measurement (the D203 method of the last campaign), never because they are upstream's.

---

## 3. What stops the climb — the maintainer's gates

Stop, write it up, and **ask** before continuing, when a conflict would:

* delete, stub or disable a delivery arm, knob, `#define`, kernel, instance or file;
* change which mechanism owns a scheduling site, a fusion, or a residency decision;
* create, renumber, delete or merge a delivery block (`AGENTS.md` rule 14);
* accept an upstream implementation *in place of* a delivery one, for any reason short of an op-level
  measurement;
* reconcile `qwen4exp`, the MoE caches, the fusion dispatcher or the `common.cuh` split contrary to D302/D303.

Ask the three questions in [`PROCEDURE.md`](PROCEDURE.md) §0 on every such conflict. If the answer is
"measure it", keep both arms and record the owed measurement in the ledger — never silently pick.

---

## 4. Layout of this campaign

| file | job |
|---|---|
| **this file** | charter: direction, reference points, the three named risks, the stop gates |
| [`PROCEDURE.md`](PROCEDURE.md) | command-level manual for **one hop**; the three-questions rule; the guard |
| [`HOP-PLAN.md`](HOP-PLAN.md) | the 12 pre-computed hops over the 348 commits, each with its expected risk |
| [`HOP-PLAN.tsv`](HOP-PLAN.tsv) | machine-readable hop map (ordinal, sha, overlap, subject) |
| [`CONFLICT-MAP.tsv`](CONFLICT-MAP.tsv) | the 146 shared files × delivery block × upstream commits |
| [`TRAPS.md`](TRAPS.md) | carried-forward traps + the new ones this delta will meet |
| [`DECISIONS.md`](DECISIONS.md) | D301/D302/D303 and anything the climb opens |
| [`LEDGER.md`](LEDGER.md) | one row per hop: range, tree, conflicts, resolutions, guard result, gates run |
| [`HANDOFF.md`](HANDOFF.md) | **read this first in a new session** — where the climb is and what is next |
| `tools/` | `hop.sh` (carry one hop, stop at first conflict), `preserve.py` (the guard), `scope.py` (regenerate maps) |
| `work/` | per-hop scratch (conflict dumps, A/B records); not part of the delivery |

---

## 5. The session protocol

One session = one or more **hops**. A hop = carry upstream commits → resolve → build → guard → re-cut if the
hop is a structural stop → record (`PROCEDURE.md`).

**Start of every session:**

1. `git -C ~/llama.cpp status` must be clean and no merge/cherry-pick in progress.
2. Read [`HANDOFF.md`](HANDOFF.md) — it names the current hop and the exact next action.
3. Read the `LEDGER.md` rows for hops already done, so a resolution is not re-derived.

**End of every session, without exception:**

1. Record the hop in [`LEDGER.md`](LEDGER.md) — range, carry tree, per-file conflicts, every resolution and its
   class, guard verdict, gates run and verdicts.
2. Rewrite [`HANDOFF.md`](HANDOFF.md) so the next session starts cold without inference.
3. Any open question to `DECISIONS.md`; any owed measurement to the ledger **and** `TODO.md` (ask first).
4. `git -C ~/llama.cpp status` clean, no merge in progress.
5. Commit the campaign records on the delivery repo's `rebase-261216` branch.

**Validation at the end of every hop.** A hop owes the `all` build, the coherence arm, the guard, and the
per-hop gate ladder of `PROCEDURE.md` §5.1 (every PASS recorded with `scripts/gate-evidence.sh record --tree
<tree>`). The gate ladder runs at the end of EVERY hop, starting at HOP-1.

---

## 6. The end state

`release.json` re-cut at `c4b6890f8` (or whatever `master` has become), the block set applied strictly with
`validate-set.sh` green, `check-block-closure.py` at the ratchet or better, `check-rung-file-sets.py` green or
explained by decision rows, `preserve.py` green at the final point with every delivery function present, the
full `MANIFESTS.md` release ladder green, `optional/` (currently empty) reconciled, fork refresh and container
verification per policy. A re-cut is **not** a release: no tag, no fork push, no image publish until the
campaign reaches the final tip and the maintainer approves.
