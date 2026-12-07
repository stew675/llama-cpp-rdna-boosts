# CAMPAIGN — re-base the r442 delivery set onto the 2026-12-06 upstream snapshot, by ping-pong ladder

**Status:** OPEN, opened 2026-12-06 (`WORKLOG.md` 261206.008). Owner: the maintainer.
**Progress:** **the climb is COMPLETE and the set is RE-CUT** — HOP-1..HOP-11 closed, **169 of 169** upstream commits
carried, the set cut at `8e821c729` and accepted on **tree equality** (`78c2187e`, deterministic tip `5a982b991`, 18
official + temporary `0300`, both optional artifacts strict with re-anchored producing trees).  `TODO` **#444** was
then repaired on the maintainer's order (`78c2187e` again + `INVARIANTS.md` r445: a cached pool block is released only
when the pool says it is the newest allocation) and `TODO` **#452/#451/#444/D208** are closed.  **PREPARED BUT
STOPPED: no release, nothing tagged, nothing pushed to the fork** (the pause contract in
[`HANDOFF.md`](HANDOFF.md) §2).  Next: **two fix orders** — `TODO` #453 (the `MUL_MAT_ID` capture/replay identity) and
`TODO` #450/D206 (option (b): repair the `share split` criterion); start at [`HANDOFF.md`](HANDOFF.md) §4
(`WORKLOG.md` 261207.004/261207.006).
**Session plan:** a multi-session "ping-pong ladder climb" — see [§5](#5-the-session-protocol).

**This campaign supersedes — as a PROCEDURE — the archived `archive/work/upstream-rebase-261130/`.** That
campaign produced the r400 re-cut and was closed on 2026-12-03; its `LEDGER.md`, `DECISIONS.md`,
`TRAPS.md` and `recut-tools/` remain the record of *its* hops. **Its traps and measured mechanism facts are
still binding and are carried into [`TRAPS.md`](TRAPS.md) here.** Read this file, then `TRAPS.md`, then
`PROCEDURE.md`. Do not climb the 261130 ladder again.

**Why a new campaign and not a continuation.** Three things changed the risk profile of a re-base since
r400, and all three are structural rather than incremental:

1. **Upstream landed the change block `0301` was a back-port of.** `0301` (Qwen4, upstream PR #33626,
   squashed upstream as `74e7f4465`) is now commit #103 of the delta, and upstream has since added **four
   more `qwen4exp` commits**. `0301`'s own message says it is deleted at the next re-base — this is that
   re-base, and the deletion is not a plain delete (see [`DECISIONS.md`](DECISIONS.md) D201).
2. **Upstream grew a MoE expert cache of its own with pipelined direct I/O** (`2ed8d0971`, +471 lines in
   `src/llama-moe-cache.cpp`). The delivery has a *different* MoE cache (the CUDA-side slab engine,
   block `0008`). Two engines must stay two engines (D202).
3. **Upstream reworked `src/models/qwen4exp.cpp` hard**, and that is the file the delivery rewrote most
   heavily (`+2 511 / −394`). One of upstream's changes is a genuine, measurable improvement the delivery
   does not have (D203).

---

## 0. THE DIRECTIVE — the maintainer's standing instruction, binding on every step

Stated in substance; this record paraphrases decisions rather than quoting them (`AGENTS.md` → *Editing
the docs*).

This delivery diverges from upstream deliberately in a long list of areas — kernel fusion, BF16, adaptive
MTP, tensor split, hybrid all-reduce, chunked GDN, flash attention, MMQ quant types, host-resident MoE,
qwen4exp, streaming KV and more — and on essentially none of them does the maintainer expect upstream's
version to be faster or more numerically correct. **Where they disagree, the delivery wins unless a
measurement says otherwise.** The goal is a **functional union** of the feature set that preserves the
delivery's performance and numeric properties.

The delivery is an overlay built to co-exist. Where two competing scheduling sites exist, make **one**
union in which the delivery's approach has priority, and use upstream's feature only where the delivery
has no functional equivalent.

**The maintainer is asked before any delivery code is dropped.** That is a hard gate, not a preference.

### 0.1 THE DIRECTION — the one rule that decides every conflict

> **We are ADDING upstream's new features to the delivery. We are not replacing the delivery's features
> with upstream's.**

This is the rule the earlier abandoned campaign failed on, not its tooling: it kept re-expressing the
delivery's mechanisms in upstream's idiom until upstream's code stood where the delivery's had been, and
one such substitution cost up to **8×** on attention-heavy prefill while every text hash, the FA op
matrix, the prefill-KLD gate and the whole gate ladder stayed green (`INVARIANTS.md` r383; `TRAPS.md`
T-30). Operationally:

1. **Union beats choice — and union is the answer for ~90 % of conflicts.** Second matcher, second arm,
   widened signature with a default, guarded branch, extra table row, new enum value: keep both. A real
   *choice* exists only where the two cannot coexist in one translation unit — and then keep the
   delivery's mechanism and add upstream's **capability** to it (`PROCEDURE.md` §0).
2. **A delivery override is presumed load-bearing.** The burden of proof is on the *removal*, and the
   evidence bar is `AGENTS.md` rule 13: an **op-level** read on the shapes the code serves
   (`test-backend-ops perf`, a kernel census, a VGPR/LDS read) — never an end-to-end `llama-bench`, never
   a gate ladder.
3. **Never resolve a region wholesale** (`--ours`/`--theirs` on a file, a whole-file `merge-file` take, or
   "take upstream and re-apply our diff"). Enumerate the differing lines and classify each: *added
   upstream capability* · *union* · *decision D2xx*.
4. **BF16 is a first-class requirement**, not a tradable optimisation. Native BF16 K/V **and** BF16
   arithmetic are both in scope (`TRAPS.md` T-32).
5. **Anything unmeasurable here is OWED, never assumed.** Keep the delivery code, open a `TODO` row, and
   say so in the ledger.

### 0.2 The guard that makes 0.1 mechanical

A replacement is **invisible** to a green build, an identical text hash and a passing gate ladder. So it
is detected by a name set instead, at **every hop**:

```bash
archive/work/upstream-rebase-261206/tools/preserve.py \
    --before <upstream_before> <carry_before> \
    --after  <upstream_after>  <carry_after>
```

It extracts the delivery's owned surface from `git diff <upstream> <carry>` — environment variables,
added files, `#define`s, CLI options, FA quant instances — and **fails** if any FUNCTION the previous
point carried has disappeared. A dropped kernel goes with its `#define`; a dropped knob goes with its
`getenv`; a dropped instantiation is a dropped kernel. **A `LOST` line is a stop, not a warning.**

---

## 1. The two reference points

| what | where | value |
|---|---|---|
| the delivery set being re-based | `release.json` | **`v18-81a22ceb7-r443`** (re-cut 2026-12-06, `WORKLOG.md` 261206.009), 20 default blocks (18 official + `0300` + `0301`), tip `90075cb0a`, tree `947a2145` |
| the base that set was cut at | `release.json.base` | **`81a22ceb7`** (2026-11-30) -- unchanged by r443 |
| the new upstream snapshot | `~/llama.cpp` `origin/master` (the personal fork's mirror of `ggml-org/llama.cpp`) | **`8e821c729`** (2026-12-06) |
| **the upstream delta to carry** | `git log --reverse 81a22ceb7..8e821c729` | **169 commits**, 824 files, **+146 547 / −74 554** |
| files the delivery touches | `git diff --name-only 81a22ceb7 90075cb0a` | **1 418** (2 171 before r443 retired 753 instance TUs) |
| **files both sides touch** | intersection | **90** at r442; re-measure at r443 |
| **upstream commits that collide** | at least one of those 90 | **92 of 169** |
| **files that conflict in a wholesale merge** | `git merge-tree 97fade180 8e821c729` | **28 content + 1 modify/delete** |

The wholesale-merge count is the campaign's headline good news versus the last attempt: the previous
re-base faced 146 colliding files, this one faces 90, and only 29 of them actually conflict head-on. The
ladder still earns its keep — it keeps each step verifiable and attributable — but it is a *risk*
management tool here, not a rescue.

The per-file map, with which delivery blocks own each conflicting file and which upstream commits touch
it, is [`CONFLICT-MAP.tsv`](CONFLICT-MAP.tsv). Read it before starting a hop that touches a spine file.

**Conflict density per delivery block** (how many of the 29 conflicting files that block touches — a
proxy for how much of the block is in the blast radius):

| block | files | block | files | block | files |
|---|---|---|---|---|---|
| `0000` foundational iface | **22** | `0006` MoE family | 6 | `0012` model/loader/graph | **20** |
| `0001` CUDA scaffolding | 10 | `0007` small kernels | 10 | `0013` MTP draft | 2 |
| `0003` quantize/dispatch | 9 | `0008` expert-cache engine | 4 | `0014` streamed KV | 7 |
| `0004` FA family | 7 | `0009` TQ ternary | 1 | `0015` UMA GTT store | 1 |
| `0005` GDN family | 3 | `0010` qwen4exp hc | 6 | `0016` server admission | 9 |
| | | `0011` fusion extension | 6 | `0300` relaxed-tensor | 1 |
| | | | | `0301` Qwen4 (**retires**) | 1 |

`0000` and `0012` dominate because they carry the delivery's *iface surface* (op/subtype enum values,
graph/context extensions) that every upstream hunk next to it perturbs. Expect the T-1 archetype —
"upstream adds a row, the delivery keeps its own table" — to be the bulk of the mechanical work.

---

## 2. The three things the maintainer named, and what this campaign does about each

### (a) Block `0301` (Qwen4) must be resolved and retired

Upstream `74e7f4465` is commit **#103** of the 169 and is byte-for-byte the same PR the delivery
back-ported. `0301` therefore **retires**, and it is the only block that may disappear without a
retirement row beyond the one this campaign writes.

**It is not a plain delete.** The delivery's `0301` carries two hand adaptations inside
`src/models/qwen4exp.cpp` that exist *because* the delivery restructured that file:

* upstream's dense branch `return`s early, safe only because upstream creates the `nextn` tensors outside
  its `load_block` — on the delivery's model class that early return silently drops the shared-loop MTP
  head, so the delivery falls through to it;
* `n_ff_exp` keeps the delivery's `std::max<int64_t>(n_expert_used, 1)` guard.

Both must be **ported down into the layer that owns `qwen4exp.cpp` (block `0010`)** before `0301` is
deleted, and the retirement is then proved by the file-set reconciliation
(`scripts/check-rung-file-sets.py`) plus a Qwen4-35B-A3B greedy-text arm. Detail and the exact check:
[`DECISIONS.md`](DECISIONS.md) **D201**.

### (b) Upstream's MoE cache direct I/O must stay separate from the delivery's

Upstream `2ed8d0971` adds a **pipelined direct-I/O path to the host-side MoE cache**
(`src/llama-moe-cache.cpp` +471, `llama-mmap`, `llama-model`). The delivery's MoE cache is a **different
engine entirely** — the CUDA-side slab/expert-cache in `ggml/src/ggml-cuda/moe-expert-cache.{cu,h}` with
its in-place band, gather, take-over promise and host pool (block `0008`, `gate-host-pool.sh`).

The delivery touches upstream's `src/llama-moe-cache.cpp` in exactly **two** places, both small:

* `llm_split_mode_is_tensor_like(model.split_mode())` where upstream tests
  `== LLAMA_SPLIT_MODE_TENSOR` — because block `0300` relaxes the tensor split (`-sm relaxed-tensor`);
* a `GGML_OP_RESHAPE` cross-check added for the upstream relaxation of #33133, so a stale `n_used` cannot
  silently re-interpret the `sel` layout.

**Resolution: keep upstream's engine whole and untouched, and re-apply those two adaptations on top.**
Do **not** let the two engines merge, do not route one through the other, and do not "unify" their
residency policy. Detail: [`DECISIONS.md`](DECISIONS.md) **D202**.

### (c) `qwen4exp` deep changes: delivery wins, but measure

`src/models/qwen4exp.cpp` is the collision centre: the delivery rewrote it (`+2 511 / −394`), and five
upstream commits touch it (#33380, #33626, #33702, #33778, #33786). **The default is the delivery's
work.** Two upstream items are not conflicts at all but *genuine additions the delivery does not have*,
and they must be adopted on merit or refuted on a measurement:

* **`a105b1924` (#33702) — MTP `eh_proj` as one matmul over all streams and tokens.** The delivery still
  feeds a 3-D `[2*n_embd, hc, n_tokens]` concat to `build_lora_mm`, which runs as `n_tokens` matmuls of
  `hc` columns each (`src/models/qwen4exp.cpp:1483` at `97fade180`). Upstream reshapes to
  `[2*n_embd, hc*n_tokens]` and issues **one** matmul. This is a shape improvement, not a replacement, and
  it is measurable on the delivery's own graph.
* **`0a069810e` (#33778) — normalise the MTP hidden input over the full `hc*n_embd` width.** Upstream
  reports improved draft acceptance on self-fed draft steps; the GGUF already stores the weight wide, so no
  re-conversion. This is an alignment fix against vLLM/SGLang and lands on the delivery's **adaptive MTP**
  (block `0013`).

Detail and the measurement each owes: [`DECISIONS.md`](DECISIONS.md) **D203**.

---

## 3. What stops the climb — the maintainer's gates

Stop, write it up, and **ask** before continuing, when a conflict would:

* delete, stub or disable a delivery arm, knob, `#define`, kernel, instance or file;
* change which mechanism owns a scheduling site, a fusion, or a residency decision;
* **create, renumber, delete or merge a delivery block** (`AGENTS.md` rule 14);
* accept an upstream implementation *in place of* a delivery one, for any reason short of an op-level
  measurement;
* retire `0301` other than as D201 specifies, or reconcile `qwen4exp` other than as D203 specifies.

The questions to ask, in order, on every such conflict, are [`PROCEDURE.md`](PROCEDURE.md) §0. If the
answer is "measure it", keep both arms and record the owed measurement in the ledger — never silently pick.

---

## 4. Layout of this campaign

| file | job |
|---|---|
| **this file** | charter: direction, reference points, the three named risks, the stop gates |
| [`PROCEDURE.md`](PROCEDURE.md) | command-level manual for **one hop**; the three-questions rule; the guard |
| [`HOP-PLAN.md`](HOP-PLAN.md) | the 11 pre-computed hops over the 169 commits, each with its expected risk |
| [`CONFLICT-MAP.tsv`](CONFLICT-MAP.tsv) | the 29 conflicting files × delivery block × upstream commits |
| [`TRAPS.md`](TRAPS.md) | carried-forwards traps (261130) + the ones this re-base is likely to meet |
| [`DECISIONS.md`](DECISIONS.md) | D201/D202/D203 and anything the climb opens |
| [`LEDGER.md`](LEDGER.md) | one row per hop: range, tree, conflicts, resolutions, guard result, gates run |
| [`HANDOFF.md`](HANDOFF.md) | **read this first in a new session** — where the climb is and what is next |
| `tools/` | `preserve.py` (the guard), `hop.sh` (carry one hop, stop at the first conflict) |
| `work/` | per-hop scratch (conflict dumps, A/B records); not part of the delivery |

---

## 5. The session protocol

One session = one or more **hops**. A hop is: carry upstream commits → resolve → build → guard → re-cut
if the hop is a structural stop → record. [`PROCEDURE.md`](PROCEDURE.md) is the manual.

**Start of every session:**

1. `git -C ~/llama.cpp status` must be clean and the campaign branches must not be mid-merge
   (`TRAPS.md` T-5: a half-resolved merge is the worst state to inherit).
2. Read [`HANDOFF.md`](HANDOFF.md) — it names the current hop and the exact next action.
3. Read the `LEDGER.md` rows for the hops already done, so a resolution is not re-derived.

**End of every session, without exception:**

1. Record the hop in [`LEDGER.md`](LEDGER.md) — range, carry tree, per-file conflict counts, every
   resolution and its class, the guard verdict, the gates run and their verdicts.
2. Rewrite [`HANDOFF.md`](HANDOFF.md) so the next session starts cold without inference.
3. Any *open question* goes to `DECISIONS.md` as an open row; any *owed measurement* goes to the ledger
   **and** `TODO.md`. Never leave either in a chat log.
4. `git -C ~/llama.cpp status` clean, no merge in progress, campaign branches named in `HANDOFF.md`.

**Build discipline** — unchanged from the release flow and non-negotiable:

* one long-lived source path (`scripts/scratch-tree.sh`), because ccache keys on the absolute path
  (`AGENTS.md` → *Build the fork*); a new worktree is a full cold build;
* `HIP_VISIBLE_DEVICES` pinned on every multi-device arm;
* `llama-cli` with `--single-turn`, no `-lv` for a text/hash arm, `-lv 4` for a census arm — `-lv 3` is
  the trap (`AGENTS.md` → *Verify*);
* everything that can block goes inside `timeout`.

**Validation scope during the climb.** A hop owes: the `all` build at the union tip, the coherence arm
(same-seed greedy text against the previous hop's tree), the guard, and — **the maintainer's direction of
2026-12-06 — THE PER-HOP GATE LADDER, at the end of every hop, starting at the end of HOP-1.**  It used to
be "once, at the final re-cut"; a defect carried four hops is four hops of wasted work, and a hop's own
failure is only attributable while the hop is the only suspect.  `PROCEDURE.md` §5.1 is the ladder (the
cheap arms first, the exclusive ones last), and every PASS is recorded with `scripts/gate-evidence.sh
record --tree <tree>` so a later release re-runs only what the tree still owes.

---

## 6. The end state

`release.json` re-cut at **`8e821c729`** (`base` = `8e821c729`, `n_default` 20 → **19**, `n_temporary` 2 →
**1**), block `0301` gone with a retirement row in `patches/FILE-SET-RETIREMENTS.tsv`, **`preserve.py` green at
the final point with every delivery function still present** (that is the proof every delivery feature still
*runs* — a green gate ladder cannot give it), `patches/README.md` layer notes updated, `CONTRIBUTORS.md`
carrying the Qwen4 authors as `register` (their work is upstream's now, not the delivery's), the full gate
ladder green per `MANIFESTS.md` → *Release cycle*, `scripts/fork-refresh.sh` run, `rdna-boosts-all.patch`
regenerated, and a `WORKLOG.md` entry for each hop.

**Also true at the end:** `scripts/check-rung-file-sets.py` green against the r442 set (with the one `0301`
retirement row), `scripts/validate-set.sh` green, `scripts/gate-optional-build.sh` green for the re-cut
`0100`/`0101`, and `~/llama.cpp`'s branch suite cleaned up (the `rebase-261206/*` branches deleted once the
re-cut is the delivery's `patches/`).
