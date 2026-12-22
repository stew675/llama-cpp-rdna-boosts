# CAMPAIGN — re-base the `v20-c4b6890f8-r578` delivery set onto the 2026-12-20 upstream snapshot (`18e1bd7e5`), by ping-pong ladder

**Status: RELEASED and ARCHIVED 2026-12-22.**  Opened 2026-12-20 (`WORKLOG.md` 261220.001) and promoted as **`v20-6a72ead81-r579`** (2026-12-21): HOP-0…HOP-13 on snapshot `6a72ead81`, final tree `075df07dfd9a080c06ada295992aed934ce84937`, tag and fork refresh done, container publish verified (`WORKLOG.md` 261221.001–.003).  Two follow-ups were extracted into `TODO.md` with the maintainer's approval: `#483` (D403) and `#484` (D407); everything else in the campaign is closed.  The record below is the historical campaign log.
**Branch:** delivery repo work was on `rebase-261220` (merged into `main` at release).
**Supersedes — as a PROCEDURE — `archive/work/upstream-rebase-261216/`.** That campaign produced the r546
re-cut at `c4b6890f8` and was released as `v20-c4b6890f8-r546`; the delivery then shipped r547–r578 on that
base. Its `TRAPS.md`, `PROCEDURE.md`, `DECISIONS.md`, `HOP-PLAN.md` and `LEDGER.md` remain the record of *that*
climb. Their traps are binding and are carried forward in [`TRAPS.md`](TRAPS.md), not re-derived.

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

**Dropping delivery code is never a resolution on its own — stop and ask first.** (AGENTS.md rules 12, 13, 14.)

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
   `added upstream capability` · `union` · `decision D4xx`.
4. **BF16 is a first-class requirement**, not a tradable optimisation. Native BF16 K/V *and* BF16 arithmetic
   are both in scope. Upstream BF16 work in this delta (Vulkan/metal/sycl/CPU are out of scope; the CUDA/HIP
   ones and any shared `ggml.h` capability) is unioned with the delivery's, never used to narrow a delivery
   BF16 path.
5. **Anything unmeasurable here is OWED, never assumed.** Keep the delivery code, record the owed A/B in the
   ledger and `TODO.md` (ask first per `AGENTS.md` rule 16), and say so.

### 0.2 The guard that makes rule 0.1 mechanical

A replacement is invisible to a green build, an identical text hash and a passing gate ladder. So it is
detected by a name set instead, at **every hop**:

```bash
cd ~/llama.cpp
~/llama-cpp-rdna-boosts/wip/upstream-rebase-261220/tools/preserve.py \
    --before <prev upstream point> <prev carry tip> \
    --after  <this upstream point> <this carry tip>
```

It extracts the delivery's owned surface from `git diff <upstream> <carry>` — environment variables, added
files, `#define`s, CLI options, FA quant instances — and **fails** if any FUNCTION the previous point carried
has disappeared. **A `LOST` line is a stop, not a warning.** `RENAMED` is tolerated only when reachability is
proved; `UNREACHABLE DEAD WEIGHT` is a cleanup, not a loss. (Run it from `~/llama.cpp`, where the upstream and
carry refs live.)

---

## 1. The two reference points

| what | where | value |
|---|---|---|
| the delivery set being re-based | `release.json` | **`v20-c4b6890f8-r578`**, 21 default blocks (20 official `0000`–`0019` + temporary `0300`), 0 optional, tip `fe15904dd`, tree `a3a3593e124da0a268aa9204b3b6b0159d003837` |
| the old base | `release.json.base` | **`c4b6890f8`** (2026-12-16) |
| the new upstream snapshot | `~/llama.cpp` `origin/master` (the personal fork's mirror of `ggml-org/llama.cpp`) | **`18e1bd7e5`** (2026-12-20, full `18e1bd7e513971330432b4d0f5b217cf5237dbc1`) |
| **the upstream delta to carry** | `git log --reverse c4b6890f8..18e1bd7e5` | **165 commits**, 688 files, +59 594 / −28 654 |
| files the delivery touches | `git diff --name-only c4b6890f8 fe15904dd` | **1 480** |
| **files both sides touch** | intersection, [`CONFLICT-MAP.tsv`](CONFLICT-MAP.tsv) | **108** |
| **upstream commits that collide** | at least one of those 108 | **99 of 165** |
| **wholesale-merge conflicts** | `git merge-tree --write-tree fe15904dd 18e1bd7e5` | **30** (29 content + 1 modify/delete: `tests/test-backend-ops.cpp`), [`work/wholesale-merge-conflicts.txt`](work/wholesale-merge-conflicts.txt) |

Re-derive all of it with [`tools/scope.py`](tools/scope.py). The ordered hop split is
[`HOP-PLAN.md`](HOP-PLAN.md) / [`HOP-PLAN.tsv`](HOP-PLAN.tsv) (12 hops over the 165 commits).

**Conflict density — the top shared files** (full list in [`CONFLICT-MAP.tsv`](CONFLICT-MAP.tsv)):

| file | delivery blocks | upstream hits |
|---|---|---:|
| `ggml/src/ggml-vulkan/ggml-vulkan.cpp` | `0000` | 13 |
| `ggml/src/ggml-opencl/ggml-opencl.cpp` | `0000` | 11 |
| `tests/test-backend-ops.cpp` | `0000,0004,0006` | 11 (**upstream deletes it: split per op group**) |
| `src/llama-context.cpp` | `0000,0012,0019` | 10 |
| `src/llama-model.cpp` | `0000` | 6 |
| `ggml/src/ggml-sycl/ggml-sycl.cpp` | `0000` | 5 |
| `src/llama-vocab.cpp` | `0000,0012` | 5 |
| `tests/test-llama-archs.cpp` | `0000,0012` | 5 |
| `tools/server/README.md` | `0016,0017,0018,0019` | 5 |
| `common/arg.cpp` | `0000,0017,0018,0019,0300` | 4 |
| `ggml/src/ggml-cuda/fattn-mma-f16.cuh` | `0000` | 4 |
| `ggml/src/ggml-cuda/fattn.cu` | `0000,0001,0004,0007,0010,0012,0014,0016` | 4 |
| `ggml/src/ggml-cuda/mmq-load-tiles.cuh` | `0003` | 4 |
| `ggml/src/ggml-cuda/mmq.cu` | `0000,0003,0006,0008,0012` | 4 |
| `ggml/src/ggml-cuda/mmq.cuh` | `0000,0003,0006,0007,0008,0012,0016` | 4 |
| `ggml/src/ggml-cuda/mmvq.cu` | `0000` | 4 |
| `src/llama-context.h` | `0000,0004,0005,0012,0013,0016,0019` | 4 |
| `src/llama-ext.h` | `0000,0012` | 4 |
| `src/llama-graph.cpp` | `0000,0001,0007,0012,0014` | 4 |
| `src/models/qwen4exp.cpp` | `0000,0007,0010,0012,0014,0016` | 4 |
| `tools/mtmd/mtmd-model.cpp/.h` | `0018` | 4 |
| `tools/server/server-context.cpp` | `0000,0001,0002,0016` | 4 |
| `common/common.h` | `0000,0007,0012,0013,0014,0018,0019` | 3 |
| `ggml/src/ggml-cuda/fattn-common.cuh` | `0000` | 3 |
| `ggml/src/ggml-hip/CMakeLists.txt` | `0000,0001,0003,0007,0008,0010,0012,0016` | 3 |
| `src/llama-arch.cpp` | `0012,0016` | 3 |
| `src/llama-graph.h` | `0000,0012` | 3 |
| `src/llama-model.h` | `0000,0001,0012` | 3 |
| `src/llama-moe-cache.cpp` | `0003,0300` | 3 |
| `src/models/models.h` | `0000,0012` | 3 |
| `src/models/qwen35moe.cpp` | `0013` | 3 |
| `tests/test-server-component.cpp` | `0016,0019` | 3 |
| `tools/mtmd/mtmd.cpp/.h` | `0018` | 3 |
| `tools/server/server-models.cpp` | `0000,0017` | 3 |

---

## 2. The named risks for this delta

### (a) Upstream's MoE cache stays separate and distinct from the delivery's

Upstream's host-side expert cache (`src/llama-moe-cache.cpp`/`.h`) grows again in this delta (+109/−50) across
three commits: `4fd791031` (Enable Gate/Up/Swiglu fusion), `0c93da0d7` (`--moe-cache-fit`, which also reaches
`common/common.cpp`, `common/fit.*`, `src/llama-context.*`, `src/llama-ext.h`, `src/llama-model.*`,
`tools/server/server-context.cpp` — 18 shared files) and `000778bff` (in-graph lookup after experts are pinned).
Upstream's direct-I/O MoE cache is a **different engine** from the delivery's CUDA-side slab/expert cache
(`ggml/src/ggml-cuda/moe-expert-cache.{cu,h}`, block `0008`).

**D402 (carried from D202/D302): two engines stay two engines.** Keep upstream's engine whole and separate;
`--moe-cache-mib` stays default off so upstream's engine stays dormant; the delivery's CUDA cache remains the
primary default path. Do **not** route the delivery's expert access through upstream's engine, share its
residency policy, or let it change `-lme`/`--host-experts` placement. The delivery's two adaptations to
upstream's file (`llm_split_mode_is_tensor_like(model.split_mode())` for `-sm relaxed-tensor`, and the
`GGML_OP_RESHAPE` `sel` cross-check) must survive. `--moe-cache-fit` is upstream's helper for upstream's
engine — union it into the arg surface (and help docs) **without** changing the delivery's defaults or making
upstream's cache active. Re-check `4fd791031`'s "Gate/Up/Swiglu fusion" hunk: it is in upstream's moe-cache
file, not the delivery fusion dispatcher; keep it out of the delivery's `ggml-cuda-try-fuse.cu` path.

### (b) `qwen4exp` deep changes: delivery wins, measure genuine additions

Upstream touches `src/models/qwen4exp.cpp` in four commits: `858a5fe92` (reject PLE metadata with overlapping
head ranges — a loader validation addition), `77ea610b2` (separate NextN hidden state width from `n_embd_out`
— collides with the delivery's `n_embd_out_impl` / `gate-embeddings.sh`), `b8cf501a3` (`create_memory` moved
into the model classes — a structural move across 31 files that includes `qwen4exp.cpp`), and `79513e8fb`
(attention output gate applied to the strided view, drop the `cont` — a qwen4exp/model-family optimization).
The delivery rewrote `qwen4exp.cpp` heavily and owns the QSA derived-visibility path, the PLE conv fold, the
hc fusions, the dflash layer-input taps and the MTP head.

**D403 (carried from D203/D303): the delivery's graph is the default.** Adopt an upstream change only when an
op-level / four-axis A/B shows it wins on the delivery's shapes; keep both arms and record owed measurements.
`79513e8fb`'s dropped `cont` is a candidate measurement (op-level read on the strided attention gate); do not
replace the delivery's path with upstream's `cont`-free view without one. Keep `858a5fe92`'s validation
(loader-side capability, not a competing graph) unioned in.

### (c) TQ1_0/TQ2_0: upstream adds CUDA support beside delivery block `0009`

`775593b4b` ("cuda : add TQ1_0 and TQ2_0 support", 19 files, 589 lines, 13 shared) adds upstream CUDA MMA/MMVQ
support for the ternary types. Delivery block `0009` already owns TQ1_0/TQ2_0 (whole-cloth contributor PR
#358, with authorship and `gate-tq.sh`: bit-identity NMSE == 0, three-arm text identity, census non-vacuity,
non-TQ neutrality). **This is a union/decision stop:** keep the delivery's TQ kernels and block `0009`'s
credit/authorship; inspect whether upstream's support is an additional path (AMD RDNA dispatch vs upstream
AMD/NVIDIA arm) or a competing one. Never renumber or replace the delivery's TQ types, predicates or
instances, and never let upstream's `supports_op`/instance table narrow a delivery TQ arm. If both paths can
coexist keep them tagged (census must prove which ran); if they compete, **keep the delivery's path** and
record upstream's as capability/owed A/B per `D401`. Run `gate-tq.sh`.

### (d) `test-backend-ops.cpp` is split into `tests/test-backend-ops/*.cpp` — structural

`ef5421c58` deletes `tests/test-backend-ops.cpp` and splits it into `tests/test-backend-ops/{attention,conv,
fusion,gemm,recurrent,other,common,main,example}.cpp`. The delivery adds test cases to the old file in blocks
`0000` (test harness seed/NMSE/dump hooks, `GGML_OP_HC_MIX` and other new ops), `0004` (the q8_0/q4_0 K/V
attention cases) and `0006` (MMB dense/routed cases). **A modify/delete conflict is expected; do not resurrect
the old file and never drop a delivery test case** — port every delivery added test struct/hook into the group
file it belongs to (fusion tests into `fusion.cpp`, attention into `attention.cpp`, MUL_MAT/MMB into
`gemm.cpp`, etc.) and keep the `LLAMA_TEST_SEED`/`LLAMA_TEST_OP_NMSE`/`GDN_DBG_*` harness hooks in
`common.cpp`/`common.h`. Re-derive the delivery's exact `+` lines per block and ensure each survives (T-74).
The build target and `tests/CMakeLists.txt` must follow upstream's new structure.

### (e) Compute-buffer sharing and the Meta (`-sm tensor`) path

`c000059b9` ("do not share compute buffers with split mode tensor") touches `src/llama-context.cpp`: it
returns no shared parent when either side is `LLAMA_SPLIT_MODE_TENSOR`. The delivery already declined Meta
compute-buffer sharing at r563 (issue #562 fix, `HOP-11` amendment) and has a `LLAMA_SHARE_COMPUTE_BUFFERS=0`
arm used by `gate-meta-slot.sh`. **Do not let upstream's unconditional refusal drop or duplicate the
delivery's Meta-specific predicate or break the shared-buffer path the delivery supports.** Union carefully:
keep the delivery's Meta split decline and its kill-switch semantics; add upstream's capability only if it
does not override the delivery's (likely the same outcome on tensor splits, but the delivery predicate may be
wider/narrower — inspect both and measure graph reuse via `gate-meta-slot.sh` and the `graphs reused` census).

### (f) Server: unified-KV full pause/recompute, shared-prefix, and the delivery's KV admission/full-stop

`a537382b2` (pause and recompute when the unified KV cache is full) touches `server-context.cpp`,
`server-queue.*`, `server-slot-sched.*`, `common/arg.cpp` — **10 shared files** and it lands right on the
delivery's block `0016` KV admission/full-stop and slot scheduler (`gate-kv-admit.sh`). `7de71dc21` (allow
shared-prefix prompt across slots) touches 9 shared server files and lands on the delivery's slot-sched /
parking / reuse ordering. `bc90d5510` (app service mode) and `3e3b48794` (router context_length) and
`075e6c75d` (`u8path`) also touch the server surface. **Union: one scheduling site with the delivery's
admission/parking/full-stop priority, plus upstream's new capability where it does not conflict.** Run the
server gates (`gate-kv-admit`, `gate-park-idle-slots`, `gate-cache-ram`, `gate-prefill-fairness`,
`gate-prefill-duty`, `gate-server-text-reuse`, `gate-prefill-progress`, plus `test-server-component`).
Do not reduce the delivery's `n_batch_fill` cap / victim rule; do not "simplify" a gate to the arm that
passes.

### (g) NextN hidden width vs `n_embd_out` and the delivery's `n_embd_out_impl`

`77ea610b2` separates the NextN hidden-state width from `n_embd_out` across 15 files (including
`common/common.cpp`, `common/speculative.cpp`, `include/llama.h`, `src/llama-batch.*`, `src/llama-context.*`,
`src/llama-hparams.*`, `src/llama-model.cpp` and four model families). The delivery already carries
`n_embd_out_impl` (r486, `gate-embeddings.sh`) and its own MTP/NextN processing in blocks `0012`/`0013`.
**Union:** keep the delivery's `n_embd_out_impl`/embeddings row-width behaviour and add upstream's separate
NextN hidden-width field/capability without narrowing or renaming the delivery's. Run `gate-embeddings.sh`.

### (h) Everything else worth watching

- **MMQ/MMVQ:** `b06819177` (avoid J=32 MMQ register spills on RDNA3), `da7482f88` (noncontiguous
  argmax/cross-entropy), `8142a9c76` (split gate/up weight reads small-k MMVQ), `f863e4313` (re-quant q2_k to
  q8_0 on load), `ca6e2e460` (upcast Q3_K to q8_0), `18e1bd7e5` (re-quant iq2_xs to q8_0), `fc811bad2`
  (few-row MMQ MXFP4). These touch the delivery's quantize dispatch (block `0003`), MMQ/MMVQ band boundaries
  (blocks `0002`/`0006`, `GREEDY-PURITY.md` §118 / `INVARIANTS.md` r419) and `mmq-load-tiles.cuh`. Keep every
  delivery band boundary; the load-time re-quants are a capability union (check they do not bypass the
  delivery's quantize dispatch or change the routed-expert GEMM). Run `test-logits-width-probe RS=0`,
  `gate-prefill-logits.sh`, and the relevant op matrix.
- **Flash attention:** `2d69dd657` (DKQ=576 separate V tile), `7b6f97fc5` / `d2413cefa` (indexed bias in FA
  MMA f16), `9eb67f8fe` (sparse-tile masking tuned RDNA3/4) — all land on block `0004`'s FA dispatch / tile
  family. Union with the delivery's tile/mma/band predicates, sparse paths and quantized K/V instances; never
  drop a delivery instance (guard `preserve.py`). Run the FA op matrix and `gate-mixed-kv` where applicable.
- **KV memory:** `0c4e8c850` (k-pool reserve by stream count in unified KV) and `8f3abefc7` (re-create KV cache
  when FA resolves disabled) touch `llama-context.*` / `llama-memory-hybrid-idx.*`, where blocks `0012`/`0014`
  own the streaming/growable KV, window and attendance pool. Union, run `gate-kv-residency.sh` and
  `gate-park-idle-slots.sh` / `gate-kv-admit.sh` where the server path is involved.
- **Quantize type allocation:** `77a37b367` (degrade-one delta-KL) touches 6 shared files including the
  delivery's quantize dispatch / args / tests. It is a tooling/type-selection change; keep both (delivery
  selection rules are for the CUDA dispatch).
- **Model families & loader:** NemoChonk (`80ca635e1`, `3ea58b123`, `67c5ad3dd`), Aion (`77aef257b`),
  Glimmer 1.5 (`b4db4ebf8`), `b8cf501a3` (`create_memory` into model classes, 31 files), `af0cdb0a1` (vocab
  regex engine, 10 files), `7e9975545` (mtmd embeddings directly to `llama_batch_ext`, 27 files, 14 shared).
  These are mostly **additive** capabilities on the model tables/loader; keep the delivery's model loader,
  architecture tables, graph/context hooks and `mtmd` work (block `0018`) intact.
- **Aion/NemoChonk/etc. call into `common/arg.cpp`, `common/common.*`, `include/llama.h`, `models.h`:** follow
  T-1/T-6 (append rows/fields, re-read positional initializers, never shift a delivery enum).
- **`common/arg.cpp` / generated docs:** every option-adding commit (`--moe-cache-fit`, server options,
  `--no-chat-input-special`, etc.) owes `tools/{cli,completion,server}/README.md` regeneration via
  `scripts/check-gen-docs.sh` folded into the last official block touching `arg.cpp` (never into `0300`).

---

## 3. What stops the climb — the maintainer's gates

Stop, write it up, and **ask** before continuing, when a conflict would:

* delete, stub or disable a delivery arm, knob, `#define`, kernel, instance or file;
* change which mechanism owns a scheduling site, a fusion, or a residency decision;
* create, renumber, delete or merge a delivery block (`AGENTS.md` rule 14);
* accept an upstream implementation *in place of* a delivery one, for any reason short of an op-level
  measurement;
* reconcile `qwen4exp`, the MoE caches, the TQ family, the fusion dispatcher, the server KV admission/full-stop
  or the tokenizer/vocab paths contrary to D401–D406.

Ask the three questions in [`PROCEDURE.md`](PROCEDURE.md) §0 on every such conflict. If the answer is
"measure it", keep both arms and record the owed measurement in the ledger — never silently pick.

---

## 4. Layout of this campaign

| file | job |
|---|---|
| **this file** | charter: direction, reference points, named risks, stop gates |
| [`PROCEDURE.md`](PROCEDURE.md) | command-level manual for **one hop**; the three-questions rule; the guard |
| [`HOP-PLAN.md`](HOP-PLAN.md) | the 12 pre-computed hops over the 165 commits, each with its expected risk |
| [`HOP-PLAN.tsv`](HOP-PLAN.tsv) | machine-readable hop map (ordinal, sha, overlap, subject) |
| [`CONFLICT-MAP.tsv`](CONFLICT-MAP.tsv) | the 108 shared files × delivery block × upstream commits |
| [`TRAPS.md`](TRAPS.md) | carried-forward traps + the new ones this delta will meet |
| [`DECISIONS.md`](DECISIONS.md) | D401–D406 and anything the climb opens |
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
4. Re-check `git -C ~/llama.cpp rev-parse origin/master` against the pinned snapshot `18e1bd7e5` (T-42).

**End of every session, without exception:**

1. Record the hop in [`LEDGER.md`](LEDGER.md) — range, carry tree, per-file conflicts, every resolution and its
   class, guard verdict, gates run and verdicts.
2. Rewrite [`HANDOFF.md`](HANDOFF.md) so the next session starts cold without inference.
3. Any open question to `DECISIONS.md`; any owed measurement to the ledger **and** `TODO.md` (ask first).
4. `git -C ~/llama.cpp status` clean, no merge in progress.
5. Commit the campaign records on the delivery repo's `rebase-261220` branch.

**Validation at the end of every hop.** A hop owes the `all` build, the coherence arm, the guard, and the
per-hop gate ladder of `PROCEDURE.md` §5.1 (every PASS recorded with `scripts/gate-evidence.sh record --tree
<tree>`). The gate ladder runs at the end of EVERY hop, starting at HOP-1.

---

## 6. The end state

`release.json` re-cut at `18e1bd7e5` (or whatever `master` has become — still the pinned snapshot), the block
set applied strictly with `validate-set.sh` green, `check-block-closure.py` at the ratchet or better,
`check-rung-file-sets.py` green or explained by decision rows, `preserve.py` green at the final point with
every delivery function present, the full `MANIFESTS.md` release ladder green, `optional/` (currently empty)
reconciled, fork refresh and container verification per policy. A re-cut is **not** a release: no tag, no fork
push, no image publish until the campaign reaches the final tip and the maintainer approves.
