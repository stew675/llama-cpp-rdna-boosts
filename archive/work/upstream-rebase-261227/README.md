# CAMPAIGN — re-base the `v20-9c6a37dab-r674` delivery set onto the 2026-12-27 upstream snapshot (`96585a55b`), by ping-pong ladder

**Status: RELEASED 2026-12-28 as `v20-96585a55b-r677`; campaign archived.**  Final re-cut on pristine `96585a55b` at tree
`83bb8dc837e473ca18a4c1e861b620f4b2fc17fc` (derived tip `b72faa48b`); merged to `main`, tagged/pushed, fork
`rdna-boosts` refreshed and pushed, off-host container build on `radiance` in progress (queue: `build-containers.sh 
--verify-only` once the worker reports the tag pushed).  See `WORKLOG.md` 261228.001/.002.  Method and
carried traps come from [`archive/work/upstream-rebase-261224/`](../upstream-rebase-261224/README.md)
and its predecessors (`archive/work/upstream-rebase-261220/`, `...-261216/`, `...-261206/`).

**Delivery-repo branch:** `rebase-261227` (keep `main` stable; merge at promotion).
**`~/llama.cpp` branches:** `master` = `96585a55b` (pristine mirror), `rebase-261227/up` (pristine snapshot),
`rebase-261227/carry` (union tree under construction), `rdna-boosts` untouched at the released tip until promotion.

---

## 0. THE DIRECTIVE — the maintainer's standing instruction, binding on every step

The delivery diverges from upstream deliberately in kernel fusion, BF16, adaptive MTP, tensor split, hybrid
all-reduce, chunked GDN, flash attention, MMQ quants, host-resident MoE cache, qwen4exp, streaming KV, PLE table
handling and more. **Where they disagree, the delivery wins unless a measurement says otherwise.**  The goal is a
**functional union** of the feature set that preserves the delivery's performance and numeric properties.

### 0.1 THE DIRECTION — the one rule that decides every conflict

> **We are ADDING upstream's new features to the delivery. We are not replacing the delivery's features
> with upstream's.**

1. **Union beats choice** — second matcher, second arm, widened signature with a default, guarded branch, extra
   table row, new enum value: keep both.  A real *choice* exists only where the two cannot coexist in one TU —
   then keep the delivery's mechanism and add upstream's **capability** to it (`PROCEDURE.md` §0).
2. **A delivery override is presumed load-bearing.**  The burden of proof is on the removal and the evidence bar
   is `AGENTS.md` rule 13: an **op-level** read on the shapes the code serves (`test-backend-ops perf`, a kernel
   census, a VGPR/LDS read) — never an end-to-end `llama-bench`, never a gate ladder.
3. **Never resolve a region wholesale** (`--ours` / `--theirs` on a file, a whole-file `merge-file` take, or
   "take upstream's version and re-apply our diff").  Enumerate the differing lines and classify each:
   `added upstream capability` · `union` · `decision D6xx`.
4. **BF16 is a first-class requirement**, not a tradable optimisation.  Native BF16 K/V *and* BF16 arithmetic are
   both in scope.  Shared `ggml.h` capability and any CUDA/HIP BF16 path are unioned with the delivery's, never
   used to narrow a delivery BF16 path.  This delta adds `--act-type bf16` (`fa786e7e9`) across 20 shared files.
5. **Anything unmeasurable here is OWED, never assumed.**  Keep the delivery code, record the owed A/B in the
   ledger and `TODO.md` (ask first per `AGENTS.md` rule 16), and say so.

### 0.2 The guard

Run at **every hop**, from `~/llama.cpp`:

```bash
~/llama-cpp-rdna-boosts/wip/upstream-rebase-261227/tools/preserve.py \
    --before <prev upstream point> <prev carry tip> \
    --after  <this upstream point> <this carry tip>
```

It extracts the delivery's owned surface from `git diff <upstream> <carry>` — environment variables, added files,
`#define`s, CLI options, FA quant instances — and **fails** if any FUNCTION the previous point carried has
disappeared.  **A `LOST` line is a stop, not a warning.**

---

## 1. The two reference points

| what | where | value |
|---|---|---|
| the delivery set being re-based | `release.json` | **`v20-9c6a37dab-r674`**, 21 default blocks (20 official `0000`–`0019` + temporary `0300`), 0 optional, tip `6a7539b8c`, tree `3a418d240bc807831cc34eeebfbc3a6ee7e140e4` |
| the old base | `release.json.base` | **`9c6a37dab`** |
| the new upstream snapshot | `~/llama.cpp` `origin/master` | **`96585a55b`** (`96585a55b40f7262bffabb0093e13ed3de24f4e7`, 2026-12-27) |
| **the upstream delta to carry** | `git log --reverse 9c6a37dab..96585a55b` | **39 commits**, 118 files, +6 887 / −1 298 |
| files the delivery touches | `git diff --name-only 9c6a37dab 6a7539b8c` | 1 519 |
| **files both sides touch** | [`CONFLICT-MAP.tsv`](CONFLICT-MAP.tsv) | **37** |
| **wholesale-merge conflicts** | [`work/wholesale-merge-conflicts.txt`](work/wholesale-merge-conflicts.txt) | **11** (`common/sampling.cpp`, `fattn-common.cuh`, `mm.cu`, `flash_attn_cm1.comp`, `llama-context.{cpp,h}`, `llama-cparams.h`, `models/{delta-net-base,qwen35,qwen35moe,qwen4exp}.cpp`) |

The ordered hop split is [`HOP-PLAN.md`](HOP-PLAN.md) / [`HOP-PLAN.tsv`](HOP-PLAN.tsv) (4 hops over 39 commits).
Re-derive the maps with [`tools/scope.py`](tools/scope.py).

**Conflict density — top shared files:**

| file | delivery blocks | upstream hits |
|---|---|---:|
| `ggml/src/ggml-sycl/ggml-sycl.cpp` | `0000` | 9 |
| `tests/test-backend-ops/attention.cpp` | `0000,0004,0016` | 4 |
| `ggml/src/ggml-opencl/ggml-opencl.cpp` | `0000` | 3 |
| `tests/test-backend-ops/gemm.cpp` | `0000,0003,0006` | 3 |
| `common/common.cpp` | `0000,0001,0012,0013,0014,0018,0019` | 2 |
| `ggml/src/ggml-cuda/mm.cu` | `0012` | 2 |
| `src/llama-graph.cpp` | `0000,0012,0013,0014` | 2 |
| `common/{arg.cpp,common.h,common.cpp}`, `src/llama-{context,context.h,cparams.h,impl.h,model.cpp,arch.cpp,graph.h}`, `include/llama.h`, `src/models/*`, `tools/*/README.md`, `tools/llama-bench/llama-bench.cpp` | many | `fa786e7e9` (BF16 activations, 20 shared) |

---

## 2. The named risks for this delta

### (a) `--act-type bf16` opt-in BF16 activations (`fa786e7e9`, HOP-3, **20 shared files**)

Touches `common/{arg,common}.{cpp,h}`, `include/llama.h`, `src/llama-{arch,context,context.h,cparams.h,graph,graph.h,impl.h,model}.cpp`,
`src/models/{delta-net-base,qwen35,qwen35moe,qwen4exp}.cpp`, generated docs (`tools/{cli,completion,server}/README.md`),
`tools/llama-bench/llama-bench.cpp`.  The delivery owns native BF16 K/V, BF16 arithmetic, the `llama_cparams`
layout, qwen4exp graph, GDN/FA BF16 paths and the CLI arg surface.  **Union:** add upstream's opt-in activation
type capability without narrowing or replacing any delivery BF16 path or default; keep every delivery arg/option
and generated-doc change folded into the last official block touching `common/arg.cpp` (never `0300`).  Any
competing numeric-default decision is a stop-and-ask (`DECISIONS.md` D601).

### (b) Sampling top-k from logits (`fd36a77cf`, HOP-3, 3 shared)

Touches `common/sampling.cpp`, `src/llama-sampler.cpp`, `tests/CMakeLists.txt` plus new tests.  The delivery owns
`llama_sampler` extensions, the exact top-k fast path/penalty arm and `gate-fast-topk-penalties.sh`.  Keep the
delivery fast path/census/penalty arm; union upstream's candidate path only where compatible; run
`gate-fast-topk-penalties.sh`, `test-sampling`/`test-backend-sampler`/`test-chat`.

### (c) CUDA strided batched GEMM (`3c13a6e30`) and skinny mul_mat (`c75707e2f`) — HOP-2/3

Both touch `ggml/src/ggml-cuda/mm.cu` and `tests/test-backend-ops/gemm.cpp`.  The delivery owns the void-cuBLAS
RDNA rewrite, MMQ band boundaries (`GREEDY-PURITY.md` §118/r419), quantize routes and routed-expert GEMMs.
Keep every delivery band/route and test case; union upstream's new capability only if it does not displace a
delivery dispatch; run `test-logits-width-probe RS=0`, `gate-prefill-logits.sh`, `MUL_MAT`/`MUL_MAT_ID`.

### (d) nvcc unroll workaround (`a83f1919f`, HOP-3, 5 shared FA/mmvf files)

Touches `fattn-common.cuh`, `fattn-mma-f16.cuh`, `fattn-tile.cuh`, `fattn-vec.cuh`, `mmvf.cu`.  Keep every
delivery FA instance/band/GQA6 fold and MMVQ shape rule (`preserve.py` FA instances 7742 unchanged); the
workaround is compiler-guarded — ensure it does not alter HIP/RDNA codegen.  Run FA op matrix, KLD and width
probe.

### (e) Other shared-file risks

- **Granite residual scale skip** (`358311e5f`, HOP-2, `src/llama-graph.cpp`): additive graph condition; union
  with delivery graph hooks (MTP/host-expert/KV), no default change.
- **`--moe-cache-fit` early give-up fix** (`3bc92c891`, HOP-2, `common/common.cpp`): keep upstream's fix in the
  CLI/fit plumbing while the delivery slot-sched/MoE cache/defaults stay authoritative (D402/D406).
- **Server videos / SYCL / OpenCL / Vulkan** (HOP-1/2/4): mostly additive backend files; keep the delivery
  backend target/arch-split wiring, dispatch tables and test cases.  Preserve delivery mixed-K/V loop in
  `tests/test-backend-ops/attention.cpp` and delivery test cases in `gemm.cpp`.
- **`gemma4` input-embedding contiguity** (`54fa06524`, HOP-1): model-side multi-device split change; additive.
- **Generated docs:** any option-adding commit (`--act-type`, `--kv-offload-dir` already in base, hints already in
  base) owes `tools/{cli,completion,server}/README.md` regeneration via `scripts/check-gen-docs.sh`, folded into
  the last official block touching `common/arg.cpp` (never `0300`).

---

## 3. What stops the climb — the maintainer's gates

Stop, write it up, and **ask** before continuing, when a conflict would:

* delete, stub or disable a delivery arm, knob, `#define`, kernel, instance or file;
* change which mechanism owns a scheduling site, a fusion, or a residency decision;
* create, renumber, delete or merge a delivery block (`AGENTS.md` rule 14);
* accept an upstream implementation *in place of* a delivery one, for any reason short of an op-level measurement;
* reconcile BF16/GDN/FA/qwen4exp/MoE cache/TQ/fusion dispatch/server KV admission/streaming KV contrary to
  D401–D407 / D501–D504 or the new D601.

Ask the three questions in [`PROCEDURE.md`](PROCEDURE.md) §0 on every conflict.  If the answer is "measure it",
keep both arms and record the owed measurement in the ledger — never silently pick.

---

## 4. Layout of this campaign

| file | job |
|---|---|
| **this file** | charter: direction, reference points, named risks, stop gates |
| [`PROCEDURE.md`](PROCEDURE.md) | command-level manual for **one hop**; the three-questions rule; the guard |
| [`HOP-PLAN.md`](HOP-PLAN.md) | the 4 pre-computed hops over the 39 commits, each with its expected risk |
| [`HOP-PLAN.tsv`](HOP-PLAN.tsv) | machine-readable hop map (ordinal, sha, overlap, subject) |
| [`CONFLICT-MAP.tsv`](CONFLICT-MAP.tsv) | the 37 shared files × delivery block × upstream commits |
| [`TRAPS.md`](TRAPS.md) | carried-forward traps + the new traps this delta will meet |
| [`DECISIONS.md`](DECISIONS.md) | carried policy references; D601+ for anything this climb opens |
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
4. Re-check `git -C ~/llama.cpp rev-parse origin/master` against the pinned snapshot `96585a55b` (T-42).

**End of every session, without exception:**

1. Record the hop in [`LEDGER.md`](LEDGER.md) — range, carry tree, per-file conflicts, every resolution and its
   class, guard verdict, gates run and verdicts.
2. Rewrite [`HANDOFF.md`](HANDOFF.md) so the next session starts cold without inference.
3. Any open question to `DECISIONS.md`; any owed measurement to the ledger **and** `TODO.md` (ask first).
4. `git -C ~/llama.cpp status` clean, no merge in progress.
5. Commit the campaign records on the delivery repo's `rebase-261227` branch.

**Validation at the end of every hop.** A hop owes the `all` build, the coherence arm, the guard, and the
per-hop gate ladder of `PROCEDURE.md` §5.1 (every PASS recorded with `scripts/gate-evidence.sh record --tree
<tree>`).

---

## 6. The end state

`release.json` re-cut at `96585a55b`, the block set applied strictly with `validate-set.sh` green,
`check-block-closure.py` at the ratchet or better, `check-rung-file-sets.py` green or explained by decision rows,
`preserve.py` green at the final point with every delivery function present, the full `MANIFESTS.md` release
ladder green, `optional/` (currently empty) reconciled, fork refresh and container verification per policy.  A
re-cut is **not** a release: no tag, no fork push, no image publish until the campaign reaches the final tip and
the maintainer approves.
