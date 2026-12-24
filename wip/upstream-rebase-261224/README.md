# CAMPAIGN — re-base the `v20-6a72ead81-r628` delivery set onto the 2026-12-24 upstream snapshot (`9c6a37dab`), by ping-pong ladder

**Status: OPEN 2026-12-24.**  Campaign workspace; the delivery stays on `v20-6a72ead81-r628` until the climb
reaches the snapshot, every hop's ladder is green and the maintainer approves the re-cut/release.  This replaces
`archive/work/upstream-rebase-261220/` as the **active procedure**; that campaign's `PROCEDURE.md`, `TRAPS.md`,
`DECISIONS.md`, `LEDGER.md` and `HANDOFF.md` remain the historical record of the r578→r579 climb, and its traps
are binding (carried forward here).

**Delivery-repo branch:** `rebase-261224` (keep `main` stable; merge at promotion).
**`~/llama.cpp` branches:** `rebase-261224/up` (pristine snapshot), `rebase-261224/carry` (union tree under
construction), `rdna-boosts` untouched at the released tip until promotion.

---

## 0. THE DIRECTIVE — the maintainer's standing instruction, binding on every step

The delivery diverges from upstream deliberately in a long list of areas — kernel fusion, BF16, adaptive MTP,
tensor split, hybrid all-reduce, chunked GDN, flash attention, MMQ quant types, host-resident MoE, qwen4exp,
streaming KV, PLE table handling and more — and on essentially none of them is upstream's version expected to be
faster or more numerically correct. **Where they disagree, the delivery wins unless a measurement says otherwise.**
The goal is a **functional union** of the feature set that preserves the delivery's performance and numeric
properties.

The delivery is an overlay built to co-exist. Where two competing scheduling sites exist, make **one union** in
which the delivery's approach has priority, and use upstream's feature only where the delivery has no functional
equivalent.

**Dropping delivery code is never a resolution on its own — stop and ask first.** (AGENTS.md rules 12, 13, 14.)

### 0.1 THE DIRECTION — the one rule that decides every conflict

> **We are ADDING upstream's new features to the delivery. We are not replacing the delivery's features
> with upstream's.**

1. **Union beats choice — and union is the answer for ~90 % of conflicts.** Second matcher, second arm, widened
   signature with a default, guarded branch, extra table row, new enum value: keep both. A real *choice* exists
   only where the two cannot coexist in one translation unit — and then keep the delivery's mechanism and add
   upstream's **capability** to it (`PROCEDURE.md` §0).
2. **A delivery override is presumed load-bearing.** The burden of proof is on the removal, and the evidence bar
   is `AGENTS.md` rule 13: an **op-level** read on the shapes the code serves (`test-backend-ops perf`, a kernel
   census, a VGPR/LDS read) — never an end-to-end `llama-bench`, never a gate ladder.
3. **Never resolve a region wholesale** (`--ours` / `--theirs` on a file, a whole-file `merge-file` take, or
   "take upstream's version and re-apply our diff"). Enumerate the differing lines and classify each:
   `added upstream capability` · `union` · `decision D5xx`.
4. **BF16 is a first-class requirement**, not a tradable optimisation. Native BF16 K/V *and* BF16 arithmetic are
   both in scope. Shared `ggml.h` capability and any CUDA/HIP BF16 path are unioned with the delivery's, never
   used to narrow a delivery BF16 path. (This delta adds BF16 GDN decode fusions and BF16 FA/Vulkan fixes.)
5. **Anything unmeasurable here is OWED, never assumed.** Keep the delivery code, record the owed A/B in the
   ledger and `TODO.md` (ask first per `AGENTS.md` rule 16), and say so.

### 0.2 The guard that makes rule 0.1 mechanical

Run at **every hop**, from `~/llama.cpp`:

```bash
~/llama-cpp-rdna-boosts/wip/upstream-rebase-261224/tools/preserve.py \
    --before <prev upstream point> <prev carry tip> \
    --after  <this upstream point> <this carry tip>
```

It extracts the delivery's owned surface from `git diff <upstream> <carry>` — environment variables, added files,
`#define`s, CLI options, FA quant instances — and **fails** if any FUNCTION the previous point carried has
disappeared. **A `LOST` line is a stop, not a warning.** `RENAMED` is tolerated only when reachability is proved;
`UNREACHABLE DEAD WEIGHT` is a cleanup, not a loss.

---

## 1. The two reference points

| what | where | value |
|---|---|---|
| the delivery set being re-based | `release.json` | **`v20-6a72ead81-r628`**, 21 default blocks (20 official `0000`–`0019` + temporary `0300`), 0 optional, tip `a2671bea9`, tree `523331c40f47e59252ccacf4182fab4dba511169` |
| the old base | `release.json.base` | **`6a72ead81`** (2026-12-21) |
| the new upstream snapshot | `~/llama.cpp` `origin/master` (personal-fork mirror of `ggml-org/llama.cpp`) | **`9c6a37dab`** (2026-12-24, full `9c6a37dab2ee86d34a054ec69a984fc26c108d56`) |
| **the upstream delta to carry** | `git log --reverse 6a72ead81..9c6a37dab` | **143 commits**, 534 files, +48 358 / −8 248 |
| files the delivery touches | `git diff --name-only 6a72ead81 a2671bea9` | **1 519** |
| **files both sides touch** | intersection, [`CONFLICT-MAP.tsv`](CONFLICT-MAP.tsv) | **107** |
| **wholesale-merge conflicts** | `git merge-tree --write-tree a2671bea9 9c6a37dab` | **36** (34 content + 2 modify/delete: `ggml-cuda/fusion.cu`, `fusion.cuh`), [`work/wholesale-merge-conflicts.txt`](work/wholesale-merge-conflicts.txt) |

Re-derive all of it with [`tools/scope.py`](tools/scope.py). The ordered hop split is
[`HOP-PLAN.md`](HOP-PLAN.md) / [`HOP-PLAN.tsv`](HOP-PLAN.tsv) (10 hops over the 143 commits).

**Conflict density — the top shared files** (full list in [`CONFLICT-MAP.tsv`](CONFLICT-MAP.tsv)):

| file | delivery blocks | upstream hits |
|---|---|---:|
| `common/arg.cpp` | `0000,0017,0018,0019,0300` | 3 |
| `common/chat.cpp` | `0000,0018` | 4 |
| `common/common.cpp` | `0000,0012,0014,0018,0019` | 4 |
| `common/common.h` | `0000,0007,0012,0013,0014,0018,0019` | 4 |
| `ggml/src/ggml-cuda/ggml-cuda.cu` | many (all CUDA blocks) | 7 |
| `ggml/src/ggml-opencl/ggml-opencl.cpp` | `0000` | 9 |
| `ggml/src/ggml-vulkan/ggml-vulkan.cpp` | `0000` | 17 |
| `src/llama-context.cpp` | `0000,0012,0013,0019` | 6 |
| `src/llama-model.cpp` | `0000,0012` | 3 |
| `tools/server/server-context.cpp` | `0000,0001,0002,0016` | 6 |
| `tests/test-backend-ops/gemm.cpp` | `0000,0003,0006` | 8 |
| `tests/test-backend-ops/attention.cpp` | `0000,0004` | 4 |
| `ggml/src/ggml-cuda/fusion.cu` (deleted by delivery) | `0011` owns dispatcher | 4 (modify/delete) |
| `ggml/src/ggml-cuda/mmq*.cuh` / `mmvq.cu` | `0000,0003,0005,0006,0007,0008,0011,0012,0016` | 1–2 each |
| `src/llama-graph.cpp` | `0000,0007,0012,0013,0014` | 1 |
| `tools/server/README.md` | `0016,0017,0018,0019` | 4 |

---

## 2. The named risks for this delta

### (a) `--kv-offload-dir`: mapped-file sparse-attention K/V meets the delivery KV/hybrid memory

`20dfac565` (HOP-2, **20 shared files**) adds `--kv-offload-dir` to keep K/V of sparse-attention layers in a
mapped file: `src/llama-context.cpp`, `llama-kv-cache.*`, `llama-memory-hybrid-idx.*`, `llama-memory-hybrid.*`,
`llama-memory.h`, `llama-model.cpp`, `src/models/{qwen4exp,nemochonk}.cpp`, `common/common.*`, `include/llama.h`,
`common/speculative.cpp`, `llama-graph.cpp`, `llama-ext.h`. The delivery owns streaming/growable KV (block
`0014`), residency/window/attendance, hybrid-index memory and the qwen4exp/nemochonk graphs.
**Union:** add upstream's capability without narrowing the delivery's streaming/residency paths or changing
defaults; keep upstream's feature opt-in. Run `gate-kv-residency.sh`, `gate-park-idle-slots.sh`,
`gate-meta-slot.sh`, `gate-mixed-kv.sh` where relevant, plus a model-load arm. If a hunk competes for the same
cache allocation/residency decision, that is a **D501** stop-and-ask (`DECISIONS.md`).

### (b) dp4a MMQ MMA data layout (11 shared) and BF16 GDN decode fusions (7 shared)

`2cd6e67b0` (HOP-4) changes dp4a MMQ kernel data layout across `mmq-load-tiles.cuh`, `mmq-vec-dot.cuh`,
`mmq.cuh`, `quantize-types.cuh`, `quantize.cu`, `vecdotq.cuh`, `ggml-hip/CMakeLists.txt`, `common.cuh`, etc. The
delivery owns the quantize dispatch (block `0003`), MMQ bands (`GREEDY-PURITY.md` §118 / `INVARIANTS.md` r419),
the routed-expert GEMM and MMB paths. **Keep every delivery band boundary and quantize route; union the upstream
layout path where compatible.** `127699c61` adds BF16 to GDN decode fusions across `gated_delta_net.cu/.cuh`,
`norm.cu/.cuh`, `ssm-scan.cu`, `ggml-cuda.cu`, `ggml.c` — BF16 is first-class, union, never narrow the delivery
fusions. Run `gate-gdn-epi.sh`, `test-logits-width-probe RS=0`, `gate-prefill-logits.sh`, op matrices, and cross-arch
text (`fingon` gfx1100, `halo` gfx1151).

### (c) `fusion.cu` / `fusion.cuh` are deleted in the delivery

Upstream modifies them in four commits (`cbaade73f`, `127699c61`, `e251ff1fd`, `fea8bb72b`). They stay deleted:
port each hunk by hand into the delivery's `ggml-cuda-try-fuse.cu` / `ggml-cuda-try-fuse.cuh` or the owning
kernel file (`gated_delta_net.cu`, `mmvq.cu`, `ggml-cuda.cu`), then `git rm` the conflicted paths. Never
resurrect `fusion.cu`/`fusion.cuh`, and keep upstream's MoE-cache hunks in upstream's cache.

### (d) Compute GLU in place (`fea8bb72b`) — collides with the delivery GLU in-place rule

Touches `ggml/src/ggml-alloc.c`, `tests/test-alloc.cpp`, `fusion.cu`. The delivery owns `ggml_op_can_inplace`,
the GLU in-place fusion and `gate-glu-inplace.sh` (unit leg + compute-buffer saving + ON/OFF text). **One union
with the delivery's in-place rule as priority**; do not reduce the saving or drop the gate arm. Run
`gate-glu-inplace.sh` plus the whole-set build.

### (e) MMVQ src1 grouping (`e251ff1fd`, 7 shared) — collides with delivery MMVQ/fusion bands

Touches `mmvq.cu`, `mmvq.cuh`, `ggml-cuda.cu`, `tests/test-backend-ops/fusion.cpp`, `tests/test-backend-sched.cpp`,
`fusion.cuh`. The delivery heavily reworked `mmvq.cu` (ksplit/row-concat/rows-per-block, MoE fused GLU with
`gate_ids`, `mmvq-moe.cu`). Classify every hunk: upstream's src1 grouping is an **additional** path at best; keep
the delivery's band boundaries/fusion guards and run the width probe, `MUL_MAT_ID`, `FLASH_ATTN_EXT`, coherence.

### (f) `inkling2` OUT_PROD depth mix (`cbe12fcef`, 10 shared)

Touches `src/models/inkling2.cpp`, `inkling2.cu/.cuh`, `llama-graph.*`, `llama-cparams.h`, `common/arg.cpp`,
`ggml-cuda.cu`, `ggml-sycl.cpp`, tests. Delivery block `0011` owns the Inkling 2 decode fusions
(`depth_mix_pre_f32`, loop controller, FILL/PAD). **Keep the delivery graph/kernels unless an op-level A/B shows
upstream wins** (D502 in `DECISIONS.md`); run `gate-inkling-decode.sh`.

### (g) `mtmd` embeddings to `llama_batch_ext` (`cc69a1f76`, HOP-8) and server embeddings pool span (`aa23e8815`, HOP-10)

Upstream moves mtmd embeddings directly to `llama_batch_ext` and adds a server embeddings pool span API
(`llama-ext.h`, `llama-graph.*`, `server-context/task/common`). The delivery owns `n_embd_out_impl` and the
embeddings row-width contract (`gate-embeddings.sh`, block `0012`), plus server admission/parking (block `0016`).
**Keep both capabilities; widen, do not rename/narrow** the delivery's row-width or admission paths. Run
`gate-embeddings.sh`, server gates (`gate-kv-admit`, `gate-park-idle-slots`, `gate-prefill-fairness/duty`,
`gate-server-text-reuse`) and `test-server-component`.

### (h) Model-family additions: GLM-5.4 (`29bf7a1b2`), HGGC backend (`5f8595928`), Haiku build, Vulkan/OpenCL/WebGPU

Mostly additive rows/tables/backends. Follow T-1/T-6: append rows/fields, re-read positional initializers, never
shift a delivery enum. HGGC touches shared `ggml` backend registration/CMake — keep the delivery's backend target
and arch-split wiring. GLM-5.4 touches `llama-arch.cpp`, `llama-model.cpp`, `llama-ext.h`, `llama-quant.cpp`,
`common/fit.cpp`, tests — preserve the delivery's model loader/graph hooks and rerun `test-llama-archs`.

### (i) Other risky areas

- **Hint injection for tools** (`2bd161d32`, HOP-5, 8 shared): `common/arg.cpp`, `common/chat.*`, `common/common.h`,
  `server-common.*`, `server-context.cpp`, docs. Union the new capability/options; regenerate generated docs
  (`scripts/check-gen-docs.sh`) folded into the last official block touching `arg.cpp` (never `0300`).
- **Soft-max sweep fusion** (`e4b54f391`, HOP-10): `ggml.c`, `ggml-cpu/ggml-cpu.c`, `ggml-cpu/ops.cpp`, attention
  tests. Review against delivery FA/softmax paths; run FA op matrix and prefill logits.
- **Host-resident MoE startup mmap prefetch skip** (`38eff1303`, HOP-10): `llama-model.cpp`, `llama-context.cpp` —
  delivery owns host-resident MoE / `-lme` / `--host-experts`; union without changing default placement.
- **Small-K CUDA path** (`223a76a1f`, HOP-1) and **fused op probe ACCEL acceptance** (`f59b660b5`, HOP-3): touch
  `mm-small-k.*`, `mm.cu`, `llama-context`; check against delivery `supports_op`/probe predicates.
- **cuBLAS misaligned guards** (`00756dea4`, `4ad6576f7`, HOP-6), **argsort global memory** (`532f04bf6`, HOP-7),
  **FA ncols2 trimming** (`3829b077c`, HOP-9), **UE4M3/F8_E4M3 HIP decode** (`5c9cd370b`, HOP-6): keep every
  delivery FA instance/quant arm (`preserve.py`), run the relevant op matrices + prefill KLD.
- **OpenCL/Vulkan/WebGPU/Metal/SYCL/OpenVINO** additions: keep dispatch tables mutually consistent; out of scope
  for validation unless a shared file/guard is involved.

---

## 3. What stops the climb — the maintainer's gates

Stop, write it up, and **ask** before continuing, when a conflict would:

* delete, stub or disable a delivery arm, knob, `#define`, kernel, instance or file;
* change which mechanism owns a scheduling site, a fusion, or a residency decision;
* create, renumber, delete or merge a delivery block (`AGENTS.md` rule 14);
* accept an upstream implementation *in place of* a delivery one, for any reason short of an op-level
  measurement;
* reconcile `qwen4exp`, the MoE caches, the TQ family, the fusion dispatcher, the server KV admission/full-stop,
  inkling decode fusions, KV residency/streaming, or the tokenizer/vocab paths contrary to D401–D407 / D501+.

Ask the three questions in [`PROCEDURE.md`](PROCEDURE.md) §0 on every such conflict. If the answer is
"measure it", keep both arms and record the owed measurement in the ledger — never silently pick.

---

## 4. Layout of this campaign

| file | job |
|---|---|
| **this file** | charter: direction, reference points, named risks, stop gates |
| [`PROCEDURE.md`](PROCEDURE.md) | command-level manual for **one hop**; the three-questions rule; the guard |
| [`HOP-PLAN.md`](HOP-PLAN.md) | the 10 pre-computed hops over the 143 commits, each with its expected risk |
| [`HOP-PLAN.tsv`](HOP-PLAN.tsv) | machine-readable hop map (ordinal, sha, overlap, subject) |
| [`CONFLICT-MAP.tsv`](CONFLICT-MAP.tsv) | the 107 shared files × delivery block × upstream commits |
| [`TRAPS.md`](TRAPS.md) | carried-forward traps + the new ones this delta will meet |
| [`DECISIONS.md`](DECISIONS.md) | D401–D407 carried; D501+ for anything this climb opens |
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
4. Re-check `git -C ~/llama.cpp rev-parse origin/master` against the pinned snapshot `9c6a37dab` (T-42).

**End of every session, without exception:**

1. Record the hop in [`LEDGER.md`](LEDGER.md) — range, carry tree, per-file conflicts, every resolution and its
   class, guard verdict, gates run and verdicts.
2. Rewrite [`HANDOFF.md`](HANDOFF.md) so the next session starts cold without inference.
3. Any open question to `DECISIONS.md`; any owed measurement to the ledger **and** `TODO.md` (ask first).
4. `git -C ~/llama.cpp status` clean, no merge in progress.
5. Commit the campaign records on the delivery repo's `rebase-261224` branch.

**Validation at the end of every hop.** A hop owes the `all` build, the coherence arm, the guard, and the
per-hop gate ladder of `PROCEDURE.md` §5.1 (every PASS recorded with `scripts/gate-evidence.sh record --tree
<tree>`). The gate ladder runs at the end of EVERY hop, starting at HOP-1.

---

## 6. The end state

`release.json` re-cut at `9c6a37dab`, the block set applied strictly with `validate-set.sh` green,
`check-block-closure.py` at the ratchet or better, `check-rung-file-sets.py` green or explained by decision rows,
`preserve.py` green at the final point with every delivery function present, the full `MANIFESTS.md` release
ladder green, `optional/` (currently empty) reconciled, fork refresh and container verification per policy. A
re-cut is **not** a release: no tag, no fork push, no image publish until the campaign reaches the final tip and
the maintainer approves.
