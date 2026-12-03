> **THIS CAMPAIGN IS PARKED (2026-11-29).**  Do not climb it further: read `PARKED.md` in this
> directory.  Its successor is `wip/patch-restructure/` (restructure into foundations, against the unchanged
> r382 base) followed by `wip/upstream-rebase-r383-restructured/` (the re-base afterwards).  This file stays
> as the record of where R09 stopped and why.

# HANDOVER — R09 onward, the r383 upstream re-base

## STANDING DIRECTIVE — how delivery code may be dropped (maintainer, 2026-11-29)

> **This section is MANDATORY in this handover and in EVERY subsequent handover of this campaign.  Copy it
> verbatim into each new `HANDOVER-RNN.md`.  It does not expire, it is not superseded by a later decision,
> and no rung may be closed without it being reproduced.**

**One of the primary features of the delivery repo is OPTIMIZED NATIVE BF16 SUPPORT for all RDNA3 / RDNA3.5 /
RDNA4 architectures** (stated in `AGENTS.md` and `INVARIANTS.md`).  The delivery repo exists to **override
upstream's inefficiencies**.  When rebasing, delivery code may be dropped **only** for something that is
**functionally AND performance-wise identical**.  Almost always, when the delivery repo has something in it,
it is there because it performs **up to 3× faster** than the upstream version.  Blindly dropping a delivery
change without verifying why it exists is precisely the wrong thing to do.

**What this means in practice, every rung:**

1. **A delivery override is presumed load-bearing.**  The burden of proof is on the *removal*, not on the
   code.  "Upstream's is newer / cleaner", "the old code is a copy" and "it is unreachable" are not evidence
   (`AGENTS.md` rule 13 already says this; this directive says the *default* is to keep).
2. **Prefer a union to a choice.**  If both forms can coexist — a second matcher, a second arm, a widened
   signature with defaults, a guarded branch — keep both and let the measurement decide.  Only pick a side
   when the two are mutually exclusive *in the same slot*.
3. **Never resolve a region by "take ours" or "take theirs" wholesale.**  Enumerate the differing lines and
   classify each: *union* / *delivery wins (with a reason)* / *upstream superset (with a proof)*.  A region
   whose sides differ is never "identical by inspection".
4. **Removal needs an op-level read on the shapes the code serves** — `test-backend-ops perf`, a kernel
   census, a VGPR/LDS read — not an end-to-end `llama-bench`, and never a green gate ladder alone
   (`AGENTS.md` rule 13; `RUNGS.md` §R05.8).
5. **If it cannot be measured here, it is OWED — never assumed.**  Keep the code and record the debt.
6. **A delivery arm that cannot fire yet is still kept.**  Its helpers may belong to a later block (the
   delivery's blocks are not dependency-closed — D16); that is a *hoist*, not a deletion.
7. **BF16 is a first-class requirement, not an optimisation to trade away.**  Anything touching the BF16
   path (K/V cache arithmetic, the tile/mma FA instances, the quantize/`type_src1` surface, the compute
   precision policy) is assumed to be there for the delivery's native-BF16 feature.

**Failure mode this directive exists to prevent:** at R08 the explicitly-scale-aware gate/up/GLU family
(`ggml_cuda_get_mul_mat_scale`, `ggml_cuda_get_mul_mat_id_scale`, the scale-aware
`mul_mat_q_fusion_matches`, the 212-line arm, two NVFP4 alloc-dep rules) was taken from upstream and the
delivery's family dropped as "superseded by upstream's tensor-scale mechanism" — with no measurement.  It
was restored after the maintainer's correction.  At R09 the same instinct dropped block 09's DPP-XOR arms
from the `float`/`float2` warp reductions (a documented `ENVIRONMENT.md` speedup) while the auto-merge had
correctly kept them in the `int` variant.  Both are in the record; do not repeat them.

## 0. State of R09 (UNFINISHED — read this before anything else)

**R00–R08 are landed** (`RUNGS.md`, `DECISIONS.md`).  **R09 (block 09, `e66f6c5fd`) is IN PROGRESS and NOT
committed.**  The cherry-pick is in a deliberately preserved working state in `~/llama.cpp`
(branch `rebase-r383`, tip still `7a4213350`).

What is resolved and *why* (details in `RUNGS.md` §R09 once it is written):

| file | state |
|---|---|
| `ggml-cuda/CMakeLists.txt`, `ggml-hip/CMakeLists.txt` | block 09's FA build-order block (pure insertion) |
| `ggml-cuda.cu` | D2: block 09's copies of the dispatcher deleted; its 4 `try_fuse` hunks merged into `fusion.cu` by `git merge-file` (3 conflicts, all resolved) |
| `fusion.cu` | block 09's `should_fuse_mul_mat` 9-param form (with defaults) + upstream's `scaled_mm` + block 09's `ggml_cuda_glu_q8_1_mark` + the extracted shared-expert arm; the two predicates moved to `mmvq.cu` (upstream's *stronger* bodies) |
| `mmvq.cu` | upstream's `should_fuse_mul_mat_vec_q` (typed src1: F32\|BF16 — proved by `quantize_launch_typed`) and `match_shared_expert` (adds the src-scale refusal) at block 09's location |
| `common.cuh` | **union, per the directive**: block 09's DPP-XOR arm preferred + upstream's `warp_reduce_sum_impl` as the fallback, in all three variants; `-DGGML_HIP_NO_DPP_XOR` genuinely restores `__shfl_xor` |
| `llama-model.cpp`, `llama-model-loader.cpp`, `llama-context.cpp`, `ggml-sycl.cpp` | unions (upstream `load_prec_policy` / `scale_meta` / `type`+`#endif` / stage_iface+`graph_optimize`); `sched_copy_experts` = block 09's, **evidenced**: the copy callback is a gate and upstream's version would preempt the delivery's staging |
| `ggml-backend-meta.cpp` | unions + block 09's `get_tensor_impl` fold (handles offsets; upstream asserts `offset == 0`) |
| `ggml-backend.cpp` | **BLOCKED** — see §1 |

### §1 The R09 blocker (a decision, not a bug)

Block 09's `ggml_backend_sched_copy_input` rewrite depends on the staging-transport layer: `pipe_on`,
`pipe_n_buf`, `pipe_size`, `pipe_base[]`, `pipe_backend[]`, `pipe_n_ent[]`, `pipe_cur`, `pipe_held`,
`pipe_wide_prev/cur`, `pipe_ent[][]`, `GGML_SCHED_STAGE_SLOTS`, `sched_pipe_choose_bufs`,
`sched_stage_min_tokens_for`.  **These are in neither block 09's own tree nor block 12's patch** — the
delivery's *default apply* gets them from block 12, so this is the D16 non-closure, but much larger than
R06's two symbols.  Two candidate resolutions, and **this is the maintainer's call (`AGENTS.md` rule 14)**:

* **(a) Hoist block 12's transport slice into R09** as a rung repair (owned by block 12 in the re-cut).
  Pulls a later block's feature forward — a block-boundary move.
* **(b) Land R09 with upstream's `copy_input`** (it builds and is correct) and let the delivery's scheduler
  staging arrive with **R12**, which owns the transport ring.  Defers delivery code explicitly rather than
  dropping it; `sched_copy_experts` and the expert-staging gates are re-read at R12.

Applied so far as R09 rung-repair hoists (both needed either way): `GGML_SCHED_STAGE_SLOTS` (documented
default 8) and `#define`/struct placement, plus `ggml_backend_i::moe_cache_in_place` (block 15) and
`GGML_BACKEND_SPLIT_AXIS_PER_DEVICE` (block **0300**) in the two headers.  Those four hoists are recorded
with their owning block.

### §2 Technique that works (reuse it)

For a file both sides rewrote heavily, **do not resolve region-by-region on git's auto-merge output** — that
merge can silently drop one side's additions (it dropped block 09's `ggml-backend.cpp` pipeline machinery and
its header hunks).  Instead take the three merge stages and merge the *whole file*:

```bash
git show :1:path > base; git show :2:path > ours; git show :3:path > theirs
git merge-file -p --diff3 ours base theirs > merged    # 8 conflicts instead of 4, on a base that keeps both sides
```

then splice the resolved spans back, watching for a duplicated tail when a hand-built function replaces
several conflict regions at once (it bit twice at R09; check the brace balance at the seam).

### §3 The blocker, precisely (so it is not re-derived)

Block 09's split loop and `ggml_backend_sched_copy_input` reference **block 12's** transport state and
helpers, which block 12's patch defines:

| symbol | declared by |
|---|---|
| `int pipe_n_host = 0;` / `int pipe_k = -1;` | patch **0012**, lines 3137-3138 |
| `sched_stage_min_tokens_for()` | patch **0012** (0009 only calls it) |
| `sched_pipe_choose_bufs()` | patch **0009** line 6107 — but reaches block 12 state |
| `pipe_wide_prev` / `pipe_wide_cur` | patch **0012** |
| `moe_cache_residency` | block 15's family |
| `GGML_SCHED_STAGE_SLOTS` | defined in **no** patch (documented default 8 — hoisted at R09) |
| `GGML_BACKEND_SPLIT_AXIS_PER_DEVICE` | patch **0300** (hoisted at R09) |
| `ggml_backend_i::moe_cache_in_place` | patch **0015** (hoisted at R09) |

So block 09's scheduler slice is **not** self-contained: it is the front half of a feature block 12 completes.
Remaining build diagnostics after the whole-file merge: `pipe_k` ×3, `input` ×3, `sched_stage_min_tokens_for` ×2,
`moe_cache_residency` ×2, `data` ×1 — i.e. exactly the block-12/15 symbols above, plus scope damage inside the
hand-spliced `copy_input` seam.


### §3a MEASURED COST OF (a) — it is not one block's slice, it is three blocks

The maintainer chose (a) (hoist block 12's transport slice into R09).  Working it through to a build shows
the coupling is much deeper: block 09's **expert-cache engine** (`moe-expert-cache.cu`, 4000+ lines, new in
block 09) is co-designed with block 12's transport and block 15's store.  The last build reached the C++ layer
green (`ggml-backend.cpp`, `ggml-backend-meta.cpp`, `fusion.cu`, `mmvq.cu`, `common.cuh` all compile) and then
stopped on seven symbols, **every one of which is owned by block 12 or block 15**, not block 09:

| symbol | used by block 09 | defined by |
|---|---|---|
| `arena_bytes_delta` | `moe-expert-cache.cu` | block **12/15** |
| `g_arena_dev_bytes_mirror` | `moe-expert-cache.cu` | block **12/15** |
| `g_res_host_mirror` | `moe-expert-cache.cu` | block **12/15** |
| `ggml_cuda_moe_transport_decide` | `moe-expert-cache.cu` | block **12** (transport selector) |
| `ggml_cuda_device_h2d_gbps` | `moe-expert-cache.cu` | block **12** (fill probe) |
| `ggml_cuda_cache_blocks_fusion` | `moe-expert-cache.cu` | block **10** (dispatcher pre-pass) |
| `moe_cache_redirect_fused` | `moe-expert-cache.cu` | block **10** |

So (a) is not "a rung repair": it is **landing the coupled transport/arena/store slice of blocks 10, 12 and 15
inside block 09's rung**.  That is a block-structure change well beyond what a hoist is for, and it must be
re-decided before the ladder proceeds.  Options:

* **(a1)** Declare R09 a *combined rung* (block 09 + the coupled 10/12/15 slice) and continue — honest, but it
  makes the ladder 12 rungs instead of 19 and moves three features' validation into R09.
* **(a2)** Re-scope: land R09 with upstream's `copy_input` and the *interface* half of block 09 (iface slots,
  Meta, headers, the callbacks), and move block 09's expert-cache engine to the rung where blocks 12/15 land.
  This defers delivery code explicitly, with its owners named, rather than dropping it.
* **(a3)** Order the ladder by the delivery's own dependency closure instead of by block number (that is the
  `TODO` #397 hoist campaign, now clearly the right long-term fix).

Everything still uncommitted in `~/llama.cpp`; `git cherry-pick --abort` returns to the clean R08 tip.


### §3b (a1) executed to its limit — what "combined rung" actually costs, measured

The maintainer chose **(a1): declare R09 a combined rung**.  Carrying that out established the true size.

**Proof that block 09 cannot compile alone, at the source level (not a merge artefact):** block 09's
`moe-expert-cache.cu` in `git show e66f6c5fd:...` is **byte-identical** to the file in the ladder tree
(7409 lines, `diff` empty) — and it *uses* `arena_bytes_delta` (8×), `g_res_host_mirror` (3×),
`g_arena_dev_bytes_mirror` (3×), `ggml_cuda_moe_transport_decide` (2×) and `ggml_cuda_device_h2d_gbps`
while defining **none** of them, in that file or anywhere in block 09's `ggml-cuda.cu`.  So the delivery's
own block 09 does not build without later blocks.  This is D16 at its most concrete.

**Where the missing pieces actually live** (the exact hoist list for a1):

| piece | location | owner |
|---|---|---|
| the arena residency block: `g_arena_dev_bytes[]`, `g_arena_dev_bytes_mirror[]`, `g_res_host_mirror[]`, `arena_bytes_changed()`, `arena_bytes_delta()`, `residency_host_refresh_locked()` fwd decl | patch **0015**, ~lines 1900-1935 (coherent ~40-line unit) | block **15** |
| `ggml_cuda_moe_transport_decide()` | block **12**; block 09 only carries the call site (`0009:~15471`) | block **12** |
| `ggml_cuda_device_h2d_gbps()` | `ggml-cuda-moe-cache-hooks.cuh` — **the header does not exist in the ladder tree**, it is block **10**'s file | block **10** |
| `ggml_cuda_cache_blocks_fusion()`, `moe_cache_redirect_fused()` | block 09's `ggml-cuda.cu` (deleted wholesale at R09) — `git show e66f6c5fd:...ggml-cuda.cu` lines ~7596 and ~8450 | block **09** (restore) |

So (a1) is **four blocks, not one plus a slice**: 09 (restore its own deletions) + 10 (the hooks header) +
12 (the transport selector) + 15 (the arena accounting).  Blocks 12 and 15 are themselves large
(transport pipeline, expert store), so a1 is a multi-block merge campaign in its own right.

**Do NOT stub the transport selector or the fill probe to get a green build**: stubbing
`ggml_cuda_moe_transport_decide` / `ggml_cuda_device_h2d_gbps` changes which fill path runs and would
silently trade exactly the throughput the standing directive protects.

**Recommendation now (the maintainer's own observation agrees):** the rungs are too interconnected for
block-order climbing — do **(a3)**: order the ladder by the delivery's dependency closure (this is `TODO`
#397, and R09 is its proof), or run a1 as its own campaign.  Either way, **R08 is landed and green** and
nothing here is lost.

### §4 Recovery of the working state

`~/llama.cpp` has the R09 cherry-pick **in progress**; the branch tip is still `7a4213350` and nothing is
committed.  To abandon and return to the clean R08 rung: `git cherry-pick --abort`.  The analysis above and the
merge artifacts in `~/deliv-check/r09/` (`wb.1/2/3` = the three merge stages of `ggml-backend.cpp`,
`wb.merged` = the whole-file 3-way merge, `ci.*` = the `copy_input` 3-way) are the reusable output; the
whole-file merge is the correct base and is 245 lines larger than the region-by-region result.
