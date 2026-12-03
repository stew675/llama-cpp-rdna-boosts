# FOUNDATIONS — the layer model

The delivery's patch blocks are currently a **web**: block *N* assumes blocks 1..N-1 as a *set*, and in
several measured cases it assumes code that only arrives in a **later** block. A re-base must therefore
re-derive the whole web on every upstream change.

This campaign turns the web into a **stack of foundations**: layer *F(k)* may reference only *F(0..k-1)*.
The rule is one sentence, and `check-block-closure.py` (T6) enforces it mechanically:

> **No block may reference a symbol, header, struct field, `#define`, CLI option or environment variable
> that a LATER block introduces.**

That single property is what makes each block *independently applicable* and *independently testable*, which
in turn is what stops a rung's gates being vacuous (the r383 campaign's R09 produced three
"vacuous-by-construction" gate readings for exactly this reason — see
`wip/upstream-rebase-261129/RUNGS.md` §R08.7).

---

## 1. Why layers rather than "features"

Because the failures are placement failures, not feature failures. Three measured examples:

| what happened | why a layer model prevents it |
|---|---|
| Block 09's `moe-expert-cache.cu` *uses* `arena_bytes_delta` (block 15), `ggml_cuda_moe_transport_decide` (block 12), `ggml_cuda_device_h2d_gbps` (block 10's **header**) and defines none of them | under F3/F1 the arena accounting and the transport selector are **foundations** the expert cache calls *down* into. The cache cannot be authored before them, so no violation is expressible |
| Block 06 uses two block-10 symbols (`MMVF_MAX_BATCH_SIZE_FLAT`, `bf16_src1_cache`) | the BF16 src1 cache is `F2` (quant/dispatch API); `F2` precedes the `F3` MMB family |
| `GGML_SCHED_STAGE_SLOTS` is defined by **no patch**, yet sizes three arrays in block 09's scheduler struct | every `#define` and struct field belongs to exactly one foundation, so "defined nowhere" is a closure-check failure, not a mystery at rung 9 |

## 2. The layers

`F0` and `F1` are deliberately small and boring: they exist so that later layers never have to reach into
upstream's core files again. `F3` is where almost all the code lives, which is correct — kernels are the
delivery's product.

### F0 — ggml core plumbing
**Owns:** the generic iface slots upstream does not have (`stage_buffer`, `stage_upload`, `stage_gather`,
`stage_wait`, `stage_d2d`, `stage_h2d_gbps`, `stage_input`, the `moe_cache_*` hook family, and the
`ggml_backend_graph_optimize_params` fields the delivery adds: `add_scratch`, `has_eval_callback`,
`full_graph`, `marks_only`, `allocs_only`), the split-axis enum values the delivery adds, and the shared
`#define`s (`GGML_SCHED_STAGE_SLOTS`, `GGML_SCHED_PIPE_MAX_BUFS`, `GGML_MAX_SRC`).

**Touched upstream files:** `ggml/include/ggml.h`, `ggml/include/ggml-backend.h`,
`ggml/src/ggml-backend-impl.h`, `ggml/src/ggml-backend.cpp`, `ggml/src/ggml-alloc.c`.
**Seam form:** *declarations only, plus the one generic dispatch the scheduler already performs.* F0 adds no
policy.
**Current content:** the shared parts of `0000`, plus every later block's additions to those files, pulled
forward.

### F1 — CUDA backend scaffolding
**Owns:** the delivery's `ggml_cuda_context` additions (pool stack, the q8_1 cache, the GDN deferred
gathers, graph state), `common.cuh`'s delivery helpers (`warp_reduce_sum` DPP-XOR, the typed loaders, the
band helpers), the **pool/slab/arena** implementation, `graph_optimize`, graph capture/replay, and the
**single dispatcher extension point** (see `SEAMS.md` §3).

**Touched upstream files:** `ggml/src/ggml-cuda/ggml-cuda.cu`, `ggml/src/ggml-cuda/common.cuh`,
`ggml/src/ggml-cuda/graph.cuh`.
**Seam form:** one call line each in `graph_optimize`/`graph_compute`; the bodies live in delivery TUs.
**Note on the slab/arena:** this is the delivery's performance foundation and upstream has no equivalent.
It belongs here and everything else calls *down* into it. It is also the canonical example in the standing
directive: **it is never a candidate for replacement by an upstream mechanism.**

### F2 — quantize and dispatch API
**Owns:** the `quantize.cu/.cuh` surface — `type_src1` (native BF16 src1), `n_chunks` (the gfx1151 halo-box
merge), `glu`/`swiglu` quantizers, the few-row/WMMA variants — and the **signatures** of `mmq`/`mmvq`/`mmvf`
that the families call. Signatures here, kernels in F3.

**Seam form:** the delivery's header is the contract; upstream files receive the widened signatures and the
call sites, nothing else.
**Current content:** `0007`, the API half of `0008`, `0005`'s quantizer call sites.

### F3 — kernel families (the bulk)
One family per TU set, **no cross-family calls** (only downward into F1/F2):

| family | TU(s) | today |
|---|---|---|
| FA tile/mma/band, native K/V, derived kq mask, GQA-6 fold | `fattn-*`, `template-instances/fattn-*` | `0004`, `0005` |
| GDN (chunked, conv, store, gather deferral, gate/beta) | `gated_delta_net*`, `gdn-conv*` | `0003`, part of `0008`/`0012` |
| MoE (MMB, topk-moe, weighted reduction, host pool) | `mmb*`, `topk-moe*`, `moe-weighted-reduction*` | `0006`, `0012` |
| expert cache / slab / arena *engine* | `moe-expert-cache*`, `ggml-cuda-slab*`, `ggml-cuda-arena*` | `0009`, `0010`, `0015` |
| norm / norm-gated / L2 | `norm*`, `norm-gated*` | `0008`, `0012` |
| unary / softplus chains | `unary*` | `0008` |
| PLE conv, set-rows | `ple-conv*`, `set-rows*` | `0008`, `0012` |
| TQ ternary | `tq-*` | `0017` |
| qwen4exp hyper-connection | `dsv4-hc*` | `0011` |

### F4 — the fusion extension
**Owns:** exactly one delivery TU (`fusion-ext.cu` say) holding the delivery's matchers and arms, plus the
**call-line seams** in upstream's `fusion.cu`. Arms only: no kernels (they are F3), no new mechanism.

> **T2 amendment (2026-11-29, decision D-A — needs the maintainer's ratification, `LAYER-MAP.md` §2).**
> Measured: there are **105 fusion-shaped symbols across 20 files**, and the arms call their own file's
> *statics* (`mmq.cu`, `mmvq.cu`, `norm.cu`, `gated_delta_net.cu`, …).  Gathering them into one TU is not a move
> — it needs every family's statics exported, i.e. a rewrite of ~100 functions, which rule 13 forbids.  So the
> map reads F4 as the **extension point**: an arm stays in the TU that implements it (owned by *that* TU's
> layer), and F4 owns the ordering TU, the dispatcher's own matchers, the fusion kill switches, and the two
> anchors in upstream's `fusion.cu`.  Effect, measured: the `F3→F4` upward references go 20 → 0 and `F2→F4`
> 12 → 2 (the two residuals are `HOSTED` moves, `LAYER-MAP.md` §5).

**Why this layer exists at all:** it is the layer the r383 re-base spent two sessions on. Upstream moved its
dispatcher from `ggml-cuda.cu` to `fusion.cu`; the delivery had authored arms in `ggml-cuda.cu` (block 08) and
moved them to `ggml-cuda-try-fuse.cu` (block 10). Three placements for the same code, replayed at every
re-base. Under this model the arms never move again: only the anchor line in upstream's file does.

### F5 — model / loader / graph
`src/llama-model*`, `src/llama-graph*`, `src/llama-context*`, `src/llama-cparams.h`, `src/llama-ext.h`,
`src/llama-model-loader*`. Seam form: **one option/field registration line + one handler call**, handler in a
delivery TU. Contention here is the worst in the set (11, 11, 10 blocks respectively).

### F6 — runtime features
Streamed KV (`--kv-window`, `--kv-attendance-pool`, the MTP draft ring), the UMA GTT expert store / the
`-lme` host-expert budget, the server (admission, KV full stop, fair share, parking), the speculator, and the
CLI/args surface.

### F7 — docs and env catalogues
`ENVIRONMENT.md` / `DIAGNOSTIC.md` sections, `patches/README.md` notes, and the three **generated** tool docs
(`tools/{cli,completion,server}/README.md` — a block that adds an option owes a regeneration, folded into the
last official block touching `common/arg.cpp`, never into `0300`).

## 3. Mapping today's blocks to layers

**T2 has produced the exhaustive per-file / per-symbol map in [`LAYER-MAP.md`](LAYER-MAP.md)** (with the
generated tables in [`LAYER-MAP-TABLES.md`](LAYER-MAP-TABLES.md) and the instruments in
[`INVENTORY-tools/`](INVENTORY-tools/)).  Measured there: 574 files and 1 590 delivery symbols, **0
unassigned**; 95 upward *layer* references, of which 59 are legal seams, 24 are inversions and 11 are hosted
family code; and a proposed block numbering for the maintainer's approval.  Where this section's sketch and
the map disagree, **the map is the measurement** — most notably on F4 (decision **D-A**: F4 is the extension
*point*, not a museum of every arm) and on knobs (**D-B**: a knob is owned by the layer that reads it).

The sketch below is the original shape, kept as the record of what T2 was asked to resolve.

This is the shape, not the final answer — T2 produces the exhaustive per-symbol map and the maintainer
approves the numbering before any re-cut.

| today | layer(s) | note |
|---|---|---|
| `0000` foundation (band uniformity, Meta, split axes) | **F0 + F1** | it is the scaffolding block; it will split |
| `0001` all-reduce | **F1** (backend) + **F6**? | the transport is F1's; the policy is a feature |
| `0002` adaptive MTP | **F5 + F6** | draft depth policy + args |
| `0003` chunked GDN | **F3** | plus its F2 quantizer needs |
| `0004` BF16 KV + native BF16 tile FA | **F1 + F2 + F3** | *the BF16 foundation*; see §4 |
| `0005` FA band, native quant K/V, kq mask, GQA-6 fold | **F3** (+ 343 template instances) | largest file count in the set |
| `0006` MMB | **F3** | needs F2's BF16 src1 cache (today it reaches into block 10) |
| `0007` k-quant boosts | **F2 + F3** | split: the API half is F2 |
| `0008` fused kernels | **F3 + F4** | split: kernels F3, arms F4 |
| `0009` host-resident MoE (iface, scheduler, Meta, slab, cache engine) | **F0 + F1 + F3 + F5** | the rung that broke; splits four ways |
| `0010` slab/fusion dispatcher/async | **F1 + F4** | the dispatcher half dissolves into F4's seams |
| `0011` qwen4exp hyper-connection | **F3 + F4 + F5** | kernels, arms, model |
| `0012` campaign remainder | **F1 + F2 + F3 + F6** | a grab-bag; must be split by area |
| `0013` MTP draft vocab subset | **F5 + F6** | |
| `0014` streamed KV | **F6** (+ F0 hooks) | |
| `0015` UMA GTT expert store | **F1 + F3 + F6** | the arena accounting is F1/F3 |
| `0016` server admission | **F6** | |
| `0017` TQ ternary | **F2 + F3** | |
| `0300` relaxed-tensor (TEMPORARY) | **F0/F1** | still out of `v<N>`; the layer map keeps it separate |

**The re-cut almost certainly turns 19 web-blocks into more, smaller, stacked blocks.** That is the intended
outcome and the maintainer approves the final count (rule 14). A larger *number* of foundation stacks is
cheaper than a smaller number of interconnected ones: the r383 campaign is the measurement.

## 4. The BF16 foundation (treated as a first-class layer, not a feature)

A primary feature of the delivery is **optimized native BF16 support for RDNA3 / RDNA3.5 / RDNA4**, and it is
spread across the delivery rather than sitting in one block: the KV cache (`0004`), the native BF16 tile FA
(`0004`), `type_src1` in the quantizers (`0007`/`0008`), the BF16 dst arm of `rms_norm_mul_rope` (`0008`),
the BF16 src1 cache (`0006`/`0010`), and the per-tensor activation precision policy (`0009`).

The layer model makes that explicit: **`F1` owns the BF16 arithmetic and cache plumbing, `F2` owns the typed
quantizer surface, `F3` owns each kernel's BF16 arm.** No layer may quietly downgrade a BF16 path to F16/F32
to make a move easier — that is a behaviour change and fails `ACCEPTANCE.md` (the BF16 arms are exactly the
kind of thing a symbol-set check alone will not catch, which is why the bit-identity arms are enumerated).
