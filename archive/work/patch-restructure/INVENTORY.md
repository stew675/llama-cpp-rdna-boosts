# INVENTORY — the measured evidence

Everything here is **measured** from `patches/` and from the r383 re-base's own record
(`wip/upstream-rebase-261129/RUNGS.md`, `DECISIONS.md`, `HANDOVER-R09.md`). Nothing is estimated. Where a
number came from a script, the script is reproducible; where it came from a rung, the rung is cited.

Regenerate the tables with `python3 INVENTORY-tools/measure.py` then `python3 INVENTORY-tools/render_map.py`
(T2 added both, plus `layer_closure.py` / `closure_classify.py` for the layer-level closure read and
`LAYER-RULES.tsv` for the assignment decisions).  The ad-hoc scripts originally used here were two
`glob`+regex passes over `patches/0*.patch`; the shipped tools supersede them and add the file/symbol
assignment of `LAYER-MAP.md`.  Measured today: 574 files, 0 unassigned; 1 590 delivery symbols; 134 contended
files; **49 block violations** and **95 upward layer references** (59 legal seams, 24 inversions, 11 hosted).

---

## 1. The set as it stands (r382)

19 default patches, applied to `919794500` → tree `c1d8dbbb438697b961dd768d3b80a448f12c8fa5`, tip
`a3ca9de0a`.

| block | files | hunks | added | removed | what it is |
|---|---:|---:|---:|---:|---|
| 0000 | 36 | 120 | 1068 | 273 | foundation: band uniformity, Meta, split axes |
| 0001 | 4 | 15 | 2901 | 49 | hybrid HIP all-reduce, RDNA4 gate |
| 0002 | 25 | 87 | 1504 | 114 | adaptive MTP draft depth |
| 0003 | 25 | 66 | 3373 | 31 | chunked gated-delta-net prefill |
| 0004 | 8 | 43 | 606 | 197 | BF16 KV cache + native BF16 tile FA |
| 0005 | 343 | 556 | 7849 | 768 | FA band, native quant K/V, derived kq mask, GQA-6 fold |
| 0006 | 11 | 24 | 3217 | 17 | MMB quantized prefill GEMM |
| 0007 | 14 | 78 | 1628 | 140 | k-quant boosts (mmvq VDR, Q6_K MMQ, Q1_0, grid pad) |
| 0008 | 38 | 194 | 5858 | 466 | fused kernels |
| 0009 | 75 | 388 | 19800 | 648 | host-resident MoE (iface, scheduler, Meta, slab, cache engine) |
| 0010 | 91 | 532 | 19398 | 5846 | slab, fusion dispatcher, async |
| 0011 | 52 | 189 | 13870 | 520 | qwen4exp hyper-connection |
| 0012 | 69 | 471 | 12484 | 1473 | campaign remainder (CPU wins, backend, topk-MoE norm/bias, transport) |
| 0013 | 19 | 31 | 545 | 15 | MTP draft vocabulary subset |
| 0014 | 51 | 217 | 8244 | 991 | streamed KV |
| 0015 | 16 | 160 | 4967 | 379 | UMA GTT expert store |
| 0016 | 10 | 39 | 705 | 31 | server prompt admission |
| 0017 | 9 | 23 | 974 | 7 | TQ1_0/TQ2_0 ternary on the GPU |
| 0300 | 12 | 24 | 123 | 17 | `-sm relaxed-tensor` (TEMPORARY, not in `v<N>`) |

**574 distinct files touched; 352 of them created by the delivery** (so ~222 are upstream-owned files that
receive delivery edits — those are the ones that need seams).

## 2. Contention — where a re-base is expensive

**134 of the 574 files are touched by more than one block.** A file touched by *k* blocks is a *k*-way merge
at every re-base, and the conflicts are the hard kind (same slot, different mechanism).

| blocks | file |
|---:|---|
| 15 | `ggml/src/ggml-cuda/ggml-cuda.cu` |
| 11 | `common/arg.cpp` |
| 11 | `src/llama-context.cpp` |
| 10 | `src/llama-model.cpp` |
| 9 | `ggml/src/ggml-backend-meta.cpp` |
| 8 | `common/common.cpp` |
| 8 | `common/speculative.cpp` |
| 8 | `include/llama.h` |
| 7 | `common/common.h` |
| 7 | `ggml/src/ggml-cuda/common.cuh` |
| 7 | `ggml/src/ggml.c` |
| 7 | `src/llama-context.h` |
| 7 | `src/llama-model.h` |
| 7 | `tests/test-backend-ops.cpp` |
| 6 | `ggml/include/ggml.h`, `src/llama-cparams.h`, `src/llama-graph.cpp`, `src/llama-graph.h` |

**Reading.** The top of this list is *exactly* the set of files a re-base fights over. `ggml-cuda.cu` at 15
blocks is the file upstream keeps reorganising (its fusion code moved to `fusion.cu`), which is why R08's
conflict region was 2301 lines. `common/arg.cpp` at 11 and `llama-context.cpp` at 11 are pure seam territory:
one option line, one handler call each.

**440 files are touched by exactly one block** — those are already ownership-aligned and need no restructuring
beyond being moved into the owning layer.

## 3. Dependency-closure violations (the D16 list)

The rung where each was discovered, and what it was:

| # | violation | found at | evidence |
|---|---|---|---|
| 1 | block **06** uses `MMVF_MAX_BATCH_SIZE_FLAT`, `bf16_src1_cache`, `ggml_cuda_bf16_src1_cache_on()` — all **block 10**'s | R06 | hoisted as `f44aedc73`, owned by block 10 in the re-cut; `DECISIONS.md` D16 |
| 2 | block **09**'s `moe-expert-cache.cu` uses `arena_bytes_delta`, `g_arena_dev_bytes_mirror`, `g_res_host_mirror` — **block 15**'s | R09 | the file is **byte-identical** to the r382 file (7409 lines, empty `diff`) and defines none of them; the definitions are patch 0015 ~lines 1900-1935 |
| 3 | block **09** uses `ggml_cuda_moe_transport_decide()` — **block 12**'s | R09 | block 09 only carries the call site (`0009` ~line 15471) |
| 4 | block **09** includes `ggml-cuda-moe-cache-hooks.cuh` for `ggml_cuda_device_h2d_gbps()` — the header is **block 10**'s (`new file mode` in `0010`) and is **absent from the ladder tree** | R09 | `awk` over the patches; `ls` on the tree |
| 5 | block **09** uses `ggml_cuda_cache_blocks_fusion()` and `moe_cache_redirect_fused()` — **block 09**'s own, but placed in the `ggml-cuda.cu` region that R09 deleted as "the D2 relocation" | R09 | `git show e66f6c5fd:...ggml-cuda.cu` lines ~7596, ~8450 |
| 6 | block **09**'s scheduler struct sizes three arrays with `GGML_SCHED_STAGE_SLOTS` — **defined by no patch at all** | R09 | grep over all 19 patches: only uses and a comment naming "default 8" |
| 7 | block **09**'s Meta backend refuses `GGML_BACKEND_SPLIT_AXIS_PER_DEVICE` — **block 0300**'s enum value | R09 | `0300` adds `= 12` |
| 8 | block **09**'s scheduler calls `ggml_backend_i::moe_cache_in_place` — **block 15**'s slot | R09 | hoisted at R09 by hand |
| 9 | block **09**'s split loop uses `pipe_on`, `pipe_n_buf`, `pipe_size`, `pipe_base[]`, `pipe_backend[]`, `pipe_n_ent[]`, `pipe_cur`, `pipe_held`, `pipe_wide_prev/cur`, `pipe_ent[][]`, `sched_stage_min_tokens_for()`, `pipe_k`/`pipe_n_host`/`pipe_host` — **block 12**'s ring | R09 | `0012` lines 3137-3138 for the locals; the struct fields are in neither block 09's tree nor 0012's applied hunks |

**Conclusion (measured, not argued):** the delivery's own block 09 **does not compile alone**. Four blocks
(09, 10, 12, 15) plus the temporary 0300 are entangled. This is why R09 had to be re-scoped twice and why the
maintainer chose to restructure.


## 3a. The same violations, found mechanically

`check-block-closure.py` (in this directory, prototype) reports **49 violations on the r382 set** in a few
seconds, and they are the same class as §3 — including the exact symbols the rungs found by hand:

```
block 0009  moe-expert-cache.cu        ggml_cuda_device_h2d_gbps            <- 0010   (R09's §3 item 4)
block 0009  ggml-backend.cpp           ggml_backend_dev_slab_stage_slots    <- 0010
block 0009  ggml-backend-meta.cpp      ggml_backend_dev_slab_set_stage_cap  <- 0010
block 0009  llama-context.cpp          ggml_backend_cuda_h2d_stage_used     <- 0010
block 0009  ggml-backend.h             ggml_backend_dev_slab_stage_region   <- 0010
block 0009  moe-expert-cache.cu        pool_rerank_from_heat_locked         <- 0012
block 0009  ggml-backend.cpp           moe_cache_serves_in_place            <- 0012
block 0010  moe-expert-cache.cu        pool_transport_name                  <- 0012
```

**Three things follow, and they are the campaign's justification:**

1. The coupling is **broader than the rungs had reached** — block 0009 reaches into block 0010's slab hooks
   and block 0012's pool policy in ways no rung had hit yet. Climbing further would have kept finding these
   one build at a time.
2. A **mechanical** check finds them in seconds, which is why T6 ships one: the manual discovery rate was one
   class per session.
3. The checker's name filter matters: with no filter it reports 1929 "violations" (upstream types like
   `size_t`); filtering to delivery-looking names not present in patch *context* lines gives the 49 above.
   T6 refines this (the FIELD heuristic is deliberately conservative) and adds the allowlist.

## 4. The seam surface — what must be documented at T3

Files that receive delivery edits and are therefore seam territory, by layer:

* **F0**: `ggml/include/ggml.h`, `ggml/include/ggml-backend.h`, `ggml/src/ggml-backend-impl.h`,
  `ggml/src/ggml-backend.cpp`, `ggml/src/ggml-alloc.c`, `ggml/include/ggml-alloc.h`
* **F1**: `ggml/src/ggml-cuda/ggml-cuda.cu`, `common.cuh`, `graph.cuh`, `ggml/src/ggml-cuda/CMakeLists.txt`,
  `ggml/src/ggml-hip/CMakeLists.txt`, `ggml/src/ggml-sycl/ggml-sycl.cpp` (cross-backend consistency)
* **F2**: `ggml/src/ggml-cuda/quantize.cu/.cuh`, `mmq.cuh`, `mmvq.cuh`, `mmvf.cuh`
* **F4**: `ggml/src/ggml-cuda/fusion.cu` (`fusion.cu` **only** — one anchor line + one alloc-dep anchor)
* **F5**: `src/llama-model.{cpp,h}`, `llama-graph.{cpp,h}`, `llama-context.{cpp,h}`, `llama-cparams.h`,
  `llama-ext.h`, `llama-model-loader.{cpp,h}`, `llama-kv-cache.cpp`
* **F6/F7**: `common/arg.cpp`, `common/common.{cpp,h}`, `common/speculative.{cpp,h}`,
  `tools/server/*`, `tools/llama-bench/*`, `include/llama.h`, `tests/*`

## 5. Ownership candidates (files that already belong to one block)

440 files are single-block. They need no seam work — only a layer assignment and a move into the owning
layer's block. The restructure's cost is concentrated in the ~134 contended files, and within those, in the
~20 at the top of §2.

## 6. What the r383 campaign already provides this campaign

| artifact | use here |
|---|---|
| branch `rebase-r383`, R00-R08 landed, gate-green | the **reference implementation** in upstream's idiom for ~half the delivery: FA (05), MMB (06), k-quant (07), fusions (08), plus the P24 all-reduce, MTP, GDN, BF16 KV |
| `RUNGS.md` §R05.8 | the 8× placement lesson (why a verbatim move still needs an op-level read) |
| `RUNGS.md` §R08.2–R08.5 | the D2 resolution (one dispatcher), the explicit-scale family, the four alloc-dep rules |
| `DECISIONS.md` D1-D17 | every mechanism question already decided, with the measurement |
| `HANDOVER-R09.md` §3a/§3b | the exact hoist list (this file's §3) |
| the trap list (§10 of `HANDOVER-R08.md`) | the checklist for the re-cut |
