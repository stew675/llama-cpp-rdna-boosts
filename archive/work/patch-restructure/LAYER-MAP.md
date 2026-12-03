# LAYER-MAP — the layer → content map (T2 deliverable)

**Status 2026-11-29: MEASURED, and §7's block numbering is APPROVED by the maintainer** (`AGENTS.md` rule 14), and
**re-confirmed on 2026-11-29 as the numbering the T7 re-cut CUTS ON** — *"I 100% confirm layer based blocks as it is the
only way we're going to be able to easily do rebases against upstream in future. We will be dropping the current block
categorizations as a matter of necessity. We can still broadly label them according to the features that they have at
their highest level even if the infrastructure to support those features may be defined in the foundational patch
blocks."*  So: a block **is** a layer; the **label** in §7's *content* column names the highest-level feature it
carries, the **content** is that layer plus whatever foundational infrastructure the feature needs, and today's
web-block ids survive only as the attribution oracle inside `patches/`.  T2 is accepted; T3-T6 are done; T7 is the
re-cut.  §5 carries the measured **upstream-forced vs delivery-authored** split of the
dependency findings, which is the input to "is a separate de-inversion campaign needed?" — the answer is **no**
(§5.1: five delivery-authored direct calls, one mechanism, half a session, paid inside T4).

This file is the *judgement* half: the rule, the three structural decisions, each layer's owned content and
seam surface, the dependency inversions the re-cut must remove, and the proposed block numbering.
[`LAYER-MAP-TABLES.md`](LAYER-MAP-TABLES.md) is the *mechanical* half — **generated** from the measurement, so
it cannot drift: every one of the 574 touched files and every one of the 1 590 delivery symbols appears there
with its owner layer.

Reproduce it all:

```bash
cd wip/patch-restructure/INVENTORY-tools
python3 measure.py            # inventory.tsv (files), symbols.tsv (symbols), closure.txt (the block check)
python3 render_map.py         # LAYER-MAP-TABLES.md
python3 layer_closure.py      # layer-closure.txt  (upward layer references; exits 1 while any exist)
python3 closure_classify.py    # layer-closure-verdicts.txt (SEAM / INVERT / HOSTED buckets)
```

Measured result: **574 files, 0 unassigned; 1 590 delivery symbols, 0 unassigned; 134 contended files; 49
block-closure violations; 80 upward *layer* references, of which **58 are legal seams**, **5 are real
inversions**, **9 are hosted family code**, **7 are late-bound plugin lookups** and 1 is a test-harness helper.**

The 80 are classified *against the source*, not by name: `closure_classify.py` checks whether the symbol is
called directly or appears as a **string** in a proc-address lookup, because the delivery uses upstream's own
plugin idiom in the places that look worst (`ggml_backend_reg_get_proc_address(reg,
"ggml_backend_cuda_kv_region_buft")` from `llama-kv-cache.cpp`).  A string is not a dependency.

---

## 1. The rule, stated precisely

The campaign's one-line rule needs two parts, because a call *up* the stack is sometimes the whole point (a
kernel family is called by the dispatcher, and the dispatcher's file belongs to a lower layer):

> **R1 — code closure.**  Code *owned* by `F(k)` may reference only `F(0..k-1)` symbols, headers, struct
> fields, `#define`s, options and env vars.
>
> **R2 — the seam rule.**  An `F(k)` file may contain a call into `F(j>k)` **only if** (a) it is one delivery
> entry point that can *decline* (`0`/`false` = not ours), (b) it is registered in `SEAMS.md` §4 with its
> anchor line, and (c) **the call line arrives with `F(j)`'s block**, so a build without that block has no
> such line.

R2(c) is the property that makes a block independently applicable, and it is precisely what the block-level
checker already measures: its 49 violations are R2(c) failures (a line that arrives *before* the thing it
calls).  The r383 re-base's "vacuous-by-construction" gate readings are the same failure seen from the gate
side.

Corollary used everywhere below: **a lower-layer *file* may host a higher layer's seam line; a lower-layer
*body of code* may not depend on a higher layer.**  That distinction is what lets `ggml-cuda.cu` (F1) hold
one call line per kernel family (F3) without F1 depending on F3.

## 2. The three structural decisions this map makes (each one measured, each one yours to overturn)

### D-A — `F4` is the fusion **extension point**, not a museum of every arm

`FOUNDATIONS.md`'s sketch said "one delivery TU holding the delivery's matchers and arms".  Measured on the
tree: there are **105 fusion-ish symbols across 20 files**, and the arms call each other's *file-static*
helpers (`static` in `mmq.cu`, `mmvq.cu`, `norm.cu`, `gated_delta_net.cu`, …).  Moving them into one TU is not
a move — it needs every family's statics exported, i.e. a rewrite of ~100 functions, which `AGENTS.md` rule 13
and the standing directive forbid (`INVENTORY.md` §3a's `DUPLICATE`/`MISSING` classes are exactly what such a
rewrite produces).

**Decision as mapped:** an arm stays in the TU that implements it (so it is owned by *that* TU's layer —
`F2` for the quant-family arms, `F3` for the kernel families), and **`F4` owns** the ordering TU
(`ggml-cuda-try-fuse.cu`), the dispatcher's own matchers (`ggml_cuda_should_fuse_mul_mat`,
`ggml_cuda_try_fuse`, the `GGML_CUDA_FUSE_*` switches of the dispatcher), and the two anchors in upstream's
`fusion.cu`.  With that reading, the measured `F3→F4` upward references go from **20 to 0** and `F2→F4` from
**12 to 2** — the residual two are the `HOSTED` items in §5.

### D-B — a knob is owned by the layer that **reads** it; `F6` owns the registration line, `F7` the catalogue

An env var or CLI option is not "owned" by the file that first defines it; it is owned by the code whose
behaviour it changes.  So: **owner = the lowest layer that reads the name**; `common/arg.cpp` (F6) carries the
one `add_opt()` line, and `ENVIRONMENT.md`/`DIAGNOSTIC.md` (F7) carry the documentation.  Measured effect: 46 symbols reassigned, and the
knob-related upward references drop to zero.  **D-B also corrected a mistake in the first cut of this map**:
`seq_park`/`park_move`/`park_compact`/`park_refresh` are *defined and called inside `src/`* (the KV cache's own
mechanism, F5) — only the server *policy* (`LLAMA_SERVER_PARK_IDLE_SLOTS`, `tools/server`) is F6.  Treating
them as F6 invented 10 "inversions" that do not exist; they are gone from §5.

### D-C — a test belongs to the layer of the code it **gates**

So a red gate names the layer to look at, and moving an arm without moving its gate is visible.  16 test files
assigned (`test-backend-ops` → F3, `test-fusion-gate-beta-multiseq` → F4, `test-alloc` → F0,
`test-arg-parser` → F6, …); `tests/CMakeLists.txt` stays F0 build glue.  Two delivery tests are the
campaign's own oracle and are therefore named in `ACCEPTANCE.md` rather than absorbed: `test-logits-width-probe`
(F3, arm 8) and `test-backend-ops` (F3/F2, arm 9).

## 3. The layers: owned content, and the seam surface each exposes

Counts are from [`LAYER-MAP-TABLES.md`](LAYER-MAP-TABLES.md) (files / symbols).

| layer | files | symbols | owns | seam surface it exposes to later layers |
|---|---:|---:|---|---|
| **F0** ggml core plumbing | 34 | 132 | the iface slots upstream lacks (`stage_buffer/upload/gather/wait/d2d/h2d_gbps/input`, the `moe_cache_*` hook family, the slab/dev `ggml_backend_dev_slab_*` family, the `gtt_store` hooks), the `graph_optimize` params (`add_scratch`, `has_eval_callback`, `full_graph`, `marks_only`, `allocs_only`), the split-axis enum, the shared `#define`s (`GGML_SCHED_STAGE_SLOTS`, `GGML_SCHED_PIPE_MAX_BUFS`, `GGML_MAX_SRC`), the Meta split-state cache, and cross-backend consistency of all of it | `ggml.h`, `ggml-backend.h`, `ggml-backend-impl.h`, `ggml-alloc.h`; the generic dispatch the scheduler already performs |
| **F1** CUDA backend scaffolding | 37 | 309 | the context/pool/slab/arena/VMM-region/KV-pool stack, graph capture+replay+keying, the staging transport (async input, splice, D2D, fill keep-up), the q8_1 cache, the `common.cuh` helpers (DPP-XOR reduce, typed loaders, band helpers), the hybrid all-reduce, the **op dispatcher host file** `ggml-cuda.cu`, and the *hook table* the expert cache registers into | `ggml-cuda.h`, `ggml-cuda-arena.cuh`, `ggml-cuda-vmm.h`, `graph.cuh`, `ggml-cuda-moe-cache-hooks.cuh`, `common.cuh`; entry points `ggml_cuda_slab_*`, `ggml_cuda_device_h2d_gbps`, `ggml_cuda_stage_*`, `ggml_cuda_graph_*` |
| **F2** quantize / dispatch API | 24 | 89 | `type_src1` (native BF16 src1) and `n_chunks`, the GLU/SwiGLU quantizers, the mmq/mmvq/mmvf/mmf/mmid signatures, `mmf32` (the F32 GEMM that claims hipBLASLt's shapes), the BF16 src1 cache, the vec-dot contract, and `mmvq-rdna.cuh` (**the model seam**: RDNA policy, returns 0 when not ours) | `quantize.cuh`, `mmq.cuh`, `mmvq.cuh`, `mmvf.cuh`, `mmf32.cuh`, `vecdotq.cuh`, `dequantize.cuh`, `mmvq-rdna.cuh` |
| **F3** kernel families | 389 | 718 | one family per TU set: FA (tile/mma/band/native-KV/kq-mask/GQA-6 fold + the 279 instances), GDN (chunked+bf16, conv, conv-store, gather deferral), MoE (MMB, topk-moe, weighted reduction+fold, mmvq-moe), the expert-cache engine, the GTT store, norm/norm-gated, unary, ple-conv, set-rows, rope/convert/argsort/top-k/ssm-scan, TQ ternary, qwen4exp hc/indexer, and **each family's own fusion arms** (D-A) | one header per family (`fattn-rdna.cuh`, `gated_delta_net*.cuh`, `mmb.cuh`, `moe-expert-cache.h`, `gtt-expert-store.cuh`, `topk-moe.cuh`, `norm-gated.cuh`, `ple-conv.cuh`, `tq.cuh`, `hyperconn.cuh`, `hc-mix.cuh`, `indexer-*.cuh`, `moe-weighted-reduction.cuh`); entry points `ggml_cuda_<op>`, `<fam>_try_fuse`, `<fam>_supported` |
| **F4** the fusion extension | 3 | 46 | the ordering TU, the dispatcher's own matchers, the fusion kill switches, and the two anchors in upstream's `fusion.cu` (the call line + the alloc-dep registration) | `ggml-cuda-try-fuse.cuh`; **one** entry point `ggml_cuda_fusion_ext_try()` (returns nodes skipped, `0` = not ours) and `ggml_cuda_fusion_ext_add_alloc_deps()` |
| **F5** model / loader / graph / context | 55 | 183 | `llama-model`, `llama-graph`, `llama-context`, the memory modules (hybrid/recurrent/iswa/idx), `llama-cparams`, `llama-ext`, the model loader + lazy reader, the KV cache's own bookkeeping, `include/llama.h`'s additive fields | `llama.h`, `llama-graph.h`, `llama-cparams.h`, `llama-ext.h`, `llama-model-loader.h`, `llama-memory*.h`, `llama-kv-cache.h`; seam form: one field/option registration + one handler call |
| **F6** runtime features | 26 | 113 | streamed KV (window, attendance pool, MTP draft ring, the KV-region bufts), the UMA GTT store / `-lme` host-expert budget, the server (admission, KV full stop, fair share, duty cycle, parking), the speculator (adaptive depth, draft vocab, draft reserve), the CLI/args surface, and the fit-params advisories | `common/common.h`, `common/speculative.h`, `common/draft-reserve.h`, `common/fit.h`, the server headers; the option table in `common/arg.cpp` |
| **F7** docs + catalogues | 6 | 0 (docs carry no symbols) | `ENVIRONMENT.md`, `DIAGNOSTIC.md`, and the three **generated** tool docs | — (consumes F6's option table) |

Direction of use, which is what R1 enforces: `F0 ← F1 ← F2 ← F3 ← F4 ← F5 ← F6` (a layer may call *down*
only), `F7` reads `F6`.

## 4. The measured assignment

| | files | symbols |
|---|---:|---:|
| F0 | 34 | 132 |
| F1 | 37 | 320 |
| F2 | 24 | 94 |
| F3 | 389 | 719 |
| F4 | 3 | 43 |
| F5 | 55 | 187 |
| F6 | 26 | 95 |
| F7 | 6 | 0 |
| **total** | **574** | **1 590** |

`574` is every file the delivery touches (352 created, 189 modified, 24 deleted, 9 renamed); **0 unassigned**.
**134 files are touched by more than one block** and each of those is listed file-by-file (blocks + seam
layers) in `LAYER-MAP-TABLES.md`.  The 279 `template-instances/*.cu` are counted in F3 because they are
instances of the FA/MMQ/MMF families — they need no moves, only the right block.

## 5. What has to change for R1 to hold — and **who owns each item**

Measured by `layer_closure.py`, classified against the source by `closure_classify.py`
(`layer-closure-verdicts.txt`): **80 upward references = 58 seams + 5 inversions + 9 hosted + 7 late-bound + 1
helper**, as measured on the r382 tree.  **After T4's expert-cache step the read is 75 = 58 + 0 + 9 + 7 + 1**
(§5.1 paid).  The split that matters for planning is **upstream-forced vs delivery-authored**:

| class | n | whose debt | what it costs |
|---|---:|---|---|
| **legal seams** — one decline-able call line per kernel family, from the dispatcher | 58 | **upstream-forced, not debt.** Upstream has one dispatcher; a kernel must be called from somewhere, and the call line arrives with the family's block (R2(c)) | nothing beyond the T3 anchor list |
| **real inversions** — direct calls from a lower layer's *body* into a higher layer | 5 → **0** | **100 % delivery-authored** | **paid**, §5.1 |
| **hosted family code** — a family's arm implemented in another layer's TU | 9 | **delivery-authored placement** (not a dependency: header + impl are in the same TU) | moves inside T4's own steps |
| **late-bound plugin lookups** — the symbol's *name* as a string in `..._get_proc_address(dev, "…")` | 7 | 6 are **delivery-authored policy smells** (a generic file naming a CUDA plugin), 1 is benign | **deferrable**: no compile- or link-time dependency, and the caller handles `nullptr` |
| **helper reuse** | 1 | — | none |

**Nothing in the delivery is inverted because of upstream's structure.**  Upstream's own code shows the correct
pattern in the exact place the delivery reached across: `llama-kv-cache.cpp:218` gets its buffer type
generically with `ggml_backend_dev_buffer_type(dev)`, and the meta backend already asks devices for
capabilities rather than naming backends.  Where the delivery *does* reach across, it either uses upstream's
proc-address plugin idiom (7 items, late-bound, harmless) or a direct call (5 items, real debt).

### 5.1 The 5 real inversions (all in the CUDA backend, all one mechanism) — **PAID 2026-11-29 (T4, dev `33989ec9c`)**

**Paid.**  The layer-closure read is now **INVERT 0** (75 = 58 seams + 9 hosted + 7 late-bound + 1 helper): the
hook table holds all seven rows, filled per entry by the layer that owns each one (the engine six at file scope
in `moe-expert-cache.cu`, the FA predicate from `fattn.cu`), and the two F1 files call nothing upward —
`ggml-cuda-slab.cu` no longer includes `moe-expert-cache.h`, and the hook TU no longer includes
`fattn-common.cuh`/`fattn-rdna.cuh`.  Each consumer owns its "producer absent" answer, and the staging bound's
is **0** (issue #367: a flat reserve is what the absent pointer must never restore).  The measured count also
corrected the table below: the F1→F3 surface was **12 call sites over 7 functions in 2 files**, not 5 functions
(`moe_cache_residency`/`moe_cache_resident_bytes` were never in the symbol index; hardening `measure.py`'s FUNC
regex is owed to T6).  Gates: `gate-host-pool.sh`, `gate-moe-promise.sh`, `gate-prefill-logits.sh` and the text
arms, all identical to `bin-r382-ref` — record in `WORKLOG.md` 261129.021.

| id | n | what | the fix |
|---|---:|---|---|
| **I-1** | 4 | `ggml-cuda-moe-cache-hooks.cu` (F1) calls `moe_cache_serves_in_place`, `moe_cache_source_pageable`, `moe_cache_upload_pageable`, `ggml_cuda_fattn_kv_pair_native_host` (F3) — and `#include`s `fattn-rdna.cuh` to do it | **done:** a **hook table in the F1 header**, filled per entry (R3) — the engine's four through their setters, the FA predicate from the FA family's own TU — and the F1 file calls through the table, keeping its pre-engine answer per consumer when a row is absent |
| **I-2** | 1 | `ggml-cuda-slab.cu` (F1) calls `moe_cache_evict_slab_range` (F3) | **done:** the same table, plus the two residency rows the slab's stats line and the carve decision read (the correction that made this 12 call sites, not 5); the slab already passes a callback for its own arena-free re-entry, so the idiom was in place |

That is the whole of it: **one header, seven rows, per-entry setters, twelve call-site rewrites.**  It is
`INVENTORY.md` §3 item 4 (`ggml_cuda_device_h2d_gbps`, a block-10 header used by block 09) seen from the other
side — the same file pair, the same disease.

**Cost, measured against the gates that cover this code:** `gate-host-pool.sh` (13 arms: fill/staging/takeover),
`gate-moe-promise.sh` (the promise lifetime), `gate-prefill-logits.sh` and the text arms — all run and all
identical to `bin-r382-ref` (the cost came in at one session, as planned).  It belonged in **T4's expert-cache
step**, not in a separate campaign: these are the same files T4 moves, and a later campaign would re-touch them
and re-run the same gates — the pattern this campaign exists to end.

### 5.2 The 9 hosted moves (T4's own steps) — **ALL 9 PAID 2026-11-29 (dev `d04cd31ba`)**

**All nine are paid** (`WORKLOG.md` 261129.022 and .023):

* **GDN (5):** all five GDN entry points live in `ggml-cuda-gdn-arms.{cu,cuh}`, moved verbatim (host code only;
  `gate-gdn-epi.sh` PASS with the mechanism census firing in decode and the verify band).  The F2 API widening went
  to the homes D-B points at: `mmvq.cuh` for the table-id enum/selector and the shared epilogue match state,
  `mmvq-rdna.cuh` for the self-contained `small_m` policy.  `mmvq.cu`/`.cuh` keep only their own epilogue device
  helper, the shared matcher and the row-concat arm that owns them.
* **MoE (2):** the fold's two arithmetic/census knobs are taken where the fold is armed (the reduction's own TU) and
  carried in the context, so the mmvq launcher names no kernel-family symbol.
* **TQ (1):** the trit decoder is a *type* helper, so it moved out of `common.cuh` (layered per symbol) into
  `dequantize.cuh`; `tq.cu` reads it downward.
* **norm/unary (1):** the shared sigmoid-mul-add predicate moved to a new F2 header `fusion-predicates.cuh`
  (`static inline`), because a predicate both a dispatch TU and a family TU must ask has to sit at or below the
  dispatch layer.

**The closure number is now measurable mid-restructure: `measure.py --relocate` (added at 261129.025) follows a
DEFINITION move**, taking a symbol's file — and so its layer — from the tree when the patch-recorded file no
longer defines it (it writes `relocations.tsv`; measured on the T4 tree: 84 moves followed, 0 ambiguous).  With
it the restructured tree reads **66 = 57 seams + 0 inversions + 1 hosted + 7 late-bound + 1 helper**, against the
r382 baseline's 80.  All 5 inversions and 8 of the 9 hosted pairs are *gone*, not just invisible.  The single
residual HOSTED row is `mmvq.cuh -> mmvq_gdn_epi_log`: the symbol is F2 code (a shared matcher helper defined in
mmvq.cu) that one LAYER-RULES row (`mmvq.cu`, `(ssm_|SSM_|gdn_|GDN_|prescan)` → F3) still files under F3 — a rule
written when the GDN family lived in that TU.  Narrowing it is owed **at the re-cut** (it would also re-write the
r382 baseline, which is why it is not done now).

| id | n | what | the fix |
|---|---:|---|---|
| **H-1** | 7 | the GDN `ssm`/`gdn_epi`/`prescan` arms and `ggml_cuda_tq1_0_trit` live in `mmvq.cu(h)`/`dequantize.cuh` (F2) and call that TU's `static`s | move the arms into the GDN / TQ family TUs; the statics they need become F2 API (additive, at the END of the signature).  **This is the one place an op-level A/B is mandatory** — these arms sit in the most performance-sensitive TU in the delivery, and `RUNGS.md` §R05.8's 8× lesson was exactly a placement change here |
| **H-2** | 2 | `GGML_CUDA_DISABLE_MOE_DOWN_FOLD`, `GGML_CUDA_ENABLE_RDNA3_5_SINGLE_TOKEN_FUSIONS` defined by the dispatcher TU, read by `mmvq.cu` (F2) | the switch moves down with the arm it gates (D-B) |

### 5.3 The 7 late-bound lookups (deferrable, recorded so it is not re-discovered)

`ggml_backend_cuda_kv_region_*` (×5) and `ggml_backend_cuda_kv_pool_mirror_grow` are looked up by **name** from
`src/llama-kv-cache.cpp`, and `ggml_backend_cuda_kv_region_is_kv_buft` from `ggml-backend-meta.cpp`.  These are
upstream's plugin idiom and are **not** layer violations, but a generic file naming a CUDA plugin is a *policy*
smell: the tidy is a generic capability query (`ggml_backend_dev_is_kv_buft(dev, buft)`) so the two generic
files stop spelling a backend.  No dependency, no gate affected — **not** part of the re-cut.

### 5.4 The 58 legal seams — T3's anchor list

48 dispatcher→family entries from `ggml-cuda.cu` (F1) into F3, 5 into F2, 5 into F4.  Each is a seam under R2:
it arrives with its family's block, it declines when the op is not that family's, and it is one line.
`SEAMS.md` §4 currently lists 11 anchors as seeds; T3 promotes these 58 into the full table with the exact
anchor text and the `grep -c` that must return 1.

## 6. The block violations, each mapped to the layer that must own it first — **32, corrected 2026-11-29**

`closure.txt` is the block-level measurement (`check-block-closure.py`); this table is the *fix* — the symbol
moves **down** to that layer, and the block that owns the layer must carry it before the block that uses it.
Read this as the re-cut's ordering constraint.

**The number was 49 until 2026-11-29** (maintainer's decision 0b, T7): the instrument was wrong in *both*
directions, and the correction is argued row by row in `check-block-closure.py`'s docstring.  **26 of the 49 were
false rows** — a name in a comment (`park_move` ×2, `qsa_op_supported`, `hc_mul_rn`, `ggml_cuda_slab_arm`,
`ggml_cuda_graph_trace`, …), a name inside a **string** (the four `ggml_backend_cuda_*_stage_*` late-bound
proc-address lookups, which §5.3 already says are not dependencies), an upstream symbol a block merely rewrites
(`ubatch_reserve` ×2, `ggml_cuda_should_fuse_mul_mat`, `i0_diff`), or two locals sharing a spelling
(`q8_1_size` ×3, `slot_bytes`, `stage_ok`, `stream_no`, `expert_bounds` ×2) — and **9 real rows were hidden** by a
filter that subtracted every name any patch's context lines mentioned, so a block that *moved* a delivery
definition made it look like upstream.  49 - 26 + 9 = **32**, and that is the number that may only go down.

| uses (block) | symbol(s) | introduced by | must be owned by |
|---|---|---|---|
| 0001, 0008 | `GGML_CUDA_DPP_XOR` (define) | 0009 | **F1** — the warp-reduce helper is scaffolding (`common.cuh`) |
| 0001, 0008 | `ggml_cuda_xor_lane` | 0009 | **F1** |
| 0006 | `MMVF_MAX_BATCH_SIZE_FLAT` (define) | 0010 | **F2** — the API half (`INVENTORY.md` §3 item 1) |
| 0006 | `ggml_cuda_bf16_src1_cache_on` | 0010 | **F2** — the src1 cache is API |
| 0007 | `vec_dot_q4_K_q8_1_vdr4_dense` | 0010 | **F2** — the vec-dot table |
| 0000 | `llama_get_ctx_other` | 0010 | **F5** — a public accessor |
| 0002 | `make_ctx` (test harness) | 0013 | **F5** (`tests/`) — the helper the depth oracle needs |
| 0008 | `ggml_cuda_check_fusion_memory_ranges` | 0009 | **F4** — a fusion's range check |
| 0009 (7 decls in `ggml-backend.h`, 5 in `ggml-backend-meta.cpp`, 2 in `ggml-backend.cpp`) | `ggml_backend_dev_slab_enabled`, `_reserve_wide`, `_set_stage_cap`, `_set_stage_unit`, `_stage_region`, `_stage_set`, `_stage_slots` | 0010 | **F0** (the iface slots) + **F1** (the implementation) |
| 0009 | `ggml_cuda_device_h2d_gbps` | 0010 | **F1** — the staged transport's rate probe |
| 0009 | `ggml_cuda_moe_transport_decide` | 0010 | **F1/F3** — transport policy → F1, the cache calls down |
| 0009 | `arena_bytes_delta` | 0015 | **F1** — arena accounting |
| 0009, 0010 | `vmm_granularity` | 0014 | **F1** — VMM region granularity is scaffolding; 0014 reads it down |
| 0010 | `PF_PASS_REPORT` (define) | 0015 | **F3** — the prefill-stream report |
| 0010 | `pool_transport_name` | 0012 | **F1/F3** — the transport census |
| 0011 | `pool_v` (field) | 0014 | **F6** (see I-4 below) |

**Not in the table but still owed:** `GGML_SCHED_STAGE_SLOTS` is **used as an array bound by 0009 and defined by
no patch** — it is not a violation row because the checker can only compare blocks, and the fix is **F0** (the
define, carried by the block that owns the shared header) with the arrays in the **F1** ring, so 0009's scheduler
half follows the transport block.  Same shape: `moe_cache_in_place` (§2's positional-initialiser trap), the
`pipe_*` fields and `slot_bytes` are real cross-layer surface the re-cut places by the layer, not rows here.

**I-1..I-3** are §5.1's five measured inversions (one mechanism, the hook table) and are **paid**.  **I-4** is the one
edge no re-ordering removes, and it is the row the closing register carries: parking is a **block-12 feature end to
end** (mechanism *and* callers -- `common/common.cpp`'s `common_memory::seq_park`/`can_park` and the server's
`LLAMA_SERVER_PARK_IDLE_SLOTS` are all added by patch 0012) while the attendance pool is **0014**'s, and a park MOVES
cells, so `park_move` must drop the pool's residency claims: **`park_move` (0012) -> `kv_pool_invalidate()` (0014)**.
Moving parking up to 0014 would invert the edge (the callers are lower), moving the pool's readers down would leave
window/ring code dead in a lower rung, so the edge is **allowlisted** -- `patches/BLOCK-CLOSURE-ALLOW.tsv`, decided
2026-11-29 (option (c) of four), with `TODO` #400 for the only fix that would delete the row (make the pool
writer-driven, so 0014 notices a rewritten cell instead of being told).  `--strict` still reads **0 unexplained**
because an allowlisted edge counts as explained.  (`pool_v`, the other 0014 entry in the table above, is a different
and legal-direction case: block 11's qwen4exp model file reads a struct field the pool's block adds, i.e. an earlier
block reading a later one -- that one is fixed by *placement* at the re-cut (the field arrives with 0014), not by a
row.)

**The one fact to carry forward:** the block that is most entangled (0009) is entangled with **five** layers
(F0 iface, F1 transport, F3 cache engine, F5 scheduler-facing struct, F6 parking) — so it cannot be one block
under any numbering.  Its split is the point of the exercise.

## 7. Block numbering — **APPROVED 2026-11-29** (proposed by T2, rule 14)

Layer order, one block per layer segment; each block is independently applicable and independently testable
(the dependency column is a *layer* dependency, which R1/R2 make checkable).  The count lands on **18 official
+ 1 temporary**, the same shape as today — but nothing about it is inherited: every block below is a layer,
and today's 19 web-blocks are cut up among them (§6's mapping says which symbol goes where).

| block | layer | content | absorbs today |
|---|---|---|---|
| `0000` | F0 | iface slots, `graph_optimize` params, split axes, shared `#define`s, Meta split-state, alloc-dep surface, cross-backend consistency | `0000` (part), `0009` (iface part), `0300`'s enum value *if* admitted |
| `0001` | F1 | context/pool/slab/arena/VMM/KV-pool, graph capture+replay, staging transport, q8_1 cache, `common.cuh` helpers, the CPU wins | `0000` (part), `0009`/`0010`/`0012` (transport part), `0015` (arena part) |
| `0002` | F1 | the hybrid HIP all-reduce + its RDNA4 gate (kept separate: own gate, own measurement) | `0001` |
| `0003` | F2 | `type_src1`/`n_chunks`, GLU quantizers, mmq/mmvq/mmvf signatures, `mmf32`, BF16 src1 cache, vec-dot, `mmvq-rdna.cuh` | `0007` (API half), `0006`/`0010` (src1 cache), `0004` (quantizer arm) |
| `0004` | F3 | FA: tile/mma/band, native quant K/V, derived kq mask, GQA-6 fold, BF16 dst arm, the 279 instances | `0004`, `0005` |
| `0005` | F3 | GDN: chunked prefill (+bf16/gfx11), conv, conv-store, gather deferral, its `ssm`/epi/prescan arms (H-1) | `0003`, `0008`/`0012` (GDN part) |
| `0006` | F3 | MoE: MMB, topk-moe, weighted reduction + fold, mmvq-moe | `0006`, `0008`/`0012` (MoE part) |
| `0007` | F3 | the small kernels: norm, norm-gated, unary, ple-conv, set-rows, rope, convert, argsort, top-k, ssm-scan | `0008`/`0012` (remainder) |
| `0008` | F3 | the expert-cache engine + slab residency + the hook implementations (I-1) | `0009` (engine part) |
| `0009` | F3 | TQ1_0/TQ2_0 ternary + its fusor | `0017` |
| `0010` | F3 | qwen4exp hc/indexer family | `0011` (kernels) |
| `0011` | F4 | the fusion extension: ordering TU + dispatcher matchers + the two `fusion.cu` anchors | `0008`/`0010` (arms and dispatcher) |
| `0012` | F5 | model/loader/graph/context seams: BF16 KV cache type, cparams, graph builder, loader hook, `llama-ext` | `0004`, `0009`/`0012` (model part), `0013` |
| `0013` | F5/F6 | adaptive MTP draft depth, draft vocabulary subset, draft reserve | `0002`, `0013` |
| `0014` | F6 | streamed KV: window, attendance pool, MTP draft ring, the KV-region bufts, the provider interface F5 needs (I-4) | `0014` |
| `0015` | F6 | UMA GTT expert store + the `-lme` host-expert budget | `0015` |
| `0016` | F6 | server: admission, KV full stop, fair share/duty, idle-slot parking | `0016` |
| `0017` | F6+F7 | the CLI/args surface + the three generated docs + the two catalogues | `0000`/`0002`/`0016` (option lines) |
| `0300` | F0/F1 | **TEMPORARY** `-sm relaxed-tensor` (unchanged; its enum value moves to `0000` only if it is ever admitted) | `0300` |

Note the one *involuntary* change the map forces: **`0003`→`0004` GDN's and `0006` MoE's fusion arms move into
their families' blocks**, so `0011` (F4) no longer carries any kernel — it carries the ordering point and the
upstream anchors.  That is D-A made concrete, and it is what makes the fusion layer survive an upstream move
of `fusion.cu` (the r383 campaign's 2301-line conflict).

## 8. What T3-T7 inherit from this map

* **T3 (seam scaffolding):** the 59 legal seams (§5) become the anchor list; the seam headers are the ones
  named in §3's seam-surface column; the extension point is `ggml_cuda_fusion_ext_try()` +
  `..._add_alloc_deps()` (F4).
* **T4 (kernel families):** the F3 rows of §3, the **I-1/I-2 inversions paid in the expert-cache step** (§5.1),
  the H-1/H-2 hosted moves in the GDN/MoE/TQ steps (§5.2), and — per family — the arms it inherits (D-A).
* **T5 (runtime + model):** no inversions left to pay — the `F5→F6` items this map first flagged turned out to
  be the KV cache's own parking mechanism (F5) plus six late-bound plugin lookups.  T5 keeps the optional §5.3
  tidy as a *deferred* item, nothing more.
* **T6 (closure checker):** its seed list is `closure.txt` (49 violations, reproduced in ~2 s); after the
  re-cut it must report 0, and `layer_closure.py` (this directory) is the layer-level companion — it must
  report 0 `INVERT` and 0 `HOSTED` rows, with the 59 seams allow-listed by anchor.
* **T7 (re-cut):** §7's numbering, once approved; `FILE-SET-RETIREMENTS.tsv` rows for the 24 deleted FA
  instances (they are *replaced* instance files, not retirements) and nothing else.
