# DECISIONS — the campaign's decision log

Numbering is `D3xx` to keep it distinct from the archived `D2xx` (261206) and `D1xx` (261130) registers.

**A decision row exists because a resolution could not be made mechanically.** The maintainer decides; the line
below records the *substance* of the decision, who made it and when — never a quotation (`AGENTS.md` →
*Editing the docs*). **Until a row is `DECIDED`, the campaign does not proceed past the conflict it describes.**

---

## D301 · `0301` is already retired — this campaign keeps it retired

**Status:** DECIDED — the maintainer's direction, 2026-12-16 (briefing item (a)), reconciled against the repo
state.
**Blocks:** `0301` (already deleted at r444), `0010` (owner of the ported adaptations).

**The situation.** The briefing named `0301` (Qwen4, upstream PR #33626) as a risk for this rebase. It was
**already retired** at the previous re-base (r444): `archive/work/upstream-rebase-261206/DECISIONS.md` **D201**
ported its two `qwen4exp.cpp` adaptations (the dense-branch fall-through to the shared-loop MTP head, and the
`n_ff_exp = std::max<int64_t>(n_expert_used, 1)` guard) into block `0010`, added the
`patches/FILE-SET-RETIREMENTS.tsv` row for the `81a22ceb7 → 8e821c729` transition, and deleted the block.
`release.json` at r545 reads `n_default: 21`, `n_temporary: 1` (only `0300`), and `patches/` contains no
`0301` file.

**Decision.** Confirm `0301` stays retired: no block is created, renumbered or deleted for it in this
campaign. Upstream's new Qwen4 changes are handled under **D303** (delivery's `qwen4exp.cpp` wins; genuine
additions measured). Before the final re-cut, re-verify that block `0010` still carries the two adaptations
above.

**Proof owed at the final re-cut:** `check-rung-file-sets.py` green (no new unexplained loss); a
Qwen4-35B-A3B greedy-text arm on the re-cut tree; `n_default`/`n_temporary` unchanged (21/1) unless a later
decision changes them.

---

## D302 · Upstream's MoE cache stays separate and dormant; the delivery's CUDA cache is primary

**Status:** DECIDED — the maintainer's direction, 2026-12-16 (briefing item (b)); carries
`archive/work/upstream-rebase-261206/DECISIONS.md` **D202** and its amendment.
**Blocks:** `0008` (delivery CUDA expert cache, unchanged), `0015` (host pool/GTT), the delivery's two
adaptations to upstream's `src/llama-moe-cache.cpp`.

**The situation.** Upstream's host-side MoE cache (`src/llama-moe-cache.cpp` + `llama-moe-cache.h`) grew
again in this delta: **10 commits, +1 791/−167**, including pipelined direct I/O, graph-time lookup/fill,
using prefill scratch space as a decode cache, deduplicated banks across looped layers, CPU-share
computation, and per-device binding (`90a6562cd`, `9ffa84fc8`, `e58e01624`, `ade310008`, `4f70dda52`,
`16284da37`, `f8b2ea0be`, `864f14b86`, `d8f2a2a26`, `c4b6890f8`). The delivery's MoE cache is a **different
engine entirely**: the CUDA-side slab/expert cache in `ggml/src/ggml-cuda/moe-expert-cache.{cu,h}` /
`moe-cache*`, with in-place band, gather, take-over promise, used-expert bitmap and host pool (block `0008`).

**Decision (functional, not stylistic).**
1. Keep upstream's engine whole and separate; do **not** route the delivery's expert access through it, share
   a residency policy, share a knob, or let it change `-lme`/`--host-experts` placement.
2. `--moe-cache-mib` stays **default off** (`moe_cache_size == 0`), so upstream's engine remains dormant by
   default and the delivery's CUDA cache is the primary, active default path.
3. Preserve the delivery's two adaptations to upstream's file: `llm_split_mode_is_tensor_like(model.split_mode())`
   in place of `== LLAMA_SPLIT_MODE_TENSOR` (block `0300` `-sm relaxed-tensor`), and the `GGML_OP_RESHAPE`
   cross-check on `sel`.
4. Inspect `b3f8560b5` ("Optimize MUL_MAT_ID for MOE cache") carefully: if it is upstream cache internals,
   keep it on that side; if it reaches the delivery's routed-expert MMQ/MMVF path or moves a band boundary,
   treat it as a delivery-path change and require the width probe/census/gates.

**Gates that prove the primary engine ran:** `scripts/gate-host-pool.sh` (its `MoE expert cache:` /
`takeover=` census must fire), `gate-gather-mask.sh`, `gate-moe-promise.sh`, `gate-prefill-logits.sh` on a
host-expert shape, and same-seed greedy text on the default path.

---

## D303 · `qwen4exp`: the delivery's graph wins; upstream additions adopted only on measurement

**Status:** DECIDED (direction) — the maintainer's direction, 2026-12-16 (briefing item (c)); method follows
`archive/work/upstream-rebase-261206/DECISIONS.md` **D203**.
**Blocks:** `0010` (label owner), `0012`, `0014`, `0016`, `0007`, `0000`.
**Upstream commits to watch:** `218c576c8`, `d820375bd`, `d521ac526`, `60322a5cc`, `e80a04cbb`, `b046a8d2d`,
`6d44fea7e`, `e24105dc9`, `c0c90515a`, `7bc939427`, `b344b48b1`, plus any other commit touching
`src/models/qwen4exp.cpp`.

**The situation.** `src/models/qwen4exp.cpp` is the deepest collision: the delivery rewrote it (+2 757/−403)
and upstream modified it in 7 commits (+370/−58) plus related files. **The default is the delivery's work.**

**Decision.** On each conflict:
1. Keep the delivery's mechanisms, fusions, adaptive-MTP/QSA/streaming-KV/hyper-connection behaviour and
   knobs as the default; union upstream's new *capability* where it can coexist (Q-1/Q-2 of `PROCEDURE.md`).
2. Where upstream changed a *shape* the delivery does not have (e.g. one fused `eh_proj` matmul, a direct PLE
   conv op, K/V row-list QSA attention, a kernel flag), keep both if possible and **measure** the delivery's
   form against upstream's carried form on the delivery's own shape (`Qwen4-35B-A3B`, 3 GPU `-sm tensor`, MTP
   where relevant, `MOE_EXPERT_HEATMAP=load`, `ROCBLAS_USE_HIPBLASLT=0`). Adopt upstream's only on a measured
   win; record a loss in this file and keep the delivery's.
3. Any change that would delete/disable/regress a delivery arm (especially the r441 PLE conv fold, the QSA
   derived visibility/top-k path, the delivery's hc fusions, or MTP) is a **Q3 stop-and-ask**, not a
   resolution.
4. Re-verify the two D201 adaptations in block `0010` survive (dense-branch fall-through to the MTP head;
   `n_ff_exp` max guard).

**Gates to run on qwen4exp hops:** `gate-hc-fusions.sh` (both hc weight classes + up-kernel censuses),
`gate-ple-conv.sh`, `gate-qsa-multiseq-purity.sh`, `gate-qwen4exp-quant-coherence.sh`,
`gate-meta-slot.sh`, `gate-mtp-dev-rows.sh`/`gate-mtp-hnorm.sh` when MTP is touched, plus
`gate-prefill-logits.sh` and same-seed greedy text.

---

## D304 · `ca230f755` (`common.cuh` split) is a structural port, not a replacement

**Status:** DECIDED / resolved at HOP-10 (2026-12-17) — upstream's split was taken intact; every delivery
addition was re-homed into the matching new headers; `preserve.py` PASS and the final tree (`71fce1bc`)
matches carry; no delivery arm needed a stop-and-ask.

**The situation.** Upstream #280 moves ~1 384 lines of `ggml/src/ggml-cuda/common.cuh` into new
`common-{arch,context,fastdiv,float,launch,math,reduce}.cuh` and adds `mm.cu/.cuh`, `mmq-config.cuh`
(with #247 adding `quantize-types.cuh`). The delivery owns +1 765 lines in `common.cuh` plus
`common-rdna-host.cuh` and cone headers.

**Direction.** Take upstream's split; re-home every delivery addition into the matching new header; preserve
every delivery symbol (`preserve.py` green) and function body (per-file line check); do not flatten the split
back. If any delivery arm cannot be re-homed cleanly without changing its mechanism, stop and ask.

---

### D303 amendment — HOP-5 carry outcome for `d820375bd` and `d521ac526` (2026-12-16)

Recorded while carrying HOP-5; no delivery arm was deleted, and the delivery's default remains the
delivery's form in both cases (D303's direction).

* **`d820375bd` (direct depthwise PLE conv).** The generic capability is carried: `GGML_OP_CONV_2D_DW`
  BF16 support (CPU/Metal), `LLM_FUSED_OP_CONV_2D_DW`, the probe struct and cparams fields. The qwen4exp
  graph branch that would take `ggml_conv_2d_dw_direct` was **not** adopted: on this tree it displaced the
  r441 PLE conv fold and made `gate-ple-conv.sh` fail on all three device arms (the fold did not fire).
  `cparams.fused_conv_2d_dw` / `auto_fcdw` are therefore left false (the probe is carried but unarmed), and
  delivery's shifted-copy fold stays the qwen4exp path. An op-level and end-to-end A/B against the r441 fold
  is owed before adoption.
* **`d521ac526` (QSA selection through K/V row lists).** The delivery's `qwen4exp` QSA path
  (`build_qsa_top_k`, derived visibility, fused sparse FA, `llm_graph_input_qsa`) replaces upstream's
  `llm_graph_input_kpool`/`build_qsa_sel` shape entirely; the upstream qwen4exp branch and `sel_group`/
  `sel_rows` changes were not integrated (the delivery has no `build_qsa_sel`). The generic
  `ggml_internal_top_k_rows` op, its CPU/CUDA kernels and tests carry and pass (57/57); `llama-graph.cpp`'s
  `fused_kv_rows && kv_unified` condition auto-merged; the delivery's KV-rows opt-in policy is kept.
  Integrating row lists into the dense fallback, if wanted, is a measurement/promotion under D303.
* **Scheduler per-split host weight copy naming.** Upstream #33256 renamed per-split copies
  `s<split>#<backend>#<source>`; the delivery's MoE-cache role parser and the Meta split-state stripper now
  accept that form as well as the existing `<backend>#<source>#<index>` shape (a pure mechanical union; no
  new block or knob).

### D303 amendment — HOP-7 carry outcome for `60322a5cc` and `c0c90515a` (2026-12-16)

* **`60322a5cc` (qwen4exp hc norm on the layer's device).** Upstream's `cb(xn, "norm", il)` naming was adopted
  on the delivery's unfused chain path only; the fused decode/verify mixer path in `build_hc_mix` is unchanged
  and the delivery's qwen4exp graph remains the default (D303). `gate-hc-fusions.sh`, `gate-meta-slot.sh`,
  `gate-qwen4exp-quant-coherence.sh` and `gate-ple-conv.sh` PASS on the final HOP-7 tree.
* **`c0c90515a` (dflash/qwen4 sanity checks).** Upstream's target-layer encoder-width check was scoped to
  `EAGLE3`/`DFLASH` only: the delivery extends the surrounding `ctx_other` block to `QWEN4EXP`, and an
  in-model qwen4exp MTP draft has no `target_layer_ids`, so the unguarded check rejected a valid draft with
  `encoder width mismatch: draft 2048 != target 0` (caught by `gate-meta-slot.sh`). The qwen4exp
  `ple_n_heads` overflow check carried as upstream wrote it.

---

## D305 · `preserve.py` accepted names adopted identically upstream (HOP-8 accounting, 2026-12-16)

**Status:** RECORDED (accounting only; no delivery behaviour changes).
**Source:** `preserve.py --before e68935ee8 5cc63c365 --after f6b187654 b25671e2` reports
`CUDA_MUL_MAT_SCALE_BLOCK_SIZE` (#define) and `GGML_CUDA_GRAPH_CHUNK_SIZE` (env var) as absent from the
delivery delta. **Both names remain present in the tree** (`ggml/src/ggml-cuda/ggml-cuda.cu`, 5 and 1
occurrences) — the hop's upstream commits added the same names, so the before/after delta extraction
cancels them. Accepted as false positives; no delivery knob or define was dropped.


### D303 amendment — HOP-9 start, `19e27494b` (clef-2) provisional resolution (2026-12-16)

`19e27494b` adds the clef-2 model on upstream's qwen4exp base; its graph calls upstream's no-memory QSA
(`llm_graph_input_kpool`/`build_qsa_sel_no_mem`) which the delivery had not integrated (D303 HOP-5 amendment).
Resolution on `rebase-261216/hop9-wip` (unbuilt, to be validated when HOP-9 resumes): keep the delivery's
cached QSA machinery and graph unchanged as the default, and add a parallel no-memory path used only by
clef-2 (`llm_graph_input_kpool` restricted to no-mem, `build_inp_kpool_no_mem`, `build_qsa_sel_no_mem`,
`build_qsa_mask`, `build_layer_attn_no_mem`), plus upstream's null-memory guards in
`build_layer_attn_linear`/`build_ple`/`build_conv_state_at`/PLE input, `has_lm_head()` gating the output
tensor, and clef2.cpp adapted to delivery's `no_build_t` tag and `build_layer_attn_no_mem` call. There is no
clef-2 GGUF on this box; validation is build + registry/unit tests and the unchanged delivery qwen4exp gates.
No delivery arm is removed or default-changed.

### D303 amendment — HOP-9 close, clef-2 / header-reduction union (2026-12-17)

The provisional clef-2 path carried on `rebase-261216/hop9-wip` is now built and validated on tree
`32c0e879e093e044fcaf7c78c085b574f66648d9`: `clef2.cpp` was adapted to the delivery `build_hc_mix`
(tensor result + `ggml_tensor ** inject` out-param) and `build_hc_combine` API (fix folded into the carried
clef-2 commit `089c91ccc`). Delivery's cached QSA path remains the default and the no-memory
`llm_graph_input_kpool` path is used only by clef-2; `gate-qsa-multiseq-purity.sh` 21/21 and
`gate-qwen4exp-quant-coherence.sh` PASS. No clef-2 GGUF exists on this box, so clef-2-specific text remains
unvalidated (structure/registry compile and the unchanged qwen4exp gates are the evidence).

### D306 · HOP-9 `preserve.py` accounting: +1 delivery file (`ggml-cuda-instrument.cuh`) and re-homed blocks

**Status:** RECORDED (accounting only; no delivery behaviour changes).
**Source:** `preserve.py --before f6b187654 6564f0f23 --after f5b4584c7 c3465177e` reports the delivery
adds 1 188 files (was 1 187) because the shared temporary instrumentation counters moved from `ggml-cuda.cu`
into `ggml-cuda/ggml-cuda-instrument.cuh` so `ggml-cuda.cu` and the new `mm.cu` TU share one copy. The
`mm_fusion_args` structs moved from `common.cuh` to `mm.cuh`, `mmq_args`/gate declarations moved to
`mmq-config.cuh`/`mm.cuh`, and C++ template defaults were moved to the forward declarations; all delivery
symbols/knobs remain present in the tree (no lost capability).

### HOP-11 carry notes (2026-12-17) — union outcomes, no new stop-and-ask

* **`d316259b1` (shared draft/target compute buffers, T-87).** Union taken: upstream's refcounted compute-buffer
  pool/generation and child schedulers are integrated with the delivery's `drop_buffers`/layout-validity/probe path,
  its two-lane lane scheduler, `sched_alt` and Meta view-slot ownership. `sched_shared_parent` refuses sharing when the
  parent's upstream MoE-cache borrow is active. No delivery arm was removed or default-changed.
* **`f8b2ea0be` (upstream MoE cache prefill-scratch borrow, D302).** Upstream engine stays whole and dormant
  (`--moe-cache-mib` default off); the delivery's CUDA expert cache remains primary. The new
  `moe_cache_borrow_invalidate()` hooks and prefill-scratch borrow are carried on the upstream side; the delivery's
  `kv_pool_bytes` accessor and narrow-2/alt scheduler paths are preserved.
* **`96ffc6887` (BF16 residual into MMVQ/MMVF, T-82).** The matcher/guard hunks are ported into
  `ggml-cuda-try-fuse.cu`. The upstream MMVF/MMVQ BF16-bias write-back requires the `T_dst` result template that the
  delivery deliberately does not carry (HOP-8 resolves BF16 MUL_MAT results through the dispatch-level F32 temporary
  and guards fused matvec paths to F32 result/bias; LEDGER HOP-8). The kernel hunks were therefore not taken and the
  tip fixup `2cbc677fe` restores the F32-result custom kernels; BF16 results still work through the HOP-8 dispatch path.
* **`3f4c934b9` (BF16 SSM_CONV and GDN q/k/v, T-82).** Union: `T` templating carried into the delivery GDN/MMA/SSM
  kernels with all delivery arms kept (NG, beta-sigmoid fusion, deferred state gather, replay, prologue, fixed-D tail,
  chunked prefill). Chunked prefill is F32-q/k/v only (`if constexpr (T == float)`), so BF16 q/k/v takes the
  sequential/MMA kernel; the prologue stays F32-only. No delivery capability dropped.
* **`4530d1c83` (MUL_MAT_ID contiguous tiles).** Upstream's per-expert `tile_spec` indexing was ported into the
  delivery's shared `mm_ids_write_tile_spec` writer (generic and 512-expert fast path both use it).

### HOP-12 carry notes (2026-12-17) — final re-cut, union outcomes, no new stop-and-ask

* **D301 proof.** No `0301`; `release.json` 20 official + 1 temporary = 21 default, 0 optional; both D201
  `qwen4exp.cpp` adaptations are present in the delivered source and the set (`n_ff_exp = hf ? ... : n_ff /
  std::max<int64_t>(n_expert_used, 1)` and the dense branch falling through to the shared-loop MTP head). Note: in
  the layer re-cut they live in block `0012`'s `qwen4exp.cpp` loader segment (same as the HOP-10 set), not block
  `0010` as D201's wording assumed — maintainer confirmed 2026-12-17 that integrating into the wider patch set
  without `0301` is correct (D201/D203) and accepted the placement; Qwen4-35B-A3B greedy text `bb3b4803436c`
  (3-GPU `-sm tensor`, seed42).
* **D302.** Upstream MoE cache (`src/llama-moe-cache.cpp`: `864f14b86`, `d8f2a2a26`, `c4b6890f8`, plus HOP-11
  `f8b2ea0be`) stays whole, separate and default-off; delivery CUDA slab cache is primary. `b3f8560b5` was inspected
  and adapted as a delivery-path union: `ggml_cuda_mm_ids_n_tiles`/`tiles_by_col` + hash quantizer carried with the
  delivery per-expert `tile_spec`, `expert_bounds`, two-dst pair fusion, 512-expert fast path and retile (host-side
  `tiles_by_col` in `mm_id_retile_kernel`); no delivery MMQ/MMVF band boundary moved. `gate-host-pool` 61/61,
  `gate-gather-mask` 10/10, host-expert KLD `--ab MOE_EXPERT_PREFILL_IN_PLACE=0` -0.000000/100.000 %,
  `gate-moe-promise` PASS (both seq and fault arms; fault arm now passes, resolving the open #481 triage).
* **D303.** `6d44fea7e` Qwen4 Dflash2: delivery `qwen4exp.cpp` graph kept; upstream's `embeddings_layer_inp_attn` /
  layer-input attention tap unioned into the delivery graph; `gate-qwen4exp-quant-coherence`, `gate-ple-conv`,
  `gate-qsa-multiseq-purity` 21/21, `gate-hc-fusions` (3-GPU), `gate-meta-slot`, `gate-mtp-dev-rows`,
  `gate-mtp-hnorm`, `gate-ckpt-reuse` PASS. #476 (direct PLE conv) and #477 (QSA row-list) remain unmeasured/parked.
* **T-86 server disk cache (`571cefad8`).** Union kept delivery slot scheduler/admission/parking/reuse and the
  `pop_oldest`/recycle issue-#482 ordering alongside upstream disk cache and `llama_state_seq_compat_id`; server gates
  `gate-kv-admit`, `gate-park-idle-slots`, `gate-cache-ram`, `gate-prefill-fairness`, `gate-prefill-duty`,
  `gate-server-text-reuse` 20/20, `gate-prefill-progress` PASS.
* **T-80/T-4 Inkling (`ad745b609`).** `fusion.cu/.cuh` remain deleted; upstream's depth-mix match split ported into
  `ggml-cuda-try-fuse.cu` (`ggml_cuda_match_depth_mix` + wrapper), alloc deps in `ggml-cuda.cu` via the shared
  matcher; `gate-inkling-decode` PASS.
* **Catalogued follow-up resolutions:** `test-backend-sched` expectation adapted to delivery r327 `split->n_inputs > 0`
  rule (#475, exit 0); `gate-moe-promise` fault arm PASS (#481); `check-gen-docs` PASS (#482); gate-meta-slot's
  non-vacuity role arm now disables HOP-11 compute-buffer sharing (`LLAMA_SHARE_COMPUTE_BUFFERS=0`) so it still
  reproduces the pre-fix slot collision. TODO closures await maintainer confirmation.

### D303 amendment — r552 (2026-12-17): TODO #476 direct depthwise PLE conv measured; NOT adopted, the r441 fold is kept and its CONCAT interception removed (block `0007`)

**The measurement.**  Upstream `d820375bd` was A/B'd against the r441 PLE fold on Qwen4-35B-A3B Q8_0, 3 x R9700
gfx1201, `-sm tensor`, `-ngl 99`, `ROCBLAS_USE_HIPBLASLT=0`, `MOE_EXPERT_HEATMAP=load`, ROCm 10.2.
`llama-bench -b 2048 -ub 2048 -p 512,2048 -n 1000 -r 5`, two interleaved rounds; op-level via
`rocprofv3 --kernel-trace` on the 5.2K-token prose prompt; numerics via `gate-prefill-logits.sh`.

* **As carried, the direct conv is not admissible.**  `conv2d-dw.cu`'s `accumulator += input_val * kernel_val`
  contracts to FMA while the fold (and the unfused graph reference) uses explicit unfused RN mul/add.  Greedy
  text moves (`-n 64`: fold/reference `fce19c208691` vs direct `d5e0e7c4056a`; `-n 1000 -ub 2048`:
  `e7fed8579088` vs `2c8cbae773e3`) and the Qwen4 prefill-logit gate fails at **0.020829 / 95.784 %** (default
  ubatch) and **0.019780 / 94.673 %** (`--ub 2048`; limits 0.005 / 98.0 %).  Rewriting the conv2d-dw
  accumulation to unfused RN mul/add on HIP makes the direct arm read the fold's greedy hash
  (`e7fed8579088`), proving the divergence is FMA contraction.
* **With unfused-RN arithmetic the direct arm is bit-identical but not a clear win.**  `pp2048` 5646.6/5703.6
  t/s against the r441 fold's 5516.3/5578.6 (+2.3-2.4 %), `pp512` +0.4 %, `tg1000` flat (~100.1 vs 100.2);
  however the fold's own CONCAT fix (below) reaches 5658.0/5768.7 and 100.3 t/s, so the direct branch's
  remaining margin is within noise, and adopting it would displace the r441 fold and require reworking
  `gate-ple-conv.sh`.  D303 rule 3 (do not disable/regress the r441 fold) applies.
* **The r441 fold is kept and fixed (block `0007`, r552).**  The old `from_concat` path intercepted the graph's
  CONCAT node with the scalar `ple_concat_tail` writer to fill the whole window: op-level `ple_concat_tail` was
  **43.30 ms** + `ple_conv_kernel` 17.81 ms = **61.10 ms** of PLE kernels over the 5.2K-token prefill.  Letting
  the graph's vectorized CUDA CONCAT run (the fused tap kernel reads it in `from_concat` mode, `state`/`x`
  otherwise, and the state-tail CPY reads its tail view) reads `concat_transposed_src1_dim0` 2.59 ms +
  `ple_conv_kernel` 16.63 ms = **19.23 ms**.  End-to-end: `pp2048` +2.2-3.4 %, `pp512` +0.7-1.3 % at `-ub 2048`
  (+0.7-1.0 % at the default `-ub 512`), `tg1000` flat; text and `gate-prefill-logits.sh --ab
  GGML_CUDA_DISABLE_CONV_FUSION=1` **-0.000001 / 100.000 %**; `gate-ple-conv.sh` **PASS** on all three device
  arms x 3 repeats.  Closure stays 0 (the fold no longer names `pm.from_concat`, a block-0012 field; the old
  `ggml_cuda_ple_conv_write_tail` helper remains declared and is now unused).

**Decision.**  **Do not adopt** upstream's qwen4exp direct-conv branch; keep `cparams.fused_conv_2d_dw` /
`auto_fcdw` false and the generic `CONV_2D_DW` capability carried.  Keep the r441 fold as the qwen4exp PLE path,
with the CONCAT node running normally as delivered in r552.  TODO #476 is removed.

Record: `archive/work/todo-476-ple-direct-conv/README.md`; `benchmarks/2026-12-17-ple-conv-concat-ab.md`;
`WORKLOG.md` 261217.027; `INVARIANTS.md` r552; `patches/README.md` 261217.027.
