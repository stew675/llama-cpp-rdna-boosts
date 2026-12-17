# WORKLOG — the dated delivery record

**Today's entries are here, newest first.  Every earlier day is in [`archive/worklog/`](archive/worklog/), one
file per day (`WORKLOG-YYYYMMDD.md`, newest first inside the file), and the table at the end of this file indexes
them.**  That keeps the current day in front of you without a second place to look for it, and the record still
has exactly one entry point.

**Recording work.**  Add the entry at the top of this file with the id `YYMMDD.VVV`: `YYMMDD` is the real local
calendar date, and `VVV` is a per-date sequence that increases in file order, so the topmost entry of a day
carries the highest number.  Never invent or extrapolate a future date, and never reuse an id.

**At the first entry of a new day**, move the previous day's entries into
`archive/worklog/WORKLOG-<that day>.md` (file header in the same form as its neighbours) and add its row to the
index below.  That is the whole roll-over: one move, one row.

A reference written `WORKLOG.md` 261124.012 means entry `261124.012` — it is in this file if it is today's,
otherwise look its day up in the index.

## 261216.019 -- `upstream-rebase-261216` HOP-9 started, checkpointed at 6/25 (tree reset to HOP-8 `b25671e2`)

**HOP-9 setup and first stop.** Moved `rebase-261216/up` to `f5b4584c7` (25 commits `f6b187654..f5b4584c7`),
sized the hop with `git merge-tree` into `work/hop-9-mergetree.txt` (63 collision paths), and ran
`tools/hop.sh`. Six commits carried on branch `rebase-261216/hop9-wip` (tip `3e6264c6c`, parent `6564f0f23`):
`19e27494b` (clef-2, resolved as a D303 union — delivery's cached QSA path kept; a no-memory
`llm_graph_input_kpool`/`build_qsa_sel_no_mem`/`build_qsa_mask`/`build_layer_attn_no_mem` path added for
clef-2, delivery PLE no-mem fallback, clef2 tag/call adapted; **unbuilt**), `e1d0e16f7`, `a10292098`,
`dc93509ad` (PTQ1_0 ternary, auto-merged), `627f1d7db`, `8f8f7976b`. Stopped at `6b6061a68` (reduce kernel
instantiations / header dependencies, 31 files, 11 conflicted incl. `fusion.cu/cuh` modify/delete) — a large
structural port (new `quantize-types.cuh`/`mmq-config.cuh`/`mm.cu`/`mm.cuh`/`fattn-vec-quant.cuh`, moved
helpers) that needs a fresh session budget. Per checkpoint rules the in-progress pick was aborted, the six
commits preserved on `rebase-261216/hop9-wip`, and `rebase-261216/carry` reset to the validated HOP-8 tip
`6564f0f23` (tree `b25671e2`, build matches, working tree clean, no `.git/hop-range`). Next session resumes
from the WIP branch as described in HANDOFF.

## 261216.018 -- `upstream-rebase-261216` HOP-8 closed (29+1/30 commits, 239/348 total; tree `b25671e2`)

**Validation completed on final tree `b25671e26cd27c8ddac52d2262c0f7ba8ea7b7ddd`.** `gate-prefill-logits.sh`
canonical **0.000017 / 99.922 %** (base unchanged); `test-backend-ops` **FLASH_ATTN_EXT 7801/7801**,
**MUL_MAT 3059/3059**, **MUL_MAT_ID 1596/1596**; `gate-mixed-kv.sh --build` **PASS 14/14** (T-88:
default/mixed0/native0 FA arms 7809/7793/7793, QSA 53/53, width purity x3, text x3, non-256 refusal,
qwen4exp QSA mixed q8_0/q4_0+q5_1, faults clean); `gate-hc-fusions.sh` **PASS** (`HIP_VISIBLE_DEVICES=0,1,2`,
hard chain `01e567764365`, 5 numeric anchors, censuses ok); `gate-ple-conv.sh` **PASS** (3 device arms x 3
repeats); `gate-meta-slot.sh` **PASS** (A `c6d8d892dce4`, B `f8a0cbfa5745`, C role `5ce81ea93850` diverges);
`gate-qwen4exp-quant-coherence.sh` **PASS** (gather transparent; sparse `13406dc51399` == chain != dense
`3098a0b3693c`); `check-shlib-symbols.sh` 16/16. T-3/T-74 (left = `5c0a68813`): 102 shared files, 67 identical,
35 DIFFERS reviewed; all missing delivery `+` lines are the intended re-expressions/unions (`mmvq.cu` q8_1
cache+convert lookup, `mmid.cu` case-1 bounds/two-dst args, `fattn-tile.cuh` type-aware config/GQA-6 q8_0
calls, `ggml-cuda.cu` BF16 F32-temp fallback + F32 fusion/bias guards and NCCL fallback/small/nchannels_y
unions, `mmq.cuh` template signature re-expression, `norm.cu` `has_dst16`+`T_convert`, `quantize.cu` signed
`mmq_i8x4`, `fusion.cu/cuh` deleted with hunks in `ggml-cuda-try-fuse.cu` including convert-scratch/prop_extra
and F32 bias guards, tests union); `preserve.py` green (D305 two accepted false positives).
Cross-arch Qwen3.5-9B Q8_0 text **`aa6691ba9089`** on gfx1201 and halo gfx1151 (halo branch
`hop8-check-261216` at tree `b25671e2`; halo's earlier `hop8-check` branch was left intact); fingon gfx1100
branch/build at `b25671e2` succeeded but its GPU0 remained occupied by the unrelated resident llama-server
(91 % VRAM) so the gfx1100 text arm stays owed. GPU fault journal and all gate logs clean; all PASSes
recorded with `gate-evidence.sh` against tree `b25671e2`; T-3/T-74 output in
`wip/upstream-rebase-261216/work/hop-8-t3.txt`. LEDGER HOP-8 row marked DONE; HANDOFF rewritten for HOP-9.

## 261216.017 -- `upstream-rebase-261216` HOP-8 carried (29 + 1 skipped / 30 commits, 239/348 total; tree `b25671e2`) — ladder partly owed

**What was carried.** Upstream commits `e68935ee8..f6b187654`, carry tip
`6564f0f230521ac2ed7d078297298ce98e0b0522`, tree `b25671e26cd27c8ddac52d2262c0f7ba8ea7bddd` (29 carried;
`4a32c88fe` skipped as already carried — delivery's `DKQp == DKQ`/`DVp == DV` short-circuit gives the same
constant V load length). Conflict resolutions: `1e9833634` auto-merged case-1 helper call fixed to the
delivery `expert_bounds`/two-dst signature; `8d406b03c` union (convert-scratch ported to
`ggml-cuda-try-fuse.cu`, norm kernel `has_dst16` + `T_convert` merged, mmvq q8_1 cache + scratch lookup,
graph capture `prop_extra`, scratch reservation in the delivery `disable_fusion` path; fixed an extra brace
in mmvq); `fe1563f36` kept delivery native q4_0/q8_0 tile loader/instances/generator/dispatch and adopted
upstream's gfx1201-tuned quant config rows via type-aware accessor (GQA-6 fold calls updated; upstream's
16 duplicate per-head TUs dropped); `77e37107f` union (ggml API/CPU/other backends auto-merged; CUDA BF16
result supported on HIP through a dispatch-level F32 temporary so delivery kernels stay intact; BF16 scale
kernels, supports_op acceptance, BF16 FILL, fusion F32 result/bias guards, NCCL F32 guard; `fusion.cu` stays
deleted); `221f47fe6` union of NCCL F16/BF16 own-type reduction with delivery fallback/rank/small heuristic.
`preserve.py` PASS with two accepted false positives (`CUDA_MUL_MAT_SCALE_BLOCK_SIZE`,
`GGML_CUDA_GRAPH_CHUNK_SIZE` are present and also added upstream; D305). No structural stop, no re-cut.

**Validation so far (gfx1201, ROCm 10.2).** `all` build ok; coherence **`1c5d32ac537d`** == HOP-7;
`test-backend-ops -o MUL_MAT` **3059/3059** (incl. new BF16-result cases). **Owed before closing HOP-8:**
per-hop ladder (`gate-prefill-logits.sh`, `FLASH_ATTN_EXT`, `MUL_MAT_ID`, `gate-mixed-kv.sh`, qwen4exp/PLE/
meta gates, shlib, cross-arch 9B halo/fingon, GPU faults, T-3/T-74, `gate-evidence.sh record` on
`b25671e2`). HANDOFF updated with the exact resume state.

## 261216.016 -- `upstream-rebase-261216` HOP-7 carried and closed (35 commits, 210/348 total; tree `3eecfb79`)

**What was carried.** 35 upstream commits `e578dffa8..e68935ee8`, carry tip `5cc63c365c3c0a1c6a5b17b5cf0afd6bf08cda5f`,
tree `3eecfb79744e6fc0d7ad19a4e9c7513548c5dfb2`. Four conflict stops, all union: `87fc32a54` (MMVF F32
few-rows; kept `ne11_mmvf`, added upstream `nchannels_y`/`ne12*ne13` and kept `mmvf_block_size`),
`5b6581740` (signed Q8 on HIP; kept delivery chunked/scatter/GLU quantizer, adopted `mmq_i8x4` +
`ggml_cuda_memcpy_1<4>` stores and extended the same signed-code fix to the delivery-only swiglu Q8_1
kernel), `8ea3a8cca` (server `--no-chat-input-special`; kept delivery tool-text-protection prompt-array guards
in completions and restored `body_parsed.at("prompt")` token-array counting in `handle_count_tokens` beside
upstream `tokenize_chat_prompt`), `289c5f9fe` (decision-span cap; kept delivery embeddings-nextn ext APIs and
added `llama_n_spans_max`). `60322a5cc` qwen4exp hc norm `cb("norm")` auto-merged into the delivery chain
(fused path unchanged); `c0c90515a` sanity check was guarded to EAGLE3/DFLASH after `gate-meta-slot.sh`
caught the qwen4exp in-model MTP draft `encoder width mismatch` (qwen4exp has no `target_layer_ids`);
`f5a555cce`'s `STOP_TYPE_LIMIT` split mapped the delivery-only `kv_full_stop` victim to
`STOP_TYPE_LIMIT_CONTEXT`; `d6affb538` SYCL indexer tests unioned. No structural stop, no re-cut; `fusion.cu`
stays deleted; upstream MoE cache dormant (D302); qwen4exp delivery wins (D303 amendment added).

**Validation on final tree `3eecfb79` (gfx1201, ROCm 10.2).** `preserve.py` PASS (7 733 FA instances, 1 187
files, 19 CLI options, 196 `#define`s, 615 env vars, 0 lost/renamed); `all` build ok; coherence
**`1c5d32ac537d`** == HOP-6; `gate-prefill-logits.sh` canonical **0.000017 / 99.922 %**; `test-backend-ops`
**FLASH_ATTN_EXT 7793/7793**, **MUL_MAT 3039/3039** (signed-Q8 Q4_K/Q2_K/Q8_0 cases), **LIGHTNING_INDEXER
374/374**; `gate-tool-text.sh` **56/56** (full text+vision+media+gemma4); `gate-meta-slot.sh` PASS (A/B
`c6d8d892dce4` / `f8a0cbfa5745`, C role `5ce81ea93850` diverges); `gate-hc-fusions.sh` PASS (3-GPU, hard
chain `01e567764365`, 5 numeric anchors); `gate-qwen4exp-quant-coherence.sh` PASS (sparse `13406dc51399` ==
chain != dense `3098a0b3693c`); `gate-ple-conv.sh` PASS (3 arms x 3 repeats); `test-arg-parser`, `test-chat`,
`test-server-component` (72/361/0) PASS; `check-gen-docs.sh` OK; `check-shlib-symbols.sh` 16/16. Cross-arch
9B Q8_0 **`aa6691ba9089`** on gfx1201 + halo gfx1151 (final tree built on both remotes); fingon gfx1100 arm
owed (GPU0 resident server 23.5/24 GiB). GPU fault journal + logs clean; evidence recorded with
`gate-evidence.sh` against tree `3eecfb79`. Existing owed items unchanged (gate-moe-promise fault arm,
test-backend-sched view case, D303 PLE/QSA measurements, gate-gdn-epi q4k model absent).

## 261216.015 -- `upstream-rebase-261216` HOP-6 carried and closed (35 commits, 175/348 total; tree `830309a7`)

**What was carried.** 35 upstream commits `757b728aa..e578dffa8`, carry tip `f5939d679`, tree
`830309a7c57b57349ecc4bfb44b5e6d3034cc06d`. Three conflict stops, all union/mechanical:
`ab8c2a34c` server service mode / `.sock` control endpoint (kept the delivery's `apply_env` under
`SERVER_ROLE_INSTANCE` and added upstream's `spawn_env` loop; service routes/CLI option/scheduler
pinned+starved rules auto-merged, follow-ups `cb25b1e17` and `0a78c1a33` auto-merged on the union),
`9aeaa889c` Vulkan narrow-tile scalar FA tests (kept delivery RDNA4 band GQA-12 cases and appended
upstream small-head cases), and `2ce91a907` ggml scheduler growth in place (took upstream
`ggml_backend_sched_set_graph_size`/`fit_graph` and extended the helper to allocate/init/free the
delivery block-0019 `hv_tensor_split_ids` array; constructor delegates to the helper). All other
commits auto-merged clean, including `7bc939427` cohere-transcribe-2.0 arch/model/mtmd tables (T-1),
`42db93ea2` Dspark Spark2.5/dflash optional tensors (union), `4f70dda52` upstream MoE-cache macOS
direct I/O (D302 adaptations intact), and unicode/vocab pre-tokenizers. No structural stop, no
re-cut, `fusion.cu` stays deleted.

**Validation on final tree `830309a7` (gfx1201, ROCm 10.2).** `preserve.py` PASS (same surface counts,
0 lost/renamed); `all` build ok; coherence **`1c5d32ac537d`** == HOP-5; `gate-prefill-logits.sh`
canonical **0.000017 / 99.922 %**; `test-backend-ops` **FLASH_ATTN_EXT 7793/7793**; `test-alloc`
all cases including upstream `test_sched_grow_graph_size`; `test-unicode` exit 0, `test-jinja` 589/589,
`test-server-component` 66/66; `gate-two-lane-prefill.sh` **15/15** (`86b7f9b5aa80`);
`gate-sched-prefetch.sh` PASS (3118 inputs, text identical); `gate-node-budget.sh` PASS;
`gate-host-pool.sh` **61/61**; `gate-qwen4exp-quant-coherence.sh` PASS (IQ4_NL/IQ4_XS gather
transparent; section E sparse `13406dc51399` == chain != dense `3098a0b3693c`); server gates all
PASS (`gate-kv-admit.sh`, `gate-park-idle-slots.sh`, `gate-cache-ram.sh`,
`gate-server-text-reuse.sh` 20/20, `gate-prefill-fairness.sh`, `gate-prefill-duty.sh`,
`gate-prefill-progress.sh`); `check-shlib-symbols.sh` 16/16; GPU fault journal + gate logs clean;
all PASSes recorded with `gate-evidence.sh` against tree `830309a7`. Cross-arch 9B Q8_0
**`aa6691ba9089`** on gfx1201 and halo gfx1151; fingon gfx1100 remains owed because its GPU0 is
occupied by the unrelated resident llama-server (23.5/24 GiB, not killed). Existing owed items
unchanged: pre-existing `gate-moe-promise.sh` fault-arm failure; upstream `test-backend-sched`
6/692 host-weight view-case failures (same r327 split-rule divergence); D303 PLE direct-conv/QSA
row-list measurements. New `--service-sock` option and upstream generated docs noted for the final
re-cut's `check-gen-docs.sh`.

## 261216.014 -- `upstream-rebase-261216` HOP-5 carried and closed (30+5 commits, 140/348 total; tree `d30a741fb8`)

**What was carried.** 35 upstream commits `482857768..757b728aa`, carry tip `bb6de8b31`, tree
`d30a741fb827a69b73c197611daf4a4f69645892`. Seven conflict stops, all union/port: `759d43c1e` (per-split host
weight copies; kept delivery per-input events/D10/D103/staging hooks and converted all `split->inputs` sites;
folded parser compatibility for the new `s<N>#<backend>#<source>` copy names into the MoE-cache role parser
and Meta split-state stripper — without it qwen4exp generated degenerate `333...` text and
`gate-qwen4exp-quant-coherence` section E failed), `279ba5e94` (BF16 DSV4 `hc_pre`/`hc_post` + REPEAT:
templated kernels keeping delivery NT/HC16/vec4 paths, try-fuse gate matcher type generalisation, `supports_op`
HC_MIX/HC_COMBINE restored after a T-74 catch), `efa8709c5` (kept delivery `llama_model_n_layer_swa`, dropped
upstream duplicate, took header declaration), `ade310008` (upstream MoE-cache in-graph internals joined
dormant; `internal_async` decl/join unioned beside delivery common.cuh/CUDA blocks), `d820375bd` (generic
`CONV_2D_DW` BF16 + probe/enum/cparams carried; qwen4exp keeps the r441 PLE fold and the probe stays unarmed
because the direct conv displaced the fold and failed `gate-ple-conv.sh`), `d521ac526` (delivery QSA path kept
whole; upstream qwen4exp row-list branch not integrated, generic `ggml_internal_top_k_rows` op/kernels/tests
carried and green), `c06699f5a` (Vulkan SWA tests unioned).

**Validation on final tree `d30a741fb8` (gfx1201, ROCm 10.2).** `preserve.py` PASS (same surface counts, 0
lost); `all` build ok; coherence **`1c5d32ac537d`** == HOP-4; `gate-prefill-logits.sh` canonical **0.000017 /
99.922 %**; `test-backend-ops` **FLASH_ATTN_EXT 7793/7793**, Hop-5 op batch **199/199** (DSV4_HC_PRE/POST/
COMB/WEIGHTS, REPEAT bf16, CONV_2D_DW bf16/f16, TOP_K_MASK, `ggml_internal_top_k_rows` 57/57);
`gate-ple-conv.sh` PASS (3 arms x 3 repeats, PLE_CONV_DIRECT fires, switches inert); `gate-qsa-multiseq-purity.sh`
PASS (21 checks); `gate-qwen4exp-quant-coherence.sh` PASS (IQ4_NL/IQ4_XS gather-transparent, section E sparse
`13406dc51399` != dense `3098a0b3693c`); `gate-hc-fusions.sh` PASS (`HIP_VISIBLE_DEVICES=0,1,2`, hard chain
`01e567764365`); `gate-host-pool.sh` 61/61; `gate-gather-mask.sh` 10/10 (`487888b20ddb`);
`gate-two-lane-prefill.sh` 15/15 (`86b7f9b5aa80`); `check-shlib-symbols.sh` 16/16; GPU faults clean; evidence
recorded against tree `d30a741fb8`. Cross-arch 9B Q8_0 **`aa6691ba9089`** on gfx1201 and halo gfx1151;
fingon gfx1100 is owed because GPU0 is occupied by an unrelated resident llama-server (23.5/24 GiB).
`gate-moe-promise.sh` fault arm fails identically on the HOP-4 tree (pre-existing capture abort), recorded
owed; upstream `test-backend-sched` new host-weight "view" case fails 6/692 because the delivery's r327
`split->n_inputs > 0` rule yields 2 splits vs the test's 3 (outputs/copy counts pass), recorded.

**Owed notes for the next hop:** PLE direct-conv and QSA row-list measurements under D303; `fingon` 9B arm;
`gate-moe-promise` fault arm; `test-backend-sched` view expectation; HOP-6 known risks (service mode .sock,
cohere-transcribe, grow scheduler in place).

## 261216.013 -- `upstream-rebase-261216` HOP-4 carried and closed (30 commits, 105/348 total; tree `5777c308`)

**What was carried.** 30 upstream commits `f98f290aa..482857768`, carry tip `46707cc7a`, tree
`5777c308ef10a6ac26fc04afe046af220cfcebc1`. Seven conflict stops, all resolved union/port:
`98c7da373` (GDN prologue non-warp32: kept delivery ng/beta_sigmoid/s_ids launch, took `lane % 32` +
`warp_reduce_sum<32>` and removed the warp32 guard), `602843bab` (NVFP4 test line union, delivery bs list and
Q5_K kept), `e4a2ac751` (hc pre/post weights fusion ported from deleted `fusion.cu` into
`ggml-cuda-try-fuse.cu`; `dsv4-hc.cu/.cuh` kernel auto-merged), `5feeada59` (rms_norm_mul_rope reuse
rejection ported into `ggml_cuda_should_fuse_rms_norm_mul_rope`), `79fb30779` (Inkling rel-bias fusion ported
into try-fuse; `inkling2.cu/.cuh` kept fill_pad and appended rel_bias), `cb788dd96` (metrics `IGNORED_VGPR`
union), `518c1ccd1` (range-check `may_alias` contiguous-equivalent skip ported while keeping the delivery's
immutable-leaf rule + trace; applied to both generalized and legacy loop_ctrl branches).

**Final fix folded into the tip.** Upstream `79fb30779` reordered the Inkling graph so the delivery FILL+PAD
pair was no longer adjacent and the FILL matcher pre-empted the rel-bias chain. `src/models/inkling2.cpp` now
creates/expands the shared zero FILL right before the PAD (PAD/MUL_MAT/SUB stay consecutive and before KV
stores), and `ggml-cuda-try-fuse.cu` factors `ggml_cuda_rel_bias_match` so the FILL matcher launches both
FILL+PAD and rel-bias over the four-node window. Both fusions fire regardless of `GGML_CUDA_FUSE_FILL_PAD` and
all switch arms read one text (`a66a65c1beb9` gfx1201, `4f1ee3639a53` gfx1100/gfx1151). Inkling text changed
from HOP-3 because upstream's rel-bias kernel is documented full-FP32/non-bit-identical to unfused MUL_MAT.

**Validation on final tree `5777c308` (gfx1201, ROCm 10.2; cross-arch fingon gfx1100 + halo gfx1151).**
`preserve.py` PASS (same surface counts, 0 lost/renamed); `all` build ok; coherence 4B Q8_0 3-GPU
`1c5d32ac537d` == HOP-3; Qwen3.5-9B cross-arch text `aa6691ba9089` equal on all three; `gate-prefill-logits`
0.000017 / 99.922 %; `test-backend-ops` FLASH_ATTN_EXT 7762/7762, REL_BIAS 9/9, DSV4_HC_WEIGHTS 9/9,
LOOP_CTRL 13/13 (local + both remotes); `gate-hc-fusions` PASS (3-GPU, chain `01e567764365`, anchors match);
`gate-norm-rows-alias` PASS (0 declined); `gate-inkling-decode` PASS on gfx1201 + cross-arch PASS on
gfx1100 (RDNA3_0 items 3/576) and gfx1151 (0/0); `gate-fusion-alias-copy` PASS (anchor `3fab4da87774`, KLD
0.000040/100 %); `gate-gdn-epi` f32+merged PASS (`Q_ARM=0`; q4k arm still REPORTED, model absent); GPU fault
journal + logs clean. Evidence recorded against tree `5777c308`; HOP-4 marked DONE in `LEDGER.md`,
`HANDOFF.md` rewritten for HOP-5.

## 261216.012 -- `upstream-rebase-261216` HOP-3 resolved and closed (30 commits, 75/348 total; tree `2283177634`)

**What was fixed.** `gate-inkling-decode.sh` section A was unblocked without touching upstream `866dc60a3`
(`ggml-alloc: reuse view parents in place`): the new allocator hands a fused output the buffer of an external
source the unfused graph releases earlier, making the no-norm `depth_mix` (`mix()`) window and the
loop-controller base window fail their own range check and fall out of the fused kernel. The
`ggml_cuda_graph_optimize` prepass in `ggml-cuda.cu` now registers alloc deps keeping those windows'
external/read sources alive until the fused output (depth-mix `RMS_NORM` -> `mm2`; loop-controller
`cur`/`msg`, view roots and skipped CONT/VIEW nodes -> `dst`). `inkling2.cu` also restores the
`GGML_CUDA_DEPTH_MIX_PRE=0` switch semantics (`pre_arch` gates the preloading launch; the earlier temporary
`pre_band` fix had made `=0` still launch it) and keeps the in-band scalar fallback on the RDNA arches on
`depth_mix_f32<pre_block_size,1>` (the preloading kernel's lane/warp/block order; upstream's 192-thread
vectorised kernel accumulates differently, which the cross-arch arms exposed on gfx1100/gfx1151).

**Final tree `2283177634` (`a61423c56`).** `all` build ok; coherence 4B Q8_0 3-GPU `1c5d32ac537d` == HOP-2;
Qwen3.5-9B cross-arch text `aa6691ba9089` equal on gfx1201/gfx1100/gfx1151; `gate-prefill-logits` 0.000017 /
99.922 %; `test-backend-ops` FA 7762/7762, SSM_CONV_STATE 16/16, GDN_PROLOGUE 10/10, LOOP_CTRL 11/11;
`gate-inkling-decode` PASS on gfx1201 (all arms `ae21fc72ff36`) + cross-arch PASS on gfx1100 (all arms
`860e435ec239`, RDNA3_0 items 3/576) and gfx1151 (all arms `06eda426f393`, RDNA3_0 items 0);
`gate-fusion-alias-copy` PASS (anchor `3fab4da87774`, KLD 0.000040/100 %); `gate-ple-conv` PASS;
`gate-gdn-epi` f32+merged arms PASS on final tree (`Q_ARM=0`; the default K-quant `ssm_alpha` LMStudio model
is no longer on the box, so the q4k arm was recorded REPORTED; the b3a1f137 run had it green and the delta did
not touch GDN code); GPU fault journal + all logs clean. Evidence recorded against tree `2283177634`; HOP-3
marked DONE in `LEDGER.md`, `HANDOFF.md` rewritten for HOP-4.

## 261216.011 -- `upstream-rebase-261216` HOP-3 carried (30 commits, 75/348 total) — blocked on `gate-inkling-decode`

**What was carried.** 30 upstream commits `8b8662c37..f98f290aa`, carry tip `8141b762b`, tree
`b3a1f137ea2620eb52e2ded3aab8d94817c7431a`. Five conflict stops: `4f9c6e7bf` (GDN conv-state/prologue fusions
ported from deleted `fusion.cu` into `ggml-cuda-try-fuse.cu`, unioned with delivery's `gdn_ng`/beta-sigmoid/
chunked path; `tests` union + chunked tolerance), `422534bd7` (Inkling 2 loop-controller generalized `n_pre`
matcher + strided op, kept delivery msg-view switch/fallback), `7b9a6d7ec` (`ggml_cuda_check_fusion_memory_ranges`
`may_alias` port), `882eca0e0` (server checkpoint thinning union with `ckpt_recycle`), `7750660a9` (common.h
Apple mmap allocator union). `preserve.py` **PASS**; `all` build ok; coherence `1c5d32ac537d` == HOP-2;
`gate-prefill-logits.sh` **0.000017 / 99.922 %**; `test-backend-ops` FLASH_ATTN_EXT 7762/7762, SSM_CONV_STATE
16/16, GDN_PROLOGUE 10/10, LOOP_CTRL 11/11 (new fusions non-vacuous); `gate-gdn-epi.sh` PASS (with
`GPU_MERGED=0,1,2`), `gate-ple-conv.sh` PASS.

**Blocker.** `gate-inkling-decode.sh` section A fails: default `543c851daa61`, `DEPTH_MIX_PRE=0`
`ae21fc72ff36`, `LOOP_CTRL_MSG_VIEW=0` `a77e5ee576e2`; reverting upstream `866dc60a3` (`ggml-alloc` view-parent
in-place reuse) makes all arms identical. The depth-mix half was fixed in `inkling2.cu` (keep the pre-band
scalar fallback on VEC=1, matching the preload kernel; the allocator change had realigned pointers into VEC4);
`DEPTH_MIX_PRE=0` now matches default. The loop-controller msg-view arm still diverges under the new reuse and
was not resolved before this checkpoint. HOP-3 is **not** closed; no final-tree gate evidence recorded;
`gate-fusion-alias-copy.sh` and cross-arch arms pending. Record: `wip/upstream-rebase-261216/LEDGER.md`
(HOP-3 section), `HANDOFF.md`, `work/hop-3-mergetree.txt`.

## 261216.010 -- `upstream-rebase-261216` HOP-2: carry `f45516e90..8b8662c37` (25 commits), ladder green on tree `2a48329d`

**What was carried.** 25 upstream commits, carry tip `7a9a7cdb9`, tree
`2a48329d53c763809047407f41dd9eaf5b8ea867` (45/348 total). Three conflict stops, all resolved:
(1) `d7e1e799b` (CUDA CUB cumsum row strides + reject non-contiguous) — union in `ggml-cuda.cu` supports_op:
kept delivery's QSA/KV_POOL/indexer cases, dropped the stale duplicate `case GGML_OP_FILL:` while keeping
upstream's new CUMSUM F32/contiguous check before FILL/TRI; cumsum.cu/tests auto-merged; (2) `9ffa84fc8`
(don't fetch experts with direct I/O if pinned; pinning moves into `llama-moe-cache`) — kept delivery's
`max_host_weight_tensor_bytes`/`max_host_expert_slice_bytes`/`kv_cache_split_mirrored`, dropped upstream's
`pin_mapped_weights` (added at HOP-1 from upstream and moved by this series, never delivery-owned), kept
upstream engine separate/dormant; (3) `9b2d8001a` (CUDA sparse FA decode for q8_0 K/V) — union in
`fattn-common.cuh`: kept delivery's `kv_stage`/`kv_staged` and `!use_native_K && !chunk` guards, moved
upstream's sparse-index computation before F16 conversion with its `rows`/`n_rows` row-list converter and
the multi-stream guard; the stale later sparse block was auto-removed; `fattn.cu` auto-merged.

**Validation on tree `2a48329d` (gfx1201, ROCm 10.2).** `preserve.py` **PASS** (unchanged surface, 0
lost/renamed); `all` build ok; coherence 4B Q8_0 3-GPU `-sm tensor` seed 42 **`1c5d32ac537d`** == HOP-1;
canonical `gate-prefill-logits.sh` **0.000017 / 99.922 %**; `test-backend-ops` **FLASH_ATTN_EXT 7759/7759**,
**CUMSUM 20/20**; `gate-glu-inplace.sh` **PASS** (test-alloc 35 cases, saving 149.60 MiB, dense and
host-expert MoE ON/OFF identical); GPU faults clean. All PASSes recorded with `gate-evidence.sh` against
tree `2a48329d`. **HOP-3** (`8b8662c37..f98f290aa`, 30 commits) is next. Record:
`wip/upstream-rebase-261216/LEDGER.md` (HOP-2), `HANDOFF.md`, `work/hop-2-mergetree.txt`.

## 261216.009 -- `upstream-rebase-261216` HOP-1: carry `8e821c729..f45516e90` (20 commits), fusion.cu port + conflicts resolved, ladder green on tree `162f53fa`

**What was carried.** 20 upstream commits (`8e821c729..f45516e90`), carry tip `11f946ff3`, tree
`162f53faf1ac3d0a2f5fee4836235b989243860a`. Five conflict stops, all resolved as union / port:
(1) `a8fd0643e` (3-op `UNARY(sigmoid)->SCALE->DSV4_HC_POST` fusion) hit the expected `fusion.cu`
modify/delete (delivery deleted it in block `0011`): ported the 3-op matcher + dispatch into
`ggml-cuda-try-fuse.cu` beside the delivery's 4-op matcher, kept `fusion.cu` deleted, and `dsv4-hc.cu/.cuh`
auto-merged to accept both chains; (2) `90a6562cd` (pin host experts when upstream MoE cache is enabled with
`-lm auto`) unioned upstream's `pin_mapped_weights` beside the delivery's host-expert size helpers in
`llama-model.{cpp,h}`, keeping the upstream MoE cache separate/dormant (D302); (3) `90cbf22e9` and
`bfc7585f8` (metal/cuda F8_E4M3 lightning indexer) unioned test cases and kept the delivery's qwen4exp QSA
`n_embd==128 && n_head==4` special branch while adding upstream's F8_E4M3 case to every dispatch/supports_op
branch; (4) `b11253a1d` (vulkan FA split_k/MLA) unioned test-backend-ops cases. T-3 line-multiset:
`fusion.cu` DIFFERS as expected (moved to `ggml-cuda-try-fuse.cu`) and `lightning-indexer.cu` DIFFERS with 0
delivery-side lines missing; all other shared files identical.

**Validation on tree `162f53fa` (gfx1201, ROCm 10.2).** `preserve.py` **PASS** (7 733 FA instances, 1 187
added files, 19 CLI options, 196 `#define`s, 615 env vars; 0 lost/renamed; 24 pre-existing unreachable tile
instances unchanged). `all` build ok; coherence 4B Q8_0 3-GPU `-sm tensor` seed 42 **`1c5d32ac537d`** ==
baseline; canonical `gate-prefill-logits.sh` **mean KLD 0.000017 / same-top-p 99.922 %**; `test-backend-ops`
**FLASH_ATTN_EXT 7755/7755**, **DSV4_HC_POST 19/19**, **LIGHTNING_INDEXER 345/345**, **IM2COL 115/115**;
`gate-hc-fusions.sh` **PASS** (10 hard arms + 5 numeric anchors, up census `band320-fused`/`band320-unfused`,
pipe, shared-expert fold, long-prompt hc_gate_mix mode 0/1/2) when run with `HIP_VISIBLE_DEVICES=0,1,2` (its
census arms pin `${HIP_VISIBLE_DEVICES:-0}` and the 95 GB default model OOMs on one card; hard arms load it
across the 3 cards); GPU fault journal + logs clean. All PASSes recorded with `gate-evidence.sh` against tree
`162f53fa`.

**State.** `~/llama.cpp` on `rebase-261216/carry`; `rebase-261216/up` = `f45516e90`; delivery branch
`rebase-261216`; working tree clean. **HOP-2** (`f45516e90..8b8662c37`, 25 commits) is next. Record:
`wip/upstream-rebase-261216/LEDGER.md` (HOP-1), `HANDOFF.md`, `work/hop-1-mergetree.txt`.

## 261216.008 -- open the `upstream-rebase-261216` campaign: r545 set onto the 2026-12-16 upstream snapshot `c4b6890f8`

**What was opened.** A new ping-pong rebase campaign under `wip/upstream-rebase-261216/` (delivery branch
`rebase-261216`; `main` stays stable until the end), superseding `archive/work/upstream-rebase-261206/` as the
procedure. The snapshot `origin/master` is **`c4b6890f8`** (2026-12-16), **348 commits** ahead of our base
`8e821c729` (1 535 files, +243 228 / −36 857); **146 files** are shared with the delivery's 1 443 touched files
and **201 of 348** commits collide; a wholesale merge has **53 content + 2 modify/delete** conflicts
(`ggml-cuda/fusion.cu` and `fusion.cuh`, which the delivery deleted in block `0011` when it moved the
dispatcher to `ggml-cuda-try-fuse.cu`). `HOP-PLAN` splits the 348 into 12 hops; `CONFLICT-MAP.tsv` and
`HOP-PLAN.tsv` are generated by `tools/scope.py`; `tools/hop.sh` and `tools/preserve.py` are the 261206
tools re-pointed at `rebase-261216`.

**The three named risks.** (a) `0301` was already retired at r444 (`archive/work/upstream-rebase-261206/`
D201, `n_temporary: 1` = `0300` only); there is no `0301` in `patches/` — the campaign confirms it stays
retired and keeps the two ported `qwen4exp.cpp` adaptations in block `0010` (D301). (b) Upstream's host MoE
cache grew +1 791/−167 over 10 commits (direct I/O, graph-time lookup, prefill-scratch reuse, per-device
binding); it stays separate and dormant beside the delivery's CUDA slab engine, `--moe-cache-mib` default off
(D302, carrying D202). (c) `qwen4exp.cpp` has 7 upstream commits against the delivery's heavy rewrite; the
delivery's graph wins and upstream additions are adopted only on measurement (D303, following D203).

**Baseline (HOP-0, gfx1201 / ROCm 10.2).** `~/llama.cpp` `master` ff'd to `c4b6890f8`; `rebase-261216/carry`
at the r545 tip `5c0a68813` (tree `263860ad`); `~/bin/build-llama-rocm` (the `all` profile) ok; coherence
4B Q8_0 3-GPU `-sm tensor` seed 42 = **`1c5d32ac537d`**; `preserve.py` baseline **PASS** (7 733 FA instances,
1 187 added files, 19 CLI options, 196 `#define`s, 615 env vars; 24 pre-existing unreachable tile instances
unchanged); `check-gpu-faults.sh` clean. **HOP-1 is next** (`8e821c729..f45516e90`, 20 commits, starting with
the `a8fd0643e` fusion.cu modify/delete port).

Record: `wip/upstream-rebase-261216/{README,PROCEDURE,HOP-PLAN,TRAPS,DECISIONS,LEDGER,HANDOFF}.md`,
`HOP-PLAN.tsv`, `CONFLICT-MAP.tsv`, `tools/`, `work/`; `wip/CAMPAIGNS.md`.

## 261216.007 (r545) -- issue #485 follow-up: @sigmaSd's mmproj FFN-padding + Q8_0 recipe archived under `archive/work/issue-485/` (model-side, not a delivery patch)

**What was added.**  The r496 issue reply asked the reporter for the mmproj conversion script @sigmaSd had described; he supplied it as <https://gist.github.com/sigmaSd/717808395ba66ee8e0bbb96d8b04947e> (issue comment 7655112550).  It is archived verbatim as `archive/work/issue-485/mmproj-q8-pad.py` (sha256 `2fd42e2a0f79eaa873040eedde545bf4028b6825792d50c57742b8175ada0360`) with a `README.md` recording what it does, the numbers checked here, and its two nits; the `CONTRIBUTORS.md` report row for @sigmaSd gains a second register row for the recipe.  **No delivery artifact changed** -- nothing in `patches/`, `release.json` or the fork moves, and r496 (block `0001`) remains the delivery fix for issue #485.

**Checked here (gfx1201 / ROCm 10.2, Qwen4-35B-A3B).**  `mmproj-F16.gguf` (899 283 200 B) -> 486 209 984 B (sha256 `572b38191dccc4447c0f940c479762e8dd82e5febb8aac78dd4d5bdea2d75c75`), against 614 194 208 B for the stock Q8_0: 110 matrices become Q8_0 (stock 83; `ffn_down` was F16), ffn width 4304 -> 4320.  Padding values are exactly zero, the Q8_0 bytes match `gguf.quants.quantize` of the padded data, and the metadata differs from the input only in `clip.vision.feed_forward_length`.  It loads and runs with Qwen4-35B-A3B Q4_K_M on 2x R9700 `-sm layer` and the gate page; on one 80-token greedy arm the text was identical across F16, stock Q8_0 and padded Q8_0, and one-shot encode times were 233 / 237 / 245 ms (not a timing record).  The FFN going F16 -> Q8_0 is lossy, so the text identity is one page/prompt, not a guarantee.  Nits recorded for reuse: `general.file_type` stays `1` (`MOSTLY_F16`; stock Q8_0 is `7`) and `general.quantized_by` is unchanged, and the padding runs before the F16-only guard, so the tool is F16-input only.  The padded projector still creates the clip context's cuBLAS handle (the two remaining F16 tensors are the 4D `v.patch_embd.weight` convs), so the measured win is ~122 MiB against stock Q8_0 (~394 MiB against F16), not removing the library; r496's 49 MiB bound already applies to that handle.

**Checks.**  Docs/model-recipe change outside the delivery: `scripts/check-credit.sh` run (OK); `scripts/validate-set.sh` and the GPU gates are not owed (no patch artifact moved, AGENTS.md docs exemption).

## 261216.006 (r545) -- the release actions: tag `v20-8e821c729-r545`, delivery push, issue #547 answered and closed, fork re-cut (tip `5c0a68813`, tree `263860adbb3ed340387c919573c44a448387682d`)

**What was published.**  The annotated tag `v20-8e821c729-r545` on delivery commit `189e639f709199fa10c226ff53e1a8e0640742f6` on delivery `main`, pushed to `origin`; the tag-triggered `Release patch set` workflow succeeded and the GitHub Release exists with its four assets (`patches.tar.gz`, `rdna-boosts-all.patch`, `release.json`, `SHA256SUMS`).  The fork's `rdna-boosts` branch was re-cut at `.base` (`8e821c729`) by `scripts/fork-refresh.sh --push --yes`: applied tree `263860adbb3ed340387c919573c44a448387682d` == `release.json`, tip `5c0a68813a845b846e3b5a67c753cd771379f53d` (`gh api repos/stew675/llama.cpp/branches/rdna-boosts --jq .commit.sha` reads the same; lease replaced `cb2f1bc26`).  Issue #547 was answered without emdashes (comment `https://github.com/stew675/llama-cpp-rdna-boosts/issues/547#issuecomment-7776206086`) and closed as completed.

**Container images.**  The `radiance` container watcher polls for the tag and builds the ROCm 10.2 images off-host; `scripts/build-containers.sh --verify-only` at release-action time read 3/6 tags present and the three r545 tags missing (`full-rocm-10.2-v20-8e821c729-r545`, `rocm-10.2-v20-8e821c729-r545`, module coverage; the moving tags still carried `sha256:4fb3c8ab597b`).  Re-check with `scripts/build-containers.sh --verify-only` once the worker reports.

## 261216.005 (r545) -- issue #547 folded: `-b == -ub` prompt progress fallback (block `0016`), the stray scheduler input copy (block `0019`), and a deterministic test-fixture seed (block `0012`)

**What landed.**  Reporter @briansp2020's issue #547 (r542, Qwen3.8-Flash-Next UD-IQ4_XS, 2x R9700, `-sm tensor -ub 4096 -b 4096`, MTP draft n-max 3) is folded into existing layer blocks (no new block; 21 default patches unchanged in count).  (1) Server prompt admission (block `0016`): with `n_batch == n_ubatch`, another slot's decode/verify rows leave `room < n_ubatch`, so r540's whole-ubatch alignment computed `(room / n_ubatch) * n_ubatch == 0` on every contended step and a continuing prompt made no progress while the other slot decoded.  When the whole-ubatch budget is 0 the server now falls back to the room left (`min(n_prompt_budget, room)`), the fallback the reporter validated locally; when at least one whole ubatch fits, the whole-ubatch alignment is unchanged.  (2) Scheduler input copy (block `0019`): the leftover unconditional `ggml_backend_tensor_copy(input, input_cpy)` after the async/sync user-input branch in `ggml_backend_sched_copy_input` is removed.  The branch's sync path already copies (so the default `async_inputs` off path copied user inputs twice) and the async path enqueues `ggml_backend_tensor_set_async` (so the two-lane arm also did a blocking second copy).  (3) Test determinism (block `0012`): `test-generate-models` now passes `-s 1` to `test-llama-archs`, so `test-llama-context`'s replay bound and `test-recurrent-state-depth`'s Phase A bound stop drawing fresh dummy weights on every `check-offline-tests.sh` run; the neighbouring FP8/speculative generators already pass seeds.

**Reproduced here (gfx1201 / ROCm 10.2).**  27B UD-Q4_K_XL, `-np 2 -sm tensor -c 32768 -b 4096 -ub 4096 --spec-type draft-mtp --spec-draft-n-max 3`: the 9901-token prompt on slot 1 read `fair share: budget = 0, added = 0, batch = 4 / 4096` on every contended step and its TTFT was 8.88 s (slot 0's 500-token decode ended at 4.32 s, before the prompt even started).  With the fix the same prompt read `budget = 4092, added = 4092, batch = 4096 / 4096`, TTFT 7.07 s and finished at 8.13 s while the decoder ran to 9.81 s.  On `Qwen3.5-4B-Q8_0` `-b 2048 -ub 2048` the pre-fix gate arm reads 101 contended prompt steps with 0 progressed and prompt done 8.59 s vs decoder end 7.69 s; the fixed arm reads 5 contended steps all progressed, prompt done 2.63 s vs decoder end 8.77 s.

**New gate and diagnostics.**  `scripts/gate-prefill-progress.sh` (gate 72) pins the `-b == -ub` shape: a continuing hybrid/recurrent prompt must overlap a decoding slot, the `-lv 5` census must show contended steps with `budget > 0` and `added > 0`, the prompt must finish while the decoder is still generating, and no abort/GPU fault may occur.  Its `--self-test` ran against a saved pre-fix binary and rejected it on the three progress checks.  We also ran `check-offline-tests.sh` twice before the seed fix: the first run flaked `test-llama-context` (`kimi-k3-moe.gguf` replay nmse 0.000206) and `test-recurrent-state-depth` (Phase A n_rs_seq=8 max diff 1.12504e-05); after `-s 1` it passes deterministically with the four environment exemptions only.

**Where it landed / trees.**  Block `0012` amended (`tests/CMakeLists.txt` seed), block `0016` amended (`tools/server/server-context.cpp` fallback), block `0019` amended (`ggml/src/ggml-backend.cpp` stray copy removed); blocks after each replay strictly; tree `263860adbb3ed340387c919573c44a448387682d`, derived deterministic tip `5c0a68813`, `release.json` re-derived to `v20-8e821c729-r545`.

**Gates on tree `263860adbb3ed340387c919573c44a448387682d` (gfx1201, ROCm 10.2 unless noted).**  `validate-set.sh` **OK** (strict 21/21 apply/tree match, 0 optional, rung reconciliation 0 unexplained / 0 new, closure 11, block syntax 76, credit 57 handles / 158 rows / 0 debt, Windows portability/system headers/tree hygiene/macro-brace-init clean); whole-set `all` build clean; `check-shlib-symbols.sh` **16/16**; `check-gen-docs.sh` ok; `check-offline-tests.sh` **PASS** (4 env-exempt, deterministic); coherence 4B Q8_0 `111 chars sha=7e6229b260f6` on 1 GPU and 3-GPU `-sm tensor`, 27B UD-Q4_K_XL `90 chars sha=d45e2221805a`; canonical `gate-prefill-logits.sh` **mean KLD 0.000017 / same-top-p 99.922 %**; `gate-prefill-progress.sh` **PASS 7/7** (`--self-test` rejects the pre-fix binary: 0 progressed, prompt done after decoder); `gate-two-lane-prefill.sh` **PASS 15/15** (engaged text `86b7f9b5aa80`, refusals clean, GPU journal clean); `gate-prefill-fairness.sh` **PASS** (short TTFT 1.73 -> 0.67 s, 2.6x, 0 uneven share steps); `gate-prefill-duty.sh` **PASS** (14 -> 126 decode tokens 9.0x, prefill stretch 2.19x, 0 empty batches); `gate-park-idle-slots.sh` **PASS** (park == lazyoff A-D, post-concurrency compaction traced, E == E1); `gate-ckpt-reuse.sh` **PASS**; `gate-kv-admit.sh` **PASS**; `gate-cache-ram.sh --quick` **PASS**; `gate-server-text-reuse.sh` **PASS 20/20**; GPU fault journal clean; `gate-optional-build.sh` SKIP (0 artifacts); cross-arch `gate-prefill-progress.sh` **PASS 7/7** on gfx1151 (`halo`, Qwen3.5-4B Q8_0: 5/5 progressed, prompt done 5.06 s vs decoder 20.71 s) and gfx1100 (`fingon`, Qwen3.5-9B Q8_0: 5/5 progressed, prompt done 3.41 s vs decoder 10.93 s), both remote builds clean.

Record: `patches/README.md` 261216.005 + blocks `0012`/`0016`/`0019`; `INVARIANTS.md` r545; `CONTRIBUTORS.md` (issue #547); `scripts/gate-prefill-progress.sh` (gate 72); `MANIFESTS.md`; `scripts/README.md`; `archive/work/issue-547/`; `benchmarks/2026-12-16-issue-547-mixed-slot-prefill.md`.  Release actions follow in 261216.006.

## 261216.004 (r544) -- the release actions: tag `v20-8e821c729-r544`, delivery push, PR #512 closed as folded, fork re-cut (tip `cb2f1bc26`, tree `7aa151c31237d1d3a65e489fcd8a9b259d15da31`)

**What was published.**  The annotated tag `v20-8e821c729-r544` on delivery commit `6f5a5e76166ce5234075cd70935df9987c3f840f` on delivery `main`, pushed to `origin`; the tag-triggered `Release patch set` workflow succeeded and the GitHub Release exists with its four assets (`patches.tar.gz`, `rdna-boosts-all.patch`, `release.json`, `SHA256SUMS`), and `Validate delivery set` was triggered on the tag and on `main`.  The fork's `rdna-boosts` branch was re-cut at `.base` (`8e821c729`) by `scripts/fork-refresh.sh --push --yes`: applied tree `7aa151c31237d1d3a65e489fcd8a9b259d15da31` == `release.json`, tip `cb2f1bc26b8a248461bb9826d89884bf262ea726` (`gh api repos/stew675/llama.cpp/branches/rdna-boosts --jq .commit.sha` reads the same; lease replaced `336a23deb`).  PR #512 was answered with the assessment/fold notes (the three defects and two selection leaks corrected at the fold, gate 71 and cross-arch results) and closed as folded; the submission is archived at `archive/work/server-text-reuse/`, and `beta/README.md` records the empty candidate set at r544.

**Container images.**  The `radiance` container watcher polls for the tag and builds the ROCm 10.2 images off-host; `scripts/build-containers.sh --verify-only` at release-action time read 3/6 tags present and the three r544 tags missing (`full-rocm-10.2-v20-8e821c729-r544`, `rocm-10.2-v20-8e821c729-r544`, module coverage; the moving tags still carried `sha256:4fb3c8ab597b`).  Re-check with `scripts/build-containers.sh --verify-only` once the worker reports.

## 261216.003 (r544) -- PR #512 folded: `server-text-reuse` -- cached-token splicing keeps a warm re-sent turn reusable when it is re-tokenized differently, block `0016`

**What landed.**  Contributor PR #512 (`@ioctlLR` / Andrew Ward, `beta/server-text-reuse/`, register in `CONTRIBUTORS.md`) is folded into block `0016` (no new block; 21 default patches unchanged in count).  `align_task_tokens()` in `tools/server/server-context.cpp` runs before `slot_sched.select()`: for the idle slot with the longest token prefix, it walks the cached tokens over the request suffix's bytes and splices cached tokens up to the last point that is also a token boundary of the request, requiring a special token on either side (CONTROL/USER_DEFINED/UNKNOWN by vocab attribute) to be the same token id at the same byte offset and skipping any suffix carrying media (`LLAMA_TOKEN_NULL`).  Default on; `LLAMA_SERVER_TEXT_REUSE=0` restores token-prefix matching; the `-lv 4` census is `text reuse: token prefix <p> -> <q> of <c> cached (prompt <n> -> <m> tokens)`.  `server_task_params` also stores the chat message delimiters (`server_task.h`) so the splice can recompute `message_spans` for checkpointing.

**Assessment and corrections.**  The feature is sound and its claim reproduces (QFN agentic turns and our probes), but the submitted `align_task_tokens` had three defects and two selection leaks, all fixed at the fold: (1) it ran for every task type and even with `cache_prompt:false`, so idle slot state could change tokenization/logits of a request that must not reuse cache -- reproduced `prompt_n` 2904 vs canonical 2902 and first-token logprob `-0.369307` vs `-0.362929`; now gated to non-stateless COMPLETION/INFILL tasks with `cache_prompt` on. (2) it called `llama_vocab_get_attr()`/`common_token_to_piece()` on a client-supplied token array before `launch_slot_with_task()`'s `validate()`; posted `[999999999, 100]` after a seeded slot aborted the server in `std::out_of_range` -- now `validate()` runs first and the request gets its normal HTTP 400. (3) it left `n_cmpl` child tasks (cloned before the splice) and `message_spans` stale and could splice from a lora-incompatible or non-selectable slot -- now children receive a clone of the spliced tokens and recomputed spans, lora-incompatible slots are skipped, and unpinned splices require the similarity path/threshold.  The `has_mtmd` early return and media/tail checks in the submission are kept.

**Where it landed / trees.**  Block `0016` amended (two files `tools/server/server-context.cpp`, `tools/server/server-task.h`); blocks `0017`-`0300` replayed strictly; tree `7aa151c31237d1d3a65e489fcd8a9b259d15da31`, derived tip `cb2f1bc26`; `release.json` re-derived to `v20-8e821c729-r544`.

**Validation here (gfx1201 / ROCm 10.2 unless noted; gfx1100 `fingon` and gfx1151 `halo` builds + gate).**  `validate-set.sh` **OK** (strict 21/21 apply/tree, 0 optional, closure 11, block syntax 76, rung reconciliation 0 unexplained / 1 new env, credit 57 handles / 157 rows / 0 debt, Windows portability / system headers / tree hygiene / macro-brace-init clean); whole-set `all` build clean; `check-shlib-symbols.sh` **16/16**; `check-gen-docs.sh` ok; `check-offline-tests.sh` **PASS** (third run; first two hit the known random-fixture `kimi-k3-moe.gguf` replay nmse 0.000322 > 1e-4 and the 4 env-exempt tests); coherence 1 GPU `1c5d32ac537d` and 3-GPU tensor `7e6229b260f6` == r543; canonical `gate-prefill-logits.sh` **mean KLD 0.000017 / same-top-p 99.922 %**; `gate-server-text-reuse.sh` (gate 71) **PASS 20/20 with GPU fault journal clean** on 1 GPU and 3-GPU `-sm tensor`: split re-send 183 evaluated vs 3236 off, special guard 3235, `cache_prompt:false` canonical 3053 and identical logprob, invalid token HTTP 400 server alive, ordinary canonical/warm identical, `n_cmpl:2` both 200, 2-slot auto/pin0 5 vs pin1 3058, 4-slot unified clean + splice logged, mmproj text 183 vs 3236 off and real image 200; `gate-tool-text.sh` **55 passed / 0 failed** (1 skipped no-faults); `gate-park-idle-slots.sh` PASS; `gate-ckpt-reuse.sh` PASS; `gate-kv-admit.sh` PASS; `gate-cache-ram.sh --quick` PASS; `gate-prefill-fairness.sh` PASS; `gate-prefill-duty.sh` PASS; cross-arch: gfx1151 (`halo`) Qwen3.5-4B Q8_0 gate **PASS 16/16** (2 skipped no-mmproj/no-faults), gfx1100 (`fingon`) Qwen3.5-9B Q8_0 gate **PASS 16/16** (2 skipped); both remote builds clean.  The first gate run on gfx1100 used Gemma4-E4B, whose non-byte-level tokenizer cannot construct the gate's synthetic byte-preserving split (it reported the expected skip/fail, not a code defect, and the Qwen arm passed).  GPU journal clean.

Record: `patches/README.md` 261216.003 + block `0016`; `DIAGNOSTIC.md` §63; `ENVIRONMENT.md` §63; `INVARIANTS.md` r544; `CONTRIBUTORS.md` (PR #512); `archive/work/server-text-reuse/`; `benchmarks/2026-12-16-pr512-server-text-reuse.md`; `scripts/gate-server-text-reuse.sh` (gate 71); `MANIFESTS.md`; `scripts/README.md`.  Release actions (tag/push/fork refresh/PR response) are OWED at this entry.

## 261216.002 (r543) -- the release actions: tag `v20-8e821c729-r543`, delivery push, PR #510 closed as folded, fork re-cut (tip `336a23deb`, tree `eb1af7e317fc56fb5abe85a9435b3ebe999fcaaa`)

**What was published.**  The annotated tag `v20-8e821c729-r543` on delivery commit `c848c26c802f6202ed14a56e895814b02d9987b4` on delivery `main`, pushed to `origin`; the tag-triggered `Release patch set` workflow and `Validate delivery set` workflow were triggered on that commit.  The fork's `rdna-boosts` branch was re-cut at `.base` (`8e821c729`) by `scripts/fork-refresh.sh --push --yes`: applied tree `eb1af7e317fc56fb5abe85a9435b3ebe999fcaaa` == `release.json`, tip `336a23deb01a726364f220536528efe173521def` (`gh api repos/stew675/llama.cpp/branches/rdna-boosts --jq .commit.sha` reads the same; lease replaced `e67e6526c`).  PR #510 was answered with the assessment/fold notes and closed as folded; the submission is archived at `archive/work/qsa-verify-fused/`, and `beta/README.md` records the empty candidate set at r543.

**Container images.**  The `radiance` container watcher polls for the tag and builds the ROCm 10.2 images off-host; `scripts/build-containers.sh --verify-only` is owed once the worker reports.  The previous r542 image check was still pending at release-action time.

## 261216.001 (r543) -- PR #510 folded: `qsa-verify-fused` -- the fused QSA indexer score and its derived key cache serve the single-stream verify band (`n_tps <= 8`), block `0012`

**What landed.**  Contributor PR #510 (`@ioctlLR` / Andrew Ward, `beta/qsa-verify-fused/`, register in `CONTRIBUTORS.md`) is folded into block `0012` (no new block; 21 default patches unchanged in count).  `ggml_indexer_score` gains `n_tps` (op param 15) and a nullable bias; the fused score serves `n_tps <= QSA_DECODE_BAND` (8) on one stream instead of `n_tokens == 1` only, pools/norms/ropes each block once and loops query tokens, and derived pool rows run a warp-per-row kernel (`GGML_CUDA_QSA_SCORE_WARP=0` restores the 256-thread kernel; byte-identical here).  qwen4exp's fused guard is `n_tps <= QSA_DECODE_BAND && n_stream == 1`; the derived cache advances on the band, `seq_rm` keeps pool rows that end before the edited position for single-stream unranked groupings (`pool_invalidate_from`) while other edits still drop the pool, and `llama_graph_n_input_tensors` steps over a NULL `src` (the score op leaves `src[5]` NULL on the derived-bias band).  The submission was cut on r513; all seven files applied cleanly at r542 and were folded as new block `0012` lines, with blocks `0013`-`0300` replayed strictly.

**Assessment and corrections.**  No correctness defect was found.  The README's claims are substantially accurate: KLD arms (warp-rows vs 256-thread, derived-cache on vs off) read mean 0.000000 / max 0.000060 (run floor) / same-top-p 100.000 % on Qwen4 Q4_K_M at ctx 8192 W=4 with `--kv-attendance-pool on`; arm (c) against the per-op chain read **bit-identical within the run floor** here (not the README's small non-zero 0.000015 — conservative, not a defect).  Two adjustments were made at the fold: `GGML_CUDA_QSA_SCORE_WARP` was missing from `DIAGNOSTIC.md` §8 (added, with the `ENVIRONMENT.md` §8 note), and the PR's branch was stale against `main` (r513 cut with the r420-era beta banner), so the submission is archived at `archive/work/qsa-verify-fused/` and `beta/README.md` records the promotion.  `scripts/gate-qsa-multiseq-purity.sh` now sets `LLAMA_QSA_DENSE_DECODE_UNTIL=0` for its default run and adds the `2 4 2048` / `2 1 2048` verify-band shapes so the <=8 band reaches the sparse scorer.

**Where it landed / trees.**  Block `0012` amended (all seven files: `ggml/include/ggml.h`, `ggml/src/ggml.c`, `ggml/src/ggml-cuda/indexer-score.cu`, `src/models/qwen4exp.cpp`, `src/llama-memory-hybrid-idx.{h,cpp}`, `src/llama-context.cpp`); blocks `0013`-`0300` replayed strictly; tree `eb1af7e317fc56fb5abe85a9435b3ebe999fcaaa`, derived deterministic tip `336a23deb`; `release.json` re-derived to `v20-8e821c729-r543`.

**Validation here (gfx1201, ROCm 10.2 unless noted; record `benchmarks/2026-12-16-pr510-qsa-verify-fused.md`).**  KLD arms and baseline-vs-patch at `-ub 4/8/256`: all mean 0.000000 / max 0.000060 / 100.000 %; width purity W=1..8 `maxdiff_vs_W8=0` on 1-GPU f16/q8_0, 3-GPU `-sm tensor` q8_0 and gfx1151; multi-sequence unified S=2 W=1/4, S=4 W=2 and shared-prefix S=2 W=4: derived == mask == baseline bit-identical logits on gfx1201 and gfx1151; MTP rollback (`n_max` 3 and 7) text identical across baseline/default/chain/cache-off/`QSA_SCORE_WARP=0`; 4-slot unified MTP server clean with no cross-slot leakage; gfx1100 (`fingon`) Qwen4 IQ4_NL MTP sparse default == chain == cache-off (`060b4f489943`); gfx1100/gfx1151 builds clean.  Speed on delivery shapes: 2-GPU layer Qwen4 Q4_K_M with attendance pool at ~57K depth 83.2/84.0 -> 90.4/91.4 t/s (+8.6/+8.9 %, identical text); 3-GPU tensor Qwen4 Q8_0 forced sparse 135.6 -> 146.4 t/s (+7.9 %, identical text `070df858d7a9`), prompt flat.

**Gates on tree `eb1af7e317fc56fb5abe85a9435b3ebe999fcaaa`.**  `validate-set.sh` **OK** (strict 21/21 apply/tree match, 0 optional, rung 0 unexplained / 1 new env `GGML_CUDA_QSA_SCORE_WARP`, closure 11 == ratchet, block syntax 76 == ratchet, credit 57 handles / 156 rows / 0 debt, Windows portability/system headers/tree hygiene clean); whole-set `all` build clean; `check-shlib-symbols.sh` **16/16**; `check-gen-docs.sh` ok; `check-offline-tests.sh` **PASS** (4 env-exempt; first run hit the known random-fixture `raon1-moe.gguf` replay nmse 0.000111 vs 1e-4 in `test-llama-context` — same class as r542's note — and the rerun passed); coherence 4B Q8_0 `1c5d32ac537d`; canonical `gate-prefill-logits.sh` **0.000017 / 99.922 %**; `gate-qsa-multiseq-purity.sh` **PASS 21/21** (including the new verify-band shapes); `gate-qwen4exp-quant-coherence.sh` **PASS** (section E fused width-4 census, fused == chain `13406dc51399`, dense differs; IQ4_NL/IQ4_XS gather transparent); `gate-optional-build.sh` SKIP (0 artifacts); `check-gpu-faults.sh` clean.

Record: `patches/README.md` 261216.001; `DIAGNOSTIC.md` §8; `ENVIRONMENT.md` §8; `INVARIANTS.md` r543; `CONTRIBUTORS.md` (PR #510); `archive/work/qsa-verify-fused/`; `benchmarks/2026-12-16-pr510-qsa-verify-fused.md`; `scripts/gate-qsa-multiseq-purity.sh`.

## Archive index — days before today

| day | entries | ids | file |
|---:|---:|---|---|
| 2026-12-15 | 34 | `261215.001-261215.034` | [`WORKLOG-20261215.md`](archive/worklog/WORKLOG-20261215.md) |
| 2026-12-14 | 28 | `261214.001-261214.028` | [`WORKLOG-20261214.md`](archive/worklog/WORKLOG-20261214.md) |
| 2026-12-13 | 25 | `261213.001-261213.025` | [`WORKLOG-20261213.md`](archive/worklog/WORKLOG-20261213.md) |
| 2026-12-12 | 27 | `261212.001-261212.027` | [`WORKLOG-20261212.md`](archive/worklog/WORKLOG-20261212.md) |
| 2026-12-11 | 22 | `261211.001-261211.022` | [`WORKLOG-20261211.md`](archive/worklog/WORKLOG-20261211.md) |
| 2026-12-10 | 25 | `261210.001-261210.025` | [`WORKLOG-20261210.md`](archive/worklog/WORKLOG-20261210.md) |
| 2026-12-09 | 10 | `261209.001-261209.010` | [`WORKLOG-20261209.md`](archive/worklog/WORKLOG-20261209.md) |
| 2026-12-08 | 17 | `261208.001-261208.017` | [`WORKLOG-20261208.md`](archive/worklog/WORKLOG-20261208.md) |
| 2026-12-07 | 29 | `261207.001-261207.029` | [`WORKLOG-20261207.md`](archive/worklog/WORKLOG-20261207.md) |
| 2026-12-06 | 22 | `261206.001-261206.022` | [`WORKLOG-20261206.md`](archive/worklog/WORKLOG-20261206.md) |
| 2026-12-05 | 9 | `261205.001-261205.009` | [`WORKLOG-20261205.md`](archive/worklog/WORKLOG-20261205.md) |
| 2026-12-04 | 17 | `261204.001-261204.017` | [`WORKLOG-20261204.md`](archive/worklog/WORKLOG-20261204.md) |
| 2026-12-03 | 16 | `261203.001-261203.016` | [`WORKLOG-20261203.md`](archive/worklog/WORKLOG-20261203.md) |
| 2026-12-02 | 20 | `261202.001-261202.020` | [`WORKLOG-20261202.md`](archive/worklog/WORKLOG-20261202.md) |
| 2026-12-01 | 11 | `261201.001-261201.010` | [`WORKLOG-20261201.md`](archive/worklog/WORKLOG-20261201.md) |
| 2026-11-30 | 27 | `261130.001-261130.040` | [`WORKLOG-20261130.md`](archive/worklog/WORKLOG-20261130.md) |
| 2026-11-29 | 41 | `261129.001-261129.040` | [`WORKLOG-20261129.md`](archive/worklog/WORKLOG-20261129.md) |
| 2026-11-28 | 23 | `261128.001-261128.023` | [`WORKLOG-20261128.md`](archive/worklog/WORKLOG-20261128.md) |
| 2026-11-27 | 27 | `261127.001-261127.027` | [`WORKLOG-20261127.md`](archive/worklog/WORKLOG-20261127.md) |
| 2026-11-26 | 10 | `261126.001-261126.010` | [`WORKLOG-20261126.md`](archive/worklog/WORKLOG-20261126.md) |
| 2026-11-25 | 16 | `261125.001-261125.016` | [`WORKLOG-20261125.md`](archive/worklog/WORKLOG-20261125.md) |
| 2026-11-24 | 17 | `261124.001-261124.017` | [`WORKLOG-20261124.md`](archive/worklog/WORKLOG-20261124.md) |
| 2026-11-23 | 27 | `261123.001-261123.027` | [`WORKLOG-20261123.md`](archive/worklog/WORKLOG-20261123.md) |
| 2026-11-22 | 40 | `261122.001-261122.040` | [`WORKLOG-20261122.md`](archive/worklog/WORKLOG-20261122.md) |
| 2026-11-21 | 22 | `261121.001-261121.022` | [`WORKLOG-20261121.md`](archive/worklog/WORKLOG-20261121.md) |
| 2026-11-20 | 7 | `261120.001-261120.007` | [`WORKLOG-20261120.md`](archive/worklog/WORKLOG-20261120.md) |
| 2026-11-19 | 8 | `261119.001-261119.008` | [`WORKLOG-20261119.md`](archive/worklog/WORKLOG-20261119.md) |
| 2026-11-18 | 12 | `261118.001-261118.012` | [`WORKLOG-20261118.md`](archive/worklog/WORKLOG-20261118.md) |
| 2026-11-17 | 9 | `261117.001-261117.009` | [`WORKLOG-20261117.md`](archive/worklog/WORKLOG-20261117.md) |
| 2026-11-16 | 8 | `261116.001-261116.008` | [`WORKLOG-20261116.md`](archive/worklog/WORKLOG-20261116.md) |
| 2026-11-15 | 9 | `261115.001-261115.010 (9; .003 absent)` | [`WORKLOG-20261115.md`](archive/worklog/WORKLOG-20261115.md) |
| 2026-11-14 | 10 | `261114.001-261114.010` | [`WORKLOG-20261114.md`](archive/worklog/WORKLOG-20261114.md) |
| 2026-11-13 | 16 | `261113.001-261113.016` | [`WORKLOG-20261113.md`](archive/worklog/WORKLOG-20261113.md) |
| 2026-11-12 | 10 | `261112.001-261112.010` | [`WORKLOG-20261112.md`](archive/worklog/WORKLOG-20261112.md) |
| 2026-11-11 | 37 | `261111.001-261111.037` | [`WORKLOG-20261111.md`](archive/worklog/WORKLOG-20261111.md) |
| 2026-11-10 | 14 | `261110.001-261110.014` | [`WORKLOG-20261110.md`](archive/worklog/WORKLOG-20261110.md) |
| 2026-11-09 | 12 | `261109.001-261109.012` | [`WORKLOG-20261109.md`](archive/worklog/WORKLOG-20261109.md) |
| 2026-11-08 | 17 | `261108.001-261108.017` | [`WORKLOG-20261108.md`](archive/worklog/WORKLOG-20261108.md) |
| 2026-11-07 | 14 | `261107.001-261107.014` | [`WORKLOG-20261107.md`](archive/worklog/WORKLOG-20261107.md) |
| 2026-11-06 | 22 | `261106.001-261106.022` | [`WORKLOG-20261106.md`](archive/worklog/WORKLOG-20261106.md) |
| 2026-11-05 | 20 | `261105.001-261105.020` | [`WORKLOG-20261105.md`](archive/worklog/WORKLOG-20261105.md) |
| 2026-11-04 | 8 | `261104.001-261104.008` | [`WORKLOG-20261104.md`](archive/worklog/WORKLOG-20261104.md) |
| 2026-11-03 | 15 | `261103.001-261103.015` | [`WORKLOG-20261103.md`](archive/worklog/WORKLOG-20261103.md) |
| 2026-11-02 | 22 | `261102.001-261102.020` | [`WORKLOG-20261102.md`](archive/worklog/WORKLOG-20261102.md) |
| 2026-11-01 | 20 | `261101.001-261101.021 (20; .006 absent)` | [`WORKLOG-20261101.md`](archive/worklog/WORKLOG-20261101.md) |
| 2026-10-31 | 16 | `261031.001-261031.016` | [`WORKLOG-20261031.md`](archive/worklog/WORKLOG-20261031.md) |
| 2026-10-30 | 9 | `261030.001-261030.009` | [`WORKLOG-20261030.md`](archive/worklog/WORKLOG-20261030.md) |
| 2026-10-29 | 8 | `261029.001-261029.008` | [`WORKLOG-20261029.md`](archive/worklog/WORKLOG-20261029.md) |
| 2026-10-28 | 14 | `261028.001-261028.014` | [`WORKLOG-20261028.md`](archive/worklog/WORKLOG-20261028.md) |
| 2026-10-27 | 11 | `261027.001-261027.011` | [`WORKLOG-20261027.md`](archive/worklog/WORKLOG-20261027.md) |
| 2026-10-26 | 8 | `261026.001-261026.008` | [`WORKLOG-20261026.md`](archive/worklog/WORKLOG-20261026.md) |
| 2026-10-25 | 17 | `261025.001-261025.017` | [`WORKLOG-20261025.md`](archive/worklog/WORKLOG-20261025.md) |
| 2026-10-24 | 12 | `261024.001-261024.012` | [`WORKLOG-20261024.md`](archive/worklog/WORKLOG-20261024.md) |
| 2026-10-23 | 6 | `261023.001-261023.006` | [`WORKLOG-20261023.md`](archive/worklog/WORKLOG-20261023.md) |
| 2026-10-22 | 12 | `261022.001-261022.012` | [`WORKLOG-20261022.md`](archive/worklog/WORKLOG-20261022.md) |
| 2026-10-21 | 16 | `261021.001-261021.016` | [`WORKLOG-20261021.md`](archive/worklog/WORKLOG-20261021.md) |
| 2026-10-20 | 15 | `261020.001-261020.015` | [`WORKLOG-20261020.md`](archive/worklog/WORKLOG-20261020.md) |
| 2026-10-19 | 15 | `261019.001-261019.015` | [`WORKLOG-20261019.md`](archive/worklog/WORKLOG-20261019.md) |
| 2026-10-18 | 10 | `261018.001-261018.010` | [`WORKLOG-20261018.md`](archive/worklog/WORKLOG-20261018.md) |
| 2026-10-17 | 8 | `261017.001-261017.008` | [`WORKLOG-20261017.md`](archive/worklog/WORKLOG-20261017.md) |
| 2026-10-16 | 12 | `261016.001-261016.012` | [`WORKLOG-20261016.md`](archive/worklog/WORKLOG-20261016.md) |
| 2026-10-15 | 6 | `261015.001-261015.006` | [`WORKLOG-20261015.md`](archive/worklog/WORKLOG-20261015.md) |
| 2026-10-14 | 8 | `261014.001-261014.008` | [`WORKLOG-20261014.md`](archive/worklog/WORKLOG-20261014.md) |
| 2026-10-13 | 7 | `261013.001-261013.007` | [`WORKLOG-20261013.md`](archive/worklog/WORKLOG-20261013.md) |
| 2026-10-12 | 7 | `261012.001-261012.007` | [`WORKLOG-20261012.md`](archive/worklog/WORKLOG-20261012.md) |
| 2026-10-11 | 18 | `261011.001-261011.018` | [`WORKLOG-20261011.md`](archive/worklog/WORKLOG-20261011.md) |
| 2026-10-10 | 4 | `261010.001-261010.004` | [`WORKLOG-20261010.md`](archive/worklog/WORKLOG-20261010.md) |
| 2026-10-09 | 3 | `261009.001-261009.003` | [`WORKLOG-20261009.md`](archive/worklog/WORKLOG-20261009.md) |
| 2026-10-08 | 10 | `261008.001-261008.010` | [`WORKLOG-20261008.md`](archive/worklog/WORKLOG-20261008.md) |
| 2026-10-07 | 9 | `261007.001-261007.009` | [`WORKLOG-20261007.md`](archive/worklog/WORKLOG-20261007.md) |
| 2026-10-06 | 7 | `261006.001-261006.007` | [`WORKLOG-20261006.md`](archive/worklog/WORKLOG-20261006.md) |
| 2026-10-05 | 16 | `261005.001-261005.016` | [`WORKLOG-20261005.md`](archive/worklog/WORKLOG-20261005.md) |
| 2026-10-04 | 8 | `261004.001-261004.008` | [`WORKLOG-20261004.md`](archive/worklog/WORKLOG-20261004.md) |
| 2026-10-03 | 2 | `261003.001-261003.002` | [`WORKLOG-20261003.md`](archive/worklog/WORKLOG-20261003.md) |
| 2026-10-02 | 8 | `261002.001-261002.008` | [`WORKLOG-20261002.md`](archive/worklog/WORKLOG-20261002.md) |
| 2026-10-01 | 1 | `261001.001-261001.001` | [`WORKLOG-20261001.md`](archive/worklog/WORKLOG-20261001.md) |
| 2026-09-30 | 3 | `260930.001-260930.003` | [`WORKLOG-20260930.md`](archive/worklog/WORKLOG-20260930.md) |
| 2026-09-29 | 5 | `260929.001-260929.005` | [`WORKLOG-20260929.md`](archive/worklog/WORKLOG-20260929.md) |
| 2026-09-28 | 6 | `260928.001-260928.006` | [`WORKLOG-20260928.md`](archive/worklog/WORKLOG-20260928.md) |
| 2026-09-27 | 6 | `260927.001-260927.006` | [`WORKLOG-20260927.md`](archive/worklog/WORKLOG-20260927.md) |
| 2026-09-26 | 4 | `260926.001-260926.004` | [`WORKLOG-20260926.md`](archive/worklog/WORKLOG-20260926.md) |
| 2026-09-25 | 9 | `260925.001-260925.009` | [`WORKLOG-20260925.md`](archive/worklog/WORKLOG-20260925.md) |
| 2026-09-24 | 1 | `260924.001-260924.001` | [`WORKLOG-20260924.md`](archive/worklog/WORKLOG-20260924.md) |
| 2026-09-22 | 3 | `260922.001-260922.003` | [`WORKLOG-20260922.md`](archive/worklog/WORKLOG-20260922.md) |
| 2026-09-21 | 12 | `260921.001-260921.012` | [`WORKLOG-20260921.md`](archive/worklog/WORKLOG-20260921.md) |
| 2026-09-20 | 2 | `260920.001-260920.002` | [`WORKLOG-20260920.md`](archive/worklog/WORKLOG-20260920.md) |
| 2026-09-19 | 3 | `260919.001-260919.003` | [`WORKLOG-20260919.md`](archive/worklog/WORKLOG-20260919.md) |
| 2026-09-18 | 7 | `260918.001-260918.007` | [`WORKLOG-20260918.md`](archive/worklog/WORKLOG-20260918.md) |
| 2026-09-17 | 2 | `260917.001-260917.002` | [`WORKLOG-20260917.md`](archive/worklog/WORKLOG-20260917.md) |
| 2026-09-16 | 2 | `260916.001-260916.002` | [`WORKLOG-20260916.md`](archive/worklog/WORKLOG-20260916.md) |
| 2026-09-15 | 7 | `260915.001-260915.007` | [`WORKLOG-20260915.md`](archive/worklog/WORKLOG-20260915.md) |
| 2026-09-14 | 2 | `260914.001-260914.002` | [`WORKLOG-20260914.md`](archive/worklog/WORKLOG-20260914.md) |
| 2026-09-13 | 7 | `260913.001-260913.007` | [`WORKLOG-20260913.md`](archive/worklog/WORKLOG-20260913.md) |
| 2026-09-12 | 17 | `260912.001-260912.017` | [`WORKLOG-20260912.md`](archive/worklog/WORKLOG-20260912.md) |
| 2026-09-11 | 11 | `260911.001-260911.011` | [`WORKLOG-20260911.md`](archive/worklog/WORKLOG-20260911.md) |
