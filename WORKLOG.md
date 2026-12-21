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

## 261220.013 (wip) -- HOP-12 + HOP-13 carried, FINAL RE-CUT at snapshot `6a72ead81`; campaign complete, release pending sign-off

**What changed.**  Carried HOP-12 `1e74fb875..18e1bd7e5` (15 commits, #151–#165) onto `6410c5db0` → carry tip
`4ba3a272e`, tree `98a0be0fb7f0246df441ce51afee9b612f0bb6e2` (norm.cu `__launch_bounds__` + delivery template
params union; iq2_xs MMQ re-quant union keeping 4-arg `ggml_cuda_mmq_util_funcs` + `mmq_get_q8_1_ds_layout`;
mtmd batch_ext/DFlash/metal TQ/OpenCL additive; `MUL_MAT_FUSION` not run at HOP-12).  `origin/master` re-checked
(T-42) and had moved to `6a72ead81` (+11 commits); HOP-13 carried `18e1bd7e5..6a72ead81` (11 commits, #166–#176)
onto `4ba3a272e` (MMVQ launch simplification unioned into delivery's reworked launcher; iq2_s MMQ re-quant union;
GPT-NeoX / Quark / OpenCL / hexagon / convert additive).  Two correctness fixes found by the op/shlib gates and
folded into the HOP-13 tip (carry) and block 0006 (set): (1) `common-rdna-host.cuh` declines routed `MUL_MAT_ID`
per-tensor NVFP4 scales — fixed pre-existing HOP-11 upstream #33745 `gate_up_only` `MUL_MAT_FUSION` abort
(2096/2096 PASS); (2) `mmvq-moe.cu` added `GGML_CUDA_MMVQ_MOE_INSTANTIATE(TQ1_0/TQ2_0)` — fixed undefined
symbols in `libggml-hip.so` from HOP-7's TQ union (`check-shlib-symbols` 16/16, `gate-tq` 18/18).

**FINAL RE-CUT at `6a72ead81`.**  Reconstructed the 21-block chain on pristine `6a72ead81` from the HOP-7 set
ownership mapped onto the carry tree via the HOP-7 procedure (`/tmp/recut13_build.py`/`_materialize.py`) and
`scripts/recut-chain.py` with `RECUT_DEFER_TSV` (1 edge: `qwen4exp_mtp_sparse_enabled` in block 0012); final
carry tip `436e087ab994ad67988afe938140c1fcf74840c2`, tree
`9e8d095f499694ab497652ed1d7ba0204e2bca35`; `rebase-261220/set` tip
`3784507d3308564fb2ef34d84ec79963008a82ac`, tree `9e8d095f` == carry, base `6a72ead81`, base_tree
`ad1374cb99ebff22069537737abc469c39f47fc1`, 20 official + 1 temporary = 21 default, 0 optional, release string
inherited `v20-c4b6890f8-r578`.  3 HOP-13 recut attribution rows added to `patches/BLOCK-CLOSURE-ALLOW.tsv`
(HOP-7/HOP-10/HOP-12 rows kept; `FILE-SET-RETIREMENTS.tsv` unchanged/scoped to `v20-c4b6890f8-r578`).
`make-patches.sh`/`make-release.sh` regenerated patches, `rdna-boosts-all.patch`, `release.json`.

**Checks on final tree `9e8d095f`:** `validate-set.sh` PASS (strict 21/21 fresh tarball, tree match, closure 0,
syntax 61 ≤ 76, credit 0 debt, rung 0 unexplained with 5 allowed, hub-header/Windows/macro/hygiene OK);
`check-rung-file-sets.py`, `check-block-closure.py --strict` 0, `check-credit.sh`, `check-gen-docs.sh`,
`check-offline-tests.sh` PASS (4 environment-exempt), `preserve.py` PASS (0 LOST/0 RENAMED), `check-shlib-symbols`
16/16, `build-containers --check-module` PASS.  **Model/op gates:** build ok; coherence `1c5d32ac537d` == HOP-0…12;
`gate-prefill-logits.sh` KLD `0.000000 / 100.000 %`; FA `7999/7999` x3; MUL_MAT `3136/3136` x3; MUL_MAT_FUSION
`2096/2096` x3; MUL_MAT_ID `1793/1793` x3; iq2_s `49/49` x3; width probe RS=0 PASS P=256/508 maxdiff 0;
`gate-tq` 18/18; test-mtmd-model 99 OK/0 FAIL/4 TODO; test-mtmd-impl 32/932; test-chat, test-batch-alloc 63/442,
test-arg-parser, test-server-component 83/587, test-llama-archs quark 4/4/gptneox 5/5/inkling2 4/4; ctest
tokenizer/unicode/chat 21/22 (`test-tokenizers-ggml-vocabs` git-lfs exempt REPORTED); `--check-groups` 39744;
`check-gen-docs` PASS; `check-gpu-faults` clean.  **Cross-arch final tree:** gfx1100 fingon (build ok, 9B Q8_0
`aa6691ba9089`, FA 7943/7943, iq2_s 49/49, width probe PASS) and gfx1151 halo synced from r578 (build ok, 9B
`aa6691ba9089`, FA 7943/7943, MUL_MAT q8_0 137/137, width probe PASS).  All PASSes recorded with
`gate-evidence.sh` on tree `9e8d095f…`; personal fork backup branches `rebase-261220/carry` and
`rebase-261220/up` pushed, delivery repo `rebase-261220` pushed.  **No tag, no `rdna-boosts` fork refresh, no
container publish — release awaits maintainer sign-off.**  Open: D403 qwen4exp strided-gate measurement owed;
D407 open; known pre-existing gemma4 prune-mask assert and git-lfs tokenizer test; full model-level MANIFESTS
ladder not re-run wholesale on the final tree (see HANDOFF §2).

## 261220.012 (wip) -- HOP-11 carried (15 commits: MMQ q2_k/Q3_K load re-quants, indexed-bias grouping, Inkling SWA cont, Vulkan BF16); ladder green

**What changed.** Carried `67c5ad3dd..1e74fb875` (15 commits, #136–#150) with `tools/hop.sh` onto HOP-10 carry
`b03f62e14`; carry tip `6410c5db0cff9267bb13559cb90868876454f3e5`, tree
`11a7203eba7d8924f81f7ca0952326bebb9d21ec`.  No re-cut.  Conflicts resolved union, delivery mechanism first:
`f863e4313` (MMQ q2_k->q8_0 re-quant) kept the delivery 4-arg `ggml_cuda_mmq_util_funcs` and extended the
delivery `mmq_get_q8_1_ds_layout(type_x, cc)` in `quantize-types.cuh` with upstream's Q2_K D4/D2S6 arch
conditional (all callers pass `cc`; duplicate function not re-added in `quantize.cu`); `ca6e2e460` (Q3_K upcast)
kept the `AMD_WMMA_AVAILABLE` `q8_0_16` vec_dot vs the other-arch `q8_0_q8_1` one in the same 4-arg util funcs;
`d2413cefa` (grouped Q heads for indexed bias in MMA FA) ported into the delivery's `fattn-mma-f16.cuh` structure
(`tile_bins`/`load_bias_bins` helpers, new `add_bias<ncols1,ncols2,nbatch_fa,nstages,oob_check>`, `zt_gqa`
threaded through iter/process_tile/kernel, `gqa_ratio` fastdiv in `fattn_bias_indexed`, bins shared-memory
sizing, TLS/Volta/Turing guards; `use_gqa_opt` keeps `has_mask`/`K->ne[1]`/mask-ne2 and allows grouped bias
except RDNA3; best-kernel bias branch keeps delivery's AMD TILE/NONE fallback).  #136 inkling2, #147 metal BF16,
#148 vocab Unicode, #149/#150 OpenCL and Vulkan commits auto-merged additive (T-74: vocab/inkling/vulkan/opencl
delivery lines all intact).  T-3/T-74 missing delivery `+` lines accounted as re-expressions (new `cc`, `zt_gqa`,
`bias_indexed` params, `head_bias`/`sinks_f` wraps, upstream Q2_K vecdot swap); no delivery arm/knob/kernel/
instance/block lost (D401/D402/D403 intact).  Mixed K/V dispatch/instances unchanged (preserve 7733 FA instances;
`gate-mixed-kv --build` not applicable).

**Verification on tree `11a7203e`.** `preserve.py` **PASS** (0 LOST/0 RENAMED); `~/bin/build-llama-rocm` `all`
**ok**; coherence 4B Q8_0 3-GPU tensor seed42 `1c5d32ac537d` == HOP-0…10; `gate-prefill-logits.sh` **PASS**
`0.000000 / 100.000 %`; `test-backend-ops` FA **7999/7999** x3 devices, MUL_MAT **3134/3134** x3 devices,
MUL_MAT q2_K **66/66**, q3_K **64/64** x3; `test-logits-width-probe RS=0` **PASS** P=256/508 worst maxdiff 0;
`gate-inkling-decode.sh` **PASS** (5 text arms, censuses, DEPTH_MIX/LOOP_CTRL/PAD/FILL op oracle, RDNA3_0 arms
inert on gfx1201); ctest tokenizer/unicode/chat **21/22** (git-lfs exempt `test-tokenizers-ggml-vocabs` REPORTED),
`test-chat*`/`test-arg-parser` PASS; `test-llama-archs -a inkling2` **2/2**; `check-gen-docs.sh` PASS; qwen4exp
MTP sidecar target text `21760620d4ab` == HOP-9.  **Cross-arch fingon (gfx1100)** build ok, 9B Q8_0 greedy
`aa6691ba9089` == gfx1201, FA **7943/7943**, MUL_MAT q2_K 66/66 / q3_K 64/64 / q8_0 137/137, width probe
**PASS** P=256/508.  `check-gpu-faults.sh` clean.  Evidence recorded on
`11a7203eba7d8924f81f7ca0952326bebb9d21ec` for preserve, build, coherence, gate-prefill-logits,
test-backend-ops, mul-mat-types, test-logits-width-probe, gate-inkling-decode, test-tokenizer (REPORTED),
test-chat, check-gen-docs, test-arg-parser, test-llama-archs, qwen4exp-mtp-arm, check-gpu-faults,
cross-arch-fingon.

## 261220.011 (wip) -- HOP-10 carried (15 commits: NemoChonk rollback, KV re-create on FA disabled, server n_ctx); ladder green

**What changed.** Carried `b1c080690..67c5ad3dd` (15 commits, #121–#135) with `tools/hop.sh` onto HOP-9 carry
`ccaa79acb`; carry tip `b03f62e14a0aaa096dbd3beb64c135ac855323d5`, tree
`2c32f9ae0525981bd416ace2397336098845575c`.  No re-cut.  `origin/master` still `18e1bd7e5` (T-42).  Conflicts:
`50e24fd01` Vulkan scalar FA shader — kept delivery `any_live`/`any_mask` masked-cell V-read skip invariant and
moved upstream's `V_PREFETCH` after the `!any_live` continue, adopting `USE_EXP2`/`load_v`/`fma` union;
`67c5ad3dd` NemoChonk rollback — `LLM_ARCH_NEMOCHONK` added to `cparams.rs_replay` list (delivery comment kept),
other 6 files auto-merged (householder `n_steps`/`n_pend_gdn` union); `8f3abefc7` KV re-create on auto FA
disabled and `3e3b48794`/`075e6c75d` server router `context_length` + u8path drop auto-merged with delivery
hooks intact (`params_mem`/`create_memory`, `has_bias` launch names).  T-74: only `flash_attn.comp` 2 re-expressed
`fma` lines + pre-existing `llama-context.cpp` HOP-5 residues missing; D402/D403 intact.

**Verification on tree `2c32f9ae`.** `preserve.py` **PASS**; `~/bin/build-llama-rocm` `all` **ok**; coherence 4B
Q8_0 3-GPU tensor `1c5d32ac537d` == HOP-0…9; `gate-prefill-logits.sh` **PASS** `0.000000 / 100.000 %`;
`test-backend-ops` FA **7992/7992** x3; `gate-kv-residency.sh` **PASS** (`SELFTEST_HOLD_VACUOUS_ARCHS="gfx1151
gfx1201"`); `gate-kv-admit.sh` + `--self-test` **PASS** (23 failing checks); `gate-park-idle-slots.sh` A–D +
compaction PASS with `MOE_EXPERT_HEATMAP=load` (E==E1 pre-existing REPORTED; unpinned C flip = documented
sensitivity); `gate-ckpt-reuse.sh` **PASS**; `gate-rs-empty-copy.sh` **PASS**; `check-offline-tests.sh` **PASS**
(4 environment-exempt); `test-recurrent-state-depth` 1-GPU/3-GPU tensor REPORTED (64 failures = documented
pre-existing `n_rs_seq >= 8` Phase-A band, Phase B/C pass); NemoChonk Nano 95B Q8_K_XL 3-GPU `-sm layer` decode
`48a3f7167b7e` and MTP sidecar target text `48a3f7167b7e` (-c 4096); `test-server-component` **83/587**;
router `/models` `context_length` arm **PASS** (256 unloaded == loaded meta.n_ctx == 256 after unload; pytest
absent so upstream `test_router.py` not run); `test-arg-parser`/`test-chat` PASS; `test-mtmd-model` **99 OK**;
`test-mtmd-impl` **32/932**; ctest tokenizer/unicode/chat **21/21**; `test-llama-archs`
(nemochonk|qwen4exp|qwen35moe) **9/9**; `check-gen-docs.sh` PASS.  **Cross-arch fingon (gfx1100)** build ok, 9B
Q8_0 greedy `aa6691ba9089`, FA **7936/7936**, RSD Phase B/C pass (Phase A documented 80-fail band 1..7).
`check-gpu-faults.sh` clean.  Evidence recorded on `2c32f9ae0525981bd416ace2397336098845575c` for preserve, build,
coherence, gate-prefill-logits, test-backend-ops, gate-kv-residency, check-offline-tests, gate-ckpt-reuse,
gate-rs-empty-copy, test-recurrent-state-depth (REPORTED), nemochonk-model, test-server-component,
test-arg-parser, test-chat, test-mtmd-model, test-mtmd-impl, test-tokenizer, test-llama-archs, check-gen-docs,
router-context-length, gate-kv-admit, gate-kv-admit-selftest, gate-park-idle-slots (REPORTED), check-gpu-faults,
cross-arch-fingon.

## 261220.010 (wip) -- HOP-9 carried (15 commits: Glimmer 1.5, vocab regex engine, attention output gate, MXFP4 few-row MMQ); ladder green

**What changed.** Carried `58a8fd55d..b1c080690` (15 commits, #106–#120) with `tools/hop.sh` onto HOP-8 carry
`f656d5b91`; all 15 auto-merged (no manual git conflicts), carry tip `ccaa79acb`, tree
`d8ac284a5375f88b22a22c1f204be676ae65723c`.  `origin/master` re-checked at HOP-8: still `18e1bd7e5` (T-42).
Commits: `b4db4ebf8` Glimmer 1.5 vision/video (mtmd+converter, additive), `af0cdb0a1` vocab regex engine
(new `src/llama-vocab-regex.{cpp,h}`, `llama-vocab.cpp`, `unicode.*`, CMake), `79513e8fb` attention output gate
strided view, `76559a2ae` regex match init, `fc811bad2` CUDA few-row MMQ MXFP4 (`mmq-few.cu`, `gemm.cpp`), plus
OpenCL/SYCL/WebGPU/CI/UI commits.  **D403 resolution:** in delivery-owned `src/models/qwen4exp.cpp` the upstream
strided-gate hunk was reverted to the delivery graph (`ggml_cont_2d` gate + 2-D mul) per D403; the same upstream
change is carried in `clef`/`clover-moe`/`qwen35`/`qwen35moe`/`qwen3next`.  Op-level measurement of the
qwen4exp strided-gate addition remains owed (recorded in D403; no delivery arm changed).  #112 vocab replacement
preserved every delivery vocab line (T-74 missing 0); #106 mtmd additive; #119 only adds MXFP4 few-row MMQ and
test coverage (the T-74 `gemm.cpp` line differences are upstream appending `GGML_TYPE_MXFP4` to its own lists,
all prior types preserved).  No re-cut (carry-only); final re-cut at HOP-12 must pick up new
`src/llama-vocab-regex.*` and the HOP-8 `create_memory` hooks.

**Verification on tree `d8ac284a`.** `preserve.py` **PASS** (7733 FA instances, 1195 files, 19 options, 204
defines, 619 env vars; 24 pre-existing dead tile instances); `~/bin/build-llama-rocm` `all` **ok**; coherence 4B
Q8_0 3-GPU tensor seed42 `1c5d32ac537d` == HOP-0…8; `gate-prefill-logits.sh` **PASS** `0.000000 / 100.000 %`
against existing base; `test-backend-ops` `FLASH_ATTN_EXT` **7992/7992** x3 devices, `MUL_MAT` **3123/3123** x3,
4/4 backends; `test-logits-width-probe RS=0` 4B Q8_0 **PASS** P=256 and boundary P=508, worst maxdiff 0;
qwen4exp MTP sidecar target text `21760620d4ab` == no-MTP; `test-mtmd-model` **99 OK / 0 FAIL / 4 TODO** (incl
`muse-glimmer-1.5`), `test-mtmd-impl` **31/904**; ctest tokenizer/unicode/chat **21/21 Passed**; `test-chat` all
passed; `check-gen-docs.sh` PASS; `check-gpu-faults.sh` clean.  **Cross-arch fingon (gfx1100)** build ok, 9B Q8_0
greedy `aa6691ba9089`, FA/MUL_MAT/width-probe/mtmd results recorded on the tree.  Evidence recorded on
`d8ac284a5375f88b22a22c1f204be676ae65723c` for coherence, gate-prefill-logits, test-backend-ops,
test-logits-width-probe, qwen4exp-mtp-arm, test-mtmd-model, test-mtmd-impl, test-chat, test-tokenizer,
check-gen-docs, check-gpu-faults and cross-arch-fingon.

## 261220.009 (wip) -- HOP-8 carried (15 commits: server unified-KV preempt, sparse-tile mask, create_memory move, HIP compression revert); check re-cut not needed; ladder green

**What changed.** Carried `e3f4539a8..58a8fd55d` (15 commits, #91–#105) with `tools/hop.sh` onto `73de6c810`;
carry tip `f656d5b91`, tree `27ad375e283e2514f3d881f266f7fdad0b88a850`.  Conflicts: `a537382b2` server preempt
(`server-context.cpp`, `server-slot-sched.cpp`) and `b8cf501a3` create_memory (`llama-model.cpp` only; 30 model
files auto-merged); also wrapped upstream sparse-tile dispatch in the delivery compile-time GCN gate and removed
the reverted HIP compression block.  **D406/T-104 union:** kept delivery KV admission first, added upstream
paused check after it; kept `n_slot_release`, `pop_deferred_tasks` (upstream semantics) and delivery prefill
fairness/duty; included paused-recompute tokens in `share_prompt_budget` and capped the PREEMPTED branch by
`prompt_budget`/`n_batch_fill` (fixes a deadlock where a zero fair-share never reached the paused branch);
gated upstream preemption on `kv_admit && kv_full_stop` so the delivery kill-switch arms `over0`/`full0` still
reproduce the pre-amendment HTTP 500 paths.  `gate-kv-admit.sh` **PASS** (all arms) and `--self-test` **PASS**
(23 failing checks); `gate-cache-ram`, `gate-prefill-fairness`, `gate-prefill-duty`, `gate-server-text-reuse`
(20/20), `gate-prefill-progress` PASS; `test-server-component` **83/587**; `gate-park-idle-slots` A–D +
compaction PASS, E==E1 pre-existing failure (REPORTED).  **T-102 create_memory move:** re-homed delivery hooks:
`rs_replay` on `llama_memory_hybrid_iswa`, `kv_pool`/`kv_pool_cells` on `hybrid_idx`/`hybrid`, MTP draft KV
window (`llama_spec_draft_kv_cells`, `mtp_ring`) into `create_memory_attn`, and a `llama_model_qwen4exp::create_memory`
override (hybrid-idx when `LLAMA_MTP_SPARSE` + indexer present, else `create_memory_attn`, else base) + models.h
decl; T-74 missing lines all re-homed; qwen4exp MTP arm reads `21760620d4ab`.  **#101 sparse-tile FA:** kept
D109/INVARIANTS r401 delivery rule that the sparse tile arm is GCN-only/by-construction inert on RDNA (kept
`#ifndef GCN` body guard, `#if GGML_USE_HIP && GCN` dispatch and `..._tile_shall_use_sparse` compile gate);
carried upstream's shared mask-compaction kernel, combine-results tuning and MMA sparse changes; upstream's
tile dispatch heuristic wrapped in the same GCN gate.  **D407 OPEN** records whether to measure/adopt upstream's
new RDNA3/4/CDNA sparse-tile path.  **#104** kept delivery per-arch block in `ggml/src/ggml-hip/CMakeLists.txt`
and removed the `GGML_HIP_OFFLOAD_COMPRESS` block (#82 and #104 both carried in order, T-114); `ggml/CMakeLists.txt`
option auto-removed.  #94 moe-cache auto-merged upstream's init reorder, delivery's two `llama-moe-cache.cpp` edits
intact (D402).  Check re-cut assessed: no structural stop / no delivery block file lost, so carry-only (set stays
at HOP-7 `9bde9cdfe`, final re-cut still HOP-12).

**Verification on tree `27ad375e`.** `preserve.py` **PASS** (0 LOST/0 RENAMED; 7733 FA instances, 1195 files, 19
options, 204 defines, 619 env vars); `~/bin/build-llama-rocm` `all` **ok**; coherence 4B Q8_0 3-GPU tensor
`1c5d32ac537d` == HOP-0…7; `gate-prefill-logits.sh` **PASS** `0.000000 / 100.000 %`; `FLASH_ATTN_EXT`
**7992/7992** x3 devices; qwen4exp MTP target text `21760620d4ab`; `test-server-component` 83/587;
`check-gen-docs.sh` PASS (new `--kv-unified-preempt` option included); `test-arg-parser` OK; `test-chat` PASS;
`check-offline-tests.sh` PASS (4 environment-exempt; set unchanged at `e3f4539a8`); `gate-moe-cache-cli` A–E PASS
(F SKIP, no pre-fix binary); `check-gpu-faults.sh` clean.  Cross-arch fingon: build ok, FA **7936/7936**, 9B Q8_0
`aa6691ba9089`, `test-server-component` 83/587.  Evidence recorded on
`27ad375e283e2514f3d881f266f7fdad0b88a850` for coherence, gate-prefill-logits, test-backend-ops,
qwen4exp-mtp-arm, gate-kv-admit, test-server-component, gate-cache-ram, gate-prefill-fairness, gate-prefill-duty,
gate-server-text-reuse, gate-prefill-progress, check-gen-docs, test-arg-parser, check-gpu-faults,
gate-moe-cache-cli, gate-park-idle-slots (REPORTED) and cross-arch-fingon.

## 261220.008 (wip) -- HOP-7 (7 commits incl test-backend-ops split, compute-buffer union, upstream CUDA TQ) + REQUIRED re-cut at base e3f4539a8; ladder green

**What changed.** Carried `3fc1b0741..e3f4539a8` (7 commits, #84–#90) with `tools/hop.sh`: `ef5421c58` split
`tests/test-backend-ops.cpp` into `tests/test-backend-ops/{attention,conv,fusion,gemm,recurrent,other,common,main,example}.cpp`
(modify/delete), `87a9305f0` jinja dictsort, `c000059b9` llama do not share compute buffers with split mode
tensor, `775593b4b` cuda add TQ1_0/TQ2_0 support, `baee2e4c9` ui, `630552ef9` test_share_prompt without op
offload, `e3f4539a8` metal MUL_MAT_ID rows.  Carry tip `73de6c810`, tree `7dc8e8b3`.  `origin/master` re-checked
per T-42: still `18e1bd7e5`.  Resolutions: (D404) took upstream's split tree and deleted the old file; ported all
1598 delivery added test/hook lines (harness hooks in `common.cpp`; `ggml-ext/hc/qsa.h` includes in `common.h`;
HC/indexer/QSA structs and cases into `fusion.cpp`/`other.cpp`/`attention.cpp`; block 0004's 15 q8_0/q4_0 K/V FA
cases into `attention.cpp`; block 0006's 24 MMB cases into `gemm.cpp`/`fusion.cpp`; added `GGML_OP_FLASH_ATTN_QSA`
to the attention group, group overrides, `GGML_OP_COUNT==110`); `--check-groups` 39468 OK.  (D401/T-101) kept
delivery block 0009 `tq.cu`/`tq.cuh`/`GGML_CUDA_TQ`/supports_op routing and contributor authorship; unioned
upstream CUDA TQ arithmetic (convert/dequantize/vecdotq/mmq/mmq-load-tiles/configs/quantize-types/mmvq-vecdot) and
adapted conflicts to the delivery 4-arg mmq util funcs / moved mmvq selectors / moved quantize ds-layout helper;
removed duplicate TQ cases in convert/getrows in favour of delivery paths; added float2 dequant wrappers in
convert.cu.  No retirement: upstream's TQ MMQ is disabled on AMD by its own `!GGML_CUDA_CC_IS_AMD` guard and its
MUL_MAT TQ arm is shadowed by delivery supports_op, so delivery TQ remains default; `gate-tq.sh` 18/18 PASS.
(T-106) unioned `c000059b9` tensor-split decline in `sched_shared_parent` beside delivery Meta decline +
`LLAMA_SHARE_COMPUTE_BUFFERS=0` in `sched_shareable`; `gate-meta-slot.sh` PASS and graphs-reused census PASS
(`graphs reused=3`, Meta-decline line fired).  T-3/T-74: delivery-line missing count 0 on convert/getrows/mmq.cuh/
quantize-types/quantize.cu; only pre-existing hop re-expressions remain; all 1598 test lines survive (46
de-indented).

**Re-cut at `e3f4539a8` (REQUIRED, PROCEDURE §6).**  Rebuilt 21-block chain on pristine `e3f4539a8` by mapping the
r578 line ownership onto the carry tree (old-chain blame/deletion simulation; test-split lines re-homed to group
files; `common/arg.cpp` re-attributed with git Myers diff and old block-0000 fragments re-homed to 0017;
`quantize.cu` deletions to 0007), then `recut-chain.py` with 4 R2(c) symbol deferrals.  `rebase-261220/set` tip
`9bde9cdfe`, tree `7dc8e8b3` == carry tree.  `make-patches.sh`/`make-release.sh` regenerated patches,
`rdna-boosts-all.patch`, `release.json` (base `e3f4539a8`, base_tree `521a92bf`, derived tip `9bde9cdfe`, tree
`7dc8e8b3`, 20 official + 1 temporary = 21 default, 0 optional, release string inherited
`v20-c4b6890f8-r578`).  `validate-set.sh` **PASS** (strict 21/21 fresh tarball, tree match, closure strict 0,
syntax 72 <= 76, credit 0 debt, rung 0 unexplained; 9 FILE-SET decision rows + 2 closure allow rows added;
`scripts/check-hub-header-churn.py` made per-side-base aware for re-bases, then PASS); `check-credit.sh` PASS;
`check-gen-docs.sh` PASS (docs already match, no regen needed); `check-offline-tests.sh` **PASS** (4
environment-exempt tests).

**Verification on tree `7dc8e8b3`.** `preserve.py` PASS (7733 FA instances, 1195 files, 19 options, 204 defines,
619 env vars; 24 pre-existing dead tile instances); build `all` ok; coherence `1c5d32ac537d` == HOP-0..6;
`gate-prefill-logits.sh` PASS `0.000000 / 100.000 %`; `test-backend-ops` FA **7992/7992** x3, MUL_MAT
**3116/3116** x3, MUL_MAT_ID **1764/1764** x3, `--check-groups` 39468; `gate-tq.sh` **PASS 18/18**;
`gate-meta-slot.sh` **PASS** (`50ef4385ff0b`, role `a3165603391a`); graphs-reused census PASS; `check-gpu-faults.sh`
clean; **cross-arch fingon** gfx1100 build rc0, check-groups 39468, FA **7936/7936**, MUL_MAT **3116/3116**, 9B Q8_0
greedy `aa6691ba9089`.  Evidence recorded on tree `7dc8e8b3` for coherence, gate-prefill-logits, test-backend-ops,
gate-tq, gate-meta-slot, graph-reuse-census, check-offline-tests, check-gen-docs, check-gpu-faults,
cross-arch-fingon.  D401 recorded: no retirement; upstream TQ arm inert on AMD; delivery TQ gate green.
`~/llama.cpp` clean on carry `73de6c810`; `rdna-boosts` untouched at `fe15904dd`.

## 261220.007 (wip) -- HOP-6 carried (8 commits), ladder green incl gate-embeddings + qwen4exp MTP arm + gfx1100; no re-cut

**What changed.** Carried HOP-6 `611fd6b58..3fc1b0741` (8 commits, #76-#83) with `tools/hop.sh`: llama NextN
hidden-state width separated from `n_embd_out` (`77ea610b2`, 15 files, D405/T-103), vocab ugm byte fallback
(`518320e0f`), exaone-moe `clean_spaces` false (`9f7ebbcb9`), common arg.cpp compile-time split (`28c8a81a9`,
T-113), ggml-hip device-code compression default ON (`42d85ab2d`, T-114; revert `5079a9723` kept for HOP-8), plus
two ui commits and ci backend-ops workers.  Carry tip `b1adb77fc`, tree `bd295c793`.  `origin/master` re-checked:
still `18e1bd7e5` (T-42).  Conflicts resolved as union with delivery mechanism preserved: `77ea610b2` keeps every
delivery `n_embd_out_impl` assignment AND adds upstream `n_embd_nextn_impl` in `qwen4exp.cpp`/`deepseek4.cpp`
(both `hc_mult*n_embd`) and `deepseek41.cpp` (`out_impl=n_embd`, `nextn_impl=0`), so `n_embd_nextn()` is the wide
nextn width while `n_embd_out()` stays wide and `gate-embeddings.sh` non-vacuity holds; `speculative.cpp` keeps
`LLAMA_MTP_VOCAB_FALLBACK` and switches width reads to `llama_model_n_embd_nextn`; `llama-context.cpp` keeps the
delivery device h_nextn branch/`nextn_unneeded` bookkeeping, switches its row width to `n_embd_nextn`, and
`output_reserve` keeps `n_embd_out` + adds `n_embd_nextn` (unused upstream local `n_embd` not kept); `qwen4exp`
MTP head keeps delivery `hc_dim`/`n_embd_out` assert + adds `n_embd_nextn` assert and uses `n_embd_nextn` for
input h.  `28c8a81a9` arg.cpp keeps delivery `common_params_moe_cache_total`/`_cpu_share` helpers before upstream
`optnone`/`O0` attribute block; every delivery option/help/handler retained.  `42d85ab2d` ggml-hip CMake keeps
delivery per-arch variant block then upstream `GGML_HIP_OFFLOAD_COMPRESS` `--offload-compress`.  Vocab commits
auto-merged additively.  T-3/T-74: all delivery lines accounted (pre-existing residues + one spacing-only
`qwen4exp.cpp` assert re-expression; 0 missing on new files); no delivery arm/knob/kernel/instance/block lost;
MoE cache separate/dormant (D402), qwen4exp delivery graph intact (D403).

**Verification on tree `bd295c793`.** `preserve.py` **PASS** (0 LOST/0 RENAMED; 7733 FA instances, 1195 files,
19 options, 204 defines, 619 env vars; 24 pre-existing dead tile instances); `~/bin/build-llama-rocm` (`all`)
**ok**; coherence `1c5d32ac537d` == HOP-0..5; `gate-prefill-logits.sh` **PASS** `0.000000 / 100.000 %`;
`test-backend-ops` FA **7992/7992** on each of 3 gfx1201 devices; `gate-embeddings.sh` **PASS** 4/4 with
`EMBD_MODEL` set to the local Qwen4-35B-A3B Q4_K_M split (`n_embd=2048`, `n_embd_out=8192`, arms 1-3 width 2048,
control 4B 2560) -- D405 correctness verified; Qwen4-35B-A3B Q4_K_M 3-GPU `-sm tensor` MTP/NextN arm (seed42,
16 tok, `ROCBLAS_USE_HIPBLASLT=0` + `MOE_EXPERT_HEATMAP=load`): no-MTP `21760620d4ab` == `-md
mtp-Qwen4-35B-A3B-Q4_0.gguf --spec-type draft-mtp` `21760620d4ab` (87.1 -> 112.9 t/s); `test-arg-parser` OK;
`test-chat` All tests passed; `test-llama-archs` (qwen4exp/deepseek4/glm5-next/exaone/exaone4/exaone-moe) **32/32
OK** plus `deepseek41` **4/4** separately (combined run OOMs on GPU after deepseek4 Host-expert test, pre-existing
test-order accumulation); **cross-arch gfx1100 (fingon, ROCm 10.2.0)**: build ok with `--offload-compress`, 9B Q8_0
greedy `aa6691ba9089` == prior, FA **7936/7936**, arg-parser/chat OK; `check-gpu-faults.sh` clean (kernel journal +
all local/remote logs).  Evidence recorded on `bd295c793` for coherence, gate-prefill-logits, test-backend-ops,
gate-embeddings, qwen4exp-mtp-arm, test-arg-parser, test-chat, test-llama-archs, check-gpu-faults,
cross-arch-fingon.  Owed at re-cut: regenerate generated docs + `check-gen-docs.sh`; `check-offline-tests.sh`.

**Records:** `wip/upstream-rebase-261220/LEDGER.md` (HOP-6 row + section), `HANDOFF.md` (next action HOP-7,
`3fc1b0741..e3f4539a8`, REQUIRED re-cut), `DECISIONS.md` (D405 verification recorded),
`wip/CAMPAIGNS.md`.  Nothing in `patches/`, `release.json`, a block, a gate, a knob or a release moved;
`~/llama.cpp` clean, `rdna-boosts` untouched at `fe15904dd`.

## 261220.006 (wip) -- HOP-5 carried (15 commits), ladder green incl NemoChonk model/MTP + gfx1100; no re-cut

**What changed.** Carried HOP-5 `f6caa9ecb..611fd6b58` (15 commits, #61-#75) with `tools/hop.sh`: Mistral
NemoChonk Nano+Flash (`80ca635e1`, 10 shared files), server shared-prefix prompt across slots (`7de71dc21`, 9
shared, D406/T-105), app `llama serve` service mode (`bc90d5510`), qwen4exp PLE overlapping-head validation
(`858a5fe92`, D403 additive), NemoChonk built-in MTP (`3ea58b123`), small-k MMVQ split gate/up reads
(`8142a9c76`, r419/§118), plus sycl/opencl/hexagon/vulkan/hrx.  Carry tip `f1b8150a7`, tree `235498e35`.
Conflicts resolved as union with delivery mechanism preserved: `80ca635e1` `llama-context.cpp` kept the
value-gated `LLAMA_KV_ROWS_DISABLE=0` opt-in default-off (r359) ANDed with upstream's new supported-shape
predicate (unified cache except NemoChonk, or single-stream k-pool); `7de71dc21` `server-slot-sched.h` unioned
delivery `admit` with upstream donor fields, `server-context.cpp` kept delivery `kv_admit_cells`/`kv_admit_ok`
+ lazy parking/save-clear/full-stop precedence beside upstream donor/find/start_waiting_slots (one missing
brace fixed in the pick commit), and the batching loop keeps upstream's slot_batched check + delivery comment,
prompt-budget gate and existing check; `8142a9c76` `mmvq.cu` kept the delivery flattened item loop and
cross-warp shared arrays, adopting `has_fusion && !small_k`, upstream's separate small_k gate loop and the GB10
prefetch block.  T-3/T-74: all delivery `+` lines survive (re-expressions/known residues: common/common
alignment, fattn HOP-4 template/comment, T-115 tile deletions, mmid cast, mmvq pre-existing + one
`&& !small_k` re-expression, llama-context 2 resolution lines, tests/CMake indentation, server-context donor
comment).  Upstream MoE cache separate/dormant (D402), qwen4exp delivery graph intact (D403), generated docs
owed at re-cut.

**Verification on tree `235498e35`.** `preserve.py` **PASS** (0 LOST/0 RENAMED; 7733 FA instances, 1195 files,
19 options, 204 defines, 619 env vars; 24 pre-existing dead tile instances); `~/bin/build-llama-rocm` (`all`)
**ok**; coherence `1c5d32ac537d` == HOP-0..4; `gate-prefill-logits.sh` **PASS** `0.000000 / 100.000 %`;
`test-backend-ops` FA **7992/7992** x3 devices, MUL_MAT full **3116/3116**, MUL_MAT_FUSION **1982/1982**
(+6 new small-k gate cases), targeted MUL_MAT q8_0/q4_0/q4_K/q6_K all PASS; `test-logits-width-probe RS=0`
**PASS** P=256/508 maxdiff 0; `gate-gdn-epi.sh` **PASS** with `GPU_MERGED=0,1,2` + `ROCBLAS_USE_HIPBLASLT=0`;
`gate-kv-admit.sh` **PASS** (all arms) and `--self-test` **PASS** (23 failing checks); `gate-server-text-reuse`
**PASS** 20/20; `gate-cache-ram.sh` **PASS**; `gate-prefill-fairness.sh`/`gate-prefill-duty.sh`/
`gate-prefill-progress.sh` **PASS** (text identical, bounds within limits); `test-server-component` **79
tests/582 assertions**; `test-kv-cache` PASS; `test-arg-parser` OK; `test-llama-archs` (nemochonk/qwen4exp/
qwen35moe) **15/15**; `test-mtmd-model` **98 OK**; `test-mtmd-impl` **31/904**; NemoChonk Nano Q8_K_XL
3-GPU `-sm layer` load+decode `48a3f7167b7e`, and `-md mtp-... --spec-type draft-mtp` same target text
(`48a3f7167b7e`); **cross-arch gfx1100 (fingon, ROCm 10.2.0)**: build ok, FA **7936/7936**, MUL_MAT q8_0 **133/133**, MUL_MAT_FUSION **1982/1982**, 9B Q8_0 greedy `aa6691ba9089` == gfx1201, width probe 9B P=256/508 PASS worst 0; `check-gpu-faults.sh` clean.  Evidence
recorded on `235498e35` for coherence, gate-prefill-logits, test-backend-ops, test-logits-width-probe,
gate-gdn-epi, gate-kv-admit, gate-server-text-reuse, gate-cache-ram, gate-prefill-fairness, gate-prefill-duty,
gate-prefill-progress, test-server-component, test-kv-cache, test-arg-parser, test-llama-archs,
test-mtmd-model, test-mtmd-impl, nemochonk-model, check-gpu-faults, cross-arch-fingon, and
`gate-park-idle-slots` REPORTED.  **Finding reported:** `gate-park-idle-slots.sh` with
`ROCBLAS_USE_HIPBLASLT=0` passes A-D park==lazyoff and compaction, but its E==E1 concurrent guard fails on
this box; identical failure reproduces on HOP-4 `89ada0370` and baseline r578 `fe15904dd` (pre-existing
environment/gate issue, not a HOP-5 regression).  Owed at re-cut: generated docs + `check-gen-docs.sh`,
`check-offline-tests.sh`.

**Records:** `wip/upstream-rebase-261220/LEDGER.md` (HOP-5 row + section), `HANDOFF.md` (next action HOP-6,
`611fd6b58..3fc1b0741`), `wip/CAMPAIGNS.md`.  Nothing in `patches/`, `release.json`, a block, a gate, a knob or a
release moved; `~/llama.cpp` clean, `rdna-boosts` untouched at `fe15904dd`.

## 261220.005 (wip) -- HOP-4 carried (15 commits), ladder green incl gfx1100; no re-cut

**What changed.** Carried HOP-4 `be2804a4b..f6caa9ecb` (15 commits, #46-#60) with `tools/hop.sh` (no skips):
compiler warnings (`34100709e`, 14 shared), Aion Instruct (`77aef257b`), `--moe-cache-fit` (`0c93da0d7`, 18
shared, D402), FA indexed-bias MMA f16 (`7b6f97fc5`, 4 shared), qwen35moe merged qkv_gate/ssm_beta_alpha
(`1c22f13f1`), mtmd BF16 pixtral (`e1c548b6b`), EXAONE4 sliding window (`f6caa9ecb`), plus ci/jinja/httplib/
convert/server/autoparser/codeowners.  Carry tip `89ada0370`, tree `9b751988a`.  Conflicts resolved as union
with delivery mechanism preserved: `34100709e` (fattn-mma-f16 kept delivery band/derived-mask paths +
`add_bias` + `bias_indexed`; mmid `int()` cast in the delivery's moved helper; mmvq `uint32_t(i)` in the
delivery fusion block; ggml-hip CMake kept variants + `device-pass.h` include); `0c93da0d7` (D402: upstream
`common_moe_cache_fit` appended beside delivery `common_draft_reserve_derive`, struct/initializer union
`shares_compute`+`reserve_bytes`, delivery Meta decline moved into new `sched_shareable()`, `--moe-cache-cpu-share`
keeps delivery accept+ignore warning and sets upstream `moe_cache_fit_keep.cpu_share`, docs README union rows);
`7b6f97fc5` (18 conflicts in `fattn-mma-f16.cuh` + 2 in `fattn.cu`: threaded `bias_indexed`/`bias` through the
delivery iter/process_tile/kernel and all band/derived/stream-k call sites, split `case_impl` + indexed-bias
wrapper; `use_gqa_opt` gains `!bias_indexed`; indexed-bias chooser keeps delivery rows refusal + VEC rule and
adds upstream Turing+/Volta MMA, TILE on AMD).  Delivery's two `llama-moe-cache.cpp` edits intact; upstream
engine dormant.  T-3/T-74: every delivery `+` line accounted (template/arg lines re-expressed with bias,
comment/alignment changes, pre-existing HOP-1/T-115 residues); 1c22f13f1 qwen35moe auto-merged additive
merged-tensor branch (local GGUFs are separate-tensor format).

**Verification on tree `9b751988a`.** `preserve.py` **PASS** (0 LOST/RENAMED; 7733 FA instances, 1195 files,
19 options, 204 defines, 619 env vars); `~/bin/build-llama-rocm` (`all`) **ok**; coherence `1c5d32ac537d` ==
HOP-0..3; `gate-prefill-logits.sh` **PASS** `0.000000 / 100.000 %`; `test-backend-ops` FA **7992/7992** x3
devices (+10 indexed-bias cases), MUL_MAT_ID **1728/1728** x3, MUL_MAT q8_0 **133/133**; `gate-gdn-epi.sh`
**PASS** with `GPU_MERGED=0,1,2` (merged Qwen4 Q8_0 ~38 GB OOMs on the default single-card pin);
`test-fusion-gate-beta-multiseq` **77/77**; `test-mtmd-model` **98 OK**; `test-arg-parser` OK;
`test-llama-archs` (aion/exaone4/maion-coder/qwen35moe) **16 OK**; `gate-moe-cache-cli.sh` arms A-E PASS
(F SKIP: no prefix-r506 binary, recorded REPORTED); **cross-arch gfx1100 (fingon, ROCm 10.2.0)** build ok,
FA **7936/7936**, MUL_MAT q8_0 **133/133**, 9B Q8_0 greedy `aa6691ba9089` == gfx1201; `check-gpu-faults.sh`
clean.  Evidence recorded on `9b751988a` for coherence, gate-prefill-logits, test-backend-ops, gate-gdn-epi,
test-mtmd-model, test-arg-parser, test-fusion-gate-beta-multiseq, test-llama-archs, check-gpu-faults,
cross-arch-fingon, gate-moe-cache-cli (REPORTED).  Owed at re-cut: regenerate generated docs +
`check-gen-docs.sh`, `check-offline-tests.sh` (`--dkl-probe`/`--probe-chunks`/`--moe-cache-fit`).

**Records:** `wip/upstream-rebase-261220/LEDGER.md` (HOP-4 row + section), `HANDOFF.md` (next action HOP-5,
`f6caa9ecb..611fd6b58`), `wip/CAMPAIGNS.md`.  Nothing in `patches/`, `release.json`, a block, a gate, a knob or a
release moved; `~/llama.cpp` clean, `rdna-boosts` untouched at `fe15904dd`.

## 261220.004 (wip) -- HOP-3 carried (14 commits + 1 skipped), ladder green including gfx1100 cross-arch; no re-cut

**What changed.** Carried HOP-3 `b8d32bd4f..be2804a4b` (15 commits, #31-#45): 14 cherry-picked, `2d69dd657`
skipped because it is already on carry as HOP-1's tip fixup `c56c10187` (T-115). Carry tip `b6c751907`, tree
`967ae6c45e0655f4a0c9cbe353798a1e4eb31e01`.  Conflicts resolved as union with delivery mechanism preserved:
`77a37b367` `llama-model.cpp` (kept delivery `check_host_expert_split_shares()`, appended upstream
`llama_quant_get_tensors()`); `0c4e8c850` `llama-context.cpp` (kept upstream `sizes_prev` buffer-growth check +
delivery `graph_reserve(..., split_only, nullptr, kq_mask_packed_reachable())` call) and
`llama-memory-hybrid-idx.h` (kept delivery derived-cache block + appended upstream `kpool_shared_update`/
`kpool_shared`/`kpool_stale`).  T-3/T-74: all 17 shared files this hop touched had 0 delivery lines missing;
multiset `DIFFERS` only pre-existing files (`fattn.cu` 0 missing, `fattn-tile.cu` 2 = the intentionally deleted
quant predicate lines per T-115, `mmvq.cu` 10 HOP-1 re-expressed lines, `tests/CMakeLists.txt` 0).

**Verification on tree `967ae6c45`.** `preserve.py` **PASS** (0 LOST/0 RENAMED; 7733 FA instances, 1195 files,
19 options, 204 defines, 619 env vars); `~/bin/build-llama-rocm` (`all`) **ok**; coherence `1c5d32ac537d` ==
HOP-0/1/2; `gate-prefill-logits.sh` **PASS** `0.000000 / 100.000 %`; `test-backend-ops` FA **7982/7982** x3
devices, ARGMAX+CROSS_ENTROPY_LOSS **4/4**, MUL_MAT q8_0 **133/133**; `gate-lora-fusion.sh` **PASS** with
`ROCBLAS_USE_HIPBLASLT=0` (T-23: the unpinned run hit the per-start hipBLASLt lottery, arm A passed and trace
matched unfused); `gate-kv-residency.sh` **PASS** with `SELFTEST_HOLD_VACUOUS_ARCHS="gfx1151 gfx1201"` (the
documented r518 gfx1201/ROCm 10.2 quarantine-control fact; every window/pool/two-request/multi-device arm passed
on the first run); `test-logits-width-probe RS=0` **PASS** (maxdiff 0); `test-quantize-target` **PASS** (32
tests/228 assertions); `test-mtmd-model` **98 OK / 0 FAIL**; **cross-arch gfx1100 (fingon, ROCm 10.2.0)**
MUL_MAT q8_0 **133/133** (the `#if defined(RDNA3)` MMQ change is active there), width probe PASS, 9B Q8_0 greedy
`aa6691ba9089` == gfx1201; `check-gpu-faults.sh` clean.  Evidence recorded on `967ae6c45` for `coherence`,
`gate-prefill-logits`, `test-backend-ops`, `gate-lora-fusion`, `gate-kv-residency`, `test-logits-width-probe`,
`test-quantize-target`, `check-gpu-faults`, `cross-arch-fingon`.

**Records:** `wip/upstream-rebase-261220/LEDGER.md` (HOP-3 row + section), `HANDOFF.md` (next action HOP-4,
`be2804a4b..f6caa9ecb`), `wip/CAMPAIGNS.md`.  Nothing in `patches/`, `release.json`, a block, a gate, a knob or a
release moved; `~/llama.cpp` clean, `rdna-boosts` untouched at `fe15904dd`.

## 261220.003 (wip) -- HOP-2 carried (15 commits), ladder green; no conflicts, no re-cut

**What changed.** Carried HOP-2 `4e3b93a46..b8d32bd4f` (15 commits, #16-#30) onto `rebase-261220/carry` with
`tools/hop.sh`: all 15 cherry-picked cleanly (no manual conflict resolutions). Carry tip `657795dd6`, tree
`e0de758ac81b422f5186a23d9221d182b493ca02`. Re-checked `origin/master` per T-42: still `18e1bd7e5`.
The hop's shared-file hunks were read and are upstream-only capability on top of preserved delivery lines:
`e9be3d8f6`/`15f00d216` mtmd realloc fixes (`mtmd-model.cpp/.h` + model files), `afaa31378` ggml-cpu skip
non-compute nodes in `ggml_graph_plan`, `f48d38cc2` ggml-alloc zero-size free blocks (`test-alloc` case added),
`4fd791031` Gate/Up/Swiglu fusion **only in `src/llama-moe-cache.cpp`** (+6 lines, `ggml_build_forward_order`
for gate/up views; upstream host MoE-cache engine stays separate/dormant per D402, delivery fusion dispatcher
untouched), plus opencl/sycl/metal/server/ui commits. T-3 multiset check: 0 delivery lines missing on all 9
shared files HOP-2 touched; the only `DIFFERS` files are the known HOP-1 residues (`mmvq.cu` re-expressed
signature/launch lines, `tests/CMakeLists.txt` with 0 missing).

**Verification on tree `e0de758ac`.** `preserve.py --before 4e3b93a46 c56c10187 --after b8d32bd4f HEAD` **PASS**
(all categories LOST 0/RENAMED 0; 24 pre-existing unreachable tile instances noted); `~/bin/build-llama-rocm`
(`all`) **ok**; coherence `1c5d32ac537d` == HOP-1/HOP-0; `scripts/gate-prefill-logits.sh` **PASS** `0.000000 /
100.000 %` against the existing base (not re-recorded); `test-backend-ops -o FLASH_ATTN_EXT` **7982/7982** on
each of 3 devices, 4/4 backends; `scripts/gate-glu-inplace.sh` **PASS** (test-alloc 41 cases + non-vacuity,
compute buffer 431.40 vs 581.00 MiB = 149.60 MiB saving, dense/MoE text identical ON vs OFF); `test-mtmd-model`
**98 OK / 0 FAIL** (4 TODO, 1 not covered); `check-gpu-faults.sh` clean (kernel journal + all hop-2 logs);
evidence recorded via `scripts/gate-evidence.sh record` on tree `e0de758ac` for `coherence`,
`gate-prefill-logits`, `test-backend-ops`, `gate-glu-inplace`, `check-gpu-faults`.

**Records:** `wip/upstream-rebase-261220/LEDGER.md` (HOP-2 row + section), `HANDOFF.md` (next action HOP-3,
`b8d32bd4f..be2804a4b`), `wip/CAMPAIGNS.md`.  Nothing in `patches/`, `release.json`, a block, a gate, a knob or
a release moved; `~/llama.cpp` clean, `rdna-boosts` untouched at `fe15904dd`.

## 261220.002 (wip) -- HOP-1 carried (15 commits + FA fixup), ladder green; D401/D405 rulings recorded

**What changed.** Recorded the maintainer's rulings (2026-12-20) in `wip/upstream-rebase-261220/DECISIONS.md`:
**D401** — measure the delivery and upstream TQ1_0/TQ2_0 paths; if upstream is at least as performant, retire
the delivery version (measurement reported; owed at HOP-7); **D405** — keep both the NextN hidden-width and
delivery `n_embd_out_impl` capabilities and verify no correctness issues (`gate-embeddings.sh` + MTP/NextN arm;
owed at HOP-6).  Corrected the campaign README title to name the exact release `v20-c4b6890f8-r578` (verified
against `release.json` on `main` and the campaign branch; nothing in the campaign referenced r545).

**HOP-0 baseline verified (gfx1201/ROCm 10.2).** `~/bin/build-llama-rocm` ok at `fe15904dd`; coherence
`1c5d32ac537d` (4B Q8_0, 3-GPU tensor, seed 42, temp 0); `preserve.py` baseline PASS (7733 FA instances, 1195
added files, 19 CLI options, 204 defines, 619 env vars; 24 pre-existing unreachable tile instances noted);
prefill-logit base recorded from the known-good build (base PPL 5.9322; self compare 0.000000/100.000 %).

**HOP-1 carried `c4b6890f8..4e3b93a46` (15 commits, #1-#15) + tip fixup `c56c10187` (`2d69dd657`).** Carry tip
`c56c10187`, tree `59750de941efbd3f97d9825acb74bb2a6c8f824c`.  Conflicts/resolutions: `f3b8dfce8`
`tests/CMakeLists.txt` — kept upstream's move of `test-backend-tensor` into the `NOT LLAMA_USE_SYSTEM_GGML`
block and moved delivery's `test-backend-meta-plan` there too (both include `ggml-backend-impl.h`);
`4e3b93a46` `mmvq.cu` — applied upstream's `nrows_dst` store-bound fix adapted to the delivery's float-dst /
ksplit / row-concat / rows-per-block architecture (dense call `nrows_dst=ne0`, op call `row_diff`; `mmvq-moe.cu`
untouched); `83b768e2d` added a quantized FA matrix test whose `hsk=576,hsv=512` separate-V case failed
(`ERR ~1.9`) until upstream's own fix `2d69dd657` (HOP-3), so that upstream fix was carried forward as a tip
fixup (T-115; `fattn.cu` gained the `K->ne[0]==576 && !V_is_K_view` tile/none early return, `fattn-tile.cu`
kept the delivery deletion of the two quant predicates; HOP-3 will skip it as already carried).
Verification on `59750de94`: `preserve.py` PASS; build ok; coherence `1c5d32ac537d` == HOP-0;
`gate-prefill-logits.sh` 0.000000 / 100.000 %; `test-backend-ops -o FLASH_ATTN_EXT` 7982/7982 on each of 3
devices; `-o MUL_MAT_ID` 1701/1701; `check-gpu-faults.sh` clean; evidence recorded on the tree.  Nothing in
`patches/`, `release.json`, a block, a gate, a knob or a release moved.

**Records:** `wip/upstream-rebase-261220/LEDGER.md` (HOP-0 + HOP-1), `HANDOFF.md`, `DECISIONS.md`, `TRAPS.md`
(T-115), `README.md`; `wip/CAMPAIGNS.md`.

## 261220.001 (wip) -- `upstream-rebase-261220/` campaign opened: scoped the 165-commit delta to 12 hops; no deliveries changed

**What changed.** Opened the new `wip/upstream-rebase-261220/` campaign for the re-base of the r578 delivery
(21-block set, base `c4b6890f8`, tip `fe15904dd`, tree `a3a3593e`) onto the 2026-12-20 upstream snapshot
`18e1bd7e5` (`origin/master` in `~/llama.cpp`, 165 commits, 688 files, +59 594 / -28 654).  Scope measured
with `tools/scope.py`: 1 480 delivery-touched files, **108 shared with upstream**, **99 colliding commits**,
**30 wholesale-merge conflicts** (29 content + 1 modify/delete `tests/test-backend-ops.cpp`).  The campaign
files are `README.md` (charter, reference points, named risks, stop gates), `PROCEDURE.md` (one-hop manual),
`HOP-PLAN.md`/`.tsv` (12 hops: 15/15/15/15/15/8/7/15/15/15/15/15), `CONFLICT-MAP.tsv`, `TRAPS.md`
(carried T-1...T-88 + new T-100...T-114), `DECISIONS.md` (D401-D406), `LEDGER.md`, `HANDOFF.md`, `tools/`
(`hop.sh`, `preserve.py`, `scope.py`) and `work/wholesale-merge-conflicts.txt`.  The named risks recorded:
(a) upstream's host MoE cache stays separate/dormant from the delivery's CUDA slab cache (D402, carried),
(b) `qwen4exp` keeps the delivery graph and upstream additions are measured before adoption (D403, carried),
(c) HOP-7 is a required structural stop (`ef5421c58` deletes/splits `tests/test-backend-ops.cpp`; `775593b4b`
adds upstream CUDA TQ1_0/TQ2_0 beside block `0009`; `c000059b9` compute-buffer sharing), and HOP-12 is the
final re-cut.  Two open questions were raised for the maintainer in `DECISIONS.md`: **D401** (TQ1_0/TQ2_0
union vs block `0009`, asked at HOP-7) and **D405** (NextN hidden-state width vs the delivery's
`n_embd_out_impl`/`gate-embeddings.sh` contract, asked at HOP-6).

**Setup.** In `~/llama.cpp` `origin/master` was fetched to `18e1bd7e5`; local `master` ff'd to `18e1bd7e5`;
`rebase-261220/up` = `18e1bd7e5`; `rebase-261220/carry` = `fe15904dd` (clean); `rdna-boosts` left untouched.
Delivery repo work is on branch `rebase-261220` (`main` kept stable).  The HOP-0 baseline build/coherence/
guard are left owed for the first HOP-1 session (`LEDGER.md` HOP-0, `HANDOFF.md` §1).  Nothing in `patches/`,
`release.json`, a block, a gate, a knob or a release moved.

**Records:** `wip/upstream-rebase-261220/README.md`, `PROCEDURE.md`, `HOP-PLAN.md`, `CONFLICT-MAP.tsv`,
`TRAPS.md`, `DECISIONS.md`, `LEDGER.md`, `HANDOFF.md`; `wip/CAMPAIGNS.md`.

## Archive index — days before today

| day | entries | ids | file |
|---:|---:|---|---|
| 2026-12-19 | 37 | `261219.001-261219.037` | [`WORKLOG-20261219.md`](archive/worklog/WORKLOG-20261219.md) |
| 2026-12-18 | 32 | `261218.001-261218.032` | [`WORKLOG-20261218.md`](archive/worklog/WORKLOG-20261218.md) |
| 2026-12-17 | 26 | `261217.001-261217.028 (26; .010/.024 absent)` | [`WORKLOG-20261217.md`](archive/worklog/WORKLOG-20261217.md) |
| 2026-12-16 | 19 | `261216.001-261216.019` | [`WORKLOG-20261216.md`](archive/worklog/WORKLOG-20261216.md) |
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
