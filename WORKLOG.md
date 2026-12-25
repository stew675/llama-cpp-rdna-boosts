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

## 261224.026 (r628) -- `upstream-rebase-261224` HOP-10 carried: soft_max sweep fusion, host-resident MoE mmap prefetch skip, server embeddings pool span API; all 10 hops done, final re-cut pending approval

**HOP-10 (`2227b5a97..9c6a37dab`, 10 commits; carry tip `e28e73ca6f993679acecdb28617b81765d7a5f30`, tree `f7b4958ebb9bc15328dc0fa6a525715943ec60ee`; no carry fixups).** `6530e17ae` Vulkan large-head scalar attention cap: `tests/test-backend-ops/attention.cpp` unioned (delivery mixed K/V loop kept + upstream Adreno 830 partial-prefill case appended). `e4b54f391` fuse soft_max sweeps: CPU backend only (`ggml-cpu/ggml-cpu.c`, `ggml-cpu/ops.cpp`, plus two T5 f16-mask perf cases in `attention.cpp`); no delivery CUDA FA/attention dispatch or instances touched; KLD `0.000000 / 100.000 %`, `FLASH_ATTN_EXT` 8042/8042 x3, `SOFT_MAX` 241/241 x3. `38eff1303` skip startup mmap prefetch when MoE experts are host-resident (T-211): auto-merged in `src/llama-model.cpp` (`has_host_exps` scan over `ml.ctx_map`, prefetch disabled when a host-buffer `exps.weight` exists); delivery host-resident MoE/`-lme`/`--host-experts` placement and loader mmap/residency path kept; `gate-host-pool.sh` 60/60 PASS (text `83d058e8af9c`), `gate-host-read-transport.sh` 30 passed/0 failed (texts `bcff534f778e`). `aa23e8815` server embeddings pool span API (T-207/D405/D406/D504): auto-merged across `src/llama-ext.h`, `src/llama-graph.h`, `tools/server/server-common.{cpp,h}`, `server-context.cpp`, `server-task.h`; delivery `n_embd_out_impl` row-width contract and server admission/full-stop/parking kept; `gate-embeddings.sh` PASS 4/4 (`EMBD_MODEL` Qwen4-35B-A3B Q8_0, `DEVICES=0,1`), `gate-kv-admit.sh` PASS, `gate-park-idle-slots.sh` PASS, `test-server-component` 83/587/0. Other commits (`47bde17ba` webgpu cpy_tensor, `e859fd9f5` vocab/pre-tokenizer tests, `2dea8bdc5` Vulkan device-local, `2f0d9de96` mtmd pixtral, `8d72c26b8` mtmd phonon, `9c6a37dab` Haiku) auto-merged; `test-unicode` rc 0.

**Guards and ladder (tree `f7b4958eb`).** `preserve.py --before 2227b5a97 7e80773c7 --after 9c6a37dab HEAD` PASS LOST 0 (FA 7742, files 1218, options 23, defines 219, env 672; 24 pre-existing dead tile instances); T-74 16 shared files, 0 new missing delivery '+' lines, all upstream added lines present, no conflict markers; `all` build rc 0; coherence `1c5d32ac537d` == HOP-9; canonical prefill KLD `0.000000 / 100.000 %`; `FLASH_ATTN_EXT` 8042/8042 x3; `MUL_MAT` 3785/3785 x3; `MUL_MAT_ID` 1793/1793 x3; `SOFT_MAX` 241/241 x3; width probe `RS=0` P=256/508 maxdiff 0; `test-backend-sched`/`test-kv-cache`/`test-alloc`/`test-unicode` rc 0; `test-chat`/`test-arg-parser`/`test-server-component` (83/587/0) OK; `test-llama-archs` reaches only the known pre-existing `gemma4` abort; `check-gen-docs.sh` PASS; `check-shlib-symbols.sh` 16/16; windowed `check-gpu-faults.sh --since '2026-12-24 21:30:00'` clean; cross-arch `fingon` gfx1100 (9B `aa6691ba9089`) and `halo` gfx1151 APU (4B `1c5d32ac537d`) build rc 0 and PASS at tree `f7b4958eb`; evidence recorded on tree `f7b4958eb`.

**New findings / follow-ups (`TODO.md` #497-#500, filed on the maintainer's request 2026-12-24).** #497 final re-cut + release `r629` promotion (HOP-10 carry is green; explicit maintainer approval is required before re-cut/merge/tag/push). #498 pre-existing gemma4 prune null-buffer abort in `test-llama-archs` (`llm_graph_input_gemma4_prune::set_input` asserts `full->buffer` is a host buffer; `LLAMA_KQ_MASK_DERIVED=0` makes `-a gemma4` pass 10/10) -- this is the `TODO` #384 / `INVARIANTS.md` r485 item-4 re-entry condition, **not** the known 3-GPU crash; fixing it touches upstream-owned `src/models/gemma4.cpp` (re-base surface) and needs a decision. #499 run `gate-uma-experts.sh` on `halo` (gfx1151 APU); local gfx1201 is discrete so the APU GTT-store gate was not applicable here. #500 run the new server `pool_groups`/`pool_unit` unit test (`tools/server/tests/unit/test_embedding.py`) since `gate-embeddings.sh` validates only the row-width contract. Delivery files changed: none (campaign records only; `~/llama.cpp` left clean on `rebase-261224/carry` at `e28e73ca6`). Next: stop and ask for the final re-cut/release approval.

## 261224.025 (r628) -- `upstream-rebase-261224` HOP-9 carried: FA ncols2 trim union, HGGC backend, GLM-5.4 model family; all 7742 delivery FA instances preserved

**HOP-9 (`8fc662071..2227b5a97`, 14 commits; carry tip `7e80773c7ac44a500f208c9c49c4beb4e4c19f4e`, tree `b2f9ff421fc0b25acd005af45837ca23bf8ad456`; +1 carry fixup `7c67ccd36`).** `3829b077c` FA ncols2 trim (T-210): `fattn.cu` unions delivery GQA16-WMMA/split-aware/RDNA4-GQA-stock rules with upstream `ggml_cuda_flash_attn_ext_mma_f16_ncols2_max` + head-80 ncols2=2 gap remap; `fattn-mma-f16.cuh` keeps the delivery `EXTERN_DECL_FATTN_MMA_F16_HEADS` macro (superset of upstream's trimmed f16-f16 list); `generate_cu_files.py` gates upstream's head-40/72/112/80/96 trims to the upstream-owned f16-f16 pair so the delivery's 48 added typed-pair TUs keep every instance (generator reproduces tree byte-for-byte; preserve.py FA instances 7742 unchanged); `fattn-tile.cuh` auto-merged. `5f8595928` HGGC backend (T-208): only `ggml-cuda/mm.cu` conflicted — upstream's `GGML_USE_HGGC` guards target the `scale_alpha` device-scalar path the delivery's void cuBLAS rewrite removed, so the delivery side kept (net `mm.cu` diff zero); all 16 other HGGC files auto-merged with delivery backend/arch-split wiring intact. `29bf7a1b2` GLM-5.4 (T-208): unioned `src/llama-ext.h` (delivery `llama_model_has_kv_indexer` + upstream `llama_model_n_layer_offload`), `common/fit.cpp` (delivery attendance-pool block kept; `hp_ngl` uses delivery `llama_model_n_layer_weights` with upstream `hp_ngl_skip`), `src/llama-model.cpp` (delivery `dev_input`/placement kept, `resize(hparams.n_layer_all)`, both `n_layer_weights` and `n_layer_offload` APIs; `n_layer_weights()` now excludes `layer_reuse` trailing KV slots so GLM_LOOP places physical weight layers); model rows/graph/quant/tests auto-merged. `1d113fe07` DFlash gather, OpenCL (`f8d1d48fd`, `d5805a310`), UI, Vulkan Xe2 (`0e0a8c2e4`), plamo2 n_rot (`3eb48dc7e`), webgpu in-place split GLU (`7c3a2127f`), chat Muse (`76bce6dbf`), Vulkan FA AMD driver (`2227b5a97`) auto-merged. Carry fixup `7c67ccd36` completes the `mm.cu` conflict-marker removal. Guard `preserve.py` PASS (LOST 0; FA 7742, files 1218, options 23, defines 219, env 672; 24 pre-existing dead tiles); T-74 only 3 accounted re-expressions (`fit.cpp` hp_ngl line, `fattn.cu` ncols2_max line, `llama-model.cpp` n_layer_weights loop bound); `all` build rc 0; coherence `1c5d32ac537d` == HOP-8; canonical prefill KLD `0.000000 / 100.000 %`; `FLASH_ATTN_EXT` 8041/8041 x3; `MUL_MAT` 3785/3785 x3; `MUL_MAT_ID` 1793/1793 x3; width probe `RS=0` P=256/508 maxdiff 0; `test-backend-sched`/`test-kv-cache` PASS; `test-chat`/`test-arg-parser`/`test-server-component` (83/587/0) OK; `test-llama-archs` reaches only the known pre-existing gemma4 abort; `check-gen-docs` PASS; `check-shlib-symbols` 16/16; windowed GPU journal clean; cross-arch fingon gfx1100 (9B `aa6691ba9089`) and halo gfx1151 (4B `1c5d32ac537d`) build rc 0 and PASS at tree `b2f9ff421`; evidence recorded on tree `b2f9ff421`. Delivery files changed: campaign records + carry only. Next: HOP-10 (`2227b5a97..9c6a37dab`, 10 commits: soft_max sweep, host-resident MoE mmap prefetch skip, server embeddings pool span, webgpu cpy_tensor, Vulkan, mtmd, Haiku; final re-cut required after carry and maintainer approval).

## 261224.024 (r628) -- `upstream-rebase-261224` HOP-8 carried: GLU in place union, MoE shared-expert overlap, mtmd embeddings -> `llama_batch_ext`; HOP-2 split-copy naming regression fixed

**HOP-8 (`50f577f42..8fc662071`, 15 commits; carry tip `aef23b1f6084cfa5efbda9b1a47aa948577e10c4`, tree `7b1187dcefdfa3b587a85b3c150cc483d723df13`; +1 carry fixup `aef23b1f6`).** `19941f014` MoE shared-expert overlap: kept the delivery `ggml_backend_cuda_graph_optimize` body and added upstream's `ggml_cuda_internal_async_reorder(cgraph)` at the top; `internal-ops.{cu,cuh}` auto-merged. `fea8bb72b` compute GLU in place: hit `fusion.cu` modify/delete — ported the gate/up/GLU alloc-deps hunk into `ggml_cuda_fusion_add_alloc_deps` in `ggml-cuda.cu` (keep gate/up src inputs alive until the GLU, drop the gate/up output deps so the GLU may reuse them) and `git rm`'d `fusion.cu`; removed upstream's duplicate unconditional `case GGML_OP_GLU:` from `ggml-alloc.c` keeping the delivery `GGML_GLU_INPLACE`-gated rule (T-209); kept the delivery's stronger four-arm `test_glu_inplace` and dropped upstream's duplicate. `cc69a1f76` mtmd embeddings -> `llama_batch_ext` auto-merged (common/common.*, speculative.cpp, server-context.cpp; delivery `n_embd_out_impl` row-width contract and server admission/parking intact, D405/D504). `868803eb5` sm_80-only cuBLAS/MMQ block left delivery RDNA bands untouched; `24dd489d8` UE4M3/NVFP4 HIP decode equivalent; `d5a02350c` Vulkan FA shared-array alignment kept delivery FA instances; webgpu/ggml-et/jinja/opencl (`PAD_REFLECT_1D`, tests) auto-merged. **Carry fixup `aef23b1f6`:** `gate-host-pool` failed its 2-device `-sm tensor` `tsplit` arms (pool built 0 tables) — pre-existing from HOP-2's `70e2e8551` renaming split host weight copies to `<backend>#<weight>#s<split>`, which the delivery's `llama_meta_device_get_split_state` wrapper stripper did not recognise (fell back to mirrored, Meta cache registration declined every table). `llama-model.cpp` now strips both old `s<split>#<backend>#<name>` and new `<backend>#<name>#s<digits>` forms; `gate-host-pool.sh` returns 60/60. Guard `preserve.py` PASS (LOST 0; FA 7742, files 1218, options 23, defines 219, env 672; 24 pre-existing dead tiles); T-74 only the intentional `add_alloc_deps` line replaced; `all` build rc 0; coherence `1c5d32ac537d` == HOP-7; canonical prefill KLD `0.000000 / 100.000 %`; `FLASH_ATTN_EXT` 8041/8041 x3; `MUL_MAT` 3785/3785 x3 (2 new webgpu alignment cases); `MUL_MAT_ID` 1793/1793 x3; width probe `RS=0` P=256/508 maxdiff 0; `gate-glu-inplace` PASS (saving 149.60 MiB / 25.7 %, dense/MoE ON==OFF text); `gate-embeddings` PASS 4/4; `gate-host-pool` 60/60 PASS; `test-alloc`/`test-backend-sched` PASS; `test-chat`/`test-arg-parser`/`test-server-component` (83/587/0) OK; `check-gen-docs` PASS; `check-shlib-symbols` 16/16; windowed GPU journal clean; cross-arch fingon gfx1100 (9B `aa6691ba9089`) and halo gfx1151 (4B `1c5d32ac537d`) build rc 0 and PASS at tree `7b1187dce`; evidence recorded on tree `7b1187dce`. Delivery files changed: none (campaign records + carry only; fixup folds into the llama-model/meta-split block at the final re-cut). Next: HOP-9 (`8fc662071..2227b5a97`, 14 commits: FA ncols2 trim, HGGC backend, GLM-5.4, DFlash gather, OpenCL/Vulkan/webgpu/plamo2).

## 261224.023 (r628) -- `upstream-rebase-261224` HOP-7 carried: CUMSUM segmenting + global-memory argsort; zero conflicts

**HOP-7 (`4ad6576f7..50f577f42`, 15 commits; carry tip `92eebc417aacf4c46b6efbd7d75fd8de8a21aec4`, tree `8477eea28403c8b67d3a3639d0684af2c15e9e0c`).** All 15 commits auto-merged with no conflicts and no carry fixups. `636561b7e` CUDA CUMSUM splits long rows into segments without CUB (`cumsum.cu` only); `532f04bf6` HIP/CUDA global-memory argsort for rows wider than shared memory (`argsort.cu` + `ggml-cuda.cu` supports_op bitonic bound `ne[0] <= (1 << 30)`, delivery dispatch/bands untouched); `50f577f42` Vulkan larger mat-vec workgroups for 8/16-bit weights on RDNA3 (Vulkan-only, shared source consistent); metal (`0dc183905`, `4aec11771`), webgpu (`0b144e87c`), convert (`a8c760a84`, `d483d45c1`), UI (`fb681a34c`, `6876fbd06`), imatrix guard (`b73db588e`), jinja (`d7d27617a`), compare-llama-bench scripts (`70138320c`, `9b63a3c5a`), skill (`5fa6accd3`) auto-merged; two upstream-deleted UI components removed (`ModelsSelectorReasoning*.svelte`, not delivery files). Guard `preserve.py` PASS (LOST 0; FA 7742, files 1218, options 23, defines 219, env 672; 24 pre-existing dead tiles); T-74 no new missing delivery `+` lines (only the pre-existing `ggml-cuda.cu` residue, unchanged); `all` build rc 0; coherence `1c5d32ac537d` == HOP-6; canonical prefill KLD `0.000000 / 100.000 %`; `FLASH_ATTN_EXT` 8041/8041 x3; `MUL_MAT` 3783/3783 x3; `MUL_MAT_ID` 1793/1793 x3; `ARGSORT` 105/105 on 1 and 3 devices; `CUMSUM` 21/21 on 1 and 3 devices; `IM2COL` 115/115 x3; width probe `RS=0` P=256/508 maxdiff 0; `check-gen-docs` PASS (arg.cpp untouched); `check-shlib-symbols` 16/16; windowed `check-gpu-faults --since 2026-12-24 18:20:00` clean; cross-arch fingon gfx1100 (9B `aa6691ba9089`) and halo gfx1151 (4B `1c5d32ac537d`) build rc 0 and PASS at tree `8477eea28`; evidence recorded on tree `8477eea28`. Delivery files changed: none (campaign records + carry only). Next: HOP-8 (`50f577f42..8fc662071`, 15 commits: compute GLU in place, MoE shared-expert overlap with cache fills, NVFP4 MMVQ decode reuse, cuBLAS sm_80, mtmd embeddings -> `llama_batch_ext`, OpenCL/Vulkan/webgpu/jinja fixes).

## 261224.022 (r628) -- `upstream-rebase-261224` HOP-6 carried: Vulkan FP8 KV FA/small-K, inkling OUT_PROD depth mix union, UE4M3/F8_E4M3 HIP decode, cuBLAS guards

**HOP-6 (`e251ff1fd..4ad6576f7`, 15 commits; carry tip `2205175074fcbfde49c24a15a3257aa94e8c68d9`, tree `bb419d95fb8f672a520a834271192bc78c63a719`).** `20ec61bb6` Vulkan FP8 KV FA + `107750a25` Vulkan small-K: test conflicts unioned (`tests/test-backend-ops/common.h` keeps delivery includes + adds `../backend-feature.h`; `gemm.cpp` keeps delivery routed-expert + hc perf cases alongside upstream small-K eval cases). `cbe12fcef` inkling OUT_PROD depth mix (D502): delivery Inkling 2 decode kernels/fusions kept — `depth_mix_pre_f32` remains default on RDNA3_0/3_5/4 (`GGML_CUDA_DEPTH_MIX_PRE`, census 27 shapes) and writes upstream's `[n, Q, T]` contiguous destination layout with the same arithmetic; delivered `loop_ctrl` kernels keep the generalized `[n,T]`/`[1,n,T]` `loop_ctrl_strides` view support (union); upstream matcher changes ported into `ggml-cuda-try-fuse.cu` (`ggml_cuda_match_depth_mix` matches the `... TRANSPOSE -> OUT_PROD` form with mm1 src-scale checks; `ggml_cuda_try_fuse_loop_ctrl` gains upstream's `[n,1,T]`-view branch gated by the delivery `GGML_CUDA_LOOP_CTRL_MSG_VIEW` knob and emitting `FUSE_TRACE LOOP_CTRL_MSG_VIEW`, legacy `CONT(VIEW)` path kept); upstream's matcher block was NOT resurrected into `inkling2.cu` (conflict side ours-empty removed verbatim, matchers stay in try-fuse); `src/models/inkling2.{cpp,loop.cpp}`, `models.h`, `llama-context.cpp`/`llama-cparams.h`/`llama-graph.h` (`LLM_FUSED_OP_OUT_PROD` probe/field), SYCL/Vulkan OUT_PROD and tests auto-merged. `5c9cd370b` UE4M3/F8_E4M3 HIP decode (`common-float.cuh` only; delivery BF16/type paths untouched). `9fe57f753` server id_slot range check auto-merged (delivery admission/parking and `slot == nullptr` -> Invalid slot ID kept). `00756dea4` + `4ad6576f7` cuBLAS misaligned batched/OUT_PROD guards auto-merged (delivery `mm.cu` routes/residency untouched). Vulkan/OpenCL/OpenVINO/gguf/llama-bench commits auto-merged with delivery lines preserved. Guard `preserve.py` PASS (LOST 0; FA 7742, files 1218, options 23, defines 219, env 672; 24 pre-existing dead tiles); T-74 13 accounted re-expressed delivery lines (1 `inkling2.cu` dst index -> `[n,Q,T]`, 12 `try-fuse.cu` old matcher/guard lines) plus pre-existing residues. `all` build rc 0; coherence `1c5d32ac537d` == HOP-5; canonical prefill KLD `0.000000 / 100.000 %`; `FLASH_ATTN_EXT` 8041/8041 x3; `MUL_MAT` 3783/3783 x3; `MUL_MAT_ID` 1793/1793 x3; `OUT_PROD` 76/76 x3; `DEPTH_MIX` 44/44 x3; `LOOP_CTRL` 13/13 x3; `PAD` 39/39 x3; `FILL` 11/11 x3; width probe `RS=0` P=256/508 maxdiff 0; `gate-inkling-decode` PASS (one text `a66a65c1beb9`, censuses DEPTH_MIX_PRE 27 / LOOP_CTRL_MSG_VIEW 3 / FILL_PAD 1, control inert, op oracle green); `gate-lora-fusion` PASS; `gate-cublas-residency` functional PASS (Qwen4-35B-A3B Q8_0 2 devices, workspace 8/8, saving 72 MiB, text `f0c0aad09d78`, encode 0.84%; its whole-boot kernel scan hit pre-existing 2026-12-23 07:57 journal entries, windowed `check-gpu-faults --since 2026-12-24 00:00` clean); `test-backend-sched` PASS; `test-chat`/`test-arg-parser`/`test-server-component` (83/587/0) OK; `check-gen-docs` PASS (arg.cpp untouched); `check-shlib-symbols` 16/16; cross-arch fingon gfx1100 (9B `aa6691ba9089` == HOP-5) and halo gfx1151 (4B `1c5d32ac537d` == local) build rc 0 and PASS at tree `bb419d95f`; evidence recorded on tree `bb419d95f`. Delivery files changed: none (campaign records + carry only; D502 union recorded). Next: HOP-7 (`4ad6576f7..50f577f42`, 15 commits: CUMSUM segmenting, global-memory argsort, NVFP4 MMVQ decode reuse, MoE shared-expert overlap, compute GLU in place, imatrix guard, webgpu fixes).

## 261224.021 (r628) -- `upstream-rebase-261224` HOP-5 carried: hint injection, HIP staged uploads, MMVQ src1 grouping unioned; delivery Q8_1 cache in-place-write fix

**HOP-5 (`869eb9625..e251ff1fd`, 14 commits; carry tip `4583de793e9823c180bd9dbe1d8167ab7b4cbb3c`, tree `9fcf5280906bfbff9f7f3093880cd04ceba703e4`; +2 carry fixups `4f6d051da`, `4583de793`).** `471dec17a` Vulkan Intel FA: unioned delivery `col_live`/`tile_has_dead` dead-column staging with upstream `V_INTEL_LAYOUT` `load_v_raw`/`v_raw_to_mat`, `col_sgs`/`sg_split` and `direct_v` double-buffering (`use_direct_v = direct_v && !USE_SPARSE && !tile_has_dead`, delivery flags kept on the direct `else if`). `2bd161d32` hint injection for tools: unioned `prompt_hints` field after delivery server-chat fields (`tool_text_protected`/`tool_text_control`/`json_schema`) and its initializer, added `--prompt-hints` (`LLAMA_ARG_PROMPT_HINTS`), `common/chat.{cpp,h}` prompt hint helpers, `common/json.h` reverse iterator; all delivery chat/CLI/server options and admission kept; `check-gen-docs` PASS, `test-chat`/`test-arg-parser`/`test-server-component` PASS. `7106edaff` HIP staged small-row upload auto-merged preserving delivery staging/residency. `e251ff1fd` MMVQ src1 grouping (NVIDIA-only; HIP/MUSA stubs): adapted onto delivery `mmvq.cu` (float* F32 dst kernel, ksplit/row-concat/rows-per-block and Q8_1 cache kept; template gains trailing `group_t...` after `rows_per_block`; group block/`block0`/`row_offset` and item-split dot substitution; NVIDIA-only group launchers + `mmvq_flags_ncols_dst_1` helper; delivery Q8_1 cache block in `ggml_cuda_mul_mat_vec_q` kept); `mmvq.cuh` unions `MMVQ_MAX_GROUP_SIZE=8`/`MMVQ_MAX_GROUP_BATCH_SIZE=4` + group decls; `ggml-cuda.cu` keeps delivery graph_optimize, factors its alloc-deps block into `ggml_cuda_fusion_add_alloc_deps`, adds upstream `ggml_cuda_graph_opt_enabled` + `graph_optimize_mmvq_groups` wrapper and points `.graph_optimize` at it with every delivery interface hook intact; `fusion.cu/.cuh` hunks ported into `ggml-cuda-try-fuse.{cu,cuh}` (group candidate/groupable/fused-next/can-move-before/try-fuse arm + `ggml_cuda_fusion_reorder_mul_mat_vec_q`, placed last in `ggml_cuda_try_fuse`) then `git rm`'d (never resurrected); upstream test additions auto-merged with delivery tests preserved. Carry fixup `4f6d051da` keeps the `GGML_CUDA_GRAPH_OPT` `getenv` read visible to `preserve.py` in the new helper; carry fixup `4583de793` fixes a delivery Q8_1-cache bug exposed by upstream's new `test_mul_mat_shared_src1`: `q8_1_cache_invalidate_written(node, old_count)` in `common-context.cuh` drops pre-existing cache entries when an executed non-fused node writes their root/aliased memory (in-place `src1` write) while preserving entries created by the node's own fused producer, hooked into `ggml_cuda_graph_compute` after `ggml_cuda_compute_forward`. Guard `preserve.py` PASS (LOST 0; 24 pre-existing dead tiles); T-74 19 shared files, only 7 accounted re-expressed delivery lines; `all` build rc 0; `check-gen-docs` PASS; `check-shlib-symbols` 16/16; coherence `1c5d32ac537d`; canonical prefill KLD `0.000000 / 100.000 %`; `FLASH_ATTN_EXT` 8028/8028 x3 devices; `MUL_MAT` 3275/3275 x3; `MUL_MAT_ID` 1793/1793 x3; width probe `RS=0` P=256/508 maxdiff 0; `test-backend-sched` PASS (3 devices, new shared-src1 case); `gate-lora-fusion` PASS; `test-chat`/`test-arg-parser`/`test-server-component` OK; GPU journal clean; cross-arch fingon gfx1100 (9B `aa6691ba9089` == HOP-4 reference) and halo gfx1151 (4B `1c5d32ac537d` == local) PASS; evidence recorded on tree `9fcf52809`. Delivery files changed: none (campaign records + carry only; fixups fold into owning blocks at final re-cut). Next: HOP-6 (`e251ff1fd..4ad6576f7`, 15 commits: inkling OUT_PROD depth mix + UE4M3/F8_E4M3 HIP decode + cuBLAS guards).

## 261224.020 (r628) -- `upstream-rebase-261224` HOP-4 carried: spine dp4a MMQ unified layout + BF16 GDN decode fusions unioned; delivery MMQ bands/quantize routes preserved

**HOP-4 (`eab7ba7ff..869eb9625`, 15 commits; carry tip `c689498cabdab7ae14a917481abe3cf0aea6d18e`, tree `628b532e0837062b5450e6eed708bd63f3c14e01`; +1 carry fixup `c689498ca` restoring `cc` in two `quantize.cu` calls).** The spine `2cd6e67b0` resolved as upstream's unified MMA layout for dp4a MMQ + delivery additions: `quantize-types.cuh` keeps the delivery-moved `mmq_get_q8_1_ds_layout(type_x, cc)` and D2S6 enum/union member but returns D4 for Q2_K on every arch (upstream removed the old non-MMA layout; RDNA1/2/GCN use the new unified dp4a fallback); `quantize.cu` keeps delivery chunked/glu/swiglu kernels; `vecdotq.cuh` takes upstream's `quantize-unpack.cuh` include and old dp4a MMQ removal while keeping every delivery MMVQ addition (q4_K/q5_K/q6_K VDR4/VDR2/dense + MoE VDR, q6_K VDR1 switch, apply_ksigns/mul_small iq*, q1_0 byte_perm), with `ggml_cuda_mul_small`/`ggml_cuda_byte_perm`/`apply_ksigns` re-homed to `quantize-unpack.cuh` and dead `ggml_cuda_mmq_scale_sumi` dropped; `mmq-load-tiles.cuh`/`mmq-vec-dot.cuh` take upstream's unified layout/functions with delivery RDNA4/RDNA3_5 changes preserved (apply_ksigns/byte_perm, acc_init/acc_f32, split_j, unroll pins, reg caching); `mmq.cuh` keeps delivery float*-dst write_back, `has_gate`, routed-compact MoE, MoE-KQ, L1 and the write_back pointer, with upstream's sram-layout getters + delivery `_get_write_back` on `use_mma()`; `ggml-hip/CMakeLists.txt` keeps RDNA3 escapes, drops retired `GGML_HIP_MMQ_MFMA` plumbing. `127699c61` BF16 GDN decode fusions: ported every `fusion.cu` hunk into `ggml-cuda-try-fuse.cu` (`ggml_cuda_is_cast`, state cast-window/BF16 switch, gather cast handling, gdn_prologue BF16 type checks/tensor pro fields, cast-node dispatch) then `git rm fusion.cu`; `gated_delta_net.cu` unioned (templated rms scale, BF16 prologue, prologue_supported BF16 switch behind delivery chunked guard, beta_sigmoid/pro-aware beta, deferred state gather kept); norm/ssm-conv/ggml.c/tests auto-merged. `841b0c287` fit DFlash draft contexts: `common/fit.cpp` signature union (`loaded` before `log_level`, delivery's 7 out-params kept after); `common/common.cpp`/`fit.h` auto-merged. `726e634cf` meta compute views and `892a853fd` IM2COL auto-merged. Guard `preserve.py` PASS (LOST 0; 24 pre-existing dead tiles); T-3/T-74 delivery lines accounted (helpers re-homed, old dp4a MMQ funcs removed upstream, Q2_K D2S6 conditional -> D4); `all` build rc 0; `check-shlib-symbols` 16/16; `check-gen-docs` PASS; coherence `1c5d32ac537d`; canonical prefill KLD `0.000000 / 100.000 %`; `FLASH_ATTN_EXT` 8023/8023 x3 devices; `MUL_MAT` 3275/3275 x3; `MUL_MAT_ID` 1793/1793 x3; width probe `RS=0` P=256/508 maxdiff 0; `gate-gdn-epi` PASS (`GPU_MERGED=0,1,2`); `gate-meta-slot` PASS (`50ef4385ff0b`); `gate-tq` 18/18; `SSM_CONV` 77/77 + `SSM_CONV_STATE` 22/22 + `GDN_PROLOGUE` 12/12 x3 (incl. BF16 cases); GPU journal clean; cross-arch fingon gfx1100 (9B `aa6691ba9089` == local) and halo gfx1151 (4B `1c5d32ac537d` == local) PASS; evidence recorded on tree `628b532e0`. Delivery files changed: none (campaign records + carry only). Next: HOP-5 (`869eb9625..e251ff1fd`, 14 commits: hint injection + HIP staged uploads + MMVQ src1 grouping).

## 261224.019 (r628) -- `upstream-rebase-261224` HOP-3 carried: ssm_conv_state token tiling ported into try-fuse; fused-op-probe/ACCEL union

**HOP-3 (`8fc9d4a59..eab7ba7ff`, 15 commits; carry tip `3674d1d5f2a1a60215ac5c34647828756aa650b2`, tree `8dfe9676d78476a09927d5237e8e4485d25d8779`).** `cbaade73f` hit the delivery-deleted `ggml/src/ggml-cuda/fusion.cu` (modify/delete): ported its two predicate edits into `ggml-cuda-try-fuse.cu` (`ssm_conv_hist` drops `n_t > 32` and adds `(n_t > 64 && n_dst > n_t)`, `ssm_conv_state` drops `n_t > 32`; also relaxed the delivery-added gather shape bound while keeping the GDN-claim guard) and `git rm`'d `fusion.cu`; `ssm-conv.cu` 64-token tiling and the new test cases auto-merged. `f59b660b5` fused-op-probe ACCEL acceptance auto-merged alongside delivery's layer-weights probe in `llama-context.cpp`. Guard `preserve.py` PASS (LOST 0; 24 pre-existing dead tiles); T-74 clean; `all` build rc 0; coherence `1c5d32ac537d`; canonical prefill KLD `0.000000 / 100.000 %`; `FLASH_ATTN_EXT` 8023/8023 x3; `gate-gdn-epi.sh` PASS with `GPU_MERGED=0,1,2` (f32/q4k/merged bit-identical); `gate-fused-probe-splits.sh` PASS (fixture ladder + NGPU=3 Flash-Next arms with the local STEW675-IQ4_NL model, DRAFT disabled); `SSM_CONV` 77/77 x3 (incl Ts=130/512); GPU journal clean; evidence recorded on tree `8dfe9676d`. Delivery files changed: none. Next: HOP-4 (`eab7ba7ff..869eb9625`, spine: dp4a MMQ layout + BF16 GDN decode fusions).

## 261224.018 (r628) -- `upstream-rebase-261224` HOP-2 carried: `--kv-offload-dir` unioned opt-in; delivery KV/residency preserved

**HOP-2 (`f9e6c2572..8fc9d4a59`, 15 commits; carry tip `d278188bb`, tree `158e1640707f89da163e5b0374b37cbadac677a3`).** Resolved the 10-file conflict at `20dfac565` (`--kv-offload-dir`) as an opt-in capability union: kept delivery constructor params (`v_enabled`/`kv_pool_capable`/`kv_pool_cells`/`swa_ring`) and appended upstream's `mmap_dir`/`filter_mmap` through `llama-kv-cache`, `llama-memory-hybrid*` and `llama-model`; kept delivery's `kv_window_setup()` ahead of upstream's mapped-file `ctx_file` setup and delivery's overlapped-KV stage declaration in `llama-graph.cpp`; added upstream's `n_layers_in_file()` alongside delivery's `kv_pool_bytes`/`graph_extra_entries`; unioned `common/arg.cpp` options (`--kv-window`/`--kv-region-pool`/`-tlp` + `--kv-offload-dir`); unioned `common/chat.h` include for `12e4ac331` (chat dialect refactor). Upstream's 6-line `qwen4exp.cpp` `sel_rows`/`sel` hunk auto-merged into the delivery's differently-shaped `build_attn_qsa` and was removed as inapplicable (D403 delivery graph wins; no delivery code dropped; `--kv-offload-dir` capability stays available for upstream DSA models). Regenerated `tools/{cli,completion,server}/README.md` for the new option (docs committed on carry; fold into the arg.cpp-touching block at the final re-cut). Guard `preserve.py` PASS (LOST 0; 24 pre-existing dead tile instances); T-74 all delivery `+` lines retained in 32 shared files; `all` build rc 0; coherence `1c5d32ac537d` == HOP-0/1 (4B Q8_0 3-GPU tensor); canonical prefill KLD `0.000000 / 100.000 %`; `FLASH_ATTN_EXT` 8023/8023 on ROCm0/1/2; `gate-kv-residency.sh` PASS (window/stage/pool/pstale/multi-device); `check-gen-docs.sh` PASS; GPU journal clean; evidence recorded on tree `158e16407`. Delivery files changed: none (campaign records + carry only). Next: HOP-3 (`8fc9d4a59..eab7ba7ff`).

## 261224.017 (r628) -- `upstream-rebase-261224` campaign opened; HOP-0 baseline + HOP-1 carried onto snapshot `9c6a37dab` (delivery unchanged)

**Campaign.** Opened `wip/upstream-rebase-261224/` (branch `rebase-261224` in this repo; `~/llama.cpp` branches `rebase-261224/up` = pinned snapshot `9c6a37dab`, `rebase-261224/carry` = union tree, `master` ff'd to `9c6a37dab`; `rdna-boosts` untouched at `a2671bea9`).  The new snapshot (`9c6a37dab2ee86d34a054ec69a984fc26c108d56`, 2026-12-24) is 143 upstream commits ahead of the r628 base `6a72ead81`: 534 files, +48 358 / −8 248, 107 shared files, 36 wholesale conflicts (34 content + 2 modify/delete `ggml-cuda/fusion.cu`/`fusion.cuh`).  Wrote/adapted campaign `README.md` (charter, named risks, stop gates), `PROCEDURE.md` (one-hop manual), `HOP-PLAN.md`/`.tsv` (10 hops), `CONFLICT-MAP.tsv`, `TRAPS.md` (carried T-1…T-88 + new T-200…T-212), `DECISIONS.md` (D401–D407 carried, D501 `--kv-offload-dir` watch, D502 inkling OUT_PROD, D503/D504), `LEDGER.md`, `HANDOFF.md`, and `tools/{hop.sh,preserve.py,scope.py}`.

**HOP-0 baseline (tree `523331c40`).** `all` build rc 0; coherence `1c5d32ac537d` (Qwen3.5-4B Q8_0 3-GPU tensor seed42, no `-lv`); `preserve.py` PASS (7742 FA instances, 1220 added files, 23 options, 221 `#define`s, 671 env vars); canonical prefill-logit KLD `0.000000 / 100.000 %`; `FLASH_ATTN_EXT` 8023/8023 per ROCm device tested.

**HOP-1 (`6a72ead81..f9e6c2572`, 15 commits; carry tip `54b29be98`, tree `d6c4aab6d0e4ef5a0ffec9169454e53a2ac15d03`).** 14 commits carried, 1 skipped as already present in the delivery: `223a76a1f` (CUDA small-K: r628 already carries `mm-small-k.{cu,cuh}`, `MM_SMALL_K_MAX_K/M`, the gated dispatch and the upstream tests byte-identically; guard reports those 4 names ABSORBED by upstream).  Conflicts: `mm.cu`/`gemm.cpp` kept the delivery superset; `ggml-backend-meta.cpp` unioned upstream's `.extra` scratch remap with delivery's `std::move(simple_tensors)`, kept the delivery's richer per-child `ggml_backend_meta_graph_optimize` (superset of upstream's simple forwarder) and the delivery backend iface; upstream `GGML_OP_NONE` and delayed-allreduce dependent-node hunks auto-merged.  Added an ABSORBED classification to `preserve.py` (upstream-owned files/defines are not LOST).  Guard PASS (LOST 0, 4 absorbed); T-74 delivery `+` lines all present in the 11 shared files; `all` build rc 0; coherence `1c5d32ac537d` == HOP-0; prefill KLD `0.000000 / 100.000 %`; FA 8023/8023 on ROCm0+ROCm1 (600 s timeout, no failures); `test-arg-parser` OK; `test-llama-archs` hits the known pre-existing `gemma4` abort (INVARIANTS r486 item 4); GPU journal clean; evidence recorded on `d6c4aab6d`.

**Delivery files changed:** none (campaign records only).  Next action: HOP-2 (`f9e6c2572..8fc9d4a59`, includes `20dfac565 --kv-offload-dir` on 20 shared files) — see `wip/upstream-rebase-261224/HANDOFF.md`.

## 261224.016 (r628) -- release actions: tag/push, fork refresh, PR #629 close-out; container publish on the radiance worker owed

**Release.**  `release.json` records `v20-6a72ead81-r628` (base `6a72ead81`, 20 official + 1 temporary = 21 default blocks, tree `523331c40f47e59252ccacf4182fab4dba511169`, derived tip `a2671bea9`).  Release commit `b4afb930` on `main` tagged annotated `v20-6a72ead81-r628` and pushed to `origin main` + tag.

**Fork refresh.**  `scripts/fork-refresh.sh --push --yes`: strict 21/21 apply at base `6a72ead81`, tree `523331c40f47e59252ccacf4182fab4dba511169` match, applied tip `a2671bea9` == `release.json.tip`, force-with-lease push to `git@github.com:stew675/llama.cpp.git` at `a2671bea9171cec56f6b4bacadf9036e4d1be0bf` (`gh api repos/stew675/llama.cpp/branches/rdna-boosts` confirms the same SHA and tree).

**PR close-out.**  Comment posted to PR #629 (`#issuecomment-8042964803`) with the integration notes, the fold placement, the added gate 79, the `gate-host-pool.sh` pinlate non-vacuity fix, the Linux/gfx1100/gfx1151 validation and the tg1024 A/B; closed as promoted on the delivery repo.

**Containers (owed).**  `scripts/build-containers.sh --verify-only` run after the tag reported the r628 tags `MISSING` (`3 missing, 0 stale, 0 module-coverage, 3/6 present`; moving tags still at the r627/r626 digest `4286f2c9ab4b`).  The off-host radiance worker watcher takes over an hour here, so we did not wait; no full container build was run on the primary box and `--verify-only` remains owed once the worker reports the image pushed.

## 261224.015 (r628) -- PR #629 accepted and folded (blocks 0000 + 0006 + 0008 + 0011): non-identity MoE gate+up+GLU decode fusion with independent `gate_ids`; release `v20-6a72ead81-r628` prepared (not tagged/pushed)

**Assessment (PR #629, `@zhq445078388`, base r619, folded on the r627 tree).**  Sound in mechanism and direction, and accurate in its claims.  The decode gate+up+GLU fusion guard (`moe_cache_table_serves`) required identity tables, so a partial expert arena with a published slot remap stood the fused `mmvq_glu` launch down to the per-op chain.  The patch adds pure-C++ `ggml/src/ggml-cuda/moe-glu-fuse.h`, admits an identity table or a non-identity table with a published remap at decode width via `moe_cache_table_fusion_serves()`, threads each lane's own `gate_ids`/`gate_ids_stride` through `ggml_cuda_mm_fusion_args_{host,device}`, `mmvq.cu` and `mul_mat_vec_q_moe`, resolves gate cold geometry unconditionally (`moe_cache_get_cold(fusion.gate, ...)` independent of the up lane's cold base), and mirrors the negative-id zero/return guard on `raw_gate_id`.  P7b host-master and MMVF `need_full` identity guards stay; prefill MMB/MMQ callers pass no `gate_ids_cpy` and now stand down `MIXED` for any slot remap; biased pair arms stand down if either lane carries a remapped ids buffer; `mmvf.cu` asserts a separate gate remap never reaches its identity-only paths.  Kill switch `GGML_CUDA_MOE_NONID_GLU=0` restores the identity-only guard (`DIAGNOSTIC.md` §1.2).  Value-neutral exact fallback.  The submission's Windows 11 / 2x R9700 arms (0-ULP parity, `mmvq_glu` active on 5/5 ON arms, `F2 +4.38 % TG`, 3-arch ISA 0 VGPR/spill/LDS delta, 1793/1793 + selftest 180/180) reproduce in mechanism/direction on this Linux/ROCm 10.2 box; their absolute numbers remain theirs.

**Adaptations.**  (1) Folded by line ownership into existing blocks `0000` (`mm.cuh` fusion-args `gate_ids` fields + `mmvq.cu` gate_ids plumbing and shared-expert serve call), `0006` (`mmvq-moe.cu` gate-lane id/cold/negative-guard changes), `0008` (`moe-glu-fuse.h`, `moe_cache_table_fusion_serves`/resolver/redirect/classify and `moe-expert-cache.h` declarations) and `0011` (`ggml-cuda-try-fuse.cu` guard/args/stand-down and the `mmvf.cu` assertion); no block added/renumbered/retired.  (2) Added gate **79** `scripts/gate-moe-nonid-glu.sh` (default vs kill-switch `mmvq_glu` in-place delta, `mixed_lanes=0`, one greedy hash, journal) and registered it in `MANIFESTS.md`/`scripts/README.md`.  (3) Fixed `scripts/gate-host-pool.sh`'s `pinlate` per-table-ring non-vacuity branch: with `MOE_HOST_POOL_SHARED_BOUNCE=0` a valid run can serve every remaining fill from the pre-latch pool after the latch refusal and read 0 `FAILED fills` (both HARD checks above — latch line, pre-latch pool fills — already prove the arm live; the r627 old binary reads the same 59/60 shape); now 60/60.  (4) Documented `GGML_CUDA_MOE_NONID_GLU` in `DIAGNOSTIC.md` §1.2 and added exact-fallback numeric row `r628-moe-nonid-glu` (`--ub 1` and `--ub 4` both `0.000000 / 100.000 %`).  (5) Credit in `CONTRIBUTORS.md` (`@zhq445078388`, `register`); submission archived under `archive/work/pr-629-moe-nonid-glu-decode-fusion-r619/`; `patches/README.md` 261224.015; `INVARIANTS.md` r628; `benchmarks/2026-12-24-pr629-moe-nonid-glu.md`.

**Measured here (Linux gfx1201 / R9700 / ROCm 10.2; Qwen3.6-35B-A3B UD-Q4_K_M, 1 GPU `-ncmoe 24`, explicit `MOE_EXPERT_CACHE_MIB=2048`, pins `ROCBLAS_USE_HIPBLASLT=0 MOE_EXPERT_HEATMAP=load`).**  Gate 79 **PASS**: default `decode MoE fusions: ... mmvq_glu=94/... mixed_lanes=0` vs `GGML_CUDA_MOE_NONID_GLU=0` `46/... mixed_lanes=0`; one greedy hash `6541eadb9041`; GPU journal clean.  Same gate on gfx1100 (`fingon`) **PASS** with the same 94 vs 46 and hash.  `llama-bench -p 0 -n 1024 -r 2` (two rounds): r627 binary 90.81 / 90.04 t/s, PR default 95.50 / 95.13 t/s (**+5.4 %**), kill switch 90.02 / 90.62 (tracks r627).  Submission's +4.38 % direction reproduces.

**Validation (tree `523331c40f47e59252ccacf4182fab4dba511169`, derived tip `a2671bea9`, release `v20-6a72ead81-r628`; local gfx1201 / ROCm 10.2 unless noted).**  `validate-set.sh` PASS (strict 21/21, tree match, closure 7 within ratchet 32, block syntax 63, rung 0 unexplained / 0 moved / 1 new env (`GGML_CUDA_MOE_NONID_GLU`), hub churn code-only `mm.cuh` 19 tokens, credit 0 debt, check 14 OK); whole-set `all` build rc 0; `check-shlib-symbols.sh` 16/16; `check-gen-docs.sh` OK; `check-offline-tests.sh` PASS (4 environment-exempt); `check-credit.sh` PASS (220 rows, 0 debt); `gate-optional-build.sh` SKIP (0 optional).  `gate-moe-nonid-glu.sh` (gate 79) **PASS**; `test-backend-ops -o MUL_MAT_ID` 1793/1793; `MOE_EXPERT_CACHE_SELFTEST=1 -o ADD` 180/180 (`B1/B2/B3=PASS`); `gate-moe-promise.sh` PASS (`stale=2598`, fault `broken=120 repaired=120`, text `595 chars sha=c16ca3874bc2`); `gate-host-pool.sh` **60/60** (all arms `156 chars sha=83d058e8af9c`, pinlate KLD 0.000000 / 100.000 %); `gate-moe-residency-repro.sh --quick` PASS (claim 4/4 `86b796d314e3`, rows-host 4/4, pressure/trigger agree, evictions 9149, acceptance 0.68836); `gate-fusion-alias-copy.sh` PASS; `gate-lora-fusion.sh` PASS; `gate-spec-purity.sh --no-probe --no-four-axis` PASS (q8_0 `7faa30b876f7`, bf16 `9fde951db8b9`, 3-device tensor); canonical `gate-prefill-logits.sh` **0.000000 / 100.000 %**; reaching A/B vs `GGML_CUDA_MOE_NONID_GLU=0` on Qwen3.6 UD-Q4_K_M `-ncmoe 24 --pin ...CACHE_MIB=2048` **0.000000 / 100.000 %** at `--ub 1` (`-c 128 --chunks 4`, base PPL 7.7226) and `--ub 4` (`-c 256 --chunks 4`, base PPL 8.7201); `test-logits-width-probe` P=4096 ub=512 Qwen3.6 UD-Q4_K_M `width_purity=PASS` (all `maxdiff_vs_W8=0`); coherence Qwen3.5-4B Q8_0 n24 `111 chars sha=7e6229b260f6` on 1 GPU and 3-GPU `-sm tensor`; MTP four-axis Protocol A on Qwen3.6-35B-A3B UD-Q4_K_M 1 GPU (`-n 3000`, `draft-mtp n3`, f16 KV, pins; text arms no `-lv`) `none == draft-mtp` all axes (R `8701 53d9ec81af61`, P `6013 e55df13b4a87`, C `12785 b814b5809b16`, K `2167 5ebd156073f6`; r627 binary R `8701 53d9ec81af61`; acceptance from `-lv 4` arms 0.71774 / 0.77441 / 0.86998 / 0.99462); `llama-batched-bench -npp 16 -ntg 32 -npl 1,4,8` on Qwen3.8-27B Q8_0 3-GPU tensor rc 0 (TG 37.57 / 138.24 / 240.34 t/s); cross-arch carrier builds rc 0 and coherence on gfx1100 (`fingon`, 9B `116 chars sha=0fcee4c7c9cb`, gate 79 PASS) and gfx1151 (`halo`, 4B `111 chars sha=7e6229b260f6`); GPU journal clean.

**Records.**  `release.json` `v20-6a72ead81-r628` (base `6a72ead81`, 20 official + 1 temporary = 21 default blocks, tree `523331c40f47e59252ccacf4182fab4dba511169`, derived tip `a2671bea9`); `patches/README.md` 261224.015; `INVARIANTS.md` r628; `DIAGNOSTIC.md` §1.2; `CONTRIBUTORS.md`; `scripts/numeric-defaults.tsv`; `scripts/gate-moe-nonid-glu.sh`; `scripts/gate-host-pool.sh` pinlate branch; `MANIFESTS.md`; `scripts/README.md`; `benchmarks/2026-12-24-pr629-moe-nonid-glu.md`; `archive/work/pr-629-moe-nonid-glu-decode-fusion-r619/`; blocks `0000` + `0006` + `0008` + `0011`.

## 261224.014 (r627) -- release actions: tag/push, fork refresh, PR #627 + #628 closed with review notes; container publish on the radiance worker owed

**Release.**  `release.json` records `v20-6a72ead81-r627` (base `6a72ead81`, 20 official + 1 temporary = 21 default blocks, tree `b740b1f88d5e39e9bc0b13d4dc711c1209f199ee`, derived tip `aeeb51012`).  Release commit `3c8ad643ff08444e7486ebdf4fbbdd9fee1132a6` on `main` tagged annotated `v20-6a72ead81-r627` (tag object `75f514d9fa62f7a1fb5b1193f91fbc0d92fd5483`) and pushed to `origin main` + tag.  The tag-triggered `Release patch set` and the two `Validate delivery set` runs (`main` and tag) were `in_progress` at record time.

**Fork refresh.**  `scripts/fork-refresh.sh --push --yes`: strict 21/21 apply at base `6a72ead81`, tree `b740b1f88d5e39e9bc0b13d4dc711c1209f199ee` match, applied tip `aeeb51012` == `release.json.tip`, force-with-lease push to `git@github.com:stew675/llama.cpp.git` at `aeeb51012
aeeb510124bbf566a203a776872650ed5bab2bd1`.

**PR close-out.**  Comments posted to PR #627 (`#issuecomment-8040765825`) and PR #628 (`#issuecomment-8040766676`) with the integration notes, the adaptations (kill-switch name unified to `LLAMA_FIT_DRAFT_BALANCE`; external-MTP geometry captured before context creation and separate-draft probe-device locality for `--fit` balance; unit tests + gate 78), the Linux gfx1201/ROCm 10.2 gate-78 and release-ladder evidence, and the cross-arch validation; both PRs closed as promoted on the delivery repo.

**Containers (owed).**  `scripts/build-containers.sh --verify-only` run after the tag reported the r627 tags `MISSING` (`3 missing, 0 stale, 0 module-coverage, 3/6 present`, moving tags still at r626); the off-host radiance worker watcher polls every ~10 min and had not yet built this tag.  No full container build was run on the primary box; `--verify-only` remains owed once the worker reports the image pushed.

## 261224.013 (r627) -- PR #627 + PR #628 accepted and folded (blocks 0008 + 0012 + 0013 + 0014): non-cliff MoE arena fit, identity graduation, draft-aware --fit balance, narrow-ubatch MTP reserve and preflight reset; release `v20-6a72ead81-r627` prepared (not tagged/pushed)

**Assessment (PRs #627 + #628, `@zhq445078388`, base r619, folded on the r626 tree).**  Sound in mechanism and direction.  PR #627 carries four related MoE/draft VRAM fixes: a draft-aware `--fit` `-sm layer` balance (`common/fit-draft-balance.h`), a non-cliff MoE arena slot fit planner (`moe-arena-fit-plan.h`) that removes the drop-to-0-slots cliff and accounts slab `head_pad`/`slab_unit` bytes, a tiered single-layer narrow-ubatch MTP draft compute reserve (`384/512/768` vs flat `768/1024 MiB`), and a preflight teardown reset in `moe_cache_forget_all()` fixing a stale `--fit` dry-run high-water mark that could produce a 0.0 MiB arena.  PR #628 adds a deterministic Identity Graduation Pass to `moe-expert-cache-plan.h`: default-on `MOE_EXPERT_CACHE_SIZING_PROMOTE_ID=1` lifts the legacy `n_experts - 1` cap for near-full layers (`>= 80 %`), donates coldest tail slots only from layers with useful bytes on deficit devices, bounds cumulative average prior loss (`MOE_EXPERT_CACHE_SIZING_PROMOTE_MAX_LOSS_PP`, default `0.15 pp`), and keeps promoted identity layers consistent through shadow re-arm (slab shrink accounting + `min_rep_floor` guard).  Kill switches (`MOE_EXPERT_CACHE_NONCLIFF=0`, `MOE_EXPERT_CACHE_SIZING_PROMOTE_ID=0`, `LLAMA_FIT_DRAFT_BALANCE=0`) restore legacy behaviour; all mechanisms are value-neutral (exact expert reads), so the census + one-hash text match are the oracle.  The submission's Windows 11 / 2x R9700 arms (0-ULP parity, zero dropped layers up to 63.4 % evicted, 46/48 identity with takeover -95.8 % / L2 -11.0 GiB / TG +17.66 %) reproduce in mechanism and direction on this Linux/ROCm 10.2 box; their absolute numbers remain theirs.

**Adaptations.**  (1) Folded by line ownership into existing blocks `0008` (new helper header + pure planner/tests) and `0012` (all cache-engine wiring, preflight reset, non-cliff caller, identity graduation, census, re-arm, tests), `0013` (draft-reserve tier function) and `0014` (`--fit` balance + derive call + model-free test); no block added/renumbered/retired; closure stays 7 within ratchet 32, block syntax 63.  (2) Fixed the submitted kill-switch name mismatch: its README/PR body said `LLAMA_FIT_DRAFT_BALANCE=0` while the code/log read `LLAMA_FIT_DRAFT_RESERVE=0`; unified to `LLAMA_FIT_DRAFT_BALANCE`.  (3) Made the `--fit` balance actually reach a separate MTP head: the submitted gate `(extra->shares_model || draft_has_geom)` skipped the external qwen4exp MTP shape because `--fit` context creation fails without `ctx_other`, and the locality check required draft output == target output.  Draft geometry is now captured before context creation, and a separate draft must keep its own probe-device locality (a shared/embedded MTP head still must match target output); the MTP compute cap uses the target ubatch.  (4) Added offline tests (`tests/test-moe-cache-plan.cpp` non-cliff + graduation; new `tests/test-fit-draft-balance.cpp`) and gate **78** `scripts/gate-moe-sizing.sh` (census/kill-switch deltas + reserve tier + one greedy hash across four arms + GPU journal).  (5) Documented `LLAMA_FIT_DRAFT_BALANCE` (`DIAGNOSTIC.md` §3), `MOE_EXPERT_CACHE_NONCLIFF` + `MOE_EXPERT_CACHE_SIZING_PROMOTE_ID` (`DIAGNOSTIC.md` §1.2), `MOE_EXPERT_CACHE_SIZING_PROMOTE_MAX_LOSS_PP` (`ENVIRONMENT.md` §1.2) and the `MTP_DRAFT_N_UBATCH` reserve tier; credit in `CONTRIBUTORS.md` (`register`); submissions archived under `archive/work/pr-627-moe-sfit-non-cliff-arena-and-draft-reserve-r619/` and `archive/work/pr-628-moe-sizing-identity-graduation-r619/`; `patches/README.md` 261224.013; `INVARIANTS.md` r627; `benchmarks/2026-12-24-pr627-pr628-moe-sizing.md`.

**Measured here (Linux gfx1201 / R9700 / ROCm 10.2; Flash-Next GSQ-RCO-IQ3_S + shared Q4_K_M MTP, 2 GPUs `-sm layer -c 32768 -b/-ub 6144 -fa on -cmoe -lme auto`, pins `ROCBLAS_USE_HIPBLASLT=0 MOE_EXPERT_HEATMAP=load`).**  Gate 78 **PASS**: default `identity=44 promote_id=on promoted=19 loss=0.1358pp` vs `MOE_EXPERT_CACHE_SIZING_PROMOTE_ID=0` `identity=25 promote_id=off promoted=0`; `MOE_EXPERT_CACHE_SIZING=0` `non-cliff arena fit: 48 layers, slots min/max=478/512, zero_layers=0` vs `MOE_EXPERT_CACHE_NONCLIFF=0` legacy `46 of 48 ... 2 dropped to 0`; all four arms one greedy text `82 chars sha=7a8734a9f1a6`; draft reserve estimate `717 MiB (kv 141 + compute 384 + slack 192)` at the `compute 384` tier.

**Validation (tree `b740b1f88d5e39e9bc0b13d4dc711c1209f199ee`, derived tip `aeeb51012`, release `v20-6a72ead81-r627`; local gfx1201 / ROCm 10.2 unless noted).**  `validate-set.sh` PASS (strict 21/21, tree match, closure 7 within ratchet 32, syntax 63, rung 0 unexplained / 0 moved / 5 new (4 env + 1 define), hub churn 0, credit 0 debt, check 14 OK); whole-set `all` build rc 0; `check-shlib-symbols.sh` 16/16; `check-gen-docs.sh` OK; `check-credit.sh` PASS (219 rows, 0 debt); `check-offline-tests.sh` PASS (4 environment-exempt; includes new planner/fit-balance tests); `gate-moe-sizing.sh` (gate 78) **PASS**; `gate-moe-residency-repro.sh --quick` PASS (claim 4/4 `86b796d314e3`, rows-host 4/4, evictions 9154, acceptance 0.68836); `gate-moe-promise.sh` PASS (`broken=120 repaired=120`, text `595 chars sha=c16ca3874bc2`); `gate-fit-staging.sh` PASS; `gate-moe-cache-cli.sh` PASS; `gate-host-pool.sh` 60/60 PASS (text `156 chars sha=83d058e8af9c`); canonical `gate-prefill-logits.sh` **0.000000 / 100.000 %**; `gate-spec-purity.sh --no-probe --no-four-axis` PASS (q8_0 `7faa30b876f7`, bf16 `9fde951db8b9`); `gate-spec-gdn-split.sh` PASS (`02c3e328c0ca`, tails 16, `n_rs_seq` 0/4/15/4); `gate-mtp-dev-rows.sh` PASS (`ef279d67a708`, acceptance 84/126); `gate-mtp-hnorm.sh` PASS (`5794 chars sha=d21d66073e43`, acceptance 0.72917 / 0.72002); `gate-spec-draft-window.sh` PASS; coherence Qwen3.5-4B Q8_0 `111 chars sha=7e6229b260f6` on 1 GPU and 3-GPU `-sm tensor`; MTP four-axis Protocol A on Qwen3.6-35B-A3B UD-Q4_K_M 1 GPU (`-n 3000`, `draft-mtp n3`, pins) `none == draft-mtp` all axes (R `9274 87870767ff66`, P `6226 83c8ddd5aac7`, C `12654 8a6a5dbf15cb`, K `2173 b99f18798b64`); `llama-batched-bench -npp 16 -ntg 32 -npl 1,4,8` on Qwen3.8-27B Q8_0 3-GPU tensor rc 0 (TG 14.96 / 55.05 / 104.72 t/s); cross-arch carrier builds rc 0 and coherence on gfx1100 (`fingon`, 9B `116 chars sha=0fcee4c7c9cb`) and gfx1151 (`halo`, 4B `111 chars sha=7e6229b260f6`); GPU journal clean; `gate-optional-build.sh` SKIP (no optional artifacts).

**Records.**  `release.json` `v20-6a72ead81-r627` (base `6a72ead81`, 20 official + 1 temporary = 21 default blocks, tree `b740b1f88d5e39e9bc0b13d4dc711c1209f199ee`, derived tip `aeeb51012`); `patches/README.md` 261224.013; `INVARIANTS.md` r627; `ENVIRONMENT.md` §1.2/§3; `DIAGNOSTIC.md` §1.2/§3; `CONTRIBUTORS.md`; `benchmarks/2026-12-24-pr627-pr628-moe-sizing.md`; `archive/work/pr-627-moe-sfit-non-cliff-arena-and-draft-reserve-r619/`; `archive/work/pr-628-moe-sizing-identity-graduation-r619/`; `scripts/gate-moe-sizing.sh`; `MANIFESTS.md` gate 78; `scripts/README.md`; blocks `0008` + `0012` + `0013` + `0014`.

## 261224.012 (r626) -- release actions: tag/push, fork refresh, PR #632 commented and closed; container publish on the radiance worker owed

**Release.**  `release.json` records `v20-6a72ead81-r626` (base `6a72ead81`, 20 official + 1 temporary = 21 default blocks, tree `fda7ab6baf6a329b3fc09a48bc8dd72a846dc201`, derived tip `e5dd868ca`).  Release commit `9f3675bc6ea0663833cfbc7cc32b7e8aca644668` on `main` tagged annotated `v20-6a72ead81-r626` (tag object `01a5e35914db5c1402b47bea0fc7501f5f8319e1`) and pushed to `origin main` + tag.  The tag-triggered `Release patch set` run completed success; the two `Validate delivery set` runs (`main` and tag) were `in_progress` at record time.

**Fork refresh.**  `scripts/fork-refresh.sh --push --yes`: strict 21/21 apply at base `6a72ead81`, tree `fda7ab6baf6a329b3fc09a48bc8dd72a846dc201` match, applied tip `e5dd868ca` == `release.json.tip`, force-with-lease push to `git@github.com:stew675/llama.cpp.git` at `e5dd868cab8c568498dae86e1ed2586d8c8dcddc` (`gh api repos/stew675/llama.cpp/branches/rdna-boosts` reads the same SHA and tree).

**PR close-out.**  Comment posted to PR #632 ([comment 8039060134](https://github.com/stew675/llama-cpp-rdna-boosts/pull/632#issuecomment-8039060134)) with the integration notes, adaptations (block `0014` only, gate 77 added, two-INFO-line wording correction, separate `-md` head / reserve comment correction), the measured gate-77 and `-c 131072` arms, and the Linux/cross-arch validation; the PR was closed as promoted on the delivery repo.

**Containers (owed).**  `scripts/build-containers.sh --verify-only` run after the tag reported the r626 tags `MISSING` (`3 missing, 0 stale, 0 module-coverage, 3/6 present`, moving tags still at r625 digest); the off-host radiance worker watcher polls every ~10 min and had not yet built this tag.  No full container build was run on the primary box; `--verify-only` remains owed once the worker reports the image pushed.

## 261224.011 (r626) -- PR #632 accepted and folded (block 0014): qwen4exp sparse-MTP draft KV window; release `v20-6a72ead81-r626` prepared (not tagged/pushed)

**Assessment (PR #632, `@briansp2020`, base r618, folded on the r625 tree).**  Sound and accurate in mechanism and direction.  With Qwen4 (`qwen4exp`) and the default sparse MTP draft (`LLAMA_MTP_SPARSE` on), `create_memory` built the draft's `llama_memory_hybrid_idx` (attention + indexer cache) before `create_memory_attn`'s window logic, so `--spec-draft-kv-window auto|N` was silently ignored (no granted INFO, no declined WARN, draft cache stayed `-c` cells).  The patch routes a granted window to the plain KV cache with dense draft attention (the indexer cache has no window and only the plain cache can be a ring), logs the reroute beside the existing window-geometry INFO, keeps the sparse hybrid-idx cache at full `-c` cells and logs the same declined WARN when declined, and makes `graph_mtp` follow the memory type `create_memory` actually built (`dynamic_cast` to `llama_memory_hybrid_idx_context`) instead of re-deciding from the env.  `--spec-draft-kv-window 0` unchanged.

**Measured here (Linux gfx1201 / R9700 / ROCm 10.2; Qwen4-35B-A3B UD-IQ4_XS, embedded MTP, 1 GPU, greedy seed 42, `q8_0` K/V; full record `benchmarks/2026-12-24-pr632-qwen4exp-mtp-window.md`).**  New gate 77 `scripts/gate-qwen4exp-mtp-window.sh` **PASS** at `-c 8192 --kv-unified`, MTP-2, `prose-rdna-boosts.txt`: default/grant/sparse-off+window/declined-explicit/declined-auto all `198 chars sha=f798027a6384`; grant acceptance `0.38571 (27/70)` **equals sparse-off+window exactly**, default/declined `0.56897 (33/58)`; grant reserve `kv cells 1536, MTP draft window` vs default `kv cells 8192`, draft indexer cache absent (1 indexer-cache creation vs 2); declined explicit-N and auto (`-c 67584 -np 2`, 65536-cell cap) WARNs keep the sparse hybrid-idx cache and full cache; 0 faults.  Larger `-c 131072` arm: default/declined draft KV `136.00 + 17.00 = 153.00 MiB`, grant/sparse-off `1.59 MiB` (1536 cells), device free VRAM +214 MiB, all arms text `742 chars sha=d6e28ed56682`; default/declined acceptance `0.77000 (154/200)`, grant/sparse-off `0.54959 (133/242)` (window below depth costs acceptance as documented; target text unchanged; grant == sparse-off+window exactly).  A separate `-md` Qwen4 Q4_K_M head also logs the granted reroute + 1536-cell plain cache while the draft reserve still conservatively charges its full `-c` cache.  The submitter's 7900 XTX ROCm 10.1 VRAM saving (21,953 -> 21,675 MiB) reproduces in mechanism/direction; their absolute counts remain theirs.

**Adaptations.**  (1) Folded into block `0014` only by the minimal chain edit (`src/models/qwen4exp.cpp`, plus `common/draft-reserve.cpp` comment only); no block added/renumbered/retired.  (2) Added `scripts/gate-qwen4exp-mtp-window.sh` (gate 77) because no existing gate reached the qwen4exp sparse-draft window path (default silent, grant reroute/geometry/no draft indexer/reserve, sparse-off exact acceptance equality, declined explicit N + auto WARN); documented in `MANIFESTS.md` and `scripts/README.md`.  (3) Corrected the submission's "one INFO line" claim: a granted reroute logs the reroute INFO plus `create_memory_attn`'s geometry INFO (two lines); `ENVIRONMENT.md` §3/§17.2 say so.  (4) Corrected `ENVIRONMENT.md` §17.2's old "only an embedded MTP head: a separate MTP draft GGUF keeps its full cache" claim (verified false for a separate `-md` qwen4exp MTP head, which takes a granted window) and the matching `common/draft-reserve.cpp` comment (reserve behaviour unchanged; over-charging a separate head is safe); no new env var, CLI option, define or TODO.  Credit in `CONTRIBUTORS.md` (`register`); submission archived under `archive/work/pr-632-qwen4exp-mtp-window-r618/` (+ `RESOLUTION.md`); `patches/README.md` 261224.011; `INVARIANTS.md` r626.

**Validation (tree `fda7ab6baf6a329b3fc09a48bc8dd72a846dc201`, derived tip `e5dd868ca`, release `v20-6a72ead81-r626`; local gfx1201 / ROCm 10.2 unless noted; evidence recorded in `gate-evidence.sh` for this tree).**  `validate-set.sh` PASS (strict 21/21, tree match, closure 7 within ratchet 32, syntax 63, rung 0 unexplained / 0 moved / 0 new, hub churn 0, credit 0 debt, check 14 OK); whole-set `all` build rc 0; `check-shlib-symbols.sh` 16/16; `check-gen-docs.sh` OK; `check-credit.sh` PASS; `check-offline-tests.sh` PASS (4 environment-exempt); `gate-qwen4exp-mtp-window.sh` (gate 77) **PASS**; `gate-spec-draft-window.sh` (gate 17) PASS (all 6 steps win==win0, mtmd ring fallback 135 chars, all auto/default policy arms); canonical `gate-prefill-logits.sh` **0.000000 / 100.000 %**; `gate-spec-purity.sh --no-probe --no-four-axis` PASS (q8_0 `7faa30b876f7`, bf16 `9fde951db8b9`, 3-device tensor); `gate-spec-gdn-split.sh` PASS (one tail 16, all four texts `02c3e328c0ca`, `n_rs_seq` 0/4/15/4); `gate-mtp-dev-rows.sh` PASS (`ef279d67a708`, acceptance 84/126 both, h_nextn yes/no); `gate-mtp-hnorm.sh` PASS (`5794 chars sha=d21d66073e43`, acceptance 0.72917 / 0.72002); `gate-moe-residency-repro.sh --quick` PASS (claim 4/4 `86b796d314e3`, rows-host 4/4, pressure/trigger agree, evictions 9154, acceptance 0.68836); coherence Qwen3.5-4B Q8_0 n24 `111 chars sha=7e6229b260f6` on 1 GPU and 3-GPU `-sm tensor`; MTP four-axis Protocol A on Qwen3.6-35B-A3B UD-Q4_K_M 1 GPU (`-n 3000`, `draft-mtp n3`, pins) `none == draft-mtp` all axes (R `9416 9fb18591ceb1` acc 0.80227, P `5678 3a40aac83d3b` 0.75637, C `12771 f8763d74aa88` 0.88649, K `2173 b99f18798b64` 0.98148); `llama-batched-bench -npp 16 -ntg 32 -npl 1,4,8` on Qwen3.8-27B Q8_0 3-GPU tensor rc 0 (TG 38.53 / 141.70 / 234.60 t/s); cross-arch carrier builds rc 0 and coherence on gfx1100 (`fingon`, 9B `116 chars sha=0fcee4c7c9cb`) and gfx1151 (`halo`, 4B `111 chars sha=7e6229b260f6`); GPU journal clean since 09:35; `gate-optional-build.sh` SKIP (0 optional artifacts).

**Records.**  `release.json` `v20-6a72ead81-r626` (base `6a72ead81`, 20 official + 1 temporary = 21 default blocks, tree `fda7ab6baf6a329b3fc09a48bc8dd72a846dc201`, derived tip `e5dd868ca`); `patches/README.md` 261224.011; `INVARIANTS.md` r626; `ENVIRONMENT.md` §3/§17.2; `CONTRIBUTORS.md`; `benchmarks/2026-12-24-pr632-qwen4exp-mtp-window.md`; `archive/work/pr-632-qwen4exp-mtp-window-r618/`; `scripts/gate-qwen4exp-mtp-window.sh`; `MANIFESTS.md` gate 77; `scripts/README.md`; block `0014`.

## 261224.010 (r625) -- release actions: tag/push, fork refresh, PR #630 commented and closed; container publish on the radiance worker owed

**Release.**  `release.json` records `v20-6a72ead81-r625` (base `6a72ead81`, 20 official + 1 temporary = 21 default blocks, tree `2e191d7f32c50f0ad812cac19b8fbf1d11ec0d93`, derived tip `964b6842a`).  Release commit `19d729a98b10bccc296e207ebb965e950ea16f26` on `main` tagged annotated `v20-6a72ead81-r625` (tag object `3bee84a7f03df7e4dc31714d697ddfbc2dd349ea`) and pushed to `origin main` + tag.  The tag-triggered `Release patch set` and the two `Validate delivery set` runs were `in_progress` at record time.

**Fork refresh.**  `scripts/fork-refresh.sh --push --yes`: strict 21/21 apply at base `6a72ead81`, tree `2e191d7f32c50f0ad812cac19b8fbf1d11ec0d93` match, applied tip `964b6842a` == `release.json.tip`, force-with-lease push to `git@github.com:stew675/llama.cpp.git` at `964b6842a8b9874b1a2b5c9a57a8a44ec3f358d3` (`gh api repos/stew675/llama.cpp/branches/rdna-boosts` reads the same SHA).

**PR close-out.**  Comment posted to PR #630 ([comment 8038068660](https://github.com/stew675/llama-cpp-rdna-boosts/pull/630#issuecomment-8038068660)) with the integration notes, the two adaptations (`GGML_CUDA_MMVQ_ROW_CONCAT_VERIFY_Q8` also gates the RDNA3_0 verify row concat; `GGML_MMVQ_RDNA3_Q8_0_MIN_BLOCKS` defined in block `0000` so closure stays 7), the exactness/census/perf reproduction on the submission's exact two-part Qwen4 file, and the Linux/cross-arch validation; the PR was closed as promoted on the delivery repo.

**Containers (owed).**  `scripts/build-containers.sh --verify-only` run after the tag reported the r625 tags `MISSING` (`3 missing, 0 stale, 0 module-coverage, 3/6 present`); the off-host radiance worker watcher polls every ~10 min and had not yet built this tag.  No full container build was run on the primary box; `--verify-only` remains owed once the worker reports the image pushed.

## 261224.009 (r625) -- PR #630 accepted and folded (blocks 0000 + 0003): gfx1100 Q8_0 verify-width rows per block and dense row concat; release `v20-6a72ead81-r625` prepared (not tagged/pushed)

**Assessment (PR #630, `@briansp2020`, base r612, folded on the r624 tree).**  Sound and accurate.  Two bit-identical
gfx1100 (RDNA3_0) launch-shape items at the MTP verify width: (1) Q8_0 rows per block for `ncols_dst` 2..8 (2 rows in
the 8-warp block, 1 in the one-warp `small_m` block, one-row fallback from 256 blocks / 512 rows instead of the RDNA4
512) and (2) the verify-width dense row concat for RDNA3_0 Q8_0 (same type/K/row-stride/row-count group, segment
launch configs equal to the concatenated launch, gfx1100 second dispatch-stall band declined).  **Measured on Linux
gfx1100 (`fingon`, RX 7900 XTX, ROCm 10.2.0-gfx1100; Qwen4-35B-A3B UD-Q4_K_XL, the submission's exact two-part file:
sha256 `df7f699db92f...` / `419b93856e79...`; full record `benchmarks/2026-12-24-pr630-gfx1100-q8-verify.md` and
`archive/work/pr-630-gfx1100-q8-verify-r618/logs/fingon-r624.log`):** `test-logits-width-probe` P=2048 ub=512 on
UD-Q4_K_XL and Q4_K_M reads the same 16-row hash table as r624 (every `maxdiff_vs_W8=0`; output sha256
`b8251fcda8dc...`); server MTP-2 1024-token sky `a73ba20d92e3` (381/568) and hash table `abe86d7d5261` (397/554) on
S/C/Q, matching the submission; MTP-3 and plain 256-token texts identical; 12 interleaved server loads (4 replies per
prompt per load) read median S/C/Q = 202.0 / 205.45 / 207.6 t/s sky (+1.7 % / **+2.8 %**, row concat +1.0 %) and
195.3 / 198.55 / 200.25 t/s hash table (+1.7 % / **+2.5 %**, row concat +0.9 %), every C and Q load above every S load
(the submission's ROCm 10.1 arms 186.9 -> 191.7 -> 192.8 and 184.9 -> 188.6 -> 190.2 reproduce in direction and
magnitude); MTP-3 +4.3 / +4.9 %; plain decode flat within load-to-load spread (T=1 never reaches the changed path).
Census: default `row_concat_verify: q8_0 rows 512 512 tokens 2` and `MMVQ_RDNA3_WEIGHT_RPB type=q8_0 ... rpb=2`;
`GGML_CUDA_MMVQ_ROW_CONCAT_VERIFY_Q8=0` suppresses the `row_concat_verify:` line with an unchanged probe hash; 0 GPU
faults in every arm.

**Adaptations.**  (1) RDNA3_0 verify concat gated by `GGML_CUDA_MMVQ_ROW_CONCAT_VERIFY_Q8` as well as `_VERIFY`, so
`_Q8=0` restores the pre-change RDNA3_0 launch (the submission used `_VERIFY` only); (2) `GGML_MMVQ_RDNA3_Q8_0_MIN_BLOCKS`
defined in block `0000`'s `mmvq.cu` (its only users: launcher + matcher there), with `_RPB_WIDE`/`_RPB_NARROW` kept in
block `0003`'s header, keeping block closure at 7 rather than adding a DEFINE inversion; (3) `DIAGNOSTIC.md` §7.4/§64
widened to RDNA4 + RDNA3_0, no new env var/CLI option/block/gate script; credit in `CONTRIBUTORS.md` (`register`);
submission archived under `archive/work/pr-630-gfx1100-q8-verify-r618/` (+ `RESOLUTION.md`); `INVARIANTS.md` r625;
`patches/README.md` 261224.009; blocks `0000` + `0003`.

**Validation (tree `2e191d7f32c50f0ad812cac19b8fbf1d11ec0d93`, derived tip `964b6842a`, release `v20-6a72ead81-r625`; local gfx1201 / ROCm 10.2 unless noted).**  `validate-set.sh` PASS (strict 21/21, tree match, closure 7 within ratchet 32, syntax 63, rung 0 unexplained / 0 moved / 3 new defines, hub churn 0, credit 0 debt, check 14 OK); whole-set `all` build rc 0; `check-shlib-symbols.sh` 16/16; `check-gen-docs.sh` OK; `check-offline-tests.sh` PASS (4 environment-exempt); canonical `gate-prefill-logits.sh` **0.000000 / 100.000 %**; `gate-spec-purity.sh --no-probe --no-four-axis` PASS (q8_0 `7faa30b876f7`, bf16 `9fde951db8b9`); `gate-spec-gdn-split.sh` PASS (one prefill tail 16, all four texts `02c3e328c0ca`); `gate-spec-hybrid-arbiter.sh` PASS 12/12 (code `d1f6b1929be4` x1.097, prose `047d6a43c185` x1.104, recall `9d914f47aebb` x0.996); `gate-mtp-dev-rows.sh` PASS (`ef279d67a708`, acceptance 84/126 both); `gate-moe-residency-repro.sh --quick` PASS (claim 4/4 `86b796d314e3`, rows-host 4/4, pressure/trigger agree, evictions 9156, acceptance 0.68836); `gate-spec-ckpt-device.sh` PASS (device 18 created / 5 restored, host same text/drafts); coherence Qwen3.5-4B Q8_0 n24 `111 chars sha=7e6229b260f6` on 1 GPU and 3-GPU tensor; MTP four-axis Protocol A on Qwen3.6-35B-A3B UD-Q4_K_M 1 GPU (`-n 3000`, draft-mtp n3, pins) `none == draft-mtp` all axes (R `9416 9fb18591ceb1` 0.80227, P `5678 3a40aac83d3b` 0.75637, C `12771 f8763d74aa88` 0.88649, K `2173 b99f18798b64` 0.98148); `llama-batched-bench -npp 16 -ntg 32 -npl 1,4,8` on Qwen3.8-27B Q8_0 3-GPU tensor rc 0 (TG 37.59 / 136.63 / 242.24 t/s); cross-arch carrier builds rc 0 and coherence on gfx1100 (`fingon`, 9B `116 chars sha=0fcee4c7c9cb`) and gfx1151 (`halo`, 4B `111 chars sha=7e6229b260f6`); GPU journal clean since 09:05; `gate-optional-build.sh` SKIP.

**Records.**  `release.json` `v20-6a72ead81-r625` (base `6a72ead81`, 20 official + 1 temporary = 21 default blocks, tree `2e191d7f32c50f0ad812cac19b8fbf1d11ec0d93`, derived tip `964b6842a`); `patches/README.md` 261224.009; `INVARIANTS.md` r625; `DIAGNOSTIC.md` §7.4/§64; `CONTRIBUTORS.md`; `benchmarks/2026-12-24-pr630-gfx1100-q8-verify.md`; `archive/work/pr-630-gfx1100-q8-verify-r618/`; blocks `0000` + `0003`.

## 261224.008 (r624) -- release actions: tag/push, fork refresh, PR #626 commented and closed; container publish on the radiance worker owed

**Release.**  `release.json` records `v20-6a72ead81-r624` (base `6a72ead81`, 20 official + 1 temporary = 21 default blocks, tree `95bc61362b25be8df27f7e9de50dc9046c5c452d`, derived tip `aedaa5fce`).  Release commit `9a96749bea9f887a258991cf392ba1c607e00cc1` on `main` tagged annotated `v20-6a72ead81-r624` and pushed to `origin main` + tag.  The tag-triggered `Release patch set` and the two `Validate delivery set` runs were `in_progress` at record time.

**Fork refresh.**  `scripts/fork-refresh.sh --push --yes`: strict 21/21 apply at base `6a72ead81`, tree `95bc61362b25be8df27f7e9de50dc9046c5c452d` match, applied tip `aedaa5fce` == `release.json.tip`, force-with-lease push to `git@github.com:stew675/llama.cpp.git` at `aedaa5fcee43619aa81fdd7c8ed4876d2ff9b43c` (`gh api repos/stew675/llama.cpp/branches/rdna-boosts` reads the same SHA).

**PR close-out.**  Comment posted to PR #626 (issue comment `8036190249`) with the integration notes, the adaptations (ngram-mod-alone coverage via `n_rs_seq_model()`, `LLAMA_SPEC_NGRAM_MOD_RS_SHARE` kill switch, ubatch/ctx cap mirror, `-lv 4` window line, offline test assertions), the reproduction on the remaining Flash-Next GSQ-RCO-IQ3_S (recall +18.7 % over the kill switch, ngram-mod alone +10.0 %, checkpoint restore 1 -> 0, aggregate +3.8 % over five prompts, state 491.6 -> 615.6 MiB), the near-tie text disclosure and the gate list; the PR was closed as promoted on the delivery repo.

**Containers (owed).**  `scripts/build-containers.sh --verify-only` run after the tag reported the r624 tags `MISSING` (`3 missing, 0 stale, 0 module-coverage, 3/6 present`); the off-host radiance worker watcher polls every ~10 min and had not yet built this tag.  No full container build was run on the primary box; `--verify-only` remains owed once the worker reports the image pushed.

## 261224.007 (r624) -- PR #626 accepted and folded (block 0014): the ngram-mod share of the recurrent rollback window (default ON, `LLAMA_SPEC_NGRAM_MOD_RS_SHARE=0`); release `v20-6a72ead81-r624` prepared (not tagged/pushed)

**Assessment (PR #626, `@briansp2020`, base r612, folded on the r623 tree).**  Mechanism sound and the claims accurate in direction.  The submitter's Flash-Next UD-IQ4_XS model was removed from this box before reproduction; the mechanism, gain direction and near-tie text caveat reproduce on the remaining Flash-Next GSQ-RCO-IQ3_S (2 × R9700 `-sm tensor --n-cpu-moe 48 --host-experts pool -ub 2048 -np 4`, MTP n3 + `--spec-type ngram-mod`): `need_n_rs_seq()` covers the ngram-mod draft length up to the 15-token rollback bound, `common_init_result` caps that share at the MoE verify band − 1 and below the ubatch (`split_equal` keeps `n_rs_seq + 1` tail tokens) and drops it when ngram-mod drafts cannot be that short (no band clamp: `n_min` 48).  A covered ngram-mod draft takes the device `seq_rm` rollback instead of the server's host checkpoint of the recurrent state.  **Measured on the host tree (pins `ROCBLAS_USE_HIPBLASLT=0 MOE_EXPERT_HEATMAP=load`, greedy seed 1, 1200-token cap; full record `benchmarks/2026-12-24-pr626-ngram-mod-rollback.md`):** `-lv 4` final logs `n_rs_seq 3 -> 15` (band 16, ubatch 2048), kill switch logs `n_rs_seq = 3`; recall (the ngram-mod-heavy prompt, mean accepted length 13.4) 141.92 (kill) -> **168.47 t/s (+18.7 %)** (stock 141.39 -> +19.2 %), acceptance 460/471 and one greedy text `7937fa9e814c`; aggregate over the five repo prompts kill -> default **+3.8 %** (85.11 -> 89.42 t/s weighted; the other four are MTP-dominated and flat); ngram-mod alone (`--spec-type ngram-mod`, no `-md`, stock `n_rs_seq = 0`) recall 214.51 -> **236.02 t/s (+10.0 %)**, one text `7937fa9e814c`, `LLAMA_TRACE=1` restore-checkpoint 1 -> 0.  Memory (4 slots, same server): RS buffer 246.82 -> 309.77 MiB, total `llama_memory_recurrent` 491.62 -> 615.62 MiB at depth 3 -> 15 (linear on the replay engine; the snapshot-engine `1 + n_rs_seq` planes are a documented caveat, not a measured host-expert arm here).  Greedy text identical on 4/5 prompts; code-python moves from stock/kill `0093495042a3` to `de7d0f0c4385` on the wide verify near-tie (the submitter disclosed the same code-prompt difference) — recorded `GREEDY-PURITY.md` §129.  Dense (band 0) default ngram-mod leaves `n_rs_seq` unchanged (share dropped in `common_init_result`, no log line).

**Adaptations.**  (1) Folded by line ownership into block `0014` only (`common/common.h`, `common/common.cpp`, `tests/test-spec-type-exclusion.cpp`); no block added/renumbered/retired.  (2) Extended the share to `--spec-type ngram-mod` with **no** model drafter: `need_n_rs_seq()` split into `n_rs_seq_model()` + the ngram-mod share, and `common_init_result` uses `n_rs_seq_model()` as the drop-back baseline (the submitted code kept the share inside the `needs_rs_seq` branch and used raw default `draft.n_max` as the baseline, which would have set `n_rs_seq = 3` on an ngram-mod-only config when the share was dropped).  (3) Added `LLAMA_SPEC_NGRAM_MOD_RS_SHARE=0` kill switch (default ON, `DIAGNOSTIC.md` §3, `ENVIRONMENT.md` §3 pointer) per the default-on policy.  (4) Mirrored `llama_context`'s `n_batch`/`n_ctx`/`n_ubatch` clamp in the cap and added the `-lv 4` window log line; the `LLAMA_NGRAM_V2_REPLAY` log now reports `n_rs_seq_model()` as the model-drafter depth.  (5) Added predicate assertions to block 0014's existing offline test (`test-spec-type-exclusion`).  (6) No new gate script; existing spec gates + the offline test are the oracle.  Credit in `CONTRIBUTORS.md` (`register`); submission archived under `archive/work/pr-626-ngram-mod-rollback-r618/` (+ `RESOLUTION.md`); `patches/README.md` 261224.007; `INVARIANTS.md` r624; `GREEDY-PURITY.md` §129.

**Validation (tree `95bc61362b25be8df27f7e9de50dc9046c5c452d`, derived tip `aedaa5fce`, release `v20-6a72ead81-r624`; local gfx1201 / ROCm 10.2 unless noted; evidence recorded in `gate-evidence.sh` for this tree).**  `validate-set.sh` PASS (strict 21/21, tree match, closure 7 within ratchet 32, block syntax 63, rung 0 unexplained / 0 moved / 1 new env (`LLAMA_SPEC_NGRAM_MOD_RS_SHARE`), hub churn 1 code header `common/common.h`, credit 0 debt, check 14 OK); whole-set `all` build rc 0; `test-spec-type-exclusion` PASS; `check-shlib-symbols.sh` 16/16; `check-gen-docs.sh` OK; `check-credit.sh` PASS; `check-offline-tests.sh` PASS (4 environment-exempt); canonical `gate-prefill-logits.sh` **0.000000 / 100.000 %**; `gate-spec-purity.sh --no-probe --no-four-axis` PASS (q8_0 `7faa30b876f7`, bf16 `9fde951db8b9`, 3-device tensor); `gate-spec-gdn-split.sh` PASS (one prefill tail 16, all four texts `02c3e328c0ca`; narrow arm `n_rs_seq = 15`, default 4, mtp 4, plain 0); `gate-spec-hybrid-arbiter.sh` PASS 12/12 (code `d1f6b1929be4` x1.088, prose `047d6a43c185` x1.102, recall `9d914f47aebb` x0.997, census `skipped=12 mtp_wins=91 ngram_wins=6`); `gate-mtp-dev-rows.sh` PASS (`ef279d67a708`, acceptance 84/126 both, h_nextn yes/no); `gate-moe-residency-repro.sh --quick` PASS (claim 4/4 `86b796d314e3`, rows-host 4/4, pressure/trigger agree, evictions 9153, acceptance 0.68836); `gate-spec-ckpt-device.sh` PASS (device arm 18 created / 5 restored, host same text/drafts, `-nkvo` host with its reason); coherence Qwen3.5-4B Q8_0 n24 `111 chars sha=7e6229b260f6` on 1 GPU and 3-GPU `-sm tensor`; MTP four-axis Protocol A on Qwen3.6-35B-A3B UD-Q4_K_M 1 GPU (`-n 3000`, `draft-mtp n3`, pins) `none == draft-mtp` all axes (R `9416 9fb18591ceb1` acc 0.80227, P `5678 3a40aac83d3b` 0.75637, C `12771 f8763d74aa88` 0.88649, K `2173 b99f18798b64` 0.98148); `llama-batched-bench -npp 16 -ntg 32 -npl 1,4,8` on Qwen3.8-27B Q8_0 3-GPU tensor rc 0 (TG 23.03 / 83.08 / 140.27 t/s); cross-arch carrier builds (`all` + `test-spec-type-exclusion`) rc 0 and coherence on gfx1100 (`fingon`, 9B `116 chars sha=0fcee4c7c9cb`) and gfx1151 (`halo`, 4B `111 chars sha=7e6229b260f6`); GPU journal clean since 07:45 and every gate log clean; `gate-optional-build.sh` SKIP (no optional artifacts).

**Records.**  `release.json` `v20-6a72ead81-r624` (base `6a72ead81`, 20 official + 1 temporary = 21 default blocks, tree `95bc61362b25be8df27f7e9de50dc9046c5c452d`, derived tip `aedaa5fce`); `patches/README.md` 261224.007; `INVARIANTS.md` r624; `GREEDY-PURITY.md` §129; `DIAGNOSTIC.md` §3; `ENVIRONMENT.md` §3; `CONTRIBUTORS.md`; `benchmarks/2026-12-24-pr626-ngram-mod-rollback.md`; `archive/work/pr-626-ngram-mod-rollback-r618/`; block `0014`.

## 261224.006 (r623) -- release actions: tag/push, fork refresh, PR #624 commented and closed; container publish on the radiance worker owed

**Release.**  `release.json` records `v20-6a72ead81-r623` (base `6a72ead81`, 20 official + 1 temporary = 21 default
blocks, tree `099216eaa4720b28f0ccb8eb922aa979c7df0688`, derived tip `197522eae`).  Release commit
`789221b78a3d366d34f34ba70b36f4fbb8d6b56b` on `main` tagged annotated `v20-6a72ead81-r623` (tag object
`7752d5f0bc20ddb6e4b68313aa149dc661d4bb3f`) and pushed to `origin main` + tag.  Tag-triggered `Release patch set`
run `51590296174` completed `success`; the two `Validate delivery set` runs (`51590296325` tag, `51590291248` main)
were `in_progress` at record time.

**Fork refresh.**  `scripts/fork-refresh.sh --push --yes`: strict 21/21 apply at base `6a72ead81`, tree
`099216eaa4720b28f0ccb8eb922aa979c7df0688` match, applied tip `197522eae` == `release.json.tip`, force-with-lease
push to `git@github.com:stew675/llama.cpp.git` at `197522eae8f1936832b29d87fa432398d26f4fff` (`gh api
repos/stew675/llama.cpp/branches/rdna-boosts` reads the same SHA and tree `099216eaa4720b28f0ccb8eb922aa979c7df0688`).

**PR close-out.**  Comment posted to PR #624 (issue comment `8033747029`) with the integration notes, the two
adaptations (hub-header comment churn dropped, offline planner test added), the claim check (Chinese fix reproduced,
English/code tradeoff quantified, Han-CJK scope limitation) and the Linux/cross-arch validation; the PR was closed
as promoted on the delivery repo.

**Containers (owed).**  `scripts/build-containers.sh --verify-only` run after the tag reported the r623 tags
`MISSING` (`3 missing, 0 stale, 0 module-coverage, 3/6 present`); the off-host radiance worker watcher polls every
~10 min and had not yet built this tag.  No full container build was run on the primary box; `--verify-only` remains
owed once the worker reports the image pushed.

## 261224.005 (r623) -- PR #624 accepted and folded (blocks `0012` + `0013` + `0017` + `0019`): script-balanced multilingual `--spec-draft-mtp-vocab` subset; release `v20-6a72ead81-r623` prepared (not tagged/pushed)

**Assessment (PR #624, `@zhq445078388`, base r617, folded on the r622 tree).**  Mechanism sound and claims substantially
accurate.  New pure planner `src/llama-mtp-vocab-plan.h`: on an untrimmed head the `--spec-draft-mtp-vocab N` subset
is script-balanced — control/user-defined + byte tokens first, then ASCII/Latin 50 %, CJK 45 %, other 5 % in ascending
token-id order — with `LLAMA_MTP_VOCAB_BALANCED=0` restoring the legacy `id < N` prefix and a no-CJK vocabulary
degrading to legacy automatically; the `d2t`-trimmed arm is unchanged, the cache key is `(n_keep, balanced, buft)`,
and scattered row copies gather through one `ggml_backend_tensor_get_n` call.  **Measured on Linux gfx1201 / ROCm 10.2
(Qwen3.8-27B UD-Q4_K_XL, 1 GPU, `GGML_CUDA_SLAB=0`, `-fa on -c 4096 -t 8 -n 128 --seed 42 --temp 0 --spec-type
draft-mtp --spec-draft-n-max 4`; full record `benchmarks/2026-12-24-pr624-mtp-balanced-vocab.md`):** at `N = 98,304`
the Qwen3.8 tokenizer (140,071 ASCII / 55,571 CJK / 52,146 other / 289 fixed) gives Chinese prompt OOV 0/52 balanced vs
18/52 legacy (0 vs 1 fallback flips) and 59.2 t/s balanced vs 54.8 legacy-fallback / 54.6 full (+8.4 % vs full);
English prompt OOV 2/39 (5.1 %) vs 0/39 legacy, acceptance 0.494 vs 0.531 legacy (0.551 full), 65.5 t/s vs 69.0
legacy / 64.5 full; prose/code-python/recall OOV 4.6/3.4/2.0 % vs 0.2/0.0/0.2 % legacy, and at `N = 65,536` prose
last-64 OOV 8/64 (12.5 %) trips the fallback where legacy does not — the PR's own English caveat reproduces.  Greedy
text identical across all arms per prompt (English `580 chars sha=f5774d6b41f9`, Chinese `219 chars
sha=6f30f48edf44`); the contributor's Windows 11 / 2x R9700 Flash-Next Q4_0 head arms (−25.7 % draft time, +0.36 %
net TG, Chinese fallback 4/4 -> 0/4 at 81,920) remain theirs.  The balance is a Han-CJK fix, not general multilingual
(kana/Hangul/Cyrillic stay in the 5 % other bucket and still fall back in both arms).  **Adaptations:** dropped two
comment-only hub-header edits (`include/llama.h`, `common/common.h`) for `check-hub-header-churn.py`; added offline
`tests/test-mtp-vocab-plan.cpp` (the PR's standalone planner test was not shipped) and registered it in ctest;
extended `tests/test-mtp-draft-vocab.cpp` for both modes; folded by line ownership into blocks `0012` (new header +
`src/llama-model.cpp`), `0013` (tests + CMake), `0017` (`common/arg.cpp` help) and `0019` (regenerated READMEs); no
block added/renumbered/retired; documented `LLAMA_MTP_VOCAB_BALANCED` in `DIAGNOSTIC.md` §3 / `ENVIRONMENT.md` §3;
credit in `CONTRIBUTORS.md` (`register`); archived submission under
`archive/work/pr-624-mtp-balanced-multilingual-draft-vocab-r617/`.

**Validation (tree `099216eaa4720b28f0ccb8eb922aa979c7df0688`, derived tip `197522eae`, release
`v20-6a72ead81-r623`; local gfx1201 / ROCm 10.2 unless noted).**  `validate-set.sh` PASS (strict 21/21, tree match,
closure 7 within ratchet 32, block syntax 63, rung 0 unexplained / 0 moved / 1 new env, hub churn 0, credit 0 debt,
check 14 OK); whole-set `all` build rc 0; `test-mtp-vocab-plan` PASS; `test-mtp-draft-vocab` PASS (58 OK rows, both
modes, 0 mismatches); `check-shlib-symbols.sh` 16/16; `check-gen-docs.sh` OK; `check-offline-tests.sh` PASS (4
environment-exempt); canonical `gate-prefill-logits.sh` **0.000000 / 100.000 %**; `gate-spec-purity.sh --no-probe
--no-four-axis` PASS (q8_0 `7faa30b876f7`, bf16 `9fde951db8b9`); `gate-mtp-dev-rows.sh` PASS (`ef279d67a708`,
acceptance 84/126 both); `gate-moe-residency-repro.sh --quick` PASS (claim 4/4 `86b796d314e3`, rows-host 4/4,
evictions 9148, acceptance 0.68836); MTP four-axis Protocol A on Qwen3.6-35B-A3B UD-Q4_K_M 1 GPU (`-n 3000`,
`draft-mtp n3`, pins `ROCBLAS_USE_HIPBLASLT=0 MOE_EXPERT_HEATMAP=load`) `none == draft-mtp` all axes (R `9416
9fb18591ceb1`, P `5678 3a40aac83d3b`, C `12771 f8763d74aa88`, K `2173 b99f18798b64`); `llama-batched-bench -npp 16
-ntg 32 -npl 1,4,8` on Qwen3.8-27B Q8_0 3-GPU tensor rc 0 (TG 31.93 / 137.61 / 235.54 t/s); coherence Qwen3.5-4B
Q8_0 n24 `111 chars sha=7e6229b260f6` on 1 GPU and 3-GPU tensor; cross-arch carrier build + `test-mtp-vocab-plan`
PASS and coherence on gfx1100 (`fingon`, 9B `116 chars sha=0fcee4c7c9cb`) and gfx1151 (`halo`, 4B `111 chars
sha=7e6229b260f6`); GPU journal clean since `2026-12-24 06:40:00`; `gate-optional-build.sh` SKIP.

**Records.**  `patches/README.md` 261224.005; `INVARIANTS.md` r623 (plus r447/r464 wording); `CONTRIBUTORS.md`;
`DIAGNOSTIC.md` §3; `ENVIRONMENT.md` §3; `benchmarks/mtp-adaptive-methodology.md`; `MANIFESTS.md` gate row 12/13/17;
`benchmarks/2026-12-24-pr624-mtp-balanced-vocab.md`; `archive/work/pr-624-mtp-balanced-multilingual-draft-vocab-r617/`;
blocks `0012` / `0013` / `0017` / `0019`; `wip/CAMPAIGNS.md`; `release.json` `v20-6a72ead81-r623` prepared.

## 261224.004 (r622) -- release actions: tag/push, fork refresh, PR #623 commented and closed; container publish on the radiance worker owed

**Release.**  `release.json` records `v20-6a72ead81-r622` (base `6a72ead81`, 20 official + 1 temporary = 21 default
blocks, tree `6cd9b357f7e30415dd4e595b8da8dc8bc50caa4a`, derived tip `527d029b7`).  Release commit
`49c61167d556c5c535c5f070894904dd1f98c5ed` on `main` tagged annotated `v20-6a72ead81-r622` (tag object
`81fbf7875cc03c80991ce28e1adb9c029a67347c`) and pushed to `origin main` + tag.  Tag-triggered `Release patch set`
run `51585381465` completed `success`; the two `Validate delivery set` runs (`51585381348` main, `51585381436` tag)
were `in_progress` at record time.

**Fork refresh.**  `scripts/fork-refresh.sh --push --yes`: strict 21/21 apply at base `6a72ead81`, tree
`6cd9b357f7e30415dd4e595b8da8dc8bc50caa4a` match, applied tip `527d029b7` == `release.json.tip`, force-with-lease
push to `git@github.com:stew675/llama.cpp.git` at `527d029b778493bbfabf124c381b70a72d7cc0a9` (`gh api
repos/stew675/llama.cpp/branches/rdna-boosts` reads the same SHA and tree `6cd9b357f7e30415dd4e595b8da8dc8bc50caa4a`).

**PR close-out.**  Comment posted to PR #623 (issue comment `8032953690`) with the integration notes, the three
adaptations, block placement (`0001`/`0013`/`0016`), Linux validation and the Windows-claims scope; the PR was closed
as promoted on the delivery repo.

**Containers (owed).**  `scripts/build-containers.sh --verify-only` run after the tag reported the r622 tags
`MISSING` (`3 missing, 0 stale, 0 module-coverage, 3/6 present`); the off-host radiance worker watcher polls every
~10 min and had not yet built this tag.  No full container build was run on the primary box; `--verify-only` remains
owed once the worker reports the image pushed.

## 261224.003 (r622) -- PR #623 accepted and folded (blocks `0001` + `0013` + `0016`): decode graph-cache retention, M4-D device `h_nextn` ping-pong and exact greedy device argmax; release `v20-6a72ead81-r622` prepared

**Assessment (PR #623, `@zhq445078388`, base r617, folded on the r621 tree).**  Sound and accurate on the mechanism.
The three commits are self-contained: (1) decode graph retention — buffer-handle-free node match with per-node buffer
type/usage/nullness metadata, full node/source structural key, 256-entry LRU map cap (`graph-cache-lru.h`), plain
`cudaFree` graph memory generation, multi-token width test before the key; (2) M4-D device-resident 2-slot `h_nextn`
ping-pong with Meta-wrapper compatibility for `-sm tensor`; (3) MTP-CHAIN Phase 1 exact 0-ULP greedy device argmax
(`mtp-greedy.cu`, mapped pinned host poll, multi-lane `-sm tensor` merge, host raw-logits fallback).  The PR's Windows
11 / 2x R9700 arms remain theirs; Linux gfx1201 / ROCm 10.2 validation was completed here.  **Adaptations:** M4-D log
line renamed to `M4-D draft ping-pong buffer size` because the old `... h_nextn buffer size` substring made
`gate-mtp-dev-rows.sh` read the draft ping-pong buffer as the target `h_nextn` buffer on its host arm (initial gate
FAIL, then PASS); single-device fast-greedy path now explicitly declines views, non-contiguous and multi-row logits
to match the PR README; `temp` eligibility is `temp <= 0.0f` (NaN excluded); added offline
`tests/test-mtp-helpers.cpp`.  Folded by line ownership into blocks `0001` (`graph-cache-lru.h`, `graph.cuh`), `0013`
(`common/speculative.cpp`, `mtp-greedy.{cu,cuh}`, `llama-mtp-helpers.h`, MTP `llama-context`/`llama-graph`/`llama-ext`
hunks, test) and `0016` (`ggml-cuda.cu` retention hunks + greedy include/proc-address exposure); no block
added/renumbered/retired.  `DIAGNOSTIC.md` §3/§7.4 and `ENVIRONMENT.md` §3/§7.4 document the five new env vars
(`GGML_CUDA_GRAPH_IGNORE_BUFFER`, `GGML_CUDA_GRAPH_KEY_SHAPE`, `GGML_CUDA_GRAPH_MAX_ENTRIES`,
`LLAMA_MTP_DRAFT_DEV_H`, `LLAMA_MTP_DEV_GREEDY`); credit in `CONTRIBUTORS.md` (`register`); submission archived under
`archive/work/pr-623-mtp-graph-retention-device-h-greedy-argmax-r617/` with `RESOLUTION.md`.

**Measured / validated (tree `6cd9b357f7e30415dd4e595b8da8dc8bc50caa4a`, derived tip `527d029b7`, release
`v20-6a72ead81-r622`; local gfx1201 / ROCm 10.2 unless noted; full record
`benchmarks/2026-12-24-pr623-mtp-graph-retention.md`).**  Default vs `LLAMA_MTP_DRAFT_DEV_H=0 LLAMA_MTP_DEV_GREEDY=0`
greedy text and acceptance identical: Qwen3.5-4B Q8_0 1/2/3-device `220 chars sha=6ff72e08d38b`, acceptance 33/40;
Flash-Next GSQ-RCO-IQ3_S + shared Q4_K_M MTP 3-device `-sm tensor` `89 chars sha=b564304f8c3d`, acceptance 4/7;
Qwen3.8-27B UD-Q4_K_XL 2-GPU layer `530 chars sha=28197357bdb6` / 3-GPU tensor `534 chars sha=7b54a1ae72b3`; M4-D
and greedy censuses active (1/2/3 lanes) and `--spec-draft-mtp-vocab 4096` / `p_min 0.5` preserve acceptance 23/24.
2-slot server smoke (`-np 2 --kv-unified`, MTP) M4-D buffer 4 rows, both requests complete.  Local llama-cli A/B on
27B was flat within single-run noise (2-GPU layer 53.8 vs 53.4 t/s, 3-GPU tensor 90.7 vs 91.4 t/s).  `validate-set.sh`
PASS (strict 21/21, tree match, closure 6 within ratchet 32, block syntax 63, rung 0 unexplained / 0 moved / 6 new
envs, hub churn 1 code header `src/llama-graph.h`, credit 0 debt, check 14 OK); whole-set `all` build rc 0;
`test-mtp-helpers` PASS (ROCm and CPU); `check-shlib-symbols.sh` 16/16; `check-gen-docs.sh` OK;
`check-offline-tests.sh` PASS (4 environment-exempt); canonical `gate-prefill-logits.sh` **0.000000 / 100.000 %**;
`gate-meta-slot.sh` PASS (`568 chars sha=50ef4385ff0b`, non-vacuity `547 chars sha=a3165603391a`);
`gate-mtp-dev-rows.sh` PASS (`ef279d67a708`, acceptance 84/126 both); `gate-graph-replay-width.sh` PASS;
`gate-spec-purity.sh --no-probe --no-four-axis` PASS (q8_0 `7faa30b876f7`, bf16 `9fde951db8b9`);
`gate-moe-residency-repro.sh --quick` PASS (claim 4/4 `86b796d314e3`, rows-host 4/4, evictions 9158, acceptance
0.68836); MTP four-axis Protocol A on Qwen3.6-35B-A3B UD-Q4_K_M 1 GPU `none == draft-mtp` all axes (R
`9fb18591ceb1`, P `3a40aac83d3b`, C `f8763d74aa88`, K `b99f18798b64`); `llama-batched-bench -npl 1,4,8` rc 0 (TG
32.53 / 136.75 / 236.15 t/s); coherence Qwen3.5-4B Q8_0 n24 `111 chars sha=7e6229b260f6` on 1 GPU and 3-GPU tensor;
cross-arch carrier builds rc 0 with `test-mtp-helpers` PASS on gfx1100 (`fingon`, 9B `116 chars sha=0fcee4c7c9cb`)
and gfx1151 (`halo`, 4B `111 chars sha=7e6229b260f6`); GPU journal clean; `gate-optional-build.sh` SKIP.

**Records.**  `patches/README.md` 261224.002; `INVARIANTS.md` r622; `CONTRIBUTORS.md`;
`DIAGNOSTIC.md` §3/§7.4; `ENVIRONMENT.md` §3/§7.4; `benchmarks/2026-12-24-pr623-mtp-graph-retention.md`;
`archive/work/pr-623-mtp-graph-retention-device-h-greedy-argmax-r617/` (+ `RESOLUTION.md`); blocks
`0001` / `0013` / `0016`; `release.json` `v20-6a72ead81-r622` prepared.

## 261224.002 (r621) -- release actions: tag/push, GitHub Release assets and workflows success, fork refresh; container publish on the radiance worker owed

**Release.**  `release.json` records `v20-6a72ead81-r621` (base `6a72ead81`, 20 official + 1 temporary = 21 default
blocks, tree `8746dfea1a345ae7570a31962d75c3b7a3eabad2`, derived tip `e2a313ac7`).  Release commit
`fe342133e87eb89ec3211846b9377314e196c311` on `main` tagged annotated `v20-6a72ead81-r621` (tag object
`0968da9f890b8b476e312c380699239cf1daea97`) and pushed to `origin main` + tag.  Tag-triggered `Release patch set`
run `51576173863` completed `success`; both `Validate delivery set` runs (`51576173881` tag, `51576171005` main)
completed `success`.  GitHub Release `rdna-boosts v20-6a72ead81-r621` (not a draft) carries `patches.tar.gz`
(`sha256:9c8a95addb23193f68d2153297ec0f4db5d88427aa8402905cd8e2a747a35e6c`), `rdna-boosts-all.patch`
(`sha256:9bef935bb181c7c9fd7906eba1a0e577e7785db86ace411641019dfbb039bc55`), `release.json`
(`sha256:eaf2ff34bfc18d5b2c6d1ed5030afe508bef6da42d467867d61f1e592122071d`) and `SHA256SUMS`
(`sha256:f27ece71c72179c4bb4912b8eecea963744d11298a75b56463e39da00cbc297b`).

**Fork refresh.**  `scripts/fork-refresh.sh --push --yes`: strict 21/21 apply at base `6a72ead81`, tree
`8746dfea1a345ae7570a31962d75c3b7a3eabad2` match, applied tip `e2a313ac7` == `release.json.tip`, force-with-lease
push to `git@github.com:stew675/llama.cpp.git` at `e2a313ac7b9337a298b56bf9001f4f3f508bb56c` (`gh api
repos/stew675/llama.cpp/branches/rdna-boosts` reads the same SHA and tree `8746dfea1a345ae7570a31962d75c3b7a3eabad2`).

**Containers (owed).**  `scripts/build-containers.sh --verify-only` run after the tag reported the r621 tags
`MISSING` (`3 missing, 0 stale, 0 module-coverage, 3/6 present`); the off-host radiance worker watcher polls every
~10 min and had not yet built this tag.  No full container build was run on the primary box; `--verify-only`
remains owed once the worker reports the image pushed.

## 261224.001 (r621) -- RDNA3.5-scoped NemoChonk/MXFP4 optimization pass: dense exact k-quant INT8-WMMA, routed MXFP4, fused FFN activation/Q8_1 cache; Q6_K capped to the stock-MMQ domain; TODO #496 filed; release `v20-6a72ead81-r621` prepared (not tagged/pushed)

**Scope and rebase.**  Rebased the in-progress MXFP4/activation prototype onto r620 (`6a72ead81` base, release
`v20-6a72ead81-r620`) and cut it as r621, **RDNA3.5 (`gfx1151`) only**: every new runtime path checks
`GGML_CUDA_CC_IS_RDNA3_5`, and RDNA3_0/RDNA4 are deliberately left to the new follow-up **`TODO` #496** (extend the
sequence to RDNA3 + RDNA4 using r621 as the guide).  No new block: folded by line ownership into existing blocks
`0006` (dense k-quant/routed MXFP4/FFN-q8_1 kernels + predicates in `mmb.cu`, `mmb.cuh`, `unary.cu` `ffn_act_f32`),
`0007` (`unary.cuh`), `0012` (routed MXFP4 eligibility/launch in `mmb.cu`) and `0016`
(`ggml-cuda-try-fuse.cu` FFN activation matcher + dispatcher hook).  Release tree
`8746dfea1a345ae7570a31962d75c3b7a3eabad2`, derived tip `e2a313ac7`; `release.json` rewritten by
`make-release.sh` and patches by `make-patches.sh`.

**What it carries.**  (1) Dense exact per-32 `Q8_1 x Q4_K/Q5_K/Q6_K` INT8-WMMA (`mmb_kquant_exact_gemm_kernel`,
`GGML_CUDA_MMB_KQUANT_I8` default ON, `_MIN_T` 128) with the per-graph activation cache (`DS4` for Q4_K/Q5_K,
`D4` for Q6_K) on RDNA3.5.  (2) Routed MXFP4 exact per-32 INT8-WMMA (`mmb_routed_exact_gemm_kernel` WTYPE 2,
doubled-E2M1 LUT, per-32 E8M0 scales; routed MMB predicates accept MXFP4 on RDNA3.5 only; existing
`GGML_CUDA_MMB_ROUTED` switch).  (3) Fused FFN activation `SCALE -> TANH -> SCALE -> RELU -> SQR`:
`ffn_act_f32_kernel` (`GGML_CUDA_FFN_ACT_F32` default ON) and `mmb_ffn_act_q8_1_kernel<DS4>`
(`GGML_CUDA_MMB_FFN_ACT_Q8_1` default ON), the latter also writing the downstream matmul's per-32 `Q8_1` cache
and skipping the F32 output when that matmul is its sole data consumer.  New env vars documented in
`ENVIRONMENT.md` §10.10 / `DIAGNOSTIC.md` §10.11 and registered exact in `scripts/numeric-defaults.tsv`.

**Finding that changed the default (Q6_K stock-family cutoff).**  On RDNA3.5 `ggml_cuda_should_use_mmq()` sends
dense Q6_K to the higher-precision dequant + rocBLAS family for `ne11 > 256` (Q4_K/Q5_K stay on MMQ at every
width).  Running the per-32 INT8-WMMA arm on Q6_K at `-ub 2048` therefore replaces rocBLAS with a lossy family:
gate A/B reads **0.001046 / 98.382 %** on `Qwen3.5-9B-Q6_K` (`-ctx 512/chunks 8/ub 2048`, base PPL 8.4679) and
**0.003378 / 96.814 %** on NemoChonk Q4_K_M (`-ub 2048`, base PPL 6.4721), below the 98 % default-on floor.
The arm now declines Q6_K for `T > 256` and keeps stock rocBLAS there; where stock is MMQ (`-ub 256`) the point
reads **0.000000 / 100.000 %** vs `GGML_CUDA_MMB_KQUANT_I8=0`.  This is the one finding from the pass that
required a code change before shipping; the alternative (a default-on family-switch exception or an opt-in
large-T Q6_K arm) was not taken.

**Measured evidence (`benchmarks/2026-12-24-r621-gfx1151-nemochonk.md`, Linux gfx1151 / ROCm 10.2, pins
`ROCBLAS_USE_HIPBLASLT=0 MOE_EXPERT_HEATMAP=load`).**  Same-build `llama-bench` A/B (`-b 2048 -ub 2048 -p
512,2048 -n 128 -r 2`): original MXFP4 pp512/pp2048 940.88 -> **1046.78 (+11.3 %)** / 1044.65 -> **1203.04
(+15.2 %)**, tg128 31.66 -> 31.79; Q4_K_M 894.83 -> **957.65 (+7.0 %)** / 1016.97 -> **1113.85 (+9.5 %)**, tg128
41.35 -> 41.61.  Greedy default == all kill-switches off: original MXFP4 `847 chars sha=1d65b29149ae`, Q4_K_M
`844 chars sha=9ee6d8649b13`, Q5_K_M `798 chars sha=b6b73e1f2ff6`, Q6_K `851 chars sha=7edaed14a553`.  Prefill-logit:
original MXFP4 vs `GGML_CUDA_MMB_ROUTED=0` **-0.000000 / 100.000 %** (base PPL 6.4123) and vs the FFN pair off
**-0.000000 / 100.000 %**; Q4_K_M vs `GGML_CUDA_MMB_KQUANT_I8=0` and vs the FFN pair off **-0.000012 /
100.000 %** each (base PPL 6.4721; the NemoChonk MoE gate's logit-file floor — identical arms read the same);
canonical `gate-prefill-logits.sh` PASS **0.000654 / 98.833 %** against the pre-existing gfx1151 27B Q8_0 base.

**Validation (tree `8746dfea1a345ae7570a31962d75c3b7a3eabad2`, derived tip `e2a313ac7`).**  `scripts/validate-set.sh`
PASS (strict 21/21, tree match, closure 4 within ratchet 32, block syntax 63, rung 0 unexplained / 4 new env vars,
hub churn 0, credit 0 debt, check 14 OK); whole-set `all` build rc 0; `check-shlib-symbols.sh` 16/16;
`check-gen-docs.sh` OK; `check-offline-tests.sh` PASS (4 environment-exempt); `check-windows-portability.sh`,
`check-windows-paths.sh`, `check-system-headers.py`, `check-macro-brace-init.py`, `check-tree-hygiene.sh` clean;
`test-backend-ops test -o MUL_MAT` **3268/3268** and `-o MUL_MAT_ID` **1793/1793**; `check-numeric-policy.py` OK
(23 rows); GPU journal clean over the gate windows.  Not run here: `gate-nemochonk-tensor-split.sh` (gate 74
requires 2-3 gfx1201 devices and RDNA4-specific folds); RDNA3_0/RDNA4 validation is `TODO` #496 / out of scope.
Container image publish remains the off-host radiance worker's job after a tag (`--verify-only` owed once tagged).

**Records.**  `TODO.md` #496 (row + detail section; next free #497); `patches/README.md` 261224.001;
`INVARIANTS.md` r621; `ENVIRONMENT.md` §10.10; `DIAGNOSTIC.md` §10.11; `scripts/numeric-defaults.tsv`;
`benchmarks/2026-12-24-r621-gfx1151-nemochonk.md`; block commits `0006`/`0007`/`0012`/`0016`; `release.json`
`v20-6a72ead81-r621`; `archive/worklog/WORKLOG-20261223.md` (2026-12-23 roll-over).

## Archive index — days before today

| day | entries | ids | file |
|---:|---:|---|---|
| 2026-12-23 | 33 | `261223.001-261223.033` | [`WORKLOG-20261223.md`](archive/worklog/WORKLOG-20261223.md) |
| 2026-12-22 | 45 | `261222.001-261222.045` | [`WORKLOG-20261222.md`](archive/worklog/WORKLOG-20261222.md) |
| 2026-12-21 | 38 | `261221.001-261221.038` | [`WORKLOG-20261221.md`](archive/worklog/WORKLOG-20261221.md) |
| 2026-12-20 | 13 | `261220.001-261220.013` | [`WORKLOG-20261220.md`](archive/worklog/WORKLOG-20261220.md) |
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
