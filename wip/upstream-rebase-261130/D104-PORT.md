# D104 — the port (option 1: union on upstream's typed-FA mechanism)

**Decision.** The maintainer, 2026-11-30: **option 1** — take upstream `94a1e4b72`'s typed-instance *mechanism*
and re-express the delivery's FA behaviour **inside** it.  The other four options are recorded (not taken) in
`DECISIONS.md` §"D104 — the STOP, characterised".

**What "the port" means mechanically, and why a whole-file starting point is not a replacement here.**  Upstream's
commit is a *rewrite* of the shared FA headers, so the resolution is not a per-region choice: for
`fattn-common.cuh`, `fattn-tile.cuh`, `fattn-mma-f16.cuh`, `fattn-vec.cuh` the port starts from upstream's
post-refactor text and **re-applies the delivery's mechanisms one at a time**, each enumerated below with where it
lands.  That re-expression — not the copy — is the deliverable, and it is judged by instruments that can see a
replacement: `preserve.py` (names), the **134-shape FA perf matrix** (T-30's class), the 7581-case FA correctness
matrix, `gate-prefill-logits.sh`, and same-seed text.

**Reference baselines, recorded on `2ab780e9b` (the pre-merge tip = the r383 FA structure) before the merge:**

| what | file |
|---|---|
| `test-backend-ops perf -o FLASH_ATTN_EXT -b ROCm0 -p 'hsk=(128\|256),hsv=(128\|256),nh=(8\|2)'` (134 shapes) | `~/.cache/rdna-boosts/gates/a159/fa134-baseline-2ab780e9b.txt` |
| `test-backend-ops -o FLASH_ATTN_EXT -b ROCm0` (correctness, 7581/7581 passed) | `~/.cache/rdna-boosts/gates/a159/fa-correctness-baseline-2ab780e9b.txt` |

## The delivery's FA surface that must survive — the checklist

Status per mechanism: `TODO` / `DONE <where>` / `DROPPED <decision>`.

### `fattn-common.cuh` (delivery delta +1471 lines)
| # | mechanism | status |
|---|---|---|
| C1 | `fattn_kq_group_masked` + `kq_derived_t` (the derived KQ mask, D101's `src[8..10]`) | TODO |
| C2 | `fattn_kv_native_t` + the native-K/V staging types (q8_0 / bf16 / q4_* chunk paths) | TODO |
| C3 | `ggml_cuda_fattn_convert_q8_0_chunk`, `..._dequantize_{q4_0,q4_1,q5_0,q5_1,q8_0,iq4_nl}_chunk`, `..._load_q8_0_chunk`, `ggml_cuda_fattn_q8_0_chunk_raw` (the F16-staging arena's chunk converters) | TODO |
| C4 | `vec_dot_fattn_vec_KQ_iq4_nl` + `dequantize_V_iq4_nl` (IQ4_NL native K/V) | TODO |
| C5 | env: `GGML_CUDA_FA_BAND_SKIP`, `GGML_CUDA_FA_COMBINE_Q8`, `GGML_CUDA_FA_MASK_SKIP`, `GGML_CUDA_FA_SPLIT_CONST`, `GGML_CUDA_FA_STAGE_CHUNK`, `GGML_CUDA_FA_STAGE_CHUNK_DEBUG` | TODO |
| C6 | the delivery's `launch_fattn` contract (force_split pin, the staging arena, per-launch `n_kv_max`) | TODO |

### `fattn-tile.cuh` / `fattn-tile.cu` (delivery delta +996 / +55)
| # | mechanism | status |
|---|---|---|
| T1 | `DECL_FATTN_TILE_CASE_TYPE` / `EXTERN_DECL_FATTN_TILE_CASE_TYPE` (the delivery's per-(DKQ,DV,**type**) instance form) → re-expressed as upstream's typed instances | TODO |
| T2 | `ggml_cuda_flash_attn_ext_tile_case_type` (host-side runtime K/V type switch) → replaced by typed instance dispatch | TODO |
| T3 | `flash_attn_tile_load_tile` / `_native` + `flash_attn_tile_rescale_VKQ` (the tile loader split) | TODO |
| T4 | `GGML_HIP_FA_TILE_GQA6_FOLD` + `fattn-tile-gqa6-fold.cuh` as its own instantiation (`ncols2 = 8`) + `ggml_cuda_flash_attn_ext_tile_gqa6_fold_case` | TODO |
| T5 | `GGML_CUDA_FATTN_TILE_Q_GLOBAL` (the `q_global` tile path, T-37's RDNA2 guard) | TODO |

### `fattn-mma-f16.cuh` (delivery delta +1394)
| # | mechanism | status |
|---|---|---|
| M1 | **T-30**: the two-instantiation loader — dense arm inline/select-free + `flash_attn_ext_f16_load_tile_rows` `__noinline__` | TODO |
| M2 | `flash_attn_ext_f16_load_tile_native` / `_bf16` (native BF16 + quantized K/V loads, T-32) | TODO |
| M3 | the RDNA band: `flash_attn_ext_f16_band_stage`, `..._band_fetch`, `flash_attn_ext_f16_band_batch`, the fetch-ahead ring, `parallel_blocks` split | TODO |
| M4 | `GGML_CUDA_FATTN_MMA_NATIVE_ARM`, `GGML_CUDA_FATTN_MMA_SCHED_FENCE` | TODO |
| M5 | the config tables (`ggml_cuda_fattn_mma_get_config_rdna*`), the band/wide cases `DECL_FATTN_MMA_F16_BAND_{WIDE_,}FETCH_AHEAD`, `DECL_FATTN_MMA_F16_BAND_WIDE_CASE` | TODO |
| M6 | `flash_attn_ext_f16_iter_barrier` (the multi-lane barrier) | TODO |

### `fattn.cu` (delivery delta +370)
| # | mechanism | status |
|---|---|---|
| D1 | `ggml_cuda_get_best_fattn_kernel` + the `kv_rows` (unified-KV) branch, `LLAMA_KV_ROWS_DISABLE` (opt-in since r359) | TODO |
| D2 | the band predicates / dispatch: `GGML_CUDA_FA_WMMA_256`, `GGML_CUDA_FA_WMMA_MAX_HEAD`, `GGML_CUDA_FA_RDNA3_WMMA_512`, `GGML_CUDA_FA_RDNA4_GQA_STOCK`, `GGML_HIP_FA_BAND_WIDE` | TODO |
| D3 | `GGML_CUDA_FA_KQ_BLOCKS_{REUSE,CENSUS}` + `fattn_kq_blocks_reuse_on`, `ggml_cuda_fattn_kq_blocks_free` | TODO |
| D4 | `ggml_cuda_fattn_new_graph_eval` + `ggml_cuda_fattn_kv_pair_native_host_install` (the per-graph staging ownership) | TODO |

### build plumbing
| # | mechanism | status |
|---|---|---|
| B1 | `generate_cu_files.py`: `TYPES_KV += IQ4_NL`, the per-type tile/mma forms, GQA-6 fold, band fetch-ahead/wide, MMQ gate types | TODO |
| B2 | `ggml/src/ggml-cuda/CMakeLists.txt`: the delivery's `FA_QUANTS`-related additions (+6) | TODO |
| B3 | `ggml/src/ggml-hip/CMakeLists.txt` (+26) and `ggml/cmake/common.cmake` (−1/+1): the VGPR/`-mllvm` plumbing | TODO |
| B4 | the 299 instance files → **regenerated** from the ported generator (T-8: never hand-merged) | TODO |

## Method (per file)

1. Take upstream's post-refactor text as the base.
2. Walk the delivery's `919794500..carry` diff for that file hunk by hunk, and place each mechanism from the
   checklist, reading the *delivery's* code as the reference (not from memory).
3. `grep` each relocated symbol back in by name (T-4), and read each region to its closing brace (r385 item 1).
4. Build after each file that a delivery-owned function lives in (r385 item 4).
5. At the end: `preserve.py`, the 134-shape A/B, the correctness matrix, `gate-prefill-logits.sh`, text arms.

## The port's stage plan (branch `rebase-261130/d104-port`, cut from `2ab780e9b`)

`carry` stays at **`2ab780e9b`** (green) until the port builds and passes its instruments.  The port is committed
as stages on `rebase-261130/d104-port`; the ladder's merge (`git merge --no-ff 94a1e4b72` into that branch, with
the finished port tree as the resolution) is the LAST step, so no half-resolved merge is ever left behind.

| stage | scope | state |
|---|---|---|
| **S1 build plumbing** | `ggml/cmake/common.cmake` (`ggml_cuda_fattn_instances` + the delivery's `iq4_nl` in `FA_TYPES` + a `fattn-mma-f16-band-*` glob), `ggml/src/ggml-hip/CMakeLists.txt`, `ggml/src/ggml-cuda/CMakeLists.txt` | **done** |
| **S2 generator** | `generate_cu_files.py`: upstream's typed form + the delivery's extra types and its band/wide/GQA-6 additions | **done** — 81 tile TUs (typed pairs, all head sizes), 81 vec, 162 mma + band (runtime-typed), the GQA-6 fold; committed as `c1c1fc5d9` |
| **S3 `fattn-common.cuh`** | upstream's `flash_attn_load_tile_impl` matrix as the base; re-home C1-C6 | TODO |
| **S4 `fattn-vec.cuh`** | the delivery's 12-line delta | TODO |
| **S5 tile family** | `fattn-tile.cuh`/`.cu`: typed cases, GQA-6 fold, the tile loader split, `q_global` | TODO |
| **S6 mma family** | `fattn-mma-f16.cuh`: T-30's two-loader, the native-KV arms, the band | TODO |
| **S7 dispatcher** | `fattn.cu`: `ggml_cuda_get_best_fattn_kernel`, the band predicates, the kv_rows branch | TODO |
| **S8 regenerate + build** | run the generator from `template-instances/` (T-8), then `~/bin/build-llama-rocm` | TODO |
| **S9 instruments** | 134-shape A/B vs the baseline, 7581-case correctness, `gate-prefill-logits.sh`, text arms, `preserve.py` | TODO |
| **S10 land** | merge `94a1e4b72` into the port branch with the port tree as the resolution, then move `carry`; records | TODO |

## Two structural findings that bound "option 1" (measured from the two trees, S1)

**F-A · The tile family takes upstream's typed instances cheaply, and it is a TU-count REDUCTION.**  The delivery
already instantiates the tile kernel **per K/V type** (`DECL_FATTN_TILE_CASE_TYPE(DKQ, DV, T)`, 120 files = 12
head sizes × 10 types, one type for both K and V because `ggml_cuda_fattn_tile_type(K, V, cc)` picks one).  Upstream
instantiates per (`type_K`, `type_V`) pair with every head size inside the TU — so the ported tile set is
**9 × 9 = 81 TUs** carrying the delivery's 10 types, i.e. *fewer* files than today.  No TU explosion, and the
delivery's kernel needs a second type parameter (K and V can then differ, which upstream's iterator already
expects).

**F-B · The mma family CANNOT take per-pair instances without a ~1700-TU explosion — its native-KV read is a
runtime dispatch by design (T-36).**  The delivery's mma kernel is **one instantiation per
`(DKQ, DV, ncols1, ncols2, …)`** that handles *every* K/V type at run time: `flash_attn_ext_f16_load_tile` branches
on `ggml_cuda_fattn_kv_native_type(K)` / `(V)` and calls `flash_attn_ext_f16_load_tile_native<GGML_TYPE_Q8_0|Q4_0|
Q4_1|Q5_0|Q5_1|IQ4_NL>` or `_bf16`, else the staged F16 path (`GGML_CUDA_FATTN_MMA_NATIVE_ARM`).  That is why the
tree has 162 generic `…-dkqNN-dvNN[-type].cu` files instead of 21 typed ones.  Instantiating upstream's
`(type_K, type_V)` pairs for **all** of the delivery's types would be **9 × 9 pairs × 21 `ncols` files ≈ 1700 TUs**
(the delivery's type set is a superset of upstream's `TYPES_KV_TILE_MMA = [F16]`), and each TU is already the
largest single compile in the backend (~200 s at the delivery's per-head/per-type split, per the generator's own
comment).  **So the mma port keeps the delivery's runtime native-KV dispatch** — `T-36`'s rule ("keep the untyped
structure, add the quantized/BF16 pairs as dispatch targets, do not explode the TU count") — and takes upstream's
**loader mechanism** (`flash_attn_load_tile_impl` as the staged F16/F32 path's template matrix, `T_K`/`T_V` as the
*staged* types) underneath it.  This is the one place where option 1 is **union of mechanism, not of
parameterisation**, and it is a `T-36`/`D104`-supported deviation — the maintainer should see it as such.
