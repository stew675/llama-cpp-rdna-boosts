# NemoChonk prefill campaign — STEP 0 measurements

**Status:** STEP 0 complete (2026-12-25). No production code written, `patches/` untouched,
no `TODO.md` item created. Proposed STEP 1 entry point is at the end; sparse top-k attention has
not been implemented yet.

**Box:** one AMD Radeon AI PRO R9700 (`gfx1201`, 32 GiB), Ryzen 7 9800X3D, 93 GiB RAM, ROCm 10.2,
idle box. One GPU job at a time, `HIP_VISIBLE_DEVICES=0` on every arm, `timeout` on every arm.

**Build / model identity**

- `llama.cpp` checkout: `/home/stew675/llama.cpp`, branch `rdna-boosts`, commit
  `795825b6c3c8f778b770698484dc20a442c07be0` (tree `ffbbd6f19862ce0ee0020b3222ae52c6a1605611`,
  delivery `release.json` release `v20-9c6a37dab-r637`, block 0300 temporary tip).
  `llama-cli` reports `build: b13723-795825b6c`. Build dir: `build-rocm`.
- Delivery repo branch: `wip/nemochonk-prefill`, commit `972d6a03bbeb8f188e04ddd2825602bdd9a5f6e6`.
- Model (Q8_K_XL, two shards):
  - `/llm/models/NemoChonk/Nano-95B-A7B-Preview/Q8_K_XL/NemoChonk-Nano-95B-A7B-Preview-UD-Q8_K_XL-00001-of-00002.gguf`
    sha256 `6ec65a7884ab65aa334d30bdfd8f918a779ee9d35745221f1950abf883701392`
  - `...-00002-of-00002.gguf`
    sha256 `9186494fce5b6b12c1dd8a3dfc8ce05d28cc10bd8b6d5e82c95be21d1b286c26`
- MTP head (not used in STEP 0 timing):
  `mtp-NemoChonk-Nano-95B-A7B-Preview-Q8_0.gguf`
  sha256 `634a6f417421b99bc16e02e1844e55b352406de3adbbd84e4df6fbb536ba69ce`.

## 1. Deterministic prompts

Generated from the committed repo prompt `prompts/long-context-70k.txt` (repeated and sliced),
tokenized with the NemoChonk tokenizer (`llama-tokenize --show-count`, default add-BOS token).
Files live in `wip/nemochonk-prefill/prompts/`:

| file | bytes | tokens (`llama-tokenize`) | sha256 |
|---|---:|---:|---|
| `prompt-8192.txt` | 36898 | 8192 | `35cb537350c204cf0ad1aa571715e8a46a25665884ad3b58a522ae1854611c48` |
| `prompt-32768.txt` | 141859 | 32768 | `4b5bad05c4d9842c0ec402b95f5de54a73b9245a0461ad0b9eddde9082520139` |
| `prompt-65536.txt` | 288435 | 65536 | `1c557e8b56919a1aae81823ca4923f310d59043c7e5aeb9b9391ccb78bc292e0` |
| `prompt-131072.txt` | 572675 | 131072 | `052d26947d7f1883859efadf478eaf586db4db54a3ee8a9a2cce3de08620a7f6` |
| `prompt-299008.txt` | 1310101 | 299008 | `7c839e75958930ab21e5a83258c465cd3f1b7c1db398a2a81ee9eab6cc059bbe` |

Note: `llama-cli -f` wraps a prompt in the model's chat template by default, adding 14 tokens:
the census logs show `task.n_tokens = 8206`, `32782`, `131086` for the 8192 / 32768 / 131072 files.
The `llama-bench -p N` baseline arms below use synthetic random token IDs of exactly `N` tokens,
matching the pre-existing 8K/32K baseline convention.

## 2. Long-context prefill baseline

**Command template** (all arms, run sequentially, warmup included — see note):

```bash
cd /home/stew675/llama.cpp
HIP_VISIBLE_DEVICES=0 timeout <secs> ./build-rocm/bin/llama-bench \
  -m /llm/models/NemoChonk/Nano-95B-A7B-Preview/Q8_K_XL/NemoChonk-Nano-95B-A7B-Preview-UD-Q8_K_XL-00001-of-00002.gguf \
  -p <P> -n 0 -ngl 99 -ncmoe 40 --host-experts auto \
  -fa on -ctk q8_0 -ctv q8_0 -b 8192 -ub <UB> -r <R> -o md
```

Production default = no `ROCBLAS_USE_HIPBLASLT` pin (hipBLASLt allowed).
Comparison pin = prepend `ROCBLAS_USE_HIPBLASLT=0 MOE_EXPERT_HEATMAP=load`.

**Important:** `--no-warmup` changes the 8K number by ~3× (first-pass host-expert pinning/page
fill), so every table entry below uses `llama-bench`'s default warmup run; `-r 2` means one warmup
plus two measured repetitions.

### Production default (`--host-experts auto`, no pin)

| prompt | `-ub 2048` tok/s | `-ub 8192` tok/s | notes |
|---|---:|---:|---|
| `pp8192` | 2625.56 | 3339.80 | `-r 1` |
| `pp32768` | 1950.17 | 2936.17 | `-r 1` |
| `pp131072` | 1410.16 | **1867.92 ± 3.85** | ub2048 `-r 1`; ub8192 `-r 2` (prior single repeat 1862.62) |
| `pp299008` | 984.54 | **1069.56 ± 2.38** | ub2048 `-r 1`; ub8192 `-r 2` |

At `pp299008 -ub 8192` the expert-cache allocator logged the warning:
`auto arena 4194.8 MiB is below the floor (8225.3 MiB ...)` — see §5; it did not abort.

### Comparison pin (`ROCBLAS_USE_HIPBLASLT=0 MOE_EXPERT_HEATMAP=load`)

The pin logs the expected exact-order dense BF16 warning: 393 BF16 tensors / 7908.0 MiB take the
exact-order FP32-FMA path (`GGML_CUDA_MMB_BF16_LEGACY=1` is the lossy diagnostic and was not used).

| prompt | `-ub 2048` tok/s | `-ub 8192` tok/s | notes |
|---|---:|---:|---|
| `pp8192` | 1286.04 | 1529.05 | `-r 1` |
| `pp32768` | 1288.90 | 1438.69 | `-r 1` |
| `pp131072` | — | **1130.19** | ub8192 `-r 1` |
| `pp299008` | — | **777.25** | ub8192 `-r 1`; same 4194.8 MiB arena warning |

The pre-existing README 8K/32K figures (1919/2789 default, 1412 pinned) were recorded at an earlier
session; the fresh numbers above are on the current delivery tree and should be the STEP 0 reference.

### Same-seed greedy text anchor

`llama-cli --single-turn --no-display-prompt --temp 0 --seed 42`, prompt
`"The capital of France is"`, `-n 20`, `-c 4096 -b 8192 -ub 2048`, with
`ROCBLAS_USE_HIPBLASLT=0 MOE_EXPERT_HEATMAP=load`:

- pin log: `wip/nemochonk-prefill/results/text-anchor-pin.log`
- default log: `wip/nemochonk-prefill/results/text-anchor-default.log`
- both produced the same 115-character text, `scripts/extract-generated.py` hash
  **`sha=3c4abc75d673`**.

Raw baseline logs are in `wip/nemochonk-prefill/results/baseline-*.log`.

## 3. Censuses and graph/tensor shapes

Census arms used `llama-cli -f <prompt> -n 0 -lv 4` (census only; text arms have no `-lv`) on a
fresh process per depth, same flags as above with `-ub 8192` unless stated. Logs are under
`wip/nemochonk-prefill/results/census-*.log`; the 16 MiB `-lv 5` node dump is at
`~/.cache/rdna-boosts/nemochonk-prefill/logs/census-8k-ub8192-scheddebug-lv5.log`.

### 3.1 Dense mask / indexer / FA tensor sizes (`GGML_SCHED_DEBUG=2`, `-lv 5`, 8K)

From the real 8192-token graph (one 8192-token ubatch + 14-token template tail):

| tensor / node | observed size | shape implied |
|---|---:|---|
| `LIGHTNING_INDEXER` score (`indexer_score-*`) | 263 M B (256 MiB) | `[n_kv, n_tokens]` F32 = 8192×8192×4 |
| `TOP_K` output (`indexer_top_k-*`) | 63 M B (64 MiB) | `[top_k=2048, n_tokens]` I32 |
| `TOP_K_MASK` output | 131 M B (128 MiB) | `[n_kv, n_tokens]` F16 = 8192×8192×2 |
| `FLASH_ATTN_EXT` output | 127 M B | F32 query result |
| graph | 4869 nodes, 58 pp splits / 30 tg splits | `sched_reserve` line |

Per-ubatch peak materialisation at `-ub 8192` (one DSA layer; allocator reuses across the 8 DSA
layers, so this drives the compute-buffer peak):

| depth | last-chunk `n_kv` | mask `[n_kv,8192]` F16 | indexer score `[n_kv,8192]` F32 | top-k `[2048,8192]` I32 | observed ROCm0 compute buffer |
|---|---:|---:|---:|---:|---:|
| 8K | 8192 | 0.125 GiB (128 MiB) | 0.250 GiB (256 MiB) | 64 MiB | 3.50–3.91 GiB (3 996.99 MiB at ub8192) |
| 32K | 32768 | 0.500 GiB | 1.000 GiB | 64 MiB | 4 419.39 MiB |
| 131K | 131072 | 2.000 GiB | 4.000 GiB | 64 MiB | 8 113.74 MiB |
| 299K, `-ub 8192` | 299008 | 4.562 GiB | 9.125 GiB | 64 MiB | **16 772.94 MiB** |
| 299K, `-ub 2048` | 299008 | 1.141 GiB | 2.281 GiB | 16 MiB | 4 193.23 MiB |

Cumulative traffic over the prompt (all 8 DSA layers, ignoring the 14-token tail):

- 131K prompt, `-ub 8192` (16 full chunks): mask materialisation **136 GiB**, indexer score
  matrix **272 GiB**;
- 299K prompt, `-ub 8192` (~36.5 chunks): mask **≈666 GiB**, score **≈1.33 TiB**.

`n_kv <= top_k (2048)` is the skip condition in `build_indexer_top_k()`: below 2048 cells the
indexer and top-k are not built, above it the dense mask + full score matrix are built every
ubatch and every DSA layer.

### 3.2 Host-expert cache / staging census (fresh pass per depth)

`-lv 4` lines (exact text in each `census-*.log`):

| arm | compute buffer | slab arena (residency) | bounce mapping reads | zero-copy L1 skipped | H2D fills |
|---|---:|---:|---|---:|---:|
| 8K, ub2048 | 1 898.08 MiB | 20.25 GiB (45.1 %) | 12 838 reads, 20 460.6 MiB, 982 ms, 20.8 GiB/s | 172 copies, 63 482.2 MiB saved | 2 218.5 MiB |
| 8K, ub8192 | 3 996.99 MiB | 18.19 GiB (40.4 %) | 11 523 reads, 18 364.8 MiB, 898 ms, 20.4 GiB/s | 41 copies, 13 484.7 MiB saved | 3 407.4 MiB |
| 32K, ub8192 | 4 419.39 MiB | 17.62 GiB (39.1 %) | 11 164 reads, 17 792.6 MiB, 854 ms, 20.8 GiB/s | 159 copies, 50 062.9 MiB saved | 2 500.6 MiB |
| 131K, ub8192 | 8 113.74 MiB | 13.56 GiB (30.1 %) | 8 574 reads, 13 664.8 MiB, 652 ms, 20.9 GiB/s | 39 copies, 12 299.0 MiB saved | 1 915.7 MiB |
| 299K startup, ub8192 | **16 772.94 MiB** | **4.19 GiB (9.0 %, below 18 % floor)** | — | — | transport region `off` |
| 299K startup, ub2048 | 4 193.23 MiB | 16.50 GiB (36.7 %) | — | — | transport buffers 3→2, 2×816 MiB |

Other census facts:

- Startup: `host experts: auto -> pinned per-EXPERT pool of 45696.0 MiB / 45696.0 MiB` (whole set),
  `transport buffer: 816 MiB` (largest host-expert split table), H2D calibration 50–55 GB/s,
  `sched_stage_min_tokens: min_tokens=64`, async graph-input uploads on.
- `prefill MoE fusions: mmb_glu=0/0 mmq_triple=0/0 pair=0/0 swiglu_down=0/0 (in_place/staged)
  mixed_lanes=0` at every depth: **no prefill MoE fusion fires for NemoChonk** (MXFP4 routed experts
  take `mul_mat_q<(ggml_type)39,...>` / `mul_mat_vec_q_moe`).
- `prefill_stage_used:` is not emitted (zero calls) on these arms; the staging work appears in
  rocprof as `moe_cache_gather_kernel` / `moe_cache_stage_kernel` / `moe_cache_heat_kernel`.
- At 299K, `-ub 8192` spends 16.4 GiB of the slab on the compute buffer first, leaving 4.1 GiB
  arena (9 % residency) and turning the transport region off — the dense mask + full indexer
  score are why the wider ubatch nearly stops helping at 297K.
- At 131K, `arena` tables are evicted as the compute buffer grows
  (`moe_cache_evict_slab_range` lines), and the resident table count settles below the load-time
  allocation.

### 3.3 Same-seed / split-graph facts

- `K/V rows attention: dense form (opt-in: LLAMA_KV_ROWS_DISABLE=0; INVARIANTS.md r359)` — the
  generic `build_attn` top_k branch calls `build_top_k_mask()` and then
  `build_attn_mha(..., kv_rows=nullptr, ..., n_kv_max=0)`; no row-list is used.
- `derived kq mask` probe is disabled (`neither [MMA/tile] served this graph`); the top-k mask is a
  materialised `TOP_K_MASK` node.
- `fused top-k mask enabled` — the mask fill/unmask chain is one `top_k_mask_kernel` node.
- All 8 DSA layers in the trace use `flash_attn_ext_f16<256,256,8,8,...>` (MMA_F16 WMMA path) with
  q8_0 K/V; the sparse MMA gate and sparse tile gate are not reached for NemoChonk (see §5).

## 4. Per-op / per-phase profile (rocprofv3 kernel trace)

Command shape (one pass per depth, no `-lv`, prompt files above):

```bash
rocprofv3 --kernel-trace --output-format csv -o <dir>/trace -- \
  ./build-rocm/bin/llama-cli -m <model> -ngl 99 -ncmoe 40 -lme auto \
  -fa on -ctk q8_0 -ctv q8_0 -b 8192 -ub 8192 -c <ctx+1024> \
  -f wip/nemochonk-prefill/prompts/prompt-<N>.txt -n 0 \
  --no-display-prompt --single-turn
```

Traces and run logs:
`~/.cache/rdna-boosts/nemochonk-prefill/profiles/{8k,32k,131k}/trace_kernel_trace.csv` and
`run.log`; analyser: `wip/nemochonk-prefill/results/analyze_profiles.py`.

Caveat: these are **fresh-process single passes** with `-lv 4`; at 8K the first-pass host-expert
pinning/staging is a larger share than in the warm `llama-bench` arm. Kernel-time sums are 90 %+
of the prefill wall at 32K/131K; CPU-side host bounce reads and gaps are outside the kernel trace.
The initial ubatch at 131K is 2628 tok/s and the last (n_kv=122880→131072) is 1824 tok/s; overall
llama-cli footer 1731–1742 tok/s for the 131K census/profile pass.

### Ranked phase table (ms per 8192-token ubatch, % of kernel time)

| phase / kernel group | 8K ms/chunk | 8K % | 32K ms/chunk | 32K % | 131K ms/chunk | 131K % |
|---|---:|---:|---:|---:|---:|---:|
| Attention FA + mask (`flash_attn_ext_f16`, `flash_attn_mask_to_KV_blocks`, `top_k_mask_kernel`) | 94.8 | 3.0 | 334.6 | 11.0 | **1251.0** | **29.3** |
| Indexer score (`lightning_indexer_kernel_tile<8,64,128,4>`) | 68.8 | 2.2 | 167.1 | 5.5 | **586.2** | **13.8** |
| Indexer top-k (`top_k_radix_histogram/select/gather`) | 33.6 | 1.1 | 71.0 | 2.3 | 213.4 | 5.0 |
| Routed experts + MoE FFN (`mul_mat_q<MXFP4>`, `mul_mat_vec_q_moe`, `quantize_mmq_q8_1`, `softcap_f32` + `relu_sqr`, `moe_weighted_reduction`, `mm_ids_helper`) | 1004.9 | 32.3 | 941.9 | 31.0 | 909.3 | 21.3 |
| Dense/shared/wide-residual/router/norm/HC/other (`Cijk_*` GEMMs, `mmb_f32split`, `rms_norm`, `hc_write`, `convert_unary`, fills/copies) | 813.4 | 26.1 | 682.8 | 22.5 | 654.2 | 15.3 |
| GDP/recurrent ops (`gdn_bf16_scan`, `gdn_conv_direct`, `gdn_bf16_kkt`, `pad_f32`, `concat_cont`, `unary_gated`/silu, `add_softplus`, l2 norm) | 535.7 | 17.2 | 538.8 | 17.7 | 539.1 | 12.6 |
| Host-expert staging kernels (`moe_cache_gather_kernel`, `moe_cache_stage_kernel`, `moe_cache_heat_kernel`) | 554.4 | 17.8 | 291.0 | 9.6 | 99.5 | 2.3 |
| KV rotation store (`fwht_cuda`, `k_set_rows_q8_0`) | 8.5 | 0.3 | 8.3 | 0.3 | 8.0 | 0.2 |
| Uncategorised | 0.2 | 0.1 | 1.6 | 0.1 | 2.0 | 0.0 |
| **Total kernel time / chunk** | **3115.7** | | **3037.0** | | **4262.7** | |

Dividing totals: 8K profile = 3.116 s for one full 8192 chunk (+ 14-token tail); 32K = 12.148 s
for 4 chunks; 131K = 68.203 s for 16 chunks (+ tail). The 131K total is 75.2 s prompt wall, so
kernel time is ~90.7 % of wall.

### Top individual 131K kernels

| kernel | ms | % |
|---|---:|---:|
| `flash_attn_ext_f16<256,256,8,8,...q8_0,q8_0>` (136 launches = 8 DSA × 17 graphs) | 19 173.8 | 28.1 |
| `lightning_indexer_kernel_tile<8,64,128,4,...>` (136 launches) | 9 377.7 | 13.7 |
| `mul_mat_q<(ggml_type)39 (MXFP4),80,...>` (896 launches) | 7 199.1 | 10.6 |
| `Cijk_Alik...` hipBLASLt dense BF16 GEMMs (all variants) | 6 636.0 | 9.7 |
| `top_k_radix_histogram<256,8>` | 2 498.8 | 3.7 |
| `softcap_f32` (FFN clamped-ReLU² pre-activation, `relu_clamp`) | 2 444.6 | 3.6 |
| `unary_op_kernel_f32_vec4<op_relu_sqr>` | 2 331.4 | 3.4 |
| `quantize_mmq_q8_1` | 2 011.4 | 2.9 |
| `concat_cont` | 1 739.1 | 2.5 |
| `rms_norm_f32<256,...>` | 1 606.6 | 2.4 |
| `hc_write_f32<3>` (wide residual write) | 1 521.2 | 2.2 |
| `gdn_bf16_scan_cuda` | 1 194.6 | 1.8 |
| `pad_f32` (GDP `dv=64→d=128` padding + q/g pads) | 1 135.5 | 1.7 |
| `gdn_conv_direct_kernel` | 1 013.6 | 1.5 |
| `moe_cache_stage_kernel` (1 548 launches) / `moe_cache_gather_kernel` (56) | 965.8 / 613.9 | 1.4 / 0.9 |

At 8K the top three are `moe_cache_gather_kernel` (553.9 ms, 17.8 %),
`mul_mat_q<MXFP4>` (414.9 ms, 13.3 %), and `mul_mat_vec_q_moe` (171.0 ms, 5.5 %); attention +
indexer are only 6.3 % of kernel time. At 32K the leaders are `mul_mat_q<MXFP4>` (14.4 %),
`flash_attn_ext_f16` (10.5 %), `lightning_indexer` (5.5 %), `softcap/relu_sqr` (9.8 % combined).

## 5. Reading / STEP 1 entry point (proposal, not yet implemented)

**What consumes the 131K prompt time:** dense attention + top-k mask (29.3 %) and the dense
indexer score + top-k (18.8 %) together are **48.1 %** of kernel time, and they also own the
compute-buffer peak that squeezes the expert cache. Routed experts + MoE FFN (21.3 %), GDP ops
(12.6 %), and the dense/shared/remainder (15.3 %) are the rest. At 8K the order is reversed
(routed + staging ~50 %, GDP ~17 %), so STEP 1/2 are long-context steps; STEP 3/4/5 matter at all
depths.

**Why the current path is dense:**
- `src/models/nemochonk.cpp` `build_mqa()` passes `top_k` to the generic
  `build_attn(llm_graph_input_attn_kv*, ...)` overload at `src/llama-graph.cpp:3882`.
- Its non-training top-k branch (`src/llama-graph.cpp:3940-3959`) only uses row lists in the
  multi-backend `gather_host_kv` case; on this single GPU it calls
  `build_top_k_mask(mask, top_k, il)` (materialising `[n_kv, n_tokens]` F16) and then
  `build_attn_mha(..., kv_rows=nullptr, n_kv_max=0)` at `src/llama-graph.cpp:3991`.
- `n_kv_max` (op param 4) therefore stays 0, so the delivery's existing sparse compaction gates
  (`ggml_cuda_flash_attn_ext_tile_shall_use_sparse` and
  `ggml_cuda_flash_attn_ext_mma_f16_shall_use_sparse` in `ggml/src/ggml-cuda/fattn.cu`) cannot
  trigger. The RDNA4 WMMA dispatch selects `flash_attn_ext_f16<256,256,8,8,...>` at
  `fattn.cu:1627`, and the sparse MMA gate at `fattn.cu:556-585` is limited to NVIDIA Turing and
  CDNA MFMA (`amd_mfma_available`), not RDNA4 WMMA. NemoChonk is also explicitly excluded from
  `kv_rows_supported` at `src/llama-context.cpp:1089`.
- `src/models/nemochonk.cpp` `build_indexer_top_k()` still calls
  `ggml_lightning_indexer` over every key and `ggml_top_k` over the full `[n_kv, n_tokens]` score
  row; its output is only `top_k=2048` indices, so the dense mask is unnecessary for the
  attention output.

**Proposed STEP 1 entry point (measurement-first, WIP branch only, no delivery change):**

1. **1A — instrument + exercise the existing sparse compaction path first.**
   On a `~/llama.cpp` `wip/nemochonk-prefill` branch, behind a WIP `FEATURE=0`-style switch
   (e.g. `LLAMA_NEMOCHONK_SPARSE_TOPK=0` default, never in `patches/`):
   - pass `n_kv_max = top_k->ne[0]` (2048) into `build_attn_mha()` from the generic
     `build_attn` top-k branch (currently hard-coded `0` at `src/llama-graph.cpp:3991`);
   - for the RDNA4 WMMA head-256 MQA shape, permit the existing sparse MMA kernel instance
     `(DKQ=256, DV=256, ncols1=8, ncols2=8)` in
     `ggml_cuda_flash_attn_ext_mma_f16_shall_use_sparse()` (or route this shape to the existing
     sparse tile compaction path), gated to prefill width (`n_tokens > 8`) so the decode/verify
     band stays on its width-pure dense path;
   - add a one-line census printing `n_kv`, `top_k`, `n_kv_max`, sparse union size, and
     dense-mask bytes bypassed / scanned; run the `=0` control to prove the dense path.
   This uses existing upstream/delivery sparse compaction kernels and answers in one short
   experiment how much of the 19.2 s FA/Mask cost is the dense `n_kv` scan before committing to a
   new kernel. It still materialises the dense `[n_kv,T]` mask and full score matrix, so it is
   expected to address only the 29.3 % attention share.

2. **1B — true no-dense-mask path (the STEP 1 exit criterion).**
   If 1A validates the shape and the oracle, replace the dense-mask graph for NemoChonk prefill
   with a compact per-token top-k path on the `top_k` indices directly: either the existing
   `ggml_flash_attn_ext_rows` form (`kv_rows = build_rows_in_cell_order(top_k)` + compact
   `[top_k, n_tokens]` mask selected by rows, as in the `gather_host_kv` branch) or, if the WMMA
   row-list form is slower per the r359 note, a dedicated sparse-MQA prefill kernel reading
   `top_k` indices and the q8_0/bf16 KV cache directly with ascending-cell deterministic order.
   No `TOP_K_MASK` `[n_kv,T]` node, no dense FA over all cells; keep the current dense path as
   the `=0` reference and as the logits oracle.

**Oracles to record before changing the path:**
- same-seed greedy text at short/long prompt (both default and pin) — current anchor
  `sha=3c4abc75d673`;
- logits/KLD point at 32K/131K against the dense-mask reference (`gate-prefill-logits.sh` or a
  fixed-logit A/B), demanding 0.000000/100 % only if summation order is identical, otherwise a
  recorded family-switch point and maintainer decision;
- op-level `FLASH_ATTN_EXT` at NemoChonk's shape (`hsk=256, nh=16, nh_kv=1, q8_0/q8_0`, causal
  top-k mask, prefill width) if a new kernel or row-list dispatch is added;
- non-vacuity census (`n_kv`, `top_k`, rows served, mask bytes avoided, `=0` arm dense/slower);
- long-context `pp` at 8K/32K/131K (and a 299K check), plus one memory check: at `-ctx 300032
  -ub 8192` the compute buffer must fall from 16.77 GiB and the expert-cache arena must climb
  above the 8.2 GiB floor (currently 4.19 GiB / 9 % residency).

**Interaction with STEP 2:** even a perfect STEP 1 that frees the mask still leaves the
`[n_kv,T]` F32 indexer score matrix (4 GiB at 131K, 9.1 GiB at 299K per DSA layer peak) as the
next compute-buffer hog; STEP 2's filtered/streamed indexer is required to restore the wide-ubatch
expert-cache arena at 297K. At 8K/32K the profile says STEP 3 (host staging/wide-ubatch) and
STEP 4 (MXFP4 grouped experts) dominate, not attention.

## 6. STEP 1 — sparse top-k attention: declared oracles and 1A (2026-12-25)

**Work branch:** `~/llama.cpp` branch `wip/nemochonk-prefill`, cut from the delivery tree commit
`795825b6c` (build dir `build-rocm`).  All code is behind a default-off WIP switch
(`LLAMA_NEMOCHONK_SPARSE_TOPK`); nothing is in `patches/` and the delivery branch is untouched.

### Oracles (declared before implementing 1A)

1. **Reference / dense mask:** `LLAMA_NEMOCHONK_SPARSE_TOPK=0` (default) is the recorded dense-mask
   reference.  Same-seed greedy text anchor at short prompt: `sha=3c4abc75d673` (pin
   `ROCBLAS_USE_HIPBLASLT=0 MOE_EXPERT_HEATMAP=load`).
2. **Logits / KLD:** `llama-perplexity --kl-divergence` / `scripts/gate-prefill-logits.sh` point
   comparing sparse (`=1`) against the dense base (`=0`) at 32K and 131K with the q8_0 KV cache
   (`--kv q8_0`, pinned `MOE_EXPERT_HEATMAP=load,ROCBLAS_USE_HIPBLASLT=0` if the point needs the pin).
   Accept 0.000000 / 100.000 % only if summation order is identical; otherwise record the point
   as a family switch number and flag it for the maintainer before any delivery change.
3. **Op-level `FLASH_ATTN_EXT`:** NemoChonk shape `hsk=256, nh=16, nh_kv=1, q8_0/q8_0`,
   causal top-k mask, prefill width, against the dense-mask control (the 1A arm reuses the
   existing sparse MMA instance; no new op is added, so this is a dispatch/correctness check and
   a `test-backend-ops` shape if one is needed).
4. **Non-vacuity census:** `-lv 4` lines reporting `n_kv`, `top_k` (op param 4), `n_kv_max`,
   `ncols1/ncols2`, sparse union row counts (census mode), and mask bytes; the `=0` arm must log
   the dense-mask path and be slower at long context.
5. **Performance:** long-context `llama-bench -p 8192/32768/131072/299008 -n 0 -ub 8192` (dense
   `=0` vs sparse `=1`, pinned `MOE_EXPERT_HEATMAP=load` and `ROCBLAS_USE_HIPBLASLT=0` for a fair
   fresh-process comparison), plus the 299K memory check: compute buffer must fall from
   16.77 GiB and the expert-cache arena must recover above the 8.2 GiB floor (currently
   4.19 GiB / 9 %).

### 1A scope (this pass)

Pass `n_kv_max = top_k->ne[0]` from the generic `build_attn` top-k branch into `build_attn_mha`
under the WIP switch, and let the existing RDNA4 WMMA sparse MMA instance
(`DKQ=256, DV=256, ncols1=8, ncols2=8`) run for prefill width (`n_tokens > 8`), keeping the dense
width-pure path for the decode/verify band.  The dense `[n_kv,T]` mask is still materialised in
1A; the win measured here is the FA KV scan only (the true no-dense-mask path is 1B).

Results are appended below as the arms run.

## 7. STEP 1 results — 1A, rows form refuted, 1B-direct (2026-12-25)

WIP branch `~/llama.cpp` `wip/nemochonk-prefill`, cut from delivery tree `795825b6c`.  Nothing in
`patches/`, delivery branch untouched, no TODO item.  Switch `LLAMA_NEMOCHONK_SPARSE_TOPK`:
`0` dense top-k mask (default reference), `1` = 1A sparse-compaction MMA over the dense top-k mask,
`2` = 1B-rows (`kv_rows` + compact mask, refuted), `3` = 1B-direct (top_k -> sparse union + membership,
no dense top-k mask).  Census: `LLAMA_NEMOCHONK_SPARSE_TOPK_CENSUS=1`, `-lv 4`.  Timing arms use
`-ub 8192 -b 8192 -ngl 99 -ncmoe 40 --host-experts auto -fa on -ctk q8_0 -ctv q8_0`, pinned
`MOE_EXPERT_HEATMAP=load ROCBLAS_USE_HIPBLASLT=0` unless stated; `-r 1` = warmup + one measured pass.

### 1A (mode 1): existing sparse-compaction MMA enabled on RDNA4 WMMA

- Generic `build_attn` top-k branch passes `n_kv_max = top_k->ne[0]` into `build_attn_mha`; the
  existing sparse MMA instance `(DKQ=256, DV=256, ncols1=8, ncols2=8)` is allowed on RDNA4 WMMA for
  prefill width (`n_tokens > 8`); the early MMA check also precedes the sparse-tile arm (the tile
  sparse predicate only supports an F16 pair and would otherwise select the dense tile kernel).
- Non-vacuity census (the `=0` control logs OFF and takes the dense mask path):

| depth | `n_kv` | `n_kv_max` | lists | union_total | union_mean/list | union_max | row_frac |
|---|---:|---:|---:|---:|---:|---:|---:|
| 8K | 8448 | 8448 | 1024 | 3,069,586 | 2997.6 | 5273 | 0.3548 |
| 32K | 32768 | 16384 | 1024 | 7,039,986 | 6875.0 | 8590 | 0.2098 |
| 64K | 65536 | 16384 | 1024 | 7,090,876 | 6924.7 | 8754 | 0.1057 |
| 131K | 131072 | 16384 | 1024 | 8,203,027 | 8010.8 | 10351 | 0.0611 |

  `over_cap=0` on every arm.
- Performance (same-seed timing, pinned): 8K `1545.76 -> 1541.02` tok/s (-0.3 %, neutral); 32K
  `1441.91 -> 1488.64` (+3.2 %); 131K `1127.77 -> 1323.39` (+17.3 %); 299K production default
  `1069.56 -> 1572.15` (+47.0 %, Step 0 default baseline).  Logs
  `results/step1-bench-pp{8192,32768,131072,299008}-ub8192-*`.
- Oracles: 8K final-token logits vs dense `python3 tools/compare-logits.py`: mean KLD 0.000000,
  same top-1, maxabs 0.3488 (top prob 0.999992); 8K greedy text differs on the ambiguous long prompt
  (dense `08925572e725` vs sparse `77e8cc853f26`, near-tie).  32K perplexity point (ctx 32768,
  chunks 1, ub 8192, kv q8_0, pinned) against the dense base: **mean KLD 0.000570, same-top-p
  98.968 % PASS**; 32K final-token logits S1 vs S0 KLD 0.000374 same top-1; 131K final-token S1 vs
  S0 KLD 0.000000 same top-1 (final token is very confident, p~1.0).

### 1B-rows (mode 2): refuted on performance

Existing `ggml_flash_attn_ext_rows` with `kv_rows = build_rows_in_cell_order(top_k)` and a compact
`[top_k, 1, 1, T]` mask.  Needed two WIP fixes to run: the vec-rows kernel's `grid.z =
Q->ne[2]*Q->ne[3]` exceeds 65535 with a per-token row list (left to MMA instead), and prefill staging
must not be disabled just because `Q->ne[1] == 1` (forced staged).  Even then it loses to dense at
8K (`1347.20` vs `1546`) and 32K (`1319.84 / 1368.59` vs `1442`); the per-token row-list form is
slow on RDNA as `INVARIANTS.md` r359 predicted.  Kept only as a comparison arm.

### 1B-direct (mode 3): top_k -> sparse union + per-query membership, no dense top-k mask

- WIP op source slot `GGML_FA_EXT_SRC_SPARSE_TOPK = 11` carries the `top_k` tensor; a new backend
  kernel (`flash_attn_topk_to_sparse_indices_kernel`) builds the union indices, counts and one
  membership byte per union entry directly from `top_k` and the base kq mask.  `n_kv <= 32768` uses
  a 32 KiB shared packed bitset (ascending cells); deeper contexts use a per-list byte plane in the
  pool scratch (`n_lists * aligned(n_kv)`, 306 MiB at 299K) with queries applied sequentially and a
  barrier each, so the union is emitted in ascending cell order too.  The sparse MMA mask loader
  reads the membership byte instead of the dense mask; there is no `TOP_K_MASK` node.
- **Correctness**: mode 3 final-token logits are **bit-identical to mode 1** (maxabs 0.000000) at
  64K and 131K; mode 3 vs mode 1 vs dense comparisons at 8K/32K/64K show same top-1.  Mode 3 64K
  final-token KLD vs dense = 0.002990 (identical to mode 1 vs dense at that token; the final token is
  not confident, top prob 0.231), 32K gate = 0.000570 / 98.968 % PASS (same as mode 1), 131K
  final-token = 0.000000 same top-1.  8K greedy text matches mode 1 (`77e8cc853f26`), differs from
  dense (`08925572e725`) as in 1A.
- **Op-level**: added WIP `test-backend-ops` case
  `FLASH_ATTN_EXT(hsk=256,hsv=256,nh=1,nr23=[16,1],kv=8192,nb=16,mask=1,type_K=q8_0,type_V=q8_0,n_kv_max=2048)`
  on ROCm0 vs CPU: **OK** (`HIP_VISIBLE_DEVICES=0 ./build-rocm/bin/test-backend-ops test -b ROCm0
  -o FLASH_ATTN_EXT -p 'nr23=\[16,1\].*kv=8192'`).
- **Performance (pinned, r1)**: 32K `1440.25 -> 1490.19` (+3.5 %, vs mode1 1488.26); 64K
  `1315.19 -> 1416.36` (+7.7 %, vs mode1 1423.44); 131K production default `1867.92 -> 2403.36`
  (+28.7 %).  299K pinned prefill (`llama-cli -lv4`, prompt-299008) ran 5:27 at 939.6 tok/s footer
  (Step 0 pinned bench baseline 777.25 tok/s; different harness, note the -lv4 census cost).
- **Memory check (the important negative finding)**: at 64K `-lv4` the peak compute buffer is
  **identical** for dense and mode3 (`4864.00 MiB`, reserve `4982.59 MiB`; `ROCm_Host` reserve
  `1520.25 MiB` both; `GPU arena_resident 18774.4 MiB` both).  At 299K mode3's last-chunk compute
  buffer is `15616.00 MiB` (startup reserve still `16772.94 MiB` in both arms, because the reserve
  graph has no top_k mask) and the prefill arena stayed ~4.7-5.1 GiB, still below the 8.2 GiB floor.
  Reason: the dense `TOP_K_MASK` memory was never the unique peak - its buffer reuses the freed
  indexer-score allocation, while the peak stage is the **base kq mask + full `[n_kv,T]` F32 indexer
  score** (still present in STEP 1).  So STEP 1B does not recover the 299K arena; STEP 2 must remove
  the full score matrix / base mask before the wide-ubatch arena recovers.  (64K dense/mode3 logs:
  `results/step1-64k-S{0,3}-census.log`; 299K: `results/step1-299k-mode3-census.log`.)

Tooling added under `wip/nemochonk-prefill/tools/`: `logits-dump.cpp` (prefills a prompt file and
writes raw float32 final-token logits; compile with the build's clang++ against `build-rocm/bin`) and
`compare-logits.py` (KLD / same-top-1 / maxabs).  Prompt-65536 added (table above).
