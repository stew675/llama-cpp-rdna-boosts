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

## 8. STEP 2 — filtered/streamed indexer and exact top-k (2026-12-25)

**Status:** STEP 2 implemented and gated on the WIP branch; nothing in `patches/`, no delivery default or
`TODO.md` change.  WIP code is on `~/llama.cpp` branch `wip/nemochonk-prefill` at commit
`311bdb4a0` (base `2a83525a4`; build dir `build-rocm`).  Switch `LLAMA_NEMOCHONK_INDEXER_TOPK`:
`0` = existing dense `ggml_lightning_indexer` + `ggml_top_k` full `[n_kv,n_tokens]` F32 score matrix
(reference/default); `1` = new fused `GGML_OP_LIGHTNING_INDEXER_TOPK` filtered/streamed path (no full score
matrix).  Diagnostic WIP envs: `LLAMA_NEMOCHONK_INDEXER_TOPK_CENSUS=1` (device counts),
`LLAMA_NEMOCHONK_INDEXER_TOPK_FALLBACK=1` (forced exact fallback arm),
`LLAMA_NEMOCHONK_INDEXER_TOPK_DEBUG=1` (first fallback row indices).

### 8.1 Measurement-first: current score/top-k shape and cost

The existing dense path is one F32 `[n_kv, n_tokens]` score tensor (`8,960 MiB` at the 299K full chunk,
`n_kv=299008`, `n_tokens=8192`) followed by `top_k_radix` over that row.  Existing 32K profile in §4:
indexer score `167.1 ms/chunk` (5.5 %), top-k `71.0 ms/chunk` (2.3 %).  Fresh 64K STEP 1 mode-3 kernel
trace (`~/.cache/rdna-boosts/nemochonk-prefill/profiles/64k/trace_kernel_trace.csv`, prompt-65536,
`-ub 8192`): total kernel `23,473.1 ms`, indexer score (`lightning_indexer_kernel_tile<8,64,128,4,Q8_0>`)
`2,424.7 ms` (10.3 %, 72 tile launches + 8 vec tail), dense top-k (`top_k_radix_{histogram,select,gather}`)
`997.8 ms` (4.3 %); attention FA+mask `1,633.6 ms` (7.0 %).

### 8.2 Implementation

`src/models/nemochonk.cpp` `build_indexer_top_k()` calls `ggml_lightning_indexer_top_k(q, keys, weights,
mask_f16, top_k)` when the switch is 1 and the key type is neither F16 nor F32 (those two take the dense
RDNA4 WMMA4 kernel with a different rounding chain; quantized/BF16 keys — the model's q8_0 cache — use the
generic tile arithmetic that this path reproduces bit for bit).  New op plumbing:
`ggml.h`/`ggml.c` (`GGML_OP_LIGHTNING_INDEXER_TOPK`, builder + `ggml_lightning_indexer_top_k_set_config`),
CUDA support/dispatch in `ggml-cuda.cu`, CPU reference in `ggml-cpu/ops.cpp`, exposed radix helper in
`top-k.cu/.cuh`, new `ggml-cuda/lightning-indexer-topk.cu/.cuh`.

Per call, tokens are processed in 2048-row chunks (bounded scratch: sample + candidate + indexes):
1. **Sample pass** (`li_topk_sample_kernel`): one key per `S=16`-key block, with a per-block hashed offset
   (`li_topk_sample_key`, stratified, avoiding positional-period alignment), scored with the exact tile
   arithmetic and mask addition.
2. **Exact sampled bound** (`li_topk_threshold_kernel`): existing radix top-r over the sample row gives the
   exact r-th largest sampled score (ordered key), with `r = ceil(top_k/S) + max(8, ceil(top_k/S))`
   (`r=256` for `top_k=2048`, `S=16`); `r >= n_samp` uses `-inf`'s ordered key.
3. **Candidate filter** (`li_topk_filter_kernel`): one pass over all keys, 64-key tile staged in shared,
   exact tile arithmetic (same FMA order as `lightning_indexer_kernel_tile<8,64,128,4>`), append every key
   whose ordered key `>= bound` (or `> -inf` when bound is `-inf`) to a per-row candidate list in
   **ascending key order** via warp ballot, capped at `cap = min(n_kv, 3*top_k)` (`6144`); tail padded with
   `-inf`.
4. **Candidate top-k** (`ggml_cuda_op_top_k_f32_radix` over `cap_cols`): exact ordered radix selection on
   only the candidate list; ties at threshold take the lowest candidate column, which is the lowest original
   key because the list is ascending; map candidate positions back to key indices.
5. **Exact fallbacks**: `underflow` (count < top_k) and `overflow` (count > cap) rows take
   `li_topk_fallback_kernel` (4-pass exact radix select + ascending-column gather over scores recomputed on
   the fly, 5 score passes, no full matrix); `threshold=-inf` rows with finite count < top_k take
   `li_topk_special_fill_kernel` (all finite keys selected, then the lowest-column `-inf` mask keys fill the
   remainder, matching the dense tie rule).  The `=0` arm is the existing dense full-score path.

Correctness argument is deterministic, not statistical: if the filter accepts `count >= top_k` and
`count <= cap`, the k-th selected ordered key is `>= bound`, so every excluded key is strictly below it and
the selected set and tie order equal the dense top-k.  The sample rank only controls fallback frequency.

### 8.3 Oracles and results

**Exact top-k oracle harness** (`tools/indexer-topk-oracle.cpp`, built against `build-rocm/bin`; logs
`results/step2-oracle-default.log`, `results/step2-oracle-fallback.log`).  Runs the new op and the dense
reference on identical synthetic tensors; mask-only cases (q=k=w=0 so score==mask) also compare against a
host reference with the dense tie rule.  Cases: n_kv 2048 (k=n_kv), 2049, 4096 (ties/repeats/negatives/
±65504/-inf), 8192 causal special-fill, 32768 mixed (all-equal overflow fallback, candidate path,
all `-inf`, underflow row with only first 192 sampled keys high), cap-override overflow (cap=64), 2055
tokens (chunk boundary), 131072 and 300000 candidates, and random q/k/w Q8_0 keys.  **All PASS** in both
default and `LLAMA_NEMOCHONK_INDEXER_TOPK_FALLBACK=1` arms (forced-fallback census shows `forced=<rows>`,
candidate count 0; normal census shows mixed valid/special/underflow/overflow counts in the synthetic
cases).  Note: synthetic F32/F16 dense references on RDNA4 use WMMA4, so the Q8_0 random case uses the
generic tile arithmetic that NemoChonk's quantized cache uses.

**Model logits / KLD**
- 32K prefill-logit gate (`scripts/gate-prefill-logits.sh --base .../kld-32768-ub8192.kld --ctx 32768
  --chunks 1 --ub 8192 --kv q8_0 --pin "MOE_EXPERT_HEATMAP=load,ROCBLAS_USE_HIPBLASLT=0"
  --candidate-env "LLAMA_NEMOCHONK_SPARSE_TOPK=3 LLAMA_NEMOCHONK_INDEXER_TOPK=1"
  --extra "-ncmoe 40 --host-experts auto"`): **mean KLD 0.000570, same-top-p 98.968 % PASS**
  (`results/step2-kld-32768-gate.log`; identical to STEP 1 mode 3 vs dense base).
- Final-token logits (`tools/logits-dump.cpp` + `tools/compare-logits.py`, pinned) vs STEP 1 mode-3 dense-
  indexer dumps: 8K `KLD 0.000000 same_top1 maxabs 0.000000` (`step2-logits-8192-ub8192.bin`), 32K
  `0.000000 / 0.000000` (`step2-logits-32768-ub8192.bin`), 64K `0.000000 / 0.000000`
  (`step2-logits-65536-ub8192.bin`), 131K `0.000000 / 0.000000` (`step2-logits-131072-ub8192.bin`).
- Same-seed greedy text at 8K (`prompt-8192.txt`, `-n 20 --seed 42 --temp 0`, pinned, S3 I0 vs I1):
  both `117 chars sha=77e8cc853f26` (`results/step2-8k-text-I{0,1}.log`; also equals the STEP 1 mode-3
  long-prompt hash).

**Census (non-vacuity)** (`-lv 4`, `LLAMA_NEMOCHONK_INDEXER_TOPK_CENSUS=1`, logs `step2-{8k,32k,299k}-*-census.log`):
- 32K chunks: `n_kv=8192/16384/24576/33024`, `n_samp=512/1024/1536/2064`, `sample_rank=256`, `cap=6144`,
  candidate mean `2897/3761/3786/3821`, max `4334/4459/4575/4649`, underflow `0`, overflow `0`, special
  `2047` in the first chunk (causal early tokens), candidate scratch `118–130 MiB` vs full score
  `256–1031.5 MiB` (**avoided 138–901 MiB/call**; the op runs per DSA layer).
- 299K full chunk: `n_kv=299008`, `n_tokens=8192`, `n_samp=18704`, `sample_rank=256`, `cap=6144`,
  candidate mean ~`3771–3899`, max `4893`, underflow `1` in a few chunks (real fallback row exercised,
  exact by oracle), overflow `0`, `special=2047` first chunk; full score `8960 MiB` vs candidate scratch
  `254 MiB` (**avoided 8706 MiB per DSA layer**).  `-lv 4` 32K/299K reserve lines show no full score tensor.

### 8.4 Performance and memory

All bench arms `llama-bench -p <P> -n 0 -ngl 99 -ncmoe 40 --host-experts auto -fa on -ctk q8_0 -ctv q8_0
-b 8192 -ub 8192 -r 1`, one R9700, idle, pinned `MOE_EXPERT_HEATMAP=load ROCBLAS_USE_HIPBLASLT=0`
except the 131K default arm.  Both arms also use STEP 1 mode 3 (`LLAMA_NEMOCHONK_SPARSE_TOPK=3`) so the
top-k mask is not materialised.

| prompt | I0 dense indexer (tok/s) | I1 filtered indexer (tok/s) | delta | log |
|---|---:|---:|---:|---|
| 32K pinned | 1490.19 | **1495.21** | +0.34 % | `step2-bench-pp32768-ub8192-pin-S3-I1.log` |
| 64K pinned | 1416.36 | **1431.91** | +1.10 % | `step2-bench-pp65536-ub8192-pin-S3-I1.log` |
| 131K default | 2403.36 | **2471.01** | +2.82 % | `step2-bench-pp131072-ub8192-default-S3-I1.log` |
| 299K pinned `llama-cli -lv4` | 939.6 (5:27) | **1025.0 (4:59)** | +9.1 % | `step2-299k-mode3-indexer1-census.log` |

64K new-path kernel trace (`profiles/64k-step2/`, before the final sample-batch batching): total kernel
`23,283.0 ms`; new op `2,902.6 ms` (12.5 %) = filter `2,577.0` + sample `256.2` + fallback `37.9` +
candidate radix `222.7` + map `27.2` + threshold/special ~`4.2`; dense baseline score+top-k was
`3,422.5 ms` (14.6 %), so the candidate path saves ~`520 ms` of kernel time at 64K (filter itself is ~6 %
slower than the dense score kernel; the saving is the eliminated full-row radix top-k).

**Memory / arena milestone (the STEP 1 negative finding is resolved):** 299K pinned `-lv 4` arm
(`results/step2-299k-mode3-indexer1-census.log`, `-c 300032 -ub 8192`, prompt-299008):
- startup `ROCm0` compute buffer reserve **`16,772.94 MiB -> 8,995.39 MiB`**;
- runtime last-chunk compute buffer **`15,616.00 MiB -> 8,192.00 MiB`**;
- expert-cache arena `~4.1 GiB (9 %)` -> **`18.0 GiB` (`GPU arena_resident 18018.9 MiB`)**, above the
  `8,225.3 MiB` floor with **no `below the floor` warning**;
- `ROCm_Host` compute buffer unchanged at `5,168.25 MiB` (base mask is a host input, not a GPU score).
  The remaining ~8 GiB compute buffer is not the indexer score (it is gone); future steps can profile what
  else grew with `n_kv` in mode 3.

### 8.5 Findings / open points

- Exactness holds for q8_0 (the validated model cache) and mask-only synthetic ties/ranges/boundaries;
  F16/F32 key caches are deliberately left on the dense path because RDNA4's dense WMMA4 indexer has a
  different rounding chain.  Matching WMMA4 would be a separate arithmetic port.
- Sample margin `r=256` (was 192) removed the ~1 % underflow fallback at 8K/32K; at 299K a rare 1 row per
  chunk still underflows and takes the exact fallback (max candidate 4893 vs cap 6144, ~20 % headroom).
  If long-context candidate max approaches the cap, raise `cap` or `r`; overflow remains exact via fallback.
- A model-wide forced-fallback arm (`LLAMA_NEMOCHONK_INDEXER_TOPK_FALLBACK=1`) is exact but very slow on the
  8K model (5 scored passes per row, one block per row; killed at 240 s), so the model-level fallback proof
  is the oracle forced arm plus the 299K census underflow row; the forced model run should use a ~2–4K
  token prompt if a full-model arm is needed later.
- 32K is ~flat because indexer+top-k is a smaller share there; the net win grows with context (131K +2.8 %,
  299K +9.1 % pinned) and the memory/arena recovery is the major STEP 2 win.  Filter-kernel overhead vs
  dense (~6 %) and sample pass (~1 %) are the remaining micro-tuning targets (larger key tile / fewer
  barriers), not correctness.

## 9. STEP 3 — expert batching / prompt-pass amortisation (2026-12-25)

**Status:** STEP 3 measurement-first survey complete and the low-risk staging/prompt-pass fixes are
implemented on the WIP branch; the layer-major multi-chunk prompt-pass prototype was **not warranted** by the
profile (see §9.4).  WIP code is on `~/llama.cpp` branch `wip/nemochonk-prefill` at commit `b27a1145a`
(base `311bdb4a0`, built in `build-rocm`).  Only `ggml/src/ggml-backend.cpp` moved.  Nothing is in
`patches/`, no delivery default or `TODO.md` item changed.  New default-off WIP switch
`LLAMA_NEMOCHONK_STEP3` (bitmask, default 0): bit 0 = stage the first wide graph instead of the
compute-stream gather; bit 1 = short decode-band tail gather fallback when the cache take-over declines.
Census: `LLAMA_NEMOCHONK_STEP3_CENSUS=1`, `-lv 4`.

### 9.1 Measurement-first: what STEP 3 actually costs on this model/box

**Caveat on the census sweep:** the first census sweep set `LLAMA_NEMOCHONK_INDEXER_TOPK_CENSUS=1`, which
calls `cudaStreamSynchronize` + a D2H copy per indexer call (`lightning-indexer-topk.cu`); its wall times are
therefore inflated and are **not** performance numbers.  Only its allocator/staging byte lines are used
below; all timing was re-run clean (no indexer census env) with `llama-bench` / `llama-cli`.

**Ubatch sweep (clean, `llama-bench -p P -n 0 -ngl 99 -ncmoe 40 --host-experts auto -fa on -ctk q8_0
-ctv q8_0 -b <b> -ub <UB> -r 1`, S3+I1; `-b = 8192` up to UB 8192 and `-b = UB` above, `-o md`; logs
`results/step3-bench-{pp8192,pp32768}-ub*-pin-S3-I1.log` and `step3-bench-default-*`):**

| prompt | `-ub 2048` | `-ub 4096` | `-ub 8192` | `-ub 12288` | `-ub 16384` |
|---|---:|---:|---:|---:|---:|
| 8K pinned (`ROCBLAS_USE_HIPBLASLT=0 MOE_EXPERT_HEATMAP=load`) | 1392.67 | 1521.20 | **1536.55** | 1532.61 | 1529.91 |
| 32K pinned | 1323.85 | 1412.91 | **1493.26** | 1482.95 | 1437.09 |
| 8K default (no pin) | — | — | 3208.12 | 3342.24 | 3323.14 |
| 32K default | 2031.15 | 2750.90 | 3161.73 | 3190.02 | 2862.56 |
| 64K default | — | — | **2906.44** | 2837.37 | 2644.61 |

- At 8K/32K pinned and 32K/64K default the warm sweet spot is **`-ub 8192`**; 12288 is within noise at 32K
  and **slower at 64K** (-2.4 %); 16384 regresses 32K default (-9.5 %) and 64K default (-9.0 %), and the
  production-default 32K/64K ub16384 arms print the allocator warning
  `auto arena 4105.5 / 3927.0 MiB is below the floor (8225.3 MiB ...)`.  **`-ub 16384` is not safe with the
  default arena**; 12288 at 32K pinned reaches compute buffer 6628 MiB / arena 15708 MiB (still above the
  8.2 GiB floor at 32K, but its 299K compute budget was not accepted without a dedicated 299K check).
- 8K prompt (8192 tokens) with `-b 12288/16384` only changes `n_batch` wrapping (the prompt is still one
  8192-token ubatch); the small difference there is run noise.

**Ubatch memory / staging census** (`llama-cli -f prompt -n 0 -lv 4`, no text arm; logs
`results/step3-census-pp*-pin-S3-I1.log`; the `device gather` column is the pre-STEP-3 first-chunk gather;
staging fills are `prefill fills: ok=` and host bytes are the full-table `BULK` copies):

| prompt | ub | compute buffer | auto arena | staged fills (`56` = one chunk) | host copies | gather calls |
|---|---:|---:|---:|---:|---:|---:|
| 8K | 2048 | 1898.08 MiB | 20616.8 MiB | 168 (3 chunks) | 137088.0 MiB | 56 |
| 8K | 4096 | 2896.92 MiB | 19545.8 MiB | 56 (1 chunk) | 45696.0 MiB | 56 |
| 8K | 8192 | 3996.99 MiB | 18474.8 MiB | 0 | 0 | 56 |
| 8K | 12288 | 4496.40 MiB | 17939.2 MiB | 0 | 0 | 56 |
| 8K | 16384 | 4496.40 MiB | 17939.2 MiB | 0 | 0 | 56 |
| 32K | 2048 | 2003.68 MiB | 20349.0 MiB | 840 (15 chunks) | 444111.2 MiB | 56 |
| 32K | 4096 | 3108.12 MiB | 19278.0 MiB | 392 (7 chunks) | 319872.0 MiB | 56 |
| 32K | 8192 | 4419.39 MiB | 17850.0 MiB | 168 (3 chunks) | 137088.0 MiB | 56 |
| 32K | 12288 | 6628.26 MiB | 15708.0 MiB | 112 (2 chunks) | 91392.0 MiB | 56 |
| 32K | 16384 | 8837.13 MiB | 13476.8 MiB | 56 (1 chunk) | 36845.9 MiB | 56 |

One full host-expert set is **45 696 MiB = 44.6 GiB** (56 tables × 512 experts × 1.59 MiB): every staged
chunk moves it again.  At 32K/ub8192 that is 137 GiB in 3 staged chunks; at 299K/ub8192 it is 37 chunks ×
45 696 MiB = 1.69 TiB (`prefill fills: ok=2072 ... host_copies=1690752.0 MiB` in the STEP-3 299K log).

**Existing staging transport knobs at 32K pinned / ub8192** (all `llama-bench -r 1`, logs
`results/step3-stage-*-pp32768-ub8192-pin-S3-I1.log`):

| arm | tok/s | reading |
|---|---:|---|
| default | 1498.47 | auto `stage_bulk_form` |
| `MOE_HOST_POOL_STAGE_BULK=2` (hybrid, default merge floor) | 1494.22 | within noise |
| `MOE_HOST_POOL_STAGE_BULK=2 MOE_HOST_POOL_STAGE_MERGE_FLOOR=0` | 1491.37 | within noise |
| `MOE_HOST_POOL_STAGE_BULK=1` | 1467.75 | same auto bulk form, run spread |
| `MOE_HOST_POOL_STAGE_BULK=0` (two-tier kernel) | 1280.05 | -14.6 % |
| `GGML_SCHED_DEVGATHER=1` (force gather every chunk) | 1393.22 | -7.0 % |

- The staging transport is materially better than the gather/two-tier arms; the warm measured pass pays the
  host copy behind compute (pipeline hides it at ub8192), so the per-chunk copy volume is not the wall
  bottleneck once the ubatch is wide.
- **Auto-form flip-flop:** `stage_bulk_form()` switches bulk/hybrid at a calibrated 50 GB/s link, and this
  box calibrates between **49.8 and 55.2 GB/s** run to run (the logs show both forms on identical
  configs).  Both forms are within ~2 % at 32K; hybrid does move fewer host bytes.  This is environmental
  variance, not a STEP 3 win; a later promotion should pin/damp the threshold or state it explicitly.

**Pinned 32K kernel traces (clean, no census env):**
`~/.cache/rdna-boosts/nemochonk-prefill/profiles/32k-ub{8192,12288}-pin-step3/`.
At `-ub 8192` the prompt phase (24.0 s wall, 22.8 s kernel busy) breaks down as: dense exact-order BF16
`mmb_bf16_exact_kernel` **12 955.6 ms (64.6 % of kernel time; this is the `ROCBLAS_USE_HIPBLASLT=0` pin,
not the production default)**, routed experts + MoE FFN **3762.6 ms (16.5 %)**, GDP recurrent
**1682.7 ms (7.4 %)**, host-expert staging kernels **1175.0 ms (5.1 % : 600.9 ms gather first chunk +
571.3 ms 934 tiny stage kernels in the short checkpoint chunk)**, indexer **817.5 ms (3.6 %)**, attention
FA + sparse mask **581.4 ms (2.5 %)**, other dense ~50 ms.  At `-ub 12288` staging kernels fall to
**685.6 ms (3.1 %: 682.9 ms gather + no short-tail burst because the checkpoint split does not land on a
14-token chunk at that batch width)**, routed experts to 3443.3 ms (-8.5 %), GDP/attention/indexer flat,
so the warm difference is ≈ -0.7 % (12288 has slightly worse 32K pinned warm throughput) while the fresh
single-process difference is +4.4 % (see §9.3).

**The two fixed overheads STEP 3 actually targeted:**
1. **First wide graph is forced to gather.**  `sched_stage_exposure_decides()` returns false whenever
   `!sched->pipe_wide_prev`, so the very first wide chunk after load runs the compute-stream
   `moe_cache_gather_kernel` over the whole used host set (**600–683 ms serialised on compute**), even
   though the slab transport region is already carved and the 2-buffer pipeline could hide the fill
   behind the splits.  This is paid on every fresh process (llama-cli / one-shot server request).
2. **Short decode-band chunk/tail fallback.**  llama-cli/server context checkpoints split the prompt into
   short chunks (`checkpoint_offsets = {4 + n_ubatch, 4}`; e.g. 32K = 3×8192 + **14** + 8188 + **4**).
   A ≤ band (16-token) chunk takes the decode path; where a table is stood down (prefill compute-buffer
   eviction), `moe_cache_update_host` declines and the scheduler copies the used experts in one
   `set_tensor_async` run per used run: the 32K pinned trace shows **934 `moe_cache_stage_kernel` launches
   in 758 ms** and `scheduler pageable-master fallback: 934 ranges, 1693.0 MiB`, costing ~1.1 s for the
   14-token chunk.  At ub16384 the same tail grows to 1572 ranges / 2963.5 MiB (more stood-down tables).

### 9.2 Implementation (WIP `LLAMA_NEMOCHONK_STEP3`, default off)

`ggml/src/ggml-backend.cpp` only:
- `bit 0 (1)` — `sched_stage_exposure_decides()` lets the first wide graph evaluate the exposure rule
  instead of returning "gather" solely because `pipe_wide_prev` is false.  With a carved region and
  exposure > the form threshold it selects STAGE; the 2-buffer pipeline fills buffer 0 then overlaps
  the rest with the split compute.  Logs `STEP3 stage-first: ... -> STAGE`.
- `bit 1 (2)` — in `ggml_backend_sched_copy_input()`, if `moe_cache_update` declines, try the device
  `moe_cache_gather` hook before the per-used-run copy when the ids tensor is on-device.  Same stream as
  `update_host` (its arena fills are ordered), one gather kernel per table, no id readback fragmentation.
  Logs `STEP3 tail-gather: n_tok=... n_used=... n_expert=... table=... rows/expert=...`.
- `LLAMA_NEMOCHONK_STEP3_CENSUS=1` also prints `STEP3 pass census: n_tok=... staged_tables=...
  host_bytes=... n_used=... n_expert=... rows_per_expert=...` per staged graph (one per pass).
- Default mode 0 is a no-op: no new allocations, no change to any arithmetic or dispatch; the delivery
  default is unchanged.

**Non-vacuity census (`32K`, ub8192, STEP3=3, `-lv 4`, log
`results/step3-switch-pp32768-ub8192-mode3-census.log`):**
```
STEP3 stage-first: first wide graph n_tok=8192 exposed=32463.1 MiB us/tok=83.7 vs 38.0 -> STAGE
STEP3 pass census: n_tok=8192 staged_tables=56 host_bytes=45696.0 MiB n_used=10 n_expert=512 rows_per_expert=160.00
... (three 8192 passes + the 8188 pass)
STEP3 tail-gather: n_tok=14 n_used=10 n_expert=512 table=816.0 MiB rows/expert=0.27   (17 tables)
device gather: 17 calls (17 pool-backed, 0 by the used-expert bitmap)
prefill fills: ok=224 ... host_copies=131356.9 MiB ... BULK 224 calls ...
```
All 4 wide passes now stage (baseline only staged 3; the first was the 56-call gather), and the 17
stood-down table tail-gathers replace the 934-range/758 ms fallback.

### 9.3 Oracles and results

All fresh-process arms use `llama-cli -f prompts/prompt-<P>.txt -n 0 --no-display-prompt --single-turn
-ngl 99 -ncmoe 40 --host-experts auto -fa on -ctk q8_0 -ctv q8_0 -b 8192 -ub 8192`, pinned
`MOE_EXPERT_HEATMAP=load ROCBLAS_USE_HIPBLASLT=0`, S3+I1, `MOE_HOST_POOL_STAGE_BULK=1` for the isolated
A/B (no `LLAMA_NEMOCHONK_*_CENSUS`).  Logs `results/step3-ab-*`, `step3-iso-*`, `step3-fresh-*`.

| prompt | mode 0 (baseline) | mode 3 (both bits) | delta | log |
|---|---:|---:|---:|---|
| 8K fresh pinned (2 reps) | 1312.95 tok/s | 1407.75 tok/s | **+7.2 %** | `step3-ab-pp8192-ub8192-r{1,2}-*-bulk1.log` |
| 32K fresh pinned (2 reps) | 1359.85 tok/s | 1419.70 tok/s | **+4.4 %** | `step3-ab-pp32768-ub8192-r{1,2}-*-bulk1.log` |
| 64K fresh pinned | 1326.9 tok/s | 1362.1 tok/s | **+2.7 %** | `step3-fresh-pp65536-mode{0,3}-pin.log` |
| 131K fresh pinned | 1241.7 tok/s | 1252.5 tok/s | **+0.9 %** | `step3-fresh-pp131072-mode{0,3}-pin.log` |

**Bit isolation (fresh pinned, `bulk1`):**

| prompt | mode 0 | mode 1 (stage-first) | mode 2 (tail-gather) | mode 3 |
|---|---:|---:|---:|---:|
| 8K | 1311.3 | **1403.1** (+7.0 %) | 1313.7 (+0.2 %, inert: no stood-down table) | 1404.2 |
| 32K | 1357.3 | **1379.7** (+1.7 %) | **1392.1** (+2.6 %) | **1417.7** (+4.5 %) |

The fixed saving is ~0.9–1.1 s per fresh prompt (0.6–0.7 s first-chunk gather + ~0.3–0.7 s tail), so the
percentage shrinks with context length; at 299K it is below 1 % of a ~4:48 prompt.

**Warm aligned `llama-bench` (no tail, warmup primes `pipe_wide_prev` — expected unchanged):**
pinned 32K mode3 `1488.84` vs baseline `1498.47` (-0.6 % run spread), pinned 64K mode3 `1427.46` vs
baseline `1431.91` (-0.3 %).  `llama-bench -p 32782` (14-token tail but no checkpoint split) read
`1419.63 -> 1421.85` (flat: the warm measured pass re-uses the decoded graph state, and the no-checkpoint
tail does not land on the stood-down table set the same way); the fresh llama-cli tail arm is the one
that exercises the checkpoint split.

**299K milestone (`llama-cli -f prompt-299008.txt -n 0 -c 300032 -ub 8192 -lv 4`, pinned, S3+I1,
mode 3, no indexer census sync; log `results/step3-299k-mode3-lv4-pin.log`):**
- prompt eval **287.91 s / 299 022 tokens = 1038.60 tok/s** (4:47.9; STEP 2 log with the indexer census
  sync was 291.73 s / 1025.01 tok/s = 4:59.7);
- startup `ROCm0` compute buffer reserve **8995.39 MiB** (unchanged from STEP 2), auto arena **11959.5
  MiB** (> the 8225.3 MiB floor, **no `below the floor` warning**); final
  **`GPU arena_resident 18018.9 MiB`**;
- `prefill fills: ok=2072 (=37 chunks × 56 tables) host_copies=1690752.0 MiB` (the first chunk is now
  staged instead of gathered; the 4110-token checkpoint split chunk is staged too; no fallback warning).

**Correctness oracles (all green):**
- 8K same-seed greedy text (prompt-8192, `-n 20 --seed 42 --temp 0`, pinned, S3+I1, mode 3):
  `117 chars sha=77e8cc853f26` — identical to STEP 2 (`results/step3-8k-text-mode3.log`).
- Final-token logits (`tools/logits-dump` + `tools/compare-logits.py`), mode 3 vs the STEP 2 dumps:
  8K `mean_KLD=0.000000 same_top1=True maxabs=0.000000` (`step3-logits-8192-ub8192.bin`), 32K
  `0.000000 / True / 0.000000` (`step3-logits-32768-ub8192.bin`) — **bit-identical**.
- 32K prefill-logit KLD gate vs the existing base (`scripts/gate-prefill-logits.sh --model <model>
  --base ~/.cache/rdna-boosts/nemochonk-prefill/kld-32768-ub8192.kld --ctx 32768 --chunks 1 --ub 8192
  --kv q8_0 --pin "MOE_EXPERT_HEATMAP=load,ROCBLAS_USE_HIPBLASLT=0" --candidate-env
  "LLAMA_NEMOCHONK_SPARSE_TOPK=3 LLAMA_NEMOCHONK_INDEXER_TOPK=1 LLAMA_NEMOCHONK_STEP3=3"
  --extra "-ncmoe 40 --host-experts auto"`): **mean KLD 0.000570, same-top-p 98.968 % PASS**
  (`results/step3-kld-32768-gate.log`), identical to STEP 2; GPU fault check clean.
- MTP verify: 8K prompt, `-n 20 --seed 42 --temp 0`, plain `--spec-type none` vs
  `--model-draft mtp-...Q8_0.gguf --spec-type draft-mtp --spec-draft-n-max 3 --spec-draft-p-min 0.05`,
  mode 0 and mode 3 all read `117 chars sha=77e8cc853f26` (`results/step3-mtp-8k-mode{0,3}-{none,draft}.log`)
  — draft verify does not move the text, and mode 3 leaves it unchanged.
- Memory/arena at 8K/32K is byte-identical to the baseline (same compute buffer / auto arena table in
  §9.1); no new allocation in either mode.

### 9.4 Findings / open points

- **STEP 3 exit criterion (a) is met** for the low-risk direction: the profile shows host staging is
  hidden behind compute at `-ub 8192` (kernel staging share 5.1 % pinned / ~10 % unpinned, mostly the
  first-chunk gather and the short-tail burst), and wider ubatches do not buy a warm win (12288 flat/-
  2.4 % at 64K; 16384 regresses and drops the production-default arena below its floor at 32K/64K).
- **A layer-major multi-chunk prompt-pass prototype is not warranted on this evidence.**  Its expected
  upside is the remaining host-copy volume and rows/expert: at ub8192 the copies are already hidden and
  the 32K forced-ub12288/16384 arms show only ~0-1 % warm gain (or a regression) once the fixed
  first-chunk/tail overhead is removed.  Against that it needs K-chunk activation storage (hundreds of
  MiB), chunk-sequential KV/GDP state ordering, and a new graph runner in `llama_context`; the measured
  ceiling is below the risk/effort of STEP 4 (RDNA4 MXFP4 grouped kernel) and STEP 5 (GDP rectangular
  state), which own 16.5 % + 7.4 % of the pinned kernel time (and more of the production default).
- **Auto staging-form threshold (`50 GB/s`) sits on this box's calibration noise** (49.8–55.2 GB/s), so
  runs flip between `BULK=1` and `BULK=2`; both are within ~2 % warm at 32K, but the host bytes /
  staging-kernel mix changes.  If these staging paths are ever promoted, record the calibrated link and
  pin the form for A/Bs; do not compare two fresh runs without checking which form the log chose.
- **The short-tail fallback (`bit 1`) runs in the decode-band path after `moe_cache_update` declines.**
  It is exercised here by 17 stood-down tables at the 32K 14-token checkpoint chunk; logits/KLD/text/MTP
  are exact.  Before any promotion it still owes the host-pool / MTP / 3-device gates and a decode-arm
  timing check (the default-off switch keeps it out of the current delivery).
- **Measurement note for future STEP 3 work:** `llama-bench -p P` warm reps have no checkpoint short
  chunks and prime `pipe_wide_prev`, so they do not show either fix; use `llama-cli -f prompt` (fresh) or
  a non-multiple `-p` / server prompt split to see the fixed ~1 s per-prompt overhead.

## 10. STEP 4 — RDNA4 MXFP4 grouped expert path (2026-12-25)

**Status:** STEP 4 measurement-first baseline and the first RDNA4 MXFP4 grouped-expert
implementation are complete on the WIP branch; nothing is in `patches/`, no delivery default or
`TODO.md` item changed.  WIP code is on `~/llama.cpp` branch `wip/nemochonk-prefill` at commit
`34824f106` (base `b27a1145a`, built in `build-rocm`).  Files moved:
`ggml/src/ggml-cuda/common-context.cuh`, `ggml/src/ggml-cuda/ggml-cuda-try-fuse.cu`,
`ggml/src/ggml-cuda/mm.cu`, `ggml/src/ggml-cuda/mmb.cu`, `ggml/src/ggml-cuda/mmb.cuh`,
`ggml/src/ggml-cuda/mmq.cu`, `ggml/src/ggml-cuda/mmq.cuh`.

Default-off WIP switch `LLAMA_NEMOCHONK_MXFP4_EXPERT` (bitmask, `0` = current MMQ path):
- `1` (bit 0): enable the exact per-32 Q8_1 x MXFP4 INT8-WMMA grouped/tiled routed-expert
  kernel (`mmb_routed_exact_gemm_kernel<128,128,2>` / `<64,32,2>`) on RDNA4 (`gfx12`).  This is
  the existing gfx11 exact routed path activated for gfx12; its activation-cache pool-stack
  acquisition was moved before the plain pool temporaries (the VMM pool's LIFO assertion aborted
  otherwise).  Weights stay packed MXFP4, dequantised to int8 codes in registers/LDS with the
  UE8M0 scale applied per 32-block; activations are the exact per-32 Q8_1 cache.
- `2` (bit 1): RDNA4 Clamped-ReLU² (`SCALE->TANH->SCALE->RELU->SQR`) one-kernel fusion
  (`ggml_cuda_ffn_act_f32_try_fuse`), plus the Q8_1 cache producer when the downstream MUL_MAT(_ID)
  is in the same split.  Bit-identical to `softcap_f32` + `op_relu_sqr`.
- `4` (bit 2): routed-compact MMQ MXFP4 comparison arm (`mul_mat_q_routed_compact`, exact MMQ
  arithmetic, J bands for MXFP4).  Neutral; kept only as an A/B arm.
- `8` (bit 3): optionally fuse the routed up MUL_MAT_ID epilogue with its Clamped-ReLU² chain
  (writes the activated F32 result into the SQR tensor and skips the 5 chain nodes).  Bit-identical;
  neutral at 32K; kept as an experimental arm.

Census: `LLAMA_NEMOCHONK_MXFP4_EXPERT_CENSUS=1` (aggregated at context teardown, no per-call sync):
`NEMOCHONK_MXFP4_EXPERT_CENSUS dev=0 mode=3 path=exact_int8_wmma weights=mxfp4_packed_lds_int8
act=q8_1_per32 calls=224 tokens=1835008 slots=18350080 experts=114688 avg_rows_per_expert=160.00
big_launches=224 small_launches=224 act_fused=0` (32K, 4 chunks x 28 MoE layers x up/down;
`act_fused=28` in mode 11 at 8K).  The op-matrix run under mode 3 reports `calls=18 tokens=2322
slots=5418 experts=120 avg_rows_per_expert=45.15`, proving the new path is exercised by
`test-backend-ops`, not vacuous.

### 10.1 Measurement-first: current routed-expert path and op-level baseline

**Dispatch confirmation on gfx1201** (rocprofv3 on the new WIP harness
`wip/nemochonk-prefill/tools/mmid-bench`, `~/.cache/rdna-boosts/nemochonk-prefill/profiles/step4-mmid-base/`):
the current MXFP4 MUL_MAT_ID runs `mul_mat_q<(ggml_type)39 (MXFP4),80,...>` with 256 threads
(32x8) and 192 VGPR; grid x up = 32 M-tiles (M=4096/128), down = 6 M-tiles (M=768/128),
grid y = `ntj = min(T*n_used, ceil(T*n_used/J) + 512)` = 1536 at 160 rows/expert; source
act is quantised by `quantize_mmq_q8_1` (`src1` F32 from the graph).  At 240 rows/expert the
generic J chooser picks `mul_mat_q<MXFP4,128>` (1472 y-blocks).  MMB routed is not reached on
RDNA4 by default (`mmb_routed_flag()` default 0 and the routed predicate is RDNA3/RDNA3_5-only),
and the existing `prefill MoE fusions` census remains `mmb_glu=0/0 mmq_triple=0/0 pair=0/0
swiglu_down=0/0`.

**Op-level baseline** (`mmid-bench -type f32 -iters 5`, 512 experts, n_used=10, M/K as shown,
round-robin routing so every expert receives ~R rows; GPU best-of-5, including the op's own
activation quantise; logs `results/step4-mmid-bench-*.log`):

| shape | rows/exp (T) | mode 0 MMQ tok/s (TFLOPS) | mode 1 grouped (TFLOPS) | mode 4 compact MMQ (TFLOPS) |
|---|---:|---:|---:|---:|
| up M=4096 K=768 | 32 (1639) | 33.29 | 32.56 | 32.88 |
| up | 64 (3277) | 39.73 | **57.02** | 35.50 |
| up | 128 (6554) | 42.05 | **79.24** | 42.08 |
| up | 160 (8192) | 46.40 | **61.43** | 45.83 |
| up | 240 (12288) | 49.52 | **78.17** | 48.89 |
| down M=768 K=4096 | 32 | 39.45 | 29.76 | 37.51 |
| down | 64 | 52.23 | 48.09 | 43.00 |
| down | 128 | 52.96 | **61.86** | 53.22 |
| down | 160 | **59.86** | 32.53 | 60.13 |
| down | 240 | **62.09** | 26.79 | 62.20 |

Interpretation: the grouped exact INT8-WMMA kernel is a large win on the up projection (`M=4096`,
small K=768) once an expert has >=64 rows and on down at exactly one BN=128 tile (128 rows).  On
down at 160/240 rows it loses badly: the fixed BN=128 tile splits 160 rows into 128+32 (2 tiles
doing 256 columns of work and re-reading weights twice), while the generic MMQ chooser picks
J=80/128; the grouped kernel's activation gather from original token-slot order also loses the
row-streaming locality the compact quantise gives MMQ.  The model's real routing distribution is
more skewed (small kernel `<64,32>` handles the low-count experts; trace below), so the grouped
path still wins on the model; for promotion a shape- or tail-aware down tiling is needed.
The compact-MMQ comparison arm (bit 2) is within noise of the current plain MMQ at every shape.

A negative experiment was recorded and reverted: storing the Q8_1 int8 activation K-block-major
`[kb64][row][64]` (`results/step4-mmid-bench-mode1t-f32.log`) made down 160/240 rows *slower*
(29.26 / 45.90 ms vs 15.8 / 28.8 ms, kernel 26.8 ms vs 12.6 ms at 160) because the kernel lost the
per-row sequential K stream (prefetch/first-touch locality); the activation cache remains the
existing row-major per-32 Q8_1 layout.

**Op-level correctness** (`mmid-bench --check`, GPU vs CPU backend at the real dimensions):
up/rows32 NMSE `3.461e-8` maxabs `0.336`; up/rows160 NMSE `3.491e-8` maxabs `0.559`;
down/rows32 NMSE `3.482e-8` maxabs `0.540`; down/rows160 NMSE `3.489e-8` maxabs `0.609`
(logs `results/step4-mmid-check-{up,down}-mode3.log`; well inside the 5e-4 op-matrix tolerance).
The existing `test-backend-ops` matrix (dynamically linked against the current WIP library) passes
**134/134** `MUL_MAT_ID` MXFP4 cases and **99/99** `MUL_MAT` MXFP4 cases under mode 3
(`results/step4-test-mmid-mxfp4-mode3.log`, `results/step4-test-mmat-mxfp4-mode3.log`, with the
census above proving 18 calls hit the new path).  Against the existing GPU MMQ chain the arithmetic
is bit-identical (model logits KLD 0.000000 below).

### 10.2 Model oracles (mode 3 = grouped kernel + activation fusion; S3+I1+STEP3=3)

- **8K same-seed greedy text** (`prompt-8192.txt`, `-n 20 --seed 42 --temp 0`, pinned
  `MOE_EXPERT_HEATMAP=load ROCBLAS_USE_HIPBLASLT=0`): `117 chars sha=77e8cc853f26`
  (`results/step4-8k-text-mode3.log`) — identical to STEP 2/3.
- **Final-token logits** (`tools/logits-dump` + `tools/compare-logits.py`, pinned): mode 3 vs
  STEP 3 dumps 8K `mean_KLD=0.000000 same_top1=True maxabs=0.000000`
  (`step4-logits-8192-mode3.bin`), 32K `0.000000 / True / 0.000000`
  (`step4-logits-32768-mode3.bin`).  Mode 11 (with up-epilogue fusion) 8K also 0.000000
  (`step4-logits-8192-mode11.bin`).
- **32K prefill-logit KLD gate** (existing base `~/.cache/rdna-boosts/nemochonk-prefill/kld-32768-ub8192.kld`):
  **mean KLD 0.000570, same-top-p 98.968 % PASS** (`results/step4-kld-32768-gate.log`), identical
  to STEP 1/2/3; GPU fault check clean.
- **MTP verify** (`--model-draft mtp-...Q8_0.gguf --spec-type draft-mtp --spec-draft-n-max 3
  --spec-draft-p-min 0.05`, 8K prompt, mode 3): plain `--spec-type none` and draft both read
  `117 chars sha=77e8cc853f26` (`step4-mtp-8k-mode3-{none,draft}.log`).
- **Decode** (`llama-bench -p 0 -n 32 -ub 512`, pinned): mode 0 `35.78 t/s` vs mode 3 `36.94 t/s`
  (within run noise; the grouped path is gated to `T>=64`, decode/verify stay on MMVQ).

### 10.3 Performance and memory

**Warm aligned `llama-bench`** (`-p <P> -n 0 -ngl 99 -ncmoe 40 --host-experts auto -fa on
-ctk q8_0 -ctv q8_0 -b 8192 -ub 8192 -r 1 -o md`; pinned arms include
`MOE_EXPERT_HEATMAP=load ROCBLAS_USE_HIPBLASLT=0 MOE_HOST_POOL_STAGE_BULK=1`; logs
`results/step4-bench-*.log`):

| prompt | arm | mode 0 (MMQ) | mode 3 (STEP 4) | delta |
|---|---|---:|---:|---:|
| 32K pinned | warm bench | 1489.13 | **1541.25** | **+3.5 %** |
| 64K pinned | warm bench | 1431.08 | **1472.55** | **+2.9 %** |
| 131K production default | warm bench | 2491.98 | **2618.28** | **+5.1 %** |

**Fresh `llama-cli` pinned prompt** (`-f prompt-<P>.txt -n 0 --no-display-prompt --single-turn`,
same flags, S3+I1+STEP3=3, `MOE_HOST_POOL_STAGE_BULK=1`; logs `results/step4-ab2-*.log`):

| prompt | mode 0 | mode 2 (fusion only) | mode 3 (grouped+fusion) | mode 11 (+epilogue) |
|---|---:|---:|---:|---:|
| 8K | 1407.8 t/s | 1422.6 t/s (+1.1 %) | **1444.0 t/s (+2.6 %)** | 1449.9 t/s (+3.0 %) |
| 32K | 1419.9 t/s | 1449.4 t/s (+2.1 %) | **1469.1 t/s (+3.5 %)** | 1466.8 t/s (+3.3 %) |

(The mode-2 fresh arms are from `results/step4-ab-pp*-mode2.log`; mode 0/3/11 from the final-build
`step4-ab2-*` logs.  Mode 11's epilogue fusion is bit-identical but neutral, so mode 3 is the
recommended WIP arm.)

**Kernel trace (32K pinned, `-ub 8192`, mode 3)** —
`~/.cache/rdna-boosts/nemochonk-prefill/profiles/32k-ub8192-pin-step4-mode3/` (total kernel
20 722.8 ms; baseline STEP 3 trace 22 963.7 ms, noting the baseline trace predates the STEP 3
switch/fusion comparison):
- grouped kernel `mmb_routed_exact_gemm_kernel<128,128,2>` big 1263.1 ms + small `<64,32,2>` 135.5 ms
  (versus baseline `mul_mat_q<MXFP4,80>` 1760.6 ms);
- activation quantise `mmb_q80_quant_act_kernel` 351.8 ms (versus `quantize_mmq_q8_1` 560 ms);
- routed/shared/dense activation `ffn_act_f32_kernel` 639.3 ms replacing `softcap_f32` 620.0 +
  `op_relu_sqr` 600.4 ms;
- dense exact-order BF16 `mmb_bf16_exact_kernel` remains 13 017.4 ms (62.8 %, the pinned dense
  path — STEP 6 territory); indexer filter 722.9 ms; sparse attention 544.3 ms; GDP/staging unchanged.

**299K milestone (mode 3, pinned `-lv 4`, `-c 300032 -ub 8192`, prompt-299008;
`results/step4-299k-mode3-lv4-pin.log`):**
- prompt eval **1057.9 tok/s** (STEP 3 mode 3: 1038.60 tok/s);
- startup `ROCm0` compute buffer reserve **8995.39 MiB** (unchanged), startup expert-cache arena
  **11 959.5 MiB** above the **8225.3 MiB** floor with **no `below the floor` warning**; final
  **`GPU arena_resident 18018.9 MiB`**;
- `prefill fills: ok=2072 host_copies=1690752.0 MiB` (same staging set/bytes as STEP 3; the
  grouped path's Q8_1 cache buffer is the same size as the MMQ quantise buffer);
- census: `calls=2072 tokens=16745008 slots=167450080 experts=1060864 avg_rows_per_expert=157.84`.

### 10.4 Findings and open points

- **The exact INT8-WMMA per-32 path is numerically exact** at op and model level (0.000000 logits,
  0.000570 / 98.968 % KLD gate identical), so the BF16-dequant/WMMA variant was not pursued as the
  default direction: it would be a family switch (BF16 activation precision) and doubles activation
  bandwidth, while the packed MXFP4 -> int8 LDS dequant is exact and already faster than MMQ on the
  up projection.  If a lossy BF16 arm is wanted for a future A/B, it would need its own KLD record.
- **Down projection tiling is the main remaining weakness**: fixed BN=128 + per-token gather loses
  at 160/240 rows/expert on uniform routing.  Next work should add a tail-aware/flexible token tile
  (e.g., BN=64/96 bands, or mixed big+tail descriptors) and/or compact the activation gather; the
  model-level win so far comes from up + activation fusion + skewed expert counts.
- **The Q8_1 cache cannot be carried across the split boundary** between the up+activation split and
  the down MUL_MAT_ID split (the backend clears per-compute caches at split end), so the down op
  still runs its own `mmb_q80_quant_act_kernel` (351.8 ms at 32K).  Fusing the activation into the
  down split (or the up epilogue) still owes a cross-split design; the up-epilogue bit (8) removes
  the raw up output round-trip but its tanh epilogue cost was neutral at 32K.
- **No delivery action taken**: all switches default off, delivery default unchanged, no `TODO`
  change, no block proposed.  Before any promotion: re-run the full release gates on the release
  tree, record the 3-device / host-pool / MTP gates and the B300/131K perf, and resolve the down
  tiling loss.

## 11. STEP 4b — tail-aware MXFP4 grouped tiling and down-projection fix (2026-12-25)

**Status:** STEP 4b implemented and measured on the WIP branch; nothing in `patches/`, no delivery
default or `TODO.md` change, no block proposed.  WIP code is on `~/llama.cpp` branch
`wip/nemochonk-prefill` at commit `bd83c0476` (base `34824f106`, amended for the row-distribution
debug helper; built in `build-rocm`).  Files moved: `ggml/src/ggml-cuda/mmb.cu`, `mmb.cuh`.

`LLAMA_NEMOCHONK_MXFP4_EXPERT` remains a default-off bitmask; the bit-0 grouped path now uses
tail-aware tiling by default.  New bits: `16` restores the STEP 4 fixed BN=128/32 tiling as the
A/B control; `32` enables the compact-order Q8_1 activation gather comparison arm (refuted, below).
The recommended WIP configuration is unchanged at `LLAMA_NEMOCHONK_SPARSE_TOPK=3
LLAMA_NEMOCHONK_INDEXER_TOPK=1 LLAMA_NEMOCHONK_STEP3=3 LLAMA_NEMOCHONK_MXFP4_EXPERT=3`.
Diagnostic added: `LLAMA_NEMOCHONK_MXFP4_EXPERT_DEBUG=1` prints one `NMX_ROWS` per-call row-count
distribution line (syncs per call; never a timing arm).  The normal `_CENSUS=1` line now also reports
`tiling=tail_32_64_96_128` or `fixed_128_32`.

### 11.1 Measurement-first: what the down projection actually costs

Re-running the STEP 4 `mmid-bench` with `--ids random` (balanced pseudo-random routing, added as
`--ids round|contig|random`; default `round` preserves the STEP 4 table) exposed that the old
round-robin benchmark is pathological for the gather: expert `e` gets rows `r ≡ e (mod 512)`, so
source rows are exactly 512 flat rows apart (`2 MiB` per row for K=4096).  At T=8192/12288 (all
buffers exact MiB multiples) that aliases cache/DRAM sets: T=8192 read `15.8 ms` down 160, while
`T=8193` (one extra token) read `9.5 ms`.  It also counts the down activation Q8_1 quantise inside
the op time (~3.4 ms of the 8.9 ms at 160 rows), which the up projection does not pay (its
activation is only `T×768×4` vs down `10×T×4096×4` = 1280 MiB).

Model distribution (`NMX_ROWS` debug, 8K prompt, one 8188-token chunk, 28 MoE layers, up and down
share the routing; `min=0 max=6900 avg=159.92` over 512 experts, buckets `<32 / 32-63 / 64-95 /
96-127 / 128-191 / 192-255 / >=256`): **46.2 % / 11.0 % / 8.1 % / 5.9 % / 8.2 % / 5.2 % /
15.3 %** of expert slots.  The model is heavily skewed toward tiny experts, despite the 160-slot
average; a fixed BN=128 tile therefore over-computes most experts.  Log
`results/step4b-8k-rows-debug.log`.

Op-level baseline (`tools/mmid-bench -s both --rows 32,64,128,160,240 -iters 10 --ids random`,
512 experts, n_used=10, F32 activation; logs `results/step4b-mmid-random-mode*.log`):

| shape | rows/exp | mode 0 MMQ | grouped + tail (mode 1) | grouped fixed (mode 17) | compact gather (mode 33) |
|---|---:|---:|---:|---:|---:|
| up M=4096 K=768 | 32 | 2.915 ms | 2.182 ms | 3.396 ms | 2.175 ms |
| up | 64 | 3.696 | 2.989 | 3.801 | 2.998 |
| up | 128 | 7.149 | 4.621 | 4.577 | 4.637 |
| up | 160 | 8.005 | 6.550 | 7.383 | 6.565 |
| up | 240 | 10.434 | 8.753 | 8.740 | 8.796 |
| down M=768 K=4096 | 32 | 2.624 | 2.766 | 3.464 | 2.636 |
| down | 64 | 3.993 | 3.586 | 4.109 | 3.622 |
| down | 128 | 7.825 | 5.885 | 5.774 | 6.206 |
| down | 160 | 8.541 | 8.576 | 8.879 | 8.965 |
| down | 240 | 11.850 | 10.723 | 10.683 | 12.100 |

(Mode 1 is bit 0 grouped + tail tiling; mode 17 is bit 0 + bit 4 legacy fixed tiling; mode 33 is bit
0 + bit 5 compact gather.  The activation-fusion bit 1 is inert in the op harness, so mode 3 has the
same op figures as mode 1.)  With model-like routing the STEP 4 fixed grouped kernel already won at
240 rows and lost mainly at 160; tail tiling brings down 160 to parity with MMQ (`8.576` vs
`8.541` ms) and keeps the 64/128/240 wins (+10 %/+25 %/+10 %), while up improves at every shape
(tail tiling splits the 128..255 padded second tile and the tiny-expert tiles).  Supplementary
single-band points (`--ids random`): down 48 `3.850 -> 2.976`, 80 `4.502 -> 4.254`, 96 `5.001 ->
4.942`, 144 `8.778 -> 7.932`, 192 `9.540 -> 9.461` ms (fixed -> tail).  Down 32 rows remains ~5 %
slower than MMQ (`2.766` vs `2.624`; tiny-expert shape).

### 11.2 Implementation

- **Tail-aware descriptor builder** `mmb_build_desc_tail`: for `cnt <= 128`, one tile of the smallest
  class in `{32, 64, 96, 128}` that covers the expert; for `cnt > 128`, `cnt/128` full BN=128 tiles
  plus a BN=64 or BN=32 tail when `rem <= 64`, else one more BN=128 (a 96-row *tail* measured 3.3 %
  slower than a padded 128 at 224 rows, so BN=96 is single-tile only).  The descriptor high 16 bits
  carry the tile's row offset in 32-row units, and the kernel takes an `off_unit` argument (old
  callers pass 0 and keep `jt * BN`).  New kernel geometries: `<128,96,2>`, `<128,64,2>`,
  `<128,32,2>`; the existing `<64,32,2>` stays for the legacy fixed mode.  The arithmetic and
  per-32 Q8_1 x MXFP4 INT8-WMMA chain are unchanged.
- **Legacy control** bit 16 selects the STEP 4 `mmb_build_desc2` fixed BN=128/32 tiling.
- **Compact activation gather** bit 32: the ids helper runs with `write_inverse=true`, the Q8_1
  quantiser writes each source row directly to its expert-compact row (`row_map`), and the GEMM
  reads contiguous compact rows (`compact_x`).  Correct but refuted on performance (down 128/160/240
  `6.206 / 8.965 / 12.100` ms vs `5.885 / 8.576 / 10.723`): scattering the quantiser's row writes
  costs more than the contiguous GEMM reads save.  Kept only as a comparison arm.
- **Non-vacuity:** kernel trace on `mmid-bench --rows 48,80,160` shows all four geometries launched
  (`<128,128>`, `<128,96>`, `<128,64>`, `<128,32>`; log
  `results/step4b-mmid-tail-kernels.log`); model census `tiling=tail_32_64_96_128` below.

### 11.3 Oracles (all green)

- **Op correctness** (`mmid-bench --check --ids random`, mode 3, rows 32..240, log
  `results/step4b-mmid-check-mode3.log`): GPU vs CPU NMSE `3.46e-8 .. 3.53e-8` (maxabs `0.34..0.77`),
  the same tolerance band as STEP 4.  `test-backend-ops` MXFP4 under mode 3: **134/134**
  `MUL_MAT_ID` (`results/step4b-test-mmid-mxfp4-mode3.log`) and **99/99** `MUL_MAT`
  (`step4b-test-mmat-mxfp4-mode3.log`).
- **8K same-seed greedy text** (pinned, S3+I1+STEP3=3+MXFP4=3): `117 chars sha=77e8cc853f26`
  (`results/step4b-8k-text-mode3.log`) — identical to STEP 2/3/4.
- **Final-token logits** (`tools/logits-dump` + `compare-logits.py`, pinned): vs STEP 4/earlier dumps
  8K `mean_KLD=0.000000 same_top1=True maxabs=0.000000`, 32K `0.000000 / True / 0.000000`, 64K
  `0.000000 / True / 0.000000` (`step4b-logits-{8192,32768,65536}-mode3.bin`; logits logs alongside).
- **32K prefill-logit KLD gate** (existing base `kld-32768-ub8192.kld`): **mean KLD 0.000570,
  same-top-p 98.968 % PASS** (`results/step4b-kld-32768-gate.log`), GPU fault check clean.
- **MTP verify** (8K prompt, mode 3): plain `--spec-type none` and draft-mtp
  (`-md mtp-NemoChonk-...Q8_0.gguf --spec-type draft-mtp --spec-draft-n-max 3 --spec-draft-p-min
  0.05`) both `117 chars sha=77e8cc853f26` (`step4b-mtp-8k-mode3-{none,draft}.log`).
- **Census** (`-lv 4`, 8K, mode 3, `LLAMA_NEMOCHONK_MXFP4_EXPERT_CENSUS=1`, log
  `results/step4b-8k-census-mode3.log`):
  `NEMOCHONK_MXFP4_EXPERT_CENSUS dev=0 mode=3 path=exact_int8_wmma weights=mxfp4_packed_lds_int8
  act=q8_1_per32 calls=56 tokens=458528 slots=4585280 experts=28672 avg_rows_per_expert=159.92
  big_launches=56 small_launches=56 act_fused=0 tiling=tail_32_64_96_128`.
- **Decode** (`llama-bench -p 0 -n 32 -ub 512`, pinned): mode 0 `36.42 t/s` vs mode 3 `36.26 t/s`
  (within noise; the grouped path is prefill-only, `T>=64`).

### 11.4 Performance and memory

All `llama-bench` arms use `-p P -n 0 -ngl 99 -ncmoe 40 --host-experts auto -fa on -ctk q8_0
-ctv q8_0 -b 8192 -ub 8192 -o md`, pinned `MOE_EXPERT_HEATMAP=load ROCBLAS_USE_HIPBLASLT=0
MOE_HOST_POOL_STAGE_BULK=1`, S3+I1+STEP3=3+MXFP4=3 unless noted:

| prompt | STEP 4 (fixed) | STEP 4b (tail) | delta | log |
|---|---:|---:|---:|---|
| 32K pinned, r=2 | 1541.45 ± 0.34 (mode 19 fixed) | **1548.22 ± 4.53** | +0.44 % | `step4b-bench-pp32768-ub8192-pin-mode{3,19}-r2.log` |
| 32K pinned, r=1 | 1541.25 (STEP 4 record) | 1540.88 | flat | `step4b-bench-pp32768-ub8192-pin-mode3.log` |
| 64K pinned, r=1 | 1472.55 (STEP 4 record) | **1475.26** | +0.18 % | `step4b-bench-pp65536-ub8192-pin-mode3.log` |
| 131K pinned, r=1 | — (new pinned point) | **1365.20** | — | `step4b-bench-pp131072-ub8192-pin-mode3.log` |

(The model-level delta is small because the routed MXFP4 kernel is ~6.5 % of pinned kernel time
at 32K; the op-level tail win is 10-25 % of that kernel and is diluted across the rest of the
model.  The op-level table above is the primary evidence for the tiling fix.)

**299K milestone** (`llama-cli -f prompt-299008.txt -n 0 -c 300032 -ub 8192 -lv 4`, pinned, mode 3;
`results/step4b-299k-mode3-lv4-pin.log`): prompt eval **280.31 s / 299 022 tokens = 1066.77 tok/s**
(STEP 4 mode 3 `1057.9`, STEP 3 mode 3 `1038.6`); startup `ROCm0` compute buffer reserve
**8995.39 MiB** (unchanged), startup auto arena **11959.5 MiB** above the **8225.3 MiB** floor
(26.2 % residency, no `below the floor` warning); final **`GPU arena_resident 18018.9 MiB`**;
`prefill fills: ok=2072 host_copies=1690752.0 MiB` (same staging set/bytes as STEP 3/4).

### 11.5 Findings / open points

- **The STEP 4 "down loses at 160/240" finding was partly a microbenchmark artifact and partly the
  down activation quantise being counted in the op time.**  Under model-like random routing the
  fixed grouped kernel already won at 240 (+9 %), and the remaining real loss was 160 rows
  (padded 2×128) plus tiny experts (fixed BN=128 on 46 % of model expert slots that have <32 rows).
  Tail-aware tiling closes 160 to MMQ parity and wins 48..240; only the 32-row shape is still ~5 %
  behind MMQ.
- **Compact-order activation gather is refuted** (bit 32, kept for comparison): the scattered Q8_1
  quantiser writes cost more than contiguous GEMM reads save (down 160 `8.58 -> 8.97 ms`).
- **Down activation quantise is now the dominant remaining down cost** (~3.4 ms of 8.9 ms at 160
  rows, 38 %).  A future lever is fusing the Q8_1 quantisation into the up+activation producer or
  carrying the cache across the split boundary (still blocked by the per-split cache clear; see
  §10.4); reducing weight dequant passes would need a larger-BN tile that does not fit the current
  register budget (224 VGPR at BN=128).
- **No delivery action taken**: all switches default off, delivery default unchanged, no `TODO`
  change, no block proposed.  WIP backup is `patches/0005-step4b-tail-aware-mxfp4-tiling.patch`
  (commit `bd83c0476`) and `patches/nemochonk-prefill-step1-4b-net.patch`.
- **Next:** STEP 5 GDP/recurrent prefill (profile `GATED_DELTA_NET`/`gdn_conv_direct`/`pad_f32`/
  `gdn_bf16_scan`/l2 norm + six projections at 32K pinned, rectangular `128×64` state, fused
  stacked projection and/or fused conv+SiLU, with a non-vacuity census and the same oracles).

## 12. STEP 5 — GDP / recurrent prefill (measurement-first + prefill front fold) (2026-12-25)

**Status:** STEP 5 measurement-first profile is recorded and the first measured GDP fusion is
implemented and gated on the WIP branch; the rectangular `128×64` state and fused stacked projection
are **quantified but not implemented** (open levers below).  Nothing is in `patches/`, no delivery
default or `TODO.md` change, no block proposed.  WIP code is on `~/llama.cpp` branch
`wip/nemochonk-prefill` at commit `b6a8609e1` (base `bd83c0476`, built in `build-rocm`); only
`ggml/src/ggml-cuda/ggml-cuda-try-fuse.cu` moved.  New default-off WIP switch
`LLAMA_NEMOCHONK_STEP5` (bitmask, default 0): bit 0 extends the existing NemoChonk GDN front fold
(`nc_gdn_front_kernel` / `ggml_cuda_nc_gdn_front_try_fuse`: q/k l2 norms + q/k/value/gate pads in
one launch) from the 1..4-token decode/verify band to prefill widths (`nt > 4`) on RDNA4.  Census:
`LLAMA_NEMOCHONK_STEP5_CENSUS=1` (prints `NEMOCHONK_STEP5 gdn_front_fold ... form=prefill` once per
unique token count, `-lv 4`).

### 12.1 Measurement-first: GDP/recurrent share at 32K pinned

Profile source: `~/.cache/rdna-boosts/nemochonk-prefill/profiles/32k-ub8192-pin-step4-mode3/`
(32K prompt, 8192 ubatch, pinned, S3+I1+STEP3=3+MXFP4=3; total kernel time `20 722.8 ms`).  Kernel
times (launches in parentheses):

| GDP / recurrent op | ms | % kernel | launches | reading |
|---|---:|---:|---:|---|
| q/k l2 norms (`rms_norm_f32<256,...,true>` q and k, `build_gdn_l2_norm`) | 368.4 | 1.78 | 320 | 2 norms x 32 GDP layers x 5 chunks (4 full + tail) |
| `gdn_conv_direct_kernel<true,128,...>` (conv + **fused SiLU** + snapshot) | 294.4 | 1.42 | 256 | `apply_silu=true` proves conv+SiLU is already fused in the delivery |
| `pad_f32` (q pad, g pad, value pad `dv=64→d=128`) | 253.7 | 1.22 | 480 | 3 pads x 32 layers x 5 chunks |
| `gdn_bf16_scan_cuda` (chunked recurrence) | 290.1 | 1.40 | 160 | 32 layers x 5 chunks; state `S_v=128` (half padded) |
| `gdn_bf16_kkt_cuda<1>` (chunk KKT inverse) | 172.4 | 0.83 | 160 | depends on K/gate/beta, not the padded v-width |
| `unary_gated_op_kernel<op_silu>` (z gate) | 28.5 | 0.14 | 256 | separate gated SiLU on the output |
| `gated_delta_net_cuda` (sequential fallback/tail) | 2.8 | 0.01 | 256 | small share; chunked path serves the bulk |
| `add_softplus_mul_bcast_f32` + sigmoid | 1.6 | 0.01 | 1024 | tiny |

Sum of the named GDP/recurrent kernels ≈ `1 412 ms` of `20 723 ms` = **6.8 %** of kernel time (the
STEP 3 baseline quote was 7.4 % before the later kernel mix), matching the trace.  Log
`results/analyze_profiles.py` can reproduce the split.

**Six separate input projections** (`build_gdp`: `wq`, `wk`, `wv`, `wg`, `ssm_alpha`, `ssm_beta`):
shapes `[3072,3072]`, `[3072,9216]`, `[3072,4608]`, `[3072,1536]`, `[3072,24]`, `[3072,72]` = 18 528
output columns over `K=3072`, so `2·3072·18528 = 113.8 MFLOP/token/layer`; over 32 GDP layers and
32 768 tokens that is **≈119.4 TFLOP** at 32K.  Under the pinned exact-order path these are nodes
inside the `mmb_bf16_exact_kernel` aggregate (`13 017 ms`, 62.8 % of kernel time, 1 440 launches for
all dense BF16 GEMMs; 192 of those launches per 8K chunk are the GDP projections, ~53 % by launch
count, not by bytes).  The rocprof kernel trace carries no per-tensor marker, so an exact per-node
split is not claimed; the six projections are 6 launches per GDP layer (192 per full chunk) and a
stacked/fused projection would remove 5 launches/layer and improve M-reuse but is not implemented.

**Existing GDP switch A/B at 32K pinned** (`llama-bench -p 32768 -n 0 ... -ub 8192 -r 1`, pinned,
S3+I1+STEP3=3+MXFP4=3; logs `results/step5-gdn-*.log`):

| arm | tok/s | delta | reading |
|---|---:|---:|---|
| base | 1548.77 | — | BF16 chunked path + conv+SiLU fusion active |
| `GGML_CUDA_GDN_CHUNKED=0` | 1461.63 | -5.6 % | FP32 chunked vs sequential: chunked is worth ~5.6 % |
| `GGML_CUDA_GDN_CHUNKED_BF16=0` | 1375.19 | -11.2 % | BF16 chunked path worth ~11.2 % |
| `GGML_CUDA_GDN_TAIL=0` | 1543.11 | -0.4 % | sequential tail choice is flat at 32K |
| `GGML_CUDA_DISABLE_CONV_FUSION=1` | 1542.83 | -0.4 % | conv+SiLU fusion is active and slightly positive |

**Padded `dv=64→d=128` state cost:** `pad_f32` (253.7 ms) includes the value pad writing 64 real
columns + 64 zero columns per head-step; `gdn_bf16_scan_cuda` (290.1 ms) scans `S_v=128` even though
only 64 value rows carry state.  Halving the value dimension would remove roughly half of the value
pad writes (~100-130 ms) and ~30-40 % of the scan kernel (~100-150 ms), i.e. ~1-1.5 % of pinned
kernel time — a worthwhile next step but a chunked-GDN kernel shape change, not done here.

### 12.2 Implementation (WIP `LLAMA_NEMOCHONK_STEP5` bit 0)

The delivery already contains the NemoChonk GDN front fold for 1-token decode and 2..4-token MTP
verify (`nc_gdn_front_kernel`, `GGML_CUDA_NC_GDN_VERIFY`): it fuses `RMS_NORM(q)->SCALE->PAD`,
`RMS_NORM(k)->SCALE`, `PAD(value, d-v)`, `PAD(gate)` into one launch, writing the padded q, k, v and
gate outputs with the same arithmetic (same block reduction, eps, scale, pads).  Its matcher
declined `nt > 4` (`nc_gdn_verify_ok`).  STEP 5 bit 0 adds a default-off path in
`ggml_cuda_nc_gdn_front_try_fuse` allowing `nt > 4` on RDNA4 when
`LLAMA_NEMOCHONK_STEP5 & 1` is set, plus the `LLAMA_NEMOCHONK_STEP5_CENSUS` first-shape log line.
The kernel itself already grids `(nh + nh*r, nt)`, so no kernel arithmetic changed.  A conv+q/k
norm fold via `gdn_conv_norm_pair` was attempted and left out: NemoChonk places the q `PAD` node
between q's `SCALE` and k's `RMS_NORM`, and the conv fusion's contiguous node skip would elide that
needed pad; the front fold consumes the exact 7-node chain including the pads and works.

### 12.3 Oracles (all green, final tree at `b6a8609e1`)

- **Census** (`-lv 4`, 8K prompt, `LLAMA_NEMOCHONK_STEP5=1
  LLAMA_NEMOCHONK_STEP5_CENSUS=1`, log `results/step5-gdnfront-8k-census.log`):
  `NEMOCHONK_STEP5 gdn_front_fold nt=14 heads=24 steps=3 value=64 form=prefill` and
  `NEMOCHONK_STEP5 gdn_front_fold nt=8188 heads=24 steps=3 value=64 form=prefill` — both the short
  checkpoint tail and the full prefill chunk hit the fold.
- **8K same-seed greedy text** (pinned, S3+I1+STEP3=3+MXFP4=3+STEP5=1):
  `117 chars sha=77e8cc853f26` (`results/step5-gdnfront-8k-text.log`) — identical to STEP 2/3/4b.
- **Final-token logits** (`tools/logits-dump` + `compare-logits.py`, pinned, STEP5=1 vs STEP 4b):
  8K `mean_KLD=0.000000 same_top1=True maxabs=0.000000`, 32K `0.000000 / True / 0.000000`
  (`results/step5-logits-{8192,32768}.bin`).
- **32K prefill-logit KLD gate** (existing base `kld-32768-ub8192.kld`, candidate env adds
  `LLAMA_NEMOCHONK_STEP5=1`): **mean KLD 0.000570, same-top-p 98.968 % PASS**
  (`results/step5-kld-32768-gate.log`), GPU fault check clean.
- **MTP verify** (8K prompt, plain `--spec-type none` vs
  `-md mtp-...Q8_0.gguf --spec-type draft-mtp --spec-draft-n-max 3 --spec-draft-p-min 0.05`, STEP5=1):
  both `117 chars sha=77e8cc853f26` (`step5-mtp-8k-{none,draft}.log`).  The verify fold itself is
  the pre-existing 2..4-token path (unchanged by STEP5 bit 0).
- **Recurrent rollback / state depth** (`test-recurrent-state-depth -m <model> -ngl 99 -ncmoe 40
  --host-experts auto -fa on -ctk q8_0 -ctv q8_0 -b 8192 -ub 8192 -c 4096`, STEP5=1):
  **PASS: total failures = 0** (log `results/step5-rs-depth-model.log`), including the moved-cell
  Phase C depths 2/4/8.
- **Decode** unaffected (the new gate is `nt > 4` only; verify/decode widths stay on the existing
  fold path and the MTP/rollback arms above are exact).

### 12.4 Performance and memory

`llama-bench` arms same as §11 (`-p P -n 0 -ngl 99 -ncmoe 40 --host-experts auto -fa on -ctk q8_0
-ctv q8_0 -b 8192 -ub 8192 -o md`, pinned, S3+I1+STEP3=3+MXFP4=3, with/without `STEP5=1`):

| prompt | base (STEP 4b) | + STEP5=1 | delta | log |
|---|---:|---:|---:|---|
| 32K pinned r1 | 1546.15 | **1562.95** (final tree; earlier 1560.27) | +0.9..1.1 % | `step5-gdnfront-base-pp32768-ub8192-pin.log`, `step5-gdnfront-s5-final-pp32768-ub8192-pin.log` |
| 64K pinned r1 | 1475.26 (STEP 4b) | **1492.30** | +1.16 % | `step5-gdnfront-pp65536-ub8192-pin.log` |
| 131K pinned r1 | 1365.20 (STEP 4b) | **1379.90** | +1.08 % | `step5-gdnfront-pp131072-ub8192-pin.log` |

**299K milestone** (`llama-cli -f prompt-299008.txt -n 0 -c 300032 -ub 8192 -lv 4`, pinned,
S3+I1+STEP3=3+MXFP4=3+STEP5=1; `results/step5-299k-gdnfront-lv4-pin.log`): prompt eval
**278.28 s / 299 022 tokens = 1074.54 tok/s** (STEP 4b 1066.77, STEP 4 1057.9); startup
`ROCm0` compute buffer reserve **8995.39 MiB** (unchanged), final `GPU arena_resident`
**18018.9 MiB**, `prefill fills: ok=2072 host_copies=1690752.0 MiB` — no memory/arena change.

### 12.5 Findings / open points

- **The front fold is a clean ~+1 % pinned win with bit-identical arithmetic** (0.000000 logits,
same KLD gate, same text, MTP and rollback exact).  It removes the separate q/k l2 norm and
q/k/value/gate pad launches (≈620 ms of the 20.7 s pinned kernel trace at 32K) and replaces them
with one kernel.
- **Conv+SiLU is already fused** in the delivery (`gdn_conv_direct_kernel<true,128,...>`), so there
is no extra conv+SiLU win to take; the remaining fused-GDP levers are the rectangular `128×64`
state (scan + value pad, estimated ~1-1.5 % pinned) and a stacked six-projection GEMM (large dense
share under the pin, not separated per tensor in the trace).
- **No delivery action taken**: `LLAMA_NEMOCHONK_STEP5` is default 0, delivery default unchanged, no
`TODO` change, no block proposed.  WIP backup is
`patches/0006-step5-gdn-front-prefill.patch` (commit `b6a8609e1`) and
`patches/nemochonk-prefill-step1-5-net.patch`.
- **Recommended WIP configuration now:** `LLAMA_NEMOCHONK_SPARSE_TOPK=3
LLAMA_NEMOCHONK_INDEXER_TOPK=1 LLAMA_NEMOCHONK_STEP3=3 LLAMA_NEMOCHONK_MXFP4_EXPERT=3
LLAMA_NEMOCHONK_STEP5=1` (STEP5 bit 0 on; all switches default off in the delivery).

## 13. STEP 5b/5c — rectangular scan, qkv direct-store fusion, and shipping-default re-assessment (2026-12-25)

**Status:** WIP only; nothing in `patches/`, no delivery default or `TODO.md` change, no block proposed.
`~/llama.cpp` branch `wip/nemochonk-prefill` is at `318b72de4`, on top of `b6a8609e1`:
- `20c0c0d3d` — STEP 5 bit 1: rectangular GDN scan (`LLAMA_NEMOCHONK_STEP5 & 2`), exact but
  **perf-neutral/refuted** at 32K pinned (the padded scan block ran in parallel on idle CUs, so removing
  it does not shorten the per-block sequential chunk loop).
- `318b72de4` — STEP 5 bit 2: q|k|v direct-store through the two CONCAT nodes
  (`LLAMA_NEMOCHONK_STEP5 & 4`), bit-identical and a real win: **+4.2 % 32K, +3.6 % 64K, +3.2 % 131K
  shipping default** (pinned +1.7 % / +1.5 % / +1.3 %).

**Recommended WIP configuration:** `LLAMA_NEMOCHONK_SPARSE_TOPK=3 LLAMA_NEMOCHONK_INDEXER_TOPK=1
LLAMA_NEMOCHONK_STEP3=3 LLAMA_NEMOCHONK_MXFP4_EXPERT=3 LLAMA_NEMOCHONK_STEP5=5` (bits 0+2; bit 1
omitted as neutral).  All switches remain default off in the delivery.  Backups:
`patches/0007-step5-rect-scan.patch`, `patches/0008-step5-qkv-direct-store.patch`,
`patches/nemochonk-prefill-step1-5c-net.patch` (`795825b6c..318b72de4`).

### 13.1 Re-assessment: shipping default (hipBLASLt) vs the determinism pin

The pin (`ROCBLAS_USE_HIPBLASLT=0 MOE_EXPERT_HEATMAP=load`) is the oracle harness (deterministic text,
exact logits dumps, KLD base, MTP and rollback), but it forces the exact-order FP32-FMA dense BF16
path (~16.8 TFLOP/s) that is 62.8 % of pinned kernel time.  The shipping default uses hipBLASLt and
is the right headline arm.  Fresh-process shipping-default measurements on the WIP tree
(`llama-bench -p P -n 0 -ngl 99 -ncmoe 40 --host-experts auto -fa on -ctk q8_0 -ctv q8_0 -b 8192
-ub 8192 -r 1 -o md`, no `ROCBLAS_USE_HIPBLASLT` pin; logs `results/step5b-prod-*.log`,
`results/step5c-qkd-pp*-prod-*.log`):

| arm | 32K | 64K | 131K |
|---|---:|---:|---:|
| STEP 0 production baseline (no WIP) | 2936.17 | — | 1867.92 |
| WIP (STEP5=3, before bit 2) | **3520.9** (3 repeats: 3520.87/3523.05/3517.01) | 3169.56 | 2678.05 |
| WIP + qkv direct store (STEP5=5) | **3668.2** (3 repeats: 3668.23/3670.63/3665.08) | **3282.26** | **2763.68** |
| delta from qkv direct store | **+4.19 %** | **+3.56 %** | **+3.20 %** |

So 32K shipping default is ~3668 tok/s (+25 % over the STEP 0 baseline) and 131K ~2764 (+48 %),
not the pinned ~1588.  Shipping-default 32K kernel profile (`rocprofv3`, prompt-32768, WIP config):
`~/.cache/rdna-boosts/nemochonk-prefill/profiles/32k-prod-step5b-wip/` (8.828 s kernel, before bit 2)
and `profiles/32k-prod-step5c-qkv/` (8.545 s, after bit 2):

| bucket (32K production default, STEP5=5) | ms | % of 8.545 s |
|---|---:|---:|
| routed MXFP4/MoE (`mmb_routed_exact`, quant-act, MoE kernels) | 1964.6 | 23.0 |
| dense hipBLASLt (`Cijk_…`, incl. ~870 ms GDP 6 projections) | 1654.7 | 19.4 |
| GDP front fold + conv + scan + kkt | 1158.5 | 13.6 |
| indexer (`li_topk_*`) | 826.0 | 9.7 |
| `ffn_act_f32_kernel` | 631.5 | 7.4 |
| attention FA | 578.2 | 6.8 |
| norm/convert/RMS misc | 481.0 | 5.6 |
| `hc_write_f32<3>` | 398.5 | 4.7 |
| other | 777.8 | 9.1 |
| `concat_cont` (remaining small concats) | 37.9 | 0.4 |
| host-expert staging | 36.1 | 0.4 |

The qkv fusion reduced `concat_cont` from 437.6 ms to 37.9 ms (total kernel 8827.6 -> 8544.9 ms) and
removed the large `q|k|v` copy kernels.  Biggest remaining shipping-default items are the routed MXFP4
path (23 %), dense hipBLASLt (19 %, mostly not GDP: the six GDP projections are ~0.87 s = ~10 % of
total), GDP non-matmul (13.6 %), indexer (9.7 %), `ffn_act_f32` (7.4 %) and attention (6.8 %).

### 13.2 Six GDP input projections: per-shape time and stacked-GEMM refutation

At 32K, the six projections are `attn_q` (wq M=3072 K=3072), `attn_k` (wk M=9216 K=3072),
`attn_v` (wv M=4608 K=3072), `attn_gate` (wg M=1536 K=3072), `ssm_alpha` (M=24 K=3072) and
`ssm_beta` (M=72 K=3072), 4 ubatches x 32 GDP layers.  Per-shape time decomposed from the two 32K
traces (grid x/y + kernel variant identify M/T; kernel time is linear in M*K):

| projection | shape (M x K) | pinned ms (32K) | production default ms (32K) |
|---|---:|---:|---:|
| wq (`attn_q`) | 3072 x 3072 | 1181.6 | ~155 |
| wk (`attn_k`) | 9216 x 3072 | 3544.6 | 421.3 |
| wv (`attn_v`) | 4608 x 3072 | 1762.6 | 210.0 |
| wg (`attn_gate`) | 1536 x 3072 | 593.9 | 77.6 |
| ssm_alpha | 24 x 3072 (gsu3) | 43.6 | ~0.4 (in M<=128 grid) |
| ssm_beta | 72 x 3072 | 59.9 | ~8.8 (in M<=128 grid) |
| **sum (incl. alpha/beta)** | | **7186 ms (34.7 % of pinned kernel)** | **~873 ms (9.9 % of prod kernel)** |

All three large BF16 shapes run at the same ~16.75 TFLOP/s in the pinned exact kernel (e.g. wk
464 GFLOP / 27.69 ms) and at hipBLASLt tensor-core rate in production.  A simple stacked six-projection
GEMM is **refuted as a lever**: the concatenated M=18528 matrix has the same total FLOPs, the same
tile count (sum ceil(M_i/64) = 291 vs ceil(18528/64) = 290) and the same weight/activation traffic in
the pinned exact kernel and in hipBLASLt, so it saves only 5 launches/layer (~640 launches at 32K, a
few ms).  The small projections are only ~9 ms in production.  Not implemented; no win to gate.

### 13.3 STEP 5 bit 1 — rectangular GDN scan (implemented, exact, perf-neutral)

`src/models/nemochonk.cpp` writes the real value width `v=64` into GATED_DELTA_NET op param 3 when
bit 1 is set; `gated_delta_net.cu` passes it to `ggml_cuda_op_gated_delta_net_chunked_bf16`, whose scan
launch uses `v_valid=64` (1 v-block instead of 2) and zeroes the padded state rows `[64,128)` so the
square state copy is unchanged.  `LLAMA_NEMOCHONK_STEP5_CENSUS=1` prints
`NEMOCHONK_STEP5 gdn_rect_scan nv=64 Sv=128 scan_blocks=1 padded_blocks=2` (census log
`results/step5b-rect-8k-census.log`).

**Oracles (STEP5=3 vs STEP5=1, pinned):** 8K text `117 chars sha=77e8cc853f26`
(`results/step5b-rect-8k-text.log`); 8K/32K logits `mean_KLD=0.000000 same_top1=True maxabs=0.000000`
vs `step5-logits-*` (`step5b-logits-{8192,32768}.bin`).

**Performance at 32K pinned** (`llama-bench -p 32768 ... -r 1 -o md`, logs
`results/step5b-rect-pp32768-s5*.log`): STEP5=1 (fold) 1560.64; STEP5=2 (rect scan only) 1546.16
(= baseline 1546.15); STEP5=3 (both) 1563.01.  Removing the padded scan block does not shorten the
kernel because the remaining per-block chunk loop is unchanged and both blocks ran concurrently on
idle CUs — measured refuted, kept default off for reference.  No delivery action.

### 13.4 STEP 5 bit 2 — q|k|v direct-store concat fusion (implemented, exact, win)

`build_gdp` builds `concat(concat(wq, wk), wv)` with two `CONCAT` nodes.  The graph matcher in
`ggml-cuda-try-fuse.cu` recognizes the BF16 three-projection chain (same F32 activation, M multiples
of 64, T > 64, consecutive CONCAT nodes, single-use outputs, no C2 overlap with activation/weights)
and records, for each projection, the destination pointer/row offset and leading dimension in the
concatenated layout.  The two `CONCAT` nodes are skipped (return 1 at the first — they are verified
consecutive), and each GEMM writes straight into the concat tensor:
- `mm.cu` cublas path (shipping default): uses the override pointer and `ldc = concat rows` on the
direct-F32 BF16 hipBLASLt path;
- `mmb.cu` exact-order BF16 kernel (pinned): the kernel takes a `dld` leading-dimension argument and
  writes `D[t*dld + m]`.
Rows keep their own dot product and accumulation order, so the result is the exact concat output.
New switch bit `LLAMA_NEMOCHONK_STEP5 & 4`; census `LLAMA_NEMOCHONK_STEP5_CENSUS=1`
(`NEMOCHONK_STEP5 qkv_direct_store M=3072,9216,4608 dst_rows=16896 tokens=8188`, logs
`results/step5c-qkvdirect-8k-census.log` pinned and `step5c-qkvdirect-8k-census-prod.log` production).

**Oracles (STEP5=5):**
- Pinned 8K text: `117 chars sha=77e8cc853f26` (`results/step5c-qkvdirect-8k-text-pin.log`);
  production-default 8K text with bit 2 off/on: both `110 chars sha=c9756d944848`
  (`step5c-qkvdirect-8k-text-prod-s5{3,7}.log`).
- Pinned logits vs STEP 5 bit-0 dumps: 8K/32K `mean_KLD=0.000000 same_top1=True maxabs=0.000000`
  (`results/step5c-logits-{8192,32768}.bin`).
- 32K prefill-logit KLD gate (`kld-32768-ub8192.kld`): **mean KLD 0.000570, same-top-p 98.968 %
  PASS**, GPU faults clean (`results/step5c-kld-32768-gate.log`).
- MTP 8K plain `--spec-type none` and `draft-mtp` (`--spec-draft-n-max 3 --spec-draft-p-min 0.05`):
  both `117 chars sha=77e8cc853f26` (`step5c-mtp-8k-{none,draft}.log`).
- `test-recurrent-state-depth` (model, `-ngl 99 -ncmoe 40 --host-experts auto -fa on -ctk q8_0
  -ctv q8_0 -b 8192 -ub 8192 -c 4096`): **PASS: total failures = 0**
  (`results/step5c-rs-depth-model.log`).
- 299K (`llama-cli -f prompt-299008.txt -n 0 -c 300032 -ub 8192 -lv 4`, pinned, STEP5=5):
  `results/step5c-299k-lv4-pin.log` — prompt eval **1072.3 tok/s** (within run noise of 1074.54),
  startup reserve **8995.39 MiB** unchanged, startup arena **11959.5 MiB**, final
  `GPU arena_resident` **18076.3 MiB** > 8225.3 MiB floor, `prefill fills: host_copies=1690752.0 MiB`.

**Performance** (`llama-bench -p P -n 0 ... -b 8192 -ub 8192 -r 1 -o md`):

| arm | 32K | 64K | 131K |
|---|---:|---:|---:|
| pinned, STEP5=1 (bit 0 only) | 1561.15 | 1492.30 (STEP 5 record) | 1379.90 (STEP 5 record) |
| pinned, STEP5=5 (bits 0+2) | **1588.18** (+1.73 %) | **1514.03** (+1.46 %) | **1398.42** (+1.34 %) |
| shipping default, STEP5=3 (bits 0+1) | 3520.9 (3 repeats) | 3169.56 | 2678.05 |
| shipping default, STEP5=5 (bits 0+2) | **3668.2** (+4.19 %) | **3282.26** (+3.56 %) | **2763.68** (+3.20 %) |

Logs: `results/step5c-qkv-pp32768-*.log`, `results/step5c-qkd-pp{65536,131072}-{prod,pin}-*.log`;
post-fusion 32K shipping-default trace `profiles/32k-prod-step5c-qkv/` confirms `concat_cont` dropped
from 437.6 ms to 37.9 ms and total kernel time 8827.6 -> 8544.9 ms.

### 13.5 Findings / open points

- **Shipping-default headline is now the right measure.**  The pin stays the oracle harness, but perf
decisions (and future STEP 5/6 work) should be judged on hipBLASLt default; the pinned dense-exact
share made GDP projections look 3.5x more important than they are in production.
- **qkv direct-store is a clean exact +3-4 % shipping-default win** (and +1.3-1.7 % pinned) with no
memory delta: it removes the two `CONCAT` copy kernels (q/k/v row copies) without changing GEMM
kernels or numerics.  All oracles green.
- **Rectangular scan is refuted at model level** (exact but neutral); the padded scan block was free in
wall time because it ran in parallel on idle CUs.  Kept as default-off bit 1 for reference.
- **Stacked six-projection GEMM is refuted** as a simple lever (same FLOPs/tiles/traffic, tiny launch
saving; small-M projections ~9 ms production).  A shared-activation multi-weight kernel would be a
larger design, not a stacked GEMM.
- **Next biggest fish in shipping default (32K, 8.545 s kernel):** routed MXFP4/MoE 1.96 s (23 %),
dense hipBLASLt 1.65 s (19 %, incl. ~0.87 s GDP projections), GDP front/conv/scan/kkt 1.16 s
(13.6 %, mostly `nc_gdn_front` 0.40 s + scan 0.31 s + conv 0.25 s + kkt 0.17 s), indexer 0.83 s
(9.7 %), `ffn_act_f32` 0.63 s (7.4 %), attention 0.58 s (6.8 %), norm/convert 0.48 s (5.6 %),
`hc_write_f32` 0.40 s (4.7 %).  The 32K target of 5000 tok/s needs ~2.4 s removed; the next
candidates are the routed MXFP4 path / activation-quant fusion, `ffn_act_f32` traffic, and the
front-fold/conv kernels rather than more pinned dense work.
- **No delivery action taken**: switches default 0, delivery default unchanged, no `TODO` change, no
block proposed.

## 14. STEP 6 — remaining shipping-default graph overhead: fused routed activation + cross-split Q8_1 cache (2026-12-25)

**Status:** WIP only; nothing in delivery `patches/`, no delivery default or `TODO.md` change, no block
proposed.  `~/llama.cpp` branch `wip/nemochonk-prefill` is at **`1f6f8988e`** on top of `318b72de4`.
New default-off switch `LLAMA_NEMOCHONK_STEP6` (bitmask, default 0):
- **bit 0 (`1`)**: fused routed-MoE activation + per-32 Q8_1 activation cache produced by ONE kernel in the
  up+activation split and consumed by the routed down `MUL_MAT_ID` in the NEXT split, which skips its own
  `mmb_q80_quant_act_kernel` quantiser and does not materialise the F32 activation.  Requires
  `LLAMA_NEMOCHONK_MXFP4_EXPERT` bit 0 (grouped MXFP4 routed path), RDNA4, T >= 64, the single-down-op host
  offload (`GGML_OP_OFFLOAD_MIN_BATCH` default 32) and a non-captured stream 0 arm.
Census: `LLAMA_NEMOCHONK_STEP6_CENSUS=1` (context teardown):
`NEMOCHONK_STEP6_CENSUS dev=0 mode=1 act_q8_xsplit=1 producers=28 consumers=28 pending=0 written=10075.1 MiB buf=359.8 MiB (quantiser kernels skipped=28)`.
Backups: `patches/0009-step6-act-q8-xsplit.patch` (commit `1f6f8988e`) and
`patches/nemochonk-prefill-step1-6-net.patch` (`795825b6c..1f6f8988e`).  Verified 0001–0009 apply
sequentially on a clean `795825b6c` worktree and reproduce the tip tree (`e5b8e28c7056ebbcf1f68e5d0320e4c0f04c983b`).

### 14.1 Re-assessment at the post-fusion profile and what was attacked

The 32K shipping-default profile (`profiles/32k-prod-step5c-qkv/`, 8544.9 ms kernel) has the routed MoE
block split across the scheduler's host-expert staging splits: the up `MUL_MAT_ID` + activation chain end
split A, and the down `MUL_MAT_ID` (heat + quant + down GEMM + weighted reduction + shared expert + next
layer's attention/GDP) is split B.  The activation (562 ms at 32K) + down quantiser (355 ms) are both
memory-bound passes over the 1.34 GB F32 activation tensor: 4.94 ms (read up F32, write F32) + 3.10 ms
(read F32, write q8 + scales) per layer-chunk.  A single fused kernel that reads the up output and writes
the Q8_1 cache (1.34 GB read + 0.42 GB write) is identical arithmetic to the two passes and removes the
F32 round trip and the quantiser.

Two facts drive the implementation:
- **The F32 up output and the activation/SQR tensor are aliased by the graph allocator** (`x->data ==
  sq->data`): the 5-op activation chain is in-place element-wise, so writing the Q8_1 cache into the SQR
  tensor's own buffer corrupts not-yet-read F32 values (measured: run-to-run nondeterminism at ~0.05 mean
  abs logit difference; a per-slice kernel self-test on a copy matched, proving the kernel itself is
  bit-identical and the alias was the fault).  The Q8_1 cache therefore lives in a persistent per-context
  device buffer (raw `cudaMalloc`, 360 MiB at `-ub 8192`, freed in `mmb_fp8_release_all`), reused by every
  layer/ubatch on the stream; the F32 activation is never written, and the consumer aborts on a miss
  instead of quantising stale bytes.
- **The up split is shorter than the down-table stage it covers** (`16.4 ms` copy vs `10.1 ms` compute), so
  removing compute from split A alone (e.g. the STEP 4 up-epilogue fusion, `MXFP4_EXPERT=11`) is mostly
  absorbed by staging exposure and is near-neutral on the uniform llama-bench prompt while giving ~+3 % on
  the real-text prompt; the down quantiser lives in the long split B, so its removal is not absorbed.

### 14.2 Implementation

- `ggml/src/ggml-cuda/mmb.cu`: `mmb_step6_q8_*` registry + persistent buffer; producer
  `mmb_ffn_act_q8_1_xsplit_impl` reuses the existing `mmb_ffn_act_q8_1_kernel<false>` (write_dst=false)
  reading the up F32 output and writing Y (rows*K bytes) + float2 scales (after `align256(rows*K)`) into the
  persistent buffer; `mmb_q80_i8_activation` consumes the entry before its normal cache lookup.  Census
  counters printed in `ggml_cuda_mmb_fp8_log_census`.
- `ggml/src/ggml-cuda/ggml-cuda-try-fuse.cu`: in `ggml_cuda_ffn_act_f32_try_fuse`, when the chain is at the
  end of its split (`mm == nullptr`), the input is the grouped MXFP4 routed up `MUL_MAT_ID`
  (`ggml_cuda_mmb_supported_mmid` true), the switch bit is on and no later node of the split reads the SQR
  tensor, call the cross-split producer and skip the 5 chain nodes (return 4).  Non-MXFP4/dense/shared chains
  and `STEP6=0` keep the existing paths (shared/dense activation still `ffn_act_f32`).
- `ggml/src/ggml-cuda/mmb.cuh`: `LLAMA_NEMOCHONK_STEP6` / `_CENSUS` readers and the producer declaration.
- Bit-identical: kernel arithmetic matches `ffn_act_f32_kernel` + `mmb_q80_quant_act_kernel` exactly
  (verified on random tensors and on the real model's activation slices for every producer call).

### 14.3 Oracles (all green; recommended WIP config + `LLAMA_NEMOCHONK_STEP6=1`)

Configuration: `LLAMA_NEMOCHONK_SPARSE_TOPK=3 LLAMA_NEMOCHONK_INDEXER_TOPK=1 LLAMA_NEMOCHONK_STEP3=3
LLAMA_NEMOCHONK_MXFP4_EXPERT=3 LLAMA_NEMOCHONK_STEP5=5 LLAMA_NEMOCHONK_STEP6=1`.
- **8K same-seed greedy text** (`prompt-8192.txt`, `-n 20 --seed 42 --temp 0`, pinned
  `MOE_EXPERT_HEATMAP=load ROCBLAS_USE_HIPBLASLT=0`): `117 chars sha=77e8cc853f26`
  (`results/step6-8k-text-pin.log`); production default: `110 chars sha=c9756d944848`
  (`results/step6-8k-text-prod.log`).  Both equal the STEP 5 anchors.
- **Final-token logits** (`tools/logits-dump` + `tools/compare-logits.py`, pinned, `-c 12288`/`-c 33792`):
  8K and 32K vs STEP 5c dumps `mean_KLD=0.000000 same_top1=True maxabs=0.000000`
  (`results/step6-logits-{8192,32768}.bin`, `.log`).
- **32K prefill-logit KLD gate** (`gate-prefill-logits.sh --base ~/.cache/rdna-boosts/nemochonk-prefill/kld-32768-ub8192.kld --ctx 32768 --chunks 1 --ub 8192 --kv q8_0 --pin "MOE_EXPERT_HEATMAP=load,ROCBLAS_USE_HIPBLASLT=0" --candidate-env "<config above>" --extra "-ncmoe 40 --host-experts auto"`):
  **mean KLD 0.000570, same-top-p 98.968 % PASS**, GPU faults clean (`results/step6-kld-32768-gate.log`).
- **MTP verify** (`-md mtp-NemoChonk-Nano-95B-A7B-Preview-Q8_0.gguf`, 8K prompt, pinned):
  `--spec-type none` and `--spec-type draft-mtp --spec-draft-n-max 3 --spec-draft-p-min 0.05` both
  `117 chars sha=77e8cc853f26` (`results/step6-mtp-8k-{none,draft}.log`).
- **Recurrent-state-depth** (`test-recurrent-state-depth -m <model> -ngl 99 -ncmoe 40 --host-experts auto
  -fa on -ctk q8_0 -ctv q8_0 -b 8192 -ub 8192 -c 4096`, pinned): **PASS: total failures = 0**
  (`results/step6-rs-depth-model.log`).
- **Census (non-vacuity)** (`-lv 4`, `LLAMA_NEMOCHONK_STEP6_CENSUS=1`, 8K pinned,
  `results/step6-8k-census.log`): above line — 28 producers / 28 consumers, 0 pending, 28 quantiser
  kernels skipped, persistent buffer 359.8 MiB.
- **299K arena floor** (`llama-cli -f prompt-299008.txt -n 0 -c 300032 -ub 8192 -lv 4`, pinned,
  `results/step6-299k-lv4-pin.log`): prompt eval **1098.0 tok/s** (STEP 5c: 1072.3); startup `ROCm0`
  compute buffer reserve **8995.39 MiB** unchanged; final `GPU arena_resident` **18222.9 MiB** above the
  **8225.3 MiB** floor, no below-the-floor warning; census 1036 producers / 1036 consumers, pending=0,
  buf=360.0 MiB, 367932.3 MiB written, 1036 quantiser kernels skipped.

### 14.4 Performance (shipping default, hipBLASLt enabled)

`llama-bench -p P -n 0 -ngl 99 -ncmoe 40 --host-experts auto -fa on -ctk q8_0 -ctv q8_0 -b 8192 -ub 8192
-r R -o md` (no `ROCBLAS_USE_HIPBLASLT` pin), same WIP config, `STEP6=0` vs `1` interleaved; logs
`results/step6-bench-pp*-prod-s60{0,1}-r*.log`:

| prompt | repeats | STEP6=0 (tok/s) | STEP6=1 (tok/s) | delta |
|---|---|---|---|---|
| 8K | r=2 ×3 | 4067.05 / 4058.85 / 4028.59 | 4236.33 / 4224.90 / 4210.43 | **+4.3 %** |
| 32K | r=2 ×3 | 3745.13 / 3753.75 / 3758.44 | 3911.21 / 3901.17 / 3790.05 | **+3.9 %** median (mean +3.1 %, one noisy repeat) |
| 64K | r=2 ×2 | 3355.84 / 3362.10 | 3477.30 / 3474.34 | **+3.5 %** |
| 131K | r=1 ×2 | 2816.43 / 2811.57 | 2901.28 / 2894.37 | **+3.0 %** |

Decode (unaffected, T=1 never reaches the fused path): `llama-bench -p 0 -n 32 -ub 512 -r 2`:
STEP6=0 `38.90 ± 3.42` vs STEP6=1 `39.46 ± 4.00` (`results/step6-decode-prod-s60{0,1}.log`).

Kernel profile at 32K shipping default (`profiles/32k-prod-step6-xsplit/`, real `prompt-32768.txt`,
rocprofv3 `--kernel-trace`): total kernel **8071.8 ms** vs STEP 5c 8544.9 ms (**-473.1 ms, -5.5 %**);
`ffn_act_f32_kernel` 631.5 → 69.2 ms (routed 562 ms gone; shared/dense activations remain);
`mmb_q80_quant_act_kernel` 358.7 → 3.6 ms (down quantiser 355 ms gone; up-input quant 112 calls remains);
`mmb_routed_exact_gemm_kernel` 1377.6 → 1463.8 ms (routing/staging variance); indexer 728.6,
attention 544.0, `nc_gdn_front` 399.2, `gdn_bf16_scan` 306.9 unchanged.  Prompt eval in that run
3475.8 tok/s vs STEP 5c profile run 3224.2 (+7.8 %, profiler run).

### 14.5 Findings / open points

- **The cross-split Q8_1 hand-off is a clean exact +3–4 % shipping-default win** (32K/64K/131K) and it
  removes 473 ms of kernel time at 32K; the 360 MiB persistent buffer does not move the 299K reserve and
  leaves the arena well above the floor.
- **Do not write the Q8_1 cache into the SQR tensor's buffer**: the graph allocator aliases the routed up
  output (`x`) with the activation/SQR tensor (in-place elementwise chain), so an in-place cache corrupts
  unread F32 values nondeterministically.  The persistent per-context buffer is the correct home.
- **Staging coverage bounds split A**: the down expert table's H2D stage (816 MiB / ~50 GB/s = 16.4 ms)
  overlaps split A (up GEMM + activation), so compute removed from split A (e.g. STEP 4's up-epilogue
  `MXFP4_EXPERT=8`/mode 11: kernel -593 ms at 32K, wall +0.8 % on llama-bench / ~+2-3 % on real text) is
  largely absorbed; work in the long split B (down quantiser, GDP, attention, indexer) shows directly.
  `GGML_SCHED_PIPELINE_BUFS=3` did not recover it (arena shrinks 16664 → 15848 MiB, more misses; noisy
  +1-2 %).  Deeper overlap or smaller down-table staging is the remaining STEP 6/7 lever on this shape.
- Remaining biggest shipping-default kernel items after this step (32K, 8.07 s): routed MXFP4 GEMMs
  1.46 s, dense hipBLASLt ~1.5 s, GDP non-matmul ~1.16 s (`nc_gdn_front` 0.40 s, scan 0.31 s, conv 0.25 s,
  kkt 0.17 s), indexer 0.73 s, attention 0.54 s, shared/dense activation 0.07 s + `mmb_q80_quant_act`
  up-input 0.004 s, norm/convert ~0.48 s, `hc_write_f32` ~0.40 s.
- **No delivery action taken**: switch default 0, delivery default unchanged, no `TODO` change, no block
  proposed.

## 15. Rebase onto r646 and full re-validation (2026-12-26)

**State before new work.** Delivery `origin/main` moved r637 -> r646 while the campaign was paused:
release `v20-9c6a37dab-r646`, fork base **`9c6a37dab`** unchanged, fork tip **`980a905a3`**, delivery tree
**`6cc48f23d5198bdef67a78c743e401f9415978cf`** (base tree `adb5ffc094e0cb394ce5addc6984a266781c65a4`).
The delivery branch `wip/nemochonk-prefill` was rebased onto `origin/main` (`fc7ccb01`); the only conflict was
`WORKLOG.md` (upstream had taken `261225.017`..`.038`): all upstream entries were kept and the campaign seed
entry was renumbered `261225.039`. No delivery patch, `TODO.md`, `AGENTS.md` or default changed; `.gitignore`
keeps the tools-binary ignore rows. The branch was force-pushed with lease to
`origin/wip/nemochonk-prefill` (only that branch).

In `~/llama.cpp`, the new delivery tree was rebuilt with `scripts/apply-all.sh` (strict `git am`): applied tip
`980a905a3`, tree `6cc48f23d5198bdef67a78c743e401f9415978cf` == `release.json`. The campaign 0001-0009 were then
re-applied with `git am -3` on a fresh local `wip/nemochonk-prefill` branch cut from that tree. 0001 needed one
manual resolution in `ggml/src/ggml-cuda/fattn-mma-f16.cuh` because r644 changed the derived mask to a
per-sequence `derived.for_sequence(...)` and added the packed-block argument: the resolution keeps both
`derived_seq` and STEP 1B's `membership_tile`, passes `derived_seq` to every process_tile call and appends
`1, membership_tile`. Rebased commits: `c7395fa99` (STEP 1), `46aaca953` (STEP 2), `fbe6cf9c5` (STEP 3),
`d58864d2a` (STEP 4), `0a71c1f85` (STEP 4b), `9022cbacd` (STEP 5 bit0), `a2cbdaf58` (STEP 5 bit1),
`b7faaf4dd` (STEP 5 bit2), `ecac4b895` (STEP 6 bit0); tip tree
`3a5ab6e857e6b914a52d409266abec075a4319e3`. `~/bin/build-llama-rocm`'s `all` target stops only on the known
`tests/test-backend-ops/common.h: GGML_OP_COUNT == 110` static assert (STEP 2 op makes it 111); the required
targets (`ggml llama-cli llama-bench llama-perplexity test-recurrent-state-depth`) built rc 0.

**KLD base re-recorded on r646.** The old 32K base (`build=795825b6c`) was kept as
`~/.cache/rdna-boosts/nemochonk-prefill/kld-32768-ub8192-r637.kld{,.meta}`. A clean checkout of `rdna-boosts`
at `980a905a3` was built and `gate-prefill-logits.sh --record --ctx 32768 --chunks 1 --ub 8192 --kv q8_0
--pin "MOE_EXPERT_HEATMAP=load,ROCBLAS_USE_HIPBLASLT=0" --extra "-ncmoe 40 --host-experts auto"` wrote the new
base (`build=980a905a3`, base PPL **6.2072**, sha256
`41d8b4ac9231006edc76a7c10c961f21cca0d9de8828d68296d3d496a2ee9ada`; `step6-r646-kld-base-record.log`). That hash
is byte-identical to the r637 base, so the r646 delivery default is logit-identical on this point; the candidate
gate with STEP6=1 read **0.000570 / 98.968 % PASS** (`step6-r646-kld-32768-gate.log`; logits 8K/32K vs the
existing STEP 6 dumps also read `0.000000 / True / 0.000000`).

**Re-validated oracles on the rebased STEP6=1 build (all green):**
- Pinned 8K text **`117 chars sha=77e8cc853f26`** (`step6-r646-8k-text-pin.log`); production-default 8K text
  **`110 chars sha=c9756d944848`** (`step6-r646-8k-text-prod.log`).
- Final-token logits vs `step6-logits-{8192,32768}.bin`: both `mean_KLD=0.000000 same_top1=True maxabs=0.000000`
  (`step6-r646-logits-{8192,32768}.{bin,log,cmp}`).
- 32K KLD gate **0.000570 / 98.968 % PASS**, GPU journal clean.
- MTP 8K plain `--spec-type none` and `draft-mtp` both `117 chars sha=77e8cc853f26`
  (`step6-r646-mtp-8k-{none,draft}.log`).
- `test-recurrent-state-depth` **PASS: total failures = 0** (`step6-r646-rs-depth-model.log`).
- STEP 6 census 8K (`STEP6_CENSUS=1`, `-lv 4`): `producers=28 consumers=28 pending=0 written=10075.1 MiB
  buf=359.8 MiB (quantiser kernels skipped=28)` (`step6-r646-8k-census.log`).
- 299K pinned (`-c 300032 -ub 8192`, `-lv 4`): startup **8995.39 MiB**, final `arena_resident` **18222.9 MiB**
  > 8225.3 MiB floor, prompt eval **1100.5 tok/s** (`step6-r646-299k-lv4-pin.log`).
- 32K shipping-default profile (`profiles/32k-prod-step6-xsplit-r646/`, `prompt-32768.txt`, rocprofv3):
  total kernel **7891.1 ms**, 19492 dispatches; `li_topk_filter_kernel` 726.9, `nc_gdn_front_kernel` 396.1,
  `mmb_routed_exact` variants 1403.6, `flash_attn_ext_f16` 528.2, `hc_write_f32<3>` 401.4,
  `mmb_ffn_act_q8_1` 364.1, `gdn_bf16_scan_cuda` 305.0, `gdn_conv_direct` 253.1, `gdn_bf16_kkt` 171.6.
- Shipping-default baseline (STEP6=1, `llama-bench -b 8192 -ub 8192`): 8K **4224.53**; 32K **3917.43**
  (second run 3816.84, noisy); 64K **3491.51 / 3406.63**; 131K **2849.95** tok/s
  (`step6-r646-bench-*.log`). The box is ~1-3 % noisier than the r637 session; judge deltas only from
  interleaved pairs in one stretch.

### 15.1 Rebase findings

- The r646 delivery changes did not move arithmetic on this model at the 32K KLD point (new base byte-identical
  to the r637 base) and did not move the text anchors or 8K/32K logits.
- 0001 remains the only patch needing a semantic merge against r644; the merged membership form builds and its
  oracles are exact.
- **No delivery action taken**: switches remain default 0; delivery default unchanged; no TODO/block change.

## 16. STEP 6 bits 1 and 2 — indexer masked-key skip + GDN front 128-thread fold (2026-12-26)

**Status:** WIP only, both default-off behind new bits of the existing `LLAMA_NEMOCHONK_STEP6` switch; nothing
in delivery `patches/`, no delivery default change, no `TODO.md` change, no block proposed.  Recommended WIP
configuration is now `LLAMA_NEMOCHONK_STEP6=7` (bit0 routed activation + Q8_1 xsplit cache, bit1 indexer masked-key
skip, bit2 GDN front 128-thread form).  New commits and backups:
- `8e400c4fa` -> `patches/0010-step6-indexer-mask-skip.patch`: **STEP6 bit 1** (`& 2`),
  `ggml/src/ggml-cuda/lightning-indexer-topk.cu`.  In `li_topk_filter_kernel` the 64-key tile's mask values are
  read before the dot product; a warp whose row has every key in the tile at `-INFINITY` skips the entire
  4-head dot/activation/ballot work for that tile.  Exact because a masked key's score is `-INFINITY` and it is
  never kept (the `LI_TOPK_FLAG_SPECIAL` fill still selects the lowest-column `-inf` keys from the mask).  Under
  `LLAMA_NEMOCHONK_INDEXER_TOPK_CENSUS=1` a per-warp device counter reports `mask_skipped=<keys> (<pct> of key
  scores)` in the census line; no syncs/counters are active on timing arms (`mask_skip_counter` is null unless
  census is on).
- `24db37467` -> `patches/0011-step6-gdn-front-128t.patch`: **STEP6 bit 2** (`& 4`),
  `ggml/src/ggml-cuda/unary.cu`.  `nc_gdn_front_kernel` is templated on block size; when `ncols == 128` and
  `nh*r <= 128` the fold launches **128 threads instead of 256** (all columns active; the 256-thread form left
  warps 4..7 on the zero sentinel).  The 128-thread `block_reduce<SUM,128>` sums the same four warp sums in the
  same order, so the result is bit-identical.  `LLAMA_NEMOCHONK_STEP6_CENSUS=1` prints
  `NEMOCHONK_STEP6 gdn_front_b128 nt=... heads=24 steps=3 ncols=128 nthreads=128` when the path runs.
- `patches/nemochonk-prefill-step1-6-net.patch` is now the r646-base net diff `980a905a3..24db37467`; the r637
  net diff is preserved as `nemochonk-prefill-step1-6-r637-net.patch`.  `0001`-`0011` verified to apply strictly
  and sequentially on `980a905a3` and reproduce tip tree
  **`db4574c98ab8b6db8a651c228ff0b2e2945f186a`**.

**Census / non-vacuity.** 8K pinned, `STEP6=7`, `STEP6_CENSUS=1`, `INDEXER_TOPK_CENSUS=1`, `-lv 4`
(`results/step6b12-8k-census.log`):
- `indexer-topk census: ... mask_skipped=35273984 (51.0% of key scores)` on the first 8188-token chunk (32K
  chunks: 49.6 / 24.8 / 16.5 / 13.0 %, ~20 % of all key scores at 32K); 8K second 4-token chunk 768 (2.3 %).
- `NEMOCHONK_STEP6 gdn_front_b128 nt=2 heads=24 steps=3 ncols=128 nthreads=128`.
- `NEMOCHONK_STEP6_CENSUS dev=0 mode=7 act_q8_xsplit=1 producers=28 consumers=28 pending=0 written=10075.1 MiB
  buf=359.8 MiB (quantiser kernels skipped=28)`.
The 32K profile (`profiles/32k-prod-step6b12-r646/`) confirms the 128-thread kernel on the 8192-token chunks
(`nc_gdn_front_kernel<128>`, Workgroup_Size_X 128).

**Oracles (STEP6=7, all green):**
- Pinned 8K text **`117 chars sha=77e8cc853f26`** (`step6b2-8k-text-pin.log`); production-default 8K
  **`110 chars sha=c9756d944848`** (`step6b2-8k-text-prod.log`).
- 8K/32K logits vs the r646 base dumps: both `mean_KLD=0.000000 same_top1=True maxabs=0.000000`
  (`step6b2-logits-{8192,32768}.cmp`).
- 32K prefill-logit KLD gate against the re-recorded r646 base: **0.000570 / 98.968 % PASS**, GPU journal
  clean (`step6-r646-kld-32768-gate-s67.log`).
- MTP 8K plain and `draft-mtp` both `117 chars sha=77e8cc853f26`
  (`step6b12-mtp-8k-{none,draft}.log`); `test-recurrent-state-depth` **PASS: total failures = 0**
  (`step6b12-rs-depth-model.log`).
- 299K pinned: reserve **8995.39 MiB** unchanged, `arena_resident` **18222.9 MiB** > 8225.3 MiB floor, prompt
  eval **1104.5 tok/s** (`step6b12-299k-lv4-pin.log`).

**Performance (shipping default, hipBLASLt enabled, `-b 8192 -ub 8192`).**
- 32K clean 4-pair interleaved (order alternated 7/1, 1/7, 7/1, 1/7; r=2, logs
  `step6b12-bench2-pp32768-prod-s6{1,7}-e*.log`): STEP6=1 `3909.20 / 3907.66 / 3914.06 / 3907.44` (median
  **3908.4**); STEP6=7 `3990.95 / 3981.61 / 3871.79 / 3975.92` (median **3978.8**, **+1.80 %**; one low repeat).
  The isolated component pairs earlier in the session: STEP6=1 -> 3 median 3913.9 -> 3949.1 (+0.90 %);
  STEP6=3 -> 7 median 3965.8 -> 3984.1 (+0.46 %).
- 8K 2 pairs: STEP6=1 `4110.01 / 4232.23`, STEP6=7 `4315.10 / 4316.51` (median +3.5 %, but the first arm looks
  clock-ramped; r646 baseline 4224.53); 64K 3 pairs: STEP6=1 `3487.49 / 3497.81 / 3488.48` (median 3488.5) vs
  STEP6=7 `3560.69 / 3575.39 / 3482.94` (median 3560.7, +2.1 % but the reversed pair is a tie 3488 vs 3483);
  131K 2 pairs: STEP6=1 `2912.75 / 2908.50` vs STEP6=7 `2899.93 / 2953.45` (median +0.55 %, within noise).  Only
  the 32K 4-pair result is clean; treat 64K/131K as positive-or-neutral within run variance.
- 32K profile (`profiles/32k-prod-step6b12-r646/`): total kernel **7822.7 ms** (vs 7891.1 r646 STEP6=1
  profile); `li_topk_filter_kernel` **726.9 -> 638.6 ms (-88.3 ms, -12.1 %)**, `nc_gdn_front_kernel`
  **396.1 -> 316.9 ms (-79.2 ms, -20.0 %)**.  Routed exact GEMMs in that trace sum 1475 ms (vs 1404; staging
  variance) and the prompt-eval footer is 3523.5 tok/s (single profile run).

**Findings / next points.**
- Both bits are exact and cheap; the indexer bit is the bigger single kernel removal (~2 % of the 32K kernel
  sum) and the front 128-thread form removes 20 % of `nc_gdn_front` with no arithmetic change.  Combined clean
  32K win **+1.80 %**.
- The remaining front-fold zero-pad write traffic (q step zeros, v column zeros) is NOT safe to elide without
  also changing the sequential GDN tail/decode path, which still reads the padded width; it was not attempted.
- Profile after the change still ranks routed MXFP4 GEMMs (~1.48 s), dense hipBLASLt (~1.4 s), GDP non-matmul
  (`front` 0.32 s + `conv` 0.25 s + `scan` 0.31 s + `kkt` 0.17 s), indexer (`filter` 0.64 s + radix ~0.1 s),
  attention 0.53 s, `hc_write_f32` 0.39 s, norm/convert ~0.48 s.  The next candidates are attention parity with
  the union list, scan occupancy, and staging/split-B overlap.
- **No delivery action taken**: all switches default 0; delivery default unchanged; no TODO/block change.

## 17. STEP 6 bit 3 — prefill hc read/write + RMS_NORM + BF16 src1 fusion (2026-12-26)

**Status:** WIP only, default-off behind a new bit (bit 3 = `8`) of the existing
`LLAMA_NEMOCHONK_STEP6` switch; nothing in delivery `patches/`, no delivery default change, no
`TODO.md` change, no block proposed.  (The oracle/perf logs were recorded with the working-tree
build whose embedded id was still `24db37467`; `build-rocm` was rebuilt at `d096ecce0` after the
commit and the source is identical.)  Recommended WIP configuration is now
`LLAMA_NEMOCHONK_SPARSE_TOPK=3 LLAMA_NEMOCHONK_INDEXER_TOPK=1 LLAMA_NEMOCHONK_STEP3=3
LLAMA_NEMOCHONK_MXFP4_EXPERT=3 LLAMA_NEMOCHONK_STEP5=5 LLAMA_NEMOCHONK_STEP6=15` (bits 0-3).
New WIP commit and backup:
- `d096ecce0` -> `patches/0012-step6-norm-bf16-fusion.patch`: **STEP6 bit 3** (`& 8`),
  `ggml/src/ggml-cuda/norm.cu` (new kernel `nmx_hc_read_norm_prefill_f32<WITH_WRITE>` and matcher
  `ggml_cuda_hc_read_norm_prefill_try_fuse`), `norm.cuh`, `ggml-cuda-try-fuse.cu`.  The NemoChonk
  prefill tiny-K hyper-connection read (`MUL_MAT` K=3/M=1) **and**, when it directly follows one,
  the hyper-connection write (`B`, `A`, `ADD`) + `RESHAPE` + `RMS_NORM` + `MUL(norm weight)` now run
  as one kernel per token row (1024-thread block, scalar `rms_norm_f32` column order).  The kernel
  writes the norm `MUL` output F32 **and** its RNE BF16 copy into the existing per-graph
  `bf16_src1_cache`, so the following cuBLAS/rocBLAS BF16 GEMMs skip their F32->BF16 conversion
  kernel; the intermediate read output, the RMS_NORM output and (for the write path) the read
  output are never materialised.  Matched only on RDNA4, `tiny_k_mode()==1`, scalar rms (vec off),
  `ncols` 1024..4096, `nrows >= 64` (decode/verify band untouched), with strict disjointness of
  the written outputs from every input.  Bit-identical: read/write FMA chains are the
  `mul_mat_tiny_k_f32<3>` / `hc_write_f32` expressions, the norm is `rms_norm_f32`'s scalar path,
  and the BF16 copy is `norm_f2bf`.
- Census: `LLAMA_NEMOCHONK_STEP6_CENSUS=1` prints an atexit line
  `NEMOCHONK_STEP6_PREFILL_NORM dev=0 write_read_norm=... read_norm=... bf16_writes=...`; no syncs
  or counters on timing arms otherwise.
- `patches/nemochonk-prefill-step1-6-net.patch` is now the net diff `980a905a3..d096ecce0`; the
  r637 net diff stays as `nemochonk-prefill-step1-6-r637-net.patch`.  `0001`-`0011` were verified
  at the previous cut; `0012` is the commit on top of `24db37467` and reverse-applies cleanly.

**Census / BF16-copy oracle.**
- 8K pinned, `STEP6=15`, `STEP6_CENSUS=1`, `-lv 4` (`results/step6b3-8k-census-probe.log`):
  `NEMOCHONK_STEP6_PREFILL_NORM dev=0 write_read_norm=72 read_norm=29 bf16_writes=101`
  (the 72 write+read+norm and 29 standalone reads are the 101 per-ubatch reads;
  `gdn_front_b128` and the `mmb` 28/28 census lines still print).
- Direct BF16-copy check on the shipping default (`GGML_CUDA_DISABLE_GRAPHS=1
  GGML_CUDA_BF16_PRODUCER=2`, 8K prompt, `results/step6b3-bf16verify-prod-8k.log`):
  `BF16_PRODUCER verify: attn_norm-0 n=25153536 mismatches 0 (hits 1, total mismatches 0)`.
  (The pinned exact-order dense path does not convert F32 src1 to BF16, so no verify line there
  and no conversions to save on that arm.)

**Oracles (STEP6=15, all green):**
- Pinned 8K text **`117 chars sha=77e8cc853f26`** (`step6b3-8k-text-pin.log`);
  production-default 8K **`110 chars sha=c9756d944848`** (`step6b3-8k-text-prod.log`).
- 8K/32K logits vs the STEP6=7 dumps: both
  `mean_KLD=0.000000 same_top1=True maxabs=0.000000` (`step6b3-logits-{8192,32768}.cmp`) —
  bit-identical.
- 32K prefill-logit KLD gate against the r646 base: **0.000570 / 98.968 % PASS**, GPU journal
  clean (`step6b3-kld-32768-gate.log`).
- MTP 8K plain `--spec-type none` and `draft-mtp` both `117 chars sha=77e8cc853f26`
  (`step6b3-mtp-8k-{none,draft}.log`); `test-recurrent-state-depth` **PASS: total failures = 0**
  (`step6b3-rs-depth-model.log`).
- 299K pinned (`-c 300032 -ub 8192`, `-lv 4`, `results/step6b3-299k-lv4-pin.log`): compute buffer
  reserve **8995.39 MiB** unchanged, final `arena_resident` **18136.9 MiB** > 8225.3 MiB floor,
  prompt eval **1116.8 tok/s**.

**Performance (shipping default, hipBLASLt enabled, `-b 8192 -ub 8192`).**
- 32K clean 4-pair interleaved shipping-default (orders alternated, r=2, logs
  `step6b3-bench-pp32768-prod-s6{7,15}-e{1..4}.log`):
  STEP6=7 `3990.07 / 3986.39 / 3976.58 / 3922.22` (median **3981.5**);
  STEP6=15 `3970.87 / 4092.02 / 4093.21 / 4096.04` (median **4092.6**, **+2.79 %**).
  Three of four pairs are clean (+2.65 / +2.93 / +4.43 %); the first pair is the clock-ramped
  anomaly (3970.87 vs 3990.07, -0.5 %).
- 64K 2 pairs (r=2): STEP6=7 `3543.80 / 3467.34`, STEP6=15 `3545.20 / 3632.57` (+0.04 % and
  +4.76 %; positive).  131K 2 pairs (r=1): STEP6=7 `2939.91 / 2946.59`, STEP6=15
  `3004.78 / 3008.79` (+2.2 % and +2.1 %, clean).
- Decode unchanged path (`nrows < 64` guard): `llama-bench -p 0 -n 32 -ub 512 -r 2` STEP6=7
  `39.40 ± 3.42` vs STEP6=15 `38.35 ± 3.88` (within run noise; both `step6b3-decode-prod-s6{7,15}.log`).
- 32K kernel profile (`profiles/32k-prod-step6b3-r646/`, SQLite `trace_results.db`, real
  `prompt-32768.txt`, shipping default): total kernel **7822.7 -> 7584.6 ms (-238.1 ms, -3.04 %)**,
  dispatches **19713 -> 18859 (-854)**.  New kernel
  `nmx_hc_read_norm_prefill_f32<true>` 288 calls 430.4 ms + `<false>` 116 calls 89.3 ms = 519.7 ms;
  removed/replaced: `hc_write_f32<3>` 393.2 -> 0.6 ms (the big write calls are fused),
  `rms_norm_f32<float,1024>` 192.7 -> 2.0 ms, `mul_mat_tiny_k_f32<3>` 78.1 -> 0.3 ms,
  `convert_unary_cont_vec4<float,__hip_bfloat16>` 192.5 -> 87.1 ms (400 of the 404 norm conversions
  gone; the remaining are other widths).  Routed MXFP4 (1476 ms), dense hipBLASLt `Cijk_*`
  (1667 ms), indexer filter (637 ms), attention (528 ms), GDP (front 317 + scan 309 + conv 253 +
  kkt 181 ms) are unchanged.  Prompt eval in the profile run 3630.9 tok/s vs 3523.5 in the
  `step6b12` profile.

**Findings / open points.**
- The fusion removes ~240 ms of 32K shipping-default kernel time and is bit-identical
  (0.000000 logits, 0 BF16-copy mismatches); it is the largest single exact prefill win since
  STEP 6 bit 0 and lifts STEP6=7 → 15 by ~+2.8 % at 32K.
- The remaining conversion kernels (~87 ms at 32K) are other activation widths (4096 / 12288 /
  1536 / 768); the remaining `rms_norm_f32<256>` (~100 ms, 480 calls) is a separate norm family
  (not the hc read norm).  Next candidates remain routed MXFP4, dense hipBLASLt, indexer filter,
  GDP conv/scan/kkt, attention and staging overlap.
- **No delivery action taken**: all switches default 0; delivery default unchanged; no TODO/block
  change.


## 18. Derived causal kq mask for the sparse direct path (2026-12-26)

**Status:** WIP only, default-off behind a new dedicated switch `LLAMA_NEMOCHONK_DERIVED_MASK=1` (not a
`LLAMA_NEMOCHONK_STEP6` bit; the recommended WIP configuration adds it to the `STEP6=15` set).  Nothing in
delivery `patches/`, no delivery default change, no `TODO.md` change, no block proposed.  New WIP commit and
backup:
- `8a80aefdb` -> `patches/0013-derived-kq-mask.patch` (tree `1f6e658b56f9e9b776c592fb9bc8e841acd0197a`):
  **derived causal kq mask for the sparse direct path**.  Before this change the base kq mask
  `[n_kv, n_tokens]` F16 (~132 MiB per 8K chunk, ~4.9 GiB at the 299K reserve) was still materialised as a
  graph input, CPU-filled by `fill_mask` every ubatch, duplicated into the GPU compute buffer, and read by
  the indexer filter/sparse builder — even in `SPARSE_TOPK=3` (which had only removed the *top-k* mask).
  With `DERIVED_MASK=1` the delivery's existing derived visibility state (`llm_graph_input_kq_derived`:
  `cell_pos [n_kv]`, `tok_lo/tok_hi [n_tokens]`) replaces the packed mask for:

  1. the fused indexer top-k (`GGML_OP_LIGHTNING_INDEXER_TOPK` gains optional derived sources
     `src[4..6]` and `ggml_lightning_indexer_top_k_add_kq_derived()` detaches `src[3]` so the packed mask
     has no consumer and is never allocated).  The CUDA filter/sample/special-fill/fallback kernels and
     the CPU reference evaluate the same causal predicate `cell_pos[c] != INT32_MIN && tok_lo[t] <=
     cell_pos[c] <= tok_hi[t]` (0.0f finite vs `-INFINITY`) instead of reading the packed F16 mask.
  2. the sparse union/membership builder (`flash_attn_topk_to_sparse_indices_kernel` in `fattn.cu`):
     `is_visible()` uses the derived positions when `mask == nullptr`.
  3. flash attention itself: `build_attn_mha()` allows the existing derived-mask substitution when
     `sparse_topk != nullptr` (the derived switch), and `flash_attn_ext_f16_load_mask()` prefers the
     sparse membership bytes over the derived dense branch so the union list is still honoured.
  4. `ggml_backend_cuda_host_buffer_type` gets a 2% COMPUTE-buffer margin while the switch is on, so the
     n_kv-growing host inputs (`cell_pos` 32 KiB/chunk) do not reallocate the whole pinned host compute
     buffer (`cudaMallocHost` of ~490 MiB) and drain the GPU at every ubatch.

  The derived path is taken only when `kq_mask_derivable()` accepts the ubatch (single-sequence prefill
  `n_tokens > 8`, `n_kv % 256 == 0`, no Alibi/SWA, etc.); non-derivable tail chunks and decode/verify
  widths fall back to the packed mask unchanged, so every arithmetic path is the same predicate as the
  packed mask (bit-identical).
- `patches/nemochonk-prefill-step1-6-net.patch` is now the net diff `980a905a3..8a80aefdb`; `0012` is
  still the previous commit (`d096ecce0`).

**Census / non-vacuity.**
- 8K pinned, `DERIVED_MASK=1`, `SPARSE_TOPK_CENSUS=1`, `INDEXER_TOPK_CENSUS=1`, `-lv 4`
  (`results/step18-derived-8k-census.log`):
  `resolve_fused_ops: derived kq mask flash attention enabled`;
  `indexer-topk census: ... mask_skipped=35273984 (51.0% of key scores)` (identical to the packed-mask
  arm); `sparse FA census: n_kv=8448 n_tokens=8188 ... mask=0.0 MiB derived=1` (mask bytes avoided;
  `mask_skipped` was 51.0 % with both representations).
- 32K shipping default `-lv 4` (`results/step18-derived-32k-lv4.log`): every chunk logs
  `sparse FA census ... mask=0.0 MiB derived=1`; the only `ROCm_Host` reallocation is the cold startup
  `0.06 -> 0.12 MiB` and the prefill->decode drop `0.12 -> 0.49 MiB` (no 128 MiB/chunk growth; with the
  host margin `sched_reserve: ROCm_Host compute buffer size = 490.05 MiB`, no per-chunk reallocation).
- 32K kernel profile (`profiles/32k-prod-step6b4-derived-margin-r646/`, SQLite `trace_results.db`):
  total kernel **7566.6 ms** (vs 7584.6 ms baseline; `li_topk_filter` 637.5 ms and `flash_attn_ext_f16`
  525.0 ms are essentially unchanged, as expected — the win is the removed dense mask and its CPU/host
  traffic, not a kernel rewrite).  Profile prompt eval **3966 tok/s** vs 3630.9 baseline; profiled idle
  gaps fell 1446 -> 801 ms (the profiler inflates CPU-side gaps; the real shipping-default deltas below
  are smaller than the profile run suggests).

**Oracles (all green, `DERIVED_MASK=1`):**
- Pinned 8K same-seed greedy text `117 chars sha=77e8cc853f26` (`results/step18-derived-8k-text-pin.log`);
  production-default 8K text `110 chars sha=c9756d944848`
  (`results/step18-derived-8k-text-prod.log`).
- Final-token logits vs the STEP 6 bit 3 dumps (`tools/logits-dump` + `tools/compare-logits.py`, pinned,
  `-c 12288` / `-c 33792`): 8K and 32K both `mean_KLD=0.000000 same_top1=True maxabs=0.000000`
  (`results/step18-derived-logits-{8192,32768}.{bin,log,cmp}`).
- 32K prefill-logit KLD gate against the r646 base (`gate-prefill-logits.sh --base
  ~/.cache/rdna-boosts/nemochonk-prefill/kld-32768-ub8192.kld --ctx 32768 --chunks 1 --ub 8192 --kv q8_0
  --pin "MOE_EXPERT_HEATMAP=load,ROCBLAS_USE_HIPBLASLT=0" --candidate-env "... DERIVED_MASK=1"
  --extra "-ncmoe 40 --host-experts auto"`): **mean KLD 0.000570 / same-top-p 98.968 % PASS**, GPU
  journal clean (`results/step18-derived-kld-32768-gate.log`).
- MTP 8K (pinned): `--spec-type none` and `--spec-type draft-mtp --spec-draft-n-max 3
  --spec-draft-p-min 0.05` both `117 chars sha=77e8cc853f26`
  (`results/step18-derived-mtp-8k-{none,draft}.log`).
- `test-recurrent-state-depth` (model, `-ngl 99 -ncmoe 40 --host-experts auto -fa on -ctk q8_0 -ctv q8_0
  -b 8192 -ub 8192 -c 4096`, pinned): **PASS: total failures = 0**
  (`results/step18-derived-rs-depth-model.log`).
- 299K pinned (`-c 300032 -ub 8192`, `-lv 4`, `results/step18-derived-299k-lv4-pin.log`):
  `sched_reserve` **ROCm0 compute buffer 3839.92 MiB** and **ROCm_Host compute buffer 491.09 MiB**
  (down from 8995.39 / 5168.25 MiB: the dense mask and its GPU copy are gone); final
  `GPU arena_resident 17661.9 MiB` > 8225.3 MiB floor; prompt eval **1214.15 tok/s** (267.75 s /
  299 022 tokens) vs **1116.79 tok/s** baseline = **+8.7 %**.
- Decode unaffected (`llama-bench -p 0 -n 32 -ub 512 -r 2`, shipping default, `tg32`):
  `DERIVED_MASK=0` `38.74 ± 3.93` vs `1` `38.57 ± 3.58` t/s (noise).

**Performance (shipping default, hipBLASLt enabled, `-b 8192 -ub 8192`, `DERIVED_MASK=0` vs `1`
interleaved, same binary; commands include all recommended WIP env plus `-ncmoe 40 --host-experts auto
-fa on -ctk q8_0 -ctv q8_0`):**
| prompt | repeats | DERIVED_MASK=0 (tok/s) | DERIVED_MASK=1 (tok/s) | median delta |
|---|---:|---:|---:|---:|
| 32K | 2 pairs (4 runs, r=2) | 4105.69 / 4097.66 | 4206.20 / 4203.84 | 4101.7 -> 4205.0 (**+2.52 %**) |
| 64K | 2 pairs (4 runs, r=1) | 3625.03 / 3618.61 | 3738.58 / 3735.35 | 3621.8 -> 3737.0 (**+3.18 %**) |
| 131K | 2 pairs (4 runs, r=1) | 3006.41 / 2920.21 | 3099.98 / 3107.32 | 2963.3 -> 3103.7 (**+4.74 %**) |

The pinned 299K point above adds **+8.7 %** (1214.2 vs 1116.8 tok/s).  The 131K/299K gains grow with
context because the removed dense mask scales as `n_kv * n_tokens` (and with it the per-chunk host/GPU
reallocation and fill).

**Findings / open points.**
- The dense base kq mask was still the largest remaining non-kernel cost at long context in the
  `SPARSE_TOPK=3` arm: it added ~5.1 GiB of GPU + ~4.7 GiB of host compute buffer at the 299K reserve and
  forced a pinned-host reallocation plus GPU drain at every ubatch (measured 77–228 ms per prefill chunk
  in the 32K graph-build debug).  The derived mask removes both allocations and all per-ubatch mask fill
  work while remaining bit-identical (0.000000 logits, MTP and rs-depth PASS).
- The 2% host compute-buffer margin is gated on the same WIP switch; without it the n_kv-growing
  `cell_pos` tensor still reallocates the whole ~480 MiB pinned host buffer each ubatch (~120–150 ms gap
  in the profile).  With it, the 32K shipping-default profile drops from 8878 to 8217 ms span.
- The indexer filter kernel (637 ms at 32K) is unchanged and still loads every K tile for every query
  block; now that the derived `tok_hi` / `cell_pos` are available, a future exact optimization could bound
  the filter's K loop to each block's visible key range (or widen the shared-K query tile) — not attempted
  here.
- **No delivery action taken**: all switches default 0; delivery default unchanged; no TODO/block change.

## 19. STEP 6 bits 4-7 -- indexer K bound/pre-dequant, split-after-down staging, narrow RDNA4 rms_norm (2026-12-26)

**Status:** WIP only, all four new bits default-off under the existing `LLAMA_NEMOCHONK_STEP6` bitmask;
nothing in delivery `patches/`, no delivery default change, no `TODO.md` change, no block proposed.
Recommended WIP configuration is now `LLAMA_NEMOCHONK_SPARSE_TOPK=3 LLAMA_NEMOCHONK_INDEXER_TOPK=1
LLAMA_NEMOCHONK_STEP3=3 LLAMA_NEMOCHONK_MXFP4_EXPERT=3 LLAMA_NEMOCHONK_STEP5=5
LLAMA_NEMOCHONK_STEP6=255 LLAMA_NEMOCHONK_DERIVED_MASK=1` (bits 0-7).  New WIP commits and backups
(`~/llama.cpp` branch `wip/nemochonk-prefill`, base delivery tree `980a905a3`, new tip **`c518b5df4`**, tree
**`fed0b7db6abec1c95a9ce048c09abc5ff09dcee0`**):
- `5cb37f5e4` -> `patches/0014-step6-filter-bound-predequant.patch`: **STEP6 bit 4
  (`16`) + bit 5 (`32`)** in `ggml/src/ggml-cuda/lightning-indexer-topk.cu`.  Bit 4 bounds the derived-mask
  filter's 64-key K loop per 8-token block: a tile whose 64 `cell_pos` entries contain no key inside the
  block's `[lo_min, hi_max]` token window is skipped before the K load/dequant/dot (the decision barrier
  also closes the previous tile's compute, so active tiles keep 2 barriers and skipped tiles pay 1); it
  counts per-block tiles in the census.  Bit 5 dequantises the quantised indexer K cache once per op call
  into a dense `half2` scratch (`n_kv x 64 half2`) consumed by the sample and filter kernels instead of
  re-running the Q8_0 dequant conversion inside every 8-token query block.  Both are exact (same per-key
  FMA/score order and candidate order).
- `2be2bb5a9` -> `patches/0015-step6-split-after-down.patch`: **STEP6 bit 6
  (`64`)** in `ggml/src/ggml-backend.cpp`.  In `ggml_backend_sched_split_graph`, a prefill routed host-weight
  **down** projection (`MUL_MAT_ID`, host weight with `K > N`, width above the decode band) ends its split
  right after the routed op, so the staging pipeline records the transport buffer's free event and issues
  the next down-table fill before the long tail (weighted reduction / shared expert / next layer
  attention/GDP) runs.  With two buffers the down-table H2D could previously only overlap the short
  up+activation split and expose ~the excess every layer; the forced split overlaps the tail instead.  A
  split created without inputs by the forced boundary still opens a new split at the next host-weight op so
  the next up table does not merge into the tail.  No extra transport buffer/VRAM is taken.  Exact (split
  boundary only).
- `c518b5df4` -> `patches/0016-step6-narrow-rmsn4.patch`: **STEP6 bit 7
  (`128`)** in `ggml/src/ggml-cuda/norm.cu`.  Permits the existing one-warp narrow `rms_norm_f32<32,4,false>`
  form (same reduction tree as the 128/256-thread scalar launch) on RDNA4 for `ncols <= 128`, gated on the
  bit.  NemoChonk's GDP post-norm runs at `ncols = 64` and was launching 256-thread blocks with 192 idle
  threads (one block per 64-wide head-token row); the narrow form uses one warp with four columns per lane.
  The narrow branch's compile guard was widened from `RDNA2` to `RDNA2 || RDNA4` (RDNA2 behaviour
  unchanged; RDNA4 only reachable through the switch).
- `patches/nemochonk-prefill-step1-6-net.patch` is now the net diff `980a905a3..c518b5df4`; `0001`-`0013`
  remain the earlier WIP backups.

**Census / non-vacuity.**  8K pinned, `STEP6=255`, `STEP3_CENSUS=1`, `STEP6_CENSUS=1`,
`INDEXER_TOPK_CENSUS=1`, `-lv 4` (`results/step19-8k-census.log`):
- `ggml_backend_sched_split_graph: split-after-down prefetch: 28 down-table split(s) closed after the
  routed op; graph has 86 splits` (per chunk); `STEP3 pass census: n_tok=8188 staged_tables=56
  host_bytes=45696.0 MiB n_used=10 n_expert=512 rows_per_expert=159.92`;
- `indexer-topk census: rows=8188 cand_mean=2903.4 cand_min=15 cand_max=4291 valid=6155 underflow=0
  overflow=0 special=2033 forced=0`;
- `indexer-topk census: filter_opt ktile_bound=1 k_tile_skipped=68864/135168 (50.9% of block k-tiles)
  k_half_predequant=1`;
- `sparse FA census: n_kv=8448 n_tokens=8188 top_k=2048 n_kv_max=8448 ... mask=0.0 MiB derived=1`;
- `NEMOCHONK_STEP6 gdn_front_b128 ... nthreads=128`; `NEMOCHONK_STEP6_CENSUS ... producers=28
  consumers=28 pending=0 buf=359.8 MiB`; `NEMOCHONK_STEP6_PREFILL_NORM ... write_read_norm=71 read_norm=29
  bf16_writes=100`.

**Oracles (STEP6=255 + DERIVED_MASK=1, all exact/green):**
- Pinned 8K text **`117 chars sha=77e8cc853f26`** (`results/step19-splitdown-8k-text-pin.log`);
  production-default 8K text **`110 chars sha=c9756d944848`** (`results/step19-8k-text-prod.log`).
- Final-token logits vs the §18 dumps (`tools/logits-dump` + `tools/compare-logits.py`, pinned): 8K and 32K
  both `mean_KLD=0.000000 same_top1=True maxabs=0.000000`
  (`results/step19-splitdown-narrow-logits-32768.cmp`, `results/step19-rmsnarrow-logits-8192.bin`).
- 32K prefill-logit KLD gate against the r646 base: **mean KLD 0.000570 / same-top-p 98.968 % PASS**, GPU
  journal clean (`results/step19-splitdown-narrow-kld-32768-gate.log`).
- MTP 8K pinned: `--spec-type none` and `--spec-type draft-mtp --spec-draft-n-max 3
  --spec-draft-p-min 0.05` both `117 chars sha=77e8cc853f26`
  (`results/step19-mtp-8k-{none,draft}.log`).
- `test-recurrent-state-depth` (model, pinned): **PASS: total failures = 0**
  (`results/step19-rs-depth-model.log`).
- 299K pinned (`-c 300032 -ub 8192 -lv 4`, `results/step19-299k-lv4-pin.log`): `sched_reserve` ROCm0
  compute buffer **3839.92 MiB** + ROCm_Host **491.09 MiB** unchanged; final `arena_resident` **17524.9
  MiB** > 8225.3 MiB floor; prompt eval **1207.58 tok/s** (vs 1116.79 baseline, +8.1 %; §18 ran
  1214.15, within run noise).
- Decode unaffected (`llama-bench -p 0 -n 32 -ub 512 -r 2`, shipping default): `STEP6=127` 39.24 vs `255`
  38.60 t/s (noise).

**Performance (shipping default, hipBLASLt enabled unless noted, `-b 8192 -ub 8192`, interleaved same
binary; all include DERIVED_MASK=1):**
| change / shape | repeats | arm A (tok/s) | arm B (tok/s) | median delta |
|---|---:|---:|---:|---:|
| bit 6 (split-after-down): 32K `STEP6=63` vs `127` | 2 pairs (r=2) | 4214.32 / 4234.67 | 4337.15 / 4355.68 | **4224.5 -> 4346.4 (+2.88 %)** |
| bit 6: 64K `STEP6=63` vs `127` | 2 pairs (r=1) | 3682.09 / 3777.01 | 3848.31 / 3861.86 | **3729.6 -> 3855.1 (+3.37 %)** |
| bit 6: 131K `STEP6=63` vs `127` | 2 pairs (r=1) | 3137.64 / 3066.79 | 3131.99 / 3174.32 | **3102.2 -> 3153.2 (+1.64 %)** |
| bits 4+5 (filter): kernel profile 32K | 2 profiles | filter 653.67 ms (s6=15) | filter 587.92 ms (s6=63) | **-65.75 ms (-10.1 %)** |
| bit 7 (narrow rms): 32K `STEP6=127` vs `255` | 2 pairs (r=2) | 4389.18 / 4200.22 (one noisy) | 4394.12 / 4381.28 | noisy tie on 32K; kernel profile isolates **-80.0 ms** |
| final `STEP6=255` 32K | 2 runs | — | 4394.12 / 4381.28 | median **4387.7** (+4.3 % vs §18 4205.0) |

- 32K kernel profile `profiles/32k-prod-step19-s663-r646` (bits 4+5): total **7549.7 ms**,
  `li_topk_filter` 653.7 -> **587.9 ms**, `li_topk_sample` 53.8 -> **51.3 ms**, `li_topk_fallback`
  variance 42.6/25.7 ms; the pre-dequant kernel itself is 0.46 ms/call-set.
- 32K kernel profile `profiles/32k-prod-step19-s6127-r646` (through bit 6): kernel sum **7591.8 ms**
  (`rms_norm_f32` 107.70 ms); split-after-down is a wall/overlap win, not a kernel-time change.
- 32K kernel profile `profiles/32k-prod-step19-s6255-r646` (final bits 0-7): kernel sum **7611.3 ms**
  (run variance); `rms_norm_f32` family **107.70 -> 27.69 ms** (`<256>` 104.0 -> 12.37 ms plus the new
  `<32,4>` 11.52 ms) = **-80.0 ms (-1.05 %)**.
- Ubatch check with the staging fix: `STEP6=127` 32K `-b/ub 8192` 4358.76 vs `-b/ub 12288` 4362.44
  (tie): the earlier +2.8 % ub12288 advantage (from fewer staged copies) is gone once the down-table fill
  is hidden, so the recommended shape stays `-b 8192 -ub 8192`.  `-ub 16384` still falls below the arena
  floor (auto arena 3837.8 MiB) and regresses.

**Findings / next points.**
- **Split-after-down is the clean staging-overlap fix**: it recovers what depth-3 pipeline buffers were
  tried for without shrinking the arena (stays 2 buffers, reserve/arena unchanged).  It is also why
  ub12288 no longer helps.
- **Narrow rms_norm is a pure kernel win** (bit-identical, -80 ms at 32K); the RDNA4 branch was already
  compiled for RDNA2 and only needed the switch + verify.
- **Filter optimisation is bounded by FP32 compute**: the filter kernel still runs the visible key dots
  at ~45 TFLOP/s FP32 (near peak); bits 4+5 removed overhead (K loads/dequant), not the arithmetic.  The
  remaining indexer side kernels are `top_k_radix` ~105 ms + `li_topk_sample` ~51 ms + fallback/map ~50 ms;
  a smaller candidate cap (6144 -> e.g. 5120; observed max 4291 at 8K, overflow falls back exactly) is a
  possible small follow-up.
- **Front/conv are at VRAM bandwidth peak** (~577 GB/s front 345 ms, ~555 GB/s conv 276 ms); their
  zero-pad traffic is the remaining structural waste (front q/v padded zeros) but eliding it alone is
  unsafe while sequential GDN tail/decode reads the padded width (the earlier finding still holds).
- **Next candidates**: GDP tail fusion (`unary_gated_op` 29 ms + narrow rms 28 ms + norm weight mul 18 ms
  + BF16 convert share) and the 48-block `gdn_bf16_scan` occupancy (`profiles/32k-prod-step19-s6255-r646`:
  scan 317 ms, kkt 200 ms); routed MXFP4 GEMMs (~1.43 s), dense hipBLASLt (~1.7 s) and attention (~530 ms)
  remain the large blocks; do not redo the refuted items (in-place Q8_1 into SQR, split-A up-epilogue
  fusion, pipeline depth 3, stacked GDP GEMM, rectangular scan alone, front-fold zero-pad elision alone).
- **No delivery action taken**: all switches default 0; delivery default unchanged; no TODO/block change.

## 20. STEP 6 bits 8-11 -- BV=32 rectangular scan, KKT K staging, prefill GDN tail fusion, FFN-act BF16 producer (2026-12-26)

**Status:** WIP only, all four new bits default-off under the existing `LLAMA_NEMOCHONK_STEP6`
bitmask; nothing in delivery `patches/`, no delivery default change, no `TODO.md` change, no block
proposed.  Recommended WIP configuration is now `LLAMA_NEMOCHONK_SPARSE_TOPK=3
LLAMA_NEMOCHONK_INDEXER_TOPK=1 LLAMA_NEMOCHONK_STEP3=3 LLAMA_NEMOCHONK_MXFP4_EXPERT=3
LLAMA_NEMOCHONK_STEP5=5 LLAMA_NEMOCHONK_STEP6=4095 LLAMA_NEMOCHONK_DERIVED_MASK=1` (bits 0-11).
New WIP commits and backups (`~/llama.cpp` branch `wip/nemochonk-prefill`, base delivery tree
`980a905a3`, new tip **`b3f54e041`**, tree
**`bd34c2eb60bec44921959e64e920ed09d4d88418`**):
- `bb287e204` -> `patches/0017-step6-gdn-scan32-kkt-stage.patch`: **STEP6 bit 8 (`256`)** in
  `ggml/src/ggml-cuda/gated_delta_net_chunked_bf16.cu` (+ `src/models/nemochonk.cpp`): the RDNA4 BF16
  chunked-GDN scan is templated on its per-block v width `BV`, and the prefill path launches the
  `BV=32` form when the real value width is 64 (`v_valid < VD`, `% 32 == 0`).  With rectangular
  `v_valid=64`, grid = 2 v-blocks x 24 heads = **48 blocks** (same occupancy as the padded 64-wide
  launch) each doing half the v work: per-block v tiles 1 instead of 2, state v tiles 1 instead of 2
  (2 k x 1 v per wave), and the P key-token tiling stays its own 2 tiles per wave.  Every output
  element's WMMA k-reduction order is unchanged.  The model's op param 3 (`v_real`) is now set when
  bit 8 is on too, so the bit is self-contained.  Also **STEP6 bit 10 (`1024`)**: the KKT gram
  kernel stages the chunk's K rows once into a BF16 LDS buffer with `gdn_f2bf4` (the same conversion
  `gdn_fragGo32` uses) and reads its 10 upper-tile operands from LDS instead of re-reading/converting
  K from global per tile (previously ~5x the block's K bytes).  Both exact.
- `b3f54e041` -> `patches/0018-step6-prefill-tail-ffnact-bf16.patch`: **STEP6 bit 9 (`512`)** in
  `ggml/src/ggml-cuda/norm.cu` / `norm.cuh` / `ggml-cuda-try-fuse.cu`: NemoChonk GDN prefill tail
  fusion.  The unfused chain `CONT(last-step view of GDN out) -> SILU(z) -> MUL -> RESHAPE ->
  RMS_NORM(v=64 per head) -> RESHAPE -> MUL(norm weight)` is one warp-per-(head,token) kernel that
  reads the strided GDN view and `z` directly, computes the same `silu(z)*o`, the narrow
  `rms_norm<32,4>` reduction tree (`(p0+p2)+(p1+p3)`) and `(scale*x)*w`, and writes the F32 output plus
  its RNE BF16 copy into `bf16_src1_cache` for the following dense `wo` GEMM.  This removes the
  `cpy_scalar` cont, `unary_gated_op`, `rms_norm_f32<32,4>`, weight `k_bin_bcast` mul and the `wo`
  F32->BF16 convert.  **STEP6 bit 11 (`2048`)** in `unary.cu` / `unary.cuh` / `ggml-cuda-try-fuse.cu`:
  when the FFN activation (`ffn_act_f32`) output feeds a dense BF16 GEMM directly, the same kernel
  also writes its RNE BF16 copy into `bf16_src1_cache` (F32 output still written), so the GEMM skips
  its converter pass.  Both exact.
- `patches/nemochonk-prefill-step1-6-net.patch` is now the net diff `980a905a3..b3f54e041`; `0001`-`0016`
  remain the earlier WIP backups.

**Census / non-vacuity.**  8K pinned, `STEP6=4095`, `STEP6_CENSUS=1`, `STEP3_CENSUS=1`,
`INDEXER_TOPK_CENSUS=1`, `SPARSE_TOPK_CENSUS=1`, `-lv 4` (`results/step20-all-8k-census.log`):
- `NEMOCHONK_STEP6 gdn_scan_bv32 nv=64 S_v=128 blocks=48 threads=256`;
  `NEMOCHONK_STEP6 kkt_stage_k hg=1 H=24 n_tokens=26 chunks=1` (first call; the main chunks take the
  same launch);
- `NEMOCHONK_STEP6_TAIL_PREFILL dev=0 calls=32 bf16_writes=32`;
  `NEMOCHONK_STEP6 ffn_act_bf16 k=24576`;
- `NEMOCHONK_STEP6_PREFILL_NORM dev=0 write_read_norm=71 read_norm=29 bf16_writes=100`;
- `NEMOCHONK_STEP6_CENSUS dev=0 mode=4095 act_q8_xsplit=1 producers=28 consumers=28 pending=0
  written=10075.1 MiB buf=359.8 MiB (quantiser kernels skipped=28)`;
- `split-after-down prefetch: 28 down-table split(s) closed ... graph has 86 splits`;
- `filter_opt ktile_bound=1 k_tile_skipped=68864/135168 (50.9 % of block k-tiles) k_half_predequant=1`;
  `sparse FA census ... mask=0.0 MiB derived=1`.

**Oracles (STEP6=4095 + DERIVED_MASK=1, all exact/green):**
- Pinned 8K text **`117 chars sha=77e8cc853f26`**
  (`results/step20-all-8k-text-pin-s64095.log`); production-default 8K text **`110 chars
  sha=c9756d944848`** (`results/step20-ffnact-8k-text-prod-s64095.log`).
- Final-token logits vs the §19 dumps (`tools/logits-dump` + `tools/compare-logits.py`, pinned): 8K and
  32K both `mean_KLD=0.000000 same_top1=True maxabs=0.000000`
  (`results/step20-all-logits-{8192,32768}.bin`; compare logs `results/step20-all-logits-{8192,32768}.log`).
- 32K prefill-logit KLD gate against the r646 base: **mean KLD 0.000570 / same-top-p 98.968 % PASS**,
  GPU journal clean (`results/step20-all-kld-32768-gate.log`).
- MTP 8K pinned: `--spec-type none` and `--spec-type draft-mtp --spec-draft-n-max 3
  --spec-draft-p-min 0.05` both `117 chars sha=77e8cc853f26`
  (`results/step20-all-mtp-8k-{none,draft}.log`).
- `test-recurrent-state-depth` (model, pinned): **PASS: total failures = 0**
  (`results/step20-all-rs-depth-model.log`).
- 299K pinned (`-c 300032 -ub 8192 -lv 4`, `results/step20-all-299k-lv4-pin.log`): `sched_reserve`
  ROCm0 compute buffer **3839.92 MiB** + ROCm_Host **491.09 MiB** unchanged; final `arena_resident`
  **17524.9 MiB** > 8225.3 MiB floor; prompt eval **1216.4 tok/s** (vs 1116.79 baseline +8.9 %; §19
  1207.58 within noise).
- Decode unaffected (`llama-bench -p 0 -n 32 -ub 512 -r 2`, shipping default): `STEP6=255` 38.82 vs
  `4095` 38.64 t/s (noise).

**Kernel profiles at 32K shipping default (rocprofv3 `--kernel-trace`, `prompt-32768.txt`,
`~/.cache/rdna-boosts/nemochonk-prefill/profiles/`):**
| profile | arm | total kernel | isolated kernel deltas |
|---|---|---:|---|
| `32k-prod-step19-s6255-r646` | §19 baseline (bits 0-7) | 7611.3 ms | scan 316.9, kkt 200.5; tail chain 132.4 (cpy 67.5 + unary 29.1 + rms 11.5 + mul 17.8 + wo convert 6.5) |
| `32k-prod-step20-bv32-s6511-r646` | bits 0-8 (`511`) | 7605.4 ms | **scan 316.9 -> 270.6 ms (-46.3 ms)** |
| `32k-prod-step20-tail-s6767-r646` | bits 0-7 + 9 (`767`) | 7376.9 ms | **tail -> 43.5 ms (-88.9 ms incl. -9 ms wo convert)**; kkt 184.5 |
| `32k-prod-step20-all-s62047-r646` | bits 0-10 (`2047`) | 7331.6 ms | scan 269.2; **kkt 170.9 (-13.6 to -30 ms)**; tail 43.5 |
| `32k-prod-step20-all-s64095-r646` | bits 0-11 (`4095`, final) | 7245.3 ms | **convert_unary 86.7 -> 23.5 (-63.2 ms) with ffn_act_f32 71.1 -> 85.7 (+14.7 ms) = -48.6 ms net**; scan 267.5; kkt 169.5; tail 43.5 |

**Performance (shipping default, hipBLASLt enabled, `-b 8192 -ub 8192 --host-experts auto`,
interleaved same binary, all include DERIVED_MASK=1):**
| prompt | repeats | STEP6=255 (tok/s) | STEP6=4095 (tok/s) | median delta |
|---|---:|---:|---:|---:|
| 32K | 2 pairs (r=2) | 4341.14 / 4378.93 | 4494.96 / 4435.33 | **4360.0 -> 4465.1 (+2.41 %)** |
| 64K | 2 pairs (r=1) | 3887.28 / 3841.28 | 3911.80 / 3902.45 | **3864.3 -> 3907.1 (+1.11 %)** |
| 131K | 2 pairs (r=1) | 3228.23 / 3216.67 | 3274.61 / 3235.11 | **3222.5 -> 3254.9 (+1.01 %)** |

**Findings / next points.**
- **Prefill GDN tail fusion is the largest single win of the four** (-88.9 ms at 32K): the old chain
  wrote and read the 50 MB F32 GDN output three times through `cpy_scalar` / `unary_gated` / `rms_norm`
  / `k_bin_bcast` and then converted to BF16; the fused one-warp kernel reads the strided last-step
  view directly and emits F32 + BF16 once.  Writing the BF16 src1-cache copy also removed the `wo`
  converter (128 calls).  The cache's RNE bits were verified indirectly by the production-default 8K
  text hash and 32K KLD PASS; `GGML_CUDA_BF16_PRODUCER=2` verification runs clean.
- **FFN-activation BF16 producer (bit 11)** removes 63.2 ms of `convert_unary` for +14.7 ms of write
  in `ffn_act_f32` (net -48.6 ms).  It covers both the shared-expert 4096-wide and dense 12288-wide
  activations; 32 remaining `convert_unary` calls (~23.5 ms) are the `fwht` -> BF16 path in the DSA
  layers.
- **BV=32 rectangular scan (bit 8)** recovers only 46.3 ms rather than the ~150 ms a pure v-work
  halving suggested: the scan is dominated by the per-wave P/QK staging and barriers shared by both
  v-blocks and fixed per chunk.  Reducing that would need computing P/sA once per head (e.g. in the
  KKT/gram pass) or a wider block schedule; do not expect another large win from tuning BV alone.
- **KKT K staging (bit 10)** is a modest ~14 ms: the kernel is latency/barrier bound rather than
  purely global-bandwidth bound after the staging.  The KKT grid already saturates the 64 CUs.
- **Remaining 32K buckets (final profile `32k-prod-step20-all-s64095-r646`, 7245 ms kernel):**
  routed MXFP4/MoE ~2.0 s (`mmb_routed_exact` ~1.4 s, `mmb_ffn_act_q8_1` 341 ms at ~555 GB/s,
  `mul_mat_vec_q_moe` 150 ms, weighted reduction 57 ms), dense hipBLASLt `Cijk` ~1.7 s, GDP
  front+conv ~583 ms (at bandwidth peak), indexer filter 581 ms (~45 TFLOP/s FP32 peak) + radix/sample
  ~150 ms, attention FA 520 ms, hc read/norm 531 ms, scan 268 ms, kkt 169 ms, GDP tail fused 43 ms.
  Next structural candidates: fused GDP conv + front (eliminate the 67 KB/token F32 `mixed`
  round-trip; estimated ~200-300 ms but complex), GDP conv+front traffic, indexer side kernels
  (`cap_cols` 6144 -> e.g. 5120; 32K cand_max observed 4625, 131K untested), or a `ffn_act_f32`
  BF16-only path when its F32 output has no other consumer (would save the remaining F32 write).
- **Do not redo:** the previously refuted items (in-place Q8_1 into SQR, split-A up-epilogue fusion,
  pipeline depth 3, stacked GDP GEMM, rectangular scan alone, front-fold zero-pad elision alone).
- **No delivery action taken**: all switches default 0; delivery default unchanged; no TODO/block
  change.

## 21. STEP 6 bit 12 -- fused NemoChonk prefill GDN conv + front (2026-12-26)

**Status:** WIP only, default-off behind the next `LLAMA_NEMOCHONK_STEP6` bit, **bit 12 (`4096`)**;
nothing in delivery `patches/`, no delivery default change, no `TODO.md` change, no block proposed.
Recommended WIP configuration is now `LLAMA_NEMOCHONK_SPARSE_TOPK=3 LLAMA_NEMOCHONK_INDEXER_TOPK=1
LLAMA_NEMOCHONK_STEP3=3 LLAMA_NEMOCHONK_MXFP4_EXPERT=3 LLAMA_NEMOCHONK_STEP5=5
LLAMA_NEMOCHONK_STEP6=8191 LLAMA_NEMOCHONK_DERIVED_MASK=1` (bits 0-12).
New WIP commit and backup (`~/llama.cpp` branch `wip/nemochonk-prefill`, base delivery tree `980a905a3`,
new tip **`fb2137072`**, tree **`bd0dae3613ae67d2a9a58c33a3cc4221f9c6d5ca`**):
- `fb2137072` -> `patches/0019-step6-conv-front-fusion.patch`: **STEP6 bit 12 (`4096`)** in
  `ggml/src/ggml-cuda/gdn-conv.cu`, `gdn-conv.cuh` and `ggml-cuda.cu`.  The NemoChonk GDN prefill conv
  (`gdn_conv_direct_kernel<true,128,false,false,false>`) wrote the 67.6 KB/token F32 conv+SiLU output
  `mixed`, and the front fold (`nc_gdn_front_kernel<128>`) then re-read it to l2-norm the q/k 128-wide
  head rows and write the padded q/k/v/g outputs.  With bit 12 another matcher at the `SSM_CONV` node
  recognises the SILU output's only consumers as the exact front chain
  `RMS_NORM(q view) -> SCALE -> PAD(q), RMS_NORM(k view) -> SCALE, PAD(value), PAD(gate)` (same part
  geometry as `build_gdp`: q channel `h*128+i`, k `3072 + s*3072 + h*128 + i`, v
  `12288 + s*1536 + h*64 + i`, C = 16896) and runs two kernels that compute conv+SiLU and the front
  together without writing or reading `mixed`:
  - `nc_gdn_conv_front_qk_kernel`: one warp per 128-channel head row (24 q rows + 72 k rows, 12 blocks
    of 8 warps), each lane holds 4 channels (`lane + 32*gi`), keeps the direct kernel's 4-tap sliding
    window / silu / state snapshot writes, l2-norms per slot with the same warp butterfly and combines
    the four warp sums with `((s0+s2)+(s1+s3))` (the lane-0 result of the reference 4-warp
    `block_reduce<SUM,128>`), writes the z=0 q steps + q value, k, and the gate pad (row 0 warp).
  - `nc_gdn_conv_front_v_kernel`: one warp per 64-channel value row (72 rows, 9 blocks), two channels
    per lane, writes the value row plus its 64 padded zeros.
  - graph_optimize alloc deps (`ggml_cuda_nc_gdn_conv_front_hold_until`) keep `x_root`, the conv state
    and the gate root alive until the gate PAD so the four early-written outputs cannot alias the
    conv inputs; the compute-time matcher re-checks the byte spans and declines on any overlap.
  `patches/nemochonk-prefill-step1-6-net.patch` is now the net diff `980a905a3..fb2137072`.

**Exactness finding (why the first version differed by 1 ULP).**  The first cut of the fused kernel
differed from the reference chain by 1 ULP on ~3.4 % of q rows (and ~4.6 % of k rows) while the conv
output was bit-identical (verified by writing `mixed` from the fused kernel and running the reference
front on it: 0.000000 logits).  Root cause was not the reduction tree (host and GPU butterflies agreed
on the same lane-0 sums) but **FMA contraction**: in the fused straight-line code the compiler folded
`squared = yv*yv` into the first butterfly add (`v_fmac_f32 v3, v1, v1`), so the square was not rounded
before the add, whereas the reference `block_reduce` kept `gdn_ng_sq`'s product rounded into a separate
`v_mul_f32` (the ternary/shared-memory control flow prevented contraction there).  A single
`asm volatile("" : "+v"(tmp));` after the square restores the reference bits (verified in a standalone
probe: 0x3ec8573d symmetric lanes vs 0x3ec8573c for the contracted form); the 8K/32K logits then read
0.000000 vs the §20 dumps.

**Census / non-vacuity.**  8K pinned, `STEP6=8191`, `STEP6_CENSUS=1 STEP3_CENSUS=1
INDEXER_TOPK_CENSUS=1 SPARSE_TOPK_CENSUS=1 STEP5_CENSUS=1`, `-lv 4`
(`results/step21-convfront-8k-census.log`):
- `NEMOCHONK_STEP6 conv_front_fused C=16896 T=8188 nh=24 r=3 nv=64 qk_blocks=12 v_blocks=9 snaps=1`
  (fires once; the tiny-width 14/4-token graphs decline to the direct conv + front, which stay in
  the profile at ~0.9 ms total);
- `NEMOCHONK_STEP5 qkv_direct_store M=3072,9216,4608 dst_rows=16896 tokens=8188`;
- all earlier censuses unchanged (`gdn_scan_bv32 nv=64 S_v=128 blocks=48 threads=256`,
  `kkt_stage_k hg=1 H=24 n_tokens=26 chunks=1`, `TAIL_PREFILL calls=32 bf16_writes=32`,
  `ffn_act_bf16 k=24576`, `PREFILL_NORM write_read_norm=71 read_norm=29 bf16_writes=100`,
  `STEP6_CENSUS dev=0 mode=8191 ... producers=28 consumers=28 pending=0 buf=359.8 MiB`,
  `filter_opt ktile_bound=1 k_tile_skipped=68864/135168 (50.9 %) k_half_predequant=1`,
  `sparse FA census ... mask=0.0 MiB derived=1`).

**Oracles (STEP6=8191 + DERIVED_MASK=1, all exact/green):**
- Pinned 8K text **`117 chars sha=77e8cc853f26`**
  (`results/step21-convfront-8k-text-pin.log`); production-default 8K text **`110 chars
  sha=c9756d944848`** (`results/step21-convfront-8k-text-prod.log`).
- Final-token logits vs the §20 dumps (`tools/logits-dump` + `tools/compare-logits.py`, pinned,
  `-c 12288` / `-c 33792`): 8K and 32K both `mean_KLD=0.000000 same_top1=True maxabs=0.000000`
  (`results/step21-convfront-logits-{8192,32768}.{bin,cmp}`).
- 32K prefill-logit KLD gate against the r646 base: **mean KLD 0.000570 / same-top-p 98.968 % PASS**,
  GPU journal clean (`results/step21-convfront-kld-32768-gate.log`).
- MTP 8K pinned: `--spec-type none` and `--spec-type draft-mtp --spec-draft-n-max 3
  --spec-draft-p-min 0.05` both `117 chars sha=77e8cc853f26`
  (`results/step21-convfront-mtp-8k-{none,draft}.log`).
- `test-recurrent-state-depth` (model, pinned): **PASS: total failures = 0**
  (`results/step21-convfront-rs-depth-model.log`).
- 299K pinned (`-c 300032 -ub 8192 -lv 4`, `results/step21-convfront-299k-lv4-pin.log`):
  `sched_reserve` **ROCm0 compute buffer 4420.72 MiB** (+580.8 MiB vs §20's 3839.92 MiB -- the alloc
  deps keep `x_root`'s 554 MiB alive through the front outputs, expected cost of the early writes) +
  **ROCm_Host 491.09 MiB** unchanged; final `arena_resident` **17473.9 MiB** > 8225.3 MiB floor
  (§20 17524.9); prompt eval **1228.9 tok/s** (vs §20 1216.4, baseline 1116.79 = **+10.0 %**).
- Decode unaffected (`llama-bench -p 0 -n 32 -ub 512 -r 2`, shipping default): `STEP6=4095` 38.12 vs
  `8191` 38.49 t/s (noise).  Follow-up with `-p 0 -n 1024 -ub 512 -r 1`, shipping default, 2
  interleaved runs per arm (results/step21-decode1024-*.log): no WIP switches 46.93/46.79 (median
  46.86), `STEP6=4095` 46.94/47.03 (46.99), `STEP6=8191` 47.04/47.04 (47.04) t/s -- all within 0.4 %
  (run spread), no decode regression.  Structurally bit 12 cannot touch decode: the matcher requires
  `T > 16` (decode T=1 and MTP verify T=2..4 decline to the unchanged `gdn_conv_direct` +
  `nc_gdn_front` path), and the graph_optimize alloc-dep helper returns nullptr for `T <= 16`.

**Kernel profiles at 32K shipping default (paired, same binary, rocprofv3 `--kernel-trace`,
`prompt-32768.txt`, `~/.cache/rdna-boosts/nemochonk-prefill/profiles/`):**
| profile | arm | total kernel | isolated conv+front |
|---|---|---:|---:|
| `32k-prod-step21-base-s64095-r646` | STEP6=4095 (bits 0-11) | 7362.0 ms | 584.7 ms (`gdn_conv_direct` 260.6 + `nc_gdn_front` 324.1) |
| `32k-prod-step21-convfront-s68191-r646` | STEP6=8191 (bit 12) | 7173.4 ms | **371.7 ms** (`conv_front_qk` 256.3 + `conv_front_v` 115.4) = **-213.0 ms** |
- total kernel **-188.7 ms (-2.56 %)**; the other kernels are within run noise (Cijk +5.9,
  mmb_routed_exact +3.7, filter +2.6, hc_read +11.5, attention +0.2 ms).

**Performance (shipping default, hipBLASLt enabled, `-b 8192 -ub 8192 --host-experts auto`,
interleaved same binary, all include DERIVED_MASK=1):**
| prompt | repeats | STEP6=4095 (tok/s) | STEP6=8191 (tok/s) | median delta |
|---|---:|---:|---:|---:|
| 32K | 2 pairs (r=2) | 4438.13 / 4440.91 | 4503.57 / 4595.53 | **4439.5 -> 4549.6 (+2.48 %)** |
| 64K | 6 pairs (r=1) | 3956.77 / 3975.62 / 3913.81 / 3965.69 / 3948.59 / 3960.30 | 4009.26 / 3971.78 / 4035.66 / 3939.46 / 3944.07 / 3937.92 | **3958.5 -> 3957.9 (flat within run noise; per-pair -0.7 % .. +3.1 %)** |
| 131K | 2 pairs (r=1) | 3256.92 / 3170.10 | 3265.58 / 3305.87 | **3213.5 -> 3285.7 (+2.25 %)** |
The 32K kernel profile (-2.56 %) is the cleanest measurement (paired profiles on one binary); the 64K
bench session was noisy (single-r runs spread 3914-4036) and was flat across 6 interleaved pairs, while
the 131K pair shows the expected +2.25 %.

**Findings / next points.**
- The fused conv+front removes the 67.6 KB/token F32 `mixed` write+read (per 8192-token chunk: old
  conv+front traffic ~2.57 GB -> 1.46 GB, -43 %): conv+front 584.7 -> 371.7 ms at 32K (-213 ms,
  independently confirmed by the paired profiles).  The remaining 371.7 ms is at ~503 GB/s effective
  (the old kernels ran at ~555 GB/s); the q/k norm butterfly and SiLU add compute pressure and the q
  step-0/1 + v 64..127 zero pads are still 24 % of the traffic.
- The 299K compute buffer grew 3839.92 -> 4420.72 MiB (+580.8 MiB, one `x_root` kept alive through the
  front outputs by the alloc deps).  The arena still clears the 8225.3 MiB floor (17473.9 MiB) and
  the reserve/arena is otherwise unchanged; an alternative would need the allocator to know the
  outputs are written at the conv node (or separate buffers), not attempted here.
- Remaining buckets unchanged (32K paired profile): routed MXFP4/MoE ~2.0 s, dense hipBLASLt ~1.76 s,
  indexer filter 593 ms + radix/sample ~150 ms, attention 526 ms, hc read/norm 542 ms, scan 272 ms,
  kkt 177 ms, tail 43 ms.  Next candidates: the indexer `cap_cols` (6144 vs 32K observed cand_max
  4625, mean 3817 -- a smaller cap cuts the radix over ~38 % `-INF` padding; 131K candidate
  distribution still unmeasured), the `ffn_act_f32` F32 store (~16 GB = ~29 ms of its 85.7 ms when its
  F32 output has only the BF16-cache GEMM consumer), the MoE output add `k_bin_bcast` (67 ms, could
  fold into the latent-up GEMM's epilogue with beta=1), and the large routed MXFP4 / attention / hc
  structures.
- **No delivery action taken**: all switches default 0; delivery default unchanged; no TODO/block change.

## 22. Rebase onto r655 and full re-validation (2026-12-26)

**State before new work.** Delivery `origin/main` moved r646 -> **r655** while the campaign was paused:
release **`v20-9c6a37dab-r655`**, fork base **`9c6a37dab`** unchanged, delivery tip **`b03bdd0ac`**, delivery tree
**`de2ca0be3fd4a010c9e234e7c6e64129886b31a2`**, `n_blocks=20` + `n_default=21` (+ `n_temporary=1`).  Since r646
the delivery integrated r647 (issue #655), r648 (PR #657 CPU-miss pool hardening), r649 (issue #659 HIP
ccache depfiles), r650 (PR #658 opt-in RDNA3 iq4_nl attention), r651 (issue #662), r652 (issue #663), r653
(PR #660), r654 (PR #661) and r655 (`TODO` #496: dense exact k-quant, routed MXFP4 and fused FFN-activation
extended to RDNA3_0/RDNA4; RDNA4 keeps routed MXFP4 on stock MMQ).  This is a delivery release only; no
campaign artifact moved into `patches/`, no delivery default changed, no `TODO.md` item opened/changed, no
block proposed.

**Delivery branch rebase.** `wip/nemochonk-prefill` was rebased onto `origin/main` (`75abc0d7`, r655).  The
only conflict was `WORKLOG.md`: the 2026-12-26 roll-over had already moved the 2026-12-25 entries to
`archive/worklog/WORKLOG-20261225.md`, so the campaign seed entry `261225.039` was moved with them (top of
the 2026-12-25 day file) and the day-index row updated `38 -> 39` entries (`261225.001-261225.039`); the
delivery's current-day `WORKLOG.md` entries are untouched.  `.gitignore`'s two campaign tool-binary ignores
stay.  No other record conflict.

**Fork re-cut (`~/llama.cpp`).** A clean `wip/nemochonk-prefill` branch was cut at base `9c6a37dab` and the
new delivery set applied strictly with `scripts/apply-all.sh` (21/21 `git am`): applied tip `b03bdd0ac`, tree
`de2ca0be3fd4a010c9e234e7c6e64129886b31a2` == `release.json`.  Campaign patches `0001`-`0019` were then
re-applied with `git am -3`.  Only `0004` (STEP 4) needed a semantic merge against r655:
- r655 extended the fused FFN-activation chain (`mmb_ffn_act_q8_1_impl` and
  `ggml_cuda_ffn_act_f32_try_fuse`) to RDNA3 (including RDNA3_0) and RDNA4 as default-on, where r646 admitted
  only RDNA3_5 and STEP 4 bit 1 (`LLAMA_NEMOCHONK_MXFP4_EXPERT` bit 2) had narrowed the WIP RDNA4 arm.  The
  merge keeps r655's `RDNA3 || RDNA4` admission (the WIP bit 1 condition is now subsumed by the delivery
  default and is not removed from the bitmask).
- r655's `ggml_cuda_mmb_supported_mmid` removed the RDNA3_5-only MXFP4 restriction while keeping RDNA3 as the
  default routed MMB arch and RDNA4 on stock MMQ.  The merge keeps r655's `mmb_wtype_ok`/`mmb_routed_flag`
  RDNA3 predicate (no stale RDNA3_5-only MXFP4 gate) and retains STEP 4's default-off `nmx_rdna4` bypass for
  `LLAMA_NEMOCHONK_MXFP4_EXPERT` bit 0 on RDNA4, including `t_min = nmx_rdna4 ? 64 : mmb_min_t()`.
No WIP mechanism was dropped; the other 18 patches applied with offsets only.  Rebased WIP commits
(`b03bdd0ac..5402d8124`): `1236b8c05` STEP1, `3aabcd979` STEP2, `064bc6718` STEP3, `bfa5a28f5` STEP4,
`34be9ddec` STEP4b, `3a3c86fa4` STEP5 bit0, `a40126a44` STEP5 bit1, `32ccb481e` STEP5 bit2, `275c908ce`
STEP6 bit0, `b4117b639` bit1, `373a28cf5` bit2, `6b0e38771` bit3, `c733f1d42` derived mask, `961d260f3` bits
4+5, `486efdb02` bit6, `9176e5884` bit7, `8f7a57293` bits8+10, `87559e762` bits9+11, `5402d8124` bit12.
New tip **`5402d8124`**, tree **`790d8352f8c000a17706ef5b013adcba779b9bcc`**.  Required targets built rc 0
(`ggml llama-cli llama-bench llama-perplexity test-recurrent-state-depth -j 14`; the known
`test-backend-ops` `GGML_OP_COUNT == 110/111` static-assert caveat is unchanged).

**Recommended configuration unchanged:** `LLAMA_NEMOCHONK_SPARSE_TOPK=3 LLAMA_NEMOCHONK_INDEXER_TOPK=1
LLAMA_NEMOCHONK_STEP3=3 LLAMA_NEMOCHONK_MXFP4_EXPERT=3 LLAMA_NEMOCHONK_STEP5=5 LLAMA_NEMOCHONK_STEP6=8191
LLAMA_NEMOCHONK_DERIVED_MASK=1` (all switches default-off in the delivery).

**Oracles (all exact/green on the r655 base):**
- Pinned 8K greedy text **`117 chars sha=77e8cc853f26`**
  (`results/step22-r655-8k-text-pin.log`); production-default 8K text **`110 chars sha=c9756d944848`**
  (`results/step22-r655-8k-text-prod.log`).
- Final-token logits vs the §21 dumps (`tools/logits-dump` + `tools/compare-logits.py`, pinned, `-c 12288`/
  `-c 33792`): 8K and 32K both **`mean_KLD=0.000000 same_top1=True maxabs=0.000000`**
  (`results/step22-r655-logits-{8192,32768}.{bin,log,cmp}`).
- 32K prefill-logit KLD gate against the existing r646 base
  `~/.cache/rdna-boosts/nemochonk-prefill/kld-32768-ub8192.kld`: **mean KLD 0.000570 / same-top-p 98.968 %
  PASS**, GPU journal clean (`results/step22-r655-kld-32768-gate.log`).  The unchanged result confirms the
  r655 delivery changes did not move NemoChonk arithmetic on this point; the base artifact stays valid.
- MTP 8K pinned: `--spec-type none` and `--spec-type draft-mtp --spec-draft-n-max 3
  --spec-draft-p-min 0.05` both **`117 chars sha=77e8cc853f26`**
  (`results/step22-r655-mtp-8k-{none,draft}.log`).
- `test-recurrent-state-depth` (model, pinned): **`PASS: total failures = 0`**
  (`results/step22-r655-rs-depth-model.log`).
- 299K pinned (`-c 300032 -ub 8192 -lv 4`, `results/step22-r655-299k-lv4-pin.log`): `sched_reserve` ROCm0
  compute buffer **4420.72 MiB** + ROCm_Host **491.09 MiB** unchanged; `auto cache preflight` floor
  **8225.3 MiB**, final `GPU arena_resident` **17502.6 MiB** > floor, prompt eval **1225.7 tok/s** (vs §21
  1228.9, baseline 1116.79 = +9.8 %).
- Decode unchanged (`llama-bench -p 0 -n 1024 -ub 512 -r 1`, shipping default, interleaved; no WIP
  switches 46.86/46.97 t/s (median 46.92) vs full WIP 46.97/47.03 t/s (median 47.00), +0.17 % within noise;
  `results/step22-r655-decode1024-{base,wip}-e{1,2}.log`).
- Non-vacuity censuses (`-lv 4`, 8K pinned, `results/step22-r655-8k-census.log`): `NEMOCHONK_STEP6
  conv_front_fused C=16896 T=8188 nh=24 r=3 nv=64 qk_blocks=12 v_blocks=9 snaps=1`; `NEMOCHONK_STEP5
  qkv_direct_store M=3072,9216,4608 dst_rows=16896 tokens=8188`; `sparse FA census ... mask=0.0 MiB
  derived=1`; `filter_opt ktile_bound=1 k_tile_skipped=68864/135168 (50.9%) k_half_predequant=1`;
  `gdn_scan_bv32 nv=64 S_v=128 blocks=48 threads=256`; `kkt_stage_k hg=1 H=24 n_tokens=26 chunks=1`;
  `TAIL_PREFILL dev=0 calls=32 bf16_writes=32`; `ffn_act_bf16 k=24576`; `gdn_front_b128 ... nthreads=128`;
  `PREFILL_NORM write_read_norm=71 read_norm=29 bf16_writes=100`; `split-after-down prefetch: 28 ...
  graph has 86 splits`; `STEP6_CENSUS dev=0 mode=8191 act_q8_xsplit=1 producers=28 consumers=28 pending=0
  buf=359.8 MiB`.

**Performance (shipping default, hipBLASLt enabled, `-b 8192 -ub 8192 --host-experts auto`, interleaved
same binary, all include `DERIVED_MASK=1`):**
| prompt | repeats | STEP6=4095 (tok/s) | STEP6=8191 (tok/s) | median delta |
|---|---:|---:|---:|---:|
| 32K | 2 pairs (r=2) | 4346.69 / 4412.68 | 4449.69 / 4573.27 | **4379.7 -> 4511.5 (+3.01 %)** |
| 64K | 6 pairs (r=1) | 3962.67 / 3959.71 / 3976.76 / 3914.96 / 3925.85 / 3964.47 | 3949.34 / 4043.80 / 3946.81 / 4037.63 / 4003.95 / 3915.14 | **3961.2 -> 3976.6 (flat; +0.39 % within run noise)** |
| 131K | 2 pairs (r=1) | 3250.82 / 3240.67 | 3276.16 / 3327.85 | **3245.7 -> 3302.0 (+1.73 %)** |
The bit-12 delta reproduces §21 (+2.48 % at 32K, +2.25 % at 131K); absolute values differ by ~0.5-1.5 %
between sessions and are consistent with the pre-rebase numbers within run noise.

**Paired 32K kernel profiles on r655** (`profiles/32k-prod-step22-base-s4095-r655` and
`32k-prod-step22-convfront-s8191-r655`, `prompt-32768.txt`, rocprofv3 `--kernel-trace`):
| profile | arm | total kernel | conv+front |
|---|---|---:|---:|
| `32k-prod-step22-base-s4095-r655` | STEP6=4095 | 7362.1 ms | 586.3 ms (`gdn_conv_direct` 260.1 + `nc_gdn_front` 326.2) |
| `32k-prod-step22-convfront-s8191-r655` | STEP6=8191 | **7164.4 ms (-197.7 ms, -2.69 %)** | **371.6 ms** (`conv_front_qk` 256.4 + `conv_front_v` 115.2) |
Other kernels are within run noise (mmb_routed_exact 1082.7/1084.8 ms, Cijk top kernels 660.4/669.3 ms,
filter 589.7/592.8 ms, FA 526.1/526.7 ms, hc_read 450.3/443.3, scan 270.9/271.8, kkt 169.0/177.0), and
the total matches §21's paired 7362.0 -> 7173.4 ms within ~0.1 %.

**Findings.**
- r655's RDNA3/RDNA4 extensions did not move NemoChonk arithmetic: text anchors, 8K/32K logits and the
  32K KLD point are identical to r646.  The one semantic merge (`0004`) preserves both r655's new default
  paths and the default-off WIP RDNA4 MXFP4/FFN-act routes; no WIP change was dropped.
- Open points from §21 stand: the +580.8 MiB 299K compute-buffer growth from bit 12's alloc deps (arena
  17502.6 MiB > 8225.3 MiB floor), the noisy 64K A/B, and the 131K indexer candidate distribution is still
  unmeasured.
- WIP backups re-exported on the r655 base: `patches/0001`-`0019` and
  `patches/nemochonk-prefill-step1-6-net.patch` (`b03bdd0ac..5402d8124`); the old r646 net diff is kept as
  `patches/nemochonk-prefill-step1-6-r646-net.patch`, and the r637 net diff remains.
- **No delivery action taken**: switches remain default 0, delivery default unchanged, no TODO/block change.

## 23. Promotion into the delivery — r656 (2026-12-26)

**Status: campaign stays OPEN.**  The maintainer approved folding the validated campaign subset into the
delivery; the promotion landed in release **`v20-9c6a37dab-r656`** (base `9c6a37dab`, derived tip
`73de104ef`, tree `a597a4b88d26eccda3db9ce0f240b45127350ee9`, 20 official + 1 temporary = 21 default blocks,
no new block, no renumbering, no new CLI option, no `TODO.md` item).  What landed is exactly **STEP 1, STEP 2,
STEP 3, STEP 4/4b (grouped MXFP4 + tail tiling), STEP 5 bits 0+2 (front fold + qkv direct-store), STEP 6 bits
0-12, and the derived causal kq mask (`LLAMA_NEMOCHONK_DERIVED_MASK`)**; the refuted **STEP 4 bits 2/3** and
**STEP 5 bit 1** are NOT promoted and stay recorded only in the WIP backups/§10-§12/§14-§22.  Remaining STEP 6
leftovers (indexer cap_cols/radix/sample, `ffn_act_f32` F32-store elision, MoE output add `k_bin_bcast`
epilogue, routed MXFP4/down dense geometry, attention, hc norm) and **STEP 7** (long-context residency/prefetch,
deep-context decode/MTP, final gate ladder) remain OPEN in this campaign (see `README.md`/`HANDOVER.md`).

**Promoted chain and delivery artifacts.**
- Promoted chain: `~/llama-recut7` branch `promoted` at **`35d73316a`** (21 proper commits from `9c6a37dab`,
  final tree `a597a4b88d26eccda3db9ce0f240b45127350ee9`).  `scripts/make-patches.sh ~/llama-recut7 9c6a37dab
  35d73316a` and `scripts/make-release.sh --fork ~/llama-recut7 --base 9c6a37dab --release
  v20-9c6a37dab-r656` produced the current `patches/0000`-`0019` + `0300`, `rdna-boosts-all.patch` and
  `release.json`.
- `~/llama.cpp` (never pushed): `promote/nemochonk-r655` **`342a1c9a4`** and `promote-temp-chain`
  **`97dfba761`**, both tree `a597a4b88d26eccda3db9ce0f240b45127350ee9`; `build-rocm` built at that tree.
  Campaign WIP backup remains branch `backup/nemochonk-r655-wip` **`5402d8124`** (and `backup/nemochonk-prefill-r646`
  `fb2137072`); `wip/nemochonk-prefill/patches/` are now **historical WIP backups** (the promoted code lives
  in the delivery), kept for the record and the refuted arms.
- Delivery block ownership: **`0000`** shared API/op surface (`GGML_OP_LIGHTNING_INDEXER_TOPK`, `ggml-ext.h`
  declarations/defines, RPC protocol 13/assert 111, CPU dispatch/Meta split handler, test-op count);
  **`0004`** sparse top-k attention path (`fattn.cu`/`fattn-common.cuh`/`fattn-mma-f16.cuh`, sparse census,
  MQA sparse op case); **`0005`** fused prefill GDN conv+front, `BV=32` scan, KKT K staging (`gdn-conv.cu`,
  `gated_delta_net_chunked_bf16.cu`); **`0006`** RDNA4 MXFP4 grouped routed experts + tail tiling, act Q8
  xsplit cache, step6 mode helper (`mmb.cu`/`mmb.cuh`); **`0007`** prefill hc read/norm fusion, 128-thread
  front, narrow rms_norm, GDN tail fusion, top-k helpers (`norm.cu`/`unary.cu`/`top-k.cu`); **`0010`** new
  `lightning-indexer-topk.cu`/`.cuh`, CPU reference/dispatch, model wiring; **`0012`** switch defaults, derived
  kq visibility state + 2 % host margin, STEP 3 staging, split-after-down (`llama-graph.cpp`,
  `llama-context.cpp`, `ggml-backend.cpp`); **`0016`** fusion matchers (front fold, qkv direct-store, FFN-act
  BF16 producer) in `ggml-cuda-try-fuse.cu`/`ggml-cuda.cu`.
- Default-on switches are named (the old WIP bitmask names are retired/unread): `LLAMA_NEMOCHONK_SPARSE_ATTN`,
  `LLAMA_NEMOCHONK_FILTERED_INDEXER`, `LLAMA_NEMOCHONK_STEP3`, `GGML_CUDA_MMB_ROUTED_RDNA4`,
  `GGML_CUDA_FUSE_GDN_FRONT_PREFILL`, `GGML_CUDA_GDN_QKV_DIRECT`, `GGML_CUDA_MMB_ACT_Q8_XSPLIT`,
  `LLAMA_NEMOCHONK_INDEXER_MASK_SKIP`, `GGML_CUDA_GDN_FRONT_128T`, `GGML_CUDA_FUSE_HC_PREFILL_NORM`,
  `LLAMA_NEMOCHONK_DERIVED_MASK`, `LLAMA_NEMOCHONK_INDEXER_FILTER_OPT`, `GGML_SCHED_SPLIT_AFTER_DOWN`,
  `GGML_CUDA_RMS_NORM_NARROW`, `GGML_CUDA_GDN_SCAN_BV32`, `GGML_CUDA_GDN_TAIL_PREFILL`,
  `GGML_CUDA_GDN_KKT_STAGE_K`, `GGML_CUDA_FFN_ACT_BF16_PRODUCER`, `GGML_CUDA_GDN_CONV_FRONT_FUSE` (all default
  ON, `=0` restores the pre-promotion path; `DIAGNOSTIC.md` §70, `ENVIRONMENT.md` §70 pointer).  Retained
  diagnostics censuses unchanged (`SPARSE_TOPK_CENSUS`, `INDEXER_TOPK_CENSUS`, `INDEXER_TOPK_FALLBACK`,
  `INDEXER_TOPK_DEBUG`, `STEP3_CENSUS`, `STEP5_CENSUS`, `STEP6_CENSUS`, `MXFP4_EXPERT_CENSUS`,
  `MXFP4_EXPERT_DEBUG`, `CONV_FRONT_DEBUG`).
- Re-cut records: `patches/FILE-SET-RETIREMENTS.tsv` 4 rows for `v20-9c6a37dab-r655` (3 block-`0012` `env`
  LOSS rows that are retained upstream context lines, 1 block-`0003` `ggml-cuda.cu` SHRUNK line-ownership
  re-derivation).  `check-block-closure` 17 within ratchet 32 (was 9; the 8 added are pre-existing
  delivery-name inversions from line-ownership shifts, no new NemoChonk symbol; ratchet not raised);
  `check-block-syntax` 73 (was 74, ratchet 76); hub-header churn OK (5 hub headers real code changes,
  delivery-only declarations moved to `ggml-ext.h`).

**Validation on the promoted default tree** (`~/llama.cpp` at `97dfba761`, logs
`results/step23-promote-*`; pinned `HIP_VISIBLE_DEVICES=0 MOE_EXPERT_HEATMAP=load ROCBLAS_USE_HIPBLASLT=0`
for deterministic arms, production default for perf):
- Pinned 8K greedy text **`117 chars sha=77e8cc853f26`**; production-default 8K **`110 chars sha=c9756d944848`**.
- 8K/32K final-token logits vs §22 dumps: **`mean_KLD=0.000000 same_top1=True maxabs=0.000000`**.
- 32K prefill-logit KLD gate vs existing r646 base `~/.cache/rdna-boosts/nemochonk-prefill/kld-32768-ub8192.kld`:
  **`0.000570 / 98.968 % PASS`** (base PPL 6.2072), GPU journal clean.
- §46 family-switch gate on an affordable confident point (`--ctx 8192 --chunks 1 --ub 8192 --control-ub 4096`,
  base arm `LLAMA_NEMOCHONK_SPARSE_ATTN=0 LLAMA_NEMOCHONK_FILTERED_INDEXER=0`, `--kv q8_0`, pinned, base dir
  `~/.cache/rdna-boosts/nemochonk-prefill`): **PASS** — base PPL **6.5213**, control PPL **6.5258**, candidate
  **0.000589 / 98.852 %**, same-kernel control **0.000558 / 98.999 %**, GPU journal clean.
- MTP 8K pinned: `--spec-type none` and `--spec-type draft-mtp --spec-draft-n-max 3 --spec-draft-p-min 0.05`
  (with `-md mtp-...Q8_0.gguf`) both **`117 chars sha=77e8cc853f26`**.
- `test-recurrent-state-depth` (model, pinned): **`PASS: total failures = 0`**.
- 299K pinned (`-c 300032 -ub 8192 -lv 4`): `sched_reserve` **ROCm0 compute buffer 4420.72 MiB** (+580.8 MiB
  held `x_root` from the conv+front alloc deps) + **ROCm_Host 491.09 MiB**, auto-cache floor **8225.3 MiB**,
  final `GPU arena_resident` **17502.6 MiB** > floor, prompt eval **1222.9 tok/s** (baseline 1116.79 =
  **+9.5 %**).
- Decode unchanged (`llama-bench -p 0 -n 1024 -ub 512 -r 1`, production default): **47.04 / 47.08 t/s**.
- Shipping-default perf (`llama-bench -b 8192 -ub 8192 -n 0`, production default): 32K **4588.58 ± 13.27**
  (2 reps), 64K **3941.25** (1 rep), 131K **3216.28** (1 rep) tok/s — consistent with §22's 4511.5 / 3976.6 /
  3302.0 within the documented run-to-run spread.
- Non-vacuity censuses (`-lv 4`, 8K pinned, retained census envs): `NEMOCHONK_STEP6 conv_front_fused C=16896
  T=8188 nh=24 r=3 nv=64 qk_blocks=12 v_blocks=9 snaps=1`; `NEMOCHONK_STEP5 qkv_direct_store
  M=3072,9216,4608 dst_rows=16896 tokens=8188`; `sparse FA census ... mask=0.0 MiB derived=1`; `filter_opt
  ktile_bound=1 k_tile_skipped=68864/135168 (50.9%) k_half_predequant=1`; `gdn_scan_bv32 nv=64 S_v=128
  blocks=48 threads=256`; `kkt_stage_k hg=1 H=24 n_tokens=26 chunks=1`; `TAIL_PREFILL dev=0 calls=32
  bf16_writes=32`; `ffn_act_bf16 k=24576`; `gdn_front_b128 ... nthreads=128`; `PREFILL_NORM write_read_norm=71
  read_norm=29 bf16_writes=100`; `split-after-down prefetch: 28 ... graph has 86 splits`; `STEP3 pass census:
  n_tok=8188 staged_tables=56 host_bytes=45696.0 MiB rows_per_expert=159.92`; `NEMOCHONK_STEP6_CENSUS dev=0
  mode=8191 ... producers=28 consumers=28`; `MXFP4_EXPERT_CENSUS dev=0 mode=1 path=exact_int8_wmma ...
  tiling=tail_32_64_96_128`.
- Kill switches: every promoted switch individually `=0` at 8K pinned restores **`117 chars
  sha=77e8cc853f26`** for the 17 exact mechanisms and `LLAMA_NEMOCHONK_FILTERED_INDEXER=0`, and
  `LLAMA_NEMOCHONK_SPARSE_ATTN=0` restores the dense family anchor **`113 chars sha=08925572e725`**; the all-off `-lv 4` census arm prints **0** promoted census
  lines; key-census suppression checked (`ROUTED_RDNA4=0` -> no MXFP4 census, `DERIVED_MASK=0` ->
  `mask=131.9 MiB derived=0`, `GDN_CONV_FRONT_FUSE=0` -> `mode=4095` no `conv_front_fused`, `SPARSE_ATTN=0`
  -> no sparse FA census).
- Delivery checks: `scripts/validate-set.sh` PASS (strict 21/21, tree `a597...`, 4 allowed rung rows, closure
  17 within 32, syntax 73 within 76, hub churn OK, credit 0 debt, numeric register 62 rows);
  `check-gen-docs.sh` PASS; `check-credit.sh` PASS; `check-rung-file-sets.py` PASS; `check-hub-header-churn.py`
  OK; `check-numeric-policy.py` OK; `check-offline-tests.sh` PASS (`OFFLINE_TESTS=PASS`, 4 environment-exempt, 1 stale-cache refresh) (see `WORKLOG.md` 261226.024).

**Findings / open items.**  (1) The unreachable refuted STEP 4 code (`compact_x`/`row_map`/mode bits 16+32;
`ggml_cuda_nemochonk_mxfp4_expert_mode()` returns only 0/1) remains compiled in `mmb.cu`/`mmb.cuh`, documented
as non-promoted/unreachable; stripping is deferred to keep the validated tree byte-identical.  (2) Several
inline campaign comments still say "WIP ... default off"; the actual defaults are catalogued in
`DIAGNOSTIC.md` §70 and `scripts/numeric-defaults.tsv` (no behavioural impact).  (3) The +580.8 MiB 299K
compute-buffer growth from the conv+front alloc deps stands (arena 17502.6 MiB > 8225.3 MiB floor); the 64K
A/B is noisy and the 131K indexer candidate distribution is still unmeasured.  (4) Numeric policy: one
family-switch row (`r656-nemochonk-sparse-attn`, `GREEDY-PURITY.md` §132/§46) + 17 exact rows added.  Record:
`WORKLOG.md` 261226.024; `INVARIANTS.md` r656; `GREEDY-PURITY.md` §132; `benchmarks/2026-12-26-nemochonk-prefill-promotion.md`;
`patches/README.md` 261226.024; `DIAGNOSTIC.md`/`ENVIRONMENT.md` §70.


## 24. Release actions and post-promotion campaign cleanup (2026-12-26)

Release **`v20-9c6a37dab-r656`** was merged, tagged and published by `WORKLOG.md` 261226.025: merge commit
`f046b583` on `main` (parents `75abc0d7` + `e6cb8a6c`), annotated tag `v20-9c6a37dab-r656` (tag object
`6c03892a`), main/tag pushed to `origin`; whole-set `all` build rc 0 at tree
`a597a4b88d26eccda3db9ce0f240b45127350ee9`; `scripts/fork-refresh.sh --push --yes` re-cut the personal fork's
`rdna-boosts` branch at base `9c6a37dab`, tree `a597...`, tip `73de104ef` == `release.json.tip` (pushed
`b03bdd0ac -> 73de104ef`; `gh api` confirms sha `73de104ef...`, tree `a597...`).  `scripts/build-containers.sh
--verify-only` immediately after the tag reported 3 missing / 0 stale / 0 module-coverage / 3/6 present (the
release-tagged `full-rocm-10.2` / `rocm-10.2` tags and module coverage missing; the moving tags still carried
the previous release) — the off-host `radiance` worker builds them from the pushed tag, so container publish is
owed/verify after the worker reports, the same state as r655.

**Campaign directory cleanup.**  Now that the promoted code lives in the delivery, the historical WIP backup
directory `wip/nemochonk-prefill/patches/` (29 files, 2.3 MB, r655-base WIP cuts) and the spent
`PROMPT-rebase-and-promote.md` were removed from the campaign directory.  They remain recoverable from git
history (campaign commits `5402d8124` / `24202254`, branch `backup/nemochonk-r655-wip`; the delivery's own
`patches/` carries the promoted code).  What remains in the campaign directory is the documentation/evidence of
what was done (`README.md`, `HANDOVER.md`, `MEASUREMENTS.md` §§1-24, `results/` logs and logit dumps,
`benchmarks/2026-12-26-nemochonk-prefill-promotion.md`) and the material for the remaining work (`PLAN.md`,
`HANDOVER.md`, `prompts/`, `tools/`).  The campaign stays **OPEN** for STEP 6 leftovers + STEP 7; no archive
move, no stub.


## 25. Post-promotion r657 fix — deep-context decode cliff (filtered indexer decode width + decode top-k mask fallback)

**Found after r656 promotion (2026-12-26), fixed in `v20-9c6a37dab-r657` (block `0012`).**  On the MXFP4
model (`/llm/models/Qwen4/35B-A3B/MXFP4/...`) 2-device `-sm tensor`, `llama-bench -p 0 -n 64 -d 65536` read
**19.6 t/s** (vs 80.5 at d0), while `LLAMA_NEMOCHONK_FILTERED_INDEXER=0` read **61.4 t/s**: the fused filtered
indexer (`build_indexer_top_k`) launches `ceil(n_tokens/8)` blocks, so decode `n_tokens=1` ran one warp per
layer scanning 65K keys serially.  The second defect: `build_attn` set `sparse_topk` at decode width, but the
q8_0 tile fallback does not consume it (RDNA4 sparse MMA needs `ncols >= 16`), so decode attended with the
causal mask alone; RDNA4 sparse MMA ncols1=1/2 prototypes are blocked by the AMD `ncols >= 16` guard and were
not pursued.  Fix: fused indexer only for `tokens >= 64`; direct sparse attention only for `n_tokens > 8`, with
the existing dense top-k mask fallback below that.  After: d0 **84.3**, d16384 **68.5**, d65536 **64.4**,
d131072 **57.1 t/s**; plain == MTP-3 8K pinned text `89 chars sha=d7202f8ede4d`; prefill-logit vs r656 base
**-0.000000 / 100.000 %**; gate 74 PASS (hashes `7237543b6dda` / `7c30b7613866` / `d6b95785f1b4`); release
`v20-9c6a37dab-r657`, tree `8a2ff8c941a86ca008bf43b49a8503e7f63ff2be`, tip `ed9f71fc4`.  Campaign stays
OPEN (STEP 6 leftovers + STEP 7 deep-context decode/MTP remain; the dense decode indexer/top-k/attention is
the residual depth cost).  Detail: `benchmarks/2026-12-26-r657-nemochonk-decode-fix.md`.


## 26. FP4 / decode investigation leads (2026-12-27, no measurements yet)

Added `wip/nemochonk-prefill/FP4-LEADS.md` after an external-engine investigation of Caldera's FP4 handling
(including its `mistral5` NemoChonk path).  This is research notes only: no code, no delivery patches, no
measurements.  It records six leads (`FP4-L1`..`FP4-L6`) and the delivery file pointers/oracles for each:

- **FP4-L1 (highest fit for this model/run):** add `MOE_CPU_QTYPE_MXFP4` to the opt-in `MOE_CPU_MISS_POOL`
  with AVX2/AVX-VNNI/AVX-512 multi-token MXFP4 row kernels (Caldera's `mxfp4_avx2*`/`mxfp4_avx512`
  kernels are bitwise equal per token to ggml's MXFP4 CPU dot).  Today the pool supports only Q4_K, Q6_K,
  Q8_0, IQ3_S and IQ2_S, so the `-ncmoe 40 -lme mirror` NemoChonk shape (48 GB MXFP4 in pinned RAM, 32 GiB
  card, MTP width 4) gets no CPU help on misses.
- **FP4-L2:** weight-stationary multi-token MXFP4 MMVQ for the decode/verify band; current
  `mul_mat_vec_q_moe` uses one warp per token column, duplicating weight load/decode across tokens.
- **FP4-L3:** decode-width grouped NemoChonk MXFP4 up -> relu2 + Q8_1 -> down chain (the existing MMB
  xsplit fusion only applies at `T >= 64`).
- **FP4-L4:** opt-in lossy FP8-WMMA W4A8 prompt arm for MXFP4 (E2M1->E4M3 + UE8M0 scales); baseline remains
  the delivery's exact INT8-WMMA grouped path.
- **FP4-L5:** NVFP4 plane layout and calibrated weighted/GPTQ packing for future packs.
- **FP4-L6:** FP4 KV cache later/optional.

`FP4-LEADS.md` also lists the baseline census to collect first, the suggested measurement order (no GPU
jobs in parallel), the campaign anchors/oracles to honour, and the negative lessons (no W4A4 decode, no
native FP4 tensor core on gfx1201, do not copy Caldera's gfx1201 scalar MXFP4 prompt fallback or its
different-pack benchmark numbers).  No `MEASUREMENTS.md` timing table exists for these leads yet; future
sessions should add the measured section here after each arm.

## 27. Pure MXFP4 pack baseline and decode kernel profiles (2026-12-27)

The maintainer downloaded a second NemoChonk pack at
`/llm/models/NemoChonk/Nano-95B-A7B-Preview/MXFP4/` for the expanded prefill+decode campaign.  This section
establishes its identity, its 8K anchors, a decode baseline and the first decode/verify kernel profiles.  No
code changed, `patches/` untouched, delivery tree still `c0df3ced6` (r661) in `~/llama.cpp` `build-rocm`.

### 27.1 Model identity and difference from Q8_K_XL

- Main: `NemoChonk-Nano-95B-A7B-Preview-MXFP4.gguf` (single file, 53,382,640,032 B; `llama-bench` reports
  49.70 GiB), sha256 `ddd9c24d20d8d7b0d7c0a0f20a57f547eb09296ad45817645e0c3a2baa1d6347`.
- MTP draft: `mtp-NemoChonk-Nano-95B-A7B-Preview-MXFP4.gguf` (3,530,462,432 B), sha256
  `36ce093d088dd22895b633231b15a126de621ebe18b4b9d68d5d222734b51b19`.
- 1048 tensors, `general.file_type = 38` (MXFP4 MoE), architecture `nemochonk`, 512 experts / top-10.
- Tensor types: **56 MXFP4** (the 28 routed `ffn_{up,down}_exps` pairs), **394 Q8_0**, **80 BF16**
  (`hc_*_mix`), **518 F32**.  So this is not all-MXFP4: the routed experts are MXFP4 (same role as in
  Q8_K_XL), while **dense trunk matrices are Q8_0** where Q8_K_XL has 394 BF16 (+ 598 F32).  The MTP draft
  head adds block 40's `ffn_{up,down}_exps` MXFP4 pair.
- The `MXFP4/runme` file's comment header is a stale Qwen3.8-Flash-Next template, but its command is the
  NemoChonk MXFP4 server shape: `--load-mode dio --no-kv-unified --ctx-size 262144 --batch-size 8192
  --ubatch-size 8192 --cache-type-k q8_0 --cache-type-v q8_0 -ncmoe 40 -lme mirror`, draft-mtp
  `--spec-draft-n-max 3`, `--threads 15 --cpu-range 1-15 --cpu-strict 1`.

### 27.2 Baseline on the MXFP4 pack (shipping defaults, idle box, one GPU job at a time)

Commands ran in `~/llama.cpp`, `HIP_VISIBLE_DEVICES=0`, `timeout` on every arm.  Logs are
`wip/nemochonk-prefill/results/baseline-mxfp4-*`.

**Plain decode (llama-bench, production default, warmup + 2 measured reps):**

```bash
HIP_VISIBLE_DEVICES=0 timeout 1200 ./build-rocm/bin/llama-bench \
  -m /llm/models/NemoChonk/Nano-95B-A7B-Preview/MXFP4/NemoChonk-Nano-95B-A7B-Preview-MXFP4.gguf \
  -p 0 -n 128 -b 8192 -ub 512,8192 -ngl 99 -ncmoe 40 --host-experts pinned \
  -fa on -ctk q8_0 -ctv q8_0 -lm dio -r 2 -o md
```

| arm | t/s |
|---|---:|
| `tg128`, `-ub 512` | 63.73 ± 3.56 |
| `tg128`, `-ub 8192` | 68.75 ± 0.64 |

**8K prompt anchors** (`-f prompts/prompt-8192.txt -n 20 --seed 42 --temp 0 --single-turn
--no-display-prompt -ngl 99 -ncmoe 40 --host-experts pinned -fa on -ctk q8_0 -ctv q8_0 -b 8192 -ub 8192
-c 16384 -lm dio`, plus `-md <mtp MXFP4> --spec-type draft-mtp --spec-draft-n-max 3 --spec-draft-p-min 0.05`
for MTP):

| arm | text | prompt t/s | generation t/s (n=20) |
|---|---|---:|---:|
| plain, pinned (`MOE_EXPERT_HEATMAP=load ROCBLAS_USE_HIPBLASLT=0`) | `110 chars sha=c9756d944848` | 3137.2 | 50.9 |
| plain, production default | `110 chars sha=c9756d944848` | 2920.8 | 50.8 |
| MTP-3, pinned | `110 chars sha=c9756d944848` | 2967.4 | 68.8 |

The Q8_K_XL pinned anchor `77e8cc853f26` does not apply to this pack (the dense weights are Q8_0, so the
pinned BF16 exact-order path is absent); this pack's 8K anchor is `c9756d944848` in both pinned and default
arms, and MTP-3 preserves it.  Short-prompt decode (`-p "Write three short sentences about the ocean."`,
`-n 128 -c 4096 -b 4096 -ub 4096`, production default): plain **61.7 t/s**, MTP-3 **81.7 t/s** (+32.4 %).

**Census** (`-f prompt-8192.txt -n 4 -lv 4`, same flags, `MOE_CPU_MISS_POOL=auto` plus the campaign census
env vars, log `baseline-mxfp4-census-8k-lv4.log`):
- host experts `PINNED -> the whole host expert set`: 45696.0 of 45696.0 MiB (56/56 tensors);
- expert cache auto arena 21687.8 MiB (47.5 % residency), settled `GPU arena_resident 22545.2 MiB`;
  expert access hits 8679 / fills 5141 (hit 62.80 %, fill 37.20 %); H2D fills 8193.5 MiB; 15 of 56 prefill
  fills declined/stood down and served by scheduler upload;
- **no `moe_cpu_pool` arm line**: `MOE_CPU_MISS_POOL=auto` did not arm because `GGML_TYPE_MXFP4` is not in
  `moe_cpu_pool_qtype_from_ggml()` (FP4-L1 baseline confirmed);
- promoted-path censuses fired normally (e.g. `NEMOCHONK_MXFP4_EXPERT_CENSUS ... path=exact_int8_wmma
  calls=56 tokens=458528 experts=28672 avg_rows_per_expert=159.92`, derived sparse FA `derived=1`, filtered
  indexer `cand_max=4298`).

**Measurement gotchas learned here:** `llama-bench -r 1` has no warmup pass and reads a cold ~30 t/s first
pass on this model; a multi-value arm (`-ncmoe 32,36,38,40` in one invocation) left the later arms at ~30 t/s
while the same arm run alone read 60.6-62.2 t/s.  Use **one fresh process per timing arm**, `-r >= 2`, pin
`MOE_EXPERT_HEATMAP=load`, and expect ±5 t/s fresh-process noise on this host-expert shape.

### 27.3 Decode and MTP-verify kernel profiles (rocprofv3, relative shares)

Traces are under `~/.cache/rdna-boosts/nemochonk-prefill/profiles/` (ROCm 10.2, `--kernel-trace
--output-format csv`).  Profiler runs are slower in wall time than untraced ones; use the kernel-time shares,
not the profiled t/s.

**Plain decode** (`profiles/mxfp4-decode-baseline-ub8192/`, `llama-bench -p 0 -n 64 -ub 8192 ... -r 1`;
total kernel 812.9 ms, profiled `tg64` 51.34 t/s):

| kernel | ms | % |
|---|---:|---:|
| `mul_mat_vec_q_ksplit<Q8_0, ...>` dense family (all variants) | 510.3 | **62.7** |
| `mul_mat_vec_q_moe<MXFP4, 2, false>` (routed up) | 59.0 | 7.3 |
| `mul_mat_vec_q_moe<MXFP4, 4, true>` (routed down + reduction) | 55.2 | 6.8 |
| `__amd_rocclr_fillBufferUnAligned` | 38.1 | 4.7 |
| `mul_mat_vec_f<float>` | 26.1 | 3.2 |
| `hc_read_rms_norm_q8_1_f32<1024>` | 19.6 | 2.4 |
| `__amd_rocclr_copyBuffer` | 14.5 | 1.8 |
| `topk_moe_cuda<512,...>` | 13.3 | 1.6 |
| `gated_delta_net_cuda<float,128,...>` | 11.5 | 1.4 |
| everything else | 55.4 | 6.8 |

**MTP-3 decode** (`profiles/mxfp4-mtp-decode-baseline/`, `llama-cli` with the MXFP4 draft head, short prompt,
`-n 32`, draft-mtp n-max 3): the full trace is 505.8 ms of kernel time, but **that includes ~243 ms of
short-prompt prefill** (144.7 ms of `moe_cache_gather_kernel` + 17.0 ms of `mul_mat_q<MXFP4,16>` + prompt
MMQ/activation work) followed by **262.6 ms of decode** (events starting >= 14395 ms relative to trace t0;
32 generated tokens; profiled Generation 74.9 t/s).  The decode-only breakdown is:

| kernel | ms | % |
|---|---:|---:|
| dense `mul_mat_vec_q_ksplit<Q8_0, ...>` family (multi-token `<8,4>` ~88.6 + `<8,3>` ~8.3 + draft `<8,1>` ~47.8 + other) | 146.9 | **55.9** |
| `mul_mat_vec_q_moe<MXFP4, 2, false>` (+ `<MXFP4, 4, true>` 1.1) | 70.3 | **26.8** |
| everything else (GDP 8.9, router/topk 5.5, copy/fill 5.4, hc 3.7, `ffn_act` 1.6, attention 1.1, other 19.2) | 45.4 | 17.3 |
| **decode kernel total** | **262.6** | 100 |

**Readings for the next step:**
- Plain decode is **dense Q8_0 MMVQ dominated** (63 % of kernel time; ~5 GiB dense + 0.86 GiB Q8_0 output
  head read per token), not routed MXFP4 (14 %).  The dense Q8_0 kernel runs at ~650 GB/s, at the card's
  memory-bandwidth ceiling, so a plain-decode gain needs fewer bytes moved, fewer exposed gaps, or a
  different decode path -- an MXFP4-only kernel change cannot move plain decode much.
- MTP-3 **decode** is also dense Q8_0 dominated (55.9 %), with routed MXFP4 at 26.8 % and everything else
  small.  The `moe_cache_gather_kernel` 28.6 % in the full trace is **prompt prefill staging**, not decode;
  do not attribute it to the decode path.  Dense multi-token verify is already effectively weight-stationary
  in the ksplit kernel: multi-token `<Q8_0,4>` totals ~88.6 ms over ~13 verify steps (6.8 ms/step for 4
  tokens), close to plain single-token dense time (7.85 ms/token), so it reads the dense weights about once
  per verify step, not four times.  Routed MXFP4 is 69.2 ms / ~13 steps = 5.3 ms/step (about 3x plain's
  1.75 ms/token, not 4x), but `mul_mat_vec_q_moe`'s `ids[channel_dst + token_idx*ids_stride]` maps each
  token column to a *different* expert per rank slot, so a per-column weight-stationary change cannot share
  weights without expert grouping (the FP4-L3 grouped decode chain).
**Readings for the next step:**
- Plain decode is **dense Q8_0 MMVQ dominated** (63 % of kernel time; ~5 GiB dense + 0.86 GiB Q8_0 output
  head read per token), not routed MXFP4 (14 %).  The routed host-expert seam is mostly outside the kernel
  trace (cache fills/gathers and PCIe gaps), so a plain-decode gain needs either a better dense-Q8_0/head
  path or fewer host-expert misses; an MXFP4-only kernel change cannot move plain decode much.
- At MTP verify width (4 tokens), **host-expert gather is the single largest kernel (28.6 %)**, dense
  multi-token Q8_0 is 34.1 %, and routed MXFP4 is 18.2 % (14.8 % MMVQ + 3.4 % MMQ).  The existing
  `mul_mat_vec_q_moe` still runs one warp per token (`block_dims(warp_size, ncols_dst)`), so every verify
  column re-reads/decodes the same expert row; the dense `mul_mat_vec_q_ksplit` verify widths (2/3/4) are
  likewise separate columns per token.  This puts FP4-L2 (weight-stationary multi-token, which should cover
  **both** Q8_0 dense and MXFP4 routed verify widths) and FP4-L1 (MXFP4 in `MOE_CPU_MISS_POOL`, targeting
  host misses/gather) ahead of a pure prefill-only kernel, with FP4-L3's grouped decode chain behind them.

## 28. FP4-L1 experiment — MXFP4 in `MOE_CPU_MISS_POOL` (2026-12-27, refuted for the NemoChonk MXFP4 shape)

**Code status:** experimental WIP only, on `~/llama.cpp` branch `wip/nemochonk-decode` commit
`78b161d82ca95dcb47b403b04cd5c73b8aa15bb7` (branched from delivery `c0df3ced6`); delivery `patches/` untouched,
nothing promoted, `~/llama.cpp` returned to `rdna-boosts` at `c0df3ced6` and `build-rocm` rebuilt there.
The WIP added `MOE_CPU_QTYPE_MXFP4` (`moe-cpu-pool-plan.h`), `GGML_TYPE_MXFP4` mapping (`moe-cpu-pool.h`,
`mmvq-moe.cu` guards), `moe_cpu_block_mxfp4` (17 B), scalar + AVX2 MXFP4 x Q8_1 row kernels
(`moe-cpu-pool-kernels.h`), row-bytes/dispatch support, and unit-test coverage
(`tests/test-moe-cpu-pool.cpp`: planner activation, row bytes 408 B at K=768 / 2176 B at K=4096, scalar vs
AVX2 0-ULP parity and double-reference agreement).

**Correctness / mechanism (all green):**
- `./build-rocm/bin/test-moe-cpu-pool` PASS, including `avx2_vs_scalar max_ulp: ... 0` and
  `ALL MOE CPU POOL TESTS PASSED`.
- MXFP4 pack 8K census with `MOE_CPU_MISS_POOL=auto -lv 4`
  (`results/wip-mxfp4-cpupool-census-8k-lv4.log`): pool **armed** (`qtype=6`, `cpu_bench=57.5 GB/s`,
  `link=26.5 GB/s`, `init pcie_frac=0.20`, `threads=12`, `avx2=yes`), `batches=47 jobs=129
  weight_read=205.6 MiB time=5.0 ms (42.8 GB/s)`, `gpu_timeouts=0 gpu_overflows=0`.
- Short-prompt 32-token decode census with `MOE_EXPERT_HEATMAP=load -lv 4`
  (`results/wip-mxfp4-cpupool-decode-census-lv4.log`): expert cache `h=0.8374 (17534/20938 reaches)`,
  `fills=3404` (16.26 % misses), H2D `fills=5425.1 MiB over ~38 tokens = 142.77 MiB/token`; pool
  `batches=778 jobs=1402 weight_read=2234.4 MiB time=48.1 ms (48.7 GB/s)`, timeouts/overflows 0.

**Timing (fresh process per arm, `MOE_EXPERT_HEATMAP=load`, one GPU job at a time, short prompt so the
timing is decode-dominated):**

| arm | plain n=256 gen t/s | MTP-3 n=128 gen t/s |
|---|---:|---:|
| pool off (`MOE_CPU_MISS_POOL=0`) | 63.2 | 81.3 |
| pool `auto` | 60.7 | 79.5 |
| force `PCIE_FRAC=0.2`, threads 4 | 52.8 | — |
| force `PCIE_FRAC=0.2`, threads 8 | 55.7 | — |
| force `PCIE_FRAC=0.5`, threads 8 | 57.4 | — |
| force `PCIE_FRAC=0.8`, threads 8 | 58.2 | — |
| force `PCIE_FRAC=0.0`, threads default | — | 77.7 |

`llama-bench -p 0 -n 128 -ub 8192 -r 2` (heatmap pinned): off `63.70 ± 4.13`, auto `60.75 ± 6.82`.
Every pool arm is slower than off.

**Why (negative result, not a kernel bug):** on this model the heatmap-pinned decode expert cache is at
~84 % hit, so only ~16 % of expert traffic (~143 MiB/token) is a miss, and the host fill is largely hidden
behind the dense Q8_0 compute (~12.5 ms/token kernel).  Delegating misses exposes CPU work and adds the
per-MoE-op publish/wait kernels (2 per layer x 28 layers = 56 extra op pairs per token, plus the wait
kernel's `red_dst` recompute) on the stream; even a 20 % CPU share (`PCIE_FRAC=0.8`) is ~8 % slower.  The
pool's win condition is a low-hit-rate/host-transfer-bound shape (the §130 Qwen3.6-35B-A3B 1 GiB-arena
case, +21 %), not this 83 %-hit dense-compute-bound one.

**Decision / next:** **FP4-L1 is refuted for the NemoChonk MXFP4 shape** and is not proposed for promotion;
keep the WIP commit only as a harness/reference.  The corrected decode-only MTP profile (§27.3) shows dense
Q8_0 MMVQ is 55.9 % and routed MXFP4 26.8 % of decode kernel time; dense multi-token verify is already
effectively weight-stationary (6.8 ms/step for 4 tokens), and routed token columns map to different experts
per rank slot, so FP4-L2's simple per-column sharing needs the FP4-L3 expert grouping to matter.  Re-assess
the next step on the corrected decode-only numbers (candidates: routed grouped verify chain, dense Q8_0
decode gaps/kernels, MTP acceptance/width tuning, `-ncmoe`/residency).

## 29. Decode tuning sweep on the MXFP4 pack (2026-12-27)

Short decode-arm sweep of **existing knobs only** (no code change; `~/llama.cpp` back on `rdna-boosts` at
`c0df3ced6`, `build-rocm` rebuilt there).  All arms one fresh process at a time, `MOE_EXPERT_HEATMAP=load`,
`HIP_VISIBLE_DEVICES=0`, `timeout`.

### 29.1 `-ncmoe` residency trade-off (llama-bench `-p 0 -n 128 -ub 8192 -r 2`, default bench ctx)

| `-ncmoe` | tg128 t/s | note |
|---:|---:|---|
| 16 | load fail | context creation fails |
| 20 | 61.87 ± 0.25 | too few GPU experts, tiny arena -> slower |
| 22 | 65.69 ± 2.14 | |
| 24 | 66.31 ± 1.75 | |
| 25 | 66.66 ± 1.98 | best short-ctx decode |
| 26 | 66.29 ± 2.83 | |
| 27 | 66.12 ± 2.62 | |
| 28 | 66.07 ± 2.07 | |
| 32 | 65.30 ± 2.77 | |
| 36 | 63.94 ± 3.81 | |
| 40 (runme) | 63.73 ± 4.11 | |

At the full server ctx (`-c 262144`, short prompt, `-n 128`, `-b/-ub 8192`): plain decode read
**ncmoe 28: 63.3**, **32: 64.0**, **40: 61.2 t/s**; MTP-3 read **28: 78.1**, **32: 79.6**, **40: 78.5 t/s**
(±~2 t/s noise).  **But the lower settings are not usable for the prefill campaign:** at `-c 262144`
`ncmoe 25` logs the slab transport region yielded (prefill unstaged, arena 4.1 GiB), and `ncmoe 32`
**crashes** in the 32K prefill `llama-bench` (`failed to create context`/decode abort), while `ncmoe 40`
reads `pp32768 3113.12 t/s` and keeps the 20 GiB arena + staging.  Conclusion: keep `-ncmoe 40 -lme
mirror` for the server/prefill shape; the ~3-4 % shorter-ctx decode gain from `24-28` costs prefill.

### 29.2 Existing decode switches (llama-bench `-p 0 -n 128 -ub 8192 -r 2`, heatmap pinned)

| arm | tg128 t/s | delta |
|---|---:|---:|
| baseline (all defaults) | 63.69 ± 4.32 | — |
| `GGML_SCHED_SPLIT_AFTER_DOWN=0` | 63.56 ± 4.20 | flat (as expected: prefill-width gate) |
| `LLAMA_NEMOCHONK_STEP3=0` | 63.43 ± 4.30 | flat |
| `GGML_CUDA_MMVQ_ROW_CONCAT=0` | 60.28 ± 3.57 | **-5.5 %** (row concat is carrying decode) |
| `GGML_CUDA_DISABLE_MMVQ_MOE_BAND=1` | 62.72 ± 3.71 | -1.5 % |
| `GGML_CUDA_DISABLE_MMVQ_DENSE_BAND=1` | 63.86 ± 3.85 | flat |

### 29.3 MTP draft width and the `-md` gotcha (short prompt, `-n 128`, `-c 8192 -b/-ub 8192`)

| arm | Generation t/s |
|---|---:|
| no draft model (`-md` omitted) | 60.5 (b/ub 8192) / 63.3 (b/ub 4096) |
| `--spec-draft-n-max 2` | 79.2 |
| `--spec-draft-n-max 3` (runme) | 80.6 |
| `--spec-draft-n-max 4` | 76.7 |
| `--spec-draft-n-max 5` | 70.3 |

**Gotcha:** passing `-md <draft.gguf>` in `llama-cli` auto-enables `draft-mtp` even when `--spec-type none` is
also given (`-lv 4` logs `spec common_specu: adding speculative implementation 'draft-mtp'` with `n_max=3`).
To measure plain decode you must omit `-md`; `--spec-type none` with `-md` still runs MTP (81.6 t/s in the
"none" arm).  `n-max 3` remains the best short-prompt width; larger widths lose to draft overhead here.


## 30. r664 rebase, Q4_K_XL pack baseline, and the pool-backed decode/MTP cold-map finding (2026-12-27)

### 30.1 Rebase onto the r664 delivery (issue #669 fix) and fork state

The delivery `origin/main` had advanced from `36bc612a` (r662) to `d8787639` (r664).  The campaign branch
`nemochunk-tuning` was rebased onto `origin/main` and force-pushed with lease
(`af3a0c25 -> 5e7ff486` for the pre-§30 docs; the new commits are on top of `d8787639`).  The r664 release
(`v20-9c6a37dab-r664`, base `9c6a37dab`, tree `5387577617c48b9819f453cb226ede5f13277d10`, derived tip
`1bc750ab7`) carries the issue #669 scheduler fixes: block `0012` requires the first wide graph to reach 2048
tokens before staging (`LLAMA_NEMOCHONK_STEP3` bit 0), and block `0019`'s `GGML_SCHED_SPLIT_AFTER_DOWN`
identifies the down table by the `ffn_down` name and is restricted to non-pool-backed (pinned) host masters.
The only conflicts were in the campaign docs and were resolved by replay; no campaign artifact or delivery
patch was touched by the rebase.  `~/llama.cpp` was already at `rdna-boosts` `1bc750ab7` with `build-rocm`
built at the r664 tree; that build is the baseline for this section.

### 30.2 New Q4_K_XL pack — identity, anchors and short-decode baseline

The maintainer added `/llm/models/NemoChonk/Nano-95B-A7B-Preview/Q4_K_XL/`:
- two shards `NemoChonk-Nano-95B-A7B-Preview-UD-Q4_K_XL-00001-of-00002.gguf`
  (49,524,185,280 B) and `-00002-of-00002.gguf` (3,858,659,584 B);
- MTP draft `mtp-NemoChonk-Nano-95B-A7B-Preview-Q8_0.gguf` (3,530,492,736 B), i.e. the Q8_0 head
  (not the MXFP4 pack's MXFP4 draft head);
- `mmproj-BF16.gguf` and the existing `.moe-heatmap` sidecar (all arms below pin `MOE_EXPERT_HEATMAP=load`).

GGUF metadata: architecture `nemochonk`, 40 blocks, 512 experts / top-10, 1048 tensors across the two shards;
tensor types **56 MXFP4** (the routed `ffn_{up,down}_exps` pairs; 44.5 GB + 3.4 GB), **394 Q8_0** (dense trunk;
5.26 GB total), **598 F32** (541 + 57; no BF16 — the 80 `hc_*_mix` tensors are F32 here where the MXFP4 pack
has BF16).  So it has the same routed-MXFP4 / dense-Q8_0 execution shape as the MXFP4 pack (with F32 rather
than BF16 hc weights) and the Q8_0 MTP head of the Q8_K_XL pack.

**8K text anchors** (`prompts/prompt-8192.txt`, `-n 20 --seed 42 --temp 0`, `-ngl 99 -ncmoe 40 -lme mirror
-fa on -ctk q8_0 -ctv q8_0 -b 8192 -ub 8192 -c 16384 -lm dio`, logs `results/baseline-q4kxl-8k-text-*`):

| arm | text | prompt t/s | generation t/s |
|---|---|---:|---:|
| plain, pinned (`MOE_EXPERT_HEATMAP=load ROCBLAS_USE_HIPBLASLT=0`) | `110 chars sha=c9756d944848` | 3865.8 | 44.8 |
| plain, production default | `110 chars sha=c9756d944848` | 3876.0 | 45.0 |
| MTP-3, pinned (`-md <Q8_0 draft> --spec-type draft-mtp --spec-draft-n-max 3 --spec-draft-p-min 0.05`) | `110 chars sha=c9756d944848` | 3353.8 | 54.1 |

The anchor is the same `110 chars sha=c9756d944848` as the MXFP4 pack (both have dense Q8_0 trunk and the
same routed weights; Q8_K_XL's pinned BF16-dense anchor `77e8cc853f26` does not apply here).

**Short-prompt decode baseline** (`-p "Write three short sentences about the ocean." -n 128 --seed 42 --temp 0
-b/-ub 4096 -c 4096`, pinned `MOE_EXPERT_HEATMAP=load`, logs `results/baseline-q4kxl-*`,
`results/tune-Q4KXL-*`):

| arm | plain Gen t/s | MTP-3 Gen t/s | text (both) |
|---|---:|---:|---|
| `-lme mirror` (production pool-backed shape) | 62.6 | 73.9 | `593 chars sha=6ef84c3c8334` |
| `--host-experts pinned` (pinned master) | 65.0 | 81.6 | `593 chars sha=6ef84c3c8334` |

`llama-bench -p 0 -n 128 -b 8192 -ub 512,8192 --host-experts pinned` (production default, heatmap loaded, r 2)
read **66.00 ± 3.21** (`-ub 512`) / **70.92 ± 0.67** (`-ub 8192`) t/s (`results/baseline-q4kxl-decode-plain.log`);
this is the pinned-master path because `llama-bench` has no `-lme` option.  For comparison the MXFP4 pack read
63.73/68.75 in §27 and its short-prompt mirror/pinned arms are 61.0/73.5 and 61.6/81.3 on this tree.

### 30.3 The production host tier is pool-backed, and its covering-pool decode/MTP path is slower

On this box the non-deprecated host-expert tier resolves to a **pool-backed covering mirror**, not the
pinned whole master: `-lme mirror`, `-lme auto` and `-lme 45` all log
`plan_host_expert_placement ... a pinned per-EXPERT pool ... the whole host expert set`, `ROCm_Host model
buffer size = 816.00 MiB` per table + `host pool layout ... a MIRROR (every expert resident)`, while the
deprecated `--host-experts pinned` logs `host_experts_mode=PINNED -> whole host expert set 45696.0 MiB pinned`
(`ROCm_Host model buffer 46512.00 MiB`).  Both arms allocate the same arena and read the same greedy text, but
the pool-backed path is materially slower at the MTP verify width on both packs:

| pack | shape | plain Gen t/s | MTP-3 Gen t/s | 8K MTP-3 text |
|---|---|---:|---:|---|
| MXFP4 | `-lme mirror` (auto/45 identical) | 61.0 | 73.4-73.5 (one early arm 68.1) | `c9756d944848` |
| MXFP4 | `--host-experts pinned` | 61.6 | 81.2-81.3 | `c9756d944848` |
| MXFP4 | mirror + `MOE_HOST_POOL_COLD=0` | 62.6 | 79.2 | `c9756d944848` |
| MXFP4 | mirror + `MOE_HOST_POOL_H2D=1` | 61.0-61.6 | 73.3-73.5 | — |
| MXFP4 | mirror + `MOE_EXPERT_CACHE_SIZE_AT_PRIME=0` | 61.0 | 68.3 | — |
| MXFP4 | mirror + `GGML_SCHED_PIPELINE_BUFS=1/2` | 61.4-61.7 | — | — |
| Q4_K_XL | `-lme mirror` | 62.6 | 73.9 | `6ef84c3c8334` |
| Q4_K_XL | `--host-experts pinned` | 65.0 | 81.6 | `6ef84c3c8334` |

The buffers/prime/H2D knobs are not the cause.  A paired `rocprofv3 --kernel-trace` run on the MXFP4
short-prompt MTP-3 workload (`n=64`, profiles
`~/.cache/rdna-boosts/nemochonk-prefill/profiles/nemochonk-mtp64-{pinned,mirror}-r664/`) shows the difference
inside one kernel: `mul_mat_vec_q_moe<MXFP4,2,false>` (routed up) read **161.28 ms** pinned vs **304.86 ms**
mirror over the same 1701 launches, while the decode kernels' call counts are identical; total kernel time
838.61 ms pinned vs 952.45 ms mirror (profiled generation 69.5 vs 60.7 t/s).  The `moe_cache_gather_kernel`
difference in that trace (144.5 pinned vs 61.2 mirror) is the short-prompt prefill staging, not decode.

**Root cause.**  A covering host pool is a cold-capable partial table (`t.dr_pool_ok`, `slots < n_experts`),
so `devremap_cold_ok_locked(t)` made it take the asynchronous mirror-map path.  In that path
`devremap_prep_locked` seeds the device map with **the pool cold id for every non-resident expert**
(`slots + pool_slot`), so `moe_cache_remap_kernel` never sees a `-1` miss sentinel and the current-routing
sub-mirror repair never runs.  The MoE GEMM then reads a cold expert in place over PCIe from the pool's
mapped host alias inside `mul_mat_vec_q_moe`; at the MTP verify width every token warp reads its cold expert
that way.  The pinned partial master was fixed for exactly this in r643/issue #653 (`devremap_pinned_partial_
repair_locked` routes it through the sub-mirror current-routing repair path), but `devremap_submirror_job_
locked` only extended that to `table_cold_ok(t) && slots < n_experts`, not to a covering pool.  The teardown
census confirms the split: pinned reads `device remap sub-mirror: hits=618 repairs=1902` and
`cold_reaches=726`, while mirror reads no sub-mirror line and `cold_reaches=0`; eliminating the cold path with
`MOE_HOST_POOL_COLD=0` also removes the slow in-GEMM cold reads (`colds=0`) and recovers most of the gap.

### 30.4 WIP fix: covering-pool partial tables take the sub-mirror current-routing repair path

Implemented as a WIP experiment on `~/llama.cpp` branch **`wip/nemochonk-decode-r664`**, commit
**`99b5a5cf9`** (branched from `rdna-boosts` at r664 `1bc750ab7`; only
`ggml/src/ggml-cuda/moe-expert-cache.cu` changed; delivery `patches/` untouched).  The change:
- rename/generalise the partial-repair predicate to `devremap_partial_repair_locked(t)` =
  `devremap_cold_ok_locked(t) && t.slots < t.n_experts` (pinned partial masters unchanged; covering pools
  gated by the new WIP kill switch `MOE_HOST_POOL_PARTIAL_REPAIR`, default 1, `=0` restores the old async
  cold map);
- in `devremap_prep_locked`, when a cold-capable partial table is in the sub-mirror path do **not** seed its
  map with the covering pool's cold ids — leave non-resident experts at `-1` so the remap kernel raises the
  miss sentinel, the repair batch fills an admitted miss into the arena before the GEMM, and pass 2 still
  emits the pool cold id for an admission-rejected expert.

**Results** (same commands/pins/heatmap `load` as §30.2-30.3; rebuilt only `llama-cli`/`llama-bench`;
`~/llama.cpp` then returned to `rdna-boosts` r664 and rebuilt; logs `results/wip2-*` / `results/wip3-*`):

| pack | arm | plain Gen t/s | MTP-3 Gen t/s | text |
|---|---|---:|---:|---|
| MXFP4 | r664 baseline mirror | 61.0 | 73.5 | `591 chars sha=bf979aeb58c4` |
| MXFP4 | WIP mirror default | **62.5** | **79.6** (+8.3 %) | `591 chars sha=bf979aeb58c4` |
| MXFP4 | WIP mirror `MOE_HOST_POOL_PARTIAL_REPAIR=0` | — | 73.5 | — |
| Q4_K_XL | r664 baseline mirror | 62.6 | 73.9 | `593 chars sha=6ef84c3c8334` |
| Q4_K_XL | WIP mirror default | **64.0** | **79.5** (+7.6 %) | `593 chars sha=6ef84c3c8334` |
| MXFP4 | pinned master (reference) | 61.6 | 81.3 | `591 chars sha=bf979aeb58c4` |
| Q4_K_XL | pinned master (reference) | 65.0 | 81.6 | `593 chars sha=6ef84c3c8334` |

Short-prompt plain == MTP-3 text on every WIP arm; the 8K pinned anchor is preserved:
`wip2-mxfp4-8k-text-pin.log` and `wip3-mxfp4-8k-mtp-draft-pin.log` both read `110 chars sha=c9756d944848`,
`wip2-q4kxl-8k-text-pin.log` reads `110 chars sha=c9756d944848`.  Existing `MOE_EXPERT_CACHE_ADMIT=0` on the
WIP did not add anything (MXFP4 MTP-3 79.2, COLD=0 78.8, plain 62.5).  Non-vacuity census with `-lv 4`
(`results/wip2-mirror-partialrepair-mtp3-lv4.log`): `device remap sub-mirror: submirror_hits=624
submirror_repairs=1896 submirror_fallbacks=0 (hit=24.76 %, sync_free=100.00 %, timeouts=0)`,
`cold_reaches=1028`, `expert access: hits=93,681 fills=7,141 colds=1,098 (hit=91.92 % fill=7.01 % cold=1.08 %)`
— the repaired path is live, not a no-op.

**Status / next.**  WIP only — no delivery patch, `INVARIANTS.md`, `TODO.md`, `DIAGNOSTIC.md` or `ENVIRONMENT.md`
change, and nothing proposed for a block without maintainer review.  When promoted this is a line-ownership
change across blocks `0008` (`devremap_partial_repair_locked()` / `devremap_submirror_job_locked()`, beside the
r643 partial-pinned predicate) and `0012` (`devremap_prep_locked`'s map construction and the sibling batching),
with a
documented `MOE_HOST_POOL_PARTIAL_REPAIR=0` kill switch and an `exact`-class note (same bytes; text identity
proven above; no arithmetic change); `gate-prefill-logits.sh` + the broader pool/multi-device gates should be
run on the promoted tree.  The residual ~2 % MTP gap to the deprecated pinned master (79.6 vs 81.3 MXFP4;
79.5 vs 81.6 Q4_K_XL) is the pool-backed fill path itself (`colds` still read from the pool alias / pool-slot
lookup), not the cold-map scheduling defect; Q4_K_XL has the same profile and anchor as the MXFP4 pack for
this class.  `~/llama.cpp` is back on `rdna-boosts` r664; the WIP commit is on the separate branch and
`wip/nemochonk-decode` (`78b161d82`, refuted FP4-L1) remains untouched.

## 31. r665 refresh, host-pool WIP validation, and deep-context decode/MTP (2026-12-27)

### 31.1 Delivery refresh and WIP branch state

Delivery `origin/main` advanced from `d8787639` (r664) to `806e185a` (**r665**,
`v20-9c6a37dab-r665`, same base `9c6a37dab`, tree `0fe53d25116996fc944bab6c54f8cc39840997c0`, tip
`f610b2f7c`; r665 integrated PR #670 in block `0016` — a restored prompt kept in the prompt cache is the last
to be evicted — plus the delivery-campaign audit follow-ups).  The campaign branch `nemochunk-tuning` was
rebased onto `origin/main` `806e185a` (no conflicts) and fast-forwarded locally; nothing was pushed from this
session yet.  `~/llama.cpp` was refreshed with `scripts/fork-refresh.sh --build --yes` (no `--push`) to
`rdna-boosts` at `f610b2f7c`, tree matches `release.json`, and rebuilt (`build-rocm`).  `~/llama.cpp` was
returned to `rdna-boosts` at r665 and rebuilt after the WIP validation below.

The §30.4 partial-repair WIP was re-cut onto r665 as branch **`wip/nemochonk-decode-r665`** at **`7a5c3201b`**
(cherry-pick of `99b5a5cf9`; only `ggml/src/ggml-cuda/moe-expert-cache.cu`, clean because r665 did not touch
that file).  The old `wip/nemochonk-decode-r664` (`99b5a5cf9`) and the refuted `wip/nemochonk-decode`
(`78b161d82`) remain untouched.  Validation on r665 (WIP default, `-lme mirror`, `MOE_EXPERT_HEATMAP=load`,
short prompt `"Write three short sentences about the ocean."`, `-n 128`, logs `wip-r665-*`):

| arm | Gen t/s | text |
|---|---:|---|
| Q4_K_XL plain mirror (n=128) | 63.9 | `593 chars sha=6ef84c3c8334` |
| Q4_K_XL MTP-3 mirror (n=128) | 79.1 | `593 chars sha=6ef84c3c8334` |
| MXFP4 MTP-3 mirror (n=128) | 79.4 | `591 chars sha=bf979aeb58c4` |
| Q4_K_XL 8K pinned anchor | 52.2 (n=20) | `110 chars sha=c9756d944848` |
| Q4_K_XL short plain (n=512) | 64.1 | `593 chars sha=6ef84c3c8334` |
| Q4_K_XL short MTP-3 (n=512) | 79.4 | `593 chars sha=6ef84c3c8334` |

So the §30.4 WIP results reproduce on r665: short-prompt MTP-3 ~79.4-79.6 vs the r664 baseline 73.5-73.9,
anchors unchanged.  No delivery patch, `TODO.md`, `DIAGNOSTIC.md` or `ENVIRONMENT.md` change; promotion of
the WIP fix is still a maintainer decision.

Because the downstream depth work needed a prompt that leaves room for `-n 512` inside `-c 262144`, a new
versioned prompt `prompts/prompt-261000.txt` was added: a byte-prefix of `prompt-299008.txt` (1,143,565 B,
**261,091 tokens** via `llama-tokenize --show-count`, sha256
`855486c9cc1dc4cbbd3bf0dda30397d478b3b1a60e8df67c62b0441ce9aacaa8`).  With the 14-token template wrapper it
leaves ~1,039 cells for generation inside `-c 262144`.

### 31.2 Deep-context decode vs MTP-3 on Q4_K_XL (production mirror shape)

All arms: Q4_K_XL two-shard main + Q8_0 MTP draft, `HIP_VISIBLE_DEVICES=0`, `MOE_EXPERT_HEATMAP=load`
(no `ROCBLAS_USE_HIPBLASLT` pin; production default), WIP partial-repair default on, `-ngl 99 -ncmoe 40
-lme mirror --load-mode dio -fa on -ctk q8_0 -ctv q8_0 -b 8192 -ub 8192 -c 262144`, prompt files
`prompt-65536.txt`, `prompt-131072.txt`, `prompt-261000.txt`, `-n 512 --seed 42 --temp 0 --single-turn`,
one fresh process per arm, sequential.  Text/hash arms had no `-lv`; logs `results/wip-r665-deep512-*`.

**Steady-state (`-n 512`) Generation t/s (prompt t/s in brackets):**

| depth | plain | fixed MTP-3 | MTP-1 | adaptive n-min=1 (default start) | adaptive start=3 |
|---|---:|---:|---:|---:|---:|
| short prompt (n=512, `-c 4096`) | 64.1 | **79.4** | — | 75.6 | 79.0 |
| 65K (`prompt-65536`, 65,536 tok) | 56.2 [3619] | **63.2** [3329] | — | — | — |
| 131K (`prompt-131072`, 131,072 tok) | 52.8 [3185] | 52.5 [2815] | 56.8 [2829] | **56.4** [2743] | 55.7 [2835] |
| 262K (`prompt-261000`, 261,091 tok) | 46.3 [2286] | 42.4 [2003] | **47.6** [2045] | 47.5 [2042] | 45.7 [2011] |

Every arm at a given prompt produced the same greedy text hash: short `6ef84c3c8334`, 65K
`5113b81eb329`, 131K `09e9ab7224e3`, 262K `8e2cac08f38f` (all 512-token texts except short = 593 chars;
note the separate `prompt-262144.txt` n=512 run was truncated by the context limit and is discarded).
MTP commands used `-md mtp-NemoChonk-Nano-95B-A7B-Preview-Q8_0.gguf --spec-type draft-mtp` (or
`draft-mtp-adaptive`) `--spec-draft-n-max 3 --spec-draft-p-min 0.05`; `MTP-1` sets `--spec-draft-n-max 1`;
adaptive adds `--spec-draft-n-min-adaptive 1` (and optionally `--spec-draft-n-start 3`).

**The n=64 arms were misleading and are discarded** (earlier in the session at `-n 64` the 65K/131K
MTP-3 arms read 51.0/43.2 vs plain 51.2/48.4, and a 131K `-lv 4` run with `-n 16` read acceptance 0.444).
With `-n 512` the 65K MTP-3 arm wins (+12.5 %) and 131K MTP-3 is flat; the 65K/131K n=64 numbers were
startup/warm-up skewed.  The 262K loss is real and reproduces at n=512.

**Draft acceptance / adaptive behavior at 131K (`-lv 4`, `-n 512`):**
- fixed MTP-3: acceptance **0.47930** (301 accepted / 628 generated), mean len **2.43**,
  `#calls(b,g,a)=1 210 210`, `#gen drafts=210`, `#acc drafts=150`, `#acc rate/pos=(0.714, 0.443, 0.276)`;
- adaptive (`--spec-draft-n-max 3 --spec-draft-n-min-adaptive 1`, default start): acceptance
  **0.62150** (266/428), mean len **2.09** — it settled on a narrower draft depth, which is why it wins
  at depth despite lower mean tokens per round.

**Draft-context window / ingest-tail arms at 262K (`-n 512`):**

| arm | Prompt t/s | Gen t/s | 262K text |
|---|---:|---:|---|
| plain | 2286.0 | 46.3 | `8e2cac08f38f` |
| MTP-3 (default) | 2002.8 | 42.4 | `8e2cac08f38f` |
| MTP-3 + `--spec-draft-kv-window 8192` | 2040.3 | 42.2 | `8e2cac08f38f` |
| MTP-3 + `LLAMA_MTP_INGEST_TAIL=8192` | 2230.4 | 42.0 | `8e2cac08f38f` |
| MTP-3 + both (`kv-window 8192` + `INGEST_TAIL=8192`) | 2225.8 | 42.0 | `8e2cac08f38f` |
| plain + `MOE_HOST_POOL_PARTIAL_REPAIR=0` (single arm) | 2286.6 | 47.8 | `8e2cac08f38f` |

The draft-side 8192-token window/ingest tail **does not fix the generation loss** (42.0-42.2 vs 42.4); the
ingest tail only recovers prompt speed (2003 -> 2230 t/s, by not feeding the draft the skipped 261K prompt
prefix — its documented purpose: the draft is lossy and the target verifies every token).  The single
kill-switch deep plain arm (47.8 vs WIP 46.3) is within fresh-process noise and does not contradict the
short-prompt WIP gain; a deep-context k-switch repeat was not run.

### 31.3 Mechanism: where the depth cost is

Reading the code on the r665 tree (`src/models/nemochonk.cpp`):
- Both the main model's DSA/MQA layers and the MTP draft block call `build_mqa()` -> `build_indexer_top_k()`
  + `build_attn(..., top_k)`.  So **the attention itself is sparse top-2048 on both paths; the MTP draft
  head does not run a dense O(N) attention kernel.**
- What *is* O(N) per query row is the **indexer**: at decode/verify width (`tokens < 64`) `build_indexer_top_k`
  takes the dense reference path `ggml_lightning_indexer` + `ggml_top_k` (r657 deliberately disabled the
  fused filtered indexer at narrow batches because it parallelises over token rows and collapses to one
  serial block per layer at decode width).  The target verify batch of 4 query rows therefore pays ~4x the
  indexer/FA query work on the 8 DSA layers while its dense/matvec weight work is weight-stationary; at
  262K that exceeds MTP-3's acceptance benefit (mean accepted length 2.43), so wide verify loses to plain
  (and to MTP-1/adaptive, which use width 2).  The draft's own 1-layer indexer over its KV is small and was
  ruled out by the window/ingest-tail arms above.
- Candidate next step (not implemented): a decode-width **KV-parallel filtered indexer** (chunk the keys
  across blocks and reduce the top-k, instead of one block per token row) would attack both plain deep
  decode (64 -> 56 -> 53 -> 46 t/s from short to 262K) and the verify-width multiplier.  This is a STEP 6/7
  follow-up, alongside the existing indexer `cap_cols`/radix/sample leftovers.
- Candidate operational tuning (no delivery change): `draft-mtp-adaptive --spec-draft-n-max 3
  --spec-draft-n-min-adaptive 1` (default start) keeps most of the short-prompt MTP gain (75.6 vs 79.4 at
  n=512; 79.0 with `--spec-draft-n-start 3`) and recovers the deep-context loss (56.4 at 131K, 47.5 at
  262K vs fixed MTP-3 52.5/42.4).  The server `runme` uses fixed `draft-mtp --spec-draft-n-max 3`, which
  loses 8.4 % vs plain at 262K on this box.

## 32. Decode-width lightning indexer + sparse attention fix (WIP, 2026-12-27)

### 32.1 Baseline profile: what was actually slow at depth

Delivery r665 (`f610b2f7c`), Q4_K_XL `-lme mirror -b/-ub 8192 -c 262144`, plain decode at 131K with
`prompt-131072.txt`, `-n 512`, rocprofv3 `--kernel-trace` (`profiles/q4kxl-131k-plain-decode-r665/`,
decode-only tail after the last prefill `mmb`/`Cijk` event, 512 tokens): **7961.9 ms kernel = 15.55 ms/token**
(footer ~52.8 t/s; the difference is host/copy gaps outside the kernel trace).

| bucket | ms/token | % kernel |
|---|---:|---:|
| dense Q8_0 MMVQ (`mul_mat_vec_q_ksplit`) | 7.73 | 49.7 |
| routed MXFP4 MMVQ (`mul_mat_vec_q_moe`) | 3.11 | 20.0 |
| **dense attention `flash_attn_tile<256,256,1,8,...>` over all n_kv** | **1.85** | **11.9** |
| dense indexer score `lightning_indexer_kernel_vec` | 0.43 | 2.7 |
| generic `top_k_radix` (init+hist+select+gather) | 0.58 | 3.7 |
| `top_k_mask_kernel` | 0.04 | 0.2 |
| other (GDP, hc, MoE, copy, etc.) | 1.81 | 11.7 |

The dense indexer path (`ggml_lightning_indexer` score + generic `ggml_top_k`) is ~1.01 ms/token; the
**dense attention over the whole KV cache at decode/verify width** is the larger depth cost (1.85 ms/token
plain, and at MTP-3 verify width the same kernel costs ~3.20 ms/accepted token in the 131K MTP-3 profile
`profiles/q4kxl-131k-mtp3-decode-r665/`: 817.9 ms of `flash_attn_tile` over 256 accepted tokens).  That was
the r657 fallback: the direct sparse form has no q8_0 kernel at `n_tokens <= 8` (RDNA4 sparse MMA needs
`ncols >= 16`), so `build_attn` built a dense `[n_kv, n_tokens]` top-k mask and ran dense attention, while
the fused filtered indexer had been disabled below 64 tokens because its token-row grid collapsed to one
block scanning the cache serially (r657 §25).  The fused indexer itself still uses the exact tile/filter
arithmetic; the dense decode fallback was the thing making depth expensive.

### 32.2 WIP implementation (`wip/nemochonk-indexer-r665`, commit `710f774b5`)

Branch cut from delivery `rdna-boosts` r665 (`f610b2f7c`), three files:
`ggml/src/ggml-cuda/lightning-indexer-topk.cu`, `src/llama-graph.cpp`, `src/models/nemochonk.cpp`.
`~/llama.cpp` was returned to `rdna-boosts` r665 and rebuilt after testing; the WIP commit is on the
separate branch.  Two independent default-on WIP kill switches:

- **`LLAMA_NEMOCHONK_DECODE_INDEXER`** (default 1, `=0` restores the dense reference indexer at decode
  width): enables the fused `ggml_lightning_indexer_top_k` op for `tokens <= 7` (tokens = n_tokens/streams;
  `tokens == 8` keeps the dense reference tile arithmetic).  New decode-width phases:
  * **sample**: one block per (64-sample batch, row), warp-cooperative arithmetic identical to
    `lightning_indexer_kernel_vec` (float4 K dequant, 8 keys/warp, `warp_reduce_sum` per head, relu*weight);
  * **filter**: one block per (64-key tile, row), same arithmetic; writes a candidate list per tile in
    ascending key order (cap = 64/tile) and its count (`part_scores`/`part_idx`/`part_count`);
  * **merge**: one block per row, parallel block prefix scan (per-thread contiguous tasks + warp shfl scan)
    concatenates the tile lists in ascending tile order into the existing `cand_scores`/`cand_idx` buffers;
  * **select**: one block per row, 4-bit ballot radix histogram + ascending-column gather writes the
    `top_k` key indices directly to `dst` in ascending key order for VALID rows (ties take the lowest
    candidate columns, matching `top_k_radix`); a tiny `sort_invalid` kernel sorts only rare
    SPECIAL/UNDERFLOW/OVERFLOW rows so the output is always ascending;
  * the sample threshold uses the existing multi-block `ggml_cuda_op_top_k_f32_radix` + threshold kernel;
    the candidate top-k uses the new sorted select kernel (no `map` kernel in the decode path).
- **`LLAMA_NEMOCHONK_DECODE_SPARSE`** (default 1, `=0` restores the r657 dense top-k mask + dense FA
  fallback): at `n_tokens <= 8` `build_attn` now takes the existing **`kv_rows` + compact mask** form
  (`build_rows_in_cell_order` / selected base mask) so attention reads only the `top_k` selected cells.
  When the fused decode indexer is active (and key type is not F16/F32, top_k is a power of two <= 4096,
  `tokens <= 7`), the op output is already sorted, so the graph uses `ggml_reshape_2d(top_k)` directly and
  **skips the 2048-element `k_argsort_f32_i32`** (which cost 0.30 ms/token at 131K); the dense-reference
  decode indexer path still runs the argsort.

Both switches are WIP-only; no delivery patch, `DIAGNOSTIC.md`/`ENVIRONMENT.md`, `TODO.md` or
`numeric-defaults.tsv` change.  The sparse rows form is the same numeric class as the r656 sparse
attention `family-switch` row (prefill); enabling it at decode width will need a decode-width numeric
record and maintainer decision at promotion.

### 32.3 Oracles / correctness on the WIP build

- **Op-level indexer oracle**: `tools/indexer-topk-oracle` + a temporary decode-arithmetic extension
  (`~/.cache/rdna-boosts/nemochonk-prefill/tools/indexer-oracle-wip.cpp`, adding random q/k/w Q8_0 cases at
  n_tokens 1/4/8) both **ALL PASS** vs the dense `ggml_lightning_indexer` + `ggml_top_k` reference
  (including mask-only tie/overflow/special cases, 131K/300K n_kv, cap override).
- **Greedy text anchors (pinned `MOE_EXPERT_HEATMAP=load ROCBLAS_USE_HIPBLASLT=0`)**:
  * Q8_K_XL 8K plain default == kill0 == MTP-3 = **`117 chars sha=77e8cc853f26`**;
  * Q4_K_XL 8K plain default == MTP-3 = **`110 chars sha=c9756d944848`**;
  * Q4_K_XL short prompt `-n 512`: default plain 62.6 t/s == kill0, text **`593 chars sha=6ef84c3c8334`**
    (MTP-3 default 73.1 t/s, same text);
  * Q4_K_XL 131K pinned `-n 64`: default == kill0 = **`329 chars sha=271c568b23d5`**; at `-n 512`
    unpinned default == indexeroff (`efaa7f631349` plain, `f493353e8e60` MTP-3), showing the fused
    indexer path produces the same output as the dense reference; the text differs from the dense-attention
    kill0 arm as expected for the sparse-attention family switch (pinned 64-token prefix matches).
- **Prefill logits**: `tools/logits-dump` + `tools/compare-logits.py` vs the r656 promotion dumps
  (`results/step23-promote-logits-{8192,32768}.bin`), Q8_K_XL pinned, `-c 12288`/`-c 33792`:
  8K and 32K both **`mean_KLD=0.000000 same_top1=True maxabs=0.000000`**
  (`results/wip-r665-idx6-logits-{8192,32768}.{bin,cmp,log}`) — prefill arithmetic is untouched.
- Owed before any promotion: `gate-prefill-logits.sh` KLD point, `test-recurrent-state-depth`, `gate-tpq`/
  pool gates if folded with the host-pool WIP, a decode-width numeric family-switch record for the sparse
  rows attention (the KLD gate is a prefill point and does not reach decode width), and `validate-set.sh`
  on the promoted tree.

### 32.4 Performance A/B (Q4_K_XL, `-lme mirror`, `-b/-ub 8192 -c 262144`, `-n 512`, production default)

Host-pool partial-repair WIP is NOT in this branch (delivery host path); production arms have no
`ROCBLAS_USE_HIPBLASLT` pin, `MOE_EXPERT_HEATMAP=load`, one fresh process per arm, sequential.  Logs
`results/wip-r665-idx*`; `indexeroff` = `DECODE_INDEXER=0` with sparse attention still on; `kill0` =
`DECODE_INDEXER=0 DECODE_SPARSE=0` (delivery r665 behavior).

| arm | 131K plain | 131K MTP-3 | 262K plain | 262K MTP-3 |
|---|---:|---:|---:|---:|
| kill0 (r665 fallback) | 54.9 | 52.6 | 47.8 | 42.1 |
| indexeroff (dense indexer + sparse attn) | 59.1 | 62.9 | — | — |
| **WIP default (fused indexer + sparse attn)** | **59.2** (+7.8 %) | **63.1** (+20.0 %) | **56.4** (+18.0 %) | **61.4** (+45.8 %) |

Prompt processing is unchanged within noise (`~3.2k tok/s` at 131K, `~2.0-2.3k` at 262K); short-prompt
decode is unchanged (62.6 plain, ~73 MTP-3, same text).  The decode-only profile with the new path
(`profiles/q4kxl-131k-plain-decode-idx10-r665/`) shows dense `flash_attn_tile` replaced by
`flash_attn_ext_vec<256,1>` at **0.103 ms/token** (from 1.85 ms/token, ~18x less), and the graph argsort
relief removes the 0.30 ms/token `k_argsort`; the decode-width indexer itself is at parity with the dense
reference path (default 59.2 vs indexeroff 59.1 plain; 63.1 vs 62.9 MTP-3), so the depth gain is the
attention fix plus the recovered lightning-indexer decode path.  At 262K plain decode is now nearly
depth-flat vs 131K (56.4 vs 59.2), and MTP-3 at 262K (61.4) is now **32 % faster than plain (56.4)** and
**+46 % over the r665 fallback**, reversing the §31 depth regression.

### 32.5 Findings / next

- The r657 "decode cliff" fix had traded the serial fused indexer for a **dense attention over all KV** at
  decode/verify width; that was the dominant depth cost and the MTP verify-width multiplier.  The fix is
  two-part: a decode-width fused indexer that no longer collapses (warp-cooperative score/filter, parallel
  merge, sorted select) and routing decode/verify width through the existing `kv_rows` sparse attention
  form.  The two switches make each part independently A/B-able.
- Fused decode indexer is exact (op oracle + pinned text + default == indexeroff) and at parity with the
  dense reference; further headroom is in the sample-threshold/candidate-select launches (external
  multi-block radix is used for the sample threshold; single-block ballot select costs ~0.3 ms/token in
  total but buys the sorted output that removes the 0.30 ms/token argsort, so the net is a win).  Next
  candidates: combine `part_scores`/`part_idx` into one candidate struct to halve merge traffic, try a
  multi-block decode select without extra launches, and re-test together with the host-pool partial-repair
  WIP once the maintainer decides on that promotion.
- Do not regress the anchors: Q8_K_XL `77e8cc853f26`, Q4_K_XL/MXFP4 `c9756d944848`, short
  `6ef84c3c8334` / `bf979aeb58c4`, 8K/32K logits `0.000000`, 131K pinned `271c568b23d5`.

## 33. r667 promotion — both WIP items folded into the delivery (2026-12-27)

Promoted from the WIP branches into `v20-9c6a37dab-r667` (base `9c6a37dab`, tree
`f4411e9b838023282f743e9da56e413d63f24a4a`, derived tip `65e5a193c`; main `9c25d42c` tagged, fork refreshed;
`WORKLOG.md` 261227.020/.021, `benchmarks/2026-12-27-nemochonk-decode-promotion.md`):

- **A** (`MOE_HOST_POOL_PARTIAL_REPAIR`, blocks `0008`+`0012`): `exact` row `r667-host-pool-partial-repair`;
  `gate-prefill-logits.sh --record --ab "MOE_HOST_POOL_PARTIAL_REPAIR=0" --family-switch` on Q8_K_XL `-lme mirror`
  read -0.000000 / 100.000 % (base PPL 6.5231, control ub4096 0.000580 / 98.755 %); gate 88 `pool-*` arms PASS.
- **B** (`LLAMA_NEMOCHONK_DECODE_INDEXER`, blocks `0010`+`0012`): `exact` row `r667-nemochonk-decode-indexer`;
  decode-width ub=1 point (`--ctx 4096 --chunks 1 --ub 1`) 0.000000 / 100.000 % (base PPL 7.2137); 131K n=512 pinned
  default == noindexer `efaa7f631349` (plain 57.2 vs 57.3 t/s), MTP-3 `f493353e8e60` (63.4 vs 63.1 t/s).
- **B** (`LLAMA_NEMOCHONK_DECODE_SPARSE`, block `0012`): `family-switch` row `r667-nemochonk-decode-sparse`; same
  ub=1 point 0.000509 / 98.876 % (base PPL 7.2156); 131K n=512 pinned nospares == bothoff `09e9ab7224e3` != default
  (near-tie flip; plain 51.8 vs 57.2 t/s, MTP-3 52.3 vs 63.4 t/s); 131K n=64 anchor `271c568b23d5` unchanged.
  `GREEDY-PURITY.md` §133, gate 91 `scripts/gate-nemochonk-decode.sh` (23 checks) PASS.
- Anchors preserved on r667: 8K `c9756d944848` / `77e8cc853f26`, short `6ef84c3c8334` / `bf979aeb58c4`, 131K n=64
  `271c568b23d5`; cross-arch build + coherence `fingon` 9B `0fcee4c7c9cb`, `halo` 9B `0fcee4c7c9cb` / 4B
  `7e6229b260f6`.  Container images for r667 are published by the `radiance` worker (`--verify-only` owed); r666's
  build was superseded by r667.
