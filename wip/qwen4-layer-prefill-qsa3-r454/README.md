# [Qwen4 / `-sm layer` / `qsa3`] Fix 10.7 GiB VRAM skew & broken 2-GPU pipeline prefill (+87% prefill, beats upstream ROCm at 109K), extend `qsa3` to `GQA=8` + native `Q8_0`/`BF16`, fix >256K `uint16_t` overflow

> **Target repo:** `stew675/llama-cpp-rdna-boosts`  
> **Base:** `rdna-boosts-all.patch @ v18-8e821c729-r454 (verified byte-identical on all 7 modified files vs r451)` (upstream `ggml-org/llama.cpp` `8e821c729`)  
> **Patch file:** `0001-qwen4-layer-vram-pipeline-qsa3-gqa8-q8_0.patch` (`7 files changed, 414 insertions(+), 138 deletions(-)`)  
> **Test hardware:** 2× AMD Radeon AI PRO R9700 (`gfx1201`, 31.72 GiB VRAM each, PCIe 4.0 x8), Windows 11, ROCm LLVM 23 (`amdhip64_7`)  
> **Test model:** `Qwen4-35B-A3B-Heretic-Q4_K_M.gguf` (`qwen4exp`, 40 layers / 10 QSA layers, `n_head=16`, `n_head_kv=2` → `GQA=8`, `D=256`, `r=4`, `top_k=2048`) + `mmproj-BF16`, `1M` ctx (`-c 1048576`), `Q8_0` KV (`-ctk q8_0 -ctv q8_0 -fa on`), `-ngl 41 -lzm off -sm layer -dev ROCm0,ROCm1 -ts 0.4756,0.5244 -b 2048 -ub 1024 -np 1 --no-repack -cram 0 --spec-type ngram-mod`

---

## Summary

While benchmarking `Qwen4-35B-A3B` at 1M context under 2-GPU `-sm layer` against official upstream `llama-rocm`, we found two severe multi-GPU `-sm layer` regressions, one silent correctness bug past 256K context, and two high-impact prefill optimizations that close and beat upstream `llama-rocm` on long-context prefill while keeping `rdna-boost`'s **~2×–2.5× decode advantage** and cutting VRAM by **10.7+ GiB**:

1. **Bugfix — `-10.73 GiB` VRAM skew on GPU1 under `-sm layer` (`src/models/qwen4exp.cpp`)**:  
   Key `score_wmma_mask` and `score_wmma_weights` by layer device (`model.dev_layer(il)`) and skip redundant `ggml_view_4d` wrappers when dimensions already match. Eliminates `5 layers × 4 sched copies × 512 MiB = 10.0 GiB` of permanently pinned cross-device zero copies on GPU1 (and useless PCIe zero transfers on every prefill chunk).
2. **Bugfix — Restores 2-GPU `-sm layer` pipeline parallelism (`+59%` prefill alone, `src/llama-context.cpp`)**:  
   Skip graph reuse for wide prefill ubatches (`ubatch.n_tokens > 65`) when `cparams.pipeline_parallel` is active. Fixes an unintended interaction between `rdna-boost`'s power-of-2 KV bucketing (`res->can_reuse() == true` across consecutive prefill ubatches) and the `ggml_backend_sched_synchronize(sched.get())` kept in the reuse branch against upstream `62d6c8cb3`, which previously serialized both GPUs (2 GPUs ran slower than 1 GPU: `2,640` vs `3,255 tok/s`). Full graph reuse and HIP Graph replay remain untouched for decode and n-gram/MTP verify (`<= 65` tokens). Opt-out: `LLAMA_PIPELINE_PREFILL_REUSE=1`.
3. **Bugfix — Silent 16-bit block index overflow past 256K context (`ggml/src/ggml-cuda/fattn-qsa3.cu`)**:  
   Widen `ublk` in `qsa3` row descriptors from `uint16_t` (sentinel `0xFFFF`, max `65,534 × 4 = 262,136` tokens) to `uint32_t` (sentinel `0xFFFFFFFFu`, `uint4` load in `load_desc`).
4. **Optimization — Extend `qsa3` WMMA sparse attention to `GQA = 8` + fused direct `Q8_0`/`BF16` KV packing (`ggml/src/ggml.c`, `ggml/src/ggml-cuda/fattn-qsa3.cu`, `src/models/qwen4exp.cpp`)**:  
   Template `qsa3_attn_kernel<int HQ>` for both `HQ = 8` (`NTILES = 2, NROWS = 32`, `Qwen4-35B-A3B`) and `HQ = 12` (`NTILES = 3, NROWS = 48`), and fuse `Q8_0` / `BF16` dequantization directly into the `qsa3` pack kernels from the natural contiguous KV cache view. Avoids materializing `~4 GiB/GPU` of F32→F16 cast buffers at 1M ctx and eliminates 4 global KV passes per layer. Opt-out: `GGML_CUDA_QSA3=0`.
5. **Optimization — Incremental derived indexer pool in prefill (`src/llama-memory-hybrid-idx.{h,cpp}`, `ggml/src/ggml-cuda/indexer-score.cu`, `src/models/qwen4exp.cpp`)**:  
   Reuse the already-allocated per-layer `qsa_pool` via `ggml_indexer_fill` during single-stream monotonic prefill (with strict monotonicity/contiguity guard falling back to full `[0, n_bid)` refill for 2D/ranked/out-of-order batches) and jump straight to `[RNG[0], RNG[1])` in `indexer_fill_kernel` for `n_stream == 1`. Saves an additional **`563 MiB`** of compute buffer VRAM across 2 GPUs (`-282 MiB/card`) and replaces `O(n_kv)` per-chunk re-pooling (`members`/`slice` graph chain) with `O(ubatch)` incremental updates. Opt-out: `LLAMA_QSA_PREFILL_POOL=0`.

---

## Measured Results (2× R9700 `gfx1201`, `Qwen4-35B-A3B-Q4_K_M`, 1M ctx, `Q8_0` KV)

### 1. Head-to-Head: Pre-Fix `llama-rdna` vs Patched `llama-rdna` vs Official `llama-rocm` (`-sm layer -np 1`)

| Metric | Pre-Fix `llama-rdna` (`r451` orig) | `llama-rdna` Baseline (Fix 1 only) | Official `llama-rocm` | **Patched `llama-rdna` (All 5 fixes)** | Delta vs Pre-Fix `rdna` / vs `rocm` |
|---|---:|---:|---:|---:|---|
| **`sched_reserve` ROCm0 compute** | 2,301.6 MiB | 2,301.6 MiB | 7,628.7 MiB | **2,020.0 MiB** | `-282 MiB` / **`-73.5%` vs rocm** |
| **`sched_reserve` ROCm1 compute** | **13,143.5 MiB** (BUG) | 2,442.4 MiB | 7,745.6 MiB | **2,160.8 MiB** | **`-10.73 GiB`** / **`-72.1%` vs rocm** |
| **`sched_reserve` `ROCm_Host`** | 180.3 MiB | 180.3 MiB | 2,197.0 MiB | **180.3 MiB** | **`-91.8%` vs rocm** |
| **Real D3DKMT VRAM (load, GPU0 / GPU1)** | 20.49 / **30.16 GiB** | 20.49 / 19.69 GiB | 25.44 / 24.82 GiB | **20.21 / 19.41 GiB** | **`-10.75 GiB` on GPU1** / **`-10.64 GiB` total vs rocm** |
| **53,921 tok cold — Prefill** | ~2,395 tok/s | 2,394.7 tok/s (`22.52s`) | 4,330.7 tok/s (`12.45s`) | **4,169.3 tok/s** (`12.93s`) | **`+74.1%`** / 96.3% of rocm |
| **53,921 tok cold — Decode (256 tok)** | ~85 tok/s | 55.8 tok/s (`4.57s`) | 46.5 tok/s (`5.48s`) | **85.4 tok/s** (`2.99s`) | **`1.84×` faster than rocm** |
| **53,921 tok cold — End-to-End wall** | ~27.1 s | 27.12 s | 17.96 s | **15.95 s** | **`-11.2%` faster than rocm** |
| **+13,469 tok @ 67K warm — Prefill** | ~2,323 tok/s | 2,323.0 tok/s (`5.80s`) | 3,341.8 tok/s (`4.03s`) | **3,863.2 tok/s** (`3.49s`) | **`+66.3%`** / **`+15.6%` faster than rocm** |
| **109,009 tok cold (109K) — Prefill** | ~2,406 tok/s | 2,406.2 tok/s (`45.30s`) | 4,183.9 tok/s (`26.05s`) | **4,508.8 tok/s** (`24.18s`) | **`+87.4%`** / **`+7.8%` faster than rocm** |
| **109,009 tok cold (109K) — Decode (256 tok)** | ~97 tok/s | 100.5 tok/s (`2.54s`) | 38.6 tok/s (`6.61s`) | **97.4 tok/s** (`2.62s`) | **`2.52×` faster than rocm** |
| **109,009 tok cold (109K) — End-to-End wall** | ~47.9 s | 47.88 s | 32.70 s | **26.82 s** | **`-18.0%` faster than rocm** |

### 2. Ablation Ladder (`-sm layer -np 1`, Same Binary with Env Kill-Switches)

| Configuration | `sched_reserve` (GPU0 / GPU1) | 54K Cold Prefill | +13.5K @ 67K Warm | 109K Cold Prefill |
|---|---:|---:|---:|---:|
| Orig `r451` (no fixes) | 2,301.6 / **13,143.5 MiB** | ~2,395 tok/s | ~2,323 tok/s | ~2,406 tok/s |
| Fix 1 only (`QSA3=0 POOL=0 PIPE_REUSE=1`) | 2,301.6 / 2,442.4 MiB | 2,394.7 tok/s | 2,323.0 tok/s | 2,406.2 tok/s |
| + Fix 2 Pipeline prefill (`QSA3=0 POOL=0`) | 2,301.6 / 2,442.4 MiB | **3,808.2 tok/s** (`+59.0%`) | **3,512.1 tok/s** (`+51.2%`) | — |
| + Fix 2 + Opt 5 Prefill pool (`QSA3=0`) | **2,020.0 / 2,160.8 MiB** (`-563 MiB`) | 3,678.6 tok/s | **3,565.7 tok/s** | — |
| + Fix 2 + Opt 4 `qsa3 GQA=8 Q8_0` (`POOL=0`) | 2,301.6 / 2,442.4 MiB | **4,265.4 tok/s** (`+78.1%`) | **3,906.4 tok/s** (`+68.2%`) | **4,523.2 tok/s** (`+88.0%`) |
| **All 5 enabled (default)** | **2,020.0 / 2,160.8 MiB** | **4,169.3 tok/s** (`+74.1%`) | **3,863.2 tok/s** (`+66.3%`) | **4,508.8 tok/s** (`+87.4%`) |

*(Note: At 54K–109K, `LLAMA_QSA_PREFILL_POOL=1` trades `<0.3%` at 109K for `-563 MiB` compute VRAM across 2 GPUs and `O(ubatch)` instead of `O(n_kv)` indexer pool scaling toward 256K–1M ctx.)*

### 3. `-sm tensor` Compatibility & Correctness / Parity Checks

- **`-sm tensor` (`Meta()` backend)**: Loads cleanly with zero asserts (`Meta() compute buffer size = 1,849.29 MiB`, D3DKMT load `21.84 / 20.71 GiB`), completes 54K cold (`1,712.5 tok/s`), +13.5K warm (`1,695.7 tok/s`), and 109K cold (`1,775.1 tok/s` prefill, **`128.5 tok/s`** decode).
- **Greedy output parity (`temperature=0, top_k=1, seed=42`)**:
  - Enabling Fix 2 (pipeline prefill reuse bypass) produced **bit-for-bit identical 256-token SHA256 hashes** on every single test against the synchronized baseline (`f7f93a2b8f584fd6` on 54K `QSA3=0`, `0342f2e4a4799c0c` on 54K `QSA3=1`, `aa3110cd5d1a2b42` on +13.5K warm across all arms including `llama-rocm`, and `fdc5e6a0f06eafa1` on 109K `QSA3=1`).
  - Needle-in-a-haystack accuracy at **53,921 tokens** and **109,009 tokens**: accurately retrieved exact 10-hex MD5 digests and subsystem names (`REC-00042` & `REC-00500`) across all tested arms.

---

## Root-Cause Details

### 1. Why GPU1 had `+10.73 GiB` extra compute buffer under `-sm layer`

In `src/models/qwen4exp.cpp` (`score_wmma_mask()` and `score_wmma_weights()`):
- `score_wmma_mask()` created a single shared `512 MiB` F16 zero tensor (`qsa_score_m_262144_1024_1`, `[262144, 1024]` for 1M ctx / `r=4` / `-ub 1024`) on the **first QSA layer's device (`ROCm0`)**, then wrapped it in a fresh per-layer `ggml_view_4d` (`mask_v`) for each of the 10 QSA layers.
- Under `-sm layer -ngl 41`, `cparams.pipeline_parallel` sets `sched->n_copies = 4`.
- `ggml_backend_sched_split_graph()` deduplicates cross-device split input copies by `hash_id(mask_v)` — which is the **per-layer view pointer**, NOT the underlying base tensor.
- Because the 5 QSA layers on `ROCm1` (`[23, 27, 31, 35, 39]`) each had a distinct `mask_v` pointing to `ROCm0`, the scheduler allocated **`5 layers × 4 copies × 512 MiB = 10.0 GiB`** of permanently pinned (`INPUT | OUTPUT`) zero buffers on `ROCm1` and copied zeros across PCIe on every prefill chunk.

**Fix:** Key `score_wmma_mask` (`qsm_%llx_%lld_%lld_%lld`) and `score_wmma_weights` (`qsw_%llx_%lld_%lld`) by `(uintptr_t) model.dev_layer(il)` (compact names well under `GGML_MAX_NAME = 64`), and return the base tensor directly without a `ggml_view_4d` when `score_blocks == n_blocks && n_query == strip`. Single-GPU and `-sm tensor` (`Meta` device) still share a single buffer.

### 2. Why 2-GPU `-sm layer` prefill ran slower than 1 GPU (`2,640` vs `3,255 tok/s`)

Single-GPU sanity check on the exact same 10K prompt proved `llama-rdna` was already **1.52×–1.76× faster than `llama-rocm` per GPU** (`3,255`–`3,751 tok/s` vs `2,136 tok/s`, decode `121.6` vs `78.9 tok/s`). Yet on 2 GPUs (`-sm layer`):
- `llama-rocm` scaled **up** to `3,588 tok/s` (`~7,500 tok/s` steady-state), with `graphs reused = 0` during prefill (`cur_copy` rotating `0 → 1 → 2 → 3` across ubatches so `ROCm0` and `ROCm1` overlap).
- `llama-rdna` dropped **down** to `2,640 tok/s` (`~2,980 tok/s` steady-state), with `graphs reused = 13` during a 21K prefill.

Root cause: `rdna-boost` rounds `n_kv` to power-of-2 buckets so decode hits HIP Graph reuse. As an unintended side effect, `res->can_reuse(gparams)` returns `true` across dozens of consecutive prefill ubatches inside each KV bucket (`8K..16K`, `16K..32K`, `32K..64K`, `64K..128K`). Every reused prefill ubatch then:
1. Skips `ggml_backend_sched_alloc_graph()`, keeping `sched->cur_copy` pinned to a single copy slot; and
2. Executes `ggml_backend_sched_synchronize(sched.get())` at `src/llama-context.cpp:3161` (kept against upstream `62d6c8cb3`), draining both GPUs to idle between every single `1024`-token ubatch.

**Fix:** In `llama_context::process_ubatch()`, skip graph reuse when `cparams.pipeline_parallel && ubatch.n_tokens > 65 && !pipeline_prefill_reuse` (strictly above HIP Graph capture cap 32 and n-gram/MTP verify width 65). Wide prefill ubatches take the `else` path (`alloc_graph` rotates `cur_copy` across all 4 slots, matching upstream `llama-rocm` with zero host sync), while decode and speculative verify retain 100% graph reuse and HIP Graph replay.

### 3. `fattn-qsa3.cu` `uint16_t` overflow >256K ctx + `GQA = 8` + fused `Q8_0`/`BF16` pack

- **Overflow bug**: `qsa3_rows_kernel` and `qsa3_merge_kernel` stored unique KV block indices in `uint16_t` (`0xFFFF` sentinel). Since each block is 4 tokens, any KV cache cell above `65,534 × 4 = 262,136` silently wrapped around modulo 65,536 on 1M-context Qwen4 models. Widened `ublk` to `uint32_t` (`0xFFFFFFFFu` sentinel, `uint4` load in `load_desc`).
- **`GQA = 8` + direct `Q8_0`/`BF16` pack**: `fattn-qsa3.cu` hardcoded `QSA3_HQ = 12` (`NTILES = 3, NROWS = 48`), rejecting `Qwen4-35B-A3B` (`GQA = 8`) and forcing fallback to the SIMT `fattn-qsa.cu` VEC kernel. Furthermore, `qsa3_f16_cast` in `qwen4exp.cpp` cast quantized KV views (`Q8_0 → F32 → F16`) inside the compute graph, which would consume ~4 GiB/GPU of scratch buffers at 1M ctx. Templating `qsa3_attn_kernel<int HQ>` for `HQ ∈ {8, 12}` and adding fused `qsa3_pack_{keys,values}_{bf16,q8_0}_kernel` (plus accepting `F16`/`BF16`/`Q8_0` in `ggml_flash_attn_qsa_set_packed`) enables zero-cast WMMA sparse prefill directly on `Q8_0` KV caches.

### 4. Incremental derived indexer pool during prefill

Previously, `qwen4exp.cpp::build_qsa_top_k()` only used the pre-allocated per-layer F32 `qsa_pool` on the decode `use_fused` path, while prefill fell back to the 12-op `get_rows -> reshape -> mean -> rms_norm -> mul -> rope` chain from scratch on every ubatch (allocating `members`/`slice` compute buffers and redoing all `n_blocks` every chunk). Wiring `ggml_indexer_fill` into the prefill branch (guarded by `indexer_fill_op_supported()`, single-stream monotonicity check in `llama-memory-hybrid-idx.cpp`, and direct `[RNG[0], RNG[1])` range iteration in `indexer-score.cu`) reuses `qsa_pool` incrementally across prefill chunks and turns.

---

## Modified Files & Kill-Switches

```
 ggml/src/ggml-cuda/fattn-qsa3.cu    | 287 ++++++++++++++++++++++++++----------
 ggml/src/ggml-cuda/indexer-score.cu |  25 ++--
 ggml/src/ggml.c                     |   4 +-
 src/llama-context.cpp               |  18 ++-
 src/llama-memory-hybrid-idx.cpp     |  57 +++++--
 src/llama-memory-hybrid-idx.h       |   5 +-
 src/models/qwen4exp.cpp             | 156 +++++++++++++++-----
 7 files changed, 414 insertions(+), 138 deletions(-)
```

**Environment kill-switches for A/B verification:**
- `LLAMA_PIPELINE_PREFILL_REUSE=1` — restore graph reuse during `-sm layer` prefill (disables Fix 2)
- `GGML_CUDA_QSA3=0` — disable `qsa3` WMMA sparse attention (falls back to `fattn-qsa` VEC)
- `LLAMA_QSA_PREFILL_POOL=0` — disable incremental `ggml_indexer_fill` during prefill

**How to apply on top of `v18-8e821c729-r451`:**
```bash
git apply 0001-qwen4-layer-vram-pipeline-qsa3-gqa8-q8_0.patch
```
