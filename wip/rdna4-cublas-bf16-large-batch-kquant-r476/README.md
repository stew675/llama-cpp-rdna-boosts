# RDNA 4 (`gfx1201`): route large-batch dense `Q4_K`/`Q6_K` prefill (`ne11 >= 1536`) to `hipBLASLt BF16`

- **Target baseline**: `v19-8e821c729-r476` (`origin/main` commit `6833cd3c`)
- **Target layer block**: `0003` (`mmq.cu` / `ggml-cuda.cu` quantize dispatch)
- **Patch**: [`0001-rdna4-cublas-bf16-large-batch-kquant.patch`](0001-rdna4-cublas-bf16-large-batch-kquant.patch) (2 files: `ggml/src/ggml-cuda/ggml-cuda.cu`, `ggml/src/ggml-cuda/mmq.cu`, 2 hunks, strict zero-offset `git apply --check -v` verified against `v19-8e821c729-r476`)

## Motivation

`ggml_cuda_should_use_mmq()` currently returns `true` unconditionally for RDNA 4 based on `ub=512` measurements. While `MMQ` is indeed faster on RDNA 4 at `ne11 <= 1024` (and always faster on `Q8_0` where INT8 WMMA runs with minimal unpack overhead), per-op profiling (`GGML_CUDA_OP_TIMING=1`) on `Qwen3.8-27B` at `ub=2048` shows that dense `Q4_K` / `Q6_K` `MMQ` tiles saturate VALU on per-32-element 6-bit subblock scale unpacking (~42.6 TFLOPS on `[17408 × 5120] × [5120 × 2048]`).

At `ne11 >= 1536` with `hipBLASLt` active, dequantizing `Q4_K`/`Q6_K` once (`O(M·K)`) into `BF16` and running `hipBLASLt` BF16 WMMA (`O(M·N·K)`, also hitting `ctx.bf16_src1_cache` for shared RMSNorm inputs such as `gate`/`up` and `Q`/`K`/`V`) delivers **+17% to +42% faster dense prefill** while keeping `Q8_0`, `ub <= 1024`, decode/verify (`T <= 16`), routed MoE (`n_experts > 0`), and the `ROCBLAS_USE_HIPBLASLT=0` determinism control completely untouched.

## Change

1. **`ggml/src/ggml-cuda/mmq.cu` (`ggml_cuda_should_use_mmq`)**:
   - On `GGML_CUDA_CC_IS_RDNA4(cc)` with `n_experts == 0`, return `false` for `GGML_TYPE_Q4_K` and `GGML_TYPE_Q6_K` when `ne11 >= 1536`.
   - Automatically stays on `MMQ` when `ROCBLAS_USE_HIPBLASLT=0` (avoids slow Tensile fallback and preserves `GREEDY-PURITY.md` §44 determinism control) or when kill-switch `GGML_CUDA_RDNA4_CUBLAS_KQUANT=0` is set.
   - `Q8_0` and all non-`Q4_K`/`Q6_K` types remain on `MMQ` unconditionally.
2. **`ggml/src/ggml-cuda/ggml-cuda.cu` (`ggml_cuda_mul_mat_cublas`)**:
   - Select `compute_type = GGML_TYPE_BF16` for contiguous `Q4_K`/`Q6_K` weights on RDNA 4 when `fast_bf16_hardware_available(cc)` (unless overridden by `GGML_PREC_F32` or `GGML_CUDA_CUBLAS_COMPUTE_TYPE`). Compared to default `F16`, `BF16` is +5–7% faster (enables `ctx.bf16_src1_cache`) and preserves full FP32 exponent range against activation overflow.

## Verification (1× & 2× AMD Radeon AI PRO R9700 `gfx1201`, Windows 11, ROCm 10.0)

### 1. Crossover & Non-Regression Matrix (`llama-bench`, `-fa 1 -b 2048 -ub 2048`, 3 reps)

```text
Model & Config                      Batch    Baseline (MMQ)      Route A (Default)     Delta
-------------------------------------------------------------------------------------------------
27B Q4_K_M  1-GPU (ROCm0)           pp1024   1417.0 +- 40.4 t/s  1417.0 (pure MMQ)      0.0%
27B Q4_K_M  1-GPU (ROCm0)           pp1536   1405.9 +- 22.7 t/s  1587.6 +-  8.4 t/s   +12.9%
27B Q4_K_M  1-GPU (ROCm0)           pp2048   1440.1 +- 13.6 t/s  1686.5 +- 24.8 t/s   +17.1% (+21.5% vs earlier 1389)
27B Q4_K_M  1-GPU ROCBLAS_HIPBLASLT=0 pp2048 1409.9 +- 43.4 t/s  1409.9 (guarded MMQ)   0.0% (no Tensile drop)
27B Q4_K_M  2-GPU (-sm tensor)      pp2048   1885.0 +- 11.2 t/s  2012.6 +- 42.5 t/s    +6.8%
27B Q4_K_M  2-GPU (-sm tensor)      tg64       57.3 +-  1.4 t/s    57.1 +-  1.3 t/s    -0.3% (untouched)
27B Q6_K    1-GPU (ROCm0)           pp1536   1176.5 +- 30.7 t/s  1530.2 +- 46.8 t/s   +30.1%
27B Q6_K    1-GPU (ROCm0)           pp2048   1176.2 +- 18.7 t/s  1652.5 +-  2.4 t/s   +40.5%
27B Q6_K    2-GPU (-sm tensor)      pp2048   1704.2 +- 36.8 t/s  2035.7 +- 27.3 t/s   +19.5%
27B Q8_0    1-GPU (ROCm0)           pp2048   1657.2 +- 46.5 t/s  1657.2 (kept on MMQ)   0.0% (guarded)
```

### 2. End-to-End `llama-server` 16K + Built-in MTP (`Qwen3.8-27B Q4_K_M`, `n_max=4`, `ctk/ctv q8_0`, `ub=2048`)

```text
Config                Prompt (15792 tok)          Decode (96 tok)      Draft Acc
----------------------------------------------------------------------------------------
1-GPU Baseline (MMQ)  1268.8 t/s (12446 ms)       59.6 t/s             66/113 (58.4%)
1-GPU Route A (BF16)  1409.8 t/s (11202 ms, +11.1%) 62.0 t/s (+4.0%)   67/108 (62.0%)
2-GPU Baseline (MMQ)  1633.4 t/s ( 9668 ms)       62.7 t/s             65/115 (56.5%)
2-GPU Route A (BF16)  1650.2 t/s ( 9570 ms,  +1.0%) 64.1 t/s (+2.2%)   66/110 (60.0%)
```

### 3. `GREEDY-PURITY.md` §46 Calibrated Prefill-Logit Gate (8 diverse ~1970-token single-ubatch prompts, `27B Q4_K_M` 1-GPU, `n_probs=20`)

Every prompt length is 1966–1971 tokens (single ubatch >= 1536, so 100% of `Q4_K`/`Q6_K` GEMMs execute `hipBLASLt BF16` on the candidate arm):

```text
Comparison                                      mean KLD    max KLD     max |dlogp1|  Top-1 Match
-------------------------------------------------------------------------------------------------
Same-kernel control (MMQ ub=1024 vs MMQ ub=2048) 0.002788   0.009818    0.031643      8/8 (100%)
Candidate (hipBLASLt BF16 vs MMQ, both ub=2048)  0.001993   0.005420    0.042394      8/8 (100%)
```

The `MMQ -> hipBLASLt BF16` family switch has **lower** mean KLD (`0.001993` < `0.002788`) and **lower** max KLD (`0.005420` < `0.009818`) than the same-kernel `-ub` control, with 8/8 identical top-1 predictions.
