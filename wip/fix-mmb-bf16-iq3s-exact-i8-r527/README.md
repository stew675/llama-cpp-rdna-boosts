# Precision Fix (Post-PR #495 / #499 / #501 RDNA4 Audit): Replace Default-On 7-Bit BF16 `mmb_dense_tmask` Path for `IQ3_S` with Exact Per-32 INT8-WMMA

> **Context & note to maintainer:** This is the final single-type slice of our post-**PR #495/#499/#501/#515** RDNA4 `mmb.cu` precision audit, closing the last remaining default-on 7-bit BF16 quantized dense path in RDNA4's `mmb_dense_tmask()` (`mmb.cu:4684`: `Q4_1` is covered by open **PR #517**, `Q5_0` by **PR #529**, `IQ4_NL` `mmb_tall_shape` by **PR #528**, and **`IQ3_S`** by this PR — matching the exact per-32 INT8-WMMA standard already landed for `IQ3_S` routed MoE in **PR #499** and `Q8_0` dense in **PR #501**).
>
> Apologies for rushing feature submissions earlier before conducting this precision audit; we are cleaning up our legacy precision debt and related RDNA4 `mmb.cu` precision defects in small, self-contained slices. Thank you very much for spending your personal time reviewing and maintaining this repository.

## Base & Patch Application

- Base release: `v19-8e821c729-r527` (upstream `origin/main` `4c391996`, canonical `llama.cpp` tree `11718c9d8415fb70fe3b5f7be407e942ecc3f523`)
- Patched `llama.cpp` tree: `746b4e3836be22dd807784859b5fb593cb12f1a8`
- Verified with `git am --whitespace=error` on a clean `r527` worktree.
- Scope: `ggml/src/ggml-cuda/mmb.cu` (`+548 / -2`), `tests/test-backend-ops.cpp` (`+1`).

## Root Cause & Fix

1. **Root cause of `IQ3_S` precision loss in stock `r527`**:
   - `block_iq3_s` (110 B per 256 elements = 8 x 32-element sub-blocks) stores exact integer grid magnitudes (`iq3s_grid[512]` odd integers in `[1..15]`) + per-element sign bits + exact per-32 scales `d * (1 + 2 * ls)`, with no min term (`MMQ_Q8_1_DS_LAYOUT_D4`).
   - On RDNA4, `mmb_dense_tmask()` routes dense `IQ3_S` by default through `mmb_dense_kernel` (191 TFLOPS 7-bit BF16 WMMA), rounding both dequantized weights and activations to 7-bit BF16. On `Qwen3.8-27B-IQ3_S` at `-ub 2048`, stock `r527` reads **`Mean KLD = 0.031992` (6.4x over the `0.005` limit)**, **`Max KLD = 17.405935`**, **`99.9% KLD = 2.780011`**, **`Same top p = 96.579%`** (< `98.0%`) at `HLT=0` (`0.025648 / 7.3688 / 97.483%` at `HLT=1`), and is also 14-20% slower than stock MMQ on `27B-IQ3_S`.
2. **Exact lossless fix**:
   - Add RDNA4 exact per-32 `Q8_1 x IQ3_S` INT8-WMMA (`v_wmma_i32_16x16x16_iu8`, 383 TOPS) dense GEMM (`mmb_iq3s_exact_gemm_kernel<128,128>` and `<64,64>`) and fused gate+up+SwiGLU (`mmb_iq3s_exact_glu_kernel`), reusing PR #501's exact per-32 `mmb_q80_i8_activation` quantizer/cache.
   - Stages `iq3s_grid[512]` (2 KiB) once per workgroup into LDS, loads each 64-element quarter directly from 2B-aligned `block_iq3_s` fields, and applies branchless exact two's-complement signs (`(grid ^ (lsb * 0xFFu)) + lsb`) into `int8` fragments with zero FP rounding.
   - Intercepts ahead of `mmb_dense_tmask` BF16 in `ggml_cuda_mmb_supported_mm`, keeping `ggml_cuda_mmb_reads_bf16_act() == false`.
   - Subordinate to `GGML_CUDA_MMB=0`, `GGML_CUDA_MMB_I8=1`, `GGML_CUDA_MMB_FP8=1`, and graph capture; null-safe pointer-alignment guards (2B on `src0->data`, 4B on `src1->data`, `dst->data`, `glu->data`).
   - Kill switches & census: `GGML_CUDA_MMB_IQ3S_I8` (default `1` on RDNA4; `=0` restores stock `r527` bit-for-bit), `GGML_CUDA_MMB_IQ3S_I8_MIN_T` (default `128`), `GGML_CUDA_MMB_IQ3S_I8_GLU` (default `1`), `MMB_IQ3S_CENSUS` logged under `GGML_CUDA_MMB_LOG=1` (silent otherwise / when disabled / non-RDNA4).

## Verification (Windows 11, Radeon AI PRO R9700 `gfx1201`, ROCm 10.0)

### 1. Build (3 architectures, 0 errors)
- `gfx1201`: compiled `mmb.cu` + linked `ggml-hip.dll`, rebuilt `test-backend-ops.exe`.
- `gfx1151` and `gfx1100`: cross-compiled `mmb.cu` cleanly (`rc=0, errs=0`, compile-tested only; no `gfx1151`/`gfx1100` hardware on hand).

### 2. Op Correctness (`test-backend-ops`, `ROCm0`)
- `MUL_MAT type_a=iq3_s` (default): **56/56 PASS**
- `MUL_MAT type_a=iq3_s` (`GGML_CUDA_MMB_IQ3S_I8_MIN_T=16`, `dense_64=6`): **56/56 PASS**
- `MUL_MAT_FUSION type=iq3_s` (new SwiGLU case `m=150, n=320, k=256`, `glu_pairs=1`): **1/1 PASS**
- `MUL_MAT type_a=q8_0` regression: **127/127 PASS**

### 3. KLD Verification (`Qwen3.8-27B` requantized to `IQ3_S`, 12 GiB, 1x R9700, 8 chunks, `prompts/kld-corpus-35b-in-domain.txt`)
Oracle = pure stock MMQ (`GGML_CUDA_MMB=0`):

| Config | Arm | Mean PPL | Mean KLD | Max KLD | 99.9% KLD | Same top p |
|---|---|---:|---:|---:|---:|---:|
| `ub=512, HLT=0` | Pure MMQ oracle (`MMB=0`) | 3.089494 | — | — | — | — |
| `ub=512, HLT=0` | Stock `r527` default (`BF16 mmb_dense`) | 3.088889 | `0.001179 ± 0.000127` | `0.223929` | `0.048859` | `99.069 ± 0.213%` |
| `ub=512, HLT=0` | **This fix (`GGML_CUDA_MMB_IQ3S_I8=1`)** | **3.089494** | **`-0.000000 ± 0.000000`** | **`0.000043`** | **`0.000042`** | **`100.000 ± 0.000%`** |
| `ub=2048, HLT=0` | Pure MMQ oracle (`MMB=0`) | 3.124991 | — | — | — | — |
| `ub=2048, HLT=0` | Stock `r527` default (`BF16 mmb_dense`) | 3.148244 | **`0.031992 ± 0.003912`** | **`17.405935`** | **`2.780011`** | **`96.579 ± 0.201%`** |
| `ub=2048, HLT=0` | **This fix (`GGML_CUDA_MMB_IQ3S_I8=1`)** | **3.124991** | **`-0.000000 ± 0.000000`** | **`0.000071`** | **`0.000053`** | **`99.988 ± 0.012%`** |
| `ub=2048, HLT=1` | Stock `r527` default (`BF16 mmb_dense`) | 3.141799 | **`0.025648 ± 0.002270`** | **`7.368840`** | **`3.412998`** | **`97.483 ± 0.173%`** |
| `ub=2048, HLT=1` | **This fix (`GGML_CUDA_MMB_IQ3S_I8=1`)** | **3.143527** | **`0.000000 ± 0.000000`** | **`0.000059`** | **`0.000052`** | **`100.000 ± 0.000%`** |

`MMB_IQ3S_CENSUS` at `ub=2048`: `gemms=3456 dense_128=1664 dense_64=768 glu_pairs=512 fallback=0`.

### 4. Interleaved 3-Way Prefill Speed (`Qwen3.8-27B-IQ3_S`, 1x R9700, 2x2 interleaved)

| Test | `-ub` | Pure MMQ (`MMB=0`) | Stock `r527` BF16 (`IQ3S_I8=0`) | **This fix (`IQ3S_I8=1`)** | vs `r527` BF16 | vs MMQ |
|---|---:|---:|---:|---:|---:|---:|
| `pp512` | `512` | `1511.97 t/s` | `1206.94 t/s` | **`1594.93 t/s`** | **+32.15%** | **+5.49%** |
| `pp2048` | `512` | `1503.71 t/s` | `1200.17 t/s` | **`1585.22 t/s`** | **+32.08%** | **+5.42%** |
| `pp2048` | `2048` | `1537.32 t/s` | `1326.05 t/s` | **`1649.89 t/s`** | **+24.42%** | **+7.32%** |
| `pp4096` | `2048` | `1510.36 t/s` | `1306.84 t/s` | **`1619.99 t/s`** | **+23.96%** | **+7.26%** |
