# Precision Fix (Post-PR #501 / #515 RDNA4 Audit): Replace Default-On 7-Bit BF16 `mmb_dense_tmask` Path for `Q5_0` with Exact Per-32 INT8-WMMA

> **Context & note to maintainer:** While auditing our earlier RDNA4 dense/HC precision debt (**PR #492/#497/#501/#515**) against `r527`, we checked the remaining default-on 7-bit BF16 entries in RDNA4's `mmb_dense_tmask()` (`mmb.cu:4684`: `IQ3_S`, `Q4_1`, `Q5_0`). `Q4_1` is already superseded by open **PR #517** (11-bit FP16 WMMA); this narrow single-type fix addresses **`Q5_0`**, where stock `r527`'s default 7-bit BF16 `mmb_dense` path exceeds the prefill-logit KLD limits at `-ub 2048` on GDN models (`Mean KLD 0.016190`, `Max KLD 12.355474`, `Same top p 97.654%`, `+0.042` worse PPL vs stock MMQ).
>
> Apologies for rushing feature submissions earlier before doing this systematic precision audit; we are working through our own precision debt and closely related RDNA4 `mmb.cu` precision issues one small, clean slice at a time. Thank you very much for spending your personal time reviewing and maintaining this repository.

## Base & Patch Application

- Base release: `v19-8e821c729-r527` (upstream `origin/main` `4c391996`, canonical `llama.cpp` tree `11718c9d8415fb70fe3b5f7be407e942ecc3f523`)
- Patched `llama.cpp` tree: `c23f612671da6a80f18e930e377f93f302cc8f38`
- Verified with `git am --whitespace=error` on a clean `r527` worktree.
- Scope: `ggml/src/ggml-cuda/mmb.cu` (`+575 / -2`), `tests/test-backend-ops.cpp` (`+1`).

## Root Cause & Fix

1. **Root cause of `Q5_0` precision loss in stock `r527`**:
   - `block_q5_0` stores exact signed 5-bit integer weights (`[-16, +15]`) per 32-element block with one FP16 scale `d` and no min term (MMQ uses `MMQ_Q8_1_DS_LAYOUT_D4`, exact per-32 integer dot).
   - On RDNA4, `mmb_dense_tmask()` routes `Q5_0` by default to `mmb_dense_kernel` (191 TFLOPS 7-bit BF16 WMMA), rounding both weights and activations to 7-bit BF16. On `Qwen3.8-27B-Q5_0` at `-ub 2048`, this pushes `Mean KLD` to **`0.016190`** (> 3x the `0.005` limit), `Max KLD` to **`12.355474`**, `Same top p` to **`97.654%`** (< `98.0%`), and degrades PPL from `2.4852` to `2.5271`.
2. **Exact lossless fix**:
   - Add RDNA4 exact per-32 `Q8_1 x Q5_0` INT8-WMMA (`v_wmma_i32_16x16x16_iu8`, 383 TOPS) dense GEMM (`mmb_q50_exact_gemm_kernel<128,128>` and `<64,64>`) and fused gate+up+SwiGLU (`mmb_q50_exact_glu_kernel`), reusing PR #501's exact per-32 `mmb_q80_i8_activation` quantizer/cache.
   - Loads 2 `block_q5_0` blocks per `BK=64` step (44 B = 11 `uint32_t`, provably 4B-aligned for `K % 64 == 0`), unpacking 4 signed 5-bit values via 4 bitwise ops (`nib | (((~b) & 0x10101010u) * 0xFu)`), zero LUT, zero FP rounding.
   - Intercepts ahead of `mmb_dense_tmask` BF16 in `ggml_cuda_mmb_supported_mm`, keeping `ggml_cuda_mmb_reads_bf16_act() == false`.
   - Subordinate to `GGML_CUDA_MMB=0`, `GGML_CUDA_MMB_I8=1`, `GGML_CUDA_MMB_FP8=1`, and graph capture; null-safe 4B alignment guards on `src0->data`, `src1->data`, `dst->data`, `glu->data`.
   - Kill switches & census: `GGML_CUDA_MMB_Q50_I8` (default `1` on RDNA4; `=0` restores stock `r527` bit-for-bit), `GGML_CUDA_MMB_Q50_I8_MIN_T` (default `128`), `GGML_CUDA_MMB_Q50_I8_GLU` (default `1`), `MMB_Q50_CENSUS` logged under `GGML_CUDA_MMB_LOG=1` (silent otherwise / when disabled / non-RDNA4).

## Verification (Windows 11, Radeon AI PRO R9700 `gfx1201`, ROCm 10.0)

### 1. Build (3 architectures, 0 errors)
- `gfx1201`: compiled `mmb.cu` + linked `ggml-hip.dll`, rebuilt `test-backend-ops.exe`.
- `gfx1151` and `gfx1100`: cross-compiled `mmb.cu` cleanly (`rc=0, errs=0`, compile-tested only; no `gfx1151`/`gfx1100` hardware on hand).

### 2. Op Correctness (`test-backend-ops`, `ROCm0`)
- `MUL_MAT type_a=q5_0` (default): **63/63 PASS**
- `MUL_MAT type_a=q5_0` (`GGML_CUDA_MMB_Q50_I8_MIN_T=16`, `dense_64=5`): **63/63 PASS**
- `MUL_MAT_FUSION type=q5_0` (new SwiGLU case `m=150, n=320, k=256`, `glu_pairs=1`): **1/1 PASS**
- `MUL_MAT type_a=q8_0` regression: **127/127 PASS**

### 3. KLD Verification (`Qwen3.8-27B` requantized to `Q5_0`, 18.08 GiB, 1x R9700, 8 chunks, `prompts/kld-corpus-35b-in-domain.txt`)
Oracle = pure stock MMQ (`GGML_CUDA_MMB=0`):

| Config | Arm | Mean PPL | Mean KLD | Max KLD | 99.9% KLD | Same top p |
|---|---|---:|---:|---:|---:|---:|
| `ub=512, HLT=0` | Pure MMQ oracle (`MMB=0`) | 2.681637 | — | — | — | — |
| `ub=512, HLT=0` | Stock `r527` default (`BF16 mmb_dense`) | 2.684568 | `0.000569 ± 0.000053` | `0.096740` | `0.010584` | `99.216 ± 0.195%` |
| `ub=512, HLT=0` | **This fix (`GGML_CUDA_MMB_Q50_I8=1`)** | **2.681637** | **`0.000000 ± 0.000000`** | **`0.000056`** | **`0.000051`** | **`100.000 ± 0.000%`** |
| `ub=2048, HLT=0` | Pure MMQ oracle (`MMB=0`) | 2.485223 | — | — | — | — |
| `ub=2048, HLT=0` | Stock `r527` default (`BF16 mmb_dense`) | 2.527067 | `0.016190 ± 0.002089` | **`12.355474`** | `1.110580` | **`97.654 ± 0.167%`** |
| `ub=2048, HLT=0` | **This fix (`GGML_CUDA_MMB_Q50_I8=1`)** | **2.485223** | **`-0.000000 ± 0.000000`** | **`0.000062`** | **`0.000052`** | **`100.000 ± 0.000%`** |
| `ub=2048, HLT=1` | Stock `r527` default (`BF16 mmb_dense`) | 2.527067 | `0.016190 ± 0.002089` | **`12.355474`** | `1.110580` | **`97.654 ± 0.167%`** |
| `ub=2048, HLT=1` | **This fix (`GGML_CUDA_MMB_Q50_I8=1`)** | **2.485223** | **`-0.000000 ± 0.000000`** | **`0.000062`** | **`0.000052`** | **`100.000 ± 0.000%`** |

`MMB_Q50_CENSUS` at `ub=2048`: `gemms=3968 dense_128=2176 dense_64=768 glu_pairs=512 fallback=0`.

### 4. Interleaved 3-Way Prefill Speed (`Qwen3.8-27B-Q5_0`, 1x R9700, 2x2 interleaved)

| Test | `-ub` | Pure MMQ (`MMB=0`) | Stock `r527` BF16 (`Q50_I8=0`) | **This fix (`Q50_I8=1`)** | vs `r527` BF16 | vs MMQ |
|---|---:|---:|---:|---:|---:|---:|
| `pp512` | `512` | `1290.49 t/s` | `1239.29 t/s` | **`1720.61 t/s`** | **+38.84%** | **+33.33%** |
| `pp2048` | `512` | `1293.73 t/s` | `1233.31 t/s` | **`1710.68 t/s`** | **+38.71%** | **+32.23%** |
| `pp2048` | `2048` | `1329.47 t/s` | `1348.83 t/s` | **`1740.71 t/s`** | **+29.05%** | **+30.93%** |
| `pp4096` | `2048` | `1305.70 t/s` | `1327.73 t/s` | **`1707.07 t/s`** | **+28.57%** | **+30.74%** |
