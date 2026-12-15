# Precision Fix for PR #492 & PR #497 (and default-on `mmb_tall_shape` BF16 drift): Exact per-32 `Q8_1 x IQ4_NL` INT8-WMMA Dense GEMM & Fused SwiGLU on RDNA4

> **Target PRs & note to maintainer:** This precision fix resolves the last unfixed quant type (**`IQ4_NL`**) left behind from our own earlier lossy dense PRs (**#492** opt-in 3-bit FP8 and **#497** opt-in 1x256 FWHT-256) — complementing merged **PR #501** (`Q8_0` exact per-32 INT8) and open **PR #517** (`Q4_K`/`Q5_K`/`Q6_K`/`IQ4_XS`/`Q4_1`/`Q5_1` 11-bit FP16, which explicitly excluded `IQ4_NL` because FP16 degraded `IQ4_NL` NMSE). While validating at `-ub 2048`, this fix also uncovered and resolved a default-on RDNA4 precision regression where `mmb_tall_shape` routed `IQ4_NL` GDN recurrent gate projections (`ssm_alpha`/`ssm_beta`, `M=48, K=5120, T=2048`) through 7-bit BF16 WMMA (`Mean KLD 0.016157`, `Max KLD 19.050781` vs stock MMQ).
>
> Apologies for rushing feature work earlier and leaving precision debt behind; we are stepping back to clean up our legacy PRs one narrow, self-contained slice at a time. Thank you very much for spending your personal time reviewing and maintaining this repository.

## Base & Patch Application

- Base release: `v19-8e821c729-r527` (upstream `origin/main` `4c391996`, canonical `llama.cpp` tree `11718c9d8415fb70fe3b5f7be407e942ecc3f523`)
- Patched `llama.cpp` tree: `c7eb998ea376c2818a4fea421c880517b2d9d2fd`
- Verified with `git am --whitespace=error` on a clean `r527` worktree.
- Scope: `ggml/src/ggml-cuda/mmb.cu` (`+584 / -2`), `tests/test-backend-ops.cpp` (`+1`).

## Root Cause & Fix

1. **Why PR #492 (`MMB_FP8=1`) and PR #497 (`MMB_I8=1`) were lossy on `IQ4_NL`**:
   - `block_iq4_nl` stores exact per-32 signed 8-bit integer LUT values (`kvalues_iq4nl[16] = {-127..113}`) with one FP16 scale `d` and no min term.
   - Re-quantizing weights + activations to 3-bit FP8 (#492) or 1x256-block FWHT-256 (#497) introduced `Mean KLD 0.009531 / Max KLD 0.437090 / Same top p 95.637%` (#492) and `Mean KLD 0.001539 / Max KLD 0.131059 / Same top p 98.186%` (#497) on `Qwen3.8-27B-IQ4_NL`.
2. **Default-on `mmb_tall_shape` BF16 regression on `r527` at `T >= 2048`**:
   - On `r527`, `mmb_tall_shape` (`M <= 384, K >= 4096, T >= 2048`) matched `IQ4_NL` GDN gate projections (`blk.*.ssm_alpha.weight`, `blk.*.ssm_beta.weight`, `M=48, K=5120`) and ran them through 7-bit BF16 `mmb_dense_kernel<384, 64>`. Truncating recurrent decay gates to 7-bit BF16 across 2048 steps produced `Mean KLD 0.016157`, `Max KLD 19.050781`, `99.9% KLD 1.199589`, `Same top p 98.008%` vs stock MMQ (`GGML_CUDA_MMB=0`) on both `HLT=0` and `HLT=1`.
3. **Exact lossless fix**:
   - Add RDNA4 exact per-32 `Q8_1 x IQ4_NL` INT8-WMMA (`v_wmma_i32_16x16x16_iu8`) dense GEMM (`mmb_iq4nl_exact_gemm_kernel<128,128>` and `<64,64>` for narrow/tall-M saturation) and fused gate+up+SwiGLU (`mmb_iq4nl_exact_glu_kernel`), reusing PR #501's exact per-32 `mmb_q80_i8_activation` quantizer/cache and 3x `v_perm_b32` register LUT unpacking (`kvalues_iq4nl`).
   - Intercepts ahead of `mmb_tall_shape` in `ggml_cuda_mmb_supported_mm`, keeping `ggml_cuda_mmb_reads_bf16_act() == false`.
   - Subordinate to `GGML_CUDA_MMB=0`, `GGML_CUDA_MMB_I8=1`, `GGML_CUDA_MMB_FP8=1`, and graph capture.
   - Kill switches & census: `GGML_CUDA_MMB_IQ4NL_I8` (default `1` on RDNA4; `=0` restores stock `r527` bit-for-bit), `GGML_CUDA_MMB_IQ4NL_I8_MIN_T` (default `128`), `GGML_CUDA_MMB_IQ4NL_I8_GLU` (default `1`), `MMB_IQ4NL_CENSUS` logged under `GGML_CUDA_MMB_LOG=1` (silent otherwise / when disabled / non-RDNA4).
   - Null-safe 4B pointer-alignment guards on `src0->data`, `src1->data`, `dst->data`, and `glu->data`.

## Verification (Windows 11, 2x Radeon AI PRO R9700 `gfx1201`, ROCm 10.0)

### 1. Build (3 architectures, 0 errors)
- `gfx1201`: compiled `mmb.cu` + linked `ggml-hip.dll`, rebuilt `test-backend-ops.exe`.
- `gfx1151` and `gfx1100`: cross-compiled `mmb.cu` cleanly (`rc=0, errs=0`, compile-tested only; no `gfx1151`/`gfx1100` hardware on hand).

### 2. Op Correctness (`test-backend-ops`, `ROCm0`)
- `MUL_MAT type_a=iq4_nl` (default): **93/93 PASS**
- `MUL_MAT type_a=iq4_nl` (`GGML_CUDA_MMB_IQ4NL_I8_MIN_T=16`, `dense_128=2, dense_64=7`): **93/93 PASS**
- `MUL_MAT_FUSION type=iq4_nl` (new SwiGLU case `m=150, n=320, k=256`, `glu_pairs=1`): **1/1 PASS**
- `MUL_MAT type_a=q8_0` regression: **127/127 PASS**

### 3. KLD Verification (`prompts/kld-corpus-35b-in-domain.txt`)

**A. `Qwen3.8-27B` requantized to `IQ4_NL` (15.01 GiB, 1x R9700, 8 chunks, `-c 512 -ub 512`, `HLT=0`):**
Baseline = stock `r527` MMQ (`GGML_CUDA_MMB_IQ4NL_I8=0`, `PPL = 2.695888`):

| Arm | Mean PPL | Mean KLD | Max KLD | 99.9% KLD | Same top p |
|---|---:|---:|---:|---:|---:|
| Old PR #492 (`GGML_CUDA_MMB_FP8=1`) | 2.706693 | `0.009531 ± 0.000594` | `0.437090` | `0.407894` | `95.637 ± 0.452%` |
| Old PR #497 (`GGML_CUDA_MMB_I8=1`) | 2.697225 | `0.001539 ± 0.000115` | `0.131059` | `0.082991` | `98.186 ± 0.296%` |
| **This fix (`GGML_CUDA_MMB_IQ4NL_I8=1`)** | **2.695889** | **`-0.000000 ± 0.000000`** | **`0.000055`** | **`0.000054`** | **`100.000 ± 0.000%`** |

*(At `HLT=1`, `-ub 512`, this fix vs stock `r527` MMQ is identical: `Max KLD 0.000055`, `Same top p 100.000 ± 0.000%`.)*

**B. `Qwen3.8-27B-IQ4_NL` at `-c 2048 -ub 2048` (1x R9700, 8 chunks) vs Pure Stock MMQ Oracle (`GGML_CUDA_MMB=0`, `PPL = 2.510887`):**

| Arm | HLT | Mean PPL | Mean KLD | Max KLD | 99.9% KLD | Same top p |
|---|---|---:|---:|---:|---:|---:|
| Stock `r527` default (`TALL=1`, BF16 on `ssm_alpha`/`ssm_beta`) | `HLT=0` | 2.508114 | `0.016157 ± 0.002650` | **`19.050781`** | `1.199589` | `98.008 ± 0.154%` |
| Stock `r527` default (`TALL=1`, BF16 on `ssm_alpha`/`ssm_beta`) | `HLT=1` | 2.508114 | `0.016157 ± 0.002650` | **`19.050781`** | `1.199589` | `98.008 ± 0.154%` |
| Stock `r527` with `GGML_CUDA_MMB_TALL=0` | `HLT=0` | 2.510887 | `0.000000 ± 0.000000` | `0.000059` | `0.000053` | `100.000 ± 0.000%` |
| **This fix (`GGML_CUDA_MMB_IQ4NL_I8=1`)** | **`HLT=0`** | **2.510887** | **`0.000000 ± 0.000000`** | **`0.000059`** | **`0.000053`** | **`100.000 ± 0.000%`** |
| **This fix (`GGML_CUDA_MMB_IQ4NL_I8=1`)** | **`HLT=1`** | **2.510887** | **`0.000000 ± 0.000000`** | **`0.000059`** | **`0.000053`** | **`100.000 ± 0.000%`** |

**C. Real production model `Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S` (176.94 B, 48 dense `IQ4_NL` layers, 2x R9700 `-sm tensor -ts 1/1`, 2 chunks, `-c 512 -ub 512`, `HLT=0`):**
- Base (`GGML_CUDA_MMB_IQ4NL_I8=0`): `PPL = 2.5325`
- **This fix (`GGML_CUDA_MMB_IQ4NL_I8=1`)**: `Mean PPL = 2.532548`, **`Mean KLD = -0.000001 ± 0.000001`**, `Max KLD = 0.000060`, `99.9% KLD = 0.000058`, **`Same top p = 100.000 ± 0.000%`**; `MMB_IQ4NL_CENSUS`: `dev0 gemms=94 (dense_128=94, fallback=0)`, `dev1 gemms=94 (dense_128=94, fallback=0)`.

### 4. Interleaved Prefill Speed (`Qwen3.8-27B-IQ4_NL`, 1x R9700, 3x2 interleaved A/B)
(`MMB_IQ4NL_CENSUS` at `pp2048`: `gemms=3368, dense_128=1464, dense_64=896, glu_pairs=504, fallback=0`):

| Test | `-ub` | OFF (stock `r527`) | ON (`IQ4NL_I8=1`) | Delta |
|---|---:|---:|---:|---:|
| `pp512` | `512` | `1596.50 t/s` | `1750.98 t/s` | **+9.68%** |
| `pp2048` | `512` | `1589.10 t/s` | `1743.52 t/s` | **+9.72%** |
| `pp2048` | `2048` | `1585.88 t/s` | `1762.80 t/s` | **+11.16%** |
| `pp4096` | `2048` | `1556.71 t/s` | `1727.74 t/s` | **+10.99%** |
