# wip/rdna4-moe-kq-i8-exact-r542

Replaces RDNA4's lossy FP16 routed-MoE `MOE_KQ_F16` (`Q4_K`, `Q5_K`, `Q6_K`) prefill kernels with exact per-32 `Q8_1(d, s) x INT8-WMMA` (`AUDIT-r542.md` A4 / `F-06`, `TODO #474`), eliminating FP16 precision drift, `±Inf`/`NaN` overflow, and `Q6_K` scratch spills.

## Summary

- **Base**: `v20-8e821c729-r545` (`da8fc43b9fca0b653f5689a42c7cd98a55f2e7d5`, `rdna-pr-repo` `origin/main` `107926e9`)
- **Target fold block**: `patches/0006-rdna-boosts-block-0006-the-MoE-family-MMB-quantized.patch` (block `0006`, `ggml/src/ggml-cuda/mmq-moe-kq-f16.cu`)
- **Patch**: `0001-ggml-hip-rdna4-exact-i8-wmma-moe-kq-q4k-q5k-q6k.patch` (`1 file changed, 1,247 insertions(+), 145 deletions(-)`)
- **Patch SHA-256**: `3c95b451bb357b490a3b0cc5a6c81a8dff24f4fd5a74e709e09ff78ab9ed4135`
- **Design (`ggml/src/ggml-cuda/mmq-moe-kq-f16.cu`)**:
  - Replaces the default `GGML_CUDA_MOE_KQ_F16=1` routed-MoE path for `Q4_K`, `Q5_K`, and `Q6_K` (both standalone `MUL_MAT_ID` and fused `gate+up+SwiGLU`) with exact per-32 `Q8_1` activation quantization + RDNA4 `__builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12`, finite-guarded FP16 scale parity with Stock MMQ, and rolled `Q6_K` loops (**`0 B` scratch spill** across all 16 `mkqi_*` kernels, down from `244–360 B/lane`).
  - Subnormal-safe quantizer (`ok = (amax >= 127.0f * FLT_MIN); d_inv = ok ? (127.0f / amax) : 0.0f; d = ok ? (1.0f / d_inv) : 0.0f;`) matching `quantize_mmq_q8_1`.
  - Clamps all F32->F16 conversions in the opt-in legacy fallback (`GGML_CUDA_MOE_KQ_F16_LEGACY=1`) to `[-65504, 65504]`.

## Verification (`r545`, 2x R9700 `gfx1201`, Windows ROCm 7.2, `ROCBLAS_USE_HIPBLASLT=0`)

- **3-arch HIP compile (`mmq-moe-kq-f16.cu`)**: `gfx1201`, `gfx1100`, `gfx1151` -> **all `RC=0`, `0` errors**.
- **Unit tests (`test-backend-ops -b ROCm0`)**:
  - `MUL_MAT_ID` (`MOE_KQ_F16=1`, `MOE_KQ_F16=1 + GLU=0`, `MOE_KQ_F16=0`): **all 1,527/1,527 PASS**.
  - `MUL_MAT_FUSION` (`use_id=1`, `MOE_KQ_F16=1`): **1,333/1,333 PASS**.
- **Throughput (`Qwen4-35B-A3B-Q4_K_M`, `llama-bench -ngl 99 -sm tensor -b 2048 -ub 2048 -p 512,2048 -n 128 -r 3`, `GGML_CUDA_MMB=0`)**:

| Config | `pp512` (t/s) | `pp2048` (t/s) | `tg128` (t/s) | `pp2048` vs Stock MMQ |
|---|---:|---:|---:|---:|
| Stock MMQ (`MOE_KQ_F16=0`) | `2003.98 ± 61.35` | `3352.69 ± 60.63` | `112.99 ± 1.66` | baseline |
| **Track 3B v2 Exact INT8-WMMA (`MOE_KQ_F16=1`)** | **`2768.22 ± 33.22`** | **`4581.20 ± 34.00`** | **`133.02 ± 7.58`** | **`+36.6%` (`pp512 +38.1%`, `tg128 +17.7%`)** |
| Legacy F16 (`MOE_KQ_F16_LEGACY=1`) | `2808.74 ± 14.93` | `4657.55 ± 24.29` | `132.22 ± 9.11` | `+38.9%` (lossy F16) |

- **8-chunk TRUE Stock MMQ KLD (`Qwen4-35B-A3B-Q4_K_M`, `-c 2048 --chunks 8`, `kld-corpus-35b-in-domain.txt`, `GGML_CUDA_MMB=0`)**:

| Comparison | Mean PPL (Test / Base) | Mean KLD | Max KLD | RMS Δp | Same Top-P |
|---|---|---:|---:|---:|---:|
| **3B v2 vs Stock MMQ (`-ub 512`)** | `2.0005 / 1.9991` (`+0.0014`) | **`0.006560 ± 0.000263`** | `1.431890` | `2.742%` | **`97.226%`** |
| **3B v2 vs Stock MMQ (`-ub 2048`)** | `2.0018 / 2.0030` (`-0.0012`) | **`0.006601 ± 0.000222`** | `0.548017` | `2.755%` | **`97.556%`** |
| *Reference: Stock MMQ `-ub 2048` vs `-ub 512` self-floor* | `2.0034 / 1.9991` (`+0.0044`) | `0.006843 ± 0.000242` | `1.093045` | `2.807%` | `97.153%` |

Both `-ub 512` and `-ub 2048` sit strictly below Stock MMQ's own MoE+QSA top-k butterfly floor (`0.006843`) while delivering `+36.6%` to `+38.1%` prefill speedup over Stock MMQ and matching Legacy F16 within `1.6%` at full exact INT8-WMMA precision.
