# Pointer-Alignment Hardening for Previously Folded RDNA4 MoE & MMB Paths (`r527`)

- **Base**: `v19-8e821c729-r527` (`4c391996`, canonical `llama.cpp` tree `11718c9d8415fb70fe3b5f7be407e942ecc3f523`)
- **Patched tree** (`git am --whitespace=error` verified): `0cf55bed0c0963cc10b7a325461e17dcff27666e`
- **Patch**: `0001-ggml-hip-add-pointer-alignment-guards-to-rdna4-moe-and-mmb.patch` (LF-only, `9,217` bytes, `160` lines, SHA-256 `f1b3273152d303a791f57e5659d3bfcd0ae46b1e3c9be19dd1b7c402504bac00`)
- **Files**: `ggml/src/ggml-cuda/mmq-moe-kq-f16.cu`, `ggml/src/ggml-cuda/mmb.cu` (`+58 / -7`)
- **Target block**: `0006`

## Audit Context & Findings

Following the precision review on PR #515, I audited all of my previously folded RDNA4 compute patches in `r527` (`#457/#458`, `#476`, `#486`, `#488/#492`, `#493`, `#495`, `#497`, `#499`, `#501`, `#514`, `#519`) for silent numerical regressions or missing alignment guards:

- **Numerical audit**: No silent default-on precision defects were found in the already-folded patches (`#499` exact per-32 INT8 MoE and `#501` exact per-32 INT8 Q8_0 dense are `0.000000` KLD; `#486` `MOE_KQ_F16` and `#493` `q8ce` improved PPL/KLD; `#476` `KLD 0.001993` is below same-kernel ubatch variance and will be superseded on `Q4_K`/`Q6_K` once `#517` lands; `#488/#492`, `#495`, `#497` are opt-in default-off).
- **Two missing pointer-alignment guards** were found when comparing earlier folds (`#486/#488/#492/#495/#497/#499`) against the stricter alignment-check contract introduced in `#501` and `#517`:

1. **`ggml/src/ggml-cuda/mmq-moe-kq-f16.cu` (PR #486 / #495 / #499 — default-on)**:
   - **Root cause**: `mkqf_glu_shape_ok()` and `mkqf_mul_mat_id()` verified `src1->nb[1] % 16 == 0` and `src1->nb[2] % 16 == 0`, but did not verify that `src1->data` itself is 16-byte aligned (both `mkqi_quantize_q8_1_*` and `mkqf_f32_to_f16_*` load `src1->data` via `const float4 *`). Likewise, weight base pointers and row/expert strides were not checked against `16 B` (`Q4_K`/`Q5_K`, `const int4 *`) or `2 B` (`Q6_K`/IQ/`Q2_0`, `__builtin_assume_aligned(b, 2)`), nor `dst->data` against `4 B`.
   - **Fix**: Added `mkqf_walign()` and `mkqf_weight_aligned()`, checking `src1->data` (16 B), weight base/strides (16 B for `Q4_K`/`Q5_K`, 2 B otherwise), and `dst->data` (4 B) in both `mkqf_glu_shape_ok()` (null-safe when called prior to allocation) and `mkqf_mul_mat_id()` (requiring live non-null pointers at launch).

2. **`ggml/src/ggml-cuda/mmb.cu` (PR #488 / #492 `mmb_fp8`, PR #497 `mmb_i8`, PR #501 `mmb_q80_i8`)**:
   - **Root cause**: `mmb_fp8_supported_mm()` did not check `src0->data` against the kernel's vector load widths (`16 B` `uint4` for `Q4_K`/`Q5_K`, `4 B` `uint32_t` for `IQ4_XS`/`Q8_0`/`IQ4_NL`, `2 B` `uint16_t` for `Q6_K`) or `src1`/`dst` against `4 B`. `mmb_i8_supported_mm()` did not check `src0->data` (`8 B` `uint2` for `Q4_K`/`Q5_K`/`IQ4_XS`, `2 B` `uint16_t` for `Q6_K`/`Q8_0`/`IQ4_NL`), `src1->data` (`16 B` `const float4 *` in `mmb_i8_fwht_act_kernel`), or `dst->data` (`4 B`). `mmb_q80_i8_supported_mm()` checked `src0->data` (`4 B`) without a null guard and omitted `src1`/`dst` `4 B` checks.
   - **Fix**: Added `mmb_fp8_walign()` and `mmb_i8_walign()` plus null-safe `uintptr_t` alignment checks across `mmb_fp8_supported_mm()`, `mmb_i8_supported_mm()`, and `mmb_q80_i8_supported_mm()`.

## Behavior Impact & Scope

- **Zero arithmetic or performance change** on normal GGUF model weights and pool-allocated activations (all GGUF tensors are 32-byte aligned and pool allocations are 256-byte aligned). The guards prevent undefined misaligned vector loads on non-standard views/offsets by cleanly falling back to MMQ.

## Verification

- **3-arch single-TU compile** (`mmq-moe-kq-f16.cu` and `mmb.cu`): `gfx1201`, `gfx1151`, `gfx1100` all `rc=0`, `0 errors`.
- **`test-backend-ops` (`ROCm0`, Windows 11 WDDM, R9700 `gfx1201`, ROCm 10.0)**:
  - `MUL_MAT_ID` (default `MOE_KQ_F16` + `MOE_KQ_I8_IQ`): **1527/1527 PASS**
  - `MUL_MAT_ID` (`GGML_CUDA_MOE_KQ_F16_IQ=1`): **1527/1527 PASS**
  - `MUL_MAT` `Q8_0` (`GGML_CUDA_MMB_LOG=1`, default `Q80_I8`): **125/125 PASS**, `MMB_Q80_CENSUS ... gemms=3 dense=3`
  - `MUL_MAT` `Q4_K` (`GGML_CUDA_MMB_I8=1 GGML_CUDA_MMB_LOG=1`): **154/154 PASS**, `MMB_I8_CENSUS ... gemms=1 dense=1(q4k=1)`
  - `MUL_MAT` `Q4_K` (`GGML_CUDA_MMB_FP8=1 GGML_CUDA_MMB_LOG=1`): `MMB_FP8_CENSUS ... gemms=1 dense=1(q4k=1)` (153/154; expected FP8 NMSE `0.001336 > 0.0005` on `128x256x4096`)
- **Real-model smoke (`2x R9700 -sm tensor`, `Qwen4-35B-A3B Q4_K_M`, 502-token prompt, `-lv 4`)**:
  - Default (`MMB_Q80_CENSUS`), `MMB_FP8=1` (`MMB_FP8_CENSUS`), and `MMB_I8=1` (`MMB_I8_CENSUS`) all report `gemms=299 dense=221 glu_pairs=39 fallback=0` (zero false refusals on aligned model tensors).
- **Hardware boundary**: Runtime tested on Windows 11 + `gfx1201` only (`gfx1151`/`gfx1100` compile-checked only).
