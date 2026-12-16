# wip/fix-mmb-q80-act-cache-and-subnormal-r542

Fixes `mmb.cu` Q8_0 / FP8 / I8 activation cache cross-stream aliasing, cross-stream premature `pool_stack_kill` UAF, and subnormal `d_inv` overflow (`F-05`).

## Summary

- **Base**: `v20-8e821c729-r545` (`da8fc43b9fca0b653f5689a42c7cd98a55f2e7d5`, delivery tree `263860adbb3ed340387c919573c44a448387682d`, fork tip `5c0a68813`)
- **Target fold block**: `patches/0006-rdna-boosts-block-0006-the-MoE-family-MMB-quantized.patch` (`block 0006`, `ggml/src/ggml-cuda/mmb.cu`)
- **Patch**: `0001-ggml-hip-fix-mmb-q80-act-cache-stream-key-and-subnormal-dinv.patch` (`1 file changed, 292 insertions(+), 124 deletions(-)`)
- **Patch SHA-256**: `e12882179ba0898c7ab1b4dfdd9c9ef72a672639d28e1dab6bb982588609eda2`
- **Root Causes Fixed (`ggml/src/ggml-cuda/mmb.cu`)**:
  1. **Per-stream activation cache isolation**: Keyed `g_mmb_fp8_act` by `(&ctx, ctx.curr_stream_no)` and zombie-marked (never cross-stream `pool_stack_kill`ed) overlapping entries on foreign branch streams, eliminating cross-stream GPU UAF and buffer aliasing across multi-stream graphs.
  2. **Overflow-safe span invalidation & fast-path atomic reset**: Added saturating dim0-stride-aware `mmb_tensor_span_bytes()` and prompt `g_mmb_fp8_act_nonempty` reset when empty.
  3. **Subnormal `d_inv` guard with bit-exact Stock MMQ parity**: Guarded `mmb_q80_quant_act_kernel` with `ok = (amax >= 127.0f * FLT_MIN); d_inv = ok ? (127.0f / amax) : 0.0f; d = ok ? (1.0f / d_inv) : 0.0f;`, preventing `+Inf`/`NaN` for all `0 < amax < 127 * FLT_MIN` while preserving bit-for-bit parity (`max_abs = 0.000e+00, rel_L2 = 0.000e+00`) with `quantize_mmq_q8_1` for all normal blocks.

## Verification (2x R9700 `gfx1201`, Windows ROCm 7.2)

- **Zero-conflict `r545` apply**: `git am --whitespace=error` applies cleanly on `v20-8e821c729-r545` (`0` conflicts, `0` fuzz; `mmb.cu` unchanged in `r542..r545`).
- **3-arch HIP compile (`mmb.cu`)**: `gfx1201`, `gfx1100`, `gfx1151` -> **all `RC=0`, `0` errors**.
- **Unit tests (`test-backend-ops -b ROCm0 -o MUL_MAT`)**: **3042/3042 PASS** (including all 10 adversarial outlier `+-70000` and subnormal `+-1e-38` cases).
- **Single-op `Q8_0` (`M=256, K=5120, T=256`, `ROCm0`) vs Stock MMQ**: **`max_abs = 0.000e+00, rel_L2 = 0.000e+00` (bit-exact)**.
- **2x R9700 `-sm tensor` 8-chunk KLD (`Qwen3.8-27B-Q8_0`, `kld-corpus-35b-in-domain.txt`, `-c 2048 -ub 512`, `ROCBLAS_USE_HIPBLASLT=0`)**:
  - `GGML_CUDA_MMB=1` vs `GGML_CUDA_MMB=0`: **`Mean KLD = 0.000000 ± 0.000000`**, `Max KLD = 0.000064`, `RMS Δp = 0.001%`, **`Same top-p = 100.000 ± 0.000%`**, `PPL = 2.5464` vs `2.5464`.
