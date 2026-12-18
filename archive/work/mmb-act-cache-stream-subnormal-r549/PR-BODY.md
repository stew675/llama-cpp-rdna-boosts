Focused single-file bugfix (`ggml/src/ggml-cuda/mmb.cu`, target fold block `0006`, based on `v20-8e821c729-r545` tree `263860ad...`) fixing two correctness/safety hazards in the `mmb` activation cache and `Q8_0` activation quantizer:

### Fixes
1. **Per-stream activation cache isolation & safe cross-stream invalidation (`g_mmb_fp8_act`)**:
   - Keys `g_mmb_fp8_act` by `(ctx, ctx.curr_stream_no)` so concurrent branch streams (`two-lane-prefill` / multi-stream) cannot read half-written or evicted activations from another stream.
   - Adds saturating byte-range overlap invalidation across all MMB write sites and buffer/range invalidations, using **zombie-mark only** (`root=nullptr; data=nullptr`) on other streams (`skv.first != stream_no`) so in-flight buffers on another branch stream are never prematurely returned to the shared LIFO `ctx.pool()` (preventing cross-stream GPU UAF), while the owning stream reclaims/frees zombie entries cleanly.
   - Restricts `mmb_fp8_act_root()` to view/no-op ops (`ggml_cuda_is_view_or_noop`) so in-place compute ops cannot falsely hit a stale cached input activation.
2. **Subnormal `amax` `d_inv` overflow guard with bit-exact `quantize_mmq_q8_1` ULP parity (`mmb_q80_quant_act_kernel`)**:
   - Replaces raw `amax > 0.0f ? 127.0f / amax : 0.0f` (which overflows to `+Inf` -> `NaN` for subnormal `amax < 3.7e-37f`) with `const bool ok = (amax >= 127.0f * FLT_MIN); const float d_inv = ok ? (127.0f / amax) : 0.0f; const float d = ok ? (1.0f / d_inv) : 0.0f;` — guaranteed finite across all IEEE-754 floats while matching Stock MMQ's `quantize_mmq_q8_1` bit-for-bit.

### Verification (2x R9700 `gfx1201`, ROCm 7.2, `ROCBLAS_USE_HIPBLASLT=0`)
- Single-op `Q8_0` probe (`M=256, K=5120, T=256`, `ROCm0`): `max_abs = 0.000e+00`, `rel_L2 = 0.000e+00` vs Stock MMQ.
- True Stock MMQ 8-chunk KLD (`Qwen3.8-27B-Q8_0`, `-sm tensor -c 2048 -ub 512`, `kld-corpus-35b-in-domain.txt`): `MMB=1` vs `MMB=0` -> **Mean KLD `0.000000 +/- 0.000000`, Max KLD `0.000064`, RMS delta-p `0.001%`, Same Top-P `100.000 +/- 0.000%`**, Mean PPL `2.5464 / 2.5464`.
- `test-backend-ops -b ROCm0 -o MUL_MAT`: **3042/3042 PASS**; 3-arch HIP compile (`gfx1201`/`gfx1100`/`gfx1151`): `RC=0`, `0` errors.
- Static gates clean (`git am --whitespace=error` on `r545-official`, `git diff --check`, pure LF, `check-windows-paths.sh`, `check-macro-brace-init.py`, patch SHA-256 `e12882179ba0898c7ab1b4dfdd9c9ef72a672639d28e1dab6bb982588609eda2`).
