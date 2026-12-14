# wip/rdna4-q80-exact-i8-dense-r511

Follow-up to PR #497's open question: *"whether an int8-WMMA prefill tile with per-32 rescales and no rotation at all (exact arithmetic, so a reduction-order question rather than a precision one) beats VALU MMQ on `Q8_0` dense prefill."*

## Summary

- **Base**: `v19-8e821c729-r511` canonical llama.cpp tree `bc285e2d67233afcdd3dad5cf93fc2f88c1775d2` (single file: `ggml/src/ggml-cuda/mmb.cu`, Block `0006` only; resulting tree `d01cff3bdd10ba2af1665794baa00eab7ef88aa2`).
- **Patch SHA256**: `397db88bc384fe613b145bd5e208fcd91641bdf6037bdb4ccf7be37e1cb77e6b` (LF-only, `git apply --check --whitespace=error` & `git am --whitespace=error` verified).
- **Finding 1 (Baseline check)**: Stock `MMQ` on RDNA4 (`gfx1201`) `Q8_0` dense prefill already executes `v_wmma_i32_16x16x16_iu8` (`AMD_WMMA_AVAILABLE` + `halo-box` `I=64, J=128` `split_j`) rather than VALU `dp4a`, reaching `1628–1661 t/s` (`~90 TFLOPS`) on `1x R9700 Qwen3.8-27B Q8_0`.
- **Finding 2 (Direct per-32 tile + fused SwiGLU beats stock `MMQ` by `+8.2%..+11.9%` with exact arithmetic)**:
  - Wave-uniform split loader (`128-W / 128-X` for GEMM, `64-Wg / 64-Wu / 128-X` for fused SwiGLU) reading native 68-byte `block_q8_0` pairs (`17 x u32`, 4-byte aligned) directly with zero rotation and zero weight-staging VRAM.
  - Bank-conflict-free `LD = 72` LDS (`gcd(18, 32) = 2`) and `J_MAJOR` `wmma(A, B)` scale reuse (`20` vs `34` scale LDS loads per 32-K step).
  - Exact MMQ D4 per-32 activation quantizer cached per graph in `g_mmb_fp8_act[&ctx]` (reused across Q/K/V and gate/up) plus fused `1x4` dense `gate+up+SwiGLU`.
  - Default-on on RDNA4 (`GGML_CUDA_MMB_Q80_I8=1`, `GGML_CUDA_MMB_Q80_I8_MIN_T=128`, `GGML_CUDA_MMB_Q80_I8_GLU=1`); strictly subordinate to `GGML_CUDA_MMB=0`, opt-in `GGML_CUDA_MMB_I8=1`, and opt-in `GGML_CUDA_MMB_FP8=1`.
- **Finding 3 (Why exact per-32 ceilings below lossy `MMB_I8` `2187 t/s`)**:
  - Isolated kernel ablation on `M=5120, K=17408, T=2048` (`1x R9700`): our direct `block_q8_0` loader with per-256 rescale hits `1.728 ms` (`211.3 TFLOPS`), beating `mmb_i8_blk256_gemm_kernel` (`1.779 ms`, `205.2 TFLOPS`).
  - Adding per-32 FP32 rescaling adds `+0.64 ms` from non-dual-issuable `v_cvt_f32_i32` plus `+0.55 ms` from `v_dual_mul/fma` across 128 SIMDs (hard RDNA4 silicon cycle floor), placing exact per-32 at `2.58 ms` (`141.7 TFLOPS` on `down_proj`, `132–133 TFLOPS` on `gate/up` & fused GLU) and end-to-end `1806–1829 t/s` — cleanly complementary to opt-in `MMB_I8` (`2187 t/s` @ `0.003` KLD).

## Verification (`Qwen3.8-27B-Q8_0.gguf`, R9700 `gfx1201`, Windows ROCm 7.2, `ROCBLAS_USE_HIPBLASLT=0`)

### Throughput (`llama-bench -ngl 99 -fa 1 -b 2048 -ub 2048 -r 3`)

| Config | `pp128` | `pp256` | `pp512` | `pp2048` | `pp4096` | `tg32` |
|---|---:|---:|---:|---:|---:|---:|
| 1x R9700 Stock `MMQ` (`Q80_I8=0`) | 1237.99 | 1526.16 | 1467.19 | 1628.10 | 1660.62 | 20.96 |
| 1x R9700 `Q80_EXACT_I8` (`GLU=0`) | 1264.86 (+2.2%) | 1621.68 (+6.3%) | 1453.62 | 1743.15 (+7.1%) | 1753.16 (+5.6%) | 20.99 |
| **1x R9700 `Q80_EXACT_I8` (default, `GLU=1`)** | **1339.65 (+8.2%)** | **1707.04 (+11.9%)** | **1546.11 (+5.4%)** | **1806.16 (+10.9%)** | **1829.39 (+10.2%)** | **20.97** |
| 2x R9700 `-sm tensor` Stock `MMQ` | — | 781.40 | — | 1542.93 | 1523.05 | 35.96 |
| **2x R9700 `-sm tensor` `Q80_EXACT_I8`** | — | **830.19 (+6.2%)** | — | **1546.94** | **1539.15 (+1.1%)** | **36.09** |

(`pp64` crossover check: stock `MMQ` `897.95` vs `MIN_T=64` `770.09`, confirming `MIN_T=128` is the right default.)

### Exactness & Instrumentation (`prompts/prose-rdna-boosts.txt`)

- **10-chunk KLD (`llama-perplexity -c 512 --chunks 10 -b 2048 -ub 2048 --kl-divergence` vs Stock `MMQ`)**:
  - `Q80_EXACT_I8` (`GLU=1` & `GLU=0`, bit-identical to each other): `Mean PPL = 9.692041` vs `9.692028`, **`Mean KLD = 0.000000 ± 0.000000`**, `Median KLD = 0.000000`, `Max KLD = 0.000054`, `RMS Δp = 0.001 ± 0.000%`, `Cor = 100.00%`, **`Same top-p = 99.961 ± 0.039%`** (Stream-K parallel split-K vs sequential-K FP32 reduction order only).
- **Greedy text SHA256 (`-c 8192 -b 2048 -ub 2048 -n 128 --temp 0 --seed 42`, clean no-log runs)**:
  - All 6 arms (`1x MMQ`, `1x Q80_EXACT_I8 GLU=1`, `1x Q80_EXACT_I8 GLU=0`, `1x MMB=0`, `2x -sm tensor MMQ`, `2x -sm tensor Q80_EXACT_I8`) produced identical SHA256 `34e4e0f5b1c08c30`.
- **Separate `GGML_CUDA_MMB_LOG=1` census & kill-switch matrix (8/8 pass)**:
  - `1x Q8_0` default: `gemms=401 dense=273 glu_pairs=64 act_cvt=257 act_hit=80 fallback=96(m_lt_128=96)`.
  - `2x Q8_0 -sm tensor`: `dev=0` and `dev=1` both `gemms=401`.
  - `Q80_I8=0`, `Q4_K_M`, and short `T=64`: 0 census lines (completely silent/inert).
  - `MMB=0`: `mmb=0 gemms=0 fallback=305(mmb_off=305)`.
  - `MMB_I8=1` / `MMB_FP8=1`: emit their own `MMB_I8_CENSUS` / `MMB_FP8_CENSUS` cleanly with zero interference.
- **3-arch build (`gfx1201`, `gfx1100`, `gfx1151`)**: all `rc=0`, `0` new warnings.
