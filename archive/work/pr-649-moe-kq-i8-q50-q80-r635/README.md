# Track 1 PP-WMMA P1: Exact INT8-WMMA Routed Q5_0 & Q8_0 (`mmq-moe-kq-f16.cu`)

- **Target base**: `v20-9c6a37dab-r635` (`870e8def`, `llama.cpp` `9c6a37dab`, tree `4fb9fb23bb5d1a52baf1f95f815add802a99836e`)
- **Patch**: `0001-ggml-cuda-add-exact-INT8-WMMA-routed-Q5_0-and-Q8_0-M.patch` (`41002` bytes, SHA-256 `f5136abcff70a8cf0b919166e4d37556375c1ba294da79d1047f604747919637`)
- **Source commit**: `f21a0b4be`

## Summary

Extends RDNA4's exact INT8-WMMA routed-expert path (`mmq-moe-kq-f16.cu`) to `Q5_0` (22 B/block, 2-byte aligned odd/even loads) and `Q8_0` (34 B/block) for both standalone `MUL_MAT_ID` and triple-fused `{MUL_MAT_ID(gate), MUL_MAT_ID(up), GLU(SwiGLU)}` (`J=32` and `J=64`, 8 new kernel instantiations total).

- **Default**: ON on RDNA4 (`gfx1200`/`gfx1201`)
- **Kill switch**: `GGML_CUDA_MOE_KQ_I8_Q50_Q80=0` (also honors `GGML_CUDA_MOE_KQ_F16_GLU=0` and `GGML_CUDA_MOE_KQ_F16_J64=0`)
- **Scope**: Zero hub headers touched; RDNA3.0/RDNA3.5/non-HIP unchanged.

## Files in Patch (`5 files, +647/-23`)

- `ggml/src/ggml-cuda/mmq-moe-kq-f16.cu`
- `tests/test-backend-ops/gemm.cpp`
- `tests/test-backend-ops/fusion.cpp`
- `tests/test-moe-kq-i8-q50-q80.cpp`
- `tests/CMakeLists.txt`

## CPU & ISA Verification

- 3-arch ROCm `clang++` (`gfx1100`, `gfx1151`, `gfx1201`): `RC=0`, `+0` new warnings.
- `gfx1201` `.s` audit: all 8 new kernels `0 B` scratch, `0` VGPR spills, `0` SGPR spills (`J=32`: `102-113` VGPRs, `J=64`: `146-153` VGPRs, `32x v_wmma_i32_16x16x16_iu8`).
- Host oracle UT `test-moe-kq-i8-q50-q80.cpp` (Clang `-Wall -Wextra -Werror` and MSVC `/W4 /WX`): PASS `RC=0`, `--falsify RC=1`.
- Clean forward and reverse `git apply --whitespace=error` on `v20-9c6a37dab-r635` tree (`0` `gate-*.sh` collisions).

## Dual-R9700 (`gfx1201`) Real-Silicon Verification

Same binary, `GGML_CUDA_MOE_KQ_I8_Q50_Q80=1` vs `=0`:

- `test-backend-ops -b ROCm0 -o MUL_MAT_ID`: `1805/1805` PASS (`MOE_KQ_CENSUS f16 92 -> 146 (+54)`, `f16_declined 450 -> 396 (-54)`).
- `test-backend-ops -b ROCm0 -o MUL_MAT_FUSION`: `2113/2113` PASS (`f16_glu 2 -> 10 (+8)`, `f16_declined 19 -> 11 (-8)`).
- Kill switches (`=0`, `F16_GLU=0`): verified exact (`1805/1805` and `2113/2113` PASS).
- `test-backend-ops perf -b ROCm0 -o MUL_MAT_ID` (`q8_0`):
  - `m=1792, k=2048, n_mats=32, n_used=4`: `+2.7%` (`n=32`), `+2.9%` (`n=64`), `+4.2%` (`n=128`), `+1.3%` (`n=256`), `+13.2%` (`n=512`, `36.75 -> 41.61 TFLOPS`).
  - `m=768, k=2048, n_mats=128, n_used=8`: `+5.9%` (`n=32`), `+2.0%` (`n=64`), `+1.7%` (`n=256/512`).
- Production `Qwen3.8-Flash-Next Q4_K_M` (`24 Q5_0 + 24 Q8_0` `ffn_down_exps`, 2x R9700 `--fit on -sm layer -ub 512 -b 2048`):
  - `+752` real routed dispatches (`f16_declined 752 -> 0`).
  - `5/5` exact greedy text SHA-256 parity (`ON == OFF`).
  - `P2_2048` median `-0.10%` PP / `+2.43%` TG (`r3 +6.47%` PP / `+6.37%` TG).
  - `P3_64` `+11.32%` PP / `+9.11%` TG.
  - `0` faults/errors.
