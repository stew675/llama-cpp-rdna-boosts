# OPT-SHEXP: Extend RDNA4 Router + Shared-Expert-Down Co-Launch

- **Target base**: `v20-9c6a37dab-r635` (`870e8def`, `llama.cpp` `9c6a37dab`, tree `4fb9fb23bb5d1a52baf1f95f815add802a99836e`).
- **Patch**: `0001-ggml-cuda-extend-RDNA4-router-shexp-co-launch-to-Q5_.patch`
  - **Bytes**: `45443`
  - **SHA-256**: `8ba68fc26d7581c039ae728209866c0cb50e083c0e0ccfaee994ec8e9421b624`

## Summary

Extends RDNA4's `GGML_CUDA_ROUTER_TOPK_SHEXP_DOWN` shared-expert-down + 512-expert router co-launch to:

- **`Q5_0`** and **`IQ4_NL`** shared-expert-down weights (packing 8 logical 1-warp down blocks into each 256-thread block with barrier-free `if constexpr (nwarps > 1)` body and per-warp `down_blk_x >= down_blocks` bounds guard),
- **`BF16`** routers, and
- **`T = 1..4`** tokens (unlocking 48/48 layers on `Qwen3.8-Flash-Next IQ3_S` and `Q4_K_M` across both No-MTP `T=1` and MTP `T=1..4`).

Strictly restricted to `n_experts == 512` (100% inert on 256-expert models per `gate-router-topk.sh:62`).

## Kill Switches and Isolation

- Default **ON** on RDNA4 (`gfx1200`/`gfx1201`).
- Kill switch `GGML_CUDA_ROUTER_TOPK_SHEXP_DOWN_EXT=0` restricts admission back to pre-patch `{Q8_0, F32 router, T==4, 512 experts}` (retains safe grid-stall padding with identical bit-exact outputs).
- `GGML_CUDA_ROUTER_TOPK_SHEXP_DOWN=0` and `GGML_CUDA_ROUTER_TOPK=0` disable co-launch completely.
- Zero hub headers touched; RDNA3.0 (`gfx1100`), RDNA3.5 (`gfx1151`), and non-HIP builds unchanged; zero `gate-*.sh` collisions.

## Files in Patch (`5 files, +508/-139`)

- `ggml/src/ggml-cuda/ggml-cuda-try-fuse.cu`
- `ggml/src/ggml-cuda/mmvq.cu`
- `ggml/src/ggml-cuda/mmvq-ksplit-body.inc`
- `tests/test-router-shexp-plan.cpp`
- `tests/CMakeLists.txt`

## CPU, 3-Arch Compile and `gfx1201` ISA Verification

- 3-arch ROCm `clang++` (`gfx1100`, `gfx1151`, `gfx1201`): `RC=0`, `+0` new warnings on edited lines.
- `gfx1201` `.s` audit: all **60** `mul_mat_vec_q_ksplit_router_topk` kernels have **`0 B` scratch, `0` VGPR spills, `0` SGPR spills**, max `110` VGPR / `34` SGPR / `7,684 B` LDS, and **60/60 exact FP-arithmetic opcode parity** against standalone `mmvq` + `topk-moe`.
- Host CTest UT `test-router-shexp-plan.cpp` (Clang `-Wall -Wextra -Werror` and MSVC `/W4 /WX`): `5760` admission + `120` block-partition checks PASS `RC=0`, `--falsify RC=1`.

## Dual-R9700 (`gfx1201`) Real-Silicon Verification

- Hardware shadow comparator (`GGML_CUDA_ROUTER_TOPK_SHEXP_CHECK=1 GGML_CUDA_DISABLE_GRAPHS=1`): **`down 0, router 0` mismatched words** across `dev 0` and `dev 1` on ALL 4 new regimes (`IQ3_S` `47 IQ4_NL + 1 Q8_0` + `BF16` router MTP-3 and No-MTP `1000+` co-launches; `Q4_K_M` `24 Q8_0 + 24 Q5_0` No-MTP `T=1` and MTP-3 `T=1..4`).
- Gate 76 line 62 inertness (`Qwen4-35B-A3B-Heretic`, 256 experts + MTP-3): **`0` `GGML_CUDA_ROUTER_TOPK_SHEXP_DOWN:` lines** (`100%` inert).
- Same-binary `llama-server` A/B (`IQ3_S`, HIP Graphs ON, frozen prior unchanged): **15/15 exact greedy SHA-256 parity** (`Arm A EXT=1 == Arm B EXT=0 == Arm C SHEXP_DOWN=0`).
  - Low-jitter No-MTP `T=1`: `66.704` vs `66.565 t/s` (`+0.21%`).
  - MTP-4: `EXT=1` `114.693 t/s` vs `SHEXP_DOWN=0` `113.925 t/s` (`+0.67%`; `EXT=0` hit `122.930 t/s` within Windows WDDM `-sm layer` rep-to-rep variance where `EXT=0` and `SHEXP_DOWN=0` run identical 0-co-launch paths).
