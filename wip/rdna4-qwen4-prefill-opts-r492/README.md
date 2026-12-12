# RDNA4 Prefill Optimizations for Qwen4-35B-A3B (4 Independent Patches on `r492`)

Target baseline: `v19-8e821c729-r492` (`1b96ea6b`, llama.cpp fork point `8e821c729`).  
All 4 patches apply cleanly **both standalone and sequentially** onto `v19-8e821c729-r492` with zero offset and zero fuzz.  
Test hardware: Windows 11 (26300), 2x AMD Radeon AI PRO R9700 (`gfx1201`, 32 WGPs / 64 CUs, 32 GiB each, 64 MiB MALL), Intel Core Ultra 7 270K Plus, 64 GiB RAM, ROCm `10.0.3688.0`.  
Primary test models:
- `Qwen4-35B-A3B-Q4_K_M` (`30.64 GiB` split 3-shard GGUF, `qwen4exp`, 256 routed experts / 8 active, 4-stream Hyper-Connection)
- `Qwen4-35B-A3B-Heretic-Q4_K_M` (`33.53 GiB` single-file GGUF, `qwen4exp`)
- `Qwen3.8-27B-Q8_0` (dense `qwen35`, 2x R9700 regression check)

---

## Summary of 4 Modular Patches

Each patch is scoped to its own bottleneck and layer block so it can be evaluated or folded independently:

### `0001-mmb-f32split-small-tiles-for-router.patch` (`mmb.cu`, block `0006`)
- **Problem**: `ffn_moe_logits` (`M=256, K=2048, F32`) uses `mmb_f32split_kernel<128, 128, 32, 64>`. At `T=512..768` this launches only `2x4 = 8` to `2x6 = 12` workgroups on 64 CUs (`25.79 ms` on 1x R9700 `pp2048`).
- **Change**: Select `<64, 32, 16, 16>` (`4x2` waves, `TM=1, TN=1`) when `wg128 < nsm` and `<64, 64, 16, 32>` (`4x2` waves, `TM=1, TN=2`) when `wg128 < nsm * 2`, keeping `<128, 128, 32, 64>` for larger grids. Uses `nsm = ggml_cuda_info().devices[ctx.device].nsm` (WGP count on RDNA3/4 HIP, so `nsm * 2` = CU count).
- **Result**: Identical F32 math; `ffn_moe_logits` drops `25.79 ms -> 10.94 ms` (`2.36x` faster), and 2-GPU tensor `M=256, T=2048` (`wg128 = 32`) hits `64x64` (`128 WGs`) instead of stalling at `32 WGs`.

### `0002-mmq-rdna4-q8-0-small-m-j64-occupancy.patch` (`mmq.cu`, block `0006`)
- **Problem**: On RDNA4 dense `Q8_0` (`ffn_gate_shexp` / `ffn_up_shexp`, `M=512, T=512..1024`), `ggml_cuda_mmq_select_J` chooses `J=128` (`I=128`), launching only `16..32` workgroups across 64 CUs.
- **Change**: When `!ids && !fallback && GGML_CUDA_CC_IS_RDNA4(cc) && type == GGML_TYPE_Q8_0 && J == 128` and the `128x128` grid has `< nsm * 2` workgroups, fall back to `J=64` (`I=64`, `4x` more workgroups) if it fits in `smpbo`. Large-M GEMMs are untouched.

### `0003-mmq-moe-kq-f16-fused-swiglu-has-t1-lds.patch` (`mmq-moe-kq-f16.cuh`, `mmq-moe-kq-f16.cu`, `mmq.cu`, block `0006`)
- **Scope**: Opt-in path (`GGML_CUDA_MOE_KQ_F16=1`, off by default), RDNA4 HIP only, with complete non-HIP (`!defined(GGML_USE_HIP)`) host stubs so hybrid CUDA/nvcc builds remain unaffected.
- **Changes**:
  1. **Single-buffered `ytile` LDS (`33.9 KiB -> 16.9 KiB`)** in `mkqf_moe_kernel`: lifts RDNA4 occupancy from 1 WG/CU to 2-3 WGs/CU with zero scratch spill (`private_segment_fixed_size = 0`, 182-196 VGPRs on `Q4_K`).
  2. **Scalar `has_t1` skip (`jt*32 + 16 < col_diff`)**: keeps `J=32` (so 17..32-token experts still read `Q4_K/Q5_K/Q6_K` weights only once) while skipping the second 16-column activation load, LDS store, and WMMA when an expert tile has `<=16` tokens.
  3. **Triple-fusion `{MUL_MAT_ID(gate), MUL_MAT_ID(up), GLU(SwiGLU)}`** (`mkqf_moe_glu_kernel`, kill switch `GGML_CUDA_MOE_KQ_F16_GLU=0`, default `1`): loads `yh` into LDS once per K-block, overlaps `gate` and `up` weight fetches against each other's WMMA loops, computes `silu(gate) * up` in registers at write-back, and eliminates all routed `GLU` launches and intermediate global traffic.
  4. **Fusion safety & `r491` `skip=1` preservation**: validates `ggml_can_fuse_subgraph` + `ggml_cuda_check_fusion_memory_ranges`; uses `ggml_cuda_moe_kq_f16_glu_ok()` before `ggml_cuda_launch_mm_ids_helper` so when fused GLU runs, `glu_dst` is passed directly to `mm_ids_helper` (zeroing any `id == -1` skipped slot in `glu_dst`, since `silu(0)*0 == 0`), while the non-GLU path preserves `r491`'s two-dst `dsts[0]` + `dsts[1]` zeroing.

### `0004-dsv4-hc-and-unary-f32-vec4-fast-paths.patch` (`dsv4-hc.cu`, `unary.cu`, blocks `0010` & `0007`)
- **Problem**: `dsv4_hc_pre_f32` and `unary_op_kernel` / `unary_op_kernel_strided` issue scalar 32-bit loads/stores and 1-3 64-bit integer div/mod ops per element.
- **Change**: Add 128-bit `float4` 2D-grid fast paths (`dsv4_hc_pre_f32_vec4`, `unary_op_kernel_f32_vec4`, `unary_op_kernel_strided_2d_f32_vec4`) guarded on contiguous inner dim, `ne[0] % 4 == 0`, 16-byte alignment, non-empty dimensions, and `grid.y <= 65535`. Preserves `GGML_CUDA_NT_STORE` and HC16 BF16 side-copy (`dst16` / `store_f32`) semantics bit-identically.

---

## Measured Benchmarks (Radeon AI PRO R9700, `gfx1201`)

### 1. Single-GPU `Qwen4-35B-A3B-Q4_K_M` (`-dev ROCm0 -sm none -ngl 999 -fa 1`)

| Configuration | `pp2048` (t/s) | `tg64` (t/s) | Notes |
| --- | ---: | ---: | --- |
| Clean baseline (`-ub 512 -lzm auto`, default) | `5,291.8 ± 59.3` | `113.7 ± 1.0` | Pre-patch baseline |
| + `-lzm off` + stock `GGML_CUDA_MOE_KQ_F16=1` (`-ub 512`) | `5,606.4 ± 35.5` | — | Before these 4 patches |
| + Patch `0001` + `0002` (`-ub 512 -lzm off`, `MOE_KQ_F16=1`) | `5,855.5 ± 33.6` | — | Router `25.8 -> 10.9 ms` |
| + Patch `0003` + `0004` (`-ub 512 -lzm off`, `MOE_KQ_F16=1`) | `6,163.7 ± 27.8` | — | `+16.5%` vs clean baseline |
| Final 4 patches (`-ub 768 -lzm off`, `MOE_KQ_F16=0`) | `5,958.1 ± 34.4` | — | Non-F16 path (`0001+0002+0004`) |
| Final 4 patches (`-ub 768 -lzm off`, `MOE_KQ_F16=1`, `GLU=0`) | `6,307.6 ± 29.2` | — | F16 + `has_t1` + 16.9 KiB LDS |
| **Final 4 patches (`-ub 768 -lzm off`, `MOE_KQ_F16=1`, `GLU=1`)** | **`6,385.5 ± 32.0`** (peak `6,421.1`) | **`119.8 ± 0.7`** | **`+20.7%` pp2048, `+5.3%` tg64** |

### 2. Dual-GPU Tensor Parallel (`-sm tensor -ngl 999 -fa 1 -ub 2048`)

| Model & Configuration | `pp2048` (t/s) | `tg64` (t/s) |
| --- | ---: | ---: |
| `Qwen4-35B-A3B-Heretic Q4_K_M`, `MOE_KQ_F16=0` (default AR) | `3,113.4 ± 25.5` | `111.0 ± 0.4` |
| `Qwen4-35B-A3B-Heretic Q4_K_M`, `MOE_KQ_F16=0` (`AR=1G`) | `4,142.7 ± 145.6` | — |
| `Qwen4-35B-A3B-Heretic Q4_K_M`, `MOE_KQ_F16=1` (`AR=1G`, `GLU=1`) | **`4,477.6 ± 120.9`** (peak `4,579.9`) | **`125.3 ± 4.0`** |
| `Qwen4-35B-A3B Q4_K_M` (official), `MOE_KQ_F16=1` (`AR=1G`, `GLU=1`) | **`4,492.4 ± 77.5`** (peak `4,594.8`) | **`121.7 ± 3.6`** |

### 3. Dense 27B Regression Check (`Qwen3.8-27B`, 2x R9700)
- `pp2048 = 2,001.5 ± 19.3 t/s` (peak `2,023.8`), `tg64 = 57.4 ± 1.2 t/s` — zero regression.

---

## Greedy Parity Verification (`temp=0, top_k=1, top_p=1, seed=42`, 2K Needle-in-Haystack)

| Mode | Control SHA256 | Candidate SHA256 | Needle Recall | Parity |
| --- | --- | --- | --- | --- |
| 1x R9700 `MOE_KQ_F16=0` (pre-patch vs 0001+0002+0004) | `8dddd4251243` / `abd1ea338d82` | `8dddd4251243` / `abd1ea338d82` | `ZETA-9482-OMEGA` | **100% bit-exact** |
| 1x R9700 `MOE_KQ_F16=1` (`GLU=0` vs `GLU=1`, official 35B) | `cece7d6c7f9c` | `cece7d6c7f9c` | `ZETA-9482-OMEGA` | **100% bit-exact** |
| 2x R9700 tensor `MOE_KQ_F16=1` (`GLU=0` vs `GLU=1`, Heretic 35B) | `027a4a6571fe` | `027a4a6571fe` | `ZETA-9482-OMEGA` | **100% bit-exact** |
