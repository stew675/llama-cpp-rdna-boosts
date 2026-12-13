# RDNA4 FWHT-256 + 1x256 Signed INT8 (`IU8`) WMMA Dense GEMM & Fused SwiGLU (`GGML_CUDA_MMB_I8=1`)

- **Base release**: `v19-8e821c729-r504` (`origin/main` `b1539115`, tree `087e663325791ae70eef841a6cf822e991f3eb3e`)
- **Patch**: `0001-mmb-rdna4-fwht256-iu8-dense-and-glu.patch` (`git format-patch`, verified with `git apply --check --whitespace=error` and `git am --whitespace=error` against exact `r504` tree `087e663325791ae70eef841a6cf822e991f3eb3e`)
- **Files touched**: 1 file (`ggml/src/ggml-cuda/mmb.cu`, block `0006` only — zero changes to `mmb.cuh`, `ggml-cuda.cu`, `ggml-cuda-try-fuse.cu`, or existing `GGML_CUDA_MMB_FP8=1` / `scripts/gate-mmb-fp8.sh`)

## Motivation — Investigating Why the 98.0% Purity Gate Rejected `MMB_FP8`

When `r503` landed `GGML_CUDA_MMB_FP8=1` as opt-in because E4M3 quantization missed the delivery's `<= 0.005` mean-KLD / `>= 98.0%` same-top-p purity gate (~`0.0084–0.0107` KLD, ~`92.4–93.1%` top-p on our Windows `Qwen3.8-27B` box; ~`0.0053–0.0076` KLD, ~`94.5–95.8%` on Linux), we got curious where the quantization loss actually came from and whether RDNA4 had real headroom to close that gap.

Step-by-step dissection on `gfx1201` (Radeon AI PRO R9700):
1. **Block-wise `1x64` FP8 E4M3**: Cut KLD only modestly (`0.0084–0.0107` -> `0.0063–0.0093`, top-p `93.5–94.4%`). E4M3's 3-bit mantissa (~3.6% RMS error per operand) imposes a hard accuracy floor regardless of block size.
2. **Silicon WMMA microbenchmark on `gfx1201`**:
   - `v_wmma_f32_16x16x16_f16`: `174.4 TFLOPS`
   - `v_wmma_f32_16x16x16_fp8_fp8`: `262.6 TFLOPS`
   - **`v_wmma_i32_16x16x16_iu8`**: **`317.7 TOPS` (`+21%` faster than FP8 WMMA, `1.82x` faster than F16 WMMA)** with 7-bit uniform signed precision (`16x` finer quantization step than E4M3).
3. **Exact-integer `1x32` `IU8`** (zero weight error): Proved 7-bit signed `IU8` clears the purity gate on `Q6_K` (`0.00067 / 98.51%`) and `Q8_0` (`0.00067 / 98.00%`), but per-32 K-loop rescaling is VALU-bound (`92.5 TOPS`, slower than default).
4. **Plain per-row `IU8`** (`275 TOPS`, zero K-loop rescale): Activation channel outliers blow up per-token `amax` (`Q4_K_M` KLD `0.0289`, `89.4%` top-p).
5. **Orthogonal `FWHT-256` + `1x256` signed `IU8` (this patch)**:
   - Applies an orthogonal 256-point Walsh-Hadamard transform (`H_256`, `H^T H = I`, 1 wave32 = 32 lanes x 8 floats in registers, zero LDS) to both weights and activations before `1x256` symmetric signed `int8` quantization.
   - Smears activation outliers evenly across 256 channels while doing only **1 rescale per 256 K-elements** (4 `BK=64` tiles = 16 WMMAs per rescale).
   - **Eliminates the persistent `cudaMalloc` `wscale` cache** (`g_mmb_fp8_wscale`): uses only transient `ctx.pool()` scratch, M-chunked at `32768` rows (`<= 168 MB` dense / `<= 336 MB` fused GLU even for 248K vocab).
   - Serves all 6 quantized dense layouts (`Q4_K`, `Q5_K`, `Q6_K`, `Q8_0`, `IQ4_XS`, `IQ4_NL`) through one single 177-VGPR / 0B-spill dense GEMM and one 183-VGPR / 0B-spill fused SwiGLU GEMM (`2 WGs/CU = 16 waves/CU`).

## Measured Accuracy vs `r503` `MMB_FP8=1` (`Qwen3.8-27B`, `ctx 512`, `10 chunks`, `-b 2048 -ub 2048`, `-fa on`, `ROCBLAS_USE_HIPBLASLT=0`, Windows `gfx1201`)

| Model | Arm | Mean KLD | 99% KLD | Same top-p | Mean PPL(Q)/PPL(base) |
|---|---|---:|---:|---:|---:|
| `Qwen3.8-27B-Q4_K_M` | `MMB_FP8=1` (`r503`) | `0.010718` | `0.0880` | `93.14%` | `1.0115` (`+1.15%`) |
| `Qwen3.8-27B-Q4_K_M` | **`MMB_I8=1` (this patch)** | **`0.004114`** (**2.6x lower**) | **`0.0324`** | **`95.77%`** (`+2.6 pp`) | **`1.000065`** (`+0.007%`) |
| `Qwen3.8-27B-Q6_K` | `MMB_FP8=1` (`r503`) | `0.009553` | `0.0754` | `92.47%` | `1.0062` (`+0.62%`) |
| `Qwen3.8-27B-Q6_K` | **`MMB_I8=1` (this patch)** | **`0.001316`** (**7.3x lower**) | **`0.0111`** | **`97.26%`** (`+4.8 pp`) | **`1.000456`** (`+0.046%`) |
| `Qwen3.8-27B-Q8_0` | `MMB_FP8=1` (`r503`) | `0.008394` | `0.0534` | `92.43%` | `1.0051` (`+0.51%`) |
| `Qwen3.8-27B-Q8_0` | **`MMB_I8=1` (this patch)** | **`0.001538`** (**5.5x lower**) | **`0.0133`** | **`97.10%`** (`+4.7 pp`) | **`0.999581`** (`-0.042%`) |

All three models drop **below the `0.0050` mean-KLD limit** and eliminate `MMB_FP8`'s `+0.51..+1.15%` PPL drift. Because `Same top-p` on our Windows `Qwen3.8-27B` files still reads `95.8%–97.3%` (note: on this same Windows box `r503 MMB_FP8=1` read `92.4–93.1%` vs `94.5–95.8%` on Linux, so Linux `Q6_K`/`Q8_0` may cross `98.0%`), **`GGML_CUDA_MMB_I8` is kept opt-in (default OFF)** and existing `GGML_CUDA_MMB_FP8=1` is left completely untouched for direct A/B comparison.

## Measured Speed (`Qwen3.8-27B`, 1x R9700 `gfx1201`, `pp2048`, `-b 2048 -ub 2048 -fa 1 -r 3`)

### Pinned mechanism row (`ROCBLAS_USE_HIPBLASLT=0`)

| Model | Default (`FP8=0`) | `MMB_FP8=1` (`r503`) | **`MMB_I8=1` (this patch)** | vs Default | vs `MMB_FP8=1` | `tg32` |
|---|---:|---:|---:|---:|---:|---:|
| `Q4_K_M` | `1386.35` | `2136.01` | **`2156.04 ± 5.40`** | **`+55.5%`** | **`+0.9%`** | `34.16` (flat) |
| `Q6_K` | `1158.42` | `1903.75` | **`2120.00 ± 3.84`** | **`+83.0%`** | **`+11.4%`** | `26.42` (flat) |
| `Q8_0` | `1632.35` | `2237.27` | **`2132.56 ± 20.16`** | **`+30.6%`** | `-4.7%` | `20.90` (flat) |

### Library-default product row (`ROCBLAS_USE_HIPBLASLT=1`)

| Model | Default (`HIPBLASLT=1`) | **`MMB_I8=1` (this patch)** | Delta |
|---|---:|---:|---:|
| `Q4_K_M` | `1670.13 ± 21.22` | **`2126.95 ± 66.40`** | **`+27.4%`** |
| `Q6_K` | `1613.57 ± 30.25` | **`2106.89 ± 14.20`** | **`+30.6%`** |
| `Q8_0` | `1634.68 ± 39.43` | **`2080.18 ± 41.54`** | **`+27.3%`** |

## Env Contract, ELF Stats & Verification Matrix

- **Env switches**:
  - `GGML_CUDA_MMB_I8=0|1` (default `0`; subordinate to `GGML_CUDA_MMB=0`)
  - `GGML_CUDA_MMB_I8_GLU=0|1` (default `1` when `MMB_I8=1`)
  - `GGML_CUDA_MMB_I8_MIN_T` (default `128`)
  - `GGML_CUDA_MMB_LOG=1` emits `MMB_I8_CENSUS dev=... fwht=256 blk=256 ...` when `MMB_I8=1` (silent when unset/`=0`; `MMB_FP8_CENSUS` unchanged when `MMB_FP8=1`)
- **`gfx1201` ELF stats**:
  - `mmb_i8_blk256_gemm_kernel`: `VGPR=177`, `SPILL=0B`, `LDS=21504B` (`2 WGs/CU`)
  - `mmb_i8_blk256_glu_kernel`: `VGPR=183`, `SPILL=0B`, `LDS=21504B` (`2 WGs/CU`)
  - `mmb_i8_cvt_f32_fwht256_kernel` & `mmb_i8_cvt_w_fwht256_kernel<0..5>`: `VGPR=29..34`, `SPILL=0B`, `LDS=0B`
- **3-arch compile verification**: `gfx1201` (`RC=0`), `gfx1100` (`RC=0`), `gfx1151` (`RC=0`), zero warnings in `mmb_i8_*`.
- **All 6 quant types unit-tested** (`Q4_K`, `Q5_K`, `Q6_K`, `Q8_0`, `IQ4_XS`, `IQ4_NL`) with non-aligned `M=197, T=173` and 20x outlier channels: NRMSE `0.0087–0.0091` across all 6, fused vs unfused GLU max abs diff `<= 1.2e-4`.
- **Contract checks passed**:
  - Default arm (`unset` / `I8=0`) & `MMB=0 I8=1`: byte-identical greedy output (`sha=4def115ee414`), silent census on default, `mmb=0 gemms=0 mmb_off=624` on `MMB=0`.
  - Short prompt (`< 128` tokens): byte-identical (`sha=cc6dec617646`), silent census (`0` lines).
  - Fused GLU vs unfused chain (`Q4_K_M`, 10 chunks): `Mean KLD = 0.000001`, `99% = 0.000036`, `Same top-p = 99.961%`, `PPL ratio = 1.000001` (`glu_pairs=192` vs `0`).
  - 2-GPU `-sm tensor` (`HIP_VISIBLE_DEVICES=0,1`): byte-identical greedy output (`sha=6596630862a3`), `MMB_I8_CENSUS` reports `gemms=1191 glu_pairs=189` on both `dev=0` and `dev=1`.
  - Existing `GGML_CUDA_MMB_FP8=1` verified untouched (`MMB_FP8_CENSUS` intact).
