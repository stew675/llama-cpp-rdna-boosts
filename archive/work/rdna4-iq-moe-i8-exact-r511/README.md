# wip/rdna4-iq-moe-i8-exact-r511 — Bit-Exact RDNA4 `Q8_1 x IQ/Q2_0` INT8-WMMA Routed-Expert MoE Kernel

## Target Base

* Release: **`v19-8e821c729-r511`** (`origin/main` `396aff78`, canonical tree `bc285e2d67233afcdd3dad5cf93fc2f88c1775d2`, tip `0a1b92307`).
* Scope: **Single file only** — `ggml/src/ggml-cuda/mmq-moe-kq-f16.cu` (Block `0006` only, `+1339 / -73` lines; `mmq-moe-kq-f16.cu` blob `738948269b4654653e69abcc7fd87084abaa6189` is byte-identical between `r510` and `r511`). Zero hunk shifts in any other block, zero header/API changes.
* Patch: `0001-ggml-cuda-add-bit-exact-RDNA4-Q8_1-x-IQ-Q2_0-INT8-WM.patch` (`65,965` bytes, LF, SHA256 `62250ef09762fb676b540e3c0abcc3929f7d5a65135a14b89a082dec1dd9499e`).
* Strict apply check: `git apply --check --whitespace=error` and `git am --whitespace=error` pass cleanly on exact `r511` canonical tree `bc285e2d67233afcdd3dad5cf93fc2f88c1775d2` (resulting tree `eb936efa41e18945d60e4299050d9b595ddbbfbc`).

---

## Motivation & Root-Cause Diagnosis of `r505` `GGML_CUDA_MOE_KQ_F16_IQ=1` KLD

In `r505`, `GGML_CUDA_MOE_KQ_F16_IQ=1` (from #495) was correctly kept opt-in because its prefill-logit KLD on `Qwen3.8-Flash-Next IQ3_S` (`0.0229 / 96.235%` on Linux; `0.0299 / 92.353%` on our Windows 2x R9700 box) exceeded the `0.005 / 98.0%` default gate.

We profiled `Qwen3.8-Flash-Next IQ3_S` (all 48 layers, all 6 routed-expert types: 40 `IQ2_S`, 34 `IQ3_XXS`, 20 `IQ3_S`, 2 `IQ4_XS`, 39 `IQ4_NL`, 9 `Q2_0`) to find out why:

1. **No bug or overflow**: `0.0%` subnormal `sh` in `IQ4_XS`, zero dequant bugs, and zero FP16 activation overflow across all 48 layers (`max |gate/up| = 12.49`, `max |down| = 64.15`, `0` NaN/Inf).
2. **Router amplification of tiny per-op differences**: Single-op error of `F16_IQ` vs stock `MMQ` is purely `NMSE = 8e-6..9.3e-5` (FP16 10-bit vs `Q8_1` 7-bit activation + FP16 weight rounding). In a 512-expert top-10 MoE across 48 layers, even tiny perturbations flip razor-thin router boundaries — the exact mechanism documented in `r510` commit `300a2fe0`. In fact, we observed that even a **1-ULP** FP32 rounding change (`fmaf((float) iacc, ws * yda, acc)` vs MMQ's `((float) iacc * ws) * yda`, `NMSE = 4e-15`) was enough to cause `Mean KLD = 0.0297` on 512-expert `Flash-Next`.

---

## Design: Bit-Exact `Q8_1 x IQ/Q2_0` RDNA4 INT8-WMMA (`mkqi_*`)

Instead of converting IQ/Q2_0 weights and activations to FP16, we keep **exact integer arithmetic** on RDNA4's `v_wmma_i32_16x16x16_iu8` (383 TOPS) while matching stock `MMQ` bit-for-bit:

1. **Exact `Q8_1` (`D4` layout) activation quantization without 10x scatter**:
   * Uses the exact `quantize_mmq_q8_1` formula (`d_inv = amax > 0 ? 127/amax : 0`, `roundf(x * d_inv)`, `d = amax > 0 ? 1/d_inv : 0`).
   * For `gate+up` (`per_token`), quantizes each unique token **once** (10x fewer DRAM writes than `quantize_scatter_mmq_q8_1_cuda`).
   * For contiguous `down` activations (`K=640`), uses a flat coalesced quantizer (`mkqi_quantize_q8_1_flat_kernel`, 100% lane utilization).
2. **Register-resident exact integer weight dequant + fused `gate+up+SwiGLU`**:
   * All 6 IQ/Q2_0 layouts (`IQ2_S`, `IQ3_XXS`, `IQ3_S`, `IQ4_XS`, `IQ4_NL`, `Q2_0`) use exact signed `int8` grid/table codes (`apply_ksigns`, `v_perm_b32` for `kvalues_iq4nl` / `Q2_0`) with zero weight LDS traffic.
   * `NW=8, NT=1` (`128` rows/WG non-GLU, `64` rows/WG fused GLU), reading `ids_sh[]` from LDS inside `fetch_y` -> **`84..120` VGPRs, `0 B` scratch spill, 2 WGs/CU** across all 12 `J=32` kernels.
   * Supports both `J=32` (`-ub 512`) and `J=64` (`-ub 2048`, `ne_get_rows > 24 * n_experts`).
3. **Exact `MMQ` FP32 scale accumulation order**:
   * Uses `acc[t][e] += ((float) iacc[e] * ws) * yda[e];` (matching `mmq-vec-dot.cuh:206, 544`), yielding **`max_abs = 0.0` on 96/96 routed-expert layers**.

---

## Switch & Compatibility Contract

* **Default ON (`GGML_CUDA_MOE_KQ_I8_IQ=1`)**: active on RDNA4 (`GGML_CUDA_CC_IS_RDNA4(cc)`) for `IQ2_S / IQ3_XXS / IQ3_S / IQ4_XS / IQ4_NL / Q2_0`.
* **`GGML_CUDA_MOE_KQ_I8_IQ=0`**: restores exact stock `MMQ` for IQ/Q2_0 (clean A/B arm).
* **`GGML_CUDA_MOE_KQ_F16_IQ=1`**: takes precedence and selects the existing `r505` opt-in FP16 IQ path (preserves full `r505` compatibility).
* **`GGML_CUDA_MOE_KQ_F16=0`**: master kill switch disabling all routed-expert WMMA (both k-quant F16 and IQ I8/F16).
* **`GGML_CUDA_MOE_KQ_F16_GLU=0` / `GGML_CUDA_MOE_KQ_F16_J64=0`**: respected identically.
* **Non-IQ types (`Q4_K / Q5_K / Q6_K`)**: completely untouched.
* **Census**: reuses existing `moe_kq_census[5..7]` (`f16=`, `f16_declined=`, `f16_glu=`) so `common.cuh` and all other blocks remain untouched.

---

## Verification Matrix (2x AMD Radeon AI PRO R9700 `gfx1201`, Windows WDDM, ROCm 10.2, `ROCBLAS_USE_HIPBLASLT=0`)

### 1. Per-Layer Direct Tensor Diff vs Stock `MMQ` (`Qwen3.8-Flash-Next IQ3_S`)

* **96 / 96 routed-expert layers** (48 `gate/up` pairs + 48 `down`, covering all 6 quant types): **`max_abs = 0.0`, `NMSE = 0.000e+00`**.

### 2. Prefill-Logit KLD vs Stock `MMQ` (`Qwen3.8-Flash-Next IQ3_S`, `prompts/prose-rdna-boosts.txt`)

| Config / Tile Path | Arm vs Stock `MMQ` (`I8_IQ=0`) | Mean KLD | Same top-p | RMS Δp | Max KLD |
|---|---|---:|---:|---:|---:|
| `-c 512 --chunks 4 -ub 2048` (`J=32`) | `r505` `F16_IQ=1` (opt-in ref) | `0.029890` | `92.353%` | `0.733%` | `1.196` |
| `-c 512 --chunks 4 -ub 2048` (`J=32`) | **`I8_IQ=1` (default, `GLU=1`)** | **`0.000000 ± 0.000000`** | **`100.000 ± 0.000%`** | **`0.000%`** | `0.000048` |
| `-c 2048 --chunks 2 -ub 2048` (`J=64`) | **`I8_IQ=1` (default, `GLU=1`)** | **`-0.000000 ± 0.000000`** | **`100.000 ± 0.000%`** | **`0.000%`** | `0.000062` |
| `-c 2048 --chunks 2 -ub 2048` (`J=64`) | **`I8_IQ=1`, `GLU=0`** | **`-0.000000 ± 0.000000`** | **`100.000 ± 0.000%`** | **`0.000%`** | `0.000062` |

### 3. Greedy Text SHA256 (`llama-cli --single-turn --simple-io --no-warmup -c 8192 -b 2048 -ub 2048 --temp 0 --top-k 1 --seed 42 -n 32 -f prompts/prose-rdna-boosts.txt`)

5,246-token prompt exercises **both `J=64` (`2048*10 > 24*512`) and `J=32` (tail chunk)** across all 6 quant types. Clean runs without `-lv 4` (timing line stripped before hashing):

| Arm | SHA256 (16-hex) | Match Stock `MMQ`? |
|---|---|---|
| Stock `MMQ` (`GGML_CUDA_MOE_KQ_I8_IQ=0`) | `56334222898e41c0` | baseline |
| **`I8_IQ` default (`GLU=1, J64=1`)** | **`56334222898e41c0`** | **exact match** |
| `I8_IQ` + `GGML_CUDA_MOE_KQ_F16_J64=0` | `56334222898e41c0` | **exact match** |
| `I8_IQ` + `GGML_CUDA_MOE_KQ_F16_GLU=0` | `56334222898e41c0` | **exact match** |
| Master kill switch (`GGML_CUDA_MOE_KQ_F16=0`) | `56334222898e41c0` | **exact match** |

### 4. Separate `GGML_CUDA_MOE_KQ_CENSUS=1 -lv 4` Oracle

* **Default (`I8_IQ=1`)**:
  * `dev=0: int8=0 mmq_j=0 mmq_q4=0 mmq_in_place=0 mmq_other=0 f16=200 f16_declined=0 f16_glu=100`
  * `dev=1: int8=0 mmq_j=0 mmq_q4=0 mmq_in_place=0 mmq_other=0 f16=176 f16_declined=0 f16_glu=88`
  * (376/376 routed-expert launches handled, `0` declined, `188` fused `gate+up+SwiGLU`).
* **Disabled (`GGML_CUDA_MOE_KQ_I8_IQ=0`)**:
  * `dev=0: int8=0 ... f16=0 f16_declined=200 f16_glu=0`
  * `dev=1: int8=0 ... f16=0 f16_declined=176 f16_glu=0`

### 5. Non-IQ Inertness (`Qwen4-35B-A3B Q4_K_M`, 5,246-token prose)

* Default vs `GGML_CUDA_MOE_KQ_I8_IQ=0`: identical greedy SHA256 **`244ff78bb67b2f10`**.

### 6. Speed (`llama-bench`, `Qwen3.8-Flash-Next IQ3_S` 77.86 GiB on 2x R9700 64 GiB VRAM [~14 GiB host-cached], `-ngl 99 -sm layer -fa 1 -b 2048 -p 4096 -n 64 -r 3`, `ROCBLAS_USE_HIPBLASLT=0`)

| Arm | `-ub 512` `pp4096` (t/s) | vs MMQ | `-ub 2048` `pp4096` (t/s) | vs MMQ | `tg64` (t/s) | KLD vs MMQ |
|---|---:|---:|---:|---:|---:|---|
| Stock `MMQ` (`I8_IQ=0`) | `1313.79 ± 25.02` | baseline | `2115.48 ± 40.34` (`2086.33` earlier) | baseline | `61.96 / 61.87` | `0.000000` |
| `r505` `F16_IQ=1` (opt-in) | `1651.53 ± 29.32` | `+25.7%` | `2273.96 ± 29.69` | `+7.5%` | `61.43 / 62.31` | `0.029890` (92.4%) |
| **`I8_IQ` default (`J64=1`)** | **`1638.06 ± 19.60`** | **`+24.7%`** | **`2141.16 ± 71.70` (`2207.85 ± 33.03` prior)** | **`+1.2%..+5.8%`** | **`63.10 / 62.38`** | **`0.000000` (100.0%)** |
| `I8_IQ` + `J64=0` | — | — | `2110.76 ± 47.20` | `-0.2%` | — | `0.000000` (100.0%) |

*(Note: on our 2x R9700 64 GiB VRAM box, ~14 GiB of Flash-Next experts page from host GTT over PCIe, which caps `-ub 2048` headroom across all arms; on an all-VRAM 3x R9700 host where PCIe paging is absent, `-ub 2048` speedup should scale upward similarly to how `r505` scaled from `+6.6%` here to `+12.9%` on 3x R9700 Linux.)*

### 7. 3-Arch Compile Verification

* `gfx1201`: `rc=0`, `0` new warnings
* `gfx1100`: `rc=0`, `0` new warnings
* `gfx1151`: `rc=0`, `0` new warnings
