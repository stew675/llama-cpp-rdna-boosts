# Wave 2 PR-3: Unlock Non-Identity MoE GLU Decode Fusion (`mmvq_glu`) with Independent `gate_ids`

Base: `v20-6a72ead81-r619` (`6a72ead81` + `rdna-boosts-all.patch` @ `5f7f4358`).
Minimal prerequisites: **zero** (standalone forward and reverse apply `RC=0` on pure `v20-6a72ead81-r619`, AND commutes cleanly with Wave 2 PR-1 + PR-2 in either order).

## Patch (1 commit, pure LF, no BOM, 100% ASCII)

- `0001-ggml-cuda-unlock-non-identity-MoE-GLU-decode-fusion.patch` (`44,200 B`, SHA-256 `4f16b52564ad590b64131c950b8e482b6c06fc65632862f69d0220542bbaa1ed`)

## Problem

`ggml_cuda_cache_blocks_fusion()` checked `moe_cache_table_serves()`, which required `t.identity == true`. Whenever a routed MoE layer fell below `512/512` slots, `mmvq_glu` dropped from `535+/0` to `0/0` because the fused kernel assumed `up` and `gate` could share one slot remap — unsafe when `up` and `gate` have independent arenas, remaps, and cold/submirror pool slot offsets.

## Mechanism & Safety

- Adds pure-C++ helper header `ggml/src/ggml-cuda/moe-glu-fuse.h` (zero dead helpers; all production-called) and `moe_cache_table_fusion_serves()` in `moe-expert-cache.{h,cu}`.
- Threads independent `gate_ids` / `gate_ids_stride` through `moe_cache_redirect_fused()`, `moe_cache_fusion_serve()`, `ggml-cuda-try-fuse.cu`, `mm.cuh`, `mmvq.cu`, and `mmvq-moe.cu`.
- Resolves `gate` cold/submirror geometry unconditionally via `moe_cache_get_cold(fusion.gate, ...)`, independent of `up`'s `cold_base`, with symmetric `raw_id < 0` / `raw_gate_id < 0` guards.
- Explicit defensive guards:
  - Both biased gate+up arms in `ggml-cuda-try-fuse.cu` explicitly stand down if either lane uses a remapped ids buffer (since bias is indexed by slot id; safe when `ids == nullptr` for dense GLU).
  - `mmvf.cu` asserts `fusion->gate_ids == nullptr || fusion->gate_ids == ids || (ids != nullptr && fusion->gate_ids->data == ids->data)` (MMVF tables remain `need_full` identity-only).
  - Prefill callers passing `gate_ids_cpy == nullptr` (MMB/MMQ paths) safely stand down (`MIXED`) whenever either lane uses a remap regardless of `GGML_CUDA_MOE_NONID_GLU` (safer than pre-patch reuse of `up`'s remap).
- Preserves P7b host-master guard, `MIXED` stand-down, `B1/B2/B3` repair promises, and HIP Graph capture pointer contract.
- Kill switch: `GGML_CUDA_MOE_NONID_GLU=0` disables non-identity decode GLU fusion (default ON).

## ISA, CPU & Real-Silicon Verification (Windows 11 / 2x Radeon AI PRO R9700, `gfx1201`)

- **3-Arch ISA (`llvm-readelf --notes` on `mmvq-moe.cu.obj`, `gfx1100`, `gfx1151`, `gfx1201`)**: `150/150` kernels matched, **`0` VGPR delta** (`24..86` / `22..84` / `23..85`), **`0` spills**, **`0 B` scratch**, **`0 B` LDS** across all 3 archs.
- **ROCm `clang++` 3-arch compile parity**: `0` errors / `+0` new warnings across `moe-expert-cache.cu`, `ggml-cuda-try-fuse.cu`, `mmvq.cu`, `mmvq-moe.cu`, `mmvf.cu`.
- **GPU UTs (`ROCm0`)**: `MUL_MAT_ID 1793/1793 (RC=0)`, `MOE_EXPERT_CACHE_SELFTEST=1 -o ADD 180/180 (B1/B2/B3=PASS, RC=0)`.
- **Same-binary ON vs `GGML_CUDA_MOE_NONID_GLU=0` OFF (`r604` + S-FIT `bin_r604_mmvq_glu`, Windows 11, zero PDH polling; Linux ROCm 10.2 / `GGML_CUDA_SLAB=1` gates not run on this host)**:

| Arm | `NONID_GLU` | `mmvq_glu` (`in/st`) | `mixed` | HIP Graph `reused` | `v_med` (ms) | `TG` (t/s) | `delta` | `0-ULP` SHA-256 |
|---|---:|---|---:|---|---:|---:|---|---|
| `M1` `F2` (`2x IQ3_S 131K -np 2`) | `1` | **`677/0`** | `0` | `[55,114,163]` | **`39.378`** | **`69.09`** | **`+4.38%` TG / `-2.21 ms`** | **exact `==M2==U2`** |
| `M2` `F2` | `0` | `0/0` | `0` | `[55,114,163]` | `41.586` | `66.19` | ref | exact `==M1==U2` |
| `M3` `F3` (`524K f16`, `32%` evicted) | `1` | **`702/0`** | `0` | `[64,123,177]` | `50.419` | `52.92` | `-1.69%` (H2D-bound) | **exact `==M4==F3`** |
| `M4` `F3` | `0` | `0/0` | `0` | `[64,123,177]` | `49.823` | `53.83` | ref | exact `==M3==F3` |
| `M5` `1x IQ3_S` overflow | `1` | **`543/0`** | `0` | `[55,113,162]` | `66.526` | `43.64` | `-0.77%` (H2D-bound) | **exact `==M6`** |
| `M6` `1x IQ3_S` overflow | `0` | `0/0` | `0` | `[55,113,162]` | `66.621` | `43.98` | ref | exact `==M5` |
| `M7` `2x Q4_K_M -sm tensor` | `1` | **`1542/0`** | `0` | `[46,112,165]` | `87.781` | `44.83` | `+0.61%` (H2D-bound) | **exact `==M8`** |
| `M8` `2x Q4_K_M -sm tensor` | `0` | `0/0` | `0` | `[46,112,165]` | `87.063` | `44.56` | ref | exact `==M7` |
| `M9` `F1` identity guard (`id=48`) | `1` | **`535/0`** | `0` | `[55,113,162]` | `28.773` | `93.81` | non-reg guard | **exact `==U2`** |

Also re-verified stacked on `v20-6a72ead81-r618` with PR-1 + PR-2 (`bin_r618_w2_r3`: `W2 757/0`, `W3 705/0` `+2.29%` vs `W4 0/0`, `W5 717/0`, `W7 717/0`, `W8 1542/0`, `12/12` `0-ULP` exact).
