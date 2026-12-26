# CPU-Miss Expert Pool (Phase 1/2/3): Mapped Doorbell, `devremap` L2-RAM Offload, and Fused `glu_q8`/`red_dst`

Base: `v20-9c6a37dab-r635` (`870e8def`, `9c6a37dab` + LF `rdna-boosts-all.patch` SHA-256 `599bcc3054b32b1973367df6373aa08a6f969b47f292e92117b8cc9231e6cbd0` -> tree `4fb9fb23bb5d1a52baf1f95f815add802a99836e`).
Minimal prerequisites: **zero** (standalone 2-patch series, forward and reverse apply `RC=0` with `--whitespace=error` on pure `v20-9c6a37dab-r635`).
Target fold blocks: **`0008`** (MoE expert cache engine: `moe-cpu-pool*`, `moe-expert-cache.{cu,h}`), **`0006`** (`mmvq.cu`, `mmvq-moe.cu`), **`0001`** (`ggml-cuda.cu`), plus standalone unit test `tests/test-moe-cpu-pool.cpp` and `tests/CMakeLists.txt` (maintainer may fold by line ownership across those blocks).

## Patches (2 files, pure LF, no BOM)

| File | Bytes | SHA-256 | Role |
| --- | ---: | --- | --- |
| `patches/0001-moe-cpu-pool-add-Phase-1-2-3-pure-C-planner-lock-fre.patch` | `230,174` | `6d0bf8757ace0ca98befd7e3803fb94a3d0d36a4c5e0e6386acead97895a9e17` | New `moe-cpu-pool{,-plan,-kernels}.{h,cu}` and `tests/test-moe-cpu-pool.cpp` (`0` non-ASCII) |
| `patches/0002-moe-cpu-pool-wire-64-KiB-mapped-doorbell-devremap-L2.patch` | `141,073` | `7372e74b67576bb50d83f6c40d3af97f8bce4061c347c5398c5736be34855213` | Wire doorbell, `devremap` L2-RAM split, fused `glu_q8`/`red_dst`, lifecycle (`0` added/removed non-ASCII; 1 pre-existing em-dash on context line) |

Zero hub-header changes (`include/llama.h`, `common/common.h`, `ggml/include/*.h`, `ggml-cuda/common.cuh`, `ggml-cuda/mmvq.cuh`, `ggml-cuda/ggml-cuda.h` untouched).

### Touched Files and Resulting `r635` Git Blobs

| Status | File | Blob on `r635` |
| --- | --- | --- |
| `M` | `ggml/src/ggml-cuda/ggml-cuda.cu` | `dbaab40b3495a680910297f18929a997f0a15bd3` |
| `M` | `ggml/src/ggml-cuda/mmvq-moe.cu` | `3e5b70786bf4abee29525d12c7417734e5caf256` |
| `M` | `ggml/src/ggml-cuda/mmvq.cu` | `6dff5b30dcae615b7e194c0dcf7a61778621deea` |
| `A` | `ggml/src/ggml-cuda/moe-cpu-pool-kernels.h` | `6aac796503c485396c657532d5c37189900d6c95` |
| `A` | `ggml/src/ggml-cuda/moe-cpu-pool-plan.h` | `515537c0325ff13a363864cbd0f496b13dc65ba2` |
| `A` | `ggml/src/ggml-cuda/moe-cpu-pool.cu` | `1b8adbaea23bd9a0a26b1b9a83a5368ca4b4279f` |
| `A` | `ggml/src/ggml-cuda/moe-cpu-pool.h` | `25cf25567f1b8bc0a593e8c8b7c6a5a8a1d33165` |
| `M` | `ggml/src/ggml-cuda/moe-expert-cache.cu` | `fcd0bd06bab58947d91ad763282dbde43c1ed3ae` |
| `M` | `ggml/src/ggml-cuda/moe-expert-cache.h` | `e6c917de891b5bb7efa78cff41bbd32b6f07e49b` |
| `M` | `tests/CMakeLists.txt` | `91dbcb2902269fdbee317366c9bf4e35bd2cc9dd` |
| `A` | `tests/test-moe-cpu-pool.cpp` | `5385179bd335c64860d757858d1fb610f001e87a` |

## Problem

When a MoE model overflows VRAM on a discrete GPU and the L1 expert cache suffers cold misses, fetching every missing expert over PCIe DMA saturates the H2D link and stalls decode. Conversely, naive CPU offload risks NVMe page faults on pageable RAM, slows down full-VRAM or high-hit-rate workloads, or loses to PCIe DMA when CPU quant throughput is comparable to the link.

## Architecture / Mechanism

- **Phase 1 (pure-C++ planner, lock-free pool, AVX2/scalar kernels)**:
  - Fixed per-device mapped doorbell control page strictly under 64 KiB (`57,984 B` reported at runtime; `MOE_CPU_POOL_MAX_JOBS=16`, `24 KiB` `x` buffer, `32 KiB` `out` buffer).
  - Lock-free SPSC worker ring pool with pure-C++17 deterministic planner and pageable-RAM commit headroom guard.
  - 5 quantized dot-product kernels (`Q4_K`, `Q6_K`, `Q8_0`, `IQ3_S`, `IQ2_S`) with isolated AVX2/FMA implementations and exact scalar fallbacks (`0` YMM leaks outside AVX2 functions).
- **Phase 2b (zero-copy L2-pinned-RAM reads, dormancy)**:
  - Packed 31-bit `cpu_ids_dev` encoding carries both logical expert id and L2 pinned RAM pool slot so CPU reads directly from L2 pinned RAM (`97.9%-99.9%` L2-RAM read rate on silicon).
  - Init dormancy on full-VRAM / high-residency models (`>= 99%`) and runtime dormancy when observed L1 hit rate stays `>= 99%` over `>= 1000` accesses.
- **Phase 3 (GPU `devremap`, fused `glu_q8`/`red_dst`, auto-calibration)**:
  - GPU-side `devremap` deterministically partitions L2-miss cold slots between PCIe DMA and the CPU pool according to `pcie_frac`.
  - Fused `glu_q8` and `red_dst` delegation on `n_tok=1` with fail-closed expert-id validation (`moe_cpu_id_resolve_glu_job()`).
  - Automatic online PCIe/CPU bandwidth calibration that shifts `pcie_frac` dynamically and stands down cleanly to DMA-only (`pcie_frac=1.00`) when CPU throughput is not faster than the PCIe link.

## Environment Variables & Kill Switch

| Variable | Default | Purpose |
| --- | --- | --- |
| `MOE_CPU_MISS_POOL` | `auto` | Mode selector: `0` = full legacy kill switch (zero overhead), `auto` = active on overflow with auto-calibration & dormancy, `1` = force ON on overflow (still dormant at 100% VRAM) |
| `MOE_CPU_MISS_POOL_DEVREMAP` | `1` (ON) | Enable GPU-side `devremap` deterministic L2-miss partitioning (`0` disables) |
| `MOE_CPU_MISS_POOL_L2_ONLY` | `1` (ON) | Restrict CPU reads to L2 pinned RAM pool to avoid pageable/NVMe page faults |
| `MOE_CPU_MISS_POOL_PCIE_FRAC` | auto-calibrated (`0.15` initial) | Explicit PCIe DMA share in `[0.0, 1.0]` (disables auto-calibration when set) |
| `MOE_CPU_MISS_POOL_THREADS` | `min(max_auto, max(1, cores - 1))` | Explicit CPU worker thread count |
| `MOE_CPU_MISS_POOL_MIN_COMMIT_MIB` | `2048` | Minimum OS pageable-RAM commit headroom floor (MiB) |

Note on defaults: whether `MOE_CPU_MISS_POOL` ships as `auto` (as in this patch) or opt-in (`0`) is the maintainer's call.

## Gate Collision Sweep

- Substring sweep of `scripts/gate-*.sh` for `MOE_CPU_MISS_POOL` and `moe_cpu_pool`: **`0` hits**.

## CPU-Only Verification Gates on `v20-9c6a37dab-r635`

- **Apply hygiene**: Forward (`0001`, `0002`) and reverse (`0002`, `0001`) `git apply --whitespace=error` exited **`RC=0`** on clean detached `base-r635` (`4f378c929`); `git diff --check 4f378c929..HEAD` exited **`RC=0`**.
- **Semantic rebase safety**: Inspected `r628` (`27ae2c7ea`) -> `r635` (`4f378c929`) delta in `moe-expert-cache.{cu,h}` (issue `#640`: `MOE_EXPERT_CACHE_MIN_MIB_PER_DEV` `2048 -> 64`, `moe_cache_explicit_small_budget()`, `!ggml_cuda_slab_plain_fallback()` guard in `alloc_all_locked()`). Zero interaction with CPU-POOL Phase 3 (`budget_bytes`, `slab`, `devremap`, `moe_cpu_pool_*` lifecycle). Replayed `0001` and `0002` cleanly with zero conflicts.
- **ROCm `clang++` compiles** (using `_rocm_sdk_core/lib/llvm/bin/clang++.exe`, exact `build.ninja` flags, no manual `-mavx2`):
  - `moe-cpu-pool.cu` (`gfx1201 --cuda-host-only -Werror -Wno-unused-parameter`): `RC=0`, `0` warnings; `llvm-nm -C` confirmed **`5/5` AVX2 kernels** emitted (`q4_K`, `q6_K`, `q8_0`, `iq3_s`, `iq2_s`); `llvm-objdump -d -C` confirmed **`YMM_LEAKS_OUTSIDE_AVX2=0`**.
  - `moe-cpu-pool.cu` (`gfx1100`, `gfx1151`, `gfx1201`, `-Werror -Wno-unused-parameter`): `RC=0`, `0` warnings on all 3 arches.
  - `mmvq-moe.cu` (`gfx1100`, `gfx1151`, `gfx1201`, `-Werror -Wno-unused-parameter`): `RC=0`, `0` warnings on all 3 arches.
  - `moe-expert-cache.cu` (`gfx1100`, `gfx1151`, `gfx1201`): `RC=0`, exact warning parity vs `base-r635` (`14` vs `14`, `+0` on all 3 arches).
  - `mmvq.cu` (`gfx1201`): `RC=0`, exact warning parity vs `base-r635` (`7639` vs `7639`, `+0`).
  - `ggml-cuda.cu` (`gfx1201`): `RC=0`, exact warning parity vs `base-r635` (`54` vs `54`, `+0`).
  - *(Without `-Wno-unused-parameter`, both `moe-cpu-pool.cu` and `mmvq-moe.cu` hit 1 pre-existing error in untouched `ggml/src/ggml-cuda/quantize-types.cuh:221`: unused parameter `cc`.)*
- **Standalone Host Unit Tests (`tests/test-moe-cpu-pool.cpp`)**:
  - MSVC 2022 `/std:c++17 /O2 /DNDEBUG /W4 /WX /EHsc /arch:AVX2`: compile `RC=0`, run `RC=0` (`avx2=ON`, `avx2_vs_scalar max_ulp=0` for all 5 formats, `vs_gpu_ref Q8_0_1blk=0 ULP`), `--falsify` `RC=1`.
  - MSVC 2022 `/arch:AVX2 /DMOE_CPU_POOL_FORCE_SCALAR`: compile `RC=0`, run `RC=0` (`avx2=SCALAR`).
  - MSVC 2022 `/arch:SSE2`: compile `RC=0`, run `RC=0` (`avx2=SCALAR`).
  - ROCm `clang++` `-std=c++17 -O2 -DNDEBUG -Wall -Wextra -Werror` (no `-mavx2`): compile `RC=0`, run `RC=0` (`avx2=ON`, `max_ulp=0` all 5 formats), `--falsify` `RC=1`.

## Real-Silicon Verification (Windows 11 / 2x Radeon AI PRO R9700, `gfx1201`)

*(Note: Real-silicon results below were measured on `r628` (`bin_r628_cpupool_ph3`) before the mechanical `r635` line-offset rebase. Linux ROCm 10.2 / `GGML_CUDA_SLAB=1` gates were not run on this Windows host.)*

- **GPU Backend Unit Tests (`HIP_VISIBLE_DEVICES=0`)**:
  - `test-backend-ops.exe test -b ROCm0 -o MUL_MAT_ID`: `RC=0` (`66.69s`).
  - `MOE_EXPERT_CACHE_SELFTEST=1 test-backend-ops.exe test -b ROCm0 -o ADD`: `RC=0` (`5.58s`).
- **13-Arm Same-Binary Real-Silicon Matrix** (all arms `gpu_timeouts=0`, `gpu_overflows=0`, `failed_flag=0`, `errs=0`, `raw_fb=0`, `rc=0`, `BAD_COUNT=0`):

| Arm | `PP` (t/s) | `TG` (t/s) | Delta vs OFF | `d/v_med/v_p90` (ms) | `h2d` | `jobs/batches` | `read MiB` | `cpu_gbs` | `us/job` | `l2_ram` (`%`) |
| --- | ---: | ---: | ---: | --- | ---: | --- | ---: | ---: | ---: | --- |
| `P1_1x_iq3s_nomtp_on` | `592.65` | `35.31` | `-2.3%` | `-` | `32.21` | `178/104` | `202.8` | `14.4` | `83.15` | `354/356 (99.4%)` |
| `P2_1x_iq3s_nomtp_off` | `612.79` | `36.14` | base | `-` | `32.72` | `0/0` | `0` | `0` | `0` | `-` |
| `P1b_1x_iq3s_nomtp_pcie0` | `603.48` | `31.41` | `-13.1%` | `-` | `31.09` | `4840/3521` | `5529.7` | `14.4` | `83.33` | `9675/9680 (99.9%)` |
| `P1c_1x_iq3s_nomtp_pcie05` | `603.91` | `31.31` | `-13.4%` | `-` | `31.05` | `3664/3343` | `4185.7` | `10.9` | `110.04` | `7257/7328 (99.0%)` |
| `P3_1x_iq3s_mtp_on` | `568.97` | **`39.77`** | **`+0.4%`** | `5.62/77.43/131.94` | `33.00` | `4183/2847` | `4735.3` | `14.3` | `83.24` | `8319/8366 (99.4%)` |
| `P4_1x_iq3s_mtp_off` | `564.91` | `39.62` | base | `5.24/78.68/143.85` | `36.39` | `0/0` | `0` | `0` | `0` | `-` |
| `P5_2x_q4km_layer_mtp_on` | `276.19` | `46.19` | `+0.2%` | `5.90/74.34/157.00` | `22.21` | `0/0` | `0` | `0` | `0` | `-` (dormant x2) |
| `P6_2x_q4km_layer_mtp_off` | `275.74` | `46.12` | base | `5.93/73.54/158.91` | `22.22` | `0/0` | `0` | `0` | `0` | `-` |
| `P5b_2x_q4km_layer_pcie0` | `269.16` | `42.92` | `-6.9%` | `6.13/75.68/149.77` | `18.40` | `5519/3400` | `9511.6` | `30.8` | `58.76` | `8972/9095 (98.6%)` |
| `P5c_2x_q4km_layer_pcie05` | `268.07` | **`46.44`** | **`+0.7%`** | `6.19/78.22/152.38` | `18.42` | `3468/2970` | `5970.7` | `23.5` | `76.82` | `5554/5652 (98.3%)` |
| `P7_1x_q4km_nomtp_on` | `382.76` | **`11.96`** | **`+9.0%`** | `-` | **`162.93`** | **`32823/21442`** | **`56677.6`** | **`29.2`** | **`61.92`** | `54063/55211 (97.9%)` |
| `P8_1x_q4km_nomtp_off` | `374.16` | `10.97` | base | `-` | `206.22` | `0/0` | `0` | `0` | `0` | `-` |
| `P9_2x_iq3s_full_vram_dormant` | `866.52` | `94.88` | ref | `5.87/28.71/29.17` | `-` | `0/0` | `0` | `0` | `0` | `-` (init dormant) |

- **Where CPU-POOL wins**:
  - `P7` (`1x Q4_K_M` No-MTP, default `AUTO`): **`+9.0%` TG** (`11.96 vs 10.97 t/s`), **`+2.3%` PP**, **`-21.0%` H2D** (`162.93 vs 206.22 MiB/tok`), offloading `32,823 jobs / 56,677.6 MiB @ 29.2 GB/s` (`pcie_frac=0.20`).
  - `P3` (`1x IQ3_S` MTP, default `AUTO`): **`+0.4%` TG** (`39.77 vs 39.62 t/s`), **`-11.9 ms` `v_p90`** (`131.94 vs 143.85 ms`), **`-9.3%` H2D** (`33.00 vs 36.39 MiB/tok`).
  - `P5c` (`2x Q4_K_M` layer MTP, `pcie_frac=0.50`): **`+0.7%` TG** (`46.44 vs 46.12 t/s`), **`-17.1%` H2D** (`18.42 vs 22.22 MiB/tok`).
- **Where `AUTO` cleanly stands down**:
  - `P1` (`1x IQ3_S` No-MTP): calibrated `pcie_frac=1.00` (`cpu=13.7 GB/s` vs `link=13.9 GB/s`), deferred stand-down cleanly (`-2.3%` TG vs `P2`, exact 3/3 SHA-256 parity).
  - `P5` (`2x Q4_K_M` layer MTP): both devices entered runtime dormancy (`100.00%` hit rate over 1000/1040 accesses, exact 3/3 SHA-256 parity).
  - `P9` (`2x IQ3_S` full VRAM): init dormancy (`0` `moe_cpu_pool:` lines, `id=48`, exact 3/3 SHA-256 parity).

## Advisory Notes (Non-Blocking)

- **Active-path numeric order**: Dormant and stand-down arms (`P1 == P2`, `P5 == P6`, `P9 == P3 ref`) are exact `3/3` SHA-256 bit-identical. Active CPU-offload arms use CPU AVX2 dot-product accumulation order rather than GPU reduction order, so active completions are coherent zero-NaN prose (`BAD_COUNT=0`) rather than always bit-identical to pure GPU execution.
- **Default mode**: Ships with `MOE_CPU_MISS_POOL=auto` (full kill switch `MOE_CPU_MISS_POOL=0`); opt-in vs default-auto is the maintainer's decision.
- **Forced low `pcie_frac` on parity-speed quant**: Forcing `pcie_frac=0` or `0.5` on `1x IQ3_S` No-MTP (`P1b`/`P1c`, where CPU ~ PCIe link speed) regresses TG by `-13.1%`/`-13.4%`; default `AUTO` avoids this by standing down to `pcie_frac=1.00`.
