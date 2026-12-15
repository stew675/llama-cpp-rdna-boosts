# Win32/WDDM: Multi-GPU Shared-Memory Accounting and Live TDR Headroom Guards for MoE Host Pool, Bounce, and Span Rings

Follow-up bugfix to PR #484 (`v19-8e821c729-r493`).

- **Target baseline**: `v20-8e821c729-r535` (`2e69f90e`, canonical tree `2c85882f1d818ce5844432949b2b2c53526c0cb0`, llama.cpp fork point `8e821c729`).
- **Scope**: Two files (`ggml/src/ggml-cuda/wddm-mem.cu` in block `0007`, `ggml/src/ggml-cuda/moe-expert-cache.cu` in block `0008`).
  - All WDDM/D3DKMT accounting, `win32_extra_slab_mib()`, and live headroom checks are guarded by `#if defined(_WIN32) && defined(GGML_USE_HIP)`.
  - A small set of platform-independent ring-bookkeeping improvements in `moe-expert-cache.cu` also compiles on Linux/CUDA: updating `bounce_t::seq` on reuse, `bounce_drain_oldest_locked()` reusing existing non-empty bounce rings when `g_pinned_off` is latched mid-run, `span_buf_t::raw_bytes` and `span_buf_t::reading` (preventing `span_buf_acquire` from waiting on a buffer still being filled by `pf_read_pool` and draining in-flight batches on error), preferring already-fitting entries in `span_buf_acquire`, deferring `g_span_used` increment until allocation succeeds, and moving `device_guard pdg(t.device)` ahead of `pool_clamp_slots_to_ram()` in `table_pool_locked()`.
- **Test hardware**: Windows 11 (26300), 2× AMD Radeon AI PRO R9700 (`gfx1201`, 32 GiB VRAM each, 31,681 MiB WDDM `LOCAL.Budget`), 64 GiB RAM (`64,900 MiB` `TotalPhys`), ROCm `10.0.3688.0` (`amdhip64_7.dll` TheRock).
- **Acknowledgements**: Thanks to `@stew675` for maintaining this repository on personal time and for folding PR #484 in `r493`. PR #484 solved the single-GPU low-pressure WDDM TDR case, but left three gaps under multi-GPU / high external shared-memory pressure (e.g., large `--kv-attendance-pool` mirrors or local VRAM overflow on one card). This PR closes those gaps in a focused bugfix.

---

## Root Causes & Fixes

### 1. Multi-GPU WDDM shared-memory blind spot (`ggml/src/ggml-cuda/wddm-mem.cu`)
- Direct D3DKMT hardware probing on 2× R9700 established two distinct WDDM accounting rules:
  1. `hipHostMalloc` (both `flags=0` and `flags=3`) mirrors identically onto **every** discrete adapter's `VMI.NON_LOCAL` and `seg.Aperture`.
  2. Dedicated VRAM overflow (`VMI.LOCAL.CurrentUsage > VMI.LOCAL.Budget`, e.g., GPU 0 holding `41,110 MiB` on a `32,624 MiB` card under `-sm layer -ncmoe 18`) is demoted to SYSMEM and appears **only** in the overflowing adapter's `VMI.LOCAL` and `seg.Aperture` — not in `VMI.NON_LOCAL` and not on peer adapters (`GPU 0: LOCAL 35,163/31,681, seg.Aperture 2,991 MiB`; `GPU 1: seg.Aperture 2 MiB` during a `35,000 MiB` `hipMalloc+hipMemset` probe on GPU 0).
- Because `ggml_hip_win_shared_mem_budget()` previously queried only `hipGetDevice()`'s LUID, GPU 1 could not see GPU 0's `~9.4 GiB` of SYSMEM-spilled VRAM and allowed GPU 1's pinned host pool to push total SYSMEM past the empirical `22.26 GiB` WDDM TDR cliff.
- **Fix**: Walk all visible discrete HIP adapters (deduplicated by `LUID`, skipping `prop.integrated != 0`), separate mirrored pinned/shared usage from per-adapter local VRAM overflow:
  - `vram_spill_d = max(0, VMI.LOCAL.CurrentUsage - VMI.LOCAL.Budget)`
  - `base_shared = max_d(max(ap_res_d - vram_spill_d, vmi_nonlocal_d))`
  - `resident = max(max_ap_res, base_shared + sum_d(vram_spill_d))`
  - Reduces identically to single-adapter `max(ap_res, vmi_nonlocal)` on non-overflowing 1-GPU systems, never double-counts in-process or cross-process `hipHostMalloc`, and accounts for VRAM overflow on any discrete GPU.
  - Paired with `win32_extra_slab_mib()` (`sum_d(slab_d) - max_d(slab_d)`) in `moe-expert-cache.cu` so multi-GPU `GGML_CUDA_SLAB=1` with asymmetric slab sizes is not double-counted against the new multi-adapter `max_d` scan.

### 2. Proportional-only 30% margin collapses under high external shared usage (`ggml/src/ggml-cuda/moe-expert-cache.cu::pool_ram_cap_locked`)
- On a 64 GiB host, `D3DKMT NON_LOCAL AvailableForReservation` is `24,002 MiB` (`23.44 GiB`), while the empirical TDR cliff measured in PR #484 is `22.26 GiB` (`22,794 MiB`, `1.18 GiB` below `AvailableForReservation`), and MoE's own pinned bounce/span rings plus ROCm/DWM staging consume another `~1.3–2.5 GiB`.
- When external shared usage is already high (e.g., `~18 GiB` resident from a 1M-context `--kv-attendance-pool` mirror + runtime overhead), the previous formula `70% of (24,002 - 18,000) = 4,200 MiB` left only `~1,800 MiB` below `AvailableForReservation` (`~600 MiB` below the `22.26 GiB` cliff), so subsequent bounce/span ring allocations still tripped TDR.
- **Fix**: Deduct a fixed reserve `reserve_mib = min(ceiling_mib / 5, 4096)` (`4,096 MiB` on a 64 GiB host) **before** scaling by `MOE_HOST_POOL_WIN32_SHM_PCT` (default `70%`, `0` disables).

### 3. Unguarded late pinned allocations (`table_pool_locked`, `bounce_acquire`, `span_buf_ensure` / `span_buf_acquire`)
- Even when `pool_ram_cap_locked()` clamped the initial pool plan to `0 MiB`, three downstream call sites still called `cudaHostAlloc` without checking live WDDM headroom:
  1. `table_pool_locked()` (auto-sized pool including the 1-slot floor),
  2. `bounce_acquire()` (grow-on-demand per-table bounce ring),
  3. `span_buf_ensure()` / `span_buf_acquire()` (grow-on-demand coalesced prefill span ring).
- **Fix**: Add `win32_wddm_pin_headroom_ok(need_bytes, ...)` enforcing a live hard ceiling `ceiling_mib - min(ceiling_mib / 8, 2560)` (`21,442 MiB = 20.94 GiB` on a 64 GiB host, `1,352 MiB` / `1.32 GiB` below the `22.26 GiB` cliff; disabled when `MOE_HOST_POOL_WIN32_SHM_PCT=0`), with a 50 ms cache applied strictly to recent refusals so burst stalls do not hammer D3DKMT under `g_mutex` while any allowed allocation still queries fresh:
  - **`table_pool_locked()`**: Places `device_guard pdg(t.device)` ahead of `pool_clamp_slots_to_ram()`, skips auto-sized pool allocation cleanly when `res + need > hard_ceil` without calling `cudaGetLastError()` or printing a duplicate `cudaHostAlloc` error, and sets `g_pinned_off_why = "Windows WDDM non-local safety ceiling (MOE_HOST_POOL_WIN32_SHM_PCT)"` so exit reporting attributes the cutoff accurately. Explicit `-lme` / `MOE_HOST_POOL_MIB` budgets remain honoured with an updated warning that accounts for `res_mib` and `hard_ceil`.
  - **`bounce_acquire()`**: Updates `seq` on every reuse and adds `bounce_drain_oldest_locked(t)`. When `g_pinned_off` is latched mid-run or `res + host_bytes > hard_ceil` and `!t.bounce.empty()`, drains and reuses the oldest busy entry instead of failing (`table_has_fill_source_locked` contract preserved); only latches `g_pinned_off` (with `g_pinned_off_why`) when `t.bounce.empty()`.
  - **`span_buf_ensure()` / `span_buf_acquire()` / `pf_read_spans_locked()`**: Tracks `raw_bytes` and `reading` (background host-read ownership in `pf_read_spans_locked` where `ev` is not yet recorded). `span_buf_acquire` skips `reading` entries in both idle and drain paths (returning `nullptr` without latching `g_span_off` if every existing entry is actively reading, while `pf_read_spans_locked` drains `inflight.front()` and retries), prefers already-fitting idle or GPU-copying entries across the full ring before growing/reallocating, and refuses any new `cudaHostAlloc` once `res + max(net_need, 1) > hard_ceil` cleanly (`g_span_off = true` without incrementing `g_span_used`).

---

## Verification (2× R9700, Win11 WDDM, ROCm 10.0.3688.0)

Note: `wddm-mem.cu` and `moe-expert-cache.cu` are byte-identical between `v19-8e821c729-r532` (compiled binary used for hardware verification) and `v20-8e821c729-r535` (patch target).

### 1. Exact Greedy Output Parity & Live Guard Firing — `Qwen4-35B-A3B-Q4_K_M`
Command: `llama-cli -ncmoe 32 -sm tensor -ngl 999 -c 4096 -b 512 -ub 512 -fa on --temp 0 --seed 1 -n 48 --single-turn --no-warmup --no-display-prompt -v`, `MOE_EXPERT_CACHE_MIB=2048`, needle prompt (`EAGLE-9941`). External pinned pressure held via a separate `hipHostMalloc(..., flags=3)` allocation (`PinHolder`).

| Case | External Pin | `pool_ram_cap_locked` | Pinned Pool | Guard Triggered | Result | Greedy SHA256 | Needle |
| --- | ---: | ---: | ---: | --- | --- | --- | --- |
| `A0_REF_PIN0` (`PIN=0`) | 0 MiB | disabled | 0.0 MiB | — | `rc=0` (44.0 s) | `8a9f404cfc91cb96` | `EAGLE-9941` HIT |
| `A1_PIN1_CLEAN` (`PIN=1`) | 0 MiB | 13,679 MiB (`res=364`) | 13,662.0 MiB (`h=0.8932`) | none | `rc=0` (26.8 s) | `8a9f404cfc91cb96` | `EAGLE-9941` HIT |
| `A2_PIN1_HOLD18200` (`PIN=1`) | 18,200 MiB | 935 MiB (`res=18,570`) | 918.0 MiB | `bounce_acquire` reuse @ `21,453 > 21,442` | `rc=0` (46.5 s, 0 TDR) | `8a9f404cfc91cb96` | `EAGLE-9941` HIT |
| `A3_PIN1_HOLD19600` (`PIN=1`) | 19,600 MiB | 0.0 MiB (`res=19,970`) | 54.0 MiB (1-slot floor) | `bounce_acquire` reuse @ `21,486 > 21,442` | `rc=0` (50.4 s, 0 TDR) | `8a9f404cfc91cb96` | `EAGLE-9941` HIT |
| `A4_PIN1_HOLD21100` (`PIN=1`) | 21,100 MiB | 0.0 MiB (`res=21,470`) | 0.0 MiB | `table_pool_locked` cutoff @ `21,470 + 0.6 > 21,442`, clean `g_pinned_off_why` at exit | `rc=0` (25.4 s, 0 TDR) | `8a9f404cfc91cb96` | `EAGLE-9941` HIT |

All 5 cases match **bit-exact** (`8a9f404cfc91cb96`) with zero TDR and zero contradictory/duplicate allocation warnings.

### 2. Exact Greedy Parity & Speed Under Pressure — `Qwen3.8-Flash-Next-Q4_K_M` (110.96 GiB)
Command: `llama-cli -ncmoe 18 -sm tensor -lzm on -ngl 99 -fa on --temp 0 --seed 1 -n 48`.

| Case | External Pin | `pool_ram_cap_locked` | Pinned Pool | `tg` (t/s) | Result | Stripped Greedy SHA256 |
| --- | ---: | ---: | ---: | ---: | --- | --- |
| `T1a_PIN0` | 0 MiB | disabled | 0.0 MiB | 4.64 | `rc=0` | `af2ec85096818cd4` |
| `T1b_PIN1` | 0 MiB | 13,134 MiB (`res=1,142`) | 13,129.1 MiB | 9.64 (+2.08×) | `rc=0` | `af2ec85096818cd4` |
| `T2_HOLD18500` | 18,500 MiB | 181 MiB (`res=19,647`) | 170.5 MiB | 4.68 | `rc=0` (0 TDR) | `af2ec85096818cd4` |
| `T5_OPT_OUT` (`WIN32_SHM_PCT=0`) | 0 MiB | disabled | — | — | **CRASH** `rc=3221226505` (`ROCm error: unspecified launch failure`, TDR reproduced) | — |

### 3. Real 1M-Context 8-Slot `--kv-attendance-pool` Pressure — `Qwen3.8-Flash-Next-Q4_K_M` (`llama-server`)
- **`T4a` (GPU 0 VRAM overflow + 13,056 MiB 1M KV mirror, `-sm layer -ncmoe 18 -c 1048576 -np 8`)**:
  - Before `wddm-mem.cu` multi-adapter fix: GPU 1 saw only its own adapter and tripped WDDM TDR.
  - After fix: `pool_ram_cap_locked` reported **`26,385 MiB in shared use`** (catching GPU 0's `~9.4 GiB` VRAM overflow + `13,056 MiB` KV mirror), clamped pool cap to `0.0 MiB`, and `table_pool_locked` skipped the 1.1 MiB floor cleanly (`0.0 MiB` pinned, zero MoE TDR).
- **`T4b` (Balanced `-sm layer -ts 2,3 -ncmoe 18 -c 1048576 -np 8 --kv-attendance-pool on -lzm on -kvu -fa on -fit off -ctk q8_0 -ctv q8_0`, `MOE_HOST_POOL_PIN=1`, `GGML_CUDA_DISABLE_GRAPHS=1`)**:
  - Server booted ready in `74.9 s`; `pool_ram_cap_locked` reserved `4,096 MiB` and capped pool at `1,287.0 MiB` (`18,067 MiB` resident).
  - With the span ring reusing already-large-enough entries instead of growing past `hard_ceil`, prefill/decode ran cleanly at **`pp=18.73 t/s`, `tg=6.36 t/s`** with **zero TDR** and exact needle recall (`EAGLE-9941` HIT).
  - *(Why `GGML_CUDA_DISABLE_GRAPHS=1` was set on `T4b`: stock `r532` has a separate pre-existing decode corruption bug on 2-GPU `-sm layer` + `MOE_HOST_POOL_PIN=1` + HIP Graphs even when zero WDDM guards trigger; tracked separately.)*

### 4. Static & Patch Hygiene Gates (Against `v20-8e821c729-r535`)
- Reconstructed exact `v20-8e821c729-r535` tree (`2c85882f1d818ce5844432949b2b2c53526c0cb0`), applied patch via `git am --whitespace=error` with 0 fuzz / 0 warnings.
- `scripts/check-system-headers.py --diff-from r535`: `OK` (2 files, 571 inserted lines).
- `scripts/check-windows-portability.sh --diff-from r535`: `OK` (2 files, 0 findings).
- `scripts/check-windows-paths.sh`: 0 findings.
- Compiled `wddm-mem.cu` and `moe-expert-cache.cu` for `gfx1201` on Windows HIP with 0 new warnings.

---

## Explicitly Untested Paths
- **Linux / CUDA**: Not compiled or tested on Linux/CUDA hardware (WDDM guards are compiled out under `#if defined(_WIN32) && defined(GGML_USE_HIP)`; the small platform-independent ring-bookkeeping edits in `moe-expert-cache.cu` were verified by static header/portability scans only).
- **Windows single-GPU APU (`gfx1151`), `pf_read_spans_locked` GTT prefill path, and RDNA3 (`gfx1100`)**: Not tested on hardware; integrated adapters (`prop.integrated != 0`) are excluded from discrete `vram_spill` aggregation, and `span_buf_t::reading` was added specifically to preserve `pf_read_spans_locked` concurrent-read safety.
- **`GGML_CUDA_SLAB=1` on Windows**: Not tested live (disabled by default on Windows HIP since `r493`).
