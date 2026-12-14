# Bounded Banded Ping-Pong Async State Streaming + Compact 2-D Host Splice + Per-Device `ROCm_Host` / Win32 VMM Fixes (`r517`)

Base: `v19-8e821c729-r517` (canonical tree `8447a0230d2f99b8237ead959406c9b6977eec86`).
Patched tree (`git am --whitespace=error`): `f68bbe932f951cebe61a43f5deb8d06e8dcee577`.
Files touched: `src/llama-context.h`, `src/llama-state-pipe.cpp`, `src/llama-context.cpp`, `ggml/src/ggml-cuda/ggml-cuda.cu` (4 files, +750 / -269).

## Problem

1. **256 MiB hard refusal cliff (`llama_state_async_enabled`)**: `state_stage_dev_begin()` sized its per-device pinned regions to the entire flush `total`, so `LLAMA_STATE_ASYNC_MAX_MIB` (default 256) had to refuse any larger state to avoid pinning gigabytes. On hybrid models (`Qwen3.8-27B` is ~150 MiB GDN + ~34 KiB/tok KV; `Qwen4-35B-A3B` is ~63 MiB + ~12 KiB/tok), every real long-context slot save/restore (> ~3K tokens on 27B, > ~16K on 35B-A3B) fell off the cliff into synchronous per-tensor fallback.
2. **Per-row `llama_state_copy_piece` vector materialization**: `flush_async()` expanded every slice row into a flat `std::vector<llama_state_copy_piece>`. On a 36K-token 27B slot (1,355 MiB), that allocated and iterated **2,324,672 structs (~56 MiB)** per save/restore (~13M structs / ~310 MiB at 200K), plus spawned/joined `std::thread` per group (up to 48 OS thread spawns across bands).
3. **Two latent multi-GPU / Win32 VMM bugs uncovered under `--kv-window` + `-sm tensor`**:
   - `ggml_backend_cuda_host_buffer_type_alloc_buffer()` (and `ggml_cuda_pin_chunk()`) did not call `ggml_cuda_set_device()` before `cudaMallocHost()`, so `ROCm_Host` on `ROCm1` was allocated on device 0 instead of device 1. Under Windows WDDM/HIP, a tight 1-D `hipMemcpyAsync` from device 1's owner-only `--kv-window` VMM region into device 0-owned `reg[1]` aborted with `hipErrorLaunchFailure`.
   - On `qwen4exp` (`Qwen4-35B-A3B`) with `--kv-window` + `-sm tensor`, mirrored `cache_idx` restore writes device 0's `reg[0]` to device 1's VMM region, hitting the same WDDM foreign-device pinned-pointer abort on device 1.

## Design

- **Bounded banded ping-pong streaming (`src/llama-context.cpp`, `src/llama-state-pipe.cpp`, `src/llama-context.h`)**:
  - `state_stage_dev_begin(..., bool alloc_regions = true)` separates plan/reader resolution from pinned allocation when `total > max_bytes`.
  - `llama_state_build_bands()` bounds every device's per-slot need to `dev_cap = max(1 MiB, max_bytes / (n_slots * n_dev))`, splitting oversized individual slices along `n_rows` (or 64-byte-aligned 1-D chunks if a single row exceeds `dev_cap`). Total pinned footprint stays strictly `<= LLAMA_STATE_ASYNC_MAX_MIB` for arbitrary multi-GiB states.
  - Multi-band save and restore both use 2-slot ping-pong double buffering when all participating backends support events (`state_pipe_event`), reusing the existing `n_state_pipe_events = 8` array (`0..3` for slot 0, `4..7` for slot 1 on save; `0`/`1` on restore) with zero extra events and zero range aliasing, falling back cleanly to `n_slots = 1` + per-band sync on eventless backends (e.g. CPU).
  - States `<= max_bytes` remain single-band (`n_slots = 1`, `n_grp <= 8`), keeping existing small-checkpoint behavior intact.
  - Diagnostic kill-switch: `LLAMA_STATE_BANDED=0` (default `1`) restores the pre-change refusal above `LLAMA_STATE_ASYNC_MAX_MIB` for direct A/B comparison.
- **Zero-allocation compact 2-D host splice (`llama_state_copy_slice` + `llama_state_copy_pool`)**:
  - Replaces the per-row `pcs` vector (~2.32M structs -> ~832 structs, L1-resident), collapses contiguous slices to 1-D runs, partitions byte ranges across threads on whole-row / 64-byte boundaries, emits one `_mm_sfence()` per worker batch, and spawns `(n_threads - 1)` workers once per `flush_async()` (zero global threads; `LLAMA_STATE_COPY_THREADS=0` keeps single-threaded plain `memcpy` for the `copy0` gate arm; default remains `2`).
- **Per-device `ROCm_Host` device binding & Win32 VMM foreign-pointer bounce (`ggml/src/ggml-cuda/ggml-cuda.cu`)**:
  - Stores `&dev_ids[device]` in `bufts[device].context` and calls `ggml_cuda_set_device()` before `cudaMallocHost()` in `ggml_backend_cuda_host_buffer_type_alloc_buffer()` and `ggml_cuda_pin_chunk()` (cross-platform).
  - Under `#if defined(_WIN32) && defined(GGML_USE_HIP)`, bounces foreign-device pinned pointers on `ctx->vmm_region != nullptr` buffers through `ggml_cuda_pin_chunk(ctx->device)` across all 4 VMM transfer paths (`set`, `get`, `rows_from_host`, `rows_to_host`). Linux builds are unaffected.

## Verification (2x Radeon AI PRO R9700 `gfx1201`, Windows 11 WDDM, ROCm 10.0, Clang 23)

All arms verified byte-identical 64-token greedy output SHA-256 (`--temp 0 --seed 42`) against `LLAMA_STATE_ASYNC=0` (`sync`) with real prompt-cache restore (`prompt_n <= 14`).

### 1. `Qwen3.8-27B-Q4_K_M`, 2G `-sm tensor`, 36.3K tokens (1,357 MiB state, `<= 256 MiB` pinned)

| Arm | Warm Save (`state get` / `update`) | Restore (`load` / `update`) | Round-Trip (`Save + Restore`) | Pinned Staging | 64-tok Greedy SHA (C1 / C2) |
| :--- | ---: | ---: | ---: | ---: | :--- |
| `r517` default (`LLAMA_STATE_BANDED=0` / sync) | ~427 ms / 442.0 ms | 255.5 ms / 284.9 ms | **682.5 ms** | 160 MiB (ckpts) | `f3b1de5f2c4e` / `cd33cae75b5a` |
| `r517` raised (`MAX_MIB=2048`, 1 band) | 173.9 ms / 193.3 ms | 163.5 ms / 188.5 ms | 337.5 ms | **1,376 MiB** | `f3b1de5f2c4e` / `cd33cae75b5a` |
| **New default (`BANDED=1`, `T=2`, `MAX_MIB=256`)** | **171.5 ms / 190.0 ms (2.33x)** | **139.3 ms / 164.3 ms (1.83x)** | **310.8 ms (2.20x)** | **256 MiB** | `f3b1de5f2c4e` / `cd33cae75b5a` |
| **New (`BANDED=1`, `T=4`, `MAX_MIB=256`)** | **108.6 ms / 128.0 ms (3.45x)** | **106.0 ms / 122.6 ms (2.41x)** | **216.1 ms (3.16x)** | **256 MiB** | `f3b1de5f2c4e` / `cd33cae75b5a` |
| Stress (`MAX_MIB=16`, 276 bands, 1,088 slices) | 229.7 ms / 234.1 ms | 159.0 ms / 186.5 ms | 388.7 ms | **32 MiB** (16M max_need) | `f3b1de5f2c4e` / `cd33cae75b5a` |

Note: `state get` enqueue overhead dropped from 13.63 ms (`r517` 2048M, 2.32M `pcs`) to **0.73 ms** (~19x faster); cold save A dropped from 438.8 ms (`r517` default) / 410.2 ms (`r517` 2048M) to **226.2 ms** (`T=2`) / **162.2 ms** (`T=4`).

### 2. `Qwen3.8-27B-Q4_K_M`, 2G `-sm tensor`, 61.0K tokens (2,179.1 MiB state, 18 bands, `<= 256 MiB` pinned)

| Arm | Cold Save (`update`) | Warm Save (`state get` / `update`) | Warm Restore (`load` / `update`) | Round-Trip | 64-tok Greedy SHA (C1 / C2) |
| :--- | ---: | ---: | ---: | ---: | :--- |
| `LLAMA_STATE_BANDED=0` (sync) | 805.0 ms | ~821 ms / 837.3 ms | 372.7 ms / 403.5 ms | **1,193.3 ms** | `8dd5f17f552e` / `77af151a5bb6` |
| **New default (`T=2`)** | **326.9 ms (2.46x)** | **264.8 ms / 286.3 ms (3.10x)** | **226.7 ms / 256.6 ms (1.64x)** | **491.5 ms (2.43x)** | `8dd5f17f552e` / `77af151a5bb6` |
| **New (`T=4`)** | **228.0 ms (3.53x)** | **183.2 ms / 203.9 ms (4.48x)** | **172.9 ms / 195.4 ms (2.12x)** | **356.0 ms (3.35x)** | `8dd5f17f552e` / `77af151a5bb6` |

### 3. Additional Gate Matrices (All Byte-Identical to `LLAMA_STATE_ASYNC=0`)

- **1G single-GPU (`27B`, `ROCm0`, 807.1 MiB, 7 bands @ 256M & 121 bands @ 16M + `copy0`)**: all 4 arms (`sync`, `banded_256m`, `banded_16m`, `copy0`) exact `sha=3ad0234c6ae7` (`pn=14`); restore `103.8 ms -> 55.7 ms` (**1.86x**, 14.5 GiB/s).
- **2G `-sm layer` (`27B`, 807.1 MiB, 7 bands @ 256M & 121 bands @ 16M)**: all 3 arms exact `sha=3ad0234c6ae7` (`pn=14`); restore `94.5 ms -> 53.5 ms` (**1.77x**, 15.1 GiB/s).
- **2G `-sm tensor` + `--kv-window 4096` (`27B`, 807.1 MiB, issue #313 windowed-KV gate)**: `sync`, `read1` (`ASYNC_READ=0`), `banded_256m` all exact `sha=3ad0234c6ae7` (`pn=14`); cold save `290.5 -> 159.4 ms` (**1.82x**), restore `178.6 -> 97.6 ms` (**1.83x**), saveB+restoreA `284.7 -> 125.9 ms` (**2.26x**).
- **2G `-sm tensor` `Qwen4-35B-A3B-Q4_K_M` (`qwen4exp`, 486.8 MiB, resident)**: `sync`, `banded_off` (`0` multi-band copies), `banded_256m` all exact `sha=3e7a2a240d00` (`pn=14`); restore `115.5 -> 58.4 ms` (**1.98x**), saveB+restoreA `168.3 -> 69.4 ms` (**2.42x**).
- **2G `-sm tensor` `Qwen4-35B-A3B-Q4_K_M` + `--kv-window 4096` (mirrored `cache_idx` VMM)**: `sync`, `banded_256m`, `banded_16m` all exact `sha=88b386efe1a6` (`pn=14`); saveB+restoreA `181.0 -> 107.5 ms` (**1.68x**).
- **Cross-compile (`gfx1100`, `gfx1151`, `gfx1201`)**: `ggml-cuda.cu` compiled cleanly (`rc=0`, 0 code warnings on all 3 targets).

## Suggested Doc Updates

- `ENVIRONMENT.md` (existing `LLAMA_STATE_ASYNC_MAX_MIB` row): update description to note that states above `LLAMA_STATE_ASYNC_MAX_MIB` now stream in bounded ping-pong bands within that pinned ceiling unless `LLAMA_STATE_BANDED=0`.
- `DIAGNOSTIC.md` (beside `LLAMA_STATE_ASYNC` / `LLAMA_STATE_ASYNC_READ`): add `LLAMA_STATE_BANDED` (default **on**, kill-switch: `0` restores the pre-banded hard refusal above `LLAMA_STATE_ASYNC_MAX_MIB` for A/B comparison).
