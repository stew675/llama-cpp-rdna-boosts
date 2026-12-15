Follow-up bugfix to PR #484 (`v19-8e821c729-r493`).

First, thank you `@stew675` for maintaining this repository on your personal time and for folding PR #484 in `r493`. Earlier PR #484 resolved the single-GPU low-pressure Windows WDDM TDR crash, but testing under 2x R9700 + high shared-memory pressure (large `--kv-attendance-pool` mirrors and single-card local VRAM overflow) exposed three remaining gaps that still trip WDDM TDR (`ROCm error: unspecified launch failure`). This PR addresses only those WDDM TDR gaps as a focused bugfix against `v20-8e821c729-r535`.

### Root Causes & Fixes
1. **Multi-GPU WDDM shared-memory blind spot (`ggml/src/ggml-cuda/wddm-mem.cu`, block `0007`)**:
   - Hardware D3DKMT probing on 2x R9700 showed that `hipHostMalloc` mirrors identically on all discrete adapters (`VMI.NON_LOCAL` + `seg.Aperture`), whereas dedicated VRAM overflow (`VMI.LOCAL.CurrentUsage > VMI.LOCAL.Budget`) demoted to SYSMEM appears **only** on the overflowing adapter (`VMI.LOCAL` and `seg.Aperture`), not in `VMI.NON_LOCAL` and not on peer adapters.
   - `ggml_hip_win_shared_mem_budget()` previously queried only `hipGetDevice()`'s LUID, so GPU 1 missed GPU 0's ~9.4 GiB SYSMEM spill under `-sm layer -ncmoe 18` and pushed total SYSMEM past the 22.26 GiB TDR cliff.
   - **Fix**: Walk all visible discrete HIP adapters (deduplicated by `LUID`, skipping `prop.integrated != 0`), separate `base_shared = max_d(max(ap_res_d - vram_spill_d, vmi_nonlocal_d))` from `total_vram_spill = sum_d(vram_spill_d)`, and return `max(max_ap_res, base_shared + total_vram_spill)`. Paired with `win32_extra_slab_mib()` (`sum_d(slab_d) - max_d(slab_d)`) in `moe-expert-cache.cu` to avoid double-counting asymmetric slabs under `GGML_CUDA_SLAB=1`.
2. **Proportional-only 30% margin collapses under high external shared usage (`moe-expert-cache.cu::pool_ram_cap_locked`, block `0008`)**:
   - On a 64 GiB host, `AvailableForReservation` is `24,002 MiB` (`23.44 GiB`) while the empirical TDR cliff is `22.26 GiB` (`1.18 GiB` below), and MoE bounce/span rings + ROCm/DWM staging consume another ~1.3–2.5 GiB. At ~18 GiB external shared usage, `70% of (24,002 - 18,000)` left insufficient room below the cliff.
   - **Fix**: Deduct `reserve_mib = min(ceiling_mib / 5, 4096)` (`4,096 MiB` on 64 GiB host) **before** scaling by `MOE_HOST_POOL_WIN32_SHM_PCT` (default `70`, `0` disables).
3. **Unguarded late pinned allocations (`table_pool_locked`, `bounce_acquire`, `span_buf_ensure` / `span_buf_acquire`, `pf_read_spans_locked`)**:
   - Added `win32_wddm_pin_headroom_ok()` enforcing a live hard ceiling `ceiling_mib - min(ceiling_mib / 8, 2560)` (`21,442 MiB`, `1,352 MiB` / `1.32 GiB` below the `22.26 GiB` cliff; 50 ms cache on recent refusals only, fresh D3DKMT query before any allowed allocation; `MOE_HOST_POOL_WIN32_SHM_PCT=0` disables):
     - `table_pool_locked`: moves `device_guard pdg(t.device)` ahead of `pool_clamp_slots_to_ram()`, cleanly skips auto-sized pool allocation above `hard_ceil` without spurious `cudaGetLastError()` or duplicate `cudaHostAlloc` warnings, and sets `g_pinned_off_why = "Windows WDDM non-local safety ceiling (MOE_HOST_POOL_WIN32_SHM_PCT)"` (explicit `-lme` / `MOE_HOST_POOL_MIB` budgets remain honoured with an updated warning).
     - `bounce_acquire`: adds `bounce_drain_oldest_locked()` so non-empty bounce rings drain and reuse their oldest entry when `g_pinned_off` latches mid-run or headroom is tight (preserving `table_has_fill_source_locked`); only latches `g_pinned_off` when `t.bounce.empty()`.
     - `span_buf_ensure` / `span_buf_acquire` / `pf_read_spans_locked`: tracks `raw_bytes` and `reading` (so `span_buf_acquire` never waits on an unrecorded event of a buffer actively being filled by `pf_read_pool`), prefers already-fitting idle/GPU-copying entries across the full ring before growing, refuses growth/realloc above `hard_ceil` without incrementing `g_span_used`, and drains remaining `inflight` batches on error.

### Verification (Windows 11, 2x R9700 `gfx1201`, 64 GiB RAM, ROCm `10.0.3688.0`)
- **`Qwen4-35B-A3B-Q4_K_M`** (`-ncmoe 32 -sm tensor`, `MOE_EXPERT_CACHE_MIB=2048`): 5 arms (`PIN=0`, `PIN=1`, external `18,200 MiB`, `19,600 MiB`, `21,100 MiB`) all exited `rc=0` with **0 TDR**, live `bounce_acquire` reuse (`A2`/`A3`) and `table_pool_locked` cutoff + clean `g_pinned_off_why` (`A4`), and **bit-exact greedy output** across all 5 arms (`sha256=8a9f404cfc91cb96`, `EAGLE-9941` HIT).
- **`Qwen3.8-Flash-Next-Q4_K_M` (110.96 GiB)** (`-ncmoe 18 -sm tensor -lzm on`): `PIN=0` (`4.64 t/s`), `PIN=1` (`9.64 t/s`, +2.08x), and `18,500 MiB` external pin (`4.68 t/s`, 0 TDR) all matched bit-exact (`sha256=af2ec85096818cd4`); `MOE_HOST_POOL_WIN32_SHM_PCT=0` reproduced the exact TDR crash (`rc=3221226505`, `unspecified launch failure`).
- **Real 1M-context 8-slot `--kv-attendance-pool` pressure (`Qwen3.8-Flash-Next-Q4_K_M`, `llama-server`)**:
  - `T4a` (`-sm layer -ncmoe 18`, GPU 0 VRAM overflow + 13,056 MiB KV mirror): `pool_ram_cap_locked` saw `26,385 MiB in shared use` and skipped `cudaHostAlloc` cleanly (`0.0 MiB` pinned, 0 MoE TDR).
  - `T4b` (`-sm layer -ts 2,3 -ncmoe 18 -c 1048576 -np 8`, `GGML_CUDA_DISABLE_GRAPHS=1`): booted ready in `74.9 s`, `pp=18.73 t/s`, `tg=6.36 t/s`, 0 TDR, `EAGLE-9941` HIT *(note: `GGML_CUDA_DISABLE_GRAPHS=1` was set to isolate a separate pre-existing 2-GPU `-sm layer` + HIP Graph decode bug reproducible on stock `r532`)*.
- **Hygiene against `v20-8e821c729-r535`** (canonical tree `2c85882f1d818ce5844432949b2b2c53526c0cb0`): `git am --whitespace=error` clean (0 fuzz), `check-system-headers.py` OK, `check-windows-portability.sh` OK, `check-windows-paths.sh` 0 findings, 0 new warnings on `gfx1201`.

### Scope & Untested Paths
- All WDDM/D3DKMT guards are under `#if defined(_WIN32) && defined(GGML_USE_HIP)`; a small set of platform-independent ring-bookkeeping edits (`bounce_t::seq` reuse update, `bounce_drain_oldest_locked`, `span_buf_t::raw_bytes`/`reading`, `span_buf_acquire` reuse preference, `device_guard` placement) also compiles on Linux/CUDA.
- **Not tested on hardware**: Linux/CUDA builds, Windows APU (`gfx1151`) / `pf_read_spans_locked` GTT prefill path, RDNA3 (`gfx1100`), and `GGML_CUDA_SLAB=1` on Windows.

Full patch and measurements are in `wip/fix-moe-wddm-tdr-headroom-r535/README.md`.

