# Windows WDDM: flush active multi-GPU AR comm domains at host-blocking sites (additive follow-up to PR #473 / r479)

- **Target baseline**: `v19-8e821c729-r482` (`origin/main` commit `8e676de5`, tree `13ee51b2b`)
- **Target layer blocks**: `0001` (`ggml_cuda_device_malloc`, `pool_leg`, `pool_vmm`, `buffer_*`, `comm_init`/`comm_free`/`comm_flush`, `peer_copy_staged`, `device_event_synchronize`, `cuda_synchronize`), `0006` (`mul_mat_id`), `0007` (`async_input_set`, `rows_to_host`, `cublas_handle`), `0014` (`kv_pool_mirror_sync`)
- **Patch**: [`0001-win32-wddm-blocking-site-comm-flush.patch`](0001-win32-wddm-blocking-site-comm-flush.patch) (1 file: `ggml/src/ggml-cuda/ggml-cuda.cu`, 26 hunks, `+208/-0`, 100% guarded by `#if defined(_WIN32) && defined(GGML_USE_HIP)`, strict zero-offset `git apply --check -v` verified against clean `v19-8e821c729-r482`)
- **Docs**: `DIAGNOSTIC.md` §6 (`GGML_CUDA_WIN32_SITE_FLUSH` row added beside `GGML_CUDA_AR_WIN32_FLUSH`)

## Revision 2 (addressing PR #479 review items 1–6)

1. **Physical device ID space (`#1`)**: `ggml_cuda_win32_flush_active_comm()` now saves and restores the caller's device strictly in the physical HIP ordinal space (`hipGetDevice()` / `hipSetDevice()`), never passing a physical ordinal to logical `ggml_cuda_set_device()`.
2. **Additive landing + expanded site coverage (`#2`, `#3`)**: `GGML_CUDA_AR_WIN32_FLUSH` stays **default ON (`1`)** in `allreduce-hip.cu` (zero diff to `allreduce-hip.cu`) as the safe backstop while blocking-site flush (`GGML_CUDA_WIN32_SITE_FLUSH`, default `1`) closes mid-graph host-blocking windows in steady state. Expanded hooks to cover `ggml_cuda_peer_copy_staged` (grow/sync), `ggml_backend_cuda_device_event_synchronize`, `ggml_cuda_async_input_set` (ring reset), `ggml_cuda_rows_to_host` (`sync=true`), `ggml_backend_cuda_comm_bracket_out`, and the 2-D/N/memset/cpy/clear buffer paths (`set_tensor_2d`, `set_tensor_n`, `get_tensor_n`, `memset_tensor`, `cpy_tensor`, `clear`). When both `GGML_CUDA_WIN32_SITE_FLUSH=0` and `GGML_CUDA_AR_WIN32_FLUSH=0` are set, `ggml_cuda_win32_comm_register()` logs an explicit `WARN` stating that single-chunk AR reverts to bare r466 and may hit `spin_hard_ms` on mid-graph host blocks.
3. **Honest overhead characterization (`#4`)**: Each blocking-site flush sits immediately before a host block (allocation, synchronous copy, or stream/event wait) that was going to submit or wait on that queue anyway; on `tg64`, the census records 3,134 flushes (`alloc=14`, remainder sync/copy waits), with negligible net throughput cost (`SITE=1, HEUR=1` vs `SITE=0, HEUR=1`: `tg64` `57.3` vs `56.6 t/s`, `pp2048` `1985.2` vs `1853.4 t/s`).
4. **Overflow warning (`#5`)**: `ggml_cuda_win32_comm_register()` logs a one-time `WARN` if `GGML_CUDA_WIN32_COMM_MAX` (8) is exceeded instead of failing silently.
5. **No UAF + clean teardown census (`#6`)**: `ggml_cuda_win32_flush_active_comm()` holds `g_win32_comm_mtx` across the `ggml_backend_cuda_comm_flush()` loop so a concurrent unregister cannot destroy a `comm_ctx` in flight; process-global counters print and reset once when the last active domain unregisters (`remaining == 0`).
6. **Re-cut on `v19-8e821c729-r482`** (`13ee51b2b`) with strict zero-offset apply verified, plus `DIAGNOSTIC.md` §6 documentation.

## Verification (2× AMD Radeon AI PRO R9700 `gfx1201`, Windows 11 WDDM, ROCm 10.0)

All runs use `-sm tensor`, `GGML_CUDA_AR_COPY_THRESHOLD=1073741824` (1 GiB single-chunk kernel AR), `GGML_CUDA_AR_SPIN_HARD_MS=3000`, `GGML_CUDA_AR_SPIN_TIMEOUT_MS=1000`.

### 1. Steady-State 3-Arm `llama-bench` (`Qwen3.8-27B Q4_K_M`, `-fa 1 -b 2048 -ub 2048`, 3 reps) + Teardown Census

```text
Arm                         pp2048 (avg +- sd)     tg64 (avg +- sd)     AR hard/soft   Teardown Census (tg64, 24704 AR calls)
-------------------------------------------------------------------------------------------------------------------------------
SITE=0 HEUR=1 (stock r482)  1853.4 +-  6.4 t/s     56.6 +- 1.4 t/s      0 / 0          site=0, heur=256/24704
SITE=1 HEUR=0 (site only)   1962.9 +- 59.0 t/s     57.3 +- 1.2 t/s      0 / 0          site=3134 (alloc=14), heur=0/24704
SITE=1 HEUR=1 (DEFAULT)     1985.2 +- 43.6 t/s     57.3 +- 1.4 t/s      0 / 0          site=3134 (alloc=14), heur=256/24704
```

### 2. Full 4-Arm Non-Vacuity & 22-Shape Torture Test (`Qwen3.8-27B Q4_K_M`, Built-in MTP `n_max=4`, `ub=2048`)

Cold-start first request + 21 distinct small/medium prompt shapes (overflowing r479's 16-slot table) + 2K prefill & 64-token greedy decode:

```text
Arm                         Cold Req   Cold tg    21 Shapes   2K+MTP pp   2K+MTP tg   SHA256        AR hard/soft
----------------------------------------------------------------------------------------------------------------
SITE=0 HEUR=0 (bare r466)   30.75 s    72.4 t/s   (stalled)     -           -         -             1 / 1 (WARN logged)
SITE=0 HEUR=1 (stock r482)   1.01 s    62.4 t/s    4.68 s      996.0 t/s   84.7 t/s   7f6211d0d5e4  0 / 0
SITE=1 HEUR=0 (site only)    0.90 s    67.2 t/s    4.35 s     1022.2 t/s   86.6 t/s   7f6211d0d5e4  0 / 0
SITE=1 HEUR=1 (DEFAULT)      0.95 s    62.3 t/s    4.70 s      923.3 t/s   77.8 t/s   7f6211d0d5e4  0 / 0
```

- `SITE=0, HEUR=0` logs the explicit warning (`BOTH GGML_CUDA_WIN32_SITE_FLUSH=0 and GGML_CUDA_AR_WIN32_FLUSH=0 -- single-chunk AR reverts to bare r466...`) and reproduces the 30.75 s stall.
- All three protected arms produce byte-identical greedy SHA256 (`7f6211d0d5e4`) with `0 / 0` AR warnings.
- **Linux / CUDA neutrality**: 100% of every added line (`+208/-0`) is inside `#if defined(_WIN32) && defined(GGML_USE_HIP)` — zero preprocessed token diff on Linux or CUDA.
