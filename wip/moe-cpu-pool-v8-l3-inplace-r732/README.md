# moe-cpu-pool-v8-l3-inplace-r732

> Opt-in L3 In-Place CPU execution, two-stage heartbeat watchdog, fail-closed host
> sync-rescue, and compute-overlap async L3->L2 promotion for `MOE_CPU_MISS_POOL`, rebased
> cleanly onto `v20-2836c22f3-r732` (canonical tree `7541cb1b5a33a6020f076e8c2f7e63b4f9097adf`).
>
> **Default `MOE_CPU_MISS_POOL=0` unchanged (fully inert for pool initialization and v8 work).**
> Top-level `ENVIRONMENT.md` and `DIAGNOSTIC.md` are intentionally untouched here.

## Base & Attribution

- Base release: `v20-2836c22f3-r732` (upstream commit `2836c22f3`, canonical tree `7541cb1b5a33a6020f076e8c2f7e63b4f9097adf`).
- Includes merged PRs `#711` (r727 RAII `alloc_all_locked` init/rollback), `#712` (r728 RDNA4 exact alignment and `9984`/`8192` `out_buf` isolation), `#713` (r729), and `#716` (r731 `v7.1b` pre-gate + dirty-count API).
- Build and offline verification scope: **Windows ROCm / MSVCRT** (`gfx1100`, `gfx1151`, `gfx1201` compile checks and Windows EXE offline unit tests); Linux builds/tests were not run here.
- Contributor silicon numbers below were measured on a **Windows 11 / dual AMD Radeon AI PRO R9700 (`gfx1201`)** host across **14 single-GPU (`ROCm0`) `llama-server` runs** and **7 dual-GPU (`-sm tensor`) `llama-bench` runs** (plus 1 supplemental single-GPU `ROCm0` `llama-server` L3-fault run using the exact same final DLL); `gfx1100` and `gfx1151` were compile-checked only.

## Target Fold Blocks (per `r732`, 7 files, 0 hub headers)

| Block | File(s) | Summary |
|---|---|---|
| `0001` | `ggml/src/ggml-cuda/moe-cpu-pool-plan.h`, `ggml/src/ggml-cuda/moe-cpu-pool.h`, `ggml/src/ggml-cuda/moe-cpu-pool.cu` | Scheme C 15-bit `[15..29]` `0x7FFF` L3 sentinel; zero-bloat doorbell reuse of `_pad1` (`sizeof(moe_cpu_doorbell_page) == 65152u`); real `wall_clock64()` `4/8/150 ms` two-stage heartbeat watchdog (first-heartbeat 4 ms soft, post-progress 8 ms stall, page-fault lease grace, 150 ms hard cap, queried via `hipDeviceAttributeWallClockRate` with calibrated spin fallback when `ticks_per_ms == 0` and pure-L2 spin cap unchanged); `fb_flag=2u` (`MOE_FB_HOST_RESCUE`) GPU cold-read prohibition; same-safety-point `fb_flag` + `cpu_err_code` check with blocking stream sync on healthy and faulted active L3-delegated ops (normally via a 4 B D2H copy into the lazy pinned mirror, or a direct mapped-doorbell read after stream sync if pinned mirror allocation fails, as a safety-design latency trade-off) and host rescue + device-pool-lifecycle fault latch (reset on teardown in `moe-cpu-pool.cu`) + dirty-L3 rescue (skipping host sync on pure-L2 dirty fallback); `v8` L3 pre-gate defaults (`8.0` MiB/tok, `512.0` MiB excess); `ggml_host_alloc_new`/`free` for lazy 16 B `fb_flags_host` (0 bare `cudaHostAlloc`/`cudaFreeHost`); preserves `#712` `9984`/`8192` `out_buf_limit` and `#716` dirty-count API (`moe_cpu_pool_*_dirty_*`). |
| `0012` | `ggml/src/ggml-cuda/mmvq-moe.cu` | Gate conditional GPU fallback strictly on non-null `cold_base`/`cold_gate_base`; active L3 same-safety-point `moe_cpu_pool_v8_check_or_rescue` and `moe_cpu_pool_v8_rescue_dirty_l3` fallback (skipping host rescue on pure-L2 dirty fallback when no L3 sentinel was staged via `moe_cpu_v8_should_run_dirty_l3_rescue`) with `(float *) dst` matching `r732`. |
| `0016` | `ggml/src/ggml-cuda/moe-expert-cache.cu` | Graph/DIO/`n_slices>0` fail-closed L3 eligibility; `cpu_ids_has_l3` tracking (cleared when dirty is reset); post-DONE `slot_state == 5` full `[0, host_bytes)` async promotion; 2-bit 2-hit sketch; `8.0 GB/s` / 4-experts-per-token bucket; `try-lock` on `g_mutex` with leaf-mutex (`g_promote_mu`) protected deferred commit queue on contention; full-pool cold-victim triple drain adapted to `r732` `cold_fences`/`cold_fence_count` + `cold_stream_dirty*`; preserves `#711` RAII, `#716` dirty-count API, and `slot_need_cold_drain`. |
| `0018` | `tests/test-moe-cpu-pool-v8.cpp` (new), `tests/CMakeLists.txt` | Release-active pure-C++17 unit test (143 checks, 13 `--falsify-v8-*` negative controls covering production watchdog wait path, pure-L2 dirty fallback skip, and active rescue) registered alongside `test-moe-cpu-pool-oracle`. |

## New Environment Variables (all inert when `MOE_CPU_MISS_POOL=0`)

| Variable | Default | Clamp / Type | Description |
|---|---:|---|---|
| `MOE_CPU_V8_L3_INPLACE` | `1` | bool | Enable L3 in-place CPU execution on eligible non-DIO, non-capturing, `n_slices==1` tables when `MOE_CPU_MISS_POOL` is active. |
| `MOE_CPU_V8_PROMOTE` | `1` | bool | Enable post-DONE `slot_state == 5` async L3->L2 promotion into pinned host pool slots. |
| `MOE_CPU_V8_SYNC_RESCUE` | `0` | bool (retained compatibility switch) | Retained compatibility switch; default `0` and `1` select the exact same production branch (`moe_cpu_v8_select_active_fault_action` discards this parameter). Every active op with `has_l3_lanes == true` (including healthy L3 ops and mixed L2-tier arms with L3 jobs) performs a blocking stream sync and `fb_flag` + `cpu_err_code` check at the same safety point before `K_next` (normally via a 4 B D2H copy into the lazy pinned mirror; if pinned mirror allocation fails, it still blocks on stream sync and reads `fallback_needed` directly from the mapped doorbell) as a safety-design latency trade-off. |
| `MOE_V8_PROMOTE_MAX_GBPS` | `8.0` | `[0.0, 256.0]` | Async L3->L2 promotion bandwidth token bucket cap (GB/s). |
| `MOE_V8_PROMOTE_MAX_EXPERTS_PER_TOK` | `4` | `[0, 64]` (negatives -> default `4`; `> 64` saturates to `64`) | Maximum experts promoted per token per pool. Negative integers (e.g., `-1`) fall back to default `4`; values `> 64` saturate to `64`. |
| `MOE_CPU_PREGATE_V8_L3_MIN_MIB_PER_TOK` | `8.0` | `[0.0, 65536.0]` | `v8` L3 pre-gate excess-rate baseline (MiB/token). |
| `MOE_CPU_PREGATE_V8_L3_EXCESS_MIB` | `512.0` | `[0.0, 1048576.0]` | `v8` L3 pre-gate winsorized Page CUSUM trigger `H` (MiB). |

## Static & Patch Hygiene

- Patch: `0001-moe-cpu-pool-v8-l3-inplace-r732.patch` (175725 B, SHA-256 `DBC102BC36811C81DFA83BDF2C95BDACDA27B301A86F91D0CA2E68932C3573BF`).
- Pure ASCII (`non_ascii=0`), pure LF (`cr=0`), no BOM, 0 private paths, 0 bare `cudaHostAlloc`/`cudaFreeHost`, 0 hub header edits.
- Patch apply check: forward `git -c core.autocrlf=false apply --check --whitespace=error` on clean `base-r732` returns `RC=0` (round-trip forward matches working tree 7/7 byte-for-byte); reverse (`-R`) on the applied working tree returns `RC=0` (round-trip reverse restores `base-r732` 7/7 byte-for-byte; running `-R` directly on clean `base-r732` returns `1` because the newly added test file does not exist on clean base).
- `scripts/check-system-headers.py --diff-from HEAD~1` (full `base-r732` include closure): `RC=0`, 7 delivered files (1 judged whole, 6 on inserted lines), 2,817 lines judged, 0 findings.

## Offline Release Verification (Windows EXE, `-DNDEBUG`, 0 warnings)

| Toolchain | `test-moe-cpu-pool-v8` | `test-moe-cpu-pool-oracle` | `test-moe-cpu-pool` | `test-moe-cpu-ids-init` |
|---|---|---|---|---|
| Clang++ (`-Wall -Wextra -Werror`) | PASS (143 checks), 13/13 `--falsify-v8-*` `RC=1` | PASS (301 checks), 11/11 `--falsify*` `RC=1` | PASS, 7/7 `--falsify*` `RC=1` | PASS (64 checks), 3/3 `--legacy*` `RC=1` |
| Clang++ Scalar (`-DMOE_CPU_POOL_FORCE_SCALAR`) | PASS (143 checks), 13/13 `RC=1` | PASS (301 checks), 11/11 `RC=1` | PASS, 7/7 `RC=1` | PASS (64 checks), 3/3 `RC=1` |
| MSVC (`/W4 /WX`) | PASS (143 checks), 13/13 `RC=1` | PASS (301 checks), 11/11 `RC=1` | PASS, 7/7 `RC=1` | PASS (64 checks), 3/3 `RC=1` |

Total: 12/12 Release builds `RC=0` with 0 warnings; 102/102 negative controls `RC=1` (39/39 `v8`, 33/33 `oracle`, 21/21 `pool`, 9/9 `ids-init`).

## 3-Arch Windows ROCm Compile & Production DLL Audit

- Windows ROCm `clang++` / MSVCRT (`gfx1100` / `gfx1151` / `gfx1201` x `moe-cpu-pool.cu`, `moe-expert-cache.cu`, `mmvq-moe.cu`, `ggml-cuda.cu`): **12/12 `RC=0`**, **228 == 228 (+0)** warnings vs pure `base-r732` (`new_uniq=0` on every TU and arch).
  - Per arch: `moe-cpu-pool.cu` `2==2`, `moe-expert-cache.cu` `16==16`, `mmvq-moe.cu` `2==2`, `ggml-cuda.cu` `56==56` (`76==76` per arch).
- Production `ggml-hip.dll`: `base-r732` SHA-256 `330FF0CAEB54360237B2919EE4F483D2DC8C9C449B8DBBEE0075036B668E1283` (696736768 B); `r732+PR-8` SHA-256 `B2C7AD4506AD338E6D6E89E32634AFAE875D3A07B7446808464ADF1A688E95A1` (698591744 B).
- 12 forbidden/test-hook strings (ASCII and UTF-16LE): all `0`. All `8/8` v8 runtime markers present.

## Silicon Verification on Dual-R9700 Host (Windows 11, `gfx1201`, contributor hardware)

All 21 main-suite runs (14 single-GPU `ROCm0` `llama-server` runs + 7 dual-GPU `-sm tensor` `llama-bench` runs) plus 1 supplemental single-GPU `ROCm0` `llama-server` L3-fault run (exact same final `r732+PR-8` DLL) were verified with Win32 Toolhelp32 loaded-module SHA-256 match, `stop_rc=0` (graceful shutdown), `during_concurrency_count=0`, `ext_hits_during=[]`, read-only prior copy (original prior unchanged), and `tps_recalc_diff <= 7.11e-15` across all server runs; the main 21-run suite additionally archived `post_run_leftover_procs=[]` (the standalone supplemental run recorded `graceful=true`, `stop_rc=0`, `ext_hits_during=[]`, and `during_concurrency_count=0` without a separate post-run process snapshot field). Output parity across Arm 0/1/2/4/6b (and supplement) is verified by equal token CSV and content UTF-8 SHA-256 (no per-element tensor/logits/op dumps).

| Arm | Run | Scope | TG (t/s) | Delta vs OFF (raw TPS) | L1 Hit% | Bounce reads | `jobs` / `l3` / `prom` | `to`/`ovf`/`lat`/`res` | `admits`/`tier` | Token / Content SHA[:12] |
|---|---|---|---:|---:|---:|---:|---|---|---|---|
| Arm 0 | `arm0_base_r732_off` | 1x `ROCm0` server | 13.5367 | - | 54.06% | 3,422 | - | - | - (0 pool lines) | `D4DD26CFE6A2` / `354DAD1BB51C` |
| Arm 0 | `arm0_pr8_off` | 1x `ROCm0` server | 15.8438 | (warm) | 54.06% | 2,787 | - | - | - (0 pool lines) | `D4DD26CFE6A2` / `354DAD1BB51C` |
| Arm 6b | `arm6b_off` (`-lme 2`, 2 GiB L2) | 1x `ROCm0` server | 12.5157 | 1.000x | 59.05% | 83,447 | - | - | - | `D4DD26CFE6A2` / `354DAD1BB51C` |
| Arm 6b | `arm6b_v8_nopromote` | 1x `ROCm0` server | **17.1156** | **+36.75%** | 77.61% | 20,775 (-75.10%) | 70,619 / 103,247 / 0 | 0/0/0/0 | 1/L3 | `D4DD26CFE6A2` / `354DAD1BB51C` |
| Arm 6b | `arm6b_v8_full` | 1x `ROCm0` server | **16.9332** | **+35.30%** | 77.70% | 20,192 (-75.80%) | 70,625 / 102,633 / 170 | 0/0/0/0 | 1/L3 | `D4DD26CFE6A2` / `354DAD1BB51C` |
| Arm 6b | `arm6b_v8_fault_rescue_default` (pure-L2 timeout hit) | 1x `ROCm0` server | 12.2306 | -2.28% | 59.04% | 84,637 | 0 / - / - | 1/0/-/- (`dirty_fb=0`) | 1/L3 | `D4DD26CFE6A2` / `354DAD1BB51C` |
| Arm 6b+ | `arm6b_v8_fault_rescue_l3_supplement` (L3 timeout hit) | 1x `ROCm0` server | 12.2154 | -2.40% | 59.04% | 84,544 | 0 / 0 / 0 | **1/0/1/2** (`dirty_fb=1`) | 1/L3 | `D4DD26CFE6A2` / `354DAD1BB51C` |
| Arm 4 | `arm4_r1_off` (`1x`, 1 GiB, `n=1024`) | 1x `ROCm0` server | 14.1879 | - | 52.22% | 25,220 | - | - | - | `AD224FE79111` / `4C95A7E2AF48` |
| Arm 4 | `arm4_r1_auto` | 1x `ROCm0` server | **15.8879** | **+11.98%** | 53.74% | 2,034 (-91.93%) | 135,411 / 34,657 / 127 | 0/0/0/0 | 1/L2 (mixed L3 jobs) | `AD224FE79111` / `4C95A7E2AF48` |
| Arm 4 | `arm4_r2_auto` | 1x `ROCm0` server | **17.0126** | **+13.38%** | 55.85% | 3,949 (-84.41%) | 197,974 / 34,983 / 96 | 0/0/0/0 | 1/L2 (mixed L3 jobs) | `AD224FE79111` / `4C95A7E2AF48` |
| Arm 4 | `arm4_r2_off` | 1x `ROCm0` server | 15.0047 | - | 52.23% | 25,335 | - | - | - | `AD224FE79111` / `4C95A7E2AF48` |
| Arm 5 | `arm5_t2048_r1_off` / `r1_auto` | 2x `-sm tensor` bench | 29.07 / 29.09 | +0.07% | 86.53% / 86.53% | - | - | - | 0/NONE | - |
| Arm 5 | `arm5_t2048_r2_auto` / `r2_off` | 2x `-sm tensor` bench | 29.48 / 29.67 | -0.64% | 86.53% / 86.53% | - | - | - | 0/NONE | - |
| Arm 5 | `arm5_t64_off` / `force` / `auto` | 2x `-sm tensor` bench | 14.52 / 12.74 / 14.40 | force 0.877x, auto 0.992x | 19.24% / 31.99% / 19.32% | - | force 308,524 / auto 2,868 | - | auto 2/L2 | - |
| Arm 1 | `arm1_off` / `arm1_auto` (`n=48`) | 1x `ROCm0` server | 12.6053 / 13.0177 | dormant | 43.37% | 1,250 / 1,504 | - | - | 0/NONE | `B54BA55D1F2E` / `E5AAF2C40AA8` |
| Arm 2 | `arm2_off` / `arm2_auto` (8 GiB, `n=512`) | 1x `ROCm0` server | 43.1564 / 44.3191 | dormant | 93.42% | 14,021 / 14,021 | - | - | 0/NONE | `EE3322255393` / `75438A56D702` |

- Arm 6b raw TPS speedups: `arm6b_v8_nopromote` **+36.75%** (`+36.75318905%`), `arm6b_v8_full` **+35.30%** (`+35.29569535%`).
- Arm 4 (mixed arm admitted under L2 tier that also executes L3 jobs, paying the same-safety-point blocking stream sync + 4 B D2H check, or mapped-doorbell read on pinned-mirror allocation failure, on healthy L3-delegated calls) swapped-pair geomean speedup: **+12.68%** (ratio `1.12680`, pairs `+11.98%` / `+13.38%`).
- Arm 5 `t2048` swapped-pair geomean ratio: **0.99714** (observed dormant with two-pair TG deltas `+0.07%` / `-0.64%`).
- Fault injection note: in the main 21-run suite, the one-shot `MOE_CPU_MISS_POOL_INJECT_FAULT=timeout` in `arm6b_v8_fault_rescue_default` happened to fire on a pure-L2 op (`gpu_fallbacks=2 dirty_fallbacks=0`, confirming the pure-L2 dirty rescue skip path and equal token/content SHA). The supplemental `arm6b_v8_fault_rescue_l3_supplement` run (exact same final DLL) fired on an L3-delegated op, confirming the real `wall_clock64()` timeout + latch + sync-rescue + dirty-L3 rescue: `v8 L3 fault latched (sync_rescue_fb_flag)`, `v8 sync-rescue recovered op_id=2 jobs=4 fb=2 err=0`, `v8 dirty-l3 rescue recovered jobs=2`, `l3_host_rescues=2 l3_fault_latched=1`, 0 GPU hang/fault, equal token CSV and content UTF-8 SHA-256 vs the other Arm 6b runs.
