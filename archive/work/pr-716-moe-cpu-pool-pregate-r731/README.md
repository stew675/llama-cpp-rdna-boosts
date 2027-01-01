# MOE CPU Pool Auto-Policy & Bounded-Influence CUSUM Pre-Gate (`wip/moe-cpu-pool-v71-pregate-r722`)

## Base & Fold Target
- **Base release**: `v20-96585a55b-r722` (canonical tree `dde18b77f21fffd1aec52ec9963cb477419cd3c7`)
- **Branch**: `wip/moe-cpu-pool-v71-pregate-r722` (strictly single-feature auto-policy, dual-GPU cohort coordination, dynamic low-priority worker pool, OS idle-core sensing, multi-token `n_tok`/prefill isolation, DMA-only dirty-clear guard, and `v7.1b` Bounded-Influence Winsorized Page CUSUM pre-gate with subnormal threshold guard)
- **Target fold block** (by hunk-level functional ownership matching `origin/main` `b091983d` `patches/README.md` `r648` PR `#657` placement -- blocks **`0001` + `0012` + `0016`**):
  - `ggml/src/ggml-cuda/moe-cpu-pool.cu`, `ggml/src/ggml-cuda/moe-cpu-pool.h`, `ggml/src/ggml-cuda/moe-cpu-pool-kernels.h`, `ggml/src/ggml-cuda/moe-cpu-pool-plan.h`, `tests/test-moe-cpu-pool.cpp`, `tests/CMakeLists.txt`, and new `tests/test_perf_17kperf.cpp` -> block **`0001`** (`0001` is the sole block owning the 4 CPU-pool files and `tests/test-moe-cpu-pool.cpp` and introduced the existing `test-moe-cpu-pool.cpp` CMake entry; later blocks touch adjacent `tests/CMakeLists.txt` lines only as context; new `tests/test_perf_17kperf.cpp` has no pre-existing upstream block and co-locates in `0001` alongside the CPU-pool implementation and `test-moe-cpu-pool.cpp`)
  - `ggml/src/ggml-cuda/mmvq-moe.cu`, `ggml/src/ggml-cuda/moe-expert-cache.cu`, `ggml/src/ggml-cuda/moe-expert-cache.h` -> block **`0012`** (`0012` is both the last-touch and functional-owner block for `mmvq-moe.cu` fallback routing and owns the CPU-pool host-pool/remap hooks in `moe-expert-cache.{cu,h}` per `r648`; note `0016` is the latest file-level touch on `moe-expert-cache.{cu,h}` for unrelated features)
  - `ggml/src/ggml-cuda/ggml-cuda.cu` -> block **`0016`** (`0016` directly introduces the hot-path `moe_cpu_pool_pass_begin` graph-pass guard; `0019` touches unrelated lines)
- **Independence from sibling PRs**:
  - **Excludes `#711` (PR-4)**: leaves `base-r722` `cpu_ids_dev` `cudaMalloc`/`cudaMemset` initialization loop in `moe-expert-cache.cu` untouched (no `cpu_ids_init_pending_t` / `cpu_ids_pending_guard_t`).
  - **Excludes `#712` (PR-6)**: keeps `MOE_CPU_POOL_OUT_BUF_FLOATS = 8192u` and `sizeof(moe_cpu_doorbell_page) == 57984u`; excludes `moe-cpu-pool-q4k-rdna4.h`, `moe-cpu-pool-iq-rdna4.h`, `gfx12-generic` route isolation, and multi-wave GPU-GLU deferral.
  - **Excludes `#713` (PR-5)**: zero edits to `tools/server/server-context.cpp` or `server-task.cpp`.
  - **Preserves upstream `r722`**: retains all `7` `ggml_host_alloc` source references plus `1` `#include "ggml-host-alloc.h"` (`8` matches total, `0` raw `cudaHostAlloc`) in `moe-cpu-pool.cu`, default `MOE_CPU_MISS_POOL=0` (OFF), and zero hub-header changes (`include/llama.h`, `common/common.h`, `ggml/include/ggml.h`, `ggml/include/ggml-backend.h`).

## Summary
Brings the validated `17kperf v6-r3 + v7.1b` automatic admission and safety framework to `MOE_CPU_MISS_POOL=auto` (default remains **`0` / OFF** with zero overhead and zero pool initialization):
1. **Zero-Cost Dormant Pre-Gate & Bounded-Influence Winsorized Page CUSUM (`v7.1b`)**: Keeps `pcie_frac == 1.0`, defers the 48 MiB startup micro-benchmark, and wakes zero worker threads until sustained decode-band cold-traffic excess passes both cumulative and `K_min = 4` winsorized CUSUM gates (`L2` and `L3` tiers separately). Guards subnormal positive trigger thresholds `H > 0` where `H / 4.0 == 0.0` against step-cap underflow.
2. **Multi-Token `n_tok` Observation & Prefill Isolation (P2-1)**: Tracks exact `n_tok` (including device-remap lag `dr_lag_ntok`) and isolates prefill/non-decode traffic from decode-band pre-gate statistics.
3. **In-Lock Monotonic OS Idle-Core Sensing (P2-2)**: Measures external host CPU contention (`ext_cpu`, `avail_idle_cores`), throttles `bench_threads` and `active_threads` on partially busy hosts, and blocks admission (`0/0/0/0`) or yields when idle cores fall below `min_idle_cores`.
4. **Low-Priority Immutable Active-Generation Dynamic Worker Pool (P2-3)**: Adjusts active helper count dynamically without destroying/recreating threads; handles partial/zero helper thread creation failures cleanly (`E1`/`E2` fail-soft); defaults helper priority to low (`MOE_CPU_POOL_LOW_PRIO=1`).
5. **Dual-GPU Lockstep Cohort Coordination & Single Bench Reuse**: Synchronizes startup link bandwidth estimation (`cfg_link_gbs`), cross-device abort/backoff consensus, and shares a single startup CPU micro-benchmark across lockstep peers (`2 admits / 1 bench`).
6. **Full DMA-Only Dirty-Clear Guard & Fast-Skip Oracle (P3-1)**: Tracks `g_cpu_ids_dirty_count` and per-device `g_dev_staged_dirty_promises`, guarantees GPU true fallback via `moe_cpu_pool_always_fallback_flag_dev` when dirty `-1` masks exist without publish, and skips `cg->n_nodes` scanning on settled `STEADY_DMA_ONLY` splits (`moe_cpu_pool_pass_begin_fast_skip`).

## New Environment Variables (Exact Code Match)
Existing `MOE_CPU_MISS_POOL` remains **default `0` (OFF)**. All new variables below apply only when `MOE_CPU_MISS_POOL=auto` (except `MOE_CPU_POOL_LOW_PRIO`, which applies whenever CPU-pool dispatcher/helper threads start):
- `MOE_CPU_POOL_LOW_PRIO` (bool, default `1`): lowers thread priority for both the CPU-pool dispatcher thread (`moe-cpu-pool.cu`) and worker pool helper threads (`moe-cpu-pool-kernels.h`).
- `MOE_CPU_PREGATE_DISABLE` (bool, default `0`): disable dormant pre-gate in `auto` mode.
- `MOE_CPU_PREGATE_RESERVE_CORES` (int64 >= 0, default `1`, effective clamp `[0, 256]`): logical cores reserved for host/OS headroom (values `> 256` clamp to `256`).
- `MOE_CPU_PREGATE_MIN_IDLE_CORES` (int64 >= 0, default `2`, effective clamp `[1, 256]`): minimum idle cores required to admit/keep active (`0` clamps to `1`, values `> 256` clamp to `256`).
- `MOE_CPU_PREGATE_L3_MIN_MIB_PER_TOK` (double >= 0, default `16.0`): `TIER_L3` excess rate baseline (MiB/tok).
- `MOE_CPU_PREGATE_L3_MIN_CUM_MIB` (double >= 0, default `2048.0`): `TIER_L3` minimum cumulative cold volume (MiB).
- `MOE_CPU_PREGATE_L3_MIN_GAIN` (double in `[0,1]`, default `0.03`): `TIER_L3` minimum wall-step net gain gate.
- `MOE_CPU_PREGATE_L2_MIN_MIB_PER_TOK` (double >= 0, default `64.0`): `TIER_L2` excess rate baseline (MiB/tok).
- `MOE_CPU_PREGATE_L2_MIN_CUM_MIB` (double >= 0, default `24576.0`): `TIER_L2` minimum cumulative cold volume (MiB).
- `MOE_CPU_PREGATE_L2_MIN_GAIN` (double in `[0,1]`, default `0.05`): `TIER_L2` minimum wall-step net gain gate.
- `MOE_CPU_PREGATE_L3_EXCESS_MIB` (double >= 0, default `1024.0`): `TIER_L3` winsorized CUSUM trigger `H` (MiB).
- `MOE_CPU_PREGATE_L2_EXCESS_MIB` (double >= 0, default `4096.0`): `TIER_L2` winsorized CUSUM trigger `H` (MiB).

## Patch Hygiene & Sibling Overlay Status
- File: `0001-moe-cpu-pool-v71-pregate-r722.patch`
- Size: `795240` bytes
- SHA-256: `BE30D917E04D4E7B5B8717CBCFF0AE67CCA0F1569701D1386CEAB6E482A9C8A3`
- Files changed: `11` (`10` modified + new `tests/test_perf_17kperf.cpp`)
- Format: pure LF (`cr=0`), no BOM, pure ASCII (`non_ascii_count=0`), `0` absolute host paths, `0` forbidden diagnostic strings, `0` hub header edits, explicit fixed-width integer headers in all 10 modified C++/CUDA/header files (`#include <cstdint>` in 9 files and `#include <stdint.h>` in `ggml/src/ggml-cuda/moe-expert-cache.cu`).
- `git diff --check`: `RC=0`
- Forward / reverse `git -c core.autocrlf=false apply --check --whitespace=error` on `base-r722`: `RC=0` / `RC=0` (`applied_matches_wt=True`).
- Sibling patch overlay checks against `base-r722`:
  - `#713` (`pr5_server_utf8_obs`): `RC=0` both directions (cleanly orthogonal).
  - `#711` (`pr4_cpu_ids_init`): `RC=1` adjacent context overlap at `ggml/src/ggml-cuda/moe-expert-cache.cu:13080` (`alloc_all_locked` above `cpu_ids_dev` loop) and `tests/CMakeLists.txt:195` (test registration line immediately after `test-moe-cpu-pool.cpp`).
  - `#712` (`pr6_rdna4_parity`): `RC=1` adjacent context overlap at `ggml/src/ggml-cuda/moe-cpu-pool-plan.h:50`, `ggml/src/ggml-cuda/moe-cpu-pool.cu:761`, and `tests/test-moe-cpu-pool.cpp:3760`.

## Offline Release Verification (`-DNDEBUG`, 0 Warnings)
All three toolchains (`Clang++`, `Clang++ Scalar`, `MSVC`) passed with `0` compiler warnings:
- `test_perf_17kperf` (`T1-T34`): `292/292`, `fails=0`; all 11 negative controls (`--falsify`, `--falsify-17kperf`, `--falsify-t27`, `--falsify-t28`, `--falsify-t29`, `--falsify-p2-1`, `--falsify-p2-2`, `--falsify-p3-1`, `--falsify-p2-2-seq`, `--falsify-v71`, `--falsify-v71-subnormal`) returned `RC=1`.
- `test-moe-cpu-pool`: `RC=0`; `--falsify` `RC=1`, `--falsify-policy9` `RC=1`.
- `test_worker_pool_dynamic_limit`: `RC=0`; `--falsify` `RC=1`; fail-hook `E1(h=4,c=5,a=5) E2(h=0,c=1,a=1)` `RC=0` across all 3 toolchains.
  - Note: `tests/test_perf_17kperf.cpp` is registered in `tests/CMakeLists.txt`; `test_worker_pool_dynamic_limit.cpp` is compiled and executed as a standalone offline Release test.

## 3-Arch ROCm `clang++` Warning Audit
Compiled `gfx1100`, `gfx1151`, and `gfx1201` across all 4 affected TUs (`moe-cpu-pool.cu`, `moe-expert-cache.cu`, `mmvq-moe.cu`, `ggml-cuda.cu`) vs pure `base-r722`:
- `gfx1100`: `2==2`, `16==16`, `2==2`, `56==56` (`76==76`, `+0`)
- `gfx1151`: `2==2`, `16==16`, `2==2`, `56==56` (`76==76`, `+0`)
- `gfx1201`: `2==2`, `16==16`, `2==2`, `56==56` (`76==76`, `+0`)
- Total: `12/12 RC=0`, `228==228` (`delta=+0`, `new_uniq=0`).
- Linked `ggml-hip.dll` SHA-256: `6E9A7728B9DA520A5993C7288B34A144DF6FA6BC83A37D49D21AA2426D07A960` (`681330176` B); 12/12 forbidden/hook pattern scans ASCII=`0`, UTF-16LE=`0`.

## Dual-R9700 (`gfx1201`, Windows) Real-Silicon Verification
Platform: Windows 11, 24 logical cores, dual AMD Radeon AI PRO R9700 (`gfx1201`), `Qwen4-35B-A3B-Q4_K_M`, pristine read-only heatmap copies, strictly serial runs. All 19 runs passed with `stop_rc=0`, Toolhelp32 live `ggml-hip.dll` SHA-256 verified (`19/19`), `during_concurrency_count=0`, `ext_hits_during=[]`, `post_run_leftover_procs=[]`.

Note: Because `base-r722` intentionally excludes `#712` (PR-6 exact RDNA4 parity kernels), `AUTO` runs that actively delegate CPU misses (`Arm 3a`, `Arm 4`, `Arm 6b`) are not expected to match `OFF` token hashes until `#712` is combined.

| Arm | Workload | OFF / FORCE | AUTO | Delta / Key Telemetry |
| --- | --- | --- | --- | --- |
| Arm 0 | `OFF` conservation (`base_r722` vs `pr7`, `n=256`) | `base`: `15.0376 t/s` (`D4DD26CFE6A2`) | `pr7`: `15.0669 t/s` (`D4DD26CFE6A2`) | Exact SHA match, `0` `moe_cpu_pool:` lines |
| Arm 1 | `short` (`n=48`) | `12.3294 t/s` | `11.9029 t/s` (`-3.4588%`) | `0/0/0/0`, `tier=NONE`, `act_t=0`, exact SHA |
| Arm 2 | `h5_8192` (`n=2048`) | `44.5797 t/s` | `45.6197 t/s` (`+2.3330%`) | `0/0/0/0`, `tier=NONE`, `act_t=0`, exact SHA |
| Arm 3a | Partial busy (`9/24` cores, `n=1024`) | `13.8480 t/s` | `16.7990 t/s` (`+21.3097%`) | `bench_threads=8`, `active_threads=8->11`, `to=0`, `ovf=0`, `fb=3914` |
| Arm 3b | Full busy (`23/24` cores, `n=160`) | `0.5043 t/s` | `0.5378 t/s` (`+6.6509%`) | `0/0/0/0`, `tier=NONE`, `idle=0`, `act_t=0`, exact SHA |
| Arm 4 | `single1024_long` (`n=2048`) | `13.5560 t/s` | `15.5530 t/s` (`+14.7323%`) | `1/1/0`, `tier=L2`, `jobs=485022`, `to=0`, `ovf=0`, `fb=8863` |
| Arm 5a | `2x R9700 tensor2048` (`-sm tensor`) | `28.79 / 466.09` | `29.08 / 492.30` (`+1.0073%`) | `0/0/0/0`, `tier=NONE`, `l2_exc=0.0` |
| Arm 5b | `2x R9700 tensor_lowcache64` | OFF `14.29` (`~69.781s` last-alive CPU poll); FORCE `13.30` (`~315.719s` last-alive CPU poll) | `14.00` (`~74.062s` last-alive CPU poll) | `2 admits / 1 bench`, approx `-241.657s` CPU vs FORCE (last live `~0.5s` poll prior to process exit, not post-exit kernel accounting), `to=0`, `ovf=0`, `fb=0` |
| Arm 6b | `-lme 2` `TIER_L3` (`n=256`) | `12.2504 t/s` | `12.1548 t/s` (`-0.7802%`) | `L3` admit @ `est_tokens=8`, `cum_l3=2059.3 MiB`, `to=0`, `ovf=0`, `fb=0` |
