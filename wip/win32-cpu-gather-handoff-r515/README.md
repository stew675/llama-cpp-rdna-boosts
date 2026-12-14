# `wip/win32-cpu-gather-handoff-r515` — Windows-Only Fix for `> 16 MiB` Gather-Split Thread Cliff, Idle-Worker Polling Spin, and CPU->GPU Handoff Pause

**Scope: Windows / hybrid-CPU hosts only (`#ifdef _WIN32`).** All three mechanisms are strictly compiled out on Linux / non-Windows (verified via identical preprocessed token streams on all three modified translation units).

Re-cut cleanly onto **`v19-8e821c729-r515`** (fork point `8e821c729`, canonical tree `392cda2ce714d90426ba522d4df1856223cc1d7c`), addressing all 7 items from the PR #518 review.

## Changes (All Guarded by `#ifdef _WIN32`)

1. **`ggml/src/ggml-cpu/ggml-cpu.cpp` (`ggml_backend_cpu_graph_n_threads`, `ggml_backend_cpu_get_proc_address`)**:
   - Caps pure-gather CPU splits (all nodes `GGML_OP_GET_ROWS` or empty, `total_bytes > 16 MiB`) via `GGML_CPU_GATHER_THREADS` (**tuning**, Windows only, default `min(4, max(1, hardware_concurrency()/2))`, `0` = uncapped).
   - **Decoupled from `GGML_CPU_MOE_OFFLOAD_THREADS`**: derives the default independently from `std::thread::hardware_concurrency()` and never calls `ggml_backend_cpu_moe_offload_cap()`.
   - Logs a one-shot `GGML_LOG_INFO` when the `> 16 MiB` gather cap engages (non-vacuity check).
   - Exports `ggml_backend_cpu_pause_threadpool` via backend proc address under `#ifdef _WIN32`.
2. **`ggml/src/ggml-cpu/ggml-cpu.c` (`ggml_graph_compute_secondary_thread`, `ggml_graph_compute`)**:
   - Under `#ifdef _WIN32`, secondary workers only spin in `ggml_graph_compute_poll_for_work()` if they participated in the previous graph (`was_active`), preventing idle workers from spinning 6.5M pause rounds on unused cores.
   - Under `#ifdef _WIN32`, when `n_threads == 1 && threadpool->pause`, runs directly on the calling thread without waking N-1 paused workers, while **still applying `ggml_thread_apply_priority(threadpool->prio)` and `ggml_thread_apply_affinity(threadpool->workers[0].cpumask)`** so `--prio`, `--cpu-mask`, and `--cpu-strict` are preserved.
3. **`ggml/src/ggml-backend.cpp` (`ggml_backend_sched_compute_splits`)**:
   - Under `#ifdef _WIN32`, pauses the CPU threadpool immediately after a CPU split before a non-CPU (GPU) split — placed after the `if (!sched->callback_eval) { ... } else { ... }` block so **both direct and `callback_eval` paths are covered**.
   - Gated via cached Windows-safe `GGML_ENV_STR("GGML_SCHED_PAUSE_CPU_SPLIT")` (**kill-switch / A-B**, Windows only, default `1` = on, `0` = off).
4. **Documentation**:
   - `ENVIRONMENT.md` §5: documents `GGML_CPU_GATHER_THREADS` (tuning, Windows only).
   - `DIAGNOSTIC.md` §5: documents `GGML_SCHED_PAUSE_CPU_SPLIT` (kill-switch / A-B, Windows only).

## Baseline & Reproducibility

- **Base release**: `v19-8e821c729-r515` (fork point `8e821c729`, canonical tree `392cda2ce714d90426ba522d4df1856223cc1d7c`)
- **Clean apply**: `git am --whitespace=error wip/win32-cpu-gather-handoff-r515/0001-*.patch` -> tree **`f5e30873fe9b61c7301c858e17ed757d38b3354a`**
- **Windows Test Configuration (Windows-only arms below)**:
  - OS: Windows 11 Build `10.0.26300` (WDDM)
  - CPU / RAM: Intel Core Ultra 7 270K Plus (24C / 24T hybrid P+E), 63.4 GiB DDR5
  - GPUs: 2× AMD Radeon AI PRO R9700 (`gfx1201`, 32 GiB each, PCIe Gen5 ×16)
  - Compiler / Runtime: Clang 23.0.0, ROCm/HIP SDK, default `-t 24` (`-ngl 99 -fa 1 -ctk q8_0 -ctv q8_0 -b 2048 -ub 2048`)
  - Baseline: **unmodified `v19-8e821c729-r515`** (`ggml-base.dll`, `ggml.dll`, `ggml-cpu.dll` compiled directly from canonical `r515` tree `392cda2c...`)

## Verification

### 1. Linux / Non-Windows Neutrality Proof (Identical Preprocessed Token Streams)
Preprocessed all 3 modified files with `clang -E -P -U_WIN32 -U_WIN64 -U__MINGW32__ -U_MSC_VER -D__linux__` (with `#include` lines masked so all `#ifdef _WIN32` conditionals are evaluated directly on the TU) comparing unmodified `r515` vs patched:
- `ggml/src/ggml-backend.cpp`: `038e0fc389b0d094` (143,496 chars) == `038e0fc389b0d094` -> **IDENTICAL**
- `ggml/src/ggml-cpu/ggml-cpu.c`: `136f0bc9f7ece473` (71,254 chars) == `136f0bc9f7ece473` -> **IDENTICAL**
- `ggml/src/ggml-cpu/ggml-cpu.cpp`: `86eb01b8c86f1c18` (22,295 chars) == `86eb01b8c86f1c18` -> **IDENTICAL**

### 2. Non-Vacuous `> 16 MiB` KLD, Decoupling, and Priority/Affinity Verification (Windows-only)
- **Model**: `Qwen3.8-27B-Q4_K_M`, `1G ROCm0`, `-ngl 99 -fa on -ctk q8_0 -ctv q8_0 -c 2048 -b 2048 -ub 2048 -t 24 -tb 24 --chunks 2`, `ROCBLAS_USE_HIPBLASLT=0`, with `GGML_CPU_MOE_OFFLOAD_THREADS=0` set on the PR arm.
- **Non-vacuity proof (cap fired & decoupled from `GGML_CPU_MOE_OFFLOAD_THREADS`)**:
  - `ggml_backend_cpu_graph_n_threads: Windows pure-gather split (83902464 bytes > 16777216): using 4 of 24 threads (GGML_CPU_GATHER_THREADS overrides; 0 = uncapped)` (`80.0 MiB >> 16 MiB`; zero offloaded-MoE warnings emitted).
  - Also verified on `Qwen4-35B-A3B-Q4_K_M -ub 2048`: `Windows pure-gather split (33570816 bytes > 16777216): using 4 of 24 threads` (`32.0 MiB >> 16 MiB`).
- **KLD vs unmodified `r515` baseline**:
  - **`Mean KLD = -0.000000 ± 0.000000`** (Max `0.000048`, Min `-0.000058`)
  - **`Same top p = 100.000 ± 0.000 %`**, **`RMS Δp = 0.001 ± 0.000 %`**, `Mean PPL 7.4418 vs 7.4401` (`Cor = 100.00%`)
- **Priority / CPU-mask preservation (`--prio 2 --cpu-mask 0xFF --cpu-strict 1`, `-n 32 --temp 0 --seed 42`)**:
  - Both unmodified `r515` and PR #518 pass `rc=0` with **exact byte-identical greedy output**.

### 3. Windows / Hybrid-CPU Speed & Jitter Results vs Unmodified `r515` (Windows-only)
All runs use default `-t 24`, `-ngl 99 -fa 1 -ctk q8_0 -ctv q8_0 -b 2048 -ub 2048 -r 3`.

#### A. `Qwen3.8-27B-Q4_K_M` — 1× R9700 (`ROCm0`)
| Arm | `pp512` (t/s) | `pp1024` (t/s) | `pp2048` (t/s) | `tg128` (t/s) |
|---|---:|---:|---:|---:|
| Unmodified `r515` | `1304.32 ± 46.61` | `1353.95 ± 25.91` | `1624.73 ± 33.70` | `34.09 ± 0.02` |
| **PR #518 default** | **`1377.87 ± 1.61` (+5.6%)** | **`1394.78 ± 2.04` (+3.0%)** | **`1648.28 ± 2.44` (+1.4%)** | **`34.13 ± 0.02`** |
| PR #518 `GGML_CPU_GATHER_THREADS=0` | `1375.09 ± 3.69` | `1390.57 ± 2.22` | `1638.85 ± 3.99` | `34.12 ± 0.02` |
| PR #518 `GGML_SCHED_PAUSE_CPU_SPLIT=0` | `1374.25 ± 2.82` | `1389.33 ± 2.46` | `1634.11 ± 1.29` | `34.13 ± 0.00` |

#### B. `Qwen3.8-27B-Q4_K_M` — 2× R9700 (`-sm tensor`, warm interleaved)
| Arm | `pp512` (t/s) | `pp1024` (t/s) | `pp2048` (t/s) | `tg128` (t/s) |
|---|---:|---:|---:|---:|
| Unmodified `r515` | `828.07 ± 2.89` | `1076.97 ± 5.81` | `1613.87 ± 25.74` | `57.09 ± 0.60` |
| **PR #518 default** | **`1031.25 ± 3.78` (+24.5%)** | **`1497.44 ± 84.30` (+39.0%)** | **`1873.61 ± 11.88` (+16.1%)** | **`57.61 ± 0.67`** |
| PR #518 `GGML_SCHED_PAUSE_CPU_SPLIT=0` | `995.34 ± 6.81` | `1538.17 ± 62.65` | `1875.58 ± 13.84` | `56.94 ± 0.49` |

#### C. `Qwen4-35B-A3B-Q4_K_M` — 1× R9700 (`ROCm0`, warm-cache interleaved ABAB, 2 pairs × 3 reps)
| Arm | `pp512` (<16 MiB, t/s) | `pp1024` (>16 MiB cliff, t/s) | `pp2048` (32 MiB, t/s) | `tg128` (t/s) |
|---|---:|---:|---:|---:|
| Unmodified `r515` (warm 1 / warm 2) | `5010.53` / `5054.64` | `4133.92 ± 379.60` / `4580.02 ± 384.35` | `5357.65 ± 303.97` / `4869.06 ± 221.34` | `119.43` / `119.59` |
| **PR #518 default (warm 1 / warm 2)** | `5121.56` / `5005.60` (neutral) | **`5938.54 ± 8.22` / `5930.39 ± 18.43` (+36.2%)** | **`6033.77 ± 19.71` / `5973.67 ± 4.89` (+17.4%)** | **`120.50` / `120.40` (+0.8%)** |
