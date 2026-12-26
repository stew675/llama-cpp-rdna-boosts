# PR #645 Follow-Up: Auto-Policy Benefit Oracle, Graph/Fault Safety, Per-Stream Doorbell Pool, and Host-Pool Eviction Fencing

Follow-up hardening series for PR `#645` (`archive/work/pr-645-moe-cpu-miss-pool-r635/`) under active campaign `wip/moe-cpu-overlap/` (`wip/moe-cpu-overlap/README.md`).

Base: `v20-9c6a37dab-r646` (`9c6a37dab` + LF `rdna-boosts-all.patch` SHA-256 `92fea3e08e1fcaaa9ecfc31f0d3caa097a2f31e8ad4f44b8fbdab2620824387a` -> tree `6cc48f23d5198bdef67a78c743e401f9415978cf`).
Minimal prerequisites: **zero** (standalone 3-patch series; sequential forward and reverse `git apply --check --whitespace=error` exit `RC=0` on clean `v20-9c6a37dab-r646`).
Target fold blocks: **`0001`**, **`0012`**, **`0016`** (matching PR `#645`'s integration in `r642`; zero new, renumbered, or retired blocks; zero hub headers touched).
Default mode: **`MOE_CPU_MISS_POOL` remains opt-in, default OFF** (`unset`/`empty`/`0` -> `MOE_CPU_POOL_OFF`). This series does **not** propose default-on until Linux ROCm 10.2 3-arch gates, 128K long-context coherence, and two-slot purity are validated on maintainer hardware.

## Patches (3 files, pure LF, zero BOM, 0 non-ASCII added lines)

| File | Bytes | SHA-256 | Role |
| --- | ---: | --- | --- |
| `patches/0001-moe-cpu-pool-wall-step-ABBA-auto-policy-oracle-Dekke.patch` | `110228` | `1aa69b74daf8a522f87168ef1e0978a33088b88aab3425e29070fb28f93d2eec` | Wall-step ABBA auto-policy oracle, Dekker wakeup, 48 MiB L3-evicting bench, high-hit-rate stand-down |
| `patches/0002-moe-cpu-pool-graph-capture-invalidation-per-stream-d.patch` | `142314` | `d03cea2304b30cf012db413e82f75d45196721346b722909b8fe8e8ff280b69c` | Graph-capture invalidation, 4-slot per-stream doorbell pool, Dekker host-pool slot eviction fencing |
| `patches/0003-moe-cpu-pool-true-GPU-fallback-on-timeout-fault-with.patch` | `86374` | `8ad1bb264f8bcdd5e8f12eb6313b0303f972e30b4cc252f2f76eccd42453a0a3` | True GPU fallback on timeout/invalid/overflow with 16 B VRAM flag, fail-closed `mmvq-moe.cu`, fault-injection self-test |

Zero hub headers touched (verified against `scripts/check-hub-header-churn.py` `HUB_HEADERS`: `ggml/include/ggml.h`, `ggml/include/ggml-backend.h`, `include/llama.h`, `ggml/src/ggml-cuda/common.cuh`, `ggml/src/ggml-cuda/common-context.cuh`, `ggml/src/ggml-cuda/fattn-*.cuh`, `ggml/src/ggml-cuda/vecdotq.cuh`, `ggml/src/ggml-cuda/mm.cuh`, `ggml/src/ggml-cuda/mmq-vec-dot.cuh`, `ggml/src/ggml-cuda/quantize.cuh`, `common/common.h`, `src/llama-*.h`, `src/models/models.h` are all untouched).

### Touched Files and Resulting `r646` Git Blobs

| Status | File | Blob on `r646` + `0001..0003` |
| --- | --- | --- |
| `M` | `ggml/src/ggml-cuda/ggml-cuda.cu` | `9cfbd300238fbf60c82a7f77c5f53b8e5b540c1b` |
| `M` | `ggml/src/ggml-cuda/mmvq-moe.cu` | `56d8df5a3f37f14e47b95d7caea9b1144ddd1a87` |
| `M` | `ggml/src/ggml-cuda/moe-cpu-pool-plan.h` | `47c71be3bc79d62e9b44d13b1fe27c4a07b45dc5` |
| `M` | `ggml/src/ggml-cuda/moe-cpu-pool.cu` | `c70974fdbb73615aea4c17eba6ed5083d7c3adb7` |
| `M` | `ggml/src/ggml-cuda/moe-cpu-pool.h` | `61fcffbd3032256705567cc2d9d7287adef6fc83` |
| `M` | `ggml/src/ggml-cuda/moe-expert-cache.cu` | `6c587eb55da0955fd0fbd424c60c71716d2b37b0` |
| `M` | `tests/test-moe-cpu-pool.cpp` | `0e581e159515bca74b6f3b0d1150a333ae1153c7` |

### `r642` -> `r646` Delta Check

Across the 7 touched files, only `ggml/src/ggml-cuda/moe-expert-cache.cu` changed between `base-r642` (`2347993d6`) and `base-r646` (`7aacb44d3`, tree `6cc48f23d`): `+31/-8` lines from issue `#653` (`devremap_pinned_partial_repair_locked` / `devremap_submirror_job_locked` routing partial pinned masters through sub-mirror repair). All 3 patches applied cleanly with plain `git apply --whitespace=error` (zero conflicts, zero semantic overlap).

## 1-to-1 Resolution Checklist vs `archive/work/pr-645-moe-cpu-miss-pool-r635/RESOLUTION.md`

| Remaining Work Item | Status | Patch | Summary |
| --- | --- | --- | --- |
| 1. Benefit oracle for auto policy | Solved (opt-in) | `0001` | Time-windowed `us_per_pass` ABBA wall-step oracle with `400 ms` warmup and `A1/A2` drift retry, 1-step conservative backoff (`BACKOFF_ABBA`), `30 s` reprobe cooldown, rolling `>=95%` / `<92%` high-hit-rate stand-down gate, unbounded EMA calibrator excluding prefill windows, live mapped `live_pcie_q16`, Dekker `seq_cst` wakeup with `50 ms` hot window (eliminating the `5 ms` `wait_for` wake stall), and `48 MiB` L3-evicting startup micro-bench across all 5 quants. |
| 2. Graph-capture invalidation, timeout/fault fallback, per-stream doorbell reentrancy | Solved (opt-in) | `0002`, `0003` | `0002` adds `B1` graph-capture invalidation (`ggml_cuda_graph_mem_freed` on dormancy/fault/teardown and `STEADY_DMA_ONLY` entry/exit) and `B3` lazy `kMaxStreamSlots=4` per-stream doorbell pool (`bool bound`, 5th-stream fail-soft, single-slot fault isolation). `0003` adds `B2` true GPU fallback on timeout/invalid/overflow using a 16 B GPU-local VRAM flag `fb_flags_vram` with `(0,0)` single-thread `__shared__` broadcast, shared `__host__ __device__` `moe_cpu_fallback_resolve_glu_lane` with negative primary-ID guards, `table_gpu_cold_ready_locked` + fail-closed `mmvq-moe.cu`, and `status=4` overflow reporting. |
| 3. Host-pool slot lifetime fencing + `-sm layer` & server concurrency | Solved (opt-in) | `0002` | `0002` adds `B4` Dekker `seq_cst` host-pool slot eviction fencing (`cpu_readers` / `fence_slot_expert` + delayed async D2H fence promotion + multi-GPU shared `host_pool_t` lifetime guard). Validated on 2x R9700 `-sm layer` / `-sm tensor` and `llama-server -np 4`. |
| 4. Campaign remaining items (`wip/moe-cpu-overlap/README.md`) | Partial | `0003` | 32K `q8_0` coherence and `IQ3_S` MTP draft acceptance parity verified on Windows R9700. Prefill-side role, 128K coherence, two-slot purity, and scheduler-level overlap remain open. |
| 5. Linux ROCm 10.2 3-arch gates / `GGML_CUDA_SLAB=1` | Deferred | -- | Not run on this Windows host; required before any default-on proposal. |

## Environment Variables

Existing `ENVIRONMENT.md` sec. 69 variables are preserved unchanged; `0003` adds one test-only fault-injection knob:

| Variable | Default | Purpose |
| --- | --- | --- |
| `MOE_CPU_MISS_POOL` | `0` (OFF) | Mode selector: `0`/unset = inert legacy kill switch; `auto` = overflow-active with ABBA oracle & stand-down; `1` = force ON on overflow |
| `MOE_CPU_MISS_POOL_DEVREMAP` | `1` (ON) | Enable GPU-side `devremap` deterministic L2-miss partitioning (`0` disables) |
| `MOE_CPU_MISS_POOL_L2_ONLY` | `1` (ON) | Restrict CPU reads to L2 pinned RAM pool |
| `MOE_CPU_MISS_POOL_PCIE_FRAC` | auto-calibrated | Explicit PCIe DMA share in `[0.0, 1.0]` (disables auto-calibration when set; preserves Gate 87 `pcie_frac_updates=0` contract) |
| `MOE_CPU_MISS_POOL_THREADS` | `min(max_auto, max(1, cores - 1))` | Explicit CPU worker thread count |
| `MOE_CPU_MISS_POOL_MIN_COMMIT_MIB` | `2048` | Minimum OS pageable-RAM commit headroom floor (MiB) |
| `MOE_CPU_MISS_POOL_INJECT_FAULT` | unset (`none`) | Test-only fault injection: `timeout`, `invalid`, or `overflow` (exercises B2 true GPU fallback and per-slot isolation) |

## Verification Summary

### A. `v20-9c6a37dab-r646` Apply, Invariant, Compile, and Host Unit Test Gates

- **Apply hygiene**: Sequential forward (`0001`, `0002`, `0003`) and reverse (`0003`, `0002`, `0001`) `git apply --check --whitespace=error` exited **`RC=0`** on clean `base-r646` (`7aacb44d3`, tree `6cc48f23d`). `git diff --check base-r646..HEAD` exited **`RC=0`**.
- **Invariants**:
  - `MOE_CPU_MISS_POOL` default verified `MOE_CPU_POOL_OFF` in `moe_cpu_pool_parse_config()`.
  - `#pragma GCC optimize ("fp-contract=off")` in `ggml/src/ggml-cuda/moe-cpu-pool-kernels.h` untouched.
  - `static_assert(sizeof(moe_cpu_doorbell_page) == 57984u, ...)` and `< 65536u` intact at `moe-cpu-pool.cu:91-92`.
  - Gate 87 (`scripts/gate-moe-cpu-pool.sh`) log keys intact (`armed (`, `batches=`, `jobs=`, `pcie_frac_updates=`, `gpu_timeouts=`, `gpu_overflows=`, `doorbell=`).
- **Standalone host unit tests (`tests/test-moe-cpu-pool.cpp`)**:
  - ROCm `clang++` (`-std=c++17 -O2 -DNDEBUG -Wall -Wextra -Werror`, no `-mavx2`): compile `RC=0`, run `RC=0` (`12/12` PASS, `avx2=ON`, `max_ulp=0` all 5 quants), `--falsify` `RC=1`.
  - MSVC 2022 `/std:c++17 /O2 /DNDEBUG /W4 /WX /EHsc /arch:AVX2`: compile `RC=0`, run `RC=0` (`12/12` PASS, `avx2=ON`), `--falsify` `RC=1`.
  - MSVC 2022 `/arch:AVX2 /DMOE_CPU_POOL_FORCE_SCALAR`: compile `RC=0`, run `RC=0` (`12/12` PASS, `avx2=SCALAR`).
  - MSVC 2022 `/arch:SSE2`: compile `RC=0`, run `RC=0` (`12/12` PASS, `avx2=SCALAR`).
- **3-arch ROCm `clang++` compile check (`gfx1201`, `gfx1100`, `gfx1151`)**: `12/12 RC=0`, `0` new warnings:

| TU | `gfx1201` | `gfx1100` | `gfx1151` |
| --- | --- | --- | --- |
| `moe-cpu-pool.cu` | `rc=0`, `2` warns | `rc=0`, `2` warns | `rc=0`, `2` warns |
| `mmvq-moe.cu` | `rc=0`, `2` warns | `rc=0`, `2` warns | `rc=0`, `2` warns |
| `moe-expert-cache.cu` | `rc=0`, `14` warns | `rc=0`, `14` warns | `rc=0`, `14` warns |
| `ggml-cuda.cu` | `rc=0`, `54` warns | `rc=0`, `54` warns | `rc=0`, `54` warns |

*(Warning counts are pre-existing baseline header warnings; `moe-cpu-pool.cu` and `mmvq-moe.cu` carry only the pre-existing `quantize-types.cuh` warnings.)*

### B. Windows 11 / 2x Radeon AI PRO R9700 (`gfx1201`) Real-Silicon Results

*(Real-silicon runs were measured on the `r642` tree; the only `r642` -> `r646` delta across the 7 touched files is the orthogonal issue `#653` partial-pinned sub-mirror routing in `moe-expert-cache.cu`.)*

- **Patch 1 (`ab70adb6c`)**:
  - `S1` (`1024 MiB`, `t=12`): `auto` mean **`43.51 t/s`** (`+31.7%` vs `OFF` `33.04 t/s`; explicit `frac=0.20` `42.41 t/s`, `upd=0`), **`0` reprobes**, `to=0`, `ovf=0`.
  - `S3` (`8192 MiB`, `~98.4%` hit): `3/3` repeats immediately stood down via `high hit_rate >= 95% -> STEADY_DMA_ONLY`, **`0` false-positive `STEADY_ACTIVE`**, **`0` reprobes**, mean `96.4%` of `OFF` (`84.06`/`85.82`/`86.10` vs `88.54 t/s`).
  - `S4` (`llama-completion -lv 4`): `eval` `18.05 / 18.47 t/s` (`+18.5% / +21.3%` vs `OFF` `15.23 t/s`), `1` reprobe, coherent Python.
- **Patch 2 (`10884253d`)**:
  - `S3` (`8192 MiB`, `1x R9700`): both `AUTO` repeats emitted `graph invalidated (oracle_enter_steady_dma_only)` and hit **`91.57 / 92.75 t/s` (`100.4% / 101.7%`, mean `101.1%` of `OFF` `91.17 t/s`)**, `0` reprobes, `l2_fence_fallbacks=0`.
  - `S1` (`1024 MiB`, `1x R9700`): `auto` **`43.58 t/s`** (`+28.0%` vs `OFF` `34.05 t/s`), `frac=0.20` `43.16 t/s` (`upd=0`, Gate 87 PASS).
  - `llama-server -np 4` (`1x R9700`, `1024 MiB`): **8/8 HTTP 200** across 2x4 concurrent bursts, graceful `rc=0` exit, **8/8 coherent `reasoning_content`**, `l2_ram=115/115 (100.0%)`, `l2_fence_fallbacks=0`, `graph_invalidations=5` (`+td=6`).
  - `2x R9700 -sm layer` (`1024 MiB`, `-p 512 -n 256`): **`46.41 t/s` (`+7.9%` vs `OFF` `43.03 t/s`)**, clean dual-GPU teardown (`dev 1=2`, `dev 0=1`).
- **Patch 3 (`13ef9ef08` R1 special checks -> `0d15c179c` R2 full perf -> `9b9cad102` R3 final spot check)**:
  - **B2 Fault-Injection 0-ULP Proof (`R3`, 4/4 PASS)**: `F0_off`, `F1_inject_timeout` (`status=6`), `F2_inject_invalid` (`status=1`), and `F3_inject_overflow` (`status=4`) all produced exact byte-identical `521 B` output SHA-256 **`EEA2741636B973474BD8DD60B74BBE0DB0C220D9F3F3BAEF32BC350356FF4EC9`**, `gpu_fallbacks=2`, `graph_invalidations=2` (`+td=3`).
  - **32K Long-Context Coherence (`R1`, `q8_0` KV, `26,942` tok prefill + `255` tok decode)**: `rc=0`, `garble_slash=False`, `replacement_char=False`, **`l2_fence_fallbacks=894` live Dekker fence hits**, `to=0`, `ovf=0`, `0` `gpu_fallbacks`.
  - **MTP / Speculative Acceptance (`R1`, `Qwen3.8-Flash-Next IQ3_S` + `mtp-Qwen3.8-Flash-Next-Q4_0`)**: exact draft acceptance parity **`176/235 (74.894%)`**, mean len **`3.23`**, exact `1010`-char output match, **`+6.5%` throughput** (`4.58 vs 4.30 t/s`), `0` `gpu_fallbacks`.
  - **R2 Full Perf Recovery & R3 Spot Check**:
    - `S1` (`1024 MiB`, `AUTO`): R2 **`42.80 / 41.24 t/s`** (`+18.8% / +14.4%` vs `OFF` `36.04 t/s`), R3 **`42.63 t/s`**; oracle legs recovered to `gpu=0.837-0.846 / cpu=0.536-0.552 ms/pass` (`0` reprobes, `0` healthy fallbacks).
    - `S1` (`1024 MiB`, `frac=0.20`, Gate 87): R2 **`41.69 t/s`**, `upd=0`, `to=0`, `ovf=0`, `gpu_fallbacks=0`.
    - `S3` (`8192 MiB`, `AUTO`): R2 **`92.46 t/s` (`99.6%` of `OFF` `92.85 t/s`)**, R3 **`92.60 t/s`**, `STEADY_DMA_ONLY`, `0` reprobes, `0` fallbacks.
    - `2x R9700 -sm layer` (`1024 MiB`, `-p 512 -n 256`): R2 **`44.93 t/s` (`+3.7%` vs `OFF` `43.33 t/s`)**, clean dual-GPU teardown.
    - `2x R9700 -sm tensor` (`1024 MiB`, `-p 512 -n 256`): R2 **`44.17 t/s` (`-10.8%` vs `OFF` `49.51 t/s`)**, honest short-run probe amortization note: both devices cleanly backed off via `BACKOFF_ABBA -> STEADY_DMA_ONLY` with `0` faults and clean teardown (`dev 0=2`, `dev 1=2`), paying the one-time ABBA probe window inside a 256-token decode.

## Scope Notes

- Real-silicon testing was performed on **Windows 11 / 2x Radeon AI PRO R9700 (`gfx1201`)** only.
- Linux ROCm 10.2 3-arch Gate 87 / `GGML_CUDA_SLAB=1`, 128K long-context coherence, and two-slot acceptance purity were **not** run on this Windows host.
- `MOE_CPU_MISS_POOL` remains **opt-in, default OFF**.
