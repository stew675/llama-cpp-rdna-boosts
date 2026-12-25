# Cap Non-Slab Pipeline Staging Depth Against Live Free VRAM Headroom

Base: `v20-6a72ead81-r628` (`ab323ce0`, `6a72ead81` + LF `rdna-boosts-all.patch` SHA-256 `14dec8678b30b6a2b49615d1740561c4dd57caf5d1b0c0009709c6365abc7ff7` -> tree `523331c40f47e59252ccacf4182fab4dba511169`).
Minimal prerequisites: **zero** (standalone forward and reverse apply `RC=0` with `--whitespace=error` on pure `v20-6a72ead81-r628`).
Target fold block: **`0019`** (`0019-rdna-boosts-block-0019-two-lane-prefill-for-a-draft-.patch`, which owns `ggml_backend_sched_pipe_begin`; note that `sched_pipe_free_vram_rule` and `sched_pipe_choose_bufs` are originally defined in `0000` and amended in `0008` and `0012` - maintainer may fold by line ownership across those blocks).

## Patch (1 file, pure LF, no BOM, 100% ASCII)

| File | Bytes | SHA-256 | Target file delta | Resulting blob on `r628` |
| --- | ---: | --- | --- | --- |
| `patches/0001-sched-cap-non-slab-pipeline-staging-depth-against-li.patch` | `16,577` | `2816cb0856ed84fdccdeee1550c46b49276f6a478da526933dae8b0df3172fba` | `ggml/src/ggml-backend.cpp` (`+182 / -18`) | `c892eeb63a058798384e4585562a5a866d09f87f` |

Zero hub-header changes (`include/llama.h`, `common/common.h`, `ggml/include/*.h`, `ggml-cuda/common-context.cuh` untouched).

## Problem

On Windows WDDM (`-sm layer`, Large-KV `W2_F2` shape where no slab-backed transport is active), `sched_pipe_choose_bufs()` fell back to `sched_pipe_free_vram_rule()`. When live free VRAM had already dropped to `0.0 MiB` (`fr == 0`, `tot > 0`), the legacy rule treated free VRAM as unknown and returned depth **`3`**, triggering a `3 x 850 MiB = 2,550 MiB` non-slab pipeline staging allocation attempt against `0.0 MiB` free VRAM.

## Mechanism & Safety

- **Live headroom cap on slab-inactive devices**: `sched_pipe_choose_bufs()` queries `ggml_backend_dev_memory()` across `GPU` and `ACCEL` backends (explicitly excluding `META` so multi-GPU tensor-split sums are never mixed with per-device headroom) and caps staging depth against the aligned `768 MiB` floor (matching `ggml_backend_cuda_context::optional_alloc_min_free_bytes()` default/override/`+256`/clamp/rejection rules in `ggml-cuda/common-context.cuh`).
- **Clean `0`-buffer fallback and recovery**: When usable headroom cannot hold even 1 staging buffer, depth clamps to `0` and the scheduler falls back cleanly to the serial/gather path. Once headroom recovers on a later graph, staging re-enables automatically.
- **Growth-while-held re-cap & shrink**: In `ggml_backend_sched_pipe_begin()`, `pipe_size_grew` is captured before updating `pipe_size`. When a held staging ring grows, depth is re-capped against the enlarged buffer size; dropped slots are synchronized and released via `stage_release`, clearing `pipe_base`/`pipe_n_ent` and releasing `pipe_held` when shrinking to `0`.
- **Per-scheduler transition logging**: Logs depth cap transitions once per scheduler instance (resetting when uncapped), eliminating global static cross-scheduler suppression.
- **Overflow guard**: Guards `buf_bytes > SIZE_MAX - 512u` before computing `slot_bytes = buf_bytes + 512u`.
- **Linux `SLAB=1` non-regression**: When a device reports `slab_depth > 0`, `sched_pipe_choose_bufs()` returns early before any live VRAM query (`0` extra `ggml_backend_dev_memory()` calls, `0` cap logs), remaining bit-identical to stock `r628`.

## Kill Switch & Gate Note

- **`GGML_SCHED_PIPE_WDDM_CAP=0`** restores exact pre-patch legacy depth behavior, including `fr == 0 && tot > 0 -> 3` (verified by independent `base_parity` harness against pre-patch `aefff2496` source).
- **`scripts/gate-stage-keepup.sh` Section E**: Pins `GGML_SCHED_PIPELINE_BUFS=3` and checks for `3 buffer(s)`. On Linux slab-active devices it is unaffected (early return before the cap). On a WDDM / slab-inactive host with low free VRAM, running Section E requires `GGML_SCHED_PIPE_WDDM_CAP=0`. There are zero log/env substring collisions across `scripts/gate-*.sh`.

## Known Advisory Notes (non-blocking)

- In `ggml_backend_sched_pipe_begin()`, the `all_released` loop checks `sched->backends[sched->pipe_backend[b]]` for unallocated dropped slots (`pipe_base[b] == NULL`, zero-initialized `pipe_backend[b] == 0`). This is unreachable in standard CLI/`llama_context` paths (GPU backends are always placed before CPU, `-sm tensor` uses META which disables `pipe_on`, and only CUDA implements both `stage_buffer` and `stage_release`), and only reachable via a direct C-API caller passing `[CPU, GPU]` in `llama_model_params::devices`.
- No standalone C++ unit test is bundled inside this single-file patch; the independent host UT (`171` assertions + falsification) is summarized below.

## CPU Verification Gates

- **Apply hygiene**: Forward and reverse `git apply --whitespace=error` `RC=0` on both `r619` (`aefff2496`) and fresh `r628` (`6a72ead81` + LF `rdna-boosts-all.patch` -> tree `523331c40f47e59252ccacf4182fab4dba511169`), resulting `ggml/src/ggml-backend.cpp` blob `c892eeb63a058798384e4585562a5a866d09f87f`.
- **ROCm `clang++` compile parity**: `RC=0`, `0` errors, `0` warnings (`+0 / -0` vs base).
- **MSVC 14.42 compile parity** (`/std:c++17 /W3 /O2 /DNDEBUG`): `RC=0`, `0` errors, `+0` new warnings (`4` pre-existing warnings in both base and HEAD).
- **Independent Release host UT** (directly includes HEAD `ggml/src/ggml-backend.cpp`): `171` positive assertions passed (`0` failures) covering default headroom ladder, `META` exclusion, `CAP=0` legacy parity, floor env overrides (`GGML_CUDA_OPTIONAL_ALLOC_MIN_FREE_MIB`, `GGML_CUDA_LOW_FREE_MIB`, `GGML_CUDA_MIN_FREE_MIB`), growth-while-held full (`1 -> 0`) and partial (`2 -> 1`) shrink, recovery, `SLAB=1` early return (`mem_calls=0`), per-scheduler logging, and `SIZE_MAX` boundary. Negative falsification exited `RC=1` as expected (`ring_bytes > headroom` on uncapped legacy path).

## Real-Silicon Verification (Windows 11 / 2x Radeon AI PRO R9700, `gfx1201`, `r628`)

*(Note: Linux ROCm 10.2 / `GGML_CUDA_SLAB=1` gates were not run on this Windows host.)*

- **GPU Backend Unit Tests (`ROCm0`)**:
  - `test-backend-ops -b ROCm0 -o MUL_MAT_ID`: `1793/1793` passed (`RC=0`, `65.51s`).
  - `MOE_EXPERT_CACHE_SELFTEST=1 test-backend-ops -b ROCm0 -o ADD`: `180/180` passed, `B1=PASS B2=PASS B3=PASS` (`RC=0`, `5.59s`).
- **Same-binary A/B matrix** (`bin_r628_w2pipe`, `seed=42`, 1 warmup + 2 measured reps, `n_gen=256`, `MOE_EXPERT_HEATMAP=load`, zero PDH polling, `GPU_PROCS=0` before/after):

| Arm | Shape / Toggle | Warmup PP/TG | Rep0 PP/TG | Rep1 PP/TG | Mean PP/TG | `d_med` / `v_med` / `v_p90` (ms) | `L1 h` / `L2 MiB (h)` / `h2d` | `id/prom` | Peak WS / Priv (GiB) | `errs/fb/rc` |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `P1_F2_cap_on` | `W2_F2` default (`CAP=1`) | 800.04 / 78.16 | 787.71 / 78.76 | 390.39 / 83.40 | **589.05 / 81.08** | 6.079 / 35.302 / 43.642 | 0.9861 / 2437.5 (1.0000) / 0.70 | 46 / 46 | 8.92 / 7.20 | 0 / 0 / 0 |
| `P2_F2_cap_off` | `W2_F2` (`CAP=0`) | 821.85 / 83.52 | 791.02 / 83.17 | 383.50 / 79.77 | **587.26 / 81.47** | 5.648 / 33.040 / 42.908 | 0.9861 / 2437.5 (1.0000) / 0.70 | 46 / 46 | 6.85 / 7.23 | 0 / 0 / 0 |
| `P3_F1_full_vram` | `W1_F1` default ON | 822.66 / 102.83 | 891.82 / 95.74 | 854.77 / 97.20 | **873.30 / 96.47** | 5.570 / 27.979 / 28.696 | 0.0 / 0.0 (0.0) / n/a | 48 / 0 | 3.85 / 5.04 | 0 / 0 / 0 |

- **Exact 0-ULP SHA-256 Parity**: `warmup` / `rep0` / `rep1` = `e65c93d2fc136cb8` / `37aa0bee626f0997` / `b1591b9cbbe437a3`; `P1 == P2 == P3` (`all_eq=true`).
- **Key Log Excerpts**:
  - `P1_F2_cap_on`:
    `0.35.165.581 I sched_pipe_choose_bufs: pipeline staging depth capped 1 -> 0 on slab-inactive device(s): 0.0 MiB live free VRAM, 768.0 MiB floor (usable headroom 0.0 MiB), 850.0 MiB per buffer -> falling back to serial/gather path (set GGML_SCHED_PIPE_WDDM_CAP=0 to restore legacy behavior)`
  - `P2_F2_cap_off`:
    `0.33.851.580 I ggml_backend_sched_pipe_begin: pipeline staging: 4 host-weight split(s), 3 buffer(s) of 850.0 MiB (the largest set, sized once; free VRAM at startup (no slab-backed transport))`
- **Observation**: Eliminates the `3 x 850 MiB = 2,550 MiB` staging allocation on `0.0 MiB` free VRAM with `0` errors, `0` fallbacks, exact `0-ULP` parity, `+1.79 t/s` PP mean, `-0.39 t/s` TG mean, and zero `W1_F1` regression (`96.47 t/s` TG, `id=48`, `L2=0.0 MiB`). Both `P1` and `P2` still logged `ggml_cuda_low_free_warn` earlier during model/KV allocation (`0.21-0.22s`, before `sched_pipe_choose_bufs` at `0.35s`) and both showed `rep1 pp~383-390`, confirming the `rep1` PP dip is unrelated to the staging buffers.
