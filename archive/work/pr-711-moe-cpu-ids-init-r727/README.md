# MoE `cpu_ids_dev` Cross-Stream Init Ordering & Rollback (`wip/fix-moe-cpu-ids-init-order-r722`)

## Base & Fold Target
- **Base release**: `v20-96585a55b-r722` (canonical tree `dde18b77f21fffd1aec52ec9963cb477419cd3c7`)
- **Branch**: `wip/fix-moe-cpu-ids-init-order-r722` (rebased from round 17j `0001-fix-cpu-ids-init-stream-order-and-rollback-17j.patch`; excludes `0002` since `base-r722` does not have `tot_dirty_fb`)
- **Target fold block** (by last-touch ownership in `origin/main:patches/`):
  - `ggml/src/ggml-cuda/moe-expert-cache.cu` -> block `0016`
  - `tests/CMakeLists.txt` -> block `0018`
  - `tests/test-moe-cpu-ids-init.cpp` -> new standalone unit test (folded with `0018`)

## Summary
Fixes a cold-path initialization race, partial-allocation leak, and host-allocation exception-safety gap in `ggml/src/ggml-cuda/moe-expert-cache.cu`:
1. Previously, `cudaMemset(t.cpu_ids_dev, 0xFF, ...)` enqueued asynchronously on the legacy default stream (stream 0) while `t.cpu_ids_dev`, `t.cpu_ids_cap`, and `t.cpu_ids_host` were published immediately. Non-blocking HIP compute streams (`hipStreamNonBlocking`) are not implicitly ordered with stream 0.
2. Before any GPU allocation, the sizing loop counts eligible tables and calls `init_pending.reserve(n_eligible)` inside `try/catch (const std::bad_alloc &)` (skipping with WARN and 0 GPU allocations if reservation fails).
3. For each eligible table, `host_buf.assign((size_t) cap, -1)` is pre-allocated inside `try/catch (const std::bad_alloc &)` *before* calling `cudaMalloc`. On host OOM, all four table fields are reset and `cudaMalloc` is never called.
4. A local RAII `cpu_ids_pending_guard_t` (destroyed before `device_guard` exits) guarantees that any uncommitted `dev != nullptr` is freed via `cudaFree` and its four table fields are cleared on any failure or exception path.
5. After queuing initialized allocations, a single `cudaStreamSynchronize((cudaStream_t) nullptr)` runs per device (cold path only; zero hot-path device sync). On success, a pure `noexcept` commit loop swaps pre-allocated `host_buf` into `t.cpu_ids_host`, publishes `dev`/`cap`, clears `cpu_ids_dirty`, and disarms the guard entry. On `cudaMalloc`, `cudaMemset`, or sync failure, affected buffers are freed and all four fields are reset so callers fall back to the unmasked GPU path.
6. Includes explicit `#include <new>` alongside `<cstdint>` and standard headers. Verified no other `cpu_ids_dev` initialization sites exist in `moe-expert-cache.cu`.

## Scope & Switches
- Correctness fix on cold-path sizing only; default `MOE_CPU_MISS_POOL=0` behavior unchanged.
- No new env var or CLI option added.
- Zero edits to `include/llama.h` or `common/common.h`.
- Zero edits to top-level `DIAGNOSTIC.md` or `ENVIRONMENT.md`.

## Patch Hygiene
- File: `0001-fix-moe-cpu-ids-init-order-r722.patch`
- Size: `32083` bytes
- SHA-256: `ea89a7d0dd7343871e27040002ed099634db3be568e19872a0ab13f67e49ee7e`
- Diffstat: `3 files changed, 664 insertions(+), 10 deletions(-)`
- Format: pure LF (`CR=0`), no BOM, pure ASCII (`non_ascii=0`)
- `git diff --check`: `RC=0`
- Forward/reverse `git apply --check --whitespace=error` on `base-r722`: `RC=0` / `RC=0`
- All 15 ordered overlay combinations (3 singles, 6 pairs, 6 triples) forward + reverse + byte-restore: `RC=0`

## Offline Release Unit Tests & Falsification
`tests/test-moe-cpu-ids-init.cpp` uses explicit `#include <cstdint>` (and `<algorithm>`, `<cstddef>`, `<cstdio>`, `<cstring>`, `<new>`, `<stdexcept>`, `<string>`, `<vector>`) with Release-active `CHECK_INIT()` macros (no bare `assert()`). Coverage:
- Normal path: zero `cpu_ids_dev` published before stream-0 sync; one stream-0 sync per device; all eligible tables filled `-1` and published.
- Mid-loop `cudaMalloc` failure: failed table stays unmasked; healthy tables published.
- Mid-loop `cudaMemset` failure: failed buffer freed immediately; healthy tables published.
- Stream-0 sync failure: all `init_pending` buffers rolled back and freed (`live_allocs == 0`, all 4 fields reset).
- `init_pending.reserve()` host OOM: `0` GPU allocations, `0` leaks, all 4 fields reset.
- Mid-loop `cpu_ids_host` pre-alloc failure (table 1): `0` GPU allocation on table 1 (`malloc_calls == 2`), all 4 fields cleared, tables 0 & 2 published cleanly.
- Defensive `push_back` failure (table 1): table 1 buffer freed immediately, `live_allocs == 2`, all 4 fields cleared, tables 0 & 2 published cleanly.

Results (all with `-DNDEBUG`):
- **Clang++** (`-std=c++17 -O2 -DNDEBUG -Wall -Wextra -Werror`): 0 warnings, default `64/64 PASS (RC=0)`, `--legacy-unord-publish` `4 fails (RC=1)`, `--legacy-no-rollback` `5 fails (RC=1)`, `--legacy-host-alloc-fail` `11 fails (RC=1)`.
- **MSVC** (`/std:c++17 /EHsc /O2 /DNDEBUG /W4 /WX /utf-8`): 0 warnings, default `64/64 PASS (RC=0)`, `--legacy-unord-publish` `4 fails (RC=1)`, `--legacy-no-rollback` `5 fails (RC=1)`, `--legacy-host-alloc-fail` `11 fails (RC=1)`.
- **Ninja-built** `test-moe-cpu-ids-init.exe` (SHA-256 `3c18d2f7f64e634378d2cde9fd13b89a17d3754bc95a2caacf5081974a7e62fe`, `39936` B): default `64/64 PASS (RC=0)`, all 3 legacy counterexamples `RC=1`.

Note: unit tests validate the host-side state machine via a mock CUDA backend; real-silicon initialization and active execution are verified below.

## Build & 3-Arch Untruncated Warning Audit
- Isolated Ninja rebuild (`build_pr4.log`): `RC=0`.
- `ggml-hip.dll` SHA-256: `7dbe4102fa74ff35de0e9777c9c8a571abba925335d0d742b767393351093ed1` (`679427072` B).
- ROCm `clang++` untruncated audit (`ggml/src/ggml-cuda/moe-expert-cache.cu`, `BASE` vs `PR`, normalized warning sequence):
  - `gfx1100`: `RC=0`, `16 == 16` warnings (`seq_equal=True`, `+0` new)
  - `gfx1151`: `RC=0`, `16 == 16` warnings (`seq_equal=True`, `+0` new)
  - `gfx1201`: `RC=0`, `16 == 16` warnings (`seq_equal=True`, `+0` new)

## Dual-R9700 (`gfx1201`) Real-Silicon Verification
Config: `Qwen4-35B-A3B Q4_K_M`, `-sm tensor -dev ROCm0,ROCm1 -ngl 99 -ncmoe 40 -fa on -t 8 -c 4096 -np 1 -lv 4`, `MOE_EXPERT_CACHE_MIB=1024`, read-only heatmap copy, `n_predict=96`, `temperature=0`, `seed=42`, `cache_prompt=false`, `ignore_eos=true`. `tokens_sha256` is SHA-256 of UTF-8 comma-joined decimal token IDs. Live loaded modules (8/8 core executables/DLLs) verified via Win32 Toolhelp32 snapshot against `manifest.json` on every process (`mods_ok=True`).

| Arm | `MOE_CPU_MISS_POOL` | Rounds | Stop RC | Live Modules | Elapsed (s) | `content_sha256` | `tokens_sha256` |
| --- | --- | ---: | ---: | --- | --- | --- | --- |
| `base_r722` | `0` | 1 | `0` | `8/8 OK` | `11.469` | `9bf94c53f323c679e904fd67ef10d74b6d9e785cc15ed992ffd7745ed3d0e721` | `86569ff2f576f6e686eaa2244e411482a799019e56ad1095627a0df98af0759c` |
| `pr4` | `0` | 1 | `0` | `8/8 OK` | `9.328` | `9bf94c53f323c679e904fd67ef10d74b6d9e785cc15ed992ffd7745ed3d0e721` | `86569ff2f576f6e686eaa2244e411482a799019e56ad1095627a0df98af0759c` |
| `pr4` | `1` | 2 | `0` | `8/8 OK` | `9.735 / 8.203` | `a9c023e1... / d521d8b6...` | `e9af99ac... / 3fe6ab05...` |

Split gate fields in `summary.json`:
- `off_parity=True`
- `pool1_init_and_exec_clean=True` (both rounds HTTP `200`, `96` tokens, `stop_rc=0`, `pool1_both_armed=True`, `batches=27862`, `jobs=42165`, `weight_read=17754.2 MiB`, `l2_ram=62794/63126 (99.5%)`, `gpu_timeouts=0`, `gpu_overflows=0`, `err_lines=0`)
- `pool1_rounds_sha_equal=False` (reported factually: without PR-6 RDNA4 CPU/GPU numeric parity, the two `POOL=1` rounds produced different token sequences `e9af99ac...` vs `3fe6ab05...`; no causal attribution is claimed between cache residency states)

Raw stderr transparency: `raw_abort_hits=2` on all 3 arms come verbatim from benign `common_fit_params` startup hint lines (`n_gpu_layers already set by user to 99, abort` and `always ends in a clean refusal rather than an allocator abort.`); zero CUDA, memset, init-sync, host-alloc, assert, or crash errors occurred.
