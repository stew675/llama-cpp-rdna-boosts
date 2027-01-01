# RDNA4 CPU/GPU Exact Parity & Per-Device Route Isolation (`wip/moe-cpu-pool-rdna4-parity-r722`)

## Base & Fold Target
- **Base release**: `v20-96585a55b-r722` (canonical tree `dde18b77f21fffd1aec52ec9963cb477419cd3c7`)
- **Branch**: `wip/moe-cpu-pool-rdna4-parity-r722` (strictly numerical alignment + fail-closed GPU GLU + per-device route isolation + legacy capacity isolation; excludes `policy-17c`, `17kperf`, and `tot_dirty_fb`)
- **Source provenance**:
  - Q4_K RDNA4 VDR4 exact dot + initial GPU-GLU deferral: `moe-cpu-pool*` hunks from `combined_01_02_03.patch`
  - IQ3_S / IQ2_S RDNA4 VDR2 exact dot + multi-wave fail-closed GPU-GLU: round `iq-17e` (`0001-iq3s-iq2s-rdna4-numeric-and-glu-wave-17e.patch`)
  - Per-device cooperative route isolation: round `17g` (`0003-rdna4-coop-route-isolation-17g.patch`) + concrete `gcnArchName` guard `17g5` (`0001-arch-exact-gfx12-generic-guard-17g5.patch`, rejecting `gfx12-generic` which shares `cc=0x1001200`)
- **Target fold block** (by last-touch ownership in `origin/main:patches/`):
  - `ggml/src/ggml-cuda/moe-cpu-pool.cu`, `moe-cpu-pool.h`, `moe-cpu-pool-kernels.h`, `moe-cpu-pool-plan.h`, `tests/test-moe-cpu-pool.cpp` -> block `0001`
  - `ggml/src/ggml-cuda/moe-cpu-pool-q4k-rdna4.h`, `ggml/src/ggml-cuda/moe-cpu-pool-iq-rdna4.h` -> new headers (folded with `0001`)
  - `ggml/src/ggml-cuda/moe-expert-cache.cu` -> block `0016` (single call-site pass of resolved route flag into planner)

## Summary
Aligns the opt-in CPU-miss expert pool (`MOE_CPU_MISS_POOL`, **default OFF unchanged**) bit-for-bit (0 ULP) with gfx1201 RDNA4 wave32 GPU execution for `Q4_K`, `IQ3_S`, and `IQ2_S`, and strictly isolates both cooperative routing and capacity planning per device:
1. **Q4_K RDNA4 VDR4 (`moe-cpu-pool-q4k-rdna4.h`)**: AVX2+FMA and portable scalar kernels matching `vec_dot_q4_K_q8_1_vdr4` + 4-group K accumulation + `16->8->4->2->1` XOR butterfly reduction.
2. **IQ3_S / IQ2_S RDNA4 VDR2 (`moe-cpu-pool-iq-rdna4.h`)**: AVX2+FMA and portable scalar kernels matching `vec_dot_iq3_s_q8_1` / `vec_dot_iq2_s_q8_1` + 4-group K accumulation + `16->8->4->2->1` XOR butterfly reduction.
3. **Multi-wave Fail-Closed GPU GLU**: Keeps physical doorbell `out_buf` at `MOE_CPU_POOL_OUT_BUF_FLOATS = 9984` (doorbell page `65152` B, strictly `< 64 KiB`) for `MOE_CPU_COOP_ROUTE_RDNA4_V1` multi-wave raw `[up, gate]` handoff to GPU `wait_acc_kernel` native activation (`ggml_cuda_op_glu_single`), and fails closed (`max_jobs == 0`, host validation rejected) instead of silently falling back to CPU `std::exp` when `wave_cap == 0` (e.g., `nrows_x=5120`).
4. **Route-Scoped Output-Buffer Planning Cap**: Defines `MOE_CPU_POOL_LEGACY_OUT_BUF_FLOATS = 8192` matching the verified `base-r722` capacity (`ggml/src/ggml-cuda/moe-cpu-pool-plan.h:56`). Exposes `moe_cpu_pool_device_coop_route(device, wtype)` with external linkage and enforces the `8192`-float cap in all three layers (partition planner in `moe-expert-cache.cu`, publisher + `moe_cpu_pool_publish_kernel` `out_buf_limit`, and host dispatcher validation) whenever `coop_route != MOE_CPU_COOP_ROUTE_RDNA4_V1` (`gfx12-generic`, `gfx1100`, `gfx1151`, CUDA, unsupported quants). Example: at `(ncols_x=2560, nrows_x=4608, n_tok=1)`, `GENERIC_CPU` stays strictly at `1` single-wave / `0` paired gate-up, while `RDNA4_V1` uses `2` / `1`.
5. **Per-Device Cooperative Route Isolation (`17g` + `17g5`)**: Bounded allowlist (`gfx1200`/`gfx1201`) verified against concrete `gcnArchName`; micro-bench cache keys isolated per route/order/AVX2 flag.
6. **Upstream `r722` Preservation**: 100% preserves all `ggml_host_alloc` changes in `ggml/src/ggml-cuda/moe-cpu-pool.cu`.

## Scope & Switches
- Opt-in CPU-miss pool remains **default `MOE_CPU_MISS_POOL=0` (OFF)** with zero overhead when off.
- No `policy-17c`, `17kperf`, or `tot_dirty_fb` changes included.
- No new env var or CLI option added.
- Zero edits to `include/llama.h` or `common/common.h`.
- Zero edits to top-level `DIAGNOSTIC.md` or `ENVIRONMENT.md`.

## Patch Hygiene
- File: `0001-moe-cpu-pool-rdna4-parity-r722.patch`
- Size: `141087` bytes
- SHA-256: `5d41d3ecdf1cb1cbd1407ea5f344014983bd3174b211ea57e7cf027d0e509836`
- Diffstat: `8 files changed, 2163 insertions(+), 154 deletions(-)`
- Format: pure LF (`CR=0`), no BOM, pure ASCII (`non_ascii=0`)
- Explicit `#include <cstdint>` / `<cstring>` and GCC `#pragma GCC optimize ("fp-contract=off")` guards verified in all new/modified headers and test reference helpers.
- `git diff --check`: `RC=0`
- Forward/reverse `git apply --check --whitespace=error` on `base-r722`: `RC=0` / `RC=0`
- All 15 ordered overlay combinations (3 singles, 6 pairs, 6 triples) forward + reverse + byte-restore: `RC=0`

## Offline Release Unit Tests & Falsification
`tests/test-moe-cpu-pool.cpp` covers:
- Q4_K RDNA4 VDR4 and IQ3_S / IQ2_S RDNA4 VDR2 exact dot (scalar vs AVX2 vs explicit `16->8->4->2->1` butterfly reference, `nb=1..13`, phase invariance, DEFAULT diverges).
- Multi-wave GPU-GLU geometry, `nrows_x=4992` vs `4993`/`5120` fail-closed bounds, 3 real 3-ULP `exp(-gate)` activation root-cause vectors, host `moe_cpu_pool_validate_host_glu_route` guard, subsequent-wave fallback/abort state machine, and 16-job 3-wave end-to-end worker pool run.
- Per-device cooperative route isolation (`17g` + `17g5`) and **legacy capacity isolation** (`GENERIC_CPU` vs `RDNA4_V1` at `(2560, 4608, 1)`: `1/0` vs `2/1`; `(2560, 640, 4)`: `12` vs `15` / multiwave `16`; `gpu_glu_multiwave=true` rejected when `!rdna4_extended_out_buf`).

Results (all with `-DNDEBUG`):
- **Clang++** (`-std=c++17 -O2 -DNDEBUG -Wall -Wextra -Werror`): 0 warnings, default `PASS (RC=0)`.
- **MSVC** (`/std:c++17 /EHsc /O2 /DNDEBUG /W4 /WX /utf-8`): 0 warnings, default `PASS (RC=0)`.
- **Clang++ Scalar** (`-DMOE_CPU_POOL_FORCE_SCALAR`): 0 warnings, default `PASS (RC=0)`.
- **Ninja-built** `test-moe-cpu-pool.exe` (SHA-256 `c26d28176f41e2f293ea48ed49d7aaed0be72257c36d2237d0bbcaef3bf32e51`, `343040` B): default `PASS (RC=0)`.
- All 6 counterexample modes return **`RC=1`** on Clang++, MSVC, and Ninja binaries:
  - `--falsify` (`RC=1`)
  - `--falsify-q4k-order` (`RC=1`)
  - `--falsify-iq-order` (`RC=1`)
  - `--falsify-route` (`RC=1`)
  - `--falsify-glu-fallback` (`RC=1`)
  - `--falsify-generic-cap` (`RC=1`)

## Build & 3-Arch Untruncated Warning Audit
- Isolated Ninja rebuild (`build_pr6.log`): `RC=0`.
- `ggml-hip.dll` SHA-256: `3e0f8447effc8977bd866b741efce8b3a7234f6248f77f15c592e9bfc5599c09` (`679436800` B).
- ROCm `clang++` untruncated audit (`BASE` vs `PR`, normalized warning sequence):
  - `moe-cpu-pool.cu`: `gfx1100` `2==2`, `gfx1151` `2==2`, `gfx1201` `2==2` (`RC=0`, `seq_equal=True`, `+0` new)
  - `moe-expert-cache.cu`: `gfx1100` `16==16`, `gfx1151` `16==16`, `gfx1201` `16==16` (`RC=0`, `seq_equal=True`, `+0` new)

## Dual-R9700 (`gfx1201`) Real-Silicon Exact Parity Verification
Config: `MOE_EXPERT_CACHE_MIB=1024`, `-ngl 99 -ncmoe 40 -fa on -t 8 -c 4096 -np 1 -lv 4`, read-only pristine heatmap copy, `n_predict=256`, `temperature=0`, `seed=42`, `cache_prompt=false`, `n_probs=5`, `return_tokens=true`, `ignore_eos=true`. All 16 runs exited cleanly with `stop_rc=0`, `mods_ok=True` (8/8 live Toolhelp32 module checks against `manifest.json`), `gpu_timeouts=0`, `gpu_overflows=0`. `tokens_sha256` is SHA-256 of UTF-8 comma-joined decimal token IDs.

| Workload | Topology | Arm | Doorbell (B) | `POOL=1` `batches` / `jobs` / `weight_read` | `OFF` vs `POOL=1` `c_eq` / `t_eq` / `p_exact` | First Diff / Base Logprob Mismatch | `OFF` / `ON` `tokens_sha256` |
| --- | --- | --- | ---: | --- | --- | --- | --- |
| `Qwen4-35B-A3B Q4_K_M` | 1x R9700 | `base_r722` | `57984` | `19927` / `61129` / `52242.2 MiB` | `False` / `False` / `False` | `tok@42`, `lp@1` (`-5.9249e-5` vs `-5.8772e-5`) | `f5922b07e5819434` / `0bc3efb259088888` |
| `Qwen4-35B-A3B Q4_K_M` | 1x R9700 | `pr6` | `65152` | `19962` / `58906` / `50258.8 MiB` | **`True` / `True` / `True`** | None (`max_lp_diff=0.0`) | `f5922b07e5819434` / `f5922b07e5819434` |
| `Qwen4-35B-A3B Q4_K_M` | 2x `-sm tensor` | `base_r722` | `57984` | `37492` / `59019` / `24891.2 MiB` | `False` / `False` / `False` | `tok@14`, `lp@1` (`-5.9845e-5` vs `-6.6640e-5`) | `0e81525fbe41a7cf` / `db3098b84e6203e5` |
| `Qwen4-35B-A3B Q4_K_M` | 2x `-sm tensor` | `pr6` | `65152` | `36841` / `58811` / `24780.1 MiB` | **`True` / `True` / `True`** | None (`max_lp_diff=0.0`) | `0e81525fbe41a7cf` / `0e81525fbe41a7cf` |
| `Qwen3.8-Flash-Next IQ3_S` | 1x R9700 | `base_r722` | `57984` | `6093` / `19246` / `22095.6 MiB` | `True` / `True` / `False` | `lp@2` (`-6.6521e-5` vs `-5.5076e-5`) | `2299aedb4e35425d` / `2299aedb4e35425d` |
| `Qwen3.8-Flash-Next IQ3_S` | 1x R9700 | `pr6` | `65152` | `6094` / `19345` / `22222.3 MiB` | **`True` / `True` / `True`** | None (`max_lp_diff=0.0`) | `2299aedb4e35425d` / `2299aedb4e35425d` |
| `Qwen3.8-Flash-Next IQ3_S` | 2x `-sm tensor` | `base_r722` | `57984` | `11979` / `18198` / `10507.1 MiB` | `False` / `False` / `False` | `tok@68`, `lp@5` (`-0.6476` vs `-0.6558`) | `b0dd8462fb19533c` / `c561590284ecd4f6` |
| `Qwen3.8-Flash-Next IQ3_S` | 2x `-sm tensor` | `pr6` | `65152` | `11979` / `20613` / `11856.9 MiB` | **`True` / `True` / `True`** | None (`max_lp_diff=0.0`) | `b0dd8462fb19533c` / `b0dd8462fb19533c` |

Default `MOE_CPU_MISS_POOL=0` conservation (`base_r722` `OFF` vs `pr6` `OFF`): 4/4 exact (`c_eq=True`, `t_eq=True`, `p_exact=True`, `max_lp_diff=0.0`).
Note: `IQ2_S` exactness is verified by the offline Release unit tests (scalar vs AVX2 vs explicit butterfly reference); live GPU verification covered `Q4_K_M` and `IQ3_S` across both `1x` and `2x R9700` topologies.
