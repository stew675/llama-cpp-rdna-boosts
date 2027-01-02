# moe-cpu-pool-rdna4-q6k-q80-r732

> Follow-up to `#712` (`archive/work/pr-712-moe-cpu-pool-rdna4-parity-r728/RESOLUTION.md`):
> closes the remaining RDNA4 (`gfx1200`/`gfx1201` wave32) CPU-vs-GPU bit-exact parity gap
> for `Q6_K` (VDR2) and `Q8_0` (VDR4) in `MOE_CPU_MISS_POOL`, rebased cleanly onto
> `v20-2836c22f3-r732` (canonical tree `7541cb1b5a33a6020f076e8c2f7e63b4f9097adf`).
>
> **Default `MOE_CPU_MISS_POOL=0` unchanged (fully inert, zero pool initialization).**
> **Zero hub header edits. Zero new environment variables.**

## Base & Attribution

- Base release: `v20-2836c22f3-r732` (upstream commit `2836c22f3`, canonical tree `7541cb1b5a33a6020f076e8c2f7e63b4f9097adf`).
- Direct continuation of `#712` (`archive/work/pr-712-moe-cpu-pool-rdna4-parity-r728/RESOLUTION.md`), which established RDNA4 wave32 exact alignment for `Q4_K`/`IQ3_S`/`IQ2_S`, the `9984` vs `8192` `out_buf` isolation contract, and multi-wave GPU GLU routing.
- Real-silicon numbers below were measured on **Windows 11 / dual AMD Radeon AI PRO R9700 (`gfx1201`)** only; `gfx1100` / `gfx1151` / `gfx1201` were compile-checked under the Windows ROCm `clang++` ABI (warning-parity only), offline unit tests ran as Windows Release binaries, and Linux builds/runs were not executed on this host.

## Scope, Target Fold Blocks & Files (5 files, 0 hub headers, 0 new env vars)

- **Target fold block mapping (`v20-2836c22f3-r732`)**: All 5 modified/added files (`moe-cpu-pool-q6k-q80-rdna4.h`, `moe-cpu-pool-plan.h`, `moe-cpu-pool-kernels.h`, `moe-cpu-pool.cu`, `tests/test-moe-cpu-pool.cpp`) belong to **block `0001`** (which introduces all existing CPU-pool headers/TU and `tests/test-moe-cpu-pool.cpp`). Block `0016` (expert-cache planner) reuses the existing route selector without any new hunk, and block `0018` already registers `test-moe-cpu-pool.cpp` without any new test file. This WIP submission is an incremental patch on top of canonical `base-r732`; post-fold `check-block-closure.py` across a re-cut block set is left to maintainer integration (upstream `r732` currently carries pre-existing baseline findings under strict closure checking).

| File | Change | Summary |
|---|---|---|
| `ggml/src/ggml-cuda/moe-cpu-pool-q6k-q80-rdna4.h` | New | Pure C++17 Scalar + AVX2+FMA exact kernels for RDNA4 wave32 `Q6_K` VDR2 (`n_groups=2`, `i=0..3` explicit FMA, outer FMA, `16->8->4->2->1` butterfly, `Z_2` row-phase invariant) and `Q8_0` VDR4 (`n_groups=16`, sign-extended `cvtepi8_epi16 + madd_epi16` avoiding `-128*-128` overflow, strict left-associative `dw*da`, outer FMA, `16->8->4->2->1` butterfly, `Z_16` row-phase invariant, bounds-checked `+64` AVX2 prefetch `if (kbx + 10 <= nb)`). Zero CUDA/HIP headers; zero OS-macro guards. |
| `ggml/src/ggml-cuda/moe-cpu-pool-plan.h` | Modified | Add `moe_cpu_q6k_order` and `moe_cpu_q80_order`; extend `moe_cpu_task_route`, `moe_cpu_bench_cache_key`, `moe_cpu_pool_glu_requires_gpu_act`, and micro-bench helpers. Non-RDNA4 / `wave64` / `has_warp_reduce_upstr && !has_no_dpp_xor` builds stay strictly on `MOE_CPU_ROUTE_GENERIC_CPU` (`*_ORDER_DEFAULT`, `8192` `out_buf`). |
| `ggml/src/ggml-cuda/moe-cpu-pool-kernels.h` | Modified | Include `moe-cpu-pool-q6k-q80-rdna4.h`; dispatch `Q6_K`/`Q8_0` RDNA4 orders to AVX2+FMA or scalar kernels; extend `moe_cpu_pool_validate_host_glu_route` and row/task helpers. |
| `ggml/src/ggml-cuda/moe-cpu-pool.cu` | Modified | Plumb `q6k_order` and `q80_order` through `moe_cpu_op_desc`, `execute_doorbell_request`, `run_or_fetch_cpu_bench_unlocked`, and `moe_cpu_pool_publish`. |
| `tests/test-moe-cpu-pool.cpp` | Modified | Update RDNA4 route-isolation checks (`Q6_K`/`Q8_0` -> `RDNA4_V1`, `9984` `out_buf`, `glu_requires_gpu_act=true`), add bit-exact tests including `Z_2`/`Z_16` row-phase invariance and `-128*-128` extremes, and add deterministic negative controls `--falsify-q6k-order` and `--falsify-q80-order`. |

## Static & Patch Hygiene

- Patch: `0001-moe-cpu-pool-rdna4-q6k-q80-r732.patch` (73536 B, SHA-256 `A1B7B95844D99375CDD50CF9F9D9A51D5B4DE4EB78C608FC3E429A95E19B0AFF`).
- Pure ASCII (`non_ascii=0`), pure LF (`cr=0`), no BOM, 0 private paths, 0 hub header edits, 0 new env vars.
- Forward `git -c core.autocrlf=false apply --check --whitespace=error` on clean `base-r732`: `RC=0` (round-trip byte-identical across all 5 files); reverse `git -c core.autocrlf=false apply -R --check --whitespace=error` on the applied `r732+PR-9` tree: `RC=0` (reverse on unmodified `base-r732` naturally returns `RC=1` since the new header does not exist there).
- `scripts/check-system-headers.py --diff-from HEAD~1`: `RC=0`, 5 files (1 judged whole, 4 on inserted lines), 1079 lines judged, 0 findings.

## Offline Release Verification (`-DNDEBUG`, 0 warnings)

| Toolchain | `test-moe-cpu-pool` | `test-moe-cpu-pool-oracle` | `test-moe-cpu-ids-init` |
|---|---|---|---|
| Clang++ (`-Wall -Wextra -Werror`) | PASS, 9/9 `--falsify*` `RC=1` (incl. `--falsify-q6k-order`, `--falsify-q80-order`) | PASS (301 checks), 11/11 `--falsify*` `RC=1` | PASS (64 checks), 3/3 `--legacy*` `RC=1` |
| Clang++ Scalar (`-DMOE_CPU_POOL_FORCE_SCALAR`) | PASS, 9/9 `RC=1` | PASS (301 checks), 11/11 `RC=1` | PASS (64 checks), 3/3 `RC=1` |
| MSVC (`/W4 /WX`) | PASS, 9/9 `RC=1` | PASS (301 checks), 11/11 `RC=1` | PASS (64 checks), 3/3 `RC=1` |

## 3-Arch ROCm Compile & Production DLL Audit

- ROCm `clang++` (`gfx1100` / `gfx1151` / `gfx1201` x `moe-cpu-pool.cu`, `moe-expert-cache.cu`, `mmvq-moe.cu`, `ggml-cuda.cu`): **12/12 `RC=0`**, **228 == 228 (+0)** warnings vs pure `base-r732` (`new_uniq=0` on every TU and arch).
  - Per arch: `moe-cpu-pool.cu` `2==2`, `moe-expert-cache.cu` `16==16`, `mmvq-moe.cu` `2==2`, `ggml-cuda.cu` `56==56` (`76==76` per arch).
- Production `ggml-hip.dll`: `base-r732` SHA-256 `330FF0CAEB54360237B2919EE4F483D2DC8C9C449B8DBBEE0075036B668E1283`; `r732+PR-9` SHA-256 `5A5E7A82842FA269AE5B2C9AFE003738D78F3C238D1EE04365518C76FE658240` (698542592 B).
- 12 forbidden/test-hook strings (ASCII and UTF-16LE): all `0`.

## Real-Silicon `gfx1201` HIP-vs-CPU 0-ULP Operator Probe

A standalone temporary HIP probe (excluded from the patch) compiled with the same Windows ROCm `clang++` numerical/codegen flags as `mmvq-moe.cu` (`--offload-arch=gfx1201`, `-O3`, `-DNDEBUG`, `-std=gnu++17`, `GGML_CUDA_DPP_XOR=1`, `GGML_HIP_WARP_REDUCE_UPSTREAM=0`, `MOE_DENSE=0`; standalone build omits DLL export/shared-library defines and links HIP runtime directly) ran `vec_dot_q6_K_q8_1_vdr2` and `vec_dot_q8_0_q8_1_moe` on R9700 (`gfx1201`, `warpSize=32`, `RDNA4=1`, `DPP_XOR=1`, `WARP_REDUCE_UPSTR=0`, `MOE_DENSE=0`) across 24 cases / 1185 rows (11 `Q6_K` / 481 rows, 13 `Q8_0` / 704 rows, covering `rows_abreast` rpb4/rpb1, item loop rpb4, odd `ncols`/`nrows`, `nb%4 in {0,1,2,3}`, `-128*-128` extremes, catastrophic cancellation, and `d8 < 0` zero-prod sign bit) and compared bit-for-bit against the exact same `Q8_1` bytes on CPU across 3 scalar and 2 AVX2+FMA Windows CPU builds:

| CPU Build | `scalar_vs_gpu` | `avx2_vs_gpu` | `generic_vs_gpu` (baseline) |
|---|---|---|---|
| Clang++ AVX2+FMA | `0/1185` mismatches, `sign_only=0`, `max_ulp=0`, `max_abs=0.0` | `0/1185` mismatches, `sign_only=0`, `max_ulp=0`, `max_abs=0.0` | `754/1185` mismatches, `max_ulp=1065353216`, `max_abs=1.0` |
| Clang++ Scalar | `0/1185` mismatches, `sign_only=0`, `max_ulp=0`, `max_abs=0.0` | N/A (`compiled_avx2=0`) | `754/1185` mismatches |
| MSVC `/W4 /WX /arch:AVX2` | `0/1185` mismatches, `sign_only=0`, `max_ulp=0`, `max_abs=0.0` | `0/1185` mismatches, `sign_only=0`, `max_ulp=0`, `max_abs=0.0` | `754/1185` mismatches |

## End-to-End Regression on Dual-R9700 Host (`Qwen4-35B-A3B-Q4_K_M`, 6 Single-GPU Server + 4 Dual-GPU Bench = 10/10 PASS)

All 10 runs (6 single-GPU `ROCm0` `llama-server` runs with token CSV / content UTF-8 SHA-256 verification + 4 dual-GPU `ROCm0/ROCm1` `-sm tensor` `llama-bench` runs) verified with Win32 Toolhelp32 loaded-module SHA-256 match against the single r2 production DLL (`5A5E7A82842FA269AE5B2C9AFE003738D78F3C238D1EE04365518C76FE658240` for all 9 PR-9 runs; `330FF0CA...` for `arm0_base_r732_off`), `stop_rc=0`, `during_concurrency_count=0` (zero concurrent llama/compiler/GPU tools), read-only prior copy (original prior SHA-256 `E456FEA9A9CD7F26B6FA7BD3F970E90733BFE4693A105086797982F83CCEB134` unchanged), `post_run_leftover_procs=[]`, and `tps_recalc_diff <= 3.56e-15` across all 6 server runs. Note on host noise: an unrelated CPU-only `pytest` unit-test process was sampled during `arm1_r2_off` (2 samples), `arm2_t2048_r1_auto` (8 samples), `arm2_t2048_r2_auto` (at least 10 samples; JSON cap of 10 saved), and `arm2_t2048_r2_off` (4 samples); all other 6 runs recorded `ext_hits_during=[]`. (Note: `Qwen4-35B-A3B-Q4_K_M` validates `Q4_K` E2E non-regression and default-OFF conservation; direct `Q6_K`/`Q8_0` GPU-vs-CPU numerical proof comes from the real `gfx1201` 24-case / 1185-row operator probe above.)

| Arm | Run | TG (t/s) | Delta vs OFF | L1 Hit% | `jobs` | `to`/`ovf` | `admits`/`tier` | Token / Content SHA[:12] |
|---|---|---:|---:|---:|---:|---|---|---|
| Arm 0 (`OFF` conservation) | `arm0_base_r732_off` | 13.9828 | - | 53.20% | - (0 pool lines) | - | - | `EE3322255393` / `75438A56D702` |
| Arm 0 (`OFF` conservation) | `arm0_pr9_off` | 15.3973 | - | 53.20% | - (0 pool lines) | - | - | `EE3322255393` / `75438A56D702` |
| Arm 1 (`1x`, 1 GiB, `n=512`) | `arm1_r1_off` | 15.6497 | - | 53.20% | - (0 pool lines) | - | - | `EE3322255393` / `75438A56D702` |
| Arm 1 (`1x`, 1 GiB, `n=512`) | `arm1_r1_auto` | 16.6123 | +6.15% | 54.27% | 58033 | 0/0 | 1/L2 | `EE3322255393` / `75438A56D702` |
| Arm 1 (`1x`, 1 GiB, `n=512`) | `arm1_r2_auto` | 16.5313 | +4.90% | 54.05% | 54442 | 0/0 | 1/L2 | `EE3322255393` / `75438A56D702` |
| Arm 1 (`1x`, 1 GiB, `n=512`) | `arm1_r2_off` | 15.7586 | - | 53.19% | - (0 pool lines) | - | - | `EE3322255393` / `75438A56D702` |
| Arm 2 (`2x tensor`, `t2048`) | `arm2_t2048_r1_off` / `r1_auto` | 28.51 / 28.65 | 1.00491x | 86.53% | - | - | 0/NONE | - |
| Arm 2 (`2x tensor`, `t2048`) | `arm2_t2048_r2_auto` / `r2_off` | 27.54 / 28.38 | 0.97040x | 86.53% | - | - | 0/NONE | - |

- Arm 1 swapped-pair geomean speedup: **+5.53%** (`1.05525x`), 0 timeouts, 0 overflows, byte-identical tokens/content vs `OFF`.
- Arm 2 `t2048` swapped-pair geomean ratio: **`0.98751x`** (dormant, `admits=0`/`bench=0`/`tier=NONE`; `r2_auto` overlapped concurrent host CPU `pytest`).
