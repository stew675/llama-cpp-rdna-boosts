# wip/fix-fit-wddm-local-vmi-and-moe-slab-headroom-r565

Fixes Windows WDDM `--fit on` over-packing discrete GPUs past WDDM's per-process `VMI.LOCAL.Budget` on multi-GPU host-expert MoE runs, eliminating the `0xC0000005` / TDR crash on Request 1.

## Summary

- **Base**: `v20-c4b6890f8-r565` (base llama.cpp `c4b6890f8`, delivery tree `b5fb04620ccea7c08ef494a8e84771ce1a9d987e`, fork tip `b547ebf67`, PR repo `ee258d21`)
- **Target fold blocks**:
  - `patches/0001-rdna-boosts-block-0001-CUDA-backend-scaffolding.patch` + `patches/0007-rdna-boosts-block-0007-the-small-kernels-norm.patch` (`ggml/src/ggml-cuda/wddm-mem.cu`)
  - `patches/0014-rdna-boosts-block-0014-the-streamed-KV-the-growable.patch` (`common/fit.cpp`)
- **Patch**: `0001-fit-wddm-clamp-local-vmi-and-moe-slab-headroom.patch` (`2 files changed, 124 insertions(+), 36 deletions(-)`)
- **Patch SHA-256**: `ae80bd511b915df6a463bdcd3377773516acdfb98f4478a85d1acc68e2681347`

## Upstream Delta `r557 -> r565` (re-verification scope)

- `r557 -> r564`: `r558`/`r559` changed only block `0006` (`mmb.cu`, `test-backend-ops.cpp`); `r560` + `r563` changed block `0000` `src/llama-context.cpp` (draft-only: narrow-2 slab pin for an unshared draft, HOP-11 compute-buffer sharing declines Meta `-sm tensor` splits); `r561` folded PR #559 (blocks `0012`/`0016`/`0019`); `r562` changed block `0012` `moe-expert-cache.cu` (issue #556: 2 MiB THP pool VMA + Linux `MOE_HOST_POOL_KFD_REARM`, Linux-guarded); `r564` changed blocks `0010`/`0012` (exact fused Q6_K hc mixer).
- `r564 -> r565` (`debe9a73`, correctness audit A4, blocks `0006` + `0012`): the exact INT8-WMMA k-quant routed-expert path (`mkqk_*`, Q4_K/Q5_K/Q6_K on RDNA4) is now default ON: `ggml_cuda_moe_kq_i8_k_enabled()` (r565 `mmq-moe-kq-f16.cu:72-79`), entry `ggml_cuda_moe_kq_f16_mul_mat_id` (`:4826-4842`) -> `mkqf_mul_mat_id` (`:4656`) -> `mkqk_mul_mat_id` (`:4476`, `:4721`), dispatched from `ggml_cuda_mul_mat_q` (`mmq.cu:812`) and the gate/up pair (`mmq.cu:469`, `:497`). `mkqk` reads the expert weights straight from `w->data` (`mmq-moe-kq-f16.cu:4534-4535`, `:4559`) and allocates only `ctx.pool()` activation/descriptor buffers (`:4490-4522`). `common-context.cuh` (`:737-743`, +1 line), `mmq.cu`, `mmq-moe-kq.cuh` and `mmq-moe-kq-f16.cuh` change comments only.
- **Impact on this patch**: This patch's files (`common/fit.cpp`, `ggml/src/ggml-cuda/wddm-mem.cu`) are unchanged from `r557` to `r565`. The `r560`/`r563` `llama-context.cpp` changes act only on draft contexts, which `llama-fit-params` and the tested `--fit on` server do not create. The `r565` `mkqk` path neither calls this patch's code nor uses its allocation hooks (it allocates the same class of `ctx.pool()` Q8_1 activation buffers as the routed MMQ it replaces). Verdict: bug still present; fix unchanged and correct; no re-port (patch identical except the `From` line). Static only: GPU rows measured on `r557`.
- **Linux ROCm / non-HIP**: The OS-independent parts (`common/fit.cpp` Parts 2a/2b/2c) also apply on Linux ROCm and non-HIP builds and were not run there (no Linux host). In particular Part 2b raises a discrete device's `--fit` margin to at least `ggml_backend_dev_slab_headroom_bytes()` (`1,664 MiB` on the test rig, i.e. up to `headroom - margin` extra MiB per device) when `--fit` itself overflows MoE experts to host; Linux HIP with `GGML_CUDA_SLAB=0` reports a zero headroom and is unaffected. The `wddm-mem.cu` clamp is Windows-only.

## Root Causes Fixed

1. **`ggml/src/ggml-cuda/wddm-mem.cu` (WDDM `VMI.LOCAL.Budget` clamp on discrete GPUs)**:
   - On Windows WDDM, `wddm_free()` only queried adapter-wide `D3DKMT_QUERYSTATISTICS` local usage and ignored the per-process `D3DKMT_MEMORY_SEGMENT_GROUP_LOCAL` `Budget` (`31,556 MiB` clamped vs `32,472 MiB` raw HIP free on 32 GiB R9700), causing `--fit` to overestimate usable VRAM by `916 MiB/GPU`.
   - Factored a thread-safe `wddm_vmi_api()` proc cache and added `wddm_local_vmi_avail()` (LOCAL segment group only, closing `open.hAdapter` unconditionally) to clamp `wddm_free()` on discrete GPUs (`!integrated`) to `Budget - CurrentUsage`. Leaves APUs/iGPUs untouched, preserves `GGML_CUDA_WDDM_FREE=0` as the kill-switch, and logs `(local-budget clamped)` once per device when clamping tightens `free_wddm`.
2. **`common/fit.cpp` (Part 2a + 2b + 2c -- MoE slab headroom & cross-device Step 4 guard)**:
   - **Part 2a (`common_fit_cache_reserve::margin()`)**: Added `any_host_experts` so when `host_total > 0` (e.g. explicit `-ncmoe`), every non-refused discrete GPU receives at least the `ggml_backend_dev_slab_headroom_bytes()` floor (`1,664 MiB`), while `+ arena` stays scoped only to devices with `host_bytes > 0`.
   - **Part 2b (Self-overflow MoE headroom in Step 3/4)**: Tracked `step2_over_budget` across Step 2 and, when `--fit` itself overflows MoE experts to host (`hp_nex > 0 && host_total == 0 && step2_over_budget`), raised discrete device margins to `max(margins[id], slab_headroom)` (`1,664 MiB`) before computing `targets[id]`, leaving dense models, fits-in-VRAM MoE models, larger `-fitt` margins, and APUs untouched.
   - **Part 2c (Step 4 monotonicity guard)**: Added `fits_up_to(mem_cand, max_id)` across all 5 Step 4 acceptance checks and guarded false-position `step_size` against cross-device violations so fitting `id > 0` cannot push `jd < id` past `targets[jd]`.

## Verification (2x AMD Radeon AI PRO R9700 `gfx1201`, Windows WDDM / ROCm TheRock `7.18.26482`)

Rows tagged **`r565`** were measured on `v20-c4b6890f8-r565` with `A..E` co-applied; rows tagged **`r557`** were measured on `v20-c4b6890f8-r557` and are carried forward per the delta analysis above (identical patch code).

| Gate / Check | Status | Measured Result |
|---|---|---|
| Patch hygiene & `git apply --check --whitespace=error` | **PASS** | **`r565`**: Pure LF (`CR=0`), no BOM, ASCII-only, `git diff --check` clean; standalone + co-applied `A..E` / `E..A` on `r565` (`b5fb0462`) identical tree `af57d0f8f2140cc1e85ff64fdd9b0dd89a3675e9` |
| Windows/HIP full Release build (`-DLLAMA_BUILD_TESTS=ON`) | **PASS** | **`r565`**: `539/539` (`BUILD_RC=0`, fresh build dir, `-j4`, `-DLLAMA_BUILD_TESTS=ON`): `ggml-hip.dll`, `llama-server`, `llama-fit-params`, `llama-completion`, `test-backend-ops`, `test-arg-parser` linked; 0 new warnings in touched files (3 pre-existing `-Wcast-function-type-mismatch` `GetProcAddress` casts are relocated, not added, by the `wddm_vmi_api()` factoring) |
| 3-arch HIP compile (`wddm-mem.cu`) | **PASS** | **`r555`** (not re-run on `r565`; `gfx1201` covered by the `r565` build): `gfx1100` (`3.0s`), `gfx1151` (`3.0s`), `gfx1201` (`3.0s`) -> `3/3 RC=0` (verified on identical `wddm-mem.cu` at r555; r557 touches only `mmb.cu` + `test-backend-ops.cpp`) |
| `test-arg-parser` | **PASS** | **`r565`**: `all tests OK`; `MUL_MAT_ID` `1617/1617` on `ROCm0`, `1617/1617` on `ROCm1` |
| `test-backend-ops -o MUL_MAT_ID` (`ROCm0` / `ROCm1`) | **PASS** | **`r557`**: `1609/1609` PASS on `ROCm0`, `1609/1609` PASS on `ROCm1` |
| `llama-fit-params` (`Qwen3.8-Flash-Next-Q4_K_M`, `-c 32768 -ctk q8_0 -ctv q8_0 -fa on -b 2048 -ub 2048 -lme auto -np 1`) | **PASS** | **`r557`**: `31556 MiB by WDDM (local-budget clamped)` vs `32472 MiB by HIP`; margins `1024 -> 1664 MiB`, `targets 29,842 / 29,842 MiB`; `-ts 18,31` (`ROCm0: 18L (1 ovf) 29,541/1,964`, `ROCm1: 31L (16 ovf) 29,388/2,118`). Controls: `GGML_CUDA_WDDM_FREE=0` (`64,846 MiB` free, `target=30,759`), `-fitt 2048` (`target=29,458`, `ROCm0 29,091/2,415`, `ROCm1 28,616/2,890`), `-ncmoe 18` (`ROCm0` target `1,664`, `ROCm1` target `6,902`), dense `Qwen3.8-27B-Q4_K_M` (`1,024 MiB` margins, `-c 32768 -ngl -1`) |
| Live `llama-server --fit on` (2 disjoint 4K turns, co-verified with Bug B-E) | **PASS** | **`r557`**: Turn 1 (`p1`, 3,434 tok): HTTP 200, 0 `"!!!!"`, `PP=79.73`, `TG=8.90 tok/s` (128 tok); Turn 2 (`p2`, 3,629 tok): HTTP 200, 0 `"!!!!"`, `PP=354.45`, `TG=10.10 tok/s` (120 tok); 0 crashes, 0 `ggml_cuda_low_free_warn`, 0 pool flushes |
| Linux ROCm 10.2 delivery gates (incl. `scripts/gate-prefill-logits.sh`) | **not run** | No Linux host |
