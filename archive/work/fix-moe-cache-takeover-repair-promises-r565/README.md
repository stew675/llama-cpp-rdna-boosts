# wip/fix-moe-cache-takeover-repair-promises-r565

Fixes six MoE expert-cache take-over repair promise hazards (`B1`, `B2`, `B3`, `C-W1`, `C-GTT`, `C-MIXED`) so skipped host-to-device weight copies (`moe_cache_take_over`) are always repaired if the arena shrinks, releases, or runs across Meta multi-subgraph passes.

## Summary

- **Base**: `v20-c4b6890f8-r565` (base llama.cpp `c4b6890f8`, delivery tree `b5fb04620ccea7c08ef494a8e84771ce1a9d987e`, fork tip `b547ebf67`, PR repo `ee258d21`)
- **Target fold blocks**:
  - `patches/0000-rdna-boosts-block-0000-foundational-iface-op-subtype.patch` (`ggml/src/ggml-cuda/mm.cu`, `ggml/src/ggml-cuda/mmvq.cu`)
  - `patches/0001-rdna-boosts-block-0001-CUDA-backend-scaffolding.patch` + `patches/0008-rdna-boosts-block-0008-the-expert-cache-engine-slab.patch` + `patches/0012-rdna-boosts-block-0012-the-model-loader-graph-contex.patch` (`ggml/src/ggml-cuda/moe-expert-cache.{h,cu}`)
  - `patches/0016-rdna-boosts-block-0016-the-server-prompt-admission.patch` (`ggml/src/ggml-cuda/ggml-cuda.cu`)
- **Patch**: `0001-ggml-cuda-fix-moe-cache-takeover-repair-promises.patch` (`5 files changed, 531 insertions(+), 75 deletions(-)`)
- **Patch SHA-256**: `81ad0a7cdf66a20dec19f39def7445032fef0560d985f40a1dd275abc2c65680`

## Upstream Delta `r557 -> r565` (re-verification scope)

- `r557 -> r564`: `r558`/`r559` changed only block `0006` (`mmb.cu`, `test-backend-ops.cpp`); `r560` + `r563` changed block `0000` `src/llama-context.cpp` (draft-only: narrow-2 slab pin for an unshared draft, HOP-11 compute-buffer sharing declines Meta `-sm tensor` splits); `r561` folded PR #559 (blocks `0012`/`0016`/`0019`); `r562` changed block `0012` `moe-expert-cache.cu` (issue #556: 2 MiB THP pool VMA + Linux `MOE_HOST_POOL_KFD_REARM`, Linux-guarded); `r564` changed blocks `0010`/`0012` (exact fused Q6_K hc mixer).
- `r564 -> r565` (`debe9a73`, correctness audit A4, blocks `0006` + `0012`): the exact INT8-WMMA k-quant routed-expert path (`mkqk_*`, Q4_K/Q5_K/Q6_K on RDNA4) is now default ON: `ggml_cuda_moe_kq_i8_k_enabled()` (r565 `mmq-moe-kq-f16.cu:72-79`), entry `ggml_cuda_moe_kq_f16_mul_mat_id` (`:4826-4842`) -> `mkqf_mul_mat_id` (`:4656`) -> `mkqk_mul_mat_id` (`:4476`, `:4721`), dispatched from `ggml_cuda_mul_mat_q` (`mmq.cu:812`) and the gate/up pair (`mmq.cu:469`, `:497`). `mkqk` reads the expert weights straight from `w->data` (`mmq-moe-kq-f16.cu:4534-4535`, `:4559`) and allocates only `ctx.pool()` activation/descriptor buffers (`:4490-4522`). `common-context.cuh` (`:737-743`, +1 line), `mmq.cu`, `mmq-moe-kq.cuh` and `mmq-moe-kq-f16.cuh` change comments only.
- **Impact on this patch**: `r562` (`moe-expert-cache.cu`) is Linux-guarded and contract-neutral for this patch (r564 line numbers, unchanged in r565: `pool_mmap_thp_alloc` returns `nullptr` off Linux `:3815-3840`; `alloc_bytes` is read only by the Linux-only `pool_mmap_thp_pin`/`pool_mmap_thp_release` `:3854`/`:3885`; the KFD re-arm is an empty inline off Linux+HIP `:3791`; `table_pool_locked` keeps its lock/return contract). `moe-expert-cache.cu` is unchanged in `r565`. `r565`: this patch's files (`mm.cu`, `mmvq.cu`, `ggml-cuda.cu`, `moe-expert-cache.{h,cu}`) are unchanged, and the repair still runs before the new `mkqk` consumer on both routes (r565 + A..E line numbers): per-op `ggml_cuda_mul_mat_id` repairs at `mm.cu:1089-1091` before `ggml_cuda_mul_mat_q` (`mm.cu:1154` -> `mmq.cu:812`); the fused gate/up pair calls `moe_cache_fusion_serve` (`mmq.cu:1223`, whose staged-lane repair is `moe-expert-cache.cu:14815-14817`) before `ggml_cuda_mul_mat_q_pair_impl` (`mmq.cu:1233`/`:1235` -> `:469`/`:497`). Because the consumer kernel of the repaired bytes changed OS-independently on RDNA4 (Qwen4-35B-A3B Q4_K_M experts), the Bug C GPU gates were re-run on `r565`. Verdict: bug still present; fix correct; no re-port (patch identical except `From` and the port note).

## Root Causes Fixed

1. **Lock-free Pending-Promise Counter (`g_pending_promises`) & Single Mutation Funnel (`set_taken_cpy_locked`)**:
   - Routed every mutation of `table_t::taken_cpy` through `set_taken_cpy_locked` and exposed `moe_cache_has_pending_promises()` so repair hooks run with one atomic load in steady state and remain active after `g_enabled` becomes `false`.
2. **`B1` (`stand_down_table_locked` / `moe_cache_shrink_step`)**:
   - Preserved the active `t.taken_cpy` alias when standing a table down and added a `g_tables` fallback scan in `moe_cache_repair_copy` so shrunk tables still locate and repair their skipped copy.
3. **`B2` + `C-GTT` (`moe_cache_release_arena` + disabled-cache repair)**:
   - Removed the `!g_enabled` gate from `moe_cache_repair_copy`, `moe_cache_fusion_serve`, `moe_cache_redirect_fused`, and `ggml_cuda_mul_mat_id` (`mm.cu`); installed `device_guard dg(device);` and replaced `fill_slot_from_host` with direct pool lookup (`expert_host_src` -> `copy_slot_from_src`, `retire=false`) plus a 1D/per-row `copy_slot_pageable` fallback avoiding ROCm pageable `cudaMemcpy2DAsync` faults.
4. **`C-W1` & `C-MIXED` (Weighted-down fusion stand-down & two-lane atomic promise consumption)**:
   - Made `ggml_cuda_mul_mat_id_weighted_down_try_fuse` (`mmvq.cu`) stand down whenever `moe_cache_enabled() || moe_cache_has_pending_promises()`, and extracted `moe_cache_get_table_locked(..., consume_promise)` so `moe_cache_redirect_fused` only consumes promises under one `g_mutex` lock after both lanes commit.
5. **`B3` (`cgraph`-scoped `moe_cache_pass_end`)**:
   - Scoped `moe_cache_pass_end(device, cgraph)` to clear only promises whose `taken_cpy` is referenced by `cgraph->nodes[n]->src[k]`, preserving pending promises for subsequent Meta child subgraphs while still dropping stale single-GPU CUDA/HIP graph promises.
6. **Deterministic Verification Hooks**:
   - Extended `MOE_EXPERT_TAKEOVER_FAULT` (`1|slab`, `2|shrink`, `3|release`) and wired `MOE_EXPERT_CACHE_SELFTEST=1` with deterministic GPU byte-verified `B1`, `B2`, and `B3` sub-tests (`0xDE` sentinel -> host master).

## Verification (2x AMD Radeon AI PRO R9700 `gfx1201`, Windows WDDM / ROCm TheRock `7.18.26482`)

Rows tagged **`r565`** were measured on `v20-c4b6890f8-r565` with `A..E` co-applied; rows tagged **`r557`** were measured on `v20-c4b6890f8-r557` and are carried forward per the delta analysis above (identical patch code).

| Gate / Check | Status | Measured Result |
|---|---|---|
| Patch hygiene & `git apply --check --whitespace=error` | **PASS** | **`r565`**: Pure LF (`CR=0`), no BOM, ASCII-only, `git diff --check` clean; standalone + co-applied `A..E` / `E..A` on `r565` (`b5fb0462`) identical tree `af57d0f8f2140cc1e85ff64fdd9b0dd89a3675e9` |
| Windows/HIP full Release build (`-DLLAMA_BUILD_TESTS=ON`) | **PASS** | **`r565`**: `539/539` (`BUILD_RC=0`, fresh build dir, `-j4`, `-DLLAMA_BUILD_TESTS=ON`): `ggml-hip.dll`, `llama-server`, `llama-fit-params`, `llama-completion`, `test-backend-ops`, `test-arg-parser` linked; 0 new warnings in touched files |
| 3-arch HIP compile (`ggml-cuda.cu`, `mm.cu`, `mmvq.cu`, `moe-expert-cache.cu`) | **PASS** | **`r555`** (not re-run on `r565`; `gfx1201` covered by the `r565` build): `12/12 RC=0` (`gfx1100/1151/1201`, verified on identical TUs at r555) |
| `test-arg-parser` & `test-backend-ops -o MUL_MAT_ID` | **PASS** | **`r565`**: `all tests OK`; `MUL_MAT_ID` `1617/1617` on `ROCm0`, `1617/1617` on `ROCm1` |
| Test C-1 (`MOE_EXPERT_CACHE_SELFTEST=1 test-backend-ops test -o ADD -b ROCm0`) | **PASS** | **`r565`**: `RC=0`, `180/180 tests passed`, `PASS: table slots=4 resident=4 hits=3 misses=13 fills=13 evictions=9`, `PASS: repair-promise selftest (B1=PASS B2=PASS B3=PASS)` |
| Test C-2 (`MOE_EXPERT_TAKEOVER_FAULT=0|1|2|3`, `Qwen4-35B-A3B-Q4_K_M`, 10 arms, greedy `-n 32 --temp 0 --top-k 1 --seed 1`) | **PASS** | **`r565`**: 10/10 `RC=0`, all bit-identical to the `f0` oracle and to `r557`: single-GPU WDDM `f0/f2/f3` SHA-256 `0ea2bb012fd14f77` (`182 B`, `f2`: `broken=24/repaired=24`, `f3`: `repair=1/release=1`); single-GPU `GGML_CUDA_SLAB=1` `f0/f1/f2/f3` `0ea2bb012fd14f77` (`f1/f2`: `broken=24/repaired=24`, `f3`: `repair=1/release=1`); 2-GPU `-sm tensor` `f0/f2/f3` `cd4c0a745301d992` (`177 B`, `f2`: `broken=48/repaired=48`, `f3`: `repair=1/release=1`) |
| Linux ROCm 10.2 delivery gates (incl. `scripts/gate-prefill-logits.sh` and native Linux `GGML_CUDA_SLAB=1`) | **not run** | No Linux host |
