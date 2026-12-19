# wip/fix-moe-stage-table-stream-order-and-stack-dma-r565

Fixes missing cross-stream `order_event` barriers (`B4a`, `B4b`) and stack-buffer async H2D lifetime UB (`D-STACK`) in `moe_cache_stage_table` (`ggml/src/ggml-cuda/moe-expert-cache.cu`).

## Summary

- **Base**: `v20-c4b6890f8-r565` (base llama.cpp `c4b6890f8`, delivery tree `b5fb04620ccea7c08ef494a8e84771ce1a9d987e`, fork tip `b547ebf67`, PR repo `ee258d21`)
- **Target fold blocks**:
  - `patches/0008-rdna-boosts-block-0008-the-expert-cache-engine-slab.patch` + `patches/0012-rdna-boosts-block-0012-the-model-loader-graph-contex.patch` (`ggml/src/ggml-cuda/moe-expert-cache.cu`: `moe_cache_stage_table`)
- **Patch**: `0001-ggml-cuda-fix-moe-stage-table-stream-order-and-stack-dma.patch` (`1 file changed, 53 insertions(+), 32 deletions(-)`)
- **Patch SHA-256**: `be0487d446d55df544a2e64a2874ced84191972ebde0d29ecb1cedeb7b752cc9`

## Upstream Delta `r557 -> r565` (re-verification scope)

- `r557 -> r564`: `r558`/`r559` changed only block `0006` (`mmb.cu`, `test-backend-ops.cpp`); `r560` + `r563` changed block `0000` `src/llama-context.cpp` (draft-only: narrow-2 slab pin for an unshared draft, HOP-11 compute-buffer sharing declines Meta `-sm tensor` splits); `r561` folded PR #559 (blocks `0012`/`0016`/`0019`); `r562` changed block `0012` `moe-expert-cache.cu` (issue #556: 2 MiB THP pool VMA + Linux `MOE_HOST_POOL_KFD_REARM`, Linux-guarded); `r564` changed blocks `0010`/`0012` (exact fused Q6_K hc mixer).
- `r564 -> r565` (`debe9a73`, correctness audit A4, blocks `0006` + `0012`): the exact INT8-WMMA k-quant routed-expert path (`mkqk_*`, Q4_K/Q5_K/Q6_K on RDNA4) is now default ON: `ggml_cuda_moe_kq_i8_k_enabled()` (r565 `mmq-moe-kq-f16.cu:72-79`), entry `ggml_cuda_moe_kq_f16_mul_mat_id` (`:4826-4842`) -> `mkqf_mul_mat_id` (`:4656`) -> `mkqk_mul_mat_id` (`:4476`, `:4721`), dispatched from `ggml_cuda_mul_mat_q` (`mmq.cu:812`) and the gate/up pair (`mmq.cu:469`, `:497`). `mkqk` reads the expert weights straight from `w->data` (`mmq-moe-kq-f16.cu:4534-4535`, `:4559`) and allocates only `ctx.pool()` activation/descriptor buffers (`:4490-4522`). `common-context.cuh` (`:737-743`, +1 line), `mmq.cu`, `mmq-moe-kq.cuh` and `mmq-moe-kq-f16.cuh` change comments only.
- **Impact on this patch**: `r562` (`moe-expert-cache.cu`) is Linux-guarded and contract-neutral for this patch (r564 line numbers, unchanged in r565: `pool_mmap_thp_alloc` returns `nullptr` off Linux `:3815-3840`; `alloc_bytes` is read only by the Linux-only `pool_mmap_thp_pin`/`pool_mmap_thp_release` `:3854`/`:3885`; the KFD re-arm is an empty inline off Linux+HIP `:3791`; `table_pool_locked` keeps its lock/return contract). `moe-expert-cache.cu` is unchanged in `r565`. `r565`: `moe_cache_stage_table` is unchanged. The fix orders the stage copies against the compute stream (`order_event`) and keeps the DMA source alive; whichever kernel then reads the staged table on that stream is covered, so the fix stays correct. The consumer of the staged Q4_K experts changed OS-independently to `mkqk`, so both Bug D servers were re-run on `r565`. Verdict: bug still present; fix correct; no re-port (patch identical except the `From` line).

## Root Causes Fixed

1. **Shared `ensure_ordered()` Cross-Stream Barrier Helper**:
   - Hoisted `g_write_seq.load()` and factored `ensure_ordered()` with `ordered_valid[GGML_CUDA_MAX_DEVICES]` + `ordered_seq[GGML_CUDA_MAX_DEVICES]` (under `g_mutex`), recording `order_event` on `compute_stream` and waiting on `copy_stream` whenever `g_write_seq` has advanced since the last barrier (zero-overhead fast path when unchanged; clears sticky errors and returns `false` on failure without advancing `ordered_seq`).
2. **`D-STACK` (Stack-Local Async H2D Source in Pooled Hybrid Branch)**:
   - Replaced `cudaMemcpyAsync(t.prs_dev, prs_new.data(), ...)` (stack `std::vector` destroyed on scope exit while DMA is in flight) with persistent `t.prs_host.data()`, matching the two-tier and pinned branches.
3. **`B4a` (Pooled Hybrid Branch Cross-Stream Ordering & No-Op Skip)**:
   - Lifted `n_arena` and wrapped section `(b)` in `if (n_arena > 0)`, invoking `ensure_ordered()` strictly before `moe_cache_stage_kernel` reads `t.arena` on `copy_stream` (and skipping dead `t.prs_dev` upload + kernel launch when `n_arena == 0`).
4. **`B4b` (Pooled Two-Tier Branch Cross-Stream Ordering)**:
   - Inserted `ensure_ordered()` strictly before the per-expert copy loop and batched `moe_cache_stage_kernel`, ordering `copy_stream` reads of `t.arena` and `pool->base_dev` behind prior `compute_stream` arena fills and `pool_sink` D2H demotions.
5. **Pinned Branch Unification**:
   - Replaced the inline `ordered_seq` barrier in the pinned branch with `ensure_ordered()`, unifying all three `moe_cache_stage_table` branches.

## Verification (2x AMD Radeon AI PRO R9700 `gfx1201`, Windows WDDM / ROCm TheRock `7.18.26482`)

Rows tagged **`r565`** were measured on `v20-c4b6890f8-r565` with `A..E` co-applied; rows tagged **`r557`** were measured on `v20-c4b6890f8-r557` and are carried forward per the delta analysis above (identical patch code).

| Gate / Check | Status | Measured Result |
|---|---|---|
| Patch hygiene & `git apply --check --whitespace=error` | **PASS** | **`r565`**: Pure LF (`CR=0`), no BOM, ASCII-only, `git diff --check` clean; standalone + co-applied `A..E` / `E..A` on `r565` (`b5fb0462`) identical tree `af57d0f8f2140cc1e85ff64fdd9b0dd89a3675e9` |
| Windows/HIP full Release build (`-DLLAMA_BUILD_TESTS=ON`) | **PASS** | **`r565`**: `539/539` (`BUILD_RC=0`, fresh build dir, `-j4`, `-DLLAMA_BUILD_TESTS=ON`): `ggml-hip.dll`, `llama-server`, `llama-fit-params`, `llama-completion`, `test-backend-ops`, `test-arg-parser` linked; 0 new warnings in touched files |
| 3-arch HIP compile (`moe-expert-cache.cu`) | **PASS** | **`r555`** (not re-run on `r565`; `gfx1201` covered by the `r565` build): `gfx1100` (`10.4s`), `gfx1151` (`10.6s`), `gfx1201` (`10.7s`) -> `3/3 RC=0` (verified on identical TU at r555) |
| `test-arg-parser` & `test-backend-ops -o MUL_MAT_ID` | **PASS** | **`r565`**: `all tests OK`; `MUL_MAT_ID` `1617/1617` on `ROCm0`, `1617/1617` on `ROCm1` |
| Two-tier sub-complement `B4b` 3-turn 4K server (`Qwen3.8-Flash-Next-Q4_K_M`, `-sm tensor -c 131072 -ncmoe 22 --moe-cache-mib 6144 -lme auto`) | **PASS** | **`r565`**: `189/512 = 36.9%` sub-complement pool, `88` slots/table arena, `64` `-> STAGE`; Turn 1 (`3,434 tok`): `PP=51.47`, `TG=12.62`; Turn 2 (`3,629 tok`): `PP=76.28`, `TG=12.61`; Turn 3 (`3,806 tok`): `PP=91.04`, `TG=11.96 tok/s`; all HTTP 200, 0 `"!!!!"`, 0 `low_free_warn`, 0 `GGML_ASSERT`, 0 error lines |
| Full-mirror pooled hybrid `B4a + D-STACK` 3-turn 4K server (`Qwen4-35B-A3B-Q4_K_M`, `-sm tensor -c 32768 -ncmoe 12 --moe-cache-mib 4096 -lme auto`) | **PASS** | **`r565`**: `256/256 = 100.0% MIRROR` (`5,184 MiB`), `202` slots/table partial arena (`2,048 MiB/dev`); `staged in-place: set=330 served=330 declined=0`, `BULK 330 calls 14,362.9 MiB, 17,784 host DMAs`, `arena_copies=9,397.1 MiB` (`n_arena > 0`), `broken=0`, `server_rc=0`, 0 `GGML_ASSERT` / HIP errors; Turn 1 (`3,445 tok`): `PP=63.93`, `TG=69.55`; Turn 2 (`3,640 tok`): `PP=908.29`, `TG=86.58`; Turn 3 (`3,818 tok`): `PP=2,298.83`, `TG=88.34 tok/s`; all HTTP 200, 0 `"!!!!"`. Host-state note: the same command on the `r557` + A..E binaries the same day gives `PP=64.04/953.31/2,631.81`, `TG=72.78/91.00/92.58` and `set=330` (the earlier `r557` figures `921/2,692/2,831`, `set=726` reflect a different host state, not a code change) |
| Linux ROCm 10.2 delivery gates (incl. `scripts/gate-prefill-logits.sh`) | **not run** | No Linux host |
