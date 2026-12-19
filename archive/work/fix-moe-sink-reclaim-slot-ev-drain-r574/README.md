# wip/fix-moe-sink-reclaim-slot-ev-drain-r574

Standalone surgical bugfix for the saturated-pool duplicate-reclaim missing `slot_state` and cross-device `slot_ev` drain race in `ggml/src/ggml-cuda/moe-expert-cache.cu`.

## Summary

- **Branch base**: `v20-c4b6890f8-r574` (`origin/main` `226d763e`, release commit `ae6ec03c`, base `llama.cpp` `c4b6890f8`, delivery tree `77b56e7540ed8f8a3997a4c22a72e8f97e2502f5`, fork tip `ad20e6c77`).
- **Build & GPU verification base**: `v20-c4b6890f8-r572` (`263197e3`, delivery tree `75d32cb512c6d5f911be12393eb900d9e73578d0`). Between `r572` and `r574`, `r573` (PR `#566`) touched 0 lines of `moe-expert-cache.cu` and `r574` (PR `#567`) touched only take-over/shrink/release sites outside the host-pool drain/reclaim code; `git apply --check --whitespace=error` passes cleanly with zero fuzz or offset on both `r572` and `r574`.
- **Target fold block**: `patches/0008-rdna-boosts-block-0008-the-expert-cache-engine-slab.patch`.
- **Patch**: `0001-ggml-cuda-check-slot_state-and-per-device-slot_ev-dr.patch` (`1 file changed, 35 insertions(+), 19 deletions(-)`).
- **Patch SHA-256**: `0c1ddbe2b9ba47cb9cef530cda100876a953dfc19c1088b98bae920e51324598`.
- **New env vars**: None (pure correctness invariant fix).

## Root Cause & Fix

1. **Missing `slot_state` / per-device `slot_ev` drain check in `access_locked()`**:
   - Normally, `pool_free_slot_locked()` -> `pool_reap_locked()` queries `pool->slot_ev[s * GGML_CUDA_MAX_DEVICES + d]` across all devices `d = 0..GGML_CUDA_MAX_DEVICES-1` before handing out a retired slot (`slot_state == 2`).
   - When the pool is saturated (`pool_free_slot_locked(*pool, 0) < 0`), `access_locked()` scans for a duplicate pool slot to reclaim for the arena victim's D2H demotion. Previously it skipped only `e2 < 0`, `e2 == victim`, `s2 == hsrc.pool_slot`, and non-duplicates, **without** checking `pool->slot_state[s2]` or `pool->slot_ev[s2 * GGML_CUDA_MAX_DEVICES + d]`. It then immediately issued `cudaMemcpyAsync(..., cudaMemcpyDeviceToHost, stream)` overwriting `pool->base + s_sink * host_bytes` and called `cudaEventRecord(ev, stream)` on `pool_slot_event()`, racing with any in-flight H2D copy on another stream (e.g., prefill `copy_stream`) or another device sharing the process-wide host pool.
2. **Sibling live-slot free loop (`pool_rerank_from_heat_locked`)**:
   - Already checked `slot_state[sl] != 1`, but freed live slots (`slot_state = 0`) for immediate overwrite without checking per-device `slot_ev` drain.
3. **Surgical fix**:
   - Factor the per-device event query loop out of `pool_reap_locked()` into `pool_slot_drained_locked(const host_pool_t & p, int s)` (clearing sticky CUDA/HIP errors via `(void) cudaGetLastError()` after each query).
   - In `access_locked()`'s saturated-pool duplicate scan, skip slots with `slot_state != 1` or `!pool_slot_drained_locked(*pool, s2)`. If every duplicate candidate is retiring or in flight, decline cleanly via `g_sink_decl_noslot++`.
   - Apply `!pool_slot_drained_locked(*pool, sl)` to the sibling live-slot free loop in `pool_rerank_from_heat_locked()`.

## Verification (2x AMD Radeon AI PRO R9700 `gfx1201`, Windows 11 WDDM, Adrenalin 26.12.1, TheRock ROCm 10.0.0)

| Gate / Check | Status | Measured Result |
|---|---|---|
| Patch hygiene & `git apply --check --whitespace=error` | **PASS** | LF-only (`CR=0`), no BOM, ASCII-only added lines, `--no-signature`, `git diff --check` clean; applies cleanly on `r572` (`75d32cb512`) and `r574` (`77b56e7540`) |
| `scripts/check-windows-portability.sh --diff-from <r572>` | **PASS** | `RC=0`, 1 file scanned, 0 violations |
| `scripts/check-hub-header-churn.py` | **PASS** | `--self-test` OK; 0 of 10 `HUB_HEADERS` touched |
| Windows HIP Release build (`-DLLAMA_BUILD_TESTS=ON`) | **PASS** | Clean `r572` base + fix builds; **0 new warnings** in `moe-expert-cache.cu` (`22 -> 22`, TU total `711 -> 711`) |
| 3-arch HIP compile (`moe-expert-cache.cu`) | **PASS** | `3/3 RC=0`: `gfx1201` (995,132 B), `gfx1100` (994,788 B), `gfx1151` (994,788 B) |
| `test-backend-ops -o MUL_MAT_ID` | **PASS** | `1617/1617` on `ROCm0`, `1617/1617` on `ROCm1` |
| 1x R9700 IQ3_S greedy SHA-256 + top-20 logprobs (`base` vs `fix`) | **PASS** | Bit-exact on all 3 requests (`R0_long=bd1fa420e0135f22`, `R1_en=505da2c69cd2407d`, `R2_long=bd1fa420e0135f22`): `meanKLD=0.000000`, `maxKLD=0.000000`, `top1=100.000%`, `probs_bitexact=True`; saturated-pool reclaims `122 -> 0` (`noslot: 4713 -> 4868`) |
| 1x R9700 IQ3_S prefill KLD (`4 x 2048`) | **PASS** | `base` PPL `7.6197`; `fix` vs `base`: `Mean KLD = 0.000000`, `Max KLD = 0.000050`, `Same top p = 100.000%` (identical to `base_r1` control) |
| 1x R9700 IQ3_S ABBA 6-rep speed (`base -> fix -> fix -> base`) | **PASS** | Zero regression: `base` `PP 64.72 t/s`, `TG 23.34 t/s` (`reclaimed=[59, 59]`) vs `fix` `PP 64.73 t/s`, `TG 23.24 t/s` (`reclaimed=[0, 0]`), identical SHAs on all reps |
| 2x R9700 Q4_K_M overflow 6-launch interleaved (`-sm layer -cmoe -lme auto`) | **VERIFIED (honest)** | `base` hit `37` unsynchronized reclaims across `6/6` launches (`5, 6, 3, 3, 9, 11`); `fix` reduced reclaims to `0` across `6/6` launches (`37 -> 0`, cleanly declined via `noslot++`). Honest note: `R1_en` (`28cd8c16`) bimodality still occurs (`base`: `4x 8b1d1820 / 1x 28cd8c16 / 1x af915a9d`; `fix`: `4x 8b1d1820 / 2x 28cd8c16` with `reclaimed=0`), confirming `28cd8c16` is a separate cache/cold-UVA residency trajectory divergence rather than this race. Within each mode, `fix` and `base` are bit-exact (`meanKLD=0.000000`, `probs_bitexact=True`). |
| Linux ROCm 10.2 delivery gates | **not run** | No Linux host |
