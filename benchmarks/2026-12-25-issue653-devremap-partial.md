# Issue #653 -- partial pinned-master MoE devremap current-routing repair (r643)

Date: 2026-12-25.  Blocks `0008` + `0012`.  No arithmetic change; upstream `llama_moe_cache` stays dormant.

## Finding

On the #640 plain no-slab raw-arena path (`--moe-cache-mib 576`, `-ncmoe 7 --host-experts pinned`,
`--spec-type draft-mtp --spec-draft-n-max 3`) the regression is the sync-free mirror `GGML_MOE_DEVREMAP`
with cold UVA on a PARTIAL pinned host master: every non-resident expert is encoded as a cold ID in a map
built one call BEFORE the residency policy sees the current routing, so an admission-rejected miss is read
in place from the pinned host master over PCIe inside the MoE kernel a call late, and an MTP verify batch
repeats that host read across token warps while promotion lags another call.  `GGML_MOE_DEVREMAP=0` or
`MOE_EXPERT_CACHE_COLD_UVA=0` removes the cliff; the #640 slab/plain fallback and `transport_decide` GATHER
are not the carrier.  The +359 MiB compute-buffer delta is the delivery cache's scheduler-side host-table
input copies vs upstream's borrowed compute banks; it is not the speed carrier and is unchanged.

## Fix

A partial pinned master (`table_cold_ok(t) && t.slots < t.n_experts`) is routed through the sub-mirror
miss/repair path (`devremap_pinned_partial_repair_locked` / `devremap_submirror_job_locked`, block `0008`).
Block `0012` uses the predicate in `devremap_prep_locked` / `moe_cache_remap_dev` (and sibling batching),
and `devremap_submirror_repair_batch` emits the pinned cold ID (`slots + expert`) for an admission-rejected
miss after running the policy on the CURRENT routing; admitted misses are filled before the GEMM.  Covering
host-pool mirror tables keep the async path; `GGML_MOE_DEVREMAP_SUBMIRROR=0` declines devremap for the
partial pinned master (eager path); `GGML_MOE_DEVREMAP=0` and `MOE_EXPERT_CACHE_COLD_UVA=0` are controls.

## Measurements (gfx1201 / ROCm 10.2 unless noted)

Qwen4-35B-A3B UD-IQ4_XS embedded MTP, `-c 8192 -ctk q4_0 -ctv q4_0 -fa on -ngl 99 -ncmoe 7 --host-experts pinned --moe-cache-mib 576`,
`GGML_CUDA_SLAB_MIN_ARENA_MIB=999999`, `MOE_EXPERT_HEATMAP=load`, `ROCBLAS_USE_HIPBLASLT=0`.

| arm | width-1 (`--spec-type none`) | draft `n_max 3` |
|---|---:|---:|
| pre-fix delivery | 47.2 t/s | 125.8-126.4 t/s |
| pre-fix `GGML_MOE_DEVREMAP=0` | 76.1 t/s | 129.2 t/s |
| fixed delivery | 75.5 t/s | 127.0-128.2 t/s |
| temporary ClassLRU A/B control (not shipped) | 77.8 t/s | 129.5 t/s |

gfx1100 (`fingon`), exact reporter model Qwen4-35B-A3B GSQ-RCO-IQ3_XXS, same flags:

| arm | draft n=128 | draft n=512 |
|---|---:|---:|
| pre-fix delivery | 154.1 t/s | -- |
| fixed delivery | 158.2 t/s | 160.7 t/s |
| temporary ClassLRU A/B control | 160.0 t/s | 164.3 t/s |

Gate 88 `scripts/gate-moe-devremap-partial.sh`: PASS on gfx1201 (`16c01822b96f`, `submirror_repairs=443`,
fallbacks 0, all four arms one hash) and gfx1100 (`ed72c371ab6f`, `submirror_repairs=440`).
