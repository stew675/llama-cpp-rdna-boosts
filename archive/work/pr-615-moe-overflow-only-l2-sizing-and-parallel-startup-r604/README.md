# moe-overflow-only-l2-sizing-and-parallel-startup-r604

Three standalone, bisectable commits on top of `v20-6a72ead81-r604` + `#613` + `#614`.

- **Upstream release**: `v20-6a72ead81-r604` (`origin/main` `648f270d0e107c4dafa9172ecffd30f173942fba`, base `6a72ead81`, `base_tree` `ad1374cb99ebff22069537737abc469c39f47fc1`, release `tree` `81d773e329b5db177e24f4b66b87197ae3dfedb8`).
- **`rdna-boosts-all.patch` SHA-256**: `117b9badcd89bbada992f7e245b17838e164ff209acf8b4b4a5060402f64f658`.
- **Branch / Campaign**: `wip/moe-overflow-only-l2-sizing-and-parallel-startup-r604`.
- **Live PR**: `#615`.
- **Minimal prerequisites**: `#613` (`moe-tensor-split-prefill-staging-r604`) + `#614` (`moe-tensor-split-cold-handoff-and-l2-sink-r604`). Zero dependency on `#616` or `#617`.

## 7-PR Series Map (`#611` - `#617`)

| PR | Focus | Prereqs |
|---|---|---|
| `#611` | H1 telemetry denominator, heatmap hygiene, MTP tail-skip | none |
| `#612` | MoE host-lane safety guards + opt-in identity no-split | none |
| `#613` | Split-aware coalesced prefill spans + meta zero-copy L1 staging | none |
| `#614` | Split decode cold-miss peer handoff + shared L2 eviction sink | none |
| **`#615` (this PR)** | Overflow-only L2 sizing, `qd=8` parallel startup, direct L2 prefill fill | `#613` + `#614` |
| `#616` | Two-tier span ring (`16L+64c`) + cross-device peer reuse | `#613` + `#614` |
| `#617` | Parallel `qd=12` decode-miss waves + sub-mirror batch repair | `#614` (co-applies with `#613`) |

> **Platform validation note**: Validated on Windows 11 + 2x AMD Radeon AI PRO R9700 (`gfx1201`, 32 GiB each, AMD PRO driver `32.0.31036.5004`, 64 GiB RAM, fast NVMe `F:`); Linux ROCm 10.2 / `GGML_CUDA_SLAB=1` delivery gates have not been run yet (no native Linux host) -- ready for maintainer Linux validation and adaptation.

## Commit Manifest

| # | Patch file | `+ins / -del` | Bytes | SHA-256 | Target fold block(s) | Switch / default |
|---|---|---:|---:|---|---|---|
| `0001` | `0001-ggml-cuda-overflow-only-host-pool-L2-sizing-with-water.patch` | `+667 / -27` | 45,265 | `53a281cacdd679b997277f4cb3dbaf7da152e387fe09217a1fbe69ecfc518f6f` | `0008` | `MOE_HOST_POOL_OVERFLOW_ONLY=1` (default ON; `=0` legacy uniform) |
| `0002` | `0002-ggml-cuda-coalesced-qd8-parallel-startup-identity-place.patch` | `+551 / -37` | 36,517 | `a37bf11c94a00722e61c30c17175400fb1873af8f369620145f5c2135c79bddb` | `0008` | `MOE_STARTUP_FILL_PARALLEL=1` (default ON; `=0` serial) |
| `0003` | `0003-ggml-cuda-direct-L2-prefill-fill-and-dead-startup-bounc.patch` | `+157 / -10` | 14,982 | `9175bf5914a5201f92939aa32c52e1bdbbbdd97e8868b144d80aaf384573523b` | `0008` | Follows `MOE_HOST_POOL_OVERFLOW_ONLY=1`; includes `[F2]` dedup fix |

Net diff across 2 files (`ggml/src/ggml-cuda/moe-expert-cache.cu`, `ggml/src/ggml-cuda/moe-host-pool-overflow-plan.h` [new, 195 lines]): `+1,375 / -74`.

## 0001 -- Overflow-only host-pool (L2) sizing with water-filling

- **Why / stock bottleneck**: Stock sized uniform L2 slots across every host tensor, so full-VRAM tensors still received useless L2 capacity and the pinned tier stayed at `13,408.1 MiB` (`13.1 GiB`) in No-MTP and up to `13,880.6 MiB` in MTP even when 141-144 of 144 host tensors fit 100% in VRAM. On `2x IQ3_S` `-ub 6144`, startup took `40.71 s` (`-sm layer` No-MTP) and `47.34 s` (`-sm tensor` No-MTP).
- **Mechanism**: Adds pure-C++ `moe-host-pool-overflow-plan.h` with `moe_pool_overflow_est_reserve_plan()`, `moe_pool_overflow_max_useful_plan()` (O(log n) binary search over monotonically non-decreasing `sl - reserve(sl)`), `moe_pool_overflow_late_cap_plan()`, `moe_pool_overflow_waterfill_plan()`, and `moe_pool_overflow_should_reset_global_plan()`. In `moe-expert-cache.cu`: `pool_fit_overflow_locked()`, `pool_post_sizing_overflow_locked()`, `pool_host_demote_caps_locked()` (reuses `P2a`'s `moe_sink_slice_geom_ok_plan()` + `moe_sink_evaluate_coverage_plan()`), `pool_overflow_max_useful_slots_locked()`, `pool_estimate_overflow_bytes_from_layers_locked()`, `pool_effective_budget_locked()`, `pool_derived_budget_bytes_locked()`, `pool_registered_pageable_host_bytes_locked()`, `pool_ensure_transport_before_sizing_locked()`, and `table_pool_locked()`. Full-VRAM tensors receive `0` L2 slots (`0.0 MiB` pinned); the freed budget water-fills to overflowing tensors with exact `P2a` sink-reserve parity.
- **Invariants / safety**: Explicit budgets (`MOE_HOST_POOL_MIB` / `-lme N`) and derived budgets (`min(derived, ram_cap)`) are both enforced by `moe_pool_overflow_late_cap_plan()` for post-stand-down and late-registered overflow tensors; once exhausted it returns `nullptr` cleanly. The binary search is exact for arbitrarily large `n_experts` and explicit `sink_split_spare`. Per-table `table_effective_vram_slots()` and `moe_cache_tables_complete_locked()` gate sizing until the arena layout is final. `MOE_HOST_POOL_OVERFLOW_ONLY=0` restores the legacy uniform path.
- **Env switches**: `MOE_HOST_POOL_OVERFLOW_ONLY` (default `1`, `0` legacy); existing `MOE_HOST_POOL_MIB` / `-lme N` explicit budget honored.

## 0002 -- Coalesced `qd=8` parallel startup identity placement

- **Why / stock bottleneck**: Startup identity placement walked tables serially, one buffered read at a time. On `2x IQ3_S` `-ub 6144` this took `40.71 s` (`-sm layer` No-MTP), `47.34 s` (`-sm tensor` No-MTP), `33.62 s` (`-sm layer` MTP), and `50.81 s` (`-sm tensor` MTP).
- **Mechanism**: `alloc_table_locked()` can defer identity placement to `startup_fill_deferred_identities_locked()`; `alloc_table_identity_serial_locked()` remains the serial fallback. `startup_table_geom_ok()` validates each table, `startup_fill_fault_active()` reads `MOE_HOST_POOL_FILL_FAULT` without side effects, and the parallel path reads each unique host tensor once at `qd=8` (`O_DIRECT`) and streams double-buffered async H2D across GPUs. A 63.9 MiB temporary staging buffer is freed before return; steady pinned overhead is `0.0 MiB`.
- **Invariants / safety**: `MOE_STARTUP_FILL_PARALLEL=0` restores the serial path; geometry or fault checks fall back to serial; `MOE_HOST_POOL_FILL_FAULT` remains available for fault injection. Deferral happens before `g_arena_sizing_done = true`, and `pool_post_sizing_overflow_locked()` verifies every table's slot count after the fill. No table is sized against a stale arena layout.
- **Env switches**: `MOE_STARTUP_FILL_PARALLEL` (default `1`, `0` serial); `MOE_HOST_POOL_FILL_FAULT` (existing test hook).

## 0003 -- Direct L2 prefill fill and dead startup bounce-ring release

- **Why / stock bottleneck**: Once logical L2 mirror coverage was enforced, cold prefill experts still went through the bounce path; startup bounce rings also stayed allocated even after every overflowing host tensor was 100% L2-covered. The first version of `stage_span_fill()` also invoked `stage_span_direct_pool_fill_locked()` twice on the parallel decline path, duplicating the `pool_reap_locked` scan and `missing` allocation.
- **Mechanism**: `stage_span_direct_pool_fill_locked()` fills missing prefill experts straight into the L2 pool when `g_pool_overflow_only && g_pool_overflow_all_mirrored`, using `pool_fill_batch_locked()`. `pool_post_sizing_overflow_locked()` releases dead startup bounce rings once all overflowing tensors are 100% L2-covered (`pinned tier` drops to `1,300.9 MiB` / `1.30 GiB` in the MTP arm vs `13,880.6 MiB` stock MTP and `13,408.1 MiB` stock No-MTP). `moe_cache_sync_devices_locked()` fences devices before release. `[F2]` moves `if (g_pool_stage_span_parallel) return stage_span_fill_parallel(...)` above `stage_span_direct_pool_fill_locked()` in `stage_span_fill()`, so the helper runs at most once per call: parallel dispatch, serial fallback, and `moe_cache_upload_pageable()` each execute it once.
- **Invariants / safety**: `g_pool_overflow_all_mirrored`, pool geometry/status, path/file-IO, source offset bounds, and `MOE_HOST_POOL_H2D` / `MOE_EXPERT_GTT_PREFILL_FAULT` checks all precede the fill. The synchronous `pool_fill_batch_locked()` under `g_mutex` is a bounded one-time catch-up per cold expert (the pool absorbs it and later hits). The `[F2]` move removes only the duplicate scan/allocation on the decline path; both `t.src_fd < 0` open guards remain. `moe_cache_sync_devices_locked()` runs before any bounce-ring release.
- **Env switches**: `MOE_HOST_POOL_H2D` and `MOE_EXPERT_GTT_PREFILL_FAULT` (existing diagnostics); behavior follows `MOE_HOST_POOL_OVERFLOW_ONLY`.

### Env Switches

| Env var | Default | Kill switch / legacy | Behavior |
|---|---|---|---|
| `MOE_HOST_POOL_OVERFLOW_ONLY` | `1` (ON) | `0` restores uniform | Give full-VRAM tensors 0 L2 slots and water-fill overflow tensors |
| `MOE_STARTUP_FILL_PARALLEL` | `1` (ON) | `0` restores serial | Coalesced `qd=8` parallel startup identity placement |
| `MOE_HOST_POOL_MIB` | unset / `-lme auto` | explicit budget | Explicit host-pool L2 budget honored by `pool_effective_budget_locked()` |
| `MOE_HOST_POOL_FILL_FAULT` | unset | test hook | Fault injection for startup fill fallback |
| `MOE_HOST_POOL_H2D` | unset | diagnostic | Force host-pool H2D path where checked |
| `MOE_EXPERT_GTT_PREFILL_FAULT` | unset | test hook | Fault injection for direct L2 prefill fill |

## Cross-PR Sequencing & Compatibility

- **Prerequisites**: `#613` + `#614` in either order; verified co-apply with `#616` and `#617`. Zero dependency on `#616`/`#617`. No shared hunks with `#611`/`#612`.
- **Budget parity**: `pool_host_demote_caps_locked()` deliberately reuses `#614`'s `moe_sink_slice_geom_ok_plan()` and `moe_sink_evaluate_coverage_plan()`, keeping `P4a` sizing aligned with `#614`'s sink reservation.

## Verification & Silicon Evidence

- **Apply**: `git apply --check --whitespace=error` PASS 3/3 on `r604 + #613 + #614` (tree `81d773e329b5db177e24f4b66b87197ae3dfedb8`).
- **Syntax / unit**: ROCm LLVM `clang++ --cuda-host-only -fsyntax-only`: 0 errors, 7 baseline warnings (`+0` new); MSVC `/std:c++17 /O2 /DNDEBUG /W4 /WX` external `test-moe-p4-p3-plan.cpp`: 211/211 CHECKs PASS, negative falsification `RC=1` (harness external to the patch).

### Full-Stack Silicon (`#611` - `#617`, incl. `#613` + `#614`) vs Stock `r604`, `2x R9700 IQ3_S` full-VRAM (`-ub 6144`)

| Arm | Load (s) | PP (t/s) | TG (t/s) | Peak WS (GiB) | Peak Priv (GiB) | Greedy SHA-256 | Notes |
|---|---:|---:|---:|---:|---:|---|---|
| Stock `-sm layer` No-MTP | `40.71` | `3,042.22` | `60.95` | `32.47` | `17.93` | `487119872bd027ec`, `12429cf51c5b672e` | pinned tier `13,408.1 MiB` |
| Full stack `-sm layer` No-MTP | **`18.83` (`2.16x`)** | `3,046.40` | **`62.72`** | **`3.60` (`-28.87`)** | **`4.84` (`-13.09`)** | **same 2/2 exact** | `144/144` unique, `47,962.5 MiB` @ `qd=8` in `11.73 s` (`4,090.3 MiB/s`) |
| Stock `-sm layer` MTP | `33.62` | `2,546.09` | `64.22` | `27.48` | `19.15` | `487119872bd027ec`, `12429cf51c5b672e` | stock pinned `13,880.6 MiB` |
| Full stack `-sm layer` MTP | **`21.40` (`1.57x`)** | **`2,726.82`** | **`74.36`** (peak `76.93`, `+15.8%`) | **`6.37` (`-21.11`)** | **`6.87` (`-12.28`)** | **2/2 exact** | `141` unique, `46,662.5 MiB` in `11.39 s` (`4,095.5 MiB/s`); pinned tier **`1,300.9 MiB`** |
| Stock `-sm tensor` No-MTP | `47.34` | `3,320.31` | `56.04` | `17.99` | `19.48` | `42efea2464993be0`, `2ca85397eab82d65` | -- |
| Full stack `-sm tensor` No-MTP | **`21.39` (`2.21x`)** | **`3,378.19`** | **`57.77`** | **`3.28` (`-14.71`)** | **`6.16` (`-13.32`)** | **same 2/2 exact** | `288` tables from `144` unique, `47,962.5 MiB` in `12.65 s` (`3,792.9 MiB/s`) |
| Stock `-sm tensor` MTP | `50.81` | `2,581.35` | `69.53` | `19.13` | `23.15` | `42efea2464993be0`, `2ca85397eab82d65` | -- |
| Full stack `-sm tensor` MTP | **`24.42` (`2.08x`)** | **`3,059.51` (`+18.5%`)** | `70.58` (peak `75.44`) | **`6.06` (`-13.07`)** | **`11.35` (`-11.80`)** | **2/2 exact** | `282` tables from `141` unique, `46,662.5 MiB` in `12.37 s` (`3,773.3 MiB/s`); pinned tier `1,300.0 MiB` |

### Overflow Arm (`2x R9700 Q4_K_M -sm layer -ub 6144 No-MTP`, full stack vs stock)

| Metric | Stock `r604` | Full stack | Delta |
|---|---:|---:|---|
| Load (s) | `80.96` | **`50.85`** | **`1.59x`** |
| PP / TG mean (t/s) | `1,126.76 / 23.44` | **`1,146.45 / 25.45`** | `+1.7% / +8.6%` |
| Peak WS / Priv (GiB) | `46.81 / 19.04` | **`18.48 / 18.80`** | **`-28.33 GiB` / `-0.24 GiB`** |

- **Telemetry**: `pool_fit_overflow_locked` reports `all 144 host tensor(s) fit 100% in VRAM (0 overflowing experts -> 0.0 MiB pinned L2)` in the No-MTP arms; MTP arms report `3 overflowing tensor(s) sized to 1536 slots (1300.0 MiB within 13,474.0 MiB budget), 141 full-VRAM skipped` and `all overflowing host tensors are 100% L2-covered (0 unmirrored experts); dead startup bounce rings released and prefill fills stream directly into L2`. `-lv 4` also shows `startup_fill_deferred_identities_locked: parallel startup identity fill: ...` with the exact table/unique/MiB/`qd=8` lines above.

## Reproduction Commands (Windows 11, 2x R9700)

```bat
set MOE_EXPERT_CACHE_STATS=1
set MOE_EXPERT_HEATMAP=load
set MOE_EXPERT_HEATMAP_DIR=%TEMP%\rdna4_prior_readonly
set HIP_VISIBLE_DEVICES=0,1
llama-server.exe -m F:\Qwen-Next\MoeModule\Qwen3.8-Flash-Next\Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-00001-of-00002.gguf ^
  --load-mode dio --lazy-mode on --lazy-size 512 -c 32768 -ctk q8_0 -ctv q8_0 -fa on ^
  -b 2048 -ub 6144 -cmoe -lme auto -np 1 -sm layer --seed 42
```
- Request: greedy `temperature=0, top_k=1, top_p=1.0, seed=42, ignore_eos=true, cache_prompt=false`, `n_predict=128`, 1 warm-up + 2 measured reps, `-lv 4` for `report_locked:` telemetry, clean `CTRL_BREAK_EVENT` stop. For `-sm tensor` replace `-sm layer` with `-sm tensor`; for the `Q4_K_M` overflow arm use the `Q4_K_M` model; for MTP add `-md mtp-Qwen3.8-Flash-Next-Q4_0.gguf --spec-type draft-mtp --spec-draft-n-max 4`.

*All measurements were captured on the Windows 11 2x R9700 host above. The IQ3_S arms use the full `#611`-`#617` stack (which includes this PR's prerequisites `#613` + `#614`); full per-arm raw JSON and logs remain in the local ORCA evidence tree. Every patch byte size, `--numstat`, and SHA-256 matches the staged manifest exactly.*
