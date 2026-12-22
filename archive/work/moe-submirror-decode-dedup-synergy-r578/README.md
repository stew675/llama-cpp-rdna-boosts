++ b/wip/moe-submirror-decode-dedup-synergy-r578/README.md
# wip/moe-submirror-decode-dedup-synergy-r578

> **Dependencies**: Fold after **#573-0001** only (`0002` was promoted into `r586`, so it is already in the `r589` base: `moe_cache_dedup_ids`, `g_decode_dedup`, `t.dedup_*`) and **#579** (`devremap_submirror_miss_repair_locked`, `t.fill_failed`).
> **Rebased onto `v20-6a72ead81-r589` (`origin/main` `a683a26d`; delivery tip `9bb833378`, tree `02583055faddabba762c6cfd6025ef18a80206bc`).**  Both patches were regenerated (hunk line numbers only; every `+`/`-` and context line is byte-identical; they absorb the `r586`/`r589` `moe-expert-cache.cu` line drift) and apply on `r589 + #573-0001` (old `3295871f`) `+ #579` with `git apply --check --whitespace=error`, 0 offsets / 0 fuzz.
> **Patch `0001` moved here from `#573`** (formerly `#573` addendum `0003`): its `devremap_prep_locked` hunk overlapped `#579`'s adjacent `t.fill_failed ||` line, so `#573` and `#579` could not co-apply.  The `+`/`-` lines are unchanged; only one trailing context line now reads `#579`'s `if (t.fill_failed || t.arena == nullptr || t.slots <= 0)`.  This is the same code as the `0003` commit in the verified stack below.
> Build and GPU verification ran on Windows 11 WDDM (`v20-c4b6890f8-r578` + 4-PR stack `#572/#573/#579/#580`, AMD Adrenalin 26.12.1, 1x R9700 `IQ3_S` MTP).
> Linux ROCm 10.2 delivery gates: **not run (no Linux host)**.

Small synergy follow-up (fold block `0008`) that wires `#573`'s `MOE_EXPERT_CACHE_DEDUP` into both device-remap lag-replay loops: `devremap_prep_locked` (patch `0001`, `+30 / -10` across `moe-expert-cache-plan.h` and `moe-expert-cache.cu`) and `#579`'s `devremap_submirror_miss_repair_locked` (patch `0002`, `+11 / -2` in `moe-expert-cache.cu`).

## Why

When `#573` and `#579` are combined under MTP speculative decode (`draft-mtp n_max=4`), `#579`'s sub-mirror fast path handles almost all lag-replay misses via `devremap_submirror_miss_repair_locked`, which previously looped over raw `lag[0..n-1]` without deduplication.  As a result, `decode_dedup` coverage dropped to just `2,850` raw calls (`9.7%` skipped).

## Change & Invariants

- **Patch `0001`**: `0001-ggml-cuda-dedup-devremap-prep-lag-replay.patch` (`ggml/src/ggml-cuda/moe-expert-cache-plan.h`, `ggml/src/ggml-cuda/moe-expert-cache.cu`; `+30 / -10`).
  - Adds a zero-copy pointer+length overload of `moe_cache_dedup_ids` (the existing `std::vector` overload delegates to it) and wires it into the lag-replay loop of `devremap_prep_locked`, which still passed raw `t.dr_lag_host[0..n-1]` into `access_locked`.
  - `t.heat` / `t.heat_dec` accumulation stays on raw `t.dr_lag_host`, `decay_call_locked(t, lag_nused)` is unchanged, and `MOE_EXPERT_CACHE_DEDUP=0` restores the exact original loop.
- **Patch `0002`**: `0002-ggml-cuda-dedup-devremap-submirror-miss-repair.patch` (`ggml/src/ggml-cuda/moe-expert-cache.cu`, `+11 / -2`).
- Calls the zero-copy pointer+length `moe_cache_dedup_ids` overload (added by patch `0001`) before the `access_locked` loop in `devremap_submirror_miss_repair_locked`.
- `t.heat` / `t.heat_dec` accumulation on raw `lag`, `decay_call_locked(t, n_used)`, and the `remap[(size_t) i]` output loop indexed by original `i = 0..n-1` are unchanged.
- `MOE_EXPERT_CACHE_DEDUP=0` disables dedup identically to `moe_cache_update_host` (no new environment variables).

## Verification (1x R9700, `Qwen3.8-Flash-Next IQ3_S`, MTP `draft-mtp n_max=4`, `r578` + `#572/#573/#579/#580`)

| Check | Result |
|---|---|
| Patch hygiene & `git apply --check --whitespace=error` (`r589` + `#573-0001` (old `3295871f`) + `#579`, 0 offsets / 0 fuzz) | **PASS** (0 CR / 0 BOM / pure ASCII) |
| Windows HIP Release build (`gfx1201`) & 3-arch compile (`gfx1100`/`gfx1151`/`gfx1201`) | **PASS** (`3/3`, 0 errors, 0 new warnings) |
| `test-backend-ops -o MUL_MAT_ID` | **PASS** (`1617/1617`) |
| `MOE_EXPERT_CACHE_SELFTEST=1 test-backend-ops -o ADD` | **PASS** (`180/180`) |
| Greedy bit-exactness across baseline, `DEDUP=1`, and `DEDUP=0` (3 reps) | **100% PASS** (`4a07c0a1bce773ce`, `9ec344ecd3db93da`, `7b85620ea9afaa80`) |
| `decode_dedup` coverage | `raw=2,850` (`9.7%`) -> **`raw=904,830, uniq=582,783, skipped=35.6%`** (**322,047** redundant `access_locked` calls eliminated) |
| Same-binary back-to-back A/B (`DEDUP=1` vs `DEDUP=0`) | PP `84.70` vs `84.69 t/s`; TG **`33.08` vs `32.89 t/s` (`+0.58%`)**; H2D fills **`26,748.5` vs `27,053.2 MiB` (`-304.7 MiB`, `-454` fills)** |
| Kill switch `MOE_EXPERT_CACHE_DEDUP=0` | **PASS** (`decode_dedup=off (raw=0 uniq=0 skipped=0.0%)`) |
| Linux ROCm 10.2 delivery gates | **not run (no Linux host)** |

## Patch `0001` verification (as `#573` addendum `0003`, `r578`, 1x R9700 `IQ3_S` MTP `draft-mtp n_max=4`)

- 3-arch HIP compile (`gfx1100`/`gfx1151`/`gfx1201`): `3/3` PASS, 0 new warnings.
- `test-backend-ops -o MUL_MAT_ID`: `1617/1617` PASS; `MOE_EXPERT_CACHE_SELFTEST=1`: `180/180` PASS.
- Greedy bit-exactness: 100% identical SHA-256 (`4a07c0a1bce773ce`, `9ec344ecd3db93da`, `7b85620ea9afaa80`) across baseline, `DEDUP=1`, and `DEDUP=0` kill switch (`decode_dedup=off`).
- These numbers were measured on `r578` and were not re-run on `r583` or `r589`.
