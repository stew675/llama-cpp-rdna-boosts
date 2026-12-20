# wip/moe-host-pool-shared-bounce-and-span-ring-r578

> **Rebased onto `v20-6a72ead81-r583` (`origin/main` `57e87b2e`; delivery tip `a6cfdf590`, tree `e8b1862381ebce8365e5ed7c783f55545df4c259`).**  Standalone (fold block `0008`, `ggml/src/ggml-cuda/moe-expert-cache.cu` `+522 / -20`): the patch bytes are unchanged and apply on clean `r583` with `git apply --check --whitespace=error`, 0 offsets / 0 fuzz.  It also applies on top of the full open-PR stack (`#573/#579/#580/#584/#585/#587`).
>
> **Still needed on `r583`**: stock `r583` reproduces the WDDM `Non Local` overshoot this PR trims.  `pool_ram_cap_locked` targets `13,076-13,749 MiB`, yet 1x `IQ3_S` reaches `16,288-16,571 MiB` (`+2.5` to `+3.4 GiB` over cap) and GPU1 of 2x `Q4_K_M` + MTP reaches `18,493 MiB` (`+5.4 GiB` over its `13,076 MiB` cap).  The silicon numbers below were measured on `r578` and were not re-run on `r583`.
>
> Build and GPU verification ran on Windows 11 WDDM (AMD Adrenalin 26.12.1, ROCm 10.0, 1x & 2x Radeon AI PRO R9700 `gfx1201`).
> Linux ROCm 10.2 delivery gates: **not run (no Linux host)**.

Trims redundant pinned host RAM held by the MoE expert cache's two staging rings and fixes a pre-existing `g_pinned_tier_bytes` census leak on span regrowth.  Copies identical bytes; default-on with kill switches restoring previous layouts.

## Mechanisms

1. **Shared per-device bounce ring (`MOE_HOST_POOL_SHARED_BOUNCE=1`, `=0` restores per-table; cap `MOE_HOST_POOL_BOUNCE_SLOTS=32`)**:
   - Replaces one unbounded grow-only bounce ring per table (up to 144-288 tables) with one bounded ring per device shared across all tables on that device.
   - `table_t::bounce` becomes a lightweight reference bound in `bounce_acquire`, keeping call sites unchanged while draining in-flight entries safely with HIP-safe `cudaErrorNotReady` handling on `cudaEventQuery`.
2. **Cross-device portable span ring (`MOE_HOST_POOL_SHARED_SPAN_RING=1`, `=0` restores per-device)**:
   - Allocates one `cudaHostAllocPortable` coalesced span ring shared across all devices instead of duplicating a 32-entry ring per GPU, ordering cross-device hand-overs by waiting on the owning device's event on the owning device (`cudaSetDevice`) before rebinding.
   - Pre-sizes the span ring (`span_buf_presize_locked`, `+ 2 * align` headroom) to the largest eligible table on first use, eliminating mid-run `225 -> 306 -> 450` / `450 -> 550 -> 850` regrowth slabs retained by AMD HIP's host sub-allocator.
3. **`g_pinned_tier_bytes` census fix (`pinned_tier_release`)**:
   - Properly subtracts `b.raw_bytes` when `span_buf_ensure` frees an undersized span buffer on regrowth (previously leaked `+521` to `+1,587 MiB` of phantom pinned-tier accounting).

## Direct ON vs OFF Real-Silicon Memory Proof (`-ub 2048`, Windows 11 WDDM, Same Binary)

Kill-switch baseline (`PT-OFF`): `MOE_HOST_POOL_SHARED_BOUNCE=0 MOE_HOST_POOL_SHARED_SPAN_RING=0`.

| Metric | 1x `IQ3_S` PT-OFF | 1x `IQ3_S` ON | 1x Delta | 2x `Q4_K_M` (`-sm layer`) PT-OFF | 2x `Q4_K_M` (`-sm layer`) ON | 2x Delta |
|---|---:|---:|---:|---:|---:|---:|
| Pinned bounce ring | `339.8 MiB` | **`7.0 MiB`** (`3,591` reuses, `0` waits/regrows) | **`-97.9%`** | `445.0 MiB` | **`13.3 MiB`** (`4,811` reuses, `0` waits/regrows) | **`-97.0%`** |
| Coalesced span ring | `450.5 MiB` | `450.5 MiB` | `0` (1 GPU) | `1,701.0 MiB` (2 rings) | **`850.5 MiB`** (1 portable ring, `736` hand-overs in `0.3 ms`) | **`-50.0%`** |
| `pinned tier held` | `14,467.1 MiB` | **`14,134.3 MiB`** | **`-332.8 MiB`** | `15,796.0 MiB` | **`14,363.8 MiB`** | **`-1.40 GiB`** |
| **Real WDDM `Non Local Usage`** | `17,038.8 MiB` | **`16,526.8 MiB`** | **`-512.0 MiB`** | `33,107.2 MiB` | **`30,082.2 MiB`** | **`-3,025.0 MiB` (`-2.95 GiB`)** |
| Peak Working Set | `18,492.6 MiB` | **`18,228.0 MiB`** | **`-264.6 MiB`** | `20,208.6 MiB` | **`18,572.9 MiB`** | **`-1.60 GiB`** |
| Final PrivateBytes | `19,356.7 MiB` | `19,092.1 MiB` | `-264.6 MiB` | `20,724.0 MiB` | **`19,643.0 MiB`** | **`-1.05 GiB`** |

## Build, Unit & 8/8 Stress-Smoke Verification

- **Build & hygiene**: 0 CR / 0 BOM / pure ASCII, `git apply --check --whitespace=error` PASS across clean `r578` and full stack; `gfx1201` Release 0 errors / 0 new warnings; 3-arch HIP compile (`gfx1100;gfx1151;gfx1201`) **3/3 PASS**; `MUL_MAT_ID` **1617/1617 PASS**; `MOE_EXPERT_CACHE_SELFTEST=1` **B1/B2/B3 + 180/180 PASS**.
- **Bit-exactness**:
  - 1x `IQ3_S` (`-ub 2048`): `ON` (`4a07c0a1`, `9ec344ec`) matched `PT-OFF` (`4a07c0a1`) and stock `r578` **100% bit-exact**.
  - 2x `Q4_K_M` (`-sm layer`, `-ub 2048`): `ON` matched stock `r578`'s primary trajectory 2/2 (`7f3b1aca`, `0469c613`); the single `PT-OFF` rep landed on `78d495d1` (`224` vs `226` tokens, the pre-existing multi-GPU `Q4_K_M` residency-as-input / tie-break effect documented in `GREEDY-PURITY.md` section 89 and `#573`), so single-pair identity is not claimed on multi-GPU `Q4_K_M`.
- **8/8 Stress Smokes** (both 11-tok decode-band and ~80-tok prefill-band, 180s watchdog, `0` HIP/CUDA errors, `0` `"drain event cannot be queried"`, `clean_teardown=True`):
  - `MOE_HOST_POOL_BOUNCE_SLOTS=1`: `0.9 MiB` (1 entry), `969` reuses, `777` waits (`159.3 ms`), `0` regrows, **bit-exact** (`a2a8db1f` / `5331ecf8`).
  - `MOE_HOST_POOL_STAGE_SPAN=0`: `3.5 MiB` (4 entries), `7,155` reuses, `0` waits, `0` regrows, **bit-exact** (`a2a8db1f` / `5331ecf8`).
  - `MOE_HOST_POOL_PIN_FAULT=late`: clean refusal (`bounce_shared_grow_locked: MOE_HOST_POOL_PIN_FAULT`) and graceful fallback, **bit-exact** (`a2a8db1f` / `5331ecf8`).
  - `2x Q4_K_M -sm tensor`: `19.9 MiB` (12 entries), `134,418` reuses, `0` waits, `0` regrows, `0` errors.
- Linux ROCm 10.2 delivery gates: **not run (no Linux host)**.
