# RESOLUTION — what shipped from PR #535, and what the review changed

## What the submission proposed

All in block `0007` (`wddm-mem.cu`) and block `0008`/`0012` (`moe-expert-cache.cu`):

1. **Multi-GPU WDDM shared-memory accounting** (`wddm-mem.cu`): walk all visible discrete HIP adapters
   (dedup by LUID, skip `prop.integrated != 0`), separate the mirrored pinned/shared base
   `max_d(max(ap_res_d - vram_spill_d, vmi_nonlocal_d))` from the per-adapter local-VRAM overflow
   `sum_d(vram_spill_d)`, and return `max(max_ap_res, base_shared + total_vram_spill)`.  This sees GPU 0's
   SYSMEM-spilled VRAM from GPU 1, where the previous single-adapter `ggml_hip_win_shared_mem_budget()` miss
   let the pinned pool cross the measured 22.26 GiB TDR cliff.
2. **Fixed reserve before the percentage** (`pool_ram_cap_locked`): deduct
   `reserve_mib = min(ceiling_mib / 5, 4096)` before applying `MOE_HOST_POOL_WIN32_SHM_PCT` (default 70), so an
   external shared-memory load (a large KV attendance mirror) cannot shrink a proportional-only margin below
   the fixed ~1.2 GiB cliff plus ring overhead.
3. **Live WDDM headroom guards** on late pinned allocations: `win32_wddm_pin_headroom_ok()` enforces
   `hard_ceil = AvailableForReservation - min(AvailableForReservation / 8, 2560)` before the auto-sized pool
   (`table_pool_locked`), bounce ring growth (`bounce_acquire`) and span ring growth (`span_buf_ensure` /
   `span_buf_acquire`), with a 50 ms cache on recent refusals only; `MOE_HOST_POOL_WIN32_SHM_PCT=0` disables
   all of it.  `win32_extra_slab_mib()` (`sum_d(slab_d) - max_d(slab_d)`) pairs with the multi-adapter
   `max_d` so asymmetric `GGML_CUDA_SLAB=1` slabs are not double-counted.
4. **Ring bookkeeping** in `moe-expert-cache.cu` (platform-independent): bounce entries update `seq` on reuse
   and drain/reuse the oldest entry when growth is refused or `g_pinned_off` latches mid-run; the span ring
   carries `raw_bytes` and `reading`, prefers a fitting idle/busy entry before growing, defers
   `g_span_used` until allocation succeeds, refuses growth above the hard ceiling, and drains in-flight read
   batches on error.  `table_pool_locked` moves `device_guard` ahead of `pool_clamp_slots_to_ram`.

## What shipped, and the review corrections

Placement is the layer that owns the lines: all of `wddm-mem.cu` is block `0007`; the pool cap, clamp, guard
helper definitions and `device_guard` placement are block `0008`; the `table_pool_locked` allocation branch (its
context lines are added by block `0012`), the bounce-ring helper/call sites and the span-ring bookkeeping are
block `0012` (closure stays 11, block syntax 76).

Two corrections were made in the fold:

* **`std::min<int64_t>` / `std::max<int64_t>` reintroduced the Windows HIP codegen clash of issue #217.**  The
  submission used three `std::min<int64_t>` in the new Windows code; `moe-expert-cache.cu` has a documented
  rule (and `MANIFESTS.md` block-09 verification grep) that `int64_t` min/max use `moe_cache_min_i64` /
  `moe_cache_max_i64` because clang's `cuda_wrappers/algorithm` and the MSVC STL define the same mangled
  `std::min<long long>`.  All three new sites use the helpers, and the two stale `std::max<int64_t>` sites the
  r400 re-cut had reintroduced in the same file were corrected too; the grep now reads 0.
* **`MOE_HOST_POOL_WIN32_SHM_PCT=0` is still the one opt-out**, and the docs (`ENVIRONMENT.md` §1.2.1,
  `DIAGNOSTIC.md` §1.3) were updated for the new reserve/hard-ceiling arithmetic and the fact that
  `MOE_HOST_POOL_RAM_PCT=0` no longer takes the live headroom guard with it.

## Verified here, and what is the contributor's

* **Linux neutrality**: the two changed TUs compile out all `_WIN32 && GGML_USE_HIP` code; the release tree
  `6a354a7969b2fa824bfc9d386185e3eef61e61b8` builds `all` clean (gfx1201 / ROCm 10.2), `validate-set.sh` green
  (strict 21/21 apply, closure 11, syntax 76, rung reconciliation 0 unexplained), `check-shlib-symbols` 16/16,
  `check-gen-docs` ok, `check-offline-tests` PASS (4 env-exempt), and `check-windows-portability` /
  `check-windows-paths` clean.
* **No arithmetic move on Linux**: coherence 4B Q8_0 1 GPU `100 chars sha=1c5d32ac537d` and 3-GPU tensor
  `111 chars sha=7e6229b260f6` (both equal to r538); 27B UD-Q4_K_XL `90 chars sha=d45e2221805a` and the
  Flash-Next host-expert pool arm `147 chars sha=e8e834bc572a` equal to the r538 build; canonical
  `gate-prefill-logits.sh` **mean KLD 0.000000 / same-top-p 100.000 %**; GPU journal clean.
* **Mechanism gates**: `gate-host-pool.sh` **61/61** on gfx1201 (every arm one hash per geometry, including the
  `pinlate` latch arm that reaches the new bounce reuse path).  On gfx1151 (`halo`) `gate-uma-experts.sh
  --quick` **60/60** (the span-ring prefill path: `pfcp` 11 258 coalesced spans, `pfverify` byte-equal to the
  mapping, `inplace`/`read`/evictions) and `gate-prefill-logits.sh` **0.000000 / 99.990 %**; gfx1100 (`fingon`)
  and gfx1151 built clean and read coherent greedy text (27B UD-Q4_K_M `139 chars sha=ad1333a99867` on
  gfx1100; 4B Q8_0 `1c5d32ac537d` on gfx1151).
* **The Windows arms are the contributor's** (Windows 11 WDDM, 2x R9700 gfx1201, 64 GiB RAM, ROCm 10.0): the
  three-arm crash ablation, the five-arm external-pin sweep with bit-exact greedy hashes, the 1M-context 8-slot
  server arms, and the empirical 22.15 GiB pass / 22.26 GiB TDR knife edge.  There is no Windows host in this
  repo's validation set (r466/r479/r493 evidence model).

Record: `WORKLOG.md` 261215.023; `INVARIANTS.md` r539; `patches/README.md` 261215.023 amendment;
`benchmarks/2026-12-15-pr535-wddm-headroom.md`; `CONTRIBUTORS.md` (PR #535).
