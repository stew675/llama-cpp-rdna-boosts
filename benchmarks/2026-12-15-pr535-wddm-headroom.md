# PR #535 assessment — WDDM multi-GPU shared-memory accounting and live TDR headroom guards (r539, tree 6a354a7969b2fa824bfc9d386185e3eef61e61b8)

## The submission

PR #535 (`@zhq445078388`, `wip/fix-moe-wddm-tdr-headroom-r535/`) is a follow-up to PR #484/r493 (single-GPU
WDDM pinned-pool cap) for 2x R9700 + high external shared-memory pressure: (1) `ggml_hip_win_shared_mem_budget()`
now walks all visible discrete adapters and separates mirrored pinned/shared usage (`max_d`) from per-adapter
local-VRAM SYSMEM overflow (`sum_d`); (2) `pool_ram_cap_locked()` deducts `min(ceiling/5, 4096)` MiB before the
`MOE_HOST_POOL_WIN32_SHM_PCT` factor; (3) a live `win32_wddm_pin_headroom_ok()` hard ceiling
`ceiling - min(ceiling/8, 2560)` MiB guards the auto-sized pool, bounce ring and span ring, with matching
`win32_extra_slab_mib()` for `GGML_CUDA_SLAB=1`; and the shared bounce/span ring bookkeeping adds drain/reuse
and a `reading` flag.

## Claims checked and corrections

* **The PR's `std::min<int64_t>` usage violated the delivery's own issue-#217 rule.**  `moe-expert-cache.cu`
  uses `moe_cache_min_i64` / `moe_cache_max_i64` because clang's `cuda_wrappers/algorithm` and the MSVC STL
  both emit `std::min/max<long long>` on Windows HIP (r124, issue #217; `MANIFESTS.md` block-09 grep expects
  0).  The three new `std::min<int64_t>` sites and two stale `std::max<int64_t>` sites were converted during
  the fold; grep now reads 0.
* **The patch applies cleanly to r538** (the two files are byte-identical between r535/r538) and its
  `_WIN32 && GGML_USE_HIP` guards compile out on Linux/CUDA.  The shared ring edits are neutral in text,
  logits and the gate arms measured here.
* **Authority of the Windows arms.**  The TDR knife edge (22.15 GiB pass / 22.26 GiB TDR against 24 002 MiB
  `AvailableForReservation`), the three-arm crash ablation, the five-arm external-pin sweep with bit-exact
  greedy hashes, and the 1M-context 8-slot server arms are the contributor's (Windows 11, 2x R9700, 64 GiB,
  ROCm 10.0).  No Windows host is in this repo's validation set (r466/r479/r493 evidence model).

## Verified on the delivery tree (gfx1201 / ROCm 10.2 unless noted)

* **Structure:** whole-set `all` build clean; `validate-set.sh` OK (strict 21/21 apply, closure 11, block
  syntax 76, rung reconciliation 0 unexplained); `check-shlib-symbols.sh` 16/16; `check-offline-tests.sh`
  PASS (4 env-exempt); `check-windows-portability.sh` OK; `check-windows-paths.sh` 6344 paths safe;
  `check-gen-docs.sh` ok.
* **Linux neutrality:** coherence 4B Q8_0 1 GPU `100 chars sha=1c5d32ac537d` and 3-GPU `-sm tensor`
  `111 chars sha=7e6229b260f6`, 27B UD-Q4_K_XL `90 chars sha=d45e2221805a`, Flash-Next host-expert pool
  `147 chars sha=e8e834bc572a` -- all equal the r538 build.  Canonical `gate-prefill-logits.sh` **mean KLD
  0.000000 / same-top-p 100.000 %**.  GPU journal clean.
* **Mechanism gates:** `gate-host-pool.sh` **61/61** on gfx1201 (all pool/fault/split arms, including the
  `pinlate` latch arm that reaches the new bounce-reuse path, and the 2-device tensor arm; one hash per
  geometry).  On gfx1151 (`halo`) `gate-uma-experts.sh --quick` **60/60**: the span-ring prefill path ran
  (`pfcp` 11 258 coalesced spans, `pfverify` byte-equal to the mapping, `inplace` and `read` arms), and
  `gate-prefill-logits.sh` **0.000000 / 99.990 %** against the gfx1151 base.  gfx1100 (`fingon`) and gfx1151
  built clean and read coherent greedy text (`ad1333a99867` 27B Q4_K_M on gfx1100; `1c5d32ac537d` 4B on
  gfx1151).

## Where it landed

Block `0007` (all of `wddm-mem.cu`); block `0008` (pool-cap helpers, reserve/clamp/warn, `device_guard`
placement, issue-#217 helper fixes); block `0012` (the `table_pool_locked` auto-pool guard and the bounce/span
ring bookkeeping, whose current lines live there).  No new block.  Record: `WORKLOG.md` 261215.023;
`INVARIANTS.md` r539; `patches/README.md` 261215.023; `archive/work/win32-wddm-tdr-headroom-r535/`;
`CONTRIBUTORS.md` (PR #535).
