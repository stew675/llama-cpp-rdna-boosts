# RESOLUTION — what shipped from PR #484, and what the review changed

## What the submission proposed

Three changes, all inside `#if defined(_WIN32) && defined(GGML_USE_HIP)`:

1. `ggml-cuda-slab.cu` — default `GGML_CUDA_SLAB` to `0` on Windows HIP, because arming the movable-boundary slab
   access-violates inside `amdhip64_7.dll` (`hipMemSetAccess() + 0x3F`, `0xC0000005`, 11.8 s into a host-offloaded
   load).
2. `wddm-mem.cu` — guard the `CommitLimit == ~0ULL` sentinel of the WDDM 3.x SYSMEM aperture segment (the aperture
   sum it produced was `~100 %` of physical RAM minus one byte) and add
   `ggml_hip_win_shared_mem_budget()` on `D3DKMTQueryVideoMemoryInfo(NON_LOCAL)`.
3. `moe-expert-cache.cu` — cap the auto-sized pinned host pool at `MOE_HOST_POOL_WIN32_SHM_PCT` (70 %) of
   `(AvailableForReservation − resident)`, because a `hipHostMalloc` past the reservation stalls ~19 s and trips a
   GPU TDR instead of failing cleanly for the pinned-off latch.

## What shipped (blocks `0001`, `0007`, `0008`)

All three, with `Co-authored-by: yikuaier <445078388@qq.com>` on each block commit.  The review changed:

1. **`ggml_hip_win_shared_mem_info()` was REPLACED, not kept as a wrapper.**  Its contract changed (a per-process
   `Budget`, not an all-process aperture `CommitLimit` sum) and it has exactly one caller (the exit census), so
   `ggml_hip_win_shared_mem_budget(budget, avail_res, resident)` is the only function; no dead forwarding wrapper.
2. **`~0ULL` sentinels are guarded on the NEW figures too.**  `Budget`, `AvailableForReservation` and
   `CurrentUsage` came back from the driver unchecked, which is the same bug class the patch fixes one layer down,
   and `avail_res` feeds an `int64` MiB multiply.
3. **The exit census was re-worded.**  It printed "adapter shared (aperture) segments, ALL processes: N MiB commit
   limit", but the number is now this process's NON_LOCAL group budget.  It now prints budget /
   available-for-reservation / shared-use, which is the figure the cap is computed from.
4. **`MOE_HOST_POOL_RAM_PCT=0` no longer silently disables the crash guard.**  The clamp lives inside
   `pool_ram_cap_locked()`, whose `g_pool_ram_pct <= 0` early return skipped it; that configuration now WARNs once
   that it has taken the Windows cap with it.
5. **An explicit budget gets one WARN.**  `-lme N` / `MOE_HOST_POOL_MIB=N` bypass the clamp by design (a typed
   number is a reservation, r278), but on WDDM crossing the reservation is a TDR, not a clean refusal, so the run
   names `AvailableForReservation` once when the typed budget is above it.
6. **An exhausted reservation says so.**  When `free_mib` is 0 the cap correctly collapses the pool to nothing, but
   silently; that now prints one WARN with both figures.
7. **The stale comment was replaced.**  The comment above the query still described the all-process aperture sum.
8. **Placement.**  The `ggml-cuda-slab.cu` hunk is block `0001` (where the env switch is introduced); the
   `wddm-mem.cu` hunks landed at block `0007`, the rung that last holds that region's context (the promotion
   recipe's "a hunk whose own rung refuses it is retried at each later rung and the landing rung is reported");
   the `moe-expert-cache.cu` hunks are block `0008`, whose content the pool cap belongs to.

## Verified here, and what is the contributor's

* **Linux neutrality is proved, not asserted**: `clang -E` on all three TUs before/after, in both passes, is
  byte-equal apart from `__LINE__` (1756 -> 1758 in one `ggml_abort`).
* The whole set builds (`all`, gfx1201 / ROCm 10.2), `validate-set.sh` is green, and the tip tree is the one
  recorded in `release.json`.
* **The Windows arms are the contributor's** (their box, their ROCm line).  The review did not build or run the
  Windows branch -- the r479 evidence model.
* **Owed, and not run: an arm at a higher `MOE_HOST_POOL_WIN32_SHM_PCT`.**  The default is justified from their
  own knife-edge sweep (22.15 GiB pass / 22.26 GiB TDR against `AvailableForReservation` 24002 MiB, with ~1.95 GiB
  of ROCm overhead beyond the pool), which is what makes 70 % a measured margin rather than a guess; an 80 % arm
  would price the coverage the margin costs (~2.4 GiB less headroom) and can be run on their box whenever they
  want to revisit the default.
