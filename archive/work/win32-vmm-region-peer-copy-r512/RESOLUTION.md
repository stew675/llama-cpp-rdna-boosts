# PR #505 — resolved: PROMOTED into block `0016` at r518

The submission (`wip/win32-vmm-region-peer-copy-r512/` in PR #505, `@zhq445078388`) was assessed and **accepted
with two corrections**, and folded into block `0016` at release `v19-8e821c729-r518` (`tree
cefc98cedebdebd6ed231569df837cb200e7990e`, `tip 4fe99850a`).

| what | where |
|---|---|
| the block note | `patches/README.md` 261214.009 amendment + block `0016` |
| the census documentation | `DIAGNOSTIC.md` §1.3 |
| the contributor | `CONTRIBUTORS.md` (@zhq445078388, PR #505, `register`) |
| the engineering facts | `INVARIANTS.md` r518 |

## What was submitted

A four-file change against the r512 tree (`ggml-cuda-slab.cu`, `ggml-cuda-vmm-region.{cu,h}`, `ggml-cuda-vmm.h`):
tracking of live `ggml_cuda_vmm_region` instances and per-mapping peer-grant masks, a
`ggml_cuda_vmm_region_peer_copy_ok()` query with a single-atomic no-region fast path, a call from
`ggml_cuda_slab_peer_copy_ok()` after releasing the slab mutex (covering all four `cudaMemcpyPeerAsync` sites with
no `ggml-cuda.cu` edit), and live/freed checks in `ggml_cuda_vmm_region_selftest()`.

## What the fold corrected

1. **Count-publication race.**  `ggml_cuda_vmm_region_create()` pushed the region into `g_vmm_regions` before
   storing `g_vmm_region_count`, so a concurrent lock-free fast-path reader could see zero with a live region in
   the vector.  The fold stores the count before the push under the same mutex.
2. **A non-vacuous selftest on every platform.**  The submission's negative checks were inside
   `#if defined(_WIN32) && defined(GGML_USE_HIP)`; the Linux same-device check passed before and after the change.
   The fold uses ungranted physical ordinal 31 (outside `GGML_CUDA_MAX_DEVICES = 16`) for src/dst refusals and
   makes the freed-region unregister check unconditional.

The submission was based on r512 and its `ggml-cuda-vmm.h` hunk conflicted at r517 because r515 (PR #500) added
`ggml_cuda_slab_mapped_bytes_other()` there; the fold resolved it in block `0016` only (a layer may receive hunks
from several blocks, and keeping the r511/r518 peer-copy contract in one rung preserves the per-rung prototype/caller
match and closure at 11).

## Verified here (gfx1201, ROCm 10.2)

* `ggml_cuda_vmm_region_selftest` PASS with the new checks firing (`granted 0x1, needed 0x80000001` on 1 device,
  `granted 0x3` on 2 devices), then clean unregister after free.
* Linux neutrality: coherence `111 chars sha=7e6229b260f6` == r517; prefill-logit **mean KLD 0.000000 / same-top-p
  100.000 %**; `gate-kv-window-split.sh` PASS on every arm (44 checks: `win3 == ref3 057ea27b1009`, `win2 == ref2
  7a7430617465`, uneven split, MTP, 1M-context, fit arms); `gate-kv-residency.sh --window-only` PASS on every
  window arm (19 checks: `wref == wres == wspill be904e86f248`, 16 flips, 64 MiB host-backed); `gate-host-pool.sh`
  57/57; whole-set `all` build clean + `check-shlib-symbols` 16/16; `gate-optional-build.sh` PASS on optional tree
  `2e3b4fb60c30076a5f61309572765d750e444989`; gfx1100/gfx1151 cross-compiles of the changed TUs clean, 0 warnings.
* **Pre-existing gate environment note:** on this ROCm 10.2 / gfx1201 box the quarantine-hold control in
  `gate-kv-residency.sh` (`LLAMA_KV_REGION_QUARANTINE=0`) passes on the pre-change r419 build as well as this tree
  -- the host-mapping hazard does not reproduce on this driver.  The window gate was therefore run with
  `SELFTEST_HOLD_VACUOUS_ARCHS="gfx1151 gfx1201"`; the gate script was not changed.
* **The Windows arms are the contributor's** (Windows 11, 2x R9700): 3-arch compile, `GGML_CUDA_VMM_REGION_SELFTEST`
  staging lines for `0 -> 1` / `1 -> 0`, and deep `--kv-window` `-sm layer` text identity / `-sm tensor` KLD
  (`100.000 %` same top-p, max KLD `0.000059`).

Record: `WORKLOG.md` 261214.009; `patches/README.md` 261214.009 + block `0016`; `DIAGNOSTIC.md` §1.3;
`CONTRIBUTORS.md` (PR #505); `INVARIANTS.md` r518.
