# PR #514 — resolved: PROMOTED into blocks `0002`, `0003`, `0007`, `0012`, `0016` at r525

The submission (`wip/ar-host-fullduplex-large-r513/` in PR #514, `@zhq445078388`) was assessed,
**accepted with corrections**, and folded into the all-reduce layer blocks at release
`v19-8e821c729-r525` (`base 8e821c729`).

| what | where |
|---|---|
| the block note | `patches/README.md` 261214.023 amendment + blocks `0002`/`0003`/`0007`/`0012`/`0016` |
| the variable documentation | `ENVIRONMENT.md` §6 (`GGML_CUDA_AR_LARGE_BLOCKS`), `DIAGNOSTIC.md` §6 (`GGML_CUDA_AR_LARGE_KERNEL`) |
| the contributor | `CONTRIBUTORS.md` (@zhq445078388, PR #514, `register`) |
| the engineering facts | `INVARIANTS.md` r525 |
| the optional re-cut | `optional/two-lane-prefill/README.md` |

## What was submitted

A single-file change against `v19-8e821c729-r513` (`ggml/src/ggml-cuda/allreduce-hip.cu`, `+487/-3`, LF-only;
the README's `+490/-3` counts changed lines including the three deletions): a host-staged N-GPU full-duplex
large-tensor all-reduce (`ggml_cuda_ar_large_kernel`) for the internal pipeline's `>= copy_threshold`,
`!p2p_large`, `!fused` path, reusing `host_large` as a 2-slot plane, skipping `dev_tmp` and `bf16_tmp`,
default-on with `GGML_CUDA_AR_LARGE_KERNEL=0` as the kill switch and `GGML_CUDA_AR_LARGE_BLOCKS` as the
block override.

## Assessment

Every checkable claim reproduced, with the Windows-only speed table left as the contributor's (their
verification is explicitly 2x R9700 Windows WDDM; no Windows host exists in this repo's validation set):

- **Rebase and tree:** the submission was cut at r513 and its init-log hunk context is moved by the r521
  PR #503 lines (not textually disjoint, contrary to its scope note); rebased onto r524, the changed file is
  `+511/-3` after the fixes below and the final tree is byte-identical to the tested scratch tree
  (`937333f5982842412bb8f51798b8a560482e588fc795b9a1bd1eecd067d77dc8`).
- **Linux verification (gfx1201, ROCm 10.2):** with `GGML_CUDA_ALLREDUCE=internal` (the Linux default
  `auto` chain's large tensors go to the delivery's own copy-engine arm and do not enter this kernel),
  greedy text is identical to the pre-change build on 2 and 3 devices (`71 chars sha=1de99b7e6ee6`),
  same with `LARGE_KERNEL=0`, `LARGE_BLOCKS=1`, `=64`, and `BF16_THRESHOLD=0`; prefill-logit points on
  Qwen3.5-9B-Q8_0 at 8 chunks read `0.000000 / 100.000 %` (2 devices) and `0.000040 / 100.000 %`
  (3 devices, the canonical-rank-order association change).  `llama-bench pp512` on Qwen3.8-27B-Q4_K_M:
  2 devices 1953 -> 2078 t/s (+5.1 % vs the copy-engine fallback; 1967 with `COPY_THRESHOLD=0`),
  3 devices 1797 -> 1937 t/s (+7.8 % vs the chunked fallback).  The `-lv 4` teardown census reads
  `63 call(s), 63 chunk(s) served` on the long-prompt arm and is absent on the short-prompt arm; no GPU
  faults were recorded.
- **Corrections folded (all recorded in `INVARIANTS.md` r525):**
  1. The stage fences were ordered `__syncthreads(); __threadfence_system(); if (tid==0) signal`, so tid 0
     could publish the arrival token before the other threads' system fences had run.  Both stage 0 and the
     pipelined stage loop now fence every thread first, then barrier, then publish (the chunked kernel's
     order).
  2. The upper-half wait broadcast used bare `__shfl(ok, 0)` with the 32-lane `WARP_SIZE`, which is not
     Wave64-safe on CDNA.  It now uses `ggml_cuda_get_physical_warp_size()` and `ggml_cuda_shfl`.
  3. There was no non-vacuity census for the new path (only the init selection line).  The pipeline now
     counts served calls/chunks and prints them at `-lv 4` teardown.
  4. The new `_WIN32` queueing branch ignored `GGML_CUDA_AR_WIN32_FLUSH=0` and counted chunks as AR calls;
     it now counts AR calls and honours the switch (only the end of a multi-chunk AR queues under `=0`),
     restoring the documented r466 A/B arm.
  5. Wording: `+490/-3` corrected to `+487/-3` (the patch's changed-line total is 490); "0 extra host RAM"
     is ~16 KiB of pinned arrival ring for 2 devices (`POOL_SIZE * n * 64 * 64 B`), not literally zero;
     `LARGE_KERNEL=0` restores the fallback arithmetic but on 3+ devices keeps the now-unused `dev_tmp`
     allocation skipped; the 3-rank result is 0.000040 KLD vs the old association, not bit-identical to it
     (it is bit-identical across ranks, which is the claim that matters).
- **What remains the contributor's:** the Windows WDDM three-way `llama-bench` table (27B/35B-A3B,
  Q4_K_M/Q6_K/Q8_0), the 2-GPU Qwen3.8-27B / Qwen4-35B-A3B KLD/hash arms, and the custom 3/4-rank
  concurrent stress harness (no harness is in the PR; the 4-rank claim is unexercised here, there being
  three GPUs).

## What the fold did

- **Folded by the documented per-hunk placement:** block `0002` carries the state/init/free/dispatch
  branches, block `0003` the kernel body (this rung owns the complete add-kernel anchor), block `0007` the
  `dev_tmp` skip, block `0012` the geometry constants and init reads, block `0016` the `bf16_tmp` skip.
  No new block; closure stays 11, block syntax stays 76, rung reconciliation has 0 unexplained and the two
  new env vars.
- **Optional `0100` re-cut** on the new default tree (own diff unchanged, strict `git am`).
- **Docs/credit:** `ENVIRONMENT.md` §6, `DIAGNOSTIC.md` §6, `CONTRIBUTORS.md`, `INVARIANTS.md` r525,
  `patches/README.md` 261214.023 + block notes, and this archived campaign.
