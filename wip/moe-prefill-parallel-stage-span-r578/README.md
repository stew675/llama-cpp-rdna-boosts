# wip/moe-prefill-parallel-stage-span-r578

> **Status: DRAFT -- user review pending; NOT submitted.**
> **Rebased onto `v20-6a72ead81-r589` (`origin/main` `a683a26d`; delivery tip `9bb833378`, tree `02583055faddabba762c6cfd6025ef18a80206bc`).**  Standalone: the patch was regenerated (hunk line numbers only; every `+`/`-` and context line is byte-identical; it absorbs the `r586`/`r589` `moe-expert-cache.cu` line drift) and applies on clean `r589` with `git apply --check --whitespace=error`, 0 offsets / 0 fuzz; it also co-applies with `#579` and in the 5-PR stack.  The silicon numbers below were measured on `r577` and were not re-run on `r589`.
> Build and GPU verification ran on Windows 11 WDDM (`v20-c4b6890f8-r577`, AMD Adrenalin 26.12.1, 1x R9700 IQ3_S +/- MTP);
> rebased cleanly onto latest `v20-c4b6890f8-r578` (`git apply --check --whitespace=error` PASS on both `r577` and `r578`,
> 0 lines changed in `moe-expert-cache.cu` between `r577` and `r578`).
> Linux ROCm 10.2 delivery gates: **not run (no Linux host)**.

Accelerates discrete-GPU out-of-VRAM prefill in `ggml/src/ggml-cuda/moe-expert-cache.cu` (fold block `0008`), guarded by
the `MOE_HOST_POOL_STAGE_SPAN_PARALLEL` kill switch (default `1`; `0` restores exact pre-change serial `stage_span_fill`
and `moe_cache_upload_pageable` behavior).  APU `pf_in_place_locked` and full-mirror fast paths remain 100% untouched.

## Target Fold Block

- **Block `0008`** (`ggml/src/ggml-cuda/moe-expert-cache.cu` only; 0 hub headers touched, 0 changes to `ggml-backend.cpp`).
- **Docs**: `DIAGNOSTIC.md` section 1.2 (`MOE_HOST_POOL_STAGE_SPAN_PARALLEL`).

## Design & Safety Invariants

1. **Parallel span reads (`stage_span_fill_parallel`)**:
   - Reuses the existing persistent `pf_read_pool` worker pool (`pf_pool()`, `pf_read_submit()`, `pf_read_wait()`) and
     `span_buf_t::reading` to submit missing expert runs concurrently (up to `pool_fill_qd()`, default 8) with 2-deep
     batch pipelining.
   - Zero mutex hold across worker I/O (`pf_read_worker` never acquires `g_mutex`), acquire fence after `pf_read_wait`,
     and full drain of in-flight batches on any error so no worker writes into freed state and no `reading`/`busy` flag
     can wedge.  Any span whose buffer acquisition or read fails leaves `served[ee] == 0` so the caller's existing
     per-expert path serves it identically (fail-soft).
2. **Contiguous per-span H2D**:
   - Replaces per-expert `cudaMemcpyAsync` loops with a single contiguous `cudaMemcpyAsync` per span whenever source and
     destination expert layouts are verified contiguous (`t.host_bytes == t.expert_bytes && t.src_off == 0 && t.n_slices == 0`),
     with a defensive per-expert fallback if layouts ever differ.
3. **`SPAN_MIN = 1` (bounce-cliff elimination)**:
   - Includes isolated single-expert missing runs in the parallel span batch instead of dumping them into the slow
     synchronous per-expert bounce path.
4. **Non-blocking span ring reuse (`span_buf_acquire`)**:
   - Under `MOE_HOST_POOL_STAGE_SPAN_PARALLEL=1`, queries `cudaEventQuery(c.ev) == cudaSuccess` for GPU-copying
     (`!c.reading`) buffers before growing the ring or blocking on `cudaEventSynchronize`, respecting Windows WDDM
     pin-headroom guards.
5. **Two-tier + parallel span path for `moe_cache_upload_pageable`**:
   - When pipeline staging declines (e.g., Windows WDDM optional-allocation free-VRAM floor) and the scheduler falls back
     to per-run `set_tensor_async` -> `moe_cache_upload_pageable`, expert-aligned unsplit ranges are served from L1 arena
     + L2 host pool (via `moe_cache_stage_kernel` using the compute-stream `t.gprs_*` snapshot, gated on
     `stream == t.last_compute_stream` to preserve cross-stream ordering) and `stage_span_fill_parallel` for misses, with
     any trailing sub-expert MMQ padding (`<= 512 B`) handled by the existing bounce path.
   - **PR #577 L2 drain contract**: after `moe_cache_stage_kernel` launches cleanly (`cudaGetLastError() == cudaSuccess`),
     records `pool_slot_event(*pool, ps, dev)` (`cudaEventRecord(ev, stream)`) for every L2 `host_pool` slot `ps` emitted
     into `t.gprs_host[e_first..e_end)` so saturated reclaim/rerank (`pool_slot_drained_locked`) never overwrites an
     in-flight L2 slot.
   - Eliminates single-threaded pageable mmap bounce copies and shrinks per-table bounce ring allocations (~1.6 GiB saved).
6. **Extended telemetry**:
   - `report_locked` logs `parallel=on/off`, `qd`, `ring` depth, `pread` ms / MiB/s, `bounce` ms, and `ring_wait` ms.

## Verification Summary (Windows 11 WDDM, Adrenalin 26.12.1, 1x R9700 IQ3_S, `r577`)

### 6 Order-Balanced ABBA Reps (2 Rounds x 3, ~6.33k Prompt, 256 New Tokens)

| Workload | `r577` Base PP (t/s) | PR-4 PP (t/s) | Paired PP Delta | `r577` Base TG (t/s) | PR-4 TG (t/s) | Paired TG Delta |
|---|---|---|---|---|---|---|
| No-MTP (`-cmoe -lme auto`) | 58.20 sd 4.99 `[53.38-66.03]` (R1 61.46 / R2 54.95) | **96.96** sd 3.13 `[92.65-100.12]` (R1 96.46 / R2 97.47) | **+67.46%** `[+50.03..+87.56%]` (**6/6+**) | 26.90 sd 1.93 `[24.35-28.85]` (R1 27.16 / R2 26.64) | **28.91** sd 1.61 `[26.90-30.64]` (R1 28.74 / R2 29.07) | **+7.59%** `[+4.53..+10.90%]` (**6/6+**) |
| MTP (`draft-mtp`, `n_max=4`) | 58.43 sd 6.34 `[49.27-64.88]` (R1 53.42 / R2 63.44) | **124.29** sd 34.56 `[90.02-164.78]` (R1 93.72 / R2 154.86) | **+110.47%** `[+54.48..+161.99%]` (**6/6+**) | 34.24 sd 2.43 `[30.46-36.85]` (R1 33.60 / R2 34.88) | **37.39** sd 2.90 `[33.16-40.22]` (R1 36.78 / R2 38.00) | **+9.16%** `[+7.18..+10.49%]` (**6/6+**) |

- Generated text SHAs (`4a07c0a1bce773ce`, `9ec344ecd3db93da`, `7b85620ea9afaa80`) and MTP draft acceptance
  (`890/1480`) were 100% identical across all 6 reps on both arms.
- **Post-fix quick re-verification (with `pool_slot_event` recording enabled, 1 round x 3 reps)**:
  - No-MTP: **PP `96.48 t/s` `[91.86-99.83]`**, **TG `28.40 t/s` `[26.38-29.73]`** (zero measurable overhead vs 6-rep R1 `96.46 t/s`, identical SHAs).
  - MTP: **PP `151.37 t/s` `[138.69-160.70]`**, **TG `36.22 t/s` `[33.27-38.06]`** (identical SHAs & draft acceptance `445/740` for 3 reps).
- **Stage timing & pinned memory telemetry (6-rep bench rounds)**:
  - No-MTP: `base` `spans=21,596/21,593` (`84.6 GiB`), `pread=32,408/29,900 ms` (`2,612/2,831 MiB/s`),
    `bounce=10,171/9,438 ms` (`37.6k/37.5k` reads, `24.1 GiB`), `ring_wait=1,092/1,104 ms`, `pinned=15,817/15,664 MiB` ->
    **PR-4** `spans=107,256/107,268` (`170.6 GiB` covering both gather and pageable-upload cold runs),
    `pread=34,741/32,334 ms` (**`4,911/5,277 MiB/s`**), **`bounce=1,204/1,303 ms`** (`7.0k/7.2k` reads, **~8x less**),
    `ring_wait=1,596/1,551 ms`, **`pinned=14,927/14,868 MiB` (-0.8-0.9 GiB)**, `fb=0`.
    Note for reproducibility: under auto transport selection, No-MTP `base_r2` logged `(O_DIRECT)` (`29,900 ms`, `2,830.7 MiB/s`), whereas `base_r1` and both `pr4_on` rounds logged `(buffered pread)`.
  - MTP: `base` `spans=21,632/21,634` (`89.7 GiB`), `pread=29,058/30,916 ms` (`3,088/2,901 MiB/s`),
    `bounce=11,991/11,595 ms` (`46.8k/47.1k` reads, `30.3-30.6 GiB`), `ring_wait=2,322/2,031 ms`, `pinned=16,008/15,280 MiB` ->
    **PR-4** (R2 census) `spans=113,569` (`182.3 GiB`), `pread=40,730 ms` (**`4,475 MiB/s`**),
    **`bounce=3,113 ms`** (`14.6k` reads, **~3.8x less**), **`ring_wait=1,396 ms`**, **`pinned=14,850 MiB`**, `fb=0`.

### Correctness & Build Gates

- **`test-backend-ops -o MUL_MAT_ID`**: `1617/1617 PASS` on `ROCm0` (re-verified post-fix) and `ROCm1`.
- **Greedy SHA-256 + every top-20 logprob (3 requests x 128 tok, No-MTP & MTP)**: **100% bit-exact PASS**
  (`meanKLD=0.000000`, `maxKLD=0.000000`, `top1=100.000%`, `probs_bitexact=True`) for both `base vs pr4_on` (`=1`,
  re-verified post-fix) and `base vs pr4_off` (`=0` kill switch).
- **Prefill-logit KLD (`llama-perplexity --kl-divergence`, `4 x 2048`)**: `base` `PPL = 7.6197`; `pr4_on vs base`
  `Mean KLD = 0.000000`, `Max KLD = 0.000050`, `Same top p = 100.000%` (identical to `base_r1 vs base` control).
- **3-arch HIP compile check (`gfx1201`, `gfx1100`, `gfx1151`)**: `3/3 PASS`, 0 new warnings (20 vs 20 baseline).
- **Static checks**: `git apply --check --whitespace=error` PASS on both `r577` and `r578`,
  `scripts/check-windows-portability.sh` PASS (0 violations), `scripts/check-hub-header-churn.py` PASS (0 hub headers
  touched, `--self-test` OK), pure LF, no BOM, ASCII-only added lines, `--no-signature`.
- **Linux ROCm 10.2 delivery gates**: not run (no Linux host).
