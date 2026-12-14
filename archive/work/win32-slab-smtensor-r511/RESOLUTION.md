# RESOLUTION — what shipped from PR #500, and what the review changed

## What the submission proposed

All in `wip/win32-slab-smtensor-r511/` of the PR (the submission's `README.md` and patch are beside this file):

1. **Shared async copy device selection** (`ggml-cuda.cu`): `ggml_backend_cuda_get_tensor_async()` never called
   `ggml_cuda_set_device(cuda_ctx->device)` before its D2H `cudaMemcpyAsync` (the 2-D twin did), the fallback
   `ggml_backend_cuda_set_tensor_async()` H2D path was unguarded, and `ggml_backend_cuda_cpy_tensor_async_impl()`
   lacked the call on its same-physical and same-backend D2D branches.  On Windows WDDM/HIP an async copy from an
   owner-only VMM slab issued while another device is current access-violates (`0xC0000005`) in `amdhip64_7.dll`.
2. **Windows WDDM VMM slab budget** (`ggml-cuda-slab.cu`, `ggml-cuda-vmm.h`, `moe-expert-cache.cu`): a direct
   `amdhip64_7.dll` probe shows `hipMemCreate(S)` consumes 1x S commit and `hipMemMap(S)` another 1x S commit plus
   1x S physical host RAM (and 1x S WDDM non-local aperture), so two GPUs mapping ~28 GiB slabs starve each other's
   commit and the pinned host pool.  The patch caps each Windows GPU's slab to the remaining devices' fair share of
   `min(35% TotalPhys - mapped_so_far, (avail_commit - 4 GiB)/2, avail_phys - 4 GiB)`, adds
   `ggml_cuda_slab_mapped_bytes_other()` to the WDDM pinned-pool cap, and keeps `GGML_CUDA_SLAB` default `0` on
   Windows WDDM with the rationale updated from the stale `hipMemSetAccess` note to the measured `hipMemMap` cost.

## What shipped (blocks `0001`, `0008`, `0012`, `0016`, r515)

Each hunk landed at the block that owns its lines: block `0001` carries the slab's `<windows.h>` include, the
updated Windows default comment/log and `ggml_cuda_slab_mapped_bytes_other()` (with its `ggml-cuda-vmm.h`
prototype); block `0008` carries the `pool_ram_cap_locked()` other-slabs term; block `0012` carries the WDDM per-GPU
slab cap in `ggml_cuda_slab_init_locked()`; block `0016` carries the four shared `ggml_cuda_set_device()` fixes.

**The review's correction (block `0008`).**  The submission passed a raw `cudaGetDevice()` runtime ordinal to
`ggml_cuda_slab_mapped_bytes_other(exclude_device)`, which compares against the logical `g_slabs[]` index.  Under
r401's per-arch device filter those spaces differ (the same mismatch r511 fixed in the peer-copy query), so the
excluded slab could be the wrong device and a slab double-counted or omitted.  The fold uses
`ggml_cuda_get_device()`, the table-position translator, and says why in the comment.

## Verified here, and what is the contributor's

* **Linux neutrality of the shared change**: the whole set builds at the tip (`all`, gfx1201 / ROCm 10.2, clean
  warnings), `check-shlib-symbols` 16/16, coherence byte-identical on Qwen3.5-4B and 9B Q8_0 (`111 chars
  sha=7e6229b260f6` and `280 chars sha=e695eadd5e3e`), `gate-prefill-logits` mean KLD `0.000000` / same-top-p
  `100.000 %`, and `gate-state-pipe` PASS (every restored cycle byte-identical across pipe/copy0/pipe1/read1/sync,
  the async copy path's direct oracle).  The Windows-only blocks compile out on Linux; `validate-set.sh` is green
  including the Windows portability lint, rung reconciliation (0 unexplained), closure 11 = baseline and block
  syntax 76 = baseline.
* **The Windows arms are the contributor's** (Windows 11 WDDM, 2x R9700, 64 GiB host, ROCm 10.2): their
  `hipMemMap`/`hipMemCreate` accounting probe, the pre/post crash and 2x commit-cap runs, the symmetric 11.06 GiB
  slab pair on `-sm tensor`, the byte-identical greedy hashes for 35B-A3B (`SLAB=0` == `SLAB=1` on 1 GPU, `-sm
  layer` and `-sm tensor`) and Flash-Next IQ3_S, and the 3-arch compile of the changed TUs.  No Windows host exists
  in this repo's validation set, which is the r466/r479/r493 evidence model.

Record: `WORKLOG.md` 261214.003; `INVARIANTS.md` r515; `DIAGNOSTIC.md` §1.3; `patches/README.md` blocks
`0001`/`0008`/`0012`/`0016`; `CONTRIBUTORS.md` (PR #500).
