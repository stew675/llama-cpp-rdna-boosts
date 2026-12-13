# Fix `ggml_cuda_slab_peer_copy_ok()` for Asymmetric Multi-GPU Slabs & Both Copy Endpoints (`r509`, follow-up to PR #496)

- **Base release**: `v19-8e821c729-r509` (`origin/main` `f566ffee`, canonical tree `ecf6d15c078f6ca7d36550b96da00ab40a2e99ce`, tip `54f58c195`)
- **Patch**: `0001-cuda-slab-check-both-endpoints-and-src-dst-in-peer-copy-ok.patch` (`git format-patch`, verified with `git apply --check --whitespace=error` and `git am --whitespace=error` against exact `r509` tree `ecf6d15c078f6ca7d36550b96da00ab40a2e99ce` -> resulting tree `1d3b06e80152bdebe864850f538e0046333151f8`)
- **Files touched**: 3 files (`ggml/src/ggml-cuda/ggml-cuda-vmm.h`, `ggml/src/ggml-cuda/ggml-cuda-slab.cu`, `ggml/src/ggml-cuda/ggml-cuda.cu`)
- **Follow-up to**: PR #496 (`r506`, `https://github.com/stew675/llama-cpp-rdna-boosts/pull/496#issuecomment-7676561455`)

## Root Cause (Reproduced on Windows 11 + 2x R9700 with `r506` + `GGML_CUDA_SLAB=1`)

When validating `r506`'s `GGML_CUDA_SLAB=1` extension on 2x R9700 (`-sm layer -ncmoe 48`, default reserve), `dev=0` mapped a `28.69 GiB` owner-only slab (`peer_mask = 0x1`) while `dev=1` failed VMM mapping and fell back to plain `cudaMalloc`. On the first cross-device scheduler copy, `ggml_backend_cuda_cpy_tensor_async_impl` issued raw `hipMemcpyPeerAsync` and crashed with `0xC0000005` inside `amdhip64_7.dll!hipMemcpyPeerAsync() + 0x5A`.

Three defects in `ggml_cuda_slab_peer_copy_ok()` (`ggml-cuda-slab.cu`) and its call sites (`ggml-cuda.cu`) caused this:
1. **`dst`-only check missed `src`-in-slab**: copies `dev=0 (slab) -> dev=1 (cudaMalloc)` saw `!in_slab` on `dst` and returned `true`, handing an owner-only VMM slab pointer as `src` to `hipMemcpyPeerAsync`.
2. **`pending` only tracked live-slab devices (`n_live == 1`) and used logical `d` instead of physical ordinal**: when only `dev=0` had a live slab (`peer_mask = 0x1`), `pending = 0x1` and `common = 0x1`, so `(common & pending) == pending` returned `true` even for `dev=1 -> dev=0` where `dev=1` had never been granted access to `dev=0`'s slab. Also `s.peer_mask` is populated with physical ordinals (`ggml_cuda_get_physical_device(d)`), whereas `pending` previously shifted by logical `d`.
3. **Call-site gaps in `ggml-cuda.cu`**:
   - `ggml_backend_cuda_buffer_cpy_tensor_n` called `cudaMemcpyPeerAsync` directly with no `ggml_cuda_slab_peer_copy_ok` check.
   - `ggml_backend_cuda_buffer_cpy_tensor` (foreign per-arch library path) called `ggml_cuda_peer_copy_staged(dst_ctx->device, ..., src_physical, ...)` with swapped/foreign device indices instead of declining (`return false`) to `ggml-base`'s synchronous host bounce.
   - `ggml_backend_cuda_buffer_cpy_tensor` (same-library path) synchronized `cudaStreamPerThread` without restoring `dst_ctx->device` after `ggml_cuda_peer_copy_staged` switched current device back to `src_ctx->device`.

## Fix

- Update `ggml_cuda_slab_peer_copy_ok(const void * dst, int dst_physical, const void * src, int src_physical, size_t nbytes)`:
  - Check **both `dst` and `src`** ranges against all live slabs.
  - Populate `pending` using `ggml_cuda_get_physical_device(d)` (matching `s.peer_mask`).
  - When either endpoint overlaps a live slab, check `(common & need) == need` where `need = pending | (1u << src_physical) | (1u << dst_physical)` — preserving the existing process-wide 3-slab pessimistic invariant while also catching asymmetric `n_live == 1` pairs.
- Update all 4 peer-copy sites in `ggml-cuda.cu`.

## Verification (Windows 11 + 2x Radeon AI PRO R9700, `gfx1201`, ROCm 10.0)

- **3-arch compile verification**: `ggml-cuda-slab.cu` and `ggml-cuda.cu` compiled cleanly (`rc=0`, 0 new warnings) across `gfx1201`, `gfx1100`, and `gfx1151`.
- **Mechanical patch hygiene**: `git apply --check --whitespace=error` and `git am --whitespace=error` clean on exact `r509` tree `ecf6d15c078f6ca7d36550b96da00ab40a2e99ce` -> `1d3b06e80152bdebe864850f538e0046333151f8`.
- **2x R9700 `-sm layer -ncmoe 48` (`Qwen4-35B-A3B-Heretic-Q4_K_M`, `-c 4096 -n 64 --temp 0 --top-k 1 --seed 42`)**:
  - `GGML_CUDA_SLAB=0`: `rc=0`, greedy `sha256=3aa7b4afd9b0`
  - **`GGML_CUDA_SLAB=1` (default reserve, asymmetric `dev=0` `28.69 GiB` slab + `dev=1` plain `cudaMalloc` fallback — previously crashed `0xC0000005` in `hipMemcpyPeerAsync() + 0x5A`)**: **`rc=0`, greedy `sha256=3aa7b4afd9b0` (byte-identical!)**
  - `GGML_CUDA_SLAB=1` + `GGML_CUDA_SLAB_RESERVE_MIB=16384` (symmetric `14.31 GiB` + `14.19 GiB` slabs): `rc=0`, greedy `sha256=3aa7b4afd9b0` (byte-identical)
  - 1x R9700 `GGML_CUDA_SLAB=1 -ncmoe 48`: `rc=0`
- **2x R9700 `--kv-window 16384` (`-c 131072`)**: both `-sm layer` (`rc=0`) and `-sm tensor` (`rc=0`) pass with zero regressions.

## Separate Observation on `-sm tensor` + `GGML_CUDA_SLAB=1` (Why Windows Default Remains `GGML_CUDA_SLAB=0`)

While `hipMemcpyPeerAsync` is now completely fixed, testing `-sm tensor` + `GGML_CUDA_SLAB=1` on Windows WDDM still hits a **separate** `0xC0000005` inside `ggml_backend_tensor_get_2d_async -> ggml_cuda_rows_to_host -> hipMemcpyAsync() + 0x4E` (and OOM at default 1.62 GiB reserve when both GPUs map slabs leaving <2 GiB for tensor-split comm buffers). Leaving `GGML_CUDA_SLAB` default `0` on Windows remains the right default until that separate `-sm tensor` D2H issue is investigated.
