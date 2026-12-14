# wip/win32-slab-smtensor-r511 — Fix Async Tensor Device Selection (`0xC0000005`) & Windows WDDM Multi-GPU VMM Slab Budget

Follow-up to PR #498 (`v19-8e821c729-r511`), resolving both issues recorded in the PR #498 closing note:
1. `0xC0000005` access violation inside `amdhip64_7.dll!hipMemcpyAsync` under `-sm tensor` + `GGML_CUDA_SLAB=1`.
2. Dual-GPU WDDM OOM / TDR when both GPUs map VMM slabs under `GGML_CUDA_SLAB=1`.

## Target Base

* Release: **`v19-8e821c729-r511`** (`origin/main` `396aff78`, canonical tree `bc285e2d67233afcdd3dad5cf93fc2f88c1775d2`, tip `0a1b92307`).
* Scope: 4 files (`ggml-cuda.cu`, `ggml-cuda-slab.cu`, `ggml-cuda-vmm.h`, `moe-expert-cache.cu`), `+113 / -10` lines.
* Patch: `0001-ggml-cuda-fix-async-tensor-device-selection-and-Wind.patch` (`16423` bytes, LF, SHA256 `4054200e08faeaeb7c8b382b3511cb92abbd26cd6dd75dd22829360e402788eb`).
* Strict apply check: `git apply --check --whitespace=error` and `git am --whitespace=error` pass cleanly on exact `r511` tree `bc285e2d67233afcdd3dad5cf93fc2f88c1775d2` -> resulting tree `b4ef23598d7e33563afb5643692b7d9213f8acd1`.

---

## Root Causes Found

### 1. Shared-Code Bug: Missing `ggml_cuda_set_device()` on Async 1-D / D2D Copy Paths (`0xC0000005`)

* `ggml_backend_cuda_get_tensor_2d_async()` and `ggml_backend_cuda_set_tensor_2d_async()` both call `ggml_cuda_set_device(cuda_ctx->device)` before issuing `cudaMemcpyAsync` on `cuda_ctx->stream()`.
* Their 1-D twins did **not**:
  * **`ggml_backend_cuda_get_tensor_async()`** never called `ggml_cuda_set_device(cuda_ctx->device)` before `cudaMemcpyAsync(..., cudaMemcpyDeviceToHost, cuda_ctx->stream())`. Because `ggml_backend_tensor_get_2d_async()` delegates `n_copies <= 1` to `ggml_backend_tensor_get_async()`, `-sm tensor` readbacks called `hipMemcpyAsync` from an owner-only VMM slab on device 0 while device 1 was current -> **`0xC0000005` reading `0x000000000000000C`** inside `amdhip64_7.dll`.
  * **`ggml_backend_cuda_set_tensor_async()`** only called `ggml_cuda_set_device(cuda_ctx->device)` inside the small upload-ring branch (`size <= GGML_CUDA_ASYNC_INPUT_MAX && usage == COMPUTE`), leaving the fallback `cudaMemcpyAsync` H2D unguarded.
  * **`ggml_backend_cuda_cpy_tensor_async_impl()`** also lacked `ggml_cuda_set_device(cuda_ctx_src->device)` on its same-physical (`src_physical == dst_physical`, right after `cuda_ctx_dst` event creation!) and same-backend (`backend_src == backend_dst`) `cudaMemcpyAsync` D2D branches.
* Isolated `amdhip64_7.dll` ctypes reproduction confirmed:
  * `hipSetDevice(0)` + `hipMemcpyAsync(host, vmm_dev0, D2H, stream0)` -> `hipSuccess (0)` for **all** host buffer types (pageable, `hipHostMallocDefault` on dev0, `hipHostMallocDefault` on dev1, `hipHostMallocPortable`).
  * `hipSetDevice(1)` + `hipMemcpyAsync(host, vmm_dev0, D2H, stream0)` -> **`0xC0000005` reading `0x000000000000000C`** for every host buffer type.

### 2. Windows WDDM `amdhip64_7.dll` VMM Accounting (`hipMemMap` = `1x` Host RAM + `1x` Non-Local + `2x` Commit)

Direct step-by-step measurement of `amdhip64_7.dll` (10 GiB allocation on Windows 11, 64 GiB RAM, 2x R9700):

| Call | `ullAvailPhys` | `ullAvailPageFile` (Commit) | Delta |
|---|---:|---:|---|
| Start | `44.82 GiB` | `86.78 GiB` | baseline |
| `hipMalloc(10 GiB)` | `44.72 GiB` | `76.47 GiB` | `0 GiB` phys RAM, `1x` (`10.3 GiB`) commit |
| `hipFree(10 GiB)` | `44.74 GiB` | `86.41 GiB` | fully released |
| `hipMemAddressReserve(10 GiB)` | `44.74 GiB` | `86.25 GiB` | `0` phys, `0` commit |
| `hipMemCreate(10 GiB)` | `44.69 GiB` | `76.15 GiB` | `0` phys, **`1x` (`10.1 GiB`) commit** |
| `hipMemMap(10 GiB)` | `34.59 GiB` | `66.08 GiB` | **`+1x` (`10.1 GiB`) phys RAM + `+1x` (`10.1 GiB`) commit + `+1x` WDDM non-local aperture** |
| `hipMemRelease(h)` | `34.59 GiB` | `66.08 GiB` | unchanged while mapped |
| `hipMemUnmap(10 GiB)` | `34.64 GiB` | `76.08 GiB` | frees 1x commit |
| `hipMemAddressFree(10 GiB)` | `44.75 GiB` | `86.24 GiB` | frees remaining 1x phys RAM + 1x commit |

Consequences on 2x 32 GiB R9700 + 64 GiB host RAM:
1. Uncapped `dev=0` mapped `27.81 GiB` -> consumed `27.81 GiB` host RAM + `55.6 GiB` Windows commit, leaving `25.3 GiB` commit -> `dev=1` `hipMemCreate(27.94 GiB)` immediately returned `hipErrorOutOfMemory (2)`.
2. Even after capping slabs to commit/2, `ggml_hip_win_shared_mem_budget()` only queried `cur_dev`'s adapter (`~11.6 GiB`), missing `dev=1`'s `11.3 GiB` non-local slab usage, so `pool_ram_cap_locked()` pinned `8.7 GiB` on top of `22.1 GiB` of slabs -> pushed past the ~31.7 GiB (`50%` RAM) WDDM non-local cliff and tripped `unspecified launch failure` inside `bounce_acquire`.

### Fix & Why `GGML_CUDA_SLAB` Stays Default `0` on Windows WDDM

* **`ggml-cuda-slab.cu`**: Under `#if defined(_WIN32) && defined(GGML_USE_HIP)`, cap `want` (and `va`) to the remaining uninitialized devices' fair share of `min(35% TotalPhys - mapped_so_far, (avail_commit - 4 GiB)/2, avail_phys - 4 GiB)`. Add `ggml_cuda_slab_mapped_bytes_other(exclude_device)` (0 on Linux / when `SLAB=0`).
* **`moe-expert-cache.cu`**: In `pool_ram_cap_locked()` (Win32 HIP block only), add `ggml_cuda_slab_mapped_bytes_other(cur_dev)` to `res_mib` so the WDDM non-local reservation cap sees all GPUs' slabs before sizing the pinned host pool.
* **Default recommendation**: Keep `GGML_CUDA_SLAB` default `0` on Windows WDDM (updating the rationale comment/log from the stale `hipMemSetAccess` note to the measured `hipMemMap` 1x host RAM / 2x commit cost): on 2x R9700 + 64 GiB RAM, `SLAB=0` (`hipMalloc`) costs `0` host RAM and runs faster on `-sm layer` (`2709 vs 1677 t/s`), while `GGML_CUDA_SLAB=1` now works cleanly and bit-identically as an opt-in on 1-GPU, 2-GPU `-sm layer`, and 2-GPU `-sm tensor` (including 77.86 GiB `Flash-Next`!).

---

## Verification (2x AMD Radeon AI PRO R9700 `gfx1201`, Windows 11 WDDM, 64 GiB RAM, ROCm 10.2, `ROCBLAS_USE_HIPBLASLT=0`)

### 1. Prefill-Logit KLD (`Qwen4-35B-A3B Q4_K_M`, `-ncmoe 48 -sm tensor`, `-c 512 --chunks 4 -b 2048 -ub 2048`)
* Pure `GGML_CUDA_SLAB=1` (no manual `HEADROOM` override!) vs `GGML_CUDA_SLAB=0`:
  * **`Mean KLD = -0.000000 ± 0.000000`**, **`Same top-p = 100.000 ± 0.000%`**, `Max KLD = 0.000054`, `Mean PPL = 8.711129 vs 8.711138`.
  * Both GPUs mapped symmetric `11.06 GiB` slabs (`boundary 2.19 -> 2.75 GiB` dynamic expansion worked cleanly!), `arena total 17280.0 MiB` (100% residency on both GPUs), `non-local reservation cap: 70% of (24002 - 22949) MiB = 737.0 MiB`, zero OOM/TDR/faults.

### 2. Greedy Text SHA256 (`llama-cli --single-turn --simple-io --no-warmup -c 8192 -b 2048 -ub 2048 --temp 0 --top-k 1 --seed 42 -n 32 -f prompts/prose-rdna-boosts.txt`, clean runs without `-lv 4`)

| Workload | `SLAB=0` SHA256 (Prompt / Gen) | `SLAB=1` SHA256 (Prompt / Gen) | Match? |
|---|---|---|---|
| `35B-A3B -ncmoe 48`, 2-GPU **`-sm tensor`** | `7c0dc0cf3477a3e4` (`2003.5 / 72.1 t/s`) | **`7c0dc0cf3477a3e4`** (`1755.7 / 74.6 t/s`) | **exact** |
| `35B-A3B -ncmoe 48`, 2-GPU **`-sm layer`** | `244ff78bb67b2f10` (`2709.3 / 87.7 t/s`) | **`244ff78bb67b2f10`** (`1676.7 / 79.7 t/s`) | **exact** |
| `35B-A3B -ncmoe 48`, **1-GPU** (`HIP_VISIBLE_DEVICES=0`) | `244ff78bb67b2f10` (`3275.2 / 109.4 t/s`) | **`244ff78bb67b2f10`** (`3357.6 / 109.6 t/s`) | **exact** |
| **`Flash-Next IQ3_S` (77.86 GiB)**, 2-GPU **`-sm tensor`** | `db1819e220fa00ec` (`1465.3 / 67.8 t/s`) | **`db1819e220fa00ec`** (`1502.0 / 68.0 t/s`) | **exact** |

### 3. 3-Arch Compile Verification
* `ggml-cuda.cu`, `ggml-cuda-slab.cu`, `moe-expert-cache.cu`: `gfx1201`, `gfx1100`, `gfx1151` — all `rc=0`, `0` new warnings.
