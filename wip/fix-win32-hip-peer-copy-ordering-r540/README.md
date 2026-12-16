# Win32/WDDM: Stage Non-P2P Cross-Device Peer Copies to Fix `hipMemcpyPeerAsync` Stream-Ordering Corruption

- **Target baseline**: `v20-8e821c729-r540` (`9c311237`, canonical tree `6935cc46f6d60f42d039581075101a354f4891d9`, llama.cpp fork point `8e821c729`).
- **Patched tree** (`git am --whitespace=error` verified): `b780cecb86c13aadcad24558d73fa55a0aef339d`.
- **Patch**: `0001-ggml-hip-stage-Win32-WDDM-non-P2P-peer-copies.patch` (`24490` bytes, SHA-256 `706bfed52eac774c057422354d4db41cb26b32e9bed678f470f850c0ee88181d`).
- **Scope**: 1 file (`ggml/src/ggml-cuda/ggml-cuda.cu`, block `0001`).
  - The WDDM peer-copy staging predicate `ggml_cuda_win32_peer_copy_needs_staging()` is guarded by `#ifndef GGML_CUDA_NO_PEER_COPY` and `#if defined(_WIN32) && defined(GGML_USE_HIP)` (compiles to `return false;` on Linux/CUDA).
  - Platform-independent hardening inside `ggml_cuda_peer_copy_staged()` (also compiled on Linux/CUDA): caps the persistent pinned bounce buffer at `32 MiB` and streams larger transfers in `32 MiB` chunks, uses a 16-slot `(d2h, done)` event ring with chain-tail drain on wrap/realloc to avoid HIP execution-time event-rebinding circular deadlocks, coordinates with `ggml_cuda_lock` / `ggml_cuda_lock_cv` (plus stream-capture self-deadlock assertions) so staged copies do not poison concurrent threads' graph captures, uses `cudaHostAlloc(..., cudaHostAllocPortable)` under `#if defined(GGML_USE_HIP)`, and skips redundant cross-device `copy_event` record/wait in `ggml_backend_cuda_cpy_tensor_async_impl()` when `use_staged == true` (since H2D runs directly on `dst_stream`).
- **Test hardware**: Windows 11 (26300), 2× AMD Radeon AI PRO R9700 (`gfx1201`, 32 GiB each), 64 GiB RAM, ROCm `10.0.3688.0` (`amdhip64_7.dll` TheRock). *(Note: building `r540` on Windows additionally requires the 1-line `#ifdef _WIN32` compile fix submitted separately in PR #541.)*
- **Acknowledgements**: Thanks to `@stew675` for maintaining this repository on personal time. This standalone bugfix isolates a silent multi-GPU `-sm layer` decode corruption bug discovered while verifying Windows WDDM workloads.

---

## Root Cause (Pure-HIP Hardware Reproducer)

On Windows 11 WDDM ROCm (`amdhip64_7.dll` 10.0.3688.0, 2× R9700 `gfx1201`), direct PCIe P2P is unavailable (`hipDeviceCanAccessPeer(0, 1) == 0`, `hipDeviceCanAccessPeer(1, 0) == 0`), so `hipMemcpyPeerAsync` internally falls back to a driver-staged transfer. A standalone Python/`amdhip64_7.dll` probe (zero llama.cpp code) shows that this internal non-P2P `hipMemcpyPeerAsync` path **ignores prior work queued on `src_stream`** and executes out-of-order, copying stale bytes from the previous iteration:

```text
hipDeviceCanAccessPeer: 0->1=0, 1->0=0

Probe A (non-blocking stream s0: hipMemsetAsync(d0_big) x4-8 -> hipMemsetAsync(d0, val, s0) -> hipMemcpyPeerAsync(d1, 1, d0, 0, N, s0)):
  N =    16,384 B : bad = 20/20  (100% failure: copied previous iteration's bytes 0x00, 0x0d, 0x1a, ...)
  N =    65,536 B : bad = 20/20
  N = 1,048,576 B : bad = 20/20
  N = 16,777,216 B: bad = 20/20

Probe C (cross-device event wait + hipMemcpyPeerAsync -> e0 -> s1 D2D):
  N = 16,777,216 B: bad = 20/20

Probe Staged (D2H pinned on s0 -> hipEventRecord(e_d2h, s0) -> hipStreamWaitEvent(s1, e_d2h) -> H2D on s1 -> D2D on s1):
  N = 16,777,216 B: bad =  0/20  (100% pass, zero host synchronize)
```

In `llama.cpp`, `ggml_backend_cuda_cpy_tensor_async_impl` (used between GPU 0 and GPU 1 splits under `-sm layer`) called `cudaMemcpyPeerAsync` whenever `ggml_cuda_slab_peer_copy_ok()` returned `true` (always true on Windows where `GGML_CUDA_SLAB=0`). Whenever GPU 0 had pending async work queued on its compute stream (e.g., HIP Graph replay or sub-identity MoE expert-cache fills + `MUL_MAT_ID`), `hipMemcpyPeerAsync` copied stale hidden-state bytes to GPU 1, producing severe gibberish (`The user asks wants ...` or `'3333333333...'`). Setting `AMD_SERIALIZE_COPY=1` (wait before copy) eliminated the corruption while `AMD_SERIALIZE_COPY=2` (wait after copy) did not, independently confirming the copy outran prior work on `src_stream`.

---

## Fix (`ggml/src/ggml-cuda/ggml-cuda.cu`)

1. Add `ggml_cuda_win32_peer_copy_needs_staging(int src_physical, int dst_physical)` (inside `#ifndef GGML_CUDA_NO_PEER_COPY`):
   - Under `#if defined(_WIN32) && defined(GGML_USE_HIP)`, short-circuits `src_physical == dst_physical` to `false`, caches `hipDeviceCanAccessPeer(a, b)` once via `std::call_once`, and returns `true` for pairs lacking bidirectional direct P2P (`!(can_p2p[src][dst] && can_p2p[dst][src])`).
   - Escape hatch `GGML_CUDA_WIN32_STAGED_PEER=0` (via `ggml_cuda_env_int`) disables the workaround for A/B bisection.
   - Compiles to `return false;` on Linux and CUDA.
2. Route all three cross-device copy sites in `ggml-cuda.cu` through staging when `ggml_cuda_win32_peer_copy_needs_staging(src_physical, dst_physical)` is `true`:
   - `ggml_backend_cuda_cpy_tensor_async_impl` (reuses `ggml_cuda_peer_copy_staged`; skips redundant `copy_event` record/wait because H2D runs directly on `dst_stream`, while recording `ev_nowait` on `src_stream` and documenting that consumers of `dst` are ordered on `dst_stream`),
   - `ggml_backend_cuda_buffer_cpy_tensor` (foreign-library `src` returns `false` to `ggml-base` host bounce; same-library uses `ggml_cuda_peer_copy_staged`),
   - `ggml_backend_cuda_buffer_cpy_tensor_n` (uses `ggml_cuda_peer_copy_staged` with its existing per-dst drain).
3. Harden `ggml_cuda_peer_copy_staged()`:
   - Cap the persistent pinned bounce buffer at `32 MiB` (`k_max_stage`) and stream larger transfers in `32 MiB` chunks so large copies do not permanently pin hundreds of MiB of WDDM non-local SYSMEM.
   - Replace the single `(d2h, done)` event pair with a `16`-slot event ring (`k_ev_ring = 16`). On HIP, a queued `hipStreamWaitEvent` resolves against the latest `hipEventRecord` of that handle at execution time, so re-recording a single handle inside a `> 32 MiB` chunk loop or across back-to-back async copies would create a circular `src_stream <-> dst_stream` deadlock. When the ring wraps to an armed slot (or before reallocating `st.buf`), `ggml_cuda_peer_stage_drain_locked()` flushes active WDDM comm and synchronizes `st.done[st.last_slot]` to retire the entire prior causal chain before any handle is re-recorded.
   - Coordinate with `ggml_cuda_lock` / `ggml_cuda_lock_cv` (`ggml_cuda_lock_counter == 0`) under documented lock order `g_peer_stage_mtx -> ggml_cuda_lock -> g_win32_comm_mtx` and assert neither stream is capturing via `ggml_cuda_peer_stream_is_capturing()` so staged copies cannot poison another thread's active graph capture or self-deadlock.
   - Use `cudaHostAlloc(..., cudaHostAllocPortable)` under `#if defined(GGML_USE_HIP)` (keeping `cudaMallocHost` unchanged for CUDA/MUSA).

*(Note: Windows defaults `-sm tensor` all-reduce to the `internal` host-staged pipeline rather than `hipMemcpyPeerAsync`; explicit opt-in `GGML_CUDA_ALLREDUCE=ce`/`q8ce` or `GGML_CUDA_AR_P2P_LARGE=1` on Windows WDDM is outside this bugfix's scope.)*

---

## Verification (2× R9700, Win11 WDDM, ROCm 10.0.3688.0, `v20-8e821c729-r540` + PR #541)

### 1. Direct Hardware Stress Test: `> 32 MiB` Chunking & 16-Slot Event Ring Wrap (`ROCm0 <-> ROCm1`)
Standalone C++ harness linked against `ggml` / `ggml-hip` exercising `ggml_backend_tensor_copy` (sync) and `ggml_backend_tensor_copy_async` (async) between `ROCm0` and `ROCm1`:

| Case | Default (`GGML_CUDA_WIN32_STAGED_PEER=1`) | Opt-out (`GGML_CUDA_WIN32_STAGED_PEER=0`) |
| --- | --- | --- |
| Sync `96 MiB` (3 chunks, `0->1` & `1->0`) | `bad=0` (`17.5 ms`, `5.36 GB/s`) | `bad=0` (`14.6 ms`, `6.40 GB/s`) |
| Sync `600 MiB` (19 chunks, forces 16-slot ring wrap) | `bad=0` (`57.4 ms`, **`10.20 GB/s`**) | `bad=0` (`77.7 ms`, `7.54 GB/s`) |
| Async `600 MiB` (19 chunks, forces 16-slot ring wrap) | `bad=0 / 157,286,400` (`66.5 ms`) | `bad=0` (`83.7 ms`) |
| `32×` back-to-back async `4 MiB` (2× ring wrap, no host sync between copies) | `bad_tensors=0/32`, `bad_elems=0` (`21.6 ms`) | `bad_tensors=0/32` (`23.0 ms`) |

Zero deadlocks, zero WDDM TDRs, 100% bit-exact integrity across all chunked and ring-wrapped transfers.

### 2. `Qwen4-35B-A3B-Q4_K_M` — `-sm layer` with Default HIP Graphs ON (`-ncmoe 32 -sm layer -ngl 999 -c 4096 -fa on --temp 0 --seed 1 -n 48`)

| Case | Result | `pp` (t/s) | `tg` (t/s) | Greedy SHA256 | Needle (`EAGLE-9941`) |
| --- | --- | ---: | ---: | --- | --- |
| `P1_OPT_OUT` (`GGML_CUDA_WIN32_STAGED_PEER=0`, stock bug) | gibberish (`The user asks wants ... E4 of::The] ...`) | 379.3 | 94.6 | `ebd0fdce6dd51ecd` | **FAIL** |
| **`P2_DEFAULT_FIX` (0 overrides, HIP Graphs ON)** | clean | **407.8** | **89.9** | **`37fc80d62d420f5d`** | **HIT** |
| `P3_NO_GRAPHS_REF` (`GGML_CUDA_DISABLE_GRAPHS=1`) | clean | 353.9 | 86.8 | **`37fc80d62d420f5d`** | **HIT** |

`P2_DEFAULT_FIX` (HIP Graphs ON) matches `P3_NO_GRAPHS_REF` **bit-exact** (`37fc80d62d420f5d`).

### 3. `Qwen4-35B-A3B-Q4_K_M` — `-sm layer -ts 10,1` with `GGML_CUDA_DISABLE_GRAPHS=1` (`MOE_EXPERT_CACHE_MIB=2048 --host-experts pinned -n 24`)

| Case | Result | `pp` (t/s) | `tg` (t/s) | Greedy SHA256 |
| --- | --- | ---: | ---: | --- |
| `P4_OPT_OUT` (`GGML_CUDA_WIN32_STAGED_PEER=0`, stock bug) | `'333333333333333333333333'` | 124.5 | 41.5 | `6a10e558c40ef658` |
| **`P5_DEFAULT_FIX` (0 overrides)** | clean | **158.7** | **35.9** | **`4cdb991db7f0ef91`** |
| `P5_SINGLE_GPU_REF` (`-ts 1,0`, 1 GPU) | clean | 219.7 | 36.2 | **`4cdb991db7f0ef91`** |

`P5_DEFAULT_FIX` matches single-GPU `-ts 1,0` **bit-exact** (`4cdb991db7f0ef91`).

### 4. `Qwen3.8-Flash-Next-Q4_K_M` (110.96 GiB) — `1M -np 8 -sm layer -ts 2,3` with Default HIP Graphs ON
Command: `llama-server -sm layer -ts 2,3 -ncmoe 18 -ngl 99 -c 1048576 -np 8 --kv-attendance-pool on -lzm on -kvu -fa on -fit off -ctk q8_0 -ctv q8_0`, `MOE_HOST_POOL_PIN=1` (on `v20-8e821c729-r540`, which includes folded PR #535; **no `GGML_CUDA_DISABLE_GRAPHS=1`**):
- Previously produced gibberish (`full-filled of of. and. and of..`).
- With this fix and default HIP Graphs ON: booted ready in `73.5 s`, `pp=11.52 t/s`, `tg=6.23 t/s`, 0 TDR, exact needle recall (`EAGLE-9941` HIT).

### 5. Build, Warning & Patch Hygiene Gates (Against `v20-8e821c729-r540`)
- Reconstructed exact `v20-8e821c729-r540` tree (`6935cc46f6d60f42d039581075101a354f4891d9`), applied patch via `git am --whitespace=error` with 0 fuzz / 0 warnings (patched tree `b780cecb86c13aadcad24558d73fa55a0aef339d`).
- `scripts/check-system-headers.py --diff-from r540-official`: `OK` (1 file, 238 inserted lines).
- `scripts/check-windows-portability.sh --diff-from r540-official`: `OK` (1 file, 0 findings).
- `scripts/check-windows-paths.sh`: `OK` (6353 tracked paths).
- Full Windows `gfx1201` HIP build (`529/529`): 0 new warnings in `ggml-cuda.cu`.
- `-DGGML_CUDA_NO_PEER_COPY -Wunused-function -fsyntax-only` on `ggml-cuda.cu`: `rc=0`, 0 peer-copy / staging unused-function warnings.

---

## Explicitly Untested Paths
- **Linux / CUDA / MUSA**: Not compiled or tested on hardware (`ggml_cuda_win32_peer_copy_needs_staging` compiles to `return false;`; platform-independent `ggml_cuda_peer_copy_staged` event ring, 32 MiB chunking, and `ggml_cuda_lock` capture barrier were verified on Windows HIP and checked statically for CUDA/MUSA preprocessor branches).
- **Windows multi-GPU with hardware P2P (`canAccessPeer == 1`) or `GGML_CUDA_SLAB=1`**: Untested on hardware (`canAccessPeer == 0` on 2× R9700 WDDM).
