# Windows WDDM HIP `-sm tensor` Internal AllReduce Deadlock Fix (`v18-8e821c729-r465`)

## Summary

Fixes a 3-way cyclic deadlock on **Windows WDDM** multi-GPU HIP `-sm tensor` runs using the internal spin-wait AllReduce pipeline (`allreduce-hip.cu`), which causes:
- `W internal AR: peer arrival not observed within the 20000 ms hard cap` on even 33–44 token prompts under default `GGML_CUDA_AR_*` settings, followed by `ROCm error: unspecified launch failure` / `ggml_abort()` (Windows WDDM 10 s TDR reset);
- Every 4-token `--spec-type draft-mtp` verification step on dense `qwen35` models deadlocking the spin barrier;
- Large `GGML_CUDA_AR_COPY_THRESHOLD` (e.g. `1 GiB` chunked-kernel prefill) hanging mid-graph during long prefills.

Zero change on Linux or CUDA builds (`#if defined(_WIN32) && defined(GGML_USE_HIP)` / `#ifdef _WIN32` in HIP code; optional proc `"ggml_backend_comm_flush"` resolves to `nullptr` elsewhere).

---

## 1. Diagnostic Evidence (Ruling Out ROCm Runtime & AMD Driver)

Tested on **Windows 11, 2x AMD Radeon AI PRO R9700 (`gfx1201`), AMD driver `32.0.32029.2010` (2026-11-18)**, `Qwen3.8-27B-Q4_K_M`, `-c 131072 -sm tensor -dev ROCm0,ROCm1 -lm none`, `GGML_CUDA_AR_COPY_THRESHOLD=1073741824`, `GGML_CUDA_AR_SPIN_HARD_MS=3000`:

### 2x2 Engine vs ROCm Runtime Cross-Swap

| Engine | ROCm Runtime (`amdhip64_7.dll`) | `short` (33 tok) | `16k` (15,411 tok) | `internal AR` warnings |
| --- | --- | --- | --- | --- |
| `r114` (old) | `2026-10-22` (`63c056a9`) | 2.0 s (`41.6 t/s`) | 11.2 s (`pp 1572 / tg 46.6`) | **0** |
| `r114` (old) | `2026-12-03` (`0325503c`) | 2.0 s (`42.1 t/s`) | 11.0 s (`pp 1602 / tg 44.5`) | **0** |
| `r462` (new) | `2026-10-22` (`63c056a9`) | **13.6 s (`call 383` hard cap)** | **timeout** | 2 |
| `r462` (new) | `2026-12-03` (`0325503c`) | **12.9 s (`call 383` hard cap)** | **timeout** | 2 |

### Rollback Bisection (Same Machine & Driver)
- `r114` / `r116` / `r131` / `r142`: **0** AR timeouts (`16k` prefill `1572–1633 t/s`).
- `r176` / `r223` / `r258` / `r266`: `short` passes (`1.8–2.4 s`), `16k` hangs around `8192` tokens (note `r223` shares the exact same `amdhip64_7.dll` sha `a09d8c91` as `r142`).
- `r412` / `r462`: `short` (33 tok) itself hits `call 383` hard cap (`13–14 s`); without lowering `GGML_CUDA_AR_SPIN_HARD_MS`, the 20 s default triggers WDDM TDR (`unspecified launch failure`).

---

## 2. Root Cause

Unlike Linux ROCm KFD (where `hipLaunchKernel` writes directly to user-mode AQL rings and rings the doorbell immediately), **Windows WDDM** buffers kernel launches in per-device host command buffers until either the buffer fills or a flush/query/sync submits it to hardware.

1. **Graph-end / sync cyclic deadlock (affects default `1 MB` threshold, short prompts, and `draft-mtp` verify batches):**
   - `ggml_backend_meta_graph_compute()` enqueues subgraphs and `ggml_cuda_ar_kernel` launches asynchronously onto `ROCm0` and `ROCm1` and returns without flushing either rank's WDDM command buffer.
   - Immediately afterward, either `ggml_backend_meta_synchronize()` calls `ggml_backend_synchronize(ROCm0)` **before** `ROCm1`, or `llama_context` reads mirrored logits/tokens from `ROCm0` (`hipMemcpyDtoH`).
   - Blocking on `ROCm0` flushes `ROCm0`'s command buffer and parks the host thread, while `ROCm1`'s matching AR kernels are still buffered unsubmitted on the host:
     - CPU waits on `ROCm0` -> `ROCm0` spins inside `ggml_cuda_ar_kernel` waiting on `ROCm1` -> `ROCm1` waits for CPU to return and flush `ROCm1`.
   - Enabling `GGML_CUDA_AR_KER_EVENTS=1` masks the deadlock (because `hipEventSynchronize` flushes both GPUs), but incurs host-blocking sync on every single AR call (~20–30 t/s decode penalty on `Qwen4-35B-A3B`).

2. **Mid-graph WDDM asymmetry on multi-chunk ARs (`GGML_CUDA_AR_COPY_THRESHOLD > 1 MB`):**
   - When a single prefill AR exceeds `GGML_CUDA_AR_MAX_BYTES` (`1 MB`, e.g. `1024 tok x 5120 dim x 2 B = 10 MB` = 10 chunks x ~130 ARs = ~1,300 spin kernels in one graph), one rank's WDDM command buffer can fill and auto-flush mid-graph before its peer's.

---

## 3. Fix (`0001-win32-wddm-hip-allreduce-comm-flush.patch`)

Targets `v18-8e821c729-r465` (verified `git apply --check --whitespace=error` with zero offset and zero fuzz):

1. **`ggml/src/ggml-cuda/ggml-cuda.cu`** (`#if defined(_WIN32) && defined(GGML_USE_HIP)`):
   - Adds `ggml_backend_cuda_comm_flush(void * comm_ctx_v)`: when `comm_ctx->ar_pipeline != nullptr`, issues a non-blocking `hipStreamQuery(cuda_ctx->stream())` on every rank so all WDDM command buffers are submitted before the host can block on rank 0.
   - Registers `"ggml_backend_comm_flush"` in `ggml_backend_cuda_reg_get_proc_address()`.
2. **`ggml/src/ggml-backend-meta.cpp`**:
   - Resolves optional `"ggml_backend_comm_flush"` (null on Linux/CUDA -> single predicted-not-taken null check).
   - Calls `comm_flush` once at the end of `ggml_backend_meta_graph_compute()` (outside per-subgraph HIP graph capture) and once at the top of `ggml_backend_meta_synchronize()` before the sequential per-rank sync loop.
   - Cost on decode/verify: **1 non-blocking `hipStreamQuery` per GPU per graph** (instead of 80–130 host syncs per token).
3. **`ggml/src/ggml-cuda/allreduce-hip.cu`** (`#ifdef _WIN32`):
   - In `ggml_cuda_ar_allreduce_raw()`'s chunked-kernel loop, when `ne > max_chunk_elems && last_chunk && !p->ker_events`, issues non-blocking `hipStreamQuery(p->compute[i])` across all ranks.
   - Uses `p->compute[i]` directly (no `backends[i]` dependency, so standalone `GGML_MULTI_AR_NO_BACKEND_ENTRY` builds cleanly too).
   - Zero execution on default `<= 1 MB` single-chunk decode/verify calls.

---

## 4. Verification Results (Windows 11, 2x R9700 `gfx1201`)

> **Build-tree note:** Runtime measurements below were compiled and verified on the local `v18-8e821c729-r462` tree (where `allreduce-hip.cu` used `cuda_ctx->stream()`); the submitted patch is cleanly adapted to `v18-8e821c729-r465`'s `p->compute[i]` refactor (`ggml-backend-meta.cpp` is byte-identical between `r462` and `r465`, and `git apply --check --whitespace=error` passes with zero offset on `v18-8e821c729-r465` tree `3a907640`).

### A. Before vs After (`-sm tensor -dev ROCm0,ROCm1 -ctk q8_0 -ctv q8_0 -fa on -b 2048 -ub 1024`)

| Model & Config | AR Env | `short` (`pp` / `tg`) | `16k` or `33k` (`pp` / `tg`) | `61.5k` (`pp` / `tg`) | `internal AR` / Errors |
| --- | --- | --- | --- | --- | --- |
| **BEFORE** `Qwen4-35B-A3B-Heretic Q4_K_M` 128K | default (`1 MB / 20s`) | **CRASH (`call 239` 20s + TDR `ggml_abort`)** | — | — | fatal crash |
| **AFTER** `Qwen4-35B-A3B-Heretic Q4_K_M` 128K | default (`1 MB / 20s`, **no env**) | `37.4` / `96.95 t/s` | 15.4K: `1186.7` / `97.59 t/s` | `1762.8` / `89.21 t/s` | **0** |
| **AFTER** `Qwen4-35B-A3B-Heretic Q4_K_M` 128K | `COPY_THRESHOLD=1GiB` | `71.1` / **`115.61 t/s`** | 15.4K: `1421.0` / **`105.22 t/s`** | `1956.3` / **`94.07 t/s`** | **0** |
| **AFTER** `Qwen4-35B-A3B-Heretic Q4_K_M` **1M** | `COPY_THRESHOLD=1GiB` | `70.6` / **`109.90 t/s`** | 30.8K: `1676.0` / **`99.24 t/s`** | `1981.9` / **`94.03 t/s`** | **0** |
| **AFTER** `Qwen4-35B-A3B-Heretic Q4_K_M` **1M** + `ngram-mod` | `COPY_THRESHOLD=1GiB` | `69.6` / **`110.21 t/s`** | 15.4K: `1261.9` / `87.36 t/s` | — | **0** |
| **BEFORE** `Qwen3.8-27B Q4_K_M` 128K + `draft-mtp` | default (`1 MB / 20s`) | **HANG >100 s (5x 20s hard cap)** | — | — | 5x hard cap |
| **AFTER** `Qwen3.8-27B Q4_K_M` 128K + `draft-mtp` | default (`1 MB / 20s`, **no env**) | `59.0` / `65.37 t/s` | 15.4K: `920.4` / `75.01 t/s` | — | **0** |
| **AFTER** `Qwen3.8-27B Q4_K_M` 128K + `draft-mtp` | `COPY_THRESHOLD=1GiB` | `56.4` / **`68.79 t/s`** | 15.4K: `1444.2` / **`87.33 t/s`**; 30.8K: `1475.2` / **`84.43 t/s`** | — | **0** |
| **AFTER** `Qwen3.8-27B Q8_0` 128K + `draft-mtp` | `COPY_THRESHOLD=1GiB` | `57.7` / **`51.43 t/s`** | 15.4K: `1544.3` / **`68.99 t/s`**; 30.8K: `1620.9` / **`64.32 t/s`** | — | **0** |
| **AFTER** `Qwen3.8-27B Q8_0` **256K** + `draft-mtp` | `COPY_THRESHOLD=1GiB` | `30.6` / `46.08 t/s` | 30.8K: `1451.7` / **`53.96 t/s`** | — | **0** |

### B. Deterministic Greedy Parity (`temperature=0, seed=42, max_tokens=128`)

- **`Qwen3.8-27B Q4_K_M`** (691 bytes output):
  - Pure copy-engine reference (`COPY_THRESHOLD=1`, no MTP): `sha256 = 50de973f46dd` (`11.24 t/s`)
  - Fixed default `1 MB` (no MTP): `sha256 = 50de973f46dd` (`54.40 t/s`) — **byte-identical**
  - Fixed `1 GiB` (no MTP): `sha256 = 50de973f46dd` (`54.03 t/s`) — **byte-identical**
  - Fixed `1 GiB` + `draft-mtp`: `sha256 = 50de973f46dd` (`69.20 t/s`) — **byte-identical**
- **`Qwen4-35B-A3B-Heretic Q4_K_M`** (694 bytes output):
  - Pure copy-engine reference (`COPY_THRESHOLD=1`): `sha256 = 7f54904eb3e9` (`20.39 t/s`)
  - Fixed default `1 MB` (no env): `sha256 = 7f54904eb3e9` (`110.83 t/s`) — **byte-identical**
  - Fixed `1 GiB`: `sha256 = 7f54904eb3e9` (`110.76 t/s`) — **byte-identical**
  - Fixed `1 GiB` (1M + `ngram-mod`): `sha256 = 7f54904eb3e9` (`110.21 t/s`) — **byte-identical**

### C. Non-Tensor Regression Check (`Qwen3.8-27B Q4_K_M` + `draft-mtp`)
- Single-GPU (`-sm none -dev ROCm0`): `sha256 = 32d368d4adc5`, `tg = 55.36 t/s`
- Dual-GPU layer split (`-sm layer -dev ROCm0,ROCm1`): `sha256 = 32d368d4adc5`, `tg = 48.65 t/s` — **byte-identical**, zero regression.
