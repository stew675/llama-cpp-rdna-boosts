# wip/win32-site-flush-remaining-r512

Follow-up to PR #479 (`r484` review comment #7629407754): hooks the remaining unhooked mid-run host-blocking sites in `ggml/src/ggml-cuda/ggml-cuda.cu` (Block `0016`, 100% inside `#if defined(_WIN32) && defined(GGML_USE_HIP)`) while keeping `GGML_CUDA_AR_WIN32_FLUSH` default-on as the additive backstop.

### Hooked sites (18 hooks across 14 functions)
1. `ggml_backend_cuda_buffer_init_tensor` (`sync=1`, before `cudaStreamSynchronize`)
2. `ggml_cuda_async_input_arm_locked` (`alloc=0`, before `cudaMallocHost`; lock order `d.mtx -> g_win32_comm_mtx` stated)
3. `ggml_backend_cuda_buffer_cpy_tensor` (both foreign-library and same-library branches, `sync=1`, before `cudaStreamSynchronize`)
4. `ggml_backend_cuda_buffer_cpy_tensor_n` (both per-device staged drain and final `cudaStreamSynchronize`, `sync=1`)
5. `ggml_cuda_kv_stage_seg_grow` (`alloc=0`, before `cudaMallocHost`)
6. `ggml_cuda_kv_stage_mirror_fill` (`sync=1`, before `cudaDeviceSynchronize` + D2H `cudaMemcpy`)
7. `ggml_cuda_kv_stage_ring_resize` (`sync=1`, before `cudaDeviceSynchronize`)
8. `ggml_cuda_kv_stage_mirror_refresh` (`sync=1`, before `cudaDeviceSynchronize` + D2H `cudaMemcpy`)
9. `ggml_backend_cuda_kv_region_init_tensor` (`sync=1`, before synchronous `cudaMemset`)
10. `ggml_backend_cuda_kv_region_dev_stage` (`alloc=0`, before `cudaFree`/`cudaMalloc`; lock order `dev_stage mutex[device] -> g_win32_comm_mtx` stated)
11. `ggml_backend_cuda_kv_region_rows_from_host` (all 3 `cudaStreamSynchronize` paths, `sync=1`; lock order `pin_lock -> stg_lock -> g_win32_comm_mtx` stated)
12. `ggml_cuda_host_malloc` (`alloc=0`, before `cudaMallocHost`)
13. `ggml_backend_cuda_set_tensor_2d_async` (`alloc=0` on splice ring growth, `sync=1` on `hipEventSynchronize`)
14. Pre-capture entry (immediately before `ggml_cuda_lock_counter.fetch_add(1)`, `sync=1`): drains pending peer AR launches while `ggml_cuda_graph_capture_active()` is still false, covering `kv_stage_capture_begin` and `cudaGraphInstantiate` without ever touching a capturing stream.

- **Base**: `v19-8e821c729-r512` canonical tree `bc285e2d67233afcdd3dad5cf93fc2f88c1775d2` (single file `ggml/src/ggml-cuda/ggml-cuda.cu`, `+63/-0`; resulting tree `6d34eed7d9156c13ccd46b9496d7d2b44fd4dacf`).
- **Patch SHA256**: `902963e6276201f0add404da5aed4ec51d7e9097910a58817c9dfd6e487b68d1` (LF-only, `git apply --check --whitespace=error` & `git am --whitespace=error` verified).
- **3-arch compile (`gfx1201`, `gfx1100`, `gfx1151`)**: all `rc=0`, `0` new warnings.
- **Windows verification (`2x R9700 -sm tensor`, `Qwen4-35B-A3B Q4_K_M + MTP Q8_0`, `-c 8192 -n 256`, graphs active)**:
  - Census delta vs `r512`: `19269 (alloc=102, sync=19167)` -> **`19622 (alloc=111, sync=19511)`** (`+9 alloc`, `+344 sync`, non-vacuous).
  - `SITE=1, HEUR=0` (`0` heuristic flushes over `8481 + 719` AR calls): `graphs reused = 100`, `2150.4 pp / 127.9 tg`, zero stalls, clean greedy SHA256 `060f9186146dd16d`.
