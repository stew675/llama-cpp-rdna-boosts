# MTP `LLAMA_MTP_DEV_ROWS=1`: Reduce Per-Round Host Sync & D2H Overhead

- **Target baseline**: `v19-8e821c729-r474` (zero-offset `git apply --check -v` verified against `origin/main`, unchanged in these 3 files since `r473`)
- **Target block**: `block 0013` (`src/llama-context.h`, `src/llama-context.cpp`, `common/speculative.cpp` — 3 files, **10 hunks**, `+42/-12`)
- **Test platform**: Windows 11, 2x AMD Radeon AI PRO R9700 (`gfx1201`, 32 GiB each), ROCm `10.0.3688.0`, Intel Core Ultra 7 270K Plus

## Motivation

In `r473`, enabling `LLAMA_MTP_DEV_ROWS=1` by default fixed host-row readback reproducibility while introducing a `-4%` to `-6%` decode slowdown on Windows `-sm tensor` (`Qwen3.8-27B+MTP` and `Qwen4-35B-A3B+MTP`) compared to `LLAMA_MTP_DEV_ROWS=0`.

Tracing one MTP verify/draft round revealed **9 blocking WDDM synchronizations** under `DEV_ROWS=1` vs **1** under `DEV_ROWS=0`:

1. `buf_h_nextn_dev` was allocated with default `GGML_BACKEND_BUFFER_USAGE_ANY` instead of `GGML_BACKEND_BUFFER_USAGE_COMPUTE`, so `set_h_nextn_rows()` (20 KiB) bypassed `ggml_cuda_async_input_set()`'s 1 MiB pinned upload ring and fell through to `cudaMemcpyAsync(..., cudaStreamPerThread)` + `cudaStreamSynchronize(cudaStreamPerThread)` on **both** GPUs every round.
2. `llama_context::decode()` for `ctx_dft` waited on `state_src->ev_h_nextn_written` via CPU-blocking `ggml_backend_event_synchronize()` (copied from the Metal command-buffer timeout comment) instead of GPU-side `ggml_backend_event_wait(state_backend, ...)`.
3. `ev_h_nextn_written_recorded` and `ev_h_nextn_read_recorded` were never cleared after synchronization (`synchronize()`, `get_h_nextn_rows()`, `set_h_nextn_rows()`), causing repeated `hipEventSynchronize` calls on both GPUs for already-completed events (e.g., `ctx_dft::synchronize()` already completed `ev_h_nextn_read` during `draft()`, and `get_h_nextn_rows()` re-synced `ev_h_nextn_written` across `process()` and `accept()`).
4. `common/speculative.cpp` fetched only the last row in `process()` and issued a **second** synchronous D2H `get_h_nextn_rows()` in `accept()` whenever `n_accepted < n_drafted` (~50-70% of rounds).

## Changes (3 Files, 10 Hunks)

1. **`src/llama-context.cpp` (`h_nextn_dev_alloc`)**: Mark `buf_h_nextn_dev` as `GGML_BACKEND_BUFFER_USAGE_COMPUTE` so small `set_h_nextn_rows()` writes use the per-device pinned upload ring (`ggml_cuda_async_input_set`) without stalling `cudaStreamPerThread` on every GPU. (Leaf `h_nextn_dev` has `tensor->op == GGML_OP_NONE`, so Meta's `policy_tensor` mirrored placement is unchanged.)
2. **`src/llama-context.cpp` (`decode`)**: Use GPU-side `ggml_backend_event_wait(state_backend, state_src->ev_h_nextn_written.get())` on non-Metal backends (keeping host `ggml_backend_event_synchronize()` on Metal to preserve the Metal command-buffer timeout safeguard).
3. **`src/llama-context.h` & `src/llama-context.cpp` (`synchronize`, `get_h_nextn_rows`, `set_h_nextn_rows`, `decode`)**: Track `ev_h_nextn_written_synced` (reset to `false` on record, set `true` on `synchronize()` / `event_synchronize()`) and clear `ev_h_nextn_read_recorded` when `ctx_dft::synchronize()` or `set_h_nextn_rows()` completes it.
4. **`common/speculative.cpp` (`process`, `accept`)**: For small verify batches (`h_rows <= 16`, i.e., 1..16 rows = 20..320 KiB), fetch all `h_rows` into `verify_h[seq_id]` in a single `llama_get_embeddings_nextn_rows()` call and set `verify_row0[seq_id] = -1` so `accept()` reads from `verify_h[seq_id]` via host `memcpy` with zero extra GPU D2H syncs. Larger batches (`h_rows > 16`) retain the existing single-row device fallback.

## Verification (2x R9700, `-sm tensor`, `-ctk q8_0 -ctv q8_0`, `-fa on`, greedy `temp=0 top_k=1 seed=42`)

All runs below use the same WDDM AR flush patch so results isolate Fix #2 cleanly, and every prompt produces **100% bit-identical SHA256** across all three arms.

### 1. `Qwen3.8-27B-Q4_K_M` + Built-in MTP (`--spec-type draft-mtp-adaptive --spec-draft-n-max 4`)

| Arm | `warm` (13t) | `zh` (32t / 128tg) | `code1` (42t / 160tg) | `code2` (31t / 160tg) | Greedy SHA256 |
|---|---:|---:|---:|---:|---|
| `r473` `DEV_ROWS=1` (baseline) | `360 ms / 69.4 t/s` | `182 ms / 70.9 t/s` | `173 ms / 85.4 t/s` | `151 ms / 108.6 t/s` | `6ea74a3b,d8359d94,01d19b7f,68dd7ac3` |
| **Patched `DEV_ROWS=1`** | **`341 ms / 70.1 t/s`** | **`188 ms / 72.4 t/s`** (+2.1%) | **`170 ms / 89.3 t/s`** (**+4.6%**) | **`142 ms / 114.6 t/s`** (**+5.5%**) | `6ea74a3b,d8359d94,01d19b7f,68dd7ac3` |
| `r473` `DEV_ROWS=0` (ref) | `347 ms / 70.2 t/s` | `178 ms / 73.1 t/s` | `171 ms / 89.9 t/s` | `137 ms / 116.8 t/s` | `6ea74a3b,d8359d94,01d19b7f,68dd7ac3` |

### 2. `Qwen4-35B-A3B-Heretic Q4_K_M` + Sidecar MTP (`mtp-Qwen4-35B-A3B-Heretic-Q8_0.gguf`, `n_max=5`)

| Arm | `warm` (24t) | `zh` (32t / 128tg) | `code1` (42t / 160tg) | `code2` (31t / 160tg) | `16K` (15158t / 115tg) |
|---|---:|---:|---:|---:|---:|
| `r473` `DEV_ROWS=1` (baseline) | `487 ms / 70.7 t/s` | `150 ms / 135.0 t/s` | `725 ms / 129.2 t/s` | `132 ms / 123.4 t/s` | `1705.8 pp / 104.9 tg` |
| **Patched `DEV_ROWS=1`** | **`499 ms / 72.4 t/s`** (+2.4%) | **`159 ms / 137.8 t/s`** (+2.1%) | **`725 ms / 132.0 t/s`** (+2.2%) | **`128 ms / 126.4 t/s`** (+2.4%) | **`1717.3 pp / 111.4 tg`** (**+6.2%**) |

### 3. Multi-Slot (`-np 2`), Single-GPU (`ROCm0`), & `-sm layer` Neutrality

- `27B+MTP` `-np 2` concurrent slots (`-sm tensor`): `slot0` (`01d19b7f`) & `slot1` (`68dd7ac3`) both **100% bit-identical** to single-slot greedy output, `0` AR warnings.
- `27B+MTP` single-GPU (`-sm none -dev ROCm0`): `code1 70.7` vs `70.2 t/s`, `code2 82.0` vs `81.9 t/s`, bit-identical SHA256.
- `27B+MTP` 2-GPU `-sm layer`: `code1 60.4` vs `60.1 t/s`, `code2 70.1` vs `71.0 t/s`, bit-identical SHA256.
