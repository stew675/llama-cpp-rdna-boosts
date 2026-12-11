# Windows WDDM: Single-Chunk Deep-Graph HIP AllReduce Deadlock Fix (`allreduce-hip.cu`)

- **Target baseline**: `v19-8e821c729-r474` (zero-offset `git apply --check -v` verified against `origin/main`, unchanged in `allreduce-hip.cu` since `r473`)
- **Target block**: `block 0002` (`ggml/src/ggml-cuda/allreduce-hip.cu`, 1 file, **2 hunks**, `+49/-8`, 100% guarded by `#ifdef _WIN32`)
- **Test platform**: Windows 11, 2x AMD Radeon AI PRO R9700 (`gfx1201`, 32 GiB each), ROCm `10.0.3688.0`, Intel Core Ultra 7 270K Plus

## Root Cause

In `allreduce-hip.cu`, the `#ifdef _WIN32` rank-flush guard only ran for multi-chunk all-reduces:

```cpp
if (last_chunk && ne > (int64_t) max_chunk_elems && !p->ker_events)
```

On Windows WDDM, kernel launches are buffered in per-device user-mode command queues until a queue fills or is explicitly queried (`hipStreamQuery`). On a 64-layer dense model (`Qwen3.8-27B`, 128 ARs per graph), Layer 3 (the first full-attention layer, right after AR #6 of the graph) triggers a mid-graph synchronous allocation/submission on Rank 0 while Rank 1's first 6 single-chunk AR launches (`ne = 13 * 5120 = 66560`..`17 * 5120 = 87040`, well below `max_chunk_elems`) are still buffered in Rank 1's WDDM user-mode queue.

Rank 0's AR kernel reaches the arrival barrier and spins until `GGML_CUDA_AR_SPIN_HARD_MS`, poisoning 6 consecutive AR calls on GPU 0 and 4 on GPU 1 (`10 * spin_hard_ms` total):

- With `GGML_CUDA_AR_SPIN_HARD_MS=1000`: `10.28 s` hang (`10 * 1002 ms`)
- With `GGML_CUDA_AR_SPIN_HARD_MS=3000`: `30.36 s` hang (`call 134` with MTP / `call 262` without MTP)
- With upstream default `GGML_CUDA_AR_SPIN_HARD_MS=20000`: **`~200 s` hang** on the very first short prompt (`"你好"`, 13 tokens)

## Why Not Flush Every AR?

Calling `hipStreamQuery()` on every single-chunk AR adds `~75-100 us` per AR on Windows WDDM (`p50` AR latency jumps from `0.4 us` to `95.8 us`), cutting steady-state decode by ~36% (`Qwen4-35B-A3B` `116.9 -> 74.3 t/s`, `Qwen3.8-27B+MTP` `122.4 -> 87.1 t/s`).

## Fix (2 Hunks, `#ifdef _WIN32` Only)

Keep steady-state small decode / MTP-verify ARs flush-free (`0 us` overhead) while flushing all situations where WDDM queue asymmetry can occur:

1. Multi-chunk or prefill shapes: `ne > (int64_t) max_chunk_elems || ne > 65536` (covers all prefills >= 13 tokens at `n_embd=5120`, while keeping 1..6-token decode & MTP verify batches <= 65536 flush-free in steady state).
2. Shape transitions: `ne != p->win32_last_ne` (at most 1 flush on AR #0 when switching between prefill and decode/verify shapes).
3. Cold warmup of each small shape (`win32_warm[16]`): first `256` AR calls per shape (`<= 65536` elems), covering 2 full 64-layer graphs of cold `hipMalloc` / Tensile / hipBLASLt workspace allocations.

## Verification (2x R9700, `-sm tensor`, `-ctk q8_0 -ctv q8_0`, `-fa on`, `GGML_CUDA_AR_COPY_THRESHOLD=1073741824`)

### 1. Deadlock Elimination & 16K Long Context (`Qwen3.8-27B-Q4_K_M`, greedy `temp=0 top_k=1 seed=42`)

| Case | `hard_ms` | Warm 13t pp | 16K (15160t) pp | 16K tg | AR warnings | Greedy SHA256 (warm / 16K) |
|---|---:|---:|---:|---:|---:|---|
| Official `r473` + MTP (`n_max=4`) | `3000` | `30361.4 ms` (`0.4 t/s`) | `1102.7 t/s` | `92.7 t/s` | **2** (`call 134`) | `6ea74a3b8e` / `7017c98257` |
| Patched + MTP (`n_max=4`) | `20000` (default) | **`394.7 ms`** (`32.9 t/s`, **76.9x**) | **`1167.9 t/s`** | **`99.1 t/s`** | **0** | `6ea74a3b8e` / `7017c98257` |
| Patched NO-MTP | `20000` (default) | **`350.0 ms`** (`37.1 t/s`) | **`1312.9 t/s`** | **`54.4 t/s`** | **0** | `6ea74a3b8e` / `7017c98257` |

### 2. Neutrality Checks (`Qwen4-35B-A3B` + sidecar MTP, Single-GPU `ROCm0`, `-sm layer`, `-np 2`)

- `Qwen4-35B-A3B-Heretic Q4_K_M + sidecar MTP (n_max=5)` 16K (`15158t`, `hard_ms=20000`): `pp 1717.3 t/s` (vs `1705.8`), `tg 111.4 t/s` (vs `104.9`), `0` AR warnings, bit-identical SHA256 (`12aa6cb537`).
- `Qwen3.8-27B+MTP` single-GPU (`-sm none -dev ROCm0`): `code1 70.7` vs `70.2 t/s`, `code2 82.0` vs `81.9 t/s`, bit-identical SHA256 (`6ea74a3b`, `9a78a49d`, `58d86c7a`).
- `Qwen3.8-27B+MTP` 2-GPU `-sm layer`: `code1 60.4` vs `60.1 t/s`, `code2 70.1` vs `71.0 t/s`, bit-identical SHA256 (`6ea74a3b`, `9a78a49d`, `58d86c7a`).
- `Qwen3.8-27B+MTP` `-np 2` concurrent slots (`-sm tensor`, `hard_ms=20000`): `0` AR warnings, bit-identical SHA256 (`01d19b7f`, `68dd7ac3`).
- Linux builds: completely unchanged (100% inside `#ifdef _WIN32`).
