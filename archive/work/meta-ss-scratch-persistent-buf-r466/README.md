# Fix `-sm tensor` Split-State Pre-Warm `monotonic_buffer_resource` Thrash & Cache Pruning (`v18-8e821c729-r466`)

## Summary

Fixes a **2.4x–3.4x short-prompt prefill slowdown** on Windows (and unnecessary upstream heap churn on Linux) under `-sm tensor` in `ggml/src/ggml-backend-meta.cpp` (`ggml_backend_meta_get_split_state`, block `0000`).

Single-file patch (`ggml/src/ggml-backend-meta.cpp`, 3 minimal hunks, zero offset against `v18-8e821c729-r466`, preserves `GGML_META_SS_SCRATCH=0` A/B kill-switch and `GGML_META_SS_VERIFY=1` debug check):

1. **Back `monotonic_buffer_resource` with a persistent `thread_local` 1 MiB buffer + per-walk stack `ss_res`**: fixes a `VirtualFree(1 MiB)` / `VirtualAlloc(1 MiB)` + zero-page-fault storm on every pre-warm walk (~4,142 walks = ~4.1 GiB per unseen prompt length on `Qwen4-35B-A3B`, ~29,896 walks = ~30 GiB on cold start).
2. **Skip `ss_warm` on steady-state cache hits (`it != cache->end() && !verify_hit`)**: `ss_warm` previously checked `!ss_cached(tensor)` (which hardcodes `assume_sync = true`) even when `ss_resolve()` already hit `(tensor, false)`.
3. **Check `t`'s own meta buffer in `ss_cached(t)` + `ss_has_uncached_src()` fast-out**: `ss_cached(t)` previously checked only the root tensor's `buf_ctx`, causing 99.95% (`801,475 / 801,840`) cross-buffer false negatives on weight/KV sources; checking `t->buffer`'s own meta context (and pruning non-meta sources) plus skipping `wstack`/`wseen` construction when all `tensor->src[i]` are already cached avoids empty pre-warm walks during topological `init_tensor`.

---

## 1. Root Cause Analysis

### Primary bug: `std::pmr::monotonic_buffer_resource{1u << 20}` + `release()`

In `ggml_backend_meta_get_split_state()` (`ggml/src/ggml-backend-meta.cpp:2331-2341`, introduced in r100):

```cpp
struct ss_warm_scratch {
    std::pmr::monotonic_buffer_resource res{1u << 20};
};
...
if (ss_scratch_on) {
    ss_scratch.res.release();
    ss_mr = &ss_scratch.res;
}
```

Two C++17 / MSVC STL traps combine here:

1. **Single-argument `monotonic_buffer_resource(size_t initial_size)` owns NO initial buffer** — it only sets `_Next_buffer_size = 1 MiB` and allocates from upstream (`new_delete_resource()`). Calling `release()` returns **every** upstream chunk via `operator delete`.
   - On **Windows MSVC CRT**, allocations `> 512 KiB` bypass the LFH user-mode heap cache and go directly to the kernel (`VirtualFree(1 MiB)` + `VirtualAlloc(1 MiB)` + 256 zero-page faults, ~40–60 us per walk under memory pressure / rapid bursts / 1M context).
   - On **Linux glibc**, allocations `>= M_MMAP_THRESHOLD` initially hit `munmap`/`mmap` until the dynamic threshold adapts, and still take the arena lock to split/coalesce a 1 MiB chunk per walk.
2. **MSVC STL's `monotonic_buffer_resource::release()` does NOT reset `_Current_buffer` to an initial buffer even if one is passed to the constructor** (verified directly in MSVC `14.42.34433/include/memory_resource`):
   ```cpp
   void release() noexcept {
       if (_Chunks._Empty()) {
           // nothing to release; potentially continues to use an initial block provided at construction
           return;
       }
       _Current_buffer  = nullptr;
       _Space_available = 0;
       ...
   ```
   With a persistent `monotonic_buffer_resource{buf.get(), 1u << 20}`, MSVC `release()` is a no-op until the 1 MiB buffer fills up (~60 walks), spills to upstream, and then sets `_Current_buffer = nullptr` forever — silently regressing right back to `VirtualFree`/`VirtualAlloc`!

**Portable fix across MSVC STL, libstdc++, and libc++:** keep the `1 MiB` backing buffer in `static thread_local std::unique_ptr<std::byte[]> ss_scratch_buf` (allocated once per thread) and construct a local stack `std::pmr::monotonic_buffer_resource ss_res{ss_scratch_buf.get(), ss_scratch_bytes}` per walk. Constructor = 3 pointer/size stores (~1 ns); destructor checks `_Chunks._Empty()` and returns immediately (~0.5 ns) when the walk fits in 1 MiB, or frees only the upstream spill chunk if a walk ever exceeds 1 MiB.

### Forensic evidence (microsecond differential profiling on `r466`)

`Qwen4-35B-A3B-Heretic Q4_K_M`, `-sm tensor`, `-c 131072 -cram 0`, 10 prompts each:
- `GGML_CUDA_GCDBG=1` confirmed GPU `CUDAGC host_total` had **0 ms delta** (`3124.9 ms` vs `3067.8 ms`).
- Instrumenting `ggml_backend_meta_get_split_state`:
  - `10x SAME (n=53)`: `total_pp = 1371.0 ms` | `ss_total = 1108.5 ms`, `ss_warm = 904.5 ms` (`warm_walks = 29,896`, `warm_nodes = 801,840`, `warm_cross_buf = 801,475` = **99.95%**).
  - `10x DISTINCT (n=49..58)`: `total_pp = 3167.2 ms` (`+1796.2 ms`) | `ss_total = 2875.4 ms` (`+1766.9 ms` = **98.4% of delta**), `ss_warm = 2588.2 ms` (`+1683.7 ms` = **93.7% of delta**; `+41,427` walks for only `+13,824` pushed nodes = **40.6 us per mostly-empty walk**).

### Secondary issues fixed in the same patch

- **Skip `ss_warm` on `(tensor, false)` cache hits**: `ss_resolve()` resolves `key = (tensor, assume_sync)` into `it`, but `if (ss_warm.owner && !ss_cached(tensor))` checked `(tensor, true)` without checking `it == cache->end() || verify_hit`. Any tensor cached only under `(tensor, false)` triggered `ss_warm` on every cache hit even though `calculate_split_state()` never ran.
- **Cross-buffer `ss_cached(t)` + `ss_has_uncached_src()` fast-out**: Checking `t`'s own meta buffer context (resolving `ggml_backend_meta_view_chain_buffer(t)` when `t->buffer == nullptr`, and pruning non-meta sources since `get_split_state` returns immediately without recursing on them) eliminates the 99.95% cross-buffer false negatives on weight/KV sources. Checking `ss_has_uncached_src()` before creating `wstack`/`wseen` skips container setup completely when topological `init_tensor` has already cached every source.

---

## 2. Controlled Ablation Benchmarks & Verification

**Test environment**: Windows 11, 2x AMD Radeon AI PRO R9700 (`gfx1201`), Intel Core Ultra 7 270K Plus, ROCm `10.0.3688.0`, base `v18-8e821c729-r466`, `GGML_CUDA_AR_COPY_THRESHOLD=1073741824`.

All arms run the exact same `llama-server.exe` binary with only `ggml-base.dll` swapped:
- **`r466 default`**: unmodified `v18-8e821c729-r466` (`GGML_META_SS_SCRATCH=1`)
- **`r466 SCRATCH=0`**: unmodified `v18-8e821c729-r466` with `GGML_META_SS_SCRATCH=0`
- **`v1 (buf only)`**: persistent `thread_local` 1 MiB buffer + stack `ss_res` only
- **`v2 (full patch)`**: `v1` + skip `ss_warm` on cache hit + cross-buffer `ss_cached` + `ss_has_uncached_src()`
- **`v2 + SCRATCH=0`**: confirms `GGML_META_SS_SCRATCH=0` kill-switch still works cleanly

### A. `Qwen4-35B-A3B-Heretic Q4_K_M` — 128K Q8 KV, `-sm tensor -cram 0`, 14 unseen lengths (`n=50..64`, `max_tokens=1`, crosses 8-slot LRU)

| Arm | `k=0` cold (50 tok) | `k=1..13` avg (51..64 tok) | `k=8..13` post-LRU avg | Speedup vs `r466` |
| --- | ---: | ---: | ---: | ---: |
| `r466 default` | 1637.1 ms (30.5 t/s) | **320.1 ms** (~180 t/s) | 314.0 ms | 1.00x |
| `r466 SCRATCH=0` | 1373.6 ms (36.4 t/s) | **123.0 ms** (~469 t/s) | 121.8 ms | 2.60x |
| `v1 (buf only)` | 1375.0 ms (36.4 t/s) | **119.0 ms** (~485 t/s) | 118.5 ms | 2.69x |
| **`v2 (full patch)`** | **1320.8 ms (37.9 t/s)** | **117.9 ms** (~489 t/s) | **119.5 ms** | **2.72x** |
| `v2 + SCRATCH=0` | 1352.2 ms (37.0 t/s) | 119.5 ms (~483 t/s) | 119.1 ms | 2.68x |

### B. `Qwen4-35B-A3B-Heretic Q4_K_M` — 1M Context (`-c 1048576`), Q8 KV, `-sm tensor -cram 2048` (`max_tokens=32`)

| Arm | Cold 1st (62 tok) | Cold `tg` | `zh57` (59 tok) | `zh56` (58 tok) | `zh58` (53 tok) | 6x rapid unseen (`1t`) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `r466 default` | 1648.0 ms (37.6 t/s) | 70.9 t/s | 394.9 ms (149.4 t/s) | 346.8 ms (167.2 t/s) | 338.8 ms (156.4 t/s) | 306.8 ms (167.9 t/s) |
| `r466 SCRATCH=0` | 1410.8 ms (43.9 t/s) | 106.7 t/s | 163.3 ms (361.3 t/s) | 142.7 ms (406.5 t/s) | 144.7 ms (366.4 t/s) | 150.3 ms (342.6 t/s) |
| **`v2 (full patch)`** | **1299.7 ms (47.7 t/s)** | **109.7 t/s** | **145.1 ms (406.6 t/s)** | **145.7 ms (398.0 t/s)** | **141.9 ms (373.6 t/s)** | **142.0 ms (362.7 t/s)** |

- All 4 greedy outputs (`temp=0, seed=42`): **100% byte-identical SHA256** (`6c2fe163110b`, `6a84c9af5b95`, `c5613c819806`, `bf9d4502350a`).

### C. `Qwen3.8-27B Q4_K_M + MTP` (`--spec-type draft-mtp --spec-draft-ngl all`) — 128K Q8 KV, `-sm tensor -cram 2048`

| Arm | Cold 1st (51 tok) | Cold `tg` | `zh58` (42 tok) | 6x rapid unseen (`1t`) | `long 16k` (15,226 tok) |
| --- | ---: | ---: | ---: | ---: | ---: |
| `r466 default` | 622.6 ms (81.9 t/s) | 74.7 t/s | 195.7 ms (214.6 t/s) | 179.1 ms (220.6 t/s) | 10736.7 ms (1418.1 t/s) / `tg` 93.7 |
| `r466 SCRATCH=0` | 549.9 ms (92.7 t/s) | 77.4 t/s | 173.0 ms (242.8 t/s) | 153.9 ms (256.7 t/s) | 10587.7 ms (1438.1 t/s) / `tg` 100.9 |
| `v1 (buf only)` | 508.3 ms (100.3 t/s) | 80.1 t/s | 166.8 ms (251.8 t/s) | 156.2 ms (252.8 t/s) | 10730.4 ms (1419.0 t/s) / `tg` 99.2 |
| **`v2 (full patch)`** | **414.2 ms (123.1 t/s)** | **87.1 t/s** | **149.0 ms (281.8 t/s)** | **153.2 ms (257.8 t/s)** | **10478.0 ms (1453.1 t/s)** / `tg` 100.5 |

- All 6 greedy outputs (including 15,226-token long prompt): **100% byte-identical SHA256** (`02613104e75e`, `bcd5dec373c1`, `7b2de53ef6f5`, `dcd0e90c6ba3`, `3d9f88a4da8f`).

### D. Correctness & Neutrality Checks

- **`GGML_META_SS_VERIFY=1` stress test** on `v2 (full patch)`: 20 consecutive requests on `Qwen4-35B-A3B-Heretic` + 20 consecutive requests on `Qwen3.8-27B + MTP` (crossing the 8-slot `split_state_cache` LRU eviction boundary and re-hitting evicted lengths): **0 aborts, 0 stale entries, 0 AR warnings**, byte-identical greedy SHA256 across all prompts.
- **`-sm layer` neutrality**: `Qwen4-35B-A3B-Heretic` `-sm layer` (`r466` vs `v2`): cold `48.4` vs `48.3 t/s`, decode `105.6` vs `106.3 t/s`, identical SHA256 (`e854fbc6d0fb`, `648bc6dbbc46`).
- **Long prompt (`15,237` tok) on 35B-H**: `r466` `1858.4 t/s` (`sha=e56390d545ef`) vs `v2` `1866.5 t/s` (`sha=e56390d545ef`), **0 AR warnings**.
- **Patch apply check**: `git apply --check -v` against clean `v18-8e821c729-r466` `ggml/src/ggml-backend-meta.cpp` exits `0` with zero offset.
