# Host-allocation census: every RAM-resident object involved in H2D / D2H

**Date:** 2026-12-31. **Tree:** fork `rdna-boosts` @ `3fbdec9e1` (`~/llama.cpp`). Line numbers are from
that tip; symbols are the durable reference.

## 0. What is counted, and what is not

A row is in this census if the host allocation is **either**:

* **H** — a source of a host→device copy (H2D), including a persistent master the GPU reads;
* **D** — a destination of a device→host copy (D2H);
* **S** — a staging / bounce buffer used for an H2D or D2H copy (the bytes reach the device or host
  through it, not from/to the caller's pointer directly);
* **M** — a device-mapped host region read/written in place by a GPU kernel (no copy engine, but the
  same "pinned host backing" shape and the same transfer/residency hazard);
* **C** — a tiny mapped host/device control page (host↔device flags/counters).

Not counted / deliberately outside the unified host-allocation scope:

* File-backed mappings of the GGUF (`llama_mmap`) or of a KV file (`llama-kv-cache` `kv_file`):
  they are not allocations we own, and **registering a file-backed `MAP_SHARED` range is a known
  hazard** (rocm-systems #14771: it is re-read from disk after `MADV_PAGEOUT`). `--load-mode
  mlock`/`mmap+mlock` on the model mapping is a pin policy, not an allocation, and stays as is.
* The CUDA/HIP runtime's own internal pageable staging, driver pools, hipBLASLt/rocBLAS workspace,
  and any caller-owned pointer (API arguments, `llama_batch`, `llama_state_get_data` caller buffer,
  server prompt-cache vectors). Those are either not ours to allocate or are copied from a pinned
  stage on the host side.
* Device memory (VRAM, VMM device mappings, the slab, the expert arena, device scratch).

Disposition codes used in the tables:

* **M** — migrate to the unified host-allocation scope.
* **M(+grow)** — migrate to the unified scope's growable reservation variant.
* **X** — excluded/documented (not migrated; reason given).
* **P** — policy only (no allocation of its own; the copy path must use the unified scope/staging
  for the caller's memory).

---

## 1. CUDA host buffer types, model and loader

| # | Site / symbol (file:line) | Role | Current shape | Used by | Disposition |
|---|---|---|---|---|---|
| 1.1 | `ggml_cuda_host_malloc` / `ggml_backend_cuda_host_buffer_type_alloc_buffer` — `ggml-cuda.cu:261`, `:270`, `:10517` (free `cudaFreeHost` `:10510`) | H, D, S | `cudaMallocHost` (driver pinned pool, one-shot, no mlock, expensive alloc/free) | `ROCm_Host` buffer type: model host tensors, loader async-upload ring, `moe_cache_reader` slots, `llama_context::buf_output`, `state_stage_dev`, `buf_layer_inp` | **M** (core: make `ROCm_Host`'s backing the unified scope; preserve `is_host`, per-device buft, margin, failure fallback to CPU + loud WARN, `GGML_CUDA_NO_PINNED`, Win32 comm flush) |
| 1.2 | Loader async-upload ring — `src/llama-model-loader.cpp:2547-2668` via `ggml_backend_dev_host_buffer_type` (`host_buft`) | S, H | 4 × `buffer_size` (`LLAMA_LOAD_STAGE_MB`, default 4 MiB = 16 MiB total) from `ROCm_Host` = `cudaMallocHost` | `set_tensor_async` chunk upload in `-lm none`/`dio` | **M** (covered by 1.1; U1 must keep the async upload with our registered ring; do not silently drop the ring) |
| 1.3 | Loader per-tensor staging `read_buf` — `src/llama-model-loader.cpp:2698`, `:2888-2910` via `ggml_backend_cpu_buffer_type` | S, H | pageable `ggml_aligned_malloc` (`ggml-backend.cpp:7087`), resized per tensor | non-mmap sync staging, then `ggml_backend_tensor_set` (which currently bounces via pin chunk) | **M** (unified locked+device-accessible; this is the S3.9 lever's real target) |
| 1.4 | Loader `anon_stage` — `src/llama-model-loader.cpp:42-86`, `:2888-2905` (`LLAMA_LOAD_ANON_MLOCK` arm) | S, H | `mmap`+`MADV_HUGEPAGE`+`mlock` (no `hipHostRegister`) | experimental non-mmap staging | **M** (absorb into unified scope with registration; retire/replace the experiment env; keep one kill switch) |
| 1.5 | `ggml_backend_cuda_host_map_buffer_type_alloc_buffer` (`ROCm_HostMap`) — `ggml-cuda.cu:11197-11213` | H (when a host expert master cannot be mapped) | pageable `ggml_aligned_malloc` | `--host-experts pool` / `--load-mode none`; usually bypassed by the file mapping (`ggml_backend_host_buffer_from_ptr`) | **X** (retain pageable; the pool/bounce/stage tier is the pinned side, and the master is designed to be reclaimable page cache) |
| 1.6 | `llama_lazy_reader::arena` — `src/llama-lazy-reader.cpp:522`, `:550-590`, `:960`, `:1343` | CPU-only row cache: workers write rows into it, `gather()` reads it on the CPU and dequantizes into the caller's `dst`; **the device never reads or maps this buffer** (no registration needed). The H2D source in that path is 1.10. | `std::vector<uint8_t>` (heap, pageable) + best-effort `mlock` | `--lazy-mode` PLE row manager (block 0012/0015) | **M (LOCKED+THP only — no device registration)** (U5: owned, page-aligned, THP, `mlock`; keep index/scratch pageable and preserve bounded/unbounded behaviour) |
| 1.7 | `llama_lazy_reader` I/O scratch `worker_bufs`, `raw`, `bounce` — `src/llama-lazy-reader.cpp:598`, `:716`, `:1413-1414` | I/O scratch (not a DMA endpoint by itself) | pageable `alloc_aligned` | pread/O_DIRECT scratch | **X** or optional unified scratch (not a DMA endpoint; leave pageable) |
| 1.8 | `llama_mmap` model mapping — `src/llama-mmap.cpp:725`, mlock `:965` | H (mapped weights) | file-backed `mmap`, optional `mlock` | `-lm mmap`/`mmap+mlock` | **X** (not owned; do **not** `hipHostRegister` file-backed ranges — #14771) |
| 1.9 | `kv_file` mapping — `src/llama-kv-cache.cpp:385` | H/D (CPU-side KV file buffer) | file-backed `MAP_SHARED` `mmap` | `--kv-offload-dir` | **X** (file-backed; same hazard) |
| 1.10 | `llm_graph_input_ple::emb_scratch` — `src/models/qwen4exp.cpp:4332`, `:4394-4401` (and host-table !direct path `:4501-4556`) | H (DMA source for `ggml_backend_tensor_set(emb, emb_scratch...)`); **the device copy engine reads it directly**, unlike 1.6 | `std::vector<float>` (heap, pageable), reused per graph-input object and resized per ubatch | Qwen4exp PLE managed (`--lazy-mode`) and host-table gather path | **M (DEVICE scope)** — a repeated H2D source on PLE models; unified DEVICE scope removes the `set_tensor` pageable bounce. (It is separate from the lazy-reader arena 1.6.) |

## 2. CUDA runtime staging, bounce and copy rings (`ggml-cuda.cu` + context)

| # | Site / symbol (file:line) | Role | Current shape | Size / lifetime | Disposition |
|---|---|---|---|---|---|
| 2.1 | `ggml_cuda_pin_chunk` — `ggml-cuda.cu:3003-3024` | S (H2D pageable set_tensor, D2H get_tensor, `rows_to_host` staged) | `cudaMallocHost` | 64 MiB/device, process lifetime | **M** |
| 2.2 | `ggml_cuda_stage_pin` — `ggml-cuda.cu:3150-3181` | S, H (load-path 2-D staging, grow-only) | `cudaMallocHost` | ≤ 64 MiB/device, retained | **M** |
| 2.3 | one-shot staging in `ggml_backend_cuda_buffer_set_tensor_2d` — `ggml-cuda.cu:3213` | S, H | `cudaMallocHost` | per call above cap; freed | **M** |
| 2.4 | `ggml_backend_cuda_buffer_context::staged_host_buf` — `ggml-cuda.cu:2397` (free `:2468`) | S, H (large tensor upload, 2 streams) | `ggml_cuda_host_malloc` (`cudaMallocHost`) | 2 × 1 MiB/context; freed with context | **M** |
| 2.5 | `ggml_cuda_async_input_dev::ring` — `ggml-cuda.cu:2709-2720` | S, H (graph-input snapshot at issue) | `cudaMallocHost` | 16 MiB/device (`GGML_CUDA_ASYNC_INPUT_RING`) | **M**; must preserve snapshot-at-issue ordering contract (§8.3 of README, U7) |
| 2.6 | `splice_pin_ring` — `ggml-cuda.cu:11899-11925` | S, H (tensor-split splice gather + 1-D H2D) | `hipHostMalloc(Default)` | 8 slots/context, grow per slot; freed with context | **M** |
| 2.7 | `ggml_cuda_peer_stage::buf` — `ggml-cuda.cu:12105-12116` (free `:12042`) | S, H+D (cross-device copy when peer access refused) | HIP: `cudaHostAlloc(Portable)`; CUDA: `cudaMallocHost` | ≤ 32 MiB per device pair | **M** |
| 2.8 | `h2d_pin[H2D_STAGE_SLOTS]` — `ggml-cuda/common-context.cuh:1640-1675` (free `:1625`) | S, H (host-expert split gather + copy stream) | `cudaMallocHost` | per slot, grow-only, per context | **M** |
| 2.9 | `ggml_backend_cuda_buffer_set_tensor` / `_get_tensor` — `ggml-cuda.cu:3072-3150` | S, H/D bounce for pageable callers (uses 2.1) | no own allocation; `pin_chunk` or direct | — | **P** (route through unified allocator; ensure pageable never reaches bare DMA) |
| 2.10 | `ggml_cuda_rows_to_host` tight branch — `ggml-cuda.cu:6487-6519` | D direct into caller `data` (tight block) | no allocation — direct `cudaMemcpyAsync(DeviceToHost)` into caller pointer | — | **P** (U7 gap: add destination-shape/bounce policy for pageable destinations; non-tight branch already stages via 2.1 + device stage) |
| 2.11 | `ggml_cuda_rows_to_host` / `kv_region_rows_to_host` staged branch — `ggml-cuda.cu:6519-6560`, `:6568-6648` | S, H/D | uses 2.1 + device stage (non-host) | — | **P** (inherits 2.1) |
| 2.12 | `ggml_backend_cuda_get_tensor_async` — `ggml-cuda.cu:11771-11811` | D direct into caller `data`, **no bounce / no residency rule** | no allocation | — | **P** (U7 gap; this is the one site whose default destination is pageable) |
| 2.13 | `ggml_backend_cuda_set_tensor_async` — `ggml-cuda.cu:11688-11770` | H; ring snapshot for small compute inputs, else direct pageable H2D | no own allocation | — | **P** (U7/consistency: route non-ring pageable sources through unified bounce/ring; keep moe pool `moe_cache_upload_pageable` hook) |
| 2.14 | `ggml_backend_cuda_set_tensor_2d_async` / `get_tensor_2d_async` — `ggml-cuda.cu:11814-12000` | H/D; splice ring or direct / `rows_to_host` | uses 2.6; `get_tensor_2d_async` → `rows_to_host` | — | **P** (covered by 2.6/2.10/2.11) |
| 2.15 | `ggml_backend_tensor_copy` fallback — `ggml-backend.cpp:1281-1284` | S, H+D (cross-backend copy with no `cpy_tensor`) | `malloc(nbytes)` pageable, D2H then H2D | per call | **M** (use unified scratch/bounce via the destination/source backend, or at least a unified pinned temporary) |
| 2.16 | `ggml_backend_cpu_buffer_type` — `ggml-backend.cpp:7086-7092` | H/D endpoints when a CPU split/KV/host input participates in a copy | `ggml_aligned_malloc` (pageable) | arbitrary | **X** globally; **P** at copy boundaries (do not pin all CPU compute buffers; make copies go through unified staging/bounce) |
| 2.17 | Pageable caller-side D2H vectors (e.g. `llama-context.cpp` `embd_seq_out`, `mtp_greedy_fallback_buf`, `temp_buffer`; `llama-kv-park.cpp` `buf_src`/`buf_dst`; `llama-model.cpp` small vectors; `llama-moe-cache.cpp` metadata vectors; `ggml-backend.cpp` `ids`) | D (small/one-off) | `std::vector` pageable | per call/per object | **P** (not individually migrated; U7 bounce/staging makes them safe; only promote a vector to unified scope if a measured hot path needs it — e.g. `embd_seq_out` if embeddings D2H rate matters) |

## 3. KV region, stage mirror and pool mirror (blocks 0014/0015)

| # | Site / symbol (file:line) | Role | Current shape | Disposition |
|---|---|---|---|---|
| 3.1 | KV region spill mapping — `ggml-cuda-vmm-region.cu:379-420` (`cuMemCreate(CU_MEM_LOCATION_TYPE_HOST)`, `vmm_map(..., host=true)`) | M (in-place kernel read) + H/D through device scratch during kind flips | VMM host-location mapping, **not CPU addressable** | **X** (documented: not CPU addressable; measured 30.6/31.2 GB/s under compute vs 55.8/56.5 for pinned; transport is served by 3.3) |
| 3.2 | `vmm_ensure_stage` host stage — `ggml-cuda-vmm-region.cu:705-718`; `probe_host` — `:870-880` | S, H/D (kind-flip save/restore staging); `probe_host` is diagnostic fingerprint only | `cudaMallocHost` | **M** (stage: unified scratch; `probe_host`: diagnostic-only, migrate for census consistency or leave behind diagnostic) |
| 3.3 | KV stage mirror — `ggml-cuda.cu:4271-4460` (grow/seg alloc `:4380-4460`; A/B arm `cudaMallocHost` `:4394`,`:4413`; free `:4347-4360`; pin `:4437-4445`) | S, H (transport source for staged-window fills) | `mmap`+`MADV_HUGEPAGE`+`mlock`+`cudaHostRegister(Portable|Mapped)` **already the proposed shape**; `LLAMA_KV_STAGE_HOSTALLOC=1` arm = `cudaMallocHost`; `LLAMA_KV_STAGE_MLOCK=0` arm | **M(+grow)** (migrate both the default and the A/B arm to the unified allocator; keep the A/B switch as diagnostic; preserve grow-replace/alias invalidation semantics) |
| 3.4 | KV pool mirror backing — `ggml-cuda.cu:10630-11060` (Linux reserve/grow `:10750-10775`; Windows `:10898-10908`; unit pin `cudaHostRegister(p,len,0)` `:10766`) | H, D, M (CPU-addressable authoritative mirror; host writes, GPU reads, state I/O) | Linux: `PROT_NONE` `mmap` reservation + per-unit anonymous `mmap` + `cudaHostRegister` (**no THP, no mlock**); Windows: full `cudaMallocHost` | **M(+grow)** (unified growable scope with THP+mlock per unit; keep lazy per-unit growth, `LLAMA_KV_POOL_MIRROR_UNIT_MIB`, `ggml_cuda_kv_spill_allow` ceiling, CPU-addressability, one-pointer UVA requirement, Windows full arm) |
| 3.5 | `ggml_cuda_kv_region_spill_read_gbps` probe — `ggml-cuda.cu:4001` | M calibration one-off (in-place read rate) | `cudaHostAlloc(Portable|Mapped)` | **M** or diagnostic-only (transient, freed inside the call; migrate to unified scratch if the census check (U6) forbids raw allocs) |

## 4. MoE host-expert cache / pool (blocks 0009/0015 and friends)

| # | Site / symbol (file:line) | Role | Current shape | Disposition |
|---|---|---|---|---|
| 4.1 | Host pool backing `pool_mmap_thp_alloc` — `moe-expert-cache.cu:4376-4404`; `pool_mmap_thp_pin` — `:4408-4435`; release — `:4437-4450` | H, M (in-place cold read + fill source for device copies) | `mmap`+`MADV_HUGEPAGE`, **not mlocked**, `cudaHostRegister(Portable|Mapped)` **after** the fill; aligned shift (`base_alloc`/`base`, `POOL_PLACE_ALIGN`), alias at shift | **M(+grow / pin-after-fill)** (unified scope must support allocate, fill, then lock+register, and the congruent `base` offset + alias; adds mlock which is currently missing) |
| 4.2 | Host pool A/B arms — `moe-expert-cache.cu:4999-5007` (`cudaHostAlloc(Portable|Mapped)`, `cudaMallocHost`, `cudaHostAllocMapped`) | H, M | driver pool arms selected by `MOE_HOST_POOL_ALLOC` | **M** through unified allocator policy (keep the A/B diagnostic arms) |
| 4.3 | Per-table bounce ring — `moe-expert-cache.cu:7131-7132` (free `cudaFreeHost` near `:6830`/teardown) | S, H (pageable master → pinned bounce → H2D) | `cudaHostAlloc(Portable|Mapped)` | **M** |
| 4.4 | Shared per-device bounce ring — `moe-expert-cache.cu:6821` (free `:6812`) | S, H | `cudaHostAlloc(Portable|Mapped)` | **M** |
| 4.5 | Split-cold host buffers — `moe-expert-cache.cu:7916` | H, M (cold source for partial tables) | `cudaHostAlloc(Portable|Mapped)` | **M** |
| 4.6 | Startup identity-fill staging ring — `moe-expert-cache.cu:11443` (`cudaHostAlloc`, `alloc_flags`) | S, H (startup fill from disk → H2D) | `cudaHostAlloc(Portable)`/`Default`, temporary | **M** |
| 4.7 | Coalesced prefill span ring — `moe-expert-cache.cu:17403` | S, H (direct I/O read into pinned span → device copy) | `cudaHostAlloc(Portable|Mapped)` | **M** |
| 4.8 | `gather_read_pin` — `moe-expert-cache.cu:13659` | D (8-byte device counter mirror, event-polled) | `cudaMallocHost` | **M** (unified small/mapped scratch) |
| 4.9 | `devremap_alloc_locked`: `dr_map_host`, `dr_lag_host` — `moe-expert-cache.cu:22885-22886` | H (map host source), D/C (lag host mirror, device-mapped flag) | `cudaHostAlloc(Portable)` and `cudaHostAlloc(Portable|Mapped)` | **M** (unified small mapped scope; preserve `dr_lag_dev` alias and event ordering) |
| 4.10 | `prs_host` / `gprs_host` metadata vectors — `moe-expert-cache.cu:16980`, `:19078`, `:19097` (and `t.prs_host` uses) | H (pageable small metadata copied via `cudaMemcpyAsync`) | `std::vector<int32_t>` | **P** (small metadata; keep pageable or route through unified staging; not worth a pinned allocation per table) |
| 4.11 | `moe_cache_reader` staging slots — `src/llama-moe-cache.cpp:638-660` via `ggml_backend_dev_host_buffer_type` | S, H (direct I/O pread → `set_tensor_async`) | `ROCm_Host` buffer type (currently `cudaMallocHost`) | **M** (covered by 1.1 if the buft migrates; or allocate directly from unified scope) |
| 4.12 | `moe_cache_pins::pin` — `src/llama-moe-cache.cpp:909-1005` → `ggml_backend_register_host_buffer` — `ggml-cuda.cu:15402-15415` (`cudaHostRegister(Portable|ReadOnly)`) | H/M registration of **file-backed mmap weights** under `-lm auto` | registration only, no allocation; file-backed mapping. Only active when `ggml_cuda_register_host_enabled()` is true (`GGML_CUDA_REGISTER_HOST`; default **0** on Linux/HIP and Windows HIP, default 1 on Windows non-HIP CUDA — `ggml-cuda.cu:282-290`) | **X as an allocation** (not owned; outside the unified scope) — **but MUST be resolved in this campaign** per maintainer decision 2026-12-31: this is a file-backed registration, exactly the shape #14771 says is not a pin and can be re-read after `MADV_PAGEOUT`. Plan Batch 4b removes/replaces the registration (e.g. `mlock` via the unified LOCKED scope on the mapped range with the existing budget, or drops the `-lm auto` pin path) and records the resolution. |

## 5. Allreduce, GTT store, small mapped pages and diagnostics

| # | Site / symbol (file:line) | Role | Current shape | Disposition |
|---|---|---|---|---|
| 5.1 | `ggml_cuda_ar_host_mapping::alloc` — `allreduce.cu:281-282` (CUDA path) and `allreduce-hip.cu:574-575` (HIP path) | H, D, S (allreduce staging `host_buf[]`/`host_large[]`, mapped `arrival` ring) | `cudaHostAlloc(Portable|Mapped)` / `hipHostMalloc(Portable|Mapped)` + `GetDevicePointer` | **M** (both TUs consistently; unified mapped/device-accessible scope; multi-GPU validation owed) |
| 5.2 | `moe_cpu_pool` doorbell page — `moe-cpu-pool.cu:842-843` | C (host↔device polled doorbell, <64 KiB) | `cudaHostAlloc(Mapped|Portable)` | **M** (unified mapped small scope) |
| 5.3 | `indexer_topk_reg_census::alloc` — `indexer-topk.cu:629-630` | C (diagnostic host-readable device verdict) | `cudaHostAlloc(Portable|Mapped)` | **M** (or diagnostic-only; unified small scope) |
| 5.4 | MTP greedy host slot — `mtp-greedy.cu:230-232` | C, D (device writes greedy result, host polls) | `cudaHostAlloc(Portable|Mapped)` | **M** (unified small mapped scope; preserve `host_dev` alias) |
| 5.5 | H2D link calibration probe — `ggml-cuda-moe-cache-hooks.cu:258` (`malloc(512 MiB)`) | S, H (one-off load-time calibration) | pageable `malloc` | **M** (transient unified scratch; cheapest way to satisfy U6) |
| 5.6 | H2D fill-rate probe — `ggml-cuda-moe-cache-hooks.cu:352` (`hipHostMalloc(piece)`) | S, H (one-off load-time calibration, default 2 MiB) | `hipHostMalloc(Default)` | **M** (transient unified scratch) |
| 5.7 | GTT expert store — `gtt-expert-store.cu:245-312` (`mmap(MAP_NORESERVE)` + THP + `cudaHostRegister(Mapped|ReadOnly)` fallback writable + `mlock`) | H, M (APU resident expert tier; **not reached on discrete**) | already the target shape, but one-address assertion, ReadOnly registration, `MAP_NORESERVE`, deferred policy | **M(+grow)** (unified growable/readonly-capable scope; validation owed on gfx1151 via `gate-uma-experts.sh`) |
| 5.8 | `batch-copy.cu:60` `cudaHostRegister(host, size, Mapped|Portable)` | H/D helper for kernel batch copy | registers caller host pointer; compiled only when `!GGML_USE_HIP && !GGML_USE_MUSA` | **X** for AMD (not compiled); keep cross-backend consistency if the helper interface changes |
| 5.9 | `ggml_backend_cuda_register_host_buffer` / `_unregister` — `ggml-cuda.cu:15402-15430` | generic register hook (used by 4.12) | `cudaHostRegister` of caller/file range | **X** (not an allocation; do not fold into unified scope) |

---

## 6. Summary — what actually needs converting

The allocation *primitives* that produce all the rows marked **M** are only **six shapes**, currently
drifting under four names:

1. **Driver pinned pool** — `cudaMallocHost` / `cudaHostAlloc(Portable|Mapped)` /
   `hipHostMalloc`: rows 1.1–1.2, 1.10 (currently pageable vector; target), 2.1–2.8, 4.2–4.9,
   5.1–5.6 (the largest count).
2. **Pageable aligned malloc / heap** — 1.3, 1.10, 2.15 (and the CPU-buft domain 2.16 which stays
   pageable).
3. **Anonymous mmap + THP, unlocked or locked-without-register** — 1.6 (CPU-only, **LOCKED** scope
   only), 1.4, 3.3, 3.4, 4.1, 5.7.
4. **Anonymous mmap + THP + mlock + register** — 3.3 (already the reference shape); 5.7 (APU);
   the target for every **DEVICE** scope (adds registration to 1.4/3.4/4.1).
5. **Growable `mmap` reservation + per-unit map/register** — 3.3 (stage mirror grows per segment),
   3.4 (pool mirror grows per unit), 5.7 (bump allocator over one region; can use a single
   reservation).
6. **VMM `cuMemCreate(HOST)`** — 3.1 only: **stays excluded**.

Everything marked **M** can therefore be expressed as one allocator with two backing scopes
(`DEVICE` = locked+registered+alias for anything a device reads or DMA-copies, and `LOCKED` =
locked+THP only for CPU-only hot buffers such as 1.6), the modifiers (`growable`, `pin_after_fill`
/ `readonly`), plus a pageable fallback for Windows and for the `X` rows. The copy-path rows marked
**P** need the allocator exposed as a *policy predicate* ("is this pointer in the unified
device-accessible scope?") so `get_tensor_async`/`rows_to_host`/`set_tensor_async`/`tensor_copy`
can choose bounce vs direct without guessing from `cudaPointerGetAttributes`.

### 6.1 Excluded / not migrated, with the reason where the code can carry it

* **VMM host spill (`cuMemCreate(HOST)`)** — not CPU addressable and 2x slower under compute.
* **File-backed mappings** (`llama_mmap`, `kv_file`, `moe_cache_pins` registration) — #14771; not
  owned allocations. `moe_cache_pins` (4.12) is not migrated as an allocation but **must be
  resolved** in this campaign (maintainer decision 2026-12-31; plan Batch 4b).
* **`ROCm_HostMap` pageable master** — reclaimable by design; pinned pool/bounce sits in front.
* **Generic CPU backend buffers** — ordinary CPU memory; copy paths bounce. Making all of them
  pinned would cost mlock and GPU aperture for no measured win.
* **Caller-owned buffers / server prompt cache / llama state caller pointer** — host-side copies
  out of the pinned state stage, not direct DMA endpoints.
* **Non-AMD backends** — keep the allocator interface consistent; only AMD paths are validated.
