# Implementation plan — unified host allocation scope

**Status:** **IMPLEMENTED AND LANDED (r712 provisional single-GPU; integrated and released in r715, 2026-12-31)** — approved plan executed, folded into existing
blocks by last-touch ownership (no new block; no `TODO` filed).  See
[`RESULTS-implementation.md`](RESULTS-implementation.md) for the single-GPU measurements, gates and owed validations (final multi-GPU validation in `WORKLOG.md` 261231.020 / `INVARIANTS.md` r715).

Supporting records in this campaign:

* `RESULTS-u0-verification.md` — why the proposed backing is the right target (bandwidth, latency,
  allocation cost, concurrency; with the measured exceptions).
* `CENSUS.md` — every RAM-resident object involved in H2D/D2H, with its current shape and
  disposition.

---

## 1. The allocation scope type

The tree has no symbol named "allocation scope" today: the campaign README §2 item 1 describes it
as *one allocator API for host-side memory* with the properties `owned`, `device-accessible`,
`locked`, `page-aligned`, `growable`. This plan gives that a concrete type and puts every allocator
site from `CENSUS.md` on it. Proposed names are placeholders for review.

### 1.1 Proposed API (sketch)

New narrow header (e.g. `ggml/src/ggml-host-alloc.h`) + backend-agnostic core
(`ggml/src/ggml-host-alloc.cpp`), with the CUDA/HIP device-registration hooks installed by the CUDA
backend at init. Do **not** grow `ggml.h`/`ggml-backend.h` unless an interface change is actually
required (`scripts/check-hub-header-churn.py`).

```c
typedef struct ggml_host_alloc * ggml_host_alloc_t;

typedef enum {
    GGML_HOST_ALLOC_SCOPE_PAGEABLE  = 0,  // malloc/aligned; NOT device-accessible (reference/fallback)
    GGML_HOST_ALLOC_SCOPE_LOCKED    = 1,  // owned + page-aligned + THP + mlock; NO registration/device access
                                          //   (CPU-only hot buffers, e.g. the lazy-reader row arena 1.6)
    GGML_HOST_ALLOC_SCOPE_DEVICE    = 2,  // LOCKED + HostRegister(Mapped|Portable) + device alias
    GGML_HOST_ALLOC_SCOPE_DEVICE_RO = 3,  // DEVICE with HostRegister(ReadOnly) where the backend supports it
    // GGML_HOST_ALLOC_SCOPE_VMM_HOST is documented and NOT implemented here (not CPU addressable;
    // the KV spill keeps cuMemCreate(HOST)).
} ggml_host_alloc_scope;

struct ggml_host_alloc_desc {
    ggml_host_alloc_scope scope;
    size_t size;            // requested bytes (rounded by the allocator; alignment honoured)
    size_t alignment;       // page / 2 MiB / POOL_PLACE_ALIGN as required
    bool   growable;        // reserve VA, map/lock/register units on demand (KV pool mirror)
    bool   defer_pin;       // allocate VA + pages now; lock+register after the caller's fill (host pool)
    bool   readonly;        // RO registration if supported, else writable fallback (GTT store)
    bool   noreserve;       // MAP_NORESERVE (GTT store)
    bool   portable;        // Portable | Mapped (default true for multi-device safety)
    bool   one_address;     // assert host ptr == device ptr; refuse otherwise (GTT store)
    const char * tag;       // census / log name
};

ggml_host_alloc_t ggml_host_alloc_new(const struct ggml_host_alloc_desc * desc);
void * ggml_host_alloc_host_ptr(ggml_host_alloc_t);
void * ggml_host_alloc_dev_ptr(ggml_host_alloc_t);       // UVA alias (may equal host ptr)
bool   ggml_host_alloc_pin(ggml_host_alloc_t);            // deferred lock+register; idempotent
bool   ggml_host_alloc_grow(ggml_host_alloc_t, size_t to_size);  // growable: map/pin new prefix/units
bool   ggml_host_alloc_pin_range(ggml_host_alloc_t, size_t off, size_t len); // pool-mirror unit growth
void   ggml_host_alloc_free(ggml_host_alloc_t);
bool   ggml_host_alloc_is_device_accessible(const void * ptr, size_t len); // range registry
```
(Growable details can alternatively stay in the pool mirror's own unit loop while the allocator
supplies the reservation + per-unit map/pin primitives; the facade above is what the migration
targets.)

### 1.2 What the single `DEVICE` scope does

| operation | Linux / AMD (validated platform) | Windows (`_WIN32`) |
|---|---|---|
| allocate | `mmap(MAP_PRIVATE\|MAP_ANONYMOUS)` (+ `MAP_NORESERVE` if asked), aligned by over-map + trim (page align; 2 MiB align where requested), `madvise(MADV_HUGEPAGE)` | `cudaMallocHost` / `cudaHostAlloc(Portable\|Mapped)` (driver pool); no POSIX mmap/register shape |
| pin | `mlock` (unless `defer_pin`; non-fatal WARN on failure, partial lock reported) | already pinned by the driver; no-op |
| register / alias | `cudaHostRegister(Portable \| Mapped [, ReadOnly])`, then `cudaHostGetDevicePointer` (fall back to host pointer on UVA) | built into `cudaHostAlloc` / `cudaHostGetDevicePointer` |
| free order | `cudaHostUnregister` → `munlock` → `munmap` (registration is a hold that outlives unregister while the VMA lives — GTT store probe 09) | `cudaFreeHost` |
| pre-fault | **none by default** (callers pre-fault only if they need it; preserves the stage-mirror note) | n/a |
| failure | return null; caller keeps its existing fallback (pageable, loud WARN, latched pin-off in MoE cache) | identical surface |

`GGML_HOST_ALLOC_SCOPE_LOCKED` is the same owned+page-aligned+THP+mlock object with **no**
`HostRegister` and no device alias; it exists for host-only hot buffers whose bytes never reach a
device mapping (the lazy-reader row arena, `CENSUS.md` 1.6). It still uses the same mmap/THP/mlock
path so one allocator covers both scopes.

No-hook/non-AMD fallback: `PAGEABLE` (or the backend's own driver pool via its hook). The CUDA
backend registers `register/unregister/device_pointer` hooks; `src/llama-model-loader.cpp` and
`src/llama-lazy-reader.cpp` (which link `ggml`) can call the core directly.

### 1.3 Policy rules

* **Default** for every row in `CENSUS.md` marked **M**: `GGML_HOST_ALLOC_SCOPE_DEVICE` (with
  `growable` / `defer_pin` / `readonly` where the site needs it); a row whose disposition is
  explicitly **LOCKED+THP** (1.6) uses `GGML_HOST_ALLOC_SCOPE_LOCKED` — the device never reads it.
  Beneficial → default ON; one diagnostic (`GGML_HOST_ALLOC_DRIVER=1`) can force the driver-pool
  arm (§5.1 item 2).
* **`mlock` and THP**: `mlock` default for device scope on Linux because registration is not a pin
  on ROCm (#14771) and it supplies the reservation the GTT store/host pool rely on; THP is best
  effort. Results §3/§4: neither changes transfer speed; both affect population/residency cost and
  correctness.
* **Pointer predicate**: the allocator keeps a range registry so copy paths can ask "is this
  pointer device-accessible?" instead of guessing from `cudaPointerGetAttributes`. This is what
  makes U7's destination policy expressible without a `cudaPointerAttributes` cost per copy (keep
  the attribute fallback for foreign/caller pinned memory).
* **Buffer-type roles stay distinct** (campaign README §2 item 4): `ROCm_Host` stays
  `is_host == true` (scheduler places consumers as a host buffer); the KV pool mirror / GTT store
  stay device buffer types with host backing (`is_host == NULL`, `device` set). The **allocator**
  is unified; the scheduler placement contracts are not collapsed.
* **Exclusions stay explicit in the code** where the site is: VMM host spill (3.1), file-backed
  mappings (1.8/1.9/4.12), `ROCm_HostMap` (1.5), generic CPU buft (2.16), caller buffers.

---

## 2. Migration batches

Ordered so the deciding experiment (U1) happens first and the riskiest semantics (growable,
defer-pin, lazy reader, D2H interface) are isolated.

### Batch 1 — core allocator + CUDA host buffer type + loader (U1/U2/U3-part)

**Files/sites:**

* New `ggml-host-alloc.*` (+ CUDA hook in `ggml-cuda.cu`; registration of the hook at backend
  init). Preserve `GGML_CUDA_NO_PINNED` and Win32 comm-flush wrappers in the CUDA helper.
* `ggml-cuda.cu`: `ggml_cuda_host_malloc` (`:261`), `ggml_backend_cuda_host_buffer_type_alloc_buffer`
  (`:10517`) and `free_buffer` (`:10510`) → unified scope (census **1.1**). This single change
  covers loader ring **1.2**, model host tensors, `buf_output`, `state_stage_dev`,
  `buf_layer_inp`, `moe_cache_reader` slots **4.11**.
* `src/llama-model-loader.cpp`: per-tensor `read_buf` staging **1.3** (`:2888-2910`) → unified
  device scope with alignment (`file->read_alignment()` / `GGML_PAD`); `anon_stage` **1.4**
  (`:42-86`, `:2888-2905`) → unified scope with registration; retire the experiment-only arm.
  Keep the async upload ring (it now uses the unified `ROCm_Host` backing) — do **not** drop it as
  the S3.9 seed arm did.

**U1/U2 gate (the campaign's deciding experiment):**

* Own the pages AND keep the async upload: in every `--load-mode` (`auto`, `mmap`, `mmap+mlock`,
  `buffered`, `mlock`, `none`, `dio`) the §S3.9 matrix reads 24.7 t/s (2 runs within 2 %), with the
  same text hash (`sha=d9abefe5f103` at the recipe's 63 015-token prompt, if the prompt/base
  remains current — verify against the current tree).
* `lm/overlap.py`: copy hidden behind compute ≥ 86 %.
* Load wall-time per shape on a 17.5 GB read (2 runs): unified vs driver pool vs `-lm mmap`, to
  confirm U2's trade.
* Same-seed greedy text identity; `scripts/gate-prefill-logits.sh`; `gate-state-pipe.sh` (state
  stage is `ROCm_Host`), `gate-embeddings.sh` (output/embd path), `check-shlib-symbols.sh`,
  `check-windows-portability.sh`.
* If U1's own-page+registered ring regresses decode relative to the driver pool, **stop and report**
  — that is the decision point the campaign names, not something to paper over.

### Batch 2 — existing unified-shape users (U3)

**Files/sites:**

* KV stage mirror **3.3** (`ggml-cuda.cu:4271-4460`) → unified growable/fixed allocation; keep
  `LLAMA_KV_STAGE_HOSTALLOC` as an A/B diagnostic and keep the growth/replace + alias-invalidation
  semantics.
* KV pool mirror **3.4** (`ggml-cuda.cu:10630-11060`, Linux grow `:10750-10775`, Windows
  `:10900`) → unified growable reservation with per-unit map + THP + mlock + register; keep
  `LLAMA_KV_POOL_MIRROR_UNIT_MIB`, ceiling accounting (`ggml_cuda_kv_spill_allow`), CPU
  addressability, UVA one-pointer check, Windows full arm.
* Host-expert pool **4.1/4.2** (`moe-expert-cache.cu:4376-4450`, `:4999-5007`) → unified scope
  with `defer_pin` (register/lock AFTER the fill, preserving r215's measured 1 ms vs 5.4 s pin),
  2 MiB alignment + `base_alloc`/`base` congruence + shifted device alias; adds `mlock` (currently
  missing); keep `MOE_HOST_POOL_ALLOC` A/B arms through the allocator policy.
* GTT expert store **5.7** (`gtt-expert-store.cu:245-312`) → unified growable/`readonly`/
  `noreserve`/`one_address` scope; APU-only, inert on this discrete box.

**Gates:** `gate-kv-residency.sh` (window/attendance pool, `kv_window` arms),
`gate-host-pool.sh` (all 13 arms, exit census, fill faults),
`gate-moe-residency-repro.sh` (fresh-process reproducibility, rows-host arm),
`gate-uma-experts.sh` on gfx1151 (**owed — not available on this single-R9700 box**),
`gate-state-pipe.sh`, `gate-prefill-logits.sh` with the windowed point, same-seed text identity
including `LLAMA_KV_STAGE_VERIFY=1` byte compare. Also watch `RLIMIT_MEMLOCK`/`MemAvailable`
budgets: the pool mirror and host pool gain mlock where they had none; their ceilings must remain
the same.

### Batch 3 — CUDA runtime staging / bounce / rings (bulk of §2)

**Sub-batch 3a — copy/bounce buffers:** `pin_chunk` **2.1** (`:3016`), `stage_pin` **2.2/2.3**
(`:3175`, `:3213`), `staged_host_buf` **2.4** (`:2397`), peer stage **2.7** (`:12105-12116`),
`ggml_backend_tensor_copy` fallback **2.15** (`ggml-backend.cpp:1281-1284`).
**Sub-batch 3b — async/splice rings:** async input ring **2.5** (`:2712`),
`splice_pin_ring` **2.6** (`:11899-11925`), `h2d_pin[]` **2.8**
(`common-context.cuh:1640-1675`).
**Sub-batch 3c — KV region staging + diagnostics:** `vmm_ensure_stage` **3.2**
(`ggml-cuda-vmm-region.cu:705-718`), `probe_host` **3.2** (`:870-880`), KV spill-read probe **3.5**
(`ggml-cuda.cu:4001`), `cuda_h2d_gbps` `malloc(512 MiB)` **5.5**
(`ggml-cuda-moe-cache-hooks.cu:258`), fill-rate probe **5.6** (`:352`).

**Notes:** preserve the async-input **snapshot-at-issue** ordering (README §8.3) — a re-shaped ring
that silently loses it is a wrong-answer bug; keep transparent-huge-page + no-pre-fault default
(stage mirror comment: no memset); keep process-lifetime leaks where they exist today unless a
teardown fix is deliberately taken.

**Gates:** same-seed greedy text; `gate-prefill-logits.sh`; `gate-state-pipe.sh`
(`rows_to_host`/state staging); `gate-graph-replay-width.sh` if the capture path is affected;
MTP four-axis protocol + `llama-batched-bench -npl 1,4,8` only if a speculator/verify path is
touched (staging changes alone require a rate pair + text, per `AGENTS.md` *Pick the gate*).

### Batch 4 — MoE cache remaining allocations

**Sites:** per-table bounce **4.3** (`moe-expert-cache.cu:7131`), shared bounce **4.4** (`:6821`),
split cold **4.5** (`:7916`), startup staging **4.6** (`:11443`), coalesced prefill span
**4.7** (`:17403`), `gather_read_pin` **4.8** (`:13659`), devremap small pages **4.9**
(`:22885-22886`). Keep `prs_host`/`gprs_host` metadata vectors pageable (**4.10**), keeping their
small H2D copies safe through the existing/updated staging path.

**Gates:** `gate-host-pool.sh`, `gate-moe-residency-repro.sh`, `gate-moe-cache-cli.sh`,
`gate-host-expert-text.sh`, `gate-prefill-logits.sh` on the host-expert shape (`-ncmoe 48`),
same-seed text; rate pair for host-expert decode.

### Batch 4b — resolve the file-backed `moe_cache_pins` registration (4.12; maintainer decision 5)

`moe_cache_pins::pin` (`src/llama-moe-cache.cpp:909-1005`) registers file-backed mmap weight
ranges via `cudaHostRegister(Portable|ReadOnly)` (`ggml-cuda.cu:15402-15415`, `-lm auto`). It is
active only when `GGML_CUDA_REGISTER_HOST` is enabled — default **0** on Linux/HIP and Windows HIP,
default 1 on Windows non-HIP CUDA (`ggml-cuda.cu:282-290`) — but the Linux/HIP path is the shape
§6 of the campaign README warns about (rocm-systems #14771: a registered file-backed `MAP_SHARED`
range is re-read from disk after `MADV_PAGEOUT`; it is not a pin). This campaign's definition of
done includes **resolving** it, not just recording it:

* Decide the replacement: (a) drop the registration path and let `-lm mmap+mlock` /
  `--load-mode mlock` be the explicit pin for mapped weights, or (b) replace it with a real pin
  (`mlock` over the mapped range, through the unified `LOCKED` scope's lock helper and with the
  existing half-RAM/4 GiB budget, accepting the RLIMIT_MEMLOCK semantics), or (c) prove a safe
  alternative shape by measurement. Whichever is chosen, `ggml_backend_register_host_buffer` must
  stop advertising a file-backed registration as a pin (or refuse file-backed ranges), and the
  change needs its own record/`INVARIANTS.md` entry.
* Evidence: same-seed text and `gate-prefill-logits.sh` on a host-expert model with `-lm auto` and
  `-lm mmap+mlock`; `gate-host-read-transport.sh` (`mlock-hole`/`mlock-nohole`) if the replacement
  touches the mapping pin path; memory-pressure/census check that the replacement really pins
  (`/proc/<pid>/status` VmLck/VmPin or `smaps` `Mlocked`, and `annotate` the host-expert
  upload rate).

### Batch 5 — allreduce and small mapped control pages

**Sites:** allreduce host mappings **5.1** (`allreduce.cu:281`, `allreduce-hip.cu:574` — both
TUs consistently), MoE CPU doorbell **5.2** (`moe-cpu-pool.cu:842`), indexer top-k census **5.3**
(`indexer-topk.cu:629`), MTP greedy host slot **5.4** (`mtp-greedy.cu:230`).

**Gates / owed validation:** unified multi-device `gate-prefill-logits.sh --device 0,1,2
--sm tensor` and same-seed text per device count (this box has one R9700 — **multi-GPU arms are
owed on the 3-GPU box**), plus local `gate-prefill-logits.sh`/text for the single-GPU build;
`gate-mtp-dev-rows.sh` and `gate-mtp-hnorm.sh` if the MTP sampling lane changes;
`gate-qsa-multiseq-purity.sh` for the indexer census page. Keep `host_dev`/device aliases and
event ordering untouched.

### Batch 6 — U7: D2H read direction and the snapshot contract

**Sites (policy-only rows 2.10–2.14):**

* `ggml_backend_cuda_get_tensor_async` **2.12** (`:11771-11811`): today a bare D2H into the
  caller's pointer (the pageable default). Give it a destination-shape policy: if the destination
  is in the unified device-accessible scope → direct; else bounce through the unified pin chunk
  (synchronous) or a ring for queued large reads, preserving the stream ordering used by callers.
* `ggml_cuda_rows_to_host` tight branch **2.10** (`:6497`): same predicate; pageable destination
  must not reach a bare `cudaMemcpyAsync(DeviceToHost)`.
* `ggml_backend_cuda_set_tensor_async` **2.13** and `set_tensor_2d_async` **2.14**: route
  non-ring-eligible pageable sources through the unified ring/bounce (the existing
  `moe_cache_upload_pageable` hook stays as the pool-specific fast path).
* **Snapshot-at-issue contract (confirmed for this campaign, maintainer decision 4):** make "the
  host source is copied when `set_tensor_async` returns" expressible in the backend interface so
  the scheduler can stop draining a split backend once per host input, and land the scheduler-side
  use of it in this campaign too. This is a deliberate, semantics-carrying change to
  `ggml-backend-impl.h`/`ggml-backend.cpp` (not comment churn); check
  `scripts/check-hub-header-churn.py`. On this box the drain measured 0.0 % end-to-end (README §8:
  105.39 ± 0.43 vs 105.42 ± 0.58 t/s), so the rate assertion is a regression guard, not a claimed
  win; it is still implemented for the contract and for platforms where the drain costs.

**Gates:** rate pair on the host-expert decode arm (`-ncmoe 8`, plus a multi-token arm) — never
text alone; same-seed text hash; `gate-state-pipe.sh`; `gate-embeddings.sh`;
`gate-host-expert-text.sh`; `llama-batched-bench -npl 1,4,8` if a speculator/host path moves.

### Batch 7 — U5 lazy reader

**Answer to the scope question (maintainer rule 7): the device never reads the arena.** `arena` is
written by the I/O workers (`src/llama-lazy-reader.cpp:960`) and read only by the CPU in
`gather()` (`:1343`) to dequantize rows into the caller's `dst`. There is no `HostRegister` and no
device pointer for it.

**Sites:**

* `llama_lazy_reader::arena` **1.6** (`src/llama-lazy-reader.cpp:522`, `:550-590`, `:960`, `:1343`)
  → **`GGML_HOST_ALLOC_SCOPE_LOCKED`** (owned, page-aligned, THP, `mlock`; **no registration**).
  Keep the index and I/O scratch pageable (**1.7**). Do not touch the model file mapping (**1.8**).
* New census row **1.10** — `llm_graph_input_ple::emb_scratch`
  (`src/models/qwen4exp.cpp:4332`, `:4394-4401`, and the host-table `!direct` path `:4501-4556`):
  this is the **actual H2D source** in the lazy-reader managed path (`ggml_backend_tensor_set(emb,
  emb_scratch...)`), and it is currently a pageable `std::vector<float>` (reused per graph-input
  object, resized per ubatch). The device copy engine reads it directly, so it is a `DEVICE`-scope
  candidate: convert its persistent scratch to `GGML_HOST_ALLOC_SCOPE_DEVICE` so the repeated
  per-ubatch PLE upload stops taking the pageable bounce copy. Keep the size/`direct` behaviour
  unchanged.

**Gates:** `gate-host-read-transport.sh` (`mlock-hole`/`mlock-nohole`), `gate-ple-advise-once.sh`,
`gate-prefill-logits.sh`, same-seed text, lazy-mode arms of `s3/README.md`'s recipe.

### Batch 8 — census check and records (U6)

* Add `scripts/check-host-alloc.sh` (or `.py`): fails when a raw host allocation/registration
  primitive (`cudaMallocHost`, `hipHostMalloc`, `cudaHostAlloc`, `hipHostRegister`, anonymous
  `mmap`, `mlock`) appears outside the unified allocator, with an explicit allowlist for the
  documented exclusions (VMM host spill, CPU buft, the `llama_mmap` mapping pin, non-AMD vendor
  headers, `batch-copy.cu` non-HIP path). File-backed **registrations** are not allowlisted: Batch
  4b resolves 4.12 so the check can fail on any new one. Wire into `validate-set.sh` only when the
  campaign lands (maintainer decision).
* Update `ENVIRONMENT.md`/`DIAGNOSTIC.md` for every env change/default (same section numbers),
  `INVARIANTS.md` for the measured facts (including the synced 1 MiB D2H exception and the
  `hipHostRegister`-is-not-a-pin finding), `patches/README.md` block notes, `WORKLOG.md` dated entry.
* Delivery gates once patch artifacts change: `scripts/validate-set.sh`, plus the block-specific
  gates listed below.

---

## 3. Gate matrix for the landed change (quick reference)

| area changed | gate required (from `AGENTS.md`/`MANIFESTS.md`) |
|---|---|
| core allocator / host buffer type / loader / production staging | `gate-prefill-logits.sh`, same-seed greedy text; §S3.9 load-mode matrix + `overlap.py` (U1/U2); `gate-state-pipe.sh`; `gate-embeddings.sh`; `check-shlib-symbols.sh`; `check-windows-portability.sh` |
| KV stage mirror / pool mirror / windowed KV | `gate-kv-residency.sh`, windowed `gate-prefill-logits.sh`, `gate-state-pipe.sh`, text + `LLAMA_KV_STAGE_VERIFY` |
| host-expert pool / MoE cache | `gate-host-pool.sh`, `gate-moe-residency-repro.sh`, `gate-moe-promise.sh`, `gate-moe-cache-cli.sh`, `gate-host-expert-text.sh`, `gate-prefill-logits.sh` (host-expert shape) |
| GTT store | `gate-uma-experts.sh` on gfx1151 (**owed**, not on this box) |
| allreduce host mappings | multi-device `gate-prefill-logits.sh --device 0,1,2 --sm tensor` + same-seed text per device count (**owed**, 3-GPU box) |
| D2H read direction / snapshot contract | host-expert decode rate pair (`llama-bench`), `gate-state-pipe.sh`, `gate-embeddings.sh`, `gate-host-expert-text.sh`, `gate-prefill-logits.sh` |
| lazy reader | `gate-host-read-transport.sh`, `gate-ple-advise-once.sh`, `gate-prefill-logits.sh`, text |
| any changed patch artifact | `scripts/validate-set.sh`; if folded into blocks, `check-rung-file-sets.py` and the block's own gate |
| build-config guards (`GGML_USE_VMM`, `GGML_HIP_RCCL=OFF`) | `scripts/check-shlib-symbols.sh` on the `all` build **and** a build of the other configuration (MANIFESTS gate 40) |

All measurements follow the campaign recipe: `HIP_VISIBLE_DEVICES`, one arm at a time, no `-lv` on
a rate arm, two runs within 2 %, `ROCBLAS_USE_HIPBLASLT=0` for fresh-process A/B, pinned
expert-cache state on MoE arms, text hash + KLD where a kernel sees different data.

---

## 4. Risks and code-level gotchas to preserve

1. **Registration ordering / cost.** The host pool deliberately registers *after* the fill (r215:
   ~1 ms vs ~5.4 s when registering an empty range). `defer_pin` must defer both `mlock` and the
   registration (verify whether `mlock` pre-populates on this kernel; measure pin time in U2/4.1).
   The stage mirror does *not* pre-fault; keep no-memset default.
2. **Free order.** `cudaHostUnregister` → `munlock` → `munmap` (existing stage mirror/GTT store
   order; the registration is a hold that can outlive unregister while the VMA exists). `hipHostRegister`
   wants a page-aligned start; host pool registers `base_alloc`, not the shifted `base`.
3. **Alignment and shifted bases.** Host pool maps 2 MiB-aligned, trims with munmap, keeps
   `place_pad`/`POOL_PLACE_ALIGN` congruence and shifted `base_dev`; the allocator must support
   ≥2 MiB alignment and an alias offset, or let the caller shift within the allocation while
   exposing the unshifted alias.
4. **Windows.** The POSIX shape is not validated there; DEVICE scope falls back to the driver pool
   behind the same API. All POSIX calls (`mmap`, `mlock`, `munmap`, `MADV_HUGEPAGE`) must be inside
   `#ifndef _WIN32` / `#if defined(__linux__)` regions (`check-windows-portability.sh` catches
   this). Keep the existing Win32 comm-flush/ceiling checks at the sites (the allocator must not
   bypass `win32_wddm_pin_headroom_ok` or `MOE_HOST_POOL_WIN32_SHM_PCT`).
5. **Latched pin-off in MoE cache.** The first refused `cudaHostAlloc` latches `g_pinned_off` for
   the run; keep that behaviour and its WARN/census (`MOE_HOST_POOL_PIN_FAULT` diagnostic).
6. **UVA one-address / alias.** KV pool mirror relies on host pointer == device pointer; GTT store
   asserts it; MTP greedy / doorbell / indexer/ devremap need a `host_dev` alias from
   `cudaHostGetDevicePointer`. Keep `host_ptr`/`dev_ptr` distinct in the API and let each site
   assert or use the alias.
7. **Async input ring snapshot-at-issue** (correctness contract, r101-class bug). Re-shaping the
   ring must preserve copy-at-call and slot-lifetime ordering, and `splice_pin_ring`/`peer_stage`
   event rings must keep their per-slot event discipline.
8. **Pointer predicate cost.** `ggml_cuda_host_ptr_pageable` currently calls
   `cudaPointerGetAttributes`; a range registry should answer the common case cheaply, keeping the
   attribute fallback for foreign pinned pointers (e.g. a CUDA_Host graph input).
9. **`mlock` failures.** `ulimit -l` may be constrained on consumer boxes; all existing mlock sites
   warn and continue (partially locked). The unified allocator must stay non-fatal with a WARN and
   honest census, not abort. `RLIMIT_MEMLOCK` budgets in `llama-expert-gtt` must still be honoured.
10. **Process-lifetime allocations.** `pin_chunk`, `stage_pin`, async-input ring, host pool,
    bounce rings and span ring are intentionally never freed (plain statics/maps). Do not
    "fix" that as part of the migration unless a teardown change is explicitly approved.
11. **Cross-backend / build configs.** The core must compile for CUDA/MUSA/SYCL/CPU and both HIP
    configs (`GGML_HIP_NO_VMM`, `GGML_HIP_RCCL=OFF`); `allreduce.cu` (CUDA) and
    `allreduce-hip.cu` (HIP) must stay consistent; non-AMD behaviour is out of scope but must not
    break (`check-shlib-symbols.sh` two-configuration gate).
12. **Hub headers.** Place the API in a new narrow header; do not edit `ggml.h`/`ggml-backend.h`/
    `common.cuh` for it (`check-hub-header-churn.py` fails comment/whitespace-only changes and the
    repo policy is to avoid widening shared headers).

---

## 5. Decisions received and the one remaining question

### 5.1 Decisions received (maintainer, 2026-12-31)

1. **Allocation scope API/name/location confirmed:** `ggml_host_alloc` /
   `ggml_host_alloc_scope` in a narrow `ggml/src/ggml-host-alloc.*` header with CUDA-installed
   hooks; keep `ROCm_Host` / KV mirror / GTT buffer-type roles distinct while unifying the backing.
   The API gains the `GGML_HOST_ALLOC_SCOPE_LOCKED` member (owned + page-aligned + THP + mlock, no
   registration) for CPU-only hot buffers such as 1.6.
2. **Default-on confirmed:** the unified scope is the default for every **M** site; add one
   diagnostic (`GGML_HOST_ALLOC_DRIVER=1`) to force the driver-pool arm for bisection; keep the
   existing per-feature A/B knobs (`LLAMA_KV_STAGE_HOSTALLOC`, `MOE_HOST_POOL_ALLOC`,
   `LLAMA_KV_STAGE_MLOCK`, `MOE_EXPERT_GTT_MLOCK`) as diagnostics. `LLAMA_LOAD_ANON_MLOCK` is
   folded into the default non-mmap staging path and retired as an opt-in; the landing change
   records the resulting env surface in `ENVIRONMENT.md`/`DIAGNOSTIC.md`.
3. **Block structure confirmed:** fold into the existing blocks identified in the plan
   (`0012` loader, `0014` mirror/window, `0015` pool/GTT, plus the runtime-staging/MoE-cache
   owners) with `scripts/fold-into-blocks.py`; no new block.
4. **U7 snapshot contract confirmed:** implement both the D2H destination-shape/bounce policy and
   the scheduler snapshot-at-issue interface change in this campaign (Batch 6).
5. **File-backed `moe_cache_pins` registration:** resolve it as part of this campaign's definition
   of done (Batch 4b), not merely a recorded finding.
6. **Windows confirmed:** the unified scope's Windows implementation is the driver-pool fallback
   (no POSIX mmap/register shape); Windows host-pool/GTT behaviour unchanged; Windows validation
   remains unavailable here and is stated as such.
7. **Lazy reader scope (answer):** the device never reads the arena; it is CPU-only, so 1.6 uses
   **LOCKED+THP only** (no registration). The related H2D source `emb_scratch` (new row 1.10) is
   device-read by the copy engine and is migrated to `DEVICE` scope in Batch 7.
8. **Synced 1 MiB D2H exception (approved option 1):** unified scope everywhere; only the global
   diagnostic `GGML_HOST_ALLOC_DRIVER=1` forces the driver-pool arm. No per-site driver-pool
   exceptions are pre-emptively added. If a gate later measures a real cost on a specific path, that
   one allocation may select the driver-pool arm through the diagnostic/documented exception. The
   measurement and rationale are in §5.2.

### 5.2 Resolved question (8) — the synced 1 MiB D2H exception

**The measurement.** With a pinned destination, a single `1 MiB` `hipMemcpyAsync(DeviceToHost)`
followed by a stream synchronize costs **31.7 us** with `hipHostMalloc` but **38.2 us** with every
userptr/registered arm (the proposed shape, `mmap+register`, `malloc+register`, `managed` all read
38.2-38.2; `hipMallocHost` reads 34.8). This reproduced across both interleaved runs. It is *not* a
bandwidth difference (both read 33.6 GB/s at 1 MiB) and *not* present for batched copies: 16 x
1 MiB with one sync reads 23.5 us (`hipHostMalloc`) vs 25.0 us (proposed); 4 KiB/64 KiB synced
copies tie; H2D ties everywhere; 1 MiB H2D synced ties (32.0 us).

**What is being decided.** Not whether to adopt the unified scope (confirmed) — this is whether any
D2H destination or staging buffer in the delivery needs a **documented exception** to stay on the
driver pool, and how broad the escape hatch should be. The two candidate policies are:

* **Recommended: keep the unified scope everywhere and only keep the global diagnostic arm**
  (`GGML_HOST_ALLOC_DRIVER=1` forces the driver pool for A/B/bisect). The penalty is ~6.5 us per
  *single synced* 1 MiB D2H; if a path issues N such copies and syncs once, the measured batched
  penalty is ~1.5 us per MiB (~0.06 % of a ~16 ms decode step at 60 t/s), and the small 4 KiB/64 KiB
  reads that dominate decode tie exactly. A path that batches (state stage, multi-row reads) or
  stays below ~64 KiB sees no difference. If a gate later finds a rate regression on a specific
  path, that one staging allocation can select the driver-pool arm through the same diagnostic or
  a documented per-site exception rather than changing the default.
* **Alternative: pre-emptively keep specific D2H-critical staging buffers on the driver pool**
  (e.g. `pin_chunk`'s D2H leg, `peer_stage`, or the state stage). That needs naming the specific
  buffers/measurement showing a real cost; it fragments the single scope and should only be done
  if a real hot path is identified.

**Where such paths could be today** (from the census): `ggml_backend_cuda_buffer_get_tensor`
(sync D2H into pinned or bounced destination), `ggml_cuda_rows_to_host` sync branch (multi-row
reads are already batched into one copy, so the per-copy size is the whole block), state saves
(batched/queued through `state_stage_dev`, one sync per band), logits/embd readback
(`get_tensor_async` into the pinned `buf_output`, one sync per ubatch/token: ~0.6-1 MiB, but per
token the ~4-6 us is <0.1 % of a decode step), `llama_kv_park::cells_move` (sync window reads for
idle-slot parking, rare), and MTP greedy fallback logits (fallback-only). None is a path issuing
many synced 1 MiB D2H reads per token.

**Decision (maintainer, 2026-12-31): option 1 approved.** Unified scope everywhere; keep only the
global `GGML_HOST_ALLOC_DRIVER=1` diagnostic for A/B/bisect; do not pre-emptively keep any staging
buffer on the driver pool. If a later gate shows a real rate cost on a named path, handle that one
allocation through the diagnostic/documented exception and record it in `INVARIANTS.md` /
`DIAGNOSTIC.md`.
