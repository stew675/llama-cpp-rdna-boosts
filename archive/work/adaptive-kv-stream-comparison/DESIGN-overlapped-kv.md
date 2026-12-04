# Overlapped KV streaming — the mechanism, and the measurements that pick it

**Status: DESIGN — decided here, not implemented.**  Session 1 (2026-12-02/03) of the campaign; the implementation
is handed to a fresh session (`HANDOVER.md`).  Nothing here is in `patches/`, nothing is applied, no block is
proposed.  The endpoint is an **amendment to block `0014`** (the streamed KV), which is a delivery change and needs
the maintainer's decision before it ships — this document is the option set, with the cost of each option measured
on this box rather than argued.

Work tree: delivery `wip/adaptive-kv-stage` branch; fork `~/llama.cpp` on `wip/adaptive-kv-stage` (cut from the
r412 `rdna-boosts` tip `7a1ca31e1`).  `main`/`rdna-boosts` stay clean.

The question this answers is the campaign README's §4/S2 — *a staging ring in front of the window's spill* — and
the answer is yes, with **one architectural correction the study could not have known**: the spill's current host
backing is the one host object on this box that **cannot be prefetched concurrently**, and it is exactly the object
that has to be replaced.  §1 is that measurement.

---

## §0 What the session decided

| # | decision | why |
|---|---|---|
| **D1** | The transport is **prefetch into a device staging ring, filled by the copy engine one KV layer ahead**, and the attention reads **two contiguous spans** (resident prefix of the stage + everything else from the region). | §1.3: this is the only transport that overlaps.  The window's in-place read is unhidden *and* contends with compute for the same link. |
| **D2** | The prefetch **source is a `mmap` + `MADV_HUGEPAGE` + `hipHostRegister` buffer** (the expert pool's `thp` shape), *not* the region's host-location VMM mapping. | §1.2: a `hipMemCreate(CU_MEM_LOCATION_TYPE_HOST)` mapping drops to **30 GB/s** while compute runs and stays at 55.5 alone; every other host backing keeps 55.7-55.8 GB/s concurrently. |
| **D3** | The two-span read is implemented **in the MMA family only** (`fattn-mma-f16.cuh`), and any kernel that cannot express it gets `n_stage = 0` and today's behaviour. | §1.4: on this box decode **is** the MMA band kernel (measured: forcing the tile family costs 7 % of decode and 45 % of prefill at head 256 q8_0). |
| **D4** | **No VA remap**, ever, in this design. | §1.5: `hipMemUnmap`+`hipMemMap` is 12.7 µs on a 120 MiB span but **synchronises the device** (20 of them behind a 305 ms kernel cost 290.6 ms), and mapping a handle back does not restore its content — so a per-layer retarget would both serialise the pipeline and need the region's byte-preserving staged copy. |
| **D5** | For the first implementation the spill's authority stays **exactly as it is** (the region's own host mapping) and a **fast pinned mirror** is added as the transport source, so the region's semantics do not change at all.  The mirror costs `1x` the spill in pinned host RAM.  Removing it is the *second* change and the one that simplifies block 14 (`§8.3`). | It makes the win measurable with **zero** risk to the region, the pool, park/defrag, state save/restore and prompt-cache save. |

---

## §1 The measurements

Rig: one `gfx1201` R9700 AI PRO, 32 624 MiB, **PCIe 5.0 x16** (`32.0 GT/s`, width 16), ROCm 10.2, 93 GiB RAM, 85 GiB
available.  Probes in [`probes/`](probes/), each quoted with the command that reproduces it.

### §1.1 Baseline on this build (the number the change has to move)

`r412` (`7a1ca31e1`), `Qwen3.8-27B-UD-Q4_K_XL`, `-ngl 99 -fa on -ctk q8_0 -ctv q8_0 -c 131072`, `prompts/prose-rdna-boosts.txt`
× 12 (63 015 tokens), `-n 64 --temp 0 --seed 42`, `HIP_VISIBLE_DEVICES=0`:

| arm | prefill t/s | decode t/s |
|---|---:|---:|
| `--kv-window 0` (fully resident) | 1075.2 | **28.2** |
| `--kv-window 8192` | 1043.1 | **15.3** |

This reproduces the study's `28.16 -> 15.30` on the current build: the window is still **−45.7 %** of decode at
63 k, unchanged.  Prefill −3.0 %.

The decode kernel is the **MMA band** kernel, not the tile family — measured by forcing the family off
(`GGML_CUDA_FA_WMMA_256=0`, resident arm, same prompt): prefill **1072.5 -> 592.1 t/s (−45 %)**, decode
**28.1 -> 26.3 (−7 %)**.  So `ggml_cuda_fattn_band_wmma_applies()` selects `BEST_FATTN_KERNEL_MMA_F16` for both the
decode and the prefill arm at head 256 / q8_0 on gfx1201, and `fattn-mma-f16.cuh` is the whole hot surface.

### §1.2 The host backing decides whether a prefetch can overlap at all

`probes/allocprobe.cpp` — `HIP_VISIBLE_DEVICES=0 ./allocprobe -m 256`, 256 MiB, two warm passes per cell:

| host backing | copy 256 MiB | copy 16 MiB | copy 1 MiB | copy 64 KiB (lat) | in-place read |
|---|---:|---:|---:|---:|---:|
| `hipHostMalloc(Portable\|Mapped)` (pool arm `portable`) | 50.9 | 52.3 | 41.1 | 13.0 µs | 55.6 |
| `hipMallocHost` (plain, pool arm `plain`) | 55.7 | 53.5 | 33.3 | 13.9 µs | — (no device alias) |
| **`mmap`+`MADV_HUGEPAGE`+`hipHostRegister`** (pool default `thp`) | **55.8** | **53.6** | 33.3 | 13.9 µs | **55.6** |
| **`hipMemCreate(location=HOST)`** — *what the KV region's spill actually is* | **55.6** | 52.4 | **28.2** | **18.7 µs** | 55.6 |
| pageable `malloc` (reference) | 55.4 | 53.4 | 33.0 | 15.0 µs | — |

Alone, every backing is the same.  **Concurrently with a compute kernel** (`probes/concprobe.cpp`, 256 MiB each
direction, burn kernel matched to the transfer):

| host backing | copy + compute | wall vs `copy + burn` | in-place read + compute |
|---|---|---:|---:|
| `hipMemCreate(HOST)`, device access only (as the region makes it) | **30.3 GB/s** | 8.90 vs 8.86 + 4.81 → the copy took 2× as long | 40.6 GB/s |
| `hipMemCreate(HOST)`, host + device access granted | **31.1 GB/s** | 8.66 vs 8.63 + 4.81 | 40.6 GB/s |
| `hipHostMalloc(Portable\|Mapped)` | **55.7 GB/s** | 4.85 vs 4.82 + 4.81 → **fully overlapped** | 40.4 GB/s |
| `mmap`+THP+`hipHostRegister` | **55.8 GB/s** | 4.84 vs 4.81 + 4.81 → **fully overlapped** | 40.4 GB/s |

Read this as three rules:

1. **A copy-engine transfer from a pinned host buffer is free** — the wall time is `max(copy, compute)`, so a
   fill issued one layer ahead is invisible.
2. **The region's host-location VMM mapping is not free** — the copy runs at 30 GB/s while compute runs, i.e.
   `1.78 GiB / 30 GB/s = 63 ms` per step at 63 k, which is *worse* than today's 65 ms.  A prefetch from the
   region's own spill buys **nothing**.
3. **A kernel reading host memory is never free** — every backing reads at ~40 GB/s while compute runs (vs 55.6
   alone), which is why the delivery's in-place read is unhidden and why "read it with a copy *kernel*" is not an
   alternative either.

So `D2` is forced: the transport source must be a `thp`-shaped pinned buffer.  (This is the same conclusion
`archive/work/flash-next-prefill/` reached for the expert fill — "the fill engine is the transport" — arriving from
the other end, and it is why the pool's `MOE_HOST_POOL_ALLOC=thp` default exists.)

### §1.3 The budget the overlap buys

From §1.1's 63 015-token arm: the spill is 1.78 GiB/step over 16 full-attention layers = **~119 MiB per layer**
(34 816 B per cell across all 16 layers, ≈2 176 B per cell per layer).  A fill at 55.8 GB/s takes **2.13 ms per
layer**.  The 27B has 64 transformer layers of which 16 carry full attention, and a step at 28.2 t/s is 35.5 ms, so
the mean layer is 0.55 ms and **the gap between two consecutive FA layers is 4 x 0.55 = 2.2 ms** — which is exactly
what a one-layer-ahead fill has to hide in.  So **the fill fits inside the gap** at 63 k, which is the study's
`15.30 -> ~30 t/s` estimate reached independently.

At 136 473 tokens the spill is 4.16 GiB/step = 266 MiB/layer = 4.8 ms of copy against ~2.2 ms of gap, so the pipe
becomes bandwidth-bound and lands at `33.07 + (spill/55.8 GB/s − gap_covered)` ≈ 12-14 t/s against 9.00 now and
25.0 resident — again matching the study.

### §1.4 Which kernels must learn the two-span read

Measured (§1.1): the band/MMA kernel governs decode *and* prefill at head 256 / q8_0 / GQA on gfx1201.  The MMA
family's KV row fetches are exactly **five** sites, all of them `base + i_KV*stride`:

| file:line | loader | live when |
|---|---|---|
| `fattn-mma-f16.cuh:606` | `flash_attn_ext_f16_load_tile_native` (V4 q8_0/q4_0/… dequantizing) | **the decode/verify band** (native arm) |
| `fattn-mma-f16.cuh:695` | `flash_attn_ext_f16_load_tile_bf16` | a bf16 cache |
| `fattn-mma-f16.cuh:797` | `flash_attn_ext_f16_load_tile_impl`, `use_cp_async` arm | RDNA prefill with an F16 staged cache |
| `fattn-mma-f16.cuh:838` | `flash_attn_ext_f16_load_tile_impl`, plain arm | the F16 fallback |
| `fattn-rdna.cuh` band fetch-ahead → `fattn-mma-f16.cuh:1057` | `ggml_cuda_fattn_load_q8_0_chunk(KV + (k_VKQ_0+i)*stride_KV, …)` | the RDNA4 band's q8_0 prefetch variant (`flash_attn_ext_f16_band_depth`) |

The sparse arm (`:835`) does not need it (sparse is the QSA/pool path, not the window).  Every one of these sites
has the *same* shape — `(KV, stride_KV, k_VKQ_0, i_sup, indices)` in, one address out — so the change is one
helper plus one extra pointer per operand, not a rewrite.

### §1.5 Why not just remap the spill's VA to the staging slot per layer (no kernel change)

`probes/remapprobe.cpp`, 120 MiB span, `hipMemUnmap` + `hipMemMap` + `hipMemSetAccess`:

| probe | result |
|---|---|
| retarget cost, device idle | **12.7 µs/op** |
| 20 retargets issued right after a 305 ms kernel on another stream | **290.6 ms** — the first waits for the kernel, so a retarget **synchronises the device** |
| content across a retarget (`slot1` → `slot2` + write → back to `slot1`) | reads `0x22222222`, i.e. **the mapping is not content-preserving** (the region's own machinery already knows this and pays a staged copy on every flip) |

So a per-layer retarget would serialise the pipeline once per layer *and* re-introduce a 119 MiB byte-preserving
copy on the hot path.  Dead (`D4`).

---

## §2 The mechanism

### §2.1 Data flow

```
                       pinned host (authority)                     device
  ┌───────────────────────────────────────────────┐
  │ block 14's spill, as today                    │
  │   region VA [0, n_used−W)   ← cuMemCreate(HOST) mapping, IN PLACE, unchanged
  └───────────────┬───────────────────────────────┘
                  │ (1) refreshed when the window slides — one-off, off the hot path
                  ▼
  ┌───────────────────────────────────────────────┐
  │ fast pinned MIRROR  (mmap+THP+hipHostRegister) │  ← NEW, the transport source (§1.2)
  └───────────────┬───────────────────────────────┘
                  │ (2) copy-engine H2D, one KV layer ahead, event-fenced
                  ▼
  ┌───────────────────────────────────────────────┐
  │ stage ring: n_slots device buffers            │  ← NEW (2 default, 3 allowed)
  │   slot s = [ K rows 0..n_stage | V rows 0..n_stage ]
  └───────────────┬───────────────────────────────┘
                  │ (3) the attention kernel's row fetch
                  ▼
   src_row(i) = (i < n_stage ? stage : region) + i*stride      ← the ONLY kernel change
                  │
                  ▼
  ┌───────────────────────────────────────────────┐
  │ region VA [n_used−W, n_used) — the resident window, device, untouched
  └───────────────────────────────────────────────┘
```

The spill is a **prefix** by construction (the window is positional and the newest `W` cells stay resident), so the
staged set is `rows [0, n_stage)` of each operand — a prefix, one contiguous run per operand, no page table.  That
is amendment 2 of the study's §4 and it falls out for free here: the region's victim rule never scatters.

### §2.2 The slot protocol, per KV layer

For KV layer `j` (0-based, in `build_attn` order — i.e. transformer-layer order, FA layers only), at
`launch_fattn`, on the device owning that layer:

```
 slot = j % n_slots
 1. cudaStreamWaitEvent(compute, ready[slot])            # the fill for j is complete
 2. launch the attention kernel with K_stage/V_stage = slot addresses, n_stage = slot's declared rows
 3. cudaEventRecord(consumed[slot], compute)             # j has now read the slot
 4. jn = j+1 (mod n_kv_layers)                           # the WRAparound feeds layer 0 of the next step
    cudaStreamWaitEvent(copy, consumed[jn % n_slots])     # that slot's previous reader is done
    for each operand: cudaMemcpyAsync(slot + off, mirror + off, bytes, HostToDevice, copy)
    cudaEventRecord(ready[jn % n_slots], copy)
```

With `n_slots = 2`, step 4's wait is on layer `j−1`'s completion — four transformer layers of compute in the past —
so the fill for `j+1` has the whole gap between two FA layers to land.  Nothing waits on the copy engine from
inside a kernel, so there is no cycle and **no ROCr/SDMA work** (that requirement, `F9` in the study, belongs to a
design whose kernel polls the queue; an event-fenced stream wait has none).

Wraparound matters: layer 0's fill is issued at the **last** FA layer of the previous step and lands across the
sample/head gap, so no step begins with an exposed fill.  A slide between two steps can make the wrapped fill
**short** (it was issued with the previous `n_stage`); that is safe by the prefix property — the extra rows read
from the region, i.e. exactly today's path, for at most one slide's worth of cells.

On the very first step `ready[0]` has never been recorded; a stream wait on an unrecorded event is a no-op, so the
first layer is simply exposed once.  Nothing to do about it, but say so in the census so it is not read as a miss.

### §2.3 Graph capture — the constraint to test FIRST in S2

This build has **`GGML_CUDA_GRAPHS=ON`** (`build-rocm/CMakeCache.txt`) and the capture wraps the whole graph compute
(`ggml-cuda.cu:10269`, `cudaStreamBeginCapture(cuda_ctx->stream(), cudaStreamCaptureModeRelaxed)`, with
`cuda_ctx->capturing = true` for the duration).  So the §2.2 sequence executes **inside a capture** on decode and
on 9..16-token graphs, which raises two questions that must be answered before any slot code is written:

1. **Is a cross-stream H2D `cudaMemcpyAsync` plus an `cudaEventRecord`/`cudaStreamWaitEvent` fence legal inside the
   capture?**  If yes, the whole pipeline is baked into the graph — which is what we want (replay then runs the
   fills for free, with no per-step host work at all).  If no, the fallbacks in order of preference are: (a) put the
   fill on the capture's own stream and accept `copy == compute` on that stream — *only if* a measurement shows a
   D2D-shaped H2D still overlaps, which §1.2 says it will not, so realistically: (b) decline graph capture for a
   windowed KV (`use_cuda_graph = false`, one WARN) and measure what the lost decode graph costs against the
   +15 t/s the pipe buys — that trade is almost certainly still a large win; (c) stage at prefill only, where the
   graphs are not captured.
2. **Staleness after a slide.**  A captured graph bakes the kernel args, so the stage pointers and `n_stage` are
   frozen.  The precedent and the fix already exist: the FA staging arena participates in
   `ggml_cuda_graph_mem_gen(device)` / `ggml_cuda_graph_mem_freed(device)` (`ggml-cuda.cu:990-997`), and a capture
   whose `graph->mem_gen` no longer matches is re-made (`:10216-10218`).  **A slide must call
   `ggml_cuda_graph_mem_freed(device)`**, so the next step re-captures with the new `n_stage` and slot addresses —
   a few times per run, never per step.

Do (2) even if (1) is free: a stale capture is a silent wrong answer, and a re-capture is cheap.

### §2.4 State, per device, per windowed KV buffer

On the region's `ggml_backend_cuda_buffer_context` (it already owns the layout, the watermarks and the device):

| field | meaning |
|---|---|
| `kv_stage_n_slots` | 2 by default, 3 when `LLAMA_KV_STAGE_SLOTS=3` |
| `kv_stage_slot_bytes` | `n_stage_cells * (nb1_K + nb1_V)`, rounded to 256 B; grows with the lead |
| `kv_stage_dev[]` | the slot allocations (`cudaMalloc` from the device pool, freed with the region) |
| `kv_stage_mirror`, `kv_stage_mirror_bytes` | the `thp` pinned buffer, grown with the lead, released on region free |
| `kv_stage_ev_ready[]`, `kv_stage_ev_consumed[]` | `cudaEventDisableTiming`, one pair per slot |
| `kv_stage_cells[]` | per region tensor: `lead_bytes / nb1` — the **authoritative** staged row count (see §6.1) |
| `kv_stage_dirty` | the mirror is incomplete and must be refreshed from the region before the next fill |

A process-global `unordered_map<const void *k_data, entry>` resolves the KV view's `data` pointer (which the graph
node and `launch_fattn` both have) to `{ctx, tensor index, operand}`.  Filled by the declare hook, cleared when the
region is freed.  One mutex; a lookup per attention launch is noise.

### §2.5 The interfaces (all new, all narrow)

**Cache → backend**, resolved by proc address exactly like `llama_kv_region_grow_hook`
(`src/llama-kv-region.cpp:405`), exported from the CUDA backend through the device's reg:

```c
// One KV layer's operands, in graph-build order.  The backend resolves each pointer to its region tensor and
// computes the staged rows ITSELF (the spill boundary is quantised to a map unit and only ever grows, so the
// cell count is not the cache's to guess -- §6.1).
typedef void (*llama_kv_stage_declare_fn)(ggml_backend_buffer_t buf, int32_t il,
                                          const void * k_data, const void * v_data);
```

Called from `llm_graph_context::build_attn` (`src/llama-graph.cpp:3606`), immediately after
`k = mctx_cur->get_k(...)` / `v = mctx_cur->get_v(...)` (≈ line 3652) — the single seam every model in the delivery
passes through — and gated on a new cheap `llama_memory_context::kv_stage_cells()` that returns 0 unless the window
is active on this cache.  A no-op on every default run.

**Backend → attention launch**, internal: `launch_fattn` (`fattn-common.cuh:2283`) already has `K`, `V` and
`ggml_backend_cuda_context & ctx` (so `ctx.stream()` and `ctx.copy_stream()`, `common.cuh:2807`).  It performs
§2.2 and passes the two extra pointers plus `n_stage` to the kernel.

**Kernel**, the whole of it:

```cpp
// fattn-common.cuh, next to fattn_kv_native_t
struct fattn_kv_stage_t { const char * K; const char * V; int n_rows; };

// one helper, used at the five sites of §1.4
static __device__ __forceinline__ const char * fattn_kv_row(
        const char * base, const char * stage, const int n_stage, const int64_t i_KV) {
    return (n_stage > 0 && i_KV < n_stage ? stage : base);
}
```

plus `(size_t) i_KV * stride` after it, as today.  `n_stage == 0` reproduces the current code exactly (one
predictable compare per row, against a 1-2 KiB read).

---

## §3 Why the other options lose (each with its measurement)

| option | verdict |
|---|---|
| **Read the spill with a copy kernel** onto the copy stream instead of the engine | dead: a kernel read is 40.6 GB/s *while compute runs*, for every backing (§1.2 rule 3) — and it competes with the attention kernel's own reads, so 1.78 GiB still costs ≥44 ms. |
| **Prefetch from the region's own host mapping** | dead: 30 GB/s concurrently (§1.2 rule 2) → 63 ms/step at 63 k, no better than today's 65 ms. |
| **Remap the spill's VA to the slot per layer** | dead: a retarget synchronises the device and is not content-preserving (§1.5). |
| **`kv_rows` / `indices` indirection instead of new pointer args** | dead: only the MMA kernel reads a row list, it forces a different kernel instantiation, and r359 measured it a **loss at every shape** on this box (`LLAMA_KV_ROWS_DISABLE`, `INVARIANTS.md` r359). |
| **Paged decode kernel + page table** (their design) | not taken: it changes the summation order, so it needs a KLD gate in place of a text gate (study `F6`, measured divergence at char 1319 even at 8 k) and it is a much larger kernel rewrite.  The two-span read keeps the bytes identical. |
| **A second lane / multi-slot packing / MTP-head streaming** | out of scope (study §4 "not in the minimal set"). |
| **Prefetch the whole spill of *all* layers** | dead: `n_layers × spill_per_layer` is the whole KV — no VRAM saving at all. |

---

## §4 The implementation plan, in the order it must be built

Each step is independently testable, and each one leaves the tree in a state where the *previous* arm still works.

### S0 — plumbing with `n_stage = 0` (no behaviour change)

1. `fattn-common.cuh`: `fattn_kv_stage_t` + `fattn_kv_row()`; add `const char * K_stage, const char * V_stage, int
   n_stage` to `flash_attn_ext_f16_load_tile_native`, `…_load_tile_bf16`, `…_load_tile_impl`,
   `…_load_tile_rows`, `…_load_tile` and the band fetch-ahead (§1.4).  Thread them through the five call sites
   (1255, 1299, 1639, 1666, 2120) and from the kernel's `K_h2`/`V_h2`/`kv_native` construction (2840/2845/≈2880).
2. `flash_attn_ext_f16` (2693): three new parameters, `nullptr/0` from every launcher.
3. `launch_fattn`: look the registry up by `K->data`/`V->data`, pass the values or `nullptr/0`.
   **Phase gate (§7.2 S0): `C1` on the default *and* the windowed arm, the tile family arm too, plus the
   `GGML_HIP_NO_VMM=ON` link check.**

### S1 — the `thp` pinned mirror, still unused

4. `ggml-cuda.cu`: per region context, `kv_stage_mirror_alloc(bytes)` / `_free()`, using `mmap` +
   `MADV_HUGEPAGE` + `cudaHostRegister(Portable|Mapped)`, `#if defined(__linux__)` with the
   `cudaHostAlloc(Portable|Mapped)` fallback — lift `pool_mmap_thp_alloc`/`pool_mmap_thp_pin` from
   `moe-expert-cache.cu:3198` rather than re-deriving them (they already carry the `cudaHostGetDevicePointer`
   fallback and the Windows/POSIX split).
5. `ggml_backend_cuda_kv_region_grow_cells` (3599): after the flip loop, when `lead_t > t.lead_bytes_prev`, grow
   the mirror and copy the newly spilled range **region → mirror** with the copy stream + a stream sync (this is a
   slide, i.e. once per few thousand tokens; 30 GB/s is fine here).  Also `kv_stage_dirty = true` if the copy
   fails, so S2 can refresh rather than serve a hole.
   **Phase gate (§7.2 S1): `C1` unchanged, `bad=0` on the mirror's byte-compare, and
   `scripts/check-windows-portability.sh` green.**

### S2 — the stage ring and the prefetch (the win)

6. Slot allocation on the region context, sized from the *authoritative* per-tensor lead bytes, grown under
   `cudaDeviceSynchronize` only when they change (a few times per run, never per step).
7. The declare hook + the global pointer map + `llama_memory_context::kv_stage_cells()` +
   the `build_attn` call site.
8. `launch_fattn`: the §2.2 protocol; the kernel gets real stage pointers.  **The gate that must hold:**
   `n_stage` is derived from `lead_bytes / nb1`, never from a cell count the cache passed.
9. `ggml_cuda_flash_attn_ext_supported`-style refusal list: staging is used only when the selected kernel is
   `BEST_FATTN_KERNEL_MMA_F16` **and** single stream **and** a non-Meta device hold; otherwise `n_stage = 0`
   (today's path, silently).  Never abort.
   **Phase gate (§7.2 S2): `C1` + `C2` + `C3`, then every arm of §7.3 — a phase is not done until the hazards
   have been *reached*, not until the fast arm is green.**

### S3 — prefill through the same ring

10. Nothing new is needed: `launch_fattn` is the same seam for the prefill shapes.  Confirm the prefill arm stops
    paying the −3.0 % (§1.1) and does not regress the prefill t/s; the fill now has *more* compute to hide behind.

### S4 — the mirror removal (the simplification; §8.3)

11. Move the authority to the `thp` buffer, leave the region's lead VA unmapped, translate the provider's
    tensor-path entry points.  This is where block 14 gets *smaller* — see §8.3 — and it is a separate change with
    its own gate.

---

## §5 Memory accounting (the ring is not free, and it comes out of the same budget)

Per device, with `S` = the spill (the lead), `n_slots = 2`, this box's 27B at q8_0/q8_0 (34.0 KiB per cell across
its 16 full-attention layers, so `cell_all = 34 816 B`):

| depth | KV if fully resident | resident window (VRAM) | **stage ring (VRAM)** | mirror (pinned host) | today's spill (host) | **VRAM saved** |
|---|---:|---:|---:|---:|---:|---:|
| 21 k | 0.68 GiB | 0.27 GiB | 0.05 GiB | 0.42 GiB | 0.42 GiB | **0.36 GiB** |
| 63 k | 2.04 GiB | 0.27 GiB | 0.22 GiB | 1.78 GiB | 1.78 GiB | **1.56 GiB** |
| 136 k | 4.43 GiB | 0.27 GiB | 0.52 GiB | 4.16 GiB | 4.16 GiB | **3.64 GiB** |

The ring is `n_slots x S/n_kv_layers` (§2.1: a *per-layer* lead, 16 FA layers here), **not** `n_slots x S` — at 63 k
that is 0.22 GiB, 11 % of what the window saves.  `n_slots = 3` buys another 0.11 GiB at 63 k / 0.26 GiB at 136 k,
which is the trade §9 item 1 has to measure.

The mirror is the one real cost, and it is `1x S` of **pinned** host RAM (S4 removes it, and the simplification in
§8.3 comes with it).  `LLAMA_KV_SPILL_RAM_PCT` (85 % of MemAvailable, 85 GiB here) still governs the pinned total,
and the *creation-time clamp* must now count **spill + mirror**, so a box that could hold an `S`-GiB spill at 85 %
will clamp the window earlier unless the percentage is raised.  That belongs in the WARN, not in a doc.

---

## §6 The correctness contract

The bytes are *identical* — this is a byte copy, not a re-layout, so the claim is stronger than the study's
"bit-identical text": the whole path should be **KLD 0.000000 exact-fallback**, the same class as
`MOE_EXPERT_PREFILL_IN_PLACE=0` / `MOE_GATHER_MASK=0`.

### §6.1 The three ways to get a silently wrong answer

1. **Deriving `n_stage` from a cell count.**  The region's spill boundary is `floor(lead_cells * nb1 / unit) * unit`
   bytes and only ever grows (`t.lead_bytes = max`), so `lead_bytes/nb1 <= lead_cells`.  Staging *more* rows than
   the region actually spilled means staging bytes that are still device-resident — and *those are not in the
   mirror*.  Always take `n_stage` from `lead_bytes / nb1`.
2. **A write into a spilled cell that does not reach the mirror.**  Legitimate paths: park/defrag (`cpy` between
   region views), context shift, state save/restore, prompt-cache save/load, `set_tensor`.  The region's write
   entry points (`set_tensor`, `memset_tensor`, `set_tensor_2d`, and the `cpy`/`ggml_backend_tensor_copy` path)
   must set `kv_stage_dirty` for any range inside the lead; the next fill refreshes the mirror from the region
   first.  A refresh is a byte copy of the lead at 30 GB/s once — never on the hot path.
3. **A stale `n_stage` across a slide.**  Safe by the prefix property (§2.2) *provided* the stage is only ever
   declared for a prefix.  Never let the ring hold a non-prefix set.
4. **A captured graph holding the old `n_stage`/slot addresses.**  This build captures HIP graphs
   (`GGML_CUDA_GRAPHS=ON`) and a capture bakes the kernel args.  A slide must call
   `ggml_cuda_graph_mem_freed(device)` so the next step re-captures (§2.3 item 2).  Forget it and the stage serves
   the *previous* boundary's rows — silently, because they are valid bytes, just the wrong cells for a boundary
   that moved.  This is the one hazard with no runtime symptom, so make it structural: the slide calls the bump,
   and a `LLAMA_KV_STAGE_DEBUG` line prints `capture invalidated` beside it.

`LLAMA_KV_STAGE_VERIFY=1` is the oracle: every staged row is read back from the region and compared byte-for-byte
at fill time, and a mismatch counts (`bad=`) at teardown.  It costs a second pass, so never time that arm — the
`LLAMA_KV_POOL_VERIFY` precedent.

### §6.2 Hazards that must fail loudly, never silently

- the mirror cannot be allocated (pinned RAM) → decline staging, keep today's path, one WARN;
- a slot cannot be allocated (VRAM) → same;
- the selected kernel is not the MMA family → `n_stage = 0` (today's path), one INFO line at `-lv 4`;
- a Meta (`-sm tensor`) device → declined in S2 (per-child regions, per-child launches; the Meta fan-out is the
  `ggml_backend_meta_kv_region_grow` precedent and is a follow-up, not a shortcut).

---

## §7 Correctness and coherence — checked at EVERY phase, not at the end

This change touches a kernel family every model in the delivery uses (MMA FA), a memory provider, the graph seam
and a buffer's tensor-path entry points.  So the verification is a **ladder with a gate per phase**, and each
phase must leave the tree *strictly no worse* than the previous one.  A phase that cannot show its row does not
advance.

### §7.1 The three invariants every phase re-checks

| tag | invariant | instrument | why it catches this class |
|---|---|---|---|
| **C1** | **the default (non-windowed) path is untouched** | same-seed `-n 20` greedy text vs a build of the previous phase, **plus** `scripts/gate-prefill-logits.sh` on the *default* arm | S0/S2 edit a kernel every run executes; a wrong `n_stage` default or a hoisted pointer that is `nullptr` in the default arm shows up here and nowhere else |
| **C2** | **the windowed path is EXACTLY equal, not merely close** | `scripts/gate-prefill-logits.sh --ab "LLAMA_KV_STAGE=0"` → **mean KLD 0.000000**, same-top-p 100 % | the transport is a byte copy, so the *only* correct reading is exact-fallback; anything else is a wrong address, which no text arm at `-n 64` reliably sees (`TODO` #412) |
| **C3** | **the mechanism REALLY ran** (non-vacuity) | `-lv 4` census: `staged X/Y cells per layer, fills F, waits W, bad 0`, and `F ≈ n_kv_layers x steps`; the `LLAMA_KV_STAGE=0` arm must read `staged 0, fills 0` | two arms that both declined read identical text, which is why C2 alone is not evidence — the `gate-prefill-logits` `--ab` habit the delivery already has |

Long generations (`-n > 200`) are **never** a text oracle on this box: eight identical runs land in four basins
(`TODO` #412).  Every text claim goes through `scripts/textbasin.sh`, and `-n 20` is the exact anchor.

### §7.2 The ladder — one gate per phase

| phase | what it adds | **must hold before the next phase** |
|---|---|---|
| **S0** plumbing, `n_stage` always 0 | 3 kernel params, a registry lookup that always misses | C1 on the default arm **and** on the windowed arm (`--kv-window 8192`), `-n 20` text identical to the pre-S0 build; `GGML_CUDA_FA_WMMA_256=0` (the tile family, i.e. the arm that must **not** have changed) identical too; a build of `GGML_HIP_NO_VMM=ON` still links (`scripts/check-shlib-symbols.sh`, `MANIFESTS.md` gate 40 — a header-declared function behind an asymmetric guard is this class) |
| **S1** the `thp` mirror, allocated and filled but never read | C1 unchanged; the mirror's byte-compare against the region reads **0 mismatches** at every slide (`LLAMA_KV_STAGE_DEBUG=1 --verify`); pinned-RAM accounting is visible; `scripts/check-windows-portability.sh` is green (the `mmap`/`madvise` region must be `#if defined(__linux__)`-excluded — reuse `pool_mmap_thp_alloc`'s shape, do not re-derive it) |
| **S2** the ring and the prefetch (the win) | **C1 + C2 + C3**, and then the correctness-by-construction arms below (park/defrag, state save/restore, prompt-cache shift, the pool arm) before any number is quoted.  **Also before any slot code: the §2.3 capture test** — a captured decode step must either carry the fill sequence legally (then prove the re-capture-on-slide path) or the windowed KV must decline capture with a WARN; a capture that silently holds a stale `n_stage` is the one defect with no symptom |
| **S3** prefill through the same ring | C1 + C2 + C3 with a **prefill-shaped** prompt (the `--kv-window` prefill arm); `scripts/gate-prefill-logits.sh`'s default arm still 0.000000; `scripts/gate-spec-purity.sh` if a speculator is on the shape (the band kernel's decode/verify split is what it owns) |
| **S4** the mirror removal / lead unmapped | **the full release ladder** — it stops being a `wip/` experiment: `scripts/validate-set.sh`, `scripts/gate-kv-residency.sh`, `scripts/gate-prefill-logits.sh`, `scripts/gate-kv-admit.sh`, `scripts/check-offline-tests.sh` (gate 49: the delivery's four tests plus upstream's `ctest` on a CPU-only build — a runtime policy change reaches them), the `all` build at the tip and `scripts/check-gpu-faults.sh` on its log |

### §7.3 The correctness-by-construction arms S2 owes (the ways to be silently wrong)

Each of these is a *state* the ring may be in, and each needs an arm that really reaches it:

| arm | how it reaches the hazard | pass |
|---|---|---|
| **park / defrag** | two requests over a long common prefix on a **server** so `llama_kv_park` moves cells whose range includes the lead (`block 0012`'s park reaches block 14 — the one closure edge) | the answer of the second request is unchanged from the pre-S2 build, and `bad=0` (`LLAMA_KV_STAGE_VERIFY=1`) |
| **state save / restore** | `llama-cli` state save then load at the same seed (`scripts/gate-state-pipe.sh` is the owner of this class) | identical continuation text |
| **context shift / `seq_rm`** | a `--context-shift` server run, or `gate-ckpt-reuse.sh` | `bad=0` and the text matches the no-stage arm |
| **the pool arm** (`--kv-attendance-pool on`, qwen4exp) | the pool **declines while a window is active**, so the two are still mutually exclusive — assert it, do not assume it | the pool's own gate (`gate-kv-residency.sh`) unchanged |
| **a slide** (`grow_cells` moving the boundary) | a run that crosses several `LLAMA_KV_REGION_UNIT_MIB` boundaries, i.e. any run past ~8 k cells | `fills` continue after each slide and `bad=0`; the wrapped layer-0 fill being short is *safe* (§2.2) — prove it by reading one step at a slide with `--verify` |
| **a refused fill** | `LLAMA_KV_STAGE_MIRROR_FAULT=1` (a test hook) | staging **declines** (one WARN), `n_stage = 0`, the run completes on today's path and the text is C1-identical — never an abort, never a hole |
| **`-sm tensor`** (declined in S2) | a 3-device `-sm tensor` windowed run | `staged 0 cells` and today's numbers: the refusal must be visible, not silent |

### §7.4 The numbers, and the arms that make them readable

| # | arm | pass |
|---|---|---|
| 4 | 21 k / 63 k / 136 k, `--kv-window 8192`, interleaved, two runs each | 63 k decode 15.3 → **≥ 26 t/s** (the study's estimate is ~30); 136 k 9.00 → ≥ 12; 21 k 25.5 → ~30.  Record **ms/step and spilled GiB/step**, not just t/s — a uniform shift is invisible to text |
| 5 | prefill | the window's −3.0 % must not grow; S3 should shrink it |
| 6 | `LLAMA_KV_STAGE=0` | reproduces today's numbers within run noise — the arm that proves nothing else moved |
| 7 | RAM | `free`/`meminfo` shows the mirror, and the creation-time clamp WARN names **spill + mirror** |
| 8 | neighbours' gates | `scripts/gate-kv-residency.sh` (window + pool), `scripts/gate-prefill-logits.sh` (default arm), `scripts/gate-moe-promise.sh` + `gate-host-pool.sh` if a fusion/placement predicate moves, `scripts/validate-set.sh` once it becomes a patch |

### §7.4b What a phase is judged on: exactness, rate, and the CONTEXT CEILING (amended 2026-12-03)

The table above judges a phase on rate.  That is one axis of three, and on a shape where the rate win is small it
is the wrong one to lead with.  **The win this campaign exists for is VRAM: a very large per-slot KV without the
VRAM bill, so the context ceiling moves from device memory to system memory and the VRAM freed goes to the expert
arena.**  The maintainer's framing (2026-12-03), recorded here as a criterion so a rate-neutral result is not read
as a neutral one:

| axis | what it means | instrument |
|---|---|---|
| **exactness** | C1/C2/C3 — the bytes are identical and the mechanism ran | the gates in §7.2 |
| **rate** | prefill and decode t/s at the depths the shape actually runs | `-n 20`/`-n 32` arms, per ubatch |
| **ceiling / VRAM** | the context that FITS, and the VRAM the KV stops taking (which the arena then receives) | the slab/arena/residency lines at a large `-c`, windowed vs resident |

Measured for the ceiling axis (`PROGRESS.md` §S3.3, 1 M cells, one R9700): a window of 8 192 cells runs a 1 M-cell
context for **~118 MiB** of VRAM and keeps the expert arena at 19.1 GiB (decode 37.6 t/s), where the resident
configuration is refused its memory request and collapses to a 4.6 GiB arena (17.6 t/s).  A model whose staged
window holds rate to a few percent at a *small* window is therefore the campaign's best case, not its weakest —
and it **inverts the shipped advice**, which is to set a large window/pool so that spilling does not hurt.
The axis does not apply to a UMA/GTT deployment (one memory tier; nothing to win back).

Do **not** run any of these in parallel (`AGENTS.md` rule 7), and use `ROCBLAS_USE_HIPBLASLT=0` on any
fresh-process A/B (`INVARIANTS.md` §44).  A gate another change makes vacuous (a switch that no longer reaches
the code) is called out in its own header — do not simplify a gate to the arm that passes.

### §7.5 What must NOT be touched by any phase

Named so the reviewer can check the diff, not the story: the pool's page tables and `kv_pool_drop`, the draft KV
window (`--spec-draft-kv-window`), the scheduler's staged transport (`stage_upload`/`stage_buffer`) and the
expert cache's ring, `common/fit.cpp`'s existing charges (S2 **adds** a charge, it does not move one), and any
non-MMA FA family.  A diff that reaches any of these is out of scope for this campaign and needs its own arm.

---

## §8 The configuration surface (the second half of the goal)

### §8.1 What is there now

Three **options** (`--kv-window`, `--kv-attendance-pool` + its `--kv-region-pool` alias, `--spec-draft-kv-window`),
six **end-user env vars** (`LLAMA_ARG_KV_WINDOW`, `LLAMA_KV_RESIDENT_CELLS`, `LLAMA_KV_SPILL_RAM_PCT`,
`LLAMA_KV_POOL_MIRROR_UNIT_MIB`, `LLAMA_KV_N_PAD_PREFILL`, `_FROM`, `LLAMA_KV_N_PAD_MIN`) and **sixteen**
diagnostics/kill-switches (`ENVIRONMENT.md`/`DIAGNOSTIC.md` §17.0-17.2).  Two mechanisms (`window`, `pool`) with a
hand-made choice, and `--kv-window`'s unit is **cells**, whose meaning the user has to discover from a WARN line.

### §8.2 The target surface (the study's §5, kept)

| knob | form | what it means |
|---|---|---|
| `--kv-resident-mib N` | **new, primary** | *"keep N MiB of this cache's own cells on the device; the rest streams."*  Converted by the cache with its own cell bytes (which it already computes and prints), floored to the ubatch, capped at the context.  `auto` = `--fit` decides. |
| `--kv-window N` | kept | the precise cell form; `auto` = `--fit`.  No existing invocation changes meaning. |
| `--kv-resident-mib-decode N` | **new, optional** | the post-prefill phase budget (`--fit` already computes the pair; the fit's answer becomes reusable as an option). |
| `--kv-attendance-pool on\|off` | kept, default off | but the *choice* comes from the budget rule: **window when the KV fits the budget, pool when it does not** (a tensor split or `on` overrides).  The legacy numeric/`auto` value stays accepted-and-ignored. |
| `--kv-region-pool` | **retire** | a pure alias for a name nobody reads any more; drop it at the same amendment (a `test-arg-parser` row changes). |
| the staging ring | **default ON when a window is active**, no knob | kill switch `LLAMA_KV_STAGE=0` in `DIAGNOSTIC.md` §17.0 (per the default-on policy: an env var exists to *disable* a beneficial feature). |

### §8.3 Where the simplification actually comes from

The knob count is a symptom; the cause is that **the spill lives inside the KV's own VA, which forces the whole
flip/quarantine/canary apparatus.**  Once the authority moves out of the VA (S4) the following become *dead code*,
not documented knobs:

| today | after S4 |
|---|---|
| `LLAMA_KV_REGION_QUARANTINE` (a correctness-critical hold, "without it a spilled KV is silently wrong") | gone — nothing is flipped |
| `LLAMA_KV_REGION_CANARY`, `_TRACE`, `_DEBUG`'s flip verify, `_DUMP`, `GGML_CUDA_VMM_REGION_SELFTEST`'s host-mapping arm | gone |
| `LLAMA_KV_REGION_UNIT_MIB`, `_MAP_MAX_MIB` (both about the mapping grid) | gone |
| `LLAMA_KV_REGION_SPILL_SKIP` (a bisect tool for the mixed-backing hazard) | gone |
| `vmm_remap` / `ensure_span`'s host branch / `vmm_ensure_dev_stage` / the whole-partial-flip refusals | gone |
| `LLAMA_KV_SPILL_RAM_PCT` | **stays** (a real budget), and it now covers one copy instead of two |

That is ~8 diagnostics and a few hundred lines of hazard-hardened code replaced by "the spill is a pinned buffer
with a byte counter".  **This is the real simplification** — the campaign's `F4` ("one mechanism vs two") and the
maintainer's "KV pool vs KV window" complaint both come from the same root: the mechanism was welded to a
same-VA constraint that the transport does not need.

---

## §9 Open questions for the implementation session

1. **`n_slots` default.**  §1.3 says 2 is enough at 63 k on this link.  A 1-slot arm is impossible (no overlap);
   3 buys slack for the 136 k case and costs another `S/16` of VRAM.  Measure 2 vs 3 at 136 k before choosing.
2. **Longer runs (`-n 512`).**  `TODO` #412: eight identical runs of a long generation land in four basins, so
   every long text claim goes through `scripts/textbasin.sh`.  The KLD arm is the strong one — use it first.
3. **The `llama-server` arm.**  A server rebuilds its graph per batch and may revisit layers; the declare hook is
   per graph build, so it should be fine, but the `j` counter must reset per `graph_compute`.  Verify with
   `gate-kv-residency.sh`'s forced-miss arms before claiming a server win.  Out of S2's scope.
4. **`-sm tensor`.**  Declined in S2 (§6.2).  The fan-out precedent is `ggml_backend_meta_kv_region_grow`
   (`src/llama-kv-region.cpp:906`); per-child stage rings double the VRAM cost of the ring because each child
   keeps its own share of the lead — measure before promising it.
5. **The pool (`--kv-attendance-pool`) does not get the pipe in S2.**  The pool is qwen4exp-trunk-only and its
   fills are indexed-page DMAs inside a resolve node, not a prefix.  The study's `S3` (paged prefill) is what
   would make the pool cheap; the window is the mechanism that covers dense/MoE, which is the measured −45.7 %.
6. **`--fit`.**  It must charge the ring to VRAM and the mirror to host RAM, or a fit-approved window will OOM at
   the first slide.  `common/fit.cpp` is where the spill is already charged.
7. **The calibration constant** (study `F2`): with a fill path the honest number is the *copy-engine* rate
   (55.8 GB/s), not the in-place read (15-16 GB/s calibrated).  Any cost message the amendment prints should
   quote the transport it will actually use.

---

## §10 Reproduction

```bash
# build (canonical tree)
cd ~/llama.cpp && ~/bin/build-llama-rocm

# baseline (§1.1) — prompt = prompts/prose-rdna-boosts.txt repeated 12x = 63 015 tokens
for i in $(seq 12); do cat <repo>/prompts/prose-rdna-boosts.txt; done > /tmp/prose12.txt
M=/llm/models/Qwen3.8/27B/Q4_K_XL/Qwen3.8-27B-UD-Q4_K_XL.gguf
for W in 0 8192; do
  HIP_VISIBLE_DEVICES=0 ./build-rocm/bin/llama-cli -m $M -ngl 99 -fa on -ctk q8_0 -ctv q8_0 \
    -c 131072 -n 64 -f /tmp/prose12.txt --kv-window $W --temp 0 --seed 42 \
    --no-display-prompt --single-turn
done
#   no -lv on a rate arm; -lv 4 only for the mechanism lines

# the kernel family (§1.4): GGML_CUDA_FA_WMMA_256=0 forces the tile family
GGML_CUDA_FA_WMMA_256=0 HIP_VISIBLE_DEVICES=0 …   # prefill 1072.5 -> 592.1, decode 28.1 -> 26.3

# the probes
cd <repo>/archive/work/adaptive-kv-stream-comparison/probes
hipcc --offload-arch=gfx1201 -O3 -o allocprobe allocprobe.cpp && HIP_VISIBLE_DEVICES=0 ./allocprobe -m 256
hipcc --offload-arch=gfx1201 -O3 -o concprobe  concprobe.cpp  && HIP_VISIBLE_DEVICES=0 ./concprobe
hipcc --offload-arch=gfx1201 -O3 -o remapprobe remapprobe.cpp && HIP_VISIBLE_DEVICES=0 ./remapprobe
```

`probes/concprobe.cpp` prints its "alone" column after a single warm pass, so those cells read low (35-51 GB/s);
the two-pass figures in §1.2 come from `allocprobe`.  The **concurrent** column is the load-bearing one and is
reproducible across both probes.
