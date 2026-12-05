# Unified host-side buffer/memory management (H2D/D2H + weight loading)

**One sentence:** the delivery allocates host-side memory **four different ways** — the driver's pinned pool
(`hipHostMalloc`), a `malloc`'d CPU-buft staging block, an anonymous `mmap` + `MADV_HUGEPAGE` + `mlock` range
registered with `hipHostRegister`, and a VMM `cuMemCreate(HOST)` mapping — and the choice of shape has been
measured to change **decode throughput by 50 %** on a path that never touches those buffers
(`archive/work/adaptive-kv-stream-comparison` `PROGRESS.md` §S3.9).  This campaign makes the shape a **first-class,
single allocator**, so that a caller asks for "host memory the device can read" and gets one policy; the only
variable left is the *disk → RAM transport*.

**Status: OPEN (new, 2026-12-03).**  Nothing implemented, nothing in `patches/`, no block proposed, no `TODO`
handle taken.  Its `-wip` numbering is its own track (`AGENTS.md` → *Revisions*).

> **U1 is ANSWERED (2026-12-05, [`PROGRESS.md`](PROGRESS.md) 261205.001).**  Own the pages AND keep the async
> upload **works in the shipping windowed configuration (`-lm dio`): 15.1 t/s, the healthy rate, with a 3.30 s
> load against the no-ring arm's 4.35 s** — and it does **not** work under a buffered `-lm none` read, where every
> async shape reads 10.8-10.9 and only *blocking* uploads recover 15.1.  The variable that separates the two is the
> **provenance of the slot page**: a CPU-written page used as the source of an asynchronous H2D copy keeps the
> penalty (`-lm dio` + a userspace bounce into the same registered slot reads 12.2, against 15.1 when the device
> wrote it).  So §0's attribution to "the loader's host staging allocation" is **wrong** — the shape is a real
> second axis (driver pool 10.9 < pageable 13.1 < owned 15.1 under `-lm dio`) but the *first* axis is the
> submission/`pread` shape.  U1's promotion candidate is therefore narrow and specific: a block-`0012` amendment
> enabling `LLAMA_LOAD_RING=owned` for the windowed `-lm dio` path only (maintainer's decision).

---

## 0. Why this exists (the measurement it grew out of)

The `adaptive-kv-stream-comparison` campaign found that its staged-window decode win (24.7 t/s against 15.3) was
destroyed in the load modes that pair with the model being read into host buffers rather than mapped (16.5 t/s),
and that the *entire* difference was attributed to the loader's host staging allocation — not the ring, not the
attention read, not the load mode as a name.  With a 40-line arm (`LLAMA_LOAD_ANON_MLOCK`, in
`archive/work/adaptive-kv-stream-comparison`'s fork tip) every load mode reads 24.7 t/s and the copy engine's overlap with
compute returns from 62.7 % to 86.5 %.

**That arm changed TWO things at once** (the staging pages *and* it dropped the async-upload ring, because the ring
was allocated from the driver's pool).  [`PROGRESS.md`](PROGRESS.md) 261205.001 separates them, and only one of the
two is the defect: **the async submission over a CPU-written host page**, not the allocation's shape.  Read that
entry before acting on any of the numbers below; §0's attribution stands corrected there and the campaign's design
(U3-U5) keeps its other reasons but not this one.

Read, in this order, and do not re-derive:

1. `../../archive/work/adaptive-kv-stream-comparison/PROGRESS.md` **§S3.9** — the load-mode matrix (7 modes), the exactness
   hashes, the overlap measurement, and the list of what is **not** established.
2. `../../archive/work/adaptive-kv-stream-comparison/PROGRESS.md` §S3.7 and §S3.8 — the two passes that localised it: which
   premises are already excluded (the model buffers' placement via `LLAMA_DEVICE_INPUT=1`; the process's whole
   page fingerprint: RSS / `VmLck` / `VmPin` / THP / GTT / VRAM) and the engine-level instrument
   (`../../archive/work/adaptive-kv-stream-comparison/lm/overlap.py`).
3. `../../archive/work/adaptive-kv-stream-comparison/HANDOVER-LOADMODE.md` — the ladder as it was briefed, and the maintainer's
   decision that the wider question is **its own campaign** (2026-12-03), with this campaign's arm as the seed.
4. **§8 below, the angle issue #434 added (2026-12-05)**: the same shape question in the *latency-bound* regime (a
   few KiB per decoded token, per hosted layer) instead of the bulk one, the **D2H read direction**, which has no
   shape policy at all today, and the platform line (a Windows HIP small copy costs 40-70 us against ~1 us here).

**The seed implementation is not the design.**  It is the smallest change that proved the lever: the non-mmap
load modes read each tensor into an anon+THP+`mlock` block we own, and it **gives up the async-upload ring**
(the ring needs a device-accessible pinned buffer, i.e. the driver's pool).  Expanding it into a general policy —
one allocator API, every user migrated, the load-time overlap kept — is this campaign.

## 1. What the tree does today (the census to unify)

| site | shape today | notes |
|---|---|---|
| `src/llama-model-loader.cpp` — per-tensor staging buffer | CPU buft (`malloc`), resized per tensor | the `dio`/sync path; **the S3.9 arm replaces it** |
| `src/llama-model-loader.cpp` — async-upload ring | `hipHostMalloc` via `ggml_backend_dev_host_buffer_type` | the `none`/`dio` chunked path; `LLAMA_LOAD_STAGE_MB` sizes it |
| `ggml/src/ggml-cuda/ggml-cuda.cu` — `ggml_backend_cuda_host_buffer_type` | `hipHostMalloc` | the model's `ROCm_Host` tensors (the input layer's 682 MiB on the 27B) |
| `ggml/src/ggml-cuda/ggml-cuda.cu` — pinned upload cache | `hipHostMalloc`, grow-only | the comment records **2.2 s alloc + 1.1 s free of a ~10 s load** on gfx1201: allocation *cost* is part of the question |
| `ggml/src/ggml-cuda/ggml-cuda.cu` — async input ring, pin chunk | `hipHostMalloc` | small, per-device, hot-path bounce buffers; the ring also SNAPSHOTS a host source at issue, which is a scheduler contract (§8.3) |
| `ggml/src/ggml-cuda/ggml-cuda.cu` — the async **D2H read** (`get_tensor_async`, and the `set_tensor_async` tail outside the ring window) | **none** — a bare `cudaMemcpyAsync`, no bounce, no residency rule | the one site where a *pageable* destination is the DEFAULT (the CPU buft is `malloc`); its synchronous neighbours have bounced through the pin chunk since `GGML_CUDA_BOUNCE_MIN` (§8.2, U7) |
| `ggml/src/ggml-cuda/ggml-cuda.cu` — KV **pool mirror** (`block 0015`) | page-aligned `mmap` reservation, prefix pinned with `cudaHostRegister`, grown on demand | already the target shape, with the "why not `ROCm_Host`" reasoning and the TODO #123 growth rule written down |
| `ggml/src/ggml-cuda/ggml-cuda.cu` — the **stage mirror** (`block 0014`'s campaign) | `mmap` + `MADV_HUGEPAGE` + `mlock` + `cudaHostRegister` | the S3.9 arm's shape; `LLAMA_KV_STAGE_HOSTALLOC=1` is its A/B against the driver pool |
| `ggml/src/ggml-cuda/moe-expert-cache.cu` — host-expert pool | `pool_mmap_thp_alloc` / `pool_mmap_thp_pin` | the oldest instance of the target shape |
| `ggml/src/ggml-cuda/ggml-cuda-vmm-region.cu` — KV **spill** | VMM `cuMemCreate(CU_MEM_LOCATION_TYPE_HOST)` | measured **30.3 GB/s while compute runs** against 55.7 for pinned (DESIGN §1.2) — the one shape that is *known* to be worse, and it is worse for a different reason (not CPU addressable) |
| `src/llama-lazy-reader.cpp` + `src/llama-loader-mlock.cpp` | `pread` into destinations owned by others; `mlock_ranges` over the mapping, with the `-lme` hole rule | the lazy path is the largest untested consumer |
| `src/llama-expert-gtt.cpp` | records that `cudaHostRegister` **alone does not pin** an `mmap` range (probe 16) | the prior art that made the seed arm use `mlock` too |

So the pattern already exists **four times** under three names; the campaign is to name it once.

## 2. Scope

**In scope**

1. **One allocator API** for host-side memory (`owned`, `device-accessible`, `locked`, `page-aligned`,
   `growable`), with one implementation of each combination, replacing the per-site copies.
2. **The load-time overlap** — the S3.9 arm drops the async-upload ring to avoid the driver's pool; the
   delivery shape must keep the async upload with **our** buffers registered (`hipHostRegister`), and the
   load-time cost of each shape must be **measured** (a 17.5 GB read; the pinned-upload-cache comment already
   quotes 3.3 s of a ~10 s load as `hipHostMalloc` overhead).
3. **The migration of every site in §1's table**, one arm each, with the site's own gate.  A site that cannot
   move says *why*, in the same record (the KV spill already has its reason: it is not CPU addressable).
4. **The naming/typing question**: `ROCm_Host` (`is_host`) vs the KV mirror's DEVICE-buffer-type-with-host-
   backing, and how the scheduler's placement rules react to each (`block 0015`'s §5 reasoning is the precedent).
5. **The lazy loader** — its on-demand tables, residency tracking, and the `-lme` hole rule.

**Out of scope**

* Any change to `--load-mode`'s *semantics* (`none`/`dio`/`buffered`/`mlock` still name how bytes come off disk);
  this campaign makes the *transport* below them invariant, it does not add modes.
* The KV window's mechanism, its ring, or its knobs (that is `adaptive-kv-stream-comparison`).
* The VMM/device-side allocators (`cuMemCreate` for VRAM, the arena, the slabs).
* Non-AMD backends: keep them consistent, do not tune or validate them (`AGENTS.md` → scope policy).

## 3. Work items, in the order I would spend the time

| # | item | why it is first/later | gate / evidence it needs |
|---|---|---|---|
| **U1** | **Keep the async upload, own the pages**: the loader's ring allocated as anon+THP+`mlock` + `hipHostRegister` | **the deciding experiment** — it is the one thing that says whether "one allocator" is real or whether the driver's pool is unusable in some process states | **DONE 2026-12-05 — PASSES under `-lm dio` (15.1 t/s, load 3.30 s against 4.35 s with no ring), FAILS under buffered `-lm none` (10.9); the separating variable is the slot page's provenance** (`PROGRESS.md` 261205.001) |
| **U2** | **Load wall-time**: each shape on a 17.5 GB read, `llama-bench`-free (time the loader), 2 runs | the arm's known cost; a shape that fixes decode and doubles load may still be the right trade *if measured* | **`-lm dio` measured 3x each:** owned 3.30, pool 3.33, pageable 3.88, blocking 3.89, no-ring 4.35, `mmap` 1.91 s.  Buffered (`-lm none`) per shape still owed (`PROGRESS.md` 261205.001 owed item 3) |
| **U3** | **The allocator itself** (API + one implementation), with the two existing in-tree users migrated first (pool mirror, stage mirror) — they are the reference behaviour | migrating our own two users proves the API before it touches the loader | text identity + the owning blocks' gates (`gate-kv-residency.sh`, the campaign's exactness arms) |
| **U4** | **`ggml_backend_cuda_host_buffer_type`** (the model's `ROCm_Host` tensors) | `LLAMA_DEVICE_INPUT=1` shows the 682 MiB input buffer is *not* the load-mode lever, so this is about consistency and cost, not about the 50 % | `gate-prefill-logits.sh`, same-seed text, and the MTP four axes if it moves placement |
| **U5** | **The lazy reader** (`--lazy-mode`, `mlock_ranges`, the `-lme` hole) | the biggest surface and the least measured; it owns residency decisions the others do not | `gate-host-read-transport.sh` (`mlock-hole`/`mlock-nohole`), `gate-lora-fusion.sh`-style text identity, the lazy-mode arms of `s3/README.md`'s recipe |
| **U6** | **The census as a check**: a script that fails when a new host allocation appears outside the allocator | the only way "unified" stays true | a `scripts/check-*.sh`-shaped check, wired into `validate-set.sh` only when this lands |
| **U7** | **The read direction and the snapshot contract** (§8): give `get_tensor_async` a shape policy (bounce, or a pinned destination) and make "the host source is copied when `set_tensor_async` returns" expressible in the interface, so the scheduler stops draining the split backend once per host input | it is the half the campaign's own census did not have, and U1 re-shapes the very ring whose contract nobody can state today | the `-ncmoe` / host-expert decode arm (a full drain per split is the cost today) plus a text-hash identity; the face is a rate pair, never text alone |

**U1 is the gate on the campaign's own thesis**; U3/U5 are where the work actually is.  Nothing here touches
`patches/` until the maintainer decides the block shape (see §7).

## 4. The measurement recipe this campaign inherits (mandatory)

The load-mode question is a *rate* question on a **dense 27B at depth**, and it has been wrong three times in the
source campaign before the pins were right.  Reuse, do not re-invent:

```bash
# the harness the finding was made with: one arm, one process, /proc + sysfs sampling
cd ~/llama-cpp-rdna-boosts/archive/work/adaptive-kv-stream-comparison/lm
./probe.sh <name> -lm none            # + LLAMA_LOAD_ANON_MLOCK=1 for the arm
python3 overlap.py <kernel.csv> <copy.csv>    # the engine-level point: 86 % hidden or it is not fixed
```

Pins: `HIP_VISIBLE_DEVICES`, one arm at a time, **no `-lv` on a rate arm**, two runs within 2 %, `-n 64` at
63 015 tokens for the dense 27B, and `ROCBLAS_USE_HIPBLASLT=0` for a fresh-process A/B.  For the Flash-Next MoE
shape add the source campaign's six pins (`s3/README.md`) — the heatmap sidecar `chmod 444` among them.

**A rate is not the claim** for any arm that changes what bytes reach the GPU: the text hash (`sha=d9abefe5f103`
at the seed/`-n 64` used throughout §S3.9) and, where a kernel sees different data, `gate-prefill-logits.sh`
(KLD 0.000000 is the exact-fallback standard).

## 5. What "done" looks like

1. Every host allocation in the delivery goes through **one** documented API, and the census check (U6) holds.
2. Every load mode reads the same rate on the staged-window A/B (the §S3.9 matrix), with the async upload **kept**
   — the U1 result says this is achievable for `-lm dio` and that a buffered mode must either block its uploads or
   accept the loss; the delivery must not ship a mode that silently reads 28 % slower.
3. The load wall-time per shape is recorded, and the delivery's default is the shape that wins the trade.
4. Each migrated site carries its own gate line, and any site that did **not** migrate has its reason written
   where the site is (the KV spill is the precedent).
5. A `DIAGNOSTIC.md`/`ENVIRONMENT.md` row for anything the shape exposes, with its default and class.

**Not a done criterion any more:** "the shape is why the staged decode moves" — measured false on 2026-12-05
(`PROGRESS.md` 261205.001).  One allocator is still worth having (load cost, one census, one place to lock and
release), but it is not the defect's fix and must not be sold as one.

## 6. Hazards already known (do not re-learn them)

* **A CPU-written host page used as the source of an asynchronous H2D copy is itself a lever** (measured
  2026-12-05, `PROGRESS.md` 261205.001): under `-lm dio` an owned registered ring reads 15.1 t/s when the device
  wrote the slot and 12.2 when a userspace `memcpy` did, with no other difference.  A **buffered** `pread` makes
  the kernel write every slot page, which is why `-lm none` is at the saturated end (10.8-10.9) for every host
  shape while `dio` orders them 10.9 (driver pool) < 13.1 (pageable) < 15.1 (owned).  Any arm that changes the
  read path and the allocation path at once (the r421 seed did) cannot attribute its result to either.
* **The cause is not named.**  Every HIP API and driver-ioctl call *count* is identical between the healthy and
  the crippled process (`PROGRESS.md` §S3.8), and this box exposes no KFD `evicted_ms`, so the mechanism below
  the call line is open — now open one level down (page provenance), which is progress, not an answer.  A
  unification argument should keep looking for it; do not let a working lever stop the search (`AGENTS.md` rule 13
  is the same rule).
* **`hipHostRegister` is not a pin** on ROCm (rocm-systems #14771 — a registered range is a GUP/userptr BO), so
  "owned + registered" is not the same as "locked": the shape needs `mlock` too, and `src/llama-expert-gtt.cpp`
  records the same finding from an earlier probe.
* **A VMM host-location mapping is not CPU addressable** (block 0015's mirror comment: measured with
  `hostmap-hazard-probe.cc --cpu-store`), which is why the KV spill cannot simply join the unified shape.
* **Registered *file-backed* `MAP_SHARED`** ranges are re-read from disk after `MADV_PAGEOUT` (#14771).  Do not
  register a mapping of the GGUF and call it pinned.
* **`hipHostMalloc` is not free**: 2.2 s allocate + 1.1 s free of a ~10 s load on gfx1201 (the pinned-upload-cache
  comment), so a shape change is a *load-time* change as well as a decode-time one.
* An allocation change is invisible to a coherence run: a shift here moves rates, not text, so quote a rate pair
  or the overlap point, never "the text is fine" alone.

## 7. Governance

* **The promotion TARGET is decided; the cut is not.**  The maintainer confirmed on 2026-12-05 that the owned ring
  ships for the **windowed `-lm dio` path only** (`LLAMA_LOAD_RING=owned`), recorded in
  [`PROGRESS.md`](PROGRESS.md) — and that nothing is cut or applied until the campaign's investigations conclude
  (the mechanism, the gfx1100/gfx1151/x16 arms, the buffered load times).  When it lands it is a `patches/` change
  folded into **block `0012`** (no new block number) whose hunks also touch files `0000`/`0001` own — permitted by
  the LAYER model — and the block-boundary call stays the maintainer's, never a gate outcome (`AGENTS.md` →
  *ALWAYS ask before creating a new delivery patch block*).
* The seed arm is **the maintainer's own proposal** (recorded in `HANDOVER-LOADMODE.md` §4 and §S3.9), so there
  is no external credit owed for it; if a future arm folds in a contributor's diff, `CONTRIBUTORS.md` applies as
  usual.
* The seed lives on the fork's `wip/adaptive-kv-stage` branch and the delivery's `wip/adaptive-kv-stage` record
  branch; **do not apply it to the fork's `rdna-boosts` or to `patches/`** from here.
* A default-on feature is on by default (`AGENTS.md` → *Default-on policy*): if the shape wins, it ships on with
  one kill switch, not behind an opt-in.

## 8. Angle added by issue #434 (2026-12-05): the latency-bound regime, the read direction, and the platform line

Issue #434 is a Windows HIP report against r421 (RX 7900 XTX, gfx1100) that offers a two-knob patch: register pinned
host ranges and do a small copy with a **kernel through the device alias** instead of a DMA copy (`GGML_CUDA_ZC`), plus
three scheduler bits (`GGML_SCHED_FASTXFER`: skip 0-byte split inputs, fence instead of a full backend sync, batch a
CPU split's D2H inputs).  Measured here on gfx1201 / ROCm 10.2.0 (1 x R9700, 2026-12-05):

| measurement (the size is in the row: 4 KiB is the round-trip/enqueue arm, 16 KiB the shape arm) | this box | the reporter's (Windows, gfx1100) |
|---|---|---|
| one CPU-layer round trip: H2D + a small kernel + D2H, synced per iteration | **28.8 us** with DMA copies, 32.0 us with copy kernels through the alias, 27.9 us with no transfer | 331 us / 245 us / 232 us |
| the marginal cost of the transfer alone | **0.98 us** (DMA) vs 4.14 us (copy kernel), 4 KiB | ~33 us per copy (40-70 us in their first measurement) |
| two copies enqueued back to back, one sync at the end, 4 KiB | 5.9 us (DMA) vs 11.7 us (kernel) | not separable in their numbers |
| D2H, destination PINNED | **20.6 us** | |
| D2H, destination PAGEABLE (`malloc`, i.e. the CPU buft) | **31.9 us** (+11.3) | |
| D2H batched: 16 copies into pinned slots, ONE sync, then 16 host memcpys | **5.0 us per copy** | |
| H2D, source pageable vs pinned | 19.5 vs 18.9 us (neutral) | |

The reporter's diagnosis is right and the shape their patch names is not the one that transfers: on Linux the copy
engine is the cheapest transport for a small copy and their kernel copy is a ~4x regression, while the cost that DOES
transfer is the **host-memory shape of the destination** (pageable 31.9 us against pinned 20.6) and the per-copy
**overlap** question this campaign already owns.  Their 40-70 us is the same physical thing at Windows' price.

Three things this adds.  None of them changes the rung order (U1 is still the deciding experiment):

1. **A second regime, with its own cost curve.**  §0's measurement is a *rate* question (17.5 GB off disk, a 63k
   staged window).  #434 is a *latency* question: a handful of KiB each way, per decoded token, per hosted layer,
   where per-copy overhead and the destination's residency dominate and bandwidth does not matter.  A shape that wins
   the bulk number can lose this one (the seed arm's dropped ring is exactly that case), so an arm has to name the
   regime it was measured in.
2. **A gap in §1's census: the D2H READ direction has no shape policy at all.**  `ggml_backend_cuda_get_tensor_async`
   (the prefetch a CPU split's input arrives through) is a bare `cudaMemcpyAsync`, with no bounce and no residency
   rule, while the synchronous neighbours (`ggml_backend_cuda_buffer_get_tensor`, `ggml_cuda_rows_to_host` with
   `sync = true`) have bounced through the per-device pin chunk since `GGML_CUDA_BOUNCE_MIN`.  It is the one site in
   the tree where a pageable destination is the DEFAULT, so it is where the +11.3 us above is paid.  U7.
3. **A platform axis, and a contract U1 must preserve.**
   * `hipHostMalloc`, `hipHostRegister` and the copy engine do not cost the same on Windows as here: the whole of the
     reporter's win is a per-copy handoff this box does not pay (~1 us against their 40-70).  §4's recipe is a Linux
     recipe (`/proc`, sysfs, `probe.sh`), so a shape conclusion does not transfer across that line, and the two
     Windows boxes we can reach (this issue's reporter, and the PCIe 3.0 x16 box that priced the fill in #388/#389)
     are the only way to measure an arm there.  Say which platform a shape number came from.
   * The async-upload ring's **snapshot-at-issue** property is a scheduler contract, not an implementation detail: a
     host source is copied into the ring *when `set_tensor_async` is called*, which is why the scheduler may let the
     host rewrite that buffer immediately.  Nothing in the interface says so, so the scheduler's only safe reading is
     the conservative one and it drains the split backend once per such input.  Measured here: 2 full drains per
     decoded token on `-ncmoe 8`, 539 ms of host time across a 64-token decode, and **0.0 % end to end** (`llama-bench`
     105.39 +- 0.43 against 105.42 +- 0.58 t/s) because the GPU is the limit on this box and the host waits somewhere
     else instead.  Whatever shape U1 lands on for the ring MUST keep that property: a re-shaped ring that silently
     loses it is a wrong-answer bug of the r90 class, and one that keeps it without saying so leaves a full drain per
     split on every host-offload shape (worth more on a platform where that drain is waiting on a slow copy).  The
     interface change that makes it expressible belongs to U7.

**One open question from their table.**  Their `-ncmoe 0` arm (no CPU experts at all, so no host layer to feed) read
122 -> 129 t/s with both knobs on, which neither their patch nor this analysis explains: with the CPU split gone, the
scheduler bits have no host input to fence and the transport bits have almost nothing to move.  Either a second
mechanism is in there (a 0-byte input per graph, a batch of the output read) or the arm has a confound; it needs their
own bisect, one knob at a time, on the arm where it appears.

**What this does NOT add:** no new allocation site, no transport change, nothing applied to `patches/`.  The reporter's
patch is not shipped and not staged: it is theirs to keep locally, and if they attach the diff it becomes a `beta/`
candidate for the two Windows boxes (never in the default apply) rather than a block.
