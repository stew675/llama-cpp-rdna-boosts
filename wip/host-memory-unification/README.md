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

---

## 0. Why this exists (the measurement it grew out of)

The `adaptive-kv-stream-comparison` campaign found that its staged-window decode win (24.7 t/s against 15.3) was
destroyed in the load modes that pair with the model being read into host buffers rather than mapped (16.5 t/s),
and that the *entire* difference was the loader's host staging allocation — not the ring, not the attention read,
not the load mode as a name.  With a 40-line arm (`LLAMA_LOAD_ANON_MLOCK`, in
`archive/work/adaptive-kv-stream-comparison`'s fork tip) every load mode reads 24.7 t/s and the copy engine's overlap with
compute returns from 62.7 % to 86.5 %.

Read, in this order, and do not re-derive:

1. `../../archive/work/adaptive-kv-stream-comparison/PROGRESS.md` **§S3.9** — the load-mode matrix (7 modes), the exactness
   hashes, the overlap measurement, and the list of what is **not** established.
2. `../../archive/work/adaptive-kv-stream-comparison/PROGRESS.md` §S3.7 and §S3.8 — the two passes that localised it: which
   premises are already excluded (the model buffers' placement via `LLAMA_DEVICE_INPUT=1`; the process's whole
   page fingerprint: RSS / `VmLck` / `VmPin` / THP / GTT / VRAM) and the engine-level instrument
   (`../../archive/work/adaptive-kv-stream-comparison/lm/overlap.py`).
3. `../../archive/work/adaptive-kv-stream-comparison/HANDOVER-LOADMODE.md` — the ladder as it was briefed, and the maintainer's
   decision that the wider question is **its own campaign** (2026-12-03), with this campaign's arm as the seed.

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
| `ggml/src/ggml-cuda/ggml-cuda.cu` — async input ring, pin chunk | `hipHostMalloc` | small, per-device, hot-path bounce buffers |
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
| **U1** | **Keep the async upload, own the pages**: the loader's ring allocated as anon+THP+`mlock` + `hipHostRegister` | **the deciding experiment** — it is the one thing that says whether "one allocator" is real or whether the driver's pool is unusable in some process states | the §S3.9 matrix re-run in every load mode (24.7 expected) + the `overlap.py` point (≥ 86 %) + a text-hash identity across modes |
| **U2** | **Load wall-time**: each shape on a 17.5 GB read, `llama-bench`-free (time the loader), 2 runs | the arm's known cost; a shape that fixes decode and doubles load may still be the right trade *if measured* | seconds per shape per mode, recorded |
| **U3** | **The allocator itself** (API + one implementation), with the two existing in-tree users migrated first (pool mirror, stage mirror) — they are the reference behaviour | migrating our own two users proves the API before it touches the loader | text identity + the owning blocks' gates (`gate-kv-residency.sh`, the campaign's exactness arms) |
| **U4** | **`ggml_backend_cuda_host_buffer_type`** (the model's `ROCm_Host` tensors) | `LLAMA_DEVICE_INPUT=1` shows the 682 MiB input buffer is *not* the load-mode lever, so this is about consistency and cost, not about the 50 % | `gate-prefill-logits.sh`, same-seed text, and the MTP four axes if it moves placement |
| **U5** | **The lazy reader** (`--lazy-mode`, `mlock_ranges`, the `-lme` hole) | the biggest surface and the least measured; it owns residency decisions the others do not | `gate-host-read-transport.sh` (`mlock-hole`/`mlock-nohole`), `gate-lora-fusion.sh`-style text identity, the lazy-mode arms of `s3/README.md`'s recipe |
| **U6** | **The census as a check**: a script that fails when a new host allocation appears outside the allocator | the only way "unified" stays true | a `scripts/check-*.sh`-shaped check, wired into `validate-set.sh` only when this lands |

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
2. Every load mode reads the same rate on the staged-window A/B (the §S3.9 matrix), with the async upload **kept**.
3. The load wall-time per shape is recorded, and the delivery's default is the shape that wins the trade.
4. Each migrated site carries its own gate line, and any site that did **not** migrate has its reason written
   where the site is (the KV spill is the precedent).
5. A `DIAGNOSTIC.md`/`ENVIRONMENT.md` row for anything the shape exposes, with its default and class.

## 6. Hazards already known (do not re-learn them)

* **The cause is not named.**  Every HIP API and driver-ioctl call *count* is identical between the healthy and
  the crippled process (`PROGRESS.md` §S3.8), and this box exposes no KFD `evicted_ms`, so the mechanism below
  the call line is open.  A unification argument should keep looking for it; do not let a working lever stop the
  search (`AGENTS.md` rule 13 is the same rule).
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

* **This is not a block decision yet.**  When it lands it is a `patches/` change that touches several blocks'
  files at once (`0012` loader, `0014` window/mirror, `0015` pool/GTT), and the block-boundary call is the
  maintainer's, never a gate outcome (`AGENTS.md` → *ALWAYS ask before creating a new delivery patch block*).
* The seed arm is **the maintainer's own proposal** (recorded in `HANDOVER-LOADMODE.md` §4 and §S3.9), so there
  is no external credit owed for it; if a future arm folds in a contributor's diff, `CONTRIBUTORS.md` applies as
  usual.
* The seed lives on the fork's `wip/adaptive-kv-stage` branch and the delivery's `wip/adaptive-kv-stage` record
  branch; **do not apply it to the fork's `rdna-boosts` or to `patches/`** from here.
* A default-on feature is on by default (`AGENTS.md` → *Default-on policy*): if the shape wins, it ships on with
  one kill switch, not behind an opt-in.
