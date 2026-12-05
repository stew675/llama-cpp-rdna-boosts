# Unified host-side buffer/memory management (H2D/D2H + weight loading)

**What this campaign is for, stated as the goal it was set (the maintainer's framing, 2026-12-05).**  Two things, in
this order, and **neither of them is "find the cause"**:

1. **Remove the load-mode coupling's impact on the settled decode rate.**  The KV-window campaign showed a fixed
   decode shape reading 24.7 t/s in one load mode and 16.5 in another — i.e. *how bytes come off disk changes how
   fast the model then runs*.  That coupling should not exist, and its size is measured here as a two-class split
   (15.1 t/s against 10.8-13.5, nothing between).
2. **Decouple it by construction**: put **every** buffer involved in an H2D or D2H transfer on one known-good
   allocation type — pinned, lowest per-copy latency, highest bandwidth — so that the mitigation does not depend on
   knowing why the coupling exists.  If the coupling then disappears, the cause is a *documentation* question and may
   be left uninvestigated.

The delivery currently allocates host-side memory **four different ways** — the driver's pinned pool
(`hipHostMalloc`), a `malloc`'d CPU-buft staging block, an anonymous `mmap` + `MADV_HUGEPAGE` + `mlock` range
registered with `hipHostRegister`, and a VMM `cuMemCreate(HOST)` mapping — so "one known-good type" means naming that
type once, migrating every site to it, and proving the result with an **invariance** test rather than an explanation.

**The rest of this file has been re-read against that goal on 2026-12-05 and §0a restates it with the corrections the
measurements forced; read §0a before the work items, and read the work items as the implementation, not as a
mechanism hunt.**

**Status: OPEN (new, 2026-12-03).**  Nothing implemented, nothing in `patches/`, no block proposed, no `TODO`
handle taken.  Its `-wip` numbering is its own track (`AGENTS.md` → *Revisions*).

> **U1 is ANSWERED (2026-12-05, [`PROGRESS.md`](PROGRESS.md) 261205.001, corrected and extended by
> 261205.002).**  Own the pages AND keep the async upload **works in the shipping windowed configuration
> (`-lm dio`): 15.1 t/s, the healthy rate, with a ~1.0 s faster load than the no-ring arm** — and it does **not**
> work under a buffered `-lm none` read, where every async shape reads 10.8-10.9 and only *blocking* uploads
> recover 15.1.  Two corrections since the first pass: (a) those arms are **distributions, not a pair** — with n
> runs, `dio`+owned is 6/8 healthy and `dio`+bounced 4/7, so the "one memcpy apart" reading is withdrawn; (b) under
> a buffered read the separating variable is the **asynchronous submission**, not the slot page's provenance (`sync`
> — the same owned pages, blocking — reads 15.1 five times out of five, `syncstream` — same pages, async but waited
> immediately — 10.8 three times out of three).  What survives from the first pass is the shape axis under `-lm
> dio`: the driver's pool is **0/5** healthy and a pageable ring **0/4**, against an owned registered ring 6/8 — so
> §0's attribution to "the loader's host staging allocation" is still **wrong**, and U1's promotion candidate is
> still narrow and specific: a block-`0012` amendment enabling `LLAMA_LOAD_RING=owned` for the windowed `-lm dio`
> path only (maintainer's decision), worth ~1 s of load at the same decode rate — and it must stay off for a
> buffered (`-lm none`) windowed run, which is a measured 28 % staged-decode loss on every async shape.

> **U1's promotion target is now checked on both axes it turns on (2026-12-05, [`PROGRESS.md`](PROGRESS.md)
> 261205.004/.005).**  At equal n under `-lm dio` the pair **separates**: no ring **20/20** at 15.1 t/s, owned ring
> **15/20** with five dips (14.4, 13.5, 11.9, 10.8, 10.8) — **Fisher p = 0.047** at the pre-declared `>= 14.5` cut
> (0.106 if the 14.4 near-miss counts as healthy).  So the ring is **not decode-neutral**: it buys the ~1 s load win
> with a **~25 % chance per start of a 4.6-28.5 % decode dip**, and two of the five dips land in the buffered arm's
> 10.8 class, so the dip and the staged-window stall are probably one mechanism.  The target may be quoted only with
> that number, never as "same decode".  On a **PCIe 5.0 x16** card the same shape reads **24.7 t/s** against this box's 15.1 (the staged
> decode is link-bound) with the ring **neutral** (24.6, n=3 — a pilot).  And the quantised wait is a **dispatch
> episode** — a ~77 us hole plus a ~65 us duration, bimodal *within one run on the same kernel*, present in every
> async shape and absent without the staged copy stream — with interrupt-, SDMA- and HDP-flush-signalling now ruled
> out.  Separately, the **qwen4 PLE host gather is not a per-token floor here**: keeping the table on the host is
> 3.1 % FASTER than forcing it onto a card (54.6 against 52.9 t/s, 6/6 vs 6/6 separated), so issue #434's +4.0 %
> residual is not the PLE read on this platform (README §8).

---

## 0a. What is measured about the coupling (2026-12-05) — two axes, and the one shape that has never dipped

The campaign began by attributing the coupling to the loader's host **staging allocation**.  That attribution is
wrong, and the shape of the correction is what the implementation has to be built on.

**Axis 1 — the allocation.**  Under `-lm dio` the shape decides *which class you land in*: the driver's pinned pool
is **0/5** healthy, a pageable `malloc` ring **0/4**, an owned `mmap`+THP+`mlock`+`hipHostRegister` ring 6/8-15/20 —
and the baseline with **no ring at all** is **20/20**.  So "pinned" is not the discriminator
(`hipHostMalloc` *is* pinned and is the worst shape measured), and **pageable staging is a penalty of its own**
(the pre-r421 CPU-buft staging + blocking read 10.8 under `-lm none`).

**Axis 2 — the ring, and the submit call — and it depends on the READ MODE, which is why the implementation needs
both rules.**  Under a buffered read (`-lm none`) the **submit mode decides, deterministically**: `sync` (owned pages,
blocking per chunk) **19/19** at 15.1 against `owned`/`syncstream`/`pool`/`pageable` (any async) **0/15**.  Under
`-lm dio` the submit mode **stops mattering** and the **ring itself** is the risk: `owned` (async) **15/20** and
`sync` (blocking) **14/20** are indistinguishable (Fisher p = 1.0), while `off` (no ring, one blocking whole-tensor
upload) is **20/20** (p = 0.02 against `sync`) — and `spare` (the ring built, registered and freed **unused**, then
the ordinary path) is **2/2**, so it is *uploading through* the ring that carries the risk, not its construction or
its registration.

**What has never dipped, in any start, in either read mode:** owned pages + **one blocking whole-tensor upload, no
ring** — `dio`+`off` **20/20**, `none`+`off` **3/3**, `mmap` 15.1 x 2 (**25 starts, all healthy**).  Under `dio` every
ring shape (any provenance, either submit mode) has dipped at 25-30 % per start; under `none` only the async ones
dip.  So the safe shape is the intersection: no ring, blocking, whole buffer — and it is safe **because it is
measured**, not because the state behind the dip is understood.  **That is the measured basis for the implementation**, and it is
independent of the fact that nobody can name the state behind the dip (twelve mechanisms excluded, `PROGRESS.md`
261205.004/.006).

**So the deliverable is one allocator plus one submission rule:** a single owned arena (`mmap` + THP + `mlock` +
`hipHostRegister`, page-aligned, grow-only — its construction is not free, `spare` cost ~1.1 s) that every H2D/D2H
site draws from, and **blocking, whole-buffer submission** wherever a whole buffer is available.  The async ring is
**not** part of the safe shape until the dip is either named or shown not to exist at n>=20 under the mode in
question; the ~1.0 s it saves at load is the measured price of decoupling, and that is a trade to state, not hide.

**The four murky HIP invariants this campaign exists to stop depending on** (three were already in-tree knowledge,
the fourth is this campaign's): (a) `hipHostRegister` alone does **not** pin — the shape needs `mlock` too
(rocm-systems #14771); (b) a registered **file-backed `MAP_SHARED`** range is re-read after `MADV_PAGEOUT`, so a
mapping of the GGUF is never "pinned"; (c) a **VMM `cuMemCreate(HOST)`** mapping is not CPU addressable, which is why
the KV spill cannot join; (d) **the choice of submit call leaves process-level state that changes later decode** —
async-ever-used is the penalised class, blocking is healthy, waited-immediately async is still penalised, and
`GPU_MAX_HW_QUEUES`/`HSA_ENABLE_INTERRUPT`/`HSA_ENABLE_SDMA`/the HDP flush do not undo it.  Nothing in the API says
(d); avoiding it means never taking the async path in a windowed run.

---

## 0. Why this exists (the measurement it grew out of)

The `adaptive-kv-stream-comparison` campaign found that its staged-window decode win (24.7 t/s against 15.3) was
destroyed in the load modes that pair with the model being read into host buffers rather than mapped (16.5 t/s),
and that the *entire* difference was attributed to the loader's host staging allocation — not the ring, not the
attention read, not the load mode as a name.  With a 40-line arm (`LLAMA_LOAD_ANON_MLOCK`, in
`archive/work/adaptive-kv-stream-comparison`'s fork tip) every load mode reads 24.7 t/s and the copy engine's overlap with
compute returns from 62.7 % to 86.5 %.

**That arm changed TWO things at once** (the staging pages *and* it dropped the async-upload ring, because the ring
was allocated from the driver's pool).  [`PROGRESS.md`](PROGRESS.md) 261205.001 separates them and 261205.002
measures them with n runs per arm; the answer is **two independent triggers, one per read mode**, and neither one is
the allocation's *speed*:

* **buffered read (`-lm none`)**: the **asynchronous submission** is the lever.  The same owned, locked,
  registered pages read **15.1 five times out of five when the upload is blocking** and **10.8 three times out of
  three when it is `set_tensor_async`** — and also 10.8 when it is async but waited for immediately, so neither the
  overlap nor the pages is the variable.  The pre-r421 default staging (pageable `malloc`, no ring, blocking) is
  10.8 too, so *blocking over pageable pages* is not the cure either.
* **`O_DIRECT` read (`-lm dio`)**: the **ring's allocation** is the lever, and the delivery's own two shapes are the
  ones that lose — the driver's pinned pool is **0/5** healthy and a pageable ring **0/4**, against an owned
  registered ring at 6/8.  Here a CPU-written slot only *sometimes* costs the rate, so do not quote "one memcpy
  apart" (that pair is 6/8 against 4/7 — no difference).

Read both entries before acting on any of the numbers below; §0's attribution stands corrected there, and the
campaign's design (U3-U5) keeps its other reasons (load cost, one census, one place to lock) but not this one.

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
| **U0** | **The decoupled shape**: one owned arena (`mmap`+THP+`mlock`+`hipHostRegister`, page-aligned, grow-only) serving **every** H2D/D2H site, with **blocking whole-buffer submission** and **no async ring** in a windowed run | **this is the deliverable** (§0a).  It is the only combination that has never dipped (23/23 starts across both read modes), it needs no explanation of the cause, and it is enforceable by one rule in the loader plus the census check | the **invariance gate** (§5 item 2): the settled decode rate must be the same class in every load mode, at n>=6 per mode, with text identity; load wall-time quoted per mode (the ~1.0 s the ring saves is the stated price) |
| **U1** | **Keep the async upload, own the pages** (the shape experiment): the loader's ring allocated as anon+THP+`mlock` + `hipHostRegister` | **DONE 2026-12-05 — it is now a FINDING, not the deciding experiment.**  It proved "own the pages AND keep the async upload" is *possible* (15.1 under `dio`), and it proved it is **not safe**: the async ring dips 15/20 and the blocking ring 14/20 against the no-ring baseline's 20/20, so the ring is **not** in the safe shape (U0) and its ~1.0 s load win is the price of decoupling | n>=20 per arm at the §4 recipe, one text per arm, and the class counts quoted — a ring arm is not readable at n=8 (`PROGRESS.md` 261205.001/.002/.004/.005) |
| **U2** | **Load wall-time**: each shape on a 17.5 GB read, `llama-bench`-free (time the loader), 2 runs | the arm's known cost; a shape that fixes decode and doubles load may still be the right trade *if measured* | **`-lm dio` measured 3x each:** owned 3.30, pool 3.33, pageable 3.88, blocking 3.89, no-ring 4.35, `mmap` 1.91 s.  Buffered (`-lm none`, cold cache) measured: `off` 4.61/5.79, pool/owned 4.81/4.78, pageable 4.93, blocking-on-owned 4.93, bounced 4.85, and **`spare` (ring built and freed unused) 5.82** — the ring buys nothing at load there and its construction costs ~1.1 s (`PROGRESS.md` 261205.002) |
| **U3** | **The allocator itself** (API + one implementation), with the two existing in-tree users migrated first (pool mirror, stage mirror) — they are the reference behaviour | **it is the deliverable's implementation** (U0), not a tidy-up: "every transfer buffer is the known-good type" is only true if there is one type, and the arena must be grow-only because construction is not free | text identity + the owning blocks' gates (`gate-kv-residency.sh`, the campaign's exactness arms) |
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

Pins: `HIP_VISIBLE_DEVICES`, one arm at a time, **no `-lv` on a rate arm**, `-n 64` at 63 015 tokens for the
dense 27B, and `ROCBLAS_USE_HIPBLASLT=0` for a fresh-process A/B.  For the Flash-Next MoE shape add the source
campaign's six pins (`s3/README.md`) — the heatmap sidecar `chmod 444` among them.

**One pin is new and it overrides "two runs within 2 %": an arm is a DISTRIBUTION, and this A/B's two classes are
15.1 t/s and 10.8-13.5 t/s with nothing in between, so a single run per arm is not a measurement.**  Quote `n` and
the number of healthy starts (>= 14.5 t/s = 15.1) per arm, and only call two arms different when the healthy counts
separate (`dio`+owned 6/8 against `dio`+bounced 4/7 is *not* a difference; `dio`+owned 6/8 against `dio`+pool 0/5
is).  Six runs is the floor for a claim; a pair of single runs is how `261205.001`'s withdrawn provenance reading
was produced.

**On a hosted-expert (`-ncmoe`) shape, pin the placement and print it.**  Echo the launched argv per arm: a launcher,
a router preset or `--fit`'s auto-sizing can re-size the expert offload at spawn, and an arm that "ran at `-ncmoe 0`"
without that check is how issue #434's reporter lost a whole comparison (his `-ncmoe 0` arms were at 5 and 2;
`PROGRESS.md` 261205.002, README §8).  And on a qwen4exp/qwen4moe model, remember the **PLE table is host-resident by
default and every decode step gathers from it** — so a `-ncmoe 0` arm is "no *expert* host traffic", never "no host
traffic".

**`load_s` is only readable on a `-lv` arm.**  The log carries no per-line timestamps without `-lv`, so a rate arm
prints `load_s=?` (the harness's own note says so); a load-time arm is `-lv 4, -n 1` and reads the
`server_run_i: model loaded` timestamp.  That clock includes context + KV stage-mirror setup, which is **+1.40 s**
against the `t_load_ms`-style numbers in `261205.001` — quote the per-shape **delta**, never the absolute.

**A rate is not the claim** for any arm that changes what bytes reach the GPU: the text hash (`sha=d9abefe5f103`
at the seed/`-n 64` used throughout §S3.9) and, where a kernel sees different data, `gate-prefill-logits.sh`
(KLD 0.000000 is the exact-fallback standard).

**A placement A/B owes a census, not just a rate.**  A tensor's *effective* placement is not what the flag names:
`-ot per_layer_token_embd.weight=ROCm0` alone leaves a `TENSOR_READ_LAZY` table in the model mapping and the host
gather running, with a byte-identical census.  The pair that really moves it is `-lzm off` **plus** the `-ot`, and
the check that it moved is the owning gate's census (`scripts/gate-ple-advise-once.sh`'s `ple gather:`/
`PLE advise census:` lines: 55 276 calls on the host, **0** on the device).  [`PROGRESS.md`](PROGRESS.md)
261205.004 §2 is the worked example — three probes read a confident nothing before the census was looked at.

## 5. What "done" looks like

1. Every host allocation in the delivery goes through **one** documented API, and the census check (U6) holds.
2. **The invariance gate (the primary criterion, and it does not need the cause):** for one fixed decode shape the
   **settled decode rate is the same class in every load mode** — `mmap`, `none`, `buffered`, `dio`, `mlock` — at
   n>=6 per mode, with text identity and the load wall-time quoted per mode.  Today it is not (`none`+async 10.8 x 9,
   `dio`+pool 10.8 x 5, `dio`+owned 15/20, `dio`+sync 14/20, against `mmap`/`none`+off/`dio`+off all healthy), and
   after the migration it must be.  Include one arm per read-mode family plus the resident (no-window) control, and
   re-run it whenever a new transfer site is added — that is what U6 is for.  An invariance test proves invariance
   for the modes it covers; say so rather than claiming more.
3. The load wall-time per shape is recorded, and the delivery's default is the shape that wins the trade.
4. Each migrated site carries its own gate line, and any site that did **not** migrate has its reason written
   where the site is (the KV spill is the precedent).
5. A `DIAGNOSTIC.md`/`ENVIRONMENT.md` row for anything the shape exposes, with its default and class.

**Not a done criterion, and never was the goal:** naming the cause.  The coupling is measured, the shape that avoids it
is measured, and the state behind the dip is not named (twelve mechanisms excluded, `PROGRESS.md` 261205.004/.006).
That is an acceptable end state for this campaign: the implementation is free of the coupling **by measurement**, and
the cause stays a documentation question.  What is *not* acceptable is shipping a ring and calling the result
decoupled when 6 of 20 starts read in the penalised class.  What *is* now a done criterion is
the one the promotion target turns on: **a shape is only a candidate if it does not make the decode slower than no
ring at all**, which under `-lm dio` the driver's pool and a pageable ring both do (0/5, 0/4) and the owned ring
does not (6/8).

## 6. Hazards already known (do not re-learn them)

* **There are TWO triggers, one per read mode, and neither is the transport's speed** (measured 2026-12-05,
  `PROGRESS.md` 261205.002).  Under a **buffered** read the lever is the **asynchronous submission** (`set_tensor_async`
  over the same owned pages 10.8 x 3, blocking 15.1 x 5, async-waited-immediately 10.8 x 3; the pre-r421 pageable
  staging + blocking is 10.8 as well).  Under **`-lm dio`** the lever is the **allocation**: driver pool 0/5 and
  pageable 0/4 healthy against owned 6/8, and a CPU-written slot only *sometimes* costs the rate (4/7 against 6/8 —
  no difference), so "one memcpy apart" is withdrawn.  Any arm that changes the read path and the allocation path
  at once (the r421 seed did) still cannot attribute its result to either.
* **The stall is a DISPATCH EPISODE, and it needs the staged copy stream** (measured 2026-12-05, `PROGRESS.md`
  261205.004 §3, with `arms/stalldist.py`).  In the penalised arm the *same* kernel instantiation is bimodal within
  one run (`quantize_q8_1` p10 1.7 us, p50 64.0 us), and a stalled dispatch is preceded by a ~74-78 us **hole** and
  lasts ~65 us, while the healthy arm's hole before *every* kernel is a rock-steady 11.3 us.  Kernel busy per 100 ms
  bucket is the same in both arms (~62 ms), and the window is dominated by a continuous stream of ~2 ms H2D stage
  copies.  With the KV resident (no `--kv-window`) both arms read 27.6 t/s, so an async submit at LOAD is not
  sufficient — the decode-side copy stream has to exist.  Do not quote "kernel X is 14x slower": quote the episode.
* **What the wait is NOT** (single-run probes on the deterministic buffered pair, `PROGRESS.md` 261205.004/.006):
  `HSA_ENABLE_INTERRUPT=0` 10.9, `HSA_ENABLE_SDMA=0` 10.0 (worse), `HSA_ENABLE_SDMA_HDP_FLUSH=0` 10.8,
  `GPU_MAX_HW_QUEUES=1` 10.0 (worse), `GGML_CUDA_ASYNC_INPUT=0` 10.8, `HIP_FORCE_DEV_KERNARG=1` 10.8 — so it is not an
  interrupt/signal-wake latency, not SDMA-engine contention, not the HDP flush, not HW-queue interleaving/time-slicing,
  not the delivery's async-input stream and not kernarg fetches.  **`rocprofv3 --pmc` cannot reach it** (it works
  mechanically but turns the run into a prefill-shaped execution at 3.5 t/s, so its counters describe a different
  run).  The env-var space is exhausted; what is left is a wave-level trace or a code bisect.
* **`-lm dio` + the owned ring is not free of decode risk.**  At n=20 each: the baseline (no ring) **never** dips
  (15.1 x 20) and the owned ring dips in **5/20** (14.4, 13.5, 11.9, 10.8, 10.8) — **Fisher p = 0.047** at the
  pre-declared `>= 14.5` cut.  So a ring arm owes n>=20 before it is quoted, and its price is a ~25 % per-start
  risk of losing up to 28.5 % of decode.  Two of the five dips are the buffered arm's 10.8 class, which is why the
  intermittency and the ~65 us episode may be one mechanism.
* **The mechanisms are not in the driver's command stream, the copy engine, the clocks or the page tables.**
  Measured on the deterministic buffered pair (`none`+pool against `none`+sync): the `strace -f -e trace=ioctl`
  request set and per-unit-of-work counts are identical (the diff is empty of any qualitative difference), the
  `rocprofv3` copy trace shows **the same 8 262 copies at the same durations** (mean 613 against 619 us), the GTT/
  VRAM extents, `AnonHugePages`/`VmLck`, the BO census and the clocks are identical, no GPU page fault reaches the
  journal, and KFD still exposes only `pasid_*` (no `stats`, no `evicted_ms`).  What moves is the shape of the
  **compute**, and the aggregate is misleading: read the dispatch-episode bullet above (`arms/stalldist.py`) — the
  same kernel runs at its natural 1.6-4.6 us and at ~65 us *in the same run*, while the GEMV band and
  Flash-Attention are unchanged and the prefill rate is identical.  The archived copy-engine "hidden fraction"
  (54.3 % against 64.6 %) therefore moves as a CONSEQUENCE — do not read it as the cause.
* **`GGML_CUDA_ASYNC_INPUT=0` does not move either arm**, so the extra stream/queue the async path creates is not
  the lever — and the traces' differing KFD `Queue_Id`s (compute on queue 1 against 3/4, with the ~65 us quantum
  landing on the *other* stream in the healthy arm) are a fingerprint, not a cause.
* **`hipHostRegister` is not a pin** on ROCm (rocm-systems #14771 — a registered range is a GUP/userptr BO), so
  "owned + registered" is not the same as "locked": the shape needs `mlock` too, and `src/llama-expert-gtt.cpp`
  records the same finding from an earlier probe.
* **A VMM host-location mapping is not CPU addressable** (block 0015's mirror comment: measured with
  `hostmap-hazard-probe.cc --cpu-store`), which is why the KV spill cannot simply join the unified shape.
* **Registered *file-backed* `MAP_SHARED`** ranges are re-read from disk after `MADV_PAGEOUT` (#14771).  Do not
  register a mapping of the GGUF and call it pinned.
* **`hipHostMalloc` is not free**: 2.2 s allocate + 1.1 s free of a ~10 s load on gfx1201 (the pinned-upload-cache
  comment), so a shape change is a *load-time* change as well as a decode-time one.  Measured on the `spare` arm
  (the 4 x 4 MiB ring built and freed unused, then the ordinary whole-tensor path): **~1.1 s slower than no ring at
  all** under a buffered read (`PROGRESS.md` 261205.002).
* **A shape number is per platform and per link, and on an APU the question does not exist — in BOTH read modes.**
  On `halo` (gfx1151, Strix Halo) `dio`+owned, `dio`+bounced and `dio`+off all read **10.4 t/s** at one text, and the
  owed `none` anchors now read the same way (`off` 10.5 x 2, `pool` 10.5 x 2, `sync` 10.5 x 2, one text
  `sha=5148c69c094d`) — so neither named trigger (the async submit under a buffered read, the allocation under `dio`)
  exists there: no PCIe link and no separate VRAM means no staged copy stream to stall in.  Do not gate an APU on a
  dGPU's shape conclusion, and do not expect either class on one.  **`gfx1100` is neutral at this shape too**
  (`fingon`, 27B UD-Q4_K_M — the file that box has, so *not* comparable to the 15.1 class): no ring 6.0 x 3 against
  owned 6.0 x 3, one text — the R9700's 5/20 dip has not reproduced there at n=3.
* An allocation change is invisible to a coherence run: a shift here moves rates, not text, so quote a rate pair
  or the overlap point, never "the text is fine" alone.

## 7. Governance

> **RECOMMENDATION, 2026-12-05 (needs the maintainer's decision — the target was the maintainer's, so it is not
> withdrawn here): WITHDRAW the owned-async-ring promotion target.**  Its measured basis has gone: the async ring
> no longer has a decode argument (15/20 against a 20/20 baseline), the blocking ring is indistinguishable from it
> (`dio`+`sync` 14/20, Fisher p = 1.0), and the shape that never dips is **no ring at all** (23/23).  So
> `LLAMA_LOAD_RING=owned` would buy ~1.0 s of load and sell a ~30 % chance per start of a 4.6-28.5 % decode dip.
> The replacement candidate is U0 (§0a/§3), which is a *removal* (drop the ring, keep blocking whole-buffer
> uploads over the owned arena) rather than an enablement.

* **The promotion TARGET is decided; the cut is not.**  The maintainer confirmed on 2026-12-05 that the owned ring
  ships for the **windowed `-lm dio` path only** (`LLAMA_LOAD_RING=owned`), recorded in
  [`PROGRESS.md`](PROGRESS.md) — and that nothing is cut or applied until the campaign's investigations conclude
  (the mechanism, the gfx1100/gfx1151/x16 arms, the buffered load times).  **State at `261205.004`: the buffered
  load times are done, and of the three boxes the campaign now has two answers — `halo`/gfx1151 (the shape is inert)
  and `radix`/x16 (24.7 t/s, ring neutral at n=3) — while `fingon`/gfx1100 is still unmeasured (another session's
  build was running in its scratch tree).  The mechanism is **localised to a dispatch episode** (a ~77 us hole and a
  ~65 us duration, needing the staged copy stream) but **not yet named**, and the PLE discriminator answers
  *negatively* on this platform.  So the investigations are NOT concluded and nothing is cut.**  When it lands it is a `patches/` change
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

**The `-ncmoe 0` question, and why it is not a "no host traffic" arm (2026-12-05, their follow-up comment).**  Their
earlier `-ncmoe 0` arms were never at 0: their launcher re-sized the expert offload at spawn and overrode
`--n-cpu-moe`, so the MTP arms ran at **5** and the two no-MTP arms at **2**.  Re-run at a real 0 (same text hash
across all 17 runs, MTP accepting 675/823 drafts in every arm): the pair gains **+4.0 % warm** (144.0 -> 149.7 t/s;
+3.5 % without MTP), single knobs stay flat (`ZC=1` +0.9 % is the only one above their ~0.6 t/s noise), and the gain
**scales with hosted layers: +4.0 % / ~+6.5 % / ~+11 % at 0 / 2 / 5**.  They also withdraw the MTP-vs-no-MTP inference
(that was the placement difference, not speculation), so **do not cite the logits-readback argument**; U7's rationale
rests on our own D2H shape measurement above, not on theirs.  The `122 -> 129` in the commit message is unverified
(same harness).

What remains at a real `-ncmoe 0` is **+4 %, and the leading candidate is the PLE (Engram) gather, not the experts**:
on qwen4exp/qwen4moe the `per_layer_token_embd` table is read **on demand from a host-resident table** (that is what
`gate-ple-advise-once.sh`'s default arm pins: "nothing forces the placement, so a box that serves it from VRAM fails
the non-vacuity check"), and **decode steps keep the per-row `madvise` path** — so a qwen4 arm at `-ncmoe 0` still has
a per-token host read whose gathered rows must reach the device, whatever the expert placement is.  That fits their
numbers better than "a second mechanism": a constant per-token floor (the PLE traffic) plus a slope per hosted expert
layer (the expert copies), with the pair of knobs acting on the *sync/copy shape* around both.  It is a placement
question and it is testable cheaply, on their box and here:
* move the table and re-run the A/B: **`-lzm off -ot per_layer_token_embd.weight=ROCm0`** — the `-lzm off` is load-
  bearing, because `-ot` alone leaves a `TENSOR_READ_LAZY` table in the model mapping with the host gather still
  running and a byte-identical census (`PROGRESS.md` 261205.004 §2) — and check the move with
  `LLAMA_PLE_DEBUG=1 LLAMA_PLE_CENSUS=1` (`ple gather:` lines, and the census counts: host 55 276 calls, device
  **0**); if the +4 % collapses, the residual is the PLE host read and not the expert transport;
* or repeat the A/B at `-ncmoe 0` on a model **without** a PLE table (a plain MoE) as the negative control.

**Measured here 2026-12-05 (`PROGRESS.md` 261205.004 §2): the PLE host read is NOT a floor on Linux/ROCm 10.2.**
Keeping the table on the host is **3.1 % faster** than forcing it onto a card (54.6 against 52.9 t/s, every host run
above every device run, one text hash), and `-lzm off` alone is inert (54.8), so the flag pair's only load-bearing
half is the placement.  On this box the residual is therefore not the PLE — the campaign's platform line again (a
small host handoff costs ~1 us here and 40-70 us on his).  The discriminator above still has to be run on HIS box;
`qwen3.6-35B-A3B` (`qwen35moe`) carries no `per_layer_token_embd` tensor at all, so it is the structural negative
control there.

**A pin this added:** on any hosted-expert shape, pin `-ncmoe` **and echo the launched argv per arm**, because a
launcher, a wrapper, a router preset or an auto-sizer (`--fit`) is a *placement* variable that can move a comparison
without touching the flags you think you set.  Their `-ncmoe 5`-against-`-ncmoe 2` mix is exactly the "two things at
once" class this campaign's own pins exist for.

**What this does NOT add:** no new allocation site, no transport change, nothing applied to `patches/`.  The reporter's
patch is not shipped and not staged: it is theirs to keep locally, and if they attach the diff it becomes a `beta/`
candidate for the two Windows boxes (never in the default apply) rather than a block.
