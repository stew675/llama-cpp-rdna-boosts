# Unified host-side buffer/memory management (H2D/D2H + weight loading)

**Status: OPEN, re-founded 2026-12-05 (r434-wip).**  Nothing implemented, nothing in `patches/`, no block proposed,
no `TODO` handle taken.  Its `-wip` numbering is its own track (`AGENTS.md` → *Revisions*).

> **Read this paragraph before anything else.**  The campaign's first investigation (2026-12-05) spent its time on a
> **decode-rate effect that does not exist**: every rate it quoted came from `llama-cli`'s
> `[ Prompt: … | Generation: … ]` footer without a warm-up at depth, and that footer reads **up to 27 % low depending
> on the loader arm** (pool 11.0 against sync 15.1) while `llama-bench` at the same depth, window and arm reads
> **15.12 against 15.10**, and **~39.4 t/s in all four load modes** on the MoE shape that motivated the campaign.  So
> the "coupling", the "two triggers", the "classes", the "25 % dip per start" and the "dispatch episode" are
> artefacts of the instrument, not properties of the machine — `PROGRESS.md` keeps them only under *Withdrawn*.
> **The measurement rule that replaces them is `GREEDY-PURITY.md` §119.**  Nothing in this file below the premise
> depends on that artefact, and the campaign restarts from the premise + the measurements listed under *What is
> established*.

## The premise (the maintainer's framing, 2026-12-05 — this is the goal, restored)

Two things, in this order, and **neither of them is "find the cause"**:

1. **Remove the load-mode coupling's impact on the decode rate.**  The KV-window campaign reported that a fixed
   decode shape read 24.7 t/s in one load mode and 16.5 in another — i.e. *how bytes come off disk changes how fast
   the model then runs*.  That coupling should not exist, at any size.
2. **Decouple it by construction**: put **every** buffer involved in an H2D or D2H transfer on one known-good
   allocation type — pinned, lowest per-copy latency, highest bandwidth — so the mitigation does not depend on
   knowing why the coupling exists.  If the coupling then disappears, the cause is a *documentation* question and may
   be left uninvestigated.

**And the hypothesis behind it**, which is the reason "one type" is worth chasing rather than tuning site by site:
the coupling is most likely a **flaw in the invariants people reasonably expect of the HIP allocation API** — what
"pinned" means, who owns the mapping, what the runtime tracks, what survives.  The campaign's job is therefore to
**stop relying on those invariants**: if the delivery hands the runtime pages it merely *reads*, and owns
everything else itself, then whatever the murky invariant is, it cannot be reached.

**Step 0 is therefore a re-measurement, not an implementation**: re-establish the problem statement with an
instrument that can carry it (`GREEDY-PURITY.md` §119) on the shape that motivated it (§S3.9's Flash-Next MoE), and
on `radix` (x16) where the staging is cheap.  If the flat result above holds there too, the campaign's remaining
value is exactly what the premise's second half asks for — **one allocation type for every transfer site** — and not
a decode fix.

## What is established (sound, and measured with instruments that can carry the claim)

1. **Load wall time per host shape** (log timestamps at `-lv 4`, `server_run_i: model loaded`, `-n 1`; a 17.5 GB
   `-lm dio` read; the newer clock includes ~1.40 s of context + stage-mirror setup that an earlier number excluded —
   quote deltas, not absolutes):

   | shape | `-lm dio` load | note |
   |---|---:|---|
   | ring, our owned+`mlock`+registered pages, async | **4.70 s** | the fastest; ~1.0 s better than no ring |
   | ring, same pages, blocking per chunk | 3.89 s / 4.70-scale | old clock: 3.89 vs 4.35 no-ring |
   | ring from the driver's `hipHostMalloc` pool | 3.33 s (old clock) | |
   | ring, pageable `malloc` | 3.88 s (old clock) | |
   | no ring, one blocking whole-tensor upload | **5.71 s** | the simplest shape |
   | `mmap` (no staging at all) | **1.91 s** (old clock) | fastest by far; needs the model to fit page cache |
   | ring **built and freed unused** (`spare`) | +1.1 s over no-ring | **`hipHostMalloc` is not free** — the in-tree comment records 2.2 s alloc + 1.1 s free of a ~10 s load |

   So the ring buys ~1.0 s of load and its construction costs ~1.1 s: a grow-only arena is what makes one owned type
   affordable, which is an argument for U3 that does not depend on any decode claim.

2. **Per-copy latency, by host-memory shape** (direct HIP microbenchmarks, issue #434 arm — independent of any decode
   loop): D2H into a **pageable** destination **31.9 µs**, into a **pinned** one **20.6 µs** (+11.3 µs per copy);
   H2D source pageable vs pinned neutral (19.5 / 18.9); a bounce 19.2 µs; **16 copies batched into pinned slots
   behind one sync then memcpy'd out: 5.0 µs per copy**.  On this platform the copy engine's per-copy handoff is
   ~1 µs, against 40-70 µs on Windows (issue #434's reporter) — so a shape conclusion never transfers across that
   line, and the *destination's residency* is the shape lever that does.

3. **The HIP invariants the campaign exists to stop depending on** (each measured or probed, not assumed):
   (a) `hipHostRegister` **alone does not pin** — rocm-systems #14771; the in-tree `src/llama-expert-gtt.cpp` probe
   records the same, which is why the owned shape takes `mlock` as well;  (b) a registered **file-backed
   `MAP_SHARED`** range is re-read from disk after `MADV_PAGEOUT`, so a mapping of the GGUF is never "pinned", and
   unregistering does not restore ordinary page-cache behaviour;  (c) a **VMM `cuMemCreate(HOST)`** mapping is not
   CPU addressable (`hostmap-hazard-probe.cc --cpu-store`), which is why the KV spill cannot join;  (d) the async
   upload ring **snapshots** a host source at issue — a scheduler contract nothing in the backend interface can state,
   so the scheduler's conservative reading is a full drain per split input (measured: 2 drains per decoded token,
   539 ms of host time across a 64-token decode — and **0.0 % end to end**, because the GPU is the limit).

4. **The census to unify: the same "owned, device-accessible, locked" shape already exists four times under three
   names**, and there are 13 host-transfer sites.  See §1 below.  `hipHostMalloc` appears at five of them, a bare
   `cudaMemcpyAsync` at one (the D2H read, which has **no shape policy at all**), and the target shape at four.

## 1. What the tree does today (the census to unify)

| site | shape today | notes |
|---|---|---|
| `src/llama-model-loader.cpp` — per-tensor staging buffer | CPU buft (`malloc`), resized per tensor | the `dio`/blocking path |
| `src/llama-model-loader.cpp` — async-upload ring | `hipHostMalloc` via `ggml_backend_dev_host_buffer_type` | 4 slots × `LLAMA_LOAD_STAGE_MB` (4 MiB), one event per slot |
| `ggml/src/ggml-cuda/ggml-cuda.cu` — `ggml_backend_cuda_host_buffer_type` | `hipHostMalloc` | the model's `ROCm_Host` tensors (input layer, 682 MiB on the 27B) |
| `ggml/src/ggml-cuda/ggml-cuda.cu` — pinned upload cache | `hipHostMalloc`, grow-only | 2.2 s alloc + 1.1 s free of a ~10 s load (its own comment) |
| `ggml/src/ggml-cuda/ggml-cuda.cu` — async input ring, pin chunk | `hipHostMalloc` | per-device bounce buffers; the ring snapshots a host source at issue |
| `ggml/src/ggml-cuda/ggml-cuda.cu` — async **D2H read** (`get_tensor_async`) | **none** — bare `cudaMemcpyAsync`, no bounce, no residency rule | the only site whose default destination is *pageable* (+11.3 µs/copy); U7 |
| `ggml/src/ggml-cuda/ggml-cuda.cu` — KV **pool mirror** (block `0015`) | page-aligned `mmap`, prefix registered, grown on demand | already the target shape, with its "why not `ROCm_Host`" reasoning |
| `ggml/src/ggml-cuda/ggml-cuda.cu` — **stage mirror** (block `0014`) | `mmap` + `MADV_HUGEPAGE` + `mlock` + register | the target shape; `LLAMA_KV_STAGE_HOSTALLOC=1` is its A/B |
| `ggml/src/ggml-cuda/moe-expert-cache.cu` — host-expert pool | `pool_mmap_thp_alloc` / `pool_mmap_thp_pin` | the oldest instance of the target shape |
| `ggml/src/ggml-cuda/ggml-cuda-vmm-region.cu` — KV **spill** | VMM `cuMemCreate(HOST)` | 30.3 GB/s under compute against 55.7 pinned — the one shape *known* worse, for a reason (not CPU addressable) |
| `src/llama-lazy-reader.cpp` + `src/llama-loader-mlock.cpp` | `pread` into destinations owned by others; `mlock_ranges` with the `-lme` hole rule | the largest untested consumer |
| `src/llama-expert-gtt.cpp` | records that `hipHostRegister` alone does not pin | the prior art that made the owned shape take `mlock` too |

## 2. Scope

**In scope**: one allocator API for host-side memory (`owned`, device-accessible, locked, page-aligned, growable),
one implementation per combination, and the migration of every site in §1; the load-time cost of each shape,
measured; the D2H read direction's shape policy and the snapshot contract made expressible; the lazy loader.

**Out of scope**: `--load-mode` *semantics* (`none`/`dio`/`buffered`/`mlock` still name how bytes come off disk — this
campaign makes the transport below them invariant, it does not add modes); the KV window's mechanism or its knobs
(that is `adaptive-kv-stream-comparison`); the VMM/device allocators; non-AMD backends (keep consistent, do not tune).

## 3. Work items

| # | item | why | gate / evidence |
|---|---|---|---|
| **U0** | **Re-establish the problem statement** with a valid instrument: the §S3.9 load-mode matrix (Flash-Next MoE, 3 GPUs, staged window, depth 63 k) under `llama-bench`, all load modes, n>=3 interleaved, on this box **and `radix` (x16)** | the campaign's founding measurement was taken with an instrument that reads up to 27 % low (see the box at the top); until this is re-taken, "the coupling" is unquantified — and the 27B and MoE checks done so far read **flat** (15.12 vs 15.10; ~39.4 t/s across `mmap`/`none`/`dio`/`buffered`) | class-equal rates per mode at n>=3 interleaved, with `GREEDY-PURITY.md` §119's instrument; a *difference* is the campaign's subject, equality retires goal 1 and leaves goal 2 |
| **U1** | **The allocator itself** (API + one implementation: `mmap`+THP+`mlock`+register, page-aligned, **grow-only**), with the two in-tree target-shape users migrated first (pool mirror, stage mirror) | it is the premise's second half: "every transfer buffer on the one known-good type" is only true if there is one type, and grow-only is what keeps it affordable (`spare` costs +1.1 s) | text identity + the owning blocks' gates (`gate-kv-residency.sh`, the campaign's exactness arms); load wall-time per shape recorded |
| **U2** | **`ggml_backend_cuda_host_buffer_type`** (the model's `ROCm_Host` tensors) | five `hipHostMalloc` sites become one; the input buffer is *not* a load lever, so this is consistency + cost | `gate-prefill-logits.sh`, same-seed text |
| **U3** | **The D2H read direction + the snapshot contract** (formerly U7, now promoted: it is the only site with no policy and it is where the measured +11.3 µs/copy lives) | a pageable default destination on the read path, and a scheduler contract the interface cannot state (0.0 % end to end *here*, but that is a Linux-price result and the contract is a correctness matter) | the `-ncmoe`/host-expert arm + text identity; the interface statement is the deliverable |
| **U4** | **The lazy reader** (`--lazy-mode`, `mlock_ranges`, the `-lme` hole) | the largest surface, least measured; it owns residency decisions the others do not | `gate-host-read-transport.sh` (`mlock-hole`/`mlock-nohole`) + text identity |
| **U5** | **The census as a check** (a check that fails when a new host allocation appears outside the allocator) | "unified" only stays true if something checks it | a `scripts/check-*.sh`-shaped check, wired into `validate-set.sh` when this lands |

## 4. Pins (mandatory)

* **A decode rate comes from `llama-bench` at depth** (`-p 0 -n 64 -d <depth> -r >=3`, interleaved between arms) **or a
  warmed server** — never from `llama-cli`'s footer.  `GREEDY-PURITY.md` §119 has the numbers and the reason.
* One arm per process, never two benchmarks at once, `HIP_VISIBLE_DEVICES` pinned on every multi-device arm.
* Every rate carries its text hash; no `-lv` on a rate arm; `load_s` only on a `-lv 4, -n 1` arm (quote deltas).
* On a hosted-expert arm pin `-ncmoe` **and echo the launched argv** (a launcher/`--fit` re-sizing is a placement
  variable — that is how issue #434 lost a comparison).
* Big artifacts never in `/tmp` (tmpfs); traces go to `~/.cache/rdna-boosts/hmu-traces` and are pruned after
  summarising.
* `ROCBLAS_USE_HIPBLASLT=0` on a fresh-process comparison (`GREEDY-PURITY.md` §44); `MOE_EXPERT_HEATMAP=load` on a MoE
  arm so the residency prior cannot select a different kernel set.

## 5. What "done" looks like

1. Every host allocation in the delivery goes through **one** documented API, and U5's census check holds.
2. Every load mode reads the same decode rate (the §S3.9 matrix, `llama-bench`, n>=3 interleaved) — i.e. the
   *invariance* is the acceptance test, and it is measurable without knowing any cause.
3. The load wall-time per shape is recorded and the default is the shape that wins the trade.
4. Each migrated site carries its own gate line; a site that did **not** migrate has its reason written where the
   site is (the KV spill is the precedent).
5. An `ENVIRONMENT.md`/`DIAGNOSTIC.md` row for anything the shape exposes.

**Not a done criterion**: naming the cause.  If the invariance holds, the cause is documentation.

## 6. Hazards already known (do not re-learn them)

* **`llama-cli`'s footer is not a decode measurement** — the reason this campaign lost its first investigation.  See
  the box at the top and `GREEDY-PURITY.md` §119.
* **`hipHostMalloc` is not free**: 2.2 s allocate + 1.1 s free of a ~10 s load on gfx1201 (the pinned-upload-cache
  comment); `spare` (ring built and freed unused) costs **~1.1 s** over no ring.
* **`hipHostRegister` is not a pin** on ROCm (rocm-systems #14771 — a registered range is a GUP/userptr BO), so
  "owned + registered" needs `mlock` too; and **unregistering does not restore ordinary page-cache behaviour**.
* **Registered *file-backed* `MAP_SHARED`** ranges are re-read from disk after `MADV_PAGEOUT` — do not register a
  mapping of the GGUF and call it pinned.
* **A VMM host-location mapping is not CPU addressable** (block `0015`'s mirror comment), which is why the KV spill
  cannot simply join the unified shape.
* **A shape number is per platform and per link**: the Windows per-copy handoff is 40-70 µs against ~1 µs here, so a
  shape conclusion never transfers across that line; say which platform a number came from.
* **An allocation change is invisible to a coherence run**: it moves rates, not text — quote a rate pair or the
  per-copy point, never "the text is fine" alone.  (And per §119, a *rate* needs the right instrument.)

## 7. Governance

* **Nothing is cut until the campaign's investigations conclude** (the maintainer, 2026-12-05).  When it lands it is a
  **block-`0012` amendment** (no new block number): the change spans files `0012` (the loader), `0001`
  (`ggml-cuda.cu`), and `0000`/`0001` (`ggml-backend.h`, `ggml-backend-impl.h`, `ggml-backend.cpp`) — permitted by the
  LAYER model, and the block-boundary call stays the maintainer's.
* The seed arm (`LLAMA_LOAD_ANON_MLOCK`) is **the maintainer's own proposal**, so no external credit is owed; a future
  arm that folds in a contributor's diff takes a `CONTRIBUTORS.md` row as usual.
* Everything here is `wip/`: it is never applied to the fork's `rdna-boosts`, never in `patches/`, and never counted.

## 8. Handover — restart on `radix` (x16)

1. `git -C ~/llama-cpp-rdna-boosts fetch && git checkout wip/host-memory-unification` (the campaign record lives
   there; the delivery repo's `main` and the fork's `rdna-boosts` are untouched by this campaign).
2. `~/llama.cpp` on `radix` is on the canonical r434 tip `79a21bc99` (branch `rdna-boosts`); cut a wip branch from it
   and apply `wip/host-memory-unification/arms/0001-own-ring.patch` only if an arm needs the `LLAMA_LOAD_RING` ladder
   — **U0 does not**: it is `llama-bench` on the unmodified release tree.
3. First measurement (U0), on the unmodified tree, `HIP_VISIBLE_DEVICES=0`:

   ```bash
   M=/llm/models/Qwen3.6/35B-A3B/Q3_K_M/Qwen3.6-35B-A3B-UD-Q3_K_M.gguf   # or the box's own MoE shape
   for lm in mmap none dio buffered mlock; do
     HIP_VISIBLE_DEVICES=0 MOE_EXPERT_HEATMAP=load ./build-rocm/bin/llama-bench \
       -m "$M" -p 0 -n 64 -d 63104 -r 3 -fa on -ctk q8_0 -ctv q8_0 -lm "$lm" --kv-window 8192
   done
   ```
   On this box the same command reads **mapped 39.58±0.60 / 39.39±0.57 against `none` 39.36±1.01 / 39.16±0.86** (and
   `dio` 38.48, `buffered` 38.76 single-run) — i.e. **flat**.  If `radix` is also flat, goal 1 has no object and the
   campaign is goal 2 only.
4. `radix` notes from this session: the box was serving production and was also used by another session's
   `scratch-tree.sh` build; there is a `wip/host-mem-own-ring` branch and a `build-hmu` build dir from this campaign's
   earlier x16 pilot — `rdna-boosts` was left on `79a21bc99` and nothing was pushed from it.

Never applied to `patches/` and never to the fork's `rdna-boosts` from here (§7).
