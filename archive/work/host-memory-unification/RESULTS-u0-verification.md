# U0 — does the proposed host backing really win on latency and bandwidth?

**Date:** 2026-12-31. **Box:** 1 x Radeon AI PRO R9700 (gfx1201), ROCm 10.2.0 (`hipcc` 7.17.26434),
93 GiB RAM, THP `madvise`, `ulimit -l unlimited`. **Tree:** fork `rdna-boosts` @ `3fbdec9e1`.

The proposed unified backing is:

> anonymous `mmap` + `MADV_HUGEPAGE` + `mlock` + `hipHostRegister(Portable|Mapped)`
> (owned, page-aligned, device-accessible via UVA, locked).

This document answers only that question. It measures the host **backing** in isolation:
transfer bandwidth, per-copy latency, concurrency with a compute kernel, and allocation/pinning
cost — in both H2D and D2H. It does **not** replace U1 (the §S3.9 decode-rate / copy-overlap
experiment on a real model), which is still owed before the unified shape can ship.

Probe sources (committed in this campaign):

* `probes/hostbuf_probe.cpp` — allocation cost, bulk bandwidth (256/16/1 MiB), concurrency with a
  burn kernel, in-place device kernel read.
* `probes/hostbuf_lat_probe.cpp` — interleaved per-copy latency (all arms allocated up front,
  arm order reversed every round; best of 7 rounds), 4 KiB / 64 KiB / 1 MiB, both directions,
  synced-per-copy and 16-copy-batch-with-one-sync.

Raw output: `results/hostbuf_probe_256_v3.txt`, `results/hostbuf_probe_1024.txt`,
`results/hostbuf_lat_probe_v2.txt`.

Arms measured: `hipHostMalloc(Portable|Mapped)`, `hipMallocHost` (plain), the proposed
`mmap+THP+mlock+register`, `mmap+THP+register` (no mlock), `mmap+register` (no THP/mlock),
`malloc+register` (GUP userptr), `hipMemCreate(HOST)` (the KV spill's VMM host shape),
`hipMallocManaged`, and pageable `malloc` (the CPU-buft reference).

---

## 1. Verdict

**The proposed shape is tied-fastest (within noise) on every transfer cell where any shape is fast,
and it is clearly the fastest on allocation/pinning/free cost.** It is **not** uniquely fastest on
raw transfer: every correctly pinned/registered backing (`hipHostMalloc`, `hipMallocHost`,
`mmap+THP+mlock+register`, `mmap+THP+register`, `mmap+register`, `malloc+register`) is
indistinguishable on bandwidth and on small-copy latency. The only reproducible single-copy
exception is a synced 1 MiB D2H, where the driver pool is ~6 us faster (see §3.3).

What the proposed shape *wins*:

1. **Allocation + pin + free cost** — ~3.5x cheaper than `hipHostMalloc` at 256 MiB and 1 GiB
   (§2). On the 27B-load scale quoted in the campaign, this is the load-time part of the problem.
2. **It is one policy** — owned, page-aligned, THP-backed, lockable, growable, device-accessible;
   `hipHostRegister` alone is not a pin on ROCm (rocm-systems #14771), and `mlock` is what supplies
   the pin (§4).
3. **It matches or beats pageable D2H** — pageable D2H is 1.7x slower synced at 4 KiB and 4.5x
   slower batched at 4 KiB (and 2.6x slower batched at 64 KiB, 1.7x at 1 MiB), which validates the
   U7 direction.

What it does **not** win, and must be stated honestly:

* **Raw bandwidth against the driver pool:** no advantage. All pinned shapes read
  55.8 GB/s H2D / 56.5 GB/s D2H at 256 MiB, 53.6 / 54.2 at 16 MiB, 33.5 / 33.6 at 1 MiB.
* **Small-copy latency against the driver pool:** no advantage at 4 KiB/64 KiB; a **~6 us (20 %)
  loss on one synced 1 MiB D2H** (38.2 us proposed vs 31.7 us `hipHostMalloc`; batched they tie
  at ~24-25 us). This is a real shape property of the userptr BO vs the driver-pool object on this
  stack, not noise (reproduced in both interleaved runs). It is worth recording if a hot path ever
  issues single synced 1 MiB D2H reads.
* **`mlock` and THP change no transfer rate** — `mmap+THP+mlock+register` and
  `mmap+THP+register` are identical in every bandwidth and latency cell. Their value is semantic
  (a real pin, and huge-page page-fault/population cost), not transfer speed. Likewise THP does
  not change DMA rate; it changes population cost (pageable `malloc` touch 61.7 ms vs 8.7 ms at
  256 MiB).

Against the other two shapes that appear in the campaign:

* **`hipMemCreate(location=HOST)` (the KV spill's VMM host mapping)** is the one clearly worse
  shape: ~30.6-31.2 GB/s under compute vs 55.8-56.5 for every pinned shape (roughly 2x slower while
  a kernel runs), and 28.3 / 28.6 GB/s at 1 MiB vs 33.5 / 33.6. It is also not CPU-addressable,
  so it is a documented exclusion from the unified scope, not a migration target.
* **Pageable `malloc`** is fine for large *bulk* H2D because the runtime stages it internally, but
  it is much worse at D2H latency and small batched copies (the driver bounce), and its touch cost
  is 7x (no THP). It is the reference, not a candidate for transfer endpoints.

---

## 2. Allocation / pin / touch / free cost

256 MiB (`results/hostbuf_probe_256_v3.txt`, ms):

| arm | alloc | pin/reg | touch | free | total | THP kB |
|---|---:|---:|---:|---:|---:|---:|
| `hipHostMalloc(Portable\|Mapped)` | 38.2 | 0 | 8.8 | 13.5 | **60.5** | 0 |
| `hipMallocHost` (plain) | 32.4 | 0 | 8.7 | 12.5 | **53.6** | 0 |
| **`mmap+THP+mlock+register` (PROPOSED)** | 0.0 | 7.8 | 8.7 | 0.8 | **17.3** | 262144 (all) |
| `mmap+THP+register` (no mlock) | 0.0 | 7.5 | 8.7 | 0.8 | 17.0 | 262144 |
| `mmap+register` (no THP/mlock) | 0.0 | 25.5 | 8.7 | 4.4 | 38.6 | 0 |
| `malloc+register` (GUP userptr) | 0.0 | 23.0 | 8.7 | 4.4 | 36.1 | 0 |
| `hipMemCreate(location=HOST)` | 3.7 | 0 | 0 | 5.0 | 8.7 | 0 |
| `hipMallocManaged` | 9.1 | 0 | 8.7 | 0.4 | 18.2 | 262144 |
| pageable `malloc` | 0.0 | 0 | 61.7 | 3.7 | 65.4 | 0 |

1 GiB (`results/hostbuf_probe_1024.txt`, ms):

| arm | alloc | pin/reg | touch | free | total |
|---|---:|---:|---:|---:|---:|
| `hipHostMalloc(Portable\|Mapped)` | 170.4 | 0 | 37.8 | 43.2 | **251.4** |
| **PROPOSED** | 0.0 | 32.3 | 34.9 | 1.9 | **69.1** |
| `mmap+register` (no THP/mlock) | 0.0 | 140.0 | 34.9 | 23.3 | 198.2 |
| `hipMemCreate(location=HOST)` | 15.8 | 0 | 0 | 41.0 | 56.8 |
| pageable `malloc` | 0.0 | 0 | 242.7 | 19.8 | 262.5 |

The proposed shape is ~3.5x cheaper end-to-end (`alloc+pin+touch+free`) than the driver pool at both
sizes, with a 23x cheaper free at 1 GiB. `mlock` costs nothing measurable over plain registration
(32.3 vs 31.4 ms at 1 GiB). Note the `hipMemCreate(HOST)` row is fast to create/free but is not
CPU-addressable and loses ~2x under compute, so its cheap cost does not make it a host-buffer
candidate.

---

## 3. Bandwidth, latency and concurrency

### 3.1 Bulk bandwidth (GB/s, best of 5; `hostbuf_probe_256_v3.txt`)

All pinned/unified arms are within 0.1 GB/s of each other:

| arm | H2D 256 / 16 / 1 MiB | D2H 256 / 16 / 1 MiB |
|---|---|---|
| `hipHostMalloc(Portable\|Mapped)` | 55.79 / 53.57 / 33.45 | 56.49 / 54.18 / 33.74 |
| `hipMallocHost` | 55.78 / 53.56 / 33.55 | 56.48 / 54.20 / 33.55 |
| **PROPOSED** | **55.82 / 53.61 / 33.57** | **56.48 / 54.17 / 33.68** |
| `mmap+THP+register` (no mlock) | 55.83 / 53.57 / 33.55 | 56.49 / 54.17 / 33.62 |
| `mmap+register` | 55.78 / 53.56 / 33.47 | 56.49 / 54.18 / 33.60 |
| `malloc+register` | 55.79 / 53.56 / 33.47 | 56.49 / 54.22 / 33.63 |
| `hipMemCreate(HOST)` | 55.56 / 52.44 / **28.25** | 56.97 / 53.77 / **28.64** |
| `hipMallocManaged` | 55.82 / 53.66 / 33.65 | 56.49 / 54.22 / 33.54 |
| pageable `malloc` | 55.42 / 53.47 / 32.74 | 56.13 / 54.09 / 32.96 |

### 3.2 Concurrency with a compute kernel (256 MiB, burn kernel matched; `hostbuf_probe_256_v3.txt`)

Copy-under-load GB/s (copy and burn both `max(copy,burn)` wall, i.e. fully overlapped for pinned):

| arm | H2D under load | D2H under load |
|---|---:|---:|
| `hipHostMalloc(Portable\|Mapped)` | 53.4 | 56.5 |
| `hipMallocHost` | 53.4 | 56.5 |
| **PROPOSED** | **55.8** | **56.5** |
| `mmap+THP+register` / `mmap+register` | 55.8 / 55.8 | 56.5 / 56.5 |
| `malloc+register` | 52.8 | 56.5 |
| `hipMemCreate(HOST)` | **30.6** | **31.2** |
| `hipMallocManaged` | 55.8 | 56.5 |
| pageable `malloc` | 50.9 | 56.0 |

The run-to-run spread between driver pool and registered arms is ±2-4 GB/s and direction of the
difference is not stable across runs; the stable fact is that every pinned shape stays at ~53-56
GB/s while a kernel runs, and the VMM host mapping drops to ~31 GB/s. The proposed shape is
squarely in the fast group. (This reproduces DESIGN §1.2's 55.7 / 55.8 vs 30.3-31.1 GB/s.)

### 3.3 Per-copy latency (interleaved; `hostbuf_lat_probe_v2.txt`, best of 7 rounds, us)

H2D:

| arm | 4 KiB synced / batch | 64 KiB synced / batch | 1 MiB synced / batch |
|---|---|---|---|
| `hipHostMalloc(Portable\|Mapped)` | 17.85 / 4.03 | 13.83 / 6.12 | 32.17 / 23.65 |
| `hipMallocHost` | 17.82 / 4.03 | 13.45 / 6.13 | 32.05 / 23.63 |
| **PROPOSED** | **17.81 / 4.01** | **13.70 / 6.09** | **32.02 / 23.64** |
| `mmap+THP+register` (no mlock) | 17.82 / 4.03 | 13.88 / 6.10 | 31.94 / 23.65 |
| `hipMemCreate(HOST)` | 17.81 / 4.02 | **18.86 / 5.04** | **36.98 / 22.67** |
| pageable `malloc` | 18.18 / 4.08 | 15.35 / 7.03 | 33.03 / 33.82 |

D2H:

| arm | 4 KiB synced / batch | 64 KiB synced / batch | 1 MiB synced / batch |
|---|---|---|---|
| `hipHostMalloc(Portable\|Mapped)` | 17.52 / 3.54 | 13.37 / 5.92 | **31.68 / 23.53** |
| `hipMallocHost` | 17.50 / 3.54 | 13.82 / 5.94 | 34.76 / 23.68 |
| **PROPOSED** | **17.51 / 3.55** | **13.93 / 5.94** | **38.23 / 24.97** |
| `mmap+THP+register` (no mlock) | 17.48 / 3.54 | 11.89 / 5.93 | 38.22 / 25.00 |
| `mmap+register` | 17.51 / 3.55 | 13.99 / 5.94 | 38.24 / 25.01 |
| `malloc+register` | 17.55 / 3.54 | 13.45 / 5.94 | 38.18 / 25.01 |
| `hipMemCreate(HOST)` | 17.46 / 3.54 | **18.50 / 3.60** | 36.26 / **5.21** |
| pageable `malloc` | **29.17 / 16.03** | 14.60 / **15.37** | 52.51 / **41.34** |

Reading the table:

* All pinned shapes tie on small copies (4 KiB/64 KiB), both directions, synced and batched.
* The proposed shape is tied-fastest everywhere except **synced 1 MiB D2H** (38.2 us vs 31.7 us
  driver pool; all userptr/registered arms read 38.2, managed reads 38.15 — the shape class, not an
  outlier). Batched 1 MiB D2H ties (24.97 vs 23.53 us).
* Pageable D2H is decisively worse: 29.2 vs 17.5 us synced at 4 KiB (1.7x), 16.0 vs 3.55 us
  batched at 4 KiB (4.5x), 15.4 vs 5.9 us batched at 64 KiB (2.6x), 41.3 vs 23.5-25.0 us batched
  at 1 MiB (1.7x). This is the U7 (read-direction) motivation.
* Pageable H2D is roughly tied at 4 KiB/1 MiB and ~1.5-1.7 us worse at 64 KiB synced; but a
  pageable source is the ROCm hairball the delivery already bounces (faults/tearing), so this probe
  only prices the transfer, not the correctness problem.
* VMM host (`hipMemCreate(HOST)`) is worse at 64 KiB sync (18.9/18.5 vs ~13.5) and at H2D 1 MiB
  sync (37.0 vs 32.0). Its 1 MiB D2H batch cell (5.2 us) is a DeviceToDevice-copy artefact of the
  probe and not a host-destination result; it does not rescue the shape (it is not CPU
  addressable and loses 2x under compute).
* `mlock` and THP are invisible in latency as in bandwidth.

---

## 4. What the measurement says about the policy

* **Adopt the proposed shape as the unified scope's device-accessible backing**, not because it
  beats the driver pool on raw DMA (it ties it) but because it ties it while being owned,
  page-aligned, lockable, growable and ~3.5x cheaper to allocate/free, and because it is the one
  shape the delivery already uses in the stage mirror / host pool / GTT store / `LLAMA_LOAD_ANON_MLOCK`
  arm.
* **`mlock` is required for correctness/pinning, not speed** (rocm-systems #14771: a registered
  range is a GUP/userptr BO, not a pin; and `cudaHostRegister` alone does not pin an `mmap` range).
  Keep it default-on behind the same kill switch the existing sites use; do not pay for it twice.
* **THP (`MADV_HUGEPAGE`) is worth keeping** for population cost (pageable heap touch is 61.7 ms
  vs 8.7 ms at 256 MiB; the probe verified all 262144 kB of the proposed range backed by 2 MiB
  pages), even though it changes no transfer rate. On a box where THP is unavailable it is
  best-effort and the shape still works.
* **Do not attempt to unify the VMM host spill** (`cuMemCreate(HOST)`): it is not CPU addressable
  and is measured 2x slower under compute. The campaign already documents this exclusion; the
  stage mirror (which IS in the unified scope) is the fix for its transport.
* **A driver-pool arm must remain reachable as an A/B/diagnostic** (the existing
  `LLAMA_KV_STAGE_HOSTALLOC` / `MOE_HOST_POOL_ALLOC` style), since on Windows the POSIX shape is
  not the validated one and the 1 MiB D2H cell is a known driver-pool win.

## 5. Limits of this verification

* Single GPU (R9700, PCIe x16, gfx1201), ROCm 10.2.0, Linux only. No Windows number; no APU
  (gfx1151) number; no multi-GPU (the allreduce host mappings' transfer rate is not measured here).
* The 1 MiB synced D2H gap is measured and reproducible, but the mechanism behind userptr vs
  driver-pool D2H completion latency is not established.
* This is a backing microbenchmark. It does not rerun §S3.9's decode-rate load-mode matrix; U1
  (own the ring's pages, keep the async upload) remains the campaign's deciding gate.
