# The per-TU device codegen cost — all three levers measured (`TODO` #473 retires), 2026-12-13

`TODO` #473 asked for the `-j`/memory curve (lever 1) and, if it was run, a device opt-level A/B (lever 2);
lever 3 (monolithic-TU splitting) was the structural option behind them.  All three are measured below, on the
r511 tree (`0a1b92307`, tree `bc285e2d`), and **none of them is a lever this delivery should pull**.  The item
closes with numbers instead of intent, and the one durable output is the parallelism guidance in `BUILDING.md`.

**Box.** Ryzen 9 9950X3D, **16 cores / 32 threads**, 91 GiB RAM, `/tmp` = tmpfs 46 GiB, `/home` = xfs,
ROCm 10.2.0-gfx120X, gfx1201.  Every arm is a **cold** `ggml-hip` build (319 device TUs) from an empty build
directory with `-DGGML_CCACHE=OFF`, so each arm really pays every translation unit; the cmake line is
`~/bin/build-llama-rocm`'s verbatim (same `FA_QUANTS`, same `gfx1201`, same include-order guard).

## The shape of the cost (why "the fat link" is not a link)

There is **no cross-TU device link in this build** (no `-fgpu-rdc`).  Each `.cu` compiles its *whole* device IR
itself (`-flto=full -flto-unit`) and code-generates it in one `clang-linker-wrapper` pass
(`--device-compiler=…=-O3 -flto=full`); that step looks like a link, and it is the TU's O3 codegen.  So the
backend is already a collection of 319 independent TUs (319 separate `clang` processes, no final device link),
and the cost is **per TU**, additive, single-threaded inside a TU.

Measured on the delivery's widest kernel TU, `mmvf.cu` (its dispatch instantiates 32 `ncols_dst` shapes × the
block-size and fusion axes) — one compile, `-O3`, cold:

| what | wall | CPU | peak RSS | object |
|---|---:|---:|---:|---:|
| `mmvf.cu`, `-O3` (what the delivery ships) | **257.8 s** | 255.8 s | 2.04 GB | 46.32 MB |
| `mmvf.cu`, `-O1` | 140.7 s | 139.3 s | 2.06 GB | 50.61 MB |

`TODO` #473's headline (258 s, 45 % available at `-O1`, ~2 GB per TU) reproduces exactly; `-O3 + -fno-lto` does
not reach the device link (identical object size), as the item says.

## Lever 1 — the `-j` / TMPDIR curve: no memory bound, only SMT

Full `ggml-hip` target, cold, `-DGGML_CCACHE=OFF`, TMPDIR on tmpfs except where noted.  "peak /tmp" is the
sampler's peak occupancy of the staging filesystem (the `.hipfb` images), "avail" the minimum `MemAvailable`.

| `-j` | wall | CPU (user) | `sum/j` | max RAM used | min avail | peak `/tmp` |
|---:|---:|---:|---:|---:|---:|---:|
| 8 | 739.3 s | 5 733.6 s | 717 s | 16 GiB | 74 GiB | 2 GiB |
| **16** | **392.1 s** | **5 892.4 s** | 368 s | 18 GiB | 72 GiB | 2 GiB |
| 24 | 368.3 s | 7 861.3 s | 328 s | 20 GiB | 70 GiB | 2 GiB |
| 24, TMPDIR on xfs (`/home`) | 373.1 s | 7 865.8 s | 328 s | 20 GiB | 70 GiB | — |

**The item's premise is refuted, and it is the premise that made lever 1 look free.**  It predicted ~48 GB of
RSS at `-j 24` against 46 GiB of RAM, and a 1.8 GiB tmpfs image per TU competing with the page cache.  Measured:
the *widest* TU peaks at 2.04 GB, the whole build never used more than 20 GiB, **70 GiB stayed available**, and
the tmpfs occupancy of all in-flight images together peaked at ~2 GiB (they are transient).  Moving `TMPDIR` to
a real disk changes nothing (373 s against 368 s, inside run-to-run noise).  **`-j` is not memory-bound on this
box; the wide `-j` is safe.**

What the curve does show is **SMT**, and it is the one real result here.  This CPU has 16 physical cores:

* `-j 16` = one job per physical core: 392 s for 5 892 s of CPU (15.0× parallel efficiency, `sum/j` + 6 %).
* `-j 24` = 1.5 jobs per core: 368 s for 7 861 s of CPU — **6 % less wall for 33 % more CPU**, i.e. it buys the
  last few seconds of wall clock with hyperthread contention and power.
* `-j 8` is simply starved (739 s) — the build is not latency-bound.

**Guidance (now in `BUILDING.md`):** `-j` = the physical core count is the sane default (same wall within a few
percent, a quarter less CPU); a wide `-j` is legitimate when wall clock is the only thing that matters, which is
the case for the off-host image build (`-j$(nproc)` in `.devops/rdna-rocm.Dockerfile`) — it is measured-safe,
not a defect.  No delivery change.

## Lever 2 — the device opt-level A/B: 24 % off the build, 5.2× off prefill.  Refuted

Arm B is the same tree configured with `-DCMAKE_HIP_FLAGS_RELEASE="-O1 -DNDEBUG"` in its own build directory
(`CMAKE_HIP_FLAGS` — and the `-isystem` include-order guard — untouched, the form `TODO` #473 specifies).  The
flag does reach device codegen: the driver propagates it as `--device-compiler=amdgpu-amd-amdhsa=-O1`, and both
the per-TU wall clock and the instance measurements below move.  Build cost, cold, `-j 16`:

| arm | `ggml-hip` wall | CPU | whole build (backend + cli/bench/perplexity) |
|---|---:|---:|---:|
| `-O3` (shipped) | 392.1 s | 5 892 s | 427 s |
| `-O1` | **298.7 s** (−23.8 %) | 4 431 s (−24.8 %) | 334 s (−22 %) |

The 45 % per-TU figure does not survive to the whole build because ~25 % of a TU's wall clock is the host pass
and the per-TU fixed overhead (measured directly in lever 3 below).  Runtime, same tree, same box, `llama-bench`
(`-r 3` dense / `-r 2` MoE), `HIP_VISIBLE_DEVICES` pinned:

| shape | arm | pp512 | pp2048 | tg128 |
|---|---|---:|---:|---:|
| Qwen3.5 4B Q8_0, 1 GPU | `-O3` | 8 386.59 ± 433.84 | 7 332.61 ± 10.32 | 106.69 ± 0.11 |
| | `-O1` | **1 628.19 ± 0.37** (−80.6 %) | **1 568.20 ± 1.48** (−78.6 %) | 103.91 ± 0.03 (−2.6 %) |
| Qwen3.6 35B-A3B Q8_0, 3 GPU `layer` | `-O3` | 4 240.91 ± 113.86 | — | 98.52 ± 0.90 |
| | `-O1` | **1 348.39 ± 17.11** (−68.2 %) | — | 96.69 ± 1.02 (−1.9 %) |

**Where it goes** (`test-backend-ops perf`, `MUL_MAT` type_a=q8_0, one device): the prefill GEMM family collapses,
the decode family does not.

| op case | `-O3` | `-O1` |
|---|---:|---:|
| `m=17408 n=512 k=5120` (prefill, mmq) | 82.85 TFLOPS | **12.57 TFLOPS** (6.6× slower) |
| `m=4096 n=512 k=14336` (prefill, mmq) | 79.53 TFLOPS | **12.86 TFLOPS** (6.2× slower) |
| `m=4096 n=1 k=14336` (decode, mmvf) | 930.28 GFLOPS | 928.56 GFLOPS (−0.2 %) |

So the loss is the hand-unrolled quantized GEMM at width: `-O1` does not run LLVM's loop unroller, so the
delivery's `#pragma unroll`-structured inner loops and its manual vector packing lose their schedule.  The decode
kernels are launch/latency-bound at width 1 and are indifferent.

**The arithmetic does not move** — this is a pure schedule change, so no gate could have caught it from the
text side:

* `scripts/gate-prefill-logits.sh` (base recorded from the `-O3` build, candidate `-O1`):
  **mean KLD 0.000000, same-top-p 100.000 %** — identical logits.
* Same-seed greedy text (`Qwen3.5 4B Q8_0`, seed 42, `--temp 0`, `-n 32`): **sha `b065f37593b3`, 147 chars, both
  arms**.

**Verdict:** `-O1` is a **−24 % build for a −5.2× dense / −3.1× MoE prefill**.  It is not a trade this delivery
can make, and it is not a close call that a further gate could rescue — the prefill loss is 4-6× in the kernel
family that owns the shape.  `-O2` was measured in the item at 239.4 s against 256.7 s per TU (7 %) with an
identical object size (46.26 vs 46.32 MB): **7 % is not a lever**, and an opt-level change still owes the whole
perf ladder, so it is not taken either.  **Leave the device opt level at `-O3`.**

## Lever 3 — monolithic-TU splitting: the cost is additive, so there is nothing to reclaim

`mmvf.cu` split by its `ncols_dst` dispatch into equal pieces, each compiling as its own TU with the same command
line (`-O3`, cold) — the exact shape "many small TUs" would have:

| split | TUs | each | total | vs whole |
|---|---:|---|---:|---:|
| whole | 1 | 257.8 s | **257.8 s** | — |
| halves (16 cases each) | 2 | 90.4 s + 170.7 s | 261.1 s | **+1.3 %** |
| quarters (8 cases each) | 4 | 38.2 + 58.1 + 79.6 + 95.6 s | 271.5 s | **+5.3 %** |

The per-TU work is **additive**: two halves cost the whole, four quarters cost 5 % more, and the extra is a
per-TU fixed overhead of ~4.6 s (host pass + the wrapper/link step).  There is **no superlinear LTO term** to
harvest here, so `TODO` #473's premise for lever 3 ("LTO cost is superlinear in IR size") is refuted for this
backend: splitting a TU does not make the total codegen cheaper, it makes it very slightly dearer.

What splitting *does* buy is orthogonal and already understood:

* **incremental rebuild scope** — a kernel-shape edit rebuilds one small TU (~38-96 s) instead of the whole one
  (258 s).  That is the `fa-tu-decoupling` axis, and it is the reason `S1`/`S2` shipped at r508/r509 while the
  rest of that campaign closed as not-taken;
* **tail parallelism** — the longest piece is 95.6 s instead of 257.8 s.  It is worth nothing at `-j 16` here:
  the cold build's wall (392 s) is only 24 s above its `sum/j` lower bound (368 s), so the widest TU is not the
  binding constraint at that width (it would matter on a build whose job count is small relative to the TU set).

The `ncols_dst` axis itself is **not prunable** (the other way to make the TU smaller): the 32 cases are reachable
through `MMVF_MAX_BATCH_SIZE_FLAT` (`MMVF_MAX_BATCH_SIZE` 8 × the hc/flat 4-column form), so this is not an
`#411`-class dead-instance prune.

## What this leaves, and the re-entry condition

Three levers, three refutations, no delivery change:

1. **`-j`** — not memory-bound (70 GiB free, 2 GiB of tmpfs images); use the physical core count unless wall
   clock is all that matters.  Documented in `BUILDING.md`.
2. **Device opt level** — `-O3` stays; `-O1` is −24 % build for −5.2×/−3.1× prefill.
3. **TU splitting** — total cost is additive, so it is an incremental-rebuild lever only, and that axis is closed.

The real build-time lever for this backend is therefore *what gets instantiated* and *what an edit rebuilds*, not
how one TU is compiled — i.e. the `#411`-class packaging prunes and the TU-decoupling axis, both already decided.
**Re-entry:** only a compiler-side change to how the device LTO step is scheduled (e.g. a `ThinLTO` device path,
which needs `-fgpu-rdc` and therefore a whole-program device link this build does not have), or a new opt-level
that does not disable unrolling.
