# r381 — the fill's own rate decides the staged transport (issues #388 / #389)

Box: 3 x R9700 (gfx1201), ROCm 10.2.0, 32-core, 91 GiB.  **GPU0** is PCIe 5.0 x16 (28.8 GB/s measured) and
**GPU1** is an M.2 x4 slot that measures 14.4 GB/s — the analog of @DanoPTT's PCIe 3.0 x16 link (12.5-13.3 GB/s).
Field shape throughout: Qwen3.8-Flash-Next `GSQ-RCO-IQ3_XXS`, `--n-cpu-moe 47 --host-experts pool`, a 40 012 MiB
host set, `-c 131072 -np 2 --kv-unified -fa on -ctk q8_0 -ctv q8_0 -b/-ub 8192`, an 89 182-token L1 prompt, a
fresh server per visit, greedy.  Harness: `archive/work/issue-388-389/visit.sh` (S1 -> L1 -> S2 -> L2; the directory was in `wip/` until 2026-12-13).

## 1. The probe (the new measurement)

`utilities/h2d-latency/` (pinned, medians, 20-30 reps), and the delivery's own load-time probe (5 x 2 MiB pinned
copies, median):

| box | 4 B round trip | 2 MiB copy | fill @ 2 MiB | 512 MiB ceiling |
|---|---:|---:|---:|---:|
| GPU0, PCIe 5.0 x16 | 37 us | 108 us | **19.4 GB/s** | 28.8 GB/s |
| GPU1, M.2 x4 | 39 us | 181 us | **11.6 GB/s** | 14.4 GB/s |
| the reporter's (his probe 3) | 84 us | 249-274 us | **~7.9 GB/s** | 12.5-13.3 GB/s |

The 512 MiB rates are within 8-16 % of each other; the fill rates are 2.4x apart.  Fit at GPU1:
`lat + piece/bw` = 5 us + 75.6 us/MiB, i.e. the fill is **bandwidth-bound** there; at his box the fit is
92 us + 82.9 us/MiB, i.e. **latency-bound** — 92 us of pure per-copy latency against 137 us of transfer.

## 2. What the two layouts cost (issue #389's "extra 2 GiB")

One visit per arm, GPU1, 89 182-token L1, all four requests' text byte-identical across every arm
(`b9fe6a3762 / 98c4f67d6e / b9fe6a3762 / 923ebdaa5c`, sha256 prefixes of S1/L1/S2/L2):

| | r380 default (carve) | r380 `STAGE_SELECT=0` (no carve) | r381 declined (no carve) |
|---|---:|---:|---:|
| L1 prefill | 2 057.5 t/s | 1 533.1 t/s | 1 533.7 t/s |
| S2 decode | 38.13 t/s | 40.67 | 40.27 |
| L2 decode | 31.62 | 31.90 | 31.72 |
| `SLAB_INIT transport_req` | 1.32 GiB | 0.00 | 0.00 |
| `work=` at the wide drop | 7 104 MiB | 3 648 | 3 648 |
| prefill slab evictions | 3 642 MiB (22 tables) | 316 MiB (2) | 316 MiB (2) |
| re-armed at the drop | 24 tables | 3 | 3 |

**The +3456 MiB is the transport layout, not a wider compute buffer.**  The prefill compute view is 3 328 MiB in
both arms (`compute buffer 3328.00 MiB from the slab work region`); the delta is the region (1 408) + its cushion
(256) + the 1 792 MiB narrow floor the view is placed *above* once a region exists.  The reporter's own numbers
decompose to the same 3 456 MiB (7 296 - 3 840 on his box), which is what his "1408 carve + ~2 GiB extra wide
work" really was.

S2's absolute numbers are weak here (the greedy answer is 62 tokens on this shape, and the delivery's own record
says a 62-token decode is dominated by hit-rate variance); the *structural* numbers above are the finding, and the
reporter's 300-token S2 is what they predict (+2.6 t/s for 896 MiB of carve on his box).

## 3. The gate

`scripts/gate-stage-keepup.sh`, GPU0 and GPU1: **PASS** on both.

| | arm A (default) | arm B (floor 999 = forced decline) | arm C (kill switch) |
|---|---:|---:|---:|
| fill rate printed | 18.7 / 11.6 GB/s | 17.2 / 11.3 | (skipped: the test is off) |
| `transport_req` | 1.32 GiB | **0.00** | 1.32 |
| `work=` at the wide drop | 5 056 MiB | **1 280** | 5 056 |
| prefill evictions | 3 698 MiB | **188** | 3 698 |
| text | `bfe4242c6a53` | `bfe4242c6a53` | `bfe4242c6a53` |

Arm B's `1 280` is the *post-drop* boundary of the `-c 8192 -ub 2048` gate shape (narrow band only); the assertion
is on the difference (>= 1024 MiB) and on the evictions, both of which the arm is exact about.

## 4. Decision

A transport decision is a *link* decision, and it has to be taken from the number the transport actually pays.
The floor is 10 GB/s, between the two measured populations (11.3-19.4 here, ~7.9 there).  A box above it keeps the
exact rule and the exact layout it had; a box below it never carves, so the r368 prefill layout and the arena it
preserves are what it runs.  The corrected verdict lever is `GGML_SCHED_STAGE_FILL_GBPS`; the bisect switch is
`GGML_SCHED_STAGE_FILL_KEEPUP=0`.
