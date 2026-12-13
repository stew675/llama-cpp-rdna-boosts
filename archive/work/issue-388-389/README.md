# issue-388-389 -- the staged fill's own rate, and what a transport region costs a gather

> **CLOSED at r381 (2026-11-29), ARCHIVED 2026-12-13.**  Both GitHub issues were resolved by one mechanism: the fill's effective rate at
> one DMA's granularity is measured at load, and a link below `GGML_SCHED_STAGE_FILL_GBPS` carves no transport region
> at all.  The record is `WORKLOG.md` 261129.008, `benchmarks/2026-11-29-stage-fill-keepup.md`, `INVARIANTS.md` r381
> and `scripts/gate-stage-keepup.sh`; this directory keeps the harness and the five visit arms it was measured on,
> and that benchmark now points here.  It is not an open campaign and it is not a stub: the work is in `patches/` and
> the docs named above.

## The two issues, one mechanism

* **#389** (@DanoPTT): a short decode after a long prefill is 21 % slower on r369+ than on r368, "even with staging
  off".  His decomposition: a 1 408 MiB carve the selector never uses (`transport_used=0.0` in every visit) plus
  "about 2 GiB of extra wide work" he could not account for.
* **#388** (same reporter): a fresh server lands in one of two deterministic states; in the slow one the gather's
  measured host read is 15-20x higher (2.73 against 0.14-0.18 MB/tok), so the r375 selector correctly measures the
  state and then picks **staging**, which costs him 10-15 % of prefill on an already slow start.

One sentence covers both: **the transport region was being carved for a fill that cannot pay for it.**  A staged fill's
advantage is the copy engine's overlap, and the overlap only exists if the fill is faster than the compute it hides
behind.  The policy priced that with the 512 MiB H2D calibration (the link's ceiling) while a fill issues one ~2 MiB
DMA per host run of experts and serializes them.

## The numbers (see `benchmarks/2026-11-29-stage-fill-keepup.md`)

| box | 512 MiB | fill @ 2 MiB | staging vs gather |
|---|---:|---:|---|
| GPU0, PCIe 5.0 x16 | 28.8 GB/s | 19.4 GB/s | **+19 %** |
| GPU1, M.2 x4 (the PCIe-3.0-x16 analog) | 14.4 GB/s | 11.6 GB/s | **+34 %** |
| the reporter's | 12.5-13.3 GB/s | ~7.9 GB/s | **-10 % .. -38 %** |

The pyramid a gather-only prefill was paying, measured on GPU1 (field shape, 89 182-token L1):

| | with the carve | without |
|---|---:|---:|
| `SLAB_INIT transport_req` | 1.32 GiB | 0.00 |
| `work=` at the wide drop | 7 104 MiB | 3 648 |
| prefill slab evictions | 3 642 MiB (22 tables) | 316 (2) |
| re-armed at the drop | 24 tables | 3 |
| prefill compute view | **3 328 MiB** | **3 328 MiB** |

The last row is the answer to his open question: there was never a wider compute buffer to find.  The 3 456 MiB is
the region (1 408) + its cushion (256) + the 1 792 MiB narrow floor the prefill view is placed *above* once a region
exists.

## The harness

* `visit.sh TAG [ENV=V ...]` -- one fresh server visit in his shape (S1 -> L1 89k -> S2 -> L2, `-np 2 --kv-unified`,
  `GEN` tokens per request, default 300), writing `runs/TAG/{S1,L1,S2,L2}.json` plus a per-request log slice.
  `DEV` picks the card: **1** is the M.2 x4 slot, the analog of his PCIe 3.0 x16 link; 0 is PCIe 5.0 x16.
* `l1-90k.txt` -- the 89k-token prompt the campaign used (a copy of the archived harness's).
* `runs/` -- the five arms behind the record (NOT committed: `runs/` is gitignored, as in every campaign here): `base-r380` (the pre-fix build), `gather-r380`
  (`GGML_SCHED_STAGE_SELECT=0`), `fixA-r381` (the fix on GPU1), `gpu1-declined` (the decline forced with
  `GGML_SCHED_STAGE_FILL_GBPS=20`) and `gpu0-r381`.

Reproduce an arm:

```bash
cd ~/llama-cpp-rdna-boosts/archive/work/issue-388-389
DEV=1 timeout 400 ./visit.sh my-arm                       # this box's own verdict
DEV=1 timeout 400 ./visit.sh my-declined GGML_SCHED_STAGE_FILL_GBPS=999   # force the decline
```

The gate (`scripts/gate-stage-keepup.sh`) is the sanctioned version of the same three arms, on `llama-cli`.

## What is NOT fixed

* The **cause** of the per-start bimodality itself (his arena hit rate 0.9701 against 0.9495 with an identical
  residency map and stand-down set) is upstream of the transport, and it does not reproduce on any of our three
  links (14.4, 28.7 and 55 GB/s).  What is fixed is that a slow start can no longer also flip the transport into the
  path that loses 10-15 %, and can no longer cost the arena the 3 456 MiB pyramid.
* A box whose fill PASSES the floor but whose volume rule says gather still pays the carve for that prefill.  The
  load-time verdict is the honest place to decide; a runtime release would have to move the prefill view mid-graph.
