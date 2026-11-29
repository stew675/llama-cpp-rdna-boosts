# STEP 4 — the restore mirror, and the single region leaves the pinned set (2026-11-28)

Campaign code: [`../../steps/0004-restore-mirror.patch`](../../../steps/0004-restore-mirror.patch) (delta on 0000-0003;
the whole series re-applied to a pristine archive of the tip and reproduces this tree).  Switch:
`LLAMA_STATE_STAGE_PER_DEVICE=1`, default off.

## What changed

`llama_io_read_host` gains `flush_async_dev()`: the inverse splice (the caller's interleaved blob → one contiguous copy
per piece per row into its device's packed region, through the same `llama_state_copy_pieces`/`COPY_THREADS`
machinery), then each piece is written **from the region of the device that owns it** — one 1-D H2D when the piece's
rows are contiguous inside that device's slice (`src_pitch == size`) or when it has one row, the 2-D form otherwise.
Same pack-a-group / queue-a-group overlap the single-region path uses, and one backend sync at the end (the restore
needs no events: nothing is copied out afterwards).

Because both directions now take the per-device path, `state_stage()` is **never called** on a switch-on run: the
single region is only allocated by a *fallback*.  That is what removes the ~2x pinned footprint steps 2-3 carried.
Measured: with the switch on, a full Flash-Next run logs **zero** `state stage: dest …` lines.

## The bug the oracle caught, and what it changed in the design

The first switch-on run at this step **tore the restored text**: `A again` read `2b51628e2fb1` where the reference is
`05b1745d26b4`.  The gate passed (its shape has no such windows), so this is exactly the case the probe's sha arm
exists for.  Bisect: synchronous restore correct → the *save* was fine; `PIPE_GROUPS=1` and `COPY_THREADS=0` unchanged
→ not an overlap or thread race; a read-back self-check showed the device held **exactly** the region's bytes (0 of 637
pieces differ) → the write was right but *incomplete*.

Cause: **a `MIRRORED` window is read from one device but its write must reach every device.**  The plan is
read-shaped, and a `MIRRORED` piece names `device = 0`; writing only that copy left every other device's copy holding
the *previous* state, which the next compute reads.  Flash-Next's state has 13 such windows in the KV flush and 1 in the
recurrent flush — a hybrid model's recurrent state is mirrored — and the gate's 35B shape has none, which is why only
this arm saw it.

Fix, in the design rather than in the consumer: `struct ggml_backend_split_piece` gains a **`mirrored`** flag (set by
the walker's `MIRRORED` branch), and the restore fans a replicated piece out to every device.  Step 1's claim that the
setter's direction is "the same list with roles swapped" was **wrong** and is corrected.  The unit test now asserts
`the flag is set exactly for a MIRRORED window` (`mirrored 1` on the two MIRRORED cases, `mirrored 0` on all others,
24/24 pass), so the finding is permanent rather than a comment.

## Numbers

| arm | step 0 (r378) | step 3 (save only) | step 4 (both) |
|---|---|---|---|
| Flash-Next "A again" | 1 094.0 ms | 715.7 ms | **673.5 ms** |
| Flash-Next "B again" | 963.9 ms | 667.5 ms | **585.0 ms** |
| `gate-state-pipe` pipe / sync | 1.53x | 0.45x (18.68 / 41.56) | **0.38x (15.8 / 42.1)** |
| `KV_WINDOW=4096` | 0.55x | 0.47x (20.2 / 43.3) | **0.43x (18.5 / 43.4)** |
| 3-device "A again" | 974.2 ms | 680.6 ms | **629.1 ms** |
| pinned stage remembered | 240 MiB (1 region) | 240 + 240 MiB (both) | **240 MiB (set only)** |

Text: every arm byte-identical to its synchronous control (`05b1745d26b4`/`e87d5320af4b` on the x8 pair,
`1a0016a842ef`/`e87d5320af4b` on 0,1,2).

## Gates

| arm | result |
|---|---|
| `gate-state-pipe.sh`, switch **on**, default | **PASS**, `5/5` restored cycles byte-identical on all five arms, **0.38x** |
| switch **on**, `KV_WINDOW=4096` | **PASS**, 5/5 byte-identical, **0.43x** |
| switch **off** | PASS, **1.60x** — the fallback path, unchanged (steps 0-3: 1.52-1.61x) |
| 1-GPU inertness (`NGPU=1 NCMOE=40`), switch on | PASS, **zero** `per-device` lines |
| 3-device arm, switch on | text identical to the 3-device synchronous arm |
| `tests/test-backend-meta-plan` | 24/24, now including the `mirrored` flag assertion |
| `check-gpu-faults.sh` | kernel journal + the arms' logs clean |

## Carried forward

* **`LLAMA_STATE_DEV_CHECK`** is a temporary campaign test hook (it re-reads every written piece and compares it with
  its region).  It is off by default and cost nothing in these arms; it is owed either removal or a `DIAGNOSTIC.md`
  row at promotion — it is what localised this step's bug, so the campaign keeps it until step 7.
* On **3 devices** the synchronous *save* is still faster than the batched one (step 3's finding, unchanged): the
  conversion's win there is the restore, and the natural next question is whether a 3+ device config should prefer the
  staged arm — a **policy** decision, not part of this campaign's scope.
