# STEP 5 — the reach, proved per class (2026-11-28)

Campaign code: [`../../steps/0005-reach-proof.patch`](../../../steps/0005-reach-proof.patch) (delta on 0000-0004; the
series was re-applied to a pristine archive of the tip and reproduces this tree).  Switch:
`LLAMA_STATE_STAGE_PER_DEVICE=1`, default off.

## The instrument this step adds

The census no longer says "N pieces (M tight)"; it names the **three copy classes** and how many pieces each holds,
on both directions, plus two guards:

```
state stage: 109 windows, 226.5 MiB, per-device 637 piece(s) in 2 region(s):
             tight 48 + one-row 589 + strided 0; per-row copies expected 0; host-copy 207997 piece(s), row-aligned 109/109
state stage: 109 windows, 226.5 MiB, per-device 637 piece(s) in 2 region(s):
             1-D 637 + 2-D 0, replicated 13; host-copy 207997 piece(s), row-aligned 109/109 (restore)
```

| class | definition | the copy form it must produce |
|---|---|---|
| `tight` | multi-row, `src_pitch == size` | the backend's tight branch: **ONE** queued copy |
| `one-row` | `n_rows == 1` (one row or one chunk) | the `n_copies <= 1` fallback: **ONE** queued copy |
| `strided` | multi-row, `src_pitch != size` | one copy per row — the class the split itself makes un-tightenable (step 1) |

Guards, both warnings rather than aborts (a census must never fail a run):
`n_tight + n_one == 0` → **VACUOUS arm** (a switch-on flush that tested nothing);
`strided` is reported as `per-row copies expected N`, so a regression to the per-row path is a number in this line, not
something to be discovered from a slow arm.  *(A third guard — "dst_pitch broken" — was written and removed: the region's
pitch **is** `size` by construction (the copy call passes it), and `sl.dst_pitch` is the CALLER's window pitch, so that
check could only ever fire spuriously. It fired on the first run, which is how the mistake was caught before it shipped
into the record.)*

## The proof

**The frontend's class counts and the backend's arm counts are the same numbers**, which is the non-vacuity check that
makes "tight > 0, per-row == 0" a measurement rather than a claim:

| shape | flush | windows | pieces | tight | one-row | strided | backend arms over the run |
|---|---|---|---|---|---|---|---|
| Flash-Next, x8 pair | KV 226.5 MiB | 109 | 637 | **48** | 589 | 0 | **144 = 48 × 3 save flushes**, `arm=tight`, `pitches 512/512` |
| Flash-Next, x8 pair | recurrent/checkpoint 112.6 MiB | 73 | 577 | 0 | 577 | 0 | *(none: every piece is one-row → the `get_tensor_async` fallback, no `d2h:` line)* |
| 35B-A3B gate shape, 2 GPU | KV 165.3 MiB | 80 | 400 | **40** | 360 | 0 | **440 = 40 × 11 flushes**, `arm=tight` |
| 35B-A3B gate shape, 2 GPU | checkpoint 62.8/63.0 MiB | 60 | 360 | 0 | 360 | 0 | *(none)* |
| Flash-Next, **3 devices** | KV 226.5 MiB | 109 | 925 | **48** | 877 | 0 | **144**, `arm=tight` |

`arm=per-row` count on every one of those runs: **0**.  `strided`: **0** — i.e. the class that cannot be fixed by moving
the destination never appears in any shape the delivery validates, so nothing is being swept under it.  Zero `VACUOUS`
and zero warning lines in any arm.

## The 3-device geometry question, closed

Step 0 left this open: with `n_dev = 3` the old destination pitch stayed 2-way (`512/1024`) and the read count stayed 48
while the window count fell 24 → 16, and it was unclear which windows dropped out.  The class histograms answer it —
the window classes are **the same** on 3 devices, only the multi-segment ones scale:

| pieces/window | 2 devices | 3 devices |
|---|---|---|
| `1x13` (mirrored) | 13 windows | 13 windows |
| `2x24` (single run per device) | 24 windows | **24 windows — still 2 pieces** |
| multi-segment (3 runs/device) | `6x36` | `9x36` |
| multi-segment (5 runs/device) | `10x36` | `15x36` |

So those 24 KV windows are read by exactly **2 devices even under a 3-GPU `-sm tensor` split** — the third device holds
no slice of them — which is why the old pitch stayed 2-way and why `tight` is 48 on both geometries.  (Why the split
leaves device 2 empty for those tensors is a loader/split question, not this campaign's; it is *measured* here, not
inferred.)

## Gate

`gate-state-pipe.sh`, switch on: **PASS**, `5/5` restored cycles byte-identical to the synchronous arm on all five arms,
**0.37x** sync (15.5 vs 42.1 ms); `copy0` 0.41x, `pipe1` 0.40x, `read1` 0.66x.  Its own shape's classes are in the table
above.  Flash-Next restored text: `05b1745d26b4`/`e87d5320af4b` (x8 pair) and `1a0016a842ef`/`e87d5320af4b` (0,1,2) —
identical to the reference in every arm.
