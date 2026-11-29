# PR #375 — the comparison, and a reply draft (`@briansp2020`)

**Why this file exists.**  Brian's report is why this campaign exists: the diagnosis in PR #375 was right, its
measurements are why the step-0 census was taken, and its `0001` is the reason the *copy layer* was ruled out as the
place to fix the problem.  Nothing of PR #375's code ships (the fix is the destination, not the copy), so the reply owes
an explanation — and this is the table that explains it.  Every number below is measured on this box (gfx1201, ROCm
10.2, Flash-Next GSQ-RCO IQ3_XXS, x8 pair `HIP_VISIBLE_DEVICES=0,2`, `-sm tensor`); sources are in
[`PR375-ASSESSMENT.md`](PR375-ASSESSMENT.md), `logs/arms-2026-11-28.txt`, `logs/step{3,4,6,8}-2026-11-28/`.

---

## The table (put this in the reply)

| | **r378 base** | **PR #375 `0001`** | **what shipped** (campaign steps 0-8) |
|---|---|---|---|
| where the interleave is paid | *nobody fixed it*: one 1-D copy per row | **inside the copy**: a 2-D D2D gather into a per-(device, stream) staging pair, then a chunked 1-D D2H into that device's pinned bounce, then a host scatter **from a `cudaLaunchHostFunc` callback** | **nowhere**: the destination is one packed pinned region per device, so the copy is already tight; the interleave is ordinary host work in the existing `llama_state_copy_pieces` list |
| 2-D D2H | not issued (r364's rule) | the owner arm issues one, legal only on the destination's owner | **not issued at all**, by construction |
| owner query / peer grant | n/a | `hipPointerGetAttributes` owner check, plus the grant question on the 2-D arm | none |
| rests on | — | a **driver contract** (stream-ordered host callbacks), proven box-local | a **data layout** (nothing exotic) |
| extra resources | — | 16 MiB VRAM + 16 MiB pinned per (device, stream) | same pinned bytes as before: the cap stays a **total**, not per device |
| restore direction | untouched | untouched (save-only) | converted as well — and it found/fixed a MIRRORED write fan-out bug |
| **save of a 226.5 MiB state** (3 saves, same arm) | 428.7 / 505.1 / 375.8 ms | 82.0 / 96.8 / 39.3 ms | **73.2 / 87.5 / 22.0 ms** |
| enqueue inside that save | 313.3 ms | 0.6-4.6 ms | **1.2-2.0 ms** |
| **restore turn** ("A again", same prompt) | 1 092.9 ms | 687.3 ms | **661.4 ms** (633.9 ms on 3 devices) |
| **`gate-state-pipe.sh`** save+load | 64.7 ms = **1.53x** the synchronous arm | 18.8 ms = **0.45x** | **15.2 ms = 0.36x** |
| same, `KV_WINDOW=4096` | 23.9 ms = 0.55x | 23.4 ms = 0.54x | **18.5 ms = 0.43x** |
| queued copies on the pathological read | 207 408 (one per row) | 0 per-row (gathered) | **144 tight, 0 per-row** (the census proves it per class) |
| 566 MiB state (above the cap) | 84.6 / 88.3 / 77.4 ms | `0002` **156.2 / 98.7 / 99.4 ms** (a regression on this box) | unchanged (the batched path is not used above the cap) |
| restored text | reference | identical | identical — to the **synchronous** arm, cycle by cycle, on every arm |

Read the 0.36x-vs-0.45x row with care: `gate-state-pipe` times **save + load**, and PR #375 only converts the save.

---

## The reply, drafted

> Thanks Brian — and thank you for the measurements.  Your report is why this got fixed properly, so I want to explain
> what we shipped and why it isn't your patch.
>
> **Your diagnosis was right and it is now the record.**  Reproduced on r378: a 226.5 MiB state saved in 428-505 ms,
> with 313 ms of that inside the enqueue, because the async path issues one 1-D copy per token row (207 408 queued
> copies on this shape, ≈1.5 µs each).  Your `0001` takes that to 0.6-4.6 ms of enqueue and 39-97 ms of wall, and the
> text is identical in every arm — measured here, not just on your box.
>
> **What we did instead of merging it: we moved the destination, not the copy.**  The reason that read is strided is
> that both `state_stage()` and `output_host_buft()` allocate from *simple device 0's* pinned type, so every device of a
> `-sm tensor` split reads into one device's allocation at that allocation's row pitch.  Three fixes had each paid that
> interleave inside the copy — r362's 2-D D2H, r364's per-row 1-D, and your gather + `cudaLaunchHostFunc` scatter.  The
> campaign gives each device its own **packed** pinned region, sized from a split plan the Meta backend now exposes, so
> every piece is one tight 1-D copy onto the device that owns its destination and the interleave becomes ordinary host
> work in the existing copy machinery.  That retires, for these destinations, the 2-D D2H (never issued, not "refused
> and retried"), the peer grant, the owner query, the per-row fallback, the per-(device, stream) staging pair and the
> host callback — i.e. the one part of your design that rests on a driver contract rather than on a data layout.
>
> | | r378 base | your `0001` | what shipped |
> |---|---|---|---|
> | save, 226.5 MiB (3 runs) | 428.7 / 505.1 / 375.8 ms | 82.0 / 96.8 / 39.3 ms | **73.2 / 87.5 / 22.0 ms** |
> | enqueue inside it | 313.3 ms | 0.6-4.6 ms | **1.2-2.0 ms** |
> | restore turn | 1 092.9 ms | 687.3 ms | **661.4 ms** |
> | `gate-state-pipe` (save+load) | 1.53x sync | 0.45x | **0.36x** |
> | `KV_WINDOW=4096` | 0.55x | 0.54x | **0.43x** |
> | above the cap, 566 MiB | 84.6 / 88.3 / 77.4 | `0002`: 156.2 / 98.7 / 99.4 | unchanged |
>
> Two halves of the submission cannot come back, and the numbers say why: **the owner-2D arm** issues exactly the copy
> r364 exists to forbid (it is only legal because the issuing device owns the destination), and dropping it measured as
> nil — 34.6-101.0 ms gather-only against 39.3-96.8 ms with both arms, inside noise.  **`0002`** (the state copy in
> rounds) is a regression here on a 566 MiB state (84.6/88.3/77.4 -> 156.2/98.7/99.4 ms) and it re-opens the banded
> copy that was declined at r173; the 17-20 s agent save it was aimed at is the per-row async read, which `0001`
> removes on its own.
>
> The whole campaign is written up in the repo under `archive/work/state-stage-per-device/` (per-step records, the invariants it
> had to learn — a MIRRORED window is read from one device and must be written to all — and a CPU-only oracle that
> drives the read and the write through the same split plan).  It **shipped in `v18-919794500-r379`**, default on,
> with `LLAMA_STATE_STAGE_PER_DEVICE=0` as the kill switch — thank you for reporting it, the census in your report is
> what the fix is measured against.
>
> It is recorded in `CONTRIBUTORS.md` as **reported**, with a `Reported-by:` trailer in the block that carries the fix
> (block 12) — your diagnosis is what started it.  No code of yours ships, so a co-author trailer would be wrong; if
> you'd rather it were recorded differently, tell me and I'll change it.

Keep the last paragraph only if the maintainer wants the credit row (the campaign's `CONTRIBUTORS.md` decision is the
maintainer's; the identity from the submission is `bsp2020 <bsp2020@gmail.com>` / `@briansp2020`).

## Where the reply goes, and what must be true when it is sent

* It is a comment on **PR #375** in this repo (`github.com/stew675/llama-cpp-rdna-boosts/pull/375`).  The PR itself
  stays **closed-not-merged** as a submission, or is closed as superseded when the campaign is promoted — the
  maintainer's call; `held-pr375/` keeps the patches verbatim either way.
* The reply must not be sent before the promotion's gate ladder has run: it says "ships in the next release".
* If the maintainer wants the credit row, add it in the same change as the promotion (a `CONTRIBUTORS.md` row with
  credit form `reported`, which `scripts/check-credit.sh` accepts), and then the reply may say it is done rather than
  offered.
