# STEP 7 — flip the default: `LLAMA_STATE_STAGE_PER_DEVICE` is ON (2026-11-28)

Campaign code: [`../../steps/0007-default-on.patch`](../../../steps/0007-default-on.patch) (delta on 0000-0006).
Step 6 (the output / layer-input decision) is [`../step6-2026-11-28/SUMMARY.md`](../step6-2026-11-28/SUMMARY.md).

`state_stage_dev_on()` now reads `e == nullptr || atoi(e) != 0`: the per-device set is the **default**, and
`LLAMA_STATE_STAGE_PER_DEVICE=0` is the kill switch that restores the single-region (r378) path.  `AGENTS.md`'s
default-on policy: a beneficial, gated feature ships ON and the variable exists only to turn it off.  The switch — and
the single-region path — are deleted after one release has run with it on (step 7.1's second half, owed at promotion).

## Why it is safe to default on (the numbers, all measured in this campaign)

| fact | where |
|---|---|
| gate **0.37x** the synchronous arm with it on, **1.58x** with it off (`copy0` 0.42x, `pipe1` 0.40x, `read1` 0.65x) | step 3-6 arms + this step |
| `KV_WINDOW=4096`: **0.43x** on, and the windowed shape was never owed to the campaign (r378 already reads 0.55x there) | step 4-6 arms + this step |
| restored text **byte-identical to the synchronous arm**, 5/5 cycles × 5 arms × both modes | `gate-state-pipe.sh` every step |
| Flash-Next (hybrid, the MIRRORED class the gate cannot see): `05b1745d26b4` / `e87d5320af4b` on the x8 pair, `1a0016a842ef` / `e87d5320af4b` on 3 devices — identical to steps 0-5 | `out-default-on/`, `out-default-3dev/` |
| the census: **144 `arm=tight`, 0 `arm=per-row`**, `tight 48 + one-row 589 + strided 0` (both geometries) | same logs |
| per-token rates unchanged (66.28 / 105.51 / 68.84 t/s on the three baseline configs, vs 65.76 / 101.92 / 68.71 before) | `../step6-2026-11-28/BASELINE.md`, `step6-bench.txt` |

## What this step verified, arm by arm

| arm | result |
|---|---|
| **default** (no env var), Flash-Next x8, `LLAMA_STATE_TIMING=1` | shas `05b1745d26b4` / `e87d5320af4b`, `tight 48 + one-row 589`, **144 `arm=tight`**, 0 per-row — the switch-on path, reached with no variable set |
| **`LLAMA_STATE_STAGE_PER_DEVICE=0`** (the kill switch) | shas identical, **144 `arm=per-row`**, `state get: 109 pieces … enqueue 312.75 ms` and "A again" **1 083 ms** — the r378 behaviour reproduced exactly, so the fallback is intact |
| **default, 3 devices** (`DEVS=0,1,2`) | `1a0016a842ef` / `e87d5320af4b`, `tight 48 + one-row 877`, 144 tight, 0 per-row (= step 5's 3-device arm) |
| **default, 1 GPU** (35B gate shape, `DEVS=0`) | **zero** `state stage: per-device` lines — the path declines on a non-meta output device by construction; `state stage: dest …` (the single region) and no `d2h:` lines; shas `19581e27de7c` (A) / `e3b0c44298fc` (B) / `b094f542189c` (C) |
| **default, 1 GPU, Flash-Next** — the campaign's own model, host experts pinned: `-ncmoe 48 -lme mirror --lazy-mode off -c 65536` | **inert as designed**: 0 `state stage: per-device` lines, the single region only (`dest ROCm_Host on ROCm0, 240.0 MiB (226.5 MiB requested)`), **0 `d2h:` lines** (one device means every window is already one contiguous copy), state save **11.73 ms** for 226.5 MiB (enqueue 0.10, copy+wait 11.14 ms = 19.9 GiB/s).  Text `a2731686e343` / `e87d5320af4b`, **byte-identical to its own `LLAMA_STATE_ASYNC=0` arm** — the 1-GPU text is a per-device-count reference and must not be compared with the x8 pair's |
| `gate-state-pipe.sh`, **default** | **PASS**, 5/5 byte-identical, **0.37x** (15.5 vs 42.0 ms) |
| `gate-state-pipe.sh`, **default + `KV_WINDOW=4096`** | **PASS**, **0.43x** (18.2 vs 42.6 ms) |
| `scripts/check-gpu-faults.sh` | clean (kernel journal + every arm log) |

After the run, the whole series (`0000`..`0007`, in order, onto a pristine `git archive` of `release.json`'s tip)
reproduces the live tree **byte for byte** (whole-tree `diff -r`, not only the touched files).

**The 1-GPU Flash-Next arm is worth keeping in mind** (it is the inertness arm on the model every number of record in
this campaign was taken on, not only on the 35B): `-ncmoe 48 -lme mirror --lazy-mode off` fits the 70 GiB IQ3_XXS tree
in ONE 32 GiB card with 40 925 MiB of host experts **pinned**, and the state path is correctly untouched there — the
campaign's switch changes nothing on a single device, and the restored text equals the synchronous arm's.  One odd number in the first run
is recorded as an **unexplained transient, not a property**: the 245.6 MiB flush read at **0.9 GiB/s** (save 325 ms)
in that batched arm and **255 ms** in the synchronous arm, but an identical repeat of the shape reads the *same* flush
at **13.95 ms (17.2 GiB/s) / 58.4 ms save**, and an in-run A/B settles what it is not:

* **not host-expert streaming contention** (the hypothesis worth testing here): with `-lme mirror` the run has
  40 925 MiB of pinned experts and an 18 % arena-miss rate (45 580 reaches/turn), and the save that follows the
  32-token decode still reads at 17-21 GiB/s; putting a **5 s idle gap** before the request that triggers the save
  leaves the flush unchanged (11.21 → 11.66 ms on the same 245.6 MiB);
* **not the campaign's path**: the synchronous arm (no stage at all) showed the same 255 ms in its own run;
* **not the stage's grow** (`dest … 256.0 MiB` is logged 53-63 ms before the flush in *both* the slow and the fast
  run), and not the compute-buffer drop / 24-table `moe_cache_rearm`, which happens at the same relative point in
  every run.

So the state path is unaffected by the contention this shape creates — four runs of it read 245.6 MiB at
13.95 / 13.96 / 11.21 / 11.66 ms — and the one 261 ms reading is a transient of that single run.

## Still open in step 7 (each is deliberately NOT done here)

1. **Delete the switch and the single-region path** — after one release has run with it on.  Until then the kill
   switch is the only way back, so both paths must stay consistent.
2. **One walker** (7.2): `ggml_backend_meta_get_tensor_impl` / `set_tensor_impl` should consume
   `ggml_backend_meta_split_plan` instead of walking the geometry a second time.  This is a *refactor of the meta
   backend's read/write walkers*, i.e. the exact place step 4's MIRRORED bug came from; it needs its own session and
   the plan oracle (`tests/test-backend-meta-plan`) extended to hold the real walkers together, not a tail-end edit.
3. **`ggml_cuda_rows_to_host`'s arms** (7.3): **do not delete either** — this step's census reaches both.
   `per-row` is 144 reads on the kill-switch arm and 1 760 on the gate's fallback arms; `staged` is reached 440 times
   by the gate's synchronous arms.  Recorded so a future reader does not delete them on the strength of the
   switch-on census alone.
4. **Promotion** (7.4) is a **block decision — the maintainer's** (`AGENTS.md`: always ask before creating or
   renumbering a block).  The ladder is listed in the handover §5.4 and README §6.
5. **Doc debts** (7.5), owed at promotion, not before: `DIAGNOSTIC.md`'s `LLAMA_STATE_TIMING` row now also describes
   the tensor name on the `d2h:` line; an `ENVIRONMENT.md` row if the switch ships (as an opt-**out**); the
   `patches/README.md` block-12 note; `CONTRIBUTORS.md` + a `Co-authored-by` trailer if any of PR #375 ships; and
   `LLAMA_STATE_DEV_CHECK`'s removal or a `DIAGNOSTIC.md` row.
