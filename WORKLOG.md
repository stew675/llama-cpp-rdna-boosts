# WORKLOG — the dated delivery record

**Today's entries are here, newest first.  Every earlier day is in [`archive/worklog/`](archive/worklog/), one
file per day (`WORKLOG-YYYYMMDD.md`, newest first inside the file), and the table at the end of this file indexes
them.**  That keeps the current day in front of you without a second place to look for it, and the record still
has exactly one entry point.

**Recording work.**  Add the entry at the top of this file with the id `YYMMDD.VVV`: `YYMMDD` is the real local
calendar date, and `VVV` is a per-date sequence that increases in file order, so the topmost entry of a day
carries the highest number.  Never invent or extrapolate a future date, and never reuse an id.

**At the first entry of a new day**, move the previous day's entries into
`archive/worklog/WORKLOG-<that day>.md` (file header in the same form as its neighbours) and add its row to the
index below.  That is the whole roll-over: one move, one row.

A reference written `WORKLOG.md` 261124.012 means entry `261124.012` — it is in this file if it is today's,
otherwise look its day up in the index.

## 261128.023 (r379-wip) -- `state-stage-per-device` STEP 7.2: ONE walker -- the meta backend's read and write consume the split plan, and the oracle caught a latent write asymmetry

**What.**  `steps/0008-one-walker.patch`: `ggml-backend-meta.cpp` walked the split geometry three times (the write,
the read, and step 1's plan).  The write and the read now consume the plan through one helper
(`ggml_backend_meta_plan_pieces`), so the geometry is interpreted once, the direction is stated once (`mirrored`), and
the ragged ends of a write are the plan's own geometry (one one-row plan per ragged row, clipped).  ~341 lines of
duplicated walk became ~120.  Kept and NAMED as not-geometry: `SPLIT_AXIS_PARTIAL` (every device holds the same
numbers, the caller's are their sum, so a write divides by the contributor count -- the plan distributes bytes, it does
not scale them) and the fused tail zero-fill (policy, writes bytes the caller did not ask for).

**Why it matters, measured.**  Step 4's MIRRORED bug was a consumer re-deriving a direction from a read-shaped list.
The oracle now holds the plan to BOTH implementations: `tests/test-backend-meta-plan.cpp` gained a write direction per
case (write through the buffer, scatter the same blob through the plan, require every device slice to match byte for
byte), **24/24** over 2 and 3 devices x column/row/deep splits x segments+repeats x `Q8_0` x sub-windows x MIRRORED.
On its first run it aborted: **a windowed write to a row-split (axis-1) 2-D tensor was impossible** -- the setter's
chunk unit there is `nb[2]`, the whole tensor, so any smaller window tripped its alignment asserts.  The getter has a
special case for exactly that shape (the MTP draft head's row subset) and the setter never did; nothing in the delivery
writes such a window today, so it was a latent asymmetry of precisely the class the collapse removes, and it now works.

**Verified on the step-8 build.**  Flash-Next state arm x8 pair `05b1745d26b4`/`e87d5320af4b` (= every earlier step),
`tight 48 + one-row 589`, 144 `arm=tight`, 0 per-row; 3 devices `1a0016a842ef`/`e87d5320af4b` (= step 5/7.1); 1 GPU
Flash-Next with host experts pinned `a2731686e343`/`e87d5320af4b` (= step 7.1), no per-device line, no assert;
35B + DFlash2 `draft acceptance = 0.95833` (= before).  `gate-state-pipe` **0.36x** sync and **0.43x** with
`KV_WINDOW=4096`, 5/5 cycles byte-identical on every arm; `gate-meta-seg-drain` (90 drains, one text over 4 loads);
`gate-ckpt-reuse`; `gate-spec-reuse-window` (6/6 turns); `gate-prefill-logits` **mean KLD 0.000000, same-top-p 100 %**;
`check-gpu-faults` clean.  `tests/test-llama-context` and the delivery's own gates are owed at promotion.

**Series.**  `0000`..`0008` applied in order to a pristine `git archive` of the amended delivery tip (`3a4a96b61`,
tree `8e21d5625`) reproduces the campaign tree byte for byte.  Nothing in `patches/`, no block, no knob moved.

## 261128.022 (r378 amendment) -- block 09: `uses_dft()` now names `draft-dflash2` and `draft-lilicorr` -- the re-base forgot them, and an arm was measuring `none` in their name

**The defect.**  `common_params_speculative::uses_dft()`/`has_aux()` (delivery code, block 09, 2026-10-21) gate the draft
model's load, its context, the MoE draft reserve and the preload.  Upstream **#32016** (`32bdc3a89`, 2026-11-14)
introduced the `draft-dflash2` and `draft-lilicorr` *types*; the r328 re-base extended `need_n_rs_seq()` in the same
struct and left `uses_dft()` as it was.  So `--spec-type draft-dflash2 -md <head>` loaded **no drafter** (one WRN,
"no enabled speculative type drafts with a model") and every such arm silently measured `--spec-type none` -- which is
exactly what `wip/prefill-decode-arms-v2` recorded on 2026-11-24 ("`none` == `draft-dflash2`", read there as evidence
that the arm allocated no second compute buffer).  Found while building a speculator arm for
`wip/state-stage-per-device` (r378), reproduced against `bin-r378base`.

**The fix** (block 09 amended, `common/common.h` only): both types join the predicate, with a comment that `uses_dft()`
and `need_n_rs_seq()` must move together when a new model-drafting type arrives.  **Verified at the amended tip**
(`3a4a96b61`, tree `8e21d5625`): `--spec-type draft-dflash2 -md <DFlash2 head>` now drafts --
`draft acceptance = 0.95833 (23 accepted / 24 generated)`, identical to the `-md`-alone auto-detect arm and the same
greedy text (`sha c79283fa2303`, and the same text as the plain no-drafter arm); `--spec-type none -md` still ignores
the drafter (its one WRN) and a no-`-md` run is unchanged.  `draft-lilicorr` follows the same path but has no arm on
this box (no LiliCorr head -- `TODO`).

**The cut.**  `~/llama.cpp`'s block 09 was amended (`git commit --amend`, author and date preserved) and blocks
10-0300 replayed onto it (`git rebase --onto`, clean); the working chain's tip moved `d4dd34a93 -> 3a4a96b61` and its
tree `976fd14dc -> 8e21d5625`, with **only `common/common.h`** differing.  `patches/` regenerated from it (0009's body
plus the `From` lines 0010-0300), `rdna-boosts-all.patch` regenerated, and `release.json` refreshed with the canonical
chain rebuilt from the new patches by `scripts/apply-all.sh` at `919794500`: **tip `1395b8cbe`, tree `8e21d5625`**, and
the two optional artifacts' trees refreshed (they still cut and apply strictly on the new default tree; `0100` alone
`2d7fb0a09`, `0101` alone `26cac2b27`, both `2ada31312`).  `scripts/validate-set.sh` **green** end to end (checksums,
fresh-tarball strict apply, conflict scan, both optional artifacts, the file-set reconciliation 582 files / 193 defines /
609 envs / 14 options with 0 unexplained, and the system-header closure check).

**State of the record.**  The `release` label stays `v18-919794500-r378` and the r378 tag's artifacts are unchanged, so
the in-tree `patches/`, `rdna-boosts-all.patch` and `release.json` are **ahead of the tag** and ride the next cut --
which is the upstream re-base already scheduled for 2026-11-29 (announced by the maintainer), so no revision is spent on
this.  The fork's `rdna-boosts` branch and the container images are part of a release, not of an amendment; both stay
with r378 until that cut.  `wip/prefill-decode-arms-v2`'s 2026-11-24 row is *annotated by this entry*, not rewritten
(dated records are not edited in place), and `TODO` now carries the `draft-lilicorr` arm as an accepted limitation.

## 261128.021 (r379-wip) -- `state-stage-per-device` STEP 7.1: the per-device state stage is the DEFAULT, and the kill switch reproduces r378 exactly

**What.**  `steps/0007-default-on.patch`: `state_stage_dev_on()` reads `e == nullptr || atoi(e) != 0`, so the per-device
pinned set is the default and `LLAMA_STATE_STAGE_PER_DEVICE=0` is the kill switch (`AGENTS.md`'s default-on policy --
a beneficial gated feature ships on, the variable only turns it off).  The single-region path stays as that switch's
fallback until one release has run it on; its deletion, and the switch's, are the next step (and the promotion itself
is a block decision).

**Verified on five shapes, not only on the gate.**  Default (no variable): Flash-Next x8 pair -- `05b1745d26b4` /
`e87d5320af4b`, `tight 48 + one-row 589 + strided 0`, **144 `arm=tight`**, 0 `per-row`; 3 devices -- `1a0016a842ef` /
`e87d5320af4b`, 144 tight; **1 GPU -- zero `state stage: per-device` lines** (the path declines on a non-meta output
device and the single region serves the flush); `gate-state-pipe.sh` **0.37x** the synchronous arm and
`KV_WINDOW=4096` **0.43x**, 5/5 cycles byte-identical; and 1 GPU on **Flash-Next itself** with the host expert set
pinned (`-ncmoe 48 -lme mirror --lazy-mode off` — 70 GiB IQ3_XXS in one card, 40 925 MiB of experts non-swappable)
is inert as designed: single region only, **no** per-device line and **no** `d2h:` line, 226.5 MiB flushed in
11.73 ms, text identical to that shape's own synchronous arm.  The kill switch gives **144 `arm=per-row`**, `state get: 109
pieces ... enqueue 312.75 ms` and "A again" **1 083 ms** with the same restored text, i.e. r378 reproduced exactly.

**One rule recorded for the future reader.**  Neither `ggml_cuda_rows_to_host` arm may be deleted on the strength of a
switch-on census: `per-row` is what the kill-switch arm (144 reads) and the gate's switch-off run (1 760) reach, and
`staged` is what the gate's **synchronous** arms use (440).  A deletion needs a census from the arm that would lose the
caller.  The one-walker refactor of the Meta backend's read/write walkers is left as its own session -- that is where
step 4's MIRRORED bug came from.

**State.**  Eight campaign patches (`0000`..`0007`), verified to apply **in order** to a pristine `git archive` of the
release tip and to reproduce the campaign tree byte for byte; `main` untouched, nothing in `patches/`, no block, no
release gate moved.  Records: `wip/state-stage-per-device/logs/step7-2026-11-28/SUMMARY.md`, `INVARIANTS.md`
r379-wip 261128.021, `wip/CAMPAIGNS.md`.

## 261128.020 (r379-wip) -- `state-stage-per-device` STEP 6: the output read IS multi-row on every speculator step, and converting it is a measured loss -- so step 6 is the census, not a copy-path change

**Baseline first (the handover's §1.5).**  `logs/step6-2026-11-28/BASELINE.md`: 66.28 +/- 0.75 (Flash-Next x8 pair),
105.51 +/- 1.75 (35B `-ncmoe 10`, x8) and 68.84 +/- 1.06 t/s (3 devices) at `-p 0 -n 128 -r 3`; the state arms still
read the step-5 numbers (shas, `tight 48 + one-row 589`, 144 `arm=tight`, 0 per-row); and the reachability question
answered by measurement rather than inference.

**What the reachability arms found (three corrections to the handover, all measured).**

1. **The logits read is multi-row whenever a speculator verifies** -- `d2h: dev 0/1 'result_output' arm=per-row
   496640 B x 4 rows, pitches 496640/993280`, 8 reads over 4 rounds -- so the population is on the per-token path of
   every speculative arm, and it is exactly the shape issue #313's abort recorded (`5 copies`).  At `n_outputs == 1`
   there is **no census line at all** (`n_copies == 1` takes the plain contiguous `get_tensor_async`), as the handover
   said.
2. **The layer-input extraction is NOT per-row on this shape** (its tensor reads contiguously), and the 17-row / 1 KiB
   reads the handover attributed to it are the **draft context's KV cache** (`cache_k_l*` / `cache_v_l*` views).
   `--spec-type draft-dflash2` also loads **no draft at all** on this build (`uses_dft()` omits `DFLASH2`, so `-md` is
   ignored with a WRN); `-md` alone auto-detects and works.
3. **A pre-existing abort, reproduced on `bin-r378base`**: `llama-bench -p 512 -n 0 -embd 1` on **Flash-Next** trips
   the `tensor read out of bounds` assert in `decode` (qwen4exp asks `n_outputs * n_embd_out` of a shorter tensor).  The
   35B is the embeddings arm; this one is reported, not fixed here.

**Why the answer is "no copy-path change" (handover outcome (c)), with numbers.**  The per-row form costs ~1.5 us of
submission per row; these rows are 496 640 B, so a 4-row read saves **12 us** by becoming 2 copies, while the host
splice that replaces the interleave costs **52 us** (4 MiB at the measured 80.3 GB/s host memcpy) -- a 4x loss.  And the
existing pinned foreign-owned destination is itself the cheap choice: `LLAMA_OUTPUT_PINNED=0` (pageable) reads
**227.0 t/s** against **240.4 t/s** pinned on the DFlash2 arm (3 interleaved reps), text identical
(`sha=c79283fa2303`) on both.  So the rule stays what r364 made it -- "never a 2-D D2H", enforced where the copy is
issued -- and a per-device output stage would add host traffic to buy nothing.

**What the step ships instead.**  `steps/0006-census-names.patch`: the `d2h:` line now **names the tensor** (with
`(unnamed)` for a tensor without a name).  It is what made the identification above possible -- a verify-batch logits
read and a batch-embeddings read are the same size and row shape, and only the name separates them.  No copy path, no
kernel, no numerics changed, so `gate-state-pipe.sh` (0.37x, `KV_WINDOW` 0.43x, 5/5 byte-identical, switch-off 1.58x
fallback control) plus the per-token rates and `check-gpu-faults.sh` (clean) are the whole ladder; `gate-prefill-logits`
is not owed and `validate-set.sh` is not touched (campaign-only code).

**Records.**  `wip/state-stage-per-device/logs/step6-2026-11-28/` (`BASELINE.md`, `SUMMARY.md`, the `reach-*` and
`out-df2-*` arm logs, `gate-step6-on`, `gate-step6-on-window`, `gate-step6-off`); README §3.7 amended and §5 item 6
marked DONE; `INVARIANTS.md` r379-wip 261128.020.

## 261128.019 (r379-wip) -- `state-stage-per-device` pauses after STEP 5: a handover for steps 6-7, and a correction -- this campaign fixes no abort

**Why the pause.**  Step 6 touches the per-token output read (a hot path) and was going to be taken at the tail of a
long session; a fresh one with its own context is the better call, so the campaign's live state was written down as
[`wip/state-stage-per-device/HANDOVER-step6-7.md`](wip/state-stage-per-device/HANDOVER-step6-7.md): the branch and
commits, the scratch tree and binaries, what steps 0-5 did and measured, the machinery to reuse (the plan query, the
reader helper, the two `flush_async_dev` bodies as the template), step 6's measured scope and constraint, step 7's list
(flip, delete, one walker, the promotion ladder and the doc debts), the seven traps that already bit, the four decisions
only the maintainer can take, the command ladder and the definition of done.

**The correction it carries.**  I had been describing step 6 as the r364 abort fix.  Checked against the tree: there is
**no 2-D Device->Host copy left in the CUDA backend** -- all three remaining `cudaMemcpy2DAsync` calls are `HostToDevice`
-- so r364 already guarantees the refusal cannot fire and **no abort is live**.  The campaign removes a *cost* (r364's
per-row price: 207 408 queued copies -> 144 tight) and, for the destinations it allocates, the *shape* that made a 2-D
D2H tempting (the thing PR #375's owner-2D arm reached for).  A second measured fact sharpens step 6: at
`n_outputs == 1` the logits read is already ONE 1-D copy per device per step and no `d2h:` line in any full server run
comes from the output path -- so per-device output buffers would *add* a host splice per token, and step 6 must either
target the multi-row population (layer-input extraction, batch embeddings) or measure the per-token cost first.
README §0, §3.7 and §5 step 6 are corrected in place, and `INVARIANTS.md` records the correction (r379-wip of this
date) including the general lesson: a campaign document can overstate its own value, and one `grep` of the copy calls
is the check.

**State at the pause.**  Six commits on `wip/state-stage-per-device` (`925c2950`, `7815b12a`, `c32cf73d`, `9d9aae2f`,
`90a31481`, `01d4bfc5`); `main` untouched at `2d4fb02f`; nothing in `patches/`, the switch is default **off**, the
series applies in order to `release.json`'s tree and reproduces the tree; `~/llama-scratch` holds the series plus a
current build, with `bin-r378base` as the reference.  On the x8 pair the state save went **428.30 -> ~76 ms**, the
restore turn **1 094 -> 673 ms**, `gate-state-pipe` **1.53x -> 0.38x** sync, with text byte-identical to the synchronous
arm on every arm and every mode.

## 261128.018 (r379-wip) -- `state-stage-per-device` STEP 5: the reach is proved by counting classes, and the 3-device geometry question is closed

**What.**  `wip/state-stage-per-device/steps/0005-reach-proof.patch` turns the census into the non-vacuity instrument
the campaign owed: on both directions it names the **three copy classes** -- `tight` (one queued copy), `one-row` (one
queued copy via the `n_copies <= 1` fallback), `strided` (one copy per row, the class the split makes un-tightenable)
-- reports `per-row copies expected N`, and warns `VACUOUS arm` when a switch-on flush has neither a tight nor a
one-row piece.

**The proof is arithmetic, not timing: the frontend's class counts equal the backend's arm counts.**  Flash-Next's KV
flush is `tight 48 + one-row 589 + strided 0` and the run issues **144 = 48 x 3** `arm=tight` reads at
`pitches 512/512`; the 35B gate shape is `tight 40 + one-row 360` and issues **440 = 40 x 11**; the 3-device run is
`tight 48` -> 144.  `arm=per-row` is **0** in every one of those runs, and `strided` is **0** on every validated shape
-- so the class that cannot be fixed never appears in the delivery's shapes, and a future shape that reaches it shows
up as a number instead of a slow arm.

**One guard was written, fired on its first run, and was wrong** -- recorded because a guard that fires on a correct
build is worse than none: the region's pitch IS `size` by construction (the copy call passes it) while `sl.dst_pitch`
is the CALLER's window pitch, which is expected to differ.  It was removed in the same step.

**Step 0's open geometry question is closed.**  With 3 devices the window classes are the *same* (`1x13, 2x24, 9x36,
15x36` against `1x13, 2x24, 6x36, 10x36`); only the multi-segment classes scale with the device count.  So those 24 KV
windows are read by exactly **two** devices even under a 3-GPU `-sm tensor` split -- which is why the old destination
pitch stayed 2-way and why `tight` is 48 on both geometries.  (Why the split leaves the third device empty for those
tensors is a loader question, measured here and not inferred.)

**Gates.**  `gate-state-pipe.sh`, switch on: PASS, five arms `5/5` restored cycles byte-identical to the synchronous
arm, **0.37x** sync (15.5 vs 42.1 ms).  Flash-Next text `05b1745d26b4`/`e87d5320af4b` (x8 pair) and
`1a0016a842ef`/`e87d5320af4b` (0,1,2), identical to the reference in every arm.  Zero VACUOUS/warning lines in any arm.
Series 0000..0005 re-applied to a pristine archive, tree identical.

**Next.**  STEP 6: the output and layer-input buffers on the same plan -- the split `result_output` read that actually
aborted in r364 (5 rows, device 1) and `buf_layer_inp`, with `LLAMA_OUTPUT_PINNED=0` as the A/B and a multi-row
`-sm tensor` arm.  That is the maintainer's open scope question (its own r364-abort fix, or part of this campaign).

## 261128.017 (r379-wip) -- `state-stage-per-device` STEP 4: the restore mirror, a MIRRORED-write bug the gate could not see, and the single region leaves the pinned set

**What.**  `wip/state-stage-per-device/steps/0004-restore-mirror.patch` mirrors the restore: the inverse splice (the
caller's interleaved blob into each device's packed region) then one 1-D H2D per piece (2-D only for a multi-row piece
whose device rows are strided).  With both directions converted, **`state_stage()` is never called on a switch-on
run** -- a Flash-Next run logs **zero** `state stage: dest ...` lines -- so only the per-device set is pinned and the
~2x footprint steps 2-3 carried is gone (240 MiB for the 226.5 MiB flush, not 480).

**A real bug, caught by the sha oracle and fixed in the design.**  The first switch-on run **tore the restored text**:
`A again` read `2b51628e2fb1` where the reference is `05b1745d26b4`.  Bisect: synchronous restore correct (the save was
fine), `PIPE_GROUPS=1` and `COPY_THREADS=0` unchanged (not an overlap or a thread race), and a read-back self-check
showed the device held **exactly** the region's bytes (0 of 637 pieces differ) -- so the write was right but
*incomplete*.  Cause: **a `MIRRORED` window is read from one device and must be WRITTEN to all of them**; the plan is
read-shaped and names `device = 0`, so a restore wrote one copy while every other device kept the previous state.
Flash-Next's state has 13 such windows in the KV flush (a hybrid model's recurrent state is mirrored) and the gate's
35B shape has **none** -- which is why `gate-state-pipe.sh` passed 5/5 while the model tore.  Fix: the plan carries a
`mirrored` flag (walker's `MIRRORED` branch), the restore fans such a piece out to every device, step 1's "same list
with the roles swapped" claim is corrected, and `tests/test-backend-meta-plan.cpp` now asserts the flag is set *exactly*
for a MIRRORED window.  The finding is recorded in `INVARIANTS.md` as a general rule, including the fact that the
gate's shape cannot see this class.

**Numbers.**  `gate-state-pipe` **0.38x** sync (15.8 vs 42.1 ms; 0.45x at step 3) and `KV_WINDOW=4096` **0.43x**;
Flash-Next "A again" **673.5 ms** (step 0: 1 094.0, step 3: 715.7) and "B again" **585.0 ms**; 3-device "A again"
**629.1 ms** (step 0: 974.2).  Every arm's text byte-identical to its synchronous control.

**Gates.**  `gate-state-pipe.sh` PASS on five arms with 5/5 restored cycles byte-identical, default **and**
`KV_WINDOW=4096`; switch-off PASS at 1.60x (fallback untouched); 1-GPU arm PASS with zero `per-device` lines; 3-device
text identical to its sync control; `tests/test-backend-meta-plan` 24/24; `check-gpu-faults.sh` clean.  Series
0000..0004 re-applied to a pristine archive and reproduces the tree.

**Carried.**  `LLAMA_STATE_DEV_CHECK` (the read-back self-check that localised the bug) is a temporary test hook, off
by default; it is owed removal or a `DIAGNOSTIC.md` row at promotion.  And step 3's 3-device finding stands: the
synchronous *save* is still faster there -- that is a policy question for a later decision, not this campaign.

**Next.**  STEP 5: the census must prove the reach at the pair level and the arms must cover the 3-device geometry --
i.e. the step that turns "the numbers moved" into a recorded, per-class proof before the output/layer-input step.

## 261128.016 (r379-wip) -- `state-stage-per-device` STEP 3: the per-row class is gone (312 -> 1.8 ms enqueue), the splice is free, and the text is byte-identical on every arm

**What.**  `wip/state-stage-per-device/steps/0003-tight-read-splice.patch` adds `flush_async_dev()` to the save side:
it walks the flush through the split plan, issues **one row-block copy per piece onto the device that owns that
piece's destination** (`dst_pitch = size`, so the copy is tight) and then splices the packed per-device slices into
the caller's blob through the existing `llama_state_copy_pieces` / `LLAMA_STATE_COPY_THREADS` machinery.  The
structure is the single-region path one level down (same group plan, same one-event-per-(backend, group), same
group -> copy-out order), and the fallback is the old code byte for byte.  New public helper
`ggml_backend_meta_split_reader()` names the (backend, tensor) pair that reads one device's slice.
`LLAMA_STATE_STAGE_PER_DEVICE=1`, default off.

**The census reaches the campaign's target in this one step.**  Flash-Next, nch 15 500, x8 pair: the KV flush's 48
`arm=per-row` reads at `pitches 512/1024` (207 408 queued copies) become **144 `arm=tight` at `pitches 512/512`** with
**zero** `per-row` and **zero** `staged`; enqueue **312.29 -> 1.77 ms**, `copy+wait` **71.40 -> 23.27 ms (9.5 GiB/s)**,
`prompt cache save took` **428.30 -> 76.03 ms**, "A again" **1 094 -> 716 ms**.

**The one predicted risk is measured away.**  The splice is **207 997** contiguous host copies for that flush (one per
piece per row -- the caller's blob interleaves the devices), and the timed host side *falls*: the old 71.4 ms was
dominated by waiting on the per-row DMA pipeline, not by the memcpy.  So the interleave MOVE is free, as designed, and
that is a measurement rather than an argument.

**Oracle.**  `gate-state-pipe.sh` PASS on five arms with **5/5 restored cycles byte-identical to `LLAMA_STATE_ASYNC=0`**,
default **18.68 ms = 0.45x** sync and `KV_WINDOW=4096` **20.2 ms = 0.47x** -- i.e. PR #375's `0001` reference
(18.8 ms / 0.45x) reached **from the save side alone**, before the restore is converted.  The switch-off gate reads
1.60x (the unchanged baseline, steps 0-2 read 1.52-1.61x), so the fallback path is untouched.  `check-gpu-faults.sh`
clean.

**Recorded, not smoothed over: the conversion LOSES on 3 devices.**  A 3-GPU split's synchronous save reads 59.8 / 62.4
/ 55.6 ms (its `staged` device-gather arm, no host splice) against the converted batched save's 83.4 ms (144
`arm=tight`, text identical to the sync arm).  So "the per-device destination is faster" is a **2-device** statement;
at 3+ a rule would have to prefer the staged arm.  The shipped gate shape is 2 GPU, where the batched pair is 2.2x the
sync pair.

**Next.**  STEP 4: mirror the restore side (one tight 1-D H2D per piece out of its device's region) and drop the
single region from the pinned set when the switch is on -- that is also what removes the ~2x footprint step 2
reported.

## 261128.015 (r379-wip) -- `state-stage-per-device` STEP 2: the per-device regions exist and are sized from the plan, and nothing copies into them yet

**What.**  `wip/state-stage-per-device/steps/0002-per-device-stage.patch` turns the batched state copy's destination
into a **set** behind `LLAMA_STATE_STAGE_PER_DEVICE=1` (default off): one grow-only pinned region per simple device of
the `-sm tensor` split, sized from the split plan (`needs[j] = sum of n_rows x size` over the pieces that device
owns), with the single region untouched **and still the copy target** -- the step exists so the cost of holding the
set is measured on its own before any byte moves (step 3 points the copies at it).

**`sum needs` is the flush exactly** -- 56.5+56.1 = 112.6 MiB and 119.8+106.7 = 226.5 MiB on the real shapes -- which
is the plan's tiling seen end to end, and what lets `LLAMA_STATE_ASYNC_MAX_MIB` stay a **TOTAL** cap: the 16 MiB
per-region granule is the only overhead (240 MiB pinned for a 226.5 MiB state), never `n_dev x state`.  A plan that
did not add up **declines** (one warning, single region, today's behaviour) instead of over-pinning.  Grow-only is
per region: a later smaller flush keeps 56.5/128.0 and 56.1/112.0 MiB (each device's high-water mark).

**The histogram closes the loop with step 0.**  The KV flush's 109 windows divide as `1x13, 2x24, 6x36, 10x36` by
piece count: the **`2x24`** are the single-run-per-device windows, i.e. exactly the `48 reads = 24 windows x 2
devices` / 207 408 queued copies / 308.9 ms enqueue class the census counted (those are step 3's target); the `1x13`
are already whole-window copies; the `6x36`/`10x36` are multi-segment (3 and 5 runs per device) and issue one copy per
piece already, and step 1 measured that no destination can make them tight.

**Gates.**  `gate-state-pipe.sh` PASS with the switch **on** and **off** (five arms each, `5/5` restored cycles
byte-identical to the sync arm, faults clean), restored text `b4ce96073d2d` x 5 in all ten runs and identical to
steps 0/1, the gate's own census unchanged (`sync` 440 `arm=staged`, `pipe` 440 `arm=per-row`) with 45 `per-device`
lines proving the set is real, and the **1-GPU inertness arm** (`NGPU=1 NCMOE=40`, switch on) passes with **zero**
per-device lines.  Series `0000+0001+0002` verified to apply in order on a pristine archive of the tip.

**Reported, not hidden:** while the switch is on, both the set (240 MiB) and the single region (240 MiB) are pinned,
because the copies still need the latter.  That ~2x is inherent to splitting this step in two, and step 3 is what
drops the single region from the pinned set.  If that is not wanted, steps 2 and 3 should be one change -- the
maintainer's call, and the reason this is stated here rather than absorbed.

**Next.**  STEP 3: the tight read + the host splice -- point each piece at its device's region (`dst_pitch = size`)
and interleave the per-device slices into the caller's blob after the sync, still behind the switch, with the text
oracle being the synchronous arm cycle by cycle.

## 261128.014 (r379-wip) -- `state-stage-per-device` STEP 1: the split plan is a list of COPIES, and a multi-segment window cannot be made tight at all

**What.**  `wip/state-stage-per-device/steps/0001-split-plan.patch` adds
`ggml_backend_buffer_get_tensor_split_plan()` -- `struct ggml_backend_split_piece` per **row-block copy** (device,
dst off/pitch, src off/pitch, size, rows) -- as an **appended** member of `ggml_backend_buffer_i` (NULL = "one
whole-window copy", so nothing else had to learn about it), implements it for the Meta backend by mirroring every
branch of its own getter, and defaults it in the accessor to one tight piece on device 0, i.e. exactly the read every
caller already did.  **No consumer yet: this step is additive**, and the gate proves it (identical census, `sync` 440
`arm=staged` / `pipe` 440 `arm=per-row`, restored text `b4ce96073d2d` x 5 and equal to step 0's arm; the 1.57x ->
1.61x move is the gate's own ratio noise across runs).

**The oracle is bytes, not arithmetic.**  `tests/test-backend-meta-plan.cpp` builds CPU-only meta devices (the
subject is the geometry, so no GPU and no model), fills every **device's own slice** with a
**device-dependent** pattern, and requires the plan to (1) tile the window exactly once -- a missing piece loses
bytes and an overlapping one writes them twice, and both are a torn state -- (2) keep every source run inside the
slice of the device it names, and (3) reproduce the buffer's own read of the same window byte for byte.
**24/24 cases** over 2 and 3 devices x {column split whole/sub-window, column split with 2 segments and a 2-repeat
segment, row split whole/half/segments, deep axis-2 split, `Q8_0` whole/sub-window, MIRRORED whole/sub-window}.

**Two findings that change the plan's shape, both measured rather than argued** (`INVARIANTS.md` r379-wip of this
date):

1. **One piece per device is not enough** -- a multi-segment/multi-repeat window needs `n_segments x nr[s]` runs per
   device, so README §3.4's `{dst_off, dst_size, src_off}`-per-device form would have silently truncated a
   fused-QKV-style split.  The API is per COPY.
2. **A multi-segment window cannot be made tight by ANY destination**: `init_tensor_impl` scales `nb`
   proportionally, so the device's own row pitch spans its segments and `stride_tensor != size` for every piece
   (measured: 0 of 6-9 pieces tight even with a packed destination).  Single-segment axis-0/axis-2 windows become
   tight (all pieces) -- the KV shape, i.e. the 48 reads the census counted -- while axis-1 row splits are already
   one contiguous copy per device and MIRRORED stays one 1-D copy on device 0.  So step 5's criterion is **per
   class**, and a `per-row > 0` line on a multi-segment window is not a failure.

**Next.**  STEP 2: `state_stage()` becomes N packed regions behind `LLAMA_STATE_STAGE_PER_DEVICE=1`, with the
single-region path untouched beside it, so the A/B exists from the first run.

## 261128.013 (r379-wip) -- `state-stage-per-device` STEP 0: the census is in, and it counts the copies instead of arguing about them (no behaviour change, nothing in `patches/`)

**Why.**  [`wip/state-stage-per-device/`](wip/state-stage-per-device/README.md) attacks the 313 ms state-save
enqueue at its *destination* — `state_stage()` and `output_host_buft()` allocate simple device 0's pinned type, so
every device of a `-sm tensor` split reads into one device's allocation at that allocation's row pitch.  §5 step 0
is the census that has to make every later step provable, so it went in first, alone, with no behaviour change
(`wip/state-stage-per-device/steps/0000-census.patch`: one `state stage:` line per flush and per stage (re)allocation
in `llama-context.cpp`, one `d2h: dev <d> arm=<tight|staged|per-row> ...` line per row-block read in
`ggml-cuda.cu`, both under the existing `LLAMA_STATE_TIMING`).

**What it measured** (r378, gfx1201, ROCm 10.2, x8 pair; every arm, shas and per-flush breakdown in
[`logs/step0-2026-11-28/SUMMARY.md`](wip/state-stage-per-device/logs/step0-2026-11-28/SUMMARY.md)).  The §9 numbers
**reproduce on both builds**: Flash-Next nch 15 500 saves **428.30 / 502.48 / 373.10 ms** (base) against
**427.11 / 500.32 / 375.69** (census), shas identical; nch 60 000 above the cap **85.15 / 89.10 / 77.33** against
**85.43 / 89.48 / 78.31**; the 35B-A3B gate shape's 165.3 MiB read enqueues at **317 / 305 / 305 ms**; the gate
reads **1.52x** sync (66.48 vs 43.63 ms), **1.57x** with the census exported, `KV_WINDOW=4096` **0.55x** (23.94 ms),
all PASS with byte-identical text on four arms and `check-gpu-faults.sh` clean.

**Three of the campaign's own claims were wrong and are corrected in place** (`INVARIANTS.md` r379-wip, the entry of
this date item 1-6):

1. the strided read is **48 reads = 24 windows x 2 devices** of `512 B x 4 321 rows` at a `512/1024` pitch —
   **207 408 queued copies**, ~1.5 µs of wall each, spanning **308.9 of the 312.3 ms** enqueue.  "226.5 MiB in 109
   pieces, ~0.7 µs each" counted windows as copies;
2. the mirrored recurrent state's fast read is **not** `ggml-cuda.cu:3926`'s tight branch — a MIRRORED window reads
   through `get_tensor_async` and never enters the row-block path, and `tight` is currently reached by **nothing** on
   these shapes.  That also means the campaign's step-5 criterion ("`tight > 0`") is only meaningful once the
   destination is packed, and README §5/§9 now say so;
3. above the cap the synchronous path takes the **`staged`** arm (device gather + chunked 1-D + scatter): 567.4 MiB
   in 85 ms.  So the slow form is the **async** per-row loop — a batched read may not synchronize — not row-blocks
   per se, and the gate's own shape shows the pair literally: `sync` = 440 reads `staged`, every batched arm = 440
   reads `per-row`.

**Also measured, carried into STEP 1 rather than guessed**: a 3-device split runs the same 207 408 copies over three
streams in **198 ms** (the wall follows the per-stream queue depth), the 2-D *window* count falls 24 -> 16 while the
read count stays 48, and the destination pitch stays 2-way (`512/1024`) on a 3-way split.  The census's arithmetic is
a remainder: 101.3 MiB of the 226.5 MiB flush is the row-block class and 125.2 MiB across 85 windows is one queued
1-D copy each — the inertness population.  A `get_tensor_async` census line was tried and **removed** (that function
serves non-state reads: 577-653 lines per flush interval), and `DIAGNOSTIC.md`'s `LLAMA_STATE_TIMING` row is
deliberately **not** updated yet — the lines are campaign code, so the doc owes them at promotion.

**Next.**  STEP 1: the Meta backend's `get_tensor_split_plan` query, sized for a **per-device run list** (a
multi-segment/multi-repeat window has one contiguous source run and several destination runs, which the one-piece
form in README §3.4 would silently truncate).  No block, no default and no delivery file is touched by any of this.

## 261128.012 (r379-wip) -- PR #375 is HELD, not rejected: its fix is measured (4-6x) and it patches the copy where the DESTINATION is the defect, so the work moves to `wip/state-stage-per-device/`

**Why.**  Contributor PR [#375](https://github.com/stew675/llama-cpp-rdna-boosts/pull/375) (`wip/rows-gather-r366`,
`@briansp2020`) is two patches against r366 that keep r364's "no 2-D D2H into pinned memory another device owns"
rule: `0001` makes a queued row-block read of >= 64 rows one 2-D copy **on the destination's owner** and a device
gather + chunked 1-D D2H + `cudaLaunchHostFunc` scatter elsewhere, and `0002` runs a state copy larger than
`LLAMA_STATE_ASYNC_MAX_MIB` through the batched path in rounds instead of the plain per-tensor copy.  Assessed on
`v18-919794500-r378` (gfx1201 / ROCm 10.2, the x8 pair, Flash-Next GSQ-RCO IQ3_XXS, `-sm tensor -c 65536
--cache-ram 8192`, 4 slots, `-lv 4`, `LLAMA_STATE_TIMING=1`), with the probe harness in
`wip/state-stage-per-device/probe/` and the arms in its `logs/arms-2026-11-28.txt`.

**Both halves were measured, and they split.**  r378's pathology reproduces and is worse here than reported: a
226.5 MiB state (4 290 tokens) saves in **428.7 / 505.1 / 375.8 ms**, because the column-split KV read enqueues
**313 ms** of per-row `hipMemcpyAsync` (109 pieces, ~236 k submissions) while the SAME save's mirrored state
(112.6 MiB, 73 pieces, a TIGHT destination) enqueues in **0.4 ms**.  `0001` drops the save to **82.0 / 96.8 /
39.3 ms** and "A again" from 1 093 to 688 ms, with the reply shas identical in every arm; the kill switch
(`GGML_CUDA_ROWS_ASYNC_GATHER=0`) reproduces r378 exactly (431.8 / 493.9 / 374.4 ms).  `gate-state-pipe.sh` PASSes
on it in both window modes (pipe **18.8 ms = 0.45x** the synchronous arm, `KV_WINDOW=4096` **23.4 ms = 0.54x**), and
`check-gpu-faults.sh` reads clean on every arm.  **`0002` is a regression**: a 566 MiB state (17 189 tokens) reads
**84.6 / 88.3 / 77.4 ms** on r378 and **147.6 / 90.6 / 102.4 ms** with the rounds -- the above-cap path already
stages per chunk at ~7.5 GiB/s, so the rounds add the batched path's pinned-stage copy to a path that was faster,
which is the same conclusion r173 reached when it declined this exact half (`archive/work/prompt-cache-save-bands/`).
Their own build's "2 GB saves 17-20 s -> 172-377 ms" is `0001`, and `0002` is what *put* those states on the
pathological path in the first place.

**Why it is held rather than folded in.**  The submission patches the *copy*; the copy is strided only because the
*destination* is one device's allocation.  `llama_context::state_stage()` and `output_host_buft()`
(`llama-context.cpp:5801`/`:4282`) both allocate from **simple device 0's** pinned type, so every device of a split
reads into one device's buffer at that buffer's row pitch, which is what makes a 2-D D2H (and its peer grant) even
possible -- the class r362, r364 and this PR each paid for inside the copy in turn.  The maintainer's read is that
r369's success came from giving every copy a **destination its issuing device owns**, and that the same guarantee
applied here removes the 2-D form, the grant, the owner query, the per-stream pair and the host callback at once.
Also answered while deciding it: r369's *pipeline* does not transfer to a D2H whose consumer is the host (a ring
would still need a drain point at slot reuse and for the tail), but its **destination ownership** does -- that is the
campaign.  The owner-2D arm's value was measured too: gather-only reads 89.8 / 101.0 / 34.6 ms against 82.0 / 96.8 /
39.3 with both arms, i.e. **nil**, so a fallback can keep r364 literally true.

**The decision.**  PR #375 is **held, not rejected** (a reply on the PR says so and names what a re-cut needs):
`wip/state-stage-per-device/` is the campaign to do it once at the right layer (`README.md` = the design, the plan in
six gated steps and the promotion ladder; `PR375-ASSESSMENT.md` = the submission claim by claim; `held-pr375/` = the
two patches unmodified with their sha256; `probe/` = the harness).  **If the campaign fails, the fallback is `0001`
as a block-14 amendment** with the owner-2D arm deleted and the scatter's error path declining instead of aborting;
`0002` ships in no form.

**Record.**  `wip/state-stage-per-device/` (+ its `wip/CAMPAIGNS.md` row), `INVARIANTS.md` r379-wip, the reply on
PR #375.  **No delivery change**: `patches/`, `release.json`, the gates and the tag set are untouched, no rebuild or
release was owed, and the credit register owes nothing because nothing ships (the submitter's earlier promotions are
already recorded).

## 261128.011 -- PR #383 (the fair-share rotation restart) is REJECTED as superseded by r373, and issue #384's verify-band report is assessed: its 9-row boundary is confirmed, its per-type claim is not

**Why.**  Two contributor reports on the same question (may the same tokens produce the same values in one server) were
assessed together on `v18-919794500-r378`, gfx1201 / ROCm 10.2 / Linux.  **PR #383** (`wip/prefill-fair-restart` by
@overdoingism): `share_prompt_budget()` advances `slot_next` on every step and never resets it, so "the same two-prompt
request gives different greedy replies from one request to the next in one server".  **Issue #384** (same author): with
`--parallel 2 --kv-unified` and speculation, 9..16-row verify ubatches give every token other numbers than the slot alone.

**PR #383 — rejected, and the patch is inert on the current tree.**  The diagnosis is correct for the tree it was
measured on (**r368**) and that tree is ten revisions stale: **r373 (PR #376) removed the mechanism**.  The share's pass
divided the RUNNING `budget` instead of `budget_before`, so with two prompting slots and a 2048 window the one-token floor
left 2046, the rotated-order leader took 1023 and the trailer 511, and the pass closed at **1365 / 682**, alternating with
`slot_next`.  That alternation IS the PR's period-2 table (`4224` `d988` `4224`): a request starting at the other parity
gets a different per-step chunk WIDTH for both prompts and MMVQ/MMQ tile boundaries land on a near-tie.  Since r373 a pass
gives every remaining slot `budget_before / n_active`, so the split is **1024 / 1024 on every step wherever the rotation
is** (measured: a `-lv 5` census added to `share_prompt_budget()` reads `1024 1024` on every prefill step of three
requests, `slot_next` = 0, 1, 0 at their starts), and with `LLAMA_SERVER_PREFILL_SKEW = 1` the walk is order-invariant by
construction (equal shares per pass; the leaving set is decided by `remaining`, not by position; so the residual budget is
order-independent too).  End to end on 27B UD-Q4_K_XL, `-np 2 --kv-unified -c 65536 -ub 2048 -ctk/-ctv q8_0 -fa on`,
`DUTY=1`, `ROCBLAS_USE_HIPBLASLT=0`, one `/completion` carrying two prompts (10879 + 5246 tokens), greedy,
`cache_prompt: false`, 640 tokens each, three times to ONE server: r378 reads `41a0c021` / `7d1428e1` three times, and
**r378 + the PR's patch reads the same two hashes bit for bit** — the change moves nothing (it applies cleanly, offset 26
lines, so applicability is not the issue).  Its one remaining input was forced: `SKEW=4`, two IDENTICAL prompts,
`n_predict 65` so the parity flips — splits 1637/410, then 410/1637, then 1637/410, and **identical text**, because the
two splits are mirror images of the same per-step amounts (a token's value follows the width it computes in, not the rows
that precede it).  Reply posted on the PR with what a revived submission needs (re-cut on the current `release.json` tree,
the `share split` census as evidence, an end-to-end effect; `scripts/gate-prefill-fairness.sh` owns this class).  Credit
register: nothing ships, so nothing is owed.

**Issue #384 — the boundary is documented doctrine, and two of its claims are corrected by measurement.**  `GREEDY-PURITY.md`
§11 already records `W = 1..8` as one logits class and `W = 9..16` as another (27B UD-Q4_K_XL, 2026-09-13, FA off too),
names Cause B (the FA tile->WMMA switch at `Q->ne[1] > 8`, the `mmvq`->`MMQ` switch at `ncols == 8`), and §63 already says a
two-slot co-batched pair is not a determinism statement; `LLAMA_SPEC_ALIGN_WIDTH_BAND` (16) aligns two sequences' verify
batches BY DESIGN, and `INVARIANTS.md` r377 records the arrival-timing dependence of a two-request pair.  The kernel switch
is upstream's, so it is not a regression this delivery introduced.  Two claims were measured on r378 with a new op-level
per-column probe (12 quantized types, N = 1..16, each column compared bitwise against the same column computed alone):

* **"every type differs at 9..16, and q4_1 / q5_1 already differ at <= 8" — NOT reproduced.**  At `M x K` = 512x4096,
  512x2560, 5120x2560 and 13824x5120, `N = 1..8` is **bit-identical to N = 1 for every one of q4_0/q4_1/q5_0/q5_1/q8_0/
  q2_K/q3_K/q4_K/q5_K/q6_K/iq4_nl/iq4_xs**, and the first difference is **N = 9** — so q4_1/q5_1 are IN-BAND PURE here.
* **"9..16 always differs" — the boundary is per layer and shape.**  The default-on dense MMVQ band keeps a quantized
  weight whose output-row count is not a multiple of 128 on MMVQ up to `ne11 = 16` (`MMVQ_MOE_MAX_BATCH_SIZE`), so
  `N = 1..16` is ONE class at `M x K` = 100x4096 and 32x4096, and `GGML_CUDA_DISABLE_MMVQ_DENSE_BAND=1` restores the N = 9
  boundary on the same shape.  A whole-model 9..16 step is still impure as soon as ONE layer has a 128-multiple row count,
  which is what the issue's layer-1 observation is.  `GREEDY-PURITY.md` §11's caveat list now carries this.

The issue's proposed "fix by halves" (+10.6 % on the two-prompt request, +0.5 % single-slot) is the right shape of number
for what an extension to 16 would cost, and the wide band exists because it is MMQ/WMMA: a single-pass 9..16-column kernel
that keeps each column's summation order is the interesting form, and the property it would buy is two-slot determinism —
which §63 explicitly does not sell.  Investigation results posted on the issue.

**Record.**  `wip/batch-composition-determinism/` (README, `fair-share-repeat.py`, `mulmat-width-probe.cpp`) + its row in
`wip/CAMPAIGNS.md`; `GREEDY-PURITY.md` §11 (the dense-band caveat); no `patches/` change, no block, no knob, no gate change,
no release.  `release.json` and the tag set are untouched.

## 261128.010 (r378 follow-up) -- the Q5_K VDR-4 flag's RDNA4 half is measured (it stays off), and one shape is recorded as a measurement trap

**Why.**  `ENVIRONMENT.md` §14's `-DGGML_HIP_RDNA4_Q5K_DENSE_VDR4` row still said "Unmeasured on RDNA4 (this repo has
no gfx12 on the box that cut it)", which stopped being true when this box gained three R9700s.  Measured on gfx1201 /
Linux / ROCm 10.2 against the same tree's flag-off build (`~/llama-scratch`, `test-backend-ops perf -o MUL_MAT -p
type_a=q5_K`, A/B/A/B): `m 4096 k 14336` µs/call **41.7 -> 27.9 at n=1 (-33.2 %), 48.6 -> 32.9 at n=2 (-32.4 %),
57.9 -> 36.9 at n=3 (-36.3 %), 76.4 -> 48.5 at n=5 (-36.6 %), 94.9 -> 66.1 at n=8 (-30.5 %)**, the k=5120 decode
shapes -24..-29 %, k=2560 -19..-23 %, every n >= 128 inert.  End to end on 27B UD-Q5_K_XL: `tg128` **+0.6 %**
(27.66 -> 27.83 t/s), `llama-batched-bench -npp 512 -ntg 128` **+0.7 / +2.5 / +6.4 %** at B = 1/4/8.  Op oracle
**92/92 in both arms with the same max error** (0.0005) and the greedy text identical on the prompt probed, so the
"moves on some prompts" wording is corrected to the RDNA3_0 observation with a per-prompt A/B owed.  **It stays
off** -- a 0-1 % single-stream win does not justify moving a default's text (the same reasoning as r378's Q6_K
flag).

**The trap, recorded because it nearly shipped a false finding.**  `m 640 n 512 k 2560` read **+24.5 % / +26.2 %** for
VDR 4 in the first interleaved pair and was nearly published as a regression.  Eight samples per arm show **both arms
bimodal at ~45 µs and ~56 µs** (VDR 2: 55.95/45.07/54.78/44.82/44.81/44.85/54.56/54.40; VDR 4:
58.10/45.20/44.91/57.23/55.80/56.61/54.16/57.20) -- the two arms had simply landed in different basins, and A F F A
does not protect a pair from that.  The same class explains the Q6_K table's single-sample `n=512` rows (+3.4 % on
`2560x512x6144`), so those deltas are retracted too while the "n >= 128 inert" conclusion stands.

**Record and follow-up.**  `ENVIRONMENT.md` §14 (the full measurement, the end-to-end honesty, the trap) and the
block-07 note carry it; `INVARIANTS.md` r378 (follow-up) states the rule; **PR #386 got a follow-up comment**
documenting the retraction, the basin data and the sampling rule, for the submitter and anyone quoting either
kernel's table.  Docs-only: `release.json`, `patches/` and the tag are untouched, so there is no new release.

## 261128.009 (r378, release cut) -- tagged, main and the fork pushed, the assets published, the images queued on the worker

**The cut.**  `v18-919794500-r378` (annotated tag, pushed) = fork re-cut tip
`d4dd34a93ba61748e642a3d76ddaf6c62e4f0482`, tree `976fd14dcd43b6fc8d90176cfb1c419ec72968fc`, 19 default patches
(18 official + temporary `0300`), 2 optional artifacts re-cut against the new tree (bodies unchanged),
optional tree `b23dc540337f3f8539c45140aefdeefaf3bd0b03` -- all recorded in `release.json`.  The taxonomy is
one message-only re-cut into the release: the first export dropped the `Co-authored-by: DanoPTT` trailer
(the assembler split the inserted paragraph at its own trailer line), which `check-credit.sh` caught
immediately -- so the block 07 and 10 commits were amended again, the whole set re-exported and re-applied,
the tree **unchanged** (`976fd14dcd`, which is why no rebuild was owed) and only the patch sha256s and `.tip`
moved.  Determinism holds: two independent `apply-all.sh` runs from the shipped patches produce tip
`d4dd34a93` and tree `976fd14dcd`.

**The ladder** (in `WORKLOG.md` 261128.008): `validate-set.sh` green (strict 19/19 on a fresh tarball, both
optional artifacts alone and cumulative, credit 45 handles / 40 rows / 0 debt, file-set reconciliation 582
files 582 / 0 loss / 0 gone / 0 shrunk / **+2 defines** -- exactly `VDR_Q6_K_Q8_1_MMVQ_DENSE4` and
`GGML_CUDA_Q6K_DENSE_VDR4`); `fork-refresh.sh --build --gates` PASS (re-cut asserted tree **and** tip, `all`
build, `check-shlib-symbols.sh` 16/16, coherence, `gate-prefill-logits.sh` **0.000000 / 100.000 %**);
`test-backend-ops test -o MUL_MAT` **2753/2753** on the default build; `check-gen-docs.sh` ok;
`gate-optional-build.sh` (gate 47) PASS in 248 s on tree `b23dc5403`; coherence vs the r377 build identical on
four arms (4B Q8_0 1 GPU and 3-GPU tensor `7e6229b260f6`, 27B UD-Q6_K_XL `da2e2d192e21`, 35B-A3B Q4_K_M
`461ca8cd0e88`, 27B `draft-mtp` `f2f9f9a596b7`).  The flag-on arm was measured in the scratch tree, whose tree
is **the same `976fd14dcd`**: `test-backend-ops -o MUL_MAT -p type_a=q6_K` 71/71 with the same max error as
VDR 2, wikitext PPL 6.9346 both arms chunk for chunk, MTP acceptance 0.49755 -> 0.50825, and the kernel /
batched tables in 261128.008.  Gate **49 (`check-offline-tests.sh`) was NOT triggered**: it applies to a runtime
policy that replaces an upstream one, or an option added/reordered in `common/arg.cpp`, and this change is a
build-time preprocessor guard with no argument surface.

**CI and assets.**  Tier-1 `Validate delivery set` green on `main` and on the tag, `Release patch set` green;
the GitHub Release carries its four assets (`SHA256SUMS`, `patches.tar.gz`, `rdna-boosts-all.patch`,
`release.json`).  The personal fork's `rdna-boosts` branch carries `d4dd34a93`:
`gh api repos/stew675/llama.cpp/branches/rdna-boosts --jq .commit.sha` reads it.

**The images.**  OWED: the `radiance` cron watcher picks the new tag up on its next poll and runs that tag's own
`scripts/build-containers.sh --push --prune` for both ROCm lines.  A push is not proof (issue #364), so this
entry is closed by `scripts/build-containers.sh --verify-only` reading every tag resolving to this release.  The
wait here was stopped on the maintainer's instruction (the worker needs roughly another hour for the two lines);
`--verify-only` read **8 missing / 15 of 23 present**, and all eight missing are this release's tags -- that is
the open obligation, not a passing check.

## 261128.008 (r378) -- contributor PR #386 promoted into blocks 07 + 10: the dense Q6_K VDR-4 dot product, the third RDNA4 build-time opt-in

**Contribution.**  `@DanoPTT`'s **PR #386** is the Q6_K counterpart of r368's dense Q5_K VDR-4 kernel (issue #374):
one 32-element call, each 16-value sub-block summed in ONE integer dp4a chain before its single scale multiply, the
-32 offset folded in through `vec_dot_q6_K_q8_1_impl_mmvq_vdr2`'s one-byte `__builtin_amdgcn_perm` table.  It was
submitted as a `wip/` campaign with its own README and one `git am` file cut on r368; the patch applied **strictly
(`git am -3`) to the r377 tree**, so no rebase was owed.  The maintainer's decision this session: **promote it as an
opt-in** (the third member of the family next to `-DGGML_HIP_RDNA4_Q4K_DENSE_VDR4` / `-DGGML_HIP_RDNA4_Q5K_DENSE_VDR4`),
**not** default-on -- the kernel win is large but the end-to-end win is 1-2 %, and a default-on switch would move
every Q6_K consumer's greedy text for that.  Promoted in the same session, so it never had a `wip/` row and leaves no
stub: the record is `archive/work/rdna4-q6k-dense-vdr4/` with the submitted patch and README kept verbatim.

**Every claim checked, on this box (gfx1201, Linux, ROCm 10.2), not the reporter's Windows one.**  The independent
kernel rerun reproduces their table and is better at the wide end -- `m 4096 k 14336` µs/call, A/B/A/B, VDR 2 vs
VDR 4: **41.99 -> 33.86 at n=1 (-19.4 %, they said -20), 38.9 -> 33.9 at n=2 (-13.1 %, -13), 47.0 -> 33.8 at n=3
(-28.0 %), 54.9 -> 39.7 at n=4 (-27.7 %), 61.4 -> 42.2 at n=5 (-31.3 %, -24), 84.4 -> 53.9 at n=8 (-36.2 %, -32)**;
the k=5120 decode shapes -10.8..-15.2 %; the lm_head shape and every n >= 512 inert.  Controls match too: the 27B's
`tg128` is **flat** (23.10/23.15 -> 23.09/23.14 t/s) because this model decodes at ~584 GB/s, i.e. at the card's
DRAM roof, which is exactly what their "<= 1.1 % end to end" says.  What the reply did not measure and this session
did: **`llama-batched-bench -npp 512 -ntg 128` reads +0.2 / +0.3 / +6.9 % at B = 1/4/8** (S_TG 23.01/80.89/126.39 ->
23.06/81.13/135.08), and the MTP `draft-mtp` arm **+1.6 %** (43.0/43.0 -> 43.7/43.7 t/s, A B B A).  Correctness:
`test-backend-ops -o MUL_MAT -p type_a=q6_K` **71/71 with the same max error as the VDR-2 arm** (0.0005), wikitext
PPL **6.9346 in both arms, chunk for chunk identical**, MTP draft acceptance **0.49755 -> 0.50825**.

**The 2026-09-12 revert does not apply to this kernel.**  The dense VDR=4 set was reverted in September because the
32-element variants lost on the MTP verify widths (issue #30, `WORKLOG-20260912.md`).  That is why the band was the
question here, and this kernel wins it outright (-13..-36 % at widths 2..8) -- it is a different formulation, and the
merged integer chain is exact by construction (`|dot| <= 16*32*127` times `|scale| <= 128 < 2^24`).

**The promotion split is r368's own**: block **07** owns the kernel, `VDR_Q6_K_Q8_1_MMVQ_DENSE4` and the
`GGML_CUDA_Q6K_DENSE_VDR4` guard (`vecdotq.cuh`, +58); block **10** owns the host VDR (`get_vdr_mmvq_dense`, keyed on
the runtime `table_id` -- the host side must not read a device arch macro) and the dispatch case (`mmvq.cu` +6,
`mmvq-vecdot.cuh` +4/-1).  `GGML_HIP_Q6K_DENSE_VDR1` still wins over the new flag and the MoE path keeps
`vec_dot_q6_K_q8_1_vdr2` / `VDR_Q6_K_Q8_1_MMVQ_MOE` 2, so **the default path is byte-inert** -- verified rather than
assumed: the same generated text as the r377 build on 4B Q8_0 (1 GPU and 3-GPU `-sm tensor`, `7e6229b260f6`), 27B
UD-Q6_K_XL (`da2e2d192e21`), 35B-A3B Q4_K_M (`461ca8cd0e88`) and the 27B `draft-mtp` arm (`f2f9f9a596b7`), plus
`gate-prefill-logits.sh` **0.000000 / 100.000 %** and `llama-batched-bench` at parity on 4B.

**Gates.**  `validate-set.sh` green (strict 19/19 apply on a fresh tarball, tree `976fd14dcd`, both optional artifacts
and the cumulative tree re-cut and re-recorded, Windows path/portability lints, the system-header check, and
`check-rung-file-sets.py` **0 loss / 0 gone / 0 shrunk, +2 defines** -- exactly
`VDR_Q6_K_Q8_1_MMVQ_DENSE4` and `GGML_CUDA_Q6K_DENSE_VDR4`); `check-credit.sh` green with the new row (45 handles,
40 rows, 0 debt); `test-backend-ops test -o MUL_MAT` **2753/2753** on the default build; `check-shlib-symbols.sh`
**16/16**; `check-gen-docs.sh` ok; `gate-optional-build.sh` (gate 47) PASS on the re-cut optional tree;
`check-rung-file-sets.py`'s per-rung pass and `validate-set.sh` both run on the final export.  The determinism contract
holds: two independent `apply-all.sh` runs from the shipped patches produce tip `d4dd34a93` and tree `976fd14dcd`.

**Record.**  `archive/work/rdna4-q6k-dense-vdr4/` (the submitted patch and README verbatim, the maintainer's
kernel/PPL/MTP/batched tables, the reproduction command, and what is left open); `patches/README.md` blocks 07 and 10;
`ENVIRONMENT.md` §14 (the flag, its default and its measurements); `CONTRIBUTORS.md` (one code row, `co-author`);
`INVARIANTS.md` r378 (the verify-band fact, the DRAM-roof caveat, the inertness check).

## 261128.007 (r377, release cut) -- tagged, main and the fork pushed, PR #372 merged, the images queued on the worker

**The cut.**  `v18-919794500-r377` (annotated tag, pushed) = fork re-cut tip
`6651cef37fe2c9470bb47ddc6a7c551c7d71667a`, tree `3706b801e235bbb371bfd0a02bb4239bb4a89778` (recorded in
`release.json`), 19 default patches (18 official + temporary `0300`), 2 optional artifacts, optional tree
`45128b1b1345209e8272272f36caa2ad5ac0a947`.  The tree was derived twice independently (the amended chain and
`scripts/validate-set.sh`'s throwaway tarball) and `scripts/fork-refresh.sh --build --gates` re-cut the fork from
`patches/` and asserted tree **and** tip; `gh api repos/stew675/llama.cpp/branches/rdna-boosts` reads `6651cef37`.

**The re-cut exports from the CANONICAL chain.**  The first export came from the amended working chain, which moved
the `From <sha>` line of every block (a rebuilt fork produces its own commit ids).  Re-exporting from a fresh
`apply-all.sh` chain at `release.json.base` reproduced blocks `00`-`15` with the **exact ids r376 shipped**
(`a46ca023c` ... `0198bcd15`) and moved only block 16 (`5ee370656`), block 17 and `0300` -- so the delivered diff is
that one block plus the optional artifacts' parent lines, and the determinism contract in `AGENTS.md` still holds.

**The PR.**  Merged (`--rebase`, attribution kept, `40ec4dbc`) and the merged `wip/kv-full-stop-r366/` copy removed in
the next commit: the record is `archive/work/kv-full-stop-r366/` (their README, patch and repro kept unchanged) and a
promoted campaign leaves no `wip/` stub.

**The ladder.**  In `WORKLOG.md` 261128.006 (the promotion entry): `validate-set.sh` green, `fork-refresh.sh --build
--gates` PASS, `gate-kv-admit.sh` PASS on every arm plus `--self-test` 23 failing checks, `gate-prefill-duty.sh` and
`gate-park-idle-slots.sh` PASS, `gate-optional-build.sh` PASS (248 s), `check-shlib-symbols.sh` 16/16,
`check-gen-docs.sh` ok, coherence identical to the r376 build on 4B Q8_0 (1 GPU) and 27B UD-IQ3_S (3-GPU tensor).
`gate-prefill-fairness.sh` PASS in 2 of 3 runs, with the third failing only `share split` -- reproduced with the same
numbers (10/13 steps, worst 129.00) on the **r376** build, and unreachable from this change (that arm runs
`kv_unified=false`), so it is a pre-existing flake in that check and it is flagged for the maintainer in 261128.006.

**Images.**  The `radiance` watcher (cron, every 10 min) picks the new tag up on its next poll and runs that tag's
`scripts/build-containers.sh --push --prune`.  A release is only finished when `scripts/build-containers.sh
--verify-only` says every tag RESOLVES (issue #364) -- see the entry above the index for that verdict.

## 261128.006 (r377) -- contributor PR #372 promoted into block 16: the KV full stop (a reply that outgrows its reserve ends with a length stop, DEFAULT ON)

**Contribution.**  `@briansp2020`'s **PR #372** closes the limitation r365 wrote down for the KV admission: the
reserve is an admission heuristic, not a bound, so a reply that grew past it still filled the unified cache, the
decode retry could only clear *idle* slots, it halved `n_batch`, the batch split below the MTP verify width, and the
running requests answered HTTP 500 "Context size has been exceeded." (with a speculator, "speculative batch index N
is not inside the current sub-batch").  Their submission was a `wip/` campaign with a one-commit patch; the
maintainer's decisions this session: **keep their victim rule** (the generating slot that has generated the most),
**no `upstream/` candidate**, **fold into block 16 as a default-ON amendment**.

**Every claim checked out**, at 1/4 scale on the r376 tree + their patch (`-c 8192 -np 4 -kvu`, one R9700,
Qwen3.5-4B-Q8_0, `LLAMA_SERVER_KV_ADMIT_RESERVE=512`, two ~3.4 k-token prompts with 3000-token replies): stock
**500 / 500** in 9.8 s (n_batch halved 1024->16) -> one `200 truncated=true` after 708 tokens and one `200` with all
3000; `LLAMA_SERVER_KV_FULL_STOP=0` reads the two 500s again; `--spec-type draft-mtp --spec-draft-n-max 3` reads
`speculative batch index 4 is not inside the current sub-batch [0, 4)` on stock and the same two 200s with the
amendment; a pair whose replies fit is **byte-identical to stock**; the truncated reply is a **byte-exact prefix**
(9395/9395 chars) of the same pair decoded at the same `-c` with room, and the reply that survived is
byte-identical to that run (9047/9047); streaming ends cleanly (`stop_type=limit`, every delta delivered before the
terminal chunk) and `/v1/completions` reports `finish_reason: "length"`; `n=2` is unchanged.  The patch applied
**strictly** to r376.

**What changed in the integration (no code redesign, four additions).**  (a) a **startup census line**
(`KV full stop: on, a reply that no longer fits the cache ends with a length stop`), which every switch in this block
prints and which the gate's non-vacuity reads; (b) their comments cited an external `FINDINGS 1135` and omitted the
`LLAMA_SERVER_KV_ADMIT=0` behaviour, both rewritten for this repo's records; (c) **the gate**: four arms in
`scripts/gate-kv-admit.sh` (`full`: one reply ends truncated while the other completes all 5000 tokens, the cut logs
once with the count the client received, the decode retry never runs; `full0`: the kill switch answers 500 twice;
`fullfit`: the same pair whose replies fit is untouched; `fullstream`: the SSE path ends cleanly) and `--self-test`
now stands **both** kill switches down (`KV_ADMIT=0` alone leaves `full` passing on the pre-r377 build -- measured:
23 failing checks, so the gate can reject it); (d) the docs (`DIAGNOSTIC.md` §29, `ENVIRONMENT.md` §29,
`MANIFESTS.md` gate 46 + the block-16 row, the block-16 note in `patches/README.md`, `CONTRIBUTORS.md`,
`INVARIANTS.md` r377) and the campaign record in `archive/work/kv-full-stop-r366/` (their README, patch and repro kept;
no `wip/` stub).

**The gate deliberately has no text oracle for these arms, and that is a measured finding.**  Two co-batched requests
on this model are not reproducible across server runs: over a 0.05/0.2/0.6/1.5 s stagger sweep with `id_slot` pinned,
each FIXED timing repeats its hashes exactly while the pair moves when the timing moves, and a first-token barrier does
not help.  So a cross-run comparison would be flaky and a lone-run one is forbidden (`GREEDY-PURITY.md` §38/§63); the
arms assert the behaviour, the census and the cut's token count **in run**, and the prefix evidence above is a hand
measurement at one `-c` (`INVARIANTS.md` r377).

**Release ladder (r377, the amended set at the canonical tip `6651cef37`, tree `3706b801e`; scratch path, gfx1201 box).**

| gate | result |
|---|---|
| `validate-set.sh` | **GREEN** -- strict apply from the base tarball, both optional artifacts alone and cumulative (trees `7c27bcf25` / `a7a56868c` / `45128b1b1`), Windows lints, credit (43 handles / 39 rows / 0 debt), file-set reconciliation (582 files, 0 loss, 1 new env), system headers |
| whole-set `all` build at the tip | OK (ccache-warm, `all` target) |
| `check-shlib-symbols.sh` | 16/16 libraries resolve every symbol |
| `check-gen-docs.sh` | in sync (no `common/arg.cpp` change) |
| coherence vs the **r376** build | 4B Q8_0 1 GPU `1c5d32ac537d` and 27B UD-IQ3_S 3-GPU `-sm tensor` `fe3a5ad0f3ef` -- **identical** on both builds |
| `gate-kv-admit.sh` (gate 46) | **PASS** -- all arms, including the four new ones (cut at 2962 tokens, equal to the client's `predicted_n`; the 5000-token reply completes; no decode retry; `fullstream` 2963 == 2963) and `--self-test` PASS (23 failing checks on the two kill switches) |
| `gate-prefill-fairness.sh --quick` | **PASS** 2 of 3 runs; the third failed ONE check, `share split` (10/13 co-batched steps, worst 129.00), and the **r376 control build fails it with the same numbers**, so it is a pre-existing flake in that check, not this change -- the arm runs `kv_unified=false`, where the full stop cannot engage (0 census lines) |
| `gate-prefill-duty.sh --quick` | **PASS** (burst 16 -> 137 tokens, prefill stretch 2.12x, single-request text identical) |
| `gate-park-idle-slots.sh` | **PASS** (park == lazy-off on all four arms, the indexer cache moves with attention) |
| `gate-optional-build.sh` (gate 47) | `OPTIONAL_BUILD=PASS` in 248 s, cumulative tree `45128b1b1` (both artifacts re-cut on the new default tree; their patch BODIES are unchanged from r376 -- only the `From` line and the parent moved, so `gate-mixed-kv.sh` was not re-run) |
| `check-offline-tests.sh` (gate 49) | not owed: no `common/arg.cpp` change and no upstream runtime policy replaced |
| `gate-prefill-logits.sh` | not owed: `tools/server` only, no prefill kernel or approximate path |
| GPU faults | clean in every gate (`check-gpu-faults.sh` in each) |

**Fixed during the session, not deferred:** the gate's first `fullfit`/`fullpure` designs compared text across server
runs and flaked (measured, above) -- replaced by in-run checks; the reference arm for the prefix measurement had to
stop 64 tokens (not 8) below the cut, because within 8 the reference itself takes the stock retry and its text moves;
`check-credit.sh` gained a register row for the new contribution, and the release tag example in `README.md` moved to
r377.

**Open finding for the maintainer (not fixed here, not filed as a TODO):** `gate-prefill-fairness.sh`'s `share split`
check is intermittent at the same rate on r376 and r377 (10/13 steps, `worst 129.00`, identical on both).  It is a
release gate, so its threshold/semantics are the maintainer's call, and changing it in a release that is not about it
would be the wrong place; the numbers above are the record.

## 261128.005 (r376, release cut) -- tagged, main and the fork pushed, the assets published, the images queued on the worker

**The cut.**  `v18-919794500-r376` (annotated tag, pushed) = fork re-cut tip
`1cb8a186628ccb75e053d6aa09e8edc87307e8ca`, tree `223fbb80b1f2340b9bac698f5da8820d29d8f8f8` (recorded in
`release.json`), 19 default patches (18 official + temporary `0300`), 2 optional artifacts, optional tree
`9ee987063680ec8c8c15f806d6519e64e6f26725`.  The tree was derived three times independently -- the working chain,
`scripts/fork-refresh.sh` and the `validate-set.sh` throwaway tarball -- and all three agree; the fork branch
carries the recorded tip (`gh api repos/stew675/llama.cpp/branches/rdna-boosts` -> `1cb8a1866`).

**Gate ladder run for this cut** (gfx1100, r376 tree; gfx1201 on `soar` for the cross-arch arms):

| gate | result |
|---|---|
| `validate-set.sh` | GREEN -- strict apply, both optional orders (alone + cumulative), Windows lints, credit (43 handles / 38 rows / 0 debt), file-set reconciliation (0 loss, 2 new files, 1 new env), system headers |
| `fork-refresh.sh --build --gates` | tree/tip match, `all` build, 16/16 shared libraries resolve, coherence + prefill-logit gates PASS |
| `gate-gqa6-fold.sh` (new, gate 50) | PASS on gfx1100 (census 1/0, text `ebd02a60725c`/`ca199dcf8218`, off arm `-0.000000 / 100.000 %`, fold arm the same) and on gfx1201 (refusal: census 0 both arms, text `2245b10c2cde` single-device and `0f612e3cad2e` 3-GPU tensor, both KLD arms `-0.000000 / 100.000 %`), fault scan clean |
| `gate-optional-build.sh` (gate 47) | PASS (tree `9ee987063`, `all` target) |
| `gate-mixed-kv.sh` (on that build) | PASS, 14 checks, 2 refusal arms SKIPPED (no Ling model on this box) |
| `check-offline-tests.sh` (gate 49) | PASS on `soar` (4 environment-exempt tests, as at r374) |
| `check-shlib-symbols.sh` / `check-gen-docs.sh` | 16/16 resolve / docs in sync |
| coherence vs the r375 build | 9B Q8_0 `37b826ac5e2a`, 27B Q4_K_M `ddd04dc91b87`, 27B IQ3_S q8_0 with the fold ON `ca199dcf8218` -- all identical; the Ornith-35B-A3B IQ4_XS arm moves only through the block-06 row (`7a5911eefc77` -> `8d25aa669cfd`), and `MMB_ROUTED=1` reads `0.000001 / 100.000 %` against the r375 base |
| RDNA4 non-regression | r376 build vs the r375 base on gfx1201: default, `TILE_GQA6_FOLD=1` and `MMB_ROUTED=1` all `-0.000000 / 100.000 %`; `FLASH_ATTN_EXT` 7581/7581 with the fold on |

**Fixed during the cut, not deferred:** the new gate's arm C compared the caller's `~/llama.cpp` build with
itself instead of the build under test (it now exports `LLAMA_PPL=$BUILD_DIR/bin/llama-perplexity` and prints
it) -- on `soar`, where that checkout is the previous release, the arm had read a meaningless 0.000000; and
`gate-gqa6-fold.sh` picked the first 27B GGUF, which can be a Q8_0 no single card holds, so it now prefers the
delivery's IQ3_S test quant and names the text log when an arm produces nothing.  `gate-optional-build.sh` warns
when the GPU target is not on the box, because a build for an absent target compiles fine and then aborts every
gate run with "device kernel image is invalid" -- which is exactly what cost an hour of this session.

**Images.**  The `radiance` watcher (cron, every 10 min) had `r375` as `last-built` at the time of the cut; it
picks the new tag up on its next poll and runs that tag's `build-containers.sh --push --prune`.  A release is
only finished when `scripts/build-containers.sh --verify-only` says every tag RESOLVES -- see the entry above
the index for that verdict.

## 261128.004 (r376) -- PR #362 promoted: the padded GQA-6 tile fold is block 05, default ON; issue #385's MMB routed row is block 06; release v18-919794500-r376

**Contribution.**  `@kapojko`'s **PR #362** (padded GQA-6 tile flash-attention fold) was rejected as submitted on
2026-11-25 (`archive/work/pr362/`, rework R1-R6) and resubmitted on 2026-11-27 as a fully isolated kernel TU.  This session
assessed the resubmission, found R1-R6 met, and promoted it: it is now **part of block 05, DEFAULT ON**, with
`GGML_HIP_FA_TILE_GQA6_FOLD=0` as the kill switch (`DIAGNOSTIC.md` 8), the census proving the arm, and a new
`scripts/gate-gqa6-fold.sh` (gate 50) as its oracle.  `@noctrex`'s **issue #385** (the RDNA3_0 MMB routed prefill
row) is folded into block 06 as a 1-line `c.routed = 0` with the reporter's numbers reproduced here.

**What the fold does.**  Head 256/256, GQA ratio 6, a symmetric NATIVE q8_0 K/V pair, `n_q <= 8`, `RDNA3_0`: the
tile launcher's `ncols2 = 2` makes three logical K/V traversals per query row; the fold pins `ncols1 1, ncols2 8`,
placing all six real query heads in one padded eight-column block (columns 6/7 get zero Q, are never stored, and a
padding-only warp still joins the cooperative loads and barriers).  It is a **kernel copy** in its own TU, not a
template parameter on the shared kernel -- the runtime-branch form moved the ordinary kernels' register allocation,
and on gfx1201 that moved the decode/verify split the launcher derives from occupancy (VGPR 140 -> 94, mean KLD
0.000391 / same-top-p 98.97 %, tile 1.4-5.7 % slower with the fold UNREACHABLE).  The only shared change is
`launch_fattn`'s `force_split` template parameter, compiled out unless the fold's launcher sets it.

**Why `optional/` was not the answer.**  The PR shipped it as an unnumbered proposed artifact.  Three reasons it
could not stay there: (a) `optional/` is for a finished feature with **no** validated win on the delivery's own
configurations and this one has one on gfx1100; (b) `optional/0102` after `0100`+`0101` fails the strict cumulative
apply `validate-set.sh` requires (optional 0101 adds `type_V` to the very lines the fold hook anchors on); (c) the
default-on policy.  Integration needed no surgery on 0101 because the fold's dispatch tests the OPERANDS
(`K->type == V->type == Q8_0`), so a mixed pair can never take a kernel that has one K/V type -- 0101 was re-cut
mechanically against the new default tree instead.

**Verified here (r375 tree + the two amendments, 27B IQ3_S, `-ctk q8_0 -ctv q8_0`, `ROCBLAS_USE_HIPBLASLT=0`).**
gfx1100 (7900 XTX): the kill-switch arm is **inert against the unpatched release build** -- decode-width `--kv q8_0
--ub 1` mean KLD **0.000000 / same-top-p 100.000 %** with the raw u16 log-prob files **byte-identical**, the same
482-char greedy text, and tg within +-0.2 % -- and the **fold arm reads the same numbers** (identical file again),
so the fold is a rounding-level re-grouping at the only point that can see it.  Decode tg64 on/off: **52.71 ->
53.00 d2048 (+0.5 %), 51.58 -> 52.05 d8192 (+0.9 %), 47.11 -> 48.33 d32768 (+2.6 %), 42.29 -> 44.11 d65536
(+4.3 %), 38.40 -> 40.59 d98304 (+5.7 %)**.  `test-backend-ops -o FLASH_ATTN_EXT` **7581/7581** with the fold on
(the added coverage reaches it: 513 cases at `hsk=256.*nr23=[6,1]`).  gfx1201 (1x R9700, `soar`): both arms
`-0.000000 / 100.000 %` against the unpatched build, identical text single-device (`2245b10c2cde`) and 3-GPU
`-sm tensor` (`0f612e3cad2e`), `tg64` 27.95/26.24 unmoved, `FLASH_ATTN_EXT` 7581/7581 with the fold ON, and **no
census even with the env set** -- the arch gate holds, so RDNA4's obligation is non-regression only.

**#385, reproduced with the reporter's own model.**  Ornith-1.5-35B-A3B **IQ4_XS**, gfx1100, pp2048 r3: routed ON
-> OFF **4854/4070/3553 -> 5060/4256/3671 t/s at d0/d8192/d16384 (+4.2 / +4.6 / +3.3 %)**, matching his
+3.2/+3.9/+3.3 %.  The same A/B on **IQ4_NL is neutral** (5117/4267/3692 -> 5104/4246/3683), so the loss is the
IQ4_XS routed shape's, and the arm is not vacuous (`MMB_GLU fused` 2 lines with routed on, 0 off).

**Purity -- the routed stand-down is a kernel-family switch and the text DOES move on the IQ4_XS MoE.**  The
canonical point on that model reads mean KLD **0.007396 / same-top-p 96.667 %** against the routed-on arm
(`GGML_CUDA_MMB_ROUTED=1` reads **0.000001 / 100.000 %** against the r375 base, so the rest of r376 is inert --
the whole delta is this row), i.e. over the absolute 0.005 / 98 % limits but **no worse than the same-kernel
`-ub 256` control measured on the spot, 0.010867 / 93.333 %**: `GREEDY-PURITY.md` 46's calibration, the same
criterion r372's RDNA3_0 head-256 prefill row was taken on.  Same-seed greedy text moves at that near-tie
(**443 chars `7a5911eefc77` -> 428 chars `8d25aa669cfd`**); the 9B and 27B dense arms are unchanged
(`37b826ac5e2a`, `ddd04dc91b87`), and so is the 27B q8_0-KV arm with the fold ON (`ca199dcf8218`).  On the
IQ4_NL arm the point is 0.001836 / 99.216 % (inside the limits) with the text unchanged.  Decode never reaches
MMB (`mmb_min_t`), so this is prefill-only.

**Release.**  r376 (block 05 + block 06 amended, blocks 07-0300 replayed; 0100/0101 re-cut against the new default
tree), `release.json` regenerated, `validate-set.sh` green, `gate-gqa6-fold.sh` PASS, both Windows lints clean, the
credit register gains `@kapojko` (co-author) and `@noctrex` (reported) with the trailers in the patches.  The
`wip/pr362/` campaign is closed (moved to `archive/work/pr362/`, with its RESOLUTION.md).

**Findings reported, not fixed (all recorded in the records above):** (1) the fold's kernel copy is a maintenance
obligation, not a one-off -- a future change to `flash_attn_tile` must be mirrored (`INVARIANTS.md` r376); (2) two
coverage gaps remain unmeasurable on this fleet: multi-RDNA3 splits (no such box) and a speculator verify batch on
a q8_0/GQA-6 target (our 27B carries no MTP head, so the submitter's unchanged-acceptance result stands unverified
here); (3) `GGML_CUDA_MMB_CFG=1`'s dump prints the arch table and not the env overrides while claiming both, which
is why #385's arm was proved with `MMB_GLU` instead -- worth a fix at the next block-06 touch.

## 261128.003 (r375, release cut) -- tagged, main and the fork pushed, the assets published, the images verified 23/23, and the prefill-logit point reads 0.000000

**The cut.**  `v18-919794500-r375` (annotated tag, pushed) = fork re-cut tip
`5c35fca859bdae4fc9614bd5d48fac38248f973a`, tree `5fccfbcdc6c5dba3db5972362656b952d7a033ad` (recorded in
`release.json`), 19 default patches (18 official + temporary `0300`) and 2 optional artifacts.  The default tree was
re-derived twice independently (the throwaway `~/llama-scratch` apply and the fork refresh) and both produced the
same tip.  `main` is `91b6838a`; all three CI runs read **success** (`Validate delivery set` on `main` and on the tag,
`Release patch set` on the tag) and the Release carries its four assets.

**The re-cut itself.**  Two blocks were amended: **12** takes the whole transport-selector change (its final form and
the iface fills live there, and the gather counter is in the cache engine it owns) and **15** takes the
`moe_cache_residency`/`gather_read` signature on the iface row it writes last.  Blocks 09/10 are untouched: their
`From` ids move with the chain and nothing else.  The rebuild was `git am -3` per patch plus an apply-and-amend at 12
and 15, and it reproduces `r374 tree + the measured change` byte for byte (`git diff f5f7a8e25 recut-r375` equals the
working diff).  Both optional artifacts were re-cut against the new default tree; `0100` needed a real reconcile,
because the block's scheduler refactor (`pipe_begin`/`compute_split`/`pipe_end`) is exactly where its own interleaved
submission lives, so the gather-read sample was re-seated inside `pipe_end` (once per graph, after the last split).

**Fork refresh (`scripts/fork-refresh.sh --build --gates --push`).**  Branch deleted and re-applied at `919794500`
(strict `git am`), tree matched `release.json`, built the `all` target, `check-shlib-symbols.sh` **16/16**, the
coherence gate passed, and the prefill-logit gate reads **mean KLD 0.000000** (limit 0.005), top-p 100.000 % -- the
change is inert on the default path, as a transport decision should be.  `gh api
repos/stew675/llama.cpp/branches/rdna-boosts --jq .commit.sha` reads `5c35fca85...`.

**Also verified before the tag**: `gate-host-pool.sh` **59/59** (its `tsplit` arms cover the Meta `stage_input`
forwarder the signature change touches), `gate-optional-build.sh` (gate 47) **PASS** on the cumulative optional tree
(all target, 100 s, tree `3a30b4377`), `validate-set.sh` green including the rung file-set reconciliation
(`blocks 21 -> 21, files 580 -> 580, defines 190 -> 190, envs 604 -> 607, options 14 -> 14`, 0 unexplained, 3 new),
and same-seed greedy text byte-identical on all four field requests.

**Containers, verified and not assumed.**  The worker watcher on `radiance` picked the tag up on its 05:10 poll,
built and pushed by 05:34, and `scripts/build-containers.sh --verify-only` then reads **23/23 tags PRESENT, every
moving tag carries this release** (`latest`, `rocm-*`, `server-rocm-*` at `sha256:7e734abe6140` on 10.2; `full` at
`9584242d0b09`, `light` at `d60ce6429859`).  No image build ran on the primary box.

**Also in this cut, and found while doing it**: `.github/workflows/release.yml` hardcoded the official block range
as `0000-0015`, so every release note since r356 said the wrong thing; it is derived from `n_blocks` now and this
tag's published body was corrected to `0000-0017`.

**Record.** `release.json`; `WORKLOG.md` 261128.002 (the change and its measurements); `INVARIANTS.md` r375;
`patches/README.md` blocks 12/15; `utilities/h2d-latency/`.


## 261128.002 (r375) -- issue #368: the stage-vs-gather transport is decided from a MEASURED gather read, three switches that lied are fixed, and the reporter's prefill regression has a mechanism (blocks 12/15)

**Reported** (`@DanoPTT`, issue #368, r373 on a single R9700 at PCIe 3.0 x16, Windows): r373 prefill **1818 t/s**
against r368's 2944 (-38%), S2 decode **50.5** against 65.8 after a long prefill "even with staging off", the
bimodal per-start state unchanged, `GGML_SCHED_PIPELINE_BUFS=0` ignored, and `GGML_SCHED_STAGE=0` thrashing a 64 GB
box.  `GGML_SCHED_STAGE_SELECT=0` restored his 2952 exactly, so the transport selector was the prefill cause.

**Reproduced, in part, on our own links.**  The r374 default could not be made to lose on any of our three: GPU0
(PCIe5 x8, 28.7 GB/s) staged **2423.5** against the gather's 1876.4; GPU1 (the M.2 riser, 14.4 GB/s) staged
**1977-2119** against 1579-1651; `radix` (PCIe5 x16, 55.1 GB/s) staged **2575.1** (r374) / **2590.0** (r375).  So the
default was not changed blind, and the fast-link arm is measurably untouched.

**What was wrong with the selector.**  It compared `(host - covered)` per token over the calibrated link against a
fixed **38 µs**.  Three findings:

1. `covered` is CAPACITY, not the hit rate of the routed working set.  Same model, flags and `-ub 8192`, and the
   field shape reads an arena hit rate of **0.95-0.97 at 51 % coverage** on his box against **0.59-0.66 at 51 %** on
   ours, so the gather reads an order of magnitude less there and the model over-stated the transport it was
   trading against.  His own census showed it: the slow state and the good state have the same stand-down set and
   the same residency map, and only the gather count moves (2070 against 2208 calls).
2. Dividing by the link made a SLOWER link more eager to stage: the same bytes over less bandwidth cross the same
   fixed µs threshold sooner, while the staged fill's own cost is those same bytes over that same link.  The
   trade had not improved; only the model's units had changed.
3. The physical break-even is a RATIO of volumes.  Staging's only advantage is the copy engine's overlap, and the
   overlap can save at most the read the gather would have done, so the fill may move at most `1/(1-alpha)` times
   it (alpha = the overlap efficiency, measured 50 % here).

**The fix.**  The gather kernel already chooses per expert between the arena (D2D), the pinned pool and the master,
so it now adds one `expert_bytes` per host-sourced expert into a device counter; the host mirrors it into pinned
memory behind an event and reads it **a graph later**, so there is no synchronize and, being a byte count, no
warm-up bias (a wall-clock sample of a cold first ubatch is 2x off and would have picked the wrong transport).
The selector stages only if the fill moves at most `GGML_SCHED_STAGE_FILL_RATIO` (default **2.0**) times the
measured read.  Measured ratios: **0.80x / 1.13x / 1.14x** on the three links above, all STAGE, so every delivery
decision is unchanged; his box is far above 2, which is why its gather wins.

**Three switches that lied, found while chasing it.**

* `GGML_SCHED_PIPELINE_BUFS=0` (documented GATHER) was parsed `if (v < 1) v = -1;` and silently became the
  residency rule's 3.  Now `0` is a real answer: `SLAB_INIT ... transport_req=0.00 GiB`, "transport region off".
* r362's zero-carve rule was asked ONCE at the model-load preflight; `slab_set_stage_cap`, `slab_set_stage_unit`
  and the residency decision (which runs under the cache mutex) each re-derived `unit x depth` and re-carved.  A
  gather arm therefore carried r374's **1408 MiB** carve, the same three evictions (116 + 158 + 3368 MiB) and the
  same 20-table stand-down.  The answer is latched where it can be asked and every late request reads the latch.
  At a generation length worth quoting (300 tokens on L1/L2, the natural 62-token stop on S2, one fresh server per
  arm) the fixed grabber reads L1 **1907.6 -> 1950.8 t/s (+2.3 %)** and L2 **36.69 -> 38.14 t/s (+4 %)**, S2
  **48.16 against 48.18**.  An earlier 30-token arm read an 8 % S2 gap between the same two arms: that was
  short-decode noise, it is recorded here as refuted, and it is why no decode claim in this entry is made from
  fewer than 300 generated tokens.
* `GGML_SCHED_STAGE=0` then took the scheduler's SERIAL whole-table upload instead of the gather (region carved,
  selector chose staging, pipeline off) -- the shape of his 64 GB thrash.  It now gathers: **1899.1 t/s**, no
  page-cache growth.

**And a per-copy cost, measured** (`utilities/h2d-latency/`, new): below ~1 MiB the link is latency-bound, not
bandwidth-bound.  On GPU1 a 64 KiB copy achieves **5.6 GB/s** and 1 MiB **10.0 GB/s** against a calibrated 14.5,
and the round-trip floor is **20-35 µs**.  The staged fill issues one DMA per host run (~1.9 MB on this shape:
`123258 host DMAs` for `235687 MiB` over an 11-ubatch prefill, i.e. ~11 200 per 8192-token ubatch), so its cost is
`DMA count x per-copy cost`, not `bytes / bandwidth`.  That is the quantity his box can be compared on, and it is
what the tool exists to report.

**Not fixed, and named for the follow-up issues**: the bimodal per-start state (un-reproduced on Linux; sub-issue),
the 23 % S2 loss *with staging off* (we see the eviction, 3642 MiB, but not that magnitude), and his H2D
calibration reading 9.0-9.2 GB/s where r368 read 11.7-12.6 (a per-start probe difference, `TODO` for the tool).

**Verified.**  Same-seed greedy text **byte-identical** on all four field requests (r374 vs r375, sha256 of every
response body); `gate-host-pool.sh` **59/59** (tsplit arms and the GPU fault scan included); `gate-prefill-logits.sh`
**mean KLD 0.000000**, top-p 100.000 %; `validate-set.sh` green (checksums, fresh-tarball strict apply, optional
0100/0101 re-cut onto the new default tree, Windows portability, credit register, and the rung file-set
reconciliation reading `0 unexplained`, 3 new env vars); the four-block re-cut (12 and 15 amended, 09/10 untouched)
reproduces the tree that was measured, byte for byte.

**Record.** `INVARIANTS.md` r375; `ENVIRONMENT.md` §31 (`GGML_SCHED_STAGE_FILL_RATIO`, the rule, the fallback) and
`DIAGNOSTIC.md` §31 (the three fixed switches) and §28 (`MOE_EXPERT_CACHE_TABLES` is report-only);
`patches/README.md` blocks 12/15; `utilities/h2d-latency/`.

## 261128.001 (r374, release cut) -- tagged, main and the fork pushed, the release assets published, the images verified 23/23, and the prefill-logit point reads 0.000000

**The cut.**  `v18-919794500-r374` (annotated tag, pushed) = fork re-cut tip
`f5f7a8e25dd4bc22099684c3aa0f10b5500c8862`, tree `760fa359026d1ce33cf22be3377311b95877bfa9` (recorded in
`release.json`), 19 default patches (18 official + temporary `0300`) and 2 optional artifacts.  `main` is
`eba74f69`; `gh run list` reads **Validate delivery set: success (47 s)** and **Release patch set: success** (the
tag's assets).  The default tree was re-derived three independent times with the deterministic re-cut
(`/tmp` throwaway, `~/llama-scratch`, and the fork refresh) and all three produced the same tip, so `.tip` is
reproducible.  `gh api repos/stew675/llama.cpp/branches/rdna-boosts --jq .commit.sha` reads `f5f7a8e25...`.

**Fork refresh (`scripts/fork-refresh.sh --build --gates --push`).**  Branch deleted and re-applied at `919794500`
(strict `git am`), tree matched `release.json`, built the `all` target, `check-shlib-symbols.sh` 16/16, the
coherence gate passed, and the prefill-logit gate reads **mean KLD 0.000000** (limit 0.005) -- the r374 changes are
inert on the default path, as the zero-length-piece and device-lookup fixes should be.  Force-with-lease pushed to
the personal fork only.

**Containers, verified and not assumed.**  The worker watcher on `radiance` picked the tag up on its next poll
(00:00:02), built and pushed by 00:08:07, and `scripts/build-containers.sh --verify-only` then reads
**23/23 tags PRESENT, every moving tag carries this release** (`latest`, `rocm-*`, `server-rocm-*` at
`sha256:004b4edfa987` on 10.2; `full` at `0e2a467184aa`, `light` at `13b26cdac7fd`; the 7.14.1 line the same shape).
No image build ran on the primary box.

**Also in this cut, and found while doing it**: the WORKLOG roll-over had been missed for 2026-11-26 and
2026-11-27 (37 entries still live in `WORKLOG.md`), so both days are archived now
(`archive/worklog/WORKLOG-20261126.md`, `WORKLOG-20261127.md`) and indexed below -- the r374 entry itself is
`261127.027` in the 27th's file.

**Record.** `release.json`; `WORKLOG.md` 261127.027 (the fix and its gates); `INVARIANTS.md` r374.

## Archive index — days before today

| day | entries | ids | file |
|---:|---:|---|---|
| 2026-11-27 | 27 | `261127.001-261127.027` | [`WORKLOG-20261127.md`](archive/worklog/WORKLOG-20261127.md) |
| 2026-11-26 | 10 | `261126.001-261126.010` | [`WORKLOG-20261126.md`](archive/worklog/WORKLOG-20261126.md) |
| 2026-11-25 | 16 | `261125.001-261125.016` | [`WORKLOG-20261125.md`](archive/worklog/WORKLOG-20261125.md) |
| 2026-11-24 | 17 | `261124.001-261124.017` | [`WORKLOG-20261124.md`](archive/worklog/WORKLOG-20261124.md) |
| 2026-11-23 | 27 | `261123.001-261123.027` | [`WORKLOG-20261123.md`](archive/worklog/WORKLOG-20261123.md) |
| 2026-11-22 | 40 | `261122.001-261122.040` | [`WORKLOG-20261122.md`](archive/worklog/WORKLOG-20261122.md) |
| 2026-11-21 | 22 | `261121.001-261121.022` | [`WORKLOG-20261121.md`](archive/worklog/WORKLOG-20261121.md) |
| 2026-11-20 | 7 | `261120.001-261120.007` | [`WORKLOG-20261120.md`](archive/worklog/WORKLOG-20261120.md) |
| 2026-11-19 | 8 | `261119.001-261119.008` | [`WORKLOG-20261119.md`](archive/worklog/WORKLOG-20261119.md) |
| 2026-11-18 | 12 | `261118.001-261118.012` | [`WORKLOG-20261118.md`](archive/worklog/WORKLOG-20261118.md) |
| 2026-11-17 | 9 | `261117.001-261117.009` | [`WORKLOG-20261117.md`](archive/worklog/WORKLOG-20261117.md) |
| 2026-11-16 | 8 | `261116.001-261116.008` | [`WORKLOG-20261116.md`](archive/worklog/WORKLOG-20261116.md) |
| 2026-11-15 | 9 | `261115.001-261115.010 (9; .003 absent)` | [`WORKLOG-20261115.md`](archive/worklog/WORKLOG-20261115.md) |
| 2026-11-14 | 10 | `261114.001-261114.010` | [`WORKLOG-20261114.md`](archive/worklog/WORKLOG-20261114.md) |
| 2026-11-13 | 16 | `261113.001-261113.016` | [`WORKLOG-20261113.md`](archive/worklog/WORKLOG-20261113.md) |
| 2026-11-12 | 10 | `261112.001-261112.010` | [`WORKLOG-20261112.md`](archive/worklog/WORKLOG-20261112.md) |
| 2026-11-11 | 37 | `261111.001-261111.037` | [`WORKLOG-20261111.md`](archive/worklog/WORKLOG-20261111.md) |
| 2026-11-10 | 14 | `261110.001-261110.014` | [`WORKLOG-20261110.md`](archive/worklog/WORKLOG-20261110.md) |
| 2026-11-09 | 12 | `261109.001-261109.012` | [`WORKLOG-20261109.md`](archive/worklog/WORKLOG-20261109.md) |
| 2026-11-08 | 17 | `261108.001-261108.017` | [`WORKLOG-20261108.md`](archive/worklog/WORKLOG-20261108.md) |
| 2026-11-07 | 14 | `261107.001-261107.014` | [`WORKLOG-20261107.md`](archive/worklog/WORKLOG-20261107.md) |
| 2026-11-06 | 22 | `261106.001-261106.022` | [`WORKLOG-20261106.md`](archive/worklog/WORKLOG-20261106.md) |
| 2026-11-05 | 20 | `261105.001-261105.020` | [`WORKLOG-20261105.md`](archive/worklog/WORKLOG-20261105.md) |
| 2026-11-04 | 8 | `261104.001-261104.008` | [`WORKLOG-20261104.md`](archive/worklog/WORKLOG-20261104.md) |
| 2026-11-03 | 15 | `261103.001-261103.015` | [`WORKLOG-20261103.md`](archive/worklog/WORKLOG-20261103.md) |
| 2026-11-02 | 22 | `261102.001-261102.020` | [`WORKLOG-20261102.md`](archive/worklog/WORKLOG-20261102.md) |
| 2026-11-01 | 20 | `261101.001-261101.021 (20; .006 absent)` | [`WORKLOG-20261101.md`](archive/worklog/WORKLOG-20261101.md) |
| 2026-10-31 | 16 | `261031.001-261031.016` | [`WORKLOG-20261031.md`](archive/worklog/WORKLOG-20261031.md) |
| 2026-10-30 | 9 | `261030.001-261030.009` | [`WORKLOG-20261030.md`](archive/worklog/WORKLOG-20261030.md) |
| 2026-10-29 | 8 | `261029.001-261029.008` | [`WORKLOG-20261029.md`](archive/worklog/WORKLOG-20261029.md) |
| 2026-10-28 | 14 | `261028.001-261028.014` | [`WORKLOG-20261028.md`](archive/worklog/WORKLOG-20261028.md) |
| 2026-10-27 | 11 | `261027.001-261027.011` | [`WORKLOG-20261027.md`](archive/worklog/WORKLOG-20261027.md) |
| 2026-10-26 | 8 | `261026.001-261026.008` | [`WORKLOG-20261026.md`](archive/worklog/WORKLOG-20261026.md) |
| 2026-10-25 | 17 | `261025.001-261025.017` | [`WORKLOG-20261025.md`](archive/worklog/WORKLOG-20261025.md) |
| 2026-10-24 | 12 | `261024.001-261024.012` | [`WORKLOG-20261024.md`](archive/worklog/WORKLOG-20261024.md) |
| 2026-10-23 | 6 | `261023.001-261023.006` | [`WORKLOG-20261023.md`](archive/worklog/WORKLOG-20261023.md) |
| 2026-10-22 | 12 | `261022.001-261022.012` | [`WORKLOG-20261022.md`](archive/worklog/WORKLOG-20261022.md) |
| 2026-10-21 | 16 | `261021.001-261021.016` | [`WORKLOG-20261021.md`](archive/worklog/WORKLOG-20261021.md) |
| 2026-10-20 | 15 | `261020.001-261020.015` | [`WORKLOG-20261020.md`](archive/worklog/WORKLOG-20261020.md) |
| 2026-10-19 | 15 | `261019.001-261019.015` | [`WORKLOG-20261019.md`](archive/worklog/WORKLOG-20261019.md) |
| 2026-10-18 | 10 | `261018.001-261018.010` | [`WORKLOG-20261018.md`](archive/worklog/WORKLOG-20261018.md) |
| 2026-10-17 | 8 | `261017.001-261017.008` | [`WORKLOG-20261017.md`](archive/worklog/WORKLOG-20261017.md) |
| 2026-10-16 | 12 | `261016.001-261016.012` | [`WORKLOG-20261016.md`](archive/worklog/WORKLOG-20261016.md) |
| 2026-10-15 | 6 | `261015.001-261015.006` | [`WORKLOG-20261015.md`](archive/worklog/WORKLOG-20261015.md) |
| 2026-10-14 | 8 | `261014.001-261014.008` | [`WORKLOG-20261014.md`](archive/worklog/WORKLOG-20261014.md) |
| 2026-10-13 | 7 | `261013.001-261013.007` | [`WORKLOG-20261013.md`](archive/worklog/WORKLOG-20261013.md) |
| 2026-10-12 | 7 | `261012.001-261012.007` | [`WORKLOG-20261012.md`](archive/worklog/WORKLOG-20261012.md) |
| 2026-10-11 | 18 | `261011.001-261011.018` | [`WORKLOG-20261011.md`](archive/worklog/WORKLOG-20261011.md) |
| 2026-10-10 | 4 | `261010.001-261010.004` | [`WORKLOG-20261010.md`](archive/worklog/WORKLOG-20261010.md) |
| 2026-10-09 | 3 | `261009.001-261009.003` | [`WORKLOG-20261009.md`](archive/worklog/WORKLOG-20261009.md) |
| 2026-10-08 | 10 | `261008.001-261008.010` | [`WORKLOG-20261008.md`](archive/worklog/WORKLOG-20261008.md) |
| 2026-10-07 | 9 | `261007.001-261007.009` | [`WORKLOG-20261007.md`](archive/worklog/WORKLOG-20261007.md) |
| 2026-10-06 | 7 | `261006.001-261006.007` | [`WORKLOG-20261006.md`](archive/worklog/WORKLOG-20261006.md) |
| 2026-10-05 | 16 | `261005.001-261005.016` | [`WORKLOG-20261005.md`](archive/worklog/WORKLOG-20261005.md) |
| 2026-10-04 | 8 | `261004.001-261004.008` | [`WORKLOG-20261004.md`](archive/worklog/WORKLOG-20261004.md) |
| 2026-10-03 | 2 | `261003.001-261003.002` | [`WORKLOG-20261003.md`](archive/worklog/WORKLOG-20261003.md) |
| 2026-10-02 | 8 | `261002.001-261002.008` | [`WORKLOG-20261002.md`](archive/worklog/WORKLOG-20261002.md) |
| 2026-10-01 | 1 | `261001.001-261001.001` | [`WORKLOG-20261001.md`](archive/worklog/WORKLOG-20261001.md) |
| 2026-09-30 | 3 | `260930.001-260930.003` | [`WORKLOG-20260930.md`](archive/worklog/WORKLOG-20260930.md) |
| 2026-09-29 | 5 | `260929.001-260929.005` | [`WORKLOG-20260929.md`](archive/worklog/WORKLOG-20260929.md) |
| 2026-09-28 | 6 | `260928.001-260928.006` | [`WORKLOG-20260928.md`](archive/worklog/WORKLOG-20260928.md) |
| 2026-09-27 | 6 | `260927.001-260927.006` | [`WORKLOG-20260927.md`](archive/worklog/WORKLOG-20260927.md) |
| 2026-09-26 | 4 | `260926.001-260926.004` | [`WORKLOG-20260926.md`](archive/worklog/WORKLOG-20260926.md) |
| 2026-09-25 | 9 | `260925.001-260925.009` | [`WORKLOG-20260925.md`](archive/worklog/WORKLOG-20260925.md) |
| 2026-09-24 | 1 | `260924.001-260924.001` | [`WORKLOG-20260924.md`](archive/worklog/WORKLOG-20260924.md) |
| 2026-09-22 | 3 | `260922.001-260922.003` | [`WORKLOG-20260922.md`](archive/worklog/WORKLOG-20260922.md) |
| 2026-09-21 | 12 | `260921.001-260921.012` | [`WORKLOG-20260921.md`](archive/worklog/WORKLOG-20260921.md) |
| 2026-09-20 | 2 | `260920.001-260920.002` | [`WORKLOG-20260920.md`](archive/worklog/WORKLOG-20260920.md) |
| 2026-09-19 | 3 | `260919.001-260919.003` | [`WORKLOG-20260919.md`](archive/worklog/WORKLOG-20260919.md) |
| 2026-09-18 | 7 | `260918.001-260918.007` | [`WORKLOG-20260918.md`](archive/worklog/WORKLOG-20260918.md) |
| 2026-09-17 | 2 | `260917.001-260917.002` | [`WORKLOG-20260917.md`](archive/worklog/WORKLOG-20260917.md) |
| 2026-09-16 | 2 | `260916.001-260916.002` | [`WORKLOG-20260916.md`](archive/worklog/WORKLOG-20260916.md) |
| 2026-09-15 | 7 | `260915.001-260915.007` | [`WORKLOG-20260915.md`](archive/worklog/WORKLOG-20260915.md) |
| 2026-09-14 | 2 | `260914.001-260914.002` | [`WORKLOG-20260914.md`](archive/worklog/WORKLOG-20260914.md) |
| 2026-09-13 | 7 | `260913.001-260913.007` | [`WORKLOG-20260913.md`](archive/worklog/WORKLOG-20260913.md) |
| 2026-09-12 | 17 | `260912.001-260912.017` | [`WORKLOG-20260912.md`](archive/worklog/WORKLOG-20260912.md) |
| 2026-09-11 | 11 | `260911.001-260911.011` | [`WORKLOG-20260911.md`](archive/worklog/WORKLOG-20260911.md) |

**Follow-up the same day (261128.002, docs/CI).**  The release note's block range was hardcoded `0000-0015` in
`.github/workflows/release.yml` and had been wrong since r356 (blocks `0016`/`0017` shipped while every release note
said otherwise); it is DERIVED from `n_blocks` now, and this tag's published body was corrected by hand to
`0000-0017`.  Found while reading the r375 release page.

**And one wording nit in r375's own code comment, for the next cut** (not worth a revision on its own):
`ggml-backend.cpp`'s measured-rule note says "a ratio near 1 on RDMA-class links and on the x8 box, against ~9 on
the reporter's PCIe 3.0 x16 box".  "RDMA-class" is the wrong term for a PCIe link and the ~9 is INFERRED from his
gather being 38 % faster, not measured; the honest form is "a ratio near 1 on our PCIe5 links ... against a value
well above 2 (his gather wins by 38 %, so the fill must move several times what it reads)".  `INVARIANTS.md` and
`ENVIRONMENT.md` already say it that way.
