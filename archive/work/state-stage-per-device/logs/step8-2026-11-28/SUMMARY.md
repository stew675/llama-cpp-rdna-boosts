# STEP 8 — ONE walker: the meta backend's read and write consume the split plan (2026-11-28)

Campaign code: [`../../steps/0008-one-walker.patch`](../../../steps/0008-one-walker.patch) (delta on 0000-0007).  This is
step 7.2 of the plan ("one walker"), taken on the maintainer's instruction the same day: *duplicated code is a silent
divergence risk, so collapse it.*

## What was duplicated

`ggml/src/ggml-backend-meta.cpp` walked the split geometry (`axis`, `n_segments`, `nr[]`, `ne[s*n_bufs + j]`) **three
times**:

| walker | lines before | what it did |
|---|---|---|
| write — `ggml_backend_meta_buffer_set_tensor` | ~180 | its own branches: segmented multi-repeat with per-device `simple_offsets`, partial head/tail rows, MIRRORED fan-out, PER_DEVICE abort |
| read — `ggml_backend_meta_get_tensor_impl` | ~160 | its own four branches: axis-1 row window, segments/repeats, single-segment chunk path, MIRRORED |
| plan — `ggml_backend_meta_split_plan` (step 1) | ~195 | the same branches again, as the list of row-block copies |

Step 1 added the third on purpose (the step was additive), and `tests/test-backend-meta-plan.cpp` held the plan to the
getter by applying it **by hand**.  Step 4 then paid for the divergence: the plan is read-shaped, a consumer applied it
to the restore direction, and a MIRRORED window was written to ONE device while the other kept the previous state --
torn text on an arm the gate cannot see.

## What this step does

* **`ggml_backend_meta_buffer_set_tensor` and `ggml_backend_meta_get_tensor_impl` now consume
  `ggml_backend_meta_split_plan`** through one helper (`ggml_backend_meta_plan_pieces`), so the geometry is interpreted
  in ONE place.  341 lines of duplicated walk became ~120, and every consumer sees the same pieces.
* **The direction is stated once, in the plan** (`mirrored`): a read takes the named device, a write fans out to every
  device.  The write no longer re-derives it.
* **The ragged ends of a write are the plan's geometry too**: a window that starts or ends mid-row is one *one-row
  plan* per ragged row (`ggml_backend_meta_set_row_clipped`), clipped by the caller's byte range -- not a fourth walk.
* **Kept, and named so it cannot be mistaken for one:** `SPLIT_AXIS_PARTIAL` is not a geometry (every device holds the
  same numbers and the caller's are their sum, so a write divides by the contributor count; the plan distributes bytes,
  it does not scale them), and the **tail zero-fill** of a fused (segmented) tensor's partial row is *policy*: it
  writes bytes the caller did not ask for, so it stays restricted to the shape that relies on it.

## The latent bug the collapse fixed, found by the oracle

The write oracle below aborted on its first run: **a windowed write to a row-split (axis-1) 2-D tensor was impossible**
-- the setter's chunk unit there is `nb[axis+1]` = `nb[2]` = the WHOLE tensor, so any window smaller than the tensor
tripped `offset % chunk == 0` / `size % chunk == 0`.  The getter has a special case for exactly that shape (the MTP
draft head's row subset), the setter never did, and nothing in the delivery writes such a window today -- so it was a
latent asymmetry, i.e. precisely the class the collapse exists to remove.  It works now: the `axis1-subwindow-2d/3d`
cases write half the tensor's rows and the slices match the plan byte for byte.

## The oracle: the plan is now held to BOTH implementations

`tests/test-backend-meta-plan.cpp` gained a **write direction** per case: it writes a window through the buffer
(`ggml_backend_tensor_set`), scatters the same blob into a shadow of every device slice **through the plan** (fanning a
`mirrored` piece out to all devices), and requires the device slices to match byte for byte; the read check (plan vs the
buffer's own `ggml_backend_tensor_get`) is unchanged.  So the test is no longer "the plan agrees with arithmetic" but
"the plan agrees with the implementations that consume it".

**24/24 cases PASS** -- 2 and 3 devices x column/row/deep splits x segments+repeats x `Q8_0` x sub-windows x MIRRORED,
each in both directions.  Before the collapse the same file would have aborted on `axis1-subwindow`.

## Verification (all arms on the step-8 build)

| arm | result |
|---|---|
| Flash-Next, x8 pair, state arm (`LLAMA_STATE_TIMING=1`) | shas **`05b1745d26b4` / `e87d5320af4b`** (= every earlier step), `tight 48 + one-row 589 + strided 0`, **144 `arm=tight`**, 0 per-row |
| Flash-Next, **3 devices** | `1a0016a842ef` / `e87d5320af4b` (= step 5/7.1), 144 `arm=tight` |
| Flash-Next, **1 GPU**, host experts pinned (`-ncmoe 48 -lme mirror --lazy-mode off`) | `a2731686e343` / `e87d5320af4b` (= step 7.1), saves 11.2-14.0 ms, **0** per-device lines, no assert |
| 35B-A3B + DFlash2 (speculator: axis-1 row reads per verify batch, draft-KV ingest) | `draft acceptance = 0.95833 (23/24)` -- identical to the pre-collapse arm |
| `gate-state-pipe.sh` | **PASS**, 5/5 cycles byte-identical, **0.36x** sync (14.9 vs 41.8 ms) |
| `gate-state-pipe.sh` + `KV_WINDOW=4096` | **PASS**, **0.43x** (18.3 vs 42.9 ms) |
| `gate-meta-seg-drain.sh` (on this build) | **PASS** -- 90 drains during a `-lm none` load, one text `8e7cb6422ad1` across 4 loads |
| `gate-ckpt-reuse.sh` | **PASS** -- 3 kept checkpoints, no token moved |
| `gate-spec-reuse-window.sh` | **PASS** -- 6/6 turns, both mrope modes, faults clean |
| `gate-prefill-logits.sh` | **PASS** -- mean KLD **0.000000**, same-top-p 100 % |
| `tests/test-backend-meta-plan` | **24/24** |
| `scripts/check-gpu-faults.sh` | clean on every arm above |

`tests/test-llama-context` and the delivery's own gates (`validate-set.sh`) are **owed at promotion**, not here: this is
`wip/` code and `patches/` is untouched by the step.

## What this does not do

It does not remove the *policy* differences between the two directions (a read takes a MIRRORED window from one device,
a write fans out -- that is the plan's `mirrored` flag, not a second walk; a write zero-fills a fused tail, a read does
not).  It also does not touch the other geometry consumers in the same file (the per-device `set_tensor_2d` paths and
the split-state setters), which are separate walks: collapsing those is future work of the same shape, and the point of
this step is that the *plan* is now the reference they should move to.
