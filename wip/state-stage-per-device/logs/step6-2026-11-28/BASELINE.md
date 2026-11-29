# STEP 6 BASELINE — the "before" numbers, taken on the step-5 tree (2026-11-28)

Tree: `~/llama-scratch` @ `d4dd34a93` (release tip) + `steps/0000..0005` applied, `build-rocm` current
(`strings build-rocm/bin/libllama.so.1.0.0 | grep -c "tight %zu + one-row"` = 1).  `build-rocm/bin-r378base` is the
r378 reference.  Box gfx1201 x3 (x8 pair = devices 0,2), ROCm 10.2, 32 threads.

This file is the acceptance test for step 6 (handover §1.5(d)): a per-token path is being touched, so the numbers
below are what any change is compared *against*, and the reachability findings below decide whether step 6 has a
target at all.

## (a) The per-token rate — `llama-bench ... -p 0 -n 128 -r 3`, median of 3 reps

| config | command | tg128 |
|---|---|---|
| Flash-Next IQ3_XXS, x8 pair (`0,2`) | `-sm tensor -ngl 99 -p 0 -n 128 -r 3` | **65.76 ± 0.95 t/s** |
| 35B-A3B UD-Q4_K_M, x8 pair, `-ncmoe 10` | same + `-ncmoe 10` | **101.92 ± 3.37 t/s** |
| Flash-Next IQ3_XXS, **3 devices** (`0,1,2`) | same as row 1 | **68.71 ± 1.06 t/s** |

Raw: `baseline-bench.txt`.  A 1-2 % move is the scale that matters; it will not show in any state arm.  Re-take
these, interleaved with the change, in the same session (`INVARIANTS.md` r369 item 11).

## (b) The state arms still read the step-5 numbers (the tree is the step-5 tree)

`probe/run-arm.sh base-check ... LLAMA_STATE_TIMING=1 LLAMA_STATE_STAGE_PER_DEVICE=1` (Flash-Next, x8 pair, 15 500
chars): shas **`05b1745d26b4` / `e87d5320af4b`** (identical to `logs/step5-2026-11-28/`), KV flush
`109 windows, 226.5 MiB, per-device 637 piece(s) in 2 region(s): tight 48 + one-row 589 + strided 0; per-row copies
expected 0`, **144 `arm=tight`**, **0 `arm=per-row`**, and the two per-device needs still sum to the flush
(`119.8+106.7 = 226.5`, `56.5+56.1 = 112.6`).  Log: `out-base-check/`.

## (c) Is the multi-row population reachable?  YES — three arms, all measured

The state gate never reaches these reads (step 0's finding), so each one was driven directly.  The census is
`LLAMA_STATE_TIMING=1`; in `llama-bench` it needs **`-v`** (the `d2h:` line is a ggml `INFO`, which `llama-bench`
hides by default — that is a run-recipe fact, not a code fact).

| # | arm | the read it produced | class |
|---|---|---|---|
| 1 | **plain decode** (35B, `-sm tensor`, `-n 32`, `-lv 4`) | **none at all** — `n_outputs == 1` makes the meta walker issue `n_copies == 1`, and `ggml_backend_tensor_get_2d_async` sends that to the plain `get_tensor_async` (one contiguous 1-D copy per device, no row loop, no census line) | free/legal, as the handover said |
| 2 | **verify batch** (35B + DFlash2 draft, `LLAMA_DFLASH_DEV=0`, `-lv 4`) | `d2h: dev 0/1 arm=per-row 496640 B x 4 rows, pitches 496640/993280` × 8 (~4 verify rounds) | **multi-row, per-row** — a 4-row logits read *every speculator step* |
| 3 | **layer-input extraction** (same run, host path: `LLAMA_DFLASH_DEV=0`; `DFlash target features via host copies` in the log) | `d2h: dev 0/1 arm=per-row 1024 B x 17 rows, pitches 1024/2048` × 24 (~12 reads per device) | **multi-row, per-row, small rows** |
| 4 | **batch embeddings**, 35B: `llama-bench -p 512 -n 0 -embd 1 -v` (pp512 = 5 209 t/s) | `d2h: dev 0/1 arm=per-row 496640 B x 512 rows` | **multi-row, per-row** |

**Correction to the handover's §1.5(c), measured here.**  The handover expected the multi-row population to be
layer-input extraction plus batch embeddings, and the per-token logits path to be single-row.  Arm 2 shows the
logits read is multi-row **whenever a speculator verifies** (`n_outputs` = the verify width, 4 rows here) — which is
also the exact shape `TODO` #124 / issue #313 recorded for the r364 abort (`5 copies`, i.e. a verify batch).  So the
population step 6 would convert is on the per-token path of every speculative arm, not only on two opt-in features.

**And the rows are large.**  That is the number that decides the design: the per-row loop costs ~1.5 µs of
*submission* per row, while these rows are 496 640 B (the 35B's vocab split), i.e. ~50 µs of copy each.  A per-device
destination removes that submission cost but adds a host splice of the *same bytes* — see §(e).

### The arm that does not work (a pre-existing bug, not the campaign's)

`llama-bench -p 512 -n 0 -embd 1` on **Flash-Next** aborts:
`ggml/src/ggml-backend.cpp:817: GGML_ASSERT(offset + size <= ggml_nbytes(tensor) && "tensor read out of bounds")`,
from `llama_context::decode` → `ggml_backend_tensor_get_async`.  **Reproduced identically on `bin-r378base`**, so it
precedes the campaign (logs: `reach-embd-bench.txt`, `reach-embd-bench-r378base.txt`).  Measured with a one-off probe
(reverted) on the failing read: the tensor is **`result_embd_pooled`, `ne = [2560, 512, 1, 1]` (5 242 880 B)**, and the
read asks **20 971 520 B** = 512 rows x **10 240** floats, i.e. it uses `n_embd_out()` while the graph's tensor is
`n_embd` wide.  qwen4exp sets `n_embd_out_impl = dsv4_hc_mult * n_embd` (`src/models/qwen4exp.cpp`, hyper-connection
multiple 4 -> 10 240 vs 2 560).  Both halves are **upstream** (`n_embd_out` and this qwen4exp line: commits from
2026-08-27 and 2026-10-27), so it is an upstream bug with a delivery-flavoured trigger, and at `n_outputs == 1` it does
not assert — it silently returns 4 rows' worth of the tensor as one row.  Out of scope here: reported, not fixed (an
`upstream/` candidate if the maintainer wants one).  The 35B shape is the embeddings arm for step 6.

## (d) What the baseline therefore says

* The per-token rates in §(a) are the bar: **no step-6 change may move them by more than noise**, and the state arms
  in §(b) must read exactly the same lines.
* The multi-row population is **reachable and common** (§c arms 2-4), so step 6 has a target — but every converted
  read would pay a host splice over rows of 0.5 MB.  The decision is therefore a *measurement*: convert behind a
  switch, measure arms 2/3/4 in both modes, and take (a) multi-row-only, (b) everywhere, or (c) no code change with
  the decision recorded — the handover's own preference order.
* The census cannot answer "which read is this": the `d2h:` line names the device, the class, the size and the row
  count, but **not the tensor**.  Step 6 owes that (the handover's "extend the census to the output/layer-input
  path"), and it is what turns the arms above into named reads instead of a size that has to be inferred.

## (e) The splice arithmetic (why the measurement, not the intuition, decides)

Host `memcpy` ≈ 15-20 GB/s here; the D2H link measured 9.7-11.1 GiB/s (step-3 arms).  So a packed per-device stage
plus a host splice turns one read of *X* bytes into: *X* over the link (now 1 queued copy per device instead of
`rows`), **plus** *X* through the host copy engine.  For a row of 496 KB the saved submission is ~1.5 µs and the
added splice is ~25-30 µs: a loss.  For a row of 1 KB (arm 3) the saved submission is ~1.5 µs and the splice is
~0.05 µs: a win, on a read that happens ~12 times per 32-token generation (~0.6 ms of ~130 ms).
