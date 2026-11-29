# STEP 6 — the output / layer-input destinations: the census names its reads, and the conversion is a measured loss (2026-11-28)

Campaign code: [`../../steps/0006-census-names.patch`](../../../steps/0006-census-names.patch) (delta on 0000-0005).
Baseline it is judged against: [`BASELINE.md`](BASELINE.md) (same date, same tree, same session).

## What the step asked (handover §4)

Give the output and layer-input destinations the same treatment the state stage got (one packed pinned region per
device, one tight copy per piece), **without regressing the per-token path** — and measure first, because
`n_outputs == 1` makes the logits read one 1-D copy per device already, where a per-device set would add a host splice
for nothing.  The handover's three admissible outcomes were (a) multi-row only, (b) everywhere if the splice is below
noise, (c) no code change with the decision recorded.

## The measurement (BASELINE.md is the detail; this is the result)

The multi-row population is **reachable** — three arms, all driven, all identified by tensor name after this step's
census change:

| arm | read | class before |
|---|---|---|
| verify batch: 35B + DFlash2, `LLAMA_DFLASH_DEV=0` | `d2h: dev 0/1 'result_output' arm=per-row 496640 B x 4 rows, pitches 496640/993280` (8 reads = 4 rounds × 2 dev) | per-row |
| batch embeddings: `llama-bench -p 512 -n 0 -embd 1 -v` | `d2h: … 'result_output' arm=per-row 496640 B x 512 rows` | per-row |
| plain decode, 1 output row | **no `d2h:` line at all** (`n_copies == 1` → plain contiguous `get_tensor_async`) | free |
| layer-input extraction (the handover's expected population) | **not per-row on this shape**: the target's layer-input tensor reads as one contiguous copy (the MIRRORED/one-device branch), so it never enters the row-block path | free |

Two corrections to the handover, both measured:

1. **The logits read is multi-row whenever a speculator verifies** (4 rows here), i.e. the population is on the
   per-token path of *every speculative arm*, not only on two opt-in features.  That is also the shape `TODO` #124 /
   issue #313 recorded for the r364 abort (`5 copies`), now explained rather than merely observed.
2. **`--spec-type draft-dflash2` does not load a draft at all** on this build: `common_params_speculative::uses_dft()`
   does not list `COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH2`, so `-md` is ignored with a WRN ("no enabled speculative type
   drafts with a model").  The arm that works is **`-md <dflash2 gguf>` with no `--spec-type`** — the GGUF's arch
   (`dflash`) auto-detects `draft-dflash`, and "the head of the loaded draft picks the driver".  Reported, not
   changed here (it is delivery behaviour, and the working invocation is what the campaign needed).

And the numbers that decide it:

| component | measured |
|---|---|
| per-row submission cost | **≈1.5 µs per queued copy** (step 0's 207 408 copies in 308.9 ms) |
| what a conversion saves on this population | 4 rows → 8 submissions become 2: **≈12 µs** per verify step |
| what a conversion adds | a host splice of the same bytes: 4 MiB at **80.3 GB/s measured host memcpy** = **≈52 µs** |
| the destination's own weight (the existing `LLAMA_OUTPUT_PINNED` A/B, 3 interleaved reps) | pinned **238.6 / 240.4 / 240.8 t/s** vs pageable **227.5 / 228.1 / 225.1 t/s** → **−5.5 %** for a *blocking* destination |

So the per-row form costs **0.07 %** of a verify step (12 µs of ~16.4 ms) and the packing that would remove it adds
**0.3 %** (52 µs) — a conversion is a small, measurable **loss**, and the foreign-owned pinned destination is itself
the *cheapest* choice available (5.5 % better than the pageable alternative).  **Step 6 therefore takes outcome (c):
no copy-path change, decision recorded (maintainer confirmed 2026-11-28)**, and the structural rule stays what r364 made it — a *copy* rule ("never a
2-D D2H") enforced where the copy is issued, not a property of the allocations.

## What the step *does* ship: the census names the read

`d2h:` now carries the tensor name (`'result_output'`, `'cache_k_l19 (view)'`, `'cache_v_l5 (view)'`, …), with
`(unnamed)` for a tensor without one.  Why it is not cosmetic: the verify-batch logits read and a batch-embeddings read
are the *same* size and row shape (`497 KiB rows`) and only the name separates them; the 17-row/1 KiB reads in the
DFlash2 arm turned out to be the **draft context's KV cache** (`cache_k_l*/cache_v_l*`), not the layer inputs the
handover expected — a 5-minute identification that a row count could not give.  The class fields (`tight` / `one-row`
/ `strided`), the row count and the pitches are unchanged, so step 5's arithmetic still reads.

Documented in the code next to `ggml_cuda_d2h_census`, in the same place the line's other fields are explained.

## The gates this step ran (nothing in the copy path changed, so the oracles are the ones a log-format change owes)

| gate / arm | result |
|---|---|
| `gate-state-pipe.sh`, switch on | **PASS**, 5/5 restored cycles byte-identical to the synchronous arm on all five arms, **0.37x** sync (15.5 vs 41.7 ms) — identical to step 5 |
| `gate-state-pipe.sh`, `KV_WINDOW=4096` | **PASS**, **0.43x** (18.4 vs 42.9 ms) — identical to step 5 |
| `gate-state-pipe.sh`, switch **off** (the fallback control) | **PASS** at **1.58x**, and its census reads the r378 shape: `1760 arm=per-row` + `440 arm=staged` |
| Flash-Next state arm (x8 pair, 15 500 chars) | shas `05b1745d26b4` / `e87d5320af4b` (= step 5), `tight 48 + one-row 589 + strided 0`, **144** `arm=tight`, **0** `arm=per-row` |
| per-token rates, 3 configs (`-p 0 -n 128 -r 3`) | 66.28 ± 0.75 (Flash-Next x8, was 65.76), 105.51 ± 1.75 (35B `-ncmoe 10` x8, was 101.92 — this arm drifts, `INVARIANTS` r369 item 11), 68.84 ± 1.06 (3 devices, was 68.71) |
| speculative text identity | `sha=c79283fa2303` on **both** destination arms (`LLAMA_OUTPUT_PINNED=1` and `=0`) |
| `scripts/check-gpu-faults.sh` | clean on every arm above (`gate-*` dirs + `out-*` logs) |
| `validate-set.sh` / `check-rung-file-sets.py` | **not owed**: campaign code only, `patches/` untouched (owed at promotion) |

`scripts/gate-prefill-logits.sh` is not owed either: no copy path, no kernel and no numerics changed — the patch adds a
`const char *` parameter and a format field.

## The decision, in one line for the promotion record

**The output and layer-input destinations keep one pinned allocation owned by device 0.**  Every read into them is a
1-D copy (r364's rule, satisfied by construction at the only place a 2-D read could be issued), a per-device stage
would add a host splice measured at ~4x the submission cost it removes, and the pinned foreign-owned destination is
5.5 % faster than the pageable one.  What would reopen it: a shape whose output read is row-blocked with *small* rows
(thousands of rows of ≲1 KiB, i.e. the state path's own shape) — that shape does not exist in the delivery's
configurations today.
