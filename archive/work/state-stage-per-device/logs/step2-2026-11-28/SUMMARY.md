# STEP 2 — the per-device stage, allocated but not yet used (2026-11-28)

Campaign code: [`../../steps/0002-per-device-stage.patch`](../../../steps/0002-per-device-stage.patch) (a delta on
`0000-census` + `0001-split-plan`; the series applies to `release.json`'s tree in order — verified on a pristine
archive of the tip, tree identical afterwards).  Switch: **`LLAMA_STATE_STAGE_PER_DEVICE=1`**, default off.

## What this step does, and what it deliberately does not

`state_stage()` gains a **set**: one grow-only pinned region per simple device of the `-sm tensor` split
(`ggml_backend_dev_host_buffer_type(ggml_backend_meta_dev_simple_dev(output_dev, j))`), each sized from the **split
plan** (`needs[j] = Σ n_rows × size` over the pieces the plan puts on device *j*) and grown only.  `Σ needs` is a
property of the plan (a plan tiles its window — step 1), so **the cap stays a TOTAL**: the existing
`llama_state_async_enabled(total)` bounds the sum, each region's 16 MiB granule adds at most `n_dev × 16 MiB`, and a
plan that does not add up is a **decline** (warning, single region, exactly today's behaviour) rather than an
over-pinned set.

**Every copy stays where it is.**  The flush still reads/writes the single region; the set is allocated and its
sizing is checked, which is what this step is for: the cost of holding the set is measured on its own, before any
byte of the state path moves (step 3).  So this step's honest description is "the regions exist and are sized
correctly, and nothing uses them yet".

## The numbers

Flash-Next GSQ-RCO IQ3_XXS, nch 15 500 (4 290 tok), x8 pair, `LLAMA_STATE_TIMING=1 LLAMA_STATE_STAGE_PER_DEVICE=1`:

```
state stage: per-device 2 region(s), 577 piece(s) [pieces/window 1x1,6x36,10x36], need/pinned
             56.5/64.0 MiB on ROCm0 + 56.1/64.0 MiB on ROCm1 (state 112.6 MiB)          <- the recurrent flush
state stage: per-device 2 region(s), 637 piece(s) [pieces/window 1x13,2x24,6x36,10x36], need/pinned
             119.8/128.0 MiB on ROCm0 + 106.7/112.0 MiB on ROCm1 (state 226.5 MiB)     <- the KV flush
state stage: dest ROCm_Host on ROCm0, 240.0 MiB (226.5 MiB requested), grow-only        <- the single region (still the copy target)
```

* **`need` adds up to the flush exactly** (56.5+56.1 = 112.6; 119.8+106.7 = 226.5) — the plan's tiling, on the real
  shapes;
* the **pieces/window histogram closes the loop with step 0**: the KV flush's `2x24` are the 24 single-run-per-device
  windows, i.e. exactly the `48 reads = 24 windows × 2 devices` the census counted as the 207 408-copy per-row class.
  The `1x13` windows are already whole-window copies, and the `6x36` / `10x36` are the **multi-segment** windows step
  1 measured as un-tightenable (their pieces are one row each, so they are one copy per piece either way);
* **grow-only per region**: a second identical flush reads `56.5/128.0` and `56.1/112.0` — the set keeps the larger
  allocation, as the single region does (r96).

**The cost of splitting the step in two, stated plainly:** while the switch is on *both* the set (240 MiB pinned for
the KV flush) and the single region (240 MiB) are held — ~2× the pinned footprint — because the copies still need the
single region.  Step 3 removes the single region from the pinned set when the switch is on.

## Gates

| arm | result |
|---|---|
| `gate-state-pipe.sh`, switch **on** | PASS, all five arms, `5/5` restored cycles byte-identical to the sync arm, faults clean |
| `gate-state-pipe.sh`, switch **off** | PASS, same |
| restored text, both runs × 5 arms | `b4ce96073d2d` × 5 in all ten — identical to steps 0 and 1 |
| the gate's own census, switch on | `sync` 440 `arm=staged`, `pipe` 440 `arm=per-row` (unchanged), and **45** `per-device` lines in `pipe` (the set is real) |
| 1-GPU inertness (`NGPU=1 NCMOE=40`), switch on | PASS, and **zero** `per-device` lines: `dest ROCm_Host on ROCm0` only, i.e. `state_stage_dev_count() == 1` and both accessors decline |
| `tests/test-backend-meta-plan` | 24/24 (unchanged) |

The 3-device geometry is not re-measured here: it is the same code path with `n_dev` regions, and step 3 is where the
per-device *copies* are judged, so the 3-device arm is taken there with the copies actually running.
