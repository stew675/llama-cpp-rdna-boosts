# issue-398-moe-fill-race -- does a host-expert FILL race the compute on the DISCRETE tier?

> **OPEN as a diagnostic arm.**  Nothing in `patches/`, no block, no gate, no knob.  This is the switch that
> GitHub issue #398's Windows NaN asks for ("a kill switch for a specific async copy on that path, or a place
> where you would put an extra event wait"), and the record of what the discrete tier actually guards.

## Why the arm exists, and why it is NOT the GTT path

The `GGML_MOE_FILL_DRAIN` name is deliberately *not* the GTT store's drain: the GTT/UMA arena tier (gfx1151)
already stream-synchronises its direct fill (`fill_slot_direct_locked`, `g_gtt_arena`-gated), and it does not run
on a discrete card at all.  The reporter is on gfx1201, so this arm covers the **discrete** tier's two fills:

* the **pool fill**: a host `pread` straight into the pinned pool (`pool_fill_slot_locked`);
* the **arena fill**: an arena slot filled from the pool or the host (`fill_slot_from_host`).

Nothing in CUDA/HIP orders a *host* write against an in-flight kernel; only a drain, or an event the readers
record and this side waits on, does.  The switch takes a `cudaDeviceSynchronize()` at those two sites (skipping a
captured stream and saying so), so an arm that never drained cannot be read as "the fill is innocent".

## What the code already guards (checked, so the arm is aimed at what is left)

* **the pool slot itself**: `expert_src_done()` records a per-slot, per-device drain event after each copy, and
  `pool_reap_locked()` frees a slot only once those events have fired.  A host `pread` cannot land on a slot the
  device is still reading.  This candidate is therefore **out on the code**, before any A/B.
* **the scheduler's staged ring**: `ggml-backend.cpp` waits on the previous consumer's event before filling a
  buffer (`stage_wait`), and the pinned stage ring waits on its own slot event before the host memcpy
  (`ggml-cuda-moe-cache-hooks.cu`).
* **the gather**: it deliberately skips `wait_before_overwrite()` because it writes `input_cpy` on the split
  backend's **compute** stream, ordered after the previous pass's read on that same stream
  (`ggml-backend.cpp`, "NO `wait_before_overwrite()`").  That argument is exactly why a one-device arm should not
  race here, and it is falsified only by a reader on another stream.

## What is live on the reporter's shape (measured here, r382, 1 x R9700)

Flash-Next GSQ-RCO IQ3_XXS, `-ncmoe 47 --host-experts pool -c 131072 -b 8192 -ub 8192 -fa on -ctk/ctv q8_0`,
a 9,991-token prompt, 8 generated tokens, heat prior pinned:

| site | armed? | census |
|---|---|---|
| pool fill | **no** | the pool is a full mirror: `h=1.0000 (76277/76277)`, `fills=72192`, `evictions=0`, so no slot is ever filled after load |
| arena fill | **yes** | `MoE expert cache: h=0.6549 (8645/13200 reaches), fills=76277 evictions=2569` |
| gather | n/a | `device gather: 276 calls (276 pool-backed, 0 by the used-expert bitmap), 0 routed experts copied ... (neither tier)` |

So on a mirror pool the arm's pool site is dead by measurement, and the arena fill is the one that runs 76k times
in a 10k-token visit.  That is why the switch is worth one A/B on his box: it separates "the arena fill races
something" from "the fill path is innocent".

## Run it

```bash
cd ~/llama.cpp
git apply /path/to/moe-fill-drain.patch      # 80-line diff, one file
~/bin/build-llama-rocm                       # or: cmake --build build-rocm --target llama-server
GGML_MOE_FILL_DRAIN=1 llama-server ... -lv 4  # the WARN lines prove which sites armed
```

It is inert by default and was verified inert on this shape (the same 163-character text with and without the
switch at 2,010 tokens).  It costs one device sync per fill, so it is slow: it is a bisect arm, never a fix.

## Verdicts this arm can return

* NaN gone with `GGML_MOE_FILL_DRAIN=1` -> the race is around a fill, and the surviving subset is the arena fill
  (the pool site is provably free of it).  Then the fix is an event wait on the arena slot's last reader, which is
  shippable, and the pool's existing per-slot events are the model to copy.
* NaN unchanged -> the fill path is innocent on his box, and the next suspects are the scheduler's `ids` readback
  and its `used-expert` computation, i.e. a host decision taken from a device tensor.

## Integration after the rebase (owed, not done here)

If the arm earns its keep, it becomes a `DIAGNOSTIC.md` entry (same section number in `ENVIRONMENT.md`), its site
list goes into the block that owns `moe-expert-cache.cu` (block 15) as a `patches/README.md` note, and the
per-node NaN counter the reporter has written is the better long-term instrument: it belongs in the repo as a
check once his attribution and consent are settled.
