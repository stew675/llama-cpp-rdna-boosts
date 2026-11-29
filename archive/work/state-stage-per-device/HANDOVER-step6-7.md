# HANDOVER — steps 6 and 7 of `state-stage-per-device` (written 2026-11-28, after step 5)

> **UPDATE 2026-11-28 (same day, a later session): STEPS 6 AND 7.1 ARE DONE — read this box first, then the two
> SUMMARYs, and treat §1.5/§4 below as the *plan* this session executed rather than as instructions.**
> * **Step 6 = the handover's outcome (c): no copy-path change.**  Records:
>   [`logs/step6-2026-11-28/BASELINE.md`](logs/step6-2026-11-28/BASELINE.md) (the §1.5 baseline: per-token rates, the
>   state arms, and the reachability arms) and [`logs/step6-2026-11-28/SUMMARY.md`](logs/step6-2026-11-28/SUMMARY.md)
>   (the decision and its numbers).  `steps/0006-census-names.patch` ships what was missing: the `d2h:` line now
>   **names the tensor**.  Three corrections to what is written below: (i) **`--spec-type draft-dflash2` loads NO
>   draft** on this build (`uses_dft()` omits DFLASH2) — use `-md <dflash2 gguf>` alone, the GGUF's arch
>   auto-detects; (ii) the logits read **is** multi-row whenever a speculator verifies (4 rows, `arm=per-row`), so
>   the population is on the per-token path of every speculative arm; (iii) the 17-row/1 KiB reads in the DFlash2 arm
>   are the **draft context's KV cache**, not the layer inputs (which read contiguously here).  Also found:
>   `llama-bench -p 512 -n 0 -embd 1` on **Flash-Next** aborts in `decode` on a pre-existing assert (reproduced on
>   `bin-r378base`).
> * **Step 7.1 is done**: `LLAMA_STATE_STAGE_PER_DEVICE` defaults **ON** and `=0` is the kill switch
>   (`steps/0007-default-on.patch`, [`logs/step7-2026-11-28/SUMMARY.md`](logs/step7-2026-11-28/SUMMARY.md)).  Still
>   open from §5: the switch's + the single-region path's **deletion** (one release after the flip), and the
>   promotion/block decision (the maintainer's).  **7.2 (the one-walker collapse) is DONE too**: the read and the write
>   now consume `ggml_backend_meta_split_plan` through one helper (~341 lines -> ~120), the oracle drives both
>   implementations in both directions (24/24) and it caught a latent write asymmetry (a windowed write to a row-split
>   2-D tensor was impossible) -- `steps/0008-one-walker.patch`, `logs/step8-2026-11-28/SUMMARY.md`.  §5.3's answer: **neither**
>   `rows_to_host` arm may be deleted (the kill-switch arm reaches `per-row` 144 times, the gate's synchronous arms
>   reach `staged` 440).
> * A 1-GPU inertness arm exists on Flash-Next itself: `-ncmoe 48 -lme mirror --lazy-mode off` fits the 70 GiB
>   IQ3_XXS tree in one card, and the campaign's code is inert there (no per-device line, no `d2h:` line, text equal
>   to the synchronous arm).  The 245.6 MiB flush's one 0.9 GiB/s reading in the first such run is **not**
>   reproducible and **not** expert-streaming contention: the same shape repeats at 13.95 / 13.96 / 11.21 / 11.66 ms
>   and a 5 s idle gap moves nothing (`logs/step7-2026-11-28/SUMMARY.md`).
> * **The delivery moved under the campaign (same day):** block 09 was amended for the `uses_dft()` drift this session
>   found (`draft-dflash2`/`draft-lilicorr` were not in the predicate, so `--spec-type draft-dflash2` loaded no draft)
>   -- `WORKLOG.md` 261128.022, `patches/README.md` block 09.  The delivery tip is now `3a4a96b61` (tree `8e21d5625`),
>   `~/llama-scratch` sits on that tip **plus** `steps/0000..0007`, and the campaign's recorded arms remain valid: the
>   amendment touches only `common/common.h`'s speculative-type predicate, which no state/output arm uses.

**Read this first, then the campaign [README](README.md) (§0-§9 = the live plan), then the step SUMMARY under
`logs/stepN-2026-11-28/` for whichever step you are touching.**  This file exists so a cold session can continue
without re-deriving anything: everything below is measured or written down somewhere specific.

**One line.**  The campaign replaced the batched state copy's destination (ONE device's pinned allocation, read by
every device of a `-sm tensor` split) with one packed pinned region per device, so every state read/write is ONE tight
copy per piece onto the device that owns it.  Steps 0-5 are done, gated and committed.  **Steps 6 (output +
layer-input destinations) and 7 (flip, delete, clean up) remain.**

---

## 1. The state of the world

| what | where |
|---|---|
| branch | `archive/work/state-stage-per-device` (6 commits, `925c2950`..`01d4bfc5`); **`main` is untouched at `2d4fb02f`** |
| campaign code | `archive/work/state-stage-per-device/steps/000{0..5}-*.patch`, a **DELTA series**, applied IN ORDER to `release.json`'s tree |
| the tree it is applied to | `~/llama-scratch` (release tip `d4dd34a93`), **currently has all 6 patches applied and a current build** |
| binaries | `~/llama-scratch/build-rocm/bin` = the step-5 build; `~/llama-scratch/build-rocm/bin-r378base` = the r378 reference |
| arms / numbers | `logs/step{0..5}-2026-11-28/SUMMARY.md` + the per-arm gate dirs (gitignored) |
| the engineering facts | `INVARIANTS.md`, sections `r379-wip (261128.013 .. 261128.018)` — six entries, one per step |
| the dated record | `WORKLOG.md` entries `261128.013`..`261128.019` (newest first) |
| the campaign row | `wip/CAMPAIGNS.md`, `state-stage-per-device/` |

Verify the tree state before you start:

```sh
cd ~/llama-scratch && git status --short          # expect ~10 modified files + tests/test-backend-meta-plan.cpp
git log --oneline -1                              # d4dd34a93 (detached)
strings build-rocm/bin/libllama.so.1.0.0 | grep -c "tight %zu + one-row"    # 1 = the step-5 build is current
```

If the tree is dirty with the series, the quickest reset is `git checkout -- . && git clean -fd tests/` then re-apply
the six patches in order.  **Never** apply a `wip/` patch to `~/llama.cpp` or the fork; the delivery is untouched.

## 1.5 FIRST ACTION: establish the baseline (no code, ~20 minutes)

**Do this before designing or editing anything.**  Step 6 is a per-token path, so its acceptance is a *comparison*, and
a comparison needs numbers taken from this exact tree on this exact box.  Record them in
`logs/step6-2026-11-28/BASELINE.md` (create the dir) and cite that file from the step's SUMMARY.

**(a) The per-token rate — the number no step-6 change may regress.**  `llama-bench` in the build dir supports
`-sm tensor`, `-ncmoe`, `-p 0 -n N` (verified on this box):

```sh
cd ~/llama-scratch
HIP_VISIBLE_DEVICES=0,2 ./build-rocm/bin/llama-bench \
  -m /llm/models/Qwen3.8/Flash-Next/GSQ-IQ3_XXS/Qwen3.8-Flash-Next-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf \
  -sm tensor -ngl 99 -p 0 -n 128 -r 3                       # the x8 pair
HIP_VISIBLE_DEVICES=0,2 ./build-rocm/bin/llama-bench \
  -m /llm/models/Qwen3.6/35B-A3B/Q4_K_M/Qwen3.6-35B-A3B-UD-Q4_K_M.gguf \
  -sm tensor -ngl 99 -ncmoe 10 -p 0 -n 128 -r 3             # the gate shape
# and once with HIP_VISIBLE_DEVICES=0,1,2 for the 3-device figure
```

Take the median of 3 repetitions per config, and **re-take it after every step-6 change** on the same configs, same
session, interleaved (this box drifts: `benchmarks/mtp-adaptive-methodology.md` and INVARIANTS r369 item 11 both record
it).  A 1-2 % per-token move is the scale that matters — it will not show up in any state arm.

**(b) The state arms still read what the handover says** (sanity: the tree is the step-5 tree):

```sh
cd ~/llama-cpp-rdna-boosts && export OUTDIR=archive/work/state-stage-per-device/logs/step6-2026-11-28
bash archive/work/state-stage-per-device/probe/run-arm.sh base-check "$HOME/llama-scratch/build-rocm/bin" 15500 \
     LLAMA_STATE_TIMING=1 LLAMA_STATE_STAGE_PER_DEVICE=1
```

Expect: shas `05b1745d26b4`/`e87d5320af4b`, KV flush `tight 48 + one-row 589 + strided 0`, **144 `arm=tight`**, 0
`per-row`.  If those do not match, stop and reconcile before touching step 6.

**(c) Is the multi-row population reachable at all?  This decides whether step 6 has a target.**  Two multi-row reads
exist, and neither is exercised by the state gate:

1. **layer-input extraction** — reached by a **DFlash/DFlash2/DSpark speculator** reading target layer inputs on the
   host (`common/speculative.cpp` → `llama_get_embeddings_layer_inp` → `buf_layer_inp`); there is also a *device*
   variant (`buf_layer_inp_dev`, selected by `llama_set_embeddings_layer_inp_dev`), so the host path is the one in scope.
   **A DFlash2 draft GGUF is on this box**: `/llm/models/Qwen3.6/35B-A3B/Qwen3.6-35B-A3B-DFlash2-Q8_0.gguf`
   (spec-type spellings: `draft-dflash`, `draft-dflash2`, `draft-dspark`, see `common/speculative.cpp`).  Run the 35B
   with `-md ... -spec-type draft-dflash2` and `LLAMA_STATE_TIMING=1`, then count `d2h:` lines that are **not** from a
   save/restore: those are the layer-input reads, and their `x <rows>` field is the arm's row count.
2. **batch embeddings** (`n_outputs > 1`): `llama-bench -p 512 -n 0 -embd 1` (verified flag on this build), or a
   server request with `"embeddings": true` over a multi-token batch.

If **neither** can be driven on this box, step 6's population is empty and the honest outcome is §4's option (c): record
the decision (the last foreign-owned destination is the once-per-step logits read at one row, which is legal and free)
and spend the step on the census + the doc debt instead of adding a splice for nothing.

**(d) What the baseline must therefore contain**, one screen: decode t/s per config (×3 reps, median), the state arm's
shas + class counts, whether each multi-row path is reachable (and on which command), and — if reachable — the row
count and `d2h:` arm the layer-input/embeddings read currently takes.  That last number is step 6's "before".

## 2. What is done, and the numbers that matter

| step | what | result |
|---|---|---|
| 0 | the census (`state stage:` / `d2h: arm=`), no behaviour change | the 313 ms enqueue is entirely the per-row loop; corrected 3 wrong claims (see INVARIANTS 261128.013) |
| 1 | `ggml_backend_buffer_get_tensor_split_plan()` — one piece per row-block COPY, `mirrored` flag; oracle `tests/test-backend-meta-plan.cpp` (CPU-only, 24/24) | additive; gate census identical |
| 2 | one grow-only pinned region per device, sized from the plan (`Σ needs == the flush`) | additive; ~2x pinned while both sets existed |
| 3 | the tight read + host splice (save side) | enqueue **312 → 1.8 ms**, save **428 → 76 ms**, 144 `arm=tight`, 0 `per-row`; gate **0.45x** |
| 4 | the restore mirror + the single region leaves the pinned set | gate **0.38x**, `KV_WINDOW` 0.43x, "A again" 1094 → 673 ms; **found the `mirrored` write fan-out bug** |
| 5 | the per-class reach proof (`tight` / `one-row` / `strided` + guards) | counts match the backend's arms exactly (48→144, 40→440); `strided` 0 everywhere |

Text oracle, every step: restored text **byte-identical to the synchronous arm** (`LLAMA_STATE_ASYNC=0`) on every
arm, `5/5` cycles, both gate modes, 1 GPU, 3 GPU.  Anything you add must keep that.

## 3. The machinery you will reuse (all in place)

| thing | where (in the series-applied tree) |
|---|---|
| the plan query | `ggml/include/ggml-backend.h` (`struct ggml_backend_split_piece`, `ggml_backend_buffer_get_tensor_split_plan`); impl `ggml/src/ggml-backend-meta.cpp` (`ggml_backend_meta_split_plan`); default (one whole-window piece) in `ggml-backend.cpp` |
| the reader of one device's slice | `ggml_backend_meta_split_reader(meta_backend, tensor, j, &backend, &simple_tensor)` |
| the per-device stage | `src/llama-context.h` (`state_stage_window`, `state_stage_slice`, `state_stage_dev_*`), `src/llama-context.cpp:6263` (`state_stage_dev`), `:6290` (`state_stage_dev_begin` — plan walk → slices + needs + allocation + census) |
| the pattern to copy | `src/llama-context.cpp:5091` (save `flush_async_dev`) and `:5465` (restore `flush_async_dev`) |

The two `flush_async_dev` bodies are the template for step 6: resolve the plan, issue one copy per piece onto the owning
device, splice on the host, and let a `false` return fall through to the untouched original path.

## 4. Step 6 — the output and layer-input destinations

### What it is, measured (do not re-derive)

* `output_host_buft()` (`:4282`) is still **one** buft: the output device's, else simple device 0's, and
  `LLAMA_OUTPUT_PINNED=0` reverts it to the CPU type.  It is used by `buf_output` (`:4143` block: logits + embd +
  embd_nextn + backend-sampler arrays in ONE pinned buffer) and `buf_layer_inp` (`layer_inp_host_reserve`, `:4236`).
* The reads: logits `:3351` (and the mtmd path `:3830`), embd `:3367`/`:3385`/`:3400` (mtmd `:3850`..), layer inputs
  `:4337` — all `ggml_backend_tensor_get_async(...)` into that buffer, through the meta backend when the output is split.
* **r364 is already safe**: there is **no 2-D D2H left in the CUDA backend** — every remaining `cudaMemcpy2DAsync`
  (`ggml-cuda.cu:2670`, `:8698`, `:8706`) is `HostToDevice`.  So **step 6 fixes no abort**; it retires the last
  "destination another device owns" in the delivery, so r364's rule becomes a property of the destinations instead of a
  guard inside `ggml_cuda_rows_to_host` (that guard stays regardless: a pageable or foreign destination can still arrive).
* The per-row population is therefore **not** the logits read: at `n_outputs == 1` it is ONE 1-D copy per device per
  step (the `n_copies <= 1` fallback), and **no `d2h:` line in any full server run comes from the output path** (verified
  in the step-4/5 logs: 144 and 440 lines, all from the state saves).  The multi-row population is
  **layer-input extraction** (`n_batch` rows × N layers, opt-in `embeddings_layer_inp`) and **batch embeddings**
  (`n_outputs > 1`).

### The constraint that decides the design

**Do not regress the per-token path.**  A per-device set for the logits adds one host splice per step; at
`n_outputs == 1` that is strictly worse than the single 1-D copy there is today (~0.6 MB at a 152k vocab).  So:

1. **Measure first — §1.5 is that measurement**, including whether the multi-row population is reachable at all.  Do
   not start from a design until §1.5(d) is written down: without the "before" numbers there is no acceptance test for
   a per-token path, and without a reachable multi-row arm there is nothing to convert.
2. If the splice costs more than it saves for `n_outputs == 1` (**likely**), the honest outcomes are, in order of
   preference: (a) per-device destinations for the **multi-row** population only (layer-inp / batch embeddings) and leave
   the single-row logits read as it is, documenting why; (b) per-device everywhere with the splice, only if the measured
   cost is below noise; (c) no code change, with §3.7 reduced to a recorded decision that the last foreign-owned
   destination is *logits at 1 row*, which is legal and free.  **Any of the three is a valid step 6; silently shipping a
   per-token regression is not.**

### Arms it owes

* `LLAMA_OUTPUT_PINNED=0` as the A/B (it is the existing kill switch, so no new variable).
* A **multi-row** `-sm tensor` arm: layer-input extraction (`--embeddings-layer-inp`-style config, `n_batch > 1`) or
  batch embeddings (`n_outputs > 1`) — i.e. a shape where the read is actually multi-row.  The state arms do not reach
  this code at all, so **the existing gate is not an oracle for step 6**; add a text/KLD arm that does.
* `scripts/gate-prefill-logits.sh` (an embeddings path can move logits), `scripts/check-gpu-faults.sh`, and the standing
  set (`validate-set.sh` is only needed when the delivery changes, not for campaign code).
* The census: extend it to the output/layer-input path the same way (`tight`/`one-row`/`strided` counts), so a future
  reader can see the reach without grepping `d2h:` lines.

## 5. Step 7 — flip, delete, and clean up

1. **Flip the default**: `LLAMA_STATE_STAGE_PER_DEVICE` becomes on, and the *old* single-region path becomes the
   fallback that the switch turns back on (per `AGENTS.md`'s default-on policy: a beneficial, gated feature ships on,
   with a kill switch).  Then, once one release has run it on, **delete the switch** and the single-region path.
2. **One walker**: `ggml_backend_meta_get_tensor_impl` / `set_tensor_impl` should consume `ggml_backend_meta_split_plan`
   instead of walking the geometry a second time.  The step-4 `mirrored` bug is the argument: a second walker (and a
   consumer that re-derived the direction semantics) is how a symmetric-looking plan became a torn state.
3. **Decide the fate of `ggml_cuda_rows_to_host`'s arms** — with the destination rule in place the `per-row` arm still
   serves a pageable/foreign destination and the `sync` (= `staged`, device-gather) arm still serves the synchronous
   buffered reads.  **Do not delete either without a census that says nothing reaches it** (README §3.6).
4. **Promotion ladder** (a **block decision — ask the maintainer first**, `AGENTS.md`): `scripts/gate-state-pipe.sh`
   (both modes) as the owning gate, `gate-ckpt-reuse.sh`, `tests/test-llama-context` (1 and 2 GPU `-sm tensor`,
   compare the PASS/FAIL *sets*: `rf` + `rollback` OOM on this box), `gate-meta-seg-drain.sh`,
   `gate-prefill-logits.sh`, same-seed coherence, a 3-device arm, `check-shlib-symbols.sh` (the iface member),
   `check-windows-*`, `check-rung-file-sets.py` if the blocks move.
5. **Doc debts owed at promotion** (deliberately NOT paid in the campaign, because they describe delivery behaviour):
   `DIAGNOSTIC.md`'s `LLAMA_STATE_TIMING` row (the `state stage:` / `d2h:` lines), an `ENVIRONMENT.md` row if the
   switch ships as an opt-out, `patches/README.md` block 12 note, **`CONTRIBUTORS.md` + a `Co-authored-by` trailer if
   any of PR #375 ships** (the fallback in README §7 — its author is `bsp2020 <bsp2020@gmail.com>`), and the removal or
   documentation of **`LLAMA_STATE_DEV_CHECK`** (a temporary read-back self-check, off by default, used to localise the
   step-4 bug).

## 6. Traps that already bit (one line each — the detail is in INVARIANTS r379-wip)

1. **A `MIRRORED` piece is read from one device and WRITTEN to all** — the plan carries a `mirrored` flag for exactly
   this, and the unit test asserts it.  Writing one copy tears the restored text on a hybrid model.
2. **`gate-state-pipe.sh` cannot see that class**: its 35B shape has no mirrored and no single-run windows.  A state-path
   change needs the Flash-Next sha arm too.
3. **A guard that fires on a correct build is worse than none** (the `dst_pitch` mistake): the region pitch is `size` by
   construction; `sl.dst_pitch` is the *caller's*.
4. **The per-row class only exists below `LLAMA_STATE_ASYNC_MAX_MIB`**; above the cap the synchronous path already takes
   the fast `staged` arm (567 MiB in 85 ms), and a batched read must not synchronize.
5. **On 3 devices the synchronous save is faster than the batched one** (59.8-62.4 vs 83.4 ms) because it pays no host
   splice — a *policy* question (prefer `staged` at 3+), not this campaign's.
6. **The KV windows are a 2-device split even in a 3-GPU run** (`2x24` on both), which is why `tight` is 48 on both.
7. `LLAMA_STATE_TIMING=1` must be **exported for the gate** or its logs carry no census; text/hash arms take **no** `-lv`;
   pin `HIP_VISIBLE_DEVICES` (`0,2` x8 pair, `0,1,2` three); never compare `wall` across processes.

## 7. Open decisions only the maintainer can take

1. **Step 6's shape**: per-device everywhere, multi-row only, or no code change with the decision recorded (see §4).
2. **A gate arm on a hybrid model** (Flash-Next) for `gate-state-pipe.sh`, so the mirrored class is covered by the gate
   and not only by the probe's sha arm.
3. **A 3+ device policy** (batched vs synchronous/staged), given trap 5.
4. **The block structure** of any promotion (block 12? 12+14? a new block? — `AGENTS.md`: ALWAYS ask).

## 8. The command ladder

```sh
cd ~/llama-cpp-rdna-boosts
# rebuild after editing ~/llama-scratch (never a new source path: ccache keys on it)
cd ~/llama-scratch && cmake --build build-rocm --target llama-server llama-cli -j 32

# the state arms (a hybrid model: catches MIRRORED, which the gate cannot)
cd ~/llama-cpp-rdna-boosts && export OUTDIR=archive/work/state-stage-per-device/logs/stepN-2026-11-28
bash archive/work/state-stage-per-device/probe/run-arm.sh tag "$HOME/llama-scratch/build-rocm/bin" 15500 \
     LLAMA_STATE_TIMING=1 LLAMA_STATE_STAGE_PER_DEVICE=1        # DEVS=0,1,2 for the 3-device arm
bash archive/work/state-stage-per-device/probe/run-arm2.sh tag35 "$HOME/llama-scratch/build-rocm/bin" prompts/prose-rdna-boosts.txt prompts/code-python.txt

# the owning gate, BOTH modes, census on
LLAMA_STATE_STAGE_PER_DEVICE=1 LLAMA_STATE_TIMING=1 LLAMA_SERVER="$HOME/llama-scratch/build-rocm/bin/llama-server" \
  KEEPOUT=archive/work/state-stage-per-device/logs/stepN-2026-11-28/gate-on ./scripts/gate-state-pipe.sh
KV_WINDOW=4096 ... ./scripts/gate-state-pipe.sh                  # same, windowed
LLAMA_STATE_TIMING=1 ... ./scripts/gate-state-pipe.sh            # switch OFF = the fallback control

# the plan oracle (CPU-only, no GPU, no model)
cd ~/llama-scratch && cmake --build build-rocm --target test-backend-meta-plan && ./build-rocm/bin/test-backend-meta-plan

# faults, every arm
cd ~/llama-cpp-rdna-boosts && ./scripts/check-gpu-faults.sh --since "2 hours ago" --log <each arm log>
```

**Exporting each step's patch** (delta on the previous step, verified the same way every step was):

```sh
# build the 0..N-1 tree in a temp dir, then diff the live tree against it per file
mkdir -p /tmp/prev && (cd ~/llama-scratch && git archive HEAD | tar -x -C /tmp/prev)
cd /tmp/prev && for p in 0000-census 0001-split-plan ...; do git apply ~/llama-cpp-rdna-boosts/archive/work/state-stage-per-device/steps/$p.patch; done
# then: for each file, emit "diff --git a/f b/f" + `diff -u /tmp/prev/f ~/llama-scratch/f | sed 1,2s|...|`
```

and always finish with the series check: apply `0000..000N` **in order** to a pristine `git archive` of the tip and
require the resulting tree to equal the live one.  That is how 0000..0005 were each verified.

## 9. Definition of done (campaign → promotion decision)

* `gate-state-pipe.sh` PASS in both modes with text byte-identical to the synchronous arm; the Flash-Next and 3-device
  arms byte-identical to their own synchronous controls; `check-gpu-faults.sh` clean.
* The census reads `tight > 0`, `per-row == 0`, `strided == 0` on every validated shape, with the counts matching the
  backend's arms (step 5's arithmetic).
* `tests/test-backend-meta-plan` 24/24 (including the `mirrored` flag) and `tests/test-llama-context` PASS/FAIL set
  unchanged.
* Every doc debt in §5.5 paid **or** explicitly deferred with a `TODO` handle.
* The block decision taken by the maintainer, and — if it is a promotion — `release.json`, `patches/` and the gates
  regenerated through the normal flow (`scripts/make-patches.sh`, `make-release.sh`, `validate-set.sh`).
