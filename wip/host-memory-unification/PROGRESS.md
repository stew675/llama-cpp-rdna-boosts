# `host-memory-unification` — dated progress record

The campaign's scope, rung order and hazards are in [`README.md`](README.md).  This file is the dated record
(newest first) of what was actually built and measured.  Nothing here is in `patches/`; every arm is a wip arm on
its own fork branch (see *Branches* below).

Revision track: `-wip`, its own (`AGENTS.md` → *Revisions*).  A delivery revision is only taken when this lands in
`patches/`, which is a block decision and is asked, never assumed.

## 261205.007 (r434-wip) — the ring matrix at equal n: the submit mode is the axis under a buffered read and **the ring itself** is the axis under `dio`; **no-ring + blocking is 25/25** — which flips the campaign's deliverable from "promote the owned ring" to "drop the ring" (README §0a, the corrected direction)

The maintainer's framing for the campaign was two goals, and **neither is "find the cause"**: (1) remove the load
mode's impact on the settled decode rate, (2) do it by putting every H2D/D2H buffer on one known-good pinned type, so
the mitigation does not depend on why the coupling exists.  Under that framing the deciding question was never the
mechanism — it was **which shape has no dip**, at n that can answer it.  This entry is that answer, and the campaign
README has been re-read and recast against it (§0/§0a/§3/§5/§7; the mechanism is now documentation, not a work item).

### The matrix (one arm per process, dense 27B, 63 015 tokens, `--kv-window 8192`, `-n 64`, `HIP_VISIBLE_DEVICES=0`,
greedy, no `-lv`; **`sha=b9fb42a81e6f` in every run of every arm below**)

| read mode | ring / upload | n | healthy (>= 14.5) | notes |
|---|---|---:|---:|---|
| `dio` | **none** (one blocking whole-tensor upload) | **20** | **20/20** | the baseline |
| `dio` | owned, **blocking** per 4 MiB chunk (`sync`) | **20** | **14/20** | dips 10.8, 12.1, 13.5, 13.7, 13.8, 14.7 |
| `dio` | owned, async (`owned`) | 20 | 15/20 | dips 10.8, 10.8, 11.9, 13.5, 14.4 |
| `dio` | ring built + registered, **freed unused** (`spare`) | 2 | **2/2** | 15.1, 15.1 |
| `dio` | driver's pinned pool, async (`pool`) | 5 | 0/5 | |
| `dio` | pageable ring, async | 4 | 0/4 | |
| `none` | owned, **blocking** per chunk (`sync`) | **19** | **19/19** | every one 15.1 |
| `none` | owned / syncstream / pool / pageable (any **async**) | 15 | **0/15** | 10.8-10.9 |
| `none` | **none** (owned staging, blocking whole tensor) | 3 | 3/3 | |
| `none` | ring built and freed unused (`spare`) | 1 | 1/1 | |
| `mmap` | (mapped, no ring) | 2 | 2/2 | |

### What it says

1. **The two axes are per-read-mode, and that is the whole design constraint.**  Under a **buffered** read the
   variable is the **submit call** (`sync` 19/19 against any async 0/15 — deterministic).  Under **`dio`** the submit
   call is irrelevant (`sync` 14/20 against `owned` 15/20, **Fisher p = 1.0**) and the variable is **the ring**:
   `off` is 20/20 (p = 0.02 against `sync`), and `spare` proves it is not the ring's *construction* or *registration*
   (2/2 clean) but **uploading through it in chunks**.
2. **The only shape with no dip in either mode is no ring at all**: owned pages + one blocking whole-tensor upload —
   **25/25 starts** across `dio` (20), `none` (3) and `mmap` (2).  That is the decoupled shape, and it is *measured*
   rather than explained.
3. **So the deliverable is a removal, not an enablement.**  The campaign's promotion target (the owned **async** ring
   for windowed `dio`) has lost its basis: async and blocking rings cannot be told apart, and both carry a ~30 %
   per-start chance of a 4.6-28.5 % decode dip against a 20/20 baseline.  `README.md` §7 now carries a **recommendation
   to withdraw that target** and to replace it with U0 (one owned arena, blocking whole-buffer submission, no ring) —
   flagged as the maintainer's decision, not taken here.
4. **The price is stated, not hidden.**  At `-lm dio` the ring saved ~1.0 s of load (owned 4.70 s against no-ring
   5.71 s on the `-lv 4` clock, 261205.002).  Decoupling therefore costs ~1.0 s of a ~5 s load until the dip is
   either named or shown not to exist in the ring path — and that is the honest trade the target must quote.
5. **The campaign's original premise is refined rather than dropped.**  "Unify on the shape that is guaranteed pinned"
   is right in direction and needs two corrections: `hipHostMalloc` **is** pinned and is the worst shape measured
   (0/5), so the type is specifically *owned + `mlock` + registered + page-aligned*; and the unified shape must also
   carry a **submission rule** (blocking, whole-buffer), because the allocation alone does not decouple.

### Owed

1. The **invariance gate** as a runnable check (README §5 item 2): one fixed decode shape across `mmap`/`none`/
   `buffered`/`dio`/`mlock` at n>=6, same class in every mode, plus the resident control.  Most arms exist; it wants
   assembling into a script with the class-count predicate.
2. **U0's own implementation** (one arena + the loader rule + the census), which is the next real work and is a
   `patches/` decision (a block-`0012` amendment), so it is asked before it is cut.
3. The dip's *state* stays unnamed (12 mechanisms excluded) and is now explicitly **optional**: it is documentation.

Record: this entry; logs `logs/27b-dio-sync-s{1..20}`, `logs/27b-none-sync-n{6..20}` (+ the earlier `27b-none-sync*`),
`logs/27b-dio-spare-p{1,2}`; README §0/§0a/§3/§5/§7 recast.  Nothing in `patches/`, `release.json` or a tag; nothing
pushed.

## 261205.006 (r434-wip) — four more mechanisms ruled out by cheap probes (`GPU_MAX_HW_QUEUES=1`, `GGML_CUDA_ASYNC_INPUT=0`, `HIP_FORCE_DEV_KERNARG=1`, and `rocprofv3 --pmc` as an instrument), and **gfx1100 is neutral too** (6.0 x 3 both arms)

Continuing the mechanism hunt with the instruments that were left, and the last unmeasured box.

### `rocprofv3 --pmc` is NOT the instrument on this toolchain (recorded so nobody re-tries it first)

It works *mechanically*: gfx1201 collects `GRBM_COUNT` and `SQ_WAVES` (the iGPU gfx1036 is refused with "agent HW
architecture is not supported", which is expected), 127 313 dispatches land in the SQLite store, and 4 201 329 counter
rows join to them per dispatch through `rocpd_pmc_event.event_id ⇄ rocpd_kernel_dispatch.event_id` (that part is
usable and is how the next session should query it if the tool is ever retried).  **What it cannot do is answer this
question**: the collection perturbs the run so hard that the decode band is not there — the counter run's kernel mix
is prefill-shaped (`mul_mat_q` 11 842, `quantize_mmq_q8_1` 12 033 + 11 970, `rms_norm_f32` 8 001) with **zero**
`mul_mat_vec_q_ksplit` or `quantize_q8_1` dispatches, and the arm reads **3.5 t/s** against 10.8 un-profiled.  So a
per-dispatch counter cannot be compared with the trace's decode window: the counter pass is a different execution.
The plausible reason is the replay the tool performs per dispatch (each dispatch re-run for the counter group), which
removes exactly the inter-dispatch/inter-queue structure the episode lives in.  Artifacts (68 MB `.dat` + 312 MB DB)
were summarised and pruned; nothing is retained.

### Three more hypotheses ruled out (one run each — the buffered pair is deterministic: `pool` 0/9 healthy, `sync` 5/5)

| probe on `-lm none` + `pool` (the penalised class, 10.8) | rate | verdict |
|---|---:|---|
| `GPU_MAX_HW_QUEUES=1` | 10.0 | **not HW-queue interleaving / time-slicing** — one hardware queue not only fails to restore the rate, it is slightly worse |
| `GGML_CUDA_ASYNC_INPUT=0` | 10.8 | the delivery's async-input stream/queue is not the carrier (re-confirmed on r434; it was measured once before) |
| `HIP_FORCE_DEV_KERNARG=1` | 10.8 | **not kernarg fetches** over the host-mapped command path |

With 261205.004's `HSA_ENABLE_INTERRUPT=0` (10.9), `HSA_ENABLE_SDMA=0` (10.0) and `HSA_ENABLE_SDMA_HDP_FLUSH=0` (10.8)
that is **six** environment-level mechanisms excluded, plus the driver-level six from 261205.002 (ioctls, copies,
clocks, extents, page tables, KFD).  What remains is a resource this box's toolchain cannot expose per dispatch —
which is now the honest state of the question, and worth recording as such rather than as "a wait".

### gfx1100 (`fingon`) — neutral, and on a different quant

That box has no `UD-Q4_K_XL` shard, so its pair runs on **`Qwen3.8-27B-UD-Q4_K_M`** (16.5 GB, the file it has); the
arms are therefore comparable *within* the box, not to the R9700's 15.1 class.  Chain: canonical r434 `79a21bc99` +
`arms/0001-own-ring.patch` on branch **`hmu/u1-fingon`**, built into `build-hmu` (7 min), `HIP_VISIBLE_DEVICES=0`,
`-c 131072 --kv-window 8192 -n 64`, one arm per process, **one text in all six runs (`sha=26efddc6673e`, 299 chars)**:

| arm | n | runs (t/s) |
|---|---:|---|
| `dio` + no ring | 3 | 6.0, 6.0, 6.0 |
| `dio` + owned ring | 3 | 6.0, 6.0, 6.0 |

The ring is **neutral on gfx1100 in 3+3 starts** — no dip and no win, i.e. the R9700's 5/20 dip has not reproduced on
the third arch (n=3 is a pilot, and the absolute 6.0 is a *quant + link* number: the file is a non-XL Q4_K_M on a
24 GiB card, so it is **not** a hardware comparison with 15.1 and must not be quoted as one).

### Owed

1. **The episode stays unnamed**, and the instrument list is now: PMC (excluded above), a wave-level instruction
trace, or a code bisect of the six kernels.  The env-var space is exhausted.
2. `dio`+owned to n>=20 on gfx1100 and on x16, to say whether the dip is R9700-specific (the dev box's own link).
3. The x16 pair to n>=6 (`radix` was building another session's `scratch-tree.sh` arm, so it was left alone).

Record: this entry; logs `logs/probe2-{GPU_MAX_HW_QUEUES-1,GGML_CUDA_ASYNC_INPUT-0,HIP_FORCE_DEV_KERNARG-1}`,
`logs/gfx1100-{off,owned}{,2,3}` (copied back from fingon; its chain is `hmu/u1-fingon` at `c920b87f3`, `rdna-boosts`
untouched, nothing pushed).

## 261205.005 (r434-wip) — at n=20 the pair SEPARATES: the owned ring dips in 5/20 starts (Fisher p = 0.047) while the no-ring baseline dipped in 0/20 — and the APU answers in both read modes (there is no staging class there at all)

Two arms taken to the campaign's six-run floor and beyond, plus the owed `halo` anchors.

### The `dio` pair at equal n — the ring's dip is real

Same recipe as 261205.004 §1 (dense 27B, `prose12.txt` 63 015 tokens, `--kv-window 8192`, `-n 64`, `-ub/-b 1024`,
`HIP_VISIBLE_DEVICES=0`, greedy, no `-lv`, one arm per process, nothing else running; text `sha=b9fb42a81e6f` in
**every** run of both arms):

| arm | n | runs (t/s) | healthy (>= 14.5) | dips |
|---|---:|---|---:|---|
| `-lm dio`, **no ring** (`off`) | **20** | 15.1 x 20 | **20/20** | **none** |
| `-lm dio`, owned ring (U1) | **20** | 15.1 x 15, 14.4, 13.5, 11.9, 10.8, 10.8 | **15/20** | **5/20 (25 %, 95 % CI 11-47 %)** |

* **The baseline never enters the dip class in 20 starts** (0/20 at or below 13.5); the ring does so five times.
  At the pre-declared `>= 14.5` cut (261205.002's own rule, declared before this arm existed) that is **Fisher
  p = 0.047**.  Counting the 14.4 as healthy — it is a near-miss, 4.6 % down — gives 16/20 against 20/20,
  **p = 0.106**.  So the separation sits on the conventional bar rather than far past it, and the load-bearing part
  is the *shape* of the dips, not the count: **two of the five are 10.8, the buffered arm's fully-penalised class
  (−28.5 %)**, which the baseline never produced once.
* **This retires the promotion target's "same decode, 1 s cheaper load" reading** and replaces it with a measured
  trade: **~1 in 4 starts loses 4.6-28.5 % of decode**, in exchange for the ~1.0 s load win (261205.002 §U2).  It is
  not a rollback of U1 — the ring still reads 15.1 in 15/20 and the shape axis under `dio` is untouched — but the
  target can no longer be quoted as free, and a promotion would have to ship it with that number or not at all.
* **The dip values are the buffered arm's classes.**  10.8 x 2, 11.9, 13.5, 14.4 — the same spread
  `-lm none` produces between its two classes (`pool` 10.8, `owned` 10.8, pageable 12.4/13.1).  That is the strongest
  hint yet that the ring's intermittent dip and the async-submit penalty of 261205.002 are **one mechanism with a
  probabilistic trigger** rather than two: the same ~65 us dispatch episode, entered sometimes instead of always.
  Naming the episode (261205.004 §3, owed) is therefore also what would explain — and maybe remove — the dip.
* The x16 pilot is unchanged and still too small to speak to this: `radix` owned 24.6 x 3 against no-ring 24.7 x 3.

### `halo` (gfx1151, Strix Halo APU) — restored to service, and the answer is inert in BOTH read modes

The owed `none` anchors, same shape as the rest of the campaign (`-n 64`, `--kv-window 8192`,
`HIP_VISIBLE_DEVICES=0`, one arm per process), fresh box, nothing else running, **text `sha=5148c69c094d` (282 chars)
in all six runs**:

| `-lm none` arm | n | runs (t/s) |
|---|---:|---|
| `off` — no ring | 2 | 10.5, 10.5 |
| `pool` — driver pool / async (the `-lm none` default shape) | 2 | 10.5, 10.5 |
| `sync` — owned pages / blocking (the dev box's 15.1 arm) | 2 | 10.5, 10.5 |

with 261205.002's `dio` trio on the same box remembered beside it: `owned` 10.4, `bounced` 10.4, `off` 10.4.

**So on this APU there is no loader-shape effect in either direction and under either read mode** — 10.4-10.5 t/s
for every shape, one text — which is the answer §6's APU hazard predicts (no PCIe link, no separate VRAM: nothing
for a host-memory shape to change, and no staged copy stream to stall in).  Both triggers the campaign has named
(**the async submit** under a buffered read, **the allocation** under `dio`) are therefore **dGPU-link phenomena**,
not loader properties, and no part of the delivery may be gated on an APU.  Owed-halo item closed; the logs are now
in this repo (`logs/halo-none-*`).

### What this changes and what is owed

1. **The promotion target's wording, again and now for the last time:** "windowed `-lm dio` only, ~1 s cheaper
   load, and a ~25 % chance of a 4.6-28.5 % decode dip per start".  Nothing is cut (the maintainer's decision
   stands, and the investigations are not concluded); but a promotion that quotes only the load win would be wrong.
2. **Naming the episode is now the top item, not the third one** — it is the only thing that can say whether the
   dip is removable (if it is the same wait, fixing the wait removes both) or is intrinsic to the owned-ring shape.
3. The `fingon` (gfx1100) arm is the last box, and it wants the ring arm specifically (does a different arch dip?).

Record: this entry; `logs/27b-dio-off-c{9..18}` (the 10 added baseline runs, all 15.1), `logs/27b-dio-owned-e{5..16}`
(the 12 added ring runs), `logs/halo-none-{off,pool,sync}-r{1,2}` (copied back from halo; the box is on the canonical
r434 tree `79a21bc99` + the U1 patch, tree `c87c4b5d`, i.e. the same tree as this box's wip build).

## 261205.004 (r434-wip) — the `dio`+off baseline never dips (10/10), the qwen4 **PLE host gather is NOT a rate floor** (moving the table onto a card costs 3.1 %), the ~65 us stall is a **dispatch EPISODE** (a ~77 us hole *and* a ~65 us duration) which needs the staged window — and the x16 box reads 24.7 t/s where x8 reads 15.1

Three jobs: the baseline distribution the promotion target's wording depends on, issue #434's PLE discriminator, and one level deeper on the quantised wait.  Plus the first x16 point the campaign has.

### 1. The `dio`+off baseline never dips (and that does **not** clear the ring)

> **Both arms taken to n=20 in 261205.005:** the baseline is **20/20** and the ring **15/20** (five dips, two of
them the buffered 10.8 class), i.e. **Fisher p = 0.047** at the pre-declared `>= 14.5` cut — so the dip *is*
separated from the baseline at equal n, and the ring is not decode-neutral.  The 10-against-8 reading below is the
same data before the extra runs; read it as the path, not as the answer.

Same recipe as every other rate arm (dense 27B `Qwen3.8-27B-UD-Q4_K_XL`, `prose12.txt` 63 015 tokens,
`--kv-window 8192`, `-n 64`, `-ub/-b 1024`, `HIP_VISIBLE_DEVICES=0`, greedy, no `-lv`), one arm per process,
nothing else running:

| arm | n | runs (t/s) | healthy (>= 14.5) |
|---|---:|---|---:|
| `-lm dio`, **no ring** (`off`) | **10** | 15.1 x 10 | **10/10** |
| `-lm dio`, owned ring (U1) | 8 | 15.1 x 6, 13.5, 10.8 | 6/8 |

**So the intermittency is NOT the tree's.**  The baseline was the one arm that could have taken the dip away from
the ring, and it does not take it: ten starts, ten times 15.1, `sha=b9fb42a81e6f` every run.  But it does not
*attribute* the dip either: 2/8 against 0/10 is Fisher p ~ 0.18, i.e. no separation at that n, so the honest wording
for the promotion target is **"the owned ring's decode is unchecked below n~20, and its 2/8 dip is unattributed"** —
not "no decode risk" (261205.001 item 6's phrase, which this retires) and not "the ring costs the rate" either.
What it does rule out is the other reading: the dip does not come from ambient noise in the tree, so a future arm
that quotes `dio`+owned needs its own n.

The dip's *value* is the campaign's own two-class signature (10.8 = the buffered penalty, 13.5 the middle), which
is why it is worth one more arm rather than a footnote: if the owned ring intermittently lands in the same class as
an async submit, the intermittency and the ~65 us stall are one phenomenon with a probabilistic trigger.

### 2. The PLE discriminator: on this box the host table is the FAST path

Issue #434's residual is +4.0 % at a real `-ncmoe 0`, and the campaign's candidate was that a qwen4 model still pays
a per-token **PLE / Engram host read** (`per_layer_token_embd`, 20.27 GiB over 160 003 584 rows in
`Qwen4-35B-A3B-Q8_0-00002-of-00002.gguf`).  A/B on that model (3 x R9700, `gfx1201`, `-sm layer -ts 0.2,0.4,0.4`,
`-ncmoe 0` pinned and the launched argv echoed per arm, `-c 16384`, `-ub/-b 2048`,
`prompts/prose-rdna-boosts.txt` (5246 tokens), `-n 64`, `-lm mmap`, `-ctk/-ctv q8_0`, greedy, no `-lv`,
`ROCBLAS_USE_HIPBLASLT=0`, `MOE_EXPERT_HEATMAP=load`, `HIP_VISIBLE_DEVICES=0,1,2`):

| arm | PLE table's buffer | gather path | n | runs (t/s) | text |
|---|---|---|---:|---|---|
| `host` (default) | `CPU_Mapped`, **on demand from the mapping** | CPU gather into the emb host tensor (`direct=1`) | 6 | 53.3, 54.7, 54.5, 54.9, 54.8, 53.3 | `sha=602b1d4798ef` |
| `hostram` (`-lzm off`) | host RAM, resident | same CPU gather | 3 | 54.7, 54.9, 54.8 | same |
| `dev` (`-lzm off -ot per_layer_token_embd.weight=ROCm0`) | **`ROCm0`** 20 752 MiB | graph `get_rows` on the GPU | 6 | 52.9, 53.0, 53.2, 52.9, 52.7, 52.7 | same |

Every host run is above every device run (host min 53.3 > device max 53.2): **moving the PLE table onto a card
costs 1.7 t/s (3.1 %)**.  So the PLE host read is *not* a per-token floor on this box — the per-row gather plus its
~16 KiB H2D is cheap enough that the GPU-side `get_rows` (a scattered read of 136-byte rows out of a 20 GiB VRAM
table, plus its own node) is the more expensive path.  `-lzm off` alone (54.8 against 54.6) shows the on-demand
mapping costs nothing either: the table's pages are resident page cache either way.

**The three arm distinctions that make this readable (and one correction to §8).**

* **`-ot per_layer_token_embd.weight=ROCm0` ALONE is a VACUOUS arm.**  With `-lm mmap` (the default `auto`) the
tensor is created through the `TENSOR_READ_LAZY` path, which serves it from the model mapping: the log still reads
`per_layer_token_embd.weight (size = 20752 MiB) lazy read enabled`, the buffer is still `CPU_Mapped 20752.42 MiB`,
and the PLE census is **byte-identical** to the host arm (55 276 calls / 29 076 skipped).  `-lm none` does not
change it either.  **`--lazy-mode off` is what moves the table** (`add_resident`, then the override uploads it →
`ROCm0 model buffer size = 20752.42 MiB` as its own buffer), so the A/B owes *two* flags, not the one §8 names.
* **The non-vacuity check is the PLE census, and it is an exact mirror image.**  Host arms: 55 276 `madvise` calls,
29 076 skipped, `ple gather: … direct=1` lines per ubatch.  Device arm: **0 calls, 0 skipped, zero `ple gather`
lines** — the arch picks the gather path from the table's *buffer* (`host_gather` in `build_inp_ple`), so a census
of 0 is what "the table really sits on the device" looks like.  A `-ot` arm without that check reads a confident
nothing (it did, here, for the first three probes).
* **The numeric answer survives the same box's own control**: `qwen3.6-35B-A3B` (`qwen35moe`) has **no**
`per_layer_token_embd` tensor, and on it `-lzm off` is inert (66.2 / 66.3 default against 66.2 / 66.1, text
`sha=e9db5cb8db0b`), so the flag itself moves nothing — the 3.1 % is the placement.
* **Text is identical in all 15 PLE runs** (`sha=602b1d4798ef`), so the placement changes no answer.

**What this does and does not say about issue #434.**  It says the +4.0 % floor at `-ncmoe 0` **cannot be the PLE
host read on Linux/ROCm 10.2 on this hardware** — the direction is the opposite one.  It does not say his +4.0 % is
not the PLE: his platform prices a small host handoff at 40-70 us where this box prices it at ~1 us
(`INVARIANTS.md`, issue #434 item 1), i.e. it is the same platform line the campaign already draws, and the
discriminator still has to be run on **his** box (with the argv echoed and the census taken).  The plain-MoE half of
the control is structural here (a `qwen35moe` file has no such tensor at all) and remains owed as an A/B on his.

### 3. The quantised wait is a DISPATCH EPISODE, not a kernel property, and it needs the staged window

Re-read the archived pair (the CSVs from 261205.002 were still in `~/.cache/rdna-boosts/hmu-traces`, so nothing was
re-run; they are pruned after summarising below, and `arms/trace-arm.sh` regenerates them) with the archived
instruments plus one new one.

**A new instrument: `arms/stalldist.py`** — per kernel family over the decode window: the duration quantiles *and*
the hole **before** the dispatch, plus the fraction of dispatches with a copy in flight.  It separates "the kernel's
waves wait" from "the stream is not fed", which the aggregate median in `compare-decode.py` cannot.

| kernel | `pool` dur p10/p50/p90 us | `pool` hole-before p50/p90 us | `sync` dur p10/p50/p90 us | `sync` hole-before p50/p90 us |
|---|---|---|---|---|
| `quantize_q8_1<float> gx=17408` | 1.7 / **64.0** / 66.5 | **74.3** / 78.5 | 1.6 / 1.7 / 1.9 | 11.3 / 11.4 |
| `gdn_conv_direct_kernel<true,128,true>` | 2.7 / **65.6** / 66.4 | **77.0** / 77.9 | 8.8 / 9.0 / 9.2 | 11.3 / 11.4 |
| `ssm_gate_beta_fused_q8_0<1,1>` | 11.3 / **65.5** / 66.3 | **77.2** / 78.0 | 9.6 / 9.8 / 10.1 | 11.3 / 11.4 |
| `gated_delta_net_cuda<128,…>` | 11.9 / **65.4** / 66.6 | **76.9** / 77.9 | 14.9 / 15.6 / 15.8 | 11.3 / 11.4 |
| `rms_norm_q8_1_f32<1024,false>` | 4.8 / 5.5 / **66.4** | 15.3 / 77.8 | 7.4 / 7.7 / 7.8 | 11.3 / 11.5 |
| `mul_mat_vec_q_ksplit<gx=54624>` | 55.0 / 67.2 / 98.6 | 77.2 / 78.2 | 56.1 / 63.1 / 97.5 | 11.3 / 11.4 |

Four facts, and they are new:

1. **It is bimodal within one run, on the same kernel:** `quantize_q8_1` has a p10 of 1.7 us and a p50 of 64.0 us
   — the *same* instantiation runs at its natural 1.6 us and at ~65 us in the same decode window.  So it is not a
   kernel, a grid shape or a launch config: it is an episode that some dispatches fall into.  (A whole-trace
   median hides this; so does "kernel X is 14x slower".)
2. **The episode is a PAIR:** the stalled dispatch is preceded by a ~**74-78 us hole** and lasts ~**65 us**.  In the
   healthy arm the hole before *every* kernel is a rock-steady **11.3 us** (that is the compute stream's per-
   dispatch launch cost) and durations are natural.  So the penalised arm's ~65 us is not "a slow kernel", it is
   "~65 us of hole + ~65 us of dispatch" — two quantised quantities, and the hole is the larger one.
3. **The GPU is not idle overall, and the decode is copy-bound.**  Kernel-busy per 100 ms bucket is ~62 ms in
   **both** arms (idle ~37 ms), so nothing is bursty.  The staged window streams **2112 copies, 2048 of them
   H2D with a median of 2045 us** (4 203 ms of copy-engine time in a 6 091 ms window; copy ∪ kernel busy = 5 741 ms
   = 94 %).  The
   stalled episodes sit inside that stream, and the archived "hidden fraction" moves because the window lengthens,
   exactly as 261205.002 recorded.
4. **The class needs the staged window — re-confirmed on this tree.**  With the KV resident (no `--kv-window`,
   r434): async pool ring **27.6** and no ring **27.6** t/s, `sha=b9fb42a81e6f`.  So an async submit at load is
   *not* sufficient; the decode's copy stream has to be there.  That is the constraint any named mechanism has to
   satisfy, and it is what makes "the async submit" a trigger rather than a cause.

**Ruled out this session (each one a single run, which is readable because the buffered pair is deterministic —
`pool` 0/9 healthy, `sync` 5/5, nothing in between):**

| probe (on `-lm none` + `pool`, the penalised class) | rate | verdict |
|---|---:|---|
| `HSA_ENABLE_INTERRUPT=0` (poll instead of interrupt) | 10.9 | **not an interrupt/signal-wake latency** |
| `HSA_ENABLE_SDMA=0` (copies as blit kernels, not SDMA) | 10.0 | **not SDMA-engine contention** (it is worse) |
| `HSA_ENABLE_SDMA_HDP_FLUSH=0` | 10.8 | **not the host-data-path flush** |
| `--kv-window` off (KV resident) | 27.6 | **not reproducible without the staged copy stream** |

The wait is therefore not signalled by an interrupt, not an SDMA queue artefact and not an HDP flush, and it needs
the decode-side copy stream.  Naming it needs an instrument this session did not have (PMC/SPI per dispatch, or a
wave-level trace); what is now *excluded* is a fair amount of the search space, and item 7 of the INVARIANTS entry is
corrected to say so instead of "a wait, not work".

### 4. The x16 box: same shape, 64 % more rate, ring neutral

`radix` (gfx1201 on **PCIe 5.0 x16**, one card, otherwise the same ROCm 10.2 line; it was free this time — the
production `llama-server` had gone and the GPU read 0 %), the same r434 chain + `arms/0001-own-ring.patch` built
there (`build-hmu`, 7 min), same model/prompt/window/`-n 64`, `HIP_VISIBLE_DEVICES=0`:

| arm | n | runs (t/s) | text |
|---|---:|---|---|
| `dio` + no ring | 3 | 24.7, 24.7, 24.7 | `sha=b9fb42a81e6f` |
| `dio` + owned ring | 3 | 24.6, 24.6, 24.6 | `sha=b9fb42a81e6f` |

Two points worth quoting: the **absolute rate is +64 %** over this box's 15.1 (24.7 against 15.1 at the same
shape), which is the strongest evidence yet that the staged window's decode is **PCIe-link-bound** — and it is the
same mechanism class that items 3's copy stream is made of.  And the owned ring is **neutral** there (n=3: no dip,
no win — 0.1 t/s is inside the arm's own spread), so the campaign's dip has not reproduced on the link where the
staging is cheap.  n=3 is below the six-run floor, so this is a **pilot**, not a claim; `fingon` (gfx1100) had
another session's `cmake --build` running in `~/llama-scratch` and was not touched, and `halo` (gfx1151) is still off
the network.

### Owed (next session, in order)

1. **Name the wait with an op-level or PMC instrument** (item 3): the episode is a (~77 us hole, ~65 us duration)
   pair that needs the staged copy stream and is not interrupt/SDMA/HDP-signalled.  The next candidates are
   `rocprofv3 --pmc` (`GRBM_COUNT`/`SPI_BUSY` per dispatch — is the GPU doing anything during the 65 us?) and a
   wave-level trace; a `test-backend-ops perf` arm cannot reach it (a fresh process has no load-time state).
2. **`dio`+owned to n>=20** against the 10/10 baseline, because the promotion target's wording turns on whether the
   2/8 dip is the ring's.
3. **The x16 box to n>=6 per arm**, and (if it comes back) the `halo` `none` anchors.
4. **The PLE discriminator on the reporter's box** (`-lzm off -ot per_layer_token_embd.weight=ROCm0` against the
   default, with the argv echoed and `LLAMA_PLE_CENSUS=1` to prove the placement) — the Linux answer above is a
   *refutation on this platform*, not on his.

Record: this entry; rate logs are `logs/27b-dio-off-b{1..8}.{log,samples}`, `logs/qwen4-ple-{host,hostram,dev}-*`,
`logs/qwen4-ple-census-{host,dev}`, `logs/qwen4-ple-probe-dev{2,3}`, `logs/moe35-qwen36-*`,
`logs/probe-HSA_*`, `logs/r434-resident-{pool,none}`; the x16 logs are on `radix` in `~/hmu-x16/` (branch
`wip/host-mem-own-ring` at `a9e00c974`, build dir `build-hmu` — `rdna-boosts` was left on the canonical r434 tip
`79a21bc99`, and nothing was pushed).  New instrument: [`arms/stalldist.py`](arms/stalldist.py).

## 261205.003 (r434-wip) — issue #434's follow-up: a real `-ncmoe 0` gains **+4.0 %** (not +6.5 %), the gain scales with hosted layers, and a qwen4 `-ncmoe 0` arm is **not** a zero-host-traffic arm — the PLE gather is the floor

The reporter retracted his own bisect: his launcher re-sized the expert offload at spawn and overrode `--n-cpu-moe`, so
the arms he reported as `-ncmoe 0` ran at **5** (MTP) and **2** (no MTP).  At a real 0, with the launched argv checked
per arm and one greedy hash across all 17 runs: the two-knob pair gains **+4.0 % warm** (144.0 -> 149.7 t/s, two
all-off passes within 0.6 t/s) and **+3.5 %** without MTP; single knobs are flat (`ZC=1` +0.9 % is the only one above
his noise); and the gain **scales with the hosted layers — +4.0 % / ~+6.5 % / ~+11 % at `-ncmoe` 0 / 2 / 5**.  He
withdraws the MTP-vs-no-MTP inference, so `README.md` §8's "one open question" is now answered in the direction of the
confound §8 itself named, and the commit message's `122 -> 129` is unverified.

**Why zero hosted experts is still not zero host traffic (the campaign's own angle, and it fits better than "a second
mechanism").**  A qwen4 model reads its `per_layer_token_embd` (**PLE** / Engram) table **on demand from host memory**,
and decode steps keep the per-row path — `gate-ple-advise-once.sh`'s default arm exists precisely because a box that
serves that table from VRAM makes the arm vacuous.  So the reporter's `-ncmoe 0` arm still pays a per-token host read
whose gathered rows must reach the device: a **constant floor** under the per-hosted-layer **slope**.  That is the same
mechanism this campaign's §8 wedge is about (the host-memory *shape*, and the D2H read direction that has no policy at
all today — U7), and it makes the residual a *placement* question rather than a new patch: repeat the A/B with
`-ot per_layer_token_embd.weight=ROCm0` (if the +4 % collapses, it is the PLE host read), or run the pair at
`-ncmoe 0` on a plain MoE with no PLE table as the negative control.  Neither arm has been run yet — it is owed, and it
is cheap.

**What this changes here: nothing technical, and one pin.**  The next rung order is unchanged (the `dio`+off baseline
distribution, the quantised ~65 us decode wait, the other boxes, and the PLE discriminator above, which is now the
cheapest open question in the campaign).  The pin: on any hosted-expert shape **pin `-ncmoe` and echo the launched argv
per arm** — a launcher, a router preset or `--fit`'s auto-sizing is a placement variable.  Records corrected in the same
change: `CONTRIBUTORS.md`'s @Radu0120 row (which also still claimed the diff was not staged), `README.md` §8 and §4, the
beta candidate's `README.md`/`BETA-TESTING.md` (they gain the PLE control arm), `INVARIANTS.md`'s issue-#434 entry
(item 6) and `WORKLOG.md` 261205.007.

## 261205.002 (r434-wip) — the pair is a DISTRIBUTION, not a pair: under a buffered read the lever is the ASYNC SUBMISSION (not the slot page's provenance), every driver-level probe is identical, and only the small latency-bound decode kernels move

Two jobs in this pass: name the mechanism on the "cleanest pair this campaign has produced" (`-lm dio` +
`LLAMA_LOAD_RING=owned` 15.1 versus `-lm dio` + `bounced` 12.2), and take the shape numbers to the other boxes.
The first job's **premise failed**: those two arms are not separated by a repeatable 2.9 t/s.  Re-running each
arm N times on the same box gives two overlapping distributions, and the pair the campaign should have quoted is a
different one — `-lm none` + `pool` (10.8, 9/9) against `-lm none` + `sync` (15.1, 5/5), which is deterministic
and differs in ONE thing: whether the loader's uploads are submitted asynchronously.

### The distribution (one arm per process, `/proc` + sysfs sampled, no `-lv` on a rate arm)

Dense 27B `Qwen3.8-27B-UD-Q4_K_XL`, `prose12.txt` (63 015 tokens), `--kv-window 8192`, `-n 64`, `-ub/-b 1024`,
`HIP_VISIBLE_DEVICES=0`, greedy, **text `sha=b9fb42a81e6f` in every arm of this table**.  `n` counts runs; a run is
"healthy" at >= 14.5 t/s (the two classes are 15.1 and 10.8-13.5, never in between).

| `-lm` | ring pages / upload | n | runs (t/s) | healthy |
|---|---|---|---:|---:|
| `dio` | — no ring (blocking, whole tensor) | 2 | 15.1, 15.1 | 2/2 |
| `dio` | owned / blocking per chunk (`sync`) | 1 | 15.1 | 1/1 |
| `dio` | **driver pool / async** | 5 | 10.8, 10.8, 10.8, 10.8, 10.9 | **0/5** |
| `dio` | pageable / async | 4 | 10.8, 10.8, 12.4, 13.1 | **0/4** |
| `dio` | **owned / async (U1)** | 8 | 10.8, 13.5, 15.1, 15.1, 15.1, 15.1, 15.1, 15.1 | 6/8 |
| `dio` | owned / async, CPU-bounced slot (`bounced`) | 7 | 12.2, 12.7, 13.2, 15.1, 15.1, 15.1, 15.1 | 4/7 |
| `none` | — no ring (blocking, whole tensor) | 3 | 15.1, 15.1, 15.1 | 3/3 |
| `none` | owned / **blocking** per chunk (`sync`) | 5 | 15.1 x 5 | **5/5** |
| `none` | owned / async → **waited immediately** (`syncstream`) | 3 | 10.8, 10.8, 10.9 | **0/3** |
| `none` | **owned / async** | 3 | 10.8, 10.8, 10.9 | **0/3** |
| `none` | driver pool / async | 9 | 10.8 x 7, 10.9 x 2 | **0/9** |
| `none` | pageable / async | 3 | 10.8 x 3 | **0/3** |
| `none` | owned / async, CPU-bounced slot | 2 | 10.8, 10.8 | **0/2** |
| `none` | ring built and freed unused (`spare`) | 1 | 15.1 | 1/1 |
| `none` | **default staging (CPU buft) + no ring** (`LLAMA_LOAD_ANON_MLOCK=0`, the pre-r421 path) | 1 | 10.8 | **0/1** |

### What it says (and what it corrects)

1. **The `dio` owned-vs-bounced pair is not a measurement.**  6/8 against 4/7 healthy is not a difference
   (Fisher p ~ 0.6): the archived "15.1 versus 12.2" was one sample from each of two overlapping distributions.
   Quote `n` and the class counts for these arms, or the number is noise.  **`261205.001` item 3 is withdrawn**:
   a userspace memcpy into the slot does not, by itself, cost the rate — see item 3 below for what does.
2. **Under `-lm dio` the SHAPE is still a real axis**, and it is the part of `261205.001` that survives: a ring
   from the driver's pool is **0/5**, a pageable ring **0/4**, and an owned registered ring **6/8** healthy, i.e.
   the driver pool is not merely "worse on average", it is never healthy in this configuration.  So the promotion
   target (an owned ring, windowed `-lm dio` only) keeps its justification, and it gains a better one than "the
   pages win": the shapes the delivery could otherwise use for a ring are the ones that lose.
3. **Under a buffered read the lever is the ASYNCHRONOUS SUBMISSION, not the pages.**
   `sync` (our owned pages, **blocking** `ggml_backend_tensor_set` per chunk) reads **15.1 five times out of five**
   while `owned` (the same pages, `set_tensor_async` + event) reads **10.8 three times out of three**, and
   `syncstream` (same pages, async but waited for immediately) is also **0/3**.  So under `-lm none` the trigger is
   the ring's async submit path itself — its pages, its overlap and its API asynchrony are all excluded as the
   variable — and page provenance is not the separator there.  Under `dio` a buffered-read artefact cannot be the
   explanation either (the reads are O_DIRECT); what separates `dio` shapes is the *allocation* (item 2).
   The pre-r421 default staging (`LLAMA_LOAD_ANON_MLOCK=0`: a pageable CPU-buft staging block, no ring, blocking
   whole-tensor upload) reads 10.8 as well, so "blocking" alone is not the cure — blocking **over locked pages** is.
   So the rule is a pair, not a single variable: *pageable source pages* OR an *async submit* each cost the staged
   decode ~28 %, and neither is the transport's speed (see item 5).
4. **The r434 re-base changes none of it.**  After rebasing the fork tree onto r434 (base `81a22ceb7`, canonical tip
   `79a21bc99`, tree `8e6694368`, blocks `0012`/`0015` amended by issue #435's residency fit check) the key arms
   re-read: `dio`+owned 13.4 / 15.1, `dio`+off 15.1, `none`+pool 10.8, `none`+off 15.1, `none`+sync 15.1, and the
   text is still `sha=b9fb42a81e6f`.  The loader's new residency rule does not touch this path.
5. **The transport is NOT slower in the penalised arm** (this is the copy engine's own answer, and it refutes the
   coherency/DMA-source hypothesis outright).  `rocprofv3 --kernel-trace --memory-copy-trace` on the deterministic
   buffered pair (`none`+pool, 10.5 t/s under the profiler, against `none`+sync, 14.2): **8 262 memory copies in
   both arms**, mean 613 us (pool) against 619 us (sync), median 148 against 156 — the same copies, the same
   durations, load phase and decode phase alike.  What moves is the **compute** side, decode only: kernel busy over
   the decode window 3 823 ms against 2 822 ms, and the *copy engine's* busy time is identical (4 203 against
   4 212 ms), so the archived engine-level "hidden fraction" moves as a **consequence** (54.3 % hidden against
   64.6 %) and must not be read as the cause.

### The mechanism is not in the driver's command stream — every probe is identical

| probe | result |
|---|---|
| `strace -f -tt -e trace=ioctl`, whole run, both arms (`logs/strace-none-{pool,sync}.txt`) | **the request set is identical and so are the per-unit-of-work counts** — `AMDGEM_CS` 575/448/448/446 in both, `ALLOC_MEMORY_OF_GPU` 2185 against 2179, `MAP_MEMORY_TO_GPU` 1154 against 1148.  The only difference is the *number* of `WAIT_EVENTS`/`SET_EVENT` calls, which scales with how many tokens fit in the window (30-32 per token in both).  The load phase (seconds 0-2) is line-for-line the same shape.  **The ioctl diff is empty of any qualitative difference.** |
| KFD per-process (`/sys/kernel/debug/kfd/proc/<pid>/`, `sudo`, sampled during decode) | still only `pasid_*` queue ids — no `stats`, no faults, no `evicted_ms` on this kernel.  Reproduces §S3.8; there is no KFD-side evidence to read here. |
| the kernel journal (`dmesg`) over a penalised run | **no GPU page fault, no retry, no new line at all** (+0 lines).  The 28801 s fault burst in the log is hours old and unrelated. |
| clocks (`amdgpu_pm_info`, 1 s sampling, `CLOCK_PCI=0000:03:00.0`) | **not a clock state**: at decode the penalised arm reads mclk 1258 / sclk 3451 and the healthy one mclk 1258 / sclk 3245 — the *faster* arm has the lower sclk. |
| placement (`/proc` + sysfs every 1-2 s, `amdgpu_gem_info`, `amdgpu_vm_info`) | identical: anonhuge 2 162 688 kB and VmLck 2 162 688 kB, GTT 1 918 906 368 B, VRAM ~18.5 GB, the same BO census to within one 4 KiB BO. |
| `GGML_CUDA_ASYNC_INPUT=0` (the delivery's async graph-input ring, the second stream) | **8-9 → 10.8 / 15.1: it moves nothing in either arm**, so the extra stream/queue topology is not the lever. |

So the mechanism is below the call line in a way that leaves **no** driver-visible trace here: same ioctls, same
copies, same extents, same clocks, same page fingerprint.  The one thing that does move is the shape of the kernel
time, and it is sharply localised:

| kernel family (decode window, median us per dispatch) | pool (10.5) | sync (14.2) | ratio |
|---|---:|---:|---:|
| `quantize_q8_1<float>` gx=17408 | 64.0 | 4.6 | **13.9x** |
| `fwht_cuda<64,float,false>` gx=768 | 63.4 | 4.4 | **14.4x** |
| `unary_gated_q8_1_op_kernel` gx=6144 | 65.7 | 4.7 | **13.9x** |
| `gdn_conv_direct_kernel<true,128,true>` | 65.6 | 5.5 | **12.0x** |
| `ssm_gate_beta_fused_q8_0<1,1>` | 65.5 | 9.8 | **6.7x** |
| `gated_delta_net_cuda<128,...>` | 65.4 | 15.6 | **4.2x** |
| `mul_mat_vec_q_ksplit< gx=557088` (the GEMV band) | 183.2 | 160.1 | 1.14 |
| `flash_attn_ext_f16<256,256,4,8,...>` | 266.6 | 284.7 | 0.94 |

**A whole class of small, latency-bound kernels takes a quantised ~64-66 us instead of its natural 4-16 us, while
the GEMV band and attention are untouched and the prefill is identical in both arms** (28 t/s of prefill rate
difference: 969 against 966).  A fixed duration that lands on every instance of a *small-grid* kernel is a wait,
not work — and it is the decode-only, small-kernel class the archived §S3.7 localised the loss to from the other
direction.  Naming what the wait is on is the next arm, and the profiles in `logs/traces-*.txt` are the instrument
that can see it (`arms/compare-decode.py`, `arms/trace-arm.sh`).

**One fingerprint, not a cause:** the two arms also assign the decode stream to different KFD `Queue_Id`s (compute
on queue 1 against queue 3/4) and in the *healthy* arm the ~65 us quantum lands on the other stream's
`ggml_cuda_ain_batch_kernel` instead (65.2 against 6.5 us).  The quantised stall exists in both arms; which stream
it is attributed to moves.  Do not read the queue id as the lever — `GGML_CUDA_ASYNC_INPUT=0` above tests exactly
that and moves nothing.

### The other boxes

| box | arch / link | result |
|---|---|---|
| this box | gfx1201, PCIe 5.0 **x8**, 1 card | the table above |
| `radix` | gfx1201, **x16** | **not measurable — a production `llama-server` is resident on the card** (slot proxy on :8033, Qwen4-35B-A3B, `--kv-window 102400`).  A second session also re-cut its `rdna-boosts` chain to r434 at 10:04 while a build of ours was running, so that build failed on a tree that moved under it; the tree was left on the canonical r434 chain and nothing was measured.  A rate taken beside a live server would be meaningless anyway. |
| `fingon` | gfx1100 | **not measured — another session was mid-experiment on the same checkout and build dir** (an IQ3_S MMVQ row patch, uncommitted, plus its own `cmake --build`).  Its build was racing ours in one build dir, so **our build was stopped** rather than corrupt it; the branch it left there is `wip/host-mem-own-ring` (r433-based at that point, the patch applied, unbuilt) and its working tree still carries that session's own edit — untangle before measuring, and re-cut it on r434 first. |
| `halo` | gfx1151 (Strix Halo APU) | **measured, and the loader shape is INERT: `dio`+owned 10.4, `dio`+bounced 10.4, `dio`+off 10.4 t/s, one text (`sha=5148c69c094d`, 282 chars) in all three.**  There is no PCIe link and no separate VRAM, so the question this campaign asks does not exist on the APU — a per-platform answer, and it is the answer that says "do not gate anything on an APU".  The box then dropped off the network mid-batch, so the `none` anchors there are still owed. |

### U2 — load wall time, buffered modes (owed item 3 of `261205.001`)

Cold file cache per arm (`sudo sh -c 'sync; echo 3 > /proc/sys/vm/drop_caches'`), `-lv 4` (a load-time arm, not a
rate arm), `-n 1`, the same 17.5 GB read.  `load_s` is the `server_run_i: model loaded` timestamp, the only clock in
the log — a **rate** arm has no timestamps at all (it is a `-lv`-less run), which is why the harness's `load_s=`
reads `?` there; that is a harness limit, not a missing measurement.

| `-lm none` (buffered), 2 runs each | load_s |
|---|---:|
| `off` — no ring, blocking whole tensor | 4.61 / 5.79 |
| `pool` — driver pool / async | 4.81 / 4.81 |
| `owned` — our pages / async | 4.78 / 4.81 |
| `pageable` — malloc / async | 4.93 / 4.92 |
| `sync` — our pages / blocking per chunk | 4.93 / 4.95 |
| `bounced` — our pages, CPU-copied / async | 4.85 / 4.83 |
| `spare` — ring built and **freed unused** | **5.82 / 5.78** |

and, with the same yardstick, `-lm dio` re-measured for calibration: owned **4.70 / 4.72**, no ring **5.71 / 5.72**.

1. **Buffered: the ring buys nothing.**  4.8 s against 4.6-5.8 s of no-ring spread, with a *decode* penalty
   attached to every async shape: the buffered read is the bottleneck and the uploads hide behind it.  So there is
   no trade to make here — no ring, blocking, is right on both axes, which is what today's windowed default
   already does.
2. **The ring's construction is not free**: `spare` (built and freed unused, then the ordinary whole-tensor path)
   is **~1.1 s slower than no ring at all**, reproducing the "`hipHostMalloc` is not free" comment in the tree.
3. **The `dio` numbers in `261205.001` are on a different clock, not a different result.**  The same arms read
   4.70/5.71 here against the recorded 3.30/4.35 — a constant **+1.40 s** offset (context + KV stage-mirror setup,
   which the `model loaded` timestamp includes and a pure `t_load_ms` would not), while the ring's **~1.0 s** win
   reproduces exactly.  Quote the delta, not the absolute.

### Owed (next session, in order)

> **261205.004/.005 answer 1 and 3 (partly) and refine 2:** the `dio`+off baseline is **20/20 at 15.1** against the
> owned ring's **15/20** (Fisher p = 0.047 at the `>= 14.5` cut), so the dip is not the tree's *and* it is the
> ring's; the x16 box reads **24.7** (owned
> 24.6, n=3 — a pilot); and the ~65 us is a **dispatch episode** (a ~77 us hole *and* a ~65 us duration) that needs
> the staged window, with `HSA_ENABLE_INTERRUPT=0`, `HSA_ENABLE_SDMA=0` and `HSA_ENABLE_SDMA_HDP_FLUSH=0` all ruled
> out.  Item 4 (`halo`) and the `fingon` arm stay open.

1. **The baseline distribution under `dio`**: `dio`+off is n=2, both 15.1.  Until it is n>=8 the *intermittent*
   penalty (`owned` dips to 10.8/13.5) cannot be attributed to the ring or to the tree — and the promotion target's
   "no decode risk" line depends on that answer.
2. **What the ~65 us wait is on.**  The instrument that can see it is the one that produced the table above; the
   next arm should read *which resource* the small kernels wait for (an instruction-trace or a `rocprofv3
   --kernel-trace` with the `SPI`/wave counters, or a `test-backend-ops perf` on one of the six kernels at its
   decode shape, which is an op-level instrument and does not need the 63 k prompt).
3. **`fingon` (gfx1100) and `radix` (x16) when they are free** — the shape conclusion is per platform and per link
   and has exactly one cross-box point so far (`halo`, where it is inert).
4. **The `none` anchors on `halo`** when the box is back: the APU answer above is a three-arm `dio` one.
5. `LLAMA_LOAD_RING` stays wip-only (`ENVIRONMENT.md`/`DIAGNOSTIC.md` owe nothing until something lands).

Record: this entry; the runs are `logs/27b-*` and `logs/r434-*` (one log + one sample file per arm), the traced
pairs are `logs/trace-none-{pool,sync}.log` with their summaries in `logs/traces-*.txt` (the CSVs are ~75 MB and
were pruned from `~/.cache/rdna-boosts/hmu-traces`, reproducible from `arms/trace-arm.sh`), the ioctl logs are
`logs/strace-none-{pool,sync}.txt`, the KFD sample is `logs/kfd-none-pool.kfd`, the clock series are
`logs/*-clk1.clocks`, the placement dumps are `logs/{gem,vm}-{pool,sync}.txt`.  The `halo` arm logs are on that
box (`~/hmu-root/wip/host-memory-unification/logs/halo-*`) and were not copied here — it went off the network
between the third and fourth arm; the three values are in the table above.  The wip patch
(`arms/0001-own-ring.patch`) applies **strictly to the r434 tree** (`81a22ceb7` + the 20 default blocks) and that is
the tree every number in this entry was measured on.

## 261205.001 (r433-wip) — U1 built: the async-upload ring on pages WE own. **It passes under `-lm dio` and fails under `-lm none`, and the difference is the SLOT PAGE'S PROVENANCE, not its shape**

> **Superseded in part by 261205.002** (same day, next pass): this entry quotes ONE run per arm, and the
> `-lm dio` owned/bounced pair it rests on turned out to be two overlapping distributions (6/8 against 4/7
> healthy — not a difference).  What survives: the buffered (`-lm none`) class split and the driver-pool/pageable
> vs owned split under `dio`.  What does not: **item 3's "the slot page's provenance is the separating variable"**
> — under a buffered read the variable is the *asynchronous submission* (`sync` on the same owned pages reads
> 15.1 five times out of five).  Read 261205.002 for the distributions and the driver-level probes.

### What was built

The r421 seed arm (`LLAMA_LOAD_ANON_MLOCK`, block `0012`) proves *"own the pages, upload synchronously"* — it
drops the loader's async-upload ring because the ring came from the driver's pinned pool, which is the shape the
arm exists to avoid.  U1's question was the one the seed leaves open: *"own the pages AND keep the async upload"*.
If that keeps the healthy decode, one host allocator is real; if it does not, the registration itself is poison.

The design is **the shape is a buffer type, not a new allocation API** (the delivery already expresses "where does
this memory live" that way):

```
ggml-backend.h
    enum ggml_backend_host_shape { GGML_BACKEND_HOST_SHAPE_DRIVER, GGML_BACKEND_HOST_SHAPE_OWNED };
    ggml_backend_dev_host_buffer_type_shape(dev, shape)   // one policy entry point
    ggml_backend_dev_host_buffer_type_owned(dev)          // == shape(dev, OWNED)
ggml-backend-impl.h
    /* (optional) */ ggml_backend_buffer_type_t (*get_host_buffer_type_owned)(ggml_backend_dev_t dev);
ggml-cuda.cu
    ROCm_HostOwned: anon mmap + MADV_HUGEPAGE + mlock + cudaHostRegister(Portable|Mapped), per device,
                   wrapped in `ggml_backend_cpu_buffer_from_ptr` exactly like `ROCm_Host`, freed by
                   cudaHostUnregister + munlock + munmap.  POSIX only (Windows answers NULL).
                   An allocation whose `cudaHostGetDevicePointer` ALIAS differs from the host pointer is REFUSED
                   (this type publishes one address; a second one must not appear silently).
src/llama-model-loader.cpp
    LLAMA_LOAD_RING = off | pool | owned | pageable | sync | syncstream | bounced | spare   (wip arm)
```

`DRIVER` is `get_host_buffer_type` (today's shape) and `OWNED` is the new one, so a backend without it answers NULL
and the caller keeps today's path.  The default is **today's shipped behaviour in both directions**: `off` when
`LLAMA_LOAD_ANON_MLOCK` is on (which a windowed run implies), `pool` otherwise.

The `LLAMA_LOAD_RING` values past `owned` are the *diagnostic* arms this session needed to tell the candidate
mechanisms apart, and they are the reason the result below is readable at all:

| arm | reads into | uploads with | isolates |
|---|---|---|---|
| `off` | whole-tensor staging | blocking `ggml_backend_tensor_set` | the r421 seed (no ring) |
| `pool` | driver-pool slot | `set_tensor_async` + event | the shipped pre-r421 ring |
| `owned` | our anon+mlock+registered slot | `set_tensor_async` + event | **U1** |
| `pageable` | `malloc` slot | `set_tensor_async` + event | pages vs transport |
| `sync` | our owned slot | **blocking** per chunk | asynchronous submission vs everything else |
| `syncstream` | our owned slot | async, waited **immediately** | the API's asynchrony vs its overlap |
| `bounced` | our owned slot, **CPU-copied** into it | async | the slot page's **provenance** (CPU-written vs device-written) |
| `spare` | driver-pool ring built and **freed unused** | nothing | the ring's construction vs its copies |

### The measurement (the §4 recipe; one arm per process, never two at once)

Dense 27B `Qwen3.8-27B-UD-Q4_K_XL`, `prose12.txt` (63 015 tokens), `--kv-window 8192`, `-n 64`, `-ub/-b 1024`,
`HIP_VISIBLE_DEVICES=0` (one R9700, gfx1201, PCIe 5.0 **x8** on this box), greedy, no `-lv` on a rate arm.
**Text `sha=b9fb42a81e6f` (246 chars) in every arm below** — a loader change alters which bytes reach the GPU, so
this is the arm that says it altered none.

| `-lm` | ring pages | upload | decode t/s | run 2 |
|---|---|---|---:|---:|
| `mmap` | — (no ring) | — | **15.1** | 15.1 |
| `none` | — (`off`) | blocking, whole tensor | **15.1** | 15.1 |
| `none` | driver pool | async | 10.8 | 10.9 |
| `none` | **owned** | async | **10.9** | 10.9 |
| `none` | pageable | async | 10.8 | |
| `none` | owned, 64 MiB slots (`LLAMA_LOAD_STAGE_MB=64`) | async | 10.8 | |
| `none` | owned | blocking per chunk | **15.1** | |
| `none` | owned | async, waited immediately | 10.9 | |
| `none` | driver pool built+freed, unused (`spare`) | — | **15.1** | |
| `dio` | — (`off`) | blocking, whole tensor | **15.1** | |
| `dio` | **owned** | async | **15.1** | |
| `dio` | owned | blocking per chunk | **15.1** | |
| `dio` | pageable | async | 13.1 | |
| `dio` | driver pool | async | 10.9 | |
| `dio` | owned, **CPU-bounced slot** | async | **12.2** | |

Resident control (no `--kv-window`, so no stage at all): `-lm none` + async pool ring **27.6**, `-lm none` + no
ring **27.7**.  So the penalty needs the staged window; with the KV resident the load shape does not matter, which
reproduces the archive's stage-off 2x2 (`PROGRESS.md` §S3.8: 539.8 vs 539.7 ms).

### What it says

1. **U1 PASSES in the shipping windowed configuration (`-lm dio`).**  Owned + async reads **15.1**, the same as
   the seed arm and `mmap`, while the driver's pool reads 10.9 and a pageable ring 13.1.  So "own the pages AND
   keep the async upload" is real, and one host allocator is not refuted.
2. **It FAILS under a buffered read (`-lm none`).**  There, every async shape reads 10.8-10.9 — driver pool,
   pageable, owned, and owned with 16x larger slots.  Only *blocking* uploads recover the rate (15.1), and so does
   merely constructing and freeing the ring without using it.  So the trigger under `-lm none` is the asynchronous
   submission itself, on any pages.
3. **The variable that separates the two configurations is the slot page's PROVENANCE.**  `dio` + owned + a
   userspace `memcpy` into the slot (so the CPU, not the device, wrote the pages being DMA'd) reads **12.2** —
   between healthy and worst, with the same pages, the same `O_DIRECT` read, the same async API, and one extra
   `memcpy`.  A **buffered `pread` makes the kernel write every slot page**, which is why `-lm none` sits at the
   saturated end for all three shapes.  This is the campaign's first *named* variable below the call line
   (README §6 said the cause was unnamed; it is now named one level down: **a CPU-dirtied host page used as the
   source of an asynchronous H2D copy**).
4. **The shape is a second, independent axis under `dio`**: device-written slots read 15.1 (owned) against 10.9
   (driver pool) with pageable at 13.1.  The driver's pinned pool is the worst of the three — which is the one
   part of the archived §S3.9 conclusion that survives intact.
5. **Load wall time** (`-lm dio`, 17.5 GB, the `load_s` in the logs; 3 runs each where marked): owned **3.30 /
   3.30 / 3.30 s**, driver pool 3.33 / 3.33 / 3.37, pageable 3.88 / 3.89, blocking-on-owned 3.89 / 3.90 / 3.89,
   no ring 4.35 / 4.36 / 4.35, `mmap` 1.91.  So the async ring is worth **~0.6 s** over blocking and **~1.05 s**
   over no-ring on this box, and the owned shape keeps all of it.
6. **What the delivery should do with it.**  Today's windowed run implies `LLAMA_LOAD_ANON_MLOCK=1`, i.e. no ring:
   healthy decode, 4.35 s load.  `LLAMA_LOAD_RING=owned` under `-lm dio` gives the **same 15.1 decode and 3.30 s
   load** — a free 1.05 s, no decode risk on this configuration.  That is the promotion candidate, and it is a
   block-`0012` amendment, i.e. the maintainer's decision (README §7).  It must NOT be turned on for a *buffered*
   `-lm none` run: there it is a 28 % staged-decode loss (item 2).
7. **Not the lever**: the campaign's §0 sentence attributed the 50 % to "the loader's host staging allocation".
   The staging *shape* is now measured not to be the cause under either read mode; the r421 seed arm changed two
   things at once (staging pages AND dropped the ring) and the archive credited the pages.  U3-U5 (the allocator,
   the `ROCm_Host` tensors, the lazy reader) keep their other reasons — load cost, consistency, one census — but
   they are not this defect's fix, and README §0/§5 have been corrected to say so.

### Decision recorded (the maintainer, 2026-12-05) — the promotion TARGET, not a promotion

**The target is confirmed: the windowed `-lm dio` path is where the owned ring ships** (`LLAMA_LOAD_RING=owned`, i.e.
`GGML_BACKEND_HOST_SHAPE_OWNED` for the loader's upload ring, default-on for that configuration and nowhere else).
It is recorded here as the campaign's promotion target; **nothing is cut, applied or moved into `patches/` until the
campaign's investigations finish** — the follow-up sessions (the mechanism, the other two boxes, the buffered load
times) are what say whether the target survives contact with `fingon`/`gfx1151`/the x16 box, and a promotion is a
release with its own gate ladder.  When it comes, its home is **a block-`0012` amendment** (folded into the loader
block, no new block number): the change spans files the layer set already owns — `src/llama-model-loader.cpp`
(block `0012`'s own), `ggml/src/ggml-cuda/ggml-cuda.cu` (first added by `0001`), and
`ggml/include/ggml-backend.h` / `ggml/src/ggml-backend-impl.h` / `ggml/src/ggml-backend.cpp` (`0000`/`0001`) — so it
is a set of hunks added to files earlier blocks own, which is what a LAYER block is allowed to do (`AGENTS.md` →
*Block numbering*; the closure check reads 0 as long as no earlier block's symbol is used).

### What is owed (next session, in order)

1. **Name the mechanism at the driver level**, on the cleanest pair this session produced: `-lm dio` + owned
   (15.1) against `-lm dio` + bounced (12.2).  One userspace `memcpy` separates them, with no API, page-shape or
   read-pattern difference — a far better instrument than the archive's `mmap` vs `none` pair.  Tools: the
   archived `lm/overlap.py` engine-level point (expect the copy engine's hidden fraction to move), `strace -f -e
   trace=ioctl` over the load, and the KFD per-process dir (which exposes no `evicted_ms` here —
   `adaptive-kv-stream-comparison/PROGRESS.md` §S3.8).
2. **The windowed `-lm dio` arms on `fingon` (gfx1100) and `halo` (gfx1151)**, because a shape number is per
   platform and per link and this box is x8 (the x16 box `radix` exists for comparison).  Kill switch: none needed
   — the arm is an env var.
3. **U2 completed for the remaining modes** (a buffered load's wall time per shape; the O_DIRECT numbers above are
   the ones the shipping windowed config uses).
4. The `LLAMA_LOAD_RING` string becomes `DIAGNOSTIC.md` §… rows only if the promotion lands; today it is wip-only
   (`ENVIRONMENT.md`/`DIAGNOSTIC.md` owe nothing while this is not in `patches/`).

### Branches

| what | where |
|---|---|
| the wip tree | fork `~/llama.cpp`, branch `wip/host-mem-own-ring` — **re-cut on the r434 tree** (`81a22ceb7` + the 20 default blocks = canonical tip `79a21bc99`, tree `8e6694368`) + `arms/0001-own-ring.patch`.  The r433-based chain it replaced is kept as `wip/host-mem-own-ring-r433`; the fork's `rdna-boosts` was **not** touched (the r434 chain was built on a wip branch, `RDNA_BRANCH=wip/host-mem-own-ring scripts/apply-all.sh`) |
| the campaign record | this repo, branch `wip/host-memory-unification` (rebased onto `origin/main` `099194c9`) |
| the harness | [`arms/run-arm.sh`](arms/run-arm.sh) (one arm per process, /proc + sysfs + optional clock sampling, rates + text hash + `load_s`), [`arms/trace-arm.sh`](arms/trace-arm.sh) (the same arm under `rocprofv3 --kernel-trace --memory-copy-trace`), [`arms/compare-decode.py`](arms/compare-decode.py) (two traces, per-kernel count/median/ratio over the decode window), [`arms/kfdstat.sh`](arms/kfdstat.sh) (the archived KFD sampler, log path redirected) |

Never applied to `patches/` and never to the fork's `rdna-boosts` from here (README §7).
