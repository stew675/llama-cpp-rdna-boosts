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


> **SUPERSEDED by `261205.012` (same day):** every rate in this entry came from `llama-cli`'s footer, which is not a
> decode measurement (`GREEDY-PURITY.md` §119).  The *conclusions* are withdrawn; the entry stays as the record of what
> was measured, and with which instrument.

## 261205.012 (no release) -- CORRECTION: the load-mode coupling does not exist; `llama-cli` reads up to 27 % low depending on the loader arm, and the campaign restarts from its own premise

**What was wrong, and it was ours -- not the machine's.**  Four entries today (261205.008-011) and the campaign's whole
investigation before them took their decode rates from `llama-cli`'s `[ Prompt: … | Generation: … ]` footer, with no
warm-up at depth.  The maintainer asked the question that should have come first -- on a fully VRAM-resident model,
how can the loader's mechanism touch decode at all, and why measure it over 64 un-warmed tokens?  Measured two ways,
same binary, same depth (63 104), same `--kv-window 8192`, the arms differing only in `LLAMA_LOAD_RING`:

| arm | `llama-cli` footer (what we quoted) | `llama-bench -n 64 -d 63104` |
|---|---:|---:|
| `pool` ("penalised") | 10.8-11.0 | **15.12 ± 0.06** |
| `sync` ("healthy") | 15.1 | **15.10 ± 0.06** |

It is not a warm-up transient (`llama-bench --no-warmup` reads **14.93-15.05**) and not a decaying one (`llama-cli
-n 512` still reads 11.0, i.e. 47 s of decode): it is a stable `llama-cli` per-token interaction with the arm.  And on
the shape that **founded** the campaign (Flash-Next MoE, 3 GPUs `-sm tensor`, depth 63 104, window 8192) `llama-bench`
reads **every load mode the same**: `mmap` 39.58 ± 0.60 / 39.39 ± 0.57, `none` 39.36 ± 1.01 / 39.16 ± 0.86
(interleaved), `dio` 38.48, `buffered` 38.76 -- where the source campaign had reported mapped 24.7 against non-mapped
16.5.

**So the "50 % load-mode decode loss" is not established, and everything concluded from it is withdrawn**: the two
"triggers", the two-class rate distribution, the "25 % dip per start" and the ring's decode risk, the "quantised
~65 us dispatch episode", the cross-box shape equalities (`halo` / `gfx1100` / `radix`), the six env-var "mechanisms
excluded" (each judged by the footer), and the recommendation to withdraw the ring's promotion argument.

**What holds** (different instruments, so the footer never touched them): the **load wall-time per host shape** (log
timestamps -- `dio` ring-async **4.70 s** against no-ring **5.71 s**; blocking-per-chunk 3.89 s old-clock; and the ring
built and freed unused costing **+1.1 s**), i.e. the ring buys ~1 s of load while its construction costs ~1.1 s, which
is the argument for a **grow-only** arena;  the **per-copy latency by destination shape** (D2H into pageable 31.9 us
against pinned 20.6 us; 16 copies batched behind one sync 5.0 us each);  the **HIP allocation invariants**
(`hipHostRegister` is not a pin; a registered file-backed range is re-read after `MADV_PAGEOUT` and unregistering does
not undo it; a VMM host mapping is not CPU-addressable);  and the **census** (13 transfer sites; the
owned+locked+registered shape already implemented four times under three names).

**The rule this buys** is `GREEDY-PURITY.md` **§119**: a decode rate for an A/B comes from `llama-bench` at depth (or a
warmed server); `llama-cli` stays the text/hash and `-lv` census instrument, and its own `--warmup` is an *empty run*,
so it does not count as one.  `AGENTS.md`'s `-lv` table and its throughput rule no longer sanction the footer for a
rate.

**The campaign is re-founded, not re-scoped.**  The premise is the maintainer's, restored in the campaign `README.md`:
(1) remove the load-mode coupling's impact on the decode rate, and (2) achieve it by putting **every** H2D/D2H buffer
on one known-good allocation type, so the mitigation does not depend on any cause -- the cause itself is explicitly
optional, and the working hypothesis is a flaw in the invariants one reasonably expects of the HIP allocation API.
Step 0 (U0) is to re-establish the problem statement with the valid instrument, on the shape **and** the box that
motivated it (`radix`, x16); if it is flat there too, goal 1 has no object and the campaign is goal 2 (one allocation
type) on its own merits -- uniform per-copy latency, load cost, one census, and no reliance on murky invariants.

**Nothing ships.**  No `patches/` byte, no `release.json` field, no tag.  Corrected in the same change:
`wip/host-memory-unification/README.md` (rewritten: premise, established facts, work items U0-U5, pins, hazards,
`radix` handover), its `PROGRESS.md` (261205.008 correction, and 261205.001-.007 collapsed into one *Withdrawn*
section that records what each still contributes), this log's four affected entries (marked *SUPERSEDED*),
`INVARIANTS.md`'s 2026-12-05 entry (rewritten to the corrected facts, with the earlier U1 entry bannered as
withdrawn), `GREEDY-PURITY.md` §119, and `AGENTS.md`.

## 261205.011 (no release) -- `host-memory-unification` at equal n: the ring is the axis under `dio`, the submit call is the axis under a buffered read, and **no-ring + blocking is 25/25** -- so the deliverable is a *removal*, and the campaign's direction is corrected to match its original framing

**The framing was the maintainer's, and the record had drifted from it.**  The campaign's goal is (1) remove the load
mode's impact on the settled decode rate, (2) by putting every H2D/D2H buffer on one known-good pinned type -- with the
cause of the coupling explicitly *optional*, to be named later or never.  The campaign record had turned "name the
mechanism" into the deciding item.  It is now recast (campaign `README.md` §0/§0a/§3/§5/§7): **the implementation is
the deliverable, the cause is documentation**, and the acceptance criterion is an **invariance gate** (the settled
decode rate must be the same class in every load mode), not an explanation.

**The equal-n matrix that decides it** (dense 27B, 63 015 tokens, `--kv-window 8192`, `-n 64`, one R9700, one arm per
process, `sha=b9fb42a81e6f` everywhere):

| read mode | ring / upload | n | healthy |
|---|---|---:|---:|
| `dio` | **no ring**, one blocking whole-tensor upload | **20** | **20/20** |
| `dio` | owned ring, **blocking** per chunk (`sync`) | **20** | **14/20** |
| `dio` | owned ring, async (`owned`) | 20 | 15/20 |
| `dio` | ring built+registered, **freed unused** (`spare`) | 2 | **2/2** |
| `dio` | driver pool / pageable ring, async | 5 / 4 | 0/5, 0/4 |
| `none` | owned ring, **blocking** per chunk (`sync`) | **19** | **19/19** |
| `none` | any **async** shape | 15 | **0/15** |

* **Under `dio` the submit call is not the variable**: `sync` 14/20 against `owned` 15/20 (Fisher p = 1.0), while
  no-ring is 20/20 (p = 0.02).  `spare` being 2/2 localises it to **uploading through the ring in chunks**, not to
  the ring's construction or registration.
* **Under a buffered read the submit call IS the variable**, deterministically: blocking 19/19, any async 0/15.
* **The only shape with no dip in either mode** is owned pages + one blocking whole-tensor upload + **no ring**:
  **25/25** starts across `dio`, `none` and `mmap`.  Price: ~1.0 s of a ~5 s `dio` load (the ring's overlap win).

**What that does to the campaign's own promotion target.**  The target was the owned **async** ring for windowed
`-lm dio`.  It has no measured decode argument left (async and blocking rings are indistinguishable, both ~30 % per
start at risk against a 20/20 baseline), so `README.md` §7 now carries a **recommendation to withdraw it** in favour of
U0 (drop the ring; one owned arena; blocking whole-buffer submission) -- flagged as **the maintainer's decision**, not
taken here.  The campaign's premise is refined rather than dropped: `hipHostMalloc` *is* pinned and is the worst shape
measured, so the known-good type is specifically *owned + `mlock` + registered + page-aligned*, and it needs a
**submission rule** alongside it, because the allocation alone does not decouple.

**Nothing ships.**  No `patches/` byte, no `release.json` field, no tag, nothing pushed; every box left as found.
Records: campaign `PROGRESS.md` 261205.007 and the README recast; `INVARIANTS.md`'s 2026-12-05 entry gains the
per-read-mode matrix and the delivery consequence; logs `27b-dio-sync-s{1..20}`, `27b-none-sync-n{6..20}`,
`27b-dio-spare-p{1,2}`.

> **SUPERSEDED by `261205.012` (same day):** every rate in this entry came from `llama-cli`'s footer, which is not a
> decode measurement (`GREEDY-PURITY.md` §119).  The *conclusions* are withdrawn; the entry stays as the record of what
> was measured, and with which instrument.

## 261205.010 (no release) -- the env-var space on the ~65 us episode is exhausted (six mechanisms excluded, `rocprofv3 --pmc` excluded as an instrument), and gfx1100 is neutral too

**The mechanism hunt narrowed to "not this toolchain's to see", recorded so the next session does not repeat it.**
Three more single-run probes on the deterministic buffered pair (penalised class = 10.8 t/s): `GPU_MAX_HW_QUEUES=1`
**10.0** (one hardware queue does not restore the rate — it is slightly worse, so not HW-queue interleaving or
time-slicing), `GGML_CUDA_ASYNC_INPUT=0` **10.8** (the delivery's async-input stream is not the carrier, re-confirmed
on r434) and `HIP_FORCE_DEV_KERNARG=1` **10.8** (not kernarg fetches).  With the earlier `HSA_ENABLE_INTERRUPT=0`
10.9, `HSA_ENABLE_SDMA=0` 10.0 and `HSA_ENABLE_SDMA_HDP_FLUSH=0` 10.8 that is **six environment-level mechanisms**
excluded, on top of the six driver-level ones from 261205.002.

**`rocprofv3 --pmc` was tried and is the wrong instrument on this toolchain** — mechanically it works (gfx1201
collects `GRBM_COUNT`/`SQ_WAVES`; 4 201 329 counter rows join per dispatch through `rocpd_pmc_event.event_id =
rocpd_kernel_dispatch.event_id`, which is worth knowing if it is ever retried), but the collection turns the run into a
different execution: its kernel mix is prefill-shaped (`mul_mat_q`, `quantize_mmq_q8_1`, `rms_norm_f32`) with **zero**
decode-band or small-decode kernels, at **3.5 t/s** against 10.8 un-profiled.  So its counters cannot be compared with
the trace's decode window.  The 380 MB of artifacts were summarised and pruned.  What is left is a wave-level
instruction trace or a code bisect of the six kernels; the environment-variable space is exhausted.

**gfx1100 (`fingon`) is neutral, on the file that box has.**  Chain re-cut there anyway (canonical r434 + the wip
patch, branch `hmu/u1-fingon`, `build-hmu`, 7 min): `Qwen3.8-27B-UD-Q4_K_M` (no `Q4_K_XL` shard on that box),
`-c 131072 --kv-window 8192 -n 64`, one text in all six runs (`sha=26efddc6673e`): **no ring 6.0 x 3 against owned
6.0 x 3**.  So the R9700's 5/20 dip has not reproduced on the third arch at n=3 (a pilot), and the absolute 6.0 is a
*quant + link* number — the file is a non-XL Q4_K_M on a 24 GiB card, so it is **not** a hardware comparison with this
box's 15.1 and must not be quoted as one.

**Nothing ships.**  No `patches/` byte, no `release.json` field, no tag, nothing pushed; `radix` was left alone (it was
running another session's `scratch-tree.sh` arm and its `cmake --build`), and `fingon`'s `rdna-boosts` branch was not
touched.  Records: `wip/host-memory-unification/PROGRESS.md` 261205.006; `INVARIANTS.md`'s 2026-12-05 entry gains the
three exclusions, the PMC verdict and the gfx1100 point.

> **SUPERSEDED by `261205.012` (same day):** every rate in this entry came from `llama-cli`'s footer, which is not a
> decode measurement (`GREEDY-PURITY.md` §119).  The *conclusions* are withdrawn; the entry stays as the record of what
> was measured, and with which instrument.

## 261205.009 (no release) -- at equal n the `dio` pair separates: the owned ring dips in 5/20 starts (Fisher p = 0.047) against the no-ring baseline's 0/20, and `halo` (restored) is inert in BOTH read modes

**The promotion target's "same decode, ~1 s cheaper load" reading is retired, with the number that replaces it.**
Both arms of the U1 pair taken past the six-run floor (dense 27B, 63 015 tokens, `--kv-window 8192`, `-n 64`, one
R9700, one arm per process, `sha=b9fb42a81e6f` in every run of both): **no ring, n=20, 15.1 t/s x 20 (20/20)**;
**owned ring, n=20, 15.1 x 15 plus 14.4, 13.5, 11.9, 10.8, 10.8 (15/20)**.  At the *pre-declared* `>= 14.5` healthy
cut (261205.002's own rule) that is **Fisher p = 0.047** -- and p = 0.106 if the 14.4 near-miss counts as healthy, so
the separation sits on the bar rather than far past it.  What is not marginal is the *shape* of the dips: **two of the
five are 10.8, the fully-penalised buffered class (-28.5 %)**, and the baseline produced nothing at or below 13.5 in 20
starts.  So the ring is **not decode-neutral**: it buys ~1.0 s of load with a **~25 % (95 % CI 11-47 %) chance per
start of a 4.6-28.5 % decode dip**.  This is the answer the previous session's n=8 could not give in either direction
(2/8 against 0/10, p ~ 0.18).

**The consequence is for the campaign, not for a release.**  The maintainer's target decision (owned ring, windowed
`-lm dio` only, nothing cut until the investigations conclude) stands untouched; what changes is that the target can
no longer be *justified* by "same decode", and **naming the ~65 us episode is now the top owed item rather than the
third** -- because the dips land in the buffered arm's class, the intermittency and the episode are most likely one
mechanism with a probabilistic trigger, and only naming it can say whether fixing the wait removes both.

**`halo` came back and answers the owed APU anchors -- inert in both directions.**  Same shape/prompt/window, fresh
box, one arm per process, one text in all six runs (`sha=5148c69c094d`, 282 chars): `-lm none` + `off` **10.5 x 2**,
`+ pool` (the buffered default) **10.5 x 2**, `+ sync` (the dev box's 15.1 arm) **10.5 x 2** -- beside the earlier
`dio` trio there (`owned` 10.4, `bounced` 10.4, `off` 10.4).  So **neither named trigger exists on the APU under either
read mode**: no PCIe link and no separate VRAM means no staged copy stream to stall in.  Both classes are dGPU-LINK
phenomena, not loader properties -- the campaign's second cross-box answer, and the one that says never to gate an APU
on a dGPU's shape conclusion.

**Nothing ships.**  No `patches/` byte, no `release.json` field, no tag, nothing pushed.  Campaign record:
`wip/host-memory-unification/PROGRESS.md` 261205.005 (with a forward pointer in 261205.004 §1 and in 261205.002's owed
list); `INVARIANTS.md`'s `no release` entry is corrected in place (item 1 = the n=20 result, new item 7 = the APU) and
the campaign README's §0/§3/§6 carry the corrected wording.  `radix` was left on its canonical r434 branch; its x16
pilot (owned 24.6 x 3 against no-ring 24.7 x 3) is still too small to speak to the dip.

> **SUPERSEDED by `261205.012` (same day):** every rate in this entry came from `llama-cli`'s footer, which is not a
> decode measurement (`GREEDY-PURITY.md` §119).  The *conclusions* are withdrawn; the entry stays as the record of what
> was measured, and with which instrument.

## 261205.008 (no release) -- `host-memory-unification`: the staged-window stall is a dispatch EPISODE (a ~77 us hole plus a ~65 us duration, bimodal on one kernel in one run); the `dio` baseline never dips (10/10); the qwen4 PLE host read is a no-op at Linux prices; x16 reads 24.7 t/s against x8's 15.1

**What was asked and what came back.**  Four jobs on the campaign's next rung: the `dio`+off baseline distribution that
the promotion target's wording depends on, issue #434's PLE discriminator, one level deeper on the quantised wait, and
the other boxes if they were free.

**1. The baseline never dips — and that does not clear the ring.**  `-lm dio` without the ring reads **15.1 t/s in
10/10 starts** (8 new, one arm per process, same 63 015-token shape, `sha=b9fb42a81e6f` every run), against the owned
ring's 6/8 (`PROGRESS.md` 261205.002).  So the dip is not ambient noise — but 2/8 against 0/10 is Fisher p ~ 0.18, so
it does not attribute the dip to the ring either: the target's wording is **"unchecked below n~20, dip unattributed"**,
and `261205.001` item 6's "no decode risk" is retired.  The dip's *value* is the buffered arm's 10.8 class, which is
why the intermittency and the stall below may be one phenomenon.

**2. The qwen4 PLE is not a floor here (and the proposed flag alone is a vacuous arm).**  A/B on
Qwen4-35B-A3B Q8_0, 3 GPUs, `-sm layer -ts 0.2,0.4,0.4`, `-ncmoe 0` pinned **and the launched argv echoed**, `-n 64`:
PLE table on demand from the mapping **54.6** t/s (n=6), resident host RAM **54.8** (n=3), on `ROCm0` with the graph
`get_rows` path **52.9** (n=6), every host run above every device run, one text `sha=602b1d4798ef`.  So keeping the
20.27 GiB table on the host is **3.1 % faster** and issue #434's +4.0 % residual at a real `-ncmoe 0` is not the PLE
read **on this platform** (his 40-70 us handoff against ~1 us here is the same Windows/Linux line as item 2 of the
issue-#434 entry).  The discriminator still has to run on his box.  The finding that makes the arm readable: `-ot
per_layer_token_embd.weight=ROCm0` **alone moves nothing** (the lazy path keeps serving it from the mapping; buffer
`CPU_Mapped`, host gather running, PLE census byte-identical) — `--lazy-mode off` is what moves it, and the moved arm
reads **0** madvise calls and no `ple gather:` line, so the census is the non-vacuity check.

**3. The wait is a dispatch EPISODE, not a kernel.**  New instrument `arms/stalldist.py` (per kernel: duration
quantiles *and* the hole before the dispatch) over the archived pair: the same instantiation is bimodal inside one
run (`quantize_q8_1` p10 1.7 us, p50 64.0 us), a stalled dispatch is preceded by a **~74-78 us hole** and lasts
~**65 us**, while the healthy arm's hole before *every* kernel is a rock-steady **11.3 us**.  Kernel busy per 100 ms
bucket is the same in both arms (~62 ms), the decode window is dominated by a continuous stream of **~2 ms H2D stage
copies** (copy ∪ kernel 94 %), and with the KV resident both arms read **27.6 t/s** — so the async submit at load is
not sufficient, the decode-side copy stream must exist.  **Ruled out** (single runs, readable because that pair is
deterministic): `HSA_ENABLE_INTERRUPT=0` 10.9, `HSA_ENABLE_SDMA=0` 10.0 (worse), `HSA_ENABLE_SDMA_HDP_FLUSH=0` 10.8 —
not an interrupt-signal latency, not SDMA-engine contention, not the HDP flush.  Naming it needs a PMC/wave-level
instrument; the aggregate median was misleading, and the U1 entry's item 7 is corrected in place.

**4. The other boxes.**  `radix` (gfx1201, **PCIe 5.0 x16**) was free this time (the production server had gone, GPU
0 %): the r434 chain + the wip patch built there, and at the identical shape it reads **24.7 t/s against this box's
15.1** — so the staged-window decode is **link-bound** — with the owned ring **neutral** (24.6, n=3: a pilot, below
the six-run floor).  `fingon` (gfx1100) had another session's `cmake --build` running in `~/llama-scratch` and was left
alone; `halo` (gfx1151) is still off the network.  Radix's `rdna-boosts` was left on the canonical r434 tip; nothing
was pushed from either box.

**Nothing ships.**  No `patches/` byte, no `release.json` field, no tag: this is the campaign's records, one new
instrument (`wip/host-memory-unification/arms/stalldist.py`) and its arm logs.  Campaign record:
`wip/host-memory-unification/PROGRESS.md` 261205.004; `INVARIANTS.md` gains a `no release` entry with the seven facts
and the U1 entry is corrected in place (item 7); the campaign README's §0/§3/§4/§6/§7/§8 are updated
(§8's discriminator gains the `-lzm off` half and the census).  **The blocking finding for the promotion: with the
baseline at 10/10 the owned ring cannot be sold as "no decode risk", and with n=8 it cannot yet be sold as a cost
either — a target wording, not a cut; the cut stays the maintainer's and stays withheld until the mechanism is named.**

## 261205.007 (no release) -- issue #434's reporter retracts his own `-ncmoe 0` arms (a launcher re-sized the placement), so the residual is +4.0 % at a real zero and the likely carrier is the qwen4 PLE host gather

**What changed in the external record.**  @Radu0120's follow-up comment (same issue) corrects his bisect: the harness
that launched his arms re-sized the expert offload at spawn and overrode `--n-cpu-moe`, so the MTP arms ran at
**`-ncmoe 5`** and the two no-MTP arms at **2** — not 0.  Re-run at a real 0 (he checked the launched argv for every
arm; one greedy hash across all 17 runs, MTP accepting 675/823 drafts in each MTP arm): the two-knob pair gains
**+4.0 % warm** (144.0 -> 149.7 t/s, two all-off passes agreeing to within 0.6) and **+3.5 %** without MTP; single knobs
stay flat (`ZC=1` +0.9 % is the only one above his noise); and the gain **scales with the hosted layers, +4.0 % / ~+6.5 %
/ ~+11 % at 0 / 2 / 5**.  He withdraws the MTP-vs-no-MTP inference (that was the placement difference, not speculation)
and marks the commit message's `122 -> 129` unverified, since it came through the same harness.

**The campaign's user-supplied angle: the PLE gather is why zero hosted experts is still not zero host traffic.**  On
qwen4exp/qwen4moe the `per_layer_token_embd` (PLE / Engram) table is read **on demand from a host-resident table**, and
decode steps keep the per-row path (`gate-ple-advise-once.sh`'s default arm exists precisely because a box that serves
that table from VRAM is a *vacuous* arm).  So a qwen4 arm at `-ncmoe 0` still pays a per-token host read whose gathered
rows must reach the device — a constant floor under the per-hosted-layer slope, which is a better fit to his numbers
than "a second mechanism", and which the campaign's §8 wedge (host-memory SHAPE, and the D2H read direction it has no
policy for) is already the right owner of.  It is cheap to discriminate and it is a **placement** change, not a new
patch: `-ot per_layer_token_embd.weight=ROCm0` on the reporter's box, or the same pair at `-ncmoe 0` on a plain MoE with
no PLE table as the negative control.

**What it costs the delivery: nothing, and one pin.**  Five sites quoted the superseded numbers and are corrected in the
same change (`CONTRIBUTORS.md`'s @Radu0120 row — which also still said the diff was "not staged"; it is,
`beta/cpu-expert-zero-copy/` — the campaign README §8 and its pins, and the candidate's `README.md` +
`BETA-TESTING.md`, which gains the PLE control arm and the instruction to echo the launched argv).  The pin for every
future hosted-expert arm: **pin `-ncmoe` and print the launched argv**, because a launcher, a router preset or
`--fit`'s auto-sizing is a placement variable that can move a comparison without touching the flags you set.  The
candidate's patch bytes are unchanged, so it is not re-cut and no gate is re-run; `INVARIANTS.md`'s `no release` entry
for issue #434 gains the fact as item 6.  **Nothing ships: no `patches/` byte, no `release.json` field, no tag.**

## 261205.006 (no release) -- `host-memory-unification`: the U1 pair is a DISTRIBUTION, not a pair; the buffered lever is the ASYNC SUBMIT (not page provenance); every driver-level probe is identical and only the small decode kernels move

**The campaign's first conclusion does not survive its own instrument, and the correction is measured.**  Re-running
each loader arm N times on the same box (dense 27B, 63 015 tokens, `--kv-window 8192`, `-n 64`, one R9700 gfx1201,
text `sha=b9fb42a81e6f` in every arm) turns the recorded "15.1 against 12.2, one memcpy apart" into two overlapping
distributions: `-lm dio` + the owned ring is 6/8 healthy and `-lm dio` + a CPU-bounced slot 4/7 — not a difference.
The rate here is a two-class distribution (15.1 against 10.8-13.5, nothing in between), so a single run per arm is
not a measurement; the pin is now "quote n and the healthy count, six runs minimum".

**What does separate, deterministically:**

* **buffered (`-lm none`): the ASYNC SUBMISSION is the lever, not the pages.**  The same owned, `mlock`ed,
  registered pages read **15.1 five times out of five with a blocking per-chunk upload** and **10.8 three times out of
  three with `set_tensor_async`** — and `syncstream` (async, waited immediately) is 10.8 too, so the overlap is not
  the variable either.  The pre-r421 default staging (pageable, no ring, blocking) is 10.8, so *pageable pages* and
  *an async submit* are each sufficient on their own.
* **`-lm dio`: the ring's ALLOCATION.**  The driver's pinned pool is **0/5** healthy and a pageable ring **0/4**,
  against an owned registered ring 6/8 — so the promotion target keeps its justification (the shapes the delivery
  could otherwise use are the ones that lose), on a better argument than "the pages win".

**The mechanism is below the call line and every probe is identical**: the `strace -f -e trace=ioctl` diff over the
load and the run is empty of any qualitative difference (same requests, same per-unit-of-work counts); the
`rocprofv3` copy trace shows **the same 8 262 copies at the same durations** in both arms; GTT/VRAM, THP, `VmLck`,
the BO/VM census and the clocks are identical; no GPU page fault reaches the journal; KFD still exposes only
`pasid_*`.  That **refutes the DMA-source/coherency hypothesis** (it would have to show slower copies) and makes the
archived copy-engine "hidden fraction" (54.3 % against 64.6 %) a consequence.  What moves is the compute, decode
only: a class of small latency-bound kernels takes a quantised **~64-66 us instead of 4-16 us** (13-14x for
`quantize_q8_1`, `fwht_cuda`, `unary_gated_q8_1_op`; 12x `gdn_conv_direct`) while the GEMV band, Flash-Attention and
the prefill rate are unchanged.  `GGML_CUDA_ASYNC_INPUT=0` moves neither arm, so the extra stream is not it.

**Cross-box.**  `halo` (gfx1151 APU): the shape is **inert** — `dio`+owned, `dio`+bounced and `dio`+off all read
**10.4 t/s** at one text (no PCIe link, no separate VRAM).  `fingon` (gfx1100) and `radix` (x16) were **not
measurable**: another session was mid-experiment on fingon's checkout and build dir, and a production
`llama-server` is resident on radix's card (its chain was also re-cut to r434 by that session mid-build).  **U2's
buffered load times are now recorded**: the ring buys nothing at load under a buffered read (4.8 s against 4.6-5.8
no-ring) and its construction alone costs ~1.1 s (`spare` 5.82); the `dio` win reproduces as a ~1.0 s delta on a
yardstick that includes ~1.40 s the earlier numbers excluded.

**Nothing ships.**  No `patches/` change, no `release.json` field, no tag: this is the campaign's records, its
instrument harness (`wip/host-memory-unification/arms/trace-arm.sh`, `compare-decode.py`, the clock/`gem`/`vm`
probes in `run-arm.sh`) and its arm logs.  Both repos were **rebased onto r434** first (`origin/main` `099194c9`;
fork tree `8e6694368` = r434 + the wip patch, branch `wip/host-mem-own-ring`, the old r433-based chain kept as
`wip/host-mem-own-ring-r433`), and the key arms re-read unchanged on the r434 tree.  Campaign record:
`wip/host-memory-unification/PROGRESS.md` 261205.002; `INVARIANTS.md`'s `no release` entry for this date is
corrected in place (item 3 withdrawn) and gains the probe, distribution and APU facts.

## 261205.005 (no release) -- `host-memory-unification` U1: the loader's async UPLOAD is what costs a staged decode 28 %, not the shape of its pages; and issue #434's diff is staged as a `beta/` candidate

**The campaign's deciding experiment was built and answered.**  The r421 seed arm (`LLAMA_LOAD_ANON_MLOCK`, block
`0012`) changed two things at once — the loader's staging pages *and* it dropped the async-upload ring — and the
record credited the pages.  U1 separates them: a `ROCm_HostOwned` host buffer type (anon `mmap` + `MADV_HUGEPAGE` +
`mlock` + `cudaHostRegister(Portable|Mapped)`, per device, POSIX only, no-UVA-alias refused) exposed through one policy
entry point (`ggml_backend_dev_host_buffer_type_shape()` / `_owned()`), and a `LLAMA_LOAD_RING` diagnostic arm in the
loader with eight values (`off`/`pool`/`owned`/`pageable`/`sync`/`syncstream`/`bounced`/`spare`) so the candidate
mechanisms could be told apart.  Measured on the dense 27B at 63 015 tokens with the staged window, one arm per
process, text `sha=b9fb42a81e6f` in every arm:

* `-lm none` (buffered): driver pool 10.8, pageable 10.8, **owned 10.9**, owned with 64 MiB slots 10.8 — and **15.1**
  with blocking per-chunk uploads, with no ring, and with a ring built and freed unused.  So there the trigger is the
  asynchronous submission itself, on any pages.
* `-lm dio` (O_DIRECT): driver pool **10.9**, pageable **13.1**, **owned 15.1** (= the no-ring and `mmap` rates), and
  `mmap` 15.1.  So there the shape IS a second axis and U1's thesis holds.
* The separating variable is the **slot page's provenance**: `dio` + owned + a userspace `memcpy` into the slot (so
  the CPU wrote the pages the DMA reads) reads **12.2** against 15.1 when `O_DIRECT` let the device write them.  A
  buffered `pread` makes the kernel write every slot page, which is why `-lm none` saturates.
* Load wall time (`dio`, 17.5 GB, 3 runs each): owned **3.30 s**, pool 3.33, pageable 3.88, blocking 3.89, no ring
  4.35, `mmap` 1.91.  The async ring is worth ~0.6-1.05 s and the owned shape keeps all of it.
* Resident control (no window): async ring 27.6, no ring 27.7 — the penalty needs the staged window, which reproduces
  the archive's stage-off 2x2 and means today's defaults are in the right state by construction.

Record: `wip/host-memory-unification/PROGRESS.md` 261205.001 (the full arm table, the load times and what is owed);
the campaign README's §0 attribution and §5 done-criteria are corrected there and in `INVARIANTS.md`'s `no release`
entry of this date; `wip/CAMPAIGNS.md`'s row is updated.  The wip tree is the fork branch `wip/host-mem-own-ring`
(committed, not pushed); the delivery repo's work is on branch `wip/host-memory-unification`.

**Issue #434's diff, staged.**  The reporter attached the 183-line two-knob patch; it **applied unchanged** to the
r433 tree (it was cut against r421 `f06ae95`), **builds**, and reads one greedy text at both ends of the knob range,
so it is now `beta/cpu-expert-zero-copy/` — their `From:` line and their `Co-authored-by:` intact (their
`kv-stage-linux-guard` suggestion needs no candidate: the delivery has had that guard since the issue #426 fix) —
with a `BETA-TESTING.md` arm ladder that says what the beta has to measure (no single knob carries the win; the pair
is the arm; a Linux rate is a neutrality check, never a win).  Their follow-up comment's own numbers are recorded in
the candidate's README and in the `CONTRIBUTORS.md` row.

**Nothing ships.**  No `patches/` change, no `release.json` field, no revision tag (this is the delivery's records and
its `beta/` staging area only).  The promotion candidate the campaign now owns is narrow — a block-`0012` amendment
enabling `LLAMA_LOAD_RING=owned` for the windowed `-lm dio` path, worth ~1 s of load at the same decode rate.
**The maintainer confirmed the target on 2026-12-05** (the windowed `-lm dio` path and nowhere else) and ruled that
nothing is cut or applied until the campaign's investigations conclude — so this entry moves no `patches/` byte; the
target is recorded in `wip/host-memory-unification/PROGRESS.md` and the README's §7.




## 261205.004 (r434) -- issue #435: the GTT store's fit check counted the FILE, so a Qwen4 split's on-demand PLE shard refused a 30 GiB APU; and `MOE_EXPERT_GTT=0` now removes the store's brakes

**The report.**  GitHub issue #435 (`@wouldntyouknow`): Ryzen 9 7940HS / Radeon 780M (**gfx1103**, built from source
with `-DGPU_TARGETS=gfx1103`), 30 GiB RAM on a UMA box (512 MiB carve-out, 26 GiB GTT), ROCm 10.2, `ulimit -l` at the
distro default of **8 MiB**, release **r432**.  Qwen4-35B-A3B split in two: shard 1 is the model (881 tensors,
14.16 GiB), shard 2 is `per_layer_token_embd.weight` alone (10.73 GiB).  `llama-cli -ngl 99 -lzm on -fa on -c 4096
-p "The capital of France is" -n 20 --seed 42 --temp 0` dies at load: `GTT expert store: this model cannot run with an
unlocked store` with **weights 25485.3 MiB**, MemAvailable 20062.1 MiB, the 90 % ceiling 18055.9 MiB, **shortfall
7429.4 MiB**, RLIMIT_MEMLOCK 8.0 MiB.  `MOE_EXPERT_GTT=0 MOE_EXPERT_GTT_MLOCK=0` only moves it to the *next*
refusal (`this model's weights ... do not fit in RAM ... streaming is not available here`).  Upstream Vulkan loads
the same files in ~14.7 GiB of GTT with ~0.6 GiB of the PLE shard resident.  They also sent the diagnosis and a
working local fix: `plan_gtt_expert_store` sums every tensor in `weights_map`, the `TENSOR_READ_LAZY` PLE table
included, and `MOE_EXPERT_GTT=0` is only consulted after the lock policy has already thrown.  Their numbers with the
fix (gfx1103, `llama-bench -lzm on -fa 1`, 3 reps, against upstream Vulkan b12977): **pp512 469 vs 345, pp2048 500 vs
357, tg128 28.1 vs 24.7**, seeded output identical.

**Reproduced here, exactly.**  This box is gfx1151 (Strix Halo, 123 GiB), so the reporter's ceiling was reproduced
rather than the box: a bind-mounted `/proc/meminfo` with `MemAvailable` = 26 GiB inside a mount namespace, plus
`ulimit -l 8192`, and the same model (Qwen4-35B-A3B **UD-IQ4_NL**: shard 1 20.1 GiB, shard 2 the 10.73 GiB PLE
table).  Pre-fix, **both** report paths fire: the lock policy reads `weights 31558.1 MiB`, ceiling 23961.6 MiB,
`shortfall 7596.5 MiB`, and with the store switched off the streaming check refuses with the wrong advice
(`-lme` was not given, which the operator would have passed).  Post-fix the same binary reports **20005.1 MiB
resident of 23961.6 MiB** with `(of which 10986.6 MiB is read on demand ... and is NOT resident)`, declines the store
(the correct branch: the model fits, so the tier is an optimisation) and runs.  The 566.4 MiB between the old and new
resident total is `blk.40.*`, an in-file MTP/nextn head the default load skips.

**The fix, in two halves plus one found on the way.**

1. **The fit arithmetic counts what a load makes RESIDENT, not the file** (block `0012`'s loader, consumed by block
   `0015`'s plan).  `weights_resident_bytes()` asks a mode cascade that `lazy_read::add()` shares (`whole_gate`), so
   the plan that decides what stays resident and the load that decides what to read row by row cannot drift: `on`/`auto`
   charge a `TENSOR_READ_LAZY` table 0 (its rows come from the read-only model mapping, i.e. reclaimable page cache),
   the managed reader charges its `LLAMA_LAZY_BUF_MB` buffer, and `off`/`mlock`/`mlockr` charge the whole table
   because they make it resident (measured: at the same ceiling both read 30991.7 MiB and still refuse, which is
   correct, because 30.9 GiB really cannot fit 23.96 GiB).  The arch is asked, not the name: gemma3n builds the same
   `per_layer_token_embd.weight` as a whole resident table, so a name-only test would UNDER-count it, the dangerous
   direction; a marking the predicate does not know is counted as resident with one warning.  The excluded bytes are
   printed on the decline/refusal lines, which is what makes the arithmetic checkable from a log.
2. **`MOE_EXPERT_GTT=0` removes every brake the STORE adds** (kept after asking: the maintainer's call was to keep
   this half).  It was read only at the store's open, so it could not avoid a lock-policy refusal that fires first.
   It is now read at the top of the plan and removes the sizing, the lock policy and the arena.  It does **not**
   remove the over-commit refusal for a model whose resident weights do not fit and that has nowhere to stream from
   (that guard is not a property of the store: 2026-10-19 measured 121 GiB resident + 13 GiB swap on a 123 GiB box),
   and that refusal now names the switch instead of advising `-lme`.
3. **An in-file MTP/nextn head the load does not ask for is not charged either** (same class, found while reading the
   same loop): with `load_mtp` false and a trunk present, `blk.<n_layer>` and up are `TENSOR_SKIP`.  Guarded on a
   trunk existing, because a STANDALONE drafter file is all head and excluding the only tensors a file has would
   switch the fit check off.

**Exactness.**  Same-seed greedy text, `prompts/code-python.txt`, `-n 32`: **`651 chars sha=0a6147fd1039`** on the
ceiling arm (`-lzm on`), the `off` arm, the `MOE_EXPERT_GTT=0 MOE_EXPERT_GTT_MLOCK=0` arm, the unconstrained arm, and
the **r433 build** at full memory.  The dense anchor `Qwen3.5-4B Q8_0` reads **`1c5d32ac537d`**, unchanged.  The lazy
arm's gate text is `610 chars sha=dd4c2604de5c` and `lazyon == lazyoff`.

**Release r434** -- `v18-81a22ceb7-r434`, base `81a22ceb7` (unchanged, no re-base), official blocks **18** + temporary
`0300`/`0301` = 20 default, tree `8e669436875a9991269306d41a8c49345b6d9dcb`, tip `79a21bc99`.  Two amendments inside
existing blocks (`0012`, `0015`), so a consumer's apply order does not change and no block was added or renumbered.
The optional artifacts were **not** re-cut (neither touches `llama-model-loader.*` or `llama-expert-gtt.cpp`), so
their sha256 is unchanged while the trees they produce move with the default tree: `0100` alone `2553b43ec`, `0101`
alone `5a0fc0110`, cumulative `81777b081f20e89b8976fa038990fc3266beaa36`, all re-derived by `validate-set.sh` check 8
and built by gate 47.

**Gates (this box, gfx1151 Strix Halo, ROCm 10.2).**

| gate | result |
|---|---|
| `scripts/gate-uma-experts.sh` (the change's gate) | **PASS 60/60, 0 failures** -- every arm one text `575 chars sha=4f29f1e4a4d6`, `ram` (123.4 GiB of weights, `-lme 60`) completes `570 chars sha=4cc5ad1b40a4`, `nolme` refuses; the new `lazyon`/`lazyoff` pair reads 20005.1 MiB resident with a 10986.6 MiB on-demand note against `lazyoff`'s 30991.7 MiB (the sum matches to the printed digit), one text; the pre-fix binary fails the three arithmetic checks (it prints no note at all) |
| the issue's own arms (26 GiB ceiling, 8 MiB lock) | **both pre-fix refusals reproduced** (`weights 31558.1 MiB`, `shortfall 7596.5 MiB`; then the streaming check with the `-lme` advice), **both arms run on the fixed build** with text `0a6147fd1039`; `-lzm off`/`mlock` still refuse at that ceiling, which is the correct answer, and so does `-lzm auto`, which
resolves to `off` on an iGPU under the default `--load-mode auto` (it reads 30991.7 MiB) -- the exclusion is
what the mode really does, not what the operator typed |
| `scripts/gate-prefill-logits.sh` | **PASS**: mean KLD **0.000000**, same-top-p **99.990 %** (base `rocm-10.2.0-gfx1151`, candidate build `79a21bc99`) |
| `scripts/validate-set.sh` | **PASS** -- strict fresh-tarball apply of 20 default + 2 optional patches, tree `8e6694368`, optional trees re-derived, Windows portability 2131 files, credit 38 handles / 78 rows / **0 debt**, rung file sets **0 unexplained** (files 2171, defines 217, envs 563, options 13 -- all unchanged), system-header closure OK, tree hygiene OK, closure **0 violations** |
| `scripts/check-gen-docs.sh` | **PASS** (`llama-gen-docs`, tip `79a21bc99`; no option added, so the three generated docs do not move) |
| `scripts/check-shlib-symbols.sh` | **PASS** (24 libraries in `build-rocm/bin`, every symbol resolved) |
| the `all` build at the tip | **PASS** |
| `scripts/check-gpu-faults.sh` | clean (run by the UMA gate over its own arms, and by the prefill-logit gate) |

Not run this release, with the reason: the MTP four-axis protocol (no decode kernel, fusion or speculator moved; the
paths this change can reach are the two refusals, and every arm's text is identical), `check-offline-tests.sh` (no
option added or reordered in `common/arg.cpp` and no upstream runtime policy replaced), the per-block build walker (a
bisect tool), and `gate-host-pool.sh` (the discrete tier's plan is untouched: `host_experts_total_bytes` is built from
the `exps` tensors only and has no fit-total comparison).

**Named, not fixed: the `--fit` pass still charges the PLE table in full.**  The fit's own model measurement is a
`no_alloc` probe load, where the marked table is created under the lazy reader's CPU buffer type and therefore reads
as its full 10.7 GiB in the fit's host row.  That estimate is **conservative** (it can only make the fit decline to
expand something it could have), it lands in the host row rather than the device row, and it moved no decision on the
reporter's shape: with `-ngl`/`-c` unset at the same ceiling the fit projects 43928 MiB against 121465 MiB free and
changes nothing.  Fixing it means exposing per-tensor residency to `common/fit.cpp`, which is a design change, not a
rider on a bug fix.

**Found and fixed while publishing (`.github/workflows/release.yml`).**  Two defects in the release packaging, both
older than this release and neither visible in CI's own green:
(a) `patches.tar.gz` carried `patches/` only while `SHA256SUMS` also listed `optional/*/01xx-*.patch`, so a
consumer's `sha256sum -c SHA256SUMS` on an extracted tarball reported two "No such file" failures, i.e. a broken
release by the only check it ships; the tarball now carries `optional/` and the assemble step verifies its own
`SHA256SUMS` before the upload, so a listed-but-unpacked artifact fails the release instead of the consumer;
(b) the release note's block line was hand-written and still said "plus the temporary block `0300`" fourteen releases
after `0301` joined the default apply (at r420), which made the note disagree with `N_DEFAULT`; the temporary blocks
are derived from `patches/03xx-*.patch` now.  r434's own assets were regenerated with the fixed recipe and re-uploaded
(`patches.tar.gz`, `SHA256SUMS`) and its note corrected, then re-verified from a fresh download: 24/24 checksums OK
and every patch's sha256 equal to `release.json`'s recorded value.  The workflow fix itself takes effect on the next
tag (a tag's workflow is read from the tagged tree).

**Container images.**  Built and pushed off-host by the `radiance` watcher (it polled the tag at 09:50 and reported
`pushed` at 09:54, ROCm 10.2, the one `full` image); `scripts/build-containers.sh --verify-only` reads **PRESENT for
all six tags** (`full-rocm-10.2`, `rocm-10.2`, `latest` and their base/release forms), every one of them
`sha256:932fb37c561b`, i.e. the moving tags carry THIS release and not r433's digest.

**Closed.**  The reporter was answered on the issue with the numbers above (including the `-lzm auto` caveat)
once r434 was tagged and the fork branch re-pushed, and #435 was closed as completed.

**Credit** `CONTRIBUTORS.md`: @wouldntyouknow, blocks `0012`/`0015`, issue #435, `register` (the layer-block form;
`patches/README.md`'s block notes carry the issue, which is what `check-credit.sh` checks).

**Re-cut artefacts.**  `patches/` (all 20 re-exported; `0012` and `0015` changed content, the other eighteen differ
only in their `From <sha>` line), `rdna-boosts-all.patch`, `release.json`.  Two rebase conflicts, both the same
one-line comment `0016` contributes to `llama-model-loader.h`'s `private:` block, resolved by keeping it beside the
new `whole_t` enum; the re-cut tree was then checked byte-for-byte against the tree the gates ran on
(`8e6694368` before and after).

## 261205.003 (no release) -- the Windows small-copy tax is a PLATFORM cost, not a portable one: nothing ships, the regime and the host-memory shape go to the `host-memory-unification` campaign

**The report.**  GitHub issue #434 (`@Radu0120`): r421, native Windows HIP (TheRock 10.3), RX 7900 XTX / gfx1100,
Qwen4-35B-A3B UD-IQ4_XS on one card, the stock `--n-cpu-moe N` path.  Per decoded token, per CPU-expert layer, two small
D2H copies feed the CPU split and one small H2D returns its output, and on Windows HIP every small copy pays ~40-70 us
of copy-engine handoff on top of the stream round trip: their micro-bench of one CPU-layer round trip reads 331 us with
DMA copies, 245 us with the copies done by a KERNEL through a pinned host range's device alias, and 232 us with no
transfer at all.  Their patch is two opt-in knobs, 183 lines over two files: `GGML_CUDA_ZC` (small copies through the
alias as a kernel) and `GGML_SCHED_FASTXFER` (skip 0-byte split inputs; fence async host-read inputs with an event
instead of a full backend sync; batch a CPU split's D2H inputs and sync once), +9 % decode at `-ncmoe 3` on 32k and
+6 % at `-ncmoe 0` with a draft, text byte-identical in every arm.  *(The `-ncmoe` figures in this paragraph are
**superseded** by the reporter's follow-up comment, `261205.007`: his launcher had re-sized the expert offload, so the
arms he believed were at 0 ran at 5 and 2, and at a real 0 the pair gains +4.0 %.)*

**What reproduces here, and what does not.**  The reporter's diagnosis is right and its *shape* is not the one their
patch names (`INVARIANTS.md`'s `no release` entry of this date has the table and the pins; gfx1201 / ROCm 10.2.0, 1 x R9700, 2026-12-05):

1. **The handoff does not reproduce on Linux.**  The same round trip is 28.8 us (DMA) / 32.0 us (kernel) / 27.9 us (no
   transfer) at 4 KiB, so the marginal transfer cost is 0.98 us with DMA and 4.14 us with a kernel copy, and two
   enqueued copies cost 5.9 us against 11.7 us.  Porting the `GGML_CUDA_ZC` arm would therefore be a ~4x regression on
   the copy it accelerates, on every Linux arm the delivery validates.  `GGML_CUDA_ZC`'s H2D half already ships in the
   delivery and has since the async-input ring: a pinned ring, its device alias, and ONE batch copy kernel for up to 64
   uploads (`ggml_cuda_ain_batch_kernel`, `GGML_CUDA_ASYNC_INPUT_BATCH`, default on) is the same trick in its batched
   form.  The reporter's box is the one to ask whether that path arms there at all (`-lv 4` prints `device ring:
   batched graph-input uploads on` when `cudaHostGetDevicePointer` works).
2. **The shape does transfer, and it is the campaign's.**  16 KiB, same box: a D2H into pinned host memory is 20.6 us
   against 31.9 us into pageable (`malloc`) host memory, and 16 copies batched into pinned slots behind one sync are
   5.0 us each.  That is `wip/host-memory-unification`'s lever in its latency-bound regime, and the campaign's §1 census
   had no row for it: `ggml_backend_cuda_get_tensor_async` is a bare `cudaMemcpyAsync` with no bounce and no residency
   rule, the one site where a pageable destination is the default, while its synchronous neighbours have bounced
   through the pin chunk since `GGML_CUDA_BOUNCE_MIN`.
3. **Their scheduler bits are measurable here and are not worth an ordering change at r432.**  The 0-byte inputs are
   real (33 in a 32-token `-ncmoe 8` decode).  The full backend synchronize is real too and bigger than expected: 2 per
   decoded token, 133 of them and 539 ms of host time across a 64-token decode, because our async-upload ring
   snapshots a host source at issue and nothing in the backend interface can say so, so the scheduler is right to be
   conservative.  Removing the drain was implemented and measured: **0.0 % end to end** (tg128 105.39 +- 0.43 against
   105.42 +- 0.58 t/s, pp512 4871 +- 213 against 4915 +- 197) because the GPU is the limit and the host waits elsewhere.
   A full-stream drain removed for a host that then waits on the same GPU is not a fix, and an ordering change in the
   hottest scheduler path is not worth a 0.0 % arm on this box.  It is recorded as the campaign's U7, where the ring
   is being re-shaped and the contract has to survive.

**Decision (the maintainer, 2026-12-05):** the campaign is the fix and it is already planned; nothing from issue #434
enters `patches/` at this point.  What the issue changes is the campaign, not the delivery: `wip/host-memory-unification/`
gains a second regime (latency-bound small copies, with the table above), a census row and a rung (**U7**) for the D2H
read direction, the platform axis (a Windows conclusion does not transfer, and the two Windows boxes we can reach are
how an arm gets measured there), and the ring's **snapshot-at-issue** contract as a constraint on U1.  The reporter's
patch stays Windows-local; if they attach the diff it becomes a `beta/` candidate for those two boxes (never in the
default apply), not a block.  `wip/CAMPAIGNS.md`'s row and `CONTRIBUTORS.md` are updated, and no `release.json` field
moves: this entry is documents only.  It was cut on the r432 tree and pushed after the r433 release above (which a
second host cut from the same r432 base for the KV-type campaign), so its r432-era statements hold; it claims **no
revision tag**, because nothing in the delivery moved and a revision number must not be spent on documents.  Its
engineering record is `INVARIANTS.md`'s `no release` entry of the same date.

**Owed.**  U7 in the campaign (the read direction's shape policy and the contract's interface statement); a reply to
the reporter with the numbers above and the campaign pointer; and, if they attach the diff, a `beta/` staging pass.

## 261205.002 (r433) -- the FA pair set is cut to the types that earn a pair: q4_1 and q5_0 dropped on a size/speed/quality measurement, and the band's fetch-ahead cannot rescue iq4_nl (REFUTED)

**Why.**  The delivery had compiled **nine** diagonal `GGML_CUDA_FA_QUANTS` pairs since r404 (and the container
five) -- chosen on the image's size budget and on issue #412's depth-loss alarm, never on a measurement of the
*types themselves*.  This entry settles it with one: bytes, decode speed at depth, and logit divergence per KV
cache type, on this box (`benchmarks/2026-12-05-kv-type-size-speed-quality.md` carries the tables and the
protocols).

**What was measured** (Qwen3.5-4B Q8_0 / wikitext, 16,374 scored tokens, mean KLD against a `-ctk f16` base of
the same build, at two cache depths; 27B Q4_K_M on 2 x R9700 `-sm tensor` for speed):

| type | bpw | mean KLD @2k | @16k | tg128 @d98304 |
|---|---:|---:|---:|---:|
| q8_0 | 8.5 | 0.000772 | 0.000920 | **27.73** |
| q5_1 | 6.0 | 0.002067 | 0.002779 | 26.60 |
| iq4_nl | 4.5 | 0.005893 | 0.007427 | 25.22 |
| q4_1 | 5.0 | -- | 0.009983 | 27.49 |
| q5_0 | 5.5 | -- | 0.005957 | 25.98 |
| q4_0 | 4.5 | 0.006136 | 0.011377 | 27.43 |
| f16 | 16 | 0 | 0 | 25.04 |

Three findings drove the cut: (1) divergence **compounds with depth and faster for the coarser types**
(q4_0 +85 % from 2k to 16k, iq4_nl +26 %, q8_0 +19 %); (2) **iq4_nl beats q4_0 at identical size** and the gap
widens with depth (+35 % at 16k), so the 4.5-bpw choice is a quality choice, not a wash; (3) **q4_1 and q5_0 are
dominated** -- q4_1 carries 11 % more KV than iq4_nl for a 34 % higher KLD at the same speed, q5_0 is beaten by
q5_1 on size, quality *and* 2.4 % decode.  PPL was tried first and is noise-limited at this class (+-0.18 at 65k
tokens); it mis-ranked iq4_nl, and the KLD is the number that stands (`INVARIANTS.md` r433).

**The refuted follow-up.**  `archive/work/fa-band-fetch-ahead-quant/` tested whether iq4_nl's -8 % decode at 98k
was a missing kernel variant (the band's `fetch-ahead` was instantiated for q8_0 only).  Prototype: a pair
predicate replacing the hard-coded `Q8_0` in `fattn-mma-f16.cuh` plus 3 iq4_nl TUs, symbols verified in the
`.so`.  Result **+1.1 %** (25.46 +- 0.01 against 25.18 +- 0.02, interleaved `-r 5`, text byte-identical,
prefill flat): the variant hides DRAM latency for raw K/V bytes, so it pays where rows are large (q8_0 272 B,
~13 %) and not where the kernel is dequant-bound (144 B, ~1 %).  Reverted; closing that gap needs a cheaper
iq4_nl dequant, not a variant toggle.

**The change.**  Block `0000` (`ggml/CMakeLists.txt`'s default) is now the **seven** pairs
`q4_0-q4_0;q5_1-q5_1;q8_0-q8_0;bf16-bf16;f16-f16;iq4_nl-iq4_nl;f8_e4m3-f8_e4m3`, with the reason in a comment
beside it; block `0017` re-adds the matching `docs/build.md` row.  Both dropped pairs keep every instance TU in
the tree (`-DGGML_CUDA_FA_QUANTS=q4_1-q4_1` restores them) and degrade to the documented F16-staging fallback
with a one-time warning -- verified: a `-ctk q4_1 -ctv q4_1` run prints the tile dispatcher's warning at `-lv 2`
and generates normally.  The image's five-pair set is unchanged (`CONTAINERS.md`, `.devops/rdna-rocm.Dockerfile`
comments updated to the new source set).  The r404 rule stands and is why the cut stops at two.

**Trap hit and recorded.**  The first export was cut from a `~/llama.cpp` chain still at r431 (the box had been
measuring on it while `main` moved to r432), so it silently dropped r432's block-0010 amendment -- `HC_UP_FUSE_K1`,
`HC_UP_ROWS8`, `GGML_CUDA_HC_UP_CENSUS` and 8 lines of its `test-backend-ops.cpp` hunk -- while the tree check
passed, because canonical apply and working chain agreed with each other.  **Gate 38 (`check-rung-file-sets.py`)
was the only thing that saw it** (`3 LOSS + 1 SHRUNK`); the chain was rebuilt from the current `patches/` at the
base and the cut redone.  `INVARIANTS.md` r433 item 8.

**Build cost** (gfx1201-only, same box/command set): **220 -> 172** FA template TUs, **363 -> 315** `ggml-cuda`
TUs, `libggml-hip.so` **641.0 -> 505.6 MB** (401.9 MB at the image's five), a clean `~/bin/build-llama-rocm`
7m47s / 118 min CPU.  The per-pair defines are target-global, so any change to the set invalidates ccache for
the whole backend -- a set decision is made once, not iterated.

**Verification.**  `release.json` regenerated (`v18-81a22ceb7-r433`, tip `22fef3835`, tree
`f7786681a90d0de15eac29d181be97a82e4645a6`, optional tree `addb58c2099969ca1371bdcda70a37b3c08117c5`);
`scripts/validate-set.sh` green (both optional artifacts still apply strictly on the new tree with their
sha256 unchanged, and check 8 re-verified their new trees); `scripts/check-rung-file-sets.py` 0 unexplained
(217 defines, 563 envs, 13 options preserved); block closure CLOSED; `check-shlib-symbols.sh` OK on all 16
libraries of the new build.


## 261205.001 (r432) -- issue #433: the qwen4exp fused up+collapse path takes low rank 256, and combine→mixer steps over weight VIEW nodes -- +13.0 % gfx1100, +7.4 % gfx1201, +5.4 % gfx1151 decode

**The contribution.**  `@mrkucuk` filed issue #433 with both halves as one patch against r423, already bit-exact on
their box (a W7800, gfx1100, ROCm 7.14): 32 unit cases, 1k/32k teacher-forced logits at 1- and 4-token batches with
graphs on and off, six greedy server texts plain and MTP2, a 500k-token haystack, and the Flash-Next/Qwen3.8
controls.  Their reading was that the patch is arch-generic, not a W7800 fix, and it is: the kernels are plain ALU
code on `QI8_0`/`VDR` constants that no arch overrides.

1. **The quantize-once up path admitted low rank 320 only.**  `hc_mix_up_collapse_q8`, its preload gate and the
   pre-quantized `v` all required `blocks_up == 10` (Flash-Next's 320).  Qwen4-35B-A3B is 256, i.e. `blocks_up == 8`
   and `calc_rpb(8) == 8` (`QI8_0` is 8, so `n_groups = 8*32*2/8 = 64`), so its 81 mixers per decode token took the
   generic `hc_mix_up_silu_dot<8, 8>` plus a separate collapse launch.  The rpb-8 row is reduced one warp per row with
   `lane = 4*kblock + phase` — the same tree as the rpb-16 reference blocks of `hc_mix_up_collapse_q8` (items
   `8*warp + g` and `8*warp + g + 64` map to rows `warp` and `warp + 8`) — so templating that kernel on `(BPR, MAXI)`
   and instantiating 8/2 is bit-identical, and `hc_mix_up_collapse_q8_rows8` (one `(row, phase)` per thread, the
   butterfly's g-levels in registers, two lane xors for the phase levels) takes the 320 kernel's place at 256.
   `GGML_CUDA_HC_UP_PRELOAD=0` stands the shape down; `GGML_CUDA_HC_UP_ROWS=0` selects the templated kernel.
2. **`ggml_cuda_hc_combine_mix_try_fuse` looked only at `nodes[i + 1]`.**  A post-#31028 GGUF stores
   `[hc_down | hc_inject]` as ONE tensor and `qwen4exp.cpp` slices it with two `ggml_view_2d`, so those VIEW nodes sit
   between HC_COMBINE and HC_MIX and only the head mixer fused: **1 of 80** combines per token.  The matcher steps over
   `ggml_cuda_is_view_or_noop()` non-empty nodes — the idiom `hyperconn.cu`/`gated_delta_net.cu` already use — and
   returns `k - i`, so the bit-identical `hc_mix_combine_rms_gamma_q8` serves **79 of 80**.
   `GGML_CUDA_FUSE_HC_COMBINE_MIX=0` still disables it.

Folded into **block `0010`** as one amendment (no new block, no renumbering, the maintainer's rule).  Block `0010` owns
`hc-mix.cu` and already touches `tests/test-backend-ops.cpp`, so the new op cases go there too.

**What the review added (all in the amendment).**  (a) **The `-DGGML_HIP_WARP_REDUCE_UPSTREAM` fallback**, which the
report itself names as the one condition `rows8` (and, latently, the 320 `rows`) does not survive: both keep the
butterfly in registers, i.e. the offsets 16,8,4,2,1 order of the RDNA DPP arm and the plain `__shfl_xor` fallback,
while that arm applies 1,2,4,8,16 and moves the last bits.  A build with it now takes the reference-block emulation
(which calls `warp_reduce_sum<32>`, i.e. whatever arm is compiled) instead of relying on a comment.  (b) **An
up-kernel census**, `GGML_CUDA_HC_UP_CENSUS=1` (INFO, `-lv 4`, one line per `(up kernel, n_tokens)`): every up kernel
this op can pick is bit-identical to the generic one, so an admission that silently stops matching reads the same
text — that is exactly how the shape went unexercised in the first place — and a bench delta is not reproducible
enough to be the oracle.  (c) **The op oracle at the shape**: `test-backend-ops` gains `2048/4/256` `HC_MIX` and
`HC_COMBINE_MIX` cases (40/40 and 18/18 now, from 30/30 and 13/13), so the new instantiation is graded against the CPU
reference by somebody other than the reporter.  (d) **`gate-hc-fusions.sh` gains the census arms** — the default must
name the class's own kernel (`up=lowrank256-rows8` at 256, `up=band320-fused` at 320) and the
`GGML_CUDA_HC_UP_PRELOAD=0` control must read the generic path with no fused line, graded against the file's own
`lowrank:` line (the `--types` helper now prints it) so a file with neither low rank reports instead of passing
vacuously.

**Exactness, re-measured here.**  Same-seed greedy text is **byte-identical to the r431 build in every arm** on all
three arches: gfx1201 3× `-sm tensor` on Qwen4-35B-A3B **Q8_0** (merged layout) `325 chars sha=ff201093826f` for plain, in-model
`draft-mtp` at n2 and n7, `PRELOAD=0`, `UP_ROWS=0`, `FUSE_HC_COMBINE_MIX=0` and `HC_UP_FUSE=0`; a 5.3k-token prompt
`218 chars sha=23ba4df84d86` for the default and all three kill switches; gfx1100 on **UD-IQ4_NL** `333 chars
sha=fbcf169a7d57` for plain, in-model MTP n7, an external `-md` MTP head, and the same three switches; gfx1151 on
the same **Q8_0** file `331 chars sha=356f123cd26e` for plain, in-model MTP n7, an external head and all three
switches.  **Draft
acceptance is identical to the last digit** (`0.19101 (17 accepted / 89 generated)`, `mean len 2.21`, per-position
`(0.786, 0.214, 0.071, 0.071, 0.071)` on both builds) — the cheapest proof that the whole verify band 1..8 is
unchanged.  The census proves each kernel really ran (`lowrank256-rows8` at nt 1,2,3,4,5,7,8; `lowrank256-emulated`
with `UP_ROWS=0`; `silu-dot-generic` with `PRELOAD=0`).

**Speed (interleaved, 3 rounds, `-r 5` (`-r 3` on gfx1151); the control is the same binary with both switches off).**  `tg128`, medians;
A = default, B = `GGML_CUDA_HC_UP_PRELOAD=0` (matcher only), C = B plus `GGML_CUDA_FUSE_HC_COMBINE_MIX=0` (pre-r432):

| box / shape | depth | A | B | C | A vs C |
|---|---:|---:|---:|---:|---:|
| gfx1100 7900 XTX, UD-IQ4_NL `-ncmoe 39` | 0 | **120.66** | 109.67 | 106.74 | **+13.0 %** |
| gfx1100 | 16384 | **104.52** | 95.46 | 93.98 | **+11.2 %** |
| gfx1201 3×, Q8_0 `-sm tensor` | 0 | **93.05** | 88.75 | 86.65 | **+7.4 %** |
| gfx1201 3× | 32768 | **82.23** | 78.31 | 76.60 | **+7.3 %** |
| gfx1151 Strix Halo, Q8_0 | 0 | **48.35** | 46.38 | 45.86 | **+5.4 %** |
| gfx1151 | 8192 | **46.35** | 44.57 | 44.09 | **+5.1 %** |

The matcher is +2.7 %/+1.6 % (gfx1100), +2.4 %/+2.2 % (gfx1201) and +1.1 %/+1.1 % (gfx1151) of it, the
low-rank-256 up path the rest.  Round spreads are under 0.5 % (gfx1100 A 118.53/120.66/120.72 and
104.05/104.52/104.75 against C 106.61/106.74/106.86 and 94.63/93.77/93.98; gfx1151 A 48.35/48.33/48.38 and
46.35/46.35/46.36 against C 45.86/45.85/45.89 and 44.07/44.09/44.09).  Rule 5's batched arm
(`-npl 1,4,8`, `-npp 512 -ntg 32`, 3 GPU `-sm tensor`): TG **60.70 / 244.53 / 390.41** against the control's
**57.65 / 212.00 / 313.62** (+5.3 / +15.3 / +24.5 %) with prefill flat (757/2915/3069 vs 768/2915/3061).  The report's +12-18 %/+11 % on a single W7800/Q8_0 is the same class on a device count where the
mixers are a larger share of the step.  Prefill is untouched by construction (both halves serve at most 8 tokens) and
the release's prefill-logit point is bit-identical.

**Release r432** — `v18-81a22ceb7-r432`, base `81a22ceb7` (unchanged, no re-base), official blocks **18** + temporary
`0300`/`0301` = 20 default, tree `28abd80ee9c95c471284a6da8269950f87ba7558`, tip `3067bb442`.  One amendment inside an
existing block, so a consumer's apply order does not change.  The optional artifacts were **not** re-cut (r432 touches
neither one's files): both still apply strictly on the new tree, so their sha256 is unchanged and only the producing
trees move -- `0100` alone `12840d042`, `0101` alone `28324352b`, cumulative `f5d2d671f`, all re-derived by
`validate-set.sh` check 8 and the cumulative tree built by gate 47.  **The container images were built off-host by
the worker** (`radiance`), and `scripts/build-containers.sh --verify-only` reads `PRESENT` for all six tags
(`full-rocm-10.2`, `rocm-10.2`, `latest` and their base/release forms), every one of them `sha256:a051ebff34bf`, i.e.
the moving tags carry THIS release.  Tier 1 CI is green on the tag (both the Validate and Release workflows).

**Gates (this box, gfx1201, ROCm 10.2, unless a box is named).**

| gate | result |
|---|---|
| `scripts/gate-hc-fusions.sh` (the change's gate) | **PASS on all three arches** -- gfx1201 (3 devices `-sm tensor`) `426 05c06ce6270b`, gfx1100 (1 device `-ncmoe 39`) `480 0b9ea5e9d394`, gfx1151 (1 device) `436 ee06dbd93f92`; every hard arm one text per box, the default == an explicit state, the numeric arms at their documented separation; census `up=lowrank256-rows8` + `up=silu-dot-generic` on the control on each; no GPU fault |
| `scripts/gate-hc-fusions.sh` on **Flash-Next** (`lowrank: 320`, 3 devices `-sm tensor`) | **PASS with the recorded anchors** (`fusedmixer/meta`), i.e. the 320 class and the band path are bit-identical to r431; census `up=band320-fused` |
| `test-backend-ops -o HC_MIX / HC_COMBINE / HC_COMBINE_MIX` | **40/40, 20/20, 18/18** on gfx1201, gfx1100 **and** gfx1151 (was 30/30, 20/20, 13/13 before the new shape cases) |
| `scripts/validate-set.sh` | **PASS** -- strict fresh-tarball apply, 20 default + 2 optional patches, optional trees re-derived and verified, Windows portability 2131 files, credit 37 handles / 76 rows / 0 debt, rung file sets **0 unexplained** (files 2164→2171, defines 214→217, envs 562→563 = the new census variable), system-header closure OK, tree hygiene OK, closure **0 violations** |
| `scripts/gate-prefill-logits.sh` | **PASS**: mean KLD 0.000000, same-top-p 100.000 % |
| `scripts/gate-optional-build.sh` (47) | **PASS** -- cumulative optional tree `f5d2d671f`, `all` target, 22 s (`0100`/`0101` apply strictly on the new tree, so their sha256 is unchanged) |
| `scripts/check-shlib-symbols.sh` | **PASS** (16 libraries, every symbol resolved) |
| `scripts/check-gen-docs.sh` | **PASS** (`llama-gen-docs`, tip `3067bb442`) |
| the `all` build at the tip | **PASS** |
| coherence, dense non-HC model | Qwen3.5-4B Q8_0 reads **`7e6229b260f6`** on 1 device and on 3 devices `-sm tensor`, the anchor recorded since r361 |
| `llama-batched-bench -npl 1,4,8` | TG +5.3 / +15.3 / +24.5 %, prefill flat (see the speed table) |
| `scripts/check-gpu-faults.sh` | clean (run by all three gate-hc-fusions runs, the 320 run and the prefill-logit gate over their own arms) |

Not re-run this release, with the reason: the MTP four-axis protocol (every arm is bit-identical by construction --
the census proves the same kernel runs, the text is unchanged on all three arches, and the draft-acceptance counts are
identical to the last digit, which is the verify band's own oracle), `check-offline-tests.sh` (no option added or
reordered in `common/arg.cpp` and no upstream runtime policy replaced), and the per-block build walker (a bisect
tool).  gfx1151 was **measured, not assumed**: the Q8_0 file runs there, the change is +5.4 %/+5.1 %, its census fires,
and its op oracles and its gate run pass -- which is also what confirms the report's reading that the patch is
arch-generic (plain ALU code over `QI8_0`/`VDR` constants, no arch branch).

**Not done, deliberately: a keep-at-Q8_0 rule for qwen4exp `hc_*` in `llama-quant.cpp`.**  The report notes that a plain
`Q4_K_M` requant would quantize the `hc_attn_*` tensors with the rest, which puts the file in the gate's CHAIN mixer
class and makes both fused paths unreachable (unsloth's UD recipes keep them at Q8_0; `llama-quant` has no `qwen4exp`
rule).  That changes what `llama-quantize` produces for every qwen4exp file and adds ~0.6 % of params at Q8_0, so it
needs its own re-quantized validation and the maintainer's call -- not a silent rider on a bug-fix release.

**Credit** `CONTRIBUTORS.md`: @mrkucuk, block `0010`, issue #433, `register` (the layer-block form; the block message
names them and `patches/README.md`'s block note carries the PR/issue, which is what `check-credit.sh` checks).

**Re-cut artefacts.**  `patches/` (all 20 re-exported; only `0010` changed content -- the other nine differ in their
`From`/index lines), `rdna-boosts-all.patch`, `release.json` (`.tree 28abd80ee`, `.tip` below, optional trees
re-derived), `patches/README.md` block `0010`, `CONTRIBUTORS.md`, `INVARIANTS.md` r432, `DIAGNOSTIC.md` §7.7 (the
census + the widened `UP_ROWS`/`UP_PRELOAD` rows), `ENVIRONMENT.md` §7.7, `MANIFESTS.md` gate row, `AGENTS.md`'s gate
table, `scripts/README.md`, `scripts/gate-hc-fusions.sh`, both optional READMEs, and
`benchmarks/2026-12-05-hc-lowrank256.md`.

---

## Archive index — days before today

| day | entries | ids | file |
|---:|---:|---|---|
| 2026-12-04 | 17 | `261204.001-261204.017` | [`WORKLOG-20261204.md`](archive/worklog/WORKLOG-20261204.md) |
| 2026-12-03 | 16 | `261203.001-261203.016` | [`WORKLOG-20261203.md`](archive/worklog/WORKLOG-20261203.md) |
| 2026-12-02 | 20 | `261202.001-261202.020` | [`WORKLOG-20261202.md`](archive/worklog/WORKLOG-20261202.md) |
| 2026-12-01 | 11 | `261201.001-261201.010` | [`WORKLOG-20261201.md`](archive/worklog/WORKLOG-20261201.md) |
| 2026-11-30 | 27 | `261130.001-261130.040` | [`WORKLOG-20261130.md`](archive/worklog/WORKLOG-20261130.md) |
| 2026-11-29 | 41 | `261129.001-261129.040` | [`WORKLOG-20261129.md`](archive/worklog/WORKLOG-20261129.md) |
| 2026-11-28 | 23 | `261128.001-261128.023` | [`WORKLOG-20261128.md`](archive/worklog/WORKLOG-20261128.md) |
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
