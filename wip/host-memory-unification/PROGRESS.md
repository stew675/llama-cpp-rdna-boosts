# `host-memory-unification` — dated progress record

The campaign's premise, scope and work items are in [`README.md`](README.md).  This file is the dated record
(newest first) of what was actually built and measured.  Nothing here is in `patches/`; every arm is a wip arm on
its own fork branch (see *Branches* below).

Revision track: `-wip`, its own (`AGENTS.md` → *Revisions*).  A delivery revision is only taken when this lands in
`patches/`, which is a block decision and is asked, never assumed.

## 261208.001 (r458) — the #434 angle's SCHEDULER half is now DELIVERY, not campaign: the split-input prefetch declined the CPU split's input, so each hosted layer paid a full source-device drain

**What changed outside this campaign.**  Issue #434's reporter retracted the placement of his own arms (a launcher had
re-sized `--n-cpu-moe`) and re-measured a win that scales with the hosted layer count.  Re-reading the scheduler with
that in mind found a real defect: `ggml_backend_sched_prefetch_inputs` declined every next-split input the CURRENT
split produces, which is exactly a CPU split's input under a routed MoE, so each hosted layer's copy took
`copy_input`'s synchronous fallback (a full source-device synchronize plus a blocking copy, **16 per decoded token at
`-ncmoe 8`**).  r458 ships a post-compute prefetch pass that queues those copies behind their producer and covers
both passes with one event: **+11.2 % tg2000**, text and logits bit-identical.  Record: `WORKLOG.md` 261208.011,
`benchmarks/2026-12-08-sched-prefetch.md`, gate `scripts/gate-sched-prefetch.sh`.

**What this retires here.**  The `beta/cpu-expert-zero-copy` candidate moved to
`archive/work/cpu-expert-zero-copy/` (superseded, not refuted): `GGML_SCHED_FASTXFER` bits 1 and 4 are subsumed by the
prefetch, bit 2 measured 0 to -3 % (the drain it removes is a WAIT on the same queued GPU work), and `GGML_CUDA_ZC`
stays unshipped because a copy kernel is ~4x worse per copy on Linux.  It is re-staged only if a post-r458 arm on a
Windows box still gains with both knobs off.

**What it does NOT retire, and this campaign still owns.**  (a) This campaign's premise: **one allocation type for
every host transfer site**, which the scheduler change does not touch.  (b) The D2H direction's SHAPE: a pageable
destination is still the default on `get_tensor_async` (31.9 us against 20.6 into pinned, 16 batched into pinned slots
5.0 us each), i.e. U3/the old U7.  (c) The Windows-side copy-engine cost (40-70 us per small copy) that only a
Windows arm can measure.  Nothing in `patches/` moved from this file: r458's change is the scheduler's, not this
campaign's allocator work.

## 261205.008 (r434-wip) — CORRECTION: the campaign's whole decode-rate story was a `llama-cli` instrument artefact.  With a real instrument the load-mode coupling **does not exist** (27B: 15.12 against 15.10; MoE: ~39.4 t/s in all four load modes), so 261205.001-.007 are withdrawn, the premise is restored, and the campaign restarts from the allocator's own reasons

### What happened

Seven entries on this date (261205.001 to .007) built a structure — "two independent triggers, one per read mode", a
two-class decode-rate distribution (15.1 against 10.8-13.5), "25 % of starts dip", a "quantised ~65 us dispatch
episode", the withdrawal of the ring's promotion argument, and a recast of the campaign's deliverable — on **decode
rates read from `llama-cli`'s `[ Prompt: … | Generation: … ]` footer**.  The maintainer asked the question that
should have been asked first: *on a fully VRAM-resident model, how can the loader's mechanism affect decode at all —
and why is this measured over a 64-token window with no warm-up?*

It cannot, and the footer is not a decode measurement.  The same configuration, the same binary, the same depth and
window, measured two ways:

| arm (`-lm none`, `--kv-window 8192`, depth 63 104) | `llama-cli -n 64` (what .001-.007 quoted) | `llama-bench -n 64 -d 63104` |
|---|---:|---:|
| `LLAMA_LOAD_RING=pool` (the "penalised" arm) | 10.8-11.0 | **15.12 ± 0.06** |
| `LLAMA_LOAD_RING=sync` (the "healthy" arm) | 15.1 | **15.10 ± 0.06** |

* The difference is **not** a warm-up transient that `llama-bench` hides: `llama-bench --no-warmup -r 1` reads
  **14.93**, `-r 2` **15.05**.  It is the **`llama-cli` decode loop** — and its own `--warmup` is an *empty run*
  (`common/common.h:709`, `params.warmup = true`), not a generation at depth, so it does not settle anything.
* It is not a decaying transient either: `llama-cli -n 64/256/512` in the penalised arm reads **10.9 / 11.0 / 11.0**,
  i.e. the low number is **stable across 47 s of decode**.  It is a wrong measurement, not a settling one.
* On the shape that founded the campaign (§S3.9's Flash-Next MoE, 3 GPUs `-sm tensor`, depth 63 104, window 8192),
  `llama-bench` reads **every load mode the same**: `mmap` 39.58 ± 0.60 / 39.39 ± 0.57, `none` 39.36 ± 1.01 /
  39.16 ± 0.86 (interleaved pairs), `dio` 38.48, `buffered` 38.76 (single runs).  The founding claim — mapped 24.7
  against non-mapped 16.5 — **does not reproduce at all**, so the 50 % loss it describes was the instrument.

**The rule this buys is `GREEDY-PURITY.md` §119**: a decode rate for an A/B comes from `llama-bench` at depth (or a
warmed server), never from `llama-cli`'s footer.  `AGENTS.md`'s `-lv` table, which sanctioned the footer for rates,
is corrected in the same change.

### Concretely withdrawn (all of it rested on that footer)

* **"Two independent triggers, one per read mode"** (buffered → the async submit; `dio` → the ring's allocation) and
  the whole two-class distribution with its Fisher tests.  No such class structure exists in a valid measurement.
* **"The owned ring dips in 5/20 starts / costs a 25 % per-start risk"**, and with it the **recommendation to withdraw
  the promotion target**.  There is no dip to explain.
* **The "quantised ~65 us dispatch episode"** (`stalldist.py`'s bimodal durations, the ~77 us hole).  The trace
  signature is real, but it is the trace of a `llama-cli` run in the arm the footer called slow, and it disappears
  with the mechanism that produced the footer difference — so it describes the instrument, not the machine.
* **The PLE discriminator's *rate* result** ("moving the qwen4 PLE table onto a card costs 3.1 %").  Its **census
  facts survive and are useful** (`-ot per_layer_token_embd.weight=ROCm0` alone moves nothing; `--lazy-mode off` is
  what moves it; the census reads 55 276 calls on the host and 0 on the device) — only the rate is void.
* **Every cross-box *shape* statement**: `halo` "inert in both read modes" (10.4 / 10.5 in every arm), `gfx1100`
  "neutral" (6.0 × 3 both arms), `radix` "neutral at 24.7" — all footer-derived equalities, so they are unproven in
  both directions.  (The *absolute* x8-vs-x16 difference — 15.1 against 24.7 at the same shape — is large enough to
  be link-plausible, but it too is footer-derived and must be re-taken with U0.)
* **The six "mechanisms ruled out"** (HSA_ENABLE_INTERRUPT / SDMA / SDMA_HDP_FLUSH / GPU_MAX_HW_QUEUES /
  GGML_CUDA_ASYNC_INPUT / HIP_FORCE_DEV_KERNARG), the `power_dpm_force_performance_level=high` arm, the load-time
  GPU-burner arm and the six allocator/GC knobs (fragment allocator, scratch reclaim ×2, queue dev mem, mem-pool,
  HSA cache): each was judged *by the footer*, so a null result there is not evidence about the machine.  They are
  cheap to re-run under `llama-bench` if a decode difference is ever re-established.
* **The interaction claims** ("the penalty needs the staged window"; the resident control's 27.6 vs 27.6): same
  instrument, same status.

### What survives, because it was measured with a different instrument

1. **Load wall-time per host shape** — log timestamps (`-lv 4`, `server_run_i: model loaded`, `-n 1`), not the
   decode loop: `dio` ring-async **4.70 s**, no-ring **5.71 s**, blocking-per-chunk 3.89 s (old clock),
   `spare` (ring built + freed unused) **+1.1 s** over no ring.  The ring buys ~1.0 s of load; its construction
   costs ~1.1 s.  **This is the one performance finding of the day that holds**, and it is a *load* argument: it is
   why a unified shape must be **grow-only**.
2. **Per-copy latency by destination shape** (direct HIP microbenchmarks, issue #434): D2H into pageable **31.9 µs**
   against pinned **20.6 µs**; 16 copies batched behind one sync into pinned slots **5.0 µs/copy**; H2D neutral.
   The read path's pageable default is therefore a real, measurable shape defect (+11.3 µs/copy).
3. **The HIP allocation invariants** — `hipHostRegister` alone does not pin (rocm-systems #14771 + the in-tree
   `llama-expert-gtt.cpp` probe); a registered file-backed `MAP_SHARED` range is re-read after `MADV_PAGEOUT` and
   unregistering does not restore ordinary behaviour; a VMM `cuMemCreate(HOST)` mapping is not CPU addressable.
4. **The census** (13 transfer sites, the "owned+locked+registered" shape already implemented four times under three
   names) — `README.md` §1.
5. **The tools and the wip scaffold**: `arms/0001-own-ring.patch` (the `LLAMA_LOAD_RING` ladder: off/pool/owned/
   pageable/sync/syncstream/bounced/spare) applies strictly to the r434 tree on this box, `radix` and `fingon`;
   `arms/run-arm.sh`, `arms/trace-arm.sh`, `arms/compare-decode.py`, `arms/stalldist.py` (duration quantiles **and**
   the hole before each dispatch), `arms/gpu-burn.cpp` (a timed GPU FLOP spinner), `arms/kfdstat.sh`.  They are sound
   instruments; only the *rate* source was wrong.

### The open question that is genuinely llama-cli's

Why does the penalised arm read 27 % low in `llama-cli` and correctly in `llama-bench`, stably, over 512 tokens?
Something in `llama-cli`'s per-token path (sampling, per-token output, the `-f` prompt handling) interacts with the
loader arm.  It affects **no shipped configuration** (the ring is wip-only, and the delivery's own gates and
benchmarks use `llama-bench`/the server), so it is parked — but it is a real, reproducible `llama-cli` observation
and it belongs to `llama-cli`, not to this campaign.

### Owed (the campaign's restart, in order)

1. **U0 — re-establish the problem statement** with `llama-bench` on the §S3.9 shape, all load modes, n>=3
   interleaved, on this box **and `radix`** (x16).  `README.md` §8 has the exact command.  On this box the answer is
   already **flat**; if `radix` is flat too, goal 1 has no object and the campaign is goal 2 (one allocation type)
   only.
2. Then U1-U5 as listed in `README.md` §3: the one allocator (grow-only), `ROCm_Host`, the D2H read policy + the
   snapshot contract, the lazy reader, the census check.

Record: this entry; the arms' logs remain in `logs/` (`27b-*`, `qwen4-*`, `probe*`, `gfx1100-*`, `halo-*`,
`warmup-*`, `gputime-*`); they are the evidence for the *withdrawn* claims and are kept deliberately, labelled by this
entry.

## Withdrawn — 261205.001 to 261205.007 (kept as one section, per the correction above)

Everything below this line was measured with `llama-cli`'s footer and is **not** evidence about the machine.  It is
kept because each entry also records work that still exists (the ring ladder, the census findings, the instruments,
the load-time numbers), and because the failure mode is instructive.

| entry | its claim | status |
|---|---|---|
| 261205.001 | "U1 built: the async ring on our own pages PASSES under `dio` and fails under `none`; the separating variable is the slot page's provenance" | **withdrawn** (footer).  The ring ladder itself is real and still applies. |
| 261205.002 | "the pair is a distribution; under a buffered read the lever is the async submit; every driver probe is identical; only the small decode kernels move" | **withdrawn as a rate/mechanism claim.**  The U2 load-time table in it **holds** (log timestamps) and is quoted in `README.md` §"What is established". |
| 261205.003 | "issue #434's real `-ncmoe 0` gains +4.0 %; the qwen4 PLE host gather is the floor" | the *external* report stands (it is the reporter's own measurement on his box); the campaign's rate-based PLE answer is **withdrawn**; its census facts survive (see above). |
| 261205.004 | "the stall is a dispatch EPISODE (a ~77 us hole plus a ~65 us duration); the 10/10 baseline; the PLE host read is a no-op; x16 reads 24.7" | **withdrawn** (all four rates are footer-derived).  `arms/stalldist.py` survives as a tool. |
| 261205.005 | "at equal n the pair separates (Fisher p = 0.047); halo inert in both read modes" | **withdrawn.** |
| 261205.006 | "six env mechanisms ruled out; `rocprofv3 --pmc` ruled out as an instrument; gfx1100 neutral" | **withdrawn** except the `--pmc` verdict, which is an instrument property (it perturbs the run into a prefill-shaped execution at 3.5 t/s) and stands. |
| 261205.007 | "the submit mode is the axis under a buffered read and the ring itself under `dio`; no-ring + blocking is 25/25; the deliverable is a removal" | **withdrawn.** |

## Branches

| what | where |
|---|---|
| the wip tree (this box) | fork `~/llama.cpp`, branch `wip/host-mem-own-ring` = r434 canonical tip `79a21bc99` + `arms/0001-own-ring.patch` (HEAD `dd5db3b90`, tree `c87c4b5d`).  Not needed for U0, which runs on the unmodified release tree |
| the wip tree (`radix`) | branch `wip/host-mem-own-ring` (`a9e00c974`, build dir `build-hmu`); `rdna-boosts` left on the canonical `79a21bc99` |
| the wip tree (`fingon`) | branch `hmu/u1-fingon` (`c920b87f3`, build dir `build-hmu`); `rdna-boosts` untouched |
| the campaign record | this repo, branch `wip/host-memory-unification` |

Never applied to `patches/` and never to the fork's `rdna-boosts` from here (`README.md` §7).
