# rdna-boosts TODO / follow-up tracker

Cross-project tracker so important state survives context compaction.

**Forward-looking only.**  This file lists open work, items waiting on someone else, accepted limitations
and parked ideas.  **A closed or resolved item is not kept here** — it is one dated entry in
[`WORKLOG.md`](WORKLOG.md) — today's entries at its top, earlier days under `archive/worklog/` — plus the
campaign record that entry points to (`archive/work/<campaign>/`).
Details never live here: they live in `AGENTS.md`, `patches/README.md`, `MANIFESTS.md`, `WORKLOG.md`,
`GREEDY-PURITY.md`, `ENVIRONMENT.md`, `wip/*` and `benchmarks/`.

**How this file is organised.**  The **index table** is the only list: every **OPEN**, **PARKED** or
**WAITING** handle appears there exactly once, in handle order, and nothing else does.  A row whose finding needs
more than the table cell carries a `## NNN.` detail section below, in handle order; a row never states a status its
section disagrees with, and a closed item leaves both (the record is a `WORKLOG.md` entry plus the campaign it
points at).

**Accepted limitations** — deliberately not fixed, do not re-report — come last, as `### #NNN — subject`
entries, and they are **not** rows: an accepted limitation is not open work, so listing it in the table would
be the one place a "status" could read as a task.  The handle stays in the heading where one was ever
allocated (a dated record that cites it still resolves, and a re-entry condition needs a name); an entry that
never had one says `### No handle — …`.  Each entry names its re-entry condition, where it has one, and the
records it points at (`WORKLOG.md`, the campaign, the `benchmarks/` or `archive/work/` file).

**Numbers are never reused.**  `#NN` is a permanent handle: an old `WORKLOG.md` entry that cites `TODO #74`
still means the same subject after that item is closed and removed from this file.  New items append.

**Current state:** the **20-patch default set** (19 official blocks `0000`-`0018` + the temporary `0300`)
at the fork point and release id `release.json` records -- that file is the single source of truth for the
base, the tip/tree and the counts, so this line repeats none of them.  **Block 17 (the two-arm server) remains WITHDRAWN from the delivery** (r352) and its
repair is the standalone project `wip/prefill-decode-arms-v2/` -- **this file carries no row for that feature**
(the 2026-11-23 housekeeping note below says why).  `#375` is the cache-off host-tier GPU page fault (open,
**not reproducible at r352**) and is a *delivery* item (blocks 09/12/15), not a feature item.  Block 14 is the **streamed KV** (the resident window, the
attendance pool and the MTP draft window -- all three opt-in, default off); block 15 is the UMA GTT expert
store.  The **mixed K/V cache types** are **optional block `0101`** since the r288 block-number re-org (they
were numbered block 17 in r287, PR #312 -- a different block from today's `0017`; the one native pair, head 256
only), and `0100` is two-lane prefill.  `release.json` is the source of truth for the tip/tree, counts and hashes; the top of `WORKLOG.md` is the
newest record.  **Block `0300` is the only temporary block** (item #104); `0301` retired at the r444 re-base (#426,
closed).
The r278 re-base (`archive/work/upstream-rebase-261113/`, base `4f9dfa0e3`) is **cut and released into
`patches/`**: its 17 blocks are replayed, both rung-repairs are squashed into their owning blocks, and the gates
are recorded in `WORKLOG.md` 261113.015.  What it left open -- #322 (a stale `gate-server-arms` baseline), #323 (the
prefill-logit base file name), #324 (both `optional/` artifacts stale), #325 (the APU-only gate set) and #326 (the
loader's async-upload lifetime) -- closed at **r285** (`WORKLOG.md` 261114.006), which is why nothing about them is
left in this file.  The r236 re-base
(`archive/work/upstream-rebase-261108/`) is superseded and closed.

## The open list


| # | subject | kind | status |
|---|---|---|---|
| **378** | the two-arm server (frozen in `archive/work/prefill-decode-arms/artifact-r382/`, its campaign `wip/prefill-decode-arms-v2/`) **corrupts output under heavy concurrent load**: the maintainer reproduced a corruption on 2026-11-24 by pushing it hard (pair ON, concurrent prefill + decode; the candidate otherwise passes its own crash/state/text/gate ladder).  No reproducer, no captured failing run and no localisation yet -- this is the campaign's last known open defect and it is why the artifact ships as BETA | beta candidate / correctness | **OPEN -- TWO SUSPECTS, one now fixed.**  **SUSPECT 1 (r363): block 14's attendance pool served STALE K/V after any batch that wrote the KV mirror without resolving through it (a prefill chunk, the QSA dense/shortcut arm) — i.e. exactly a slot re-prefilling cells another slot left resident, which is what a pair under concurrent prefill + decode does constantly.  The pool WAS ON in the corruption run: `LLAMA_KV_REGION_POOL=N` (`--kv-region-pool N`) is the same switch as `--kv-attendance-pool on` (the numeric size is IGNORED since r247, the placement is not), and this box's Flash-Next IQ4_NL `runme` sets `LLAMA_KV_REGION_POOL=32768`.  It is FIXED in block 14 (r363, `ggml_kv_pool_drop`, GitHub PR #369) and the pool ALONE is measured to corrupt an answer (225-228 M VERIFY mismatches on the r362 tree, 0 with the fix, gfx1201 and gfx1100) — see §378.**  SUSPECT 2 is the pair itself, still needing a REPRODUCER first (the shape, the request pattern and the symptom are not recorded beyond "pushed hard"); then the usual split: text/KLD oracles on the same shape, the gate that owns the mechanism, and `INVARIANTS.md` for the fact.  **AND AS OF THE r369 PORT (2026-11-27, `WORKLOG.md` 261127.023) THE PAIR NO LONGER SHARES THE STAGED TRANSPORT** -- `llama_context_disable_staged_transport()` puts both arms on the plain whole-table/gather transport because r369's pipeline slots, transport region and Meta ring are backend state booked per scheduler -- so the slot-aliasing and the release race are gone *by construction*, which removes a whole candidate mechanism for a two-arm-only corruption (a re-test should start from the ported artifact; nothing published was ever affected, and the port also measures 33 % faster prefill on the pair's host-expert arm).  Re-entry: any pair run that returns text differing from the single-context server at the same seed, or a `state-split`/`arms` gate failure that is not reproducible on the pair-off arm |
| **472** | **native FP8 E4M3 for RDNA4** — an FP8 **weight type** (`GGML_TYPE_F8_E4M3`, 43, a self-contained `[f32 scale][128 fp8]` block) with its WMMA GEMM, the activation staging, `GET_ROWS`, direct HF `safetensors` loading and the `convert_hf_to_gguf.py --outtype fp8_e4m3` path.  The campaign is `wip/fp8-support/` (`README.md`, `PLAN.md`, `HANDOVER.md`, `RESULTS-2026-09-26-rebase-gate.md`); the port is rebased onto r9 as 13 commits (`patches-rebased/`) and builds clean and RDNA4-gated, but **gate 2 fails**: the fp8 4B reads 0.69x Q8_0 where `cllm` had 1.16x, because the delivery's MMB/GEMM work made Q8_0 +32 % while the fp8 WMMA path did not follow, and `fp8_repack_weights` costs 7.3 % as if it ran per call instead of once.  **This is a weight type and a model-conversion path, NOT the r503 opt-in FP8 E4M3 dense GEMM** (`GGML_CUDA_MMB_FP8`, default off), which is a compute path for int-quantized weights and does not supersede it | parked project (feature) | **PARKED (2026-09-26; handle re-issued 2026-12-13 because the old `#116` had been deleted from this file with no record) — NOT dead, just low priority at the current time.**  Nothing in `patches/`, nothing applied to any checkout (`wip/` is never a source); resume order is `PLAN.md`'s: interleaved `mul_mat_fp8_wmma` A/B against `~/cllm` at `pp512`, then the repack caching, then the 4B gate (fp8 must beat Q8_0 again), then convert the 27B FP8 checkpoint and measure `pp8192`, then AITER's gfx1201 tiles |
| **473** | Tracks the next unused number | Counter | When adding a TODO item to the table, use this number for the new item, and increase this item's number by 1 |


**Two allocation mistakes are on the record, and both are left in place because renumbering would break the dated
records** (the commit messages that cite them are immutable).  The r187-r189 sessions allocated `#190`-`#196` (and
`#218`) as if the sequence had run past `#119`; they are `#120`-`#127` wherever the file was later corrected.  The
2026-11-02 session allocated `#268`/`#269` out of sequence in the same way.  Neither set is reusable.

---

## Open Item Details

In orders to keep the table uncluttered, each open item may be described in detail here

---

### 378. The two-arm server's corruption under heavy load — SUSPECT 1 is the attendance pool's stale pages (fixed at r363)

**The observation (2026-11-24).**  Pair ON, pushed hard: output corrupted.  No reproducer, no captured failing run,
no localisation; the same build passes its crash/split-state/text/gate ladders.  It is why the artifact ships BETA.

**SUSPECT 1 = the delivery's pool, not the pair (r363, 2026-11-25).**  Block 14's writer rule re-filled a resident
pool page only when the batch that wrote it also RESOLVED (the decode band), so a batch that wrote the KV mirror
without resolving — a prefill chunk, the QSA dense/shortcut arm — left the resident copy holding the PREVIOUS
request's bytes, and the pool served them (GitHub PR #369, `WORKLOG.md` 261125.010, `INVARIANTS.md` r363).  A
two-arm server under concurrent prefill + decode re-prefills cells another slot left resident constantly, so the
shape fits without any pair-specific race.  **The pool was ENABLED in the corruption run:**
`LLAMA_KV_REGION_POOL=N` / `--kv-region-pool N` is the same switch as `--kv-attendance-pool on` — the numeric size
is accepted and IGNORED since r247, the placement is not — and this box's Flash-Next IQ4_NL `runme` sets
`LLAMA_KV_REGION_POOL=32768`.  Measured on the delivery alone: two requests over a shared prefix read 225-228 M
mismatching words on the r362 tree with a wrong answer, `bad 0` and the resident-sparse arm's text with
`ggml_kv_pool_drop`; 217 M on gfx1100 (`fingon`), same fix, same equality (`WORKLOG.md` 261125.011).  So the pool
alone is SUFFICIENT to corrupt an answer.

**THE EXPERIMENT that closes or splits this item** (the artifact applies strictly on the r363 tree — applied tree
`c1d50b664`; `archive/work/prefill-decode-arms/artifact-r382/README.md`): build r362+beta and r363+beta, run the load shape that
corrupted with `--kv-attendance-pool on LLAMA_KV_POOL_VERIFY=1` on both, and read the teardown `bad` counter plus
the same-seed text against the pool-off arm.  r362 `bad > 0` and r363 `bad 0` with identical pool-off text means
the corruption was this defect; what remains is SUSPECT 2 — a pair defect with no reproducer.  **Record the shape
with the run** (request pattern, `-np`, `-c`, `cache_prompt`): that record is what this item has always lacked.

---

### 472. Native FP8 E4M3 for RDNA4 — a weight type, parked behind a GEMM regression (campaign `wip/fp8-support/`)

**Why it exists.**  Single-request prefill is 70-81 % `mul_mat_q`, so the vLLM gap is a GEMM problem, and the int8
MMQ is epilogue-bound (~57 TFLOPS against Q8_0's 83 and F16's 107).  FP8 tensor cores need no int8 dequant epilogue;
gfx1201's fp8 WMMA peak is ~171-370 TFLOP/s-class against the int8 MMQ's ~41.5 T-MAC/s.  llama.cpp has **no FP8
weight type at all**, so today's "75 % of vLLM" comparison is engine *and* precision — and the `cllm` port already
measured **+13-17 % prefill over Q8_0** on a 4B / gfx1201.

**What exists.**  `wip/fp8-support/patches/` = the original 23-commit `cllm` series (provenance, `~/cllm` tip
`7c17faffc`); `patches-rebased/` = 13 commits / 37 files / +5374-12 on the r9 base, with the 10 superseded commits
(chunked GDN, ssm-conv, perf docs — block 02 ships a newer GDN) dropped.  The port is `GGML_TYPE_F8_E4M3` (43),
`ggml-cuda/fp8.cu` (`mul_mat_fp8_wmma`: CTA 128x64, 8 warps, `GROUP_M=4` pid swizzle, 16x16x128 tiles,
register-staged, repacked weights; `quantize_fp8` staging and a `dot4` GEMV for decode), HF `safetensors` loading,
the `--outtype fp8_e4m3` converter, a CPU quant + `GET_ROWS` (bit-exact vs CPU) and RDNA4 gating (compile-time
`RDNA4` + runtime `CC_IS_RDNA4`, scalar fallback otherwise).

**Where it stopped (gate 2 fails).**  4B, `pp512`, gfx1201, same box: Q8_0 **8146 ± 221** against `F8_E4M3`
**5607 ± 15** — 0.69x where `cllm` had 1.16x.  The fp8 path runs ~65 TFLOP/s against the ~77 the old notes recorded
on the same source, and `fp8_repack_weights` takes 7.3 % as if it ran per call (it is meant to be a lazy one-time
layout change cached on the context).

**Next actions** (`wip/fp8-support/PLAN.md`, in order).  (1) Interleaved A/B of `mul_mat_fp8_wmma` on the re-based
tree against `~/cllm` at the same `pp512`, to isolate codegen from launch configuration; (2) fix/confirm the repack
caching (target its 7.3 % to ~0); (3) re-run the 4B gate (fp8 must beat Q8_0 again); (4) only then convert
`/llm/models/Qwen3.8/27B/FP8/` and measure `pp8192` against the int8 baselines (Q8_0 1371 / Q6_K 975 / Q4_K_XL
1254 t/s), which is the number that decides the campaign; (5) lift AITER's gfx1201 `A8W8_BLOCKSCALE` tiles /
`GROUP_SIZE_M` / `kpack` (target `mul_mat_fp8_wmma` >= 110 TFLOP/s effective; AITER's Triton reaches 121-137 against
our 77-98).

**Risk / the correctness cliff.**  HF fp8 (per-tensor/per-channel weight scales, dynamic per-token activations) ->
the 128-block `block_f8_e4m3` grid, where a wrong scale mapping produces plausible-but-wrong text.  The oracle is
PPL against the vLLM fp8 record (fp8 6.2250 vs Q8_0 6.2464) plus the prefill-logit KLD, never a text hash alone.

**Record.**  This section replaces the deleted `#116` body (2026-12-11, no `WORKLOG` entry); re-issued as **`#472`**
at the maintainer's instruction 2026-12-13 (`WORKLOG.md` 261213.002) — the subject is parked, not dead.  The
campaign record lives in the `wip/fp8-support/` directory, which `AGENTS.md`'s WIP rules keep out of the delivery.

---

## Accepted limitations (deliberately not fixed — do not re-report)

These are closed or accepted: no work is owed, and no row above tracks them (see *How this file is
organised*).  A handle is kept in the heading where one was ever allocated, so the dated records that cite
it still resolve and a re-entry condition has a name; the ones that never had a handle say `No handle`.

### #411 — (closed r401, amended r404) the four delivery-added FA pairs in the IMAGE's default

**r401** (the maintainer's ruling, 2026-12-01) cut `GGML_CUDA_FA_QUANTS`' default from nine pairs to upstream's
five (`q5_1` kept; `q4_0`, `q4_1`, `q5_0`, `iq4_nl` removed) for the image's size budget.  **r404 put the nine
back in the SOURCE default and left the five to the container** (`.devops/rdna-rocm.Dockerfile`'s
`FA_QUANTS_IMAGE`): the cut was a packaging decision, and as a source default it handed every q4_0/q4_1/q5_0/
iq4_nl user the f16-staging fallback -- measured **-22.4 % decode at d98304** and issue #412's report
(`INVARIANTS.md` r404, `CONTAINERS.md`).  Owner of the CMake line: block `0000`; the instances and the dispatch:
block `0004`.  Nothing is owed.

**Not taken, and not owed: the emitted-file prune the row also proposed** (31 of 81 `V <= K` pairs, 1987 -> ~837
instance files, ~1150 deletions, patch set 2154 -> ~1000).  It is a packaging / re-base-surface win with **no
build-time effect** (the default build never compiled the 72 mixed pairs), so it is not a release blocker.  If it
is ever wanted, re-issue it as a new handle and it needs three coordinated edits -- a bits-per-weight filter in
`generate_cu_files.py` (the `iq4_nl`/`q4_0` 4.5 tie keeps both directions), the `all` branch of
`ggml_cuda_fattn_instances()` in `ggml/cmake/common.cmake` (it `FATAL_ERROR`s when a listed combination has no
TU), and `patches/FILE-SET-RETIREMENTS.tsv` rows for the dropped names -- then the re-cut with
`check-rung-file-sets.py`, a default-`GGML_CUDA_FA_QUANTS` build and one `=all` build.  **Re-entry:** a build-time
reason for the prune appears, or an upstream re-base wants the file surface smaller.

### #282 — the mid-run latch's MIXTURE is a ~1e-5 path difference, and it is gated on the LOGITS (retired r299)

`MOE_HOST_POOL_PIN_FAULT=late` leaves a run with the pools it built before the refusal serving and the rest of the
tier stood down, so some ops take the cache path and the rest the scheduler's.  That mixture is a different fp32
association order, and it flips one near-tie token in a 32-token greedy run on some layouts -- **not wrong bytes**:
measured under the field-shape latch **mean KLD 0.000001 / max 0.000051 / same-top-p 100.000 %** (limits
0.005 / 98 %), while the wholesale arms stay byte-identical to `ref` on every build.  Nothing is owed: the
byte-identical *text* assertion was simply the wrong instrument for a mixed state, so `gate-host-pool.sh` now gates
`pinlate` on the KLD (base recorded in-run from the `ref` config) and keeps the text assertion for the wholesale
arms.  The arm itself was also repaired -- sizing moved to registration, so its `g_sized`-only latch had degenerated
to 1 pool of 141 and 2 served ops, and `late` now waits for the first routed op.  **Re-entry:** a mixture whose KLD
leaves 0.005 / 98 %, or one that produces a wrong answer rather than a different near-tie.  Record:
[`benchmarks/2026-11-16-pinlate-mixture-logits.md`](benchmarks/2026-11-16-pinlate-mixture-logits.md), `WORKLOG.md`
261116.006, `INVARIANTS.md` r299, `GREEDY-PURITY.md` §95.

### #141 — the eager take-over's bound is a CAPPED ARENA x a sub-complement pool (retired r274)

`moe_cache_update_host` declines the whole routed op when a pool-backed table is neither a pinned master
(`table_cold_ok`) nor covered by its pool (`pool_covers_table`) and the arena holds fewer than `n_used * n_tok`
slots.  Measured on r273 (2 devices, 35B-A3B Q4_K_M `-ncmoe 40 -lme 8` = 43.8 % coverage):
`MOE_EXPERT_CACHE_MIB=2048` (53 slots/table) reads **46.1 tg** at `-npl 8` against **102.8** for the cache being
off; `2560` (67 slots) fixes `-npl 8` (**134.2**) but not `-npl 16` (**66.2** vs 149.0 off), and the band top needs
**5120** (134 slots, **289.9**).  The row's own premise was wrong: the sub-complement host budget alone does not
reach the band — at the **default** arena the same `-lme 8` arm is the fastest measured (**298.7 / 384.0**, `0`
declines), because auto sizing clamps each table at `n_experts` (256 here).  Both knobs are needed at once, i.e.
asking too much of too little.

**The answers, in order** (cheaper than a cold-source redesign, and why nothing is owed): `MOE_EXPERT_CACHE_MIB=0`
is 2.2x faster than the declining arm; or `-lme auto` (the covering mirror) / `--host-experts pinned` (exempt by
construction); or recover the capped VRAM with block 14's streaming KV (`--kv-window`, `--kv-attendance-pool`).
Not shipped on purpose: a WARN for the cell (a code change and a gate for a configuration the delivery does not
validate, when `decline_all`/`takeover=` already name it at `-lv 4`).

**Re-entry condition:** a real operator report on a supported configuration, or a campaign that lowers the band's
need on its own merits (a legal cold source for a neither-tier expert — the `#273`/gather side of the same
population).  Record: [`benchmarks/2026-11-12-eager-takeover-arena-bound.md`](benchmarks/2026-11-12-eager-takeover-arena-bound.md);
`WORKLOG.md` 261112.010; `ENVIRONMENT.md` (`MOE_EXPERT_CACHE_MIB`); `INVARIANTS.md` r274.

### #319 / #320 / #321 — the APU store's refusal band, the drafter's head budget, and "the MTP draft is not reproducible" (retired r284)

**#319 (the lock policy's refusal).**  The band it named -- a clamp that covers the RAM shortfall but not one slot
per expert table -- turns out to be **unreachable for any model more than one slot-set over RAM**, and the real
tier minimum is `max(one slot per expert table, the cache's own floor)`; the loader tested the first alone, so a
clamp in between let the arena decline and then reported *"the arena is unavailable on this device"*.  The loader
now asks the backend for the floor (`ggml_backend_dev_gtt_store_arena_min`) and refuses with the number to raise;
the four measured arms on `halo` (refusal at `-lme 1`, refusal under a 1 GiB clamp, and `-lme 3` **running**) are in
`INVARIANTS.md` r284.  Refusing inside the band is **necessary**, and an operator whose clamp is below it has two
documented escapes (raise `ulimit -l`, or `MOE_EXPERT_GTT_MLOCK=0`, which bypasses the lock policy so the arena is
reclaimable rather than reserved).  Nothing is owed.

**#320 (sizing the store for a separate drafter's head).**  Parked by the maintainer (r263) and **retired
unimplemented**: the head is pinned *outside* the `-lme` budget on purpose, its bytes are metadata overhead read on
every draft step, so a store sized to include it would trade that away; making it budget-visible is a `common`/
`--fit` term with no measurement behind it and nothing depending on it.  No course of action, so no item.

**#321 ("an MTP draft over 2 devices is not reproducible").**  The attribution was wrong: it is **not** the draft
path and not a race.  A run's greedy text depends on the **expert cache's residency**, i.e. on the persisted
`.moe-heatmap` prior: with the drafter model *loaded* (not used) on a 2-device `-sm layer` split, one prior state
gives `7ca535e1da91` and another `7a3474cbe5f1`, each reproducible within its own state, and
`MOE_EXPERT_PREFILL_IN_PLACE=0` collapses the two (the r258/r266 in-place arm serves a fully resident table from the
arena and stands its fusions down, so residency selects the kernel set).  The consequence is a *comparison* rule, not
a driver fix: a text comparison across processes pins the cache state, exactly as it pins
`ROCBLAS_USE_HIPBLASLT=0`.  `scripts/gate-kv-residency.sh` now forces `MOE_EXPERT_HEATMAP=load` and its multi-device
section is green on the same assertions (`b08d3dbcb1e9` x3, per-device counters intact).  **Still open on the record,
and deliberately not an item:** the two arms are documented as reading the same bytes, so their *magnitude* is
unmeasured (`llama-perplexity` cannot load a drafter, which is the state that produces the partial residency);
re-entry is a prefill-logit arm that can, and a measurement above the 0.005 tolerance.  The chosen way to remove the
coupling -- teach the prefill fusions the in-place contract -- was implemented in r297 and **refuted**: those
fusions cannot fire for a cache-managed table at all, so the coupling was never theirs (`INVARIANTS.md` r297).
**CLOSED r298:** what r297 then blamed -- the in-place prefill *read* (`TODO` #335, #336) -- was a **stale alias**
resolving a sibling ROLE's arena, and the read itself measures KLD 0.000000 / top-p 100.000 % against the staged arm.
The comparison rule stands (pin the prior); the residency-to-text coupling it was written for does not.
Record: [`benchmarks/2026-11-16-in-place-read-alias-role.md`](benchmarks/2026-11-16-in-place-read-alias-role.md),
[`benchmarks/2026-11-14-residency-reproducibility.md`](benchmarks/2026-11-14-residency-reproducibility.md),
`INVARIANTS.md` r284 + r298, `GREEDY-PURITY.md` §89 (corrected) + §94.

### #300 — the attendance pool is NOT supported on a shared host/device pool (an APU) (retired r264)

The pool buys device memory back by keeping the authoritative KV in a **pinned host mirror**, so it only has a
meaning where the host and the device are **separate tiers**.  On an APU they are one: the KV is already in the
memory the GPU reads, there is nothing to buy back, and the two-tier resolve has no model to be correct against
(measured 2026-11-08: a *fully resident* pool still reported ~93 M byte mismatches against its own mirror, and each
run gave a different text).  The cache therefore refuses the request with **one** WARN and leaves the KV as it is;
the resident **window** (`--kv-window`) and the sparse decode arm *are* supported there and validated on gfx1151.
This is not a defect to re-report.  **Re-entry:** a *discrete* device, or a future tier whose mirror really is a
second memory pool.  Record: `WORKLOG.md` 261111.033, `INVARIANTS.md` r264, `scripts/gate-kv-residency.sh`.

### #275 — a prefill-dominated multi-slot mix (`-npl 4`, `-npl 8`) is slower with `MOE_HOST_POOL_RANK=decode` (r224)

The decode ranking is a **single-user** win and its sign inverts under `llama-batched-bench`'s prefill-dominated
mix: on the frozen real-world prior at `-lme 36`, `-npl 4` prefill is 1144.69 t/s against 1292.88 for `combined`
(**-11.5 %**), and one `-npl 8` rep measured -21 % in total (memory was not the cause: `MemAvailable` stayed at
40 GiB).  Accepted because a single-user stream is the common case, and the workaround is documented rather than
hidden: **`MOE_HOST_POOL_RANK=combined`** restores the pre-r224 ranking while keeping the demote, and that is the
setting for a deployment whose traffic is parallel slots.  The demote itself is safe in every cell measured
(+5.3 % single-stream, +1.8 / -0.9 / +0.3 % at npl 1/4/8).  Record: `WORKLOG.md` 261106.012 + the r224 entry,
`archive/work/host-expert-split/HANDOVER.md` §4.3, `ENVIRONMENT.md` (`MOE_HOST_POOL_RANK`).

### No handle — block 15's GTT tier does not reach a multi-device split, or Windows, or a discrete box

Three limits of the same tier, recorded together because they are one hardware story:

* **Multi-device is untested, not merely unclaimed.**  The per-device budget, the per-device head subtraction and
  the free-bytes query have never seen a `-sm tensor` / `-sm layer` split across APUs, and the prefill-stream hook
  declines by geometry on a slice (by construction, not by measurement).  Every box in this repo's validation set
  is one APU or discrete cards, so the gap cannot be closed here.  **Re-entry: a multi-APU host.**
* **Windows: the tier declines by design.**  The single-address premise does not hold on WDDM, so the run keeps
  the previous behaviour (one WARN).  Nothing forecloses an arm later — the platform part is one `mmap`+`register`
  function — and that is the re-entry.
* **The `llama-batched-bench -npl 1,4,8` width arm is NOT owed for this tier.**  It was owed for a discrete box,
  but the store/arena is **inert on a discrete GPU by measurement** (forced-on envs produce zero `GTT` lines:
  `plan_gtt_expert_store()` is only reached from the UMA branch, `gtt_store_open()` is never called, and
  `moe_cache_prefill_stream()` declines on `!g_gtt_arena`), so that arm cannot witness this tier there.  The width
  arm's own subject is decode width (blocks 12/14) and it lives in the MTP protocol, not here.  Record:
  `archive/work/apu-expert-gtt/MEASUREMENTS.md` §27.1 and §28.

### #343 — Q5_K / Q6_K / IQ4_XS `ssm_alpha` projections are on the r304 path with no local GGUF to test it

### No handle — a merged-layout (`hc_*_down_inject`) qwen4exp GGUF with Q8_0 hc weights is untested (r313)

**Accepted limitation** (r313, contributor PR #326).  Block 11's Q8_0 hyper-connection mixer covers the
**separate-tensor** UD layout (`hc_attn_down`/`hc_attn_up` Q8_0, inject F32 or Q8_0), which is what every UD file
on this box is and what `scripts/gate-hc-fusions.sh` and `test-backend-ops` were run against (`UD-Q4_K_XL`,
`test-backend-ops -o HC_COMBINE_MIX` 13/13 with the Q8_0 arms).  A **post-#31028 merged** file (`hc_*_down_inject`
as ONE tensor) takes the same kernels through two `ggml_view_2d` row views of the merged tensor, and the kernels
address every weight row packed at `ggml_row_size(ne[0])`, which a row view preserves -- so the path is
structurally identical to the separate-tensor one -- but **no such GGUF exists here or at the contributor's**, and
the synthetic merged-HC fixture (`tests/test-llama-archs.cpp`, the r303 arm) is F32 with `hc_lr 8`, so it never
reaches the fused op at all.  What would close it: any merged-layout UD flash-next GGUF whose hc weights are Q8_0
(`scripts/gate-hc-fusions.sh MODEL.gguf`, whose class line then says `FUSED-capable ... merged`, with
`SOFT_EXPECT=""`), or a fixture that can emit Q8_0 rows for the merged tensor and pass the fused gating
(`hc == 4`, `hc_lr == 320`).  `LLAMA_FUSED_HC_MIX=0` is the reference for anyone holding such a file; the same
gap is recorded in `archive/work/hc-mix-q8/README.md` and in the PR #326 reply, so it is a stated limitation, not
a claim.

**Accepted limitation** (r304).  Block 10's GDN gate/beta epilogue takes `Q4_K`, `Q5_K`, `Q6_K`, `IQ4_XS` and
`MXFP4` (`mmvq_gdn_epi_type`), but neither this box nor the contributor's has a GDN GGUF whose
`ssm_alpha`/`ssm_beta` are `Q5_K`, `Q6_K` or `IQ4_XS`, so those three quant types run the same code path
*untested* by anything: the class survey in `DIAGNOSTIC.md` §7.1 covers Q8_0 (most files), F32 (the UD and
`Q6_K` files), `Q4_K` (lmstudio-community's 35B-A3B Q4_K_M) and `IQ4_NL` (which the epilogue declines by type,
so it is the reorder-only control).  What would close it: any GDN-architecture GGUF quantized by llama.cpp's own
`llama-quantize` from a UD-Q4_K_* source with `--token-embedding-type`/default rules (a `Q6_K` requant is the
cheapest), then `scripts/gate-gdn-epi.sh MODEL_Q=<that file>` — the gate's mechanism check is what would catch a
wrong `qk`/`vdr` in the ksplit body for that type (the arithmetic is the body's, shared with `Q4_K`, and the
per-row dot product is unchanged by construction).  Do not add a KLD arm for it before the mechanism line is
observed: an arm that never fires passes vacuously.  The same gap is recorded in the r304 release entry and in
the PR #322 reply, so it is a stated limitation, not a claim.

### #404 — a biased FA op stages F16 by design (the native tile read is not exercised with the bias)

**Accepted limitation, not a defect** (r385 re-base, `A204`).  `ggml_cuda_fattn_tile_type_op()` pins an indexed-bias
op to the **F16-staged** tile pair, which is upstream's own configuration for a biased op: every biased shape reads
the CPU result (`FLASH_ATTN_EXT` 7666 OK / 0 FAIL), and every non-biased shape keeps the native q8_0/q4_0/bf16 read
untouched.  The combination that is *not* supported is native-read + bias, which measured NaN before the pin
(`hs=128 nh=2 gqa=3 kv=768 nb=7 n_stream=2 sinks=1`, exact-size K/V; `GGML_CUDA_FA_KV_NATIVE=0`, i.e. the f16 pair,
reads the CPU result).  No delivery model is an indexed-bias op, so the unmeasured win is only worth chasing if
Inkling-2-class models become a validated shape: then the work is the checked-form native row window plus a
`FLASH_ATTN_EXT -p "n_bins=[1-9]"` arm on the native pair.  `WORKLOG.md` 261130.031, the `A204`/`fixups` ledger rows.

### #393 — `draft-lilicorr` has no arm on this box: the type is now loadable, the driver is unexercised (r378)

**Accepted limitation** (r378 amendment, `WORKLOG.md` 261128.022).  `uses_dft()` now names `draft-dflash2` and
`draft-lilicorr` (block 09 amendment), so `--spec-type draft-lilicorr -md <head>` loads its drafter instead of being
ignored -- but there is **no LiliCorr head on this box**, so only the DFlash2 half of the fix has an arm
(`--spec-type draft-dflash2 -md Qwen3.6-35B-A3B-DFlash2-Q8_0.gguf` -> `draft acceptance = 0.95833`, text equal to the
`-md`-alone auto-detect arm and to the plain no-drafter arm).  What would close it: any LiliCorr (or DFlash/DFlash2-with-
scorer) GGUF, then the same four-arm shape -- `--spec-type draft-lilicorr -md <head>`, `-md` alone, `--spec-type none
-md`, and no `-md` -- with identical greedy text on the first three and the `none` arm's one WRN; the drafting arm must
show a `draft acceptance` line and `DFlash target features`.  Nothing else is owed: the predicate is a list over
implementations that already shipped, and the delivery builds and validates with it.

### No handle — TQ1_0 / TQ2_0 (`MUL_MAT_ID`, draft decoding, a non-AVX2 CPU reference)

Block 17's `MUL_MAT_ID` is **not implemented**: a TQ (ternary) MoE keeps its expert tables on the CPU backend by
design, so such a model runs half on the GPU.  Draft/MTP decoding with a TQ model is untested (a speculator's TQ
weight would go through the same `MUL_MAT`, but no TQ model with an MTP head exists here), and the block's
bit-identity is stated against the **x86 AVX2** CPU path only — an ARM build accumulates in another order, so the
oracle itself does not exist there.  Re-entry: a TQ MoE GGUF (then `MUL_MAT_ID` is a feature, with the same
`gate-tq.sh` oracle extended to the routed form), a TQ model with a draft head, or an ARM box whose
`test-backend-ops` TQ run can be compared.  `scripts/gate-tq.sh` reports the first two as not covered rather than
skipping them silently, and `patches/README.md` block 17 names all three.

### #383 — the tool-text protection does not cover meaning-level injection or the realtime endpoint (r357, AMENDED r499)

**Accepted limitation** (r357, contributor PR #360; amended at r499 when `#382` shipped).  The protection keeps a
special-token string that arrives as CHARACTERS in a request body as text, across every input span of the rendered
prompt: a tool result, a tool call's arguments, an assistant's own content/reasoning, and -- since r499 -- `user` and
`system` text (the r357 role-scoped limit is gone; measured on gate 43, the forged turn in a `user` message keeps the
template's own 10 special tokens instead of 15).  What no tokenizer can stop, and this file records rather than tracks:

* **meaning-level injection.**  With the protection on, a forged "second tool result" is plain words inside the one real
  tool result, and the model can still choose to follow them (`archive/work/tool-text/`).  The defence is client-side:
  tool permissions, confirmation before side effects, least privilege.
* **`server-realtime.cpp`** builds its own chat session and never reaches `oaicompat_chat_params_parse()`.  Re-entry:
  that endpoint gaining a chat-template path of its own.

Two documented degradations remain, both narrow: a **request that carries media** takes the space fallback (the prompt
must stay a string for mtmd, which tokenizes it itself), so its tool data is broken with one inserted space
(`< |im_end|>`); and the legacy `--jinja`-off route renders its own prompt, marks nothing, and takes the same fallback.
A **non-BPE vocab is no longer degraded** (r499: the spans reach a `gemma4` vocab with the text byte-identical).  A
single-character protected string is unsplittable by either mechanism -- no vocab in fleet has one (checked with
`llama_vocab_get_attr`: Qwen3.8 0/33, Gemma4 0/24, a Llama-3 vocab 0/256).  Re-entry for the fallback: a client-side
escape on a media request, or mtmd taking a per-part tokenization.

Record: `patches/README.md` block `0016`, `MANIFESTS.md` gate 43, `DIAGNOSTIC.md` §26, `INVARIANTS.md` r499,
`archive/work/tool-text/`.


### #413 — `gate-spec-purity.sh`'s negative control has no decisive shape at the r400 base (FOUND at r400, RETIRED r400)

**What.** The gate's control is `GGML_CUDA_FA_SPLIT_CONST=0` (the pre-fix FA KV-split search) on manifest A
(q8_0 + prose): it must make plain and draft diverge, proving the gate can see the decode/verify split class.  At
r400 it does not: the two arms agree, and with the spread-aware basin-set form (r400) the pre-fix plain arm reads a
**single basin** on prose — i.e. the control is **inert**, not spread-limited.  On the reasoning axis the same arm
is multi-basin, so a text comparison cannot decide the class there either.

So the r400 record carries `PASS (with an INCONCLUSIVE control)`: the equality arms, the four axes and the width
probe are green and spread-checked, but the control that proves the gate is non-vacuous has no shape on this base.

**Retired at r400, the same day it was found.**  The control is now an **op-level assertion**:
`GGML_CUDA_FA_SPLIT_CONST=0` must make `test-logits-width-probe`'s `boundary` arm diverge, and it reads **worst
maxdiff 0.18154** (W=1..4 against W=8) where the default reads **0** — deterministic and immune to #412's spread.
A text-based control (basin sets) was the first attempt and is not enough: it reads inert unless a greedy near-tie
happens to fall at the boundary step.  The gate's header carries the numbers; the fix is `WORKLOG.md` 261201.006.


### #386 — `gate-moe-promise.sh` deleted the only log of a one-off abort (the log-retention half; closed 2026-12-01, after r400)

**What the row asked for.** The `MOE_EXPERT_TAKEOVER_FAULT=1` arm aborted **once** (exit 134) during the r369
ladder and did not reproduce in three re-runs with the text identical every time; the log was lost because the gate
defaulted its per-arm directory to `mktemp -d` and removed it on exit.  The row recorded the abort as an
accepted unknown and named its re-entry as *any repeat, or a fix to the gate's log retention*.

**Closed by the retention fix (2026-12-01, after r400).** `scripts/gate-moe-promise.sh` now keeps `$KEEPOUT` on **any** non-zero
exit or any failed check (and prints the path in the summary), so `--keep` is only needed to keep the logs of a
PASS.  A usage/startup error keeps them too.  Exit-code semantics are unchanged (0 pass, 1 fail, 2 usage).  Proof:
the forced-failure arm (`MODEL=/nonexistent.gguf --fault-only`) exits 1 and leaves `ref/log.txt` plus the printed
path behind.

**What is still unknown, and where it now lives.** The abort itself — the recorded unknown, in the fault-injection
path — is unchanged: it never reproduced, and a log-retention fix cannot explain it.  Any repeat now arrives with
its `log.txt` intact; a repeat is the re-entry, not this section.

### #377 — `gate-seqpar.sh`'s "no base" failure read as a red gate (closed 2026-12-01, after r400; the base was also four releases stale)

**What the row said.** Arm 2 (the `LLAMA_SEQPAR=0` identity against the recorded base) "could not pass on any build"
because this box had no Flash-Next prefill-logit base, and a *fresh* box would hit the same red gate with no hint
that the fix is to record one.

**What was actually true on 2026-12-01.** The base **existed** -- it had been recorded 2026-11-24 (build
`67946d6f0`, the r369-era tree) and the row was written before that.  What made arm 2 red was **staleness**: measured
on the r400 build, the off arm read **mean KLD 0.011671 / same-top-p 96.529 %** against that base (limits
0.005 / 98 %), because the r400 re-base plus the typed-instance FA port are a genuine prefill-numerics change (base
PPL 2.8548 -> 2.8484).  So the "missing base" and the "stale base" are one subject: the base is **per release**,
and the message must say which tree to record it from.

**Fixed.** (1) A missing base is detected and reported as a SETUP state, not a verdict: the arm names the expected
path, says the base is machine-local and must be recorded **from a pre-change tree, never the build under test**,
and gives the exact command (`./scripts/gate-seqpar.sh --record`) -- still a non-zero exit, because an arm that
measured nothing must not pass.  Arms 2, 3a and 3b all use it (3b compares against the base 3a records).  (2) The
gate keeps its log dir on any failure and prints the path, so the sub-gate's own message is readable after the fact
(the `TODO` #386 rule, and the reason arm 2's diagnosis was previously invisible).  (3) The base and the
family-switch control were **re-recorded on this box from the r400 tree** (`--record`, PPL 2.8484) and the gate now
reads **PASS** end to end: arm 2 `0.000000 / 100.000 %`, arm 3a within the same-kernel control (0.010522 vs
0.014385), 3b's bf16 wire identical to its round-only control (0.014042 / 96.265 %), arms 4-6 green, GPU journal
clean.

**Re-entry:** a release that moves prefill numerics makes arm 2 red by construction -- that is the gate asking to
be re-recorded, not a defect, and the record must be made on the tree the *next* change is measured against.

### #385 — `gate-fused-probe-splits.sh`'s split bound did not model a host-expert graph (closed 2026-12-01, after r400)

**What the row said.** The default `SPLITS_MAX` of 1 (single device / tensor split) cannot pass on a `-ncmoe` arm,
where the same graph legitimately reads 144; the fix must teach the bound about the host-expert split count (or
derive it from the shape) rather than raise the number.

**Derived, from the layout (not raised).** `ggml_backend_sched_get_n_splits()` counts maximal same-backend node runs,
so the count is a property of the layout.  Measured on the r400 tree (this gate's own Flash-Next IQ4_NL default
model, 2026-12-01):

| layout | worst `splits` | derivation |
|---|---|---|
| 1 device, dense | 1 | unchanged r307 rule |
| 3 devices `-sm layer`, dense | 4 | unchanged r307 rule (`NGPU+1`) |
| 1 device, `-ncmoe 48` | 144 | `3 x 48` |
| 1 device, `-ncmoe 56` | 144 | `3 x 48` -- the model has 48 expert layers, so `-ncmoe` CLAMPS |
| 3 devices `-sm layer`, `-ncmoe 24` | 74 | `2 + 3 x 24` |
| 3 devices `-sm layer`, `-ncmoe 48` | 146 | `2 + 3 x 48` |
| 1 device, `-ncmoe 48` + MTP drafter | 147 | `3 x 48 + 3` (the draft head's own offloaded layer) |

So: `device_segments` (0 on one device or a tensor split -- the Meta backend is one -- and `NGPU-1` on a layer
split) `+ 3 x (offloaded MoE layers + SPLITS_DRAFT_LAYERS when the arm runs a drafter) + SPLITS_SLACK` (1), with the
offloaded count read from `-ncmoe`/`--n-cpu-moe` and clamped by the model's layer count.  The dense rule is
unchanged, so the r307 negative test (a dense log at 25 splits) still fails at a bound of 1, and a synthetic
host-expert log one segment over the bound still fails (`splits = 76` against `-ncmoe 24`'s 75; `149` against the
drafter arm's 148).  `SPLITS_MAX`, `SPLITS_CPU_LAYERS` and `SPLITS_SLACK` override.

**Run.** `-ncmoe 48 -lme mirror -ot per_layer_token_embd.*=CPU`, all seven arms: **PASS** (bound 145/148, worst
144/147; the two MTP arms are what needed the drafter term).  Dense arm, 3 devices `-sm layer`, all seven arms:
**PASS** (bound 4, worst 4).  One transient `fixture/deepseek4` failure in the first `-ncmoe` run did not reproduce
(the arch reads `Summary: all 4 test(s) passed` standalone, and the repeat run is clean).

**Re-entry:** a layout whose per-layer segment count is not 3 (a different arch's offloaded block, a new CPU-placed
op class in the graph) -- re-derive it with a two-point measurement like the table above, never by raising the number.

### #369 — three gate defaults named the RETIRED Flash-Next IQ3_XXS tree (closed 2026-12-01, after r400)

**What the row said.** `gate-hc-base-copy.sh`, `gate-hc-fusions.sh` and `gate-host-expert-text.sh` still defaulted
to `Qwen3.8-Flash-Next/GSQ-IQ3_XXS/...` and were deliberately not repointed at r346 because each carries recorded
text anchors for the BF16-hc / all-VRAM class: a path edit alone would leave a gate that passes nothing.

**Done, all three, with the anchors re-recorded on the new class in the same change.**  The target is the
maintainer's quality-first `STEW675-IQ4_NL` tree (`.../STEW675-IQ4_NL/Qwen3.8-Flash-Next-MTP4-IQ4_NL-00001-of-00002.gguf`,
94 GB), which is what gates 15/16 (`gate-moe-promise`, `gate-host-pool`) already use.  Note that its
`hc_attn_down` is **Q8_0**, so `gate-hc-fusions` runs the *fused-mixer* class on it, not the `iq4nl` (chain-mixer)
class the older `IQ4_NL-PROJFIX` file produced.

| gate | re-recorded | proven by |
|---|---|---|
| `gate-hc-fusions.sh` | `fusedmixer/meta` and `fusedmixer/local` re-derived together on the new file (two full `SOFT_EXPECT=""` runs, one table per state) | a PASS run in **both** splits (`-sm tensor` and `-sm layer`, 3 devices): every hard arm byte-identical to its chain, the numeric arms on their anchors, GPU journal clean |
| `gate-hc-base-copy.sh` | `ANCHOR` `e52f27fb3492` (172 chars), and `TS` `60,20,20` -> `33,34,33` because the 94 GB file cannot load at 60 % on a 34 GB card (measured: a 40.8 GB `cudaMalloc` on device 0) | full PASS: both text arms, both census arms, `hc=0` on every device, `made` 13/17/18, `mmb=4`, `bf16=1`, GPU journal clean |
| `gate-host-expert-text.sh` | informational `KNOW_GOOD` `319/a455bfe7267a` -> `332/063c3fbaa0ed`, and the header's size/RSS line | PASS: 3/3 runs byte-identical at `063c3fbaa0ed`, the `ROCBLAS_USE_HIPBLASLT=1` flip reading its documented different text, GPU journal clean |

**One criterion change came with it, and it is the reason `gate-hc-base-copy` could not be repointed alone.**  At a
near-equal three-card split every device carries layers *and* its own legitimate per-graph caches, so the retained
bytes are ~844 MiB summed (286/310/248 per device) against a devices-SUMMED 512 MiB ceiling.  The same build reads
exactly the recorded 292 MiB on the GSQ file at its own `-ts 60,20,20`, so nothing regressed in the machinery -- the
summed ceiling only modelled a split where one card carries (nearly) all the layers, and the legitimate floor is
per device (`mmb 4 x block + one bf16 block`).  `MAX_RETAINED_MIB` is therefore **per device**, which the
maintainer approved on 2026-12-01 rather than raising the sum: the recorded pre-fix signature is 620 MiB on **one**
device, so a summed ceiling big enough for the new split would pass the defect the arm exists to catch.

**Not re-derived, deliberately:** `gate-hc-fusions`' `iq4nl/{meta,local}` rows (the older `IQ4_NL-PROJFIX` file,
r308-era) and the GSQ file's `fusedmixer` values (kept in the gate's history block).  Each belongs to a file the
gate no longer defaults to and needs `SOFT_EXPECT` to run; re-deriving them would be a re-anchor of a shape nothing
runs, so they are recorded as owed for the day one is pointed at.

### #441 — a `promote-patch.py` tool for folding a contribution into the blocks (the mechanics, not the judgement)

**What it is.**  Promotion is the one release step still done by hand: split the contributor's rebased diff into
hunks, place each hunk in the block that owns the line it edits, `git add -A` + amend with the committer date
stamped from the author date, and verify the tip tree.  r437, r440 and r441 each re-derived it (~40 min of
mechanics per promotion, plus one abandoned attempt at r440 and two wasted runs at r441).  `MANIFESTS.md` ->
*Promotion re-cut* now carries the recipe; a script that executes steps 3-4 (given the placement table) would
remove the rest.

**Why it is not written yet.**  Two automation attempts on r441 failed on the same thing: "the earliest rung whose
text the hunk matches" is *not* a safe automatic rule -- the merged `ssm_beta_alpha` fold's hunks match block
`0010`'s text, but placing them there makes block `0011`'s patch stop applying (it rewrites the same region), so
the chain has to be rebuilt by hand-verified placement.  A useful tool therefore takes the placement table as
input (the judgement) and owns only the mechanics: split, order, late-fallback, determinism, tree verification,
and the `hunk -> rung` table for the block notes.  The failed `--check` runs are in this entry's WORKLOG.

**Acceptance.**  Fed r441's own table it reproduces tree `d16de8fc` byte for byte, and its placement table matches
the shipped `patches/README.md` notes.

### #443 — `gate-arch-variants.sh` has not been run since r441, and the 261206 re-base defers it to a major checkpoint

**What it is.**  The gate for the per-arch backend split (`ggml_backend_load_all_variants()`,
`ggml_cuda_device_served()`, the `ggml_backend_score()` export, `GGML_CUDA_DEVICE_ARCHES`): seven arms over a
`GGML_BACKEND_DL=ON` build plus a foreign-arch library, proving the arch filter filters, the loader does not
regress to "best only", the plain-name fallback still works, and the device names stay unique.

**Why it is owed.**  It needs a `build-dl` reconfigure + a foreign `libggml-hip` and is model-free but
build-heavy, so it is the one AGENTS row that can go stale between releases without any text arm noticing.

**State at the 261206 re-base.**  HOP-1 (2026-12-06) resolved the only `ggml-backend-reg.cpp` conflict as a
pure **union** (upstream's three HRX additions beside the delivery's untouched variant loader, the file
differing from r443 by exactly those added lines), so the gate was **judged not owed** for that hop — the
loader body, the arch filter and `ggml_backend_score()` are byte-identical.  The maintainer's ruling
(2026-12-06) is that the gate is re-bought at the **next major checkpoint** rather than per hop.

**Acceptance.**  `gate-arch-variants.sh` on the current tip, arms 1-4, 6 and 7 PASS (arm 5 needs a mixed-arch
box and is never PASSed without one), recorded with `scripts/gate-evidence.sh record --tree <tip tree>`.  Any
hop that *does* move the variant loader (a hunk inside `ggml_backend_load_all_variants`,
`ggml_backend_variant_serves`, `ggml_backend_visible_arches` or `ggml_cuda_device_served`) buys it in that hop.

