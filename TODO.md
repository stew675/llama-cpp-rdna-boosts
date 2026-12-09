# rdna-boosts TODO / follow-up tracker

Cross-project tracker so important state survives context compaction.

**Forward-looking only.**  This file lists open work, items waiting on someone else, accepted limitations
and parked ideas.  **A closed or resolved item is not kept here** — it is one dated entry in
[`WORKLOG.md`](WORKLOG.md) — today's entries at its top, earlier days under `archive/worklog/` — plus the
campaign record that entry points to (`archive/work/<campaign>/`).
Details never live here: they live in `AGENTS.md`, `patches/README.md`, `MANIFESTS.md`, `WORKLOG.md`,
`GREEDY-PURITY.md`, `ENVIRONMENT.md`, `wip/*` and `benchmarks/`.

**How this file is organised.**  The **index table** is the only list: every **OPEN**, **PARKED** or
**WAITING** handle appears there exactly once, in handle order, and nothing else does.  The `## NNN.` detail
sections follow in the same order, one per row; a row never states a status its section disagrees with, and a
closed item leaves both (the record is a `WORKLOG.md` entry plus the campaign it points at).

**Accepted limitations** — deliberately not fixed, do not re-report — come last, as `### #NNN — subject`
entries, and they are **not** rows: an accepted limitation is not open work, so listing it in the table would
be the one place a "status" could read as a task.  The handle stays in the heading where one was ever
allocated (a dated record that cites it still resolves, and a re-entry condition needs a name); an entry that
never had one says `### No handle — …`.  Each entry names its re-entry condition, where it has one, and the
records it points at (`WORKLOG.md`, the campaign, the `benchmarks/` or `archive/work/` file).

**Numbers are never reused.**  `#NN` is a permanent handle: an old `WORKLOG.md` entry that cites `TODO #74`
still means the same subject after that item is closed and removed from this file.  New items append.

**Current state:** the **19-patch default set** (18 official blocks `0000`-`0017` + the temporary `0300`)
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
| **116** | native FP8 E4M3 for RDNA4: a `GGML_TYPE_F8_E4M3` weight type plus an aiter-style `mul_mat_fp8_wmma` GEMM | performance / new type (`wip/fp8-support/`) | **PARKED** (2026-09-26) — builds on gfx1201, gate 2 fails (0.69x Q8_0) — §116 |
| **456** | **a mixed-architecture `-sm tensor` split needs its own all-reduce**: the delivery's arms are all bound to ONE backend library (the internal pipeline, the copy engine, the q8 wire and the `bf16` conversion all launch the *hosting* library's kernels), so a split spanning two per-arch libraries can only be served by RCCL, which upstream does not validate across architectures (rccl#2138/#2189) and which `r454` proved uncatchable in practice -- issue #453's box dies at model load with `HIP failure: 'the operation cannot be performed in the present state'` (401) from `librccl`.  `r453`'s fallback is correct and measures **90.99 / 17.82** against the pre-r401 one-library image's **1493.51 / 31.00** for the same three devices.  The intended fix is a NEW arm, `mixedce`: CE's shape (reduce-scatter then all-gather, bf16 staging) with every per-rank kernel run by that rank's OWN library through the public backend API, the chunk exchange a peer DMA from the comm on comm-owned streams, and no RCCL in the path | performance / the comm layer (blocks `0001`/`0016`; `wip/mixed-ce-allreduce/`) | **OPEN (issued 2026-12-08; the handle was first named by `WORKLOG.md` 261207.029 for exactly this work and had no row before now)** -- design settled and recorded in `wip/mixed-ce-allreduce/README.md`; **nothing implemented, nothing in `patches/`.**  Why it is a new arm and not a `ce` fix: `ce` is the delivery's best-measured arm on 2-3 homogeneous cards and must not move, and its implementation is bound to `dev_ids[i]` (`-1` for a foreign rank) so it cannot be armed across libraries at all.  Two decisions are the maintainer's: **block placement** on promotion (layer says `0002`; the `r454` precedent is the last toucher `0016`, where the apply replayed with zero conflicts), and whether `r454`'s mixed RCCL branch is **deleted** in the campaign's change (the record's recommendation) or defaulted off first.  Rejected with reasons in the campaign's §3: compiling RCCL out of the image (keeps 91 t/s and costs the host-expert ring ~25 % on the *supported* configurations), pair libraries (feasible and nearly free in image terms, but a packaging fan-out that leaves the mixed code path unexercised; it is the **workaround** given to the reporter), and a DMA'd butterfly (bit-neutral, but keeps the worse traffic shape).  **Closes when** a mixed split on two architectures runs through `mixedce`, the wire's KLD sits in the shipped class against its fp32 arm, one text holds over N repeats, the census proves the arm ran, `GGML_CUDA_AR_MIXED_CE=0` reproduces the butterfly, the homogeneous anchors and the coherence set are unmoved, and the mixed arm of `gate-arch-variants.sh` is negative-tested on the pre-change binary |
| **455** | a mixed-architecture `-sm tensor` split whose second device is an **INTEGRATED** GPU faults in the split prefill on a gfx1100 box (a `mul_mat_q` page fault on the iGPU), while `-sm layer` on the same two devices is clean -- exposed, not caused, by r453's comm-domain fix (the pre-fix build aborted earlier, at load).  r454 does not touch it: an iGPU rank is now refused by the comm at init, so that box takes the same generic per-device path the fault was seen on | correctness / mixed-vendor split (`gate-arch-variants.sh` arm 8) | **OPEN** (2026-12-07) -- gfx1100 (7900 XTX) + gfx1036 (Radeon 610M), the r453 release tree, a 27B IQ3_S: `GGML_CUDA_FORCE_MMQ` untested, the build carries `GGML_HIP_NO_VMM`; the same arm on gfx1201 + gfx1036 reads clean (4B Q8_0 and 27B Q8_0 at `-ub 32`), so the difference to rule in or out is the integrated (GTT) device in the split, the i-quant tile shape, or the NO_VMM build -- §455 |
| **457** | `--fit` (default-on) HANGS on a mixed-architecture box whose device list puts an architecture the ROCm install has no kernel for first: `common_fit_params` builds its trial context and the iGPU it tried spins in a kernel after `[FATAL ERROR]: HIP failure: 'invalid device function'`, so llama-cli never reaches model load.  `-fit off` avoids it, and a card first in `-dev` avoids it | robustness / startup (common `--fit`, block `0001`'s device census) | **OPEN** (2026-12-08, found while validating issue #453) -- reproduced here with `-dev ROCm3,ROCm0` (iGPU first) on the 4B Q8_0; `-dev ROCm0,ROCm3` is clean, and `-fit off` is clean in both orders, so the fix is either to skip a device the trial cannot run on (decode / gate must then say so) or to bound the trial -- §457 |
| **460** | the CUDA/nvcc portability of `ggml/src/ggml-cuda/`: two construct classes are fixed (the non-temporal builtins, the pass-dependent `static_assert`), and the REST still stops an `nvcc` build of the backend -- the clang vector/WMMA TUs (`fattn-qsa3.cu`, `mmb.cu`, `mmvq-wmma.cu`, the `_Float16`/`ext_vector_type` fragments), the ~30 new TUs that carry no top-level `#if defined(GGML_USE_HIP)`, `moe-weighted-reduction.cu`'s `moe_nt_f4`, and the pre-Volta `cpy_ne`/`J_padding` copy-width question that block `0004`'s assert no longer hides | portability / non-AMD backend (issue #451, blocks `0001`/`0004`/`0006`/`0007`/`0010`) | **WAITING** (2026-12-08) -- no NVIDIA device and no CUDA toolkit in this fleet, so no `nvcc` output can be produced here (`TODO` #380's ruling extended to the whole backend); the reporter has the box and offered a PR, and issue #451 is closed on that basis -- §460 |
| **458** | **qsa3's packed-block WMMA prefill is not the VEC QSA kernel's numbers, and no gate owns that comparison**: reaching qsa3 at `GQA=8` (`Qwen4-35B-A3B`, PR #457 opt 4) reads **mean KLD 0.012641 / same-top-p 95.519 %** at the canonical Qwen4 prefill-logit point against its `GGML_CUDA_QSA3=0` (VEC, F32) arm -- outside the 0.005 / 98 % limits -- and clears only the `--family-switch` calibration, where a same-kernel `-ub 256` reordering of the fallback arm reads **0.014361 / 95.145 %** (candidate no worse than the control, and the point's own floor is larger than the effect being judged).  qsa3 packs K/V to F16 (`_Float16`) and runs the QK/PV products on WMMA F16 inputs, where the VEC path reads the cache at its own type in F32; nothing in `MANIFESTS.md` or the `AGENTS.md` gate table covers a qsa3-vs-VEC comparison, and qsa3 was unreachable at `GQA=8` before PR #457, so no existing point could have measured it | delivery numerics / gate coverage (the qwen4exp prefill kernel family) | **OPEN (issued 2026-12-08, during the PR #457 review; narrowed at r456)** -- the op arm SHIPPED with the feature: `test-backend-ops -o FLASH_ATTN_QSA` now carries the `GQA=8` packed F16 128/192 and BF16 192 cases beside the contributor's kernels, and the matrix is 29/29 on gfx1201 (the packed `GQA=12` cases still pass, so the `HQ` templating did not disturb them).  What is still owed: a packed **`Q8_0`** case (the new fused pack kernel has no oracle at all -- the existing cases cast to F16 in the graph, so a Q8_0 fixture needs the natural view built as the cache, not a cast), and a **confident in-domain point** (a `prompts/kld-corpus-*` file) so the family-switch arm has a control smaller than the effect.  Until then `AGENTS.md` -> *Pick the gate* names the op matrix as the oracle and `GREEDY-PURITY.md` 120 records the calibration.  **Closes when** both are done and a family-switch arm passes at the confident point, recorded in `WORKLOG.md`.
| **459** | the derived indexer pool's **`indexer_fill_kernel` is not the per-op chain's numbers**: on Qwen4-35B-A3B the pool path reads **mean KLD +0.0040 (f16) / +0.0055 (bf16) / +0.0061 (q8_0)** against the `mean -> rms_norm -> rope_multi` chain it stands in for, so PR #457's prefill extension of the pool **fails the 0.005 limit at the PR's own cache type** (q8_0).  Not the increment (a forced full `[0, n_bid)` refill each step reads the identical number), not the delivery fusions (`GGML_CUDA_DISABLE_FUSION=1` on both arms: 0.003834), not hipBLASLt (the pinned arm reproduces at 0.006457): the difference is inside the kernel's own pass 1-3 replication.  Its header asserts equivalence to the fused `INDEXER_SCORE` **raw pass**, and `INDEXER_FILL` has no `test-backend-ops` case and no CPU reference, so chain-equivalence has never been measured | delivery numerics / kernel equivalence (the qwen4exp derived cache, blocks `0012`/`0014`) | **OPEN (issued 2026-12-08 at the PR #457 review; contained at r456)** -- the prefill arm now ships **OPT-IN** (`LLAMA_QSA_PREFILL_POOL=1`, default off), so the delivery default reads **0.000000 / 100.000 %** against the chain at f16 and q8_0 and no consumer gets the divergence; the opt-in keeps the -563 MiB compute buffer and the `O(ubatch)` indexer work at 1M ctx, at a measured throughput cost of nothing (63k `-sm layer`: 5931.5 t/s without the pool vs 5967.3 with it).  What is owed is the exactness: an `INDEXER_FILL` op case with a chain-reference fixture (the instrument that would have caught it -- the op has no `test-backend-ops` case and no CPU reference today) plus a pass-by-pass bisect of pool / norm / rope against the `mean -> rms_norm -> rope_multi` chain.  The decode arm compares against the fused `INDEXER_SCORE` raw pass (same theta/norm code), so it cannot see this class either, and its byte-identical-to-the-chain claim is what this measurement contradicts.  **Closes when** the op case exists and the prefill arm reads 0.000000 with the pool ON.
| **363** | `-of`/`--optional-features` exists with ONE tag (`tp-ffn-even`); the delivery's other env-only opt-in features are still environment-only, so a user who reads `--help` still cannot find them | tooling / docs (delivery) | **OPEN** -- migrate them one at a time: add the row to `common_optional_features()` with its switch, confirm the tag produces exactly what the env var produces (the arm `gate-ffn-even-split.sh` C-section runs), and delete the row if the feature gets a first-class option; candidates are the opt-in switches `ENVIRONMENT.md` already marks as such (§4 `LLAMA_KV_N_PAD_MIN`, §7.6 `--wmma-verify`-adjacent switches are options already, §1.2's arena knobs, block 14's `LLAMA_KV_SPILL_RAM_PCT`); §363 |
| **378** | the `wip/prefill-decode-arms/` two-arm server **corrupts output under heavy concurrent load**: the maintainer reproduced a corruption on 2026-11-24 by pushing it hard (pair ON, concurrent prefill + decode; the candidate otherwise passes its own crash/state/text/gate ladder).  No reproducer, no captured failing run and no localisation yet -- this is the campaign's last known open defect and it is why the artifact ships as BETA | beta candidate / correctness | **OPEN -- TWO SUSPECTS, one now fixed.**  **SUSPECT 1 (r363): block 14's attendance pool served STALE K/V after any batch that wrote the KV mirror without resolving through it (a prefill chunk, the QSA dense/shortcut arm) — i.e. exactly a slot re-prefilling cells another slot left resident, which is what a pair under concurrent prefill + decode does constantly.  The pool WAS ON in the corruption run: `LLAMA_KV_REGION_POOL=N` (`--kv-region-pool N`) is the same switch as `--kv-attendance-pool on` (the numeric size is IGNORED since r247, the placement is not), and this box's Flash-Next IQ4_NL `runme` sets `LLAMA_KV_REGION_POOL=32768`.  It is FIXED in block 14 (r363, `ggml_kv_pool_drop`, GitHub PR #369) and the pool ALONE is measured to corrupt an answer (225-228 M VERIFY mismatches on the r362 tree, 0 with the fix, gfx1201 and gfx1100) — see §378.**  SUSPECT 2 is the pair itself, still needing a REPRODUCER first (the shape, the request pattern and the symptom are not recorded beyond "pushed hard"); then the usual split: text/KLD oracles on the same shape, the gate that owns the mechanism, and `INVARIANTS.md` for the fact.  **AND AS OF THE r369 PORT (2026-11-27, `WORKLOG.md` 261127.023) THE PAIR NO LONGER SHARES THE STAGED TRANSPORT** -- `llama_context_disable_staged_transport()` puts both arms on the plain whole-table/gather transport because r369's pipeline slots, transport region and Meta ring are backend state booked per scheduler -- so the slot-aliasing and the release race are gone *by construction*, which removes a whole candidate mechanism for a two-arm-only corruption (a re-test should start from the ported artifact; nothing published was ever affected, and the port also measures 33 % faster prefill on the pair's host-expert arm).  Re-entry: any pair run that returns text differing from the single-context server at the same seed, or a `state-split`/`arms` gate failure that is not reproducible on the pair-off arm |
| **379** | `ggml_cuda_try_fuse` still costs ~7 ms per `graph_compute` on the 27B (~890 calls) even with the GDN norm-gate fold switched OFF: *other* matchers count readers over the whole graph too, and every count is a full node walk | performance / host time (delivery) | **OPEN** -- take the reader counts ONCE per graph (a per-graph `count_uses` cache, or a single pass that fills every tensor's count) and let the matchers read it instead of walking. It is a matcher-design change, not a fold: it must keep every matcher's decision identical (the r355 instrument -- re-run the pre-change matcher at every accept site and compare -- is the cheap oracle), and it pays only where the node loop runs (`GGML_CUDA_DISABLE_GRAPHS=1`, prefill, verify, recapture). Left out of PR #361 for that reason; `archive/work/gdn-norm-gate-once/`, `INVARIANTS.md` r355 |
| **382** | block 12's tool-text protection is a WORKAROUND for a missing piece: the renderer already carries `common_chat_prompt_part::is_input` ("from user input, special tokens inside must not be parsed") and nothing consumes it, so a tool result's special-token strings have to be marked and re-tokenized by hand | correctness / design (delivery) | **PARKED** -- the real fix is per-PART tokenization: one flag in `llama_vocab::tokenize`/`tokenizer_st_partition` meaning "no special-token matching at all" (today `parse_special=false` still matches USER_DEFINED ones), then tokenize `out_session.prompt().parts` with it on every `is_input` part.  That removes the marks, the second template render, the intactness heuristic and the space fallback, and covers `user`/`system` text too; take it at a re-base or when upstream offers a tokenizer-side switch -- `§382` |
| **384** | a **Gemma4** server **aborts** (`src/models/gemma4.cpp:646`, `GGML_ASSERT(full->buffer && ggml_backend_buffer_is_host(full->buffer))`) when **two sequences are co-batched under `--kv-unified`** — plain, no MTP, no speculation; `-np 4` without `-kv-unified` is clean, and one sequence at a time is clean | upstream (the multi-seq prune optimisation, `ggml-org/llama.cpp` #32342) | **OPEN** — found 2026-11-26 while stress-testing PR #370's admission path (the overlap never even reached a deferral); an `upstream/` candidate is the way out |
| **387** | the r369 exposure rule stages at 80 % coverage where the GATHER measured +2.1 % better: the 38 µs/token crossover is one global default, while the tensor-split measurement puts its own crossover at ~70 % coverage (the rule predicts ~78 % for that set) | performance / architecture (delivery) | **OPEN** -- needs a per-tier calibration: the same `GGML_SCHED_STAGE_EXPOSE_US` is right for a one-device host-expert shape and ~10 points late for a two-card `-sm tensor` split, so either the threshold becomes a function of the staging form (slots vs `stage_input`) or it is derived from the measured link and the split's own byte volume.  Any change owes a re-measurement of the 40/60/80/100 % curve (`archive/work/flash-next-prefill/RESULTS-session7.md` §6).  **EVIDENCE ADDED 2026-11-27 (r371-beta, `WORKLOG.md` 261127.023):** on a **pool-backed** 1-GPU tier (35B-A3B Q8_0 `-ncmoe 40 -ub 2048`, one 5246-token prompt) the rule picks staging where it costs **33-39 %** -- 2888 t/s prefill / 71.0 decode with the pipeline against 3855-4157 / 71-85 with the gather, at 82.8 % arena coverage and a selector verdict of `163.1 us/tok vs 38.0 -> STAGE` -- so the defect is not only a late crossover: a staged fill copies the whole routed table per split per ubatch while the arena already holds the set.  Two further facts from the same session belong to this row: (a) the selector answers **stage** even when no staged transport is REACHABLE (the disarm that produced the numbers above had to add `no_staged_transport` to the decision, or "stage" silently meant the serial whole-table upload: 1436 t/s); and (b) the verdict is **not reproducible run to run** with identical flags and an identical slab/arena layout (the same `GGML_SCHED_PIPELINE=0` arm read 4157 t/s once and 1436 t/s later), because the `moe_cache_residency` figure the rule divides can arrive before or after the host pool's mirror registration and flips its `host_bytes <= covered` early-out -- so any transport A/B on a host-expert tier must print `GGML_SCHED_STAGE_SELECT_DEBUG=1` per run.  **r381 update (GitHub issues #388/#389): the two halves this row named are CLOSED and the crossover half is what remains.**  (a) A link whose fill cannot hide behind the prefill's compute no longer stages at all: the fill's own rate is measured at load and below `GGML_SCHED_STAGE_FILL_GBPS` no transport region is carved (`scripts/gate-stage-keepup.sh`, `INVARIANTS.md` r381), which is exactly the row's 33-39 % evidence case -- a pool-backed 1-GPU tier whose fill is latency-bound.  (b) The verdict IS reproducible per run now that the line is INFO at `-lv 4` (no debug variable) and the gather's sample is kept as the minimum at the widest width, so the "`host_bytes <= covered` arrives before or after the pool registration" flip is visible in the log rather than inferred.  **Still open: the per-tier crossover** -- one `GGML_SCHED_STAGE_EXPOSE_US` (38) for a one-device host-expert shape and a two-card `-sm tensor` split whose own crossover is ~70 % coverage, i.e. the fallback rule is ~10 points late there -- and it still owes the 40/60/80/100 % curve re-measurement (`archive/work/flash-next-prefill/RESULTS-session7.md` §6) on whatever tier the calibration is made a function of |
| **388** | the tensor split gets the staging transport's DEPTH/region/selector win but not its **fill-ahead** and **in-place consume**, and both are structural rather than shortcuts: the Meta drain consumes every pending entry per `graph_compute` (a prefetch is drained early and serializes), and the in-place redirect is measurably wrong for an offloaded expert table | architecture / performance (delivery) | **OPEN -- the follow-up campaign is `wip/tensor-split-stage-overlap/`** (scoped, not started: its `README.md` is the plan)  Prerequisites: a per-split drain plus a `stage_prefilled` split flag for the fill-ahead, then the in-place consume behind clean-text + tail checks.  Worth the +8.1 % the staged form already measures at 40 % coverage, extended to the shapes where the gather still wins |
| **390** | `optional/two-lane-prefill` (`0100`) **LIVELOCKS on a host-expert tier**: a pair shares its backends between the two lanes while the staging transport's slots are per BACKEND, so the lanes alias one slot and the routed host-weight path's synchronous ids readback then waits behind the other lane's queued work.  Measured on the r369 port (3 x R9700, `-sm layer -ts 1,1,1 -ot blk\.0\.attn_q\.weight=ROCm0`, 35B-A3B Q8_0 `-ncmoe 40 -b 2048 -ub 2048`): lane 0 idles at **3 W** while lanes 1/2 spin at **100 % / ~90 W** with no progress | optional artifact (not the delivery) | **OPEN -- the pair is REFUSED on that tier since r369** (`LLAMA_PREFILL_LANES ignored (... host_experts = 1)`), which is honest: this artifact's record measures staging on that arm as a 14.6 % LOSS, so nothing is given up (the two-arm server measures the same trade on its own host-expert arm at r371-beta: 2888 vs 3855-4157 t/s prefill for staging vs the plain transport, `WORKLOG.md` 261127.023).  Re-entry: only if a host-expert pair is ever wanted -- then the slots must be partitioned per lane (a lane offset, depth <= 2 each) and the ids readback made lane-local, and the arm needs its own gate (the current one refuses it, so the defect cannot regress silently).  `optional/two-lane-prefill/README.md` ("Which layouts it reaches") |
| **394** | the per-token **embeddings read is mis-sized for any model whose `n_embd_out != n_embd`** (qwen4exp/hc: `n_embd_out` = `dsv4_hc_mult x n_embd`, so 10 240 vs 2 560): `decode`'s read asks `n_outputs * n_embd_out * 4` bytes of `result_embd_pooled`, whose rows are `n_embd` wide.  At `n_outputs > 1` it trips `ggml-backend.cpp` "tensor read out of bounds" and aborts the request; at `n_outputs == 1` it does not assert and **silently returns 4 tensor rows as one embedding row**; the pooled modes (MEAN/CLS/LAST) offset by `n_embd_out` as well, so they are mis-sized too | model / embeddings (delivery, **entirely upstream code**: the reader, the pooled-tensor builder and the qwen4exp `n_embd_out_impl` line all blame to upstream commits) | **OPEN -- DEFERRED by the maintainer 2026-11-28 to the upstream re-base** ("the situation may change").  Reproduced on `bin-r378base`, so it precedes our blocks, and the whole delivery has **no embeddings coverage at all** (no gate, no test greps `--embd` / `/embedding`), which is why nothing caught it.  Re-entry: check the re-based tree first -- if upstream still sizes that read by `n_embd_out()`, decide between an `upstream/` candidate (the reader should use the TENSOR's row width, or the graph should expose the embd at `n_embd_out`; that is upstream's design call) and a local fix, and either way add the missing arm (a multi-token `/embedding` request or `llama-bench -p 512 -n 0 -embd 1` on a split, plus a 1-row arm) or the fix cannot be held.  `INVARIANTS.md` r379-wip `261128.020` item 6, `WORKLOG.md` `261128.020` |
| **395** | the batched state copy carries **two destination paths** -- the per-device packed set (r379, default) and the single region it replaced -- and `LLAMA_STATE_STAGE_PER_DEVICE=0` is the only way back | cleanup (delivery) | **OPEN -- the deletion is due ONE RELEASE AFTER THE FLIP**, i.e. at r380 or later: the kill switch must first run a release so the old path's behaviour is not lost mid-flight.  Delete the switch, `state_stage()`/`buf_state_stage` and the single-region branches in `llama_io_write_host::flush_async` / `llama_io_read_host::flush_async`, then decide whether `ggml_cuda_rows_to_host`'s `per-row` arm still has a caller (the kill-switch arm reaches it 1 760 times, so its census is the evidence a deletion needs) and whether the `staged` arm keeps its pageable caller.  `patches/README.md` block 12, `DIAGNOSTIC.md` §4 |
| **405** | the fused arms DECLINE a scaled matmul: upstream moved the weight scale onto the matmul operand (`ggml_get_src_scale()` = `src[2+i]` dense / `src[3+i]` id) and the delivery's folds refuse it rather than run without it, so the scale is applied by upstream's post-pass | performance / delivery | **OPEN — PARTLY CLOSED at r402.** The MoE down + weighted-reduction fold now THREADS the scale (issue #408: it was the site that ran without the operand, and the operand is a *correctness* requirement there, not a speed one — decode PPL moved 25 %), and the class is closed at the dispatcher: `ggml_cuda_try_fuse()` declines a scaled matmul node, as do the two SWIGLU-to-down-MMQ folds that elide the down node. What remains is performance: threading the scale into the `mmvf`/`mmvq`/`mmq` gate+up, +bias and +MUL epilogues, which must keep `ggml_cuda_mm_scaled()`'s decline contract for the forms it cannot fold (T-47). Re-entry now has hardware: gemma-4-26B-A4B QAT carries a per-expert down scale, `gate-mwr-exact.sh` arm F measures it —   **NARROWED at r415 (PR #417)**: the *plain* fold is back — `ggml_cuda_should_fuse_mul_mat_vec_q()` takes a `scale_arm` argument, so the two plain-fold callers (`ggml_cuda_mul_mat`, `ggml_cuda_mul_mat_id`) fold the NVFP4 scale in the MMVQ epilogue again (bit-identical: it is the same per-row multiply `ggml_cuda_op_mul_mat_scale` does), while every gate/up/+bias/+MUL/MMB arm still declines. So what remains is exactly the *fused* arms' epilogues — `GGML_CUDA_MMVQ_SCALE_FOLD=0` is the A/B arm (`DIAGNOSTIC.md` §40) — §405 |
| **410** | `src/models/qwen4exp.cpp`'s `LLAMA_SEQPAR` gate tests `split_mode() != LLAMA_SPLIT_MODE_TENSOR`, so the delivery's sequence-parallel prefill declines under `-sm relaxed-tensor` even though the two modes place weights identically (`src/llama-impl.h`'s own rule says every *is this the tensor path?* check must use `llm_split_mode_is_tensor_like()`) | delivery feature / decision (block `0300`) | **OPEN -- the maintainer's call**: converting it *engages* an unvalidated delivery feature on a mode it was never measured on, so the refresh at the 261130 re-base (`archive/work/upstream-rebase-261130/`, `D108`) left it declining with a census message.  The instrument if it is to be enabled: a Flash-Next (`qwen4exp`) `-sm relaxed-tensor` arm against `-sm tensor`, same text + `gate-prefill-logits.sh` -- §410 |
| **417** | **upstream `922cff91e`'s block-size ladder** for the fused `RMS_NORM + MUL + ROPE` kernel (`WARP_SIZE`/`2*WARP`/256/1024 plus the `supports_mrope` compile-out) is **not** in the delivery: it is a launch-config change to a measured fast path and the fused path has no op-level instrument, so it was not taken at `A106` | performance / measurement | **OPEN — owed A/B**: an op-level read (kernel census / VGPR / `test-backend-ops`-shaped arm) on the delivery's shapes before the ladder can land.  `LEDGER.md` obligations register  **Renumbered from a duplicate `#403` at r400** (the typed-instance FA port kept `#403`, CLOSED 2026-12-06; the two rows collided and a duplicate handle cannot be sorted or referenced) |

## Handle numbering

**`#400` is CLOSED (r383, 2026-11-29), issued and closed in the same re-cut**: the writer-driven attendance pool
existed to remove the one `0012` -> `0014` block-closure edge, and the layer re-cut removed that edge by
**attribution** instead (R2(c): the `kv_pool_invalidate()` calls arrive with block 14, so `patches/BLOCK-CLOSURE-ALLOW.tsv`
has no rows and the cut reads 0 with `--allow /dev/null`).  It is a design option, not a layering requirement
(WORKLOG.md 261129.040).  `#397` is CLOSED too (done by construction: the layer blocks are the hoist).  **The next
free handle was `#402` (`#402` was the Vulkan `GATED_DELTA_NET` validation row, issued the same day and retired at
r418 when its premise was refuted by measurement), so the D104 port's `q8_0` prefill investigation took `#403`.
**`#403` is CLOSED** (2026-12-06, `WORKLOG.md` 261206.006: same-day control recorded, the loss reproduced at
1.082x/1.101x on its two shapes and localised to codegen at the 256-VGPR cap, the dead-tile-instance removal decided
not to be done -- `archive/work/upstream-rebase-261130/Q8-PREFILL-FOLLOWUP.md`).**
**New handles append after the highest issued so far, so the next free handle was `#400` (`#399` was the aged `gate-mwr-exact.sh` pre-r324 text anchor: **issued and CLOSED the same day**, 2026-11-29 -- the maintainer ruled the anchor stale on the evidence in `WORKLOG.md` 261129.024, and the gate re-baselined and re-run green) (`#397` is the block-layer dependency / MMB-cache hoist follow-up, `#398` the few-row MMQ WMMA band-purity question) (`#395` is the old state path's deletion below, `#396` the deferred FA instantiation-structure campaign, `#394` is the qwen4exp
embeddings read below, `#393` the `draft-lilicorr` arm) (`#391` was the beta two-arm server's r369 port, CLOSED at r371-beta (WORKLOG.md 261127.023), with one wake left: the 3-device `-sm tensor` shapes and the Meta `stage_input` ring were unreachable on the box the port was verified on; `#390` the `0100` host-expert pair livelock it refuses, `#392` the credit-trailer backfill, CLOSED at r370 (WORKLOG.md 261127.021), `#389` was the `0100` port and is CLOSED at r369 (WORKLOG.md 261127.019), `#388`/`#387`/`#386`/`#385` are the r369 plumbing rows, `#383` is the tool-text protection's role-scoped limitation, `#382` its parked redesign, `#381` was block 17's owed gfx1100 arm and is CLOSED at r372 (`WORKLOG.md` 261127.025, the `fingon` gfx1100 run: 12/12 arms, NMSE exactly 0), `#380` was block 17's unverified CUDA build and is CLOSED at r400 (`WORKLOG.md` 261201.008: this delivery is AMD-only and no box here has an NVIDIA device or a CUDA toolkit, so the item could never be validated, and the r383 layer restructure moved the ternary path to block `0009` anyway) `#379` is the whole-graph reader-count cache the matchers still owe, `#378` the two-arm server's corruption under heavy load, `#377` the missing `gate-seqpar` prefill-logit base, `#376` the block-17 promotion-time fold, `#375` the cache-off page fault).  `#364`-`#372` and `#374` were issued for the block-17 follow-ups and **retracted (void) on 2026-11-23**; a number is never reused.**  `#NN` is a permanent handle: a `WORKLOG.md` entry that cites `TODO #74` still means the same
subject after that item has closed and left this file.  The recent ones, so the sequence is auditable:

* **`#449` was issued 2026-12-06 at HOP-7** and **CLOSED** (2026-12-07, `WORKLOG.md` 261207.013): the per-hop ladder's missing model-load arm for a `supports_op` narrowing is now an `AGENTS.md` -> *Pick the gate* row (a `supports_op`/`offload_op`/`supports_buft` narrowing is a CAPABILITY change whose oracle is a load / a graph placement, never `test-backend-ops`, which builds its own tensors) plus ladder step 5b in `archive/work/upstream-rebase-261206/PROCEDURE.md` §5.1 -- the HOP-6 Qwen4 load break it would have caught.  **handles `#441`-`#443` were issued 2026-12-06** (r443 and the 261206 re-base campaign): `#441` the
  `promote-patch.py` tool, `#442` gate 47's missing symbol resolution (**CLOSED at r444**, `WORKLOG.md` 261206.022:
  the gate now runs `check-shlib-symbols.sh` over its own build and clears stale versioned libraries first),
  `#443` the `gate-arch-variants.sh` re-buy deferred to the next major checkpoint (below).  **`#444` (CLOSED 2026-12-07, `WORKLOG.md` 261207.006 -- the pool-lifetime repair, `INVARIANTS.md` r445) / `#445` were issued 2026-12-06 at HOP-2**
  of the same campaign: `#444` the `test-llama-archs` fixture abort (the r414 LIFO class at a second site,
  which costs `gate-fused-probe-splits.sh` its fixture ladder), `#445` the qwen4exp PLE conv's
  hybrid-vs-retire question that D205 parks.  **`#446` is CLOSED** (2026-12-07, `WORKLOG.md` 261207.017, `INVARIANTS.md` r450): the mask-less many-query
WMMA launch's RDNA3 `% 16 == 8` head defect is a DELIVERY bound, not upstream's launch -- block `0004`'s
`VKQ_C` sizing used `DV` where the three loops that index it iterate to `DVp = GGML_PAD(DV, 16)`, so head 72
asked for 5 accumulators of a 4-element register array (head 40: 3 of 2) and the op matrix read `ERR 0.40-0.66`
on gfx1100/gfx1151 while being 4.4-4.6x FASTER than the tile kernel.  The fix is one operand (`DVp`) plus a
`static_assert` on the span, with the dispatch untouched (D209's ruling: no restriction, no head exclusion, no
TILE fallback); the op matrix is green on all three arches (7763/7763 gfx1201, 7699/7699 gfx1100 and gfx1151,
MMA_F16 on the default arm and TILE on the `GGML_CUDA_FA_WMMA_256=0` control), the 15-arm shape/dtype sweep is
1826/1826, and the canonical prefill-logit point is bit-identical.  The two heads' by-name exclusion in the GQA
rule is now ARITHMETICALLY unnecessary (a probe that lifts it passes) and lifting it is a separate dispatch
decision.  **`#445` is CLOSED** (2026-12-07, `WORKLOG.md` 261207.014): the three-arm op-level A/B on the qwen4exp PLE shape is measured -- the delivery's fold keeps prefill parity with the unfused chain (2849.50 vs 2848.00 `pp2048`), gains **+3.6 %** at decode (95.64 vs 92.30 `tg64`), and upstream's `im2col`+`MUL_MAT` form is a **4.2-4.7 % prefill LOSS** (2733.85 `pp2048`) -- so D205's decline is confirmed by measurement, no hybrid matcher is owed (it would be dead code on a graph this delivery does not build) and no delivery code is dropped (`benchmarks/2026-12-07-ple-conv-two-form-ab.md`).  **`#446` was issued the same day at HOP-4** (the
  mask-less many-query FA arm that upstream #32930 newly enables on AMD: mechanism + a 4.4-4.6x op-level win
  proved, the numeric arm still owed).  **`#447` was issued and RETRACTED the same day at HOP-5** (`WORKLOG.md` 261206.016): it proposed an RPC-coverage row for upstream #32532's `SUPPORTS_OP` / `graph_preprocess` path, but the delivery changes nothing in RPC beyond the documented `RPC_PROTO_PATCH_VERSION` constant -- RPC is upstream's code verbatim, so its coverage is upstream's business and not a delivery obligation.  Per the policy a retracted handle is VOID and is never reused.  **`#427` is CLOSED** (2026-12-06, HOP-6: the `past_is_cell` port is carried as `111f42974` and the oracle that replaced its nominated census -- which does not exist -- is `test-backend-ops -o SHORT_CONV` 82/82, `WORKLOG.md` 261206.018).  **`#448` was issued and CLOSED the same day at HOP-6** (2026-12-06, `WORKLOG.md` 261206.018): the hop's test-signature fix surfaced a real defect -- the fully-masked-group FA bitmap is built from ONE mask head and applied to every head -- and the maintainer's call was to fix it there; it ships as the carry commit `f824199cb` and is owed to block `0004` at the HOP-8 re-cut.  The next free handle is **`#452`**.  **`#451` was issued at HOP-10** (2026-12-07) and **CLOSED at the re-cut** (`WORKLOG.md` 261207.004): the D207 retirement's five `FILE-SET-RETIREMENTS.tsv` rows are in, and the `--accept`s it owed are moot -- the re-cut's rung check reads **0 unexplained** against the whole-check allowlist.  **`#452` (the re-cut) is CLOSED by the same entry**: `set^{tree}` == the carry tree `ab818602b`, the strict apply at `8e821c729` reproduces it, and the optional artifacts apply strictly on the new tree.  The next free handle is **`#455`**, because **`#454` was CLOSED** (2026-12-07, `WORKLOG.md` 261207.010) by moving it to `upstream/README.md`: an upstream-PR candidate is recorded there, never as an open `TODO` row.  **`#444` is CLOSED** (2026-12-07, `WORKLOG.md` 261207.006): the `test-llama-archs` fixture abort is repaired in the code (a cached pool block is released only when the pool says it is the newest live allocation -- `INVARIANTS.md` r445), `gate-fused-probe-splits.sh`'s fixture ladder is now **PASS** (recorded as a PASS, not REPORTED) and its seven server arms are green with **`NGPU=3`**.  **`#450` was issued at HOP-9** (2026-12-07, `WORKLOG.md` 261207.001) and **CLOSED** (2026-12-07, `WORKLOG.md` 261207.012): the `gate-prefill-fairness.sh` `share split` check's false 10/13 tail-step reading is repaired to the max-min invariant it claims (each step judged against the split's own fair share, a capped tail slot checked rather than counted uneven), the arrival race in `measure_share` is discarded and re-run, the 80 %-of-steps floor is gone, and `--self-test` now replays both criteria on synthetic censuses so it must reject the pre-fix ruler -- measured **10/10 consecutive PASS** plus a FAIR=0 control that still fails on `admission`, `fairness` and `share split` (`DECISIONS.md` D206 CLOSED).  **`#453` is CLOSED** (2026-12-07, `WORKLOG.md` 261207.008): the `MUL_MAT_ID` capture-path failure is repaired in the graph replay IDENTITY -- a captured graph's per-source guard now carries the source's TYPE, because `data`/`ne`/`nb` alone cannot tell `iq3_s` from `q3_K` (both 110 B/block) or `f16` from `bf16` (both 2 B/element) -- and `-o MUL_MAT_ID` reads **1506/1506 on every ROCm backend with graphs ON** (`INVARIANTS.md` r446).  It is folded into blocks `0012`+`0016`, and the same gap in unadulterated upstream is recorded in
  `upstream/graph-replay-src-type/` -- **not** as a `TODO` row: an upstream-PR candidate is a `upstream/` artifact, and
  this file tracks only delivery work (`#454` was issued for it and is CLOSED with that move).
* **issued and retired the same day** (2026-11-16): `#337` — the attendance pool *does* engage on
  Qwen3.8-Flash-Next under `--kv-unified`, so the "cannot be exercised" premise was wrong; the arm and its
  numbers are in `archive/work/session-scheduling/`.
* **`#329`** retired at r312 (`WORKLOG.md` 261118.005) — *refuted*, not implemented: at 2..4 verified columns the
  K-split `mmvq` kernel is already at 92-98 % of the DRAM roof, so no narrower tile or dot-product low-band arm
  has anything to win; the family stays opt-in and width-split, and what shipped instead is the measured
  **per-type** `auto` floor (5 / 5 / 8 / 8 / 8).  Record: `archive/work/rdna4-wmma-verify/LOW-BAND-2026-11-18.md`.
* **`#345`** (issued r308 -- the 256-dim band) retired at **r315** (`WORKLOG.md` 261118.010): implemented as the
  class's per-layer work gate, with its preferred route (an adaptive `P`) refuted by measurement.  It was
  mistakenly listed here as retired at r311 while the open table still carried it; the r315 record is the
  authoritative closure.
* **`#346`** (issued r315 -- the band's fixup period `P`) retired at **r316** (`WORKLOG.md` 261118.011): the
  quantized types' `P = nsm` shipped as `nsm/2` (one constant for every K/V type), chosen on the deep
  attention-bound arm; **`P` 8 was measured and rejected**, and the 2-byte family's own verify-width optimum is
  recorded in the benchmark rather than acted on.
* **`#338`-`#340`** retired at r301, **`#341`** (issued r303) retired at r309 (`WORKLOG.md` 261117.008).
* **`#335`/`#336`** retired at r298 — an alias ROLE gap in the expert cache, `WORKLOG.md` 261116.005;
  **`#282`** at r299 — the mid-run latch's mixture is gated on the logits, `WORKLOG.md` 261116.006.
* **`#349`** retired at **r333** (`WORKLOG.md` 261121.012): the arm was asserting a concurrent two-slot text
  hash under `--kv-unified`, which `GREEDY-PURITY.md` **§38** forbids; the fix is `--no-kv-unified` plus a
  deterministic admission (pinned `id_slot` + a warm-up request that holds the scheduler while both real
  requests queue), and the item's own prescribed fix (release slot 1 on slot 0's first streamed token) was
  implemented and **refuted by measurement** first.  `#351` and `#353` were retired at the same time (no
  reminder owed for either: the `flint`/`0300` question is a maintainer call at each re-base, and Inkling-2
  support is upstream and arrives with the next re-base).
* **`#342`** (r303) and **`#343`** (r304) are the newest still tracked; `#342` is WAITING on upstream, `#343`
  is an accepted limitation.

**Two allocation mistakes are on the record, and both are left in place because renumbering would break the dated
records** (the commit messages that cite them are immutable).  The r187-r189 sessions allocated `#190`-`#196` (and
`#218`) as if the sequence had run past `#119`; they are `#120`-`#127` wherever the file was later corrected.  The
2026-11-02 session allocated `#268`/`#269` out of sequence in the same way.  Neither set is reusable.

---

## 116. Native FP8 E4M3 for RDNA4 — PARKED behind a GEMM regression (campaign `wip/fp8-support/`)

**Status: parked (2026-09-26).  Not scheduled, not in `patches/`, and nothing may be applied from it without an
explicit go-ahead (`AGENTS.md`, WIP rules).  The campaign is `wip/fp8-support/` (`README.md`, `PLAN.md`,
`HANDOVER.md`, `RESULTS-2026-09-26-rebase-gate.md`).**

**Why it exists.**  Single-request prefill is **70-81 % `mul_mat_q`** (sibling campaign
`archive/work/prefill-gap-attribution/`), so the vLLM gap is a GEMM problem, and the int8 MMQ is
**epilogue-bound**: every per-16 quantization pays a scaled dequant epilogue in the MMA path (~57 TFLOPS
against Q8_0's 83 and F16's 107 — `archive/work/per16-f16-mma/`).  FP8 tensor cores need no int8 dequant epilogue, gfx1201's fp8 WMMA peak is
~171-370 TFLOP/s-class against the int8 MMQ's ~41.5 T-MAC/s, llama.cpp has **no FP8 weight type at all** (so
today's "75 % of vLLM" comparison is engine *and* precision), and the port already measured **+13-17 % prefill
over Q8_0** on a 4B / gfx1201 on the maintainer's `cllm` branch (last touched 2026-08-06, base `6ea215d17`).

**What exists.**  `patches/` = the original 23-commit `cllm` series (provenance; `~/cllm` tip `7c17faffc` is
one unpushed commit ahead of `origin/cllm` and is the source of truth), `patches-rebased/` = the delivered
re-base: **13 commits, 37 files, +5374/-12**, on the r9 base, with the 10 superseded commits (chunked GDN,
ssm-conv, perf docs) dropped because block 02 ships a newer and different GDN.  The port is
`GGML_TYPE_F8_E4M3` (43, self-contained `[f32 scale][128 fp8]` blocks), `ggml-cuda/fp8.cu` (`mul_mat_fp8_wmma`:
CTA 128x64, 8 warps, `GROUP_M=4` pid swizzle, 16x16x128 tiles, register-staged, repacked weights; plus
`quantize_fp8` activation staging and a `dot4` GEMV for decode), direct HF safetensors loading, a
`convert_hf_to_gguf.py --outtype fp8_e4m3` path, a CPU quant + `GET_ROWS` (bit-exact vs CPU), and RDNA4 gating
(compile-time `RDNA4` + runtime `CC_IS_RDNA4`, scalar fallback otherwise).

**Where it stopped (gate 2 fails).**  4B, `pp512`, gfx1201, same box: Q8_0 **8146 ± 221** (the `cllm`-era
figure was 6177, i.e. the delivery's MMB/GEMM work is +32 %) vs `F8_E4M3` **5607 ± 15** (the `cllm` figure was
7184-7260) — **0.69x** where it used to be **1.16x**.  The machine is not the problem, the fp8 path is: the
kernel runs ~65 TFLOP/s here against the ~77 the old notes recorded **on the same source**, and
`fp8_repack_weights` takes **7.3 %** because it appears to run **per call** instead of once (it is meant to be
a lazy one-time layout change cached on the context — check `fp8_backend_cuda_context::fp8_repack_buf`
invalidation on the newer base).  GDN/ssm is 3 % and attention 1.3 %, so this is GEMM + repack + staging, not
the dropped commits.

**Next actions** (`PLAN.md`, in order): (1) interleaved A/B of `mul_mat_fp8_wmma` on the re-based tree against
`~/cllm` at the same `pp512` to isolate codegen vs launch configuration; (2) fix/confirm the repack caching
(target its 7.3 % to ~0); (3) re-run the 4B gate (fp8 must beat Q8_0 again); (4) only then convert
`/llm/models/Qwen3.8/27B/FP8/` and measure `pp8192` against the int8 baselines (Q8_0 1371 / Q6_K 975 /
Q4_K_XL 1254 t/s), which is the number that decides the campaign; (5) lift AITER's gfx1201
`A8W8_BLOCKSCALE` tiles / `GROUP_SIZE_M` / `kpack` (target `mul_mat_fp8_wmma` ≥ 110 TFLOP/s effective; AITER's
Triton reaches 121-137 against our 77-98).

**Risks / constraints.**  The **conversion is the correctness cliff**: HF fp8 (per-tensor/per-channel weight
scales, dynamic per-token activation) → the 128-block `block_f8_e4m3` grid, and a wrong scale mapping produces
plausible-but-wrong text — so the oracle is PPL against the vLLM fp8 record (fp8 6.2250 vs Q8_0 6.2464) plus the
same-seed greedy gate, never "it runs" (there is **no CPU oracle** for an fp8 `MUL_MAT`).  FP8 is a different
numerics path, so it can never be bit-identical to int8 and the purity contract is a PPL/oracle comparison.  A
**non-RDNA4 policy** (reject vs dequantize rather than a silent scalar fallback) has to be settled before any
promotion.  "Dequantize to bf16 + hipBLAS" is a **trap** — upstream already measured that on RDNA4 MMQ beats
dequant+hipBLAS (`ggml-cuda/mmq.cu:608`, PR #18537) — so the win must come from the native WMMA GEMM.  And the
4B result may not scale (the 27B has different shapes, a bigger lm_head and more attention).  Promotion shape,
if it ever gets there: a new weight type + kernels + loader + converter is a **large block** and a maintainer
call.

**The index row's detail (kept here so the table can stay a dashboard):**

native FP8 E4M3 for RDNA4: a `GGML_TYPE_F8_E4M3` weight type plus an aiter-style `mul_mat_fp8_wmma` GEMM (campaign `wip/fp8-support/`)

**Kind:** performance / new type.

**PARKED** (2026-09-26).  Re-based onto the delivery as 13 commits (`~/llama-fp8`, branch `fp8-rebase`), builds clean on gfx1201, fully RDNA4-gated — but **gate 2 fails**: on a 4B the fp8 arm is **0.69x Q8_0** where the pre-rebase `cllm` branch had **1.16x**, because the delivery's MMB/GEMM work lifted Q8_0 **+32 %** (8146 vs 6177 t/s pp512) and the fp8 WMMA path did not follow (5607 vs 7184-7260).  Kernel trace: `mul_mat_fp8_wmma` 71.9 %, **`fp8_repack_weights` 7.3 % (running per call instead of once — the likely bug)**, staging 3.3 %, FA 1.3 %.  Not delivery work: nothing here is in `patches/`.  Resume: A/B the GEMM against `~/cllm`, fix the repack cache, re-run the 4B gate, only then convert and measure the 27B.  Detail in §116

The index row also recorded the r209-era kernel trace split: `mul_mat_fp8_wmma` **71.9 %**, `fp8_repack_weights` **7.3 %**, staging **3.3 %**, FA **1.3 %**.

## 273. Three prefill transports where one should do

**Three prefill transports where one should do**: a host-resident expert table's prefill is served by the device gather, the staged fill or the scheduler's bulk upload, selected by `GGML_SCHED_DEVGATHER` x `GGML_MOE_CACHE_STAGE` and a tier test — each wins somewhere, so no single default is right.  Measured on r234: bulk wins at ≤ 67 % arena residency (+16 % at 44 %, +6 % at 67 %, 1 and 2 devices, both box phases), the staged fill wins at ≥ 83 % (up to +10 %; at 99 % it sends 0.0 % of the bytes over PCIe), on the pool tier the staged fill is mandatory (the alternative is the per-expert pinned bounce, 5-10x slower), and the gather is the pool default that wins at `-ub` ≤ 4096.  The trade is **bytes saved vs transactions issued**, and the resident set is scattered so the complement cannot be coalesced

**Kind:** architecture / delivery — a transport consolidation.

**OPEN — the current direction (2026-11-08, `TODO` #296 -> this row).**  The **host-set SIZE is the primary
lever**: every transport scales with the bytes of host-resident experts a ubatch must read (measured 1872 -> 1989
t/s, **+6.3 %**, from `-ncmoe 48` to `36`).  Arena residency is secondary — only a transport that *reads* the
duplicate can use it, which is why bulk measured flat across residency — and transaction count is third (the SDMA
phase).  **Leading candidate for one transport**: a *contiguous* static VRAM tier (the range chosen by a
heat-maximising sliding window) + a **two-transaction fill** — one bulk DMA of the contiguous complement and one D2D
overlay of the resident range — which has bulk's transaction count and staging's byte saving, and degenerates to
plain bulk at 0 % residency.  It needs the freeze-vs-slab problem from `wip/moe-static-hot-tier/` solved and its
decode hit-rate cost measured (a heat-*seeded* static set already costs ~1.8 points, r74).  The framing still on
the table as an alternative is that what remains is an **arena-sizing policy** (decode hits vs prefill bytes)
rather than a transport rule: the ≥ 83 %-residency cells are not a target, because high residency means the arena
was sized from VRAM the user did not need to offload, and the right answer there is fewer `-ncmoe` layers or a
capped arena.  Parked experiment and all numbers: [`archive/work/expert-transfer-engine/`](archive/work/expert-transfer-engine/README.md)
(`0001-no-pinned-staging.patch`: gated 41/41, text byte-identical, +6..16 % at low residency, **-4.6 %** on a
2-device 99 %-residency tensor split = the hole to close first).  **Next work: does a capped arena cost decode?**

**Method (`TODO` #296, r236) — `llama-bench` cannot measure this path.**  Its prompt is `std::rand() % n_vocab`, so
every ubatch routes over every expert and the heat-ranked arena has no signal: pp1450 measures flat at 414.1 /
414.5 / 414.5 / 414.5 t/s across `MOE_EXPERT_CACHE_MIB` 0 / 4096 / 8192 / auto, while the *same* arm on the shipped
prose prompt reads 401.6 / 583.6 / 676.9 / 1063.6.  Any A/B here is driven with real text (`llama-cli -f
prompts/prose-rdna-boosts.txt -n 0`, `scripts/gate-rebase-release.sh --only textprefill`), and the no-locality
floor to beat is unpatched `a691b2345`'s **508 t/s** against the delivery's 414: upstream computes the experts on
the CPU out of local RAM and never crosses the bus, and a uniform per-ubatch split is its best case.  The gap is
transport-shaped, not policy-shaped (it scales with the host-resident layer count and with the ubatch COUNT, not
its size).  Records: `WORKLOG.md` 261108.011, `benchmarks/2026-11-08-host-expert-prefill-transport.md`.

**One sub-case has closed and is NOT what this row is about** (`TODO` #133, r258): an identity (fully resident)
arena is now read IN PLACE at any width (`MOE_EXPERT_PREFILL_IN_PLACE`: 1489.6 -> 4033.9 t/s on 3 GPUs
`-sm tensor`, 3588.8 -> 4072.4 on the pool mirror).  Consolidating the three transports for a **partly resident**
table is the whole of this item.  Record: `WORKLOG.md` 261110.014, `benchmarks/2026-11-10-prefill-in-place.md`.

## 363. `-of` / `--optional-features` has one tag; migrate the rest of the env-only opt-in switches

The tag layer exists (`common/common.cpp`, `common_optional_features()`; documented in `ENVIRONMENT.md` §4.1) and
carries exactly one tag, `tp-ffn-even` (r338, `WORKLOG.md` 261121.017).  Every other opt-in delivery feature is
still reached only by an environment variable, which `--help` cannot show.

**The migration is a table row, not a new mechanism**: `{ "tag", "ENV", "1", "one paragraph" }`, then confirm the
tag produces exactly what the variable produces (the C section of `scripts/gate-ffn-even-split.sh` is the shape:
all spellings must read one text).  Do **not** add a second switch or a second code path; when a feature earns a
first-class option, delete its row instead.

Candidates (all already documented as opt-in in `ENVIRONMENT.md`): `LLAMA_KV_N_PAD_MIN` (§4), the block-14
spill/window budgets (`LLAMA_KV_SPILL_RAM_PCT`, §1.2's `MOE_EXPERT_CACHE_MIB`-adjacent knobs are tuning, not
opt-in -- check the row's class before migrating), and the `GGML_CUDA_*` opt-ins §7 lists as "opt-in, default
OFF".  A tag is only for a feature that is **off by default**; a kill-switch is not a tag.

## 378. The two-arm server's corruption under heavy load — SUSPECT 1 is the attendance pool's stale pages (fixed at r363)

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
`c1d50b664`; `wip/prefill-decode-arms/README.md`): build r362+beta and r363+beta, run the load shape that
corrupted with `--kv-attendance-pool on LLAMA_KV_POOL_VERIFY=1` on both, and read the teardown `bad` counter plus
the same-seed text against the pool-off arm.  r362 `bad > 0` and r363 `bad 0` with identical pool-off text means
the corruption was this defect; what remains is SUSPECT 2 — a pair defect with no reproducer.  **Record the shape
with the run** (request pattern, `-np`, `-c`, `cache_prompt`): that record is what this item has always lacked.

## Re-entry / does it block promotion?

The two-arm candidate is **not** blocked on this fix for testing (the fd work landed; this defect needs a drafter
on a 3-device tensor split and a big prefill).  It **is** a blocker for folding the pair into the delivery: a
promotion that swallowed a lower block's bug would be the wrong shape.

## 382. block 12's tool-text protection is a WORKAROUND — the renderer's `is_input` parts are the real lever

**Status: PARKED** (r357, `ARCHIVE/work/tool-text/`, `INVARIANTS.md` r357, `MANIFESTS.md` gate 43).  The shipped block is
correct and gated; this row is the *design* debt behind it, recorded so the next session does not re-derive it.

The chat renderer already knows which span is data: `common/jinja` marks every interpolated value with `is_input`
(`common/jinja/string.cpp`, propagated through `lower`/`replace`/… by `mark_input_based_on`, and documented in
`common/chat.h` as *"from user input, special tokens inside must not be parsed"*).  `common_chat_prompt` carries it as
`parts`, and **nothing consumes it for tokenization**: `oaicompat_chat_params_parse()` flattens the prompt with
`prompt().str()` and `handle_completions_impl()` tokenizes that one string with `parse_special = true`.  That
flattening is the defect; the block the delivery ships is a workaround for it (mark the strings with U+FDD0/U+FDD1
before the template, then tokenize each marked string as ordinary text — see `patches/README.md` block 12).

**The real fix is two small changes:**

* a flag in `llama_vocab::tokenize` / `tokenizer_st_partition` meaning *no special-token matching at all*.  Today
  `parse_special = false` skips only CONTROL / UNKNOWN and **still matches USER_DEFINED tokens** (Qwen's `<think>`,
  `<tool_call>`, `<tool_response>`), which is why "just turn parse_special off" does not close the forgery
  (`INVARIANTS.md` r357 item 1);
* tokenize `out_session.prompt().parts` with that flag on every `is_input` part, ordinary parsing otherwise.

**What that buys:** the marks, the second template render (the +1 ms per request `/apply-template` shows), the
`tool_text_marks_intact()` heuristic and the whole space fallback disappear; a request carrying media and a non-BPE
vocab stop needing a fallback at all; and `user` / `system` text is covered too, which the shipped block leaves
forgeable **by design** (`#383`) — a forged turn in a `user` message still returns `PWNED` (measured).

**Why it did not ship now:** it is a tokenizer-API change (a fourth `parse_special` state, or a new argument) touching
`src/llama-vocab.cpp` and the one consumer, with a much wider blast radius than the block — every tokenization call
site is in scope for review — and the maintainer's r357 call was to take the submission's shape into the delivery and
park the redesign.  **Re-entry:** upstream offering a tokenizer-side "no special tokens" switch (then the block
becomes a 20-line call-site change), or a session that is already touching `llama_vocab::tokenize`.

## 405. The fused arms decline a scaled matmul: threading the weight scale into them is the fast path

**Where.**  `ggml/src/ggml-cuda/common.cuh` (`ggml_cuda_mm_scaled()`), `mmvq.cu`, `mmq.cu`,
`ggml-cuda-try-fuse.cu`.  Established by `A221` = `a38695013` (D106, hop 3).

**What is true now (correct).**  Upstream moved the weight scale from a `MUL` node after a matmul to an operand
(`ggml_mul_mat_ext`; `ggml_get_src_scale()` = `src[2+i]` for `MUL_MAT`, `src[3+i]` for `MUL_MAT_ID`), and applies it as
a post-pass on the output unless a matmul epilogue folded it.  The delivery's fused arms (mmvq/mmq/mvf/MMB gate+up, the
+bias and +MUL folds) do not thread it, so **`ggml_cuda_mm_scaled()` declines the fusion for a scaled matmul** and the
plain chain + `ggml_cuda_op_mul_mat_scale` computes it exactly.  `preserve.py`/`ggml_cuda_check_fusion_memory_ranges`
are unaffected.

**NARROWED at r415 (PR #417, contributor @briansp2020).**  The guard over-declined one site that was never wrong: the
PLAIN MMVQ launch's epilogue applies the per-tensor scale as `result *= x_scale[channel_x]` on the reduced row — the
same multiply as the separate pass — so declining it cost one `ggml_cuda_op_mul_mat_scale` launch per scaled one-token
matmul (NVFP4 27B: 1 920 → 567 launches at `-n 8`; tg128 27.65 → 28.12 t/s on gfx1201).  The predicate now takes
`scale_arm`, and only the two plain-fold callers set it.  Two sites keep the separate pass by design and they are the
interesting half of the change: the expert cache's redirected re-entry (its ids may be cache slots while the kernels
index the scale by the ids they read — so the OUTER call corrects it with the raw ids, which also closes a latent
wrong-index scale the MMQ fold had there) and a down node armed for the MoE weighted-reduction fold (whose fold
declines an `x_scale`).  `GGML_CUDA_MMVQ_SCALE_FOLD=0` inverts it (`DIAGNOSTIC.md` §40).

**CLOSED at r402 for the sites that were WRONG, and for the class's reach** (issue #408).  Two things were true and are
no longer: (a) the MoE down + weighted-reduction fold consumed a scaled down's output IN-REGISTER and ran without the
operand, so on gemma-4-26B-A4B QAT (per-expert down scale 0.98..1.02) decode PPL read 1216.5 against 980.3 and the
model's output depended on which folds a layout allowed.  It now applies the scale itself (per-tensor broadcast, or
per-expert through the RAW routing ids; the per-channel x per-expert form declines), and its logits are byte-identical
to the unfused chain.  (b) The dispatcher had no class-level guard: `ggml_cuda_try_fuse()` now returns 0 for a scaled
matmul node (no arm it dispatches threads the scale), and the two SWIGLU-to-down-MMQ folds, which elide the down node's
whole launch, decline a scaled down.  `scripts/gate-mwr-exact.sh` arm F is the standing check (SCALED_MODEL; its census
must name the scale form or the arm is vacuous).

**What is left (performance only).**  Thread `ggml_get_src_scale()` into `ggml_cuda_mm_fusion_args_host.x_scale` /
`gate_scale` at each remaining fused site the way upstream's own `fusion.cu` sites do, and let the kernels apply it
(`mmq.cu`'s `fusion.x_scale` + its `!x_scale == !gate_scale` assert).  Where the form is not foldable, keep the
decline.

**The instrument.**  `test-backend-ops -o MUL_MAT_FUSION` (its `with_lane_scale=1` rows are exactly this case — they
pass today by declining, so a change here must keep them passing while the census proves the fused path fired).  Also
`-o MUL_MAT`/`MUL_MAT_ID`, and the H0 arms (`627b2ebd7792` / `1c5d32ac537d`), which must not move.

**Re-entry.**  A *scaled* checkpoint is in the local set now (`gemma-4-26B-A4B-it-qat-UD-Q4_K_XL`, a per-expert down
scale), so the remaining arms are measurable: the win is one fused launch per MoE layer on scaled models only.

## 410. `LLAMA_SEQPAR` declines under `-sm relaxed-tensor`, and enabling it is a decision, not a cleanup

**State.**  `src/models/qwen4exp.cpp` decides whether the delivery's sequence-parallel prefill engages with
`model.split_mode() != LLAMA_SPLIT_MODE_TENSOR` → "not engaged, split mode is not -sm tensor".  Block `0300` adds
`LLAMA_SPLIT_MODE_RELAXED_TENSOR`, which places the weights **identically** (one Meta device over the sub-devices), and
`src/llama-impl.h` states the rule for exactly this: every *is this the tensor path?* check must call
`llm_split_mode_is_tensor_like()`, never compare against one enum value.  Found at the `0300` refresh (`D108`,
2026-12-01, `archive/work/upstream-rebase-261130/`).

**Why it was not converted.**  The two modes are placement-identical, so the conversion is mechanically right — but
the effect is that an **unvalidated** delivery feature (seqpar) starts running on a mode it has never been measured on.
That is the delivery's "anything unmeasurable is OWED" rule applied the other way round: the safe state is the one
that declines with a census line, not the one that silently enables.  It is a behaviour change to a delivery arm, so
it is the maintainer's call rather than a re-base step.

**If it is to be enabled**, the arm is: a Flash-Next (`qwen4exp`) model under `-sm relaxed-tensor` vs `-sm tensor`
over the same device count — same-seed greedy text identical, `scripts/gate-prefill-logits.sh`, and the seqpar census
line showing it engaged (it prints why it declines today, which makes the control free).

## 418. Build and image cost: 422 HIP TUs against upstream's 152, redundant image targets, and no `.dockerignore`

**Measured 2026-12-01.**  Both trees configured for `gfx1201` with the same flags, counted from the generated
`build.make`:

| tree | HIP TUs | template instances | the instance families |
|---|---|---|---|
| upstream `81a22ceb7` | **152** | 76 | 21 `fattn-mma-f16-instance`, 12 `fattn-tile-instance`, 5 `fattn-vec-instance`, 22 `mmq`, 16 `mmf` |
| delivery `r400` | **422** | ~316 | **~189 `fattn-mma-f16-instance`** (9 typed K/V pairs x 21 `ncols1/ncols2` shapes), 10-18 `fattn-mma-f16-band`, 9 typed `tile`, 9 typed `vec`, 22 `mmq`, 16 `mmf` |

A `fattn-mma-f16-instance` TU is the WMMA prefill FA kernel with its Q x KV tiling comptime-fixed — the specialisation
that makes it fast at run time and the most expensive thing in the tree to compile.  The delivery's set is *typed per
(K,V) pair* (five diagonal pairs in the image, nine in a source build since r404) and carries two families upstream has none of (the band arm; QSA/GQA-6
outside `template-instances/`).  That is 2.8x in count and 9x in the dominant family, which is why a single-arch build
is ~10 min where upstream is ~2.  The container then multiplies it by its `--offload-arch` list: 15 arches in one
`clang` invocation is the ~70 min per-image pass on 16 cores.

**And the image targets are redundant in content, not in compile.**  `full`, `light` and `server` all sit on the SAME
base (the ROCm DEV image: `rocm_suffix()` maps both supported lines to `-full`), and the `build` stage sits on it too,
so podman already reuses the compiled layer — the r383 log reads `422` HIP TU compiles for the first target of a line
and `0` for the next two.  There is therefore **no wasted compile** and collapsing targets would not shorten a build.
What the targets differ in: `full` = all binaries + `git`/`python3`/`pip` for `tools.sh`; `light` = `llama-cli` +
`llama-completion`; `server` = `llama-server` + healthcheck + `HOST=0.0.0.0`.

**The work, in the order that changes something.**
1. **Prune the tiling axis** — 21 `ncols1/ncols2` shapes per pair are emitted; the launcher can only select a subset on
   RDNA (`switch_ncols2`'s band/GQA rule, `ggml_cuda_fattn_tile_type()`).  Apply the `preserve.py` reachability method
   (`reachable = what the dispatch NAMES INTERSECT what the selector RETURNS`), drop the rest from
   `generate_cu_files.py`, and measure a clean `build-rocm` before/after.  1:1 compile-time.
2. `.dockerignore` — **was already there at r400 and is now complete (2026-12-01, after r400).**  `.git` alone is **1.1 GB** in the
   `~/llama.cpp` checkout (41 MB was measured on a reconstruction, and both are excluded: `.git`, `build/`,
   `build-*/` and `*.gguf` have been in the list since the local-build change), and the list now also covers
   `*.kld` (**5.07 GB per prefill-logit base**), `*.moe-heatmap`, `server-logs/` and `node_modules/`.  A pattern
   must never match a tracked source file: upstream tracks `models/ggml-vocab-*.gguf`, the only tracked thing
   `*.gguf` drops (the image sets `LLAMA_BUILD_TESTS=OFF`, so nothing reads them) — which is also why `models/`
   itself is deliberately **not** ignored.
3. Collapse `light` + `server` into one `runtime` stage (all binaries, `llama-server` default entrypoint with passthrough
   for the other tools, healthcheck, `HOST=0.0.0.0`), and decide whether `full`'s python/pip/git payload is used at all.
   6 images → 2 (or 4).  A size and clarity win.
4. `-G Ninja` (free few percent) — **conditional on the base image, and measured 2026-12-01**: neither local ROCm
   dev image (`7.14.1-full`, `10.1.0-full`) carries `ninja`, `cmake` or `make`, and the apt layer's Ubuntu `cmake`
   pulls no ninja, so the compile stage checks `command -v ninja` and stays on Unix Makefiles today (the choice is
   echoed into the build log).  Adding `ninja-build` to the apt layer is deliberately not done: for 422 HIP TUs it
   is noise against lever 1.  Also **measure** `GGML_CPU_ALL_VARIANTS=ON` (ours on; AMD's
   [`lemonade-sdk/llamacpp-rocm`](https://github.com/lemonade-sdk/llamacpp-rocm) off — it is a CPU-portability choice).
5. Ship `rocblas/library` for every shipped arch (a **runtime** lesson: otherwise some arch JITs on first use or falls
   back).

**And the arch matrix now has a LINKER reason to be split, not just a build-time one (measured 2026-12-01).**  A
fat object holding all fifteen arches does not link: `ld.lld` fails a host-side
`R_X86_64_PC32 relocation ... out of range: -8026668640 ... references '.L.str'` on
`fattn-mma-f16-instance-bf16-bf16-ncols1_1-ncols2_8.cu.o`, because the per-arch device images in one `.so` push the
host code's string literals past 2 GB.  One arch links (the local build), six linked (r383), fifteen do not — so the
size class is *unproven* between 6 and 15 and each attempt costs a full recompile (a new arch list is a new ccache
key).  That is what makes the **arch-group split** the right shape rather than an optimisation: 2-3 groups of <=6
arches, one image each, which also makes each build a fraction of the length and lets a single arch be rebuilt alone.
Combined with the target collapse (item 3) the image count does not grow: 1-3 groups x 1 `runtime` target x 2 ROCm
lines.  The alternative single-image fixes are a per-arch TU split for that family (the object is 5 MB per TU at one
arch, so the fatbin is the driver) or a host `-mcmodel=large` — both untested here.  r400 ships **r383's proven six
plus `gfx1102`** (issue #404's arch) for exactly this reason.

**Not** a lever: the pair prune (`#411`, closed at r401 — the compiled default itself was narrowed, not the file set) —
the default build compiles only the five diagonal pairs, so that is
packaging/re-base surface, not build time.  And per-family images (what AMD's repo does, one CI leg per family) do not
reduce total work on a single worker; they shrink each image, let one arch be rebuilt alone, and parallelise the day
there is a second worker.

### #419 — (absorbed into #418 the same day it was written) the 422-vs-152 HIP TU measurement and the tiling-prune lever

**Nothing to do here.**  The TU counts, the family breakdown and the tiling-axis prune are all in `#418` above, kept as
one row because both were "the build is slow", not delivery defects.  The number stays reserved so a future issue cannot
take it.

**Batching rule (learned the hard way at r400).**  Every knob this row lists -- the arch list, `-mcmodel=large`, the
generator, the ignore list -- changes a ccache key, so touching one costs a **full recompile** of every HIP TU (~60 min
at 8 arches).  The r400 image build was restarted four times in one evening chasing the link failure and each restart
paid that cost again.  Decide the whole set of Dockerfile knobs **before** starting a build; if a build is already in
flight, finish it rather than editing under it: measure, then change once.  (A `patches/` change such as the
`GGML_CUDA_FA_QUANTS` narrowing in `#411` is not even an option mid-release -- it is a re-cut, which is why it landed
at r401, the first moment the tree was not being shipped.)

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

### No handle — the Windows pinned-host ceiling has no cap, only a measurement (r223)

`hipHostAlloc` there is budgeted by WDDM against the adapter's shared (aperture) segment, and the published model
for it — roughly `(total RAM / 2) / visible HIP devices` (ROCM-33542 / rocm-systems#14578, ROCm/TheRock#9339) — is
**refuted as a predictor by the reporter's own numbers**: GPU shared usage stops at 9.32-9.35 GiB on a 47 GB box
and again on the same box at 64 GB, with one visible adapter and ~60 GB of commit headroom (`WORKLOG.md`
261106.016).  A ceiling derived from the model was implemented and **deliberately withdrawn**; r227 ships the
measurement instead — the exit census prints the pinned tier's realized total, and on Windows the aperture
segments' `CommitLimit`/`BytesResident` for every process (`ggml_hip_win_shared_mem_info`) — plus a loud, latching
refusal for a pool allocation the driver will not give.  The shipped guard is mechanism-independent: the first
refused `cudaHostAlloc` logs once and latches the pinned tier off, and no new pool is attempted after it.  The old
`TODO` #95 pointer (the reporter's r227 log) has left this file; **re-entry is that log.**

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

### #383 — the tool-text protection does not cover `user` / `system` text, meaning-level injection, or the realtime endpoint (r357)

**Accepted limitation** (r357, contributor PR #360; block 12's r357 amendment).  The block protects **by message role**:
`tool` / `function` content, an assistant's `tool_calls[].arguments`, and an assistant's own content/reasoning (the
CONTROL / UNKNOWN strings only there).  User and system text is deliberately untouched, so a *client* that returns tool
output in a `user` message — the text tool protocols, a late result, a sub-agent's summary, an environment dump — is
unprotected: measured on the delivery build, a forged turn placed in a `user` message still returns `PWNED`
(`archive/work/tool-text/README.md`).  Also not stopped: **meaning-level injection** (with the protection on, a forged
"second tool result" becomes plain words inside the one real tool result and the model still follows them), and
`server-realtime.cpp`, which builds its own chat session and never reaches `oaicompat_chat_params_parse()`.

A **request that carries media** and a **non-BPE vocab** take the space fallback, which keeps the strings from becoming
tokens by breaking them (`< |im_end|>` — the model reads a space the client did not send); that is a documented
degradation, now scoped to requests that really carry media (`INVARIANTS.md` r357 item 4).  A single-character
protected string is also unsplittable by either mechanism — no vocab in fleet has one (checked with
`llama_vocab_get_attr`: Qwen3.8 0/33, Gemma4 0/24, a Llama-3 vocab 0/256).

**Nothing is owed here**: the role-scoped rule is what the block claims, the gate asserts it, and the complete answer is
the parked redesign (`#382`) — tokenizing the prompt's `is_input` parts — which covers `user`/`system` for free.  The
re-entry for the *fallback* arms is a client-side escape on a media request, or a tokenizer-side switch; the re-entry for
the realtime endpoint is that endpoint gaining a chat-template path of its own.  Record: `patches/README.md` block 12,
`MANIFESTS.md` gate 43, `DIAGNOSTIC.md` §26, `archive/work/tool-text/`.


### #384 — a Gemma4 server aborts when two sequences are co-batched under a unified KV cache (r365)

Found while stress-testing the KV-admission amendment (PR #370) — it is **not** caused by it: it reproduces byte for byte
with `LLAMA_SERVER_KV_ADMIT=0`, and the admission path never fired in the crashing arm.

**Reproduction** (Qwen-independent, no MTP, no speculation):

```sh
HIP_VISIBLE_DEVICES=0 ./build-rocm/bin/llama-server -m /llm/models/Gemma4/E4B-IT/gemma-4-E4B-it-Q8_0.gguf \
  -ngl 99 -c 16384 -np 4 --kv-unified -lv 4
# then TWO /completion requests with ~4700-token prompts at the same time
```

The second request's prefill pushes both sequences into one ubatch and `llm_graph_input_gemma4_prune::set_input()` aborts:
`src/models/gemma4.cpp:646: GGML_ASSERT(full->buffer && ggml_backend_buffer_is_host(full->buffer)) failed` — the prune mask
is expected in HOST memory but the scheduler has placed it in a device buffer.  Measured 2026-11-26: one request at a time
in the same configuration is clean, two requests on `-np 4` **without** `--kv-unified` are clean, and two requests with
`--kv-unified` abort every time.  The delivery's **default** server is the unified one (`-np -1` ⇒ 4 slots,
`kv_unified = true`), so a plain Gemma4 server reached by two concurrent clients is the failing shape.

**Why it is not ours to fix here:** the assert and the prune input are upstream's (the file's last change is upstream commit
`184862801` "gemma4: Optimized prompt processing for multi-seq queries (#32342)"); no delivery block touches
`src/models/gemma4.cpp`.  The way out is an `upstream/` candidate (the prune mask must be built/read on the backend that owns
the graph, or the mask input must be forced to a host buffer) with the two-sequence arm above as its gate — or, on the
delivery side, a `supports_op`/placement rule that keeps that mask on the host.

**Re-entry:** when upstream fixes it, or when a Gemma4 shape enters a release gate (no gate currently drives two concurrent
requests on a Gemma4 model, which is why this survived).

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

## 455. A mixed-architecture `-sm tensor` split faults in the split prefill when the second device is an iGPU

**The finding (r453, fingon).**  `~/mixed453/llama-cli -m Qwen3.8-27B-UD-IQ3_S.gguf -ngl 99 -b 64 -ub 32
-sm tensor -ts 1/1 -dev ROCm0,ROCm1` on a 7900 XTX (gfx1100) + Radeon 610M iGPU (gfx1036) box aborts with
`Queue error - HSA_STATUS_ERROR_MEMORY_FAULT` / `Memory access fault by GPU node-2 ... kernel: mul_mat_q<iq3_s
...>` on the iGPU, in a graph node of the split prefill.  Both device orders do it.  `-sm layer -dev
ROCm0,ROCm1` with the same model is clean, and the iGPU alone is clean, so the kernels and the device work; the
split does not.  The r453 build reaches this state because r453 stopped building a cross-library comm domain
(before it, the same command aborted earlier, in `ggml_cuda_set_device`, so the fault is EXPOSED and not caused).

**What it is not.**  Not the reported issue #453 defect (that is the comm domain and the copy-engine device
index, both fixed and both gated).  Not a gfx1201 problem: the same arms on gfx1201 + gfx1036 read clean at
`-ub 32` for a 4B Q8_0 and a 27B Q8_0, in both device orders, with the same integrated iGPU as the second
device.

**First three things to try, in order (each a cheap discriminator).**
1. `GGML_CUDA_FORCE_MMQ=1` on the failing arm: does the fault move or disappear with a different kernel family?
   That separates "an i-quant tile reading past its split extent" from "an allocation/pointer handed to the
   wrong device".
2. The same two devices with a Q8_0 model (the gfx1201 box's clean case), if one can be staged on fingon: that
   separates the QUANT from the integrated device.
3. A `GGML_USE_VMM` build on that box (fingon's build script pins `-DGGML_HIP_NO_VMM`): VMM is what the peer
   and host-mapped copy arms use, and the split's cross-library copies are exactly the host-staged path now.

**Why it is not a release blocker.**  The reporter's box is gfx1100 + a DISCRETE gfx1030 V620, i.e. not this
shape, and the iGPU is not an architecture this delivery validates (the 610M is not in the validated set).  The
gate arm that covers the fixed defect (arm 8) SKIPs on a box whose ROCm has no kernel library for the second
arch and PASSes on the one box this delivery can vouch for.

## 457. `--fit` hangs when its trial reaches a device this ROCm has no kernel for

**The finding (r454 validation, 2026-12-08).**  `llama-cli ... -dev ROCm3,ROCm0` (iGPU gfx1036 first) on any model:
`common_fit_params` prints `getting device memory data for initial parameters`, then
`[FATAL ERROR]: HIP failure: 'invalid device function'`, then spins for ever (a worker thread busy-waits in
`hsa_signal_wait_scacquire`, and `cli_context::shutdown` hangs joining it, so the process looks wedged with a GPU at
100 %).  The same command with `-dev ROCm0,ROCm3` (card first) is clean, and `-fit off` is clean in both orders --
so the trigger is the *trial context* `--fit` builds, not the split, the model or the comm layer (r453's build
hangs identically, so this predates r454).

**Why it matters beyond one box.**  `--fit` is default-on.  Any mixed box whose `-dev` list starts with an
integrated GPU (or any device the ROCm install has no kernel for) hangs at startup with no message a user can act
on.  The delivery's own mixed-arch arms pass `-fit off` because of it (`gate-arch-variants.sh` arm 8).

**Two routes.**  (a) Ask the trial to skip a device whose arch the process cannot run -- the device would then be
absent from the fit, which the fit already reports for a device it declines; or (b) bound the trial (a timeout or a
`cudaStreamSynchronize` with an error check before the trial's first launch, so an `invalid device function` is a
skip rather than a spin).  Both need the same gate: an arm that runs `--fit` on a mixed list with an unsupported
device first and requires exit within the timeout.

## 460. The CUDA/nvcc portability of `ggml/src/ggml-cuda/` that the delivery cannot finish itself

**Why this exists (issue #451, 2026-12-08).**  A hybrid tree (`-DGGML_HIP=ON -DGGML_CUDA=ON -DGGML_BACKEND_DL=ON`,
an RX 6800 plus an RTX 3060, so the 30 GB MoE fits across both) compiles `ggml/src/ggml-cuda/` with **both**
compilers, because both backend targets glob the same directory.  `GGML_USE_HIP` is set per backend target, so
`nvcc` correctly takes the non-HIP branch of every guard; what it cannot do is parse clang-only source that is not
behind a guard, and it evaluates a non-dependent `static_assert` in a host pass where `__CUDA_ARCH__` is undefined.

**What 261208.015 fixed** (detail in `WORKLOG.md` 261208.015, rules in `INVARIANTS.md` 261208.015): the
non-temporal load/store builtins are now the `GGML_CUDA_NT_LOAD`/`_STORE` macro pair (clang builtin, plain access
otherwise) and every site goes through it; block `0004`'s copy-width assert is conditional on an arch-aware pass.
Both are HIP-neutral by construction: the seven touched TUs preprocess to identical token streams for the HIP
configuration.

**What is left, and why it is not ours to guess.**  Each remaining item either re-expresses delivery code without a
measurement (which `INVARIANTS.md` r383 forbids) or restructures a kernel that cannot run on an NVIDIA card at all:
`fattn-qsa3.cu` (whole TU), `mmb.cu` and `mmvq-wmma.cu` (their `_Float16`/`ext_vector_type` fragments and
`__builtin_amdgcn_wmma_*`), `dsv4-hc.cu`, `cp-async.cuh`, `norm.cu`, `mmvq-moe.cu`, `concat.cu`, `rope.cu`,
`vecdotq.cuh`, `fattn-mma-f16.cuh`; the ~30 added TUs with no top-level `GGML_USE_HIP` guard; and whether a pre-Volta
CUDA build can take the native staging loader at all (`cpy_ne` comes from the copy width while the dequant chunk is a
layout constant).

**The re-entry condition.**  A PR that builds the backend under `nvcc` on the reporter's box, plus (optionally) a
compile-only `nvcc` job in CI: **a CUDA compile needs no GPU**, which is what turns this from "unverifiable" into
green/red per push, and is the reason this row is WAITING on a compiler rather than PARKED.  The delivery's side of
the bargain is held by the two rules in `INVARIANTS.md` and the scope policy in `AGENTS.md`; the review is a build,
`scripts/validate-set.sh` and the AMD ladder, since no AMD line can change from a `#if defined(__clang__)` branch.

## 458. qsa3 against the VEC QSA kernel is a numerics family no gate owns (issued at the PR #457 review, 2026-12-08)

**The measurement.**  PR #457's opt 4 templates `qsa3_attn_kernel<int HQ>` so the packed-block WMMA prefill path
reaches `GQA = 8` (`Qwen4-35B-A3B`); before it, `QSA3_HQ 12` in the support predicate rejected every `GQA=8`
qwen4exp batch, so those prefills ran the SIMT VEC kernel in F32.  On the r455 tree with that patch applied:

```
LLAMA_PPL=<patched>/bin/llama-perplexity ./scripts/gate-prefill-logits.sh \
  --model /llm/models/Qwen4/35B-A3B/Q8_0/Qwen4-35B-A3B-Q8_0-00001-of-00002.gguf \
  --device 0,1,2 --ctx 8192 --chunks 10 --record --ab "GGML_CUDA_QSA3=0" --family-switch

candidate (qsa3, default)             mean KLD = 0.012641   same top p = 95.519 %
control (same kernel, VEC arm, -ub 256) mean KLD = 0.014361   same top p = 95.145 %
```

**Why the point cannot decide it, and the trap that hides it.**  A same-kernel ubatch reordering on the fallback
arm moves both metrics further than the switch does, so the wikitext point's floor is larger than the effect being
judged: `--allow-control-pass` would accept the switch on exactly the rule `#377` accepted the Flash-Next bf16 wire
on, and neither reading is evidence.  The trap is one point lower: at `--ctx 512` the *same* A/B reads
**0.000000 / 100.000 %** on both arms, because gfx1201's dense shortcut (`n_kv <= top_k + ratio - 1` = 2051 cells)
attends dense and builds no score at all -- qsa3 is never reached, so a canonical-point-only check passes an
unmeasured kernel.

**What is owed.**  An op-level oracle is the only class-wide instrument: `test-backend-ops -o FLASH_ATTN_QSA` at
`hsk=256 nh=16 nh_kv=2` with the packed (qsa3) arm against the reference, which also covers the fused `Q8_0`/`BF16`
pack kernels; and a confident in-domain point (`prompts/kld-corpus-*`, the reason `kld-corpus-35b-in-domain.txt`
exists) so the family-switch control collapses to a number smaller than the effect.  If the PR is accepted,
`AGENTS.md` -> *Pick the gate* gains the row ("a qsa3 `ATTN`/pack change, or reaching a new `GQA`") and the op arm
becomes the gate's non-vacuity check; a qsa3 change also moves the *whole* prefill class of every `GQA=12` model,
so the row is not PR-#457-specific.

**Progress at the review (2026-12-08).**  The op arm was run: `test-backend-ops -o FLASH_ATTN_QSA` is **26/26** on
the patched tree (the existing packed `GQA=12` F16/BF16 cases still pass, so the `HQ` templating did not regress
them), and **29/29** with three locally added `GQA=8` cases -- packed F16 (128 and BF16 192) and unpacked F16 --
which is the first measurement that clears the kernel itself.  So the divergence is the *point's* sensitivity, not
a qsa3 defect; what remains owed is (a) those `GQA=8` cases committed, (b) a packed **`Q8_0`** case (the PR's new
fused pack kernel has no oracle at all), and (c) the confident in-domain KLD point.

## 459. The derived indexer pool's fill kernel is not the per-op chain's numbers (issued at the PR #457 review, 2026-12-08)

**The finding.**  PR #457 extends the derived indexer pool (the per-layer F32 `qsa_pool`, filled by
`ggml_indexer_fill` and previously reached only on the single-token decode append) to single-stream **prefill**,
where the reference is not the fused `INDEXER_SCORE` op but the per-op chain `get_rows -> mean -> rms_norm ->
rope_multi`.  Against that chain the pool is not an exact fallback:

```
LLAMA_PPL=<build>/bin/llama-perplexity ./scripts/gate-prefill-logits.sh \
  --model /llm/models/Qwen4/35B-A3B/Q8_0/Qwen4-35B-A3B-Q8_0-00001-of-00002.gguf \
  --device 0,1,2 --ctx 8192 --chunks 10 --kv {f16,bf16,q8_0} --pin "ROCBLAS_USE_HIPBLASLT=0" \
  --ab "LLAMA_QSA_PREFILL_POOL=0"

f16    mean KLD 0.004038   same top p 98.325 %   (PASS, at the limit)
bf16   mean KLD 0.005485   same top p 97.499 %   (FAIL)
q8_0   mean KLD 0.006066   same top p 97.363 %   (FAIL -- the PR's own cache type)
```

**What it is not.**  Three arms isolate it, and all three keep the number: a forced full `[0, n_bid)` refill on
every step (identical 0.004038, so the *increment's* range bookkeeping is innocent), `GGML_CUDA_DISABLE_FUSION=1`
on both arms (0.003834, so no delivery fusion -- the Q8_1 pre-quantize of the chain's normed keys was the first
suspect and is refuted), and the hipBLASLt pin (0.006457, reproducing the unpinned 0.006066).  The remaining
candidate is the fill kernel's own pass 1-3 replication of the chain's arithmetic.  Its header claims equivalence
to the fused **`INDEXER_SCORE` raw pass** -- not to the chain -- and there is no `INDEXER_FILL` case in
`test-backend-ops` and no CPU reference for the op, so chain-equivalence has never been measured by anything.

**Why the review's fix is the opt-in, not a kernel rewrite.**  The prefill extension's measured throughput value on
the delivery's own shapes is **zero**: `-sm layer` 2 devices 63k prefill 5967.3 t/s with the pool versus 5931.5
without (the author's own ladder shows the same sign: 4,265 without the pool vs 4,169 with it at 54K), and
`-sm tensor` 16k 4510.3 vs 4541.1.  Its real value is the **-563 MiB** compute buffer and the `O(ubatch)` indexer
work at 1M ctx.  So the prefill pool ships as an explicit opt-in (`LLAMA_QSA_PREFILL_POOL=1`, default off), the
default reads **-0.000000 / 100.000 %** against the chain at f16 and q8_0, and nothing measurable is given up.
Making the kernel exact is owed, and it is the *decode* path's contract claim that needs re-reading when it is
done -- the decode arm compares against the fused score (which shares this kernel's theta/norm code), so it cannot
see this class.
