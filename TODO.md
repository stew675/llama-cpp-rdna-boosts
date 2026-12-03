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
newest record.  **Block `0300` is temporary** (item #104).
The r278 re-base (`archive/work/upstream-rebase-261113/`, base `4f9dfa0e3`) is **cut and released into
`patches/`**: its 17 blocks are replayed, both rung-repairs are squashed into their owning blocks, and the gates
are recorded in `WORKLOG.md` 261113.015.  What it left open -- #322 (a stale `gate-server-arms` baseline), #323 (the
prefill-logit base file name), #324 (both `optional/` artifacts stale), #325 (the APU-only gate set) and #326 (the
loader's async-upload lifetime) -- closed at **r285** (`WORKLOG.md` 261114.006), which is why nothing about them is
left in this file.  The r236 re-base
(`archive/work/upstream-rebase-261108/`) is superseded and closed.

## The open list

**`2026-11-23` housekeeping -- the block-17 rows were RETRACTED (the maintainer's decision).**  Every row whose
subject was the **two-arm server** left this file: `#364`, `#365`, `#366`, `#367`, `#368`, `#370`, `#371`, `#372`
and `#374`.  The feature is **withdrawn from the delivery** (r352) and is now a **standalone, self-contained
project**, `wip/prefill-decode-arms-v2/`, which carries its own goals, design, defect register and step-by-step
plan (`README.md`, `DESIGN.md`, `PLAN.md`).  It is a clean-slate redesign rather than a repair, so its work does
**not** live in this file: a forward-looking row here would duplicate a plan that is already five times more
specific, and the retracted rows described a design (a second context that *views* and *co-owns* the first's
cells, with the recurrent state copied between two memory modules) that the redesign deletes.  The numbers are
**void and never reused**; `#369` stays because its subject is **delivery gate debt** (three gate defaults
affected by a retired model tree), not the feature, and it no longer cites a campaign.  The old follow-up
campaign is archived at `archive/work/prefill-decode-arms-followups/` (`WORKLOG.md` 261123.005).

**`r333` housekeeping (2026-11-21):** three rows left the list at r333 and none is tracked any more -- `#349`
(gate-server-arms' two-slot text was a `--kv-unified` artifact, `GREEDY-PURITY.md` §38; fixed and its anchor
restored), `#351` (the `flint` / `-sm tensor` question: **retired by the maintainer's decision**, the temporary
block `0300` and its drop condition are theirs to re-test at a re-base, and no TODO row is owed for it) and
`#353` (Inkling-2: the support is upstream now and is picked up at the next re-base, so no reminder is kept).
**`r340` housekeeping (2026-11-21):** two more rows closed and left the list -- `#359` (the
`gate-fusion-alias-copy.sh` arm-A oracle re-derived as a logit point; the unfused chain's move at the r328 base
is block 09's host-offload relaxation, rounding level, `WORKLOG.md` 261121.020) and `#362` (the hipBLASLt lottery
measured on both ROCm lines -- 10.2 offers ONE solution per call where 10.1 offers 18, and 10.2 is recorded as
the canonical validated line in `BASELINE.md`; `WORKLOG.md` 261121.021).
**`r341` housekeeping (2026-11-21):** `#358` closed and left the list -- implemented, not deferred:
`scripts/check-rung-file-sets.py` reconciles every block against the patch it replaces and fails on a file,
`#define`, env var, option or block the previous release carried and this one does not, with decision rows in
`patches/FILE-SET-RETIREMENTS.tsv`; it reproduces all three r331 findings on r325->r328, fires on nothing else
across 70 consecutive release transitions (68 clean; the only other firing is the documented r288 re-org), and is wired into
`validate-set.sh`, `validate-gpu.sh` and `MANIFESTS.md` gate 38 (`WORKLOG.md` 261121.022).  The rows that
remain are (`#116` parked, `#273`, `#361`, `#363`): each carries its own re-entry condition.  A green gate
ladder is still not permission to skip a row.

**`r352` housekeeping (2026-11-23):** **block 17 (the two-arm server) was WITHDRAWN from the delivery** and moved
to `wip/prefill-decode-arms/` -- the artifact reproduces the r351 tree exactly, so the code is preserved, and
re-admission is the maintainer's decision.  One new row came out of that session: **`#375`**, the cache-disabled
host-tier **GPU page fault** recorded at r350 (`WORKLOG.md` 261122.040 §3) -- it reproduced at r349 with the pair
inactive and did **not** reproduce on any of the seven arms re-run at r352 (both builds), so it is open with a
recorded control set and **no fix**: a gate on a fault that does not fire would be vacuous.  Its subject is the
delivery's host-expert tier, so it stays.

**`r416` housekeeping (2026-12-03):** `#406` closed and left the list -- the premise it was opened on was
**refuted**: upstream's few-row WMMA MMQ kernel and its RDNA4 fragment layout are correct (`MUL_MAT` 2936/2936 with
the arm forced on for all four types on gfx1201 *and* gfx1100, and the 27B text is coherent).  The degenerating run
D112 recorded was a **delivery** defect: `ggml_cuda_should_fuse_mul_mat_vec_q()` (guard for `MUL_MAT_ID` only) and
`ggml_cuda_mul_mat_takes_mmq()` (no guard) did not model the few-row takeover of a dense `MUL_MAT`, so a verify-band
fold elided a src1 producer the few-row kernel reads -- an unwritten tensor, green op matrix, degenerate run
(`INVARIANTS.md` r416).  RDNA3_0 is measured at last, and the arch restriction stays for a *reason*: the window is
1.07-1.54x slower at n = 3..4 against this delivery's MMVQ and wins only at n = 8
(`benchmarks/2026-12-03-r406-few-row-wmma.md`).  `#416` (the RDNA2 `mmvf` arms) is a *different* handle and stays:
two numbering spaces meet there and `r416` is a revision, never a handle.

**`r364` housekeeping (2026-11-26):** `#376` closed and left the list -- **both folds landed**.  **STEP 15** (the
CUDA backend's 2-D device->host read of a split tensor into a host buffer another device owns) is DELIVERY code:
block 14's r364 amendment, `ggml_cuda_rows_to_host()`, which serves the CUDA buffer's synchronous 2-D read, the KV
region's row helper and the async 2-D read with 1-D copies (the peer grant a 2-D D2H needs for a host destination is
what the driver refuses; `#124`'s "the arguments are what the caller got wrong" was the wrong diagnosis) and makes
the async form select its own device.  **STEP 16** (the compute-buffer drop fence) is PURELY pair-side -- a
single-context server installs no callback and is byte-identical -- so, by the maintainer's decision of 2026-11-26,
it was squashed into the beta artifact's ONE patch instead of the delivery: `wip/prefill-decode-arms/` is now a
single file, applied tree `c1d50b664` on the r364 tree (`WORKLOG.md` 261125.013).

| # | subject | kind | status |
|---|---|---|---|
| **116** | native FP8 E4M3 for RDNA4: a `GGML_TYPE_F8_E4M3` weight type plus an aiter-style `mul_mat_fp8_wmma` GEMM | performance / new type (`wip/fp8-support/`) | **PARKED** (2026-09-26) — builds on gfx1201, gate 2 fails (0.69x Q8_0) — §116 |
| **273** | three prefill transports where one should do | architecture (delivery) | **OPEN** — the host-set SIZE is the primary lever, residency secondary; ONE transport for a partly resident table — §273 |
| **361** | the r334 RDNA2 items (PR #338) are validated on the contributor's V620, not on the released tree: blocks 05/08/10 now carry an RDNA2-only FA tile-cap removal, a one-warp narrow `RMS_NORM`, a `H * n_seqs` GDN chunked gate and a rows-abreast MoE K walk, and no RDNA2 device is in the maintainer's fleet | validation / external (delivery) | **WAITING on `@jstamagal`** -- re-run on the r334 tree: full `test-backend-ops` on `gfx1030` at default flags (**especially `FLASH_ATTN_EXT` with the caps gone: the failure mode is `GGML_ASSERT(max_blocks_per_sm > 0)` in `launch_fattn`, not a rate**), `MUL_MAT_ID` with `GGML_CUDA_MOE_ROWS_ABREAST` on and off, `RMS_NORM*` in the default/`NARROW=0`/`VEC=1` arms, a model-level decode+prefill (a GDN model for the chunked gate, a MoE for the K walk) and an MTP-acceptance run; **it should also confirm that PR #339's BF16 `RMS_NORM + MUL (+ ADD)` abort is gone there** (fixed at r328 by the re-base, `archive/work/can-fuse-bf16-rms-norm-r324/` -- `RMS_NORM_MUL_ADD` now includes `type=bf16,type_w=f32` and `type=bf16,type_w=f32,type_add=bf16` arms); §361 |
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
| **401** | the delivery's GDN rollback engine: port the delivery from the **snapshot** form to upstream's **replay** | architecture (delivery) | **CLOSED at r417 (2026-12-03)** — the campaign ran (`WORKLOG.md` 261203.007, `INVARIANTS.md` r417): replay wins on memory (748.1 -> 166.6 MiB at `n_rs_seq = 4`, 4.5x) and on end-to-end speculator decode (+19..26 %), at prefill -1.4 % (the fused GDN conv step does not cover the replay layout) and decode parity per token.  The snapshot form, `n_rs_batch` (params, cparams, op param `[3]`), the conv store's per-slot windows, `qwen4exp`'s PLE slot loop and `LLAMA_RS_REPLAY` are **deleted**; the op signature is upstream's again.  The **SSM** snapshot form (`ggml_ssm_scan(..., K)`, six archs) stays and keeps `LLAMA_RS_MOVED_OUT_ROLLBACK` (`DIAGNOSTIC.md` §35).  The owed -1.4 % is the conv-fusion replay arm (a kernel campaign), not this row |
| **402** | **Vulkan's `GATED_DELTA_NET` claimed any snapshot count `K`** while its kernel writes ONE final state, so a `K > 1` op (the delivery's live rollback form) returned slots that were never written and a rollback would restore garbage.  Found while reviewing upstream `72cda4a22` at `A107` of the 261130 re-base; **pre-existing since r383**.  Gated (`op param 0 != 1 -> false`, so the scheduler places the op on the CPU) | cross-backend consistency (non-AMD, unvalidatable here) | **OPEN — validation owed**: on a Vulkan box, a delta-net model with `n_rs_seq > 0` must read the same text with the gate as on the CPU path.  `LEDGER.md` hop-2 finding F-1 |
| **403** | the typed-instance (D104) FA port measures **q8_0 prefill ~10 % slower** at hsk 256, GQA 8, kv 32768 (nb 2048: 26.71 -> 29.45 ms; nb 1024: 13.90 -> 15.02 ms, stable over three runs) while 58 of the 134 shapes are faster (f16 prefill at hsk 256/128, best 0.801x) | performance / investigation (campaign; `wip/upstream-rebase-261130/`) | **OPEN -- accepted at r383/D104 (option C): recorded, not investigated** — the A/B has no same-day control build, so the loss is unexplained rather than explained away; §403 |
| **405** | the fused arms DECLINE a scaled matmul: upstream moved the weight scale onto the matmul operand (`ggml_get_src_scale()` = `src[2+i]` dense / `src[3+i]` id) and the delivery's folds refuse it rather than run without it, so the scale is applied by upstream's post-pass | performance / delivery | **OPEN — PARTLY CLOSED at r402.** The MoE down + weighted-reduction fold now THREADS the scale (issue #408: it was the site that ran without the operand, and the operand is a *correctness* requirement there, not a speed one — decode PPL moved 25 %), and the class is closed at the dispatcher: `ggml_cuda_try_fuse()` declines a scaled matmul node, as do the two SWIGLU-to-down-MMQ folds that elide the down node. What remains is performance: threading the scale into the `mmvf`/`mmvq`/`mmq` gate+up, +bias and +MUL epilogues, which must keep `ggml_cuda_mm_scaled()`'s decline contract for the forms it cannot fold (T-47). Re-entry now has hardware: gemma-4-26B-A4B QAT carries a per-expert down scale, `gate-mwr-exact.sh` arm F measures it —   **NARROWED at r415 (PR #417)**: the *plain* fold is back — `ggml_cuda_should_fuse_mul_mat_vec_q()` takes a `scale_arm` argument, so the two plain-fold callers (`ggml_cuda_mul_mat`, `ggml_cuda_mul_mat_id`) fold the NVFP4 scale in the MMVQ epilogue again (bit-identical: it is the same per-row multiply `ggml_cuda_op_mul_mat_scale` does), while every gate/up/+bias/+MUL/MMB arm still declines. So what remains is exactly the *fused* arms' epilogues — `GGML_CUDA_MMVQ_SCALE_FOLD=0` is the A/B arm (`DIAGNOSTIC.md` §40) — §405 |
| **409** | the GCN sparse FA tile arm is carried with **no GCN box** to validate it on, and one of its selection rules is width-dependent (`DQK == 256 && gqa_ratio == 2` tests `Q->ne[1] == 1`) | validation / arch (non-RDNA, unvalidatable here) | **OPEN — owed**: a gfx906-class arm for correctness, and the width-dependent rule is `GREEDY-PURITY.md` invariant 1's shape but unanswerable on this box. The compile-time gate + the absent `..._tile_shall_use_sparse` symbol are what hold it today (T-50) — §409 |
| **410** | `src/models/qwen4exp.cpp`'s `LLAMA_SEQPAR` gate tests `split_mode() != LLAMA_SPLIT_MODE_TENSOR`, so the delivery's sequence-parallel prefill declines under `-sm relaxed-tensor` even though the two modes place weights identically (`src/llama-impl.h`'s own rule says every *is this the tensor path?* check must use `llm_split_mode_is_tensor_like()`) | delivery feature / decision (block `0300`) | **OPEN -- the maintainer's call**: converting it *engages* an unvalidated delivery feature on a mode it was never measured on, so the refresh at the 261130 re-base (`wip/upstream-rebase-261130/`, `D108`) left it declining with a census message.  The instrument if it is to be enabled: a Flash-Next (`qwen4exp`) `-sm relaxed-tensor` arm against `-sm tensor`, same text + `gate-prefill-logits.sh` -- §410 |
| **412** | the shapes this box validates are **not bit-reproducible run to run**: two identical fresh processes differ at the last bit (Max KLD 4.9e-5, Mean 0.000000, top-p 100 %) and eight identical `-n 512` runs landed in four text basins | correctness / instrument (delivery) | **OPEN — the MECHANISM is unnamed; the text-oracle audit was done 2026-12-01 (after r400).** The spread is pre-existing (the r385 build reads 5.3e-5 on the same probe), survives every all-reduce chain, 1 GPU, `-fa off` and the GDN switches. **Audit done:** the rule is one implementation now (`scripts/textbasin.sh`) and `gate-spec-purity.sh` is fully on it (its A/B manifests were the last single-run arms inside it); six gates still compare single runs at **>= 256 tokens** and are listed, with the per-gate decision, in the section below — each is owed its own change + run. Gates at `-n <= 200` stay single-run (measured stable). **Do not read a single-run text difference at long length as evidence** — §412 |
| **414** | `test-quant-type-selection` FAILS (gate 49): `Qwen3.6-27B 13/33 ftype sections`, `[MXFP4_MOE] override count mismatch: listed 402, matched 306`, per-tensor `expected mxfp4, got q8_0` on `attn_qkv`/`attn_gate`/`ssm_alpha`/`ssm_beta` | policy / test alignment (delivery) | **OPEN** — decide first whether those tensors *should* be q8_0 (then regenerate the snapshot **and** document the rule in `patches/README.md` block 0003) or the dispatch over-applies an override (then fix the code); do not regenerate before the decision — §414 |
| **416** | the RDNA2 wide-block `mmvf` arms did not compile on a 64-wide wave (`static_assert(96 % warp_size == 0)`, `160`, `224`, `nv > 1`), so the 15-arch image matrix (issue #404) died at the first `gfx908` compile | cross-arch build (delivery) | **FIXED for the compile at r400** — the assert is now on `vblock % 32` (the fast path's virtual-thread count) and the wave32 requirement stays in the launch predicate, so the 15-arch matrix builds (block 0007; the TU was compile-verified for `gfx908` first). **Owed**: a GCN **behavioural** arm (no such box here), the wave32 RDNA arches that are compiled but never run (`gfx1101`, `gfx1102`, `gfx1103`, `gfx1152`, `gfx1153`), and a sweep of the neighbour TUs for the same `warp_size`-dependent class — §416 |
| **417** | **upstream `922cff91e`'s block-size ladder** for the fused `RMS_NORM + MUL + ROPE` kernel (`WARP_SIZE`/`2*WARP`/256/1024 plus the `supports_mrope` compile-out) is **not** in the delivery: it is a launch-config change to a measured fast path and the fused path has no op-level instrument, so it was not taken at `A106` | performance / measurement | **OPEN — owed A/B**: an op-level read (kernel census / VGPR / `test-backend-ops`-shaped arm) on the delivery's shapes before the ladder can land.  `LEDGER.md` obligations register  **Renumbered from a duplicate `#403` at r400** (the typed-instance FA port keeps `#403`; the two rows collided and a duplicate handle cannot be sorted or referenced) |


| **418** | **build and image cost** (two measurements, one job): (a) the default build compiles **267** HIP TUs against upstream's **152** (measured at r401 after the FA pair narrowing: ~105 of them are `fattn-mma-f16-instance`, 5 typed K/V pairs x 21 `ncols1/ncols2` shapes, where upstream has 21 untyped); (b) the three image targets `full`/`light`/`server` share one base (so the compile is already shared — measured: 422 TUs then 0, 0), and the build context **does** carry a `.dockerignore` (`.devops/dockerignore`, written into the context by `scripts/build-containers.sh`; corrected at r401 — this row had claimed it did not exist) | tooling / release time (delivery) | **OPEN — nothing waits on it.**  **Levers (2) and half of (4) are DONE (2026-12-01, after r400):** the ignore list now also covers `*.kld`, `*.moe-heatmap`, `server-logs/` and `node_modules/` (`.git`, `build`/`build-*` and `*.gguf` were already in it), and the compile stage takes `-G Ninja` **only when the base image has ninja** — measured 2026-12-01 in both local ROCm dev images: no ninja, no cmake, no make, and the apt layer's Ubuntu `cmake` pulls no ninja, so the images stay on make with no new apt dependency.  Remaining levers in the order that actually shortens a `build-rocm`: (1) **prune the tiling axis** (21 `ncols1/ncols2` shapes/pair; keep only what `switch_ncols2` / `ggml_cuda_fattn_tile_type()` can select — the `preserve.py` reachability method; 1:1 compile-time); (3) collapse `light`+`server` (and decide whether `full`'s python/git tooling is used) into one `runtime` image — image size and clarity, **not** speed; (4) measure `GGML_CPU_ALL_VARIANTS=ON` (ours on, AMD's `lemonade-sdk/llamacpp-rocm` off); (5) ship `rocblas/library` for every arch.  The pair prune (`#411`) is explicitly NOT a build-time win — the default build already compiles only the five diagonal pairs — §418.  **r401 changed this row's shape: the image builds ONE `ggml-hip` library per arch** (`libggml-hip-<arch>.so`, ~388 MB each, `CONTAINERS.md`), so the arch width is no longer a link question and each extra arch costs one `ggml-hip`-only compile instead of endangering the whole link; `--arch` now trims image build time 1:1.  A cold ccache still dominates (a cold per-arch compile is ~12 min), so the tiling-axis prune stays the only lever that shortens the per-arch compile |
| **421** | **a MIXED K/V pair with no compiled FA instance FAULTS instead of staging** (optional `0101`'s fallback): `test-backend-ops -o FLASH_ATTN_EXT` reaches `no FlashAttention tile instance compiled for the mixed K/V pair q8_0-q4_0, staging both operands to f16 instead` and aborts with `HSA_STATUS_ERROR_MEMORY_FAULT` in `dequantize_block<…, dequantize_q4_0>` at `hsk=hsv=256`, on gfx1201, in both the `nb=32` and `nb=64` rows; reproduced identically on the **r409 tag's** tree, so it predates r411 | correctness / optional artifact (`optional/mixed-kv/`) | **OPEN** -- the defect is in the staging fallback for a pair with no compiled instance, NOT in `0101`: the artifact's own config (`GGML_CUDA_FA_QUANTS=...;q8_0-q4_0;q8_0-q5_0;q8_0-q5_1`, `build-rocm-fa12`) compiles the pairs and reads **14/14 PASS**.  Re-entry: any `FLASH_ATTN_EXT` abort whose log carries the "staging both operands to f16" line; the fix needs the staging path's `dst`/`src1` sizing at head 256 checked against the `q4_0` dequant's row stride, and a build that proves the staged pair N/N |
| **422** | **the r383 re-cut left `ggml-cuda-try-fuse.cu` brace-unbalanced in the intermediate block trees**: blocks `0000`-`0015` each carry a `try-fuse.cu` whose `{`/`}` counts do not match (block `0011`: 803 open / 698 close; the final tree is 860/860), so `ggml_cuda_try_fuse_l2_clip` and `ggml_cuda_try_fuse_situ` are truncated mid-function until block `0016` restores the tail. Found 2026-12-03 while folding PR #417 (the matcher's hunk had no valid insertion point at block `0011` — the call line exists there, the trailing `return n - 1; }` does not) | tooling / patch structure | **OPEN — no effect on the shipped tree** (the final tree balances, the applied set builds, and block closure reads 0, because a block is a layer and a block tree is never built: r332).  It is a *re-cut quality* defect: a block whose own tree cannot parse is one `git am` away from a confusing conflict, and any future per-block bisect (`gate-per-block-build.sh`) will report block `0016` as "the fix" for a file nobody changed.  Re-entry: the next re-cut of `try-fuse.cu`, or the `wip/patch-restructure/` campaign's next pass — the repair is to move the truncated tail back into the block that owns each function, then re-verify with `scripts/check-rung-file-sets.py` and a brace-balance scan per block (a scan `validate-set.sh` does not do today) |
| **424** | **gfx1151 (RDNA3_5) fails the UNARMED width probe, so a verify batch legitimately differs from plain decode there**: `test-logits-width-probe RS=0` reads row 0 as `W=1..6` vs `W=7..8` (worst maxdiff **1.011** at P=1024, **0.1887** at the 256-cell boundary), **byte-identical on the r415 delivery tree**, so it predates the r417 replay port and the `TODO` #423 fix (which is inert there: `RS=0` and `RS=from_w` read the same row-0 hashes `8c5c39977d86c9ea`/`e68aceb74b6dcc31`).  Consequences: `test-recurrent-state-depth` Phase A fails from **`n_rs_seq = 6`** there (92 failures; gfx1201/gfx1100 start at 8), and a `draft-mtp` arm's text diverges from `plain` (measured 4B Q8_0: plain `2d33de66e433`, draft `671a41dea0f2`) with decode otherwise healthy (42.5 -> 75.9 t/s, acceptance 0.511).  The switch is in the 7-vs-8-row range (the `ncols == MMVQ_MAX_BATCH_SIZE` family boundary is the prime suspect) | correctness / purity (gfx1151) | **OPEN** -- the `n_max <= 7` byte-identity guarantee does **not** hold on gfx1151 until this is fixed.  Check `RS=0` before blaming a speculator: an arming-boundary regression and this defect look alike in a text diff, and only the probe separates them (`GREEDY-PURITY.md` §117 fact 7, `INVARIANTS.md` r417 item 7).  Needs its own campaign + a spread-aware text oracle, not a gate relaxation |
| **425** | **a REQUIRED release-gate test is flaky: `test-llama-context` failed once inside `check-offline-tests.sh` (gate 49) and then passed 9/9 standalone on the same binary** -- its `rollback`/`replay` columns read `replay logits mismatch at position 7, nmse 0.032702` and a multi-seq split mismatch (`nmse 0.018206`) on the recurrent models (`inkling2-moe`, `lfm2/lfm3`, `nemotron_h`), under the gate's 4-model x 4-thread parallel walk on a busy box.  Not caused by the `TODO` #423 fix (reproduced A/B: with and without it) and not reproducible serially | test robustness (delivery) | **OPEN** -- gate 49's only *expected* failure must stay `test-quant-type-selection` (`TODO` #414); a REQUIRED test that flips on load makes the release ladder a coin flip.  Decide whether the test's eps/near-tie handling or the gate's parallelism is at fault, and make the gate deterministic (or record an accepted failure budget) |
## Handle numbering

**`#400` is CLOSED (r383, 2026-11-29), issued and closed in the same re-cut**: the writer-driven attendance pool
existed to remove the one `0012` -> `0014` block-closure edge, and the layer re-cut removed that edge by
**attribution** instead (R2(c): the `kv_pool_invalidate()` calls arrive with block 14, so `patches/BLOCK-CLOSURE-ALLOW.tsv`
has no rows and the cut reads 0 with `--allow /dev/null`).  It is a design option, not a layering requirement
(WORKLOG.md 261129.040).  `#397` is CLOSED too (done by construction: the layer blocks are the hoist).  **The next
free handle was `#402` (`#402` is the Vulkan `GATED_DELTA_NET` validation row, issued the same day), so the
D104 port's `q8_0` prefill investigation below took `#403` and the next free handle is `#404`.**
**New handles append after the highest issued so far, so the next free handle was `#400` (`#399` was the aged `gate-mwr-exact.sh` pre-r324 text anchor: **issued and CLOSED the same day**, 2026-11-29 -- the maintainer ruled the anchor stale on the evidence in `WORKLOG.md` 261129.024, and the gate re-baselined and re-run green) (`#397` is the block-layer dependency / MMB-cache hoist follow-up, `#398` the few-row MMQ WMMA band-purity question) (`#395` is the old state path's deletion below, `#396` the deferred FA instantiation-structure campaign, `#394` is the qwen4exp
embeddings read below, `#393` the `draft-lilicorr` arm) (`#391` was the beta two-arm server's r369 port, CLOSED at r371-beta (WORKLOG.md 261127.023), with one wake left: the 3-device `-sm tensor` shapes and the Meta `stage_input` ring were unreachable on the box the port was verified on; `#390` the `0100` host-expert pair livelock it refuses, `#392` the credit-trailer backfill, CLOSED at r370 (WORKLOG.md 261127.021), `#389` was the `0100` port and is CLOSED at r369 (WORKLOG.md 261127.019), `#388`/`#387`/`#386`/`#385` are the r369 plumbing rows, `#383` is the tool-text protection's role-scoped limitation, `#382` its parked redesign, `#381` was block 17's owed gfx1100 arm and is CLOSED at r372 (`WORKLOG.md` 261127.025, the `fingon` gfx1100 run: 12/12 arms, NMSE exactly 0), `#380` was block 17's unverified CUDA build and is CLOSED at r400 (`WORKLOG.md` 261201.008: this delivery is AMD-only and no box here has an NVIDIA device or a CUDA toolkit, so the item could never be validated, and the r383 layer restructure moved the ternary path to block `0009` anyway) `#379` is the whole-graph reader-count cache the matchers still owe, `#378` the two-arm server's corruption under heavy load, `#377` the missing `gate-seqpar` prefill-logit base, `#376` the block-17 promotion-time fold, `#375` the cache-off page fault).  `#364`-`#372` and `#374` were issued for the block-17 follow-ups and **retracted (void) on 2026-11-23**; a number is never reused.**  `#NN` is a permanent handle: a `WORKLOG.md` entry that cites `TODO #74` still means the same
subject after that item has closed and left this file.  The recent ones, so the sequence is auditable:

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
capped arena.  Parked experiment and all numbers: [`wip/expert-transfer-engine/`](wip/expert-transfer-engine/README.md)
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

## 401. (CLOSED r417) The GDN rollback engine: the delivery is upstream's replay (a campaign, not a re-base step)

**Outcome (2026-12-03, r417):** done as scoped — both engines were A/B'd on the delivery's own shapes and replay
won; the snapshot form and `n_rs_batch` were deleted in one change, and the SSM archs' own `ggml_ssm_scan(..., K)`
snapshot form was deliberately kept (`WORKLOG.md` 261203.007, `INVARIANTS.md` r417).  The plan below is the record of
what was asked, kept for the next mechanism port of this shape.

**Why this is not part of the 261130 re-base (the maintainer's decision, 2026-11-30):** it is a real structural
pain point, it belongs in its own campaign, and the safe move is to keep the delivery's current behaviour and file
this row.  Moving the delivery to the replay approach is desirable eventually — it is the cleaner mechanism — but
its side effects are not yet known, so the port is out of scope for a re-base.

**What the re-base landed (so the campaign has a starting point).**  `d35dc4d9e` (ord 079, 52 files) replaces the
per-token state-snapshot rollback with a **replay** model: the gdn op takes the previous ubatch's pending inputs
(`pend_k`/`pend_v`/`pend_gb`/`n_rep`) and replays them before the new tokens, `ggml_gated_delta_net_ext(…, keep)`
is the new entry point, `ggml_gated_delta_net(…, K)` is `GGML_DEPRECATED` (it still works — the `K` snapshot path
was **not** deleted upstream), and `cparams.rs_replay` is auto-set for the delta-net/KDA architectures when
`n_rs_seq > 0`.  The delivery's `carry` merge (`DECISIONS.md` D102, `wip/upstream-rebase-261130/`) keeps **both**
engines: `n_rs_batch` and the snapshot path remain the live path, upstream's replay is compiled and is reachable
only through the A/B arm below.  That is a holding position, not an end state.

**What the campaign must answer, in order.**

1. **What the delivery's snapshot engine is actually buying.**  The delivery's win is documented as the **chunked
   GDN prefill kernel** and the `n_rs_batch` bound, *not* the snapshot engine itself (`DECISIONS.md` D102's
   precedent: upstream's replay was already the live rollback path on the abandoned campaign's build, with the
   chunked kernel unaffected because it dispatches on `K == 1`).  Re-confirm that on this tree, at ord 079 or later.
2. **The A/B**, on the delivery's own shapes: `scripts/gate-spec-gdn-split.sh` (a speculator must not choose the
   prefill split), the chunked-prefill arms, `scripts/gate-ckpt-reuse.sh` (rollback is the checkpoint path), the
   MTP four-axis protocol (`benchmarks/mtp-adaptive-methodology.md`) and the text/KLD pairs — replay vs snapshot,
   per architecture (delta-net, KDA, qwen4exp), on one, two and three devices.
3. **The side effects nobody has measured yet**, which is the reason for the campaign: the replay path keeps the
   *pending columns* of the last ubatch alive in every memory module (a second copy of the last ubatch's K/V/g for
   every sequence), so it trades the snapshot planes for a different memory shape at `n_rs_seq` = 0 too; the
   extra-state snapshot machinery (`s_copy_extra`, `find_slot`'s `rs_max` swap) exists only for the snapshot form
   and is what the delivery's **streamed KV / parked-slot** work interacts with (block 14); and `--kv-unified`,
   the attendance pool and the recurrent hybrid module all take part in the choice.
4. **Then decide**: replay wins → delete the snapshot engine **and** `n_rs_batch` in one change (no `#if 0`, no
   tombstone — `AGENTS.md`), having shown what the deletion costs at op level; snapshot wins → keep the union and
   make the snapshot the default for the shapes the A/B covers, and say so in `patches/README.md` block 0005.

**Re-entry condition (when this becomes urgent):** the first time an upstream commit touches the same seam again
(ord 204/262-style re-touches of a mechanism), or a delivery measurement that the snapshot engine's cost shows up
in, or the moment a *second* architecture needs replay to work at all.  **Records:** `DECISIONS.md` D102 (the
register entry, the stop and the characterisation), `wip/upstream-rebase-261130/LEDGER.md` (`A079`),
`DIAGNOSTIC.md` §35 (the A/B arm), `patches/README.md` block `0005`.

## 403. The D104 typed-instance FA port measures `q8_0` prefill ~10 % slower — investigate (a campaign, not a re-base step)

**What is measured, and where.**  `wip/upstream-rebase-261130/D104-PORT.md` → "the S9 read".  The 134-shape
`test-backend-ops perf -o FLASH_ATTN_EXT -b ROCm0 -p 'hsk=(128|256),hsv=(128|256),nh=(8|2)'` matrix, median of three
port runs against `~/.cache/rdna-boosts/gates/a159/fa134-baseline-2ab780e9b.txt` (the r383 FA structure):

| what | result |
|---|---|
| shapes faster > 2 % | **58** (the wins are f16 prefill at hsk 256/128, best **0.801x**) |
| within ±2 % | 69 |
| slower > 2 % | **6**, two of them coherent |

The two coherent losses are both **q8_0 prefill, hsk 256, GQA 8, kv 32768**:
`nb=2048` **26.71 → 29.45 ms (1.10x)** and `nb=1024` **13.90 → 15.02 ms (1.08x)**, identical in all three runs (the
port's own run-to-run spread is ~±2 %, so these are outside it).  `GGML_CUDA_FA_KV_NATIVE=0` on the same shapes reads
37.0 / 19.5 ms, so the native dequant arm is still worth its keep: the loss is INSIDE the typed (q8_0,q8_0)
instance's path, not a fall back to staging.

**Why it was not chased inside the re-base (the maintainer's decision, 2026-11-30, option C).**  The A/B has no
same-day control build — the baseline is a single run recorded on `2ab780e9b` on an earlier day — so the honest
state is "unexplained", and the re-base needed the hop to land.  It is recorded with its numbers, here, rather than
explained away (`AGENTS.md` rule 13).

**First step of the campaign (in this order):** (1) record a **same-day control** — rebuild `carry`'s FA structure in
the one source path and re-run the 134-shape matrix and the q8_0 prefill-logit KLD point against the port build on
the same day, so the 10 % is separated from the base day's clock/thermal state; (2) if it holds, compare the two
instantiations at op level — the typed (q8_0,q8_0) TU against the r383 runtime-typed one — on the shapes it serves,
not end to end; (3) only then look at the mechanism candidates (the native arm's placement inside the dense vs
rows loader split, `if constexpr` vs the runtime arm chain, register pressure/occupancy of the one-arm instance).
Do not touch the tile family in this campaign: its f16 wins and the q8_0 loss are in different instances.

**Related, and cheap to settle in the same campaign — two dead-weight sets `preserve.py` now proves mechanically
(its "reachable" test is the intersection of what the dispatch NAMES and what `ggml_cuda_fattn_tile_type()` can
RETURN):**

* **12 pre-existing**: the tile family's `f8_e4m3` instances, one per head size.  Their arms exist but the selector
  never returns `GGML_TYPE_F8_E4M3` (it maps the native codes and the BF16 arm, else F16), so they are dead at
  **both** points — the r05 finding, now proved rather than asserted.  They are compiled at the shipped default
  (`GGML_CUDA_FA_QUANTS` includes `f8_e4m3-f8_e4m3`), so this is one wasted TU today.
* **864 added by the typed port**: the generator emits the full 9x9 tile pair product, but the tile kernel reads ONE
  K/V type, so its select is diagonal and 72 of the 81 pairs can never be chosen.  They cost nothing at the default
  (only the 9 diagonal pairs are compiled) and ~80 min of single-core compile at `=all`.

**If they are removed** (the maintainer's standing rule: never-connected is removed, not preserved), the generator
emits the tile family per *diagonal* pair only, and `ggml_cuda_fattn_instances()` must then tolerate a combination
with no tile TU (`GGML_CUDA_FA_QUANTS=f8_e4m3-f8_e4m3` would otherwise hit the function's new FATAL_ERROR) — i.e.
keep the mma/vec TU as the requirement and make the tile TU optional per combination.  A generator + CMake change,
not a block change: ask before cutting it, since it changes the instance set a release ships.

**⚠️ DO NOT remove the `f8_e4m3` instances yet, even though they read dead (the maintainer, 2026-11-30).**  A commit
still ahead in the 261130 climb *references/uses* `f8_e4m3`, so the reachability proof is a statement about the
tree as it is TODAY, not about the tree the climb ends on: removing them now would pre-empt a later hop and make
that hop's own port harder for no gain.  The removal is therefore gated on the climb finishing (or on that commit
landing and being re-measured), and this row is the campaign that owns it.  The same caution applies to the 864
mixed tile pairs, which are dead by construction (one K/V type) rather than by a future reference.

**Re-entry condition:** the next FA touch on this seam, or a q8_0-KV prefill measurement that matters to a release
gate.  **Records:** `wip/upstream-rebase-261130/D104-PORT.md` (the S9 read), `DECISIONS.md` D104 (the decision and
the priority), `wip/upstream-rebase-261130/LEDGER.md` (`A159`).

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

## 409. The GCN sparse tile arm is carried with no GCN box to validate it on, and one of its selection rules is width-dependent

**State.**  `A255` (`bb5aacd61`, `DECISIONS.md` D109) ports upstream's GCN sparse FA tile arm into the delivery's tile
stack and makes it **inert on RDNA by construction** — the dispatch is compiled only under `defined(GGML_USE_HIP) &&
defined(GCN)`, so no RDNA build instantiates it at all, proved by the absent
`ggml_cuda_flash_attn_ext_tile_shall_use_sparse` symbol in the gfx1201 `libggml-hip.so` (`TRAPS.md` T-50).  That is the
right state for an arm this repo cannot run, but it leaves two things owed.

**Owed 1 — the arm is unvalidated.**  Nothing here can execute it (no gfx906-class device), so its correctness on GCN
rests on upstream's own CI plus the port's structural fidelity.  The rows upstream added to
`test-backend-ops -o FLASH_ATTN_EXT` land and pass **on RDNA through the dense fallback** (7703/7703), which is a
*compile and dispatch* check, not a sparse-kernel check.  Anyone with a GCN box owes: the same op matrix with the arm
reachable, plus a width-probe run.

**Owed 2 — the width-dependent selection is a purity question on GCN.**  `ggml_cuda_flash_attn_ext_tile_shall_use_sparse`
returns true for `DKQ == 256 && DV == 256 && gqa_ratio == 2` when `Q->ne[1] == 1 || n_kv_max <= 2*DKQ`, i.e. a decode
batch (W=1) and a verify batch (W=4) can take **different kernel families** — `GREEDY-PURITY.md` invariant 1's exact
shape, and the same class as the few-row WMMA arm (`#406`) and the band impurity (`#398`).  It is *not* a defect on RDNA
(the arm does not exist there), so it is parked rather than "fixed" blind: the fix, if GCN ever matters, is the invariant-5
shape — select one family from W=1 so decode and verify share it — and the instrument is `test-logits-width-probe` with
the arm reachable.

**Do not** resolve this by widening either guard to make the arm testable here: the arm's kernel body is
`#ifndef GCN -> NO_DEVICE_CODE`, so on RDNA it is an abort, not a measurement (`TRAPS.md` T-50).

## 410. `LLAMA_SEQPAR` declines under `-sm relaxed-tensor`, and enabling it is a decision, not a cleanup

**State.**  `src/models/qwen4exp.cpp` decides whether the delivery's sequence-parallel prefill engages with
`model.split_mode() != LLAMA_SPLIT_MODE_TENSOR` → "not engaged, split mode is not -sm tensor".  Block `0300` adds
`LLAMA_SPLIT_MODE_RELAXED_TENSOR`, which places the weights **identically** (one Meta device over the sub-devices), and
`src/llama-impl.h` states the rule for exactly this: every *is this the tensor path?* check must call
`llm_split_mode_is_tensor_like()`, never compare against one enum value.  Found at the `0300` refresh (`D108`,
2026-12-01, `wip/upstream-rebase-261130/`).

**Why it was not converted.**  The two modes are placement-identical, so the conversion is mechanically right — but
the effect is that an **unvalidated** delivery feature (seqpar) starts running on a mode it has never been measured on.
That is the delivery's "anything unmeasurable is OWED" rule applied the other way round: the safe state is the one
that declines with a census line, not the one that silently enables.  It is a behaviour change to a delivery arm, so
it is the maintainer's call rather than a re-base step.

**If it is to be enabled**, the arm is: a Flash-Next (`qwen4exp`) model under `-sm relaxed-tensor` vs `-sm tensor`
over the same device count — same-seed greedy text identical, `scripts/gate-prefill-logits.sh`, and the seqpar census
line showing it engaged (it prints why it declines today, which makes the control free).

## 412. The shapes this box validates are not bit-reproducible run to run, so every single-run TEXT oracle is a coin flip at long lengths (FOUND at r400)

**What.** Two identical fresh processes of the same build, same flags, produce **different prefill logits** and, on
a long enough generation, different greedy text.  Measured on r400 (`13bcd05d5`, build 12885): the logits dump
(`llama-perplexity --kl-divergence-base`, dumped twice and compared with `--kl-divergence`) reads **Max KLD
4.9e-5, Mean 0.000000, same-top-p 100.000 %** on the 27B Q8_0 at `-c 512 --chunks 8` — last-bit noise, no top-1
flip.  At text level, **eight identical `-n 512` plain runs of the q8_0/reasoning arm landed in FOUR basins**
(`9fde951db8b9` ×4, `6239a6775064`, `000437b135b*`, `8ff2f65843a7`); at `-n 200` eight runs read one text, so the
flip needs the long generation (a near-tie at ~word 435 of 512).

**It is not r400's.** The r385 build (`ca149fbe6`, `build-rocm-stock`) reads **5.3e-5** on the same probe.  The
mechanism is also not any of the obvious delivery seams — the spread is present with `GGML_CUDA_ALLREDUCE=none` /
`internal` / `ce`, on **1 GPU `-sm layer`** (no comm layer), with `-fa off`, with `GGML_CUDA_GDN_CHUNKED=0` and
`GDN_CHUNKED_BF16=0`, on Q8_0 **and** BF16 weights, and with `ROCBLAS_USE_HIPBLASLT=0` set.  Record and numbers:
`benchmarks/2026-12-01-r400-mtp-4axis.md`.

**Why it matters beyond one gate.** Every text oracle in the delivery that compares a *single* run against a
recorded hash, or two single runs against each other, inherits this: `gate-spec-purity.sh` (amended at r400 to
orient a mismatch by re-running the plain arm — see its header), the four-axis MTP purity arm (8/8 equal on r400,
but that equality is weaker evidence than it looks), and any `plain == draft` claim at `-n 3000`.
`-n 20` anchors are unaffected (measured stable), which is why the coherence arms remain the contract.

**The work.** (a) find the kernel: bisect by *op* not by model — the spread is on one device, so a
`test-backend-ops`-style self-comparison per op, or `rocprofv3` over one prefill ubatch, will name it, and the
candidates left are the GEMM/quantize families and the norms/rope reductions; (b) once named, decide whether it is
a defect (an atomics-based reduction) or the library (then document the pin that fixes it); (c) then make the text
oracles spread-aware where they are not yet.  Do **not** read a single long-run text difference as evidence of
anything until (a) is done.

**`(c)`, the audit (2026-12-01, after r400).**  The rule is now one implementation, `scripts/textbasin.sh` (the
`gate-spec-purity` pattern: the arm under test gets ONE run, the REFERENCE arm gets a `--repeats` budget, and the
candidate passes iff its text is one of the reference's basins).  `gate-spec-purity.sh` was refactored onto it —
**including its A/B manifests, which were still single-run at `-n 512`**, the exact shape measured to land in four
basins; a `--no-probe --n-axis 64` run still passes (2 manifests + 8 axes).  Every other gate that compares text,
by generation length (its own `NGEN` default):

| gate | `-n` | verdict |
|---|---|---|
| `gate-host-read-transport.sh` | 1000 | **at risk — owed** |
| `gate-spec-gdn-split.sh` | 600 | **at risk — owed** |
| `gate-spec-purity.sh` | 512 / 3000 | **done** (both halves on `textbasin.sh`) |
| `gate-spec-align.sh` | 400 | **at risk — owed** |
| `gate-graph-replay-width.sh`, `gate-spec-width-band.sh` | 300 | **at risk — owed** |
| `gate-mwr-exact.sh` | 256 | **at risk — owed** (its KLD point is already the strong half; only the text leg needs it) |
| `gate-mtp-dev-rows`, `gate-{draft-ctx,fast-topk,ffn-even,glu-inplace,gqa6-fold}.sh` | 128 | inside the measured-stable band (`-n 200` read one text 8/8) |
| everything else | <= 96 | inside the measured-stable band |

Each "owed" row is one small change plus one gate run of its own, and each needs its own decision because the
instrument differs: a **purity** claim (two arms must agree) is the basin form, while an **exactness** claim (the
fusor must be bit-identical) is stronger served by the op-level oracle it already has — do not convert an exactness
arm to a basin arm.  A gate whose `NGEN` is raised later must be re-checked against this table.  Nothing here
changes an arm that already uses KLD/op-level arithmetic.

## 414. `test-quant-type-selection` FAILS: block 03's MXFP4_MOE quant selection does not match upstream's snapshot (gate 49, FOUND at r400)

**What.** `scripts/check-offline-tests.sh` (gate 49) reports `Qwen3.6-27B: 13/33 ftype sections passed` and
`[MXFP4_MOE] override count mismatch: listed 402, matched 306`, with per-tensor `expected mxfp4, got q8_0` on
`attn_qkv`, `attn_gate`, `ssm_alpha` and `ssm_beta` in the hybrid layers (blk.57-62 on that fixture).  The test is
upstream's; the selection is block 0003's quantize dispatch API.  It is the "upstream's own test over the
delivery's replaced policy" class the gate exists for, so the gate is RED and this row is the debt.

**What to decide first.** Whether those four tensors *should* be q8_0 (a deliberate precision rule for the hybrid
attention/ssm projections — then the snapshot needs regenerating **and** the rule documented in
`patches/README.md` block 0003) or whether the dispatch is over-applying an override (then the fix is code).  The
regeneration command is printed by the gate (`test-quant-type-selection --generate`); do not regenerate before the
decision, because a regenerated snapshot silently blesses whatever the code does.

## 416. The RDNA2 wide-block `mmvf` arms did not compile on a 64-wide wave — the compile is FIXED at r400 (the 15-arch image matrix builds); what is owed is a GCN behavioural arm (FOUND at r400 by the widened matrix)

**What.** `ggml/src/ggml-cuda/mmvf.cu`'s per-instantiation `static_assert(vblock % warp_size == 0)` and
`assert(nv > 1)` fire for the RDNA2 wide-block arms (`vblock` 96/160/224, `nv == 1`) on **wave64**, so
`gfx908;gfx90a;gfx942;gfx950` fail to compile the tree:
`error: static assertion failed due to requirement '96 % warp_size == 0': bad vblock`, `'160 % ...'`, `'224 % ...'`,
`'nv > 1'` (the r400 container build, 2026-12-01, ROCm 7.14.1-full).  The blocks are valid only when
`warp_size == 32`, which is every RDNA arch and no CDNA one.

It is **not** an r400 regression: no earlier release compiled a wave64 target (r383's images were the six RDNA
arches), so nothing had exercised it.  It is also why r400's image default is the six RDNA arches again — the
`Dockerfile`'s comment records it, and widening the matrix back is blocked on this row.

**Fixed in the same release, and how.**  The assert now states the invariant that is true on every arch —
`static_assert(vblock % 32 == 0, ...)`, i.e. `vblock` is the fast path's VIRTUAL thread count — and the wave32
requirement stays where it is enforced: the launch predicate, which reads the physical warp size
(`GGML_CUDA_CC_IS_RDNA4(cc) && warp_size == 32`).  Block `0007` carries it; the TU was compile-verified for `gfx908`
on its own before the image matrix was re-run, and the 15-arch image default is back in
`.devops/rdna-rocm.Dockerfile`.

**Still owed.**  (1) A **GCN box** to run the arm: this repo has no gfx906-class device, so the compile is as far as
validation goes here — the *behavioural* arm (a delta-net / FA model with `n_rs_seq > 0` and a decode on a wave64
card) is the missing evidence, exactly `T-50`'s "owed, not passed".  (2) The five wave32 RDNA arches
(`gfx1101`, `gfx1102`, `gfx1103`, `gfx1152`, `gfx1153`) are in the shipped set and compile, but no release has *run* on
them either.  (3) Sweep `mmvf.cu`'s neighbour TUs (`mmvq.cu`, `mmq*.cu`, the BF16/WMMA arms) for the same class —
`T-49`'s corollary says a tile that publishes a lane-0-only reduction unguarded is the same bug one level down, and
any `warp_size`-dependent static assert is the same shape as the one fixed here.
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

## 421. A MIXED K/V pair with no compiled FA instance faults instead of staging (optional `0101`, found r411)

**What happens.**  `test-backend-ops -o FLASH_ATTN_EXT` on a build whose `GGML_CUDA_FA_QUANTS` does **not** include the
mixed pairs reaches the case whose log line is

```
no FlashAttention tile instance compiled for the mixed K/V pair q8_0-q4_0, staging both operands to f16 instead (slow)
```

and then aborts: `Queue error - HSA_STATUS_ERROR_MEMORY_FAULT`, a GPU-hang block, and
`Memory access fault ... kernel: dequantize_block<32, 2, &dequantize_q4_0, __half>`.  Both the `nb=32` and `nb=64`
rows at `hsk=hsv=256` do it; the same-type rows before them pass.  gfx1201, ROCm 10.2.0, HIP.

**Scope: it is the fallback, not the artifact.**  The staging path exists so `0101` degrades gracefully when a mixed
pair is not compiled.  The artifact's own configuration (the `fa12` set, `q8_0-q4_0` / `q8_0-q5_0` / `q8_0-q5_1`
compiled) never takes it and reads **14/14 PASS** in `scripts/gate-mixed-kv.sh`.  The delivered default set never
compiles a mixed pair and never reaches this code at all, which is why the released tree is unaffected -- established
by reproducing the abort on a build of the **r409 tag's** tree, i.e. before this artifact's r411 re-cut.

**Why it is filed rather than fixed here.**  It is not a release blocker and it is not this artifact's feature: the fix
belongs to the FA staging path (the staged `src1`/`dst` geometry at head 256 with a 4-bit V dequant), and it needs its
own arm-to-arm investigation rather than a change made inside a release cut.  It IS recorded where a consumer meets it:
`optional/mixed-kv/README.md` states, in "The build configuration this artifact needs", that a default-quants run must
not be read as evidence either way, and names the fault.

**Re-entry.**  Any `FLASH_ATTN_EXT` abort whose log carries the "staging both operands to f16" line, or a user report on
a mixed pair.  First steps: the staged copy's destination sizing per row at head 256, then gate
`test-backend-ops -o FLASH_ATTN_EXT` on the default-quants optional build, which must go from abort to N/N.

**Record.**  `WORKLOG.md` 261202.017 (the r411 entry's finding paragraph); `optional/mixed-kv/README.md`;
`scripts/gate-mixed-kv.sh` (the arm that trips it) and `scripts/gate-optional-build.sh` (the build it trips on).

## 422. The r383 re-cut left `ggml-cuda-try-fuse.cu` brace-unbalanced in the intermediate block trees

**What is true now.**  For blocks `0000`-`0015`, `git show <block>:ggml/src/ggml-cuda/ggml-cuda-try-fuse.cu` does not
parse: the `{`/`}` counts differ (block `0011` reads 803 open against 698 close, the final tree 860/860), because
`ggml_cuda_try_fuse_l2_clip` and `ggml_cuda_try_fuse_situ` are truncated mid-function and block `0016` restores the
tail.  Measured 2026-12-03 by scanning every block tree, while folding PR #417: the l2_clip matcher's hunk had *no
valid insertion point* at block `0011` — the `ggml_cuda_op_l2_clip(...)` call line is there, its `return n - 1; }` is
not — so the fold had to anchor on the call line and accept the missing trailing context.

**Why it is not a release defect.**  A block is a LAYER and a block tree is never built (r332): the shipped tree is
the applied set, which balances and builds, and `scripts/validate-set.sh`'s block-closure check reads 0.  What it costs
is diagnosis: a future `git am`/rebase touching `try-fuse.cu` meets a conflict whose cause is 500 lines away, and
`scripts/gate-per-block-build.sh` (the bisect tool) will blame block `0016` for a file nobody changed there.

**Re-entry.**  The next re-cut of `try-fuse.cu`, or the next pass of `wip/patch-restructure/`.  The repair is to move
each truncated tail back into the block that owns the function, then re-verify with `scripts/check-rung-file-sets.py`
plus a per-block brace/paren balance scan — a scan `validate-set.sh` does not do today, which is why the re-cut could
produce this without a red run.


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
