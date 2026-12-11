# MTP host h-rows ingest — PROMOTED at r476 (2026-12-11); this is the campaign record, not a live WIP

> **PROMOTED (r476, 2026-12-11) as an amendment to block `0013`.**  `LLAMA_MTP_DEV_ROWS=0` is reproducible.  The
> carrier was never the copy path: the target and the in-model drafter are two contexts over ONE process-wide expert
> cache (one table entry per (layer, role) -- `tables=72` for 24 host layers x 3 roles), the DEVICE h-rows path orders
> them with a host-side wait at the hand-over (`get_h_nextn_rows`/`set_h_nextn_rows`) and the HOST path had none, so
> the target's next ubatch ran while the drafter's ingest was in flight and a slot the ingest refilled was read by the
> target's own MoE.  `mtp_ingest_sync_enabled()` drains the drafter once per catch-up ingest, host path only
> (`LLAMA_MTP_INGEST_SYNC=0` = kill switch).  Measured: host arm 8/8 `92021e56ee6e` (4/4 distinct before),
> `gate-moe-residency-repro.sh` PASSES on that path with a census digit-identical to the device arm, the main 2-device
> `-sm tensor` split 3/3, cost 2238.5 -> 2233.1 t/s prompt and 91.1 -> 90.8 generation, prefill KLD 0.000000.  The gate
> also gained the `rows-host` arm it never had (it only ever ran the device default).  The two patches in this
> directory are what became that amendment and that gate arm.  `WORKLOG.md` 261210.024/025, `INVARIANTS.md` 261210.023,
> `patches/README.md` block `0013`, `DIAGNOSTIC.md`/`ENVIRONMENT.md` §3, `wip/CAMPAIGNS.md`.
>
> **Section O is the closing record** (root cause, the control that proves ordering over pacing, the validation
> matrix).  Sections K and L are the model the campaign held before the fix and are REFUTED -- read them for the
> ruled-out partitions, not for the mechanism.  Sections M and N carry the two campaign r473 exclusions that do not
> reproduce, which is why nothing could be attributed to r474.

**Status when the campaign opened (r473): non-default arm.** r473 ships the device h-rows ingest by default (block
`0013`) because the host feed was not reproducible under host-expert offload. This campaign was the follow-up: repair
the host path so the kill switch is safe and Windows/HIP users can choose the faster arm without a correctness hazard
-- which is what r476 did.  `INVARIANTS.md` r471 item 4 (corrected in r473, again in 261210.022, closed by
261210.023), `benchmarks/2026-12-10-mtp-host-rows-repro.md`.

## Reproduce

```
MODEL  /llm/models/Qwen3.6/35B-A3B/Q8_0/Qwen3.6-35B-A3B-Q8_0.gguf
FLAGS  -ngl 99 -sm layer -c 32768 -b 2048 -ub 2048 -ctk f16 -ctv f16 -fa auto
       -ncmoe 24 --limit-host-experts 8 -t 8
       --spec-type draft-mtp --spec-draft-n-max 3 --spec-draft-p-min 0
       -p prompts/prose-rdna-boosts.txt -n 300 --seed 42 --temp 0 --single-turn --no-display-prompt
ENV    HIP_VISIBLE_DEVICES=0 MOE_EXPERT_HEATMAP=load ROCBLAS_USE_HIPBLASLT=0
       OMP_WAIT_POLICY=PASSIVE KMP_BLOCKTIME=0 MOE_EXPERT_CACHE_MIB=8192
       LLAMA_MTP_DEV_ROWS=0          # the arm under test
```

`LLAMA_MTP_DEV_ROWS=0`: 4-8 distinct texts in 4-8 runs. Default (device): 16/16 one text.

**Re-baselined on r474** (tree `bf528172`, tip `548c5ed12`, rebuilt in the same `~/llama-scratch` path): device arm
**6/6 `1182 chars sha=92021e56ee6e`** -- unchanged -- host arm **6 distinct in 6**, and the oracle
`gate-moe-residency-repro.sh --quick` **PASSes** on the default with a census **digit-identical to r473**
(`h=0.9211 (213267/231528 reaches), fills=16752 evictions=9048`, acceptance `0.67340`) and **FAILs 4/4** with
`LLAMA_MTP_DEV_ROWS=0` (one of the four also landing on `92021e56ee6e`, which is why N=4 can only ever be a
quick check and the gate's N=8 is the real one).  **WRONG as a conclusion, corrected in M:** r474's blocks
`0008`+`0012` (the expert cache's type pinning, issue #471) are **NOT** inert for this campaign -- the re-baseline
re-ran only the default, the host arm and the oracle (no cache or `-t` partition), and both of those partitions
changed sign across r474 (cache-off: 9/10 diverged at r473 -> 4/4 stable; `-t 1`: 5/5 stable at r473 -> 3/3
distinct).  Its commit's "Q8_0 control census identical to the digit" is a statement about the **census**, and an
`-lv 4` census is not the text -- r473's `-t 1` is proof that a live defect can be hidable while every census
matches.  Read M before quoting this paragraph.

## What the r473 pass ruled out (each with its arm)

* **The expert cache.** — **RETRACTED at r474, see M.6:** on the pristine r474 tree `MOE_EXPERT_CACHE_MIB=0` makes
  the host arm stable (4/4, and the device arm reads the same text), so the cache is the carrier and not a bystander.
  The r473 arms below are kept as the record of what was measured then: `MOE_EXPERT_CACHE_MIB=0` spread
  (9 distinct/10 at `-ncmoe 24`, 8/8 at `-ncmoe 48`); `-ncmoe 8` is stable; `--spec-type none` is stable at 8192;
  `--spec-type ngram-simple` (verify width > 1, the same host experts) is stable.
* **Wrong or stale rows — RETRACTED, see 261210.018 below.** An instrument made the target's `h_nextn`
  device buffer and the host readback coexist, then compared every row the host feed uses against the device
  row the working path uses (including `pending_h`, with a mirrored upload) and read **zero mismatches**.
  That measurement is invalid as evidence about the shipped host arm: enabling the target's device buffer is
  itself what makes the host readback correct (261210.018, partition C). The shipped host arm reads
  different rows for every prompt ubatch after the first.
* **The upload.** The state input is written by `ggml_backend_tensor_set` (synchronous) in
  `llm_graph_input_embd_h::set_input` (`src/llama-graph.cpp`), not by an async copy.  (The CALL is synchronous;
  what the CUDA buffer does inside it — the async ring below 1 MiB, the pinned bounce above it — is a separate
  question, and 261210.018 leaves it open: partition D.)
* **The async input ring.** `GGML_CUDA_ASYNC_INPUT=0` and `GGML_CUDA_ASYNC_INPUT_BATCH=0` both still spread.
* **The nextn readback skip.** `LLAMA_MTP_TAIL_READBACK=0` still spreads.

**Invalid probe to not repeat:** enabling `llama_set_embeddings_nextn_dev` sets `write_h_nextn`, which
suppresses the host readback in `process_ubatch` (`if (nextn_rows && !write_h_nextn)`), so an arm that enables
the device buffer and still tries to use host rows feeds an unfilled buffer. Any A/B that needs both must
also force the host readback (`LLAMA_MTP_BOTH_ROWS` in the r473 probe branch, not shipped; 261210.018 used
it, and it is a DIFFERENT configuration from the shipped host arm — see partition C).

## 261210.018: the post-r473 instrument pass — TWO carriers, and the row comparison that "cleared" them was measured in the wrong configuration

Arm and tree: the `## Reproduce` block above, r473 tree `857a9298` (`~/llama-scratch`, ccache build), 3 x
R9700 gfx1201, ROCm 10.2.  **Every measurement in this campaign is on r473.**  r474 shipped tree `bf528172`
(tip `548c5ed12`, blocks `0008`+`0012`, issue #471 -- the expert cache's type pinning), so a session continuing
this work must re-establish the baselines on `bf528172` first: the fault model in K is a copy-ordering one and
touches neither block, but "the arms were measured on another tree" is never good enough for a repair. Every arm is a fresh process, `-n 300`, greedy, no `-lv`. Baseline reconfirmed:
default (device) **6/6 one text `92021e56ee6e`**; `LLAMA_MTP_DEV_ROWS=0` **5 distinct in 6** (and 6 distinct in
6 in each of the five further arms below); the oracle `scripts/gate-moe-residency-repro.sh --quick` **PASSes** on the default and
**FAILs** with the kill switch (4 distinct in 4).

### A. Cheap no-rebuild arms that do NOT fix it (6 runs each, host arm)

`LLAMA_DRAFT_SCHED2=0` (one scheduler for both draft graphs), `GGML_SCHED_SYNC_GRAPH_INPUTS=0`,
`LLAMA_OUTPUT_PINNED=0`, `GGML_CUDA_ASYNC_INPUT_LAZY_DONE=0`: **all spread, 6/6.**

### B. The trigger is prompt ubatches AFTER THE FIRST

Shortening the prompt to 2400 bytes (one prompt ubatch, then decode rounds) makes the host arm **stable 4/4
and byte-identical to the device arm** (`918 chars sha=8306371aabd9`). So the defect needs a prompt that
spans more than one ubatch; every decode-only arm is a false negative.

### C. Partition: in the pure-host configuration the target h-rows the ingest reads are not the ones the
device path reads for prompt ubatches after the first — and enabling the device buffer is what HIDES it

**Revised 261210.018 (see §H): this is a statement about the VALUES, not about the readback being broken.**
The in-run comparison (host rows vs the same run's device rows) matches 100 %, so the copy delivers whatever
the graph computed; the cross-run/cross-arm difference is a race whose window is host pacing (§H), and
`-t 1` only narrows the window rather than fixing anything.  The discriminating re-run is written down in §H.


A trace of the ingest's own source rows (`llama_get_embeddings_nextn()` → `h_tgt + (k-1)*n_embd`, i.e. exactly
what is fed), against a device-arm trace of the rows its `get_rows` path reads, same round, same
`pos`/`id`: round 0 (pos 0..2047) **2048/2048 identical**; round 1 (pos 2048..3207, n = 1160)
**1/1160** (only the `k=0` pending row, which is a host upload in both arms); round 2 (n = 2044)
**0/2044**; decode rounds **0/4**. A byte dump of round 1 confirms it is not a shift or a permutation: the
host rows are h-like (`|h| ~ 1.7`, row norm ~ 100) but no host row matches any of the 5252 device prompt rows
(nearest-neighbour distance 42-129), and they differ run to run.

It is not a tear of the copy: hashing the destination immediately and again after a `llama_synchronize(ctx_tgt)`
is identical, and a second independent async copy of the same tensor into a scratch host buffer is
**byte-identical on every one of 411 readbacks** (`same=1`, `same=0` never) — the tensor region really holds that data.

**The correction to the r473 record.** Enabling the target's device nextn buffer
(`llama_set_embeddings_nextn_dev`, which is what the device arm does and what the 261210.015 instrument did)
makes the host readback **correct**: with both the device rows and a forced host readback the host rows equal
the device rows for **100 % of the non-pending rows** (5641 rows; the only mismatches are the
`n_batch_tgt+seq` pending row, which the host path never uploads). That instrument therefore measured a
configuration in which the readback works, not the shipped host arm. Do not cite it as "the rows are right".

### D. Partition (pivotal): the row values are NOT the only carrier

With the device rows enabled (so the readback is right, per C) and the ingest still on **host** rows, the arm
**still spreads: 5 distinct in 6** (2 of the 6 read the reference `92021e56ee6e`). Same rows as the working
path, same text duty — so a second, independent nondeterminism sits downstream of the readback, in the draft's
host `mtp_h_input` graph input (32 KB per decode round, `ggml_backend_tensor_set` → the async input ring)
against the device path's 4-index `h_rows` + `get_rows`.

### E. The ordering probe does not fix it

* `llama_synchronize` of **both** draft schedulers immediately before every `set_inputs` on the MTP context
  (so no previous draft graph can still be reading a compute-buffer input): **6/6 distinct**.
* Completing the readbacks of the **last** ubatch of a decode call (today `readback_sync` runs only for
  multi-ubatch calls, `if (!mctx->next()) break;` precedes it): **6/6 distinct**.

So "the previous graph is still reading the input when the next `set_input` writes it" is **not sufficient**,
and neither is a stale readback destination.

### F. The Heisenbug, stated so the next session does not lose a day to it

An instrument that adds a *whole-region* hash (~30 ms of host work per ubatch, `.h` dumps, `H` lines) makes the
host arm **stable and identical to the device arm**; a per-row trace with `fflush` does not. So "it got stable"
is never evidence about the arm — and an instrument must be judged by whether the arm it measures still spreads
(C's trace runs did: the host run read 1139 chars, not the reference).

### G. Not the heatmap — checked, because it is the one pinned input that could move

`MOE_EXPERT_HEATMAP=load` is a hard freeze in the code (`moe-expert-cache.cu`: `g_heat_frozen = true`,
`g_heat_write_ok = false`, path = the sidecar; "load + seed, never write"), and it is frozen in fact: the map's
sha256 is identical before and after a batch of runs (`25fd80461d84…`, mtime Dec 4). Three measurements say it
is not a run-to-run variable either:

* **Round 0 does not move.** The target's first prompt ubatch is 2048/2048 rows byte-identical across runs AND
  across arms. A different prior would move the target's forward, and round 0 with it.
* **The device arm's residency census is digit-identical twice**: `h=0.9211 (213267/231528 reaches),
  fills=16752 evictions=9048` in both runs. The pinned state (prior + arena + access stream) is reproduced
  exactly, so no policy input is drifting.
* **The host arm's census DOES differ (fills 16575 vs 16500, evictions 8871 vs 8796, reaches 236136 vs 224616) —
  downstream, not upstream.** The reach count moves because a different draft changes the verify width, i.e. the
  expert access stream; residency is a closed loop with that stream (`heat_rank_vec()` returns the live
  `heat_dec` decode tally whenever it is non-zero, so eviction ranking follows the run's own accesses). The
  census is therefore an OUTPUT of the divergence and can never be used as an invariant across arms.

**The trap this closes.** `MOE_EXPERT_HEATMAP` defaults to `1`, which *writes the prior at exit* (60 s
debounce). An arm that forgets `=load` therefore changes the input to the next run, and a "spread" measured
that way is heatmap learning, not a defect — and the curated sidecar gets overwritten. Every arm in this
campaign pins `=load`; a re-runner should `sha256sum` the map before and after the batch.

### H. NOT the CPU/GPU width placement, and NOT host compute — `-t` is a RATE knob on the race

* **Forcing every host-resident op onto the GPU does NOT fix it.** `GGML_OP_OFFLOAD_MIN_BATCH=1` (that is
  the width rule the question is about: below `MIN_BATCH` — default 32 — an op whose `src0` is in a host
  buffer is computed on the host; `GGML_MOE_HOST_OFFLOAD=1` only rescues routed `MUL_MAT_ID`): host arm
  **6 distinct in 6**, unchanged.
* **Fewer host threads SHRINK the spread monotonically — it is a rate knob, not a determinism knob.**
  `-t 8` 5 distinct/6 · `-t 4` 3/4 · `-t 2` 2/4 (3 of the 4 read the reference `92021e56ee6e`) · `-t 1` **1/5,
  and every one of the five is the device arm's own text** (`1182 chars sha=92021e56ee6e`). A window that
  closes as the host slows is the TIMING signature (the same one §F records for the hashes and the dump), not
  a value-determinism bug: `-t 1` reads the device arm's exact text because the values were always right, and
  the race was being won by the host.

**So do not read `-t 1` as a fix or as a partition that clears anything.** It costs the host its parallelism
on every other arm and it hides the defect instead of removing it.  What it does say is *where* to look: with
`MIN_BATCH=1` there is no host-placed op to blame, and `-t` does **not** size the delivery's own host-side
pools (`pf_read_pool` is sized by `g_pf_readers`, not `n_threads`), so `-t` can only be acting on host PACING.
The candidates that pacing exposes are the handshakes that are not ordered by stream semantics:
`ggml_cuda_async_input_*`'s per-thread origin / `done_ev` / `flush_ev` chain, the `ggml_threadpool_pause`
that `graph_compute` issues after the async compute when `n_splits > 1` (the target's decode graph is 26
splits, the draft's small graph 2), and the target readback D2H that `readback_sync` does **not** complete for
a single-ubatch decode (`if (!mctx->next()) break;` precedes it).

**Discriminating re-run owed for §C:** repeat the §C row dump at `-t 1`. If the host rows then match the
device arm's, the readback is fine and §C becomes "the values the ingest reads differ across runs, not the
copy"; if they still differ at `-t 1`, §C's readback defect stands on its own.

### I. The H2D delivery: the transport is the GATHER, and neither transport is the carrier

Census (`-lv 4`) of the arm under test: `transport: no H2D staging region is carved on this run, so every host
table gathers (2048 tok) -- the transport declined at load`, and `the host expert master is pageable
(pool-backed); the in-place cold read is disabled and misses are served from the pinned host pool`.  So the
active host-expert delivery is the **gather** (whole-table H2D fills through the pinned pool), not the staged
pipeline and not the in-place cold read.  Forcing the other side:

| arm | result |
|---|---|
| default (gather; `GGML_SCHED_DEVGATHER` mode 1) | 5 distinct / 6 |
| `GGML_SCHED_DEVGATHER=2` (gather forced for every pool-backed table) | 4 / 4 |
| **staged forced** (`GGML_SCHED_STAGE_FILL_KEEPUP=0 GGML_SCHED_DEVGATHER=0 GGML_SCHED_STAGE_MIN_TOKENS=0`) | **6 / 6** — `host read transport ... reads 347` against `6428`, i.e. the transport really changed |
| the same forced staging on the **device** arm | 4/4 one text (`92021e56ee6e`) |

So the spread is **transport-agnostic**: forcing either side does not change it, and the staged transport does
not poison the device arm.  Two knobs that do NOT do what their names suggest, worth recording: the transport
declines when *no staging region is carved*, and `GGML_SCHED_STAGE_FILL_GBPS` is the **floor** the measured fill
must beat (`fill < floor` → decline), so raising it declines harder; `GGML_SCHED_STAGE_FILL_KEEPUP=0` is what
forces the carve.

### J. The trigger is the host-resident TOKEN EMBEDDING, not the transport — measured by removing it

With `GGML_OP_OFFLOAD_MIN_BATCH=1` there is still host compute: the placement dump (`GGML_SCHED_DEBUG=2 -lv 5`)
shows **88 nodes on the CPU**, all `GET_ROWS` over host-resident embedding tables (`model.input_embed` and
`node_1` = the target's, and the draft's own `mtp_tok_embd-40`).  They stay on the CPU because the *table* is
host-resident, which the width rule cannot move.  Forcing the table to the device (`-ot token_embd=ROCm0`)
removes them entirely (1229/1229 splits on ROCm0) and the host arm becomes **6/6 stable at the device arm's
text** (`1182 chars sha=92021e56ee6e`), at the default `-t 8`.

**But a gather cannot produce different bytes from a thread count**, and the evidence says its values are
right (every host-arm run agrees for the first ~600 generated characters, and round 0's 2048 h-rows are
byte-identical across runs).  So the CPU nodes are a *trigger*, not a *computation* — and what they add is a
**split boundary plus a 16 MB host->device copy per ubatch** (`model.input_embed`, `n_embd x n_tokens x 4 B`).

**What that copy actually is** (`GGML_SCHED_FASTPATH_TRACE`, 60 probes): the scheduler's *fast async host-input
path* (`ggml_backend_sched_copy_input`, upstream D103) is evaluated **before** both of the delivery's guards for
this input class — `sched_sync_graph_inputs()` (r35, "a split input that is a view of a user graph input is
written by the host on every ubatch, so the async H2D path can read the next ubatch's value, or a torn/racing
one") and `host_large` (r235, "above the limit no backend snapshots it").  It has **no size test at all**, and

  * `model.input_embed` **16,777,216 B**, `graph_input=0` — a CPU split's output;
  * `mtp_h_input` **4,194,304 B**, `graph_input=1` — the draft's ingest input is itself a *split input* (a host
    tensor copied per split, not just the `set_input` write the campaign assumed);
  * `inp_pos` / `attn_inp_kq_mask` / `..._idxs` — graph inputs, small enough for the ring;

all take `ggml_backend_cuda_set_tensor_async`, which snapshots through the pinned ring **only at or below
`GGML_CUDA_ASYNC_INPUT_MAX` = 1 MiB** and otherwise issues a bare `cudaMemcpyAsync` from the caller's LIVE host
pointer.  So the two biggest host inputs on this arm are exactly the two the snapshot does not cover, and their
correctness rests on one `ggml_backend_synchronize(split_backend)` after the input pass.  The gather makes that
synchronize a *producer-side* dependency: the pool writes the 16 MB source, the copy engine reads it later, and
the only thing that orders them today is that the CPU backend's graph compute happens to be host-synchronous.

### K. WHERE THE FAULT LIES (the model this session reached)

**One sentence.** The MTP draft's catch-up ingest is fed from a **host compute buffer produced by the ggml CPU
thread pool** (the host-resident token-embedding `GET_ROWS`: `model.input_embed` / `node_1` for the target and
`mtp_tok_embd-40` for the draft), and that buffer reaches the draft's graph through a **copy path with no
producer-side ordering and no snapshot above 1 MiB**, so whether the ingest sees the intended rows depends on
host thread pacing.  The device h-rows path (`LLAMA_MTP_DEV_ROWS` default) has no such buffer, which is why it
is reproducible.

**The evidence chain, each link measured:**

1. The spread needs a prompt that spans **more than one ubatch** (a 2400-byte prompt is stable 4/4 and identical
   to the device arm).  Decode-only arms are false negatives.
2. The spread is **transport-agnostic**: gather (default) 5/6, gather forced (`GGML_SCHED_DEVGATHER=2`) 4/4,
   staged forced (`GGML_SCHED_STAGE_FILL_KEEPUP=0 GGML_SCHED_DEVGATHER=0 GGML_SCHED_STAGE_MIN_TOKENS=0`) 6/6 --
   with the transport demonstrably changed (`host read transport ... reads 347` against `6428`) -- and the device
   arm stays 4/4 stable under forced staging.  See I.
3. The spread is **not** the CPU/GPU width placement (`GGML_OP_OFFLOAD_MIN_BATCH=1`: 6/6) and the remaining
   host nodes at that setting are **88 `GET_ROWS`** over host-resident embedding tables (see J).
4. **Removing those nodes removes the defect**: `-ot token_embd=ROCm0` -> 1229/1229 splits on ROCm0, host arm
   6/6 stable at the device arm's text, at the default `-t 8` (see J).
5. Their **values are right** (identical generated prefix in every host-arm run; round 0's 2048 h-rows
   byte-identical across runs) -- so they are a trigger, not a computation.
6. What they add is a **CPU split whose 16 MB output is consumed by an H2D copy**, and the measured copy path is
   `ggml_backend_sched_copy_input`'s *fast async host-input path*, which is evaluated **before**
   `sched_sync_graph_inputs()` (r35) and before the `host_large` test (r235), has **no size test**, and reaches
   `ggml_backend_cuda_set_tensor_async`, which snapshots through the pinned ring **only at or below
   `GGML_CUDA_ASYNC_INPUT_MAX` = 1 MiB**.  Measured (60 probes): `model.input_embed` **16,777,216 B,
   `graph_input=0`** (a CPU split's output) and `mtp_h_input` **4,194,304 B, `graph_input=1`** (the draft's
   ingest input is itself a *split input*, not only a `set_input` write) -- both above the limit, so both are a
   bare live-pointer `cudaMemcpyAsync`.
7. **The producer is the differentiating factor, and it is the un-serialised part.**  `mtp_h_input` is written by
   the *same host thread* that issues the copy (program order); `model.input_embed` is written by the **thread
   pool**.  Nothing in the scheduler contract makes "the CPU split that produces this buffer has finished" a
   precondition of the copy: ordering today rests only on (a) `ggml_backend_cpu_graph_compute` being
   host-synchronous and (b) one **destination-side** `if (host_read_pending) ggml_backend_synchronize
   (split_backend)` after the input pass, which waits for the *copy*, not for the producer -- and on the ring path
   the copy is not even on that stream.  This is the delivery's own r235 hazard class ("a copy still queued
   behind earlier work then reads the next ubatch's bytes"), still open on the fast path.
8. **Why three unrelated knobs "fix" it**: `-t 1` (5/5 at the device text), a whole-region hash instrument
   (~30 ms/ubatch), and `-ot token_embd=ROCm0` all change how long the host takes to reach that copy and how
   much is in flight (the last also deletes the 16 MB buffer).  `-t 2` 2 distinct/4, `-t 4` 3/4, `-t 8` 5/6 is a
   window closing monotonically as the host slows -- a *pacing* signature, not a value-determinism one (see H).

**What is NOT established.**  No tear has been *observed*; the model above is a down-selection, and the one link
that is inference rather than measurement is (7) -- that the pool-produced buffer is read by the copy before the
producer is finished (or before an *earlier* copy of it has drained).  The rule that follows: **the next step is
the guard in L, and if the guard does not fix it, the model is wrong at (7)** -- not at (1)-(6), which are
measured.

**SUPERSEDED by M: link (7) is REFUTED, and so is the whole "the fault is in the copy" reading of K.**  The
guard was built, proven to fire, and did not fix the arm; the readback was then measured to be settled every
round, and the target's inputs were measured identical across runs while its h rows were not.  Read M before
using anything above K.7.

### L. THE FIX CANDIDATE, in detail

**SUPERSEDED by M: A was built and does not fix it, and B is strictly narrower than A, so B is moot.  Do not
rebuild either.  The measurement that replaced them is in M.**

**A. The guard (primary, ~5 lines, one condition).**  Extend the delivery's own r235 rule into the fast path so a
host input above the snapshot limit can never take the unsnapshotted live-pointer copy.  In
`ggml_backend_sched_copy_input` (`ggml/src/ggml-backend.cpp`), the fast path today is:

```cpp
    ggml_backend_buffer_t input_buf = input->view_src ? input->view_src->buffer : input->buffer;
    if (sched->fast_async_host_input[split_backend_id] && sched->events[split_backend_id][sched->cur_copy] == NULL &&
            ggml_backend_dev_type(ggml_backend_get_device(input_backend)) == GGML_BACKEND_DEVICE_TYPE_CPU &&
            ggml_backend_buffer_is_host(input_buf) && !ggml_backend_sched_is_host_weight(input) && ggml_nbytes(input) > 0) {
        ggml_backend_tensor_set_async(split_backend, input_cpy, input->data, 0, ggml_nbytes(input));
        return true;
    }
```

and the candidate is one added condition:

```cpp
            ggml_nbytes(input) <= GGML_BACKEND_ASYNC_SNAPSHOT_MAX &&     // the ring's snapshot limit (1 MiB)
```

so a larger host input falls through to the branches below it, which are already the delivery's two guards: the
`GGML_TENSOR_FLAG_INPUT` / `sched_sync_graph_inputs()` branch (`ggml_backend_tensor_copy`, synchronous) and the
`host_large` branch of the else-arm (also synchronous).  Keep `GGML_SCHED_ASYNC_LARGE_HOST_INPUT=1` as the A/B
that restores today's behaviour (it exists for the r235 rule; the guard should honour it too, so the arm stays
bisectable).

**B. Its narrow variant,** if A proves too broad (A also makes `mtp_h_input` synchronous, which costs the draft
one blocking 4 MB copy per round): condition the guard on the producer instead of the size -- apply it only when
the input is **not** a graph input (`!(input->flags & GGML_TENSOR_FLAG_INPUT)`), i.e. only for a CPU split's
output.  A and B differ only in whether `mtp_h_input` keeps its live-pointer copy, and **comparing A against B is
the experiment that says whether the CPU-split producer or the unsnapshotted copy is the operative part**, because
the stable `-ot token_embd=ROCm0` arm keeps `mtp_h_input` unsnapshotted (K.7).

**C. If A and B both fail**, the model is wrong at K.7 and the instrument that decides it is a **byte
comparison, not a hash**: dump `ubatch->embd_state` / the host `model.input_embed` rows with `fwrite` (a
whole-region FNV hash is ~30 ms/ubatch and stabilises this arm -- see F) for two `-t 8` runs and diff; then read
`input_cpy` back from the device after `host_read_pending`'s synchronize and diff against the host source.  Same
bytes => the copy is faithful and the defect is elsewhere in the ingest (re-open C/D); different bytes => torn
copy, and the guard's *placement* is what to fix next.

**What the fix must NOT do**, in order of importance: move the **device** arm's text (`92021e56ee6e` at `-n 300`,
and the four-axis acceptance at depth); regress r235's arm (`GGML_SCHED_ASYNC_LARGE_HOST_INPUT=1` must still
reproduce today's behaviour); cost the common path (the guard fires only above 1 MiB: one copy per ubatch for the
embedding, one per draft ingest round).  Note that A also removes a *performance* asymmetry nobody has measured:
today a 16 MB host input per ubatch is copied asynchronously from a live pointer, which is only "fast" because it
is unsafe.

**Test plan, in the order that fails fastest:**

```bash
cd ~/llama-scratch && cmake --build build-rocm --target llama-cli -j 24      # ~15 s (ccache)
~/mtp-arm.sh 6 fixA LLAMA_MTP_DEV_ROWS=0        # expect 6/6 ONE text == 92021e56ee6e  (the host arm)
~/mtp-arm.sh 6 fixA-dev                         # the device arm unchanged: 6/6 92021e56ee6e
~/mtp-arm.sh 4 fixA-off LLAMA_MTP_DEV_ROWS=0 GGML_SCHED_ASYNC_LARGE_HOST_INPUT=1   # non-vacuity: spreads again
LLAMA_CLI=~/llama-scratch/build-rocm/bin/llama-cli ./scripts/gate-moe-residency-repro.sh                       # PASS
LLAMA_CLI=~/llama-scratch/build-rocm/bin/llama-cli LLAMA_MTP_DEV_ROWS=0 ./scripts/gate-moe-residency-repro.sh  # PASS = the point
./scripts/gate-mtp-dev-rows.sh; ./scripts/gate-spec-purity.sh; ./scripts/gate-prefill-logits.sh; ./scripts/check-gpu-faults.sh
./scripts/gate-evidence.sh record --tree <new tree> --gate moe-residency-repro --verdict PASS --note "..."
```

**Then, and only then**, a delivery cut.  The change is in the scheduler, so it is an *amendment to the block that
owns `ggml/src/ggml-backend.cpp`* -- a maintainer decision (AGENTS: never cut, renumber or promote without
asking).  It owes `patches/README.md`'s block note, an `INVARIANTS` entry for the fault model, the `TODO` #318
thread (the Windows/HIP user whose -1.3...-1.6 % is why the host path exists at all), and
`ENVIRONMENT.md`/`DIAGNOSTIC.md` if the guard gets its own switch.

### M. L.A is REFUTED, the carrier is the expert-cache ARENA, and r474's blocks 0008+0012 are NOT inert

Every arm below is the campaign arm (`~/mtp-arm.sh`, `-t 8`, `-ncmoe 24 --limit-host-experts 8`,
`MOE_EXPERT_CACHE_MIB=8192`, `MOE_EXPERT_HEATMAP=load`), host ingest = `LLAMA_MTP_DEV_ROWS=0`, on the **pristine
r474 tree `bf528172`** (`~/llama-scratch` clean, `git status` empty).  The device arm is the control.

1. **Baselines reproduce:** device **6/6 `92021e56ee6e`** (unchanged); host **6 distinct in 6**.
2. **L.A is built and PROVEN to fire, and it does not fix the arm.**  One condition added to the fast async
   host-input path in `ggml_backend_sched_copy_input` (`ggml_nbytes(input) <= GGML_BACKEND_ASYNC_SNAPSHOT_MAX ||
   sched_async_large_host_input()`), with a probe trace (`LLAMA_SCHED_COPY_TRACE`) showing every big host input
   now leaving that path: `model.input_embed 16777216 -> sync-large`, `mtp_tok_embd-40 4194304 -> sync-large`,
   `mtp_h_input 4194304 -> sync-input` (the r35 graph-input branch), and none on `fast-async`.  Result: host arm
   **6 distinct in 6**, device arm **6/6 `92021e56ee6e`**.  So the unsnapshotted live-pointer H2D copy is **not**
   the carrier -- K.7 is refuted.  **L.B is strictly narrower than A** (B syncs only the non-graph-input subset,
   A syncs that plus `mtp_h_input`), so A's failure decides B as well: do not rebuild it.  A-vs-B no longer
   discriminates anything.
3. **The readback is not torn, and it never reads past the h tensor.**  `src_h` (the rows
   `llama_get_embeddings_nextn()` hands over, dumped with `fwrite`) and `src_h_sync` (the same rows again after
   `llama_synchronize(ctx_tgt)`) were **byte-identical in every round**: 103/103, 99/99 and 100/100 blocks over
   three run pairs, prompt and decode rounds alike.  And `t_h_nextn->ne[1] == n_rows` on every round (printed per
   round with `LLAMA_MTP_DUMP`: `h_ne1=2048/1160/2044/4/1`, `name=h_nextn`), so the D2H never reads the arena
   beside the tensor.
4. **The target's INPUT is identical across runs; its h is not.**  43 MB of `model.input_embed` (all three prompt
   ubatches: 2048, 1160, 2044 rows) are **byte-identical** across two host-arm runs, and so are the draft's
   ingest-row indices.  The h rows are not: prompt ubatch 0 byte-identical, ubatch 1 uncorrelated (mean per-row
   cosine **0.17** against the device arm, no row of it found in any other block of either run), ubatch 2
   same-index cosine **0.96**.  Identical input, different h = the compute moved, not the copy.
5. **The device-rows arm's h is byte-identical across runs** (46 MB, every round, both runs) -- the h
   nondeterminism is specific to the host-ingest arm, which is why that arm's text is reproducible.
6. **`MOE_EXPERT_CACHE_MIB=0` removes the defect**, pristine build: host arm **4/4** and device arm **2/2** both
   read **`af1ee942d413`**, and with the dumps on, every block (ingest rows, target embeddings, draft rows) is
   byte-identical across runs.  Two arms that normally read different texts now agree, so this is the arena, not
   a numerics difference.
7. **`-devd ROCm1`** (the in-model MTP draft on a second GPU, so the two contexts no longer share an arena)
   removes it too: **2/2 `92021e56ee6e`** at the default `-t 8` and the default arena.
8. **`-t 1` no longer hides it on r474**: 3 runs, 3 distinct (1109/1182/1012 chars), where r473 recorded 5/5 all
   at the device text.

**What that says.**  Remove the arena (6) or separate the arenas (7) and the arm is reproducible; change any copy
path (2, 3) and nothing moves.  So the carrier is the **expert-cache arena, shared by the target and the in-model
MTP draft, exercised at PREFILL width**, and the host-ingest path's role is to let the two contexts' work
interleave.  The magnitude matters: a cosine of 0.17 on h is a wrong-result magnitude, not a kernel-choice one, so
this is #471's class (the cache serving experts to a kernel that reads them differently) reached at prefill width,
not GREEDY-PURITY §89's near-tie numerics.

**r474 is NOT inert, and the re-baseline note in `WORKLOG.md` 261210.018 item 11 is wrong.**  Two of the campaign's
perturbations changed sign across r474's blocks `0008`+`0012`: cache-off now *fixes* the arm (r473: 9/10 diverged
at `-ncmoe 24`) and `-t 1` no longer hides it (r473: 5/5 stable).  A change that flips both perturbations is in
this defect's path, not beside it.  Its commit's "Q8_0 control census identical to the digit" is a statement about
the **census**, and the census is not the text (`-t 1` at r473 is the proof: same defect, hidable).  The re-baseline
was therefore incomplete: it re-ran the default, the host arm and the oracle, and no cache/`-t` partition.

**Next, in order (each needs the maintainer's decision, because a repair is an amendment):**

1. **Attribute the sign change:** re-cut blocks `0008`/`0012` at r473's content on the current base (one build) and
   re-run (8) and (6).  That says whether r474's type pinning is the trigger or only the amplifier.
2. **The code question for the r474 patch:** can one cache-served table be served by a *different kernel path* at
   prefill width (`mul_mat_q`) than at decode width (`mul_mat_vq`) *within one run*?  A table pinned to the MMVQ
   type set is legal for MMQ, so the pin alone should not matter -- but a table that is IDENTITY when its type is
   served and UNCACHED otherwise, resolved against a *live* residency/routing state, can serve the same op two
   ways.  That is the hypothesis this campaign now owes a measurement, and it is where a wrong-magnitude h can
   come from.
3. **Until it is explained**, the shipped default (device ingest) is byte-reproducible and unaffected.  The host
   path is a **bisect/restore arm** and must be documented as reproducible only with the arena off or with the
   draft on another device -- not as an equivalent path (same no-stub rule as `wip/` records).

Probes used here and **not shipped** (all reverted; `~/llama-scratch` clean at `bf528172`): `LLAMA_SCHED_COPY_TRACE`,
`LLAMA_MTP_DUMP` (dumps `src_h`, `src_h_sync`, `pending_h`, `draft_in`, `dev_h`, `tgt_embd` and a per-round
`readback.idx`), plus a probe-only `llama_synchronize(ctx_tgt)` before the ingest.  A dump of a whole region is
~80 MB per run at these sizes and does **not** stabilise the arm (two instrumented `-t 8` runs still read 1128 vs
1073 chars) -- which is what makes the cache-off result at (6) a fact and not an instrument artefact: an
instrument can only stabilise, and the same instrumented build still spread with the arena on.

### N. r473 does not reproduce two of its own exclusions; the carrier is the CACHE's table identity

Arms and numbers are `WORKLOG.md` 261210.020.  Short form, because this supersedes parts of M and of the A-J list:

* **The r473 record's two most load-bearing exclusions do not reproduce on r473 itself.**  On tree `857a9298`:
  `MOE_EXPERT_CACHE_MIB=0` is **stable 4/4** (`af1ee942d413`) and `-t 1` **still spreads 3/3**.  The record says
  the opposite for both.  Do not use either as a partition without re-running it on the tree you are on, and do not
  attribute a change of sign to r474 on the strength of them -- 261210.019 did, and its AMENDED line retires that.
  M's arena result stands on its own measurement (cache-off 4/4 stable on r474, `-devd ROCm1` 2/2
  `92021e56ee6e`), and so does the L.A refutation.
* **Neither in-band switch is the carrier:** `MOE_HOST_POOL_COLD=0` 3/3 distinct, `MOE_EXPERT_PREFILL_IN_PLACE=0`
  3/3 distinct.
* **The width axis is closed by the code, not by a measurement gap.**  The cold seam exists only in the routed
  MMVQ kernel, so in-place serving above the band is gated on **identity** tables (`slots >= n_experts`, raw ids
  over a full mirror).  One table is never served by MMQ at prefill and MMVQ at decode through a cold id.
* **What is shared across widths AND contexts is the table entry.**  `g_sem_to_id` keys on
  `(layer, sem_role, device)`, `g_alias_to_id` on the weight copy's device pointer, and `alias_find_checked`
  guards on device+layer+role -- all identical for the target and the in-model MTP draft, which are the same model.
  One arena, one residency decision, one `taken_cpy` promise, two contexts, with residency fed by a routing stream
  that interleaves the draft's 2048-row prefill with the target's ubatches.  That is the only candidate left that
  explains cache-off fixing it, `-devd` fixing it (the key's `device` differs), `-t` moving it, identical inputs
  producing a moved h of wrong-expert magnitude, and both in-band switches being inert.
* **The structure is measured, and it is one entry per (layer, role):** the cache's own census reads
  `tables=72 slots=7704` for 24 host layers x 3 roles, with `takeover=7056`, `cold_reaches=8111` and one
  `ignoring a stale MoE-cache alias` refusal.  So the two contexts share the SAME table entry (the "two entries,
  the sem key keeps the first" variant is dead), and what is unpartitioned is the per-table state: one arena, one
  residency, one `taken_cpy` PROMISE.
* **The promise probe that was run is VACUOUS — do not quote it.**  `MOE_EXPERT_TAKEOVER_OFF=1` at the head of
  `moe_cache_take_over` spreads 3/3, but the census shows `takeover=6984` vs `7056`, because there are three
  take-over sites (scheduler hook, prefill take-over, fused redirect).  Disable ALL THREE before reading this arm.
* **Next probe, in order:** (a) all three take-over sites declined at once -> if stable, the promise is the carrier
  and the repair is per-context `taken_cpy` (or a per-context pass bracket); (b) if still spreading, make the table
  entry per-context (owner tag in `g_sem_to_id` + the alias guard) and re-run; (c) only then touch a kernel.

### O. ROOT CAUSE AND FIX: the two contexts share one process-wide expert cache, and the host h-rows path had nothing to order them

**The fix is `0001-mtp-ingest-sync.patch` in this directory** (sha256 `4d405fa7dee8c474...`, one file, +30 lines).
**IT LANDED IN r476 as an amendment to block `0013`** (`WORKLOG.md` 261210.024): `common/speculative.cpp` drains the
drafter once per catch-up ingest, on the host h-rows path only, with `LLAMA_MTP_INGEST_SYNC=0` as the kill switch, and
`0002` is the gate's `rows-host` arm that guards it.

**The model.**  The target and the in-model MTP drafter are two contexts on one device, and the expert cache is
**process-wide with no context identity** (`g_sem_to_id` keys `(layer, role, device)`; the census reads `tables=72`
= 24 host layers x 3 roles, i.e. ONE entry per table, shared by both contexts, with one arena, one residency
decision, one `taken_cpy` promise and one `remap_dev` per table).  The **device** h-rows path orders the contexts
against each other by that path's own events (`ev_h_nextn_written` / `ev_h_nextn_read`, used by
`get_h_nextn_rows`/`set_h_nextn_rows`).  The **host** h-rows path has no hand-over at all: the h rows arrive as a
plain D2H into a host buffer, so nothing stops the target's next ubatch from being issued while the drafter's
catch-up ingest is still in flight.  Both then churn the same cache, and a slot the ingest refills can be read by
the target's own MoE -- which returns the WRONG expert's bytes.  That is a wrong-result magnitude, not numerics:
mean per-row cosine **0.17** on the target's h for prompt ubatch 1 (ubatch 0 byte-identical), and the target's own
logits move by max|d| **3.4-5.1** while their argmax stays equal (which is why the text agrees for ~88 characters
before it diverges).

**The measurement that makes it an ORDERING fix and not a pacing workaround.**  Two control arms with the *same*
extra host time per ingest:

| arm | result |
|---|---|
| delay 3 ms **after** the ingest (drafter gets time to drain) | **4/4** `92021e56ee6e` |
| delay 3 ms **before** the ingest (drafter still in flight) | **4/4 distinct** (1169/1148/1133/1129 chars) |

Same host work, opposite outcomes: what matters is whether the drafter's work is still outstanding when the target
runs.  (Note this is also why the campaign's `-t 1` / whole-region-hash observations are unreliable -- both change
that window, and both were measured on a tree where the numbers no longer reproduce; see N.)

**Validation (all on the r474 tree plus this one patch, `~/mtp-arm.sh`, host ingest = `LLAMA_MTP_DEV_ROWS=0`):**

| arm | before | after |
|---|---|---|
| host, N=8, arena 8192 | 6 distinct in 6 | **8/8 `92021e56ee6e`** |
| `gate-moe-residency-repro.sh` on the host path | **FAIL** (4 distinct/4) | **PASS** 8/8, census digit-identical to the device arm (`h=0.9211 (213267/231528), fills=16752 evictions=9048`, acceptance `0.67340`) |
| kill switch `LLAMA_MTP_INGEST_SYNC=0`, N=4 | -- | 4/4 distinct (the switch is real) |
| device arm (the shipped default), N=4 | 6/6 `92021e56ee6e` | **4/4 `92021e56ee6e`** (untouched: the call is `!dev_rows` only) |
| `gate-moe-residency-repro.sh --quick` on the default | PASS | **PASS**, same census |
| host, **2 devices `-sm tensor`** (the delivery's main split), N=3 | **3/3 distinct** (1142/1124/1094 chars) | **3/3 `92021e56ee6e`** |
| `gate-mtp-dev-rows.sh` (both arms' text and acceptance) | n/a | **PASS** (device 4/4 rows allocated; both arms one text, same acceptance) |
| host, arena 4096, N=4 / arena 4096 + `-n 600`, N=3 / `-ncmoe 48`, N=3 / `-n 100`, N=3 | -- | all **one text** |
| cost (6 pre-fix runs vs 8 post-fix runs, same arm) | prompt 2238.5 t/s, gen 91.1 | prompt **2233.1** (-0.24 %), gen **90.8** (-0.3 %) |

**What this fix is, precisely.**  It is a barrier at the one place the delivery's own design already knew a hand-over
existed, and it is the **device path's own mechanism, coarsened**: `llama_context::get_h_nextn_rows` host-blocks on
`ev_h_nextn_written` and `set_h_nextn_rows` on `ev_h_nextn_read` (a full `synchronize()` before either event has been
recorded), from three call sites in `common/speculative.cpp` -- so both h-rows paths now hand the rows over through a
host-side wait, which is what keeps the drafter's work from overlapping the target's.  The obvious refinement (one
cross-context event instead of a device-wide drain) buys only the difference between those two waits -- the ingest is
one call per prompt ubatch, so the block costs a few ms of prompt processing, nothing per token, and the measured
difference is inside the noise (2238.5 -> 2233.1 t/s prompt, 91.1 -> 90.8 generation) -- so it is not owed.  Everything else
tried and refuted on the way is in M and N, and two of those probes were **vacuous** (the one-of-three take-over
switch, and `MOE_HOST_POOL_COLD=0` which only changes the cold *source*); a session picking this up must
non-vacuity-check a switch against the census before quoting the arm.

**The gate arm the fix needs** is `0002-gate-moe-residency-repro-rows-host.patch` (sha256 `e6da2e7eaa13a06e...`):
`gate-moe-residency-repro.sh` gains a `rows-host` arm (`LLAMA_MTP_DEV_ROWS=0`, `HOST_REPEATS` fresh processes, every
one of them on the claim text), a `--rows-host-only` shortcut, and `HOST_REPEATS` (default 4).  It exists because the
gate had **no host-rows arm at all** -- every arm ran the device default, so the path r473 replaced had no gate after
the flip, which is how this could sit undetected.  Validated both ways: on the patched build `--rows-host-only`
PASSes (4/4 `92021e56ee6e`, exit 0) and the full gate is green with all arms; with the barrier's kill switch
(`LLAMA_MTP_INGEST_SYNC=0`) the same arm FAILs (4 distinct texts, exit 1) -- the negative control.  **The two
patches land together**: `0002` makes the gate red on today's tree by design.

**Owed before this can land** (it is a delivery change to `common/speculative.cpp`, i.e. block `0013`): the
maintainer's block decision; a `DIAGNOSTIC.md` row for `LLAMA_MTP_INGEST_SYNC` (default 1, a kill switch, so
DIAGNOSTIC and not ENVIRONMENT); the `INVARIANTS` entry (261210.023); the `patches/README.md` block note; a
`gate-evidence` record keyed to the new tree; the `TODO` #318 thread (issue #318 is the Windows/HIP user whose
`LLAMA_MTP_DEV_ROWS=0` arm this repairs); and the gate's `rows-host` arm (`0002`) registered in `MANIFESTS.md` gate
65, `scripts/README.md` and `AGENTS.md`'s gate-mapping row.

### Next instruments, in order -- SUPERSEDED by K/L (the guard is the next step; this list is the fallback)

1. **The draft's upload (the surviving carrier).** With the device rows enabled (C), read the draft graph's
   `mtp_h_input` back from the device after the ingest compute and compare it with `ubatch->embd_state` per
   round. A mismatch names the carrier; then check `ggml_cuda_async_input_wait`'s ordering for the ingest graph
   (`ggml_backend_cuda_graph_compute`), the ring's `done_ev`/`flush_ev` pair and the >1 MiB bounce branch in
   `ggml_backend_cuda_buffer_set_tensor` (the prompt ingest is 16 MB, so it never takes the ring).
2. **The readback defect (C) on its own**, because it is real and must be fixed too: print per round
   `t_h_nextn->data`, its buffer base/size, `GGML_TENSOR_FLAG_OUTPUT`, `cur_copy` and the node count, and
   compare the tensor's data pointer with the region the graph actually writes (a debug fill on the norm
   output identifies the producer). Round 0 is always right, which points at the graph RE-ALLOCATION path
   (`ggml_backend_sched_alloc_graph` / `ggml_gallocr_alloc_graph`), not at the copy.
3. Only then a fix. **Do not flip a default and do not ship a host-path change until
   `scripts/gate-moe-residency-repro.sh` passes with `LLAMA_MTP_DEV_ROWS=0`** — and remember that C means a
   `BOTH_ROWS` arm is not that arm.

Probe env vars used here and **not shipped** (all reverted; the r473 tree in `~/llama-scratch` is clean):
`LLAMA_MTP_TRACE`, `LLAMA_MTP_DUMP`, `LLAMA_MTP_RB_TRACE`, `LLAMA_MTP_BOTH_ROWS`, `LLAMA_MTP_INPUT_SYNC`,
`LLAMA_RB_SYNC_LAST`.

Do not change the r473 default until the host path passes `scripts/gate-moe-residency-repro.sh` with
`LLAMA_MTP_DEV_ROWS=0`.
