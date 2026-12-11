# mtp-dev-rows-sync-overhead — the per-round host stall in the DEVICE h-rows path (PR #474, PROMOTED r477)

**Status: PROMOTED (r477), block `0013`.**  The four changes of PR #474 are in the delivery; the patch as
landed is [`0001-mtp-dev-rows-sync-overhead.patch`](0001-mtp-dev-rows-sync-overhead.patch).  This file is the
record: what was claimed, what was verified here, what was corrected, and what is still unmeasured.

- **Contributor:** `zhq445078388` (yikuaier), [PR #474](https://github.com/stew675/llama-cpp-rdna-boosts/pull/474),
  cut against `v19-8e821c729-r474`, re-cut onto the r476 tree at promotion.  Credit form `register`
  (`CONTRIBUTORS.md`; a block is a LAYER since r383, so no trailer is claimed).
- **Their platform:** Windows 11, 2x R9700 (`gfx1201`), ROCm 10.0.3688, `-sm tensor`, `-ctk/-ctv q8_0`, greedy.

## Corrections to the submission's own account (applied at promotion)

1. **"Unchanged in these 3 files since r473 / zero-offset against r474" no longer holds.**  r476 landed the
   host-ingest barrier (`mtp_ingest_sync_enabled()`, `LLAMA_MTP_INGEST_SYNC`) in the *same three files*, so the
   patch applies with offsets and the whole gate ladder was re-run on the r476 tree rather than inherited.  The
   barrier itself is untouched by this change (it is the HOST path's; these changes are the DEVICE path's).
2. **The verification the class needs is not single-process greedy hashes.**  The invariant these files carry
   since r473/r476 is *fresh-process reproducibility on a partial expert arena with a speculator armed* —
   `scripts/gate-moe-residency-repro.sh`.  Their arms (one process per prompt, 4 prompts) cannot see it, and a
   text arm cannot see it at all (~88 good characters in front of a moved near-tie).  Promoted only after that
   gate read 8/8 on the patched build, with the `rows-host` arm and the controls.
3. **`llama_set_embeddings_nextn_rows()` is now ASYNCHRONOUS, and that is why this is not a plain
   optimisation.**  The `GGML_BACKEND_BUFFER_USAGE_COMPUTE` flag sends the carried-row write through
   `ggml_cuda_async_input_set()`'s pinned ring, so the copy is *queued* and issued later.  It is still ordered
   for both consumers: the ring's flush event is waited on at the start of the graph compute that reads the
   rows (`ggml_cuda_async_input_wait()`), and `ggml_backend_cuda_buffer_get_tensor()` drains the ring before
   any D2H read.  A future change to either of those two sites must re-examine this flag.
4. *(minor, corrected in passing)* r473 did not introduce the device h-rows path; it made upstream `#31927`'s
   path (r281, opt-in) the **default**.  The Windows cost their table measures is r473's default flip, not new
   code.

## The four changes, and the code fact behind each

1. **`h_nextn_dev_alloc()`: `ggml_backend_buffer_set_usage(buf_h_nextn_dev, GGML_BACKEND_BUFFER_USAGE_COMPUTE)`.**
   `ggml_backend_cuda_buffer_set_tensor()` takes the pinned upload ring only when the usage is COMPUTE and the
   copy is <= 1 MiB (`GGML_BACKEND_ASYNC_SNAPSHOT_MAX`); otherwise it falls through to
   `cudaMemcpyAsync(..., cudaStreamPerThread)` + `cudaStreamSynchronize(cudaStreamPerThread)` — i.e. a
   host-blocking stall per row.  A 20 KiB row (n_embd 5120) qualifies.  Audited for side effects: the Meta
   backend's `policy_tensor` test is `usage != COMPUTE || op == GGML_OP_NONE` and this leaf is
   `GGML_OP_NONE`, so placement is unchanged; the COMPUTE-usage gates in `mmq`/`mmvq`/`mul_mat`/`topk_moe`
   read `src0`/weights, and this tensor is an F32 activation (the head's `src1`) and a graph output.
2. **`decode()`: a GPU-side `ggml_backend_event_wait()` on the reader's stream instead of a host
   `ggml_backend_event_synchronize()`, Metal excepted.**  `state_backend = backend_from_dev(h_nextn_dev_dev)`
   resolves through *this* context's backends, i.e. the reader's own backend for the writer's device, so the
   wait is a `cudaStreamWaitEvent` on the draft's stream behind the target's write event: the producer/consumer
   interlock survives.  Metal keeps the host sync because a command buffer that waits for a whole target batch
   can trip the Metal timeout.  (This half was already measured **neutral** on Linux in
   `archive/work/mtp-dev-rows/`, where it was part of a rewrite that lost -0.5 % overall.)
3. **The event flags are now cleared once they are consumed** (`ev_h_nextn_written_synced`, and
   `ev_h_nextn_read_recorded` cleared in `synchronize()` and `set_h_nextn_rows()`).  In the r476 tree neither
   flag was ever cleared, so `get_h_nextn_rows()` re-synchronized a completed write event and
   `set_h_nextn_rows()` re-synchronized a completed read event every round.
4. **`common/speculative.cpp`: one batched D2H for a small verify batch.**  `accept()` used to issue a second
   synchronous `get_h_nextn_rows()` in every round where `n_accepted < n_rows - 1`; for `h_rows <= 16` the rows
   are now read once in `process()` and `accept()` is a host `memcpy`.  The `verify_row0 = -1` sentinel keeps
   the large-batch device path intact (unreachable for MTP at the delivery's `n_max`, it is the safety valve).

## What was measured here (Linux, gfx1201, ROCm 10.2, r476 tree + this patch)

Text byte-identical in every arm; the t/s columns are the reason this is not a Linux win.

| arm | r476 | + #474 | notes |
|---|---|---|---|
| 4B Q8_0, 1 GPU, `draft-mtp` n4, 400 tok (5+5 runs) | 180.8 | 180.5 | +0.2 % = noise (a first pass read +0.9 %; it did not reproduce) |
| 35B-A3B Q8_0, `-ncmoe 24 -lme 8`, arena 8192, 1 GPU (3+3) | 91.4 | 91.5 | host-expert shape, the r473 pressure arm |
| 27B Q8_0, 3 dev `-sm tensor`, `draft-mtp` n4, 256 tok (3+3) | 99.6 | 99.8 | the delivery's own speculator arm |

**The win is Windows-only and is theirs, not ours:** their table reports +2.1 % to +5.5 % on a dense 27B and
+2.1 % to +6.2 % on a Qwen4-35B-A3B sidecar-MTP arm (recovering ~73-87 % of the gap to `LLAMA_MTP_DEV_ROWS=0`),
from a trace of **9 blocking WDDM synchronizations per round vs 1** — a mechanism statement the code above
supports (four of the nine are the fallback copies this patch removes).  Their arms carry their own WDDM AR
flush patch, so those numbers are not the delivery's baseline.  **No Windows box is available here; that
figure remains the submitter's measurement.**

## Verified before promotion (this box)

- `gate-moe-residency-repro.sh`: **PASS** — 8/8 one text at `MOE_EXPERT_CACHE_MIB=8192` with `draft-mtp`, the
  12288 and `--spec-type none` controls equal, `rows-host` 4/4 (the r476 barrier arm), census non-vacuous
  (`h=0.9211 fills=16752 evictions=9048`, acceptance 0.673), no GPU faults.
- `gate-mtp-dev-rows.sh`: **PASS** at 1 and 3 devices (`-sm layer`) — default is the device ingest with the
  buffer allocated, `LLAMA_MTP_DEV_ROWS=0` restores the host rows with no buffer, text and draft acceptance
  (87/119) identical.
- `gate-spec-purity.sh`: **PASS** — `plain == draft-mtp` on q8_0 and bf16 at 3-device `-sm tensor`, all ten
  four-axis points, plus the width probe (both flat and 256-cell-boundary arms, worst maxdiff 0).
- `llama-batched-bench -npl 1,4,8` (27B Q8_0, 3 dev tensor): 1448 / 1714 / 2241 t/s prefill, 39.2 / 147.6 /
  254.2 t/s generation.
- `check-shlib-symbols.sh` on the release build: 16 libraries, every symbol resolved.

## What is NOT covered (recorded, not owed as debt)

- **The multi-sequence server arm.**  The device path keeps one carry row per sequence (`n_batch + seq_id`) and
  `verify_h`/`verify_row0` are per sequence, so the patch is per-sequence by construction — but no gate covers a
  two-slot server arm, and a probe run here showed a **cold first-request** text outlier on **both** builds
  (base 1/2 sessions, patched ~4/5, 0/8 with a warm-up request), i.e. the `INVARIANTS.md` r377 class: two
  co-batched requests are not a reproducible oracle.  Do not "fix" that by adding a cross-run text comparison.
- **Windows throughput.**  The submitter's platform, the submitter's numbers.
