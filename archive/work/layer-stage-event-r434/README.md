# layer-stage-event-r434 — PROMOTED at r442 (2026-12-06); this is the submission's record, not a live WIP

> **PROMOTED (r442, 2026-12-06) as part of contributor PR #438 (`@briansp2020`)**: the two hunks are now amendments
> to the delivery's LAYER blocks, each in the block that owns the line it edits -- block **`0007`** (the fill wait:
> `sched_pipe_issue` asks the slot from the backend's `stage_buffer` hook, which first exists there) and block
> **`0012`** (the free-event record, whose current form -- the `sched_pipe_unrepoint` comment block above it -- is
> that block's).  The submission's own hunks were otherwise unchanged; the 0100 optional artifact was re-cut on the
> same tree because its refactor rewrites that block (a real two-line reconciliation, not an offset shift).
>
> **The delivery's own verification (gfx1201, 3x R9700, ROCm 10.2, r442 tree `8c3e722fa`)**, because the submission
> could not reproduce a refused fill on stock:
> 1. **The cross-device WAIT is live on stock r441, with no refusal at all.**  2 devices `-sm layer`, a host-expert
>    MoE shape (Qwen3.6-35B-A3B UD-Q4_K_M, `-ncmoe 99`, `MOE_EXPERT_CACHE_MIB=2048`), `GGML_SCHED_PIPELINE_BUFS=3`:
>    the pipeline stages 117 host-weight splits and an instrumented r441 build counts **9 fills waiting on the other
>    device's event** in one prefill.  The submission's "in the normal case it was a cross-device stream wait" is
>    therefore not a corner case -- at an odd depth it is every second fill.
> 2. **The refused-fill abort reproduces on stock r441 with ONLY the refusal injected** (a scratch `h2d_stage_buffer`
>    returning NULL on device 1; no other change): `ROCm error: invalid resource handle`, `current device: 1, in
>    function ggml_backend_cuda_event_record` -- the reporter's line, byte for byte, at the first long prompt.
> 3. **The fix, same injected arm**: `refused_fills=108 free_records=234 cross_device_record=0 cross_device_wait=0`,
>    no fault, and the greedy text equals the `GGML_SCHED_PIPELINE=0` arm.
> 4. **One text on every arm** -- pristine r441 pipeline on/off, fixed pipeline on, fixed + refused fill (pipeline
>    on and off): `206 chars sha=4c86f56df048`.
> 5. **The class is gated**: `scripts/gate-stage-keepup.sh` **section E** (2 devices `-sm layer`, depth 3) must stage
>    N > 0 host-weight splits at 3 buffers, name two devices, read one text against `GGML_SCHED_PIPELINE=0`, and
>    record no GPU fault.  A per-device refusal hook was **declined** (maintainer, 2026-12-06), so that arm stays the
>    review's injection: E pins the shape and its text, not the abort.
> 6. `INVARIANTS.md` r442, `WORKLOG.md` 261206.007, `patches/README.md` blocks `0007`/`0012`, `CONTRIBUTORS.md`.

# wip/layer-stage-event-r434: sched -- -sm layer pipeline staging records a stage buffer's free event on the consumer's backend (refused fill -> "invalid resource handle")

Thank you for the pipeline staging transport and for r431's staged-repoint restore (#423); we run both under -sm tensor every day. This is a small fix in the same code for -sm layer, found while comparing expert caches in a layer split. Nothing is urgent on our side: tensor split never takes this path, and we carry the fix in our own build in the meantime.

One patch on stock r434 (tree `8e669436875a`, the `release.json` tree; patched tree `098d9eeb920d`): `ggml/src/ggml-backend.cpp`, +9/-8. It touches no file #436 or #437 touch.

**What we saw.** 2 x R9700, `-sm layer`, MoE experts in host memory, MTP. At the first long prompt one GPU's stage fill is refused ("a 550 MiB pipeline buffer exceeds the transport region's per-slot capacity (0 MiB ...), so staging is refused for this pass") while the other GPU stages normally, and a moment later:

```
ROCm error: invalid resource handle
  current device: 1, in function ggml_backend_cuda_event_record
  hipEventRecord((hipEvent_t)event->context, cuda_ctx->stream())
```

**Why.** After a staged split's compute is enqueued, `ggml_backend_sched_compute_splits` records the buffer's FREE event as `sched_stage_ev(sched, sched->pipe_backend[b], b, false)` on the consuming split's stream. `pipe_backend[b]` is the backend of the buffer's last *successful* fill: `sched_pipe_issue` sets it only after `stage_buffer()` returns a slot. After a refused fill the split runs the serial upload, and `pipe_backend[b]` still names whichever device filled buffer `b` last. Under a layer split that can be the other GPU, so device A's event is recorded on device B's stream.

**The fix.** Each backend has its own stage-slot memory, so:
- the consumer records its *own* backend's free event for the slot it was assigned;
- a fill waits on its *own* backend's free event for that slot, i.e. on its own last reader of that memory. The old wait named the buffer's previous filler. After a refused fill on the other device that event no longer covers this device's last reader, and in the normal case it was a cross-device stream wait.

-sm tensor never pipelines (the META backend stages through `stage_input`), and one GPU has one backend, so neither changes.

**Reproducing it.** We hit it on our own builds (r431 and r434, each + our patches, which change the expert-cache layout): at the first long prompt GPU 0's transport region reports no per-slot room ("0 MiB = 1664.0 MiB region / 3 buffer(s)") while GPU 1 stages normally. On stock r434 we could not get a refused fill on only one device in the layer-split configurations we tried, so on stock the bug is latent; the code path is the stock one, unchanged by our patches.

- Our builds, Flash-Next UD-IQ4_XS, `-sm layer --n-cpu-moe 48`, MTP-3: without the fix (our r431-based build) the server aborts at the warm-up prompt (above); with it (our r434-based build, the fix folded in), the same refused fill occurs, no fault, and the reply text equals the `GGML_SCHED_PIPELINE=0` run (`bfd445cd56d5`).
- Stock r434 vs stock r434 + fix, 2 x R9700, `-sm layer` with pipeline staging on and no refused fill, one run each (`logs/stock-r434-vs-fix.log`). Identical replies, 0 faults:
  - Flash-Next GSQ IQ3_S in your pool config with `-sm layer`, MTP-3: 256-token decode `2fc2e3734825` (91.9 / 91.6 t/s);
  - Qwen3.6-35B-A3B Q4_K_M with every expert on the host and `MOE_EXPERT_CACHE_MIB=4096`: two 31.5K prefills and a 256-token decode `f51b74335adf`.

We're glad to re-run this on any build or settings you'd like, or to test a different shape of fix.

**Logs.**
- `logs/ours-layer-crash.log`: the abort without the fix (our build), with the refused fill and the per-device transport carve times.
- `logs/ours-layer-fixed.log`: the same run with the fix.
- `logs/stock-r434-vs-fix.log`: stock r434 against stock r434 + fix.
