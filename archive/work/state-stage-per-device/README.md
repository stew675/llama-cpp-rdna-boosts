# state-stage-per-device — give the host-read destination to the device that fills it (r369's guarantee, other direction)

**Status: SHIPPED at r379.**  Campaign complete 2026-11-28 (steps 0-8), squashed, code-reviewed 2026-11-29 (16
findings closed in the code, one of them a real mid-row window bug — §11 of the handover), and promoted as the
**blocks `0009` / `0012` / `0014` amendments** (the split plan and the iface member in 09, the per-device stage and
its census in 12, the `d2h:` census in 14).  Read
[`HANDOVER-REVIEW-AND-PROMOTION.md`](HANDOVER-REVIEW-AND-PROMOTION.md) first — §2/§11 for the artifact's final ids
and the review round, §6 for the promotion flow that was executed.  The artifact for both is
[`state-stage-per-device.patch`](state-stage-per-device.patch) (one patch, `git am` on the delivery tree `3a4a96b61`,
tree `bed2d4af9`; `steps/` is the dated record, not the artifact; the artifact's tree is byte-identical to the promoted chain's).  The per-device stage is the **default**, the kill
switch is `LLAMA_STATE_STAGE_PER_DEVICE=0`, and nothing is in `patches/` (no block; promotion is the maintainer's
decision).  Per step: [`logs/step0`](logs/step0-2026-11-28/SUMMARY.md) census,
[`step1`](logs/step1-2026-11-28/SUMMARY.md) plan query,
[`step2`](logs/step2-2026-11-28/SUMMARY.md) per-device stage,
[`step3`](logs/step3-2026-11-28/SUMMARY.md) tight read + splice,
[`step4`](logs/step4-2026-11-28/SUMMARY.md) restore mirror (and the MIRRORED bug),
[`step5`](logs/step5-2026-11-28/SUMMARY.md) the reach proof,
[`step6`](logs/step6-2026-11-28/SUMMARY.md) the output/layer-input **decision** (measured: no code change beyond
naming the read in the census) with its [`BASELINE.md`](logs/step6-2026-11-28/BASELINE.md), and
[`step7`](logs/step7-2026-11-28/SUMMARY.md) the default flip and [`step8`](logs/step8-2026-11-28/SUMMARY.md) the
one-walker collapse.  Remaining (all in the handover): the code review, the block/promotion decision, the doc debts,
and the switch's + the single-region path's deletion one release after the flip.  Opened
2026-11-28 on the maintainer's instruction, when contributor **PR #375** was assessed and **held** (not rejected):
its fix is measured and correct, but it patches the *copy* where the *destination* is the defect.  The submission
and its assessment are kept here (`held-pr375/`, [`PR375-ASSESSMENT.md`](PR375-ASSESSMENT.md)); if this campaign
fails, that patch is the fallback (§7).

**One sentence.**  A device→host row-block read is strided only because the destination is ONE device's pinned
buffer that every device of a `-sm tensor` split reads into; give each device its own stage — the guarantee r369
gave the H2D staging slots — and every copy becomes a tight 1-D D2H whose destination the copying device owns, which
retires the 2-D D2H, the peer grant, the owner query, the per-row fallback and the host callback at once.

## 0. Read first, and what this is NOT

* [`../tensor-split-stage-overlap/README.md`](../../../wip/tensor-split-stage-overlap/README.md) — r369's **fill-ahead /
  in-place consume** follow-up (`TODO` #388).  Same subsystem, **opposite direction**: that campaign makes the
  H2D *input* staging overlap the consumer; this one makes the D2H *state* read destination device-local.
  They do not share a fix and neither blocks the other.
* `INVARIANTS.md` **r364** (the row-block read must not be a 2-D copy on ROCm) and **r369** (the transport
  pipeline: derived region, unit = one split input, depth = a residency decision, exposure = the selector).
  r369 is the *pattern* this campaign follows; r364 is the *symptom* it explains.
* `INVARIANTS.md` **r379-wip** — the facts measured on r378 that this campaign must not re-derive.
* `../../patches/README.md` block 12 (the batched state path) and block 14 (the streamed KV, which owns
  `ggml_cuda_rows_to_host` and the region's copy helpers).

**Goal: structural correctness, i.e. a copy shape in which the r364 refusal cannot occur — not throughput.**  The
campaign's objective is to replace a pile of accumulated workarounds (a 2-D D2H that is legal only on the owner, a
per-row fallback, an owner query, a device gather, a host callback, a per-stream staging pair) with **one rule that
holds by construction: no copy is ever given a destination another device owns.**  That framework is the deliverable;
a faster save is a consequence we do not trade anything for, and we do not sell it as the reason.

**Scope, honestly stated** (what step 0's census actually supports — `logs/step0-2026-11-28/SUMMARY.md`).  The rule
changes **one shape**: a below-`LLAMA_STATE_ASYNC_MAX_MIB` state on a `-sm tensor` split, where it converts the
per-row class into one queued copy per (window, device).  On the measured save that class is **~101 of 226.5 MiB but
~99 % of the wall time** (308.9 of a 312.3 ms enqueue).  It does **not** change: a state above the cap (the batched
path is not used and the synchronous path already takes the fast device-gather arm — 567 MiB in 85 ms), the windowed
KV (`KV_WINDOW=4096` already reads 0.55x of its own synchronous arm), `-sm layer`, or one GPU.  And the two classes it
retires are not the same size, and **this campaign is not an abort fix** (corrected 2026-11-28, after checking the
tree): r364 already removed every 2-D D2H from the CUDA backend — all three remaining `cudaMemcpy2DAsync` calls are
`HostToDevice` — so the refusal cannot fire today and no abort is live.  What the campaign removes is (a) the **cost**
r364's policy paid (one queued copy per row, 312 -> 1.8 ms) and (b) for the destinations **it** allocates, the *shape*
that made a 2-D D2H tempting at all.  The output and layer-input destinations are still simple device 0's pinned
allocation read from every device (§5 step 6); that is a *uniformity* target with almost no cost attached (their reads
are one 1-D copy per device per step at `n_outputs == 1`), not a defect being fixed.

Whether the framework really removes the class is a claim about the code that only the code can settle: step 5's
census is the proof instrument (`tight > 0`, `per-row == 0` on these destinations, text byte-identical), and until it
reads that, the benefit is a **hypothesis with a proven diagnosis behind it** — the diagnosis (per-row loop, 207 408
queued copies, the destination pitch) is measured; the cure is measured at steps 2-3.  A rate arm is never the oracle;
text identity and the gate that owns the state path are (§6).

## 1. The problem, as measured on r378 (2026-11-28)

Flash-Next GSQ-RCO IQ3_XXS, the x8 pair (`HIP_VISIBLE_DEVICES=0,2`), `-sm tensor -c 65536 --cache-ram 8192`, four
slots, unified KV, one request per arm, `LLAMA_STATE_TIMING=1`.  "short" = a 4 290-token prompt, "long" = 17 189.

| arm | short saves (226.5 MiB) | short "A again" wall | long saves (566 MiB) |
|---|---|---|---|
| r378 base | **428.7 / 505.1 / 375.8 ms** | 1 092.9 ms | 84.6 / 88.3 / 77.4 ms |
| PR #375 `0001` | 82.0 / 96.8 / 39.3 ms | 688.2 ms | 84.0 / 93.6 / 77.2 ms |
| PR #375 `0001`+`0002` | 86.6 / 98.2 / 32.8 ms | 687.3 ms | **156.2 / 98.7 / 99.4 ms** |
| `0001`, gather only (`ROWS_OWNER_2D=0`) | 89.8 / 101.0 / 34.6 ms | — | — |
| `0001`, kill switch (`ROWS_ASYNC_GATHER=0`) | 431.8 / 493.9 / 374.4 ms | 1 079.5 ms | — |

The interesting column is the *inside* of one save, because it names the mechanism:

| read in the same save | pieces | enqueue | copy+wait |
|---|---|---|---|
| the recurrent/GDN state (mirrored, **tight** destination) | 73 / 112.6 MiB | **0.4 ms** | 23.2 ms (4.7 GiB/s) |
| the column-split KV (**strided** into device 0's stage) | 109 / 226.5 MiB | **313.2 ms** | 71.4 ms (3.1 GiB/s) |

Same function, same stream, same run.  The tight read is one 1-D `cudaMemcpyAsync` per piece; the strided one
falls to the per-row loop (`ggml-cuda.cu:3956`) — one queued 1-D copy per token row per (tensor, device) piece, of
the order of 10^5 submissions for this size (4 290 rows against ~109 pieces), i.e. ~0.7 µs of pure submission cost
each.  **The enqueue cost, not the link, is the wall time**, and the stride exists only because each device's
slice of a row must land at `nb[1]` inside device 0's buffer.

**Corrected by step 0's census (2026-11-28, §5 step 0, `logs/step0-2026-11-28/SUMMARY.md`).**  Three numbers in
the paragraph above are aggregate and two of them are attributed to the wrong function:

* the mirrored recurrent state never enters the row-block path at all — the Meta backend's MIRRORED branch reads a
  whole tensor through `get_tensor_async` (one queued 1-D copy per piece, `ggml_backend_cuda_get_tensor_async`),
  **not** `ggml-cuda.cu:3926`'s tight branch; that branch is currently reached by **nothing** on these shapes;
* the strided read is **48 reads = 24 windows × 2 devices** of `512 B × 4 321 rows` at a `512/1024` pitch per save,
  i.e. **207 408 queued 1-D copies** (≈1.49 µs of wall each), and they span **308.9 of the 312.3 ms** enqueue;
* the other **85 windows (125.2 MiB)** of the same flush are already one queued 1-D copy each (the inertness
  control), and above the cap the synchronous path takes the **staged** (device-gather) arm — which is why a
  567 MiB state reads in 85 ms.

## 2. Why the destination is the defect, not the copy

Three layers were each "fixed" in turn, and each fix is a different way of paying for the same interleave:

1. **r362** — issue one 2-D D2H.  Legal only from the buffer's *owner*: on another device the driver refuses the
   peer grant (r364's measured `invalid argument`, the abort behind issue #124/#313).
2. **r364** — never 2-D: one 1-D copy per row (the delivery's current async form), correct everywhere and 25x
   slower on a column split because of the submission cost above.
3. **PR #375** — 2-D on the owner (gated by `hipPointerGetAttributes`, refused → fall back), and *gather on the
   device* elsewhere: a 2-D D2D into a per-(device, stream) staging pair, a chunked 1-D D2H into the device's own
   pinned bounce, then a host scatter **from a `cudaLaunchHostFunc` callback** so nothing synchronizes.  Measured:
   a real 4-6x win on r378 (§1), and 0002's rounds a *regression* here.

All three keep the destination as it is: `llama_context::state_stage()` and `output_host_buft()` both allocate from
**simple device 0's** pinned buffer type (`llama-context.cpp:5801`, `:4282`; the per-device types exist —
`ggml-cuda.cu:6128`, `ggml_backend_cuda_device_get_host_buffer_type` — but the context never asks for them), so
every device of the split reads into one device's allocation.  That is the whole reason the copy is strided, that
is the whole reason it can be a 2-D D2H, and that is what makes a grant necessary.  The delivery has been paying
the interleave inside the copy; the campaign moves it to a place where it is free.

**And it is not Python-level cleverness**: r369 solved exactly this shape for fills (per-device slots in a derived
region, the unit and depth owned by the layer that knows them, 0 = gather).  A refused destination does not occur
there any more because no copy is ever given a destination another device owns.

## 3. The design

**3.1 The destination.**  `state_stage()` becomes a *set* of pinned regions, one per simple device of the split
(`ggml_backend_dev_host_buffer_type(ggml_backend_meta_dev_simple_dev(output_dev, j))`), each grown once and kept,
**packed**: device *j*'s slice of each window sits contiguously in region *j*.  `LLAMA_STATE_ASYNC_MAX_MIB` keeps its
meaning as the cap on the **total** (`sum_j` of a window's shares), so each region is ≤ that cap and the pinned
footprint is unchanged in the limit (sum of shares = the state), not `N × state`.

**3.2 The read.**  Each device reads its own slice, tight: `stride_tensor == stride_data == size` → the branch that
already exists at `ggml-cuda.cu:3926`, one `cudaMemcpyAsync` per window per device, queued, never synchronizing.
No 2-D D2H anywhere, so:

* no peer grant, so **the r364 refusal class cannot occur by construction** (not "is caught and retried");
* no `hipPointerGetAttributes`, no owner arm, no per-device "turn this off" latch;
* no `cudaLaunchHostFunc`, no per-stream staging pair (the source of PR #375's only novel API assumption), no
  16 MiB VRAM + 16 MiB pinned per (device, stream);
* the ASYNC form finally needs no host work at all in the queue path — it queues every piece and lets the caller's
  one backend synchronize do its job (which is what `llama_io_write_host::flush_async`, `llama-context.cpp:5083`,
  was built for).

**3.3 The splice.**  After the caller's existing synchronize, the per-device packed slices are interleaved into the
caller's buffer by **host** work: the same `llama_state_copy_pieces` machinery and the same `LLAMA_STATE_COPY_THREADS`
streaming copy that already performs this copy today (stage → caller), only sourced from N packed regions instead of
one interleaved one.

**The host copy count is NOT unchanged** (corrected at step 0): today the stage is *already interleaved exactly like
the caller's blob*, so the paste is **one contiguous memcpy per window** — that is the run the `copy+wait` field
times.  With a packed per-device stage the same splice becomes **n_rows × n_devs pieces** per axis-0 window (8 580
pieces of ≈27 KiB for the Flash-Next KV window), because the stride has moved to the source side of a memcpy.  It is
still ≈30 ms of host bandwidth (the same bytes either way), and PR #375's device scatter pays exactly the same
interleave — but the gate must therefore watch `copy+wait`, not only `enqueue`, and the census's `host-copy` field is
where the change has to show up.

**3.4 The plan (the only genuinely new surface).**  The frontend cannot compute the splice: the split geometry is
the Meta backend's (`ggml-backend-meta.cpp:2858`'s axis-0 branch already computes exactly `nbytes` per device and
`simple_offsets[j] + row_start*simple_tensor->nb[1]`).  So the Meta backend exposes its plan:

```
// one call per window; out_pieces[j] = { dst_off, dst_size, src_off } for device j (0 size = not on that device)
bool get_tensor_split_plan(tensor, offset, size, std::vector<split_piece> & out_pieces);
```

Appended to the iface per the append rule, with a default ("the whole window on device 0") so every non-meta backend
keeps today's single-piece behaviour.  `llama_io_write_host` then builds the pack offsets from it, exactly as it
already builds `pcs` from `winfos`.

**3.5 The mirror.**  The restore direction gets the same shape: each device's packed slice is one tight 1-D H2D
(`swap_blocks`-free, no `set_tensor_split` interleave).  It removes that side's 2-D form too; it is a smaller win
(the current 2-D H2D is not pathological) and it is included because leaving one direction asymmetric is how the
next reader gets the rule wrong.

**3.6 What it retires.**  For these destinations, `ggml_cuda_rows_to_host`'s staged (sync) and gather (async) arms
both become unreachable, and PR #375's 116 lines are not needed at all.  The staged arm is still reached by a
pageable caller (`ggml_backend_tensor_get_2d` into a pageable buffer), so it is kept; the async row loop stays as the
fallback for a non-tight destination.  **Do not delete a form until the census says nothing reaches it** (a
`state stage: pieces=<n> tight=<n>` line, §6).

**3.7 The same shape has two more consumers, and they are in scope.**  `state_stage()` is not the only buffer
allocated from simple device 0's pinned type: `output_host_buft()` is, and so is `buf_layer_inp` — which is why the
split `result_output` read is the copy that actually aborted in r364 (`2-D read of 'result_output' failed (invalid
argument)`, 5 rows, device 1, issue #124/#313).  Both get the same treatment from the same plan query, and each is
the *same* change with a different consumer:

* the **output** read ends in llama.cpp's contiguous logits/embeddings array, so its splice is per (row, device) —
  tiny pieces.  **Corrected 2026-11-28**: it does not "abort today" (r364 removed every 2-D D2H; the logits read is one
  1-D copy per device per step at `n_outputs == 1`, and no `d2h:` line in any full server run comes from this path).
  What step 6 buys is that this destination is no longer a foreign-owned allocation — uniformity, not a fix;
* `buf_layer_inp` (the layer-input buffer, `llama-context.cpp:4258`) is one allocation per context and is read the
  same way.

**Amended by step 6's measurement (2026-11-28) — neither gets the treatment, and the reason is a number.**  A
per-device destination for these reads is only worth its splice when the row is *small*: the per-row form's cost is
≈1.5 µs of submission per row, while these rows are the vocab split (496 640 B, i.e. ~50 µs of copy each), and the
splice that replaces the interleave is a host memcpy of the same bytes.  Measured on the reachable arms: 12 µs saved
against 52 µs added per 4-row verify step, with the current pinned foreign-owned destination itself 5.5 % *faster*
than a pageable one.  So this paragraph's "both get the same treatment" is what the campaign proposed and what the
step-6 arms refuted; see §5 step 6 and `logs/step6-2026-11-28/`.

So "the `result_output` abort goes away for free" means *free in design* — the guarantee is the same and the plan is
already computed — but it is a **named step in section 5**, not a side effect: a per-device destination for the
output buffer is owed its own arm (`-sm tensor`, several rows, `LLAMA_OUTPUT_PINNED` as the A/B) before it is claimed.

## 4. What must not break (the invariants this campaign is judged against)

| fact | why it binds here |
|---|---|
| r364: a row-block D2H is never 2-D on ROCm | this campaign makes it *structurally* impossible, and must not re-introduce a 2-D arm for the "few rows" case |
| r96: the stage is grow-only, one allocation per context, ≤ `LLAMA_STATE_ASYNC_MAX_MIB` | becomes N grow-only regions; the cap must stay a **total** cap or pinned memory doubles per device |
| r151/r152: one event per (backend, group), recorded *after* the group's copies, synchronized before its copy-out; a worker must never cross a group boundary | per-device pieces multiply the pieces in a group: the event count per (backend, group) is unchanged, but the *piece* list grows and the group split must still be size-balanced (`llama_state_pipe_groups`) |
| the state buffer layout is the CALLER's (a state blob is portable, and `--slot-save-path` writes it to a file) | the splice must produce byte-identical bytes to today, or a restored state moves the text |
| `-sm layer`, `-nkvo` and a single device must be untouched | outside a meta split there is one device, one region, one piece: the code must take today's path exactly |
| the region-backed KV's 2-D directions are 1-D only (issue #313, r204) | its read helper (`ggml-cuda.cu:3964`) already syncs and stages; a per-device destination must not reach it as a 2-D |

## 5. The plan, in order (each step gated before the next)

0. **Census first, no behaviour change — DONE (2026-11-28, r378).**  `steps/0000-census.patch`; the arms, the
   numbers and what each line proves are in [`logs/step0-2026-11-28/SUMMARY.md`](logs/step0-2026-11-28/SUMMARY.md).
   What was built differs from the plan in three places, and the differences are findings rather than taste:
   * the frontier line is `state stage: dest <buft> on <dev>, <MiB> (requested), grow-only` (on (re)allocation), not
     a per-flush one: every device's pinned type is named `ROCm_Host`, so the **device** is the load-bearing field,
     and at step 2 the same line names N regions (which is how the new path proves it ran);
   * the per-flush line carries `windows, MiB, groups, host-copy pieces, row-aligned a/n` — `host-copy` is the field
     §3.3's cost must move (see the correction there), and `row-aligned` is the vacuity guard;
   * the backend line is `d2h: dev <d> arm=<tight|staged|per-row> <size> B x <rows> rows, pitches a/b, span MiB,
     sync=<0|1>`, and a MIRRORED window never appears in it (it reads through `get_tensor_async`).  A whole-tensor
     census line was added to `get_tensor_async` and then **removed**: that function serves non-state reads too
     (577-653 lines per flush interval), so it was noise rather than proof.  The flush's arithmetic is stated the
     other way round: the `d2h` spans add up to its MiB **minus the windows that never enter the row-block path**,
     and that remainder is the inertness population.
1. **The plan query — DONE (2026-11-28).**  `steps/0001-split-plan.patch`;
   `logs/step1-2026-11-28/SUMMARY.md`.  `ggml_backend_buffer_get_tensor_split_plan()` (appended to
   `ggml_backend_buffer_i`, NULL = "one whole-window copy", so it is append-only), one
   `ggml_backend_split_piece` per **row-block copy** — not per device: a multi-segment window needs several runs per
   device (§3.4 was sized one piece per device and would have truncated them).  The oracle is bytes, not arithmetic:
   `tests/test-backend-meta-plan.cpp` builds CPU-only meta devices, fills each **device's slice** with a
   device-dependent pattern, and requires the plan to (a) tile the window exactly once, (b) keep every source run
   inside the slice of the device it names, and (c) reproduce the buffer's own read of the same window — 24/24 cases
   over 2/3 devices × column/row/deep splits, segments+repeats, `Q8_0`, sub-windows and MIRRORED.  **Additive**: no
   copy path changes, proved on the gate (identical census, `440 staged` / `440 per-row`, text `b4ce96073d2d` × 5,
   identical to step 0's).
   **The finding that shapes step 3**: a multi-segment window **cannot** be made tight by packing the destination —
   the device's own row pitch spans its segments (`simple_tensor->nb[1] != size`), so those pieces stay per-row
   whatever the destination is.  Single-segment axis-0/axis-2 windows become tight (all pieces), axis-1 row splits
   already are, and MIRRORED stays one 1-D copy on device 0.  So step 5's criterion is per class, not "every read".
2. **The per-device stage — DONE (2026-11-28).**  `steps/0002-per-device-stage.patch`;
   `logs/step2-2026-11-28/SUMMARY.md`.  One grow-only pinned region per simple device, sized from the plan
   (`needs[j] = Σ n_rows × size` over the pieces that device owns), behind `LLAMA_STATE_STAGE_PER_DEVICE=1` (default
   off), with the single region untouched **and still the copy target** — this step allocates and sizes the set so
   that its cost is measured on its own, and step 3 points the copies at it.  `Σ needs` equals the flush exactly
   (56.5+56.1 = 112.6 MiB; 119.8+106.7 = 226.5) so the cap stays a **total**; a plan that does not add up declines
   (warning + single region) rather than over-pinning.  Gate PASS with the switch on *and* off, text
   `b4ce96073d2d` × 5 in all ten runs (= steps 0/1), the gate's census unchanged (`440 staged` / `440 per-row`), and
   on 1 GPU (`NGPU=1`) **zero** per-device lines — the path declines on a non-meta output device by construction.
   The `pieces/window` histogram closes the loop with step 0: the KV flush's `2x24` windows are exactly the
   `48 reads = 24 windows × 2 devices` per-row class, the `1x13` are already whole-window copies, and the `6x36` /
   `10x36` are the multi-segment windows step 1 measured as un-tightenable (one row per piece, so one copy each).
   **Cost of splitting the step**: while the switch is on, both the set (240 MiB) and the single region (240 MiB) are
   pinned, because the copies still need the latter — step 3 drops it.
3. **The tight read (§3.2) + the host splice (§3.3) — DONE (2026-11-28).**
   `steps/0003-tight-read-splice.patch`; `logs/step3-2026-11-28/SUMMARY.md`.  `flush_async_dev()` on the save side:
   one row-block copy per plan piece **onto the device that owns its destination** (`dst_pitch = size`), then the
   splice through the existing `llama_state_copy_pieces`/`COPY_THREADS` machinery.  The census reaches the campaign's
   target in one step: **144 × `arm=tight` (`pitches 512/512`), 0 `per-row`, 0 `staged`** on every batched arm, the KV
   flush's enqueue **312.29 → 1.77 ms**, its `copy+wait` **71.4 → 23.3 ms**, `prompt cache save took` **428.3 →
   76.0 ms**, "A again" **1 094 → 716 ms**, and the restored text **byte-identical to the synchronous arm on every arm,
   both gate modes** (`5/5` cycles × 5 arms × 2 modes).  `gate-state-pipe` reads **18.68 ms = 0.45x** sync and
   `KV_WINDOW=4096` **0.47x** — the `0001` fallback's own reference (18.8 ms / 0.45x), reached **before** the restore
   side is converted.
   **The one risk this step measured away**: the splice is **207 997** host copies for that flush (one per piece per
   row) and `copy+wait` *fell*, so the interleave costs nothing measurable — the old figure was dominated by waiting on
   the per-row DMA pipeline.
   **The one place it does not win**: on **3 devices** the synchronous save (59.8-62.4 ms, the `staged` arm) is faster
   than the converted batched save (83.4 ms), which pays the host interleave — so "3+ devices may prefer the staged
   arm" is the rule a later step would need, not "the per-device stage is always faster".
4. **The restore mirror — DONE (2026-11-28).**  `steps/0004-restore-mirror.patch`;
   `logs/step4-2026-11-28/SUMMARY.md`.  The inverse splice (blob → the device's packed region) then one 1-D H2D per
   piece (2-D only for a multi-row piece whose device rows are strided), so **`state_stage()` is never called on a
   switch-on run** and the single region is a fallback only — a Flash-Next run logs **zero** `dest …` lines, which is
   what removes the ~2x pinned footprint steps 2-3 carried.  `gate-state-pipe` **0.38x** (was 0.45x), `KV_WINDOW`
   **0.43x**, "A again" **673.5 ms** (step 0: 1 094), 3-device "A again" **629.1 ms**, all text byte-identical to its
   synchronous control.
   **§3.5's "same list with the roles swapped" was WRONG and is corrected here.**  A `MIRRORED` window is read from
   ONE device but its write must reach **every** device: writing only the plan's `device` left every other copy
   holding the previous state and **tore the restored text** (`A again` `2b51628e2fb1` vs `05b1745d26b4`) — on an arm
   the gate cannot see, because its 35B shape has no mirrored windows.  The plan therefore carries a **`mirrored`**
   flag (set by the walker's `MIRRORED` branch), the restore fans such a piece out to all devices, and
   `tests/test-backend-meta-plan.cpp` now asserts the flag is set *exactly* for a MIRRORED window.  The bug was
   localised by a temporary read-back self-check (`LLAMA_STATE_DEV_CHECK`, off by default; owed removal **or** a
   `DIAGNOSTIC.md` row at promotion).
5. **The census proves the reach — DONE (2026-11-28).**  `steps/0005-reach-proof.patch`;
   `logs/step5-2026-11-28/SUMMARY.md`.  The census now names the **three copy classes** on both directions — `tight`
   (one queued copy), `one-row` (one queued copy via the `n_copies <= 1` fallback), `strided` (one copy per row, the
   class the split makes un-tightenable) — and carries two guards: a **VACUOUS arm** warning when a switch-on flush has
   no tight and no one-row piece, and `per-row copies expected N` so a regression is a number in the line.
   **The proof is that the frontend's class counts and the backend's arm counts are the same numbers**: Flash-Next's
   KV flush `tight 48` → **144 = 48 × 3** `arm=tight` reads over the run (`pitches 512/512`); the gate shape's
   `tight 40` → **440 = 40 × 11**; 3 devices `tight 48` → 144.  `arm=per-row`: **0** on every run.  `strided`: **0** on
   every validated shape, i.e. the unfixable class never appears.  A third guard ("dst_pitch broken") was written and
   **removed** — the region's pitch is `size` by construction and `dst_pitch` is the caller's — and it fired on its
   first run, which is how the mistake was caught.
   **It also closed step 0's open geometry question**: on 3 devices the window classes are the *same*
   (`1x13, 2x24, 9x36, 15x36` vs `1x13, 2x24, 6x36, 10x36`), only the multi-segment ones scale — so those 24 KV
   windows are read by exactly **2 devices even under a 3-GPU split**, which is why the old destination pitch stayed
   2-way and `tight` is 48 on both geometries.
   The r378 baseline this is judged against (step 0): 48 `arm=per-row` reads / 207 408 queued copies / 308.9 of the
   312.3 ms enqueue on Flash-Next; 440 `arm=per-row` on the gate shape; the same 207 408 copies over three streams →
   198 ms with 3 devices.
6. **The output and layer-input buffers** (§3.7) on the same plan: the split `result_output` read and
   `buf_layer_inp` become per-device tight reads, with `LLAMA_OUTPUT_PINNED=0` as the A/B and a multi-row
   `-sm tensor` arm.  **Scope, measured before it starts (2026-11-28)**: this is a *uniformity* step, not a fix —
   r364 already guarantees no 2-D D2H, the logits read is one 1-D copy per device per step, and the multi-row
   population is `layer_inp` extraction (opt-in) plus batch embeddings.  So the constraint is **do not regress the
   per-token path**: a per-device set for the logits costs one host splice per step, which at `n_outputs == 1` is
   strictly *worse* than the single 1-D copy there is today, and must be measured (decode t/s) before it is shipped.
   **DONE 2026-11-28 — and the answer is the handover's outcome (c): no copy-path change (confirmed by the
   maintainer the same day).**
   [`logs/step6-2026-11-28/SUMMARY.md`](logs/step6-2026-11-28/SUMMARY.md) + [`BASELINE.md`](logs/step6-2026-11-28/BASELINE.md).
   What was measured (and it corrects two things in this campaign's own text): the population **is** reachable —
   `result_output` at a **4-row verify batch is `arm=per-row` on every speculator step** (the shape issue #313's
   abort recorded), 512 rows with `llama-bench -p 512 -n 0 -embd 1`, and the layer-input host path reads as one
   contiguous copy (not per-row) on this shape.  But a conversion saves ≈1.5 µs of submission per row and adds a host
   splice of the same bytes: **12 µs saved against 52 µs added** per verify step (host memcpy measured at
   80.3 GB/s), i.e. a loss — while the existing pinned foreign-owned destination is itself **5.5 % faster** than the
   pageable alternative (`LLAMA_OUTPUT_PINNED=0`, 3 interleaved reps).  So the output and layer-input destinations
   keep one pinned allocation, every read into them stays 1-D (r364's rule, enforced where the copy is issued), and
   the step ships the one thing that *was* missing: the census now **names the tensor** (`d2h: dev 0 'result_output'
   arm=per-row …`), because the verify-batch logits read and a batch-embeddings read are the same size and row shape
   and only the name tells them apart.  What would reopen it: an output read that is row-blocked with ≲1 KiB rows.
7. **Flip the default, delete the switch**, and only then decide whether `ggml_cuda_rows_to_host`'s staged/gather
   arms still have a caller.  **The flip is DONE (2026-11-28, `steps/0007-default-on.patch`;**
   [`logs/step7-2026-11-28/SUMMARY.md`](logs/step7-2026-11-28/SUMMARY.md)**)**: `LLAMA_STATE_STAGE_PER_DEVICE` now
   defaults ON and `=0` is the kill switch — verified default-on (144 `arm=tight`, 0 per-row, text identical to the
   synchronous arm), kill-switch (the r378 arm reproduced: 144 per-row, 312.75 ms enqueue, "A again" 1 083 ms),
   3 devices, and 1 GPU (the path declines, zero per-device lines).  Still owed: the switch's **deletion** and the
   single-region path's removal after one release; and (7.3) **neither** `rows_to_host` arm may be deleted, because
   the kill-switch census reaches `per-row` (144 / 1 760 reads) and the gate's synchronous arms reach `staged`
   (440).  **The one-walker refactor (7.2) is DONE 2026-11-28** — `steps/0008-one-walker.patch`,
   [`logs/step8-2026-11-28/SUMMARY.md`](logs/step8-2026-11-28/SUMMARY.md): `ggml_backend_meta_buffer_set_tensor` and
   `ggml_backend_meta_get_tensor_impl` now consume `ggml_backend_meta_split_plan` through one helper, so the geometry
   is interpreted once and the direction is stated once (`mirrored`); ~341 lines of duplicated walk became ~120.  The
   oracle gained a WRITE direction per case and holds the plan to both implementations (24/24, 2 and 3 devices), and
   it immediately caught a latent asymmetry the delivery still ships: **a windowed write to a row-split 2-D tensor
   was impossible** (the setter's chunk unit there is the whole tensor) — the getter had the special case, the setter
   never did, and nothing in the delivery writes such a window today.  `SPLIT_AXIS_PARTIAL` (a scaled broadcast, not a
   geometry) and the fused tail zero-fill (policy that writes bytes the caller did not ask for) stay named and
   separate.  Gates on the step-8 build: state-pipe 0.36x / 0.43x windowed, `gate-meta-seg-drain`,
   `gate-ckpt-reuse`, `gate-spec-reuse-window`, prefill-logits KLD **0.000000**, every state arm's text unchanged.

## 6. The gate ladder (what promotion owes)

Owning gate: **`scripts/gate-state-pipe.sh` (MANIFESTS gate 10)**, which is also the campaign's *performance* oracle
for this class — it compares the batched save+load against the synchronous arm inside one run, which is how the
r286 cliff was caught.  On r378 base it reads **pipe 64.7 ms vs sync 42.2 ms (1.53x)** (re-measured at step 0:
1.52x / 1.57x, `KV_WINDOW=4096` **0.55x** — where r378 is already *faster* than its own synchronous arm); with PR
#375's 0001 it reads **18.8 ms (0.45x)**, and with `KV_WINDOW=4096` **23.4 ms (0.54x)**.

**The acceptance criterion, as decided by the maintainer on 2026-11-28: correctness first — performance is a
side-effect if it happens.**  The 0001 parity figure stays the **target**, and the maintainer expects better (an
earlier session's measurement suggested it); but a step is **not** failed for landing short of 0001 as long as the
campaign's own claims hold: no 2-D D2H by construction, the census proves the reach (§5 step 5), and every arm's
restored text is byte-identical to the synchronous arm cycle by cycle.  What is *not* acceptable is a performance
win bought with a torn state, or a slower arm reported as a pass because its text matched.  The ladder:

* `scripts/gate-state-pipe.sh` — all four arms, **with and without `KV_WINDOW`** (the windowed region's state copies
  are issue #313's, and the gate doc requires both);
* `scripts/gate-ckpt-reuse.sh` — the context checkpoint path reads the same stage;
* `scripts/gate-spec-ckpt-device.sh` if a draft context is involved;
* `tests/test-llama-context` — the 15 state cases, 1 GPU and 2 GPU `-sm tensor`, PASS/FAIL set identical to r378
  (on this box that set is `rf` + `rollback` OOM — compare the sets, not the count alone);
* `scripts/gate-meta-seg-drain.sh` — the Meta backend's other copy direction, which shares the simple-backend
  plumbing this changes;
* `scripts/gate-prefill-logits.sh` (release gate, unchanged text expected) and same-seed greedy coherence on the
  usual four arms;
* `scripts/check-gpu-faults.sh` on every arm's log, and `test-backend-ops` is *not* an oracle here (no kernel);
* the standing set: `validate-set.sh`, `check-rung-file-sets.py` (blocks 12 + the Meta backend are both touched),
  `check-shlib-symbols.sh` (an appended iface member is exactly gate 40's class), `check-windows-*`,
  `check-gen-docs.sh` (only if an option moves — an env switch does not).

**A 3-device arm is owed** (0,1,2): the x8 pair hides a per-device asymmetry, and the delivery validates gfx1201 at
both ranks.  `-sm layer` and 1 GPU are the inertness arms.

## 7. The fallback (maintainer's decision, 2026-11-28)

**Stale as a plan, kept as the record:** the campaign shipped, so this fallback is no longer needed — the measured
comparison against what shipped, and the reply to the contributor (whose report is why the campaign exists), are in
[`PR375-REPLY-DRAFT.md`](PR375-REPLY-DRAFT.md).

If this campaign fails or is abandoned, the fallback is **`held-pr375/0001`** — PR #375's first patch — as a
**block-14 amendment**, with two integration changes:

1. **the owner-2D arm is deleted** (`GGML_CUDA_ROWS_OWNER_2D` does not ship): gather-only keeps the r364 invariant
   literally true (no 2-D D2H anywhere), and the measured cost on this box is **nil** — 34.6-101.0 ms against
   39.3-96.8 ms, inside noise (§1);
2. **the scatter's error path declines instead of aborting**: a failed `cudaLaunchHostFunc`/`cudaMemcpyAsync` marks
   the staging pair abandoned and falls through to the per-row copies for the rest of the block (nothing has reached
   the caller's buffer at that point, so it is exact).  `check()` here would turn a state save into an abort, which
   is the class r364 exists to remove.

**`held-pr375/0002` (the state-copy rounds) does not ship in any form**: it re-opens the banded-copy half that was
*declined* at r173 (`archive/work/prompt-cache-save-bands/ASSESSMENT.md`) and it measures **slower** here
(84.6/88.3/77.4 → 156.2/98.7/99.4 ms on a 566 MiB state; the plan only cuts a window above the cap on a flat
tensor, so what it really adds is "pack the windows into rounds", i.e. the batched path's extra pinned-stage copy
on top of an already-fast synchronous path).  Its motivating pathology ("a 2 GB agent save takes 17-20 s") is the
per-row async read, which `0001` removes on its own — in that build the rounds are what *put* the large states on
the batched path in the first place.

## 8. How to run it

The probe harness used for §1 is in [`probe/`](probe/README.md) (`run-arm.sh` = the Flash-Next A/B/A/B, `save-probe.sh`
= one save at a chosen size, `run-arm2.sh` = the gate-shaped 35B-A3B server).  One arm:

```sh
# r378 base bin first (scratch-tree.sh keep), then the arm
./scripts/scratch-tree.sh keep r378base
./scripts/scratch-tree.sh arm /path/to/patch            # applies on release.json's tree, rebuilds
bash probe/run-arm.sh short "$HOME/llama-scratch/build-rocm/bin" 15500 LLAMA_STATE_TIMING=1
bash probe/run-arm.sh base-short "$HOME/llama-scratch/build-rocm/bin-r378base" 15500 LLAMA_STATE_TIMING=1
```

`nch` is characters of `$SRC` (see [`probe/README.md`](probe/README.md) for generating it: 6 concatenated `src/*.cpp`):
15 500 ≈ 4 290 tokens, 60 000 ≈ 17 189, 140 000 ≈ 41 678.  Read `prompt cache save took` (the pure copy) and `state get:` (the enqueue/copy split); do not
compare `wall` across processes.  The extracted arms of 2026-11-28 are in
[`logs/arms-2026-11-28.txt`](logs/arms-2026-11-28.txt).

**The campaign's own code is [`state-stage-per-device.patch`](state-stage-per-device.patch)** — the whole campaign as
ONE patch, `git am`-ed onto the delivery tree (`3a4a96b61` -> tree `bed2d4af9`), which is what a reviewer reads and what
a promotion cuts blocks from.  The **record** is [`steps/`](steps/)**, one patch per completed step, each a **delta on the
previous step**, applied **in order** to `release.json`'s tree (`git apply steps/0000-*.patch steps/0001-*.patch ...`,
or `scripts/scratch-tree.sh arm` per step).  The series is a record and the work is squashed at the end.
`0000-census.patch` = step 0, `0001-split-plan.patch` = step 1; each step's arms are in `logs/stepN-YYYY-MM-DD/`
with their `SUMMARY.md`.  Verify the series still applies in order after any edit to it (`git apply --reverse` the
last patch, revert the rest, re-apply — that is how step 1 was checked).

Two run-recipe facts learned at step 0:

* **`LLAMA_STATE_TIMING=1` must be exported for the GATE too**, not just the probe arms, or its logs carry no
  census at all (`scripts/gate-state-pipe.sh` does not set it and cannot be told to per arm).  Exporting it is safe:
  the gate's oracles are the API-reply hashes, not the log.
* the probe scripts take **`DEVS=0,1,2`** for the 3-device arm (default `0,2`, the x8 pair); the greedy text is a
  per-device-count reference, so a 3-device arm is for geometry, never for a hash comparison.
* **`DIAGNOSTIC.md`'s `LLAMA_STATE_TIMING` row is deliberately NOT updated yet**: the census lines it would list are
  campaign code in `wip/`, not in `patches/`, and a delivery doc must not describe behaviour the delivery does not
  ship.  The row update (per-flush `state stage:`, the `dest ... on <device>` line, and the `d2h: arm=` line) is owed
  at promotion, in the same change that folds the census into block 12/14.
* the probe's `--- faults: N` line is a crude grep and reads **2 on a clean run** (it matches
  `common_fit_params`' "clean refusal rather than an allocator abort" WARN).  `scripts/check-gpu-faults.sh` is the
  authority.

## 9. Numbers of record (do not re-derive)

2026-11-28, gfx1201, ROCm 10.2, x8 pair, Flash-Next GSQ-RCO IQ3_XXS, `-sm tensor -c 65536`:

* r378's column-split state read enqueues at **0.6-0.7 µs per row copy** (313 ms / 226.5 MiB in 109 pieces);
  the *same* save's mirrored state read enqueues **0.4 ms for 112.6 MiB** because it is tight.  **Measured exactly
  at step 0** (census, `logs/step0-2026-11-28/SUMMARY.md`) and the aggregate above superseded: the strided read is
  **48 reads = 24 windows × 2 devices** of `512 B × 4 321 rows` at a `512/1024` pitch, i.e. **207 408 queued 1-D
  copies** at ≈1.49 µs of wall each, and they span **308.9 of that flush's 312.3 ms enqueue**; the mirrored
  (MIRRORED) windows never enter the row-block path at all (one `get_tensor_async` 1-D copy each), and the
  `tight` arm of `ggml_cuda_rows_to_host` is reached by **nothing** on these shapes.  Above the cap the synchronous
  path takes the **`staged`** (device-gather) arm — 567.4 MiB in 85 ms, `48 reads × 17 220 rows, sync=1` — so the
  slow form is specifically the *async* per-row loop, i.e. the batched path's inability to synchronize.
* `gate-state-pipe.sh` on r378: pipe **64.7 ms (1.53x sync)**; with `0001`: **18.8 ms (0.45x)**;
  with `0001` + `KV_WINDOW=4096`: **23.4 ms (0.54x)**.  Both PASS on the arm; r378 passes at 1.53x, i.e. the
  gate's 3x bound does not see this class — the *ratio* is the number to keep, not the pass.  **Step 0 re-measured
  all three on the census build: 66.48 ms / 1.52x, 66.53 ms / 1.57x (`LLAMA_STATE_TIMING=1`), `KV_WINDOW=4096`
  23.94 ms / 0.55x**, all PASS, text byte-identical on the four arms.  Note what that means for the acceptance
  criterion: on the **windowed** shape r378 already reads 0.55x, so there is nothing owed to `0001` there.
  The gate's own census is the campaign's cleanest target: in its `sync` arm all 440 row-block reads are
  `arm=staged, sync=1`, in every batched arm all 440 are `arm=per-row, sync=0`.
* 0002 is a **regression** on this box at 566 MiB (above) and does not fix anything below the cap that 0001 does
  not fix better.
* The r369 pattern does **not** apply to this D2H path as-is: r369's slots are VRAM staging for a compute consumer,
  and a D2H's consumer is the host, so a ring would still need a drain point (see `PR375-ASSESSMENT.md` §5).  The
  part of r369 that transfers is the **destination ownership**, which is this campaign.
