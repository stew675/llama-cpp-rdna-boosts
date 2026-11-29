# STEP 1 — the split plan query, measured (2026-11-28)

Campaign code: [`../../steps/0001-split-plan.patch`](../../../steps/0001-split-plan.patch) (a delta on top of
`0000-census.patch`; the series applies to `release.json`'s tree in order).  **Additive: no caller's copy changes at
this step**, so the delivery's state path is byte-for-byte untouched — the plan has no consumer until step 3.

## What was added

| file | what |
|---|---|
| `ggml/include/ggml-backend.h` | `struct ggml_backend_split_piece` + `ggml_backend_buffer_get_tensor_split_plan()`: one piece **is** one row-block copy (`size` bytes per row for `n_rows` rows, `src_off`/`src_pitch` in the reading device's own slice, `dst_off`/`dst_pitch` in the caller's window).  Two-call protocol: `pieces == NULL` asks for the count |
| `ggml/src/ggml-backend-impl.h` | `.get_tensor_split_plan` **appended** to `ggml_backend_buffer_i` — a NULL member means "one whole-window copy", so no backend had to learn about it (the r277/r369 append rule; same pattern as `moe_cache_band` on the device iface) |
| `ggml/src/ggml-backend.cpp` | the accessor, with the default: one tight piece covering the whole window on device 0 — exactly the read every caller already did |
| `ggml/src/ggml-backend-meta.cpp` | `ggml_backend_meta_split_plan()`: the walker, mirroring every branch of `ggml_backend_meta_get_tensor_impl` (row split, multi-segment axis 0/1, the single-segment chunked splice, MIRRORED; PER_DEVICE aborts with the getter's own words).  `ggml_backend_meta_buffer_simple_tensor()` is un-static'd so the test can address one device's slice |
| `tests/test-backend-meta-plan.cpp` | the oracle (new test target) |

## The oracle, and it is bytes not arithmetic

`tests/test-backend-meta-plan.cpp` builds CPU-only meta devices (no GPU, no model: the subject is the geometry),
fills each **device's own slice** with a **device-dependent** pattern, and for every case requires:

1. **tiling** — the plan's pieces cover every byte of the window exactly once (a missing piece loses bytes, an
   overlapping one writes them twice; both are a torn state);
2. **source containment** — every piece's run lies inside the slice of the device it names (a copy may never read
   another device's memory: that is the point of naming it);
3. **bytes** — applying the plan by hand reproduces what the buffer's own read of the same window returns.

Cases: 2 and 3 devices × {axis 0 whole window, axis 0 sub-window, axis 0 with 2 segments and a 2-repeat segment,
axis 1 row split (whole + half), axis 1 with 2 segments and 2 repeats, axis 2 deep split, axis 0 `Q8_0` (whole +
sub-window), MIRRORED (whole + sub-window)} = **24 cases, 24 PASSED** ([`plan-test.txt`](plan-test.txt)).

## What the plan says about the destinations (the part that shapes step 3)

The test also prints, per case, how many pieces are tight **today**, and how many would be tight if the destination
were packed (`dst_pitch == size`) — i.e. what a per-device stage can actually buy:

| case class | pieces | tight today | tight **with a packed destination** |
|---|---|---|---|
| axis 0, one segment (the KV shape; whole or sub-window) | 2-3 | 0 | **all** |
| axis 0, `Q8_0` (whole or sub-window) | 2-3 | 0 | **all** |
| axis 2 deep split | 2-3 | 0 | **all** |
| axis 0, **2 segments + repeats** (a fused QKV-style split) | 6-9 | 0 | **0** |
| axis 1 row split (whole, half, segments+repeats) | 1-9 | all | all |
| MIRRORED (whole or sub-window) | 1 | 1 | 1 |

Two consequences, both measured rather than argued:

* **the campaign's win is confined to single-segment axis-0 (and axis-2) windows** — the KV shape, which is what the
  census found: 48 row-block reads per save, `512 B × 4 321 rows`, `pitches 512/1024`;
* **a multi-segment window cannot be made tight by packing the destination at all**, because the device's own row
  pitch spans its segments (`simple_tensor->nb[1] != size`, from `init_tensor_impl`'s proportional `nb` scaling), so
  `stride_tensor != size` no matter what the destination looks like.  Those pieces must keep the per-row form; step 3
  must not assume "every piece is tight" and step 5 must not read their `per-row` lines as a failure;
* a row-split (axis 1) window is **already** one contiguous copy per device today, and MIRRORED stays a single 1-D
  copy on device 0 — both are the inertness population the census measured as 125.2 MiB of the flush.

## Additivity, proved on the gate rather than by inspection

`scripts/gate-state-pipe.sh` with `LLAMA_STATE_TIMING=1` on the step-1 build, against step 0's run of the same gate:

| | step 0 (census) | step 1 (census + plan) |
|---|---|---|
| pipe / sync | 66.53 / 42.33 ms = **1.57x** | 68.06 / 42.15 ms = **1.61x** |
| `copy0` / `pipe1` / `read1` | 1.65x / 1.60x / 1.64x | 1.68x / 1.62x / 1.65x |
| census, `sync` arm | **440 × `arm=staged`** | **440 × `arm=staged`** (identical) |
| census, `pipe` arm | **440 × `arm=per-row`** | **440 × `arm=per-row`** (identical) |
| restored text, all five arms | `b4ce96073d2d` × 5 | `b4ce96073d2d` × 5 |

All four arms PASS.  The ratio spread (1.57 → 1.61x) is the gate's own run-to-run noise, not a delta: no copy path
changed, which is what the two identical census populations say.  The per-arm restored-text hashes are identical to
each other *and* to step 0's `pipe` arm.
