# STEP 3 — the tight read and the host splice, behind the switch (2026-11-28)

Campaign code: [`../../steps/0003-tight-read-splice.patch`](../../../steps/0003-tight-read-splice.patch) (a delta on
0000-0002; the whole series was re-applied to a pristine archive of the tip and reproduces this tree).  Switch:
`LLAMA_STATE_STAGE_PER_DEVICE=1`, default **off** — the single-region path is textually untouched and still serves
every arm that does not set the switch.

## What changed

The save side (`llama_io_write_host`) gains `flush_async_dev()`, called before the existing body: it walks the flush's
windows through the split plan, issues **one row-block copy per piece onto the device that owns the piece's
destination** (`ggml_backend_tensor_get_2d_async(simple_backend, simple_tensor, region_j + pack_off, src_off, size,
n_rows, src_pitch, **size**)` — the destination pitch is `size`, which is what makes the copy tight), and then
splices the packed per-device slices into the caller's blob with the existing `llama_state_copy_pieces` /
`LLAMA_STATE_COPY_THREADS` machinery.  Structure is the single-region path one level down: same group plan, same
one-event-per-(backend, group) recorded after that group's copies, same group → copy-out order.  `False` = not taken
and nothing copied, so the fallback is byte-for-byte the old code.

New public helper: `ggml_backend_meta_split_reader(meta_backend, tensor, j, &backend, &simple_tensor)` — which
(backend, tensor) pair reads device *j*'s slice, i.e. the reader a plan piece names.

## The census proves the reach (step 5's criterion, on the save side, already)

Flash-Next GSQ-RCO IQ3_XXS, nch 15 500, x8 pair, `LLAMA_STATE_TIMING=1 LLAMA_STATE_STAGE_PER_DEVICE=1`:

| | step 0 (r378 single region) | step 3 (per-device) |
|---|---|---|
| KV flush enqueue | **312.29 ms** | **1.77 ms** |
| KV flush `copy+wait` | 71.40 ms (3.1 GiB/s) | 23.27 ms (**9.5 GiB/s**) |
| KV flush total | 383.40 ms | **25.03 ms** |
| `prompt cache save took` | **428.30 ms** | **76.03 ms** (5.6x) |
| "A again" wall | 1 094.0 ms | **715.7 ms** |
| row-block reads | 48 x `arm=per-row`, `pitches 512/1024` | **144 x `arm=tight`, `pitches 512/512`** |
| queued 1-D copies | 207 408 | **0** |

`state stage: 109 windows, 226.5 MiB, per-device 637 piece(s) (61 tight) in 2 region(s), host-copy 207 997 piece(s),
row-aligned 109/109` — the **207 997** host-copy pieces are the splice (one per piece per row, because the caller's
blob interleaves the devices).  It costs nothing measurable: `copy+wait` *fell* (71.4 → 23.3 ms), because the old
figure was dominated by waiting on the per-row DMA pipeline.  So the campaign's one predicted risk (F1 in the
readback: "the splice may hand the win back") is **measured away**, not assumed away.

The 61 tight pieces of the KV flush are the 24 single-run windows × 2 devices + the 13 whole-window ones; the other
576 pieces are multi-segment, `n_rows == 1`, so each is one 1-D copy through the `n_copies <= 1` fallback (no
`d2h:` line) — exactly the class step 1 measured as un-tightenable.

## The oracle: `gate-state-pipe.sh`, five arms, both modes

| run | result |
|---|---|
| switch **on**, default | **PASS**, `5/5` restored cycles byte-identical to `LLAMA_STATE_ASYNC=0` on every arm; pipe **18.68 ms = 0.45x** sync (41.56 ms); `copy0` 0.53x, `pipe1` 0.46x, `read1` 0.66x |
| switch **on**, `KV_WINDOW=4096` | **PASS**, 5/5 byte-identical; pipe **20.2 ms = 0.47x** sync (43.3 ms) |
| switch **off**, default | **PASS**, 1.60x — the unchanged baseline (steps 0-2 read 1.52-1.61x) |
| gate census, switch on | `sync` **440 x `arm=staged`** (unchanged, it is the sync path) — **every batched arm: 440 x `arm=tight`, 0 `per-row`, 0 `staged`** |
| `check-gpu-faults.sh` | kernel journal + the arm's log clean |

**The 0.45x is PR #375's `0001` reference number (18.8 ms / 0.45x) — reached before the restore side has been
converted at all** (§5 step 4), and `KV_WINDOW` is at 0.47x against `0001`'s 0.54x.

## The 3-device arm, and the one place the conversion does not win

`DEVS=0,1,2`, same shape, switch on: 144 `arm=tight`, KV save **83.41 ms** (enqueue 2.32, copy+wait 27.88 at
7.9 GiB/s), restored text **identical to the 3-device synchronous arm** (`1a0016a842ef` / `e87d5320af4b` in both).

But on 3 devices the **synchronous** save reads **59.8 / 62.4 / 55.6 ms** — faster than the converted batched save's
83.4 ms, because the sync path takes the `staged` (device-gather) arm and pays no host splice, while the batched save
now pays 226.5 MiB of interleave on the host.  Recorded rather than smoothed over: at 3 devices the batched *save* is
the slower direction, so if a later step wants a rule it is "3+ devices may prefer the staged arm", not "the
per-device stage is always faster".  (At 2 devices the batched pair is 2.2x the sync pair; the gate's shape is the
shipped one.)

## Additivity of the fallback

The switch-off gate reads **1.60x** with 5/5 byte-identical text, i.e. the same class as steps 0-2 (1.52-1.61x), and
its census is unchanged (`440 staged` / `440 per-row`).  The single-region code path is not edited by this step.

## Owed, not done here

Step 4 mirrors the restore side (at step 3 the restore still writes through the single region, so **both** sets are
pinned while the switch is on — the ~2x footprint reported at step 2 still stands until step 4 drops the single
region from the pinned set).
