# STEP 0 — the census, measured on r378 (2026-11-28)

Campaign code: [`../../steps/0000-census.patch`](../../../steps/0000-census.patch) (census only, no behaviour change).
Build: `~/llama-scratch` at the release tip `d4dd34a93`, ROCm 10.2, gfx1201. Reference binary: `bin-r378base`.
Every arm below ran `LLAMA_STATE_TIMING=1`; **the `sync` arm's reads log too** (that is the point of the census).

## What the census proves, and what it reads

| line | where | non-vacuity it carries |
|---|---|---|
| `state stage: dest <buft> on <dev>, <MiB> (requested), grow-only` | `llama_context::state_stage()`, on (re)allocation | which device's pinned allocation the destination is. On r378: `ROCm_Host on ROCm0` — one device's, read by all of them |
| `state stage: <n> windows, <MiB>, <g> group(s), host-copy <p> piece(s), row-aligned <a>/<n>` | `llama_io_write_host::flush_async` / `llama_io_read_host::flush_async`, per flush | the population + `a == n` (the windows really are row-block shaped). `host-copy` is 1 contiguous run per window today, and is the field a per-device stage must move |
| `d2h: dev <d> arm=<tight\|staged\|per-row> <size> B x <rows> rows, pitches <src>/<dst>, span <MiB>, sync=<0\|1>` | `ggml_cuda_rows_to_host` | which arm each row-block read took, on which device, with how many queued copies |

A MIRRORED state window never appears in `d2h:`: the Meta backend's MIRRORED branch reads a whole tensor through
`get_tensor_async` (`ggml-backend-meta.cpp`, and `ggml-backend.cpp`'s `n_copies <= 1` fallback), which is one queued
1-D copy per (window, device) and does not touch the row-block path. **That corrects README §1**: the mirrored
recurrent state's fast read is that function (`ggml_cuda_get_tensor_async`), **not** `ggml-cuda.cu:3926`'s tight
branch. The `tight` arm is currently reached by **nothing** on these shapes.

## The arms (gfx1201, ROCm 10.2, x8 pair unless stated)

### Flash-Next GSQ-RCO IQ3_XXS, `-sm tensor -c 65536 --cache-ram 8192`, 4 slots, nch 15 500 (4 290 tok)

| build | saves (ms) | A again | shas |
|---|---|---|---|
| `bin-r378base` | **428.30 / 502.48 / 373.10** | 1 094.0 / 963.9 ms | `05b1745d26b4` / `e87d5320af4b` |
| census | **427.11 / 500.32 / 375.69** | 1 086.3 / 960.7 ms | `05b1745d26b4` / `e87d5320af4b` |
| §9 record | 428.7 / 505.1 / 375.8 | 1 092.9 ms | — |

Inside one save (census build), and this is the whole mechanism:

```
state stage: dest ROCm_Host on ROCm0, 128.0 MiB (112.6 MiB requested), grow-only
state stage: 73 windows, 112.6 MiB, 8 group(s), host-copy 73 piece(s), row-aligned 73/73
state get: 73 pieces, 112.6 MiB in 8 group(s): enqueue 0.87 ms, copy+wait 27.14 ms   <- NO d2h: none
state stage: dest ROCm_Host on ROCm0, 240.0 MiB (226.5 MiB requested), grow-only
  48 x  d2h: dev 0/1 arm=per-row 512 B x 4321 rows, pitches 512/1024, span 4.22 MiB, sync=0
state stage: 109 windows, 226.5 MiB, 8 group(s), host-copy 109 piece(s), row-aligned 109/109
state get: 109 pieces, 226.5 MiB in 8 group(s): enqueue 312.29 ms, copy+wait 75.36 ms
slot  prompt_save: prompt cache save took 427.11 ms
```

* the 48 reads span **308.9 ms** of the **312.3 ms** enqueue — the enqueue *is* the per-row loop;
* 48 reads = **24 axis-0 windows x 2 devices**, `512 B` per device-row at a **1024 B** destination pitch (the
  interleave that makes them non-tight);
* **207 408 queued 1-D copies** per KV save (48 x 4 321) — 1.49 µs of aggregate wall each;
* the other **85 windows (125.2 MiB)** of the same flush issue **no** row-block read (one queued 1-D copy each —
  already the shape the campaign wants, and therefore the inertness control);
* the 73-window / 112.6 MiB flush (the context checkpoint) is entirely in that second class: **zero** row-block
  reads, enqueue 0.68-0.93 ms.

### Flash-Next, nch 60 000 (17 189 tok; state 567.4 MiB, above the 256 MiB cap)

| build | saves (ms) | shas |
|---|---|---|
| `bin-r378base` | 85.15 / 89.10 / 77.33 | `d8c673720c8f` / `71914eda98d2` |
| census | 85.43 / 89.48 / 78.31 | `d8c673720c8f` / `71914eda98d2` |
| §9 record | 84.6 / 88.3 / 77.4 | — |

The above-cap KV **does not enter the batched path at all** (no `state stage:` line for it) — and its census shows
why it is fast: `48 x d2h: dev 0/1 arm=staged 512 B x 17220 rows, pitches 512/1024, span 16.82 MiB, sync=1`.
**The staged (device-gather) arm is what the synchronous path takes**, so 567 MiB reads in 85 ms; the slow arm is
the *async* per-row loop that exists because a batched read must not synchronize (r364's own reasoning, measured).

### The gate shape: 35B-A3B UD-Q4_K_M, 2 GPU `-sm tensor -ncmoe 10 -c 16384`, `probe/run-arm2.sh`

| build | 165.3 MiB flush enqueue | saves (ms) |
|---|---|---|
| `bin-r378base` | 317.10 / 305.07 / 304.94 ms | 413.27 / 360.40 / 360.91 |
| census | 317.25 / 304.84 / 305.64 ms | 405.16 / 360.89 / 362.33 |
| probe README record | 305-318 ms | — |

Census: **40 reads = 20 windows x 2 devices**, `512 B x 5246 rows`, `pitches 512/1024` → 209 840 queued copies;
60 of the flush's 80 windows take the 1-D path (62.9 MiB). The 533-token state is 40 reads x 533 rows.

### `scripts/gate-state-pipe.sh` (the owning gate) on the census build

| run | pipe (batched save+load) | sync | ratio | gates |
|---|---|---|---|---|
| default | **66.48 ms** | 43.63 ms | **1.52x** | PASS |
| default, `LLAMA_STATE_TIMING=1` | **66.53 ms** | 42.33 ms | **1.57x** | PASS |
| `KV_WINDOW=4096` | **23.94 ms** | 43.73 ms | **0.55x** | PASS |

§9 record: pipe 64.7 ms (1.53x); with PR #375's `0001` 18.8 ms (0.45x); `0001` + `KV_WINDOW` 23.4 ms (0.54x).
Text byte-identical on all four arms with and without `KV_WINDOW`; `check-gpu-faults.sh` clean on every log.

The gate's own census (default run) is the cleanest statement of the campaign's target, because its `sync` arm is
the text oracle and every read is the same shape:

| gate arm | 440 row-block reads | enqueue |
|---|---|---|
| `sync` (`LLAMA_STATE_ASYNC=0`) | **440 x `arm=staged`, sync=1** | 43.6 ms of save+load |
| `pipe` / `pipe1` / `copy0` / `read1` | **440 x `arm=per-row`, sync=0** | 66.5-69.7 ms |

So on this shape the r378 comparison is literally *staged (gather on the device) vs one queued copy per row*, and
`arm=tight` is reached by nothing. Step 5's criterion on this shape: the batched arms' 440 `per-row` reads must
become 440 `tight`, the `sync` arm's 440 `staged` reads must be unchanged at step 3, and the text must not move.

### The 3-device arm (`DEVS=0,1,2`, Flash-Next, nch 15 500)

`-sm tensor` on 0,1,2: the same 226.5 MiB flush, the same **207 408** queued copies (48 reads), but spread over
three streams → **enqueue 198.13 ms** against 312.29 ms on two. The window count falls from 24 to 16 while the read
count stays 48 (`24 x 2` → `16 x 3`), and each read is still `512 B` at a **1024 B** pitch, i.e. the third device
does not widen the destination row. Both facts (which windows drop out, and why a 3-way split keeps a 2-way pitch)
are **open for step 1's plan query**, which enumerates every window and its pieces by construction.

Text is a per-device-count reference (`1a0016a842ef` vs `05b1745d26b4`), so this arm is for geometry, not hashes.

## Reading the logs

`out-<tag>/log.txt` per arm (the probe's own capture), `gate-default/`, `gate-default-census/`, `gate-kvwindow/`
(the gate's per-arm dirs). The probe's `--- faults: N` summary counts its crude `GGML_ASSERT|abort|page fault`
grep and **reads 2 on this box even on a clean run** (it matches `common_fit_params`' "always ends in a clean
refusal rather than an allocator abort" WARN). `scripts/check-gpu-faults.sh` is the authority and reads clean.
