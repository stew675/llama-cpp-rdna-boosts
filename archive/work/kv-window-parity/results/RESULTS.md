# kv-window-parity — phase 1 results (2026-12-21, gfx1201 / ROCm 10.2, one R9700 32 GB)

All runs are one arm at a time on one GPU (`HIP_VISIBLE_DEVICES=0`), fresh `llama-server` per arm,
depth-growing prompts on the same slot (`tools/depth_bench.py`), greedy, 128 tokens per depth unless
noted.  Raw JSONL is beside this file; server logs are under `logs/`.  **Reference arm**: the six
patches of PR #598 applied onto r583 in scratch worktree `~/llama-kvs` (`wip/kv-stream-r583`).  The
PR does **not build** on this Zen5 box without a local compile fix (see *Build finding* below); the
fix changes only the CPU grouped-query path, not the GPU kv-stream kernels, and was applied to the
scratch worktree only, never to the delivery tree.

## Qwen3.6-35B-A3B UD-Q4_K_M + DFlash2 Q8_0 (PR used DFlash Q4_K_M), `-c 262144 -t 12 -ncmoe 22`,
`-b 2048 -ub 512 -ctk q8_0 -ctv q8_0`, DFlash `n_max 7`, `MOE_EXPERT_HEATMAP=load`

Both window arms are `--kv-window 90112` cells (≈933 MiB of KV, close to kv-stream's
`--kv-resident-mib 1024`), `--fit off`, default environment except the heatmap pin.
Resident baseline `--kv-window 0`.  `tg_tps` is output tokens/s (draft acceptance is identical
within the window/resident arms; kv-stream's text differs because its kernel arithmetic differs).

| arm | depth 98304 | depth 163840 | depth 245760 | text length at 245760 |
|---|---:|---:|---:|---:|
| resident (`--kv-window 0`) | 119.38 | 105.63 | **98.26** | 540 |
| `--kv-window 90112` (stage on) | 94.80 | 69.50 | **62.02** | 540 |
| `--kv-window 90112`, `LLAMA_KV_STAGE=0` | 115.62 | 75.33 | **61.67** | 540 |
| kv-stream `--kv-resident-mib 1024` | 112.03 | 78.64 | **97.32** | 560 (different text) |

Prefill (`pp_tps`, same order): resident 2639.8 / 1421.1 / 1020.3; window 2787.3 / 1451.8 /
1017.1; kv-stream 2184.2 / 1070.6 / 758.4.  So kv-stream's prefill is behind the window's by ~12-25 %
here, matching the PR's Qwen3.6 prefill claim; the **decode** result is the important one: at 240K with
near-equal resident budget kv-stream reads 97.3 t/s (at the 98.3 t/s resident rate) while the window
reads ~62 t/s.  Window/stage text length and wait counts match resident exactly; kv-stream's text
differs (`text_len 560`, different acceptance) as documented.

Caveats on this table:
- **CPU use (2026-12-21, 261221.027 correction — the earlier note was wrong).**  `-ncmoe 22`
  keeps the 22 tail layers' experts in host memory, but the **GPU** reads them: a `GGML_SCHED_DEBUG=2`
  dump shows every host-expert `MUL_MAT_ID` node assigned to `ROCm0` (weights in pinned
  `ROCm_HostMap`/host-pool buffers).  The CPU load in our `-ub 512` server runs is the **input-embedding
  CPU split**: `token_embd.weight` is `CPU_Mapped` (`LLAMA_DEVICE_INPUT` defaults off), and the scheduler
  puts its 4-node split (`GET_ROWS` x2 + `DUP` + `SET_ROWS`, 4 MiB tensors at 512 tokens) on the CPU
  backend.  `ggml_backend_cpu_graph_n_threads()` sees >16 MiB of node/src bytes (just over its threshold)
  and runs it on all 12 OpenMP threads.  With `-ub 512` the next ubatch arrives inside OpenMP's 200 ms
  active wait, so all 12 workers spin continuously through a long prefill (measured: 12 threads at ~1
  core each, ~9-12 busy cores average).  This is **not** a host-expert CPU fallback and not
  `--kv-window`-specific (it is present on `--kv-window 0` too).  Controls on the same 17k-token prompt:
  default `-t 12` prefill 4667 t/s / ~9.3 busy cores; `LLAMA_DEVICE_INPUT=1` (GPU embedding, no CPU
  split) 4705 t/s / **~0.95 busy cores**; `-t 1` 3438 t/s / 0.77 core.  The maintainer's
  `Qwen3.6 .../runme` uses `--ubatch-size 8192` (ubatch interval > 200 ms), so the workers sleep between
  ubatches and the CPU looks mild; it is the same mechanism, not a different expert path.  The earlier
  `261221.026` "~1 core inference" claim came from end-point `/proc/pid/task` sampling that missed the
  OpenMP workers while they spun during the request.
- A `-ncmoe 0` window control at 240K read 60.16 t/s (not 62.02), so moving the MoE experts fully to
  GPU did not remove the deep-spill gap on this configuration; it is only a preliminary control (its
  resident baseline is not recorded yet).
- The 163840 kv-stream row (78.64 vs resident 105.63) is anomalous relative to its 245760 row and to
  the PR's own depth curve; a second interleaved round is owed before drawing a curve from it.

**Stage census** (Qwen3.6, window 90112, depth 163840, `LLAMA_KV_STAGE_DEBUG=1`,
`GGML_CUDA_FA_STAGE_PROBE=1 -lv 4`): `staged 109 of 110 launch(es)`, `2 slot(s) of 108.00 MiB`,
`fills 110 (7919.99 MiB)`, fill rate under load **53.9-54.6 GB/s**, wait exposure **0.014 ms per
staged launch**, `bad 0`.  So the stage really engages and the compute stream barely waits on the
fill; it is not a wait-exposure problem.  At 240K the fill traffic (~1.4 GiB/step) is almost exactly
what kv-stream also streams, yet kv-stream is at the resident rate and the window is 37 % below
resident.  The next test is copy-engine contention: Qwen3.6's host-expert/CPU path already uses the
copy/PCIe path (the stage uses HIP `copy_stream()`, while kv-stream uses a separate ROCr SDMA engine
beside HIP's).  Do not conclude this mechanism until interleaved stage-on/off with `-ncmoe 22` and
`-ncmoe 0` and a copy-engine census are run.

**Unpinned prelim** (moved to `prelim-unpinned/`): before this session pinned `MOE_EXPERT_HEATMAP=load`,
the Qwen3.6 runs wrote the model's `.moe-heatmap` sidecar (mtime changed 16:23); those numbers and
text-length differences are not a valid A/B and are retained only as raw evidence.  Always pin the
heatmap for a MoE arm (`GREEDY-PURITY.md` §89).

## Qwen3.8-27B GSQ-RCO IQ3_S + MTP/ngram-mod, `-c 262144 -b 2048 -ub 512 -ctk q4_0 -ctv q4_0`,
MTP n_max 4 + ngram-mod n_max 32, default environment

| arm | depth 16384 | depth 98304 | notes |
|---|---:|---:|---|
| `--kv-window 90112`, `--fit off` | tg 71.41 | tg 40.24 | pp 1286.6 / 819.4; free after load 17,762 MiB (32 GB card) |
| `--kv-window 45152`, `--fit off` | — | pp 865.6, tg 36.4 (16 tokens) | `LLAMA_KV_STAGE_DEBUG=1` census |
| PR `--kv-window auto` equivalent (`--fit on -fitt 3584`) | — | (PR: 66.3 / 43.8) | PR's `auto` got 45,152 cells = 794 MiB resident and left 2,531 MiB free (their 16 GB card) |

**Stage census on the Qwen3.8 q4_0 arm** (`q38-win45k-census`, depth 98304, 16 tokens):
`KV stage MIRROR: slides 7, fills 224, ... bad 0`, but **`KV stage RING: 2 slot(s) of 0.00 MiB,
staged 0 of 0 launch(es), fills 0, declines 0` and `begin 0 call(s) / 0 declined`**.  The stage's
mirror allocated, but the launcher never entered `begin`: on the default delivery build the compiled
FA pair list is `q8_0-q5_1;q8_0-q8_0;bf16-bf16;f16-f16` — **no `q4_0-q4_0` pair** — so a q4_0 K/V cache
takes the f16-f16 instance (`need_f16=1/1`) with no native operand, and the KV stage requires a native
MMA operand.  Meanwhile the PR adds native **q4_0** paged decode/prefill kernels (and its eval kit
exports `GGML_CUDA_FA_STAGE_MAX_MB=1`, not the delivery default).  So the Qwen3.8 q4_0 comparison is
**not** an apples-to-apples `--kv-window` vs `--kv-stream`: one side has no native q4_0 decode kernel
and never stages; the other has dedicated q4_0 paged kernels.  Next: re-run Qwen3.8 with
`-ctk q8_0 -ctv q8_0` (both arms native) and with a `FA_QUANTS` build that includes `q4_0-q4_0`, and
compare at equal resident KV MiB, not just `--fit` free-VRAM targets.

## PR #598 build finding (reported to the submitter)

On this Zen5 (AVX-512) box the six PR patches do **not compile**: `ggml/src/ggml-cpu/ops.cpp` (patch
`0002`) calls `ggml_v_expf(__m256)` inside a `#if defined(__AVX2__)` grouped-query path, but
`ggml/src/ggml-cpu/vec.h` exposes only the `__m512` `ggml_v_expf` when `__AVX512F__`/`__AVX512DQ__`
are defined (`#elif defined(__AVX2__) && defined(__FMA__)` is skipped).  The build fails with
`no matching function for call to 'ggml_v_expf'` in three places.  The PR author's Ryzen 9 5900X has
no AVX-512, so it was never seen there.  The reference build in this campaign used a scratch-only
overload wrapper in `ops.cpp` (never copied into `patches/`).

## Raw files

- `q36-pinned.jsonl` — the Qwen3.6 heatmap-pinned runs above (resident, window stage/nostage, kv-stream,
  debug/nograph/nocmoe controls).
- `q38.jsonl`, `q38-census.jsonl` — Qwen3.8 runs above.
- `prelim-unpinned/` — Qwen3.6 runs made before the heatmap pin; not valid A/B evidence.
- `logs/` — server logs for every arm, including the `--fit`/window lines and stage censuses.

## Qwen3.6 Q4_K_M configuration audit on the CURRENT heat-map sidecar (2026-12-21 late; 261221.028)

The maintainer's Q4_K_M `runme` rewrote the model's `.moe-heatmap` at 17:40 while this investigation ran.
`MOE_EXPERT_HEATMAP=load` prevents a run from writing the sidecar, but it does not freeze the file against
another process; the phase-1 table above was measured on the earlier sidecar state, so it is **not** directly
comparable to the fresh runs below.  Current sidecar sha256
`6a24b9ae3b3a6d59098cf0dd1559ce6e4cb1a3c96fe7e08e1fdb57c83d74962f`.  All fresh rows below are a single
240K/160K/96K request (fresh server, `MOE_EXPERT_HEATMAP=load`) on that sidecar, 128 generated tokens, Q4_K_M
UD-Q4_K_M, q8_0 K/V, `-c 262144 -t 12 -ncmoe 22 -b 2048 -ub 512 --fit off --kv-window 90112`, DFlash2 Q8_0
`n_max 7`, unless noted.  **Rate arms carry no `-lv`, `LLAMA_KV_STAGE_DEBUG` or `GGML_CUDA_FA_STAGE_PROBE`.**

| arm (fresh 96K unless noted) | prefill t/s | tg t/s | notes |
|---|---:|---:|---|
| clean default (auto/mmap) | 2772.2 | **110.50** | no debug/probe; mean len 2.74 |
| `GGML_CUDA_DISABLE_GRAPHS=1` | 2781.3 | **113.14** | debug env (`LLAMA_KV_STAGE_DEBUG=1`, `-lv 4`) present |
| `--load-mode dio` | 2785.3 | **113.12** | debug env present; windowed dio implies `LLAMA_LOAD_ANON_MLOCK=1` on Linux |
| `LLAMA_KV_STAGE_ALIAS=1` | 2780.9 | 100.41 | device-alias fill source is slower than the host-pointer default |
| `-ncmoe 0` (all experts GPU) | 2651.4 | 90.96 | all-GPU is slower than the host-expert path here; host experts are not the copy-contention cause |
| `LLAMA_KV_STAGE=0` | 2787.6 | **115.22** | stage-off is faster at shallow spill (graph capture is kept) |
| `LLAMA_KV_STAGE_DEBUG=1` + `GGML_CUDA_FA_STAGE_PROBE=1` | 2780.2 | **87.63** | **diagnostic-only**; the probe's per-launch events distort rate substantially.  Its step-time jump/pause is a probe artifact, not a production config behaviour |
| fresh 160K, `GGML_CUDA_DISABLE_GRAPHS=1` | 2061.2 | 73.06 | probe-free; current sidecar |
| fresh 160K, debug+probe (mechanism arm) | 2060.4 | 64.68 | diagnostic-only; do not quote as a rate |
| fresh 240K, clean default (auto/mmap) | 1472.6 | **58.34** | probe-free; current sidecar |
| fresh 240K, `GGML_CUDA_DISABLE_GRAPHS=1` | 1548.9 | **58.38** | graphs are not the deep-spill limiter |
| fresh 240K, `--load-mode dio` | 1549.4 | **58.92** | load-mode is not the deep-spill limiter |

So `--load-mode`, graph capture and the `LLAMA_KV_STAGE_ALIAS` choice do **not** close the deep-spill gap;
at shallow 96K the stage costs ~4 % against `LLAMA_KV_STAGE=0` because the stage declines graph capture while
the fill is tiny.  The 240K residual against kv-stream must be re-measured on one **frozen** sidecar.

### The maintainer's Q4_K_M `runme` — configuration findings (261221.028)

1. **`--kv-window 9112`** is in the updated file (modified 17:38); 9,112 cells is ~95 MiB resident, not the
   intended 90,112 cells (~935 MiB).  The tests below pass `--kv-window 90112` explicitly; change the file if
   `90112` was intended (likely a missing zero).
2. **`-ncmoe 48 -lme mirror`** hosts **all** expert layers (48 > 40 trunk layers): Q4_K_M reports 18,662 MiB of
   host experts over 120 tensors (Q8_0's runme likewise hosts ~35 GiB).  The file's own comment says "NO
   -ncmoe: host DRAM == GPU DRAM on this device, so offloading experts only adds copies", so the active line
   contradicts the intent on the discrete 32 GB R9700.  Exact runme flags + `--kv-window 90112` at 240K:
   - as written (`-ncmoe 48 -lme mirror`): pp **1759.2**, tg **48.24**, `text_len` 563, free 63 MiB after request
   - `-ncmoe 0` (no `-lme`; all experts on GPU, free after load 9,650 MiB): pp **1772.5**, tg **55.13**,
     same draft counts 136/81 and `text_len` 563 (+14.3 % decode)
3. **`--load-mode dio`** is fine: a windowed run sets `LLAMA_LOAD_ANON_MLOCK=1` on Linux; at matched 240K the
   clean DFlash arm read 58.34 (auto/mmap) vs 58.92 (dio).
4. **MTP vs DFlash is a separate arm**: with the same Q4_K_M `-ub 512 -ncmoe 22 --kv-window 90112` arm, embedded
   MTP (`--spec-type draft-mtp`, n3) read **39.63 t/s** at 240K vs DFlash2 n7 **58.34 t/s** (the MTP draft context
   also receives the window: 299 MiB base KV, 178.5 MiB spill at full context; and acceptance/mean-len differs).
   Compare a window/kv-stream pair with the same speculator, never across them.
5. **Leak in test protocol:** freeze the sidecar for an A/B (copy it and make it read-only, or run all arms
   pinned to one sidecar path); `MOE_EXPERT_HEATMAP=load` only stops *this* process writing.  At 96K the same
   window arm moved 94.8 (old sidecar, depth-grown phase-1 run) -> 110.5 (current sidecar, fresh clean), ~17 %.
6. **`GGML_CUDA_FA_STAGE_PROBE=1`** must not be set on a rate arm (87.6 vs 110.5 at 96K, and it produced the
   step-9 pause/slowdown that initially looked like a graph/load-mode interaction).  Its 160K/debug rate rows are
   mechanism evidence only.

**Files:** raw JSONL `results/q36-fresh-*.jsonl`, `q36-userrunme*.jsonl`; logs under `results/logs/`.

## Matched 240K A/B on the FROZEN sidecar — transfer volume vs overlap (2026-12-21, 261221.029)

Frozen sidecar: `/home/stew675/.cache/kv-parity-heatmap/Qwen3.6-35B-A3B-UD-Q4_K_M.moe-heatmap`
(sha256 `6a24b9ae3b3a6d59098cf0dd1559ce6e4cb1a3c96fe7e08e1fdb57c83d74962f`, chmod 0444, loaded via
`MOE_EXPERT_HEATMAP_DIR` + `MOE_EXPERT_HEATMAP=load` so no concurrent write can move it).  One fresh single
request per arm, depth 245760, Q4_K_M UD-Q4_K_M, q8_0 K/V, `-c 262144 -t 12 -ncmoe 22 -b 2048 -ub 512
--fit off`, DFlash2 Q8_0 `n_max 7`, 128 generated tokens, no `-lv`/probe.  Delivery arm is r585/r586;
kv-stream arm is the PR #598 scratch build (`~/llama-kvs/build-rocm-kvs`, r583 plus its six patches and
the scratch-only CPU wrapper).  No debug env except the one noted.

| 240K arm | prefill t/s | decode t/s | step ms* | transfer per step | acceptance |
|---|---:|---:|---:|---|---|
| **resident** (`--kv-window 0`) | 1542.6 | **103.90** | 27.6 | none | 83/297, mean 2.89 |
| **window 90112** (stage on) | 1472.6 | **58.34** | 49.1 | **1.484 GiB** (10 x 152 MiB fill) | 83/297, mean 2.89 |
| **kv-stream 1024 MiB** | 1167.5 | **90.13** | 33.2 | **1.406 GiB** (66.42 GB / 44 decode ub) | 85/290, mean 3.02 |

`*` target-step estimates use the server's `mean len` (128 / mean = steps; eval_ms / steps).

**The answer to "is kv-stream just transferring less?" is no.**  It moves 1.51 GB/step against the window's
1.59 GB/step (5.3 % less), and that difference is fully explained by its slightly larger resident budget:
1024 MiB = 385 pages = 98,560 tokens vs the window's 90,112 cells = 935 MiB (spill 138,586 vs 147,034
cells).  At a matched 935 MiB budget kv-stream would stream ~1.48 GiB/step, the same bytes.  Yet kv-stream
decodes 90.1 t/s against 58.3 t/s (+55 %).

**Where the time goes (window stage does not hide the fill):**
- Window stage fill census (240K, `LLAMA_KV_STAGE_DEBUG=1`, no probe): 146,492 rows = **152.00 MiB per
  layer**, 10 layers = 1.484 GiB/step; **FILL RATE under load 54.2 GB/s** => ~**29.4 ms of copy per step**.
- Resident compute step is **27.6 ms**; window step is **49.1 ms**.  If the copy were hidden behind compute,
  the step would be ~max(27.6, 29.4) = ~29 ms.  Only ~7-8 ms of the 29.4 ms copy is hidden (~27 %); ~21 ms
  is exposed.  (The fill is asynchronous and the compute wait exposure is ~0 in the census, so this is not
  a `cudaStreamWaitEvent` stall at the consumer; the copy engine is not doing its work during compute.)
- kv-stream step is **33.2 ms** with 1.406 GiB/step; a copy of that size at 54 GB/s is 27.9 ms, so its step is
  ~max(compute, copy) — the copy is essentially fully overlapped (its own step is +5.6 ms over resident,
  consistent with its paged-kernel compute cost below).
- **kv-stream's compute kernel is not faster.**  At 160K frozen sidecar, delivery resident (`--kv-window 0`)
  reads **106.83 t/s** (25.3 ms/step); kv-stream with all pages resident (`--kv-resident-mib 2800`, 0 streamed
  ubatches, same 160K prompt) reads **83.90 t/s** (31.9 ms/step) — its paged decode kernel plus context is
  ~26 % slower than stock at this shape (also changes greedy text).  Its win over our window is hiding the
  transfer, not a faster kernel and not fewer bytes.
- On this box `hsa_amd_memory_copy_engine_status` exposes only **SDMA engine 0x1** (the same engine HIP uses):
  forcing kv-stream to `GGML_CUDA_COPY_ENGINE_SDMA=1` gives the same 90.24 t/s and the same 1.51 GB/step
  (its copy-engine init logs the single-engine warning).  So kv-stream's advantage is **not** a second physical
  SDMA engine here; it is its direct HSA async-copy submission + host-polled ready/consumed flags + copier/
  publisher threads (no HIP stream/event ordering), versus our stage's HIP `copy_stream()` + cross-stream events.
  Raw H2D from the same `thp`/registered backing does overlap a burn kernel in isolation (copykindprobe:
  thp-reg H2D 55.9 GB/s, wall 4.83 vs burn 4.76 ms; `stagewait_probe`: 256 MiB thp H2D with a compute-event
  stream-wait wall 4.84 ms vs burn 4.71), so the loss is specific to the in-graph stage pipeline, not the
  backing or the raw DMA.  Candidate contributors to isolate next: other HIP `copy_stream()` users in the same
  graph (the host-expert staging paths in `ggml-cuda-moe-cache-hooks.cu` / `moe_cache_stage_table` also issue
  on `cuda_ctx->copy_stream()`), and the real graph's event chain; test with a scratch copy-engine fill or a
  copy-stream census.
- `LLAMA_KV_STAGE_SLOTS=4 LLAMA_KV_STAGE_AHEAD=1`: 160K 79.65 t/s, 240K **57.98 t/s** (no deep gain).
- kv-stream scratch build carried a scratch-only `LLAMA_KV_STREAM_STATS=1` counter around `prepare()` to
  count `n_streamed` pages/bytes; never in the delivery.  It reported `decode_ub=44 decode_bytes=66,417,786,880`
  (1.51 GB/ub); `kvstream` all-resident reported 0 bytes.

**Matched 160K frozen-sidecar controls:** delivery resident `--kv-window 0` 106.83 t/s / 25.3 ms step;
kv-stream all-resident 83.90 t/s / 31.9 ms step; window stage slots-4 79.65 t/s; window default slots-2 nograph
73.06 (probe-free; default with graphs was not clean-measured at 160K).

**Files:** `results/q36-{resident-frozen,kvs-frozen,kvs-frozen-sdma1,fresh-240-debug,fresh-160-slots4,fresh-240-slots4,resident-frozen-160,kvs-allres}.jsonl`; logs under `results/logs/`.

## Why the stage does not hide the I/O — graph capture is declined, and the captured path is fast but currently not lossless (2026-12-21, 261221.030)

**Trace of the shipped staged path** (scratch `rocprofv3 --kernel-trace --memory-copy-trace`, server with DFlash at
depth 68,492 tokens, window 4096 — the smallest context where the decode takes the native/stage-capable kernel;
generation window 316.56 ms for 16 tokens, 45.63 t/s):

- kernels busy **192.74 ms** (61 %), H2D copies busy **95.67 ms**, overlap **49.19 ms** = **51.4 % of copy time
  hidden**; 46.5 ms exposed.  Copies start immediately after an attention kernel completes, but ~half of each
  0.60 ms K/V fill runs in a kernel-idle gap.
- The stage deliberately **declines CUDA graph capture** as soon as the first fill happens
  (`ggml_cuda_kv_stage_graphs_declined()`; its comment records a 27B dense measurement where captured replay was
  slower because of in-graph cross-stream event nodes).  On this 41-block hybrid MoE model the target graph is
  therefore launched node-by-node every step: `graphs reused` is 6 with stage vs 39-40 for resident/kv-stream.
- Direct dispatch alone is not the whole gap (resident `GGML_CUDA_DISABLE_GRAPHS=1` at 160K reads 96.93 vs
  106.83 t/s, -9 %), but the combination of direct dispatch and the HIP stream-event fill protocol is what leaves
  the copy exposed (kernel busy only 61 % with many tiny launch gaps; copies run in those gaps).

**Diagnostic: allow capture with the stage** (temporary scratch-only fork edit gated by `LLAMA_KV_STAGE_GRAPH`,
reverted immediately; not in delivery; raw JSONL in `results/`):

| arm (frozen sidecar, fresh) | default/declined | `LLAMA_KV_STAGE_GRAPH=1` | resident |
|---|---:|---:|---:|
| 96K, 128 tok | 89.91 t/s (earlier clean run 110.50; spread) | **120.94 t/s** | ~119 (old sidecar) / resident current not rerun |
| 160K, 128 tok | ~73-80 (nograph 73.06, slots4 79.65) | **103.17 t/s** | **106.83** |
| 240K, 128 tok | **58.34** | **94.21 t/s** | **103.90** |

With the graph captured, the stage finally hides the copy: at 240K it beats the `--kv-stream` arm (94.2 vs
90.1 t/s) and approaches resident; the 95.67/29.4 ms fill is essentially hidden.  **However it is NOT lossless
today**: greedy text hashes differ from the shipped path/resident at 96K (`b8f6b90a9b72fff4` default vs
`4dad5b9415a82525` captured) and at 160K (stagegraph `5358c6163c565a32` vs resident nograph `292bd77eaf8117c1`;
text_len/acceptance also differ).  So the captured-graph KV-stage path has a correctness bug/race on this
config (could be in the captured copy/event/slot state or in DFlash target-feature interaction) and cannot be
shipped until it reproduces the shipped output byte for byte.

**Conclusion:** the overlap requirement is implementable in the stage and works when the graph is captured;
the shipped path loses it because it turns capture off and then runs the HIP copy-stream/event fills through
direct dispatch.  The fix path is to make the captured-graph stage lossless (then gate it) — and/or fix the
direct-dispatch event/copy overlap.  The transfer volume is already nearly optimal; once overlap works the
240K window should land near ~90-97 t/s (copy-bandwidth ceiling), matching or slightly ahead of kv-stream.

**Files:** `results/q36-fresh-96-hash.jsonl` (contains both 96K hash arms), `q36-fresh-160-stagegraph.jsonl`,
`q36-fresh-240-stagegraph.jsonl`, `q36-resident-160-nograph.jsonl`, `q36-fresh-240-debug.jsonl`; logs under
`results/logs/`.

## Captured-graph stage: lossless fix found, but HIP graph capture lowers H2D fills to GPU copy kernels (2026-12-21, 261221.031)

Follow-up to 261221.030.  The fast captured rates in 261221.030 were from the **lossy** capture path (greedy hashes changed); they are not a valid performance target.

**Correctness root cause and scratch fix.**  During capture, `ggml_cuda_kv_stage_fill` skips its consumed-slot wait while `consumed_in_cap[slot]` is false, which is true at the first fill of *every capture and every chunk*.  That first fill therefore had no dependency on the compute stream: the copy stream was not forked into the capture yet, so that fill executed outside the graph / against uncaptured work.  Scratch-only fix: record a `ev_cap_start` event on the compute stream immediately after every `cudaStreamBeginCapture` (outer and chunk capture) and make a fill whose consumed wait would be skipped wait on `ev_cap_start` instead (forks the copy stream into the capture).  With this, captured greedy output matches the shipped/resident path byte-for-byte:

- 96K DFlash (`Q4_K_M`, q8_0 KV, `-ncmoe 22`, `--kv-window 90112`, DFlash2 n7, 128 tok): `b8f6b90a9b72fff4`, text_len 683, draft 80/313 (`diag-dflash96-captured-fix.jsonl`) — equals shipped/resident.
- 160K DFlash (`--kv-window 90112`): `292bd77eaf8117c1`, text_len 599, draft 80/326 — equals the resident nograph hash (`diag-dflash160-perlayer-capstart.jsonl`).
- 240K DFlash (`--kv-window 90112`): text_len 590, draft 83/297, hash `742b396ae616f9dd` — matches the shipped path's counts (`diag-dflash240-*.jsonl`).
- No-spec 96K: `c55486ec2e85ac8c` across resident, shipped stage, and fixed capture; `LLAMA_KV_STAGE_NO_SERVE=1` also matches (so the staged slots are what changed).

Serializing the copy on the compute stream (`LLAMA_KV_STAGE_SYNC=1`, scratch) also matched resident; per-layer/per-slot event schemes and `SLOTS=4`, one graph chunk, alias/hostalloc, no-`ncmoe` all preserved the corrected hash once the cap-start fork was present.

**Why the lossless captured path is still not faster on this ROCm.**  `rocprofv3 --kernel-trace` on the fixed captured path shows each `cudaMemcpyAsync(H2D)` KV fill is lowered by HIP graph capture to a **GPU copy kernel `__amd_rocclr_copyBuffer` on the compute streams** (generation: 120 on stream 2, 56 on stream 3; duration 0.604 ms each at 70k/4096), whereas direct execution issues real H2D **MEMORY_COPY** events on the copy stream.  A manual `hipGraphAddMemcpyNode1D` probe shows the same lowering (`__amd_rocclr_copyBuffer` kernel).  So a captured graph serializes the KV transfer onto the GPU's compute path instead of overlapping it on SDMA; the prior fast captured numbers were only because the lossy path skipped/mishandled the fills.

Matched frozen-sidecar runs with a larger spill at the same 96K prompt (`--kv-window 16384`, 128 tok, DFlash2 n7):

| arm | tg t/s | text sha | note |
|---|---:|---|---|
| resident `--kv-window 0` | **119.22** | `b8f6b90a9b72fff4` | no spill copy |
| shipped window 16384 | **80.26** | `b8f6b90a9b72fff4` | direct stage |
| fixed captured (`LLAMA_KV_STAGE_GRAPH=1`) | 74.77 | `b8f6b90a9b72fff4` | lossless, slower (graph copy kernels) |
| fixed captured, 1 chunk | 75.34 | `b8f6b90a9b72fff4` | chunking not the cause |
| fixed captured, slots 4 | 74.29 | `b8f6b90a9b72fff4` | pipeline depth not the cause |
| fixed captured, hostalloc / alias | 74.76 / 75.30 | `b8f6b90a9b72fff4` | memory backing not the cause |
| shipped `-ncmoe 0` | 70.67 | `b8f6b90a9b72fff4` | all-GPU experts |
| fixed captured `-ncmoe 0` | 76.19 | `b8f6b90a9b72fff4` | capture helps only without host-expert traffic |
| per-layer-events direct (no capture) | 80.87 | `b8f6b90a9b72fff4` | event reuse is not the main direct limiter |

At depth 160K/`--kv-window 90112`, fixed captured read **73.61** t/s (same as direct `GGML_CUDA_DISABLE_GRAPHS=1` 73.06, resident 106.83), and at 240K fixed captured read **48.06** vs shipped direct 58.34 (copy is larger than compute there; graph copy kernels make it worse).  So capturing graphs is not the route to the overlap win on this ROCm line.

**Conclusion / next:** the captured-graph correctness bug is fixed in scratch (cap-start fork) and the lossless proof is complete, but captured graphs cannot hide the copy on HIP 10.2 because H2D fills become GPU copy kernels.  The remaining path is the campaign's original fallback: fix **direct-dispatch** overlap (our stage uses HIP `copy_stream()` + cross-stream events; kv-stream uses direct ROCr/HSA async copies with host-polled ready/consumed flags + copier/publisher threads).  Scratch fork edits are reverted; no delivery patch changed.  Raw JSONL/logs: `results/diag-*.jsonl`, `results/logs/diag-*`; traces kept out of the repo.

## Direct-dispatch overlap fixed in scratch with direct HSA/SDMA async copies (2026-12-21, 261221.032)

With captured graphs ruled out for overlapping H2D on this ROCm line (261221.031), the direct path was changed in scratch to issue the KV stage fills through direct ROCr/HSA SDMA async copies (`hsa_amd_memory_async_copy_on_engine`, engine 0x1) instead of `cudaMemcpyAsync` on the HIP `copy_stream()`:

- scratch env switch `LLAMA_KV_STAGE_HSA=1`; direct path only (capture still disabled for the stage as shipped);
- fill waits for the target slot's previous reader by host-synchronising its existing `ev_consumed[slot]` HIP event, issues K+V HSA async copies with an `hsa_signal_t` batch, and the consumer's `begin` host-waits on that signal before launching the FA kernel (GPU keeps executing already-queued compute while the host waits);
- no delivery block/patch change; prototype saved as `wip/kv-window-parity/hsa-stage-scratch.patch` (scratch only — never apply to `patches/`); fork restored clean.

Matched frozen-sidecar Qwen3.6 Q4_K_M + DFlash2 n7, q8_0 KV, `-ncmoe 22`, 128 tok:

| depth / window | shipped direct (no HSA) | direct HSA (`LLAMA_KV_STAGE_HSA=1`) | resident `--kv-window 0` | hash (all identical) |
|---|---:|---:|---:|---|
| 96K / 90112 | 110.5 (earlier clean) / 113.26 HSA | **113.26** | 119.22 | `b8f6b90a9b72fff4` |
| 96K / 16384 (same prompt, larger spill) | **80.26** | **107.31** (+34 %) | **119.22** | `b8f6b90a9b72fff4` |
| 160K / 90112 | **73.06** (nograph) | **97.76** (+34 %) | **106.83** | `292bd77eaf8117c1` |
| 240K / 90112 | **61.94** (this run; earlier 58.34) | **84.82** (+37 % vs 61.94; +45 % vs 58.34) | **103.90** | `742b396ae616f9dd` |

The HSA path reproduces the resident greedy hash byte-for-byte at all three depths (including the matched 96K/window-16384 arm and the 240K shipped-hash control).  It closes most of the direct-copy exposure: at 240K the shipped direct arm reads ~62-58 t/s, HSA ~84.8 t/s, resident ~103.9 t/s, and kv-stream ~90.1 t/s (non-bit-exact).  At 160K HSA is ~97.8 vs resident 106.8; at 96K/w16k ~107.3 vs resident 119.2.

Limits / not yet validated: prototype is single-device only (per-device engine table exists, but no `-sm layer`/`-sm tensor` arm yet), no full gate ladder/KLD/MTP protocol yet, debug fill-rate census (`ev_t0/ev_t1`) is still HIP-copy-stream-timed and needs adapting if this is promoted, and the HSA path is env-gated scratch (not in `ENVIRONMENT.md`/`DIAGNOSTIC.md` or any patch).  Next: report to maintainer, then (if approved) turn the prototype into a block-0014 amendment with the normal gates (`gate-kv-residency.sh`, `gate-kv-window-split.sh`, `gate-prefill-logits.sh`, multi-device arms, etc.).  Raw JSONL: `results/diag-dflash*-hsa.jsonl`, `diag-dflash240-w90k-shipped-hash.jsonl`; logs under `results/logs/diag-*hsa*`.
