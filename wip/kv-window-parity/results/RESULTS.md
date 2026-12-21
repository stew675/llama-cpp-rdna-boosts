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
