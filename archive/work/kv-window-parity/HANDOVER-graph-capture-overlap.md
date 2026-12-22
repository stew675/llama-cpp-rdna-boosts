# Handover prompt — fix `--kv-window` stage graph-capture correctness / overlap

You are continuing the `wip/kv-window-parity` campaign in `/home/stew675/llama-cpp-rdna-boosts` on `main`.
Read `AGENTS.md`, `INVARIANTS.md` where relevant, `wip/kv-window-parity/README.md`,
`wip/kv-window-parity/results/RESULTS.md` (sections from 261221.029 and .030), and `WORKLOG.md` entries
`261221.029`, `261221.030` first.  Do not repeat the earlier work; pick up at the correctness bug below.

## Where this stands

- The delivery `--kv-window` stage is supposed to hide its host->device spill fill behind compute.  A matched
  240K A/B on the frozen sidecar showed it does **not** in the shipped path:
  - resident `--kv-window 0`: **103.90 t/s** (27.6 ms/step)
  - `--kv-window 90112` (stage on): **58.34 t/s** (49.1 ms/step), transfer **1.484 GiB/step**
  - `--kv-stream --kv-resident-mib 1024`: **90.13 t/s** (33.2 ms/step), transfer **1.406 GiB/step**
  - So `kv-stream` is NOT transferring less: its 5.3 % lower bytes exactly match its slightly larger resident
    budget (1024 MiB / 98,560 tokens vs 935 MiB / 90,112 cells).  Its compute kernel is also slower than stock:
    at 160K, kv-stream all-resident (`--kv-resident-mib 2800`) reads 83.90 t/s vs resident 106.83 t/s.
    Its win is **hiding the copy**; our stage exposes ~73 % of its 29.4 ms/step fill at 240K.
- **Root cause found:** after the first fill the stage deliberately turns off CUDA/HIP graph capture
  (`ggml_cuda_kv_stage_graphs_declined()` in `ggml/src/ggml-cuda/ggml-cuda.cu`; comment says a 27B dense 63K
  measurement made replay slower because in-graph cross-stream event nodes cost ~0.3 ms/KV layer).  On this
  41-block hybrid MoE model that is not free: `graphs reused` is 6 with the stage vs 39-40 resident/kv-stream.
  A 68K-depth/window-4096 `rocprofv3` trace showed kernels busy only 61 % of the generation window, H2D copy
  busy 95.7 ms, overlap only 49.2 ms (51.4 % of copy hidden); each 0.60 ms K/V fill has ~half in kernel-idle
  gaps.  Direct dispatch alone costs ~9 % on resident (`GGML_CUDA_DISABLE_GRAPHS=1` 160K: 96.93 vs 106.83 t/s);
  the rest is the staged direct-dispatch/event/copy interaction.
- **The overlap itself works when the graph is captured.**  A temporary, scratch-only fork edit (an env
  `LLAMA_KV_STAGE_GRAPH=1` bypassing `ggml_cuda_kv_stage_graphs_declined()`; **already reverted** — the fork
  `~/llama.cpp` is clean at r585/`287fb4495`, do not expect the env to exist) measured:
  - 96K: 89.91-110.50 t/s shipped/default spread -> **120.94 t/s** captured
  - 160K: ~73-80 -> **103.17 t/s** captured (resident 106.83)
  - 240K: **58.34 -> 94.21 t/s** captured (resident 103.90, kv-stream 90.13)
  So captured stage hides the transfer and even beats `kv-stream` at 240K.
- **BLOCKER: the captured-graph stage is currently NOT lossless.**  It changes greedy output vs the shipped
  path/resident: at 96K default hash `b8f6b90a9b72fff4` vs captured `4dad5b9415a82525`; at 160K captured hash
  `5358c6163c565a32` vs resident nograph `292bd77eaf8117c1`, with different text_len/draft acceptance
  (240K captured text_len 530 vs shipped 590, draft 280/86 vs 297/83).  Quality first: **this path cannot be
  shipped or called a fix until it reproduces the shipped output bit-for-bit.**

## Goal for this session

1. **Find and fix the captured-graph correctness bug** in the KV stage path (or prove the mismatch is a DFlash
   graph interaction distinct from the KV stage).  Then the stage can run with graphs enabled losslessly.
2. If captured stage is fixed, verify losslessness and overlap, then decide with the maintainer how to carry it
   (stage graph-capture enablement in block `0014`; any delivery change requires reporting findings first and
   the normal gates/approval).  Do not silently change delivery defaults or create/renumber blocks.
3. If captured graphs cannot be made lossless, fix the direct-dispatch overlap instead (stage currently uses
   HIP `copy_stream()` + cross-stream `cudaEventRecord`/`cudaStreamWaitEvent` in `ggml_cuda_kv_stage_fill/begin/end`;
   `kv-stream` uses direct ROCr/HSA async copies on engine 0x1 + host-polled ready/consumed flags + copier/
   publisher threads).  On this box only SDMA engine 0x1 exists (forcing kv-stream to `GGML_CUDA_COPY_ENGINE_SDMA=1`
   gives identical 90.24 t/s), so a second physical engine is not the explanation.

## First experiments to isolate the correctness bug

- Inspect `ggml_cuda_kv_stage_capture_begin/close` (around `ggml-cuda.cu:5334+`), the `ready_in_cap`/`consumed_in_cap`
  logic in `ggml_cuda_kv_stage_begin/fill`, and how `g_kv_stage_pending`/ring slots/`ev_ready`/`ev_consumed`
  behave on replay.  Suspects: a slot event/wait skipped in the captured graph, graph-capture wrap fill/layer-0
  ordering, `n_stage`/`ready_rows` baked at capture vs slide, or a DFlash draft/target-feature graph-capture
  interaction rather than the KV data itself.
- Temporarily re-add the scratch-only `LLAMA_KV_STAGE_GRAPH=1` override in `~/llama.cpp` (revert after testing;
  never put the env in `patches/`).  Compare captured vs direct with the **same greedy prompt** and the new
  `text_sha256` field in `wip/kv-window-parity/tools/depth_bench.py` (add `--spec-type draft-dflash` config).
  Isolate: (a) disable draft graph capture while keeping target capture if a supported env allows it
  (`GGML_CUDA_DISABLE_VERIFY_GRAPHS=1`, `GGML_CUDA_GRAPH_MAX_TOKENS=8`, etc.), (b) test with no speculator or
  embedded MTP at a depth where the decode kernel is the native/stage-capable one (at shallow depth Qwen3.6 +
  no-spec may pick `flash_attn_tile`, which ignores the stage — trace kernel names before trusting), (c) use
  `LLAMA_KV_STAGE_VERIFY=1` for mirror-vs-region verification (not a rate arm), and `GGML_CUDA_GRAPH_TRACE=1`
  to see whether captured graphs replay (`direct/replay/capture/properties_changed` counters).
- A `rocprofv3` trace recipe that worked: server with Q4_K_M + DFlash, `--kv-window 4096`, depth ~68,492;
  `rocprofv3 --kernel-trace --memory-copy-trace -f csv -o /tmp/trace -- llama-server ...`; kernel/stream CSV
  timestamps are ns; generation starts at the first `flash_attn_ext_f16<256, 256, 8, 8, ..., true>` kernel.
  Trace CSVs are not committed; rerun if needed.  Keep `rocprofv3` off rate arms.

## Environment / test protocol (mandatory)

- **Frozen heat-map sidecar** for every Qwen3.6 MoE arm:
  `MOE_EXPERT_HEATMAP=load MOE_EXPERT_HEATMAP_DIR=/home/stew675/.cache/kv-parity-heatmap`
  (sha256 `6a24b9ae3b3a6d59098cf0dd1559ce6e4cb1a3c96fe7e08e1fdb57c83d74962f`, chmod 0444).
  `MOE_EXPERT_HEATMAP=load` alone does not freeze against other processes.
- **Never use `GGML_CUDA_FA_STAGE_PROBE=1` or `-lv` on a rate arm** — the probe distorted 96K from 110.5 to
  87.6 t/s and caused a fake step-pause.  `LLAMA_KV_STAGE_DEBUG=1` with `-lv 4` is for census only.
- Keep the same speculator across a comparison (Q4_K_M embedded MTP n3 39.6 t/s vs DFlash2 n7 58.3 at 240K
  under the same window).  Q4_K_M + DFlash2 Q8_0 local config:
  `-m /llm/models/Qwen3.6/35B-A3B/Q4_K_M/Qwen3.6-35B-A3B-UD-Q4_K_M.gguf --jinja -ngl 99 -fa on -b 2048 -ub 512
  -c 262144 -t 12 -ctk q8_0 -ctv q8_0 -ncmoe 22 --fit off --kv-window 90112 --spec-type draft-dflash
  -md /llm/models/Qwen3.6/35B-A3B/Qwen3.6-35B-A3B-DFlash2-Q8_0.gguf -ngld 99 -ctkd q8_0 -ctvd q8_0
  --spec-draft-n-max 7`.
- Harness: `wip/kv-window-parity/tools/depth_bench.py` (now records `text_sha256`); the 240K frozen-sidecar
  matched numbers are in `results/RESULTS.md` 261221.029; graph-capture results in 261221.030.  `--kv-stream`
  scratch build is `/home/stew675/llama-kvs/build-rocm-kvs` (r583 + PR #598 six patches + local CPU wrapper +
  scratch-only `LLAMA_KV_STREAM_STATS=1`; never merge).
- Build delivery: `cd ~/llama.cpp && ~/bin/build-llama-rocm` (ready build dir `build-rocm`, incremental target
  `cmake --build build-rocm --target llama-server -j 14`).  `HIP_VISIBLE_DEVICES=0`, no parallel benchmarks,
  timeout every long run.  `llama-cli` always `--single-turn --no-display-prompt`.
- The maintainer's Q4 `runme` has two config issues already reported (261221.028): `--kv-window 9112` (likely
  missing zero for 90112) and `-ncmoe 48 -lme mirror` hosting all 40 layers' experts (Q4 fits GPU; `-ncmoe 0`
  raised 240K runme decode 48.2 -> 55.1 t/s).  Do not silently edit the runme.
- Quality first: `--kv-window` must stay lossless/byte-identical to resident; no numeric change to chase rate.
  Do not adopt `--kv-stream` as the long-context path; use it only as reference.  No new block/promotion/
  renumbering or release change without asking the maintainer first.  Report findings before shipping.
  If a finding is fixable in the change, fix it; no new TODO items without approval.  Stop and ask for
  judgement calls.  Record work in `WORKLOG.md` (next entry `261221.031` if still 2026-12-21) and update
  `wip/kv-window-parity/results/RESULTS.md`; docs-only changes need no gate, delivery patch changes do.
