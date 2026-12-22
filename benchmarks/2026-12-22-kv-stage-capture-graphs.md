# The KV stage's first fill must not run inside a graph capture (block 0016, r592, issue #603)

**Date:** 2026-12-22.  **Box:** one Radeon AI PRO R9700 (gfx1201), ROCm 10.2.0-gfx120X, `HIP_VISIBLE_DEVICES=0`.
**Model:** `/llm/models/Qwen3.8/27B/GSQ-RCO-IQ3_S/Qwen3.8-27B-GSQ-RCO-IQ3_S-mtp.gguf` (Qwen3.8-27B, 16 attention
layers, embedded MTP head).  **Server:** the reporter's command, minus the `-m` path:

```
llama-server -m <model> -c 98304 -np 1 -ngl 99 -fa on \
  -ctk q8_0 -ctv q8_0 -ctkd q8_0 -ctvd q8_0 --kv-window 12288 \
  --jinja --spec-type draft-mtp --spec-draft-n-max 4 --reasoning-budget 2000 -b 2048 -ub 512
```

**Prompt:** a repeated English paragraph sized to 16 139 tokens (`/chat/completions`, `temperature 0`, `seed 42`,
64 generated tokens, `ROCBLAS_USE_HIPBLASLT=0` on every fresh-process arm).  This lands the prompt end at 16 135 cells,
just below the spill threshold `12288 + 4 MiB / 1088 B = 16 143` cells: the first decode graph is captured before the
ring exists, and the ring is created by the next batch.  A second prompt (41 222 tokens) and a third below the
threshold (13 562 tokens) are the deep and no-spill controls.

## Root cause (issue #603)

1. `ggml_cuda_kv_stage_graphs_declined()` returned `g_kv_stage_staged`, which is set only at the END of the first
   successful fill.  The window where the ring exists but has not filled yet was therefore allowed to capture.
2. `ggml_cuda_graph_check_compability()` was skipped for a reused graph (`cgraph->uid == graph->uid`), so a shape first
   seen while the stage was not live was not re-checked after the slide created the ring.
3. The first fill then ran inside the capture.  `ggml_cuda_kv_stage_ring_resize()` calls `cudaDeviceSynchronize()`,
   `ggml_cuda_device_malloc()` and `cudaFree()`, and a dirty mirror refresh synchronises and copies synchronously.
   On the reporter's RX 9070 the device allocation failed inside the capture (`the KV stage ring cannot allocate
   16.00 MiB ...`), the capture was left in an error state, and the next kernel launch aborted with
   `ROCm error: operation failed due to a previous error during capture`.  On this R9700's ROCm 10.2 relaxed capture
   tolerates the calls (the run completed), but the pre-fix log shows the fill inside the capture
   (`capturing graph (n_tokens=5)` followed by `stage fill` lines for layers 1..15), and the captured stage path is the
   lossy one r587 documented: the pre-fix greedy text differed from the stage-off reference on this shape.

## Fix (block 0016, rebased onto r591's tree)

* `ggml_cuda_kv_stage_graph_would_stage(cgraph)` declines capture AHEAD of the first fill for a graph whose
  MMA/native-band `FLASH_ATTN_EXT` node would enter the stage on a live ring.  The node predicate is
  `ggml_cuda_flash_attn_ext_stage_eligible()` (`fattn.cu`), mirroring the launcher: MMA family, native-read width band,
  a native-capable K/V type and a K/V pair this build compiled.
* `ggml_cuda_graph_kv_stage_declines(cgraph)` is evaluated on the `graph_reused` path too.  It is O(1) when no
  windowed KV is declared (`g_kv_stage_any` false) and after the first fill (`graphs_declined` true), so the common
  paths pay nothing.
* `ggml_cuda_kv_stage_begin()` and `ggml_cuda_kv_stage_fill()` refuse a capture and latch `g_kv_stage_capture_hit`, so a
  capture that still reaches the stage reads the region in place and the next `graph_compute` runs direct.

## Results (all arms sequential, fresh server per arm, `ROCBLAS_USE_HIPBLASLT=0`)

| arm | prompt | pre-fix (r590 binary) | r592 (stage on) | r592 `LLAMA_KV_STAGE=0` | text (64 tokens) |
|---|---:|---:|---:|---:|---|
| spill appears on the second decode (the reporter's shape) | 16 139 | 72.95 t/s, `sha=437db28b47e597a3` | **75.99 t/s**, `sha=471e297ac15797a9` | 77.07 t/s, `sha=471e297ac15797a9` | r592 == stage-off; pre-fix **differs** |
| deep spill | 41 222 | 71.95 t/s, `sha=8eb3f4851deee804` | 71.55 t/s, `sha=8eb3f4851deee804` | 56.17 t/s, `sha=8eb3f4851deee804` | all equal; stage is +27 % over off |
| no spill (below the 4 MiB unit threshold) | 13 562 | 100.68 t/s, `sha=5567f64e08e1d8d7` | 100.81 t/s, `sha=5567f64e08e1d8d7` | n/a | equal; capture/replay census unchanged (`direct=68 replay=75 capture=4 properties_changed=2`) |

The pre-fix binary is `~/.cache/before603-bin` (the r590 build); the r592 binary is tree
`95406a8cf31e0ece3912127f07a806b54a41866f` (derived tip `7ff751287`).  The 16 139-token arm is the regression proof:
the buggy captured fill changed the greedy text (`437db...` vs the stage-off `471e...`), while the fixed build
reproduces the stage-off text.  The deep arm is unchanged in rate and text, and the no-spill arm keeps its graph replay.
The r592 run keeps one captured graph (`capture=1`, the pre-ring graph) and 174 direct computes, with the stage HSA
fills direct and `faults 0`.

## Gates on tree `95406a8cf31e0ece3912127f07a806b54a41866f`

* `scripts/gate-kv-residency.sh --window-only --no-faults`: PASS.  Stage `sref == shsa == ship` `865b41ce941e`, both
  stage arms `staged N>0`, `faults 0`, default logs `KV stage copies on HSA SDMA engine 0x2 (available 0x3)`, kill
  switch does not.  Window `wref == wres == wspill` `be904e86f248`, `wspill` 16 mapping flips and 64 MiB host-backed;
  `wselftest` PASS.
* `scripts/gate-graph-replay-width.sh`: PASS.  `w16` 1200 tokens 669.4 t/s aggregate, 14 captures at 9..16; `w8` 0
  captures at 9..16; delivery default `d16 == d8` (`483 chars sha=30cf5875d710`, identical census); pre-fill arm
  captures 21 / 0; GPU faults clean.
* `scripts/validate-set.sh`: PASS.  Applied tree `95406a8cf31e0ece3912127f07a806b54a41866f`; 21/21 strict apply;
  rung reconciliation 0 unexplained / 0 new vs v20-6a72ead81-r591; closure 3/32; hub-header churn 0; credit OK.
* `scripts/check-shlib-symbols.sh`: 16/16.  `check-gen-docs.sh`: ok.  Whole-set `all` build: `~/bin/build-llama-rocm` rc 0.

**Not measured here:** the reporter's own RX 9070 abort (the 16 GB card is emulated with `gpu-ballast --leave-free 16`
on the R9700; the pre-fix binary tolerated the sync+alloc on this driver), and the gfx1100/gfx1151 arms.  The fix is
architecture-independent: the capture decision and the fill guard are the same on every backend, and the node predicate
uses the launcher's own family/width/pair rules.

**Record:** `WORKLOG.md` 261222.009; `patches/README.md` 261222.009; `INVARIANTS.md` r592; `CONTRIBUTORS.md` issue #603;
block `0016` (commit message r592 paragraph); release `v20-6a72ead81-r592`.
