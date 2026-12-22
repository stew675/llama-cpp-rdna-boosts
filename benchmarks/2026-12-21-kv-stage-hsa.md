# KV stage direct HSA/SDMA async-copy fill (block 0014, r587)

**Date:** 2026-12-21.  **Box:** one Radeon AI PRO R9700 (gfx1201), ROCm 10.2.0-gfx120X, `HIP_VISIBLE_DEVICES=0`.
**Model:** `/llm/models/Qwen3.6/35B-A3B/Q4_K_M/Qwen3.6-35B-A3B-UD-Q4_K_M.gguf` + DFlash2
`/llm/models/Qwen3.6/35B-A3B/Qwen3.6-35B-A3B-DFlash2-Q8_0.gguf`.  **KV:** q8_0 K/V, `-fa on -b 2048 -ub 512 -c 262144 -t 12
-ncmoe 22 --fit off`.  **Speculator:** `--spec-type draft-dflash --spec-draft-n-max 7`, 128 generated tokens.
**Heat map:** frozen read-only sidecar `Qwen3.6-35B-A3B-UD-Q4_K_M.moe-heatmap`
(`sha256 6a24b9ae3b3a6d59098cf0dd1559ce6e4cb1a3c96fe7e08e1fdb57c83d74962f`) loaded with
`MOE_EXPERT_HEATMAP=load MOE_EXPERT_HEATMAP_DIR=/home/stew675/.cache/kv-parity-heatmap`.
**Harness:** `archive/work/kv-window-parity/tools/depth_bench.py`, one fresh server per arm, frozen prompt `/tmp/kv-longtext.txt`,
depth-growing request.  Raw JSONL/logs under `archive/work/kv-window-parity/results/` (`diag-dflash*-hsa*`, `diag-*-shipped*`).

## Why: the stage's copy was exposed, and graph capture could not hide it

The r421 stage used HIP `copy_stream()` `cudaMemcpyAsync` + cross-stream HIP events.  At 240K/`--kv-window 90112` the
shipped stage read 58-62 t/s against 103.9 resident; the debug census measures 1.484 GiB transfer per step at 54.2 GB/s
under load = 29.4 ms/step copy against 27.6 ms/step resident compute, and only ~27 % was hidden.

Allowing HIP graph capture for the stage looked much faster in the earlier `261221.030` diagnostic (96K 120.94, 160K
103.17, 240K 94.21 t/s) but was **not lossless**: greedy hashes changed (`b8f6…` -> `4dad…` at 96K, `292b…` -> `5358…`
at 160K).  The correctness bug was that the first fill of every capture chunk skipped its consumed-slot wait
(`consumed_in_cap` cleared at `capture_begin`), so the copy stream was never forked into the capture until later fills.
Fixing that with a capture-start event (`ev_cap_start` recorded after `BeginCapture`, waited by the first fill) makes the
captured path byte-identical to resident at 96K/160K/240K — **but then it is not faster**.  `rocprofv3` shows why: HIP
graph capture lowers every H2D `cudaMemcpyAsync` fill into a GPU `__amd_rocclr_copyBuffer` **kernel** on the compute
streams (120 on stream 2 + 56 on stream 3 in generation at 70K/window 4096; 0.604 ms each), while direct execution
issues real H2D MEMORY_COPY events on the copy stream.  A manual `hipGraphAddMemcpyNode1D` probe is lowered the same
way.  Lossless captured rates were 73.6 t/s at 160K and 48-50 t/s at 240K (slower than direct shipped); the captured
graph route was dropped.

## What ships (r587): direct ROCr/HSA SDMA async copies

`ggml_cuda_kv_stage_fill` on Linux HIP now uses the ROCr copy engine interface directly:

- resolve the GPU/cpu HSA agents and an SDMA engine (`hsa_amd_memory_copy_engine_status`); on this box the mask is
  `0x3` and the code selects the highest engine `0x2`;
- the slot's previous reader is ordered by host `cudaEventSynchronize` of its existing consumed event (outside a
  capture, so the compute stream keeps executing already-queued layers);
- K and V are submitted with `hsa_amd_memory_async_copy_on_engine` as one batch on a per-slot `hsa_signal_t` (guard +
  one count per copy); the consumer's `ggml_cuda_kv_stage_begin` host-waits the signal to 0 before launching the FA
  kernel;
- `LLAMA_KV_STAGE_HSA=0` restores the pre-r587 HIP copy-stream path byte-for-byte; if the HSA agents/engine cannot be
  resolved the stage logs one WARN and falls back to the HIP path.  Non-Linux/non-HIP builds compile the old path only.
- Captured graphs remain declined for the staged stage, as shipped.

## Results (matched, frozen sidecar; all hashes equal the shipped/resident arm)

| depth / window | shipped stage | HSA stage (default) | resident `--kv-window 0` | text hash |
|---|---:|---:|---:|---|
| 96K / 90112 | 110.5 clean | **113.26** | 119.22 | `b8f6b90a9b72fff4` |
| 96K / 16384 | 80.26 | **107.06** (kill switch 79.14) | 119.22 | `b8f6b90a9b72fff4` |
| 160K / 90112 | 73.06 | **97.76** | 106.83 | `292bd77eaf8117c1` |
| 240K / 90112 | 61.94 (earlier 58.34) | **84.82** | 103.90 | `742b396ae616f9dd` |

The 96K/16384 arm uses the same 96K prompt with a smaller window to enlarge the spill at fixed prefill cost: shipped
80.26 -> HSA 107.06 t/s (+33 %), still below resident 119.22.  At 240K HSA is 84.82 t/s against 61.94 shipped (+37 %)
and 84.82 against 90.13 for the non-bit-exact kv-stream reference (resident 103.90).  The remaining gap to resident is
the portion of the fill still exposed at the host wait / pipeline boundary; it is not a numeric trade — all arms are
byte-identical.

## Multi-host validation closeout (2026-12-22)

Tree `ec4b49712c861298375e5a5d4556868c08fc94c1` / tip `e1c8ee3d4` on all three hosts, ROCm 10.2.0, strict apply
and whole-set build rc 0 on each.

| host / arch | model notes | stage arms | HSA engine / staged | other gates |
|---|---|---|---|---|
| `soar` 3×gfx1201 | Qwen3.6 UD-Q4_K_M 70K/4096 q8_0 | 3-dev `-sm layer` hash `040c67f10773`; 2-dev `-sm layer` `865b41ce941e`; `-sm tensor` row-split declines | dev0/1/2 `0x2` avail `0x3`; 3-dev staged `191/192`, `255/256`, `191/192`; 2-dev `319/320`; faults 0 | `gate-kv-residency.sh` full PASS (window/stage/pool/pstale/multi-device pool; single-dev stage `865b41ce941e`, engine `0x2`/`0x3`, staged `639/640`); `gate-kv-window-split.sh` PASS; prefill-logit `0.000000 / 100.000 %`; `gate-state-pipe.sh` PASS; shlib 16/16 |
| `halo` gfx1151 | Qwen3.6 Q4_K_M non-UD (UD absent) | `gate-kv-residency.sh --window-only` PASS; hash `865b41ce941e` | `0x1` avail `0x1`; staged `919/920`; faults 0 | window hash `be904e86f248`; `wselftest0` PASS hold-off (documented gfx1151); prefill-logit `0.000571 / 98.892 %`; shlib 16/16; forced HSA-unavailable fallback (engine mask 0) logs one WARN and uses HIP path, same hash/staged/faults 0 |
| `fingon` gfx1100 | stage Qwen3.6 UD-Q4_K_M; window `MODEL_WIN` substituted Qwen3.8-27B-UD-Q4_K_M (4B/Q8_0 absent) | `gate-kv-residency.sh --window-only` PASS after gate fix; hash `865b41ce941e` | `0x2` avail `0x3`; staged `919/920`; faults 0 | window hash `2eef5f75fb9d`; `wselftest0` PASS hold-off (measured gfx1100); prefill-logit NOT RUNNABLE (no recorded base); shlib 16/16 |

**RDNA3_0 reachability and `-sm tensor` notes.** On gfx1100 the default shape's decode FA kernel is TILE (which
ignores `fattn_kv_stage_t`) and prefill uses MMA_F16 with an F16 arena copy (`use_native=false`), so the stage
RING is `0.00 MiB` / `staged 0 of 0` and no HSA engine is resolved until the existing
`GGML_CUDA_FA_STAGE_MAX_MB=1` cap keeps prefill on the native MMA read; `scripts/gate-kv-residency.sh` now pins
that cap on gfx1100-1103 only for the three stage arms, and the stage arms read one text, log the HSA engine on
the default arm only, stage `919/920`, and report faults 0. On `soar` 3-device `-sm tensor`, `-ncmoe 22` is refused
at load because the host-expert split axis is degenerate over 3 devices (512 columns / 256 granularity leaves
device 2 with zero share); the row-split arms were therefore run with `-ncmoe 0` (all hashes `040c67f10773`),
and 2-device `-sm tensor` ran at `-ncmoe 22` (all hashes `865b41ce941e`). Both show
`KV stage is declined under a row-split KV`, `staged 0 of 0`, and the in-place spill equal to the resident
`--kv-window 0` arm. The gate's measured `SELFTEST_HOLD_VACUOUS_ARCHS` default is now `gfx1151 gfx1100 gfx1201`.

## Verification

- `scripts/gate-kv-residency.sh` (new **stage arms** in the window section, added with this amendment): `sref`
  (`LLAMA_KV_STAGE=0`) == `shsa` (default) == `ship` (`LLAMA_KV_STAGE_HSA=0`) on Qwen3.6 Q4_K_M, q8_0 KV, 70K prompt,
  `--kv-window 4096`; both stage arms show `staged N>0` and `faults 0`, default logs the HSA engine, kill switch does
  not.  Window/pool arms: single-device PASS; multi-device pool arms FAIL only because this box has one R9700 (the
  iGPU is filtered), so they were owed at r587; `wselftest0` PASSes hold-off on gfx1201's driver (at r587 time
  it needed `SELFTEST_HOLD_VACUOUS_ARCHS=gfx1201`; gfx1100 and gfx1201 are now in the measured default list).
- `scripts/gate-prefill-logits.sh` **0.000017 / 99.922 %** (same as base); `scripts/gate-state-pipe.sh` PASS.
- Manual llama-cli 70K/`--kv-window 4096` arms `LLAMA_KV_STAGE=0`, default and `LLAMA_KV_STAGE_HSA=0`: one text
  `96 chars sha=21855420f42b` (n24); debug census on default logs `device 0: KV stage copies on HSA SDMA engine 0x2
  (available 0x3)`, `staged 79 of 80`, `faults 0`.
- `scripts/validate-set.sh` PASS (strict 21/21, tree `ec4b49712c861298375e5a5d4556868c08fc94c1`, rung 0 unexplained,
  closure 3 within ratchet 32), `check-shlib-symbols.sh` 16/16, `check-gen-docs.sh` OK, `check-windows-portability.sh`
  OK.
- **Multi-host validation (2026-12-22; tree `ec4b49712c861298375e5a5d4556868c08fc94c1` / tip `e1c8ee3d4`, all
  three hosts ROCm 10.2, build rc 0):** `soar` 3×gfx1201, `halo` gfx1151, `fingon` gfx1100.  All stage arms
  lossless, faults 0, GPU journals clean; details in *Multi-host validation closeout* below.  The per-device HSA
  state and the stage's layer-split support are now validated on 2 and 3 devices; no multi-host HSA arm remains
  owed.  A delivery-reachability note does remain for RDNA3_0: the stage is unreachable under the default env
  there (TILE decode ignores it; prefill MMA stages F16), so the gate pins the existing
  `GGML_CUDA_FA_STAGE_MAX_MB=1` cap on gfx1100-1103 so prefill stays native and the HSA fill path is exercised.
