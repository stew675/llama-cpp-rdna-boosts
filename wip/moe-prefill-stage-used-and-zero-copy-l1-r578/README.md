# wip/moe-prefill-stage-used-and-zero-copy-l1-r578

> **Rebased onto `v20-6a72ead81-r589` (`origin/main` `a683a26d`; delivery tip `9bb833378`, tree `02583055faddabba762c6cfd6025ef18a80206bc`).**  Standalone: both `0001` and `0002` were regenerated (hunk line numbers only; every `+`/`-` and context line is byte-identical; they absorb the `r586`/`r589` `moe-expert-cache.cu` and `mmq.cu` line drift).  `0001` + `0002` apply on clean `r589` with `git apply --check --whitespace=error`, 0 offsets / 0 fuzz, and in the full open-PR stack.  The silicon numbers below were measured on `r578` and were not re-run on `r589`.
> Build and GPU verification ran on Windows 11 WDDM (AMD Adrenalin 26.12.1, ROCm 10.0, 1x & 2x Radeon AI PRO R9700 `gfx1201`).
> Linux ROCm 10.2 delivery gates: **not run (no Linux host)**.

Two independent, fail-soft prefill optimizations for host-resident MoE models on discrete ROCm/CUDA GPUs (with `-cmoe` and `-lme auto` / explicit MoE cache):

## Patches & Target Fold Blocks

1. **`0001-ggml-cuda-whole-table-used-expert-prefill-staging.patch`** (`MOE_PREFILL_STAGE_USED=1` default, `=0` kill switch; fold block `0008`, `moe-expert-cache.cu` `+294`):
   - Eliminates the 2.8x-3.2x prefill fragmentation cliff when `stage_buffer` declines or falls back to the serial per-expert `copy_experts` loop (`ggml-backend.cpp:4305`).
   - Hooks the existing `moe_cache_prefill_stream` seam (zero changes to `ggml-backend.cpp`) to stage all used experts for the entire table in one coalesced `stage_span_fill` pass (automatically inheriting `#580` `stage_span_fill_parallel` `qd=8` when stacked) plus one `moe_cache_stage_kernel` launch, GPU-side 512 B finite-head MMQ guard across all `n_experts` slots (`unused_tail_runs` telemetry), and **0 MiB** extra staging VRAM.
2. **`0002-ggml-cuda-prefill-zero-copy-l1-mmq-and-mmb.patch`** (`MOE_PREFILL_ZERO_COPY_L1=1` default, `=0` kill switch; fold blocks `0006`/`0008`/`0011`, 13 files `+1212/-257`):
   - Avoids redundant L1-arena -> staging-table D2D copies during prefill by letting routed GEMM kernels read L1-resident hot experts directly from `t.arena` via 64-bit `size_t` byte offsets while reading non-L1 experts from `dst`.
   - Wired across all 4 RDNA4 default routed MMQ paths (`mmq-moe-kq-f16.cu` `mkqi_*`/`mkqk_*`/`mkqf_*`, `mmq-moe-kq.cu` `mkq_moe_q45k_kernel`, `mmq.cuh` `mul_mat_q_routed_compact`, and `mul_mat_q` including stream-K and fused gate+up) **and** `mmb.cu` (`mmb_routed_kernel` / `mmb_routed_glu_kernel`).
   - Uses two stream-private device snapshot buffers mirroring `prs_dev` vs `gprs_dev`: `t.l1_prs_copy` on `copy_stream` for `moe_cache_stage_table` (with forced `order_event` synchronization on update) and `t.l1_prs_compute` on `compute_stream` for `moe_cache_stage_used_table` / `moe_cache_gather_host`, eliminating cross-stream write/read races.
   - Atomic-guarded invalidation on `moe_cache_prefill_stream` entry, post-`ggml_cuda_pool_alloc` L1 resolution/re-verification across every routed consumer path (including `mmq-moe-kq-f16.cu`, `mul_mat_q_routed_compact`, stream-K `tmp_fixup.alloc()`, and `mmb.cu`, with `count_hit=false` on re-verifies for strict 1:1 `zc_hits == arena_copies_skipped` telemetry), lazy materialization on any non-L1-aware consumer or arena mutation, and split-end retirement.
   - 512 B MMQ tail over-read safety proven on both `t.arena` (every allocation path pads `+ min(expert_bytes, 512)` zeroed bytes) and `dst` (`moe_cache_gather_zero_heads_kernel` / `moe_cache_zero_l1_heads_kernel`).
   - *Static-verification note*: the stream-K `tmp_fixup.alloc()` re-verification arm mirrors the silicon-verified compact-path re-verification and compiled cleanly across all 3 RDNA architectures, but is statically verified only (not exercised at runtime on the RDNA test matrix because no `gfx11`/`gfx12` MMQ configs select stream-K).

## Verification (Adrenalin 26.12.1, Windows 11, ROCm 10.0, 4-PR Stack + PR-B v2)

| Check | Revision Measured | Result |
|---|---|---|
| Patch hygiene & `git apply --check --whitespace=error` (`r578` clean + 4-PR stack) | Rev 4 final | **PASS** (0 CR / 0 BOM / pure ASCII) |
| Windows HIP Release build (`gfx1201`) | Rev 4 final | **PASS** (0 errors, 0 new warnings) |
| 3-arch HIP compile (`gfx1100;gfx1151;gfx1201`) | Rev 2 (30/30) + Rev 3 (15/15) + Rev 4 touched TUs (9/9) | **PASS** |
| `test-backend-ops -o MUL_MAT_ID` (`ROCm0`) | Rev 4 final | **PASS (`1617/1617`)** |
| `MOE_EXPERT_CACHE_SELFTEST=1 test-backend-ops -o ADD` (`ROCm0`) | Rev 4 final | **PASS (`B1/B2/B3=PASS`, `180/180`)** |
| `GGML_CUDA_MOE_KQ_GEMM_CHECK=1` (`q4_K`, `q5_K`) | Rev 2 + Rev 3 (`mmq-moe-kq.cu` unchanged in Rev 4) | **PASS (`0` mismatches)** |
| `GGML_CUDA_MOE_KQ_F16=1` smoke (`ROCm0`) | Rev 4 final | **PASS** (`PP 208.09 t/s`, SHA `d1ae571254607052`, `564/564` 1:1 `zc_hits==skipped`) |
| `-np 2` concurrent prefill/decode smoke (`ROCm0`) | Rev 4 final | **PASS** (`0` errors, `705/705` 1:1 `zc_hits==skipped`) |
| 1x R9700 `Qwen3.8-Flash-Next IQ3_S` (3-rep bench Rev 2; 1-rep bit-exact regression Rev 3 & Rev 4) | Rev 2 / Rev 4 | No-MTP PP `90.20` -> `106.91` (`+18.5%`, `0001`) -> **`135.23 t/s` (`+49.9%`)**, **`221.0 GiB`** D2D saved, PeakWS **`-7.85 GiB`**; MTP PP `86.94` -> **`131.71 t/s` (`+51.5%`)**, TG `35.45` -> **`37.42 t/s` (`+5.6%`)**, **`212.2 GiB`** D2D saved, PeakWS **`-7.80 GiB`**; **100% bit-exact** (`4a07c0a1bce773ce`, `materialized=0`, `1128/1128` 1:1) |
| 2x R9700 `Qwen3.8-Flash-Next Q4_K_M` (~111 GiB, `-sm layer`) | Rev 2 (3-rep bench) / Rev 3 (bit-exact + logprob) | MTP PP `116.70` -> **`199.31 t/s` (`+70.8%`, peak `265.59 t/s` [`+84.3%`])**, eliminating the `-43%` MTP prefill cliff; **`407.4 GiB`** (MTP) / **`430.4 GiB`** (No-MTP) D2D saved; PeakWS **`-4.98 / -7.28 GiB`**; Rev 3 `ZERO_COPY_L1=1` vs `=0` **100% bit-exact** across No-MTP & MTP (`used_experts=86,355`, `0.000000` diff across all 48 top-3 logprobs on `tok[0..15]`, SHA `7f3b1aca6b8a83f6`, `1:1 zc_hits==skipped`, `materialized=0`, consistent with eliminating the single-buffer cross-stream race) |
| Linux ROCm 10.2 delivery gates | -- | **not run (no Linux host)** |
