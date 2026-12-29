> **ARCHIVED (2026-12-28, r685):** this campaign was promoted and released in `v20-96585a55b-r685`;
> see [`RESOLUTION.md`](RESOLUTION.md) for the outcome, fold placement, gate evidence and residual `TODO` #507-#509.
> The prompt below is preserved as the historical campaign handoff.

# Fresh-session prompt — continue the `wip/bf16-activation-perf/` campaign

You are continuing the `bf16-activation-perf` campaign in `/home/stew675/llama-cpp-rdna-boosts`
(delivery repo) and `~/llama.cpp` (experimental checkout). Read `AGENTS.md` first, then
`wip/bf16-activation-perf/README.md` and `wip/bf16-activation-perf/MEASUREMENTS.md` (especially §14-§18).

## State to start from

- Delivery repo: branch `main`; campaign records up to worklog `261228.030`.  Delivery `patches/`,
  `release.json` and block structure are UNCHANGED; do not edit them without explicit maintainer approval.
- Experimental code tree: `~/llama.cpp`, local branch `bf16-act-perf`, HEAD **`2bd12ba70`**
  (tree `68f5d36a941e9de31a7c35dd5c8220807ea049e1`), based on
  `dc4e2bfc47e7f04973a671be79248351f90dadfe` (r684).  Branch is local-only and NOT pushed.  Built in
  `~/llama.cpp/build-rocm` at `2bd12ba70`.
- **Backup patches** (restore if `~/llama.cpp` is missing or needs rebuilding):
  `wip/bf16-activation-perf/patches/0001-*.patch`..`0013-*.patch`.  Restore with:
  ```bash
  cd ~/llama.cpp && git checkout -b bf16-act-perf dc4e2bfc4 \
    && git am /home/stew675/llama-cpp-rdna-boosts/wip/bf16-activation-perf/patches/0001-*.patch \
              /home/stew675/llama-cpp-rdna-boosts/wip/bf16-activation-perf/patches/0002-*.patch \
              /home/stew675/llama-cpp-rdna-boosts/wip/bf16-activation-perf/patches/0003-*.patch \
              /home/stew675/llama-cpp-rdna-boosts/wip/bf16-activation-perf/patches/0004-*.patch \
              /home/stew675/llama-cpp-rdna-boosts/wip/bf16-activation-perf/patches/0005-*.patch \
              /home/stew675/llama-cpp-rdna-boosts/wip/bf16-activation-perf/patches/0006-*.patch \
              /home/stew675/llama-cpp-rdna-boosts/wip/bf16-activation-perf/patches/0007-*.patch \
              /home/stew675/llama-cpp-rdna-boosts/wip/bf16-activation-perf/patches/0008-*.patch \
              /home/stew675/llama-cpp-rdna-boosts/wip/bf16-activation-perf/patches/0009-*.patch \
              /home/stew675/llama-cpp-rdna-boosts/wip/bf16-activation-perf/patches/0010-*.patch \
              /home/stew675/llama-cpp-rdna-boosts/wip/bf16-activation-perf/patches/0011-*.patch \
              /home/stew675/llama-cpp-rdna-boosts/wip/bf16-activation-perf/patches/0012-*.patch \
              /home/stew675/llama-cpp-rdna-boosts/wip/bf16-activation-perf/patches/0013-*.patch
  ```
  Verify the tip tree is `68f5d36a941e9de31a7c35dd5c8220807ea049e1` before building; do not apply
  these patches to `rdna-boosts` delivery patches or push them until a measured win and maintainer
  approval.
- Campaign records: `wip/bf16-activation-perf/README.md` and `MEASUREMENTS.md`; update both as you
  work and add a `WORKLOG.md` entry (`261228.VVV` for the current date, or roll over per AGENTS.md
  if the date has turned) at the end of a work unit.  No new `TODO.md` items without asking the
  maintainer first; no delivery block/patches edits without explicit approval.

## Already implemented on `bf16-act-perf` (units 1-13)

Units 1-5 (`7a625fefe`, `5a354f4a3`, `337738db3`, `1144b89ab`, `0ae8d9dbd`) are summarised in
`MEASUREMENTS.md` §6-§10: native BF16 matmul result stores + MMVQ/MMVF fusions (exact MMB helpers
stay F32-only — do not blanket-relax; prior aperture fault), BF16-stream fused HC mixer/combine and
shared-expert gate fold, BF16 GDN decode fusions (q/k l2-norm pair, merged gate/beta, output
norm-gate), BF16 attention-gate MUL -> Q8_1 fusion, dense F32-weight + BF16-src1 MMVF, BF16
router+topk, chain-exact BF16 MoE weighted reduction, SHG HC fold, Q8 HC prefetch parity.

Units 6-8 (`c1668145c`, `a9dae9c3d`, `e65bb29e9`) are in §11-§13:
- Unit 6 — chain-exact BF16 MoE down+reduction fold (`red_dst_step` serves BF16 streams; the
  `x_scale_channel_dst` MUL-fold epilogue rounds the down result to BF16 before the router weight;
  `GGML_CUDA_MWR_BF16_DECLINE` defaults off, `GGML_CUDA_MWR_FOLD=0` disables the full fold).
- Unit 7 — BF16-qkv chunked GDN prefill on RDNA4 (was via exact BF16->F32 scratch widening;
  `GGML_CUDA_GDN_CHUNKED_BF16=0` restored sequential BF16).
- Unit 8 — BF16-stream HC combine+norm prefill fusion (`hc_combine_norm_bf16`, repeat-anchored,
  chain-exact; `GGML_CUDA_DISABLE_HC_FUSION=1` disables).

Units 9-11 are in §14-§16:
- Unit 9 `79f6f5e49` — exact INT8-WMMA routed MoE on BF16 streams: the RDNA4 `mkqk_*` path in
  `mmq-moe-kq-f16.cu` reads BF16 `src1` and writes BF16 `dst`, replaying the unfused BF16 chain
  (gate/up rounded to BF16 before SwiGLU, output BF16); the stock `has_gate` BF16 epilogue in
  `mmq.cuh` is fixed to match; IQ/Q5_0/Q8_0 exact kernels and opt-in f16 arms stay F32-only and fall
  back to stock MMQ for BF16.  `mmq.cu` routes BF16 down and gate+up+GLU into the exact path
  (`f16=78 f16_glu=39` census per 30-token prompt).
- Unit 10 `17febca51` — F32-weight MMB tiny-M/f32-split on BF16 activations: `mmb_supported_mm`
  admits `src0 F32 / src1 BF16 / dst F32` for `mmb_f32split` (router M=256) and `mmb_tiny_m_f32`
  (shared-expert gate M=1); the split tile widens BF16 B loads exactly to float and the tiny-M
  kernel reuses its `XBF16` path.  Replaces the cuBLAS fallback (MT64x64x16 11.31 ms ->
  mmb_f32split 5.63 ms; F32 1.93 -> BF16 0.86 ms).
- Unit 11 `5738cc49a` — BF16 GDN q/k/v read directly in the RDNA4 chunked KKT/scan kernels: native
  bf16 fragment loaders, direct `uint4` scan prefetch, strides from the BF16 tensor; removes
  `gdn_cvt_bf16_f32_kernel` (3.56 ms).  16-byte alignment/stride fallback keeps the cvt path;
  `GGML_CUDA_GDN_CHUNKED_BF16_CVT=1` forces it for A/B (hash-identical).

Unit 12 `150312776` is in §17:
- Chain-exact BF16 `hc_gate_mix` fusion: `hyperconn.cu` admits a BF16 `pre` in path (b)
  (`MUL_MAT -> RESHAPE -> DSV4_HC_PRE`); `mmb.cu` adds `mmb_q80_quant_act_bf16_kernel` (exact per-32
  Q8_1 widening of BF16 `lo`, matching stock `quantize_mmq_q8_1` for BF16 `src1`) and an `XN_BF16`
  branch in `hc_gate_mix_i8_kernel` (gate accumulator rounded to BF16 before sigmoid, BF16 `xn` read
  directly, non-FMA per-stream mul/add/scale, BF16 store).  Admitted only on the exact IQ4_NL/Q8_0
  INT8-WMMA path (RDNA3/4); F32 behavior untouched; BF16 hc-gate weights (`wtype 2`) still decline.
  `LLAMA_HC_GATEMIX_BF16=0` restores the unfused BF16 chain for A/B (default on); `-lv 4` census
  adds `bf16_stream=` (`bf16_stream=40, i8_exact=40` Q8_0 gates per pass on Qwen4).
  Prefill profile net **-1.88 ms** over the two-pass profile (~0.94 ms/pp512 pass); interleaved
  `llama-bench -p 512 -n 0 -r 2 -at bf16` A/B three rounds avg **+0.85 %**.

Unit 13 `2bd12ba70` is in §18:
- Gate fix caught by Phase 2 `test-backend-ops -o MUL_MAT_ID`: `ggml_cuda_mul_mat_id_needs_sync()` now
  gates its few-row-MMQ and MMF branches on `dst->type == GGML_TYPE_F32` exactly as the dispatch does;
  an F16/F32 expert table with a BF16 result no longer trips the sort/scatter sync assert.
  `MUL_MAT_ID` **1805/1805**, `MUL_MAT` **4126/4126**.

## Current measurements and Phase 2 gate results (gfx1201, 1x R9700, `2bd12ba70`)

Qwen4-35B-A3B Q4_K_M `llama-bench -p 512 -n 32 -r 2 -at f32,bf16`:
F32 pp512 **4155.87 ± 29.22** / tg32 **96.46 ± 1.60** t/s;
BF16 pp512 **4196.89 ± 11.77** (+1.0 %) / tg32 **97.86 ± 0.86** (+1.45 %) t/s.
Qwen3.5-4B Q8_0 `-p 512 -n 64 -r 2 -at f32,bf16`:
F32 pp512 **9111.81 ± 524.47** / tg64 **107.79 ± 0.72**;
BF16 pp512 **8489.60 ± 207.09** (93.2 %) / tg64 **105.31 ± 0.05** (97.7 %).

Promotion gates PASS on gfx1201 (details in `MEASUREMENTS.md` §18):
- default F32 canonical `gate-prefill-logits.sh` **0.000000 / 100.000 %**;
- BF16 `--candidate-env "LLAMA_ARG_ACT_TYPE=bf16"` **0.000866 / 98.833 %** (limits 0.005 / 98.0;
  r675 opt-in row 0.000783 / 98.696 %);
- F32 coherence Qwen3.5-4B Q8_0 n24 seed 42 `111 chars sha=7e6229b260f6` on 1 GPU (`-sm layer`) and
  3 GPUs (`0,1,2 -sm tensor`);
- Qwen4 Q4_K_M BF16 greedy hashes: short 88 `21760620d4ab`, long 64 `09983a97bde5` (`8410e4da2a58`
  under `GGML_CUDA_DISABLE_FUSED_ADDMUL=1`), 600-token multi-chunk 51 `54c4744ca136`, identical
  across default / `LLAMA_HC_GATEMIX=0` / `LLAMA_HC_GATEMIX_BF16=0`;
- MTP four-axis on Qwen4 Q4_K_M BF16 + external `mtp-Qwen4-35B-A3B-Q4_0.gguf` (`--spec-draft-n-max 7`,
  `-n 2000`): `none == draft-mtp` byte-identical on all four axes R/P/C/K
  (`9f20550520db` / `5d7c8e4f5ae0` / `d76b20260d9b` / `a36b056175c4`), generation >= none on all four;
  prose `-lv 4` acceptance **0.55495 (707/1274)**, both target and draft log `act_type = bf16`,
  0 declines;
- server shape (Q4_K_M + mtp head, `--spec-type draft-mtp --spec-draft-n-max 2`, ctx 8192, q8_0 KV,
  port 18038): two `resolve_act_type: act_type = bf16` lines, **0 declines**; short prompt decode
  149.16 t/s acceptance 0.86022, 4001-token prompt-eval 4125.05 t/s, output identical to F32
  (` Paris. The capital of Germany is Berlin...`, long ` The`);
- **finding to report / decide**: on that short-prompt server+MTP arm BF16 is prefill -3.6 % and
  MTP decode **-11.4 %** vs F32 (4125.05 vs 4279.10 t/s; 149.16 vs 168.39 t/s) despite identical
  acceptance (0.86022) and output.  The original Qwen4 GSQ-RCO-IQ3_S directory is absent in local
  `/llm/models/Qwen4`; Q4_K_M + external MTP head was used instead.

## Next task — finish cross-arch and decide with the maintainer

1. **Cross-arch** (owed from this checkpoint; the campaign series applies cleanly to `dc4e2bfc4`
   and produces tree `68f5d36a941e9de31a7c35dd5c8220807ea049e1` on both hosts, but the cold rebuild
   was not completed in-session — remote `~/llama.cpp` was restored to `rdna-boosts`, so redo the
   branch/apply/build safely without leaving the remote checkout dirty):
   - `ssh fingon` (gfx1100 / RDNA3): Qwen3.5 9B Q8_0 (or Qwen4 GSQ-RCO-IQ3_S, available on fingon)
     hashes/coherence, BF16 forced-mode arms and `llama-bench -p 512 -n 32 -r 2 -at f32,bf16`;
   - `ssh halo` (gfx1151 / RDNA3.5): Qwen3.5 4B Q8_0 (available there) and/or Qwen4 GSQ-RCO-IQ3_S
     hashes/coherence, BF16 arms and `llama-bench`.
   To build fast, apply 0001-0013 on a branch/worktree with the same absolute path as an existing
   build dir (ccache keys on the path) or use the remote `~/llama.cpp` `build-rocm` incremental
   (remember to restore remote `~/llama.cpp` to `rdna-boosts` clean afterwards).  Check
   `scripts/check-gpu-faults.sh` and `git status` clean in both repos before committing records.
2. **Report findings to the maintainer and wait for approval** before any delivery fold.  Do not
   edit delivery `patches/`, `release.json`, block structure or `TODO.md` without explicit approval.
   Findings to surface: (a) the BF16 server-MTP short-arm decode -11.4 % / prefill -3.6 % vs F32
   above (plain `llama-bench` is at/above F32); (b) remaining BF16-weight (`wtype 2`) HC gates stay
   on the cuBLAS/DSV4_HC_PRE path by design; (c) cross-arch results; (d) numeric evidence (F32
   0.000000 / 100 %, BF16 0.000866 / 98.833 %, op matrices 4126/4126 + 1805/1805).
3. If approved to fold: ask which existing blocks own the campaign lines (`0000`/`0003`/`0006`/`0007`/
   `0010`/`0012`/`0013`/`0014` per README §7), update records/environment/diagnostic docs, and run
   the normal release/re-cut gates; no new block without explicit approval.

## Practical test hygiene

- Never run two GPU/model jobs concurrently on this box: Qwen4 30.6 GiB models OOM/fault a second
  arm.  Kill prior `llama-server`/`llama-cli` by PID before the next arm.
- Pin `HIP_VISIBLE_DEVICES=0` for one-card arms; use high ports `18038`/`18039` for standalone
  servers; `ROCBLAS_USE_HIPBLASLT=0` on fresh-process A/B; use interleaved repeats (`-r 2..3`) —
  box jitter is high on single runs.
- `llama-cli` needs `--single-turn` (+ `--no-display-prompt` for scripted output); no `-lv` for
  text/hash arms; `-lv 4` for censuses.  Extract text hashes with
  `/home/stew675/llama-cpp-rdna-boosts/scripts/extract-generated.py LOG`.
- Build incrementally in `~/llama.cpp`: `~/bin/build-llama-rocm` or
  `cmake --build build-rocm --target llama-cli llama-bench -j 16`.
- Model paths (local): Qwen4 Q4_K_M
  `/llm/models/Qwen4/35B-A3B/Q4_K_M/Qwen4-35B-A3B-Q4_K_M-00001-of-00003.gguf` (+
  `mtp-Qwen4-35B-A3B-Q4_0.gguf`); Qwen3.5-4B Q8_0
  `/llm/models/Qwen3.5/4B/Q8_0/Qwen3.5-4B-Q8_0.gguf`; Qwen3.8-27B Q8_0
  `/llm/models/Qwen3.8/27B/Q8_0/Qwen3.8-27B-Q8_0.gguf`.
- If a GPU fault occurs: check `scripts/check-gpu-faults.sh` / journal and remove stray
  `gpucore.*` files before committing.
