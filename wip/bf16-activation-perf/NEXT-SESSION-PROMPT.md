# Fresh-session prompt — continue the `wip/bf16-activation-perf/` campaign

You are continuing the `bf16-activation-perf` campaign in `/home/stew675/llama-cpp-rdna-boosts`
(delivery repo) and `~/llama.cpp` (experimental checkout). Read `AGENTS.md` first, then
`wip/bf16-activation-perf/README.md` and `wip/bf16-activation-perf/MEASUREMENTS.md` (especially §12-§14).

## State to start from

- Delivery repo: branch `main`; campaign records up to worklog `261228.026`.  Delivery
  `patches/`, `release.json` and block structure are UNCHANGED; do not edit them without explicit
  maintainer approval.
- Experimental code tree: `~/llama.cpp`, local branch `bf16-act-perf`, HEAD **`79f6f5e49`**
  (tree `85151ef025d8c54970f0f90fb93e72a9a4d0444f`), based on
  `dc4e2bfc47e7f04973a671be79248351f90dadfe` (r684).  Branch is local-only and NOT pushed.  Built in
  `~/llama.cpp/build-rocm` at `79f6f5e49`.
- **Backup patches** (restore if `~/llama.cpp` is missing or needs rebuilding):
  `wip/bf16-activation-perf/patches/0001-*.patch`..`0009-*.patch`.  Restore with:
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
              /home/stew675/llama-cpp-rdna-boosts/wip/bf16-activation-perf/patches/0009-*.patch
  ```
  Verify the tip tree is `85151ef025d8c54970f0f90fb93e72a9a4d0444f` before building; do not apply
  these patches to `rdna-boosts` delivery patches or push them until a measured win and maintainer
  approval.
- Campaign records: `wip/bf16-activation-perf/README.md` and `MEASUREMENTS.md`; update both as you
  work and add a `WORKLOG.md` entry (`261228.VVV` for the current date) at the end of a work unit.
  No new `TODO.md` items without asking the maintainer first; no delivery block/patches edits without
  explicit approval.

## Already implemented on `bf16-act-perf` (units 1-9)

Units 1-5 (`7a625fefe`, `5a354f4a3`, `337738db3`, `1144b89ab`, `0ae8d9dbd`) are summarised in
`MEASUREMENTS.md` §6-§10: native BF16 matmul result stores + MMVQ/MMVF fusions (exact MMB helpers
stay F32-only — do not blanket-relax; prior aperture fault), BF16-stream fused HC mixer/combine and
shared-expert gate fold, BF16 GDN decode fusions (q/k l2-norm pair, merged gate/beta, output
norm-gate), BF16 attention-gate MUL -> Q8_1 fusion, dense F32-weight + BF16-src1 MMVF, BF16
router+topk, chain-exact BF16 MoE weighted reduction, SHG HC fold, Q8 HC prefetch parity.

Units 6-8 (this session):
- Unit 6 `c1668145c` — chain-exact BF16 MoE down+reduction fold: `red_dst_step` serves BF16 streams
  (BF16 product roundings, F32 fused-add sum + BF16 store, or per-add under
  `GGML_CUDA_DISABLE_FUSED_ADDMUL=1`), removing the standalone MWR launch from single-token decode;
  the `x_scale_channel_dst` MUL-fold epilogue rounds the down result to BF16 before the router weight.
  `GGML_CUDA_MWR_BF16_DECLINE` now defaults off (`=1` restores the standalone MWR kernel for A/B);
  `GGML_CUDA_MWR_FOLD=0` disables the full fold.
- Unit 7 `a9dae9c3d` — BF16-qkv chunked GDN prefill on RDNA4: the chunked BF16 op widens exact BF16
  q/k/v rows into its F32 scratch (`gdn_cvt_bf16_f32_kernel`) and runs the existing KKT/scan path;
  other archs keep sequential BF16.  `GGML_CUDA_GDN_CHUNKED_BF16=0` restores sequential BF16.
- Unit 8 `e65bb29e9` — BF16-stream HC combine+norm prefill fusion: repeat-anchored matcher accepts
  BF16 streams and `hc_combine_norm_bf16` replays the BF16 roundings and the one-rounding
  `rms_norm_fused` gamma multiply; replaces repeat/mul/add/rms/mul launches, bit-identical to the
  unfused BF16 chain (`GGML_CUDA_DISABLE_HC_FUSION=1` A/B).
- Unit 9 `79f6f5e49` — exact INT8-WMMA routed MoE on BF16 streams: the RDNA4 `mkqk_*` path in
  `mmq-moe-kq-f16.cu` now reads BF16 `src1` and writes BF16 `dst`, replaying the unfused BF16 chain
  (gate/up rounded to BF16 before SwiGLU, output BF16); the stock `has_gate` BF16 epilogue in
  `mmq.cuh` is fixed to match; IQ/Q5_0/Q8_0 exact kernels and opt-in f16 arms stay F32-only and fall
  back to stock MMQ for BF16.  `mmq.cu` routes BF16 down and gate+up+GLU into the exact path
  (`f16=78 f16_glu=39` census per 30-token prompt).

## Current measurements (gfx1201, 1x R9700, `79f6f5e49`)

Qwen4-35B-A3B Q4_K_M (`llama-bench -p 512 -n 32 -r 2 -at f32,bf16`, model
`/llm/models/Qwen4/35B-A3B/Q4_K_M/Qwen4-35B-A3B-Q4_K_M-00001-of-00003.gguf`):

| arm | pp512 t/s | tg32 t/s |
|---|---:|---:|
| F32 default | 4069.50 ± 55.76 | 96.16 ± 1.93 |
| BF16 at units 6-8 (`e65bb29e9`) | 3625.60 ± 1.94 | 96.48 ± 2.28 |
| BF16 at unit 9 (`79f6f5e49`) | **3887.46 ± 191.98** | **96.29 ± 1.50** |

BF16 prefill is now ~98 % of F32 and decode ~parity (box jitter high on the combined run; standalone
`-p 512 -n 0 -r 2 -at bf16` read 3972.20 ± 15.78 t/s).  Same-build prefill A/B for unit 9:
3957 vs 3630 t/s (`GGML_CUDA_DISABLE_MOE_KQ_GEMM=1`) = **+9.0 %**; prefill profile total kernel time
249.05 -> **228.95 ms** (F32 224.44 ms), `mkqk_glu` 45.67 ms/78 + `mkqk_kernel` 24.19 ms/78
replacing stock `mul_mat_q` 61.53 + routed-compact 28.32 ms.  Earlier same-build A/Bs: GDN chunked
+4.4 % (`GGML_CUDA_GDN_CHUNKED_BF16=0`), HC combine-norm BF16 +6.1-6.8 % (`GGML_CUDA_DISABLE_HC_FUSION=1`).

Checks green on `79f6f5e49`:
- Qwen4 Q4_K_M BF16 greedy hashes: short 5-token prompt 88 chars `sha=21760620d4ab` unchanged; long
  9-token prompt 64 chars `sha=8410e4da2a58` and 30-token prompt 105 chars `sha=e0029f8efdf1`, both
  identical across `GGML_CUDA_DISABLE_MOE_KQ_GEMM=1`, `GGML_CUDA_DISABLE_MOE_MMQ_FUSION=1`, both
  together, and `GGML_CUDA_DISABLE_FUSED_ADDMUL=1` (chain-exact).  The multi-token prefill hashes
  changed from the pre-unit values (`09983a97bde5` / `5102c73b93a6`) because the old stock `has_gate`
  BF16 fusion rounded only once; the 5-token decode-band hash is unchanged.
- F32 coherence Qwen3.5-4B Q8_0 n24 seed 42: `111 chars sha=7e6229b260f6` on 1 GPU (`-sm layer`)
  and 3 GPUs (`0,1,2 -sm tensor`).
- GPU fault check clean (`scripts/check-gpu-faults.sh`).

## Next steps in priority order

1. **Remaining prefill gap (~2 % of F32) — profile with `llama-bench -p 512 -n 0 -r 1` and rank:**
   - F32/BF16-weight HC MMB GEMMs decline on BF16 activation (`mmb_supported_mm` rejects
     `bf16_io && !quant`; falls to cuBLAS ~20 ms vs ~10 ms on F32 in the profile), including
     `hc_gate_mix_i8` / `mmb_f32split` / `mmb_tiny_m_f32` shapes.  Extend those MMB paths to BF16
     activation/result with KLD evidence.  Do not blanket-relax the exact dense MMB F32 predicates
     (prior aperture fault); do not blanket-relax the i8/fp8/q80/iq4nl/q50/iq3s/kquant MMB helpers
     either (that crashed Qwen4 with an agent aperture fault at unit 1).
   - Remove the GDN BF16 scratch conversion (`gdn_cvt_bf16_f32_kernel` 3.56 ms) by templating the
     chunked KKT/scan q/k/v loads on input type (BF16 loads directly, half the bytes).
   - `dsv4_hc_pre<bf16>` 6.27 ms vs F32 3.69 ms and residual elementwise launches are smaller items.
2. **Decode:** now ~parity with F32 (`tg32` 96.29 vs 96.16 on the combined run); re-profile the
   current short-prompt tree to rank remaining `quantize_q8_1` / `quantize_mmq_q8_1` / elementwise
   launches if needed; do not re-open hc_mix_up_collapse_q8_exact as register pressure (it was
   missing prefetch, fixed).
3. **Then run the campaign gates before proposing any delivery fold:**
   - default F32: coherence Qwen3.5-4B `7e6229b260f6` (1 GPU + `-sm tensor`), canonical
     `scripts/gate-prefill-logits.sh` must stay `0.000000 / 100.000 %`, `validate-set.sh` only if
     patch artifacts change.
   - BF16: `test-backend-ops` MUL_MAT/MUL_MAT_ID BF16-result cases, `scripts/gate-prefill-logits.sh
     --candidate-env "LLAMA_ARG_ACT_TYPE=bf16"` within existing opt-in limits (r675 row mean KLD
     0.000783 / 98.696 %; limits 0.005 / 98.0 %), BF16 greedy text/MTP four-axis/acceptance on
     Qwen4, server `runme` shape (target + MTP draft both `act_type = bf16`, 0 declines),
     `llama-bench` matrix.
   - cross-arch: `ssh fingon` (gfx1100/RDNA3) and `ssh halo` (gfx1151/RDNA3.5) once stable.
4. If the campaign yields a measured win, fold into the owning blocks only after reporting findings
   and explicit maintainer approval.  Never create/renumber/move a block or edit `TODO.md` without
   asking first.  If BF16 still loses materially after full coverage, record evidence and decide
   with the maintainer whether to keep BF16 opt-in or decline it.

## Practical test hygiene

- Never run two GPU/model jobs concurrently on this box: Qwen4 30.6 GiB models OOM/fault a second
  arm.  Kill prior `llama-server`/`llama-cli` by PID before the next arm.
- Pin `HIP_VISIBLE_DEVICES=0` for one-card arms; use high ports 18038/18039 for standalone servers;
  `ROCBLAS_USE_HIPBLASLT=0` on fresh-process A/B; use interleaved repeats (`-r 2..3`) — box jitter
  is high on single runs.
- `llama-cli` needs `--single-turn` (+ `--no-display-prompt` for scripted output); no `-lv` for
  text/hash arms; `-lv 4` for censuses.  Extract text hashes with
  `/home/stew675/llama-cpp-rdna-boosts/scripts/extract-generated.py LOG`.
- Build incrementally in `~/llama.cpp`: `~/bin/build-llama-rocm` or
  `cmake --build build-rocm --target llama-cli llama-bench -j 16`.
- Model paths: Qwen4 Q4_K_M `/llm/models/Qwen4/35B-A3B/Q4_K_M/Qwen4-35B-A3B-Q4_K_M-00001-of-00003.gguf`
  (fits 1 R9700); Qwen3.5-4B Q8_0 `/llm/models/Qwen3.5/4B/Q8_0/Qwen3.5-4B-Q8_0.gguf` is the quick
  control.
- If a GPU fault occurs: check `scripts/check-gpu-faults.sh` / journal and remove stray `gpucore.*`
  files from the working tree before committing.
- Campaign code is on local `~/llama.cpp` branch `bf16-act-perf`; keep it backed up as a patch under
  `wip/bf16-activation-perf/patches/` when you commit a new unit.  Do not push `~/llama.cpp`; only
  the delivery repo is pushed, and only docs/campaign records unless the maintainer approves a
  delivery change.
