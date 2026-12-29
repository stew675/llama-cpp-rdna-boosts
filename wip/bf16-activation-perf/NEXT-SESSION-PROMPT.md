# Fresh-session prompt — continue the `wip/bf16-activation-perf/` campaign

You are continuing the `bf16-activation-perf` campaign in `/home/stew675/llama-cpp-rdna-boosts`
(delivery repo) and `~/llama.cpp` (experimental checkout). Read `AGENTS.md` first, then
`wip/bf16-activation-perf/README.md` and `wip/bf16-activation-perf/MEASUREMENTS.md` (especially §14-§16).

## State to start from

- Delivery repo: branch `main`; campaign records up to worklog `261228.028` (HEAD `10181ce4`).
  Delivery `patches/`, `release.json` and block structure are UNCHANGED; do not edit them without
  explicit maintainer approval.
- Experimental code tree: `~/llama.cpp`, local branch `bf16-act-perf`, HEAD **`5738cc49a`**
  (tree `eb9a64ed3564225511442341eea7b30c6963988c`), based on
  `dc4e2bfc47e7f04973a671be79248351f90dadfe` (r684).  Branch is local-only and NOT pushed.  Built in
  `~/llama.cpp/build-rocm` at `5738cc49a`.
- **Backup patches** (restore if `~/llama.cpp` is missing or needs rebuilding):
  `wip/bf16-activation-perf/patches/0001-*.patch`..`0011-*.patch`.  Restore with:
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
              /home/stew675/llama-cpp-rdna-boosts/wip/bf16-activation-perf/patches/0011-*.patch
  ```
  Verify the tip tree is `eb9a64ed3564225511442341eea7b30c6963988c` before building; do not apply
  these patches to `rdna-boosts` delivery patches or push them until a measured win and maintainer
  approval.
- Campaign records: `wip/bf16-activation-perf/README.md` and `MEASUREMENTS.md`; update both as you
  work and add a `WORKLOG.md` entry (`261228.VVV` for the current date) at the end of a work unit.
  No new `TODO.md` items without asking the maintainer first; no delivery block/patches edits without
  explicit approval.

## Already implemented on `bf16-act-perf` (units 1-11)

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

## Current measurements (gfx1201, 1x R9700, `5738cc49a`)

Qwen4-35B-A3B Q4_K_M (`llama-bench -p 512 -n 32 -r 2 -at f32,bf16`, model
`/llm/models/Qwen4/35B-A3B/Q4_K_M/Qwen4-35B-A3B-Q4_K_M-00001-of-00003.gguf`):

| arm | pp512 t/s | tg32 t/s |
|---|---:|---:|
| F32 default | 4128.06 ± 25.29 | 96.64 ± 1.40 |
| BF16 at unit 10 (`17febca51`) | 4081.75 ± 78.76 | 96.44 ± 1.55 |
| BF16 at unit 11 (`5738cc49a`) | prefill profile **216.42 ms** vs F32 224.44 ms | ~parity |

BF16 prefill is now slightly faster than F32 in kernel time; decode ~parity.  Same-build A/Bs:
unit 9 +9.0% (`GGML_CUDA_DISABLE_MOE_KQ_GEMM=1`), unit 10 +1.4%
(`GGML_CUDA_MMB_F32SPLIT=0 GGML_CUDA_MMB_TINY_M=0`), unit 11 +1.3%
(`GGML_CUDA_GDN_CHUNKED_BF16_CVT=1`).

Checks green on `5738cc49a`:
- Qwen4 Q4_K_M BF16 greedy hashes: short 5-token prompt 88 chars `sha=21760620d4ab`; long 9-token
  prompt 64 chars `sha=8410e4da2a58`; 30-token prompt 105 chars `sha=e0029f8efdf1`; ~100-token
  multi-chunk prompt 68 chars `sha=cd26420a68b2` (identical with `GGML_CUDA_GDN_CHUNKED_BF16_CVT=1`).
  The long/30-token hashes are identical across `GGML_CUDA_DISABLE_MOE_KQ_GEMM=1`,
  `GGML_CUDA_DISABLE_MOE_MMQ_FUSION=1`, both together, and `GGML_CUDA_DISABLE_FUSED_ADDMUL=1`
  (chain-exact); the short decode-band hash is unchanged.
- F32 coherence Qwen3.5-4B Q8_0 n24 seed 42: `111 chars sha=7e6229b260f6` on 1 GPU (`-sm layer`)
  and 3 GPUs (`0,1,2 -sm tensor`).
- GPU fault check clean (`scripts/check-gpu-faults.sh`).

## Next task — BF16 `hc_gate_mix` path, then campaign promotion gates

### Phase 1 — extend `hc_gate_mix` to the BF16 activation stream (then record a checkpoint)

Remaining BF16 prefill item: under BF16 the HC gate MUL_MAT + DSV4_HC_PRE fusion declines, adding an
extra `dsv4_hc_pre<bf16>` (~2.6 ms in the prefill profile) and leaving the gate on stock Q8_0 MMQ.

Relevant code:
- `hyperconn.cu` `ggml_cuda_hc_gate_mix_try_fuse` (~line 1319):
  - path (a) closed unfused mix chain calls `ggml_cuda_hc_gate_mix(ctx, w, lo, ma.xn, ma.dst, ...)`;
  - path (b) explicit `MUL_MAT -> RESHAPE(view) -> GGML_OP_DSV4_HC_PRE` requires
    `pre->type == GGML_TYPE_F32` today, then calls `ggml_cuda_hc_gate_mix(ctx, w, lo, xn, (ggml_tensor *) pre,
    hc, scale, 0.0f)`.  Under BF16 `pre`/`lo`/`xn` are BF16 streams (`DSV4_HC_PRE` output is BF16), so the
    fusion declines and both `DSV4_HC_PRE` instances run.
- `mmb.cu` `ggml_cuda_hc_gate_mix` (~line 8779):
  - rejects `lo->type != GGML_TYPE_F32` at the head; requires `xn_f32_live`
    (`!xn_bf16_only && xn->type == F32`) for the RDNA4 exact `wtype <= 1` (`Q8_0`/`IQ4_NL`) path;
  - `hc_gate_mix_i8_kernel<4,WTYPE>` takes `const float * XnF32` and quantizes `lo` (F32) with
    `mmb_q80_quant_act_kernel` into exact per-32 Q8_1; `hc_gate_mix_kernel<HC,WTYPE,XN_BF16>` already
    has the `XN_BF16` template branch reading `uint16_t * Xn16` and rounds the gate accumulator with
    `mmb_f2bf` before `sigmoid`.
- `dsv4-hc.cu` `dsv4_hc_pre_cuda<nv_bfloat16>` (and `dsv4_hc_pre<gated, T=nv_bfloat16, ...>`): the
  reference unfused BF16 chain — BF16 gate/weights/x widened to F32, `sigmoid` in F32, explicitly
  rounded mul/add (`dsv4_mul_rn` / `dsv4_add_rn`, non-FMA) per stream, scale, then BF16 store.

What to implement / verify:
- Admit BF16 `lo`/`xn`/output in `ggml_cuda_hc_gate_mix` and the try-fuse path (b) (and path (a) if
  it reaches BF16), with chain-exact BF16 rounding: the gate MUL_MAT result is BF16 (round once),
  sigmoid in F32, stream products/adds rounded exactly as the unfused BF16 `dsv4_hc_pre` chain,
  output BF16.  Keep the exact Q8_0/IQ4_NL INT8-WMMA gate path (quantize BF16 activation with the
  same exact Q8_1 rule as stock `quantize_mmq_q8_1`; see `mkqk_quantize_q8_1_kernel` for the BF16
  widening pattern).
- Preserve F32 behavior bit-identically; keep the existing non-RDNA4 / non-RDNA3 and non-Q8_0/IQ4_NL
  fallbacks; do not blanket-relax exact MMB predicates or the i8/fp8/q80/iq4nl/q50/iq3s/kquant MMB
  helpers (prior aperture fault).
- Add an A/B kill switch (e.g. `LLAMA_HC_GATEMIX_BF16=0`) so the fused and `LLAMA_HC_GATEMIX=0`
  unfused chains can be compared; verify greedy-text identity against the unfused BF16 chain
  (`LLAMA_HC_GATEMIX=0`) and record the profile delta (expect ~2-4 ms / extra `dsv4_hc_pre` gone and
  gate Q8_0 MMQ launch gone; confirm with `rocprofv3 --kernel-trace` and `-lv 4` census if added).
- Check F32 coherence `7e6229b260f6` (1 GPU `-sm layer`, 3 GPU `0,1,2 -sm tensor`), BF16 hashes
  (short `21760620d4ab`, long `8410e4da2a58`, 30-token `e0029f8efdf1`, ~100-token `cd26420a68b2` —
  note the BF16 multi-token hashes may move if the fusion changes summation/rounding ordering; it
  MUST be bit-identical to the unfused BF16 chain and the movement recorded), and GPU fault check.
- Commit the unit on `bf16-act-perf`, export the next backup patch (`0012-*.patch`), update
  `MEASUREMENTS.md` §17, `README.md`, `NEXT-SESSION-PROMPT.md`, `WORKLOG.md` (`261228.VVV`), and push
  only the delivery repo's campaign records (delivery `patches/` unchanged, no block edits).

### Phase 2 — campaign promotion gates (after the tuning checkpoint)

Once the tuning checkpoint is committed and recorded, run the promotion gates (report findings and
wait for maintainer approval before any delivery fold — never edit `patches/`, `release.json`, block
structure, or `TODO.md` without explicit approval):
- Default F32: coherence Qwen3.5-4B `7e6229b260f6` (1 GPU + `-sm tensor`); canonical
  `scripts/gate-prefill-logits.sh` must stay `0.000000 / 100.000 %`; `validate-set.sh` only if
  patch artifacts change (they should not for campaign code).
- BF16: `test-backend-ops` MUL_MAT/MUL_MAT_ID BF16-result cases; `scripts/gate-prefill-logits.sh
  --candidate-env "LLAMA_ARG_ACT_TYPE=bf16"` within existing opt-in limits (r675 row mean KLD
  0.000783 / 98.696 %; limits 0.005 / 98.0 %); BF16 greedy text; MTP four-axis/acceptance on Qwen4;
  server `runme` shape (target + MTP draft both `act_type = bf16`, 0 declines); `llama-bench` matrix.
- Cross-arch: `ssh fingon` (gfx1100/RDNA3) and `ssh halo` (gfx1151/RDNA3.5) once stable.
- Confirm `scripts/check-gpu-faults.sh` clean and `git status` clean in both repos.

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
