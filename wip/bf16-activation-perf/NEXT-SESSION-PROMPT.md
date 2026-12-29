# Fresh-session prompt — continue the `wip/bf16-activation-perf/` campaign

You are continuing the `bf16-activation-perf` campaign in `/home/stew675/llama-cpp-rdna-boosts`
(delivery repo) and `~/llama.cpp` (experimental checkout). Read `AGENTS.md` first, then
`wip/bf16-activation-perf/README.md` and `wip/bf16-activation-perf/MEASUREMENTS.md` (especially §8 and §9).

## State to start from

- Delivery repo: branch `main`, latest handoff commit records worklog `261228.023` (delivery
  `patches/`, `release.json` and block structure are UNCHANGED; do not edit them without explicit
  maintainer approval).
- Experimental code tree: `~/llama.cpp`, local branch `bf16-act-perf`, HEAD **`1144b89ab`**, based on
  `dc4e2bfc47e7f04973a671be79248351f90dadfe` (r684, tree `f4c5770791f208be505f9009efb1f0f67ad87397`).
  Branch is local-only and NOT pushed. It is built in `~/llama.cpp/build-rocm` at `0ae8d9dbd`
  (tree `dfd361f19170acfa7847f994e15671da6871fd49`).
- **Backup patches** (if `~/llama.cpp` is missing or needs rebuilding):
  `wip/bf16-activation-perf/patches/0001-*.patch` (commit `7a625fefe`),
  `wip/bf16-activation-perf/patches/0002-*.patch` (commit `5a354f4a3`),
  `wip/bf16-activation-perf/patches/0003-*.patch` (commit `337738db3`) and
  `wip/bf16-activation-perf/patches/0004-*.patch` (commit `1144b89ab`) and
  `wip/bf16-activation-perf/patches/0005-*.patch` (commit `0ae8d9dbd`). Restore with:
  ```bash
  cd ~/llama.cpp && git checkout -b bf16-act-perf dc4e2bfc4 \
    && git am /home/stew675/llama-cpp-rdna-boosts/wip/bf16-activation-perf/patches/0001-*.patch \
              /home/stew675/llama-cpp-rdna-boosts/wip/bf16-activation-perf/patches/0002-*.patch \
              /home/stew675/llama-cpp-rdna-boosts/wip/bf16-activation-perf/patches/0003-*.patch \
              /home/stew675/llama-cpp-rdna-boosts/wip/bf16-activation-perf/patches/0004-*.patch \
              /home/stew675/llama-cpp-rdna-boosts/wip/bf16-activation-perf/patches/0005-*.patch
  ```
  Verify the resulting tip has tree `dfd361f19170acfa7847f994e15671da6871fd49` before building; do not apply these patches
  to `rdna-boosts` delivery patches or push them until a measured win and maintainer approval.
- Campaign records: `wip/bf16-activation-perf/README.md` and `MEASUREMENTS.md`; update both as you
  work and add a `WORKLOG.md` entry (`261228.VVV` for the current date) at the end of a work unit.
  No new `TODO.md` items without asking the maintainer first; no delivery block/patches edits without
  explicit approval.

## Already implemented on `bf16-act-perf` (`7a625fefe` + `5a354f4a3` + `337738db3` + `1144b89ab`)

Unit 1 (`7a625fefe`):
- Removed the per-matmul F32-temp wrapper for routes with native BF16 result support; TQ/cuBLAS/MMF/
  F32-weight MMB still fall back to the wrapper.
- Native BF16 destination stores in MMVQ dense (`mul_mat_vec_q_ksplit` variants/cat2/router and
  non-ksplit `mul_mat_vec_q`), `mul_mat_vec_q_moe`, MMQ tile/routed-compact/stream-k fixup, MMVF
  (`mul_mat_vec_f`/`_vb`), `mmid` skipped-slot zeroing and MMQ mmid helper writes.
- BF16 support in MMVQ/MMVF fusions: typed `x_bias` (F32/BF16), typed `dst_gate`/`shared_dst`/`cat_dst`
  stores, BF16 `src1`/result accepted by `ggml_cuda_should_fuse_mul_mat_vec_q/_f` and BF16 MMVQ/MMVF
  in `ggml_cuda_should_fuse_mul_mat`. MMQ/MMQ-few fusions remain F32-only.
- Generic quantized MMB dense tile accepts BF16 `src1` directly as `xhp` and BF16 `dst` via
  `Dh`/`store_f32=false`.
- Exact MMB helpers (fp8/i8/q80/iq4nl/q50/iq3s/kquant) remain F32-only — do NOT blanket-relax their
  `src1/dst` F32 checks again; that caused a Qwen4 Q4_K_M GPU aperture fault.
- Norm→Q8_1 producer fusion guarded to F32 norm output.

Unit 2 (`5a354f4a3`):
- `ggml_hc_mix` / `ggml_hc_combine` (`ggml.c`) now accept BF16 streams and return BF16; F32 path
  unchanged. CPU `supports_op` rejects BF16 HC ops.
- qwen4exp BF16-stream fused HC mixer/combine: capability probes in `src/models/qwen4exp.cpp`
  (`hc_mix_stream_supported` / `hc_combine_stream_supported`), views use the result type row size.
- `hc-mix.cu`: templated BF16-stream kernels replay the unfused chain's per-op BF16 roundings:
  - BF16-weight path: `hc_mix_rms_gamma_quant`, `hc_mix_combine_rms_gamma`, `hc_mix_bf16_down_inject`,
    `hc_mix_bf16_up_collapse{,_2}`, `hc_combine_kernel`.
  - Q8_0/Q6_K exact path: `hc_mix_combine_rms_gamma_q8`, `hc_mix_down_dots_exact`,
    `hc_mix_quant_v_exact`, `hc_mix_up_collapse_q8_exact`; plus a dedicated
    `ggml_cuda_op_hc_mix_q8_bf16` for exact Qwen4/Flash-Next shapes (hc 4, low rank 256/320, nt<=8,
    RDNA3/4 exact dots) with combine+mix fusion and Q8_1 epilogue.
  - `ggml-cuda.cu` supports_op admits BF16-stream HC_MIX only for BF16 weights or those exact
    Q8/Q6_K shapes on RDNA3/4; BF16 HC_COMBINE accepts all supported devices.
- Mixed-precision shared-expert gate fusion: `ggml_cuda_sigmoid_mul_add_fusable_bf16` +
  `sigmoid_mul_add_bf16` (`fusion-predicates.cuh`, `unary.cu`): F32 gate/sigmoid, BF16 shared
  output/x/y/add, with chain's two BF16 roundings. MMVF shared-gate arm remains F32-only.

Unit 3 (`337738db3`):
- BF16 GDN q/k l2-norm RMS_NORM+SCALE pair (`rms_norm_scale_pair_typed` / `rms_norm_scale_typed` in
  `norm.cu`), rounding the norm output to BF16 before the scale (matches the two-kernel chain).
- BF16 merged `ssm_beta_alpha` gate/beta projection (`ggml_cuda_gate_beta_merged_try_fuse` in
  `mmvq.cu`, `mul_mat_vec_f` `gate_beta` with `T_y = BF16` in `mmvf.cu`): BF16 activation `y` on BF16
  weights.
- BF16 GDN output norm-gate (`ggml_cuda_gdn_norm_gate_bf16_try_fuse` in `ggml-cuda-try-fuse.cu`,
  `unary_gated_q8_1_norm_bf16_kernel` in `unary.cu`), matching the BF16 gate-first node order and
  rounding sigmoid(z) and the gated product to BF16 before Q8_1.
- All three bit-identical to the unfused BF16 chain. `GGML_CUDA_FUSE_GATE_BETA_MERGED=0` under BF16
  also re-enables upstream's GDN prologue gather on qwen4exp (pre-existing structural switch effect).

Unit 4 (`1144b89ab`):
- BF16 mixed attention-output gate MUL -> Q8_1 (`ggml_cuda_attn_gate_bf16_try_fuse`,
  `unary_mul_bf16_f32_q8_1_kernel`): the UNARY `gate_sigmoid` must run itself because its view buffer aliases
  the attention output before the MUL; the fused kernel reads the already-computed BF16 gate tensor, rounds
  `gate * F32` to BF16 and writes the `attn_output` Q8_1 rows, skipping the MUL + RESHAPE.

Unit 5 (`0ae8d9dbd`, uncommitted-to-delivery; see MEASUREMENTS §10):
- Dense F32 weight + BF16 src1 direct in MMVF (`llm_graph_f32_input_act` CUDA-only gate + `mul_mat_vec_f<float,bf16>`).
- BF16 router+topk fusion for BF16 y (F32/BF16 router weights), including the shexp-down co-launch.
- BF16 MoE weighted reduction (chain-exact kernel matching `fused_add` or per-add with `GGML_CUDA_DISABLE_FUSED_ADDMUL=1`);
  old BF16 MUL-only down fold declined (`GGML_CUDA_MWR_BF16_DECLINE=0` restores it for A/B; it was not bit-identical).
- BF16 shared-expert gate folded into HC combine+mix (`hc_shg_sig` BF16 y, BF16 SHG roundings, both HC weight classes).
- BF16 Q8 HC path now launches the F32 path's w_down/w_up L2 prefetch blocks (fixed the fake "register pressure" gap).

## Current measurements / profile (gfx1201, 1x R9700, r684 + `1144b89ab`)

Qwen4-35B-A3B Q4_K_M (`llama-bench -p 512 -n 32 -r 2 -at f32,bf16`, model
`/llm/models/Qwen4/35B-A3B/Q4_K_M/Qwen4-35B-A3B-Q4_K_M-00001-of-00003.gguf`; latest at `0ae8d9dbd`:
F32 pp512 3956.24 / tg32 96.56, BF16 pp512 **3222.63** / tg32 **95.34**; profile 14,446 launches / 192.0 ms;
BF16 greedy now chain-exact short `sha=21760620d4ab`, long `sha=09983a97bde5` (old 8410 was a non-exact fold)):


| arm | pp512 t/s | tg32 t/s |
|---|---:|---:|
| F32 default (this session) | 3832.92 ± 78.00 | 96.76 ± 1.89 |
| F32 `LLAMA_FUSED_HC_MIX=0` (price control) | 3785.0 ± 28.5 | 73.04 ± 1.30 |
| BF16 before campaign (`7a625fefe` base/previous) | 3046.4 ± 21.6 | 60.75 ± 1.23 |
| BF16 after BF16 fused HC (unit 2 intermediate) | 3058.8 ± 10.2 | 71.83 ± 0.27 |
| BF16 after shared-expert gate fusion (`5a354f4a3`) | 3097.6 ± 2.8 | 77.59 ± 2.87 |
| BF16 after GDN decode fusions (`337738db3`, unit 3) | 3105.65 ± 46.57 | 90.87 ± 0.06 |
| BF16 after attention-gate MUL fusion (`1144b89ab`, unit 4) | 3092.24 ± 23.36 | **91.30 ± 0.65** |

Earlier checks green on `1144b89ab` (now superseded by `0ae8d9dbd`: BF16 long/short hashes above, F32 4B coherence `7e6229b260f6` 1 GPU + 3 GPU tensor, no GPU faults):
- Q4_K_M seed-42 n16 temp-0 text (`The capital of France is`, no `-lv`):
  BF16 `86 chars sha=c5df6febf0a7` (unchanged); long prompt `The quick brown fox jumps over the lazy dog` n12
  `64 chars sha=8410e4da2a58`, identical with `GGML_CUDA_FUSE_GDN_NORM_GATE=0`, with a BF16-only
  gate-beta switch, and with `GGML_CUDA_FUSE_CONT_GATE_Q8_1=0`; F32 default Q4_K_M baseline (unit 2)
  was `88 chars sha=21760620d4ab`.
- Default F32 coherence Qwen3.5-4B Q8_0 n24 seed 42: `111 chars sha=7e6229b260f6` on 1 GPU
  (`-sm layer`) and 3 GPUs (`0,1,2 -sm tensor`), unchanged.
- `GGML_CUDA_HC_UP_CENSUS=1` on Q4_K_M BF16 shows both `up=bf16-lowrank256` (FFN BF16-weight HC)
  and `up=bf16stream-rows` (attention Q8_0 HC) firing at nt = 1, 2, 4.
- No GPU faults observed.

Latest Q4_K_M BF16 short-prompt profile (`rocprofv3`, 5-token prompt + 8 generated tokens, same flags
as MEASUREMENTS §3): after unit 3 **15,774 launches / 194.3 ms** vs F32 **12,277 / 194.0 ms** (unit-2
start 18,324 / 193.6 ms). Remaining BF16 surpluses: `quantize_q8_1<bf16>` 765, `cpy_scalar_contiguous<bf16,float>`
600 (BF16->F32 casts for F32 router weights), `mul_mat_vec_q_ksplit` 587+283+280+202+140+81...,
`mul_mat_q` 518, `quantize_mmq_q8_1<bf16>` 514, `k_bin_bcast<add,bf16>` 468,
`hc_mix_combine_rms_gamma<bf16>` 468.  Unit 4 fuses the attention-gate MUL+wo quantize (the gate
UNARY still runs because its gate view aliases the attention output).  Follow-up: BF16
`hc_mix_up_collapse_q8_exact` 3.20 ms vs F32 1.42 ms for 400 launches — likely register pressure from
the templated BF16 path.

## Next steps in priority order

1. **Close the remaining decode-band BF16 gaps (~1.3 % below F32 after unit 5; MWR kernel is ~1% slower than the old non-exact down-fold).**
   - Remaining `quantize_q8_1` / `quantize_mmq_q8_1` producer gaps and BF16 elementwise/unary/norm launches;
     profile the current 14,446-launch tree to rank them.
   - Optimize/tune the BF16 MoE weighted-reduction kernel (or make the down-fold epilogue round to BF16 before
     applying the weight, so it is both bit-identical and fast); MMQ/MMQ-few dense GLU/pair fusions and any other
     shared-expert / upstream `ggml_cuda_match_shared_expert` stand-downs.
   - `hc_mix_up_collapse_q8_exact` and the Q8 HC prefetch parity are fixed; do NOT re-open that as register pressure.
2. **Prefill gap (BF16 ~79 % of F32 on Qwen4).** Exact dense MMB BF16 in/out for
   q80/i8/q50/kquant/iq4nl/iq3s (extend launch/kernels to write BF16 and read BF16 directly), OR enable
   the generic quantized BF16 tile on RDNA4 for those types with KLD evidence; profile a prefill-only
   run to rank MMB vs MMQ vs casts. Verify with `GGML_CUDA_MMB_LOG=1`/kernel census (no conversion
   launch for BF16 `src1`) and prefill timing. Do not blanket-relax F32 predicates (aperture-fault
   history above).
3. **Then run the campaign gates before proposing any delivery fold:**
   - default F32: coherence Qwen3.5-4B `7e6229b260f6` (1 GPU + `-sm tensor`), canonical
     `scripts/gate-prefill-logits.sh` must stay `0.000000 / 100.000 %`, `validate-set.sh` only if
     patch artifacts change.
   - BF16: `test-backend-ops` MUL_MAT/MUL_MAT_ID BF16-result cases, `scripts/gate-prefill-logits.sh
     --candidate-env "LLAMA_ARG_ACT_TYPE=bf16"` within existing opt-in limits (r675 row currently
     mean KLD 0.000783 / 98.696 %; limits 0.005 / 98.0 %), BF16 greedy text/MTP four-axis/acceptance
     on Qwen4, server `runme` shape (target + MTP draft both `act_type = bf16`, 0 declines), `llama-bench`
     matrix.
   - cross-arch: `ssh fingon` (gfx1100/RDNA3) and `ssh halo` (gfx1151/RDNA3.5) once stable.
4. If the campaign yields a measured win, fold into the owning blocks only after reporting findings
   and explicit maintainer approval (likely `0000`/`0003`/`0006`/`0007`/`0010`/`0012`/`0013`/`0014`).
   Never create/renumber/move a block or edit `TODO.md` without asking first. If BF16 still loses
   materially after full fusion coverage, record the evidence and decide with the maintainer whether
   to keep BF16 opt-in with documentation or decline it (expected shape: decode parity, prefill win
   where activation traffic matters — upstream PR #33975 itself reports decode flat).

## Practical test hygiene

- Never run two GPU/model jobs concurrently on this box: Qwen4 30.6 GiB models OOM/fault a second
  arm. Kill prior `llama-server`/`llama-cli` by PID before the next arm.
- Pin `HIP_VISIBLE_DEVICES=0` for one-card arms; use high ports 18038/18039 for standalone servers;
  `ROCBLAS_USE_HIPBLASLT=0` on fresh-process A/B; use interleaved repeats (`-r 2..3`) — box jitter is
  high on single runs.
- `llama-cli` needs `--single-turn` (+ `--no-display-prompt` for scripted output); no `-lv` for
  text/hash arms; `-lv 4` for censuses. Extract text hashes with
  `/home/stew675/llama-cpp-rdna-boosts/scripts/extract-generated.py LOG`.
- Build incrementally in `~/llama.cpp`: `~/bin/build-llama-rocm` or
  `cmake --build build-rocm --target llama-cli llama-bench -j 16`.
- Model paths: Qwen4 Q4_K_M `/llm/models/Qwen4/35B-A3B/Q4_K_M/Qwen4-35B-A3B-Q4_K_M-00001-of-00003.gguf`
  (fits 1 R9700; Q4_K_XL ~22.7 GiB buffer OOMs on 32 GiB alone; IQ4_XS ~31 GiB, use one at a time);
  Qwen3.5-4B Q8_0 `/llm/models/Qwen3.5/4B/Q8_0/Qwen3.5-4B-Q8_0.gguf` is the quick control. The
  original GSQ-RCO-IQ3_S directory is absent; use the nearest available Q4_K_M/IQ4_XS models.
- If a GPU fault occurs: check `scripts/check-gpu-faults.sh` / journal and remove stray `gpucore.*`
  files from the working tree before committing.
- Campaign code is on local `~/llama.cpp` branch `bf16-act-perf`; keep it backed up as a patch under
  `wip/bf16-activation-perf/patches/` when you commit a new unit. Do not push `~/llama.cpp`; only the
  delivery repo is pushed, and only docs/campaign records unless the maintainer approves a delivery
  change.
