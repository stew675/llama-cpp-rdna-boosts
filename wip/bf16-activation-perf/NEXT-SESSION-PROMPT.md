# Fresh-session prompt — continue the `wip/bf16-activation-perf/` campaign

You are continuing the `bf16-activation-perf` campaign in `/home/stew675/llama-cpp-rdna-boosts`
(delivery repo) and `~/llama.cpp` (experimental checkout). Read `AGENTS.md` first, then
`wip/bf16-activation-perf/README.md` and `wip/bf16-activation-perf/MEASUREMENTS.md` (especially §14-§17).

## State to start from

- Delivery repo: branch `main`; campaign records up to worklog `261228.029`.  Delivery `patches/`,
  `release.json` and block structure are UNCHANGED; do not edit them without explicit maintainer approval.
- Experimental code tree: `~/llama.cpp`, local branch `bf16-act-perf`, HEAD **`150312776`**
  (tree `2922ee438e4b1518f5a35789ad1f150288fc6994`), based on
  `dc4e2bfc47e7f04973a671be79248351f90dadfe` (r684).  Branch is local-only and NOT pushed.  Built in
  `~/llama.cpp/build-rocm` at `150312776`.
- **Backup patches** (restore if `~/llama.cpp` is missing or needs rebuilding):
  `wip/bf16-activation-perf/patches/0001-*.patch`..`0012-*.patch`.  Restore with:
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
              /home/stew675/llama-cpp-rdna-boosts/wip/bf16-activation-perf/patches/0012-*.patch
  ```
  Verify the tip tree is `2922ee438e4b1518f5a35789ad1f150288fc6994` before building; do not apply
  these patches to `rdna-boosts` delivery patches or push them until a measured win and maintainer
  approval.
- Campaign records: `wip/bf16-activation-perf/README.md` and `MEASUREMENTS.md`; update both as you
  work and add a `WORKLOG.md` entry (`261228.VVV` for the current date, or roll over per AGENTS.md
  if the date has turned) at the end of a work unit.  No new `TODO.md` items without asking the
  maintainer first; no delivery block/patches edits without explicit approval.

## Already implemented on `bf16-act-perf` (units 1-12)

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

Unit 12 (`150312776`) is in §17:
- Chain-exact BF16 `hc_gate_mix` fusion: `hyperconn.cu` admits a BF16 `pre` in path (b)
  (`MUL_MAT -> RESHAPE -> DSV4_HC_PRE`); `mmb.cu` adds `mmb_q80_quant_act_bf16_kernel` (exact per-32
  Q8_1 widening of BF16 `lo`, matching stock `quantize_mmq_q8_1` for BF16 `src1`) and an `XN_BF16`
  branch in `hc_gate_mix_i8_kernel` (gate accumulator rounded to BF16 before sigmoid, BF16 `xn` read
  directly, non-FMA per-stream mul/add/scale, BF16 store).  Admitted only on the exact IQ4_NL/Q8_0
  INT8-WMMA path (RDNA3/4); F32 behavior untouched; BF16 hc-gate weights (`wtype 2`) still decline.
  `LLAMA_HC_GATEMIX_BF16=0` restores the unfused BF16 chain for A/B (default on); `-lv 4` census
  adds `bf16_stream=` (`bf16_stream=40, i8_exact=40` Q8_0 gates per pass on Qwen4).

## Current measurements (gfx1201, 1x R9700, `150312776`)

Qwen4-35B-A3B Q4_K_M (`llama-bench -p 512 -n 32 -r 2 -at f32,bf16`, model
`/llm/models/Qwen4/35B-A3B/Q4_K_M/Qwen4-35B-A3B-Q4_K_M-00001-of-00003.gguf`):

| arm | pp512 t/s | tg32 t/s |
|---|---:|---:|
| F32 default | 4128.06 ± 25.29 | 96.64 ± 1.40 |
| BF16 at unit 10 (`17febca51`) | 4081.75 ± 78.76 | 96.44 ± 1.55 |
| BF16 at unit 11 (`5738cc49a`) | profile 216.42 ms vs F32 224.44 ms | ~parity |

At unit 12 the BF16 `hc_gate_mix` fusion removes 80 `dsv4_hc_pre<bf16>`, 80 `mul_mat_q<Q8_0>` gate
launches and 80 `quantize_mmq_q8_1<bf16>` launches from the two-pass prefill profile, replacing them
with `hc_gate_mix_i8_kernel<4,1,true>` (5.693 ms) and `mmb_q80_quant_act_bf16_kernel` (0.238 ms): net
**-1.88 ms** across the two-pass profile (~0.94 ms per pp512 pass).  Same-build interleaved BF16
prefill A/B (`llama-bench -p 512 -n 0 -r 2 -at bf16`, three rounds): 4162.15 t/s avg default vs
4127.16 t/s avg with `LLAMA_HC_GATEMIX_BF16=0` = **+0.85 %**.  Remaining BF16-weight (`wtype 2`)
`hc_ffn_up` gates (39-40 per pass) intentionally stay on their previous cuBLAS/DSV4_HC_PRE path.

Checks green on `150312776`:
- Qwen4 Q4_K_M BF16 greedy hashes: short 88 chars `21760620d4ab`, long 64 chars `09983a97bde5`
  (`8410e4da2a58` with `GGML_CUDA_DISABLE_FUSED_ADDMUL=1`), 600-token multi-chunk 51 chars
  `54c4744ca136` — all bit-identical across default, `LLAMA_HC_GATEMIX=0` and
  `LLAMA_HC_GATEMIX_BF16=0`.  (The BF16 hc_gate_mix fusion only fires at prefill T>=256, so the
  short/long decode-band prompts are unaffected.)
- F32 coherence Qwen3.5-4B Q8_0 n24 seed 42: `111 chars sha=7e6229b260f6` on 1 GPU (`-sm layer`)
  and 3 GPUs (`0,1,2 -sm tensor`).
- GPU fault check clean (`scripts/check-gpu-faults.sh`).

## Next task — Phase 2 campaign promotion gates (report findings, wait for maintainer approval)

The tuning checkpoint (units 1-12) is committed and recorded.  Run the promotion gates below and
report findings/open questions to the maintainer before any delivery fold.  **Never edit delivery
`patches/`, `release.json`, block structure or `TODO.md` without explicit approval**, and do not
push the campaign branch (`~/llama.cpp` is local-only); only the delivery repo's campaign records
are pushed until approved.

- **Default F32 regression gates**:
  - coherence Qwen3.5-4B Q8_0 n24 seed 42 `7e6229b260f6` on 1 GPU (`-sm layer`) + 3 GPUs
    (`0,1,2 -sm tensor`), re-checked;
  - canonical `scripts/gate-prefill-logits.sh` must stay **0.000000 / 100.000 %**
    (the default F32 path is bit-identical; record with `scripts/gate-evidence.sh` as usual if this
    is treated as a delivery gate);
  - `scripts/validate-set.sh` only if patch artifacts change — they should NOT for campaign code.
- **BF16 correctness / numeric gates**:
  - `test-backend-ops -o MUL_MAT` and `-o MUL_MAT_ID` (the BF16-result cases; build the test binary
    if needed) — expect the full matrix / all passing;
  - `scripts/gate-prefill-logits.sh --candidate-env "LLAMA_ARG_ACT_TYPE=bf16"` within the existing
    opt-in limits (`r675` row: mean KLD 0.000783 / same-top-p 98.696 %; limits 0.005 / 98.0 %);
    record the updated value;
  - BF16 forced-mode greedy text on Qwen4 (short/long/multi-chunk baseline above, plus
    `LLAMA_HC_GATEMIX_BF16=0` / `LLAMA_HC_GATEMIX=0` identity checks);
  - MTP four-axis/acceptance on Qwen4 (same-seed greedy parity across `--spec-type none` and
    `--spec-type draft-mtp`, draft acceptance non-degenerate, verify widths);
  - server `runme` shape: target + MTP draft both log `resolve_act_type: act_type = bf16`
    (0 declines), short + long prompt + decode output parity and timings;
  - `llama-bench` matrix: Qwen4 Q4_K_M `-p 512 -n 32 -r 2 -at f32,bf16`, `-p 512 -n 0`, and the
    Qwen3.5-4B Q8_0 control (`-p 512 -n 64 -r 2 -at f32,bf16`); use interleaved repeats and note box
    jitter.
- **Cross-arch**: repeat the key correctness + perf arms on `ssh fingon` (gfx1100 / RDNA3) and
  `ssh halo` (gfx1151 / RDNA3.5) once the gfx1201 results are stable; report any arch-specific
  decline or difference.
- **Hygiene**: confirm `scripts/check-gpu-faults.sh` clean, `git status` clean in both repos, and
  no stray `gpucore.*` files.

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
- Model paths: Qwen4 Q4_K_M
  `/llm/models/Qwen4/35B-A3B/Q4_K_M/Qwen4-35B-A3B-Q4_K_M-00001-of-00003.gguf`;
  Qwen4 GSQ-RCO-IQ3_S `/llm/models/Qwen4/35B-A3B/GSQ-RCO-IQ3_S/`; Qwen3.5-4B Q8_0
  `/llm/models/Qwen3.5/4B/Q8_0/Qwen3.5-4B-Q8_0.gguf` quick control.
- If a GPU fault occurs: check `scripts/check-gpu-faults.sh` / journal and remove stray
  `gpucore.*` files before committing.
