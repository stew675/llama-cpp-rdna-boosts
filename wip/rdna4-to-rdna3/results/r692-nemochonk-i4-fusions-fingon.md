# r692 — NemoChonk I0 baseline/census + I4 exact-fusion ports on gfx1100 (`fingon`)

Date: 2026-12-29.  Delivery tree: `v20-96585a55b-r692` (tree `527906a1f3115d23c46d4bb12416fec5a020eabd`,
derived tip `e0e7ee1df`, base `96585a55b`); build `e0e7ee1df` on `fingon` (`~/llama.cpp/build-rocm`,
gfx1100, ROCm 10.2).  **Experimental only:** campaign patches live under `../patches/`; nothing is folded into
the delivery, committed, pushed or released, and no new block/env/TODO item was created.  The maintainer's
go-ahead is required before promotion.

## Scope and pins

NemoChonk Nano-95B-A7B Preview only, gfx1100 (`fingon`, RX 7900 XTX 24 GiB, ROCm 10.2):

* MXFP4: `/llm/models/NemoChonk/Nano-95B-A7B-Preview/MXFP4/NemoChonk-Nano-95B-A7B-Preview-MXFP4.gguf`
  (49.70 GiB reported, 40 blocks, 16 q / 1 KV head 256, 512 experts / 10 used + 1 shared, indexer 4x128 top-k
  2048, GDN hybrid, HC);
* GSQ-RCO-IQ3_S:
  `/llm/models/NemoChonk/Nano-95B-A7B-Preview/GSQ_RCO_IQ3_S/NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO-IQ3_S.gguf`
  (37.20 GiB reported; directory spelling `GSQ_RCO_IQ3_S`).

All arms: one job at a time, `HIP_VISIBLE_DEVICES=0`, `ROCBLAS_USE_HIPBLASLT=0`, `MOE_EXPERT_HEATMAP=load`,
`-ngl 99 -ncmoe 40 --host-experts auto -lm dio -ctk q8_0 -ctv q8_0 -b 2048 -ub 512`; benchmark `-p 512 -n 64
-r 1`; greedy text `prompts/prose-rdna-boosts.txt -n 16 --seed 42 --temp 0 --single-turn --no-display-prompt`
(no `-lv`).  A separate RDNA3.5 validation on `halo` (gfx1151) is recorded in
[`r692-nemochonk-i4-fusions-halo.md`](r692-nemochonk-i4-fusions-halo.md) (both packs are staged there under
`/llm/models/NemoChonk-Nano/95B-A7B-Preview/`); everything below this line is the gfx1100 arm.

## I0 — fresh r692 baseline, text anchor and mechanism census

Fresh `llama-bench` on r692 (`results/r692-nemochonk-{mxfp4,gsq}-fingon-baseline.md`; the older seed records
were build `62296b893`):

| pack | pp512 t/s | tg64 t/s | greedy text (no `-lv`) |
|---|---:|---:|---|
| MXFP4 | 552.40 | 36.91 | `86 chars sha=03538c6bf922` |
| GSQ-RCO-IQ3_S | 801.44 | 52.68 | `86 chars sha=03538c6bf922` |

Qwen4-35B-A3B GSQ cross-family text anchor on the same build: `97 chars sha=01bd36d716b0`.

Default r692 census (`LLAMA_NEMOCHONK_STEP5_CENSUS=1 LLAMA_NEMOCHONK_STEP6_CENSUS=1
LLAMA_NEMOCHONK_MXFP4_EXPERT_CENSUS=1 LLAMA_NEMOCHONK_SPARSE_TOPK_CENSUS=1
LLAMA_NEMOCHONK_INDEXER_TOPK_CENSUS=1 GGML_CUDA_MMB_LOG=1 GGML_CUDA_GDN_FRONT_GB_LOG=1
GGML_CUDA_GDN_EPI_LOG=1 GGML_CUDA_ROUTER_TOPK_LOG=1 LLAMA_NEMOCHONK_CONV_FRONT_DEBUG=1`, `-lv 4`; raw logs
`r692-nemochonk-{mxfp4,gsq}-census-default.log`):

* Routed experts: MXFP4 `MMB_ROUTED_EXACT_CENSUS mxfp4=(gemm_big=504,gemm_small=504)` (the `exact_gfx11`
  path; the RDNA4 grouped `nmx` path is not selected, `NEMOCHONK_MXFP4_EXPERT_CENSUS` absent).  GSQ
  `iq3s=(225/225) iq3xxs=(216/216) iq2s=(54/54) iq2xxs=(9/9)` — all routed tensors served by the r692
  gfx11 exact INT8-WMMA harness.
* Dense: `MMB_Q80_CENSUS` dense=3248 (MXFP4) / 800 (GSQ); the MMB dense path is already active on gfx1100.
* Sparse/indexer: `NemoChonk sparse top-k attention: 1B-direct...` and `NemoChonk filtered indexer/top-k:
  filtered/streamed...`; `indexer-topk census` lines fire; `router_topk_moe census` reports **plain topk**
  for 512 experts on T=1,2,4,224,512 (no folded co-launch — I6 item).
* I4 RDNA4-gated fusions decline/silent: `NEMOCHONK_STEP6 conv_front decline: device/stream`; no GDN
  front/tail or HC-norm census lines; `split-after-down prefetch` is active.

## I4 — first groups ported and validated (gfx1100)

Each group was applied and measured with the other groups' kill switches/gates off as noted; every group is
an arch-gate relaxation (`RDNA4` → `RDNA3 || RDNA4`) with the existing `FEATURE=0` kill switches retained.
No arithmetic is changed on RDNA4 (the added arch predicate only admits RDNA3; the RDNA4 branch is
unchanged).  Shared files touched (`ggml-cuda-try-fuse.cu`, `norm.cu`, `mm.cu`, `ggml-cuda.cu`, `gdn-conv.cu`)
carry Qwen4 text re-checks below; Flash-Next/Glimmer are out of this session's NemoChonk scope and were not
run on `fingon` (no RDNA4 behaviour change).

### 1. GDN front fold — decode / verify / prefill

Patch `../patches/2026-12-29-nc-gdn-front-rdna3.diff` (sha256
`ac41f524a54a5aa94470de3a3cb29d68b385e445fb881edcfa45d32cdae2f7a4`): `nc_gdn_verify_ok`, the front
`try_fuse` gate and the `step5_nt` prefill gate in `ggml-cuda-try-fuse.cu` admit RDNA3 as well as RDNA4.

* **Census** (`r692-nemochonk-mxfp4-census-gdn-front.log`): `nc_gdn_front: 24 heads x 128, 3 steps, value
  64, 2 tokens` and `1 tokens`; `NEMOCHONK_STEP6 gdn_front_b128 nt=2 heads=24 steps=3 ncols=128 nthreads=128`;
  `NEMOCHONK_STEP5 gdn_front_fold nt=512 ... form=prefill`, `nt=224 ... form=prefill`.  With
  `GGML_CUDA_NC_GDN_FRONT=0` all fold census lines are absent (`mxfp4-census-front-off.log`: 0 hits).
* **Text** on/off (`GGML_CUDA_NC_GDN_FRONT=1` vs `=0`): MXFP4 `86 chars sha=03538c6bf922`, GSQ
  `86 chars sha=03538c6bf922`, Qwen4 `97 chars sha=01bd36d716b0`; MXFP4 + MTP draft (`--model-draft
  mtp-...MXFP4.gguf --spec-type draft-mtp --spec-draft-n-max 2`) identical `03538c6bf922` on/off.
* **Prefill-logit KLD** (`--ab "GGML_CUDA_NC_GDN_FRONT=0"`, GSQ, `--kv q8_0 --ctx 512 --chunks 4 --ub 512`,
  host-expert extra+pin; `r692-nemochonk-gdn-front-kld.log`): base PPL 5.3940, candidate **-0.000000 mean KLD
  / 100.000 % same-top-p**, PASS; GPU faults clean.
* **Performance** (`r692-nemochonk-gdn-front-ab.txt`, 2 interleaved rounds, `-r 1`):

| pack | test | off | on | delta |
|---|---|---:|---:|---:|
| MXFP4 | pp512 | 545.93 / 535.96 | 569.27 / 554.60 | +3.5..+4.3 % (noisy, host-read bound) |
| MXFP4 | tg64 | 36.49 / 36.22 | 37.52 / 37.62 | +2.8..+3.9 % |
| GSQ | pp512 | 801.54 / 806.71 | 809.90 / 794.51 | flat/-1.5..+1.0 % (host-read bound) |
| GSQ | tg64 | 53.31 / 52.65 | 53.51 / 54.11 | +0.4..+2.8 % (noisy) |

### 2. GDN tail fold — decode / verify / prefill

Patch `../patches/2026-12-29-nc-gdn-tail-rdna3.diff` (sha256
`fe084799152803ee250766b9fec86e1d9e8a2af4edcb83a3379573226bcadf29`): tail `try_fuse` in
`ggml-cuda-try-fuse.cu` and `ggml_cuda_nc_gdn_tail_prefill_try_fuse` in `norm.cu` admit RDNA3.

* **Census** (`r692-nemochonk-mxfp4-census-gdn-tail.log`): `nc_gdn_tail: 24 heads x 64, row 1536, 0 pad
  blocks, 2 tokens` and `1 tokens`; `NEMOCHONK_STEP6_TAIL_PREFILL dev=0 calls=320 bf16_writes=320` (the BF16
  src1 cache path is live on gfx1100).
* **Text** on/off (`GGML_CUDA_NC_GDN_TAIL` + `GGML_CUDA_GDN_TAIL_PREFILL`): identical on MXFP4/GSQ
  (`03538c6bf922`) and Qwen4 (`01bd36d716b0`).
* **KLD** (`--ab "GGML_CUDA_NC_GDN_TAIL=0 GGML_CUDA_GDN_TAIL_PREFILL=0"`, same point;
  `r692-nemochonk-gdn-tail-kld.log`): base PPL 5.3940, candidate **-0.000000 / 100.000 %**, PASS; faults clean.
* **Performance** (`r692-nemochonk-gdn-tail-ab.txt`, front left on in both arms):

| pack | test | off | on | delta |
|---|---|---:|---:|---:|
| MXFP4 | pp512 | 538.65 / 557.18 | 547.59 / 560.43 | flat/+0.6..+1.7 % |
| MXFP4 | tg64 | 37.29 / 37.02 | 38.47 / 38.59 | +3.2..+4.2 % |
| GSQ | pp512 | 821.71 / 813.23 | 820.74 / 807.82 | flat/-0.7..-0.1 % |
| GSQ | tg64 | 53.76 / 53.54 | 55.62 / 56.36 | +3.5..+5.3 % |

### 3. GDN conv + front fuse (prefill)

Patch `../patches/2026-12-29-nc-gdn-conv-front-rdna3.diff` (sha256
`c044f31396f728c2bdaa69a2f470b291859e8aaaf2c8e7c86cf1c3c8ab267941`): `ggml_cuda_nc_gdn_conv_front_try` and
`ggml_cuda_nc_gdn_conv_front_hold_until` in `gdn-conv.cu` admit RDNA3 (kernels are plain warp32 HIP).

* **Census** (`r692-nemochonk-mxfp4-census-gdn-conv-front.log`): `NEMOCHONK_STEP6 conv_front_fused C=16896
  T=512 nh=24 r=3 nv=64 qk_blocks=12 v_blocks=9 snaps=1`; the T=2 tail declines the prefill `struct T=2
  snap=1 ...` check and is served by the front fold.  (With only front enabled the prefill census printed
  `gdn_front_fold nt=512/224`; with conv+front enabled it takes the prefill shape instead.)
* **Text** on/off (`GGML_CUDA_GDN_CONV_FRONT_FUSE`): identical on MXFP4/GSQ (`03538c6bf922`) and Qwen4
  (`01bd36d716b0`).
* **KLD** (`--ab "GGML_CUDA_GDN_CONV_FRONT_FUSE=0"`, same point;
  `r692-nemochonk-gdn-conv-front-kld.log`): base PPL 5.3940, candidate **-0.000000 / 100.000 %**, PASS;
  faults clean.
* **Performance** (`r692-nemochonk-gdn-conv-front-ab.txt`, prefill-only fusion): MXFP4 pp512 off 561.27/545.69
  vs on 546.26/559.81 (mixed -2.7..+2.6 %), tg64 flat; GSQ pp512 off 799.51/837.40 vs on 797.98/806.53
  (mixed -3.7..-0.2 %), tg64 flat/noisy.  **Not measurable on this host-expert shape**: prefill is
  host-read bound (the baseline census reports ~307.7 GiB H2D prefill fills over ~2.2 s ≈ 136 GB/s), so a
  per-token dense traffic saving is hidden.  The exactness oracle (text + KLD + census) is green; timing parity
  needs a GPU-resident (halo / multi-card) arm.

### 4. HC read/write + RMS-norm prefill (with the tiny-K prerequisite)

Patch `../patches/2026-12-29-nc-hc-norm-tinyk-rdna3.diff` (sha256
`05654e6fc9e8a3aca6800390118ef8ba4498f27d52ee5985d0a7768f492f9a6b`): `ggml_cuda_mul_mat_tiny_k` in `mm.cu`;
HC decode/prefill read-norm gates in `norm.cu`; HC write+read / write gates in `ggml-cuda-try-fuse.cu`; the
HC write alloc-dep arch condition in `ggml-cuda.cu` — all admit RDNA3.

* **Census** (`r692-nemochonk-mxfp4-census-hc-norm.log`): `hc_read_norm_q8_1: rows 2 x 3072` (decode read
  fold), `first tiny-K F32 matmul (M 3, K 1, N 6144)`, `NEMOCHONK_STEP6_PREFILL_NORM dev=0
  write_read_norm=0 read_norm=1010 bf16_writes=1010 elide_f32=0`, `ggml_cuda_tiny_k: device 0: 1085 tiny-K
  matmul launches`.  With the HC fold switches off (`GGML_CUDA_HC_READ_NORM=0`, `_HC_WRITE_READ_NORM=0`,
  `_HC_WRITE_FUSE=0`, `GGML_CUDA_FUSE_HC_PREFILL_NORM=0`; `mxfp4-census-hc-folds-off.log`) all HC census hits
  are 0 and tiny-K launches rise to 2595.  **Residual reach finding:** `write_read_norm=0` and no
  `ggml_cuda_hc_write` fused-write report on this host-expert graph — the standalone write+read fold did not
  match (likely split boundaries / graph shape); decode read-norm and prefill read-norm do fire.  Root-cause
  and a GPU-resident arm are owed.
* **Tiny-K arithmetic finding:** `GGML_CUDA_TINY_K_MM=2` verify mode on MXFP4
  (`r692-nemochonk-mxfp4-tinyk-verify-lv2.log`) compares the tiny-K FMA chain against
  `ggml_cuda_mul_mat_cublas` (rocBLAS with `ROCBLAS_USE_HIPBLASLT=0`): **2261 calls compared, 1279 differ,
  431,926,642 values differ**, 1–4 ulp examples (e.g. `[0,3] cublas -0.00168210943 vs tiny -0.00168210955`).
  On the **pre-patch gfx1100 tree**, however, those tiny-K shapes ran `ggml_cuda_mul_mat_small_k`
  (`mm-small-k.cu`, enabled by `tiny_k_mode()==1`), not rocBLAS; the true pre-patch baseline KLD point below
  is exact (`-0.000000 / 100.000 %`), so the ported tiny-K FMA chain is bit-equivalent to the actual gfx1100
  baseline at this point (and all greedy-text arms).  Note `GGML_CUDA_TINY_K_MM=0` also disables
  `mm_small_k` (mm.cu:628/1346), so it is **not** a pure tiny-K kill switch: using it as the `--ab` base
  makes the baseline rocBLAS (base PPL shifts 5.3940 → 5.3843) and reads 0.001945 / 98.235 % (still PASS,
  `r692-nemochonk-hc-norm-kld-vs-tinyk-off.log`) — that number is the rocBLAS-vs-FMA difference, not the
  pre-patch A/B.
* **Text** on/off (`GGML_CUDA_TINY_K_MM=1` vs `=0`, and default vs all HC-fold switches off): identical on
  MXFP4/GSQ (`03538c6bf922`) and Qwen4 (`01bd36d716b0`).
* **KLD vs true pre-patch baseline** (`--base` recorded before any campaign patch, i.e. mm_small_k + no HC
  folds; `r692-nemochonk-hc-norm-kld-vs-prepatch.log`): base PPL 5.3940, candidate **-0.000000 / 100.000 %**,
  PASS; faults clean.
* **Performance** (`r692-nemochonk-hc-norm-ab.txt`, tiny-K on in both arms; on = HC folds, off = all four HC
  fold switches 0): MXFP4 pp512 off 543.25/559.53 vs on 561.03/555.81 (flat/mixed); tg64 off 36.92/38.34 vs
  on 39.90/39.70 (**+3.5..+8.1 %**).  GSQ pp512 off 801.45/820.50 vs on 830.39/805.54 (flat/mixed); tg64 off
  55.36/55.84 vs on 57.53/57.55 (**+3.4..+3.9 %**).  Prefill remains host-read bound; the tiny-K dispatch
  itself was not split out from the folds in this timing arm (both arms have it; the fold-vs-off delta is
  what is measured).

### Reach probe — GDN direct store (`gdn-conv-store.cu`)

Relaxing `ggml_cuda_gdn_store_match_at_concat`'s RDNA4 gate to RDNA3 produced **no** `GDN_CONV_STORE` census
line on MXFP4; decode T=2 was served by `GDN_CONV_DIRECT C=16896 T=2 tail_from=2 silu=1 snap=1 n_snap=1`
(`r692-nemochonk-mxfp4-census-gdn-store-probe.log`).  The upstream-#31660 graph shape the store matcher
requires is not the graph NemoChonk builds here; reverted/unported.

## Remaining NemoChonk groups (and why not done here)

* **I4 FFN-act Q8_1 decode / step6 xsplit / routed up-act epilogue:** the MMVQ Q8_1 path
  (`ggml_cuda_ffn_act_q8_1_try_fuse`, RDNA4-only) is not reached on NemoChonk gfx1100 because
  `ggml_cuda_ffn_act_f32_try_fuse` already runs on RDNA3 and calls the MMB activation path
  (`ggml_cuda_mmb_ffn_act_q8_1_impl` accepts `RDNA3 || RDNA4`).  The step-6 xsplit and routed up-act epilogue
  require the RDNA4 grouped MXFP4 `nmx` path (`mxfp4_expert_mode & 9 == 9`, `mmb_supported_mmid` RDNA4),
  whereas gfx1100 serves MXFP4 routed experts with `exact_gfx11`; they are inert until a grouped/epilogue port
  exists.  Needs a reach/oracle plan before touching.
* **I4 mmvq decode folds** (GDN epi direct `mmvq.cu:3980`, row-concat cat/cat2 `:1691/:4386`, GLU→Q8_1
  `:5009`): not ported.  Check reach first — many NemoChonk dense/routed matmuls already take MMB/MMQ on
  gfx1100, so the MMVQ-only fusions may be partial; each has its existing kill switch and needs the text +
  census oracle.
* **I4 router + shared-expert down co-launch** (`try-fuse.cu:6578`, requires 512 experts, NemoChonk-only):
  not ported; the baseline census shows `router_topk_moe ... plain topk` on gfx1100 (also the I6 topk-moe
  verify gap).
* **I4 q/k/v direct store + qkvz reorder** (`try-fuse.cu:6167`, `ggml-cuda.cu:14822`): matcher requires BF16
  dense q/k/v weights; verify the dense q/k/v type on GSQ before porting (likely inert on the MXFP4/GSQ Q8_0
  shape, as ITEMS notes).
* **I4 MMB routed MXFP4 tail-aware tiling / compact activation / xsplit** (`mmb.cu:9065-9179`): RDNA4 grouped
  `nmx` path only; gfx1100 uses `exact_gfx11` fixed BN=128/32.  Not measurable on the current host-expert
  shape until the grouped path exists; prefill there is host-read bound in any case.
* **I4 norm narrow form** (`norm.cu:864`, `GGML_CUDA_RMS_NORM_NARROW`, step-6 bit 7): still RDNA4-only; small
  prefill item not ported this session.
* **I4 GDN merge gate/beta / verify row folds gfx1151 gap** (`gdn-conv.cu:1795,1934,2129`,
  `ggml-cuda.cu:13788` already admit `RDNA3_0 || RDNA4`, so gfx1100 is admitted and only gfx1151 is excluded):
  not changed; needs the `halo` arm with a NemoChonk pack staged.
* **I5 sparse attention + indexer** (direct sparse prefill, head-256 sparse WMMA, Q8_0 sparse tile decode,
  derived kq mask + dense-parts indexer, Q8 indexer WMMA): untouched; baseline census shows the sparse
  filtered-indexer path active on gfx1100 but the RDNA4-only sparse prefill/tile gates remain.
* **I6 MoE plumbing** (`mm_ids_helper_512_10` at `mmid.cu:489`, routed-compact MMQ at `mmq.cuh:939-1046`,
  512-expert topk-moe verify at `topk-moe.cu:306-316`, router+shexp co-launch): untouched; NemoChonk is
  exactly 512/10 and the router census shows plain topk.
* **I7 tuning parity** (`mmvf` F16 band, `mmvq`/`mmq` rows, GDN bf16/hilo, HC `exact_nw`): untouched.
* **`halo` (gfx1151) NemoChonk arms:** validated in the companion halo record — the four ported groups build,
  fire, read identical text and `0.000000 / 100.000 %` KLD on gfx1151, and show GPU-resident gains (MXFP4
  pp512 +3.5..4.4 % / tg64 +3.1 %, GSQ pp512 +6.6..7.6 % / tg64 +6.4..6.8 %); the `write_read_norm=0` reach
  residual is also present there.

## Patches and records

Per-group diffs and the combined I4 diff (apply cleanly to r692, verified with `git apply --check`):

| file | sha256 |
|---|---|
| `../patches/2026-12-29-nc-gdn-front-rdna3.diff` | `ac41f524a54a5aa94470de3a3cb29d68b385e445fb881edcfa45d32cdae2f7a4` |
| `../patches/2026-12-29-nc-gdn-tail-rdna3.diff` | `fe084799152803ee250766b9fec86e1d9e8a2af4edcb83a3379573226bcadf29` |
| `../patches/2026-12-29-nc-gdn-conv-front-rdna3.diff` | `c044f31396f728c2bdaa69a2f470b291859e8aaaf2c8e7c86cf1c3c8ab267941` |
| `../patches/2026-12-29-nc-hc-norm-tinyk-rdna3.diff` | `05654e6fc9e8a3aca6800390118ef8ba4498f27d52ee5985d0a7768f492f9a6b` |
| `../patches/2026-12-29-nc-i4-fusions-rdna3.diff` (combined) | `b7a3fb1e63f4c450cb5c8523592d7d74ed557af1a8410d0eb40a52d123e514ad` |

Raw logs: baselines `r692-nemochonk-{mxfp4,gsq}-fingon-baseline.md`; text `r692-nemochonk-{mxfp4,gsq}-text.log`
and `r692-nemochonk-mxfp4-mtp-text-{on,off}.log`; censuses `r692-nemochonk-{mxfp4,gsq}-census-default.log`
and `r692-nemochonk-mxfp4-census-*.log`; KLD `r692-nemochonk-{gdn-front,gdn-tail,gdn-conv-front,hc-norm-kld-vs-prepatch,hc-norm-kld-vs-tinyk-off}.log`;
timings `r692-nemochonk-{gdn-front,gdn-tail,gdn-conv-front,hc-norm}-ab.txt`; tiny-K verify
`r692-nemochonk-mxfp4-tinyk-verify-lv2.log`.
