# r697 — I9 Qwen3.8 Flash-Next (GSQ-IQ3_XXS) specifics on RDNA3_0/RDNA3_5 (session 9, COMPLETE)

Date: 2026-12-30.  Delivery tree: `v20-96585a55b-r696` (tree `481d50543e0e91e83045d4ad649e5815958977f1`,
derived tip `a44257902`, base `96585a55b`); **clean r696 build** on both boxes (RX 7900 XTX `fingon` gfx1100;
Radeon 8060S `halo` gfx1151; ROCm 10.2).  **Experimental only:** nothing folded/committed/pushed/released; no
delivery `patches/`, `release.json`, `WORKLOG.md`, `TODO.md`, tag or fork refresh touched; both boxes restored
to clean r696 (`git rev-parse HEAD^{tree}` = `481d50543e0e91e83045d4ad649e5815958977f1`) and rebuilt afterwards.

I9 is **COMPLETE**: every sub-item has a recorded decision (validated coverage / measured refutation / one
one-line port refuted and kept as an instrument).  **No new delivery code was needed** for Flash-Next on
RDNA3: the r692/r696 shipped paths (QSA3, routed exact IQ/Q2_0, routed k-quants, NemoChonk I4 fusions, I5
indexer4/sparse, I1/I2 QSA) cover the model; the two RDNA4-only defaults found on the Flash-Next BF16 paths
(`c.bf16_dense` and `mmvf.cu`'s `mul_mat_vec_f_vb` arch gate) were both measured and **refuted** on RDNA3.

## Model inventory (measured from the GGUF headers, both files + MTP head)

`/llm/models/Qwen3.8/Flash-Next/GSQ-IQ3_XXS/`: `Qwen3.8-Flash-Next-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf`
(47.04 GB) + `...-00002-of-00002.gguf` (28.80 GB = the PLE table) + `mtp-Qwen3.8-Flash-Next-shared-Q8_0.gguf`
(2.79 GB).  Total 73.2 GiB (the 70.62 GiB figure excludes the MTP head).

| class | GiB | tensors / types |
|---|---:|---|
| routed experts | 42.456 | gate/up: IQ2_XS x10, IQ2_XXS x9, IQ3_S x13, IQ2_S x10, IQ3_XXS x6; down: IQ4_NL x18, **Q2_0 x30** (shard1 39.97 + MTP 2.49) |
| PLE table | 26.822 | `per_layer_token_embd.weight` (shard 2), managed by the unified PLE manager on CPU |
| attention/indexer | 1.854 | Q4_K/Q5_K/IQ4_XS etc. + `blk.1.ple_key` [2560,10240] BF16, `blk.1.ple_value` [2560,2560] BF16, `blk.1.ple_conv1d` [4,10240] F16 |
| embeddings/output | 0.828 | |
| HC | 0.605 | `hc_{attn,ffn}_{down,up,inject}` **BF16**, `hc_*_norm` F32 (hf 484 BF16 tensors incl. routers) |
| GDN | 0.389 | |
| router | 0.122 | `ffn_gate_inp` [2560,512] **BF16** per block; `ffn_gate_inp_shexp` [2560] **BF16** scalar gate |
| shared expert | 0.118 | gate: IQ4_XS/IQ3_S/Q4_K/Q5_K/Q6_K; up: IQ4_XS/IQ3_S/Q4_K/Q6_K; down: IQ4_NL x18, **Q2_0 x30** |

Model metadata: `qwen4exp`, 48 blocks, 24 q / 2 KV (GQA 12), head 256, indexer 4 heads × 128 dim, top_k 2048,
compress_ratios every 4th layer = 4, PLE on layer 1 (`ngram_size 3`, `heads_per_ngram 8`, `conv_kernel 4`).

## I9.5 — gfx1100 (`fingon`) arm: NOW REACHABLE (prior "70.62 GiB > 64 GiB host RAM" assumption REFUTED)

The model loads and runs on `fingon` with the host-expert/dio/lazy shape (no larger box needed; `--host-experts
pool` is not needed either because `-lme auto` resolves to a pinned mirror of the 40.9 GiB host expert set):

```
cd /llm/models/Qwen3.8/Flash-Next/GSQ-IQ3_XXS && \
HIP_VISIBLE_DEVICES=0 ROCBLAS_USE_HIPBLASLT=0 MOE_EXPERT_HEATMAP=load \
~/llama.cpp/build-rocm/bin/llama-cli \
  -m Qwen3.8-Flash-Next-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf \
  -ngl 99 -ncmoe 48 --override-tensor 'per_layer_token_embd.*=CPU' \
  --load-mode dio --lazy-mode on \
  -ctk q8_0 -ctv q8_0 -b 2048 -ub 2048 -fa on -t 8 \
  -f prompts/prose-rdna-boosts.txt -n 16 --seed 42 --temp 0 --single-turn
```

Measured load / memory evidence (r697-i9-flashnext-fingon-census.log, r697-i9-flashnext-fingon-memsample.log):

* host experts: `pinned 0.0 MiB of 40925.0 MiB ... 144/144 pool sources registered; auto -> a pinned per-EXPERT
  pool of 40925.0 MiB ... (available 58651.7 MiB = 57.3 GiB)`; resolved layout `MIRROR 512/512 slots (100.0 %
  coverage) ... fills: O_DIRECT (page cache bypassed)`; arena `17425.1 MiB of 40925.0 MiB host experts (42.6 %
  residency)`; slab `18.56 GiB ... work 1.19 GiB + arena 17.38 GiB`.
* why it fits in 61 GiB RAM: the 26.8 GiB PLE table is **never resident** — the unified PLE manager gathers rows
  on demand (`unified PLE manager active for per_layer_token_embd.weight: unbounded, budget unbounded, transport
  buffered, pageable`; teardown `PLE manager census: 0 hits, 85072 misses, 7656480 bytes read, 0 prefetched,
  0 prefetch dropped, 0 evictions, 0 fallbacks, 0 errors`).  A sampled `free -g` during load: used climbs
  4 → 46 GiB (pinned 40.9 GiB expert pool), `free 0 GiB / available 15 GiB` (page cache reclaimable), **VmSwap 0,
  no OOM/abort**; load wall ~33 s; teardown returns to 4 GiB used.  (The 70.62 GiB static model size is the sum of
  the routed experts + PLE table + dense weights; only ~45 GiB is ever resident.)
* **Greedy text anchor matches `halo` byte-for-byte: `82 chars sha=7a8734a9f1a6`** (plain and MTP-3 arms).
* Clean-r696 baseline on `fingon` (q8_0 KV, ub 2048, pins): pp512 **337.1 / 339.5 t/s**, pp2048 **1030.1 /
  1033.4 t/s**, tg128 **45.70 / 45.37 t/s** (2 interleaved `-r 1` rounds, `r697-i9-fingon-bf16dense-ab.txt`
  baseline arms); prose `-n 16` run: `[ Prompt: 961.4 t/s | Generation: 34.7 t/s ]`.  MTP-3 draft acceptance
  identical on both boxes: `0.47059 (8 accepted / 17 generated), mean len 2.33`.
  (Fingon prefill is host-expert-stream bound; `tg128` varies with the persisted heatmap/arena state across
  sessions — quote A/B arms from one interleaved run.)
* `halo` clean-r696 reference: pp512 **511.7 / 545.3 / 519.0**, pp2048 **880.7 / 882.6 / 878.5**, tg128
  **33.22 / 31.86 / 32.76 t/s** (3 rounds, `r697-i9-halo-bf16dense-ab.txt` base arms); prose anchor
  `7a8734a9f1a6` plain + MTP (re-confirmed).

## I9.1 — BF16 router / BF16 HC / PLE paths

### (a) BF16 dense GEMMs (`c.bf16_dense`): RDNA4-only default, measured REFUTATION on RDNA3 — not ported

`mmb.cu` `mmb_arch_defaults()` sets `c.bf16_dense = 1` (`bf16_min_t = 33`) only for RDNA4
(`GGML_CUDA_CC_IS_RDNA4`); with `ROCBLAS_USE_HIPBLASLT=0` that routes Flash-Next's BF16 dense GEMMs (router
M=512 K=2560, HC up/down/inject, shared-expert scalar gate M=1) to the exact-order `mmb_bf16_exact_*` MMBl
kernels.  On RDNA3 `bf16_dense` stays 0, so they run on stock rocBLAS/hipBLASLt (prefill) / MMVF (decode).
Tested on both boxes with the existing env switches (`GGML_CUDA_MMB_BF16_DENSE=1 GGML_CUDA_MMB_BF16_MIN_T=33`;
the path is portable HIP and fires: 160 `MMB_BF16_EXACT` hits per run on both boxes — router M=512 K=2560 x17,
M=10240 K=320 x30, M=320 K=10240 x29, M=4 K=10240 x35, M=48 K=2560 x28, M=1 K=2560 x17, M=128 K=2560 x3,
M=2560 K=2560 x1 at T=2048):

| model (box) | test | stock (t/s) | `BF16_DENSE=1` (t/s) | delta |
|---|---|---:|---:|---:|
| Flash-Next halo (GPU-resident, 3 interleaved rounds) | pp512 | 525.4 (511.7/545.3/519.0) | 520.8 (523.0/520.3/519.0) | -0.9 % |
| | pp2048 | 880.6 (880.7/882.6/878.5) | **735.0 (734.4/736.4/734.2)** | **-16.5 %** |
| | tg128 | 32.6 (33.22/31.86/32.76) | 32.3 (33.21/31.40/32.20) | flat |
| Flash-Next fingon (host-expert, 2 rounds) | pp512 | 338.3 (337.1/339.5) | 326.6 (325.7/327.5) | -3.4 % |
| | pp2048 | 1031.7 (1030.1/1033.4) | **965.9 (965.7/966.1)** | **-6.3 %** |
| | tg128 | 45.54 (45.70/45.37) | 45.16 (45.24/45.08) | -0.8 % |

Also loses with hipBLASLt ON on halo (pp2048 846.41 -> 732.04, -13.5 %,
`r697-i9-halo-bf16dense-hlt-on.txt`).  **Decision: RDNA3 keeps its stock BF16 dense path**; the RDNA4 comment's
"rocBLAS costs a third of the prefill" is gfx1201-specific — gfx11's rocBLAS BF16 Tensile is faster than the
exact-order MMB tile.  No code change; no new env.

### (b) BF16 router 512-expert topk-moe verify fold: clean r696 = `plain topk`; the I6 patch folds it

Clean r696 `GGML_CUDA_ROUTER_TOPK_LOG=1 GGML_CUDA_DISABLE_GRAPHS=1` census on both boxes: the MTP draft's **F32**
router is `folded` (r696 I4), the main model's **BF16** router is `T 1/2/3/4 -: plain topk` on both boxes
(`r697-i9-flashnext-{halo,fingon}-census-mtp.log`).  With the session-7 I6 scratch patch
(`patches/2026-12-30-i6-moe-plumbing-rdna3.diff`, sha256 `c1c87def…`) applied to `fingon`, the census reads
`router_topk_moe census: device 0 n_experts 512 T 1/2/3/4 bf16: folded` (the gfx1100 arm the I6 record owed now
measured: `r697-i9-fingon-i6-census.log`).  Oracles/timing in the I6 section below.  **Decision: covered by the
I6 patch (awaiting the fold decision); no I9-specific change.**

### (c) BF16 HC paths: covered on RDNA3 both boxes; `gate-hc-fusions.sh` on Flash-Next

`gate-hc-fusions.sh` on Flash-Next (`--types` -> `mixer: bf16, class: FUSED mixer (BF16 hc_attn_down),
lowrank: 320`) on `halo` and `fingon` (`r697-i9-{halo,fingon}-hcfusions.log`):

* **all 10 arms byte-identical: `114 chars sha=4c3e25f4ca2b`** (chain_chain, mix_op, comb_op, both_ops,
  cuda_fuse_off, dsv4_pre_op, dsv4_post_op, all_ops, ops_no_post, defaults) -> the fused HC ops and the DSV4
  pre/post ops are byte-identical to the true chain on the BF16 class on both gfx11 arches.
* **BF16 up-kernel census**: default `[bf16-band320]`; `GGML_CUDA_HC_UP_PRELOAD=0` -> `[]` (non-vacuous).  So the
  Flash-Next BF16 HC mixer is served by the fused BF16 HC up kernel (not the plain MMVF GEMM) on both boxes.
* **hc_gate_mix**: `mode=0` silent; `mode=1` (default) silent — `hc_*_up` is BF16 and BF16-WMMA gate-mix is
  opt-in `LLAMA_HC_GATEMIX=2` on **every** arch (numeric policy); `mode=2` fires on both boxes:
  `dev=0 mode=2 calls=95 (f32_xn_2d=95) wtype=(iq4_nl=0, q8_0=0, bf16=95)`.
* **DSV4_HC_POST -> RMS_NORM -> MUL** fusion: on 279 lines, off (`GGML_CUDA_HC_POST_RMS=0`) silent.
* shexp fold reported n/a on the main model (its shared-expert gate ADD is not the `block_out` of a fused
  combine+mix); the `hc_shexp_fold: h_nextn q8_0 tokens 1 K 2560` line fires on the MTP draft block in the MTP
  census runs on both boxes.
* GPU fault journal clean on both boxes.

Two **non-HARD signals** of this gate on this class, reported as findings (not delivery code changes):
1. the built-in numeric-arm anchor set (`chain_chain=2913056a7b48 …`) is the IQ4_NL-class anchor — for another
   model/EXTRA_ARGS the gate needs `SOFT_EXPECT=""` (documented in its header); with it, all HARD arms pass.
2. the **launch-pipelining census arm fails its stand-down check on any BF16-hc class**: the BF16 mixer's
   `hc up:` INFO line (`hc-mix.cu:2340/2523`) carries no `pipe=` field, so `pipe_fields` returns
   `"- - - - - -"` and the gate's `off_set != "0 0 0 0 0 0"` branch reports
   `FAIL: GGML_CUDA_HC_MIX_PIPE=0 reads pipe=- …` on both gfx1100 and gfx1151.  The `pipe=` census only exists
   for the Q8_0/IQ4_NL fused `HC_MIX` class (`hc-mix.cu:2964`); the BF16 class has no `HC_MIX` pipe decision, so
   this is a gate calibration gap for BF16-hc classes (the arch question it asks is covered by the up-kernel
   census arm above).

### (d) PLE host/CPU paths: verified on both boxes (lazy manager default + host gather arm on halo)

* Default (both boxes): unified PLE manager active on `per_layer_token_embd` (26.8 GiB, CPU): `unbounded, budget
  unbounded, transport buffered, pageable`; teardown census identical on both boxes
  (`0 hits, 85072 misses, 7656480 bytes read, 0 prefetched, 0 evictions, 0 fallbacks, 0 errors`; MTP runs
  85184/7666560).  On `fingon` `-lm dio --lazy-mode on` keeps the unbounded manager on buffered reads (r639
  rule) and the expert pool fills `O_DIRECT`.
* Host-gather host-resident arm (`--lazy-mode off`, table gathered on the host in `set_input`): `halo`
  `gate-ple-advise-once.sh` with Flash-Next **PASS 13/13** (`r697-i9-halo-pleadvise.log`): text byte-identical
  ref/off and dec/decoff (`166 chars 97a8c2a4929b`, `50 chars 8e7cb6422ad1`); `ref: 25231 of 84832 calls skipped,
  largest batch 32768 rows`; 2 reclaim resets; `off`: 84832 calls, 0 skipped, 1.42x ref; decode cut holds
  (976 calls, 672-row batch); GPU faults clean.  Not reachable on `fingon` with Flash-Next: the table would have
  to be RAM-resident (26.8 GiB) on top of the 40.9 GiB pinned host-expert pool (> 57 GiB available) — recorded
  as the hardware/placement bound; the lazy-manager path is what runs there.
* PLE conv fold: `gate-ple-conv.sh` **PASS on both boxes** (`r697-i9-{halo,fingon}-pleconv.log`):
  `PLE_CONV_DIRECT` fires with `C=10240 T=2 H=9 K=4 dil=3 tail_from=2`, text identical over 3 fused + 3
  reference runs (`82 chars a753000294c9` on both boxes), `GGML_CUDA_PLE_CONV_FROM_CONCAT=0` and
  `GGML_CUDA_PLE_CONV_MIN_T=256` both inert at 8 tokens, GPU faults clean.  (Note: on `fingon` the gate counted
  the unserved iGPU's `/sys/class/drm/card1` and labelled the arms `0,1:tensor`/`0,1:layer`; the r401 device
  filter ran them on the single served gfx1100, so both arms are the same single-device run — finding noted.)

## I9.2 — q8_0 indexer keys / indexer path: verified on both boxes, no remaining RDNA3 gap

* Flash-Next's indexer KV cache takes the `-ctk` type (`creating indexer KV cache, size = 262144 cells`,
  keys-only) = **Q8_0** under the campaign shape.  The fused prefill `LIGHTNING_INDEXER` op gets the pooled F32
  keys (chain: `ggml_get_rows` dequantizes the Q8_0 cache; decode band: fused `INDEXER_SCORE`/`INDEXER_FILL`
  reads the raw Q8_0 cache rows directly), and NemoChonk's raw-key `k_q8` WMMA4 branch shipped in r696 I5 B.
* Op matrix both boxes: `LIGHTNING_INDEXER` **374/374** (incl. the `type_K=q8_0` subset **30/30** on both),
  `INDEXER_FILL` **22/22**, `INDEXER_TOPK` **14/14** (`INDEXER_SCORE`/`LIGHTNING_INDEXER_TOPK` have no
  test-backend-ops cases); `r697-i9-opmatrix-indexer{,-q8}-{fingon,halo}.txt`.
* Model arms (clean r696): greedy text identical across default / forced fused (`LLAMA_QSA_SCORE_WMMA=1`) /
  forced chain (`=0`) on both boxes: **`82 chars sha=7a8734a9f1a6`**; halo `GGML_CUDA_LIGHTNING_INDEXER4_Q8=0`
  also `7a8734a9f1a6` (inert on Flash-Next's path, as expected).
* Timing (interleaved 2 rounds, `-r 1`, `-p 2048,8192,16384 -n 0`; `-ub 2048`):
  * halo (default = fused WMMA4 on RDNA3_5) vs forced chain: pp2048 864.9 vs 862.9 (flat), pp8192 **962.0 vs
    956.7 (+0.6 %)**, pp16384 **974.2 vs 967.7 (+0.7 %)** (`r697-i9-halo-indexer-ab.txt`).
  * fingon (host-expert, clean-r696 default = chain below the 64 MiB score threshold) vs forced fused: pp2048
    1041.7 vs default 1041.7 / forced chain 1066.4 (noise), pp8192 1057.3 vs default 1052.2 / chain 955.1,
    pp16384 1067.3 vs default 999.6 / chain 1071.2 — the fingon prefill is host-stream bound at ±10 %
    (`r697-i9-fingon-indexer-ab.txt`); no regression from the fused arm and text identical.
* **Decision:** the q8_0 indexer-key path is covered on both boxes (op matrices + model anchor + no-timing-gap);
  the gfx1100 fused-indexer default policy is the already-recorded I2 candidate (`LLAMA_QSA_SCORE_WMMA`
  threshold 64 MiB -> 0, §S12; Flash-Next forced-fused is text-identical and no slower, consistent with I2).
  No new code; no remaining I9 RDNA3 gap.

## I9.3 — 512-expert / 10-used MoE plumbing on Flash-Next

* **Routed MMQ/MMB (clean r696, both boxes):** `MMB_ROUTED_EXACT_CENSUS` is **identical on both boxes:
  `launches=576`** — `iq4nl gemm 54/54` (down IQ4_NL), `q20 gemm 90/90` (down Q2_0), `iq3s glu 39/39`,
  `iq3xxs glu 18/18`, `iq2s glu 30/30`, `iq2xs glu 30/30`, `iq2xxs glu 27/27` (big/small pairs; every routed
  tensor of Flash-Next served by the exact gfx11 INT8-WMMA kernels from r692/r696).  `MMB_CFG`:
  `gfx1100 big_q4k_only=1 f32split=0`, `gfx1151 big_q4k_only=0 f32split=1`, both `routed=1 gatemix=1 bf16w=1`.
  Op matrix `MUL_MAT_ID` per Flash-Next routed type on both boxes (with `GGML_CUDA_MMB_MIN_T=1`): iq2_xs 19/19,
  iq2_xxs 88/88, iq3_s 27/27, iq2_s 14/14, iq3_xxs 14/14, iq4_nl 22/22, q2_0 79/79, each firing its census
  (`r697-i9-opmatrix-mulmatid-{fingon,halo}.txt`).
* **`mm_ids_helper_512_10`:** clean r696 admits RDNA3_5 only (`mmid.cu`); with the I6 scratch patch on `fingon`
  it fires on Flash-Next (`I9_MMID512 n_tokens=42 n_experts=512 n_used=10`, 4 capped debug hits in
  `r697-i9-fingon-i6-text-default.err.log`) and the A/B prefers it: pp2048 **1110.3 / 1110.7 vs 1094.6 /
  1097.9 (+1.2..1.5 %)** with `GGML_CUDA_DISABLE_MMID_512=1` (2 interleaved rounds, `-r 1`), pp512 noisy
  (host-fill bound: 372.1/374.8 vs 371.2/343.8).
* **Routed-compact MMQ:** with the I6 patch on `fingon` it fires for **all 7** Flash-Next routed types:
  `I9_COMPACT_ROUTED type={iq2_s,iq2_xs,iq2_xxs,iq3_s,iq3_xxs,iq4_nl,q2_0} J=16 n_experts=512`
  (`r697-i9-fingon-i6-census.log` / `.err.log`); at ub256 A/B vs `GGML_CUDA_DISABLE_MMQ_ROUTED=1` pp2048
  196.9/195.0 vs 168.0/193.9 (round-1 off-arm outlier; pp512 flat 196.5/194.5 vs 195.8/193.7) — noisy on the
  host-expert stream; the clean Qwen4 ub256 record stands (+0.45/+0.68 %, §S11).
* **Topk-moe verify fold (512 experts, BF16 router):** I6 scratch patch folded on `fingon` (census above);
  `fingon` timing (2 interleaved rounds, `-r 1`, `-p 512 -n 128`): tg128 **50.84/50.42 vs 50.15/50.41**
  (verify-off) = **+0.7 / +0.0 %**, pp512 flat (371.5/371.3 vs 373.2/371.7) — consistent with the `halo`
  session-7 +0.45 %.  (`r697-i9-fingon-i6-ab.txt`.)
* **Shared-expert paths:** the tensors are mixed-type per layer (see inventory; down is IQ4_NL 18 + **Q2_0 30**,
  gate/up IQ4_XS/IQ3_S/Q4_K/Q5_K/Q6_K, gate scalar `ffn_gate_inp_shexp` BF16 M=1) and all load/run on both
  boxes (`7a8734a9f1a6`; the BF16 dense census shows the M=1 K=2560 gate GEMM).  **Router+shared-expert-down
  co-launch:** clean r696 cannot arm the main model's co-launch because its BF16 router is not admitted to the
  fused router+topk path on RDNA3 (the single `0 co-launched, 1 declined` line is the MTP draft's Q8_0 shexp
  down, which declines because the gfx1100 Q8_0 MMVF policy sets `small_m=1` and the co-launch requires
  `!small_m`).  With the I6 patch the BF16 router is admitted and the main-model IQ4_NL shexp down **co-launches
  at T=1..4**: `GGML_CUDA_ROUTER_TOPK_SHEXP_DOWN: 1 co-launched, 0 declined` and the temporary guard print shows
  every term satisfied (`type=iq4_nl ncols=1..4 dstm=1 ids=0 nbytes=0 bny=1 bnz=1 bdx=32 bdy=8 bdz=1 nwok=1
  nexp=1 rtype=1 lntok=ncols`).  So the session-7 "graph-order reach gap" is, on Flash-Next, a BF16-router
  admission dependency that the I6 patch already solves — residual: the MTP draft's Q8_0 shexp down at T=1
  still declines via `small_m=1` (gfx1100 Q8_0 small_m row-block policy vs the co-launch's `!small_m` guard).
* **Decision:** all Flash-Next MoE plumbing verified on both boxes; the clean-r696 paths are correct and the
  three I6 admissions (BF16-router fold, `mmid_512_10`, routed-compact IQ bands) all fire and help on Flash-Next
  gfx1100 as well as halo -> supports the existing I6 patch's fold case; no I9 change.

## I9.4 — PLE host/CPU path and Q2_0 dense coverage

* PLE host/CPU: see I9.1(d) — lazy manager (both boxes), host-gather arm (`gate-ple-advise-once.sh` halo pass),
  PLE conv fold (`gate-ple-conv.sh` pass both boxes), `ple_key`/`ple_value` BF16 and `ple_conv1d` F16 reach the
  model graph (text anchor + PLE census), and the BF16 dense refutation above means `ple_key`/`ple_value` stay
  on stock BF16 GEMMs on RDNA3 (no RDNA4-only gate).
* **Q2_0 dense coverage:** Flash-Next has **dense Q2_0** — the shared-expert down projection
  `ffn_down_shexp.weight` is Q2_0 in 30 of 48 blocks (the other 18 are IQ4_NL).  Dense Q2_0 is supported on
  both arches by stock MMQ (`ggml_cuda_should_use_mmq` includes `GGML_TYPE_Q2_0`; `mmq.cuh` load tiles
  `ggml_cuda_mmq_load_tiles_q2_0`) and MMVQ (`mmvq.cu` `case GGML_TYPE_Q2_0`), and there is **no RDNA4-only
  dense Q2_0 path** in the tree (MMB's dense type mask and dense kernel switch do not include Q2_0; the
  routed-exact Q2_0 kernel is r692's, `q20` census 90/90 routed).  Op matrix both boxes:
  `MUL_MAT -p type_a=q2_0` **85/85** (and `MUL_MAT -p type_a=bf16` **451/451**); the model itself exercises the
  30 dense Q2_0 shared-expert downs on every run (`7a8734a9f1a6` identical on both boxes; routed Q2_0 down
  exact KLD `-0.000000 / 100.000 %` recorded in §S5/r692 Flash-Next).  **Decision: covered, no RDNA3 gap.**

## I9.6 — QSA3 GQA-12 / shared-code QSA checks

* `gate-qsa-multiseq-purity.sh` on `halo` with Flash-Next (GQA-12): **GATE PASS 21/21 checks, 0 HARD
  failures** (`r697-i9-halo-multiseq.log`): all 6 shapes (4x4, 10x1, 2x512, 4x256, 2x4, 2x1) + the shared-prefix
  4x4 arm read derived == mask bit-identical (joint hashes `dc31f5ea95ac0383`, `340f987d4f9d6783`,
  `99f179240fe03244`, `718cee60c124c7a6`, `caadcb58c9a298b9`, `b07d8bd78153a12d`, `309771a8d72f8f83`), and every
  derived arm's census reports `derived_vis=1 multiseq=1` (2x512/4x256 reach the qsa3 packed-block WMMA kernel on
  the gqa-12 model).
* gfx1100 arm of that probe is not reachable: `test-qsa-multiseq-purity` has no host-expert flags and Flash-Next
  on `fingon` needs `-ncmoe 48` (and would put the 26.8 GiB PLE table on a 24 GiB card without `-ot`); the
  shared-code QSA purity on gfx1100 is covered by the Qwen4 GSQ 12/12 run (§S1, r691) + `FLASH_ATTN_QSA`
  **53/53** on both boxes (clean r696, `r697-i9-opmatrix-other-{fingon,halo}.txt`).
* The `FLASH_ATTN_QSA` 53/53, `HC_MIX/HC_COMBINE/DSV4_HC_*` 148/148, `LIGHTNING_INDEXER` 374/374,
  `INDEXER_FILL` 22/22, `INDEXER_TOPK` 14/14, `MUL_MAT q2_0` 85/85, `MUL_MAT bf16` 451/451 op matrices were all
  run on clean r696 on both boxes this session.

## The one candidate port tested and REFUTED: `mul_mat_vec_f_vb` on gfx11 (instrument only)

`mmvf.cu`'s short-row warp-per-row BF16/F32 `mul_mat_vec_f_vb` kernel (docstring names "the 10240 x 320 BF16
hyper-connection up-projection of Flash-Next GSQ: 23.6 -> 14.1 us per token") is gated
`GGML_CUDA_CC_IS_RDNA4(...)`.  Relaxing the gate to `RDNA3 || RDNA4` is a one-line patch
(`patches/2026-12-30-i9-mmvf-vb-gfx11.diff`, sha256 `5ca672e625fb5398c742b3ae35904bb91f431627c7e658d7399d045b4058eeae`),
built and A/B'd against the clean r696 binary on both boxes (binary swap, interleaved, pins; text byte-identical
`7a8734a9f1a6` both boxes):

| model (box) | test | clean r696 (t/s) | +vb gfx11 (t/s) | delta |
|---|---|---:|---:|---:|
| Flash-Next halo (3 rounds) | pp512 | 536.6 (532.4/540.6/536.8) | 539.5 (535.7/538.8/544.0) | +0.5 % (noise) |
| | pp2048 | 888.6 (888.6/888.0/889.1) | 889.7 (892.2/887.4/889.6) | +0.1 % (flat) |
| | tg128 | 33.43 (33.41/33.43/33.45) | 33.24 (33.38/32.88/33.47) | **-0.6 %** |
| Flash-Next fingon (2 rounds) | tg128 | 46.70/48.00 | 46.71/46.85 | flat |
| | pp512/2048 | 369.8/371.5, 1089/1094 | 370.6/371.1, 1092/888* | flat (*host-stream outlier) |

**Why flat:** the only Flash-Next shapes that satisfy the vb gate (`niter_best == 1`, `nrows >= 3072`) are the
two HC up projections `hc_{attn,ffn}_up` [320, 10240] per block (router M=512, down M=320, `ple_*` K=2560/M=2560
excluded by the shape predicates).  On the default Flash-Next BF16-hc graph those tensors are **served by the
fused BF16 HC up kernel**, not the plain MMVF GEMM — `gate-hc-fusions.sh` shows `hc up: up=bf16-band320` firing
on both boxes — so the relaxed gate is unreachable on the default graph (it would be reached only with
`LLAMA_HC_MIX_BF16=0` chain arm, which is not the shipping default).  **Decision: not promoted**; the patch is
kept as an instrument (`patches/README.md`).

## Findings / open questions (reported before any delivery-affecting commit)

1. **`scripts/gate-hc-fusions.sh` pipe-census arm is mis-calibrated for BF16-hc classes** (both gfx1100 and
   gfx1151): the BF16 mixer's `hc up:` line has no `pipe=` field, so the gate reads `pipe=- - - - - -` and fails
   `GGML_CUDA_HC_MIX_PIPE=0 reads pipe=- …`.  Not a model/gate defect of the delivery; the BF16 class has no
   `HC_MIX` pipe decision (that census lives on the Q8_0/IQ4_NL fused `HC_MIX` class).  Its built-in numeric
   anchors are also IQ4_NL-class specific (needs `SOFT_EXPECT=""` for another model/EXTRA_ARGS, documented).
2. **`scripts/gate-ple-conv.sh` counts an unserved iGPU** in `/sys/class/drm/card*` on `fingon` and creates
   `0,1:tensor`/`0,1:layer` arms that the r401 device-table filter collapses onto the single served gfx1100
   (both arms run the same single-device arm; harmless but the arm labels are misleading).
3. **`c.bf16_dense` (RDNA4-only) must not be ported**: measured -16.5 % pp2048 on gfx1151, -6.3 % pp2048 /
   -3.4 % pp512 on gfx1100, -13.5 % with hipBLASLt on.  RDNA3 stays on rocBLAS/hipBLASLt/MMVF for BF16 dense.
4. **`mul_mat_vec_f_vb` gfx11 port**: bit-identical, flat; unreachable for its only eligible Flash-Next shapes
   (fused BF16 HC up kernel serves them).  Instrument only.
5. **I6 patch's Flash-Next gfx1100 arm** (now that the model runs there): BF16-router fold tg128 +0.3..0.7 %,
   `mmid_512_10` pp2048 +1.2..1.5 %, routed-compact MMQ fires for all 7 routed types; the router+shexp-down
   co-launch also fires for the main model once the BF16 router is admitted (residual: MTP draft's Q8_0 shexp
   down declines via gfx1100 `small_m=1`).
6. **gfx1100 Flash-Next load shape**: works with `-ncmoe 48 --override-tensor 'per_layer_token_embd.*=CPU'
   --load-mode dio --lazy-mode on` (`-lme auto` pinned mirror 40925 MiB, arena 42.6 %, peak RAM 46 GiB, no swap);
   the "70.62 GiB > 64 GiB host RAM" note in the seed docs is refuted (the PLE table is never resident).

## Files / logs

* Tracked op matrices: `r697-i9-opmatrix-mulmatid-{fingon,halo}.txt`,
  `r697-i9-opmatrix-other-{fingon,halo}.txt`, `r697-i9-opmatrix-indexer-{fingon,halo}.txt`,
  `r697-i9-opmatrix-indexerq8-{fingon,halo}.txt`.
* Tracked A/Bs: `r697-i9-{fingon,halo}-bf16dense-ab.txt`, `r697-i9-halo-bf16dense-hlt-on.txt`,
  `r697-i9-{fingon,halo}-indexer-ab.txt`, `r697-i9-fingon-i6-ab.txt`, `r697-i9-vb-{fingon,halo}-ab.txt`.
* Raw logs (untracked, `results/*.log`): censuses (`r697-i9-flashnext-{halo,fingon}-census{,-mtp}.log`), text
  anchors/arms, gate transcripts (`r697-i9-{halo,fingon}-hcfusions.log`, `...-pleconv.log`,
  `r697-i9-halo-multiseq.log`, `r697-i9-halo-pleadvise.log`), the scratch I6 debug logs
  (`r697-i9-fingon-i6-*.log`), the load/memory sample, and the vb text logs.
