# r692 — NemoChonk I4 session 2 on gfx1100 (`fingon`)

Date: 2026-12-29.  Delivery tree: `v20-96585a55b-r692` (tree
`527906a1f3115d23c46d4bb12416fec5a020eabd`, derived tip `e0e7ee1df`, base `96585a55b`); build
`e0e7ee1df` + experimental diff on `fingon` (`~/llama.cpp/build-rocm`, gfx1100, ROCm 10.2).
**Experimental only:** all patches are campaign backups under `../patches/`; nothing is folded into the
delivery, committed, pushed, tagged or released, and no block/env/option/TODO was created.  The maintainer's
go-ahead is required before promotion.

## Pins and shape

NemoChonk Nano-95B-A7B Preview (`MXFP4` and `GSQ-RCO-IQ3_S`), host-expert shape:
`HIP_VISIBLE_DEVICES=0 MOE_EXPERT_HEATMAP=load ROCBLAS_USE_HIPBLASLT=0`, `-ngl 99 -ncmoe 40 --host-experts
auto -lm dio -ctk q8_0 -ctv q8_0 -b 2048 -ub 512`.  Greedy text: `prompts/prose-rdna-boosts.txt -n 16 --seed
42 --temp 0 --single-turn --no-display-prompt` (no `-lv`).  Cross-family: Qwen4-35B-A3B GSQ-RCO-IQ3_S
(`~/.cache/rdna-boosts/scratch/qwen4-gsq-rco-iq3-s/`).  The companion gfx1151 arm is
[`r692-nemochonk-i4-session2-halo.md`](r692-nemochonk-i4-session2-halo.md).

Base for the six new per-group diffs: r692 + the previous campaign combined diff
`../patches/2026-12-29-nc-i4-fusions-rdna3.diff` (the four session-1 groups).

## 1. HC `write_read_norm=0` residual — root cause (no code change)

Instrumented `hc_write_match` temporarily on `fingon` (debug reverted).  On MXFP4 every HC write fails at
the tiny-K predicate: `HCWDBG ... fail4 tinyok B(F32 1x3 ...) A(t30 3x3 ...)` — `A->src[0]` is **BF16**
(type 30).  `ggml_cuda_mul_mat_tiny_k_ok` requires F32 src0, and the standalone tiny-K kernel is F32-only.
GGUF check confirms the pack difference:

| pack | `hc_*_mix` type | write/write+read folds |
|---|---|---|
| MXFP4 | BF16 (type 30) | declined at `tiny_k_ok` (720 attempts in the short run) |
| GSQ-RCO-IQ3_S | F32 (type 0) | **fire**: `hc_write_read_norm_q8_1: rows 2 x 3072`, `ggml_cuda_hc_write: 76 fused writes, 76 with the read` |
| UD-Q8_K_XL (halo) | F32 (type 0) | same F32 mix class |

So it is not graph order, matcher shape or a split boundary: the fold already fires for F32-mix packs on
RDNA3; MXFP4's BF16 mix is outside the tiny-K matcher's contract (identical on RDNA4).  Recorded as a reach
gap; extending tiny-K to BF16 mix would be a new arithmetic path and was not blind-flipped.

## 2. Norm narrow form (`GGML_CUDA_RMS_NORM_NARROW`, step-6 bit 7)

Patch `../patches/2026-12-29-nc-norm-narrow-rdna3.diff` (sha256 `9902b5f5...`): compile the one-warp narrow
form in the RDNA3 device pass (`#if defined(RDNA2) || defined(RDNA3) || defined(RDNA4)`), admit RDNA3/RDNA4
in `rms_norm_f32_dispatch`, and extend the existing `LLAMA_NEMOCHONK_STEP6_CENSUS` report with
`NEMOCHONK_STEP6_RMS_NORM dev=... narrow=N small_wide=M` (no new env).

* **Reach:** Qwen4 GSQ fires `narrow=30` on default; NemoChonk MXFP4/GSQ on `fingon` default has narrow=0
  because the GDN tail-prefill fold consumes the same RMS_NORM nodes, and `narrow=128` with
  `GGML_CUDA_GDN_TAIL_PREFILL=0 GGML_CUDA_NC_GDN_TAIL=0` (halo default fires `narrow=96` and tail-off 128).
* **Text:** Qwen4 GSQ default vs `GGML_CUDA_RMS_NORM_NARROW=0` both `97 chars sha=01bd36d716b0`; NemoChonk
  MXFP4/GSQ both `86 chars sha=03538c6bf922` (halo arm also).
* **KLD** (`gate-prefill-logits.sh --ab "GGML_CUDA_RMS_NORM_NARROW=0"`, Qwen4 GSQ, kv q8_0, ctx 512, chunks 4,
  ub 512, pin `ROCBLAS_USE_HIPBLASLT=0`; `r692-session2-fingon-i2-qwen4-kld.log`): base PPL 5.5220, candidate
  **-0.000009 mean KLD / 100.000 % same-top-p**, PASS; GPU faults clean.
* No timing arm was split on fingon (masked by the GDN tail fold); halo timing is in the companion record.

## 3. (Deferred to the halo record) gfx1151 GDN gate/beta / rows gap

Patch `../patches/2026-12-29-nc-gfx1151-gdn-gb-rows.diff` (sha256 `42e9b8af...`) is validated in
[`r692-nemochonk-i4-session2-halo.md`](r692-nemochonk-i4-session2-halo.md); it is the RDNA3/RDNA3_5
gate-relaxation + RDNA3_5 q8gb warp-count adaptation.

## 4. mmvq decode folds

Patch `../patches/2026-12-29-nc-mmvq-folds-rdna3.diff` (sha256 `339a366e...`): GDN epi direct admits RDNA3;
row concat admits the RDNA3_5 table and uses table-aware small_m/rpb config (RDNA3_0 keeps its
small_m/two-row/wave-pad rules); `verify_band_arch` admits RDNA3_5; concat elision (`CAT`) admits RDNA3;
mixed cat2 Q6_K admits RDNA3_5 (RDNA3_0's Q6_K 8-warp vs K-quant 1-warp mismatch keeps it out); GLU→Q8_1
mmid admits RDNA3; `ggml_cuda_gdn_epi_verify_try_fuse` admits the RDNA3_5 table.  Existing kill switches
unchanged; census lines under existing `GGML_CUDA_GDN_EPI_LOG=1` (`row_concat_cat2:`, `glu_q8_1_mark:`).

* **Reach (fingon, `r692-session2-fingon-mxfp4-census.log`):** MXFP4 `gdn_epi: decode q8_0 rows 24 K 3072
  tokens 1`; GSQ `row_concat_cat: rows 3072 9216 4608 into one concat, tokens 1`; Qwen4 GSQ
  `glu_q8_1_mark: mm q8_0 tokens 2`, `row_concat_verify: q8_0 rows 512 512 tokens 2`.  `row_concat_cat2` and
  `glu_q8_1_mark: mmid` did not reach on NemoChonk (dense routed/shared types and graph order; recorded
  reach gap; cat2 is ported only for RDNA3_5 because the RDNA3_0 nwarps mismatch forbids the mixed pair).
* **Text on/off:** MXFP4 default vs `GDN_EPI_DIRECT=0` both `03538c6bf922`; GSQ default vs
  `ROW_CONCAT_CAT=0` both `03538c6bf922`; Qwen4 default vs each of `GDN_EPI_DIRECT=0`, `ROW_CONCAT_CAT=0`,
  `ROW_CONCAT_MIXED=0`, `FUSE_GLU_Q8_1=0` all `01bd36d716b0`; Qwen4 + MTP draft (`--spec-type draft-mtp
  --spec-draft-n-max 2`) default vs all six switches off both `01bd36d716b0`.
* Timing is in the halo record.

## 5. q/k/v direct store + qkvz reorder

Patch `../patches/2026-12-29-nc-qkv-direct-qkvz-rdna3.diff` (sha256 `6e5ee42c...`).  Dense q/k/v types:
MXFP4 Q8_0, GSQ IQ3_S/IQ3_XXS/Q8_0, Q8_K_XL **BF16**, Qwen4 Q4_K_M Q8_0/Q5_K — so `qkv_direct_store`
is reachable only on Q8_K_XL; the Q6_K `qkvz_reorder` is inert on all three NemoChonk packs and on Qwen4
Q4_K_M.  The direct-store arch gate now admits RDNA3 only when the BF16 dense MMB exact path is active
(`GGML_CUDA_MMB_BF16_DENSE=1` on RDNA3; default is off) and `ggml_cuda_mmb_supported_mm` accepts all three
GEMMs (on RDNA3 the floor is 512 tokens); otherwise rocBLAS's BF16 compute path hits `mm.cu`'s `pref_f32`
assert.  `qkvz_reorder` arch gate admits RDNA3 (structural reorder).  Validation on Q8_K_XL is in the halo
record (model staged there only).

## 6. Router + top-k-moe fold / shared-expert co-launch

Patch `../patches/2026-12-29-nc-router-shexp-rdna3.diff` (sha256 `b916e755...`).  NemoChonk has a non-null
`exp_probs_b` selection bias and a 512-expert F32 router; the fold previously rejected any bias even though
`topk_moe_cuda_body` already supports `has_bias`.  The patch adds the bias pointer through
`ggml_cuda_router_topk_moe_{prepare,launch}` and the co-launch kernel template, admits F32 routers up to 512
experts / T=1..4 on RDNA3_0 and RDNA3_5, and admits the co-launch kernel for RDNA3 tables.

* **Census (fingon, `r692-session2-fingon-mxfp4-census.log`):** `router_topk_moe census: device 0 n_experts 512
  T 1/2/4 f32: folded x ...` (was `plain topk`); T=12/512 stay `plain topk` (T>4 limit).
* **Text:** MXFP4 default vs `GGML_CUDA_ROUTER_TOPK=0` both `03538c6bf922`; MXFP4 + MTP draft default vs
  `GGML_CUDA_ROUTER_TOPK_RDNA3_VERIFY=0` both `03538c6bf922`.
* **Co-launch reach finding:** the shexp-down co-launch matcher requires `down MUL_MAT` immediately followed
  by `router MUL_MAT`; in NemoChonk's graph the shared down is followed by the routed-norm/`latent_up`
  chain and the router node is elsewhere, so `GGML_CUDA_ROUTER_TOPK_SHEXP_DOWN` never arms (no `SHEXP_DOWN`
  line; debug trace confirmed non-adjacent node order).  Arch and bias are no longer blockers; reaching it on
  NemoChonk needs a graph reorder, recorded as an open reach item.  Gate 76's 512-expert co-launch cases use
  Flash-Next's graph order, where the matcher applies.

## 7. FFN-act Q8_1 decode + cross-split Q8_1 cache

Patch `../patches/2026-12-29-nc-ffn-act-xsplit-rdna3.diff` (sha256 `f91c6b12...`).  The decode-side MMVQ
Q8_1 fold admits RDNA3 but stands down when the downstream matmul is MMB-served (so it does not steal
`ffn_act_f32_try_fuse`'s `GGML_CUDA_MMB_FFN_ACT_Q8_1` cache path).  The cross-split xsplit producer/consumer
admits RDNA3 (the consumer `mmb_q80_i8_activation` and the exact_gfx11 routed path share the same per-32
layout).  The routed up-act epilogue (`(mxfp4_expert_mode & 9) == 9`) is **dead on every arch in r692**:
`ggml_cuda_nemochonk_mxfp4_expert_mode()` returns only 0/1, so bit 8 can never be set; not revived here.

* **Reach:** `ffn_act_q8_1: MUL_MAT rows 2 x 12288` and `MUL_MAT_ID rows 20 x 4096` fire on both MXFP4 and
  GSQ (decode); census line absent with `GGML_CUDA_FFN_ACT_Q8_1=0`.  xsplit fires on the fingon host-expert
  MXFP4 prefill: `NEMOCHONK_STEP6_CENSUS dev=0 mode=8191 act_q8_xsplit=1 producers=28 consumers=28 pending=0
  written=630.0 MiB buf=22.5 MiB (quantiser kernels skipped=28)`.  On halo GPU-resident the scheduler exposes
  no split pair (0 producers; companion record).
* **Text:** MXFP4 default vs `FFN_ACT_Q8_1=0` and vs `MMB_ACT_Q8_XSPLIT=0` all `03538c6bf922`.
* **KLD** (`r692-session2-fingon-mxfp4-xsplit-kld.log`, MXFP4 host-expert, kv q8_0, ctx 512, chunks 4, ub 512,
  `--ab "GGML_CUDA_MMB_ACT_Q8_XSPLIT=0"`, pins): base PPL 5.1012, candidate **-0.000000 / 100.000 %**, PASS;
  GPU faults clean.

## 8. MMB routed MXFP4 tiling / compact activation — reach decision (no port)

`tail_tiles`, `compact_x` and `nmx_act` are `nmx_rdna4`-only; `compact_x` (mode bit 32) and `nmx_act`
(`(mode & 9) == 9`) are unreachable even on RDNA4 because `mxfp4_expert_mode()` returns only 0/1.  The
routed row-bucket census (`LLAMA_NEMOCHONK_MXFP4_EXPERT_DEBUG=1`, T=512, both arches) is dominated by
`<32` rows per expert: typical layer `buckets[<32,32-63,64-95,96-127,128-191,192-255,>=256] = 465-497, 14-31,
0-11, 0-7, 0-5, 0-4, 0-2` (avg 10.0, 5120 rows, 512 experts).  The fixed exact_gfx11 path already serves
those with BN=128/32; BN=96/64 tail tiles would affect only a handful of experts per layer.  On the fingon
host-expert shape prefill is I/O-bound (session-1 record); on halo GPU-resident it could be measured, but
no RDNA4 reference delta for NemoChonk MXFP4 tail tiling is recorded here and `compact_x`/`nmx_act` are dead
on RDNA4 too.  Not ported; recorded as reach/priority, not blind-flipped.

## Fingon host-expert timing (combined session-2 groups)

`r692-session2-fingon-i4-6-7-ab.txt`: llama-bench `-p 512 -n 1024 -r 1`, 2 interleaved rounds, host-expert
shape, `on` = default (norm narrow + item3/4/5/6/7; qkv direct inert on Q8_0/IQ unless Q8_K_XL+BF16 dense),
`off` = `GGML_CUDA_GDN_EPI_DIRECT=0 GGML_CUDA_MMVQ_ROW_CONCAT_CAT=0 GGML_CUDA_MMVQ_ROW_CONCAT_VERIFY=0
GGML_CUDA_ROUTER_TOPK=0 GGML_CUDA_FFN_ACT_Q8_1=0 GGML_CUDA_MMB_ACT_Q8_XSPLIT=0`:

| pack | test | off | on | delta |
|---|---|---:|---:|---:|
| MXFP4 | pp512 | 532.24 / 545.54 | 562.60 / 552.55 | +1.3..+5.7 % (host-read noisy) |
| MXFP4 | tg1024 | 46.03 / 46.33 | 46.94 / 47.55 | **+1.7..+2.6 %** |
| GSQ | pp512 | 836.64 / 833.58 | 812.01 / 823.01 | -3.0..-1.3 % (host-read bound/noise) |
| GSQ | tg1024 | 71.49 / 71.11 | 72.61 / 72.87 | **+1.6..+2.5 %** |

Long generations (`-n 1024`, per the session note that short decodes on the host-offload shape are
cache-warmup noisy) were used for the decode arm; prefill remains host-I/O bound and noisy.  Both boxes were
restored to clean r692 and rebuilt after the experiments.

## Gates and artifacts

* `scripts/check-shlib-symbols.sh ~/llama.cpp/build-rocm`: all 16 libraries resolve every symbol.
* `scripts/check-gpu-faults.sh`: kernel journal clean.
* New backup patches (base = r692 + `2026-12-29-nc-i4-fusions-rdna3.diff` for the six per-group files; the
  session2 combined file is all six on that base; `...-all-fusions-rdna3.diff` is the complete set against
  clean r692): see `../patches/README.md` for sha256s.
* Raw logs: `r692-session2-fingon-*`, `r692-session2-halo-*` and the halo raw logs listed in `README.md`.
