# r692 — NemoChonk I4 session 2 on RDNA3.5 (`halo`, gfx1151)

Date: 2026-12-29.  Delivery tree: `v20-96585a55b-r692` (tree
`527906a1f3115d23c46d4bb12416fec5a020eabd`, derived tip `e0e7ee1df`, base `96585a55b`); build `e0e7ee1df`
+ experimental diff on `halo` (`~/llama.cpp/build-rocm`, gfx1151, ROCm 10.2, 123 GiB unified memory).
**Experimental only:** campaign backups only; nothing folded/committed/pushed/released.  Companion fingon
record: [`r692-nemochonk-i4-session2-fingon.md`](r692-nemochonk-i4-session2-fingon.md).

## Setup

NemoChonk packs under `/llm/models/NemoChonk-Nano/95B-A7B-Preview/`: `MXFP4/...-MXFP4.gguf`,
`GSQ-RCO-IQ3_S/...-GSQ-RCO-IQ3_S.gguf`, `Q8_K_XL/...-UD-Q8_K_XL-00001/00002-of-00002.gguf`; draft head
`MXFP4/mtp-NemoChonk-...-MXFP4.gguf`.  GPU-resident shape: `HIP_VISIBLE_DEVICES=0 MOE_EXPERT_HEATMAP=load
ROCBLAS_USE_HIPBLASLT=0`, `-ngl 99 -ctk q8_0 -ctv q8_0 -b 2048 -ub 512` (no host-expert streaming).  Greedy
text: `prompts/prose-rdna-boosts.txt -n 16 --seed 42 --temp 0 --single-turn --no-display-prompt`, no `-lv`.
Qwen4: `Q8_0` (with `dflash2-Qwen4-35B-A3B-BF16.gguf` draft) and `GSQ-RCO-IQ3_S` (scratch shard symlinks).

## Baseline text anchors

Clean-tree-equivalent anchors on this build: MXFP4 `86 chars sha=03538c6bf922`, GSQ `03538c6bf922`, Q8_K_XL
`03538c6bf922`, Qwen4 GSQ `90 chars sha=705847fd24a5`, Qwen4 Q8_0 + dflash2 `96 chars sha=711e2772efd3`.

## Item 2 — norm narrow (halo)

Patch `../patches/2026-12-29-nc-norm-narrow-rdna3.diff` (`9902b5f5...`).

* Census (`LLAMA_NEMOCHONK_STEP6_CENSUS=1`, GSQ, 243-token prompt): default `NEMOCHONK_STEP6_RMS_NORM dev=0
  narrow=96 small_wide=0`; `GGML_CUDA_RMS_NORM_NARROW=0` `narrow=0 small_wide=128`; with
  `GGML_CUDA_GDN_TAIL_PREFILL=0 GGML_CUDA_NC_GDN_TAIL=0` `narrow=128`.
* Text: GSQ default == `RMS_NORM_NARROW=0` == `03538c6bf922`.
* KLD (`r692-session2-halo-i2-narrow-kld.log`, GSQ, kv q8_0, ctx 512, chunks 4, ub 512,
  `--ab "GGML_CUDA_RMS_NORM_NARROW=0"`, pins): base PPL 5.3991, candidate **0.000000 / 100.000 %**, PASS; GPU
  faults clean.
* Timing (GSQ GPU-resident, pp512, 2 interleaved rounds, `-r 1`; `r692-session2-halo-i2-narrow-ab.txt`):
  on 1000.19 / 981.68 vs off 996.29 / 983.54 t/s (−0.2..+0.4 %, flat/noise; narrow fires 96 calls in
  prefill and the launch is small).

## Item 3 — gfx1151 GDN gate/beta + verify row folds

Patch `../patches/2026-12-29-nc-gfx1151-gdn-gb-rows.diff` (`42e9b8af...`): GDN conv verify, replay-row
decide, F32 front-gb, Q8 front-q8gb, the q8gb alloc dep and the gather-batch `grb_arch` all admit
`RDNA3 || RDNA4`; the q8gb row block is templated on warp count (2 warps on RDNA3_5, 8 on RDNA3_0/RDNA4)
and `ssm_gate_beta_q8_0_row` keeps non-participating warps out of the `nwarps`-sized shared reduction
while still reaching `__syncthreads`.

* **NemoChonk MXFP4 + MTP** (`r692-session2-halo-i3-mxfp4-mtp-census.log`): `gdn_conv_row: device 0 ... 32
  folded` on the verify graphs (previously failed the arch test); `gdn_front_gb` declines on reason 2
  (chain shape, not arch).  Text plain default/row-off/conv-verify-off and MTP default/switches-off all
  `03538c6bf922`.
* **Qwen4 Q8_0 + dflash2** (`r692-session2-halo-i3-qwen4-dflash-census.log`): `gdn_front_gb: device 0
  nodes 5408: 30 folded, 0 declined, 30 gather batches copied` (q8gb path, 2-warp block) and
  `gdn_conv_row ... 30 folded`; `gdn_epi: gate_beta_merged verify q8_0`.  Text default, `Q8GB=0`,
  `Q8GB_ROWS=0`, `REPLAY_ROW=0`, `FUSE_GDN_CONV_VERIFY=0` all `96 chars sha=711e2772efd3`.
* **Qwen4 GSQ** post-change default vs all session2 switches off both `90 chars sha=705847fd24a5`.

## Item 4 — mmvq decode folds (halo)

Patch `../patches/2026-12-29-nc-mmvq-folds-rdna3.diff` (`339a366e...`).

* Census (`r692-session2-halo-mxfp4-census.log`, `r692-session2-halo-gsq-census.log`): MXFP4
  `gdn_epi: decode q8_0 rows 24 K 3072 tokens 1`; MXFP4 and GSQ `row_concat_cat: rows 3072 9216 4608 into one
  concat, tokens 1`; both `ffn_act_q8_1: MUL_MAT rows 2 x 12288` / `MUL_MAT_ID rows 20 x 4096` (item 7).
* Text: MXFP4 default vs `GDN_EPI_DIRECT=0`, `ROW_CONCAT_CAT=0`, `ROW_CONCAT_VERIFY=0` (MTP), `ROUTER_TOPK=0`,
  `FFN_ACT_Q8_1=0`, `MMB_ACT_Q8_XSPLIT=0` all `03538c6bf922`; GSQ same (cat0 arm too).
* Timing (`tg1024`, 2 interleaved rounds, `-r 1`; `r692-session2-halo-{mxfp4,gsq}-i4-6-7-ab.txt`):
  MXFP4 default 34.02/34.04 vs item4 off (`GDN_EPI_DIRECT=0 ROW_CONCAT_CAT=0 ROW_CONCAT_VERIFY=0`)
  33.63/33.65 → **+1.1 %**; GSQ default 48.53/48.57 vs item4 off 48.46/48.46 → +0.15..0.23 % (GSQ has no
  direct epi; concat elision is the only fold there).
* Residual reach: `row_concat_cat2` (mixed Q6_K) and `glu_q8_1_mark: mmid` were not reached on NemoChonk
  packs (dense types / routed path); ported code is compiled for RDNA3_5 but unexercised here.

## Item 5 — q/k/v direct store + qkvz reorder (halo Q8_K_XL)

Patch `../patches/2026-12-29-nc-qkv-direct-qkvz-rdna3.diff` (`6e5ee42c...`).  On RDNA3 the matcher requires
`GGML_CUDA_MMB_BF16_DENSE=1` (RDNA3 default off) and all three BF16 GEMMs accepted by MMB; the RDNA3 MMB
BF16 floor is 512 tokens, so a 2500-byte prompt (T=512 ubatch) is needed.

* Default RDNA3 (BF16 dense off): matcher declines (no `qkv_direct_store`; text `03538c6bf922`).
* `GGML_CUDA_MMB_BF16_DENSE=1` on Q8_K_XL: census `NEMOCHONK_STEP5 qkv_direct_store M=3072,9216,4608
  dst_rows=16896 tokens=512` (`r692-session2-halo-i5-q8kxl-census.log`), no abort.
* Text: Q8_K_XL base (BF16 dense off) == `BF16_DENSE=1` == `BF16_DENSE=1 + GDN_QKV_DIRECT=0` all
  `03538c6bf922`.
* KLD (`r692-session2-halo-i5-q8kxl-kld.log`, Q8_K_XL, kv q8_0, ctx 512, chunks 4, ub 512, base
  `BF16_DENSE=1 GDN_QKV_DIRECT=0`, candidate `BF16_DENSE=1`, pins): base PPL 5.0869, candidate
  **-0.000010 / 100.000 %**, PASS; GPU faults clean.
* Timing (`r692-session2-halo-i5-qkv-ab.txt`, Q8_K_XL, pp512, 2 rounds, `-r 1`, both arms BF16_DENSE=1):
  on 671.07 / 673.31 vs off 655.55 / 662.58 t/s → **+1.62..2.05 %**.
* `qkvz_reorder` (Q6_K) is unreached on the three NemoChonk packs and Qwen4 Q4_K_M (dense q/k/v not Q6_K);
  gate admits RDNA3, no measured arm.

## Item 6 — router + top-k-moe fold (halo)

Patch `../patches/2026-12-29-nc-router-shexp-rdna3.diff` (`b916e755...`).

* Census (`r692-session2-halo-{mxfp4,gsq}-census.log`): `router_topk_moe census: device 0 n_experts 512
  T 1/2/4 f32: folded x ...` on both packs (bias path); T=12/512 plain (T>4).
* Text: both packs default vs `ROUTER_TOPK=0` `03538c6bf922`; MXFP4 MTP default vs
  `ROUTER_TOPK_RDNA3_VERIFY=0` `03538c6bf922`.
* Timing (`tg1024`): MXFP4 default 34.02/34.04 vs `ROUTER_TOPK=0` 33.94/33.93 → **+0.26 %**; GSQ default
  48.53/48.57 vs off 48.36/48.29 → **+0.35..0.58 %**.
* Co-launch reach: still no `GGML_CUDA_ROUTER_TOPK_SHEXP_DOWN` line on NemoChonk — the shared down is not
  immediately followed by the router node in NemoChonk's graph (same finding as fingon); arch and bias are no
  longer blockers.  The bias-capable co-launch kernel is compiled for RDNA3 tables; if the graph order
  matched, the RDNA3_5 Q8_0 down uses nwarps=2 and the co-launch's `down_nwarps_ok` still requires 8 or 1
  (a further RDNA3_5 gap to address if co-launch is ever reordered into reach).

## Item 7 — FFN-act Q8_1 decode + xsplit (halo)

Patch `../patches/2026-12-29-nc-ffn-act-xsplit-rdna3.diff` (`f91c6b12...`).

* Census: `ffn_act_q8_1` fires on both packs (`MUL_MAT` + `MUL_MAT_ID`); text identical default vs
  `FFN_ACT_Q8_1=0` and vs `MMB_ACT_Q8_XSPLIT=0` (`03538c6bf922`).
* Timing (`tg1024`): MXFP4 default vs `FFN_ACT_Q8_1=0` 34.02/34.04 vs 33.82/33.82 → **+0.62 %**; GSQ
  48.53/48.57 vs 48.07/48.11 → **+0.96..1.04 %**.
* xsplit: no producers/consumers on the halo GPU-resident prefill
  (`r692-session2-halo-i7-i8-prefill-census.log` has no `NEMOCHONK_STEP6_CENSUS` line; the scheduler keeps
  the routed up-act and down in one split when there is no host-expert split).  It is validated on gfx1100's
  host-expert prefill (fingon record: 28 producers/consumers, KLD PASS).  Up-act epilogue remains dead
  (`(mode & 9) == 9`, mode 0/1 in r692).

## Item 8 — MXFP4 routed tiling row distribution

`LLAMA_NEMOCHONK_MXFP4_EXPERT_DEBUG=1` at T=512 (`r692-session2-halo-i7-i8-prefill-census.log`) matches
fingon: most experts have <32 rows (extreme layer `483,14,3,3,4,4,1`; first layer `497,15,0,0,0,0,0`).
BN=96/64 tail tiles would touch only a handful of experts per layer; `compact_x`/`nmx_act` are dead mode
bits even on RDNA4.  Not ported (reach/priority finding).

## Gates / restore

`scripts/check-shlib-symbols.sh ~/llama.cpp/build-rocm` PASS (16 libraries); `scripts/check-gpu-faults.sh`
kernel journal clean.  Both boxes are restored to clean r692 and rebuilt after the experiments.
