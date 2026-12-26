# NemoChonk prefill campaign — WIP patch backup

**HISTORICAL WIP BACKUPS since r656 (2026-12-26).**  The validated campaign subset (STEP 1-3, STEP 4/4b,
STEP 5 bits 0+2, STEP 6 bits 0-12, derived causal kq mask) has been promoted into the delivery as
`v20-9c6a37dab-r656` (tree `a597a4b88d26eccda3db9ce0f240b45127350ee9`, derived tip `73de104ef`; blocks
`0000`/`0004`/`0005`/`0006`/`0007`/`0010`/`0012`/`0016`, named default-ON kill switches, see
`MEASUREMENTS.md` §23 and `DIAGNOSTIC.md` §70).  The files below are the campaign's **historical WIP cuts** on
the r655 base; do **not** apply them on top of the r656 delivery tree (the code already lives there).  The
refuted arms (STEP 4 bits 2/3, STEP 5 bit 1) remain recorded here and were intentionally NOT promoted; the
campaign stays OPEN for STEP 6 leftovers + STEP 7.

These are **campaign backups**, not delivery blocks: none is applied by `scripts/apply-all.sh`.

- Fork base: `~/llama.cpp` delivery tree commit **`b03bdd0ac`** (`rdna-boosts`, release
  `v20-9c6a37dab-r655`, tree `de2ca0be3fd4a010c9e234e7c6e64129886b31a2`), applied from the delivery base
  commit `9c6a37dab` with `scripts/apply-all.sh` (strict `git am`).
- WIP branch: `~/llama.cpp` `wip/nemochonk-prefill`, tip **`5402d8124`** (tree
  **`790d8352f8c000a17706ef5b013adcba779b9bcc`**), re-cut on the r655 delivery tree.  Earlier cuts are
  preserved here as the net diffs `nemochonk-prefill-step1-6-r646-net.patch` (r646 base) and
  `nemochonk-prefill-step1-6-r637-net.patch` (r637 base); the pre-r646 individual files were replaced by
  this r655 re-export.
  - `1236b8c05` — STEP 1A/1B sparse top-k prefill (switch `LLAMA_NEMOCHONK_SPARSE_TOPK`, default 0)
  - `3aabcd979` — STEP 2 filtered/streamed indexer + exact top-k (switch `LLAMA_NEMOCHONK_INDEXER_TOPK`, default 0)
  - `064bc6718` — STEP 3 staging/prompt-pass fixes (switch `LLAMA_NEMOCHONK_STEP3` bitmask, default 0; census `LLAMA_NEMOCHONK_STEP3_CENSUS=1`)
  - `bfa5a28f5` — STEP 4 RDNA4 MXFP4 grouped expert path (switch `LLAMA_NEMOCHONK_MXFP4_EXPERT` bitmask, default 0; census `LLAMA_NEMOCHONK_MXFP4_EXPERT_CENSUS=1`)
  - `34be9ddec` — STEP 4b tail-aware MXFP4 grouped tiling (mixed BN=128/96/64/32; bit 4 `16` restores fixed tiling for A/B; bit 5 `32` compact-order gather comparison arm, refuted; census `tiling=`; `LLAMA_NEMOCHONK_MXFP4_EXPERT_DEBUG=1` prints per-call row distributions)
  - `3a3c86fa4` — STEP 5 NemoChonk GDN front fold at prefill widths (`LLAMA_NEMOCHONK_STEP5` bit 0; census `LLAMA_NEMOCHONK_STEP5_CENSUS=1`; q/k l2 norms + q/k/value/gate pads in one launch)
  - `a40126a44` — STEP 5 bit 1 rectangular GDN scan (`LLAMA_NEMOCHONK_STEP5` bit 2): real value width op param, one scan v-block instead of two, padded state rows zeroed; exact logits but perf-neutral at 32K pinned (refuted alone)
  - `32ccb481e` — STEP 5 bit 2 q|k|v direct-store concat fusion (`LLAMA_NEMOCHONK_STEP5` bit 4): projections write directly into the two-step CONCAT destination and both CONCAT nodes are skipped; bit-identical, +4.2 % 32K / +3.6 % 64K / +3.2 % 131K shipping default
  - `275c908ce` — STEP 6 bit 0 fused routed activation + cross-split Q8_1 activation cache (`LLAMA_NEMOCHONK_STEP6` bit 0 = 1; census `LLAMA_NEMOCHONK_STEP6_CENSUS=1`; persistent 360 MiB per-context buffer; bit-identical, +4.3 % 8K / +3.9 % 32K / +3.5 % 64K / +3.0 % 131K shipping default)
  - `b4117b639` — STEP 6 bit 1 indexer masked-key skip (`LLAMA_NEMOCHONK_STEP6` bit 1 = 2): `li_topk_filter_kernel` skips a warp's whole 64-key tile when every mask value in it is `-INFINITY`, exact; census reports `mask_skipped=<keys> (<pct>)`; 32K filter kernel 726.9 -> 638.6 ms (-12.1 %)
  - `373a28cf5` — STEP 6 bit 2 GDN front 128-thread fold (`LLAMA_NEMOCHONK_STEP6` bit 2 = 4): `nc_gdn_front_kernel` runs a 128-thread block for the 128-column row (same reduction order, bit-identical); census prints `gdn_front_b128 ... nthreads=128`; 32K front kernel 396.1 -> 316.9 ms (-20.0 %)
  - `6b0e38771` — STEP 6 bit 3 prefill hc read/write + RMS_NORM + BF16 src1 fusion (`LLAMA_NEMOCHONK_STEP6` bit 3 = 8): `nmx_hc_read_norm_prefill_f32` fuses the tiny-K hyper-connection read/write + RESHAPE + RMS_NORM + MUL, writes the norm F32 output and its RNE BF16 copy into `bf16_src1_cache`; prefill `nrows >= 64` only; bit-identical, 32K profile kernel -3.04 %, shipping-default 32K median +2.79 %
  - `c733f1d42` — derived causal kq mask for the sparse direct path (`LLAMA_NEMOCHONK_DERIVED_MASK=1`, default 0; with `SPARSE_TOPK=3` + `INDEXER_TOPK=1`): replaces the packed `[n_kv, n_tokens]` kq mask with the derived visibility state (`cell_pos`/`tok_lo`/`tok_hi`) for the indexer top-k, sparse union/membership builder and flash attention; packed mask never allocated/filled/copied/read; adds the 2 % CUDA host compute-buffer margin; exact (8K/32K logits 0.000000, KLD 0.000570 / 98.968 % PASS), 299K pinned prompt eval +8.7 %, compute reserve 8995.39/5168.25 -> 3839.92/491.09 MiB; shipping default 32K +2.52 %, 64K +3.18 %, 131K +4.74 %
  - `961d260f3` — STEP 6 bits 4+5 (`LLAMA_NEMOCHONK_STEP6` bit 4 = 16, bit 5 = 32): derived-mask indexer filter bounds its 64-key K loop per 8-token block (`cell_pos` vs block `[lo_min, hi_max]`; a tile with no visible key skips K load/dequant/dot) and dequantises the indexer K cache once per op call into `half2` scratch; exact; census `filter_opt ktile_bound=1 k_tile_skipped=68864/135168 (50.9 %) k_half_predequant=1`; 32K filter kernel 653.7 -> 587.9 ms (-65.8 ms)
  - `486efdb02` — STEP 6 bit 6 (`64`) split-after-down staging prefetch in `ggml_backend_sched_split_graph`: a prefill routed host-weight down projection (MUL_MAT_ID, K > N) closes its split right after the op so the next down-table fill overlaps the long tail with the existing 2 buffers; census `split-after-down prefetch: 28 down-table split(s) closed ... graph has 86 splits`; exact; 32K +2.9 %, 64K +3.4 %, 131K +1.6 %
  - `9176e5884` — STEP 6 bit 7 (`128`) one-warp narrow `rms_norm_f32<32,4,false>` on RDNA4 for `ncols <= 128` (same reduction tree, bit-identical); 32K `rms_norm_f32` family 107.7 -> 27.7 ms (-80.0 ms); exact
  - `8f7a57293` — STEP 6 bits 8+10 (`256`, `1024`): bit 8 templates the RDNA4 BF16 chunked-GDN scan on its per-block v width `BV` and launches `BV=32` when the real value width is 64 (rectangular `v_valid`: 48 blocks, half the v work per block, same WMMA k order; model op param 3 set); bit 10 stages the KKT gram kernel's K rows once in BF16 LDS instead of re-reading from global per tile; exact; 32K scan 316.9 -> 270.6 ms (-46.3 ms), kkt ~199.6 -> 170.9 ms; census `gdn_scan_bv32 nv=64 S_v=128 blocks=48 threads=256`, `kkt_stage_k hg=1 H=24 ...`
  - `87559e762` — STEP 6 bits 9+11 (`512`, `2048`): bit 9 fuses the NemoChonk GDN prefill tail (`CONT(last-step view) -> SILU(z) -> MUL -> RMS_NORM -> MUL(norm weight)`) into one warp-per-(head,token) kernel writing F32 + RNE BF16 `bf16_src1_cache` (tail 132.4 -> 43.5 ms, -88.9 ms); bit 11 lets `ffn_act_f32` write its RNE BF16 copy into `bf16_src1_cache` when feeding a dense BF16 GEMM (convert 86.7 -> 23.5 ms, net -48.6 ms); exact
  - `5402d8124` — STEP 6 bit 12 (`4096`): fuses the NemoChonk GDN prefill conv (+silu, with state snapshot writes) with the following front chain (`RMS_NORM(q view)->SCALE->PAD(q)`, `RMS_NORM(k view)->SCALE`, `PAD(value)`, `PAD(gate)`) into `nc_gdn_conv_front_qk_kernel` (one warp per 128-channel head row, 12 blocks) plus `nc_gdn_conv_front_v_kernel` (one warp per 64-channel value row, 9 blocks); the 67.6 KB/token F32 `mixed` conv+silu output is never written or re-read; graph_optimize alloc deps hold `x_root`/state/gate until the gate PAD with a compute-time span overlap check; exact (explicit rounding barrier on `yv*yv`), 8K/32K logits 0.000000, KLD 0.000570 / 98.968 % PASS, MTP and rs-depth PASS; census `NEMOCHONK_STEP6 conv_front_fused C=16896 T=8188 nh=24 r=3 nv=64 qk_blocks=12 v_blocks=9 snaps=1`; 32K paired profile conv+front 584.7 -> 371.7 ms (-213 ms), total kernel -188.7 ms (-2.56 %); 32K bench 4439.5 -> 4549.6 tok/s (+2.48 %), 131K 3213.5 -> 3285.7 (+2.25 %), 64K flat; 299K pinned compute buffer 3839.92 -> 4420.72 MiB (+580.8 MiB from the held `x_root`), host 491.09 MiB, arena 17473.9 MiB > floor, prompt eval 1228.9 tok/s (+10.0 %)
- **r655 rebase note (§22):** `0004` (STEP 4) needed one semantic merge against r655's RDNA3/RDNA4
  extensions: r655 makes the fused FFN activation default-on for RDNA3/RDNA4 (`mmb_ffn_act_q8_1_impl` and
  `ggml_cuda_ffn_act_f32_try_fuse`), subsuming STEP 4 bit 1's narrower RDNA4 condition, and removed the
  RDNA3_5-only MXFP4 restriction in `ggml_cuda_mmb_supported_mmid` while keeping RDNA4 on stock MMQ.  The
  merge keeps r655's `RDNA3 || RDNA4` FFN-act admission and RDNA3 default routed predicate, and retains
  STEP 4's default-off `nmx_rdna4` bypass (`LLAMA_NEMOCHONK_MXFP4_EXPERT` bit 0, `t_min=64`) on RDNA4.
  No WIP mechanism was dropped; the other 18 patches applied with offsets only.  On the r655 base all
  oracles are identical to r646 (pinned 8K `77e8cc853f26`, prod 8K `c9756d944848`, 8K/32K logits
  0.000000, KLD 0.000570 / 98.968 % PASS, MTP/rs-depth PASS, decode unchanged; 32K bit-12 +3.01 %,
  131K +1.73 %, 64K flat; paired 32K profile 7362.1 -> 7164.4 ms, conv+front 586.3 -> 371.6 ms).
  The earlier r646 semantic merge note (STEP 1 `fattn-mma-f16.cuh` per-sequence derived mask
  `derived.for_sequence(...)` + `derived_seq`/`membership_tile`) still applies to commit `1236b8c05`.
- The earlier r637 cut was `795825b6c..1f6f8988e` (`nemochonk-prefill-step1-6-r637-net.patch`); the r646 cut
  was `980a905a3..fb2137072` (`nemochonk-prefill-step1-6-r646-net.patch`).  Both are historical.

Files:
- `0001-step1-sparse-topk-attention.patch` — STEP 1 commit (`1236b8c05`).
- `0002-step2-filtered-indexer-topk.patch` — STEP 2 commit (`3aabcd979`).
- `0003-step3-staging-prompt-pass.patch` — STEP 3 commit (`064bc6718`).
- `0004-step4-rdna4-mxfp4-grouped-expert.patch` — STEP 4 commit (`bfa5a28f5`; r655 semantic merge).
- `0005-step4b-tail-aware-mxfp4-tiling.patch` — STEP 4b commit (`34be9ddec`).
- `0006-step5-gdn-front-prefill.patch` — STEP 5 bit 0 commit (`3a3c86fa4`).
- `0007-step5-rect-scan.patch` — STEP 5 bit 1 commit (`a40126a44`; refuted alone).
- `0008-step5-qkv-direct-store.patch` — STEP 5 bit 2 commit (`32ccb481e`).
- `0009-step6-act-q8-xsplit.patch` — STEP 6 bit 0 commit (`275c908ce`).
- `0010-step6-indexer-mask-skip.patch` — STEP 6 bit 1 commit (`b4117b639`).
- `0011-step6-gdn-front-128t.patch` — STEP 6 bit 2 commit (`373a28cf5`).
- `0012-step6-norm-bf16-fusion.patch` — STEP 6 bit 3 commit (`6b0e38771`).
- `0013-derived-kq-mask.patch` — derived causal kq mask commit (`c733f1d42`).
- `0014-step6-filter-bound-predequant.patch` — STEP 6 bits 4+5 commit (`961d260f3`).
- `0015-step6-split-after-down.patch` — STEP 6 bit 6 commit (`486efdb02`).
- `0016-step6-narrow-rmsn4.patch` — STEP 6 bit 7 commit (`9176e5884`).
- `0017-step6-gdn-scan32-kkt-stage.patch` — STEP 6 bits 8+10 commit (`8f7a57293`).
- `0018-step6-prefill-tail-ffnact-bf16.patch` — STEP 6 bits 9+11 commit (`87559e762`).
- `0019-step6-conv-front-fusion.patch` — STEP 6 bit 12 commit (`5402d8124`).
- `nemochonk-prefill-step1-6-net.patch` — combined net diff `b03bdd0ac..5402d8124` (r655 base, current).
- `nemochonk-prefill-step1-6-r646-net.patch` — combined net diff `980a905a3..fb2137072` (r646 base, historical).
- `nemochonk-prefill-step1-6-r637-net.patch` — combined net diff `795825b6c..1f6f8988e` (r637 base, historical).
- Earlier partial net diffs `nemochonk-prefill-step1-{2,3,4,4b,5,5c}-net.patch` are r637-base historical records.

Apply on a clean checkout at `b03bdd0ac` with `git am` on `0001`-`0019` (or `git apply` for the current
net diff).  All switches remain default-off; the delivery default is unchanged.  The recommended WIP
configuration is `LLAMA_NEMOCHONK_SPARSE_TOPK=3 LLAMA_NEMOCHONK_INDEXER_TOPK=1
LLAMA_NEMOCHONK_STEP3=3 LLAMA_NEMOCHONK_MXFP4_EXPERT=3 LLAMA_NEMOCHONK_STEP5=5
LLAMA_NEMOCHONK_STEP6=8191 LLAMA_NEMOCHONK_DERIVED_MASK=1` (bits 0-12).  Shipping-default 32K with
the final set on the r655 base: **4379.7 -> 4511.5 tok/s** (+3.01 % vs STEP6=4095); 131K 3245.7 ->
3302.0 (+1.73 %); 64K flat within run noise (6 pairs); paired 32K kernel profile 7362.1 -> 7164.4 ms
(-2.69 %, conv+front 586.3 -> 371.6 ms); pinned 299K 1225.7 vs 1116.8 tok/s (+9.8 %); compute buffer
4420.72 MiB + host 491.09 MiB, arena 17502.6 MiB > 8225.3 MiB floor.  Pinned 8K anchor is
`sha=77e8cc853f26`, production-default 8K is `sha=c9756d944848`.  The campaign remains **OPEN**; the
merge plan for the validated subset is reported to the maintainer and awaits approval (nothing in
delivery `patches/`, no default changed, no TODO/block change).
