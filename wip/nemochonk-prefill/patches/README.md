# NemoChonk prefill campaign — WIP patch backup

These are **campaign backups**, not delivery blocks: nothing here is in `patches/` and none is applied
by `scripts/apply-all.sh`.

- Fork base: `~/llama.cpp` delivery tree commit **`980a905a3`** (`rdna-boosts`, release
  `v20-9c6a37dab-r646`, tree `6cc48f23d5198bdef67a78c743e401f9415978cf`), applied from the delivery base
  commit `9c6a37dab` with `scripts/apply-all.sh` (strict `git am`).
- WIP branch: `~/llama.cpp` `wip/nemochonk-prefill`, tip **`fb2137072`** (tree
  **`bd0dae3613ae67d2a9a58c33a3cc4221f9c6d5ca`**), re-cut on the r646 delivery tree (the earlier r637
  cut was `795825b6c..1f6f8988e`, preserved here as `nemochonk-prefill-step1-6-r637-net.patch`):
  - `c7395fa99` — STEP 1A/1B sparse top-k prefill (switch `LLAMA_NEMOCHONK_SPARSE_TOPK`, default 0)
  - `46aaca953` — STEP 2 filtered/streamed indexer + exact top-k (switch `LLAMA_NEMOCHONK_INDEXER_TOPK`, default 0)
  - `fbe6cf9c5` — STEP 3 staging/prompt-pass fixes (switch `LLAMA_NEMOCHONK_STEP3` bitmask, default 0; census `LLAMA_NEMOCHONK_STEP3_CENSUS=1`)
  - `d58864d2a` — STEP 4 RDNA4 MXFP4 grouped expert path (switch `LLAMA_NEMOCHONK_MXFP4_EXPERT` bitmask, default 0; census `LLAMA_NEMOCHONK_MXFP4_EXPERT_CENSUS=1`)
  - `0a71c1f85` — STEP 4b tail-aware MXFP4 grouped tiling (bit 0 now uses mixed BN=128/96/64/32 tiling; bit 4 `16` restores the STEP 4 fixed tiling for A/B; bit 5 `32` compact-order activation gather comparison arm, refuted; census now reports `tiling=`; `LLAMA_NEMOCHONK_MXFP4_EXPERT_DEBUG=1` prints per-call row distributions)
  - `9022cbacd` — STEP 5 NemoChonk GDN front fold at prefill widths (`LLAMA_NEMOCHONK_STEP5` bit 0, default 0; census `LLAMA_NEMOCHONK_STEP5_CENSUS=1`; q/k l2 norms + q/k/value/gate pads in one launch)
  - `a2cbdaf58` — STEP 5 bit 1 rectangular GDN scan (`LLAMA_NEMOCHONK_STEP5` bit 2): real value width op param, one scan v-block instead of two, padded state rows zeroed; exact logits but perf-neutral at 32K pinned (refuted alone)
  - `b7faaf4dd` — STEP 5 bit 2 q|k|v direct-store concat fusion (`LLAMA_NEMOCHONK_STEP5` bit 4): projections write directly into the two-step CONCAT destination and both CONCAT nodes are skipped; bit-identical, +4.2 % 32K / +3.6 % 64K / +3.2 % 131K shipping default (census `LLAMA_NEMOCHONK_STEP5_CENSUS=1`)
  - `ecac4b895` — STEP 6 bit 0 fused routed activation + cross-split Q8_1 activation cache (`LLAMA_NEMOCHONK_STEP6` bit 0 = 1, default 0; census `LLAMA_NEMOCHONK_STEP6_CENSUS=1`; persistent 360 MiB per-context buffer; bit-identical, +4.3 % 8K / +3.9 % 32K / +3.5 % 64K / +3.0 % 131K shipping default; removes the down quantiser kernel and the F32 activation round trip)
  - `8e400c4fa` — STEP 6 bit 1 indexer masked-key skip (`LLAMA_NEMOCHONK_STEP6` bit 1 = 2): `li_topk_filter_kernel` skips a warp's whole 64-key tile when every mask value in it is `-INFINITY`, exact; census `INDEXER_TOPK_CENSUS=1` reports `mask_skipped=<keys> (<pct>)`; 32K filter kernel 726.9 -> 638.6 ms (-12.1 %)
  - `24db37467` — STEP 6 bit 2 GDN front 128-thread fold (`LLAMA_NEMOCHONK_STEP6` bit 2 = 4): `nc_gdn_front_kernel` runs a 128-thread block for the 128-column row (same reduction order, bit-identical); census `STEP6_CENSUS=1` prints `gdn_front_b128 ... nthreads=128`; 32K front kernel 396.1 -> 316.9 ms (-20.0 %)
  - `d096ecce0` — STEP 6 bit 3 prefill hc read/write + RMS_NORM + BF16 src1 fusion (`LLAMA_NEMOCHONK_STEP6` bit 3 = 8): `nmx_hc_read_norm_prefill_f32` fuses the tiny-K hyper-connection read (and the write in front of it) + RESHAPE + RMS_NORM + MUL, writes the norm F32 output and its RNE BF16 copy into `bf16_src1_cache` so the following BF16 GEMMs skip the converter; default off, prefill `nrows >= 64` only; census `STEP6_CENSUS=1` prints `NEMOCHONK_STEP6_PREFILL_NORM write_read_norm=72 read_norm=29 bf16_writes=101`; bit-identical (8K/32K logits 0.000000), 32K profile kernel 7822.7 -> 7584.6 ms (-3.04 %), shipping-default 32K median 3981.5 -> 4092.6 tok/s (+2.79 %)
  - `8a80aefdb` — derived causal kq mask for the sparse direct path (`LLAMA_NEMOCHONK_DERIVED_MASK=1`, default 0; with `SPARSE_TOPK=3` + `INDEXER_TOPK=1`): replaces the packed `[n_kv, n_tokens]` kq mask with the delivery derived visibility state (`cell_pos`/`tok_lo`/`tok_hi`) for the indexer top-k (new optional derived sources + detach API), the sparse union/membership builder and flash attention (membership preferred over derived dense); the packed mask has no consumers and is never allocated/filled/copied/read; adds a 2 % CUDA host compute-buffer margin under the same switch so n_kv-growing host inputs do not reallocate the pinned buffer each ubatch. Exact: pinned 8K sha `77e8cc853f26`, prod 8K `c9756d944848`, 8K/32K logits `0.000000`, KLD `0.000570 / 98.968 %` PASS; 299K pinned prompt eval 1116.8 -> 1214.2 tok/s (+8.7 %) and ROCm0/host compute reserve 8995.39/5168.25 -> 3839.92/491.09 MiB; shipping default 32K median 4101.7 -> 4205.0 (+2.52 %), 64K +3.18 %, 131K +4.74 %; census `sparse FA census ... mask=0.0 MiB derived=1`
  - `5cb37f5e4` — STEP 6 bits 4+5 (`LLAMA_NEMOCHONK_STEP6` bit 4 = 16, bit 5 = 32): the derived-mask indexer filter bounds its 64-key K loop per 8-token block (`cell_pos` vs block `[lo_min, hi_max]`; a tile with no visible key skips K load/dequant/dot, barrier folded into the next tile decision), and dequantises the indexer K cache once per op call into a `half2` scratch used by the sample/filter kernels instead of re-dequantising per block; exact; census `filter_opt ktile_bound=1 k_tile_skipped=68864/135168 (50.9 %) k_half_predequant=1`; 32K filter kernel 653.7 -> 587.9 ms (-65.8 ms)
  - `2be2bb5a9` — STEP 6 bit 6 (`64`) split-after-down staging prefetch in `ggml_backend_sched_split_graph`: a prefill routed host-weight down projection (MUL_MAT_ID, K > N) closes its split right after the op so the pipeline's free event fires before the long tail (weighted reduction/shared expert/next attention/GDP) and the next down-table fill overlaps that tail with the existing 2 buffers (no arena change); census `split-after-down prefetch: 28 down-table split(s) closed ... graph has 86 splits`; exact; shipping default 32K `STEP6=63 -> 127` 4224.5 -> 4346.4 tok/s (+2.9 %), 64K +3.4 %, 131K +1.6 %
  - `c518b5df4` — STEP 6 bit 7 (`128`) one-warp narrow `rms_norm_f32<32,4,false>` on RDNA4 for `ncols <= 128` (same reduction tree, bit-identical); NemoChonk GDP post-norm is 64-wide and was launching 256-thread blocks; 32K `rms_norm_f32` family 107.7 -> 27.7 ms (-80.0 ms); exact (0.000000 logits, text/KLD/MTP/rs-depth PASS)
  - `bb287e204` — STEP 6 bits 8+10 (`256`, `1024`): bit 8 templates the RDNA4 BF16 chunked-GDN scan on its per-block v width `BV` and launches `BV=32` when the real value width is 64 (rectangular `v_valid`: 2 v-blocks x 24 heads = 48 blocks, half the v work per block, same WMMA k order; model op param 3 set for bit 8 too); bit 10 stages the KKT gram kernel's K rows once in BF16 LDS (`gdn_f2bf4`, same conversion as `gdn_fragGo32`) instead of re-reading them from global per tile; exact; 32K scan 316.9 -> 270.6 ms (-46.3 ms), kkt ~199.6 -> 170.9 ms (~-14 to -30 ms); census `gdn_scan_bv32 nv=64 S_v=128 blocks=48 threads=256`, `kkt_stage_k hg=1 H=24 ...`
  - `b3f54e041` — STEP 6 bits 9+11 (`512`, `2048`): bit 9 fuses the NemoChonk GDN prefill tail (`CONT(last-step view) -> SILU(z) -> MUL -> RMS_NORM -> MUL(norm weight)`) into one warp-per-(head,token) kernel reading the strided GDN view and `z` directly and writing F32 + RNE BF16 `bf16_src1_cache` (removes `cpy_scalar`, `unary_gated_op`, `rms_norm<32,4>`, weight `k_bin_bcast` and the `wo` convert; tail 132.4 -> 43.5 ms, -88.9 ms); bit 11 lets `ffn_act_f32` write its RNE BF16 copy into `bf16_src1_cache` when feeding a dense BF16 GEMM (convert 86.7 -> 23.5 ms with ffn_act 71.1 -> 85.7 ms, net -48.6 ms); exact; production 8K text `c9756d944848`, pinned 8K `77e8cc853f26`, 8K/32K logits 0.000000, KLD 0.000570 / 98.968 % PASS
  - `fb2137072` — STEP 6 bit 12 (`4096`): fuses the NemoChonk GDN prefill conv (+silu, with the state snapshot writes) with the following front chain (`RMS_NORM(q view)->SCALE->PAD(q)`, `RMS_NORM(k view)->SCALE`, `PAD(value)`, `PAD(gate)`) into one `nc_gdn_conv_front_qk_kernel` (one warp per 128-channel head row, 4 channels/lane, 12 blocks) plus one `nc_gdn_conv_front_v_kernel` (one warp per 64-channel value row, 2 channels/lane, 9 blocks); the 67.6 KB/token F32 `mixed` conv+silu output is never written or re-read, and the outputs are written at the conv node (graph_optimize alloc deps hold `x_root`/state/gate until the gate PAD; compute-time span overlap check).  Exact: the square is kept rounded with an `asm volatile("" : "+v"(tmp));` barrier so clang cannot contract `yv*yv` into the first butterfly add (the 1-ULP divergence the first cut had); 8K/32K logits 0.000000, pinned/prod 8K text anchors, KLD 0.000570 / 98.968 % PASS, MTP and rs-depth PASS.  Census `NEMOCHONK_STEP6 conv_front_fused C=16896 T=... nh=24 r=3 nv=64 qk_blocks=12 v_blocks=9 snaps=1`.  32K paired profile conv+front 584.7 -> 371.7 ms (-213 ms), total kernel -188.7 ms (-2.56 %); bench 32K 4439.5 -> 4549.6 tok/s (+2.48 %), 131K 3213.5 -> 3285.7 (+2.25 %), 64K flat within run noise (6 pairs); 299K pinned compute buffer 3839.92 -> 4420.72 MiB (+580.8 MiB from the held `x_root`), host 491.09 MiB unchanged, arena 17473.9 MiB > floor, prompt eval 1228.9 tok/s (+10.0 % vs baseline)
- The rebased STEP 1 commit needed one semantic merge in `fattn-mma-f16.cuh` for r644's per-sequence
  derived mask (`derived.for_sequence(...)` + the packed-block argument); `derived_seq` and STEP 1B's
  `membership_tile` are both kept and `derived_seq` is passed to every `process_tile` call.

Files:
- `0001-step1-sparse-topk-attention.patch` — STEP 1 commit on the r646 base (`git format-patch`).
- `0002-step2-filtered-indexer-topk.patch` — STEP 2 commit (`git format-patch`).
- `0003-step3-staging-prompt-pass.patch` — STEP 3 commit (`git format-patch`).
- `0004-step4-rdna4-mxfp4-grouped-expert.patch` — STEP 4 commit (`git format-patch`).
- `0005-step4b-tail-aware-mxfp4-tiling.patch` — STEP 4b commit (`git format-patch`).
- `0006-step5-gdn-front-prefill.patch` — STEP 5 bit 0 commit (`git format-patch`).
- `0007-step5-rect-scan.patch` — STEP 5 bit 1 rectangular scan commit (`git format-patch`).
- `0008-step5-qkv-direct-store.patch` — STEP 5 bit 2 q|k|v direct-store fusion commit (`git format-patch`).
- `0009-step6-act-q8-xsplit.patch` — STEP 6 bit 0 fused routed activation + cross-split Q8_1 cache commit (`git format-patch`).
- `0010-step6-indexer-mask-skip.patch` — STEP 6 bit 1 indexer masked-key skip (`git format-patch`).
- `0011-step6-gdn-front-128t.patch` — STEP 6 bit 2 GDN front 128-thread fold (`git format-patch`).
- `0012-step6-norm-bf16-fusion.patch` — STEP 6 bit 3 prefill hc read/write + RMS_NORM + BF16 src1 fusion (`git format-patch`, commit `d096ecce0`).
- `0013-derived-kq-mask.patch` — derived causal kq mask for the sparse direct path (`git format-patch`, commit `8a80aefdb`).
- `nemochonk-prefill-step1-2-net.patch` — combined net diff `795825b6c..311bdb4a0` (r637 base, historical).
- `nemochonk-prefill-step1-3-net.patch` — combined net diff `795825b6c..b27a1145a` (r637 base, historical).
- `nemochonk-prefill-step1-4-net.patch` — combined net diff `795825b6c..34824f106` (r637 base, historical).
- `nemochonk-prefill-step1-4b-net.patch` — combined net diff `795825b6c..bd83c0476` (r637 base, historical).
- `nemochonk-prefill-step1-5-net.patch` — combined net diff `795825b6c..b6a8609e1` (r637 base, historical).
- `nemochonk-prefill-step1-5c-net.patch` — combined net diff `795825b6c..318b72de4` (r637 base, historical).
- `nemochonk-prefill-step1-6-r637-net.patch` — combined net diff `795825b6c..1f6f8988e` (r637 base, historical).
- `0014-step6-filter-bound-predequant.patch` — STEP 6 bits 4+5 indexer filter K-tile bound + K half2 pre-dequant (`git format-patch`, commit `5cb37f5e4`).
- `0015-step6-split-after-down.patch` — STEP 6 bit 6 split-after-down staging prefetch (`git format-patch`, commit `2be2bb5a9`).
- `0016-step6-narrow-rmsn4.patch` — STEP 6 bit 7 narrow RDNA4 rms_norm (`git format-patch`, commit `c518b5df4`).
- `0017-step6-gdn-scan32-kkt-stage.patch` — STEP 6 bits 8+10 BV=32 rectangular GDN scan + KKT K LDS staging (`git format-patch`, commit `bb287e204`).
- `0018-step6-prefill-tail-ffnact-bf16.patch` — STEP 6 bits 9+11 prefilling GDN tail fusion + FFN-activation BF16 producer (`git format-patch`, commit `b3f54e041`).
- `0019-step6-conv-front-fusion.patch` — STEP 6 bit 12 fused NemoChonk prefill GDN conv + front (`git format-patch`, commit `fb2137072`).
- `nemochonk-prefill-step1-6-net.patch` — combined net diff `980a905a3..fb2137072` (r646 base, current).

Apply on a clean checkout at `980a905a3` with `git am` on `0001`-`0018` (or `git apply` for the current
net diff).  All switches remain default-off; the delivery default is unchanged.  `0001`-`0011` were
verified to reproduce `db4574c98ab8b6db8a651c228ff0b2e2945f186a`; `0012` is `d096ecce0`, `0013` is
`8a80aefdb`, `0014`-`0016` are `5cb37f5e4` -> `2be2bb5a9` -> `c518b5df4`, `0017` is `bb287e204`, `0018`
is `fb2137072` (current tip, tree `bd0dae3613ae67d2a9a58c33a3cc4221f9c6d5ca`).  The recommended WIP
configuration is `LLAMA_NEMOCHONK_SPARSE_TOPK=3 LLAMA_NEMOCHONK_INDEXER_TOPK=1
LLAMA_NEMOCHONK_STEP3=3 LLAMA_NEMOCHONK_MXFP4_EXPERT=3 LLAMA_NEMOCHONK_STEP5=5
LLAMA_NEMOCHONK_STEP6=8191 LLAMA_NEMOCHONK_DERIVED_MASK=1` (bits 0-12).  Shipping-default 32K with
the final set: **4549.6 tok/s** median vs STEP6=4095 4439.5 (**+2.48 %**, paired session; §20's
4465.1 was a different session); 131K 3285.7 vs 3213.5 (+2.25 %); 64K flat within run noise (6
interleaved pairs); pinned 299K **1228.9** vs 1116.8 tok/s (+10.0 %); reserve 4420.72 + 491.09 MiB,
arena 17473.9 MiB > floor.  Pinned 8K anchor is `sha=77e8cc853f26`,
production-default 8K is `sha=c9756d944848`.
