# NemoChonk prefill campaign — WIP patch backup

These are **campaign backups**, not delivery blocks: nothing here is in `patches/` and none is applied
by `scripts/apply-all.sh`.

- Fork base: `~/llama.cpp` delivery tree commit `795825b6c` (`rdna-boosts`, release `v20-9c6a37dab-r637`).
- WIP branch: `~/llama.cpp` `wip/nemochonk-prefill`
  - `2a83525a4` — STEP 1A/1B sparse top-k prefill (switch `LLAMA_NEMOCHONK_SPARSE_TOPK`, default 0)
  - `311bdb4a0` — STEP 2 filtered/streamed indexer + exact top-k (switch `LLAMA_NEMOCHONK_INDEXER_TOPK`, default 0)
  - `b27a1145a` — STEP 3 staging/prompt-pass fixes (switch `LLAMA_NEMOCHONK_STEP3` bitmask, default 0; census `LLAMA_NEMOCHONK_STEP3_CENSUS=1`)
  - `34824f106` — STEP 4 RDNA4 MXFP4 grouped expert path (switch `LLAMA_NEMOCHONK_MXFP4_EXPERT` bitmask, default 0; census `LLAMA_NEMOCHONK_MXFP4_EXPERT_CENSUS=1`)
  - `bd83c0476` — STEP 4b tail-aware MXFP4 grouped tiling (bit 0 now uses mixed BN=128/96/64/32 tiling; bit 4 `16` restores the STEP 4 fixed tiling for A/B; bit 5 `32` compact-order activation gather comparison arm, refuted; census now reports `tiling=`; `LLAMA_NEMOCHONK_MXFP4_EXPERT_DEBUG=1` prints per-call row distributions)
  - `b6a8609e1` — STEP 5 NemoChonk GDN front fold at prefill widths (`LLAMA_NEMOCHONK_STEP5` bit 0, default 0; census `LLAMA_NEMOCHONK_STEP5_CENSUS=1`; q/k l2 norms + q/k/value/gate pads in one launch)
  - `20c0c0d3d` — STEP 5 bit 1 rectangular GDN scan (`LLAMA_NEMOCHONK_STEP5` bit 2): real value width op param, one scan v-block instead of two, padded state rows zeroed; exact logits but perf-neutral at 32K pinned (refuted)
  - `318b72de4` — STEP 5 bit 2 q|k|v direct-store concat fusion (`LLAMA_NEMOCHONK_STEP5` bit 4): projections write directly into the two-step CONCAT destination and both CONCAT nodes are skipped; bit-identical, +4.2 % 32K / +3.6 % 64K / +3.2 % 131K shipping default (census `LLAMA_NEMOCHONK_STEP5_CENSUS=1`)
  - `1f6f8988e` — STEP 6 bit 0 fused routed activation + cross-split Q8_1 activation cache (`LLAMA_NEMOCHONK_STEP6` bit 0, default 0; census `LLAMA_NEMOCHONK_STEP6_CENSUS=1`; persistent 360 MiB per-context buffer; bit-identical, +4.3 % 8K / +3.9 % 32K / +3.5 % 64K / +3.0 % 131K shipping default; removes the down quantiser kernel and the F32 activation round trip)

Files:
- `0001-step1-sparse-topk-attention.patch` — STEP 1 commit (`git format-patch`).
- `0002-step2-filtered-indexer-topk.patch` — STEP 2 commit (`git format-patch`).
- `0003-step3-staging-prompt-pass.patch` — STEP 3 commit (`git format-patch`).
- `0004-step4-rdna4-mxfp4-grouped-expert.patch` — STEP 4 commit (`git format-patch`).
- `0005-step4b-tail-aware-mxfp4-tiling.patch` — STEP 4b commit (`git format-patch`).
- `0006-step5-gdn-front-prefill.patch` — STEP 5 commit (`git format-patch`).
- `0007-step5-rect-scan.patch` — STEP 5 bit 1 rectangular scan commit (`git format-patch`).
- `0008-step5-qkv-direct-store.patch` — STEP 5 bit 2 q|k|v direct-store fusion commit (`git format-patch`).
- `0009-step6-act-q8-xsplit.patch` — STEP 6 bit 0 fused routed activation + cross-split Q8_1 cache commit (`git format-patch`).
- `nemochonk-prefill-step1-2-net.patch` — combined net diff `795825b6c..311bdb4a0`.
- `nemochonk-prefill-step1-3-net.patch` — combined net diff `795825b6c..b27a1145a`.
- `nemochonk-prefill-step1-4-net.patch` — combined net diff `795825b6c..34824f106`.
- `nemochonk-prefill-step1-4b-net.patch` — combined net diff `795825b6c..bd83c0476`.
- `nemochonk-prefill-step1-5-net.patch` — combined net diff `795825b6c..b6a8609e1`.
- `nemochonk-prefill-step1-5c-net.patch` — combined net diff `795825b6c..318b72de4`.
- `nemochonk-prefill-step1-6-net.patch` — combined net diff `795825b6c..1f6f8988e`.

Apply on a clean checkout at `795825b6c` with `git am` (or `git apply` for the net diff).  All switches
remain default-off; the delivery default is unchanged.  `0001`–`0009` applied sequentially reproduce the
tip tree `e5b8e28c7056ebbcf1f68e5d0320e4c0f04c983b`.  The shipping-default headline with the best WIP
configuration (`SPARSE_TOPK=3 INDEXER_TOPK=1 STEP3=3 MXFP4_EXPERT=3 STEP5=5 STEP6=1`) is 3901 tok/s
median at 32K, 3476 at 64K and 2898 at 131K (same-session +3.9 % / +3.5 % / +3.0 % over STEP6=0); the 8K
pinned anchor is `sha=77e8cc853f26`.
