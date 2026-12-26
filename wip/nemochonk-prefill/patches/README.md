# NemoChonk prefill campaign — WIP patch backup

These are **campaign backups**, not delivery blocks: nothing here is in `patches/` and none is applied
by `scripts/apply-all.sh`.

- Fork base: `~/llama.cpp` delivery tree commit `795825b6c` (`rdna-boosts`, release `v20-9c6a37dab-r637`).
- WIP branch: `~/llama.cpp` `wip/nemochonk-prefill`
  - `2a83525a4` — STEP 1A/1B sparse top-k prefill (switch `LLAMA_NEMOCHONK_SPARSE_TOPK`, default 0)
  - `311bdb4a0` — STEP 2 filtered/streamed indexer + exact top-k (switch `LLAMA_NEMOCHONK_INDEXER_TOPK`, default 0)
  - `b27a1145a` — STEP 3 staging/prompt-pass fixes (switch `LLAMA_NEMOCHONK_STEP3` bitmask, default 0; census `LLAMA_NEMOCHONK_STEP3_CENSUS=1`)
  - `34824f106` — STEP 4 RDNA4 MXFP4 grouped expert path (switch `LLAMA_NEMOCHONK_MXFP4_EXPERT` bitmask, default 0; census `LLAMA_NEMOCHONK_MXFP4_EXPERT_CENSUS=1`)

Files:
- `0001-step1-sparse-topk-attention.patch` — STEP 1 commit (`git format-patch`).
- `0002-step2-filtered-indexer-topk.patch` — STEP 2 commit (`git format-patch`).
- `0003-step3-staging-prompt-pass.patch` — STEP 3 commit (`git format-patch`).
- `0004-step4-rdna4-mxfp4-grouped-expert.patch` — STEP 4 commit (`git format-patch`).
- `nemochonk-prefill-step1-2-net.patch` — combined net diff `795825b6c..311bdb4a0`.
- `nemochonk-prefill-step1-3-net.patch` — combined net diff `795825b6c..b27a1145a`.
- `nemochonk-prefill-step1-4-net.patch` — combined net diff `795825b6c..34824f106`.

Apply on a clean checkout at `795825b6c` with `git am` (or `git apply` for the net diff).  All switches
remain default-off; the delivery default is unchanged.
