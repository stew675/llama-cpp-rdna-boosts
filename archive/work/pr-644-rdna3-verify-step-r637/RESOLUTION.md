# PR #644 -- RESOLUTION (integrated, adapted, r640)

Integrated in release `v20-9c6a37dab-r640`, blocks `0004` + `0007` + `0011` + `0012`, not merged as a wip tree.
The three submitted commits applied cleanly to the r639 tree (rebased on r637) and the mechanisms are sound.

**Assessment.** All three changes are bit-identical savings: the RDNA3_0 wide few-row WMMA multi-MUL_MAT launch
(`0007` provider, `0011` try-fuse hook), the RDNA3_0 Q4_K MMVQ repacked-activation kernel at 7..8 columns (`0007`
kernel, `0012` dispatch and Q8_1 cache layout), and the all-arch derived FA kq bitmap reuse (`0004`).  Reproduced on
Linux ROCm 10.2: gfx1100 (`fingon`) width probe identical hashes on/off, `MUL_MAT` q4_K/q5_K/q6_K/iq4_nl 185/185 +
116/116 + 96/96 + 98/98 on/off, DFlash2 `n_max 15` greedy text `9c7d38614880` identical on/off, prefill-logit A/B
`GGML_CUDA_MMQ_FEW_MULTI=0` -0.000001 / 100.000 % and `GGML_CUDA_MMVQ_X2_HALF=0` -0.000000 / 100.000 %; gfx1201
derived census `calls=8 built=1 reused=7`, `FLASH_ATTN_EXT` 8047/8047, `FLASH_ATTN_EXT -p derived=1` 34/34,
prefill-logit A/B `GGML_CUDA_FA_KQ_DERIVED_REUSE=0` 0.000000 / 100.000 %; gfx1151 derived census identical and
gate 85 PASS.  `llama-bench` on gfx1100 reads pp7 256.96 vs 242.17, pp8 284.50 vs 280.12, pp9 309.47 vs 290.13,
pp12 407.16 vs 383.00, pp16 511.45 vs 501.03 t/s (on vs all three switches off; the pp7/8 runs are noisy but the
direction matches the submission's 3-7 %).  The submission's Windows ROCm 10.3a percentages remain theirs.

**Adaptations.**
1. Added presence-only censuses, because all three mechanisms are exact and a selection that stopped firing reads
   the same text: `GGML_CUDA_RDNA_FEW_WAVES_LOG=1` also prints `rdna-few-waves: mmq_few_multi ...` and
   `mmvq_q4k_x2_half ...`; `GGML_CUDA_FA_KQ_BLOCKS_CENSUS=1` also prints `FA_KQ_DERIVED_CENSUS ...` (calls counted in
   both arms).
2. Safety checks on the multi-MUL_MAT fusion mirror the existing group fusion: compute-flagged non-empty nodes,
   weights-buffer views resolved through `view_src`, and `ggml_cuda_check_fusion_memory_ranges` against src1.
   `ggml_cuda_mul_mat_q_few_multi_supported` also validates the output shape/stride.
3. The Q8_1 cache layout field/argument and the dispatch branch are in block `0012` (the layer owning
   `allow_q8_1_cache` and the `q8_1_cache_entry` identity rules, so block `0007` does not depend on a later symbol);
   block `0007` carries the kernel, record struct and test cases.  Block `0004` carries the derived-mask feature;
   block `0011` carries the try-fuse hook.
4. Kept the PR's RDNA3_0 scope for `GGML_CUDA_MMQ_FEW_MULTI` and `GGML_CUDA_MMVQ_X2_HALF`: a gfx1201 trial of
   the multi launch measured no win (pp9/pp16 189/356 vs 237/398 t/s, noisy) and the Q4_K x2_half kernel is tied to
   the RDNA3_0 4-rows-per-block table.  `GGML_CUDA_FA_KQ_DERIVED_REUSE` is on all arches as submitted.
5. Added gate **85** `scripts/gate-rdna-verify-step.sh`, numeric register rows `r640-mmq-few-multi`,
   `r640-mmvq-x2-half`, `r640-fa-kq-derived-reuse`, docs `DIAGNOSTIC.md`/`ENVIRONMENT.md` §67, `patches/README.md`
   261225.021, `INVARIANTS.md` r640, `CONTRIBUTORS.md` (`@Radu0120`, PR #644, `register`), `benchmarks/2026-12-25-pr644-rdna-verify-step.md`
   and `WORKLOG.md` 261225.021.  No block was added, renumbered or retired; closure 9 within ratchet 32; block
   syntax 74 within 76.
