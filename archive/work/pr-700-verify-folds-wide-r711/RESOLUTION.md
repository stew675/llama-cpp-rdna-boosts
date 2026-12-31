# PR #700 resolution — RDNA4 5..8-token verify-width folds (row concat + GDN tail + router/top-k)

**Submission.** Contributor PR #700 (`@briansp2020`, branch `wip/verify-folds-wide-r707`), one patch
`0001-ggml-cuda-the-2-4-token-verify-folds-up-to-8-tokens-.patch` (sha256
`603578ead572518507383ba3fb2ac0ecdb875cc12845d2e0a2a24b9a6cc0b03d`), 5 files, +41/-17, cut against r707
tree `1174918da9fd52e1664c9b64548d4e37985e3d44` (applies unchanged to r711 `a0ae2727...`).  The submission
merged into `main` (`c134a0f7`) for the formal merged-PR acknowledgement and the whole directory was moved
here (no stub).

**Assessment — accepted; ideas and code sound; polished with per-width census and gates.**
- With MTP drafting and two sequences writing at once, one verify pass carries up to 8 token columns and the
  folds written for 2..4 tokens declined.  On RDNA4 these now take 5..8 tokens: the Q8_0 dense row concat
  (`ggml_cuda_mul_mat_row_concat_try_fuse`, short `K < 4096`), its direct-form GDN gate/beta epilogue and
  `q|k|v` concat elision, the NemoChonk GDN tail (`nc_gdn_tail_q8_1`, `unary.cu`), and the router `MUL_MAT`
  + `topk_moe` launch (`topk-moe.cu`, `TOPK_MOE_ROWS_PER_BLOCK = 8`).  The kernels already indexed the token as
  a column (`MMVQ_MAX_BATCH_SIZE = 8`) or block (`blockIdx.y`/`TOPK_MOE_ROWS_PER_BLOCK`); only the matchers
  and launch switches widened, and every row keeps its own unchanged dot product (bit-identical).
- RDNA3/RDNA3.5 keep the 2..4-token limits (`ggml_cuda_verify_folds_wide(cc)` returns false off RDNA4); the
  Q6_K row concat and long-K/small-m Q8_0 rows stay at `<= 4`; the default-on kill switch is
  `GGML_CUDA_VERIFY_FOLDS_WIDE=0`.
- **Polish added in the delivery:** `GGML_CUDA_GDN_EPI_LOG=1` now logs one line per token width (1..8, and a
  single `>8`/prefill bucket for the front) instead of one line per band, so the 5..8-token launches are
  observable beside 2..4 (needed to make the new folds gateable); documented `GGML_CUDA_VERIFY_FOLDS_WIDE` in
  `DIAGNOSTIC.md`/`ENVIRONMENT.md` §86; extended gate 74 (`gate-nemochonk-tensor-split.sh`) with MTP-5
  5-token and two-slot `llama-server -np 2` 8-token census/switch/text arms and gate 76
  (`gate-router-topk.sh`) with T=6 variants for 256-expert F32/BF16 and 512-expert BF16 routers; added
  numeric register row `r712-verify-folds-wide` (`exact`, 0.000000 / 100.000 %).

**Integration (no block added, renumbered or retired; `0300` unchanged; one new kill switch).**
Fold by `scripts/fold-into-blocks.py --fix-whitespace` onto r711 (`base` `96585a55b`, old tip `3fbdec9e1`):
`0007` `ggml/src/ggml-cuda/unary.cu`; `0014` `ggml/src/ggml-cuda/mmvq.cu` + `mmvq.cuh` + `topk-moe.cu`
(the header and router file are explicitly deferred to `0014` so the declaration/definition and the router
caller share one rung and closure stays flat); `0016` `ggml/src/ggml-cuda/ggml-cuda-try-fuse.cu`.  Release
`v20-96585a55b-r712`, tree `15e297af2471ac981360b1306ee44ad9f9d57480`, derived tip `c6e07529b`.

**Validation (tree `15e297af2471ac981360b1306ee44ad9f9d57480`, derived tip `c6e07529b`).**
Whole-set `all` builds rc 0 on gfx1201 (`soar`), gfx1100 (`fingon`) and gfx1151 (`halo`);
`check-shlib-symbols.sh` 16/16 all three; `check-gen-docs.sh` OK; `check-offline-tests.sh` PASS (4
environment-exempt); `validate-set.sh` PASS (strict 21/21 fresh-tarball apply, tree match, whitespace OK,
closure 17 within ratchet 32, block syntax 73 within 76, rung 0 unexplained / 0 moved / 1 new env, hub churn
0, credit 67 handles / 277 rows / 0 debt, numeric register 111 rows); canonical `gate-prefill-logits.sh`
**0.000000 / 100.000 %**; `--ab "GGML_CUDA_VERIFY_FOLDS_WIDE=0"` on Qwen3.6-35B-A3B UD-Q4_K_M
(`--ctx 512 --chunks 4 --ub 8`, base PPL 5.1495) **0.000000 / 100.000 %** (ub8 reaches the T=8 router
fold; census shows `T 8 folded` default vs `T 8 plain topk` wide=0).  Gate 74 **PASS** (including
`GGML_CUDA_VERIFY_FOLDS_WIDE=0` stopping the 5-token MTP-5 and 8-token two-slot folds at 4, two-slot replies
`183456301d43`, MTP-5 text `5b900ba024a3`, Qwen3.8-27B Q6_K `d6b95785f1b4`); gate 76 **PASS** (Qwen3.6
T=6 F32+BF16 folded `80343937fde1`, Flash-Next Q4_K_XL `f737928faaaa`, Flash-Next GSQ-RCO-IQ3_S 512-expert
T=6 BF16 folded `dfc26e26f38c`, wide=0 plain topk and text identical; co-launch checks 0 mismatched words);
gate `gate-gdn-epi.sh` PASS (F32/Q4_K arms text `22bfcf93c0ab` at ub 2/4/8/512, per-width verify census
tokens 2/4/5/8); gate 70 `gate-gdn-verify-folds.sh` PASS with 1 pre-existing F32-model SKIP (Qwen4
`6b43ef5bffed`); `gate-spec-purity.sh` PASS (q8_0 `94d1f9071ec4`, bf16 `9fde951db8b9`, 8/8 axes PASS, width
probe flat + boundary maxdiff 0); MTP four-axis Protocol A (Qwen3.6-35B-A3B UD-Q4_K_M, 1 GPU, `-n 3000`,
bf16 KV, `-b/-ub 1024`, `draft-mtp n3` vs none) `none == draft-mtp` all axes (R `9274 87870767ff66`,
P `6226 83c8ddd5aac7`, C `12654 8a6a5dbf15cb`, K `2173 b99f18798b64`; rates 114.0->213.3 / 111.8->206.7 /
114.2->234.2 / 115.0->253.8 t/s); `llama-batched-bench -npp 16 -ntg 32 -npl 1,4,8` (27B Q8_0, 3-GPU tensor,
q8_0 KV) rc 0 (TG 31.96 / 138.51 / 222.85 t/s); `test-backend-ops` `MUL_MAT` **4132/4132** (unpinned; the
pinned `ROCBLAS_USE_HIPBLASLT=0` run reads the known pre-existing wide-f16 `n=2105344` 4131/4132) and
`TOPK_MOE` **726/726**; coherence Qwen3.5-4B Q8_0 `111 chars sha=7e6229b260f6` on 1-GPU layer and 3-GPU
tensor, default == `GGML_CUDA_VERIFY_FOLDS_WIDE=0`; `fingon` gfx1100 9B `116 chars sha=0fcee4c7c9cb`
(default == wide=0; Qwen3.6 MTP-5 T=6 runs plain topk on RDNA3), `halo` gfx1151 4B `111 chars
sha=7e6229b260f6` (default == wide=0); GPU journal clean since 10:15.  The contributor's timing table (2x
R9700, legacy pool, Nano UD-Q4_K_XL + MTP, 52K/121K, order stock/patch/patch/stock and one-run rows) is
recorded in `benchmarks/2026-12-31-pr700-verify-folds-wide.md` as theirs; the mechanism, text and exactness
were independently verified here, the timing win was not independently re-timed.

**Records.**  `patches/README.md` 261231.014; `INVARIANTS.md` r712; `DIAGNOSTIC.md`/`ENVIRONMENT.md` §86;
`CONTRIBUTORS.md` PR #700; `WORKLOG.md` 261231.014; `benchmarks/2026-12-31-pr700-verify-folds-wide.md`;
`scripts/numeric-defaults.tsv` `r712-verify-folds-wide`; gates 74/76 extended.
