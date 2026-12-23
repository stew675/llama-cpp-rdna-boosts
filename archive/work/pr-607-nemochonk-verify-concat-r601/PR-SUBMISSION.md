Thank you for folding #601 into r591 so quickly, and for validating it on your 3 x R9700 with UD-Q8_K_XL, which we could not run here.

This is the pair we mentioned under "Not in this series" on #601: the dense row concat at the MTP verify width, which NemoChonk MTP was still missing. In our fork it also has an RDNA3_0 Q8_0 arm. That arm depends on gfx1100 launcher tuning that stock does not have, so we left it out and this series is RDNA4-only. Each change is a separate commit, so you can take, test or defer any of them on its own. All three are bit-identical with their switch on or off.

Three commits on stock r598 (release `v20-6a72ead81-r598`, `rdna-boosts-all.patch` sha256 `d90a7c37` on `6a72ead81`, tree `a84b920e`; applied tree `7d4433aa`). They apply with `git am` in order on a fresh r598 tree.

| | commit | files, +/- | switch |
|---|---|---|---|
| 0001 | RDNA4 dense row concat at the MTP verify width (2-4 tokens) for Q6_K: GDN qkv + z, attention q / k / v | 4, +109/-5 | `GGML_CUDA_MMVQ_ROW_CONCAT_VERIFY`, `GGML_CUDA_GDN_QKVZ_REORDER` |
| 0002 | the same for Q8_0 (NemoChonk's GDN q / k / v and wg / alpha / beta) | 2, +15/-11 | `GGML_CUDA_MMVQ_ROW_CONCAT_VERIFY_Q8` |
| 0003 | NemoChonk: the wg\|alpha\|beta gate / beta epilogue and the q\|k\|v concat elision at 2-4 tokens | 3, +50/-19 | `GGML_CUDA_MMVQ_ROW_CONCAT_VERIFY_FOLDS` |

Net diff: 6 files, +160/-21. Switches default on, and `=0` turns each one off. Today the row concat takes one token only. 0001 lets it take 2-4 tokens on RDNA4 when every segment is a multiple of 4 rows (`GGML_MMVQ_RDNA4_WEIGHT_RPB`, a `static_assert`), with its own column stride. On RDNA4 a row's dot product does not depend on the launch's rows per block (one warp per row, no small_m), so the bits are the same. Groups of small projections (<= 256 rows: GDN ssm_beta / ssm_alpha) are left to your verify-band GDN gate / beta epilogue. 0003 then runs NemoChonk's epilogue and q|k|v elision at the verify width too, which saves 4 launches per GDN layer, 128 per verify pass. Each commit message gives the exact conditions and the cases it declines. Anything outside them launches as before. The speed figures in the messages come from our fork. The numbers below are this series on stock.

**Exactness.** 2 x R9700 (gfx1201), `-sm tensor`, 0 GPU faults in every run (`logs/r9700-r594.log`). Arms: S = stock, A = stock + this series, Aoff = A with every switch at 0. (B / Bsd in the log are the companion router + topk PR.)
- NemoChonk-Nano-95B-A7B-Preview UD-Q4_K_XL + Q8_0 MTP head, `llama-server -fa on -np 1 -ub 2048`, greedy: MTP-3 text `ca65403c7529` with acceptance 158/288 in S, A and Aoff, the same in all three chats. Without MTP, the 256-token chat (`ca65403c7529`) and the 2,126-token prefill chat (`cbe71854e4c1`) are the same. The top-20 log-probabilities of every decoded position (256 tokens, two prompts) hash the same in S, A and Aoff: `7a970e0ee527` / `4d94e45928f9`. A 30,523-token prompt with MTP-3 gives `7aa85de86b81`, 132/366, in S and A.
- Flash-Next UD-IQ4_XS (2 GPU, `--n-cpu-moe 24`, MTP-3): short greedy `872c7dcddc44` and a 4.4K-token server decode `0a0622eeede1` in S, A and Aoff.
- Qwen4-35B-A3B Q4_K_M, `llama-cli` greedy, short and ~22K-token prompts, plain and MTP-3: `5be79f1bed11` / `8474808ebf1b` in S and A.

**Results.** Same setup. NemoChonk MTP-3 t/s from the third of three 256-token chats per load. Loads ran in the order S, A, A, S, Aoff.

| NemoChonk-Nano UD-Q4_K_XL, 2 x R9700 `-sm tensor` | stock | + series | + series, switches off |
|---|---|---|---|
| MTP-3 | 145.9 / 145.7 | 152.6 / 152.9 (**+4.8 %**) | 145.8 |
| MTP-3, 30,523-token prompt | 92.8 | 97.1 (**+4.6 %**) | |
| decode, no MTP | 105.3 | 105.2 | |
| prefill, 2,126 tokens | 3404 | 3434 | |

Flash-Next MTP-3 is flat within load-to-load noise (server decode 106.1 / 104.7 stock vs 102.9 / 106.0 with the series). For Qwen4 we make no speed claim: its stock arm ran first and once, and every later arm, including paths the series does not touch, reads about 3.6 % higher.

**Base.** The runs above used r594 (applied tree `e587d4d8`); the series is the same diff on r598. r595-r598 change `gated_delta_net.cu` and the expert cache, none of the files here, and the series builds on r598. We can rerun on r598 if you would like the numbers there.

**One thing worth knowing.** With `GGML_CUDA_GDN_QKVZ_REORDER=0`, the Q6_K verify concat can group z with ssm_beta / ssm_alpha, and your verify-band gate / beta epilogue then does not fire for that layer. The output is the same; only the speed changes. With the reorder on (the default) that grouping does not happen.

**Not done.** gfx1100: every change checks for RDNA4, so RDNA3 runs as before. NVIDIA: not built or run. If you also take the router + topk PR, it applies on top of this one with plain `git am`. The other order needs `git am -3` (a clean 3-way merge; both orders give the same tree). Happy to rerun anything on a later release, or to reshape it to fit your block layout. No rush on our side.
