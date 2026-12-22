Thank you for the quick reply on #599, and for the r579-r586 rebase onto `6a72ead81`. Having the three upstream NemoChonk commits in the base is what let this series sit directly on stock r586.

This is the series we mentioned there: true `-sm tensor` for Mistral NemoChonk (Nano / Flash plus the separate MTP draft), and the decode folds we built on top of it. To answer your question on #599: it is our own work from our fork, not from avalon-tp. Each change is a separate commit, so you can take, test or defer any of them on its own. The tensor split is 0003. Everything after it is a fold, bit-identical with its switch on or off.

Eleven commits on stock r586 (release `v20-6a72ead81-r586`, `rdna-boosts-all.patch` sha256 `dc7437ad` on `6a72ead81`, tree `31de09c3`; applied tree `46dc5ae4`). They apply with `git am` in order on a fresh r586 tree, and every commit builds on its own (gfx1201, your default cmake flags).

| | commit | files, +/- | switch |
|---|---|---|---|
| 0001 | the GDN conv claim follows the one-token fold rule (fix: on NemoChonk the claim stood the upstream chain down while the fold declined at every compute) | 3, +27/-3 | (under `GGML_CUDA_FUSE_GDN_CONV_DECODE`) |
| 0002 | the graph token count skips hyper-connection stream mixes (fix: every NemoChonk decode counted as 6144 tokens, so no HIP graph was ever captured) | 2, +133/-2 | none (proven fallback) |
| 0003 | **`-sm tensor` for NemoChonk**: GDN layers split by whole heads, MTP and recurrent rollback, shared expert split | 11, +260/-9 | `LLAMA_NC_TP_SHEXP` (shared expert); HIP builds only |
| 0004 | hyper-connection mixes on a tiny-K F32 kernel (was cuBLAS), write and read fused | 4, +307/-1 | `GGML_CUDA_TINY_K_MM`, `GGML_CUDA_HC_WRITE_FUSE` |
| 0005 | GDN decode folds: projection groups, the gate / beta epilogue (direct form), q\|k\|v into the concat, tail and front kernels | 6, +464/-15 | `GGML_CUDA_GDN_EPI_DIRECT`, `GGML_CUDA_MMVQ_ROW_CONCAT_CAT`, `GGML_CUDA_NC_GDN_TAIL`, `GGML_CUDA_NC_GDN_FRONT`, `LLAMA_NC_GDN_ORDER` |
| 0006 | the FFN activation chain (relu-clamp + squared ReLU) and the down projection's Q8_1 input in one kernel | 5, +147/-0 | `GGML_CUDA_FFN_ACT_Q8_1` |
| 0007 | hyper-connection read folded into the following rms_norm + Q8_1 kernel | 4, +150/-0 | `GGML_CUDA_HC_READ_NORM` |
| 0008 | RDNA4 `mul_mat_vec_f` grid-stall pad of 8 block rows (the 512-expert router GEMV) | 1, +6/-2 | `GGML_CUDA_MMVF_STALL_PAD=1` (old pad) |
| 0009 | hyper-connection write, read, rms_norm and Q8_1 in one kernel | 4, +227/-15 | `GGML_CUDA_HC_WRITE_READ_NORM` |
| 0010 | RDNA4 MoE down + weighted-reduction fold at 4 rows per block when 8 leaves the GPU short of blocks | 1, +12/-1 | `GGML_CUDA_MOE_RED_RPB` |
| 0011 | the GDN front and tail folds at the MTP verify width (2-4 tokens) | 2, +96/-46 | `GGML_CUDA_NC_GDN_VERIFY` |

Net diff: 26 files, +1772/-37. Switches default on; `=0` turns each off, except `GGML_CUDA_MMVF_STALL_PAD=1`, which restores the old pad. The folds check for RDNA4 themselves, except 0004's tiny-K kernel. That kernel takes any F32 2-D matmul with K, M in {1, 3} and N >= 64. Its FMA chain over ascending k gives the bits hipBLASLt produces (0 of 474,075 calls differ in our A/B mode, `GGML_CUDA_TINY_K_MM=2`). Each commit message gives the exact conditions and decline cases; anything outside them launches as before. The speed figures in the messages come from our fork. The numbers below are this series on stock r586.

**How the tensor split works (0003).** NemoChonk's GDN k, v and beta are laid out [r][h][x], with the r Householder steps outermost. So every GDN tensor is cut into segments with the same head boundary in each, and each device holds the same layout with fewer heads. The boundary is placed in heads, so `-ts` rounds every segment alike. Two small Meta-backend additions make that possible:
- a concat of two sources split on the concat axis stays split on that axis (that combination used to abort);
- an explicit split-dim hint on a VIEW or RESHAPE (`ggml_set_split_hint`, op_params slot 2), for views whose head axis sits inside an outer step axis. It is unset everywhere else, so other graphs do not change.

Under a split the replay conv row is two segments, so the rollback window is clamped to 4 (a WARN). The window then becomes a hard draft limit: `llama_n_rs_seq_lowered()` tells the server to cap every draft at it, ngram-mod drafts included. A longer draft would take the checkpoint path, which is not exact for NemoChonk under `-sm layer` either (see the note under Exactness). Like qwen4exp, NemoChonk tensor split is enabled for HIP builds only. The single-KV-head attention layers keep your alternating-device rule, and hc, router and latent stay mirrored. The shared expert splits (`LLAMA_NC_TP_SHEXP=0` mirrors it).

**Exactness.** 2 x R9700 (gfx1201), NemoChonk-Nano-95B-A7B-Preview UD-Q4_K_XL with the Q8_0 MTP head. `llama-server -fa on -np 1 -ub 2048`, greedy, `ignore_eos`. Three arms (`logs/r9700-r586-nemochonk.log`): stock r586; "on", r586 + the series; and "off", the same build with every switch at 0. 0 GPU faults in every run.
- `-sm layer`, where all three arms run: the same text in all three for a 256-token chat (`e6f8fbd94c3d`), a 2,126-token prefill chat (`d71edba564da`), MTP-3 (`e6f8fbd94c3d`, acceptance 150/312 in every arm), and a 30,523-token prompt with MTP-3 (`97da53f7fd73`, 132/366, stock and on). The top-20 log-probabilities of every decoded position (256 tokens, two prompts) hash the same in all three arms: `faeba58c6b49` / `0e7c85fbc025`.
- `-sm tensor`, on vs off (stock refuses NemoChonk under tensor), with the shared expert split in both arms: the same 256-token text (`ca65403c7529`), prefill text (`cbe71854e4c1`) and MTP-3 text with the same acceptance (158/288), and the same top-20 log-probability hashes (`7a970e0ee527` / `4d94e45928f9`). MTP n-max 1 and 2 give the same text (108/147, 144/220), and so does MTP-3 + ngram-mod (n-max 7): 160/283 on the first chat, 191/191 on the repeats.
- Tensor vs layer: the text differs, since a split reduction rounds differently. Full-logit KLD against stock `-sm layer` (`llama-perplexity`, wikitext-2, 8 chunks of 4096, ub 2048): series `-sm tensor` mean KLD 0.00147, 99.9 % KLD 0.043, same top token 98.2 %, PPL 5.6645 vs 5.6651. The series under `-sm layer` gives mean KLD 0 with the same top token 99.994 %. Stock against its own base run gives exactly the same figures, so that last 0.006 % is run-to-run variation in the prefill path, not the series (`logs/r9700-r586-kld.log`).
- `test-llama-archs -a nemochonk`: OK on both R9700s, the CPU and Meta (stock skips Meta for NemoChonk).
- Qwen4-35B-A3B Q4_K_M, 2 x R9700 `-sm tensor` (`logs/r9700-r586-qwen4.log`), to show the series leaves other models alone: the same text from stock and the series for a short prompt and a ~22K-token prompt, plain and MTP-3 (`5be79f1bed11`, `8474808ebf1b`).

**Results.** Same setup. Decode t/s from the second of two 256-token chats per load, and the mean over three chats for MTP. Prefill t/s on the 2,126-token chat. One load per arm, except MTP-3, where the loads ran stock / on / off / stock / on for layer and on / on for tensor. The tensor off arm was a separate load right after. These runs predate a review fix to 0003 (the draft cap, which does not touch these paths); the recheck on the final tree gave the same texts at 105.5 t/s decode and 144.4 t/s MTP-3. Treat the single loads as rough; load-to-load noise is about 1 %.

| NemoChonk-Nano UD-Q4_K_XL, 2 x R9700 | stock r586 | + series | + series, switches off |
|---|---|---|---|
| `-sm layer` decode | 56.9 | 76.8 (**+35 %**) | 60.6 |
| `-sm layer` MTP-3 | 82.3 / 82.6 | 95.7 / 95.5 (**+16 %**) | 85.3 |
| `-sm layer` prefill, 2,126 tokens | 1999 | 2605 (**+30 %**) | 2001 |
| `-sm layer` MTP-3, 30,523-token prompt | 61.8 | 71.1 (**+15 %**) | |
| `-sm tensor` decode | refused | 105.3 | 78.1 |
| `-sm tensor` MTP-3 | refused | 143.6 / 144.0 | 123.1 |
| `-sm tensor` MTP-3, n-max 1 / 2 | refused | 121.4 / 139.9 | |
| `-sm tensor` prefill, 2,126 tokens | refused | 3428 | 2420 |
| `-sm tensor` MTP-3, 30,523-token prompt | refused | 92.9 | |

The off arm is above stock under layer because 0001 and 0002 have no off switch (0002 is what lets the decode graphs be captured). Qwen4-35B-A3B decode reads 125.1 vs 129.9 t/s (short prompt) and 158.5 vs 163.4 (MTP-3), stock vs series, one load each. We did not chase that difference.

**Two things we noticed on stock, offered as data.**
- Under `-sm layer`, MTP-3 + ngram-mod gives a different text on the second and third chats (`3317744da2b5`, `48eb30c60298`, vs `e6f8fbd94c3d` without ngram). Stock and the series give the same texts, so it is not from the series. Ngram drafts longer than the rollback window take the checkpoint path there. 0003 caps them under tensor split, but not under layer split, so we left your layer path as it is.
- `test-llama-archs` (no filter) stops at gemma4 on both stock r586 and the series, with `gemma4.cpp:654: GGML_ASSERT(full->buffer && ggml_backend_buffer_is_host(full->buffer))` in `llm_graph_input_gemma4_prune::set_input`.

**Not in this series.** In our fork, a Q8_0 row concat at the verify width adds about 2.7 % more to NemoChonk MTP. It extends our verify-width row concat for RDNA3_0 Q8_0 and RDNA4 Q6_K, which r586 does not have, so we left it out. We can send that pair separately if you would like it.

**Not done.** gfx1100: NemoChonk-Nano does not fit one 7900 XTX, so the series was not run on RDNA3. Folds 0005-0011 check for RDNA4 and do not fire there; 0001, 0002 and the 0004 tiny-K kernel can. NVIDIA: not built or run. 0003 is HIP-only, but the 0004 tiny-K kernel is not arch-gated, so on CUDA it would replace cuBLAS for those F32 shapes untested. We can gate it to HIP if you prefer. Three or more GPUs: we have two R9700s, so a 3-way split (your Q8_K_XL case on #599) is untested. The head boundary is placed per device, so 3 should work, but we cannot show it. Happy to rerun anything on a later release, to split the series, or to reshape it to fit your block layout. No rush on our side.
