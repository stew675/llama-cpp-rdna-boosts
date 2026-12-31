# PR #700 — RDNA4 5..8-token verify-width folds

**Submission.** Contributor PR #700 (`@briansp2020`, branch `wip/verify-folds-wide-r707`), one patch against
r707: 5 files in `ggml/src/ggml-cuda` (+41/-17), no kernel rewrite.  With MTP drafting and two sequences
writing at once one verify pass carries up to 8 token columns, and the folds written for the 2..4-token
single-sequence verify width declined there: the Q8_0 dense row concat (with its direct-form GDN gate/beta
epilogue and q|k|v concat elision), the NemoChonk GDN tail fold and the router `MUL_MAT` + `topk_moe`
launch.  On RDNA4 these now take 5..8 tokens (matchers and launch switches widened; the kernels already took
the token as a column/block index); `GGML_CUDA_VERIFY_FOLDS_WIDE=0` restores the 4-token limits.  RDNA3
keeps its existing limits (the Q6_K row concat and long-K/small-m Q8_0 rows also stay at `<= 4`).

**Assessment.** Accepted.  The kernels and index arithmetic already support up to `MMVQ_MAX_BATCH_SIZE = 8`
and `TOPK_MOE_ROWS_PER_BLOCK = 8`; each row keeps its own dot product, so the folds are bit-identical.  The
delivery added `GGML_CUDA_VERIFY_FOLDS_WIDE` (default on, RDNA4 only) with a per-token-width
`GGML_CUDA_GDN_EPI_LOG` census (so a 5..8-token launch is observable beside 2..4), documented it in
`DIAGNOSTIC.md`/`ENVIRONMENT.md` §86, extended gate 74 with MTP-5 (5-token) and two-slot server (8-token)
arms and gate 76 with T=6 F32/BF16 256-expert and 512-expert arms, and folded the code into blocks `0007`
(`unary.cu`) + `0014` (`mmvq.cu`/`mmvq.cuh`/`topk-moe.cu`) + `0016` (`ggml-cuda-try-fuse.cu`).  No block
added/renumbered/retired.

**Contributor's timing table (as submitted; 2x R9700 gfx1201, Linux, ROCm 10.2, legacy pool
`GGML_HIP_NO_VMM=ON`, `-sm tensor`, NemoChonk Nano UD-Q4_K_XL + its MTP drafter, q8_0 KV, `-kvu`, 600 greedy
tokens per chat, stock r707; first two rows means of two runs in order stock, patch, patch, stock; others
one run each; ms per step, tokens/s in brackets).**

| arm | stock r707 | patch |
|---|---|---|
| one chat, 52K, n-max 3 | 18.76 (119.6) | 18.78 (119.5) |
| two chats, 52K + 71K, n-max 3 | 28.99 / 27.85 (79.5 / 77.7) | 27.69 / 26.63 (83.2 / 81.2) |
| two chats, 121K + 125K, n-max 3 | 31.68 / 32.43 (69.3 / 73.6) | 30.60 / 31.25 (71.7 / 76.4) |
| one chat, 52K, n-max 5 | 22.28 (105.8) | 21.05 (112.0) |
| two chats, 52K + 71K, n-max 5 | 37.09 / 36.96 (65.6 / 70.2) | 36.98 / 36.95 (65.8 / 70.2) |

The contributor reported identical greedy text in every row, `test-backend-ops` `MUL_MAT` 4132/4132 and
`TOPK_MOE` 726/726, and no GPU faults; with the switch off the two-chat times returned to stock.  Their logs
are archived under `archive/work/pr-700-verify-folds-wide-r711/logs/`.

**Independent validation here (tree `15e297af2471ac981360b1306ee44ad9f9d57480`, derived tip `c6e07529b`,
gfx1201/ROCm 10.2 plus gfx1100/gfx1151 builds).**  `validate-set.sh` PASS (strict 21/21, tree match,
whitespace OK, closure 17/32, syntax 73/76, rung 0/0/1 new env, hub churn 0, credit 67/277/0, numeric 111);
whole-set builds rc 0 on soar/fingon/halo; `check-shlib-symbols.sh` 16/16 all three; `check-gen-docs.sh` OK;
`check-offline-tests.sh` PASS (4 environment-exempt); canonical `gate-prefill-logits.sh` **0.000000 /
100.000 %**; reaching A/B `--ab "GGML_CUDA_VERIFY_FOLDS_WIDE=0"` on Qwen3.6-35B-A3B UD-Q4_K_M
(`--ctx 512 --chunks 4 --ub 8`, base PPL 5.1495) **0.000000 / 100.000 %**, with the router census showing
`T 8 folded` default and `T 8 plain topk` under the switch; gate 74 PASS (MTP-5 default 5-token
`row_concat_verify`/`row_concat_cat`/`gdn_epi verify concat`/`nc_gdn_tail` lines, wide=0 stops at 4, MTP-5
text `5b900ba024a3`; two-slot server default 8-token lines, wide=0 stops at 4, replies `183456301d43`) and
gate 76 PASS (Qwen3.6 T=6 F32+BF16 folded vs wide=0 plain topk, text `80343937fde1`; Flash-Next Q4_K_XL
`f737928faaaa`; Flash-Next GSQ-RCO-IQ3_S 512-expert BF16 T=6 folded vs plain, text `dfc26e26f38c`); gate
`gate-gdn-epi.sh` PASS (text `22bfcf93c0ab` at ub 2/4/8/512); gate 70 PASS (1 pre-existing F32-model SKIP;
Qwen4 `6b43ef5bffed`); `gate-spec-purity.sh` PASS (q8_0 `94d1f9071ec4`, bf16 `9fde951db8b9`, 8/8 axes,
width probe flat+boundary maxdiff 0); MTP four-axis Protocol A `none == draft-mtp` all axes (R
`9274 87870767ff66`, P `6226 83c8ddd5aac7`, C `12654 8a6a5dbf15cb`, K `2173 b99f18798b64`; MTP faster on
all four); `test-backend-ops` `MUL_MAT` 4132/4132 (unpinned; pinned 4131/4132 is the known pre-existing
wide-f16 `n=2105344` case) and `TOPK_MOE` 726/726; `llama-batched-bench -npp 16 -ntg 32 -npl 1,4,8` rc 0;
coherence 4B `111 chars sha=7e6229b260f6` (1/3 GPU, default == wide=0), fingon 9B `0fcee4c7c9cb` (default ==
wide=0; RDNA3 T=6 plain topk), halo 4B `7e6229b260f6`; GPU journals clean.  The timing table above was not
independently re-timed in this pass.

**Record.**  `archive/work/pr-700-verify-folds-wide-r711/RESOLUTION.md`; `patches/README.md` 261231.014;
`INVARIANTS.md` r712; `DIAGNOSTIC.md`/`ENVIRONMENT.md` §86; `CONTRIBUTORS.md` PR #700; `WORKLOG.md`
261231.014.
