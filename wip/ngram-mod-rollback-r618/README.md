Thanks for `LLAMA_NGRAM_V2_REPLAY` (the D169 port). On a single slot it turns the host checkpoint + replay of a long n-gram draft into a device `seq_rm`, and that's where most of the gain below comes from.

Flagging in case it's useful: with more than one slot (the server default here gives 4) the replay depth is refused, for the reason in `common_ngram_replay_depth`: a 64-token verify can be split across ubatches when another sequence shares the batch. So a multi-slot server keeps the host checkpoint for every ngram-mod draft longer than the model drafter's `n_rs_seq` (3 for MTP). On 2-GPU Flash-Next a 15-token verify then costs 77.5 ms instead of 47.6 ms.

This patch covers the shorter case that is already safe under multiple slots. `need_n_rs_seq()` also counts the ngram-mod draft length, up to your rollback depth bound of 15. Before the context is created, `common_init_result` caps that share at the MoE verify band − 1 and below the ubatch, since `split_equal` keeps n_rs_seq + 1 tail tokens. That's the same bound the model drafters run under at 8..15. The share is dropped when ngram-mod drafts cannot be that short (no band clamp, n_min 48). The model drafter's own n_max is never lowered, and draft contexts keep n_rs_seq 0. 2 files, +39 / −1.

**Measured on stock r612 (6323788bf1) vs r612 + this commit** (applies cleanly on r618; `common/` is unchanged since r612). Flash-Next UD-IQ4_XS, 2x R9700, `-sm tensor --n-cpu-moe 48 --host-experts pool -ub 2048`, MTP n-max 3 + `--spec-type ngram-mod` defaults; 5 prompts, 5000-token cap, greedy:

| | stock | + `LLAMA_NGRAM_V2_REPLAY=1` | + this patch |
|---|---|---|---|
| `-np 4` (default) | 83.5 t/s | (refused) | **97.3 t/s** |
| `-np 1` | 90.8 t/s | 109.2 t/s | 111.5 t/s |

Greedy outputs: on 4 of 5 prompts this patch gives the same output as `LLAMA_NGRAM_V2_REPLAY=1`. On the code prompt the two arms differ from each other at `-np 1`, and both differ from stock. At `-np 4` this patch's code-prompt output equals the replay arm's `-np 1` output. That fits the 8-row kernel-family switch noted in GREEDY-PURITY. With the band clamp the window is 15, so this is the same near-tie trade you allow for model drafters at 8..15. 0 faults in every arm; per-prompt numbers and hashes are in `logs/`.

Nothing urgent on our side. If you'd rather have it opt-in (or behind the existing `LLAMA_NGRAM_V2_REPLAY` switch) I'm happy to rework it that way and re-run any configurations you'd like.
