Thanks for integrating #678 so quickly, and for reproducing the numbers on ROCm 10.2. While measuring that one I came across a gap in our own #646 kernel, and this small follow-up closes part of it.

**The change.** On gfx1100 the split-key attention (`p3_decode`: head size 128, GQA 16, q8_0 KV) takes batches of up to 8 tokens, and the prefill version takes 192 and up. Everything in between uses the generic kernel, which falls behind as the context grows. The patch raises `P3_MAXQ_DEC` from 8 to 48. The kernel itself is unchanged; the other edits are comments.

This helps ngram drafts, which can be wider than 8 tokens, and short follow-up reads.

One commit, +4/-4. It was measured on r681. r682 has the same tree (`aade4e40188e`), so it applies there unchanged (applied tree `89840a57e598`).

**One pass.** 7900 XTX, Linux, ROCm 10.1, Muse-Glimmer-1.5-30B UD-Q4_K_XL, q8_0 KV. Time in ms for one `llama_process` call of N tokens at three context depths, stock -> patch. Each number is the mean of two runs, in the order stock, patch, patch, stock:

| tokens | 2K deep | 16K deep | 48K deep |
|---|---|---|---|
| 8 (same kernel) | 29.2 -> 29.3 | 30.8 -> 30.9 | 33.8 -> 33.8 |
| 9 | 34.1 -> 29.9 | 40.8 -> 31.6 | 53.2 -> 34.8 |
| 16 | 35.1 -> 32.0 | 42.1 -> 34.3 | 54.6 -> 38.5 |
| 32 | 60.2 -> 59.8 | 70.5 -> 64.6 | 85.1 -> 71.4 |
| 48 | 78.2 -> 77.6 | 90.7 -> 84.5 | 105.1 -> 94.7 |

I stopped at 48 because in an earlier test on an r656-based build the two kernels were about even at 64 tokens, and the split-key one was 5-7 % slower at 96.

**In the server.** Same model with the DFlash-2 drafter (n-max 7) and ngram-mod drafts of 4 to 15 tokens, one slot, same run order:

| | stock | patch | |
|---|---|---|---|
| code edits, 12K context, ms per writing pass | 35.56 / 35.47 | 34.49 / 34.76 | -2.5 % |
| code edits, 48K context, ms per writing pass | 36.94 / 36.97 | 36.05 / 36.05 | -2.4 % |
| reading 13 to 45 new tokens, 60K context | 123 to 182 ms | 115 to 174 ms | -5 to -6 % |

I compare time per pass because the sampled replies differ between the two builds, so tokens per second depends on how many drafts happened to be accepted. Passes with a DFlash draft are at most 8 tokens wide here and don't change, so without ngram drafts I'd expect no difference while writing.

**Checks**
- `test-backend-ops -o FLASH_ATTN_EXT`: 8103/8103 on gfx1100.
- `test-logits-width-probe` (q8_0 KV, 256 and 4096 tokens) passes, with the same hashes as stock.
- KLD against stock at `-ub 8`, 3 chunks of 8192 tokens: at `-ub 16` 0.000801 stock and 0.000800 patched, at `-ub 48` 0.000781 and 0.000786.
- In a kernel trace of reads of 13 and 33 tokens, all 208 generic attention launches move to the split-key kernel.

**Worth knowing**
- This is not bit-identical: passes of 9 to 48 tokens round differently than before, so sampled or greedy text can change where such a pass occurs.
- The scratch buffer for the key parts grows with the batch, about 1.6 MB per token, so about 75 MB at 48 tokens. The pool may keep one buffer for each new width. In the server runs VRAM was about 50 MB lower than stock.
- Only the 7900 XTX was measured.

The logs and the small timing program are in `logs/`. Nothing urgent on our side, and I'm happy to test other widths or depths if that would help.
