# RDNA3: the gfx1100 decode attention kernel handles 8 tokens per block (same output, attention op 11-20 % faster at 8 tokens, small end-to-end gain)

Thanks for merging #697 and #699 so quickly, and for keeping the `p3_attn` kernels in shape through the rebases. This is a follow-up to #695: that one was about reading, this one is about writing with a drafter. The end-to-end gain is small, so please weigh it against the extra code.

**The change.** On gfx1100 the `p3_attn` kernel also serves decode (1 to 48 tokens), for head size 128, GQA 16 and q8_0 KV (the shapes of Muse Glimmer 1.5). A block handled 4 tokens, so a draft step of 5 to 8 tokens loaded and dequantized every K/V tile twice. Now:

- for 5 to 48 tokens a block handles 8 tokens, which share each tile;
- up to 12K cells (in practice the layers with a sliding window), a block looks at the packed mask first and skips tiles that none of its tokens sees;
- for 5 to 48 tokens, the partial sums of tokens that see nothing are no longer stored, and a small combine kernel, `p3_combine`, adds up the rest in the same order as `flash_attn_combine_results`.

Batches of 1 to 4 tokens keep their block size and the general combine kernel; besides the mask check they only get small changes in load order. It is one file (`fattn-prefill-rdna3.cu`), one commit, +326/-30, with no new switch; `GGML_CUDA_PP_ATTN_RDNA3=0` still turns off the whole kernel.

**The output is bit-identical**, so there is no numeric trade-off to weigh.

**Results.** 7900 XTX (303 W limit), Linux, ROCm 10.1, legacy pool, q8_0 KV, measured on r707. Order: stock, patch, patch, stock; the numbers are means of the two runs.

The attention op alone:

| query tokens | keys | r707 | + patch | |
|---|---|---|---|---|
| 8 | 84K | 223 us | 185 us | -17 % |
| 8 | 35K | 122 us | 98 us | -20 % |
| 8 | window of 2048 | 50 us | 40 us | -20 % |
| 8 | 49K, derived mask | 134 us | 120 us | -11 % |
| 16 | 84K | 393 us | 336 us | -14 % |
| 4 | 84K | 125 us | 120 us | -4 % |
| 1 | 84K | 108 us | 106 us | -3 % |
| 2048 (prefill) | 35K | 14.74 ms | 14.83 ms | +0.6 % |

`llama-server`, Muse-Glimmer-1.5-30B UD-Q4_K_XL with its DFlash-2 drafter (`--spec-draft-n-max 7`), time per draft step:

| context | | r707 | + patch | |
|---|---|---|---|---|
| 2K | greedy / sampled | 34.8 / 31.5 ms | 34.7 / 31.4 ms | even |
| 34K | greedy / sampled | 34.9 / 32.0 ms | 34.5 / 31.9 ms | -1.1 % / -0.3 % |
| 77K | greedy / sampled | 35.8 / 32.8 ms | 35.3 / 32.5 ms | -1.4 % / -0.8 % |
| two chats, ~10K each | sampled | 39.5 ms | 38.9 ms | -1.4 % |

In an earlier trace of this model on our own build, attention was about a tenth of a step at 80K, which is why so little of the kernel gain is left. VRAM is the same.

**Checks**
- Bit-identical to the current kernel in 426 of 426 attention cases (1 to 2048 tokens, 64 to 131072 keys, windows, holes, tokens that see nothing, both mask forms, two streams, q8_0 and iq4_nl).
- All server replies are the same text with and without the patch.
- `test-backend-ops -o FLASH_ATTN_EXT`: 8149 / 8149 with and without it. `test-logits-width-probe` with q8_0 KV: PASS at 256 and 4096.
- A kernel trace of one reply shows the new path in use (6812 launches of the 8-token kernel and of `p3_combine`), and there were no GPU faults.
- Repeated on r711 (one run each): the 426 cases, `FLASH_ATTN_EXT` and the server replies again match stock.

**Worth knowing**
- Only gfx1100 was measured. gfx1102 and gfx1103 stay on 4 tokens per block, because they have too few registers for the wider one, but they do get the mask check. gfx1101 gets all of it. I have none of these cards to test on.
- The prefill kernel is built from the same template, and I measured it 0.6 % slower in the op test. I could not see that in whole prompts: both builds read 43K tokens at 967 to 987 t/s.
- Without a drafter I would expect next to no gain for one chat (the 1-token op is 3 % faster); I did not time that in the server.

The commit is on r711, tree `a0ae27279690` -> `8c4c59551c19`. The timings are from r707; the attention files did not change in between. Logs are in `logs/`. Nothing urgent on our side, and I'm happy to rebase it, or to test other shapes if that would help.
