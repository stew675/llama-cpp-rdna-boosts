Follow-up to #636, from the same search for a faster verify step with Muse Glimmer 1.5 on a 7900 XTX. Three small changes that together save 3-7 % of a decode step from 7 tokens on. All outputs are bit-identical.

**Rebased on r637.** r636 changed the q8_1 cache entry, so 0003 no longer applied. It also follows the new `allow_q8_1_cache` rule now and never caches a temporary input. 0001 and 0002 have the same content as before. Checked again on r637 with Glimmer: all logits identical off against on at 4, 7, 8, 9 and 16 tokens (depth 1000 and 8000), 7 and 8 tokens -7 to -9 %, `MUL_MAT` q4_K, q5_K and iq4_nl 399/399.

Three commits on stock r637 (release `v20-9c6a37dab-r637`, tree `ffbbd6f1`, with the patches `ce88bc3a`). They apply with `git am` in this order. The measurements below are from r633, before the rebase.

| | commit | tokens | switch, `=0` is off | +/- |
|---|---|---|---|---|
| 0001 | Matmuls that read the same input (gate and up, or Q, K and V) run as one launch of the wide few-row kernel. The input is quantized once. | 9..16 | `GGML_CUDA_MMQ_FEW_MULTI` | +151/-6 |
| 0002 | The FA bitmap from the compact mask tensors is built once per mask, not once per layer. | all | `GGML_CUDA_FA_KQ_DERIVED_REUSE` | +83/-11 |
| 0003 | Q4_K MMVQ on matrices of at least 48M weights: the activation is repacked once, so that everything one dot product reads is adjacent, with the sums already computed. | 7, 8 | `GGML_CUDA_MMVQ_X2_HALF` | +197/-3 |

All three are on by default. 0001 and 0003 run on RDNA3_0 only, because a 7900 XTX is all I can test, and `GGML_CUDA_RDNA_FEW_WAVES=0` turns them off too. 0002 is not limited to an architecture.

**Results.** 7900 XTX (gfx1100), Windows 11, ROCm 10.3.0a nightly. Same build, all three switches off against on.

Time of one whole decode step of W tokens, Glimmer 1.5 30B Q4_K:

| W | 7 | 8 | 9 | 12 | 16 |
|---|---|---|---|---|---|
| depth 1000, off (ms) | 28.5 | 30.2 | 32.2 | 32.8 | 33.5 |
| on | -6 % | -7 % | -3 % | -4 % | -3 % |
| depth 30000, off (ms) | 32.5 | 34.7 | 35.2 | 35.9 | 36.3 |
| on | -6 % | -7 % | -5 % | -5 % | -5 % |

W 1, 2, 4 and 5 are unchanged (within 0.6 %). At 7 and 8 the gain is all from 0003. At depth 30000 and W 9 / 16, 0001 alone gives about -4 % and 0002 alone about -3 %.

Smaller models, W 9 / 16: Qwen3 8B Q4_K_M -2 / -1 %, 4B Q5_K_M -4 / -3 %, 4B IQ4_NL -4 / -4 %. 0003 gives the 8B less than 1 %.

Real use: `llama-server`, Glimmer with its DFlash drafter (n-max 15), temperature 0. Average of two server starts each, in the order off, on, on, off:

| prompt | off | on | |
|---|---|---|---|
| write code | 183.2 t/s | 187.6 t/s | **+2.4 %** |
| question about 29K tokens of code | 97.3 t/s | 98.7 t/s | **+1.4 %** |
| write an essay | 69.0 t/s | 69.0 t/s | 0 |

So this is a much smaller step than #636. The essay gains nothing because its drafts are short.

**Exactness.**
- All logits of all rows, off against on: identical at every width, depth and model above, with 0003 alone, with 0001 + 0002, and with all three.
- The generated text of the three prompts is the same in all four runs, with the same accepted drafts.
- Two sequences in one context, separate and unified KV: identical.
- `test-logits-width-probe` (Glimmer, P 4096, ub 512, KV iq4_nl): PASS with maxdiff 0, same hashes off and on.
- `test-backend-ops -o MUL_MAT`, off and on: q4_K 185/185, q5_K 116/116, q6_K 96/96, iq4_nl 98/98. `FLASH_ATTN_EXT`, on: 7978/7978.
- The existing kernels keep their machine code. Compared with a stock r633 build, the only differences are addresses of lookup tables, line numbers and path lengths in `NO_DEVICE_CODE`, and the offset of one kernel argument in the wide few-row kernels.

**Things to know.**
- `test-backend-ops` had no Q4_K case big enough for 0003, or for the 48M rule from #636, so 0003 adds 11. It cannot reach the merged launch of 0001, because that needs two matmuls in one graph. For 0001 the evidence is the logits and the text.
- 0003 is limited to where it pays. The repacking costs about 1.6 us per activation, and in a standalone test up to 6 tokens and the smaller matrices did not earn that back.
- With `GGML_CUDA_RDNA_FEW_WAVES_LOG=1`, large matrices at 7 and 8 tokens now print `mmvq_q4k_x2_half` instead of `mmvq_q4k_wide`. Gate 80 should still find its line, but I have not run it.
- 7 more kernels, about 41 KB of code. 0002 keeps one 16 KB buffer per context.
- RDNA3.5, RDNA4 and Linux: not built or run.

If 0003 is too much code for two widths, 0001 and 0002 are fine without it.

🤖 Generated with [Claude Code](https://claude.com/claude-code)
