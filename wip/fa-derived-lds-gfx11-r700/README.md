# RDNA3: the derived-mask token ranges from r697 share their LDS address with the probability tile (wrong attention output on gfx1100 since r697)

Thanks for the Gemma4 work in r697, loading the token ranges once per block is a nice idea. While rebasing on r697 I ran `test-backend-ops` on the 7900 XTX and it found a small overlap that RDNA4 can't show. This card was free here, so I'm passing it on with a fix in case it's useful.

**What happens.** r697 keeps `s_tok_lo` / `s_tok_hi` / `s_bounds` right after the mask tile, at `tile_mask + ncols1*(nbatch_fa + 8)`. On RDNA3, `flash_attn_ext_f16_iter` already keeps something at that address: the probability tile (`prob`) of the scalar VKQ path, which runs when a K/V pair is only half visible to a query. The first such tile overwrites the ranges, and the K/V tiles after it are masked with whatever is there.

The allocation is already big enough for both (`nbytes_shared_prob` is in the total), only the offset is missing.

**The patch** places the ranges after `prob` on RDNA3. One file, `fattn-mma-f16.cuh`, and nothing changes on other architectures.

**Before and after**, 7900 XTX, Linux, ROCm 10.1:

| `test-backend-ops -o FLASH_ATTN_EXT` | passed |
|---|---|
| r694 | 8121 / 8121 |
| r697 and r699 | 8100 / 8121 |
| r699 + patch | 8121 / 8121 |

The 21 cases have errors from 0.03 to 7 (limit 0.0005). They cover q8_0, f16 and iq4_nl K/V, head sizes 64 to 512 and 9 to 512 query tokens. The full list is in `logs/`.

**How much it matters in practice.** Less than the op errors suggest, at least on the one model I tried. Perplexity of Muse-Glimmer-1.5-30B (q8_0 KV, 4 x 2048 tokens) with the general attention kernel was the same within noise:

| `-ub` | r699 | + patch |
|---|---|---|
| 512 | 3.4707 | 3.4674 |
| 2048 | 3.4665 | 3.4705 |

The standard error is 0.117. I have not tried other models, so I can't say whether any of them is hit harder.

**Base.** The commit is on r700, tree `f2f159bce894` -> `dd4c0dddc2db`. The tests above ran on r699; r700 only changes `common-context.cuh`, so the patched file is identical. Built and tested on gfx1100 only.

Nothing urgent on our side, and I'm happy to run anything else on this card that would help.
