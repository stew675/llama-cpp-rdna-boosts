# Two small fixes for r690-r694: few-row cache key, gather scratch on 2 GPUs

Thanks for merging #687 so quickly, and for resetting the counter on idle slots, which I had missed. While moving to r693 I ran into two things, flagging them in case it's useful.

**0001: Qwen4-35B-A3B Q4_K_M writes `3333...` for prompts of about 20-60 tokens (RDNA4).** I see it on stock r692 and r693, also on one GPU; our r684-based build is fine. The few-row WMMA path now keeps the converted src1 in the Q8_1 cache under one layout id, but the sums are stored differently for Q4_K / Q5_K (DS4) and Q6_K / IQ4_NL (D4). In a file with both, the second type can read the first one's layout. The patch adds the layout to the id. Stock r693 with it writes normal text at all 7 prompts I tried (5 to 14,857 tokens). NemoChonk Nano UD-Q4_K_XL was not affected.

**0002: 228 MiB less VRAM per GPU with 2 ranks.** The full-round gather scratch also grows with 2 GPUs, where the direct-write gather doesn't read it. With Flash-Next UD-IQ4_XS at `-ub 4096` on 2x R9700, our r693-based build ran out of memory at a 260K prompt. With the patch it completes. 3 ranks are unchanged; I have no 3-GPU machine to test on.

The runs above are on r693. Both patches also apply to r694 (tree `00593a14e7c2`) and give tree `93a8f438f9a2`.

One more small thing: `tests/test-moe-kq-i8-q50-q80.cpp` doesn't compile here because of `std::expf`; `std::exp` should do.

Nothing urgent on our side, and I'm happy to run more tests.
