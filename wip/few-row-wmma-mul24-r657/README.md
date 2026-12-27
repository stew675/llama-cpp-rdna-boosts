Thanks for `mul_mat_vec_q_ksplit_x2_half`. We had been working on our own 5-8 column Q4_K kernel for the 7900 XTX, and yours is as fast and exact, so we dropped ours. This one line is what was left over, offered in case it's useful.

`mmq_few_wmma_vec_dot_q45_K` multiplies the WMMA result by the block scale with a plain 32-bit multiply, which is quarter rate on AMD. `ggml_cuda_mul_small` is already used for this in the MMVQ dot products. Its 24-bit multiply is exact here: the sums stay below 2^17 (32 products of an int8 and at most 31) and the scales below 2^6.

One commit on stock r657 (release `v20-9c6a37dab-r657`, tree `8a2ff8c941a8`; applied tree `4044d91af447`), +1/-1. It also applies cleanly to r658 (applied tree `baf10df9b556`).

**Results.** r657, 7900 XTX, Linux, ROCm 10.1, `test-backend-ops perf`. The test matrix is 79872 x 6656, so it doesn't fit in the 96 MB cache; times are µs scaled to 19968 rows. Each number is the mean of two runs, which agreed within 0.3 µs.

| columns | Q4_K | | Q5_K | |
|---|---|---|---|---|
| 9 | 112.3 -> 104.5 | -7 % | 128.3 -> 122.8 | -4 % |
| 12 | 114.6 -> 107.0 | -7 % | 131.0 -> 125.1 | -5 % |
| 16 | 116.2 -> 108.6 | -7 % | 133.0 -> 127.2 | -4 % |

8 columns (`mul_mat_vec_q_ksplit_x2_half`) are unchanged, as expected.

**Checks.** `test-backend-ops -o MUL_MAT`: 3796/3796 on gfx1100.

**Things to know.**
- These are times for single launches. We did not measure a whole-model gain on r657 for this line alone.
- The function is shared with RDNA3.5 and RDNA4, and we have not run it there.

Nothing urgent, and please feel free to just take the line.
