Faster Q4_K checks on the 7900 XTX for speculative decoding and for two sessions at once. For Muse Glimmer 1.5, a step with 6 to 8 tokens takes 8 to 10 % less time, and two sessions with 4 tokens each take 8 to 9 % less. The output is bit-identical.

I run Glimmer with its drafter, often with two coding sessions in parallel. Their tokens are checked together, so a step has 4 to 16 tokens.

Four commits on stock r651 (release `v20-9c6a37dab-r651`, `rdna-boosts-all.patch` sha256 `635db6ba`, tree `0408db67`; applied tree `7e0de1a7`). They apply with `git am`.

| | commit | files, +/- | switch |
|---|---|---|---|
| 0001 | Q4_K `MUL_MAT` at 4 to 8 tokens in wave64, matrices from 4096 x 4096 | 5, +342/-60 | `GGML_CUDA_MMVQ_W64=0` |
| 0002 | matrices that read the same input (gate + up, Q + K + V) in one launch at 4 to 8 tokens, like #644 at 9 to 16 | 5, +108/-30 | `GGML_CUDA_MMVQ_W64_MULTI=0` |
| 0003 | test cases with large Q4_K groups at 3 to 16 tokens; the existing group cases are too small to reach these kernels | 1, +12/-7 | |
| 0004 | few-row WMMA kernel (9 to 16 tokens): one exact fma replaces an int32 multiplication and a conversion | 1, +26/-3 | none |

**How it works.**
- **0001:** at 8 tokens the math takes as long as reading the weights, and most of it is fp32 work. RDNA3 can issue fp32 operations in pairs. In wave32 the compiler finds few pairs, in wave64 the hardware always pairs them. Only `mmvq-w64-rdna3.cu` is compiled with `-mwavefrontsize64`.
- **0002:** small matrices leave part of the GPU idle at the end of each launch. One launch for all of them avoids that.
- **0004:** the WMMA accumulator starts at the bits of 1.5 * 2^23, so its bits read as a float are the sum plus a constant. One fma removes the constant and applies the scale. This is exact because the product fits into 24 bits.

**Results.** 7900 XTX (gfx1100), Windows 11, ROCm 10.3.0a nightly, Glimmer 1.5 30B Q4_K, q8_0 K/V, `GGML_CUDA_FA_STAGE_MAX_MB=1`, own test program. Measured on r649. Since then r650 and r651 only changed the iq4_nl attention (#658) and the MoE expert cache, which this test does not use. Stock was run before and after the patched build.

One session, ms per step:

| tokens | 1K context | 40K context |
|---|---|---|
| 1 | 20.8 -> 20.7 | 22.0 -> 22.0 |
| 4 | 24.0 -> 23.1 (**-4 %**) | 25.2 -> 24.3 (**-4 %**) |
| 6 | 26.8 -> 24.5 (**-9 %**) | 28.6 -> 26.3 (**-8 %**) |
| 8 | 28.7 -> 25.9 (**-10 %**) | 31.2 -> 28.0 (**-10 %**) |
| 9 | 32.4 -> 31.5 (-3 %) | 35.6 -> 34.8 (-2 %) |
| 16 | 33.5 -> 32.7 (-2 %) | 36.7 -> 35.9 (-2 %) |

Two sessions in one batch, ms per step:

| tokens | 1K context each | 40K context each |
|---|---|---|
| 4 + 4 | 28.9 -> 26.2 (**-9 %**) | 31.6 to 33.4 -> 29.2 (**-8 %** or more) |
| 6 + 6 | 34.6 -> 33.9 (-2 %) | 40.3 -> 39.4 (-2 %) |
| 8 + 8 | 35.3 -> 34.7 (-2 %) | 40.7 -> 39.9 (-2 %) |

**Correctness.**
- The hashes of all logits are the same as stock at 1, 4, 6, 7, 8, 9, 12 and 16 tokens, at 1K and at 40K context.
- KLD of 0001 and 0002 on against off, on r650 (build with one more, unrelated attention change), `-c 512 -ub 8`, 8 chunks: 0.000000, same top-1 100.000 %.
- `test-backend-ops`: `MUL_MAT_GROUP` 63/63 (57 plus 6 new), `MUL_MAT` with Q4_K 185/185.

**Not done.**
- Linux was not run.
- 0001 and 0002 are limited to RDNA3_0. 0004 also changes the few-row WMMA kernel on RDNA3.5 and RDNA4, and I can't test those cards. The arithmetic is exact there as well, but please check the speed.
- Only Q4_K has the wave64 kernel. Other types were not tried.

🤖 Generated with [Claude Code](https://claude.com/claude-code)
