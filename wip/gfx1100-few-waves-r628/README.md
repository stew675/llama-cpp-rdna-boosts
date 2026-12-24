While looking for ways to speed up drafting with Muse Glimmer 1.5 on a 7900 XTX, I found that two of the matmul kernels used by the verify step are held back by the compiler's default occupancy. It assumes 16 waves per SIMD, which leaves 96 VGPRs per wave. Compiled for fewer waves and more registers, they are clearly faster, with bit-identical results.

Two commits on stock r628 (release `v20-6a72ead81-r628`, `rdna-boosts-all.patch` sha256 `14dec867`, tree `523331c4`; applied tree `efb9451a`). They apply with `git am`, and 0001 can be taken without 0002.

| | commit | files, +/- |
|---|---|---|
| 0001 | few-row MMQ, the 9..16-column WMMA kernel: at most 9 waves for Q4_K, Q5_K and IQ4_NL, 6 for Q6_K | 2, +28/-3 |
| 0002 | Q4_K MMVQ, 1..8 columns: a copy of `mul_mat_vec_q_ksplit` for at most 6 waves, used on large dense matrices only; from 6 columns on, the largest take 4 rows per block instead of 2 | 1, +66/-0 |

One switch for both: `GGML_CUDA_RDNA3_FEW_WAVES`, default on, `=0` goes back to the previous kernels. The attribute is guarded with `RDNA3_0` and the launch checks for the same, because a 7900 XTX is all I can test.

**Results.** 7900 XTX (gfx1100), Windows 11, ROCm 10.3.0a nightly.

Real use: `llama-server`, Glimmer 1.5 30B Q4_K with its DFlash drafter (n-max 15), temperature 0. Average of two server starts each, in the order off, on, on, off:

| prompt | off | on | |
|---|---|---|---|
| question about 29K tokens of code | 75.2 t/s | 80.5 t/s | **+7 %** |
| write code | 157.3 t/s | 175.0 t/s | **+11 %** |
| write an essay | 68.0 t/s | 72.0 t/s | **+6 %** |

Time of one whole decode step of W tokens, at depth 1024:

| W | 1 | 2 | 4 | 5 | 6 | 7 | 8 | 9 | 12 | 16 |
|---|---|---|---|---|---|---|---|---|---|---|
| Glimmer 30B Q4_K, off (ms) | 21.5 | 22.8 | 24.3 | 26.0 | 28.7 | 30.1 | 33.7 | 37.5 | 38.1 | 38.6 |
| on (ms) | 21.0 | 22.2 | 23.6 | 24.8 | 26.1 | 28.5 | 30.3 | 31.7 | 32.3 | 32.8 |
| | -2 % | -3 % | -3 % | -5 % | -9 % | -5 % | -10 % | **-16 %** | **-15 %** | **-15 %** |

At depth 30000 the same model gives -2 to -9 % at W 1..8 and -14 % at W 9 and 16. Smaller models, W 9 / 16:

| Qwen3 8B Q4_K_M | Qwen3 4B Q4_K_M | 4B Q5_K_M | 4B Q6_K | 4B IQ4_NL |
|---|---|---|---|---|
| -11 / -9 % | -14 / -12 % | -13 / -11 % | -7 / -6 % | -5 / -5 % |

At W 1..8 the 8B moves between +0.4 and -4.4 %, and the 4B is unchanged (within 0.6 %).

**Why 0002 has size limits.** Without them the 4B lost 1-2 % at W 1..4. In a sweep of 14 shapes from 2560x1024 to 21504x5376, small matrices were faster with more waves. So the new kernel is used only if both sides are at least 4096, and at W = 1 also only from 48M weights; the 4 rows per block need 48M weights too.

**Exactness.**
- All logits of all rows, switch on against off, for the seven model and depth combinations in `logs/step-times.log`: identical at every width measured.
- `test-logits-width-probe` (Glimmer, P 4096, ub 512, KV iq4_nl): PASS with maxdiff 0, and the same hashes with the switch on and off.
- `test-backend-ops -o MUL_MAT`, on and off: q4_K 174/174, q5_K 116/116, q6_K 96/96, iq4_nl 98/98.
- The generated text of the three prompts is the same in all four runs, with the same accepted drafts.
- With the switch off, the few-row kernels are byte-identical to a stock r628 build. The existing MMVQ kernels only differ in the addresses of their lookup tables.

**Things to know.**
- The best limit depends on how the compiler schedules the kernel, and the curve is not smooth: for Q4_K, 9 and 10 waves gave about -15 % on Glimmer, 8 and 11 only -8 to -9 %. Another ROCm version may move it, so it is worth checking on yours.
- The switch needs a second copy of the kernels: 46 more, about 450 KB of object code.
- The Q5_K, Q6_K and IQ4_NL limits come from the 4B only.
- I picked the limits on r611, where these kernels have the same source. All numbers in the tables are from r628.
- My test build also had a small local patch for the SWA cache types. It does not touch any ggml file.
- RDNA3.5, RDNA4 and Linux: not built or run.

Happy to change or rerun anything, or to use build-time defines instead of the switch if you prefer that.

🤖 Generated with [Claude Code](https://claude.com/claude-code)
