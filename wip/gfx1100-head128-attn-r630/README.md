# wip/gfx1100-head128-attn-r630

Thanks for the quick work on #634, and for covering the multi-device split there too. While running Muse Glimmer 1.5 as a coding-agent server on a 7900 XTX, we found the attention at its shape (head size 128, 32 query heads on 2 KV heads, q8_0 KV) taking about half of a deep prefill. Here is a kernel for that shape, plus a small fusion for the DFlash-2 drafter, offered in case they're useful.

Two independent commits on stock r630 (release `v20-9c6a37dab-r630`, tree `3c2be40b3f83`; applied tree `ed16d23f88c8`). They apply with `git am`, and either can be taken without the other. They also apply cleanly to r636 (applied tree `e10b53d20254`); the builds and measurements are from r630 and r626, as marked.

| | commit | files, +/- |
|---|---|---|
| 0001 | flash attention for head size 128, GQA 16, q8_0 K/V on RDNA3_0 WMMA: prefill (from 192 tokens), decode and verify (1..8 tokens) | 5, +566/-0 |
| 0002 | the dynamic convolution of a DFlash-2 draft layer in one launch (20 graph nodes, 20 times per draft step) | 5, +321/-0 |

Both are on by default on RDNA3_0 only. Off: `GGML_CUDA_PP_ATTN_RDNA3=0` (all of 0001), `GGML_CUDA_DEC_ATTN_RDNA3=0` (its decode part), `GGML_CUDA_FUSE_DFLASH_CONV=0` (0002; `=1` enables it on every device).

**Results.** 7900 XTX, Linux, ROCm 10.1, r630. `llama-server`, Glimmer 1.5 30B UD-Q4_K_XL with its DFlash-2 drafter (n-max 3), `-fa on -ctk q8_0 -ctv q8_0 -c 524288 -np 2 --no-kv-unified -b 2048 -ub 1024`, `GGML_CUDA_MMB_DENSE_TYPES=q4_k`, temperature 0, 512 tokens. Same build, switches off / on; off is the mean of a run before and a run after.

| prompt | prefill t/s | | decode, ms per verify step | |
|---|---|---|---|---|
| 8K | 1298 -> 1358 | +5 % | 31.9 -> 31.0 | -3 % |
| 48K | 1148 -> 1273 | +11 % | 35.2 -> 31.9 | -9 % |
| 108K | 934 -> 1106 | +18 % | 39.9 -> 33.2 | -17 % |
| two slots, 30K each | 592 -> 650 per slot | +10 % | 56.6 -> 53.9 and 52.2 -> 49.2 | -5 % and -6 % |

We give the time per step because the accepted drafts differ slightly wherever the text does. VRAM in use after the run was about 400 MiB lower with the switches on.

One attention op of 0001:

| keys x tokens | generic | new | NMSE against a double-precision reference |
|---|---|---|---|
| 98304 x 1024 | 48.8 ms | 28.5 ms | 5.5e-4 -> 5.5e-7 |
| 3328 x 1024 (sliding window) | 1.85 ms | 0.84 ms | 2.7e-5 -> 3.2e-7 |
| 98304 x 4 | 0.67 ms | 0.17 ms | 1.5e-5 -> 5.1e-7 |
| 3328 x 4 | 0.065 ms | 0.049 ms | 1.2e-6 -> 4.8e-7 |

0002 alone, measured on r626 in the order off, on, on, off: 31.15 -> 30.79 ms per step at 8K and 31.57 -> 31.06 at 20K (-1.2 % and -1.6 %).

**Exactness.**
- 0001 is **not** bit-identical to the generic kernel. It accumulates in f32, so it rounds differently; greedy text is the same at 8K and differs at 48K and 108K.
- KLD, measured on r626 with 8192-token chunks, against the generic kernel at `-ub 1024`. Prefill (8 chunks): 0.00055, 99.32 % same top token; as a yardstick, the generic kernel at `-ub 512` gives 0.00039, 99.44 %. Batches of 8 tokens (3 chunks): 0.00074, 99.28 %; the generic kernel gives 0.00082, 99.19 %.
- The keys of a decode batch are dealt to the blocks in a way that does not move when the cache grows, so greedy text is the same with and without the drafter (checked on r626 at 8K, 48K, 108K and with two slots).
- Masks with holes, sliding windows, tokens that see no key, and tiny softmax weights were compared with the reference: no non-finite values, and a token that sees nothing returns zeros.
- 0002 keeps the operations, their order and their rounding. Text and accepted drafts were identical on and off in every run.
- 0 GPU faults in every run.

**Things to know.**
- 0001 takes only this shape. Everything else stays on the existing paths, including 9..191-token batches and regions that keep only their newest cells in VRAM.
- 0002 was tested with 2 taps, blocks of 2 and 4 tokens, and one sequence per draft batch. The matcher declines anything it doesn't recognise.
- To keep 0002's chain together, `build_dflash2_conv` now expands its input first. That changes only the node order, but it does so on every backend.
- Only a 7900 XTX was tested. RDNA3.5, RDNA4 and tensor split were not run; both commits are off there by default.
- #636 (in r633) touches different kernels, and these two apply cleanly with it.

One finding that may help with other gfx11 WMMA kernels: when a WMMA operand is built from 32-bit words, clang tends to take it apart into 16-bit halves and rejoin them after a branch (pairs of `v_lshrrev_b32` and `v_mov_b16`). An empty `asm("" : "+v"(x))` on the 32-bit vector before the bit cast avoids it. It took the 98304-key op from 30.5 to 26.9 ms.

Nothing urgent on our side. Happy to run other shapes or models, split this into two PRs, or reshape it to fit your block layout.
