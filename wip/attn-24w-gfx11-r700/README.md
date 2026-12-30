# RDNA3: the gfx1100 prefill attention kernel handles 24 tokens per block (kernel 1.2x faster, 84K prompt read in 2.7 % less time, same output)

Thanks for looking at #690 so carefully and for keeping it in the archive, and for keeping the `p3_attn` kernels from #646 maintained through all the rebases since. Here is a faster version of the prefill one.

**The change.** On gfx1100 this kernel serves prefill for head size 128, GQA 16 and q8_0 KV (Muse Glimmer 1.5). Until now a block was 8 waves and dequantized each K/V tile for its own 8 query tokens. Now a block is 24 waves, one block per WGP, and stages three tiles between two barriers. Each tile is dequantized once for 24 tokens instead of 8. Three smaller things came along:

- sub-tiles that every token can see skip the mask work;
- scales and cell positions are loaded ahead, so no wave waits for memory between the barriers;
- the softmax takes fewer instructions.

One file (`fattn-prefill-rdna3.cu`), one commit, +370/-118. The decode path in that file, the cases it applies to and the `GGML_CUDA_PP_ATTN_RDNA3=0` switch are unchanged.

**The output is bit-identical**, so there is no numeric trade-off to weigh.

**Results.** 7900 XTX (303 W limit), Linux, ROCm 10.1, Muse-Glimmer-1.5-30B UD-Q4_K_XL, q8_0 KV, default settings, measured on r697. Order: stock, patch, patch, stock. One launch of the kernel (one layer that sees the whole context), 2048 tokens at 82K depth: 41.0 -> 34.1 ms.

`llama-bench`, time to read N tokens at a given depth (`-ub 2048`, mean of 6):

| tokens | 0 | 16K | 49K | 82K |
|---|---|---|---|---|
| 256 | 281 -> 283 ms | 310 -> 305 | 348 -> 334 | 383 -> 363 (-5 %) |
| 512 | 468 -> 470 ms | 519 -> 514 | 591 -> 574 | 656 -> 627 (-4 %) |
| 2048 | 1699 -> 1709 ms | 1876 -> 1861 | 2132 -> 2073 | 2373 -> 2272 (-4 %) |

At depth 0 I read the +0.6 % as the card warming up: the first stock run was the fastest, the last one equals the patch. With `-ub 512`, 2048 tokens take 1895 -> 1895 ms at depth 0 and 2338 -> 2270 ms at 49K.

`llama-server`, whole prompts:

| prompt | r697 | + patch | |
|---|---|---|---|
| 3K | 2.80 / 2.80 s | 2.79 / 2.79 s | even |
| 24K | 22.16 / 22.15 s | 21.88 / 21.88 s | -1.3 % |
| 84K | 84.4 / 84.8 s | 82.5 / 82.2 s | -2.7 % |

VRAM is the same, and so is writing speed.

**Checks**
- Bit-identical to the current kernel in 258 of 258 attention cases (different depths, token counts and masks), on r697 and again on r699. The server answers were identical too.
- `test-logits-width-probe` with q8_0 KV: PASS at 256 and 4096.
- `test-backend-ops -o FLASH_ATTN_EXT` on r697: 8100 / 8121 with and without this patch. The 21 cases are the LDS overlap in the general kernel that I sent separately. With that fix, r699 passes 8121 / 8121 with and without this patch.
- No GPU faults in the server runs.

**Worth knowing**
- Only gfx1100 was measured. The code also applies to gfx1101 and gfx1102; gfx1102 has fewer registers, so it could spill there. That would cost speed, not correctness.
- The gain is for long prompts. Below about 16K I would not expect a visible difference.

The commit is on r700, tree `f2f159bce894` -> `47bcf8b3ff2d`. It does not depend on the LDS fix, and the two apply in either order. The timings are from r697; the attention files did not change between r697 and r700. Logs are in `logs/`. Nothing urgent on our side, and I'm happy to rebase it, or to test other depths and batch sizes if that would help.
