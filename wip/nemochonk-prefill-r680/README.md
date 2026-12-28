Thanks for the careful work on #679. Your finding that our dense score matrix ran out of memory at `-ub 2048` was very useful, so this series scores in blocks. With r680 as you shipped it, that shape has 62 MiB to spare in our setup, and with this series it has about 1.6 GiB. The rest of the series is about prefill speed.

It is seven patches on r680, and goes on top of #681 (the short-prompt top-k fix).

**Stock r680 vs patched**, Nano UD-Q4_K_XL, 2x R9700, `-sm tensor -c 262144 -np 4 -kvu`, MTP n-max 3. One run each, so small differences may be noise. "Patched" includes #681, which does not change the speed. VRAM peak is the highest use on the fuller GPU across all three prompts; each card has 32624 MiB.

| KV, ubatch | build | prefill t/s, 31K | 130K | 253K | decode ms per step, 253K | VRAM peak MiB |
|---|---|---|---|---|---|---|
| Q8_0, 1024 | r680 | 4162 | 3036 | 2238 | 23.33 | 32236 |
| | patched | 4842 | 4593 | 4323 | 21.84 | 30671 |
| Q8_0, 2048 | r680 | 4470 | 3213 | 2361 | 23.34 | 32562 |
| | patched | 5336 | 5094 | 4797 | 21.93 | 30993 |
| F16, 1024 | r680 | 3626 | 2777 | 2240 | 23.67 | 32551 |
| | patched | 4891 | 4664 | 4413 | 22.28 | 31473 |

All three access codes placed in each prompt were found in every run, with 0 GPU faults.

**The patches**

| patch | what it does | output |
|---|---|---|
| 0001 | Top-k over long rows (16K columns and more) reads each row once instead of five times: a sample gives a threshold, then an exact selection among the candidates. 1024 rows x 221,184: 8.44 → 2.68 ms. | same set |
| 0002 | The dense lightning indexer takes the cell positions and visible ranges, as your other two ops do. The packed kq mask (450 MB per ubatch at 221K cells) is no longer filled and uploaded in prefill. RDNA4. | same bits |
| 0003 | The sparse attention lists come from a bitmap in shared memory, up to 262,144 cells. `FLASH_ATTN_EXT`, 1024 queries at 221,184 cells: 13.18 → 8.92 ms. | same bits |
| 0004 | The sparse tile kernel now runs at 8 or more heads per KV head (it needed 12) with a Q8_0 cache on RDNA4. 0005 needs this for decode. | rounding |
| 0005 | `-sm tensor` splits the 16 query heads over the devices, with K and V mirrored. Until now one device computed each attention layer while the other waited. | rounding |
| 0006 | `-sm tensor`: each device scores its own tokens in the indexer, at most 512 at a time. The score matrix stays at or below 0.5 GiB per device at any ubatch size. | same lists |
| 0007 | With 0006 in place, Q8_0 keys can use the WMMA indexer in prefill too, so prefill and decode score a row the same way. | rounding |

**What each step adds** (Q8_0, `-ub 1024`, prefill t/s, cumulative):

| | 31K | 130K | 253K |
|---|---|---|---|
| r680 + #681 | 4120 | 3037 | 2250 |
| + 0002, 0003, 0004, 0007, and the 512-token blocks of 0006 | 4420 | 3829 | 3370 |
| + 0001 | 4541 | 4152 | 3818 |
| + 0005 | 4743 | 4382 | 4032 |
| + the token slices of 0006 | 4842 | 4593 | 4323 |

The `r680 + #681` row is its own run, so it differs slightly from the r680 row above.

Most of the decode gain comes from 0001: at 253K, adding it takes a step from 23.33 to 22.13 ms, and the full series reaches 21.84 ms.

**Purity**
- F16 KV with the head split off (`LLAMA_NC_TP_ATTN=0`): the `--kl-divergence-base` files have the same sha256 as without the series (2 chunks of 8192 tokens, `-ub 1024`). The token slices and blocks of 0006 were on, so this covers 0002, 0003 and 0006.
- That run is too short to reach 0001, so we checked it in a harness: 637 of 637 cases match an exact CPU selection, including ties, signed zeros and rows built to mislead the sample.
- 0003 at depth: 36 of 36 output hashes match r680, 16K to 270K cells.
- Q8_0 KV, 4 chunks of 8192 tokens. The reference for all four rows is r680 + #681 at `-ub 1024`. The controls are r680 + #681 itself at another ubatch size, so they show how much rounding alone moves the numbers:

| | mean KLD | same top token |
|---|---|---|
| series, ub 1024 | 0.00155 ± 0.00005 | 98.19 ± 0.15 % |
| control, ub 512 | 0.00163 ± 0.00006 | 98.18 ± 0.15 % |
| series, ub 8 | 0.00160 ± 0.00005 | 98.32 ± 0.14 % |
| control, ub 8 | 0.00167 ± 0.00007 | 98.18 ± 0.15 % |

**Checks:** `TOP_K` 534/534, `LIGHTNING_INDEXER` 374/374 and `FLASH_ATTN_EXT` 8167/8167 on gfx1201. Qwen3.8-Flash-Next UD-IQ4_XS (`--n-cpu-moe 30 -ub 4096`) gives the same greedy text, and runs at about the same speed: a 127K prompt runs at 2743 to 2800 t/s patched and 2787 to 2819 on r680 (three runs each, one of the patched ones with 0001 switched off). One short decode right after loading read 49.8 t/s on the patched build. The other five, on both builds, were 57.8 to 60.1, so I think it was noise.

**Worth knowing**
- Mirroring K and V in 0005 costs 0.5 to 1.0 GiB more per device at 262,144 cells with Q8_0. The other patches save more than that at 130K and 253K. At 31K the peak is about 140 MiB higher than r680 (30504 vs 30362 MiB).
- Switches: `GGML_CUDA_TOP_K_FILTER=0` (0001), `LLAMA_NC_TP_ATTN=0` (0005), `LLAMA_NC_TP_INDEXER=0` (the token slices of 0006) and your `GGML_CUDA_LIGHTNING_INDEXER4_Q8=0` (0007). 0003 and 0004 have no switch; I'm happy to add them.
- `LLAMA_NEMOCHONK_DERIVED_MASK=0` turns off 0002, and with it 0006 and the prefill half of 0007. It also turns off your existing derived masks, so it is slower than r680 (1635 t/s at 253K, with 0005 and the token slices off too).
- On gfx1100 we only checked that it compiles. Everything was run on gfx1201.

Diff: 10 files, +539 / -56. On top of #681 it gives tree `3f939c0f`. It also applies cleanly to r681, whose only source change is in `mm.cu`; the measurements are on r680. Logs and the harnesses are in `logs/`. Nothing urgent on our side.
