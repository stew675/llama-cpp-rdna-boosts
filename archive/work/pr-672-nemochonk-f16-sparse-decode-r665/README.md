Thanks for the r657 decode fix. It brought q8_0 KV decode back on Nano, and its comment made it easy to see what was left for F16.

**What happens.** At decode and verify widths (up to 8 tokens), the r657 guard builds the dense top-k mask, because the quantized KV cache has no sparse kernel there. An F16 K/V pair does have one (tile), but with the dense mask alone it scans the whole cache, so decode slows down as the context fills.

**The patch** passes the top-k bound along with that same mask when K and V are both F16 and there are at most 8 tokens per stream. The backend can then gather only the visible cells. The mask is still built, so the dense kernel remains correct whenever the chooser prefers it. q8_0 KV and wide ubatches are unchanged.

**Measured on stock r665 vs r665 + this patch:** Nano UD-Q4_K_XL, 2x R9700, `-sm tensor -c 262144 -np 4 -kvu -ub 1024`, F16 KV, MTP n-max 3, greedy (one run each):

| prompt | ms per step, r665 | + patch | decode t/s, r665 | + patch |
|---|---|---|---|---|
| 31K | 21.1 | 19.3 | 136.2 | 141.7 |
| 130K | 30.0 | 22.1 | 90.0 | 117.5 |
| 253K | 39.4 | 24.0 | 73.8 | 119.1 |

The generated texts differ, and so does draft acceptance, so ms per step is the fairer comparison. Prefill speed and peak VRAM are the same. All three access codes placed in each prompt were found in every run.

**Purity: not bit-identical.** The sparse and dense kernels sum in a different order, so greedy text changes. Measured on r662 at `-ub 8`, against stock r662:

| KLD | PPL ratio | same top token |
|---|---|---|
| 0.00157 ± 0.00010 | 1.0011 ± 0.0007 | 98.33 ± 0.14 % |

(2 chunks of 8,192 tokens, wikitext-2. That build also carried our other patches.)

**Checks:** `FLASH_ATTN_EXT` 8059/8059 on gfx1201, 0 GPU faults.

**Worth knowing**
- There is no separate off switch. `LLAMA_NEMOCHONK_SPARSE_ATTN` still selects the mode for the whole sparse path. I'm happy to add a dedicated one if you'd like it.
- In one short chat (about 7K tokens) on our r658-based build, decode went from 160 to 135 t/s because the changed text had lower draft acceptance (157/291 vs 174/242). That was a single prompt, so I can't say whether it is typical.
- Only tested on gfx1201.

Diff: 1 file, +5. Logs are in `logs/`. Nothing urgent on our side.
