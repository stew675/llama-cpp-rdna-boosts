Thanks for the r667 decode work on Nano. We were working on q8_0 decode at the same time, and your version gave us a much better baseline to measure against. Thanks also for taking #671 to #674 so quickly.

This is a series of three patches on r674. The first stands alone and is bit-identical. The other two change output at rounding level.

**0001: faster RDNA4 kernels for the 4-head lightning indexer.** `qsa_indexer_wmma16_keyreg` reads and converts its 64 keys again for every 16 tokens. For wide batches, the new kernel keeps the keys in registers across 512 tokens. For up to 16 tokens, one WMMA tile holds 4 tokens x 4 heads and no shared memory is needed. Loads and stores are 128 bits wide. In our kernel harness, 1024 tokens x 221,184 Q8_0 keys went from 8.56 to 2.40 ms. The kernel came out of a run of AMD's Hyperloom KernelForge, and we then reviewed and tested it.

**0002: Q8_0 K/V in the sparse tile kernel at decode/verify widths.** The tile kernel dequantizes just the selected rows of the raw cache, instead of using the `kv_rows` form.

**0003: Q8_0 indexer keys on the WMMA kernel.** It covers decode and prefill, so a row is scored the same way at every ubatch width.

0002 and 0003 are RDNA4 only. Other GPUs keep your r667 path.

**Stock r674 vs patched**, 2x R9700. One run each, so small differences may be noise.

Nano UD-Q4_K_XL, `-sm tensor -c 262144 -np 4 -kvu -ub 1024`, MTP n-max 3:

| prompt | F16 KV prefill t/s, r674 | + 0001 | Q8_0 KV ms per step, r674 | + all three |
|---|---|---|---|---|
| 31K | 4032 | 4153 | 21.1 | 19.4 |
| 130K | 2955 | 3101 | 25.0 | 21.9 |
| 253K | 2123 | 2294 | 29.4 | 23.3 |

At 253K, Q8_0 decode goes from 88.7 to 117.7 t/s. Draft acceptance also differed between those runs (53 vs 58 %), so ms per step is the fairer number. All three access codes placed in each prompt were found in every run.

Qwen3.8-Flash-Next UD-IQ4_XS with 0001 (`--n-cpu-moe 30 -ub 4096`, no draft): a 127K prompt goes from 2644 to 2723 t/s.

**Purity**
- 0001: Nano F16 logits are identical to stock (the `--kl-divergence-base` files have the same sha256, `-ub 1024`). The Flash-Next greedy text is the same too, and 170 of 170 output hashes match in the kernel harness (F32, F16 and Q8_0 keys, 1 to 1024 tokens, 65 to 262144 keys).
- 0002 + 0003, Q8_0 KV against stock r674, wikitext-2:

| ubatch | KLD | PPL ratio | same top token |
|---|---|---|---|
| 8 | 0.00148 ± 0.00006 | 1.0013 ± 0.0007 | 98.49 ± 0.14 % |
| 1024 | 0.00140 ± 0.00004 | 0.9998 ± 0.0005 | 98.23 ± 0.10 % |

**Checks:** `LIGHTNING_INDEXER` 374/374 and `FLASH_ATTN_EXT` 8131/8131 on gfx1201 (0002 adds Q8_0 sparse cases), 0 GPU faults.

**Worth knowing**
- Q8_0 prefill speed does not change on stock r674 (2273 vs 2274 t/s at 253K). The prefill half of 0003 is there for consistency between prefill and decode.
- 0003 uses the dense score matrix in prefill, so Q8_0 peak VRAM on the fuller GPU changes: 30.0 to 31.6 GB at 31K, 32.4 to 31.9 GB at 253K. At `-ub 2048` with 256K context it would need about 3 GB more (an estimate, not measured). `LLAMA_NEMOCHONK_FILTERED_INDEXER=1` brings back your filtered op.
- Switches: `GGML_CUDA_FA_TILE_Q8_SPARSE=0` returns to `kv_rows`, and `GGML_CUDA_LIGHTNING_INDEXER4_Q8=0` returns to the filtered indexer. 0001 has no switch of its own; I'm happy to add one.
- 0001 writes its scores with inline assembly, because no builtin emits the cache hint it uses (`TH_STORE_RT_NT`). In the harness that hint was worth about 2 % (2.40 vs 2.46 ms).
- In the Flash-Next test, two short decodes right after loading read 59.6 vs 55.1 and 62.9 vs 61.4 t/s (r674 vs patched), while decode after the long prompt was 50.8 vs 50.9. In our own r665-based build, the same kernel showed no short-decode slowdown (164.4 vs 165.7 t/s), so I think it is cold-cache noise, but I did not repeat it on stock.
- Only run on gfx1201.

Diff: 7 files, +406 / -43. Logs and the kernel harness are in `logs/`. Nothing urgent on our side.
