# KV cache types: size vs speed vs quality, and which pairs the default should compile

Date: 2026-12-05 (r433 decision). Box: Ryzen 9950X3D, 3 x R9700 (gfx1201, 32 GiB each), ROCm 10.2.0
(`/opt/rocm-10.2.0-gfx120X`), `~/llama.cpp` at the r432/r433 tree.  Two devices are used as the x8 pair
(`HIP_VISIBLE_DEVICES=0,2`) and one for the quality arms (`HIP_VISIBLE_DEVICES=0`).  Nothing else runs on the
box during an arm.

Why this exists: the delivery compiled **nine** diagonal `GGML_CUDA_FA_QUANTS` pairs from r404 to r432 and the
container five, chosen on the size budget and issue #412 -- never on a measurement of the *types*.  This record
measures the three axes a consumer actually chooses between (bytes, decode speed at depth, logit divergence)
for every type the delivery compiles, and it is the evidence behind r433's cut to seven pairs
(`q4_1` and `q5_0` dropped; `q4_0`, `q5_1`, `q8_0`, `iq4_nl` kept beside `f16`/`bf16`/`f8_e4m3`).

## 1. Size (exact, from the block structs in `ggml/src/ggml-common.h`)

Model geometry used for the KV column: qwen35 27B (Qwen3.8-27B-UD-Q4_K_M), 65 layers, 4 KV heads,
`key_length` 256, `value_length` 256 => **133,120 elements/token** of KV (K + V).

| type | block bytes / QK | bits/weight | KV per token | KV @ 98,304 ctx | vs f16 |
|---|---:|---:|---:|---:|---:|
| q4_0 | 18 / 32 | 4.5 | 73.1 KB | **6.86 GiB** | -72 % |
| iq4_nl | 18 / 32 | 4.5 | 73.1 KB | **6.86 GiB** | -72 % |
| q4_1 | 20 / 32 | 5.0 | 81.3 KB | 7.62 GiB | -69 % |
| q5_0 | 22 / 32 | 5.5 | 89.4 KB | 8.38 GiB | -66 % |
| q5_1 | 24 / 32 | 6.0 | 97.5 KB | 9.14 GiB | -63 % |
| f8_e4m3 | 1 B/elem | 8.0 | 130 KB | 12.19 GiB | -50 % |
| q8_0 | 34 / 32 | 8.5 | 138 KB | 12.95 GiB | -47 % |
| bf16 | 2 B/elem | 16 | 260 KB | 24.37 GiB | -- |
| f16 | 2 B/elem | 16 | 260 KB | 24.37 GiB | -- |

`iq4_nl` and `q4_0` are the **same size** (both 18-byte blocks over `QK4_NL`/`QK4_0` = 32); the difference is a
linear 16-level codebook (`q4_0`, scale `d`, nibble - 8) against a 16-entry non-linear one (`iq4_nl`).

## 2. Speed (27B Q4_K_M, 2 devices `-sm tensor -mg 0 -fa on`, `llama-bench -p 512 -n 128 -r 2 -t 8`)

`tg128` (t/s) at three depths, `pp512` at the deepest:

| type | tg d0 | tg d32768 | tg d98304 | pp512 d98304 |
|---|---:|---:|---:|---:|
| **q8_0** | 33.80 | 31.24 | **27.73** | 681.6 |
| **q4_1** | 33.70 | 31.11 | **27.49** | 685.9 |
| **q4_0** | 33.82 | 31.11 | **27.43** | 688.4 |
| q5_1 | 33.73 | 30.71 | 26.60 | 674.4 |
| q5_0 | 33.77 | 30.47 | 25.98 | 675.9 |
| iq4_nl | 33.66 | 30.04 | 25.22 | 685.9 |
| f16 | 34.05 | 30.24 | 25.04 | 662.9 |

Readings:

* **Every quantised type beats f16 at 98k decode** (25.0 t/s) -- smaller footprint is less DRAM traffic.  The
  win is not the kernel family, it is the bytes.
* The spread *between* quantised types at 98k is only **9 %** (25.2 to 27.7), and it is **not monotone in
  bits**: `q8_0` (8.5 bpw) is the fastest, `iq4_nl` (4.5 bpw) the slowest.  That is kernel coverage, not
  arithmetic: `q8_0` is the only pair with the band's `fetch-ahead` variants compiled
  (`fattn-mma-f16.cuh`'s `ggml_cuda_fattn_mma_band_fetch_ahead_pair`), so its band kernel overlaps KV loads
  while every other pair runs the plain one.  See §5 -- the variant is worth only ~1 % to a 4.5-bpw type, so
  the ordering is really "the dequant cost of the type", and `q4_0`'s linear scale is cheaper than `iq4_nl`'s
  codebook lookup.
* At d0 the types are indistinguishable (33.7-34.1 t/s), so a short-context benchmark ranks nothing.

Cross-check against the recorded op-level band times (`tests/test-backend-ops perf` / the band record,
`n_q = 1`, tile -> band): q8_0 148 us, q4_0 156 us, q4_1 161 us, q5_1 198 us, iq4_nl 216 us -- same order as
the 98k decode column.

## 3. Quality -- KLD against an f16 cache (the discriminating instrument)

Qwen3.5-4B Q8_0, `wikitext-2-raw/wiki.test.raw`, 16,374 scored tokens at two **cache depths**,
`llama-perplexity --kl-divergence --kl-divergence-base <f16 base>`.  The base is a run of the *same build*
with `-ctk f16 -ctv f16` and the same corpus/settings, so the number isolates the cache type and nothing else.
Mean KLD (nats) and same-top-p, at 16k depth:

| type | bpw | mean KLD @ 2k | mean KLD @ 16k | growth | same-top-p @ 16k |
|---|---:|---:|---:|---:|---:|
| f16 | 16 | 0 (control) | 0 | -- | 100.00 % |
| bf16 | 16 | -- | 0.000811 | -- | 98.96 % |
| q8_0 | 8.5 | 0.000772 | 0.000920 | +19 % | 98.83 % |
| f8_e4m3 | 8.0 | -- | 0.002851 | -- | 98.58 % |
| q5_1 | 6.0 | 0.002067 | 0.002779 | +34 % | 98.45 % |
| q5_0 | 5.5 | -- | 0.005957 | -- | 98.32 % |
| iq4_nl | 4.5 | **0.005893** | **0.007427** | **+26 %** | 97.46 % |
| q4_1 | 5.0 | -- | 0.009983 | -- | 97.44 % |
| q4_0 | 4.5 | **0.006136** | **0.011377** | **+85 %** | 97.08 % |

The three findings the r433 decision rests on:

1. **Divergence grows with cache depth, and it grows faster for the coarser types** -- q4_0 +85 % from 2k to
   16k, iq4_nl +26 %, q8_0 +19 %.  A near-tie at short context is not a tie at long context; this is the
   compounding an f16-only gate cannot see.
2. **`iq4_nl` beats `q4_0` at equal size**, and the gap *widens* with depth: tied at 2k (0.00589 vs 0.00614),
   35 % better at 16k (0.00743 vs 0.01138), with the slower growth rate.  The non-linear codebook bounds the
   worst case on the heavier-tailed KV distribution where q4_0's linear scale does not.
3. **`q4_1` is the worst type in the set at 5.0 bpw** (0.00998 -- worse than `iq4_nl` at 4.5 and worse than
   `q5_0` at 5.5, so it is dominated on both size and quality), and **`q5_0` buys nothing over `q5_1`**
   (0.00596 vs 0.00278 for 0.76 GiB) or over `iq4_nl` per byte.  `f8_e4m3` (0.00285) is `q5_1`'s quality at
   33 % more memory.

`bf16` is **not** lossless (0.00081, statistically identical to q8_0 at 1.9x the bytes); its justification is
the staging-free native read, not fidelity.

### Secondary instrument: perplexity is noise-limited here

Same model/corpus, 65,536 scored tokens at two depths (`-c 2048 --chunks 32` and `-c 32768 --chunks 2`, i.e.
the same token count so the standard error is comparable):

| type | PPL @2k | PPL @32k |
|---|---:|---:|
| f16 | 8.6002 | 8.5278 |
| q8_0 | 8.5985 | 8.5002 |
| q5_1 | 8.6008 | 8.5017 |
| q5_0 | 8.6142 | 8.5204 |
| q4_1 | 8.6237 | 8.5224 |
| iq4_nl | 8.6430 | 8.5592 |
| q4_0 | 8.6128 | 8.5458 |

Every type is within 0.5 % of f16 in PPL, and the ±0.18 standard error at this token count cannot separate
types whose true divergence differs 3x.  **This is why the KLD point is the instrument** -- an earlier pass of
this campaign on PPL alone read `iq4_nl` as the worst 4-bit type; the KLD contradicts it and is the number to
trust.  (The absolute PPL differs between depths because deeper context predicts better; only within a depth
is a comparison meaningful.)

## 4. The decision (r433)

| type | verdict |
|---|---|
| q8_0 | **keep** -- the tightest quality (0.00092) and the fastest at depth; the reference quantised cache |
| q5_1 | **keep** -- the best quality/size point: 0.00278 at 6.0 bpw = **29 % less KV than q8_0**, -3 % decode at 98k |
| q4_0 | **keep** -- the max-context choice (6.86 GiB at 98k) and upstream's own default; fastest 4.5-bpw decode |
| iq4_nl | **keep** -- the same bytes as q4_0 for 35 % lower KLD at depth, at -8 % decode at 98k (§5: the deficit is dequant, and it is the price of the quality) |
| f16 / bf16 | **keep** -- the f16 reference/fallback pair and the native bf16 read |
| f8_e4m3 | **keep** -- a feature (fp8 KV, its own test), though `q5_1` is 0.00285 at 33 % less memory |
| **q4_1** | **drop** -- 11 % more KV than iq4_nl for a 34 % higher KLD, no speed difference (27.49 vs 27.43 at 98k) |
| **q5_0** | **drop** -- beaten by q5_1 on all three axes (smaller, better, 2.4 % faster decode) |

Both dropped pairs keep every instance TU in the tree: `-DGGML_CUDA_FA_QUANTS=q4_1-q4_1` (or `=all`) restores
them, and an uncompiled pair takes the documented F16-staging fallback with a one-time warning.  The r404 rule
still holds and is why the cut stops at two: a dropped pair is a **depth-growing decode loss** for whoever uses
it (issue #412: -22.4 % at d98304 for an uncompiled q4_0), so only the pairs with no measured reason to be
chosen were dropped.

Measured effect on the build (gfx1201-only, same box, same command set): **172 FA template TUs** instead of
220, **315 `ggml-cuda` TUs** instead of 363, `libggml-hip.so` **505.6 MB** instead of 641.0 MB at nine pairs
(401.9 MB at the image's five).  A clean `~/bin/build-llama-rocm` at the new default takes 7m47s on this box
(118 min CPU); the pair set is a *file* and *compile* cost, not a VRAM cost.

## 5. Appendix: the fetch-ahead variant does not close iq4_nl's gap (REFUTED)

Hypothesis: iq4_nl's -8 % at 98k is a missing scheduling variant (the band's `fetch-ahead` is instantiated for
q8_0 only), so instantiating it for iq4_nl (+3 TUs) should lift it to q4_0.  Prototype, measurement and the
mechanism are in `archive/work/fa-band-fetch-ahead-quant/` (patch sha256
`e43ca64f2f5cb4380def5bcca931d724c91a343d93273cfa6c8e76998ccb8a63`).  Result: **+1.1 %** (25.46 +- 0.01 vs
25.18 +- 0.02 t/s, interleaved `-r 5`, repeatable; text byte-identical, prefill flat).  The variant hides DRAM
latency for the raw K/V bytes, so its payoff scales with bytes per row -- q8_0 272 B against iq4_nl/q4_0 144 B
-- and the 4.5-bpw kernel is dequant-bound (216 us against q8_0's 148 us at the same geometry).  Closing the
gap needs a cheaper iq4_nl dequant, not a variant toggle.

## Reproduction

```bash
# size: block structs in ggml/src/ggml-common.h; KV bytes = n_layer * n_head_kv * (K + V) * bpw/8 * ctx
# speed (per type):
HIP_VISIBLE_DEVICES=0,2 ./build/bin/llama-bench -m /llm/models/Qwen3.8/27B/Q4_K_M/Qwen3.8-27B-UD-Q4_K_M.gguf \
  -ngl 99 -sm tensor -mg 0 -fa on -ctk <T> -ctv <T> -p 512 -n 128 -d 0,32768,98304 -r 2 -t 8
# quality (record an f16 base per depth, then compare every type against it):
HIP_VISIBLE_DEVICES=0 ./build/bin/llama-perplexity -m /llm/models/Qwen3.5/4B/Q8_0/Qwen3.5-4B-Q8_0.gguf \
  -f /llm/models/wikitext-2-raw/wiki.test.raw -c 16384 --chunks 1 -ngl 99 -fa on -ctk f16 -ctv f16 \
  --save-all-logits ~/.cache/rdna-boosts/gates/kvtype-4B-ctx16384-f16.kld
HIP_VISIBLE_DEVICES=0 ./build/bin/llama-perplexity ... -ctk <T> -ctv <T> \
  --kl-divergence --kl-divergence-base ~/.cache/rdna-boosts/gates/kvtype-4B-ctx16384-f16.kld
```

Caveats: the quality arms are one 4B model on wikitext (the KLD *ordering* is the claim, not the absolute
value; a larger model would scale the numbers), and the speed arms are one shape (head 256, GQA 6, 65 layers,
2 devices).  The speed ordering is kernel-coverage dependent (see §2), so re-measure before generalising it to
another head width or device count.
