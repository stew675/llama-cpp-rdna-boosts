Thank you for taking the hc mixer pipelining into r475 as a default (#462).

This came out of randomclicks' 7900 XTX report in discussion #490. Their `llama-bench` tg128 (131 t/s, with the IQ4_XS file they used before switching to Unsloth's) was well above ours, so we looked at decode on our own 7900 XTX. With the Unsloth UD-IQ4_XS file, `llama-bench` tg128 was about 95 t/s, against about 117 t/s for UD-Q4_K_XL, even though the IQ4_XS experts are smaller. The cause turned out not to be the expert kernels (IQ4_XS and Q4_K experts take the same time per call). UD-IQ4_XS stores `hc_attn_up` / `hc_ffn_up` as Q6_K (256 x 8192) beside a Q8_0 `hc_*_down_inject`, so `build_hc_mix` takes the unfused chain for every mixer. On gfx1100 that chain's Q6_K GEMV took 20.7 us per launch, about 22 % of decode GPU time.

Two commits on stock r512 (release v19-8e821c729-r512, `rdna-boosts-all.patch` sha256 `8e9dfc86` on `8e821c729`, tree `bc285e2d`; applied tree `de2b983c`). They are independent, and 0001 can be taken on its own. Nothing is urgent on our side.

**0001** (3 files, +19/-3): RDNA3_0 dense Q6_K with K <= 512 takes the 1-warp mmvq block. Bit-identical.
- At K = 256 the 8-warp ksplit block has only lanes 0..15 of warp 0 working (vdr 2, one super-block per row). The 1-warp `small_m` variant, already instantiated for Q6_K, computes every row with the same lanes, items and reduction; the other warps only added +0.0.
- Applied at the dense dispatch next to `mmvq_rdna3_0_small_m_weight`. `GGML_CUDA_MMVQ_RDNA3_Q6K_SHORT_K=0` turns it off.
- That launch goes from 20.7 to 3.9 us.

**0002** (4 files, +74/-31): the fused hc mixer takes a Q6_K up weight at low rank 256.
- `hc_mix_up_collapse_q8_rows8` gets a Q6K template arm. Its dot section calls `vec_dot_q6_K_q8_1_vdr2` for items 4g + p of each (row, p) thread and reduces them in the 1-warp mmvq order. The QV prologue, collapse, Q8_1 epilogue, down dots and combine are the Q8_0 path's, unchanged. A Q6_K up always takes this kernel; the Q8_0 A/B knobs (PREQ, UP_PRELOAD, UP_FUSE, UP_ROWS) do not apply to it.
- Gates widened: `build_hc_mix` (`fused_ok`), the `ggml_hc_mix` constructor, `supports_op` for `GGML_OP_HC_MIX`, and `ggml_cuda_hc_combine_mix_fusable`. The graph gate also requires both hc weights in a non-host buffer, because the CPU op still asserts matching up/down types.
- `LLAMA_HC_MIX_Q6K=0` keeps the chain. The census line now prints the up type.
- Not arch-gated. Measured on gfx1100 (below) and on 2 x R9700 (gfx1201, last section); NVIDIA would compile the same code, but we have not built or run it.

**Output.** 0001 changes nothing. 0002 changes the UD-IQ4_XS text, because the fused mixer is its own arithmetic rather than the chain's. That is already true of the Q8_0 mixer: on UD-Q4_K_XL, stock r512 with `LLAMA_FUSED_HC_MIX=0` gives different text from the default. So the bar we used is that every token count 1..8 computes the same values, and that the divergence from the chain is no larger than the Q8_0 mixer's own (`logs/gfx1100-r512-kld.txt`; wikitext-2 test, `-c 512 -b 512 -ub 8` so every ubatch takes the fused band, 64 chunks):

| | mean KLD vs reference | same top p | PPL |
|---|---|---|---|
| UD-IQ4_XS, r512 + 0001 + 0002 vs stock | 0.0236 +- 0.0006 | 93.84 % | 7.1888 (stock 7.2054) |
| UD-IQ4_XS, r512 + 0001 only vs stock | 0.000000 | 100.00 % | 7.2054 |
| UD-Q4_K_XL, stock Q8_0 mixer vs its chain (for scale) | 0.0226 +- 0.0005 | 93.91 % | 7.1531 (chain 7.1770) |

**Exactness and consistency.** RX 7900 XTX (gfx1100), four arms (`logs/gfx1100-r512.log`): stock r512; r512 + 0001 + 0002; the same build with `LLAMA_HC_MIX_Q6K=0` (0001 only); and with both switches at 0. 0 GPU faults in every run.
- `test-logits-width-probe` (2048-token prompt, ubatch 512, widths 1..8) on UD-IQ4_XS, UD-Q4_K_XL and ggml-org Q4_K_M: `maxdiff_vs_W8=0` on every line of every arm (`logs/gfx1100-r512-probe.txt`). UD-Q4_K_XL and Q4_K_M hash the same in all four arms; UD-IQ4_XS hashes the same in stock, 0001-only and both-off.
- `llama-server` greedy, 256 tokens, two prompts:

  | | sky | hash table |
  |---|---|---|
  | UD-IQ4_XS, stock / 0001 only / both off, plain and MTP-3 | `a9f569579eea` | `34fd64113a0d` |
  | UD-IQ4_XS, 0001 + 0002, plain and MTP-3 | `8869891f525d` | `138995f7509b` |
  | UD-Q4_K_XL, all arms | `43255134aa70` | `06a43e72f075` |
  | Q4_K_M, all arms | `1fd5ae17f262` | `1eb7211a5b98` |

  MTP-3 gives the plain text in every arm, with the same acceptance as the arm's other runs. The 0002 texts are ordinary answers (the sky one opens "The sky appears blue due to Rayleigh scattering").
- A 2,761-token depth prompt with MTP-3 gives `68ce7820cb4d` in stock, 0001-only and both-off, and `0c84077d8265` with 0002.

**Results.** RX 7900 XTX, Unsloth Qwen4-35B-A3B UD-IQ4_XS (with its MTP head), `llama-server` `-c 4096 -np 1`. Loads alternate stock, 0001+0002, 0001-only, 0001+0002, stock, 0001+0002, 0001-only, stock; per load 2 warm-up + 4 replies of 256 tokens per prompt for MTP-3, and 1 + 3 for plain decode; CPU clock fixed. Per-load medians, t/s; the percentages compare the medians of all replies per arm (stock 146.2 / 141.3 / 103.1):

| | stock r512 | + 0001 | + 0001 + 0002 |
|---|---|---|---|
| MTP-3, sky | 148.4 / 144.1 / 147.4 | 158.2 / 155.3 | 184.4 / 179.3 / 181.9 (**+24 %**) |
| MTP-3, hash table | 139.4 / 142.8 / 138.4 | 150.8 / 147.2 | 169.6 / 164.8 / 170.6 (**+20 %**) |
| plain decode | 103.6 / 101.8 / 103.1 | 114.4 / 112.5 | 142.2 / 147.2 / 143.1 (**+39 %**) |

`llama-bench -fa 1 -ctk q8_0 -ctv q8_0`, alternating stock, 0001+0002, 0001+0002, stock: tg128 94.0 / 129.9 / 130.1 / 94.5. pp512 does not separate the arms (1586 / 1854 / 1980 / 2016 in that order: it rises with run order, not with arm). UD-IQ4_XS now decodes faster than UD-Q4_K_XL on this card. UD-Q4_K_XL (Q8_0 hc weights) and the ggml-org Q4_K_M (BF16 hc weights) do not reach either change; they are identity checks here.

**RDNA4.** 0002 on 2 x R9700 (gfx1201), `-sm tensor` (the model does not fit one card), one run per arm. Note the base: this is r507 with our own series on top plus 0001, not stock r512, so treat it as a second data point rather than a like-for-like repeat of the tables above. Decode t/s, without -> with 0002:

| | without 0002 | with 0002 |
|---|---|---|
| plain, short prompt | 103.2 | 135.7 (+31.5 %) |
| plain, ~22K prompt | 96.0 | 123.5 (+28.6 %) |
| MTP-3, short prompt | 141.2 | 167.6 (+18.7 %) |
| MTP-3, ~22K prompt | 136.1 | 161.7 (+18.8 %) |
| `llama-bench` tg128 | 103.42 | 135.25 (+30.8 %) |

With `LLAMA_HC_MIX_Q6K=0` all four greedy texts hash the same as without 0002, and tg128 is 103.2. The 0002 short text is again an ordinary Rayleigh-scattering answer. The other models we checked on that build (one with Q8_0 hc weights, and Qwen4 Q4_K_M) hash the same with and without both commits; 0001 is RDNA3_0-only and changes nothing there. 0 GPU faults.

Not done: NVIDIA runs of 0002, and a KLD run on RDNA4. Happy to rerun any of this on a later release.
