Thank you for r461, and for making the grouped MTP h norm the default in it (#454). The two tables you posted there were more thorough than anything we had.

This is a follow-up on the Q8_0 hc mixer that you took from #344 in r339 (the down-dots done counters and the per-row up gate). It adds launch pipelining for Qwen4-35B-A3B's hc mixer shapes on RDNA3_0 (gfx1100 class) only. It is bit-identical, has a `=0` switch, and applies on stock r461 (release v18-8e821c729-r461, `rdna-boosts-all.patch` on `8e821c729`, tree `8a8e6e9d`; applied tree `cedcc988`, patch md5 `8b9f5fa0`). Nothing is urgent on our side; we already run it in our own build.

**0001** (1 file, +254/-23): hc mixer pipelining on RDNA3_0 at the qwen4exp shapes (n_embd 2048, hc 4, low rank 256).
- The combine launch (`hc_mix_combine_rms_gamma_q8`) issues all its input loads at kernel entry (a loads-first instantiation, KN = 2). Extra blocks of the same launch prefetch `w_down` into L2 while DRAM would otherwise sit idle.
- The down dots run a compile-time K loop (BPR = 256), and their leading blocks prefetch `w_up` into L2.
- `v = silu(lo / hc)` and its Q8_1 are computed at the start of the up + collapse launch (`rows8`, QV) instead of by the down launch's finisher blocks. The down launch therefore ends without its counter / reload tail.
- Every value keeps its arithmetic and its order. The gate is `GGML_CUDA_CC_IS_RDNA3_0` plus the shape checks. RDNA4, CDNA, NVIDIA and the Flash-Next shapes (n_embd 2560, low rank 320) compile to the previous code: the default instantiations are unchanged.
- `GGML_CUDA_HC_MIX_RDNA3=0` turns it off.
- The three lines that read `lo` use `GGML_CUDA_NT_LOAD` (from r460).

Why RDNA3_0 only: we also tried it on 2 x R9700 (gfx1201, `-sm tensor`, our r459-based build) with the gate widened to RDNA4 (`logs/r9700-gate-widened.log`). Every gated sub-path fired, the texts were identical on all four `prompts/` axes, and it was about 1 % slower: 229.4 vs 232.1 t/s over the four axes at `-n 3000` MTP-3, single runs. Acceptance on the code axis also moved by a few drafts (widened gate 2161/2514, off 2163/2508), which we did not chase because the gate stays on RDNA3_0. On the Flash-Next shapes none of them fires.

The candidate was found with AMD's Hyperloom KernelForge (an agent loop with an exact-output check), then reviewed and A/B'd by us. We kept only the rounds that held up in the server A/B.

**Exactness.** RX 7900 XTX (gfx1100), stock r461 vs r461 + 0001, and the same build with `GGML_CUDA_HC_MIX_RDNA3=0` (`logs/gfx1100-r461.log`). Everything below is byte-identical in all three arms, with 0 GPU faults:
- `test-logits-width-probe` (2048-token prompt, ubatch 512, widths 1..8) on Qwen4-35B-A3B UD-Q4_K_XL and Q4_K_M: the same 32 hash lines in all three arms (`logs/gfx1100-r461-probe.txt`, md5 `38bd346b55eb`).
- `llama-server` greedy, 1024 tokens, two prompts each:

  | model | sky | hash table |
  |---|---|---|
  | Qwen4-35B-A3B UD-Q4_K_XL + Unsloth 12-07 MTP head, MTP-3 | `02926a03cd4f` (acceptance 688/1004) | `edd3c2cd0b86` (444/726) |
  | same, MTP-2 | `02926a03cd4f` (623/800) | `edd3c2cd0b86` (402/568) |
  | Qwen4-35B-A3B Q4_K_M, plain decode (256 tokens) | `ca95ad2ccbbf` | `e5450ca6ade9` |
  | Qwen3.6-35B-A3B Q4_K_M, plain decode (256 tokens) | `842e94ad16c7` | `3865b0ba1612` |

- A 2,761-token depth prompt with MTP-3 gives the same text in all three arms: `722b0a7ca2ea`.

**Results.** RX 7900 XTX, Qwen4-35B-A3B UD-Q4_K_XL `llama-server` MTP-3. Loads alternate stock, patched, off, patched, stock, patched, off, stock; each load gives 2 warm-up + 6 replies of 256 tokens per prompt; CPU clock fixed. Per-load medians, t/s:

| | stock r461 | + 0001 | + 0001, `GGML_CUDA_HC_MIX_RDNA3=0` |
|---|---|---|---|
| sky | 160.4 / 158.7 / 154.7 = 157.9 | 160.0 / 158.5 / 162.8 = 160.4 (**+1.6 %**) | 156.2 / 159.5 = 157.8 |
| hash table | 146.9 / 148.4 / 150.5 = 148.6 | 155.0 / 149.5 / 151.1 = 151.8 (**+2.2 %**) | 151.1 / 148.6 = 149.8 |

On our own build (r441 with our other patches) the same change read +3.2 % / +1.8 %; those runs were not on stock and are only mentioned for context.

Only the UD-Q4_K_XL file (Q8_0 hc mixer weights) takes this path. The ggml-org Q4_K_M never reaches the Q8_0 mixer, so it is only an identity check here; its `llama-bench` tg128 is flat (stock 121.7 / 125.3, patched 125.0 / 126.3, off 123.8 / 125.8 t/s, alternating, `logs/gfx1100-r461-q4km-tg.txt`). The single plain-decode t/s figures in the exactness section of `logs/gfx1100-r461.log` each come from one unalternated run and are not comparisons.

Happy to rerun any of this on a later release, or on another shape if you have a model in mind.
