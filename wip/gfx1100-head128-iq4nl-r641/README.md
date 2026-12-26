The follow-up to #646: the head size 128, GQA 16 kernel from briansp2020 also reads iq4_nl K/V. For Muse Glimmer 1.5 on a 7900 XTX, prefill gains 7 % up to 32K and 16 % from 64K to 120K, and a step of 4 tokens at 120K takes 18 % less time. The q8_0 output does not change.

I run Glimmer with an iq4_nl cache, because that is what makes very long contexts fit on 24 GB, and there the new kernel did not apply yet.

Two commits on stock r641 (release `v20-9c6a37dab-r641`, `rdna-boosts-all.patch` sha256 `d4eb4718`, tree `e442d7e0`; applied tree `00333d38`). They apply with `git am`.

| | commit | files, +/- | switch |
|---|---|---|---|
| 0001 | head size 128 attention on RDNA3_0 also for iq4_nl K/V | 1 (`fattn-prefill-rdna3.cu`), +104/-47 | the existing `GGML_CUDA_PP_ATTN_RDNA3=0` and `GGML_CUDA_DEC_ATTN_RDNA3=0` |
| 0002 | the r638 test cases for iq4_nl too, plus widths 1, 4 and 8 with a packed and a derived mask | 1 (`attention.cpp`), +19/-10 | |

The loader is now a small struct per cache type. An 8 byte load of iq4_nl holds 16 values that belong to two places of the row, and the codebook is looked up in registers with `v_perm_b32`, like in #619. The score math, the mask bias and the fixed 96-part split are unchanged. K and V must have the same type.

**Results.** 7900 XTX (gfx1100), Windows 11, ROCm 10.3.0a nightly, Glimmer 1.5 30B Q4_K, stock r641 against r641 with these two commits.

Long context, own test program, iq4_nl K/V, `-ub 512`, staging off (`GGML_CUDA_FA_STAGE_MAX_MB=1`), two runs per build in opposite order:

| depth | prefill, t/s | step of 4 tokens, ms | step of 1 token, ms |
|---|---|---|---|
| 0 to 32K | 990 / 983 -> 1052 / 1053 (**+7 %**) | 27.0 -> 25.3 (**-6 %**) | 22.2 -> 22.2 |
| 32K to 64K | 863 / 859 -> 954 / 953 (**+11 %**) | 29.2 -> 25.8 (**-11 %**) | 22.8 -> 22.8 |
| 64K to 120K | 729 / 728 -> 844 / 843 (**+16 %**) | 32.6 -> 26.7 (**-18 %**) | 23.7 -> 23.6 |

Step times are at the end of each range.

Default settings, `llama-bench -ngl 99 -fa 1 -b 2048 -ub 512 -ctk iq4_nl -ctv iq4_nl`:

| | stock | patched |
|---|---|---|
| pp32768 | 992 / 992 | 1056 / 1056 (**+7 %**) |
| pp65536, one run each | 918 | 1000 (**+9 %**) |
| tg128 at depth 32768 | 44.3 / 44.3 | 44.2 / 44.1 (flat) |
| peak VRAM of the pp65536 run | 15474 MiB | 15348 MiB |

**Correctness.**
- `test-backend-ops -o FLASH_ATTN_EXT`: 7994/7994, with the default staging and with staging off.
- q8_0: `test-logits-width-probe` (P=4096, ub 512) gives the same 16 logit hashes with the stock file and with the new one.
- Width probe with `KV=iq4_nl`: PASS at P=4096, and at P=16384 (run on r639 with the same file), flat and boundary, maxdiff 0.

**Accuracy.** Measured on r639 with the same `fattn-prefill-rdna3.cu`; the iq4_nl logit hashes of that build and of r641 with this PR are the same. This changes the order of the sums, like the q8_0 kernel did, so iq4_nl logits and recorded hashes change. To see which side is closer to the exact result I used stock at `-ub 8` as the reference, which computes attention with the generic kernel (32K context, 2 chunks, last 1024 tokens of each; f16 cache for the sliding window layers, from a small local change that is not in this PR):

| against stock at `-ub 8` | mean KLD, stock | mean KLD, patched | same top-1, stock | same top-1, patched |
|---|---|---|---|---|
| `-ub 512` | 0.00445 | **0.00328** | 97.6 % | 97.9 % |
| `-ub 1024` | 0.00487 | **0.00345** | 97.8 % | 98.3 % |

For your numeric register, switch off against switch on, with the same-kernel control:

| cache | switch, sizes | PPL off -> on | mean KLD | same top-1 | control: off, other `-ub` |
|---|---|---|---|---|---|
| iq4_nl | `PP_ATTN`, ctx 2048, ub 1024, 8 chunks | 2.0144 -> 2.0030 | 0.01332 | 95.82 % | ub 512: 0.01290, 95.86 % |
| iq4_nl | `DEC_ATTN`, ctx 512, ub 8, 8 chunks | 2.9357 -> 2.9143 | 0.01408 | 95.20 % | ub 4: 0.00000 |
| q8_0, for comparison | `PP_ATTN`, same | 2.0021 -> 2.0020 | 0.00074 | 99.01 % | ub 512: 0.00068, 99.04 % |
| q8_0, for comparison | `DEC_ATTN`, same | 2.8996 -> 2.9084 | 0.00070 | 99.02 % | ub 4: 0.00000 |

The iq4_nl numbers are about 20 times the q8_0 ones, and so is the control of the old kernel, so this comes from the cache type and not from the loader. The ub 4 control says little, since widths 4 and 8 give the same bits there.

**Not done.**
- The greedy text part of gate 84 (plain == draft) was not run for iq4_nl, only the width probe.
- Linux was not run. RDNA3.5 and RDNA4 were not built; the file is guarded for RDNA3_0 as before.
- Other cache types were not tried, except f16, which gained nothing at the window size.

Thanks to briansp2020 for the kernel and to you for the quick integration.

🤖 Generated with [Claude Code](https://claude.com/claude-code)
