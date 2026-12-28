Thanks for taking the FP4 register-table dequant in #379. With it in place, dense NVFP4 prefill is faster on MMB than on MMQ on RDNA4 as well, so this patch turns that on.

**The patch** adds NVFP4 to the two RDNA4 MMB type masks. `GGML_CUDA_MMB_NVFP4=0` keeps NVFP4 on MMQ. NVFP4 experts (`MUL_MAT_ID`) stay on MMQ as before, and other architectures are unchanged.

**Measured on stock r665 vs r665 + this patch:** Qwen3.8-27B-NVFP4-QAD, one R9700, `llama-bench -fa 1 -r 3`, t/s:

| ubatch | test | r665 | + patch | |
|---|---|---|---|---|
| 512 | pp512 | 1163.7 | 1246.6 | +7.1 % |
| 512 | pp2048 | 1200.0 | 1248.8 | +4.1 % |
| 2048 | pp512 | 1185.4 | 1244.8 | +5.0 % |
| 2048 | pp2048 | 1221.7 | 1350.6 | +10.5 % |
| 512 | tg64 | 29.74 | 29.78 | same |
| 2048 | tg64 | 29.74 | 29.78 | same |

**Purity: not bit-identical.** MMB uses BF16 activations where MMQ uses q8_1. Measured on r662, switch on vs off:

| KLD | PPL ratio | same top token |
|---|---|---|
| 0.00044 ± 0.00009 | 0.9989 ± 0.0006 | 99.30 ± 0.11 % |

(6 chunks of 2,048 tokens, wikitext-2.)

**Checks:** `MUL_MAT` 3796/3796 on gfx1201.

**Worth knowing:** this was measured on one model only.

Diff: 1 file, +12 / -2. Logs are in `logs/`. Nothing urgent on our side.
