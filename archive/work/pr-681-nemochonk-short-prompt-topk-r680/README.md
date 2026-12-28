Thanks for merging #679 so quickly, and for the RESOLUTION notes. Your -ub 2048 finding sent us back to the prefill path, and we came across this on the way.

This is one small patch on r680, in `src/llama-graph.cpp`. It is a correctness fix for Nano prefill and does not change the speed.

**What we saw:** in prefill the graph gives `FLASH_ATTN_EXT` the top-k list and leaves out the dense top-k mask. On HIP, only the RDNA4 sparse kernel reads that list, and it starts at 4096 cells. Any other kernel ignores the list and attends to every visible cell instead of the 2048 picked ones, without an error. This happens in two cases:
- on RDNA4, prefill batches at 2304 to 3840 cells. Every longer prompt passes through that range once.
- on other AMD GPUs, at every depth above 2048 cells. This is from reading the code; we did not run it.

**What the patch does:** it hands over the list only where the sparse kernel will run (RDNA4 on every device of the layer, head size 256, at least 4096 cells and twice the list). Everything else gets your dense top-k mask.

**Stock r680 vs patched**, Nano UD-Q4_K_XL, 2x R9700, `-sm tensor`, Q8_0 KV, `-ub 1024`. The reference is stock r680 with `LLAMA_NEMOCHONK_SPARSE_ATTN=0`, on 5 chunks of 3584 tokens:

| | mean KLD | max KLD | same top token |
|---|---|---|---|
| r680 | 0.001356 ± 0.000033 | 0.062412 | 98.39 ± 0.13 % |
| patched | 0.000000 ± 0.000000 | 0.000059 | 99.98 ± 0.02 % |

The effect is small, about the size of the rounding difference between two ubatch sizes, so it is easy to miss.

Prefill speed is unchanged (r680 vs patched, one run each): 4162 vs 4120 t/s at 31K, 3036 vs 3037 at 130K, 2238 vs 2250 at 253K.

**Worth knowing**
- On NVIDIA, deep prefill also gets the dense mask now. The output is correct, but it may be slower where a CUDA sparse kernel could have read the list. We have no NVIDIA card to test on, and I'm happy to narrow the condition if you prefer.
- Only run on gfx1201.

Diff: 1 file, +19 / -1. It applies to r680 (tree `8feb78a5`) and gives tree `7fe1e0df`. It also applies cleanly to r681, whose only source change is in `mm.cu`; the measurements are on r680. Logs are in `logs/`. Nothing urgent on our side.
