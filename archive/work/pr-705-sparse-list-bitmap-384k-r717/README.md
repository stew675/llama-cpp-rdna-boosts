Thank you for taking #700 so quickly. This one is small: two files, and it only matters above 256K tokens of context.

**What happens.** The sparse attention lists come from a bitmap in shared memory up to 262,144 cells. Above that they come from a byte plane in VRAM, which is slower and takes several hundred MiB. NemoChonk Nano and others have longer contexts than that, and at 384K the byte plane leaves a 32 GB card nearly full.

**The change.** On HIP the bitmap is now used up to 393,216 cells. It takes 10 bytes per 64 cells, so 60 KiB there, and AMD GPUs have 64 KiB. CUDA keeps 262,144, because 60 KiB would not fit in NVIDIA's 48 KiB. The kernels are unchanged.

**Results.** 2x R9700 (gfx1201), Linux, ROCm 10.2, legacy pool (`GGML_HIP_NO_VMM=ON`), `-sm tensor`, NemoChonk Nano UD-Q4_K_XL with its MTP drafter, `-c 393216 -ub 2048 -b 4096`, q8_0 KV, one run each:

| | stock r713 | patch |
|---|---|---|
| prefill, 253K prompt | 4,945 t/s | 4,951 t/s |
| prefill, 378K prompt | 4,034 t/s | 4,437 t/s |
| decode after 378K | 133.9 t/s | 134.1 t/s |
| peak VRAM per GPU (of 32,624 MiB) | 32,570 MiB | 31,854 MiB |

**Checks**
- 100K greedy text: same hash as stock. At 253K and 378K the greedy replies have the same length as stock, and all three codes hidden in the prompt were found.
- `test-backend-ops` FLASH_ATTN_QSA: 59/59 on both builds.
- No GPU faults.

**Worth knowing**
- 393,216 is close to the ceiling: with the kernel's static arrays, use is about 61 of 64 KiB. Longer contexts still take the byte plane.
- Not run on RDNA3 or on NVIDIA, and not with the VMM pool. The CUDA limit is the old value, so nothing should change there.

The commit is on r713, tree `9a1316a342a0` -> `d01b59096ace`, and that is what I measured. It also applies to r714 without changes (tree `d8d48964f843` -> `0709951b9cb6`); I have not built or run it there. Scripts and logs are in `logs/`. Nothing urgent on our side.
