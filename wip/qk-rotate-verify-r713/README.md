Thank you for the QK rotate reorder; this only lets it apply in one more place. There is also a one-line fix for a crash in the CONCAT op test. Both are small, so please feel free to take either one alone.

**1. The reorder for gated attention, up to 8 tokens.** The reorder lets the Q chain, V's rotation and the K chain run as one launch. It looks for a RESHAPE after the Q projection and defers V's rotation only in 1-token graphs. The qwen4exp models read Q through a strided VIEW of the merged Q + gate projection, and with MTP their attention runs on 2 to 8 tokens, so there they stay three launches. The patch accepts both. Prefill keeps its order. `GGML_CUDA_QK_ROTATE_VERIFY=0` turns it off.

Qwen4-35B-A3B Q4_K_M with MTP n-max 3, 2x R9700 (gfx1201), Linux, ROCm 10.2, legacy pool, `-sm tensor`, q8_0 KV, greedy, two runs each in the order stock, patch, patch, stock:

| decode, t/s | stock r713 | patch |
|---|---|---|
| 4K prompt, 1,024 tokens | 248.7 / 248.2 | 250.0 / 250.3 |
| 100K prompt, 512 tokens | 156.5 / 155.9 | 157.2 / 156.9 |

So about 0.5-0.7 %, with the same text. NemoChonk Nano does not have this pattern: same speed, same text.

**2. The tiled transposed concat with more than 65,535 slices.** That path launches one grid layer per slice (`ne[2]`), and past 65,535 the launch is refused, so `test-backend-ops -o CONCAT` aborts on r713 with "invalid configuration argument" after 215 cases. The patch sends those shapes to the general path, and all 254 cases pass. I don't know of a model with such a shape, so I only expect it to matter for the op test.

**Checks**
- Full `test-backend-ops` on one R9700: 30,001 of 30,004 with the patch. Stock gives the same count with `GGML_CUDA_CONCAT_VERIFY=0`, which avoids the crash, and the same 3 cases fail there: two `MUL_MAT_PREC_SRC1_BF16` shapes and one `POOL_2D` with a masked view.
- No GPU faults in the server runs.

**Worth knowing**
- The speed runs were done with the first commit only; the second adds one bounds check.
- Not run on RDNA3, on NVIDIA, or with the VMM pool.

Two commits on r713, tree `9a1316a342a0` -> `cb460d1dcdb8` -> `b4a3820cb777`. They also apply to r714 without changes (tree `d8d48964f843` -> `051849e9633e`); I have not built or run them there. Scripts and logs are in `logs/`. Nothing urgent on our side.
