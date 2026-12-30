# ggml-cuda: the Q8_1 arena is copied without waiting for its writers when it grows (some activations in that pass can be wrong, with no error)

Thanks for merging #683 to #685 so quickly, and for `test-logits-width-probe`. That probe is how we found this one.

**What happens.** `q8_1_cache_get()` starts its arena at 32 MiB. When a pass needs more, it allocates a bigger one and copies the old contents with `cudaMemcpy`. That copy isn't ordered with the launches on our non-blocking streams, so two things can go wrong:

1. the copy can run before a launch has finished writing its rows into the old arena;
2. a device-to-device `cudaMemcpy` can return before it is done, so the next launch can read the new arena too early.

Either way, some of the activations in that one pass can be wrong, and nothing reports it.

**The patch** waits for the device before and after the copy. One file, +4 lines. Growth is rare (the size at least doubles each time), so I don't expect a cost in normal use.

**How to see it on r692.** I made the start size settable in a debug build (`logs/debug-start-size.diff`) and ran the width probe. In the table, "stock" means r692 with only that change. 7900 XTX, ROCm 10.1, Muse-Glimmer-1.5-30B UD-Q4_K_XL, q8_0 KV, 256 tokens:

| start size | stock | wait before | wait after | both |
|---|---|---|---|---|
| 1 MiB | FAIL (widths 2, 8) | FAIL (width 8) | FAIL (widths 2, 8) | PASS |
| 4 MiB | FAIL (width 8) | PASS | FAIL (width 8) | PASS |

With both waits, all hashes equal those of stock at the normal 32 MiB.

**Worth knowing**
- At the normal 32 MiB, stock passes the probe. The arena does grow there too (33,452,544 of its 33,554,432 bytes were in use when the next entry no longer fit), but in my runs that growth did no visible damage. We hit the failure at the normal size with a patch of ours that uses more of the arena.
- Only the 7900 XTX with the HIP build was tested. The code is shared by all GPUs.

It applies to r692 (tree `527906a1f311` -> `3d4bf2daf875`) and to r694 (tree `00593a14e7c2` -> `35b556206c97`, not built there). Nothing urgent on our side, and I'm happy to run it on other models if that would help.
