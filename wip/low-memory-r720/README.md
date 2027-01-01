Thanks for merging the slide credits (#697) so quickly; they fixed the crash we saw most. This is the rest of that work. When something else on the card (a desktop, another program) takes the last free memory while `llama-server` runs, it aborts today. These commits get through some of those cases, and with `HSA_NO_SCRATCH_RECLAIM=1` through all the ones I tested.

**The change** (two commits, no new switch)

1. *Attention scratch and graph instantiation.*
   - The packed QSA prefill kernel (`fattn-qsa3.cu`) needs scratch for the whole K/V prefix. When that does not fit, the existing kernel without scratch runs instead, and the packed one is tried again after 1024 launches.
   - When instantiating a captured graph runs out of memory, the context drops its other captured graphs and the cached pool blocks this capture did not use, and tries once more.
2. *Legacy pool.* A pool that is still out of memory after flushing its own cache now also releases what the other pools on the device keep cached, and tries once more. With a drafter, the draft context can hold a lot of cache after a long prefill while the target context aborts. Only pools of contexts that last computed on the same thread are touched, so contexts computing on other threads are left alone.

**Results.** 7900 XTX, Linux, ROCm 10.1, legacy pool, Qwen4-35B-A3B UD-IQ4_XS, `-c 262144 --kv-window 196608 -np 2 --kv-unified`, q8_0 KV, MTP drafter. A small helper program takes the free memory after the first request, then the server gets one 146K chat plus two 14K chats ("mixed"), or one chat that keeps growing ("growing"). Each cell is one run unless a count is given.

| | mixed, 0 MiB free | mixed, 30 MiB free | growing, 0 MiB free |
|---|---|---|---|
| stock | abort | abort | abort |
| commit 2 only | abort | abort | abort, but later |
| both commits | abort at the last request | pass (4 of 4) | abort at the last request |
| both + `HSA_NO_SCRATCH_RECLAIM=1` | pass (7 of 7) | pass (5 of 5) | pass (7 of 7) |
| stock + `HSA_NO_SCRATCH_RECLAIM=1` | not run | abort | pass (1 of 1) |

**What is left.** The aborts in the "both commits" row come from the ROCm runtime. When memory runs out, it takes back the queues' own scratch (stack) memory, about 300 MiB here, and cannot get it again for the next kernel that needs a stack, here `flash_attn_ext_f16`; it reports `HSA_STATUS_ERROR_OUT_OF_RESOURCES`. With `HSA_NO_SCRATCH_RECLAIM=1` it keeps that memory. On stock, this alone passed the growing chat (one run), but not the mixed one at 30 MiB. I did not put this in the code. It may be worth a line in the docs for cards that run close to full; I saw no cost in speed or peak memory in one run without the helper program.

**Checks**
- With memory to spare, greedy replies are the same text as stock, at the same speed.
- `test-backend-ops`: `FLASH_ATTN_QSA` 59 / 59 and `FLASH_ATTN_EXT` 8165 / 8165.
- `test-thread-safety` (4 contexts on 4 threads): pass (2 of 2).

**Worth knowing**
- The fallback kernel is slower and not bit-identical to the packed one, so greedy replies can differ when it is used. It prints a warning when it starts falling back, and again if that happens after the packed kernel has fit in between.
- If another thread is capturing a graph at that moment, nothing is released and the original error is reported, as today.
- Only gfx1100 with one GPU was tested. Commit 2, and the release of cached pool blocks in commit 1, cover only the legacy pool (`GGML_HIP_NO_VMM=ON`).

The commits are on r720, tree `ee521a90307f` -> `9d15f81d1ec6`. The "both" cases that pass, and the checks above, were repeated on r719 (the same two commits; r720 changes only `server-context.cpp`). The stock and "commit 2 only" rows were measured on r711. The "both" rows combine runs on r711, r713, r714 and r719, with the last review changes to commit 2 made before the r714 runs; the abort at the last request was not repeated after r711. Nothing urgent on our side, and I'm happy to split this, rebase it or test other shapes if that would help.
