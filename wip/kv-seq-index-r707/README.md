Thanks for shipping #696 and #697 so quickly, and for the VMM pool work you added on top of #697. This one is a small CPU-side change that makes drafting cheaper in long chats.

**What happens.** With a draft model, every step removes the rejected tokens from the KV cache and fills the attention mask. `seq_rm_scan` reads every used cell to find the few it removes, and the first mask row of each sequence reads every cell too. Both costs grow with the context in use, and the GPUs wait for them.

**The change.** The cells already keep a position index and a bitmap per sequence.
- `seq_rm_scan` walks the index over `[p0, p1)` and stops below the parked region as before. This is the bounded form that the comment in `llama-kv-park.cpp` suggests.
- The first mask row comes from the bitmap, plus the few cells near the batch positions. SWA, M-RoPE, ALiBi and row-gathered masks keep the existing loop.

One commit, 3 files, +50/-29, no kernel changes. `LLAMA_KV_MASK_BITS=0` brings back the old mask loop; the removal has no switch.

**Results.** 2x R9700 (gfx1201), Linux, ROCm 10.2, legacy pool (`GGML_HIP_NO_VMM=ON`), `-sm tensor`, NemoChonk Nano UD-Q4_K_XL with its MTP drafter (`--spec-draft-n-max 3`), q8_0 KV, `-kvu`, 600 greedy tokens per chat. Stock is r707. Order stock, patch, patch, stock; the numbers are means of two runs, in ms per step (tokens/s in brackets).

| | stock r707 | patch |
|---|---|---|
| one chat, 52K | 18.76 (119.6) | 18.41 (121.9) |
| two chats, 52K + 71K | 29.00 / 27.85 (79.5 / 77.7) | 27.23 / 26.15 (84.6 / 82.7) |
| one chat, 121K | 20.83 (105.8) | 19.30 (114.2) |
| two chats, 121K + 125K | 31.69 / 32.44 (69.3 / 73.6) | 28.41 / 28.85 (77.4 / 81.3) |

**Checks**
- One chat: same greedy text as stock in every run. Two chats at 52K + 71K: same text too.
- A check build ran the old scan and the old mask loop next to the new ones and aborted on any difference: 5000 removals and 4000 mask rows at 121K + 125K, none found. Idle-slot parking was on, and some of the removals ran with a chat parked.
- No GPU faults in any run.

**Worth knowing**
- Two chats at 121K + 125K do not always give the same text from run to run, on stock as well: it depends on when the second request arrives. `logs/timing.txt` has 11 arrival delays on both builds. Without a drafter all 11 pairs match between stock and patch; with one, both builds vary, even at the same delay.
- The gain depends on the model. Glimmer 1.5 with its DFlash drafter on one R9700 did not change beyond run-to-run variation (47.9 -> 47.8 ms per step at 51K). Nano without a drafter gained about 1 % with one chat at 121K, one run each.
- Not tested on RDNA3 or with the VMM pool.

The commit is on r707, tree `1174918da9fd` -> `5630b346d6e7`. The scripts and logs are in `logs/`. Nothing urgent on our side, and I'm happy to run other models or context sizes if that would help.
