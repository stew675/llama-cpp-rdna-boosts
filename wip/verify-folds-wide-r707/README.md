Thank you for taking #699 the same morning, and for adding the `test-kv-cache` coverage to it. This one is a small follow-up to the verify folds from #607 and #608.

**What happens.** With MTP drafting, one chat verifies up to 4 tokens per pass, and several folds were written for 2 to 4 tokens. When two chats write at the same time, one pass verifies up to 8, so those folds decline and the separate launches come back. The same happens for one chat with more than 3 drafts.

**The change.** On RDNA4 these folds now go up to 8 tokens:
- the Q8_0 row concat with its GDN gate / beta epilogue and the concat elision
- the NemoChonk GDN tail
- the router + top-k launch

The kernels already take the token as a column or block index, so this only widens guards and launch switches. One commit, 5 files in `ggml-cuda`, +41/-17. `GGML_CUDA_VERIFY_FOLDS_WIDE=0` goes back to 4 tokens. RDNA3 keeps its current limits.

**Results.** 2x R9700 (gfx1201), Linux, ROCm 10.2, legacy pool (`GGML_HIP_NO_VMM=ON`), `-sm tensor`, NemoChonk Nano UD-Q4_K_XL with its MTP drafter, q8_0 KV, `-kvu`, 600 greedy tokens per chat, in ms per step (tokens/s in brackets). Stock is r707. The first two rows are means of two runs in the order stock, patch, patch, stock; the others are one run each.

| | stock r707 | patch |
|---|---|---|
| one chat, 52K, n-max 3 | 18.76 (119.6) | 18.78 (119.5) |
| two chats, 52K + 71K, n-max 3 | 28.99 / 27.85 (79.5 / 77.7) | 27.69 / 26.63 (83.2 / 81.2) |
| two chats, 121K + 125K, n-max 3 | 31.68 / 32.43 (69.3 / 73.6) | 30.60 / 31.25 (71.7 / 76.4) |
| one chat, 52K, n-max 5 | 22.28 (105.8) | 21.05 (112.0) |
| two chats, 52K + 71K, n-max 5 | 37.09 / 36.96 (65.6 / 70.2) | 36.98 / 36.95 (65.8 / 70.2) |

**Checks**
- Same greedy text as stock in every row.
- `test-backend-ops` on the patched build: MUL_MAT 4132/4132, TOPK_MOE 726/726. With the switch off, the two-chat times are back at stock (28.93 / 27.78 ms).
- No GPU faults in any run.

**Worth knowing**
- Two chats at n-max 5 can verify up to 12 tokens, which is past the new limit, so nothing changes there. n-max 3 is the faster setting for this model either way.
- The router + top-k part also applies to 512-expert BF16 routers. On our own build, Qwen3.8-Flash-Next gave the same text with it on and off; I have not run that model on stock r707 with this patch.
- Not tested with the VMM pool. RDNA3 is excluded by the gate, so I did not run it there.

The commit is on r707, tree `1174918da9fd` -> `da6bae2bdb41`, and that is what I measured. It also applies to r710 without changes (tree `123261af4216` -> `a1bccaea22e2`); I have not built or run it there. The scripts and logs are in `logs/`. Nothing urgent on our side, and I'm happy to run other models or settings if that would help.
