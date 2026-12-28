Thanks for integrating #682 so quickly, and for reproducing its prefill numbers on the released r683 and r684 builds. This one is a small host-side change we found while looking at what a DFlash step costs when several slots write at the same time.

**The change.** With one KV stream per slot (`-np N --no-kv-unified`), `llama_kv_cache_iswa::init_batch` splits a non-causal batch by sequence. The server already puts the draft blocks of all slots into one batch, but the DFlash drafter still runs once per slot. With a unified cache the same batch already goes through in one pass.

The patch uses the equal split when all sequences in the batch have the same number of tokens and the batch fits in one ubatch, so the draft blocks can share one drafter pass. All other batches are split as before. The per-sequence split comes from upstream, not from your blocks.

One commit, 3 files, +21/-1, no kernel changes. It applies to r684 (tree `f4c5770791f2`) and gives tree `97a6a1185eed`.

**Time per writing pass.** 7900 XTX, Linux, ROCm 10.1, Muse-Glimmer-1.5-30B UD-Q4_K_XL with the DFlash-2 drafter (Q4_K_M), q8_0 KV, 64K context per slot. All slots answer questions about llama.cpp source files (up to the first 36,000 characters of each):

| | stock r684 | patch | |
|---|---|---|---|
| 2 slots, n-max 7, sampled, seed 1500 | 41.6 ms | 38.7 ms | -7.0 % |
| 2 slots, n-max 7, sampled, seed 1900 | 42.0 ms | 38.8 / 38.9 ms | -7.5 % |
| 2 slots, n-max 7, greedy | 46.8 ms | 44.2 ms | -5.6 % |
| 2 slots, n-max 15, greedy | 59.1 ms | 58.2 ms | -1.5 % |
| 4 slots, n-max 7, sampled | 78.9 ms | 73.7 ms | -6.6 % |
| 4 slots, n-max 7, greedy | 100.5 ms | 94.6 ms | -5.9 % |
| 1 slot, n-max 7, greedy | 34.6 ms | 34.7 ms | same text |

Each number is one run, except the patched seed 1900, which ran twice. A writing pass is one draft-and-verify step, so its time is the generation time divided by (generated tokens - accepted draft tokens), per slot. I compare this because with two or more slots the replies differ between the two builds, so tokens per second depends on how many drafts happened to be accepted.

**Checks**
- The drafts are as good as before. Greedy, accepted tokens out of 7200 generated, stock and patch: 5908 and 5905 (2 slots, n-max 7), 6201 and 6199 (2 slots, n-max 15), 5764 and 5809 (4 slots).
- With one slot the text is the same as stock.
- No faults or failed requests in any run. VRAM was the same with 2 slots at n-max 7, 117 MiB higher at n-max 15 and 102 MiB lower with 4 slots.

**Worth knowing**
- With two or more slots this is not bit-identical: the drafter's batch is wider, so its rounding changes, and the drafts and the reply text can change with it.
- The rule is not limited to DFlash. It applies to any batch that is non-causal or outputs every token, on an iSWA cache with one stream per sequence, for example embedding several texts of equal length. I haven't tested that case.
- The plain `llama_kv_cache` has the same per-sequence split. I left it alone because I have no drafter that uses it to measure.
- Only the 7900 XTX was measured, but the change isn't specific to a GPU.

The log and the test script are in `logs/`. Nothing urgent on our side, and I'm happy to run other slot counts or draft lengths if that would help.
