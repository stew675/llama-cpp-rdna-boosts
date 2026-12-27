Thank you for folding #666 and #667 so quickly, and for testing both on three architectures. This is a small correction to our own #666, offered in case it's useful.

#666 keeps a restored prompt in the prompt cache, but we put it first in line for eviction. We missed what happens when the cache is already full: the `update()` right after the restore drops the kept entry, so a second request on the same conversation still processes the whole prompt. Our tests for #666 only covered a cache with room left.

This patch moves the kept entry to the back of the list instead (`states.end()` in `server_prompt_cache::load()`), so an older conversation is evicted first. It also adds a test for the full cache.

One commit on stock r662 (release `v20-9c6a37dab-r662`, tree `d43af4a86194`; applied tree `d5a217217959`), +45/-4, of which 40 lines are the test. It also applies cleanly to r663 (applied tree `17a886664611`). There is no new switch; `LLAMA_SERVER_CACHE_KEEP=0` still turns the whole feature off.

**Results.** Measured on r658 plus our own patches (not on stock r662), 2x R9700, Linux, ROCm 10.2, Qwen3.8 Flash-Next UD-IQ4_XS, `--cache-ram 10240`, `LLAMA_SERVER_LAZY_IDLE_SLOTS=0`. 45 tool-call conversations fill the cache. Then one conversation is saved to the full cache, and two requests continuing it arrive one second apart. One run each:

| | second request: prompt tokens processed | whole run: prompt tokens processed | requests processing 4,000+ tokens |
|---|---|---|---|
| `LLAMA_SERVER_CACHE_KEEP=0` | 64,375 in 19.9 s | 304,328 | 7 |
| #666 as merged | 64,375 in 20.0 s | not compared | not compared |
| this patch | 26 in 0.2 s | 233,995 | 6 |

Most of the difference in the whole run is that one second request.

**Checks.**
- New test `test_restored_prompt_stays_in_full_cache` (tiny model, 1 MiB cache): fails on stock r662, passes with the patch.
- `test_kv_keep_only_active.py` and `test_cache_disk.py` on r662 with the patch: 20 passed, CPU only.
- 0 GPU faults in the runs above.
- We have not run `gate-cache-ram.sh` or your other gates.

**One tradeoff.** With a full cache, the oldest other conversation is now evicted in place of the kept entry. With the lazy idle slots on (the default), rotating between slightly more conversations than the cache holds could therefore re-read some that would have been restored before. This is from reading the code; we only measured with the lazy idle slots off, where we did not see it.

Nothing urgent on our side: with the merged version, a full cache simply behaves as it did before #666. Happy to run other settings, or to reshape it if you'd prefer a different eviction order.
