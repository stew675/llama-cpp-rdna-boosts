Thanks for folding #665 so quickly. Here is another small one from running a coding agent against a two-slot server, offered in case it's useful.

`server_prompt_cache::load()` moves the matching entry out of the cache. If the agent then sends a second request on the same conversation while the first is still running, there is nothing left to restore and the whole prompt is processed again. In one of our logs that was 148,690 tokens and 412 s.

With this patch the slot gets a clone of the prompt and the entry stays in the cache, first in line for eviction. The next save of that slot replaces it.

One commit on stock r657 (release `v20-9c6a37dab-r657`, tree `8a2ff8c941a8`; applied tree `98d54f87a873`), +65/-0, of which 44 lines are a test. It also applies cleanly to r658 (applied tree `e473da429423`). It is on by default; `LLAMA_SERVER_CACHE_KEEP=0` restores the old behaviour.

**Results.** r657, 7900 XTX, Linux, ROCm 10.1, `llama-server` with Muse Glimmer 1.5 30B UD-Q4_K_XL, `-c 524288 -np 2 --no-kv-unified -ctk q8_0 -ctv q8_0 --cache-ram 12288`, `LLAMA_SERVER_LAZY_IDLE_SLOTS=0`. One conversation goes to the prompt cache, then two requests on it arrive one second apart:

| | first request reads | second request reads |
|---|---|---|
| `LLAMA_SERVER_CACHE_KEEP=0` | 23 tokens, 0.3 s | 56,676 tokens, 47.8 s |
| patch | 23 tokens, 0.3 s | 23 tokens, 0.6 s |

**Checks.**
- New test `test_restored_prompt_serves_second_request` (tiny model, unified KV, idle-slot setting left at its default): with the patch the second request restores the prompt; with the switch at 0 it reads all of it.
- `test_kv_keep_only_active.py` and `test_cache_disk.py` pass. In `test_slot_save.py`, `test_completion.py` and `test_systemone.py`, 9 tests fail on our machine, and the same 9 fail with the switch at 0.
- 0 GPU faults.

**Things to know.**
- The cost is host memory: up to one extra saved copy per running conversation, within the existing `--cache-ram` limits. A cache that is nearly full may therefore evict a little earlier.
- From reading the code (not tested): with the disk cache on, a kept entry that is evicted later is not written twice, because `save()` skips a prompt that is already on disk.
- Only one GPU was tested, with one model besides the test models.

Nothing urgent on our side. Happy to test other settings, or to reshape it if you'd rather handle this case differently.
