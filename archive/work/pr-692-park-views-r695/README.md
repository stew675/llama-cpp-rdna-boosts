# ggml-backend-meta: keep the KV views of a reused graph when the KV is moved (server abort with `-sm tensor` and experts in RAM)

Thanks for r696 and r697, and for carrying the RDNA4 work over to RDNA3. While running long prompts on r695 I hit a server abort with two requests in flight, flagging it in case it's useful:

```
ggml/src/ggml-backend-meta.cpp:4806: GGML_ASSERT(bcj.nodes[i]) failed
```

**When it happens.** `-sm tensor` on 2 GPUs with part of the experts in RAM, when a new request starts while another one is still reading a long prompt. It depends on timing. In the log below the new request launches while the other is at 32,770 of about 50K tokens, and the abort comes 0.17 s later.

**Cause, as far as I can tell.** When the new request launches, `compact_solo_slot()` moves the KV of the request that is still reading down to the low cells. `llama_kv_cache::park_move` makes its views for that as scratch views, which go into their own container, but `ggml_backend_meta_buffer_init_tensor()` still advances `stc_compute_index` for them. If the next ubatch reuses the previous graph and that graph has several splits, it is rebuilt from its views on every compute, and it now looks for the KV views in the wrong container. From reading the code, parking idle slots goes through the same function, and a graph with one split (everything in VRAM) should not be affected.

**The patch** doesn't advance the index for scratch views. It is one condition in `ggml-backend-meta.cpp`.

**Test.** 2x R9700, ROCm 10.2, Flash-Next UD-IQ4_XS, `-sm tensor --n-cpu-moe 48 --host-experts pool -c 262144 -b 4096 -ub 4096`, q8_0 KV, MTP draft, 4 slots with unified KV. We run with `LLAMA_SERVER_LAZY_IDLE_SLOTS=0`; I haven't tried to trigger it with the default. Each try is a fresh server with 12 short and 4 of about 50K-token prompts, two at a time:

| build | tries | aborted |
|---|---|---|
| r695 | 2 | 1 (try 2) |
| r695 + patch | 6 | 0 |
| our r694-based build | 4 | 2 |
| our r694-based build + patch | 4 | 0 |

Two tries on stock is a small sample. In a patched r694-based run I also logged when the old code would have advanced the index for a scratch view; it did happen, and the run completed.

I ran this on r695. `ggml-backend-meta.cpp` is the same in r697, and the patch applies to r697 (tree `b8c71b8eebfc`) and gives tree `96713e81b3d7`. I haven't built or run r697 with it.

`logs/abort-r695.txt` has the abort with its backtrace, `logs/tries.txt` the r695 tries.

Nothing urgent on our side, and I'm happy to run more tests.
