# ggml-alloc: re-reserve when a shared pool's buffers no longer hold the layout (r573)

A crash with a DFlash drafter on Qwen3.6-35B-A3B, one RX 9070 (gfx1201, 16 GB), whenever a draft comes out
shorter than `--spec-draft-n-max`. On plain r571 the server aborts in the first request:

```
ggml/src/ggml-backend.cpp: GGML_ASSERT(ggml_backend_buffer_is_meta(buffer) || (char *) addr + ggml_backend_buffer_get_alloc_size(buffer, tensor) <= ...)
ggml_backend_tensor_alloc <- ggml_gallocr_alloc_graph <- ggml_backend_sched_alloc_graph <- llama_context::prepare_ubatch <- common_speculative_impl_draft_dflash::draft
```

## Root Cause

1. The draft context allocates its graphs in the target's compute buffers (`ggml_gallocr_new_child`,
   `ggml-alloc.c:677`). Both DFlash draft schedulers are children.
2. After a pass wider than 8 tokens, the target's next pass of 8 or fewer drops the pool, frees it
   (`ggml_gallocr_drop_buffers`, `ggml-alloc.c:1238`) and re-reserves it for its own verify graph only. Only the
   target's allocator is marked invalid.
3. The draft allocator builds the same graph every step, so `ggml_gallocr_needs_realloc` (`ggml-alloc.c:1304`) sees
   a valid layout, non-NULL buffers and an unchanged fingerprint, and reuses offsets computed for the wider buffer.

With full drafts every verify has the same width and the drop never fires. Anything that shortens a draft makes it
fire: `--spec-draft-p-min`, a short n-gram draft in a chain, or a cumulative-probability cut.

## Fix

`ggml_gallocr_needs_realloc` also checks that every buffer chunk still holds the recorded layout (15 lines, one
file). A child whose buffers shrank under it re-reserves, which grows the shared buffer back; growing only adds room
for the parent. A graph whose buffers still fit takes exactly the old path.

## Packaging

- **Base**: `v20-c4b6890f8-r573` (fork tip `555cd5804`, PR repo `1d551c12`)
- **Target fold block**: `0000` (`ggml_gallocr_needs_realloc`)
- **Patch**: `0001-ggml-alloc-re-reserve-when-a-shared-pool-s-buffers-n.patch` (`ggml/src/ggml-alloc.c`, +15)
- `git am --whitespace=error` on r573: clean, alone and together with the two other PRs sent today
  (`dflash-cum-cut-r573`, `ngram-v2-replay-r573`), which touch other files.

## Upstream delta `r571 -> r573`

Measured on `v20-c4b6890f8-r571` (fork tip `1d1f91b7e`); this patch code is identical on r573. `r572` and `r573`
folded #565, #569 and #566 (WDDM budget clamp, `--fit` MoE slab headroom, H2D stage ring-slot tail padding), none
of which touches the files of this PR. The patches apply cleanly on r573 with `git am --whitespace=error`.

## Verification

Linux, ROCm 10.2, one RX 9070 (gfx1201, 16 GB), Ryzen 9 5900X. Qwen3.6-35B-A3B UD-Q4_K_M with z-lab DFlash Q4_K_M,
`-ncmoe 21 -c 131072 -ctk q8_0 -ctv q8_0`, greedy, 4 prompts of 286 to 629 tokens (code, mixed, edit, reasoning), 512
generated tokens each, one run per row.

| Gate / check | r571 | r571 + this patch |
|---|---|---|
| `--spec-draft-n-max 15 --spec-draft-p-min 0.75` | **abort** in the first request: `ggml-backend.cpp:5921` `GGML_ASSERT(... addr + alloc_size <= base + size)` in `ggml_backend_tensor_alloc` (backtrace above) | runs: 73.6 t/s (82.9 / 54.9 / 75.8 / 80.8), draft acceptance 0.93 |
| `--spec-draft-n-max 7` (the drop never fires) | 74.7 t/s (85.4 / 43.4 / 91.0 / 78.8) | 73.2 t/s (85.8 / 33.3 / 94.6 / 79.0); greedy text identical on all 4 prompts |
| `git am --whitespace=error` | | clean |

The mixed prompt moves by about 10 t/s between runs with identical text (33.3 to 43.4 here, and 43.1 in a third run of
the same binary and flags), so the n_max 7 rows are equal within noise.

_Written with Claude Opus 5.5_
