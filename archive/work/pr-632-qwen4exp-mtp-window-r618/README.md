Thanks for `--spec-draft-kv-window`, and especially for the rule that "no window" is never a silent outcome (the declined WARN from #293). It's what we use to size a long-context Qwen4 server on a 24 GB card, and this patch extends that rule to one path it doesn't reach yet.

Flagging in case it's useful: with Qwen4 (qwen4exp) and the sparse MTP draft on (`LLAMA_MTP_SPARSE`, default on), we noticed `--spec-draft-kv-window auto|N` has no effect, and neither the granted INFO nor the declined WARN appears. `llama_model_qwen4exp::create_memory` returns the draft's `llama_memory_hybrid_idx` (attention + indexer cache, sized `n_ctx_seq`) before the window logic in `create_memory_attn` runs, so the draft cache stays `-c` cells. At the moment the window only takes effect when `LLAMA_MTP_SPARSE=0` is also set, which is how we worked around it.

The indexer cache has no window, and only the plain `llama_kv_cache` can be a ring. So when `llama_spec_draft_kv_cells()` grants a window, this patch sends the MTP context to `create_memory_attn` (plain KV cache, dense draft attention): the same memory and graph as `LLAMA_MTP_SPARSE=0` with that window, logged in one INFO line. If a window is requested and declined, the sparse draft stays and the same WARN `create_memory_attn` prints is logged, under the same condition. `graph_mtp` now follows the memory type `create_memory` actually built (a `dynamic_cast` of its memory context to `llama_memory_hybrid_idx_context`) rather than re-reading the switch, so the two can't disagree. `--spec-draft-kv-window 0`, the default, is unchanged.

Diff: 1 file (`src/models/qwen4exp.cpp`), +34/−11.

**Measured on stock r618** (`aab9723465`, release `v20-6a72ead81-r618`) vs r618 + this commit, 7900 XTX, ROCm 10.1. Qwen4-35B-A3B UD-IQ4_XS, `llama-server -fa on -ctk q8_0 -ctv q8_0 -np 1 -c 131072`, MTP n-max 2, greedy. Each load ran two 1,024-token replies and one reply to a 2,761-token prompt. "VRAM after load" is total device usage; "same" means identical output hashes for all three replies and identical acceptance counts for the two 1,024-token replies:

| arm | VRAM after load | outputs |
|---|---|---|
| r618, no window | 21,953 MiB | reference: `73f1cd2ab1fd` (acceptance 622/802), `ea9cd2068fda` (401/548), `6efd320313f9` |
| + patch, no window | 21,953 MiB | same |
| r618, `--spec-draft-kv-window 1024` | 21,953 MiB (window not applied) | same |
| r618, `LLAMA_MTP_SPARSE=0` + window 1024 | 21,675 MiB | same |
| + patch, window 1024 | 21,675 MiB | same |
| r618, `LLAMA_MTP_SPARSE=0` + `auto` | 21,745 MiB | same |
| + patch, `auto` | 21,745 MiB | same |
| + patch, window 131072 | 21,953 MiB, declined WARN printed | same |

0 GPU faults. The saving grows with `-c`: on our own build (not stock r618) at `-c 262144`, window 16384 took the draft KV from 862 to 111 MiB.

One side effect: `common/draft-reserve.cpp` already charges the windowed cell count for an embedded MTP head, so its estimate now matches what is allocated. For a separate `-md` qwen4exp head it still charges the full `-c` cache, so the estimate is slightly high when a window is granted, which errs on the safe side. We kept it out of this diff; happy to follow up on it too if you'd like.

Written and tested against stock r618 (`aab9723465`). The raw log is in `logs/`, in case it saves you a rerun.

Nothing urgent on our side. If another configuration (for example a separate `-md` head, or a different `-c`) would help, we're glad to run it, and equally glad to reshape the patch to fit your block layout.
