# todo-477-qsa-rowlists

**Status:** CLOSED at r551 (TODO #477 removed; no patch block changed, no new release); recorded 2026-12-17.

## Closure

Upstream `d521ac526`'s QSA K/V row-list selection was not integrated at HOP-5 because the delivery's QSA path
(`build_qsa_top_k`, derived visibility, fused sparse `ggml_flash_attn_qsa`, qsa3 packed prefill) replaced
upstream's `llm_graph_input_kpool`/`build_qsa_sel` shape.  The generic `ggml_internal_top_k_rows` op/kernels/tests
were carried and pass (57/57), but the row-list qwen4exp branch is unreachable (`llm_graph_input_kpool::n_group` is
never set).

The generic K/V-rows FA form (`ggml_flash_attn_ext_rows`, `LLAMA_KV_ROWS_DISABLE=0`) is already measured as a
loss on RDNA at every shape (`INVARIANTS.md` r359): it forfeits the derived kq mask and falls to the stream-k MMA
kernel, losing even with an 18x-compacted row list.  The delivery's sparse QSA kernel attends only the selected
top-k indices and already avoids the `[n_kv, n_tokens]` mask scan that motivated the upstream row-list branch.
No measurement or integration path promises a win for the delivery default, so the parked candidate is closed by
the maintainer's direction (2026-12-17).

Record: `TODO.md` #477 removed; `WORKLOG.md` 261217.026; `archive/work/upstream-rebase-261216/DECISIONS.md`
D303 HOP-5 amendment; `INVARIANTS.md` r359.
