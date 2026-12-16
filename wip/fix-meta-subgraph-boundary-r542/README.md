# Fix Meta tensor-parallel subgraph-boundary collectives and non-contiguous mirrored async set

- **Base**: `v20-8e821c729-r542` (canonical tree `a345d810baeaff9003d4f1e342f950b18703a34b`, PR repo `b189ebb2`)
- **Target fold block**: `0000` + `0012` (`ggml/src/ggml-backend-meta.cpp`, `tests/test-backend-meta-plan.cpp`)
- **Patch**: `0001-ggml-meta-fix-subgraph-boundary-collectives-and-async-set.patch` (2 files: `ggml/src/ggml-backend-meta.cpp` `+258/-72`, 27 hunks; `tests/test-backend-meta-plan.cpp` `+704/-1`, 4 hunks; total `+962/-73`, 1426 lines; SHA-256 `c30d93e14c6e9fbd24f1882a8f16dd12edf308fd46c39a20aa4da98c4194135d`)

### Per-Hunk Fold-Block Ownership

| Patch Hunk(s) | `r542` Lines (`7d42a508b`) | File / Symbol / Region | Owning Block(s) in `patches/` |
| --- | --- | --- | --- |
| Meta Hunk 1 | `968–974` | `ggml_backend_meta_buffer_context` (`partial_sync_state`) | `0000` / `0012` |
| Meta Hunks 2–3 | `2998–3021` | `ggml_backend_meta_*_partial_sync()` + `ggml_backend_meta_split_plan()` | `0012` (`0012` introduces `ggml_backend_meta_split_plan()`) |
| Meta Hunks 4–5 | `3267–3282` | `ggml_backend_meta_buffer_clear()` / `reset()` (`partial_sync_state.clear()`) | Upstream (`8e821c729`) -> folds into `0000` / `0012` |
| Meta Hunk 6 | `3565–3573` | `struct ggml_backend_meta_context` (`reduce_nodes`, `unreduced_nodes`) | `0000` |
| Meta Hunk 7 | `3713–3725` | `ggml_backend_meta_set_tensor_async()` (Bug 4) | `0012` (`0012` introduces `backend_ctx`, `size == 0`, `n_segments`) |
| Meta Hunks 8–9 | `4337–4352` | `graph_compute()` rebuild sync eviction + `!is_meta && is_host` guard | Upstream (`8e821c729`) -> folds into `0000` / `0012` |
| Meta Hunks 10–18 | `4382–4520` | `skip_unrelated()`, `get_i_delayed_branch()`, `get_i_delayed()` (`n_used == 1`, `!OUTPUT`, `ALL_GATHER` stop) | Upstream (`8e821c729`) -> folds into `0000` / `0012` |
| Meta Hunks 19–21 | `4542–4620` | Subgraph-splitting loop (node-0 `ALL_GATHER`, `reduce_nodes`, `unreduced_nodes`, `post_is_gather`, `max_tmp_size`) | `0000` |
| Meta Hunk 22 | `4746–4751` | `marks_only` `graph_optimize()` empty-subgraph skip | Spans `0000` + `0012` |
| Meta Hunk 23 | `4792–4798` | `allreduce_fallback()` `n_nodes > 0` assert | Upstream (`8e821c729`) -> folds into `0000` / `0012` |
| Meta Hunks 24–26 | `4955–5061` | `all_gather_token_axis()` / `all_gather()` (`i_src < 0` fallback + `partial_sync_state` check) | `0000` |
| Meta Hunk 27 | `5223–5272` | Compute loop (`partial_sync_state` updates, `reduce_scatter` / AllReduce / `all_gather`) | Spans `0000` + `0012` |
| Test Hunks 1–4 | `25–469` | `tests/test-backend-meta-plan.cpp` (6 CPU-Meta collective & boundary tests + 5 abort probes) | `0012` (`0012` introduces `test-backend-meta-plan.cpp`) |

## Symptoms & Reproducers

Under mixed GPU+CPU offload (`-sm tensor -ngl < n_layer -ncmoe ...`, with `LLAMA_QSA_OFF=1` to isolate from separate `qwen4exp` QSA mixed-offload handling) and multi-sequence batches on unpatched `v20-8e821c729-r542`:

1. **Hard assert crash at `ggml/src/ggml-backend-meta.cpp:4614`** (`GGML_ASSERT(i_start == cgraph->n_nodes)`):
   ```sh
   LLAMA_QSA_OFF=1 llama-completion -m Qwen4-35B-A3B-Q4_K_M-00001-of-00003.gguf \
       -sm tensor -ngl 20 -ncmoe 40 -c 512 -n 4 -p "Hello" --no-display-prompt

   LLAMA_QSA_OFF=1 llama-completion -m Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-00001-of-00002.gguf \
       -sm tensor -ngl 24 -ncmoe 48 -c 512 -n 4 -p "Hello" --no-display-prompt
   ```
2. **Silent 50% partial-sum corruption on Meta split boundaries**: once the crash above is bypassed without fixing final-subgraph AllReduce, every GPU-offloaded MoE layer whose Meta split ends on a delayed-partial node (`ffn_moe_down-l` -> `ffn_moe_out-l`) skips AllReduce, dropping rank 1's entire MoE FFN contribution (measurable as a +26.1% PPL jump on `Qwen3.8-Flash-Next` and immediate greedy token divergence on `Qwen4-35B-A3B`).
3. **Silent half-sum corruption risk on delayed-`PARTIAL` intermediates & `reduce_scatter` sources**: unconditionally passing `assume_sync = true` in `ggml_backend_meta_split_plan()` / `all_gather()` would silently treat an unreduced delayed-`PARTIAL` intermediate (or a `reduce_scatter` source) as `MIRRORED` and copy only rank 0's partial sum; additionally, `get_i_delayed_branch()` (`absorb_muls()` / `ADD_ID`) did not check `n_used == 1` or `!(flags & GGML_TENSOR_FLAG_OUTPUT)`, and `get_i_delayed()` / MoE fan-in did not check `!(flags & GGML_TENSOR_FLAG_OUTPUT)`.
4. **Hard assert crash at `ggml/src/ggml-backend-meta.cpp:3716`** (`GGML_ASSERT(ggml_is_contiguous(tensor))`) on multi-sequence batches (`n_seq=8`, exit `0xC0000409` on Windows):
   ```sh
   LLAMA_QSA_OFF=1 llama-perplexity -m Qwen4-35B-A3B-Q4_K_M-00001-of-00003.gguf \
       -sm tensor -ngl 20 -ncmoe 40 -c 256 --chunks 2 -f CONTRIBUTING.md
   ```
5. **Dropped node-0 `GGML_OP_ALL_GATHER`**: `next_is_gather` only checked `cgraph->nodes[i + 1]`, so a Meta split starting with `cgraph->nodes[0]->op == GGML_OP_ALL_GATHER` was never recorded in `gather_nodes`, and `all_gather()` asserted `i_src >= 0` even when `src` was a leaf or earlier-split tensor.

## Root Causes

1. **Stale `#19378` host-leaf view early `continue;` (`ggml-backend-meta.cpp:4549-4551`, `4506-4508`) and host-buffer check order (`4350`)**:
   After `#30217` taught `ggml_backend_meta_get_split_state()` to return `GGML_BACKEND_SPLIT_AXIS_NONE` for host views, the early `continue;` bypassed `i + 1 == cgraph->n_nodes` on trailing host-leaf views (aborting at line 4614) and skipped `is_gather` before an `ALL_GATHER`. Separately, `graph_compute()` checked `ggml_backend_buffer_is_host(node->buffer)` before `!ggml_backend_buffer_is_meta(node->buffer)`, which broke CPU-backed Meta graphs where `meta_buft_is_host` is true.
2. **Final subgraph ending on a `PARTIAL` / delayed-partial node skipped AllReduce (`ggml-backend-meta.cpp:5251`, `3018`)**:
   `ggml_backend_meta_graph_compute()` gated AllReduce on `if (n_backends > 1 && i < backend_ctx->n_subgraphs - 1)`, assuming only mid-graph subgraphs end on `PARTIAL` nodes. Under mixed GPU+CPU offload, a Meta split can end directly on a `PARTIAL` or delayed-partial node, so AllReduce was skipped and subsequent reads saw only rank 0's partial sum.
3. **Unscoped `assume_sync` and unguarded delayed-AllReduce intermediates (`ggml-backend-meta.cpp:3011-3018`, `4413-4535`)**:
   `get_i_delayed_branch()` absorbed `MIRRORED` `MUL` and `ADD_ID` nodes without checking `n_used == 1` or `GGML_TENSOR_FLAG_OUTPUT`, and `get_i_delayed()` / MoE fan-in did not check `GGML_TENSOR_FLAG_OUTPUT`. Moreover, intermediate ops in a delayed-`PARTIAL` chain (`T_mul`, `T_sum_a`) statically report `MIRRORED` under `get_split_state(..., false)` because `get_split_state` queries `src[i]` with `assume_sync = true`, while `T_mm` and `reduce_scatter` sources statically report `PARTIAL`. Only an explicit runtime reduction state can distinguish truly reduced endpoints from unreduced intermediates.
4. **`PARTIAL` + `ALL_GATHER` boundary collisions & node-0 `ALL_GATHER` (`ggml-backend-meta.cpp:4385`, `4495`, `4560-4610`, `4970-5075`, `5235-5270`)**:
   - When a `PARTIAL` node immediately preceded an `ALL_GATHER`, `all_gather(...); continue;` skipped AllReduce; `is_gather` was computed before `i = i_delayed`; and `skip_unrelated()` / `get_i_delayed()` did not stop at `GGML_OP_ALL_GATHER`.
   - If `cgraph->nodes[0]->op == GGML_OP_ALL_GATHER`, `next_is_gather` never saw index `0`, and `all_gather()` asserted `i_src >= 0` instead of falling back to `ggml_backend_meta_buffer_simple_tensor(src, s)` for leaf / earlier-split sources.
5. **Over-strict contiguity assert in `ggml_backend_meta_set_tensor_async()` (`ggml-backend-meta.cpp:3716`)**:
   Unlike `ggml_backend_meta_buffer_set_tensor()` (line 2874) and `ggml_backend_meta_split_plan()` (line 3019), `ggml_backend_meta_set_tensor_async()` asserted `ggml_is_contiguous(tensor)` unconditionally before checking `size == 0` or `split_state.axis == MIRRORED`.

## Fix

In `ggml/src/ggml-backend-meta.cpp`:

1. Remove both stale `#19378` host-leaf view `continue;` guards and guard the host-buffer passthrough with `!ggml_backend_buffer_is_meta(node->buffer)`.
2. Replace `i < n_subgraphs - 1` AllReduce gating with explicit `reduce_nodes` and `unreduced_nodes` on `ggml_backend_meta_context`, update `max_tmp_size` for `cgraph->nodes[i_delayed]`, skip empty collective-only per-device subgraphs (`cgraph_main->n_nodes == 0`) in both `marks_only` `graph_optimize()` and `graph_compute()`, and assert `cgraph_ij->n_nodes > 0` in `comm_allreduce` and `allreduce_fallback()`.
3. Enforce the partial-sync invariant across both planning and runtime:
   - In `get_i_delayed_branch()` and `get_i_delayed()`, never delay AllReduce past a node with `n_used != 1` (except mandatory `PER_DEVICE` MoE amax rescale undo `MUL`s) or `GGML_TENSOR_FLAG_OUTPUT`.
   - Record explicit per-tensor runtime sync state (`META_PARTIAL_SYNC_UNREDUCED` / `META_PARTIAL_SYNC_REDUCED`, keyed with `nbtc` tensor-header byte snapshot) on `ggml_backend_meta_buffer_context`. Evict stale entries for this split's nodes on rebuild and on buffer `clear`/`reset`; mark delayed-`PARTIAL` intermediates, `reduce_scatter` sources, and pending reduce endpoints `UNREDUCED` before execution; flip each reduce endpoint to `REDUCED` only after its AllReduce completes.
   - In `ggml_backend_meta_split_plan()` and `all_gather()`, query `ggml_backend_meta_query_partial_sync()` (checking the tensor itself before walking `view_src` so in-place reduced ops use their own `REDUCED` entry while views of unreduced intermediates inherit `UNREDUCED`): allow `assume_sync = true` ONLY for `META_PARTIAL_SYNC_REDUCED` tensors, and abort loudly on any `UNREDUCED` or uncomputed `PARTIAL` tensor.
4. Handle standalone / node-0 `GGML_OP_ALL_GATHER` by emitting a collective-only subgraph when `node->op == GGML_OP_ALL_GATHER` was not already attached to the previous subgraph, resolving `i_src < 0` sources via `ggml_backend_meta_buffer_simple_tensor()`, stopping `skip_unrelated()` and `get_i_delayed()` at `GGML_OP_ALL_GATHER`, checking `post_is_gather` after `i = i_delayed`, and executing `all_gather()` after (instead of skipping) a subgraph's AllReduce.
5. In `ggml_backend_meta_set_tensor_async()`, return early on `size == 0` first and assert `ggml_is_contiguous(tensor) || split_state.axis == GGML_BACKEND_SPLIT_AXIS_MIRRORED`.

In `tests/test-backend-meta-plan.cpp`:

6. Add 6 CPU-Meta unit tests (`32/32` total, including 5 subprocess abort probes) verifying final non-delayed `PARTIAL` AllReduce, abort on uncomputed `PARTIAL` and unreduced delayed-`PARTIAL` intermediates (`T_mm`, `T_mul`, `T_other`, `view(T_mm)`), `GGML_TENSOR_FLAG_OUTPUT` and multi-use delay guards, node-0 / standalone / consecutive `GGML_OP_ALL_GATHER`, and `PARTIAL` -> `ALL_GATHER` boundaries.

## Verification (Windows 11, 2x AMD Radeon AI PRO R9700 `gfx1201`)

### Unit Tests (`test-backend-meta-plan.exe`, CPU-only Meta backend)

- **32/32 cases PASSED** (all 26 original split-plan cases + 6 new collective/boundary cases):
  - `partial-tail-reduced-2d`: PASS (pre-compute `uncomputed-partial` aborts with probe exit `42`; post-compute reads exact full sum from both devices)
  - `delayed-partial-unreduced-2d`: PASS (`T_end` exact full sum; confirms `T_mm` stays delayed across devices; abort probes `delayed-T_mm`, `delayed-T_mul`, `delayed-T_other`, `delayed-V_mm` all exit `42`)
  - `delayed-partial-output-2d`: PASS (`GGML_TENSOR_FLAG_OUTPUT` prevents delay past `T_mm`/`T_mul`/`T_other`; all read exact full sums)
  - `delayed-partial-multiuse-2d`: PASS (`n_used == 2` prevents `absorb_muls()` delay past `T_mm`; all outputs match exact reference)
  - `node0-all-gather-2d`: PASS (`[ALL_GATHER, ADD]`, standalone `[ALL_GATHER]`, consecutive `[ALL_GATHER, ALL_GATHER]`)
  - `partial-before-all-gather-2d`: PASS (`PARTIAL` AllReduced before `all_gather()`)

### Quantitative Perplexity (Bug 2 proof & parity, `CONTRIBUTING.md`)

`Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S` (`LLAMA_QSA_OFF=1 -ngl 24 -ncmoe 48 -c 512 -b 512 --chunks 2`):

| Variant | Chunk 1 | Final PPL | Stderr | Notes |
| --- | --- | --- | --- | --- |
| Unpatched `r542` (`-sm tensor`) | ABORT | — | — | `ggml-backend-meta.cpp:4614` (`GGML_ASSERT(i_start == cgraph->n_nodes)`) |
| `-sm layer` (reference) | `1.2412` | `2.4778` | `+/- 0.21527` | Reference baseline |
| `-sm tensor`, Bug-1-only (no final AllReduce) | `1.6841` | `3.1242` | `+/- 0.29436` | +26.1% (+3.0 sigma) degradation from dropped rank-1 partial sums |
| `-sm tensor`, full fix | `1.2359` | `2.4900` | `+/- 0.21768` | +0.49% (0.06 sigma) vs `-sm layer` |

`Qwen4-35B-A3B-Q4_K_M` (`LLAMA_QSA_OFF=1`, `CONTRIBUTING.md`):

| Variant | Chunk 1 | Final PPL | Stderr | Notes |
| --- | --- | --- | --- | --- |
| `-sm tensor -ngl 99 -ncmoe 40 -c 512 -b 512 --chunks 2` | `5.2037` | `9.0769` | `+/- 1.24722` | Full offload reference |
| `-sm tensor -ngl 20 -ncmoe 40 -c 512 -b 512 --chunks 2` | `5.1478` | `8.9889` | `+/- 1.23127` | Matches full offload within 0.07 sigma |
| `-sm tensor -ngl 99 -ncmoe 40 -c 512 -b 512 --chunks 2`, `LLAMA_SEQPAR=1` | `5.3423` | `8.9897` | `+/- 1.23155` | Active `TOKEN_SCATTER` + `reduce_scatter` + `ALL_GATHER` (0.07 sigma vs `LLAMA_SEQPAR=0`) |
| `-sm tensor -ngl 20 -ncmoe 40 -c 256 --chunks 2` (`n_seq=8`) | `7.1178` | `6.5036` | `+/- 1.07849` | Exercises non-contiguous `MIRRORED` `set_tensor_async()` |
| `-sm tensor -ngl 99 -ncmoe 40 -c 256 --chunks 2` (default AllReduce) | `6.9933` | `6.6992` | `+/- 1.11563` | Bit-exact vs pre-F-03 `a602e8917` |
| `-sm tensor -ngl 99 -ncmoe 40 -c 256 --chunks 2` (`GGML_CUDA_ALLREDUCE=none`) | `6.9913` | `6.6597` | `+/- 1.12212` | Exercises `allreduce_fallback()`; bit-exact vs pre-F-03 `a602e8917` |

### Greedy Parity (`Qwen4-35B-A3B-Q4_K_M`, `LLAMA_QSA_OFF=1 -ngl 20 -ncmoe 40 -c 512 --temp 0 -n 32`)

- `-sm layer`, `-sm tensor` (default), and `-sm tensor` (`GGML_CUDA_ALLREDUCE=none`) all exit `RC=0` with 21/21 matching leading tokens and coherent completions on `"The capital of France is"` (no abort, no half-sum corruption).

## Untested Scope

- **Not tested on**: Linux ROCm, NVIDIA CUDA, RDNA3 (`gfx1100`/`gfx1151`), or `> 2` GPUs (including non-power-of-2 `allreduce_fallback` butterfly topologies).
- **Separate pre-existing issues observed during testing (out of scope)**:
  - On `Qwen4-35B-A3B` (`qwen4exp`), `llama-perplexity` with `-sm layer -ngl 20 -ncmoe 40` returns uniform-logit `PPL = 248320.0000` (and `-ngl 0` returns `nan`); this occurs without the Meta backend and is unrelated to `ggml-backend-meta.cpp`.
  - On `Qwen4-35B-A3B` with `-sm layer -ngl 20 -ncmoe 40 -c 512 -b 2048` (`n_seq=4`), `ggml-backend.cpp:1341` hits `GGML_ASSERT(backend->iface.event_record != NULL)` on the non-Meta layer-split scheduler path.
