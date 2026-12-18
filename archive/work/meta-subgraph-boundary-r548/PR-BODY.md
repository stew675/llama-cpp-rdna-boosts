# Fix Meta tensor-parallel subgraph-boundary collectives and non-contiguous mirrored async set

- **Base**: `v20-8e821c729-r542` (canonical tree `a345d810baeaff9003d4f1e342f950b18703a34b`, PR repo `b189ebb2`)
- **Target fold block**: `0000` + `0012` (`ggml/src/ggml-backend-meta.cpp`; can fold as a single block into `0012`, or split per hunk below: Hunks `2, 4, 5, 6–8, 10, 11` into `0000` and Hunks `1, 3, 9, 12–14` into `0012`)
- **Patch**: `0001-ggml-meta-fix-subgraph-boundary-collectives-and-async-set.patch` (1 file: `ggml/src/ggml-backend-meta.cpp`, `+50/-34`, 14 hunks)

### Per-Hunk Fold-Block Ownership

| Patch Hunk(s) | `r542` Lines (`7d42a508b`) | Symbol / Region | Owning Block(s) in `patches/` |
| --- | --- | --- | --- |
| Hunk 1 | `3008–3021` | `ggml_backend_meta_split_plan()` | `0012` only (`0012` introduces `ggml_backend_meta_split_plan()`) |
| Hunk 2 | `3565–3572` | `struct ggml_backend_meta_context` (`reduce_subgraphs`) | `0000` |
| Hunk 3 | `3713–3725` | `ggml_backend_meta_set_tensor_async()` (Bug 4) | `0012` only (`0012` introduces `backend_ctx`, `size == 0`, `n_segments`) |
| Hunk 4 | `4382–4388` | `skip_unrelated()` in `ggml_backend_meta_graph_compute()` | Upstream (`8e821c729`) -> folds into `0000` (or `0012`) |
| Hunk 5 | `4503–4510` | `get_i_delayed()` host-view skip -> `ALL_GATHER` stop | Upstream (`8e821c729`) -> folds into `0000` (or `0012`) |
| Hunks 6–8 | `4542–4619` | Subgraph-splitting loop (`reduce_subgraphs`, `post_is_gather`, `max_tmp_size`) | `0000` |
| Hunk 9 | `4746–4751` | `marks_only` `graph_optimize()` empty-subgraph skip | Spans `0000` + `0012` (`0000` added `graph_optimize()`, `0012` added the `for (i_graph)` loop) |
| Hunk 10 | `4792–4798` | `allreduce_fallback()` `n_nodes > 0` assert | Upstream (`8e821c729`) -> folds into `0000` (or `0012`) |
| Hunk 11 | `5027–5033` | `all_gather()` `assume_sync = true` | `0000` (`0000` introduces `all_gather()`) |
| Hunks 12–14 | `5226–5273` | Compute loop (`reduce_scatter` / AllReduce / `all_gather`) | Spans `0000` + `0012` (`0000` added `all_gather`/`reduce_scatter`, `0012` added `i < n_subgraphs - 1 &&` guards) |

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
3. **Hard assert crash at `ggml/src/ggml-backend-meta.cpp:3716`** (`GGML_ASSERT(ggml_is_contiguous(tensor))`) on multi-sequence batches (`n_seq=8`, exit `0xC0000409` on Windows):
   ```sh
   LLAMA_QSA_OFF=1 llama-perplexity -m Qwen4-35B-A3B-Q4_K_M-00001-of-00003.gguf \
       -sm tensor -ngl 20 -ncmoe 40 -c 256 --chunks 2 -f CONTRIBUTING.md
   ```

## Root Causes

1. **Stale `#19378` host-leaf view early `continue;` (`ggml-backend-meta.cpp:4549-4551`, `4506-4508`)**:
   After `#30217` taught `ggml_backend_meta_get_split_state()` to return `GGML_BACKEND_SPLIT_AXIS_NONE` for host views, the early `continue;` for `node->view_src != nullptr && node->view_src->op == GGML_OP_NONE && ggml_backend_buffer_is_host(node->view_src->buffer)` became stale. When trailing host-leaf views sit at `i == cgraph->n_nodes - 1` (e.g., Layer 1's `cache_ple_r_l1` views placed at the tail of Layer 0's Meta split), `continue;` skips `i + 1 == cgraph->n_nodes`, exiting the loop with `i_start < cgraph->n_nodes` and aborting at line 4614. It also skipped `is_gather` if a host-leaf view preceded an `ALL_GATHER`, and called `ggml_backend_buffer_is_host(view_src->buffer)` without a null-buffer guard.
2. **Final subgraph ending on a `PARTIAL` / delayed-partial node skipped AllReduce (`ggml-backend-meta.cpp:5251`, `3018`)**:
   `ggml_backend_meta_graph_compute()` gated AllReduce on `if (n_backends > 1 && i < backend_ctx->n_subgraphs - 1)`, assuming only mid-graph subgraphs end on `PARTIAL` nodes. Under mixed GPU+CPU offload, a Meta split can end directly on a `PARTIAL` or delayed-partial node (e.g., `ffn_moe_out-l` at `i == cgraph->n_nodes - 1`, `n_subgraphs == 1`), so AllReduce was skipped and the subsequent `ggml_backend_meta_buffer_get_tensor()` read only rank 0's unreduced partial sum. In addition, `ggml_backend_meta_split_plan()` passed `assume_sync = false` and has no `PARTIAL` arm, which would abort if a split ends on a non-delayed `PARTIAL` node read back by the scheduler after AllReduce.
3. **`PARTIAL` + `ALL_GATHER` boundary collisions (`ggml-backend-meta.cpp:4385`, `4495`, `4560-4610`, `5030`, `5235-5270`)**:
   - When a `PARTIAL` node immediately preceded an `ALL_GATHER`, the compute loop's `all_gather(...); continue;` skipped AllReduce.
   - `is_gather` was computed before `i = i_delayed`, so if `get_i_delayed()` stopped right before an `ALL_GATHER`, the `ALL_GATHER` was never recorded and was dropped from per-device subgraphs.
   - `skip_unrelated()` and `get_i_delayed()` did not stop at `GGML_OP_ALL_GATHER` (whose split axis is `MIRRORED`).
   - `all_gather()` queried `ggml_backend_meta_get_split_state(src, /*assume_sync =*/ false)`, which would abort at `GGML_ASSERT(ss.axis == GGML_BACKEND_SPLIT_AXIS_MIRRORED)` if `ALL_GATHER` consumed a non-delayed `PARTIAL` tensor that was just AllReduced.
4. **Over-strict contiguity assert in `ggml_backend_meta_set_tensor_async()` (`ggml-backend-meta.cpp:3716`)**:
   Unlike `ggml_backend_meta_buffer_set_tensor()` (line 2874) and `ggml_backend_meta_split_plan()` (line 3019), which assert `ggml_is_contiguous(tensor) || split_state.axis == GGML_BACKEND_SPLIT_AXIS_MIRRORED`, `ggml_backend_meta_set_tensor_async()` asserted `ggml_is_contiguous(tensor)` unconditionally before checking `size == 0` or `split_state`. Multi-sequence runs (`n_seq=8` at `-c 256 -b 2048`) copy strided `MIRRORED` view tensors (e.g. `ne=[4,512,1,1]`, `nb=[4,1040,532480,532480]`, `axis=MIRRORED`, `size=531456`) whose `MIRRORED` arm already forwards `(data, offset, size)` verbatim to each simple backend.

## Fix

In `ggml/src/ggml-backend-meta.cpp`:

1. Remove both stale `#19378` host-leaf view `continue;` guards in `get_i_delayed()` and the subgraph-splitting loop.
2. Add `std::vector<char> reduce_subgraphs` to `ggml_backend_meta_context` to record explicitly whether each subgraph ended on a `PARTIAL` (or delayed-partial) node, update `max_tmp_size` for `cgraph->nodes[i_delayed]`, skip empty collective-only per-device subgraphs (`cgraph_main->n_nodes == 0`) in both `marks_only` `graph_optimize()` and `graph_compute()`, assert `cgraph_ij->n_nodes > 0` in both `comm_allreduce` and `allreduce_fallback()`, and execute `reduce_scatter` or AllReduce (`comm_allreduce` / `allreduce_fallback`) whenever `reduce_subgraphs[i]` is set — including on the final subgraph `i == n_subgraphs - 1`.
3. Pass `assume_sync = true` in `ggml_backend_meta_split_plan()` so post-compute reads of non-delayed `PARTIAL` tensors map to `MIRRORED` (writes of `PARTIAL` tensors are handled before `split_plan()` in `ggml_backend_meta_buffer_set_tensor()`).
4. Stop `skip_unrelated()` and `get_i_delayed()` at `GGML_OP_ALL_GATHER`, call `get_i_delayed()` only when `is_partial && !next_is_gather`, compute `post_is_gather` after `i = i_delayed`, execute `all_gather()` after (instead of skipping) a subgraph's reduction, and pass `assume_sync = true` in `all_gather()` so a non-delayed `PARTIAL` source reduced right before `all_gather()` resolves to `MIRRORED`.
5. In `ggml_backend_meta_set_tensor_async()`, return early on `size == 0` first and assert `ggml_is_contiguous(tensor) || split_state.axis == GGML_BACKEND_SPLIT_AXIS_MIRRORED`, matching `ggml_backend_meta_buffer_set_tensor()` and `ggml_backend_meta_split_plan()`.

## Verification (Windows 11, 2x AMD Radeon AI PRO R9700 `gfx1201`)

### Quantitative Perplexity (Bug 2 proof & parity)

`Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S` (`LLAMA_QSA_OFF=1 -ngl 24 -ncmoe 48 -c 512 -b 512 --chunks 2 -f CONTRIBUTING.md`):

| Variant | Chunk 1 | Final PPL | Stderr | Notes |
| --- | --- | --- | --- | --- |
| Unpatched `r542` (`-sm tensor`) | ABORT | — | — | `ggml-backend-meta.cpp:4614` (`GGML_ASSERT(i_start == cgraph->n_nodes)`) |
| `-sm layer` (reference) | `1.2412` | `2.4778` | `+/- 0.21527` | Reference baseline |
| `-sm tensor`, Bug-1-only (no final AllReduce) | `1.6841` | `3.1242` | `+/- 0.29436` | +26.1% (+3.0 sigma) degradation from dropped rank-1 partial sums |
| `-sm tensor`, full fix | `1.2359` | `2.4900` | `+/- 0.21768` | +0.49% (0.06 sigma) vs `-sm layer` |

`Qwen4-35B-A3B-Q4_K_M` (`LLAMA_QSA_OFF=1`, `CONTRIBUTING.md`, `-c 512 -b 512 --chunks 2`):

| Variant | Chunk 1 | Final PPL | Stderr | Notes |
| --- | --- | --- | --- | --- |
| `-sm tensor -ngl 99 -ncmoe 40` (full offload ref) | `5.2037` | `9.0769` | `+/- 1.24722` | Full offload reference |
| `-sm tensor -ngl 20 -ncmoe 40` (full fix) | `5.1478` | `8.9889` | `+/- 1.23127` | Matches full offload within 0.07 sigma |
| `-sm tensor -ngl 99 -ncmoe 40`, `LLAMA_SEQPAR=1` | `5.3423` | `8.9897` | `+/- 1.23155` | Active `TOKEN_SCATTER` + `reduce_scatter` + `ALL_GATHER` (0.07 sigma vs `LLAMA_SEQPAR=0`) |

### Crash Repros, Fallback, Stress, and Parity

| Case | Unpatched `r542` | Patched | Notes |
| --- | --- | --- | --- |
| `test-backend-meta-plan` | 26/26 | 26/26 PASSED | `split_plan` unit suite |
| `Qwen4-35B-A3B` `-sm tensor -ngl 20 -ncmoe 40` (`--temp 0 -n 64 --no-conversation`) | abort line 4614 | `RC=0` | 64/64 greedy tokens identical to `-sm layer -ngl 20 -ncmoe 40` (Bug-1-only diverged at token 7) |
| `Qwen4-35B-A3B` `-sm tensor -ngl 20 -ncmoe 40` + `GGML_CUDA_DISABLE_GRAPHS=1` (`-n 32`) | abort line 4614 | `RC=0` | 32/32 greedy tokens identical to default and `-sm layer` |
| `Qwen4-35B-A3B` `-sm tensor -ngl 20 -ncmoe 40` + `GGML_CUDA_ALLREDUCE=none` (`-n 32`) | abort line 4614 | `RC=0` | Exercises `allreduce_fallback` on final subgraph; 32/32 greedy tokens identical to default |
| `Qwen4-35B-A3B` `-sm tensor -ngl 20 -ncmoe 40` + `LLAMA_SEQPAR=1` (813-tok prompt, `-ub 512` & `-ub 1024`) | abort line 4614 | `RC=0` | Cleanly declines seqpar under partial offload |
| `Qwen4-35B-A3B` `-sm tensor -ngl 99 -ncmoe 40` + `LLAMA_SEQPAR=1` (813-tok prompt, `-b 1024 -ub 1024`) | `RC=0` | `RC=0` | Active `all_gather` / `reduce_scatter` (`402.84 tok/s` prefill, `64.23 tok/s` decode) |
| `Qwen4-35B-A3B` `llama-perplexity -sm tensor -ngl 20 -ncmoe 40 -c 256 --chunks 2` (`n_seq=8`, `CONTRIBUTING.md`) | abort line 4614 (line 3716 with Bug 1 only) | `RC=0` | `PPL = 6.5036 +/- 1.07849` (`[1] 7.1178, [2] 6.5036`) |
| `Qwen4-35B-A3B` full-offload parity (`-sm tensor -ngl 99 -ncmoe 40 -c 256 --chunks 2`) | `5.9033 +/- 0.96327` | `5.9033 +/- 0.96327` | Bit-exact match (`[1] 6.9274, [2] 5.9033`) |
| `Qwen3.8-27B-Q4_K_M` dense (`-sm layer -ngl 20`, `-sm tensor -ngl 20`, `-sm tensor -ngl 99`, `-n 32`) | N/A | `RC=0` | All three produce identical 32/32 greedy tokens |

## Untested Scope

- **Not tested on**: Linux ROCm, NVIDIA CUDA, RDNA3 (`gfx1100`/`gfx1151`), `> 2` GPUs (including non-power-of-2 `allreduce_fallback` butterfly topologies), or a graph that places `GGML_OP_ALL_GATHER` immediately after a `PARTIAL` or delayed-partial node (covered by static code audit only).
- **Separate pre-existing issues observed during testing (out of scope)**:
  - On `Qwen4-35B-A3B` (`qwen4exp`), `llama-perplexity` with `-sm layer -ngl 20 -ncmoe 40` returns uniform-logit `PPL = 248320.0000` (and `-ngl 0` returns `nan`); this occurs without the Meta backend and is unrelated to `ggml-backend-meta.cpp`.
  - On `Qwen4-35B-A3B` with `-sm layer -ngl 20 -ncmoe 40 -c 512 -b 2048` (`n_seq=4`), `ggml-backend.cpp:1341` hits `GGML_ASSERT(backend->iface.event_record != NULL)` on the non-Meta layer-split scheduler path.

