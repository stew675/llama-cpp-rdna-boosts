# seqpar-gather-overlap — close the exact F32 gather wire's ~4 % link cost

**Status: OPEN scoping note (opened 2026-12-19, A5 follow-up).  Nothing in `patches/`, no block proposed, no
TODO handle yet (a TODO row needs the maintainer's approval first).**  This is a plan for a campaign in its own
right, not a delivery change.

## What this is

A5 (`LLAMA_SEQPAR`, sequence-parallel prefill) ships with the **exact F32 gather wire** as its default: the
gathered `hc_mixed` activation is bit-identical to `LLAMA_SEQPAR=0` (mean KLD 0.000000 / same-top-p
99.961-100.000 % across the r569 matrix; `RESOLUTION-A5.md`).  On the r568 box the F32 wire was **+8.1 % over
OFF** (p31500, ub4096, 2 devices) but **~3.8-4.3 % below the lossy BF16 wire** (`LLAMA_SEQPAR_GATHER_BF16=1`,
opt-in A/B only).  The gap is not a kernel-quality problem: it is the extra 2 bytes/element crossing PCIe on
the gather wire, and the campaign is to recover it **without restoring rounding** — the F32 wire stays exact
and the shipped default.

## The measured shape of the gap

Flash-Next (`48` layers, `n_embd = 2560`, `hc = 4`) builds **96 `all_gather` nodes per ubatch** (2 per layer:
the `hc_mixed` input to attention and to FFN/MoE).  Each gathers `[2560, T]` F32; rank *r* sends its `T/n`
slice:

* at `-ub 4096` with `n = 2`: `96 x 2048 x 2560 x 4 B ~= 2.0 GiB` per rank per ubatch (BF16 sends half);
* at `p8192` the F32->BF16 delta is ~2.0 GiB/rank and the measured time delta is ~130 ms -> **~16 GB/s**;
* a raw `hipMemcpyPeerAsync` microbenchmark on this box (`~/a5-probe/p2pbench.cpp`) reads **~14 GB/s
  one-way** and **~27 GB/s aggregate bidirectional** — the copy-engine gather already runs at the SDMA
  peer-copy ceiling for this topology (PCIe 5.0 x16 links, no xGMI/NVLink available on these consumer cards;
  `rocBLAS_USE_HIPBLASLT=0` / `MOE_EXPERT_HEATMAP=load` pinned);
* so **the whole ~4 % is link time**: F32 gather ~8 % of prefill, BF16 ~4 %.  No wire representation trick can
  make 32-bit activation bits cross in 16 bits (the BF16 arm's 0.012732 KLD at the gate point proves the
  values are not bf16-representable); exact transmission needs 4 B/elem or lossless compression the copy
  engine cannot do.

## Why this might be recoverable exactly

The GPU is busy while the copy engine is mostly idle (link ~8 % of prefill), and today the collective runs
**on each rank's compute stream**, in the meta backend's serial order:

```
launch subgraph i on every rank  ->  all_gather (peer copies on the compute stream)  ->  launch subgraph i+1
```

so the gather both waits behind the producing compute and blocks the consuming compute.  There is independent
work at the FFN boundary: `build_layer_ffn` builds the **shared expert** (`ffn_up_shexp` / `ffn_gate_shexp` /
`ffn_down_shexp`, plus its `ffn_gate_inp_shexp` gate) on the device-local `cur`, while the gather produces the
`cur_full` the router + routed MoE read.  The shared expert does not depend on the gather (the gate now runs on
the full token count with a dispatch hint, not on `cur_full`).  A scheduling change that lets that independent
compute run while the copy engine transfers the gather — on a second stream with events, or by splitting the
subgraph so the independent ops are launched before/around the gather — hides link time behind compute
without touching a single value.  If the overlap works, F32 can approach or beat today's BF16 time (BF16 is
exposed to the same critical-path serialisation at half the bytes).

## Entry points / files

* `src/models/qwen4exp.cpp` — graph build: the two `sp_gather(cur, sp_wire)` sites (before attention and at
  `build_layer_ffn`), `build_layer_ffn`'s shared expert (`ffn_shexp`, `shared_gate`), `sp_scatter` nodes; the
  block-0012 A5 design.  The build already orders `ffn_shexp` before the MoE (`LLAMA_SHEXP_FIRST`).
* `ggml/src/ggml-backend-meta.cpp` — the meta backend's graph split and collective placement:
  `all_gather_token_axis`, `reduce_scatter`, `gather_nodes` / `scatter_nodes`, the subgraph launch loop
  (`ggml_backend_meta_graph_compute`, around line 5390-5470), backend streams and events.  The gather is
  issued after a subgraph's launches and before the next subgraph's.
* `ggml/src/ggml-cuda/ggml-cuda.cu` — `ggml_backend_cuda_comm_all_gather_tensor` (decline rules, scratch
  reserve, tensor->raw translation, **uses the compute stream**) and
  `ggml_backend_cuda_comm_reduce_scatter_tensor`.
* `ggml/src/ggml-cuda/allreduce-hip.cu` — `ggml_cuda_ar_ce_all_gather_raw` (the F32 verbatim gather:
  own-slice local D2D copy, chunk rounds through the per-peer receive region, events `gsend`/`gdone`) and the
  BF16-wire arm (`ggml_cuda_ar_ce_all_gather_bf16`) for comparison.

## Constraints (must hold for any implementation)

* **No rounding, no BF16 wire default.** The exact F32 wire is the shipped default (A5).  The opt-in BF16 arm
  and `GGML_SEQPAR_GATHER_ROUND=1` stay as A/B controls.
* **Bit-identical logits vs `LLAMA_SEQPAR=0`** on every gated point (gate-seqpar default arm and the A5
  matrix: 2 devices ub512..4096, 3 devices, auto/ce, relaxed-tensor, Flash-Next and Qwen4 models).  Keep
  `LLAMA_SEQPAR=0` bit-identical to the release baseline.
* **Do not split GEMM widths ad hoc.** Token-chunking a GEMM to pipeline it changes the M dimension and the
  arithmetic family (A5's Qwen4 divergence was a token-count dispatch floor); if chunking is ever proposed
  its GEMM must be proved width-invariant or must carry the full-token dispatch hint (the r569
  `ggml_mul_mat_set_full_tokens` mechanism).  Keeping full tensor shapes and overlapping independent compute
  is the safe direction.
* **Collective protocol safety** (both directions, 2+ ranks, auto/ce chains, mixed-domain module path):
  never write into another rank's compute buffer without receiver ordering; keep scratch budgets
  (`GGML_CUDA_AR_CE_SCRATCH_MIB`), peer access opt-in, and copy-engine event ordering intact; no graphics/
  driver assumptions beyond the existing streams.
* **Gates:** `scripts/gate-seqpar.sh`, `scripts/gate-prefill-logits.sh` (gate point + canonical + A5
  matrix), `check-gpu-faults.sh`, `scripts/gate-q8ce-single.sh` / module checks if `allreduce-hip.cu` or the
  comm path is touched, whole-set build and `validate-set.sh`.
* **Performance protocol:** `llama-bench -p 8192 / -p 31500 -n 0 -b 4096 -ub 4096` interleaved rounds, never
  parallel, boxes idle; `OFF` / `F32` / `BF16` at 2 and 3 devices, `GGML_CUDA_ALLREDUCE=auto` and `ce`;
  `llama-batched-bench -npl 1,4,8`; MTP arm if reachable.  Report honestly, never trade exactness back for
  the 4 %.

## Candidate approaches (in order)

1. **Overlap the gather DMA with independent compute (the main line).**  Use a dedicated copy/comm stream
   (events from the producer compute stream, release event waited by the consumer stream) and arrange for
   the independent shared-expert subgraph to execute on the compute stream while the gather runs on the
   copy stream.  The simplest oracle: time the gather and the shared-expert segment separately; a green
   result is exactness unchanged and F32 p8192/p31500 time within noise of the BF16 wire (gap closed), with
   no change on `LLAMA_SEQPAR=0`.
2. **Subgraph-order / multi-stream scheduling in the meta backend** so that the gather is issued as early as
   its source is ready and any independent local ops after it are not serialised behind it.  Note the
   current meta launch loop issues every rank's `graph_compute_async` then calls the gather then launches the
   next subgraph; the per-device stream is also the comm stream, so the copy is ordered after all prior
   compute on that stream.  A per-device comm stream with producer/consumer events is the minimal change.
3. **Copy-engine micro-efficiency (partial, ~1-2 %).**  Direct peer write into the destination slice guarded
   by a receiver event (removes the scratch->dst D2D pass), fewer event round-trips, chunk sizing (at ub4096
   the F32 chunk is already one round with the current 20 MiB scratch).  `GGML_CUDA_AR_CE_PEER=1` was sampled
   at +1.9 % on p8192 (non-interleaved) but is **not** taken as a default: r165 records that enabling peer
   access costs the host submission path in decode (TODO #109), and this campaign is about not paying a
   decode trade for a prefill wire win.  (Item 2 of the A5 follow-up was declined for that reason.)
4. **Structural byte reduction (explore alongside 1-3, documented here per the maintainer's direction).**
   * The gather is already at the narrowest tensor: `hc_mixed` is `n_embd = 2560` wide, before attention qkv
     (`18432`) and FFN (`n_ff`/MoE experts); gathering earlier (`res_hc`, `hc*n_embd = 10240`) is 4x wider,
     and gathering after a projection is wider or needs weight replication / all-to-all of a wider tensor.
   * The reduce-scatter direction is already bf16 in the copy-engine exchange (same rounding as the OFF
     all-reduce, so not a divergence source); the gather wire is the only F32 link cost.
   * Exact compression of the F32 activations is impossible in hardware (full mantissas, copy engine); a
     narrower *exact* representation would have to be a model-level change (e.g., reducing the number of
     cross-rank gathers, or restructuring which tensors are feature- vs token-split), which changes weights
     layout or graph numerics and is not a wire-level trick.
   * Per-site / per-gather higher-precision selection was explored in A5 (Item 3) and does not help these
     models: BF16 only on the attention gathers reads 0.012924 KLD, only on the FFN gathers 0.012326, both
     0.012732 (vs OFF), because every gathered `hc_mixed` feeds at least one quantized-weight GEMM whose
     src1 quantization is not bf16-equivalent.  It would only pay on a model whose consumers all convert
     src1 to bf16; no shipped qwen4exp quant file is one.
   * Consumer RDNA cards have no xGMI/NVLink transport (Item 5): the PCIe copy-engine rate is the physical
     ceiling, so the byte count can only be hidden behind compute, not made faster by a link change.

## Exit criteria / next steps

* Start by measuring the gather time vs shared-expert compute time per layer (census or a small timing
  instrument in `allreduce-hip.cu` / meta scheduler), then implement the minimal comm-stream + event overlap
  on the FFN gather and test exactness + throughput at p8192 / p31500 (2 and 3 devices, auto and ce).
* Only if (1) cannot hide enough: look at whether a larger independent compute region (e.g., moving the
  shared-expert FFN into the overlap window) is safe and whether `LLAMA_SHEXP_FIRST` ordering interacts.
* Do not start until the A5 release is signed off; this campaign is wip-only and touches no delivery patch
  until its own validated win and a maintainer-approved block amendment.  Open a TODO handle only after the
  maintainer approves one.
