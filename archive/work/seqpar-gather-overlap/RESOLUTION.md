# RESOLUTION — seqpar-gather-overlap (r691, 2026-12-29)

**Outcome: PROMOTED into blocks `0016` + `0019`, campaign archived.**  The campaign's original candidate 1/2
(overlapping the copy-engine gather DMA with independent compute on a comm stream) was prototyped, corrected
for a buffer-alias race, measured as a net loss, and withdrawn.  Candidate 3 produced a small bit-identical win:
a 2-rank direct-write F32 gather and a single-round gather scratch for 3+ ranks.  Both are default-on exact
mechanisms with kill switches and are now in the delivery set (release `v20-96585a55b-r691` prepared; no tag,
push, fork refresh or container publish performed in this session).

## What shipped

| mechanism | owner block (line ownership) | files | kill switch | effect |
|---|---|---|---|---|
| Direct-write F32 token-axis all-gather, **2 ranks only** | `0016` + `0019` | `ggml/src/ggml-cuda/allreduce-hip.cu`, `ggml/src/ggml-cuda/ggml-cuda.cu` | `GGML_SEQPAR_GATHER_DIRECT=0` | each rank writes its slice into its own and the peer's destination slice on the compute streams (`gfree`/`gready` events), removing the receive-scratch hop and local scratch->dst copy |
| Single-round gather receive scratch, 3+ ranks | `0019` | `ggml/src/ggml-cuda/ggml-cuda.cu` | `GGML_SEQPAR_GATHER_FULL_SCRATCH=0` | grows the gather scratch to the whole slice when `(n-1)*slice*4 <= 64 MiB` (3 devices ub4096: 24 -> 28 MiB), one round instead of two; a refused grow keeps the chunked path |

**Why `0016`/`0019`, not `0012`:** `fold-into-blocks.py`'s last-touch rule preserves every old rung's line
ownership; `allreduce-hip.cu`'s last old touching block is `0016` and `ggml-cuda.cu`'s is `0019`.  Block `0012`
still owns the seqpar graph/layer in `qwen4exp.cpp`; the comm-side lines live where the later edits already are.
No block was added, renumbered or retired.

**Direct-write safety gate:** the direct path is taken only for `n == 2` homogeneous ranks and the F32 wire.  A
3-rank direct trial regressed ~12% and produced an SDMA1 permission page fault (journal 2026-12-29 10:39:48,
`gpucore.3276423.gpu`); 3+ ranks therefore stay on the buffered scratch path (with the single-round scratch).
The BF16 opt-in wire also stays on the buffered path.

## Measurements (interleaved, local 3x R9700 gfx1201, ROCm 10.2.0, `ROCBLAS_USE_HIPBLASLT=0`;
Flash-Next GSQ-IQ3_XXS, `-sm tensor -ncmoe 47 -ot per_layer_token_embd.*=CPU`, `MOE_EXPERT_HEATMAP=load`)

| arm | p8192 2dev | p31500 2dev | p8192 3dev | p31500 3dev |
|---|---:|---:|---:|---:|
| buffered (`DIRECT=0`, `FULL_SCRATCH=0`) | 2546.85 / 2575.25 / 2605.47 | 2605.87 | 2729.00 / 2737.42 | 2705.09 |
| **default** | **2573.94 / 2601.53 / 2630.74** (+1.0%) | **2622.99** (+0.7%) | **2755.77 / 2761.63** (+0.9%) | **2718.34** (+0.5%) |

Qwen4-35B-A3B UD-Q4_K_XL 2dev p8192 (`-b/-ub 2048`): 4918.47 / 5183.03 -> 5060.33 / 5271.16 (+2.9% / +1.7%).
Flash-Next 2dev `tg128`: 66.74 -> 66.94 t/s (flat).

## Refuted: comm-stream overlap (candidates 1/2)

Prototype: split a post-gather meta subgraph into an independent prefix (shared-expert FFN) and the dependent
remainder, run the gather on a per-rank comm stream with producer/consumer events.  Findings:
* a prefix must stop at the first node whose output buffer aliases the gather source/destination (the graph
  allocator recycles a dead gather source -- observed on a PLE key/value prefix); without that it races;
* the per-gather cross-stream event handoff itself costs ~4% of prefill (same-stream control matches baseline;
  ~1 ms per async gather, host API only ~25 us), while hideable shared-expert compute is only ~0.8-1.0%;
* net -2.5 to -3.5%.  Code was removed before promotion.

## Gates and records (final tree `1359f80812c4031c73dd35a1143ca085b7c787fe`, derived tip `e1581863d`)

* `scripts/gate-seqpar.sh` **PASS** (`gate-seqpar-2026-12-29.log`; now also requires the r691 direct-write census
  line in arm 4): OFF identity -0.000000 / 99.990%, default exact F32 -0.000000 / 99.990%, BF16 wire ==
  round-only control 0.012590 / 96.637%, ON text == OFF `c2179b4c31a2`, inertness/floor/relaxed-tensor PASS,
  GPU faults clean.
* Greedy text identical OFF / `DIRECT=0` / default on Qwen4-35B-A3B (2 and 3 devices) and Flash-Next (2 and 3
  devices); 3-device arm exercises the full-scratch buffered path.
* `scripts/check-shlib-symbols.sh` 16/16.
* Full delivery validation and release gates are recorded in `WORKLOG.md` 261229.017 and `patches/README.md`
  261229.017 (amendment entry).

## Remaining gap

The ~3% left from the A5 exact-wire/F32 link cost is the SDMA byte ceiling; removing it exactly needs a
model/weight-layout change that would break bit-identity to `LLAMA_SEQPAR=0`.  No further work is planned here.
