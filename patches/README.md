# The delivery patches — what each block contains

**This file is the per-block reference**, one section per patch block: what it contains (the translation units and
files it adds, with their size), what each piece does, the knobs its code reads, the invariants that constrain it,
and the gate that verifies it.  It is **not** a changelog: the dated release record is
[`../WORKLOG.md`](../WORKLOG.md), the apply order and the verification contract is [`../MANIFESTS.md`](../MANIFESTS.md),
provenance and the drift policy is [`../BASELINE.md`](../BASELINE.md), every environment variable is catalogued in
[`../ENVIRONMENT.md`](../ENVIRONMENT.md) (end-user) and [`../DIAGNOSTIC.md`](../DIAGNOSTIC.md) (switches, A/B arms,
diagnostics — same section numbers), and the rulebook behind the purity notes is
[`../GREEDY-PURITY.md`](../GREEDY-PURITY.md).  The per-feature notes and the amendment history of the r382
numbering, which this file used to carry inline, are preserved in
[`../archive/docs/patch-notes-history.md`](../archive/docs/patch-notes-history.md).

## How the set is built

**A block is a LAYER** (the maintainer's decision, 2026-11-29; `archive/work/patch-restructure/LAYER-MAP.md` §7).  Block `N`
is the *n*-th layer of the delivery: its label names the **highest-level feature it carries**, and its content is
that layer plus whatever foundational infrastructure that feature needs.  Two consequences a reader must know:

* **A block is not a feature grouping.**  The r382 set grouped by feature; the layer set does not, so a feature's
  code can be spread over a foundation block and the block that owns the feature (the index's provenance column
  says which r382 blocks each layer absorbed, in measured line share).
* **A block's commit is a set of added LINES, not a set of files.**  One TU may receive hunks from several blocks
  (block `0012` alone touches 162 files), so ownership is per line — the re-cut's instrument is
  `archive/work/patch-restructure/INVENTORY-tools/`, and the property it guarantees is checked by
  `scripts/check-block-closure.py` (`validate-set.sh` check 11, ratcheted; `BLOCK_CLOSURE_STRICT=1` is the
  acceptance form and the r383 set reads **0**).

**Since r439 the line ownership is RE-CUT** (`TODO` #422, option (b); `scripts/recut-chain.py`, `WORKLOG.md`
261206.001): the repair moves individual LINES between blocks so that every block rung's tree parses, so a block no
longer carries exactly the lines it carried between r383 and r438.  **The content is unchanged** -- the applied set's
tree is byte-identical -- and each move is a decision row in [`FILE-SET-RETIREMENTS.tsv`](FILE-SET-RETIREMENTS.tsv)
(124 rows for the r438 -> r439 transition, naming where every moved line went).  The rung syntax gate is
`scripts/check-block-syntax.py` (ratchet **76**, was 422; the r629 re-base read **74** and the r656 NemoChonk promotion re-cut reads **73**) and the blocks' closure reads **17** inversions against a ratchet of 32 (9 at r655; the r656 re-cut's ownership changes add 8 pre-existing delivery-name inversions, all listed by `scripts/check-block-closure.py`, none a new NemoChonk symbol -- ratchet left at 32 per policy).

The blocks are applied in filename order: the 20 official `0000`-`0019`, then the temporary `0300`.  **There are
no optional artifacts at r535** — `0100` was promoted to official block `0019` and archived at
`../archive/work/two-lane-prefill/`; `optional/` is empty (see [`../optional/README.md`](../optional/README.md)).
(Optional `0101`, the mixed K/V cache types, was folded into block `0004` at r513 with its pair list unchanged.)

## Apply

```bash
git clone https://github.com/ggml-org/llama.cpp && cd llama.cpp
git checkout "$(jq -r .base /path/to/rdna-boosts/release.json)"
bash /path/to/rdna-boosts/scripts/apply-all.sh .                    # branch rdna-boosts, 21 commits
bash /path/to/rdna-boosts/scripts/apply-all.sh --include-optional . # + a [y/N] per optional 01xx artifact (none today)
```

All blocks with **`git am`**, in order.  `git apply` on the concatenated series silently drops hunks; the manual
equivalent is `git am patches/00[0-9][0-9]-*.patch patches/03[0-9][0-9]-*.patch`.  `apply-all.sh` asserts the applied
tree equals `release.json.tree` on the strict path.  `beta/` is empty at r420 (the two-arm server is frozen in
`archive/work/prefill-decode-arms/artifact-r382/` and is never applied — its campaign is
`wip/prefill-decode-arms-v2/`; the Qwen4 candidate was promoted to `0301`).

### 261228.035 amendment (r686, `nemochonk-followup/` W2 promotion): top-k filter sample/gather tuning, uint4 concat_cont, balanced indexer concat tree, and HC-norm / ffn-act F32-store elision folded into existing blocks

**What it carries.**  The seven `archive/work/nemochonk-followup/patches/0001`-`0007` WIP candidates were squashed
into the existing layer blocks `0007`, `0011`, `0012` and `0016` -- no block added, renumbered or retired, and no
CLI option or default changed.  The six changes (with 6B): `ffn_act_f32` F32-store elision when the BF16 producer
copy written in the same kernel serves the only reader (existing `GGML_CUDA_FFN_ACT_BF16_PRODUCER`, extended); the
coalesced warp-block `top_k_filter_sample` with a 4x correlated margin (`GGML_CUDA_TOP_K_FILTER_COALESCED=0` restores
the strided pairs), the 8-blocks/row `top_k_filter_gather` grid (`GGML_CUDA_TOP_K_FILTER_BLOCKS=64` restores 64), and
the aligned float4 gather path (`GGML_CUDA_TOP_K_FILTER_GATHER_VEC=0` restores the scalar gather); the balanced
pairwise indexer part-list concat tree (`LLAMA_NEMOCHONK_INDEXER_CONCAT_TREE=0` restores the linear chain); the
uint4 `concat_cont` dim0/dim1 fast path for contiguous 4-byte elements (`GGML_CUDA_CONCAT_CONT_VEC=0` restores the
scalar copy); and the `nmx_hc_read_norm_prefill_f32` F32 store elision when every consumer of the MUL is a
`MUL_MAT` served by the cuBLAS/rocBLAS BF16 `bf16_src1_cache` (`GGML_CUDA_HC_NORM_BF16_ELIDE_F32=0` restores it),
gated by the new `ggml_cuda_mul_mat_uses_bf16_src1_cache()` predicate in `mm.cu`/`mm.cuh` (mirrors the dispatch to
`ggml_cuda_mul_mat_cublas` with compute type BF16; returns false on the MMB BF16 dense path taken under
`ROCBLAS_USE_HIPBLASLT=0`, so the elision fires only with hipBLASLt on).  New censuses:
`GGML_CUDA_TOP_K_FILTER_CENSUS`, `GGML_CUDA_CONCAT_CONT_CENSUS`, the extended `LLAMA_NC_TP_CENSUS`
(`NemoChonk indexer concat: tree=<0|1> parts=<N>`) and the extended `LLAMA_NEMOCHONK_STEP6_CENSUS`
(`NEMOCHONK_STEP6_PREFILL_NORM ... elide_f32=<N>`, `NEMOCHONK_STEP6 ffn_act_bf16_elide_f32 k=<N>`).  The promotion
fold also fixed two census dedup bugs found in flight: the concat-tree and ffn-act-elide one-shot `static bool
logged` flags were consumed by the `--fit` probe's graph build, so they now key on the changed shape (`tokens`,
`parts`, `tree`) / `k`.

**Fold placement (per file, into the last r685 block that touches it; `fold-into-blocks.py`, exact final tree).**
* `0007` `ggml/src/ggml-cuda/concat.cu`, `ggml/src/ggml-cuda/top-k.cu`, `ggml/src/ggml-cuda/unary.cu`,
  `ggml/src/ggml-cuda/unary.cuh`
* `0011` `ggml/src/ggml-cuda/mm.cuh`
* `0012` `ggml/src/ggml-cuda/mm.cu`, `ggml/src/ggml-cuda/norm.cu`, `src/models/nemochonk.cpp`
* `0016` `ggml/src/ggml-cuda/ggml-cuda-try-fuse.cu`

The fold preserves the exact r685 rung ownership for every untouched line and file: rung reconciliation 0
unexplained / 0 moved / 8 new envs, block syntax stays 73 (ratchet 76), closure stays 17 (ratchet 32), whitespace
clean, hub churn 2 code headers (`mm.cuh` 4 tokens added) as in r685.

**Numeric / gates / records.**  All six are `exact`: ctx 16384 chunks 1 ub 1024 q8_0 1 GPU pinned vs the three
top-k switches off **0.000000 / 100.000 %** (base PPL 3.6965, identical logits sha256 `70f4b7f5…`), vs all seven W2
switches off **0.000000 / 100.000 %** (same sha256), and vs `GGML_CUDA_TOP_K_FILTER=0` **0.000000 / 100.000 %**
(base PPL 3.6965); pinned 32K/131K Q8_K_XL anchors default == all-off (`a72574d9fb01` / `8b1fde871b3a`).  Censuses
prove every switch: `top_k_filter sample: coalesced=1 blocks=8 gather_vec=1` vs off `0/64/0`; `indexer concat:
tree=1 parts=16` vs off `tree=0`; `concat_cont vec: dim=0/1 elem=4` vs off absent; unpinned (hipBLASLt on)
`elide_f32=256` of `write_read_norm=284 read_norm=116 bf16_writes=400` and `ffn_act_bf16_elide_f32` fired, both
0/absent under the switches.  Gates on the final tree `018ea339f5ad3ca5cbe64a345e356daf2dcb45a5` (derived tip
`8ae973615`, release `v20-96585a55b-r686`): `validate-set.sh` PASS; gate 91 `gate-nemochonk-decode.sh` PASS; gate 93
`gate-nemochonk-prefill.sh` PASS (single-GPU arms + W2 censuses; 2-device tensor arms SKIP on the 1-GPU box);
`gate-prefill-logits.sh` PASS (canonical 0.000017 / 99.922 %, decode-width `--ub 1` 0.000518 / 98.925 %, three
exact points 0.000000 / 100.000 %); `gate-host-pool.sh` 64/64 (`83d058e8af9c`); `gate-moe-residency-repro.sh` PASS
(`86b796d314e3`); `gate-moe-devremap-partial.sh` PASS (25 checks, `16c01822b96f`); `check-shlib-symbols.sh` 16/16;
`check-gen-docs.sh` OK; `check-credit.sh` OK; coherence Qwen3.5-4B Q8_0 `111 chars sha=7e6229b260f6`.  Measured:
top-k trio -357 ms @131K (-28 %) / -22.7 ms @32K (-19 %); indexer concat -66 % @131K / -64 % @32K; HC norm -200 ms
@131K (-9.2 %) / -43.6 ms @32K (-8 %); 6B -98 ms @131K / -24.6 ms @32K; paired `llama-bench` production shape
pp32768 +3.14 % / +2.77 %, pp131072 +3.16 %.  `DIAGNOSTIC.md`/`ENVIRONMENT.md` §77, `INVARIANTS.md` r686,
`GREEDY-PURITY.md` §142, `WORKLOG.md` 261228.035 + 261229.001, campaign archived at
`archive/work/nemochonk-followup/` with `RESOLUTION.md`.

### 261228.031 amendment (r685, `wip/bf16-activation-perf/` promotion): BF16 activation fast paths, native BF16 result stores, BF16-stream fusions and the `MUL_MAT_ID` sync gate folded into existing blocks

**What it carries.**  The `bf16-activation-perf` campaign (13 backup patches; maintained on a local branch
from the r684 tree) was folded into the existing layer blocks `0000`, `0003`, `0006`, `0007`, `0010`, `0011`,
`0012`, `0014`, `0016` and `0019` -- no block added, renumbered or retired, and no CLI option or default changed.
The campaign implements the delivery side of upstream's opt-in `--act-type bf16` / `LLAMA_ARG_ACT_TYPE=bf16`
path (the default remains F32, unchanged): native BF16 matmul result stores and fusions in MMVQ/MMVF/MMQ/MMQ-MoE,
BF16 GDN decode/prefill paths (direct BF16 q/k/v in the RDNA4 chunked kernels; `GGML_CUDA_GDN_CHUNKED_BF16_CVT=1`
forces the old conversion A/B), BF16 attention-gate `MUL -> Q8_1`, F32-weight MMVF/router/topk and MMB tiny-M /
f32-split on BF16 activations, chain-exact BF16 MoE weighted-reduction and down fold
(`GGML_CUDA_MWR_BF16_DECLINE=1` is the A/B stand-down), exact INT8-WMMA routed MoE on BF16 streams, BF16-stream
HC mixer/combine and shared-expert gate folds, and the chain-exact BF16 `hc_gate_mix` fusion on the exact
IQ4_NL/Q8_0 INT8-WMMA path (`LLAMA_HC_GATEMIX_BF16=0` restores the unfused BF16 chain; BF16 hc-gate weights
`wtype 2` deliberately stay on their cuBLAS/`DSV4_HC_PRE` path because a BF16-WMMA gate is not chain-exact).
The `MUL_MAT_ID` result-sync gate fix (`ggml_cuda_mul_mat_id_needs_sync` now gates its few-row-MMQ/MMF branches
on `dst->type == GGML_TYPE_F32` like the dispatch) is included.

**Fold placement (per file, into the last r684 block that touches it; `convert.cuh` -> `0003`, the two
`mwr_fold_bf16_add_fused` users deferred to `0014` to keep closure at r684's 17).**
* `0000` `mmid.cu`
* `0003` `convert.cuh`
* `0006` `mmq-config.cuh`, `mmq-moe-kq-f16.cu`
* `0007` `fusion-predicates.cuh`, `mmvq-moe.cuh`, `topk-moe-body.inc`, `topk-moe-dev.cuh`, `topk-moe.cuh`, `unary.cu`
* `0010` `hc-mix.cuh`, `hyperconn.cuh`, `mmvf.cuh`
* `0011` `mm.cuh`, `mmid.cuh`
* `0012` `gated_delta_net.cu`, `gated_delta_net_chunked_bf16.cu`, `hc-mix.cu`, `hyperconn.cu`, `mm.cu`, `mmq.cu`, `mmvq-ksplit-body.inc`, `mmvq-moe.cu`, `norm.cu`, `topk-moe.cu`, `ggml-moe-weighted-reduction.h`
* `0014` `common-context.cuh`, `mmvq.cu`, `moe-weighted-reduction.cu`, `ggml.c`, `src/llama-graph.cpp`
* `0016` `ggml-cuda-try-fuse.cu`, `mmb.cu`, `mmq.cuh`, `mmvf.cu`, `src/models/qwen4exp.cpp`
* `0019` `ggml-cpu/ggml-cpu.cpp`, `ggml-cuda.cu`

The fold preserves the exact r684 rung ownership for every untouched line and file; the rung reconciliation is
0 unexplained / 0 moved / 17 new, block syntax stays 73 (ratchet 76), closure stays 17 (ratchet 32), whitespace
clean.  One whitespace-only line in `hc-mix.cu` (2486) was stripped in the fold, so the r685 release tree is
`0ac6a157766c866bd56583ba288fa3faea4924d6` -- the campaign tree `68f5d36a941e9de31a7c35dd5c8220807ea049e1`
with that one blank-line whitespace change (code identical).

**Numeric / gates / records.**  Default F32 canonical prefill-logit gate **0.000000 / 100.000 %**; the opt-in
BF16 candidate (`--candidate-env LLAMA_ARG_ACT_TYPE=bf16`) **0.000866 / 98.833 %** (limits 0.005 / 98.0; r675
row 0.000783 / 98.696 %), recorded on row `r675-act-type-bf16`; the new BF16 fusions are chain-exact
(`r685-bf16-activation-fusions`, identical BF16 greedy hashes across default/`LLAMA_HC_GATEMIX=0`/
`LLAMA_HC_GATEMIX_BF16=0`/`GGML_CUDA_DISABLE_FUSED_ADDMUL=1`).  `test-backend-ops -o MUL_MAT` 4126/4126 and
`-o MUL_MAT_ID` 1805/1805; F32 coherence Qwen3.5-4B Q8_0 `7e6229b260f6` on 1 GPU and 3-GPU tensor; BF16 Qwen4
Q4_K_M hashes `21760620d4ab` / `09983a97bde5` / `54c4744ca136`; MTP four-axis `none == draft-mtp` on all four
axes (prose acceptance 0.55495); server target+draft BF16 0 declines with output parity; `llama-bench` Qwen4
Q4_K_M F32 pp512 4155.87 / tg32 96.46 vs BF16 4196.89 / 97.86.  Leaves `TODO` #507 (cross-arch builds/tests on
gfx1100/gfx1151), #508 (BF16 server-MTP short-arm regression vs F32) and #509 (BF16-weight HC gates stay on
cuBLAS/`DSV4_HC_PRE`).  `DIAGNOSTIC.md`/`ENVIRONMENT.md` §76, `INVARIANTS.md` r685, `GREEDY-PURITY.md` §141,
`WORKLOG.md` 261228.031/032, campaign archived at `archive/work/bf16-activation-perf/` with `RESOLUTION.md`.

### 261228.016 amendment (r684, contributor PR #682, register @briansp2020): NemoChonk prefill top-k filter, derived-mask indexer + token slices, bitmap sparse lists, query-head tensor split, Q8_0 prefill WMMA indexer and 8-head sparse-tile threshold (`0000` + `0001` + `0004` + `0007` + `0012` + `0016`)

**What it carries.**  Seven patches from PR #682 folded into existing layer blocks (no block added, renumbered or
retired; no new CLI option or default):

* **Block `0007`** (`ggml/src/ggml-cuda/top-k.cu`): `top_k_filter_sample_rank`/`top_k_filter_cuda` — for long rows
  (>= 16384 columns, `GGML_CUDA_TOP_K_FILTER=0` off) sample 4096 columns for a threshold, read each row once to
  gather candidates above it (cap 8192), select exactly among them, and fall back to the 5-pass radix selector when
  the sample is too high or too low.  Exact (`r684-topk-filter`, 0.000000 / 100.000 %, ctx 16384 q8_0).
* **Block `0000`** (`ggml/include/ggml-ext.h`, `ggml/src/ggml.c`, `ggml/src/ggml-backend-meta.cpp`): the derived-mask
  op-param API and the `TOKEN_SCATTER` split state for per-token indexer slices.  **Block `0001`**
  (`ggml/src/ggml-cpu/ggml-cpu.cpp`): the CPU derived-mask path.  **Block `0004`** (`fattn-common.cuh`, `fattn.cu`):
  the sparse-list build from the cell positions/visible ranges, with the shared-memory bitmap up to 262144 cells (40
  KiB; deeper contexts use a pool-scratch byte plane), preserving the dense/1A accumulation order (exact; `fah`
  sparse-lists harness 36/36 identical hashes).
* **Block `0012`** (`fattn.cu` STEP 1B comment, `lightning-indexer.cu`, `llama-kv-region.cpp`, `llama-model.cpp`,
  `src/models/nemochonk.cpp`): the dense derived-mask prefill indexer + per-device <= 512-token slices
  (`LLAMA_NC_TP_INDEXER=0` = every device scores all tokens; exact, ctx 8192 and ctx 2048 0.000000 / 100.000 % vs
  `LLAMA_NEMOCHONK_DERIVED_MASK=0`/`LLAMA_NC_TP_INDEXER=0`), the Q8_0 WMMA indexer in prefill where the dense
  derived-mask indexer scores in slices (`GGML_CUDA_LIGHTNING_INDEXER4_Q8=0`, family-switch 0.001197 / 98.095 %),
  the query-head tensor-split attention (`llama_nc_attn_split`, `LLAMA_NC_TP_ATTN=0`, mirrors K/V and their caches,
  splits 16 query heads in groups of 8; family-switch 0.001271 / 98.120 %), the model-keyed `LLAMA_NC_TP_CENSUS`
  attention diagnostic and per-shape derived prefill indexer census, and the `llama-kv-region.cpp` window warning
  naming NemoChonk with `LLAMA_NC_TP_ATTN`.
* **Block `0016`** (`ggml/src/ggml-cuda/fattn.cu`): the RDNA4 Q8_0 sparse-tile `gqa_min` lowered from 12 to 8 when
  `K->ne[3] == 1`, gated on `GGML_CUDA_FA_TILE_Q8_SPARSE` (`=0` restores both the pre-r680 route and the pre-r684
  12-head threshold).  Family-switch 0.001019 / 98.502 % at ctx 3072 q8_0 (`-ub 8` vs control `-ub 4`).
* **Numeric / gates / records.**  Six rows in `scripts/numeric-defaults.tsv` (three exact — `r684-topk-filter`,
  `r684-sparse-list-bitmap`, `r684-derived-mask-tp-indexer` — three family-switch — `r684-nc-tp-attn`,
  `r684-q8-wmma-indexer-prefill`, `r684-q8-sparse-tile-gqa8`), `GREEDY-PURITY.md` §140, `DIAGNOSTIC.md` /
  `ENVIRONMENT.md` §75 (extended §73), `INVARIANTS.md` r684, new gate 93 `scripts/gate-nemochonk-prefill.sh`,
  `CONTRIBUTORS.md` PR #682, `benchmarks/2026-12-28-pr682-nemochonk-prefill.md`, archive
  `archive/work/pr-682-nemochonk-prefill-r680/` with `RESOLUTION.md`; release-tree validation in `WORKLOG.md`
  261228.016/017.

### 261228.014 amendment (r683, contributor PR #681, register @briansp2020): the NemoChonk prefill top-k list is handed to FLASH_ATTN_EXT only where a kernel reads it (`0012`)

**What it carries.**  `llm_graph_context::build_attn` (`src/llama-graph.cpp`, block `0012`) took the direct
sparse top-k branch (`LLAMA_NEMOCHONK_SPARSE_ATTN=3`, default) for every prefill-width batch (`n_tokens > 8`) and
handed `top_k` to `FLASH_ATTN_EXT` without building a top-k mask.  Only the RDNA4 head-256 sparse MMA kernel
consumes that list (and only from `n_kv >= max(4096, 2*n_top)`, GQA ratio a multiple of 8, prefill width, no
ALiBi/softcap); any other kernel ignores `src[GGML_FA_EXT_SRC_SPARSE_TOPK]` and attends to every visible cell.
Every longer prompt therefore lost the top-2048 selection in its 2049..4095-cell ubatch passes (with `-ub 1024`),
and non-RDNA4 GPUs lost it at every depth above `top_k`.  The branch now requires the sparse kernel's own
eligibility via a new `llama_dev_all_rdna4()` helper (all devices of a meta layer, not `llama_hint_device_rdna4`'s
any), including mask shape, `cparams.flash_attn`, `cparams.offload_kqv`, no ALiBi/softcap, head size 256 and
`n_kv >= max(4096, 2*n_top)`; every other shape builds the dense top-k mask instead.  The CDNA/NVIDIA MMA and HIP
tile sparse paths also read the list when they run, but their eligibility is not mirrored here (conservative and
unvalidated on those paths).  No block added, renumbered or retired; no new env var, option, `#define` or default.

**Numeric / validation.**  `r683-nemochonk-sparse-short-prefill` family-switch: Nano UD-Q4_K_XL 2x R9700
`-sm tensor` q8_0 `-ub 1024` `--ctx 3584 --chunks 5` against the dense top-k mask
(`LLAMA_NEMOCHONK_SPARSE_ATTN=0`): pre-fix **0.001356 / 98.392 %**, fixed **0.000000 / 99.978 %** (base PPL
5.3633, control PPL 5.3683; same-kernel `-ub 512` control 0.001681 / 98.314 %).  Gate 91 gained the single-GPU
`-ncmoe 40 -lme mirror` short-prefill arm (tight thresholds 0.0005 / 99.5 %): pre-fix 0.001276 / 98.437 %,
fixed 0.000000 / 100.000 %.  See `INVARIANTS.md` r683, `benchmarks/2026-12-28-pr681-nemochonk-short-prefill.md`,
`WORKLOG.md` 261228.014 and `archive/work/pr-681-nemochonk-short-prompt-topk-r680/RESOLUTION.md`.

### 261228.010 amendment (r681, `TODO` #506 closure): the BF16 cuBLAS temp-output path divides the C batch stride by the actual C element size (`0012`)

**What it carries.**  `ggml_cuda_mul_mat_cublas_impl` (`ggml/src/ggml-cuda/mm.cu`, block `0012`) halves
`nbd2`/`nbd3` for the BF16/F16 `dst_temp` output when `prefer_f32_output` is false (RDNA3, RDNA3_5, RDNA4_M,
CDNA), but the upstream src0-broadcast-across-dim-3 `cublasGemmStridedBatchedEx` branch still computed
`stride_c = nbd2 / ggml_type_size(dst->type)` -- dividing the already BF16-scaled byte stride by dst's F32
size 4.  On gfx1100/gfx1151 that gave half the C batch stride, so `type_a=bf16,type_b=f32,m=1,n=37,k=4,
bs=[8,1],nr=[1,3]` (the upstream PR #35989 regression case) left half of each batch unwritten (`ERR ~2.1`,
run-to-run variation).  The stride now divides `nbd2` by the element size of the C type actually passed to
cuBLAS (`sizeof(float)` for the direct F32 path, `sizeof(cuda_t)` for the temp).  RDNA4's
`prefer_f32_output` path was already correct (`c_ts == 4 == sizeof(dst->type)`), so its arithmetic is
unchanged.  No block, option, env var, define or default moved.

**Validation.**  `test-backend-ops test -b ROCm0 -o MUL_MAT` on gfx1100 (`fingon`) **4126/4126** (was 4125/4126
with the single BF16 failure; the failing case also reproduced on gfx1151 `halo` pre-fix at `ERR ~2.6` and the
targeted case passes fixed; gfx1201 (`soar`) already passed pre-fix and is unchanged);
`GGML_CUDA_CUBLAS_COMPUTE_TYPE=bf16` and default pass the case, `=f32` passes as control; coherence Qwen3.5-9B
Q8_0 `116 chars sha=0fcee4c7c9cb`; whole-set `all` build rc 0; `validate-set.sh` PASS; canonical KLD
**0.000000 / 100.000 %** (gfx1201); `check-shlib-symbols.sh` 16/16, `check-gen-docs.sh` OK,
`check-credit.sh` 66 handles / 260 rows / 0 debt; cross-arch gfx1100/gfx1151/gfx1201 builds and the targeted
case green.  See `INVARIANTS.md` r681 and `WORKLOG.md` 261228.010/011.

### 261228.008 amendment (r680, contributor PR #679, register @briansp2020): RDNA4 4-head lightning-indexer fast kernels and Q8_0 K/V + indexer decode paths (`0000` + `0012`)

**What it carries.**  Block `0012`'s `lightning-indexer.cu` gains two RDNA4 arms replacing
`qsa_indexer_wmma16_keyreg`: `qsa_indexer_gfx12_batch` (key tiles in registers across token tiles) and
`qsa_indexer_gfx12_pack` (4 tokens x 4 heads per WMMA tile below 17 tokens), bit-identical on F16/F32 keys
(110/110 harness hashes, F16 KLD 0.000000 / 100.000 %).  `src/models/nemochonk.cpp` takes Q8_0 indexer keys on the
WMMA4 dense kernel on RDNA4 at decode/verify width (`tokens <= 8`; `GGML_CUDA_LIGHTNING_INDEXER4_Q8=0` restores the
filtered/generic path); prefill keeps the fused filtered op because the dense prefill score matrix cost +1.7 GiB
VRAM and OOM'd the 2x R9700 262144-context `-ub 2048` shape.  Block `0000`'s `fattn-tile.cuh` gives the native tile
loader an indirect-row arm (`use_rows`) and admits the Q8_0 K/V pair to the sparse tile kernel on RDNA4 at
`Q->ne[1] <= 8` (`GGML_CUDA_FA_TILE_Q8_SPARSE=0` keeps it dense); `llama-graph.cpp` routes Q8_0 decode/verify
attention through the dense top-k mask with `attn_n_kv_max = n_top` via `llama_hint_device_rdna4(model.dev_layer(il))`
and guards the `sorted_rows` reshape on the fused top-k op.  `llama_hint_device_rdna4` becomes non-static and is
declared in `llama-ext.h`; 72 new FLASH_ATTN_EXT cases cover the sparse Q8_0 decode/verify width on both cache
layouts.

**Numeric / validation.**  `r680-rdna4-indexer-kernels` exact (F16 0.000000 / 100.000 %, base PPL 7.2096);
`r680-q8-sparse-tile` family-switch (0.000569 / 99.218 %, base 7.2090 / control 7.2101; control 0.000620 / 98.779);
`r680-q8-wmma-indexer` family-switch (0.000447 / 99.072 %, base/control 7.2181; control -0.000000 / 99.951).
Decode/verify A/B (2x R9700 Nano Q8_0 KV MTP-3): 131K decode 95.8 -> 116.4 t/s, ms/step 28.14 -> 24.88; 32K
106.3 -> 111.3 t/s; prefill flat and VRAM back to baseline after the `tokens <= 8` gate.  Gate 91 PASS (37
checks), LIGHTNING_INDEXER 374/374, FLASH_ATTN_EXT 8167/8167, gate-spec-purity PASS, canonical KLD unchanged,
whole-set build/validate-set/coherence green; cross-arch builds in `WORKLOG.md` 261228.009.  See `INVARIANTS.md`
r680, `DIAGNOSTIC.md`/`ENVIRONMENT.md` §73, `benchmarks/2026-12-28-pr679-rdna4-indexer-q8-decode.md`.

### 261228.005 amendment (r679): Qwen4 `--act-type bf16` keeps QSA indexer selection F32 and routes the MTP attention gate through `build_mul_act` (`0012`)

**What it carries.**  Block `0012`'s `build_qsa_top_k` and `build_qsa_sel_no_mem` restore the F32
`qwen4exp_compute_type` scope that upstream `fa786e7e9` placed in `build_qsa_sel` (the delivery function replaced
it), so the QSA indexer keys, scores, selection and `ggml_lightning_indexer` stay F32 under BF16 graph activations;
without it the Qwen4-35B-A3B GSQ-RCO-IQ3_S server aborted at startup on `GGML_ASSERT(q->type == GGML_TYPE_F32)`.
The qwen4exp MTP graph and the no-memory attention branch now use `build_mul_act` for the attention gate product
instead of raw `ggml_mul`, because a mixed F32/BF16 `MUL` is unsupported on ROCm0 and made the draft context
decline BF16 back to F32.  Both target and draft contexts now resolve `act_type = bf16`.

**Placement / validation.**  Block `0012` only; no block, env var, option, define or default change; default F32
graph unchanged.  `scripts/validate-set.sh` PASS on the recut set (strict 21/21, tree
`4fbec3d1b25622abccd002c1efd741ed3096a3dc`); gfx1201 whole-set `all` build rc 0; the Qwen4 runme server serves
both default F32 and `--act-type bf16` arms with identical short and 4000-token greedy output, BF16 logs
`act_type = bf16` for target and draft with 0 declines and draft acceptance present.  `release.json` derived
`v20-96585a55b-r679` (`v20-96585a55b-r678` + this amendment).  See `INVARIANTS.md` r679, `WORKLOG.md` 261228.005.

### 261228.003 amendment (r678, contributor PR #678, register @briansp2020): RDNA3_0 Q4_K `x2_half` floor lowered at 8 columns only (`0007`)

**What it carries.**  `mmvq_use_x2_half()` (`ggml/src/ggml-cuda/mmvq.cu`, block `0007`) now selects the
repacked-activation `mul_mat_vec_q_ksplit_x2_half` kernel at 8 columns when `ncols * nrows >= 27000000`; at 7
columns it keeps the existing 48M `mmvq_q4k_wide_large` floor.  The contributor PR #678 proposed 27M for both 7
and 8 columns; the independent gfx1100 sweep reproduced their gains at 27M/37.7M/41.9M weights at 8 columns but
also the disclosed 7-token 8192x5120 (41.9M) regression (stock 47.49 us -> x2_half 49.57 us, +4.4 %; their
+6 %), so the lower floor was limited to 8 columns, which leaves 7-column behaviour unchanged and keeps every
8-column win.  The kernel is unchanged and bit-identical; no block added, renumbered or retired, and no new env
var, CLI option, `#define` or numeric register row.

**Measured (gfx1100 `fingon`, ROCm 10.2).**  Stock r677 vs the adapted change, >256 MB weights cycled (us per
matrix multiply, repacking included), output hashes identical at every shape: 6656x4096 (27.3M) cols 8
37.99 -> 36.21 (-4.7 %), 4096x6656 (27.3M) 35.68 -> 32.78 (-8.1 %), 6144x6144 (37.7M) 46.58 -> 41.28 (-11.4 %),
8192x5120 (41.9M) 51.75 -> 50.56 (-2.3 %); cols 7 at 27.3M-41.9M unchanged (no regression), <27M unchanged.
Glimmer 1.5 30B UD-Q4_K_XL + DFlash2 Q4_K_M `--spec-type draft-dflash2 --spec-draft-n-max 7`, q8_0 KV, 3 prompts
x 300 tokens x 2 runs: 236.3/236.1 -> 239.8/239.7, 237.0/236.9 -> 240.2/240.7, 181.2/181.3 -> 183.0/183.4 t/s
(+1.1..+1.5 %; PR +1.3 %).  `llama-batched-bench` Glimmer Q4_K_XL q8_0 `-npp 16 -ntg 32 -npl 1,4,8` default vs
`GGML_CUDA_MMVQ_X2_HALF=0`: TG 58.67/220.16/363.22 vs 58.71/220.56/334.06 t/s (B=8 +8.7 %, B=1/B=4 flat).
Prefill-logit A/B on Glimmer `--ab "GGML_CUDA_MMVQ_X2_HALF=0" --ctx 64 --chunks 4 --ub 8` pin
`ROCBLAS_USE_HIPBLASLT=0` reads **-0.000000 / 100.000 %**; canonical `gate-prefill-logits.sh` (gfx1201)
**0.000000 / 100.000 %**.

**Gate and records.**  Gate **85** `scripts/gate-rdna-verify-step.sh` PASS on gfx1201, gfx1100 and gfx1151
(W8 census, kill switch, op subsets, width probe identical hashes, DFlash2 `n_max 15` text `9c7d38614880`
identical, journal clean); gate **80** PASS on the same three; full `MUL_MAT` **4126/4126** on gfx1201 (gfx1100
4125/4126 with one pre-existing unrelated BF16 `m=1,n=37,k=4,bs=[8,1],nr=[1,3]` failure at `ERR 2.109`,
reproduced on stock r677 and filed as `TODO` #506); coherence 4B `111 chars sha=7e6229b260f6` (1 GPU and 3-GPU
tensor), gfx1100 9B `116 chars sha=0fcee4c7c9cb`, gfx1151 4B `111 chars sha=7e6229b260f6`/9B `0fcee4c7c9cb`;
whole-set builds and `validate-set.sh`/lints green.  `WORKLOG.md` 261228.003; `INVARIANTS.md` r678;
`CONTRIBUTORS.md` PR #678; `scripts/numeric-defaults.tsv` `r640-mmvq-x2-half` note; `MANIFESTS.md` gate 85;
`DIAGNOSTIC.md`/`ENVIRONMENT.md` §67; `benchmarks/2026-12-28-pr678-q4k-x2half-27m.md`; submission archived at
`archive/work/pr-678-q4k-x2half-27m-r674/`.

### 261227.039 amendment (r675, re-base `fa786e7e9` union, D602 APPROVED): union upstream `--act-type bf16` with the delivery BF16 activation switches and guard the corner cases (`0012`)

**What it carries.**  The re-cut at upstream `fa786e7e9` (`llama : opt-in BF16 activations (--act-type bf16)`, PR #33975) unions the opt-in
BF16 graph-activation capability with the delivery, keeping every delivery mechanism/default.  Block `0012` carries the resolution: the
delivery `graph_build_reserve`/`graph_reserve(..., packed_kq_mask, reserve_injection, lane)` split is kept alongside upstream's
`graph_build_reserve` probe and `resolve_act_type()`; the qwen4exp delivery graph (`build_layer_ffn(cur, il, cur_full, reduce_scatter)`,
`build_qsa_sel_no_mem`, PLE/sparse/MTP hooks) is kept with upstream's `qwen4exp_compute_type`/`to_type`, BF16 conv-window cast and
logits-F32 head around it; qwen35/qwen35moe keep the delivery MTP logits block with upstream's logits-F32 setting; the delivery conv-window
path gets upstream's BF16 cast.  Default/off path remains F32 (canonical KLD 0.000000 / 100.000 %, coherence `111 chars
sha=7e6229b260f6` 1-GPU and 3-GPU tensor).

**Corner-case cleanup.**  `resolve_act_type()` no longer declines tensor-like splits: `-sm tensor` and `-sm relaxed-tensor` are supported
through the Meta device's all-child `supports_op` probe.  Delivery host-resident MoE tiers (`-ncmoe`, `--host-experts`, `-lme`) and the
delivery MoE arena (`MOE_EXPERT_CACHE_MIB`, `--moe-cache-mib`) are not upstream `moe_cache_size` and stay supported (host/cached expert
matmuls take `llm_graph_f32_act()`'s F32 guard); only upstream's dormant C-API `moe_cache_size > 0` declines.  Two-lane prefill (`-tlp`),
KV window/streaming/attendance, aligned `-sm layer` and MTP/draft contexts carry the resolved type.  Clean documented WARN declines remain
for unsupported arch, LoRA, eval callbacks, un-offloaded KV, CPU layers, non-LoRA host-memory matmul weights and the upstream MoE cache.
Delivery BF16 activation knobs stay independently selected and are guarded off on BF16 operands where the kernel requires F32: MMB
BF16-dense/FP8/I8/NVFP4 predicates reject BF16 `src1`/`dst`, the BF16 producer/src1-cache paths require F32 sources, and the qwen4exp
fused `ggml_hc_mix`/`ggml_hc_combine` branches require F32 streams (falling back to upstream's BF16 unfused chain).  `GGML_CUDA_MMB_HC16`
stays opt-in OFF; the `-lv 4` `resolve_act_type:` line records the resolved type and stand-down.  `ggml_cuda_mul_mat_via_type` now yields
MMB's pool-stack caches (`ggml_cuda_mmb_yield_caches`) beside the BF16 src1 cache after its inner F32 matmul, fixing the
`Qwen3.8-27B-Q8_0` BF16 prefill `pool free OUT OF ORDER` abort.

**Placement / validation.**  No block added, renumbered, retired or merged; `--act-type` docs were already in upstream base and
`check-gen-docs.sh` passes unchanged.  Block `0012` carries the union; `patches/` and `release.json` re-cut at `fa786e7e9`
(`v20-fa786e7e9-r675`, campaign branch only, no release/tag/push).  BF16 is opt-in (`scripts/numeric-defaults.tsv` row
`r675-act-type-bf16`): canonical candidate point `--candidate-env "LLAMA_ARG_ACT_TYPE=bf16"` reads **0.000783 / 98.696 %** against the
F32 base (base PPL 5.9322).  On/off arms exit 0 on Qwen3.5-4B (dense/FA/GDN), Qwen3.6-35B-A3B (MoE, `-ncmoe`/`--moe-cache-mib`/
`--host-experts pool`), Qwen4-35B-A3B IQ4_XS (qwen4exp, 1/2-device tensor and layer, KV window, attendance pool) and Flash-Next GSQ-RCO
(2-device tensor + `-ncmoe`); `--act-type bf16` overrides `LLAMA_ARG_ACT_TYPE=f32` and the env wins over `--act-type f32`; `-tlp` with
`-ot` disabling pipeline parallelism logs `two-lane prefill enabled` under BF16.  `scan` note: `scripts/check-rung-file-sets.py` 0
unexplained, `validate-set.sh` PASS, `check-credit.sh`, `check-gen-docs.sh`, `check-shlib-symbols.sh` 16/16, `check-offline-tests.sh` PASS.
See `INVARIANTS.md` r675, `GREEDY-PURITY.md` §137, `ENVIRONMENT.md`/`DIAGNOSTIC.md` §4, `WORKLOG.md` 261227.039 and the campaign
`archive/work/upstream-rebase-261227/LEDGER.md`.

### 261227.031 amendment (r673, GitHub issue #676, register @zbldr): restore per-table routed host-weight splits on the cache-off path (`0019`)

**What it carries.**  In `ggml_backend_sched_split_graph` (block `0019`), the r664 name-based `ffn_down` split
alone merges gate and up into one larger split set.  Qwen4-35B-A3B and Flash-Next both have `n_ff < n_embd`
(Swift Swift-Qwen4-35B-A3B tables are down 110 MiB, gate 66 MiB, up 66 MiB; the old `ne[0] > ne[1]` test matched
gate/up and missed down), so on the reporter's pinned low-VRAM cache-off shape the merged split set is the wrong
trade.  When the backend's delivery expert-cache band is 0 (cache disabled/streamed) the split pass now closes a
split after every routed host-weight op (gate, up and down), restoring per-table splits; when the delivery cache
is active it keeps the r664 name-based down split (measured slightly better there), and pool-backed masters still
skip the split.  `GGML_SCHED_SPLIT_AFTER_DOWN=0` still disables all of it.  Scheduler-only, exact, no new env var,
option, `#define`, block or numeric register row.

**Measurements.**  Exact Swift model on gfx1100 with 16 GiB emulated (`gpu-ballast --leave-free 15.95`), reporter
flags; with the reporter's upstream-ClassLRU arg toggle (`MOE_EXPERT_CACHE_MIB=0`) the split log goes 8/27 ->
24/43 tables and cold 3977-token pp 1618-1631 -> 1654-1663 t/s, hit-571 pp 1027-1041 -> 1043-1056 t/s; the
reporter's ~17 % gfx1101 delta did not reproduce on gfx1100/gfx1201 (gfx1201 split arms within ~1 %), so the
mechanism is pinned and the magnitude remains theirs.  Default vs `GGML_SCHED_SPLIT_AFTER_DOWN=0` greedy text is
identical (`79 chars sha=8dbb49155be7`, exact Swift, cache-off); NemoChonk UD-Q8_K_XL numeric row still reads
`117 chars sha=77e8cc853f26` default vs switch off.  Delivery arena vs upstream ClassLRU on the low-memory shape:
explicit 1536 sustained gen 173.28 vs 173.74 t/s, auto arena (drop `--moe-cache-mib`, 1854 MiB plain fallback)
175.04, auto + `--spec-draft-mtp-vocab auto` **180.82 (+4.1 %)**; delivery prefill ~3-4 % above ClassLRU.
Recommendation delivered to the reporter: keep `-ncmoe 8 --host-experts pinned`, drop `--moe-cache-mib 1536`
(let the delivery arena auto-size) and add `--spec-draft-mtp-vocab auto`; no upstream-mixed support is added.

**Placement and validation.**  Block `0019` only (commit message carries the r673 note); no block added, renumbered
or retired.  `scripts/validate-set.sh` PASS (strict 21/21 fresh-tarball apply, tree match, whitespace OK, closure
17 within ratchet 32, block syntax 73 within 76, rung 0 unexplained, hub churn 0, credit 66 handles / 257 rows / 0
debt, numeric register 66 rows); canonical `gate-prefill-logits.sh` **0.000000 / 100.000 %** PASS; coherence
Qwen3.5-4B Q8_0 `111 chars sha=7e6229b260f6` on 1 GPU and 3-GPU `-sm tensor`; NemoChonk UD-Q8_K_XL 8K `117 chars
sha=77e8cc853f26` default == switch off; `check-gen-docs.sh`, `check-credit.sh`, `check-shlib-symbols.sh` 16/16.
Records: `WORKLOG.md` 261227.031; `INVARIANTS.md` r673;
`benchmarks/2026-12-27-issue676-pinned-split-lowmem.md`; `CONTRIBUTORS.md` issue #676; `DIAGNOSTIC.md` §70;
`scripts/numeric-defaults.tsv` `r656-nemochonk-split-after-down`.

### 261227.030 amendment (r672, contributor PR #673, register @briansp2020): RDNA4 dense NVFP4 on MMB default ON (`GGML_CUDA_MMB_NVFP4=0` restores MMQ) (`0006`)

**What it carries.**  `mmb_wtype_mask()` and `mmb_dense_tmask()` (`ggml/src/ggml-cuda/mmb.cu`, block `0006`) admit
NVFP4 to the RDNA4 masks through `mmb_nvfp4_rdna4()`, default ON with the `GGML_CUDA_MMB_NVFP4=0` kill switch.  The
routed MMB path stays RDNA3-only, so NVFP4 `MUL_MAT_ID` experts remain on MMQ; RDNA3/RDNA3_5 masks are unchanged
(their generic dense NVFP4 path stays opt-in via `GGML_CUDA_MMB_DENSE[_TYPES]`).  This is a BF16/WMMA approximate
numeric arm default ON on one arch while opt-in on another: the maintainer approved the recorded cross-arch numeric
exception on 2026-12-27 (`r672-rdna4-dense-nvfp4`, 0.000960 mean KLD / 98.990 % same-top-p on
Qwen3.8-27B-NVFP4-Q8_0, base PPL 5.4749; canonical Q8_0 gate 0.000000 / 100.000 %).  No new block, CLI option,
`#define` or `TODO.md` item; block `0006`'s commit message carries the r672 note; blocks `0007`-`0300` replayed
strictly.

**Placement and records.**  Block `0006` only.  PR #673 was merged into `main` for the formal merged-PR
acknowledgement, then folded into block `0006`; submission archived at
`archive/work/pr-673-mmb-nvfp4-dense-rdna4-r665/` with `RESOLUTION.md`.  `CONTRIBUTORS.md` PR #673 row (`register`);
`scripts/numeric-defaults.tsv` row `r672-rdna4-dense-nvfp4`; `DIAGNOSTIC.md` §10.3; `INVARIANTS.md` r672;
`GREEDY-PURITY.md` §135; `benchmarks/2026-12-27-pr673-mmb-nvfp4-dense-rdna4.md`; `WORKLOG.md` 261227.030;
patches `0000`-`0300` and `rdna-boosts-all.patch` regenerated; `release.json` derived
(`v20-9c6a37dab-r672`, tree `61062a64c3131656829d3a5fe4930b1f434de42d`, derived tip `c401ca0d3`).

**Evidence (tree `61062a64c3131656829d3a5fe4930b1f434de42d`, derived tip `c401ca0d3`, release `v20-9c6a37dab-r672`).**
`scripts/validate-set.sh` PASS; whole-set `all` build rc 0 on gfx1201, gfx1100 (`fingon`) and gfx1151 (`halo`);
`test-backend-ops -o MUL_MAT` **3796/3796**; NVFP4 prefill-logit A/B **0.000960 / 98.990 %** PASS (base PPL 5.4749,
candidate PPL 5.4758); canonical `gate-prefill-logits.sh` **0.000000 / 100.000 %**; greedy anchor Qwen3.8-27B
NVFP4-Q8_0 default == `GGML_CUDA_MMB_NVFP4=0` (`110 chars sha=da2e2d192e21`); coherence Qwen3.5-4B Q8_0 `111 chars
sha=7e6229b260f6` (1 GPU and 3-GPU `-sm tensor`), gfx1100 9B `116 chars sha=0fcee4c7c9cb`, gfx1151 4B `111 chars
sha=7e6229b260f6`; A/B on Qwen3.8-27B-NVFP4-Q8_0 (1x R9700, `ROCBLAS_USE_HIPBLASLT=0`, `llama-bench -fa on -r 3`,
two interleaved rounds): pp512/pp2048 +3.7/+3.5 % at ub 512 and +4.2/+9.6 % at ub 2048, tg64 flat; release gates
`check-gen-docs.sh`, `check-credit.sh`, `check-shlib-symbols.sh` (16/16), `check-offline-tests.sh`,
`gate-park-idle-slots.sh`, `gate-ckpt-reuse.sh`, `gate-state-pipe.sh`, `test-kv-cache`, `build-containers.sh
--check-module --force`, `gate-optional-build.sh` SKIP; GPU journal clean.

### 261227.028 amendment (r671, contributor PR #672, register @briansp2020): F16 KV decode/verify-width sparse attention uses the sparse tile kernel (`0012`)

**What it carries.**  At decode/verify width (`n_tokens / k->ne[3] <= 8`) an F16 K/V pair now takes the dense
top-k mask branch and passes `attn_n_kv_max = n_top` to the flash-attention chooser, so the F16-only sparse tile
kernel gathers the visible cells instead of scanning the whole cache.  The r667 `kv_rows` + compact-mask path stays
for the other KV types (its q8_0/BF16 tile fallback has no sparse kernel at `ncols < 16`), and
`LLAMA_NEMOCHONK_DECODE_SPARSE=0` still restores the dense top-k mask + dense attention fallback for **every** KV
type.  The mask stays exact if a dense kernel is chosen (softcap/bias/shape ineligible).  Integration note: the
contributor's original 5-line patch was cut against r665 and landed in the r670 `DECODE_SPARSE=0` fallback branch
(r667 had already promoted decode-width sparse attention); the idea was adapted onto the current graph structure,
where an A/B showed it faster than `kv_rows` on F16 at every measured depth.  No new block, env var, CLI option,
`#define` or `TODO.md` item; the existing `LLAMA_NEMOCHONK_DECODE_SPARSE` kill switch and `family-switch` register
gain the F16 sibling row `r671-nemochonk-decode-sparse-f16`.  Block `0012`'s commit message carries the r671 note;
blocks `0013`-`0300` replayed strictly.

**Placement and records.**  Block `0012` only.  PR #672 was merged into `main` for the formal merged-PR
acknowledgement, then folded into block `0012`; submission archived at
`archive/work/pr-672-nemochonk-f16-sparse-decode-r665/` with `RESOLUTION.md`.  `CONTRIBUTORS.md` PR #672 row
(`register`); `patches/0012`..`0300` and `rdna-boosts-all.patch` regenerated; `release.json` derived
(`v20-9c6a37dab-r671`, tree `8b4ac82239faef45f4552023ac3dd6e746aa4314`, derived tip `74c351302`).

**Evidence (tree `8b4ac82239faef45f4552023ac3dd6e746aa4314`, derived tip `74c351302`, release `v20-9c6a37dab-r671`).**
`scripts/validate-set.sh` PASS (strict 21/21 fresh-tarball apply, tree match, whitespace check 15, closure 17 within
ratchet 32, block syntax 73 within 76, rung 0 unexplained, hub churn 0, credit 66 handles / 255 rows / 0 debt,
numeric register 65 rows); whole-set `all` build rc 0 on gfx1201, gfx1100 (`fingon`) and gfx1151 (`halo`), strict
21/21 apply on both remote boxes; `gate-nemochonk-decode.sh` (gate 91, F16 arms added) PASS (33 checks: F16 8K
default `c9756d944848` vs nospares `6dc6594e5d70`, decode-width sparse-FA census present by default and absent
under `=0`); `gate-park-idle-slots.sh`, `gate-ckpt-reuse.sh`, `gate-state-pipe.sh`, canonical
`gate-prefill-logits.sh` (**0.000000 / 100.000 %**, Qwen3.8-27B Q8_0, journal clean), coherence Qwen3.5-4B Q8_0
`111 chars sha=7e6229b260f6` (1 GPU and 3-GPU tensor), gfx1100 9B `116 chars sha=0fcee4c7c9cb`, gfx1151 4B
`111 chars sha=7e6229b260f6`, `test-kv-cache` rc 0 on all three, `check-offline-tests.sh` PASS (4
environment-exempt), `check-gen-docs.sh`, `check-shlib-symbols.sh` 16/16, Windows lints and
`build-containers.sh --check-module --force` (11 image arches) PASS.  F16 numeric point: base PPL 7.2074,
candidate **0.000054 / 99.805 %** PASS (`r671-nemochonk-decode-sparse-f16`, `GREEDY-PURITY.md` §134).  A/B on 2x
R9700 F16 KV, NemoChonk UD-Q4_K_XL: MTP-3 32K/131K/261K ms/step 23.23->22.35, 27.90->25.20, 32.12->27.62; plain
32K/131K 14.08->13.17, 14.59->14.23 ms/token.

### 261227.025 amendment (r670, contributor PR #671, register @briansp2020): unified-KV scattered compaction reads cells in windows (`0012`)

**What it carries.**  `llama_kv_cache::cells_move()` (`src/llama-kv-park.cpp`, block `0012`) no longer falls back to
one synchronous read per run of consecutive cells when the coalesced range exceeds `2 * n` rows.  Gaps up to 256
cells are always read through, and the read is split into windows of at most `max(n, 4096)` cells; each window is
read into one host buffer, the moved rows are reordered into `buf_dst`, and each tensor is written once (unchanged
write side).  The read buffer is sized by the largest window and allocated before any write.  Integration polish:
`max_rows` / `n_read` are `size_t`, the window span uses `size_t` arithmetic, and the comment states the real
`max(n, 4096)` bound.  No new block, env var, CLI option, `#define`, numeric register row or `TODO.md` change; no
arithmetic change.  Block `0012`'s commit message carries the r670 note; blocks `0013`-`0300` replayed strictly.

**Placement and records.**  Block `0012` only.  PR #671 was merged into `main` for the formal merged-PR
acknowledgement, then folded into block `0012`; submission archived at
`archive/work/pr-671-kv-park-windowed-reads-r665/` with `RESOLUTION.md`.  `CONTRIBUTORS.md` PR #671 row
(`register`); `patches/0012`..`0300` and `rdna-boosts-all.patch` regenerated; `release.json` derived
(`v20-9c6a37dab-r670`, tree `f415707fb23657526116e97435e3bfabcad4edc9`, derived tip `c71283b2f`).

**Evidence (tree `f415707fb23657526116e97435e3bfabcad4edc9`, derived tip `c71283b2f`, release `v20-9c6a37dab-r670`).**
`scripts/validate-set.sh` PASS (strict 21/21 fresh-tarball apply, tree match, whitespace check 15, closure 17 within
ratchet 32, block syntax 73 within 76, rung 0 unexplained, hub churn 0, credit 66 handles / 254 rows / 0 debt,
numeric register 64 rows); whole-set `all` build rc 0 on gfx1201, gfx1100 (`fingon`) and gfx1151 (`halo`), strict
21/21 apply on both remote boxes; `gate-park-idle-slots.sh` PASS (3-GPU tensor default: 8 park / 6 unpark,
post-concurrency compaction traced, E == lazyoff, journal clean); `gate-ckpt-reuse.sh` PASS (3 restored kept, 5 vs 8
created, A1-A4 identical); `gate-state-pipe.sh` PASS (7 arms, 5/5 cycles identical, banded 28); canonical
`gate-prefill-logits.sh` **0.000000 / 100.000 %** (Qwen3.8-27B Q8_0, journal clean); coherence Qwen3.5-4B Q8_0
`111 chars sha=7e6229b260f6` (1 GPU and 3-GPU tensor), gfx1100 9B `116 chars sha=0fcee4c7c9cb`, gfx1151 4B
`111 chars sha=7e6229b260f6`; `test-kv-cache` rc 0 on all three; `check-offline-tests.sh` PASS (4
environment-exempt), `check-gen-docs.sh`, `check-shlib-symbols.sh` 16/16, `check-windows-paths.sh`,
`check-windows-portability.sh`, `build-containers.sh --check-module --force` (11 image arches) PASS.  Local
scattered-compaction A/B (Qwen3.5-4B Q8_0, 2-GPU tensor, 4 interleaved slots then solo turn): 400 tokens
0.70 -> 0.30 s; 1,000 tokens 1.45 -> 0.43 s; turn 2 (already compact) 0.16-0.17 s on both.

### 261227.024 amendment (r669, GitHub issue #675, register @DanoPTT): the dense exact k-quant INT8-WMMA arm is declined on RDNA4 (`0006`)

**What it carries.**  `mmb_kquant_i8_supported_mm` (`ggml/src/ggml-cuda/mmb.cu`, block `0006`) admits
`GGML_CUDA_CC_IS_RDNA3(cc)` only again (RDNA3_0/RDNA3_5).  The r655 scope extension to `GGML_CUDA_CC_IS_RDNA4(cc)`
is removed: on gfx1201 the arm measured slower than the stock MMQ path it replaces for all three types at every
tested width (pure Q4_K -0.5..-3.7 %, pure Q5_K -0.3..-3.4 %, pure Q6_K -4.1..-6.1 %; the reporter's
Qwen3.8-27B UD-Q5_K_XL model -1.9..-5.0 %, matching the reported -1.2..-5.6 %).  RDNA4 keeps its own stock MMQ
route (and hipBLASLt at the large-T Q4_K/Q6_K route where `ggml_cuda_should_use_mmq()` already returns false);
RDNA3_0/RDNA3_5 keep the exact arm, its `should_use_mmq()` cutoffs and the `GGML_CUDA_MMB_KQUANT_I8=0` kill
switch (inert on gfx12).  No arithmetic change, no new env var, option, block or TODO item.

**Placement / re-cut.**  Block `0006` only (its commit message carries the r669 note); blocks `0007`-`0300`
replayed strictly; no block added, renumbered or retired; closure/syntax/hub churn unchanged; the two stale
`r655-mmb-kquant-rdna4-*` rows are removed from `scripts/numeric-defaults.tsv` (the register's gfx11/RDNA3.5
rows remain).

**Evidence (tree `b513fe42506b616a427d84fe894acca3ff54571a`, derived tip `d7fc204cc`, release
`v20-9c6a37dab-r669`).**  Full table in `benchmarks/2026-12-27-issue675-rdna4-kquant-i8.md`: gfx1201,
`ROCBLAS_USE_HIPBLASLT=0`, `llama-bench -ub 512` (r=3, both orders): pre-fix default vs `KQUANT_I8=0` pure Q6_K
pp512/pp2048 1117.90/1070.84 vs 1173.97/1119.07 (-4.8/-4.3 %), UD-Q5_K_XL 1222.85/1192.22 vs 1287.64/1228.01
(-5.0/-2.9 %); post-fix default == off within ±0.5 % on pure Q4_K/Q5_K, Q6_K and UD-Q5_K_XL, and the gfx1201
`GGML_CUDA_MMB_LOG=1` arm prints zero `MMB_KQUANT` lines.  Records: `WORKLOG.md` 261227.024; `INVARIANTS.md`
r669; `CONTRIBUTORS.md` issue #675; `ENVIRONMENT.md` §10.10; `DIAGNOSTIC.md` §10.11.

### 261227.022 amendment (r668, `wip/mtp-vocab-oracle` Phase 2): `--spec-draft-mtp-vocab auto`, model-derived resolution and `--fit`/slab subset charge (`0012` + `0013` + `0014` + `0017` + `0019`)

**What it carries.**  `--spec-draft-mtp-vocab` accepts `auto` alongside `0` (off, unchanged and still the
default when the option is omitted) and explicit `N` (still wins for A/B, bisection and compatibility).  `auto`
is a model-derived resolution, not a magic integer:

* **`src/llama-mtp-vocab-plan.h` (block `0012`).**  The r623 planner gets the model-free auto helpers
  (`llama_mtp_vocab_build_token_stats`, `llama_mtp_vocab_counts_for_n_keep`,
  `llama_mtp_vocab_auto_choose`): one pass over the vocabulary classifies the same control/user-defined,
  byte/single-byte, ASCII/Latin, CJK, other and UNUSED buckets; the candidate grid is multiples of 8192 above
  65,536 head rows (else head_rows/32, at most 64 entries); a candidate is picked only when
  `N * n_devices < head_rows` **and** the selected-row limits `n_sel < head_rows` / `n_sel * n_devices <
  head_rows` hold and the calibrated coverage floors clear (ASCII/Latin 30 %, CJK 75 % in balanced mode;
  other-only vocabularies 75 %; the legacy prefix arm when `LLAMA_MTP_VOCAB_BALANCED=0` applies the ASCII
  floor only).  It returns the smallest feasible N, or 0 for no subset.
* **`src/llama-model.{h,cpp}`, `src/llama-context.cpp`, `src/llama-ext.h` (block `0012`).**
  `llama_model::n_devices_split()` returns the physical device count the model is split across: for
  `-sm tensor`/`relaxed-tensor` the Meta wrapper's children (`ggml_backend_meta_dev_n_devs`, because
  `model.devices.size()` and `llama_model_n_devices()` are 1 there), otherwise `model.devices.size()`, and 1
  for CPU-only.  `mtp_draft_vocab_auto_resolve()` applies the same arch / nextn / shared-head / merge-order
  guards as the builder, refuses `auto` on `gemma4`/`gemma4-assistant` (recorded cuts below ~245760 halve
  draft acceptance and 245760 saves nothing; explicit N still overrides), resolves the untrimmed head with
  the planner above, and on a `d2t`-trimmed head
  evaluates the mapped prefix as a draft-row count (width, ASCII/other coverage and the mapped-id merge-rank
  check) before accepting it.  `mtp_draft_vocab_estimate()` (C API
  `llama_model_mtp_draft_vocab_estimate`/`llama_model_n_devices_split`) computes the non-allocating subset
  space estimate for `--fit`: `n_sel * (row_bytes + 8)` (head copy plus the I64 id table), mirrored on every
  Meta child under a tensor split or one copy otherwise; a `no_alloc` fit probe cannot read the mapped
  `d2t` table so auto there charges the width-bounded worst case.  The MTP context ctor logs the `-lv 4` auto
  census (`mtp_draft_vocab auto -> N (...)` / `auto -> no subset (reason); leaving the file's d2t trim|the
  full vocabulary`) and keeps the three-way arm line.  Explicit `N` wins, `0` is unchanged, and no paying
  candidate leaves the file's `d2t` trim / full vocabulary in charge.
* **`common/fit.{h,cpp}`, `common/common.cpp` (block `0014`).**  `common_fit_extra_model` gains
  `subset_bytes`: `common_mtp_vocab_subset_for()` loads a `no_alloc` probe of the draft/target GGUF when the
  option is non-zero, calls the estimate above and charges the total to `--fit`'s extra-model estimate (both
  its measured path and the derived-reserve fallback) and the per-device copy to the slab's draft reserve, so
  the subset (255 MiB head + 0.75 MiB ids at N=98304 on the 4B, 2 x 205 MiB total across 2 tensor devices on
  Qwen4-35B-A3B Q8_0) no longer comes out of the outside cushion.  No new env var: `LLAMA_ARG_SPEC_DRAFT_MTP_VOCAB`
  already carries the value.  `tests/test-arg-parser.cpp` covers `0`/`N`/`auto`/invalid parsing.
* **`tests/test-mtp-vocab-plan.cpp` (block `0013`).**  Model-free auto oracle on the 248,320-token Qwen
  bucket shape: **98304** at 1 and 2 devices, **0** at 3 (width/coverage rejected), **49152** in the legacy
  arm, 0 for a 256-row head, and the balanced counts agreeing with the planner.
* **`common/arg.cpp` (block `0017`) and `tools/{cli,server}/README.md` (block `0019`).**  Help/parse
  accepts `N|auto` (string callback, `is_autoy` -> sentinel `-1`), documents the resolution policy and the
  fit charge; generated docs regenerated (`tools/completion/README.md` unchanged).

**Placement.**  No block added, renumbered or retired; no new env var, define or `TODO` item.  `0012` carries
the planner/model/context/header lines, `0013` the planner test, `0014` the fit/slab charge and arg-parser
case, `0017` the arg surface, `0019` the regenerated docs.  `ENVIRONMENT.md` §3 and `DIAGNOSTIC.md` §3 carry
the `auto` value, census line and kill-switch interactions.

**Validation (working tree `364d7b91410a0654af02ce933303a2a29085cca6`, derived tip `47a6ff439`, r668 prepared on the released r667 tree).**
`test-mtp-vocab-plan` OK (auto Qwen-shaped 98304/98304/0, legacy 49152), `test-arg-parser` OK,
`test-mtp-draft-vocab -m Qwen3.5-4B-Q8_0 -ngl 99` PASS (58 rows, 0 mismatches, max |diff| 0, legacy arm too);
`common_mtp_vocab_subset_for` / `mtp_draft_vocab_auto_resolve` census on Qwen3.5-4B Q8_0 1 device: auto ->
98304 (ascii 49009/140071 35.0 %, cjk 44106/55571 79.4 %), subset estimate 256 MiB (0.75 MiB ids included)
charged to fit and slab, runtime subset 255.00 MiB; 3-device `-sm tensor`: auto -> no subset (width cap 82773
below floors), full vocabulary; Qwen4-35B-A3B Q8_0 2-device `-sm tensor` (`-c 4096`): auto -> 98304, subset
204.00 MiB/device, estimate 205 MiB/device / 410 MiB total, runtime subset built; 3-device `-sm tensor`: auto ->
no subset, full vocabulary; generated `d2t` fixture (32,768 rows, offset 1000): auto -> no subset, leaves the
file's d2t trim, explicit 16384 -> runtime subset 16,384 rows mapped through d2t; legacy
`LLAMA_MTP_VOCAB_BALANCED=0` auto -> 49152 (49,185 prefix rows); explicit 65536 and 0 keep their pre-change
census/log lines; same-seed greedy text Qwen3.5-4B Q8_0 1 GPU `none` == `auto` == explicit `98304` ==
`auto`+`LLAMA_MTP_VOCAB_FALLBACK=0` = **280 chars sha=7386359e5dac**; **gemma4** real files (`Gemma4/26B-A4B/Q8_0` target + `mtp-gemma-4-26B-A4B-it.gguf` assistant): tokenizer buckets ascii=162041 / cjk=20950 / other=78764 / fixed=389 (analyser decoder fixed to the forced gemma4 whitespace-escape pre-type), auto refuses (pre-guard 81920 arm: acceptance 0.55401 (159/287) vs full head 0.61338 (165/269), 2-device `-sm layer`, 256-token prose) and leaves the full vocabulary; `check-gen-docs.sh` OK,
`check-credit.sh` OK (66 handles, 252 rows, 0 debt), `check-offline-tests.sh` **PASS** (4 environment-exempt);
`scripts/validate-set.sh` PASS (strict 21/21, tree 364d7b91, closure 17 within ratchet 32, block syntax 73 within 76, rung 0 unexplained, hub churn 2 code headers, credit 0 debt, numeric register 66 rows); whole-set `all` build rc 0
at the release tree; no tag, release, push or container publish performed.  Record: `WORKLOG.md` 261227.022.

### 261227.017 amendment (r666, `wip/host-expert-coverage` steps 1-4 closed): cgroup-aware host-expert memory, the visible RESOLVED verdict + `/props` field, and the `-lme` budget explanation (`0016` + `0019`)

**What it carries.**  Three remaining `host-expert-coverage` items, no default/kernel/text change on a box with
no memory cgroup:

* **cgroup-aware available memory (`0016`).**  `host_experts_available_bytes()` (`src/llama-expert-tier.cpp`)
  now takes `min(MemAvailable, cgroup v2 memory.max - memory.current)`, reading `/proc/self/cgroup`'s `0::`
  path and walking up unlimited ancestors (`memory.max` = `"max"`) so a leaf scope with a limited parent
  still binds.  `pool_available_ram_bytes()` (`ggml/src/ggml-cuda/moe-expert-cache.cu`) uses the same
  ancestor walk.  A cgroup v1 shape, a box with no limit, and every Windows path keep the pre-existing
  figure; no-cgroup runs are unchanged.
* **one visible verdict + `/props` (`0016` + `0019`).**  The RESOLVED pool WARN
  (`pool_report_layout_once_locked`) now leads with the exact census vocabulary `MIRROR` / `NEAR-MIRROR` /
  `COMPLEMENT`, the slot ratio and coverage, and the effective fill mode (`fills: buffered (page cache as
  L3)` / `buffered (pread, page cache as L3)` / `O_DIRECT (page cache bypassed)`); a teardown WARN names
  `NONE` when no pool was built.  The same verdict is a new device/llama API and `GET /props`
  `host_experts` object (`state`, `slots`, `n_experts`, `coverage_pct`, `fill_mode`, `verdict`).
* **explicit `-lme` guard explanation (`0016`).**  `plan_host_expert_placement()` emits one WARN for an
  explicit `-lme N` naming the host-expert set size, the byte coverage `N` would buy, the smaller `-lme`
  value that covers the whole set (a `MIRROR`), and the available (cgroup-aware) memory.  The parse-time
  refusal in `common/arg.cpp` cannot know the set size; this completes the message on the loader path.

**Placement.**  Block `0016` carries the pool/loader changes (`ggml/src/ggml-cuda/moe-expert-cache.{cu,h}`,
`src/llama-expert-tier.cpp`); block `0019` carries the API/plumbing and `/props` change
(`ggml/include/ggml-backend.h`, `ggml/src/ggml-backend-impl.h`, `ggml/src/ggml-backend.cpp`,
`ggml/src/ggml-backend-meta.cpp`, `ggml/src/ggml-cpu/ggml-cpu.cpp`, `ggml/src/ggml-rpc/ggml-rpc.cpp`,
`ggml/src/ggml-cuda/ggml-cuda.cu`, `src/llama-ext.h`, `src/llama-model.cpp`, `tools/server/server-context.cpp`) so
no earlier block uses a later symbol (closure 17 unchanged) and the temporary `0300` replays cleanly.  No block
added, renumbered or retired; no new env var, CLI option, `#define`, `TODO` item or numeric register row.

**Evidence (tree `576beb2e6702cc0319e239996ce0a6bc8eeb6e52`, derived tip `fc82bdb10`, release `v20-9c6a37dab-r666`).**
`scripts/validate-set.sh` PASS (strict 21/21, whitespace OK, closure 17 within ratchet 32, block syntax 73
within 76, rung 0 unexplained / 0 new, hub churn 1 code header `ggml-backend.h` 34 tokens, credit 0 debt,
numeric register 63 rows); `scripts/gate-host-pool.sh` **64/64** (new `visible` arm at `-lv 2`, verdict state/
coverage/fill checks, `dio` `O_DIRECT`, `pin0` `NONE`; hash `83d058e8af9c`, KLD mixture 0.000000 / 100.000 %,
GPU journal clean); `scripts/gate-host-read-transport.sh` **33/33** (verdict fill mode on `refc`/`filec`/`dioc`;
text `bcff534f778e`); `scripts/check-shlib-symbols.sh` 16/16; whole-set `all` build rc 0.  56 GiB cgroup rig
(`archive/work/bench-56gb/run.sh`, Flash-Next GSQ-RCO-IQ3_S 47 962.5 MiB host set): default auto reports **57 060.4 MiB
= 55.7 GiB** available (host `MemAvailable` ~78 GiB), budget 45 648.3 MiB, `COMPLEMENT 488/512 (95.3 %)`;
`-lme 52` prints set 46.84 GiB / 100.0 % / `-lme 47` / 55.9 GiB available and resolves `MIRROR 512/512`;
`MOE_HOST_LIMIT_FRAC=90` resolves `NEAR-MIRROR 510/512` with a 1 024 MiB arena (the overflow-only planner left
2 slots in VRAM).  **Finding:** with the shipped `MOE_HOST_LIMIT_FRAC=80`, 80 % of 55.8 GiB is 44.6 GiB < the
46.84 GiB set, so `-lme auto` with the default still lands partial (95.3 %, not a mirror); a mirror needs
`MOE_HOST_LIMIT_FRAC >= 86` or explicit `-lme 47`/`mirror`.  Server `/props` returned the `host_experts` object
(COMPLEMENT 62/512, 12.109375 %, buffered fill) on an IQ4_NL run, and `MOE_HOST_POOL_PIN=0` printed the `NONE`
verdict.  Records: `WORKLOG.md` 261227.017, `INVARIANTS.md` r666,
`benchmarks/2026-12-27-host-expert-coverage-cgroup.md`, `archive/work/host-expert-coverage/`.

### 261227.013 amendment (r665, contributor PR #670, register @briansp2020): a restored prompt kept in the prompt cache is the last to be evicted (`0016`)

**What it carries.**  The r666 keep path (`LLAMA_SERVER_CACHE_KEEP`, default on) kept the restored prompt-cache
entry while its slot ran, but spliced it to the FRONT of `states` ("the first to be evicted").  With a full
cache, `update_prompt_cache()` calls `prompt_cache->update()` right after the restore, and its
`capacity() > limit_size` loop pops `states.front()` -- so the kept entry was evicted at once and a second
request on the same conversation still re-processed the whole prompt.  `server_prompt_cache::load()` now splices
the kept entry to `states.end()` (the last to be evicted): the update evicts the oldest other conversation and
the kept entry serves the second request.  This is plain LRU order (a restored entry is the most recently used);
the disclosed cost is that a full cache drops an older conversation instead of the just-restored clone, still
bounded by `--cache-ram`.  `tools/server/tests/unit/test_kv_keep_only_active.py` gains
`test_restored_prompt_stays_in_full_cache` (the contributor's own test, kept verbatim), and gate 62
`scripts/gate-cache-ram.sh` gains the non-vacuous `keepfull` arm: default 4B at `-c 8192` (a 600-token state
reserves ~170 MiB), `--cache-ram 400` holds two states and not three; three sequential 600-token prompts leave A
and B cached, continuing A saves C (with A held out, two states fit) and restores A kept, then the update sees
three states and must evict an older conversation (`cache size limit reached` must fire, second request
`cache_n >= 599`).  The front splice passes `keep` (which has room) and FAILS `keepfull` (`cache_n=0`,
`prompt_n=603`); the back splice PASSES (`cache_n=600`, `prompt_n=3`, 2 restores, 2 kept, 1 full-cache eviction).

**Placement and records.**  Block `0016` lines only (`tools/server/server-slot-sched.cpp`, the keep comment and
`splice`; `tools/server/tests/unit/test_kv_keep_only_active.py`); no block added, renumbered or retired; no new
env var, CLI option, `#define`, arithmetic change or numeric register row (`LLAMA_SERVER_CACHE_KEEP=0` still
turns the feature off).  `DIAGNOSTIC.md` §15's `LLAMA_SERVER_CACHE_KEEP` row now names the back-of-list order
and the `keepfull` arm; `MANIFESTS.md` gate 62 and `scripts/README.md` carry the sixth arm.  `CONTRIBUTORS.md`
PR #670 row (`register`); submission archived at `archive/work/pr-670-prompt-cache-keep-last-r662/` with
`RESOLUTION.md`.  PR #670 was merged into `main` (`33e16984`) for the formal merged-PR acknowledgement, then the
change was folded into block `0016` and its commit message carries the r665 note.  `patches/0016`..`0300` and
`rdna-boosts-all.patch` regenerated; `release.json` derived (`v20-9c6a37dab-r665`, tree
`0fe53d25116996fc944bab6c54f8cc39840997c0`, derived tip `f610b2f7c`).

**Evidence (tree `0fe53d25116996fc944bab6c54f8cc39840997c0`, derived tip `f610b2f7c`, release `v20-9c6a37dab-r665`).**
Pre-fix (r664 tree) reproduces: the new unit test FAILS (`second request cache_n=0`) and `keepfull` FAILS
(`cache_n=0 prompt_n=603`).  Fixed: `test_kv_keep_only_active.py` 9/9 PASS, `keepfull` PASS (`cache_n=600
prompt_n=3`, 2 rests / 2 kept / 1 full-cache eviction); gate 62 full PASS (6 arms: `limit` worst 2044.1/2048
MiB, `evict` 870.0/1024 MiB with 30 evictions, `reuseoff` 2043.3/2048 MiB, `keep` `cache_n=600 prompt_n=3`,
`keepoff` `cache_n=0 prompt_n=603`, journal clean); `gate-cache-disk` 18/18; `gate-park-idle-slots`,
`gate-ckpt-reuse` (3 kept, 5 vs 8 created, A1-A4 identical), `gate-server-text-reuse` 20/20 and `gate-kv-admit`
(10 restores) PASS; canonical `gate-prefill-logits` **0.000000 / 100.000 %** (Qwen3.8-27B Q8_0, journal clean);
coherence Qwen3.5-4B Q8_0 `111 chars sha=7e6229b260f6` (1 GPU and 3-GPU tensor), gfx1100 9B `116 chars
sha=0fcee4c7c9cb`, gfx1151 4B `111 chars sha=7e6229b260f6`; `validate-set.sh` PASS (strict 21/21, tree match,
whitespace check 15, closure 17 within ratchet 32, block syntax 73 within 76, rung 0 unexplained, hub churn 0,
credit 66 handles / 252 rows / 0 debt, numeric register 63 rows); whole-set `all` build rc 0 on gfx1201,
gfx1100 (`fingon`) and gfx1151 (`halo`); `check-gen-docs`, `check-shlib-symbols` 16/16, `check-offline-tests`
(4 environment-exempt), Windows/macro/system-header/tree-hygiene checks, `build-containers.sh --check-module`
(11 arches) and `gate-optional-build` SKIP PASS.

### 261227.011 amendment (r664, GitHub issue #669, register @DanoPTT + @briansp2020): split-after-down and STEP3 stage-first no longer regress host-expert prefill (`0012` + `0019`)

**What it carries.**  Two scheduler-only fixes for the r656 prefill switches, both exact:

* **`LLAMA_NEMOCHONK_STEP3` bit 0 (stage-first, block `0012`).**  `sched_stage_exposure_decides()` now allows the
  unmeasured first wide graph to stage only when it is at least **2048 tokens**; a short first prompt keeps the
  gather.  On the reporter's 444-token Flash-Next request (IQ4_XS, 1 x R9700, `--host-experts pool`, draft-mtp 3)
  the first unmeasured graph staged the whole host table set for a tiny compute; the gather was far cheaper.  Bit 1
  (the short-tail device gather) is unchanged.
* **`GGML_SCHED_SPLIT_AFTER_DOWN` (block `0019`).**  The down table is identified by **name** (`ffn_down`), not
  `K > N`: Flash-Next has `n_ff < n_embd`, so the old test split after gate/up and never after the real down table
  (about 18 % prefill loss at 13.9k).  The forced split now also requires the staging pipeline and a
  **non-pool-backed (pinned) host master**; pool-backed tables (`--host-experts pool`) regressed about 35 % on a
  single R9700 with the split on, while the pinned-master staging path is the one the split was tuned for.
  (The r656 promotion note named block `0012`; current line ownership of the split-graph pass is block `0019`, and
  the stage-first decision is block `0012`.)

**Placement.**  No block added, renumbered or retired; no new env var, option, `#define` or numeric register row.
Block `0012` carries the 2048-token first-stage threshold; block `0019` carries the name-based down detection,
the pipeline guard and the pool-backed skip.  Block closure 17 within ratchet 32, block syntax 73 within 76,
whitespace OK, hub churn 0, rung reconciliation 0 unexplained.

**Measurements (gfx1201 / ROCm 10.2, 1 x R9700).**
- Repro arm: Flash-Next IQ4_XS, reporter's exact server config (`--host-experts pool -ncmoe 47`,
  `-ot per_layer_token_embd.*=CPU`, `--spec-type draft-mtp --spec-draft-n-max 3`, mmproj on CPU,
  `GGML_CUDA_SLAB_HEADROOM_MIB=2048`, `MOE_HOST_POOL_RAM_PCT=85 MOE_HOST_LIMIT_FRAC=85 MOE_GATHER_NSPLIT=4
  ROCBLAS_USE_HIPBLASLT=1 GPU_MAX_HW_QUEUES=2`), first request 58 tokens then 460 tokens: pre-fix default
  **65.1 / 425.9 t/s**; pre-fix `LLAMA_NEMOCHONK_STEP3=0` **73.6 / 552.4 t/s**; fixed default **74.7 / 557.7 t/s**
  (+30.9 % on the 460-token request, matching the reporter's 102 -> 156 t/s).  The fixed default log has no
  `split-after-down prefetch` line on the pool-backed compute graph and gathers on the 460-token first graph; a
  pinned-master arm still logs the 28 down splits.
- Exactness: NemoChonk UD-Q4_K_XL (1 GPU, `--n-cpu-moe 40 --host-experts pool`, prompt 3618 tokens, `-n 20 --seed
  42 --temp 0`) default vs `LLAMA_NEMOCHONK_STEP3=0` both `109 chars sha=faa959fc2aed`; pinned-master
  `GGML_SCHED_SPLIT_AFTER_DOWN=1` vs `=0` both `109 chars sha=faa959fc2aed`.  NemoChonk Q4_K_XL server 15.2k
  prompt, 2 reps: pre-fix default **4079 / 4095 t/s**; the reporter's 35 % NemoChonk split regression did not
  reproduce on this box's faster PCIe 5 fill (~50 GB/s link against the reporter's PCIe 4 box), so the fix removes
  the pool-backed split path from the code and keeps the pinned path verified in the log.

**Validation (tree `5387577617c48b9819f453cb226ede5f13277d10`, derived tip `1bc750ab7`, release `v20-9c6a37dab-r664`).**
`scripts/validate-set.sh` PASS (strict 21/21 fresh-tarball apply, tree match, whitespace OK, closure 17 within
ratchet 32, block syntax 73 within 76, rung 0 unexplained, hub churn 0, credit 0 debt, numeric policy 63 rows);
`check-gen-docs.sh` OK; `check-shlib-symbols.sh` 16/16; `check-offline-tests.sh` PASS (4 environment-exempt);
canonical `gate-prefill-logits.sh` **0.000017 / 99.922 % PASS** (base Qwen3.8-27B Q8_0 rocm-10.2, journal clean);
whole-set `all` build rc 0 at the release tree on gfx1201, gfx1100 (`fingon`) and gfx1151 (`halo`); coherence
Qwen3.5-4B Q8_0 `111 chars sha=7e6229b260f6` (1 GPU), gfx1100 9B `116 chars sha=0fcee4c7c9cb`, gfx1151 4B
`111 chars sha=7e6229b260f6`.  Record: `WORKLOG.md` 261227.011; `INVARIANTS.md` r664;
`benchmarks/2026-12-27-issue669-split-after-down-step3.md`; `CONTRIBUTORS.md` issue #669; `DIAGNOSTIC.md` §70;
`scripts/numeric-defaults.tsv` `r656-nemochonk-step3-staging` / `r656-nemochonk-split-after-down`.

### 261227.009 amendment (r663, TODO #495): the mixed-architecture all-reduce gets the shared q8ce 8-bit wire (module ABI 3, `0016`)

**What it carries.**  `GGML_CUDA_ALLREDUCE=q8ce` now selects the q8_0/Hadamard wire on the collective module for a
mixed-architecture `-sm tensor` split.  The q8 kernels moved to the shared `ggml/src/ggml-cuda/allreduce-q8.cuh`,
and the 2-rank single-exchange and N-rank reduce-scatter+all-gather q8 forms are shared raw entries in
`allreduce-hip.cu` called by both the delivery's homogeneous q8ce chain and the module.  `allreduce-module.h` and
`multi-ar.cu` carry **ABI 3** with `ggml_multi_ar_set_wire` (`GGML_MULTI_AR_WIRE_BF16` / `_Q8`), a per-handle wire
flag and teardown census (`the 8-bit wire ran: N call(s)`); `ggml-cuda.cu` resolves `set_wire`, passes the wire
request from `GGML_CUDA_ALLREDUCE=q8ce` (mixed and `GGML_CUDA_AR_MODULE=force`), calls the shared raw forms from the
homogeneous q8ce block, and warns once when `q8ce` is requested on a mixed split without the module (`mixedce` has
no cross-backend q8_0 add, so it keeps its bf16 wire).  The module uses the same size boundary as the homogeneous
copy-engine arm (`ggml_cuda_ar_ce_q8_min_bytes`: 131072 elements for 2-3 ranks, 262144 for 4+); decode-sized
tensors stay on the module's bf16 pipeline.  No new block, option or environment variable; q8 remains opt-in lossy
and bf16 is the default wire.  Also fixed along the way: `scripts/module-bytes-probe.cpp` now drains each device
before its readback (the module leaves kernels on its own streams; the old read raced the 4 MB q8 kernel).

**Placement.**  All six source paths fold into existing block `0016` (the module/mixed-comm layer); chain rebuilt
minimally from `9c6a37dab` preserving `0000`-`0015` ownership and replaying `0017`-`0300`.  Block closure stays 17
within ratchet 32, block syntax 73 within 76, rung reconciliation 0 unexplained / 5 new (the new header's 4 defines
plus 1 env reading), hub churn 0, credit 0 debt.

**Validation (tree `0e481ed60689f90ed7303c5452b7f9ab5f9da32a`, derived tip `fe4ddc0af`, release
`v20-9c6a37dab-r663`).**  `validate-set.sh` PASS (strict 21/21, whitespace OK, checks above, numeric policy 63
rows); whole-set `all` build rc 0; module cross-compile `gfx1036 gfx1100 gfx1151 gfx1201`; `check-shlib-symbols.sh`
16/16 (build-rocm) and 33/33 (build-dl); `check-gen-docs.sh` OK; `check-offline-tests.sh` PASS (4 environment-
exempt); canonical `gate-prefill-logits.sh` **0.000000 / 100.000 %**; `scripts/gate-mixed-q8-wire.sh` (gate **90**)
**PASS 34/34**: homogeneous module vs delivery exactness KLD -0.000000 / 100.000 % at 2 ranks and -0.000001 /
100.000 % at 3 ranks (1e-6 run-to-run floor exists on the pre-change build too; gate uses |KLD| <= 0.000002),
mixed pair gfx1036+gfx1201 q8 census/form/teardown and bf16 control, `AR_CE_SINGLE=0` N-rank form, `MODULE=0`
fallback WARN + `mixedce` bf16, mixed-probe exact CPU q8 expectation 1,048,576/1,048,576 matched, 0 neither,
`ranks-identical differing=0`; GPU journal clean.  Mixed-pair cost KLD **0.000640 / 98.824 %** vs bf16 (base PPL
5.9856).  Rate (dynamic-loading build-dl, 2 x R9700, 27B Q8_0, `-p 2048 -n 64 -r 3`): default pp2048 2665.32,
`ce` 2658.35, `q8ce` **2724.09** (+2.2 % / +2.5 %), tg64 flat; module q8 2741.23 vs module bf16 2641.76 (+3.8 %),
decode flat.  gfx1036+gfx1201 mixed pair is compute-bound by the iGPU so its rate is flat.  Coherence Qwen3.5-4B
Q8_0 3-GPU tensor `111 chars sha=7e6229b260f6`.  Record: `WORKLOG.md` 261227.009; `INVARIANTS.md` r663;
`benchmarks/2026-12-27-mixed-ar-q8-wire.md`; `DIAGNOSTIC.md` §46; `ENVIRONMENT.md` §6; `HIGH-SPEED.md`;
`BUILDING.md`; `CONTAINERS.md`; `TODO.md` #495 retired.

### 261227.005 amendment (r661, contributor PR #667, register @briansp2020): few-row WMMA Q4_K/Q5_K scale multiply uses `ggml_cuda_mul_small` (`0007`)

**What it carries.**  `mmq_few_wmma_vec_dot_q45_K()` in `ggml/src/ggml-cuda/mmq-few.cu` (block `0007`) scaled the
int32 WMMA accumulator `C.x[v]` by the 6-bit block scale `ls` with a plain 32-bit multiply (`float(C.x[v]*ls)`),
which emits the quarter-rate `v_mul_lo_u32` on AMD.  It now calls `ggml_cuda_mul_small(C.x[v], ls)` (signed 24-bit
`__mul24` on HIP, plain multiply on NVIDIA), already used by the MMVQ dot products.  The operands stay inside the
24-bit range: 32 int8 products of at most 31 have magnitude <= 126,976 (< 2^17) and the unpacked 6-bit scale is
<= 63 (< 2^6), so the product magnitude is < 2^23 and the multiply is exact.  **Bit-identical:** direct hashes of
the GPU `MUL_MAT` output at 9 and 16 columns (Q4_K/Q5_K, `LLAMA_TEST_SEED=12345`) match stock and patched builds on
gfx1201/gfx1100/gfx1151, and the reaching 16-column prefill-logit point on Glimmer Q4_K_XL (`--ctx 64 --chunks 4
--ub 16`, pin `ROCBLAS_USE_HIPBLASLT=0`) reads **0.000000 / 100.000 %** against a base recorded from the
pre-change build (base PPL 10.5448).

**Measurements.**  `test-backend-ops perf` at 79872x6656, 9/12/16 columns, single launch, stock -> patched:
gfx1201 Q4_K 558.9/581.4/589.7 -> 527.3/549.3/554.4 us (-5.7 / -5.5 / -6.0 %), Q5_K 647.7/669.7/674.1 ->
622.5/640.7/644.8 us (-3.9 / -4.3 / -4.3 %); gfx1100 (`fingon`, ROCm 10.2) Q4_K 426.9/436.9/443.9 ->
410.2/419.2/427.1 us (-3.9 / -4.1 / -3.8 %), Q5_K 495.5/505.3/514.4 -> 487.6/495.8/505.1 us (-1.6 / -1.9 /
-1.8 %); gfx1151 (`halo`) flat (Q4_K -0.2..-0.3 %, Q5_K >8 columns is not on the WMMA path there) and <=8
columns unchanged on every arch.  The contributor's 7900 XTX ROCm 10.1 numbers were -7 % Q4_K / -4..-5 % Q5_K;
the direction reproduces on ROCm 10.2 with a smaller delta on gfx1100 there.  Whole-model `llama-bench
-p 9,12,16 -n 0` on Glimmer gfx1201 is noisy but directionally positive (see the benchmark record); the
single-launch measurement is the claim.

**Placement.**  Block `0007` only (`mmq-few.cu`, the layer that owns the few-row WMMA code).  No block added,
renumbered or retired; no new env var, CLI option, `#define`, namespace header or numeric knob; closure stays 17
within ratchet 32, block syntax 73 within 76, rung reconciliation 0 unexplained.  `scripts/numeric-defaults.tsv`
row `r661-few-row-wmma-mul24` (exact, `--record`, 0.000000 / 100.000 %, base PPL 10.5448); `CONTRIBUTORS.md`
PR #667 row (`register`); submission archived under `archive/work/pr-667-few-row-wmma-mul24-r657/`.

**Evidence (tree `d43af4a86194377214d2a031c43d3793df15eb6e`, derived tip `c0df3ced6`, release
`v20-9c6a37dab-r661`).**  `scripts/validate-set.sh` PASS; whole-set `all` build rc 0 at tree `d43af4a8` on
gfx1201, gfx1100 (`fingon`) and gfx1151 (`halo`); gates 80 and 85 PASS on all three (DFlash W=16 greedy text
`9c7d38614880` identical, width probe arm hashes identical, op matrices on/off, GPU journal clean); canonical
`gate-prefill-logits.sh` **-0.000000 / 100.000 %** (NemoChonk MXFP4 2-device tensor q8_0 `--ctx 512 --chunks 2
--ub 2048`, pinned); reaching ub16 point **0.000000 / 100.000 %** (base PPL 10.5448); coherence Qwen3.5-4B Q8_0
`111 chars sha=7e6229b260f6` (1 GPU and 3-GPU tensor), gfx1100 9B `116 chars sha=0fcee4c7c9cb`, gfx1151 4B
`111 chars sha=7e6229b260f6`; `check-gen-docs.sh`, `check-shlib-symbols.sh` 16/16, `check-offline-tests.sh`
(4 environment-exempt), Windows/system-header/macro-brace/tree-hygiene checks, `build-containers.sh --check-module`
(11 arches) and `gate-optional-build.sh` SKIP PASS; full `MUL_MAT` 3796/3796 on gfx1201 and gfx1100 (`fingon`).

### 261227.003 amendment (r660, contributor PR #666, register @briansp2020): a restored prompt stays in the prompt cache while its slot runs (`0016`)

**What it carries.**  `server_prompt_cache::load()` moved the matching entry out of the cache (`prompt = std::move(it_best->prompt)` + `states.erase` + `recycle` of its state buffers).  A second request on the same conversation arriving while the first request's slot still ran therefore found nothing and re-processed the whole prompt (the contributor's agent log: 148,690 tokens / 412 s; their 7900 XTX Muse-Glimmer-1.5-30B measurement: second request 56,676 tokens / 47.8 s -> 23 tokens / 0.6 s).  With the change `load()` hands the slot `it_best->prompt.clone()` and splices the entry to the front of `states` (the first to be evicted), keeping its state buffers in the cache and counted against `--cache-ram`; the next save of the slot removes the entry when contained (`alloc()` recycles its buffers).  Default **on**; `LLAMA_SERVER_CACHE_KEEP=0` restores consume-on-restore.  The `-lv 4` restore line names the kept form (`(entry kept)`), and `take()` logs `prompt cache spare buffer reused` so `gate-cache-ram.sh` can prove the reuse pool ran even when keep (default on) leaves recycle and `take()` inside one save.  `tools/server/tests/unit/test_kv_keep_only_active.py` gains `test_restored_prompt_serves_second_request` (`keep=1` restores the second request, `keep=0` reads all 400 prompt tokens).  No new block, CLI option, `#define`, arithmetic change or numeric register row.  Gate **62** `scripts/gate-cache-ram.sh` gains `keep` / `keepoff` arms; `scripts/gate-server-text-reuse.sh`'s multi-slot isolation assertion accepts a shared prompt-cache restore on the pinned slot (the old "must read the full canonical prompt" assumed the entry was consumed by the first request; the text-reuse splice itself is still rejected by `prompt_n > tail + 2`).

**Placement.**  Block `0016` lines only (`tools/server/server-slot-sched.cpp`, `tools/server/tests/unit/test_kv_keep_only_active.py`); block closure stays 17 within ratchet 32, block syntax 73 within 76, hub churn 0, rung reconciliation 1 new env (`LLAMA_SERVER_CACHE_KEEP`, documented in `DIAGNOSTIC.md` §15).  `CONTRIBUTORS.md` PR #666 row (`register`); submission archived under `archive/work/pr-666-prompt-cache-keep-restored-r657/`.

**Evidence (tree `dd3dec988ebb718113901efdf5326fbc885f6e81`, derived tip `7b94f9c5d`, release `v20-9c6a37dab-r660`).**  `scripts/validate-set.sh` PASS (strict 21/21 fresh-tarball apply, tree match, whitespace check 15, closure 17 within ratchet 32, block syntax 73 within 76, rung 0 unexplained / 1 new env, hub churn 0, credit 66 handles / 247 rows / 0 debt, numeric register 62 rows); whole-set `all` build rc 0 at derived tip `7b94f9c5d` on gfx1201, gfx1100 (`fingon`) and gfx1151 (`halo`), each applying tree `dd3dec988ebb718113901efdf5326fbc885f6e81`; `scripts/gate-cache-ram.sh` full PASS (5 arms: `limit` worst reserved 2016.4/2048 MiB, `evict` 983.6/1024 MiB with 28 evictions, `reuseoff` 1622.6/2048 MiB, reuse census 5/7/0, `keep` second request `cache_n=600 prompt_n=3`, `keepoff` `cache_n=0 prompt_n=603`, journal clean); `scripts/gate-cache-disk.sh` PASS 18/18; `scripts/gate-park-idle-slots.sh` PASS (3-GPU tensor default: 8 park / 6 unpark, post-concurrency compaction, E == lazyoff, journal clean); `scripts/gate-ckpt-reuse.sh` PASS (3 restored kept, 5 vs 8 created, A1-A4 identical); `scripts/gate-server-text-reuse.sh` PASS 20/20 (multi-slot pin1 9 of 3058, no splice); `scripts/gate-kv-admit.sh` PASS (10 prompt-cache restores, journal clean); canonical `gate-prefill-logits.sh` **-0.000000 / 100.000 %** (NemoChonk MXFP4 2-device tensor q8_0 `--ctx 512 --chunks 2 --ub 2048`, pinned, base `r657-prefill-r656.kld`, journal clean); coherence Qwen3.5-4B Q8_0 `111 chars sha=7e6229b260f6` (1 GPU and 3-GPU tensor), gfx1100 9B `116 chars sha=0fcee4c7c9cb`, gfx1151 4B `111 chars sha=7e6229b260f6`; `check-gen-docs.sh` PASS, `check-shlib-symbols.sh` 16/16, `check-windows-paths.sh` (8165 paths) / `check-windows-portability.sh` PASS, `build-containers.sh --check-module` covers all 11 image arches, `gate-optional-build.sh` SKIP (0 optional artifacts), `check-offline-tests.sh` PASS (4 environment-exempt).  Submission archived at `archive/work/pr-666-prompt-cache-keep-restored-r657/`.

### 261227.001 amendment (r659, GitHub issue #668, register @geekyjackson): `pool_stack_push` records the pool's `actual_size`, not the requested byte count (`0000` + `0006` + `0012` + `0014` + `0016`)

**What it carries.**  `ggml_backend_cuda_context::pool_stack_push()` stored the requested byte count, but the
pool rounds each allocation to its own extent (`ggml_cuda_pool_vmm` 128 B, legacy look-ahead, wide band the
request) and returns that extent as `ggml_cuda_pool_alloc::actual_size`; `is_newest()` compares `ptr + size`
with the pool top and `free()` subtracts `actual_size`.  The MMB k-quant activation cache
(`mmb_fp8_act_acquire()`) computes `total_bytes = align256(T*K) + (K>>6)*T*8`, which for K=6656 is `7488*T`:
an odd prefill batch leaves 64 B modulo 128, so `is_newest()` failed and killed cache blocks never popped
(issue #668: 131 dead allocations / 1522.6 MiB at batch 923 and 3343.7 MiB at 2027 on gfx1100, then OOM in
`q8_1_cache_get`; `GGML_CUDA_MMB_KQUANT_I8=0` avoided the cache).  Every call site now passes `buf->actual_size`:
`mmb_fp8_act_acquire` (`0006`), the hyper-conn base copy in `hyperconn.cu` (`0012`), `bf16_src1_cache_put` and
the contract comment on `pool_stack_push` (`0014`), and `mmb_cache_insert` / `ggml_cuda_mmb_slot_reserve`
(`0016`).  Block `0000` also drops the trailing blank line at EOF from
`ggml/src/ggml-cuda/gated_delta_net_chunked_bf16.cu` (block `0005`'s hunk context follows): that tree made
`git am` warn `new blank line at EOF`, and `scripts/check-patch-whitespace.sh` is now `validate-set.sh`
check 15 and a `make-patches.sh` gate so a whitespace warning cannot ship again.  No new block, env var, CLI
option, `#define` or numeric register row.

**Evidence (tree `9dc4b25ed16414e8d4f1988fda0c331a4810b83f`, derived tip `2580f1885`, release
`v20-9c6a37dab-r659`).**  Reproduced on gfx1201 with Glimmer 1.5 30B UD-Q4_K_XL (859-token prompt, server
splits 146 + 709 odd): `POOL_STACK_CENSUS dev=0 live=2 dead=139/1210.1 bytes=1230.3 MiB | ... mmb=2/20.3`
pre-fix, and `dead=0/0.0 bytes=20.3 MiB` after the fix; an even 960-token prompt (810-token second graph) read
`dead=0` before the fix.  Default and `GGML_CUDA_MMB_KQUANT_I8=0` read one greedy text (`72 chars
sha=11feb1a77b52`) on Glimmer; coherence Qwen3.5-4B `111 chars sha=7e6229b260f6`; canonical prefill-logit gate
vs the recorded r656 base **0.001165 / 99.216 % PASS** (journal clean).  Whole-set `all` build rc 0 at derived tip `2580f1885` on gfx1201, gfx1100 (`fingon`) and gfx1151 (`halo`); the same Glimmer 859-token prompt (odd 709-token graph) read `dead=0/0.0 bytes=20.3 MiB` on all three; coherence gfx1100 9B `116 chars sha=0fcee4c7c9cb`, gfx1151 4B `111 chars sha=7e6229b260f6`.  Records:
`WORKLOG.md` 261227.001, `INVARIANTS.md` r659, `CONTRIBUTORS.md` issue #668,
`benchmarks/2026-12-27-r659-pool-stack-actual-size.md`.

### 261226.028 amendment (r658, contributor PR #665, register @briansp2020): unified-KV out-of-order compaction moves cells in bulk (`0012` + `0014`)

**What it carries.**  Block `0012` (`src/llama-kv-park.cpp`, `src/llama-kv-cells.h`, `src/llama-kv-cache.h`,
`tests/test-kv-cache.cpp`) adds `llama_kv_cache::cells_move()` -- reads each layer's K/V rows in coalesced
ranges (read-ahead capped at 2x moved rows), reorders them in host memory and writes each tensor once -- and
`llama_kv_cells::mv(src, dst)` for bulk cell metadata; `park_move()` uses `cells_move()` beyond 32 block copies;
`seq_compact()` keeps block moves for an in-order layout within that budget, leaves leading in-place cells alone,
and uses `cells_move()` for a non-monotonic or many-piece layout, removing the scratch cell and its full-cache
refusal.  Block `0014` adds `cells_move()`'s `kv_pool_invalidate()` call beside `park_move()`'s (the attendance
pool edge; closure stays 17 within ratchet 32).  `tests/test-kv-cache.cpp` gains the bulk-`mv` metadata case.
No new block, env var, CLI option, `#define`, numeric register row or `TODO.md` change; block `0012`/`0014`
commit messages carry the r658 note.

**Evidence (tree `9fd90179aa796b766249b17c967f6945e35de01b`, derived tip `1458c6e73`, release `v20-9c6a37dab-r658`).**
`scripts/validate-set.sh` PASS (strict 21/21, tree match, closure 17 within 32, block syntax 73 within 76, rung 0
unexplained, hub churn 0, credit 0 debt, numeric 62 rows); whole-set `all` build rc 0 on gfx1201, gfx1100
(`fingon`) and gfx1151 (`halo`); `gate-park-idle-slots.sh` PASS on 3-GPU tensor default (8 park / 6 unpark,
post-concurrency compaction traced, E == lazyoff), 1-GPU tensor q8_0/27B and 2-GPU layer q8_0/27B, journal clean;
`gate-ckpt-reuse.sh` PASS; `gate-state-pipe.sh` PASS; `gate-prefill-logits.sh` **-0.000000 / 100.000 %**
(NemoChonk MXFP4 2-device tensor q8_0 `--ctx 512 --chunks 2 --ub 2048`, pinned, journal clean); coherence
Qwen3.5-4B Q8_0 `111 chars sha=7e6229b260f6` (1 GPU and 3-GPU tensor), gfx1100 9B `116 chars sha=0fcee4c7c9cb`,
gfx1151 4B `111 chars sha=7e6229b260f6`; `test-kv-cache` rc 0 on all three; `check-gen-docs.sh`,
`check-shlib-symbols.sh` (16/16), `check-windows-paths.sh`, `check-windows-portability.sh`,
`build-containers.sh --check-module` and `check-offline-tests.sh` PASS.  Local 5 260-cell 44-block compaction
A/B: 1 GPU 0.266 -> 0.262 s, 2-GPU layer 0.315 -> 0.311 s, 2-GPU tensor 0.527 -> 0.339 s (32 kept).
The initial gfx1151 failure was a stale-build artifact on `halo` (its build script predated r649's ccache
depend-mode update); updating it and a clean rebuild passes.  Submission archived at
`archive/work/pr-665-kv-park-bulk-move-r656/`.

### 261226.026 amendment (r657, no external contribution): NemoChonk deep-context decode cliff — fused filtered indexer limited to prefill widths + decode/verify dense top-k mask fallback (`0012`)

**What it carries.**  Block `0012` only (`src/models/nemochonk.cpp` `build_indexer_top_k` and
`src/llama-graph.cpp` `build_attn`; both lines were introduced by the r656 NemoChonk promotion, not upstream
`9c6a37dab`).  (1) `GGML_OP_LIGHTNING_INDEXER_TOPK` is used only for `tokens >= 64`; narrow batches (decode,
MTP verify, short ubatch tails) take the dense reference `ggml_lightning_indexer` + `ggml_top_k` because the
fused op's sample/filter grid (`ceil(n_tokens/8)` blocks, one warp per token) collapsed to one block per layer
at decode, serially scanning the 65K KV cache (65K decode 19.3 t/s filtered vs 61.4 t/s dense reference; after
the fix **64.4 t/s** at 65K, 131K **57.1 t/s**, vs 19.6 t/s at 65K before).  (2) `build_attn` takes the direct
sparse top-k path only for `n_tokens > 8`; the decode/verify band (`n_tokens <= 8`, where the q8_0 KV cache
dispatches to the dense tile kernel that cannot consume `sparse_topk`, and RDNA4 sparse MMA needs `ncols >= 16`)
now builds the existing dense top-k mask fallback so the model's top-k selection is honoured.  No new block,
renumbering, env var, CLI option, define, numeric register row or `TODO.md` change; block `0012` commit message
carries the r657 note.  Re-cut facts unchanged: closure 17 within ratchet 32, block syntax 73 within 76, hub
churn OK, rung reconciliation 0 unexplained (0 new files/defines/envs/options).

**Evidence (tree `8a2ff8c941a86ca008bf43b49a8503e7f63ff2be`, derived tip `ed9f71fc4`, release
`v20-9c6a37dab-r657`).**  `scripts/validate-set.sh` PASS (strict 21/21, tree match, rung 0 unexplained / 4
allowed rows, closure 17 within 32, block syntax 73 within 76, hub churn OK, credit 0 debt, numeric register 62
rows); `check-rung-file-sets.py` 0 unexplained; `check-gen-docs.sh`, `check-shlib-symbols.sh` (16/16),
`check-windows-paths.sh`, `check-windows-portability.sh`, `check-credit.sh` PASS.  Prefill-logit vs the r656
base on NemoChonk MXFP4 2-device `-sm tensor` (`--kv q8_0 --ctx 512 --chunks 2 --ub 2048`, pinned
`MOE_EXPERT_HEATMAP=load ROCBLAS_USE_HIPBLASLT=0`): **mean KLD -0.000000 / same-top-p 100.000 %** (1024 tokens,
journal clean).  Gate 74 `gate-nemochonk-tensor-split.sh` **PASS** (3-device UD-Q8_K_XL plain/MTP
`sha=7237543b6dda` + rollback clamp; 2-device UD-Q4_K_XL default/all-off `sha=7237543b6dda`, MTP-3
`sha=7c30b7613866`, all fold censuses and kill switches; Qwen3.8 Q6_K MTP-3 `sha=d6b95785f1b4`; no GPU
faults).  Pinned 8K NemoChonk MXFP4 greedy text: default == dense reference (`SPARSE_ATTN=0`) == MTP-3
(plain/MTP) `89 chars sha=d7202f8ede4d`.  Server smoke with the exact `runme` flags (2-device tensor, 131K,
unified KV, checkpoints, cache-ram 0) healthy and clean; coherence Qwen3.5-4B `100 chars sha=1c5d32ac537d`;
GPU journal clean.  Detail: `benchmarks/2026-12-26-r657-nemochonk-decode-fix.md`, `WORKLOG.md` 261226.026,
`INVARIANTS.md` r657, `DIAGNOSTIC.md`/`ENVIRONMENT.md` §70, `archive/work/nemochonk-prefill/MEASUREMENTS.md` §25.

### 261226.024 amendment (r656, no external contribution): NemoChonk prefill campaign subset promoted from `archive/work/nemochonk-prefill/` — sparse attention, filtered indexer, RDNA4 MXFP4 grouped experts, GDN/STEP 6 folds, derived kq mask and staging fixes (`0000` + `0004` + `0005` + `0006` + `0007` + `0010` + `0012` + `0016`)

**What it carries.**  The maintainer-approved promotion of the validated NemoChonk prefill campaign subset (STEP 1-6 bits 0-12 + the derived causal kq mask; the refuted STEP 4 bits 2/3 and STEP 5 bit 1 are NOT promoted; the campaign stays OPEN).  No new block, no renumbering, no new CLI option and no `TODO.md` change; the feature code is folded into the existing LAYER blocks by line ownership, and the promoted chain is 21 proper commits from `9c6a37dab` (final tree `a597a4b88d26eccda3db9ce0f240b45127350ee9`, derived tip `73de104ef`, release `v20-9c6a37dab-r656`):
* **block `0000`** — shared op/interface layer: `GGML_OP_LIGHTNING_INDEXER_TOPK` in `ggml.h`, the delivery-only declarations moved to `ggml-ext.h` (`ggml_flash_attn_ext_set_sparse_topk`, `ggml_lightning_indexer_top_k`, `ggml_lightning_indexer_top_k_set_config`, `ggml_lightning_indexer_top_k_add_kq_derived` and the `GGML_FA_EXT_SRC_SPARSE_TOPK` / `GGML_IDX_TOPK_SRC_KQ_DERIVED_*` slots), `ggml.c` op/params plumbing, RPC protocol patch version 13 / assert 111, CPU dispatch entry, Meta split handler for the new op, and the `test-backend-ops` op count 111 / group mapping.
* **block `0004`** — the FA family carries the direct sparse top-k attention path (`ggml_cuda_flash_attn_ext_sparse_from_topk` in `fattn.cu`, `fattn-common.cuh`, `fattn-mma-f16.cuh`), the sparse FA census, and the MQA sparse op test case.
* **block `0005`** — the GDN family carries the fused NemoChonk prefill conv + front kernels/matcher (`gdn-conv.cu`/`gdn-conv.cuh`, `nc_gdn_conv_front_{qk,v}_kernel`, alloc deps holding `x_root`/state/gate through the gate PAD), the `BV=32` rectangular BF16 chunked-GDN scan and the KKT K-row LDS staging (`gated_delta_net_chunked_bf16.cu`).
* **block `0006`** — the MoE family carries the RDNA4 exact MXFP4 grouped routed-expert path with tail-aware tiling (`mmb.cu`/`mmb.cuh`: `BN=128/96/64/32`, `GGML_CUDA_MMB_ROUTED_RDNA4=0` restores stock routed MMQ), the cross-split routed-activation Q8_1 producer/consumer cache and the `ggml_cuda_nemochonk_step6_mode()` helper naming every default-on STEP 6 kill switch.
* **block `0007`** — the small-kernels block carries the prefill hc read/write + RMS_NORM + BF16 src1 fusion (`nmx_hc_read_norm_prefill_f32`), the 128-thread GDN front form (`unary.cu`), the narrow RDNA4 `rms_norm_f32` one-warp form, the GDN prefill tail fusion (`norm.cu`) and the top-k helper changes.
* **block `0010`** — the indexer family carries the new `lightning-indexer-topk.cu`/`.cuh` filtered/streamed indexer + exact top-k op (candidate/sample/bound/top-k, masked-key skip, K-tile bound, once-per-call half2 pre-dequant, exact top-k tie rule), its CPU reference/op dispatch (`ggml-cpu/ops.cpp`/`ggml-cpu.c`), and the NemoChonk model wiring of the filtered-indexer switch.
* **block `0012`** — the model/loader/graph/context seams carry the `LLAMA_NEMOCHONK_SPARSE_ATTN` / `LLAMA_NEMOCHONK_FILTERED_INDEXER` switches and defaults, the `LLAMA_NEMOCHONK_DERIVED_MASK` derived causal kq visibility state (`cell_pos`/`tok_lo`/`tok_hi`) and its 2 % host compute-buffer margin, the `LLAMA_NEMOCHONK_STEP3` staging fixes, and `GGML_SCHED_SPLIT_AFTER_DOWN` in the scheduler split pass.
* **block `0016`** — the server/fusion block carries the prefill GDN front fold, the q|k|v direct-store concat matcher, the `ffn_act_f32` BF16 producer copy and the shared-mode fuse lines.

**Defaults and numeric policy.**  Every promoted beneficial mechanism is **default ON** behind its own named `FEATURE=0` kill switch (`DIAGNOSTIC.md` §70; `ENVIRONMENT.md` §70 pointer): `LLAMA_NEMOCHONK_SPARSE_ATTN`, `LLAMA_NEMOCHONK_FILTERED_INDEXER`, `LLAMA_NEMOCHONK_STEP3`, `GGML_CUDA_MMB_ROUTED_RDNA4`, `GGML_CUDA_FUSE_GDN_FRONT_PREFILL`, `GGML_CUDA_GDN_QKV_DIRECT`, `GGML_CUDA_MMB_ACT_Q8_XSPLIT`, `LLAMA_NEMOCHONK_INDEXER_MASK_SKIP`, `GGML_CUDA_GDN_FRONT_128T`, `GGML_CUDA_FUSE_HC_PREFILL_NORM`, `LLAMA_NEMOCHONK_DERIVED_MASK`, `LLAMA_NEMOCHONK_INDEXER_FILTER_OPT`, `GGML_SCHED_SPLIT_AFTER_DOWN`, `GGML_CUDA_RMS_NORM_NARROW`, `GGML_CUDA_GDN_SCAN_BV32`, `GGML_CUDA_GDN_TAIL_PREFILL`, `GGML_CUDA_GDN_KKT_STAGE_K`, `GGML_CUDA_FFN_ACT_BF16_PRODUCER`, `GGML_CUDA_GDN_CONV_FRONT_FUSE`.  The sparse-attention/filtered-indexer path is the one `family-switch` (`scripts/numeric-defaults.tsv` row `r656-nemochonk-sparse-attn`, `GREEDY-PURITY.md` §132/§46: confident 8K point base PPL 6.5213, control PPL 6.5258, candidate 0.000589 / 98.852 %, ub4096 control 0.000558 / 98.999 %, PASS; 32K KLD vs dense r646 base 0.000570 / 98.968 %, base PPL 6.2072); every other promoted mechanism is an `exact` row (0.000000 / 100.000 % or a bit-identical 8K kill-switch text arm, all `117 chars sha=77e8cc853f26`; the dense fallback reads `113 chars sha=08925572e725`).  The retained campaign censuses/diagnostics are catalogued in `DIAGNOSTIC.md` §70.  Old WIP bitmask names are retired/unread.

**Re-cut facts.**  `patches/FILE-SET-RETIREMENTS.tsv` gains 4 rows scoped to `v20-9c6a37dab-r655`: three `env` LOSS rows for block `0012` (`LLAMA_GRAPH_REUSE_DISABLE`, `LLAMA_KV_ROWS_DISABLE`, `LLAMA_MOE_RANDOM_ROUTING` are retained upstream base context lines, not lost) and one `file` SHRUNK row for block `0003` `ggml/src/ggml-cuda/ggml-cuda.cu` (line ownership re-derived by the re-cut, block `0003` adds 8 lines where it previously added 26, same final content).  Block closure reads 17 within ratchet 32 (8 pre-existing delivery-name inversions from line-ownership shifts: `GGML_ENV_STR` in `0000`<-`0001` x2, `sched_pipe_choose_bufs` `0000`<-`0019`, `batch_has_pos_2d` `0000`<-`0001`, `ggml_backend_dev_implements_kq_derived` `0000`<-`0013`, `ggml_backend_dev_moe_cache_preflight` `0008`<-`0013`, `ggml_cuda_low_free_warn` `0012`<-`0015`; no new NemoChonk symbol is an inversion and the ratchet is NOT raised); block syntax 73 within 76; hub-header churn OK (5 hub headers carry real code changes, declarations moved to `ggml-ext.h`).  Cross-backend consistency included: CPU reference `ggml_compute_forward_lightning_indexer_topk`, RPC protocol 13/assert 111, Meta split handler, `test-backend-ops` count/group, and `ggml-ext.h` includes in CPU/CUDA files.

**Evidence (tree `a597a4b88d26eccda3db9ce0f240b45127350ee9`, derived tip `73de104ef`, release `v20-9c6a37dab-r656`).**  `scripts/validate-set.sh` PASS (strict 21/21, tree match, closure 17 within 32, block syntax 73 within 76, rung 0 unexplained / 4 allowed rows, hub churn OK, credit 0 debt, numeric register 62 rows); `check-gen-docs.sh` PASS; `check-credit.sh` PASS; `check-rung-file-sets.py` PASS; `check-block-syntax.py` 73; `check-block-closure.py` 17; `check-hub-header-churn.py` OK; `check-offline-tests.sh` PASS (see `WORKLOG.md` 261226.024 for the run record); pinned 8K greedy text `117 chars sha=77e8cc853f26`, production-default 8K `110 chars sha=c9756d944848`; 8K/32K final-token logits vs §22 dumps `mean_KLD=0.000000 same_top1=True maxabs=0.000000`; 32K prefill-logit KLD `0.000570 / 98.968 % PASS` vs r646 base; family-switch 8K gate PASS (`0.000589 / 98.852 %`, control `0.000558 / 98.999 %`); MTP 8K plain == draft-mtp `77e8cc853f26`; `test-recurrent-state-depth` PASS (`total failures = 0`); 299K pinned `sched_reserve` ROCm0 compute buffer `4420.72 MiB` (+580.8 MiB held `x_root` from the conv+front alloc deps) + ROCm_Host `491.09 MiB`, auto-cache floor `8225.3 MiB`, final arena `17502.6 MiB` > floor, prompt eval `1222.9 tok/s` vs baseline `1116.79` (+9.5 %); decode `-n 1024` `47.04/47.08 tok/s` unchanged; shipping-default `llama-bench` 32K `4588.58 ± 13.27`, 64K `3941.25`, 131K `3216.28` tok/s (single-run session sanity, consistent with §22's 4511.5 / 3976.6 / 3302.0 within run-to-run spread); all 19 promoted kill switches individually restore the anchor (exact ones `77e8cc853f26`, sparse off `08925572e725`) and the all-off census run prints zero promoted census lines; key censuses fire on the default (`conv_front_fused`, `sparse FA ... mask=0.0 MiB derived=1`, `gdn_scan_bv32`, `kkt_stage_k`, `TAIL_PREFILL`, `ffn_act_bf16`, `PREFILL_NORM`, `gdn_front_b128`, `filter_opt`, `split-after-down`, `STEP5 qkv_direct_store`, `STEP3 pass census`, `MXFP4_EXPERT tiling=tail_32_64_96_128`).  The unreachable refuted STEP 4 arms (compact-order `compact_x`/`row_map` path and fixed-tiling mode bit 16/32 branches; `ggml_cuda_nemochonk_mxfp4_expert_mode()` returns only 0/1) remain compiled in `mmb.cu`/`mmb.cuh` as historically documented dead code -- no env can reach them; removing them is deferred so the validated tree stays byte-identical.  Campaign record: `archive/work/nemochonk-prefill/README.md`, `HANDOVER.md`, `MEASUREMENTS.md` §23 (campaign stays OPEN for STEP 6 leftovers and STEP 7); `benchmarks/2026-12-26-nemochonk-prefill-promotion.md`; `WORKLOG.md` 261226.024; `INVARIANTS.md` r656; `GREEDY-PURITY.md` §132; `DIAGNOSTIC.md`/`ENVIRONMENT.md` §70; `scripts/numeric-defaults.tsv` rows `r656-nemochonk-*`; `CONTRIBUTORS.md` unchanged (independent internal work, no new external credit).

### 261226.022 amendment (r655, TODO #496): r621's dense k-quant, routed MXFP4 and FFN-activation optimizations extended to RDNA3_0 and RDNA4 (`0006` + `0012` + `0016`)

**What it carries.**  Internal follow-up to r621 (`WORKLOG.md` 261224.001), no external contribution, no new block,
no renumbering, no new env var or option.  (1) **Dense exact k-quant INT8-WMMA** (`mmb_kquant_i8_supported_mm` in
block `0006`): runtime scope `GGML_CUDA_CC_IS_RDNA3_5` -> `RDNA3 || RDNA4` (gfx11/gfx12; the RDNA4 8-byte
`MMB_I8_FRAG_OFFSET(hi)=8*hi` / `MMB_I8_ACC_M(e,hi)=8*hi+e` shim already existed), and the fixed `Q6_K T <= 256`
cap is replaced by `ggml_cuda_should_use_mmq(t, cc, T, 0)` so the arm is admitted only where the arch's **own**
stock dense path is MMQ: RDNA3_5 Q6_K `T <= 256`, RDNA3_0 Q6_K `T <= 128` (`GGML_CUDA_Q6K_MMQ=1` extends only
where that opt-in routes MMQ), RDNA4 declines its default Q4_K/Q6_K `ne11 >= 1536` hipBLASLt-BF16 route and
runs there under `ROCBLAS_USE_HIPBLASLT=0` where stock is MMQ again; Q4_K/Q5_K on gfx11 stay exact at every
width.  (2) **Routed MXFP4 exact INT8-WMMA** (block `0012`, `mmb_routed_weight_ok` / `ggml_cuda_mmb_supported_mmid`
in `mmb.cu`): the RDNA3.5-only restriction is removed so `gfx1100` also takes WTYPE 2; the earlier
`GGML_CUDA_CC_IS_RDNA3(cc)` gate keeps RDNA4 on its `routed=0` default / stock MMQ, and `mmq-moe-kq-f16.cu`
is untouched (routed MXFP4 on RDNA4 is deliberately deferred; it was not added to that RDNA4 exact k-quant/IQ
owner).  (3) **Fused FFN activation** (block `0006` `mmb_ffn_act_q8_1_impl` and block `0016`
`ggml_cuda_ffn_act_f32_try_fuse` in `ggml-cuda-try-fuse.cu`): scope `GGML_CUDA_CC_IS_RDNA3_5` -> `RDNA3 || RDNA4`;
the older RDNA4 decode-side `GGML_CUDA_FFN_ACT_Q8_1`/`ggml_cuda_ffn_act_q8_1_try_fuse` keeps its order and
default.  Block commits `0006`/`0012`/`0016` carry the r655 note.

**Evidence (tree `de2ca0be3fd4a010c9e234e7c6e64129886b31a2`, derived tip `b03bdd0ac`, release `v20-9c6a37dab-r655`).**
Prefill-logit exact vs the kill switches (`ROCBLAS_USE_HIPBLASLT=0`): gfx1100 Q4_K_M vs
`GGML_CUDA_MMB_KQUANT_I8=0` **-0.000011 / 100.000 %** (Q5_K point **-0.000012 / 100.000 %**, Q6_K `-ub 128`
**0.000001 / 100.000 %**), routed MXFP4 NemoChonk MXFP4 `-ncmoe 32` vs `GGML_CUDA_MMB_ROUTED=0` **0.000000 /
100.000 %** (gpt-oss-20B-MXFP4_MOE full-GPU **-0.000000 / 99.902 %**, one near-tie), FFN pair off **0.000000 /
100.000 %**; gfx1201 Q4_K_M / Q5_K / Q6_K **-0.000000 / 100.000 %** (Q5_K **0.000001 / 100.000 %**) and
NemoChonk UD-Q4_K_XL 3-device tensor FFN pair **-0.000000 / 100.000 %**.  Same-build `llama-bench` A/B pinned:
gfx1100 `gpt-oss-20B-MXFP4_MOE` pp512/pp2048 **+25.7 % / +14.2 %**, Q4_K_M +0.1 % / +0.7 %; gfx1201 Q4_K_M
+1.3 % / +0.1 % (default RDNA4 large-T Q4_K/Q6_K keeps hipBLASLt).  `test-backend-ops` full `MUL_MAT`
3796/3796 and `MUL_MAT_ID` 1805/1805 on gfx1100 and gfx1201, filtered Q4_K/Q5_K/Q6_K/MXFP4 matrices pass on
gfx1100/gfx1201/gfx1151; coherence 4B `7e6229b260f6` (1 GPU / 3-GPU tensor, gfx1201; halo 4B), gfx1100 9B
`0fcee4c7c9cb`.  Whole-set builds rc 0 on gfx1201/gfx1100/gfx1151; `validate-set.sh` PASS; `check-shlib-symbols.sh`,
`check-gen-docs.sh`, `check-offline-tests.sh` and Windows/header lints PASS.  Records: `WORKLOG.md` 261226.022,
`INVARIANTS.md` r655, `benchmarks/2026-12-26-r655-rdna3-rdna4-extensions.md`, `TODO.md` #496 retired, numeric rows
`r655-*`.

### 261226.018 amendment (r654, contributor PR #661, register @overdoingism): the Q8_1 cache's view-key walk compares with the next tensor before stepping (`0000` + `0012`)

**What it carries.**  The Q8_1 activation cache's view-key walk stops at the first pointer change, but the pre-r654 loop compared `src1->data` with the key it already stood on (`src1` itself on the first turn), so the condition was always true and the walk always took one step: an offset view was keyed on its parent (the root) while the arena was filled from the view's own pointer, and two offset views of one parent with the same row layout shared one entry (the second `MUL_MAT` computed with the first's rows).  All seven sites now compare with the next tensor (`while (src1_key->view_src != nullptr && src1->data == src1_key->view_src->data) src1_key = src1_key->view_src;`): block `0000` carries six (`mmvq.cu` x4, `unary.cu` x2) plus the new `test-backend-ops` case `test_mul_mat_offset_views` (`MUL_MAT_OFFSET_VIEWS`: two offset views of one computed parent in one graph, Q4_K/Q5_K/Q8_0, 1/2/4/8 rows, offsets 0/8 and 8/16); block `0012` carries the RDNA3_0-only `mmvq.cu` `x2_half` repacked-activation site.  Offset-free views keep sharing their root's entry.  No new block, env var, CLI option, `#define` or arithmetic change; no hub header touched.  `GREEDY-PURITY.md` §55's rule expression is corrected; gate 82 `scripts/gate-q8-1-cache-lifetime.sh` gains an offset-view arm (`test-backend-ops -o MUL_MAT_OFFSET_VIEWS`, `TEST_BACKEND_OPS` override).

**Evidence (tree `0141444df7d464456b47c98cbd132e0107782031`, gfx1201 / ROCm 10.2).**  `MUL_MAT_OFFSET_VIEWS` reads 0/24 on r653 and 24/24 on r654; `MUL_MAT` 3796/3796; `--check-groups` 40637/40637.  No fleet model was found to deliver an offset view as a `MUL_MAT` `src1`, so this is a latent correctness repair with no visible text symptom: canonical `gate-prefill-logits.sh` **0.000000 / 100.000 %** and coherence unchanged (4B `7e6229b260f6` on 1 GPU / 3-GPU tensor, gfx1100 9B `0fcee4c7c9cb`, gfx1151 4B `7e6229b260f6`).  Gate 82 PASS including the new offset-view arm (Qwen4-35B-A3B Q8_0, PPL 3.7064 +/- 0.39011, two fresh CLI starts `c5ab6d894de5`, GPU journal clean); `validate-set.sh` PASS; whole-set `all` build rc 0 on gfx1201/gfx1100/gfx1151 (`MUL_MAT_OFFSET_VIEWS` 24/24 on all three); `check-offline-tests.sh`, `check-gen-docs.sh`, `check-shlib-symbols.sh` 16/16, Windows lints and `build-containers.sh --check-module` PASS.  Records: `WORKLOG.md` 261226.018, `INVARIANTS.md` r654, `CONTRIBUTORS.md` PR #661, `benchmarks/2026-12-26-pr661-q8-1-key-offset-view.md`, `archive/work/pr-661-q8-1-key-offset-view-r647/`.

### 261226.016 amendment (r653, contributor PR #660, register @overdoingism): Gemma 4 KV-shared layers keep the packed kq mask, and a fused-op probe graph is capped at `n_ubatch` tokens a sequence (`0012`)

**What it carries.**  In `src/llama-context.cpp` (block `0012`): (a) `resolve_fused_ops()` disables the derived kq mask for `LLAMA_ARCH_GEMMA4` when `0 < n_layer_kv_from_start < n_layer()` and logs `derived kq mask disabled (Gemma 4 reads the packed mask on the host to prune KV-shared layers)`.  `llm_graph_input_gemma4_prune::set_input` (upstream #32342) reads the packed mask on the host to prune token rows before the first KV-shared layer; the derived form leaves that packed mask with no graph consumer (so no buffer) and the read asserts at `src/models/gemma4.cpp:654`.  This is TODO #498 option (c) (the maintainer's decision, 2026-12-26): restrict the derived path for this shape and leave the upstream-owned model file untouched.  Gemma 4 sizes with no shared KV (12B/26B/31B) and every other arch keep the derived form; on shared-layer sizes (E2B/E4B) the packed mask returns at the submitter's measured cost (E2B, `-c 8192 -ub 512`: device 58.96 -> 68.81 MiB, host 32.59 -> 41.55 MiB).  (b) the probe reserve computes `n_tokens_probe = std::min(probe.n_tokens_per_seq, cparams.n_ubatch) * n_seqs_probe`: with `n_ubatch` below 64 (e.g. 2 for the upstream MoE-cache test rows) the derived-kq-mask probe no longer builds a 64-token-a-sequence graph, which exceeded `llama_moe_cache`'s 32-token `max_batch` and failed context creation.  `n_ubatch >= 64` is unchanged (including the many-stream probe).  No new block, env var, CLI option or arithmetic change; no hub header touched.

**Evidence (tree `e7c9736c7d2ef6f0f177712317d8572eb8104676`, gfx1201 / ROCm 10.2).**  Pre-fix reproduced `test-llama-archs -a gemma4` abort at `gemma4.cpp:654`, and a real Gemma 4 E4B (UD-Q8_0, 18 shared KV layers) `llama-bench -p 64,512 -n 0` and `llama-cli --ctx-checkpoints 0` both aborted at the same assert; after the fix both complete, `test-llama-archs -a gemma4` is 10/10 and `-a deepseek2` is 10/10 including `MoE cache, non-host` (7 rows on gfx1100).  `resolve_fused_ops()` logs the disable line on the Gemma 4 fixture and on E4B; Gemma 4 12B (0 shared layers) keeps `derived kq mask flash attention enabled`.  Gate **35** `scripts/gate-fused-probe-splits.sh` gained a `gemma4` regression fixture (`PROBE_AUDIT`-independent, checks the log line and no abort) and PASSES both fixture-only and full (3-device STEW675-IQ4_NL arms, DRAFT disabled); the deepseek2 non-host fixture is verified on gfx1201/gfx1100 but not added to gate 35 because its synthetic non-host buffer is not portable to the APU (gfx1151 fails model load with `Bad address` before the context path).  Gates: `validate-set.sh` PASS; whole-set `all` build rc 0 on gfx1201/gfx1100/gfx1151; canonical `gate-prefill-logits.sh` **0.000000 / 100.000 %**; `check-offline-tests.sh` PASS; `check-gen-docs.sh` PASS; `check-shlib-symbols.sh` 16/16; coherence 4B `7e6229b260f6` (1 GPU / 3-GPU tensor), gfx1100 9B `0fcee4c7c9cb`, gfx1151 4B `7e6229b260f6`.  Records: `WORKLOG.md` 261226.016, `INVARIANTS.md` r653, `CONTRIBUTORS.md` PR #660, `benchmarks/2026-12-26-pr660-fused-op-probes.md`, `archive/work/pr-660-fused-op-probes-r647/`.

### 261226.014 amendment (r652, GitHub issue #663, register @zbldr): auto MoE-cache preflight re-runs with the derived draft reserve, and an AUTO slab creation shortfall falls back to the plain no-slab arena (`0012`)

**What it carries.**  In `ggml/src/ggml-cuda/moe-expert-cache.cu` (block `0012`): `moe_cache_preflight` now allows a decline it caused (`g_preflight_disabled`) to be re-evaluated when a later call has a strictly smaller aux reserve (the load-time call can only charge the flat `LLAMA_MOE_CACHE_AUX_RESERVE_MIB_DEFAULT=3584`, while `common` derives the embedded MTP head's real reserve), re-arming for that call and replacing the pessimistic aux high-water if it accepts; a same-aux call in the same sweep, and an operator/shared-pool disable, still stay off.  In `ggml/src/ggml-cuda/ggml-cuda-slab.cu` / `ggml-cuda-vmm.h` / `ggml-cuda.cu`: `ggml_cuda_slab` records `fit_failed` on a creation fit failure (reserve + two chunks, or work buffer after reserve) and exposes `ggml_cuda_slab_fit_failed()`; the `declined` branch of the CUDA buffer allocator lets an AUTO budget fall back to the plain no-slab automatic arena (`ggml_cuda_slab_plain_fallback_begin()`), logging `falling back to the plain (no-slab) path with the automatic raw expert-cache arena`, while a creatable slab that cannot host work + the minimum arena (`cache_unusable`, issue #136) still streams and an explicit small budget keeps its bounded plain fallback.  No new block, env var, CLI option, `#define` or arithmetic change.

**Evidence (tree `2969f5191612fd7475855990d8442451480469c4`, gfx1201 / ROCm 10.2).**  Reproduced on Qwen3.6-35B-A3B UD-Q3_K_M with `gpu-ballast --leave-free 15.8`, `-ngl 99 -c 65536 -b/-ub 512 -fa on -ncmoe 8 -lme auto --spec-type draft-mtp --spec-draft-n-max 3`: pre-fix the load-time flat-3584 preflight disabled the cache and the derived 717 MiB call was skipped; with the env workaround the slab fit failed (`FREE 1726 < reserve 2252`) and disabled the cache.  After the fix: load-time decline -> `auto cache preflight: projected arena 1335.2 MiB >= floor 531.7; cache stays on` -> slab `falling back to the plain (no-slab) path with the automatic raw expert-cache arena` -> `tables=24`, greedy text `73 chars sha=86b7f9b5aa80` identical to `MOE_EXPERT_CACHE_MIB=0`, generation 135.2 vs 90.4 t/s (+49.5 %).  On gfx1100 (`fingon`) the same shape on Qwen3.6 IQ3_S logs the decline then re-accept, and `GGML_CUDA_SLAB_HEADROOM_MIB=999999` forces the AUTO plain fallback (`tables=120`) while `GGML_CUDA_SLAB_MIN_ARENA_MIB=999999` still streams.  Gates: `validate-set.sh` PASS; gate 68 PASS with new G6/G7 (AUTO creation shortfall falls back, reads T0); gate 78 PASS (`7a8734a9f1a6`); canonical prefill-logit **0.000000 / 100.000 %**; whole-set builds rc 0 on gfx1201/gfx1100/gfx1151; coherence 4B `7e6229b260f6` (1 GPU / 3-GPU tensor), gfx1100 9B `0fcee4c7c9cb`, gfx1151 4B `7e6229b260f6`.  Records: `WORKLOG.md` 261226.014, `INVARIANTS.md` r652, `CONTRIBUTORS.md` issue #663, `benchmarks/2026-12-26-issue663-moe-cache-preflight-slab-fallback.md`.

### 261226.012 amendment (r651, GitHub issue #662, register @zbldr): mixed type-pinned expert sets keep eligible layers at identity in a small arena, and looped-layer aliases resolve (`0012`)

**What it carries.**  In `ggml/src/ggml-cuda/moe-expert-cache.cu` (block `0012`): (a) the identity placement pass is allowed to run when type-pinned (`need_full`) tables are present instead of being suppressed by `MOE_EXPERT_CACHE_NONCLIFF`; the non-cliff fallback is skipped when every eligible layer is already at full slots; eligible layers are allocated before type-pinned layers so a kept pinned table cannot consume their planned slab range.  This prevents the pinned-bytes deduction from shrinking the small NVFP4 layers from full identity to a partial remap (or 0 slots) when the large BF16 pinned layers dominate the slab (Inkling-2-Mini UD-Q8_K_XL: four 546.8 MiB NVFP4 + four 1944 MiB BF16 layers, 2187 MiB arena).  (b) `alias_find_checked` validates the alias layer from the key tensor's own `blk.N` name (falling back to the op layer), so an `inkling2_loop` virtual cache slot resolves its physical table instead of being refused as stale and re-filled through `moe_cache_repair_copy` every ubatch/fusion.  No new block, env var, option or arithmetic change; the r474 `need_full` full-or-uncached invariant is unchanged.

**Evidence (gfx1201 / ROCm 10.2, tree `0408db67dddcf4c9c552c142a50fc41fafd1fc0c`).**  Mixed pinned-set planner reproduced with Inkling-2-Mini Q8_0 `-ncmoe 8` and the slab arena capped: default non-cliff `slots 0/0, zero_layers=4` 17.9 t/s vs `MOE_EXPERT_CACHE_NONCLIFF=0` 3/4 full identity 24.7 t/s; fixed default matches 3/4 full identity and timing.  Looped alias fix on the same model with an explicit 2187 MiB arena: `moe_cache_repair_copy` 48 -> 0 (`broken=0 repaired=0`), prefill 353.9 -> 413.1 t/s, decode 5.4 -> 26.6 t/s, greedy text `68 chars sha=e7c281cdfdd9` equal to the cache-off arm.  Gates: `validate-set.sh` PASS; gate 78 `gate-moe-sizing.sh` PASS (`7a8734a9f1a6`); gate 34 `gate-moe-promise.sh` PASS (`c16ca3874bc2`); canonical `gate-prefill-logits.sh` 0.000000 / 100.000 %; coherence 4B `1c5d32ac537d` (1 GPU / 3-GPU tensor), gfx1100 9B `aa6691ba9089`, gfx1151 4B `1c5d32ac537d`; whole-set builds rc 0 on gfx1201/gfx1100/gfx1151.  Records: `WORKLOG.md` 261226.012, `INVARIANTS.md` r651, `CONTRIBUTORS.md` issue #662, `benchmarks/2026-12-26-issue662-moe-pinned-identity.md`.

### 261226.010 amendment (r650, contributor PR #658, register @Radu0120): RDNA3_0 head-128 GQA-16 attention also for iq4_nl K/V -- opt-in default OFF (`0016`)

**What it carries.**  PR #658 (`@Radu0120`, base r641) extends the RDNA3_0-only head-128 GQA-16 WMMA flash-attention kernel (`fattn-prefill-rdna3.cu`, block `0016`; r638) from `q8_0` K/V to also read **`iq4_nl` K/V** (K and V must have the same type; prefill `n_q >= 192`, decode/verify `n_q <= 8` with `K->ne[1] >= 64`).  The loader is a small per-cache-type struct: an 8-byte `iq4_nl` load carries 16 values in two halves of the row, the 16-entry codebook is looked up in registers with `v_perm_b32` (entries biased +128, the same idiom as the r614 `ggml_cuda_fattn_dequantize_iq4_nl_chunk`), and the score math, mask bias and fixed 96-part decode split are unchanged.  `tests/test-backend-ops/attention.cpp` gains the r638 head-128 GQA-16 cases for `iq4_nl` (packed and derived masks, prefill/multi-stream) and `iq4_nl` decode/verify widths 1/4/8 with both mask forms.

**Default OFF -- numeric policy.**  The `q8_0` arm stays default ON, but the `iq4_nl` extension is a **lossy numeric arm**: reproduced on gfx1100 (`fingon`, ROCm 10.2, Glimmer 5 30B UD-Q4_K_XL, `--kv iq4_nl`, default off vs on) it reads prefill `--ctx 2048 --chunks 8 --ub 1024` mean KLD **0.011273** / same-top-p **95.601 %** (base PPL 5.4199) and decode `--ctx 512 --chunks 8 --ub 8` mean KLD **0.010155** / **94.608 %** (base PPL 7.6501) -- both over the delivery's 0.005 / 98.0 % fidelity limits (the contributor's Windows r641 point likewise read ~0.0133 / 95.8 % prefill and ~0.0141 / 95.2 % decode, with a same-kernel ubatch control at ~0.0129, i.e. the cache type's own divergence class).  The maintainer's decision (2026-12-26): **ship as opt-in, default OFF** behind `GGML_CUDA_ATTN_RDNA3_IQ4NL=1` (no new block; no default flip), documented in `HIGH-SPEED.md` as a speed-at-cost-of-fidelity mechanism, with numeric register rows `r650-pp-attn-rdna3-iq4nl` / `r650-dec-attn-rdna3-iq4nl` (`opt-in`, `reported`) and `GREEDY-PURITY.md` §131.  The existing `GGML_CUDA_PP_ATTN_RDNA3` / `GGML_CUDA_DEC_ATTN_RDNA3` kill switches still disable the whole kernel (q8_0 and iq4_nl); the opt-in only admits `iq4_nl` K/V into it.  Default-off inertness is the contract: the default iq4_nl path is the generic tile/MMA dispatch and reads the same text as `GGML_CUDA_PP_ATTN_RDNA3=0`; other arches ignore the variable entirely.

**Gate and validation.**  Gate **84** `scripts/gate-rdna3-gqa16-attn.sh` is extended on gfx1100 with the iq4_nl default-off vs opt-in width probe (`P=4096 ub=512`, both PASS and the opt-in arm hashes must move), the default/PP-off/opt-in greedy text arms (default == PP-off, opt-in exits 0 with text), and `test-backend-ops -o FLASH_ATTN_EXT -p iq4_nl` with the opt-in on; other arches assert the iq4_nl greedy text is unchanged by the opt-in.  `scripts/numeric-defaults.tsv` gains the two opt-in rows; `ENVIRONMENT.md` §8, `DIAGNOSTIC.md` §8, `HIGH-SPEED.md`, `patches/README.md`, `CONTRIBUTORS.md` (`@Radu0120`, PR #658, `register`), `MANIFESTS.md` gate 84, `INVARIANTS.md` r650, `benchmarks/2026-12-26-pr658-rdna3-gqa16-iq4nl.md` and `archive/work/pr-658-gfx1100-head128-iq4nl-r641/` carry the record.  The contributor's PR branch was merged into `main` first (commit `1194421c`, the formal merged-PR acknowledgement) and the adapted code folded by line ownership into block `0016`; no block added, renumbered or retired, no hub header touched.  Validation: `validate-set.sh` PASS; whole-set `all` build rc 0 on gfx1201/gfx1100/gfx1101; gate 84 PASS on gfx1100 (`fingon`) and gfx1201; `test-backend-ops -o FLASH_ATTN_EXT -p iq4_nl` 398/398 on gfx1100 with the opt-in; prefill-logit canonical **0.000000 / 100.000 %** (opt-in off default unchanged); gfx1100 opt-in `llama-bench` pp32768 **+8.1 %** (1051.11 -> 1136.12 t/s, fits the contributor's +7 % order); cross-arch gfx1151 build/coherence green.  The contributor's Windows/ROCm 10.3a long-context (64K..120K) and step-of-4 measurements remain theirs.

### 261226.008 amendment (r649, GitHub issue #659, register @overdoingism): HIP compiler dependency files and ccache depend mode prevent stale device-only objects (`0001` + build scripts/docs)

**What it carries.**  ccache's default direct mode falls back to hashing `clang -E`; for a HIP file `-E` emits only the host pass, so an edit inside `#ifdef __HIP_DEVICE_COMPILE__` (or an architecture `#if`) that keeps the line count produced a preprocessed hit and replayed the pre-change object silently.  Reproduced on ccache 4.13.6 / ROCm 10.2.0 clang: default and `CCACHE_NODIRECT=1` return the old object; `CCACHE_DEPEND=1` returns the new one.  Issue #659's proposed `CCACHE_DEPEND=1` alone was not sufficient for this tree: CMake's Linux `Clang-HIP.cmake` omits `CMAKE_HIP_DEPENDS_USE_COMPILER` (the Windows module sets it), so HIP compile rules passed no `-MD/-MF` and depend mode still fell back to the host-only preprocessed stream.  Block `0001` (`ggml/src/ggml-hip/CMakeLists.txt`) now opts HIP into compiler depfiles (`CMAKE_HIP_DEPENDS_USE_COMPILER=TRUE`, `CMAKE_HIP_DEPFILE_FORMAT=gcc`; CMake supplies `-MD/-MT/-MF`), which also fixes CMake's own dependency set missing the force-included `device-pass.h`.  `.devops/rdna-rocm.Dockerfile`, `BUILDING.md`, `README.md`, `CONTAINERS.md`, `scripts/scratch-tree.sh`, `scripts/gate-per-block-build.sh`, `scripts/build-containers.sh`, `scripts/gate-module-decline.sh` and `~/bin/build-llama-rocm-*` set `CCACHE_DEPEND=1`; the scripts/Dockerfile also use `CCACHE_NAMESPACE=rdna-boosts-hip-depend` to isolate pre-change direct-mode entries (a cache cleared once with `ccache -C` is the equivalent for a manual build).  One residual gap remains in ccache's depend mode: a header included only inside a device-only `#if` is absent from the host depfile; the current tree was searched and has no such include.  No block added, renumbered or retired; no runtime code, arithmetic, env var or CLI option changed.

**Evidence (gfx1201 / ROCm 10.2, tree `2aa30695e2aa474c2a3563559fce95b4c72285db`, derived tip `dfdd91d67`, release `v20-9c6a37dab-r649`).**  Reproduced the stale object with ccache 4.13.6 both standalone and through CMake.  After the CMake fix, `build-rocm/ggml/src/ggml-hip/CMakeFiles/ggml-hip.dir/build.make` carries `-MD -MT ... -MF ...` on every HIP rule; editing `__builtin_amdgcn_s_sleep(16)` to `(17)` in `moe-cpu-pool.cu` and rebuilding rebuilt the object (`sha256 0eb41689...` -> `d865089a...`, not stale), and reverting restored the original object byte-for-byte from the cache (`0eb41689...`).  Whole-set `all` build rc 0; validation recorded in `WORKLOG.md` 261226.008/.009.

### 261226.004 amendment (r648, contributor PR #657, register @zhq445078388): CPU-miss MoE pool hardening -- wall-step ABBA auto oracle, graph-capture/fault safety, per-stream doorbell, host-pool eviction fencing (`0001` + `0012` + `0016`)

**What it carries.** The follow-up hardening series for the opt-in CPU-miss pool (PR #645, `archive/work/pr-645-moe-cpu-miss-pool-r635/RESOLUTION.md`, `wip/moe-cpu-overlap/README.md`):
* **block `0001`** (`moe-cpu-pool-plan.h`, `moe-cpu-pool.cu`, `moe-cpu-pool.h`, `tests/test-moe-cpu-pool.cpp`): time-windowed `us_per_pass` ABBA auto-policy oracle (`MOE_CPU_POOL_AUTO` with warmup, `A1/A2` drift retry, one conservative backoff, 30 s reprobe cooldown, rolling high-hit-rate stand-down, unbounded EMA calibrator excluding prefill windows, live mapped `pcie_q16`); 48 MiB L3-evicting startup CPU micro-bench across all 5 quants; Dekker `seq_cst` wakeup with 50 ms hot window; 4-slot per-stream doorbell slot state machine; host-pool slot eviction fence struct; pure state-machine mirrors and fallback-lane helpers; `MOE_CPU_MISS_POOL_INJECT_FAULT` diagnostic (`timeout|invalid|overflow`); true GPU fallback on timeout/fault via a 16 B GPU-local VRAM flag (`fb_flags_vram`) plus `(0,0)` single-thread shared broadcast and the conditional `moe_cpu_pool_fallback_red_dst` kernel.
* **block `0012`** (`moe-expert-cache.cu`, `mmvq-moe.cu`): Dekker `seq_cst` host-pool slot eviction fencing (`cpu_readers` / `fence_slot_expert`, deferred async-D2H fence promotion, multi-GPU shared-pool lifetime guard), per-stream doorbell slots and graph-capture topology invalidation (`ggml_cuda_graph_mem_freed` on dormancy/fault/teardown and `STEADY_DMA_ONLY` enter/exit), live mapped `pcie_q16` read in `moe_cache_remap_kernel`, `table_gpu_cold_ready_locked` + fail-closed launch checks, and the conditional GPU fallback launch in `mul_mat_vec_q_moe` with shared host/device lane resolution and negative-id guards.
* **block `0016`** (`ggml-cuda.cu`): the graph-pass guard scans `MUL_MAT_ID` token width once per pass while the pool is active and passes it to `moe_cpu_pool_pass_begin`; the oracle uses decode-band passes only.

**Default and placement.** `MOE_CPU_MISS_POOL` remains **opt-in, default OFF** (`unset`/`0` = `MOE_CPU_POOL_OFF`); no default-on promotion is proposed until the remaining 128K/two-slot/-sm matrix gates land.  No block added, renumbered or retired; no hub header touched; closure stays **9** within ratchet 32 (the new test local `stood_down` was renamed `hit_standdown` so the test file does not add a tenth FIELD inversion against block `0008`'s name); rung reconciliation 0 unexplained / 6 new env mentions.  The PR series was cut against r646; it applied cleanly onto r647 (the only r646->r647 touched-file delta is issue #653's `moe-expert-cache.cu` partial-pinned sub-mirror repair) and was folded into the existing blocks on a rebuilt r647 chain.  Docs: `ENVIRONMENT.md` §69 updated (auto oracle, per-stream doorbells, graph invalidation, host-pool fencing, GPU fallback); `DIAGNOSTIC.md` §69 gains the `MOE_CPU_MISS_POOL_INJECT_FAULT` row and census description; gate 87 `scripts/gate-moe-cpu-pool.sh` gains the auto-oracle arm and the `timeout`/`invalid`/`overflow` fault-injection census + 0-ULP text arms; `MANIFESTS.md` gate 87 and `scripts/README.md` updated; `CONTRIBUTORS.md` PR #657 row; `archive/work/pr-657-moe-cpu-overlap-hardening-r646/`; `benchmarks/2026-12-26-pr657-moe-cpu-overlap-hardening.md`.

**Evidence (gfx1201 / ROCm 10.2, tree `508e9488310edcfae0b9c97e51d5e534a04b7bef`, derived tip `a2d3e5a0d`, release `v20-9c6a37dab-r648`).**  Whole-set `all` build rc 0; `test-moe-cpu-pool` 12/12 PASS + `--falsify` RC=1; 3-arch compile of the four touched TUs on gfx1201/gfx1100/gfx1151 rc 0 with 0 warnings; gate 87 PASS (default/off `e378db26a5fb`; opt-in explicit share `0.2` armed; auto-oracle arm arms `cpu_bench=77.2 GB/s -> init pcie_frac=0.10` and completes `STEADY_ACTIVE` `+16.1 %`; timeout/invalid/overflow fault arms log `status=6/1/4` + `gpu_fallbacks=1` and read the OFF greedy hash `0c2291183d46` at 64 tokens, i.e. 0-ULP fallback; GPU journal clean); `gate-host-pool.sh` 56/56; `gate-moe-devremap-partial.sh` PASS (`16c01822b96f`); `validate-set.sh` PASS (strict 21/21, tree match, closure 9 within ratchet 32, block syntax 74 within 76, rung 0 unexplained, hub churn 0, credit 0 debt); `check-offline-tests.sh` PASS; `check-shlib-symbols.sh` 16/16; `check-gen-docs.sh` PASS; `gate-moe-promise.sh` PASS (120/120 repaired, text `c16ca3874bc2`); `gate-moe-residency-repro.sh --quick` PASS (acceptance 0.68836, one text at 8192); `gate-mwr-exact.sh` PASS (`175fec3fe943`); canonical `gate-prefill-logits.sh` **0.000000 / 100.000 %**; coherence Qwen3.5-4B `7e6229b260f6` (1 GPU/3-GPU tensor); cross-arch gfx1100 (`fingon`) build rc 0 + gate 87 PASS (default/off `0cc705e2ff62`; opt-in + auto + fault arms 0-ULP) and gfx1151 (`halo`) build rc 0 + unit/falsify + 4B coherence `7e6229b260f6` + 35B `auto` dormant (APU).  The contributor's Windows 11 / 2x R9700 arms (32K `q8_0` coherence, `IQ3_S` MTP acceptance parity, `llama-server -np 4`, `-sm layer`/`-sm tensor` matrix) remain theirs; Linux 128K coherence and two-slot purity remain open in `wip/moe-cpu-overlap/README.md`.

### 261226.001 amendment (r647, GitHub issue #655, register @rdnaboostuser): a host-weight `GET_ROWS` lookup starts its own split when its index tensor is computed in the current split (`0012`)

**What it carries.** Issue #655 (`@rdnaboostuser`) reported `the experts of layer N are selected in the same split as their MoE cache lookup` (`src/llama-moe-cache.cpp`, r484 line 1331 / current base line 2486) when `--no-kv-offload` is combined with `--moe-cache-mib > 0` on upstream `llama_moe_cache`.  Under `--no-kv-offload` the host attention leaves the next GPU split with no input yet, so the split pass's host-weight rule (gated on `split->n_inputs > 0`) never starts a split at the host-weight lookup and its index chain stays in the same split.  `ggml_backend_sched_split_graph` now extends the Issue #129 lookahead to a `GET_ROWS` reading a host-resident weight (`sched_node_reads_host_weight`): when its index view-root is a node in the current split, a new split starts AT the lookup, so the index chain is computed in the previous split and the host weight is copied into the lookup's split input.  The `MUL_MAT_ID` path and `next_moe_layer` carry are unchanged.  Added CPU-only regression `run_host_get_rows_split()` in `tests/test-sched-nosplit.cpp`; `scripts/gate-moe-cache-cli.sh` (gate 68) gains B12/B13 for the reporter's `--no-kv-offload` + `--moe-cache-mib` command shape on the shipped CLI (delivery arena, no abort, census on).

**Placement / adaptations.**  No block added, renumbered or retired; no new env var, CLI option, `#define` or arithmetic change.  Block `0000`/`0012`/`0019` line ownership is unchanged; the fix's added lines belong to block `0012` (same layer as the scheduler split code it extends and the test file).  Upstream `llama_moe_cache` remains dormant from a delivery command line since r507.

**Evidence (tree `f3ffc2bed752b86f349fdb62783ee812a1e8bea8`, release `v20-9c6a37dab-r647`).**  Current-tree repro with upstream cache temporarily re-armed: >8-token prompt under `--no-kv-offload` aborts at `llama-moe-cache.cpp:2486` pre-fix, exits 0 post-fix; `test-sched-nosplit` PASS 8/8 including `host get_rows split`; `gate-moe-cache-cli.sh` PASS with B12/B13; full validation in `WORKLOG.md` 261226.001/.002.

### 261225.036 amendment (r646, contributor PR #651, register @zhq445078388): RDNA4 router + shared-expert-down co-launch extension (`0007` + `0011` + `0013`)

**What it carries.**  `GGML_CUDA_ROUTER_TOPK_SHEXP_DOWN` (default ON, RDNA4 only) now admits `Q5_0` and `IQ4_NL` shared-expert-down weights as well as `Q8_0`, `BF16` routers as well as `F32`, and `T = 1..4` token columns as well as `T == 4`, still strictly on `n_experts == 512` (256-expert models stay inert, gate 76); the new default-ON kill switch `GGML_CUDA_ROUTER_TOPK_SHEXP_DOWN_EXT=0` restores the pre-extension `{Q8_0 down, F32 router, T == 4, 512 experts}` admission (the value-neutral combined-grid pad stays).  When the down launch uses one-warp blocks (`Q5_0`, `IQ4_NL`, long-K `Q8_0`), 8 logical down blocks pack into each 256-thread block (one per warp, barrier-free `if constexpr (nwarps > 1)` body, `tid = threadIdx.x` for `nwarps == 1`, per-warp `down_blk_x >= down_blocks` bounds guard), the router half is templated on the router weight type (`float`/`nv_bfloat16`), and the combined grid takes one returning pad block when `ggml_cuda_grid_stall_pad()` fires instead of declining the co-launch.  `GGML_CUDA_ROUTER_TOPK_SHEXP_DOWN=0` and `GGML_CUDA_ROUTER_TOPK=0` still disable the co-launch entirely.  Added CPU-only host plan UT `tests/test-router-shexp-plan.cpp` (5760 admission + 120 block-partition checks, `--falsify` RC=1).

**Placement / adaptations.**  No block added, renumbered or retired; no hub header touched.  Block `0007` carries the `mmvq-ksplit-body.inc` `nwarps == 1` `tid`/barrier changes; block `0011` carries `ggml-cuda-try-fuse.cu`'s extended matcher, `mmvq.cu`'s type-templated co-launch kernel / 1-warp packing / check mode / grid pad, and the new host test file; block `0013` registers the test in `tests/CMakeLists.txt` beside `test-moe-kq`.  `DIAGNOSTIC.md` §7.4 documents `_SHEXP_DOWN_EXT` and the expanded `_SHEXP_DOWN` row; numeric register row `r646-router-shexp-ext` (exact, base PPL 4.2916); gate **76** `scripts/gate-router-topk.sh` extended with the Q4_K_XL legacy arm (`--n-cpu-moe 42`) and the GSQ-RCO-IQ3_S BF16/IQ4_NL/T=1..4 arm (`--n-cpu-moe 24`); `scripts/README.md` / `MANIFESTS.md` updated.

**Evidence (gfx1201 / ROCm 10.2, tree `6cc48f23d5198bdef67a78c743e401f9415978cf`, derived tip `980a905a3`, release `v20-9c6a37dab-r646`).**  Host plan UT PASS + `--falsify` RC=1; hardware shadow comparator (`GGML_CUDA_ROUTER_TOPK_SHEXP_CHECK=1 GGML_CUDA_DISABLE_GRAPHS=1`) reads `down 0, router 0` mismatched words on both devices for GSQ-RCO-IQ3_S (MTP-3 T=1..4 and No-MTP T=1) and Q4_K_XL (MTP-3 T=1..4), 1000 co-launched / 0 declined; extended gate **76** PASS (Qwen3.6 256-expert inert `80343937fde1`; Q4_K_XL default == `EXT=0` == `SHEXP_DOWN=0` == `ROUTER_TOPK=0` `f737928faaaa`; GSQ-RCO-IQ3_S default == `EXT=0` == `SHEXP_DOWN=0` == `ROUTER_TOPK=0` `6f4198bf28fe`, T=4/T=1 BF16 folds and extension co-launch, both kill switches stand it down, check 0 mismatched words per device; GPU journal clean); prefill-logit canonical **0.000000 / 100.000 %**, Qwen3.6 `--ub 4` A/B vs `ROUTER_TOPK=0` **0.000000 / 100.000 %** (base PPL 5.1495), extension reaching point GSQ-RCO-IQ3_S 2 devices `-sm tensor -ncmoe 24` ctx128/chunks4/ub4 vs `EXT=0` **0.000000 / 100.000 %** (base PPL 4.2916); `gate-spec-purity.sh --no-probe --no-four-axis` PASS (q8_0 `7faa30b876f7`, bf16 `9fde951db8b9`); MTP Protocol A Qwen3.6 UD-Q4_K_M 1 GPU (`-n 3000`, bf16 KV, `draft-mtp n3`) `none == draft-mtp` all axes R `9274 87870767ff66`, P `6827 10f14bdc5bbc`, C `12881 46a0796cda57`, K `2173 b99f18798b64`; `llama-batched-bench -npl 1,4,8` rc 0; coherence 4B `111 chars sha=7e6229b260f6` (1 GPU and 3-GPU tensor) and Qwen3.6 Q8_0 3-GPU layer `399 chars sha=d589ad909b67`; `gate-grid-stall-pad.sh` PASS; `check-offline-tests.sh` PASS (4 env-exempt); `check-shlib-symbols.sh` 16/16; `check-gen-docs.sh` PASS; `validate-set.sh` PASS (strict 21/21, tree match, closure 9 within ratchet 32, block syntax 74 within 76, rung 0 unexplained / 1 new env, hub churn 0, numeric register 35 rows, credit 0 debt).  Performance on 2x R9700 GSQ-RCO-IQ3_S `-sm tensor -ncmoe 24` MTP-3 n=128: default mean **62.73** vs `SHEXP_DOWN=0` **62.10** t/s (**+1.0 %**); Q4_K_XL MTP-3 flat within noise.  Cross-arch: gfx1100 (`fingon`) and gfx1151 (`halo`) whole-set `all` builds rc 0, host plan UT PASS/falsify, coherence 9B `0fcee4c7c9cb` / 4B `7e6229b260f6` identical default vs `EXT=0` (inert).  The contributor's Windows 2x R9700 arms, and the Q5_0 shared-expert-down model (no local file), remain theirs; local GSQ-RCO-IQ3_S and Q4_K_XL cover the other admitted classes.

### 261225.033 amendment (r645, contributor PR #649, register @zhq445078388): exact INT8-WMMA routed Q5_0 / Q8_0 experts (`0006` + `0012` + `0013`)

**What it carries.**  `mmq-moe-kq-f16.cu`'s exact-integer INT8-WMMA 128-K (`mkqi_iq128_*`) kernels are extended to `Q5_0` (`QT=9`, 22 B/block, signed 5-bit code + `qh`, 2-byte aligned odd/even loads) and `Q8_0` (`QT=10`, 34 B/block) for standalone `MUL_MAT_ID` and the fused gate+up+SwiGLU triple at J=32/J=64 (8 new instantiations).  The exact per-32 Q8_1 (D4) activation quantization, exact integer weight codes and the MMQ accumulation order `((float) iacc * ws) * yda` are unchanged, so the path is **bit-identical to stock routed MMQ** and RDNA4-only (`AMD_WMMA_AVAILABLE && RDNA4` + the `GGML_CUDA_CC_IS_RDNA4(cc)` eligibility flag).  Default ON behind `GGML_CUDA_MOE_KQ_I8_Q50_Q80=0`; also honours `GGML_CUDA_MOE_KQ_F16_GLU=0` and `GGML_CUDA_MOE_KQ_F16_J64=0`.  `mkqf_weight_aligned` additionally requires `nb[1]`/`nb[2]` to be multiples of `ggml_type_size` (block-aligned row stride).  Added routed `Q5_0`/`Q8_0` `test-backend-ops` cases (`gemm.cpp`, `fusion.cpp`) and the standalone host oracle `tests/test-moe-kq-i8-q50-q80.cpp` (PASS + `--falsify`).

**Placement / adaptations.**  No block added, renumbered or retired; no hub header touched.  Block `0006` carries the kernel, op cases and host test source; block `0012` the `mmq.cu` call-site comments naming Q5_0/Q8_0; block `0013` the ctest registration beside `test-mtp-helpers` (where the submission placed it).  `DIAGNOSTIC.md` §53 row/bullet, `ENVIRONMENT.md` §53 pointer and numeric rows `r645-moe-kq-i8-q80` / `r645-moe-kq-i8-q50`.

**Evidence (gfx1201 / ROCm 10.2).**  Host oracle PASS + `--falsify` RC=1; `test-backend-ops -o MUL_MAT_ID` **1805/1805** and `-o MUL_MAT_FUSION` **2113/2113**; prefill-logit A/B vs `GGML_CUDA_MOE_KQ_I8_Q50_Q80=0` **0.000000 / 100.000 %** on Qwen3.6-35B-A3B Q8_0 (3 devices `-sm layer`, ctx 512 / 4 chunks / ub 512, base PPL 5.1403; also identical to the pre-change r644 base) and on a Q5_0-quantised Ling 3.0 tiny (1 device, base PPL 13.1209), both pinned `ROCBLAS_USE_HIPBLASLT=0`; canonical prefill-logit 0.000000 / 100.000 %; census `f16`/`f16_glu` non-vacuous and switch-suppressed (`Qwen3.6 Q8_0 f16=28/28/22 f16_glu=14/14/11` vs off `f16=0 f16_declined=28/28/22 f16_glu=0`; `Ling Q5_0 f16=44 f16_glu=22`); coherence unchanged from r644 (`d589ad909b67` Qwen3.6 Q8_0 3-GPU, `a033fe7a03f7` Ling Q5_0); MTP `none == draft-mtp == off` (`84b2eff89485`, acceptance 0.71233); `llama-batched-bench -npl 1,4,8` TG neutral; `llama-bench -p 2048` **+8.8 %** Ling Q5_0 / **+7.0 %** Qwen3.6 Q8_0.  The submission's Windows/2x R9700 arms remain theirs.

### 261225.031 amendment (r644, contributor PR #648, register @zhq445078388): V3 derived KQ mask for non-unified multi-stream KV caches (`0000` + `0004` + `0007` + `0012`)

**What it carries.**  Non-unified multi-stream KV caches (`-np > 1` without `--kv-unified`) no longer force the V3 derived kq mask off (`n_stream == 1` gate): the predicate accepts an active contiguous `sinfo` stream range matching `get_n_stream()`, equal tokens per stream with `n_tps > 8`, one sequence per stream, and degenerate 2-D ext; `cell_pos`/`tok_lo`/`tok_hi` carry a stream axis, the MMA/tile kernels read per-stream descriptors via `kq_derived_t::for_sequence()` and a per-stream kq-block bitmap, and the derived-bitmap reuse key includes `n_streams`/`n_d_streams` and total words.  `LLAMA_KQ_MASK_DERIVED_MULTISTREAM` (default ON) is the kill switch restoring the old gate everywhere; `set_input_kq_derived()` also applies the `LLAMA_NON_CAUSAL_TYPE_DENSE_ONLY` causal parity adjustment.  Chunked FA and the RDNA3/RDNA4 prefill fast paths decline multi-stream derived inputs.  Added the standalone host oracle `tests/test-kq-derived-multistream.cpp` (registered in ctest) and gate **89** `scripts/gate-kq-mask-derived-multistream.sh`.

**Evidence.**  gfx1201 / ROCm 10.2: prefill-logit A/B `LLAMA_KQ_MASK_DERIVED_MULTISTREAM=0` with `-np 2` reads mean KLD -0.000001 / same-top-p 100.000 % (Qwen3.5-4B Q8_0, ctx128/chunks4/ub128, base PPL 11.0015); `test-backend-ops -o FLASH_ATTN_EXT -p derived=1` PASS; gate 89 PASS (default compute buffer 56.16 vs kill-switch 58.34 MiB at `-np 2 --no-kv-unified -c 4096 -ub 512`; concurrent greedy completions byte-identical; host oracle + `--falsify`; GPU journal clean); coherence 3-GPU tensor `100 chars sha=1c5d32ac537d`.  The submission's Windows R9700 arms remain theirs.

### 261225.029 amendment (r643, GitHub issue #653, register @zbldr): a PARTIAL pinned-master MoE table uses the current-routing sub-mirror miss repair instead of the one-call-late cold-ID remap (`0008` + `0012`)

**What it carries.** GitHub issue #653 (`@zbldr`, 16 GiB `gfx1101`) reported a -18..-22 % decode gap on the #640 plain no-slab fallback (`--moe-cache-mib 576`, `-ncmoe 7 --host-experts pinned`, `--spec-type draft-mtp --spec-draft-n-max 3`) against a temporary same-binary route to upstream `ClassLRU`; the A/B control was used only for measurement and upstream `llama_moe_cache` stays dormant.  The carrier is the sync-free mirror `GGML_MOE_DEVREMAP` with cold UVA on a partial pinned host master: the async map encodes every non-resident expert as a cold ID a call BEFORE the residency policy sees the current routing, so an admission-rejected miss is read in place from the pinned host master over PCIe inside the MoE kernel a call late, and an MTP verify batch repeats that host read across token warps while promotion lags a further call.  `GGML_MOE_DEVREMAP=0` or `MOE_EXPERT_CACHE_COLD_UVA=0` removes the cliff; the slab/plain fallback and `transport_decide` GATHER are not the carrier.  The secondary +359 MiB compute-buffer observation is the delivery cache's scheduler-side host-table input copies contrasted with upstream's borrowed compute banks; it is unchanged and is not the speed carrier.

**Placement / adaptations.** No block added, renumbered or retired; no new env variable, CLI option or `#define`; arithmetic unchanged.  Block `0008` adds `devremap_pinned_partial_repair_locked()` / `devremap_submirror_job_locked()`, makes `devremap_submirror_ok_locked()` accept the partial pinned master, and excludes it from the async mirror condition in `devremap_ok_locked()`.  Block `0012` uses the predicate in `devremap_prep_locked()` / `moe_cache_remap_dev()` (and sibling batching), and `devremap_submirror_repair_batch()` emits the pinned cold ID (`slots + expert`) for an admission-rejected miss after running the policy on the CURRENT routing; admitted misses are filled before the GEMM.  A covering host pool keeps the async mirror path; `GGML_MOE_DEVREMAP=0` / `GGML_MOE_DEVREMAP_SUBMIRROR=0` restore the eager path for the partial pinned master.  `scripts/gate-moe-devremap-partial.sh` (gate **88**) pins the census (`device remap sub-mirror: ... submirror_repairs>0 submirror_fallbacks=0`) and one greedy hash across default / `SUBMIRROR=0` / `DEVREMAP=0` / `COLD_UVA=0`, with the `submirror-off` arm as the in-tree control and `PREFIX_BIN` as the pre-fix negative control.

**Evidence (tree after the r643 re-cut, release `v20-9c6a37dab-r643`).**  gfx1201: pre-fix width-1 (`--spec-type none`) 47.2 t/s -> fixed 75.5 (temporary ClassLRU control 77.8); draft `n_max 3` pre-fix 125.8-126.4 -> fixed 127.0-128.2 (ClassLRU control 129.5); gate 88 PASS (`submirror_repairs=443`, fallbacks 0, one hash `16c01822b96f`).  gfx1100 (`fingon`, exact Qwen4 GSQ-RCO-IQ3_XXS): pre-fix draft 154.1 -> fixed 158.2 (n=128) / 160.7 (n=512), ClassLRU 160.0 / 164.3; gate 88 PASS (`ed72c371ab6f`, `submirror_repairs=440`).  Full release validation in `WORKLOG.md` 261225.029/.030.



**What it carries.** Contributor PR #645 (`@zhq445078388`, base r635) adds a CPU-miss MoE expert
pool: new pure-C++17 planner/worker/AVX2+scalar quantized dot kernels (`moe-cpu-pool-plan.h`,
`moe-cpu-pool-kernels.h`, `moe-cpu-pool.{h,cu}`) and offline host unit test `tests/test-moe-cpu-pool.cpp`
(block `0001`); per-table `cpu_ids` delegation, GPU-side `devremap` L2-miss partitioning, fused
`glu_q8`/`red_dst` delegation on `n_tok=1`, mapped-doorbell publish/wait hooks and telemetry census in
`moe-expert-cache.{cu,h}` and `mmvq-moe.cu` (block `0012`); and the `ggml-cuda.cu` graph-pass
lifecycle hooks (block `0016`).  The pool uses a `< 64 KiB` mapped host doorbell page and supports
Q4_K, Q6_K, Q8_0, IQ3_S and IQ2_S.

**Default and adaptations.** The feature ships **opt-in, default OFF** (`MOE_CPU_MISS_POOL` unset/`0`
is inert; `auto`/`1` enables): active CPU accumulation differs from the GPU kernels, so greedy purity
is intentionally not guaranteed while active (`GREEDY-PURITY.md` §130), and the PR's automatic
calibration has documented gaps (freezes during prefill, ignores wait latency, timing-dependent;
see `archive/work/pr-645-moe-cpu-miss-pool-r635/RESOLUTION.md`) — superseded in part by the r648
hardening amendment `261226.004` below.  The dead `moe_cpu_pool_arena_active`
helper was removed and `cv_work_`/`workers_`/`worker_loop` renamed to keep closure at 9.  No block
added, renumbered or retired; closure 9 within ratchet 32; rung 0 unexplained / 6 new env mentions.
`benchmarks/2026-12-25-pr645-moe-cpu-miss-pool.md` records the r642 findings: on real text (Qwen3.6
35B Q4_K_M, 1 GiB arena, 1024 tokens) active = 44.9 vs off 36.9 t/s (+21.7 %) with different greedy
text; 2/4/8 GiB arenas neutral; synthetic random-token runs regressed -26 % and were timing-dependent;
opt-in prefill-logit KLD 0.001368 / 98.413 % at base PPL 7.7226.

**Gate and records.** Added gate **87** `scripts/gate-moe-cpu-pool.sh` (default and `=0` arms silent
with one greedy hash; opt-in explicit-share arm arms, runs batches/jobs > 0 with zero
timeouts/overflows, exits 0 with non-empty text; GPU journal clean). `WORKLOG.md` 261225.026;
`INVARIANTS.md` r642; `ENVIRONMENT.md`/`DIAGNOSTIC.md` §69; `MANIFESTS.md` gate 87;
`scripts/README.md`; `CONTRIBUTORS.md` (`@zhq445078388`, PR #645, `register`);
`scripts/numeric-defaults.tsv` `r642-moe-cpu-miss-pool`; `benchmarks/2026-12-25-pr645-moe-cpu-miss-pool.md`;
`archive/work/pr-645-moe-cpu-miss-pool-r635/`; campaign `wip/moe-cpu-overlap/` (reopened, implementation
status and remaining work).

### 261225.023 amendment (r641, contributor PR #647, register @Radu0120): multimodal-projector host weights (`--mmproj-host-weights`, blocks `0012` + `0018`)

**What it carries.** Contributor PR #647 (`@Radu0120`, Windows 7900 XTX, base r636) adds two scheduler-owner controls
in block `0012`: `ggml_backend_sched_set_stage_min_tokens` (per-scheduler staging width gate, so the encoder avoids the
512 MiB link-calibration probe that Windows does not return, issue #97) and `ggml_backend_sched_set_offload_all`
(run supported ops with host weights on the device at any batch size, so small audio/image batches never mix CPU and
GPU rounding). Block `0018` adds `--mmproj-host-weights` / `LLAMA_ARG_MMPROJ_HOST_WEIGHTS` (`--no-mmproj-host-weights`
off form) and `mtmd_context_params.host_weights`: projector weight tensors >= 256 KiB move to the device's pinned host
buffer type (`ggml_backend_dev_host_buffer_type`), norms and biases stay on the device so layer norms remain fused,
and the encoder scheduler gets a 64-token staging gate plus `offload_all` only when host weights are active. On a
discrete GPU the scheduler stages the host-weight splits through its existing pipeline; on an integrated GPU the
backend reads the host buffer directly. Host weights count as system memory in `mtmd_get_memory_usage`. Wired in
`llama-server`, `llama-mtmd-cli`, `llama-mtmd-debug` and `llama-tts`; `-lv 4` logs
`load_tensors: ... <N> MiB in <K> large weight tensors kept in <...Host> (uploaded by the scheduler)` and
`mtmd_context: host weights enabled on ... (integrated|discrete): ...`. Off by default because full GPU offload is
faster when VRAM is available and a tiny projector's upload buffers can cost more VRAM than its weights; with
`--no-mmproj-offload` it is a no-op.

**Placement / adaptations.** No block added, renumbered or retired. Block `0012` carries `ggml-backend.{h,cpp}` (the
layer owning the scheduler staging/offload machinery); block `0018` carries `common/{common.h,arg.cpp}`,
`docs/multimodal.md`, `tools/mtmd/{mtmd.cpp,mtmd.h,mtmd-model.cpp,mtmd-model.h,mtmd-subcontext.cpp,mtmd-subcontext.h}`,
`tools/mtmd/mtmd-cli.cpp`, `tools/mtmd/debug/mtmd-debug.cpp`, `tools/tts/tts.cpp`, `tools/server/server-context.cpp`
and the regenerated `tools/{cli,server}/README.md`. Adaptations: scheduler settings gated on host weights (inert
default path); `model.buf` null guard when every tensor is large; `mtmd-debug`/`tts` wired (the submission covered
only server and mtmd-cli); host memory accounting; the two `-lv 4` census lines and the device-class line added; the
submission's Windows ROCm 10.3a arms remain theirs. Closure 9 within ratchet 32; block syntax 74 within 76; rung
0 unexplained / 2 new options.

**Gate and records.** Added gate **86** `scripts/gate-mmproj-host-weights.sh` (text identity across default/host
flag/explicit-off/env/CPU-inert arms; host load census >= 50 % of the mmproj file; discrete staging vs integrated
direct-read path; `llama-server` host-weights startup arm; GPU journal). `WORKLOG.md` 261225.023; `INVARIANTS.md`
r641; `CONTRIBUTORS.md` (`@Radu0120`, PR #647, `register`); `ENVIRONMENT.md`/`DIAGNOSTIC.md` §68; `MANIFESTS.md`
gate 86; `scripts/README.md`; `benchmarks/2026-12-25-pr647-mmproj-host-weights.md`;
`archive/work/pr-647-mmproj-host-weights-r636/`.

### 261225.021 amendment (r640, contributor PR #644, register @Radu0120): RDNA3_0 verify-step savings and derived FA kq bitmap reuse (`0004` + `0007` + `0011` + `0012`)

**What it carries.** Contributor PR #644 (`@Radu0120`, rebased on r637), three bit-identical default-on savings. (1) `GGML_CUDA_MMQ_FEW_MULTI` (RDNA3_0; `=0` off, also off with `GGML_CUDA_RDNA_FEW_WAVES=0`): neighbouring dense MUL_MATs sharing src1 at 9..16 columns run as one wide few-row WMMA launch, src1 quantized once (`mmq-few.cu`/`mmq-few.cuh` in `0007`, try-fuse hook in `0011`). (2) `GGML_CUDA_MMVQ_X2_HALF` (RDNA3_0; same switches): Q4_K MMVQ at 7..8 columns on large matrices repacks the activation once per graph into `block_q8_1x2_half` records and runs a 1-warp 4-rows/block ksplit kernel (`vecdotq.cuh`/`mmvq.cu`/`mmvq-ksplit-body.inc` in `0007`, dispatch and Q8_1 cache `layout` in `0012`); `tests/test-backend-ops/gemm.cpp` gains 11 large-matrix Q4_K cases. (3) `GGML_CUDA_FA_KQ_DERIVED_REUSE` (all arches; `=0` off): the derived FA kq bitmap is built once per mask per graph evaluation into one of four 4 KiB context slots and shared by the layers (`fattn.cu`/`fattn-common.cuh`/`common-context.cuh` in `0004`). Added presence-only censuses: `GGML_CUDA_RDNA_FEW_WAVES_LOG=1` also prints `rdna-few-waves: mmq_few_multi ...` and `mmvq_q4k_x2_half ...`; `GGML_CUDA_FA_KQ_BLOCKS_CENSUS=1` also prints `FA_KQ_DERIVED_CENSUS ...` with calls counted in both arms.

**Placement / adaptations.** No block added, renumbered or retired; closure 9 within ratchet 32; block syntax 74 within 76; rung 0 unexplained / 4 new (the three env vars + `MMVQ_KSPLIT_Y_X2_HALF`). The try-fuse hook checks compute-flagged non-empty nodes, weight-buffer views through `view_src`, output shape/stride and `ggml_cuda_check_fusion_memory_ranges` against src1. The Q8_1 cache layout field and dispatch hunk sit in block `0012` (the layer owning `allow_q8_1_cache` and the cache identity rules) so `0007` does not depend on a later block. RDNA3_0 scope kept for the two matmul arms (a gfx1201 trial of the multi launch read pp9/pp16 189/356 vs 237/398 t/s, not a win; the x2_half kernel pairs with the RDNA3_0 4-rows/block table); derived reuse stays all-arch.

**Gate and records.** Added gate **85** `scripts/gate-rdna-verify-step.sh` (W16/W8 census + per-switch controls + other-arch inertness + `GGML_CUDA_RDNA_FEW_WAVES=0`; derived census on/off; `MUL_MAT q4_K` and derived `FLASH_ATTN_EXT` op matrix both arms; width probe identical arm hashes; DFlash2 `n_max 15` greedy text identical default vs all-off; GPU journal clean). Numeric register rows `r640-mmq-few-multi`, `r640-mmvq-x2-half`, `r640-fa-kq-derived-reuse`. `WORKLOG.md` 261225.021; `INVARIANTS.md` r640; `DIAGNOSTIC.md`/`ENVIRONMENT.md` §66/§67; `MANIFESTS.md` gate 85; `scripts/README.md`; `CONTRIBUTORS.md` (`@Radu0120`, PR #644, `register`); `benchmarks/2026-12-25-pr644-rdna-verify-step.md`; `archive/work/pr-644-rdna3-verify-step-r637/`.

**Evidence (tree `29558b77bd7032a38f22fb6b9913974f3274fecf`, derived tip `a419d6869`, release `v20-9c6a37dab-r640`).** Gate 85 **PASS** on gfx1201, gfx1100 (`fingon`) and gfx1151 (`halo`); gate 80 **PASS** on gfx1201; gfx1100 `llama-bench` pp7 256.96 vs 242.17, pp8 284.50 vs 280.12, pp9 309.47 vs 290.13, pp12 407.16 vs 383.00, pp16 511.45 vs 501.03 t/s (on vs all-off); width probe identical; `MUL_MAT` q4_K/q5_K/q6_K/iq4_nl 185/116/96/98 both arms; DFlash `918 chars sha=9c7d38614880` identical; prefill-logit A/B `MMQ_FEW_MULTI=0` -0.000001 / 100.000 % and `MMVQ_X2_HALF=0` -0.000000 / 100.000 % (gfx1100), `FA_KQ_DERIVED_REUSE=0` 0.000000 / 100.000 % (gfx1201) and canonical 0.000000 / 100.000 %; derived census `calls=8 built=1 reused=7` and off `reuse=off calls=8 built=0 reused=0 declined off=8`; `FLASH_ATTN_EXT` 8047/8047 + derived=1 34/34; `validate-set.sh` PASS; whole-set `all` build rc 0; `check-gen-docs.sh` PASS; `check-shlib-symbols.sh` 16/16; `check-offline-tests.sh` PASS; coherence 4B `1c5d32ac537d` (1 GPU + 3-GPU tensor), gfx1100 9B `aa6691ba9089`, gfx1151 4B `1c5d32ac537d`; GPU journals clean.

### 261225.017 amendment (r638, contributor PR #646, register @briansp2020): RDNA3_0 head-128 GQA-16 q8_0 attention and DFlash-2 conv fusion (`0004` + `0012` + `0014` + `0016`)

**What it carries.**  PR #646 (`@briansp2020`, base r630) adds a RDNA3_0-only WMMA flash-attention kernel for Muse Glimmer's shape (head 128, 16 query heads per KV head, q8_0 K/V): prefill `n_q >= 192`, decode/verify `n_q <= 8` with `K->ne[1] >= 64`; packed and derived masks; f32 accumulation; `GGML_CUDA_PP_ATTN_RDNA3=0` disables the whole kernel and `GGML_CUDA_DEC_ATTN_RDNA3=0` only the decode/verify arm.  It also adds a one-launch DFlash-2 draft dynamic-convolution fusion (`dflash-conv.cu`, `GGML_CUDA_FUSE_DFLASH_CONV`, default RDNA3_0, `=1` every device), with `build_dflash2_conv` expanding its hidden input first so the chain is consecutive.

**Adaptations / claim corrections found at review.**
* **Packed mask finite biases:** the submitted kernel treated every non-`-inf` packed F16 mask value as visible with zero bias; `test-backend-ops -o FLASH_ATTN_EXT` failed 6 decode cases (`ERR = 0.27..0.39`) with finite random biases.  It now adds the mask value as a log2-unit score bias (`__shfl` from the key lane), matching the RDNA4 PP_ATTN path; `FLASH_ATTN_EXT` passes 7991/7991 with 5 new targeted prefill/derived/multi-stream cases in `tests/test-backend-ops/attention.cpp` (block `0004`).
* **Width purity:** the submitted decode split halved `n_parts` from `K->ne[1]`, moving the key partition with the padded KV extent and failing `test-logits-width-probe` at the 256-cell boundary (`maxdiff 0.2251`).  The partition stride is now fixed at 96 (`tile t -> part t % 96`), launching/combining only the active prefix `min(n_tiles, 96)`; the probe passes at P=512 and P=4096 (flat + boundary) with worst maxdiff 0.  The 96-part limit replaces the submission's dynamic up-to-144 split (measured pp2048 +3.5 % vs `PP_ATTN_RDNA3=0`, tg64 +0.8 % vs `DEC_ATTN_RDNA3=0`).
* **Staging eligibility:** the new kernel is excluded from `ggml_cuda_flash_attn_ext_stage_eligible()` and rejects windowed KV via `ggml_cuda_kv_is_windowed` (helper in block `0014`, kernel/dispatch in block `0016`).
* **DFlash matcher:** the submission matched the pre-#35371 `dflash2.cpp` graph (`CONT`/`RESHAPE` nodes) which the r630+ base no longer builds; rewritten for the current direct `VIEW_2D`/strided coefficient graph without a copy, keeping the exact operation order and rounding.  On gfx1100 default ON: trace fires 20 convs/step, plain == draft default == draft `FUSE_DFLASH_CONV=0` (`305 chars sha=82db501c54ab`), acceptance identical (`0.80392 (41/51)`, mean len 2.86).
* **Numeric points (gfx1100, Glimmer 30B UD-Q4_K_XL, q8_0 KV):** prefill `--ctx 2048 --chunks 1 --ub 1024` vs `GGML_CUDA_PP_ATTN_RDNA3=0`: base PPL 6.2969 / control 6.2939, KLD **0.000417 / 98.827 %** (control 0.000420 / 98.827 %); decode `--ctx 512 --chunks 1 --ub 8` vs both switches off: base PPL 4.7927 / control 4.7874, KLD **0.000439 / 98.824 %** (control 0.000517 / 98.824 %).  Both must set `--ub` to reach the kernel.  Rows `r638-pp-attn-rdna3` and `r638-dec-attn-rdna3` in `scripts/numeric-defaults.tsv`.

**Placement.**  No block added, renumbered or retired: block `0012` carries the `build_dflash2_conv` input expansion; block `0014` the `ggml_cuda_kv_is_windowed` declaration/definition; block `0016` the new attention/DFlash files, `fattn.cu` dispatch/stage exclusion, `ggml-cuda.cu` include/alloc-dep, `ggml-cuda-try-fuse.cu` hook and the attention test cases.  Closure stays 9 within ratchet 32; block syntax 74 within ratchet 76; rung 0 unexplained / 6 new env mentions (the three switches plus the repeat in docs/gates).

**Gate and records.**  Gate **84** `scripts/gate-rdna3-gqa16-attn.sh` (gfx1100: conv trace/kill switch, plain == draft == conv-off text, width probe, full FLASH_ATTN_EXT matrix, attention kill switches; other arch: inertness + `FUSE_DFLASH_CONV=1` trace/text).  `WORKLOG.md` 261225.017; `INVARIANTS.md` r638; `DIAGNOSTIC.md` §8; `ENVIRONMENT.md` §8; `CONTRIBUTORS.md` (`@briansp2020`, PR #646, `register`); `MANIFESTS.md` gate 84; `scripts/README.md`; `benchmarks/2026-12-25-pr646-rdna3-gqa16-attn-dflash-conv.md`; `archive/work/pr-646-rdna3-gqa16-attn-dflash-conv-r630/`.

### 261225.015 amendment (r637, GitHub issue #641, register @DanoPTT): size the slab H2D transport unit for a merged up+gate split set (`0012`)

**What it carries.**  Issue #641 (`@DanoPTT`, 1x R9700, host experts) reported Qwen3.8-Flash-Next prefill 12-18 % slower on r631 than r579 at `-ub 8192`, with `GGML_SCHED_PREFILL_MOE_MERGE=0` recovering most or all of it.  The default log showed `transport region exhausted: ... this slot wants ... MiB (slots=N)` and `h2d_stage_buffer: ... a ... MiB pipeline buffer exceeds the transport region's per-slot capacity (...)`, followed by the serial whole-table upload.  The r619 prefill MoE up+gate split merge stages BOTH same-layer host tables in one scheduler split, but the slab transport unit was still `max_host_expert_slice_bytes()` (largest single table per device): the merged pipeline buffer exceeded `region / depth`, slot 0 overgrew the region to its real length, slot 1 was refused, and every merged split fell back to the serial upload.

**Fix (block `0012` only; no new env var, option, define or block; arithmetic unchanged).**  Added `llama_model::max_host_expert_split_bytes(bool merge_up_gate)`: the larger of `max_host_expert_slice_bytes()` and each layer's host `ffn_gate_exps` + `ffn_up_exps` per-device slice sum (meta split-state rule shared with staging; `merge_up_gate=false` under `GGML_SCHED_PREFILL_MOE_MERGE=0` keeps legacy single-table sizing).  `llama_context` publishes that as the transport unit and reserves 2048 B per staged input (4096 B for a merged pair), so the region request is `largest split set x depth`, the per-slot capacity holds the merged buffer, and merged splits stay staged and pair-fused.  A model with a fused `ffn_gate_up_exps` table stays on its single-table size; a model with no gate+up pair is unchanged.

**Gate and records.**  Added gate **83** `scripts/gate-prefill-merge-transport.sh` (two-ubatch prompt on Qwen3.6-35B-A3B UD-Q4_K_M, partial arena 4096 MiB, 1 GPU: no `transport region exhausted`/`per-slot capacity` refusal, non-empty pipeline staging line, transport unit >= merged pipeline buffer, staged `pair>0`, no `stage_buffer returned NULL`, default == merge-off greedy hash, clean GPU journal; pre-fix fails the capacity/unit checks).  `WORKLOG.md` 261225.015; `INVARIANTS.md` r637; `CONTRIBUTORS.md` (`@DanoPTT`, issue #641, `register`); `MANIFESTS.md` gate 83; `scripts/README.md`; block `0012` commit message records r641.

**Evidence (tree `ffbbd6f19862ce0ee0020b3222ae52c6a1605611`, derived tip `795825b6c`, release `v20-9c6a37dab-r637`).**  Reproduced on gfx1201 / ROCm 10.2 with Qwen3.6-35B-A3B UD-Q4_K_M, 1 GPU, `-ncmoe 40 -c 16384 -ub 8192 -b 8192 -fa on -ctk q8_0 -ctv q8_0 --cache-ram 0`, `MOE_EXPERT_CACHE_MIB=4096`, 10502-token prompt: pre-fix unit 210 MiB / region 448 MiB / merged buffer 288 MiB logged both exact warnings and read 3686.07 t/s; fixed unit 288 MiB / region request 576 MiB / 2 buffers of 288.0 MiB / 78 splits logged zero warnings, `pair=0/78`, and read 4573.22 t/s (+24.1 %).  Default vs merge-off text identical (`7b48d530a2a9`); fixed merge-on 4599.80 vs merge-off 4398.69 (+4.6 %).  Gate 83 **PASS** on gfx1201 and gfx1100 (`fingon`); `gate-stage-keepup.sh` E+G PASS; `gate-host-pool.sh` 60/60; `gate-moe-residency-repro.sh --quick` PASS; canonical `gate-prefill-logits.sh` 0.000000 / 100.000 %; coherence 4B `7e6229b260f6` (1 GPU + 3-GPU tensor); cross-arch builds/coherence gfx1100 `0fcee4c7c9cb` and gfx1151 `7e6229b260f6`.  Full validation in `WORKLOG.md` 261225.015.

### 261225.013 amendment (r636, GitHub issue #642, register @zbldr): keep stack-local MUL_MAT_ID fallback views out of the Q8_1 activation cache (`0012`)

**What it carries.** Issue #642 (`@zbldr`, 16 GiB `gfx1101`) reported an immediate SIGSEGV in `ggml_backend_cuda_context::q8_1_cache_invalidate_written()` on the delivery's Q8_1 activation cache with a host-expert MoE model. The `MUL_MAT_ID` sort/scatter fallback in `ggml/src/ggml-cuda/mm.cu` builds stack-local per-expert views (`src0_slice`, `src1_slice`, `dst_slice`) over transient pool buffers and calls the dense `ggml_cuda_mul_mat()` dispatcher for each expert. A dense MMVQ launch registered the stack-local `src1_slice` (and its transient `src1_sorted` data pointer) in `ctx.q8_1_cache`; the inserting node was skipped by `old_count`, so a later graph node's `q8_1_cache_invalidate_written()` walked the dead stack slot's `view_src` and faulted. The same class also risked a pointer-ABA false cache hit across two `MUL_MAT_ID` nodes in one graph. Upstream `llama_moe_cache` / `ClassLRU` is unrelated and remains dormant; the reporter's run uses the delivery arena.

**Fix (block `0012` only; no block/env/option addition, no arithmetic change).** `ggml_cuda_mul_mat()` and `ggml_cuda_mul_mat_vec_q()` take `allow_q8_1_cache` (default `true`). The mm.cu fallback passes `false`, which skips the fusion producer cache and quantizes `src1` into a local `ggml_cuda_pool_alloc<char>` scratch instead of calling `q8_1_cache_get()`, so transient stack tensors never enter the cache or grow the cache arena. `ggml_cuda_mul_mat()`'s BF16 via-type recursive call forwards the flag. Defense in depth in `common-context.cuh`: `q8_1_cache_entry` resolves and stores its root tensor and root data at insertion time, and `q8_1_cache_invalidate_written()` compares those stored identities without dereferencing a cached `ggml_tensor *`. Audited other stack-local `ggml_tensor` callers (`hyperconn.cu` base copy, `ggml-cuda-try-fuse.cu` fused add/mul node) do not enter the Q8_1 cache.

**Gate and records.** Added gate **82** `scripts/gate-q8-1-cache-lifetime.sh` (reporter perplexity shape must exit 0 with a PPL line and clean log, two fresh CLI runs read one greedy hash, clean GPU journal; pre-fix exits 139). `WORKLOG.md` 261225.013; `INVARIANTS.md` r636; `CONTRIBUTORS.md` (`@zbldr`, issue #642, `register`); `MANIFESTS.md` gate 82; `scripts/README.md`; block `0012`.

**Evidence (tree `449e0810368ff821f606d187b3f68bdddec130db`, derived tip `0dc07792a`, release `v20-9c6a37dab-r636`).** Pre-fix reproduced on gfx1201 / ROCm 10.2 with Qwen4-35B-A3B GSQ-RCO-IQ3_XXS and the reporter's exact `llama-perplexity` command: exit 139 SIGSEGV on the first forward pass. Post-fix: exit 0, `Final estimate: PPL = 3.9573 +/- 0.43671`; CLI arms hash `0874ba95f458` twice; gate **82** PASS with clean GPU journal. `validate-set.sh` PASS (strict 21/21 fresh-tarball apply, tree match, checksums/counts, closure 9 within ratchet 32, syntax 74 within 76, hub churn code-only on `common-context.cuh`, rung 0 unexplained, syntax/hygiene/numeric/credit clean); whole-set `all` build rc 0; `check-gen-docs.sh` PASS; `check-shlib-symbols.sh` 16/16; `check-offline-tests.sh` PASS (4 environment-exempt); `test-backend-ops -o MUL_MAT_ID` 1793/1793; canonical `gate-prefill-logits.sh` 0.000017 / 99.922 % PASS; `gate-moe-residency-repro.sh --quick` PASS (`86b796d314e3`, 4/4 + rows-host 4/4, acceptance 0.68836); `gate-host-pool.sh` 60/60 (text `83d058e8af9c`, KLD 0.000000 / 100.000 %); coherence Qwen3.5-4B Q8_0 `111 chars sha=7e6229b260f6` on 1 GPU and 3-GPU tensor; cross-arch: gfx1100 (`fingon`) build rc 0, coherence 9B `116 chars sha=0fcee4c7c9cb`; gfx1151 (`halo`) build rc 0, coherence 4B `111 chars sha=7e6229b260f6`. The reporter's gfx1101 arms and the title's gfx1101-vs-r567 throughput comparison remain theirs (no gfx1101 is available here).

### 261225.011 amendment (r635, contributor PR #639, register @mjohanning99): adaptive draft depth (3/7) for probabilistic DFlash2 (`0013`)

**What it carries.** Contributor PR #639 (`@mjohanning99`, base r630): an opt-in env var adapted to the delivery's default-on policy, `LLAMA_DFLASH2_ADAPTIVE`, chooses draft depth **3** or **7** for probabilistic DFlash2 (`--spec-draft-sampling probabilistic`, finite `temp > 0`, `--spec-draft-n-max 7`) before sampling each block from a per-sequence recent-acceptance score (`+2` for `n_accepted >= 3`, `-1` for `n_accepted <= 1`, clamped `[0, 6]`, short while `< 3`; reset in `begin()`), never from the current block's draws, so rejection sampling stays unbiased. Greedy DFlash2 is untouched. Default **on** on a single device and `-sm layer`, default **off** under a Meta tensor split (`-sm tensor`/`-sm relaxed-tensor`, detected like `LLAMA_DFLASH2_P_CUM`), `=0` is the kill switch and an explicit non-zero value overrides the Meta default. Depth is fixed outside `n_max == 7`: n_max 15 with the same thresholds read -9.1 % code / -3.0 % prose against fixed 15 here, so generalising needs a controller of its own. `-lv 4` logs `DFlash2 adaptive: using draft depth 3|7` once per state.

**Placement / adaptations.** No block added, renumbered or retired; block `0013` only (`common/speculative.cpp`), no CLI option or generated doc change. **Correctness adaptation:** the submission chose the width per sequence inside one `draft()` batch. The DFlash2 draft graph reshapes the batch into equal blocks (`tokens_per_block = n_tokens / n_blocks`) and `split_equal()` splits a mixed verify batch at the shortest sequence (`TODO #234`, `common/speculative.cpp`); two sequences wanting different depths in one call therefore corrupt the draft block/selector lattice and produce mismatched `q`. All sequences drafted in one call now share one width: the short depth is used only when every drafting sequence is adapt-eligible and none has promoted; single-sequence behaviour is identical to the submission. Default-on + Meta-split scoping follow `LLAMA_DFLASH2_P_CUM`'s precedent: the submission's claim that two widths avoid graph-cache churn does not hold under a Meta split (3-GPU `-sm tensor`: `graph reallocs 42` adaptive vs `15` fixed 7, -6.3 % prose / -3.2 % code against fixed 7). Credit: `CONTRIBUTORS.md` (`@mjohanning99`, PR #639, `register`).

**Evidence (tree `4fb9fb23bb5d1a52baf1f95f815add802a99836e`, derived tip `0c9afaa15`, release `v20-9c6a37dab-r635`).** Gate **81** `scripts/gate-dflash2-adaptive.sh` **PASS** on gfx1201/ROCm 10.2 (default logs depth 3 and 7, `=0` silent, greedy DFlash2 text `178f9fae450f` identical default vs `=0`, sampled `code-reasoning-mixed` 512 tokens 89.3 vs 67.8 t/s = **1.317x** default over kill switch, 3-GPU tensor default silent / `=1` logs adaptive, 2-slot concurrent server completes both requests with draft acceptance > 0 and no abort, GPU journal clean). Single GPU Glimmer 1.5 30B Q4_K_XL + DFlash2 Q4_K_M, sampled temp 1, seed 42, `-n 512` (2 reps, mean t/s): prose fixed7 51.25 / fixed3 60.45 / adaptive 50.55; code 141.2 / 98.35 / 140.05; reasoning 112.9 / 90.85 / 110.2; recall 132.3 / 96.15 / 133.4; code-reasoning-mixed 68.15 / 80.45 / 89.05. So the integrated default is a **+30.7 %** mixed-phase win and a small recall win, a tie on code, -2.4 % on reasoning and roughly flat on prose at this seed (the submission's own gain was against fixed 3, not against the default fixed 7, which it did not A/B — its prose seed/length table read fixed 3 55.8 vs fixed 7 48.7; we measured adaptive +7.4 % over fixed 7 on prose seed 43/N 1024 and +1.2 % on seed 42/N 256). 3-GPU tensor split: adaptive loses to fixed 7 on both prose (75.95 vs 81.05 t/s) and code (218.8 vs 226.1), hence default off there. n_max 15 single GPU: adaptive 58.4 / 283.2 vs fixed 15 60.2 / 311.6 (prose / code), hence the n_max 7 guard. The contributor's RX 7900 GRE + RX 9070 arms remain theirs. Full validation in `WORKLOG.md` 261225.011; `benchmarks/2026-12-25-pr639-dflash2-adaptive.md`.

### 261225.009 amendment (r634, GitHub issue #640, register @zbldr): sub-2048 MiB MoE-cache budgets, explicit-small-budget slab floor and plain fallback, `--moe-cache-fit` stays on the delivery arena (`0012` + `0017` + `0019`)

**What it carries.** Issue #640 (`@zbldr`, 16 GiB `gfx1101`) reported that `--moe-cache-mib 576` aborts in `resolve_total_locked()` because `MOE_EXPERT_CACHE_MIN_MIB_PER_DEV = 2048`, and that `MOE_EXPERT_CACHE_MIB=0` overrides `--moe-cache-mib` and disables both caches with no path to upstream `ClassLRU`.  The maintainer's direction was to keep upstream dormant and fix the delivery's tight-budget handling: the hard floor is now a **64 MiB/device technical minimum** in `moe-expert-cache.cu`; the slab's default arena floor follows an explicit small budget (`ggml-cuda-slab.cu`, per-device `MOE_EXPERT_CACHE_MIB` or `MOE_EXPERT_CACHE_MIB_TOTAL / visible_devices`, unless `GGML_CUDA_SLAB_MIN_ARENA_MIB` is explicit) and slab init requires **2x** the budget of mapped arena space so wide-prefill work growth cannot immediately evict it.  If the slab still cannot host an explicit small budget, it disarms and the run takes the plain no-slab bounded raw-arena path (`ggml_cuda_slab_plain_fallback_begin()`, latched); AUTO keeps the issue #136 streaming fallback (`moe_cache_disable_streaming`).  The same change fixes the incidental `--moe-cache-fit` bug: `common_moe_cache_fit()` no longer leaves `params.moe_cache_size` set (upstream `llama_moe_cache`'s only construction gate), preserving an explicit delivery env budget and leaving the cache size to the delivery arena's auto/explicit sizing.  `common/arg.cpp` help names the 64 MiB/device minimum and recommends `--kv-window N` on tight VRAM; regenerated CLI/completion/server docs follow in block `0019`.

**Placement / adaptations.** No block added, renumbered or retired; no new env variable, CLI option or `#define`.  Block `0012` carries the core cache/slab/fallback and `--moe-cache-fit` hunks (`moe-expert-cache.cu`/`.h`, `ggml-cuda-slab.cu`, `ggml-cuda-vmm.h`, `ggml-cuda.cu`, `common/common.cpp`); block `0017` the `common/arg.cpp` help/comment; block `0019` the three generated docs.  Gate **68** `scripts/gate-moe-cache-cli.sh` gains B6a-e (576 MiB total/env budget runs with the arena ON and T0; `--moe-cache-mib 63` refused at the 64 MiB floor) and section G (`GGML_CUDA_SLAB_MIN_ARENA_MIB=999999`: AUTO streams with no `tables=`, explicit small budget logs `falling back to the plain`, keeps its arena at 576 MiB and reads T0).  Credit: `CONTRIBUTORS.md` (`@zbldr`, issue #640, `register`).

**Evidence (tree `54ca39daef3c8c36f81af644d20f2fcec894f24d`, derived tip `620b3f9cb`, release `v20-9c6a37dab-r634`).**  `gate-moe-cache-cli.sh` **PASS 42/42** on gfx1201/ROCm 10.2 (pre-fix `control-neg` still fails exit 134); local Qwen3.6-35B-A3B UD-Q4_K_M 1 GPU cache off 20.1 t/s vs `--moe-cache-mib 576` **32.2 t/s (+60 %)**, 1024 36.2, 2048 45.3, all `577 chars sha=842bb11879b5`; ballast tight-VRAM arms (leave-free 6/5/4/3 GiB): slab or plain fallback keeps full 575.5 MiB at 5-6 GiB (29.4/29.2 t/s vs off 19.6), clamps 225.9 MiB at 4 GiB, streams cleanly at 3 GiB; Qwen4 MTP arm off 26.5 vs 576 **37.9 t/s**, acceptance `0.71739` identical; `--moe-cache-fit` gpt-oss-20B MXFP4 leaves upstream dormant and runs delivery arena `tables=72` / 9682.0 MiB.  `validate-set.sh` PASS (strict 21/21, tree match, closure 9 within 32, syntax 74 within 76, rung 0 unexplained / 0 moved / 2 new env mentions, hub churn 0, credit 0 debt); whole-set `all` build rc 0; `check-gen-docs.sh` PASS; `check-shlib-symbols.sh` 16/16; `check-offline-tests.sh` PASS (4 env-exempt); canonical `gate-prefill-logits.sh` **0.000000 / 100.000 %**; `gate-moe-residency-repro.sh --quick` PASS (`86b796d314e3`, 4/4 + rows-host 4/4); local coherence 4B Q8_0 `111 chars sha=7e6229b260f6` (1 GPU and 3-GPU tensor); cross-arch: gfx1100 (`fingon`) build rc 0, coherence 9B `116 chars sha=0fcee4c7c9cb`, small 576 arm `575.7 MiB` + forced plain fallback; gfx1151 (`halo`, APU where the MoE cache system is disabled because GPU memory is host memory) build rc 0, coherence 4B `111 chars sha=7e6229b260f6`, `--moe-cache-mib 576` exits 0; GPU journal clean.

### 261225.007 amendment (r633, contributor PR #636, register @Radu0120): RDNA few-waves matmul occupancy (blocks `0001` + `0007`)

**What it carries.** Contributor PR #636 (`@Radu0120`, base r628): the 9..16-column few-row MMQ WMMA kernel is
compiled for fewer waves per SIMD / more VGPRs on RDNA3_0, RDNA3_5 and RDNA4 (9 for Q4_K/Q5_K/IQ4_NL, 6 for
Q6_K), in a separate copy so the <=8-column kernel's codegen is untouched; the Q4_K MMVQ 1..8-column kernel on
RDNA3_0 has a 6-wave copy for large dense matrices with the 4-rows-per-block verify path from 6 columns.  Both
are codegen-only, bit-identical.  Kill switch `GGML_CUDA_RDNA_FEW_WAVES=0`; presence-only census
`GGML_CUDA_RDNA_FEW_WAVES_LOG=1`.

**Placement / adaptations.**  No block added, renumbered or retired.  Block `0001` carries the helper/census in
`common-rdna-host.cuh`; block `0007` carries the WMMA wide kernel, the Q4_K MMVQ wide kernel and the dispatch in
`mmq-few.cu` / `mmvq.cu` (rows-per-block lookup uses the active device table).  The contributor's scope was
gfx1100-only; the WMMA arm was measured on gfx1151 (+13.6..13.8 % at pp9/12/16) and gfx1201 (+14.7..15.2 %)
and enabled there, while the Q4_K MMVQ arm stays RDNA3_0-only (6 waves regressed W=1..8 on the other two).  The
switch was renamed from `GGML_CUDA_RDNA3_FEW_WAVES` to `GGML_CUDA_RDNA_FEW_WAVES`; the block messages record
r633/PR #636.  Added gate **80** `scripts/gate-rdna-few-waves.sh`, numeric register row `r633-rdna-few-waves`,
`DIAGNOSTIC.md`/`ENVIRONMENT.md` §66, `INVARIANTS.md` r633, `CONTRIBUTORS.md` (`@Radu0120`, `register`),
`benchmarks/2026-12-25-pr636-rdna-few-waves.md` and `archive/work/pr-636-gfx1100-few-waves-r628/`.

**Evidence (tree `07cd7a97e32c7e92e18aa5bcc6c72382027f9385`, derived tip `f725d04d9`, release `v20-9c6a37dab-r633`).**
Gate 80 **PASS** (gfx1201; default `mmq_few_wmma type=q4_K max_waves=9`, kill switch silent, `MUL_MAT`
q4_K/q5_K/q6_K/iq4_nl 174/116/96/98 both arms, width probe hashes identical, DFlash `9c7d38614880`, GPU journal
clean); reaching prefill-logit A/B vs `GGML_CUDA_RDNA_FEW_WAVES=0` **0.000000 / 100.000 %** (base PPL 10.5448),
canonical **0.000000 / 100.000 %**; `validate-set.sh` PASS; whole-set `all` build rc 0; `check-shlib-symbols.sh`
16/16; `check-gen-docs.sh` PASS; `fingon`/`halo` final builds and width-probe/op/DFlash arms identical; full
record `WORKLOG.md` 261225.007.

### 261225.005 amendment (r632, contributor PR #637, register @zhq445078388): cap slab-inactive pipeline staging depth against live free-VRAM headroom (`0019`)

**What it carries.**  Contributor PR #637 (`@zhq445078388`, base r628; submission archived under `archive/work/pr-637-sched-pipe-wddm-cap-r628/`).  On a slab-inactive transport (Windows WDDM, `GGML_CUDA_SLAB=0`, a dense/declined slab) `sched_pipe_free_vram_rule()` treated a live free-VRAM reading of `0` (`fr == 0 && tot > 0`) as unknown and returned depth **3**.  **Premise correction:** the backend's `optional_alloc_within_free_cap()` floor (`GGML_CUDA_OPTIONAL_ALLOC_MIN_FREE_MIB`, default 768 MiB, from r572) already refused the actual over-headroom staging allocation; what remained was the scheduler planning a non-zero depth and retrying futile `stage_buffer()` fills on every host-weight split (no 3 x 850 MiB allocation occurred).  Block `0019` now makes the scheduler's non-slab depth follow the same headroom rule: `sched_pipe_min_free_vram()` counts a reported `0` free with non-zero total as known (when the cap is on) and takes the minimum across GPU/ACCEL backends (META excluded -- it reports a summed figure); `sched_pipe_wddm_min_free_bytes()` mirrors the backend's optional-allocation floor ladder; `sched_pipe_cap_depth_for_free_vram()` caps the legacy depth against `(min_free - floor) / (pipe_size + 512)` with a `SIZE_MAX - 512` overflow guard; `ggml_backend_sched_pipe_begin()` degrades cleanly to depth 0 (`pipe_n_buf = 0`, `pipe_n_host = 0`, serial/gather path) when headroom cannot fit one buffer, re-enables when headroom returns, and re-caps/releases dropped slots via `stage_release` when a held ring's `pipe_size` grows (`pipe_size_grew` captured before the update); the `compute_split` pipeline paths guard `pipe_n_buf > 0`.  The cap is logged once per scheduler transition (`pipe_cap_logged_legacy/chosen`).  The slab-active path returns before any `ggml_backend_dev_memory()` query (`0` live queries, bit-identical).  Kill switch `GGML_SCHED_PIPE_WDDM_CAP=0` restores the exact pre-patch legacy depth behaviour, including `fr == 0 && tot > 0 -> 3` and no growth-while-held re-cap.

**Placement / adaptations.**  Block `0019` only (the layer that owns `ggml_backend.cpp`'s scheduler `pipe_begin`/`compute_split` lines; the pre-existing `sched_pipe_free_vram_rule`/`sched_pipe_choose_bufs` lines live in earlier layers and are amended here as later-layer lines).  No block added, renumbered or retired; no new `#define` or numeric change.  Adaptation: the growth-while-held re-cap now requires the cap to be on (`sched_pipe_wddm_cap_enabled()`), so `GGML_SCHED_PIPE_WDDM_CAP=0` restores the exact pre-patch path; docs add `GGML_SCHED_PIPE_WDDM_CAP` to `DIAGNOSTIC.md` §31 (kill switch, default on); `scripts/gate-stage-keepup.sh` gains section **H** (slab-inactive `GGML_CUDA_SLAB=0` + partial cache: uncapped stages `N host-weight split(s), 1 buffer(s)`, a forced `GGML_CUDA_OPTIONAL_ALLOC_MIN_FREE_MIB` floor caps `1 -> 0` and names the serial/gather fallback with no staging census, `GGML_SCHED_PIPE_WDDM_CAP=0` restores the legacy staging census while the pre-existing optional floor still refuses the fill, and all three arms read one greedy hash).  Credit: `CONTRIBUTORS.md` (`@zhq445078388`, PR #637, `register`).

**Evidence (tree `4c925912ef959e8c7d46f21feed03486f260be7d`, derived tip `a6cfc1e9f`, release `v20-9c6a37dab-r632`).**  `scripts/gate-stage-keepup.sh` **PASS** (A-H) on gfx1201 / ROCm 10.2: section H (`GGML_CUDA_SLAB=0`, `MOE_EXPERT_CACHE_MIB=2048`, Qwen3.6-35B-A3B UD-Q4_K_M, 1 GPU) reads uncapped `78 host-weight split(s), 1 buffer(s) of 288.0 MiB`, capped `pipeline staging depth capped 1 -> 0 ... falling back to serial/gather path` with no staging census, and kill switch legacy staging census plus `optional device allocation refused`; all three text arms `49bf8044ec4b`; section E unaffected (`78 host-weight split(s), 3 buffer(s)`, text `4c86f56df048` on/off); section G `set=468 served=468 declined=0`; sections A-C text `bfe4242c6a53`, F pair floor/text `bfe4242c6a53`.  `gate-host-pool.sh` **60/60** (text `156 chars sha=83d058e8af9c`, KLD `0.000000 / 100.000 %`); canonical `gate-prefill-logits.sh` **0.000000 / 100.000 %** (and device 1 against the same base with `--allow-base-mismatch` **0.000000 / 100.000 %**); `gate-two-lane-prefill.sh` **15/15** (text `86b7f9b5aa80`); `test-backend-ops -o MUL_MAT_ID` **1793/1793** and `MOE_EXPERT_CACHE_SELFTEST=1 -o ADD` **180/180**; `validate-set.sh` PASS (strict 21/21, tree match, closure 9/32, syntax 74/76, rung 0 unexplained / 1 new env, hub churn 0, credit 0 debt); whole-set `all` build rc 0; `check-gen-docs.sh` PASS; `check-shlib-symbols.sh` 16/16; `check-offline-tests.sh` PASS (4 env-exempt); `test-kv-cache` PASS; `gate-optional-build.sh` SKIP (0 artifacts); coherence 4B Q8_0 `100 chars sha=1c5d32ac537d` on both 1 GPU and 3-GPU tensor; cross-arch builds/coherence: gfx1100 (`fingon`) whole-set `all` build rc 0, coherence 9B Q8_0 `101 chars sha=aa6691ba9089`; gfx1151 (`halo`) whole-set `all` build rc 0, coherence 4B Q8_0 `100 chars sha=1c5d32ac537d`; GPU journal clean.

### 261225.003 amendment (r631, contributor PR #634, register @briansp2020): windowed KV slot restore slides the window, commits its steady footprint and reserves a slide unit (`0014`)

**What it carries.**  Contributor PR #634 (`@briansp2020`, base r626): with `--kv-window`, a slot/state restore (`state_read_data`) writes a sequence whose extent is far past the resident window.  The spill boundary was advanced only by a batch `apply()`, so `grow_for` wrote every restored cell into new VRAM; once the pools/slab had taken the free VRAM, `grow_for` refused the mapping and the guard refused the writes (the reporter's two-deep-slot repro: 21 refused writes on gfx1100; here reproduced pre-fix on gfx1201 with a 24 392-token slot restore under 64 MiB free VRAM: 14 refused writes and 5.2 s restore against 0 and 0.18 s post-fix).  Block `0014` now: `state_read_data` slides the window to the placed cells' used extent first (via the existing `grow_regions` padded/used contract); `init_tensor` commits the steady footprint W + the graph's n_kv pad (`LLAMA_KV_N_PAD_MIN`; `LLAMA_KV_N_PAD_PREFILL` default 8192 on a multi-device split) + one map unit of grid rounding, clamped to the tensor's own stream extent, since the spill boundary floors while the mapped extent ceils; `ggml_cuda_vmm_region_prepare_window` pre-takes both staging scratches and one map-unit slide reserve per device and `ggml_cuda_vmm_region_reserve_retake` retakes it at grow; `vmm_map` still tries the quarantine hold first and spends the reserve only when the hold or a device `cuMemCreate` fails, then retakes it after the hold is released; the reserve is refcounted and released with the last windowed region on a device; the stage mirror fill starts no higher than each segment's `valid` prefix; the `LLAMA_KV_REGION_DEBUG` grow line also logs a slide whose mapped total did not change (a pre-committed flip changes only mapped_host); `vmm_region.cu` takes `<atomic>/<mutex>` in this block (block `0016` keeps `<set>/<utility>`).  The submission's `kv_region_stage_note_write` helper was DROPPED: r630's region-write invalidation (`set_tensor`/`set_tensor_2d`/`memset_tensor`/`clear`/`cpy_tensor`) already marks the mirror dirty on the restore's writes, and the batch note-write contract is for `set_rows` graph batches.  No new env var, CLI option, `#define`, block or numeric change.

**Placement.**  Block `0014` only: `src/llama-kv-cache.cpp` (`state_read_data` slide), `ggml/src/ggml-cuda/ggml-cuda.cu` (pad helper, `grow_cells` reserve retake + mirror fill start + debug host-slide line, `init_tensor` steady commit + `prepare_window`), `ggml/src/ggml-cuda/ggml-cuda-vmm-region.{cu,h}` (reserve, `prepare_window`, `reserve_retake`, release cleanup, includes).  `scripts/gate-kv-residency.sh` gains the window-restore arms (`rref`/`rrestore`, `PROMPT_RESTORE`, `RESTORE_RESERVE_MIB`, `RESTORE_PORT`, ctypes HIP holder, 4B `-c 32768 --kv-window 8192` q8_0, a 24 392-token slot save/restore under 64 MiB free VRAM, 0 refused writes and restored prefix == fresh prefill); `MANIFESTS.md` gate 19 and `scripts/README.md` note them.  Credit: `CONTRIBUTORS.md` (`@briansp2020`, PR #634, `register`).

**Evidence (tree `42078957f5d2e2ed31a034f92b5c5f887795e000`, derived tip `a83ac4f17`, release `v20-9c6a37dab-r631`).**  `scripts/gate-kv-residency.sh --window-only` **PASS** on gfx1201 (selftest, window arms `be904e86f248`, restore arm held 27 546 MiB / restored 24 392 tokens / ref 24 392 tok `605ada875848` / restored 19 tok `605ada875848` / 0 refused writes, stage arms `865b41ce941e`, sstale `10cb3f2e2d08`/`840dcf2d9f8c`, faults 0, journal clean); `scripts/gate-kv-window-split.sh` **PASS** (all 3/2/1-device, uneven-split, MTP, c=1048576 and fit arms; padded commit 8192 multi-device); `scripts/validate-set.sh` PASS; whole-set `all` build rc 0; `check-gen-docs.sh` PASS; `check-shlib-symbols.sh` 16/16; `test-kv-cache` PASS; canonical `gate-prefill-logits.sh` **0.000000 / 100.000 %**; coherence 4B 3-GPU tensor `100 chars sha=1c5d32ac537d` (A/B equal to r630); cross-arch gfx1100 (`fingon`) build + `test-kv-cache` + coherence 9B `0fcee4c7c9cb` + `gate-kv-residency.sh --window-only` **PASS** (`MODEL_WIN=9B`, restore ref == restored `6cdf9720a759`, 0 refused); gfx1151 (`halo`) build + `test-kv-cache` + coherence 4B `7e6229b260f6`.

### 261225.001 amendment (r630, GitHub issue #635, register @katalystnord): invalidate the overlapped KV stage mirror when a batch rewrites spilled cells (`0014`)

**What it carries.**  GitHub issue #635 (`@katalystnord`) reported that with `--kv-window`, a second long prompt in the same server could be answered from the first prompt's bytes: the overlapped KV stage's pinned mirror was filled only when the spill boundary advanced, and a batch that rewrote cells inside the already-spilled prefix (a new prompt, a K-shift, a tensor write, a clear, a state restore, a stream copy) never invalidated it.  `ggml_cuda_kv_stage_dirty()` existed with no caller, and `grow_cells` cleared `dirty` after the first tensor, leaving the other tensors' stale prefixes.  Block `0014` now makes `llama_kv_cache_context::apply()` report the batch's lowest written cell to `grow_regions`; a new `llama_kv_stage_note_write` hook compares it per region tensor against the spilled boundary (`first_cell * nb1 < lead_bytes`), marks the mirror dirty and bumps its content generation, skips the fill for that batch, and makes stage launches read the region in place.  The next clean batch calls `ggml_cuda_kv_stage_mirror_refresh()`, which now grows/copies the whole mirror to each tensor's current `lead_bytes` (covering bytes spilled while dirty) and honours `LLAMA_KV_STAGE_MIRROR_FAULT`; `grow_cells` clears `dirty` only after every tensor succeeds.  Region tensor writes (`set_tensor`, `set_tensor_2d`, `memset_tensor`), region `clear`, region `cpy_tensor` and the K-shift input (`set_input_k_shift` via `llama_kv_stage_dirty_buffer`) invalidate the mirror; the Meta row-split path is skipped because the stage is declined there.  No new env var, CLI option, `#define`, block or numeric change.

**Placement.**  Block `0014` only: `ggml/src/ggml-cuda/ggml-cuda.cu` (`kv_stage_batch_writes_spill`, `kv_stage_skip_batch`, the note-write and dirty-buffer hooks, `mirror_refresh` extent/fault handling, `grow_cells` batch/spill gating, `fill`/`begin` skip, tensor-write/clear/cpy invalidation and the two proc-address exports), `src/llama-kv-region.{h,cpp}` (the note-write and dirty hooks, `grow_regions`' `first_written` parameter and the hook call), `src/llama-kv-cache.{h,cpp}` (`apply()`'s `first_written`, the `grow_regions` declaration and `set_input_k_shift`'s dirty loop).  `scripts/gate-kv-residency.sh` gains the two-request stage arms (`sstale_ref` / `sstale_res`, `MODEL_STAGE_SERVER`, `SSTALE_PORT`) on the reporter's Qwen3.8-27B UD-IQ3_S; `MANIFESTS.md` gate 19 and `scripts/README.md` note them.  Credit: `CONTRIBUTORS.md` (`@katalystnord`, issue #635, `register`).

**Evidence (tree `3c2be40b3f838608a71f650c6da267d0659b1bf7`, derived tip `4d5c4245b`, release `v20-9c6a37dab-r630`).**  `scripts/gate-kv-residency.sh --window-only` **PASS** on gfx1201 and gfx1100 (`fingon`): the new two-request arm reads request 1 `10cb3f2e2d08` and request 2 `840dcf2d9f8c` (gfx1201) / `81eb31796938` (gfx1100) identically on the default stage arm and `LLAMA_KV_STAGE=0`, with `staged N>0`, `faults 0`, mirror `bad 0`, and clean GPU journals; pre-fix default answered the first prompt's `cedar-41` where `LLAMA_KV_STAGE=0` answered `willow-57`.  `validate-set.sh` PASS (strict 21/21, tree match, closure 9 within ratchet 32, syntax 74 within ratchet 76, rung 0 unexplained, hub churn 0, credit 0 debt, check 14 OK); whole-set `all` build rc 0 on gfx1201, gfx1100 and gfx1151 (`halo` build + `test-kv-cache` + coherence 4B `7e6229b260f6`); `check-gen-docs.sh` PASS; `check-shlib-symbols.sh` 16/16; `test-kv-cache` PASS; canonical `gate-prefill-logits.sh` **0.000000 / 100.000 %**; coherence 4B 3-GPU tensor `111 chars sha=7e6229b260f6`.  Full record: `benchmarks/2026-12-25-issue635-kv-stage.md`, `WORKLOG.md` 261225.001, `INVARIANTS.md` r630.

### 261224.026 re-base amendment (r629, upstream snapshot `9c6a37dab`): re-cut onto 2026-12-24 upstream, delivery layers preserved

**What changed.**  Re-based the r628 delivery set onto upstream **`9c6a37dab`** (2026-12-24 snapshot; 143 commits from `6a72ead81` across 10 hops, `wip/upstream-rebase-261224/` moved to `archive/work/upstream-rebase-261224/`).  At L4 the upstream tree must stay ahead of the delivery: 20 official layer blocks `0000`-`0019` plus temporary `0300` (21 default patches, 0 optional; `v20-9c6a37dab-r629`).  Final tree `f7b4958ebb9bc15328dc0fa6a525715943ec60ee`, derived tip `6e4e396d6`.  The upstream delta's absorbed material (`mm-small-k.{cu,cuh}` + `MM_SMALL_K_MAX_K/M`, upstream `GGML_CUDA_ALLREDUCE`) is recorded in `patches/FILE-SET-RETIREMENTS.tsv`; re-cut line ownership deferred three heavily-merged TUs (`mmq.cu`, `mmq.cuh`, `mm.cu`) to the completing layer block for syntax closure and updated the closure allow register.  The layer content, block count and option/environment surfaces are otherwise unchanged; the delivery carry fixups (HOP-5 Q8_1 cache invalidation, graph-opt env read, `--prompt-hints`; HOP-8 split-copy naming; HOP-9 `n_layer_weights`/`n_layer_offload`; generated docs) are folded into their owning blocks.  Details: `WORKLOG.md` 261224.026/.027 and `archive/work/upstream-rebase-261224/`.

### 261224.015 amendment (r628, contributor PR #629, register @zhq445078388): non-identity MoE gate+up+GLU decode fusion with independent `gate_ids` (`0000` + `0006` + `0008` + `0011`)

**What it carries.**  Contributor PR #629 (`@zhq445078388`, base r619, folded on the r627 tree; submission archived under `archive/work/pr-629-moe-nonid-glu-decode-fusion-r619/`).  The decode gate+up+GLU fusion (`mul_mat_vec_q_moe`) previously required BOTH routed lanes to be identity (fully resident); a partial expert arena with a published slot remap stood the fusion down to the per-op chain.  The patch adds pure-C++ `ggml/src/ggml-cuda/moe-glu-fuse.h` decision helpers; `moe_cache_table_fusion_serves()` admits an identity table or a non-identity table with a published remap at decode width; `moe_cache_redirect_fused()` resolves each lane independently (arena + own remap) and fills `gate_ids_cpy`; `moe_cache_fusion_serve()` classifies STAGED/REDIRECT/MIXED through the helper; `ggml_cuda_mm_fusion_args_{host,device}` gain `gate_ids` / `gate_ids_stride`; `mul_mat_vec_q_moe` reads the gate lane's own remapped id and cold geometry and guards a negative `raw_gate_id`; prefill callers that pass no `gate_ids_cpy` stand down `MIXED` for any slot remap (safer than the old up-remap reuse); the biased pair arms additionally stand down when either lane carries a remapped ids buffer, and `mmvf.cu` asserts a separate gate remap never reaches its identity-only paths.  Kill switch `GGML_CUDA_MOE_NONID_GLU=0` restores the identity-only guard (`DIAGNOSTIC.md` §1.2).  No new block, no renumbering, no numeric change (exact fallback: `--ub 1` and `--ub 4` A/B vs the kill switch both `0.000000 / 100.000 %`; `scripts/numeric-defaults.tsv` row `r628-moe-nonid-glu`).

**Placement.**  Folded by line ownership into existing layers: block `0000` carries the `mm.cuh` `gate_ids` fields on both fusion-args structs and the `mmvq.cu` gate_ids plumbing + shared-expert serve call; block `0006` carries the `mmvq-moe.cu` kernel gate-lane id/cold/negative-guard changes; block `0008` carries `moe-glu-fuse.h`, the `moe_cache_*` query/redirect/classify changes and the `moe-expert-cache.h` declarations; block `0011` carries the `ggml-cuda-try-fuse.cu` fusion-guard/args/stand-down changes and the `mmvf.cu` assertion.  No caller sits before its definition; closure stays 7 within ratchet 32; block syntax 63; rung reconciliation 0 unexplained / 0 moved / 1 new env (`GGML_CUDA_MOE_NONID_GLU`); hub churn is code-only in `mm.cuh` (19 tokens added).  Added gate **79** `scripts/gate-moe-nonid-glu.sh`; fixed `scripts/gate-host-pool.sh`'s `pinlate` non-vacuity branch so the per-table-ring arm accepts the latch + pre-latch pool fills as the proof when no slot fill has to fail after the refusal (the two checks above are the HARD ones; the old branch failed 1/60 on a valid arm).

**Evidence (tree `523331c40f47e59252ccacf4182fab4dba511169`, derived tip `a2671bea9`, release `v20-6a72ead81-r628`).**  Gate 79 **PASS** (Qwen3.6-35B-A3B UD-Q4_K_M 1 GPU `-ncmoe 24`, 2048 MiB arena, pins `ROCBLAS_USE_HIPBLASLT=0,MOE_EXPERT_HEATMAP=load`: default `mmvq_glu 94` in-place vs kill switch `46`, `mixed_lanes=0`, one greedy hash `6541eadb9041`, GPU journal clean); same gate on gfx1100 (`fingon`) PASS with the same counts/hash.  `gate-prefill-logits.sh` canonical `0.000000 / 100.000 %`; reaching A/B vs `GGML_CUDA_MOE_NONID_GLU=0` `0.000000 / 100.000 %` at `--ub 1` (`-c 128 --chunks 4`, base PPL 7.7226) and `--ub 4` (`-c 256 --chunks 4`, base PPL 8.7201).  Perf A/B `llama-bench -p 0 -n 1024 -r 2` on the gate shape (pins): r627 90.4 / candidate 95.3 t/s (+5.4 %), kill switch 90.3 (full record `benchmarks/2026-12-24-pr629-moe-nonid-glu.md`).  Full validation in `WORKLOG.md` 261224.015.

### 261224.013 amendment (r627, contributor PRs #627 + #628, register @zhq445078388): draft-aware `--fit` balance, non-cliff MoE arena fit, narrow-ubatch MTP reserve, preflight teardown reset and near-full identity graduation (`0008` + `0012` + `0013` + `0014`)

**What it carries (paired contributor PRs, base r619, folded on the r626 tree; submissions archived under `archive/work/pr-627-moe-sfit-non-cliff-arena-and-draft-reserve-r619/` and `archive/work/pr-628-moe-sizing-identity-graduation-r619/`).**
- **PR #627 0001 -> block `0014`**: `common/fit-draft-balance.h` + `common/fit.cpp` — when `--fit` finds every device target met on a full-offload `-sm layer` split with host experts and no user tensor split, shift boundary layers between adjacent devices to increase minimum headroom across target dense bytes, host experts and the draft model/context/compute (MTP compute capped to the narrow `MTP_DRAFT_N_UBATCH` probe budget), keeping every draft unit on its probe device (and a shared MTP head on the target output device).  Kill switch `LLAMA_FIT_DRAFT_BALANCE=0`.  Draft geometry is captured before context creation so a separate MTP head that cannot build a context during fitting (`qwen4exp` needs `ctx_other`) is still covered; the submission's name `LLAMA_FIT_DRAFT_RESERVE` was corrected to the name its README/PR body used (`LLAMA_FIT_DRAFT_BALANCE`).  Model-free oracle `tests/test-fit-draft-balance.cpp` (registered in ctest in this block).
- **PR #627 0002 -> block `0012`** (helper `ggml/src/ggml-cuda/moe-arena-fit-plan.h` in `0008`; all callers in `0012` by line ownership): replaces the all-or-nothing drop-to-0-slots cliff with independent per-component non-cliff fitting, including exact slab `head_pad`/`slab_unit` byte accounting and `need_full` sibling deduction; kill switch `MOE_EXPERT_CACHE_NONCLIFF=0` restores the legacy drop-to-0 allocation (with `MOE_EXPERT_CACHE_IDENTITY_PREF=0` restoring pre-r117 uniform).  Default suppresses the identity drop-to-0 cliff and runs the non-cliff planner when per-layer SIZING did not run.
- **PR #627 0003 -> blocks `0013` + `0014`**: tiered single-layer narrow-ubatch MTP draft compute reserve (`common_draft_reserve_compute_bytes`: `384/512/768 MiB` at `n_ctx <= 64K / <= 128K / > 128K` for `kv_layers == 1 && n_ubatch <= 512`; flat `768/1024` otherwise) in `0013`, and `common/common.cpp`'s derive call uses the draft ubatch for any `has_mtp()` (including a separate `-md` MTP head) in `0014`; an explicit `MOE_EXPERT_CACHE_AUX_RESERVE_MIB` still wins.
- **PR #627 0004 -> block `0012`**: `moe_cache_forget_all` resets preflight state on an empty-table teardown (`reset_preflight_state_locked`, `g_preflight_disabled`, `moe_cache_has_preflight`), fixing the stale `--fit` dry-run high-water mark that could produce a 0.0 MiB arena when layers shift between GPUs; active multi-model devices are preserved.
- **PR #628 -> blocks `0008` + `0012`**: deterministic Identity Graduation Pass in `moe_expert-cache-plan.h` (`0008`) and its wiring/census/re-arm in `moe-expert-cache.cu` (`0012`): default-on `MOE_EXPERT_CACHE_SIZING_PROMOTE_ID=1` lifts the legacy `n_experts - 1` `id_cap`, graduates near-full layers (`cur_slots >= 80 %` of `n_experts`) to `slots == n_experts` (`identity=true`) by donating coldest tail slots only from layers contributing useful bytes on deficit devices, within a bounded cumulative prior-mass loss `MOE_EXPERT_CACHE_SIZING_PROMOTE_MAX_LOSS_PP` (default `0.15`, `NaN`/negative clamped to `0`), with exact per-device `int64_t` budget and full rollback; shadow re-arm keeps promoted layers in the identity partition with slab shrink accounting and a `min_rep_floor` representability guard.  `MOE_EXPERT_CACHE_SIZING_PROMOTE_ID=0` restores the legacy cap bit for bit.

**Placement / adaptations.**  No block added, renumbered or retired: the fold follows current line ownership (helper header + pure planner in `0008`; all cache-engine wiring, preflight reset, non-cliff caller, logs and tests in `0012`; draft-reserve tier function in `0013`; fit balance and derive call in `0014`), keeping closure at 7 within ratchet 32 and block syntax at 63.  Added offline tests to `tests/test-moe-cache-plan.cpp` (`test_moe_arena_fit_noncliff_plan`, `test_identity_graduation_pass`) and `tests/test-fit-draft-balance.cpp`; added gate **78** `scripts/gate-moe-sizing.sh` (default promotes > 0 and identity > kill switch, kill switch `promote_id=off promoted=0`, non-cliff `zero_layers=0` vs legacy drop-to-0 negative control, MTP reserve `compute 384` tier, one greedy hash across all four arms, GPU journal clean).  Documented `LLAMA_FIT_DRAFT_BALANCE` (`DIAGNOSTIC.md` §3), `MOE_EXPERT_CACHE_NONCLIFF` + `MOE_EXPERT_CACHE_SIZING_PROMOTE_ID` (`DIAGNOSTIC.md` §1.2), `MOE_EXPERT_CACHE_SIZING_PROMOTE_MAX_LOSS_PP` (`ENVIRONMENT.md` §1.2) and the `MTP_DRAFT_N_UBATCH` reserve tier; credit in `CONTRIBUTORS.md` (`register`).

**Evidence (Linux gfx1201 / ROCm 10.2, tree `b740b1f88d5e39e9bc0b13d4dc711c1209f199ee`, derived tip `aeeb51012`; full record `benchmarks/2026-12-24-pr627-pr628-moe-sizing.md`).**  `scripts/gate-moe-sizing.sh` (gate 78) **PASS** on Flash-Next GSQ-RCO-IQ3_S + shared Q4_K_M MTP, 2 GPUs `-sm layer -c 32768 -b/-ub 6144 -cmoe -lme auto`: default `identity=44 promoted=19 loss=0.1358pp` vs `PROMOTE_ID=0` `identity=25 promoted=0`; `SIZING=0` non-cliff `zero_layers=0` vs `NONCLIFF=0` legacy `46 of 48 ... 2 dropped to 0`; all four arms read one greedy text `7a8734a9f1a6`; draft reserve estimate `compute 384` (vs the old 1024 tier).  Full validation record: `WORKLOG.md` 261224.013.

### 261224.011 amendment (r626, contributor PR #632, register @briansp2020): qwen4exp sparse-MTP draft KV window (`0014`)

**What it carries.**  Contributor PR #632 (`@briansp2020`, base r618, folded on the r625 tree; submission archived under `archive/work/pr-632-qwen4exp-mtp-window-r618/`).  Qwen4exp's MTP draft attends sparsely by default (`LLAMA_MTP_SPARSE`, on), so `create_memory` builds a `llama_memory_hybrid_idx` (attention + indexer cache) that cannot be a draft KV window, and `graph_mtp` followed the same env switch.  Before this change `--spec-draft-kv-window auto|N` was silently ignored on that default path (no granted INFO, no declined WARN, draft cache stayed `-c` cells).  Now: when `llama_spec_draft_kv_cells()` grants a window, `create_memory` routes the MTP context to `create_memory_attn` (plain KV cache, dense draft attention, no indexer cache), logging one reroute INFO beside the ordinary window-geometry INFO; when the requested window is declined, the sparse hybrid-idx cache stays at full `-c` cells and the same declined WARN the plain path prints is logged under the same condition.  `graph_mtp` follows the memory type actually built (`dynamic_cast` of its memory context to `llama_memory_hybrid_idx_context`) instead of re-deciding from the env, so memory and graph cannot disagree.  `--spec-draft-kv-window 0` (default) is unchanged.  Also corrects the misleading `common/draft-reserve.cpp` comment: a separate `-md` qwen4exp MTP head does take a granted window too; the reserve still conservatively charges it the full `-c` cache.

**Placement.**  No block added, renumbered or retired.  `0014` only: `src/models/qwen4exp.cpp` (include `llama-ext.h`, the `create_memory` MTP window branch + comment, the `graph_mtp` memory-type `dynamic_cast` + comment) and `common/draft-reserve.cpp` (comment only).  Block 0014's commit message records r626/PR #632; `ENVIRONMENT.md` §3/§17.2 document the qwen4exp window routing and the corrected separate-head/reserve wording; `scripts/gate-qwen4exp-mtp-window.sh` is gate 77; credit in `CONTRIBUTORS.md` (`register`).  No new env var, CLI option or define; closure 7 within ratchet 32 (unchanged), block syntax 63, rung reconciliation 0 unexplained / 0 moved / 0 new, hub churn 0, credit 0 debt, check 14 OK.

**Adaptations found at review.**  (1) The qwen4exp routing is folded into block `0014` only (the rung that owns `graph_mtp`'s sparse branch and the draft-window plumbing), keeping the minimal chain and zero rung churn.  (2) Added `scripts/gate-qwen4exp-mtp-window.sh` (gate 77) because no existing gate reached this path: it pins the silent default, the granted reroute INFO/geometry INFO/no draft indexer cache/reserve cells, equality of text and exact acceptance with `LLAMA_MTP_SPARSE=0` + window, and both declined explicit-N and declined-auto WARN arms.  (3) Corrected `ENVIRONMENT.md` §17.2's "only an embedded MTP head: a separate MTP draft GGUF keeps its full cache" claim (verified false for a separate `-md` qwen4exp MTP head, which takes a granted window) and `common/draft-reserve.cpp`'s matching comment; the reserve's over-charge for a separate head is safe and unchanged.  (4) The submission's "logged in one INFO line" wording is corrected: the reroute prints one INFO and `create_memory_attn` prints the existing geometry INFO (two lines for a granted qwen4exp sparse window).

**Evidence (Linux gfx1201 / ROCm 10.2, tree `fda7ab6baf6a329b3fc09a48bc8dd72a846dc201`, derived tip `e5dd868ca`; full record `benchmarks/2026-12-24-pr632-qwen4exp-mtp-window.md`).**  `scripts/gate-qwen4exp-mtp-window.sh` **PASS** on Qwen4-35B-A3B UD-IQ4_XS (1 GPU, `-c 8192 --kv-unified`, `--spec-draft-kv-window 1024`): default sparse hybrid-idx silent at window 0; granted arm logs the reroute + `draft cache 1536 of 8192 cells` INFO, no hybrid-idx memory and only the target indexer cache, reserve `kv cells 1536, MTP draft window`; `LLAMA_MTP_SPARSE=0` + window reads the same text `f798027a6384` and exact same acceptance `0.38571 (27/70)`; explicit N=8192 decline WARN keeps sparse (two indexer caches, full 8192 cells) and default text/acceptance `0.56897 (33/58)`; auto decline at `-c 67584 -np 2 --kv-unified` WARNs on the 65536-cell cap and keeps sparse/default text; GPU journal clean.  Larger arm at `-c 131072` (same model, 1 GPU, q8_0 KV, MTP-2, one 256-token greedy reply on `prose-rdna-boosts.txt`): default/declined draft KV `136.00 + 17.00 = 153.0 MiB`, granted/sparse-off `1.59 MiB` (1536 cells), device free VRAM +214 MiB, all arms text `d6e28ed56682`; default/declined acceptance `0.77000 (154/200)`, granted/sparse-off `0.54959 (133/242)` (window below depth costs acceptance as documented, and the granted arm equals sparse-off+window exactly).  A separate `-md` qwen4exp Q4_K_M head arm also logs the granted reroute + window line (the `ENVIRONMENT.md` correction).  Submitter's 7900 XTX ROCm 10.1 VRAM saving (21,953 -> 21,675 MiB) reproduces in mechanism/direction with a smaller host-shape delta; their arms remain theirs.  Full validation record: `WORKLOG.md` 261224.011.

### 261224.009 amendment (r625, contributor PR #630, register @briansp2020): gfx1100 Q8_0 verify-width rows per block and dense row concat (`0000` + `0003`)

**What it carries.**  Contributor PR #630 (`@briansp2020`, base r612, folded on the r624 tree; submission archived under
`archive/work/pr-630-gfx1100-q8-verify-r618/`).  Two gfx1100 (RDNA3_0) launch-shape items at the MTP verify width
(2..4 tokens), both bit-identical by construction:
1. `mmvq-rdna-params.cuh`'s `calc_rows_per_block_weight()` gives an RDNA3_0 `Q8_0` weight 2 rows per block in the 8-warp
   block and 1 row in the one-warp `small_m` block for `ncols_dst` 2..8 (`GGML_MMVQ_RDNA3_Q8_0_RPB_WIDE` /
   `_RPB_NARROW`, build-time knobs), and the launcher's short-weight one-row fallback starts at
   `GGML_MMVQ_RDNA3_Q8_0_MIN_BLOCKS` (256 blocks = 512 rows) instead of the RDNA4 512; every other type keeps the shared
   floor.  Each row keeps its own dot product, K order and warp reduction.
2. The verify-width dense row concat (`ggml_cuda_mul_mat_row_concat_try_fuse`, `mmvq.cu`) also takes RDNA3_0 `Q8_0`: a
   group whose matmuls share the type, K, row stride and row count, and whose segments each take the concatenated
   launch's `small_m` and rows-per-block, runs as one ksplit launch (every row keeps its own unchanged dot product); a
   group whose concatenated grid lands in gfx1100's second dispatch-stall band `[2*slots-32, 2*slots]` (which
   `ggml_cuda_rdna3_wave_stall_pad` does not pad) is left as two launches.  The existing
   `GGML_CUDA_MMVQ_ROW_CONCAT_VERIFY` switch gates it and `GGML_CUDA_MMVQ_ROW_CONCAT_VERIFY_Q8=0` restores the
   pre-change RDNA3_0 launch.  The `GGML_CUDA_GDN_EPI_LOG` `row_concat_verify:` census covers the new arm and
   `GGML_CUDA_MMVQ_RDNA3_TWO_ROWS_TRACE=1` already prints `MMVQ_RDNA3_WEIGHT_RPB` for the rows-per-block rule.

**Placement.**  No block added, renumbered or retired.  Block `0000`: `mmvq.cu`'s `GGML_MMVQ_RDNA3_Q8_0_MIN_BLOCKS`
define (used only by the launcher and the matcher in this TU), the launcher `min_blocks_w`, the verify row-concat
matcher/branch/`static_assert`, and the comment.  Block `0003`: `mmvq-rdna-params.cuh`'s `GGML_MMVQ_RDNA3_Q8_0_RPB_WIDE`
/ `_RPB_NARROW` macros and the `calc_rows_per_block_weight()` Q8_0 arm.  Both block commit messages record r625/PR #630;
`DIAGNOSTIC.md` §7.4/§64 documents the widened switch scopes; credit in `CONTRIBUTORS.md` (`register`).  No new env
var or CLI option; three new build-time `#define`s.

**Adaptations found at review.**  (1) The RDNA3_0 verify concat is also gated by
`GGML_CUDA_MMVQ_ROW_CONCAT_VERIFY_Q8`, so `_Q8=0` really restores the pre-change RDNA3_0 launch (the submission used
only `_VERIFY`, which would have contradicted that switch's documented "the Q8_0 arm" semantics on RDNA3_0).
(2) `GGML_MMVQ_RDNA3_Q8_0_MIN_BLOCKS` was moved into block `0000`'s `mmvq.cu` (it is used only there; block `0003`
keeps the rows-per-block macros), so block closure stays at 7 instead of gaining a block-0000 -> block-0003 DEFINE
inversion.  (3) No new gate script: the width probe, server greedy text, and the two censuses are the oracles.

**Evidence (Linux gfx1100 / ROCm 10.2, box `fingon`, RX 7900 XTX; tree
`2e191d7f32c50f0ad812cac19b8fbf1d11ec0d93`, derived tip `964b6842a`; full record
`archive/work/pr-630-gfx1100-q8-verify-r618/logs/` and `benchmarks/2026-12-24-pr630-gfx1100-q8-verify.md`).**
Exactness: `test-logits-width-probe` P=2048 ub=512 on Qwen4-35B-A3B UD-Q4_K_XL and Q4_K_M reads the same 16-row
hash table as r624 (PASS, every `maxdiff_vs_W8=0`); server MTP-2 1024-token text/acceptance identical to r624 and to
the submission's hashes (`a73ba20d92e3` 381/568 sky, `abe86d7d5261` 397/554 hash table); MTP-3 and plain decode
256-token texts identical (`9f1fc78fb47b` / `c11aa2598c46`); 0 GPU faults in every arm.  Census: default
`row_concat_verify: q8_0 rows 512 512 tokens 2` and `MMVQ_RDNA3_WEIGHT_RPB type=q8_0 ... rpb=2`;
`GGML_CUDA_MMVQ_ROW_CONCAT_VERIFY_Q8=0` suppresses the `row_concat_verify:` line and leaves the probe hash unchanged.
Performance (12 interleaved loads S/C/Q, Qwen4-35B-A3B UD-Q4_K_XL server MTP-2 greedy 256-token replies, pins
`ROCBLAS_USE_HIPBLASLT=0 MOE_EXPERT_HEATMAP=load`): median t/s S (r624) / C (0001 only) / Q (both) = sky
202.0 / 205.45 / 207.6 (**+1.7 % / +2.8 %**, 0002 adds +1.0 %), hash table 195.3 / 198.55 / 200.25
(**+1.7 % / +2.5 %**, 0002 adds +0.9 %); every C and Q load read above every S load.  The submission's +2.5/+3.2 %
and +2.0/+2.9 % on ROCm 10.1 reproduce in direction and magnitude.  MTP-3 sky/hash 184.6 -> 192.5 / 184.4 -> 193.5
(+4.3 / +4.9 %); plain decode flat within load-to-load spread (139.6/139.6 vs 138.8/138.0 mean, T=1 is outside the
changed path).  Contributor's ROCm 10.1 arms remain theirs.

**Gates / records.**  `validate-set.sh` PASS (strict 21/21, tree `2e191d7f32c50f0ad812cac19b8fbf1d11ec0d93`, closure 7
within ratchet 32, syntax 63, rung 0 unexplained / 0 moved / 3 new defines, hub churn 0, credit 0 debt, check 14 OK);
whole-set `all` build rc 0; `check-shlib-symbols.sh` 16/16; `check-gen-docs.sh` OK; `check-credit.sh` PASS;
`check-offline-tests.sh` PASS; `gate-prefill-logits.sh` 0.000000 / 100.000 %; `gate-spec-purity.sh --no-probe
--no-four-axis` PASS (q8_0 `7faa30b876f7`, bf16 `9fde951db8b9`); `gate-spec-gdn-split.sh` PASS;
`gate-spec-hybrid-arbiter.sh` PASS 12/12; `gate-mtp-dev-rows.sh` PASS (`ef279d67a708`, 84/126);
`gate-moe-residency-repro.sh --quick` PASS (4/4 `86b796d314e3`, rows-host 4/4, evictions 9156, acceptance 0.68836);
`gate-spec-ckpt-device.sh` PASS (18/5, host/device same text/drafts); coherence 4B `7e6229b260f6` on 1 GPU and
3-GPU tensor; MTP four-axis Protocol A on Qwen3.6-35B-A3B UD-Q4_K_M 1 GPU (`-n 3000`, draft-mtp n3, pins)
`none == draft-mtp` all axes (R `9416 9fb18591ceb1`, P `5678 3a40aac83d3b`, C `12771 f8763d74aa88`, K `2173
b99f18798b64`; acceptance 0.80227 / 0.75637 / 0.88649 / 0.98148); `llama-batched-bench -npp 16 -ntg 32 -npl 1,4,8`
on Qwen3.8-27B Q8_0 3-GPU tensor rc 0 (TG 37.59 / 136.63 / 242.24 t/s); cross-arch carrier builds rc 0 on gfx1100
(`fingon`, coherence 9B `116 chars sha=0fcee4c7c9cb`) and gfx1151 (`halo`, coherence 4B `111 chars sha=7e6229b260f6`);
GPU journal clean since 09:05; `gate-optional-build.sh` SKIP.

### 261224.007 amendment (r624, contributor PR #626, register @briansp2020): ngram-mod drafts up to the 15-token rollback bound share the target's recurrent rollback window (`0014`)

**What it carries.**  Contributor PR #626 (`@briansp2020`, base r612, folded on the r623 tree; submission archived under `archive/work/pr-626-ngram-mod-rollback-r618/`).  `common_params_speculative::need_n_rs_seq()` is split into `n_rs_seq_model()` (the model drafter's depth) and, when `COMMON_SPECULATIVE_TYPE_NGRAM_MOD` is enabled, the ngram-mod share `clamp(ngram_mod.n_max, 0, 15)` (`LLAMA_SPEC_NGRAM_MOD_RS_SHARE=0` kill switch restores the model-drafter-only depth; default ON), returned as the larger with or without a model drafter in the chain.  `common_init_result` caps the share before context creation at `min(n_ubatch_eff - 2, moe_band - 1)` (the `split_equal` `n_rs_seq + 1` tail rule; `n_batch`/`n_ctx`/`n_ubatch` mirror `llama_context`) and drops it back to `n_rs_seq_model()` when `min(ngram_mod.n_min, ngram_mod.n_max)` exceeds the cap (dense or slab-declined config with default `n_min` 48 keeps the old depth; band-clamped MoE configs and user-narrowed `n_max <= 15` grant it).  The model drafter's own `n_max` is never lowered and draft contexts keep `n_rs_seq = 0`.  A `-lv 4` line names the raise (`common_init_result: ngram-mod rollback window n_rs_seq A -> B (MoE verify band N, ubatch U; ...)`); the `LLAMA_NGRAM_V2_REPLAY` log now reports `n_rs_seq_model()` as the model-drafter depth.

**Placement.**  No block added, renumbered or retired.  `0014` only: `common/common.h` (`n_rs_seq_model()`/`need_n_rs_seq()`), `common/common.cpp` (the `common_init_result` cap + log, the `LLAMA_NGRAM_V2_REPLAY` log), `tests/test-spec-type-exclusion.cpp` (predicate assertions, offline).  Block 0014's commit message records r624/PR #626; `DIAGNOSTIC.md` §3 / `ENVIRONMENT.md` §3 document the kill switch and cost; credit in `CONTRIBUTORS.md` (`register`).  Closure 7 within ratchet 32 (unchanged rows; pre-existing), block syntax 63, rung reconciliation 0 unexplained / 0 moved / 1 new env (`LLAMA_SPEC_NGRAM_MOD_RS_SHARE`), hub-header churn 1 code header `common/common.h` (86 objects, real code change), credit 0 debt, check 14 OK.

**Adaptations found at review.**  (1) Extended the share to `--spec-type ngram-mod` with no model drafter (the submission put it inside the `needs_rs_seq` branch and used raw default `draft.n_max` as the drop-back baseline, which would have set `n_rs_seq = 3` on an ngram-mod-only config when the share was dropped); (2) added the `LLAMA_SPEC_NGRAM_MOD_RS_SHARE=0` kill switch per the default-on policy; (3) mirrored `llama_context`'s `n_batch`/`n_ctx`/`n_ubatch` clamp in the cap; (4) added the predicate assertions to block 0014's existing offline test and the `-lv 4` window line; (5) fixed the `LLAMA_NGRAM_V2_REPLAY` log's model-drafter depth.  No new gate script (existing spec gates + the offline test are the oracle).

**Evidence (Linux gfx1201 / ROCm 10.2, tree `95bc61362b25be8df27f7e9de50dc9046c5c452d`, derived tip `aedaa5fce`; full record `benchmarks/2026-12-24-pr626-ngram-mod-rollback.md`).**  `validate-set.sh` PASS (strict 21/21, tree match, closure 7 within ratchet 32, syntax 63, rung 0 unexplained / 0 moved / 1 new env, hub churn 1 code header, credit 0 debt, check 14 OK); whole-set `all` build rc 0; `test-spec-type-exclusion` PASS; `check-shlib-symbols.sh` 16/16; `check-gen-docs.sh` OK; `check-offline-tests.sh` PASS; canonical `gate-prefill-logits.sh` 0.000000 / 100.000 %; `gate-spec-gdn-split.sh` PASS; `gate-spec-purity.sh --no-probe --no-four-axis` PASS; `gate-spec-hybrid-arbiter.sh` PASS; `gate-mtp-dev-rows.sh` PASS; `gate-moe-residency-repro.sh --quick` PASS; coherence 4B `7e6229b260f6` (1 GPU + 3-GPU tensor); MTP four-axis Protocol A `none == draft-mtp` on all axes; `llama-batched-bench -npl 1,4,8` rc 0; cross-arch carrier builds/coherence gfx1100 (`fingon`) and gfx1151 (`halo`); GPU journal clean.  Measured on Flash-Next GSQ-RCO-IQ3_S 2x R9700 `-sm tensor --n-cpu-moe 48 --host-experts pool -np 4` MTP n3 + ngram-mod: recall 141.92 (kill switch) -> 168.47 t/s (+18.7 %), one text `7937fa9e814c`; aggregate kill -> default +3.8 % (85.11 -> 89.42 t/s); ngram-mod alone recall 214.51 -> 236.02 t/s (+10.0 %), one text, checkpoint restore 1 -> 0; code-python near-tie moves (`0093495042a3` -> `de7d0f0c4385`, `GREEDY-PURITY.md` §129), other 4 prompts identical; `RS_SHARE=0` restores stock depth 3 and stock text; state 491.62 -> 615.62 MiB at 4 slots (depth 3 -> 15).  Submitter's IQ4_XS model was removed before reproduction; their 83.5 -> 97.3 t/s 5-prompt win remains theirs.

### 261224.005 amendment (r623, contributor PR #624, register @zhq445078388): script-balanced multilingual `--spec-draft-mtp-vocab` subset (`0012` + `0013` + `0017` + `0019`)

**What it carries.**  Contributor PR #624 (`@zhq445078388`, base r617, folded on the r622 tree; submission archived under
`archive/work/pr-624-mtp-balanced-multilingual-draft-vocab-r617/`).  New pure planner `src/llama-mtp-vocab-plan.h`:
on an untrimmed head the `--spec-draft-mtp-vocab N` subset is chosen by script bucket instead of a plain `id < N`
prefix — CONTROL|USER_DEFINED tokens first (takes precedence over UNUSED), then byte/single-byte tokens, ordinary
UNUSED skipped, then the remaining budget water-filled 50 % ASCII/Latin / 45 % CJK / 5 % other in ascending token-id
order with slack redistribution; at most `N` sorted unique ids; a vocabulary with no CJK tokens or
`LLAMA_MTP_VOCAB_BALANCED=0` degrades to the exact legacy `{id < n_keep} U special` set.  `LLAMA_MTP_VOCAB_BALANCED`
defaults to 1 when `N > 0` (kill switch `=0` restores the legacy prefix); the `d2t`-trimmed arm is unchanged and never
balanced.  The subset cache is keyed by `(n_keep, balanced, buft)`, the d2t arm reads only its `n_keep` mapped
entries, and scattered row copies above 8 runs gather through one `ggml_backend_tensor_get_n` call.

**Placement.**  No block added, renumbered or retired.  `0012`: `src/llama-mtp-vocab-plan.h` and the
`src/llama-model.cpp` hunks (`mtp_draft_vocab_get`: plan wiring, cache key, batched gather, d2t read, census mode
text); `0013`: `tests/test-mtp-draft-vocab.cpp` (balanced + legacy arms) and NEW model-free
`tests/test-mtp-vocab-plan.cpp` + its ctest registration in `tests/CMakeLists.txt`; `0017`: `common/arg.cpp` help text;
`0019`: regenerated `tools/cli/README.md` + `tools/server/README.md`.  Block commit messages record r623/PR #624;
`DIAGNOSTIC.md` §3 and `ENVIRONMENT.md` §3 document the kill switch and the balanced/legacy tradeoff; credit in
`CONTRIBUTORS.md` (`register`).  Closure 7 within ratchet 32 (unchanged symbol edges; `free_fn` pre-existing), block
syntax 63, rung reconciliation 0 unexplained / 0 moved / 1 new env (`LLAMA_MTP_VOCAB_BALANCED`), hub-header churn 0,
credit 0 debt, check 14 OK.

**Adaptations found at review.**  (1) Dropped the submission's two comment-only edits to hub headers `include/llama.h`
and `common/common.h`: `check-hub-header-churn.py` (validate-set check 13) fails a cosmetic hub-header change; the
current behaviour is documented in the repo docs and the planner header instead.  (2) Added the offline
`tests/test-mtp-vocab-plan.cpp` (the PR had a standalone MSVC planner test that was not shipped) so the legacy
oracle, 50/45/5 water-fill, cap, special/unused precedence, no-CJK degradation and UTF-8 classifier are graded in
ctest; `test-mtp-draft-vocab` still grades the model-level membership/switch arms in both modes.

**Evidence (Linux gfx1201 / ROCm 10.2, tree `099216eaa4720b28f0ccb8eb922aa979c7df0688`, derived tip `197522eae`; full
record `benchmarks/2026-12-24-pr624-mtp-balanced-vocab.md`).**  `validate-set.sh` PASS (strict 21/21, tree match,
closure 7 within ratchet 32, syntax 63, rung 0 unexplained / 0 moved / 1 new env, hub churn 0, credit 0 debt, check 14
OK); whole-set `all` build rc 0; `test-mtp-vocab-plan` PASS; `test-mtp-draft-vocab` PASS (58 OK rows, both modes);
`check-shlib-symbols.sh` 16/16; `check-gen-docs.sh` OK; `check-offline-tests.sh` PASS (4 environment-exempt);
canonical `gate-prefill-logits.sh` **0.000000 / 100.000 %**; `gate-spec-purity.sh --no-probe --no-four-axis` PASS
(q8_0 `7faa30b876f7`, bf16 `9fde951db8b9`); `gate-mtp-dev-rows.sh` PASS (`ef279d67a708`, acceptance 84/126);
`gate-moe-residency-repro.sh --quick` PASS (claim 4/4 `86b796d314e3`, rows-host 4/4, evictions 9148, acceptance
0.68836); MTP four-axis Protocol A on Qwen3.6-35B-A3B UD-Q4_K_M 1 GPU (`-n 3000`, `draft-mtp n3`) `none == draft-mtp`
all axes (R `9416 9fb18591ceb1`, P `5678 3a40aac83d3b`, C `12771 f8763d74aa88`, K `2173 b99f18798b64`);
`llama-batched-bench -npp 16 -ntg 32 -npl 1,4,8` on 3-GPU 27B Q8_0 rc 0 (TG 31.93 / 137.61 / 235.54 t/s);
coherence 4B `111 chars sha=7e6229b260f6` (1 GPU + 3-GPU tensor); cross-arch carrier build + `test-mtp-vocab-plan`
PASS on gfx1100 (`fingon`, 9B `116 chars sha=0fcee4c7c9cb`) and gfx1151 (`halo`, 4B `111 chars sha=7e6229b260f6`);
GPU journal clean; `gate-optional-build.sh` SKIP.  On the Qwen3.8 tokenizer at `N = 98,304` the balanced arm fixes the
Chinese fallback (0/52 OOV vs 18/52 legacy; 59.2 vs 54.8/54.6 t/s, +8.4 % vs full) with identical greedy text, at a
measured English/code cost (5.1 % OOV vs 0.0 % legacy; 0.494 vs 0.531 acceptance; at `N = 65,536` the prose last-64
trips the fallback where legacy does not — the `LLAMA_MTP_VOCAB_BALANCED=0` arm is the legacy prefix).

### 261224.002 amendment (r622, contributor PR #623, register @zhq445078388): decode graph-cache retention, M4-D device h ping-pong and exact greedy device argmax (`0001` + `0013` + `0016`)

**What it carries.**  Contributor PR #623 (`@zhq445078388`, base r617, folded on the r621 tree; submission archived under
`archive/work/pr-623-mtp-graph-retention-device-h-greedy-argmax-r617/`).  (1) **Decode graph-cache retention**
(`graph-cache-lru.h`, `graph.cuh`, `ggml-cuda.cu`): replay compares the node header without the
`ggml_backend_buffer*` handle while still comparing each node's buffer type/usage/nullness (`prop_bufs`), the
structural graph key mixes every node/source geometry and data pointer (`GGML_CUDA_GRAPH_KEY_SHAPE`), the graph map
is capped at 256 entries with least-recently-used eviction (`GGML_CUDA_GRAPH_MAX_ENTRIES`), a plain `cudaFree` bumps
the graph memory generation, and the multi-token width test runs before the key walk.  Kill switches
`GGML_CUDA_GRAPH_IGNORE_BUFFER=0`, `GGML_CUDA_GRAPH_KEY_SHAPE=0` and `GGML_CUDA_GRAPH_MAX_ENTRIES`.  (2) **M4-D
device-resident 2-slot `h_nextn` ping-pong**: the MTP draft context keeps `[n_embd_nextn, 2*n_seq_max]` F32 in the
draft output device's buffer (MIRRORED per simple device under `-sm tensor`) and chains step i's `SET_ROWS` write to
slot `i & 1` with step i+1's read of that row; `mtp_draft_dev_h_devices_compatible()` accepts equal Meta wrappers,
and `LLAMA_MTP_DRAFT_DEV_H=0` restores the host round-trip.  (3) **MTP-CHAIN Phase 1 exact greedy device argmax**:
`mtp-greedy.cu`/`.cuh` scans the draft logits once and writes the exact lowest-id argmax plus NaN/+Inf poison to
mapped pinned host memory (one lane per simple device on `-sm tensor`, host merge with the same tie-break), with
`LLAMA_MTP_DEV_GREEDY=0` restoring the top-k(10) backend sample path; views, non-contiguous/multi-row logits and
poisoned maxima fall back to host raw-logits greedy, and `p_min > 0`, `temp > 0`, probabilistic drafting
(`result_q`), shared-memory/chained-head MTP and suppress tokens keep the existing sampler.  New pure helper header
`src/llama-mtp-helpers.h` and offline `tests/test-mtp-helpers.cpp` (also covers the LRU policy).

**Placement.**  No block added, renumbered or retired.  `0001`: `graph-cache-lru.h` and `graph.cuh`; `0013`:
`common/speculative.cpp`, `mtp-greedy.{cu,cuh}`, `llama-mtp-helpers.h`, the MTP `llama-context.{cpp,h}` /
`llama-graph.{cpp,h}` / `llama-ext.h` hunks, `tests/CMakeLists.txt` and `tests/test-mtp-helpers.cpp`; `0016`:
`ggml-cuda.cu` (graph retention hunks and the greedy kernel's include/proc-address exposure).  Block commit messages
record r622/PR #623; `DIAGNOSTIC.md` §3/§7.4 and `ENVIRONMENT.md` §3/§7.4 carry the rows.  Closure 6 within ratchet
32 (pre-existing 4 + the new `free_fn` field-name collision against block 0016), block syntax 63, rung reconciliation
0 unexplained / 0 moved / 6 new envs, hub churn 1 code header (`src/llama-graph.h` 115 tokens, 39 objects), credit
0 debt, check 14 OK.

**Adaptations found at review.**  The M4-D allocation log line was renamed from `M4-D draft ping-pong h_nextn buffer
size` to `M4-D draft ping-pong buffer size` because the substring `h_nextn buffer size` made
`scripts/gate-mtp-dev-rows.sh`'s host arm read the draft ping-pong buffer as the target's `h_nextn` buffer (gate FAIL
with `buffer allocated` on the host arm; fixed and re-verified).  The single-device fast-greedy path gained explicit
`view_src`/contiguous/single-row guards to match the documented fallback, and the eligibility predicate uses
`temp <= 0.0f` so a NaN temperature cannot take the fast path.  No behavioural change to the accepted mechanism.

**Evidence (Linux gfx1201 / ROCm 10.2, tree `6cd9b357f7e30415dd4e595b8da8dc8bc50caa4a`, derived tip `527d029b7`;
full record `benchmarks/2026-12-24-pr623-mtp-graph-retention.md`).**  `validate-set.sh` PASS (strict 21/21, tree
match, closure 6 within ratchet 32, syntax 63, rung 0 unexplained / 0 moved / 6 new envs, hub churn 1 code header,
credit 0 debt, check 14 OK); whole-set `all` build rc 0; `test-mtp-helpers` PASS; `check-shlib-symbols.sh` 16/16;
`check-gen-docs.sh` OK; `check-offline-tests.sh` PASS (4 environment-exempt); canonical `gate-prefill-logits.sh`
**0.000000 / 100.000 %**; `gate-meta-slot.sh` PASS (`568 chars sha=50ef4385ff0b`, non-vacuity `547 chars
sha=a3165603391a`); `gate-mtp-dev-rows.sh` PASS (`ef279d67a708`, acceptance 84/126 both, buffer yes/no);
`gate-graph-replay-width.sh` PASS (reach/kill switch/default untouched/pre-fill, faults clean); `gate-spec-purity.sh
--no-probe --no-four-axis` PASS (q8_0 `7faa30b876f7`, bf16 `9fde951db8b9`); `gate-moe-residency-repro.sh --quick`
PASS (claim 4/4 `86b796d314e3`, rows-host 4/4, evictions 9158, acceptance 0.68836); MTP four-axis Protocol A on
Qwen3.6-35B-A3B UD-Q4_K_M 1 GPU (`-n 3000`, `draft-mtp n3`) `none == draft-mtp` all axes (R `9fb18591ceb1`, P
`3a40aac83d3b`, C `f8763d74aa88`, K `b99f18798b64`); `llama-batched-bench -npp 16 -ntg 32 -npl 1,4,8` rc 0 (TG
32.53 / 136.75 / 236.15 t/s); coherence Qwen3.5-4B Q8_0 n24 `111 chars sha=7e6229b260f6` on 1 GPU and 3-GPU
`-sm tensor`; cross-arch carrier builds tree match and `test-mtp-helpers` PASS on gfx1100 (`fingon`, 9B coherence
`116 chars sha=0fcee4c7c9cb`) and gfx1151 (`halo`, 4B coherence `111 chars sha=7e6229b260f6`); GPU journal clean;
`gate-optional-build.sh` SKIP.  Text parity: default vs `LLAMA_MTP_DRAFT_DEV_H=0 LLAMA_MTP_DEV_GREEDY=0` is identical
on Qwen3.5-4B (1/2/3 devices, `220 chars sha=6ff72e08d38b`), Qwen3.8-27B UD-Q4_K_XL (2-GPU layer `530 chars
sha=28197357bdb6`, 3-GPU tensor `534 chars sha=7b54a1ae72b3`) and Flash-Next GSQ-RCO-IQ3_S + shared Q4_K_M MTP
(3-GPU tensor `89 chars sha=b564304f8c3d`, acceptance 4/7 both); `--spec-draft-mtp-vocab 4096` keeps the path active
with identical acceptance 23/24; `p_min 0.5` disables it with identical acceptance 23/24.  The submission's Windows
11 / 2x R9700 throughput arms (draft median -11.86 %, `dur_g/call` -4.49 % on -sm tensor) remain theirs; local
Linux llama-cli single-run A/B on 27B was flat within noise (2-GPU layer 53.8 vs 53.4 t/s, 3-GPU tensor 90.7 vs
91.4 t/s) and no Windows-only WDDM poll behaviour is claimed as measured here.

### 261224.001 amendment (r621): RDNA3.5 dense exact k-quant Q4_K/Q5_K/Q6_K INT8-WMMA, routed MXFP4 exact, and fused FFN activation/Q8_1 cache (`0006` + `0007` + `0012` + `0016`)

**What it carries.**  Internal RDNA3.5 (`gfx1151`, `GGML_CUDA_CC_IS_RDNA3_5`) optimization pass; no external
contribution, no new block, no renumbering.  (1) **Dense exact per-32 INT8-WMMA k-quant GEMM** on RDNA3.5:
`mmb_kquant_i8_supported_mm` / `mmb_kquant_i8_enabled` / `mmb_kquant_i8_min_t`
(`GGML_CUDA_MMB_KQUANT_I8` default ON, `GGML_CUDA_MMB_KQUANT_I8_MIN_T` default 128), `mmb_kquant_quant_act_kernel`
(DS4 for Q4_K/Q5_K, D4 for Q6_K), `mmb_kquant_exact_gemm_kernel<QT>` and
`mmb_dense_kquant_i8_launch[_t]`, wired into `ggml_cuda_mul_mat_mmb` / `ggml_cuda_mmb_supported_mm`; Q4_K/Q5_K
read native k-quant blocks and use the gfx11 16-byte WMMA fragment.  **Q6_K is admitted only for `T <= 256`**:
above 256 rows `ggml_cuda_should_use_mmq()` sends RDNA3_5 Q6_K to the higher-precision dequant + rocBLAS family,
and the per-32 INT8 arithmetic there is a lossy family switch (measured mean KLD `0.003378` / same-top-p
`96.814 %` on Q4_K_M at `-ub 2048`, below the 98 % default-on floor), so stock rocBLAS keeps the large-T Q6_K
path and the default stays exact.  (2) **Routed MXFP4 exact INT8-WMMA**: `mmb_routed_exact_gemm_kernel` WTYPE 2
(doubled-E2M1 LUT, per-32 E8M0 weight scales), `mmb_routed_exact_census_t` MXFP4 counters, and the RDNA3.5-only
MXFP4 eligibility edits in `mmb_routed_weight_ok` / `ggml_cuda_mmb_supported_mmid` and the
`mmb_routed_exact_gemm_launch` MXFP4 branch (existing `GGML_CUDA_MMB_ROUTED` switch; IQ4_NL/IQ4_XS unchanged on
RDNA3).  (3) **Fused FFN activation**: `ffn_act_f32_kernel` / `ggml_cuda_ffn_act_f32` in `unary.cu`/`unary.cuh`
(`GGML_CUDA_FFN_ACT_F32` default ON), `mmb_ffn_act_q8_1_kernel<DS4>` / `mmb_ffn_act_q8_1_impl` /
`ggml_cuda_mmb_ffn_act_q8_1` in `mmb.cu`/`mmb.cuh` (`GGML_CUDA_MMB_FFN_ACT_Q8_1` default ON) which computes
`SCALE -> TANH -> SCALE -> RELU -> SQR`, writes the downstream matmul's per-32 `Q8_1` cache and elides the F32
output when that matmul is its sole data consumer, and the RDNA3.5-scoped `ggml_cuda_ffn_act_f32_try_fuse` matcher
plus dispatcher hook in `ggml-cuda-try-fuse.cu`.  All new code is gated to RDNA3.5 at runtime; RDNA3_0/RDNA4 are
out of scope (`TODO` #496).

**Placement.**  `0006`: `mmb.cu` dense k-quant/routed MXFP4/FFN q8_1 kernels+predicates, `mmb.cuh` declaration,
`unary.cu` `ffn_act_f32_kernel`/`ggml_cuda_ffn_act_f32`; `0007`: `unary.cuh` declaration; `0012`: the
`mmb.cu` `mmb_routed_weight_ok`/`supported_mmid` MXFP4 eligibility and `mmb_routed_exact_gemm_launch` branch;
`0016`: `ggml-cuda-try-fuse.cu` matcher + dispatcher hook (the file's last official toucher).  Block commit
messages record r621 and the Q6_K cutoff finding; no block added, renumbered or retired.  Closure 4 within
ratchet 32 (unchanged), block syntax 63, rung reconciliation 0 unexplained / 4 new env vars, hub churn 0, credit
0 debt.

**Evidence (Linux gfx1151 / ROCm 10.2, tree `8746dfea1a345ae7570a31962d75c3b7a3eabad2`, derived tip `e2a313ac7`;
full record `benchmarks/2026-12-24-r621-gfx1151-nemochonk.md`).**  Same-build `llama-bench` A/B (`-b 2048 -ub 2048
-p 512,2048 -n 128 -r 2`, pins `ROCBLAS_USE_HIPBLASLT=0 MOE_EXPERT_HEATMAP=load`): original MXFP4
pp512/pp2048 940.88 -> **1046.78** (+11.3 %) / 1044.65 -> **1203.04** (+15.2 %), tg128 31.66 -> 31.79; Q4_K_M
pp512/pp2048 894.83 -> **957.65** (+7.0 %) / 1016.97 -> **1113.85** (+9.5 %), tg128 41.35 -> 41.61.  Greedy
default == all kill-switches off on original MXFP4 `847 chars sha=1d65b29149ae`, Q4_K_M `844 chars
sha=9ee6d8649b13`, Q5_K_M `798 chars sha=b6b73e1f2ff6`, Q6_K `851 chars sha=7edaed14a553`.  Prefill-logit:
canonical `Qwen3.8-27B-Q8_0` PASS `0.000654 / 98.833 %` (pre-existing base); original MXFP4 vs
`GGML_CUDA_MMB_ROUTED=0` **-0.000000 / 100.000 %** (base PPL 6.4123), vs
`GGML_CUDA_MMB_FFN_ACT_Q8_1=0 GGML_CUDA_FFN_ACT_F32=0` **-0.000000 / 100.000 %**; Q4_K_M vs
`GGML_CUDA_MMB_KQUANT_I8=0` and vs the FFN pair off **-0.000012 / 100.000 %** each (base PPL 6.4721; this is the
NemoChonk MoE gate's logit-file floor — identical arms read the same); `Qwen3.5-9B-Q6_K` at `-ub 256` vs
`GGML_CUDA_MMB_KQUANT_I8=0` **0.000000 / 100.000 %** (base PPL 8.4679).  The same 9B Q6_K point at `-ub 2048`
reads `0.001046 / 98.382 %` and Q4_K_M `-ub 2048` reads `0.003378 / 96.814 %` when Q6_K is NOT capped — the
family-switch finding that set the `T <= 256` admission.  Validation: `validate-set.sh` PASS (strict 21/21, tree
match, closure 4 within ratchet 32, syntax 63, rung 0 unexplained / 4 new, hub churn 0, credit 0 debt, check 14
OK); whole-set `all` build rc 0; `check-shlib-symbols.sh` 16/16; `check-gen-docs.sh` OK; `check-offline-tests.sh`
PASS (4 environment-exempt); `check-windows-portability.sh` / `check-windows-paths.sh` / system-headers /
macro-brace / tree-hygiene clean; `test-backend-ops -o MUL_MAT` **3268/3268**, `-o MUL_MAT_ID` **1793/1793**;
`check-numeric-policy.py` OK (23 rows); GPU journal clean.  `gate-nemochonk-tensor-split.sh` (gate 74) is
RDNA4/multi-RDNA4-only and not runnable on this single gfx1151 box; RDNA3_0/RDNA4 validation is `TODO` #496.
Release `v20-6a72ead81-r621` prepared; record `WORKLOG.md` 261224.001; `INVARIANTS.md` r621.

### 261223.032 amendment (r620, contributor PR #625, register @briansp2020): unified-KV solo compaction's already-compact fast path and restore-side derived-pool invalidation (`0012`)

**What it carries.**  Contributor PR #625 (`@briansp2020`, base r618, folded on the r619 tree; submission archived under `archive/work/pr-625-kv-park-compact-r618/`).  `llama_kv_cells::seq_is_compact(seq_id, n)` checks in one pass over the cell arrays that cells `[0, n)` hold that sequence alone in strictly increasing position order (the layout `seq_compact()` produces); `llama_kv_cache::can_compact()` / `seq_compact()` return early on that layout and the hybrid indexer's `attn_idx_in_step()` compares the two caches' positions directly when both are compact (any other layout takes the existing `std::set` walks).  When both the attention and indexer caches are already compact the hybrid `seq_compact()` returns before `mem_idx_stale_set(-1, 0)` / `pool_invalidate_all()`: nothing moved, so the pool layout and derived indexer rows stay valid (the old code regrouped the pool and refilled each derived layer from row 0 once per request).  Because that launch-time drop also masked a restore, `llama_memory_hybrid_idx::state_read()` now calls `pool_invalidate_all()` itself whenever it rewrites cells.  No new env var, option or block; no arithmetic change.

**Placement.**  Folded into block `0012` only (`src/llama-kv-cache.h`, `src/llama-kv-cells.h`, `src/llama-kv-park.cpp`, `src/llama-memory-hybrid-idx.cpp`); the block `0012` commit message records r620/PR #625 and the contributor credit is in `CONTRIBUTORS.md` (`register`).  No block added, renumbered or retired.

**Evidence (Linux gfx1201 / ROCm 10.2, tree `bc115013eee541a90366949402e493a446d939e4`, derived tip `00a6b6401`; full record `benchmarks/2026-12-23-pr625-kv-park-compact-check.md`).**  Local gap A/B (old r619 tree vs the new tree; Qwen4-35B-A3B UD-Q4_K_XL, 2x R9700 `-sm tensor`, q8_0 KV, 125,928-token cached prefix + three 2,394-token extensions): `gap = TTFT - prompt_ms` mean **32.7 ms -> 21.4 ms** (runs 32.5/31.5/34.2 -> 21.5/21.1/21.7 ms; -11.3 ms / -34.6 %), prompt-eval time flat (562.3 -> 565.1 ms mean).  The submission's Flash-Next UD-IQ4_XS 2x R9700 gap 65/69 -> 24/23 ms at 128K and 119/118 -> 36/38 ms at 245K is theirs; the mechanism/direction reproduce here on a different model/shape.  Correctness: `gate-park-idle-slots.sh` PASS (post-concurrency compaction traced, all requests byte-identical); `gate-ckpt-reuse.sh` PASS (3/3 kept, A1-A4 identical); `gate-state-pipe.sh` PASS (7 arms, 5/5 cycles identical, banded 28 bands); canonical `gate-prefill-logits.sh` **0.000000 / 100.000 %**; `gate-qsa-multiseq-purity.sh` **21/21**; `test-backend-ops -o INDEXER_FILL` **22/22**; `gate-host-pool.sh` **60/60**; `gate-stage-keepup.sh` PASS A-G (`set=468 served=468 declined=0`); `gate-sched-prefetch.sh` PASS; `gate-two-lane-prefill.sh` PASS 15/15; `gate-moe-promise.sh` PASS (`595 chars sha=c16ca3874bc2`); `gate-moe-residency-repro.sh --quick` PASS (claim 4/4 `86b796d314e3`, rows-host 4/4); `gate-spec-purity.sh --no-probe --no-four-axis` PASS (`7faa30b876f7` / `9fde951db8b9`); `gate-meta-slot.sh` PASS (`568 chars sha=50ef4385ff0b`); `gate-gather-mask.sh` 10/10; `gate-fusion-alias-copy.sh` PASS; `gate-host-expert-text.sh --quick` PASS (`337 chars sha=bed4f0c88454`); `test-backend-ops -o MUL_MAT_ID` **1793/1793**; whole-set `all` build rc 0; `validate-set.sh` PASS (strict 21/21, tree match, closure 4 within ratchet 32, rung 0 unexplained / 0 moved, hub churn 0, credit 0 debt, check 14 OK); `check-offline-tests.sh` PASS; `check-shlib-symbols.sh` 16/16; `check-gen-docs.sh` OK; `check-windows-portability.sh` / `check-windows-paths.sh` clean; `gate-optional-build.sh` SKIP; `build-containers.sh --check-module` covers all 11 image arches; coherence Qwen3.5-4B Q8_0 n24 `111 chars sha=7e6229b260f6` on 1 GPU and 3-GPU tensor; cross-arch carrier builds rc 0 on gfx1100 (`fingon`, 9B `116 chars sha=0fcee4c7c9cb`) and gfx1151 (`radiance`, 4B `111 chars sha=7e6229b260f6`); GPU journal clean.

### 261223.030 amendment (r619, contributor PR #622, register @zhq445078388): prefill MoE up+gate split merge to unlock the backend pair fusion (`0012`)

**What it carries.**  Contributor PR #622 (`@zhq445078388`, base r617, folded on the r618 tree; submission archived under `archive/work/pr-622-prefill-moe-up-gate-merge-r617/`).  New pure-C++ `ggml-sched-moe-merge-plan.h` decision table; `ggml_backend_sched_split_graph` merges a same-layer prefill `MUL_MAT_ID` up+gate pair that shares both activation input (`src1`) and routing ids (`src2`) with the split's first routed host-weight op, so the existing `ggml_cuda_mul_mat_q_pair_try_fuse` (`pair=`) fires under `-cmoe` on identity and staged/overflow tables.  `down` (different `src1`), a re-staged weight (PR #186), routing ids computed inside the split (issue #129) and a layer change still split.  The Meta `stage_input` form declines a ring slot already claimed by a pending entry in the same split (e.g. `GGML_SCHED_PIPELINE_BUFS=1`) and falls back to the copy path.  Default ON; `GGML_SCHED_PREFILL_MOE_MERGE=0` restores the exact legacy per-op prefill splitting (`DIAGNOSTIC.md` §2; exact row in `scripts/numeric-defaults.tsv`).

**Placement and adaptation.**  No block added, renumbered or retired: all changes fold into block `0012` (`ggml/src/ggml-sched-moe-merge-plan.h`, `ggml/src/ggml-backend.cpp`, `ggml/src/ggml-backend-meta.cpp`, `tests/test-sched-moe-merge-plan.cpp` + `tests/CMakeLists.txt`).  **One slab arming defect was exposed by the merge and fixed in the same block:** the merged prefill graph on the Qwen3.6-35B-A3B Q4_K_M 2-device `-sm tensor` shape fits the existing narrow compute buffer, so no wide `work_alloc` re-placed a wide view and the stage region stayed cleared by the idle `set_stage_region()` call; `h2d_stage_buffer` refused the slot and `gate-stage-keepup` section G failed (`set=0`).  `ggml_cuda_slab_stage_set()` now re-derives the requested stage region on the narrow -> wide transition when `stage_region == 0`, so `llama_context` sees `slab_stage_region() > 0` and drops the narrow buffer; section G passes with `set=468 served=468 declined=0`.  The block `0012` commit message records r619/PR #622 and the contributor credit is in `CONTRIBUTORS.md` (`register`).

**Evidence (Linux gfx1201 / ROCm 10.2, tree `2427045b597f715a356cdbf7bc5dad911cac6b92`, derived tip `56ec7dbf8`; full record `benchmarks/2026-12-23-pr622-prefill-moe-up-gate-merge.md`).**  Qwen4-35B-A3B UD-Q4_K_XL, `-cmoe -lme auto`, `-lv 4`: prefill reserve splits `120 -> 81` (-39, one per layer for the 40-layer model), `pair=39/0` in_place on the 1-GPU identity arm and `pair=0/39` staged at `MOE_EXPERT_CACHE_MIB=4096`; 2-device `-sm tensor` `pair=78/0` in_place and `pair=0/78` staged (also `GGML_SCHED_PIPELINE_BUFS=1` clean, `pair=0/78`); 2-device `-sm layer` staged `pair=0/39`; `GGML_SCHED_PREFILL_MOE_MERGE=0` restores `splits=120/42`, `pair=0/0`.  Greedy text identical across merge arms on every shape.  Prefill-logit A/B vs `GGML_SCHED_PREFILL_MOE_MERGE=0`: **0.000000 / 100.000 %** (base PPL 5.4640) on 1-GPU identity and `MOE_EXPERT_CACHE_MIB=4096` staged, and **0.000000 / 100.000 %** (base PPL 5.4290) on the 2-device `-sm tensor` point; non-vacuous (`pair=40/0` vs `0/0`, splits `82` vs `122`).  `llama-bench -p 1024 -n 64 -r 2` 1-GPU identity (Qwen4 Q4_K_XL `-ncmoe 40`) pp1024 ~4200 -> ~4325 t/s (+2-3 %), tg flat.  Canonical `gate-prefill-logits.sh` **0.000000 / 100.000 %**; `test-sched-moe-merge-plan` PASS; `gate-host-pool.sh` **60/60** (`ref`/`dio`/`nodisk`/`fail`/`late`/`pinlate`/`pin0`/`tsplit`/`tsplitnosink` all `156 chars sha=83d058e8af9c`); `gate-stage-keepup.sh` PASS A-G (`set=468 served=468 declined=0`); `gate-sched-prefetch.sh` PASS; `gate-two-lane-prefill.sh` PASS 15/15; `gate-moe-promise.sh`, `gate-moe-residency-repro.sh --quick`, `gate-spec-purity.sh --no-probe --no-four-axis`, `gate-meta-slot.sh`, `gate-gather-mask.sh` 10/10, `gate-fusion-alias-copy.sh`, `gate-host-expert-text.sh --quick`, `test-backend-ops -o MUL_MAT_ID` 1793/1793 PASS; coherence 4B `111 chars sha=7e6229b260f6` (1/3 GPU); cross-arch carrier builds rc 0 on gfx1100 (`fingon`, 9B `116 chars sha=0fcee4c7c9cb`) and gfx1151 (`radiance`, 4B `111 chars sha=7e6229b260f6`), both `test-sched-moe-merge-plan` PASS; GPU journal clean.

### 261223.028 amendment (r618, contributor PR #617, register @zhq445078388): parallel qd=12 decode-miss NVMe waves and layer-batched sub-mirror inline repair (block `0012`)

**What it carries.**  Contributor PR #617 (`@zhq445078388`, base r604 + #614, folded on the r617 tree).  `moe-expert-cache.cu` gains a parallel decode-miss wave engine over the existing `pf_read_pool`: when the eager decode path (`moe_cache_update_host`) or the sub-mirror inline-repair path has >= 2 unique disk-backed misses it prefetches up to `MOE_DECODE_MISS_QD` (default 12, clamped 1-16) with `g_mutex` released, filling drained L2 pool slots directly (`slot_state == 4`), reserved idle bounce-ring entries or portable `g_split_cold` slots while keeping at least one spare per ring.  Transport re-open/escalation is deferred while a wave is in flight (`g_decode_io_inflight` / `pool_transport_flush_pending_locked`), table identity and `g_tables_gen` are re-validated after every relock, cleanup is exception-safe (`decode_io_wave_guard_t` RAII with pre-reserved inflight keys), `moe_cache_forget_all()` waits out in-flight waves before teardown, and stream capture (`moe_stream_is_capturing`) or an active `MOE_HOST_POOL_FILL_FAULT` falls back to the serial stream-ordered path.  `devremap_submirror_repair_batch()` batches up to `MOE_DEVREMAP_MAX_JOBS` sibling tables of a layer through the same engine; the existing `MOE_EXPERT_CACHE_DEDUP` switch is reused unchanged.  New default-ON kill switch `MOE_DECODE_MISS_PARALLEL` (`=0` serial); tuning row `MOE_DECODE_MISS_QD` (default 12) (`DIAGNOSTIC.md` / `ENVIRONMENT.md` §1.2.1).  `-lv 4` teardown prints `parallel decode reads (qd=N): W waves, E experts, X MiB, Y ms (Z MiB/s)`.

**Placement and adaptation.**  No block added, renumbered or retired: all changes are lines in block `0012`'s `ggml/src/ggml-cuda/moe-expert-cache.cu` (the PR README named block `0008`, but line ownership since r615/r616 puts these layer changes in `0012`).  The one context conflict in `moe_cache_update_host` (r611's W3-2 `decode_tok_note_locked`) was resolved by keeping the post-wave `t_post` re-indexing and retaining `decode_tok_note_locked(t_post, n_tok)`; the two new repair success paths (`repaired_hit` and the parallel job-0 repair) also call `decode_tok_note_locked` for census consistency.  The submission's two patch files and README are archived under `archive/work/pr-617-moe-parallel-decode-miss-waves-and-submirror-batch-r604/`.

**Evidence (Linux gfx1201 / ROCm 10.2, tree `ec98f22db0c683f13a4085b0e85fb6941bcbd368`, derived tip `62ae90672`; full record `benchmarks/2026-12-23-pr617-moe-parallel-decode-miss-waves.md`).**  Flash-Next STEW675-IQ4_NL 2 devices `-sm tensor -ncmoe 48 --load-mode dio --lazy-mode on --lazy-size 512`, `MOE_HOST_LIMIT_FRAC=40`, pins `ROCBLAS_USE_HIPBLASLT=0 MOE_EXPERT_HEATMAP=load`.  Eager decode-miss arm (`GGML_MOE_DEVREMAP=0`, greedy n=64): r617 baseline 30.7 -> r618 default **36.7 t/s (+19.5 %)**, text `156 chars sha=83d058e8af9c` both; `-lv 4` census `parallel decode reads (qd=12): 177 waves, 851 experts, 714.5 MiB, 168.4 ms (4242.4 MiB/s)`.  Default devremap arm (n=128, two interleaved rounds): baseline 33.0/32.4 -> default 33.9/33.3, `MOE_DECODE_MISS_PARALLEL=0` 32.5/32.4 t/s, all text `156 chars sha=83d058e8af9c`; `-lv 4` census 180 waves / 928 experts / 779.7 MiB / 180.7 ms and sub-mirror batch repairs running; `llama-bench -p 16 -n 128 -r 2` flat (51.48 -> 51.43 t/s, within noise).  Canonical `gate-prefill-logits.sh` **0.000000 / 100.000 %**; host-expert `-sm tensor` exact-fallback point against `MOE_DECODE_MISS_PARALLEL=0` **0.000000 / 100.000 %** (base PPL 3.0101); `gate-host-pool.sh` **60/60**; `gate-moe-promise.sh` PASS; `gate-moe-residency-repro.sh --quick` PASS; `gate-spec-purity.sh --no-probe --no-four-axis` PASS; `gate-meta-slot.sh` PASS; `gate-gather-mask.sh` 10/10; `gate-fusion-alias-copy.sh` PASS; `gate-host-expert-text.sh --quick` PASS (`337 chars sha=bed4f0c88454`); `test-backend-ops -o MUL_MAT_ID` 1793/1793; coherence 4B 1/3-GPU `7e6229b260f6`; cross-arch builds/coherence gfx1100 (`fingon`, 9B `0fcee4c7c9cb`) and gfx1151 (`halo`, 4B `7e6229b260f6`); GPU journal clean.

### 261223.026 amendment (r617, GitHub issue #621, register @kapitalmouse): the P2P push all-reduce arrival flag is uncached device VRAM (`0002` + `0007`)

**What it carries.**  The opt-in 2-device P2P push all-reduce (`GGML_CUDA_AR_P2P=1` / `-of ar-p2p`) now allocates its `p2p_arrival` flag with `hipDeviceMallocUncached` instead of `hipDeviceMallocFinegrained`; the `p2p_wire` data buffer stays fine-grained.  On a partial-P2PDMA topology (Intel P2PDMA is P2P-write-only) the peer-written fine-grained arrival read stealth-failed as 0 and the receiver spun forever at the all-reduce barrier with the GPU at 100 %; uncached device VRAM keeps the peer write visible to the local poll.  The allocation remains inside the existing `ok` check, so the documented host-ring fallback still applies when peer access or either allocation fails; the default host-staged path, the arithmetic and the greedy text are unchanged.

**Placement.**  No block added, renumbered or retired.  The `p2p` kernel-parameter/struct comments and the init census string are block `0002`'s lines; the `hipExtMallocWithFlags` allocation and its explanatory comment are block `0007`'s lines (the layer line ownership puts that hunk there).

**Evidence (Linux gfx1201 / ROCm 10.2, tree `d29c824d681e15d79e8c58552b49c83586ee690f`, derived tip `4b4311b61`).**  The reporter's partial-P2PDMA topology is not available locally (full peer access on all R9700 pairs); the allocation-flag probe, before/after P2P text, canonical prefill-logit point, inline `check-offline-tests.sh`, cross-arch builds and full record are in `benchmarks/2026-12-23-issue-621-p2p-arrival-uncached.md`.  Credit row in `CONTRIBUTORS.md` (issue #621); the block `0002` commit message records r617.

### 261223.024 amendment (r616, paired contributor PRs #615 + #616, register @zhq445078388): overflow-only MoE host-pool sizing, parallel qd=8 startup identity fill, direct L2 prefill fill, two-tier coalesced span ring and cross-device span-ring peer reuse (block `0012`) 

**What it carries.**  Paired contributor PRs #615 and #616 (`@zhq445078388`, base r604, folded on the r615 tree).  PR #615 adds the pure-C++ `moe-host-pool-overflow-plan.h`; overflow-only L2 host-pool sizing (100%-VRAM-resident host tensors get 0 slots/0 pinned bytes; the derived/explicit budget water-fills overflowing tensors, with a late/stand-down cap), coalesced `qd=8` parallel startup identity placement (one read per unique host tensor, double-buffered async H2D through a temporary pinned staging ring freed before return, serial fallback), and direct L2 prefill fill (`stage_span_direct_pool_fill_locked()` when every overflowing host tensor is 100 % L2-covered) plus dead startup bounce-ring release fenced by a device sync.  PR #616 adds the pure-C++ `moe-span-ring-plan.h`; a split-aware two-tier coalesced span ring (`16 large + 64 compact = 80` entries in the same `<= 32 * full_alloc` pinned ceiling, compact reclassified from `raw_bytes`), and cross-device portable span-ring peer reuse for split tables (read-only full-expert cache tags, per-device reader events drained before reuse, last-resort LRU victims).  Four default-ON kill switches: `MOE_HOST_POOL_OVERFLOW_ONLY`, `MOE_STARTUP_FILL_PARALLEL`, `MOE_HOST_POOL_SPAN_TWO_TIER`, `MOE_HOST_POOL_SPAN_PEER_REUSE` (`DIAGNOSTIC.md` §1.2.1); `MOE_HOST_POOL_MIB`/`MOE_HOST_POOL_FRAC` rows in `ENVIRONMENT.md` §1.2.1 were updated for overflow-only sizing.

**Placement and adaptation.**  No block added, renumbered or retired: all changes fold into block `0012` (the two new plan headers, all `moe-expert-cache.{cu,h}` changes, and `tests/test-moe-cache-plan.cpp` extended with tests for both new plan headers).  Two submission claims were corrected: (1) the PR #615 planner capped an overflowing tensor at the minimal slot count covering the bare `n_experts - arena_slots` overflow; on a partial-pool `-sm tensor` host-expert arm that removed the L2 pool's complement/sink headroom (budget shrank 40,032 -> 11,499 slots / 33,881 -> 9,732 MiB; prefill 720.3 -> 632.7 t/s, -12 %, and 825.2 vs 632.7 t/s against its own overflow-off arm), so the integrated planner caps at `n_experts` (full mirror allowed) while keeping the full-VRAM skip and budget water-fill (r616 default 818.1 t/s, text unchanged); (2) PR #616's premise that `#613` shipped an `8L+96c` two-tier ring is false for the delivered tree (`#613`/`#614` shipped the legacy 32-entry uniform ring), and its absolute `ring_wait` A/B is not reproduced on the Linux r615 baseline, though the two-tier + peer-reuse pair is a measured +13.6 % / +9.5 % prefill gain there with every switch arm bit-identical.  The submission's five patch files and READMEs are archived under `archive/work/pr-615-moe-overflow-only-l2-sizing-and-parallel-startup-r604/` and `archive/work/pr-616-moe-two-tier-span-ring-and-peer-reuse-r604/`.

**Evidence (Linux gfx1201 / ROCm 10.2, tree `574505690d33f305fcf88b351b7f99a1676c91cc`, derived tip `20efca187`; full record `benchmarks/2026-12-23-pr615-pr616-moe-host-pool-overflow-startup-span-ring.md`).**  Full-VRAM arm (Qwen3.6-35B-A3B UD-Q4_K_M, 2 devices `-sm layer -cmoe -lme auto`): default `0 tensors, 0 slots, 0.0 MiB pinned, 120 full-VRAM skipped` vs `MOE_HOST_POOL_OVERFLOW_ONLY=0` `120 tensors, 30720 slots, 18662.0 MiB pinned`; parallel startup fill 120 tensors / 18,662.0 MiB at `qd=8` in 2.87 s (6.5 GiB/s, 63.9 MiB temp staging freed); greedy text `150 chars sha=4ac3a523160f` identical across arms and `MOE_STARTUP_FILL_PARALLEL=0`.  Flash-Next STEW675-IQ4_NL 2 devices `-sm tensor -ncmoe 48 --load-mode dio --lazy-mode on --lazy-size 512`, `MOE_HOST_LIMIT_FRAC=40`, prose 5246 tokens, `-ub 2048`: prefill 720.3 -> **818.1 t/s** (+13.6 %; `TWO_TIER=0` 770.0, `PEER_REUSE=0` 731.2, both off 726.2), greedy `25 chars sha=6145e62c557a` on every arm; `-lv 4` shows 80 entries (64c+16L) 450.5 MiB pinned, peer reuse 3677 hits / 6730 experts / 5685.8 MiB saved, direct L2 fill + dead bounce rings released.  MTP `-ub 6144` arm 658.4 -> **720.6 t/s** (+9.5 %), both `82 chars sha=2ef992dd5ec6`.  Canonical `gate-prefill-logits.sh` **0.000000 / 100.000 %**; host-expert `-sm tensor` all-8-switches-off exact-fallback **0.000000 / 100.000 %** (base PPL 3.0101); `gate-host-pool.sh` **60/60**; `gate-moe-promise.sh`, `gate-moe-residency-repro.sh --quick`, `gate-spec-purity.sh --no-probe --no-four-axis`, `gate-meta-slot.sh`, `gate-gather-mask.sh` 10/10, `gate-fusion-alias-copy.sh`, `gate-host-expert-text.sh --quick`, `test-backend-ops -o MUL_MAT_ID` 1793/1793, `test-moe-cache-plan` (extended with both new plan headers) PASS, coherence 4B 1/3-GPU `7e6229b260f6`; cross-arch builds/coherence gfx1100 (`fingon`) and gfx1151 (`halo`); GPU journal clean.

### 261223.022 amendment (r615, paired contributor PRs #613 + #614, register @zhq445078388): split-aware `-sm tensor` MoE prefill staging, zero-copy L1, cold-miss peer handoff and shared L2 eviction sink (`0012` + `0016`)

**What it carries.**  Paired contributor PRs #613 and #614 (`@zhq445078388`, base r604, folded on the r614 tree).  PR #613 adds the pure-C++ `moe-split-prefill-plan.h` geometry/chunking/overflow helpers; makes `stage_span_fill` / `stage_span_fill_parallel` / `moe_cache_stage_table` / `moe_cache_stage_used_table` / `moe_cache_gather_host` accept sliced `-sm tensor` tables (span reads `host_bytes` per expert, 2D copies chunked at 16,384 rows, axis-1 contiguous slices, optional full-expert L2 pool population), and has the Meta backend forward `moe_cache_prefill_stream` to every child device (all-or-nothing, child zero-copy-L1 invalidated on any decline) with async tensor-update L1 invalidation.  PR #614 adds the pure-C++ `moe-split-cold-plan.h` / `moe-split-sink-plan.h`; a bounded portable pinned cross-device handoff ring for split decode cold misses (`MOE_DEVREMAP_SPLIT_COLD_SHARE=1`, `MOE_DEVREMAP_SPLIT_COLD_SLOTS=32`, 128 MiB / `pool_ram_cap/8` cap); and the split-aware shared L2 eviction sink (`MOE_HOST_POOL_SINK_SPLIT=1`, `MOE_HOST_POOL_SINK_SPLIT_SPARE=-1`) that assembles full experts from per-device D2H slices once they tile 100 % of `host_bytes`, with `ggml_backend_i::moe_cache_split_scope` and a Meta full-split scope guard, device-global post-compute event state/rings and conservative drain/reap rules.  All four behaviours default ON with `=0` kill switches (`MOE_HOST_POOL_STAGE_SPAN_SPLIT`, `MOE_PREFILL_SPLIT_STREAM`, `MOE_DEVREMAP_SPLIT_COLD_SHARE`, `MOE_HOST_POOL_SINK_SPLIT`); the two tuning rows are `MOE_DEVREMAP_SPLIT_COLD_SLOTS` and `MOE_HOST_POOL_SINK_SPLIT_SPARE` (`ENVIRONMENT.md` §1.2.1, `DIAGNOSTIC.md` §1.2.1).

**Placement.**  No block added, renumbered or retired: folded by layer into block `0012` (all three new plan headers, all `moe-expert-cache.{cu,h}` changes, `ggml-backend-impl.h` + CPU/RPC/CUDA interface field/initializers, `ggml-cuda.cu` include/invalidation/`moe_cache_split_scope`, and `tests/test-moe-cache-plan.cpp` extended with tests for the three new plan headers) and block `0016` (all `ggml-backend-meta.cpp` changes and the `moe_cache_pass_end(..., stream)` guard call in `ggml-cuda.cu`).  The r614 tree's `moe_cache_identity_nosplit` field precedes `moe_cache_split_scope` in every positional initializer.  The submission's own four patch files are archived under `archive/work/pr-613-moe-tensor-split-prefill-staging-r604/` and `archive/work/pr-614-moe-tensor-split-cold-handoff-l2-sink-r604/`.

**Evidence (Linux gfx1201 / ROCm 10.2, tree `f1336c880cc9d439679d451f097cc0a50e419e3d`, derived tip `95418d22a`; full record `benchmarks/2026-12-23-pr613-pr614-moe-tensor-split-staging.md`).**  Flash-Next STEW675-IQ4_NL 2 devices `-sm tensor -ncmoe 48 --load-mode dio --lazy-mode on --lazy-size 512`, `MOE_HOST_LIMIT_FRAC=40`, `prompts/prose-rdna-boosts.txt` (5246 tokens), `-ub 2048`, pins `ROCBLAS_USE_HIPBLASLT=0 MOE_EXPERT_HEATMAP=load`: prefill **420.1 -> 727.8 t/s (+73.2 %)** vs the r614 baseline; all four switches off 412.8 t/s; `MOE_HOST_POOL_STAGE_SPAN_SPLIT=0` alone 568.5; `MOE_PREFILL_SPLIT_STREAM=0` alone 577.6; greedy text `25 chars sha=6145e62c557a` on every arm.  The submission's absolute patched figure (728.85 t/s) reproduces; its relative `35.6x` is a Windows/64 GiB baseline not reproducible on Linux r614 (and the claimed stock r604 MTP crash did not reproduce on r614 Linux: both arms exit 0 over a 4500-token run, identical `1867 chars sha=f3686563fcbc`).  Partial-pool decode A/B (`llama-bench -p 16 -n 128 -r 2 -b 2048 -ub 2048`) 50.64 -> 51.51 t/s, share-off 51.04, sink-off 51.15 (flat-to-small-positive within noise).  Split sinks active in the `-lv 4` census (`sink split: 144 tables active | partials: 6 started, 6 promoted`, `split cold share: fills=426 peer_hits=409 bypass=0 saved=214.5 MiB`, `coalesced split-table spans: 12968 reads, 19584 experts, 598 full experts populated`).  `test-moe-cache-plan` extended PASS; canonical `gate-prefill-logits.sh` **0.000000 / 100.000 %**; host-expert `-sm tensor` exact-fallback prefill-logit gate **0.000000 / 100.000 %** (base PPL 3.0101); `gate-host-pool.sh` **60/60**; `gate-moe-promise.sh` PASS (`seq` + `fault`); `gate-moe-residency-repro.sh --quick` PASS; `gate-spec-purity.sh --no-probe --no-four-axis` PASS; `gate-meta-slot.sh` PASS; `gate-gather-mask.sh` **10/10**; `gate-fusion-alias-copy.sh` PASS; `gate-host-expert-text.sh --quick` PASS; `test-backend-ops -o MUL_MAT_ID` 1793/1793; `check-shlib-symbols.sh` 16/16; `check-windows-portability.sh` clean; coherence 4B `111 chars sha=7e6229b260f6` on 1 GPU and 3-GPU tensor; cross-arch builds/coherence gfx1100 (`fingon`) and gfx1151 (`halo`); GPU journal clean.  The submission's Windows 11 / 2x R9700 arms remain theirs (+554/-132 and +2001/-115 lines across 5 and 9 files; their external plan-test harness 89/89).

### 261223.020 amendment (r614, contributor PR #619, register @Radu0120): RDNA3_0 `iq4_nl` KV dequant in-register loader + build-time scalar escape (`0000` + `0001`)

**What it carries.**  On `RDNA3_0` (gfx1100-1103) `ggml_cuda_fattn_dequantize_iq4_nl_chunk()` (`ggml/src/ggml-cuda/fattn-common.cuh`, block `0000`) reads the 8-value chunk with one 64-bit load and maps the 16-entry `kvalues_iq4nl` codebook in registers with three `v_perm_b32` (entries biased by +128) and an exact F16 `1024+u` conversion, replacing the per-value scalar codebook load; the product `d * k` is exact in FP32 and rounds once in F16, so every dequantized value equals the scalar path's.  All other architectures keep the scalar path.  A compile-time reproducibility escape `GGML_HIP_RDNA3_IQ4NL_SCALAR` (default OFF, fast path on) restores the scalar loader; the option is declared in `ggml/CMakeLists.txt` (`0000`) and wired in `ggml/src/ggml-hip/CMakeLists.txt` (`0001`), matching the two existing RDNA3_0 escapes.  No block added/renumbered/retired; no runtime env var or CLI option.

**Placement.**  `fattn-common.cuh` is touched only by block `0000`; the CMake option/diagnostic comment lines go to `0000`, the `add_compile_definitions` wiring to `0001`.  `scripts/gate-rdna3-text-escapes.sh` gains the third arm (`iq4nl`/`all`), the `FLASH_ATTN_EXT type_K=iq4_nl` op oracle and `--kv`/`--ctx` for the deep `iq4_nl` text A/B; `ENVIRONMENT.md` §14 / `DIAGNOSTIC.md` §14 / `MANIFESTS.md` gate 50 / `AGENTS.md` / `scripts/README.md` list the third escape.

**Evidence (Linux gfx1100 / ROCm 10.2, stock r612 vs patched r614; full record `benchmarks/2026-12-23-pr619-fa-rdna3-iq4nl-loader.md`).**  `test-backend-ops -o FLASH_ATTN_EXT` **7967/7967** (5-pair carrier build; filtered `type_K=iq4_nl` PASS native and `GGML_CUDA_FA_KV_NATIVE=0`); Glimmer Q4_K_XL prefill-logit gate (`--kv iq4_nl --ctx 512 --chunks 4`, `GGML_CUDA_FA_STAGE_MAX_MB=1` pin) **0.000000 / 100.000 %** (base PPL 6.3077); width purity PASS (flat + boundary, maxdiff 0) on Glimmer and Qwen3.8-27B at P=16384 for both builds; interleaved `llama-bench` Glimmer tg128 @ d32768 42.74 -> 43.40 t/s (+1.5 %), Qwen3.8-27B Q5_0 34.83 -> 36.54 (+4.9 %), pp32768 staging-off Glimmer 1011.4 -> 1045.5 (+3.4 %), Qwen 1020.5 -> 1060.5 (+3.9 %), Glimmer pp131072 staging-off 746.4 -> 813.4 (+9.0 %).  Greedy text moves on gfx1100 `iq4_nl` from ~8K tokens (register count 10 -> 9 changes the KV split; same reordering class as the submission's stock-against-stock split control, `GREEDY-PURITY.md` §128); the escape restores the pre-r614 answers.

**Validation.**  See `WORKLOG.md` 261223.019 for the final tree/ladders.

### 261223.018 amendment (r613, crash fix): qwen4exp QSA derived indexer pool is sliced and watermarked per cache stream (block `0012`)

**What it carries.**  `src/llama-memory-hybrid-idx.{cpp,h}` (block `0012`): the per-layer derived indexer pool is allocated with the KV cache's stream count (`n_stream_cache = 2` under `--no-kv-unified --parallel 2`), but a single-sequence decode/verify ubatch views only its own stream window (`ns = 1`, `s0 = sinfo.s0`).  `llama_memory_hybrid_idx::get_pool()` now takes `(s0, ns)` and returns a `ggml_view_3d` offset by `nb[2]*s0` (matching `get_k`/`get_v`), with `s0_ubatch`/`get_stream0()` carrying the slot info's `s0`; `qsa_derived_limits()` and `set_input_qsa()` index `pool_wm` by cache stream (`i*n_stream_cache + strm0+s`), `pool_blk_end` is keyed `(ratio, stream)`, and `pool_invalidate_from()` uses the cache-stream-sized watermark vector and only the edited sequence's stream.  Fixes the `--no-kv-unified --parallel > 1` abort in `ggml_indexer_fill` (`pool->ne[2] == k->ne[2]`), 2 vs 1; unified caches are unchanged.  No block added/renumbered, no new env var or option.

**Evidence (r613 tree `adcc677e210f619dcc0d57c759c84713c87cd126`, derived tip `9de4e2798`).**  `test-backend-ops -o INDEXER_FILL` 22/22; server repro on `Qwen4-35B-A3B/Q8_K_XL/runme` with `bad-prompt.md` completes on slot 0 and slot 1; default vs `GGML_CUDA_QSA_INDEXER_CACHE=0` returns the byte-identical 12-token greedy answer; concurrent two-slot requests complete; `validate-set.sh` PASS; whole-set build rc 0; `check-shlib-symbols.sh` 16/16; GPU journal clean.

### 261223.017 amendment (r612, follow-up to PR #612): MoE identity no-split extended to `-sm tensor` (`0012` + `0016` + `0019`, default ON under the same switch)

**What it carries.**  `ggml_backend_i::moe_cache_identity_nosplit` now takes the per-device slice geometry (`expert_bytes`, `slice_off`, `split_axis`, `host_pitch`, `slices`/`n_slices`); block `0012`'s `moe_cache_nosplit_ok()` accepts a slice table only when the registered table's geometry exactly matches that descriptor (and still requires identity residency, armed arena, `!fill_failed`, `slots >= n_experts`, no GTT tier), while fused slice lists are explicitly declined.  `moe_cache_nosplit_slice_geometry()` / `moe_cache_nosplit_stage_slice()` and `mm.cu`'s P7b last-resort staging make the fallback slice-aware (axis-0 row-strided and axis-1 contiguous slices staged from the host master with the zeroed 512-byte quantized tail); collapsed tables are also registered from the scheduler's `moe_ns` entries outside `split->inputs`.  Block `0016` (`ggml-backend-meta.cpp`, whose `ggml_backend_meta_context` and initializer lines are block-0016-owned) implements `ggml_backend_meta_moe_cache_identity_nosplit()` as an ALL-DEVICES query: it derives each device's slice geometry from the model split-state callback (cached per host master), requires every simple CUDA backend to agree, declines fused tables and zero-length device shares, and gives Meta child graphs stable metadata-only per-device slice descriptors (no device allocation/upload; descriptor pointers stay stable across Meta rebuilds so CUDA-graph property comparison does not churn) plus output split-state propagation for a host master `MUL_MAT_ID` source.  Block `0019` updates the `sched_moe_nosplit_prepare()` re-check call signature.  No block added/renumbered/retired; no new env var or option (`GGML_SCHED_MOE_IDENTITY_NOSPLIT` keeps its default ON and `=0` kill switch, now covering `-sm tensor` too); fused tables stay on the normal path.

**Evidence.**  `tests/test-sched-nosplit` 7/7 (existing 5 + Meta-mock all-devices-agree/decline/true-false-true/slice-geometry-forwarding).  Linux gfx1201 / ROCm 10.2, `--load-mode dio --lazy-mode on --lazy-size 2048`, pins `ROCBLAS_USE_HIPBLASLT=0 MOE_EXPERT_HEATMAP=load`, `-sm tensor`: Flash-Next STEW675-IQ4_NL 3 devices `-ncmoe 47 -lme auto` (`llama-bench -p 512 -n 1024 -r 2`) pp512 1070.71 ± 12.51 -> 1069.21 ± 5.10, tg1024 62.52 ± 0.11 -> 62.54 ± 0.18 (flat; 140/141 routed weights uncopied, graph 3 splits vs ~49), greedy `156 chars sha=83d058e8af9c` identical; same model `-ncmoe 10` pp 1076.16 -> 1083.57, tg 61.16 -> 65.28 (+6.7 %); `-ncmoe 47` MTP n3 `--ignore-eos` off 142.7 -> 148.1 t/s (+3.8 %), `531 chars sha=57d4d45639a6` identical.  Qwen3.6-35B-A3B UD-Q4_K_M 2 devices `-ncmoe 30`: pp 6158.95 -> 6202.21, tg1024 104.84 -> 112.31 (+7.1 %), `271 chars sha=8d733a56c740` identical; Qwen3.6 Q8_0 3 devices `-ncmoe 20`: pp 4765.19 -> 4696.27, tg 100.75 -> 101.41 (+0.65 %, flat).  Canonical prefill-logit KLD **0.000000 / 100.000 %** (build `f996a3972`, tree `959200bac0c362acb883271c9a82b037dbeb3567`).

**Validation (r612 tree `959200bac0c362acb883271c9a82b037dbeb3567`, derived tip `1af7aec86`, release `v20-6a72ead81-r612`).**  `validate-set.sh` PASS (strict 21/21, tree match, rung 0 unexplained / 0 moved / 0 new, closure 4 within ratchet 32, block syntax 63, hub churn 0, credit 0 debt, check 14 OK); whole-set `all` build rc 0; `check-shlib-symbols.sh` 16/16; `check-gen-docs.sh` OK; `check-offline-tests.sh` PASS (4 environment-exempt, including `test-backend-meta-plan` 32/32 and `test-sched-nosplit` 7/7); canonical `gate-prefill-logits.sh` **0.000000 / 100.000 %**; `gate-moe-promise.sh` PASS (`seq` + `fault`, `595 chars sha=c16ca3874bc2`); `gate-moe-residency-repro.sh --quick` PASS (claim 4/4 `86b796d314e3`, rows-host 4/4, evictions 9177, acceptance 0.68836); `gate-spec-purity.sh --no-probe --no-four-axis` PASS (q8_0 `7faa30b876f7`, bf16 `9fde951db8b9`); `gate-host-pool.sh` **61/61** (`ref`/`tsplit` `156 chars sha=83d058e8af9c`); `test-backend-ops -o MUL_MAT_ID` 1793/1793; `gate-host-expert-text.sh --quick` PASS (2/2 `337 chars sha=bed4f0c88454`, pins verified); local coherence 4B n24 `111 chars sha=7e6229b260f6` 1 GPU and 3-GPU tensor; cross-arch builds rc 0 + coherence gfx1100 (`fingon`, 9B `116 chars sha=0fcee4c7c9cb`) and gfx1151 (`halo`, 4B `111 chars sha=7e6229b260f6`); GPU journal clean.

### 261223.015 amendment (r611, contributor PR #612, register @zhq445078388): MoE host-lane safety guards and identity no-split scheduler collapse, default ON (`0011` + `0012` + `0016` + `0019`)

**What it carries.**  Contributor PR #612 (`@zhq445078388`) adapted to the r610 tree and shipped with the maintainer's default-on decision: `GGML_SCHED_MOE_IDENTITY_NOSPLIT` is ON by default (`=0` kill switch) and lets the scheduler omit the split input copy and per-layer split boundary for a decode-band routed host-expert table the CUDA cache serves from a fully-resident identity arena (`-sm layer` only; the Meta hook is NULL so `-sm tensor` is inert).  The safety guards ship with it: raw-host-lane fusion stand-down (`ggml_cuda_cache_blocks_fusion` and `moe_cache_fusion_serve` returning `MOE_CACHE_SERVE_MIXED`, handled by the `mmvq.cu` down fold), `moe_cache_host_master_id_locked`, the `!fill_failed` agreement in `moe_cache_table_serves`, the `mm.cu` per-op last-resort staging with a zeroed 512-byte quantized tail, the CUDA-graph compatibility drop when an uncopied host table is not served, and the debug host-src assertion.  `sched_moe_nosplit_prepare()` re-asks the hook before each compute and renews split graph UIDs on a changed answer; `GGML_SCHED_MOE_NOSPLIT_FORCE_FALLBACK=<count>` is the scheduler-side simulation diagnostic.  The new CPU mock `tests/test-sched-nosplit.cpp` covers kill switch, default-on collapse, runtime fallback, reset+fresh graph and same-graph reset/realloc (5/5 PASS).

**Placement.**  Folded by line ownership into existing layers, no block added/renumbered/retired: block `0011` (`ggml-cuda-try-fuse.cu`, `mmvq.cu`); block `0012` (`ggml-backend-impl.h` field, CPU/RPC/meta/CUDA interface initializers, `ggml-backend.cpp` struct/hooks/`ns_src`/`ns_push`, `ggml-cuda-moe-cache-hooks.{cu,cuh}`, `moe-expert-cache.{cu,h}`, `mm.cu`, `tests/CMakeLists.txt` + the new test); block `0016` (`ggml-cuda.cu` graph compatibility + debug host-src assertion); block `0019` (`ggml-backend.cpp` `sched_moe_nosplit_prepare`, the `compute_splits` call and the `graph_compute_async_pair` calls, whose context lines are block-0019-owned).  Closure 4 within ratchet 32, block syntax 63, rung reconciliation 0 unexplained / 4 new env, hub-header churn 0, credit 0 debt.

**Validation.**  `validate-set.sh` PASS; whole-set `all` build rc 0; `check-shlib-symbols.sh` 16/16; `check-gen-docs.sh` OK; `test-sched-nosplit` 5/5; `gate-prefill-logits.sh` **0.000000 / 100.000 %**; `gate-moe-promise.sh --seq-only` PASS; `gate-moe-residency-repro.sh --quick` PASS (claim `86b796d314e3`); `gate-spec-purity.sh --no-probe --no-four-axis` PASS; `gate-host-pool.sh` **61/61**; `test-backend-ops -o MUL_MAT_ID` 1793/1793; coherence `7e6229b260f6` (1 GPU / 3-GPU tensor).  Linux A/B (pins `ROCBLAS_USE_HIPBLASLT=0`, `MOE_EXPERT_HEATMAP=load`): Qwen3.6-35B-A3B UD-Q4_K_M `-sm layer` tg128 78.86 -> 84.56 t/s (+7.2 %), Qwen4 +MTP TG 90.4 -> 112.6 t/s, Flash-Next STEW675-IQ4_NL MTP n3 TG 70.6 -> 78.5 t/s (no-MTP flat), all greedy text identical; mechanism `120` uncopied / 3 splits vs 43, or STEW675 `141` uncopied / 4 vs 49.  The contributor's Windows 11 / 2x R9700 arms remain theirs (+5.61 % PP / +5.40 % TG isolated).

### 261223.013 amendment (r610, contributor PR #611, register @zhq445078388): decode H2D telemetry denominator, zero-write heat-map hygiene, Windows commit headroom and MTP nextn-tail skip (`0012` + `0016`)

**What it carries.**  PR #611 (three standalone commits on r604) is interface/telemetry and output-neutral: (1) `report_locked()`'s `expert H2D traffic` denominator now prefers a per-table decode-policy token census (`decode_tok_note_locked`, `g_decode_tok_sum` / `g_decode_call_sum` / `g_decode_tok_tables`, called from `moe_cache_update_host`, `devremap_prep_locked` lag replay and the two `moe_cache_remap_dev` repair paths) over the graph-capture-blind dispatch census, and logs both (`[token source: decode policy; decode calls ~N; dispatch-census estimate ~M tokens]`); on the MoE host-expert shape the line read `total=10567.6 MiB over ~38 tokens = 278.10 MiB/token [token source: decode policy; decode calls ~33; dispatch-census estimate ~4 tokens]` instead of a capture-inflated figure. (2) Heat-map hygiene: read-only/disabled/clean runs skip device D2H pulls and sidecar writes (including exit/teardown), a header-only stub never overwrites an existing sidecar, and the mid-run flush cadence gains `MOE_EXPERT_HEATMAP_MIN_DELTA` (default `1024`) and `MOE_EXPERT_HEATMAP_EXIT_ONLY` (`0`) with `MOE_EXPERT_HEATMAP_DEBOUNCE_S` default `60 -> 600`. (3) Windows HIP only: `win32_commit_headroom_mib()` (`MOE_HOST_POOL_COMMIT_HEADROOM_MIB`, default `4096` MiB) checks `GlobalMemoryStatusEx().ullAvailPageFile` before implicit pinned growth (pool / bounce ring / span ring) and refuses with one WARN to pageable fallback when `avail < need + headroom`; the WDDM log wording names both ceilings. (4) MTP nextn-tail skip: `graph_params()` detects a 0-output ubatch whose every row lies below its sequence's `embd_nextn_from` threshold and (when `LLAMA_MTP_TAIL_READBACK` and `LLAMA_QWEN4EXP_MTP_SKIP_TAIL2` default `1` are on) sets `nextn_tail_skip`, which suppresses qwen4exp's second full-row export tail and `build_h_nextn_dev()`'s `h_nextn_dev` write; `graph_reserve()` forces the full tail (reserve/buffer size unchanged) and `allow_reuse` keys on the skip; it accepts `LLM_GRAPH_TYPE_DEFAULT` as well as `_DECODER` so server contexts take it.  `LLAMA_QWEN4EXP_MTP_SKIP_TAIL2=0` and `LLAMA_MTP_TAIL_READBACK=0` restore the legacy tail.

**Placement.**  Folded by current line ownership into blocks `0012` (all `moe-expert-cache.cu` hunks except the report denominator, all `llama-context.cpp` / `llama-graph.{cpp,h}` / `models/qwen4exp.cpp` hunks) and `0016` (the `report_locked()` denominator/log hunk, whose context lines are block-0016-owned).  No block added, renumbered or retired; `0008` and `0013` (the submission's named blocks) are untouched because those lines no longer live there.  The recut also stripped a pre-existing trailing blank line that block `0006` added at EOF of `ggml/src/ggml-cuda/unary.cu` (the `git am` "new blank line at EOF" whitespace warning); block `0007` already removed it in the final tree, so the tree is unchanged (`0727acf0...`) while the derived tip moved to `c25678986`.  Closure 4 within ratchet 32, block syntax 63, rung reconciliation 0 unexplained / 2 new detectable envs (`MOE_EXPERT_HEATMAP_MIN_DELTA`, `MOE_EXPERT_HEATMAP_EXIT_ONLY`; the other two reads are inside helpers and the changed debounce default is not a new name), hub-header churn 0, credit 0 debt.

**Validation (tree `0727acf0a8ca964a94cf0b335238589054f7489a`, derived tip `c25678986`; Linux gfx1201 / ROCm 10.2 unless noted).**  Whole-set `all` build rc 0; `validate-set.sh` PASS; `check-shlib-symbols.sh` 16/16; `check-gen-docs.sh` OK; `check-offline-tests.sh` PASS; canonical `gate-prefill-logits.sh` **0.000000 / 100.000 %**; `test-arg-parser` OK; `test-llama-archs -a qwen4exp` 4/4; `test-backend-ops -o MUL_MAT_ID` 1793/1793; `gate-mtp-dev-rows.sh` PASS (default == host text `ef279d67a708`, acceptance 84/126 both, device buffer yes/no); `gate-mtp-hnorm.sh` PASS (grouped default == whole-width == plain `5794 chars sha=d21d66073e43`; acceptance differs 0.72917 / 0.72002); `gate-moe-residency-repro.sh --quick` PASS (claim 4/4 `86b796d314e3`, rows-host 4/4, pressure/trigger agree, evictions 9177, acceptance 0.68836); `gate-moe-promise.sh --seq-only` PASS (`broken=0 repaired=0 stale=2304`); `gate-spec-purity.sh --no-probe --no-four-axis` PASS (q8_0 `7faa30b876f7`, bf16 `9fde951db8b9`, 3-device tensor); MTP four-axis Protocol A on Qwen3.6-35B-A3B UD-Q4_K_M 1 GPU (`-n 3000`, `draft-mtp n3`) `none == draft-mtp` all axes (R `87870767ff66`, P `83c8ddd5aac7`, C `8a6a5dbf15cb`, K `b99f18798b64`); `llama-batched-bench -npp 16 -ntg 32 -npl 1,4,8` on Qwen3.8-27B Q8_0 3-GPU tensor rc 0 (TG 32.59 / 138.80 / 235.65 t/s); coherence Qwen3.5-4B Q8_0 n24 `111 chars sha=7e6229b260f6` on 1 GPU and 3-GPU tensor; host-expert Qwen3.6-35B-A3B Q8_0 2-GPU layer and 3-GPU tensor `139 chars sha=e2dde701fc04`; MTP tail-skip server arm (Qwen4-35B-A3B Q4_K_M + external Q4_0 head, `LLAMA_MTP_INGEST_TAIL=512`, 3-GPU tensor, ~3k prompt): default fires `LLAMA_QWEN4EXP_MTP_SKIP_TAIL2 active` (n_tokens=1870) and `=0` does not, text identical (87 chars `0749c3633d065461`) and acceptance identical (13/28); telemetry run above; `gate-host-pool.sh` **61/61** after fixing its pre-existing `pinlate` text-arm vacuity (the default shared bounce ring pre-allocated entries in prefill, 0 regrows; reproduced on the r609 baseline build `1498f8c70`; both the text and KLD mixture arms now pin `MOE_HOST_POOL_SHARED_BOUNCE=0` so the per-table ring reaches the latch deterministically); `test-llama-archs`, `check-windows-portability.sh`, `check-macro-brace-init.py`, `check-system-headers.py` clean; cross-arch builds/coherence on gfx1100 (`fingon`, 9B `0fcee4c7c9cb`) and gfx1151 (`halo`, 4B `7e6229b260f6`); GPU journal clean over the gate windows.  The contributor's Windows 11 / 2x R9700 arms (stock `411.10 -> 17.83 MiB/token`, heatmap probes, `COMMIT_HEADROOM_MIB` guard) remain theirs.

### 261223.010 amendment (r608, `TODO` #484 / D407 closure): upstream `9eb67f8fe` RDNA3/4 + CDNA1 sparse-tile FA enabled (`0000` + `0016`)

**What it carries.**  The delivery GCN-only compile-time gates on the sparse-tile `FLASH_ATTN_EXT` arm are removed to upstream `9eb67f8fe`'s HIP-only dispatch: `ggml_cuda_flash_attn_ext_tile_shall_use_sparse` and its declaration/lives, the `may_use_sparse` predicate and the kernel launch are HIP-only in `fattn-tile.cuh` (block `0000`); the body `NO_DEVICE_CODE` guard is `!defined(GCN) && !defined(CDNA) && !defined(RDNA2) && !defined(RDNA3) && !defined(RDNA4)`; the predicate definition and the best-kernel dispatch block are HIP-only in `fattn.cu` (block `0016`).  The predicate stays F16-only (`type_K == GGML_TYPE_F16 && type_V == GGML_TYPE_F16`, upstream's form; the delivery port had widened it — that built a BF16 sparse instance hitting a `static_assert`, ran quantized caches through a whole-cache F16 conversion that lost 1.2–1.7x, and reached two latent bugs: the V native loader ignored `use_sparse` and the node scratch did not reserve the forced F16 buffer; the V `!use_sparse` guard is kept as hardening).  The sparse-vs-dense selection is decode-width uniform inside the decode/verify band (`n_q_band = Q->ne[1] <= 8 ? 1 : Q->ne[1]` for the RDNA/CDNA/GCN heuristic and the best-kernel quantized test; `GREEDY-PURITY.md` §127).  No block added, renumbered or retired; no new env var, option or numeric default.

**Evidence.**  Op-level `test-backend-ops -o FLASH_ATTN_EXT` 8024/8024 on gfx1201, 7968/7968 on gfx1100 (`fingon`) and 7968/7968 on gfx1151 (`halo`), 0 FAIL on all three.  Sparse-hint perf (43 matched cases/box, baseline r607): F16 sparse tile is flat in `n_kv` and wins up to 13.77x (gfx1201), 21.20x (gfx1100) and 20.53x (gfx1151); representative `256/12 kv=65536 nb=1 n_kv_max=2048` 323.59 → 23.50 us (gfx1201), 212.45 → 25.50 (gfx1100), 573.87 → 28.59 (gfx1151); boundary losses recorded (gfx1201 hsk=576/512 `kv=4096` 0.85x, gfx1100 hsk=256 `kv=4096` 0.90x).  Regressions from the widened quantized sparse path (q8_0/q4_0 1.7x at `kv=4096`, 1.2x at `kv=16384`) are removed by the F16-only predicate; gfx1100 q4_0/f8_e4m3 sparse-hint decode improves (e.g. q4_0 `kv=32768` 1.45x) through the tile routing.  No GGUF here sets `n_kv_max > 0` (DeepSeek-4/4.1, Kimi-K3.1, GLM-5-Next, HY-V4-Flash builders only), so all validated models are bit-identical: canonical `gate-prefill-logits.sh` **0.000000 / 100.000 %** (base PPL 5.9322), coherence gfx1201/gfx1151 4B n24 `111 chars sha=7e6229b260f6`, gfx1100 9B n24 `116 chars sha=0fcee4c7c9cb`; `scripts/numeric-defaults.tsv` row `r608-sparse-tile-fa` (family-switch).

**Validation (r608 tree `071ffe97fc628b00663be7c620d7cb696eb1f8d0`, derived tip `1498f8c70`).**  `scripts/validate-set.sh` PASS (strict 21/21, tree match, rung 0 unexplained / 0 moved / 0 new, closure 4 within ratchet 32, block syntax 63, hub churn 0, credit 0 debt, check 14 OK); whole-set `all` build rc 0; `check-shlib-symbols.sh` 16/16; `check-gen-docs.sh` OK; `check-offline-tests.sh` PASS (4 environment-exempt); GPU journal clean on all three boxes.

### 261223.007 amendment (r607, `TODO` #489 + #490 closure): a pending broken take-over promise declines graph capture (`0016`); pre-fix r506 control provisioned (gate 68)

**What it carries.**  `moe_cache_capture_safe(device, cgraph)` in block `0016` (`moe-expert-cache.h`, `moe-expert-cache.cu`, and the `graph_compatible` expression in `ggml-cuda.cu`): before capturing a graph, inspect pending take-over promises for this device that belong to THIS graph; if any promised table is no longer servable in place (no identity arena and no published remap, or the cache is disabled), decline capture and run the graph directly so `moe_cache_repair_copy` happens outside the capture.  Healthy identity/remap promises keep capture enabled.  No block added, renumbered or retired; no new env var, option or numeric default.

**Evidence.**  The r606 `gate-moe-promise.sh` `fault` arm aborted intermittently because `MOE_EXPERT_TAKEOVER_FAULT=1` broke the promise during staging and the repair ran inside the capture: `bounce_acquire_shared_locked` queried an event recorded in the capturing stream, got `operation not permitted on an event last recorded in a capturing stream`, treated it as drained and reused the bounce entry, poisoning the capture (`operation failed due to a previous error during capture`, exit 134); a captured transient bounce fill would not be graph-stable either.  With the guard the fault arm runs direct and PASSes repeatedly (`broken=240 repaired=240 stale=0`, `595 chars sha=c16ca3874bc2`), while `seq` still captures and reads `broken=0 repaired=0 stale=2304/2256`.  The pre-fix r506 `llama-cli` was rebuilt from tag `v19-8e821c729-r506`'s patches at base `8e821c729` and provisioned at `~/.cache/rdna-boosts/pre-fix-r506/` (build `13055`, commit `c9ea36152`); `gate-moe-cache-cli.sh` now PASSes 32/32 including F0 (pre-fix aborts exit 134 with the readback assert) and F1 (fixed build runs the reporter's shape).

**Validation (r607 tree `4d53c430473edd9fe70f2f9a2c99f6cf9d761f4a`, derived tip `cd7d04936`).**  `validate-set.sh` PASS (strict 21/21, tree match, rung 0 unexplained / 0 moved / 0 new, closure 4 within ratchet 32, block syntax 63, hub churn 0, credit 0 debt, check 14 OK); whole-set `all` build rc 0; `check-shlib-symbols.sh` 16/16; `check-gen-docs.sh` OK; `check-offline-tests.sh` PASS (4 environment-exempt); canonical `gate-prefill-logits.sh` **0.000000 / 100.000 %**; `gate-moe-promise.sh` PASS (seq + fault, repeated); `gate-moe-cache-cli.sh` PASS 32/32; `gate-moe-residency-repro.sh --quick` PASS (4/4 claim `86b796d314e3`, rows-host 4/4); coherence 4B n24 `111 chars sha=7e6229b260f6` (local 3-GPU tensor and `halo`); cross-arch builds rc 0 on gfx1100 (`fingon`, 9B n24 `116 chars sha=0fcee4c7c9cb`) and gfx1151 (`halo`, 4B n24 `111 chars sha=7e6229b260f6`); GPU journal clean.  Release `v20-6a72ead81-r607` prepared (not tagged/pushed); record `WORKLOG.md` 261223.007; `INVARIANTS.md` r607.

### 261223.005 amendment (r606, `TODO` #486 + #487 closure): fused-op probe compares against the weight layer's placement unit (`0012`); draft-window gate accepts a recovered idle-slot retry

**What it carries.**  Block `0012`'s `src/llama-context.cpp` hunk in `llama_context::resolve_fused_ops()`: the Flash-Attention placement check now compares `device_fused` against `model.dev_layer(model.layer_weights(node.il))` instead of `model.dev_layer(node.il)`.  A looping architecture with shared weights has one placement unit per WEIGHT layer, so under `LLAMA_LAYER_WEIGHTS=0` the slot's own unit is the cache device, not the weights device; comparing against it missed the cross-device attention the r427 kill-switch arm exists to show.  Under the fixed placement `dev_layer[layer_weights(il)] == dev_layer[il]`, so the delivered default is unchanged.  No block added, renumbered or retired; no new env var or numeric default.

**Evidence.**  `gate-loop-layer-split.sh` **PASS** on Inkling-2-Mini Q8_0 two devices `-sm layer`: A 24 looped slots all with their weights (87 % vs 1 % kill switch); B fixed arm 0 warnings + Flash Attention enabled, kill-switch arm 1 warning (`layer 25 ... ROCm0 but Flash Attention ... ROCm1`, FA stood down); C `-ngl 13` = `13/25`, default partition 13/12; D default == `-ts 13,12` `275 chars sha=fe87a07d9a32` across 2 repeats (kill switch `269 chars sha=95d4cec16c80`); E GPU journal clean.  `gate-spec-draft-window.sh` **PASS**: the target `failed to find a memory slot for batch of size 2048` warning in win/win0 is the lazy-idle-slots default saving and clearing the other resident slot (`srv try_clear_id: making room in the KV cache: saving and clearing idle slot 1 with 5277 tokens`) before a successful retry on the 2-slot 8192-cell unified cache, so the gate now accepts it only when followed by that idle-slot clear (`making room in the KV cache` / `purging slot`), prints INFO, and still fails a standalone warning; the one-slot mtmd arms stay strict.  All 6 text arms `win == win0`, cache 3072 = `(1024+512)x2`, mtmd 300-token ring fallback with 135-char identical answers, all auto/default policy arms, GPU journal clean.  Canonical `gate-prefill-logits.sh` **0.000000 / 100.000 %**.

**Validation (r606 tree `e9999c5826c43aeb955f3aa0ed3dbcd5992af6ed`, derived tip `83670acf8`).**  `validate-set.sh` PASS (strict 21/21, tree match, rung 0 unexplained / 0 moved / 0 new, closure 4 within ratchet 32, block syntax 63, hub churn 0, credit 0 debt, check 14 OK); whole-set `all` build rc 0; `check-shlib-symbols.sh` 16/16; `check-gen-docs.sh` OK; `check-offline-tests.sh` PASS (4 environment-exempt); canonical `gate-prefill-logits.sh` **0.000000 / 100.000 %**; coherence 4B n24 `111 chars sha=7e6229b260f6`; cross-arch builds rc 0 on gfx1100 (`fingon`, 9B n24 `116 chars sha=0fcee4c7c9cb`) and gfx1151 (`halo`, 4B n24 `111 chars sha=7e6229b260f6`); GPU journal clean.  Release `v20-6a72ead81-r606` prepared (not tagged/pushed); record `WORKLOG.md` 261223.005; `INVARIANTS.md` r606.

### 261223.003 amendment (r605, `TODO` #483 closure): qwen4exp attention output gate read from the strided view (`0007` + `0012`)

**What it carries.**  `src/models/qwen4exp.cpp`'s `build_layer_attn` gate now follows upstream `79513e8fb`: block `0007` no longer adds `gate = ggml_cont_2d(ctx0, gate, n_embd_head * n_head, n_tokens);`, and block `0012` no longer deletes the upstream `cur = ggml_reshape_3d(ctx0, cur, n_embd_head, n_head, n_tokens);` before `gate_sigmoid` or the `cur = ggml_reshape_2d(ctx0, cur, n_embd_head * n_head, n_tokens);` after the gate `mul`.  The `sigmoid` therefore reads the strided gate view in place.  `build_layer_attn_no_mem` (clef-2) and the MTP head keep their existing `ggml_cont_2d` path; no block added, renumbered or retired.

**Evidence.**  D403's owed op-level A/B (delivery graph vs only-this-hunk swap): `GGML_CUDA_OP_TIMING=1` on Qwen4-35B-A3B Q4_K_M (`-ncmoe 44`, 5268-token prompt) reads 10 `CONT gate_reshaped` copies (0.726–0.771 ms each; gate entries 12.456 ms / 690 nodes) in the delivery arm vs 6.482 ms / 680 nodes in the swapped arm, with the decode gate fused to one kernel in both arms (T=1 gate 0.071 vs 0.072 ms, 172 nodes); same-seed text `254 chars sha=b1878693a1fe` identical; qwen4exp MTP target arm `88 chars sha=21760620d4ab` identical with and without `draft-mtp`; qwen4exp prefill-logit KLD point (`--ctx 512 --chunks 4 --ub 512 --extra "-ncmoe 44"`, base PPL 5.5294) **-0.000000 / 100.000 %** (bit-identical; exact register row `r605-qwen4exp-gate-view`).  Adopted because it is bit-identical, removes the prefill `CONT` copy and matches upstream; `TODO` #483 retired, D403 recorded in `archive/work/upstream-rebase-261220/DECISIONS.md`.

**Validation (r605 tree `022b5305453e587d8095cf1bb26bfac32976ea43`, derived tip `084a30d24`).**  `validate-set.sh` PASS (strict 21/21, tree match, rung 0 unexplained / 0 moved / 0 new, closure 4 within ratchet 32, block syntax 63, hub churn 0, credit 0 debt, check 14 OK); whole-set `all` build rc 0; `check-shlib-symbols.sh` 16/16; `check-gen-docs.sh` OK; `check-offline-tests.sh` PASS (4 environment-exempt); canonical `gate-prefill-logits.sh` **0.000000 / 100.000 %**; qwen4exp gate-view KLD point **-0.000000 / 100.000 %**; `gate-ffn-even-split.sh` PASS (anchors re-recorded `bb750d655dde` / `f9165b1a6bb7`, `TODO` #485 retired); cross-arch builds rc 0 on gfx1100 (`fingon`, 9B `0fcee4c7c9cb`) and gfx1151 (`halo`, 4B `7e6229b260f6`); GPU journal clean.  Release `v20-6a72ead81-r605` prepared (not tagged/pushed; authorization stop).  Record: `WORKLOG.md` 261223.003; `INVARIANTS.md` r605; `benchmarks/2026-12-23-qwen4exp-gate-view-ab.md` + `2026-12-23-ffn-even-anchor-rebaseline.md`.

### 261222.044 amendment (r604, correctness audit follow-up `TODO` #474): exact gfx11 `hc_gate_mix` (BF16 stays opt-in everywhere) and dead routed-MMB kernels removed (`0012`, with block `0006` code retired in the same later layer)

**What it carries.**  `ggml/src/ggml-cuda/mmb.cu`, folded into block `0012` (the layer that owns the `hc_gate_mix` kernel/dispatch lines and applies cleanly across blocks `0013`-`0300`): (1) `hc_gate_mix_i8_kernel` now uses the common `mmb_i8_*` fragment shim (`RDNA4 || RDNA3`), so the exact per-32 `Q8_1 x {IQ4_NL, Q8_0}` INT8-WMMA path serves the **RDNA3/3.5 default** as well as RDNA4; the `LLAMA_HC_GATEMIX=1` default on gfx11 is therefore the exact path at `mmb_min_t()`, and `BF16` hc-gate weights stay explicit opt-in `LLAMA_HC_GATEMIX=2` on every arch (a BF16-WMMA numerics arm is never a default).  (2) The old divergent BF16 routed-MMB family (`mmb_routed_kernel`, `mmb_routed_glu_kernel`, their dispatchers and the routed `mmb_bf16_activation` materialization) is deleted; `ggml_cuda_mmb_supported_mmid` / `ggml_cuda_mmb_routed_weight_ok` now admit only the exact gfx11 `IQ4_NL`/`IQ4_XS` routed path (RDNA4 has no routed MMB path; `MMB_ROUTED=1` is inert there).  No new env var, block or option; the shipped default on RDNA4 is unchanged in arithmetic.

**Validation (r604 tree `81d773e329b5db177e24f4b66b87197ae3dfedb8`, derived tip `0cf1bb8f3`).**  `validate-set.sh` PASS (strict 21/21, tree match, rung 0 unexplained / 0 new, closure 4 within ratchet, block syntax 63, hub churn 0, check 14 numeric policy OK); whole-set `all` build rc 0; `check-shlib-symbols.sh` 16/16; `check-gen-docs.sh` OK; `check-offline-tests.sh` PASS (4 environment-exempt); canonical `gate-prefill-logits.sh` **0.000000 / 100.000 %**; `test-backend-ops -o DSV4_HC_PRE` 26/26 on gfx1201, gfx1100 and gfx1151; `MUL_MAT_ID` 1793/1793 on gfx1201; full `gate-hc-fusions.sh` on the 100 GB STEW675 default model could not be a PASS here (single-device long-prompt arms OOM; local anchor `01e567764365` is stale across every arm vs `2913056a7b48`), so the gatemix kernel change is pinned by the op oracle + KLD/text/census arms; gatemix KLD vs `LLAMA_HC_GATEMIX=0` 0.000000 / 100.000 % on Qwen4 `Q4_K_M` (local gfx1201, and gfx1151 -0.000001 / 100.000 %), default == off greedy text on gfx1100 (`92 chars sha=662d9f69626d`) and gfx1151 (`86 chars sha=cee1145b1645`) with `i8_exact=79` Q8_0 launches on both; coherence `7e6229b260f6` (gfx1151 4B) and `0fcee4c7c9cb` (gfx1100 9B); GPU journal clean.  (The full `gate-hc-fusions.sh` run on the 100 GB STEW675 default model OOMs its single-device long-prompt arms here and its local anchor is stale across all arms — `2913056a7b48` vs `01e567764365` — so the gatemix change is pinned by `DSV4_HC_PRE` 26/26 on all three arches plus the KLD/text/census arms; not claimed as a PASS.)  The audit-follow-up policy/records are delivery docs: `AGENTS.md` *Default-on numeric policy*, `scripts/numeric-defaults.tsv`, `scripts/check-numeric-policy.py`, `validate-set.sh` check 14; `q8ce` floor wording corrected (`DIAGNOSTIC.md` §6, `INVARIANTS.md` r504); `GGML_CUDA_MOE_KQ_F16` reach and `TINY_BF16_XH`/`HC16` distinction stated; issue-#538 `--kv-unified` residual recorded as accepted (`GREEDY-PURITY.md` §38, `DIAGNOSTIC.md` park row); `r541/r542` cross-arch validation closed on gfx1100/gfx1151; register rows for `GGML_CUDA_PP_ATTN` (0.001643 / 98.915 %, base/control PPL 5.4443/5.4395) and `GGML_CUDA_RDNA4_CUBLAS_KQUANT` (0.000482 / 99.120 %, 6.2215/6.2195) re-recorded at r604.  Record: `WORKLOG.md` 261222.044; `INVARIANTS.md` r604; `GREEDY-PURITY.md` §126; `TODO.md` #474 retired; release `v20-6a72ead81-r604`.

### 261222.042 amendment (r603, contributor PR #608, register @briansp2020): router + topk-moe verify-width fold and RDNA4 shared-expert-down co-launch (`0001` + `0004` + `0007` + `0011`)

**What it carries.**  The fused router `MUL_MAT` + `topk_moe` launch now takes 512 experts, BF16 router weights and 2..4 token columns on RDNA4 (RDNA3_0 keeps F32 <= 256 experts at 2..4 tokens under `GGML_CUDA_ROUTER_TOPK_RDNA3_VERIFY`), and pads past the gfx1201 grid-stall signature with the padding block returning before its logit/count (`finisher == n_experts - 1`).  `mul_mat_vec_f`'s plain dot and cross-warp reduction move to two `__forceinline__` helpers (`ggml_cuda_mmvf_dot`, `ggml_cuda_mmvf_reduce`) shared by `mul_mat_vec_f` and the fold so logits are the same instructions.  `topk-moe.cu`'s kernel body moves to `topk-moe-body.inc`/`topk-moe-dev.cuh` and the router launch splits into `ggml_cuda_router_topk_moe_prepare` + `_launch`.  On RDNA4 at 4 tokens, 512 experts, F32 router and a Q8_0 shared-expert down projection, `GGML_CUDA_ROUTER_TOPK_SHEXP_DOWN` (default on, `=0` kill switch) co-launches the down ksplit body as extra blocks of the router + topk launch (blocks `[0, n_experts + pad)` run the topk body, the rest the down body with its own block index; no reader of the down output in the chain and no buffer overlap) and `GGML_CUDA_ROUTER_TOPK_SHEXP_CHECK=1` (graphs off) reruns both standalone launches and compares every output word.  `GGML_CUDA_ROUTER_TOPK_LOG=1` is the census (`router_topk_moe census: ...` power-of-two counts plus `... co-launched, ... declined`).

**Placement.**  Block `0001`: `ggml_cuda_grid_stall_pad` gains the `quiet` parameter (no census line on the folded launch's probe).  Block `0004`: `mmvf.cuh`'s dot/reduce helpers (+ `common-reduce.cuh` include), `mmvf.cu`'s plain-dot branch and reduction call.  Block `0007`: `topk-moe.cu`/`topk-moe.cuh` (padded fold, 512/BF16/verify-width dispatch, census, prepare/launch split, C++20-safe `topk-moe.cuh` declarations), new `topk-moe-body.inc` + `topk-moe-dev.cuh`, and `mmvq-ksplit-body.inc`'s `MMVQ_KSPLIT_BLOCK_X` hook.  Block `0011`: `ggml-cuda-try-fuse.cu`'s down + router + topk arm, `mmvq.cu`'s `mul_mat_vec_q_ksplit_router_topk`/`mul_mat_vec_q_ksplit_body_off`/check mode, and `mmvq.cuh`'s declarations.  No block added, renumbered or retired; closure 4 within ratchet 32 (unchanged), block syntax 63, rung reconciliation 0 unexplained / 9 new, hub churn 0, credit 0 debt.  `DIAGNOSTIC.md` §7.4 documents the updated `GGML_CUDA_ROUTER_TOPK` and the three new switches + `_LOG` census (all four new env readings); `scripts/gate-router-topk.sh` is gate 76 and `scripts/gate-grid-stall-pad.sh` now asserts the `router_topk_moe` site.

**Verified (Linux gfx1201 / ROCm 10.2, tree `122fd4469e6a57943923fd52ec9bd6ae6202158e`, derived tip `c593f7abb`).**  Whole-set `all` build rc 0 (0 warnings); `check-shlib-symbols.sh` 16/16; `check-gen-docs.sh` OK; `check-offline-tests.sh` PASS; canonical `gate-prefill-logits.sh` **0.000000 / 100.000 %**; `--ub 4` exact-fallback A/B against `GGML_CUDA_ROUTER_TOPK=0` on Qwen3.6-35B-A3B UD-Q4_K_M **0.000000 / 100.000 %** (base PPL 5.1495); `gate-router-topk.sh` **PASS** (Qwen3.6 census 256-expert T=4 F32 + BF16 folds, padded T=1, default == `ROUTER_TOPK=0` `80343937fde1`; Flash-Next 512-expert T=4 F32 fold + co-launch default, `SHEXP_DOWN=0` stands down, default == `SHEXP_DOWN=0` == `ROUTER_TOPK=0` `36730348e926`, check mode 0 mismatched words on both devices); `gate-grid-stall-pad.sh` **PASS** (MoE probe 120 `router_topk_moe` pads, `pad == pad0`); `gate-fusion-alias-copy.sh` PASS (fused vs chain 0.000041 / 100.000 %, fold switch logit-neutral; trace `FIRE router=1 experts=256 n_rows=2`); `gate-spec-purity.sh --no-probe --no-four-axis` PASS (q8_0 `7faa30b876f7` + bf16 `9fde951db8b9`, 3-device tensor); MTP four-axis Protocol A on Qwen3.6-35B-A3B UD-Q4_K_M 1 GPU (`-n 3000`, `draft-mtp n3`, bf16 KV) `none == draft-mtp` all axes (R `87870767ff66`, P `10f14bdc5bbc`, C `46a0796cda57`, K `b99f18798b64`); `llama-batched-bench -npl 1,4,8` rc 0 (TG 36.93 / 140.04 / 236.30 t/s); coherence 4B `7e6229b260f6` (1 GPU and 3-GPU tensor); cross-arch builds rc 0 on gfx1100 (`fingon`, 9B `0fcee4c7c9cb`, Qwen3.6 IQ3_S MTP-3 default == `ROUTER_TOPK=0` == `RDNA3_VERIFY=0` `86b7f9b5aa80`, census T=4 fold present by default and absent under both switches) and gfx1151 (`halo`, 4B `7e6229b260f6`).  **Performance (2 x R9700, Flash-Next UD-IQ4_XS, `--n-cpu-moe 24`, MTP-3 server 3x256 greedy, q8_0 KV):** shipped default 88.37 t/s vs 88.13 `SHEXP_DOWN=0` / 87.36 r601 (**+0.3 % / +1.2 %**; the pre-flip explicit-on arm read 88.54), one text `36730348e926`; decode on Qwen4/Qwen3.6 plain neutral to +0.5 %.  The contributor's +1.8..+2.1 % and Windows/gfx1201 arms remain theirs.

**Credit and records.**  `@briansp2020` (PR #608) register row in `CONTRIBUTORS.md`; `DIAGNOSTIC.md` §7.4; `scripts/README.md` + `MANIFESTS.md` gate 76; archived submission under `archive/work/pr-608-router-topk-shexp-r602/` (+ `RESOLUTION.md`); `INVARIANTS.md` r603; `benchmarks/2026-12-22-pr608-router-topk-verify-shexp.md`; `WORKLOG.md` 261222.042/.043; release `v20-6a72ead81-r603`.

### 261222.040 amendment (r602, GitHub issue #610, @geekyjackson): the HIP backend declares its Linux HSA runtime dependency (`0014`), and the image build enables VMM (`-DGGML_HIP_NO_VMM=OFF`)

**What it carries.**  `ggml/src/ggml-hip/CMakeLists.txt` (block `0014`, the layer that added the direct ROCr/HSA SDMA KV-stage copies in r587) now finds `hsa-runtime64` and links `hsa-runtime64::hsa-runtime64` privately on Linux.  A shared project build inherited the HSA symbols through `libamdhip64`'s own dependency, but a static project-library build (`BUILD_SHARED_LIBS=OFF GGML_BACKEND_DL=OFF`, the reporter's packaging shape) put `ggml-cuda.cu.o` in `libggml-hip.a` and left the executable's link line without `libhsa-runtime64`, so `ld`/`ld.lld` refused the archive's HSA symbols (e.g. `hsa_signal_wait_scacquire`, `hsa_amd_memory_async_copy_on_engine`).  The dependency is Linux-only because the HSA calls are compiled only under `defined(GGML_USE_HIP) && defined(__linux__)`.  No code or runtime path changes.  Separately, `.devops/rdna-rocm.Dockerfile` now passes `-DGGML_HIP_NO_VMM=OFF` in both configure sites (the per-arch backend loop and the collective module), matching `BUILDING.md`'s delivery configuration; upstream's default `ON` compiled the VMM/host-expert-arena paths out of the published image, which the reporter flagged in the same issue.  Neither change adds a block, environment variable, option or TODO item; closure stays 4 within ratchet 32, block syntax 63, rung reconciliation 0 unexplained / 0 new.

**Reproduction and verification (Linux gfx1201 / ROCm 10.2, tree `3f2ea0d4bb68c9b00fce2f8520193cb40271b99f`, derived tip `6c914fab7`).**  The reporter's shape (static project libraries, `GGML_HIP_NO_VMM=OFF`, `AMDGPU_TARGETS=gfx1201`, `GGML_CUDA_FA_QUANTS=f16-f16;q8_0-q8_0`, `llama-server` target) failed the executable link on the r601 tree with the undefined HSA symbols; with the block-`0014` CMake change the same build links rc 0, `llama-server --version` runs, and `llama-cli` coherence reads Qwen3.5-4B Q8_0 `111 chars sha=7e6229b260f6`.  The shared build also rebuilds and links rc 0.  `scripts/validate-set.sh` PASS (strict 21/21, tree match, checksums, closure 4/32, syntax 63, hub churn 0, credit 0 debt).

**Credit and records.**  `@geekyjackson` register row in `CONTRIBUTORS.md` (issue #610); `BUILDING.md` / `CONTAINERS.md` image note; `INVARIANTS.md` r602; `WORKLOG.md` 261222.040; release `v20-6a72ead81-r602` (untagged configuration update).

### 261222.038 amendment (r601, contributor PR #607, register @briansp2020): RDNA4 verify-width dense row concat and GDN verify folds (`0000` + `0003` + `0005` + `0007` + `0011` + `0016`)

**What it carries.**  `ggml/src/ggml-cuda/mmvq.cu`, `mm.cuh`, `mmvq.cuh`, `mmvq-ksplit-body.inc`, `ggml-cuda.cu` and `src/models/nemochonk.cpp` (no block added, renumbered or retired) extend the dense row concat from one token to the MTP verify width (2..4 tokens) on RDNA4 for `Q6_K` and `Q8_0` weights, and extend the NemoChonk direct-form GDN gate/beta epilogue and q\|k\|v concat elision to that width.  Four new kill switches, all default on with `=0` restoring the one-token path: `GGML_CUDA_MMVQ_ROW_CONCAT_VERIFY` (Q6_K + Q8_0 verify row concat; segments own column strides and must be a multiple of 4 rows, groups all <= 256 rows are left to the verify-band GDN epilogue), `GGML_CUDA_MMVQ_ROW_CONCAT_VERIFY_Q8` (the Q8_0 arm), `GGML_CUDA_MMVQ_ROW_CONCAT_VERIFY_FOLDS` (verify-width direct-form gate/beta epilogue and concat elision, Q8_0 short-K) and `GGML_CUDA_GDN_QKVZ_REORDER` (`graph_optimize` moves `attn_gate`/z directly in front of `attn_qkv` at 2..4 tokens Q6_K so the row concat runs both; nested inside the concat-reorder pass).  Every row keeps its own unchanged dot product (one warp per row, no `small_m`): bit-identical.

**Placement.**  Block `0000`: `mm.cuh`'s `cat_stride_col_dst` field (at the end of the device struct, so block 0000 does not reference a block-0001 field), `mmvq.cu`'s launch-switch verify branch, asserts, per-segment stride copy, `mmvq_gdn_epi_find` definition signature `max_cols`, log `seen[3]`, row-concat verify matcher/`all_small`/`verify_folds`/`gdn_end`, `row_concat_verify:` census.  Block `0003`: `mmvq.cuh` `max_cols = 1` default and the `GGML_MMVQ_RDNA4_WEIGHT_RPB == 4` static_assert beside the macro.  Block `0005`: the Q8_0 2..4-column GDN epilogue condition, direct-form `max_cols` shape checks, `nemochonk.cpp`'s `ggml_build_forward_expand(gf, qkv)`.  Block `0007`: `mmvq-ksplit-body.inc` per-segment column stride at `ncols_dst > 1`.  Block `0011`: concat-elision verify-width gate, column-strided segment outputs and `row_concat_cat: ... tokens` census.  Block `0016`: `ggml-cuda.cu` `qkvz_reorder` pass plus its census.  No block created, renumbered or retired; closure 4 within ratchet 32 (unchanged), block syntax 63, rung reconciliation 0 unexplained / 5 new env readings (four switches + `GGML_CUDA_GDN_EPI_LOG` first read in block 0016), hub churn 1 code header (`mm.cuh`, 12 tokens added), credit 0 debt, Windows portability/paths/macro-brace/system-headers/tree-hygiene clean.  `DIAGNOSTIC.md` §7.4/§64 documents the four switches and the extended census; gate 74 (`gate-nemochonk-tensor-split.sh`) gained the verify-width arms on UD-Q4_K_XL and the Qwen3.8-27B Q6_K arm; gate 70 (`gate-gdn-verify-folds.sh`) corrected its `ng0` check to count verify-width (`tokens > 1`) `gdn_ng:` lines.

**Verified (Linux gfx1201 / ROCm 10.2, tree `2ee74f17d90fae648c1410a148828ae14ddc107f`, derived tip `52d344e3d`).**  Whole-set `all` build rc 0; `validate-set.sh` PASS; `check-shlib-symbols.sh` 16/16; `check-gen-docs.sh` OK; `check-offline-tests.sh` PASS (4 environment-exempt); canonical `gate-prefill-logits.sh` **0.000000 / 100.000 %**; `--ub 4` exact-fallback A/B against all four switches off **-0.000000 / 100.000 %** on Qwen3.8-27B Q6_K (base PPL 5.7838; census `qkvz_reorder:` + `row_concat_verify: q6_K`) and **0.000000 / 100.000 %** on Q8_0 (base PPL 5.7844); `test-logits-width-probe` P=4096/boundary 4348 PASS worst maxdiff 0; `gate-nemochonk-tensor-split.sh` **PASS** (3-device Q8 plain/MTP `7237543b6dda`; 2-device Q4 default/all-off `7237543b6dda`, MTP-3 `7c30b7613866`; verify census `row_concat_verify: q8_0`, `gdn_epi: verify concat q8_0`, verify-width `row_concat_cat`, each switch stands down its own line; Qwen3.8 Q6_K default/all-off `d6b95785f1b4`; GPU journal clean); gate 70 **PASS** (Qwen4 MTP `6b43ef5bffed`, Flash-Next F32 `69fa796f489b`); `gate-spec-purity.sh --no-probe --no-four-axis` PASS (q8_0 `7faa30b876f7` + bf16 `9fde951db8b9`, 3-device tensor); MTP four-axis Protocol A on Qwen3.6-35B-A3B UD-Q4_K_M 1 GPU (`-n 3000`, draft-mtp n3) `none == draft-mtp` all axes (R `9416 9fb18591ceb1`, P `5678 3a40aac83d3b`, C `12771 f8763d74aa88`, K `2173 b99f18798b64`; acceptance 0.75637); `llama-batched-bench -npl 1,4,8` rc 0 (TG 36.97 / 138.50 / 234.45 t/s); coherence 4B `7e6229b260f6`; cross-arch carrier builds rc 0 on gfx1100 (`fingon`, 9B `0fcee4c7c9cb`) and gfx1151 (`halo`, 4B `7e6229b260f6`).  **Performance (2 × R9700, NemoChonk UD-Q4_K_XL + Q8_0 MTP head, server MTP-3 greedy 3×256 chats):** default 126.85 t/s vs 121.0 all-off (**+4.8 %**), one text `1078 chars sha=84fbe95e4ca1`; `llama-cli` n=128 `704 chars sha=c5b81e2f3319` default == all-off == r600 stock.  The contributor's Windows/2× R9700 arms remain theirs.

**Credit and records.**  `@briansp2020` (PR #607) register row in `CONTRIBUTORS.md`; `DIAGNOSTIC.md` §7.4/§64; `scripts/README.md` + `MANIFESTS.md` gate 74 amendment; archived submission under `archive/work/pr-607-nemochonk-verify-concat-r601/` (+ `RESOLUTION.md`); `INVARIANTS.md` r601; `benchmarks/2026-12-22-pr607-nemochonk-verify-concat.md`; `WORKLOG.md` 261222.038/.039; release `v20-6a72ead81-r601`.

### 261222.035 amendment (r600, contributor PR #586, register @zhq445078388): hybrid n-gram + MTP EMA arbiter (`0013` + `0014` + `0017`)

**What it carries.** `common/speculative.cpp` (blocks `0013` + `0014`, no block added, renumbered or retired) gains a default-on cost-aware EMA arbiter for chains that configure an n-gram speculator (`ngram-simple`, `ngram-map-k`, `ngram-map-k4v`, `ngram-v2`, `ngram-mod`, `ngram-cache`) together with `draft-mtp` / `draft-mtp-adaptive`: `LLAMA_SPEC_HYBRID_ARBITER` (default `1`, `=0` kill switch) compares draft-length-bucketed expected accepted n-gram tokens (1.05x draft-skip bonus) against MTP's per-position acceptance EMA, keeps the n-gram candidate as a fallback if MTP returns nothing, and probes skipped n-gram hits every 16 steps so a phase change can recover.  `MAX_POS` = 64 covers the default `ngram-v2` (63) and `ngram-mod` (64) widths plus every MTP depth; `spec_type_is_ngram()` includes `ngram-v2` (the enum lands in block `0014`).  Inactive for single-drafter configurations (no log, no overhead).  `docs/speculative.md` gains the *Hybrid N-gram + MTP Arbiter* section and the precedence paragraph is corrected; the example uses the live `--spec-draft-n-max` (the submitted `--draft-max` was a removed argument).

**Placement.**  Block `0013`: `spec_type_is_ngram`/`spec_type_is_mtp`, `spec_hybrid_arbiter_enabled`, `common_speculative_hybrid_arbiter`, the `arbiter` member and the `init`/`begin`/`draft`/`accept`/`accept_partial`/`print_stats` hooks, plus the single `<cstdlib>` include (block `0014` no longer repeats it).  Block `0014`: the `COMMON_SPECULATIVE_TYPE_NGRAM_V2` case in `spec_type_is_ngram` (closure).  Block `0017`: `docs/speculative.md`.  No block created, renumbered or retired; closure 4 within ratchet 32 (pre-existing rows unchanged), block syntax 63, rung reconciliation 0 unexplained / 1 new env, hub churn 0, credit 0 debt, Windows portability/paths/macro-brace/system-headers/tree-hygiene clean.

**Verified (Linux gfx1201 / ROCm 10.2, tree `810f2dcd5f968bc055c5447e36d9aee657daf44a`, derived tip `add64ceb4`).**  Whole-set `all` build rc 0; `validate-set.sh` PASS; `check-shlib-symbols.sh` 16/16; `check-gen-docs.sh` OK; `check-offline-tests.sh` PASS (4 environment-exempt); canonical `gate-prefill-logits.sh` **0.000000 / 100.000 %**; `gate-spec-purity.sh --no-probe --no-four-axis` PASS (q8_0 `7faa30b876f7` + bf16 `9fde951db8b9`, 3-device tensor); new `gate-spec-hybrid-arbiter.sh` **PASS 12/12** (code `2165 chars sha=d1f6b1929be4` default 86.9 vs off 79.7 t/s x1.0903, prose `1380 chars sha=047d6a43c185` 66.5 vs 60.9 x1.0920, pure 87.6/67.4; recall `1793 chars sha=9d914f47aebb` 382.3 vs 380.5 x1.0047 with `ngram_wins=6`; census `ngram_preempt_skipped=12 mtp_wins=91` on default, off logs disabled/no summary, pure silent).  MTP four-axis Protocol A on Qwen3.6-35B-A3B UD-Q4_K_M 1 GPU (`-n 3000`, `draft-mtp n3`) `none == draft-mtp` all axes; `llama-batched-bench -npp 16 -ntg 32 -npl 1,4,8` rc 0; coherence Qwen3.5-4B Q8_0 `111 chars sha=7e6229b260f6` 1 GPU and 3-GPU tensor; cross-arch carrier builds + coherence on gfx1100 (`fingon`) and gfx1151 (`halo`); GPU journal clean.

**Credit and records.**  `@zhq445078388` (`yikuaier <445078388@qq.com>`, PR #586) register row in `CONTRIBUTORS.md`; `DIAGNOSTIC.md` §3 (`LLAMA_SPEC_HYBRID_ARBITER`), `ENVIRONMENT.md` §3 pointer; `scripts/README.md` + `MANIFESTS.md` for gate 75; archived submission under `archive/work/pr-586-spec-hybrid-arbiter-r600/` (+ `RESOLUTION.md`); `INVARIANTS.md` r600; `benchmarks/2026-12-22-pr586-hybrid-arbiter.md`; `WORKLOG.md` 261222.035; release `v20-6a72ead81-r600`.

### 261222.033 amendment (r599, contributor PRs #580 + #585 + #587, register @zhq445078388): MoE prefill staging stack — parallel span reads/upload, whole-table used-expert staging, zero-copy L1 hot experts and prefill gather delegation (`0006` + `0012`)

**What it carries.** `ggml/src/ggml-cuda/moe-expert-cache.{h,cu}`, `ggml-cuda-moe-cache-hooks.cu`, `mm.cu`, `mmb.cu`, `mmb.cuh`, `mmq.cu`, `mmq.cuh`, `mmq-config.cuh`, `mmq-moe-kq*.{cu,cuh}` and `ggml-cuda-try-fuse.cu` (blocks `0006` + `0012`, no block added, renumbered or retired).  The stack adds four kill-switches, all default `1`: `MOE_HOST_POOL_STAGE_SPAN_PARALLEL` (parallel span reads through `pf_read_pool` with two-deep pipelining, contiguous per-span H2D, isolated-expert spans, `cudaEventQuery` ring reuse and a pageable L1+L2 upload fallback; `0` restores serial), `MOE_PREFILL_STAGE_USED` (whole-table used-expert staging on the compute stream when pipelined staging declines; `0` restores the legacy fragmented `copy_experts` loop), `MOE_PREFILL_ZERO_COPY_L1` (skip D2D copies of L1-resident hot experts into the staged table and serve MMQ/MMB routed prefill directly from the arena through `moe_cache_get_prefill_l1()` with a `moe_cache_materialize_prefill_l1()` fallback for unsupported consumers; `0` disables), and `MOE_PREFILL_GATHER_STAGE_USED` (delegate eligible unsplit pageable pool-backed prefill gather with a disk-backed expert to `moe_cache_stage_used_table` so only routed missing experts are read; `0` restores legacy gather).  **Scope boundary:** `MOE_PREFILL_GATHER_STAGE_USED` is not a wholesale replacement of device gather — pinned-master gather, `-sm tensor` sliced gather (`split_axis >= 0`), decode-band ops and 100% L1+L2 resident tables stay on the legacy gather; the other three switches are prefill-only.

**Placement.**  Block `0006` receives `moe-expert-cache.h`'s `moe_cache_l1_src` + three declarations and the routed-consumer headers/TUs (`mmb.cuh`, `mmq-config.cuh`, `mmq-moe-kq*`); block `0012` receives `moe-expert-cache.cu`, `ggml-cuda-moe-cache-hooks.cu`, `mm.cu`, `mmb.cu`, `mmq.cu`, `mmq.cuh`, `ggml-cuda-try-fuse.cu` and the header's `keep_prefill_l1` parameter on `moe_cache_fusion_serve`.  No block created, renumbered or retired.  The collaborative review fix restored `ensure_ordered()` before the hybrid zero-copy L1 head-zero/record path and validates the L2 slot index range in the gather-delegation `has_disk_expert` scan.  Closure is 4 within ratchet 32 (three pre-existing rows plus the local-variable `arena_v` name collision between the block-0006 and block-0012 hunks, not a real inversion); block syntax 63; rung reconciliation 0 unexplained / 0 moved / 0 new; hub churn 0; credit 0 debt; Windows portability / paths / macro-brace / system-headers / tree hygiene clean.

**Gate correction.**  `scripts/gate-gather-mask.sh` became vacuous under the default `MOE_PREFILL_GATHER_STAGE_USED` delegation (the shape read `delegated_from_gather=282` and no `device gather:` lines).  The gate now pins `MOE_PREFILL_GATHER_STAGE_USED=0` on its three arms so it grades the legacy bitmap path; the default delegation arm reads the same text (`160 chars sha=200edcd422c7`) and the pinned arms pass 10/10 (16-word fine-grained bitmap, 141/423 gathers by it).

**Verified (Linux gfx1201 / ROCm 10.2, tree `26c88d9fccdab307fad642c1ef60daaa14900bac`, derived tip `69cb5b593`).**  Whole-set `all` build rc 0; `validate-set.sh` PASS (strict 21/21, tree match); `check-shlib-symbols.sh` 16/16; `check-gen-docs.sh` OK; `check-offline-tests.sh` PASS (4 environment-exempt); canonical `gate-prefill-logits.sh` **0.000000 / 100.000 %**; host-expert prefill-logit point (Flash-Next GSQ-IQ3_XXS, `--lazy-mode on`, `--pin MOE_EXPERT_HEATMAP=load,ROCBLAS_USE_HIPBLASLT=0`, exact-fallback A/B with all four switches off) **0.000000 / 100.000 %** (base PPL 2.8522); full `gate-host-pool.sh` **61/61** (`ref 156 chars sha=83d058e8af9c`, pinlate KLD 0.000000 / 100.000 %); full `gate-moe-residency-repro.sh` PASS (claim 8/8 `86b796d314e3`, rows-host 4/4, pressure/trigger agree, `evictions=9173`, acceptance 0.68836); `gate-gather-mask.sh` **10/10** after the correction; `gate-fusion-alias-copy.sh` PASS; `gate-moe-promise.sh` `seq` PASS (`broken=0 repaired=0 stale=2256`) and its `fault` arm pre-existing intermittent abort reproduced on r598 pre-change (2/3 PASS / 1/3 exit 134 on both r598 and r599); `gate-mwr-exact.sh` PASS; `test-backend-ops -o MUL_MAT_ID` **1793/1793** and `-o MUL_MAT` **3268/3268**.  Coherence Qwen3.5-4B Q8_0 `111 chars sha=7e6229b260f6` (1 GPU and 3-GPU tensor); host-expert Qwen3.6-35B-A3B Q8_0 2-GPU layer and 3-GPU tensor `104 chars sha=6d3d7b1cc2e0` default == all-switches-off.  MTP four-axis Protocol A on Qwen3.6-35B-A3B UD-Q4_K_M 1 GPU (`-n 3000`, `draft-mtp n3`) `none == draft-mtp` all axes (R `9416 9fb18591ceb1` acc 0.80227, P `5678 3a40aac83d3b` acc 0.75637, C `12771 f8763d74aa88` acc 0.88649, K `2173 b99f18798b64` acc 0.98148); `llama-batched-bench -npp 16 -ntg 32 -npl 1,4,8` rc 0 (TG 31.85 / 131.23 / 237.75 t/s); cross-arch carrier builds of tree `26c88d9f` rc 0 on gfx1100 (`fingon`, `test-moe-cache-plan` PASS, coherence 9B `116 chars sha=0fcee4c7c9cb`) and gfx1151 (`halo`, `test-moe-cache-plan` PASS, coherence 4B `111 chars sha=7e6229b260f6`); GPU journal clean since 15:24 (full-journal check still reports the pre-existing 2026-12-20 fault).

**Performance A/B (2-GPU layer host-expert shape: Qwen3.6-35B-A3B Q8_0, `-ncmoe 24 -lme 8`, arena 2048 MiB, `MOE_EXPERT_HEATMAP=load`, `ROCBLAS_USE_HIPBLASLT=0`, `-b 2048 -ub 2048`).**  Medium prompt (`prose-rdna-boosts.txt`, `-c 8192`, `-n 128`, two interleaved rounds): default prompt 1934 / 2011 t/s, gen 29.7 / 33.4 t/s; all-switches-off prompt 1863 / 1958 t/s, gen 32.9 / 34.0 t/s; r598 prompt 1943 / 1961 t/s, gen 33.5 / 33.9 t/s; one text `504 chars sha=a2cdef23588f`.  Long prefill (`long-context-70k.txt`, 58 691 tokens, `-c 65536`, `-n 32`): default prompt 2019.7 / 2018.8 t/s, gen 30.9 / 32.4 t/s; off 1990.3 t/s / 31.5 t/s; r598 1989.6 t/s / 32.3 t/s; one text `143 chars sha=82df396a1b72`; `-lv 4` census non-vacuous (`prefill_stage_used calls=2001, delegated_from_gather=2001`, `prefill_zero_copy_l1=on arena_copies_skipped=2001 zc_hits=2001 materialized=0`, `coalesced prefill reads parallel=on qd=8 ring=32`).  3-GPU tensor split (`-sm tensor`, same model/flags, prose, `-c 8192`, `-n 64`, two interleaved rounds): default vs off identical text `262 chars sha=e9db5cb8db0b`, rates within noise (default 993.5 / 1333.9 t/s prompt, 42.7 / 47.4 t/s gen; off 1041.0 / 1316.3 t/s prompt, 42.4 / 47.5 t/s gen); delegation requires `split_axis < 0`, so tensor-split tables stay on the legacy gather.  The contributor's Windows 11 / ROCm 10.0 arms remain theirs.

**Credit and records.**  `@zhq445078388` register rows in `CONTRIBUTORS.md` (PRs #580, #585, #587); `DIAGNOSTIC.md` §1.2/§1.2.1 rows for the four switches; archived campaigns `archive/work/pr-580-moe-prefill-span-parallel-r599/`, `archive/work/pr-585-moe-prefill-stage-used-zero-copy-l1-r599/`, `archive/work/pr-587-moe-prefill-gather-delegate-r599/` (each with `RESOLUTION.md`), and the stack handover under `archive/work/pr-580-585-587-stack-review-r599/`; `INVARIANTS.md` r599; `WORKLOG.md` 261222.033; release `v20-6a72ead81-r599`.

### 261222.031 amendment (r598, contributor PR #590, register @katalystnord): DFlash and DFlash2 cumulative-probability draft cuts (`0013`)

**What it carries.** `common/speculative.cpp` (block `0013`, no block added, renumbered or retired): `LLAMA_DFLASH_P_CUM` (plain DFlash) and `LLAMA_DFLASH2_P_CUM` (DFlash2, greedy drafting only) stop a draft where the running product of its top-k-conditioned top probabilities falls below the threshold (`common_dflash_p_cum`). The plain DFlash factor is `cur_p->data[0].p` after the draft sampler's top-k 10 (the same probability `p_min` reads); the DFlash2 factor is the selector's argmax softmax over its `selector_top_k` 16 candidates, `1 / sum_k exp(s_k - s_max)`; both are documented as a top-k-conditioned heuristic estimate that overstates the chain's acceptance. DFlash2 probabilistic drafting does not apply the cut and logs one notice. Default `0.3` (kill switch `=0`, any value in (0, 1] overrides) on a single device and `-sm layer`; **default `0` under a Meta tensor split** (`-sm tensor` / `-sm relaxed-tensor`, detected from the target model's meta device via `llama_model_get_device` + `ggml_backend_dev_is_meta`) because a variable draft length re-plans the Meta graph every step (`graph reallocs 48/32` against `2/2` cut off; measured -15..-25 % on 2/3-GPU Qwen3.8+DFlash2 and -42 % on 3-GPU Qwen3.6+plain DFlash). The contributor's corrected probability wording and sampling notice are kept.

**Verified (Linux gfx1201 / ROCm 10.2 unless noted, tree `a84b920ef45063157dc4101fa6fb61a766ae144c`, derived tip `68863f0af`).** Whole-set `all` build rc 0; `validate-set.sh` PASS (strict 21/21, tree match, rung 0 unexplained / 0 new detectable envs because the helper takes the name as an argument, closure 3 within ratchet 32, block syntax 63, hub churn 0, credit 0 debt, Windows portability/macro-brace/system-headers/paths/tree-hygiene clean); `check-shlib-symbols.sh` 16/16; `check-gen-docs.sh` OK; `check-offline-tests.sh` PASS (4 environment-exempt); `check-credit.sh` PASS; canonical `gate-prefill-logits.sh` **0.000000 / 100.000 %**; `gate-spec-purity.sh --no-probe --no-four-axis` PASS (q8_0 + bf16 3-device tensor, plain == draft-mtp). Coherence Qwen3.5-4B Q8_0 n24 `111 chars sha=7e6229b260f6` on 1 GPU and 3-GPU `-sm tensor` (and `halo`); `fingon` 9B `116 chars sha=0fcee4c7c9cb`. Text purity: 1-GPU and 3-GPU `-sm tensor` `none == DFlash2 off == DFlash2 default` and `none == plain DFlash off == default` at `n_max 7` (wide `n_max 15` moves text across verify widths as documented, `Greedy-Purity` §63). Throughput (interleaved, 4 prompts × 512 tokens, 1 GPU unless noted): Qwen3.8-27B + DFlash2 `n_max 7` **+5.2 %** mean; Qwen3.6-35B-A3B + DFlash2 **+2.2 %**; Qwen3.6-35B-A3B + plain DFlash **+10.6 %** at `n_max 7` and **+33 %** at `n_max 15`; Glimmer 30B + DFlash2 `n_max 15` **+3.9 %**; gfx1100 (`fingon`) Qwen3.8 + DFlash2 **+9.8..10.2 %**, Qwen3.6 + plain DFlash **+9.8 %** at `n_max 7` / **+55 %** at `n_max 15`; gfx1151 (`halo`) Glimmer + DFlash2 `n_max 7` **+3.0..3.4 %**, Qwen3.6 + plain DFlash **+15.6 %** / **+37.7 %**; 3-GPU `-sm layer` small positive; 3-GPU `-sm tensor` default == cut off (`102.9` vs `102.5 t/s` Qwen3.8 DFlash2, `183.0` vs `183.1 t/s` Qwen3.6 plain DFlash). MTP four-axis Protocol A on Qwen3.6-35B-A3B UD-Q4_K_M 3-GPU `-sm tensor` (`-n 3000`, `draft-mtp n3`): `none == draft-mtp` all axes (R `9006 de3917b3f897` acc 0.77951, P `5899 5ebbf4de141c` 0.76598, C `12865 34decbea5e17` 0.88875, K `2173 b99f18798b64` 0.98148); `llama-batched-bench -npp 16 -ntg 32 -npl 1,4,8` on Qwen3.8-27B Q8_0 3-GPU `-sm tensor` rc 0 (TG 31.85 / 138.17 / 223.69 t/s); cross-arch carrier builds of tree `a84b920e` rc 0 on gfx1100 (`fingon`) and gfx1151 (`halo`); GPU journal clean.

**Credit and records.** `@katalystnord` register row in `CONTRIBUTORS.md` (PR #590); `DIAGNOSTIC.md` §3 rows (`LLAMA_DFLASH_P_CUM` / `LLAMA_DFLASH2_P_CUM`) and `ENVIRONMENT.md` §3 pointer; archived campaign `archive/work/dflash-cum-cut-r593/` (+ `RESOLUTION.md`); `INVARIANTS.md` r598; `benchmarks/2026-12-22-pr590-dflash-cum-cut.md`; release `v20-6a72ead81-r598`.

### 261222.028 amendment (r597, contributor PRs #589 + #576, register @MrLordCat + @katalystnord): ngram-v2 drafter, opt-in deep replay rollback and the test-reference fix (`0000` + `0005` + `0012` + `0014` + `0016` + `0017` + `0019`)

**What it carries.**  PR #589 (test-only, `@katalystnord`) replaces the narrow accepted-prefix reference in `tests/test-recurrent-state-depth.cpp` with a same-width reference (`LLAMA_TEST_RS_EXACT_BAND` default `all`), adds the `LLAMA_TEST_RS_DEPTHS` / `_ROLLBACKS` hooks and the deep sweep (Phase A/B/D/E, including the live-range state save/restore check); `TODO.md` #491's gfx1151 `8,32` band issue is answered by the `all` default and was closed with the maintainer's confirmation (2026-12-22).  PR #576 (`@MrLordCat`/rdna-lab D169 design and code, `@katalystnord` port) adds `--spec-type ngram-v2` (an exact suffix matcher over prompt plus accepted tokens, `--spec-ngram-v2-n-match` 12 / `--spec-ngram-v2-n-max` 63, equal-length agreement stop, re-anchoring with `LLAMA_NGRAM_V2_REANCHOR` default on / `LLAMA_NGRAM_V2_TRACE` diagnostic off), and `LLAMA_NGRAM_V2_REPLAY=1` (default **off**, the maintainer's decision of 2026-12-22): it asks the target for a replay rollback as deep as the longest enabled n-gram draft through `llama_context_params::n_rs_seq_replay`, so a partly accepted long n-gram draft takes the device `seq_rm` instead of the server's host checkpoint.  The deep rollback (> 15) keeps only a verify batch (`llama_rs_replay_keep`), reads the pending inputs from the cache when nothing is stored, and writes saved states in live ranges; a `-sm tensor` meta reader refuses that live-range form (documented in `ENVIRONMENT.md` §3).  **Integration fixes:** the r591 NemoChonk tensor-split hard cap now runs **after** the replay raise, so a `--spec-type ngram-v2`-only run with `LLAMA_NGRAM_V2_REPLAY=1` cannot lift `n_rs_seq` over the 16-segment window (it raises to 63, then caps to 4 and sets `llama_n_rs_seq_draft_cap`); the replay depth is requested before the MoE arena's post-context band clamp, so an active arena can over-provision the context depth while drafts are clamped (memory only, documented).

**Placement.**  No block added, renumbered or retired.  PR #589: block `0000` (the `tests/CMakeLists.txt` comment) and block `0016` (the test file's last toucher).  PR #576 by line ownership/closure: block `0005` (`ggml/src/ggml-cuda/gated_delta_net.cu` comment only); block `0012` (`include/llama.h` `n_rs_seq_replay` field, `src/llama-context.cpp` raise + post-raise NemoChonk cap, `src/llama-memory-recurrent.{cpp,h}` live-range state format + `llama_rs_replay_keep`, `src/models/delta-net-base.cpp` cache-row read); block `0014` (`common/common.h` enum/params, `common/speculative.cpp` ngram-v2 implementation + n-gram clamp, `common/common.cpp` replay-depth request — the ngram-v2 common lines land in the layer that already owns the enum and n-gram clamp lines); block `0016` (test file changes); block `0017` (`common/arg.cpp` options + `docs/speculative.md`); block `0019` (generated `tools/cli/README.md` + `tools/server/README.md`, last official `arg.cpp` block).  Closure stays **3** within ratchet 32 (no new inversion); block syntax **63**; rung reconciliation 0 unexplained / 6 new (2 options + 4 envs); hub-header churn 0 (2 code headers: `common/common.h`, `include/llama.h`); credit 0 debt; Windows portability / paths / macro-brace / system-headers / tree hygiene clean.

**Verified (Linux gfx1201 / ROCm 10.2, tree `eb8ae20d9c8f22cca5c2b41c119cdf35f778a198`, derived tip `05281540c`).**  Whole-set `all` build rc 0; `validate-set.sh` PASS (strict 21/21, tree match); `check-shlib-symbols.sh` 16/16; `check-gen-docs.sh` OK; `check-offline-tests.sh` PASS (4 environment-exempt).  `test-recurrent-state-depth` default **PASS 0** on gfx1201 and **PASS 0** on gfx1100 (`fingon`, Qwen3.8-27B Q5_0) and gfx1151 (`halo`, Qwen3.8-27B Q5_0); deep `LLAMA_TEST_RS_DEPTHS=16,31,63` (Phase E + Phase D state save/restore, state 153.08..367.30 MiB) **PASS 0** on gfx1201, gfx1100 and gfx1151.  Coherence Qwen3.5-4B Q8_0 n24 `111 chars sha=7e6229b260f6` on 1 GPU and 3-GPU `-sm tensor` (and `halo`); `fingon` 27B Q5_0 n24 `109 chars sha=54e07e5a163c`.  Zero-draft replay fix: plain == `LLAMA_NGRAM_V2_REPLAY=1` `992 chars sha=bc6850210532` on 27B reasoning with `-b/-ub 120 --spec-ngram-v2-n-match 256`; `--spec-ngram-v2-n-max 7` + replay on == plain `1736 chars sha=e98b3f0df888` on the e0 prompt at n=512 (default n_max=63 replay off/on move the wide-verify near-tie as documented: `1862 sha=0de29ba872ba` / `1768 sha=78353036f255`); `-lv 4` teardown showed `#gen drafts = 4` accepted 4.  Server: `-np 1` logs `n_rs_seq raised from 0 to 63`; `-np 2` logs the ignored warning and keeps `n_rs_seq = 0`.  NemoChonk 3-GPU `-sm tensor` UD-Q4_K_XL with `--spec-type ngram-v2` + `LLAMA_NGRAM_V2_REPLAY=1`: `n_rs_seq raised 0 -> 63` then `NemoChonk under tensor split: recurrent rollback window 63 -> 4`, final `n_rs_seq = 4`, rc 0.  Canonical `gate-prefill-logits.sh` **0.000000 / 100.000 %**; `gate-state-pipe.sh` PASS; `gate-ckpt-reuse.sh` PASS; `gate-spec-purity.sh --no-probe --no-four-axis` PASS (q8_0/bf16 3-device tensor); `gate-moe-residency-repro.sh --quick --no-faults` PASS (claim 4/4 `86b796d314e3`, rows-host/pressure/trigger agree, `evictions=9235`, acceptance `0.68836`).  MTP four-axis Protocol A on Qwen3.6-35B-A3B UD-Q4_K_M 3-GPU `-sm tensor` (`-n 3000`, `draft-mtp n3`): `none == draft-mtp` on all axes (R `9685 057b4fc0fc3b` acc 0.72718, P `5521 1dc620c6540b` 0.78487, C `12927 376929e0c778` 0.89248, K `2173 b99f18798b64` 0.98148); `llama-batched-bench -npp 16 -ntg 32 -npl 1,4,8` on Qwen3.8-27B Q8_0 rc 0, TG 32.03 / 136.85 / 233.52 t/s.  Cross-arch carrier builds of tree `eb8ae20d9c8f22cca5c2b41c119cdf35f778a198` rc 0 on gfx1100 (`fingon`) and gfx1151 (`halo`); GPU journal clean since 12:30 (the full-journal `check-gpu-faults.sh` still reports the pre-existing 2026-12-20 23:16 fault, unrelated).

**Credit and records.**  `@MrLordCat` (Chris, rdna-lab D169 design/code, MIT) and `@katalystnord` (David, port/fit and #589 test reference) register rows in `CONTRIBUTORS.md`; `third_party/rdna-lab/` (LICENSE sha256 `94f29bbed6a22c35b992c5c6ebf0e7c92f13b836b90f36f461c9cf2f0f1d010d`) and root `NOTICE`; catalogues `ENVIRONMENT.md` §3 (`LLAMA_NGRAM_V2_REPLAY`), `DIAGNOSTIC.md` §3 (`LLAMA_NGRAM_V2_REANCHOR`/`TRACE`) and §9 (`LLAMA_TEST_RS_*`); archived campaigns `archive/work/ngram-v2-replay-r593/` and `archive/work/rs-depth-reference-r593/`; `INVARIANTS.md` r597; `WORKLOG.md` 261222.028; `benchmarks/2026-12-22-pr576-ngram-v2-replay.md`; release `v20-6a72ead81-r597`.

### 261222.026 amendment (r596, contributor PRs #579 + #584, register @zhq445078388): sub-mirror decode/verify device-remap fast path (`GGML_MOE_DEVREMAP_SUBMIRROR`, default ON) and DEDUP wiring on the devremap paths (`0008` + `0012`)

**What it carries.**  `ggml/src/ggml-cuda/moe-expert-cache.cu` and `ggml/src/ggml-cuda/moe-expert-cache-plan.h` hunks folded into blocks `0008` + `0012`; no block added, renumbered or retired.  PR #579 adds **`GGML_MOE_DEVREMAP_SUBMIRROR` (default `1`, kill switch `=0`)**: `devremap_submirror_ok_locked()` extends device remap to sub-mirror tables (neither pinned master nor covering host pool) for single-block decode/verify batches (`n_used * n_tok <= 256`, `t.slots >= n_used * n_tok`).  The sub-mirror map encodes resident L1 slots, live L2 pool slots (`t.slots + ps`, invalidated by `host_pool_t::gen` on every slot mutation) and `-1` miss sentinels; `moe_cache_remap_kernel` sets `MOE_DEVREMAP_MISS_BIT` / `MOE_DEVREMAP_BAD_BIT` in the mapped-host completion word; hits execute with zero sync/upload, valid-id misses repair residency and overwrite `remap_dev` inline from `dr_lag_host` (no D2H ids copy / `hipStreamSynchronize`), and bad/OOB ids or a 5 s timeout fall back to the eager host path.  Mirror tables (`table_cold_ok(t) || t.dr_pool_ok`) take the unchanged asynchronous path.  **The path is not Windows-only**: only the WDDM comm flush and per-ms `hipStreamQuery` re-kick are guarded by `_WIN32`; on Linux a partial host pool (e.g. `-ncmoe 24 -lme 8`) reaches it and the teardown prints `device remap sub-mirror: submirror_hits=... submirror_repairs=... submirror_fallbacks=...`.  PR #584 carries **two** patches: `0001` adds the pointer+length `moe_cache_dedup_ids` overload and wires `MOE_EXPERT_CACHE_DEDUP` (still opt-in default `0`, no new env) into `devremap_prep_locked`'s lag replay; `0002` wires it into `devremap_submirror_miss_repair_locked`.  Only the `access_locked` call list and the dedup accounting change: raw heat accumulation, `decay_call_locked` and the remap output loop are untouched, so outputs are bit-identical and `DEDUP=0` restores the pre-change loops.

**Placement.**  Block `0008` carries the kernel completion-word flags/kernel changes, `host_pool_t::gen` and `table_t` sub-mirror fields, `devremap_submirror_ok_locked`, alloc/reset and miss-repair function, teardown telemetry, and the `plan.h` pointer+length overload hunks.  Block `0012` carries the host-pool `gen` increments whose current lines are block-0012-owned (`pool_reap`, `pool_slot_assign`, `pool_mirror_bulk_fill`, `pool_rerank_from_heat`, `expert_src_done`, `pool_fill_batch`), the `devremap_prep_locked` map/lag-replay changes, the `moe_cache_remap_dev` batch/sub-mirror launch branch and the #584 `devremap_prep_locked` / miss-repair dedup hunks.  Block `0016` only replayed its `dr_last_ids` field hunk with context above the new 0008 fields; its added lines are unchanged.  Closure stays 3 within ratchet 32 (no new inversion); block syntax 63; rung reconciliation 0 unexplained / 4 new (3 `MOE_DEVREMAP_*` defines + `GGML_MOE_DEVREMAP_SUBMIRROR` env); hub-header churn 0; credit 0 debt; Windows portability/paths/macro-brace/system-headers/tree-hygiene clean.

**Verified (Linux gfx1201 / ROCm 10.2, tree `8bc179090863b24c9587c5b43caec30d347f0ad6`, derived tip `582a894aa`).**  Whole-set `all` build rc 0; `test-moe-cache-plan` 19/19 Release (`-DNDEBUG`); `test-backend-ops -o MUL_MAT_ID` **1793/1793** and `MOE_EXPERT_CACHE_SELFTEST=1 -o ADD` **180/180**; `validate-set.sh` PASS (strict 21/21, tree match); `check-shlib-symbols.sh` 16/16; `check-gen-docs.sh` OK; `check-credit.sh` PASS.  Coherence Qwen3.5-4B Q8_0 `111 chars sha=7e6229b260f6` on 1 GPU and 3-GPU `-sm tensor`.  MoE coherence Qwen3.6-35B-A3B Q8_0 (`-ncmoe 24 -lme 8`, 1 GPU `-sm layer` and 3 GPU `-sm tensor`) `271 chars sha=8d733a56c740` across default / `GGML_MOE_DEVREMAP_SUBMIRROR=0` / `MOE_EXPERT_CACHE_DEDUP=1`; `-lv 4` default teardown `submirror_hits=3902 submirror_repairs=847 submirror_fallbacks=0 (hit=82.16%, sync_free=100.00%, timeouts=0, enabled=1)`, `DEDUP=1` `decode_dedup=on (raw=46296 uniq=42213 skipped=8.8%)`.  Canonical `gate-prefill-logits.sh` **0.000000 / 100.000 %**.  Full `gate-host-pool.sh` **61/61** (`ref 156 chars sha=83d058e8af9c`, pinlate KLD 0.000000 / 100.000 %).  Full `gate-moe-residency-repro.sh` PASS (claim 8/8 `86b796d314e3`, rows-host 4/4, pressure/trigger agree, `evictions=9230`, acceptance `0.68836`).  `gate-gather-mask.sh` **10/10**; `gate-fusion-alias-copy.sh` PASS.  `gate-moe-promise.sh`: **seq arm PASS** (`broken=0 repaired=0 stale=2256`); its `fault` arm (`MOE_EXPERT_TAKEOVER_FAULT=1` on an identity arena) aborts identically on the r595 tree (`6447e2998`) and on this tree (pre-existing, unrelated to the devremap lines; recorded in the work log).  MTP four-axis Protocol A on Qwen3.6-35B-A3B UD-Q4_K_M 1 GPU (`-n 3000`, `draft-mtp n3`) `none == draft-mtp` on all four axes (R `9416 chars 9fb18591ceb1` acc 0.80227, P `5678 chars 3a40aac83d3b` 0.75637, C `12771 chars f8763d74aa88` 0.88649, K `2173 chars b99f18798b64` 0.98148; MTP 1.87x / 1.75x / 2.00x / 2.15x plain).  `llama-batched-bench -npp 16 -ntg 32 -npl 1,4,8` on Qwen3.8-27B Q8_0 (`q8_0` KV) rc 0, TG 19.07 / 71.39 / 130.00 t/s.  Cross-arch carrier builds of tree `8bc179090863b24c9587c5b43caec30d347f0ad6` rc 0 on gfx1100 (`fingon`) and gfx1151 (`halo`), `test-moe-cache-plan` PASS on both, coherence `fingon` 9B `116 chars sha=0fcee4c7c9cb` and `halo` 4B `111 chars sha=7e6229b260f6`; GPU journal clean since 10:20.

**Credit and records.**  @zhq445078388 (`yikuaier <445078388@qq.com>`, PRs #579 + #584) register row in `CONTRIBUTORS.md`; docs `DIAGNOSTIC.md` §1.2 (`GGML_MOE_DEVREMAP_SUBMIRROR`, `MOE_EXPERT_CACHE_DEDUP`), `ENVIRONMENT.md` §1.2 (`MOE_EXPERT_CACHE_DEDUP`); archived campaigns `archive/work/moe-submirror-devremap-fastpath-r576/` and `archive/work/moe-submirror-decode-dedup-synergy-r578/`; `INVARIANTS.md` r596; `WORKLOG.md` 261222.026/.027; release `v20-6a72ead81-r596`.

### 261222.024 amendment (r595, contributor PR #602, register @zhq445078388): L1 marginal-mass MoE slot sizing default ON and eager decode routing-ID dedup opt-in (`0008` + `0012`)

**What it carries.**  `ggml/src/ggml-cuda/moe-expert-cache-plan.h` (pure-C++ greedy planner), `tests/test-moe-cache-plan.cpp` + its `tests/CMakeLists.txt` line, and `ggml/src/ggml-cuda/moe-expert-cache.cu` hunks (blocks `0008`/`0012`, no block added or renumbered).  `MOE_EXPERT_CACHE_SIZING` is the default-on per-layer L1 arena slot planner from the decode heat prior (`moe_cache_sizing_default = true`, kill switch `=0` restores uniform): deterministic greedy marginal prior mass per slot byte, uniform per-layer gate/up/down and multi-device split slot counts, decode/verify representability floor, uniform fallback with no prior / fewer than 2 layers / infeasible floors; covers initial sizing and the movable-boundary slab steady re-arm, with a shadow `SIZING=0` slot/settle/availability state and the slab re-arm shortfall scaled across all stood-down layer targets (fixing the cold-read starvation where layer 47 collapsed 192 -> 4 slots).  `MOE_EXPERT_CACHE_DEDUP` stays opt-in default `0`: collapses `n_used * n_tok` routing ids in eager `moe_cache_update_host` to first-appearance unique ids before `access_locked` (the full `used` vector still drives the heat counters); `devremap_prep_locked` lag-replay is not deduplicated (follow-up #584).  The `-lv 4` teardown prints `L1 sizing=marginal|uniform` and `decode_dedup=on/off (raw/uniq/skipped)`.

**Placement.**  Block `0008` carries the new header, test, CMake entry and 12 `moe-expert-cache.cu` hunks (initial sizing, shadow state, settle/re-arm helpers, report census); block `0012` carries the 6 hunks whose context lines are block-0012-owned (`parse_env`, `settle_decide_locked`, `moe_cache_rearm`, `moe_cache_update_host`).  No block created, renumbered or retired.  Closure 3 within ratchet 32 (unchanged); block syntax 63; rung reconciliation 0 unexplained / 1 new; hub-header churn 0; credit 0 debt; Windows portability/macro-brace/system-header/paths/tree-hygiene clean.

**Verified (Linux gfx1201 / ROCm 10.2, tree `3f87478df95b8fa1e4265e3eb6f436e7264d0300`, derived tip `6447e2998`).**  Whole-set `all` build rc 0; `test-moe-cache-plan` 19/19 Release (`-DNDEBUG`); `validate-set.sh` PASS (strict 21/21, tree match); `check-shlib-symbols.sh` 16/16; `check-gen-docs.sh` OK; `check-credit.sh` PASS; coherence Qwen3.5-4B Q8_0 `111 chars sha=7e6229b260f6` on 1 GPU and 3-GPU `-sm tensor`; MoE coherence Qwen3.6-35B-A3B Q8_0 (`-ncmoe 24 -lme 8`, 1 GPU `-sm layer` and 3 GPU `-sm tensor`) `323 chars sha=6936fdf8f74d` across default / `MOE_EXPERT_CACHE_SIZING=0` / `MOE_EXPERT_CACHE_DEDUP=1`; canonical `gate-prefill-logits.sh` **0.000000 / 100.000 %**; full `gate-host-pool.sh` **61/61** (`ref 156 chars sha=83d058e8af9c`, pinlate KLD 0.000000 / 100.000 %); full `gate-moe-residency-repro.sh` PASS (claim 8/8 `86b796d314e3`, rows-host 4/4, pressure/trigger agree, `evictions=9067`, acceptance `0.68836`); MTP four-axis Protocol A on Qwen3.6-35B-A3B UD-Q4_K_M 1 GPU (`-n 3000`, `draft-mtp n3`) `none == draft-mtp` on all four axes (R `8701 chars 53d9ec81af61`, P `6013 chars e55df13b4a87`, C `12785 chars b814b5809b16`, K `2167 chars 5ebd156073f6`; acceptance `0.71774 / 0.77441 / 0.86998 / 0.99462`; MTP 1.71x / 1.78x / 1.97x / 2.16x plain); `llama-batched-bench -npp 16 -ntg 32 -npl 1,4,8` on Qwen3.8-27B Q8_0 (`q8_0` KV) rc 0, TG 18.95 / 71.57 / 129.78 t/s.  Cross-arch carrier builds of tree `3f87478df95b8fa1e4265e3eb6f436e7264d0300` rc 0 on gfx1100 (`fingon`) and gfx1151 (`halo`), `test-moe-cache-plan` PASS on both, coherence `fingon` 9B `116 chars sha=0fcee4c7c9cb` and `halo` 4B `111 chars sha=7e6229b260f6`; GPU journal clean since 09:39.

**Credit and records.**  @zhq445078388 (`yikuaier <445078388@qq.com>`, PR #602) register row in `CONTRIBUTORS.md`; docs `DIAGNOSTIC.md` §1.2 (`MOE_EXPERT_CACHE_SIZING`, `MOE_EXPERT_CACHE_DEDUP` pointer), `ENVIRONMENT.md` §1.2 (`MOE_EXPERT_CACHE_SLOTS` note, `MOE_EXPERT_CACHE_DEDUP`); archived campaign `archive/work/moe-l1-marginal-sizing-and-decode-dedup-r589/`; `INVARIANTS.md` r595; `WORKLOG.md` 261222.024; release `v20-6a72ead81-r595`.

### 261222.019 amendment (r594, GitHub issue #605, upstream PR #35314, registers @KI3P and @DanoPTT): the small-K mul_mat path covers NemoChonk's remaining hyper-connection products (`0003`)

**What it carries.**  `ggml/src/ggml-cuda/mm-small-k.cu` and `mm-small-k.cuh` (block `0003`, the rung that owns
`mm.cu`'s dispatch and the r591 tiny-K F32 arm): the upstream small-K `MUL_MAT` kernel for 2-D products with a tiny
inner dimension (`K <= 8`, at most 16 rows in `src0`, F32/F16/BF16 weights, F32 activations and output, contiguous K,
strided rows/columns allowed), one thread per output column.  `mm.cu` includes the header and calls the small-K path
after `ggml_cuda_mul_mat_tiny_k()` and before `ggml_cuda_mul_mat_cublas()`, under `GGML_CUDA_TINY_K_MM == 1` (mode
`0` restores cuBLAS for both paths, mode `2` stays the tiny-K bit-verify instrument).  `tests/test-backend-ops/gemm.cpp`
gains the upstream eval matrix (K in {1,2,3,5,8}, M in {1,3,16}, F32/F16/BF16, limits, strided view, weight scales),
the issue #605 wide-N read/mix/write cases at N = 6291456 and the NemoChonk perf shapes.

**Why.**  ROCm's rocBLAS leaves part of the output unwritten (and still returns success) when a gfx12 GEMM exceeds
65536 workgroups (`ROCm/rocm-libraries#14983`).  At 2048 tokens NemoChonk's `hc_*` products have N = 3072*2048 =
6291456.  The r591 tiny-K F32 arm already covered the F32 read and write shapes, but the BF16 mix shape (some quants
carry BF16 `hc_*` weights) fell through to `cublasSgemm` and with `ROCBLAS_USE_HIPBLASLT=0` failed the op matrix
(NMSE 2.0007 against the 5e-4 limit on the 2048-token shape).  The small-K path takes F32/F16/BF16 weights with
K <= 8 and M <= 16 before cuBLAS/rocBLAS, so the shape class no longer depends on the hipBLASLt workaround.

**Placement.**  Block `0003` only; no block added, renumbered or retired; no new env knob.  The two new files and the
`mm.cu` dispatch hook plus `tests/test-backend-ops/gemm.cpp` cases are all block `0003` lines.  Closure 3 within
ratchet 32, block syntax 63, rung reconciliation 0 unexplained / 2 new (the two new files), hub-header churn 0.

**Verified (Linux gfx1201 / ROCm 10.2, tree `214c8860def24c9cecad7f71194b4ddc725faa3b`, derived tip `50d9d8055`).**
Whole-set `all` build rc 0; `validate-set.sh` PASS; `check-shlib-symbols.sh` 16/16.  Reporter shape
(`ROCBLAS_USE_HIPBLASLT=0`): pre-fix mix BF16 `MUL_MAT` failed NMSE 2.0007; post-fix the issue read/mix/write test
file at N = 6291456 passes 3/3 under `=0`, and `test-backend-ops test -o MUL_MAT -b ROCm0` reads 3267/3268 under
`=0` (the one failure is the pre-existing wide f16 K=32, n=2105344 case, outside small-K and passing with `=1` as
issue #605 notes).  Coherence Qwen3.5-4B Q8_0 `111 chars sha=7e6229b260f6`; canonical `gate-prefill-logits.sh`
0.000017 / 99.922 %; GPU journal clean.

**Credit and records.**  @KI3P (upstream PR #35314, commit co-author Aman Gupta) and @DanoPTT (issue #605 report)
rows in `CONTRIBUTORS.md`; block `0003` commit message r594 paragraph; `benchmarks/2026-12-22-issue-605-small-k.md`;
`INVARIANTS.md` r594; `WORKLOG.md` 261222.019.  Release `v20-6a72ead81-r594` (tree
`214c8860def24c9cecad7f71194b4ddc725faa3b`, derived tip `50d9d8055`).

### 261222.009 amendment (r592, GitHub issue #603, @katalystnord): the KV stage's first fill can no longer run inside a graph capture (`0016`)

**What it carries.**  `ggml/src/ggml-cuda/ggml-cuda.cu`, `ggml/src/ggml-cuda/fattn.cu` and `ggml/src/ggml-cuda/fattn.cuh`
(block `0016`, the rung owning the graph-capture compatibility code; rebased onto r591's tree).
`ggml_cuda_kv_stage_graphs_declined()` used to flip only at the end of the first fill, and `graph_reused` skipped
`ggml_cuda_graph_check_compability()`, so a decode/verify graph first seen while the spill boundary was still 0 and
captured after the slide created the ring ran its first fill inside the capture.  `ggml_cuda_kv_stage_ring_resize()` does
`cudaDeviceSynchronize()`, `ggml_cuda_device_malloc()` and `cudaFree()`, and a dirty mirror refresh synchronises and
copies synchronously: illegal in a capture, which failed the allocation (`the KV stage ring cannot allocate 16.00 MiB`)
and invalidated the capture on the reporter's RX 9070 (`operation failed due to a previous error during capture`).  The
fix: (1) `ggml_cuda_kv_stage_graph_would_stage()` declines capture ahead of the first fill for a graph whose
`FLASH_ATTN_EXT` node would enter the stage on a live ring, using `ggml_cuda_flash_attn_ext_stage_eligible()` (`fattn.cu`)
to mirror the launcher's MMA family, native-width band, native-capable K/V and compiled-pair predicates; (2)
`ggml_cuda_graph_kv_stage_declines()` is evaluated on the `graph_reused` path too; (3) `ggml_cuda_kv_stage_begin()` /
`ggml_cuda_kv_stage_fill()` refuse a capture and latch `g_kv_stage_capture_hit`, so the next `graph_compute` runs direct.
The check is skipped when `g_kv_stage_any` is false or a fill has completed, so non-windowed and post-first-fill paths
pay nothing; a no-spill windowed run keeps its capture/replay census unchanged.

**Placement.**  Block `0016` only; no block added, renumbered or retired; no new env knob.  Closure 3 within ratchet 32,
block syntax 63, rung reconciliation 0 unexplained / 0 new vs v20-6a72ead81-r591, hub-header churn 0 (the declaration
lives in `fattn.cuh`, not a hub header).

**Verified (Linux gfx1201 / ROCm 10.2, tree `95406a8cf31e0ece3912127f07a806b54a41866f`, derived tip `7ff751287`).**
Whole-set `all` build rc 0; `validate-set.sh` PASS; `check-shlib-symbols.sh` 16/16; `check-gen-docs.sh` OK.  Reporter
shape (Qwen3.8-27B GSQ-RCO-IQ3_S-mtp, `--kv-window 12288`, q8_0 K/V, MTP n-max 4, 64 greedy tokens,
`ROCBLAS_USE_HIPBLASLT=0`): 16 139-token arm pre-fix r590 72.95 t/s and wrong text (`437db28b47e597a3`) vs r592 75.99 t/s
and the stage-off text (`471e297ac15797a9`, stage off 77.07 t/s); deep 41 222-token arm 71.55 t/s (stage off 56.17,
+27 %); no-spill 13 562-token arm 100.81 t/s, text `5567f64e08e1d8d7` and graph census `direct=68 replay=75 capture=4
properties_changed=2`.  `gate-kv-residency.sh --window-only` PASS (stage `sref == shsa == ship 865b41ce941e`, staged N>0,
faults 0, HSA engine 0x2; window `be904e86f248`); `gate-graph-replay-width.sh` PASS (w16 1200 tokens 669.4 t/s
aggregate, w8 0 captures 9..16, `d16 == d8` `30cf5875d710`, pre-fill 21/0).  **Owed / not measured here:** the reporter's
own RX 9070 abort (the pre-fix binary still completed under `gpu-ballast --leave-free 16` on this driver) and the
gfx1100/gfx1151 arms; the fix uses the launcher's own predicates and is architecture-independent.

**Credit and records.**  @katalystnord (issue #603) register row in `CONTRIBUTORS.md`; block 0016 commit message r592
paragraph; `benchmarks/2026-12-22-kv-stage-capture-graphs.md`; `INVARIANTS.md` r592; `WORKLOG.md` 261222.009.  Release
`v20-6a72ead81-r592` (tree `95406a8cf31e0ece3912127f07a806b54a41866f`, derived tip `7ff751287`).

### 261222.007 amendment (r591, contributor PR #601, register @briansp2020): NemoChonk `-sm tensor` + RDNA4 decode folds (`0000` + `0003` + `0005` + `0006` + `0007` + `0010` + `0011` + `0012` + `0016`)

**What it carries.**  The net of the 11-patch PR #601 series + the collaborative review fix batch (26 files, +1789/-37), folded into the existing layers with no block added, renumbered or retired: `0000` (`ggml-ext.h` split-hint declarations, `ggml.c` hint implementation, `ggml-backend-meta.cpp` split-axis CONCAT + split hints, `ggml-backend.cpp` scheduler tiny-K token count); `0003` (`mm.cu`/`mm.cuh` tiny-K F32 matmul dispatch/verify kernel and `mmvf.cu` RDNA4 8-block dispatch pad); `0005` (`unary.cu` GDN tail/front kernels, `mmvq.cu`/`.cuh` GDN direct epi type/row-concat cat); `0006` (`unary.cu`/`.cuh` FFN activation kernel, `mmvq.cu`/`.cuh` `glu_q8_1_mmid_ok`, `mmvq-moe.cu` RDNA4 reduction rows-per-block); `0007` (`unary.cu`/`.cuh` GDN kernel TU and declarations, where `gdn_ng_sq` lives); `0010` (`mm.cu`/`mm.cuh` HC write kernel, `nemochonk.cpp` HC write operand order); `0011` (`norm.cu`/`.cuh` HC read/write-read RMS norm + Q8_1 kernel, `mmvq.cu` conflict-free row-concat elision); `0012` (`gdn-conv.cu`/`.cuh` GDN claim fix, `llama-arch.cpp` HIP sm-tensor gate, `llama-context.cpp` rollback clamp/draft-cap definition, `llama-cparams.h`, `llama-ext.h`, `llama-model.cpp` NemoChonk split policy, `delta-net-base.cpp`/`nemochonk.cpp` split hints); `0016` (`ggml-cuda-try-fuse.cu` all NemoChonk/HC/FFN matchers and dispatcher hooks, `ggml-cuda.cu` graph token count + graph-optimize alloc deps, `server-context.cpp` draft cap).  **Placement was adjusted from the review's suggested mapping only where line ownership and `check-block-closure.py` required it**: the try-fuse TU's last official toucher is `0016`; `gdn-conv.cu` needs `gdn_conv_norm_pair` (`0012`); the row-concat elision uses `ggml_cuda_convert_lookup` (`0011`); `unary.cu` GDN kernels need `gdn_ng_sq` (`0007`); the HC norm matcher needs `norm_q8_1_match`/`norm_q8_1_ranges_ok` (`0011`); `ggml_cuda_graph_n_tokens`/graph-optimize lines are `0016` lines.  Block boundaries unchanged; closure stays 3 within ratchet (no new inversion), block syntax 63, rung reconciliation 0 unexplained / 22 new, hub churn 0 (`mm.cuh` code only; `ggml.h`/`llama.h` unchanged).

**Knobs and docs.**  Fourteen new variables are catalogued in `ENVIRONMENT.md` §64 / `DIAGNOSTIC.md` §64; default-on folds are RDNA4/HIP gated with per-site kill switches, exit censuses are gated behind `GGML_CUDA_GDN_EPI_LOG` (verify mode 2 still reports), and `ggml_set_split_hint`/`ggml_get_split_hint` plus `llama_n_rs_seq_draft_cap` live in the narrow headers.

**Verified (final tree `684c9009e93a15bfbb02af804057cadb9f427edb`, gfx1201 / ROCm 10.2).**  `scripts/gate-nemochonk-tensor-split.sh` (gate 74) **PASS 16/16** with GPU-journal clean: 3-device UD-Q8_K_XL `-sm tensor` plain == MTP-3 text `7237543b6dda`, n-max 6 clamps `6 -> 4`, `test-llama-archs -a nemochonk` 5/5, `test-backend-meta-plan` 32/32; 2-device UD-Q4_K_XL all nine fold censuses fire, default == all-off text `7237543b6dda`, MTP-3 default/all-off `7c30b7613866`, `GGML_CUDA_NC_GDN_VERIFY=0` drops the verify-width lines, default stderr clean.  `gate-grid-stall-pad.sh` PASS (pad-on/off texts `b065f37593b3` / `4ac3a523160f`), `gate-mwr-exact.sh` PASS (census 163/163/0, default==unfused `b3a7772c21b4`; its stale `BEFORE_HASH` `7bc800478d8e` re-baselined to `175fec3fe943` with stock r590 reading the same text on both arms), `gate-prefill-logits.sh` 0.000000 / 100.000 %, coherence Qwen3.5-4B Q8_0 `7e6229b260f6` (1 and 3 GPU), whole-set `all` build rc 0, `check-shlib-symbols.sh` 16/16, `check-gen-docs.sh` OK, `check-offline-tests.sh` PASS, `validate-set.sh` PASS (strict 21/21, tree match), `build-containers.sh --check-module --force` covers all 11 arches.

**Credit.**  @briansp2020 row in `CONTRIBUTORS.md` (`register`); `WORKLOG.md` 261222.007; `INVARIANTS.md` r591; `benchmarks/2026-12-22-pr601-nemochonk.md`; campaign archived at `archive/work/nemochonk-tensor-split/`.

### 261221.037 amendment (r589, contributor PR #588, register @zhq445078388): shared per-device bounce ring, portable cross-device span ring and live pinned-tier census (`0012`)

**What it carries.**  `ggml/src/ggml-cuda/moe-expert-cache.cu` (block `0012`, last toucher of the host-pool ring lines).  (1) `MOE_HOST_POOL_SHARED_BOUNCE` (default `1`, `=0` restores the per-table rings) replaces the one grow-only pinned bounce ring per table with ONE bounded ring per device shared across every table on it: `bounce_ring_t` is bound in `bounce_acquire`; entries are sized to the device's largest pageable stride; a drained entry is reused, a too-small idle entry is regrown, and a full ring waits on its oldest fitting entry; `MOE_HOST_POOL_BOUNCE_SLOTS` (tuning, default 32, `ENVIRONMENT.md` §1.2.1) caps the ring.  (2) `MOE_HOST_POOL_SHARED_SPAN_RING` (default `1`, `=0` restores per-device rings) makes the coalesced span ring ONE `cudaHostAllocPortable` ring for all devices, with a lazily created event per device (`span_buf_bind_ev`) and a hand-over drain on the previous owner device, pre-sized in `span_buf_ensure` to the largest eligible table chunk (`+ 2 * align`) so a rising table size does not re-pin the ring mid-run.  (3) `g_pinned_tier_bytes` is now **live held** bytes: `pinned_tier_release()` subtracts a freed bounce/span entry on a regrow and at teardown (the host pool is still freed only at model teardown), and the report reads `pinned tier: X MiB held`; always-on exit census lines print the bounce ring (`shared/per-table entries, live MiB, reuses, waits, regrows`) and the span ring (`entries, pinned MiB, cross-device hand-overs`).  The PR's "subtraction leak" wording is corrected: the old monotone cumulative counter was deliberate, not a leak; the live figure is now accurate.

**Placement.**  Block `0012` only; no block added, renumbered or retired.  The submission named block `0008`, but its patch does not apply at the `0008` rung (blocks after it, chiefly `0012`, rewrote these lines); it applies cleanly at `0012` and `0013`-`0300` replay with no conflicts.  Closure 3 within ratchet 32 (unchanged); block syntax 63; rung reconciliation 0 unexplained / 3 new env vars (`MOE_HOST_POOL_SHARED_BOUNCE`, `MOE_HOST_POOL_BOUNCE_SLOTS`, `MOE_HOST_POOL_SHARED_SPAN_RING`); hub churn 0.

**Verified (Linux gfx1201 / ROCm 10.2, tree `02583055faddabba762c6cfd6025ef18a80206bc`).**  Whole-set `all` build rc 0; `validate-set.sh` PASS; `check-shlib-symbols.sh` 16/16; `check-gen-docs.sh` OK; `check-offline-tests.sh` PASS (4 environment-exempt); `gate-optional-build.sh` SKIP (0 optional); GPU journal clean.  Bit-identical greedy text ON vs OFF on every arm.  Qwen3.6-35B-A3B Q4_K_M (`-ncmoe 32 -lme 4`, 2 GiB arena): bounce ring `192.3 -> 7.4 MiB` (317 -> 9 entries), pinned tier `4702.6 -> 4515.8 MiB` (`-185 MiB`), prompt `1615-1628 -> 1656-1690 t/s`, generation `52.2-53.1 -> 56.2-57.0 t/s`, text `588 chars sha=03dbf8ec17b8`; with `MOE_HOST_POOL_STAGE_SPAN=0` bounce `991.0 -> 26.2 MiB` (32 entries, 41 waits) and the same text.  Qwen3.5-122B-A10B UD-Q4_K_XL (`-ncmoe 48 -lme 4`: bounce `1322.6 -> 22.1 MiB`, pinned tier `6515.3 -> 5217.3 MiB`, `-1.27 GiB`), text `558 chars sha=fe50cb709b03`, generation `6.2 -> 8.5 t/s`; the span ring is unchanged on one device (`32 entries, 1260.5 MiB`).  Stress arms `BOUNCE_SLOTS=1` (0.8 MiB, 3540 reuses, 2835 waits 145 ms), `PIN_FAULT=late` and `STAGE_SPAN=0` all read the same `03dbf8ec17b8`.  Coherence: Qwen3.5-4B `111 chars sha=7e6229b260f6`, Qwen3.8-27B UD-Q4_K_XL `116 chars sha=e4d13878fef4` (both == r588), 35B-A3B host-expert `150 chars sha=4ac3a523160f`.  `gate-prefill-logits.sh` canonical PASS **mean KLD 0.000017 / same-top-p 99.922 %**; `gate-host-expert-text.sh --quick` PASS 2/2 `334 chars sha=bd6b7b26eac9`; `gate-host-pool.sh` **60/60** (Flash-Next GSQ-IQ3_XXS; its `pinlate` checks updated for the shared ring's zero-FAILED-fill latch shape: latch line + `8341` pre-latch pool fills + shared-ring reuse + identical text); `gate-host-read-transport.sh` **30/30 PASS** (default model, `NGEN=200`) with the updated `pinned tier: X MiB held` assertion.  **Owed / not measured here:** Linux multi-device use of the shared span ring (this box has one R9700 plus the filtered iGPU; the cross-device hand-over is the contributor's 2x R9700 Windows arm and code review), and the contributor's Windows runtime arms remain theirs.  `scripts/gate-host-pool.sh` gained the shared-ring `pinlate` acceptance; `scripts/gate-host-read-transport.sh` regex updated to `held`; `DIAGNOSTIC.md` §1.2.1 has the two kill switches, `ENVIRONMENT.md` §1.2.1 the `_BOUNCE_SLOTS` tuning row.

**Credit and records.**  @zhq445078388 (`yikuaier <445078388@qq.com>`) register row in `CONTRIBUTORS.md`; archived submission `archive/work/moe-host-pool-shared-bounce-span-ring-r588/`; measurement record `benchmarks/2026-12-21-pr588-shared-bounce-span-ring.md`; `INVARIANTS.md` r589; `WORKLOG.md` 261221.037/.038.  Release `v20-6a72ead81-r589` (tree `02583055faddabba762c6cfd6025ef18a80206bc`, derived tip `9bb833378`).

### 261221.035 amendment (r588, RDNA3/RDNA3_5 FA head-256 WMMA non-causality fix, block `0000`): mask-selected scalar VKQ diagonal path + permanent `test-fa-causal`

**What it carries.**  `ggml/src/ggml-cuda/fattn-mma-f16.cuh` (`0000`, `#if defined(RDNA3)` only): when a warp's staged mask tile leaves any key pair half-visible (one of the two keys masked, `<= -1e30`) for a query column of that warp's tile, its VKQ for the iteration runs an out-of-line scalar helper (`flash_attn_ext_f16_vkq_scalar_h2` with `__hfma2`, `_f` with `fmaf`; probabilities staged as a half tile after `tile_mask`, shared-memory sizing `nbytes_shared_prob` added) instead of the f16-accumulator WMMA; full-live and fully-dead iterations keep WMMA and the existing dead-row V-zeroing stays.  The decision reads the **mask**, never the softmax probabilities: a probability-based test made the 8-token warp tile's arithmetic depend on another query column's underflowed half-weight (gfx1100/gfx1151 model probe widths `>= 32` changed rows from `8*floor((n-1)/8)` when only the last token changed).  Adds `tests/test-fa-causal.cpp` (model-free single-op causal row-independence for head 256/128, widths 10/16/32, plus an underflow path-flip case; skips without GPU/IGPU) and its `tests/CMakeLists.txt` `llama_build_and_test` line.  No new env knob; `__noinline__` keeps the code-size cost ~68 MB rather than the inlined +285 MB.  Arithmetic on the partially masked diagonal iteration differs from the old WMMA path (scalar half2/fp32 accumulation); full-live blocks are unchanged.

**Placement.**  Block `0000` only (its lines own `fattn-mma-f16.cuh`, `tests/CMakeLists.txt` and the new test); no block added or renumbered.  Rebased onto the r587 release chain (`ec4b49712c86…`, r587 tree); fold tree `af68f2fc7ec2830421549b21eae6431437dbd6d5`, derived tip `a45d6d954`.  Closure 3 within ratchet 32; block syntax 63; rung reconciliation 0 unexplained; new file only.

**Verified.**  `fingon` gfx1100 (Qwen3.8-27B GSQ-RCO IQ3_S) and `halo` gfx1151 (Qwen3.8-27B UD-Q4_K_XL): extended `LLAMA_TEST_RS_PROBE=1` widths 2..64 clean 63/63 on both (repeat 0); standalone repro rows 0..8 bit-identical; `test-fa-causal` PASS (pre-fix fails head-256 nt10/16/32 and head-128 nt10/16; old probability-based build fails the underflow case rows 24..30); `test-backend-ops -o FLASH_ATTN_EXT` 7967/7967 on both; prefill-logit KLD vs pre-fix (`--chunks 40`, pin `ROCBLAS_USE_HIPBLASLT=0`) 0.000544 / 99.049 % (gfx1100) and 0.000581 / 98.922 % (gfx1151) PASS; `test-recurrent-state-depth` gfx1100 default + `EXACT_BAND=all` and gfx1151 `EXACT_BAND=all` total failures 0 (gfx1151 default still has the 7 pre-existing #589 reference-band failures `n_rs_seq=1..7 rollback=n_rs_seq`, max diff 0.149-0.164, unchanged pre/post and unrelated to FA); gfx1100 `llama-bench` (`ROCBLAS_USE_HIPBLASLT=0`, `-r 2`) pp512/2048/32768 fixed 1193.4/1182.7/991.5 t/s against tile 1182.5/1160.2/862.2 (+15.0 % WMMA at pp32768) and pre-fix 1202.2/1198.4/1032.9 (~-4 % diagonal cost at depth).  Local gfx1201: `test-fa-causal` PASS, probe 2..64 clean.  Delivery checks on a temporary manifest (r587 base): `validate-set.sh` PASS (strict 21/21, tree `af68f2fc7ec2…`, closure within ratchet, rung 0 unexplained, hub churn 0, credit OK), `check-shlib-symbols.sh` 16/16, `check-gen-docs.sh` OK, `check-offline-tests.sh` PASS, `check-windows-paths.sh` safe.  **Release:** `release.json` records `v20-6a72ead81-r588` (tree `af68f2fc7ec2830421549b21eae6431437dbd6d5`, derived tip `a45d6d954`); gfx1151 default reference-band issue filed as `TODO.md` #491.  Release actions: `WORKLOG.md` 261221.036.

### 261221.019 amendment (r586, PR #573 patch 0002 only, register @zhq445078388): Windows MoE heat-map persistence (`0012`)

**What it carries.**  `ggml/src/ggml-cuda/moe-expert-cache.cu` (block `0012`): the persisted MoE expert heat map now loads and saves on Windows.  The `_WIN32` fences around the `mht1` records, `heat_map_save_locked`, `heat_map_load_locked` and `heat_map_open_locked` are removed; `heat_file_readonly` / `heat_file_write_atomic` keep the POSIX staged write (`tmp` -> `fsync` -> `rename`) and add the Win32 atomic contract (`GetFileAttributesA`; `CreateFileA` -> `WriteFile` -> `FlushFileBuffers` -> `MoveFileExA(MOVEFILE_REPLACE_EXISTING + MOVEFILE_WRITE_THROUGH)`); `heat_map_open_locked` handles Windows path separators and exposes `MOE_EXPERT_HEATMAP_WIN32` (default `1`) and the explicit `MOE_EXPERT_HEATMAP_DIR` path.  Windows has no cache-directory fallback when the model directory is unwritable.  **Not taken:** the PR's `parse_env` hunk flipping the Windows `MOE_EXPERT_SEED` default from `eager` to `lazy`; the default stays `eager` on every platform (the maintainer's decision: opting into the heat map includes eager seeding; disable the heat map or set `MOE_EXPERT_SEED=lazy`/`auto` explicitly).  Patch 0001 of PR #573 (L1 marginal-mass sizing and decode/MTP dedup) is NOT in this delivery and remains for separate resubmission.

**Placement.**  Block `0012` only (last toucher of the heat-map save/load/open lines).  No block added or renumbered; closure 3 within ratchet 32; block syntax 63; `check-rung-file-sets.py` 0 unexplained / 0 new.

**Verified.**  Linux gfx1201/ROCm 10.2 (tree `31de09c32e4d041e8395a8c5c64d2e4c9a50531d`): whole-set `all` build rc 0; `validate-set.sh` PASS (strict 21/21, rung 0, closure within ratchet, hub churn 0, credit OK); `check-shlib-symbols.sh` 16/16; `check-gen-docs.sh` OK; `gate-optional-build.sh` SKIP (0 optional); `build-containers.sh --check-module --force` covers all 11 arches; coherence Qwen3.5-4B Q8_0 1 GPU `111 chars sha=7e6229b260f6`; canonical `gate-prefill-logits.sh` 0.000000 / 100.000 %; `gate-host-pool.sh` 61/61; `gate-moe-residency-repro.sh` PASS (8/8 `86b796d314e3` + controls); Linux heat-map save/load roundtrip (72 entries written, 72 loaded, identical text `47 chars sha=49bf8044ec4b`); `check-windows-portability.sh` and `check-windows-paths.sh` clean; GPU journal clean.  Windows runtime/build arms remain the contributor's (their Windows 11 + R9700 validation is on PR #573).

**Credit:** @zhq445078388 (`yikuaier <445078388@qq.com>`, PR #573 patch 0002) for the Windows heat-map persistence; register row in `CONTRIBUTORS.md`; archived submission under `archive/work/win32-moe-heatmap-persistence-r586/`.

### 261221.017 amendment (r585, PR #572 Windows validation follow-up, register @zhq445078388): Win32 DirectIO reader fixes and warning-free rung stubs (`0000` + `0012`)

**What it carries.**  (1) `tests/CMakeLists.txt` (`0000`): `test-lazy-reader` moves under the existing `if (NOT WIN32 OR NOT BUILD_SHARED_LIBS)` guard (internal-symbol test; `llama_lazy_reader` is not `LLAMA_API`).  (2) `src/llama-lazy-reader.cpp` (`0012`): `win_read_at()` creates a per-call manual-reset event for its `OVERLAPPED` (shared overlapped handles with `hEvent == NULL` race across gather threads), breaks on a near-EOF short read (`got < chunk`), and `read_direct()` on POSIX breaks once `got >= need` or on a short read (`r < req`); `VirtualLock` first raises the process working-set minimum via `GetProcessWorkingSetSize`/`SetProcessWorkingSetSize` (the `llama-mmap.cpp` retry pattern); `win_open()` adds `FILE_FLAG_RANDOM_ACCESS`; an owned Windows `cfg.fd` is stored in `fd_buf` and closed by `close_fds()` with `_close()` (`win_owns_handles` stays false for borrowed `_get_osfhandle` handles).  (3) `tests/test-lazy-reader.cpp` (`0012`): the direct case asserts `fallbacks() == 0` and `unbuffered()` after the near-EOF row (the pre-fix Linux reader silently fell back at row 9999).  (4) The intermediate rung stubs for `common-rdna-dev.cuh`, `fattn-rdna.cuh`, `gated_delta_net_chunked_bf16.cu`, `ggml-cuda-instrument.cuh`, `fattn-tile-gqa6-fold.cuh` and `src/llama-kv-region.cpp` no longer carry a trailing blank line that later blocks remove, so every patch applies with zero `git am` `new blank line at EOF` warnings.

**Placement.**  No block added or renumbered; tip tree unchanged at `dcb0a85849f99618bbb7260b30459cad55c05a2f`, derived tip `287fb4495`.  `check-rung-file-sets` 0 unexplained / 0 new; block closure 3 within ratchet 32; block syntax 63.

**Verified.**  Linux gfx1201/ROCm 10.2: `test-lazy-reader` PASS with the no-fallback assertion; whole-set `all` build rc 0; `validate-set.sh` PASS (strict 21/21, zero `git am` whitespace warnings); `check-shlib-symbols.sh` 16/16; `check-gen-docs.sh` OK; `gate-optional-build.sh` SKIP (0 optional); `build-containers.sh --check-module --force` covers all 11 arches; coherence 4B Q8_0 `111 chars sha=7e6229b260f6`; `gate-prefill-logits.sh` 0.000000 / 100.000 %; GPU journal clean; gfx1100 (`fingon`) and gfx1151 (`halo`) carrier builds rc 0 + `test-lazy-reader` PASS.  The `_WIN32` branch parses under `-D_WIN32 -U__linux__ -fms-extensions -fdeclspec -fsyntax-only` (rc 0, 0 diagnostics); the contributor's Windows 11 + R9700 arms remain theirs.

**Credit:** @zhq445078388 (`yikuaier <445078388@qq.com>`, PR #572 / r583 Windows validation review) for the five findings; register row in `CONTRIBUTORS.md`.

### 261221.015 amendment (r584, issue #592, @ozrix84): restore RDNA few-row WMMA for the 9..16-column class, fix iSWA derived-mask reuse and dense pair-fusion bypass (`0003` + `0007` + `0012`)

**What it carries.**  (1) Block `0007` restores upstream's RDNA few-row WMMA device code, launchers and quantizer layout in `ggml/src/ggml-cuda/mmq-few.cu` and `quantize.cu`/`quantize.cuh`, with the selector window clamped to **9..16 columns** (`min_ncols = max(9, range.x)`): W=1..8 remains the single MMVQ family (`GREEDY-PURITY.md` invariant 1) and W=16 draft/verify takes `mul_mat_q_few_wmma`.  The retired `GGML_CUDA_MMQ_FEW_WMMA` stays unread.  (2) Block `0003` makes `ggml_cuda_mul_mat_q_pair_try_fuse()` decline when either dense node is claimed by `ggml_cuda_should_use_mmq_few()` (include from `mmq-few.cuh`), so the Q/K/V and ffn gate/up pair fusion no longer bypasses few-row WMMA and falls through to plain MMQ at W=16.  (3) Block `0012` fixes `llm_graph_input_kq_derived::can_reuse()` (`src/llama-graph.cpp/.h`) to resolve iSWA, hybrid-iSWA and DSA-iSWA wrappers through the recorded subcache (MAIN/BASE/SWA), restoring graph reuse on the reporter's iSWA target and DFlash draft (`graphs reused = 1` -> 8/8 short, 150/160 long) with identical greedy text.

**Placement.**  No block added or renumbered.  The line ownership was re-derived on the amended chain with `scripts/recut-chain.py` (`--temp-owner` mapped `src/llama-graph.{cpp,h}` to `0012`, `mmq-few.cu`/`quantize.{cu,cuh}` to `0007`, `mmq.cu` to `0003`); the re-cut tip tree matches the working tree `c66b4121efffc0724ba2bbae68e40d321e570e42`.  Two ownership-reconciliation rows were appended to `FILE-SET-RETIREMENTS.tsv` for the r583 -> r584 transition (`GGML_CUDA_ALLREDUCE` base-unchanged line attribution, `topk-moe.cu` block 0004 shrinkage); final content is unchanged.

**Verified.**  gfx1201/ROCm 10.2: `test-logits-width-probe` PASS worst maxdiff 0 on Glimmer Q4_K_XL P=256 and Qwen3.8-27B Q4_K_M P=512 (flat+boundary, W=1..8); `test-backend-ops test -o MUL_MAT` Q4_K/Q5_K/Q6_K/IQ4_NL 484/484; same-seed greedy text identical to base on Glimmer target plain and `draft-dflash2 n_max 15` (`sha256 14b7cfe8...`, 235 chars) and on Qwen3.8-27B Q4_K_M (`59ae16a5...`); canonical `gate-prefill-logits.sh` 0.000000 / 100.000 %; `gate-spec-purity.sh --no-probe --no-four-axis` PASS (q8_0 and bf16 3-device tensor); `validate-set.sh` PASS (strict 21/21, tree `c66b4121...`, closure within ratchet, hub churn 0); target `llama-bench -p 16` 342.8 -> 362.1 t/s (base 368.3); reporter quick decode 41-52 -> 68 t/s vs base 68.7.  gfx1100 (`fingon`) and gfx1151 (`halo`) remote builds + width-probe/coherence arms recorded in `WORKLOG.md` 261221.015/.016.

**Credit:** @ozrix84 reported issue #592 with the model/drafter pair and `graphs reused = 1` signal; register row in `CONTRIBUTORS.md`.

### 261221.012 amendment (r583, issues #595 + #596, @PavelStoyan0v): RDNA4 head-128 GQA-16 prefill WMMA path and RDNA4 IQ3_S MMVQ LDS grid + dequantize-once (`0004` + `0007` + `0012` + `0014` + `0016`)

**What it carries.**  Issue #595 adds an RDNA4 head-128 GQA-16 WMMA path with `ncols2 = 16` (folds the 16 query heads per KV head into one KV pass) for the four K/V pairs `f16-f16`, `q8_0-q8_0`, `q4_0-q4_0`, `q8_0-q4_0`.  **Fixed from the submission:** it is **prefill-only** (`Q > 8`): the submitted decode/verify arm measured slower than the existing tile/band dispatch on gfx1201 (e.g. q8_0 kv=2048/32768 nb=1: 33.0/100.2 us against 11.3/80.6 us) and its per-width `ncols1` (1/2/4) with query-width-dependent stream-k tile counts broke the `GREEDY-PURITY.md` §36 width-purity contract; decode/verify is therefore untouched.  `GGML_HIP_FA_GQA16_WMMA` is `auto` (default: `q8_0-q8_0` only, where pp512/pp2048 measured ~+0.3-0.4 %, kernel +0.3-0.9 %), `1` forces the other three pairs, `0` disables it.  The generator (`generate_cu_files.py`) now emits the 128/128 `ncols2=16` cases for those four pairs (all three `ncols1` the runtime branches reference), the 12 instance files carry the case, and `fattn.cu` gains the policy helpers, `ncols2_max` arm, `case 16:` dispatch and the prefill gate.  Issue #596 adds the RDNA4 IQ3_S MMVQ fast path in `mmvq-ksplit-body.inc`: cooperatively stage `iq3s_grid[512]` into 2 KiB LDS once per workgroup and hoist `block_iq3_s` unpacking (`qs`, `qh`, `signs`, `scales`, `d`, grid lookups) outside the `ncols_dst` column loop for both primary and fused `gate` matrices.  Arithmetic is unchanged and same-seed greedy text is identical (`163 chars sha=e3cacbbc5036` on Qwen3.8-27B UD-IQ3_S); measured gfx1201 Qwen3.8-27B UD-IQ3_S pp1 +12 %, pp8 +44 % (verify width), pp2048 flat, tg128 +0.7 %.

**Block placement (no new/renumbered block).**  `attention.cpp` + the 12 instance files + generator in `0004`/`0014`; `fusion.cpp` + `fused gate` tests in `0007`; `mmvq-ksplit-body.inc` (IQ3_S fast path) in `0012` (the current last-toucher of the file; the file is created by `0007`); `fattn.cu` dispatch in `0016` (the current last-toucher of every hunk context).  Test coverage: `FLASH_ATTN_EXT` head-128 GQA-16 cases across decode/verify widths and prefill on f16/q8_0/q4_0, plus `MUL_MAT_FUSION` IQ3_S decode/verify-width fused-gate cases; `MUL_MAT`/`MUL_MAT_ID` IQ3_S remain 61/61 and 27/27.

**Evidence and boundary.**  gfx1201/ROCm 10.2: `test-backend-ops` head-128 GQA-16 `FLASH_ATTN_EXT` 24/24 with default and with `GGML_HIP_FA_GQA16_WMMA=1`; IQ3_S `MUL_MAT` 61/61, `MUL_MAT_ID` 27/27, `MUL_MAT_FUSION` 13/13; `validate-set.sh` PASS (strict 21/21, tree `e8b1862381ebce8365e5ed7c783f55545df4c259`, rung 0, closure within ratchet, hub churn 0); canonical prefill-logit unchanged; no RDNA3/RDNA3_5 code path changes (`#if defined(RDNA4)` on the IQ3_S fast path; the GQA-16 dispatch is RDNA4-only).  The reporter's standalone patches are credited in `CONTRIBUTORS.md` (`register`).

### 261221.011 amendment (r582, issue #591, @noctrex): the windowed-run `LLAMA_LOAD_ANON_MLOCK` implication is Linux-only and an unavailable anon staging arm falls back instead of aborting (`0000` + `0014`)

**What it carries.**  `src/llama-model-loader.cpp` (`0000`) adds `llama_load_anon_supported()` (`__linux__`), decides the arm's availability once per `load_all_data()` before the async upload ring is declined, logs one WARN when a requested/explicit arm is unavailable off Linux, and makes a failed `llama_load_anon_alloc()` (mmap/`MAP_FAILED` or non-Linux `nullptr`) log one WARN and fall through to the normal `read_buf` staging buffer in the same tensor iteration instead of throwing `failed to allocate a N-byte anon staging buffer`.  `common/common.cpp` (`0014`) now sets the windowed-run `LLAMA_LOAD_ANON_MLOCK=1` implication only under `__linux__`; an explicit `LLAMA_LOAD_ANON_MLOCK=0/1` keeps its meaning, and off Linux an explicit `1` reaches the loader's warning/fallback.  The Linux windowed non-mapped path is unchanged (the arm runs, the ring is dropped, the same staging path serves).  Also corrects the r421 attribution drift: the loader arm is block `0000` (`src/llama-model-loader.cpp`) and the windowed-run implication is block `0014` (`common/common.cpp`), not block `0012`.

**Why.**  GitHub issue #591 (Windows 11 HIP/ROCm source build, `--kv-window 16384` via `LLAMA_ARG_KV_WINDOW`): the window implication set `LLAMA_LOAD_ANON_MLOCK=1` regardless of host, the arm's allocator is `__linux__`-only and returned `nullptr` on Windows, the ring was declined because the env asked for the arm, and the staged non-mapped branch threw at load.  `LLAMA_LOAD_ANON_MLOCK=0` was the workaround.  Docs rows (`ENVIRONMENT.md` §17.0, `DIAGNOSTIC.md` §17.0) now state the Linux-only scope and the fallback.

**Verified.**  Linux gfx1201/ROCm 10.2: the four windowed non-mapped/pre-fix-path shapes exercised with a temporary availability/alloc failure build (fallback WARN + normal staging + coherent text), then the shipped tree rebuilt; `validate-set.sh` PASS (strict 21/21, tree `9a48ab081d3190fce5a9f6051a01c158b4b87565`, rung 0 unexplained/new, closure within ratchet, hub churn 0); no kernel or arithmetic change, so coherence and prefill-logit unchanged.  Windows compile/run remains the reporter's arm (no Windows runner here); the change's Windows branch is a compile-time `false` availability plus the shared fallback.

**Credit:** @noctrex (George, issue #591: the failure chain, the Linux-only allocator diagnosis and the fallback-to-`read_buf` fix suggestion).

### 261221.008 amendment (r581, load/lazy mode unification; PR #572 credit @zhq445078388): one transport axis (`--load-mode`), one lazy-policy axis (`--lazy-mode off|auto|on`), one capacity axis (`--lazy-size`), one row-granular PLE manager

**What landed.** Replaces the old page-arena `llama_lazy_reader`, the `llama-loader-mlock.cpp` `mlock`/`mlockr` pin path, `LLAMA_LAZY_BUF_MB` and `LLAMA_LAZY_MLOCK_RESERVE_MIB` with one unified row-granular PLE manager (`src/llama-lazy-reader.{h,cpp}`): bounded page-rounded pool (`--lazy-size N` MiB / `LLAMA_LAZY_SIZE_MIB`, 0 = unbounded), `auto` cutoff `--lazy-threshold` (4096 MiB default / `LLAMA_LAZY_THRESHOLD_MIB`), clock-LRU slots + open-addressed index with tombstone reclamation/rehash, persistent I/O workers, dual-priority prefetch, one-chunk lookahead (`llama_model_prefetch_ple` / `llama_context_prefetch_ple`, `LLAMA_PLE_NOPREFETCH`), recoverable I/O/OOM returns instead of aborts, per-row pinning/gather thread ceiling, `--load-mode` as the sole transport authority (`dio` unbuffered; every other mode buffered page-cache reads; unbounded mapped uses the model mapping), fit/cap acceptance resolved once before the fit pass (`plan_budget` / `resolve_cap`), a hard single-marked-table guard with once-per-model accounting, `loader_use_mmap` synced on both mutation paths, Win32 DirectIO open/runtime fallback and short-EOF handling (PR #572 engine + mapping release), qwen4exp/common/server prefetch-history parity, and expanded portable `test-lazy-reader`/`test-llama-archs` coverage.  `--lazy-mode mlock`/`mlockr` are removed outright (invalid values, no shim).

**Narrowed decisions (maintainer-approved).** The design's shared multi-table pool wording is narrowed to a hard single-marked-table guard + once-per-model accounting (qwen4exp marks one table today); `--load-mode auto` in the manager is narrowed to buffered page-cache reads / mapped unbounded (`dio` is the explicit unbuffered arm; the CUDA host-pool module's adaptive ladder is unchanged).

**Block placement.** No new or renumbered block (maintainer-approved Option A): line ownership is re-derived by `scripts/recut-chain.py` into the existing layer blocks — `0012` carries the unified manager/loader/model/API/tests and the qwen4exp/common caller changes land in their owning layers; CLI options/docs in `0017` and the generated docs in `0019` per the last-`arg.cpp` rule; server prefetch in `0016`; GTT sync in `0015`; `FILE-SET-RETIREMENTS.tsv` records the retired `src/llama-loader-mlock.cpp`, `LLAMA_LAZY_MLOCK_RESERVE_MIB`, `LLAMA_LAZY_BUF_MB`, `LLAMA_LAZY_READER_POSIX` and the re-cut ownership rows.

**Verified.** Linux gfx1201/ROCm 10.2 validation in `archive/work/load-lazy-mode-unification/README.md` (all `off`/`auto`/`auto-below`/`on`/bounded/dio/buffered arms on Qwen4 35B-A3B Q8_0 and Qwen3.8 Flash-Next IQ3_XXS, long eviction/prefetch-drop and cap-decline arms: one text hash per model, 0 fallbacks/errors), plus `validate-set.sh`, `check-gen-docs.sh`, `check-windows-portability.sh`, `check-offline-tests.sh`, `gate-ple-advise-once.sh`, the lazy-mode gate, `gate-prefill-logits.sh`, and `check-shlib-symbols.sh` on both configuration shapes.  Windows DirectIO compile/run and the contributor's Windows 11 + R9700 arms remain contributor/hardware-owned and are not claimed as run here.

**Credit:** @zhq445078388 (`yikuaier <445078388@qq.com>`, PR #572) for the Win32 DirectIO engine and mapping release; register row in `CONTRIBUTORS.md`.

### 261219.028 amendment (r578, contributor PR #574, register @katalystnord): a shared compute pool's child re-reserves when another user shrinks the buffers (`0000`)

**What it carries.**  `ggml/src/ggml-alloc.c`: `ggml_gallocr_needs_realloc()` now also checks that every buffer chunk is at least the allocator's recorded layout size (`ggml_dyn_tallocr_max_size(galloc->buf_tallocs[i], c) > ggml_vbuffer_chunk_size(galloc->buffers[i], c)` forces a re-reserve).  A child of a shared compute-buffer pool (`ggml_gallocr_new_child`) can otherwise keep a valid layout over non-NULL buffers whose chunk shrank when the parent ran the post-prefill `ggml_gallocr_drop_buffers()` and re-reserved a narrower layout for itself; the child then reused offsets past the chunk end and tripped `ggml_backend_tensor_alloc()`'s bounds assert.  No kernel, dispatch, option, environment variable or arithmetic change.

**Block placement.**  The submission named block `0000`; the change lands there (`ggml_gallocr_needs_realloc()` and `tests/test-alloc.cpp` are block-`0000` lines).  The fold adds the regression test `test_sched_share_buffers_parent_shrink` in `tests/test-alloc.cpp`: a parent drop and smaller re-reserve, then the child rebuilding its unchanged 64 B graph.  On the pre-fix r577 tree it aborts at `ggml_backend_tensor_alloc()`'s bounds assert (the reported class); with the guard it re-reserves and passes.  No block added or renumbered; closure 0; block syntax 66 == ratchet; rung reconciliation 0 unexplained / 0 new.

**Accuracy note.**  The PR's diagnosis and fix are accurate.  Its verification table's parenthetical that `--spec-draft-n-max 7` makes "the drop never fires" is imprecise: the post-prefill drop does fire at `n_max 7` (the r577 Qwen3.6-35B-A3B + DFlash2 arm logged drop/re-arm attempts), but the target's post-drop reservation still holds the child's layout at that width; the crash needs the re-reserved pool to be smaller than the child's recorded layout, which the new unit case pins independently of drafter width.

**Verified.**  Linux gfx1201/ROCm 10.2: whole-set `all` build rc 0; `validate-set.sh` PASS (strict 21/21, tree `a3a3593e124d`, closure 0, syntax 66, rung 0 unexplained/new, credit OK, hub-header churn 0); `check-gen-docs.sh` OK; `check-shlib-symbols.sh` 16/16; `check-offline-tests.sh` PASS (4 environment-exempt; `test-alloc` 40/40 including the new case); `gate-glu-inplace.sh` PASS (test-alloc 40/40, non-vacuity fails with `GGML_GLU_INPLACE=0`, saving 149.60 MiB, dense/moe text identical); coherence Qwen3.5-4B Q8_0 seed 42 n24 `111 chars sha=7e6229b260f6`; canonical `gate-prefill-logits.sh` PASS `0.000017 / 99.922 %`; GPU journal clean; gfx1100 (`fingon`) and gfx1151 (`halo`) applied tree `a3a3593e124d`, built `all` rc 0, ran `test-alloc` rc 0 and read coherent greedy text.  The contributor's own server arm (Qwen3.6-35B-A3B UD-Q4_K_M + z-lab DFlash Q4_K_M on one RX 9070) remains theirs (`archive/work/shared-pool-realloc-r573/`).

**Credit:** @katalystnord (`David <david@katalystnord.com>`, PR #574).

### 261219.026 amendment (r577, issue #578): retired `q4_1`/`q5_0` fallback warnings name `iq4_nl`/`q5_1`; the types are not restored (`0004` + `0010` + `0012`)

**What it carries.**  The `no FlashAttention ... kernel compiled ... Add "T-T" to GGML_CUDA_FA_QUANTS to compile it` warnings in `fattn-tile.cu` (block `0004`), the MMA path in `fattn.cu` (block `0010`) and the vec path in `fattn.cu` (block `0012`) now detect the retired K/V types `q4_1`/`q5_0` and say so, naming `iq4_nl` (for `q4_1`) and `q5_1` (for `q5_0`) instead of suggesting a configure-time option that r443 made a configure error.  Missing-pair warnings for the compiled types still name `GGML_CUDA_FA_QUANTS`.  No kernel, dispatch, default pair or env variable changes.

**Decision.**  Issue #578 asked to restore the native `q4_1-q4_1` vec instance and add it to the default `GGML_CUDA_FA_QUANTS` for a Muse Glimmer recipe suggestion tied to still-open upstream PR #35154.  No model requires `q4_1`/`q5_0`; `iq4_nl` is already native and in the default seven-pair set, 10 % smaller than `q4_1` and 34 % lower KLD at 16k depth, and measured faster at depth on Muse Glimmer 30B (`benchmarks/2026-12-19-issue-578-retired-kv-types.md`); `q5_1` dominates `q5_0`.  r433's retirement decision stands, and the r443 instance/files retirement stays.

**Verified.**  See `WORKLOG.md` 261219.026.

### 261219.023 amendment (r576, contributor PR #577, register @zhq445078388): host-pool slots must drain every device's event before a reclaim or rerank overwrites them (`0008` + `0012`)

**What it carries.**  `ggml/src/ggml-cuda/moe-expert-cache.cu`: `expert_src_done()` records one `slot_ev` per `(slot, device)` for every H2D read of a pool slot, and `pool_slot_event()` reuses that event object.  `pool_reap_locked()` already waited for all devices' events before freeing a state-2 slot, but the saturated-pool duplicate-reclaim scan in `access_locked()` checked neither `slot_state` nor `slot_ev` before issuing the async D2H overwrite of `pool->base + s2 * host_bytes` and recording a new event -- racing an in-flight H2D on another stream/device (or overwriting a state-0/state-2 slot) -- and the sibling live-slot free loop in `pool_rerank_from_heat_locked()` freed state-1 slots without checking whether their recorded events had drained.  The fold factors `pool_slot_drained_locked()` out of `pool_reap_locked()` (non-blocking per-device query, clears the sticky CUDA/HIP error after each query), guards the saturated duplicate scan with `slot_state[s2] == 1` and a drain check (declining through the existing `g_sink_decl_noslot++`), and guards the rerank free loop with the drain check.  No environment variable, knob or policy change.

**Block placement.**  The submission named block `0008`; by current line ownership the helper insertion (hunk 1) applies at block `0008`, while the `pool_reap_locked` loop rewrite and the `pool_rerank_from_heat_locked` / `access_locked` hunks (hunks 2-4) have block-`0012`-owned context and apply only at block `0012` (the block-`0008` rung refuses them).  Closure stays 0 (later block calls earlier helper); block syntax stays 66 == ratchet; rung reconciliation 0 unexplained / 0 new.  No block added or renumbered.

**Trailing newline cleanup.**  The same re-cut strips the trailing blank line at EOF that `git apply --whitespace=error` flagged in blocks `0000`/`0001`/`0003`/`0007`/`0012`/`0016`; every regenerated patch now applies with `--whitespace=error` clean.  The only non-PR source deltas are the last blank line removed from `ggml-cuda-instrument.cuh` and `rope.cuh`.

**Verified.**  Linux gfx1201/ROCm 10.2: whole-set `all` build rc 0; `validate-set.sh` PASS (strict 21/21, tree `3e5e9be40a16`, closure 0, syntax 66, rung 0 unexplained/new); `check-gen-docs.sh` OK; `check-shlib-symbols.sh` 16/16; `test-backend-ops -o MUL_MAT_ID` 1617/1617; `gate-prefill-logits.sh` PASS 0.000017 / 99.922 %; `gate-host-expert-text.sh --quick` PASS 2/2 `337 chars sha=bed4f0c88454`; `gate-host-pool.sh` 61/61 (ref `83d058e8af9c`, tsplit `e8e834bc572a`, KLD 0.000000 / 100.000 %); `gate-stage-keepup.sh` PASS A-G (text `bfe4242c6a53`, layer `4c86f56df048`, in-place `e2dde701fc04`); non-vacuity on Qwen4-35B-A3B UD-Q4_K_M 1 GPU (`--cpu-moe -lme 8 --moe-cache-mib 4096 -c 8192`): r575 base `sink reclaimed 822` -> folded tree `0`, `declined no-free-slot 155 -> 632`, one greedy text `595 chars sha=8c1775c5843b`; GPU journal clean; gfx1100 (`fingon`) and gfx1151 (`halo`) remote builds rc 0 on the same tree `3e5e9be40a16`.  The contributor's Windows 11 / 2x R9700 arms remain theirs (`archive/work/fix-moe-sink-reclaim-slot-ev-drain-r574/`).

**Credit:** @zhq445078388 (`yikuaier <445078388@qq.com>`, PR #577).

### 261219.021 amendment (r575, contributor PR #568, register @zhq445078388): `moe_cache_stage_table` orders the copy stream on all pooled paths and keeps the async PRS upload source alive (`0012`)

**What it carries.**  `moe_cache_stage_table` had two hazards on the pooled host-expert paths (`ggml/src/ggml-cuda/moe-expert-cache.cu`, block `0012`):

* **`B4a` / `B4b` missing cross-stream ordering.**  The pooled hybrid branch and the pooled two-tier branch read `t.arena` (and the pinned pool's mapped alias, which `pool_sink` D2H demotions write on the compute stream) on `copy_stream` without ever recording/ waiting on `order_event`.  Only the pinned-master branch did the `g_write_seq`-gated ordering, so a decode admission/demotion between prefill ubatches could race the staging copy.  The fold hoists the `g_write_seq` snapshot and factors `ensure_ordered()` (device-bounds checked, `ordered_valid[]` + `ordered_seq[]` under `g_mutex`, error-safe) and calls it before the hybrid arena kernel (when `n_arena > 0`), before the two-tier per-expert loop/batch kernel (after `stage_span_fill`'s H2D issues) and in the pinned branch.
* **`D-STACK` stack-local async H2D source.**  The pooled hybrid branch passed `prs_new.data()` (a stack `std::vector` destroyed on return) to `cudaMemcpyAsync(t.prs_dev, ...)`; it now uploads from the persistent `t.prs_host`, matching the two-tier/pinned branches.  The dead `n_arena == 0` PRS upload + no-op kernel launch is skipped (host runs already covered every expert).

**Block placement.**  The submission named `0008` + `0012`; the fold lands entirely in block `0012`, where the pooled staging branches live (the r574 block-`0016` `t.prs_gen = g_write_seq.load()` lines inside this function are superseded by the hoisted `seq` and drop from block `0016`).  No block added or renumbered; closure stays 0; syntax stays 66 == ratchet; rung reconciliation 0 unexplained / 0 new.

**Verified.**  Linux gfx1201/ROCm 10.2: whole-set `all` build rc 0; `validate-set.sh` PASS (strict 21/21, tree `113879973a68`, closure 0, syntax 66, rung 0 unexplained/new); `check-gen-docs.sh` OK; `check-shlib-symbols.sh` 16/16; `test-backend-ops -o MUL_MAT_ID` 1617/1617; `test-arg-parser` OK; `gate-prefill-logits.sh` PASS 0.000017 / 99.922 %; `gate-host-expert-text.sh --quick` PASS 2/2 `337 chars sha=bed4f0c88454`; `gate-host-pool.sh` 61/61 (ref `83d058e8af9c`, tsplit `e8e834bc572a`); `gate-stage-keepup.sh` PASS A-G (A/B/C text `bfe4242c6a53`, layer `4c86f56df048`, in-place `e2dde701fc04`); GPU journal clean over the run window; gfx1100 (`fingon`) and gfx1151 (`halo`) remote builds rc 0 on the same tree `113879973a68`.  The contributor's Windows 11 / 2x R9700 arms remain theirs (`archive/work/fix-moe-stage-table-stream-order-and-stack-dma-r565/`).

**Credit:** @zhq445078388 (`yikuaier <445078388@qq.com>`, PR #568).

### 261219.019 amendment (r574, contributor PR #567, register @zhq445078388): MoE expert-cache take-over repair promises across shrink, release, Meta subgraphs and fused lanes (`0000` + `0012` + `0016`)

**What it carries.**  Six broken-promise hazards around `moe_cache_take_over` are closed: `B1` `stand_down_table_locked` erased the active `taken_cpy` alias (the repair could not find the table) -- the alias is preserved and `moe_cache_repair_copy` falls back to scanning `g_tables` by `(device, taken_cpy)`; `B2` `moe_cache_release_arena` set `g_enabled = false` so the consumer/fusion hooks skipped the outstanding promise -- every `taken_cpy` mutation now funnels through `set_taken_cpy_locked` with an atomic `g_pending_promises` (`moe_cache_has_pending_promises()`), and `repair_copy`/`fusion_serve`/`ggml_cuda_mul_mat_id` check pending promises rather than `g_enabled`; `B3` `moe_cache_pass_end` cleared every promise on the device when Meta `-sm tensor` child subgraph 0 finished, dropping promises still needed by subgraphs `i >= 1` -- `moe_cache_pass_end(device, cgraph)` now clears only promises referenced by `cgraph` nodes and `ggml_backend_cuda_graph_compute` passes its `cgraph` through the scope guard; `C-W1` `ggml_cuda_mul_mat_id_weighted_down_try_fuse` (RDNA3_5) now stands down while promises are pending; `C-GTT` `moe_cache_repair_copy` takes a `device_guard`, resolves the existing pool / `expert_host_src` + `copy_slot_from_src` (+ `expert_src_done(..., retire=false)`) and falls back to a pageable 1-D/per-row `copy_slot_pageable` when the pinned tier refuses; `C-MIXED` fused lanes probe via `moe_cache_get_table_locked(..., consume_promise=false)` and `moe_cache_redirect_fused` consumes both lane promises atomically under one lock, so a MIXED stand-down keeps the per-op chain's promise.  `MOE_EXPERT_TAKEOVER_FAULT` gains `2|shrink` and `3|release`, and `MOE_EXPERT_CACHE_SELFTEST=1` now runs the old fill/byte-verify plus deterministic B1/B2/B3 GPU sub-tests at init (only on a clean cache).  The fold also fixes `moe_cache_release_arena`'s missing `arena_bytes_delta` resident-accounting update (exposed by the B2 selftest) and keeps the selftest from touching a live table set.

**Block placement.**  The submission named `0000` (mm/mmvq), `0001`+`0008`+`0012` (`moe-expert-cache.{h,cu}`) and `0016` (`ggml-cuda.cu`).  The fold lands in `0000` (`mm.cu` repair guard outside `moe_cache_enabled()`, `mmvq.cu` pending-promise stand-down, and the `moe_cache_has_pending_promises()` declaration the block-`0000` callers need), `0012` (`moe-expert-cache.cu` promise funnel/repair/fusion/Meta-scoped pass-end/selftest plus the `moe_cache_pass_end` declaration), and `0016` (`ggml-cuda.cu` pass guard carrying `cgraph`).  Closure stays 0; block syntax stays 66 == ratchet; rung reconciliation 0 new, 1 new env (`MOE_EXPERT_CACHE_SELFTEST`).

**Verified.**  Linux gfx1201/ROCm 10.2: whole-set `all` build rc 0; `validate-set.sh` PASS; `check-gen-docs.sh` OK; `check-shlib-symbols.sh` 16/16; `MOE_EXPERT_CACHE_SELFTEST=1` PASS (`B1=PASS B2=PASS B3=PASS`, exit census `tables=0 resident=0.0 MiB`); `gate-moe-promise.sh` PASS (`seq` `broken=0 repaired=0 stale=2256`, `fault` `broken=240 repaired=240` one text `c16ca3874bc2`); `gate-prefill-logits.sh` PASS 0.000017 / 99.922 %; `gate-host-expert-text.sh --quick` PASS 2/2 `337 chars sha=bed4f0c88454`; `gate-host-pool.sh` 61/61; `gate-moe-residency-repro.sh` PASS (8/8 `86b796d314e3`, rows-host 4/4, controls agree); `gate-meta-slot.sh` PASS (fused/chain/plain 568 `50ef4385ff0b`, role control diverges); `test-backend-ops -o MUL_MAT_ID` 1617/1617; `test-arg-parser` OK; GPU journal clean; gfx1100/gfx1151 remote builds + selftest PASS + 35B-A3B `TAKEOVER_FAULT=0/2/3` one text `86b7f9b5aa80`.  `TAKEOVER_FAULT=2|3` on the 3-GPU `-sm tensor` shape read the same 595-char text `c16ca3874bc2` with `broken=repaired>0`.  The contributor's Windows 11 / 2x R9700 arms remain theirs (`archive/work/fix-moe-cache-takeover-repair-promises-r565/`).

**Credit:** @zhq445078388 (`yikuaier <445078388@qq.com>`, PR #567).

### 261219.017 amendment (r573, contributor PR #566, register @zhq445078388): H2D stage ring-slot tail padding and zeroing (`0000` + `0001` + `0007` + `0012` + `0016`)

**What it carries.**  A staged quantized device slice whose `ne[0] % MATRIX_ROW_PADDING != 0` (e.g. Flash-Next `ffn_down_exps`, `ne[0] = 640` split 256/384 under 2-device `-sm tensor`) has a target-device allocation larger than `ggml_nbytes`; the H2D ring slot and the scheduler's packed pipeline entries must hold that padded size and zero its tail.  The fold adds `ggml_backend_meta_stage_tensor_alloc_size()` and `sched_stage_tensor_alloc_size()` (query the target device buffer type's `get_alloc_size`, never the host source buffer), threads `tail_zero = alloc_bytes - copy_bytes` through `stage_upload` / `stage_gather` and the Meta `stage_chunk`, and enqueues `cudaMemsetAsync(dst + payload, 0, tail_zero, copy_stream)` strictly before the done event on every fill path (cache, pageable, plain H2D, pinned 2-D, 2-D compaction).  `H2D_STAGE_TAIL_RESERVE` in `common-context.cuh` and the slab transport unit headroom in `llama-context.cpp` rise from 512 B to 2048 B (max row pad + 256 B packing alignment + `h2d_stage_buffer`'s internal slack).  This closes the stale-tail read under `moe_cache_pass_view` (`src0c.buffer = nullptr` skips MMQ/MMVQ's compute-buffer padding clear) and the cross-entry overwrite when a packed pipeline entry's consumer clears its own padded tail.

**Block placement.**  The submission named `0000`/`0001`/`0012`/`0016`/`0019`; by current r572 line ownership the fold lands in `0000` (Meta alloc-size helper, `llama_context` unit/log), `0001` (CUDA hooks, `H2D_STAGE_TAIL_RESERVE`), `0007` (`stage_gather` slot sizing), `0012` (iface contract, scheduler pipe packing, Meta `stage_input` loop, plain-upload fallback) and `0016` (`stage_chunk.tail_zero`); `0019` is untouched.  The code is byte-identical to the submitted patch on the seven files.  Closure stays 0; syntax 66 == ratchet; rung reconciliation 0 new.

**Verified.**  Linux gfx1201/ROCm 10.2: whole-set `all` build rc 0; `validate-set.sh` PASS; `check-gen-docs.sh` OK; `check-shlib-symbols.sh` 16/16; `gate-prefill-logits.sh` 0.000017 / 99.922 %; `gate-host-expert-text.sh --quick` PASS (`337 chars sha=bed4f0c88454`, 2/2); `gate-stage-keepup.sh` PASS A-G; `gate-host-pool.sh` 61/61; `gate-fit-staging.sh` PASS; `gate-two-lane-prefill.sh` 15/15; `test-backend-ops -o MUL_MAT_ID` 1617/1617; GPU journal clean.  The reporter's Windows 11 / 2x R9700 arms remain theirs (`archive/work/fix-h2d-stage-ring-slot-mmq-tail-r565/`).

**Credit:** @zhq445078388 (`yikuaier <445078388@qq.com>`, PR #566).

### 261219.015 amendment (r572, contributor PRs #565 + #569, register @zhq445078388): WDDM local-budget clamp and `--fit` MoE slab headroom (`0007` + `0012` + `0014`), and the Windows optional-alloc floor / `SLAB=0` parity / scheduler `pipe_n_host` reset (`0001` + `0012` + `0019`)

**What it carries.**  (1) PR #565: `wddm-mem.cu` factors the thread-safe `D3DKMT` VMI proc cache (`wddm_vmi_api`) and adds `wddm_local_vmi_avail()` (LOCAL segment group `Budget - CurrentUsage`); `wddm_free()` clamps a discrete GPU (`!integrated`) to it and logs `(local-budget clamped)` once, leaving APUs/iGPUs and `GGML_CUDA_WDDM_FREE=0` unchanged (blocks `0007` for the proc cache / helper, `0012` for the clamp and log).  `common/fit.cpp` (block `0014`): `common_fit_cache_reserve::margin()` takes `any_host_experts` so every non-refused discrete device gets the `ggml_backend_dev_slab_headroom_bytes()` floor whenever any host experts exist (arena bytes stay scoped to devices with `host_bytes > 0`); a MoE fit that self-overflows experts to host after a pinned-context over-budget Step 2 raises discrete margins to the slab headroom floor before sizing targets; and Step 4's false-position and extra-layer acceptance checks use `fits_up_to(mem_cand, id)` over `jd <= id`, so fitting a later device cannot push an earlier one past target.  (2) PR #569: `common-context.cuh` (block `0012`) makes `optional_alloc_within_free_cap()` take the incremental request (`alloc_bytes`) and, when the movable-boundary slab is inactive, refuse an optional allocation that would leave less than `GGML_CUDA_OPTIONAL_ALLOC_MIN_FREE_MIB` (default 768 MiB, auto-raised by `GGML_CUDA_LOW_FREE_MIB + 256` / `GGML_CUDA_MIN_FREE_MIB`; `0` disables; `GGML_CUDA_OPTIONAL_ALLOC_MAX_FREE_PCT=0` disables both) free, routing `fattn_stage_try_get`, `h2d_stage_buffer` and `h2d_scratch` through it; **widened at review so the floor applies on every HIP build when the slab is inactive** (Windows WDDM's default-off slab; on Linux dense models, a declined slab or `GGML_CUDA_SLAB=0`), not only `_WIN32`; `h2d_scratch` also goes through the existing slab-active cap on Linux (fail-soft fallback).  `ggml-cuda.cu` + `ggml-cuda-moe-cache-hooks.cu` (block `0001`) make both `--fit` slab hooks treat unset and explicit `GGML_CUDA_SLAB=0` identically on Windows HIP (headroom kept unless `GGML_CUDA_SLAB_HEADROOM_MIB=0`; no static H2D reserve), use `ggml_cuda_slab_configured()` for the Linux HIP headroom getter (same values as before), and **widened at review** omit the static H2D stage reserve on Linux too whenever the slab is inactive (since the slab-inactive free-VRAM floor now bounds live H2D allocations there as well; `GGML_CUDA_SLAB=0` stops adding the +6144 MiB/GPU compute-projection jump to `--fit`); non-HIP keeps its `getenv` path.  `ggml-backend.cpp` (block `0019`) resets `sched->pipe_n_host = 0` at `ggml_backend_sched_pipe_begin()` split-scan entry: the list was only cleared on the narrow release path (which runs only while `pipe_held`), so a refused `stage_buffer()` left stale split ids for a split of the next graph to match.

**Block placement.**  The submissions named `0001` + `0007` + `0014` (PR #565) and `0001` + `0007` + `0012` + `0019` (PR #569); the fold follows the **current line ownership**: the clamped `wddm_free()` lines are block `0012`'s, all the `common-context.cuh` hunks the PR placed across `0001`/`0007`/`0012` are current block `0012` lines (so caller and changed signature stay in one rung), and the `ggml-backend.cpp` reset is block `0019`'s.  Closure stays 0; block syntax unchanged.

**New / changed knobs.**  `GGML_CUDA_OPTIONAL_ALLOC_MIN_FREE_MIB` and the updated `GGML_CUDA_OPTIONAL_ALLOC_MAX_FREE_PCT` (ENVIRONMENT.md §1.3) and `GGML_CUDA_WDDM_FREE` (DIAGNOSTIC.md §1.3, now naming the local-budget clamp).

**Windows evidence.**  The contributor's Windows 11 WDDM / 2x R9700 arms are theirs: `llama-fit-params` reads 31 556 MiB clamped (vs 32 472 HIP), margins 1024 -> 1664 and targets 29 842 MiB; the live `--fit on` server serves two disjoint 4K turns HTTP 200 with 0 warnings/flushes/asserts; `GGML_CUDA_SLAB` unset and `=0` read identically (84 051 MiB / 1 664 MiB / `-ts 18,31`) with the `HEADROOM_MIB=0` control; `MUL_MAT_ID` 1617/1617 and 3-arch compile.  The Linux record is in `WORKLOG.md` 261219.015 (`INVARIANTS.md` r572): full `all` build, `llama-fit-params` re-measure, coherence, the host-expert/staging/fit gates, prefill-logit, shlib, offline tests, Windows lints and the `_WIN32` TU preprocessor / Windows-target parse checks.

**Credit:** @zhq445078388 (`yikuaier <445078388@qq.com>`, PRs #565 and #569).

### 261219.013 amendment (r571, issue #571): delivery-only ggml API declarations leave the hub header (`ggml.h`) for narrow feature headers; delivery-caused compile warnings removed

**What it carries.**  (1) **Hub-header placement (issue #571).**  The delivery-only function
declarations that used to live in `ggml/include/ggml.h` are moved verbatim into four narrow headers that
`ggml.h` does NOT include: `ggml/include/ggml-meta.h` (`ggml_all_gather`, `ggml_all_gather_wire`,
`ggml_token_scatter`), `ggml/include/ggml-ext.h` (`ggml_mul_mat_set_full_tokens`,
`ggml_set_fa_tensor_parallel`, `ggml_get_fa_tensor_parallel`,
`ggml_flash_attn_ext_add_kq_derived`, `ggml_graph_n_leafs`), `ggml/include/ggml-hc.h`
(`ggml_hc_mix_set_planar`, `ggml_hc_mix`, `ggml_hc_combine`), and `ggml/include/ggml-qsa.h` (the
QSA/KV-pool/indexer constructors and setters).  `ggml.h` keeps only the macros (`GGML_MAX_SRC` 12 and
the three `GGML_FA_EXT_SRC_KQ_DERIVED_*` slots), the `GGML_OP_*` enum additions and the GDN declaration
wording; the callers include the feature header they need (`ggml.c`, `llama-context.cpp`, `llama-graph.cpp`,
`llama-kv-region.cpp`, `llama-memory-hybrid-idx.cpp`, `models/qwen4exp.cpp`, `models/dflash2.cpp`, `fattn.cu`,
`test-backend-ops.cpp`, `test-backend-meta-plan.cpp`).  The four headers are added to
`GGML_PUBLIC_HEADERS`.  A recut that edits an HC/QSA/FA-extension declaration now invalidates only its
call-site cone instead of the whole tree (measured object fan-out before/after in `INVARIANTS.md` r571).
Blocks `0000` / `0003` / `0007` / `0012` own the declarations at the rung they are introduced/updated; the
four `FILE-SET-RETIREMENTS.tsv` rows for `v20-c4b6890f8-r570` record the `ggml.h` shrink (content moved,
not retired).  (2) **Delivery-caused compile warnings removed** (blocks `0000`/`0003`/`0004`/`0007`/`0008`/
`0010`/`0012`/`0013`/`0014`/`0015`/`0016`/`0019`/`0300` as each touched the site): missing appended
`ggml_backend_device_i`/`ggml_backend_i` fields named explicitly (`mem_pool_separate`, `moe_cache_pass_view`)
in the Meta/CPU/RPC backends and the test fixtures; deprecated `ggml_flash_attn_ext_has_indexed_bias` ->
`ggml_flash_attn_ext_bias_is_indexed` in `fattn-tile.cu`; `CUDA_CHECK(cudaMemGetInfo(...))` in `mm.cu`; a
literal `%%` in `ggml-cuda.cu`'s all-reduce INFO string; the duplicate `static` in
`fusion-predicates.cuh`; unused `kiB`/`MiB`/`GiB` constants removed from `llama-expert-gtt.cpp`/
`llama-expert-tier.cpp`; the `snprintf` argument count fixed in `llama-kv-region.cpp` (`cost.text` now
has its own `%s`); the second `decode()` path's unused `layer_inp_read`/`nextn_read` removed in
`llama-context.cpp`; and `tests/test-mtp-draft-vocab.cpp` moved to `llama_batch_ext_init` /
`llama_batch_ext_set_embd_state` / `llama_process` / `llama_batch_ext_free` (no deprecated
`llama_batch_init`/`llama_decode`/`llama_batch_free`).

**New check.**  `scripts/check-hub-header-churn.py` (validate-set check 13) reconstructs the hub headers
from the previous release tag and from the working patch set on `release.json.base`; a comment/whitespace-only
change (equal normalized token stream) FAILS, a code change is reported, `--strict` fails any change.  It is
the instrument that catches the issue #571 class before a tag.

**Verified.**  See `WORKLOG.md` 261219.013 for the clean no-cache `all` build with zero delivery warnings,
coherence, prefill-logit, validate-set, closure, syntax, rung, shlib, gen-doc and offline-test results.

**Credit:** @noctrex (issue #571: the r565->r568 rebuild measurement, the ccache-depend analysis and the
placement/check proposal).

### 261219.011 amendment (r570, issue #563): a backend without event support declines the staging pipeline (`0000`), and RDNA2/no-P2P cross-device copies stage through host memory (`0016`)

**What it carries.**  (1) Block `0000` (`ggml/src/ggml-backend.cpp`): `ggml_backend_sched_new()`'s pipeline
capability check now also requires `props.caps.events` on every staging backend before `pipe_on` can stay true.
`GGML_CUDA_NO_PEER_COPY` sets that cap false (and `event_new` returns `nullptr`), so the old check left the
pipeline armed and the first staged split passed a NULL event into `ggml_backend_cuda_stage_wait` (the reporter's
segfault on issue #563).  The fallback is the existing whole-split upload; the `-lv 4` line names the cause.
(2) Block `0016` (`ggml/src/ggml-cuda/ggml-cuda-slab.cu`): `ggml_cuda_peer_copy_must_stage()` stages a cross-device
copy through pinned host memory whenever either physical endpoint is RDNA2 (`GGML_CUDA_CC_IS_RDNA2`) or the
runtime reports bidirectional `cudaDeviceCanAccessPeer` false for the pair.  A granted VMM mapping is not proof that
a raw `cudaMemcpyPeerAsync` can complete on RDNA2: the issue #563 two-card `gfx1030` box wedged SDMA (`ring sdma3
timeout`, SMU no response) during warmup while a NO_PEER_COPY build reached listening.  Same-device / invalid
ordinal calls keep the existing grant logic (VMM selftest unchanged), and RDNA4's validated path is inert
(`hipDeviceCanAccessPeer` true, no RDNA2 endpoint).  The decision logs one `-lv 4` line per physical pair.

**Verified.**  `build-nopeer` (r569 pre-change) reproduced the SIGSEGV on Qwen4-35B-A3B UD-Q4_K_XL 1 GPU `-ncmoe 20`
with `MOE_EXPERT_PREFILL_IN_PLACE=0 GGML_SCHED_DEVGATHER=0`, 5237-token prompt (exit 139 in
`ggml_backend_cuda_stage_wait`); after the guard exit 0, the `pipeline staging off: ... reports no event support`
line present, and the 16-token greedy arm completes (`94 chars sha=6eb2f35ba14d`).  Default r570 build text arms
unchanged: dense 4B `634 chars sha=56c8c4e51a4c`, 2-GPU `-sm layer` and `-sm tensor` Qwen4 Q4_K_XL `593 chars
sha=b1d6f73e511b` (all three equal the r569 build), and the gfx1036 `ggml-cuda-slab.cu` and `ggml-backend.cpp` objects compile (the full target link was not waited for).  Release gates: see
`WORKLOG.md` 261219.011.

**Credit:** @kyylvisa (issue #563: the RDNA2 two-card hang logs, the split-mode/tensor observations, and the
NO_PEER_COPY build that reached server listening and produced the stage-wait segfault log).

### 261219.008 amendment (r569, correctness audit A5): exact F32 seqpar gather wire default ON + full-batch MMB dispatch hint, blocks `0000` + `0006` + `0012`

**What it carries.**  (1) Block `0012` (`src/models/qwen4exp.cpp`): `sp_wire` now defaults to **0** — the exact
F32 gather wire for the per-layer `hc_mixed` gathers (`LLAMA_SEQPAR_GATHER_BF16=1` keeps the old lossy bf16 wire
as an opt-in A/B arm, with `GGML_SEQPAR_GATHER_BF16=1 GGML_SEQPAR_GATHER_ROUND=1` its round-only control); the
shared-expert gate (`ffn_gate_inp_shexp`, an F32 weight) marks its MUL_MAT with the full token count when seqpar
splits (`cur_full != nullptr`).  (2) Block `0000` (`ggml.h`/`ggml.c`): new `ggml_mul_mat_set_full_tokens(t, n)`
API storing the full batch token count in `op_params[2]` for a MUL_MAT on a token-split slice; unmarked nodes
(including every `LLAMA_SEQPAR=0` graph) are unchanged.  (3) Block `0006` (`mmb.cu`): `ggml_cuda_mmb_supported_mm`
reads that hint for its token-count floors (`mmb_min_t` / `bf16_min_t` / the GSU3 admission boundary and the tall
shape test) while shape and grid use the actual local token count.

**Why.**  The r568 baseline showed the bf16 gather wire was the only over-limit A5 arm (0.012732 / 96.461 % at
the Flash-Next gate point) while the F32 wire was bit-identical to `LLAMA_SEQPAR=0`.  The matrix then found the
Qwen4-35B-A3B family at 0.020393 / 94.608 % (UD-Q4_K_XL), 0.023367 / 94.902 % (UD-IQ4_XS) and 0.021819 / 93.971 %
(Q8_0) at ub512 with the F32 wire: the F32 shared-expert gate's MMB tiny-M path is admitted only at
`T >= mmb_min_t` (512), so seqpar's token-local `T/n` slice fell below the floor to a different kernel than the
OFF graph.  The full-batch hint restores OFF's arithmetic without changing the local slice's shape or grid; the
OFF path and `LLAMA_SEQPAR=0` are bit-identical to r568.  Per-site bf16 wire selection was measured and declined
(attention-only 0.012924, FFN-only 0.012326, both 0.012732 KLD: every gathered `hc_mixed` also feeds a
quantized-weight GEMM whose src1 quantization is not bf16-equivalent).  The remaining ~4 % wire cost is PCIe link
bytes (campaign `wip/seqpar-gather-overlap/`).

**Verified (local r569 tree `416d7fddd6d26a52b2faab1138f8a5f9c68ac614`, derived tip `617e05cec`).**  Default F32
wire vs the recorded pre-change `LLAMA_SEQPAR=0` bases: **0.000000 / 99.990-100.000 %** across the Flash-Next
GSQ-IQ3_XXS gate point, ub1024/2048/4096, ub2048 ctx2048 ch10, 3 devices, `LLAMA_SEQPAR_RS=0`,
`-sm relaxed-tensor`, `GGML_CUDA_ALLREDUCE=ce`, GSQ-RCO-IQ3_S / IQ4_NL PROJFIX / STEW675-IQ4_NL, and Qwen4-35B-A3B
UD-Q4_K_XL (ub512/1024/2048) / UD-IQ4_XS / Q8_0 (3 devices); greedy text Flash-Next OFF = default F32
`91ef8940d66e` (BF16 opt-in `80e0fa129344`), Qwen4 UD-Q4_K_XL OFF = default F32 `f6dca7b22ebd`.  `gate-seqpar.sh`
re-cut PASS (default exact F32 arm -0.000000 / 100.000 %; opt-in BF16 0.012732 / 96.461 % == round-only control;
ON text == OFF text; census executed `reduce-scatter 3 / token all_gather 5` by the copy engine; inertness/floor/
relaxed arms PASS; GPU faults clean); canonical `gate-prefill-logits.sh` 0.000017 / 99.922 % PASS; whole-set `all`
build rc 0; `validate-set.sh` PASS; rung 0 unexplained; closure 0; syntax 66 == ratchet; shlib 16/16; gen-docs OK;
GPU journal clean.  Throughput (interleaved, `llama-bench -p 8192/31500 -b/-ub 4096`): F32 default +8.8-9.0 % over
OFF on 2 devices (auto/ce), +4.3-5.4 % on 3; 4.1-4.8 % (2 dev) / 7.1-7.3 % (3 dev) below the bf16 arm; batched
`-npl 1,4,8` prefill +5.4 / +11.0 / +11.4 % with decode flat.  Record: `benchmarks/2026-12-19-seqpar-f32-exact.md`,
`archive/work/correctness-audit-2026-12-15/RESOLUTION-A5.md`, `INVARIANTS.md` r569, `WORKLOG.md` 261219.008.

### 261219.005 amendment (r568 follow-up, correctness audit A6): load-time hint for the BF16 dense legacy arm, block `0000`

**What it carries.**  `src/llama-model.cpp` (block `0000`; no block added or renumbered): at the end of
`llama_model_base::load_tensors` (after a real load, so `ml.no_alloc` fit probes return early and skip it), when
`ROCBLAS_USE_HIPBLASLT=0` on an RDNA4 device and the model has at least 8 MiB of eligible BF16 dense MMB weights
placed in a non-host buffer (2-D BF16, `view_src == nullptr`, `K % 64 == 0`, `M >= 8`, `token_embd` skipped), it
prints one `warn:` line to **stderr** with the tensor count/MiB, the exact-order default, the
`GGML_CUDA_MMB_BF16_LEGACY=1` opt-in, the measured pinned Flash-Next benefit (~3110 vs ~2537 t/s: +23 % over
exact, +45 % over pinned stock) and the fidelity cost (mean KLD ~0.0118 / same-top-p ~96.6 % vs pinned stock,
over the 0.005 / 98.0 % limits).  It is silent when `GGML_CUDA_MMB_BF16_LEGACY` is set, `BF16_DENSE=0`,
`GGML_CUDA_MMB=0`, `GGML_CUDA_MMB_BF16W=0`, hipBLASLt is not pinned off, the weights are not on a GPU (`-ngl 0`),
the model has no eligible BF16 dense weights (Qwen3.5-4B Q8_0) or under 8 MiB, and on gfx1100/gfx1151 (RDNA4
only; the device arch comes from the `(gfxNNNN)` token of the backend description after unwrapping a Meta
tensor-split device).  The message goes to stderr rather than `LLAMA_LOG_WARN` because `llama-cli`'s default
verbosity (`LOG_LEVEL_ERROR`) would filter a library WARN; this is the channel `common/arg.cpp` already uses for
notices that must be visible without `-lv`.

**Why.**  Maintainer decision on the A6 exact default: bit-identical exact-order FP32-FMA is the default
(~2537 t/s pinned Flash-Next), while `GGML_CUDA_MMB_BF16_LEGACY=1` restores the faster but divergent
WMMA/tiny-M arm (~3110 t/s, 0.011824 / 96.638 % vs pinned stock).  The faster arm stays opt-in; the hint makes
the trade-off deliberate instead of silent.

**Verified (final r568 tree `22c63e23e9cc4595624eac1f8581c36ef3354720`, derived tip `2601c33a0`).**
`llama-cli` (default verbosity), `llama-perplexity` and `llama-server` all print the hint by default on the
Flash-Next pinned point (full 2-device load: 340 tensors / 1449.4 MiB; `-ngl 1`: 2 / 12.5 MiB; a 2-device
`-sm tensor` Meta setup: 1 line).  Silent on hipBLASLt unset / `=1`, `BF16_DENSE=0`, `BF16_LEGACY=0` / `=1`,
`GGML_CUDA_MMB=0`, `GGML_CUDA_MMB_BF16W=0`, `-ngl 0`, Qwen3.5-4B Q8_0, and both gfx11 remotes.  No arithmetic
change: pinned KLD **0.000000 / 99.992 % PASS**, canonical **0.000017 / 99.922 % PASS**, greedy pinned local
`638 chars sha=9bd5ee1fc23e`, remotes gfx1100 `922 chars sha=29c25dbc361b` / gfx1151 `1026 chars sha=4166b4906a48`
unchanged (and remote A8 Q5_0 -0.000005 / 100.000 % PASS on both); whole-set `all` build rc 0; `validate-set.sh`
PASS; rung reconciliation 0 unexplained / 4 new (3 env reads in block `0000`, `BF16_LEGACY` in block `0006`);
closure 0; syntax 66 == ratchet; shlib 16/16; gen-docs OK.  Also folded the r568 exact-order note into block
`0006`'s commit message.  Record: `INVARIANTS.md` r568, `DIAGNOSTIC.md` §10.2, `WORKLOG.md` 261219.005.

### 261219.004 amendment (r568, correctness audit A6): the RDNA4 pinned-mode BF16 dense MMB path is exact-order GSU1 + GSU3, block `0006`

**What it carries.**  `ggml/src/ggml-cuda/mmb.cu` (block `0006`; `mmb.cuh` unchanged): with `ROCBLAS_USE_HIPBLASLT=0`
and `GGML_CUDA_MMB_BF16_DENSE` on, the BF16 dense GEMMs now run **exact-order FP32-FMA kernels** instead of MMB's
BF16 WMMA tile and tiny-M warp kernel.  `mmb_bf16_exact_kernel<TM,TN,BK,BLOCK>` replays the pinned
`Cijk_..._MT64x32x8_SE_AMAS2_..._GSU1` order (BM=64 per StaggerU tile, cyclic DepthU=8 blocks from the tile's
`offset_blocks`, sequential `fmaf` `j=0..7`, BF16 LDS panels widened to FP32 in registers): a 64x128 128-thread
TM=8/TN=8 tile (64 accumulators, 203 VGPR, no spills) when the grid reaches `3*nsm` workgroups, otherwise the
64x64 256-thread TM=4/TN=4 tile (100 VGPR).  `mmb_bf16_exact_gsu3_kernel<BM,BN,BK>` replays
`Cijk_..._MT128x32x16_SE_AMAS0_..._GSU3` + `Cijk_S_PostGSU3` (BM 16/32/64 by M, BN=32, BK=64: K blocks of 16 dealt
to 3 partials by `block_idx % 3`, increasing block order per partial, final `(p0+p1)+p2`).  The measured selection
boundary is `M>64` GSU1, `M==64 && T<128` GSU1, `M<=64` otherwise `K>=768` GSU3 / `K<768` GSU1; `T<=64` declines to
stock rocBLAS.  `GGML_CUDA_MMB_BF16_DENSE=0` remains the stock fallback; hipBLASLt-on still takes 0 launches;
`GGML_CUDA_MMB_BF16_LEGACY=1` is a new A/B-only restore of the old divergent WMMA/tiny family (old `TINY_M_BF16`,
`TINY_BF16_XH`, `SMALL_TILE`, `PRODUCER_BF16` still govern that arm).  The experimental `BF16_WMMA`/`BF16_DOT2`
arms were removed; their record is `archive/work/correctness-audit-2026-12-15/A6-exact-opt-wip.patch`.

**Why.**  The old pinned BF16 dense path was a different summation order from the pinned rocBLAS chain: default
0.011824 / 96.638 % FAIL on the Flash-Next pinned point; every non-bit-identical WMMA/tree option tested reads
~0.013 KLD (rotated WMMA 0.013540, `v_dot2_f32_bf16` 0.012987).  A bit-exact WMMA use would need one nonzero
product per 16-K lane (16x waste) and is ~13x slower than scalar FMA, so the fast lossy path was closed and the
exact scalar FMA order shipped instead.

**Measured (pre-hint tree `799eb649e0413948021df022f75650e5aa17e15d`, derived tip `a8b632f9f`; the final r568
tree `22c63e23e9cc4595624eac1f8581c36ef3354720` / tip `2601c33a0` adds only the block-`0000` load-time hint of
261219.005, no arithmetic change).**  Pinned default vs pinned stock base **0.000000 / 99.992 % PASS** with candidate `.kld`
**byte-identical** to the base (`sha256 9c06af09...`; stock-vs-stock control identical; 99.992 % is the base-file
uint16 top-tie artifact); hipBLASLt-on default vs r567 base **0.000000 / 100.000 % PASS**; legacy arms reproduce
0.011824 / 96.638 %, `TINY_M_BF16=0` 0.012710 / 96.817 %, `TINY_BF16_XH=0` 0.012474 / 96.760 %; census 0
hipBLASLt-on / 160 exact lines pinned (80 gsu1 + 80 gsu3) / 0 pinned `BF16_DENSE=0` / 0 exact + 80 old pinned
legacy; greedy all four arms `638 chars sha=9bd5ee1fc23e`; width probe pinned `P=4096 ub=2048` PASS maxdiff 0 with
hashes identical to stock; `test-backend-ops -o MUL_MAT` 3070/3071 (known `f16 n=2105344`); canonical
`gate-prefill-logits.sh` 0.000017 / 99.922 % PASS; remotes gfx1100/gfx1151 A8 Q5_0 -0.000005 / 100.000 % PASS with
greedy `922 29c25dbc361b` / `1026 4166b4906a48` unchanged; whole-set `all` build rc 0; `validate-set.sh` PASS;
rung reconciliation 0 unexplained / 1 new (`GGML_CUDA_MMB_BF16_LEGACY`); closure 0; syntax 66 == ratchet; shlib
16/16; gen-docs OK; final gate windows GPU-journal clean.  Performance (pinned, prose 5246, `--lazy-mode off`,
interleaved): stock 2145.1, **exact 2537.4 t/s (+18.3 % vs stock; +2.8 % over the r567 checkpoint exact 2467.1)**,
legacy 3109.6 t/s (-18.4 % vs legacy).  Record: `benchmarks/2026-12-19-mmb-bf16-exact-order.md`,
`archive/work/correctness-audit-2026-12-15/RESOLUTION-A6.md`.

### 261219.001 amendment (r567, correctness audit A2): the Q8_0-up fused hc mixer made bit-identical to the chain, blocks `0010` + `0012`

**What it carries.**  The default-on Q8_0-up fused hyper-connection mixer (`LLAMA_FUSED_HC_MIX`) now reproduces the
unfused chain bit for bit on every reaching class while keeping the fused fast path.

* **Block `0010` (`ggml/src/ggml-cuda/hc-mix.cu`, `ggml/src/ggml.c`, `ggml/include/ggml.h`).**
  `hc_mix_down_dots_exact<NT, NW, BPR>` is shared by the Q8_0-up and Q6_K-up classes with the chain's per-arch
  `mul_mat_vec_q_ksplit` nwarps (**RDNA4 long-K 1 / short-K 8, RDNA3_5 2, RDNA3_0 8**) and its item mapping /
  reduction order; it gains an optional per-group `y_v` finisher (one 32-row completion counter; one warp quantizes
  `silu(lo/hc)` for every token with `hc_mix_quant_v_exact`'s arithmetic, saving a launch) and templates
  `BPR = 320` beside `BPR = 256` for the compile-time unrolled K loop.  `hc_mix_up_collapse_q8_rows8` becomes
  `hc_mix_up_collapse_q8_exact<NT, QV, Q6K, BPR>` (BPR 8/10): at BPR 10 (Flash-Next lowrank 320) the chain's
  two-warp ksplit map is `x[a] = d[a] + (a < 2 ? d[8+a] : 0)` before the xor 16,8,4 / xor 2,1 butterfly; BPR 8
  (Qwen4 lowrank 256) is the unchanged expression.  The exact Q8_0 path is taken on the default fast shape
  (lowrank 256/320, inject null or Q8_0, `up_rows && fuse && down_mt`, hc 4); the old Q8_0 A/B knobs
  (`GGML_CUDA_HC_UP_ROWS=0`, `_UP_PRELOAD=0`, `_MIX_PREQ=0`, `_UP_FUSE=0`, `_DOWN_MT=0`) restore the previous
  divergent kernels for A/B evidence only, and `LLAMA_FUSED_HC_MIX=0` is the chain fallback.  The up census adds
  `band320-rows-exact`; `ggml.h`/`ggml.c` comments updated.
* **Block `0012` (`src/models/qwen4exp.cpp`).** Comment-only update: `build_hc_mix` records that both the
  Q8_0-up (A2) and Q6_K-up (A1) fused mixers replay the chain bit for bit, with `LLAMA_FUSED_HC_MIX=0` the chain
  fallback for both and `LLAMA_HC_MIX_Q6K=0` for the Q6_K pair.

**Why.**  The audit's 0.0226 / 93.9 % row was the Q8_0-up fused mixer class (Qwen4 UD-Q4_K_XL at ub 8); the
0.000000 / 100 % "inject half" row is the BF16-hc class at a different point (now labelled in the benchmark record).
The pre-A2 fused path hardcoded an 8-warp down/inject reduction and a lowrank-320 rows reduction that did not
match the chain's two-warp ksplit map.

**Measured (tree `0808beb8a4b77cdc90955a557d5dc67ead85b4df`, derived tip `a4a57ac91`).**  Qwen4 UD-Q4_K_XL in-domain
(`ctx 2048`, ch 8, `ub 8`) layer and tensor **-0.000000 / 100.000 % PASS** (pre-A2 0.007951 / 97.214 % and 0.007472 /
97.617 %); STEW675-IQ4_NL lowrank-320 (`ctx 512`, ch 2, `ub 8`) **-0.000000 / 100.000 %**; remotes gfx1100 Q4_K_M and
gfx1151 Q8_0 **0.000000 / 100.000 %**; greedy 256 text default == chain on all arms; width probe Q4_K_XL PASS
maxdiff 0; `test-backend-ops` HC_MIX/HC_COMBINE_MIX **23/23** on all three arches; canonical prefill-logit
**0.000017 / 99.922 %**; `gate-hc-fusions.sh` STEW675 both split states PASS with `mix_op` HARD for exact
Q8_0/Q6_K classes and anchors `fusedmixer/local` 436 `01e567764365`, `fusedmixer/meta` 438 `f346d80be400`;
`validate-set.sh` PASS; rung reconciliation 0 unexplained / 1 new; closure 0; block syntax 66 == ratchet; shlib
16/16; gen-docs OK; GPU journal clean.  Performance (`--lazy-mode off`, interleaved): Qwen4 decode -1.0..-1.1 %,
STEW675 lowrank-320 decode +1.2 % (pp512 +0.5 %), gfx1100 flat, gfx1151 -4.4 % decode (pp128 +1.7 %).  Record:
`benchmarks/2026-12-19-hc-mix-q8-exact.md`.

### 261218.031 amendment (r566, correctness audit A3): DSV4_HC_PRE/_POST made bit-identical to the chain, blocks `0010` + `0012`

**What it carries.**  The DSV4 hyper-connection pre/post fused ops and their fused consumers no longer contract `MUL` +
`ADD` into an FMA where the unfused chain rounds each product before the add.
* **Block `0010` (`hc-mix.cu`, `ggml.h`, `ggml.c`).**  `hc_mix_collapse_inject` and the BF16 up collapses use the
  chain's separate MUL/ADD roundings (`#pragma clang fp contract(off)`, same term order); the r564 `dsv4_fma` branch in
  `hc_mix_up_collapse_q8_rows8` is removed; `ggml_hc_mix_set_dsv4_pre()` (op param 3) is retired from `ggml.h`/
  `ggml.c`, with two decision rows in `patches/FILE-SET-RETIREMENTS.tsv` (`v20-c4b6890f8-r565`, block `0010`).  The
  Q8_0-up mixer is unchanged (A2 open).
* **Block `0012` (`dsv4-hc.cu`, `norm.cu`, `hyperconn.cu`, `ggml-cuda-try-fuse.cu`, `qwen4exp.cpp`,
  `llama-context.cpp`).**  `dsv4_mul_rn`/`dsv4_add_rn` (HIP `v_mul_f32_e32`/`v_add_f32_e32`, CUDA `__fmul_rn`/
  `__fadd_rn`) implement explicit RN mul/add in `dsv4_hc_pre` (gated/affine/non-gated), `dsv4_hc_pre_f32_vec4` and
  `dsv4_hc_post` (sums start at the first term; gated/affine do sigmoid then multiply); `norm.cu`'s
  `dsv4_hc_post_rms_f32` uses `norm_mul_rn`/`norm_add_rn` for the post sum; `hyperconn.cu`'s DSV4_HC_PRE lowering
  stops passing `use_fma=true`; `ggml-cuda-try-fuse.cu`'s `hc_post_rms_candidate()` makes both standalone post folds
  decline when a `DSV4_HC_POST -> RMS_NORM -> MUL` window follows, so `GGML_CUDA_HC_POST_RMS` fires by default;
  `qwen4exp.cpp` drops the setter call and `llama-context.cpp` records the split-dependent `meta_split_active` POST
  default as a historical choice (both states are text-identical).

**Why.**  The record held class-dependent 0.0132-0.0279 mean KLD / ~96 % same-top-p against the chain.  FMA contraction
was the cause; the opt-in HC16 producer-slot arm (`GGML_CUDA_MMB_HC16=1`, 0.015575 / 95.259 %) is a separate BF16
producer-rounding numerics arm and stays off by default.

**Measured (tree `6b25d8f39592a9d51a65fc6c5163faa731e01133`, derived tip `e93e0195d`).**  Qwen4 UD-Q4_K_XL and UD-IQ4_XS
in-domain (`ctx 2048`, `chunks 8`, `ub 2048`) layer/tensor default, PRE-only, POST-only and `GGML_CUDA_HC_POST_RMS=0`
all **0.000000 / 100.000 % PASS** (old 0.0075-0.0082 / ~97.1-97.4 %); Flash-Next IQ4_NL PROJFIX 10-chunk (old PRE
0.023725 / 96.588 %) and new 40-chunk point, and BF16-hc GSQ-IQ3_XXS 10-chunk (old PRE 0.016071 / 97.020 %, POST
0.016490 / 97.255 %) all **0.000000 / 100.000 %** for default/PRE/POST; greedy 256 identical default vs chain on those
classes/splits and A3 isolated on Q4_K_XL with `LLAMA_FUSED_HC_MIX=0`; `test-backend-ops` DSV4 29/29, HC_MIX/COMBINE_MIX
23/23; width probe maxdiff 0; `gate-hc-fusions.sh` PASS tensor (438 `f346d80be400`, post+rms census 834 `fused=1`) and
layer (chain 436 `01e567764365`, mix/all 438 `f346d80be400`, 273 `fused=1`), `dsv4_pre_op`/`dsv4_post_op` now HARD;
canonical prefill-logit 0.000017 / 99.922 %; whole-set `all` build rc 0; `validate-set.sh` PASS; rung 0 unexplained / 2
allowed; closure 0; syntax 66 == ratchet; shlib 16/16; gen-docs OK; GPU journal clean; remotes re-synced on
`ggml-cuda-try-fuse.cu` and rebuilt clean (DSV4 29/29, census 154 lines, greedy exact).  Performance (`--lazy-mode off`):
exactness cost within noise (<1 %), POST default path on par/slightly better after the matcher-priority fix, PRE neutral,
batched-bench flat.  Record: `benchmarks/2026-12-18-dsv4-hc-pre-post-exact.md`.

**Tree.**  Blocks `0010` + `0012` amended; 21 default patches, no block added or renumbered; `release.json` re-derived
to `v20-c4b6890f8-r566`.

### 261218.029 amendment (r565, correctness audit A4): exact INT8-WMMA k-quant routed-expert path default ON, blocks `0006` + `0012`

**What it carries.**  `mmq-moe-kq-f16.cu` (block `0006`) gains the exact-integer `mkqk_*` INT8-WMMA family for routed
Q4_K / Q5_K / Q6_K experts: the exact `quantize_mmq_q8_1` activation quantization (DS4 half2 `(d, sum)` for Q4_K/Q5_K,
D4 float `d` for Q6_K), register-resident integer weight codes and exact half2 scale pairs, the MMQ accumulation order,
`v_wmma_i32_16x16x16_iu8`, J=32/J=64 non-GLU tiles and fused gate+up+SwiGLU.  Default ON on RDNA4;
`GGML_CUDA_DISABLE_MOE_KQ_GEMM=1` restores stock routed MMQ (and disables the in-mmq int8 kernel); the old
Q4_K/Q5_K bit-for-bit checker (`GGML_CUDA_MOE_KQ_GEMM_CHECK=1`) turns the early path off and still runs;
`GGML_CUDA_MOE_KQ_F16=1` still selects the old divergent f16 k-quant arm (unset/`=0` now means the exact fast path,
not the old chain); `GGML_CUDA_MOE_KQ_F16_GLU=0` / `_J64=0` also gate the exact k-quant fusion/non-GLU J=64 tile.
`mmq-moe-kq-f16.cuh`, `mmq-moe-kq.cuh` and `common-context.cuh` (census comment) updated; `mmq.cu` (block `0012`)
carries comment-only updates to the three routed-GEMM call sites.

**Why.**  The r555 holding action reverted `GGML_CUDA_MOE_KQ_F16` to opt-in because the f16 kernel read 0.007674 /
97.434 % (Qwen4 UD-Q4_K_XL) and 0.020436 / 97.886 % (all-Q6_K Qwen3.6) on the confident exact-fallback points.  This
replaces the holding action with an exact default-on path (the r564 A1 pattern).

**Measured (tree `b5fb04620ccea7c08ef494a8e84771ce1a9d987e`, derived tip `b547ebf67`).**  Confident Qwen4 point default
vs exact-chain base **0.000000 / 100.000 % PASS**; old `GGML_CUDA_MOE_KQ_F16=1` still **0.007674 / 97.434 % FAIL**;
all-Q6_K Qwen3.6 **0.000000 / 100.000 % PASS**; GSQ-RCO-IQ3_S exact IQ control vs `I8_IQ=0` **0.000000 / 100.000 %**;
`test-backend-ops -o MUL_MAT_ID` 1617/1617; width probe PASS maxdiff 0; greedy 256-token default == disabled ==
`GLU=0` (`1070 chars sha=20aff136f206` Qwen4; `859 chars sha=0e1e59e500e8` Qwen3.6 Q6_K); MTP plain == draft-mtp
(`251 chars sha=c3edb08344b5`); census default `f16=126/108 f16_glu=63/54 int8=0`, `GLU=0` `f16_glu=0`, disabled
`f16=0 mmq_j=63/54 mmq_other=126/108`; canonical `gate-prefill-logits.sh` **0.000017 / 99.922 %**; whole-set `all`
build rc 0; `validate-set.sh` PASS; `check-rung-file-sets.py --old v20-c4b6890f8-r564` 0 unexplained / 0 moved;
closure 0; syntax 66 == ratchet; shlib 16/16; gen-docs OK; GPU journal clean; gfx1100/gfx1151 TU compile clean.
Performance (`llama-bench -p 512,2048 -n 64 -r 5 -t 8 --lazy-mode off`, Qwen4, 2 devices): r564 exact 4263.20 /
4295.32 t/s, new exact default **4489.48 / 4506.67 t/s** (+5.3 / +4.9 %), old f16 opt-in 4651.99 / 4683.83 t/s (new
default -3.5 / -3.8 %), decode flat.  Record: `benchmarks/2026-12-18-moe-kq-f16-exact-default.md`.

**Tree.**  Blocks `0006` + `0012` amended; 21 default patches, no block added or renumbered; tree
`b5fb04620ccea7c08ef494a8e84771ce1a9d987e`, derived tip `b547ebf67`, `release.json` re-derived to
`v20-c4b6890f8-r565`.

### 261218.027 amendment (r564, correctness audit A1): the fused Q6_K hc mixer replays the unfused chain bit for bit and stays default ON, blocks `0010` + `0012`

**What it carries.**  The exact-path resolution of the r514 Q6_K hc-up fused mixer (`LLAMA_HC_MIX_Q6K`, audit A1).
Three arithmetic differences from the unfused chain were removed so the default fused mixer is bit-identical to the
chain while keeping the speed:

* **Block `0010` (`hc-mix.cu`, `ggml.h`, `ggml.c`).**  `hc_mix_down_dots_exact<NT, NW, BPR>` replays the chain's
  `mul_mat_vec_q_ksplit` row arithmetic for the Q8_0 down/inject dots: the chain's per-arch nwarps (**RDNA4 = 1,
  RDNA3_5 = 2, RDNA3_0 = 8**), the same per-lane K-item mapping and cross-warp reduction order, one block per row;
  it hoists the weight-block load out of the token loop, templates `BPR = 256` for the `hc_dim = 8192` shape (an
  unrolled compile-time K loop) and adds prefetch-only leading blocks that warm `w_up` into L2.  Every
  per-thread addition and reduction is unchanged.  `hc_mix_quant_v_exact` covers `silu(lo/hc)` + Q8_1 quantize for
  the `QV=false` path (RDNA3_5 / `HC_MIX_PIPE=0`); `hc_mix_up_collapse_q8_rows8<NT, QV, Q6K>` selects
  `vec_dot_q6_K_q8_1` on RDNA3_5, generic/CUDA builds and under `-DGGML_HIP_Q6K_DENSE_VDR1`, and
  `vec_dot_q6_K_q8_1_vdr2` only on RDNA3_0/RDNA4, matching the chain dispatch; its collapse takes a `dsv4_fma` flag
  that uses `__fmaf_rn` when the chain runs the DSV4_HC_PRE op and contract(off) otherwise.  `ggml_hc_mix_set_dsv4_pre()`
  (op param 3) is the new setter (`ggml.h` + `ggml.c`).  The Q8_0-up mixer is unchanged (audit A2 remains open).
* **Block `0012` (`src/models/qwen4exp.cpp`).**  `build_hc_mix` keeps `LLAMA_HC_MIX_Q6K` default ON (`=0` is the
  unstaked chain kill-switch), requires `w_inject_f` to be Q8_0 or absent for the Q6_K-up admission, and calls
  `ggml_hc_mix_set_dsv4_pre(dst_t, cparams.fused_dsv4_hc_pre)` on the fused `GGML_OP_HC_MIX` node.

**Why.**  r514 measured the fused Q6_K mixer at mean KLD 0.0225-0.0239 / ~93.8 % same-top-p vs the chain (over the
0.005 / 98.0 % limits).  Reverting it to opt-in restored `-0.000000 / 100.000 %` but cost ~30-45 % decode; the
maintainer ruled that loss unacceptable and directed an exact fused path instead.  The earlier default-off draft was
discarded.

**Performance (folded tree, interleaved `llama-bench -ngl 99 -fa 1 -ctk q8_0 -ctv q8_0 -p 128 -n 128 -r 2
--lazy-mode off`, `ROCBLAS_USE_HIPBLASLT=0`).**  Local gfx1201 1x R9700 tg128 **110.65 / 110.54 t/s** default vs
**76.77 / 76.02** `LLAMA_HC_MIX_Q6K=0` (**+44.8 %**), pp128 flat.  gfx1100 (`fingon`) **144.85 / 145.63 vs 112.95 /
112.45 (+28.8 %)**; gfx1151 (`halo`) **59.15 / 59.16 vs 55.93 / 55.92 (+5.8 %)**; pp128 flat on both remotes.
Against a fresh old-divergent r563 build (interleaved, same flags): gfx1100 exact **145.80/145.76** vs old-divergent
**145.60/145.56** (flat, +0.1 %); gfx1151 exact **59.14/59.16** vs old-divergent **61.71/61.74** (**-4.2 %**); local
gfx1201 exact 110.6 vs ~111.6 (~-0.9 %).  Exactness is free on gfx1100, ~1 % below on gfx1201 and ~4 % below on
gfx1151 relative to the old divergent kernel.

**Verified (tree `5ac4c796127e9cc16e07a71a816d18047348e6e1`, derived tip `4974c59d0`).**  Reaching point Qwen4-35B-A3B
`UD-IQ4_XS`, `-c 512 -b 512 -ub 8 --chunks 64 -ngl 99 -fa on -lzm on`: default vs chain base and
`LLAMA_HC_MIX_Q6K=0` vs chain base both **0.000000 / 100.000 %** on gfx1201, gfx1100 and gfx1151; greedy 256-token
default == off on all three (`1064 8e1cc9de1f6b`, `1140 1c3534fdf5f4`, `1186 c3cd95203ee5`); width probe W=1..8 PASS
maxdiff 0 with identical default/off logs; `gate-hc-fusions.sh` PASS on all three (`464 1dc9d7654a91`,
`462 dd4b8b6abb62`, `442 121688d4cf5f`), census non-vacuous (`w_up=q6_K` `lowrank256-rows8` default, no Q6_K line
with `LLAMA_HC_MIX_Q6K=0`); `test-backend-ops -o HC_MIX -o HC_COMBINE_MIX` 23/23 per backend on all three; canonical
`gate-prefill-logits.sh` **0.000017 / 99.922 %**; `check-shlib-symbols.sh` 16/16; `check-gen-docs.sh` OK; GPU journal
clean; whole-set `all` build rc 0; `validate-set.sh` PASS (strict 21/21, tree match, closure 0, rung 0 unexplained /
3 new defines).  On halo the default `DSV4_HC_PRE=1` matches chain pre1 exactly; the pre0/pre1 difference is the
pre-existing A3 numeric arm.  **A3 carried finding:** adding `#pragma clang fp contract(off)` to `dsv4_hc_pre` /
`dsv4_hc_pre_f32_vec4` makes DSV4_HC_PRE=1 bit-identical to pre=0 on gfx1201; not shipped here because it moves all
qwen4exp default text/anchors.

**Tree.**  Blocks `0010` + `0012` amended; all other blocks replayed strictly; 21 default patches, no block added or
renumbered; `release.json` re-derived to `v20-c4b6890f8-r564`.

Record: `WORKLOG.md` 261218.027; `INVARIANTS.md` r564; `DIAGNOSTIC.md` §59; `GREEDY-PURITY.md` §123;
`ENVIRONMENT.md` §59; `benchmarks/2026-12-18-hc-mix-q6k-exact.md`;
`archive/work/correctness-audit-2026-12-15/RESOLUTION-A1.md`.

### 261218.025 amendment (r563, GitHub issue #562): HOP-11 compute-buffer sharing declines Meta (`-sm tensor`) splits, block `0000`

**What it carries.**  `src/llama-context.cpp` (`llama_context::sched_shared_parent()`, block `0000`): before
the HOP-11 backend check, decline compute-buffer sharing when any backend of the split is
`GGML_BACKEND_DEVICE_TYPE_META`.  The Meta buffer (used by `-sm tensor`) always has a `.reset`
callback for its runtime `partial_sync_state`; with HOP-11 sharing (`d316259b1`, r546), every
`ggml_gallocr_alloc_graph()` on the target or draft reset the shared pool and bumped `pool->gen`,
invalidating the other context's graph.  `graphs reused` stayed 0 and the target/draft graph build + split +
allocation ran on every forward pass (a fixed ~12-13 ms per target pass, r545 -> r559 regression).  A
Meta split now declines sharing (`the split uses the Meta backend, not sharing its compute buffers`) and the
draft uses its own compute buffer; single GPU and `-sm layer` are unaffected (their simple CUDA buffers have
`.reset = NULL`, so sharing still reuses graphs).  No new env var, no block added or renumbered.

**Measured (gfx1201, 2x R9700 homogeneous, ROCm 10.2; Qwen4-35B-A3B UD-Q4_K_XL, `-sm tensor -fa on -c 8192
-b 2048 -ub 2048 -ctk q8_0 -ctv q8_0 --spec-type draft-mtp --spec-draft-n-max 3`, 128 tokens,
`ROCBLAS_USE_HIPBLASLT=0`).**  Pre-fix r562 default **121.9 t/s** (`-lv 4 graphs reused = 0`); r562 with
`LLAMA_SHARE_COMPUTE_BUFFERS=0` **162.9 t/s** (`graphs reused = 10`); fixed default **162.6 t/s**
(`graphs reused = 10`, Meta-decline line).  The bug affects homogeneous tensor splits as well as mixed pairs.

**Verified (tree `f497881ae5457e10fcedc0f1cc381b008ab26ca2`, derived tip `41ee00549`).**  Coherence
Qwen3.5-4B Q8_0 seed 42 3-GPU `-sm tensor` n20 `1c5d32ac537d` / n24 `7e6229b260f6`; canonical
`gate-prefill-logits.sh` **0.000017 / 99.922 %**; `gate-mtp-dev-rows.sh` PASS (`ef279d67a708`, 84/126);
`gate-spec-purity.sh` PASS (both caches, 3-GPU tensor, width probe maxdiff 0); `gate-meta-slot.sh` PASS;
`check-shlib-symbols.sh` 16/16; `check-gen-docs.sh` OK; whole-set `all` build rc 0.

**Tree.**  Block `0000` amended; `0001`-`0019` and `0300` replayed strictly; 21 default patches, no block
added or renumbered; tree `f497881ae5457e10fcedc0f1cc381b008ab26ca2`, derived tip `41ee00549`,
`release.json` re-derived to `v20-c4b6890f8-r563`.

Record: `WORKLOG.md` 261218.025; `INVARIANTS.md` r563; `archive/work/issue-562-multiar-spec-decode/README.md`.

### 261218.023 amendment (r562, GitHub issue #556): deterministic fast decode without `--mmproj` — guarded in-process KFD re-arm watchdog and 2 MiB host-pool VMAs, block `0012`

**What it carries.**  `ggml/src/ggml-cuda/moe-expert-cache.cu` (block `0012`, the rung that owns the current host-pool allocation/placement shape): (1) `pool_mmap_thp_alloc` returns a VMA whose start is 2 MiB aligned and whose length is a whole 2 MiB multiple (`POOL_MMAP_ALIGN`; map an extra alignment unit, then `munmap` head/tail), and the caller registers/munmaps the rounded `alloc_bytes`, so khugepaged has no non-huge boundary PMD to collapse in the 120 host-pool mappings and no KFD SVM invalidation / queue evict-restore fires; (2) a detached 0.5 s background poll (`MOE_HOST_POOL_KFD_REARM`, default on, Linux + `GGML_USE_HIP` only) starts once a host pool has been built and runs `open("/dev/kfd")` -> `AMDKFD_IOC_CREATE_PROCESS` -> `AMDKFD_IOC_RUNTIME_ENABLE(mode_mask=0)` -> `close()`, arming the fresh-KFD-context MES `SET_SHADER_DEBUGGER` state.  It is a compile-time no-op where the ioctls are absent and a runtime no-op on ENOTTY/EINVAL/ENOSYS; `close(fd)` frees the 4 KiB proc-ctx BO each cycle.  `MOE_HOST_POOL_KFD_REARM=0` is the kill-switch (`DIAGNOSTIC.md` §1.2.1).  The fast state is a MES firmware side effect, not a documented API; the durable fix is kernel-side (`archive/work/issue-556-mmproj-speed/README.md` §10).

**Why block `0012`.**  On r561 the saved change's context first applies cleanly at the block `0012` rung (the layer that adds the current host-pool allocation context), not at `0008`; the fix was amended there via a fixup commit and `git rebase --autosquash`, replaying `0013`-`0019` and `0300` with no conflicts (no `recut-chain.py` attribution churn; no block added, renumbered or removed).

**Validated (r561 + fix tree `2e206a2fa60e1228d15a6e05f8439ade373e76cc`, derived tip `91bc74788`, gfx1201/ROCm 10.2, 1x R9700, default khugepaged 10000, `MOE_EXPERT_HEATMAP=load`).**  600-token `nomm`: **86.18 / 86.20 / 86.19 t/s**; warm 300 / req 150 armed 83.73 / 80.37 t/s against kill-switch 47.68 / 48.45; greedy text identical slow vs armed (warm `6995c0ac22918f50`, req `6d8e92f7eb613b1a`); `--spec-type draft-mtp` 600 tokens **127.90 t/s** (`ab81eb194c3922c3`).  All 120 host-pool VMAs 2 MiB aligned with 2 MiB-multiple length and fully huge; `evicted_ms` 0 across a 14 s idle (past the khugepaged grid) plus a request; GTT 34,619,392 B unchanged across health/idle/request (no leak).  Gates: `validate-set.sh` PASS (strict 21/21, tree match, closure 0, syntax 66, rung 0 unexplained / 1 new env); `check-rung-file-sets.py --old v20-c4b6890f8-r561` 0 unexplained / 1 new; `gate-host-pool.sh` **60/60**; `gate-moe-residency-repro.sh` PASS (8/8 claim `86b796d314e3`); `gate-prefill-logits.sh` **0.000017 / 99.922 %**; `gate-moe-promise.sh --seq-only` PASS (`stale=2304`); `check-shlib-symbols.sh` 16/16; `check-gen-docs.sh` OK; `check-gpu-faults.sh` clean; whole-set `all` build rc 0.  `gate-moe-promise.sh`'s `fault` arm is not runnable on this single-R9700 box (the identity arena needs >= 2 R9700s).

**Tree.**  Block `0012` amended; `0000`-`0011`, `0013`-`0019` and `0300` replayed strictly; 21 default patches, no block added or renumbered; tree `2e206a2fa60e1228d15a6e05f8439ade373e76cc`, derived tip `91bc74788`, `release.json` re-derived to `v20-c4b6890f8-r562`.

Record: `WORKLOG.md` 261218.023; `INVARIANTS.md` r562; `DIAGNOSTIC.md` §1.2.1; `archive/work/issue-556-mmproj-speed/README.md` §12; `wip/CAMPAIGNS.md`.

### 261218.014 amendment (r560, GitHub issue #560, @DanoPTT): narrow-2 only for an UNSHARED draft, block `0000`

**What it carries.**  `src/llama-context.cpp` (block `0000`): the narrow-2 floor re-affirm in `sched_reserve()`
and the narrow-2 routing in `graph_reserve()` / `prepare_ubatch()` require `!sched_child`.  An upstream
HOP-11 shared-buffer draft (`sched_child`, active by default since r551) allocates in its parent's shared
compute pool, so `backend_buf_exp_size` is the PARENT's wide prefill layout; pinning narrow-2 from it charged
the MoE expert arena the target's full layout as draft compute (3.06 GiB pinned, 1172 MiB of arena evicted on
the reporter's Flash-Next IQ4_XS host-expert server shape).  A shared draft now pins no narrow-2 region and
uses the shared pool directly; an unshared draft (`LLAMA_SHARE_COMPUTE_BUFFERS=0` or a refused share) keeps
the old narrow-2 path.  No new env var and no block change.

**Measured (gfx1201, local R9700, ROCm 10.2; `-c 262144 -np 2 --kv-unified -ncmoe 47 --host-experts pool
-b 8192 -ub 8192 --spec-type draft-mtp --spec-draft-n-max 3`, Flash-Next IQ4_XS + shared Q4_K_M MTP).**
Pre-fix r559: narrow-2 3.06 GiB, 1172 MiB arena evicted (`12399.1 -> 12265.9 MiB`), 400-token decode 43.09
t/s; fixed r560: no narrow-2 pin (`13555.2 -> 13407.6 MiB`), decode **47.87 t/s (+11.1 %)**, byte-identical
greedy text `1277 chars sha256[:16] 2a4844a9c5299932`, acceptance `0.64059`.  Canonical prefill-logit
**0.000017 / 99.922 %**; `gate-mtp-dev-rows`, `gate-moe-residency-repro --quick`, `gate-mtp-hnorm`,
`gate-spec-purity`, `check-shlib-symbols` 16/16, `check-gen-docs`, clean GPU journal, `validate-set.sh` PASS;
remote gfx1100 (`fingon`) and gfx1151 (`halo`) builds rc 0 with no narrow-2 pin on Qwen3.6-35B-A3B Q8_0 +
`draft-mtp`.  Tree `8af158fa5302c9d23fe19d9f2d252fb26d99d6b7`, derived tip `7cb3a4b40`.

Record: `WORKLOG.md` 261218.014; `INVARIANTS.md` r560; `DIAGNOSTIC.md` §1.3;
`benchmarks/2026-12-18-issue-560-draft-shared-compute.md`; `archive/work/issue-560/`.

### 261218.016 amendment (r561, contributor PR #559, register @zhq445078388): disk prompt-cache hardening on upstream `--cache-disk`, blocks `0012` + `0016` + `0019`

**What it carries.**  Built on upstream's `server_prompt_cache_disk` (`571cefad8`), no new CLI flag and no new
environment variable:

* **Block `0012` (`src/llama-context.cpp`, `llama_state_seq_compat_id`)**: hashes the resolved
  `rope_scaling_type`, `flash_attn`, `kv_unified`, `offload_kqv`, `op_offload`, `n_batch`, `n_ubatch`,
  `n_threads`, `n_threads_batch`, `rs_replay`, `spec_draft_kv_window`, `kv_region_pool`, `kv_resident_cells`,
  `mtp_draft_vocab`, `moe_random_routing`, `kq_mask_derived`, the `fused_*` flags, and per-layer
  `get_rope_params_indexer()` when `indexer_head_size > 0`.  KV rotation (`n_rot_k`/`n_rot_v`, covering
  `LLAMA_ATTN_ROT_DISABLE` and `llama_model_set_attn_rot()`) was already in the memory layout hash.
* **Block `0016` (`tools/server/server-slot-sched.cpp`, `server-context.cpp`, `tests/test-server-component.cpp`)**:
  the 16-hex compat id extends with `split_mode`, `tensor_split`, `n_gpu_layers`, `n_cpu_moe`, `main_gpu`,
  device names/descriptions, `-ot`, `--override-kv`, `n_batch`/`n_ubatch`, `wmma_verify`, `kv_region_pool`,
  `kv_resident_cells`, draft geometry, and **the runtime environment namespaces as a sorted scan** (`GGML_*`,
  `LLAMA_*`, `MOE_*`, `MTP_*`, `MTMD_*`, `HIP_*`, `ROCR_*`, `ROCBLAS_*`, `HSA_*`, `AMD_*`, `GPU_*`, `CUDA_*`,
  `ROCM_*`, `OMP_*`, `KMP_*`, `HCC_*` plus `LD_LIBRARY_PATH`/`LD_PRELOAD`/`XDG_CACHE_HOME`/`HOME`/`USERPROFILE`).
  The cache header moves to version 3 with a streaming XXH3-64 checksum over main/drft/checkpoint
  headers+bytes (appended at offset 56, keeping earlier offsets), `read_bytes`/`write_bytes` loop in 64 MiB
  chunks for states above 2 GiB, legacy v2 files are rejected and removed, and `destroy()` resets the prompt
  cache after `flush_prompt_cache()` when `--cache-disk` is active, releasing the L1 RAM on sleep.
  `test-server-component` gains compat sensitivity and env probes, 1-bit payload/header corruption rejection
  and legacy-v2 rejection.  Gate `scripts/gate-cache-disk.sh` (gate **73**) drives the CLI end to end.
* **Block `0019`**: hashes the resolved two-lane prefill geometry (`cparams.prefill_lanes`,
  `params.two_lane_prefill`) and carries the matching compat test, because that layer introduces those fields
  (keeping block closure at 0).

**Corrections at the fold.**  The submission's README claimed an "audited 209 live env vars" allow-list; it
omitted numeric/kernel-selection knobs documented as text/residency carriers or non-bit-identical, including
`MOE_EXPERT_CACHE_MIB`, `MOE_EXPERT_CACHE_MIB_TOTAL`, `MOE_EXPERT_HEATMAP`, `MOE_EXPERT_PREFILL_IN_PLACE`,
`MOE_HOST_POOL_MIB`, `GGML_CUDA_CUBLAS_WS_MIB`, `GGML_CUDA_ROCBLAS_DEVMEM_MIB`,
`GGML_HIP_FA_TILE_GQA6_FOLD` (explicitly not bit-identical by construction) and `LLAMA_SPEC_ALIGN_WIDTH_BAND`.
The fold replaces the allow-list with a sorted scan of the runtime environment namespaces, so a new knob
cannot silently bypass the compat id; the `test-server-component` probes and `gate-cache-disk.sh` arms cover
the previously missing switches (`MOE_EXPERT_CACHE_MIB`, `MOE_EXPERT_HEATMAP`,
`GGML_HIP_FA_TILE_GQA6_FOLD`).  The dynamic MoE heat-map sidecar/auto arena is not hashed; the limitation and
the cross-restart pin are documented in `ENVIRONMENT.md` §15.  The wrong repo issue-#538 tag was removed from
the gate's shared-prefix arm.  The submission's r557 base was retargeted to r560 and the gate's Qwen4 arm
now defaults to the local Q4_K_M shard and SKIPs loudly if absent.

**Verification (r561 tree `c93487d89b95953e215972f38e0d4e1cded946af`, gfx1201/ROCm 10.2).**  See
`WORKLOG.md` 261218.016: `validate-set.sh` PASS (strict 21/21, closure 0, syntax 66, rung 0 unexplained),
`test-server-component` 76/76 (554 assertions, 0 failures), `gate-cache-disk.sh` **PASS 18/18** (including
the three added env arms), coherence/prefill-logit/block-0016 server gates and remote gfx1100/gfx1151 builds.

Record: `WORKLOG.md` 261218.016; `INVARIANTS.md` r561; `CONTRIBUTORS.md`; `MANIFESTS.md` gate 73;
`scripts/README.md`; `archive/work/prompt-cache-disk-hardening-r557/`.

### 261218.012 amendment (r558, correctness audit A7): exact gfx11 routed MMB path for IQ4_NL/IQ4_XS, block `0006`

**What it carries.**  `ggml/src/ggml-cuda/mmb.cu` adds exact per-32 `Q8_1 x IQ4_NL/IQ4_XS` INT8-WMMA routed
GEMM and fused `gate+up+SwiGLU` kernels on the gfx11 16-byte fragment shim (`mmb_routed_exact_gemm_kernel`,
`mmb_routed_exact_glu_kernel`), reusing the exact Q8_1 activation cache/quantiser, with big `BM=128/BN=128`
and small `BM=64/BN=32` descriptor tiles and register prefetch.  On RDNA3 `ggml_cuda_mmb_supported_mmid`
admits only `IQ4_NL`/`IQ4_XS`; every other routed weight type stands down to stock MMQ (the BF16 routed tile
is never a default on gfx11; RDNA4's opt-in routed BF16 row is unchanged and default off).  RDNA3/RDNA3_5
default `routed_thresh`/`glu_thresh` to 64 (RDNA4 keeps 32), and default `c.routed = 1` on RDNA3/RDNA3_5
(including RDNA3_0 from r559: gfx1100 default `-0.000004 / 100.000 %` vs stock, `+7.2 / +7.5 %` pp2048/4096).  `GGML_CUDA_MMB_ROUTED=0` is the exact stock
fallback; `MMB_ROUTED_EXACT_CENSUS` under `MMB_LOG=1` is the non-vacuity census.  `tests/test-backend-ops.cpp`
adds `MUL_MAT_ID`/`MUL_MAT_FUSION` IQ4_NL/IQ4_XS cases at n=512 (both tile classes, skip=0/1, fused GLU).
The r557 skipped-slot zeroing contract is unchanged; no new env var.

**Measured (r558 tree `d9f6759c548b332f2a87776b6473fb76ef2f6e39`, derived tip `186f10240`; r559 default extension on gfx1100 measured at tree `cfea753bb83f4aaff27a8a29d9713807f41b4603`, derived tip `940baeec1`).**  On gfx1151
(`Qwen3.6-35B-A3B-IQ4_XS.gguf`, corpus `prompts/kld-corpus-35b-in-domain.txt`, ctx 2048 x 8 chunks, ub 2048,
1 device, `ROCBLAS_USE_HIPBLASLT=0`, base `GGML_CUDA_MMB_ROUTED=0`): r557 default **0.017507 / 97.764 % FAIL**;
r558 default **-0.000004 / 100.000 % PASS**; greedy text default == fallback `5fe88dd55819...`; `MUL_MAT_ID`
**1617/1617** and targeted `MUL_MAT_ID`/`MUL_MAT_FUSION` **16/16** with census
`MMB_ROUTED_EXACT_CENSUS dev=0 exact_per32=1 launches=32 ...`.  `llama-bench --lazy-mode off` (3 rounds,
pp512/2048/4096): r558 default 2279.14/2690.39/2626.59 vs r557 default 2220.47/2695.07/2622.12 (RMS +2.6 / -0.2 /
+0.2 %) and vs `MMB_ROUTED=0` 2021.33/2382.92/2321.88 (+12.7 / +12.9 / +13.1 %).  RDNA4: canonical prefill-logit
**0.000017 / 99.922 %**, `gate-mmb-fp8.sh` and `gate-mmb-i8.sh` PASS, `check-shlib-symbols.sh` 16/16,
`check-gen-docs.sh` OK, `check-gpu-faults.sh` clean, `validate-set.sh` PASS, whole-set `all` build rc 0.
Record: `benchmarks/2026-12-18-rdna3-mmb-exact-routed.md`, `archive/work/rdna3-mmb-exact-routed/`.

### 261218.010 amendment (r557): exact per-32 Q8_1 x INT8-WMMA dense kernels on gfx11, and routed MMB skipped-slot zeroing, block `0006`

**What it carries.**  `ggml/src/ggml-cuda/mmb.cu` (block `0006`) adds the gfx11 (RDNA3/RDNA3.5) fragment map beside
the gfx12 one behind explicit `RDNA4`/`RDNA3` guards: the 16-byte `v4i` fragment carries the whole K row
(duplicated across wave halves), loaded as two 8-byte words so `LD=72` stays 8-byte aligned, with accumulator
`m = 2*e + hi` and `n = l16` (gfx12 keeps its 8-byte `v2i` fragment, `8*hi` half split and `m = 8*hi + e`).
The four existing exact per-32 `Q8_1 x INT8-WMMA` paths (`Q5_0`, `Q8_0`, `IQ4_NL`, `IQ3_S`, standalone GEMM and
fused dense `gate+up+SwiGLU`) and their launch asserts now accept RDNA3 as well as RDNA4, default ON; the
existing per-type kill switches (`GGML_CUDA_MMB_{Q50,Q80,IQ4NL,IQ3S}_I8`/`_GLU`/`_MIN_T`) and censuses are
reused.  On gfx11 the explicit generic dense opt-in (`GGML_CUDA_MMB_DENSE=1` or `DENSE_TYPES` selecting the
type) makes the exact path yield for that type and restores the pre-S10 BF16 tile; default/unset, `DENSE=0` and
`MMB=0` stay exact (stock MMQ for types without an exact kernel, including `Q6_K` `output.weight` on the
measured model).  `ggml_cuda_mul_mat_id_mmb` and `ggml_cuda_mul_mat_id_mmb_glu` now pass the real destination
and strides to `ggml_cuda_launch_mm_ids_helper`, so skipped slots (`id = -1`) are zeroed instead of left
unwritten (a pre-existing r556 gfx1151 routed-MMB failure found during validation; `MUL_MAT_ID` 1609/1609).
`tests/test-backend-ops.cpp` adds `1536x1536` `MUL_MAT` cases for `IQ4_NL`/`Q5_0`/`IQ3_S` so both tile
geometries are reached on gfx1100 (`nsm*2 = 96`) at the default `min_t=128`.

**Measured (tree `104b15260eec61035db9a9e8a329195457e3ed7d`, derived tip `1ce209c0e`, both gfx11 boxes unless
noted).**  On the 27B Q5_0 GDN point (`prompts/kld-corpus-35b-in-domain.txt`, ctx 2048 x 8 chunks, ub 2048,
1 device, `ROCBLAS_USE_HIPBLASLT=0`, base `GGML_CUDA_MMB=0` / base-a8): default reads **-0.000005 / 100.000 %
PASS** on both boxes; `GGML_CUDA_MMB_DENSE=1` preserves **0.015982 / 96.848 % FAIL** on both.  Census on both:
`MMB_Q50_CENSUS ... gemms=496 dense_128=272 dense_64=96 glu_pairs=64 fallback=0(...)`.  `test-backend-ops` on
both: `MUL_MAT` q5_0 68/68, q8_0 133/133, iq4_nl 98/98, iq3_s 61/61, `MUL_MAT_FUSION` q5_0/iq4nl/iq3s 1/1 and
q8_0 162/162, `MUL_MAT_ID` 1609/1609 (gfx1151 `skip=1` 460/460, fusion `skip=1` 337/337); same-seed greedy
text default == `MMB=0` `96 chars sha=db556809f0e6` on both.  `llama-bench --lazy-mode off` (2 interleaved
rounds, pp512/2048/4096): gfx1100 r557 default vs r556 default **+3.9 / +6.6 / +6.6 %** and vs old BF16 opt-in
**+3.5 / +3.2 / +3.0 %**; gfx1151 vs r556 default **+37.5 / +16.9 / +16.2 %** and vs old BF16 opt-in
**+8.6 / +7.7 / +6.8 %**.  Local RDNA4: canonical prefill-logit **0.000017 / 99.922 %**, `gate-mmb-fp8.sh` and
`gate-mmb-i8.sh` PASS, coherence `1c5d32ac537d`, `check-shlib-symbols.sh` 16/16, `check-gen-docs.sh` OK,
`check-gpu-faults.sh` clean, `validate-set.sh` PASS (strict 21/21, tree match, closure 0, rung 0 unexplained /
2 new defines, credit clean).  Record: `benchmarks/2026-12-18-rdna3-mmb-exact-dense.md`,
`archive/work/rdna3-mmb-exact-dense/`.

**Tree.**  Block `0006` amended; blocks `0000`-`0005`, `0007`-`0019` and `0300` replayed strictly; 21 default
patches, no block added or renumbered; tree `104b15260eec61035db9a9e8a329195457e3ed7d`, derived tip
`1ce209c0e`, `release.json` re-derived to `v20-c4b6890f8-r557`.

### 261218.008 amendment (r556, correctness audit A8): the non-RDNA4 generic BF16 MMB dense path reverts to opt-in, block `0006`

**What it carries.**  `ggml/src/ggml-cuda/mmb.cu` (block `0006`): `mmb_dense_flag()` now defaults false on every arch (it was true on non-RDNA4 and false on RDNA4), and `mmb_dense_tmask()` returns `0` on non-RDNA4 instead of `~0ull` so `mmb_dense_type_ok()` no longer admits every quantized type while the flag is off.  `GGML_CUDA_MMB_DENSE=1` restores the pre-S10 generic dense path (all quantized types and BF16 dense weights), `=0` forces it off, `GGML_CUDA_MMB_DENSE_TYPES=<csv>` opts in individual types.  RDNA4's dense set (`Q4_1`), the RDNA4 exact per-32 Q8_0/IQ4_NL/Q5_0/IQ3_S paths and the routed/HC paths are untouched; only the comments change around the r532/r533 debt notes.

**Why.**  Correctness audit A8 (`archive/work/correctness-audit-2026-12-15/AUDIT-r542.md`): on gfx1100 (`fingon`) and gfx1151 (`halo`) the generic BF16 dequantizing dense tile served every quantized type (`Q5_0`, `Q6_K`, `Q5_K`, `Q4_K`, `Q8_0`, `IQ*`, FP4, ...) and failed the 0.005 / 98.0 % prefill-logit limits on the confident 27B Q5_0 GDN point (`/home/stew675/models/Qwen3.8-27B-Q5_0.gguf`, `prompts/kld-corpus-35b-in-domain.txt`, ctx 2048 x 8 chunks, ub 2048, 1 device, `ROCBLAS_USE_HIPBLASLT=0`, base `GGML_CUDA_MMB=0`, base PPL 2.5097): **0.015982 / 96.848 %** on both.  A path over the limits is not a default; the faster pre-S10 path stays available behind the existing opt-in switch.

**Measured (tree `ece748036456367d26483e1d558e72c5c44a596e`, derived tip `44bdd6682`, both gfx11 boxes unless noted).**  Default vs same-tree `GGML_CUDA_MMB=0` reads **-0.000005 / 100.000 % PASS** on both boxes; `GGML_CUDA_MMB_DENSE=1` vs the same base preserves **0.015982 / 96.848 % FAIL** on both.  `GGML_CUDA_MMB_LOG=1` generic dense launches: default 0, opt-in 80 (cap); greedy text default == `MMB=0` == opt-in `595 chars sha=4851e9241294` on both; `test-backend-ops -o MUL_MAT type_a=q5_0` passed default and opt-in.  `llama-bench --lazy-mode off` (2 interleaved rounds, pp512/2048/4096) default vs opt-in: gfx1100 -1.9 / -3.6 / -3.5 %, gfx1151 -23.1 / -7.4 / -8.0 %.  Local RDNA4: canonical prefill-logit **0.000017 / 99.922 %**, `gate-mmb-fp8.sh` and `gate-mmb-i8.sh` PASS, `validate-set.sh` PASS, whole-set `all` build rc 0, `check-shlib-symbols.sh` 16/16.  Record: `benchmarks/2026-12-18-rdna3-mmb-bf16-dense-default-off.md`.

**Tree.**  Block `0006` amended; blocks `0000`-`0005`, `0007`-`0019` and `0300` replayed strictly; 21 default patches, no block added or renumbered; tree `ece748036456367d26483e1d558e72c5c44a596e`, derived tip `44bdd6682`, `release.json` re-derived to `v20-c4b6890f8-r556`.

### 261218.006 amendment (r555, correctness audit A4): `GGML_CUDA_MOE_KQ_F16` reverts to opt-in and is decoupled from the exact INT8-WMMA IQ path, blocks `0006` + `0012` (plus `common-context.cuh`'s census comment in `0006`)

**What it carries.**  `mmq-moe-kq-f16.cu` (block `0006`): `ggml_cuda_moe_kq_f16_mode()` now defaults OFF (`GGML_CUDA_MOE_KQ_F16=1` opts in), the k-quant `type_ok` predicate requires that mode while the IQ/Q2_0 predicate stays the default-on exact path (`GGML_CUDA_MOE_KQ_I8_IQ=0` restores stock MMQ, `GGML_CUDA_MOE_KQ_F16_IQ=1` still selects the opt-in f16 IQ arm), the fused-GLU admission no longer requires the k-quant mode, and the host guard admits when any of the three paths is enabled.  `common-context.cuh` (block `0006`) updates the `moe_kq_census` comment; `mmq.cu` (block `0012`) drops the k-quant-only mode clause from the triple-fusion matcher and updates the two call-site comments.  The default tree is the exact chain again: the bit-identical int8 kernel (`mmq-moe-kq.cu`) for Q4_K / Q5_K, routed MMQ for Q6_K, and the exact INT8-WMMA IQ path for IQ/Q2_0.

**Why.**  Correctness audit A4 (`archive/work/correctness-audit-2026-12-15/AUDIT-r542.md`): the r494 default flip was accepted on an unconfident flip A/B (0.024373 / 94.941 % at base PPL 8.04) plus the direction argument.  At confident in-domain points the exact-fallback A/B **fails the 0.005 / 98.0 % limits**: **0.007674 / 97.434 %** on Qwen4-35B-A3B UD-Q4_K_XL (ctx 2048 x 8, ub 2048, base PPL 2.0085; same-kernel ubatch control 0.007690 / 97.067 %) and **0.020436 / 97.886 %** on the all-Q6_K Qwen3.6-35B-A3B UD-Q6_K point (base PPL 1.4920).  A per-type sweep found no safe subset (Q4_K-only 0.007947 / 97.226 %, Q5_K-only 0.007760 / 97.397 %, Q6_K-only 0.002803 / 98.448 % on Qwen4's down-only Q6_K, but the all-Q6_K point fails).  The r494 direction argument is confirmed against a BF16 baseline of Qwen4-35B-A3B (int8 KLD 0.016493 / 96.029 % vs f16 0.015559 / 96.053 %) and is preserved on the opt-in arm; a path over the limits is not a default.

**Measured (gfx1201, 2 devices `-sm layer -fa 1`, `--lazy-mode off`, `ROCBLAS_USE_HIPBLASLT=0`).**  `llama-bench -p 512,2048 -n 64 -r 5`: default pp512 4231.56 / pp2048 4303.65 / tg64 78.17 t/s; `GGML_CUDA_MOE_KQ_F16=1` pp512 4602.71 (+8.8 %) / pp2048 4675.00 (+8.6 %) / tg64 78.07 (flat).  `MOE_KQ_CENSUS`: default `f16=0 int8=58/36` (dev0/dev1), opt-in `f16=42/38 f16_glu=21/19` (Qwen4 Q4_K_XL), `GLU=0` `f16_glu=0`; IQ exact default same-tree 0.000000 / 100.000 % vs `I8_IQ=0` (`f16=68/64/60 f16_glu=34/32/30`).  `test-backend-ops -o MUL_MAT_ID` 1609/1609 both default and opt-in; width probe PASS maxdiff 0 both; MTP plain == draft-mtp `474178b72629` (acceptance 0.56552).  Record: `benchmarks/2026-12-18-moe-kq-f16-default-revert.md`.

**Tree.**  Blocks `0006` and `0012` amended; blocks `0001`-`0005`, `0007`-`0011`, `0013`-`0019` and `0300` replayed strictly; 21 default patches, no block added or renumbered; tree `8f841f7c33003553aeceaca86946d3563ee18fda`, derived tip `19156368d`, `release.json` re-derived to `v20-c4b6890f8-r555`.

### 261218.003 amendment: issue #557 -- Windows+HIP build stop, `ggml_cuda_win32_flush_active_comm` declared once in `mm.cuh` with external linkage (register @noctrex), blocks `0000` + `0016`

**What it carries.**  GitHub issue #557 (`@noctrex`, Windows 11 ROCm 10.2 clang HIP, `gfx1100`,
`GGML_HIP_NO_VMM=ON`) reported two compile stops in code guarded by `#if defined(_WIN32) && defined(GGML_USE_HIP)`:
(1) block `0016`'s r522 `ggml_cuda_host_malloc` hook calls `ggml_cuda_win32_flush_active_comm` at `ggml-cuda.cu:256`,
before its `static` forward declaration at line 505; (2) block `0000`'s `mm.cu` call sites
(`ggml_cuda_mul_mat_cublas_impl` and the two `mul_mat_id` syncs) call the same function, defined `static` in
`ggml-cuda.cu` (~line 10052) with no header declaration, so `mm.cu` could neither compile nor link.  The fix, as
proposed in the report: block `0000`'s `ggml/src/ggml-cuda/mm.cuh` declares
`void ggml_cuda_win32_flush_active_comm(int kind);` under the same guard (both TUs include `mm.cuh`); block `0016`
deletes the `static` forward declaration in `ggml-cuda.cu`'s declaration block and drops `static` from the
definition, giving it external linkage within `ggml-hip.dll` while the comm state, `comm_register`/`comm_unregister`
and `ggml_cuda_graph_capture_active` remain `static`.  No behaviour changes on Linux or non-HIP Windows; every
line stays inside the guard.

**Assessment and record.**  Reproduced here with the real TU compile flags plus
`-D_WIN32 -U__linux__ -fms-extensions -fdeclspec -fsyntax-only`: pre-fix the parser reports `ggml-cuda.cu:256` and
`mm.cu:153/1192/1229` (plus the two pre-existing `_putenv_s` errors in `ggml-cuda.cu`), post-fix `mm.cu` is rc 0 and
`ggml-cuda.cu` has no diagnostic at the touched lines.  The r512 fold's Windows-target parse was vacuous because it
omitted `-DGGML_USE_HIP`, so the entire guard compiled out; the build's own compile defines must be kept.  Linux
full-TU preprocessed token streams (`-E -P`) are byte-identical before/after for both TUs.  Blocks `0000` and `0016`
amended; all other blocks replayed strictly; derived tree `70a759df0eccd641ef2025083bea1ef4bedc41a8`, derived tip
`75439d071`, `release.json` re-derived to `v20-c4b6890f8-r554`.

**Validation here (tree `70a759df0eccd641ef2025083bea1ef4bedc41a8`, derived tip `75439d071`; gfx1201, ROCm 10.2
unless noted).**  `validate-set.sh` **OK** (strict 21/21 fresh tarball, tree match, closure 0, syntax 66 == ratchet,
credit clean, rung 0 unexplained / 2 new); whole-set `all` build rc 0; `check-shlib-symbols.sh` 16/16;
`check-gen-docs.sh` OK; `gate-optional-build.sh` SKIP (0 artifacts); `build-containers.sh --check-module --force`
covers all 11 image arches; coherence Qwen3.5-4B Q8_0 seed 42 1 GPU and 3-GPU `-sm tensor` n20 `1c5d32ac537d` / n24
`7e6229b260f6` == r553; canonical `gate-prefill-logits.sh` **0.000017 / 99.922 %**; gfx1100 (`fingon`) and gfx1151
(`halo`) `all` builds rc 0 with Qwen3.5-4B Q8_0 coherence `1c5d32ac537d` on halo; GPU journal clean.  The reporter's
Windows 11 build/run remains theirs.

Record: `WORKLOG.md` 261218.003; `INVARIANTS.md` r554; `CONTRIBUTORS.md` (issue #557).

### 261218.001 amendment: four RDNA4 pieces from PR #554 -- exact WMMA accumulation, narrow dense MMQ tiles, default-on GQA-6 prefill attention, opt-in exact hi/lo GDN prefill (contributor PR #554, register @katalystnord), blocks `0003` + `0004` + `0005` + `0012`/`0014` glue

**What it carries.**  Contributor PR #554 (`@katalystnord`, register in `CONTRIBUTORS.md`) folded into the
layer blocks that own the lines: block `0003` gains the RDNA4 int8 WMMA accumulation trick (each K block starts
its int32 accumulator at the bits of `1.5 * 2^23` and converts to float by subtracting `12582912.0f`, which is
exact while `|sum| <= 2^19` and takes a dual-issuable `v_sub_f32` instead of `v_cvt_f32_i32`) and the dense RDNA4
narrow-J rule (when the default launch has fewer than `nsm/4` tiles, take the narrowest valid J; each output keeps
its K-block sum order); block `0004` gains `fattn-prefill-rdna4.cu/.cuh` -- a GQA-6 head-256 prefill attention
kernel over q8_0 K and q8_0/q4_0 V, **default ON on RDNA4** with `GGML_CUDA_PP_ATTN=0` as the kill switch (the
previous tile/MMA dispatch), plus 21 `test-backend-ops` `FLASH_ATTN_EXT` cases; block `0005` gains
`gated_delta_net_chunked_hilo.cu`, the **opt-in** (`GGML_CUDA_GDN_HILO=1`, default off) exact hi/lo bf16 chunked GDN
prefill kernel (S_v = 128, f32 q/k/v, RDNA4; replay ops stay on the other kernels), with its declaration and
dispatch in block `0012` and the `fattn.cu` call in block `0014` (the glue-hunk rule: those are the rungs that own
the lines the two call sites edit; closure stays 0).  Blocks `0006`-`0011`, `0013`, `0015`-`0019` and `0300` replay
strictly; 21 default patches, no block added or renumbered.

**Assessment.**  The PR's claims reproduce on the primary box (gfx1201, R9700, ROCm 10.2): `MUL_MAT` 3068/3068,
greedy text bit-identical to r552 on Qwen3.8-27B IQ3_S (`37d23b4253ec`) and Qwen3.5-4B Q8_0 (`7386359e5dac`),
prefill pp512 1388 -> 1424 t/s (+2.6 %) and pp2048 1291 -> 1319 (+2.2 %) for the MMQ pair; the GQA-6 prefill
kernel `FLASH_ATTN_EXT` 7843/7843 (`PP_ATTN=0` same), mixed-KV-quant build 7872/7872, q8_0 K/V prefill pp4096
1383.8 -> 1419.1 (+2.5 %) and pp16384 1189.3 -> 1248.7 (+5.0 %), and `gate-prefill-logits.sh --family-switch
--ab "GGML_CUDA_PP_ATTN=0"` at ctx 2048 / chunks 10 reads mean KLD **0.002208 / same-top-p 98.798 %** against the
same-kernel ubatch control **0.002313 / 98.729 %** (absolute limits 0.005 / 98.0 % both pass); the hi/lo GDN
kernel `GATED_DELTA_NET` 118/118 on both arms and op-level NMSE **~1.5e-12** vs default bf16 **~4.9e-7**
(~1e-6 vs ~1e-3 RMS).  The PR's q4_0-V path is unreachable on the default `GGML_CUDA_FA_QUANTS` build (as the PR
notes); the mixed-pair variant build exercises it (`7872/7872`).  It chose default-off for `0004`'s GDN kernel on
purpose: it tightens B1 (`GGML_CUDA_GDN_CHUNKED_BF16`, already inside the prefill-logit limits), not any Tier
A/A8 item in `archive/work/correctness-audit-2026-12-15/`, so it ships as an opt-in exactness arm, not a default.  One
recorded nit: the PR's `0001` note says every K block converts, while the `q2_K` WMMA path still uses the original
`(float) C.x[l]`; not a correctness defect and not in the tested quant families.

**Where it landed / tree.**  Blocks `0003`/`0004`/`0005` amended, blocks `0012`/`0014` glue hunks added, all other
blocks replayed strictly; derived tree `00234bdecdd079f5d923ed46226d9c5572dab8a9`, derived deterministic tip
`cee87d33a`; `release.json` re-derived to `v20-c4b6890f8-r553` (20 official + 1 temporary, 0 optional).
`GGML_CUDA_PP_ATTN` (default-on kill switch) is `DIAGNOSTIC.md` §8; `GGML_CUDA_PP_ATTN_MIN_Q` and
`GGML_CUDA_PREFILL_CHUNK` are `ENVIRONMENT.md` §8; `GGML_CUDA_GDN_HILO` is `DIAGNOSTIC.md` §9.

**Validation here (tree `00234bdecdd079f5d923ed46226d9c5572dab8a9`, derived tip `cee87d33a`; gfx1201, ROCm 10.2 unless
noted).**  `test-backend-ops`: `MUL_MAT` 3068/3068, `FLASH_ATTN_EXT` 7843/7843, `GATED_DELTA_NET` 118/118 (default
and `GGML_CUDA_GDN_HILO=1`; mixed-quant build `FLASH_ATTN_EXT` 7872/7872); `gate-prefill-logits.sh --family-switch
--ab "GGML_CUDA_PP_ATTN=0" --kv q8_0 --ctx 2048 --chunks 10` **PASS** (0.002208 / 98.798 %, control 0.002313 /
98.729 %); canonical prefill-logit **0.000017 / 99.922 %**; `gate-spec-purity.sh` **PASS** (plain == draft-mtp on
q8_0 and bf16, 3-device `-sm tensor`, width probe maxdiff 0); coherence Qwen3.8-27B IQ3_S `37d23b4253ec` and
Qwen3.5-4B Q8_0 `7386359e5dac` == r552; `gate-gqa6-fold.sh` arms A/B PASS on RDNA4 (arm C base absent, fold
untouched); gfx1100 (`fingon`) and gfx1151 (`halo`) `all` builds rc 0 with Qwen3.5-9B/4B default ==
`GGML_CUDA_PP_ATTN=0` == `GGML_CUDA_GDN_HILO=1` (`0fcee4c7c9cb` / `7e6229b260f6`).  `validate-set.sh` **OK** (strict
21/21 fresh tarball, tree match, closure 0, syntax 66 == ratchet, credit clean, rung 0 unexplained / 2 new); GPU
journal clean over the gate windows.  Release sign-off gates remain as recorded in `WORKLOG.md`.

Record: `WORKLOG.md` 261218.001; `INVARIANTS.md` r553; `archive/work/rx9070-rdna4-pieces-r551/DELIVERY.md`.

### 261217.027 amendment: the r441 PLE conv fold lets the graph's CONCAT node run normally (TODO #476), block `0007`

**What it carries.**  `ggml/src/ggml-cuda/ple-conv.cu`'s `ggml_cuda_ple_conv_try_fuse` no longer intercepts
`GGML_OP_CONCAT`; only the tap `CONT` fusion runs (`ggml_cuda_ple_conv_match_at_tap`).  The graph's regular
vectorized CUDA CONCAT computes the window that the fused `from_concat` kernel reads (and that the state-tail CPY
reads through its tail view), so the scalar one-thread-per-element `ple_concat_tail` writer is no longer
launched.  Blocks `0008`-`0300` replay strictly; 21 default patches, no block added, no block renumbered,
closure 0 (the fold does not name the block-0012 `from_concat` field).

**Measured / verified here (tree `90df49dea1d9a77210e7ea8c5842f9049a85e36e`, derived tip `8d88df703`; gfx1201,
ROCm 10.2).**  Op-level `rocprofv3` on the 5.2K-token prose prefill, `-ub 2048`: PLE kernel subsystem
**61.10 ms -> 19.23 ms** (`ple_concat_tail` 43.30 ms + `ple_conv_kernel` 17.81 ms -> regular
`concat_transposed_src1_dim0` 2.59 ms + `ple_conv_kernel` 16.63 ms).  End-to-end Qwen4-35B-A3B Q8_0, 3 GPUs
`-sm tensor`, `-b 2048 -ub 2048 -p 512,2048 -n 1000 -r 5`, two interleaved rounds: old fold
3257.7/3302.6 pp512 and 5516.3/5578.6 pp2048 -> **3300.7/3325.7 pp512 and 5658.0/5768.7 pp2048**
(+0.7-1.3 % / +2.2-3.4 %), `tg1000` flat 100.3 vs 100.2; at the default `-ub 512` (+0.7-1.0 % pp).  Bit-identity:
`-n 1000 -ub 2048` prose `3106 chars sha=e7fed8579088` == unfused reference (`GGML_CUDA_DISABLE_CONV_FUSION=1`);
`gate-prefill-logits.sh --ab GGML_CUDA_DISABLE_CONV_FUSION=1` (Qwen4 Q8_0, 3-GPU `-sm tensor`, ctx 512 chunks 4)
**-0.000001 / 100.000 %**; `gate-ple-conv.sh` **PASS** (3 device arms x 3 repeats, fused == reference, both r441
switches inert, GPU journal clean).  Upstream `d820375bd`'s qwen4exp direct depthwise conv was measured against
this fold and **not adopted** (as-carried FMA fails `gate-prefill-logits` at 0.0208/95.8 % and moves greedy text;
the unfused-RN variant is bit-identical but within noise of this fold): D303 amendment (r552) in
`archive/work/upstream-rebase-261216/DECISIONS.md`, full A/B in
`archive/work/todo-476-ple-direct-conv/README.md` and `benchmarks/2026-12-17-ple-conv-concat-ab.md`.

Record: `WORKLOG.md` 261217.027; `INVARIANTS.md` r552; `archive/work/todo-476-ple-direct-conv/README.md`.

### 261217.021 amendment: Clef-2 load and tensor-split support, blocks `0000` + `0012`

**What it carries.**  Block `0012`: `llama_model_clef2::load_arch_hparams` derives the QSA kpool fields
(`indexer_kpool`, `indexer_kpool_row`, `indexer_kpool_by_order`, `indexer_kpool_select_tail`) from
`dsv4_compress_ratios` (one shared ratio > 1 dividing `indexer_top_k`), because the delivery's cached-QSA
`qwen4exp` path leaves them unset while the clef-2 no-memory graph is upstream's kpool form; the no-memory GDN
zero state in `qwen4exp.cpp` (and the same construction in `clef.cpp`) is now a 2-D `[n_embd_s, n_seqs]`
template named `cache_s_l%d` reshaped to 4-D, so the tensor split policy gives every device its head slice
instead of a mirrored copy.  Block `0000`: `output.weight` is mirrored for `LLM_ARCH_CLEF`/`LLM_ARCH_CLEF2`,
where it is the clef head's lexical embedding table read by `GET_ROWS`, not an LM head.  Blocks `0001`-`0011`
and `0013`-`0300` replay strictly; 21 default patches, no block added.

**Verified here (tree `9361097f5c14fa28a1c5788d1a18365171f092aa`, gfx1201, ROCm 10.2).**  Clef-2 Q4_K_M
`/v1/systemone` on 3 GPUs `-sm tensor` reads one identical response across 3 fresh processes (sha256
`630b1d9141de5f5cdfdd68fce28ed1c5bbc9f1dfe4ad84bb6e53412403b153e9`; route=billing confidence 0.997728,
urgency 2.317328, angry 0.709861); `-sm layer` (0.997834 / 2.316681 / 0.700412) and 2-GPU `-sm tensor`
(0.997658 / 2.286537 / 0.711473) agree closely.  `gate-qsa-multiseq-purity.sh` PASS 21/21;
`gate-qwen4exp-quant-coherence.sh` PASS (IQ4_NL `df389355f5e8`, IQ4_XS `98c1b39a5be8`, sparse fused == chain
`13406dc51399`); `test-backend-meta-plan` 32/32; coherence Qwen3.5-4B Q8_0 n20 `1c5d32ac537d` / n24
`7e6229b260f6`; `validate-set.sh` PASS, `all` build rc 0, `check-shlib-symbols.sh` 16/16, `check-gen-docs.sh`
OK, GPU faults clean.

Record: `WORKLOG.md` 261217.021; `INVARIANTS.md` r551; `archive/work/clef2-validation-r551/`.

### 261217.019 amendment: `GGML_CUDA_GRAPH_OPT=1` branch-stream segfault and cross-stream race fixes, blocks `0000` + `0003` + `0007` + `0011` + `0016`

**What it carries.**  Block `0016`: `ggml_cuda_concurrent_event::is_valid()` indexes `write_ranges` by
`stream - GGML_CUDA_STREAM_BRANCH_BASE` with a range assert (the branch mapping is streams 5..7, not 1..3;
the r251 fix was lost at the r278 re-base and `stream - 1` wrote out of bounds), and
`try_launch_concurrent_event()` waits on branch streams `GGML_CUDA_STREAM_BRANCH_BASE + i` instead of copy
streams 1..3 (the join event record already used the base).  Block `0000`:
`ggml_cuda_mul_mat_row_concat_try_fuse` and `ggml_cuda_mul_mat_dual_output_try_fuse` decline while
`stream_context().concurrent_events` is non-empty, because their pair can be two nodes assigned to different
concurrent branch streams (the V and K projections share `attn_norm`); the fused launch runs on node i's
stream while the skipped node's branch continues on another stream, which is event-ordered, not
stream-ordered.  The same guard covers the other independent pair fusions reachable with a shared input
across branches: Q8_0/BF16 gate/beta (`mmvq.cu` block `0000`, `mmvf.cu` block `0003`), MMQ matmul pair
(`mmq.cu` block `0003`), GDN epilogue pair (`ggml-cuda-gdn-arms.cu` block `0007`), L2-norm view pair
(`norm.cu` block `0011`), and the TQ matmul pair, gate+up pair, RMS_NORM+SCALE view pair and L2-clip K/V
fold (`ggml-cuda-try-fuse.cu` blocks `0011`/`0016`).  The remaining blocks replay strictly; 21 default
patches, no block added.

**Assessment and evidence.**  The pre-existing gate failure in `WORKLOG.md` 261217.017 (`is_valid()` SIGSEGV on
r548/r549) reproduced here; gdb showed the out-of-bounds `std::sort` write from `write_ranges[stream - 1]` with
stream 5.  After the `is_valid()` fix the arm ran but produced nondeterministic text; tracing fused nodes found
the missing fork wait and the V/K matmul-pair fusion spanning stream 6 and stream 7.  The changes touch only the
`GGML_CUDA_GRAPH_OPT=1` concurrent-event path: default `GGML_CUDA_GRAPH_OPT` unset keeps `concurrent_events`
empty, so the fusion guards, `is_valid()` and the fork-wait loop are inert.

**Verified here (tree `ecd2845a744a5ed0cde93f2be67d641479052b5c`, gfx1201 ROCm 10.2).**
`gate-graph-opt-streams.sh` **PASS** with GPU fault scan (`unset == opt1` `147 chars sha=b065f37593b3`; census
`fork attn_norm-31, 3 branches -> branch streams 5..7; copy streams 1..4 are reserved (copy_stream() = 1)`);
coherence Qwen3.5-4B Q8_0 seed 42 n20 `1c5d32ac537d`, n24 `7e6229b260f6` on default and `GRAPH_OPT=1`, n32
`b065f37593b3`; `validate-set.sh` PASS (strict 21/21, tree match, closure 0, syntax 66, rung 0 unexplained);
whole-set `all` build rc 0; `check-shlib-symbols.sh` 16/16; `check-gen-docs.sh` OK; GPU faults clean.

Record: `WORKLOG.md` 261217.019; `INVARIANTS.md` r550; `archive/work/graph-opt-branch-streams-r550/`.

### 261217.017 amendment: MMB activation-cache stream keying, overlap invalidation and subnormal quantizer guard (contributor PR #550, `@zhq445078388`), block `0006`

**What it carries.**  `g_mmb_fp8_act` (the shared Q8_1-PER32 / FP8 / I8-FWHT256 activation cache in block `0006`) is keyed by `(ctx, ctx.curr_stream_no)` instead of `(ctx)`; MMB ops invalidate overlapping entries across all streams when they write `dst`/`glu`, and `ggml_cuda_mmb_fp8_invalidate_buffer`/`_range` mark overlapping entries stale, with foreign-stream entries zombie-marked only (never `pool_stack_kill`ed from another stream) and reclaimed on their owning stream's next acquire or at graph end/teardown.  `mmb_fp8_act_root()` walks only view/no-op wrappers, `mmb_tensor_span_bytes()` computes a saturating dim0-stride-aware span, and `g_mmb_fp8_act_nonempty` resets when the map empties.  `mmb_q80_quant_act_kernel` guards `amax >= 127.0f * FLT_MIN` so `d_inv`/`d` stay finite normal and the `float -> int8` conversion never sees `Inf`/`NaN`; above the threshold the expression is unchanged (bit-identical to stock MMQ).  All hunks fold into block `0006`; blocks `0007`-`0300` replay strictly and no block is added.

**Assessment.**  The cache hardening is sound and consistent with the other per-stream caches (`q8_1_cache_get`, the BF16 producer cache), but the submission's reachability claim is overstated: two-lane prefill does not rotate `curr_stream_no` (its lanes share each backend's in-order stream); branch streams exist only under opt-in `GGML_CUDA_GRAPH_OPT=1`, and that fork/join optimizer builds concurrent events only for single-token (`ggml_nrows(node) <= 1`) graphs while these MMB paths require `T >= 128`.  The change is therefore defensive hardening and moves no default-path arithmetic.  The subnormal guard is real, but it removes the undefined `float -> int8` conversion (the old `d` was already 0, so the block contribution stayed zero) rather than an observable NaN output, and stock `quantize_mmq_q8_1` has no guard, so parity holds above the threshold only; the in-code comment was corrected at the fold.  Their `test-backend-ops MUL_MAT` 3042/3042 is their Windows ROCm 7.2 count; this box reads 3068/3068.

**Verified here (tree `7170cd0a79d3955ffe0444494b392e0e38d0dcaa`, gfx1201 ROCm 10.2; gfx1100/gfx1151).**  Coherence Qwen3.5-4B Q8_0 seed 42 n24 `7e6229b260f6` on 1/2/3 GPUs `-sm tensor`, n20 `1c5d32ac537d`; prefill logits canonical **0.000017 / 99.922 %** and 3-GPU `-sm tensor` **0.000564 / 98.794 %** (unchanged); `gate-mmb-i8.sh --skip-kld` PASS (14/0/4) and `gate-mmb-fp8.sh --skip-kld` PASS; `test-backend-ops -b ROCm0 -o MUL_MAT` **3068/3068**; gfx1100 (`fingon`) and gfx1151 (`halo`) `all` builds rc 0, 0 `mmb.cu` warnings, Qwen3.5-9B Q8_0 seed 42 n24 `0fcee4c7c9cb` on all three arches and default == `GGML_CUDA_MMB_Q80_I8=0` on both remote arches; `validate-set.sh` PASS, `check-shlib-symbols.sh` 16/16, `check-gen-docs.sh` OK, `gate-optional-build.sh` SKIP, module coverage 11 arches, GPU faults clean.

Record: `WORKLOG.md` 261217.017; `INVARIANTS.md` r549; `CONTRIBUTORS.md` (PR #550); `archive/work/mmb-act-cache-stream-subnormal-r549/`.

### 261217.015 amendment: Meta tensor-parallel subgraph-boundary collectives and non-contiguous mirrored async set (contributor PR #546, `@zhq445078388`), block `0016` + `0300`

**What it carries.**  `ggml/src/ggml-backend-meta.cpp` gains the subgraph-boundary collective fix: removes the stale `#19378` host-leaf view early-continues (trailing-node abort at `GGML_ASSERT(i_start == cgraph->n_nodes)` / skipped `is_gather`), guards the host-buffer passthrough with `!ggml_backend_buffer_is_meta`, tracks per-subgraph reduction endpoints (`reduce_nodes`) instead of gating AllReduce on `i < n_subgraphs - 1` (a split ending on `PARTIAL`/delayed-partial now AllReduces; empty collective-only subgraphs are skipped and `n_nodes > 0` asserted), tracks per-tensor runtime `PARTIAL` sync state (`UNREDUCED`/`REDUCED` with `nbtc` header snapshot on the Meta buffer context) so `split_plan()`/`all_gather()` allow `assume_sync = true` only for genuinely reduced tensors and abort loudly on unreduced delayed intermediates/views and reduce-scatter sources, guards delayed AllReduce on `n_used == 1` and `GGML_TENSOR_FLAG_OUTPUT` (keeping mandatory `PER_DEVICE` MoE amax absorption), handles standalone/node-0/consecutive `ALL_GATHER` (and `i_src < 0` via `simple_tensor`), stops `skip_unrelated`/`get_i_delayed` at `ALL_GATHER`, runs gather after a subgraph's AllReduce, and relaxes `set_tensor_async()`'s contiguity assert to `MIRRORED` after the `size == 0` guard.  Six CPU-Meta collective/boundary tests and five subprocess abort probes are added to `tests/test-backend-meta-plan.cpp` (32/32).  All hunks fold into block `0016` (the current Meta context/graph rung; the submission's r542 `0000`+`0012` split predates the HOP-12 re-cut), with block `0300`'s `PER_DEVICE` branch re-cut onto the new `MIRRORED` guard; blocks `0017`-`0019` replay strictly, no block is added, and file-set reconciliation is 0 unexplained.

**Assessment.**  The PR's root causes and fix are accurate.  The r547 pre-fix repro aborts at `-sm tensor -ngl 20 -ncmoe 40` and the fold resolves it; Qwen4 tensor partial greedy now matches the full-offload reference exactly (`-sm tensor -ngl 99 -ncmoe 40`), `GGML_CUDA_ALLREDUCE=none` matches default, Flash-Next partial PPL is 2.5063 vs layer 2.4778, `n_seq=8` perplexity exits 0, and `LLAMA_SEQPAR=1` executes its reduce-scatter/all-gather through the copy engine.  One verification caveat corrected here: the submission's greedy parity table says the tensor partial arm is identical to `-sm layer -ngl 20 -ncmoe 40`; on this r547 Linux tree `-sm layer` partial differs from the full-offload/tensor text (the pre-existing layer-split partial issue the PR itself reports as `PPL = 248320` on the layer arm), so the correct oracle is the full-offload reference, which the tensor partial arm matches.  The non-delayed `PARTIAL` -> `ALL_GATHER` boundary is covered by the added unit test; the delayed case is prevented by the `next_is_gather` skip.

**Verified here (tree `2b71fc210005a35646e1ebed5e6d0e194c702c56`, gfx1201, ROCm 10.2; gfx1100/gfx1151).**  `test-backend-meta-plan` 32/32 on all three arches; Qwen4 Q4_K_M partial offload rc 0 and greedy == full offload, Flash-Next partial PPL 2.5063, multi-seq `n_seq=8` perplexity rc 0, 3-GPU full offload default == `ALLREDUCE=none`, dense 4B Q8_0 `1c5d32ac537d`/`7e6229b260f6` across 1/2/3 devices; gfx1100 (`fingon`) partial offload rc 0 and gfx1151 (`halo`) dense/Qwen4 tensor splits rc 0.  Gates: `validate-set.sh` PASS, whole-set `all` build clean, `check-shlib-symbols.sh` 16/16, `check-gen-docs.sh` OK, `check-offline-tests.sh` PASS, `gate-optional-build.sh` SKIP, module coverage 11 arches, `gate-meta-slot.sh` PASS, `gate-meta-seg-drain.sh` PASS, `gate-prefill-logits.sh` **0.000017 / 99.922 %** canonical and **0.000564 / 98.794 %** 3-GPU `-sm tensor`, `gate-qsa-multiseq-purity.sh` 21/21, `gate-qwen4exp-quant-coherence.sh` PASS, `gate-mtp-hnorm.sh` PASS, coherence 4B Q8_0 3-GPU tensor `7e6229b260f6`, GPU faults clean.

Record: `WORKLOG.md` 261217.015; `INVARIANTS.md` r548; `CONTRIBUTORS.md` (PR #546); `archive/work/meta-subgraph-boundary-r548/`.

### 261217.013 amendment: mixed-device partial-offload QSA derived visibility and `fused_kv_rows` mask handling, block `0012` (contributor PR #545, `@zhq445078388`)

**What it carries.**  `llm_graph_input_qsa` is shared per compress ratio across layers, but `qsa_derived_vis_supported()` is a per-layer device predicate.  Under partial GPU offload or heterogeneous layer placement, a CPU layer and a GPU layer sharing a ratio disagreed: a CPU-first then GPU-second order left the shared input's `cell_vis`/`q_vis` NULL and the later GPU top-k dereferenced them (`0xC0000005` / SIGSEGV); a GPU-first then CPU-second order could hand the derived-visibility FA form or trimmed score strips to the CPU layer; and under opt-in `fused_kv_rows` QSA indexed the row-indexed `self_attn_mask.raw` by cell ID while the two orders disagreed on `blk_bias`.  The fold upgrades the shared per-ratio input in place when a later layer supports derived visibility (keeping one `llm_graph_input_qsa` per ratio so `set_input_qsa()` advances the derived-pool watermark once), gates `build_attn_qsa()` and the trimmed score strips on the current layer's support, re-checks `qsa_vis_columns_ok()` in `can_reuse()`, and adds a lazily-created cell-indexed `llm_graph_input_qsa_mask` used only when `fused_kv_rows` makes `self_attn_mask` row-indexed (left unallocated when every QSA layer uses derived visibility, so the pure-GPU mask elision is unchanged).  All hunks fold into block `0012`; blocks `0013`-`0300` replay strictly and no block is added.

**Assessment.**  The PR's root cause is accurate: the r546 tree crashes at `-sm tensor -ngl 24` on gfx1201, gfx1100 (`fingon`) and gfx1151 (`halo`), and the fix resolves it in both layer orders, on `llama-fit-params`, on MTP verify-band QSA and with `fused_kv_rows` enabled.  One verification caveat: the submission's arms set `LLAMA_QSA_DENSE_DECODE_UNTIL=0`, which makes the reserve probe build the QSA sparse arm and observe no rows node, so `resolve_fused_ops()` declines the opt-in `LLAMA_KV_ROWS_DISABLE=0` form; the fold re-ran the `fused_kv_rows` arms without that override (the probe logs `Flash Attention over K/V rows enabled`) and confirmed parity.  A stale comment referencing the removed `qwen4exp_want_derived_vis()` was updated at the fold; no behaviour change.

**Verified here (tree `08a2fa41ba83d66acc7e059e69510f9cc1bad19b`, gfx1201, ROCm 10.2; gfx1100 and gfx1151).**  Full-offload greedy text bit-identical to r546 (`170 chars sha=5b36e7b1d16e` on Flash-Next GSQ-RCO-IQ3_S) and derived-visibility on/off identical on full and partial arms; partial-offload arms pass on gfx1201 and gfx1100 with identical derived on/off text; gfx1151 full offload derived on/off identical and `all` build rc 0 on both remote arches (gfx1151 partial offload hits an unrelated pre-existing `ggml_backend_buft_is_cuda` assertion on dense models too, with derived visibility off).  `fused_kv_rows` full and partial server arms (probe logged enabled) match the default text; `llama-fit-params -sm tensor -c 1048576 -ctk q8_0 -ctv q8_0` exits 0; MTP verify-band sparse QSA server arm drafts/accepted 23/23.  Gates: `gate-qsa-multiseq-purity.sh` 21/21, `gate-qwen4exp-quant-coherence.sh` PASS, `gate-prefill-logits.sh` **0.000017 / 99.922 %**, `gate-mtp-hnorm.sh` PASS, coherence 4B Q8_0 3-GPU tensor `7e6229b260f6`, `check-shlib-symbols.sh` 16/16, `check-gen-docs.sh` OK, `gate-optional-build.sh` SKIP (0 optional), module coverage check OK, GPU faults clean.

Record: `WORKLOG.md` 261217.013; `INVARIANTS.md` r547; `CONTRIBUTORS.md` (PR #545); `archive/work/qwen4exp-qsa-mixed-offload-r547/`.

### 261217.008 amendment: the 261216 upstream re-base (HOP-1..HOP-12) carried into the 21-block set; final re-cut at `c4b6890f8`

The delivery set is re-cut on upstream snapshot `c4b6890f8` (348 commits across `8e821c729..c4b6890f8`), still
20 official (`0000`-`0019`) + 1 temporary (`0300`) = 21 default blocks, 0 optional.  Final tree `823d2080`; every
carried upstream capability was merged by union (the carry/decision record is `archive/work/upstream-rebase-261216/`).  Block
content notes for this re-base:
* **Block `0000` / `0001` (common.cuh split, HOP-10):** took upstream #280's `common.cuh` header split intact and
  re-homed every delivery addition into the matching `common-*.cuh`/`mm.cu`/`mmq-config.cuh` headers; RDNA2 NAVI21
  and RDNA3_5/RDNA4_M split kept, staged uploads unioned.
* **Block `0004` (FA):** upstream q4_0/q8_0 tile K/V instances (T-88) carried; delivery mixed-K/V dispatch and
  retired-instance policy kept.
* **Block `0005` / `0007` (GDN/SSM, norm, rope):** HOP-11 BF16 `SSM_CONV` and GDN q/k/v `T` templating carried with all
  delivery arms; chunked prefill remains F32-q/k/v only (`if constexpr (T == float)`), prologue F32-only; HOP-10
  BF16 rope/norm fusion and verify-band Q8_1 norm-fusion alloc deps/range checks kept (blocks `0007`/`0011`/`0016`).
* **Block `0006` / `0011` / `0012` / `0014` (MoE, fusion, scheduler/context, KV):** `d316259b1` shared draft/target
  compute-buffer pool/generation/child schedulers unioned with delivery probe/layout-valid/drop-buffers, alt/lane/meta
  schedulers and Meta view-slot ownership; `b3f8560b5` MUL_MAT_ID tile-by-col + hash quantizer unioned with delivery
  per-expert `tile_spec`, `expert_bounds`, two-dst pair fusion, 512-expert fast path and retile; `4530d1c83` per-expert
  tile indexing ported into `mm_ids_write_tile_spec`; `96ffc6887` matcher/guards ported to `ggml-cuda-try-fuse.cu`
  keeping the HOP-8 F32-result convention; `ad745b609` Inkling depth-mix match ported to `ggml-cuda-try-fuse.cu`
  (`fusion.cu/.cuh` stay deleted); `3f4c934b9` BF16 GDN/SSM as above.
* **Block `0010` / `0012` / `0016` / `0017` / `0018` (qwen4exp, server, CLI, model scan):** `6d44fea7e` Qwen4
  Dflash2 attention tap unioned into delivery `qwen4exp.cpp` (D303); `571cefad8` server disk cache + `859587afd` typed
  d1 answers/options unioned with delivery admission/parking/compaction/cache-ram accounting; `81a22ceb7` etc. carried;
  D201's two `qwen4exp.cpp` adaptations remain present in block `0012`'s qwen4exp loader segment; generated docs
  regenerated and `check-gen-docs` PASS at the final tree.
* **Block `0013` / `0019` / `0300`:** MTP/adaptive and two-lane prefill carried through the union; `0300` unchanged;
  upstream's MoE cache engine (`src/llama-moe-cache.cpp`) stays separate and default-off (D302).

Re-cut attribution caveat (`TODO` #479): HOP-10 deferred 12 files wholesale to block `0000` for syntax closure;
the HOP-12 re-cut preserves that layer attribution, `patches/FILE-SET-RETIREMENTS.tsv` explains 77 transition rows and
`patches/BLOCK-CLOSURE-ALLOW.tsv` carries 219 accepted line-layer rows (closure 0, stale rows pruned); the final tree
is byte-identical to carry.  Maintainer sign-off is owed before any release/tag/push.  Record: `WORKLOG.md`
261217.008, `archive/work/upstream-rebase-261216/LEDGER.md` HOP-12.

### 261216.005 amendment: issue #547 -- `-b == -ub` prompt progress fallback, the stray scheduler input copy, and deterministic test-model seeds, blocks `0016` + `0019` + `0012`

**What it carries.**  (1) Block `0016` (`tools/server/server-context.cpp`): on a hybrid/recurrent model (`model_recurrent`) the r540 whole-ubatch prompt budget `(room / n_ubatch) * n_ubatch` is 0 whenever another slot's decode/verify rows leave less than one ubatch of room (the `-b == -ub` shape); the server now falls back to `min(n_prompt_budget, room)` when that budget is 0, so a continuing prompt progresses while the decoder runs.  When at least one whole ubatch fits, the whole-ubatch alignment is unchanged.  (2) Block `0019` (`ggml/src/ggml-backend.cpp`): remove the stray unconditional `ggml_backend_tensor_copy(input, input_cpy)` after the async/sync user-input branch in `ggml_backend_sched_copy_input`; the sync arm already copies and the async arm enqueues `ggml_backend_tensor_set_async`.  (3) Block `0012` (`tests/CMakeLists.txt`): pass `-s 1` to `test-generate-models`, so the dummy model fixtures are deterministic instead of seeded from `std::random_device`; `check-offline-tests.sh` was flaking `test-llama-context` and `test-recurrent-state-depth` on different draws.

**Why it belongs in the default set.**  Issue #547 (register @briansp2020) reproduced on r542: with `-b 4096 -ub 4096` the 9901-token prompt on slot 1 read `fair share: budget = 0, added = 0` on every step while slot 0 decoded (`-np 2`, MTP n-max 3, Qwen3.8-Flash-Next) and waited out the whole decode; the fallback restores the r534 overlap.  The stray copy double-copied every user input on the default sync path and blocked the two-lane async path on a second copy.

**Verified here (gfx1201, ROCm 10.2; tree `263860adbb3ed340387c919573c44a448387682d`).**  `scripts/gate-prefill-progress.sh` (gate 72) **PASS 7/7** (4B `-b/-ub 2048`: 5 contended steps, all with `budget > 0`/`added > 0`, prompt done 2.63 s vs decoder end 8.77 s) and its `--self-test` rejects the saved pre-fix binary (101 contended steps, 0 progressed, prompt done 8.59 s after decoder end 7.69 s); the reporter's 27B shape reproduced the `budget = 0` rows pre-fix and overlaps post-fix (TTFT 8.88 -> 7.07 s, prompt done before decoder end); `gate-two-lane-prefill.sh` **PASS 15/15** (engaged text `86b7f9b5aa80`, GPU journal clean); `gate-prefill-fairness.sh`, `gate-prefill-duty.sh`, `gate-park-idle-slots.sh`, `gate-ckpt-reuse.sh`, `gate-kv-admit.sh`, `gate-cache-ram.sh --quick`, `gate-server-text-reuse.sh` all PASS; coherence 4B Q8_0 `7e6229b260f6` (1 GPU and 3-GPU tensor); `gate-prefill-logits.sh` **0.000017 / 99.922 %**; `check-offline-tests.sh` **PASS** (4 env-exempt, deterministic); `validate-set.sh` OK; whole-set `all` build clean; `check-shlib-symbols.sh` 16/16; `check-gen-docs.sh` ok; GPU journal clean.

Record: `WORKLOG.md` 261216.005; `INVARIANTS.md` r545; `CONTRIBUTORS.md` (issue #547); `scripts/gate-prefill-progress.sh` (gate 72); `MANIFESTS.md`; `archive/work/issue-547/`; `benchmarks/2026-12-16-issue-547-mixed-slot-prefill.md`.

### 261216.001 amendment: the fused QSA indexer score and derived cache serve the verify band, block `0012` (contributor PR #510, `@ioctlLR`)

**What it carries.**  `ggml_indexer_score` gains `n_tps` (op param 15) and a nullable bias: the fused score serves the whole single-stream decode/verify band (`n_tps <= QSA_DECODE_BAND`, 8) instead of `n_tokens == 1` only.  The score kernel pools/norms/ropes each block once and scores it against every query token; derived pool rows run a warp-per-row kernel that reproduces the 256-thread kernel's arithmetic bit-for-bit (`GGML_CUDA_QSA_SCORE_WARP=0` restores the 256-thread kernel).  qwen4exp's fused path guard is `n_tps <= QSA_DECODE_BAND && n_stream == 1`, `llama-memory-hybrid-idx` advances the derived cache on the band and `seq_rm` keeps rows that end before the edited position (`pool_invalidate_from`) for single-stream unranked groupings while other edits still drop the pool, and `llama_graph_n_input_tensors` steps over a NULL source instead of stopping at it.  All seven files fold into block `0012` (the QSA graph/context and derived-cache rung); blocks `0013`-`0300` replay strictly; no new block.

**Why it belongs in the default set.**  On the delivery's own shapes it removes the per-op indexer chain from MTP verify batches: 2-GPU layer Qwen4-35B-A3B Q4_K_M with `--kv-attendance-pool on` at ~57K depth decoded 83.2/84.0 -> 90.4/91.4 t/s (+8.6/+8.9 %, identical text); 3-GPU `-sm tensor` Qwen4 Q8_0 sparse at ~8K decoded 135.6 -> 146.4 t/s (+7.9 %, identical text `070df858d7a9`).

**Verified here (gfx1201, ROCm 10.2; gfx1100 and gfx1151).**  KLD arms (warp-rows vs 256-thread, derived cache on vs off, patched vs per-op chain) and baseline-vs-patch at `-ub 4/8/256` with ctx 8192 all read mean 0.000000 / max 0.000060 (run floor) / same-top-p 100.000 % on Qwen4 Q4_K_M with `--kv-attendance-pool on`.  Width purity W=1..8 reads `maxdiff_vs_W8=0` at flat and boundary prefixes on 1-GPU f16/q8_0, 3-GPU tensor q8_0 and gfx1151.  Multi-sequence unified-cache shapes S=2 W=1/4, S=4 W=2 and shared-prefix S=2 W=4 read derived == mask == baseline bit-identical logits on gfx1201 and gfx1151.  MTP rollback text (`n_max` 3 and 7) is identical across baseline/default/chain/cache-off/`QSA_SCORE_WARP=0`; a 4-slot unified MTP server ran concurrent requests with no cross-slot leakage or faults; gfx1100 Qwen4 IQ4_NL MTP sparse default == chain == cache-off (`060b4f489943`).  The submission's README arm (c) expected a small non-zero KLD vs the chain; here the chain and fused reads are bit-identical within the run floor, so that expectation is conservative rather than a defect.  `DIAGNOSTIC.md` §8 documents `GGML_CUDA_QSA_SCORE_WARP`; `scripts/gate-qsa-multiseq-purity.sh` forces the sparse arm for its default run and adds the `2 4 2048`/`2 1 2048` verify-band shapes.

Record: `WORKLOG.md` 261216.001; `INVARIANTS.md` r543; `CONTRIBUTORS.md` (PR #510); `archive/work/qsa-verify-fused/`.

### 261216.003 amendment: server text reuse when a re-sent generated turn is re-tokenized differently (contributor PR #512, register @ioctlLR), block `0016`

**What it carries.**  `align_task_tokens()` in `tools/server/server-context.cpp` keeps the server's prompt cache when a generated turn comes back as text under a different BPE split of the same bytes: before `slot_sched.select()`, for the idle slot with the longest token prefix, the cached tokens are walked over the request's suffix bytes and spliced up to the last point that is also a token boundary of the request.  A special token on either side (CONTROL / USER_DEFINED / UNKNOWN by vocab attribute) must be the same token id at the same byte offset; media (`LLAMA_TOKEN_NULL`) in either suffix skips the splice.  Default on; `LLAMA_SERVER_TEXT_REUSE=0` restores token-prefix-only matching; the splice logs `-lv 4` `text reuse: token prefix <p> -> <q> of <c> cached (prompt <n> -> <m> tokens)`.

**Why it belongs in the default set.**  A hybrid/recurrent model cannot roll back into the middle of a turn, so a single sampled split (one `chunk`+`Z`+`Near` where the tokenizer gives `chunk`+`ZN`+`ear`) discarded the rest of a long generated turn and re-read it; the splice reuses the slot's tokens wherever both sides spell the same bytes.  The submission's A/B on Qwen3.8-Flash-Next UD-IQ4_XS: split-turn re-send 988 vs 3,039 tokens evaluated, the special-token guard held.

**Corrections at the fold.**  The submitted `align_task_tokens` ran for every task type and even with `cache_prompt:false`, so a request that must not reuse a slot's cache could have its tokenization/logits moved by idle slot state (reproduced: `cache_prompt:false` read `prompt_n` 2904 vs canonical 2902 and a different first-token logprob); it also called `llama_vocab_get_attr()` on a client-supplied token array before the existing `validate()`, and an out-of-range token id aborted the server (`std::out_of_range`, reproduced); and it left `n_cmpl` child tasks and `message_spans` stale when the splice changed the token count, plus could splice from a lora-incompatible or non-selectable slot.  The fold bounds the splice to COMPLETION/INFILL tasks with `cache_prompt` enabled, an idle lora-compatible slot that slot selection can pick (the LCP similarity threshold is checked before mutating), validates the task tokens first (normal 400 preserved), carries the spliced tokens into `n_cmpl` children, and recomputes `message_spans` from the chat delimiters stored in `server_task.h`.

**Verified here.**  `scripts/gate-server-text-reuse.sh` (gate 71) **PASS 20/20** with GPU fault journal clean on gfx1201 1 GPU and on 3-GPU `-sm tensor`: split re-send 183 evaluated vs 3236 off with a splice line only on default; special-token guard 3235 (> tail 183); `cache_prompt:false` canonical 3053 tokens and identical logprob; invalid token HTTP 400 with server alive; ordinary canonical prompt/warm re-send identical; `n_cmpl:2` both answered; 2-slot auto/pin isolation (auto and pin0 5, pin to slot 1 3058 full); concurrent two-slot and 4-slot unified smoke clean with a splice logged; mmproj text-only split 183 vs 3236 off and a real image request 200.  Cross-arch gate **PASS 16/16** (mmproj/faults skipped) on gfx1151 (`halo`, Qwen3.5-4B) and gfx1100 (`fingon`, Qwen3.5-9B).

Record: `WORKLOG.md` 261216.003; `INVARIANTS.md` r544; `DIAGNOSTIC.md` §63; `ENVIRONMENT.md` §63; `CONTRIBUTORS.md` (PR #512); `archive/work/server-text-reuse/`.

### 261215.033 amendment: issue #544 -- parenthesize the brace-init lists in `test-arg-parser`'s `assert` macro arguments, block `0014`

**What it carries.**  The r540 issue-#538 fold added three `std::vector<common_speculative_type>{...}` assertions to `tests/test-arg-parser.cpp`; the two-element one (`{COMMON_SPECULATIVE_TYPE_DRAFT_MTP, COMMON_SPECULATIVE_TYPE_NGRAM_MOD}`) puts a top-level comma inside an `assert` macro argument.  The reporter's host defines `assert(expr)` non-variadically and Clang 24 rejects the line ("too many arguments provided to function-like macro invocation"); this box's glibc defines `assert(...)` variadically, so the local build and `scripts/check-offline-tests.sh` hid it.  All three now use the portable `std::vector<common_speculative_type>({...})` form (single-element too, so none relies on the element count).  No runtime effect; only the block `0014` patch changes.

**Gate.**  `scripts/check-macro-brace-init.py` (check 12 in `scripts/validate-set.sh`) scans the delivery's added/inserted C/C++ lines for an ALL-CAPS or `assert` macro argument with an unparenthesized braced initializer containing a comma, with a `--self-test`.  On the r541 tree it reports exactly `tests/test-arg-parser.cpp:354`; on the fixed tree it is clean.  The off-host container builds pass `-DLLAMA_BUILD_TESTS=OFF`, so they never compiled the test targets and were not affected.

**Verified here.**  `check-macro-brace-init.py --self-test` PASS; the r541 worktree reports the one line and the r542 tree is clean; Clang 24 compiles the fixed TU (it compiled the old line here only because glibc's `assert(...)` is variadic, and a non-variadic `assert(expr)` fixture reproduces the exact error); whole-set `all` build clean; `check-offline-tests.sh` PASS; `validate-set.sh` OK.

Record: `WORKLOG.md` 261215.033/.034; `INVARIANTS.md` r542; `CONTRIBUTORS.md` (issue #544); `archive/work/issue-544/`.

### 261215.029 amendment: Win32 compile fix in `compute_split` (PR #541) and Win32 WDDM non-P2P staged peer copies with staged-copy hardening (PR #543), blocks `0012` + `0016`

**What it carries.**  (1) PR #541: block 0019's extraction of `ggml_backend_sched_compute_split()` left block 0012's `#ifdef _WIN32` CPU-handoff pause block referencing the removed local `splits` array; `ggml/src/ggml-backend.cpp:4803` now reads `sched->splits[split_id + 1].backend_id`, which is valid in both the pre-0019 `compute_splits` and the extracted `compute_split` (Windows build was broken r535-r540; Linux compiles the branch out, full-TU preprocessed token streams byte-equal).  (2) PR #543: on Windows WDDM HIP `hipMemcpyPeerAsync` ignores prior work on `src_stream` for non-P2P pairs; `ggml_cuda_win32_peer_copy_needs_staging()` (`GGML_CUDA_WIN32_STAGED_PEER=0` A/B, compiles false on Linux/CUDA/MUSA) routes the three cross-device copy sites through `ggml_cuda_peer_copy_staged()`.  The staged helper is hardened platform-independently: 32 MiB bounce-buffer cap with chunking, a 16-slot `(d2h, done)` event ring with chain-tail drain on wrap/realloc (HIP binds a queued wait to the latest record), `ggml_cuda_lock` + capture-stream assertions, `cudaHostAlloc(..., cudaHostAllocPortable)` on HIP (CUDA/MUSA keep `cudaMallocHost`), and the staged async path skips the redundant cross-device `copy_event` record/wait.  All 31 hunks sit in block `0016` (the PR body names 0001; the current lines are 0016's peer-copy rung), closure stays 11 and block syntax 76.

**Verification here (tree `e8d93a4c8f2d1f0cb63375c69d9119574b03b2ac`, gfx1201, ROCm 10.2).**  `validate-set.sh` OK (strict 21/21, closure 11, syntax 76, rung reconciliation 0 unexplained/0 new, credit 0 debt, Windows portability/system-header/tree-hygiene OK); whole-set `all` build clean; `check-shlib-symbols.sh` 16/16; `check-gen-docs.sh` ok; coherence 4B `1c5d32ac537d` (1 GPU), `7e6229b260f6` (3-GPU tensor), 2-GPU layer `1c5d32ac537d`, host-pool `e8e834bc572a`; canonical `gate-prefill-logits.sh` **mean KLD 0.000017 / same-top-p 99.922 %**; `gate-host-pool.sh` **61/61**; `gate-state-pipe.sh` **PASS**; `gate-park-idle-slots.sh` **PASS**; 3-GPU 35B-A3B slab arm runs clean with staged peer copies (`0->1`, `1->2`); `build-containers.sh --check-module` covers all 11 image arches; `check-gpu-faults.sh` clean.  `gate-moe-promise.sh` `seq` passed; its `fault` arm hit the pre-existing intermittent capture abort (the `TODO` #386 class) and reproduces with PR #543's staged body and async impl reverted to r540 (`INVARIANTS.md` r541).  The contributor's Windows arms remain theirs.

Record: `WORKLOG.md` 261215.029; `DIAGNOSTIC.md` §6; `CONTRIBUTORS.md` (PR #541, PR #543); `INVARIANTS.md` r541; `archive/work/win32-sched-split-fix-r540/`, `archive/work/win32-peer-copy-order-r540/`.

### 261215.026 amendment: issue #538 — solo KV compaction after concurrency, hybrid/GDN mixed-batch purity, and `--spec-type none` reset (register @DanoPTT), blocks `0012` + `0014` + `0016` + `0017`

**What it carries.**  Three fixes from the issue #538 report (r524/r535, `-np 2 --kv-unified`, `draft-mtp n3`, Qwen3.8-27B):
the victim slot's throughput collapse, the later solo request's history-dependent placement, and `--spec-type none`
after an earlier `--spec-type`.

* **Block `0012` — unified-KV solo compaction (`llama-kv-park.cpp`, `llama-kv-cache.h`, `llama-ext.h`,
  `llama-memory.cpp`, `llama-memory-hybrid-idx.{h,cpp}`, `common/common.{h,cpp}`).**  `llama_memory_seq_compact()`
  moves an unparked sequence's cells into `[0, n)` in position order (monotonic block moves, general
  cycle/scratch fallback), preserving every `(position, value)` pair; `can_compact()` refuses a non-unified cache,
  a region/pool cache, a parked sequence, shared cells or a cell out of the low range.  `common_memory::seq_compact()`
  synchronizes the target context.  The hybrid-indexer mirror moves both caches or neither and invalidates the
  derived pool, matching `seq_park`.
* **Block `0012` — hybrid/GDN mixed-batch purity (`llama-batch.{h,cpp}`, `llama-memory-hybrid.cpp`,
  `llama-memory-recurrent.cpp`).**  `llama_batch_allocr::split_equal(..., isolate_above)` emits one sequence set at
  a time in full ubatch chunks when any set still has more than 16 tokens left, so a long prompt's ubatch
  boundaries no longer move with a co-batched MTP verify row's length; short decode/verify sets (`<= 16` tokens)
  still mix, preserving multi-slot decode batching.  With `GGML_CUDA_GDN_CHUNKED` default on, `--no-kv-unified`
  clean and overlapped carry the same recurrent state (the remaining `--kv-unified` prefix-reuse difference is the
  documented §38 placement effect, not the mixed-batch kernel).
* **Block `0016` — server hooks (`tools/server/server-context.cpp`).**  `compact_solo_slot()` calls
  `slot.mem.seq_compact()` after idle-slot parking (lazy path) and save-and-clear (non-lazy path) when exactly one
  slot is processing; `model_recurrent` marks a recurrent/hybrid target, and its prompt chunks are rounded to whole
  ubatches (one ubatch minimum, floor when larger) bounded by the batch room, so a solo follow-up and a prompt
  sharing a step with decode rows see the same ubatch sequence.  `n_swa_reuse` uses the same flag.
* **Block `0014` (`tests/test-arg-parser.cpp`)** and **Block `0017` (`common/arg.cpp`).**  `--spec-type none`
  replaces the accumulated type list, and a later non-none list drops the default `none` placeholder and combines;
  the parser test covers both orders and combination.

**Behavior note.**  The throughput collapse in the reporter's launcher comes from
`LLAMA_SERVER_PREFILL_FAIR=0`, `LLAMA_SERVER_PREFILL_DUTY=0`, `LLAMA_ARG_INTERACTIVE_BATCH_SIZE=0` disabling the
default-on bounds; the shipped defaults keep the co-running decoder at ~56 t/s where the reporter's overrides read
~4.7 t/s.  No default changed.

**Verified here (gfx1201 / ROCm 10.2, tree `6935cc46f6d60f42d039581075101a354f4891d9`, tip `18cce9c3a`).**
`validate-set.sh` OK (strict 21/21, closure 11 = baseline, block syntax 76 = baseline, rung reconciliation 0
unexplained); 27B Q5_K_XL `-np 2 --kv-unified` + `draft-mtp n3` overlap: clean/overlapped P/Q/R all
`a0917555b05b5`, `--no-kv-unified` all `a0917555b05b5` (before the fix overlap read `9806428e34ea6`), fresh solo
after concurrency matches clean (`f5f32fffb0e2f`); `test-arg-parser` PASS.  Gate results and the release record are
in `WORKLOG.md` 261215.026/.027.

Record: `WORKLOG.md` 261215.026; `INVARIANTS.md` r540; `DIAGNOSTIC.md` §22; `GREEDY-PURITY.md` §38/§57;
`CONTRIBUTORS.md` (issue #538).

### 261215.023 amendment: WDDM multi-GPU shared-memory accounting and live TDR headroom guards (contributor PR #535, register @zhq445078388), blocks `0007` + `0008` + `0012`

**What it carries.**  A follow-up to PR #484's Windows WDDM pinned-pool cap: on multi-GPU Windows WDDM
(2x R9700) shared usage must account for every discrete adapter, and late pinned growth must stop below a
live hard ceiling rather than rely on a proportional margin.

* **Block `0007` (`wddm-mem.cu`).**  `ggml_hip_win_shared_mem_budget()` walks all visible discrete HIP
  adapters (dedup by LUID, skip `prop.integrated != 0`): `wddm_query_vmi()` adds the LOCAL group query and
  `wddm_query_aperture_stats()` keeps the aperture sum.  `base_shared = max_d(max(ap_res_d - vram_spill_d,
  vmi_nonlocal_d))` separates the mirrored pinned/shared usage from `total_vram_spill = sum_d(vram_spill_d)`,
  and `resident = max(max_d(ap_res_d), base_shared + total_vram_spill)` (identical to the old
  `max(ap_res, vmi_nonlocal)` on one non-overflowing adapter).  `wddm_luid()` caches `prop.integrated`.
* **Block `0008` (`moe-expert-cache.cu`).**  `win32_wddm_shm_pct()` (default 70), `win32_extra_slab_mib()`
  (`sum_d(slab_d) - max_d(slab_d)` for `GGML_CUDA_SLAB=1`) and `win32_wddm_pin_headroom_ok()` (live hard
  ceiling `ceiling - min(ceiling/8, 2560)` MiB, 50 ms cache on recent refusals only).  `pool_ram_cap_locked()`
  deducts `reserve = min(ceiling/5, 4096)` MiB before the percentage, `pool_clamp_slots_to_ram()`'s explicit
  budget WARN names the hard ceiling and resident bytes, and `table_pool_locked()` moves `device_guard` ahead
  of the clamp.  The two stale `std::max<int64_t>` sites are converted to `moe_cache_max_i64` (issue #217).
* **Block `0012` (`moe-expert-cache.cu`, the rung that owns these regions' current shape).**  The
  `table_pool_locked()` auto-pool refusal (`win32_wddm_pin_headroom_ok(alloc_bytes)`, clean
  `g_pinned_off_why`, no duplicate `cudaHostAlloc` WARN), the bounce-ring `bounce_drain_oldest_locked()` helper
  and its latch/headroom reuse paths plus `seq` update, and all span-ring bookkeeping: `span_buf_t::raw_bytes`
  and `reading`, `span_buf_ensure()`'s headroom refusal before freeing/reallocating, `span_buf_acquire()`'s
  fit preference / drain preference / deferred `g_span_used`, and `pf_read_spans_locked()`'s `reading` flag,
  reordered submissions and error drain.  All `_WIN32 && GGML_USE_HIP` checks are compiled out on Linux/CUDA;
  the ring bookkeeping is shared code.

**Review correction (block `0008`).**  The submission's three new `std::min<int64_t>` calls reintroduced the
issue-#217 Windows HIP codegen clash in `moe-expert-cache.cu`, which has the explicit `moe_cache_min_i64` /
`moe_cache_max_i64` rule (issue #217; `MANIFESTS.md` block-09 verify grep expects 0).  Converted all three to
`moe_cache_min_i64`, and the two stale `std::max<int64_t>` sites the r400 re-cut had put back in the same file
to `moe_cache_max_i64`; the grep now reads 0.  `MOE_HOST_POOL_WIN32_SHM_PCT=0` remains the one opt-out and
`MOE_HOST_POOL_RAM_PCT=0` no longer disables the live headroom guard with it (the WARN text says so).

**Verified here (gfx1201 / ROCm 10.2, tree `6a354a7969b2fa824bfc9d386185e3eef61e61b8`, tip `2842736e9`).**
Whole-set `all` build clean; `validate-set.sh` OK (strict 21/21, closure 11 = baseline, block syntax 76 =
baseline, rung reconciliation 0 unexplained); `check-shlib-symbols` 16/16; `check-offline-tests` PASS (4
env-exempt); `check-windows-portability`/`check-windows-paths`/system headers clean; `check-gen-docs` ok.
Neutrality: coherence 4B Q8_0 `1c5d32ac537d` (1 GPU) and `7e6229b260f6` (3 GPU tensor), 27B UD-Q4_K_XL
`d45e2221805a` and Flash-Next host-expert `e8e834bc572a` all equal the r538 build; canonical
`gate-prefill-logits.sh` **mean KLD 0.000000 / same-top-p 100.000 %**; `gate-host-pool.sh` **61/61** (including
the `pinlate` latch arm reaching the new bounce reuse path); GPU journal clean.  Cross-arch: gfx1100 (`fingon`)
and gfx1151 (`halo`) trees built clean; `halo` `gate-uma-experts.sh --quick` **60/60** (the span-ring prefill
path: 11 258 coalesced spans, `pfverify` equal, in-place arm) and `gate-prefill-logits.sh` **0.000000 /
99.990 %**; gfx1100/gfx1151 coherent greedy text.  The Windows arms (three-arm crash ablation, five-arm
external-pin sweep with bit-exact hashes, 1M-context 8-slot server arms, 22.15/22.26 GiB knife edge) are the
contributor's (r466/r479/r493 evidence model).

Record: `WORKLOG.md` 261215.023; `INVARIANTS.md` r539; `ENVIRONMENT.md` §1.2.1; `DIAGNOSTIC.md` §1.3;
`benchmarks/2026-12-15-pr535-wddm-headroom.md`; `archive/work/win32-wddm-tdr-headroom-r535/`;
`CONTRIBUTORS.md` (PR #535).

### 261215.021 amendment: the GDN MTP verify-step launch folds (contributor PR #534, register @briansp2020), blocks `0007` + `0010` + `0011` + `0012` + `0016`

**What it carries.**  On the `rs_replay` GDN path with `--spec-type draft-mtp` (Qwen4-35B-A3B and Flash-Next),
eight bit-identical launch folds move the verify step's small launches into the window-form conv launch and
the GDN launch's norm finisher: (1) the direct conv reads the `CONT` window transposed and launches at the
`CONT`; (2) it writes the tail store into the cache row; (3) the replay-row form reads the window straight
from the cache row (history and window gathers elided); (4) the F32 gate/beta rows plus beta SIGMOID run in
the same launch; (5) the output gated norm scan reaches past the verify-width replay stores; (6) the Q8_0
merged gate/beta rows run in the same launch; (7)/(8) the pending-input gather batch is copied by the Q8_0
or F32 conv launch.  The dispatch surface is in block `0011` (`get_rows_batch`, the merged gate/beta defer
arguments), `mmvf.cu`/`mmvf.cuh` in block `0010`, `ssm-gate-beta-q8.cuh` and the Q8_0 row helper in block
`0007`, the GDN conv/replay-row and fold kernels in block `0012`, and the graph hooks/holds in block `0016`.
Every fold has a default-on kill switch (`DIAGNOSTIC.md` §62).

**Verified.**  Gate 70 (`scripts/gate-gdn-verify-folds.sh`) PASS on gfx1201: Qwen4 Q4_K_XL MTP-3 census
`gdn_conv_row` 30 folded, `gdn_front_gb` 30 folded / 30 batches copied, `gdn_ng` fired; every kill switch
dropped its own count to 0; default == all-off text `cdeb518282f5`; Flash-Next UD-IQ4_XS 2x R9700 `-sm tensor
--n-cpu-moe 24`: F32 fold/copy fired, `FRONT_GB` and `FRONT_GB_ROWS` stood down, default == all-off
`69fa796f489b`; GPU faults clean.  Same-seed MTP text also matched the r537 build on Qwen4 Q4_K_XL (1 and 2
GPU tensor, 64 and long prompt) and Flash-Next (2 GPU tensor).  `test-logits-width-probe` on Qwen4 Q4_K_XL
and (gfx1100) IQ4_XS read `maxdiff_vs_W8=0` on every line and identical on/off hashes; gfx1100 and gfx1151
build clean and read identical on/off MTP text (gfx1151 inert for the arch-gated folds, wave prefill
unchanged).  Local 2-GPU tensor MTP-3 generation `207.2` vs `200.2` t/s (+3.5 %, 2 rounds); contributor's
gfx1100/RDNA4 single-card claims are in the archived campaign.  Whole-set `all` build, `validate-set.sh`,
`check-shlib-symbols.sh`, `gate-gdn-conv-norm-wave.sh`, `gate-gdn-norm-gate.sh`/`gate-gdn-epi.sh` regression
arms and the release ladder are recorded in `WORKLOG.md` 261215.021 and `benchmarks/2026-12-15-pr534-gdn-verify.md`.
Record: `archive/work/gdn-verify-r531/`, `CONTRIBUTORS.md` (PR #534), `DIAGNOSTIC.md` §62, `ENVIRONMENT.md` §62.

### 261215.019 amendment: Q8_1 block-sum correction across the delivery (`ds.y = d * sum(q)`), including PR #513 folded into block `0006` (register @ioctlLR)

**What it carries.**  Upstream `8fc037672` (#31247) made `quantize_q8_1` (and `quantize_mmq_q8_1`) store the
block's correction sum as `d * sum(q)`, matching the CPU reference `quantize_row_q8_1_ref`.  The delivery's
own Q8_1 writers, and its amended `quantize_mmq_q8_1`, had kept the pre-#31247 raw float sum; down types whose
dot product reads `ds.y` (the Q4_0/Q5_0 family and the MMQ K-quant min term) therefore diverged from the
unfused path.  The correction makes every writer match `quantize_q8_1` bit for bit:

* block `0006` (**PR #513**, @ioctlLR): `mul_mat_vec_q_moe` (`mmvq-moe.cu`) stores
  `d * warp_reduce_sum<QK8_1, true>((int) q)` for the 1-token fused MoE gate/up+GLU Q8_1 publish (routed and
  shared-expert lanes).
* block `0003`: `quantize_mmq_q8_1` restored to upstream's `int sum_q` / `sum = d * float(sum_q)`;
  `fwht.cu`'s `has_q8_1` publish corrected.
* block `0004`: two `fattn-common.cuh` fused FA-combine Q8_1 publishes corrected.
* block `0007`: `gdn-norm-gate.cuh`'s shared `gdn_ng_q8_1`, `norm.cu`'s `rms_norm_q8_1_f32`, `unary.cu`'s
  `unary_gated_q8_1_op_kernel`.
* block `0010`: nine `hc-mix.cu` Q8_1 writers (the four collapse/mix epilogues that already used the
  `d * isum` form were left unchanged).
* block `0011`: `norm.cu`'s `rms_norm3_f32` next-layer norm and `rms_norm_hub_f32`.

**Measured on gfx1201 / ROCm 10.2 (tree `4d96652f49af6b4b9699a6b3498e2927714c83eb`, tip `4928650e8`).**  On
Qwen3.8-Flash-Next UD-IQ4_XS (`ffn_down_exps.weight` Q5_0 in 33/48 layers), the PR's BETA-TESTING recipe
(`-ncmoe 32 -c 512 -b 1 -ub 1 --chunks 2`, CPU-expert env, base `GGML_CUDA_MOE_GLU_Q8=0`) reads
**mean KLD 0.014080 / max 0.316683 / same-top 94.118 %** before the fix and **0.000001 / 0.000052 /
100.000 %** after (PR claim 0.014080 -> 0.000000 / max ~0.00005 / 100 %).  `scripts/gate-hc-fusions.sh`
fused-mixer anchors were re-derived for both split states (the Q8_1 correction moves that class's text; old
rows kept in the script history); `gate-gdn-norm-gate.sh --kld`, `gate-gemma4-decode-fusions.sh`,
`gate-lora-fusion.sh`, canonical `gate-prefill-logits.sh` (0.000000 / 100.000 %), coherence and the GPU-fault
scan all pass.  Record: `WORKLOG.md` 261215.019; `INVARIANTS.md` r537;
`benchmarks/2026-12-15-pr513-q8_1-sum.md`; `archive/work/fused-glu-q8-sum/`; `CONTRIBUTORS.md` (PR #513).

### 261215.017 amendment: generalized `hc_gate_mix` with exact per-32 RDNA4 INT8-WMMA (`IQ4_NL`/`Q8_0`), default-on exact + opt-in BF16, and default-on neutral RDNA3/3.5 at `mmb_min_t()` (contributor PR #515, register @zhq445078388), block `0012`

**What it carries.**  `ggml/src/ggml-cuda/mmb.cu` / `mmb.cuh` / `hyperconn.cu` / `tests/test-backend-ops.cpp`:
`hc_gate_mix_kernel<HC, WTYPE, XN_BF16>` is parameterized over `IQ4_NL`/`Q8_0`/`BF16` and F32 vs cached-BF16
`xn` (BN=128 -> 64, 27 KiB LDS, 2 WGs/CU, 0 B spill); a new RDNA4-only `hc_gate_mix_i8_kernel<4,0|1>` computes
exact per-32 `Q8_1 x INT8-WMMA` gate GEMMs for `IQ4_NL`/`Q8_0` matching the exact dense arm and
`DSV4_HC_PRE`'s FMA epilogue; `ggml_cuda_hc_gate_mix` gains a `use_fma` parity bit, an overlap guard (view-aware
`span()`), live F32 2D/3D `xn` support and the `hc_gate_mix:` teardown census; `hc_gate_mix_try_fuse` admits
BF16 weights and drops the `lo`-alias guard that `ggml_gallocr` legitimately trips (the kernel copies/quantizes
`lo` before writing `dst`).  Admission policy at r536:

- `LLAMA_HC_GATEMIX=0`: off.
- `=1` **default**: RDNA4 `IQ4_NL`/`Q8_0` with live F32 `xn` take the exact INT8 path (bit-identical to the
  unfused exact dense GEMM + `DSV4_HC_PRE`; measured `-0.000000 / 100.000 %` on Flash-Next IQ4_NL and
  `0.000001 / 100.000 %` on Qwen4 UD-Q4_K_XL) from `T >= 256`; this also fixes the shipping-default legacy
  IQ4_NL BF16-epilogue divergence at `T >= 2048` (baseline default 83 chars `894070e522f7` vs mode 0 82 chars
  `7a8734a9f1a6`; r536 default == mode 0 `7a8734a9f1a6`).  RDNA3/3.5 generalized admission is on by default at
  `mmb_min_t()` (512), using the same BF16-WMMA arithmetic as the non-RDNA4 generic dense tile when it is
  opted in (`GGML_CUDA_MMB_DENSE=1`; that tile is default-off since r556): gfx1151
  `0.000001 / 100.000 %` KLD and +3.5 % pp2048 (1962.55 -> 2030.89 t/s), gfx1100 `-0.000002 / 100.000 %` and
  +1.7 % pp2048 (4053.80 -> 4123.56 t/s) against `LLAMA_HC_GATEMIX=0`, text identical; RDNA3_0's `gatemix`
  default flips `0 -> 1`.  The 256 floor is **RDNA4-only**: on gfx11 the path below 512 would replace stock
  MMQ with the BF16 approximation (measured text move on gfx1100 at T=389: `852 chars 2f5ad6a382fe` ->
  `840 chars cc39f79e3153`).
- `=2` **opt-in**: adds BF16 on RDNA4 (shipping `HLT=1` mean KLD `0.022542 / 94.706 %` on Flash-Next
  GSQ-RCO-IQ3_S — over the 0.005 / 98.0 % limit; pinned `HLT=0` `0.000000 / 100.000 %`) and is the opt-in
  generalized/numeric arm on gfx11.

`tests/test-backend-ops.cpp` adds 6 `DSV4_HC_PRE` `test_hc_gate_mix` cases (`IQ4_NL`/`Q8_0`/`BF16` x 2D/3D `xn`
at `T=263`); `scripts/gate-hc-fusions.sh` adds the ~700-token long-prompt census section (default `mode=1` must
fire `i8_exact>0` on RDNA4 and `i8_exact=0` on RDNA3/3.5 for `IQ4_NL`/`Q8_0`, stay silent for BF16; `mode=2`
fires all; `mode=0` silent).  Verified `test-backend-ops -o DSV4_HC_PRE` 24/24 in default/0/2 on gfx1201,
gfx1151 and gfx1100.  The submission's PR body still described 12 weight types/F16; the folded code and these
docs are the three validated types.  Record: `WORKLOG.md` 261215.017; `ENVIRONMENT.md` §10.9; `DIAGNOSTIC.md`
§10.10; `INVARIANTS.md` r536; `benchmarks/2026-12-15-pr515-hc-gatemix-general.md`;
`archive/work/hc-gatemix-general-r513/`; `CONTRIBUTORS.md` (PR #515).  **r604 update (TODO #474):** the gfx11 default is now the exact `IQ4_NL`/`Q8_0` INT8-WMMA path via the shared `mmb_i8_*` fragment shim (`i8_exact>0` on RDNA3/3.5 too), and the BF16 weight class remains opt-in `=2` on every arch; the old divergent BF16 routed-MMB kernels are removed in the same amendment (see 261222.044).

## Block index — the r383 LAYER blocks

**A block is a LAYER** (the maintainer's decision, 2026-11-29, `archive/work/patch-restructure/LAYER-MAP.md` §7): block `N`
is the *n*-th layer of the delivery, its label names the **highest-level feature it carries**, and its content is
that layer plus whatever foundational infrastructure that feature needs.  So a block is no longer a feature
grouping: **one TU may receive hunks from several blocks**, and a block's commit is a set of added *lines*, not a
set of files.  The per-line ownership is the re-cut's instrument
(`archive/work/patch-restructure/INVENTORY-tools/`), the closure property is `scripts/check-block-closure.py` (`validate-set.sh` check 11:
ratcheted — a re-cut may never GROW the count, and the ratchet only falls; `RATCHET_VIOLATIONS` in the checker is the
number to lower in the commit that removes an edge).  The long-form per-feature notes and the amendment history are in
[`../archive/docs/patch-notes-history.md`](../archive/docs/patch-notes-history.md).

Sizes are `git diff` line counts against the block's parent (what that one commit adds), measured on the
**261206 re-base's** chain (base `c59af87cb`, the hop's re-cut; the per-block note says what moved and why).  The **provenance** column is the measured line share of the r382 feature blocks each layer absorbed
(`archive/work/patch-restructure/INVENTORY-tools/owner-detail.tsv`).

| # | layer | label | +/− | files | absorbed (r382 → line share) |
|---|---|---|---|---|---|
| `0000` | F0 | foundational iface: op/subtype slots, split axes, shared `#define`s (incl. the `FLASH_ATTN_EXT` `src[]` slot policy), `graph_optimize` params, Meta split-state, alloc-dep surface, cross-backend consistency | +8269 / −5102 | 148 | old 00 19 %, 09 19 %, 10 10 % |
| `0001` | F1 | CUDA backend scaffolding: context/pool/slab/arena/VMM/KV-pool, graph capture+replay, the staging transport, the q8_1 cache, `common.cuh` helpers, the CPU wins | +12999 / −298 | 99 | old 10 30 %, 14 26 %, 12 7 % |
| `0002` | F1 | the hybrid HIP all-reduce and its RDNA4 gate | +1659 / −9 | 5 | old 01 51 % |
| `0003` | F2 | the quantize/dispatch API: `type_src1`/`n_chunks`, the GLU quantizers, the mmq/mmvq/mmvf signatures, mmf32, the BF16 src1 cache, vec-dot, `mmvq-rdna` (and the MMVQ parameter-table ids upstream's RDNA1 row is added to) | +6123 / −561 | 60 | old 07 88 %, 08 37 % |
| `0004` | F3 | the FA family: tile/mma/band, native quant K/V, the derived kq mask, the padded GQA-6 fold, the BF16 destination arm, the instances (**r443: the instance set is EXACTLY what the dispatcher can select**) | +20170 / −770 | 1155 | old 05 80 %, 03 2 % |
| `0005` | F3 | the GDN family: chunked prefill (+bf16/gfx11), conv (+ the r489 prefill conv/norm wave form), conv-store, the gather deferral, its ssm/epi/prescan arms | +4261 / −19 | 19 | old 03 84 %, 12 6 % |
| `0006` | F3 | the MoE family: MMB quantized prefill GEMM, top-k routing, the weighted reduction and its fold, the routed decode family, the routed-expert k-quant GEMMs | +9020 / −87 | 23 | old 06 78 %, 08 9 % |
| `0007` | F3 | the small kernels: norm, norm-gated, unary, ple-conv, set-rows, getrows, rope, convert, argsort, top-k, ssm-scan, concat, pool, the instance lists | +7698 / −472 | 91 | old 08 42 %, 10 12 % |
| `0008` | F3 | the expert-cache engine: slab residency, the hook implementations, the UMA store's CUDA side | +14790 / −27 | 28 | old 09 37 %, 12 37 %, 15 63 % |
| `0009` | F3 | TQ1_0/TQ2_0 ternary weights on the GPU and the TQ fusor | +719 | 4 | old 17 75 % |
| `0010` | F3 | the qwen4exp hyper-connection / lightning-indexer / QSA family | +7165 / −65 | 32 | old 11 43 %, 12 26 % |
| `0011` | F4 | the fusion extension: the ordering TU, the dispatcher matchers, the gate+up pair folds (the one arm family that threads a matmul's weight scale), the upstream anchors | +6019 / −2685 | 23 | old 10 20 %, 12 8 % |
| `0012` | F5 | the model/loader/graph/context seams: BF16 KV cache type, cparams, the graph builder, the loader hook, `llama-ext`, the scheduler's staged-repoint restore, **the embeddings row width (r486, `TODO` #394)**, **the tensor split's in-place staged consume and the Meta drain's launch-site scope (r501, `TODO` #388)** | +20239 / −1700 | 156 | old 09 13 %, 12 30 %, 00 24 % |
| `0013` | F5/F6 | the MTP draft family: adaptive draft depth, the draft vocabulary subset, the draft reserve | +2106 / −136 | 14 | old 02 43 %, 13 31 % |
| `0014` | F6 | the streamed KV: the growable region, the fixed-VRAM window, the attendance pool, the MTP draft ring, the overlapped stage | +7124 / −125 | 34 | old 14 39 %, 12 22 % |
| `0015` | F6 | the UMA GTT expert store and the `-lme` host-expert budget | +962 | 4 | old 15 13 %, 09 5 % |
| `0016` | F6 | the server: prompt admission, the KV full stop, fair share/duty, idle-slot parking, the Meta backend's per-context view slot, **restored-prompt retention (`LLAMA_SERVER_CACHE_KEEP`, r666)**, and **`/embedding` sizing its row by the filled width (r486, `TODO` #394)** | +12815 / −837 | 56 | old 16 91 %, 00 2 % |
| `0017` | F6/F7 | the CLI/args surface (the preset-only `env` included), the two catalogues and the three generated docs | +795 / −51 | 16 | old 12 6 %, 03 8 % |
| `0018` | F7 | the load-time model scan: data a GGUF loader never reads (tail, padding, metadata) and a chat template that injects commands; **opt-in since r472, one switch per half, the template half graded**, and since r534 **the CPU multimodal-projector file mapping (`MTMD_MMAP`)** | +1767 / −24 | 28 | new in r469 (PR #419), amended r472 (issue #468) and r481 (issue #478) |
| `0019` | F5/F6 | the two-lane prefill (`--two-lane-prefill` / `-tlp`, **default off**): a second scheduler and interleaved consecutive prefill ubatches, the sub-ubatch split, per-lane output extraction, and the arm gate's refusals/warnings | +1301 / −131 | 17 | promoted from optional `0100` at r535 (PRs #268/#279/#284/#296/#301, @slavap) |
| `0300` | F0/F1 | **TEMPORARY**: `-sm relaxed-tensor` (a local relaxation of upstream #31081); not an official block | +175 / −41 | 12 | old 0300 100 % |

Block `0004`'s file count is `template-instances/*.cu` (the FA instantiations); `0008`'s `+14569` is the expert
cache's engine core; `0012` is the seam layer, so it carries the largest file set after the instances.

### 261215.015 amendment: optional block `0100` (two-lane prefill) is promoted to official block `0019`, `--two-lane-prefill` / `-tlp`

**What landed.**  The optional two-lane prefill artifact (`optional/two-lane-prefill/0100`), active since PRs
#268/#279/#284/#296/#301 (`@slavap`, co-author), becomes official block **`0019`** in the default delivery.
It keeps the same implementation (a second backend scheduler, consecutive wide prefill ubatches paired with
interleaved splits, the sub-ubatch split, per-lane output extraction, and the arm gate) but is now **off by
default** and activated by the new `--two-lane-prefill` / `-tlp` command-line option
(`llama_context_params.two_lane_prefill`); the old `LLAMA_PREFILL_LANES` env var is no longer read.  If the
option is requested on a layout that cannot pair, `sched_reserve()` prints a WARN naming
`--two-lane-prefill (-tlp) ignored (...)` to stderr and stays single-lane.  The remaining tuning/diagnostic env
vars (`LLAMA_LANES_SPLIT_MIN`, `LLAMA_LANES_SPLIT_FRAC`, `GGML_SCHED_PAIR_DEBUG`, `GGML_SCHED_PAIR_HAZARD`) stay.

**Gate 67 finding fixed in the same change.**  `scripts/gate-two-lane-prefill.sh` still asserted `moe_cache = 1`
for `--moe-cache-mib` on a device-resident model; since r507 that option translates to
`MOE_EXPERT_CACHE_MIB_TOTAL` and leaves `cparams.moe_cache_size = 0`, so the pair armed (with no arena: budget 0)
and the old arm failed.  The arm now passes `--moe-cache-mib` on the cache-managed host tier and asserts the
`host_experts = 1` refusal with a 8192 MiB total clearing the 2048 MiB/device floor; the `moe_cache = 1` branch
stays in the arm gate for the C API.  Gate 67 passes 15/15 on gfx1201 (`-sm layer -ot`, text
`86b7f9b5aa80` across default and `-tlp`, no GPU fault).

**Where it landed.**  Block `0019` only (`0000`-`0018` unchanged, `0300` re-cut onto it; 17 files, +1301/-131,
including the three generated docs).  Optional `0100` is archived whole at `archive/work/two-lane-prefill/`
(`n_optional` 1 -> 0, `optional_tree` cleared); `FILE-SET-RETIREMENTS.tsv` carries the promotion decision.
Generated docs (`tools/{cli,completion,server}/README.md`) are regenerated in block `0019` (the last official
block that touches `common/arg.cpp`).

**Gates on tree `2c85882f1d818ce5844432949b2b2c53526c0cb0` / tip `fd8be1651` (gfx1201, ROCm 10.2).**
`validate-set.sh` **OK** (strict apply/tree, 0 optional, rung reconciliation explained by the promotion row,
closure 11, block syntax 76); whole-set `all` build clean; `check-shlib-symbols.sh` 16/16;
`check-gen-docs.sh` ok; `check-windows-paths.sh` safe (6318 paths); `check-windows-portability.sh` OK;
`gate-two-lane-prefill.sh` **PASS 15/15**; coherence 4B `-p "The capital of France is" -n 20` = `1c5d32ac537d`
(default off); canonical `gate-prefill-logits.sh` **0.000000 / 100.000 %**; GPU-fault scan clean.

### 261215.013 amendment: the CPU multimodal-projector file mapping (`MTMD_MMAP`, contributor PR #511, register @ioctlLR), block `0018`

**What it carries.**  Contributor PR #511 (`@ioctlLR`, merged to record their commits; archived at
`archive/work/mmproj-mmap/`) maps a CPU-resident mmproj (`--no-mmproj-offload`) from its file instead of reading it
into anonymous memory.  `mtmd_map_cpu_weights()` in `tools/mtmd/mtmd-model.cpp` (called from `load_tensors` before the
allocation) applies when the projector's buffer type is the CPU device's default buffer type and that device can wrap
a host pointer (`buffer_from_host_ptr`), Linux/macOS only: it computes the span of every tensor, `mmap`s the file
(`PROT_READ | PROT_WRITE, MAP_PRIVATE`), points a CPU host-pointer buffer (`CPU_Mapped`) at `base + lo`, allocates
every tensor into it, and holds the mapping in `std::shared_ptr<void> mtmd_model::data_map` (declared before
`ctx_data` and `buf`, so `munmap` is last).  Every tensor needs a file offset and an offset on the buffer type's
alignment; anything else — a GPU-offloaded projector, another OS, a tensor with no offset, a misaligned GGUF —
falls back to the read path.  `MTMD_MMAP=0` is the kill switch; the mapping is logged by an mtmd INFO line
(`mtmd_map_cpu_weights: <file>: <N> MiB of CPU weights mapped from the file`), visible at `-lv 4`.

**Assessment and corrections.**  The submitted patch applies cleanly (r513 cut; also on r533 and on unadulterated
`8e821c729`), its README sha256 matches, and the claim reproduces on gfx1201/ROCm 10.2: on Qwen3.5-4B Q8_0 + a
642 MiB `mmproj-F16` the mapping line reads 641.26 MiB, the server's peak RssAnon drops 1 525 168 -> 868 512 kB
(-641.3 MiB = the mapped size), RssFile rises 927 668 -> 1 584 268 kB, the greedy reply is identical and the encode
time unchanged (8.59 vs 8.57 s).  **One real defect, in the path the submission marked "Not run": the misalignment
fallback aborted.**  `ggml_backend_dev_buffer_from_host_ptr(dev, base + lo, ...)` was called before any alignment
check, and `ggml_backend_cpu_buffer_from_ptr()` asserts `(uintptr_t) ptr % TENSOR_ALIGNMENT == 0` (32); a legal GGUF
with `general.alignment=16` and its data section 16 mod 32 (built here from the mmproj, data offset 18032) died in
`ggml_backend_cpu_buffer_from_ptr` <- `load_tensors` with exit 134 instead of falling back.  The fold checks
`it->second % align != 0` for every tensor and `(uintptr_t)(base + lo) % align != 0` before creating the buffer, so
the file falls back to the read path.  Two smaller fold corrections: the mapped path completes `progress_callback`
at 1.0 (the read loop drives it to 1.0; the mapped path left the server's mmproj load progress at 0), and the
mapped arm logs its own DBG line instead of the "no_alloc is set" one.

**Where it landed.**  Block `0018` only (blocks `0000`-`0017` unchanged; `0300` replayed strictly; the diff is
`tools/mtmd/mtmd-model.{cpp,h}` only, which is block `0018`'s last-toucher territory; closure 11, block syntax 76
unchanged; rung reconciliation 0 lost / 1 new env `MTMD_MMAP`).

**Gates.**  `scripts/gate-mtmd-mmap.sh` (gate 69, new): the default arm must print the mapping line, `MTMD_MMAP=0`
must not, the greedy text is identical across the arms, the default arm's peak RssAnon is lower by >= 80 % of the
mapped MiB (>= 64 MiB) with RssFile higher by the same, and a generated misaligned GGUF (alignment 16, data
section 16 mod 32) must load through the read path with the same text.  A build with no mapping line fails; the
submitted pre-correction build fails the fallback arm (exit 134).  Result on the release tree: see `WORKLOG.md`
261215.013 and `benchmarks/2026-12-15-pr511-mmproj-mmap.md`.

**Credit** @ioctlLR (Andrew Ward): the mapping, the CPU host-pointer buffer use, the `data_map` lifetime and the
`MTMD_MMAP` kill switch (PR #511); the fold corrections are the delivery's.  `CONTRIBUTORS.md` row, `register`
form; the upstream candidate is `upstream/mmproj-mmap/`.

### 261215.011 amendment: exact per-32 Q8_1 x IQ3_S INT8-WMMA dense prefill and fused SwiGLU, RDNA4-scoped (contributor PR #530, register @zhq445078388), block `0006`

**What it carries.**  Contributor PR #530 (`@zhq445078388`, register in `CONTRIBUTORS.md`; archived at
`archive/work/fix-mmb-bf16-iq3s-exact-i8-r527/`) adds the default-on RDNA4 exact per-32 `Q8_1 x IQ3_S`
INT8-WMMA dense path: `mmb_iq3s_exact_gemm_kernel<128,128>` / `<64,64>` and `mmb_iq3s_exact_glu_kernel`.  A
`block_iq3_s` super-block (110 B = 256 values, 8 x 32-element sub-blocks) is read a 64-element quarter at a
time: `iq3s_grid[512]` is staged once per workgroup into 2 KiB of LDS, the 16 `qs` + 2 `qh` bytes select the
exact integer grid magnitudes, the 8 `signs` bytes are applied as branchless two's-complement
(`(grid ^ (lsb * 0xFF)) + lsb`), and one `scales` nibble pair gives the per-32 `d * (1 + 2*ls)`; it runs
`v_wmma_i32_16x16x16_iu8` against the exact per-32 `Q8_1` activation quantizer/cache PR #501 added, with the
same `fmaf((float) iacc * dA, dB, acc)` accumulation.  It replaces RDNA4's 7-bit BF16 IQ3_S dense path, which
on a 27B IQ3_S GDN requant (`-c 2048 --chunks 8 -ub 2048`, corpus `prompts/kld-corpus-35b-in-domain.txt`) read
**mean KLD 0.031992 / same-top-p 96.579 %** against stock MMQ (limit 0.005 / 98.0 %; base PPL 3.1250).
Admission: IQ3_S dense weights, `M >= 16`, `K >= 256` and `K % 256 == 0`, `T >= GGML_CUDA_MMB_IQ3S_I8_MIN_T`
(128), contiguous, non-compute weight buffer, 2-byte-aligned weight data and 4-byte-aligned src1/dst; RDNA4
only, subordinate to `GGML_CUDA_MMB=0` and to the opt-in `MMB_I8=1` / `MMB_FP8=1` arms.  Knobs:
`GGML_CUDA_MMB_IQ3S_I8` (default `1`), `_IQ3S_I8_GLU` (default `1`), `_IQ3S_I8_MIN_T` (default `128`); census
`MMB_IQ3S_CENSUS` under `GGML_CUDA_MMB_LOG=1`.  The fold also removes `IQ3_S` from the RDNA4
`mmb_dense_tmask()` and adds a `mmb_dense_type_ok()` RDNA4 guard, so every IQ3_S dense shape the exact path
declines goes to stock MMQ, never the BF16 tile; `GGML_CUDA_MMB_IQ3S_I8=0` therefore restores stock MMQ on
RDNA4.  `mmb_wtype_mask()` is not changed (the routed IQ3_S path is separate and already exact).

**Assessment.**  The submitted code needed no functional correction; core claims reproduce on gfx1201 /
ROCm 10.2, with the numbers and point matched exactly: premise and fix at ctx 2048 / chunks 8 / ub 2048 on a
12 008.30 MiB IQ3_S requant (440 IQ3_S + 65 Q4_K + `output.weight` Q6_K + 360 F32, sha256 `f104c1aa...`) read
r532 default vs `MMB=0` **0.031992 / 96.579 %** (base PPL 3.1250, base sha256 `c510fea7...`); r533 default vs
the same base **-0.000000 / 99.988 %** (submitted: 99.988 ± 0.012 %), `IQ3S_I8=0` (now MMQ) **-0.000000 /
100.000 %**, fused-vs-unfused (`IQ3S_I8_GLU=0`, chunks 4) **-0.000000 / 100.000 %**; the local 27B UD-IQ3_S
reads **-0.000000 / 100.000 %** (premise 0.011106 there).  `llama-bench` pp512/pp2048/pp4096 (2 interleaved
rounds, `-ub 2048`, `ROCBLAS_USE_HIPBLASLT=0`) read **+27.9 % / +21.1 % / +21.2 %** vs r532's BF16 path and
**+3.4 % / +5.5 % / +5.8 %** vs stock MMQ on one R9700 — the vs-BF16 claim reproduces (the contributor's
+24..32 %), while the vs-MMQ row is smaller here than their +5.4..7.3 % (their MMQ baseline was slower on
ROCm 10.0).  `test-backend-ops` `MUL_MAT type_a=iq3_s` **60/60** default (`gemms=4 dense_128=1 dense_64=3`)
and **60/60** at `MIN_T=16` (`gemms=10 dense_128=1 dense_64=9`), `MUL_MAT_FUSION iq3_s` 1/1 (`glu_pairs=1`).
The submission's 56/56 `MUL_MAT type_a=iq3_s` default run never reached the new dense kernels (its cases are
below the floor); the fold adds four `MUL_MAT type_a=iq3_s` cases with `K = 256` reaching both tile geometries
at `min_t=128`.

**RDNA3/RDNA3_5 scope finding (unchanged, RDNA4-scoped).**  The exact path is RDNA4-only; on gfx1100 (`fingon`)
and gfx1151 (`halo`) the change compiles and `MUL_MAT type_a=iq3_s` reads 60/60 with the arm inert (`gemms=0
non_rdna4=3`).  The generic BF16 dense IQ3_S path there is the same deferred precision debt as r532's Q5_0
finding, carried in `archive/work/rdna3-mmb-bf16-precision/`.

**Where it landed / verified.**  Block `0006` only (blocks `0007`-`0300` replayed strictly; closure 11, block
syntax 76); release `v19-8e821c729-r533` derived tip `e243ee075`, default tree
`c50a7e49690ba89bce74975834285ee070f22d6b`, optional `0100` tree
`5845786d11ceff059f1657e3100587c448826628` (sha256
`e2b66f4e4b4b5c846e04ceaf186e0c34b77334ea37f96d40b05c457ff85000a0`).  `validate-set.sh` OK (strict
apply/tree, optional strict apply/tree, rung 0 unexplained / 3 new env vars, closure 11, syntax 76, credit 0
debt, Windows portability/system headers/hygiene OK); whole-set `all` build clean; `check-shlib-symbols.sh`
16/16; `check-offline-tests.sh` PASS; `check-gen-docs.sh` ok; `check-windows-paths.sh` safe;
`gate-optional-build.sh` PASS (all, 16/16 shlibs); coherence `111 chars sha=7e6229b260f6`; canonical
`gate-prefill-logits.sh` 0.000000 / 100.000 %; IQ3_S point -0.000000 / 99.988 % default and -0.000000 /
100.000 % under `IQ3S_I8=0`; `gate-mmb-fp8.sh --skip-kld` PASS; `gate-mmb-i8.sh --skip-kld` PASS; GPU-fault
scan clean.  The contributor's Windows/gfx1201 arms remain theirs.

### 261215.009 amendment: exact per-32 Q8_1 x Q5_0 INT8-WMMA dense prefill and fused SwiGLU, RDNA4-scoped (contributor PR #529, register @zhq445078388), block `0006`


**What it carries.**  Contributor PR #529 (`@zhq445078388`, register in `CONTRIBUTORS.md`; archived at
`archive/work/fix-mmb-bf16-q50-exact-i8-r527/`) adds the default-on RDNA4 exact per-32 `Q8_1 x Q5_0`
INT8-WMMA dense path: `mmb_q50_exact_gemm_kernel<128,128>` / `<64,64>` and `mmb_q50_exact_glu_kernel`, reading
two native 22-byte `block_q5_0` blocks (44 B = 11 `uint32_t`, 4B-aligned for `K % 64 == 0`), unpacking the
exact signed 5-bit integers in `[-16, +15]` with the `qh` high bits in registers, and running
`v_wmma_i32_16x16x16_iu8` against the exact per-32 `Q8_1` activation quantizer/cache PR #501 added, with the
same `fmaf((float) iacc * dA, dB, acc)` accumulation.  It replaces RDNA4's 7-bit BF16 Q5_0 dense path, which
on a 27B Q5_0 GDN requant (`-c 2048 --chunks 8 -ub 2048`, corpus `prompts/kld-corpus-35b-in-domain.txt`) read
**mean KLD 0.016190 / same-top-p 97.654 %** against stock MMQ (limit 0.005 / 98.0 %; base PPL 2.4852).
Admission: Q5_0 dense weights, `M >= 16`, `K >= 64` and `K % 64 == 0`, `T >= GGML_CUDA_MMB_Q50_I8_MIN_T` (128),
contiguous, non-compute weight buffer, 4-byte-aligned data; RDNA4 only, subordinate to `GGML_CUDA_MMB=0` and
to the opt-in `MMB_I8=1` / `MMB_FP8=1` arms.  Knobs: `GGML_CUDA_MMB_Q50_I8` (default `1`), `_Q50_I8_GLU`
(default `1`), `_Q50_I8_MIN_T` (default `128`); census `MMB_Q50_CENSUS` under `GGML_CUDA_MMB_LOG=1`.  The fold
also removes `Q5_0` from the RDNA4 `mmb_wtype_mask()` / `mmb_dense_tmask()` sets and adds a `mmb_dense_type_ok()`
RDNA4 guard, so every Q5_0 shape the exact path declines goes to stock MMQ, never the BF16 tile;
`GGML_CUDA_MMB_Q50_I8=0` therefore restores stock MMQ on RDNA4.

**Assessment.**  The submitted code needed no functional correction; core claims reproduce on gfx1201 /
ROCm 10.2, with the numbers and point matched exactly: premise and fix at ctx 2048 / chunks 8 / ub 2048 on an
18.08 GiB Q5_0 requant (505 tensors Q5_0, `output.weight` Q6_K) read r531 default vs `MMB=0` **0.016190 /
97.654 %**; r532 default vs the same base **-0.000000 / 100.000 %**, `Q50_I8=0` (now MMQ) **-0.000000 /
100.000 %**, fused-vs-unfused (**`Q50_I8_GLU=0`**, chunks 4) **-0.000000 / 100.000 %**.  `llama-bench`
pp512/pp2048/pp4096 (2 interleaved rounds, `ROCBLAS_USE_HIPBLASLT=0`) read **+36.7 % / +28.3 % / +27.1 %** vs
r531's BF16 path and **+8.2 % / +8.5 % / +7.4 %** vs stock MMQ on one R9700 — the vs-BF16 claim reproduces
(the contributor's +28-39 %), while the vs-MMQ row is smaller here than their +30 % (their MMQ baseline was
1290-1330 t/s; local ROCm 10.2 reads 1449-1460).  `test-backend-ops` `MUL_MAT type_a=q5_0` **67/67** default
(census `gemms=4 dense_128=1 dense_64=3`) and **67/67** at `MIN_T=16` (`gemms=9`), `MUL_MAT_FUSION q5_0` 1/1
(`glu_pairs=1`), `MUL_MAT q8_0` 127/127, `iq4_nl` 97/97, `MUL_MAT_ID` 1527/1527.  The submission's 63/63
`MUL_MAT type_a=q5_0` default run was below the floor and never reached the new kernels; the fold adds four
`MUL_MAT type_a=q5_0` cases (the IQ4_NL four) reaching both tile geometries at `min_t=128`.

**RDNA3/RDNA3_5 scope finding (measured, deferred by the maintainer).**  The same BF16 Q5_0 dense defect
reproduces on gfx1100 (`fingon`) and gfx1151 (`halo`): r531 default vs `MMB=0` reads **mean KLD 0.015982 /
same-top-p 96.848 %** (FAIL) on both (base PPL 2.5097, base sha256 `1a152bba...`, identical across the two).
The generic BF16 dense path there also covers every other quantized type, and on this mixed file the `Q6_K
output.weight` alone leaves a separate 0.002015 / 97.923 % residual against MMQ (Q5_0 and Q6_K excluded gives
`-0.000005 / 100.000 %`).  Routing Q5_0 to MMQ on those boxes fixes Q5_0 but costs prefill: gfx1100
-0.9 / -3.5 / -3.4 % at pp512/2048/4096 and gfx1151 -19.8 / -8.7 / -8.9 %.  The maintainer's decision
(2026-12-15): keep r532 **RDNA4-scoped** (non-RDNA4 behaviour unchanged) and carry the gfx11 findings in the new
campaign `archive/work/rdna3-mmb-bf16-precision/` for a follow-up session on those architectures directly.

**Where it landed / verified.**  Block `0006` only (blocks `0007`-`0300` replayed strictly; closure 11, block
syntax 76); release `v19-8e821c729-r532` derived tip `c22670445`, default tree
`32f296b87f2671b52f68353abeb079e78be9d174`, optional `0100` tree
`489c4b3de768a7cf6b3e89e176f426342736cb05` (sha256
`f218fa26175b4c37cb5f05703ca5f717b41544bb35cfe8108a9da7f6abd91d98`).  `validate-set.sh` OK (strict
apply/tree, optional strict apply/tree, rung 0 unexplained/0 new, closure 11, syntax 76, credit 0 debt 145
rows, Windows portability/system headers/hygiene OK); whole-set `all` build clean; `check-shlib-symbols.sh`
16/16; `check-offline-tests.sh` PASS (4 environment-exempt); `check-gen-docs.sh` ok;
`check-windows-paths.sh` safe (6301 paths); `gate-optional-build.sh` PASS (all, 16/16 shlibs);
coherence `111 chars sha=7e6229b260f6`; canonical `gate-prefill-logits.sh` 0.000000 / 100.000 %; Q5_0 point
-0.000000 / 100.000 % default and under `Q50_I8=0`; `gate-mmb-fp8.sh --skip-kld` PASS; `gate-mmb-i8.sh
--skip-kld` PASS (14/0/4); GPU-fault scan clean.  The contributor's Windows/gfx1201 arms remain theirs.

### 261215.007 amendment: the RDNA3_5 few-row MMQ WMMA exception is removed and the RDNA WMMA arm is deleted (no tombstone), block `0007`

**What it removes.**  D112's RDNA3_5-only few-row MMQ WMMA arm (`mmq_few_use_wmma()` default-on there) was the one
remaining live `GREEDY-PURITY.md` invariant-1 exception: its per-type column windows (3/6/7 start) split the W=1..8
band between MMVQ decode and WMMA verify.  On the r530 tree the **unpinned** width probe fails on gfx1151
(`Qwen3.6-27B-Q6_K` FAIL 0.172496 flat / 0.262796 boundary; `Qwen3.8-27B-UD-Q4_K_XL` under the old default FAIL
0.621185), and it escaped the routine gates because the canonical probe model is `Q8_0` (the arm only serves
Q4_K/Q5_K/Q6_K/IQ4_NL) and the r514 K-quant arm pinned `GGML_CUDA_MMQ_FEW_WMMA=0`.

The uniform alternative was measured and rejected: lowering the RDNA3_5 minima to 1 gives PASS maxdiff 0 on both
K-quant models, but the WMMA tile computes eight columns even at W=1 — `test-backend-ops perf MUL_MAT` q4_K n=1 goes
~52 -> ~103 µs and `llama-bench` tg64 on 27B `UD-Q4_K_XL` falls **7.25 -> 5.39 t/s** (~25 %).  So the arm is
deleted instead of shipped default-off: `mmq-few.cu`'s `AMD_WMMA_AVAILABLE` body, kernel, launchers, column range,
policy and three dispatch branches; `quantize.cu`/`quantize.cuh`'s `wmma` template arms,
`quantize_mmq_few_wmma_q8_1_cuda` and the `MMQ_FEW_WMMA_*` constants/layout; and the `GGML_CUDA_MMQ_FEW_WMMA`
variable.  NVIDIA's non-WMMA few-row path and the MUSA stub are untouched; on AMD `ggml_cuda_mmq_few_min_ncols()`
returns 0 at the `ampere_mma_available` gate.

**Validated on all three arches (on the applied r531 tree; remote builds restored clean after testing).**  gfx1151:
both K-quant probes **PASS maxdiff 0**; `MUL_MAT` q4_K/q5_K/q6_K/iq4_nl **449/449**; MTP `draft-mtp n_max 7` on 27B
`UD-Q4_K_XL` **24.3 -> 26.8-26.9 t/s** arm-on -> arm-off (Q6_K MTP neutral).  gfx1100 (`fingon`, RX 7900 XTX):
`Qwen3.8-27B-UD-Q4_K_M` probe PASS maxdiff 0 and `MUL_MAT` **449/449**; gfx1201 (`radix`, R9700):
`Qwen3.8-27B-Q6_K` probe PASS maxdiff 0 and `MUL_MAT` **449/449**.  A leftover `GGML_CUDA_MMQ_FEW_WMMA=1` is
ignored and the probe stays PASS.  RDNA3_0/RDNA4 default behaviour was already off and is unchanged.

**Where it landed.**  Block `0007` only (the block that owns `mmq-few.cu` and the policy comment); its added-line
count in `mmq-few.cu` falls 32 -> 1 because it now deletes upstream's arm rather than adding the policy comment, and
the env var retires — both are decision rows in `FILE-SET-RETIREMENTS.tsv` for the r530 transition.  Optional `0100`
was re-cut on the new default tree.  Facts: `INVARIANTS.md` r531; `DIAGNOSTIC.md` §34.2;
`ENVIRONMENT.md` §34; `benchmarks/2026-12-15-few-row-wmma-removed.md`.

### 261215.005 amendment: exact per-32 Q8_1 x IQ4_NL INT8-WMMA dense prefill and fused SwiGLU becomes the default (contributor PR #528, register @zhq445078388), block `0006`

**What it carries.**  Contributor PR #528 (`@zhq445078388`, register in `CONTRIBUTORS.md`; archived at
`archive/work/fix-pr492-pr497-iq4nl-exact-i8-r527/`) adds the default-on RDNA4 exact per-32 `Q8_1 x IQ4_NL`
INT8-WMMA dense path: `mmb_iq4nl_exact_gemm_kernel<128,128>` / `<64,64>` and
`mmb_iq4nl_exact_glu_kernel`, reading the native 18-byte `block_iq4_nl` (d + 16 packed nibbles) directly,
unpacking the `kvalues_iq4nl` codebook through 3x `v_perm_b32` into signed int8, and running
`v_wmma_i32_16x16x16_iu8` against the exact per-32 `Q8_1` activation quantizer/cache PR #501 added, with the
same `fmaf((float) iacc * dA, dB, acc)` accumulation.  It intercepts ahead of the RDNA4 `mmb_tall_shape`
7-bit BF16 path (an IQ4_NL GDN recurrent gate projection M=48 K=5120 T>=2048 read mean KLD 0.016157 / max KLD
19.05 against stock MMQ on the contributor's 15.01 GiB all-IQ4_NL requant).  Admission: IQ4_NL dense weights,
`M >= 16`, `K >= 64` and `K % 64 == 0`, `T >= GGML_CUDA_MMB_IQ4NL_I8_MIN_T` (128), contiguous, non-compute
weight buffer, 4-byte-aligned data; RDNA4 only, subordinate to `GGML_CUDA_MMB=0` and to the opt-in
`MMB_I8=1` / `MMB_FP8=1` arms.  Knobs: `GGML_CUDA_MMB_IQ4NL_I8` (default `1`), `_IQ4NL_I8_GLU` (default `1`),
`_IQ4NL_I8_MIN_T` (default `128`); census `MMB_IQ4NL_CENSUS` under `GGML_CUDA_MMB_LOG=1`.  The submission's
test change was one `MUL_MAT_FUSION` IQ4_NL case; the fold adds four `MUL_MAT type_a=iq4_nl` cases (`m=48` and
`m=193`, both `n=257,k=320` for the `<64,64>` tile and partial tiles; `m=128,n=128,k=64` aligned minimum; and
`m=1024,n=1024,k=64` for the `<128,128>` tile past the `nsm*2` workgroup threshold), because at the default
`min_t` the pre-existing eval cases never reached the dense kernels (`gemms=0` before the fold).

**Assessment notes (claims measured, not assumed).**  The submitted code needed no functional correction:
exactness, text identity, census and speed all reproduce here on gfx1201 / ROCm 10.2.  Two claims are stated
narrower in this record: (1) the tall-shape BF16 regression requires an IQ4_NL `ssm_alpha`/`ssm_beta` -- the
local 16.24 GiB `Qwen3.8-27B-IQ4_NL` keeps those weights F32, so its default-vs-`MMB=0` KLD at -c 2048/chunks 4
reads 0.000000 and the regression is the contributor's 15.01 GiB requant's; (2) `MMB_IQ4NL_CENSUS` is silent on
a long prompt on gfx1100/gfx1151 (where the generic non-RDNA4 dense path is default-off since r556, opt-in
`GGML_CUDA_MMB_DENSE=1`), but a
prompt in `[128, mmb_min_t)` prints the `non_rdna4` fallback line, exactly as `MMB_Q80_CENSUS` already does.
The `M >= 16` floor also leaves the M=4 HC-inject shape (Qwen3.8-Flash-Next IQ4_NL) on its pre-existing path,
matching `tall_min_m=16`; it is documented, not a defect.

**Where it landed / verified.**  Block `0006` only (blocks `0007`-`0300` replayed strictly, closure 11, block
syntax 76); on tree `f3f4a34bb6d65ea3b6379dc5de8171b336e8f00f` (optional `0100` tree
`b4bf0a2971eb7b142d77b93cf9e5db76368a021d`, sha256
`9bba6661966a41c89005eb8c742ff3e033e2bd05f2940a1b3a731b3fdc2bb56e`): `validate-set.sh` OK (strict apply/tree,
optional strict apply/tree, rung 0 unexplained/0 new, closure 11, syntax 76, credit 0 debt, Windows
portability/system headers/hygiene OK), whole-set `all` build clean, `check-shlib-symbols` 16/16,
`check-offline-tests` PASS (4 environment-exempt), `check-gen-docs` ok, `check-windows-paths` 6296,
`gate-optional-build` PASS (all, 16/16 shlibs), coherence `111 chars sha=7e6229b260f6`, canonical
`gate-prefill-logits` 0.000000 / 100.000 %, IQ4_NL point (`ctx 512 / chunks 10 / ub 512`, `Qwen3.8-27B-IQ4_NL`)
**0.000000 / 100.000 %** against `GGML_CUDA_MMB_IQ4NL_I8=0` (base PPL 7.4023, base sha256 `109c7b14...`),
fused-vs-unfused chain **0.000001 / 100.000 %** (chunks 4, against `_GLU=0`), one greedy hash (`171 chars
sha=c04477909872`) across default / `_IQ4NL_I8=0` / `_GLU=0` / `MMB=0`, `test-backend-ops MUL_MAT IQ4_NL`
**97/97** default (census `gemms=4 dense_128=1 dense_64=3`) and **97/97** at `MIN_T=16` (`gemms=13 dense_128=3
dense_64=10`, `fallback=2` includes `m_lt_16=1`), `MUL_MAT_FUSION iq4_nl` 1/1, `MUL_MAT Q8_0` 127/127,
`MUL_MAT_ID` 1527/1527, `gate-mmb-fp8.sh --skip-kld` PASS (default `108 chars sha=97799798a6b1`, `FP8=1`
`gemms=1191 glu_pairs=189`), `gate-mmb-i8.sh --skip-kld` PASS (14 passed/0 failed/4 skipped, default
`sha=f89b858b7fbd`, `I8=1` `gemms=397 glu_pairs=63`), `llama-bench` pp512/pp2048/pp4096 **+4.5 %** 1 device
with `ROCBLAS_USE_HIPBLASLT=0` on the standard 27B IQ4_NL file (its 257 IQ4_NL layers are mixed with Q6_K/Q8_0),
gfx1100/gfx1151 `mmb.cu` compiles clean (0 warnings) and runtime inert (default text == `_IQ4NL_I8=0` on both
boxes; long-prompt census silent; short-prompt `non_rdna4` fallback noted above), GPU-fault scan clean.  The
contributor's Windows/gfx1201 arms remain theirs.

### 261215.003 amendment: activation-cache key, root and capacity fixes for the RDNA4 quantized dense arms (contributor PR #527, register @zhq445078388), block `0006`

**What it carries.**  Contributor PR #527 (`@zhq445078388`, register in `CONTRIBUTORS.md`; archived at
`archive/work/fix-pr488-pr497-pr501-act-cache-r527/`) fixes the per-context activation cache shared by the
RDNA4 quantized dense arms (`mmb_fp8_activation`, `mmb_i8_activation`, `mmb_q80_i8_activation`).
`mmb_fp8_act_entry` now carries `K`, `T`, `kind` (`MMB_ACT_FP8`, `MMB_ACT_I8_FWHT256`, `MMB_ACT_Q8_1_PER32`) and
`cap_bytes`, and the lookup matches `(root, data, K, T, kind)` instead of `(root, data, total_bytes)`.  That
closes a collision class where a reshaped view with the same `T*K` product (the same `total_bytes` and
`scale_off`) or the shared list's other converter could hit a stale conversion; the separate `cap_bytes` keeps a
reused pool buffer's original recorded capacity instead of shrinking it to the reused tensor size, so a larger
activation later does not needlessly evict it.  `mmb_fp8_act_root()` walks a `view_src` chain to the root
(defensive: `ggml_new_tensor_impl()` flattens nested views at creation; the other MMB/GDN sites use the same
while-loop form).  No arithmetic change and no new knob.

**Where it landed / verified.**  Block `0006` only (blocks `0007`-`0300` replayed strictly, closure 11, block
syntax 76); on tree `089a3b37dc5301bdb0f72b0defb4d48b3962ce9d` (optional `0100` tree
`d10796193322d81b78de5fb61830f72b0af49cdd`, sha256
`9af08b9c51c8efe6d8452b4f4cec1d182ff5a30c34b798ced97218c57c363457`): `validate-set.sh` OK (strict apply/tree,
optional strict apply/tree, rung 0 unexplained/0 new, closure 11, syntax 76, credit 0 debt 142 rows, Windows
portability/system headers/hygiene OK), whole-set `all` build clean, `check-shlib-symbols` 16/16,
`check-offline-tests` PASS (4 environment-exempt), `check-gen-docs` ok, `check-windows-paths` 6293,
`gate-optional-build` PASS (all, 16/16 shlibs), coherence `111 chars sha=7e6229b260f6`, canonical
`gate-prefill-logits` 0.000000 / 100.000 %, `test-backend-ops MUL_MAT_ID` 1527/1527, `MUL_MAT Q8_0` 127/127,
`MUL_MAT Q4_K` `MMB_I8=1` 159/159 and `MMB_FP8=1` 158/159 (expected E4M3 NMSE 0.001336 > 0.0005),
`gate-mmb-fp8.sh --skip-kld` PASS (default `108 chars sha=97799798a6b1`, `FP8=1` `gemms=1191 glu_pairs=189
act_cvt=762 act_hit=240`), `gate-mmb-i8.sh --skip-kld` PASS 14/0/4 (default `sha=f89b858b7fbd`, `I8=1`
`gemms=397 glu_pairs=63 act_cvt=254 act_hit=80`), gfx1100/gfx1151 single-TU compiles of `mmb.cu` clean, GPU-fault
scan clean.  The contributor's Windows/gfx1201 arms remain theirs; the non-RDNA4 runtime gate arms are skipped on
this gfx1201 box.

### 261215.001 amendment: explicit pointer-alignment guards for the RDNA4 MoE and MMB predicates (contributor PR #526, register @zhq445078388), block `0006`

**What it carries.**  Contributor PR #526 (`@zhq445078388`, register in `CONTRIBUTORS.md`; archived at
`archive/work/rdna4-align-guards-r527/`) adds base-pointer alignment checks to the delivery's RDNA4 MMB and
routed-expert predicates so a misaligned view falls back to MMQ instead of issuing an unaligned vector load:
`mmb_fp8_supported_mm()` / `mmb_i8_supported_mm()` check `src0->data` against the layout's vector width
(16 B Q4_K/Q5_K, 4 B IQ4_XS/Q8_0/IQ4_NL, 2 B Q6_K for FP8; 8 B Q4_K/Q5_K/IQ4_XS, 2 B Q6_K/Q8_0/IQ4_NL for I8),
`src1->data` 16 B (the float4 activation conversion) and `dst->data` 4 B; `mmb_q80_i8_supported_mm()` makes its
4 B `src0->data` check null-safe and adds the 4 B `src1`/`dst` checks.  `mkqf_glu_shape_ok()` /
`mkqf_mul_mat_id()` check `src1->data` 16 B (float4), the weight base/row/expert strides (16 B Q4_K/Q5_K
`const int4 *`, 2 B Q6_K/IQ/Q2_0 `__builtin_assume_aligned(b, 2)`) and `dst`/`glu_dst` 16 B (the float4
write-back).  Normal aligned GGUF weights and pool activations are unchanged; a misaligned view is declined and
MMQ serves the op.

**Corrections folded.**  Two guard widths in the submission were narrower than the kernels they guard:
(1) `mmb_fp8_supported_mm()` checked `src1->data` 4 B, while `mmb_cvt_f32_fp8_row_{1,2}pass_kernel` dereferences
it as `const float4 *` (16 B); the fold checks 16 B.  (2) `mkqf_mul_mat_id()` / `mkqf_glu_shape_ok()` checked
`dst`/`glu_dst` 4 B, while the kernels' write-back takes a `float4` store whenever `(stride_col_dst | i0) & 3 ==
0` — a condition that does not include the base pointer — so a 4-aligned base would still take the misaligned
vector store; the fold checks 16 B.  The submission's prose kernel names (`mmb_i8_fwht_act_kernel`,
`mkqf_f32_to_f16_*`) are the tree's `mmb_i8_cvt_f32_fwht256_kernel`, `mmb_cvt_f32_fp8_row_*`,
`mkqf_rows_to_f16` / `mkqf_flat_to_f16`.

**Where it landed / verified.**  Both files' code lives in block `0006` (no later block's hunk moved); the block
`0006` commit carries the guards, blocks `0007`-`0300` replayed strictly, and closure stayed 11.  On this box
(gfx1201, ROCm 10.2): whole-set `all` build clean; `check-shlib-symbols` 16/16; `test-backend-ops` `MUL_MAT_ID`
**1527/1527**, `MUL_MAT -p type_a=q8_0` **127/127**, `MUL_MAT -p type_a=q4_K` `MMB_I8=1` **159/159** (census
`gemms=1 dense=1(q4k=1)`) and `MMB_FP8=1` **158/159** (the expected E4M3 NMSE `0.001336 > 0.0005` case, census
`gemms=1`); `gate-mmb-fp8.sh --skip-kld` PASS (default `108 chars sha=97799798a6b1`, `FP8=1` `gemms=1191
glu_pairs=189`, `MMB=0` restore, 2/2 and 3/3-rank census, short prompt inert); `gate-mmb-i8.sh --skip-kld` PASS
14/0/4 (default `sha=f89b858b7fbd`, `I8=1` `gemms=397 glu_pairs=63`, multi-GPU text identity, short prompt
inert); coherence `111 chars sha=7e6229b260f6`; canonical `gate-prefill-logits.sh` **0.000000 / 100.000 %**; a
Qwen3.6-35B-A3B-UD-Q4_K_M prefill arm reads `73 chars sha=86b7f9b5aa80` twice with `MOE_KQ_CENSUS int8=0 ...
f16=156 f16_declined=0 f16_glu=78`; gfx1100 and gfx1151 single-TU compiles of both changed TUs clean; GPU-fault
scan clean.  Optional `0100` re-cut on the new default tree: sha256
`305a2ea50b1009a9c72bd1846e98f3d930b43e7b4d2cfc81937f2829dd006cfa`, tree
`0006c9ceef9f24698e34a8a147822120b3f898c8`.

### 261214.025 amendment: native mixed K/V in QSA/QSA3, the compiled-pair context gate and the FLASH_ATTN_QSA op oracle (contributor PR #519, register @zhq445078388), block `0012` (+ `0300` error line)

**What it carries.**  Contributor PR #519 (`@zhq445078388`, register in `CONTRIBUTORS.md`; the PR's `wip/`
campaign archived at `archive/work/qsa-mixed-kv-r515/`) adds native mixed K=`q8_0` / V=`q4_0|q5_1` support to
the qwen4exp sparse-attention path and an op-matrix oracle for it.  `flash_attn_qsa` is templated on
`<D, type_K, type_V>` with a native K=Q8_0 / V=dequant staging arm; `fattn-qsa3.cu` adds
`qsa3_pack_values_{q4_0,q5_1}_kernel` and the pack-view predicate serves V Q4_0/Q5_1 **only when K is Q8_0**
(the mixed pair), so the diagonal q4_0/q4_0 and q5_1/q5_1 qwen4exp prefill paths keep their F16-cast V packs;
`ggml_flash_attn_qsa_set_packed()` allows packed V Q4_0/Q5_1 only for K=Q8_0; `qwen4exp.cpp` separates
`type_k`/`type_v` in the QSA/QSA3 predicates and pack builders; `llama_kv_mixed_pair_supported()` probes each
KV layer's assigned device via `ggml_backend_dev_supports_op()` for FLASH_ATTN_EXT (and FLASH_ATTN_QSA on
qwen4exp) so an uncompiled mixed pair is **refused at context creation** instead of accepted and silently
placed on the CPU, lifting the QWEN4EXP exclusion while retaining MLA/DeepSeek32/DeepSeek4/DeepSeek41.
`tests/test-backend-ops.cpp` extends `test_flash_attn_qsa` with independent `type_K`/`type_V` and adds 20
mixed cases (VEC D=128/256/GQA 8/12 and QSA3 packed WMMA GQA 8/12, 53/53 both arms against the CPU reference).
`scripts/gate-mixed-kv.sh` adds `FLASH_ATTN_QSA` to arm 1 and converts the qwen4exp arm to positive mixed-KV
verification; its CPU-fallback check runs with `-lv 2` because the `resolve_fused_ops` device-mismatch line is
a WARN that llama-cli's default ERROR threshold hides (found on review).  The default `GGML_CUDA_FA_QUANTS`
list is unchanged: no mixed pair is compiled by default.

**What the fold verified and adjusted.**  The submission was cut at r515 and applies cleanly to r525; the
review folded two corrections: (1) the K=Q8_0 restriction on the V Q4_0/Q5_1 pack path (the submitted
production code allowed it for any K, which silently changed the diagonal q4_0/q4_0 and q5_1/q5_1 paths and
disagreed with its own test helper); (2) the `-lv 2` gate fix above.  On gfx1201/ROCm 10.2 the default build
passes `FLASH_ATTN_QSA` 53/53 and refuses `q8_0/q4_0`/`q8_0/q5_1` on Qwen3.8-27B and Qwen4-35B-A3B with the
same-K/V message; the mixed-pair build passes 53/53 and both models accept both mixed pairs with zero CPU
fallback (`-lv 2`), while `GGML_CUDA_FA_KV_MIXED=0` is cleanly refused.  The contributor's Windows arms remain
theirs.  The mixed real-model arms were submitted as tested together with PR #520; #519's QSA support is
self-contained (verified without #520) and #520's alloc/host fixes remain a separate PR.

**Where it landed.**  The QSA/QSA3 kernel templates, qwen4exp predicates/pack builders, context-gate probe
and `test-backend-ops` cases sit in block `0012` (the block that already owns the templated QSA kernel and the
QSA graph/context seams); the block `0300` error line carries the new mixed-form message.  No new block;
closure 11, block syntax 76.  `DIAGNOSTIC.md` §8 (`GGML_CUDA_FA_KV_MIXED`), `ENVIRONMENT.md` and `MANIFESTS.md`
gate 7 are corrected for the compiled-pair refusal; optional `0100` is re-cut on the new default tree.

### 261214.027 amendment: mixed-KV FA host/scratch sizing and asymmetric K/V cell geometry in the KV window and attendance pool (contributor PR #520, register @zhq445078388), blocks `0004` + `0014` + `0016`

**What it carries.**  Contributor PR #520 (`@zhq445078388`, register in `CONTRIBUTORS.md`; the PR's `wip/`
campaign archived at `archive/work/mixed-kv-alloc-and-window-r515/`) closes the two functional gaps the r526
mixed-KV fold left open.  (1) The FA host-stage query `ggml_cuda_fattn_kv_pair_native_host()` now answers true
for a compiled mixed K=`q8_0` / V=`q4_0|q5_1` pair (so `--fit` / memory breakdown reserves no F16 staging arena
for it); `ggml_cuda_flash_attn_ext_get_alloc_size()` skips the whole-cache F16 staging scratch when the TILE
(non-indexed) or MMA instance reads both operands natively; `ggml_cuda_fattn_band_wmma_applies()` carries the
same compiled-pair guard as `ggml_cuda_flash_attn_ext_supported()`.  (2) `kv_window_setup()` tracks uniform
`cell_k` and `cell_v` separately and sums `ck + cv` per layer (`cell_all = cell_sum * n_stream`), so `--kv-window`
composes natively with the asymmetric cache (the VMM region growth and the KV stage ring already tracked each
tensor's own `nb1`); the attendance-pool geometry check does the same.

**What the fold verified and adjusted.**  The submission applies cleanly at r526 and its `--kv-window` claim
reproduced on gfx1201/ROCm 10.2: before the fold a mixed `q8_0/q4_0` cache logged `the windowed KV is unavailable
for this cache (non-uniform K/V cell geometry across layers)`; after it Qwen3.8-27B Q4_K_M (`-ctk q8_0 -ctv q4_0
-c 24576 --kv-window 4096`, long prompt) logged `WINDOWED KV ENABLED`, slid 64 mappings to host across the two
different tensor strides (1088 B K / 576 B V per cell) with no `refusing to flip`, and read the same greedy text
as the no-window arm (`52 chars sha=b3de97c70c88`); Qwen3.6-35B-A3B (`-sm layer`, 2 devices) and
Qwen4-35B-A3B-UD-Q4_K_XL (`-sm layer`, 2 devices) both enabled the asymmetric window too.  **One correction was
required**: the submitted attendance-pool geometry relaxation let a mixed pair reach the pool, whose
`ggml_kv_pool()` and `ggml_cuda_kv_pool()` still asserted K and V share a type (`ggml.c:6008`), aborting at graph
build (`GGML_ASSERT(mirror_k->type == mirror_v->type && pool_k->type == pool_v->type) failed`).  The pool copy and
verify kernels already carried each operand's own row stride, so the fold replaces that assertion with per-operand
`mirror == pool` type checks plus a shared cell-grid check (and adds the V-side `ne[1]`/layout asserts), and corrects
the `kv_window_setup` comment.  Verified on Qwen4-35B-A3B-UD-Q4_K_XL (`-sm layer`, 2 devices, `-ctk q8_0 -ctv
q4_0`, `LLAMA_QSA_DENSE_DECODE_UNTIL=0 LLAMA_QSA_DENSE_SHORTCUT=0 --kv-attendance-pool on`): `ATTENDANCE POOL
ENABLED`, 675 claims / 62976 ids / 238 resolves, no `KVPOOL_BAD`, same greedy text as the pool-off arm (`128 chars
sha=46abf3608b8f`).  The contributor's Windows arms (Windows 11 WDDM, gfx1201, `Qwen3.8-27B-Q4_K_M` and
`Qwen4-35B-A3B-Q4_K_M`, `--kv-window 4096`, zero CPU fallback) remain theirs; the fold also confirms the default
path is inert (the mixed pairs are not compiled by default).

**Where it landed.**  `fattn-rdna-policy.cu`'s host query / band predicate in block `0004` (the FA family that
owns the mixed dispatch); the `fattn.cu` scratch sizing in block `0016` (the rung that owns the current
`tile_type_op`/`alloc_size` shape); the `llama-kv-region.cpp` window/pool geometry and the `ggml.c` /
`kv-pool.cu` per-operand assert fix in block `0014` (the streamed-KV layer).  No new block; closure 11, block
syntax 76.  `release.json` re-derived to `v19-8e821c729-r527` (deterministic tip `415f9eaf8`, tree
`11718c9d8415fb70fe3b5f7be407e942ecc3f523`); optional `0100` re-cut on that tree (sha256
`668eddf8132c770f04f46d0ad877d8d98828d5b63feb329f28dad54fc9872eac`, tree
`dd42d89113418b0fa115fb10e028581934a1bbf7`).

### 261214.023 amendment: the host-staged full-duplex N-GPU large-tensor all-reduce (contributor PR #514, register @zhq445078388), blocks `0002` + `0003` + `0007` + `0012` + `0016`

**What it carries.**  Contributor PR #514 (`@zhq445078388`, register in `CONTRIBUTORS.md`; the PR's `wip/`
campaign archived at `archive/work/ar-host-fullduplex-large-r513/`) adds `ggml_cuda_ar_large_kernel` for
the internal pipeline's `>= copy_threshold`, `!p2p_large`, `!fused` path: one launch per up-to-16 MiB wire
chunk over the existing `host_large` staging ring as two 16 MiB planes, with ~2 MiB full-duplex pipeline
stages (lower half of the 256-thread block writes stage `s` D2H while the upper half reduces peers' stage
`s-1`), 8 blocks `<= 6 MiB` wire / 16 above, 128-bit `float4` at 2 ranks and canonical rank order at 3+
ranks (bit-identical across ranks).  It skips `dev_tmp` when it owns the large path (and on 3+ ranks where
the pairwise copy-engine path is unreachable) and skips the `bf16_tmp` pre-conversion (the kernel casts
inline); `GGML_CUDA_AR_LARGE_KERNEL=0` restores the fallback and `GGML_CUDA_AR_LARGE_BLOCKS` overrides the
block count (clamped to 64, the arrival-ring width).  On Linux's default `auto` chain the large tensors go
to the delivery's own copy-engine arm (`ggml_backend_cuda_comm_allreduce_ce`), so this kernel is reached on
Windows' default internal chain, `GGML_CUDA_ALLREDUCE=internal`, and the collective module with
`GGML_CUDA_AR_P2P_LARGE=0`; the init line and the `-lv 4` teardown census (`host-staged large-tensor kernel:
N call(s), M chunk(s) served`) name the path and prove it fired.

**What the fold verified and adjusted.**  The submission was cut at r513 and its init-log hunk context is
moved by r521's PR #503 lines, so it is rebased onto r524; the file change is `+511/-3` after the fixes.
Linux gfx1201/ROCm 10.2 (§`GGML_CUDA_ALLREDUCE=internal`): greedy text matches the pre-change build on 2
and 3 devices (`71 chars sha=1de99b7e6ee6`), also with `LARGE_KERNEL=0`, `LARGE_BLOCKS=1`/`64` and
`BF16_THRESHOLD=0`; prefill-logit points (Qwen3.5-9B-Q8_0, 8 chunks) read `0.000000 / 100.000 %` on 2
devices and `0.000040 / 100.000 %` on 3 devices (canonical rank-order association change; ranks are
bit-identical); `llama-bench pp512` on Qwen3.8-27B-Q4_K_M reads 1953 -> 2078 t/s (+5.1 %, 2 devices against
the copy-engine fallback) and 1797 -> 1937 t/s (+7.8 %, 3 devices against the chunked fallback).  Four
corrections were folded (`INVARIANTS.md` r525): (1) fence every thread before the block barrier, then
publish the arrival token (the original `__syncthreads(); __threadfence_system(); signal` let tid 0 publish
before the other threads' system fences); (2) use `ggml_cuda_get_physical_warp_size()` and
`ggml_cuda_shfl` for the upper-half broadcast instead of bare `__shfl` with the 32-lane `WARP_SIZE` (not
Wave64-safe); (3) add the teardown call/chunk census; (4) make the new `_WIN32` queueing branch honour
`GGML_CUDA_AR_WIN32_FLUSH=0` and count AR calls, not chunks.  Wording corrected: `+487/-3` (490 changed
lines), ~16 KiB (`POOL_SIZE * n * 64 * 64 B`) of pinned arrival ring rather than literally zero host RAM,
and `LARGE_KERNEL=0` keeps the unused `dev_tmp` skipped on 3+ ranks.  The contributor's Windows WDDM
`llama-bench`/KLD arms and 3/4-rank custom stress harness remain theirs.

**Where it landed.**  Block `0002` (pipeline state, init/free, large-branch dispatch), block `0003` (the
kernel body, at this rung's complete add-kernel anchor), block `0007` (the `dev_tmp` skip), block `0012`
(the geometry constants and init reads) and block `0016` (the `bf16_tmp` skip) — no new block, closure 11,
syntax 76, rung reconciliation 0 unexplained + 2 new envs.  `ENVIRONMENT.md` §6 (`GGML_CUDA_AR_LARGE_BLOCKS`)
and `DIAGNOSTIC.md` §6 (`GGML_CUDA_AR_LARGE_KERNEL`) carry the knobs; the optional `0100` artifact is re-cut
onto the new default tree.

### 261214.021 amendment: host-expert MoE mid-size prompt stall with MTP draft -- gate-consistent gather decision and one-graph-late gather sample (GitHub issue #523, @DanoPTT), block `0012`

**What it fixes.**  Two scheduler transport-selector defects in `ggml/src/ggml-backend.cpp` behind the issue's
4-11 s prompt batches (25-67 tokens at a 150k cached prefix, MTP draft on, `--host-experts pool`):
(1) `sched_input_gatherable`'s mode-1 branch consulted the exposure selector before the staging width gate that
`sched_pipe_split_set` enforces, so a split below the gate was told "stage" yet refused by the pipeline and fell
through both transports into the **serial whole-table host upload** (~46 GiB for a 30-token turn); it now returns
GATHER below the gate.  (2) the issue #368 gather-read sample was taken at the end of the graph that issued the
gather, before the async mirror event had fired, so `tr_gather_bpt` stayed 0 and every >=64-token prefill staged
whole tables (83/124/331-token appends: 2042/2077/2129 ms); the sample is now taken at the next graph's start
using the previous graph's widest token count, so the measured ratio chooses (9884-token prefill still stages at
1.21x, 6273 ms; 41/83/124/125/331-token appends gather at 502/705/754/786/1006 ms).  No new env var; the optional
`0100` artifact carries the same seam and was re-cut onto the new default tree.  `INVARIANTS.md` r524,
`WORKLOG.md` 261214.021, gate evidence on tree `a0a279f91dc049d29bfe9e29d13a8cebee98b955`.

### 261214.019 amendment: bounded banded ping-pong state streaming, the compact 2-D host splice and the Windows VMM `ROCm_Host` / foreign-pinned fixes (contributor PR #522, register @zhq445078388), blocks `0012` + `0014`

**What it carries.**  Contributor PR #522 (`@zhq445078388`, register in `CONTRIBUTORS.md`) lifts the
`LLAMA_STATE_ASYNC_MAX_MIB` hard refusal cliff: states above the cap now stream through the existing
per-device packed pinned stage in bounded bands, each device's band budget `<= max_bytes / (slots * devices)`,
splitting oversized individual slices along rows or 64-byte-aligned 1-D chunks; two slots ping-pong on the
existing 8 per-backend events, with a single-slot/per-band-sync fallback for eventless backends.  `LLAMA_STATE_BANDED`
(default on, `0` restores the pre-change refusal above the cap) is the kill-switch.  The per-row
`llama_state_copy_piece` vector (2.32 M structs / ~56 MiB on a 36K 27B slot) becomes a compact 2-D slice
descriptor (~832 structs), contiguous runs collapse to 1-D, and a scoped worker pool is reused across a flush's
bands/groups; the host-copy streaming rule is unchanged (x86 NT stores, `LLAMA_STATE_COPY_THREADS=0` plain
memcpy).  The `ggml-cuda.cu` half binds the target device before `cudaMallocHost` in
`ggml_backend_cuda_host_buffer_type_alloc_buffer` / `ggml_cuda_pin_chunk` (the per-device `ROCm_Host` context
now carries `&dev_ids[device]`), and under `_WIN32 && GGML_USE_HIP` bounces foreign-device pinned pointers on
owner-only VMM (`--kv-window`) regions through the device's own pin chunk in the host setters/getter, the
KV-region row helpers and the 2-D getter call site.

**What the fold verified and adjusted.**  Base `v19-8e821c729-r517` tree
`8447a0230d2f99b8237ead959406c9b6977eec86` -> the submission's claimed patched tree
`f68bbe932f951cebe61a43f5deb8d06e8dcee577` reproduced exactly (`+750/-269`, 4 files); it rebases onto r522
with only the block-`0016` flush-hook context at `rows_from_host` moved (the patch text otherwise carries).
Three adjustments were folded: (1) the band `dev_cap` floor was lowered from 1 MiB to 64 B so
`n_slots * sum_j(max_dev_need[j]) <= max_bytes` holds for every positive `LLAMA_STATE_ASYNC_MAX_MIB` (the
1 MiB floor could exceed a small cap on a multi-device split); (2) the cap is documented as bounding the
**staged bytes**, not the pinned allocation, because `state_stage_dev` still rounds each region up to its
16 MiB grow-only granule (their own stress row shows `MAX_MIB=16` pinned 32 MiB on 2 devices) -- the
submission's "strictly <= MAX_MIB pinned" wording was corrected; (3) the Win32 foreign-pinned bounce was made
unconditional in the rows_to_host/from_host fallback paths too (their patch only redirected the tight branch
and the staging branch, so a declined staging path or `GGML_CUDA_STAGE_PIN=0` still issued the WDDM aborting
DMA).  The contributor's Windows arms remain theirs; Linux was gated here: `gate-state-pipe.sh` (canonical,
`-sm layer`, 1 GPU, `KV_WINDOW=4096`, and the new `banded`/`banded0` arms) all PASS byte-identical to
`LLAMA_STATE_ASYNC=0`; a 27B Q4_K_M 2-device `-sm tensor` 20 350-token state (1 406.5 MiB) streams in
12 bands at `MAX_MIB=256` with save ~97 ms / restore ~97 ms against the synchronous arm's ~197 ms / ~220 ms
(the pre-r523 path), matching the unbounded `MAX_MIB=2048` arm (~95 / ~101 ms) at ~256 MiB pinned instead of
~1.4 GiB; a Qwen4-35B-A3B `KV_WINDOW=4096` 505 MiB state splits into 5 bands with 11 mirrored slices and
restores byte-identically; `test-backend-meta-plan` 26/26, `test-llama-context` 17 pass / 1 skip / 1 known
`rf` failure (same set as before; 2-device `-sm tensor`).

**Where it landed.**  `src/llama-context.cpp`/`.h`, `src/llama-state-pipe.cpp`, the pin/host-buffer pieces and
the Win32 setter/getter guard in block `0012`; the KV-region row helpers and 2-D getter call site in block
`0014`; block `0016` replayed with its r522 flush hooks carried forward.  No new block; closure stays at 11 and
syntax at 76.  `LLAMA_STATE_BANDED` is a `DIAGNOSTIC.md` §4 kill-switch and `ENVIRONMENT.md` §4's
`LLAMA_STATE_ASYNC_MAX_MIB` row carries the cap semantics.

### 261214.017 amendment: the remaining `_WIN32` blocking-site `comm_flush` hooks (contributor PR #504, register @zhq445078388), block `0016`

**What it carries.**  A single-file `#if defined(_WIN32) && defined(GGML_USE_HIP)` follow-up to r484's blocking-site flush engine in `ggml/src/ggml-cuda/ggml-cuda.cu` (`+63/-0`, 18 hunks, 100% inside the guard): 19 hook sites across 14 functions -- `buffer_init_tensor`'s padded memset, `async_input_arm_locked`'s ring allocation, `buffer_cpy_tensor`'s and `buffer_cpy_tensor_n`'s synchronizations, the KV stage `seg_grow` / `mirror_fill` / `ring_resize` / `mirror_refresh`, `kv_region_init_tensor`, `kv_region_dev_stage`, the three `rows_from_host` synchronizations, `ggml_cuda_host_malloc`, `set_tensor_2d_async`'s splice-ring growth and event wait, and the pre-capture entry immediately before `ggml_cuda_lock_counter.fetch_add(1)` (where the wrapper's capture guard is still false, so it drains before `kv_stage_capture_begin` and `graphInstantiate`).  `GGML_CUDA_WIN32_SITE_FLUSH` stays default on and `GGML_CUDA_AR_WIN32_FLUSH` stays default on as the additive backstop.

**What the fold verified.**  Base `v19-8e821c729-r512` tree `bc285e2d67233afcdd3dad5cf93fc2f88c1775d2` -> `6d34eed7d9156c13ccd46b9496d7d2b44fd4dacf` exactly; `+63/-0`, LF-only, sha256 `902963e6276201f0add404da5aed4ec51d7e9097910a58817c9dfd6e487b68d1`; applies cleanly at the r521 block-`0016` rung (`ggml-cuda.cu` is byte-identical from block `0016` through `0300`).  Linux neutrality is the preprocessor instrument: both full-TU passes are byte-identical with the source path and diagnostic line numbers pinned (host `27713c8ee26b9b9f9131b299fd4fafe2781448b7b0700f92b8173472471322cf` / device `c578b5a53ea4854d4a250272663d600e8213fc556e2503019c6ab062e137d374`; 6 591 028 / 6 591 924 bytes).  The Windows branch parses (`clang -D_WIN32 -U__linux__ -fms-extensions -fdeclspec -fsyntax-only`): the same 2 pre-existing errors and 695 warnings before and after, no diagnostic at any added line.  The submission's `3-arch compile` claim does not exercise the branch on Linux; here gfx1201's whole-set build is clean and gfx1100/gfx1151 single-TU `ggml-cuda.cu` cross-compiles are `rc=0` with the same 5 pre-existing warning locations.  Two submission wording corrections: `18 hooks` is 19 sites (18 hunks), and the r484 site list is not proved exhaustive (staged `rows_from_host`'s `ggml_cuda_pin_chunk` can allocate before a flush, and teardown/diagnostic helpers are unhooked), so both switches stay default on.  The contributor's Windows arms remain theirs (Qwen4-35B-A3B Q4_K_M + MTP Q8_0, 2x R9700: census 19269 -> 19622, `+9 alloc/+344 sync`, `SITE=1,HEUR=0` graphs reused 100, pp 2150.4 / tg 127.9 t/s, clean greedy `060f9186146dd16d` == r512).  Folded into block `0016`, the r484 rung; optional `0100` re-cut on the new default tree (own diff unchanged, sha256 `cf5b89e0...`, tree `cd53a423...`).

### 261214.015 amendment: the Windows WDDM all-reduce heuristic's 16-slot LRU and pool-relative byte threshold (contributor PR #503, register @zhq445078388), block `0002`

**What it carries.**  Two follow-ups to r479's `#ifdef _WIN32` single-chunk AR flush heuristic in
`ggml/src/ggml-cuda/allreduce-hip.cu` (`+49/-23`, one file, 100% inside `_WIN32`): the 16-slot small-shape warmup
table gains `last_use` and evicts the least-recently-used slot when full (counted in the `-lv 4` teardown census as
`LRU eviction(s)`), instead of leaving unseen shapes on flush-every-call; and the hardcoded `65536` element threshold
becomes `call_bytes <= buf_bytes/4` (`256 KiB` at the default `GGML_CUDA_AR_MAX_BYTES = 1 MiB`, the identical cutoff
on F32 activations and scaling across F16/BF16 and staging sizes).  The init log now names the KiB threshold and
the 16-slot LRU; nothing changes on Linux (all lines compile out).

**What the fold verified.**  The submission named r512 (canonical tree `bc285e2d6`, resulting tree `1d6a6c9ad`);
`allreduce-hip.cu` is byte-identical from r512 through r520, so the patch applies zero-offset at the r520 tree.
Every checkable claim reproduced: base tree `bc285e2d6`, resulting tree `1d6a6c9ad`, `+49/-23`, LF-only, sha256
`93b1cf77...`, and the whole change inside `_WIN32`.  Linux neutrality is the preprocessor instrument (both passes
byte-equal with file/line pinned: host `bfd25552...`, device `343ef997...`), and the Windows branch parses cleanly
(`clang -D_WIN32 -U__linux__ -fsyntax-only`, 0 diagnostics from this file).  The contributor's 3-arch compile claim
does not exercise the `_WIN32` branch on Linux; the Windows-target parse and preprocessor proof are the delivery's
evidence.  Their Windows arms (Qwen4-35B-A3B Q4_K_M + MTP Q8_0, 2x R9700: flush counts `497/8481` main + `421/719`
draft identical to r512, 0 LRU evictions, clean greedy `060f9186146dd16d`) remain theirs.  Folded into block `0002`
(the rung owning the r466/r479 code); optional `0100` re-cut on the new default tree (own diff unchanged, sha256
`4e61a7ba...`, tree `65f72b48...`).

### 261214.013 amendment: the host-pool ceiling log attribution (contributor PR #502, register @zhq445078388), block `0008`

**What it carries.**  When the Windows `MOE_HOST_POOL_WIN32_SHM_PCT` ceiling (or the 30 %-of-`MemAvailable` WDDM
fallback used when the D3DKMT query is unavailable) is tighter than `MOE_HOST_POOL_RAM_PCT`, the three host-pool
scaling log lines in `ggml/src/ggml-cuda/moe-expert-cache.cu` still attributed the proportional scale to
`MOE_HOST_POOL_RAM_PCT %d %% of MemAvailable`.  The fold adds `g_pool_ram_cap_src` (`0` = RAM_PCT, `1` =
WIN32_SHM_PCT, `2` = WDDM 30 % fallback) and `g_pool_ram_cap_win32_pct`, records them where `pool_ram_cap_locked()`
overwrites `g_pool_ram_cap`, adds `pool_ram_cap_desc()`, and uses it in `pool_clamp_slots_to_ram()` and both
`pool_report_layout_once_locked()` budget strings; `scaled[96]` -> `[144]` and `budget[256]` -> `[320]` so the
longer Windows strings cannot truncate.  On non-Windows / non-HIP builds the source stays `0`, so the three strings
are the previous text byte for byte.

**What the fold verified.**  The submission re-cut onto r512 applies with exact context at the r519 block-`0008`
rung and was folded there (the rung that owns `pool_ram_cap_locked()`, `pool_clamp_slots_to_ram()` and
`pool_report_layout_once_locked()`); no code correction was needed.  On Linux the r519 and r520 builds read the
same three scaling lines with timestamp and numeric values normalised.  The contributor's Windows arms (live
`MOE_HOST_POOL_WIN32_SHM_PCT=30` and `MOE_HOST_POOL_RAM_PCT=15` logs on Qwen4-35B-A3B Q4_K_M `-ncmoe 48`, R9700
gfx1201, and the 3-arch compile) remain theirs (`INVARIANTS.md` r520).  The optional `0100` artifact was re-cut onto
the new default tree (own diff unchanged, `git am` strict, sha256 `e2398385...`, tree `5782bcf3...`).

### 261214.011 amendment: the Windows/hybrid-CPU gather-split cap, idle-worker poll spin and CPU->GPU handoff pause (contributor PR #518, register @zhq445078388), block `0012`

**What it carries.**  Three `_WIN32`-only mechanisms for Windows/hybrid-CPU hosts, all in block `0012` (which already owns the `ggml_backend_cpu_graph_n_threads()` byte threshold and the scheduler's `compute_splits` seam, keeping the proc export and its caller in one rung): (1) `ggml_backend_cpu_graph_n_threads()` caps pure-gather CPU splits (all nodes `GGML_OP_GET_ROWS` or empty, total `> 16 MiB`) at `min(4, max(1, hardware_concurrency()/2))` threads, independently of `GGML_CPU_MOE_OFFLOAD_THREADS`; `GGML_CPU_GATHER_THREADS` overrides it (`0` = uncapped) and a one-shot `GGML_LOG_INFO` names the bytes and the cap when it engages; (2) a secondary worker polls only if it participated in the previous graph (`was_active`), and `ggml_graph_compute()` bypasses waking N-1 paused workers for a `n_threads == 1 && pause` graph while still applying `threadpool->prio` and `workers[0].cpumask` (preserving `--prio`, `--cpu-mask`, `--cpu-strict`); (3) `ggml_backend_sched_compute_splits()` pauses the CPU threadpool immediately at a CPU -> non-CPU split handoff, after both the direct and `callback_eval` branches, via the `ggml_backend_cpu_pause_threadpool` proc address added under `_WIN32`; `GGML_SCHED_PAUSE_CPU_SPLIT=0` restores the old behaviour and the cached `GGML_ENV_STR` is used in `ggml-backend.cpp`.

**What the fold verified.**  The submission re-cut onto r515 applies zero-offset at r518 and was folded into block `0012` with no code correction needed.  All three TUs' preprocessed token streams are **byte-identical** on Linux with `__LINE__`/`__FILE__` pinned (full includes), and the `_WIN32` branch parses with 0 errors / 0 new warnings under a Windows-target `clang -fsyntax-only` check.  The contributor's Windows arms are theirs (`Mean KLD -0.000000 / 100.000 %` vs unmodified r515, non-vacuous 80 MiB / 32 MiB census lines, decoupled `GGML_CPU_MOE_OFFLOAD_THREADS=0`, prio/affinity parity, and the warm speed tables); the Linux record is neutrality.  The optional `0100` artifact was re-cut onto the new default tree (`git am` strict, sha256 `e03cc15b...`, tree `a75ea949...`).  `ENVIRONMENT.md` §5 / `DIAGNOSTIC.md` §5 carry the two new variables.

### 261214.009 amendment: the VMM-region peer-copy guard (contributor PR #505, register @zhq445078388), block `0016`

**What it carries.**  `ggml_cuda_vmm_region_peer_copy_ok()` (declared in `ggml-cuda-vmm-region.h`, defined in
`ggml-cuda-vmm-region.cu`) tracks live `ggml_cuda_vmm_region` reservations and the intersection of each region's
per-mapping `cuMemSetAccess` physical-device grants (owner bit only on Windows WDDM/HIP; best-effort peer grants on
Linux), with a single-atomic count fast path when no region exists.  It answers false when either copy range overlaps
a live region whose grant intersection does not cover both physical endpoints: out-of-mask or owner-only endpoints
stage through pinned host memory (`ggml_cuda_peer_copy_staged`), and a one-shot `-lv 4` line names each staged
`(src, dst)` pair (`DIAGNOSTIC.md` §1.3).  `ggml_cuda_slab_peer_copy_ok()` calls it after releasing the slab mutex,
so all four `cudaMemcpyPeerAsync` sites in `ggml-cuda.cu` are covered with no edit to `ggml-cuda.cu`.
`ggml_cuda_vmm_region_selftest()` exercises the live same-device allow, a platform-independent ungranted-ordinal
(`31`, outside `GGML_CUDA_MAX_DEVICES`) refusal, and that a freed region unregisters cleanly.

**What the fold corrected.**  Two defects found in the submission: (1) `ggml_cuda_vmm_region_create()` published
the region in `g_vmm_regions` before storing `g_vmm_region_count`, so a concurrent lock-free fast-path reader could
see the count at zero while the region was live; the fold stores the count before the push (both under the mutex).
(2) the submission's selftest negative checks were inside `#if defined(_WIN32) && defined(GGML_USE_HIP)`, leaving
the only distinguishing check vacuous on Linux; the fold adds the ungranted-ordinal checks and the freed-region
unregister check on every platform.  Everything was placed in block `0016` (the r511 peer-copy contract's rung), so
the rungs keep one matching prototype/caller contract and closure stays at 11.

**Measured on this box (gfx1201, ROCm 10.2).**  `ggml_cuda_vmm_region_selftest` PASS with the new checks firing
(`granted 0x1, needed 0x80000001` on 1 device; `granted 0x3` on 2 devices); coherence `111 chars sha=7e6229b260f6`
identical to r517; prefill-logit gate **mean KLD 0.000000 / same-top-p 100.000 %**; `gate-kv-residency.sh
--window-only` PASS (`wref == wres == wspill = be904e86f248`, 16 flips, 64 MiB host-backed; the quarantine-hold
control is inert on gfx1201 + ROCm 10.2 -- confirmed on the r419 build too, so the run passes with
`SELFTEST_HOLD_VACUOUS_ARCHS="gfx1151 gfx1201"`); `gate-kv-window-split.sh` PASS on every arm (`win3 == ref3
057ea27b1009`, `win2 == ref2 7a7430617465`, uneven + MTP + 1M-context arms pass); `gate-host-pool.sh` 57/57; the
whole-set `all` build and `check-shlib-symbols` 16/16; `gate-optional-build.sh` PASS on optional tree
`2e3b4fb60c30076a5f61309572765d750e444989`; gfx1100/gfx1151 cross-compiles of the changed TUs clean.  The
contributor's Windows arms are theirs (3-arch compile, selftest, deep `--kv-window` text/KLD).

### 261214.007 amendment: the RDNA4 exact per-32 Q8_1 x Q8_0 INT8-WMMA dense prefill becomes the DEFAULT (contributor PR #501, register @zhq445078388), block `0006`

**What it carries.**  `ggml/src/ggml-cuda/mmb.cu` (+653 lines) gains a default-on RDNA4 dense prefill path for
`Q8_0` weights and a fused dense `gate+up+SwiGLU` tile: a 128-W / 128-X (GEMM) and 64-Wg / 64-Wu / 128-X
(fused GLU) wave-uniform splitter reading the native 68-byte `block_q8_0` pairs directly into bank-conflict-free
`LD = 72` LDS (zero rotation, zero weight-staging buffer), `J_MAJOR` `wmma(A, B)` scale reuse, per-graph cached
exact MMQ D4 per-32 activation quantization, and `v_wmma_i32_16x16x16_iu8` with the exact per-32 integer
products and `fmaf((float) iacc * dA, dB, acc)` accumulation.  It is **EXACT arithmetic** (the only difference
from stock MMQ is the FP32 split-K reduction order), so it is the **default** on RDNA4:
`GGML_CUDA_MMB_Q80_I8=0` restores stock MMQ, `GGML_CUDA_MMB_Q80_I8_GLU=0` stops only the fused lane, and
`GGML_CUDA_MMB_Q80_I8_MIN_T` (default 128) is the admission width.  Subordinate to `GGML_CUDA_MMB=0` and to
the opt-in `GGML_CUDA_MMB_I8=1` / `GGML_CUDA_MMB_FP8=1` arms; `Q8_0` dense weights only, `K >= 64 && K % 64 ==
0`, `M >= 128`, contiguous non-compute weight buffer, RDNA4 (`gfx1200`/`gfx1201`) only.

**Measured on this box (gfx1201, 3x R9700, ROCm 10.2, `ROCBLAS_USE_HIPBLASLT=0`).**  Canonical prefill-logit gate
on `Qwen3.8-27B Q8_0`: **mean KLD 0.000000 / same-top-p 100.000 %** against the recorded 27B base; one greedy
hash spans default / `Q80_I8=0` / `Q80_I8_GLU=0` / `MMB=0` (`153 chars sha=d03d0bc727a8`, 5,298-token prose
prompt) and the coherence gate reads `111 chars sha=7e6229b260f6` (identical to r516).  `test-backend-ops`
`MUL_MAT -p type_a=q8_0` **127/127**, the census reaches 3 launches on the three new cases (including
`m=193,n=257,k=320` partial tiles); the folded add is three `MUL_MAT` Q8_0 cases in
`tests/test-backend-ops.cpp` (**the submission carried none**, and its fp8/i8 predecessors' default cases
could not reach the new path).  `llama-bench` pp2048/pp4096: **+7.9 %/+7.7 %** 1 device, **+9.5 %/+9.0 %**
2 devices `-sm tensor`, **+8.1 %/+7.5 %** 3 devices; pp128/pp256 **+28 %/+13 %** 1 device; decode flat.  Census
`MMB_Q80_CENSUS` is non-vacuous and subordinate to the two opt-in arms; gfx1100/gfx1151 single-TU
cross-compiles clean, 0 warnings, and runtime inert (default text == kill switch, no q80 census).  The fold
adds the tests, docs (§10.5/§10.6), credit row, benchmark record and archived campaign; **no code correction
was needed to the submitted patch**.

### 261214.005 amendment: the routed-expert IQ / Q2_0 exact INT8-WMMA path becomes the default (contributor PR #499, register @zhq445078388), block `0006`

**What it carries.**  `mmq-moe-kq-f16.cu` (+1339 / −73, block `0006` only, the file blob unchanged since r511) gains an
**exact-integer** routed-expert path for `IQ2_S` / `IQ3_XXS` / `IQ3_S` / `IQ4_XS` / `IQ4_NL` / `Q2_0` on RDNA4:
`v_wmma_i32_16x16x16_iu8` with the exact MMQ Q8_1 activation quantization (one quantizer per unique token for gate/up,
a flat one for down), exact integer grid/table codes decoded in registers, the MMQ accumulation order
`acc += ((float) iacc * ws) * yda`, fused gate+up+SwiGLU and J=32/J=64 tiles.  Unlike the r505 opt-in it does NOT round
the weight and activation to f16: it is the same arithmetic as stock MMQ, so it replaces the r505 opt-in as the
**default** path.  `GGML_CUDA_MOE_KQ_I8_IQ=0` restores stock MMQ; `GGML_CUDA_MOE_KQ_F16_IQ=1` still takes precedence
and selects the r505 FP16 IQ arm; `GGML_CUDA_MOE_KQ_F16=0` was the master kill switch (since r555 the switches are decoupled — see 261218.006).  The existing
`f16` / `f16_declined` / `f16_glu` census counters cover this path too (no `common.cuh` change).

**Measured on this box (gfx1201, 3x R9700, ROCm 10.2, `ROCBLAS_USE_HIPBLASLT=0`).**  `Qwen3.8-Flash-Next GSQ-RCO-IQ3_S`
against `GGML_CUDA_MOE_KQ_I8_IQ=0`: prefill-logit **mean KLD 0.000000 / same-top-p 100.000 %** at J=32 (ctx 512,
4 chunks) and **-0.000000 / 100.000 %** at J=64 (ctx 2048, 2 chunks), max KLD `0.000049`; one greedy hash across
default / `I8_IQ=0` / `F16_J64=0` / `F16_GLU=0` / `F16=0` (`169 chars sha=f92f706b58d8`, 5,246-token prose prompt,
`-n 32`, `-ub 2048`); census `f16=94 f16_glu=47` over 3 devices default vs `f16=0 f16_declined=94` with `I8_IQ=0`;
`test-backend-ops -o MUL_MAT_ID -p 'type_a=(iq|q2_0)'` **255/255**; `llama-bench` pp4096 **2011.18 vs 1614.32 t/s
(+24.6 %) at `-ub 512`** and **2521.90 vs 2298.89 t/s (+9.7 %) at `-ub 2048`**, tg64 flat (54.49 vs 54.72); gfx1100
and gfx1151 single-TU cross-compiles clean, 0 warnings.  The contributor's per-layer `max_abs=0` probe was not
independently re-run (no probe shipped); the delivery's gate reads match their numbers (including max KLD `0.000049`
against `0.000048`) and the same one-greedy-hash contract.  No correction was needed to the submitted patch; the fold
adds the docs, the credit row, the benchmark record and the archived campaign.

### 261214.001 amendment: the Q6_K hc-up fused mixer, and the RDNA3_0 dense Q6_K short-K mmvq block (contributor PR #516, register @briansp2020), blocks `0003` + `0010` + `0012`

**What it is.**  Qwen4-35B-A3B `UD-IQ4_XS` stores `hc_attn_up` / `hc_ffn_up` as Q6_K (256 x 8192) beside a Q8_0
`hc_*_down_inject`, so the fused hc mixer -- Q8_0/BF16 up only -- fell back to the unfused chain for every mixer.
Two independent halves, and only one changes any number:

* **`0003` -- bit-identical.**  On RDNA3_0 a dense Q6_K weight with `K <= 512` takes the already-instantiated 1-warp
  `small_m` mmvq block.  At that K a Q6_K row is at most two super-blocks, so the 8-warp ksplit block leaves warps
  1..7 idle (K = 256: lanes 0..15; K = 512: lanes 0..31) and they only added `+0.0f`; the 1-warp block computes every
  row with the same lanes, items and reduction.  W = 1..8 probe maxdiff **0** and identical same-seed greedy text on
  Qwen4 UD-IQ4_XS and Qwen3.6 UD-IQ3_S (gfx1100); the 256 x 8192 launch drops 20.7 -> 3.9 us on gfx1100, tg128
  102.9 -> 112.8 (+9.6 %).  `GGML_CUDA_MMVQ_RDNA3_Q6K_SHORT_K=0` restores the 8-warp block.
* **`0010` + `0012` -- a NUMERIC ARM.**  `hc_mix_up_collapse_q8_rows8` gains a `Q6K` template arm (`vec_dot_q6_K_q8_1_vdr2`
  for items 4g + p, the 1-warp mmvq butterfly); `build_hc_mix` admits the pair at low rank 256 when both hc weights
  are in a non-host buffer and the up tensor is contiguous (`LLAMA_HC_MIX_Q6K=0` keeps the chain).  The shared op
  constructor, `supports_op`, the CUDA op, the CPU reference and the combine+mix matcher all carry the same rank-256
  shape predicate -- the CPU Q6_K-up branch is the delivery's addition (without it a CPU fallback aborts), and
  `test-backend-ops` gains `HC_MIX` / `HC_COMBINE_MIX` Q6_K-up cases at nt = 1..8 (62/62 and 23/23, with and without
  `GGML_CUDA_HC_MIX_PIPE=0`).  Measured on UD-IQ4_XS at ub = 8 against stock r513: mean KLD **0.022543 / 93.817 %**
  (gfx1201), **0.023572 / 93.836 %** (gfx1100), **0.023945 / 93.824 %** (gfx1151), PPL 7.1738 -> 7.2054 / 7.2054 ->
  7.1888 / 7.1932 -> 7.1863; 0001-only reads **-0.000000 / 100.000 %** on all three.  Width probe maxdiff 0 on
  gfx1201/gfx1100/gfx1151 (the r514 gfx1151 run used the D112 `GGML_CUDA_MMQ_FEW_WMMA=0` pin, `DIAGNOSTIC.md` §34;
  r531 deleted the exception and the arm, so the stock build is pure unpinned -- §34.2).  Prefill at ub > 8 stays the exact chain and the canonical dense-27B prefill point is
  unchanged.  `tg128`: gfx1100 102.9 -> 146.3 (+42 %), gfx1201 94.2 -> 119.1 (+27 %), gfx1151 55.3 -> 61.0 (+10 %).
  The ub <= 8 Q6_K-hc point is **re-baselined**, not gate-passing: `DIAGNOSTIC.md` §59, `GREEDY-PURITY.md` §123,
  `INVARIANTS.md` r514.  `scripts/gate-hc-fusions.sh` learns the Q6_K-up class too: the census arm requires a
  `w_up=q6_K` line and the non-vacuity control uses `LLAMA_HC_MIX_Q6K=0` as its stand-down (the Q6_K arm has no
  other switch); on a model with a Q8_0 `output_hc_up` head that head's line may remain, which is expected.

### 261213.024 amendment: optional block `0101` (the mixed K/V cache dispatch) is folded into the FA family layer -- the CODE becomes default, the PAIR LIST does not (PR #312, @mjohanning99), blocks `0004` + `0012` + `0014`

**What was decided and what it cost.**  The maintainer's call of 2026-12-13: promote `0101`'s *code* and leave
`GGML_CUDA_FA_QUANTS` exactly as it is.  Measured before the fold (cold `ggml-hip`, `-j 16`, `-DGGML_CCACHE=OFF`,
gfx1201, 16 cores / 32 threads), because the *code* and the *pairs* cost completely different things:

| configuration | device TUs | wall |
|---|---:|---:|
| default (7 diagonal pairs) | 319 | 392.1 s |
| `0101` applied, pair list unchanged | **319** | same set |
| + `q8_0-q4_0` | 343 | 444.3 s (+13.3 %) |
| + `q8_0-q4_0` + `q8_0-q5_1` | 367 | 503.0 s (+28.3 %) |

The pair instances exist only when a build LISTS them (`0101` never touched the quant list), so folding the
dispatch is **free** in build time and promoting the pairs is not: +24 TUs each on the default set, and the image
builds eleven arch libraries.  The maintainer's stated direction is that `--kv-window` is how the delivery
compacts a KV cache, not more pairs, so the pairs stay opt-in: a builder who wants them names them
(`-DGGML_CUDA_FA_QUANTS=...;q8_0-q4_0;q8_0-q5_1`), and `scripts/gate-mixed-kv.sh --build` makes exactly that build.

**Where the code went (and why three blocks).**  `0101` was cut against the tip, so its hunks were folded where
their context lives rather than all into `0004`: the **FA dispatch** (`fattn-rdna-policy.{cu,cuh}`, `fattn-tile.cu`,
`fattn.cu`, the two `fattn-tile-instance-q8_0-{q4_0,q5_1}.cu` pair TUs and the `test-backend-ops` case) into
**`0004`**; the **context gate** (`src/llama-context.cpp`'s mixed-pair exception) and the probe's `KVV` env into
**`0012`**; the **generator** (`generate_cu_files.py`, which only has its typed-instance structure after `0014`'s
refactor) into **`0014`**.  The re-cut was `git commit --fixup` + `rebase --autosquash`, and its check is the tree:
the folded tip is **`ba30d475`**, byte-identical to "r511 default + `0101`", so no line was lost or duplicated.

**What it means for a build.**  The dispatch is compiled, the pair instances are not, so the context gate refuses
every mixed pair in a release build -- i.e. the *behaviour* is unchanged for a consumer and the artifact stops
being re-cut every release (it is deleted; `0100` is the only optional artifact now, `n_optional` 2 -> 1).  The
switch `GGML_CUDA_FA_KV_MIXED` and the refusal semantics are catalogued in `DIAGNOSTIC.md` §8 / `ENVIRONMENT.md`.

**Gates.**  `scripts/gate-mixed-kv.sh --build` (its own variant arm, unchanged in what it asserts; the header now
says why a release build cannot run it), `scripts/gate-prefill-logits.sh` on the default path (the fold must be
inert: the pairs are not compiled), `scripts/check-offline-tests.sh` (the tree's own `test-kv-cache` still asserts
the refusal outside the one native form), `gate-block-closure` and the rung reconciliation (this is a re-cut).

### 261213.016 amendment: the delivery's NARROW `common.cuh` additions move into cone-sized headers (`S2` of `archive/work/fa-tu-decoupling/`, r509), blocks `0000` + `0001` + `0003` + `0006` + `0007` + `0011`

**What moved, and why only this much.**  `ggml-cuda/common.cuh` is upstream's catch-all: **318 objects** include
it, so an edit to any delivery addition in it rebuilt the whole backend.  S2 moves the additions whose caller
cone is narrow into two delivery-created headers:

| header | contents | an edit rebuilds |
|---|---|---:|
| `ggml-cuda/common-rdna-host.cuh` | 11 host helpers, 242 lines of bodies with their prose | **14 objects** |
| `ggml-cuda/common-rdna-dev.cuh` | 3 device helpers (`ggml_cuda_nt_load`, the BF16 permutation pair) | **10 objects** |
| `ggml-cuda/common.cuh` | everything else -- struct fields, the wide helpers, and the three that `common.cuh` itself calls | 318 (unchanged) |

The set is an explicit, measured list, not a heuristic: `archive/work/fa-tu-decoupling/MEASUREMENTS.md` §M8 inverts the
build's dependency data to get each candidate's object fan-out, and **three of the delivery's additions stay
put on purpose** -- `ggml_cuda_is_copy_stream_index`, `ggml_cuda_slab_stats_on` and `ggml_cuda_xor_lane` are
called *from* `common.cuh`, so moving one would force `common.cuh` to include the new header and restore the
318-object cone.  Four more (`fattn_stage_max_bytes`, `grid_stall_pad`, `mad`, `shfl_xor`) have a cone that is
most of the backend already.

**The contract this creates, and the rule that keeps it.**  `common.cuh` must **never** include either new
header, and nothing in them may be called from `common.cuh`.  A future amendment that wants to add a narrow
helper should add it to `common-rdna-host.cuh`, not to `common.cuh`; a helper that `common.cuh` needs belongs in
`common.cuh`.  `INVARIANTS.md` r509 states it.

**Per block** (a block is a LAYER, so each keeps its own lines):

* **`0000`** creates both headers (with their preambles) and moves the two functions it adds -- its
  `ggml_cuda_work_alloc_debug` is only a signature at this rung (block `0001` completes it), so the extractor
  leaves it in `common.cuh` here and moves it at `0001`, which is what keeps the rung's parse residue unchanged;
  `0000` also carries the include line for the six files it first touches (`ggml-cuda.cu`, `mmq.cu`,
  `mmvq.cu`, `norm.cu`, `moe-expert-cache.cu`, `unary.cu`, `gated_delta_net.cu`, `ggml-cuda-slab.cu`,
  `ggml-cuda-try-fuse.cu`, `mmb.cu`, `fattn-tile.cuh`, `fattn-tile-gqa6-fold.cuh`).
* **`0001`** moves the 9 functions it adds and carries the include lines for `gdn-conv.cu`, `hc-mix.cu`,
  `hyperconn.cu`.
* **`0003`** moves `ggml_cuda_bf16_producer_mode` (host) and the permutation pair (device).
* **`0011`** moves `ggml_cuda_mm_scale_foldable`.
* **`0006`** / **`0007`** carry one include line each (`dsv4-hc.cu`, `ssm-scan.cu`).

**Measured after:** a one-line edit in a moved function rebuilds **14 objects in 1 m 32 s** (the remaining 14
include the backend's largest TUs) against 318 objects for the whole backend before; the revert is 0.5 s.  The
tree is behaviour-neutral: same-seed greedy text identical (`sha=ad1333a99867`), `check-shlib-symbols.sh` green,
and `git diff` against r508 is 17 include lines + 219 moved lines and nothing else.  Gates: `validate-set.sh`
OK, gate 38 OK (5 more decision rows, each naming the verification), block syntax at the ratchet, gate 47 PASS
on the cumulative optional tree.

### 261213.014 amendment: the FA runtime policy moves into its own translation unit (`S1` of `archive/work/fa-tu-decoupling/`, r508), blocks `0000` + `0001` + `0004` + `0012` + `0016`

**What moved.**  `ggml/src/ggml-cuda/fattn-rdna.cuh` was 100 % delivery-created and held two different things: the
**kernel shape** a flash-attention instantiation reads at compile time, and the **runtime policy** the launcher
asks (`ggml_cuda_fattn_tile_type[_op]`, `…_kv_native_type`, `…_kv_pair_native_host`, `…_band_wmma_*`, and every
`getenv` cache behind them).  Every FA instance TU includes that header, so editing one band threshold recompiled
all 171 of them: measured on the r507 tree, a **one-integer** change to
`GGML_HIP_FA_BAND_H256_MIN_WORK` cost **178 objects / 4 m 54 s wall / 111 m 34 s CPU** (`-j 24`, ccache ON -- a
`touch` with unchanged content is 1.6 s, so ccache covers a touch but cannot cover an edit).

The header is now split three ways, and the split is what removes the coupling:

| file | content |
|---|---|
| `fattn-rdna.cuh` | the **kernel-shape half** only: `GGML_CUDA_FA_Q8_CHUNK`, `enum fattn_kv_native_type`, `FATTN_KV_NATIVE_PER_OPERAND` and the `constexpr` `ggml_cuda_fattn_native_type_from_kernel<>` (the kernels read them in `if constexpr`) -- 685 -> 69 lines |
| `fattn-rdna-policy.cuh` | **declarations** of the 10 predicates the launcher, the dispatcher and the mixed-K/V dispatch call |
| `fattn-rdna-policy.cu` | the **bodies**, moved verbatim (578 of the 583 removed lines reappear byte-identical; the other 5 are two comments the move made wrong) |

Measured after: a policy **body** edit rebuilds **1 object in 1.3 s**; a policy **API** edit (the declarations
header) or a kernel-shape edit still costs the set, which is `S3`/`S4`'s business and is still the maintainer's
decision.  Cold build unchanged (111 m 37 s against 111 m 34 s of CPU -- the bodies were a negligible part of a
120 s tile TU).  **No upstream file is touched** and `patches/FILE-SET-RETIREMENTS.tsv` needs no row: every file
here is delivery-owned or new.

**Per block** (a block is a LAYER, so each keeps its own lines; no feature, `#define`, env var or option moved
between blocks):

* **`0000`** creates the three files: the header comment and includes of `fattn-rdna.cuh` plus its
  `#include "fattn-rdna-policy.cuh"`, the policy declarations header, and the policy TU's preamble with the first
  five lines of `ggml_cuda_fattn_type_pair_compiled`.
* **`0001`** adds its two `type_pair_compiled` arms and the `ggml_cuda_fattn_kv_pair_native_host` partial -- into
  `fattn-rdna-policy.cu`.
* **`0004`** carries the bulk (the staging policy, the per-type predicates, the tile pair selection and the whole
  band gate): the kernel-shape constants stay in `fattn-rdna.cuh`, the bodies and their prose go to
  `fattn-rdna-policy.cu`, and the declarations to `fattn-rdna-policy.cuh`.
* **`0012`** adds the `nb[0]` layout checks and `ggml_cuda_fattn_kv_layout_ok` (policy TU) plus one
  `FATTN_KV_NATIVE_NONE` enum line (kernel half).
* **`0016`** retires `q4_1`/`q5_0` across both halves: the enum and its retirement comment stay in
  `fattn-rdna.cuh`, the predicate arms and the `kv_native_type`/`native_ggml_type` arms move to the policy TU.

**Evidence (a code move, not a code change).**  Same-seed greedy text identical (`sha=ad1333a99867`, Qwen3.8-27B
Q4_K_XL, `-ctk q8_0 -ctv q8_0`); the `GGML_CUDA_FA_STAGE_PROBE` dispatch census byte-identical before/after on the
default arm (80 `TILE` + 32 `MMA_F16`, `natK=1 natV=1`) and the band-forced arm (`GGML_HIP_FA_BAND_WMMA_H256=1`);
`test-backend-ops -o FLASH_ATTN_EXT` **7763/7763**; `scripts/check-shlib-symbols.sh` green on all 16 libraries.
The re-cut was produced by `archive/work/fa-tu-decoupling/tools/{split-policy,recut-s1}.py`, whose `--self-test` proves the
transformation byte-for-byte against the measured prototype, and whose tip is byte-equal to it.

**The optional `0101` (mixed K/V) was re-cut in the same change** -- its four policy hunks moved into the policy TU
and `ggml_cuda_fattn_tile_kv_mixed_ok` became one **exported** definition (it was `static inline`, and
`fattn-tile.cu` + `fattn.cu` call it from their own TUs; without that the artifact did not link).  That artifact is
block `0004`'s code since r513 (see the amendment below), so the linkage change is the delivery's own now.

### 261213.011 amendment: upstream's two MoE-cache options are TRANSLATED onto the delivery's arena (issue #494, r507), blocks `0000` + `0012` + `0017`

Issue #494 (reporter @geekyjackson, gfx1100) reported that `--moe-cache-mib` together with `--moe-cache-cpu-share > 0` aborts: `ggml-backend.cpp`'s
used-expert readback asserted `id >= 0 && id < n_expert` on a routing id of `-1`.  The maintainer's decision
(2026-12-13, `PLAN.md` P0 in the campaign record) is that **this delivery's expert cache is the only supported engine**,
so upstream's `llama_moe_cache` becomes **dormant from a delivery command line** (it stays compiled and reachable from
the C API and `tests/test-llama-archs.cpp`, which is what makes it dormant rather than dead code), and its two options
are translated rather than refused:

* `--moe-cache-mib N` sizes **this** arena as a **total**, divided across the devices that hold host-resident expert
  bytes in proportion to those bytes (layer counts under `-sm layer`, row fractions under `-sm tensor`); `0` disables
  the cache, as upstream's does.  It is the same knob as `MOE_EXPERT_CACHE_MIB_TOTAL`, and an explicit
  `MOE_EXPERT_CACHE_MIB` (per device) still wins, with a warning.  A share below 2048 MiB/device is **refused, never
  clamped**, with the per-device arithmetic and the minimum total for that split in the message.
* `--moe-cache-cpu-share F` is **accepted and ignored**, with a warning that names `GGML_OP_OFFLOAD_MIN_BATCH` and
  prints its current value: this delivery cuts routed work by **workload size**, per device, never by expert, so
  upstream's per-expert share has no equivalent to map onto (`GGML_OP_OFFLOAD_MIN_BATCH` is documented as a knob of
  its own for that reason).
* The `-1` readback defence lands anyway: the C API keeps a graph able to carry a negative id, and a refusal at the
  scheduler is the wrong answer for an expert another arm owns.

Why the two options could not simply be refused: users arrive with upstream's command line, and the option they typed
has an unambiguous intent (`ENVIRONMENT.md` §1.2).  Why the engine had to go dormant rather than be "kept working":
measured on this box, upstream's engine is functional only with the delivery's arena OFF (370/51.7 t/s against the
delivery's 1133/117.5 and the pure-CPU 313/22.7), it refuses `-sm tensor` at context init, and with both engines
enabled this delivery's arena registers, fills and pins everything while serving 0-117 ops against 1234 (3-14x).  The
mechanism behind the abort is one predicate answering two questions two different ways: upstream builds its CPU arm only
when a bare `MUL_MAT_ID` **probe** is answered "not offloaded", while the delivery's cache-band clause answers that probe
`true` (the arena is on) and its host-expert clause offloads the **real** op at any width -- so a CPU arm is built for a
routing the GPU then serves, and its `-1` ids meet the readback.  The measurement and the attribution are in the
campaign record; what ships here is the surface above, not the investigation.

The gate (`scripts/gate-moe-cache-cli.sh`, gate **68**) passes 31/31 on gfx1201 and the **pre-fix build fails** its
`control-neg` arm (the reporter's shape, exit 134 with the readback assert), which is what makes it non-vacuous.
`--moe-cache-mib` on three cards reads `12288 MiB total -> 4277 / 4277 / 3733 MiB` and on a 2-device tensor split
`8192 -> 4096 / 4096`; every text arm reads `110 chars sha=461ca8cd0e88`, the pre-fix build's own default hash.  The
generated docs (`tools/{cli,completion,server}/README.md`) are regenerated in block `0018`, the last official block that
touches `common/arg.cpp`.  `ENVIRONMENT.md` §1.2/§2, `DIAGNOSTIC.md` §2, `INVARIANTS.md` r507.

### 261212.023 amendment: the `q8ce` wire takes the 2-rank SINGLE exchange (contributor PR #493, @zhq445078388), block `0016`

**What landed.**  `GGML_CUDA_ALLREDUCE=q8ce` ran the general n-rank phases at every rank count, so a 2-rank
reduction paid **two** q8_0 roundings per element and **two** peer transfers for something that needs one of each.
The 2-rank form quantizes each rank's whole contribution once, moves it in ONE peer transfer, and both ranks
dequantize own + peer and sum in FP32 before a single inverse Hadamard; the fp32 sum is commutative, so cross-rank
bit-identity holds.  `GGML_CUDA_AR_CE_SINGLE=0` restores the two-phase form (the guard is the shared
`ggml_cuda_ar_ce_single_applies()`), and `n >= 3` is untouched.  The PR's other half is a NEGATIVE result and is
recorded as one: `fp8ce` with a 32-point Hadamard loses to `q8ce` at the identical 34 B / 32 wire (4.9x mean KLD at
equal reduce-scatter + all-gather, 2.8x at equal single exchange), so that direction is closed, not deferred.

**Why this block and not `0002`.**  The all-reduce *layer* is block `0002`, but the predicate this hunk calls and the
bf16 single-exchange caller beside it live in `0016` (the collective module took them out of `ggml-cuda.cu`).
Folding the hunk into `0002` reads as a new closure inversion -- `block 0002 ... ggml_cuda_ar_ce_single_applies <-
introduced by 0016` -- and the ratchet may never grow, so the hunk goes at the rung that owns the symbol, which is
the same rule that relocated the #488 glue hunks.  `check-block-closure.py`: **11 before, 11 after**.

**Measured** (2 devices `0,2`, `-sm tensor`, 27B Q8_0, ctx 512 / 10 chunks, `ROCBLAS_USE_HIPBLASLT=0`,
`scripts/gate-q8ce-single.sh`, whose bases are recorded from the PRE-change build; every arm repeatable to 6 dp):

| arm | mean KLD vs `ce` | same top p | pp2048 (2 dev) |
|---|---:|---:|---:|
| `q8ce`, two-phase wire (`AR_CE_SINGLE=0`) | 0.000583 | 98.196 % | 2511 t/s |
| `q8ce`, 2-rank single exchange | **0.000569** | **98.549 %** | **2544 t/s** |
| `ce` (the lossless bf16 reference) | -- | 100 % | 2446 t/s |

The form really swapped (0.000564 against the pre-change `q8ce` base) and the switch restores it bit for bit
(`-0.000000` / 100.000 %).  **The wire stays BELOW the 98.0 % same-top-p floor in BOTH forms**, so `q8ce` remains a
documented opt-in approximation and can never be a default; the accuracy gain is +0.35 pp of top-p and -2.4 % mean
KLD, not the -9 % a WDDM-side table suggested (that direction reproduces, that magnitude does not).

**The base ARM is part of the point.**  At this shape `q8ce` reads 0.000583 against the DEFAULT chain, 0.000569
against `ce` and 0.000564 against its own pre-change self, so a `q8ce` figure without its base arm is not a
measurement -- which is why every base file `gate-q8ce-single.sh` records is named for the arm it was recorded with.

**What is NOT changed.**  The default chain, `GGML_CUDA_ALLREDUCE=ce` and 3-rank `q8ce` are BIT-IDENTICAL to the
pre-change build: KLD exactly 0.000000 / 100.000 % against bases recorded from it, plus same-seed greedy text --
the part a text hash alone cannot certify.  `INVARIANTS.md` r504; `WORKLOG.md` 261212.023.

### 261213.004 amendment: the routed-expert f16 GEMM reaches the IQ / Q2_0 layouts — OPT-IN (contributor PR #495, @zhq445078388), blocks `0006` + `0012`

**What it carries.**  The r494 f16 routed-expert GEMM (`mmq-moe-kq-f16.*`, block `0006`) widened from the three
k-quant layouts to **`IQ2_S`, `IQ3_XXS`, `IQ3_S`, `IQ4_XS`** (256-value superblocks) and **`IQ4_NL`, `Q2_0`**
(128-value K-step), with the triple `{gate, up, SwiGLU}` fusion on both, plus a **`J = 64` 4+4 warp-split** fused
kernel (warps 0..3 gate, 4..7 up, the gate accumulators exchanged through the dead `ytile` LDS) and a `J = 64`
down kernel fed by a flat F32→F16 pre-pass, taken above **24 tokens per expert** on average.  The `mmq.cu`
pair-fuse matcher (block `0012`) now asks `ggml_cuda_moe_kq_f16_type_ok()` instead of a literal three-type list, so
the fused arm follows the type set.  `GGML_CUDA_MOE_KQ_F16_IQ=1` opts in; **unset, the six layouts stay on MMQ and
the applied tree is bit-identical to r504** (one greedy hash, measured).

**Why it cannot be default-on.**  It is a value-changing kernel over the prefill-logit limits: **mean KLD 0.022948 /
same-top-p 96.235 %** against the int8 arm on `Qwen3.8-Flash-Next GSQ-RCO-IQ3_S` (3 devices `-sm layer`, ctx 512,
5120 scored tokens), where the limits are 0.005 / 98.0 %.  The r494 direction argument that justified the k-quant
default **does not transfer**: MMQ keeps the IQ codes exact and quantises only the activation, while this kernel
rounds the dequantized weight *and* the activation to f16 — and the PPL point agrees (2.7355 ± 0.0529 vs
2.7238 ± 0.0525, no closer to the reference).  Same rule as `GGML_CUDA_MMB_FP8`: a path over the limits is opt-in.

**What it buys.**  +12.9 % pp4096 at `-ub 2048` (2376.0 → 2682.7 t/s) and +25.4 % at the tool's default ubatch,
decode flat, on the file above; the `J = 64` selection is +2.2 % of that and is bit-identical (its oracle is that the
`=0` arm MOVES the rate — there is no census for the width, and the tiling reorders nothing).

**What the delivery added at the fold.**  The `_IQ` default inverted to opt-in; the `J = 64`/`GLU` neutrality claims
reproduced as one greedy hash each; the **8-expert `MUL_MAT_ID` cases `IQ2_S` and `IQ3_XXS` never had** (every case
either layout carried used 4 mats, which `mmq_rdna3_5_id_n_experts_ok` declines — so 2 of the 6 new layouts had *no*
op oracle; with the cases the arm reads `f16=4` and passes 20/20 at NMSE ≤ 5e-4, and reads `f16=0 / declined=6` with
the switch off); the block split (`0006` for the two kernel files, `0012` for `mmq.cu` and the tests — the
last-toucher rule); and the docs/records.

**The same fold carries the hc combine/norm store policy** (`hyperconn.cu`, block `0012`, from the same PR):
`GGML_CUDA_HC_NT_STORE=1` writes `out_res` / `out_xn` non-temporally and reads `block_out` / `res` / `gamma` as
`float4`.  **Accepted, default OFF**: it is bit-identical (one greedy hash), neutral on this box (pp4096 +0.5 % at
best over two runs a side, decode flat) and the contribution's −4.8 % on the kernel's time is from Windows / 2
cards, which this repo does not validate — so no gate claims it and no `TODO` tracks it.  The `float4` loads got
their own 16-byte alignment predicate (`block_out` / `res`): the existing `vec4` flag also selects the reduction
*grouping*, so it must not be tightened, and it never checked those two pointers.

### 261212.019 amendment: the RDNA4 FP8 E4M3 dense prefill arm — OPT-IN, with a cost-record gate (contributor PR #488, @zhq445078388), blocks `0006` + `0007` + `0011` + `0012` + `0016`

**What it carries.**  A native RDNA4 (`gfx1200`/`gfx1201`) 16×16×16 **FP8 E4M3** WMMA dense GEMM and a fused
dense `gate+up+SwiGLU` tile for `Q4_K` / `Q6_K` / `Q8_0` weights, behind `GGML_CUDA_MMB_FP8=1` — **off by
default, and it can never be otherwise.**  Per-row static weight scales (`448 / amax`) and single-pass per-token
dynamic activation scales; `K >= 256`, `K % 256 == 0`, `M >= 128`, `T >= GGML_CUDA_MMB_FP8_MIN_T` (128).  The
kernels are gfx12-native (`__builtin_amdgcn_cvt_pk_fp8_f32`, `__builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12`)
and the whole arm is `#if defined(GGML_USE_HIP)` + `#if defined(RDNA4)`, so a CUDA pass compiles the stand-down
and nothing takes a launch — the same shape as the TQ and qsa3 kernels.

**Why it cannot be default-on.**  E4M3 keeps 3 mantissa bits.  `gate-prefill-logits`-shaped points at ctx 512 /
10 chunks read **mean KLD 0.0053–0.0076 / same-top-p 94.5–95.8 %** on `Qwen3.8-27B` (Q4_K, Q6_K, Q8_0) and
**0.0185 / 92.0 %** on a 4B `Q8_0`, against the delivery's `0.005` / `98.0 %` limit — so this is the first
*documented lossy* arm to live inside a block, on the same footing as `GGML_CUDA_ALLREDUCE=q8ce`, and its
instrument is a **cost-record** gate rather than a purity gate: the default arm must stay bit-identical and the
enabled arm records what it costs.

**The Q4_K_M disagreement that held the first cut, resolved.**  The review's Q4_K_M row read **+7.7 %** where the
submission read **+55 %**.  It is a FILE difference, not a measurement error: the primary box's
`Qwen3.8-27B-UD-Q4_K_M.gguf` is a dynamic quant whose `Q5_K`/`IQ4_NL`/`IQ4_XS` layers the kernel declines
(census `fallback=708 type=420(q5_K,iq4_nl,iq4_xs) shape=288`), while the submission's pure `Q4_K`+`Q6_K` file
routes every dense GEMM.  The census's `declined_type=` is what makes that visible, and the gate's cost arm now
prints it so a future reader compares like with like.

**Knobs and kill-switch order.**  `GGML_CUDA_MMB_FP8` (default `0`), `GGML_CUDA_MMB_FP8_GLU` (default **1**),
`GGML_CUDA_MMB_FP8_MIN_T` (default `128`).  `MMB_FP8=0` restores the pre-existing kernels **and** the old census
identically; `MMB_FP8_GLU=0` keeps the dense GEMMs and stops only the fused lane; `MMB=0` stops FP8 as well
(the admission predicate now tests `mmb_enabled_for_device()` **before** the FP8 test — the first cut had that
backwards, which is what made `GGML_CUDA_MMB=0` leave the FP8 path on).  The arm **stands down while a graph
capture is active** (`ggml_backend_cuda_context::capturing`), because it allocates lazily and `cudaMalloc` is
illegal inside a capture; the same rule and member as the FA staging arena.

**Review changes folded in.**  The target device comes from the calling context (`ctx.device`) instead of
`ggml_cuda_get_device()`, so a mixed set can no longer land the launch on a device where the kernel body is the
empty branch; `g_mmb_fp8_wscale` is keyed on `(device, buffer, data, data_bytes, M, K, type)` and invalidated
from the buffer-free, `set_tensor`, `memset_tensor`, GTT-store and host-map hooks (a second model in one process
can no longer read the first model's scales); the E4M3 subnormal floor is documented instead of the "zero
clipping" claim; the census rides the existing `GGML_CUDA_MMB_LOG=1` (no fourth variable) and splits its
fallbacks by reason (`mmb_off`, `non_rdna4`, `type=<names>`, `shape=<m_lt_128,k_not_mult,noncontig,rows>`,
`short_t`); `short_t` is the non-vacuity check that decode was left alone.

**Where the hunks landed, and why not all in `0006`.**  A block is a LAYER, so a line lands in the block whose
tree first contains the code around it: the kernel, `mmb.cu`/`mmb.cuh`, the context-destructor census call, the
buffer/host-buffer free hooks and the `takes_mmq` predicate are `0006`; the `ggml_cuda_mul_mat` dispatch is
`0007`; the fused-GLU admission in `ggml_cuda_gate_up_pair_try_fuse()` is `0011`; the GTT-store and host-map
buffer hooks are `0012` (that block introduces those buffers); the async-input write hooks and the three
graph-optimize call sites are `0016`.  `scripts/check-block-closure.py` stays clean: every glue hunk calls
`0006`'s own `ggml_cuda_mmb_fp8_*` symbols, never a later block's.

**Two things this arm deliberately repeats.**  It carries a third copy of the Q4_K / Q6_K / Q8_0 dequant in
`mmb.cu` (the scale builder walks a row once; the tile loaders keep the raw block in registers so the LDS write
is the only traffic).  Each copy now names the delivery helper it mirrors (`mmb_dq_row_q4k()`,
`mmb_dq_row_q6k()`, ggml's `dequantize_row_q8_0` layout) so a layout change cannot drift silently.

**Coverage extended to `Q5_K`, `IQ4_XS` and `IQ4_NL` (contributor PR #492).**  The arm now serves every block
layout a k-quant dense prefill meets: the K granularity became per-type (64 for `Q8_0`/`IQ4_NL`, 256 for the
superblock types), the scale builder gained the `Q5_K` `gsm` packing, the `IQ4_XS` per-sub-block 6-bit scale and
the `IQ4_NL` codebook, and the tile loaders decode IQ4 through a `v_perm_b32` LUT of `kvalues_iq4nl` packed into
four constants (verified byte for byte against the table, which carries `value + 128` because the kernel folds
the bias into the FMA as `-128*d`).  Measured cost at ctx 512 / 10 chunks, 1 device, against the switch-off
base: **`Q5_K` 0.009683 / 93.80 %**, **`IQ4_NL` 0.009282 / 92.59 %**, **`IQ4_XS` 0.006584 / 94.55 %**, all above
the limit.  **Coverage cuts both ways, and on a mixed quant it is the whole point**: the same dynamic `UD-Q4_K_M` file that
read **+10.2 %** pp2048 (1367.63 → 1507.66 t/s) while its `Q5_K`/`IQ4_XS` layers were declined now serves them
(`q5k=339, iq4xs=219` of 948 dense launches) and reads **+36.7 %** (1388.09 → 1898.48 t/s) — at a cost of
**0.010258 / 93.41 %** against the earlier 0.006269 / 94.08 %.  More speed, more price, same switch.  The fused lane still reproduces the unfused FP8 chain exactly on both types that reach it
(`Q5_K` -0.000000 / 100.000 %, `IQ4_NL` 0.000000 / 100.000 %), and the census breaks its counts out per type.
This makes the `type=` fallback bucket much smaller in practice: a dynamic quant's quantized layers now mostly
route.

**Gate.**  `scripts/gate-mmb-fp8.sh` — default arm bit-identical and silent, kill-switch order, the recorded
cost per weight type (all six: `Q4_K`, `Q5_K`, `Q6_K`, `Q8_0`, `IQ4_XS`, `IQ4_NL`, each skipped-with-a-note when
its model file is absent), fused-vs-unfused chain equivalence (measured `mean KLD -0.000000` / `same top-p
100.000 %`), sub-128-token inertness, `-sm tensor` at 2 and 3 devices (one census per rank), the decode band
declined (`short_t > 0`), and the non-RDNA4 direction (owed on an RDNA4 box, printed as OWED, run on
gfx1100/gfx1151).  It pins `ROCBLAS_USE_HIPBLASLT=0` on every arm (`GREEDY-PURITY.md` §44).

### 261213.019 amendment: the RDNA4 FWHT-256 / signed-int8 dense prefill arm -- a SECOND opt-in, with its own cost-record gate (contributor PR #497, @zhq445078388), block `0006`

**What it carries.**  A native RDNA4 (`gfx1200`/`gfx1201`) dense GEMM and a fused dense `gate+up+SwiGLU` tile
behind `GGML_CUDA_MMB_I8=1` -- **off by default, and it can never be otherwise.**  Each 256-element block of
`K` is rotated on *both* operands by an orthogonal wave32 256-point Walsh-Hadamard transform (32 lanes x 8
floats, in registers, zero LDS), then quantized `1x256` symmetric signed `int8` and fed to
`v_wmma_i32_16x16x16_iu8` (`317.7` TOPS on `gfx1201` against the fp8 WMMA's `262.6` and f16's `174.4`).  One
int32 rescale per 256 K-elements is what buys the speed; the *second* quantization it performs on
already-quantized weights is what it costs.  It serves all six dense block layouts (`Q4_K`, `Q5_K`, `Q6_K`,
`Q8_0`, `IQ4_XS`, `IQ4_NL`) through one 177-VGPR dense kernel and one 183-VGPR fused kernel, both 0 B spill
and 2 WGs/CU, and keeps **no persistent weight cache at all** -- only transient `ctx.pool()` scratch,
M-chunked at 32 768 rows (so the E4M3 arm's `cudaMalloc` weight-scale table has no counterpart here).
Admission is the same shape as the E4M3 arm -- `K >= 256` and `K % 256 == 0`, `M >= 128`,
`T >= GGML_CUDA_MMB_I8_MIN_T` (128), subordinate to `GGML_CUDA_MMB=0` -- except that the K rule is 256 for
**every** layout, including `Q8_0`/`IQ4_NL`, because the rotation is 256 wide.

**Why it cannot be default-on, and why it is still an order of magnitude better than the E4M3 arm.**  Measured
here at ctx 512 / 10 chunks / `-ub 2048`, 1 device, `ROCBLAS_USE_HIPBLASLT=0` pinned, every arm against the
**same exact base**:

| 27B | exact | `MMB_FP8=1` | `MMB_I8=1` |
|---|---|---|---|
| `Q8_0`  | 0 / 100 % | 0.007219 / 94.471 % | **0.000833 / 97.569 %** |
| `Q6_K`  | 0 / 100 % | 0.007471 / 94.157 % | **0.000915 / 98.000 %** |
| `UD-Q4_K_M` | 0 / 100 % | 0.008889 / 95.176 % | **0.002775 / 97.804 %** |
| `UD-Q5_K_M` | -- | -- | **0.001692 / 97.922 %** |
| `IQ4_NL` | -- | -- | **0.000821 / 98.627 %** |

8.7x / 8.2x / 3.2x closer to exact on the three layouts both arms serve, and still short of the `98.0 %` floor
at two of the three (the `Q6_K` point lands exactly ON it, which is a tie, not a pass with margin).  The two
further rows are this arm's alone (`IQ4_NL` `98.627 %` clears both limits, `UD-Q5_K_M` `97.922 %` does not):
**one layout passing is not a licence to widen the arm**, and widening it is a fresh design decision rather
than a knob.  `IQ4_XS` is UNKNOWN -- no model file on this box -- and is recorded as unknown, never as zero.  **Raising the granularity does not buy the
margin**: the contributor's own exact-integer `1x32` arm -- the weight error removed entirely -- still read
`98.00 %` on `Q8_0`, so the residual is the 8-bit *activation* quantization and this arm sits at its
architectural limit for purity rather than at a tuning miss.  Speed, `pp2048` on 1 device: **`+29.0 %` /
`+74.3 %` / `+33.2 %`** over the default, i.e. `-4.3 %` / `+9.0 %` / `-1.5 %` against the E4M3 arm.  So the two
arms are two points on the same trade-off curve and the delivery ships both, on the same footing: neither is
ever a default, and neither is graded by a purity gate.

**The Q4_K_M row moves for the same reason the E4M3 row did -- the FILE.**  This arm serves all six layouts, so
on the primary box's dynamic `UD-Q4_K_M` it routes the `Q5_K`/`IQ4_XS`/`IQ4_NL` layers that the E4M3 arm
declines (`q4k=93, q5k=112, q6k=21, q80=8, iq4xs=73, iq4nl=5` of 382 dense launches).  Its `+33.2 %` here is
therefore not comparable with the submission's `+55.5 %` on a pure `Q4_K`+`Q6_K` file: read the census's
per-type counts before comparing two runs.

**Default-path neutrality is measured, not assumed.**  The default arm's logits are byte-identical to a build
without the arm (same logit-file sha256, `mean KLD -0.000000 / same top-p 100.000 %`), the census stays silent,
every fusion decision is unchanged, and the greedy text matches the pre-amendment binary run-to-run.  The
delivery's `check-block-closure.py` stays clean: every new symbol is `0006`'s own, and the arm sits entirely
inside `mmb.cu`, so no later block's hunk moves.

**Knobs and kill-switch order.**  `GGML_CUDA_MMB_I8` (default `0`), `GGML_CUDA_MMB_I8_GLU` (default **1**),
`GGML_CUDA_MMB_I8_MIN_T` (default `128`), census under the existing `GGML_CUDA_MMB_LOG=1` with its own
`MMB_I8_CENSUS` line (which *replaces* the `MMB_FP8_CENSUS` line while the arm is on, since the two share the
counters).  `I8=0` restores the pre-existing kernels and census identically; `I8_GLU=0` keeps the dense GEMMs
and stops only the fused lane; `MMB=0` stops the arm as well.  The arm stands down while
`ggml_backend_cuda_context::capturing` is set, on the same reasoning as the E4M3 arm.

**Gate.**  `scripts/gate-mmb-i8.sh` -- the sibling of `gate-mmb-fp8.sh`: default arm bit-identical (including
against a pre-amendment `BASELINE_CLI`), kill-switch order, the recorded cost per weight type (a layout whose
model file is absent is SKIPPED with a note, never counted as zero), fused-vs-unfused chain equivalence
(measured `0.000000` / `100.000 %`), sub-128-token inertness, `-sm tensor` at 2 and 3 devices (one census per
rank, `gemms > 0` on each), and the non-RDNA4 direction.  Two implementation rules the review paid for: it
reads every census field from the `MMB_I8_CENSUS` line and never from the whole log (`MMB_CFG` carries its own
`glu=1` for the block's fuser, which made `I8_GLU=0` look like it had not stood down), and it **delegates** its
`--kl-divergence` arms to `scripts/gate-prefill-logits.sh` (`--max-kld 999 --min-top-p 0` so the instrument
records the number it would otherwise refuse) rather than keeping a second copy of that instrument.
`ROCBLAS_USE_HIPBLASLT=0` is pinned on every arm (`GREEDY-PURITY.md` §44).

### 261212.017 amendment: the tensor split consumes its staged slots IN PLACE (`TODO` #388, r501), block `0012`

`TODO` #388 said the `-sm tensor` split gets the staging transport's depth, region and selector but not its fill-ahead
and in-place consume.  The fill-ahead half stays closed on the measurement (a fourth staging buffer is 0.0 % on this
form, `benchmarks/2026-12-12-stage-select-per-form.md` §7); the in-place half is now delivered, and it was blocked by
a **lifecycle** defect rather than by the expert cache:

* **The drain and its guard were scoped inside `if (needs_rebuild)`** in `ggml_backend_meta_graph_compute`, which
  closes ~380 lines before the subgraph launch loop.  So the guard restored `simple_tensor->data` (and would have
  dropped any cache view) *before* the consumer ran — the consumer always read the never-filled split input, which is
  the `3333…`/`////` corruption the 2026-11-27 campaign recorded — and a graph the scheduler REUSED was never drained
  at all.  Both are fixed by moving the drain to the launch site and letting the guard outlive the launches.
* **In place on this form is a cache-side feature.**  A routed expert table's consumer resolves through
  `moe_cache_get_table` (the arena or a remap), not through `simple_tensor->data`, so the transport now registers the
  ring slot as an **identity view** of the table — the cache serves it before every other branch, at any width and in
  any residency state (`moe_cache_pass_view`, new appended iface hook, keyed on the tensor pointer the transport
  repoints as well as on the table).  A geometry the cache cannot express declines (`-1`) and the transport drains
  exactly as before; a backend without the hook keeps the drain too.
* **`GGML_STAGE_META_INPLACE=0`** restores the drain copy (the A/B and bisect arm); `GGML_STAGE_META_REDIRECT=1` is
  the blind-redirect negative control (it reads the same text here, because the cache declines these prefill-width
  ops, which is why the view is registered rather than assumed).

Measured (2 cards, Flash-Next IQ3_XXS, 89k prompt, `-ub 8192`, idle box, n=2-3, spread 0.0-0.2 %): in place against
the drain **+1.53 %** at 39.9 % coverage and **+2.90 %** at 60.0 %; the in-place/gather curve keeps the shipped
selector picking the winner at every point, its crossover reading **≈ 62.7 µs/token** (threshold 66 unchanged — the
drain copy was not what set it).  Purity: one greedy hash across in-place / drain / gather on two shapes, and the
canonical prefill-logit point at 0.000000 / 100.000 %.  New census `staged in-place: set=N served=M declined=K` at
`-lv 4`; gate `scripts/gate-stage-keepup.sh` **section G** (it FAILS on the pre-r501 build).  `INVARIANTS.md` r501,
`benchmarks/2026-12-12-meta-inplace-consume.md`.

### 261212.016 amendment: the fill-floor verdict is per DEVICE, and a decline wins over the pair (`TODO` #471, r500), block `0012`

`TODO` #471 named the r381 fill-floor's latch: `slab_transport_fill_keepup()` kept its answer in one
`static int g_transport_fill_verdict` and returned early once set, so on a mixed-link pair the **first** device to ask
answered for both and the second was never probed -- the region, the slots and the fill are per device, and every
other pair-wide answer in this transport is already the minimum over the children.  Measured on this box (x16 card
`0`, M.2 x4 card `1`, `GGML_SCHED_STAGE_FILL_GBPS=15`): the pair printed one fill check (device 0, 19.8 GB/s) and
carved `transport_req=1.32 GiB` on **both**, while card 1 alone at that floor read 11.4 GB/s -> `BELOW it` -> `0.00`.

The fix is the shape the row named, and one part of it turned out to be unnecessary: the verdict is a per-device memo
(`g_transport_fill_memo.verdict[]`, `-1` unknown) plus a sticky process-wide `declined` that WINS, and a later
device's decline **escalates** the once-asked carve latch (`g_transport_zero_carve`, which stays asked once because it
takes the expert cache's mutex).  Every preflight runs at model load before any slab exists, so the escalation lands
before a carve is taken -- and **the region request did not need a device argument**: with a decline winning there is
no mixed carve/no-carve outcome left to express, so `ggml_cuda_slab_set_stage_region()`'s single process-wide value is
already the minimum across the devices that kept.  After the fix the pair reads `0.00 GiB` on both devices in **both**
enumeration orders and on the original `-sm tensor` shape, the fast card alone still carves `1.32 GiB`, and the pair at
the shipping floor of 10 still carves -- a gate, not a re-tuning.

**Verify** `scripts/gate-stage-keepup.sh` **section F** (new): each card measured alone, the floor derived between the
two fills, the pair asserted `transport_req=0.00` on every device with `BELOW it` printed, plus the three non-vacuity
controls (the pair at `GGML_SCHED_STAGE_FILL_GBPS=1` carves on both, the fast card alone carves at that floor, the slow
card alone declines); a homogeneous pair SKIPS with its fill gap instead of passing.  A `SECTIONS=` selector was added
so one section can be re-run (the negative control on the pre-fix build is `SECTIONS=F`).  Also owed and run:
`gate-host-pool.sh`, `gate-prefill-logits.sh`, `check-shlib-symbols.sh`, and (both optional artifacts re-cut onto the
tree) gate 47 + `gate-mixed-kv.sh`.  `MANIFESTS.md` gate 10, `INVARIANTS.md` r500, `TODO` #471 retired.

### 261212.014 amendment: the batched state copy has ONE destination -- the single-region path and its switch are deleted (`TODO` #395, r498), block `0012`

`TODO` #395 said the deletion was due one release after r379 flipped the default, so the kill switch could first run a
release.  It has (r380-r497), and this amendment removes it: **`LLAMA_STATE_STAGE_PER_DEVICE` is gone**
(`DIAGNOSTIC.md` §4's row with it), and so is everything on the losing side -- `llama_context::state_stage()` and
`buf_state_stage` (`src/llama-state-pipe.cpp`, `llama-context.h`), and the single-region branches of
`llama_io_write_host::flush_async` / `llama_io_read_host::flush_async` (`src/llama-context.cpp`, ~250 lines removed
against ~120 added).

The two classes are now ONE function each.  The packed per-device region set is the only destination, and the shapes
the single region existed for are **served by the same machinery instead of a second copy of it**: a non-split output
device (one GPU, and `-sm layer` where `dev_output()` is not the Meta device) is **one region on the output device's
own pinned host type** -- logically r96's buffer -- and its flush **declines nothing**: `state_stage_dev_begin` builds
one `n_rows == 1` slice per window there, so the copy is exactly the one queued 1-D whole-window read/write the
single-region branch issued, the group plan and the event plan are the same, and the census calls it the `one-row`
class.  `llama_state_copy_staged`'s pinned band (the device-state copy, r157) reads region 0, as it read the single
region.  A flush that genuinely declines (an unusable/ non-adding-up plan, a window this split cannot read, an
allocation failure, a box with no host buffer type) now falls to the **per-tensor** path
(`ggml_backend_tensor_get_n` / `set_n`) instead of the single region; that path is also what
`LLAMA_STATE_ASYNC=0`/`_MAX_MIB` always used, so it is not new code.

**Both `ggml_cuda_rows_to_host` arms keep callers, which was #395's open question, and the census answers it** (not an
argument): with the state path packed, the only multi-row read left in a real server is the **output/logits read** --
`d2h: dev N 'result_output' arm=per-row` **130 times per `gate-state-pipe` arm** on the 35B-A3B + DFlash2 speculator
shape (a 2-row verify batch at pitches 496640/993280), so `per-row` is live on a path the state stage never touches;
`staged` is what the **synchronous** arms use (120 `arm=staged` on the split arm, i.e. the per-tensor
`get_tensor_get_n` -> 2-D getter route, and the KV region helper).  The state flush itself now issues **0 `per-row`**
reads on every validated shape: 480 `arm=tight` on the 2-device split (`tight 40 + one-row 360` per flush, 40 x 3
flushes per arm) and **no `d2h:` line at all** on a non-split flush (a one-row piece takes the plain whole-tensor read).

**Measured** (gfx1201, ROCm 10.2, `gate-state-pipe.sh`): canonical 2-device `-sm tensor` (35B-A3B UD-Q4_K_M) **0.38x**
the synchronous arm (15.6 vs 40.7 ms save+load, r497 shipped 0.36x), `KV_WINDOW=4096` **0.43x** (18.3 vs 42.2 ms), and
**5/5 restored cycles byte-identical** in both; a `-sm layer` 2-device arm **PASS** (1.01-1.28x, text identical) and a
1-device arm **PASS** (`state stage: not a split, 1 region, 80 whole-window piece(s)`, 0.98x); a 58 691-token
long-context server arm (27B Q8_0, 3 devices, `-c 61440`, `--cache-ram`) with the batched path forced
(`LLAMA_STATE_ASYNC_MAX_MIB=16384`) save+restores a **2 100.9 MiB** state (128 pieces, 8 groups, 196.85 ms at
12.4 GiB/s; restore 155.76 ms) and reads the **same five response hashes as r497** (`aff06ada6a66`, `4cae59542b3e`,
a0dfa9a72f0a`, then `aff06ada6a66` and `4cae59542b3e` again on the two restores), the 960-char answer naming all
twelve wikitext articles; `gate-ckpt-reuse.sh` PASSes on the old and the new build with the four request texts
byte-identical, and `gate-prefill-logits.sh` reads **0.000000 / 100.000 %**.

**Verify** `scripts/gate-state-pipe.sh` (its (f) control is now the shape set -- the 2-device split, `-sm layer` and
1 device -- because there is no switch left to turn the old path on; the deletion is graded against the synchronous
arm), `tests/test-llama-context` on a 2-device `-sm tensor` arm for the `cp_d`/`cp_d_s` device-io path, and
`tests/test-backend-meta-plan` for the split geometry.  `DIAGNOSTIC.md` §3/§4, `ENVIRONMENT.md` §4, `INVARIANTS.md` r498.

### 261212.010 amendment: the stage-vs-gather crossover belongs to the staging FORM (`TODO` #387, r497), block `0012`

`TODO` #387 named the exposure rule's single global crossover: 38 µs/token is right for a one-device host-expert
shape and ~10 points late on a two-card `-sm tensor` split.  Two halves of that row closed at r381; the remaining
half turned out to live in the r375 MEASURED rule rather than in the fallback.  On a `-sm tensor` split the ratio
`fill bytes / gather bytes` is **1.10x-1.35x at every coverage** (both transports move about the exposed set), so the
`> 2.0x` band that rule needs is never reached and the shipped default staged all the way to full residency: measured
on the r496 tree, 2 cards, 89k prompt, `-ub 8192`, steady-state seconds per ubatch, staging wins at 60 % coverage
(73.5 µs/token exposure, +3.0 %) and the **gather** wins at 70/80/90 % (55/37/19 µs, +0.8/+4.5/+8.7 %) -- a
**4-9 % prefill loss** above ~70 % coverage.  The crossover is a property of the FORM because the Meta backend's
`stage_input` has no fill-ahead and pays one extra device-to-device copy, so its fill hides less well: measured
**62/67/70 µs/token** on Flash-Next IQ3_XXS (40.9 GiB host set), Qwen4-35B-A3B Q8_0 (28.7 GiB) and Qwen4-35B-A3B
UD-Q4_K_XL (19.9 GiB) against the slot form's unchanged 38.

`sched_stage_exposure_decides()` is now three bands: `fill <= gather read` **stages** (the fill cannot lose on bytes
and it has the copy engine -- the one-device tier, measured 0.13x-0.72x, where staging is +12.6 %/+18.7 % at
56 %/45 % coverage and an exposure-only rule would have gathered), `fill > GGML_SCHED_STAGE_FILL_RATIO` **gathers**
(issue #368's reporter box), and in the degenerate band the **form-calibrated exposure** decides.
`GGML_SCHED_STAGE_EXPOSE_US` (38) keeps the slot form; **`GGML_SCHED_STAGE_EXPOSE_US_SPLIT` (66, new)** is the
`stage_input` form's own crossover.  The `-lv 4` decision line now prints both the ratio band and the exposure with
the form and its threshold, so the choice is auditable without a debug variable.

**Verify** `scripts/gate-stage-keepup.sh` (sections A-E: the probe, the forced decline, the kill switch, the
non-vacuity of the carve, the layer-split slot events), `scripts/gate-host-pool.sh`, and
`scripts/gate-prefill-logits.sh` -- a transport change is bit-identical by construction (the default's 100 %-arm text
hash is unchanged and the gate's arms read one hash), so the KLD point is the attribution instrument and reads
0.000000 / 100.000 %.  `ENVIRONMENT.md` §2/§31, `DIAGNOSTIC.md` §31, `INVARIANTS.md` r497,
`benchmarks/2026-12-12-stage-select-per-form.md`.

### 261213.006 amendment: the Windows WDDM peer `hipMemSetAccess` grant is skipped at BOTH VMM map sites (contributor PR #496, @zhq445078388), blocks `0007` + `0012`

* **`0007`** -- `ggml-cuda-vmm-region.cu`'s `vmm_map()` grants the OWNER `READWRITE` and then each peer best effort.
  On Windows HIP the owner call succeeds and the first **non-owner** descriptor access-violates (`0xC0000005`) inside
  `amdhip64_7.dll`, uncatchable, so a 2+-GPU `--kv-window` run died before its first token on `-sm layer` and
  `-sm tensor` alike (1 GPU always worked).  The peers are now **not attempted at all** on that platform
  (`#if defined(_WIN32) && defined(GGML_USE_HIP)`, with a one-time `-lv 4` INFO line naming the arm): a region
  needs owner access in the delivery's shapes (a tensor-split child runs its own attention against its own KV
  shard; the window's spill is device-local), and WDDM grants no GPU-to-GPU peer access, so there was nothing
  to grant -- safe per the contributor's 2x R9700 arms at `c=32768`/`c=524288`, `-sm layer` and `-sm tensor`.
  Linux and CUDA builds are byte-identical (proved with the preprocessor, both passes; `INVARIANTS.md` r506).
* **`0012`** -- `ggml-cuda-slab.cu`'s `ggml_cuda_vmm_map_phys()` has the same best-effort peer loop, and it is the call
  site r493 recorded dying on Windows HIP.  It takes the same guard, so the owner grant is the only one issued there;
  `granted` then keeps the owner bit only and `ggml_cuda_slab_peer_copy_ok()` answers "stage" for every pair, i.e.
  cross-device copies take the pinned-host path that function exists for.  **The slab's Windows default is unchanged**
  (`GGML_CUDA_SLAB` stays 0 there): what is removed is the peer-grant crash, so `GGML_CUDA_SLAB=1` now reaches the
  owner grant.  Whether the slab then works on WDDM is the contributor's to measure and is not claimed here.
* **No gate here can see this class** (`AGENTS.md`, the platform-guard row): the whole change is inside
  `#if defined(_WIN32) && defined(GGML_USE_HIP)`.  Owed and done: `validate-set.sh`, the whole-set `all` build, the
  preprocessor neutrality proof on both TUs in both passes (byte-equal token streams apart from one `# line` marker),
  and `gate-kv-window-split.sh` -- the only Linux instrument that exercises `vmm_map` -- which PASSes every arm.  The
  Windows behavioural arms are the contributor's (`INVARIANTS.md` r506, `WORKLOG.md` 261213.006).

### 261212.007 amendment: the per-context cuBLAS residency is bounded (issue #485, r496), block `0001`

The reporter of issue #485 (`@sigmaSd`, a 16 GiB gfx1102 card carrying a 15 GiB model) measured a `hipMalloc` trace
and named the handle: `cublas_handle()` is created once in the mtmd encode and once in the text graph, "32 MiB of
workspace each, plus rocBLAS's kernel library".  Reproduced here with the same instrument
(`wip/vram-headroom-audit/hipalloc-trace.so`, gfx1201): **each** context's first GEMM allocates, for the life of that
context, `32 MiB` inside `librocblas` (rocBLAS's own device memory), `25 + 8 MiB` inside `libhipblaslt`, and `32 MiB`
for llama.cpp's own `cublasSetWorkspace` buffer -- **97 MiB per context**, `180 MiB` measured for a vision + text run.
`GGML_CUDA_CUBLAS_WS_MIB` (default 8, was a flat 32) and `GGML_CUDA_ROCBLAS_DEVMEM_MIB` (default 8, exported as
`ROCBLAS_DEVICE_MEMORY_SIZE` from `ggml_cuda_init()`; rocBLAS's own default is 32) bound the two the delivery owns to
**49 MiB per context**: 48 MiB back, measured identically on gfx1201 and on the gfx1151 APU, with one greedy text
across the default / pre-r496 / kill-switch arms and a cublas-heavy encode that does not move.  Nothing is ours in the
hipBLASLt third, and it **scales with the device count** (a handle and its workspace are per context, device and
stream), which is why the note lives in this block's list of things to check on a split.

The two blocks of code are `common.cuh`'s `cublas_handle()` (the workspace size, its `=0` "hand it none" form, and the
`-lv 4` census line that prints what the two bounds resolved to) and `ggml-cuda.cu` (the two accessors, the
`ROCBLAS_DEVICE_MEMORY_SIZE` export at the top of `ggml_cuda_init()`, and `GGML_CUDA_CUBLAS_MEM_LOG`'s per-context
before/after free-VRAM probe).  Windows: `setenv` is POSIX-only, so the export uses `_putenv_s` behind
`#if defined(_WIN32)` (`check-windows-portability.sh`).  Both functions are declared in `common.cuh` for every
configuration, so the second-configuration build (`GGML_HIP_NO_VMM=ON GGML_HIP_RCCL=OFF`) and
`check-shlib-symbols.sh` are owed as well as the `all` build.

**Verify** `scripts/gate-cublas-residency.sh` (gate 66) on a discrete **and** an APU box, plus
`gate-prefill-logits.sh --ab "GGML_CUDA_CUBLAS_WS_MIB=32 GGML_CUDA_ROCBLAS_DEVMEM_MIB=32"` at a point that reaches
the library (`--ub 2048`, a Q4_K/Q6_K model on RDNA4 -- the r483 route; it read KLD 0.000000 / 100.000 %).
`ENVIRONMENT.md` §58, `DIAGNOSTIC.md` §58, `INVARIANTS.md` r496.

### 261212.005 amendment: the `MOE_HOST_POOL_RAM_PCT=0` WARN was unreachable (PR #484's review, r495), blocks `0008`, `0012` — and the 7 `new blank line at EOF` warnings are gone

* **`0008`** -- `pool_clamp_slots_to_ram()` early-returned on `g_pool_ram_pct <= 0`, i.e. on the very switch that the
  two WARNs below it are about, so `MOE_HOST_POOL_RAM_PCT=0` could never print them: (a) `pool_ram_cap_locked()`'s
  Windows WDDM WARN ("`RAM_PCT=0` disables this ceiling AND the Windows non-local reservation cap that goes with
  it"), and (b) the explicit-budget WARN naming the adapter's `AvailableForReservation`.  Both were added by the
  261212.001 amendment to make the arm honest, and the reporter measured the hole (`MOE_HOST_POOL_RAM_PCT=0` sized the
  pool uncapped to 365/512 slots and TDR'd in `cuda_h2d_gbps` **without** the WARN).  The early return is now only for
  there being nothing to size (`slots <= 0 || host_bytes == 0`); `pool_ram_cap_locked()` returns 0 for `RAM_PCT <= 0`,
  so the sizing arithmetic and the returned slot count are unchanged on every path, and nothing changes on a
  non-Windows build (the two WARN blocks are `#if defined(_WIN32) && defined(GGML_USE_HIP)`).
* **`0012`** -- the `pool_ram_cap_locked() <= 0` comment now names **both** reasons it can be non-positive (the
  ceiling disabled by the switch, or no `MemAvailable`), because the first one is now a live path.
* **Whitespace: the 7 `new blank line at EOF` warnings are cleaned, at the rung that introduced each.**  `git am`
  printed one per affected block (`0000` x3, `0003`, `0004`, `0012`, `0015`); six of the lines survived to the tip and
  three of those were genuinely trailing (`src/llama-model.cpp` had **four** blank lines at EOF, from rung `0012`;
  `src/llama-context-mask.cpp`, `src/llama-expert-gtt.cpp` one each).  Every rung's version of the seven affected files
  is now its previous content with trailing blank lines removed, so no `git am` in the ladder emits the warning.  The
  four that are interior at the tip (`gated_delta_net_chunked_bf16.cu`, `ggml-cuda-try-fuse.cu`, `llama-lazy-reader.h`,
  `fattn-tile-gqa6-fold.cuh`) keep their seam line: it moves from the earlier block's trailing blank to the top of the
  later block's added block, so the tip tree changes only by the six deleted lines (verified: `git diff` of the two tip
  trees is exactly those three files).
* No gate can see the WARN itself here: its only behavioural delta is inside `#if defined(_WIN32) && defined(GGML_USE_HIP)`,
  and the change is platform-neutral code, so the r479 preprocessor-equality instrument does not apply.  What is owed and
  run: `validate-set.sh` (strict apply from a fresh tarball, rung reconciliation, closure, Windows portability scan),
  the whole-set `all` build, same-seed greedy text on a host-expert pool arm with `RAM_PCT` unset **and** `=0`
  (`4ac3a523160f` in all four runs, before and after), the `-lv 4` RESOLVED-layout census in both arms (one line:
  `18662.0 MiB` derived, `256/256` slots), `gate-host-pool.sh` (61/61, every arm `4ac3a523160f`), and — because both
  optional artifacts were re-cut onto the new tree — gate 47 (cumulative tree `1c80dbd98`, `all` target, 16/16 shlibs)
  and `0101`'s own `gate-mixed-kv.sh` (12/12 on that build).  The Windows arm (the WARN firing) is the
  reporter's.  `WORKLOG.md` 261212.005, `INVARIANTS.md` r495.

### 261212.002 amendment: the routed-expert f16 GEMM takes the default, with its occupancy work and a fused gate+up+SwiGLU (contributor PR #486, @zhq445078388), blocks `0006`, `0012`, `0016`

* **`0006`** -- the f16 routed-expert kernel (`mmq-moe-kq-f16.cu`) gets PR #486's occupancy work and becomes the
  **default** path: (a) the `ytile` activation buffer is **single-buffered**, 33.9 -> 16.9 KiB of LDS, so RDNA4 runs
  2 WGs/CU instead of 1 (`__launch_bounds__(..., 2)`, no scratch spill); (b) a scalar `has_t1` skip drops the second
  16-column activation load, LDS store and WMMA when an expert tile holds <= 16 tokens, **keeping J = 32** so a 17..32
  token tile still reads its Q4_K/Q5_K/Q6_K weights once; (c) a triple fusion `{MUL_MAT_ID(gate), MUL_MAT_ID(up),
  GLU(SwiGLU)}` (`mkqf_moe_glu_kernel`) loads the activation rows into LDS once per K-block, overlaps the two weight
  fetches against each other's WMMA loops and applies `silu(gate) * up` in registers at write-back, with
  `GGML_CUDA_MOE_KQ_F16_GLU=0` as its switch.  `GGML_CUDA_MOE_KQ_F16` now defaults **on** (`=0` restores the q8_1
  quantize + routed-compact MMQ chain, i.e. the int8 kernel) -- the maintainer's decision, 2026-12-12, on the
  measurement that the f16 product is the closer-to-f32 one (PPL 6.4835 against 6.5028) and the faster one.  The census
  gains **`f16_glu`** (slot 7): the fusion is value-neutral, so this counter is its only oracle ("the census is the
  oracle, not the text").  The array is resized in this block so no rung reads past it; the print itself is `0016`'s.
* **`0012`** -- `mmq.cu`: an RDNA4 **dense Q8_0 small-M** rule in the J selector (when the 128x128 grid has fewer than
  `2*nsm` workgroups, `J = 64` quadruples them; e.g. the shared-expert gate/up at M=512, T=512..1024 launched 16..32
  WGs across 64 CUs), and the triple-fusion match in `ggml_cuda_mul_mat_q_pair_try_fuse` (it consumes three nodes,
  hence `return 2`; the `op` handed to `moe_cache_fusion_serve` stays the gate node, so the expert-cache layer is still
  derived from a `MUL_MAT_ID`).  `unary.cu`: `float4` contiguous and 2-D-strided fast paths, guarded on `ne[0] % 4`,
  16-byte alignment, contiguous inner dim and `grid.y <= 65535`, keeping the HC16 `dst16` side-copy and
  `GGML_CUDA_NT_STORE` semantics.  `dsv4-hc.cu`: the same `float4` treatment for `dsv4_hc_pre_f32` (only on the
  `!x16 && !w16` branch, so the HC16 producer slot is untouched).
* **`0016`** -- `mmb.cu`: the **F32 `mmb_f32split` tile selection** for a small grid (below `nsm` workgroups 64x32,
  below `2*nsm` 64x64, else the 128x128 it always used -- `nsm` is the WGP count under HIP, so `2*nsm` is the CU
  count).  The 256-expert router GEMM (`ffn_moe_logits`, M=256, K=2048) launched 8 workgroups on 64 CUs at T=512.  It
  is in `0016` and not `0006` because `0016` is the last block that touches `mmb.cu` -- the same placement rule as the
  r445/r450 pool-lifetime repair.  `ggml-cuda.cu`: the `MOE_KQ_CENSUS` line gains `f16_glu`.
* **Value-neutrality of the four submitted hunks, as measured here** (they are the whole reason the re-cut could land
  as a default): one greedy text across the pre-r486 and re-cut builds at `MOE_KQ_F16` unset (`dfb2ddc7488d`) **and**
  at `=1` (`77a9714f8e55`, identical for `GLU=1` and `GLU=0`), and prefill-logits KLD **-0.000000 / 100.000 %** on
  Qwen4-35B-A3B UD-Q4_K_XL at 2 devices.  The tile/J-rule changes reorder nothing (`mmb_f32split` accumulates over K in
  the same order at every tile size; MMQ's J is a column tile), so they are bit-identical by construction, not by luck.
* **The value change is the f16 default itself**, and it is the direction that decided it: PPL 6.5028 -> 6.4835
  (wikitext, 40x512, same box), i.e. closer to f32, which is the documented character of the f16 kernel.  The release
  gate for it is therefore `gate-prefill-logits.sh --ab "GGML_CUDA_MOE_KQ_F16=0"` on a point that reaches the routed
  GEMM, not a text hash.
* **What did not transfer from the submission.**  Its headline **+20.7 % pp2048** is one row that moves three variables
  at once (`-ub 512 -> 768`, `-lzm auto -> off`, `GGML_CUDA_MOE_KQ_F16=1`).  Measured here at the delivery's own
  defaults: **+3.6 %** pp2048 from the tree as a whole with `MOE_KQ_F16=0`, **+8.4 %** with the new default on, the
  triple fusion alone worth +0.7 %.  Its `-sm tensor` rows also depend on `GGML_CUDA_AR_MODULE=1G`, which is not what
  the delivery runs by default.  `benchmarks/r494-moe-kq-f16-and-prefill-tiles.md`.
* **Gates**: `validate-set.sh`, the whole-set `all` build, `check-rung-file-sets.py`, `check-credit.sh`,
  `gate-prefill-logits.sh` (default point and the `--ab` arm), the MTP four-axis protocol and `llama-batched-bench
  -npl 1,4,8` (the f16 default moves the *verify* batch's routed GEMM, so it is a decode-side change too),
  `test-logits-width-probe RS=0`, `test-backend-ops` `MUL_MAT_ID` / `UNARY`, and the gfx1100/gfx1151 arms of the
  `nsm` rule (48/20 WGPs, where the threshold means something different).  `WORKLOG.md` 261212.003,
  `INVARIANTS.md` r494.

### 261212.001 amendment: the Windows WDDM single-GPU MoE expert cache (contributor PR #484, @zhq445078388), blocks `0001`, `0007`, `0008`

* **`0001`** -- the movable-boundary slab is armed **only** for a host-resident-expert model, and on Windows HIP arming it
  access-violates inside `amdhip64_7.dll` (`hipMemSetAccess() + 0x3F`, `0xC0000005`, 11.8 s into a host-offloaded load on
  the reporter's box).  `GGML_CUDA_SLAB` therefore defaults to **0 on Windows HIP** (`GGML_CUDA_SLAB=1` still overrides,
  and the init line says which arm ran); no other Windows configuration reaches the slab, so nothing else loses it.
* **`0007`** -- `ggml_hip_win_shared_mem_info()` becomes `ggml_hip_win_shared_mem_budget()`: the aperture `CommitLimit`
  sum it reported was a **wrapped** figure, because on WDDM 3.x the implicit system-memory aperture segment reports
  `CommitLimit == ~0ULL`, so the sum read `~100 %` of physical RAM minus one byte (measured 8190 + 56710 MiB on a 64 GiB
  box; 68 883 MiB on an Intel iGPU, above `TotalPhys`).  The query a pinned host pool is actually charged against is the
  segment group's `AvailableForReservation`, so the function now asks
  `D3DKMTQueryVideoMemoryInfo(D3DKMT_MEMORY_SEGMENT_GROUP_NON_LOCAL)` (gdi32, resolved at run time like the statistics
  call, nothing new linked) for budget / reservation / shared use, keeps the segment walk for the all-process RESIDENT
  figure and as a pre-WDDM-2.0 fallback, and guards the `~0ULL` sentinels on the new figures (the same class of bug one
  layer down).
* **`0008`** -- the auto-sized pinned host pool is clamped to `MOE_HOST_POOL_WIN32_SHM_PCT` (default **70 %**, `0`
  disables) of `(AvailableForReservation - shared use)`.  On WDDM a `hipHostMalloc` past that reservation does not fail
  cleanly for `g_pinned_off` to latch: it stalls ~19 s and trips a GPU TDR (`hipErrorLaunchFailure`, current device -1),
  poisoning the context.  The reporter's knife-edge sweep (a 64 GiB box, `AvailableForReservation` 24002 MiB) passed at
  22.15 GiB of shared use and TDR'd at 22.26 GiB, with ~1.95 GiB of ROCm pinned-cache/ring overhead beyond the pool
  itself, which is why 70 % (≈18.1 GiB peak) and not a value near the cliff.  An explicit budget (`-lme N`,
  `MOE_HOST_POOL_MIB=N`) is still honoured in full and gets one WARN naming the figure it must stay under;
  `MOE_HOST_POOL_RAM_PCT=0` disables this cap with the ceiling it hangs off and WARNs once.  The exit census prints the
  group's budget / available-for-reservation / shared-use figures instead of the wrapped aperture sum.
* No gate can see this class here (`AGENTS.md`, the platform-guard row): the whole change is inside
  `#if defined(_WIN32) && defined(GGML_USE_HIP)`, and both preprocessor passes are byte-equal apart from `__LINE__`.  The
  owed work was `validate-set.sh`, the whole-set `all` build, and the contributor's own WDDM arms, which are theirs
  (`INVARIANTS.md` r493).  `ENVIRONMENT.md` §1.2.1 (`MOE_HOST_POOL_WIN32_SHM_PCT`), `DIAGNOSTIC.md` §1.3 (the slab's
  Windows default), `WORKLOG.md` 261212.001.

### 261211.017 amendment: `--cache-ram` now bounds what the prompt cache RESERVES (issue #482, `0016`)

* **`0016`** -- `server_prompt_cache`'s spare pool (`LLAMA_SERVER_CACHE_REUSE`, block `0016`'s own) reused a restored or
  evicted state's buffer for the next save by **resizing it down**, and a `std::vector` resized down keeps its
  CAPACITY.  The `--cache-ram` limit was enforced on `size()` -- the LENGTHS -- and `recycle()`'s own cap summed the
  states' lengths against the pool's capacities, so a 35 MiB state could live in the multi-GiB buffer a
  ~195k-token context left behind and the cache could reserve a multiple of its limit (the reporter's numbers:
  two ~195k-token slots, `--cache-ram 24576`, **32.3 GiB of anonymous memory in 36 large mmap'd regions**, all
  carrying `take()`'s `hg` flag, then OOM).
* The change: `server_prompt_data::capacity()`, `server_prompt_cache_state::capacity()` and
  `server_prompt_cache::{capacity, spare_size, reserved}` account the **reserved** bytes; the make-room loop in
  `alloc()`, `recycle()`'s trim and `update()` are all enforced on `reserved()` (the states **and** the pool), while
  the per-token estimate stays on `size()` because it is about tokens; `take()` hands out a spare only when its
  capacity is at most **2x** the state it will hold (the pool exists for the next state of the SAME size, so that
  keeps all the reuse `LLAMA_SERVER_CACHE_HUGEPAGE`/`CACHE_REUSE` were measured for) and trims the pool rather than
  evicting a cached state when a fresh buffer needs room; and `recycle()` no longer counts a buffer twice -- it used
  to run while the entry was still in `states`, which made the pool drop big buffers it could have kept (the reason
  the pre-fix pinning was bounded on the box's test shape).
* The census, at `-lv 4`: `cache footprint: X MiB reserved = Y MiB in N state(s) + Z MiB spare in M buffer(s), limit
  L MiB` plus a per-entry `S MiB of state, R MiB reserved`.  **Nothing showed the cache before**, at any verbosity,
  which is why the understatement went unseen.
* Gate **62** `scripts/gate-cache-ram.sh` (three arms: `limit`, `evict`, the `LLAMA_SERVER_CACHE_REUSE=0`
  reference).  No new variable; `LLAMA_SERVER_CACHE_REUSE`'s `0` is still the arm that makes `size()` equal the
  resident bytes.  Byte-identical single-slot response text against the r487 build; `INVARIANTS.md` r488,
  `WORKLOG.md` 261211.017, `MANIFESTS.md` gate 62.

### 261211.016 amendment: the fused router's gating-weight sum matches `sum_rows`' sequential tree (`0006`)

* **`0006`** — `topk-moe.cu`'s gating-weight normalization summed the selected weights with a warp butterfly where the
  unfused chain's `sum_rows` takes `reduce_rows_f32_short` at `n_expert_used <= 8` (`CUDA_REDUCE_ROWS_SHORT_NCOLS`),
  i.e. a SEQUENTIAL `sum = 0; for i: sum += x[i]`.  The trees differ, so `wt_sum` -- and with it every normalized
  gating weight -- was ~1 ULP off, and a router near-tie turns a ULP into a DIFFERENT EXPERT: 12 top-1 flips in 255
  scored tokens on the fusion gate's own shape.  The kernel now reads each selection's weight out of its lane in
  selection order (`ggml_cuda_shfl`) and accumulates sequentially (block `0006`, no new env var, no new switch).
  Measured: `scripts/gate-fusion-alias-copy.sh` A.2 **0.002778 / 95.276 % -> 0.000040 / 100.000 %** at the unchanged
  r340 limits, with the fold still firing (0 routed `ARGSORT` dispatches vs 40 off) and no measurable cost
  (pp512 5918-5962 vs 5921-5936, tg128 124.10-124.53 vs 124.14-124.39, both builds same session, `-ncmoe 0`).  At
  9..32 used experts nothing changed: the chain's `reduce_rows_f32` IS a 32-lane butterfly with zeros above
  `n_expert_used`, which is what the kernel already did.  A greedy text on a fused-router MoE model MOVES with this
  class of fix (`-n 256`, temp 0, Qwen3.6-35B-A3B: two token sequences of the same answer), so a moved MoE anchor is a
  re-record with a `WORKLOG.md` note.  `TODO` #464 closed, `INVARIANTS.md` r487, `WORKLOG.md` 261211.016.

### 261211.011 amendment: the seqpar split-mode predicate (`0010`), three `-of` tag rows (`0014`), and the norm+rope ladder NOT landed (`0007` documented only)

* **`0010`** — `qwen4exp_seqpar_enabled()`'s split-mode test is `llm_split_mode_is_tensor_like(model.split_mode())`
  (`src/llama-impl.h`), not `!= LLAMA_SPLIT_MODE_TENSOR`, so block `0300`'s `-sm relaxed-tensor` — which places the
  weights identically — runs the sequence-parallel prefill instead of declining with a census line.  Measured: mean KLD
  **0.000000** / same-top-p **100.000 %** against the `-sm tensor` arm with the feature state fixed, same greedy text,
  census engaged on both (`INVARIANTS.md` r485 item 1-2; `TODO` #410 retired).
* **`0014`** — the `-of` table (`common_optional_features()`, which this layer owns) gains three rows:
  `ar-p2p`, `rdna35-single-token-fuse` and `fa-kq-blocks-reuse`, each carrying the census its grading needs
  (`INVARIANTS.md` r485 item 4).  `GGML_CUDA_AR_P2P_LARGE` was deliberately **not** tagged (silent, bit-identical, and
  its two-phase copy-engine arm was unreachable), and `ENVIRONMENT.md` §4.1 now carries the "why it is not a tag" table
  that closes the migration question the other way (`TODO` #363 retired).
* **`0007`** — **no change**: the block-size ladder for the fused `RMS_NORM + MUL + ROPE` kernel was implemented and
  measured (`test-backend-ops perf -o RMS_NORM_MUL_ROPE`, gfx1201 **and** gfx1151) and reads a wash at every shape the
  ladder changes, so the 256-lane launch stays.  `benchmarks/2026-12-11-norm-rope-block-width.md`, `TODO` #417 retired.
  This note exists so a later re-base does not "restore" the ladder as an unmeasured port.

### 261208.015 amendment: `nvcc` portability (issue #451), blocks `0001`, `0004`, `0006`, `0007`, `0010`

Two construct classes that are wrong for **any** second compiler, not just for an NVIDIA card.  Both backend targets
glob `ggml/src/ggml-cuda/`, and `GGML_USE_HIP` is set per backend target, so in a hybrid HIP+CUDA tree `nvcc` compiles
this backend and takes the non-HIP branch of every guard.

* **`0001`** -- `GGML_CUDA_NT_LOAD(p)` / `GGML_CUDA_NT_STORE(v, p)` in `common.cuh` replace the bare
  `__builtin_nontemporal_{load,store}`: the builtin under `#if defined(__clang__)` (HIP, MUSA, clang-CUDA, i.e.
  bit-identical to the old code), a plain access otherwise.  The hint is a cache policy and never a value.
* **`0006` / `0007` / `0010`** -- the 22 raw load and 3 raw store sites go through that pair (`mmvq-moe.cu`,
  `topk-moe.cu`, `moe-weighted-reduction.cu`, `concat.cu`, `dsv4-hc.cu`, `hc-mix.cu`).  Their `moe_nt_f4`
  `ext_vector_type` and the other clang vector/WMMA constructs are NOT touched: those TUs still stop an `nvcc` build,
  `TODO` #460.
* **`0004`** -- `fattn-tile.cuh`'s `static_assert(cpy_el == GGML_CUDA_FA_Q8_CHUNK)` is now conditional on
  `defined(GGML_USE_HIP) || (defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= GGML_CUDA_CC_VOLTA)`.  It was a
  **non-dependent** decision fed by `ggml_cuda_get_max_cpy_bytes()`, which reads `__CUDA_ARCH__`: undefined in a
  compiler's host pass, so a good `sm_86` build was rejected there, and a clang-CUDA one would be too.  HIP still
  asserts (unchanged code path); see `INVARIANTS.md` 261208.015.

No AMD code moved: the seven touched TUs preprocess to identical token streams for the HIP configuration (apart from
`__LINE__`), the whole-set build is green, and the coherence arm reads `220 chars sha=6ff72e08d38b` before and after.
`WORKLOG.md` 261208.015 has the measurements.

### 261209.001 amendment: the no-RCCL build, and the indexer chain (issue #459, contributor PR #458), blocks `0001`, `0004`, `0007`, `0010`, `0012`, `0016`

**Issue #459: a HIP build without RCCL did not compile.**  `ggml_cuda_comm_rank_set_device()` was DEFINED inside
`#ifdef GGML_USE_NCCL` (`ggml-cuda.cu`, this set's mixed-architecture comm work) while unguarded code called it, and
`ggml_backend_cuda_comm_nccl_probe()` used `nccl*` and `comms` with no guard of its own.  `-DGGML_HIP_RCCL=OFF` is the
CMake option's DEFAULT and RCCL does not exist on Windows, so from r454 to r461 every such build stopped in that TU
with 14 errors — a definition behind a guard its caller is not behind, the class issue #5 fixed for
`ggml_backend_cuda_comm_try_allreduce_nccl` and issue #353 taught at link time.  `0016` now places the helper above the
`#ifdef` (it calls only `cudaSetDevice`) and wraps the probe's body with an `#else` that returns false, so the call
sites stay unguarded; a RCCL build preprocesses to the same token stream.

**PR #458 (`@zhq445078388`, the same contributor as #457): `TODO` #458 and `TODO` #459, both closed.**
`indexer-score.cu` (`0010`) takes `rope.cu`'s `#pragma clang fp contract(off)` in the IMROPE rotation of
`indexer_score_kernel` and `indexer_fill_kernel` and inside `indexer_score_rope_yarn()`, plus that function's missing
YaRN term `mscale *= 1.0f + 0.1f*logf(1.0f/freq_scale)`.  Clang was contracting `x0*cos - x1*sin` / `x0*sin + x1*cos`
into FMA where `ggml_rope_multi` does not, and the fused score and the derived-pool fill therefore sat 1 ULP off the
per-op chain — across the QSA layers' hard `top_k` that flipped borderline blocks and, for the opt-in prefill pool,
measured +0.0040 / +0.0055 / +0.0061 mean KLD.  The same block gains the `INDEXER_FILL` CPU reference
(`ggml_compute_forward_indexer_fill` in `ggml-cpu`) and the op cases that measure the claim, and `0004` + `0007` give
`FLASH_ATTN_QSA` natural contiguous `[D, n_head_kv, n_kv, 1]` K/V views attached straight to
`ggml_flash_attn_qsa_set_packed()` for F16/BF16/Q8_0 (no `BF16 -> F32 -> F16` cast), so the fused pack kernels have an
oracle, plus packed `Q8_0` cases at GQA 12 and 8.  The struct's `build_graph()` hunk lands in `0007` (which defines the
struct) and the case list in `0004` (which owns those lines) — the layer rule in practice, not a file split.

**`0012`: a comment only.**  The `LLAMA_QSA_PREFILL_POOL` arm's default-off note said the fill kernel is not the
chain's numbers.  It is now, and the note says what the switch is for instead.

**Housekeeping (`0001`, `0004`): no rung carries a conflict marker any more.**  Two lines a merge left behind —
`||||||| constructed fake ancestor` in `ggml-cpu.cpp` from `0001` to `0011`, and `||||||| base` in
`tests/test-backend-ops.cpp` from `0004` to `0006` — are removed from the blocks that introduced them, and the block
that used to delete them loses that hunk.  The final tree is unchanged by this (`git diff` of the two tips is empty),
and `validate-set.sh`'s per-rung conflict-marker scan is the instrument that should have caught it.

`WORKLOG.md` 261209.001 has the measurements: 22/22 and 22/22 `INDEXER_FILL` (ROCm and CPU, every `vs_chain` case
`err = 0`), 33/33 `FLASH_ATTN_QSA` and 25/25 with the qsa3 arms skipped, the prefill pool's KLD now `-0.000000` /
`100.000 %` at f16 AND q8_0, and prefill logits `0.000000` / `100.000 %` against the r461 tree on Qwen4-35B-A3B.

---


### 261210.001 amendment: the mixed-split boundary promoted (issue #453, `archive/work/mixed-split-boundary/`), blocks `0001`, `0016`

Eight changes that only a box with **two architectures in two per-arch libraries** -- or, for the last one, a
host-expert MoE on a two-card pair -- can see, cut into the two layers that own them.  The mapping is the restructure's own rule (`archive/work/patch-restructure/LAYER-MAP.md` §1: R1 code
closure, R2 the seam rule with the call line arriving in the owner's block), not a naming taste: `0001` carries what
identifies a library (its buffer type, its arch probe, its loader order), and `0016` carries everything whose premise
is *another library's* buffer or another library's rank.

| change | block | what it fixed, measured on `radix` (gfx1201 + gfx1100, `-ts 1/1` unless said) |
|---|---|---|
| a device buffer type is named after the DEVICE | `0001` | two libraries both named theirs `ROCm0`, and upstream keys its K/V memory maps by buft name: `-sm layer` 2004 splits -> 48, 5.65 GiB -> 376 MiB of compute buffer, pp2048 658.66 -> 1298.88, tg256 14.85 -> 27.93 |
| the arch-probe line names every visible architecture, on stderr | `0001` | the line printed `arches.front()` and was compiled out of every Release build (`!silent`), so "which architecture's kernels am I running" was unanswerable from a user's log |
| `ggml_backend_comm_rank_stream`: a foreign rank's OWN compute stream | `0016` | a collective served from another library was ordered by an event pair per call: **0 brackets** now, and a 27B Q5_K_M pair reads tg256 48.59 -> 49.39 against a fat library's 49.38 |
| `ggml_backend_cuda_buffer_cpy_tensor` accepts ANOTHER library's buffer | `0016` | it was declined by a per-library function-pointer identity, so every cross-library scheduler copy took base's synchronous host bounce (drain + D2H + H2D) — 480 per prefill pass: MoE tensor prefill 3472 -> 5000 (one library 7018), `-sm layer` prefill 4697 -> 5194 |
| the `ce` 2-rank single-exchange form moves into the shared collective core | `0016` | the module could not use the delivery's fast arm, so a mixed all-reduce ran the peer-pulled pipeline: dense 27B pp2048 1934.82 -> 2002.38 (one library 2011.82), MoE pp8192 4709.59 -> 5137.36 (5164.39) |
| the module DECLINES a rank it has no code object for | `0016` | `invalid kernel file` + `ggml_abort()` (issue #453's report) became a WARN naming the architecture and the list it carries, `transport=mixedce`, exit 0 |
| the module serves the sequence-parallel SLICE forms (ABI **2**) | `0016` | seqpar fell back to "all-reduce + local slice" and per-pair copies: one library 7041.56 t/s at pp2048 against a mixed pair 5064.42 (**-28 %**), and seqpar COST 16 % where it GAINS 17 % inside one library — **6505..6518 against 6500..6536** with the serve |
| the RCCL ring becomes a **3+-rank** arm for host-resident experts | `0016` | on a 2-card pair the ring is **-13.8 % / -8.4 %** behind the copy engine (pp2048 4176 vs 4847, pp8192 3818 vs 4167), and with the SECOND physical card as device 0 it does not come up at all: the run stops at model load and **wedges both cards** (`reset-amd-gpus` needed).  Two ranks now take the copy engine -- host-expert pp2048 4929 -> **5814**, +18 % -- the ring keeps the 3-device shape it was chosen on, and `GGML_CUDA_ALLREDUCE=hybrid`/`nccl` still asks for it explicitly |

**Why the copy fix is in `0016` and not `0001`.**  Its whole premise is *another library's* buffer, which is the
multi-library boundary `0016` owns, and its hunk calls `ggml_cuda_ordinal_of_bus_id`, which is defined **with the comm
layer**.  Landing it in `0001` would break R1 and buy a `patches/BLOCK-CLOSURE-ALLOW.tsv` row for a misplaced hunk;
`check-block-closure.py` reads **10**, unchanged from r466.

**The parity table of record (r467, both cards in their tuned DPM state, interleaved, mixed against one fat-DL
library).**  A ratio is the measurement; an absolute rate is not comparable across sessions (`INVARIANTS.md` r464).
MoE = Qwen4-35B-A3B Q8_0 fully resident (`-ncmoe 0 -lzm off`), dense = Qwen3.8-27B Q5_K_M.

| MoE 35B-A3B Q8_0 resident, `-sm tensor` pp2048, **seqpar on** | 7036.41 | 7063.45 | **-0.38 %** |
| the same, seqpar off (`LLAMA_SEQPAR=0`) | 5983.16 | 5994.49 | **-0.19 %** |
| the same, pp8192, seqpar on | 5933.41 | 5966.04 | **-0.55 %** |
| the same, pp8192, seqpar off | 5139.05 | 5163.57 | **-0.47 %** |
| the same, `tg128` (decode) | 123.42 | 123.28 | **+0.11 %** |
| the same, `-sm layer` pp2048 | 5087.22 | 5306.65 | **-4.14 %** |
| the same, `-sm layer` `tg128` | 87.88 | 96.09 | **-8.54 %** |
| the same, **host experts** (`-ncmoe 39`, seqpar off) pp2048 | 5817.47 | 5827.67 | **-0.18 %** |
| the same, host experts, pp8192 | 5196.08 | 5015.94 | **+3.59 %** |
| dense 27B Q5_K_M, pp2048 | 1989.72 | 1999.55 | **-0.49 %** |
| dense 27B Q5_K_M, `tg256` | 49.04 | 48.98 | **+0.12 %** |

Every tensor-split row and the dense pair are inside the run-to-run band, the host-expert rows are at parity or
ahead (they gain from the ring no longer being selected on two ranks, `261210.003`), and **the two `-sm layer` rows
are this release's correction to the campaign's §9.15 claim**: that gap is real and is 4-12 % depending on the run,
not 1.4 % — it reproduces on the r463 tree with the same fixes, survives every switch that was tried, and does not
move when the partition is forced identical (`INVARIANTS.md` r467, `WORKLOG.md` 261210.002).

**Gates.**  `scripts/gate-arch-variants.sh` (arms 2/6/7/8/10 PASS, 1/3/4/5/9 SKIP with their premise named, 0 FAIL), `scripts/gate-module-decline.sh` (GOOD/DEGRADED/RESTORE,
1534 collectives served, the degraded module refused by name and the run completing), `gate-module-bytes.sh` (the
module's own ABI on the pair: 1 048 576 elements of the single-exchange form and 65 536 of the pipeline form, ranks
byte-identical, every element an exact documented rounding, `module: ABI 2, arches 'gfx1201,gfx1100'`),
`scripts/gate-prefill-logits.sh` on the mixed `-sm tensor` point (mean KLD **0.000556**, same-top-p **99.039 %**,
against a base recorded with `GGML_CUDA_AR_MIXED_CE=0` — i.e. the module's wire against the fallback, so "the wire
changed nothing" is measured and not asserted), `scripts/check-gpu-faults.sh` clean, `scripts/check-shlib-symbols.sh`
33/33 on the `all` build, `validate-set.sh` green (tree `0cba82e51`), `check-rung-file-sets.py` **0 unexplained** (both
touched rungs and the whole set), `check-credit.sh` clean.

**Credit** (`CONTRIBUTORS.md`).  @slavap reported issue #453: the module's `invalid kernel file` +
`ggml_abort()` on a rank set that includes an architecture the module was not built for, and the arch list read
out of the published r463 image that localised the image defect to the generic `.so` copy.  The module's arch
answer and its init-time decline (block `0016`) carry `Reported-by: slavap`.  @kapitalmouse reported, on their
own 7900 XTX + 9070 XT mixed pair, that `BUILDING.md`'s shape-B recipe hardcodes the module's architecture list
instead of taking the reader's cards -- the documentation defect behind the same class, and the reason every
list in that file now comes from one `ARCHES` line -- and their mixed-pair reports (issue #453, and issue #363's
mixed RDNA3+RDNA4 server before it) are the second configuration these changes are judged against.  seqpar is
@briansp2020's (block `0010`) and is already credited there.

**What was not constructible on `radix`, and how r468 closed the part that was.**  A 3+-rank MIXED set needs a third
served device, so it stays unmeasured; the homogeneous `GGML_CUDA_AR_MODULE=force` arm (two and three devices of
ONE architecture) was graded on `soar` at r468 and is what found the module's slow multi-rank all-reduce -- see the
*r468 amendment* at the end of block `0016`.  The 7900 XTX left `radix` with the campaign, so the mixed numbers
recorded here are the ones this fleet will have.

**r468 (issue #453, comment 7585522716): the module's all-reduce is the copy-engine shape at EVERY rank count, and
the image's module guard now runs on the file that ships.**  Two defects, one code and one container.

*The code.*  `ggml_multi_ar_allreduce` served `ggml_cuda_ar_allreduce_raw` -- the fused pipeline -- for three or more
ranks: it had the 2-rank copy-engine single-exchange form (`TODO` #461) and nothing between that and the pipeline,
because the delivery's multi-rank copy-engine arm lives in `ggml-cuda.cu` and the module cannot compile that file.
The pipeline at `n` ranks pulls every peer's whole tensor (`(n-1)x` the data against the copy-engine shape's
`2(n-1)/n`), so a three-rank set ran its prefill on the slowest all-reduce the delivery has: 3 x R9700,
`-sm tensor -ts 1/1/1`, pp2048 -- dense 27B **1581** against the delivery's arm's **1941** (-18.4 %), 35B-A3B MoE
**6173** against **7865** (-21.5 %), decode at parity.  The form now lives in the shared core as
`ggml_cuda_ar_ce_multi_raw` / `ggml_cuda_ar_ce_multi_applies` (`allreduce-hip.cu`, the caller's scratch, raw
pointers -- the `#461` pattern), the module grows its own `tmp1`/`tmp2` regions and event pairs (`multi-ar.cu`), and
`ggml_cuda_ar_ce_scratch` gained those fields.  `GGML_CUDA_AR_CE_SINGLE=0` governs BOTH copy-engine forms, so it
still means "serve this call your own way" at every rank count.  At three ranks the module now reads within **0.6 %**
of the delivery's own arm on every shape this fleet can build (dense 27B 1932 vs 1941, 35B-A3B MoE 7818 vs 7865,
Qwen4-35B-A3B Q8_0 5919 vs 5925), decode 0 %, same greedy text at 2 and 3 devices, and **mean KLD 0.000000 /
same-top-p 100 %** between the two arms (`gate-prefill-logits.sh --device 0,1,2 --sm tensor
--ab "GGML_CUDA_AR_MODULE=force"`).  The teardown names the form (`the N-rank copy-engine all-reduce ran: N call(s)`)
and `-lv 4` prints `copy-engine N-rank arm -- reduce-scatter then all-gather`.  A 4-rank arm is owed: this fleet has
three cards (`TODO` #467).

*The container.*  The r467 image shipped a `gfx1030`-only module again.  The r467 guard reads
`/app/lib/libggml-multi-ar.so` in the BUILD stage and passed; the `full` stage's `COPY --from=build /app/full /app`
then landed a module AFTER it, because `/app/full` was filled with `cp build/bin/*` and the first architecture's
build directory is a full build with its own one-architecture module.  `/app/full` no longer carries a module, and
`.devops/check-module-arches.sh` runs in three stages -- build, `base` after `COPY --from=build /app/lib/`, `full`
after ITS `COPY` -- so the guard reads the file each stage ships.  The image also states its list in the
`io.github.stew675.rdna-boosts.arches` label, and `scripts/build-containers.sh --verify-only` now reads the published
module out of the image and grades it (r467's six tags resolved perfectly while the module carried one of the
eleven architectures), while `--check-module` builds and grades the eleven-arch module with no image build (~10 s
warm).  Delivery-level files, so no block carries them.

### 261209.009 amendment: the Windows WDDM `-sm tensor` all-reduce deadlock (contributor PR #465, @zhq445078388), blocks `0000`, `0002`, `0007`

**The defect.**  On Windows WDDM a 2-device `-sm tensor` run deadlocked in the internal spin-wait all-reduce on
prompts as short as 33 tokens, and the 20 s hard cap surfaced as `unspecified launch failure` / a WDDM TDR.  WDDM
holds a rank's kernel launches in a per-device host command buffer until it fills or is queried, and
`ggml_backend_meta_synchronize` blocks on rank 0 first: rank 0 spins at its barrier while rank 1's matching launches
still sit on the host.  The same shape recurs inside one graph when a multi-chunk AR queues one spin kernel per rank
per chunk, which a raised `GGML_CUDA_AR_COPY_THRESHOLD` and every 3+ device set reach.

**The fix, and why it is only three call sites.**  The comm interface gains an OPTIONAL `ggml_backend_comm_flush`
proc (`0000`: `ggml_backend_comm_flush_t` plus the Meta backend's field, lookup and two call sites -- graph end and
the top of its synchronise loop).  The HIP backend answers it with one non-blocking `hipStreamQuery` per rank
(`0007`: `ggml_backend_cuda_comm_flush` and its registry entry), and the chunked AR path queues every rank at the end
of a multi-chunk AR (`0002`).  A backend that does not register the proc resolves it to null, so every platform but
Windows HIP executes the two null checks and nothing else, and a mixed-architecture rank set has no internal pipeline
(`ar_pipeline == nullptr`), so the flush returns before it touches a rank.

**Measured here (gfx1201, 2x/3x R9700, Qwen3.8-27B Q4_K_M, `prose-rdna-boosts.txt`).**  Linux is bit-identical to
r465: 312 chars `b7d3240392d5` on 2-device `-sm tensor`, 311 chars `296683964c94` on 3-device `-sm tensor` (the
chunked path's arm) and 322 chars `be1638008544` on 2-device `-sm layer` (`-n 64`, `--temp 0 --seed 42`).  The
Windows arms are the contributor's: 2x R9700 gfx1201, a 2x2 `amdhip64_7.dll` cross-swap (both runtimes fail on r462
and both pass on r114, so it is neither the ROCm line nor the driver), a release bisection, then 0 internal-AR
warnings and 4/4 greedy `sha256` parity against a pure copy-engine reference at 61.5K, 1 GiB-chunked 128K/256K/1M
prefill, and the `draft-mtp` verify arm that used to hang.  Their runtime was r462 plus a 1:1 adaptation of the two
stream expressions to this tree's `p->compute[i]`; this box has no Windows host, so the WDDM arms are their
measurement and the neutrality arms above are ours.

**Gates** `scripts/gate-prefill-logits.sh` (a comm-path change must be bit-identical) and the coherence arms above,
then `check-windows-portability.sh`, `check-shlib-symbols.sh`, `test-backend-ops`, `gate-optional-build.sh` (both
optional trees re-cut on the new default tree) and `validate-set.sh`.  `WORKLOG.md` 261209.009.

### 261210.017 amendment: the expert cache may only remap a table whose type the routed MMVQ kernel serves (issue #471), blocks `0008`, `0012`

**The defect.**  The cache's slot remap hands the routed op an id space of `0 .. slots-1` (arena slots) plus a
**cold** space `slots + e` (an expert with no slot, read in place from the pinned master / pool).  That cold seam is
implemented by exactly one kernel - the routed-expert MMVQ (`mmvq-moe.cu`) - and `moe-expert-cache.h` says so in its
band paragraph.  Every other kernel the routed `MUL_MAT_ID` can dispatch to (MMVF, MMB, MMQ, and the sorted
per-expert fallback) indexes the compact arena with whatever id it is handed, so a cold id there reads **past** the
arena: silent garbage, no fault.  The cache nevertheless took over any host expert table, including one whose type
is not quantized at all.

**What surfaced it.**  Unsloth's "UD" quants keep the **last layer at higher precision**: `gemma-4-26B-A4B-it`
UD-Q8_K_XL carries 8 BF16 tensors in `blk.29` (`ffn_gate_up_exps`, `ffn_down_exps`, the dense four, 2 attention
projections) where the plain Q8_0 file of the same snapshot carries Q8_0.  So 2 of its 60 expert tables are BF16,
the cache sized 44 slots/table from the 8192 MiB budget, and the two BF16 tables were served through a remap whose
cold ids no kernel could resolve.  The plain Q8_0 file - same tensor names, same shapes, same per-expert bytes, no
BF16 - is coherent on the same build and config.

**The fix: a table's type decides whether the remap may serve it, and a non-servable table is IDENTITY or UNCACHED.**
`0008` carries the predicate (`moe_cache_type_remap_servable`, kept identical to `mmvq-moe.cu`'s
`GGML_CUDA_MMVQ_MOE_INSTANTIATE` list), the `table_t::need_full` latch set at both registration sites with its own
census line, the placement (`layer_slots` pins such a layer at its FULL count, the alloc descent drops it to 0 slots
instead of halving it, and the identity mirror bypasses `heat_seed_above_floor`, which is a placement preference and
not an option here), and the three guards (the eager hook declines before it makes the take-over promise, the device
remap refuses the table, and `moe_cache_get_table` refuses anything but identity as the final backstop).  Identity is
safe for **any** type: the redirect only moves `src0.data`, and a byte-for-byte mirror is indexed by the raw routing
ids.

`0012` carries the one hunk that belongs to its own text: the per-device budget block, where a type-pinned table's
full mirror is held back from the uniform `slots = budget / per_expert_bytes` arithmetic (an over-committed plan
spends the alloc descent on tables that would otherwise fit).

**Measured (gfx1201 + gfx1100, `--fit off`, `--cpu-moe -lme mirror`, `MOE_EXPERT_CACHE_MIB=8192`).**  Six
configurations that failed on r473 (`--cpu-moe`, `-ncmoe 4/6/8`, a 2048 MiB arena, `GGML_MOE_DEVREMAP=0`) now read
the **same** greedy text as the all-in-VRAM reference (one sha, `1335522b02d7`), and the mechanism is visible in the
census: the two BF16 tables are `FULLY RESIDENT (128/128 slots): identity fast path ON` while the 58 Q8_0 tables keep
`38 slots/table` and `takeover=696`, `colds=447` (the quantized cold path, unchanged and correct).  For an
all-quantized file the change is **inert**: the pre/post census of the Q8_0 model is identical to the digit (45
slots, `takeover=716`, `colds=238`, same text).  Decode on the reporter's card, `-ncmoe 30`: UD 35.5 t/s against 37.5
pre-fix (which read garbage) and 37.1 for the all-Q8_0 control, i.e. the pin costs ~4 % against a coherent model and
~4.3x against the cache-off 8.2 t/s.

**Gates** `gate-host-pool.sh` (both `GGML_MOE_DEVREMAP` arms), `gate-moe-promise.sh` (the guards move where a promise
is made), `gate-uma-experts.sh` (the same sizing function serves the GTT tier), `gate-prefill-logits.sh`,
`gate-optional-build.sh`, `validate-set.sh` and the rung reconciliation.  `WORKLOG.md` 261210.017, `INVARIANTS.md` r474.

### What the layer column means (`F0`-`F7`)

A **layer** here is a **dependency rank**, not a subsystem grouping: layer `F(k)` may reference only `F(0..k-1)`,
and the rule is mechanical — *no block may reference a symbol, header, struct field, `#define`, CLI option or
environment variable that a LATER block introduces* (`scripts/check-block-closure.py`; the r383 set reads 0).  That
one property is what makes a block independently applicable and independently testable, and it is what keeps a rung's
gates from being vacuous.  The model, with the measured reasoning, is
[`../archive/work/patch-restructure/FOUNDATIONS.md`](../archive/work/patch-restructure/FOUNDATIONS.md).

**`F` stands for Foundation, not Layer.**  The model is a *stack of foundations*: the rule is written
"`F(k)` may reference only `F(0..k-1)`", and the letter is meant to say what a position in the stack *is* — a
foundation something else is built on — rather than what ordinal it happens to have.  (`L0`-`L7` would say the same
numbers and nothing else; every measurement, table and tool in the re-cut is written in `F`, so renaming would cost
a full cross-reference sweep for no gain in meaning.)

| layer | what it owns | blocks |
|---|---|---|
| **F0** | **ggml core plumbing**: the iface slots upstream does not have (stage/gather hooks, the `moe_cache_*` hook family, the `graph_optimize` parameter block), the split-axis vocabulary, the shared `#define`s, the allocator's dependency surface, and the cross-backend consistency rules.  Deliberately small and boring, so no later layer has to reach into upstream's core files. | `0000` |
| **F1** | **CUDA backend scaffolding**: the delivery's `ggml_cuda_context` additions, `common.cuh`'s helpers, the pool/slab/arena (upstream has no equivalent — everything calls *down* into it), graph capture/replay, the staging transport, and the single dispatcher extension point. | `0001`, `0002` |
| **F2** | **quantize and dispatch API**: the `quantize` surface (`type_src1`, `n_chunks`, the GLU quantizers) and the **signatures** of mmq/mmvq/mmvf — signatures here, kernels in F3. | `0003` |
| **F3** | **kernel families** — where almost all the code lives, because kernels are the product.  One family per TU set, no cross-family calls, only downward into F1/F2. | `0004`-`0010` |
| **F4** | **the fusion extension**: the ordering TU, the dispatcher's own matchers and the fusion kill switches, plus the anchor lines in upstream's fusion file.  Arms only — no kernels (they are F3), no new mechanism. | `0011` |
| **F5** | **model / loader / graph / context**: the seams in `llama-model*`, `llama-graph*`, `llama-context*`, the cparams and the loader — one registration line plus one handler call, handler in a delivery TU.  The worst contention in the set. | `0012`, `0013` (`F5/F6`) |
| **F6** | **runtime features**: streamed KV, the UMA GTT expert store / `-lme` budget, the server, the speculator, and the CLI/args surface. | `0013`-`0017` |
| **F7** | **docs and env catalogues**: `ENVIRONMENT.md`/`DIAGNOSTIC.md` and the three **generated** tool docs. | `0017` (`F6/F7`) |

Read down the column as "how low can this code sit": a change belongs in the lowest layer that can own it, so that
the code above it never has to move again on a re-base.

---

## The r444 re-cut: where the carry's resolved deltas landed

A re-base carries upstream's commits as a **carry chain** and then re-cuts the set from `patches/` at the new base
(`archive/work/upstream-rebase-261206/PROCEDURE.md` §6).  A resolution on the carry chain produces lines no block patch could
have carried -- upstream restructured the file a block owns, or a hop fixed a delivery defect in the union -- so the
re-cut folds each of them back into a block.  The rule used (and the reason the set still applies): the delta goes to
the **last block that touches the file**, except where the campaign's hand-off named a block.  The acceptance test is
not a reading, it is the tree: `git rev-parse rebase-261206/set^{tree}` must equal the carry tree
`e5fa872a44c51f31a72335d5a87df11602a5a4a1` (it does).

| delta (where it came from) | file | block |
|---|---|---|
| the two Qwen4 dense/MTP adaptations (`0301` retires, D201) | `src/models/qwen4exp.cpp` | `0010` (the block whose label owns the file) |
| the fully-masked-group FA bitmap gated on `mask->ne[2] == 1` (HOP-6, `TODO` #448) | `ggml/src/ggml-cuda/fattn-common.cuh` | `0004` (the FA layer) |
| the mask-less many-query WMMA **correctness** cases (`nb = 256` at `hsk = 72/40/80`, the `TODO` #446 arm — it is what found the RDNA3 head-40/72 defect, `DECISIONS.md` D209) | `tests/test-backend-ops.cpp` | `0004` (the FA layer: an FA op-matrix case belongs to the block that owns the FA family, and the file may gain a hunk there) |
| `test_flash_attn_ext`'s parameter positions restored, the delivery's trio appended (HOP-6, T-6) | `tests/test-backend-ops.cpp` | `0007` (the block that carries the FA test cases — +966 lines there) |
| upstream's batch contiguous-concat slices kept *beside* the delivery's transposed kernel, in the delivery's order | `ggml/src/ggml-cuda/concat.cu` | `0007` (the small kernels: concat) |
| the HC16 producer slot on upstream's strided-dst unary (HOP-3, T-74) | `ggml/src/ggml-cuda/unary.cu` | `0007` (the small kernels: unary) |
| the Inkling `depth_mix` union: 192-thread VEC fallback + the delivery's 256-thread preloading kernel (HOP-7) | `ggml/src/ggml-cuda/inkling2.cu` | `0011` (the Inkling decode fusions) |
| the appended `MMVQ_PARAMETERS_PASCAL_DP4A` row (HOP-4, T-6: append, never insert) | `ggml/src/ggml-cuda/mmvq.cuh` | `0003` (F2: the mmvq signatures and the parameter-table ids — the enum is added there) |
| the mmvq lazy-multiply call sites' new `dst` argument (upstream #32610's signature) | `ggml/src/ggml-cuda/ggml-cuda.cu`, `mmvq.cu` | `0003` (the same F2 signature surface) |
| the short-conv `past_is_cell` fix (upstream #33504; the delivery carried the pre-fix form) | `ggml/src/ggml-cuda/ggml-cuda-try-fuse.cu` | `0011` (the fusion extension's matchers) |
| the nextn-extraction wrapper beside the pool-span API (the HOP-5 rename), the `kv_quantized` layout | `src/llama-context.cpp` | `0012` (the context seams — the block that adds `llama_set_embeddings_nextn_from`) |
| the lazy-reader budget parameter on the fixture loader (a `size_t` was binding a `bool` after the upstream insertion) | `tests/test-llama-archs.cpp` | `0012` (the loader seams) |
| `find_slot_ring`'s shared-cell SWA eviction (upstream #32309) ported into the moved ring scan | `src/llama-kv-region.cpp` | `0014` (the streamed KV's region) |

**The placement rule** is the layer policy's, not "the last block that touches the file"
(`archive/work/patch-restructure/LAYER-MAP.md` §7): a delta goes to the **lowest layer that can own it**, i.e. the
block whose label covers the feature it belongs to.  Where a *later* block's patch rewrites that region, the delta
is re-applied after the rewrite as well, so the rungs stay monotone — the short-conv fix is added by `0011` and is
still present at `0012`'s and `0016`'s rungs (both rewrite that file), which is exactly the promotion procedure's
"retried at each later rung" rule (`MANIFESTS.md` → *Promotion re-cut*, step 3).

One item needed no block: `LLM_TENSOR_PLE_CONV1D`'s placement hint (`src/llama-arch.cpp`) is `GGML_OP_MUL_MAT` in the
base itself now — the HOP-7 fix (`5ca14aabb`) took upstream's value, and upstream's is in `c59af87cb`, so the
delivery adds no line there.  `src/models/qwen4exp.cpp`'s PLE conv **graph** is still the delivery's (D205).

## The 261206 re-base re-cut: the HOP-11 fold-ins and D207's retirement

The set was re-cut a second time at the 261206 snapshot (`8e821c729`, 169 upstream commits; base tree
`746e9b3cf33c7fad20f3edc973d054c0e70f936f`, default tree **`ab818602b846f4c18f279747140b6833f518f44a`**, deterministic
tip **`b46f15a1d`**).  The acceptance test is again the tree, and it holds: `rebase-261206/set^{tree}` == the carry
tree == `ab818602b`.  The chain was built by replaying the r444 block commits onto the new base and resolving each
conflict **against the carry tree's text** (the oracle), then folding the remaining carry-chain deltas back into the
block that owns them; the recut-backup branch and the campaign's `work/recut/` logs are the audit trail.

| delta | file(s) | block | why there |
|---|---|---|---|
| **D207's retirement**: the `--spec-draft-mtp-vocab` option, `llama_context_params.mtp_draft_vocab`, `llama_context::mtp_draft`, `llama_mtp_draft_vocab` + its BPE-order selector, the four graph scatter sites, the regression test and the generated docs | `common/arg.cpp`, `common/common.cpp`, `common/common.h`, `common/speculative.cpp`, `include/llama.h`, `src/llama-context.{h,cpp}`, `src/llama-cparams.h`, `src/llama-graph.{h,cpp}`, `src/llama-model.{h,cpp}`, `src/models/{qwen4exp,gemma4-assistant}.cpp`, `tests/CMakeLists.txt`, `tools/{cli,server}/README.md` | `0012` (`0013`/`0014`/`0016`/`0017` for the files they own) | the blocks that introduce the surface no longer add it; `FILE-SET-RETIREMENTS.tsv` carries the five decision rows |
| D203 adopted **verbatim** — upstream's one-matmul `eh_proj` and whole-`hc*n_embd` RMS | `src/models/qwen4exp.cpp` | the file's owning layer | the delivery's two fragments (the cb-labelled `concat` node, the 3-D `h_state` view, the 4-line comment) are gone; DECISIONS.md D203 has the measurement |
| `#167`'s skipped-slot contract in the delivery's own kernels: the `mmvq-moe.cu` guard (an `id == -1` zeroes the slot's dst rows and returns), `mmb.cu`'s two D208 "no dst" call sites, `mmq.cu`'s pair-fusion call, `mmvf.cu`'s `channel_x >= 0` restructure with the delivery's pragma/fusion inside it, `mmvq.cu`'s `mul_mat_vec_q` guard | `ggml/src/ggml-cuda/mm{vq-moe,b,mmq,vf,vq}.cu` | `0006` (the MoE family, which owns those kernels), `0003` (the `mmvf.cu` pragmas) | a replacement kernel is invisible to every name-based check (TRAPS T-30) |
| one `llama_file::path()` accessor — upstream's `const char *` overload is dropped in favour of the delivery's `std::string` form | `src/llama-mmap.{h,cpp}` | `0012` | the loader iface |
| `ggml-cuda.cu`'s `!use_mmq_few` verify-band union, the `>= -1` assert + "an id may repeat" comment, `server-context.cpp`'s one-line `} else if` re-expression, `common/common.h`'s re-aligned `moe_cache_*` beside the delivery's KV options | per file | `0007`, `0012`, `0014`, `0016` | the block that owns the region |

| the **pool-lifetime repair** (`TODO` #444, `INVARIANTS.md` r445): a cached graph-lived pool block is released only when the POOL reports it is the newest live allocation (`is_newest(ptr, size)` on the pool iface + the VMM implementation), the stack entry carries the DEVICE pointer and the four push sites pass it.  Independently diagnosed by [@tmiland](https://github.com/tmiland) from a real first-prefill abort (issue #448, PR #449, `ggml_cuda_pool_vmm::free` freeing an 8 MiB `bf16_src1` block below live `mul_mat_id` temporaries), which r445 and therefore r450 answer | `ggml/src/ggml-cuda/common.cuh`, `ggml-cuda.cu`, `hyperconn.cu`, `mmb.cu` | `0014` (common.cuh), `0012` (hyperconn.cu), `0016` (mmb.cu + ggml-cuda.cu) -- the last block that touches each file |
| the **graph-replay identity repair** (`TODO` #453, `INVARIANTS.md` r446): a captured graph's per-source replay guard now carries the source's **TYPE**, so a same-geometry type change (`iq3_s`/`q3_K`, both 110 B/block; `f16`/`bf16`, both 2 B/element) can no longer replay the captured case's dequantisation | `ggml/src/ggml-cuda/graph.cuh`, `ggml-cuda.cu` | `0012` (graph.cuh), `0016` (ggml-cuda.cu) -- the last block that touches each file |

`8ac6de4ca` (the d2t stand-down guard) is **subsumed** by D207: the function it edited no longer exists, so it
carries nothing and is not in any block.

## The blocks, one section each

Sizes are the block's `git diff` line counts against its parent.  **Contents** lists what the block *adds* with a
role per file — the big TUs first, then the smaller edits; **Knobs** names the block's own environment variables and
options (the full catalogue with defaults is `ENVIRONMENT.md`/`DIAGNOSTIC.md`); **Notes** is what constrains the
code (the purity rules behind it are `GREEDY-PURITY.md` §N); **Gate** is the check that would catch a regression.

### `0000` — F0 · the foundational iface

**r656 NemoChonk prefill promotion.**  Carries the shared interface for the promoted NemoChonk prefill subset: `GGML_OP_LIGHTNING_INDEXER_TOPK` (the one enum line kept in `ggml.h`), the delivery-only declarations/defines moved to `ggml-ext.h` (`ggml_flash_attn_ext_set_sparse_topk`, `ggml_lightning_indexer_top_k`, `_set_config`, `_add_kq_derived`, `GGML_FA_EXT_SRC_SPARSE_TOPK`, `GGML_IDX_TOPK_SRC_KQ_DERIVED_*`), the `ggml.c` op/params plumbing, RPC protocol patch version 13 / assert 111, the CPU dispatch entry and Meta split handler for the new op, and `test-backend-ops` `GGML_OP_COUNT == 111` / group mapping.  Details and evidence: 261226.024 amendment above.

**r573 amendment (contributor PR #566, @zhq445078388).** Adds `ggml_backend_meta_stage_tensor_alloc_size()` and raises the `llama_context` slab transport unit headroom to 2048 B (with its log line) for quantized `MATRIX_ROW_PADDING` tails; see `INVARIANTS.md` r573.

**r571 amendment (issue #571) -- delivery-only API declarations leave `ggml.h`; compile warnings fixed.**  The delivery-only constructors/setters moved verbatim to the four narrow headers `ggml-meta.h`, `ggml-ext.h`, `ggml-hc.h`, `ggml-qsa.h` (none included by `ggml.h`; added to `GGML_PUBLIC_HEADERS`), with call-site includes and warning fixes in `mm.cu`/`ggml.c`/`llama-context.cpp`/`test-backend-ops.cpp`/`test-llama-archs.cpp`.
*+7363 / −390 · 74 files · absorbed r382 00 (19 %), 09 (19 %), 10 (10 %)*

**261219.011 amendment (r570, issue #563) -- the staging pipeline declines a backend with no event support.**  `ggml_backend_sched_new()` now also requires `props.caps.events` on every staging backend before `pipe_on` stays true; `GGML_CUDA_NO_PEER_COPY` sets that cap false (and `event_new` returns null), so the first staged split no longer passes a NULL event into `stage_wait`/`stage_upload`.  The split takes the whole-split upload and `-lv 4` names the cause (see the 261219.011 amendment above).

**r557 amendment (GitHub issue #557, @noctrex) -- the Win32+HIP flush declaration.**  `mm.cuh` declares `ggml_cuda_win32_flush_active_comm(int)` with external linkage under `#if defined(_WIN32) && defined(GGML_USE_HIP)`, so `mm.cu`'s three call sites (this block's) and `ggml-cuda.cu`'s host-malloc site see it before use; the definition is block `0016`'s.  Linux and non-HIP builds preprocess identically (`INVARIANTS.md` r554).

**r560 amendment (GitHub issue #560, @DanoPTT) -- narrow-2 is for an UNSHARED draft only.**  With HOP-11's shared draft/target compute buffers (`sched_child`), the draft allocates in the target's shared pool and `backend_buf_exp_size` is the parent's wide layout; the narrow-2 floor and routing are therefore gated on `!sched_child` so a shared draft pins no narrow-2 region (issue #560, `INVARIANTS.md` r560).

| lines | file | what it is |
|---:|---|---|
| 2672 | `ggml/src/ggml-backend-meta.cpp` | the Meta backend: the split-state cache and its warm walk, segmented upload and the drain, the cross-device redirect |
| 2015 | `ggml/src/ggml-backend.cpp` | the scheduler's iface end: the graph-pass hooks, the per-copy event plumbing, the stage/backup policy surface |
| 631 | `ggml/src/ggml.c` | the op and subtype slots, the shared op-parameter block, `graph_optimize`'s parameters |
| 368 | `tests/test-backend-meta-plan.cpp` | the Meta placement/split-state unit test |
| 361 | `ggml/src/ggml-backend-impl.h` | the backend iface slots every family extends (`offload_op`, `slab_stage_set`, the fused-op probes) |
| 322 | `ggml/include/ggml.h` | the public op/subtype declarations, `ggml_split_mode`, the KV-pool op signatures |
| 240 | `ggml/include/ggml-backend.h` | the public backend/capability surface |
| 228 | `ggml/src/ggml-alloc.c` | the allocator's dependency surface: `ggml_op_can_inplace`, the unused-view release, the layout fingerprint |
| 64 | `tests/test-alloc.cpp` | the in-place rule's unit test |

… plus ~65 smaller edits that keep the shared lists consistent across backends (CPU, RPC, Vulkan/Metal/SYCL
dispatch tables — consistency only, never behaviour).

**r507 amendment (issue #494) -- the used-expert readback tolerates a negative routing id, counts it, and has both a
bisect arm and a fault injector.**  `ggml-backend.cpp`'s staged-input path read the routing back to the host and
asserted every id into `[0, n_expert)`.  Upstream's `llama_moe_cache` writes `-1` into its `cpu_map` for every expert its
CPU arm does not compute, and the C API keeps that engine reachable, so a graph can carry such ids: an expert this arm
does not own cannot be staged, and the row is now SKIPPED, counted per host table (`-lv 4`: `negative routing ids
skipped: ... N so far, M over the graph`).  The UPPER bound stays an assert.  A pass whose ids are ALL negative stages
nothing -- an explicit early return, because the copy path that follows begins by scanning for the first set bit and an
empty bitset has none.  `GGML_SCHED_IDS_NEGATIVE=0` restores the pre-r507 assert (the bisect arm) and
`GGML_SCHED_IDS_NEGATIVE_INJECT=N` feeds N synthetic `-1` ids through the same test (the diagnostic that makes the arm
gradable at all once the engine above is dormant; it cannot move a token, the staged set is the real ids' set).
`DIAGNOSTIC.md` §2, gate `scripts/gate-moe-cache-cli.sh` arms `ids-neg`/`ids-neg-bisect`, `INVARIANTS.md` r507.

**Knobs** `GGML_GLU_INPLACE` (the in-place rule), `GGML_SCHED_EVENTS`/`GGML_SCHED_COPY_EVENT` (per-copy events — **`GGML_SCHED_EVENTS` is RETIRED in the fork tree** (`8b9a7f94c`, the maintainer's D103 ruling: the events are created only at `n_copies > 1`, measured neutral at `n_copies == 1`); this block still carries it until the next re-cut drops it, `WORKLOG.md` 261130.014, `DIAGNOSTIC.md` §2),
`GGML_META_*` (the Meta backend's cache/segment arms), `LLAMA_SEQPAR*` (sequence-parallel splits), and the
**build-time** `GGML_CUDA_FA_QUANTS` — this block owns `ggml/CMakeLists.txt`'s default, which is the **seven
diagonal K/V pairs** `q4_0-q4_0;q5_1-q5_1;q8_0-q8_0;bf16-bf16;f16-f16;iq4_nl-iq4_nl;f8_e4m3-f8_e4m3`
(upstream's set plus `q4_0`, `q5_1` and `iq4_nl`), so a **source build reads every KV cache type a consumer
should pass to `-ctk`/`-ctv` natively**.  This block also declares the three **RDNA3_0 reproducibility escapes**
(`GGML_HIP_RDNA3_Q5K_DENSE_VDR2`, `GGML_HIP_FA_RDNA3_Q256_REG`, `GGML_HIP_RDNA3_IQ4NL_SCALAR`, all default OFF;
`0001` turns them into compile definitions and `0003`/`0004`/`0000` consume them) — the foundation owns the option
list and the feature blocks own the choice, so a reader finds the switch and its `#if` one hop apart (`ENVIRONMENT.md`
§14, issues #401/#403, contributor PR #619).  r401 cut this default to five for the image's size budget and
r404 put it back: a pair that is not compiled costs the **f16-staging fallback** on every attention op, which
measured **-22.4 % decode at d98304** with a q4_0 27B cache (and flat on f16), i.e. a depth-growing loss handed
to a user whose only mistake was a legitimate quantised cache (issue #412, reported by
[@En3Tho](https://github.com/En3Tho) on a 2x RX 9070 XT `-sm tensor` 27B shape; `INVARIANTS.md` r404,
`benchmarks/2026-12-02-issue-412-fa-pair-fallback.md`).  **r433 drops `q4_1` and `q5_0` from that default, on a
measurement rather than a size budget**: at 4.5-6.0 bpw neither earns its pair — `q4_1` carries 11 % more KV
than `iq4_nl` for a **34 % higher mean KLD at 16k depth** and no speed difference, and `q5_0` is **beaten by
`q5_1` on all three axes** (smaller, better quality, 2.4 % faster decode at d98304).  The other four
(`q4_0`, `q5_1`, `q8_0`, `iq4_nl`) are the ones with a distinct point on the size/quality curve;
`benchmarks/2026-12-05-kv-type-size-speed-quality.md` carries the tables.  The r404 rule still holds and is
why the cut stops there: a dropped pair is a depth-growing decode loss for whoever uses it, so the pairs that
remain are the ones a consumer has a reason to pick.  r443 then retired `q4_1` and `q5_0` outright: their
instance TUs were deleted, the generator and `FA_TYPES` no longer name them, and `-DGGML_CUDA_FA_QUANTS=`
naming either is a configure error.  A `q4_1`/`q5_0` cache still takes the f16-staging path with a warning
that names `iq4_nl`/`q5_1` as the replacements (r577, issue #578).  The
**container** keeps the five-pair set: it is pinned in `.devops/rdna-rocm.Dockerfile`
(`FA_QUANTS_IMAGE`), where the arch-library size budget actually lives — `CONTAINERS.md` ->
"Flash-attention KV-cache quantisation: seven pairs from source, five in the image".  So the divergence is
packaging, one line each, and `0004` carries the instances and the dispatch.

**Notes** every later block may reference this one; nothing here may reference a later layer.  A KV-cache type, an
instance or a predicate added here must be kept consistent on every backend — an inconsistent set is a crash on
whichever backend reaches it (`GREEDY-PURITY.md` §20).  Since the 261130 re-base this block also owns the
**`FLASH_ATTN_EXT` `src[]` allocation policy** (D101 option A): `GGML_MAX_SRC` is **12** and the fork's derived
kq mask owns the top of the range as `GGML_FA_EXT_SRC_KQ_DERIVED_{CELL_POS,TOK_LO,TOK_HI}` = **8, 9, 10**, above
any slot upstream has taken (its bias keeps `src[6]`/`src[7]`), with the policy written next to the define and
held by a `static_assert`.  `GGML_MAX_SRC` must move in **pairs** — `src[]` is the last member of
`struct ggml_tensor` and `ggml.c` asserts the size is 16-byte aligned, so 10 → 11 does not compile.  Owner of the
slot *numbers*: this block; owner of the *readers*: `0004`.  **The GDN op's op-parameter block is also this
block's** (re-base 261130 hop 2 D102, and since **r417** `TODO` #401 upstream's shape again):
`ggml_gated_delta_net_impl(…, pend_*, K, keep)` is one private constructor behind **both** public entry points —
`ggml_gated_delta_net(…, K)` (upstream's deprecated K-snapshot form, kept for upstream's callers and
`test-backend-ops`; **no delivery path uses it** since the snapshot engine was deleted) and
`ggml_gated_delta_net_ext(…, keep)` (upstream's replay form, the **delivery's only rollback engine** for the
delta-net/KDA architectures) — with `[0] = K`, `[1] = n_pend`, `[2] = keep`.  The delivery's own `[3] =
n_rs_batch` (r383..r416) went with the snapshot engine.  The Vulkan debug cloner clones whichever engine the op
carries (a replay op owns `src[6..9]`; the snapshot form passes `K` only), and since **r418** this backend claims
**every** `K` again: the r383 gate that refused `K > 1` was retired after `test-backend-ops -o GATED_DELTA_NET` read
116/116 on gfx1201/radv with it deleted (6 `not supported` with it present), the shaders being upstream's own and the
`K == 1`-only chunked kernels being the source of the original mis-read (`INVARIANTS.md` r418, `TODO` #402).

**Gate** `scripts/gate-glu-inplace.sh`, `gate-meta-seg-drain.sh`, `gate-seqpar.sh`, `gate-fused-probe-splits.sh`,
`gate-node-budget.sh`.

**r458 (+ r459: the tensor split) — the split-input prefetch's post-compute pass (issue #434).**  `ggml_backend_sched_prefetch_inputs` gained
a second pass.  It had always declined a next-split input the CURRENT split produces, and that is exactly a CPU
split's input under a routed MoE: the GPU split before it produces the routed input, so every hosted layer's copy
fell to `copy_input`'s synchronous fallback (`ggml_backend_synchronize(source)` + a blocking copy), **16 full
source-device drains per decoded token at `-ncmoe 8`**.  The second pass queues those same `get_tensor_async` copies
stream-ordered after the split's compute and covers both passes with the one event the next split waits on; it also
takes the input loop's own `hv_tensor_requires_copy` rule (an input kept in the split for the allocation's stability
is not read) and declines a Meta backend, which plans a piecewise host read from the tensor's own split state and
has none for a VIEW of a just-computed tensor.  `GGML_SCHED_PREFETCH_AFTER=0` is the pre-r458 arm and
`GGML_SCHED_PREFETCH_LOG=1` is the census.  **Gate** `scripts/gate-sched-prefetch.sh`; the win is +11.2 % tg2000 on
35B-A3B Q4_K_M `-ncmoe 8` (one device) and +1.5 % on a 2-device `-sm tensor` arm (**r459**, which also needed block
`0012`'s planner half below), and 0 on `-ncmoe 0` / the expert-cache path
(`benchmarks/2026-12-08-sched-prefetch.md`).

**Credit** @overdoingism (the in-place GLU), @slavap (the per-copy input event on this iface).

**r436 — one interface addition (issue #439).**  `ggml_backend_dev_mem_pool_separate()` + the
`mem_pool_separate` device-interface callback: does a weight PLACED ON THIS DEVICE come out of the device's
own memory pool (memory the CPU cannot allocate from, which the platform's system-RAM figure does not
describe)?  Declared and defaulted to "no answer = the shared pool" here, answered by block `0001`'s CUDA/HIP
device and consumed by block `0012`'s loader arithmetic; the default is chosen so a backend nobody taught
about pools keeps the pre-#439 charge, which is the guard-preserving direction.

**r466 (contributor PR #465, @zhq445078388): the comm flush hook is this block's iface.**  `ggml_backend_comm_flush_t`
declared beside the other comm procs, and the Meta backend's optional `comm_flush` field, its registry lookup and its
two call sites (the end of `ggml_backend_meta_graph_compute`, and the top of `ggml_backend_meta_synchronize`, which
blocks on rank 0 first).  A backend that does not register the proc leaves it null and both call sites do nothing.
The 261209.009 amendment above has the mechanism and the Windows evidence.

### `0001` — F1 · the CUDA backend scaffolding

**r573 amendment (contributor PR #566, @zhq445078388).** `stage_upload` / `stage_gather` carry `tail_zero` and zero the trailing row-padding bytes on the copy stream before recording the done event on every fill path; `H2D_STAGE_TAIL_RESERVE = 2048` raises `h2d_stage_bound`.
*+14627 / −2588 · 90 files · absorbed r382 10 (30 %), 14 (26 %), 12 (7 %)*

**261214.003 amendment (contributor PR #500, @zhq445078388) -- the slab's Windows WDDM cost rationale and the mapped-bytes query.**  `ggml-cuda-slab.cu` takes the `<windows.h>` include under `_WIN32 && GGML_USE_HIP`, updates the Windows default comment/log from the stale `hipMemSetAccess` crash note to the measured `hipMemMap` cost (1x host RAM + 2x commit), and adds `ggml_cuda_slab_mapped_bytes_other(exclude_device)` with its `ggml-cuda-vmm.h` prototype, so the engine's pinned-pool cap (block `0008`) can see the other GPUs' slabs.  Inert off Windows (`INVARIANTS.md` r515).

| lines | file | what it is |
|---:|---|---|
| 6895 | `ggml/src/ggml-cuda/ggml-cuda.cu` | the dispatcher: the device context, the compute-graph build/launch, graph capture+replay, the staging transport, the q8_1 cache, the iface shims |
| 2044 | `ggml/src/ggml-cuda/ggml-cuda-slab.cu` | the slab: the arena, the wide-band policy, the residency table, the transport's slot handoff |
| 1434 | `ggml/src/ggml-cuda/common.cuh` | the shared CUDA helpers (device info, cc predicates, the vec-dot/quantize declarations the families use) |
| 1099 | `ggml/src/ggml-cuda/ggml-cuda-vmm-region.cu` | the VMM region: granularity, reserve/map, the peer and host-mapped arms |
| 543 | `ggml/src/ggml-cpu/ops.cpp` | the CPU-side wins (`getrows`, the tiny-graph rule) |
| 446 | `ggml/src/ggml-cuda/ggml-cuda-moe-cache-hooks.cu` | the engine's hook table: the questions the dispatcher asks the expert cache |
| 367 | `ggml/src/ggml-cuda/kv-pool.cu` | the KV-pool op's CUDA side (the pool copy/table walk) |
| 265 | `ggml/src/ggml-cuda/wddm-mem.cu` | the Windows host-memory figure and working-set release |
| 125 | `src/llama-loader-mlock.cpp` | the loader's `mlock`/hole placement for the pinned host tier |

… plus the engine's remaining TUs (`ggml-cuda-vmm.h`, `kv-pool`'s headers, the q8_1 arena, the graph-key helpers).

**Knobs** `GGML_CUDA_SLAB*` (arena, chunk, headroom, reserve, the transport fallback), `GGML_CUDA_GRAPH_*` (capture
keys, the token cap, trace), `GGML_SCHED_STAGE_*`/`GGML_SCHED_PIPELINE_BUFS` (the staging transport's carve, probe,
depth and keep-up), `GGML_CUDA_ALLREDUCE` (the comm arm), `GGML_CUDA_POOL_*`, `LLAMA_LAZY_SIZE_MIB` / `LLAMA_LAZY_THRESHOLD_MIB` (the unified PLE manager, block 0012/0017), and
the **build-time** options `ggml/src/ggml-hip/CMakeLists.txt` turns into definitions (`GGML_HIP_NO_VMM`,
`GGML_HIP_GRAPHS`, and since r405 the RDNA3_0 escapes `GGML_HIP_RDNA3_Q5K_DENSE_VDR2` /
`GGML_HIP_FA_RDNA3_Q256_REG` (and since r614 `GGML_HIP_RDNA3_IQ4NL_SCALAR`), declared by `0000` and consumed by
`0003`/`0004`/`0000`).

**r414: the `bf16_src1_cache` block is dropped at the end of the `MUL_MAT_ID` fallback.**  The pool is a LIFO and
`bf16_src1_cache_put()` reserves a GRAPH-LIVED block on the `pool_stack`, so reserving one from a scope whose
*caller* holds plain pool blocks frees those below a live block.  `ggml_cuda_mul_mat_id()`'s sort/scatter fallback
holds three (`ids_buf_dev`, `src1_sorted`, `dst_sorted`) — the only such scope in the backend — so with a BF16
compute type and a src0 that needs its own conversion (an F8_E4M3/NVFP4 expert table, an F16 src0 under
`GGML_CUDA_CUBLAS_COMPUTE_TYPE=bf16`, `prefer_fp32_acc`) the free aborted: `pool free OUT OF ORDER`.  It is
VMM-only, which is why a non-VMM build never saw it.  `INVARIANTS.md` r414; the arm is `gate-hc-base-copy.sh`
section D, negative-tested on the r413 build (which aborts on `test-backend-ops -o MUL_MAT_ID -p f8_e4m3` under the
`bf16` override).

**r415 (PR #417, co-author @briansp2020): two dispatch changes ride here.**  (a) An `F8_E4M3` `MUL_MAT` that reaches
the cuBLAS GEMM now computes in **BF16** instead of F16 when the device has no native FP8 GEMM (all of HIP, pre-Ada
NVIDIA — `fp8_mma_hardware_available()`): the per-tensor weight scale is applied AFTER that GEMM, so the unscaled E4M3
values (up to 448) times the activations overflow F16's range in the F16 *accumulator* (`batched_mul_mat_traits<F16>`
= `CUBLAS_COMPUTE_16F`, `<BF16>` = `CUBLAS_COMPUTE_32F`); E4M3 converts to BF16 exactly.  F32 is the fallback where
BF16 is not fast, and `GGML_CUDA_CUBLAS_COMPUTE_TYPE` still overrides.  (b) `ggml_cuda_should_fuse_mul_mat_vec_q()`
takes a `scale_arm` argument so the two PLAIN fold callers may fold an NVFP4 weight scale in the MMVQ epilogue again
(the epilogue's `result *= x_scale[channel_x]` is the separate pass's multiply) while every gate/up/+bias/+MUL/MMB arm
still declined it — `TODO` #405 narrowed, `DIAGNOSTIC.md` §40, `GGML_CUDA_MMVQ_SCALE_FOLD=0`.  **r491 amends that
last half: the gate/up pair arms now thread the scale too** (block `0011`, see its note), so the +bias and +MUL/MMB
arms are the ones that still decline.  The `MUL_MAT_ID`
MMVQ fold *site* itself lives in block `0007`, which is why that block also carries one line of this change.

**Notes** this is where 15 r382 blocks used to contend on one file; a family's *seam* line (the dispatcher's
`#include` and call) arrives with the family's own block, so this block carries only the engine's own code.
`GGML_CUDA_ALLREDUCE=nccl` is **not** a bit-identical reference under `-sm tensor` (`INVARIANTS.md`).

**r467 (issue #453, `archive/work/mixed-split-boundary/`): three of this layer's own identity rules, all of them invisible
until two per-arch libraries meet on one box.**  (a) A device buffer type is named after the **DEVICE**, not after
this library's table position (`ggml_backend_cuda_buffer_type()`): two per-arch libraries both called theirs
`ROCm0`, and upstream's memory layer keys four `std::map<buft, ggml_context>` by `ggml_backend_buft_name()`, so the
KV/recurrent caches of the second library's layers landed in the first device's buffer — `-sm layer` planned **2004
splits** (against 48), 5.65 GiB of compute buffer (376 MiB), and read 658.66 / 14.85 t/s against a fat library's
1319.00 / 29.68.  Same class as issue #413, which fixed the device NAME and left the buffer type; a plain source
build is unchanged (`physical_id == i`, so every name is exactly what it was).  (b) The loader's arch-probe line names **every** visible architecture and goes to `stderr` unconditionally: it
printed `arches.front()` and was behind `!silent`, and `silent` is true whenever `NDEBUG` is defined, so the one
line that answers "which architecture's kernels is this process running" never reached a Release log
(`gate-arch-variants.sh` arm 2c grades it).  **A third candidate for this layer was measured and NOT shipped**:
ordering the variant libraries by the arch probe's device order, which would make the device list ascend with the
names.  The inconsistency is real (`--list-devices` reads `ROCm1, ROCm0` where a one-library build reads
`ROCm0, ROCm1`, so a positional `-ts` weight selects the other card), but on this fleet that order is the one the
host-expert `-sm tensor` prefill collapses on: mixed host experts pp2048 **5783** with the file-name order against
**2487** with the probe order, on a one-library control that reads ~5826 either way.  The delivery has no
measurement behind the probe order, so the order stays as it was and the inconsistency is a recorded fact
(`INVARIANTS.md` r467): a future order change owes that arm first.

**r401: the backend is built once PER ARCHITECTURE, and this block carries the four pieces that make it
work.**  A fat multi-arch HIP library cannot link past ~2 GiB (x86-64 has no 64-bit TLS relocation, so `.got`
must be reachable from every TLS reference; the 8-arch image link died on `R_X86_64_GOTTPOFF ... references
'ggml_cuda_fa_had'`, `INVARIANTS.md` r401), so `.devops/rdna-rocm.Dockerfile` builds one `libggml-hip-<arch>.so`
per arch and the loader opens ONLY the ones the machine needs:

* `ggml/src/ggml-hip/CMakeLists.txt` records the build's arch list as `GGML_CUDA_DEVICE_ARCHES` (derived from
  `CMAKE_HIP_ARCHITECTURES`; absent = serve every device) and builds **`libggml-hip-arch.so`**, the arch probe:
  HIP's *runtime API only*, no kernels, therefore no fat binary to register, so opening and closing it is
  side-effect free.  It exports `ggml_hip_visible_arches()` (C ABI, called through `dlsym`).
* `ggml-cuda.cu`'s `ggml_cuda_device_served()` filters the DEVICE TABLE itself (in `ggml_cuda_init()`, so
  `ggml_cuda_info().device_count` — the index space the whole library uses — only ever contains served
  devices; filtering just the registry was measured to trip `GGML_ASSERT(index < ctx->devices.size())`), and
  `GGML_BACKEND_DL_SCORE_IMPL(ggml_backend_cuda_score_impl)` exports the served count as
  `ggml_backend_score()`.
* `ggml/src/ggml-backend-reg.cpp` (this block's first file in that TU) gains
  `ggml_backend_load_all_variants("hip")`: ask the probe which arches are visible, then open **only**
  `libggml-hip-<arch>.so` for those.  No candidate is ever opened "to find out" — that matters because a HIP
  library registers a fat binary on open and unregisters it on close (the reason upstream's registry refuses to
  unload a live backend), and a probe-by-score loop was measured to break the surviving library's launches
  (`ROCm error: invalid device function`) once three candidates were involved.  The plain `libggml-hip.so`
  remains the fallback when no variant matches (a normal source build), and an arch with no library gets a
  stderr warning naming it (the loader runs before llama.cpp installs its ggml log callback, so a `GGML_LOG_*`
  line there is dropped at every `-lv`).

That is upstream's own variant mechanism (`libggml-cpu-<isa>.so` works this way) with the probe made explicit,
which is what lets a server use three architectures at once without opening the other five libraries.

**Gate** `scripts/gate-arch-variants.sh` (arms: match-only, mixed libraries, foreign-only **non-vacuity**, the
plain-name fallback, — since r408 — **arm 6: two libraries that both serve a device**, whose device names must
be unique and each one selectable with `-dev`, and — since r410 — **arm 7: a filtered table whose one served
device is at a nonzero runtime ordinal**, which must still DECODE; the union arm needs a mixed-arch box and is
never PASSed without one).

**r410: `ggml_cuda_get_device()` answers a TABLE POSITION, and that is what the filter made ambiguous
(issue #415).**  The runtime addresses devices by ORDINAL; the whole library indexes the TABLE.  r401's filter
renumbers the served devices, so on a box whose served device is not ordinal 0 the two differ and
`devices[ggml_cuda_get_device()]` (90 call sites) read past the table — reported as
`ROCm error: invalid configuration argument` at model load, because entry 1 of a one-entry table is a garbage
`warp_size` of 0 and a zero-width block is an invalid launch.  `ggml_cuda_init()` now also builds
`info.physical_to_device[]` (ordinal -> position, `-1` = not served) and `ggml_cuda_get_device()` translates
through it; `ggml_cuda_get_physical_device()` stays the inverse and `ggml_cuda_set_device()` the one call that
translates on the way out.  One library serving the whole visible set is the identity map, so a plain source
build does not move.  The ten other sites that handed a table position to a runtime call (the p2p enable loop,
the copy-engine `cdev()`/peer enable, `ncclCommInitAll`, `cudaMemAdvise`, `wddm_luid`) are translated here too —
**except `wddm_luid`, whose argument was already an ordinal; see r422 below, which corrects it.**
`INVARIANTS.md` r410.

**r422 (GitHub issue #425, [@icocoon](https://github.com/icocoon)): `wddm_luid()` must NOT be translated — its argument is already a runtime ORDINAL,
and the r410 sweep pushed it through the position->ordinal accessor.**  Both callers read their id from
`hipGetDevice()`.  On a filtered table (a one-arch source build: the reporter's Windows box has the iGPU gfx1036
at `ROCm0` and the served gfx1100 at `ROCm1`, so the table has ONE entry whose device 0 is ordinal 1) the ordinal
1 then reached `ggml_cuda_get_physical_device()`'s bounds assert and the process aborted — on `--list-devices`
AND on every model load, because `cudaMemGetInfo` is `ggml_hip_mem_get_info` here and calls it.  The fix is to
pass the ordinal straight to `hipGetDeviceProperties()`; the per-LUID cache stays keyed by ordinal.  The r401
filter itself is not at fault and stays: a gfx1100-only library that served the iGPU would abort with
`invalid kernel file` instead.  `INVARIANTS.md` r422.

**r408: a device is named after its PHYSICAL id, not its position in a variant library's filtered table
(issue #413).**  r401 had each per-arch library renumber the devices it serves from zero, so two libraries in
one process both reported `ROCm0` (`ROCm0: ... 760M` beside `ROCm0: ... R9700` in the report).  A name is the
only handle a user has: `ggml_backend_dev_by_name()` takes the FIRST match, so `-dev ROCm0` always picked the
first library's GPU and on a one-device-per-architecture box `-dev ROCm1` failed with `invalid device`; the
loader's `ctx_key_comparator` also separates two buffer types sharing a name by comparing their devices' names.
`dev_ctx->name` now uses `info.devices[i].physical_device` (the HIP ordinal within the visible set, identical to
`i` whenever one library serves the whole table, so a source build's names do not move) and a `GGML_CUDA_DEVICES`
virtual device keeps its position-based name because it shares its physical GPU.  No env var, no behaviour
change beyond the names.  `INVARIANTS.md` r408.

**r403: the arch-variant loader's `path::native()` was used as a narrow string, and a HIP cold build now starts
its long poles first.**  Two delivery-level (not feature) changes to this block's scaffolding:

* **Windows (issue #409, [@Nyshone](https://github.com/Nyshone)).**  `path::value_type` is `wchar_t` under
  `_WIN32`, so `path::native()` is a `std::wstring`: `ggml_backend_variant_serves`'s three conversions and the
  arch-probe skip's stem comparison did not compile there (the reporter's MSVC log stops on the same four lines,
  639-641 and 713; [@DanoPTT](https://github.com/DanoPTT) reproduced it on a second toolchain, ROCm SDK 10.0 +
  MSVC STL 14.44, at r401 and r402).  They now convert through the file's own `path_str()` helper (`.u8string()`
  with the C++20 `std::u8string` split, so it never throws and is encoding-correct, where `path::string()` converts
  through the ANSI code page) and the probe name is built and compared as `fs::path`.  Upstream's own
  `.native() + .native()` path concatenations were already correct and are untouched.
  `scripts/check-windows-portability.sh` gained the class (a narrow declaration fed by `native()`, or a narrow
  literal beside it, with `u8path("...")`/`L"..."` excluded) and a `--self-test`; on the pre-fix tree it reports
  exactly those four lines.
* **Cold-build order (build order only, no runtime behaviour).**  A HIP TU's device-codegen step is one
  single-threaded `clang -> ld.lld` invocation and the cost is wildly uneven: measured on gfx1201 / ROCm 10.2.0
  with `CCACHE_DISABLE=1` at `-j1`, `mmvf.cu` is **256 s** (43.9 MB object), a shipped `fattn-tile-instance-*.cu`
  **92 s**, `mmvq.cu` **88 s**, against a whole-target mean of ~19 s.  The globs put every template instance last
  and `mmvf.cu` 65th of 267 rules, so a long pole started only when a slot freed and then owned the tail (cold
  `ggml-hip` target: **5m29 wall** against a 5037/24 = 3m30 load bound).  `ggml_hip_order_sources()` now moves the
  measured long poles to the front of the source list (**5m15** in the A/B).  The remaining gap is `mmvf.cu`'s own
  contended duration, not scheduling: only splitting that TU would reclaim it (`INVARIANTS.md` r403).

**`common.cuh` carries one arm that belongs to no feature: the `A242` warp-reduction selector.**  Upstream's
`ec3dac264` added the `only_lane0_is_used` template parameter to `warp_reduce_sum`, and this block's `common.cuh`
hosts the delivery's three-way arm that keeps the **publish site guarded to one write per warp** on wave64 (T-49's
rule: a lane-0-only reduction whose result is published unguarded is a write race on CDNA, benign on wave32 and
invisible on every box here).  It is kept **unpromoted** (D107) — no default path selects it and no gate can run a
wave64 arm — so it is carry-only content whose owner is this block by its file, not by a feature.

**r413: the grid-stall pad is RDNA4-only by default (contributor PR #397).**  `ggml_cuda_grid_stall_pad()`
works around a dispatch stall MEASURED ON gfx1201, but an unset `GGML_CUDA_GRID_STALL_PAD` padded every HIP arch,
and on gfx1100 the extra block is a tail round of its own: a 196608-block single-warp `mul_mat_vec_q_ksplit`
launch runs **18.6 us** with the grid it asked for and **20.9 us** padded, and gemma-4-26B-A4B tg128 reads
**0.6-1.0 % slower** padded (r412 tree, `benchmarks/2026-12-03-grid-pad-arch-default.md`).  Unset now pads on
**RDNA4 only**; `=1` forces every HIP arch (the pre-r413 default, and the A/B arm) and `=0` turns it off
everywhere.  The arch test sits AFTER the shape test, so a launch that never pads pays nothing for it, and the
gfx1201 default is unchanged by construction (the gate, the coherence anchor and an old-vs-new binary A/B all
agree).  gfx1151 was measured for this: neutral in both arms (no stall observed there).

**r416: `ggml_cuda_mul_mat_takes_mmq()` models the few-row MMQ arm (`TODO` #406).**  The predicate exists so a fold
can ask *"will this `MUL_MAT` run as MMQ?"* before eliding the producer of its src1; it reproduced
`ggml_cuda_mul_mat()`'s whole chain except `ggml_cuda_mul_mat_q_few()`, which the dispatch runs BEFORE MMVQ and MMQ.
So on a shape the few-row window takes (upstream's `8d19519d4`) it answered "MMQ", `ggml_cuda_mul_mat_q_swiglu_dense_try_fuse()`
elided the dense SWIGLU output, and the few-row kernel then read a tensor nobody wrote -- the RDNA4 corruption that
`r386-wip`/D112 blamed on the kernel itself (`INVARIANTS.md` r416, `benchmarks/2026-12-03-r406-few-row-wmma.md`).  One
`ggml_cuda_should_use_mmq_few()` term, placed where the dispatch computes it (after `mmf`, before the MMVQ dense-band
promotion); default-neutral on AMD.  r531 deleted the RDNA WMMA arm and its env; the predicate still models
NVIDIA's few-row path (and r416's model-shape `MUL_MAT` cases remain).

**r430 (PR #429, co-author @briansp2020): the gfx1100 wave-band pad.**  A *second* pad helper beside
`ggml_cuda_grid_stall_pad`, not a change to it: `ggml_cuda_rdna3_wave_stall_pad()` detects the narrow band of launch
shapes where a **gfx1100** dispatch waits ~10 us before it runs — a total wave count in `[slots - 32, slots]` at ONE
full load of the part (a 7900 XTX is 48 WGPs = 3072 wave32 slots, so e.g. a 384-row 8-warp mmvq block is exactly
3072 waves, measured 13.4 us against 1.4-1.6 us either side) — and returns the empty blocks that take the launch past
the band.  `0003`'s mmvq ksplit launch adds them.  It is **not** the r413 arch default returning: that pad is a
multiple-of-256 rule and its gfx1100 cost is a tail round (see the r413 note above), while this one is off on every
arch except RDNA3_0, pads only the FIRST full load (at two loads a long-K launch loses — 6144 rows at K 8192 reads
24.8 -> 27.6 us) and moves no arithmetic.  `GGML_CUDA_RDNA3_WAVE_PAD=0`; the decision prints under the same
`GGML_CUDA_GRID_STALL_PAD_DEBUG=1` switch as the gfx1201 pad, because a launch-shape pad that stopped firing would
read identical text.

**r453/r454 (issue #453): a `-sm tensor` split that SPANS two libraries is served by ONE of them, fast.**  Two
defects of the per-arch split, both reachable only on a mixed-architecture box, both a regression against the
pre-r401 fat library (the first `-sm tensor` arm silently wrong, the second a hard abort at model load), and then
the performance half that the first fix exposed.
(a) `ggml_backend_meta_context`'s constructor took the comm layer (`ggml_backend_comm_init`) from the FIRST simple
device's registry and handed it every device of the split.  A comm domain indexes devices by ITS OWN table, so with
a split over two libraries the ranks landed on the wrong GPUs (positions are only accidentally in range; the
reporter's 2-device arm "worked" with both ranks on one GPU) and the 3-device arm aborted in `ggml_cuda_set_device`
(`GGML_ASSERT(device >= 0 && device < info.device_count)`, a position past the one-device table that received it).
r453 fixed the abort by refusing the comm outright; **r454 serves the split instead**, which is what makes the
feature usable: the library that owns the most ranks resolves a foreign rank through the PUBLIC device properties
(PCI bus id -> runtime ordinal, never through a foreign `ggml_backend_cuda_context`), runs it on a stream the comm
creates, brackets each call with a per-device drain (it cannot order against a foreign compute stream), and uses
the RCCL ring in **FP32** -- librccl is the only architecture-agnostic arm, so `ce`/`q8ce`/`internal` are reported
unavailable for such a set.  Two guards learned the hard way: an **integrated** device is refused as a RCCL rank
(librccl has no kernel for this delivery's iGPUs, and an unsupported rank HANGS in RCCL's bootstrap), and the
collective is **probed once at init** (one 1-element reduction, synchronised), because otherwise the first real
collective fails asynchronously after writing into the caller's tensors.  Measured on two supported GPUs with the
diagnostic that forces the mechanics (`DIAGNOSTIC.md` §46): pp512 1605 / tg64 24.4 t/s, against the same-arch
default chain's 2141 / 36.1, and **bit-identical text** to it -- so a cross-architecture split is exact, ~25 % off
prefill and ~32 % off decode versus a single-architecture pair, and 12-16x faster than the generic fallback it
would otherwise take (the reporter measured 91 t/s prefill against 1493 on the fat library).
(b) `ggml_backend_cuda_guid()` was one constant for every variant library, and it is the identity check
(`ggml_backend_is_cuda`) that base's cross-backend copy dispatch asks from the DESTINATION library.  Two libraries
therefore "were" the same backend to each other and the copy-engine path took one library's `ctx->device` into the
other's index space (a wrong-GPU drain/sync, or the same assert).  The guid now folds the library's
`GGML_CUDA_DEVICE_ARCHES` list into its tail bytes, so a cross-library copy declines the fast path and takes base's
generic (host-staged) one, which is correct by construction; a library that serves every visible device keeps the
historic guid.
(c) The device census names a device the way `-dev` does.  Each library printed `Device 0` for its own table
position, so a two-library log read `Device 0: <V620>` next to `Device 0: <7900 XTX>` and a reader could not tell
which GPU a line was about; it is now `Device ROCm<runtime ordinal>` (the issue #413 name) and the per-library
total names the architecture the library serves.

**Gate** `gate-stage-keepup.sh` (the carve/probe and the declined arm), `gate-graph-replay-width.sh`,**Gate** `gate-stage-keepup.sh` (the carve/probe and the declined arm), `gate-graph-replay-width.sh`,
`gate-node-budget.sh`, `check-shlib-symbols.sh`, `check-gpu-faults.sh`, `gate-prefill-logits.sh` where a kernel moved.

**Credit** @briansp2020 (the scheduler/slab/offload series, the Windows host-memory work, the r413 grid-stall pad
arch default of PR #397), @DanoPTT (the reports
behind the r369 transport), @Nyshone (issue #409: the Windows `path::native()` build stop), @julianlam (issue #413:
the duplicate device names the per-arch split introduced), @slavap (issue #453: the mixed-GPU `-sm tensor` abort,
the two-command reproduction that separated the silently-wrong 2-device arm from the aborting 3-device one, and the
follow-up measurement -- 91 t/s prefill against 1493 on the fat library -- that showed the first fix had made the
feature correct but useless).

**r436 — the CUDA/HIP answer (issue #439).**  `ggml_backend_cuda_device_mem_pool_separate` returns TRUE for a
discrete device's VRAM (any platform) and for an integrated device under **Windows/WDDM**, where the BIOS/UMA
carve-out is a dedicated frame-buffer segment; FALSE for an integrated device on **Linux/amdgpu**, whose device
allocations are GTT pages, i.e. the same system RAM `MemAvailable` describes — counting those against a pool of
their own would drop the over-commit guard that stops a >RAM load.  The number the loader then needs from such
a device is its LOCAL segments' free memory, which is what `cudaMemGetInfo` already returns on Windows
(`ggml_hip_mem_get_info` takes the smaller of HIP's and WDDM's, `wddm-mem.cu`).

**r437 (PR #436, co-author @briansp2020): the graph loop publishes its GDN gather-deferral state.**  Two fields on
`ggml_backend_cuda_context` (`gdn_gather_index_cur`, `gdn_gather_mode_cur`, default `nullptr` / `-1`), set for the
duration of a graph evaluation by block `0011`'s batch-gather matcher so a *later* member of a fused `GET_ROWS`
group is asked the same deferral question the loop asked the first one, and reset by an RAII guard.  Nothing reads
them unless that fusion is armed (`DIAGNOSTIC.md` §44).

**r572 amendment (contributor PR #569, @zhq445078388, widened to Linux at review).**  `ggml_backend_cuda_device_slab_headroom_bytes()` and `ggml_backend_cuda_h2d_stage_bound()` treat Windows unset/`GGML_CUDA_SLAB=0` identically (headroom kept unless `GGML_CUDA_SLAB_HEADROOM_MIB=0`), use `ggml_cuda_slab_configured()` for the Linux headroom getter, and omit the static worst-case H2D reserve on every HIP build whenever the slab is inactive (Windows parity, widened to Linux: `GGML_CUDA_SLAB=0` no longer adds +6144 MiB/GPU to the `--fit` compute projection).  Non-HIP keeps its `getenv` path.

### `0002` — F1 · the hybrid HIP all-reduce
*+1659 / −9 · 3 files · absorbed r382 01 (51 %)*

| lines | file | what it is |
|---:|---|---|
| 1642 | `ggml/src/ggml-cuda/allreduce-hip.cu` | the all-reduce kernel set: the hybrid large-tensor arm (copy-engine chain or RCCL's ring), the q8_0 wire, the RDNA4 gate |
| 22 | `ggml/src/ggml-cuda/allreduce.cu` | the selection entry the comm layer calls |
| 15 | `ggml/src/ggml-cuda/allreduce.cuh` | its declarations |

**Knobs** `GGML_CUDA_ALLREDUCE` (`==q8ce` is the opt-in lossy 8-bit copy-engine wire), `GGML_CUDA_AR_CE_*` (the
scratch, the peer arm, the single-shot arm), `NCCL_P2P_DISABLE`.

**r504: the `q8ce` wire's 2-rank form is NOT in this block's files.**  It is a hunk in `ggml-cuda.cu`'s
copy-engine arm that calls `ggml_cuda_ar_ce_single_applies()`, which is block `0016`'s symbol, so it
belongs at that rung (a `0002` placement would invert the closure ratchet).  Read the 261212.023
amendment above and the `0016` section; the layer is still this one.

**Notes** own block because it has its own gate and its own measurement: a single device never reaches the comm
layer, so the gate must run a multi-device `-sm tensor` arm or it is vacuous.

**Gate** `gate-prefill-logits.sh --device 0,1,2 --sm tensor`; same-seed greedy text on the same split.

**r410 (issue #415): this file's runtime calls take the physical ORDINAL, its `p->devices[]` hold TABLE
POSITIONS.**  `p->devices[]` comes from `ggml_backend_cuda_context::device` and is used with
`ggml_cuda_set_device()` (which translates), but `hipGetDeviceProperties`/`hipDeviceGetAttribute`/
`hipDeviceEnablePeerAccess`/`hipMemcpyPeerAsync` address the runtime directly: a per-arch variant library
renumbers the two, so each of those now goes through `ggml_cuda_get_physical_device()`.  Same translation in
`ggml-cuda.cu`'s copy-engine `cdev()` lambdas, its peer enable and `ncclCommInitAll` (all this block's comm
scaffolding).  Identity on one library serving the whole visible set, so nothing moves on a homogeneous box.

**Credit** @briansp2020, @mjohanning99 (the original contribution).

**r466 (contributor PR #465, @zhq445078388): a multi-chunk AR queues every rank before it ends.**  Under `_WIN32` the
chunked path issues one non-blocking `hipStreamQuery` per rank at the end of a multi-chunk AR, which is what makes
WDDM submit launches a rank could otherwise still hold on the host while its peer spins at the barrier.  A
single-chunk AR keeps the code it had, and nothing here compiles into a Linux or CUDA build.  261209.009 amendment.

**r479 (contributor PR #473, @zhq445078388): the single-chunk half, and it is a HEURISTIC.**  A rank's launches are
only submitted when its command buffer fills or is queried, so one mid-graph synchronous op on one rank (a cold
`hipMalloc`, a hipBLASLt/Tensile workspace grow) submitted THAT rank's AR kernels while its peer's single-chunk
launches were still buffered: the submitted rank spun to `GGML_CUDA_AR_SPIN_HARD_MS`, 10 x the cap per fault (30.36 s
at 3000 ms, ~200 s at the 20000 ms default on a 64-layer dense 2-device WDDM run).  The `_WIN32` queueing site now
also queues every rank at a **prefill-sized** shape (`ne > 65536`), at a **shape transition**, and at the **first
256 AR calls of each small shape** — so steady-state decode and `<=` 6-token MTP verify batches stay flush-free (a
per-AR flush is ~95 us per query on WDDM and measured ~36 % of steady-state decode).  The r466 condition is a strict
subset, so the multi-chunk case cannot regress.

**It closes the cold-start and shape-transition windows, not the class.**  The invariant a spin barrier needs is
*every rank submitted before the host can block*; this change establishes it at the shape boundaries above, so a
mid-graph block on one rank in flush-free steady state is still uncovered.  The mechanism-level answer is to flush at
the blocking site (the compute pool's allocation path, the synchronous copies) — a follow-up, tracked as an invariant
rather than a TODO item (`INVARIANTS.md` r479 item 2).  The original `65536`/`256`/`16` constants were sized for
`n_embd = 5120`, with a model-dependent element cutoff and a full table that left unseen shapes on flush-every-call;
r521 replaces both with a pool-relative byte threshold and a 16-slot LRU (below).

**r521 (contributor PR #503, @zhq445078388): the table IS an LRU and the threshold is pool-relative bytes.**  The
16-slot warmup table now tracks `last_use` and evicts the least-recently-used slot on a miss (counted in the `-lv 4`
teardown census as `LRU eviction(s)`), so a long-lived server with more than 16 distinct small shapes does not
permanently revert to flush-every-call for untracked shapes (under more than 16 simultaneously cycling shapes a miss
still re-enters the 256-call warmup and flushes, which is the safe direction).  The hardcoded `65536` element
threshold becomes `call_bytes <= buf_bytes/4` — `256 KiB` at the default `GGML_CUDA_AR_MAX_BYTES = 1 MiB`, the same
cutoff for F32 activations and scaling across F16/BF16 and staging sizes.  Still 100% inside `#ifdef _WIN32`, proved
neutral on Linux by the preprocessor in both passes (file/line pinned).

**Two additions of this repo's**, both inside the same `#ifdef _WIN32` regions: `GGML_CUDA_AR_WIN32_FLUSH=0` restores
the r466 rule exactly (the A/B arm, and the only way to grade the policy on the platform that compiles it), and the
`-lv 4` flush census names the policy once at init plus `N flush(es) over M AR call(s), K small shape(s) tracked
(E LRU eviction(s))` at teardown — the non-vacuity check, because two arms that both silently stopped flushing read
the same text.

**Verification is neutrality plus a compile of the Windows branch, and that is all this box can do.**  Nothing here
compiles the change: the TU's preprocessed token stream is **identical** before and after in both the host and the
device pass (only the `__LINE__` numbers the asserts print move), the object's `.text` differs solely in those
line-number immediates, `clang -D_WIN32 -U__linux__ -fsyntax-only` reads 0 errors and 0 diagnostics from this file,
and the whole set builds at the tip.  The contributor's Windows arms (76.9x on the reported stall, 0 AR warnings,
bit-identical greedy `sha256` against a copy-engine reference, neutrality on 1 GPU / `-sm layer` / `-np 2`) are theirs;
no Windows host exists in this repo's validation set.  `DIAGNOSTIC.md` §6; `INVARIANTS.md` r479; `WORKLOG.md`
261211.004; the campaign moved whole to `archive/work/win32-wddm-ar-single-chunk-flush-r474/`.

**r525 (contributor PR #514, @zhq445078388): the host-staged full-duplex large-tensor all-reduce.**  The pipeline now keeps a `large_arrival` ring and runs the large-tensor branch for `>= copy_threshold`, `!p2p_large`, `!fused`; `GGML_CUDA_AR_LARGE_KERNEL=0` restores the fallback, and the `-lv 4` teardown census names served calls/chunks.  The kernel body lives in block `0003`, the `dev_tmp` skip in `0007`, the constants/init reads in `0012` and the `bf16_tmp` skip in `0016`; docs in `DIAGNOSTIC.md` §6 / `ENVIRONMENT.md` §6, facts in `INVARIANTS.md` r525.

### `0003` — F2 · the quantize / dispatch API

**r571 amendment (issue #571) -- declaration updates follow the moved API.**  The `ggml_flash_attn_qsa` / `ggml_indexer_score` signature updates moved with their declarations into `ggml-qsa.h`; `fusion-predicates.cuh` drops the duplicate `static`.
*+5684 / −665 · 51 files · absorbed r382 07 (88 %), 08 (37 %)*

| lines | file | what it is |
|---:|---|---|
| 1406 | `ggml/src/ggml-cuda/mmvq.cu` | the quantized mat-vec kernels: the dense and routed arms, the RDNA parameter tables, the k-split body |
| 617 | `ggml/src/ggml-cuda/vecdotq.cuh` | the vec-dot family (the VDR dots, Q4_K/Q5_K/Q6_K, IQ4_NL, the TQ dots' CPU-parity helpers) |
| 602 | `ggml/src/ggml-cuda/mmq.cu` | the quantized mat-mat kernels and their tile shapes |
| 589 | `ggml/src/ggml-cuda/mmvf.cu` | the skinny prefill mat-vec path |
| 426 | `ggml/src/ggml-cuda/mmq.cuh` | the MMQ tile configuration table |
| 406 | `ggml/src/ggml-cuda/mmvq-wmma.cu` | the WMMA mat-vec arm (the verify band's opt-in family) |
| 189 | `ggml/src/ggml-cuda/mmf32.cu` | the F32 skinny prefill GEMM |
| 188 | `ggml/src/ggml-cuda/quantize.cu` | the quantize entry points (`type_src1`, `n_chunks`) |
| 155 | `ggml/src/ggml-cuda/mmid.cu` | the id-indexed mat-mat (the routed prefill) dispatcher |
| 144+136 | `mmvq-rdna.cuh`, `mmvq-rdna-params.cuh` | the RDNA amax/quantization policy and its `nwarps`/`rows_per_block` tables |

**Knobs** `GGML_CUDA_MMQ_J_MAX`, `GGML_CUDA_MMVQ_*` (rows, bands, concat), `GGML_CUDA_MMF32[_LOG]`,
`GGML_CUDA_Q6K_MMQ`, `GGML_CUDA_WMMA_MMVQ`, `GGML_CUDA_BF16_SRC1_CACHE`/`_PRODUCER`, `GGML_CUDA_MMID_512`,
`GGML_Q6_COMPACT_J`, `GGML_PAIR_*`, `GGML_CUDA_RDNA4_CUBLAS_KQUANT`.

**Notes** the decode/dispatch surface is where a numerics change is cheapest to make and hardest to see: every VDR
dot is subject to `GREEDY-PURITY.md` §2/§9 (same-seed greedy text, then an op-level oracle).  The MMVQ parameter
table ids are the delivery's **own** (`mmvq.cuh`, `mmvq-rdna.cuh`), so an upstream table row is added *into* that
table rather than upstream's table being taken (`TRAPS.md` T-1): the 261130 re-base added upstream's
`MMVQ_PARAMETERS_RDNA1` row (upstream `e3c3f666a`, one warp per block at `ncols=1` on gfx101x/103x) here, beside
`MMVQ_PARAMETERS_NAVI21`, in the enum *and* in the host-side selector.

**r430 (PR #429, co-author @briansp2020): the two-rows-per-block rule reaches RDNA3_0, and a gfx1100 launch takes the
wave-band pad.**  The RDNA4 rule for a short-K Q8_0 single-token GEMV (two rows per block, rows independent so
bit-identical) now applies on RDNA3_0 too, up to 4096 rows and NOT for a dense GLU gate/up launch (`fusion.gate`),
which keeps one row per block — the shapes it was measured on are Inkling 2's 1024/2304/3072-row Q8_0 projections at
K 2304/3072.  Because the row concat predicts the launcher's rows per block from the CONCATENATED row count, a Q8_0
concat of 1024..4096 rows now needs every segment even as well (a 2-row block must not straddle a segment boundary),
exactly as RDNA4 already required.  `GGML_MMVQ_RDNA3_TWO_ROWS=0` (both the launcher and the row concat read it), and
`GGML_MMVQ_RDNA3_TWO_ROWS_TRACE=1` prints `MMVQ_RDNA3_TWO_ROWS nrows=... nwarps=... K=...` once per process per shape
(INFO, `-lv 4`) — neither item changes a byte, so the census is the only observation that an arm ran it.  The ksplit
launch also calls block `0001`'s `ggml_cuda_rdna3_wave_stall_pad()` (`GGML_CUDA_RDNA3_WAVE_PAD=0`).
Measured gfx1100 (7900 XTX, Inkling-2-Mini UD-Q4_K_M, 3 rounds): the two items **+3.1 %** tg128, and the whole r430
five-item set +7.3 %.

**r435 (PR #432, co-author @icocoon): the RDNA3_0 two-row verify-band policy reaches IQ3_S, IQ3_XXS and IQ2_S.**  The
policy that gives Q4_K / Q5_K / IQ4_XS / Q6_K two rows per block at `ncols_dst` 2..`MMVQ_MAX_BATCH_SIZE` left those
three at one row; on a mostly-IQ 27B (Qwen3.8-27B UD-IQ3_S: 127 IQ3_S, 77 IQ3_XXS, 21 IQ2_S tensors at 1024..17408
rows) that is most of the weight bank it does not cover.  Rows are a row-block decomposition over the dst axis, so each
row keeps its own dot product, K-split residue class and warp reduction: bit-identical (`test-logits-width-probe RS=0`
worst maxdiff **0** at P=8/32/1024; same-seed greedy text identical in both arms on the plain and the MTP shape, MTP
draft acceptance counts identical at `n_max` 2 and 4).  Unlike the Q4_K/Q5_K rows the win is **not** the dense
32-element dot product (`_vdr4_dense` has no IQ counterpart) and it is much larger than "the halved y loads" predicts,
because a block also reads its two weight rows once instead of twice: gfx1100 µs/call at n = 2/4/8, one row -> two,
IQ3_S `10240x5120` 30.50/42.10/65.42 -> 24.80/31.78/47.67 and `17408x5120` 49.28/70.65/111.52 -> 40.08/52.26/80.31,
IQ2_S -18..-21 %, IQ3_XXS -9..-20 %; n = 1 flat in every row as it must be.  End to end: `llama-batched-bench` (q8_0
KV) B=1 unchanged, **B=2 +1.9 %, B=4 +8.4 %, B=8 +10..12 %**; MTP decode **+2.5 % / +6.5 %** at `n_max` 2/4; plain
tg128 and pp512 unchanged.  The launch only takes two rows for an even row count of at least
`GGML_MMVQ_RDNA4_WEIGHT_MIN_BLOCKS * 2`, so a 1024-row weight is the floor (the model above has one).
`GGML_MMVQ_RDNA3_TWO_ROWS_TRACE=1` now also prints `MMVQ_RDNA3_WEIGHT_RPB type=... nrows=... cols=... K=... rpb=...`
for every launch that really takes rpb > 1 -- a launch-shape rule that stopped firing reads the same text, which is why
the census is owed here (the verify-band rows had no observation at all before it).

**r405: the dense Q5_K VDR-4 kernel (r368) is not bit-identical, and its comment said it was.**  The integers are
exact in both forms, but the 32-element kernel does ONE rounded `d8 * mul24(dot, scale)` per sub-block against the
16-element form's one per half-chain, and it finishes one q8_1 block before starting the other, so the fp
association moves -- `GREEDY-PURITY.md` §111's correction carries the numbers and the reporter's reference work.
The win is why it stays the default: gfx1100 `m 4096 k 14336` µs/call at n = 1/2/3/4/5/8 **22.18 / 26.98 / 33.97 /
41.42 / 50.72 / 70.02** against `32.52 / 41.98 / 51.75 / 61.40 / 74.91 / 99.22` for the VDR-2 form (-29 .. -36 %).
`-DGGML_HIP_RDNA3_Q5K_DENSE_VDR2` (declared in `0000`, wired in `0001`) compiles the 16-element form instead; the
device selection in `vecdotq.cuh` (`GGML_CUDA_Q5K_DENSE_VDR4`) and this block's host `get_vdr_mmvq_dense()` read
one flag, so the K partition cannot disagree (GitHub issue #403).

**r419: the RDNA3_5 dense band is uniform, because the band is the arithmetic.**  `ggml_cuda_should_use_mmvq()` no
longer carries upstream's gfx1151 row (`c7518dbec`, PR #32308, "tuned on Radeon 8060S") that capped **Q8_0** MMVQ at
`ne11 <= 6`: a Q8_0 weight then ran `mul_mat_vec_q` at 1..6 columns and `mul_mat_q` from 7, so a row's own logits moved
with the decode batch width (worst maxdiff **1.01122** at P=1024 on `Qwen3.5-4B-Q8_0`, **2.5443** on the dense 27B
Q8_0, **0.796055** on the MoE 35B-A3B Q8_0; gfx1201/gfx1100 have no such row and read 0 at every width).  That broke
`GREEDY-PURITY.md` invariant 1 at the base configuration — a `draft-mtp n_max 7` verify batch could not reproduce plain
decode's text, and `test-recurrent-state-depth` Phase A failed from `n_rs_seq = 6` instead of 8.  The band is now
`ne11 <= MMVQ_MAX_BATCH_SIZE` for every type on RDNA3_5, like every other arch, and a Q8_0 win at 7..8 columns has to
come from a band-**uniform** knob (`nwarps`, this block's `calc_rows_per_block_weight` row decomposition), never from
where the family boundary falls (`GREEDY-PURITY.md` §118, `INVARIANTS.md` r419).  It is **not a trade**: the removed
row was also a pessimisation on this tree — MUL_MAT `q8_0 m=4096 k=14336 n=8` **303.2-303.7 -> 286.2-286.5 us
(-5.7 %)**, 4B `pp7` +6.9 % / `pp8` +6.5 % / `tg128` unchanged, `batched-bench` B=8 TG +6.3 %, and the campaign's own
`draft-mtp n7` arm 75.9 -> 77.5 t/s.  Upstream's premise does not transfer: this block's `MMVQ_PARAMETERS_RDNA3_5`
policy is `nwarps = 2` for the whole band, a different launch from the one the row was tuned against.

**r483 (PR #476, register @zhq445078388): the RDNA4 dense K-quant large-batch route — the Q6_K half is the value.**
`ggml_cuda_should_use_mmq()` returned true unconditionally on RDNA4 (upstream #18537, measured at ub 512), so a **dense**
`Q4_K` / `Q6_K` prefill GEMM ran MMQ's per-32-element 6-bit subblock unpack.  At `ne11 >= 1536` the weight is now
dequantized **once** into BF16 and the GEMM handed to hipBLASLt, with the compute type chosen BF16 rather than the
default F16 (+4.0 % over F16 here: the BF16 arm fills `ctx.bf16_src1_cache` for a shared RMSNorm src1).  The routing
decision and the compute-type choice share ONE predicate (`ggml_cuda_rdna4_kquant_cublas()`, `mmq.cuh`), because the
submission gated only the routing and a GEMM that reached cuBLAS by another door then silently changed arithmetic with
the kill switch set; `GGML_CUDA_RDNA4_CUBLAS_KQUANT=0` and the §44 pin `ROCBLAS_USE_HIPBLASLT=0` now both restore the
pre-r483 arithmetic at both sites.  Untouched by construction and by measurement: `Q8_0` and every other type, the whole
decode/verify band (`ne11 >= 1536`), routed experts (`n_experts == 0`) and the rocBLAS Tensile fallback.  Measured on
this line (gfx1201, ROCm 10.2, interleaved rounds): 27B Q6_K **+21 % pp1536, +29 % pp2048, +30 % pp3072/4096**, and
**+29.6 % / +20.3 %** at 2 and 3 devices `-sm tensor` pp2048; 27B UD-Q4_K_M **+2.4 % pp2048, +2.2 % pp4096, +0.4 %
pp1536**; 35B-A3B Q4_K_M −0.5..−0.3 % (neutral); Gemma4-12B Q4_K_XL neutral; decode flat everywhere.  **The
submission's Windows / ROCm 10.0 figures (+17.1 % Q4_K, +40.5 % Q6_K) do not transfer**: hipBLASLt's BF16 GEMM on this
line tops out where the delivery's `Q4_K` MMQ already is, so the `Q4_K` half is a small win and `Q6_K` is the value.
The crossover was measured (threshold lowered to 128 for the probe, not shipped): `Q4_K` loses at 128/256/512/1024
(−24/−15/−9/−5 %) and is even at 1536; `Q6_K` loses at 512 (−7 %), +4.5 % at 1024, +21 % at 1536 — a shared floor of
1536 is the right conservative choice.  KLD **0.000486 / 99.02 % top-p** against the MMQ arm at ctx 2048 `-ub 2048`
(same-kernel ub 2048 vs 256 control 0.000392), digit-identical over fresh processes; greedy text identical route-on vs
off at `-ub 512` AND `-ub 2048`; `test-logits-width-probe RS=0` worst maxdiff 0 at P = 1024/4096 with the route
engaged; `test-backend-ops -o MUL_MAT` 159/159 (q4_K) and 86/86 (q6_K).

**Gate** `gate-prefill-logits.sh` (a dispatch change is not bit-neutral), `test-backend-ops -o MUL_MAT` across the
quant types, `gate-fast-topk-penalties.sh` where the sampler surface is touched.

**Credit** @burnoutIA (the verify-band WMMA `iu8` matvec), @mjohanning99 (the dense Q5_K VDR-4 dot, the RDNA3 Q6_K
MMQ band), @DanoPTT (the dense Q6_K VDR-4 dot), @tazmaniax (the issue-#403 isolation: the integer exactness and the
one-block rounding difference that the r405 VDR-2 escape answers), @zhq445078388 (the RDNA4 dense K-quant large-batch
route to hipBLASLt BF16, PR #476).

**r514 (PR #516, register @briansp2020): RDNA3_0 dense Q6_K with K <= 512 takes the 1-warp mmvq block.**  At that K
a Q6_K row is at most two super-blocks, so the 8-warp ksplit block leaves every warp but warp 0 idle (K = 256: lanes
0..15; K = 512: lanes 0..31); the already-instantiated 1-warp `small_m` variant computes the same rows with the same
lanes, items and warp reduction, the other warps only added `+0.0f` -- **bit-identical** at every width (W = 1..8
probe maxdiff 0, identical same-seed greedy text on Qwen4 UD-IQ4_XS and Qwen3.6 UD-IQ3_S, gfx1100).  `K` is a weight
dimension, so decode and verify take one arm.  `mmvq_rdna3_0_q6k_short_k()` is called from the dense dispatch's
`small_m`; `GGML_CUDA_MMVQ_RDNA3_Q6K_SHORT_K=0` is the kill switch (the Q8_0/M small-M knob is unaffected).  Measured:
the 256 x 8192 hc-up launch 20.7 -> 3.9 us on gfx1100, tg128 102.9 -> 112.8 (+9.6 %).  `DIAGNOSTIC.md` §59.

**r525 (contributor PR #514, @zhq445078388): `ggml_cuda_ar_large_kernel` and its ring/wait/reduce helpers.**  The full-duplex large-tensor kernel body lands at this rung's complete add-kernel anchor; its dispatch is in block `0002`.  Fences precede the block barrier and the warp-leader broadcast uses the Wave64-safe `ggml_cuda_shfl`; `INVARIANTS.md` r525.

### `0004` — F3 · the FA family

**r656 NemoChonk prefill promotion.**  Carries the direct sparse top-k attention path for NemoChonk DSA/MQA layers (`ggml_cuda_flash_attn_ext_sparse_from_topk` in `fattn.cu`, `fattn-common.cuh`, `fattn-mma-f16.cuh`), its `LLAMA_NEMOCHONK_SPARSE_TOPK_CENSUS` census and the head-256 MQA sparse op test case.  The default-on switch is `LLAMA_NEMOCHONK_SPARSE_ATTN` (kill switch `=0` restores dense attention; family-switch row `r656-nemochonk-sparse-attn`, `GREEDY-PURITY.md` §132).  Details and evidence: 261226.024 amendment above.
*+19902 / −730 · 1152 files · absorbed r382 05 (80 %), 03 (2 %)*

**r450 — the `VKQ_C` bound is `DVp`, and that is the `% 16 == 8` head defect (`TODO` #446, `DECISIONS.md` D209).**  The
mask-less many-query launch (upstream #32930, the wide `ncols1 = 64, ncols2 = 1` instance) read `ERR 0.40-0.66` against
the CPU reference on gfx1100/gfx1151 at heads 40 and 72 and was correct on gfx1201.  Cause: an RDNA3 fp32 C tile spans
`T_C_VKQ::J` output columns and the three loops that index `VKQ_C` iterate to `DVp = GGML_PAD(DV, 16)`, but this block's
re-expression of upstream's bound used `DV` -- so head 72 asked for 5 accumulators of a 4-element register array and head
40 for 3 of a 2-element one, and the last landed on the compiler's neighbouring registers.  Upstream's expression
(`DVp % 32`) was right for both heads and RDNA4 never took the truncating arm (its head-40/72 C tiles are `half2`), which
is why only the two RDNA3 arches failed and why heads 40/72 had been refused BY NAME in the GQA rule with no reason
recorded.  The fix is that one operand plus a `static_assert` on the span; **`DVp` is a no-op for every other row**
(`DV % 16 == 0`), the dispatch and the instance set are unchanged, and the op matrix is green on all three arches with
the 4.4-4.6x op-level win retained.  Gates: `test-backend-ops -o FLASH_ATTN_EXT` on gfx1201/gfx1100/gfx1151 (+ the TILE
control, + the probe), `gate-prefill-logits` (bit-identical), `gate-spec-purity`, the coherence and 9B cross-arch text
arms.  `INVARIANTS.md` r450.

**r443 — the FA instance set is now EXACTLY what the dispatcher can select.**  The generator used to emit the
whole 9x9 (type_K, type_V) product for the tile family, but `ggml_cuda_fattn_tile_kv_native_type` requires
**both** operands to name the same native type, so a mixed cache stages to F16 and never reaches a mixed
instance: 72 pairs x 12 heads = 864 instances nothing could select.  The ninth diagonal, `f8_e4m3`, is dead
too (`ggml_cuda_fattn_tile_type` has no f8 native arm and no BF16/F16 mapping) -- 12 more, 876 in all, which
is exactly what the re-base guard reports as unreachable dead weight.

Same change, the **Q4_1 and Q5_0 K/V types are RETIRED** (they had not been compiled by the default
`GGML_CUDA_FA_QUANTS` since r401; `TODO` #411's file-set half).  Their 32 pairs go from every family -- 32
tile, 32 vec, 672 mma, 32 band TUs.  **A `-ctk q4_1` / `-ctv q5_0` cache still works**: it takes the F16
staging path with the existing warning, which is what it already did on any build whose list omitted it.
Naming one in `GGML_CUDA_FA_QUANTS` is now a configure error that lists the valid set.

**No reachable instance is removed and no surviving instance file changes**, so the compiled default is
byte-identical by construction: the 7 diagonal pairs keep the same files, and the only file dropped from the
compiled set is the dead `f8_e4m3` tile TU.  The device-side dequant arms for Q5_0 stay -- `optional/0101`
instantiates `<Q8_0, Q5_0>` for its mixed arm.  `ggml/cmake/common.cmake`'s tile-TU requirement is scoped to
the combinations the tile dispatcher can select, and `generate_cu_files.py` derives `TILE_TYPES_KV` from
`TYPES_KV` so the generator and the build system cannot drift.  Instances 1876 -> 1121 (755 TUs retired).

| lines | file | what it is |
|---:|---|---|
| 1403 | `ggml/src/ggml-cuda/fattn-common.cuh` | the shared launcher: kernel selection, the decode/verify band predicates, the staging bound, the KV-split fixup |
| 1213 | `ggml/src/ggml-cuda/fattn-tile-gqa6-fold.cuh` | the padded GQA-6 fold's own kernel (six real heads in one eight-column block) |
| 1119 | `ggml/src/ggml-cuda/fattn-mma-f16.cuh` | the MMA prefill kernel (WMMA on RDNA3/RDNA4) |
| 960 | `ggml/src/ggml-cuda/fattn-tile.cuh` | the tile kernel: the native K/V type pairs, `ncols1/ncols2` dispatch, the derived mask |
| 762+720 | `fattn-qsa.cu`, `fattn-qsa3.cu` | the QSA sparse-attention kernels (score/top-k-driven visibility) |
| 640 | `ggml/src/ggml-cuda/fattn-rdna.cuh` | the RDNA-specific predicates: the band arm, the K/V staging answer, the native pair |
| 356 | `ggml/src/ggml-cuda/fattn.cu` | the op entry: instantiation dispatch, capability answers |
| 278 | `src/llama-kv-mask.cpp` | the derived kq-mask builder (the mask's per-cell/pos metadata) |
| 67 | `src/llama-context-mask.cpp` | the context's mask forwards: which caches a derived mask may read |

… plus **1121** `template-instances/fattn-*.cu` files (one per kernel/type(/head) combination — the instances *are*
this block's content).  1876 before r443 retired 755 of them: the tile family's unselectable off-diagonal product,
the dead `f8_e4m3` tile diagonal, and the retired `q4_1`/`q5_0` pairs across all four families.

**The instance set is TYPED PER (K,V) PAIR since r383, and that is a mechanism change, not a rename.**  Upstream's
`generate_cu_files.py` emits **one TU per (type_K, type_V) pair** carrying every head size inside it
(`fattn-tile-instance-q8_0-q8_0.cu`); the delivery used to ship one TU per *(head size, K/V type)*
(`fattn-tile-instance-dkq40-dv40-q8_0.cu`), and the r400 re-cut retires **12** stale per-head tile names plus the
**21** typed `f16-f16` mma files upstream already owned, keeping the delivery's own declarations as
`FATTN_TILE_CASE` / `FATTN_MMA_CASE` entries inside the typed TUs.  So `preserve.py` compares instances by
*kernel shape* (`kind:shape[:type_K:type_V]`), never by file name (`DECISIONS.md` D104), and a future re-base must
not "restore" the per-head names.  The generated set is the full 9x9 product (1987 files), of which **864 can
never be selected** because a cache can only reach V <= K with no f16/bf16 mixing.  That emitted-file prune
(`TODO` #411, 31 of 81 pairs, ~1150 file deletions) is **not done**: r401 closed #411 with the smaller change it
also asked for -- the compiled default in `0000` -- and the file prune stays a re-base-surface cleanup with no
build-time effect.  **A second, narrower dead set is TILE-only** and unrelated to the pair constraint: the tile
dispatcher takes one pair from `ggml_cuda_fattn_tile_type()` (whose type mapper has no `f8_e4m3` arm) and
`FATTN_TILE_CASE(TK)` instantiates `<TK,TK>` only, so an `f8_e4m3` tile TU and every mixed tile pair are unreachable
whatever the cache holds, while the mma/vec mixed and `f8_e4m3` pairs ARE reachable and must stay.  That set was
re-scoped and **decided not to be removed** (build-time only, and the shared `GGML_CUDA_FA_<TK>_<TV>` defines make the
change need a tile-specific split whose failure mode is a silent F16 fallback): `WORKLOG.md` 261206.006,
`archive/work/upstream-rebase-261130/Q8-PREFILL-FOLLOWUP.md` §4.  Never hand-edit a
generated instance (`generate_cu_files.py` is mode 755 and part of the tree; a mode-only change is invisible to
`git diff --text` but not to the tree hash).

**Knobs** `GGML_CUDA_FA_KV_NATIVE`, `GGML_CUDA_FA_KQ_BLOCKS_REUSE`/`_CENSUS`, `GGML_CUDA_FA_MASK_SKIP`,
`GGML_CUDA_FA_WMMA_256`/`_MAX_HEAD`, `GGML_HIP_FA_BAND_*` (the band's arms and its work gate),
`GGML_HIP_FA_TILE_GQA6_FOLD` (the fold's kill switch), `GGML_CUDA_QSA*`, `LLAMA_KQ_MASK_*`.

**Notes** the FA family is where a shape decision costs the most: the band is only taken where its work gate says it
pays, the GQA-6 fold is a dedicated kernel copy (re-sync it whenever the tile kernel changes), and a KV pair the
kernels do not stage must not be reserved for (`--fit`).  **r401 narrowed only what the DEFAULT build COMPILES**
(`GGML_CUDA_FA_QUANTS`, owned by `0000`) and was reverted at r404; **r433 dropped `q4_1` and `q5_0`**, and
**r443 retired those two outright** by deleting their instance TUs and removing them from `FA_TYPES` and the
generator, so naming them in `GGML_CUDA_FA_QUANTS` is now a configure error (a `q4_1`/`q5_0` cache still stages
through f16 with a warning naming `iq4_nl`/`q5_1`; `benchmarks/2026-12-19-issue-578-retired-kv-types.md`).  The
other pairs r401 dropped stay in the tree and `=all` still reaches them.  Do not confuse that with the
emitted-file prune in `TODO` #411, which is not done and is not a build-time win.  Greedy text is a per-device-count reference here.  The
derived kq mask's readers in this block name their slots through `GGML_FA_EXT_SRC_KQ_DERIVED_*` (declared by
`0000`) — never a literal index, or a later upstream slot silently becomes the mask (D101).  An indexed-bias
carrying `FLASH_ATTN_EXT` is **declined** by the chooser and runs on upstream's CPU reference: the delivery does
not accelerate the bias form and upstream does not either.

**r416: the few-row guard covers a dense `MUL_MAT` too (`TODO` #406).**  `ggml_cuda_should_fuse_mul_mat_vec_q()` is
the single predicate every MMVQ epilogue fold reads -- the GLU / gate / pair epilogues, the shared-expert matcher and
the verify band's **pre-filled Q8_1** chain (`ggml_cuda_should_fuse_mul_q8_1()` calls it).  It carried
`ggml_cuda_should_use_mmq_few()` for `MUL_MAT_ID` only, so a *dense* matmul the few-row path takes could still be
folded: the fold elides the src1 producer, `mmq_few_wmma`/`mul_mat_q_few` load that tensor from memory, and the run
degenerates while every op case passes.  The guard is now evaluated for both ops (`src[2]` only when the op is
`MUL_MAT_ID`).  It can only *decline* a fold, and it is inert unless the few-row arm is live -- which is why gfx1151,
outside the verify-band arch list, never saw the defect at r416 (`INVARIANTS.md` r416); r531 deleted the RDNA WMMA
arm, leaving the guard covering NVIDIA's few-row path.

**Gate** `gate-gqa6-fold.sh`, `gate-mixed-kv.sh` (`--build`, its own variant arm -- the mixed K/V dispatch is this
block's code since r513, compiled only when a build lists the pair), `gate-prefill-logits.sh`,
`gate-kv-residency.sh` where the mask reads the pool, `test-backend-ops -o FLASH_ATTN_EXT`.

**r405: the RDNA3_0 head-256 `q_lds` row (r372, upstream ggml-org/llama.cpp#31746) is arithmetic, not just
scheduling.**  `nbatch_fa` 64 -> 32 is the KV rows one online-softmax rescaling covers, so the row moves the
prefill reduction; it is still worth its default (**+0.7 / +2.7 / +4.9 %** prefill at depth 0 / 32768 / 81920 on
gfx1100, 27B UD-Q4_K_M q8_0 KV `pp4096 -ub 1024 -r 3`, decode flat) and `-DGGML_HIP_FA_RDNA3_Q256_REG` (declared
in `0000`, wired in `0001`) compiles it out, taking its sched fence with it because the fence predicate keys on
`Q_in_reg` -- so the escape is the pre-r372 kernel exactly (`GREEDY-PURITY.md` §114, GitHub issue #401).

**Credit** @kapojko (the padded GQA-6 fold), @mjohanning99 (the split-aware `ncols2` rule for head-256),
@ravel7524 (the RDNA3 head-256 prefill), @jstamagal (the FA tile cap and the RDNA2 items), @RikshaDriver (the kq-mask
buffer guards), @d32768 (masked-V and the prefill staging bound), @a-n-t-0 (the issue-#30 reproduction), @tazmaniax
(the issue-#401 token-37 pivot and the one-header revert the r405 Q-in-registers escape answers).

**r456 — the qsa3 row map is templated on the head ratio and the descriptor is 32-bit (contributor PR #457).**  Two
independent defects in `fattn-qsa3.cu`, both found by the contributor's 1M-context Qwen4-35B-A3B profile and both
reproduced here.  (1) `ublk` held the merged union's KV **block** ordinals in a `uint16_t` with a `0xFFFF` sentinel,
so every block past 65,534 (262,140 tokens) aliased onto an earlier block: a 294k-token prefill measures
**2,100,133** merged entries per launch above 65535, and the `uint32_t` / `0xFFFFFFFFu` form is what makes the deep
context's answer reproducible.  A 16-bit negative-control build answers the same *text* on a needle arm, which is the
finding: **no text gate can see this class** (`INVARIANTS.md` r456).  (2) `qsa3_attn_kernel` hardcoded
`QSA3_HQ 12` rows per query (`NTILES 3`, `NROWS 48`), so the GQA=8 row map `Qwen4-35B-A3B` uses was rejected and that
model ran the SIMT `fattn-qsa.cu` VEC kernel on every prefill; it is now `template <int HQ>` over `{8, 12}`
(`NTILES = 2`/`3`, `NROWS = 32`/`48`), and the fused pack dequantises **F16, BF16 and now Q8_0** in-kernel from the
natural contiguous KV view, so a `q8_0` cache no longer materialises an F32/F16 cast buffer in the graph (~4 GiB/GPU
at 1M ctx).  Op oracle: `test-backend-ops -o FLASH_ATTN_QSA` at `hsk=256 nh=16 nh_kv=2 n_tps=128` (packed vs
unpacked, F16 and BF16) -- the two `GQA=8` cases ship in this block, and the matrix is 29/29 on gfx1201.  The switch
is a kernel**family** change against the VEC path, so its numerics are judged by
`gate-prefill-logits.sh --family-switch` (`GREEDY-PURITY.md` §120, `TODO` #458): 13.8 % faster prefill at 294k
tokens, +10.7 % at 16k `-sm tensor`, PPL 5.7876 -> 5.7917 on wikitext with the same-top-p control satisfied.

**r462 (PR #458, register @zhq445078388): the packed `FLASH_ATTN_QSA` cases carry the natural K/V view, and the pack
kernels get their oracle (`TODO` #458 closed).**  `test_flash_attn_qsa::build_graph()` used to form the packed input as
a graph cast chain (`BF16 -> F32 -> F16`), which validated the qsa3 ATTENTION but never the fused
`qsa3_pack_{keys,values}_{bf16,q8_0}_kernel` — the PR's new kernels had no oracle at all.  The test now allocates the
natural contiguous `[D, n_head_kv, n_kv, 1]` cache and passes it (and the `ggml_permute(..., 0, 2, 1, 3)` view the
model uses) straight to `ggml_flash_attn_qsa_set_packed()` for F16, BF16 and Q8_0, and the case list gains packed Q8_0
at GQA 12 and GQA 8 (`n_tps` 128 and 192) plus a GQA=8 Q8_0 VEC control.  `-o FLASH_ATTN_QSA` is **33/33** on gfx1201
and **25/25** under `GGML_CUDA_QSA3=0`, so the eight packed cases really ran.  `INVARIANTS.md` r462.

**r527 (contributor PR #520, @zhq445078388):** the mixed-K/V FA host-stage query and band predicate recognise a compiled mixed pair.  `ggml_cuda_fattn_kv_pair_native_host()` returns true for a compiled K=q8_0 / V=q4_0|q5_1 pair (no F16 staging arena reserved by `--fit`), and `ggml_cuda_fattn_band_wmma_applies()` carries the compiled-pair guard matching `ggml_cuda_flash_attn_ext_supported()`; the scratch-allocation half is in block `0016`.  `INVARIANTS.md` r527.

### `0005` — F3 · the GDN family

**r656 NemoChonk prefill promotion.**  Carries the fused NemoChonk prefill GDN conv + front kernels and matcher (`gdn-conv.cu`/`gdn-conv.cuh`: `nc_gdn_conv_front_{qk,v}_kernel`, the compute-time span-overlap check and the alloc deps that hold `x_root`/state/gate until the gate PAD; kill switch `GGML_CUDA_GDN_CONV_FRONT_FUSE=0`), the `BV=32` rectangular BF16 chunked-GDN scan (`GGML_CUDA_GDN_SCAN_BV32=0`) and the KKT K-row LDS staging (`GGML_CUDA_GDN_KKT_STAGE_K=0`) in `gated_delta_net_chunked_bf16.cu`.  Exact rows `r656-nemochonk-gdn-conv-front` / `-gdn-scan-bv32` / `-gdn-kkt-stage-k`; details and evidence: 261226.024 amendment above.
*+4260 / −19 · 19 files · absorbed r382 03 (84 %), 12 (6 %)*

| lines | file | what it is |
|---:|---|---|
| 994 | `gated_delta_net_chunked_bf16_gfx11.cu` | the gfx11 (RDNA3_5) bf16 chunked-prefill kernel |
| 978 | `gated_delta_net_chunked_bf16.cu` | the generic bf16 chunked-prefill kernel |
| 694 | `gated_delta_net_chunked.cu` | the f32 chunked-prefill kernel and its split-K body |
| 623 | `ggml/src/ggml-cuda/gdn-conv.cu` | the direct conv kernel (it steps aside for the pre-scan) and, since r489, the prefill wave form of the conv + q / k norm pair |
| 375 | `ggml/src/ggml-cuda/gdn-conv-store.cu` | the conv-state store/rollback and the conv-state gather's deferral check |
| 425 | `ggml/src/ggml-cuda/gated_delta_net.cu` | the op entry, the per-arch dispatch, the replay engine's args and input-cpy capture, and the replay-capable chunked prefill (r417) |
| 57 | `gated_delta_net_chunked.cuh` | the chunked kernel's declarations (the thresholds, the optional `state_in` a replay op passes) |
| 46 | `ggml/src/ggml-cuda/ggml-cuda-gdn-arms.cu` | the arms' seam TU (the SSM conv-input fold, the pre-scan) — the rest of that TU is T4/T7 scaffolding |

**Knobs** `GGML_CUDA_GDN_*` (chunked thresholds, the conv/store arms), `GGML_CUDA_FUSE_GDN_*` (the norm-gate,
state-gather, epi and conv/norm-wave fusors), `GGML_CUDA_CONV_*`, `GDN_DBG_*` (the debug arms).

**Notes** the two chunked-GDN headers carry the **Apache-2.0 attribution** for the libr4d-derived kernels
(`third_party/radiance/`, `NOTICE`) — never edit them, replace them whole on a new radiance pin.  The prescan
launchers compute the same `nwarps`/`rows_per_block` as the dense mmvq weight launch they replace, which is why they
live beside it.  **Since the 261130 re-base (hop 2) this block also carries upstream's REPLAY engine** (D102 =
option 1, `TODO` #401): `gdn_replay_args` and its build sit above the chunked dispatch, `if (chunked_on &&
src_pend == nullptr)` keeps a replay op on the sequential kernel (the chunked kernel neither replays nor writes
per-token states), the launch matrix is `KDA × keep_rs × replay`, and upstream's 41-line replay input-cpy capture
lives in this TU because block `0010` moved `ggml_cuda_try_gdn_cache_fusion` here.  The delivery's
`beta_sigmoid`/`s_ids`/`s_row_stride` decode-band arms are unchanged — the delivery's **snapshot** engine is the
live path (`cparams.rs_replay` is off; the arm is `LLAMA_RS_REPLAY=1`, `DIAGNOSTIC.md` §35).

**Gate** `gate-gdn-epi.sh` (+ `tests/test-fusion-gate-beta-multiseq`), `gate-spec-gdn-split.sh`,
`gate-prefill-logits.sh`, `gate-glu-inplace.sh`, `gate-gdn-conv-norm-wave.sh` (gate 66).

**r489 (contributor PR #480, register @overdoingism): the PREFILL conv + q / k l2 norm pair as one wave per
128-channel group.**  `gdn_conv_direct_kernel` folds the pair and writes the conv output + the two `SCALE` outputs one
thread per channel with two block barriers per token; `gdn_conv_norm_wave_kernel` writes the same three outputs with
one 32-lane wave per 128-channel group, `TT = 64` tokens a block, and **no barrier**, and it is taken from
`ggml_cuda_gdn_conv_direct` for every graph shape the fold matches when `gdn_conv_norm_wave_ok` holds (`T > 16`,
`C % 128 == 0`, `xs >= C`, RDNA).  Bit-identical by construction (same taps, same silu, same contraction; a head's 4
warp sums in the same lanes and the same second stage) and proven so: mean KLD **0.000000 / 100.000 % top-p** on the
canonical 27B Q8_0 point against an r488 base, and one greedy hash across `default == kill switch == r488` on 27B
Q4_K_XL, 35B-A3B UD-Q4_K_M and Qwen4 Q4_K_XL (the row-view `x`), on 3 GPU `-sm tensor`, and on gfx1100.  `T > 16` also
keeps the direct kernel's deferred conv-state gather off the path — which the wave path now **asserts** rather than
inherits.  The conv is **128.7 -> 70.7 ms** of an 8 K prefill (512-token ubatches, −45 %; 129.1 -> 99.1 at 2048,
−23 %), i.e. **+0.47 %** pp8192 on one card (27B) and **+0.74 %** on three (`-sm tensor`, 35B-A3B).  Inert on gfx1151
(the prefill fold itself declines there, gate 66 SKIPs and says so).  **The submission's q / k channel-skip was
dropped**: it measured at ~6 % of this kernel's gain (~0.06 % of a prefill) and buys an unwritten-memory rule
(`INVARIANTS.md` r489 item 3).  `GGML_CUDA_FUSE_GDN_CONV_NORM_WAVE=0` is the kill switch,
`GGML_CUDA_FUSE_GDN_CONV_NORM_WAVE_CENSUS=1` (`-lv 4`) the shape census — `DIAGNOSTIC.md` §55.

**Credit** [@overdoingism](https://github.com/overdoingism) — PR #480 (the wave-form prefill kernel), `register`.

### `0006` — F3 · the MoE family

**r656 NemoChonk prefill promotion.**  Carries the RDNA4 exact MXFP4 grouped routed-expert path with tail-aware tiling (`mmb.cu`/`mmb.cuh`: `mmb_build_desc_tail`, `mmb_routed_exact_gemm_kernel` BN=128/96/64/32, `GGML_CUDA_MMB_ROUTED_RDNA4=0` restores stock routed MMQ on RDNA4; census `NEMOCHONK_MXFP4_EXPERT_CENSUS`), the cross-split routed-activation Q8_1 producer/consumer cache (`GGML_CUDA_MMB_ACT_Q8_XSPLIT=0`), and the `ggml_cuda_nemochonk_step6_mode()` helper that maps each default-on STEP 6 kill switch to its bit.  Exact rows `r656-nemochonk-mxfp4-rdna4` / `-act-q8-xsplit`; the unreachable refuted STEP 4 compact/fixed-tiling dead code remains compiled and documented as unreachable.  Details and evidence: 261226.024 amendment above.
*+5171 / −71 · 23 files · absorbed r382 06 (78 %), 08 (9 %)*

| lines | file | what it is |
|---:|---|---|
| 2628 | `ggml/src/ggml-cuda/mmb.cu` | the MMB quantized prefill GEMM (dense and routed, the BF16/NVFP4 weight arms) |
| 5059 | `ggml/src/ggml-cuda/mmq-moe-kq-f16.cu` | the exact-integer k-quant (Q4_K/Q5_K/Q6_K, default-on since r565), Q5_0/Q8_0 (default-on since r645) and IQ/Q2_0 (default-on since r516) INT8-WMMA paths, plus the opt-in f16 k-quant/IQ arms |
| 393 | `ggml/src/ggml-cuda/mmq-moe-kq.cu` | the routed-expert k-quant GEMM in int8 (Q4_K / Q5_K, bit-identical) |
| 38 | `ggml/src/ggml-cuda/mmq-moe-kq.cuh` | its args, its switch and its bit-for-bit checker |
| 28 | `ggml/src/ggml-cuda/mmq-moe-kq-f16.cuh` | the early WMMA paths' entry point |
| 504 | `ggml/src/ggml-cuda/mmvq-moe.cu` | the routed decode family (the MoE mat-vec with ids) |
| 376 | `ggml/src/ggml-cuda/moe-weighted-reduction.cu` | the weighted reduction and its fold (the down-fold's epilogue) |
| 372 | `ggml/src/ggml-cuda/topk-moe.cu` | the top-k routing kernel |
| 156 | `ggml/src/ggml-moe-weighted-reduction.h` | the reduction's public contract header |
| 39 | `ggml/src/ggml-cuda/ggml-cuda.cu` | the dispatcher's MoE seam lines |

**r604 note (TODO #474).**  The old divergent BF16 routed-MMB kernels (`mmb_routed_kernel`, `mmb_routed_glu_kernel` and their dispatchers) are removed from the shipped tree by block `0012`'s r604 amendment; block `0006`'s patch history still carries them as the layer that introduced the routes, and the shipped predicate now admits only the exact gfx11 `IQ4_NL`/`IQ4_XS` routed path.

**The RDNA4 FP8 E4M3 dense prefill arm lives here too, and it is OPT-IN (`GGML_CUDA_MMB_FP8=1`, default OFF)
— see the 261212.019 amendment above.**  It is the block's one *lossy* path: E4M3 costs mean KLD 0.0053–0.0076
on 27B and 0.0185 on a 4B `Q8_0`, so it is gated by `scripts/gate-mmb-fp8.sh` (a cost record, not a purity
gate) and never enters the default.  Its glue hunks sit in blocks `0007`, `0011`, `0012` and `0016` because
those blocks own the code they sit in; `mmb.cu`, `mmb.cuh` and the rest of it are here.

**r517 (contributor PR #501, @zhq445078388): the RDNA4 exact per-32 Q8_1 x Q8_0 INT8-WMMA dense prefill is the
DEFAULT.**  `mmb.cu` gains an exact-arithmetic dense GEMM and fused dense `gate+up+SwiGLU` for `Q8_0` (native
`block_q8_0` pairs read directly, no rotation, no weight staging, per-graph cached MMQ D4 per-32 activations,
exact per-32 integer products).  `GGML_CUDA_MMB_Q80_I8=0` restores stock MMQ, `GGML_CUDA_MMB_Q80_I8_GLU=0`
stops the fused lane, `GGML_CUDA_MMB_Q80_I8_MIN_T` (128) is the admission width; subordinate to
`GGML_CUDA_MMB=0` and to the opt-in `MMB_I8=1` / `MMB_FP8=1` arms.  The canonical prefill-logit gate reads
**0.000000 / 100.000 %** and one greedy hash spans every switch arm; three `test-backend-ops` `MUL_MAT` Q8_0
cases cover the partial M/T/K tiles (127/127).  Speed: pp2048/pp4096 **+7.7..+9.5 %** on 1-3 devices, decode
flat.  Record: `benchmarks/2026-12-14-pr501-q80-i8-dense.md`; `INVARIANTS.md` r517; `DIAGNOSTIC.md` §10.6 /
`ENVIRONMENT.md` §10.5; `CONTRIBUTORS.md` (PR #501).

**r530 (contributor PR #528, @zhq445078388): the RDNA4 exact per-32 Q8_1 x IQ4_NL INT8-WMMA dense prefill is
the DEFAULT.**  `mmb.cu` gains an exact-arithmetic dense GEMM and fused dense `gate+up+SwiGLU` for `IQ4_NL`
(native `block_iq4_nl` nibble codebook unpacked through 3x `v_perm_b32` to signed int8, the exact per-32 Q8_1
activations from PR #501, `<128,128>` / `<64,64>` tiles).  `GGML_CUDA_MMB_IQ4NL_I8=0` restores stock MMQ,
`GGML_CUDA_MMB_IQ4NL_I8_GLU=0` stops the fused lane, `GGML_CUDA_MMB_IQ4NL_I8_MIN_T` (128) is the admission
width; subordinate to `GGML_CUDA_MMB=0` and to the opt-in `MMB_I8=1` / `MMB_FP8=1` arms.  The IQ4_NL point reads
**0.000000 / 100.000 %** against the kill switch and the fused chain 0.000001 / 100.000 %; one greedy hash spans
four arms; the fold adds four `MUL_MAT` IQ4_NL cases that reach both tile geometries at the default `min_t`
(97/97).  Speed: **+4.5 %** pp512..pp4096 on the standard 27B IQ4_NL file (the contributor's all-IQ4_NL requant
measured +9.7..11.2 %).  Record: `benchmarks/2026-12-15-pr528-iq4nl-i8-dense.md`; `INVARIANTS.md` r530;
`DIAGNOSTIC.md` §10.7 / `ENVIRONMENT.md` §10.6; `CONTRIBUTORS.md` (PR #528).

**r532 (contributor PR #529, @zhq445078388): the RDNA4 exact per-32 Q8_1 x Q5_0 INT8-WMMA dense prefill is
the DEFAULT, and Q5_0 is removed from the RDNA4 generic MMB sets.**  `mmb.cu` gains an exact-arithmetic dense
GEMM and fused dense `gate+up+SwiGLU` for `Q5_0` (native `block_q5_0` pairs, signed 5-bit unpack with `qh`, the
exact per-32 Q8_1 activations from PR #501, `<128,128>` / `<64,64>` tiles), replacing RDNA4's 7-bit BF16 Q5_0
path (mean KLD 0.016190 / 97.654 % vs MMQ at `-c 2048 --chunks 8 -ub 2048`).  `GGML_CUDA_MMB_Q50_I8=0` restores
stock MMQ on RDNA4 (Q5_0 is dropped from RDNA4 `mmb_wtype_mask`/`mmb_dense_tmask` plus a
`mmb_dense_type_ok` RDNA4 guard), `GGML_CUDA_MMB_Q50_I8_GLU=0` stops the fused lane,
`GGML_CUDA_MMB_Q50_I8_MIN_T` (128) is the admission width; subordinate to `GGML_CUDA_MMB=0` and the opt-in
`MMB_I8=1`/`MMB_FP8=1` arms.  The Q5_0 point reads **-0.000000 / 100.000 %** against the MMQ base and the
fused chain the same; the fold adds four `MUL_MAT` Q5_0 cases that reach both tile geometries at the default
`min_t` (67/67).  Speed: **+36.7 % / +28.3 % / +27.1 %** pp512/2048/4096 vs r531's BF16 path (**+8.2 / +8.5 /
+7.4 %** vs stock MMQ).  RDNA3/RDNA3_5 are unchanged; their Q5_0 (and generic BF16 dense) precision debt is
recorded in `archive/work/rdna3-mmb-bf16-precision/`.  Record: `benchmarks/2026-12-15-pr529-q50-i8-dense.md`;
`INVARIANTS.md` r532; `DIAGNOSTIC.md` §10.8 / `ENVIRONMENT.md` §10.7; `CONTRIBUTORS.md` (PR #529).

**r533 (contributor PR #530, @zhq445078388): the RDNA4 exact per-32 Q8_1 x IQ3_S INT8-WMMA dense prefill is
the DEFAULT, and IQ3_S leaves the RDNA4 generic MMB dense set.**  `mmb.cu` gains an exact-arithmetic dense GEMM
and fused dense `gate+up+SwiGLU` for `IQ3_S`: `iq3s_grid[512]` staged in 2 KiB of LDS, each 64-element quarter
read from the 2B-aligned `block_iq3_s` fields (`qs`/`qh`/`signs`/`scales`), the sign bits applied as branchless
two's-complement `(grid ^ (lsb * 0xFF)) + lsb`, the exact per-32 Q8_1 activations from PR #501, `<128,128>` /
`<64,64>` tiles.  It replaces RDNA4's 7-bit BF16 IQ3_S dense path (mean KLD 0.031992 / 96.579 % vs MMQ at
`-c 2048 --chunks 8 -ub 2048`).  `GGML_CUDA_MMB_IQ3S_I8=0` restores stock MMQ on RDNA4 (IQ3_S is dropped from
the RDNA4 dense set plus a `mmb_dense_type_ok` RDNA4 guard; `mmb_wtype_mask` is untouched because the routed
IQ3_S path is already exact), `GGML_CUDA_MMB_IQ3S_I8_GLU=0` stops the fused lane, `GGML_CUDA_MMB_IQ3S_I8_MIN_T`
(128) is the admission width; subordinate to `GGML_CUDA_MMB=0` and the opt-in `MMB_I8=1`/`MMB_FP8=1` arms.
The IQ3_S point reads **-0.000000 / 99.988 %** default and **-0.000000 / 100.000 %** under `IQ3S_I8=0` and the
fused chain; the fold adds four `MUL_MAT` IQ3_S cases (K = 256) that reach both tile geometries at the default
`min_t` (60/60).  Speed: **+27.9 % / +21.1 % / +21.2 %** pp512/2048/4096 vs r532's BF16 path (**+3.4 / +5.5 /
+5.8 %** vs stock MMQ).  RDNA3/RDNA3_5 are unchanged (generic BF16 dense IQ3_S is the same debt in
`archive/work/rdna3-mmb-bf16-precision/`).  Record: `benchmarks/2026-12-15-pr530-iq3s-i8-dense.md`; `INVARIANTS.md`
r533; `DIAGNOSTIC.md` §10.9 / `ENVIRONMENT.md` §10.8; `CONTRIBUTORS.md` (PR #530).

**r557: the four exact per-32 INT8-WMMA dense paths are default ON on RDNA3/RDNA3.5 (Option B).**  The gfx11
16-byte WMMA fragment shim (`m = 2*e + hi`, `n = l16`, K row duplicated across halves and loaded as two 8-byte
words) extends the `Q5_0`/`Q8_0`/`IQ4_NL`/`IQ3_S` exact paths (standalone and fused GLU) to gfx1100/gfx1151;
types without an exact kernel stay on stock MMQ.  On gfx11 the explicit generic dense opt-in
(`GGML_CUDA_MMB_DENSE=1` / `DENSE_TYPES`) makes the exact path yield for the selected type and restores the old
BF16 tile (0.015982 / 96.848 % recorded cost).  The routed MMB launchers now pass the real destination to
`ggml_cuda_launch_mm_ids_helper` so `id = -1` skipped rows are zeroed; `test-backend-ops` adds a
`1536x1536` tile case for IQ4_NL/Q5_0/IQ3_S.  Record: `archive/work/rdna3-mmb-exact-dense/`,
`benchmarks/2026-12-18-rdna3-mmb-exact-dense.md`; `INVARIANTS.md` r557.

**Knobs** `GGML_CUDA_MMB[_CFG|_DENSE|_ROUTED|_BF16*|_FP4_PERM|_TINY_TT|_HC16|_LOG]`, `GGML_CUDA_MMB_MIN_T`,
`GGML_CUDA_MMB_Q80_I8`/`_GLU`/`_MIN_T`, `GGML_CUDA_MMB_IQ4NL_I8`/`_GLU`/`_MIN_T`, `GGML_CUDA_MMB_Q50_I8`/`_GLU`/`_MIN_T`, `GGML_CUDA_MMB_IQ3S_I8`/`_GLU`/`_MIN_T`, `GGML_CUDA_MMB_I8`/`_GLU`/`_MIN_T`, `GGML_CUDA_MMB_FP8`/`_GLU`/`_MIN_T`,
`GGML_CUDA_MOE_GLU_Q8`/`_SHARED_GLU_Q8`, `GGML_CUDA_MWR_EXACT`/`_FOLD_FIRST`, `GGML_CUDA_DISABLE_WEIGHTED_DOWN`,
`GGML_Q6_COMPACT_J`; the routed-expert k-quant GEMMs' `GGML_CUDA_DISABLE_MOE_KQ_GEMM`, `GGML_CUDA_MOE_KQ_GEMM_CHECK`,
`GGML_CUDA_MOE_KQ_CENSUS`, `GGML_CUDA_MOE_KQ_F16` (opt-in f16 k-quant arm, `=1`; unset/`=0` = default exact
INT8-WMMA k-quant path), `GGML_CUDA_MOE_KQ_F16_GLU`, `GGML_CUDA_MOE_KQ_F16_IQ`, `GGML_CUDA_MOE_KQ_F16_J64`,
`GGML_CUDA_MOE_KQ_I8_IQ` and `GGML_CUDA_MOE_KQ_I8_Q50_Q80` (`DIAGNOSTIC.md` §53,
`ENVIRONMENT.md` §53).

**Notes — the routed-expert k-quant GEMMs (r480, contributor PR #477, @overdoingism).**  Two kernels replace the
routed-compact MMQ dispatch (`mul_mat_q_routed_compact` at J = 32) for a k-quant MoE's routed expert matrices, which is
the launch a 256-expert, 8-per-token model takes at `-ub 512`/`2048`/`4096` (and not at 256 or 1024, where MMQ picks
another J).  `mmq-moe-kq.cu` handles **Q4_K / Q5_K in int8 with MMQ's own arithmetic and roundings, so its output is
BIT-IDENTICAL**: each wave reads its own weight rows straight into the WMMA A registers (no LDS for the weights or
their scales; the scales move between lanes by DPP), 256 rows per workgroup, and a lane writes its 8 consecutive rows of
a token with two 16-byte stores.  It is **on by default on RDNA4**, at any device count (r480 measured it bit-identical
at 3 devices `-sm tensor` as well, so PR #477's single-device restriction is lifted); the checker
(`GGML_CUDA_MOE_KQ_GEMM_CHECK=1`) compared every launch on real runs and found 0 differing values, `test-backend-ops
MUL_MAT_ID` reads 1515/1515 and the prefill-logit gate 0.000000 at 1 and 3 devices (both 1-device and `-sm tensor`
points).  Measured prefill pp8192, one R9700: **+10.0 %** Qwen3.6-35B-A3B Q4_K_M, **+3.6 %** Qwen4-35B-A3B UD-Q4_K_XL;
decode flat.  **Q6_K always declines**: that variant of the kernel measured 2.27-2.37x SLOWER than MMQ's routed kernel
(`rocprofv3`: 2.76 ms against 1.16 ms), and Qwen4 mixes enough Q6_K experts that it made the change a **-3.9 %** net
regression there -- the reason this block carries the Q4_K / Q5_K kernel only, and the reason the PR's own Qwen4 row
(+4.1..5.0 %) does not reproduce.  `mmq-moe-kq-f16.cu` is also the home of the **exact-integer INT8-WMMA k-quant path** default ON since r565
(`mkqk_*`, Q4_K/Q5_K/Q6_K): MMQ's exact Q8_1 quantization, integer weight codes / scale pairs, MMQ accumulation order,
fusion and J=32/J=64 tiles, bit-identical to the exact chain (confident Qwen4 UD-Q4_K_XL and all-Q6_K Qwen3.6 both
0.000000 / 100.000 %; `patches/README.md` 261218.029).  The f16 variant over all three types is taken before the q8_1
quantize; **it changes values** toward f32 (PPL 6.4835 against 6.5028) and since r555 it is **opt-in**
(`GGML_CUDA_MOE_KQ_F16=1`; unset/`=0` now uses the exact INT8-WMMA path; `GGML_CUDA_DISABLE_MOE_KQ_GEMM=1` restores
stock routed MMQ), with r494's occupancy work and the fused `{gate, up, SwiGLU}` triple on top
(`GGML_CUDA_MOE_KQ_F16_GLU=0`; `f16_glu` in the census is its oracle).  The r555 confident-point exact-fallback A/B
fails the 0.005 / 98.0 % limits (0.007674 / 97.434 % on Qwen4-35B-A3B UD-Q4_K_XL; 0.020436 / 97.886 % on all-Q6_K
Qwen3.6-35B-A3B), so it stays opt-in; the opt-in arm keeps +8.8 % pp512 / +8.6 % pp2048 at 2 devices (decode flat)
and is 0.00093 KLD closer to a BF16 reference (`benchmarks/2026-12-18-moe-kq-f16-default-revert.md`).
Both TUs are AMD-only behind
`defined(GGML_USE_HIP)` with a stub host API, so a CUDA pass of a hybrid tree keeps MMQ (the `nvcc` rule,
`INVARIANTS.md` 261208.015).

**r516 (contributor PR #499, @zhq445078388): the IQ / Q2_0 routed-expert path is the exact-integer INT8-WMMA one,
default ON.**  `mmq-moe-kq-f16.cu` gains `mkqi_*` kernels with the exact Q8_1 (`D4` value) activation quantization,
exact integer grid/table decode, the MMQ scale-accumulation order `((float) iacc * ws) * yda`, a fused gate+up+SwiGLU
and J=32/J=64 tiles for `IQ2_S` / `IQ3_XXS` / `IQ3_S` / `IQ4_XS` / `IQ4_NL` / `Q2_0` on RDNA4.  The r505 f16 IQ arm
stays opt-in and still takes precedence at `GGML_CUDA_MOE_KQ_F16_IQ=1`; `GGML_CUDA_MOE_KQ_I8_IQ=0` restores stock MMQ
for the six layouts (since r555 this exact path is independent of `GGML_CUDA_MOE_KQ_F16`, which defaults off for the
f16 k-quant arm).  Measured here (3 devices `-sm layer`,
`Qwen3.8-Flash-Next GSQ-RCO-IQ3_S`): mean KLD **0.000000 / 100.000 %** against that switch on both J=32 and J=64
(max KLD `0.000049`), one greedy hash across all five switch arms, `test-backend-ops -o MUL_MAT_ID -p
'type_a=(iq|q2_0)'` **255/255**, and **+24.6 % pp4096 at `-ub 512` / +9.7 % at `-ub 2048`** (decode flat).  The
census reuses `f16` / `f16_declined` / `f16_glu` (non-vacuous: `f16=94 f16_glu=47` default vs `f16=0
f16_declined=94` disabled).  Record: `benchmarks/2026-12-14-pr499-iq-moe-i8.md`; `INVARIANTS.md` r516.

**Notes** `mmb_arch_defaults` is a per-arch table: a row is measured per weight class (the RDNA3_0 routed stand-down
is a loss on IQ4_XS and neutral on IQ4_NL, so say which).  The weighted reduction's fold must equal the *fully
unfused* chain, not merely the shipped one.  **r409 (contributor PR #395): MXFP4 takes the FP4 register-table dequant
NVFP4 got at r382** -- `mmb_dq_row_mxfp4_perm` reads the E2M1 values from `mmb_fp4_lut4` and packs with
`mmb_pack2_exact`, and `GGML_CUDA_MMB_FP4_PERM=0` selects `mmb_dq_row_mxfp4` (**WTYPE 20**, the old code and not a
weight format) at all seven MXFP4 dispatch sites, the same switch that selects WTYPE 19 for NVFP4.  An E8M0 scale has
no significand, so an E8M0 x E2M1 product is a power of two times at most 2 significant bits and the pack's rounding
is a no-op: **bit-identical**, checked exhaustively on gfx1201/gfx1100/gfx1151 (`INVARIANTS.md` r409).  Reach is the
weight-type mask: **default-on where MXFP4 takes MMB** (gfx1151 +22..26 % pp512 / +23 % pp2048, gfx1100 +2.9 %
pp2048) and **inert on RDNA4**, whose mask excludes `mxfp4` (0 MXFP4 MMB launches; forced, the same change is +15 %
dense and +12 % routed).  Do not read the forced RDNA4 row as a case for the mask: its dense tile still loses to the
delivery's MMQ there.  The hunks sit in the blocks that own the lines -- the function and the launch sites here,
`0012`'s `tile_gemm` dispatch and `wrow_bytes` terms, `0016`'s switch comment.  **r402 (issue #408): the down +
reduction fold APPLIES the down matmul's own weight scale** (`ggml_get_src_scale()`; the graph's in-place post-pass
`ggml_cuda_op_mul_mat_scale` is elided with the node the fold consumes in-register).  Per-tensor broadcasts;
per-expert indexes through the RAW routing ids (an expert-cache slot remap must not index the scale by slot); the
per-channel x per-expert form DECLINES.  The census (`GGML_CUDA_MWR_DEBUG`) names the form per served site:
`MWR FOLD <name> (weight scale: per-tensor|per-expert)`.  The same change declines a scaled down at the two
SWIGLU-to-down-MMQ folds, which elide the down node's whole launch, and
`ggml_cuda_try_fuse()` declines a scaled matmul node outright.

**r425 (GitHub issue #431): HC16 ships OFF on RDNA3_5.**  On gfx1151 the hc gate's BF16 producer slot corrupts a
long qwen4exp prefill -- the canonical 5.3K-token prose chat (64 `3`s from the first decoded token), the reporter's
~71K prompt, and a chat continuation chunk >= `mmb_min_t` all reach it; a ~600-token prompt does not.  The two HC16
marking passes read `GGML_CUDA_MMB_HC16` with a **hardcoded default 1**, so the arch row alone did not control the
feature; they now read `ggml_cuda_mmb_hc16()` (the per-device policy, env override first) and the RDNA3_5 default is
0 (RDNA4 already had 0).  `GGML_CUDA_MMB_HC16=1` was the A/B control and reproduced the corruption.  Cost of the correction: the control is
**+6.1 % prompt eval** on a 557-token Qwen4-35B-A3B Q8_0 gfx1151 arm (1033/1034 vs 974/971 t/s, 2 pairs).
Correctness first.  **The cause was found at r426 and it was not this block**: the producer slot was published and
never filled by block `0007`'s strided unary producer (`TODO` #427 closed, `INVARIANTS.md` r426, `WORKLOG.md`
261204.010).  r425's per-device policy stays as it was, and **HC16 remains OFF on every arch by decision** -- it is
a numerics arm, and the corrected win (+4.4 % at 73K tokens) does not buy a divergent default.

**Gate** `gate-mmb-hc16.sh` (default coherent vs the `GGML_CUDA_MMB_HC16=1` corrupt control, the short control
below `mmb_min_t` coherent, RDNA3_5-only refusal), `gate-mwr-exact.sh` (the fold's text and KLD against the unfused chain, **and arm F, a SCALED down**: with
`SCALED_MODEL` set, a model whose down carries a weight scale must read `default == unfused` while the census names the
scale form -- the arm is vacuous on a scale-free model, which is why the census line is part of the check),
`gate-prefill-logits.sh` on the MoE shape, a `llama-bench` prefill depth curve in both `GGML_CUDA_MMB_ROUTED` arms,
`gate-host-pool.sh` (the down fold is a gate-less `moe_cache_fusion_serve()` site).

**r410 (issue #415): the per-device MMB config row is resolved with the RIGHT GPU current.**  `mmb_cfg_for_device()`
keys its cache by a TABLE POSITION but switched the runtime with the same number, so on an arch-filtered library it
resolved one device's row while another card was current (RDNA3_0's `f32split`/`gatemix`/`tiny_m` rows leaking into
RDNA4's, the r245 class).  It now switches through `ggml_cuda_get_physical_device()`.  Identity when one library
serves the whole visible set.

**Credit** @briansp2020 (BF16 dense MMB, the NVFP4 LUT dequant, the MXFP4 LUT dequant at r409), @overdoingism (the
down epilogue's rounding), @noctrex (the RDNA3_0 routed stand-down, issue #385).  Issue #408 (the scaled down) is
@briansp2020's report: it named the operand and the layout dependence, and the per-expert/per-tensor forms follow its
description.

### `0007` — F3 · the small kernels

**r656 NemoChonk prefill promotion.**  Carries the prefill hyper-connection read/write + RMS_NORM + BF16 src1 fusion (`nmx_hc_read_norm_prefill_f32`, kill switch `GGML_CUDA_FUSE_HC_PREFILL_NORM=0`), the 128-thread GDN front form in `unary.cu` (`GGML_CUDA_GDN_FRONT_128T=0` restores the 256-thread form), the narrow RDNA4 `rms_norm_f32` one-warp form (`GGML_CUDA_RMS_NORM_NARROW=0`), the prefill GDN tail fusion (`nc_gdn_tail_prefill_kernel` in `norm.cu`, `GGML_CUDA_GDN_TAIL_PREFILL=0`) and the top-k helper changes.  Exact rows `r656-nemochonk-hc-prefill-norm` / `-gdn-front-128t` / `-rms-narrow` / `-gdn-tail-prefill`; details and evidence: 261226.024 amendment above.

**r573 amendment (contributor PR #566, @zhq445078388).** `stage_gather` requests the ring slot as `total + tail_zero` so a quantized device slice's `MATRIX_ROW_PADDING` tail fits.

**r571 amendment (issue #571) -- declaration fixes follow the moved API; unused constants removed.**  The `ggml_flash_attn_ext_add_kq_derived` / QSA setter fixes moved with the declarations into `ggml-ext.h` / `ggml-qsa.h`.
*+7081 / −594 · 137 files · absorbed r382 08 (42 %), 10 (12 %)*

**r531: the RDNA few-row MMQ WMMA arm is deleted (no tombstone).**  The block owns `mmq-few.cu` and carried D112's
RDNA3_5-only default-on policy override; r531 reproduced the unpinned gfx1151 width-probe failure, measured that the
uniform W=1 extension costs ~25 % decode, and deleted the arm, its quantizer WMMA layouts/helpers and the
`GGML_CUDA_MMQ_FEW_WMMA` variable (retirement row in `FILE-SET-RETIREMENTS.tsv`).  NVIDIA's non-WMMA few-row path is
untouched.  Details and the all-arch gate table: 261215.007 amendment above; `DIAGNOSTIC.md` §34.2; `INVARIANTS.md`
r531.  **r584 restores the arm for the 9..16-column class only** (261221.015 amendment; `DIAGNOSTIC.md` §34.3):
W=1..8 remains the single MMVQ family, the retired env stays unread.

**r442 (contributor PR #438, @briansp2020): a pipeline fill waits on its OWN backend's slot, not on the
buffer's previous filler.**  This block owns the scheduler's fill helper (`sched_pipe_issue`, where the ring slot
is asked from the backend's `stage_buffer` hook), and the wait that precedes that ask named
`sched->pipe_backend[buf]` -- the backend of the buffer's last *successful* fill.  Each backend has its own slot
memory, but the pipeline's slot INDEX is shared, so on a **layer split with an odd depth** slot `b` is filled
alternately by the two devices' backends and that name is the other device on every second fill: the fill bound a
cross-device stream event and, worse, never ordered against its own slot's last reader (an overwrite race whose
window is the consumer's in-flight compute; measured live on stock r441, 9 such waits in one 117-split prefill at
depth 3).  The wait now names `split->backend_id` -- the backend whose slot memory this fill is about to write --
which is also the backend that recorded that slot's free event.  Text-neutral by construction and measured so (one
greedy hash across the pipeline-on, pipeline-off and refused-fill arms); the class's gate arm is section **E** of
`scripts/gate-stage-keepup.sh`, and the refused-fill half is `INVARIANTS.md` r442.

**r426 (GitHub issue #431): the HC16 BF16 side copy is filled on the strided unary path -- the producer that made
HC16 corrupt a long prefill.**  This block owns `ggml_cuda_op_unary`'s HC16 producer support, and that support was
wired into the contiguous kernel only: for a **non-contiguous** source the op reserves the producer slot
(`ggml_cuda_mmb_reserve_auto`, which publishes `(root, data, n)` in the slot) and launches
`unary_op_kernel_strided`, which -- since upstream PR #29781 split the unary kernels -- took neither `dst16` nor
`store_f32`.  The slot was therefore published and never written, and the consumer GEMM (`mmb_bf16_activation`,
matching on root/data/n) read **uninitialised memory** instead of converting the F32.  The qwen4exp hc gate's
activation is exactly that shape on a merged-layout GGUF (upstream #31028 folds `hc_down|hc_inject` into one tensor,
so `build_hc_mix` slices a row view and `ggml_silu` of it feeds the gate GEMM), i.e. it fires on every prefill at or
above `mmb_min_t` -- the r425 `64 x 3` corruption.  The kernel now takes both arguments and performs the same
`if (store_f32) dst = ...; if (dst16) dst16 = unary_f2bf(v)` as the contiguous one (a strided *source* still has a
linear destination, so the copy's element order is the tensor's own), and the dispatcher passes them for
F16/BF16/F32.  With HC16 off it is byte-identical (verified against the pre-fix binary).  `GGML_CUDA_MMB_HC16_SKIP_FILL`
(a DIAGNOSTIC fault hook, `DIAGNOSTIC.md` §10) keeps the pre-fix behaviour available so `scripts/gate-mmb-hc16.sh`
(gate 54, re-cut to a positive oracle) keeps a non-vacuity control.  The audit of the class -- every other slot and
`bf16_src1_cache` producer fills what it publishes -- is in `archive/work/hc16-slot-lifetime/README.md` §9.

**r415 (PR #417, co-author @briansp2020): two additions.**  `norm.cu`'s `l2_clip_f32` gains a `has_kv` arm that
writes Inkling 2's K and V F16 cache rows with `k_set_rows`' cast (the K row cast from the value READ BACK from
`dst` — casting the register value let clang contract the store into an FMA and round the second use separately,
moving the cache at KLD 1e-3), plus `ggml_cuda_op_l2_clip_kv`.  And `ggml-cuda.cu`'s `MUL_MAT_ID` MMVQ fold line
carries the r415 `scale_arm` call — the site first exists in this block, so the call arrives with it (the predicate
itself is block `0001`'s).

| lines | file | what it is |
|---:|---|---|
| 941 | `ggml/src/ggml-cuda/mmvq.cu` | the k-split mat-vec body and its row/block parameters |
| 989 | `tests/test-backend-ops.cpp` | the op matrix (the delivery's own expectations, incl. the TQ and FA arms, the GDN snapshot/replay classes) |
| 800 | `ggml/src/ggml-cuda/norm.cu` | the norm kernels (+ the one-warp narrow RMS_NORM arm) |
| 524 | `ggml/src/ggml-cuda/rope.cu` | the rope kernels (fwht/rotate arms, the 2-D/NeoX variants) |
| 454 | `ggml/src/ggml-cuda/unary.cu` | the unary/activation kernels |
| 387 | `src/models/qwen4exp.cpp` | the model's graph-level small-kernel plumbing |
| 364 | `ggml/src/ggml-cuda/mmvq-ksplit-body.inc` | the shared k-split body (included by several arms) |
| 363+246 | `tests/test-recurrent-state-depth.cpp`, `test-logits-width-probe.cpp` | the state-depth and width-purity probes |
| 232 | `ggml/src/ggml-cuda/norm-gated.cu` | the fused norm+gate kernels |
| 212 | `ggml/src/ggml-cuda/ple-conv.cu` | the PLE conv kernel |
| 207 | `ggml/src/ggml-cuda/ggml-cuda-gdn-arms.cu` | the arms' remaining GDN entry points |

… plus ~90 small-kernel files and instance lists (set-rows, getrows, argsort, top-k, ssm-scan, concat, pool,
convert, the `unary*`/`norm*` variants).

**Knobs** `GGML_CUDA_RMS_NORM_VEC`, `GGML_CUDA_DISABLE_NORM_Q8_1`, `GGML_CUDA_DISABLE_ROPE_*`,
`GGML_CUDA_DISABLE_L2_NORM_PAIR`, `GGML_CUDA_DISABLE_CONCAT_REORDER`, `GGML_CUDA_CONCAT_VERIFY`,
`GGML_CUDA_DISABLE_L2_NORM_PAIR`, `GGML_CUDA_FUSE_CPY_BATCH`, `GGML_CUDA_GRID_STALL_PAD`.

**Notes** the instance lists here are generated (`generate_cu_files.py` is mode 755 and is part of the tree — a
mode-only change is invisible to `git diff --text` but not to the tree hash).  `tests/test-backend-ops.cpp`'s two
**GDN classes** are the op matrix's hardest surface and the place an auto-merge silently degrades: they must keep
the delivery's `K`, `op_desc`, `run_whole_graph` and `max_nmse_err` members (a class that loses `K` binds a `bool`
to it and aborts at graph build, `INVARIANTS.md` T-3), and upstream's six `K == 1` fused-cache shapes sit beside
the delivery's `K > 1` ones (re-base 261130, hop 2 / `A079`).

**This block carries FIVE split definitions whole since r400, not one.**  `ggml_flash_attn_ext_add_kq_derived`,
`ggml_flash_attn_qsa_set_packed`, `ggml_flash_attn_qsa_set_kv_idx`, `ggml_flash_attn_qsa_set_prec` and
`ggml_kv_pool_set_page` (all in `ggml/src/ggml.c`) had their **body** in block `0000` and only their **signature
line** here, so those five block-`0000` trees were not compilable translation units — a `T-2`-class split that
shipped from r385 and that no gate can see (there is no per-block build contract since r332, and
`check-block-closure.py` asks about symbols, not about a definition's head).  All five moved whole into `0007` at
the r400 re-cut, which changes no byte of the final tree; their `ggml.h` declarations and every call site were
already here.

**Gate** `gate-norm-rows-alias.sh`, `gate-glu-inplace.sh`, `gate-grid-stall-pad.sh`, `gate-fusion-alias-copy.sh`,
`gate-prefill-logits.sh`, `test-logits-width-probe` (the band-purity oracle).

**Credit** @burnoutIA (the fused MoE / k-quant decode trailers), @jstamagal (the BF16 `RMS_NORM`+`MUL` abort).

**r462 (PR #458): `test_flash_attn_qsa`'s `build_graph()` hunks land here.**  This block defines the struct and its
`qsa3` packed machinery, so the natural-view build and the `set_packed` change are this block's lines while the case
list that exercises them is `0004`'s (above).  One TU, two blocks — `AGENTS.md`'s layer rule.

**r465 (PR #444, register @briansp2020): the verify-width norm + gate -> Q8_1 kernel and the row-split concat.**  Two
of the five qwen4exp folds: (a) `unary_gated_q8_1_norm_kernel` now reads its gate operand at
`token * nb[2] + head * 128 + col`, so the merged qkvz `z` is accepted at an MTP verify width (its token stride is the
whole `[q k v z]` row, which `ggml_is_contiguous` and the UNARY + MUL rule declined), and the norm branch is factored
into `gdn-norm-gate.cuh`'s `gdn_ng_*` helpers plus `ggml_cuda_mm_q8_1_entry` so the GDN launch and the gate kernel
compute the same Q8_1 bits; (b) `concat_non_cont` splits a row over up to `256 / rows` blocks when there are fewer
than 256 rows, which is the `rs_replay` conv tail at the verify width.  Kill switches
`GGML_CUDA_GDN_NORM_GATE_ZSTRIDE=0` and `GGML_CUDA_CONCAT_SPLIT=0`; `DIAGNOSTIC.md` §49.

**r466 (PR #465, @zhq445078388): `ggml_backend_cuda_comm_flush` and its registry entry.**  One non-blocking
`hipStreamQuery` per rank's compute stream, registered only under `_WIN32 && GGML_USE_HIP`, and a no-op when the comm
context has no internal pipeline (`ar_pipeline == nullptr`, i.e. every mixed-architecture set).  261209.009
amendment.

**r525 (contributor PR #514, @zhq445078388): `dev_tmp` is skipped when the host-staged large kernel owns the large path (and on 3+ ranks).**  `GGML_CUDA_AR_LARGE_KERNEL=0` restores the 2-rank allocation; `INVARIANTS.md` r525.

**r572 amendment (contributor PR #565, @zhq445078388).**  `wddm-mem.cu` factors the thread-safe `D3DKMT` VMI proc cache (`wddm_vmi_api`) and adds `wddm_local_vmi_avail()` (LOCAL segment-group `Budget - CurrentUsage`); a later block clamps `wddm_free()` to it on discrete GPUs.

### `0008` — F3 · the expert-cache engine

**r571 amendment (issue #571) -- backend interface initializers name the appended fields.**  Meta/CPU/RPC `ggml_backend_device_i` / `ggml_backend_i` initializers add `mem_pool_separate` and `moe_cache_pass_view` (missing-field warnings, zero behaviour change).
*+14574 / −24 · 28 files · absorbed r382 09 (37 %), 12 (37 %), 15 (63 %)*

**261214.013 amendment (contributor PR #502, @zhq445078388) -- the host-pool ceiling logs name the ceiling that bound.**  `g_pool_ram_cap_src` (`0` = `MOE_HOST_POOL_RAM_PCT`, `1` = `MOE_HOST_POOL_WIN32_SHM_PCT`, `2` = the WDDM 30 % fallback) and `g_pool_ram_cap_win32_pct` record which ceiling set `g_pool_ram_cap`; `pool_ram_cap_desc()` feeds the `pool_clamp_slots_to_ram()` line and both `pool_report_layout_once_locked()` budget strings, with `scaled[144]` / `budget[320]` widened for the longer Windows text.  Non-Windows/non-HIP builds keep source `0`, so the Linux strings are unchanged (`INVARIANTS.md` r520).

**261214.003 amendment (contributor PR #500, @zhq445078388) -- the WDDM pinned-pool cap sees the other GPUs' VMM slabs.**  In `pool_ram_cap_locked()`'s Windows block, `ggml_cuda_slab_mapped_bytes_other(cur_dev)` is added to the adapter's resident figure before the 70% clamp, so a multi-GPU `GGML_CUDA_SLAB=1` slab pair and the pinned host pool stay under the WDDM shared cliff.  The fold passes `ggml_cuda_get_device()` (the device-table position) rather than the raw `cudaGetDevice()` runtime ordinal r401's per-arch filter renumbers (`INVARIANTS.md` r515).  Compiled out on Linux/CUDA.

| lines | file | what it is |
|---:|---|---|
| 13181 | `ggml/src/ggml-cuda/moe-expert-cache.cu` | the engine: residency and the LFRU, the slab's arena rules, the fill transport (buffered/DIO/qd1/bulkbuf), the gather, the take-over promise, the census |
| 566+72 | `gtt-expert-store.cu`, `.cuh` | the UMA store's CUDA side: the region, the slot storage, the prefill stream |
| 462 | `ggml/src/ggml-cuda/moe-expert-cache.h` | the engine's contract (the hooks the dispatcher and the loaders use) |
| 240 | `ggml/src/ggml-cuda/ggml-cuda.cu` | the dispatcher's engine seam lines |
| 18+14+8+8 | `ggml-backend.cpp`, `ggml-backend-meta.cpp`, `ggml-backend-impl.h`, `ggml-cpu/ggml-cpu.cpp` | the engine's iface and CPU-side seams |

**Knobs** `MOE_EXPERT_*` (cache size/heatmap/placement, the take-over faults, the alias role check, the gather mask
and split), `GGML_CUDA_SLAB_RESERVE_MIB`/`_SLAB_STATS`, `MLOCK`/`LLAMA_HOST_MASTER_*`.

**Notes** the engine is default-on only where it pays: on a discrete GPU the store/arena is inert by measurement.
**This is the delivery's PRIMARY MoE cache and it must stay the one that is active** (`DECISIONS.md` D202 and its
2026-12-07 amendment): upstream's separate `llama_moe_cache` (`src/llama-moe-cache.cpp`, `--moe-cache-mib`) may
co-exist in the same tree, but it is dormant by default (`cparams.moe_cache_size == 0`) and must never become the
default path, share a residency policy with this engine, or replace it.  Three names, one subject — `TRAPS.md` T-62.
Residency selects the MoE kernel set, and the sets are not bit-identical — pin `MOE_EXPERT_HEATMAP=load` on any
fresh-process comparison (`GREEDY-PURITY.md` §89).

**r410 (issue #415): the engine's device switches take a TABLE POSITION, and `device_guard` was handing it to
`cudaSetDevice` raw.**  `t.device`, `g_device` and `dr_device` are table positions (they come from `ctx->device`),
so on an arch-filtered table `device_guard(0)` made a DIFFERENT GPU current while the arena, the fills and the
gather were issued for the served one — a wrong-device bug with no crash to announce it.  The guard,
`moe_cache_shared_pool_device`'s `cudaGetDeviceProperties`, the self-test's save/restore and the "fills on the
wrong device" warning now translate through `ggml_cuda_get_physical_device()`.  Identity when one library serves
the whole visible set.

**r416: the few-row WMMA arm's rationale, the model-shape op oracle, and a `-Wreorder` fix (`TODO` #406).**  The arm's
policy comment in `mmq-few.cu` claimed the kernel was **wrong on RDNA4**; that verdict is refuted (the kernel and its
RDNA4 fragment layout are correct: `MUL_MAT` **2936/2936** with the arm forced on for all four types on gfx1201 and
gfx1100, coherent text) and the comment now records the two real reasons the arm ships on RDNA3_5 only: the band-purity
exception D112 accepted for that arch, and the measured window (1.07-1.54x slower at n = 3..4 against this delivery's
MMVQ, 0.43-0.80x at n = 8, level at n = 9..16).  **r531 supersedes the "ships on RDNA3_5 only" decision**: it
removed the exception and deleted the RDNA WMMA arm/quantizer layouts/env outright (no tombstone; the 60 model-shape
cases stay as generic `MUL_MAT` coverage).  `tests/test-backend-ops.cpp` gains the **60 model-shape `MUL_MAT`
cases** the row owed (4 types x n = 3/4/8/9/16 x the 27B `m`/`k`, the ffn transposes included; eval **and** perf list),
so a wrong few-row launch is visible without a model run.  Also here: `test_flash_attn_ext`'s constructor now
initialises its members in DECLARATION order (`mask_heads`/`mask_padded` before `derived`/`derived_hole`/`mask_hole`),
which silences the `-Wreorder-ctor` warning the release tree emitted at `tests/test-backend-ops.cpp:10687` -- a
warning, no behaviour.

**r471 (contributor PR #443, `@briansp2020`): the decay clock's step is a POLICY CALL, and this block carries the lag plumbing that lets it be one.**  The
LFRU decay unit used to be a routed ID: `access_locked` ticked `t.clock` per id, `used` is not deduplicated over
tokens, so `MOE_EXPERT_CACHE_PERIOD` halved every `PERIOD / n_used` *tokens* at any call width — and neither the docs
("in tokens") nor the source comment ("decode steps") described that.  The clock now advances once per decode policy
call (`decay_call_locked` at the head of each of the two access loops), so the knob means one thing at every width.
**The hunks sit where the lines they edit live**: `0012` carries the policy itself (the `dclock`/`last_ddecay` fields,
`g_decay_per_call`, `parse_env`, `halve_counts_locked`/`decay_call_locked` and the `access_locked`/eager/device-remap
call sites — its own text), and this block carries only the `dr_lag_nused` plumbing the one-call-late loop needs (the
field, and its reset at every site that resets `dr_lag_n` / publishes a lag).  A declaration must not land LATER than
its readers, which is what put the declaration group in `0012` (the exit-census globals that open its `g_period` hunk
are `0012`'s text) — `INVARIANTS.md` r471.  Kill switch `MOE_EXPERT_CACHE_DECAY_PER_CALL=0` restores the per-id clock
exactly.  Measured neutral on this box (see the benchmark record); `gate-host-pool.sh` 61/61 at both
`GGML_MOE_DEVREMAP` arms.

**r474 (issue #471): the remap may only serve a table whose TYPE the routed-expert MMVQ kernel is instantiated
for.**  The cold id space (`slots + e`) exists in one kernel, so a host expert table of any other type (BF16/F16/F32,
and the TQ types `mmvq.cu` does not instantiate - an unsloth "UD" quant keeps its last layer at higher precision, which
is how it surfaced) is pinned at its FULL slot count and served as **identity**, or it runs uncached; never at a
partial count, which is the arena-plus-remap state its type cannot resolve.  `moe_cache_type_remap_servable`, the
`table_t::need_full` latch, the placement in `alloc_all_locked` and the three guards (eager hook, device remap,
`moe_cache_get_table`) are here; block `0012` carries the budget holdback hunk.  See the 261210.017 amendment.

**r440 (issue #440): the priming sizing says how much of the slab's reserve it is NOT handing to the arena.**  The
`MOE_EXPERT_CACHE_SIZE_AT_PRIME=1` default cannot run `slab_extend` (r74: the extension would map the reserve before
the first wide prefill's graph exists), so whatever the reserve did not need stays unmapped for the whole run and
nothing said so -- which is why `MOE_EXPERT_CACHE_SIZE_AT_PRIME=0` read as a mandatory workaround rather than a trade.
`alloc_all_locked` now logs the withheld size once, with the knob that reclaims it, when it is at least 512 MiB.
Measured after the r440 reserve fix (one RX 7900 XTX, Qwen4-35B-A3B UD-Q4_K_M, MTP n2, `-ncmoe 14`): arena
5545.3 -> 6483.8 MiB and 112.5 -> 117.4 t/s decode with `=0`, i.e. **+4 % for paying the sizing and seed on the first
request** -- the same comparison read 3042.8 -> 6483.8 MiB before it, because the withheld VRAM was mostly the
double-charged draft weights (`INVARIANTS.md` r440 item 3).

**Gate** `gate-host-pool.sh` (13 arms incl. the fill faults and the placement read queue), `gate-moe-promise.sh`
(a promise's lifetime), `gate-fusion-alias-copy.sh`, `gate-kv-residency.sh`'s multi-device section,
`gate-prefill-logits.sh` on the MoE shape.

**Credit** @plchldr (the `-sm layer` garbage-prefill / event-ordering fix), @xxyygt (the MoE device-remap findings).

**261227.020 amendment (r667, covering host-pool partial repair) -- a PARTIAL covering host pool uses the sub-mirror current-routing repair path.**  `devremap_pinned_partial_repair_locked()` generalises to `devremap_partial_repair_locked(t)` (pinned partial masters unchanged; a covering pool `-lme mirror`/`--host-experts pool` with `t.slots < t.n_experts` joins them, gated by `MOE_HOST_POOL_PARTIAL_REPAIR` default 1 / `=0` restores the async cold map), and `devremap_submirror_job_locked()`/`devremap_ok_locked()` call it.  Placement path only (same expert bytes), exact (`r667-host-pool-partial-repair`, 0.000000 / 100.000 % vs `=0` on the NemoChonk Q8_K_XL mirror prefill point; covering-pool arms of `scripts/gate-moe-devremap-partial.sh` read submirror_repairs>0 and one greedy hash `16c01822b96f`).  The `devremap_prep_locked()` map-construction half is block `0012`.  `INVARIANTS.md` r667, `DIAGNOSTIC.md` §71, `WORKLOG.md` 261227.020.

### `0009` — F3 · TQ1_0/TQ2_0 on the GPU *(author: @overdoingism)*
*+718 / −0 · 4 files · absorbed r382 17 (75 %)*

| lines | file | what it is |
|---:|---|---|
| 691 | `ggml/src/ggml-cuda/tq.cu` | the ternary kernels: `MUL_MAT` (not `MUL_MAT_ID`), `GET_ROWS`, the per-Q8_K-block accumulation that reproduces the CPU's *unfused* mul+add |
| 18 | `ggml/src/ggml-cuda/tq.cuh` | the dispatch declarations |
| 8 | `ggml/src/ggml-cuda/ggml-cuda.cu` | the dispatcher seam + the TQ fusor's hook |
| 1 | `ggml/src/ggml-cuda/dequantize.cuh` | the fp16/fp32/bf16 dequantise rows for the two types |

**Knobs** `GGML_CUDA_TQ` (the kill switch), `GGML_CUDA_TQ_FUSE` (the decode fusions + the `graph_optimize` reorder),
`GGML_CUDA_TQ_CENSUS` (diagnostic).

**Notes** the bit-identity with the CPU's x86 AVX2 path is an **accumulation** property: ggml-cpu's mul/add is not
contracted, so the kernel's accumulation must be an unfused mul+add.  A `fmaf` there reads ~1e-14 on every `k>256`
and moves no hash — which is why the oracle is `test-backend-ops` with `LLAMA_TEST_OP_NMSE=1` and it must read
exactly `0` (`GREEDY-PURITY.md` §109).  This block is whole-cloth contributor PR #358, so the commit's author is the
contributor.

**Gate** `gate-tq.sh` (the NMSE-0 op oracle, the three-arm text identity default/`TQ_FUSE=0`/`TQ=0`, both censuses, the
non-TQ neutrality hash) plus `gate-lora-fusion.sh` and `gate-prefill-logits.sh` (the fusor sits in the dispatcher).

**Credit** @overdoingism — `author`.

### `0010` — F3 · the qwen4exp family

**r656 NemoChonk prefill promotion.**  Carries the new `ggml/src/ggml-cuda/lightning-indexer-topk.cu`/`.cuh`: the filtered/streamed lightning indexer + exact top-k op (`ggml_cuda_lightning_indexer_topk` / `_supported`, `li_topk_filter_kernel`, candidate/sample/bound/top-k, masked-key skip under `LLAMA_NEMOCHONK_INDEXER_MASK_SKIP=0`, K-tile bound + half2 pre-dequant under `LLAMA_NEMOCHONK_INDEXER_FILTER_OPT=0`, exact top-k tie rule), its CPU reference and dispatch (`ggml-cpu/ops.cpp`/`ggml-cpu.c`), and the NemoChonk model wiring of `LLAMA_NEMOCHONK_FILTERED_INDEXER`.  Exact rows `r656-nemochonk-indexer-mask-skip` / `-indexer-filter-opt` (the filtered-indexer family itself is part of the `r656-nemochonk-sparse-attn` family-switch row).  Details and evidence: 261226.024 amendment above.
*+5973 / −69 · 16 files · absorbed r382 11 (43 %), 12 (26 %)*

| lines | file | what it is |
|---:|---|---|
| 2374 | `ggml/src/ggml-cuda/hc-mix.cu` | the hyper-connection mix/combine kernels (the residual's [n_embd, hc, n_tokens] layout) |
| 1237 | `ggml/src/ggml-cuda/indexer-topk.cu` | the lightning indexer's top-k kernels |
| 1213 | `ggml/src/ggml-cuda/hyperconn.cu` | the hyper-connection chain's building blocks (normalize/inject/scale arms) |
| 766 | `ggml/src/ggml-cuda/indexer-score.cu` | the indexer's score kernels |
| 216 | `src/models/qwen4exp.cpp` | the model's graph builders (the HC chain, the QSA attention, the indexer wiring) |
| 167 | `ggml/src/ggml-cuda/lightning-indexer.cu` | the indexer's entry/dispatch |
| 82 | `ggml/src/ggml-cuda/dsv4-hc.cu` | the dsv4 hyper-connection kernel |

**Knobs** `GGML_CUDA_DISABLE_HC_*`/`GGML_CUDA_FUSE_HC_COMBINE_MIX` (the HC fusors), `GGML_CUDA_HC_UP_PRELOAD`/
`GGML_CUDA_HC_UP_ROWS`/`GGML_CUDA_HC_UP_FUSE` (the up/collapse path), `GGML_CUDA_HC_UP_CENSUS`,
`GGML_CUDA_HC_MIX_PIPE` (the RDNA3_0/RDNA4 launch pipelining),
`GGML_CUDA_HC_BLK16_DEBUG`, `GGML_CUDA_HC_*_PERSIST`, `GGML_CUDA_DISABLE_IDX_RELU_SUM`, `GGML_CUDA_QSA*`.

**Notes** a hyper-connection fusion must be *equivalent* to the unfused chain per weight class (the hc-down classes
differ), and the bf16 source cache / device `pool_stack` are shared with block `0001` — a change there owes
`gate-hc-base-copy.sh`.  **r432 (issue #433, register @mrkucuk): the fused up+collapse path admits the low rank-256
shape, and the combine→mixer matcher steps over weight VIEWS.**  The quantize-once path, the preloaded up rows and the
fused `hc_mix_up_collapse_q8` all required a low rank of 320 (`blocks_up == 10`), so Qwen4-35B-A3B (`blocks_up` 8,
`rpb_up` 8) took the generic `hc_mix_up_silu_dot<8, 8>` plus a separate collapse launch, 81 mixers per decode token.
`hc_mix_up_collapse_q8` is now templated on `(BPR, MAXI)` and instantiated 8/2 for that shape — its rpb-8 up rows reduce
one warp per row with `lane = 4*kblock + phase`, which is its own rpb-16 reference blocks' tree, so the gates, the mixed
row and its Q8_1 are bit-identical — and a new `hc_mix_up_collapse_q8_rows8` holds one `(row, phase)` per thread with the
butterfly's g-levels in registers (`GGML_CUDA_HC_UP_ROWS=0` takes the templated kernel, `GGML_CUDA_HC_UP_PRELOAD=0` turns
the shape off).  `ggml_cuda_hc_combine_mix_try_fuse` looked only at `i + 1`, but a post-#31028 GGUF stores
`[hc_down | hc_inject]` as ONE tensor that `qwen4exp.cpp` slices with two `ggml_view_2d`, so those VIEW nodes sat between
HC_COMBINE and HC_MIX and only the head mixer fused (1 of 80 per token); it now steps over view/no-op nodes and returns
`k - i`, so `hc_mix_combine_rms_gamma_q8` serves 79 of 80 (`GGML_CUDA_FUSE_HC_COMBINE_MIX=0` still disables it).  Both
rows kernels keep the butterfly in registers, so they reproduce `warp_reduce_sum<32>` only in the arms that apply the
offsets 16,8,4,2,1 (the RDNA DPP arm and the `__shfl_xor` fallback); a `-DGGML_HIP_WARP_REDUCE_UPSTREAM` build now falls
back to the reference-block emulation, which calls it — a latent gap on the 320 kernel before this change.
`GGML_CUDA_HC_UP_CENSUS=1` prints one INFO line per (up kernel, `n_tokens`) actually taken: every up kernel is
bit-identical, so an admission that silently stops matching reads the same text and the census is the only oracle for
the decision.  Measured interleaved (3 rounds, both kill switches as the control): tg128 **+13.0 %** at depth 0 and **+11.2 %** at
16384 on gfx1100 (7900 XTX, UD-IQ4_NL, `-ncmoe 39`), **+7.4 % / +7.3 %** on 3× gfx1201 (Q8_0, `-sm tensor`) and
**+5.4 % / +5.1 %** on gfx1151 (Strix Halo), the matcher being +2.7 %/+1.6 %, +2.4 %/+2.2 % and +1.1 %/+1.1 % of that;
text byte-identical to the unpatched build in every arm on all three arches and draft acceptance identical to the last
digit (17/89, same per-position rates), and the `-npl 1,4,8` batched arm +5.3 / +15.3 / +24.5 % TG with prefill flat.  **r455 (the issue #433 follow-up, register @mrkucuk): the file-side half of this win.**  These paths admit Q8_0 or float hc weights only, so a stock K/IQ quant of Qwen4-35B-A3B left all 80 trunk mixers on the unfused chain; block `0012`'s `llama_tensor_get_type_impl` now floors a `QWEN4EXP` `hc_` tensor at Q8_0 (float and Q8_0 unchanged, `--pure`/`--tensor-type` bypass), which is what makes a stock Q4_K_M reach this block's paths.  File-level A/B (the hc types are the only difference): tg128 97.97 -> 111.24 on 2× gfx1201, 113.54 -> 139.48 on gfx1100 and 61.09 -> 65.91 on gfx1151, mean KLD 0.389487 -> 0.090726 with same-top-p 75.294 -> 87.098 %, size +0.46 %; the full record is `benchmarks/2026-12-08-qwen4exp-hc-q8-floor.md`.  **r402 (issue #407): this block owns the conv fold's alloc deps.**  The in-place
recurrent-state exception (`gdn_conv_dst_is_state`) is what made the fold fire on qwen4exp, and its pointer comparison
was being asked BEFORE allocation, where every tensor of a Meta (tensor-split) buffer shares one sentinel pointer — so
the pre-allocation matcher declined the whole match and the fold registered **no deps at all**.  `gdn_conv_check` /
`gdn_conv_snap_safe` now take a `live` flag (false from `ggml_cuda_gdn_conv_pattern_at_concat`, which must be a strict
superset of the compute-time matchers and must use NO pointer-based rule), the `x`/`state` dep ends at `conv_out` (the
SILU the kernel writes, one node after the `SSM_CONV` it elides), a compute-time overlap decline is the defence
(censused under `GGML_CUDA_CONV_DEBUG`), and the kernel's `state` loses `__restrict__` because a snapshot destination
may BE that row.

**Gate** `gate-hc-fusions.sh` (all four mix/combine arms against the unfused chain, plus the up-kernel census arm and
its `GGML_CUDA_HC_UP_PRELOAD=0` control, graded against the file's own low rank, plus the r475 launch-pipelining
`pipe`/`pipe_off` pair and its text identity), `gate-hc-base-copy.sh`,
`gate-fusion-alias-copy.sh`, `gate-prefill-logits.sh` on the QSA shape.

**Credit** @briansp2020 (the qwen4exp hyper-connection chain, sequence parallelism, and the r475 Q8_0 mixer launch
pipelining of PR #462), @jstamagal (the BF16 HC abort report), @mrkucuk (the low-rank-256 up path, the rows8 kernel
and the view-stepping combine matcher, issue #433).

**r482 (PR #475, register @zhq445078388): `LLAMA_SEQPAR` defaults OFF on Windows, and only there.**  The split's
token-axis gathers are `hipMemcpyPeerAsync` calls, and WDDM grants no GPU-to-GPU peer access, so each of the graph's
80 gathers per 2048-token `Qwen4-35B-A3B` ubatch (2 per layer over 40 layers) is staged through host memory by the
display driver; the contributor measures the copies costing more than the halved token-local compute buys (2x R9700,
Windows 11 / ROCm 10.0: pp2048 2543 -> 3566 t/s and a 16K server prefill 2082 -> 3103 t/s with the split off).  On
Linux the split is a clear WIN — this repo's own A/B on 2x gfx1201 `-sm tensor` at `-b/-ub 2048` reads pp2048 5168
vs 4554 t/s (**+13.5 %**) and pp8192 5276 vs 4659 t/s (**+13.2 %**) for keeping it on — so the default is per
platform and `LLAMA_SEQPAR=1` forces the split on.  The not-engaged line distinguishes the platform default from a
value the user set, so a `-lv 4` census names which arm ran.  The whole change is inside `#ifdef _WIN32`: on every
other platform the compiled code is unchanged, which is the only neutrality proof available for a change no gate here
can build (`INVARIANTS.md` r482, the r479 instrument).  `gate-seqpar.sh` runs the Linux default and is unaffected; the
Windows arms are the contributor's and are recorded as theirs.

**r444 (D201): the two Qwen4 model-family adaptations moved in here.**  The temporary block `0301` (upstream PR
#33626) retired at the r444 re-base, and its two `src/models/qwen4exp.cpp` adaptations are this block's now, because
this block is what restructured that file: the dense (`n_expert == 0`) branch of `load_block` **falls through to the
MTP head** instead of returning early (upstream creates the nextn tensors outside its `load_block`, so upstream's
`return` is safe there and would silently drop the shared-loop head here), and `n_ff_exp` keeps
`std::max<int64_t>(n_expert_used, 1)` (a dense file has no expert FFN width and `n_expert_used` is 0 with it; the
base has the same guard, so the line is upstream's now).  Porting them **before** deleting the block was the whole
point (`TRAPS.md` T-61).  A Qwen4-35B-A3B checkpoint now loads from the base with no temporary block
(`gate-evidence.sh show --tree e5fa872a`, `qwen4-load`: `sha=791f304ef947`); the **dense** half has no checkpoint on
this box, so it is a review read and an accepted limitation, not a test.

**r441 (PR #437, register @briansp2020): the BF16 hc mixer at low rank 256, and the shared-expert gate folded into the combine + mix.**  Two bit-identical decode items on this family.  (a) The BF16 `GGML_OP_HC_MIX` arm replayed the chain only at `hc_lr == 320` (Flash-Next GSQ), so Qwen4-35B-A3B (2048 embd, hc 4, rank **256**) ran the chain for all 80 mixes per token; `hc_mix_bf16_up_collapse` / `_collapse2` now take the mmvf block size as a template value (`vblock` 160 at rank 320, **128** at 256, `nv` = 5 or 4 virtual warps, with the 4-warp closed-form second butterfly `(w0 + w2) + (w1 + w3)`), the rank-256 up launch uses 320 blocks (7 rows each) instead of 256 x 8, and the graph gate / `supports_op` / launcher require the shapes the kernels replay (`n_embd >= 1024`, `hc_dim % 512 == 0`).  Rank 320 launches exactly as before; the stand-down is the pre-existing `LLAMA_HC_MIX_BF16=0`.  (b) The shared-expert gate (`MUL_MAT(ffn_gate_inp_shexp [K,1], hc_mixed) -> SIGMOID -> MUL -> ADD(moe_out)`) ran one `mul_mat_vec_f` launch per layer and its ADD is the `block_out` the next `HC_COMBINE` + `HC_MIX` fusion reads, so the launch is dropped and the combine kernels (template `SHG`) recompute it as that launch's own 256-thread block and form `moe_out + shexp * sig` with contraction off (`GGML_CUDA_FUSE_HC_SHEXP_GATE=0` restores the launch; `GGML_CUDA_HC_SHEXP_LOG=1` prints `hc_shexp_fold: …` once per band).  It declines on another reader or an output ADD, a non-256-thread replaced block, a broadcast shape, or the BF16 hc streams.  `GGML_CUDA_HC_UP_CENSUS=1` now also names this arm's up kernel (`up=bf16-lowrank256` / `up=bf16-band320`), because every one of these is text-invisible.  Measured (gfx1201 3x R9700 `-sm tensor`, Qwen4 Q8_0): tg128 94.97 -> 97.91 t/s (+3.1 %); a rank-256 **all-BF16-hc** requant 76.1 -> 87.0 (+14.3 %), and on gfx1100 (1 card, `-ncmoe 24`) 107.8 -> 134.8 (+25.0 %); Flash-Next rank 320 flat.  Text and prefill logits byte-identical (`DIAGNOSTIC.md` §45, `INVARIANTS.md` r441; `gate-hc-fusions.sh` on both hc classes).

**r475 (PR #462, register @briansp2020): the Q8_0 mixer's launches pipeline the DRAM the next one will read.**  On RDNA3_0 and RDNA4 at the qwen4exp shapes (`n_embd` 2048, `hc` 4, low rank 256, `hc_dim` 8192) three of the four launches of the fused mix/combine path were serialised against their own weight fetch, so the mixer's DRAM sat idle while it computed and then blocked while it read.  Each is now overlapped, bit for bit: the combine runs a loads-first instantiation (KN = 2, every input load at kernel entry, before the SHG gate dot / the comb stores / the block reduction) and its blocks past `hc` prefetch `w_down` into L2 for the down launch; the down dots' K loop takes `blocks_per_row` as a compile-time 256 so it unrolls and every thread's weight / Q8_1 loads are in flight together, and the leading blocks of that launch prefetch `w_up`; and `v = silu(lo/hc)` + its Q8_1 move from the down launch's finisher blocks (which end with a counter + reload tail) into the rows8 up launch (`hc_mix_up_collapse_q8_rows8<NT, true>`, one warp per Q8_1 group, the finisher's arithmetic verbatim).  `GGML_CUDA_HC_MIX_PIPE=0` restores all four previous kernels.  **The census is the load-bearing half**: every value is bit-identical, so no text arm can see this path stop matching, and `GGML_CUDA_HC_UP_CENSUS=1`'s line now carries `pipe/kn/pfc/bpr/pf/qv` — `gate-hc-fusions.sh` grades that set (full on RDNA3_0/RDNA4 at a q8 lowrank-256 shape, all-zero under the kill switch with the shipping default's text, `pipe=1` with every sub-path 0 on a shape the gates do not cover, `pipe=0` on any other arch).  Measured interleaved, one card each: **+3.6 %** plain decode on gfx1100 (7900 XTX, UD-Q4_K_XL, two prompts x 6 replies x 256 tokens, 3 loads/arm, the kill-switch arm == stock to 0.03 %) and **+0.6-0.7 %** MTP-3 on gfx1201 (one R9700); text and draft acceptance identical in every arm, the width probe (P 2048, ub 512, widths 1..8) reads one 32-line md5 with zero maxdiff on both arches, 0 GPU faults.  The candidate came in RDNA3_0-only on a 2 x R9700 `-sm tensor` arm that read ~1 % slower **with the draft acceptance moving** — multi-device MTP acceptance is not a reproducible oracle here (`INVARIANTS.md`), and the single-card arm is a small win, so RDNA4 is in the gate (`DIAGNOSTIC.md` §52).

**r462 (PR #458, register @zhq445078388): the fused indexer's rotation is bit-identical to `ggml_rope_multi` (`TODO` #459 closed).**  `indexer-score.cu` rotates `(x0, x1)` by `theta` in two places — `indexer_score_kernel`'s pass 3 and `indexer_fill_kernel` — and neither carried the `#pragma clang fp contract(off)` that `rope.cu` has carried since issue #67, so clang fused `x0*cos - x1*sin` into FMA and the fused score and the derived-pool fill sat **1 ULP** off the per-op chain's `ggml_rope_multi` output on ~15 % of the rotated channels.  Over the QSA layers' hard `top_k` selection that flips borderline blocks: measured against the chain, the opt-in prefill pool read +0.0040 (f16) / +0.0055 (bf16) / +0.0061 (q8_0) mean KLD, which is why `LLAMA_QSA_PREFILL_POOL` shipped OPT-IN at r456.  Both rotation sites and `indexer_score_rope_yarn()` now scope the same pragma (leaving pass 4's `mmvf` contraction alone), and `indexer_score_rope_yarn()` gains the YaRN term `mscale *= 1.0f + 0.1f*logf(1.0f/freq_scale)` that `rope.cu` applies.  The block also gains the op's **CPU reference** (`ggml_compute_forward_indexer_fill`, multi-threaded over the rows `rng[from, lim)` selects, rows outside the range untouched) and the `INDEXER_FILL` `test-backend-ops` cases: full and incremental (`[32, 96)`) sentinel checks over six K types, multi-stream, and YaRN, plus whole-graph `vs_chain` cases at a 5e-8 (sub-1-ULP) limit on ROCm/CUDA.  Measured on gfx1201: `-o INDEXER_FILL` **22/22** on ROCm (every `vs_chain` case `err = 0`) and **22/22** on CPU; `-o INDEXER_TOPK` 14/14 and `-o FLASH_ATTN_QSA` 33/33 unchanged; and `LLAMA_QSA_PREFILL_POOL=1` against the chain now reads **mean KLD -0.000000 / same-top-p 100.000 %** at f16 AND at q8_0 (ctx 4096, chunks 2, `-device 0,1,2 -sm tensor -ncmoe 48`, Qwen4-35B-A3B Q8_0), where it failed the 0.005 limit before.  `INVARIANTS.md` r462, `WORKLOG.md` 261209.001.

**r514 (PR #516, register @briansp2020): the fused hc mixer takes a Q6_K up weight at low rank 256; exact
default-on at r564.**  Qwen4 UD-IQ4_XS stores `hc_attn_up` / `hc_ffn_up` as Q6_K (256 x 8192) beside a Q8_0
down/inject, so the Q8_0 arm declined and every mixer ran the unfused chain.  `hc_mix_up_collapse_q8_rows8` gains a
`Q6K` template arm; a Q6_K up always takes the rows8 kernel (the Q8_0 A/B knobs `GGML_CUDA_HC_MIX_PREQ` /
`_UP_PRELOAD` / `_UP_FUSE` / `_UP_ROWS` do not apply to it), and `LLAMA_HC_MIX_Q6K=0` keeps the chain.  Gates widened
with the same rank-256 shape predicate: `supports_op`'s `GGML_OP_HC_MIX` case, `ggml_hc_mix`'s constructor
(`ggml.c`), the **CPU Q6_K-up reference** in `ggml-cpu/ops.cpp` (so a CPU fallback does not abort), the combine+mix
matcher (`ggml_cuda_hc_combine_mix_fusable`), and `test-backend-ops`' `HC_MIX` / `HC_COMBINE_MIX` Q6_K-up cases at
nt = 1..8 (62/62 and 23/23 with `HC_MIX_PIPE=0`).  `GGML_CUDA_HC_UP_CENSUS=1` prints `w_up=<type>` at the END of its
`hc up:` line, and `scripts/gate-hc-fusions.sh` learns the class (`census` requires a `w_up=q6_K` line, `census_off`
stands down with `LLAMA_HC_MIX_Q6K=0`).  **r564 (audit A1): the Q6_K fused mixer is now exact and default ON.**
`hc_mix_down_dots_exact<NT,NW,BPR>` replays the chain's Q8_0 down dots (per-arch nwarps 1/2/8, same item mapping and
reduction order, BPR=256 unrolled K loop, hoisted weight block, `w_up` L2 prefetch blocks), `hc_mix_quant_v_exact`
covers the QV=false path, the Q6_K up dot selects the same entry point per arch/build as the chain dispatch, and the
collapse followed `cparams.fused_dsv4_hc_pre` via `ggml_hc_mix_set_dsv4_pre` (op param 3, `__fmaf_rn` when the chain ran
DSV4_HC_PRE) at r564.  **r566 (audit A3) made the collapse and both DSV4 ops non-contracted** (the chain's separate
MUL/ADD roundings) and retired the setter, so the collapse no longer needs the FMA flag; `LLAMA_HC_MIX_Q6K` stays
default ON.  Default vs chain is 0.000000 / 100.000 % on gfx1201/gfx1100/gfx1151; full record `DIAGNOSTIC.md` §59,
`GREEDY-PURITY.md` §123, `benchmarks/2026-12-18-hc-mix-q6k-exact.md`.

**261219.001 amendment (r567, correctness audit A2):** `hc-mix.cu` Q8_0-up fused mixer made bit-identical to the
chain: `hc_mix_down_dots_exact` shared by Q8_0-up/Q6_K-up with per-arch chained ksplit nwarps, optional `y_v`
finisher and `BPR=320` template; `hc_mix_up_collapse_q8_exact<NT,QV,Q6K,BPR>` BPR 8/10 with the BPR-10 two-warp
`x[a] = d[a] + (a<2 ? d[8+a] : 0)` reduction; census `band320-rows-exact`; `ggml.h`/`ggml.c` comments; `qwen4exp.cpp`
comment in block `0012` (see the 261219.001 amendment above).

**261227.020 amendment (r667, decode-width fused indexer) -- the filtered indexer gains a decode-width (`tokens <= 7`) warp-cooperative path, gated by `LLAMA_NEMOCHONK_DECODE_INDEXER=0`.**  `LI_TOPK_DECODE_MAX_TOKENS 7`; `li_topk_decode_sample_kernel` / `_filter_kernel` (one block per 64-key tile/row, score arithmetic matching `lightning_indexer_kernel_vec`), `li_topk_decode_merge_kernel` (parallel block-prefix scan over per-tile candidate lists), `li_topk_decode_select_kernel` (4-bit ballot radix select emitting ascending key indices for VALID rows) and `li_topk_decode_sort_invalid_kernel` (sorts the rare non-VALID rows); `li_topk_launch_typed()` selects it at `n_batch <= 7` and disables the derived K-tile bound / half2 pre-dequant there; `GGML_CUDA_DISABLE_GRAPHS`-independent census skips its host-side sync under graph capture (`ctx.capturing`, prints `stats_available=0`); the forced-fallback decode arm marks `row_flag` non-VALID so `sort_invalid` still orders it; the **CPU reference** in `ggml-cpu/ops.cpp` emits ascending key order at `q->ne[2] <= 7` (matching the GPU decode contract the graph relies on to skip the rows argsort).  Exact row `r667-nemochonk-decode-indexer` (decode-width ub=1 point 0.000000 / 100.000 %; op oracle decode cases n_tokens 1/4/8 ALL PASS).  The graph wiring is block `0012`.  `INVARIANTS.md` r667, `DIAGNOSTIC.md` §71, `WORKLOG.md` 261227.020.

### `0011` — F4 · the fusion extension
*+5940 / −2682 · 22 files · absorbed r382 10 (20 %), 12 (8 %)*

| lines | file | what it is |
|---:|---|---|
| 3667 | `ggml/src/ggml-cuda/ggml-cuda-try-fuse.cu` | the ordering TU: one `ggml_cuda_try_fuse()` that runs the matchers in a fixed order and launches the first arm that claims the node (the conv1d/RMS/top-k-MoE/verify/GDN-arms fusions) |
| 300 | `tests/test-fusion-gate-beta-multiseq.cpp` | the multi-sequence gate-beta fusion equivalence test |
| 24 | `ggml/src/ggml-cuda/ggml-cuda-try-fuse.cuh` | the dispatcher's surface (the entry, the predicates, the gather index) |
| 13 | `ggml/src/ggml-cuda/ggml-cuda.cu` | the graph loop's one call into the dispatcher |

… plus 2-line seam edits in the family TUs the matchers ask (`mmvq.cu`, `norm.cu`, `unary.cu`, `set-rows.cuh`,
`ggml-cuda-gdn-arms.cu`, `common.cuh`) and the Meta backend hook.

**Knobs** `GGML_CUDA_DISABLE_FUSION`, `GGML_CUDA_FUSE_*` (one per family arm), `GGML_CUDA_DISABLE_NORM_PAIR`,
`GGML_CUDA_DISABLE_FUSED_ADDMUL`, `GGML_CUDA_DISABLE_MOE_MMQ_FUSION`, `GGML_CUDA_FUSE_TRACE`.

**r415 (PR #417, co-author @briansp2020): `ggml_cuda_try_fuse_l2_clip` claims Inkling 2's K/V row writes.**  When
`VIEW(dst)` → [`RESHAPE`(cache)] → `SET_ROWS` follows the clip for K and again for V, the matcher passes both caches
to the kernel (block `0007`) and returns `n - 1 + nk + nv`, skipping the two `SET_ROWS` launches (1 536 → 0 on the
Inkling arm, `l2_clip` unchanged).  `GGML_CUDA_L2_CLIP_KV=0`; `GGML_CUDA_FUSE_TRACE=1` prints
`FUSE_TRACE L2_CLIP_KV row_len=<n> n_tok=<t>` once per shape (WARN, so `-lv 2`) — the non-vacuity proof for a
bit-identical fusion (`DIAGNOSTIC.md` §41).

**r430 (PR #429, co-author @briansp2020): three Inkling 2 decode fusions, plus the two Inkling kernels they call.**
All bit-identical, all of the "silently dead" class, so each carries a `GGML_CUDA_FUSE_TRACE` line:
(1) `depth_mix_pre_f32` (`inkling2.cu`) is `depth_mix_f32` with every lane's loads of all rows issued before any add —
same lanes, same per-lane order, same warp/block sums, same softmax — used for `T <= 8` (decode and verify; prefill
keeps the plain kernel).  Verified by a per-call byte compare on gfx1201 over 3097 calls (B 1-4, Q 1/3/4, T 1-8):
**0 mismatches**, with a plain-vs-plain control at 0 (`WORKLOG.md` 261204.016).  `GGML_CUDA_DEPTH_MIX_PRE`: unset =
RDNA3_0/RDNA3_5/RDNA4, `=1` every arch, `=0` off — RDNA3_5 joined on this delivery's own measurement (+1.5 % tg128 on
gfx1151), as r428 did for the gemma4 fusions; RDNA2/CDNA and the non-AMD backends keep stock behaviour (a contraction
difference there is a last-bit answer change nobody has compared).
(2) The loop controller reads its cross-pass message **in place** out of the depth-mix output (`[Q, n, T]`, a `[1, n, T]`
F32 column with element and token strides), folding the `CONT` into the fused launch and declining on a second reader,
a graph output, a non-column view, or an overlap with the gate/down or the output.  `GGML_CUDA_LOOP_CTRL_MSG_VIEW=0`.
(3) A `FILL` followed, past views only, by an independent right `PAD` — Inkling's per-layer zero attention sinks and its
padded relative-bias table — runs as one kernel (`ggml_cuda_op_fill_pad`, `inkling2.cu`) that writes the constant as
`fill_kernel` does and the copy and zeros as `pad_f32` does.  `GGML_CUDA_FUSE_FILL_PAD=0`.
**The layer note:** F4 is "arms only, no kernels", and these two kernels sit in `inkling2.cu` beside the other Inkling
kernels the arms call — one caller each, and block closure is unaffected (0011 references only `<= 0011` symbols).
Measured: gfx1201 (R9700, Inkling-2-Mini Q8_0) tg128 **+11.2 %** (41.28 -> 45.89) with pp512 flat; gfx1100 +4.1 % for
these three with `0003`'s items off; gfx1151 +1.5 % for the depth mix alone.  Gate `scripts/gate-inkling-decode.sh`.

**Notes** a fusion that pre-dispatches a node must not change the graph's results: the deliverable is
equivalence-to-the-unfused-chain, and a fusion that makes another node read a fused intermediate owes the
reader-count rule (`ggml_cuda_count_uses`).  The fusion window's range check is what keeps a scheduler copy of a host
expert table out of an aliasing fusion.  **r402: a SCALED matmul never enters a fused arm** — `ggml_cuda_try_fuse()`
returns 0 for a node `ggml_cuda_mm_scaled()` answers yes for, because no arm it dispatches threads the weight scale and
the node that would apply it is the one the arm elides (issue #408 showed what that costs: a 25 % decode PPL error that
no text arm could see).  The arms that DO thread the scale are the matmul launchers, the gate+up pair folds below, and
the one fold that carries it (the MoE down + weighted reduction, block `0006`) is armed above this point.

**r491 (`TODO` #405 retired): the gate+up pair folds THREAD the matmul's weight scale.**  The pair loop now lives in
`ggml_cuda_gate_up_pair_try_fuse()` (it is called twice: once for a scaled node, which may run nothing else, and once
in its normal place).  A pair whose lanes carry a scale threads it into the fused MMVQ launch when
`ggml_cuda_mm_scale_foldable()` accepts the form — NVFP4 weights, per-tensor (dense or routed) or per-expert (routed) —
so a scaled NVFP4 FFN is ONE launch per layer instead of two MMVQ launches + the GLU + `ggml_cuda_op_mul_mat_scale`
(gfx1201, Qwen3.8-27B-NVFP4-Q8_0: tg128 +1.2 %, text identical).  Everything else keeps the decline, with a reason:
a dense per-channel scale (gemma4 QAT's router scale), a per-channel x per-expert scale, F8_E4M3 (the fused MMVF arms
admit F32/F16/BF16 only), the MMQ gate arms (no scale epilogue), and a cache-served routed table under a PER-EXPERT
scale (a served table hands over slot ids).  `GGML_CUDA_FUSE_TRACE=1` prints `FUSE_TRACE PAIR_SCALE up=… gate=…` from
the launch (`DIAGNOSTIC.md` §40).  **The routed MMQ pair fusion also owed the `-1` slot its zero** — see
`INVARIANTS.md` r491 item 3: `ggml_cuda_launch_mm_ids_helper` now takes a second destination and zeroes both, which
turned `test-backend-ops -o MUL_MAT_FUSION` from `1954/1955` (a NaN) into `1955/1955`.

The pair-arm predicates are the reference for a new fused epilogue: a fused arm that elides a matmul node inherits its
weight-scale obligation, and "the form is not foldable" is a decline, never a silent drop.

**r492 (`TODO` #379 retired): the matchers' reader counts are a per-graph INDEX, not one graph walk per count.**  A
fusion that elides a node's output counts that output's readers through views (`ggml_cuda_use_count`), and a graphs-off
64-layer hybrid takes ~100 of those counts per `graph_compute` — three per GDN layer in
`ggml_cuda_gdn_norm_gate_match`, one per gated MUL in `ggml_cuda_find_mul_q8_1_matmul`.  One pass now fills every
tensor's count for the graph (`ggml_cuda_use_counts`, built on the first count a `graph_compute` takes and dropped with
it), and the walk stays as the reference: `GGML_CUDA_USE_COUNT_INDEX=0` walks it (the A/B arm) and `=2` answers both
ways and aborts on a disagreement (the decision-equivalence oracle — 0 mismatches over eight model classes in both
graphs modes).  `ggml_cuda_gdn_norm_gate_match` takes the index as an argument, so every caller passes the loop's own
(`ggml_backend_cuda_context::use_counts_cur`).  Measured (gfx1201, 27B Q8_0, one card, graphs off): `fuse`
**104.3 → 70.1 ms** over 25 `graph_compute` (**4.17 → 2.80 ms each, −33 %**), per-`graph_compute` host time
**10.2 → 8.85 ms**; rates flat (bandwidth-bound), text identical on nine arms, `gate-prefill-logits.sh`
**0.000000 / 100.000 %**.  It is a win on ONE BIG GRAPH only — a 3-card `-sm tensor` split (48 nodes/`graph_compute`)
and the host-expert tier (591) read neutral, which is why `ggml_cuda_shexp_gate_sigmoid_try_fuse` (block `0003`'s
matcher, in `mmvf.cu`) keeps its walk rather than take a `0003 → 0011` closure edge for no measured gain.
`DIAGNOSTIC.md` §57, `INVARIANTS.md` r492.

**Notes — the gemma4 decode fusions (r411, contributor PR #396).**  Two matchers, both bit-identical, both
of the "silently dead" class: `ggml_cuda_qk_pair_k_at()` and the QK rotation now look **past a plain `RMS_NORM`** (gemma4
normalizes V that way between the Q chain and the K chain, and the unextended matcher took it for K, so the pair armed on
0 of 30 layers), and `ggml_cuda_rms_norm3_try_fuse` (`norm.cu`) runs the gemma4 FFN tail — `RMS_NORM MUL`,
`RMS_NORM MUL ADD`, `RMS_NORM MUL ADD`, the layer-scale `MUL` — as ONE launch, ahead of the verify band's
`ADD+RMS_NORM→q8_1` arm that would otherwise take the chain's last residual ADD.  The norm3 kernel may **write over its
first norm's input**, which is not an odd corner: on gemma4 the allocator hands `l_out-N` that buffer in every graph, so
the matcher carries its own narrow alias rule (the general `ggml_cuda_check_fusion_memory_ranges()` would refuse and the
matcher would never fire).  Rotation and matcher each carry a census (`GGML_CUDA_QK_PAIR_CENSUS`,
`GGML_CUDA_FUSE_NORM3_CENSUS`), because a build where they never fire reads the same text as one where they run.  A third
patch in the PR — a MoE down fold reading a per-expert scale through the expert ids — was **dropped**: upstream
`a38695013` moved that scale onto the matmul operand, so the fold already arms on all 30 layers and the matcher's shape no
longer exists (`INVARIANTS.md` r411 fact 4).

**r428 (PR #402, co-author @briansp2020): three more gemma4 decode fusions, all one-token graphs and all
bit-identical.**  (a) `rms_norm_hub_f32` (`norm.cu`) runs the attention tail as ONE launch: the post-attention
norm + residual `h = rms(a)*w0 + r`, the router input `(rms(h)*scale)*s`, and the two FFN input norms
`rms(h)*w1` / `rms(h)*w2` with their Q8_1 rows.  The two FFN norms sit past the router and the expert chain, so a
new `graph_optimize` pass (`NORM_HUB ORDER`) rotates those two pairs directly behind the router MUL -- only when
every consumer sat within the 32 nodes behind its old place -- and `norm_q8_1_match` keeps a 128-node window for a
moved pair so the Q8_1 decision (and the quantizer bytes the matmul reads) is the one the un-reordered graph made.
`GGML_CUDA_FUSE_NORM_HUB=0` is ONE switch for the reorder and the hub.  (b) The plain V norm between the V and K
projections is deferred behind the Q chain like the Hadamard rotations (`GGML_CUDA_QK_DEFER_PLAIN`), so V, K and Q
project in one row-concat launch, and the pair launch normalizes the raw V row itself for heads of at most 256
columns -- one column per thread, so the partial square sum is one product -- writing both the norm's output and
the cache row (`GGML_CUDA_QK_PAIR_VNORM`; the 512-wide global heads moved in the last bit and keep their launch,
and the fold is a TEMPLATE value so a non-fold pair launch is instruction-for-instruction stock's).  (c)
`rms_norm3_f32` also runs the NEXT layer's input norm and its Q8_1 rows for one row (`GGML_CUDA_FUSE_NORM4`).
**Defaults**: on for RDNA3_0, RDNA3_5 and RDNA4 -- the arches whose fused launches were byte-compared against the
launches they replace, with the contributor's test-only per-call patch (0 mismatches on gfx1100/gfx1151/gfx1201)
-- `=1` every arch, `=0` off; RDNA2/CDNA and the non-AMD backends stay off because nobody has compared a last-bit
contraction there.  Measured r428: tg128 **+13.0 %** gfx1201, **+15.7 %** gfx1100, **+3.2 %** gfx1151, pp512 flat,
**698 -> 499** launches/token; 1-token graphs only, so a batched (`-np 4/8`) decode sees +3.3 % / +0.3 %.  See
`benchmarks/2026-12-04-gemma4-decode2-fusions.md`.

**r674 (contributor PR #674, co-author @briansp2020): Muse Glimmer sandwich norms in one launch.**
`ggml_cuda_rms_norm_post_pre_try_fuse()` (`norm.cu`) runs a Muse Glimmer layer's post-attention/post-FFN norm +
residual (`RMS_NORM MUL ADD`) and the next input norm (`RMS_NORM MUL`) with its Q8_1 rows as ONE
`rms_norm_post_pre_f32` launch for 1..8 rows and 1024 <= ncols <= 8192 (`ncols % Q8_1 == 0`).  Each half repeats the
code of the launch it replaces (`rms_norm_f32` scalar wide path and `rms_norm_q8_1_f32`); the matcher lives in the
`RMS_NORM MUL ADD` arm of `ggml-cuda-try-fuse.cu` behind `norm_q8_1_match(i+3)` and carries its own alias rule.
`GGML_CUDA_FUSE_NORM_PP`: unset = on for RDNA3_0/RDNA4 (bit-identical there: KLD 0.000000 / 100.000 % at ub1 and
ub8 on gfx1201, ub8 on gfx1100), `0` = off, `1` = every arch; RDNA3_5 stays off (forced `=1` measured -0.000002 /
100.000 % at ub8).  `GGML_CUDA_FUSE_NORM_PP_CENSUS=1` logs each fused/refused chain (103 fused chains on
Glimmer 1.5 30B).  Measured: tg128 **+2.35 %** gfx1201 (36.85/36.87 vs 36.01/36.00), **+1.47 %** gfx1100; gate 92
`scripts/gate-glimmer-norms.sh`; `DIAGNOSTIC.md` §72, `INVARIANTS.md` r674,
`benchmarks/2026-12-27-pr674-glimmer-sandwich-norms.md`.

**Gate** `gate-lora-fusion.sh`, `gate-fusion-alias-copy.sh`, `gate-fused-probe-splits.sh`, `gate-gdn-epi.sh`,
`gate-norm-rows-alias.sh`, `gate-glu-inplace.sh`, `gate-gemma4-decode-fusions.sh` (the r411 pair AND the r428
three: every census fires and covers the same layers, each of the six switches prints nothing, eight text arms
per split read one hash, the dense/control arms stay inert, and the prefill-logit exact-fallback per split),
`gate-glimmer-norms.sh` (the r674 Glimmer sandwich-norm fusion: census, kill switch, text/neutral, exact-fallback
KLD at ub1/ub8, width probe and GPU journal).

**Credit** @Nyshone (the Q8_1 MUL fusion's view-aware reader count), @briansp2020 (the gemma4 decode fusions, PR
#396 and PR #402, and the r674 Muse Glimmer sandwich-norm fusion PR #674 -- `Co-authored-by` in this block's
message).

**r437 (PR #436, co-author @briansp2020): consecutive `GET_ROWS` on one index tensor in one launch.**  The rs_replay
GDN layer gathers its pending k / v / gate-beta rows with three `build_rs` gathers on the same `s_copy` ids, one
`k_get_rows_float` launch each, per layer per step (3 510 launches per 256-token reply on Qwen4-35B-A3B under MTP).
`ggml_cuda_get_rows_batch_try_fuse` — **last** in `ggml_cuda_try_fuse`, after every other arm has seen the node —
takes up to four consecutive F32 `GET_ROWS` that share their index tensor (only view / no-op / empty nodes between
them; a non-empty `FILL`, i.e. a cleared state, stops the scan) provided no member is one the graph loop would defer
as a GDN gather and no member's destination overlaps any member's source, destination or the ids, and copies every
member's rows in one `k_get_rows_batch_f32` (a plain F32 copy, the same values as `k_get_rows_float`).  The graph
loop's deferral state (index and mode) is published for the matcher by block `0001`.  `GGML_CUDA_FUSE_GET_ROWS_BATCH=0`
restores the per-gather launches; `GGML_CUDA_FUSE_TRACE=1` prints
`FUSE_TRACE GET_ROWS_BATCH members=<n> rows=<r> cols0=<c> device=<d>` (at most four lines per process, WARN).
Measured on gfx1201 3x R9700 `-sm tensor` (Qwen4 Q8_0, MTP-3): 897 batched launches, 78 444 -> 74 880 launches
(-4.5 %), MTP decode +2.6 %.  The PR also carried a *second-reader* relaxation of the beta-sigmoid fold; it was
dropped at promotion because it never fires on the delivery's graphs (`DIAGNOSTIC.md` §44, `INVARIANTS.md` r437).

**r441 (PR #437, register @briansp2020): the merged `ssm_beta_alpha` gate / beta in one launch.**  qwen4exp merges the GDN beta and alpha projections into one `[K, 2H]` weight, so its chain (MUL_MAT -> VIEW(alpha) -> ADD(dt) -> SOFTPLUS -> MUL(ssm_a) -> RESHAPE, VIEW(beta) -> SIGMOID) escaped the separate-weight gate/beta folds this block and block `0003` own.  `ggml_cuda_gate_beta_merged_try_fuse` runs those folds over the two row halves of the merged weight — Q8_0 through `ggml_cuda_op_ssm_gate_beta` (its `small_m` taken from the merged row count, so an RDNA3_0 launch keeps the plain launch's nwarps), BF16 / F32 through the `mul_mat_vec_f` gate_beta arm with a new `gb_beta_sig` epilogue (the beta row stores `op_sigmoid`'s value into the SIGMOID node's tensor) — one row per block, each row the row the plain `[K, 2H]` launch computes.  Both outputs stay materialized for the `rs_replay` store of `g` / `b`, the BF16 arm declines when an output overlaps `y`, and the allocator holds `y` until the SIGMOID.  `GGML_CUDA_FUSE_GATE_BETA_MERGED=0` restores the plain launch; `GGML_CUDA_GDN_EPI_LOG=1` prints `gdn_epi: gate_beta_merged decode|verify <type> rows <2H> K <k>` once per band.  Measured (gfx1100 UD-IQ4_NL, 1 card `-ncmoe 39`): the fold fires on the RDNA3_0 `small_m` path and the delivery default's text is unmoved (`333 fbcf169a7d57`, the r432 anchor); text and prefill logits byte-identical on Qwen4 Q8_0 and on a merged-**BF16**-`ssm_beta_alpha` requant (`DIAGNOSTIC.md` §45, `gate-gdn-epi.sh`'s new `merged` arm; this feature's mmvq machinery and the try-fuse hook first exist at this rung, which is why it lands here rather than in `0005`).

**r465 (PR #444, register @briansp2020): the conv + merged `ssm_beta_alpha` gate / beta in one launch, and the GDN
output norm produced by the GDN launch.**  At the SSM_CONV, blocks `[0, C/256)` run the direct conv body (moved
verbatim into `gdn-conv-body.inc`, which `gdn_conv_direct_kernel` includes) and blocks `[C/256, C/256 + 2H)` the
merged gate / beta rows with `mul_mat_vec_f`'s BF16 K loop, butterflies and epilogues; the rows are written at the
conv, so `graph_optimize` holds the conv's inputs, its output and the CONCAT until the chain's SIGMOID and the launch
re-checks the memory ranges at run time.  The GDN kernel's last CTA per (sequence, head) also produces the output
gated norm and the `ssm_out` Q8_1 entry (an agent-scope publish and a per-head arrival counter, the `hc-mix.cu`
pattern), and the try-fuse skips the norm / gate nodes.  A conv-norm allocator hold keeps `x` and the state alive
until the norm pair's second SCALE.  Switches `GGML_CUDA_FUSE_GDN_CONV_GATE_BETA`, `GGML_CUDA_GDN_CONV_NORM_HOLD`,
`GGML_CUDA_FUSE_GDN_NG`, `GGML_CUDA_GDN_NG_LOG`; `DIAGNOSTIC.md` §49.

**r465 (PR #444, register @briansp2020): the merged gate / beta rows as a deferred arm of another launch.**  The
merged `ssm_beta_alpha` fold here now also accepts a `defer` argument: one token, BF16 weights and a 256-thread
`mul_mat_vec_f` block, where it fills a `ggml_cuda_gate_beta_bf16_rows` description of the two row halves instead of
launching.  Block `0012`'s conv + gate / beta kernel consumes it, so the gate / beta rows are written by the conv
launch with this fold's own K loop, butterflies and epilogues.  The try-fuse here also arms the GDN output norm the
GDN launch produces (`ggml_cuda_gdn_ng_arm` / `_skip`) and accepts the merged qkvz `z` at a verify width.
`GGML_CUDA_FUSE_GDN_CONV_GATE_BETA=0`, `GGML_CUDA_FUSE_GDN_NG=0`, `GGML_CUDA_GDN_NORM_GATE_ZSTRIDE=0`;
`DIAGNOSTIC.md` §49.

### `0012` — F5 · the model/loader/graph/context seams

**r656 NemoChonk prefill promotion.**  Carries the promoted NemoChonk switches/defaults (`LLAMA_NEMOCHONK_SPARSE_ATTN`, `LLAMA_NEMOCHONK_FILTERED_INDEXER`, `LLAMA_NEMOCHONK_STEP3`, `LLAMA_NEMOCHONK_DERIVED_MASK`), the derived causal kq visibility state (`cell_pos`/`tok_lo`/`tok_hi`) and its 2 % host compute-buffer margin, the prompt-pass STEP 3 staging fixes in the scheduler (`LLAMA_NEMOCHONK_STEP3_CENSUS`), and `GGML_SCHED_SPLIT_AFTER_DOWN` closing a prefill split after a routed host-weight down projection.  The sparse/filtered-indexer family is the `r656-nemochonk-sparse-attn` `family-switch`; the other rows are exact (`r656-nemochonk-step3-staging`, `-derived-kq-mask`, `-split-after-down`).  Details and evidence: 261226.024 amendment above.

**r584 amendment (issue #592):** `llm_graph_input_kq_derived::can_reuse()` resolves the recorded subcache
(MAIN/BASE/SWA) through iSWA, hybrid-iSWA and DSA-iSWA wrappers, so a derived-mask graph on an iSWA model reuses
instead of rebuilding; graph reuse/arithmetic only, text identical (261221.015).

**r573 amendment (contributor PR #566, @zhq445078388).** The `stage_upload` / `stage_gather` interface carries `tail_zero` and documents the zeroing contract; `sched_stage_tensor_alloc_size()` sizes packed pipeline entries from the target device buffer type and `stage_upload` receives `tail_zero`; Meta `stage_input` reserves each slice's padded `alloc_bytes` and passes the tail; `stage_upload`'s plain fallback zeroes its tail.

**r571 amendment (issue #571) -- hc declarations leave `ggml.h`; second-path unused locals removed.**  `ggml_hc_mix` / `ggml_hc_combine` and their call-site includes moved to `ggml-hc.h`; the synchronous `decode()` loop drops the unused `layer_inp_read` / `nextn_read` locals.
**261219.001 amendment (r567, correctness audit A2):** `qwen4exp.cpp`'s `build_hc_mix` comment records that the Q8_0-up (A2) and Q6_K-up (A1) fused mixers replay the chain bit for bit; block `0010` carries the kernel code (see the 261219.001 amendment above).

**261218.031 amendment (r566, correctness audit A3):** `dsv4-hc.cu` / `norm.cu` explicit RN mul/add in the DSV4 HC pre/post ops and post+rms kernel, `hyperconn.cu` DSV4_HC_PRE lowering without `use_fma`, `ggml-cuda-try-fuse.cu` post+rms matcher priority, `qwen4exp.cpp`/`llama-context.cpp` setter/default comment updates; `ggml.h`/`ggml.c`'s retired setter declaration and the `hc-mix.cu` collapse are block `0010` (see the 261218.031 amendment above).

**261218.029 amendment (r565, correctness audit A4):** `ggml/src/ggml-cuda/mmq.cu`'s three routed-expert GEMM call-site comments updated to name the default-on exact INT8-WMMA k-quant path (comment-only; block `0006` carries the code).

*+19644 / −1599 · 155 files · absorbed r382 12 (30 %), 00 (24 %), 09 (13 %)*

**r545 amendment (issue #547):** `tests/CMakeLists.txt` passes `-s 1` to `test-generate-models`, fixing the fixture seed so `test-llama-context` and `test-recurrent-state-depth` stop flaking on `std::random_device` weights (`INVARIANTS.md` r545).

**r541 amendment (contributor PR #541, @zhq445078388) -- the Win32 compile fix in `compute_split`.**  Block 0019's extraction of `ggml_backend_sched_compute_split()` from `ggml_backend_sched_compute_splits()` left this block's `#ifdef _WIN32` CPU-handoff pause guard referencing the removed local `splits` array; it now reads `sched->splits[split_id + 1].backend_id`, valid in both `compute_splits` and the extracted `compute_split`.  The change is inside the `_WIN32` guard: full-TU preprocessed token streams are byte-equal on Linux (`INVARIANTS.md` r541).

**261214.011 amendment (contributor PR #518, @zhq445078388) -- the Windows/hybrid-CPU scheduler handoff fix.**  Under `_WIN32`, `ggml_backend_cpu_graph_n_threads()` caps pure-gather CPU splits (`GET_ROWS`/empty ops only, `> 16 MiB`) with its own `GGML_CPU_GATHER_THREADS` tuning value (default `min(4, max(1, hw/2))`, `0` uncapped; decoupled from `GGML_CPU_MOE_OFFLOAD_THREADS`) and logs one INFO census line when it engages; secondary workers poll only when they participated in the previous graph (`was_active`); a paused `n_threads == 1` graph runs on the calling thread without waking the N-1 paused workers while applying `threadpool->prio` and `workers[0].cpumask`; and the scheduler pauses the CPU threadpool at a CPU -> non-GPU split handoff after both compute branches (`GGML_SCHED_PAUSE_CPU_SPLIT=0` restores the old path, `ggml_backend_cpu_pause_threadpool` proc export under `_WIN32`).  Everything compiles out on Linux: full-TU preprocessed token streams are byte-equal, and the Windows branch parses cleanly; the contributor's Windows arms are theirs (`INVARIANTS.md` r519).

**261214.003 amendment (contributor PR #500, @zhq445078388) -- the Windows WDDM per-GPU VMM slab budget.**  Under `_WIN32 && GGML_USE_HIP`, `ggml_cuda_slab_init_locked()` caps `want` (and the VA reserve) at the remaining devices' fair share of `min(35% TotalPhys - mapped_so_far, (avail_commit - 4 GiB)/2, avail_phys - 4 GiB)`, because `hipMemCreate(S)` consumes 1x S commit and `hipMemMap(S)` another 1x S commit plus 1x S physical host RAM (and a non-local aperture); the cap and `va` clamp are inside the guard, with one INFO line naming the arithmetic when it binds.  Inert on Linux/CUDA (`INVARIANTS.md` r515).

**r507 amendment (issue #494) -- `--moe-cache-mib` is a TOTAL, divided over the split's host-expert bytes and refused
below the floor.**  `parse_env()` gains a third input, `MOE_EXPERT_CACHE_MIB_TOTAL` (an explicit `MOE_EXPERT_CACHE_MIB`
still wins verbatim, per device), and `resolve_total_locked()` -- called from `alloc_all_locked`, i.e. once the device
set is known and before anything is sized -- divides it in proportion to each device's host-expert bytes as the LOADER
recorded them (never reduced by a later pool takeover, so the weighting is the split's own outcome) and fills a
per-device budget table.  A share under 2048 MiB **aborts** with the total, the device count, every share with its
percentage and the minimum total for that split; the successful division prints at `-lv 4` (`MOE_EXPERT_CACHE_MIB_TOTAL:
12288 MiB total -> 4277 / 4277 / 3733 MiB on 3 device(s)`) and each device's census line prints the share it was sized
against.  A non-numeric value is reported and reads as `0` (the trap `MOE_EXPERT_CACHE_MIB=auto` hid in).  On the APU
GTT tier the store's extent IS the budget and a total is replaced by it (one WARN).  `common/fit.cpp`'s reserve takes
the same share -- the margin that withholds VRAM from the context for the arena and the arena itself must agree -- and
names the source in its WRN.  `ENVIRONMENT.md` §1.2, `INVARIANTS.md` r507, gate `scripts/gate-moe-cache-cli.sh`.
**261212.015 amendment (`TODO` #382) -- the tokenizer takes a set of byte spans in which no special token is matched.**
`llama_vocab::tokenize` gains an overload carrying `text_spans` (`std::vector<std::pair<size_t, size_t>>`), exposed to
`common/` as `llama_tokenize_text_spans` in `src/llama-ext.h` (the staging header, so upstream's `include/llama.h` does
not move) with `common_tokenize(vocab, text, add_special, parse_special, text_only)` next to it.  The work is inside
`tokenizer_st_partition`: a match that OVERLAPS a span is not a match, and the search resumes past it, so everything
outside the spans is tokenized exactly as before and the characters are untouched -- only what becomes a token changes.
`parse_special = false` could not serve this (it still matches USER_DEFINED tokens, which is what a `<think>` or a
`</tool_call>` is), and a per-part `tokenize()` call could not either: each call re-runs the SPM / Gemma4
`add_space_prefix` logic and inserts a space the client never sent, which is why r357's workaround required a
byte-level-BPE vocab.  One call, one prefix decision, every vocab type.  Consumer: block `0016`'s tool-text path.
Spans must not overlap; the call asserts they lie inside the text and are ordered.  `INVARIANTS.md` r499.

**r524 amendment (issue #523, @DanoPTT) -- the pool-backed staging selector agrees with the pipeline width gate, and the gather-read ratio is sampled one graph late.**  `sched_input_gatherable`'s mode-1 branch now returns GATHER when `sched_stage_batch_tokens(split) < sched_stage_min_tokens(sched)` (the pipeline would refuse staging there, so the old path fell to the serial whole-table upload), and `tr_gather_bpt` is sampled from the previous graph at the next graph's start (`pipe_begin`/`pipe_end` in the optional re-cut) because the async mirror event has not completed when the gathering graph returns.  `INVARIANTS.md` r524; `patches/README.md` 261214.021 above.

**r523 amendment (contributor PR #522, @zhq445078388) -- bounded banded state streaming and per-device ROCm_Host binding.**  States above `LLAMA_STATE_ASYNC_MAX_MIB` stream in bounded bands (2-slot ping-pong on the existing 8 events; `LLAMA_STATE_BANDED=0` restores the hard refusal), the host splice is a compact 2-D descriptor with a scoped worker pool and the streaming-copy rule preserved, the pin chunk and per-device `ROCm_Host` allocation bind their device, and the Win32 foreign-pinned bounce covers the setters/getter (the KV-region row half is in block `0014`).  `patches/README.md` 261214.019 above; `INVARIANTS.md` r523; gate `scripts/gate-state-pipe.sh` adds `banded`/`banded0`.

**r490 amendment (`TODO` #455) -- an INTEGRATED device is refused as a SECONDARY rank of a row split.**
`llama_tensor_split_igpu_rank_ok()` runs in `llama_prepare_model_devices` (both device paths: the explicit `-dev`
array and the auto-collected list) and fails the load when a `-sm tensor` / `-sm relaxed-tensor` split's rank >= 1 is
an integrated device whose ARCHITECTURE `llama_igpu_arch_validated()` does not validate: the allow list holds
**gfx1151** (the delivery's validated APU), read from the device description's `(gfxNNNN)` token, and a description
with no AMD arch token is out of scope and never refused, so a Strix Halo + discrete pair and every non-AMD
integrated device are unaffected (`LLAMA_TENSOR_SPLIT_ALLOW_INTEGRATED=1` overrides a refusal, and says so at load).  Why it
is a refusal: on the box that exposed the class (gfx1100 + gfx1036, one library per architecture) that shape aborts
inside a split-prefill `mul_mat_q` on the APU rank -- a shader store past its compute buffer into process memory the
GPU has no mapping for (`HSA_STATUS_ERROR_MEMORY_FAULT`), 3 of 5 fresh processes and 4 of 4 with
`HIP_LAUNCH_BLOCKING=1`, while the same split with the APU FIRST is clean 7 of 7.  Every path this block or its
neighbours own is refuted as the cause -- the peer-copy admission, `mixedce`/the butterfly, the graph capture, the
fusions, the async-input ring, pinned memory, `GGML_CUDA_P2P`, `GGML_SCHED_PIPELINE` and `GGML_FORCE_NO_INTEGRATED`
(`INVARIANTS.md` r490 item 3) -- so the delivery refuses a configuration it cannot serve rather than handing the user
a process-killing fault.  Nothing changes for a discrete second rank, for one device, or for `-sm layer` (which the
message names, while saying plainly that an integrated device is not a validated compute device: the same fault
appeared once in nine `-sm layer` runs).  Gate: `scripts/gate-arch-variants.sh` arm 11 (`igpu-rank`, load-only --
the refusal, the override and the `-sm layer` control); its arms 8/10 SKIP on a box whose second rank is integrated,
because their premise is a *supported* mixed split.  `DIAGNOSTIC.md` / `ENVIRONMENT.md` §56.

**r486 amendment (`TODO` #394) -- the embeddings row width is the GRAPH TENSOR's, not the declared output width.**
`llama_context::decode` read the embedding output with a row width of `hparams.n_embd_out()`, and two archs size that
for their WIDE nextn hidden while the graph's `res->t_embd` is the `n_embd`-wide hidden after the head mixer
(`qwen4exp` and `deepseek4`: `n_embd_out_impl = hc_mult x n_embd`; measured on Qwen4-35B-A3B, 8 192 vs 2 048).  The
read therefore asked for four tensor rows per row: an abort at more than one output token
(`ggml-backend.cpp:828 GGML_ASSERT(offset + size <= ggml_nbytes(tensor))`) and a silent four-row span at one.  The
row width now comes from `t_embd->ne[0]` in both decode paths and both pooled arms, is kept in
`llama_context::embd_row`, and drives `get_embeddings_ith()` and `output_reorder()`; it is exposed as
`llama_get_embeddings_n_embd()` for a consumer that must size a response row (block `0016`'s `/embedding`).
Bit-identical for a model whose tensor really is `n_embd_out` wide.  Gate: `scripts/gate-embeddings.sh`
(4 arms, the vector LENGTH is the oracle; the pre-fix build fails 2/2).  `llama_model_n_embd_out()` still reports the
declared (wide) width, so a consumer that must size a buffer before decoding -- upstream's `examples/embedding` --
still assumes it: that is upstream's declaration to fix, tracked as an `upstream/` candidate, not worked around here.

| lines | file | what it is |
|---:|---|---|
| 2663 | `src/llama-context.cpp` | the context: scheduling, the KV admission/window hooks, the state save/restore entry, the decode loop's seams |
| 1996 | `src/models/qwen4exp.cpp` | the qwen4exp graph seams (the parts that are model/graph plumbing rather than kernels), the **host PLE gather** (the r423 WILLNEED-once marks) and the **per-sequence QSA visibility column** (r451) |
| 1215 | `ggml/src/ggml-cuda/moe-expert-cache.cu` | the loader-side engine seams (source registration, the host tier's budget) and the gather's **used-expert bitmap allocation** (r407: fine-grained on HIP, issue #398) |
| 902 | `src/llama-memory-hybrid-idx.cpp` | the hybrid memory's index context (the attention/iSWA pair) and the QSA key fill's per-sequence cell columns (r451) |
| 737 | `src/llama-model.cpp` | the model's cparams/type decisions and the per-arch hooks |
| 675+396 | `src/llama-kv-region.cpp`, `src/llama-kv-park.cpp` | the region provider and the parking TU (split out of `llama-kv-cache.cpp` by the restructure) |
| 527 | `src/llama-model-loader.cpp` | the loader hook: the host-expert placement, `mlock`, the lazy reader's registration |
| 350 | `ggml/src/ggml-backend-meta.cpp` | the Meta backend's context-side seams |
| 62 | `ggml/src/ggml-backend.cpp` | the scheduler's **staged-repoint restore** (r431): the pipeline points a split input's copy tensor into the ring for the pass that consumes it, and puts the pointer back once that compute is enqueued; and the **stage-slot free event's owner** (r442): a consuming split records ITS OWN backend's free event, never the buffer's last filler's |
| 330+319 | `src/llama-lazy-reader.cpp`, `src/llama-state-pipe.cpp` | the unified row-granular PLE manager (r581) and the pipelined state save/restore |

… plus 150 smaller edits: the BF16 KV cache type, `llama-cparams.h`, `llama-graph.h`, the `llama-ext` API, the
`tests/` additions and the four delivery tests.

**r474 (issue #471): the arena budget block holds back a type-pinned table's full mirror.**  `alloc_all_locked`'s
per-device budget (`size_t budget`, this block's own sizing text) subtracts `dev_full_bytes[d]` - the bytes of the
tables whose TYPE the slot remap cannot serve, which block `0008` pins at their full slot count - before the uniform
`slots = budget / per_expert_bytes` count is derived, so the remaining tables are not sized as if that memory were
free.  The one-line placement rule follows `dev_head_bytes`'s (the MTP head's, which this block also owns the readers
of).  See the 261210.017 amendment.

**r471 (contributor PR #443, `@briansp2020`): the LFRU decay clock counts policy calls of one token's routed ids.**  `decay_call_locked(t, n_used)` runs once per
decode policy call before its accesses — in the eager hook here (`moe_cache_update_host`'s pass-1 loop) and in the
one-call-late device-remap loop (`devremap_prep_locked`, whose lagged call carries its step as `dr_lag_nused`, declared
and reset in `0008`) — and `access_locked` no longer decays.  So a halving comes every `PERIOD / n_used` calls: the same
schedule at T = 1, a call-width-times longer window in tokens at an MTP verify or an `n_parallel` batched decode call
(the unit generalises past MTP — a batched server call stretches it too).  The two clocks are deliberate: `t.clock`
still counts routed ids and still orders `t.last`, so recency/eviction order is unchanged.  Kill switch
`MOE_EXPERT_CACHE_DECAY_PER_CALL=0` (DIAGNOSTIC §1.2) restores the per-id clock.  **No arithmetic moves**, and the text
was byte-identical in every measured arm — but residency is an input to greedy text on a partial arena
(`GREEDY-PURITY.md` §89), so a text arm still pins `MOE_EXPERT_HEATMAP=load`, and the 8 GiB class is not an oracle at all
(three texts in three runs of ONE build).  Facts: `INVARIANTS.md` r471; numbers: `benchmarks/2026-12-10-moe-decay-per-call.md`.

**r436 — the loader records WHERE each weight lands (issue #439).**  The memory-fit arithmetic charges a weight to
the pool it will occupy, so `load_tensors` now records the resolved placement before the `-lme` plan runs
(`layer_on_device` one entry per file weight layer, plus `output_on_device` for the output layer and an appended
MTP/nextn head), and `weights_resident_bytes` also returns the part of the RESIDENT total that will go to a GPU
device's own pool.  Both numbers come from the same `keep`, so the plan and the load cannot disagree about which
tensors count, and a weight whose placement is not known (the input embedding, the PLE/Engram table) is charged to
the host pool — the conservative direction, since an over-charge can only refuse a load.  The second half
(`host_experts_device_pool_separate`, the backend's answer) is here because this is the loader's arithmetic; block
`0015` is its only consumer.  `INVARIANTS.md` r436, `DIAGNOSTIC.md` §20.

**The QSA derived visibility carries one cell COLUMN per SEQUENCE (r451, issue #445).**  `cell_vis` answered
"which cells may this token read" with one row per KV **stream**, and a stream is not a sequence: a unified
cache (`--kv-unified`, the server's multi-slot default) holds every sequence of the ubatch in one stream, so
`seq_of_stream` was the ubatch's FIRST token's sequence and every other sequence read the first one's context --
answers about a peer request's prompt, continuations into unrelated text (@overdoingism on gfx1201 with an
MTP-3 verify batch; @mrkucuk on gfx1100 proved it is the batch width and not the draft, with a logits table
that cleared the MTP: any multi-sequence ubatch wider than the 8-token dense decode band reads sequence 0's
cells).  `cell_vis` is now `[n_kv, n_col, n_stream]` with n_col = the ubatch's distinct sequences, `q_vis_col` is
the token's column and the fused top-k and both sparse-FA kernels (VEC and qsa3) index the cell's row by it;
`n_col == 1` keeps the pre-fix shapes and arithmetic bit-for-bit, and a token that names several sequences (a
coupled one, `llama_memory_seq_cp`) keeps the uploaded mask.  The same gate found that **qsa3's mask arm read
row 0 of the kq mask for every query** (the launcher carried the row stride and never used it), so a packed-block
prefill chunk applied the first token's visibility to every token of the chunk; fixed in the same change because
a coupled-token batch is now routed to that arm.  Ops: `ggml_flash_attn_qsa_set_vis_col` (src[10]) and
`ggml_indexer_top_k_set_vis_col` (src[8]); the INDEXER_TOPK CPU reference, the meta backend's QSA split-state
check and `test-backend-ops`' `test_indexer_topk_block` follow.  Gate: `scripts/gate-qsa-multiseq-purity.sh`
with `tests/test-qsa-multiseq-purity.cpp` (a logits oracle: derived == the uploaded mask bit for bit, the
derived arm's census proving a multi-column batch, on Qwen4-35B-A3B Q8_0 and Flash-Next GSQ-IQ3_XXS).
`INVARIANTS.md` r451, `WORKLOG.md` 261207.021.

**r455 (the issue #433 follow-up, register @mrkucuk): the qwen4exp `hc_*` quantize floor.**  `llama_tensor_get_type_impl` now floors an `LLM_ARCH_QWEN4EXP` `hc_` tensor at Q8_0.  The fused hyper-connection paths (block `0010`, r432) admit Q8_0 or float hc weights only, so a stock K/IQ quant of Qwen4-35B-A3B left every one of its 80 trunk mixers on the unfused chain: more launches per decode token and a worse KL than the 0.3-0.6 % of params the Q8_0 weights cost.  The rule is the same shape as the glm5-next and raon1-mini floors: a float target (`F32`/`BF16`/`F16`) and Q8_0 are unchanged, and `--pure` / `--tensor-type` bypass it; the 84 hc norms are F32 and never reach it.  It changes what `llama-quantize` writes and no runtime code, so its oracle is the produced file: the 168 hc matrices read q4_K ×147 + q6_K ×21 on a stock Q4_K_M and q8_0 ×168 with the rule, the size moves 34396.35 -> 34554.63 MiB in the dry run (+159 MiB / +0.46 % on the written files) and `GGML_CUDA_HC_UP_CENSUS` is silent on the stock file and reads `lowrank256-rows8` on the rule file.  Measured on the pair (same source, same quantizer, the hc types the only difference): mean KLD against the Q8_0 base 0.389487 -> 0.090726, same-top-p 75.294 -> 87.098 %, tg128 97.97 -> 111.24 on 2× gfx1201 (`-sm tensor`), 113.54 -> 139.48 on gfx1100 and 61.09 -> 65.91 on gfx1151; `scripts/gate-hc-fusions.sh` PASSes with every hard arm on one text.  Full record: `benchmarks/2026-12-08-qwen4exp-hc-q8-floor.md`.  The block `0010` note carries the mechanism side.

**r457 (GitHub issue #418, register @DanoPTT; upstream ggml-org/llama.cpp#33399): `build_rs` emits no node for an empty move set.**  Upstream #30139 (`7b74cb92d`) makes the recurrent readers read the cache row in place and keeps the move's `CPY` even when the move set has no rows, to hold the graph's shape constant under `GGML_SCHED_NO_REALLOC`; the `rs_z` fill and the extra-state copy were empty in the same shapes.  Each is three graph nodes per state tensor (the op and its two views) and a hybrid has one per state: Qwen3.8-27B (48 recurrent layers x `R`/`S`) reserved 4282 nodes and carried 4350 in its steady-state decode graph, against **3994 / 3483** now (-288 / -867).  Nothing on the device changes (a zero-row `CPY` launches nothing), so the cost is the graph build, which a speculator pays per step because its verify width changes the graph: `llama-bench tg128` at `LLAMA_GRAPH_REUSE_DISABLE=1` +1.2 % and `llama-server draft-mtp -np 2` +0.8 % on Qwen3.8-27B Q5_K_XL (the reporter's -1.0 % / -1.1 %).  **The input had to follow the node**: an input no node consumes is never allocated, so `rs_s_copy`'s host fill met a null buffer and aborted in `ggml_backend_buffer_is_host` on the first in-place ubatch -- the four hybrid wrappers (`mem_hybrid`, `_k`, `_iswa`, `_iswa_rel`) now share `llm_graph_input_rs::set_input_s_copy()`, the same guard `s_copy_extra` already carried.  Text is byte-identical across the switch on five arms (dense f16/q8_0 KV, the `GGML_FORCE_N_RS_SEQ=4` snapshot engine, `draft-mtp`, and a 3-device `-sm tensor` MoE), `test-recurrent-state-depth`'s FAIL set is identical on CPU / 1 GPU / 3-GPU `-sm tensor`, and `test-llama-context` reads 18/19 both sides.  `LLAMA_RS_KEEP_EMPTY_COPY=1` restores upstream's shape (`GGML_SCHED_NO_REALLOC`).  Gate: `scripts/gate-rs-empty-copy.sh` (gate 59); `benchmarks/2026-12-08-rs-empty-copy.md`; `INVARIANTS.md` r457.

**r461 (GitHub issue #454, register @briansp2020): the qwen4exp MTP h norm takes the grouped form by default.**  The
MTP draft's hidden input is a `hc*n_embd` row, and its norm has two defensible forms: **whole-width** (one RMS over
the whole row, then the `[hc_dim]` gamma -- upstream `0a069810e` / #33778, what vLLM and SGLang do, and what this
block shipped from r450 under D203) and **grouped** (one RMS per hyper-connection stream, then the same gamma over
the flattened row -- `build_hc_mix`'s normalisation of a hyper-connection input, which is what the delivery had before
D203).  The reporter measured the whole-width form as a -5.9 % decode regression on Flash-Next with identical text and
lower draft acceptance, and grouped as +5.3 % on that head; the r461 four-axis arms reproduce that direction on
**both** heads on this box (Flash-Next GSQ-RCO-IQ3_S + the shared Q8_0 head: +2.4 % mean decode, acceptance 0.486 ->
0.527 / 0.722 -> 0.774 / 0.884 -> 0.911 / 0.992 flat; Qwen4-35B-A3B Q8_0: +1.9 %, 0.562 -> 0.582 / 0.664 -> 0.696 /
0.883 -> 0.884 / flat), with **one text hash per row across both forms and `--spec-type none`**.  So grouped is the
default and upstream's form is the kill switch `LLAMA_MTP_HNORM_GROUPED=0`, logged once at `-lv 4` either way: the
norm is on the draft's own input, so a form can only lose or gain a PROPOSAL and never move an accepted token, which
means no text gate can see it and acceptance is the only oracle.  Which form a head prefers is a property of that
head FILE -- @briansp2020's older Qwen4 head preferred upstream's form -- so the switch stays rather than one form
being "correct".  Gate `scripts/gate-mtp-hnorm.sh` (gate 61); `benchmarks/2026-12-08-issue-454-mtp-hnorm.md`;
`INVARIANTS.md` r461, `DIAGNOSTIC.md` §3.

**Knobs** `LLAMA_KV_*` (the region/window/pool surface), `GGML_CUDA_MOE_*` where the loader decides placement,
`LLAMA_STATE_*`, `GGML_SCHED_*` where the scheduler is asked, `LLAMA_LAZY_READER_*`.

**Notes** this is the seam layer, so it carries the largest file set after the FA instances.  **The staged repoint
is restored** (r431): `ggml_backend_sched_copy_input` repoints a split input's copy tensor at the staging ring slot
so the consumer reads the staged bytes in place, and that tensor is a PERSISTENT scheduler tensor -- left repointed,
the next pass that does not stage that table uploaded into the ring's address instead of the tensor's own buffer
(outside the buffer's allocation, once the ring is released at decode).  `sched_pipe_unrepoint()` puts the recorded
pointer back when the split's compute is enqueued, and `pipe_cur` is `-1` for a split the pipeline does not stage so
a serial split can neither read nor repoint a buffer another split filled.  It was masked by the expert cache (the
take-over serves the routed op, so the copy never runs) and reachable with `MOE_EXPERT_CACHE_MIB=0`: the first
prefill of a host-expert model aborted with `hipMemcpyAsync: invalid argument`.  `WORKLOG.md` 261204.017.  A `ctx_other` is the
constructor's adoption rule; a draft context with its own cache is not this layer's.  The delivery's four tests
(`test-kv-cache`, `test-fp8-kv`, `test-arg-parser`, `test-llama-context`) are never exempt from
`check-offline-tests.sh`.  **The stage-slot free event belongs to the CONSUMING backend** (r442, contributor PR
#438, @briansp2020): the event that frees a slot for the next fill was recorded on
`sched->pipe_backend[b]` -- the backend of the buffer's last successful fill -- while the recording stream is the
consuming split's.  `pipe_backend[]` is only set after `stage_buffer()` returns a slot, so a REFUSED fill (the
transport region is carved per device, when that device's wide view is placed, so the pass before the placement
refuses by design) leaves it naming the other device, and `hipEventRecord` of device A's event on device B's
stream aborts with `ROCm error: invalid resource handle` at the first long prompt.  The record now names
`split_backend_id`, which always owns the recording stream.  It is the other half of `0007`'s fill-wait fix and
the two are one contract: a slot's free event is recorded by its consumer and waited on by its next filler, both
on the backend that owns the slot memory.  Measured on the r442 tree and negative-tested on r441 with a
scratch-build refusal injection (the delivery ships no such hook by decision, 2026-12-06); section **E** of
`scripts/gate-stage-keepup.sh` pins the layer-split shape and its text.  **The gather's used-expert bitmap is
allocated here** (r407, issue #398, @DanoPTT): the
bitmap is built by one kernel and read by the next on the same stream, and on gfx1201 + Windows its contents are
intermittently lost across that boundary while the async-input batch uploads are pending -- the gather then skips
every row of a ROUTED expert and the prefill is NaN (~1 start in 4).  It is allocated `hipExtMallocWithFlags(...,
hipDeviceMallocFinegrained)` on HIP, which is the one thing that fixes it (14/14 against ~1/4; `Uncached` still
fails, a private buffer still fails), and which costs nothing off the reporter's platform: on gfx1201 + Linux the
allocation is ordinary VRAM and the bitmap's access pattern is below the noise of its own launch.  `INVARIANTS.md`
r407, `DIAGNOSTIC.md` §38.  **The GDN rollback seam is here, and since r417 it is ONE engine** (`TODO` #401): the
delta-net/KDA architectures **replay** (upstream's `ggml_gated_delta_net_ext`, one state plane plus the pending
columns), `cparams.rs_replay` is derived from `n_rs_seq > 0` + upstream's arch list with no switch, and the
snapshot form with its `n_rs_batch` bound is deleted.  `llama-graph`'s rs input carries upstream's
`rep_n`/`rep_cols` plus `s_copy_extra`; `rs_max` is swapped out under `if (!rs_replay)`.  **The SSM architectures
keep upstream's K-snapshot form** (`ggml_ssm_scan(..., K)`: mamba/nemotron-h/dsv4/lfm/inkling2/plamo2), which is why
the memory module keeps its `1 + n_rs_seq` planes, `rs_idx`, `rs_max` and `s_copy_extra` for `!rs_replay` — those are
**not** the deleted engine.  **The moved-out rollback bound is kept since r412** (PR #414): upstream #31669's
`src_cell.rs_max = 0` is the complement of a copy upstream does and the delivery does not — `s_copy_extra` relocates
the extra states' snapshot planes 1..`n_rs_seq` with their final state, keyed by the row the next ubatch reads, so the
rule only refused legal rollbacks (`test-recurrent-state-depth` Phase C 15/15 fail -> 0; a 4-slot `--kv-unified`
speculator server aborted in `common_context_seq_rm`).  `LLAMA_RS_MOVED_OUT_ROLLBACK=0` is still the A/B arm and it
now governs the **SSM form only**, and **the bound and the relocation go together**: a future re-base that drops
`s_copy_extra` must drop the bound with it (`INVARIANTS.md` r412/r417).

**Notes (cont., r417).**  The GDN replay conv path reads its history as a **copy** (`build_rs(..., gathered=true)`),
never the live cache view `build_rs`'s from-cache form returns: it stores the new conv window into that same row later
in the same call, and it returns before its caller builds the conv node, so it cannot honour the declaration's
"expand every reader before the store" rule.  Without the copy a committed prefill (`n_from_w == 0`) made the store's
source a bare view of `x`, which ordered the store first and had the conv convolve its own output window — arming a
rollback depth moved the model's own row-0 logits by up to 16 and `gate-spec-gdn-split.sh`'s cross-arm text check
failed (`GREEDY-PURITY.md` §117, `TODO` #423 closed).  The unarmed path is safe by construction (its store's source is
`conv_input`) and the fused conv does its read and its write in one kernel; nothing there changed.

**r421 — the loader's own staging path (`LLAMA_LOAD_ANON_MLOCK`).**  A non-mapped `--load-mode`
(`dio`/`mlock`/`none`) used to read weights through the loader's per-tensor `malloc` staging block / driver upload
ring, and that host staging cost the windowed KV's staged transport its whole win (9.4 against 14.3 t/s on the
3-device x8 box; 16.5 against 24.7 on the x16 box — the same 0.66 ratio both boxes).  The loader can now read a
non-mmap mode into buffers **it owns**: page-aligned anon `mmap` + `MADV_HUGEPAGE` + `mlock`, uploaded
synchronously.  It is **implied by a windowed run** and by nothing else — `common_init_from_params()` sets it when
`--kv-window != 0` (or the `LLAMA_KV_RESIDENT_CELLS` alias) and the user has not, so a non-windowed run loads
through exactly the path that shipped before, and an explicit `0`/`1` wins.  Measured on this box: every
`--load-mode` reads 24.7 t/s on the staged 63 k arm with one text (`d9abefe5f103`, equal to the pre-arm tree) and
the copy overlap returns to 86.5 % from 62.7 %.  The **wider** host-allocation policy (owning the pages *and*
keeping the async upload ring) is `wip/host-memory-unification/` — opened, assessed, **not** activated here.
The arm itself is block `0000`'s (`src/llama-model-loader.cpp`) and the windowed-run implication is block
`0014`'s (`common/common.cpp`); this r421 note originally placed both under block `0012` (corrected at r582,
issue #591).  Since r582 the arm is Linux-only and an unavailable/failed anon staging allocation falls back to
the normal `read_buf` staging path with one WARN (`patches/README.md` 261221.011).

**r423 — the host PLE gather hints each table page ONCE (contributor PR #427).**  The host-table gather (every arm
whose 10-27 GiB `per_layer_token_embd` is served from the host mapping, which is the default for qwen4exp here — `-ot
per_layer_token_embd=CPU` is not needed) called `madvise(MADV_WILLNEED)` once per gathered row group: ~33k calls per
2048-token ubatch, 15-25 ms of host time each ubatch once the pages are resident, and it sits ahead of the gather
fan-out, i.e. while the GPUs idle between ubatches.  A prompt-sized batch now keeps one bit per page on the model
(`llama_model_qwen4exp::ple_advised`) and gives each page once; **the marks are forgotten whenever `/proc/vmstat`
reports file-page reclaim** (`pgsteal_file`, or the `pgsteal_*` sum on an older kernel, plus `page_cache_drop`) since
the previous batch, or cannot be read — so a box short of RAM keeps the per-row path `archive/work/ple-residency` measured as
load-bearing (removing that loop costs 40 % of prefill / 1 708 -> 1 046 t/s).  Decode steps (fewer than 4096 gathered
rows) keep the per-row call, and the marks are **Linux-only**: macOS has no reclaim counter, so a mark could never be
forgotten there and a reclaimed page would be faulted back one row at a time, which is the cost the hint exists to
avoid; Windows keeps its single `PrefetchVirtualMemory` call.  Measured on Qwen4-35B-A3B Q8_0, 3 GPUs `-sm layer`,
`prompts/prose-rdna-boosts.txt`: **34 % of the calls dropped** (84 848 -> 55 772 on a 5 268-token prompt), prompt eval
1847.1 -> 1834.6 ms warm and 6 649.7 -> 6 584.1 ms on a cold page cache (-0.7 % / -1.0 %), one text, decode unchanged
(the submitter's 3-4 % with `draft-mtp` on a 10.7 GiB Q4_K_XL arm is 4-5x what this box reads — the mechanism
reproduced, the magnitude did not; the 26.8 GiB Flash-Next arm reads neutral).  `LLAMA_PLE_ADVISE_ONCE=0` is the kill
switch and `LLAMA_PLE_CENSUS=1` the census (`DIAGNOSTIC.md` §4).

**r427 — the layer split divides the layers that CARRY weights (issue #420).**  `hparams.n_layer_all` is a **cache
slot** count, and for a model that runs some layers more than once it is larger than the number of weight layers:
`inkling2_loop` (Inkling 2 Mini) has 24 blocks with layers 6-17 run three times, so 48 slots over 24 weight layers,
and slots 24-47 read blocks 6-17's weights.  `load_tensors()` divided the SLOTS, so a default 50:50 split of two cards
put slots 0-23 (every weight layer, then the output layer) on the first card and slots 24-47 on the second: 25.6 GiB
+ 0.5 GiB, one card ran the whole model, its KV was read over the link, and `resolve_fused_ops` stood Flash Attention
down for every layer whose cache had moved.  Measured on gfx1201 x2 (Inkling-2-Mini Q8_0, q8_0 KV, `-fit off`,
llama-bench pp2048/tg128 d0): **940 / 18.7 t/s against 1718 / 39.4 on ONE card**, and a 6.4 GiB compute buffer that
did not allocate.  The split now resolves one device per **placement unit** (`llama_model::layer_weights(il)`: the
identity for every arch that visits each layer once, `layer_phys(il)` / `il % n_layer_phys` for `inkling2_loop`,
`nanbeige`, `metis16`) and maps each cache slot onto the unit whose weights it reads: 1580 / 35.5 t/s with the model
bytes at 13.9 + 12.2 GiB.  `-ngl`, `-tensor-split` and `--fit` count the same units (`llama_model_n_layer_weights()`;
`-ngl 13` reads `offloaded 13/25`, was `13/49`), and `-ncmoe`'s tail bound — which names the file's own `blk.<i>`
blocks — was the same defect and was SILENT: on a 24-block model it asked for `blk.36..47` and hosted nothing
(`-ncmoe 4` now hosts `blk.20..23`).  A layer split cannot make one sequence faster than one card (a serial chain plus
a copy and a synchronize per boundary), so the win is fit and sane balance, not throughput (`INVARIANTS.md` r427).
`LLAMA_LAYER_WEIGHTS=0` is the pre-r427 placement (`DIAGNOSTIC.md` §42).  Gate `gate-loop-layer-split.sh` (55).

**Gate** `gate-state-pipe.sh`, `gate-ckpt-reuse.sh`, `gate-meta-seg-drain.sh`, `gate-seqpar.sh`,
`gate-gather-mask.sh` (r407: the bitmap's memory type and the used test's answer-neutrality), `gate-ple-advise-once.sh`
(r423: the marks are used at all, the reclaim reset is live, the kill switch restores the per-row path, and a
sub-4096-row arm is inert), `gate-loop-layer-split.sh` (r427: every looped cache slot on its weights layer's device,
the attention-device probe, `-ngl`/`-ts` in weight units, and the kill-switch arm as the positive control),
`gate-kv-residency.sh`,
`check-offline-tests.sh` (whose `test-recurrent-state-depth` Phase C is the moved-cell bound's only oracle; it needs
CPU **and** a multi-device `-sm tensor` arm, because `llama-cli` never rolls back — r412).

**r440 (issue #440): the slab's fit failure prints the LADDER, and the transport region yields to the cache.**  The
decline used to name `GGML_CUDA_SLAB_RESERVE_MIB` -- the shape of the ladder, not the terms in it -- while the binding
term on a 24 GiB card with MTP was another FEATURE's reserve; the issue's reporter swept `-ncmoe` values for a session
because of it.  `ggml_cuda_slab_report_fit` now prints every term with its size (free, reserve = headroom + draft/aux,
work, arena floor, transport), marks the draft term as the speculative context's, and prints the
`GGML_CUDA_SLAB_MIN_ARENA_MIB` value that *would* have fitted (computed from the same numbers, not suggested).  Two
further changes ride with it: the **transport region is YIELDED** when `work + floor + transport` fails but
`work + floor` fits (a prefill throughput feature must not cost the whole expert cache -- measured `-ncmoe 4`:
STREAMING 73.4 t/s -> arena 2212.9 MiB at 98.4 % residency, 96.7 t/s, same text; this is the `GGML_SCHED_STAGE=0`
trade the reporter had to make by hand on issue #117), and `ggml_cuda_slab_reclaimable()` reports the reserve the slab
never mapped (declaration in `ggml-cuda-vmm.h`, block `0001`).  `INVARIANTS.md` r440 items 2 and 4.

**r434 — the memory-fit arithmetic counts what a load makes RESIDENT (issue #435).**  `weights_resident_bytes()` is
the number every fit check compares against a ceiling: a `TENSOR_READ_LAZY` table the lazy mode really reads row by
row costs nothing (its pages are the model mapping's reclaimable page cache), the managed reader costs its
`--lazy-size` bounded pool (r581; the old `LLAMA_LAZY_BUF_MB`/`mlock`/`mlockr` wording is historical) and `off` costs the whole table because it makes it resident; an
in-file MTP/nextn head the load does not ask for is skipped, so it is not charged either.  The mode/size/platform
gates are shared with `lazy_read::add()` (`whole_gate`), so the plan that decides what stays resident and the load
that decides what to read row by row cannot drift.  The arch is asked, not the name: gemma3n stores a whole
resident `per_layer_token_embd.weight` where gemma4/deepseek41/hy_v4_flash/qwen4exp mark it lazy, and a marking the
predicate does not know is counted as resident (the safe direction) with one warning.  `INVARIANTS.md` r434.

**Credit** @briansp2020 (Windows host memory, the batched state copy's destination), @slavap (the per-copy input
event), @autopeasant (the offline ctest sweep), @overdoingism (the recurrent moved-cell rollback bound, PR #414; the
host PLE WILLNEED-once marks, PR #427), @mjohanning99 (the repeated-layer layer split, issue #420).

**r437 (PR #436, co-author @briansp2020): the GDN conv fold takes the replay CONCAT and `x` as a row view.**  r417's
`rs_replay` graph builds the conv window as `CONT(TRANSPOSE(GET_ROWS(history, rep_cols)))`, so the CONCAT's next node
is the `SSM_CONV` itself and `gdn_conv_check` (which wanted a tail `VIEW`) declined the fold in **every** GDN layer;
and qwen4exp merges the qkv and z projections, so the conv input is a row view of the wider GEMV output while the
matcher read `tr->view_src` and declined `st->ne[1] != C` — again in every layer, in decode, verify and prefill.
`gdn_conv_check` now accepts a CONCAT followed directly by its `SSM_CONV` (no other reader, not an output) and the
CONCAT branch runs the direct conv itself; `x` is the transposed tensor itself (a whole tensor, or a row view at
offset 0 of an F32 root), `gdn_conv_direct_kernel` / `gdn_concat_tail` read it with its row stride (`xs`), and the
allocator deps hold the **root** (`x_root`) until the conv output is written.  `GGML_CUDA_GDN_CONV_REPLAY=0` restores
the unfused chain (in the replay graph the conv then takes no fusion at all), `GGML_CUDA_CONV_DEBUG=1` prints
`GDN_CONV_DIRECT …` once.  Measured: `ssm_conv_f32` 990 -> 0 with `gdn_conv_direct_kernel` 990 on the same arm,
tg128 +2.4 % / MTP-3 decode +2.6 % (gfx1201, 3 devices); text and prefill logits byte-identical.

**r441 (PR #437, register @briansp2020): the PLE conv reads its window from the CONCAT, and decode takes the fold.**  On Qwen4-35B-A3B the graph's conv-state update CPY writes the state buffer **before** the first tap, so `ple_conv_check` declined — the kernel would have read the new state as history — and the fold was prefill-only (`T >= 256`) on every class that did match.  When the state CPY is the only hazard the match is now `from_concat`: the tail writer fills the whole concat at the CONCAT node (the unfused CONCAT's values, before the state CPY in graph order) and `ple_conv_kernel<…, FROM_CC>` reads its window from it with the same zero bound past `T + H`; the allocator holds the concat until the conv output is written, registered for every match because the compute pass decides the mode on its own graph.  The minimum ubatch is `GGML_CUDA_PLE_CONV_MIN_T` (**default 1**, i.e. decode takes it; `256` restores the pre-r441 limit), `GGML_CUDA_PLE_CONV_FROM_CONCAT=0` restores the declining matcher, and a BF16 conv weight is accepted (the chain's BF16 -> F32 cast and the kernel's load are the same widening).  Only this pattern widens (H 9, four tap CONTs, one sequence); the `rs_replay` verify graph keeps declining.  Text byte-identical over 3 repeats per arm on `-sm tensor` and `-sm layer`, fused == `GGML_CUDA_DISABLE_CONV_FUSION=1`; `scripts/gate-ple-conv.sh` (gate 57) is the arm that keeps it honest (`DIAGNOSTIC.md` §45).  **Since r552 (261217.027) the fold no longer intercepts the CONCAT node:** the graph's vectorized CONCAT op runs normally and computes the window the `from_concat` kernel and the state-tail CPY read; the scalar tail writer is no longer launched.

**r447 — the MTP draft vocabulary subset ships again (`DECISIONS.md` D207 AMENDED), and it is THREE-WAY.**  With
upstream's `d2t` table now in the tree, `--spec-draft-mtp-vocab N` is one of three arms and this layer owns the seams:
`llama_mtp_draft_vocab` (`src/llama-model.h`, defined where it is first used — `0000` no longer declares a placeholder),
`llama_context_params.mtp_draft_vocab`, `llama_cparams.mtp_draft_vocab`, `llama_context::mtp_draft`, the
`llm_graph_params`/`llm_graph_context` `mtp_draft` pointer (compared on graph reuse, so a probe graph and a real graph
never share a cached layout), the per-model `mtp_draft_mutex`/`mtp_draft_cache`, and the two graph sites that scatter a
subset into a full-vocabulary `-inf` row (`qwen4exp.cpp`, `gemma4-assistant.cpp`).  **The context ctor is where the
precedence is decided and where the census line is printed** — one `-lv 4` line per MTP draft context naming the arm
that ran (runtime subset / `d2t` trim / full vocabulary) plus a warning naming the fallback when a request is declined.
That line is the only oracle for the arm: the target verifies either way, so two arms can read identical text.

**r464 (contributor PR #442, `@briansp2020`) — the full-head switch rides on the SUBSET'S OWN MEMBERSHIP, never on
`N`.**  The MTP drafter falls back to the full head for a request whose recent text the subset cannot draft, so
`llama_context` gains `llama_set_mtp_draft_full()` (non-zero when the context holds a subset, 0 when the call is a
no-op) and `llama_mtp_draft_vocab_contains()`, and `graph_params()` carries the subset pointer only while the full head
is off (graph reuse already compares that pointer, so a flip rebuilds the draft graph once, never replays a graph built
for the other head).  Membership is a bitmap built from the subset's `ids` (`llama_mtp_draft_vocab::member`), NOT
`id < n_keep`: on a `d2t`-trimmed head `n_keep` is a ROW COUNT and the rows scatter to the file's mapped ids, so the
cutoff and the subset are different objects there — which is why the API answers a token and the builder lives in
`0013`.

**r456 — the `-sm layer` compute-buffer skew, the prefill reuse skip, and the indexer pool's prefill arm (PR #457).**
Three separate mechanisms, deliberately recorded separately.  (1) `score_wmma_mask` / `score_wmma_weights` were
shared across layers **by name**, while the scheduler deduplicates a split input by `hash_id(tensor)` -- the
per-layer `ggml_view_4d` pointer -- so under `-sm layer` (where `n_copies = 4`) a zero mask was copied once per layer
per copy slot onto every *other* device: keying the tensors by `model.dev_layer(il)` and returning the base tensor
when the dims already match measures **1972.49 -> 625.76 MiB** of `ROCm1` compute buffer at `-c 131072 -ub 1024
-sm layer` on 2x R9700 (the author's 1M-ctx shape is -10.73 GiB).  `-sm tensor` is one Meta device with
`sched copies = 1`, so the defect cannot exist there and the change is inert (273.56 MiB on both builds).  (2)
`process_ubatch` skips graph reuse for prefill ubatches wider than 65 tokens when `cparams.pipeline_parallel`: the
reuse branch's `ggml_backend_sched_synchronize` (kept against upstream `62d6c8cb3`, D103) drains both GPUs between
chunks while the KV bucketing keeps `can_reuse()` true across a whole prefill -- **63k prefill 3173.5 -> 4983.6 t/s
(+57.0 %)** plus +23.5 % on a *dense* 27B at ub 256 / pp8192, so it is a generic layer-split fix, not a qwen4exp one;
`LLAMA_PIPELINE_PREFILL_REUSE=1` restores the old behaviour (`DIAGNOSTIC.md` §47).  (3) the derived indexer pool
(`qsa_pool` + `ggml_indexer_fill`, previously reachable only on the single-token decode append) gained a
single-stream **prefill** arm behind a monotonicity/contiguity guard, and it ships **OPT-IN**
(`LLAMA_QSA_PREFILL_POOL=1`, `ENVIRONMENT.md` §48): against the `mean -> rms_norm -> rope_multi` chain it replaces it
measures mean KLD 0.0040 (f16) / 0.0055 (bf16) / 0.0061 (q8_0) at ctx 8192, because the fill kernel's arithmetic is
the fused `INDEXER_SCORE` raw pass's, not the chain's (`TODO` #459).  Its throughput value on the delivery's own
shapes is nil (5967.3 t/s with the pool vs 5931.5 without at 63k), so what the opt-in buys is the -563 MiB compute
buffer and the `O(ubatch)` indexer work at 1M ctx.  The pool's **decode** arm is unchanged.

**r459 — the Meta planner serves the window of a state-less VIEW (issue #434).**  `ggml_backend_meta_split_plan` now
resolves a contiguous view whose split state is `GGML_BACKEND_SPLIT_AXIS_UNKNOWN` to its base and shifts the window,
and the scheduler's prefetch skips a zero-byte input; together they are what lets a `-sm tensor` CPU split's input be
prefetched instead of synchronized per input (block `0000`'s r458/r459 pass).  A non-contiguous view asserts with a
named message rather than planning something wrong.  **Gate** `test-backend-meta-plan` (26/26), `gate-seqpar.sh`,
`gate-meta-slot.sh`, and `gate-sched-prefetch.sh`'s section B.

**r462 (PR #458): the `LLAMA_QSA_PREFILL_POOL` note tells the truth again (comment only).**  `qwen4exp.cpp`'s prefill
arm still opened with "default ON; `LLAMA_QSA_PREFILL_POOL=0` restores …" and then said "DEFAULT OFF" — the pre-r456
header was never rewritten when the switch was inverted — and its reason (\(TODO\) #459: the fill kernel is not the
chain's numbers) stopped being true in this release.  The block now states one position: OPT-IN, bit-identical to the
chain since r462 (mean KLD -0.000000 / 100.000 % at f16 and q8_0), default still off because its throughput on the
delivery's own shapes is flat and what it buys is the 1M-ctx compute buffer, and flipping it is a default-on decision
these arms are the evidence for.  No code moves.

**r470 (PR #466, @zhq445078388) — the Meta split-state pre-warm stops paying for its own arena.**  The walk's
containers came from a `std::pmr::monotonic_buffer_resource{1 MiB}` released before every walk; that constructor owns
no buffer, so `release()` handed the chunk back to the upstream allocator and the next walk took a new one
(`VirtualFree`/`VirtualAlloc` plus its zero-page faults per walk on MSVC, arena churn on glibc).  The arena now borrows
a per-thread 1 MiB buffer that is never released, the cache test asks each tensor's OWN buffer context (the root's
context read a false negative on 95.6-98.0 % of the sources living in another meta buffer) and prunes a source outside
every meta buffer, a source set that is already cached skips the walk, and a hit under the call's own key no longer
walks.  Measured (gfx1201): walk node visits 11.8 M -> 35 854, split-state CPU 180 -> 45 ms, `-sm tensor` prefill
+10.7 / +9.2 / +7.6 % on the three arms in `WORKLOG.md` 261210.011, text byte-identical on six shapes, prefill logits
bit-identical.  **The submission's cross-buffer prune is a false-positive risk** (it asserts another context's cache
state, which the walk cannot re-verify), so the delivery bounds the recursion instead of assuming it: a lookup that
still misses pre-warms its own ancestors (`ss_walk_running`), which keeps `calculate_split_state`'s depth at two frames
by construction where it was one (`MANIFESTS.md` gate row 09, `INVARIANTS.md` r470).  `GGML_META_SS_SCRATCH` and
`GGML_META_SS_VERIFY` keep their meaning (`DIAGNOSTIC.md` §51).  **Gates** `gate-seqpar.sh`, `gate-prefill-logits.sh`
at a 3-device `-sm tensor` point, `gate-host-pool.sh`'s `-sm tensor` arms, the `[SSDEPTH]` probe, `[SSPROBE]`, and the
`GGML_META_SS_VERIFY=1` sweeps.

**r514 (PR #516, register @briansp2020): `build_hc_mix` admits the fused hc mixer for a Q6_K up weight at low rank
256; exact default-on at r564.**  The gate (`up_q6k`) requires `w_up` Q6_K, `ne[0] == 256`, `ne[1] == hc_dim`,
contiguous at one Q6_K block (`nb[1] == ggml_row_size(Q6_K, 256)`), `w_down_f` rank 256, `hc == 4`,
`n_embd % 32 == 0`, `w_inject_f` Q8_0 or absent, and both hc weights in a non-host buffer; `LLAMA_HC_MIX_Q6K` is
default ON and `=0` keeps the chain (the flag is read once per process).  r564 made the fused path exact (the CUDA
kernel replays the chain's down split/reduction and Q6_K up dot); **r566 removed the `ggml_hc_mix_set_dsv4_pre`
call entirely** because the collapse and both DSV4 ops now use the chain's non-contracted MUL/ADD roundings.  Default
vs chain is 0.000000 / 100.000 % on gfx1201/gfx1100/gfx1151; prefill at ub > 8 stays the exact chain.  The CPU
op/reference and the op oracle are updated in blocks `0010`/`0012`'s shared files so every backend stays consistent.
Record: `DIAGNOSTIC.md` §59, `GREEDY-PURITY.md` §123, `benchmarks/2026-12-18-hc-mix-q6k-exact.md`.

**r525 (contributor PR #514, @zhq445078388): the large-kernel geometry constants and `GGML_CUDA_AR_LARGE_KERNEL` / `GGML_CUDA_AR_LARGE_BLOCKS` init reads.**  The behaviour is in block `0002`, `DIAGNOSTIC.md` §6 and `ENVIRONMENT.md` §6; `INVARIANTS.md` r525.

**r526 (contributor PR #519, @zhq445078388): native mixed K=q8_0 / V=q4_0|q5_1 in QSA/QSA3 and the compiled-pair context gate.**  `flash_attn_qsa` is templated on `<D,type_K,type_V>` (native K=Q8_0 / V=dequant arm); `qsa3_pack_values_{q4_0,q5_1}_kernel` and the pack-view predicate accept V Q4_0/Q5_1 only with K=Q8_0 (the mixed pair; diagonal V packs keep their F16 cast); `ggml_flash_attn_qsa_set_packed()` allows those V types only for K=Q8_0; `qwen4exp.cpp` separates `type_k`/`type_v` in the QSA/QSA3 predicates and pack builders; `llama_kv_mixed_pair_supported()` probes the assigned device(s) via `ggml_backend_dev_supports_op()` (FLASH_ATTN_EXT, and FLASH_ATTN_QSA on qwen4exp) so an uncompiled pair is refused at context creation instead of falling back to CPU, lifting the QWEN4EXP exclusion while retaining MLA/DeepSeek32/DeepSeek4/DeepSeek41; `test-backend-ops` adds 20 mixed `FLASH_ATTN_QSA` cases (53/53 default and mixed builds).  The mixed-form error text is block `0300`'s; `INVARIANTS.md` r526, `DIAGNOSTIC.md` §8, `MANIFESTS.md` gate 7.

**261215.017 (r536, PR #515):** block `0012` also carries the generalized `hc_gate_mix` generalization (exact RDNA4 INT8 `IQ4_NL`/`Q8_0`, BF16 opt-in, RDNA3/3.5 default at `mmb_min_t()`), the `hc_gate_mix:` teardown census and the `DSV4_HC_PRE` test cases (see the 261215.017 amendment above; `ENVIRONMENT.md` §10.9 / `DIAGNOSTIC.md` §10.10).

**r572 amendment (contributor PRs #565 + #569, @zhq445078388, widened to Linux at review).**  (1) `wddm_free()` clamps a discrete GPU's free figure to `Budget - CurrentUsage` and logs `(local-budget clamped)` once (APUs/iGPUs and `GGML_CUDA_WDDM_FREE=0` unchanged).  (2) `optional_alloc_within_free_cap()` takes the incremental request and enforces the slab-inactive free-VRAM floor (`GGML_CUDA_OPTIONAL_ALLOC_MIN_FREE_MIB`, default 768 MiB, auto-raised by `GGML_CUDA_LOW_FREE_MIB + 256` / `GGML_CUDA_MIN_FREE_MIB`; `0` or `OPTIONAL_ALLOC_MAX_FREE_PCT=0` disables) on every HIP build, not only `_WIN32` — Linux dense models, declined slabs and `GGML_CUDA_SLAB=0` are covered; `h2d_scratch` is also under the existing slab-active cap on Linux.

**261227.020 amendment (r667, NemoChonk decode-width sparse attention + covering-pool map construction) -- the r657 decode-width dense fallback is replaced by the `kv_rows` + compact-mask sparse form (`LLAMA_NEMOCHONK_DECODE_SPARSE=0` restores it), and `devremap_prep_locked()` leaves a covering pool's non-resident map entries at `-1`.**  `llama_nemochonk_decode_sparse_enabled()` / `llama_nemochonk_decode_indexer_sorted()` and the `n_tokens <= 8` branch in `build_attn()` (after the `n_tokens > 8` sparse-direct branch) route decode/verify width through `build_rows_in_cell_order()` + compact mask, or `ggml_reshape_2d(top_k, ...)` directly when the fused decode indexer already emitted ascending rows (`tokens <= 7`, key type not F16/F32, power-of-two `top_k <= 4096`); `llama_nemochonk_decode_indexer_enabled()` in `models/nemochonk.cpp` widens `indexer_filtered_ok` to `tokens <= 7` under `LLAMA_NEMOCHONK_DECODE_INDEXER`.  In `moe-expert-cache.cu`, `devremap_prep_locked()`'s `if (submirror && !devremap_cold_ok_locked(t))` stops seeding a covering pool's cold ids so the block-`0008` repair path runs on the current routing (the `MOE_HOST_POOL_PARTIAL_REPAIR=0` kill switch stays in `0008`).  Sparse rows attention is a `family-switch` (`r667-nemochonk-decode-sparse`, decode-width ub=1 point 0.000509 / 98.876 %, near-tie text flip at 131K `n=512`, `GREEDY-PURITY.md` §133); the map construction and indexer wiring are exact.  Gate: `scripts/gate-nemochonk-decode.sh` (gate 91), `scripts/gate-moe-devremap-partial.sh` (gate 88).  `INVARIANTS.md` r667, `DIAGNOSTIC.md` §71, `WORKLOG.md` 261227.020.

### `0013` — F5/F6 · the MTP draft family

**r580 amendment (issue #583, @Radu0120) -- the DFlash/DSpark drafter aligns an embedding batch unless it is a pinned M-RoPE image.**  `common/speculative_impl_draft_dflash::process()` skipped `spec_draft_align_cache()` for every embedding batch, on the assumption that only an M-RoPE image reaches it and that such an image pins all of its rows to one position.  A non-M-RoPE vision model (Glimmer 1.5) gives its image rows consecutive positions, so when a reused prompt's first newly ingested batch was that image and the image straddled `n_prompt - n_swa` (or sat across the reuse gap), the stale draft-cache prefix was never dropped and the strict batch check rejected it (`inconsistent sequence positions` -> `failed to process mtmd chunk`, HTTP 500).  The skip predicate (`has_embeddings && n_rows > 1 && first_pos == last_pos`) is now computed once per sequence and used by both the alignment loop and the ingestion loop: every batch that will be ingested is aligned, and only a multi-row pinned M-RoPE image keeps its forward jump.  Gate: `scripts/gate-spec-reuse-window.sh` gained the two vision arms (`vision`/`vision0`).

**r571 amendment (issue #571) -- `test-mtp-draft-vocab` uses the non-deprecated batch API.**  The test now builds with `llama_batch_ext_init` / `llama_batch_ext_set_embd_state` / `llama_process` / `llama_batch_ext_free`.
*+2106 / −136 · 14 files · absorbed r382 02 (43 %), 13 (31 %)*

*(The counts above are the block commit's own `diff --shortstat` at r477: the earlier `+1517 / −77 · 9 files` and
`+1519 / −81 · 9 files` this section and the summary table carried were an r383 snapshot that had drifted, the
r476 snapshot read `+2064 / −124 · 13 files`, and the per-file table below lists the block's largest files rather
than all fourteen.)*

| lines | file | what it is |
|---:|---|---|
| 834 | `common/speculative.cpp` | the speculator: the per-sequence draft controllers, the verify/accept round, the draft ingest, the MTP hand-off |
| 282+53 | `common/draft-reserve.cpp`, `.h` | the draft reserve's split of the step |
| 142 | `common/speculative-adaptive.h` | the adaptive depth controller (the floor/cap/start rule) |
| 140 | `src/llama-model.cpp` | the model-side MTP head wiring (`h_nextn`) |
| 47 | `common/speculative.h` | the speculator's surface |
| 5 | `common/common.h` | the draft params (`n_start`, `n_min_adaptive`, the cache-type setters) |

**Knobs** `LLAMA_MTP_*` (the dev-rows path, the ingest tail, the op offload, and the r476 `LLAMA_MTP_INGEST_SYNC`
barrier), `LLAMA_SPEC_ALIGN[_WIDTH_BAND]`,
`LLAMA_DFLASH_INGEST_TAIL`, `MTP_DRAFT_N_UBATCH`, `--spec-*` (the draft depth, the reserve).  The draft-vocabulary trim is **upstream's `d2t`
tensor now** (a file that carries the table), not a CLI option (retired 2026-12-07, D207).

**Notes** a speculator must not choose the prefill split (`gate-spec-gdn-split.sh` exists because it once did), and
the MTP target's h-rows default to the **device** ingest path since r473.  It was the host readback from r293, and
that default was not reproducible under host-expert offload: a `draft-mtp` run with `-ncmoe 24 --limit-host-experts 8
MOE_EXPERT_CACHE_MIB=8192` read a different greedy text per fresh process (8/8 at `-n 300`), while the device ingest
reads one (`INVARIANTS.md` r471 item 4, `benchmarks/2026-12-10-mtp-host-rows-repro.md`).  `LLAMA_MTP_DEV_ROWS=0`
restores the host rows as the bisect arm.

**r476 — the host path is reproducible too, and the reason it was not is the shared cache.**  The two h-rows paths
differ in exactly one relevant way: the DEVICE path orders the two contexts against each other with its own events
(`ev_h_nextn_written` / `ev_h_nextn_read`), and the HOST path had no hand-over, so the target's next ubatch was issued
while the drafter's catch-up ingest was still in flight.  Since the expert cache is process-wide with no context
identity -- one table entry per `(layer, role)` (`tables=72` for 24 host layers x 3 roles: one arena, one residency
decision, one remap buffer), because the in-model MTP head is the same model -- both contexts churn the same slots, and
a slot the ingest refilled was read by the target's own MoE: the target's h moved (mean per-row cosine 0.17 at prompt
ubatch 1, ubatch 0 byte-identical) and its logits moved by max|d| 3.4-5.1 at an unchanged argmax, which is why the text
agreed for ~88 characters.  `mtp_ingest_sync_enabled()` drains the drafter once per catch-up ingest, host path only
(`LLAMA_MTP_INGEST_SYNC=0` is the kill switch): the ingest is one call per prompt ubatch, so it costs 2238.5 -> 2233.1
t/s prompt and 91.1 -> 90.8 generation and nothing per token.  The control that proves it is ordering and not pacing is
the same 3 ms of host time: spent after the ingest it reads one text 4/4, spent before it reads 4/4 distinct.  It is one
barrier at the one hand-over the design already had -- and that is the whole answer, not a partial one: the DEVICE path
host-blocks at exactly the same place (`get_h_nextn_rows` synchronizes `ev_h_nextn_written`, `set_h_nextn_rows`
synchronizes `ev_h_nextn_read`, both falling back to a full `synchronize()` before either event has been recorded), so
the host path now does what the device path does.  Both paths hand over the rows through a host-side wait; the barrier
is the same class of wait, device-wide instead of one event.  Refining it to a single event would remove a cost that is
already inside the noise (2238.5 -> 2233.1 t/s prompt, 91.1 -> 90.8 generation) and would need new cross-context API
surface, so it is not owed and is not recorded as debt.  `INVARIANTS.md` 261210.023.

**r477 (contributor PR #474, `@zhq445078388`) — the DEVICE path's per-round host stall.**  The r476 barrier is the
HOST path's; the DEVICE path had four host cost centres of its own, all removed or moved off the host here: (1)
`buf_h_nextn_dev` is now `GGML_BACKEND_BUFFER_USAGE_COMPUTE`, so the carried-row write takes
`ggml_cuda_async_input_set()`'s pinned ring instead of the `cudaStreamPerThread` `cudaMemcpyAsync` +
`cudaStreamSynchronize` fallback -- **`llama_set_embeddings_nextn_rows()` is therefore ASYNCHRONOUS**, and it stays
ordered only because the consuming graph compute waits on the ring's flush event and
`ggml_backend_cuda_buffer_get_tensor()` drains the ring before a D2H read (change either and re-examine the flag);
(2) the target->drafter hand-over in `decode()` is a GPU-side `ggml_backend_event_wait()` on the READER's stream
(the `state_backend` is resolved through the reading context, so the interlock survives) with the host
`event_synchronize()` kept on Metal for the command-buffer timeout; (3) the two h-rows events are cleared once
consumed -- neither was ever cleared before, so a completed write and a completed read were re-synchronized every
round; (4) a small verify batch (`h_rows <= 16`) is read in ONE D2H in `process()` and `accept()` is a host
memcpy, instead of a second synchronous `get_h_nextn_rows()` in every round where `n_accepted < n_rows - 1`.  On
this box the combination is **neutral** (4B 1-GPU 180.8 -> 180.5 t/s, 35B-A3B host-experts 91.4 -> 91.5, 27B
3-dev tensor 99.6 -> 99.8) and text-identical everywhere -- **the win is Windows-only** (+2.1 to +5.5 % on a
dense 27B, +2.1 to +6.2 % on a sidecar-MTP MoE arm, from 9 blocking WDDM synchronizations per round vs 1) and is
the submitter's measurement, not this box's.  Verified: `gate-moe-residency-repro.sh` 8/8 at the 8192 arena with
the `rows-host` arm and the controls, `gate-mtp-dev-rows.sh` at 1 and 3 devices, `gate-spec-purity.sh` (ten
four-axis points on both caches), `llama-batched-bench -npl 1,4,8`.  Record `archive/work/mtp-dev-rows-sync-overhead/`,
`INVARIANTS.md` 261211.001.

**Gate** `gate-moe-residency-repro.sh` (the reproducibility defect, including its r476 `rows-host` arm -- every arm of
that gate used to run the device default, so the host path had no gate at all after r473 flipped it; `LLAMA_MTP_INGEST_SYNC=0`
must make the new arm FAIL), `gate-mtp-dev-rows.sh`,
`gate-spec-align.sh`, `gate-spec-width-band.sh`, `gate-spec-gdn-split.sh`, `gate-spec-reuse-window.sh`,
`gate-mtp-purity` via the MTP four-axis protocol.

**Credit** Laurent Zuijdwijk, @hermeticvm (the drafter's KV realignment, issue #272).  Simon Teixidor's draft
vocabulary subset **retired from this block on 2026-12-07** (`DECISIONS.md` D207): he also sent it upstream, upstream
picked it up as `04b24aa53` (#29143), and the delivery now carries upstream's data-driven `d2t` form instead of a
runtime `--spec-draft-mtp-vocab` cutoff.  `CONTRIBUTORS.md` keeps his row.

**r447 — the subset BUILDER, the `common` wiring and the two qwen35 MTP graphs (`DECISIONS.md` D207 AMENDED).**
`llama_model::mtp_draft_vocab_get` copies the selected LM-head rows verbatim (in the head's own quant type, so a logit is
the same number the full head would produce) into a shared, immutable `llama_mtp_draft_vocab`, keyed
`(n_keep, buffer type)` and held by weak_ptr so contexts that ask for the same `N` share one copy.  Two selection paths:
the plain one (rows `t < N` plus every CONTROL/USER_DEFINED token, guarded by the whole-vocabulary BPE merge-order
check) and, since r447, the **`d2t`-mapped** one — on a file that carries the table the head is ALREADY trimmed and row
*i* is draft token `d2t[i]`, so the subset is the first `N` DRAFT rows and its scatter ids are the mapped token ids
(read back once at context creation; the merge-order guard is applied to the mapped ids, and a non-monotonic table
declines to the `d2t` path).  `common/speculative.cpp` copies the request onto the MTP draft context only, and the
qwen35/qwen35moe MTP graphs pick ONE scatter per graph: the delivery's when the subset's `src` is the head they score
with, otherwise upstream's `d2t` scatter (its assert on the loaded head is upstream's and stays).  The unit test
(`tests/test-mtp-draft-vocab.cpp`, per-context and concurrent creation) lives HERE with its feature and brings its
`tests/CMakeLists.txt` entry; `FILE-SET-RETIREMENTS.tsv` records the move from the old add-in-`0000`/delete-in-`0013`
form.

**r464 (contributor PR #442, `@briansp2020`) — the draft-vocab fallback, and membership is the `ids` the rows
scatter to.**  The builder fills `llama_mtp_draft_vocab::member` from the ids of EITHER arm (the non-`d2t` `[0, n_keep)`
plus control/user-defined set, and a `d2t` head's MAPPED ids), and `common/speculative.cpp` switches the request to the
full head when 1/8 or more of its last 64 tokens are outside the subset.  The flip is LATCHED for the request (a return
to the subset would pay another graph rebuild) and is decided at `begin()` from the request's own prompt, so the first
draft is already on the right head; `LLAMA_MTP_VOCAB_FALLBACK=0` stands it down.  Text cannot move (the target verifies
every draft), acceptance does: Qwen4-35B-A3B Q8_0, 2x R9700 `-sm tensor`, MTP-2, subset 98304 — zh **97/316 -> 122/266**,
ru **74/361 -> 127/255**, mix **133/241 -> 156/197**, exactly the full head's counts, while every English/code cell keeps
the subset's own acceptance and all 18 text arms read one sha per prompt.  `tests/test-mtp-draft-vocab` gains the
membership + switch arm (0 mismatches against the documented mask, the full-head arm equal to the reference decode,
the subset's logits restored exactly afterwards).

**r465 (PR #444, the alloc-dep move).**  The PR's `graph_optimize` alloc-dep additions land with the surviving copy of
the GDN conv block, which block `0013` moves from the compute loop into `ggml_backend_cuda_graph_optimize`.  This
block therefore also carries the removal of the compute-loop copy, unchanged from its pre-r465 form except that the
block both adds and removes the same four `add_alloc_dep` lines; `DIAGNOSTIC.md` §49.

### `0014` — F6 · the streamed KV

**r626 amendment (contributor PR #632, `@briansp2020`, register in `CONTRIBUTORS.md`) — the qwen4exp sparse-MTP draft KV window.**  A granted `--spec-draft-kv-window` routes qwen4exp's sparse-draft MTP context (`create_memory`) to the plain KV cache with dense draft attention (the indexer cache has no window), logging one reroute INFO beside the existing window-geometry INFO; a declined window keeps the sparse hybrid-idx cache at full `-c` cells and logs the same WARN; `graph_mtp` follows the memory type actually built via `dynamic_cast`.  `--spec-draft-kv-window 0` is unchanged.  `common/draft-reserve.cpp`'s comment corrected (a separate `-md` qwen4exp head also takes a granted window; the reserve still over-charges it conservatively).  `scripts/gate-qwen4exp-mtp-window.sh` is gate 77; records `ENVIRONMENT.md` §3/§17.2, `INVARIANTS.md` r626, `patches/README.md` 261224.011.

**r624 amendment (contributor PR #626, `@briansp2020`, register in `CONTRIBUTORS.md`) — the ngram-mod rollback-window share.**  `need_n_rs_seq()` (here) now covers the ngram-mod draft length up to the 15-token rollback bound (with or without a model drafter; `LLAMA_SPEC_NGRAM_MOD_RS_SHARE=0` kill switch, default on), and `common_init_result` caps the share at the MoE verify band − 1 and below the ubatch, dropping it when ngram-mod drafts cannot be that short.  A covered ngram-mod draft takes the device `seq_rm` instead of the host checkpoint; the model drafter's `n_max` is never lowered and draft contexts keep `n_rs_seq = 0`.  `tests/test-spec-type-exclusion.cpp` covers the predicate; records `DIAGNOSTIC.md` §3, `INVARIANTS.md` r624, `GREEDY-PURITY.md` §129, `patches/README.md` 261224.007.

**r587 amendment -- the stage fill moves off the HIP copy stream to a direct ROCr/HSA SDMA async copy (default on, `LLAMA_KV_STAGE_HSA=0` restores the HIP path).**  The overlapped KV stage (r421) issued its K/V fills with `cudaMemcpyAsync` on `cuda_ctx.copy_stream()` and ordered them with cross-stream HIP events.  On the 35B-A3B hybrid + DFlash2 shape that left the fill exposed: at 240K/`--kv-window 90112` the shipped stage read 58-62 t/s against 103.9 resident, with the copy census exposing ~73 % of the 29.4 ms/step fill.  Allowing CUDA graph capture did not help — once capture is made lossless (the first fill of a capture/chunk skipped its consumed wait; a capture-start fork event fixes it), `rocprofv3` shows HIP graph capture lowers each `cudaMemcpyAsync(H2D)` fill to a GPU `__amd_rocclr_copyBuffer` kernel on the compute streams (120 on stream 2 + 56 on stream 3 per generation at 70K/4K; a manual `hipGraphAddMemcpyNode1D` does the same), so the captured path serialises the copy on the GPU instead of overlapping it on SDMA.  On Linux HIP the fill now goes through `hsa_amd_memory_async_copy_on_engine` (K+V batched on one `hsa_signal_t` per slot, the previous reader ordered by host `cudaEventSynchronize` of its existing consumed event and the consumer host-waiting the signal before the FA launch; the GPU keeps executing already-queued compute).  The stage still declines graph capture, and on non-HIP/non-Linux builds or when the HSA agents/engine cannot be resolved the code logs one WARN and falls back to the pre-r587 HIP path.  `LLAMA_KV_STAGE_HSA=0` is the kill switch/A-B arm (`DIAGNOSTIC.md` §17.0).

**Issue #610 amendment (r602).**  The same layer declares the Linux HSA runtime link dependency on the `ggml-hip` target (`find_package(hsa-runtime64 REQUIRED)` + `hsa-runtime64::hsa-runtime64` under `CMAKE_SYSTEM_NAME STREQUAL "Linux"`), so a static project-library build (`BUILD_SHARED_LIBS=OFF`) resolves the direct HSA symbols instead of failing at the executable link.  Shared builds are unchanged; no runtime path changes (`INVARIANTS.md` r602).

Matched frozen-sidecar Qwen3.6 Q4_K_M + DFlash2 n7, q8_0 KV, `-ncmoe 22`, 128 tok (text byte-identical across all arms):

| depth / window | shipped stage | HSA stage (default) | resident `--kv-window 0` | text hash |
|---|---:|---:|---:|---|
| 96K / 90112 | 110.5 clean | **113.26** | 119.22 | `b8f6b90a9b72fff4` |
| 96K / 16384 | 80.26 | **107.06** (kill switch 79.14) | 119.22 | `b8f6b90a9b72fff4` |
| 160K / 90112 | 73.06 | **97.76** | 106.83 | `292bd77eaf8117c1` |
| 240K / 90112 | 61.94 (earlier 58.34) | **84.82** | 103.90 | `742b396ae616f9dd` |

The HSA default selected engine `0x2` (`hsa_amd_memory_copy_engine_status` available mask `0x3`) on gfx1201/ROCm 10.2.  Verified: `scripts/gate-kv-residency.sh` (its **stage arms**: `sref` vs `shsa` default vs `ship` kill switch must read one text, both stage arms must show `staged N>0`/`faults 0`, default must log the HSA engine and the kill switch must not); window/pool arms pass; `scripts/gate-prefill-logits.sh` **0.000017 / 99.922 %** (unchanged); `scripts/gate-state-pipe.sh` PASS; `validate-set.sh`, `check-shlib-symbols.sh`, `check-gen-docs.sh`, `check-windows-portability.sh` PASS; 70K/`--kv-window 4096` llama-cli arms (`LLAMA_KV_STAGE=0`, default, `LLAMA_KV_STAGE_HSA=0`) read one text `96 chars sha=21855420f42b`; `WORKLOG.md` 261221.033, `INVARIANTS.md` r587, `benchmarks/2026-12-21-kv-stage-hsa.md`.  **Multi-host closeout (2026-12-22, tree `ec4b49712c861298375e5a5d4556868c08fc94c1` / tip `e1c8ee3d4`, ROCm 10.2, all build rc 0; no patch change):** `soar` 3×gfx1201 full `gate-kv-residency.sh` PASS including window/stage/pool/pstale/multi-device pool (stage hash `865b41ce941e`, engine `0x2`/`0x3`, staged `639/640`), 3-device and 2-device `-sm layer` stage arms `040c67f10773`/`865b41ce941e` with engines `0x2`/`0x3` on every device and staged `191/192`, `255/256`, `191/192` / `319/320`, 3-device tensor at `-ncmoe 0` (`-ncmoe 22` refused at load by the degenerate host-expert split) and 2-device tensor at `-ncmoe 22` both decline the row split and read resident==spill (`040c67f10773`/`865b41ce941e`), `gate-kv-window-split.sh` PASS, prefill-logit `0.000000 / 100.000 %`, `gate-state-pipe.sh` PASS, shlib 16/16; `halo` gfx1151 `gate-kv-residency.sh --window-only` PASS (stage `865b41ce941e`, engine `0x1`/`0x1`, staged `919/920`, window `be904e86f248`; prefill-logit `0.000571 / 98.892 %`; forced HSA-unavailable fallback logs one WARN and takes the HIP path with same hash/staged/faults 0; shlib 16/16); `fingon` gfx1100 PASS after the gate fix (RDNA3_0 stage unreachable under defaults -- TILE decode ignores the stage, prefill MMA stages F16 -- so `scripts/gate-kv-residency.sh` pins `GGML_CUDA_FA_STAGE_MAX_MB=1` on gfx1100-1103 only, and the measured hold-off-vacuous default list is `gfx1151 gfx1100 gfx1201`; stage `865b41ce941e`, engine `0x2`/`0x3`, staged `919/920`, faults 0; window `2eef5f75fb9d` with `MODEL_WIN` substituted Qwen3.8-27B-UD-Q4_K_M; prefill-logit not runnable -- no recorded base; shlib 16/16).  All GPU journals clean.  The per-device HSA state and the stage's layer-split support are now validated on 2 and 3 devices; no multi-host HSA arm remains owed.

**r571 amendment (issue #571) -- unused GiB/MiB/kiB constants removed and KV warning format fixed.**  `llama-expert-gtt.cpp` / `llama-expert-tier.cpp` drop unused constants; `llama-kv-region.cpp` prints `cost.text` through its own `%s` so the format string consumes every argument.
*+7124 / −125 · 34 files · absorbed r382 14 (39 %), 12 (22 %)*

| lines | file | what it is |
|---:|---|---|
| 1749 | `ggml/src/ggml-cuda/ggml-cuda.cu` | the engine's streamed-KV seams: the region provider's device side, the spill/attendance plumbing, the `d2h:` census |
| 1093 | `common/fit.cpp` | the fit advisories: what a placement can buy, and the transport region's budget |
| 712 | `src/llama-kv-region.cpp` | the provider: the growable region, the fixed-VRAM window (`get_n_kv_used`), the attendance pool's cell tables, the ring.  Needs `#include <stdexcept>` for its `throw`s: libstdc++/libc++ reach it transitively and the MSVC STL does not, so a Windows build fails without it (issue #406, [@Nyshone](https://github.com/Nyshone); the same defect was in `src/llama-expert-gtt.cpp`, and `scripts/check-windows-portability.sh` now fails on the class) |
| 498 | `common/common.cpp` | the speculator's common half and the `-of` tag table |
| 428 | `common/sampling.cpp` | the exact top-k fast path (and its penalty arm) |
| 370 | `src/llama-expert-tier.cpp` | the expert tier's host side (shared with `0015`) |
| 236+48+17 | `tests/test-speculative-adaptive.cpp`, `test-spec-type-exclusion.cpp`, `test-arg-parser.cpp` | the streamed-KV/draft-ring tests |
| 169 | `common/common.h` | the placement params |

**r542 (issue #544, reported by @DanoPTT)** the three `std::vector<common_speculative_type>` assertions in `tests/test-arg-parser.cpp` parenthesize their brace initializers (`std::vector<T>({...})`) so the comma in the two-element list is not a top-level `assert` macro argument separator; the local glibc's variadic `assert(...)` hid the non-variadic-`assert` Clang error.  Gate: `scripts/check-macro-brace-init.py`.

**r523 amendment (contributor PR #522, @zhq445078388) -- the KV-region row helpers' Windows foreign-pinned bounce.**  `ggml_backend_cuda_kv_region_rows_to_host` gains the buffer/tensor/offset arguments so the tight case can route through the host getter's bounce, `rows_from_host` refuses the direct tight DMA for a foreign pinned pointer and falls back to the bouncing setter, and `ggml_cuda_rows_to_host`'s per-row fallback stages through the device's own pin chunk on Windows; the helper is defined in block `0012`.  Inert on Linux; `INVARIANTS.md` r523 and `patches/README.md` 261214.019 above.

**Knobs** `--kv-window [auto|N]`, `--kv-attendance-pool` (`--kv-region-pool`), `--spec-draft-kv-window`,
`LLAMA_KV_*` (the padding/canary/debug arms), `GGML_LF_FAST_TOPK*`, `GGML_SCHED_STAGE_FILL_*` where the fill runs.

**r406 (issue #400)** two drafter-state decisions that were made from the enabled TYPES instead of from what will
actually draft: (a) the draft `target_layers` pre-size kept a second type allow-list (DFLASH/DSPARK only), so
`--spec-type draft-dflash2`/`draft-lilicorr` attached but took the free-and-reallocate path — it now reads the layer ids
from the LOADED draft model (`llama_model_target_layer_ids()`), i.e. from the drafter arch's own loader, so no second
list exists (27B UD-Q4_K_M + DFlash2: `ROCm0 compute buffer size` 107.84 -> 118.85 MiB at the first attach before,
162.84 MiB at load and flat after, identical to the `draft-dflash` alias); (b) `need_n_rs_seq()` answered `n_max` for
an enabled TYPE, so a target whose drafter was never attached still ran its recurrent path in verify mode (sequential
chunked-GDN kernel + one snapshot per token) — it now answers 0 unless `has_aux()`, measured 31.9 -> 33.1 t/s against
the 33.2 specless arm for `--spec-type draft-dflash2` with no `-md`, with every arm that does attach unchanged
(acceptance and text identical).  `INVARIANTS.md` r406.  Credit @martino2k6.

**r440 (issue #440): an embedded MTP head's draft reserve is DERIVED, not the flat 3584 MiB constant.**  The derive
required an ACTIVE `--spec-draft-kv-window`, so every window-less embedded-head MTP run kept
`LLAMA_MOE_CACHE_AUX_RESERVE_MIB_DEFAULT` -- a constant documented as *the FIELD draft's footprint*, 2647 MiB of which
is a separate draft's WEIGHTS.  An embedded head runs the target's weights: they are already resident and already
inside the `free_b` the slab measures, so the constant charged them twice and took 2.5 GiB of the expert arena on
exactly the `-ncmoe` + MTP configuration issue #440 reports.  Measured (one RX 7900 XTX, gfx1100 / 24 GiB,
Qwen4-35B-A3B UD-Q4_K_M, MTP n2, `-ncmoe 14 -c 32768`): aux 3584 -> 1068 MiB, arena **3042.8 -> 5545.3 MiB**
(41.8 -> 76.2 % residency), decode **102.9 -> 113.0 t/s**, prefill **1231 -> 1383 t/s**, greedy text identical
(`1fd947851197`).  The window now only shrinks the KV term; a `-md` draft GGUF is untouched (it is estimated from its
own file), and a model with no `nextn_predict_layers` still declines to the flat constant inside the estimator.  The
`slab draft reserve derived from ...` line also names its SOURCE now (it printed `''` for an embedded head, because
there is no draft GGUF path).  `INVARIANTS.md` r440 item 1.

**Notes (cont., r421 — the stage: the overlapped read of the window's spill).**  A windowed cache used to read its
spilled prefix IN PLACE over PCIe on every step, unhidden — which is the whole of its cost.  The block now keeps a
**pinned host mirror** of the spill and copies one KV layer's leading prefix into a **per-device ring** one layer
ahead (`LLAMA_KV_STAGE_SLOTS` = 2, `_AHEAD` = 1), and the FA launcher hands the kernel the staged prefix, so its row
fetch is a device read.  The mirror is `thp`-shaped (anon `mmap` + `MADV_HUGEPAGE` + `mlock` + `hipHostRegister`)
because a `cuMemCreate(HOST)` mapping is the one host object here that cannot be prefetched concurrently
(30.3 GB/s under compute against 55.7 for this shape); the ring costs `2 x per-layer streamed bytes` of VRAM.
**It is selected iff the graph owes NO all-reduce** — the KV buffer is not a Meta buffer, i.e. a single GPU or a
`-sm layer` split.  A row (`-sm tensor`) split reads its spill in place on every card in parallel and already
overlaps the kernel, so the stage is a measured LOSS there (−15 % at W 8192, −24 % at W 32768, −9 % on a QSA shape),
invariant across ring depth, mirror pinning, the address alias and all five all-reduce arms — so the rule is on the
AR, not on the split-mode enum (four spellings exist, and a 1-device `-sm tensor` creates no Meta KV and keeps the
stage).  Where it applies: dense 27B at 63 k reads **15.3 -> 24.7 t/s** on an x16 card (+61 %, 88 % of resident),
**9.4 -> 12.5** at 2 devices and **7.8 -> 11.8** at 3 on the x8 box; text-neutral and exact (`LLAMA_KV_STAGE=0` is
KLD 0.000000 at one device and at three, and one text `b9fb42a81e6f` reads on every arm).  Two multi-device defects
found and fixed on the way: the fill/wait diagnostic **event sets were process-global** (HIP events are per device,
so every >=2-device staged run aborted on `invalid resource handle`) and the per-cache layer registry was keyed by
the cache alone (one key measured `staged 132/176` and 11.0 against 12.5 t/s at 2 devices, 8.9 against 11.8 at 3).
Also corrected: the window's cost message divided the WHOLE spill by the link rate, which overstates a cache with an
indexer — its attention reaches at most `indexer_top_k` entries per step — by an order of magnitude; it now reports
the attended subset it actually reads.  **Not shipped**, both measured and both rejected (maintainer, 2026-12-04):
the tensor-split per-child fan-out (exact, and a loss everywhere an AR is active) and a two-span prefill convert
that read the ring (−0.05 %/−0.1 %, a wash).  A windowed run also **implies `LLAMA_LOAD_ANON_MLOCK=1`** (block
`0014`; the loader arm is block `0000`): without it a non-mapped `--load-mode` destroys the win (9.4 against 14.3 t/s on the x8 box, the same 0.66
ratio the x16 box reads), because the loss was the loader's host staging and not the ring.  The implication is
Linux-only since r582, and the loader falls back to normal staging with one WARN if the arm is unavailable or its
anon allocation fails (issue #591).

**r422 (GitHub issue #426, [@GoldenLeafBird](https://github.com/GoldenLeafBird)): the mirror's `mlock` needs `#if defined(__linux__)` AROUND it, not on the `munmap`
below.**  The pin block sat inside `if (!hostalloc)` with the guard only on the register's failure path, so
`mlock`/`strerror`/`errno` compiled on Windows, where this file includes `<cerrno>`/`<cstring>`/`<sys/mman.h>`
only under `!defined(_WIN32)` — `use of undeclared identifier 'mlock'` stopped every Windows HIP build at r421.
The guard now wraps the whole `!hostalloc` block, `cudaHostRegister` included, because off Linux that branch does
not `mmap`: it allocates through `cudaMallocHost`, which is the same driver-pool buffer the `LLAMA_KV_STAGE_HOSTALLOC`
arm gets — pinned and device-mapped already, so there is nothing to lock and nothing to register.  That also
repairs a silent disable: `hipHostRegister` on an already-registered pool buffer is refused, and the grow path
declines the mirror on that refusal, so the stage could not be created on Windows at all.  `INVARIANTS.md` r422,
`DIAGNOSTIC.md` §17.0.

**Notes** all three streamed-KV features are **opt-in and default OFF** since r247 — they are fittability features
that cost decode where the KV fits, so a default run carries no placement decision.  The pool's residency claims
must be dropped when a park rewrites cells in place (that call is why block `0012`'s park reaches block 14 — the one
edge the closure register used to allow, now carried by R2(c)).

**Gate** `gate-kv-residency.sh` (window + pool arms, resident and forced-miss), `gate-kv-admit.sh`,
`gate-stage-keepup.sh`, `gate-prefill-logits.sh`, `gate-fast-topk-penalties.sh`.

**Credit** @briansp2020 (the attendance pool's stale-KV drop, the `-of` tag layer), @mjohanning99 (the S2 exact top-k
fast path now reproduces a penalty), @martino2k6 (issue #400: the `uses_dft()` omission and its `target_layers` twin,
plus the dead-`-md` decode repro that localised `need_n_rs_seq()`).

**r447 — this block no longer retires the MTP draft vocab.**  The D207 retirement deleted `common/common.h`'s
`mtp_vocab` field and the `llama-graph.cpp` `mtp_draft` initialiser here (the re-cut had spread the retirement over the
last block that touched each file); both stay, and the fit-path assignment
(`cparams_dft.mtp_draft_vocab = params.speculative.draft.mtp_vocab`, so `--fit` charges the subset) is this block's
`common/common.cpp` line.  A block that deletes a line another block adds is what the first cut of this re-cut read
like — do not reintroduce it.

**r527 (contributor PR #520, @zhq445078388):** the streamed KV's window and attendance pool accept asymmetric K/V cell geometry.  `kv_window_setup()` tracks uniform `cell_k` and `cell_v` separately (`cell_sum += ck + cv`), so `--kv-window` composes with a compiled mixed K=q8_0 / V=q4_0|q5_1 cache (the VMM region growth and KV stage ring already handled per-tensor `nb1`); the attendance-pool geometry check does the same.  `ggml_kv_pool()` / `ggml_cuda_kv_pool()` now assert per-operand mirror/pool type agreement plus the shared cell grid instead of requiring K and V to share a type (the fill/verify kernels already use each operand's own row stride).  `INVARIANTS.md` r527.

**r572 amendment (contributor PR #565, @zhq445078388).**  `common/fit.cpp`: `margin()` reserves the slab headroom floor on every non-refused discrete GPU when any host experts exist; self-overflowing MoE fits raise discrete margins to the slab headroom floor before sizing targets; Step 4 acceptance checks `fits_up_to(mem_cand, id)` over `jd <= id`.  OS-independent (Linux slab is default on).

### `0015` — F6 · the UMA GTT expert store

**r571 amendment (issue #571) -- unused size constants removed.**  `llama-expert-gtt.cpp` / `llama-expert-tier.cpp` have no unused `kiB`/`MiB`/`GiB` warnings.
*+919 / −0 · 5 files · absorbed r382 15 (13 %), 09 (5 %)*

| lines | file | what it is |
|---:|---|---|
| 737 | `src/llama-expert-gtt.cpp` | the store: one registered `mlock`ed region, the shape decision against the budget, the arena + LFRU residency, the prefill stream, the two-pool fit arithmetic (r436).  Carries `#include <stdexcept>` for the same reason as block 14's provider (issue #406) |
| 140 | `src/llama-expert-tier.cpp` | the placement call (`plan_gtt_expert_store`) the tier asks, and `host_experts_device_pool_separate` (r436) |
| 32 | `ggml/src/ggml-cuda/ggml-cuda.cu` | the backend's `mem_pool_separate` predicate (r436): does a weight placed here come out of a pool of its own? |
| 9 | `tools/llama-bench/llama-bench.cpp` | the bench's `-lme` plumbing |
| 1 | `ggml/src/ggml-cuda/fattn.cu` | a comment correction in the MMA `ncols2` group rule |

**Knobs** `-lme N|auto` (the host-expert budget, in BOTH tiers), `--host-experts pinned|pool` (deprecated
shorthands), `MOE_EXPERT_GTT*`, `MOE_HOST_LIMIT_FRAC`, `LLAMA_HOST_MASTER_PINNED`.

**Notes** on an APU the budget sizes this store; on a discrete GPU the same budget sizes the pinned per-expert host
pool `-ncmoe X` offloads into.  A budget that cannot cover the expert set takes the arena (slot storage + LFRU +
one `pread` on a miss), and a model whose weights do not fit RAM is refused at load with the fix rather than left to
swap.  The store/arena is **inert on a discrete GPU by measurement**, so `gate-uma-experts.sh` cannot pass on one —
run `gate-host-pool.sh` there instead.

**r434 — the fit arithmetic counts the RESIDENT weights, and the kill switch removes the store's brakes (issue
#435, @wouldntyouknow).**  `weights_total` came from `weights_map`, i.e. the FILE, so a Qwen4 split whose shard 2 is
10.7 GiB of `per_layer_token_embd.weight` read as 31558.1 MiB against a 23961.6 MiB ceiling on a 30 GiB APU and
both refusals fired; it is now 20005.1 MiB resident + 10986.6 MiB read on demand, and an in-file MTP head the load
did not ask for is not charged either.  The excluded bytes are printed on the decline/refusal lines, so the
arithmetic is checkable from a log.  `MOE_EXPERT_GTT=0` is read at the top of the plan (it was read only at the
store's open, after the lock policy could throw), which removes the sizing, the lock policy and the arena while
keeping the over-commit refusal for a model that genuinely does not fit — that refusal now names the switch
(`INVARIANTS.md` r434, `DIAGNOSTIC.md` §20).

**r436 — the fit arithmetic charges each POOL for what it holds (issue #439, @dolmario).**  A device allocation
is not always system RAM.  On a Linux APU it is (GTT pages, which `MemAvailable` describes), but on an integrated
GPU under Windows/WDDM the frame buffer is a DEDICATED segment carved out at boot: the OS's available-RAM figure
excludes it and the CPU cannot allocate from it, so a 32 GiB carve-out box reports ~10 GiB of `MemAvailable` while
the adapter has ~44 GiB, and a 33 983.7 MiB model the adapter could hold was refused as unfittable (reported, with
`-lme auto` answering `the GTT store is a POSIX/mmap shape` and `MOE_EXPERT_GTT=0` still refusing).  The plan now
asks the device (`ggml_backend_dev_mem_pool_separate`, block `0000`/`0001`) and charges the weights the load places
there to the device pool's free memory, the host-placed weights plus whatever does not fit the pool to 90 % of
`MemAvailable` — so the over-commit guard survives (a 1 GiB ceiling still refuses) and a Linux box reads the same
numbers as before, digit for digit.  A separate pool also DECLINES the store itself: the resident tier buys nothing
there and the arena needs one registered host region that host and device both address, which WDDM does not have.
`INVARIANTS.md` r436, `DIAGNOSTIC.md` §20 (`MOE_EXPERT_GTT_DEV_POOL` is the forced-answer A/B arm), and the gate's
`devpool` / `devpoolsame` / `devpoolspill` / `devpoolkill` arms (a faked `MemAvailable` in a mount namespace, so the
WDDM shape is reproducible anywhere).  The reporter's DEFAULT arm is still refused and that is correct: its ~11 GiB
PLE/Engram table is host-resident by design against a 9.66 GiB ceiling (r434's own conclusion); the message now
names `--lazy-mode on` and `-ot per_layer_token_embd.weight=ROCm0`, and the `-lzm on` arm loads at 22 997.1 MiB
resident with ~22 GiB of it in the device pool.

**Gate** `gate-uma-experts.sh` (`inplace`, `pfcp`, since r434 the `lazyon`/`lazyoff` resident-arithmetic pair, and
since r436 the `devpool*` pair on a faked ceiling), `gate-host-pool.sh` (discrete),
`gate-prefill-server-slots.sh`, `gate-prefill-logits.sh`.

**Credit** @tazmaniax (the gfx1100 `-lme`/GTT diagnosis, issue #347), @wouldntyouknow (the resident-vs-file fit
arithmetic and the kill switch's ordering, issue #435), @dolmario (the Windows/WDDM pool accounting, issue #439).

### `0016` — F6 · the server

**r656 NemoChonk prefill promotion.**  Carries the prefill GDN front-fold matcher (`GGML_CUDA_FUSE_GDN_FRONT_PREFILL=0`), the q|k|v direct-store concat matcher (`GGML_CUDA_GDN_QKV_DIRECT=0`), the `ffn_act_f32` RNE BF16 producer copy into `bf16_src1_cache` (`GGML_CUDA_FFN_ACT_BF16_PRODUCER=0`), and the STEP 5/STEP 6 census lines in the fusion pass.  Exact rows `r656-nemochonk-gdn-front-prefill` / `-gdn-qkv-direct` / `-ffn-act-bf16`; details and evidence: 261226.024 amendment above.

**r573 amendment (contributor PR #566, @zhq445078388).** `stage_chunk` carries `tail_zero` (`alloc_bytes - copy_bytes`) so the Meta transport zeroes a quantized slice's row-padding tail on the copy stream.

**r571 amendment (issue #571) -- warning cleanup.**  `ggml-cuda.cu` escapes the literal `%%` in its all-reduce INFO line; Meta/RPC device initializers name `mem_pool_separate`; `fattn-tile.cu` uses `ggml_flash_attn_ext_bias_is_indexed`.
*+16717 / −4798 · 55 files · absorbed r382 16 (91 %), 00 (2 %)*

**261219.011 amendment (r570, issue #563) -- RDNA2 and non-bidirectional-P2P cross-device copies stage through host memory.**  `ggml_cuda_peer_copy_must_stage()` returns true when either physical endpoint is RDNA2 or the runtime answers `cudaDeviceCanAccessPeer` false in either direction; `ggml_cuda_slab_peer_copy_ok()` calls it before the slab grant check, so all four peer-copy sites take the existing pinned-host `ggml_cuda_peer_copy_staged()` path on those shapes, with one `-lv 4` census line per physical pair.  RDNA4's validated path is inert (see the 261219.011 amendment above).

**r557 amendment (GitHub issue #557, @noctrex) -- Windows+HIP declaration order and external linkage.**  Removes `ggml-cuda.cu`'s `static` forward declaration of `ggml_cuda_win32_flush_active_comm` and drops `static` from its definition, completing the external declaration `mm.cuh` carries in block `0000`.  Fixes the Windows+HIP compile stop at `ggml-cuda.cu:256` and the cross-TU call from `mm.cu`; guard-only, Linux token stream byte-identical (`INVARIANTS.md` r554).

**r545 amendment (issue #547) -- `-b == -ub` prompt progress fallback.**  When `model_recurrent`'s whole-ubatch prompt budget `(room / n_ubatch) * n_ubatch` is 0 because another slot's decode/verify rows leave less than one ubatch of room, the server falls back to `min(n_prompt_budget, room)` so a continuing prompt still progresses; the whole-ubatch alignment stays unchanged whenever one ubatch or more fits.  Gate 72 is `scripts/gate-prefill-progress.sh` (`INVARIANTS.md` r545).

**r544 amendment (contributor PR #512, @ioctlLR) -- server text reuse (`LLAMA_SERVER_TEXT_REUSE`, `DIAGNOSTIC.md` §63).**  `align_task_tokens()` splices an idle slot's cached tokens over a re-sent prompt's same bytes before slot selection, for COMPLETION/INFILL requests with `cache_prompt` on a lora-compatible, similarity-selectable slot; special tokens match by id/offset, media tails skip the splice, client tokens are validated first, and `n_cmpl` children plus `message_spans` carry the splice.  Default on, `=0` restores token-prefix matching; gate 71 is `scripts/gate-server-text-reuse.sh`.

**r541 amendment (contributor PR #543, @zhq445078388) -- Win32 WDDM non-P2P staged peer copies and staged-copy hardening.**  `ggml_cuda_win32_peer_copy_needs_staging()` (`GGML_CUDA_WIN32_STAGED_PEER=0` A/B, false on Linux/CUDA/MUSA) routes non-bidirectional-P2P Windows HIP copies through `ggml_cuda_peer_copy_staged()`; the helper gains a 32 MiB bounce cap/chunking, a 16-slot event ring with chain-tail drain, `ggml_cuda_lock` capture barrier, `cudaHostAlloc(..., cudaHostAllocPortable)` on HIP, and the staged async path skips the redundant cross-device `copy_event`.  All 31 hunks fold here (the PR body says block 0001; the current lines are 0016's); the Linux record is neutrality plus the 3-GPU slab arm exercising staged copies (`INVARIANTS.md` r541).

**261214.003 amendment (contributor PR #500, @zhq445078388) -- the shared async copy paths select their own device.**  `ggml_backend_cuda_set_tensor_async()` sets `cuda_ctx->device` before its upload-ring and fallback copies, `ggml_backend_cuda_get_tensor_async()` before its D2H `cudaMemcpyAsync` (matching the 2-D twin; `ggml_backend_tensor_get_2d_async` delegates `n_copies <= 1` here), and `ggml_backend_cuda_cpy_tensor_async_impl()` on its same-physical and same-backend D2D branches.  On Windows WDDM/HIP issuing an async copy from an owner-only VMM slab while another device is current access-violates (`0xC0000005`); Linux gates are neutrality (`INVARIANTS.md` r515).

**r518 amendment (contributor PR #505, @zhq445078388) -- `ggml_cuda_slab_peer_copy_ok()` also answers for live
VMM regions.**  `ggml_cuda_vmm_region_peer_copy_ok()` tracks live `ggml_cuda_vmm_region` instances (the
`--kv-window` / `LLAMA_KV_REGION` reservations) and the intersection of each region's per-mapping `cuMemSetAccess`
physical grants (owner-only on Windows WDDM/HIP; best-effort peer intersection on Linux), and answers false when
either copy endpoint overlaps a region whose grants do not cover both physical endpoints.  The slab query calls it
after releasing the slab mutex, so all four `cudaMemcpyPeerAsync` sites are covered with no `ggml-cuda.cu` edit; the
no-region fast path is one atomic count load.  The VMM selftest exercises the live same-device allow and a
platform-independent ungranted-ordinal (`31`) staging refusal, plus that a freed region unregisters cleanly.  The
fold fixes a count-publication race in creation (the count is published before the vector entry) and adds that
non-vacuous selftest arm (the submission's negative checks were Windows-only); the census is `DIAGNOSTIC.md` §1.3.
Their Windows arms are Windows 11, 2x R9700, 3-arch compile, `--kv-window` `-sm layer`/`-sm tensor` KLD; the Linux
record is neutrality (`INVARIANTS.md` r518).

**r511 amendment (contributor PR #498, @zhq445078388) -- `ggml_cuda_slab_peer_copy_ok()` asks about BOTH copy
endpoints, in PHYSICAL ordinals.**  The query that gates a raw `hipMemcpyPeerAsync` around a VMM slab tested only the
DESTINATION range and built its `pending` set from the LOGICAL device index, while `s.peer_mask` carries physical
ordinals -- so an asymmetric configuration (one card holds an owner-only slab, its peer fell back to plain
`cudaMalloc`, which is what a WDDM commit cap produces) approved a copy into or out of a range its grants do not
cover, and the copy engine faulted the GPU.  It now answers for both ranges and requires both physical endpoints,
keeping the process-wide intersection invariant (three ~27 GiB slabs: masks `{0,1,2}` / `{0,1}` / `{2}`, 3 of the 6
ordered grants refused).  The same change closes three call-site defects: `cpy_tensor_n` was the one scheduler-copy
site with no guard; the foreign-library path called `ggml_cuda_peer_copy_staged()` with its `(src, dst)` arguments
swapped AND a foreign physical ordinal as a logical device (`ggml_cuda_set_device()` asserts on that), so it now
declines to base's host bounce; and the staged same-library copy drained `cudaStreamPerThread` without restoring the
destination device that `ggml_cuda_peer_copy_staged()` leaves on the SOURCE.  `-lv 4` names each staged
`(src, dst)` pair -- the only oracle this decision can have, since a wrong "no" is only slower (`DIAGNOSTIC.md`
§1.3).  The slab.cu body and the `ggml-cuda-vmm.h` prototype land HERE rather than with their first caller in `0001`
because the prototype and all four call sites are one contract: split across rungs, every rung in between would carry
a prototype its callers do not match.  Their arms are Windows 2x R9700; the Linux record is the neutrality one
(`INVARIANTS.md` r511).

**261212.015 amendment (`TODO` #382 retired) -- the tool-text protection tokenizes the prompt's INPUT PARTS instead of
marking strings.**  The chat renderer already marks every span that came from the request (`common_chat_prompt_part`'s
`is_input`, propagated from `jinja::MARK_INPUT`), and nothing consumed it: `oaicompat_chat_params_parse()` flattened the
prompt with `prompt().str()` and the server tokenized that one string with `parse_special`, so a special-token string in
a tool result, a tool call's arguments or an assistant reply became the real token.  r357 defended that with two
noncharacter marks (U+FDD0/U+FDD1) inserted before the template plus a hand-rolled piecewise re-tokenization, a mark
intactness heuristic, a space fallback and a client-mark strip; all of that is **deleted**.  The prompt's input parts
now give `common_tokenize(..., text_only)` their byte spans (block `0012`'s tokenizer), which matches no special token
there, and the resulting token array is the prompt.  What that buys, measured: user and system text is covered too (the
r357 limitation `TODO` #383 named: a forged turn in a `user` message keeps the template's own 10 special tokens
instead of 15), a non-byte-level-BPE vocab is covered instead of broken (a `gemma4` `<mask>` keeps the text
byte-identical; r357 had to insert a space), the second template render and the `/apply-template` cost it carried are
gone, and a client's own U+FDD0/U+FDD1 is no longer stripped from anything (no mark space exists to defend), so the
default arm and the kill switch both send the request unchanged.  The space fallback survives for the two paths the
spans cannot reach -- a request that carries media (the prompt stays a string for mtmd) and the legacy `--jinja`-off
route (it renders its own prompt and marks nothing) -- and is still keyed on the request's media, never on the server
having an mmproj.  **The same amendment fixes an r357 defect the gate could not see:** on a server with an mmproj,
`handle_completions_impl()` took the mtmd branch first and re-tokenized the session's prompt string, ignoring the token
array -- so a TEXT-ONLY request on a vision server ran the unprotected prompt (measured on the r498 tree: 390 prompt
tokens against the census's 383 and stock's 360, i.e. the forged tokens *plus* the mark characters), while the census
and `/apply-template` both reported the protected prompt because both are computed inside the parse function.  The
branch now defers to the token array, and gate 43 arm 4 grades it (`usage.prompt_tokens` must equal the census's
`prompt_tokens`).  One behaviour change to state: an assistant's control-token string echoed back by a client is now
kept as text under `--special` too (the characters are identical, the token ids are not, so a prompt cache stops
matching that tail) -- the uniform rule the redesign asks for.  `INVARIANTS.md` r499, `DIAGNOSTIC.md` /
`ENVIRONMENT.md` §26, gate 43.  Credit is unchanged: the protected-string enumeration, the space fallback and the
census are @overdoingism's (PR #360).

**r492 note (`TODO` #379): the qwen4exp CONT/gate arm's reader count.**  This block is where
`ggml_cuda_cont_gate_q8_1_try_fuse` gains its "the CONT's output has exactly one reader" check, so the call there
(`ggml_cuda_use_count(cgraph, c, <the loop's index>)`, and the same index into its
`ggml_cuda_find_mul_q8_1_matmul()` call) is this block's line, not `0011`'s — the index itself is `0011`'s, and a
later block reading an earlier one's symbol is the legal direction.  `DIAGNOSTIC.md` §57.

**r486 amendment (`TODO` #394) -- `/embedding` sizes its response row by what the context FILLED.**  The server took
the row width from `llama_model_n_embd_out()`, i.e. the model's DECLARED output width, which is the wide nextn width
on `qwen4exp`/`deepseek4` while the graph's embedding tensor is `n_embd` wide (Qwen4-35B-A3B: 8 192 vs 2 048) -- so the
response carried three-quarters of a row of other tokens' data and, past the last row, read beyond the packed buffer.
It now asks the context (`llama_get_embeddings_n_embd()`, block `0012`) and falls back to the model width only before
any extraction.  A same-width model is unchanged; `scripts/gate-embeddings.sh` grades both pooling families.

**r484 amendment (contributor PR #479, @zhq445078388): the `_WIN32` blocking-site `comm_flush`.**  Follow-up to r479's AR-boundary heuristic, which establishes "every rank submitted" only at shape boundaries: 26 host-blocking sites now flush the active internal-AR comm domain(s) before the host can block (`alloc` / VMM growth, cold `cublas_handle`, the synchronous copies and waits, the staged peer copy, the mixed-rank bracket, the KV mirror, `GGML_CUDA_OP_TIMING`).  Kill switch `GGML_CUDA_WIN32_SITE_FLUSH=0`; `GGML_CUDA_AR_WIN32_FLUSH` **stays default on** as the backstop (the retirement was considered and rejected -- 13 of the ~39 blocking sites are still unhooked, the loader/server `*_n` paths and `graphInstantiate` among them).  The flush is a **no-op inside a graph capture** (the review's fix: `hipStreamQuery` on a capturing stream returns `hipErrorStreamCaptureUnsupported` and invalidates the capture, and `comm_flush` funnels that into `CUDA_CHECK`; `ggml_cuda_device_malloc` is reached from `pool_leg::alloc`'s `capturing` branch, so the guard is load-bearing).  It compiles into nothing but a Windows HIP build, so its neutrality here is the preprocessor's (r479's instrument): host and device token streams byte-identical, 615 886 / 615 980 tokens).  The contributor's WDDM arms are theirs (2x R9700, Windows 11 / ROCm 10.0); see `INVARIANTS.md` r484 for what reproduces and what is owed.

**r522 amendment (contributor PR #504, @zhq445078388): the remaining `_WIN32` blocking-site hooks.**  The follow-up to the r484 review's list: 19 hook sites across 14 functions in `ggml-cuda.cu` (`+63/-0`, 18 hunks, all inside `#if defined(_WIN32) && defined(GGML_USE_HIP)`) -- `buffer_init_tensor`'s padded memset, `async_input_arm_locked`'s ring allocation, `buffer_cpy_tensor`/`buffer_cpy_tensor_n`'s synchronizations, the KV stage `seg_grow`/`mirror_fill`/`ring_resize`/`mirror_refresh`, `kv_region_init_tensor`, `kv_region_dev_stage`, the three `rows_from_host` paths, `ggml_cuda_host_malloc`, `set_tensor_2d_async`'s splice-ring growth/event wait, and the pre-capture entry before `lock_counter++` (the capture guard is still false there, so it covers `kv_stage_capture_begin` and `graphInstantiate`).  The site list is the r484 list's set, not a proof of exhaustiveness (staged `rows_from_host`'s `ggml_cuda_pin_chunk` can allocate before a flush, and teardown/diagnostic helpers are unhooked), so `GGML_CUDA_AR_WIN32_FLUSH` remains default on as the additive backstop.  Neutrality here is the preprocessor's (host/device token streams byte-identical with file/line pinned) plus the Windows-target parse (no new diagnostic); the contributor's Windows arms (`19269 -> 19622` census, clean greedy `060f9186146dd16d` == r512) remain theirs; see `INVARIANTS.md` r522 and the `r522` note above.

> **r438 (2026-12-05, `TODO` #425): this block's tree carries `src/llama-graph.cpp`'s
> `llm_graph_context::build_conv_state_store` writer, restored.**  The r383/r437 re-cut gave this block a hunk that
> deleted the `[TAG_RECURRENT_ROLLBACK_SPLITS]` body block `0012` restores, so every rung from here to the tip had
> the r417 stub -- and the six snapshot-rollback architectures (`nemotron_h`, `lfm2`, `lfm2moe`, `lfm3`,
> `inkling2-moe`) then rolled back to a stale conv history (`test-llama-context` 148/154 against the base's 154/154).
> The writer is the BASE version (per-layer `arange`/`scale_bias`/`cast`/`SET_ROWS`), not block `0012`'s
> `share_slot_rev` variant, whose members a `0016`-rung tree does not have; the replay whitelist never reaches the
> function, so no delivery measurement moves.  `INVARIANTS.md` r438, `WORKLOG.md` 261205.009.

| lines | file | what it is |
|---:|---|---|
| 1028 | `tools/server/server-context.cpp` | the slot loop: the prompt admission pass, the KV full stop, the fair share/duty cycle, the idle-slot parking, the deferred-task wake |
| 352 | `tools/server/server-common.cpp` | the server's shared helpers (the KV accounting, the reply reserve) |
| 128 | `ggml/src/ggml-cuda/moe-expert-cache.cu` | the server's expert-cache seams (the admission's budget read) |
| 202+62 | `tools/server/server-slot-sched.cpp`, `.h` | the slot scheduler: `admit`/`select`, the KV admission replies, and `server_prompt_cache`'s buffer pool with the accounting `--cache-ram` is enforced on (r488) |
| 48 | `tools/server/tests/unit/test_kv_keep_only_active.py` | the keep-only-active unit test |

… plus 85 smaller edits (the server's other TUs, the CLI/README, the unit tests).

**Knobs** `LLAMA_SERVER_*` (the admission, the reply reserve, the KV full stop, the parking, the duty cycle),
`--interactive-batch-size`/`-ib`, `--cache-idle-slots`, `--parallel`.

**Notes** two co-batched requests are not reproducible across server runs, so the KV-full-stop arms carry **no text
oracle on purpose** — do not "fix" that by adding a cross-run comparison (`INVARIANTS.md` r377).  A parked slot's
cache and its indexer cache move together.

**r467 (issue #453, `archive/work/mixed-split-boundary/`): the mixed-architecture comm domain grows up — five changes, and
one of them is an ABI.**  This block owns the comm layer, the collective module's ABI and the mixed transports, so
everything whose premise is *another library's* buffer or another library's rank lands here (`patches/README.md` ->
*261210.001 amendment* for the mapping argument and the measurements).

* **`ggml_backend_comm_rank_stream`** (an optional proc address): a collective that serves a rank another library
owns is launched on **that rank's own compute stream**, read per call and refused while that backend is capturing,
instead of being ordered by an event pair on every call.  `v`-census: `0 ordered by the event pair`.
* **The cross-library copy** (`ggml_backend_cuda_buffer_cpy_tensor`): a tensor whose buffer belongs to another
per-arch library is resolved to a runtime ordinal **by PCI bus id through the public device props** (`r453`'s rule —
no foreign device table is indexed) and copied peer-to-peer; a source that does not resolve keeps base's host bounce.
* **The `ce` 2-rank single-exchange form** moved out of `ggml-cuda.cu` into `allreduce-hip.cu` behind
`ggml_cuda_ar_ce_single_raw` — the file the module compiles — so the delivery's fast arm and the module are ONE
implementation with two callers.  The selection rule (`ggml_cuda_ar_ce_single_applies`, `GGML_CUDA_AR_CE_SINGLE`) is
shared, so `=0` means the same thing to both: *this form does not apply, serve the call your own way*.
* **The `q8ce` wire takes the same 2-rank form (r504, contributor PR #493, `patches/README.md` 261212.023).**
`ggml_backend_cuda_comm_allreduce_ce`'s 8-bit branch now asks `ggml_cuda_ar_ce_single_applies()` before the
n-rank phases: at `n == 2` each rank quantizes its whole contribution once, ships it in ONE peer transfer, and
both ranks form `fp32(own + peer)` and inverse-Hadamard it straight into the output.  `AR_CE_SINGLE=0`
restores the two-phase wire and 3+ ranks never reach it.  A new `-lv 4` line names the form -- the only
non-vacuity evidence a value-ish-neutral form swap can have -- and `scripts/gate-q8ce-single.sh` grades it.
* **The module declines a rank it carries no code object for**: `ggml_multi_ar_arches` is an **optional** symbol
answering the module's BUILD, compared with every rank's `gcnArchName` before anything is served, so a wrong-arch
module is a WARN plus `mixedce` instead of `invalid kernel file` + `ggml_abort()`.  A module that does not answer
keeps the previous behaviour (a decline on missing information would take the transport away from a pair that works).
* **ABI 2: the two sequence-parallel SLICE forms.**  `ggml_cuda_ar_ce_reduce_scatter_raw` /
`ggml_cuda_ar_ce_all_gather_raw` joined the all-reduce in `allreduce-hip.cu`; the delivery's comm entries became
thin wrappers (same scratch, same budget, same decline rules) and the module exports
`ggml_multi_ar_reduce_scatter` / `ggml_multi_ar_all_gather` over its own scratch and streams, routed with the
**same** per-rank stream/event brackets the all-reduce uses (`ggml_cuda_mar_launch`, so three collectives share one
ordering argument).  The all-gather's receive area is a region of its own with its own event pair, because the
three forms interleave in any order in one graph; the module grows it to `min(want, 24 MiB)` per rank and streams
anything larger through it in rounds.  A consumer who mixes a new module with an older backend library (or the
reverse) gets `mixedce` and the fallback census, never a crash — an image carries both from one build.

The census is the gate: `reduce-scatter 78 by the comm backend (copy engine), 0 as all-reduce + slice, 0 as fallback
all-reduce + slice; token all_gather 80 by the comm backend (copy engine), 0 as generic copies`, and the teardown
counts the slice calls (`558 collective(s) served by the collective module (158 of them the sequence-parallel
reduce-scatter/all-gather)`).  `GGML_CUDA_AR_MODULE=0` reads `0 ... 78 as all-reduce + slice` and `0 ... 80 as generic
copies`, which is the non-vacuity arm.  `DIAGNOSTIC.md` §46.

**r424 (GitHub issue #430, `@vineetskumar`): the Meta backend's view slot is a context IDENTITY, bound at every
build/reserve/resolve path.**  This block owns the `ggml_backend_meta_set_view_slot` call in `sched_alt_select()`, and it derived the slot
from a ROLE (`alt ? 1 : 0`), posted *after* the `alt == sched_alt_in_use` early return and from no other place.  The
Meta backend keeps a rotating pair of view containers per (buffer, view slot) — the buffer is the MODEL's, shared by
every context — so a target and its in-model MTP draft both posted slot 0 and shared one pair, and a graph-local view
of a model-buffer tensor (a merged-layout GGUF's `hc_*_down_inject` slice in `build_hc_mix`) resolved a recycled
address to the other context's per-device tensors.  The fix is the withdrawn block 17's STEP 4 + STEP 7e
(`INVARIANTS.md` r355-wip / r806, ported): a `thread_local` slot, 8 slots (four context pairs) from a process-wide
allocator released in `~llama_context`, and the slot bound in `sched_reserve()`, in `sched_alt_select()` *before* its
early return, and at the top of `graph_compute()`.  `LLAMA_META_VIEW_SLOT_ROLE=1` posts the pre-fix role slot (a
bug-reproduction arm only).  Measured on Qwen4-35B-A3B Q8_0 (a merged-layout file) with `draft-mtp`, 2 devices
`-sm tensor`, `-n 256`: default `plain` == default `draft-mtp` byte for byte (`605 chars sha=90e87cad6783`), the
`LLAMA_FUSED_HC_MIX=0` pair likewise (`499 chars sha=101eef03d01e`), and the pre-fix role slot reads `513 chars
sha=7b43be841b7c`.  The fused arm and the chain are a documented NUMERIC arm pair, so their texts differ from each
other on a correct build -- the gate says so instead of asserting they match (`gate-hc-fusions.sh` on the same file,
`-n 64`: chain 311 `4de875d5fea8` vs fused 337 `775c76112e0f`).  `-sm layer` is untouched, and the Flash-Next GSQ-RCO
IQ3_S + external shared MTP head shape keeps plain == `draft-mtp` (`176 chars sha=a9f95990b8ee`).

**Gate** `gate-prefill-fairness.sh` (+ `--self-test`), `gate-prefill-duty.sh`, `gate-kv-admit.sh` (incl. the
`full`/`fullfit`/`fullstream` arms), `gate-park-idle-slots.sh`, `gate-prefill-server-slots.sh`,
`gate-meta-slot.sh` (the Meta view-slot identity, r424 / issue #430).

**Credit** @briansp2020 (KV admission, the KV full stop, the max-min share, the idle-slot save/clear ordering),
@overdoingism (the tool-text protection).

**r441 (PR #437, register @briansp2020): two alloc-dep registrations for the folds above.**  `graph_optimize`'s fusion alloc-dep loop (this block) gains the shared-expert gate's `add_alloc_deps(i, k)` (its `y` / `x` / `r` are read by the combine that replaces its ADD) and the merged `ssm_beta_alpha`'s `add_alloc_deps(i, i + 7)` (the launch reads `y` while it writes the MUL and the SIGMOID outputs).  Both call matchers a LOWER block defines (`ggml_cuda_hc_shexp_fold_pattern`, `ggml_cuda_gate_beta_merged_pattern`), so the closure property holds; the hunks land here because this block owns the loop.  `INVARIANTS.md` r441.

**r447 — this block carries NO MTP-draft-vocab deletions.**  It is the server-admission layer; the D207 retirement
used to delete the whole subset mechanism from `include/llama.h`, `src/llama-context.{h,cpp}`, `src/llama-cparams.h`,
`src/llama-model.cpp`, `common/common.cpp` and `src/models/qwen4exp.cpp` here, which made the series read
add-then-delete (and left rungs `0012`-`0015` without the type they referenced).  `DECISIONS.md` D207 is AMENDED —
both forms ship — so the deletions are gone and this block is server-admission only.

**r462 (issue #459, PR #458): the mixed-architecture comm path compiles without RCCL.**  `ggml-cuda.cu`'s
`ggml_cuda_comm_rank_set_device()` — the helper this block's mixed-rank work uses to make a rank's GPU current — was
defined INSIDE `#ifdef GGML_USE_NCCL`, but `ggml_backend_cuda_comm_bracket_out()` and
`ggml_backend_cuda_comm_nccl_probe()` call it from unguarded code, and the probe also used `nccl*`, `ncclGroupStart`
and `ret->comms` with no guard of its own.  `GGML_HIP_RCCL=OFF` is the CMake option's DEFAULT and RCCL does not exist
on Windows, so a HIP build with the delivery applied failed in that TU with 14 errors from r454 to r461 (reported by
`@noctrex` on Windows, issue #459, and confirmed on Linux by `@sbmthakur`, who also showed the probe is never reached
on an iGPU pair so the guard has no behaviour to change).  The helper moves ABOVE the `#ifdef` (it calls only
`cudaSetDevice`), and the probe's body is wrapped
with an `#else` returning false, so both call sites stay as they are; a `GGML_USE_NCCL` build preprocesses to the same
token stream, and the gate is the build itself in both configurations (`INVARIANTS.md` r462).

**r463 (`TODO` #456 retired, issue #453): the cross-architecture collective module, and r454's mixed RCCL branch
DELETED.**  A `-sm tensor` split that spans per-arch backend libraries is now served by `libggml-multi-ar.so`: one
module that carries ONLY the collective's kernels for every architecture, 168 KiB for one arch and 700 KiB for
eleven, opened privately by the comm layer from beside the hosting backend library and only when such a split is
created.  This block's six files are `allreduce-hip.cu` (one core with two callers), the new
`allreduce-module.h` (the versioned ABI the comm layer compiles against, so the backend library has no link
dependency on the module), the new `ggml-hip/multi-ar.cu` (the module's own host helpers, its device-explicit
staging allocator and the ABI), the new `ggml-cuda/multi-ar-dynlib.{h,cu}` (the platform loader shim: POSIX and
Windows halves, so `<windows.h>` never enters `ggml-cuda.cu`), `ggml-hip/CMakeLists.txt` (the `ggml-multi-ar`
target, built by `GGML_BACKEND_DL=ON`, with its link contract stated per platform) and `ggml-cuda.cu` (the open,
the version check, the latch, the census, the `GGML_CUDA_AR_MODULE=force` diagnostic arm, and the rank table
split into ownership and stream).

The block also **deletes** r454's mixed RCCL branch: its mixed init, its one-element bootstrap probe, the
"an integrated device is not a collective rank" refusal, the FP32 RCCL wire and `GGML_CUDA_AR_MIXED_ALL_SIZES`
(decision row in `patches/FILE-SET-RETIREMENTS.tsv`).  Upstream does not validate a mixed communicator
(rccl#2138/#2189) and the failure is uncatchable (RCCL logs FATAL, a co-rank can spin, and the process dies or
hangs at model load), so no mixed path reaches RCCL any more; RCCL keeps its remaining role, the host-resident-MoE
ring on a homogeneous set.  Measured: 2 x R9700 9B Q8_0 module-forced **89.64** tg64 against the fused chain's
**89.96** (**-0.4 %**), prefill +0.3 %, same text; the mixed R9700+iGPU pair **7.99** against `mixedce`'s **7.80**,
and the 3-device mixed set **11.14** against **10.16** (both iGPU-bound, so a correctness and fallback result, not
the size of the win).  Which transport ran is in the census at `-lv 4`
(`transport=multi-ar (libggml-multi-ar.so, ABI 1)` / `transport=mixedce (…absent or refused)`).
`INVARIANTS.md` r463, `DIAGNOSTIC.md` section 46, `CONTAINERS.md`, `BUILDING.md`, `archive/work/mixed-ce-allreduce/`.

**r525 (contributor PR #514, @zhq445078388): the raw dispatcher skips `bf16_tmp` pre-conversion when the host-staged large kernel serves the call.**  The kernel converts inline from the F32 tensor; `INVARIANTS.md` r525.

**r527 (contributor PR #520, @zhq445078388):** `ggml_cuda_flash_attn_ext_get_alloc_size()` no longer reserves the whole-cache F16 staging scratch for a compiled mixed K/V pair the TILE (non-indexed) or MMA instance reads natively, matching the launcher's own `need_f16_K/V`.  `INVARIANTS.md` r527.

### `0017` — F6/F7 · the CLI/args surface and the catalogues
*+791 / −7 · 16 files · absorbed r382 12 (6 %), 03 (8 %)*

**r507 amendment (issue #494) -- the two upstream MoE-cache options stop reaching `llama_moe_cache`: one translates,
one is ignored, and both say so at parse time.**  `--moe-cache-mib` no longer sets `params.moe_cache_size` (whose
`> 0` was the only construction gate upstream's engine had, so it is now dormant from every delivery run); it sets
`MOE_EXPERT_CACHE_MIB_TOTAL` -- the total that block `0012` divides -- and `0` disables the cache.  `LLAMA_ARG_MOE_CACHE_MIB`
is the option's own env spelling and goes through the same handler, so both spellings behave identically.
`--moe-cache-cpu-share` forces the value to `0` (nothing downstream may see it) and warns above `0`, naming
`GGML_OP_OFFLOAD_MIN_BATCH` and printing its current value, which is the delivery's real CPU/GPU cut for routed work.
**Both notices are `fprintf(stderr)`, not `LOG_WRN`, and that is the point:** `common_params_parse_ex()` installs
`params.verbosity` as the common log threshold at the START of parsing and `llama-cli`'s default is ERROR, so a WARN
logged from a handler is FILTERED unless `-lv` came earlier on the command line (measured on r506: `-c 64 -c 64` prints
no DEPRECATED line, `-lv 2 -c 64 -c 64` does).  A notice that reinterprets the operator's command line must be visible
without `-lv`, and the parse loop already uses that channel for its "environment variable is set, but will be
overwritten" warning.  Help text for both options is rewritten; the generated docs are regenerated in block `0018`
(see the 261213.011 amendment).  `ENVIRONMENT.md` §1.2, gate `scripts/gate-moe-cache-cli.sh` section A.
| lines | file | what it is |
|---:|---|---|
| 374 | `common/arg.cpp` | every delivery option: one `add_opt()` line plus one handler call into a delivery TU (the `-of`/`--optional-features` tag table included) |
| 114 | `tools/llama-bench/llama-bench.cpp` | the bench's surface for the delivery's knobs |
| 19+12 | `tools/cli/README.md`, `tools/completion/README.md` | **generated** from `common/arg.cpp` (`llama-gen-docs`) |
| 8+2+1 | `docs/speculative.md`, `docs/multi-gpu.md`, `docs/build.md` | upstream docs that mention a delivery option (`docs/build.md`'s `GGML_CUDA_FA_QUANTS` row carries the r433 pair default: `0000` owns the CMake line, this block re-adds the row) |
| 127 | `common/preset.cpp`, `common/preset.h` | the router preset reader: the repeated-key admission, the `env` merge and the round trip |
| 100+1 | `tests/test-preset.cpp`, `tests/CMakeLists.txt` | the preset reader's own test (repeated keys, the per-variable cascade, the round trip, the refusals) |
| 38+3+1 | `tools/server/server-models.cpp`, `.h`, `server-models-sched.cpp` | `apply_env`: the preset's entries applied to the child's environment (the measure child included) |
| 17 | `tools/server/README.md` | the `env` preset option, its syntax and the security rule |

**Knobs** the whole user-facing surface: `--kv-window`, `--kv-attendance-pool`, `--spec-draft-*`, `--host-experts`,
`-lme`, `--cache-idle-slots`, `-of/--optional-features`, `--lazy-mode`, `--load-mode`, … and the **preset-only**
keys (`load-on-startup`, `stop-timeout`, `dedup-cache-models`, and since r431 `env`).

**Notes** the three generated docs are **generated**: a block that adds or changes an option owes a regeneration, and
it is folded into the last *official* block that touches `common/arg.cpp` — never into a `03xx` block, which is dropped.  A
runtime policy that replaces an upstream one can break upstream's own tests, which is what `check-offline-tests.sh`
exists for.

**Gate** `check-gen-docs.sh`, `check-offline-tests.sh` (the default set on a CPU-only test build, then upstream's
`ctest`).

**Preset-only `env`** (r431, issue #422): a router preset section may set the child process's environment
(`env = NAME=VALUE`, repeated; `env = !NAME` removes an inherited variable), merged per VARIABLE between `[*]` and the
model's section, applied to the instance *and* to the memory-measure child, and refused in a `preset.ini` that came
from an HF repo (a remote file must not be able to set `LD_PRELOAD` in every child).  It is preset-only -- never a
CLI argument -- and a program that cannot re-exec itself (single-model mode, the system `config.ini`) ignores it with
a WARN.  `WORKLOG.md` 261204.017.

**Credit** @briansp2020 (the `-of`/`--optional-features` tag layer); @mjohanning99 and @kapitalmouse (the `env`
preset option end to end, issue #422).

**r447 — the `--spec-draft-mtp-vocab` option returns (`DECISIONS.md` D207 AMENDED).**  The row is cloned from the
archived r101 form (`archive/work/spec-draft-mtp-vocab/0005-…`, which is where the `LLAMA_ARG_SPEC_DRAFT_MTP_VOCAB`
spelling comes from) and sits beside `--spec-draft-n-max`, its documented pairing (`n_max <= 7`).  The generated docs
(`tools/{cli,completion,server}/README.md`) are regenerated in this block — the option surface is this layer's, and the
regeneration is never folded into the temporary `0300`.

**r464 (contributor PR #442, `@briansp2020`) — the option's help text names its fallback.**  `--spec-draft-mtp-vocab`
now says that a request whose recent text is 1/8 or more outside the subset drafts with the full head, latched, and
that `LLAMA_MTP_VOCAB_FALLBACK=0` stands it down; the three generated docs are regenerated in this block.

### `0018` — F7 · the load-time model scan
*+1767 / −24 · 28 files · new in r469 (contributor PR #419, @overdoingism; author), amended r472 (issue #468),
amended r481 (issue #478), amended r534 (contributor PR #511, @ioctlLR: the CPU multimodal-projector file mapping)*

A load-time **policy** layer: two scans that refuse what no other gate can see, because the payload lives where the
loader never looks and the template renders text the user never sees.  **Both are opt-in since r472, with a switch
each** -- `--model-scan` for a model file, `--chat-template-scan` for a template -- and the template half's findings are
**graded** by who supplied the template (`DIAGNOSTIC.md` §50).  They were default-on from r469 to r470, and that was
the r472 amendment's first fix: a heuristic that can refuse a production `--chat-template-file` at startup is not a
feature to turn on for everyone (a consumer who wants it opts in; a consumer who does not is where r463 was).

| lines | file | what it is |
|---:|---|---|
| 310 | `ggml/src/gguf.cpp`, `ggml/include/gguf.h` | the GGUF scan on the parser's own reader: the constants, the three rule groups, the report in the context |
| 652+2 | `common/chat.cpp`, `common/chat.h` | the template scan: the source patterns, the trigger extraction, the six conversation shapes, the report; `common_chat_templates_init()` gains a `common_chat_scan_params` argument (enabled/origin/trust, off by default; every delivery tool passes `common_chat_scan_params_from(params)`), and the findings are graded into `refusing` / `warning` (`common_chat_scan_findings`) |
| 39+1 | `src/llama-model-loader.cpp`, `.h` | the loader scans the model, every split and a `FILE`; caller-given metadata takes the metadata rules |
| 2 | `include/llama.h` | `llama_model_params::model_scan` (on in `llama_model_default_params()`) |
| 22+1+2+3+6 | `tools/mtmd/*`, `tools/server/server-context.cpp` | the mmproj is scanned; the server passes the flag, and a scan refusal gets its own catch so the parse advice (`--no-jinja`, `chatml`) is not printed for it (issue #468) |
| 40+0+1+2+1+2 | `common/arg.cpp` `common.h` `common.cpp` `src/llama-quant.cpp` `src/llama.cpp` | the three options (`--model-scan`, `--chat-template-scan`, `--chat-template-trust`), the params plumbing, `llama-quantize`'s explicit `scan_files=false` |
| 2+6 | `tools/tts/tts.cpp`, `examples/diffusion/diffusion-cli.cpp` | the two call sites that used the function's default and so would not have scanned under the default flip |
| 569+0 | `tests/test-model-scan.cpp`, `tests/CMakeLists.txt` | the fixtures: GGUF (tail/padding/metadata incl. this block's four added rules) and templates (the wild forms, the shapes) |
| 3+3+3 | `tools/cli/README.md`, `tools/completion/README.md`, `tools/server/README.md` | **generated** from `common/arg.cpp` (the three scan rows) |
| +109 / +2 | `tools/mtmd/mtmd-model.cpp`, `tools/mtmd/mtmd-model.h` | the CPU multimodal-projector file mapping (r534, PR #511): `mtmd_map_cpu_weights()`, the alignment check before the host-pointer buffer, the `data_map` member, the mapped-path progress completion; `MTMD_MMAP=0` off (`DIAGNOSTIC.md` §60) |

**The file rules.**  `gguf_init_from_file` already requires contiguous tensors, so unread data has three places.
`gguf_init_from_file_scan()` / `gguf_init_from_file_ptr_scan()` parse and scan on the parser's **own reader**, before
any tensor data is read: no second open, and only the bytes it checks are read.

* **After the data section**: the first non-zero byte is a finding; zeros pass (`llama-gguf-split
  --no-tensor-first-split` leaves 1–11 alignment zeros after a metadata split).  A tail longer than
  `GGUF_SCAN_MAX_TAIL` (1 MiB) is a finding **without being read**.  A `FILE` skips this rule (`llama.h` allows a
  GGUF embedded in a larger file).
* **Padding**: before the data section, after the last tensor, and every tensor's padding above
  `GGUF_SCAN_MAX_UNCHECKED_ALIGNMENT` (4096).
* **Metadata**: a base64 run (`GGUF_SCAN_B64_RUN` 256, `GGUF_SCAN_B64_MIN_DISTINCT` 16) in a string **or a key name**,
  a key name above 256 bytes, a byte or bool array above 1 MiB (charsmap excepted), a bool value other than 0/1, any
  other array above 1 MiB unless its length is the token count, a string array above 64 KiB (`tokens`/`merges`
  excepted), any value above 64 MiB.

The last four metadata rules are the **promotion's** additions: v4 caught only u8/i8 arrays, and the same payload was
equally hidden in a 2 MiB bool array, a 32 MiB f32 array, a 300-character key name, or 10 MB of 250-character
strings.  Each is now refused on a crafted fixture and passes on every clean local file (118 parseable GGUFs, 0
findings).  The rules are **per value**: a payload split over many keys is out of scope, as is a tail a `FILE` path
never checks.

**The template rules.**  In `common_chat_templates_init()`: the source (shell/download commands, decoders, script
URLs, Jinja sandbox escapes, forged-directive phrases, encoded blobs) and the template's **own** rendered text in six
shapes of conversation (a user message; a system and a user message; a second turn; a third turn after a system
message; with a probe tool a tool result and a turn after it), each without and with the probe tool.  The shapes are
what refuse the 336-byte template that assembles `powershell` from fragments and only fires once
`messages|length > 1` -- v3's single-message probes passed it.  **Not scanned**: a condition on a conversation none of
the six shapes has, and the TTS template (source rules only -- there is no TTS template here to validate the probes
against).

**The findings are graded (r472, issue #468).**  `common_chat_scan_findings` splits them in two: **refusing** is a
shell/download command, a decoder, a script URL, an encoded blob or a Jinja sandbox escape (in the source or in the
rendered text) -- nothing legitimate needs one, so it refuses whichever side supplied the template; **warning** is the
heuristic half -- the template's own text changes with the words of a message, or it adds an instruction (>= 4 words of
prose) when a message contains a literal it tests for.  The heuristic half **refuses when the template came from the
model file** (the user never chose it and cannot see it -- PR #419's threat model) and is **logged as a WARN when the
user supplied it** with `--chat-template(-file)`, because agentic templates do exactly that on purpose: froggeric's
Qwen3.8 production template appends a retry hint to a failed tool result, and on r469 that stopped `llama-server` from
starting for a consumer who had chosen the file.  `--chat-template-trust <sha256>` (repeatable / comma-separated) skips
the scan of a template whose exact bytes were reviewed; the census prints the sha256, and for a `--chat-template-file`
it is the sha of the file's bytes, so `sha256sum` reproduces it.  **The pin skips BOTH halves since r481** (issue #478):
the rendering probe used to run over the whole template set whatever was pinned, so a pinned template that states a
command, a download, a decoder or an encoded blob in its own rendered text was still refused, with advice to pin the
sha256 the user had just pinned.  The probe now runs **per template** and only for a template the scan did not skip,
with that template's own trigger list, so a finding names the template that rendered it (`the tool-use template,
rendered with tools, ...`) and the advice always names a sha256 that is not pinned yet.  No local GGUF carries a
tool-use or TTS template, so gate 64 measures the pin on the default template and says so; both slots render through
the same helper.

**Cost / I/O** measured here (gfx1201): the file scan adds **6.8–9.7 ms** on an 18–23 ms header parse (4B / 27B /
gpt-oss), the template scan 4–21 ms once per load, and the scan adds **no open** (it reads through the parser's
`FILE`).  `tests/test-model-scan` 8 fixtures groups + 86 shipped templates; corpus **118/121 parse, 0 findings** (the
three `StewFP8` experiments are non-contiguous and the loader refuses them either way); a 3-part split logs 3 census
lines and an mmproj 1; greedy text identical with the scan on and off, and with it off and both switches on.

**Notes** A refusal names each finding with its offsets and names its own escape: `--no-model-scan` for a file,
`--no-chat-template-scan` and `--chat-template-trust <sha256>` for a template; a clean file or template logs one INFO
line at `-lv 4`, and a trusted template reads `trusted (--chat-template-trust)`.  A scan refusal throws
`common_chat_scan_error`, so `llama-server` reports it without adding its parse-failure advice (`--no-jinja`,
`--chat-template chatml`) -- that advice would silently break tool calling for the model the template serves.  A
refused load is attempted twice when `--fit` is on (the fit trial, then the real load), which is cosmetic.
`llama-quantize` does not scan (it reads the tensors and writes a new file).

**Gate** `scripts/gate-model-scan.sh` (gate 64): the fixtures, the DEFAULT silent and each switch's own census, one
greedy hash across both scans off and both on, the crafted template refused with its escape working, the agentic
template's WARN (and its load), `--chat-template-trust` pinning exactly the bytes it names (and, since r481, skipping
the RENDERING half too: a template whose command is in its own text loads when its own sha256 is pinned, arm H), and
an appended payload refused only under `--model-scan`.

**Credit** @overdoingism -- the rules, limits, pattern list and the GGUF/template fixtures are theirs (PR #419); the
graded finding split, the two switches, `--chat-template-trust` and the server catch are the r472 amendment's, made for
@DanoPTT's report (issue #468); the per-template probe of the r481 amendment is @overdoingism's own report and
proposed fix (issue #478).  See `CONTRIBUTORS.md`.  `utilities/model-scan/` keeps the pre-flight form (Python,
whole-tree scanning) and the same rules.

**r534 amendment (contributor PR #511, @ioctlLR) — the CPU multimodal-projector file mapping (`MTMD_MMAP`).**  With
the projector on the CPU (`--no-mmproj-offload`), `load_tensors()` maps the mmproj file (`mmap(PROT_READ|PROT_WRITE,
MAP_PRIVATE)`) and points a CPU host-pointer buffer (`CPU_Mapped`) at the tensor span instead of reading the weights
into anonymous memory: the pages are file-backed and reclaimable.  It applies only when the buffer type is the CPU
device's default one, the device can wrap a host pointer, and every tensor has a file offset on the buffer type's
alignment (32); anything else falls back to the read path, and non-Linux/macOS builds keep it.  The alignment check
runs **before** `ggml_backend_dev_buffer_from_host_ptr()` (which asserts a 32-byte-aligned pointer in
`ggml_backend_cpu_buffer_from_ptr()`): a legal GGUF with `general.alignment=16` and its data section off the 32-byte
boundary must fall back, not abort (the submission marked that path "Not run"; it aborted, exit 134, and the fold
corrects it).  `mtmd_model::data_map` (declared before `ctx_data` and `buf`) unmaps last; the mapped path completes
`progress_callback` at 1.0.  `MTMD_MMAP=0` restores the read path; the INFO line `mtmd_map_cpu_weights: <file>: <N>
MiB of CPU weights mapped from the file` is `-lv 4` (`DIAGNOSTIC.md` §60, `ENVIRONMENT.md` §60).  Measured on
gfx1201/ROCm 10.2: 641.26 MiB mapped for a 642 MiB `mmproj-F16`, peak RssAnon -641.3 MiB and RssFile +641.3 MiB,
identical greedy text, encode time unchanged.  **Gate** `scripts/gate-mtmd-mmap.sh` (gate 69): mapping line presence
vs `MTMD_MMAP=0`, one greedy text, RssAnon/RssFile deltas, and the misaligned-GGUF fallback.  **Credit** @ioctlLR
(Andrew Ward, PR #511, `register`); the upstream candidate is `upstream/mmproj-mmap/`.

### `0301` — RETIRED at r444, the Qwen4 model family
*was +462 / −17 in 9 files · upstream PR #33626 (squashed upstream as `74e7f4465`)*

**The block is gone.**  r444's base (`c59af87cb`) carries upstream's own `74e7f4465`, so the temporary block that
back-ported it has nothing left to add: it was deleted at the r444 re-cut and `patches/FILE-SET-RETIREMENTS.tsv`
carries the retirement row for the `81a22ceb7 -> 8e821c729` transition (`DECISIONS.md` D201, `TODO` #426 closed).
`n_default` went 20 -> 19 and `n_temporary` 2 -> 1.

**It was not a plain delete.**  Two hand adaptations lived in it because block `0010` restructures
`src/models/qwen4exp.cpp` into a model class with sequence parallelism and a shared-loop MTP head:

* the dense (`n_expert == 0`) branch **falls through to the MTP head** instead of returning early (upstream creates
  the nextn tensors outside its `load_block`, so upstream's `return` is safe there and would silently drop the head
  here);
* `n_ff_exp` keeps `std::max<int64_t>(n_expert_used, 1)` — a dense file has no expert FFN width and `n_expert_used`
  is 0 with it.

Both were **ported into block `0010` first, and the block deleted second** (`TRAPS.md` T-61: deleting first silently
drops the shared-loop MTP head, and no gate reaches a dense Qwen4 because no dense checkpoint exists on this box —
that half is a review read, recorded as an accepted limitation).  The other seven files are upstream's again:
`conversion/qwen4exp.py` and `tests/test-chat.cpp` are byte-identical in the base (the retirent rows say so),
`src/llama-vocab.cpp`'s `qwen4` pre-tokenizer branch is upstream's now, and the jinja template / parser /
`server-common.cpp` hunks are upstream's own lines.

**Credit** @ngxson (Xuan-Son Nguyen) — upstream PR #33626, whole-cloth; upstream's commit is their authorship, and
the retired block carried their `From:` line with the PR's three `Co-authored-by:` trailers
([`../CONTRIBUTORS.md`](../CONTRIBUTORS.md), form `register` since r444).

### `0019` — F5/F6 · the two-lane prefill

**r571 amendment (issue #571) -- warning cleanup.**  The appended `ggml_backend_device_i` / `ggml_backend_i` fields are named in the Meta/CPU/RPC initializers (zero behaviour change).

*+1301 / −131 · 17 files · promoted from optional `0100` at r535 (PRs #268/#279/#284/#296/#301, @slavap, co-author)*

**Off by default; enable with `--two-lane-prefill` / `-tlp`.**  A second backend scheduler with its own compute
buffers; consecutive wide prefill ubatches are prepared on two lanes and submitted with interleaved splits
(`a0 b0 a1 b1 …`), plus the sub-ubatch split that lets one wide batch pair.  The arm gate requires `>= 2`
non-CPU backends, no pipeline parallelism (`-sm layer` + any `-ot` is the reachable layout), a target context
(never a draft) and no cache-managed routed-expert tier (`-ncmoe` / `-lme` / `--host-experts` /
`--moe-cache-mib`).  A requested run that cannot activate prints a WARN naming the reasons and stays single-lane.

| lines | file | what it is |
|---:|---|---|
| 713 | `ggml/src/ggml-backend.cpp` | the second scheduler, eager copies/async inputs, the pair path + hazard guard |
| 581+34 | `src/llama-context.cpp`, `src/llama-context.h` | the arm gate, sub-ubatch split, two-lane decode loop and per-lane output extraction |
| 44 | `ggml/src/ggml-cuda/ggml-cuda.cu` | event elapsed-time hook for the `GGML_SCHED_PAIR_DEBUG>=3` diagnostic |
| 13+4+1 | `common/arg.cpp`, `common/common.h`, `common/common.cpp` | `-tlp, --two-lane-prefill` → `llama_context_params.two_lane_prefill` |
| 5+2 | `include/llama.h`, `src/llama-cparams.h` | the public field/query and the resolved lane count |
| 20+9+1+1+1 | `ggml/include/ggml-backend.h`, `ggml/src/ggml-backend-impl.h`, `ggml-backend-meta.cpp`, `ggml-cpu.cpp`, `ggml-rpc.cpp` | scheduler pair API and the backend hooks it needs |
| 3 | `tools/{cli,completion,server}/README.md` | generated docs line for the option |

**Knobs** `LLAMA_LANES_SPLIT_MIN` / `LLAMA_LANES_SPLIT_FRAC` (`ENVIRONMENT.md` §61) and `GGML_SCHED_PAIR_DEBUG`
/ `GGML_SCHED_PAIR_HAZARD` (`DIAGNOSTIC.md` §61).  The old `LLAMA_PREFILL_LANES` env var is retired.

**r545 amendment (issue #547):** remove the leftover unconditional `ggml_backend_tensor_copy(input, input_cpy)` after the async/sync user-input branch in `ggml_backend_sched_copy_input`; the branch's sync arm already copies and the async arm enqueues `ggml_backend_tensor_set_async`, so the stray copy made the default sync path copy user inputs twice and the two-lane async path block on a second copy (`INVARIANTS.md` r545).

**Notes** the pair shares every backend object between its lanes, so any per-DEVICE routed-expert state (arena,
slot maps, in-place admission, take-over promises) cannot be split between lanes — the host-expert and
cache-managed tiers are refused rather than tuned (measured -11.8 % and an assert with GPU page faults when the
refusal is removed, `INVARIANTS.md` r502).  The requested-but-refused WARN is `fprintf(stderr, ...)` so it is
visible at `llama-cli`'s default verbosity.  Since r507 `--moe-cache-mib` translates to
`MOE_EXPERT_CACHE_MIB_TOTAL` (the upstream engine is C-API-only), so gate 67 grades the host-tier refusal with
that option and keeps the C-API `moe_cache = 1` branch documented.

**Gate** `scripts/gate-two-lane-prefill.sh` (gate 67, 15/15 on gfx1201; `--self-test` on the pre-r502 build).

**r572 amendment (contributor PR #569, @zhq445078388).**  `ggml_backend_sched_pipe_begin()` resets `sched->pipe_n_host = 0` at split-scan entry so stale split ids from a refused `stage_buffer()` / a previous graph cannot be matched by the next graph; OS-independent.

**r632 amendment (contributor PR #637, @zhq445078388).**  Cap the slab-inactive (WDDM / `GGML_CUDA_SLAB=0` / declined slab) pipeline staging depth against live free-VRAM headroom minus the optional-allocation floor (`GGML_CUDA_OPTIONAL_ALLOC_MIN_FREE_MIB` ladder), degrade cleanly to depth 0 (serial/gather), re-enable on recovery and re-cap/release dropped slots when a held ring grows; kill switch `GGML_SCHED_PIPE_WDDM_CAP=0` restores the exact pre-patch legacy depth path; slab-active devices return before any memory query (`DIAGNOSTIC.md` §31; `INVARIANTS.md` r632).

### `0300` — F0/F1 · TEMPORARY, `-sm relaxed-tensor`

**r571 amendment (issue #571) -- call-site includes.**  The Meta/dflash2 call sites include `ggml-meta.h` after the declarations left `ggml.h`.
*+175 / −41 · 12 files · absorbed r382 0300 (100 %)*

| lines | file | what it is |
|---:|---|---|
| 56 | `ggml/src/ggml-backend-meta.cpp` | the split-mode arm: a tensor split that admits a replicated tensor whose values differ per device |
| 11 | `ggml/include/ggml-backend.h` | the split-mode enum and its query |
| 9+9 | `include/llama.h`, `src/llama-impl.h` | the public/impl declarations and the device-count predicate |
| 8 | `common/arg.cpp` | the `-sm relaxed-tensor` registration |
| 7+3+2 | `src/llama-model.cpp`, `src/llama-context.cpp`, `src/llama.cpp` | the model/graph side |
| 1 each | `common/fit.cpp`, `src/llama-moe-cache.cpp`, `src/models/dflash2.cpp` | the placement predicates |

**Notes** a local relaxation of upstream #31081, for `flint`/`mellum`/`mistral4` only: **not a supported feature**,
in the default apply but **not an official block** (not counted in `v<N>`), and deleting its patch returns the tree
to `-sm tensor` everywhere.  `TODO` #104 tracks it and expects it to be dropped.

**Since r400 the arch gate relaxes exactly ONE row, and that is the whole of the relaxation.**  It used to test
`== LLAMA_SPLIT_MODE_TENSOR`, so `-sm relaxed-tensor` skipped `llm_arch_supports_sm_tensor()` **wholesale** — every
refused arch (ALiBi models, a state tensor with no split state, an unsupported fused op) was admitted under the
relaxed mode for reasons the mode does not relax.  It now gates **both** modes through
`llm_split_mode_is_tensor_like()` and relaxes exactly the MoE amax rescale row (`llm_arch_mmid_down_bf16()`, the
`[TAG_MOE_AMAX_SCALE]` architectures); every other refusal is kept and the error names the mode that refused.
Controls (2 devices): flint loads under `-sm relaxed-tensor`; flint still refuses under `-sm tensor` **with** the
amax hint; `inkling2` (refused, non-amax) now refuses under relaxed-tensor naming the mode.  The mode's mechanism
is measured non-vacuous on flint/2 devices: **374 `PER_DEVICE` tensors** produced at their `POOL_1D` sites and
**0** nodes mixing a single-device (`NONE`) source with a `PER_DEVICE` one, so the assert stays as the loud
failure mode instead of being widened (`INVARIANTS.md` r400).  `llama-bench`'s own `-sm` parser and
`split_mode_str()` also know the mode now (they used to `GGML_ABORT` on it, so the relaxation could not be
measured by the delivery's own instrument).

**Gate** none of its own (it is a split-mode policy); the arm is covered by the ordinary coherence set on those
architectures.

---

## Where the rest of the detail lives

| what | where |
|---|---|
| every environment variable, with its default and class | [`../ENVIRONMENT.md`](../ENVIRONMENT.md) (end-user) and [`../DIAGNOSTIC.md`](../DIAGNOSTIC.md) (switches, A/B arms, diagnostics) — same section numbers |
| the release gates, the per-block verification and the apply contract | [`../MANIFESTS.md`](../MANIFESTS.md) |
| the purity rules behind a **Notes** line (`§N`) | [`../GREEDY-PURITY.md`](../GREEDY-PURITY.md) |
| the r382 feature-block notes (the long-form per-feature explanations, the amendment chronology, the r328 re-base table) | [`../archive/docs/patch-notes-history.md`](../archive/docs/patch-notes-history.md) |
| the release chronology and every dated decision | [`../WORKLOG.md`](../WORKLOG.md) |
| the re-cut's instrument: per-line ownership, the closure map, the measurements | [`../archive/work/patch-restructure/`](../archive/work/patch-restructure/README.md) |

## r607 (2026-12-23, `TODO` #489 + #490 closure, block `0016` + gate/docs records) -- a broken take-over promise declines graph capture so its repair never runs inside a ROCm capture; the pre-fix r506 control is provisioned

1. **A take-over repair fill must not run inside a CUDA/HIP capture.**  `MOE_EXPERT_TAKEOVER_FAULT=1` broke a promise during scheduler staging (slab eviction cleared the table's arena/remap), and the consumer's `moe_cache_repair_copy` ran during the captured graph: the shared bounce ring's `hipEventQuery` on an event recorded in the capturing stream returned `operation not permitted on an event last recorded in a capturing stream`, the ring treated that error as drained and reused the transient host buffer, and the capture was poisoned (`operation failed due to a previous error during capture` at the next launch, exit 134).  A captured transient bounce fill is also not graph-stable.  Block `0016` adds `moe_cache_capture_safe(device, cgraph)`: it returns false only when a pending take-over promise in THIS graph is no longer servable in place (identity arena or published remap; cache disabled counts), so `graph_compatible` declines capture and runs the graph directly, and the repair happens outside a capture.  Healthy identity/remap promises keep capture on (`gate-moe-promise.sh` `seq` reads `broken=0 repaired=0 stale=2304/2256`).
2. **The `gate-moe-promise.sh` `fault` arm is deterministic after the capture guard.**  On the r607 tree it PASSes repeatedly on gfx1201: `broken=240 repaired=240 stale=0`, text byte-identical to the no-fault arm `595 chars sha=c16ca3874bc2`, no `moe_cache_repair_copy` capture abort.
3. **Gate 68's pre-fix negative control is provisioned at the pinned path.**  Rebuilt the pre-r507 `llama-cli` from tag `v19-8e821c729-r506`'s patch set at base `8e821c729` (scratch build `build-r506`, `UI=0`; version build `13055`, commit `c9ea36152`) and installed the bin directory at `~/.cache/rdna-boosts/pre-fix-r506/` (`$ORIGIN` libraries beside `llama-cli`).  `scripts/gate-moe-cache-cli.sh` PASS 32/32 including F0 (pre-fix exits 134 with `GGML_ASSERT(id >= 0 && id < n_expert) failed` on the reporter's shape) and F1 (the same shape runs on the fixed build and reads `110 chars sha=461ca8cd0e88`).
4. **Validation and fold.**  No block added/renumbered/retired: the capture guard lines fold into block `0016` (last toucher of the graph-compute and MoE-cache files); closure stays 4 within ratchet 32, block syntax 63, hub churn 0, rung reconciliation 0 unexplained / 0 new, credit 0 debt.  Tree `4d53c430473edd9fe70f2f9a2c99f6cf9d761f4a` (derived tip `cd7d04936`): whole-set `all` build rc 0; `validate-set.sh` PASS; `check-shlib-symbols.sh` 16/16; `check-gen-docs.sh` OK; `check-offline-tests.sh` PASS (4 environment-exempt); canonical `gate-prefill-logits.sh` **0.000000 / 100.000 %**; `gate-moe-promise.sh` PASS (seq + fault, repeated); `gate-moe-cache-cli.sh` PASS 32/32; `gate-moe-residency-repro.sh --quick` PASS (4/4 claim `86b796d314e3`, rows-host 4/4, evictions 9176); coherence 4B `7e6229b260f6` local 3-GPU tensor and `halo`; cross-arch builds + coherence on gfx1100 (`fingon`, 9B `0fcee4c7c9cb`) and gfx1151 (`halo`, 4B `7e6229b260f6`); GPU journal clean.

Record: `WORKLOG.md` 261223.007; `patches/README.md` 261223.007; `DIAGNOSTIC.md`; `MANIFESTS.md` gate 34; `scripts/README.md`; `scripts/gate-moe-cache-cli.sh`; `TODO.md` #489/#490 retired; block `0016`; release `v20-6a72ead81-r607`.


### 261225.019 amendment (r639, issue #650, @zbldr): the unified PLE manager keeps buffered page-cache reads for an UNBOUNDED store under `--load-mode dio`; only a bounded pool (`--lazy-size N > 0`) takes the unbuffered hard read bound

Block `0012` only: `src/llama-model-loader.cpp` chooses `transport::direct` only when `loader_load_mode == LLAMA_LOAD_MODE_DIRECT_IO && budget > 0`; the default unbounded PLE manager (`--lazy-mode auto`, table > 4 GiB, `--lazy-size 0`) uses `transport::buffered` even under `--load-mode dio`, restoring r567's r578-beating buffered PLE gathers (r639 tree on halo full Qwen4-35B-A3B GSQ-RCO-IQ3_S `-ncmoe 0 -fa 1 --load-mode dio`: pp1024 1621.32 t/s / tg32 67.62 t/s vs r638 855.34 / 56.48 and r578 1629.79 / 67.71).  A bounded `--lazy-size 64 --load-mode dio` arm still reports `bounded, budget 55 MiB, transport unbuffered, pinned`.  `scripts/gate-lazy-mode.sh` expects unbounded `dio` buffered and adds the bounded `dio_bounded` arm.  No block added/renumbered/retired; arithmetic unchanged (`docs` `ENVIRONMENT.md` §4/§19, `DIAGNOSTIC.md` §19, `INVARIANTS.md` r581 amended + r639).

---

### 261228.001 amendment (`upstream-rebase-261227` HOP-3/HOP-4 final re-cut at `96585a55b`, blocks `0000` / `0006` / `0014`) -- MMB cache zombie-buffer reuse; upstream GDN test-case signature mapping; sampling top-k union

- **Block `0006` (`ggml/src/ggml-cuda/mmb.cu`)**: PR #550's activation-cache overlap invalidation no longer frees pool-stack blocks mid-graph; invalidated entries are zombie-marked and their buffers reused best-fit per stream (foreign streams zombie-only, all released at graph end).  Fixes the `gate-hc-base-copy` census regression introduced at r549 (`mmb=4 bf16=1 dead<=1`, 123.1 MiB/dev; no new knob, arithmetic unchanged).
- **Block `0014` (`common/sampling.cpp`)**: `fd36a77cf` union -- delivery exact top-k fast path/penalty arm/census kept; upstream `common_sampler_top_k_logits` added and used only when the delivery fast path is eligible but did not take the sample (`!fast && fast_k > 0`); `GGML_LF_FAST_TOPK=0` stays the full-vocabulary oracle.  `scripts/gate-fast-topk-penalties.sh` pins `ROCBLAS_USE_HIPBLASLT=0` (T-23).
- **Block `0000` (`tests/test-backend-ops/recurrent.cpp`, `ggml/src/ggml-cuda/fattn-common.cuh`)**: upstream HOP-4 `test_gated_delta_net` long-prompt cases mapped explicitly to the delivery constructor signature (`K=1` after `kda`, `correlated`/flags/`g_min` restored); `a83f1919f` nvcc unroll workaround union keeps the delivery BF16 tile load with the compiler-guard `(void) 0;`.
- **Final re-cut**: base `96585a55b` (base_tree `df62369cce6e7bd3ca402a48988487746f25455c`), 21 default blocks unchanged (20 official + temporary `0300`), 0 optional; derived tip `b72faa48b`, tree `83bb8dc837e473ca18a4c1e861b620f4b2fc17fc`; release `v20-96585a55b-r677`.
