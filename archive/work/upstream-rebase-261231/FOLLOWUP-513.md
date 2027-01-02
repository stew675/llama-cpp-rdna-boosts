# TODO #513 resolution (r733, 2027-01-01)

The three Q2-deferred follow-ups from the `upstream-rebase-261231` campaign are resolved as follows; full
measurements and tables are in `benchmarks/2027-01-01-todo513-upstream-capability-eval.md`.

* **(a) `333ab2e26` HIP WMMA mmq-few rewrite — evaluated, NOT adopted.** Op-level `test-backend-ops perf` on
  gfx1201/gfx1100/gfx1151 shows the upstream rewrite is a mixed result: it loses badly to the delivery's MMVQ
  path on `Q8_0`/`IQ4_NL`/`MXFP4` on gfx1201 and at `n=2`/several `n=16` shapes on all arches, and wins mainly
  at 4..8-column K-quant shapes inside the delivery's 1..8-column decode/verify band, which the delivery keeps on
  one MMVQ arithmetic family for width purity (`GREEDY-PURITY.md` §118). Delivery kernel and quantizer kept; no
  delivery code dropped.
* **(b) `8899c4972` MMVQ config refactor — evaluated, NOT adopted.** On RDNA the new config headers carry no
  `k_mode` small/large or `prefetch_dist` rows; they are generic `(nthreads, occupancy, I, J, vdr)` rows. Dense
  decode `MUL_MAT` is delivery-faster on every measured type across the three arches; `MUL_MAT_ID` is
  delivery-faster in most shapes with a few narrow verify-width MoE shapes mixed. Delivery kernel/tables kept.
* **(c) `0447d8f3f` fusion labels — completed.** Block `0016` `ggml-cuda-try-fuse.cu` now carries the full
  `ggml_cuda_fusion_count` label set (topk variants, matmul+ADD/GLU arms, norm/rope/DSV4/SSM/Inkling2 labels and
  the shared-expert/GDN-copy sites); `test-fusion --record` on Qwen3.5-4B passes 8/8 labels; no arithmetic change.

Release: `v20-2836c22f3-r733` (tree `509c9e29d891051c8761097bd512b64bd9ed928b`), recorded in `WORKLOG.md`
270101.027. The remaining `TODO` #513 entry was removed from `TODO.md`.
