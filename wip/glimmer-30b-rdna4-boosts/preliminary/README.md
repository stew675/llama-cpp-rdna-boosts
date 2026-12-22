# preliminary patches

`0001-q6k-dense-cublas-route-min-t-1024.patch` is the W1 candidate saved from the 2026-12-22
assessment session.  It changes only `ggml/src/ggml-cuda/mmq.cu`:

- keeps the RDNA4 dense k-quant hipBLASLt route (r483, block `0003`) unchanged;
- splits the activation-width floor by type: Q6_K uses `ne11 >= 1024`, Q4_K keeps
  `ne11 >= 1536`;
- carries the measured values in the source comment (Qwen3.8-27B Q6_K +6.0 % at `pp1024`,
  Q5_K_XL +7.8 % at `pp1024`, Q4_K_XL -2.9 % at `pp1024`).

The patch was cut against the r595 `~/llama.cpp` tree; rebase it onto the current release tree
(`v20-6a72ead81-r597`, base `6a72ead81`) before promotion.  It was left applied uncommitted in
the `~/llama.cpp` working tree at the end of that session, with `build-rocm` built from it.
Do not replay it as a permanent delivery edit without the W1 gates in
[`../PLAN.md`](../PLAN.md).
