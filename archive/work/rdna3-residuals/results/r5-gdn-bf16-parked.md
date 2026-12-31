# R5 — GDN BF16 activation / gfx11 hi-lo chunked kernel — CLOSED parked 2026-12-30 (no port)

Release tree `1174918da9fd52e1664c9b64548d4e37985e3d44` (`v20-96585a55b-r707`).

**Graph contract verified in the source (`ggml/src/ggml-cuda/gated_delta_net.cu:896-935`):**

* The **default F32-activation path** on RDNA3/RDNA3.5 already takes the gfx11 **single-pass** BF16 chunked
  kernel (`gated_delta_net_chunked_bf16_gfx11.cu`) for `S_v == 128` prefill (`GGML_CUDA_GDN_CHUNKED_BF16` is
  default ON on RDNA3/RDNA4; `=0` opts out to the fp32 chunked kernel).  That is the near-lossless B1 kernel
  (bf16 operands, fp32 accumulation) — the shipped gfx11 default.
* The **exact hi/lo** chunked kernel (`gated_delta_net_chunked_hilo.cu`, `GGML_CUDA_GDN_HILO=1`, opt-in
  default OFF) is dispatched only when `GGML_CUDA_CC_IS_RDNA4(cc_c)`; it is gfx12 WMMA
  (`__builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12`), with no gfx11 WMMA fragment rewrite.  Adding a gfx11
  hi/lo kernel would be a full gfx11 WMMA fragment/layout write-up for an **opt-in-only** path (`=1`), with no
  default or delivered-config benefit — the default F32 path cannot use it (it selects the single-pass gfx11
  BF16 kernel above; hi/lo is a strict accuracy arm that costs ~0.9 % prefill on RDNA4).
* Under **`--act-type bf16`** (the BF16-qkv graph, opt-in), the dispatch comment is explicit: only the RDNA4
  bf16 chunked kernel serves it (`if (want_bf16_c && GGML_CUDA_CC_IS_RDNA4(cc_c))`); other arches fall back to
  the sequential kernel.  That is the existing r685 cross-arch validation item, tracked by `TODO` #507 — not
  a gfx11 hi/lo kernel.

**Decision:** not pursued.  BF16 activation is an opt-in, not a supported/default target (`ENVIRONMENT.md`
§4; `--act-type bf16` stays opt-in and is declined/WARN where unsupported); the default F32 path already has
its gfx11 BF16 chunked kernel; the exact hi/lo arm is RDNA4-only by design.  No code, no env, no block
change.  `TODO` #507 is **left untouched** (its closure needs the maintainer's confirmation; see `R8`).
