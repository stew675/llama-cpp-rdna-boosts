# qwen4exp-qsa-mixed-offload-r547

**Status:** FOLDED into block `0012` at r547 (release `v20-c4b6890f8-r547`); no new block.
**Submission:** contributor PR #545 (`@zhq445078388` / `yikuaier <445078388@qq.com>`), base
`v20-8e821c729-r545`; patch `0001-qwen4exp-mixed-device-qsa-derived-vis.patch` (1 file,
`src/models/qwen4exp.cpp`, +148/-48 as submitted; +151/-50 after comment cleanup at the fold).
**Archived files:** `0001-qwen4exp-mixed-device-qsa-derived-vis.patch.AS-SUBMITTED` (sha256
`d1b4110e8637cb8de97146e2bbd545296ce654e3c905223e4f6c32ed7f65ef6b`) and `PR-BODY.md`.

## What it fixes

`llm_graph_input_qsa` is shared per compress ratio across layers, while
`qsa_derived_vis_supported()` is a per-layer device predicate.  Under partial GPU offload
(`0 < -ngl < n_layer`) or heterogeneous layer placement, a CPU layer and a GPU layer sharing a
ratio disagreed:

1. **CPU first -> GPU later:** the CPU layer created the shared input with `derived_vis=false` and
   NULL `cell_vis`/`q_vis`; the later GPU layer reused it with `derived_vis=true` and the top-k
   dereferenced the NULL keys (SIGSEGV / 0xC0000005, reproduced here on r546 at
   `-sm tensor -ngl 24` on gfx1201, gfx1100 and gfx1151).
2. **GPU first -> CPU later:** the CPU layer inherited the GPU layer's derived-visibility FA form
   or its trimmed score strips.
3. **`fused_kv_rows`:** QSA indexed the row-indexed `self_attn_mask.raw` by cell ID and mixed the
   uploaded-bias/derived-bias contracts across layers.
4. **Graph reuse:** `llm_graph_input_qsa::can_reuse()` did not re-check `qsa_vis_columns_ok()`

The fold upgrades the shared per-ratio input in place (one input per ratio keeps the derived-pool
watermark advance single), gates `build_attn_qsa` and trimmed score strips per layer, re-checks the
visibility-column gate on reuse, and adds a lazily-created cell-indexed `llm_graph_input_qsa_mask`
for the `fused_kv_rows` case (left unallocated when every QSA layer uses derived visibility).

## Validation at the fold (tree `08a2fa41ba83d66acc7e059e69510f9cc1bad19b`)

- gfx1201: crash reproduced on r546 at `-sm tensor -ngl 24`; patched partial offload passes in both
  layer orders (`-sm tensor`/`-sm layer`), `llama-fit-params` passes, full-offload greedy text is
  bit-identical to r546 (`5b36e7b1d16e`), derived-visibility on/off identical on full and partial
  arms, MTP verify-band QSA arm drafts/accepts (`23/23`), and `fused_kv_rows` full/partial arms
  produce the same text with the rows probe enabled.
- gfx1100 (`fingon`) and gfx1151 (`halo`): build `all` rc 0; crash reproduced on r546; gfx1100
  partial offload passes with derived on/off identical (`085a17a86f45`); gfx1151 full offload
  derived on/off identical (`efb8d63a7e55`).  (gfx1151 partial offload hits an unrelated
  pre-existing `ggml_backend_buft_is_cuda` assertion on dense 4B too, with derived visibility off
  as well.)
- Gates: `validate-set.sh` PASS, `gate-qsa-multiseq-purity.sh` 21/21, `gate-qwen4exp-quant-coherence.sh`
  PASS, `gate-prefill-logits.sh` 0.000017 / 99.922 %, `gate-mtp-hnorm.sh` PASS, coherence
  4B Q8_0 3-GPU `7e6229b260f6`, `check-shlib-symbols.sh` 16/16, `check-gen-docs.sh` OK,
  `gate-optional-build.sh` SKIP (no optional artifacts), module coverage check OK, GPU faults clean.

**Verification note on `fused_kv_rows`:** with `LLAMA_QSA_DENSE_DECODE_UNTIL=0` the reserve probe
takes the QSA sparse arm and builds no rows node, so `resolve_fused_ops()` declines the opt-in
`LLAMA_KV_ROWS_DISABLE=0` form (the probe requires observing the node).  The `fused_kv_rows` arms
must be run without that override so the dense-decode probe observes the rows node; those arms
were re-verified at the fold and logged `Flash Attention over K/V rows enabled`.
