# clef2-validation-r551

**Status:** CLOSED at r551 (TODO #478 retired; blocks `0000` + `0012` amended, no new block); recorded from
the first Clef-2 GGUF on this box (`/llm/models/Clef-2/Q4_K_M/Clef-2-Q4_K_M.gguf`).
**Tree:** `9361097f5c14fa28a1c5788d1a18365171f092aa` (derived tip `859a17783`; 21 default patches,
20 official + temporary `0300`).

## What the model exposed

The Clef-2 Q4_K_M file (`clef2` architecture: qwen4exp trunk without memory + the clef decision head) did
not load or run on r550:

1. **`GGML_ASSERT(hparams.indexer_kpool > 0)` in `src/models/clef2.cpp`** on model load.  Upstream's
   `19e27494b` derives `indexer_kpool`, `indexer_kpool_row`, `indexer_kpool_by_order` and
   `indexer_kpool_select_tail` inside `llama_model_qwen4exp::load_arch_hparams`; the delivery's cached-QSA
   qwen4exp replaced that path and dropped the derivation (r451 block `0012` rewrite), while the clef-2
   no-memory graph still reads upstream's kpool layout fields.
2. **`-sm tensor` aborted in `ggml-backend-meta.cpp`'s `handle_gated_delta_net`** (`src_ss[5].axis` assert):
   the no-memory GDN zero state was built with `ggml_fill(ggml_new_tensor_1d(...))`, so its split state was
   `MIRRORED` while q/k/v/g/beta were split along the head axis; the GDN op requires the state to carry the
   matching head split.
3. **`-sm tensor` next aborted on `GET_ROWS` over `output.weight`** (`no split state ... src0=1(src0=
   output.weight) src1=MIRRORED`): `output.weight` is the clef head's lexical embedding table (there is no
   LM head), read by `ggml_get_rows`, but the model split policy placed it on the LM-head axis-1 split.

## Fixes (block `0000` + `0012`)

- `src/models/clef2.cpp` (block `0012`): `llama_model_clef2::load_arch_hparams` derives the kpool fields
  from `dsv4_compress_ratios` (one shared ratio > 1 dividing `indexer_top_k`; row 2, by_order, select_tail),
  leaving the delivery qwen4exp cached-QSA path untouched.
- `src/models/qwen4exp.cpp` (block `0012`): the no-memory GDN state is built from a 2-D
  `[n_embd_s, n_seqs]` zero template named `cache_s_l%d` (the same layout/naming the recurrent cache uses)
  and then reshaped to `[S_v, S_v, H_v, n_seqs]`, so the tensor split policy gives each device its head slice.
- `src/models/clef.cpp` (block `0012`): the same no-memory GDN state construction fix for the Clef backbone.
- `src/llama-model.cpp` (block `0000`): `output.weight` is mirrored for `LLM_ARCH_CLEF` /
  `LLM_ARCH_CLEF2`, because it is a lexical embedding table read by `GET_ROWS`, not an LM head.

## Validation on tree `9361097f5c14fa28a1c5788d1a18365171f092aa` (gfx1201, ROCm 10.2)

- Clef-2 Q4_K_M `llama-server` `/v1/systemone` (README example request, 330 input tokens):
  - 3 GPUs `-sm tensor`, 3 fresh processes: identical response, sha256
    `630b1d9141de5f5cdfdd68fce28ed1c5bbc9f1dfe4ad84bb6e53412403b153e9`; `route=billing` confidence
    `0.997728`, `urgency=2.317328`, `angry=0.709861`.
  - 3 GPUs `-sm layer`: `route=billing` confidence `0.997834`, `urgency=2.316681`, `angry=0.700412`.
  - 2 GPUs `-sm tensor`: `route=billing` confidence `0.997658`, `urgency=2.286537`, `angry=0.711473`.
- `scripts/gate-qsa-multiseq-purity.sh`: **PASS 21/21**.
- `scripts/gate-qwen4exp-quant-coherence.sh`: **PASS** (IQ4_NL gather transparent `df389355f5e8`,
  IQ4_XS `98c1b39a5be8`; sparse QSA section E fused == chain `13406dc51399`, dense differs
  `3098a0b3693c`; GPU faults clean).
- `test-backend-meta-plan`: **32/32 PASSED**.
- `test-llama-archs -a clef2`: no tests executed (all SKIP; noted, not coverage).
- Coherence Qwen3.5-4B Q8_0 seed 42 3-GPU `-sm tensor`: n20 `1c5d32ac537d`, n24 `7e6229b260f6`.
- `scripts/validate-set.sh` **PASS** (strict 21/21 fresh tarball, tree match, closure 0, syntax 66,
  credit clean, rung 0 unexplained); whole-set `~/bin/build-llama-rocm` `all` build rc 0;
  `check-shlib-symbols.sh` 16/16; `check-gen-docs.sh` OK; GPU journal and arm logs clean.
