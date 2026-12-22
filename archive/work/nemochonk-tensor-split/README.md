# nemochonk-tensor-split -- true `-sm tensor` support for NemoChonk (Nano/Flash + MTP draft)

**Status: PROMOTED at r591 (2026-12-22) and ARCHIVED — the NemoChonk `-sm tensor` support, RDNA4 decode folds and the collaborative PR #601 fixes ship in `v20-6a72ead81-r591` (tree `684c9009e93a15bfbb02af804057cadb9f427edb`), folded into existing blocks `0000`/`0003`/`0005`/`0006`/`0007`/`0010`/`0011`/`0012`/`0016` with no new block.  The record below is the historical campaign plan/review; the live record is `WORKLOG.md` 261222.007, `patches/README.md` 261222.007, `INVARIANTS.md` r591 and `benchmarks/2026-12-22-pr601-nemochonk.md`.  This campaign did not take the "mirror the expensive tensors" bring-up shortcut and took no `TODO.md` handle.**


Plan: [`PLAN.md`](PLAN.md) (phases, files, oracles, exit criteria, gates).
Tensor/layout inventory: [`TENSORS.md`](TENSORS.md).
PR #601 review (not accepted as-is, 2026-12-22): [`PR601-REVIEW.md`](PR601-REVIEW.md).

## 1. Problem statement and current behaviour

On the delivery tree (`v20-6a72ead81-r580`, base `6a72ead81`), loading the NemoChonk Q8_K_XL model with
three devices and a tensor split fails before allocation:

```bash
HIP_VISIBLE_DEVICES=0,1,2 ~/llama.cpp/build-rocm/bin/llama-cli \
  -m /llm/models/NemoChonk/Nano-95B-A7B-Preview/Q8_K_XL/NemoChonk-Nano-95B-A7B-Preview-UD-Q8_K_XL-00001-of-00002.gguf \
  -ngl 99 -sm tensor -mg 0 -p "The capital of France is" -n 4 \
  --seed 42 --temp 0 --no-display-prompt --single-turn
```

```
llama_model_load: error loading model: LLAMA_SPLIT_MODE_TENSOR not implemented for architecture 'nemochonk'
```

`-sm relaxed-tensor` (the temporary block `0300`) is **not** a shortcut and is not used by this campaign:
the relaxed mode passes through the same `llm_arch_supports_sm_tensor()` gate and only relaxes the
MoE-amax `PER_DEVICE` scalar row (`llm_arch_mmid_down_bf16()`: `mistral4`, `mellum`, `flint`, `laguna`).
NemoChonk is not an amax-rescale architecture, and `relaxed-tensor` changes none of the layout, concat,
reshape or replay problems below.

`-sm layer` works today: the r580 final-tree ladder records the 3-GPU NemoChonk Nano Q8_K_XL decode/MTP
coherence anchor `48a3f7167b7e` (`WORKLOG.md` 261221.001, `patches/README.md` block notes).  That is the
temporary user workaround, not the target.

## 2. Model shape that makes this non-trivial (from the GGUF and `src/models/nemochonk.cpp`)

The Q8_K_XL file has 40 trunk layers plus one MTP layer (`mtp-NemoChonk-*.gguf` is the separate draft file):

* **Hybrid layers**: 8 MQA attention layers (`head_count_kv = 1`, 16 Q heads, head dim 256, QSA/indexer
  with 4 heads / head dim 128 / top-k 2048) and 32 recurrent **GDN/householder** layers
  (`ssm.state_size = 128`, `ssm.group_count = 24`, `ssm.time_step_rank = 24`,
  `ssm.inner_size = 1536`, `ssm.conv_kernel = 4`, `ssm_householder_count = 3`).
* **FFN**: 4 dense layers (0, 1, 38, 39), 28 MoE layers (512 experts, top-10, `moe_latent_size = 768`,
  1 shared expert, MXFP4 routed experts in this file), and the MTP layer is a MoE attention layer.
* **Hyper-connection streams**: `dsv4_hc_mult = 3`; `hc_*` weights are tiny (1-D `[3]` and `[3,3]`).
* **Quant types in this file**: BF16 for dense/attention/GDN/ shared-expert weights, F32 for norms/biases,
  MXFP4 (block 32) for routed experts.
* **Indexer/QSA**: NemoChonk uses `build_top_k_mask` + `build_attn()` (`FLASH_ATTN_EXT`), not qwen4exp's
  `FLASH_ATTN_QSA`; the indexer itself uses `ggml_lightning_indexer` and mirrored indexer caches.

The tensor inventory and split map are in [`TENSORS.md`](TENSORS.md).  The important asymmetry against
qwen4exp is the **householder GDN layout**:

* `conversion/nemochonk.py` reorders `wk`, `wv` and `ssm_beta` with `_reorder_updates()` into
  `[r=3][heads][dim]` (`wk`: `[3][24][128]`, `wv`: `[3][24][64]`, `beta`: `[3][24]`).
* `ssm_conv1d` has `q + r*(q+v) = 16 896` channels in blocks `[q: h*d][k: r*h*d][v: r*h*v]`, not the
  generic GDN `2*key + value` layout.
* the recurrent output is `v` (64) padded to `d_state` (128) before `GATED_DELTA_NET`; state is
  `[d=128, d=128, h=24]`.
* replay (`n_rs_seq > 0`, used by `draft-mtp`) changes `cache_r_l` to `[channels, d_conv-1+n_pend]` and
  adds `cache_spk_l` / `cache_spv_l` / `cache_spgb_l` with householder ordering.

## 3. Why the arch-gate flip is not enough

Three layers of support are missing:

1. **Architecture gate** (`src/llama-arch.cpp`): `LLM_ARCH_NEMOCHONK` is in the deny list of
   `llm_arch_supports_sm_tensor()` (added by upstream `80ca635e1`).
2. **Split-state policy** (`src/llama-model.cpp`, `llama_meta_device_get_split_state()`):
   * recurrent tensor names have no `ssm_out.weight` partner (NemoChonk names it `attn_output.weight`), so
     `ssm_conv1d`, `ssm_alpha`, `ssm_beta`, `ssm_a`, `ssm_dt`, `cache_r_l`, `cache_s_l` hit the
     `ssm_out.weight` lookup assert;
   * the householder layouts need segmented split states and per-head granularities (`128` for q/k,
     `64` for v/g/wo/norm), or devices receive mismatched head sets across q/k/v/g/beta/state;
   * the replay caches need their own rules (and the replay `cache_r_l` layout has a segment-ordering
     problem described in [`PLAN.md`](PLAN.md) step 3);
   * `ffn_up_shexp` / `ffn_down_shexp` are currently mirrored by the generic policy and should split; the
     router gate/bias, indexer and latent projections stay replicated for semantic/size reasons (see
     [`TENSORS.md`](TENSORS.md)).
3. **Meta backend capability** (`ggml/src/ggml-backend-meta.cpp`):
   * `handle_concat()` does not support concatenation along the split axis, and `build_gdp()` concatenates
     `wq/wk/wv` outputs along the channel axis (axis 0), then `build_conv_state()` concatenates along the
     same axis after transpose;
   * `handle_mul_mat()` collapses segmented split states (`n_segments = 1`, `nr[0] = 1`), and the
     post-switch ratio code recomputes a single-segment state -- segmented `wk`/`wv`/`beta`/`ssm_conv1d`
     weights do not survive matmul -> reshape/view into `q/k/v/g/beta` head axes;
   * `handle_reshape()` / `handle_view()` / `handle_transpose()` have single-segment or single-axis
     assumptions that must be audited and extended for segmented states;
   * `handle_gated_delta_net()` requires q/k/v/g/beta on axis 1 with consistent head extents and a
     compatible 4-D state split; the padded `v` (64 -> 128) and `ssm_norm` reshape path must line up;
   * `handle_flash_attn_ext()` has a `kv_whole` path for single-KV-head models (gemma4 precedent), and the
     attention layer policy needs to choose between whole-layer placement and Q-head split without
     mirroring the large tensors (see [`TENSORS.md`](TENSORS.md) §4 and [`PLAN.md`](PLAN.md) step 4).

## 4. Scope and non-negotiables

In scope:

* true tensor split for NemoChonk running on **HIP/ROCm**, validated on gfx1201 (3 x R9700, the primary box),
  with the existing cross-arch build check on gfx1100/gfx1151;
* trunk prefill/decode and the separate MTP draft head (including `n_rs_seq > 0` replay/rollback);
* the Q8_K_XL Nano file as the primary model, plus synthetic fixtures / the existing model tests;
* delivery integration into existing blocks after approval (no new block, no renumbering).

Out of scope / refused:

* **No mirroring shortcut** for the recurrent or MoE weights.  The plan splits every large tensor group:
  routed + shared experts, dense FFN, recurrent GDN projections/conv/state/caches, attention Q/K/V/O (as far
  as the single-KV head permits), output LM head.  Tensors that remain replicated are only the small or
  semantically coupled ones enumerated in [`TENSORS.md`](TENSORS.md) §5 (router gate/bias to keep routing
  identical on every device, the 4-head indexer and its mirrored cache required by the Meta indexer ops,
  tiny HC/stream vectors, 1-D norms whose activations are not themselves split).
* No `-sm relaxed-tensor` dependency.
* No model-format/conversion change: the GGUF on disk is the contract; layout handling belongs in the split
  policy + Meta backend.
* No NVIDIA/CUDA, Vulkan, Metal or CPU validation commitment (the arch gate is HIP-guarded like qwen4exp).
* No new delivery block, no new `TODO.md` item, no release/tag/push from this campaign.

## 5. Main risks / decision points

| risk | why it bites | decision / mitigation |
|---|---|---|
| segmented split states through `MUL_MAT` -> `RESHAPE`/`VIEW` | `handle_mul_mat` currently drops segmentation; a device can end up with whole r-blocks instead of the same head subset | Step 1 adds synthetic Meta-plan unit cases first; preserve segments and make unsupported shapes assert loudly instead of silently corrupting |
| split-axis `CONCAT` | q/k/v concat in `build_gdp()` is central to GDN | Step 1 designs segment-list concatenation; validate with synthetic q/k/v shapes and `test-backend-meta-plan` |
| replay `cache_r_l` layout | layout is `[hist_col][channels]`, so the channel segment group repeats per column; current split-state can only express sequential segment runs | Step 3 is a dedicated spike: either add a bounded outer-repeat/group descriptor to the split-state (or a special plan path) or change the NemoChonk replay cache row layout (with cost measured); fallback is an explicit refusal for unsupported `n_rs_seq` depth, never silent wrongness |
| single-KV-head attention | splitting Q/K/V/O by KV group places the whole attention layer on one device; splitting Q by head needs K/V + cache replicated or another decomposition | Step 5 baseline = whole-layer placement (no mirroring, least code), measure its share of prefill/decode; any Q-head-split variant with mirrored K/V/cache is a separate maintainer decision |
| MXFP4 `MUL_MAT_ID` split shapes | routed experts are MXFP4 (block 32), split granularity 128 gives 1280/1408/1408 on 3 devices | verify `MUL_MAT_ID` split path and logits/prefill KLD; check whether a 256/even split option is needed (do not change default arithmetic without a gate) |
| memory fit | Q8_K_XL weights are ~58 GB; 3 x 24 GB is tight, 2 GPUs cannot fit all-VRAM | validate 3-device all-VRAM first; host-expert offload remains a separate path and is not assumed to combine with tensor split |
| delivery closure/hub churn | split policy/Meta changes touch files blocks `0000`/`0012`/`0016` own; a `ggml-backend.h` change triggers hub-header checks | keep changes inside existing blocks and narrow headers where possible; run `check-block-closure.py`, `check-hub-header-churn.py`, `validate-set.sh` at integration time |

## 6. Definition of done (summary; detailed oracles in `PLAN.md`)

1. `test-backend-meta-plan` (and new synthetic NemoChonk shape cases) green on CPU/ROCm.
2. `test-llama-archs -a nemochonk` + the real 3-device `-sm tensor` load pass with no silent mirroring of
   the large groups (a split-state/bytes census proves it).
3. Same-seed greedy text deterministic across repeats and MTP `plain == draft-mtp`; `-sm layer` reference
   recorded; `gate-prefill-logits.sh --device 0,1,2 --sm tensor` within limits; replay/rollback exercised.
4. Delivery integration: existing block amendments only, full `validate-set.sh` / build / gate set / records
   (`WORKLOG.md`, `patches/README.md`, `INVARIANTS.md`, gate evidence), after maintainer approval.
