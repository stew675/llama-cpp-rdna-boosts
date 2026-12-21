# NemoChonk tensor / split-state inventory

Derived from the GGUF metadata and `.weight` shapes of
`/llm/models/NemoChonk/Nano-95B-A7B-Preview/Q8_K_XL/` and from `src/models/nemochonk.cpp`,
`conversion/nemochonk.py`, `src/llama-model.cpp`, `src/llama-memory-recurrent.cpp` and
`src/llama-graph.cpp`.  This is the target split policy for `llm_meta_device_get_split_state()`; step 2 of
[`PLAN.md`](PLAN.md) implements it.  Axis/segment notation follows sections 2-6 of the implementation plan:
`axis` is the tensor dimension being partitioned, `segments` are `(base_width, repeat_count)` runs, and
`granularity` is the minimum block per device in that segment's units.

Constants for Nano: `n_embd = 3072`, `n_head = 16`, `n_embd_head_k = n_embd_head_v = 256`,
`n_head_kv = 1` on attention layers, `ssm_d_state = d = 128`, `ssm_n_group = h = 24`,
`ssm_d_inner = h * 64 = 1536`, `v_head = 64`, `r = 3`, `d_conv = 4`, `d_win = d_conv - 1 = 3`,
`moe_latent = 768`, `n_expert = 512`, `n_expert_used = 10`, `n_expert_shared = 1`.

## 1. Global tensors

| tensor | shape (GGUF) | split | notes |
|---|---|---|---|
| `token_embd.weight` | `[3072, 262144]` BF16 | MIRRORED (existing policy) | `GET_ROWS` needs whole rows; standard all-model policy; ~1.6 GB per device.  Not changed by this campaign unless a separate token-embedding split design is asked for |
| `output.weight` | `[3072, 262144]` BF16 | axis 1 (vocab), generic | logits are vocab-split and the existing tensor-split sampler/all-gather handles them |
| `output_norm.weight` | `[3072]` F32 | MIRRORED (tiny) | activation stream is mirrored; standard policy |
| `hc_head_read.weight` | `[3]` F32 | MIRRORED (tiny) | hyper-connection head mixer |

## 2. Attention layers (8 layers: 3, 7, 12, 17, 23, 28, 33, 36; plus MTP layer 40)

Shape/layout:

* `attn_q.weight` `[3072, 4096]` (16 Q heads x 256)
* `attn_k.weight` `[3072, 256]`; `attn_v.weight` `[3072, 256]` (1 KV head)
* `attn_output.weight` `[4096, 3072]`
* `cache_k_lN` / `cache_v_lN` (runtime KV cache, one KV head)

Baseline split policy (step 4, no large-weight mirroring):

* generic regular-attention granularity computes `n_gqa = n_head / n_head_kv = 16`, so
  `granularity_q = lcm(n_gqa*head_k, blck) = 4096` and `granularity_kv = 256`,
  `granularity_out = 4096`.  That places **one whole attention layer on one device** (rotation spreads
  the 8 layers across devices); Q/K/V/O are not mirrored.  The Meta `handle_flash_attn_ext()` `kv_whole`
  path (already used by gemma4 single-KV-head layers) is the expected support path.
* `attn_q/k/v/output` use the existing fallback partner `attn_output.weight`; their KV cache uses axis 0
  `cache_k/v_lN` with the whole-KV-row granularity.
* **Decision D2 (optional, measured later):** split Q/O by Q head and mirror K/V weights + KV cache so all
  devices run attention in parallel.  This would replicate only the small K/V weights (1.5 MB/layer) and
  KV cache, not the model; it is not in the baseline plan and needs its own decision because it introduces
  replication.  Do not do it silently in step 2.

Indexer (QSA sparse attention; all 8 attention layers):

| tensor | shape | split | notes |
|---|---|---|---|
| `indexer.attn_q_b.weight` | `[3072, 512]` BF16 | MIRRORED | 4 heads x 128; `ggml_lightning_indexer` requires all inputs mirrored |
| `indexer.attn_k.weight` | `[3072, 128]` BF16 | MIRRORED | one key head |
| `indexer.proj.weight` | `[3072, 4]` F32 | MIRRORED | 4 indexer heads |
| `indexer.q_norm.weight/bias` | `[3072]` F32 | MIRRORED | |
| `indexer.k_norm.weight/bias` | `[128]` F32 | MIRRORED | |
| `cache_idx_k_lN` (`cache_idx_v` if present) | runtime indexer cache | MIRRORED | existing `pattern_idx_cache` rule; `INDEXER_SCORE`/`INDEXER_TOPK` handlers assert mirrored |

The top-k mask built by `build_indexer_mask()` is mirrored because both the indexer cache and the score
inputs are mirrored; `FLASH_ATTN_EXT` accepts a mirrored mask (`src[3]`).

## 3. Recurrent GDN / householder layers (32 layers; plus MTP replay paths)

### 3.1 Layer weights

| tensor | shape | layout on disk | split | segments / granularity |
|---|---|---|---|---|
| `attn_q.weight` | `[3072, 3072]` BF16 | `[h][d_state]` (24 x 128) | axis 1 | one segment, granularity 128 (one head) |
| `attn_k.weight` | `[3072, 9216]` BF16 | `[r=3][h][d_state]` (reordered) | axis 1 | segments `{h*d_state = 3072, r = 3}`, granularity 128 |
| `attn_v.weight` | `[3072, 4608]` BF16 | `[r=3][h][v_head]` (64; reordered) | axis 1 | segments `{h*v_head = 1536, r = 3}`, granularity 64 |
| `attn_output.weight` | `[1536, 3072]` BF16 | input = `[h][v_head]` (24 x 64) | axis 0 | one segment, granularity 64 |
| `attn_gate.weight` | `[3072, 1536]` BF16 | output = `[h][v_head]` (24 x 64) | axis 1 | one segment, granularity 64 (do **not** use the generic 128) |
| `ssm_alpha.weight` | `[3072, 24]` BF16 | `[h]` | axis 1 | one segment, granularity 1 |
| `ssm_beta.weight` | `[3072, 72]` BF16 | `[r=3][h]` (reordered) | axis 1 | segments `{h = 24, r = 3}`, granularity 1 |
| `ssm_a.weight` | `[24]` F32 | `[h]` | axis 0 | one segment, granularity 1 |
| `ssm_dt.bias` | `[24]` F32 | `[h]` | axis 0 | one segment, granularity 1 |
| `ssm_conv1d.weight` | `[4, 16896]` F32 | channels `[q: h*d=3072][k: r x 3072][v: r x 1536]` | axis 1 | segments `{3072, 1+r = 4}, {1536, r = 3}`; granularities `{128, 64}` |
| `ssm_norm.weight` | `[1536]` F32 | `[h][v_head]` (24 x 64) | axis 0 | one segment, granularity 64 |

All per-head formulas produce the same head boundary `floor(h * tensor_split_fraction)` because the
segment widths are exactly `h * per_head_width` and the granularities are the per-head width (`128` for q/k,
`64` for v/g/wo/norm, `1` for per-head scalars).  **Do not mix granularities** (e.g. generic 128 for
`attn_gate`): with an unequal `-ts` the number of heads per device can differ between tensors and the
`GATED_DELTA_NET` head asserts fire or values are misaligned.

Required code side:

* `get_tensor_config()` must use `attn_output.weight` (not `ssm_out.weight`) as the partner for
  `ssm_conv1d`, `ssm_alpha`, `ssm_beta`, `ssm_a`, `ssm_dt`, and the recurrent caches.  NemoChonk has no
  `ssm_out.weight`, so the current rule hits the lookup assert.
* `ssm_norm` needs an explicit config entry; the generic policy currently leaves it mirrored, which fails
  when `out` (shape `[1536, n_tokens]`) is split on axis 0.
* `get_split_segments()` and `get_split_granularity()` need a NemoChonk/householder branch for the table
  above (keyed on `arch == LLM_ARCH_NEMOCHONK && hparams.ssm_householder_count != 0 && hparams.is_recr(il)`).

### 3.2 Recurrent caches (non-replay, `n_rs_seq == 0`)

| cache | shape | layout | split | segments / granularity |
|---|---|---|---|---|
| `cache_s_lN` | `[n_embd_s, n_rows]`, `n_embd_s = d*d*h = 393216` | per-head blocks `[h][d][d]` | axis 0 | one segment, granularity `d*d = 16384` (one head) |
| `cache_r_lN` | `[n_embd_r, n_rows]`, `n_embd_r = d_win * channels = 3*16896 = 50688` | `[channel][window=3]` in channel order q/k/v | axis 0 | segments `{h*d*d_win = 3072*3 = 9216, 1+r = 4}, {h*v_head*d_win = 1536*3 = 4608, r = 3}`; granularities `{128*3 = 384, 64*3 = 192}` |

Why `cache_r_l` mirrors the conv-channel segments: `build_conv_state()` reshapes it to
`[d_win=3, channels, n_seqs]`, the split state must map to axis 1 (channels) with the same segment layout as
`ssm_conv1d.weight`, and `qkv_mixed` (after `ggml_transpose`) has the same channel split; then
`ggml_concat(conv_states, qkv_mixed, 0)` concatenates along the non-split time axis and `SSM_CONV` sees
both operands split on the channel axis.  The reshape `[d_win, channels]` layout means the flat segments
above are `channel_width * d_win`, not plain channel widths.

### 3.3 Replay caches (`rs_replay`, `n_rs_seq > 0`, enabled by `draft-mtp`)

`llama_memory_recurrent` allocates (`n_pend = n_rs_seq + 1`, `n_steps = r = 3`,
`n_pend_gdn = n_pend * 3`):

| cache | shape | graph reshape / layout | split rule |
|---|---|---|---|
| `cache_s_lN` | same `[n_embd_s, n_rows]` | `[d, d, h]` per row | as non-replay: axis 0, granularity `d*d` |
| `cache_spk_lN` | `[n_k * n_pend_gdn, n_rows]`, `n_k = d*h = 3072` | `[S_k=128, H=24, n_pend, rows]` => `[pend][h][d]` | axis 0: segments `{h*d = 3072, n_pend}`, granularity 128 |
| `cache_spv_lN` | `[n_v * n_pend_gdn, n_rows]`, `n_v = d*h = 3072` (v is 128-padded!) | `[S_v=128, H=24, n_pend, rows]` | axis 0: segments `{h*d = 3072, n_pend}`, granularity 128 |
| `cache_spgb_lN` | `[n_gb * 2 * n_pend_gdn, n_rows]`, `n_gb = h = 24` | `[1, H=24, 2*n_pend, rows]` | axis 0: segments `{h = 24, 2*n_pend}`, granularity 1 |
| `cache_r_lN` | `[n_ch*(d_win + n_pend), n_rows]` | `build_conv_state_replay`: `reshape_3d(hist_rows, channels, n_hist, n_seqs)` with `n_hist = d_win + n_pend`; flat order is `[hist_col][channel]` | **decision D1**, see below |

The graph `GATED_DELTA_NET` replay view expects `src[6..8]` (pend k/v/gb) split on axis 1 (head axis) and
`src[9]` (`n_rep`) mirrored; the pending-cache segment rules above must map through `reshape_4d`/`view`
into those axes.  Add explicit Meta-plan cases for `src[6..9]`.

**Decision D1 -- replay `cache_r_l` repeated group.**  Its flat layout is
`[hist_col][channel]`, where each `hist_col` is the channel sequence
`q(h*d) + k(r*h*d) + v(r*h*v)`, i.e. the channel segment group repeats `n_hist` times.  The current
`ggml_backend_meta_split_state` can only describe sequential segment runs `(ne_s, nr_s)`, not one segment
group repeated `n_hist` times with interleaved device slices, and `n_hist = d_win + n_rs_seq + 1` is
variable (`n_rs_seq` can be up to 15 in the rollback sweep), so listing `2*n_hist` segments exceeds the
16-segment limit.  Two candidate solutions for step 3, in preference order:

1. **Extend the split-state description** with a bounded outer-repeat/group descriptor for this layout
   (or a dedicated meta plan path keyed by a new split-state kind).  Touches `ggml-backend.h` (hub header
   churn check) + every consumer of `n_segments`/`nr` (`split_plan`, segmented set/get, all-gather, cache);
   must stay ABI-safe and keep existing layouts byte-identical.
2. **Give the NemoChonk replay conv cache a channel-major row layout** (`[channel][hist_col]`), so its
   flat segments become `{h*d*d_win?}` (with `n_hist` inner, i.e. channel-group blocks `h*d*n_hist` repeated
   `1+r` and `h*v_head*n_hist` repeated `r`, two segments).  This requires a graph-side transpose/copy in
   `build_conv_state_replay` or a NemoChonk-specific state layout, and its copy/performance cost must be
   measured.

If neither is accepted during the spike, the safe interim is to refuse replay (`n_rs_seq > 0`) on NemoChonk
tensor split with an explicit error, while trunk tensor split (n_rs_seq == 0) ships independently; never let
the replay cache silently flatten to a wrong single-segment split.

## 4. FFN / MoE tensors

| tensor | shape | split | notes |
|---|---|---|---|
| dense `ffn_up.weight` | `[3072, 12288]` BF16 (layers 0, 1, 38, 39) | axis 1, generic FFN | pairs with `ffn_down.weight` |
| dense `ffn_down.weight` | `[12288, 3072]` BF16 | axis 0, generic FFN | |
| `ffn_up_exps.weight` | `[768, 4096, 512]` MXFP4 | axis 1, generic FFN | column-parallel over expert FFN; replicated input is latent 768 |
| `ffn_down_exps.weight` | `[4096, 768, 512]` MXFP4 | axis 0, generic FFN | row-parallel; output partial reduced to latent |
| `ffn_up_shexp.weight` | `[3072, 4096]` BF16 | axis 1 | **currently MIRRORED by default; add NemoChonk branch** (partner `ffn_down_shexp.weight`) |
| `ffn_down_shexp.weight` | `[4096, 3072]` BF16 | axis 0 | same branch |
| `ffn_gate_inp.weight` | `[3072, 512]` F32 | MIRRORED | router must compute identical top-k on every device |
| `ffn_exp_probs_b.bias` | `[512]` F32 | MIRRORED | router bias |
| `ffn_latent_down.weight` | `[3072, 768]` BF16 | MIRRORED (for now) | latent dimension is the expert input; splitting it would require splitting the MoE inner dim across devices (`MUL_MAT_ID` input split + reduction), out of scope |
| `ffn_latent_up.weight` | `[768, 3072]` BF16 | MIRRORED (for now) | same coupling; total ~260 MB replicated |
| `ffn_routed_norm.weight` | `[768]` F32 | MIRRORED (tiny) | latent is replicated after the expert down all-reduce |
| `ffn_pre_exp_norm.weight` | `[3072]` F32 | MIRRORED (tiny) | normalizes the mirrored stream |
| `ffn_up_shexp`/`ffn_down_shexp` granularity | | generic FFN block granularity (`blck_size_perf = lcm(blck,128)`) | 4096 -> 1280/1280/1408 on 3 devices; same as existing MoE FFN split behavior |

MXFP4 routed experts use block size 32; verify `MUL_MAT_ID` split arms with these shapes under
`test-backend-ops -o MUL_MAT_ID` / `test-backend-ops` model path and the NemoChonk model text/KLD.

## 5. Hyper-connection, norms and MTP head tensors

These are small or semantically required to be full on every device; they are the exhaustive list of
replicated tensors (no large weight is in this list except `token_embd` as noted in §1):

| tensor | shape | policy | reason |
|---|---|---|---|
| `hc_attn_read/write/mix`, `hc_ffn_read/write/mix`, `hc_moe_read` | `[3]`, `[3,3]` F32 | MIRRORED | tiny stream mixers; no split benefit |
| `attn_norm.weight`, `ffn_norm.weight` | `[3072]` F32 | MIRRORED | activation streams are mirrored at this point; tiny |
| `blk.N.nextn.eh_proj.weight` | `[6144, 3072]` BF16 | MIRRORED | draft head projection; `ggml_concat(e,h,0)` inputs are mirrored |
| `blk.N.nextn.enorm/hnorm/shared_head_norm` | `[3072]` F32 | MIRRORED | tiny norms |
| MTP `output.weight` / `token_embd` | as trunk | same policy as trunk | draft model uses the same arch gate and split policy |

MTP draft context: `get_memory_layers()` for NEMOCHONK sets the draft context to the MTP block alone
(attention + indexer, no recurrent layer).  It still has MoE/attention tensors and uses the same split
policy; verify the separate `mtp-NemoChonk-*.gguf` loads under the same `-sm tensor` model params and that
its `n_rs_seq` target replay path follows §3.3.

## 6. Tensor names that currently hit the wrong generic path

* `ssm_conv1d.weight`, `ssm_alpha.weight`, `ssm_beta.weight`, `ssm_a.weight`, `ssm_dt.bias`,
  `cache_r_lN`, `cache_s_lN`, `cache_spk_lN`, `cache_spv_lN`, `cache_spgb_lN`: generic
  `get_tensor_config_impl(..., "ssm_out.weight")` asserts because NemoChonk has no `ssm_out.weight`.
* `ssm_norm.weight`: no regex rule; currently falls through to MIRRORED (`everything else`).
* `ffn_up_shexp.weight` / `ffn_down_shexp.weight`: only handled for `is_dsv4 || is_glm5_next`; NemoChonk
  falls through to MIRRORED.
* `pattern_attn_gate_weight`: generic recurrent granularity is `lcm(blck,128)` (128), but NemoChonk's
  `attn_gate.weight` width is `h*64=1536`; use 64 to keep the head boundary aligned with `wo`/state.
* `pattern_q_weight`/`pattern_kv_weight` inside recurrent layers: the generic recurrent branch does not
  match them in `get_split_granularity()` (they fall to the `{1}` default), so they currently split on
  arbitrary 1-element boundaries; NemoChonk needs explicit q/k/v granularity entries.
* `cache_r_lN` / `cache_s_lN` generic `n_conv_ch = 2*h*d + ssm_d_inner` = 7680 is wrong for NemoChonk
  (channels = 16896); never use the generic r-cache granularity/path for NemoChonk.
