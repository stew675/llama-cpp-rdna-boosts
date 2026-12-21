# Implementation plan -- true `-sm tensor` support for NemoChonk

Read [`README.md`](README.md) first (scope, non-negotiables, risks) and [`TENSORS.md`](TENSORS.md) for the
exact tensor/layout/split map.  This plan deliberately does **not** have a "mirror the expensive tensors"
phase; the split-state policy is implemented correctly before the model is declared supported.

All implementation work is expected in a scratch/amendment chain on top of the current delivery base
(`6a72ead81`, tree `04d551ac`) using the normal delivery workflow: one long-lived build path
(`~/bin/build-llama-rocm`, `build-rocm`), scratch states via `scripts/scratch-tree.sh`, no new delivery
block, no push/tag/release, and no changes to `patches/` until the maintainer approves the promotion
step.

Primary test model:
`/llm/models/NemoChonk/Nano-95B-A7B-Preview/Q8_K_XL/NemoChonk-Nano-95B-A7B-Preview-UD-Q8_K_XL-00001-of-00002.gguf`
(plus `mtp-NemoChonk-Nano-95B-A7B-Preview-Q8_0.gguf` and `mmproj-F16.gguf` where relevant).
Primary target box: 3 x R9700 (gfx1201, ROCm 10.2), `HIP_VISIBLE_DEVICES=0,1,2`.

---

## Step 0 -- Reproduce, record the baseline, and build the instruments

**Goal**: make the current failure and the layer-split reference reproducible, and make "no large tensor is
mirrored" measurable before touching code.

1. Record the current refusal (already reproduced 2026-12-21):
   ```bash
   HIP_VISIBLE_DEVICES=0,1,2 ~/llama.cpp/build-rocm/bin/llama-cli \
     -m /llm/models/NemoChonk/Nano-95B-A7B-Preview/Q8_K_XL/NemoChonk-Nano-95B-A7B-Preview-UD-Q8_K_XL-00001-of-00002.gguf \
     -ngl 99 -sm tensor -mg 0 -p "The capital of France is" -n 4 \
     --seed 42 --temp 0 --no-display-prompt --single-turn
   # expect: LLAMA_SPLIT_MODE_TENSOR not implemented for architecture 'nemochonk'
   ```
2. Record the working layer-split reference on the current build:
   * 3-GPU `-sm layer` greedy text (the campaign's baseline anchor is `48a3f7167b7e` from r580's records)
     and load/VRAM numbers;
   * 3-GPU `-sm layer` + `--spec-type draft-mtp` with the separate MTP GGUF (the working MTP path and the
     replay/`n_rs_seq` entry point);
   * 1-GPU `-sm none` reference text/logits for KLD-point setup.
3. Add a campaign-only inventory/census tool under `wip/nemochonk-tensor-split/tools/` (not delivery
   code): parse the GGUF metadata/tensor list and report the expected split per tensor from
   [`TENSORS.md`](TENSORS.md).  Also add a temporary (non-committed-to-patches) split-bytes census in the
   Meta model loader or a `-lv 4` diagnostic for development: for every weight tensor print
   `name type shape axis segments ne_per_dev` so we can assert that no large tensor group is `MIRRORED`
   and that head extents match across `wq/wk/wv/wg/wo/conv/cache`.
4. Add a `tests/test-backend-meta-plan.cpp` (or a campaign-side unit test first) fixture builder for
   NemoChonk shapes: `n_embd=3072`, `d_state=128`, `h=24`, `r=3`, `v=64`, `channels=16896`, `n_tokens=1/16`,
   2 and 3 devices.  The fixture must be able to compare single-device vs Meta split values, not only check
   that no abort fired.

**Exit criteria**: baseline layer-split text and MTP behaviour recorded; the refusal reproduced; inventory
tool lists every tensor in [`TENSORS.md`](TENSORS.md); a fixture exists that can fail a wrong split.

---

## Step 1 -- Meta backend: segmented split states through the whole graph

Files: `ggml/src/ggml-backend-meta.cpp`, `ggml/include/ggml-backend.h` only if a split-state descriptor
extension is chosen, `tests/test-backend-meta-plan.cpp`.

This step is the highest-risk part.  Do it with synthetic tests before loading the 58 GB model.

### 1.1 Preserve segments through `MUL_MAT` / `MUL_MAT_ID`

Current `handle_mul_mat()` has:

```cpp
if (src_ss[0].axis == GGML_BACKEND_SPLIT_AXIS_1 && src_ss[1].axis == GGML_BACKEND_SPLIT_AXIS_MIRRORED) {
    ggml_backend_meta_split_state ret = src_ss[0];
    ret.axis = GGML_BACKEND_SPLIT_AXIS_0;
    ret.nr[0] = 1;
    ret.n_segments = 1;
    return ret;
}
```

That is wrong for a segmented weight such as `wk` (`segments = {{3072, 3}}`): it keeps one segment's
per-device extent but drops the repeat count/structure, and the post-switch ratio recomputation then
produces a contiguous flat slice (device 0 gets one `r` block, not the same head subset in every `r` block).

Required:

* map axis 1 -> axis 0 while keeping the weight's segment structure and granularity-derived `ne` shares;
  output columns are ordered exactly as the weight columns, so `segments` / `nr` carry over unchanged;
* update the post-switch ratio loop (`if (split_state.axis >= 0 ...)` in `calculate_split_state()`) so it
  does not overwrite a segmented result with a single-segment ratio; handle both `MUL_MAT` (mirrored
  activation) and `MUL_MAT_ID` (router-selected expert weights) paths;
* make `handle_mul_mat()` fail loudly when two segmented operands have incompatible layouts instead of
  falling through to a flat ratio;
* test: `wk` segmented weight `[768, 9216]` x mirrored `[768, T]` -> output `[9216, T]` split on axis 0 with
  per-device head slices identical across all three `r` blocks; `wv`, `beta`, `ssm_conv1d` shapes too;
  2 and 3 devices; verify extracted per-device values against the full single-device result.

### 1.2 Split-axis `CONCAT` (`GGML_OP_CONCAT`)

`build_gdp()` does `ggml_concat(ctx, mm(wq,x), mm(wk,x), 0)` then `ggml_concat(ctx, qkv, mm(wv,x), 0)`,
and `build_conv_state()` concatenates along axis 0 after transposing `qkv_mixed`.

Implement `handle_concat()` for a concatenation along the split axis:

* require all split operands to be on the same axis (the concat axis) and with compatible per-device head
  extents (the same `ne` boundaries per device for every source) -- and the concat axis to have no
  incompatible segment boundary mismatch; if inputs carry different segment runs, merge adjacent runs of
  equal base width the way the q/k/v channel layout wants
  (`wq {3072,1}` + `wk {3072,3}` + `wv {1536,3}` -> `{{3072,4},{1536,3}}`);
* output split state = concatenated segment run list; per-device output extent is the sum of its slices;
* keep the existing path for mirrored + split operands and for concat along a non-split axis; do not weaken
  the current `handle_generic` inconsistency abort;
* tests: q/k/v concat with segmented inputs on 2/3 devices; concat of conv states + transposed qkv along
  the time axis (split axis is channels axis 1, concat axis 0); verify values against single-device.

### 1.3 Reshape / view / transpose / pad propagation of segmented states

Audit and extend for segmented states:

* `handle_reshape()`: map segmented axis-0 states through
  `[channels] -> [d, h, t*r, s]` (q/k/v head axis) and through
  `[h, r, n_tokens] -> [1, h, t*r, s]` (g/beta), keeping per-device head slices; handle the
  `n_segments != 1` paths currently asserted away in `handle_reshape()`/`handle_permute()`/`handle_transpose()`;
* `handle_view()`: `part()` views in `build_gdp()` slice `mixed` with `ggml_view_4d(width, h, steps,
  n_tokens, ...)` and an element offset; map the split channel axis of the conv output to the view's head
  axis (use/extend `ggml_backend_meta_view_slab_dim`) and ensure the view offset is within each device's
  slice (per-head offsets must not skip across devices); handle the `out = ggml_view_3d(...)` slicing of
  the first `v=64` values of each `d=128` state row in `build_gdp()` and the replay pending views;
* `handle_transpose()`: `qkv_mixed = ggml_transpose(qkv_mixed)` in non-replay `build_conv_state()` moves
  axis 0 -> axis 1; allow segmented state transpose (currently asserts `n_segments == 1 || nr[0] == 1`);
* `handle_pad()`: verify the NemoChonk pads (q/k `pad_ext` on a non-split dim, g `pad` on a non-split
  dim, v `pad` dim 0 from 64 to 128 when split is head axis) are accepted; a pad on the split axis must
  keep the zero-padding assert;
* `handle_ssm_conv()` / `handle_gated_delta_net()`: verify the `conv_input`/weight axis alignment and the
  q/k/v/g/beta axis-1 head split + state axis mapping after the above; add an explicit assertion/test for
  the padded-v and `ssm_norm` chain;
* `handle_cpy` / `build_rs` paths: verify `ggml_get_rows`/`ggml_cpy`/`reshape`/`view` of `cache_s_l` and
  `cache_r_l` carry segmented split states and do not assert on `n_segments`; add tests for state gather
  and store.

**Exit criteria for Step 1**: synthetic Meta-plan fixture passes single-device vs 2/3-device values for
q/k/v/g/beta/conv/conv-state/state/norm forward and backward-shape cases; no new `GGML_ABORT` on the
NemoChonk graph shapes; all existing `test-backend-meta-plan` tests still pass.

---

## Step 2 -- Arch gate and NemoChonk split-state policy (trunk, `n_rs_seq == 0`)

Files: `src/llama-arch.cpp`, `src/llama-model.cpp`, `src/models/nemochonk.cpp` (only if a graph shape
needs a split-aware fix), plus the unit fixture.

### 2.1 Architecture gate

* `src/llama-arch.cpp` `llm_arch_supports_sm_tensor()`: move `LLM_ARCH_NEMOCHONK` from the deny list to
  the allowed side, HIP-guarded like `LLM_ARCH_QWEN4EXP`:
  ```cpp
  case LLM_ARCH_NEMOCHONK:
  #ifdef GGML_USE_HIP
      return true;
  #else
      return false; // delivery validated on ROCm/HIP only
  #endif
  ```
  Keep `-sm relaxed-tensor` refusing it (it is not an amax arch and is not part of this campaign).
* Confirm `llm_arch_supports_sm_tensor` is used consistently for the draft model too.

### 2.2 Split-state policy

In `src/llama-model.cpp`, `llama_meta_device_get_split_state()` / `get_tensor_config()` /
`get_split_segments()` / `get_split_granularity()`:

* add a NemoChonk/householder branch keyed on `arch == LLM_ARCH_NEMOCHONK` (and `hparams.is_recr(il)` /
  tensor-name catalog for weights and runtime caches), implementing every row of
  [`TENSORS.md`](TENSORS.md) §§2-4:
  * fallback partner `attn_output.weight` for `ssm_conv1d`, `ssm_alpha`, `ssm_beta`, `ssm_a`, `ssm_dt`,
    recurrent caches (`cache_r_l`, `cache_s_l`, replay caches); no `ssm_out.weight` lookup on NemoChonk;
  * q/k/v/g/wo/alpha/beta/a/dt/conv/norm split axes, segments and granularities exactly as tabulated;
  * non-replay `cache_r_l` segmented channel layout (multiplied by `d_win = 3`), `cache_s_l` head blocks;
  * attention layers: keep the existing single-KV-head whole-layer placement baseline (no large mirroring);
    verify `handle_flash_attn_ext`'s `kv_whole` path with `n_head_kv=1` (gemma4 precedent);
  * `ffn_up_shexp` / `ffn_down_shexp` split with the FFN partner fallback;
  * leave router gate/bias, indexer tensors/cache, latent down/up, HC, norms, and `token_embd` as the
    explicit small/semantic replicas listed in [`TENSORS.md`](TENSORS.md) §5.
* factor the rules so they do not change any other architecture's `get_split_segments()` /
  `get_split_granularity()` results; run the existing Meta-plan tests and a qwen4exp/gemma4 tensor-split
  smoke to prove no regression.
* check `get_tensor_config_impl()`'s rotation logic for NemoChonk: attention/QKV/cache layers must share
  the same per-layer rotation, and recurrent caches/layers must rotate consistently with their weights.
  `get_il_eff()` counts prior recurrent vs non-recurrent layers; NemoChonk has 8 non-recurrent and 32
  recurrent layers, so document the expected device assignment for the 8 attention layers and check it
  in the split census.

### 2.3 Load and run the trunk tensor split

* Build the set with `~/bin/build-llama-rocm` (in the scratch tree), run a 3-device load with
  `-sm tensor -ngl 99 -fa on -c 4096 -n 4`, and inspect the split census: no `MIRRORED` on any large
  tensor (`ffn_*exps`, `ffn_up/down`, `ffn_up_shexp/down_shexp`, `attn_q/k/v/output`, recurrent
  weights/conv/cache/state, `output.weight`); per-device extents match across the q/k/v/g/beta/state
  group; all 3 devices hold nonzero slices for recurrent/MoE layers (the 8 attention layers may land
  whole on one device by rotation -- record the per-device byte balance).
* Compare same-seed greedy text against the 1-GPU/layer reference where arithmetic permits; run
  `test-llama-archs -a nemochonk` with split devices if the harness accepts it; record any logit
  differences as expected all-reduce/tiling order changes, not as silent corruption.
* If an assertion surfaces in `handle_*` for a shape not covered in Step 1, add the synthetic case first,
  fix the handler, then retry the model load.  Do not special-case the model in the backend without a
  general split-state rule.

**Exit criteria for Step 2**: trunk NemoChonk loads and generates on 3 devices `-sm tensor` with
`n_rs_seq == 0`, no large tensor mirrored, split census/bytes balanced as expected, deterministic repeats.

---

## Step 3 -- Replay / MTP draft (`n_rs_seq > 0`) and decision D1

Files: `ggml/src/ggml-backend-meta.cpp` (depending on D1), `ggml/include/ggml-backend.h` (only if D1
extends the descriptor), `src/llama-model.cpp`, `src/models/delta-net-base.cpp` /
`src/llama-memory-recurrent.cpp` (if D1 chooses the layout option).

1. Implement the three pending-cache split rules from [`TENSORS.md`](TENSORS.md) §3.3
   (`cache_spk_l`, `cache_spv_l`, `cache_spgb_l`): segments/granularities and mapping through
   `reshape_4d`/views into `GATED_DELTA_NET` replay `src[6..8]` axis-1 head splits; `src[9]` pointer stays
   mirrored.  Verify `cache_s_l` still resolves and `GATED_DELTA_NET` replay assertions pass.
2. Run the **decision D1 spike** for replay `cache_r_l`:
   * Option A (preferred if acceptable): extend the split-state descriptor/plan with a bounded
     outer-repeat group (or a dedicated descriptor kind for `[hist_col][channel]`), update all consumers
     (`split_plan`, segmented set/get, all-gather, cache key/hash), keeping existing layouts byte-identical;
     run `check-hub-header-churn.py`/`check-block-closure.py` early.
   * Option B: give NemoChonk's replay conv cache a channel-major layout (`[channel][hist_col]`), or copy
     through a transposed view in `build_conv_state_replay()`; measure the per-layer per-ubatch copy cost
     and confirm it does not perturb the decode/prefill numbers beyond the recorded tolerance.
   * If neither is accepted, add an explicit load/context refusal for NemoChonk tensor split with
     `n_rs_seq > 0` naming the reason, and keep trunk support shipping independently.  Do not silently
     flatten the split state.
3. Enable `cparams.rs_replay` for NemoChonk tensor split only after the selected D1 option is green;
   test:
   * `--spec-type draft-mtp` with the separate `mtp-NemoChonk-*.gguf` on 3 devices `-sm tensor`, multiple
     `--spec-draft-n-max` values including the default and a larger value that exercises `n_hist` growth;
   * forced replay via `GGML_FORCE_N_RS_SEQ` (if available in the tree) for a deterministic rollback arm;
   * `cache_r`/`cache_s`/`cache_spk`/`cache_spv`/`cache_spgb` census and `GATED_DELTA_NET` no-assert;
   * same-seed text with `--spec-type none` vs `draft-mtp` (the draft must not change target text),
     acceptance counts recorded, and replay on/off text parity where expected.

**Exit criteria for Step 3**: MTP/replay works on 3-device tensor split with the chosen D1 solution, or
explicitly refuses `n_rs_seq > 0` with a clean message and trunk remains fully supported; no stale
`cache_r`/pending layout or silent single-segment fallback.

---

## Step 4 -- Attention single-KV path validation and optional performance decision

1. Exercise the 8 attention layers under 3-device `-sm tensor` with the whole-layer placement baseline:
   * verify `FLASH_ATTN_EXT` `kv_whole` accepts q/kv whole on the same device (per layer rotation), the
     top-k mask from `build_indexer_mask()` is mirrored and accepted, and `wo`'s axis-0 split + reduction
     produces the correct mirrored stream update;
   * check the QSA/indexer outputs are identical to the layer-split reference within the expected
     arithmetic tolerance; run the existing `gate-qsa-multiseq-purity.sh` if its point can be adapted to
     NemoChonk (or a campaign local arm with an uploaded-mask control).
2. Measure the attention share of prefill/decode with whole-layer placement (per-device busy/idle ratio,
   prefill/decode t/s against `-sm layer`).  If it is a material loss, open **decision D2** with the
   maintainer: Q/O split by Q head with K/V weights and KV cache replicated (small replication, all
   devices active) vs retaining whole-layer placement.  D2 is not part of the baseline implementation and
   must not silently introduce mirrored K/V.
3. Check the MTP draft context's attention path (one attention layer) under the same policy.

**Exit criteria for Step 4**: attention path proven correct and measured; D2 either declined with the
measurement recorded or implemented under an explicit decision; no large tensor mirrored.

---

## Step 5 -- Full validation set and performance record

Run on the 3-device gfx1201 box with the Q8_K_XL Nano file (and the MTP draft where applicable):

1. **Correctness / coherence**
   * same-seed greedy text on 3-device `-sm tensor` repeated (>=3 fresh processes deterministic), with
     the layer-split anchor recorded; compare to 1-GPU `-sm none` / `-sm layer` and record expected
     all-reduce differences rather than hiding them;
   * `gate-prefill-logits.sh` on a NemoChonk point with `--device 0,1,2 --sm tensor` and the same-kernel
     `-ub 256` control (limits 0.005 / 98 %; base recorded from the known-good reference);
   * MTP: `plain == draft-mtp` target text on the tensor arm, acceptance axes, rollback/replay arms;
   * `test-backend-meta-plan` all cases (CPU Meta + single/2/3 devices where supported);
   * `test-llama-archs -a nemochonk` (synthetic fixture + real context if supported);
   * `test-backend-ops -o MUL_MAT_ID` (MXFP4 expert split) and `MUL_MAT` on the touched weight types,
     plus `FLASH_ATTN_EXT` for the single-KV-head shape if the harness covers it;
   * `check-gpu-faults.sh` clean; `check-shlib-symbols.sh`; `check-gen-docs.sh` if any CLI/help text moves.
2. **Memory / split non-vacuity**
   * split-bytes census: every large tensor group has per-device bytes summing to the full tensor and no
     `MIRRORED`; record per-device total bytes and VRAM used;
   * 3-device all-VRAM load succeeds (Q8_K_XL ~58 GB total; note whether `-c` / KV / compute buffers fit
     with headroom); document any context/flag required (`-fa`, `-lm`, etc.);
   * confirm `-sm layer` reference still works and no default/other-arch behaviour changed (qwen4exp,
     27B, 4B smoke).
3. **Performance record**
   * `llama-bench` / CLI prefill + decode at the validated context on 3-device `-sm tensor` vs
     `-sm layer`; prompt-processing and token-generation rates, MTP acceptance; record the shape, flags,
     `ROCBLAS_USE_HIPBLASLT=0` pin where fresh-process comparisons are used, and any idle-box requirement.
   * This campaign's goal is functional true tensor split first; do not claim a performance win until the
     numbers are recorded and compared on the same box/shape.
4. **Cross-arch hygiene**
   * gfx1100 (`fingon`) and gfx1151 (`halo`) build the all target; run the existing 4B/9B coherence smokes
     and any Meta-plan tests available there; NemoChonk tensor split validation is gfx1201-primary, other
     arches are build/no-regression (same policy as other delivery arch gates).

**Exit criteria for Step 5**: every oracle above green/recorded, no GPU faults, no negative/undocumented
large-tensor mirroring, and the model has a recorded 3-device tensor-split reference and performance row.

---

## Step 6 -- Delivery integration (only after maintainer approval)

Do **not** touch `patches/`, `release.json`, `TODO.md`, tags or the fork until the plan above is green and
the maintainer approves promotion.

Then:

1. Identify block ownership of every changed file/hunk with the current delivery chain and amend the
   existing blocks (no new block, no renumbering):
   * `src/llama-arch.cpp` gate and `src/llama-model.cpp` split-state policy are owned by the loader/graph
     block (`0012`); `ggml/src/ggml-backend-meta.cpp` split-state/plan changes are owned by the interface/
     Meta block (`0000`) and/or Meta graph block (`0016`); final placement follows the block-closure
     checker and the existing file ownership, not a new block.
2. Regenerate patches (`scripts/make-patches.sh` / `scripts/make-release.sh`) from the canonical
   chain, never hand-edit committed patches.
3. Run the delivery checks:
   * `scripts/validate-set.sh` (strict apply, tree match, closure, rung reconciliation, credit);
   * `scripts/check-block-closure.py`, `scripts/check-hub-header-churn.py`,
     `scripts/check-shlib-symbols.sh`, `scripts/check-gen-docs.sh` as applicable;
   * `scripts/gate-evidence.sh record` for each gate pass on the final tree;
   * full cross-arch build/test sweeps required by `MANIFESTS.md` for the touched blocks.
4. Records: new dated `WORKLOG.md` entry (real date, next sequence), `patches/README.md` block notes,
   `INVARIANTS.md` entries for any engineering fact/invariant learned (e.g. split-state layout rules,
   replay cache descriptor limits), `CONTRIBUTORS.md` only if an external contribution/PR is incorporated,
   and `wip/CAMPAIGNS.md` status update.  Do not add a `TODO` item without asking the maintainer first.
5. Final state: delivery tree clean, patches/release regenerated, fork refresh/tag/release only on the
   maintainer's instruction.

---

## Gate matrix to run before promotion

| what | oracle / command | pass condition |
|---|---|---|
| Meta split-state unit cases | `tests/test-backend-meta-plan` (plus new NemoChonk shape cases) | all pass on CPU Meta and the built backend; single-device vs 2/3-device values agree |
| synthetic NemoChonk graph | `test-llama-archs -a nemochonk` (real fixture/context as supported) | context reserve/graph build passes; decode/prefill produces finite logits |
| model load / split non-vacuity | 3-device `-sm tensor -ngl 99` + census | loads, all large tensors split, no `MIRRORED` in the large groups |
| greedy coherence | 3-device `-sm tensor`, repeats; `-sm layer` reference; 1-GPU reference | deterministic repeats; layer/reference text recorded; no unexplained divergence |
| prefill logits | `scripts/gate-prefill-logits.sh --device 0,1,2 --sm tensor` (+ `-ub 256` control) | mean KLD <= 0.005, same-top-p >= 98 % |
| MTP / replay | `draft-mtp` with `mtp-*.gguf`, multiple `n_max`, forced rollback arm | plain target text == draft-mtp target text; replay caches split; no assert; acceptance recorded |
| attention/QSA | whole-layer attention arm + indexer mask checks; `gate-qsa-multiseq-purity.sh` if applicable | attention values match reference; mask/derived visibility unaffected |
| MoE MXFP4 split | `test-backend-ops -o MUL_MAT_ID` + model text/KLD | split expert path correct; no fallback/abort |
| backend/shlib/docs | `check-shlib-symbols.sh`, `check-gen-docs.sh` (if touched), `check-gpu-faults.sh` | clean |
| cross-arch hygiene | gfx1100/gfx1151 builds + existing smokes | build rc 0; no default regression on existing models |
| delivery set | `scripts/validate-set.sh`, closure/header/credit checks after patch amendment | PASS |

## Do-not list

* Do not add a mirroring shortcut for recurrent/MoE/attention weights, even temporarily in the delivered
  tree (a private scratch experiment is allowed only if labelled as such; it is not the plan).
* Do not use `-sm relaxed-tensor` as a bypass; do not add NemoChonk to the amax allow-list.
* Do not change the GGUF/conversion to reorder weights for the splitter; the on-disk layouts are fixed.
* Do not alter other architectures' split policies/granularities; guard NemoChonk changes by arch/name and
  prove existing Meta-plan/qwen4exp/gemma4 tests unchanged.
* Do not weaken Meta splitter assertions to make an inconsistent layout pass; add a synthetic test and fix
  the state propagation, or fail loudly with a named unsupported case.
* Do not touch `patches/`, `release.json`, `TODO.md`, tags or the fork before maintainer approval.

## Records

Campaign directory: `wip/nemochonk-tensor-split/` (`README.md`, `PLAN.md`, `TENSORS.md`).  Opened
2026-12-21; recorded in `wip/CAMPAIGNS.md` and `WORKLOG.md` 261221.007.
