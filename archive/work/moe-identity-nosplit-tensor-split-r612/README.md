# moe-identity-nosplit-tensor-split — extend scheduler no-split to `-sm tensor`

**Status: ARCHIVED — PROMOTED in r612 (2026-12-23).**  See `RESOLUTION.md`; folded into existing blocks `0012` + `0016` + `0019`, no new block/TODO.  Follow-up to contributor PR `#612` (`@zhq445078388`), which implements the scheduler
identity no-split elision for **`-sm layer` only** (`GGML_SCHED_MOE_IDENTITY_NOSPLIT`).

## Why this campaign exists

PR `#612` adds the scheduler elision and the safety fallback:

- `ggml_backend_i::moe_cache_identity_nosplit` (appended, NULL for other backends),
- `sched_moe_identity_nosplit()`, `ns_src` / `sched_moe_nosplit_push()` and
  `sched_moe_nosplit_prepare()` in `ggml/src/ggml-backend.cpp`,
- `moe_cache_nosplit_ok()` and the host-master lookup / raw-host-lane guards in
  `ggml/src/ggml-cuda/moe-expert-cache.cu`,
- the last-resort per-op staging in `ggml/src/ggml-cuda/mm.cu`, plus the fusion stand-down
  (`moe_cache_fusion_serve` returning `MOE_CACHE_SERVE_MIXED`) and the CUDA-graph compatibility
  checks.

It is deliberately **inert under `-sm tensor`**:

1. the Meta backend's `moe_cache_identity_nosplit` hook is `nullptr`;
2. `moe_cache_nosplit_ok()` rejects every tensor-split geometry by construction
   (`t.split_axis < 0 && t.n_slices == 0 && t.src_off == 0 && t.host_pitch == 0 &&
   t.host_bytes == t.expert_bytes && t.expert_bytes == weight->nb[2]`);
3. the scheduler collapse leaves `node->src[0]` as the host master, which works for a single CUDA
   backend but not for the Meta backend, whose child graphs need per-device slice tensors
   (`simple_tensor`) derived from the split input copy (`weight_cpy`) and the tensor-split state.

The layer-split result is worth preserving and extending: on this box (`gfx1201`, ROCm 10.2) the
layered arm collapsed decode graphs from 43 splits to 3/4 (`120` uncopied routed host weights) and
measured +7.2 % TG on Qwen3.6-35B-A3B UD-Q4_K_M, +24 % TG (with MTP) on Qwen4-35B-A3B Q4_K_M, and
+11 % TG (with MTP) on Flash-Next STEW675-IQ4_NL, all with identical greedy text.

## What tensor split already does (the boundary of the opportunity)

Measured on `Qwen3.8/Flash-Next/STEW675-IQ4_NL/Qwen3.8-Flash-Next-MTP4-IQ4_NL-00001-of-00002.gguf`,
3 × R9700 (`HIP_VISIBLE_DEVICES=0,1,2`), `-sm tensor -ncmoe 47 -lme auto --load-mode mmap
--lazy-mode on --lazy-size 2048 -fa on -ctk q8_0 -ctv q8_0 -c 4096 -b 2048 -ub 512`,
pins `MOE_EXPERT_HEATMAP=load ROCBLAS_USE_HIPBLASLT=0`:

- host-expert set **61,100 MiB**, arena **100.0 % residency**; all 423 device tables
  (`141 × 3` devices) log `FULLY RESIDENT ... identity fast path ON`;
- the cache already skips the per-op upload for fully-resident tables through the Meta
  delegation (`takeover=57`, `h=1.0000`, `fills=216576`);
- the reserve/decode graph still reports **splits = 141 / 49**, and the Meta backend pays
  per-split graph/launch overhead across all devices.

So the tensor-split win is expected to be the **split collapse** (49 -> ~3-4) and removal of the
Meta per-split overhead / input-copy bookkeeping — not the H2D copy itself, which is already
skipped for identity tables.  The first job of this campaign is to measure that ceiling with a
prototype, not to assume it.

## Design route (recommended first)

Keep the same scheduler-elision design as #612; add a **Meta-specific descriptor path** rather than
using the raw host master directly:

1. **Generalise the per-device identity predicate.**
   In `moe-expert-cache.cu`, split `moe_cache_nosplit_ok()` into “whole unsplit table” (current
   layer-split rule) and “this device's slice table is identity” (tensor-split rule).  Allow
   `split_axis` 0/1, `src_off`, `host_pitch`, `host_bytes != expert_bytes`, and `n_slices > 0`
   fused tables as long as the device table is `t.identity`, armed, `!t.fill_failed`,
   `slots >= n_experts`, `n_experts == weight->ne[2]`, `t.host == weight->data`, and the
   table's `expert_bytes` / geometry matches that device's slice stride.  Keep the band and
   side-effect-free requirements.
2. **Implement the Meta hook as an all-devices query.**
   `ggml_backend_meta_moe_cache_identity_nosplit(backend, weight, n_tok)`:
   - take the host master and require a representable split state (axis 0/1, segments/repeats;
     fused tables via `ggml_backend_meta_moe_slices`; no zero-length device share);
   - derive each device's slice descriptor/geometry and ask every simple CUDA backend's
     identity-nosplit predicate; return true only if **all** devices agree (all-or-nothing), with
     `n_tok` inside `ggml_backend_meta_moe_cache_band`;
   - note `ggml_backend_meta_get_split_state()` returns NONE for a host-buffer tensor; the model's
     `get_split_state` callback (`llama_meta_device_get_split_state`) already answers by tensor
     name and must be used for the host master / a descriptor.
3. **Provide a zero-copy descriptor for Meta.**
   The least invasive route is to keep a metadata-only meta descriptor per collapsed table so the
   Meta backend still has per-device `simple_tensor` slices for child-graph construction, while
   the scheduler removes the split-input copy/staging and the per-layer split boundary.  The
   descriptor must carry the weight name/geometry (for split-state inheritance) and must not
   allocate or upload device weight bytes.  The alternative — teaching Meta to synthesise slice
   descriptors directly from a host master plus the split-state callback — is more invasive in
   `ggml_backend_meta_buffer_simple_tensor` / graph rebuild and is a fallback option if the
   descriptor path cannot express the fallback cleanly.
4. **Register collapsed tables outside `split->inputs`.**
   `sched_moe_register_tables()` walks `split->inputs`; collapsed entries have no split input.
   Extend the no-split bookkeeping (`sched_moe_nosplit_push` / the descriptor) to register
   geometry per device before the first compute (the current Meta `moe_cache_register` path takes
   `weight_cpy` and derives slice geometry from it).
5. **Make the fallback slice-aware.**
   The #612 P7b staging in `mm.cu` assumes a contiguous whole table
   (`ggml_is_contiguous(src0)`, `src0->view_src == nullptr`, `nbytes <= 4 GiB`).  Under tensor split
   the fallback must stage one device's slice using the registered geometry (`src_off`,
   `split_axis`, `host_pitch`, `host_bytes`, `n_slices`, `expert_bytes`), with the quantized
   padding tail and pool lifetime rules; abort only on geometry the cache itself cannot represent.
6. **Carry re-check / capture through Meta.**
   `sched_moe_nosplit_prepare()` re-asks the Meta hook before every compute; a false answer must
   renew the split graph UIDs so Meta's per-device child graphs are not replayed with stale arena
   addresses.  Per-device CUDA `ggml_cuda_graph_check_compability` and the debug host-src assert
   must accept the no-split slice source when it is legitimately expected, and decline capture
   when the slice is no longer served.  Verify `moe_cache_get_table_locked` / host-master /
   semantic-key lookup resolves the per-device slice on re-dispatch.

## Constraints and invariants

- **All-or-nothing across devices.**  A single device whose slice is not identity-resident or
  whose arena is not armed keeps the whole table on the normal split path.
- **No numeric change.**  The arena serves the same bytes; text/KLD must match the non-collapsed
  arm (`gate-prefill-logits.sh` 0.000000 / 100.000 % on the host-expert point).
- **Partial residency must decline.**  A partial arena / failed fill must fall back exactly as
  #612 does on layer split; no stale host pointer may reach a kernel.
- **Fused tables** (`n_slices > 0`, e.g. gemma4 `ffn_gate_up_exps`) must be either supported with
  explicit per-device slice geometry or explicitly declined; do not silently treat them as an
  unfused table.
- **No new block without approval.**  If promoted, the change should fold into the existing blocks
  that own the lines (as #612 did) unless the maintainer decides otherwise; a new block is asked
  first.  The same env-switch policy question as #612 applies (`GGML_SCHED_MOE_IDENTITY_NOSPLIT`
  default on vs opt-in) and is the maintainer's decision.
- **Captures.**  Any arena stand-down / fill failure / disable must be visible to the per-device
  capture decision; a captured child graph must never bake an arena address that is no longer
  served.

## Test and gate plan

- Extend `tests/test-sched-nosplit.cpp` (or add a Meta-mock test) for: all devices agree (collapse),
  one device declines (normal path), descriptor/no-copy, runtime true→false→true fallback,
  reset + fresh graph, UID renewal on meta child graphs.
- Real `-sm tensor` shape: `STEW675-IQ4_NL` 3 devices (`-ncmoe 47 -lme auto`, 100 % residency) and
  `Qwen3.6-35B-A3B` 2/3 devices; A/B `GGML_SCHED_MOE_IDENTITY_NOSPLIT=0|1` with greedy text,
  `-lv 4` split/census lines, and `-spec-type draft-mtp` arm.
- Gates: `validate-set.sh`, `gate-prefill-logits.sh`, `gate-moe-promise.sh`,
  `gate-host-expert-text.sh`, `gate-host-pool.sh`, `gate-moe-residency-repro.sh`,
  `gate-spec-purity.sh`, `test-backend-ops -o MUL_MAT_ID`, whole-set build + `check-shlib-symbols.sh`,
  cross-arch builds/coherence on `fingon` (gfx1100) and `halo` (gfx1151).

## Exit criteria

- A prototype that collapses a fully-resident tensor-split host-expert graph from ~49 decode
  splits to ~3-4 with identical greedy text and a measured A/B (positive or negative — report
  honestly) on at least two device counts and one MTP arm.
- If the measured gain is positive, promote through the normal block-amendment / gate flow; if it
  is flat or negative, record the result and leave `-sm tensor` on the normal path (no silent
  default change).
