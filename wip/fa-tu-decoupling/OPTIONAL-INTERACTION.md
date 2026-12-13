# The optional blocks against the policy split — `0101` is affected, `0100` is not

## 1. Which optional artifact this touches

| artifact | touches the split files? | consequence |
|---|---|---|
| `optional/mixed-kv/` (**`0101`**) | **yes** — 5 of its hunks are in `fattn-rdna.cuh` | **must be re-cut.** A re-cut exists: [`prototype/0101-mixed-kv-onsplit.patch`](prototype/0101-mixed-kv-onsplit.patch) |
| `optional/two-lane-prefill/` (**`0100`**) | no — `llama_context::sched_reserve`, the backend pair path, the per-lane output extraction | unaffected |

`0101`'s policy delta *is* the layer `S1` moves:

| `0101` hunk (against the pre-split tree) | where it lands after `S1` |
|---|---|
| `@@ -261` `ggml_cuda_fattn_kv_mixed_native` / `_tile_kv_mixed_compiled` / `_tile_kv_mixed_ok` | `fattn-rdna-policy.cu`, after `ggml_cuda_fattn_tile_kv_native_type` |
| `@@ -316` the `tile_type` mixed arm | `fattn-rdna-policy.cu`, inside `ggml_cuda_fattn_tile_type` |
| `@@ -368` `ggml_cuda_fattn_tile_type_V` | `fattn-rdna-policy.cu` (definition) **+ a declaration in `fattn-rdna-policy.cuh`** |
| `@@ -670` the `band_wmma_applies` `kv_quant` arm | `fattn-rdna-policy.cu`, inside `ggml_cuda_fattn_band_wmma_applies` |
| `fattn-tile.cu`, `fattn.cu`, `generate_cu_files.py`, `llama-context.cpp`, `tests/*`, the 2 instance TUs | **unchanged** — 9 of the 10 files apply as they are |

So the re-cut is **mechanical**, and `git apply --check --exclude=ggml/src/ggml-cuda/fattn-rdna.cuh`
confirms it: every non-policy hunk of the shipped `0101` still applies to the split tree.

## 2. The two things the split surfaces (and that a re-cut must carry)

The mixed-KV predicates were `static inline` in a header that every TU included, so each caller had a *local*
copy.  Once they live in one TU they have one definition, and every caller outside it needs a declaration:

1. `ggml_cuda_fattn_tile_type_V` — called by `fattn-tile.cu`.  Declared.
2. **`ggml_cuda_fattn_tile_kv_mixed_ok`** — also called from `fattn-tile.cu` and from `fattn.cu` (the "is this
   pair staged" test at `fattn.cu:1315`), so it must be **exported** where the shipped `0101` had it
   `static inline`.  This only shows up at the *build*, not at `git apply` — the re-cut was found by compiling,
   which is the point of gate 47.

That is the whole cost: **+2 declarations, one of them a linkage change.**  Neither is a behaviour change.

## 3. What the re-cut was verified against, and what it still owes

Verified here, on the split tree:

* `git apply --check --exclude=…/fattn-rdna.cuh` of the shipped `0101` — OK (all non-policy hunks);
* the hand-moved policy hunks — content identical to the shipped patch, relocated;
* **a full build of the optional-applied tree** (`~/bin/build-llama-rocm`, i.e. what
  `scripts/gate-optional-build.sh` builds): clean, `llama-cli` at 100 %.

Still owed when this becomes a delivery change (they need the mixed pairs in `GGML_CUDA_FA_QUANTS`, so they
are `0101`'s own gates and not `S1`'s):

* `scripts/gate-optional-build.sh` (gate 47) on the real tree, and `scripts/validate-set.sh`;
* `scripts/gate-mixed-kv.sh` on the optional-applied build
  (`-DGGML_CUDA_FA_QUANTS='…;q8_0-q4_0;q8_0-q5_0;q8_0-q5_1'`, or its gate is vacuous);
* `optional/mixed-kv/README.md`'s recorded sha256 and applied tree.

## 4. The upside, stated so the re-cut is not pure cost

After the split, `0101`'s *policy* lives in `fattn-rdna-policy.cu` — the TU whose whole purpose is that an
edit to it recompiles one object.  Tuning `GGML_CUDA_FA_KV_MIXED`, the head-256 restriction, or the compiled-pair
refusal becomes a **1-object** edit instead of a **178-object** one.  The block that makes mixed K/V expensive
to iterate on is the block that benefits most from the split.
