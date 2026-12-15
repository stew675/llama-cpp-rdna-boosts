# PR #527 — resolved: PROMOTED into block `0006` at r529

The submission (`wip/fix-pr488-pr497-pr501-act-cache-r527/` in PR #527, `@zhq445078388`) was assessed,
**accepted** and folded at release `v19-8e821c729-r529` (`base 8e821c729`, default tree
`089a3b37dc5301bdb0f72b0defb4d48b3962ce9d`, canonical tip `b1c7b1856`).

| what | where |
|---|---|
| the block note | `patches/README.md` 261215.003 amendment + block `0006` |
| the contributor | `CONTRIBUTORS.md` (@zhq445078388, PR #527, `register`) |
| the engineering facts | `INVARIANTS.md` r529 |
| the optional re-cut | `optional/two-lane-prefill/README.md` |

## What was submitted

A one-file patch (`ggml/src/ggml-cuda/mmb.cu`, `+55 / -16`) fixing three defects in the RDNA4 quantized dense
activation caches (`mmb_fp8_activation`, `mmb_i8_activation`, `mmb_q80_i8_activation`), plus a `wip/` README
with the analysis and Windows/gfx1201 arms.  The submitted patch file is preserved beside this file as
`.AS-SUBMITTED`; its sha256 is `6e51022a9bcb15446e8052ea2114595f49ce9002d83e12dcc5a668dc4638fc1f`.

## Assessment

The submission's premises and code are valid:

- **Claim 1 (cache key collision) — confirmed as a structural correctness defect.**  `g_mmb_fp8_act` is one
  per-context list shared by the FP8, FWHT-256 INT8 and default-on Q8_1/Q8_0 converters, and its lookup
  matched only `(root, src1->data, n_bytes)`.  Two variants with the same `T*K` product have the same
  `total_bytes` and `scale_off`, so a reshaped/offset-free view of the same root at the same data pointer but a
  different `(K, T)` would reuse bytes produced for the other shape; the three kinds also share the list.
  Keying on `(root, data, K, T, kind)` closes both.  (`kind` is currently exclusive at runtime because the
  three arms are ordered, but the cache is shared, so recording it is the right contract.)
- **Claim 3 (LRU capacity shrinkage) — confirmed.**  A reused entry was re-pushed with `total_bytes` rather
  than the buffer's original capacity, so a buffer allocated for a large activation permanently recorded the
  smaller size after serving a smaller one and was needlessly killed on the next larger activation.  The
  separate `cap_bytes` fixes this without changing the allocation or the pool-stack registration (`cap_bytes`
  equals the size the buffer was created with).
- **Claim 2 (nested `view_src` chain) — the premise is overstated, but the helper is harmless and kept.**
  `ggml_new_tensor_impl()` flattens a view-of-a-view to the root at creation (`if (view_src->view_src)`), so a
  chain normally cannot reach these helpers; several other MMB/GDN/dsv4 sites nevertheless use the same
  `while (r && r->view_src) r = r->view_src;` form as defence against locally constructed view slices, so the
  helper is adopted as submitted with the record stating it is defence-in-depth rather than a reproduced bug.
- No arithmetic change, no new knob; normal aligned activations and weights take the same paths, and the fix
  only prevents stale cache reuse and capacity loss.

## What the fold did

- Folded into block `0006` only (the activation-cache code lives there; blocks `0007`-`0300` replayed strictly,
  closure 11, block syntax 76 unchanged); the block commit message carries a PR #527 paragraph.  Optional
  `0100` re-cut on the new default tree (sha256
  `9af08b9c51c8efe6d8452b4f4cec1d182ff5a30c34b798ced97218c57c363457`, tree
  `d10796193322d81b78de5fb61830f72b0af49cdd`).  `release.json` re-derived to
  `v19-8e821c729-r529` (tip `b1c7b1856`, tree `089a3b37dc5301bdb0f72b0defb4d48b3962ce9d`).
- Verified here on gfx1201 / ROCm 10.2 (tree `089a3b37...`): whole-set `all` build clean;
  `validate-set.sh` OK (strict apply/tree, optional strict apply/tree, rung 0 unexplained/0 new, closure 11,
  syntax 76, credit 0 debt 142 rows, Windows portability/system headers/hygiene OK); `check-shlib-symbols`
  16/16; `check-offline-tests` PASS (4 environment-exempt); `check-gen-docs` ok; `check-windows-paths` 6293;
  coherence `111 chars sha=7e6229b260f6`; canonical `gate-prefill-logits` **0.000000 / 100.000 %**;
  `test-backend-ops MUL_MAT_ID` **1527/1527**, `MUL_MAT Q8_0` **127/127**, `MUL_MAT Q4_K` `MMB_I8=1`
  **159/159** and `MMB_FP8=1` **158/159** (expected E4M3 NMSE `0.001336 > 0.0005`); `gate-mmb-fp8.sh
  --skip-kld` PASS (default `108 chars sha=97799798a6b1`, `FP8=1` `gemms=1191 glu_pairs=189 act_cvt=762
  act_hit=240`); `gate-mmb-i8.sh --skip-kld` PASS 14/0/4 (default `sha=f89b858b7fbd`, `I8=1` `gemms=397
  glu_pairs=63 act_cvt=254 act_hit=80`); `gate-optional-build.sh` gate 47 PASS on tree `d1079619` (all,
  16/16 shlibs); gfx1100 and gfx1151 single-TU compiles of `mmb.cu` clean (0 warnings); GPU-fault scan clean.
- The contributor's Windows/gfx1201 arms remain theirs; the gates' non-RDNA4 runtime arms remain skipped on
  this gfx1201 box (the changed code is RDNA4-gated and compiles clean for both other arches).
