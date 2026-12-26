# PR #661 resolution -- Q8_1 cache offset-view key walk (r654, 2026-12-26)

**Outcome:** accepted and integrated into existing blocks `0000` (six of the seven sites + the new
`test-backend-ops` case) and `0012` (the RDNA3_0 `x2_half` repacked-activation site).  No block added,
renumbered or retired; no new environment variable, CLI option or arithmetic change.  The PR branch was merged
into `main` first (`00e2d5d8`) for the formal merged-PR acknowledgement, then the two commits were folded by
line ownership and the submission directory moved whole here (no stub).

## What shipped

- The Q8_1 activation cache's view-key walk compared `src1->data` with the key it already stood on
  (`src1` itself on the first turn), so the condition was unconditionally true and the walk always took one
  step.  An offset view was therefore keyed on its parent (the root), and two views of one tensor with the
  same row layout shared one cache entry: the second `MUL_MAT` computed with the first's rows.  All seven
  sites now compare `src1->data` with `src1_key->view_src->data` before stepping: `mmvq.cu` (5) and
  `unary.cu` (2).  Offset-free views keep sharing their root's entry; an offset view gets its own.
- `tests/test-backend-ops/gemm.cpp` gains `test_mul_mat_offset_views` / `MUL_MAT_OFFSET_VIEWS`: one weight
  times two offset views of one computed parent in one graph (Q4_K, Q5_K, Q8_0; 1, 2, 4 and 8 rows; both
  `0/8` and `8/16` offsets).  Pre-fix 0/24, post-fix 24/24.
- Gate 82 `scripts/gate-q8-1-cache-lifetime.sh` gained the offset-view arm (`test-backend-ops -o
  MUL_MAT_OFFSET_VIEWS`, `TEST_BACKEND_OPS` override), and `GREEDY-PURITY.md` §55 carries the corrected rule
  expression.

## Assessment of the PR's claims

The defect and the fix are exactly as described: the pre-fix expression in all seven sites is unconditionally
true on its first evaluation (`src1_key == src1`) and overshoots the first pointer change, keying an offset view
on its parent.  The new op case reproduced 0/24 on the r653 tree and reads 24/24 with the fix on gfx1201
/ ROCm 10.2.  `test-backend-ops -o MUL_MAT` is 3796/3796, `--check-groups` reports all 40637 cases in the file of
their group, and the canonical prefill-logit gate reads 0.000000 / 100.000 % (no model in the fleet was found
that reaches an offset-view `src1`; the fix is a latent correctness repair, as the submitter says).

The one site the submitter could not test (the `x2_half` repacked Q4_K activation in `mmvq.cu`, RDNA3_0 only)
is the same one-line condition and was folded into block `0012`; the gfx1100 (`fingon`) and gfx1151 (`halo`)
whole-set builds both succeed, both pass `MUL_MAT_OFFSET_VIEWS`, and their coherence hashes match the previous
release.

## Validation (tree `0141444df7d464456b47c98cbd132e0107782031`, release `v20-9c6a37dab-r654`)

- `scripts/validate-set.sh` PASS (strict 21/21 fresh-tarball apply, tree match, checksums/counts, 0 rung
  losses, closure 9 within ratchet 32, block syntax 74 within 76, hub churn 0, credit 0 debt).
- Whole-set `all` build rc 0 on gfx1201, gfx1100 (`fingon`) and gfx1151 (`halo`).
- `test-backend-ops -o MUL_MAT_OFFSET_VIEWS` 24/24 on all three arches (pre-fix 0/24 on gfx1201);
  `-o MUL_MAT` 3796/3796; `--check-groups` 40637/40637.
- Gate 82 `gate-q8-1-cache-lifetime.sh` PASS including the new offset-view arm (Qwen4-35B-A3B Q8_0, PPL
  3.7064 +/- 0.39011, two fresh CLI starts `c5ab6d894de5`, GPU journal clean).
- Canonical `gate-prefill-logits.sh` **0.000000 / 100.000 %** (Qwen3.8-27B Q8_0, GPU journal clean);
  coherence Qwen3.5-4B Q8_0 `111 chars sha=7e6229b260f6` on 1 GPU and 3-GPU `-sm tensor`; gfx1100 9B Q8_0
  `116 chars sha=0fcee4c7c9cb`; gfx1151 4B Q8_0 `111 chars sha=7e6229b260f6`.
- `check-offline-tests.sh` PASS (4 environment-exempt); `check-gen-docs.sh` PASS; `check-shlib-symbols.sh`
  16/16; `check-windows-portability.sh` and `check-windows-paths.sh` PASS; `build-containers.sh
  --check-module` covers every image architecture.
