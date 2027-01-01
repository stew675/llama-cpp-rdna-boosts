# PR #706 resolution -- QK rotate reorder for a VIEW Q and 2..8-token verify graphs, and the transposed CONCAT grid-z bound (r719, 2026-12-31)

**Submission.** Contributor PR #706 (`@briansp2020` / Brian, branch `wip/qk-rotate-verify-r713`), two patches cut
against r713 (also applying to r714), merged into `main` for the formal merged-PR acknowledgement and the whole
submission directory moved here (no stub); the contributor's `README.md`, two patch files and `logs/` (`run.sh`,
`runs.txt`, `pdecs.py`) are preserved unedited.

**What it does.**

1. `ggml/src/ggml-cuda/ggml-cuda.cu` -- the `graph_optimize` QK rotate reorder matched only a Q projection followed
   by a `RESHAPE`, and deferred V's Hadamard rotation only in 1-token graphs. Gated attention (qwen4exp /
   Qwen4-35B-A3B, Flash-Next) reads Q through a strided `VIEW` of the merged Q + gate projection, and MTP verify
   graphs carry 2..8 tokens. The patch accepts a `VIEW` Q at up to 8 tokens and extends the Hadamard deferral to
   2..8 tokens when `GGML_CUDA_QK_ROTATE_VERIFY` is on (default on; `=0` restores the pre-change matcher/deferral).
   Prefill above 8 tokens keeps its stock order. The reorder is structural: the same nodes run on one stream, so the
   arithmetic is unchanged.
2. `ggml/src/ggml-cuda/concat.cu` -- the tiled transposed CONCAT path launches a grid with `gridDim.z = src1->ne[2]`;
   CUDA/HIP's z limit is 65535, so `test-backend-ops -o CONCAT` aborted with `invalid configuration argument` past
   65,535 slices. The fast path now requires `src1->ne[2] <= 65535` and larger shapes take the general path (which
   already loops over `ne[2]`/`ne[3]`).

**Assessment -- accepted; both ideas are sound, the claims hold, and the polish is documentation/census only.**
The QK rotate extension is arithmetic-neutral by construction (it moves the same projection, norm, rope and
Hadamard nodes into the same order, with the existing reverse-dependency and early-reads-late checks intact), and
on the reaching Qwen4 Q4_K_M q8_0-KV shape it really removes the two launches the contributor describes: rocprofv3 kernel trace of a `-b 8 -ub 8` run reads **210** `rms_norm_mul_rope_f32_qk_pair<...,kv=1>` + **210** `fwht_cuda`
default vs **0** pair + **420** `fwht_cuda` + **210+210** `rms_norm_mul_rope_f32<...,kv=0/1>` with
`GGML_CUDA_QK_ROTATE_VERIFY=0` (total dispatches 17,980 vs 18,820). The CONCAT bound is the exact grid-z limit
(65,535) and the fallback path handles the shape; the CONCAT op matrix is 254/254 on all three arches. The
contributor's real-model timing table (2x R9700 Qwen4-35B-A3B Q4_K_M + MTP-3, q8_0 KV, ~+0.5-0.7 % decode, same
text; NemoChonk Nano neutral; not run on RDNA3/NVIDIA/VMM) is recorded as theirs in
`benchmarks/2026-12-31-pr706-qk-rotate-verify.md`; the timing was not independently re-timed here, while the
mechanism, launch reduction and exactness were.

**Delivery polish.** The `GGML_CUDA_QK_ROTATE_VERIFY` comment was made precise; a `QK_ROTATE_VERIFY ARM <q>
tokens=<n> view_q=<0|1> had=<0|1>` census line was added to the existing `GGML_CUDA_QK_PAIR_CENSUS=1` diagnostic on
the reorder path so the default vs kill-switch arms are observable (Qwen4 MTP-3 default 33 lines vs 0 off; `-ub 8`
default 30 vs 0; gemma4's `QK_PAIR ARM` counts are unaffected); the kill switch and updated Hadamard description
are documented in `DIAGNOSTIC.md` §7.4 (+ `ENVIRONMENT.md` §7.4 pointer); numeric register rows
`r719-qk-rotate-verify` and `r719-concat-transposed-grid-z` (`exact`). No block added/renumbered/retired, `0300`
unchanged, no TODO, no CLI option/`#define`.

**Integration.** PR #706 merged into `main` (`a2d4c02a`), submission moved to
`archive/work/pr-706-qk-rotate-verify-r719/`; folded by `scripts/fold-into-blocks.py --fix-whitespace` onto r718
(`base` `96585a55b`, old tip `03bdaed44`): **`0007`** `ggml/src/ggml-cuda/concat.cu` (last-touch owner) and
**`0019`** `ggml/src/ggml-cuda/ggml-cuda.cu` (last-touch owner; the QK rotate feature layer is `0016`, but block
`0019` is the file's last official toucher -- r718's destructor). Release `v20-96585a55b-r719`, tree
`79fac28074a50735c6ddce158910d418eb685602`, derived tip `d962316b2`.

**Validation (tree `79fac28074a50735c6ddce158910d418eb685602`, derived tip `d962316b2`).**
`validate-set.sh` PASS (strict 21/21 fresh-tarball apply, tree match, whitespace OK, closure 17 within ratchet 32,
block syntax 73 within 76, rung 0 unexplained / 0 moved / 3 new, hub churn 0, credit 67 handles / 283 rows / 0 debt, numeric register 116 rows); whole-set `all` builds rc 0 on gfx1201 (`soar`), gfx1100 (`fingon`) and gfx1151
(`halo`); `check-shlib-symbols.sh` 16/16 all three; `check-gen-docs.sh` OK all three; `check-offline-tests.sh` PASS
(4 environment-exempt) all three; canonical `gate-prefill-logits.sh` **0.000000 / 100.000 %**; targeted
exact-fallback A/B `gate-prefill-logits.sh --ab "GGML_CUDA_QK_ROTATE_VERIFY=0"` on Qwen4-35B-A3B Q4_K_M `--kv
q8_0 --ctx 512 --chunks 4 --ub 8` (base PPL 5.5421) reads **-0.000000 / 100.000 %**; `test-backend-ops -o CONCAT`
**254/254** on all three arches; `gate-gemma4-decode-fusions.sh` **PASS** (both splits, all text arms one hash,
prefill-logit exact fallback -0.000000 / 99.980 % layer and -0.000000 / 100.000 % tensor, GPU journal clean);
`gate-spec-purity.sh` **PASS** (q8_0 `94d1f9071ec4` / bf16 `9fde951db8b9`, all 8 axes PASS, width probe flat and
boundary maxdiff 0); Qwen4 Q4_K_M + MTP-3 `-sm tensor` q8_0 KV text default == off 2 rounds each (`266 chars
sha=9d1f19ec133e`) with census 33 lines vs 0; Qwen4 `-ub 8` text default == off (`147 chars sha=aa58b540d88e`);
MTP four-axis Protocol A (Qwen3.6-35B-A3B UD-Q4_K_M, 1 GPU, `-n 3000`, bf16 KV, `-b/-ub 1024`, pins, draft-mtp n3
vs none) `none == draft-mtp` all axes (R `8910 2410a21f3f75`, P `5910 4ee8cc6513e5`, C `12666 cc067c8ccfd9`, K
`2167 5ebd156073f6`; acceptance 0.75801 / 0.71993 / 0.87874 / 0.99462; rates 115.0->204.8 / 110.8->191.2 /
114.2->226.4 / 115.5->252.2 t/s); `llama-batched-bench -npp 16 -ntg 32 -npl 1,4,8` rc 0 (27B Q8_0, 3-GPU tensor,
q8_0 KV, TG 33.01 / 143.46 / 231.10 t/s); coherence 4B Q8_0 `111 chars sha=7e6229b260f6` (1-GPU layer and 3-GPU
tensor), fingon 9B `116 chars sha=0fcee4c7c9cb`, halo 4B `111 chars sha=7e6229b260f6`;
`gate-optional-build.sh` SKIP (0 optional); GPU journals clean on all three boxes. Not run: NVIDIA/CUDA; VMM-pool
timing arm (orthogonal); the contributor's timing table was not independently re-timed.

**Records.** `benchmarks/2026-12-31-pr706-qk-rotate-verify.md`; `patches/README.md` 261231.028; `INVARIANTS.md`
r719; `CONTRIBUTORS.md` PR #706; `WORKLOG.md` 261231.028; `scripts/numeric-defaults.tsv`
`r719-qk-rotate-verify` + `r719-concat-transposed-grid-z`; `DIAGNOSTIC.md` §7.4 + §39; `ENVIRONMENT.md` §7.4;
`MANIFESTS.md` row `0007`/`0019`; `wip/CAMPAIGNS.md`.
