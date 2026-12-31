# PR #705 resolution -- sparse attention lists use the shared-memory bitmap up to 393216 cells on HIP (r717, 2026-12-31)

**Submission.** Contributor PR #705 (`@briansp2020` / Brian, branch `wip/bitmap-lists-384k-r713`), one patch
`0001-ggml-cuda-sparse-attention-lists-from-the-shared-mem.patch` (2 files, +9/-4), cut against r713 and applying
unchanged to r714/r716.  The submission merged into `main` (`6064de65`) for the formal merged-PR acknowledgement
and the whole directory moved here (no stub); the contributor's `logs/` (`run.sh`, `runs.txt`, `cxctx.py`,
`pdecs.py`) are preserved unedited.

**What it does.**  `ggml/src/ggml-cuda/fattn-common.cuh` thresholded the shared-memory bitmap form of
`flash_attn_topk_to_sparse_indices_kernel` at 262144 cells (40 KiB dynamic shared memory) and used the pool-scratch
per-list byte plane above it.  The threshold is now `bitmap_max_cells = 393216` under `GGML_USE_HIP` and stays
262144 otherwise (CUDA/MUSA).  `ggml/src/ggml-cuda/fattn.cu` updates the kernel comment.  The kernel is unchanged:
the bitmap form takes 10 bytes of dynamic shared memory per 64 cells (8 bytes bitmap + 2 bytes `uint16_t` rank),
plus ~1 KiB of static shared arrays in the kernel, so 393216 cells = 60 KiB dynamic + ~1 KiB static = ~61 KiB
inside AMD's 64 KiB LDS; 262144 cells = 40 KiB + ~1 KiB = ~41 KiB inside NVIDIA's 48 KiB.  The bitmap and byte-plane
forms emit the same cells in the same ascending (dense/1A) order and the same per-query membership bytes, so the
change is exact (same accumulation order and list).

**Assessment -- accepted; idea is sound and claims hold on the validated arches.**  The shared-memory arithmetic
checks out (61 of 64 KiB at 393216 cells; 393216 is 384K, the contributor's target context), the list construction
order is unchanged between the two forms, and the compile-time `GGML_USE_HIP` branch leaves CUDA/MUSA byte-for-byte
unchanged.  Verified by extending the r684 `fah` sparse-lists harness to 42 cases (`logs/fah384k.cpp`): kv
16384/262144/262145/270336/300000/393216/393217 x nt 16/100/1024 x shuf 0/1, i.e. the changed path 262145..393216
(byte-plane -> bitmap) plus the 393217 byte-plane control.  All 42 output hashes are identical pre-change (r716 tree)
vs post-change (r717 tree) on gfx1201 (`soar`), gfx1100 (`fingon`) and gfx1151 (`halo`) -- `logs/sparse-lists-384k.txt`.
The changed 60 KiB kernel launch also succeeds on all three arches (no HIP launch/limit error), confirming 64 KiB
LDS headroom on each.  The contributor's own real-model arm (2x R9700 gfx1201, legacy pool, NemoChonk Nano
UD-Q4_K_XL + MTP, `-c 393216 -ub 2048 -b 4096`, q8_0 KV: 378K prefill 4,034 -> 4,437 t/s, peak VRAM 32,570 ->
31,854 MiB, 253K prefill 4,945 -> 4,951, decode 133.9 -> 134.1 t/s, `FLASH_ATTN_QSA` 59/59, no faults) is recorded as
theirs in `benchmarks/2026-12-31-pr705-sparse-list-bitmap-384k.md`; the timings/VRAM were not independently
re-timed here, while the bit-identity and shared-memory reach were.  Not run on NVIDIA (the CUDA path is the
unchanged `#else` branch, not compiled/measured here) or the VMM pool (orthogonal to this allocation).

**Integration.**  PR #705 merged into `main` (`6064de65`), submission moved to
`archive/work/pr-705-sparse-list-bitmap-384k-r717/`; folded by `scripts/fold-into-blocks.py --fix-whitespace` onto
r716 (`base` `96585a55b`, old tip `e609acc08`): `0004` `ggml/src/ggml-cuda/fattn-common.cuh` (threshold + clarified
shared-memory comment), `0016` `ggml/src/ggml-cuda/fattn.cu` (comment; last-touch owner).  No block
added/renumbered/retired, `0300` unchanged, no new env/option/`#define`/TODO; numeric register row
`r717-sparse-list-bitmap-384k` (`exact`) and the r684 row points at it.  Release `v20-96585a55b-r717`, tree
`377425b94bc1b0439ee4fec8ce639cdfe58dba0c`, derived tip `9899f94a9`.

**Validation (tree `377425b94bc1b0439ee4fec8ce639cdfe58dba0c`, derived tip `9899f94a9`).**
`validate-set.sh` PASS (strict 21/21 fresh-tarball apply, tree match, whitespace OK, closure 17 within ratchet 32,
block syntax 73 within 76, rung 0 unexplained / 0 moved / 0 new, hub churn 0, credit 67 handles / 281 rows / 0 debt,
numeric register 114 rows); whole-set `all` builds rc 0 on gfx1201 (`soar`), gfx1100 (`fingon`) and gfx1151
(`halo`); `check-shlib-symbols.sh` 16/16 all three; `check-gen-docs.sh` OK all three; `check-offline-tests.sh` PASS
(4 environment-exempt); canonical `gate-prefill-logits.sh` **0.000000 / 100.000 %**; gate 93
`gate-nemochonk-prefill.sh` PASS on gfx1201 (all census arms + all KLD points, GPU journal clean);
`fah384k` 42/42 hashes identical across all three boxes (above); coherence 4B Q8_0 `111 chars sha=7e6229b260f6`
(soar 1-GPU and 3-GPU tensor, halo), gfx1100 9B `116 chars sha=0fcee4c7c9cb`; MTP four-axis Protocol A
(Qwen3.6-35B-A3B UD-Q4_K_M, 1 GPU, `-n 3000`, bf16 KV, `-b/-ub 1024`, draft-mtp n3 vs none) `none == draft-mtp` all
axes (R `8910 2410a21f3f75`, P `5910 4ee8cc6513e5`, C `12666 cc067c8ccfd9`, K `2167 5ebd156073f6`; acceptance
0.75801 / 0.71993 / 0.87874 / 0.99462); `llama-batched-bench -npp 16 -ntg 32 -npl 1,4,8` rc 0 (27B Q8_0, 3-GPU
tensor, q8_0 KV, TG 30.99 / 127.32 / 223.00 t/s); `gate-optional-build.sh` SKIP (0 optional); GPU journals clean on
all three boxes.

**Records.** `benchmarks/2026-12-31-pr705-sparse-list-bitmap-384k.md`; `patches/README.md` 261231.024;
`INVARIANTS.md` r717; `CONTRIBUTORS.md` PR #705; `WORKLOG.md` 261231.024; `scripts/numeric-defaults.tsv`
`r717-sparse-list-bitmap-384k`; `MANIFESTS.md` row `0004`/`0016`; `wip/CAMPAIGNS.md`.
