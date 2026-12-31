# PR #705 -- sparse attention lists from the shared-memory bitmap up to 393216 cells on HIP (r717, 2026-12-31)

Contributor: `@briansp2020` (Brian), branch `wip/bitmap-lists-384k-r713`, patch
`0001-ggml-cuda-sparse-attention-lists-from-the-shared-mem.patch` (2 files, +9/-4), cut on r713 and applying
unchanged to r714/r716.  Merged into `main` (`6064de65`) and archived whole at
`archive/work/pr-705-sparse-list-bitmap-384k-r717/`.

## Change

`ggml/src/ggml-cuda/fattn-common.cuh` selects the shared-memory bitmap form of
`flash_attn_topk_to_sparse_indices_kernel` up to `bitmap_max_cells` (was 262144 everywhere); it is now 393216 under
`GGML_USE_HIP` and stays 262144 for CUDA/MUSA.  The kernel itself is unchanged.  Dynamic shared memory is 10 bytes
per 64 cells (bitmap words + `uint16_t` rank), plus ~1 KiB of static shared arrays in the kernel: ~61 KiB at 393216
cells (AMD has 64 KiB LDS) and ~41 KiB at 262144 cells (NVIDIA has 48 KiB).  The bitmap and byte-plane forms emit
the same cells in the same dense/1A accumulation order, so the change is exact.

## Contributor's measurements (theirs; 2x R9700 gfx1201, Linux, ROCm 10.2, legacy pool `GGML_HIP_NO_VMM=ON`)

NemoChonk Nano UD-Q4_K_XL with its MTP drafter, `-sm tensor`, `-c 393216 -ub 2048 -b 4096`, q8_0 KV, one run each:

| | stock r713 | patch |
|---|---|---|
| prefill, 253K prompt | 4,945 t/s | 4,951 t/s |
| prefill, 378K prompt | 4,034 t/s | 4,437 t/s |
| decode after 378K | 133.9 t/s | 134.1 t/s |
| peak VRAM per GPU (of 32,624 MiB) | 32,570 MiB | 31,854 MiB |

Checks reported by the contributor: 100K greedy text hash identical to stock; 253K/378K replies same length as
stock with all three hidden codes recovered; `test-backend-ops FLASH_ATTN_QSA` 59/59 on both builds; no GPU faults.
Not run by the contributor on RDNA3, NVIDIA, or the VMM pool; 393216 is close to the ceiling (~61 of 64 KiB), longer
contexts still use the byte plane.  Their scripts and raw logs are in `archive/work/pr-705-sparse-list-bitmap-384k-r717/logs/`.

## Independent validation here (tree `377425b94bc1b0439ee4fec8ce639cdfe58dba0c`, derived tip `9899f94a9`, release `v20-96585a55b-r717`)

**Exactness and shared-memory reach (`fah384k` harness, `archive/work/pr-705-sparse-list-bitmap-384k-r717/logs/fah384k.cpp`).**
The r684 `fah` harness was extended to 42 cases: kv 16384 / 262144 / 262145 / 270336 / 300000 / 393216 / 393217 x
nt 16 / 100 / 1024 x shuf 0/1, covering the changed 262145..393216 byte-plane -> bitmap path and the 393217
byte-plane control.  All 42 output hashes are identical between the pre-change r716 tree (`e609acc08`) and the r717
tree on all three boxes:

* gfx1201 (`soar`) -- identical
* gfx1100 (`fingon`) -- identical
* gfx1151 (`halo`) -- identical

and the 60 KiB launch succeeds on all three, confirming the ~61 KiB fits each arch's 64 KiB LDS.  Raw outputs:
`archive/work/pr-705-sparse-list-bitmap-384k-r717/logs/sparse-lists-384k.txt`.

**Release gates.**  `validate-set.sh` PASS (strict 21/21 fresh-tarball apply, tree match, closure 17 within ratchet
32, block syntax 73 within 76, rung 0 unexplained / 0 moved / 0 new, hub churn 0, credit 67 handles / 281 rows / 0
debt, numeric register 114 rows); whole-set `all` builds rc 0 on gfx1201/gfx1100/gfx1151; `check-shlib-symbols.sh`
16/16 all three; `check-gen-docs.sh` OK all three; `check-offline-tests.sh` PASS (4 environment-exempt); canonical
`gate-prefill-logits.sh` **0.000000 / 100.000 %**; gate 93 `gate-nemochonk-prefill.sh` **PASS** on gfx1201 (all
census arms and all KLD points, GPU journal clean); `gate-optional-build.sh` SKIP (0 optional); coherence 4B Q8_0
`111 chars sha=7e6229b260f6` (soar 1 GPU and 3-GPU tensor, halo) and gfx1100 9B `116 chars sha=0fcee4c7c9cb`; MTP
four-axis Protocol A (Qwen3.6-35B-A3B UD-Q4_K_M, 1 GPU, `-n 3000`, bf16 KV, `-b/-ub 1024`, draft-mtp n3 vs none)
`none == draft-mtp` all axes (R `8910 2410a21f3f75`, P `5910 4ee8cc6513e5`, C `12666 cc067c8ccfd9`, K `2167
5ebd156073f6`; acceptance 0.75801 / 0.71993 / 0.87874 / 0.99462); `llama-batched-bench -npp 16 -ntg 32 -npl 1,4,8`
rc 0 (27B Q8_0, 3-GPU tensor, q8_0 KV, TG 30.99 / 127.32 / 223.00 t/s); GPU journals clean on all three boxes.

The contributor's real-model timing/VRAM table above was not independently re-timed here (the synthetic exactness
across all three arches and the kernel's shared-memory arithmetic were); NVIDIA/CUDA was not run (the `#else`
branch is unchanged).
