# HANDOFF — read this first in a new session

**Rewritten at the end of every session.** If this file and `LEDGER.md` disagree, the ledger wins and this file
is stale — fix it before starting.

---

## 0. The one-line state

**Campaign opened 2026-12-16 on branch `rebase-261216` of the delivery repo.** New upstream snapshot
`c4b6890f8` (348 commits ahead of base `8e821c729`). **HOP-0..HOP-9 are DONE** (264/348 commits). **HOP-10 is
IN PROGRESS** (35/35 commits `f5b4584c7..c873d177e` carried; 299/348 total): carry tip
`2addad486c5bde622275d16ed9cf9a12b846f486`, tree `41e70b45c2685cfe053aebad8a0c614de2256281`. `preserve.py`
PASS (7 733 FA instances, 1 188 delivery files, 19 CLI options, 197 `#define`s, 615 env vars), `all` build ok,
coherence `1c5d32ac537d` == HOP-9. **Re-cut NOT finished** (started, cleanly aborted at block 0000); other
HOP-10 gates not yet run; `patches/`/`release.json` still r545.

| | |
|---|---|
| delivery set | re-cut on base `c873d177e`: patches/ 21 blocks, release.json base `c873d177e`, derived tip `05c4bd1fa`, tree `41e70b45c`, release string inherited `v20-8e821c729-r545`, 20 official `0000`–`0019` + temporary `0300`, no optional, no `0301` |
| new upstream snapshot | `c4b6890f8` (`origin/master`, 2026-12-16); `master` in `~/llama.cpp` ff'd to it |
| campaign branches (in `~/llama.cpp`) | `rebase-261216/carry` = `2addad486` (tree `41e70b45c`, clean HOP-10 rung, build matches); `rebase-261216/up` = `c873d177e` (HOP-10 anchor); `rebase-261216/hop9-wip` = stale checkpoint `3e6264c6c`; `rebase-261216/set` = not cut; `rdna-boosts` = released fork branch (untouched) |
| delivery repo branch | `rebase-261216` (keep `main` stable; merge back at the very end) |
| remote boxes | unchanged from HOP-9 (`halo`/`fingon` branch `hop9-check-261216` = `c3465177e`); no HOP-10 remote build started; fingon GPU0 still has the resident llama-server, gfx1100 9B arm owed |
| evidence | HOP-9 tree `32c0e879...`: `~/.cache/rdna-boosts/evidence/32c0e879.../`; HOP-10 evidence NOT yet recorded (none of the HOP-10 gates run yet) |

## 1. THE NEXT ACTION — finish HOP-10 (re-cut + validation + close)

`~/llama.cpp` is clean on `rebase-261216/carry` @ `2addad486` (tree `41e70b45c`). Build matches that tree.

1. HOP-10 re-cut **DONE** (see `WORKLOG.md` 261217.003; `rebase-261216/set` = `da4869356`, tree `41e70b45c`; `patches/`, `release.json` regenerated; `validate-set.sh`, `check-rung-file-sets.py`, `check-block-closure.py`, `check-credit.sh` PASS). Caveat: 12 files were deferred wholesale to block 0000 for syntax closure, producing 82 file-set and 227 closure decision rows; final tree byte-identical to carry; review layer attribution with maintainer before shipping. Original re-cut notes: start from `rebase-261216/up` (`c873d177e`), apply the r545 patches
   with `scripts/apply-all.sh` (`RDNA_BRANCH=rebase-261216/set`), resolve block by block in the SOURCE tree,
   require `set` tree == `41e70b45c`. Block 0000's first attempt stopped with 16 conflicted files recorded in
   `work/hop-10-recut-block0000-conflicts.txt` (the `common.cuh` split re-home, `ggml-cuda.cu`, FA/MM files,
   model/server/tests). Resolve by porting each block's additions onto upstream's split (the carry tree is the
   oracle for the final cumulative tree; do NOT flatten the split back). Assign the HOP-9-shared
   `ggml/src/ggml-cuda/ggml-cuda-instrument.cuh` to its natural block `0001` (it moved the block-0001
   instrumentation counters out of `ggml-cuda.cu` so `mm.cu` can share them) — no new block or renumbering; ask
   the maintainer before any block-structure change. Then `make-patches.sh`, `make-release.sh`,
   `validate-set.sh`, `check-rung-file-sets.py`, `check-credit.sh`.
   (The re-cut attempt of 2026-12-17 was cleanly aborted with `git am --abort` and `rebase-261216/set` deleted;
   nothing was left half-applied. `hop-10-conflicts.txt` holds the size estimate.)
2. **HOP-10 gate ladder** on the final tree `41e70b45c` (all still owed; tree unchanged so carry build matches):
   `preserve.py --before f5b4584c7 c3465177e --after c873d177e 2addad486` (already PASS once; re-run after any
   re-cut change), coherence (`1c5d32ac537d`, already green), `gate-prefill-logits.sh` canonical
   (`0.000017 / 99.922 %`, never `--record`), `test-backend-ops -o FLASH_ATTN_EXT -o MUL_MAT -o MUL_MAT_ID` +
   touched ops, gates AGENTS names for touched files (`gate-tq`, `gate-hc-fusions` with
   `HIP_VISIBLE_DEVICES=0,1,2`, `gate-ple-conv`, `gate-qwen4exp-quant-coherence`, `gate-qsa-multiseq-purity`,
   `gate-meta-slot`, `gate-mixed-kv`, `gate-norm-rows-alias`), T-3/T-74 with left = delivery set tip
   `5c0a68813`, cross-arch 9B Q8_0 `aa6691ba9089` on halo (fingon if GPU0 frees), `scripts/check-gpu-faults.sh`;
   record every PASS with `gate-evidence.sh record --tree 41e70b45c`.
3. **On green:** close HOP-10 in `LEDGER.md`, rewrite this file for HOP-11 (`c873d177e..191ce2bbe`), add WORKLOG
   entry, commit campaign records on delivery repo branch `rebase-261216`.

## 2. HOP-10 carry notes (2026-12-17, IN PROGRESS)

* 35/35 commits carried; `preserve.py` PASS; `all` build ok; coherence `1c5d32ac537d`.
* Resolutions: `e80a04cbb` (dsv4-hc affine union + hunk ported to try-fuse), `7c51d8cd0` (staged uploads union
  in ggml-cuda.cu; delivery bounce/slab kept; host_malloc moved keeps Win32 flush), **`ca230f755` (`common.cuh`
  split: all 1 679 delivery lines re-homed into `common-{context,math,reduce}.cuh`/`common.cuh`; duplicate
  `ggml_cuda_is_view_or_noop` removed from `common-rdna-host.cuh` which now includes `common-context.cuh`; new
  header includes added to 65 TUs/headers; `fusion.cu/cuh` stay deleted)**, `10e2aca03` (MMVQ NAVI21 kept for
  RDNA2; RDNA3_5/RDNA4_M -> RDNA3_5 in mmvq.cu device selector and `mmvq.cuh` host table; RDNA2
  `calc_rows_per_block` branch added), `1f073164f` (delivery `mul_mat_vec_f_vb` + upstream BF16 warp rows;
  adapted to HOP-8 F32-result convention, no `T_dst`), `a16e31ea3` (BF16 rope input templated through delivery
  `rms_norm_mul_rope_f32_dev`/`_cuda`; FWHT/KV/qk_pair stay F32-only; generic `fused_out` CPY support; BF16->F32
  arms; `should_fuse_rope_cpy` + ROPE+CPY / RMS_NORM+MUL+ROPE+CPY matchers/dispatch; `check_inputs` on
  `ggml_cuda_check_fusion_memory_ranges` keeping delivery immutable-leaf rule), `b046a8d2d` auto-merged (D303
  qwen4exp graph untouched).
* Carry tip commit is `c873d177e`'s subject amended with the include/rope fixups (tree `41e70b45c`); 35 commits,
  subjects match upstream. No patch/release artifact has been regenerated yet.

## 2. HOP-9 closure notes (for context)

* Carry tip `c3465177e06d4da9710d458ac1665dd7b7e4fb22`, tree `32c0e879e093e044fcaf7c78c085b574f66648d9`;
  25/25 commits, subjects match; `preserve.py` PASS (7 733 FA instances, 1 188 files, 19 CLI options, 197
  `#define`s, 615 env vars, 0 lost/renamed).
* Structural commit `6b6061a68` was resolved and the fixes folded into the carried commits (`4eff4d6fd`
  structural, `089c91ccc` clef-2): new `mm.cu`/`mm.cuh`/`mmq-config.cuh`/`quantize-types.cuh`/
  `fattn-vec-quant.cuh`/`ggml-cuda-instrument.cuh`; delivery extended fusion args in `mm.cuh`; `mmq_args`
  (`expert_bounds`, `x_gate`, `glu_*`) in `mmq-config.cuh`; `fattn-common.cuh` / `fattn.cu` vec-quant and
  combine-results moves ported with delivery's IQ4_NL / `had_dst`/`q8` additions; CMake FA_QUANTS defines
  extended to `fattn-rdna-policy.cu`; `clef2.cpp` adapted to delivery `build_hc_mix`/`build_hc_combine`.
  `fusion.cu/cuh` stayed deleted; upstream Inkling2 move not duplicated (matchers already in
  `ggml-cuda-try-fuse.cu`, T-80).
* Validation on tree `32c0e879`: build `all` ok; coherence `1c5d32ac537d` (== HOP-8); KLD 0.000017 / 99.922%;
  FA **7813/7813**, MUL_MAT **3059/3059**, MUL_MAT_ID **1596/1596**; `gate-tq` **18/18**;
  `gate-qsa-multiseq-purity` **21/21**; `gate-qwen4exp-quant-coherence` PASS; `gate-hc-fusions` PASS (3-GPU);
  `gate-ple-conv` PASS; shlib 16/16; local 9B `aa6691ba9089`; faults clean. Evidence recorded on tree
  `32c0e879`.
* T-3: 79 shared files identical, 36 DIFFERS; T-74 new-only missing reviewed (`work/hop-9-t3.txt`,
  `work/hop-9-t74.txt`): `common.cuh` fusion structs moved to `mm.cuh`; `ggml-cuda.cu` moved block to `mm.cu`
  + inline instrumentation header; `mmq.cuh` moved `mmq_args`/gate decls/defaults to `mmq-config.cuh`/
  `mm.cuh`; `qwen4exp.cpp` `has_lm_head()` indentation re-expression; no delivery capability lost.
* Remote note: halo `hop9-check-261216` (tree `32c0e879`) built OK and its 9B Q8_0 arm read `aa6691ba9089`
  (matches local gfx1201; `cross-arch-9b` recorded on tree `32c0e879`). Fingon `hop9-check-261216` was still
  building (`JOBS=4`) at handoff; its GPU0 remains occupied by the unrelated resident llama-server (91 %
  VRAM), so the gfx1100 text arm stays owed — do not kill it. Poll `/tmp/hop9-build.log` on fingon when the GPU frees
  and run the same 9B arm (`HIP_VISIBLE_DEVICES=0 ROCBLAS_USE_HIPBLASLT=0 ...`, expect `aa6691ba9089`).

## 3. Standing rules (short form)

* **Delivery wins unless a measurement says otherwise**; union is default; never `--ours`/`--theirs` a
  region; never drop delivery code without asking.
* `fusion.cu`/`fusion.cuh` stay deleted — port upstream `fusion.cu` hunks into `ggml-cuda-try-fuse.cu`
  (T-80). Upstream's MoE cache stays separate and dormant (`--moe-cache-mib` default off; D302). `qwen4exp`
  delivery wins (D303). `0301` retired (D301).
* **BF16 is first-class (T-82)**: keep HOP-8 convention (F32-temp dispatch for BF16 results on HIP + F32
  fusion/bias guards) unless a measured native BF16 write-back is added; keep `type_a=bf16` support rows.
* Preserve HOP-6..HOP-9 unions: scheduler `hv_tensor_split_ids`; per-split copy-name parser compatibility;
  server tool-text token-array guards; MMVF `ne11_mmvf`+`nchannels_y`; signed-Q8 `mmq_i8x4` incl. swiglu;
  `STOP_TYPE_LIMIT_CONTEXT`; EAGLE3/DFLASH-only encoder-width guard; convert-scratch+prop_extra; norm
  `has_dst16`+`T_convert`; type-aware tile config/GQA-6 q8_0; NCCL delivery fallback+small heuristic+
  `nchannels_y`; HOP-9 shared `ggml-cuda-instrument.cuh`, `mm.cuh` fusion structs, `mmq-config.cuh`
  `mmq_args`/gate decls, `fattn-vec-quant.cuh` IQ4_NL, `fattn.cu` extended combine-results launcher, CMake
  FA_QUANTS defines on `fattn-rdna-policy.cu`.
* Text/hash arms: no `-lv`; census arms: `-lv 4`; never `-lv 3`. Pin `HIP_VISIBLE_DEVICES` (incl.
  `gate-hc-fusions` 3-GPU). Cap blocking commands with `timeout`. `llama-cli` always `--single-turn
  --no-display-prompt`. Never push upstream.
* Pre-existing owed: `gate-moe-promise.sh` fault arm; `test-backend-sched` view case; D303 PLE direct-conv /
  QSA row-list measurements; `gate-gdn-epi` q4k model absent; fingon gfx1100 9B arm; final re-cut
  `check-gen-docs.sh`; clef-2 text arm (no clef-2 GGUF on this box).
* `WORKLOG.md` rolled over to 2026-12-17: today's entries are in `WORKLOG.md`, earlier day
  `archive/worklog/WORKLOG-20261216.md` (19 entries, `261216.001-261216.019`).
