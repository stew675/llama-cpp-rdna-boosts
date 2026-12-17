# HANDOFF — read this first in a new session

**Rewritten at the end of every session.** If this file and `LEDGER.md` disagree, the ledger wins and this file
is stale — fix it before starting.

---

## 0. The one-line state

**Campaign opened 2026-12-16 on branch `rebase-261216` of the delivery repo.** New upstream snapshot
`c4b6890f8` (348 commits ahead of base `8e821c729`). **HOP-0..HOP-9 are DONE** (264/348 commits); HOP-9 was
validated and closed on tree `32c0e879e093e044fcaf7c78c085b574f66648d9` (carry tip `c3465177e`, 25 commits
`f6b187654..f5b4584c7`). No structural re-cut yet — **HOP-10 is the REQUIRED re-cut** (`common.cuh` split at
`ca230f755`).

| | |
|---|---|
| delivery set | `v20-8e821c729-r545`, tip `5c0a68813`, tree `263860adbb3ed340387c919573c44a448387682d`, 20 official `0000`–`0019` + temporary `0300`, no optional, no `0301` |
| new upstream snapshot | `c4b6890f8` (`origin/master`, 2026-12-16); `master` in `~/llama.cpp` ff'd to it |
| campaign branches (in `~/llama.cpp`) | `rebase-261216/carry` = `c3465177e` (tree `32c0e879`, clean HOP-9 rung, build matches); `rebase-261216/up` = `f5b4584c7` (HOP-9 anchor); `rebase-261216/hop9-wip` = stale checkpoint `3e6264c6c`; `rebase-261216/set` = not cut; `rdna-boosts` = released fork branch (untouched) |
| delivery repo branch | `rebase-261216` (keep `main` stable; merge back at the very end) |
| remote boxes | `halo`: branch `hop9-check-261216` = `c3465177e` (tree `32c0e879`), build OK, 9B text `aa6691ba9089` (matches gfx1201); `fingon`: branch `hop9-check-261216` = `c3465177e`, build was in progress (`JOBS=4`) at handoff, GPU0 resident `llama-server` still 91% VRAM so gfx1100 9B arm still owed — do not kill it. |
| evidence | tree `32c0e879...`: `~/.cache/rdna-boosts/evidence/32c0e879.../`; HOP-9 logs `~/.cache/rdna-boosts/hop9-logs/` |

## 1. THE NEXT ACTION — start HOP-10 (`f5b4584c7..c873d177e`, 35 commits; REQUIRED re-cut)

Work in `~/llama.cpp`. Verify clean first (`git status --short | wc -l` = 0, HEAD on
`rebase-261216/carry` at `c3465177e`, tree `32c0e879`). Then:

```bash
cd ~/llama.cpp
git branch -f rebase-261216/up c873d177e
cd ~/llama-cpp-rdna-boosts
wip/upstream-rebase-261216/tools/hop.sh f5b4584c7..c873d177e
```

HOP-10's key commits (see `HOP-PLAN.md` / `HOP-PLAN.tsv`): `e80a04cbb` (hc_pre weights inside kernel,
qwen4exp/hc block 0010), **`ca230f755` (#280, CUDA split up `common.cuh` — the structural stop: ~1 384 lines
move into `common-{arch,context,fastdiv,float,launch,math,reduce}.cuh`; delivery owns +1 765 lines in
`common.cuh` plus `common-rdna-host.cuh` and cone headers — T-81/D304)**, `b046a8d2d` (Hadamard-folded
weights for Qwen4-Exp, delivery wins/measure D303), `a16e31ea3` (fuse BF16 rope with F32 cast,
`rms_norm_mul_rope`; `fusion.cu` deleted -> `ggml-cuda-try-fuse.cu`, T-80), plus 31 other commits in the
range. Resolve per PROCEDURE Q1/Q2/Q3: union default; **take upstream's split, re-home every delivery
addition into the matching new header, preserve every delivery symbol/body, do not flatten the split back**
(D304). If a delivery arm cannot be re-homed without changing its mechanism, stop and ask. `preserve.py` +
full build + FA/MM op matrix + KLD + gates on the final tree; `fusion.cu/cuh` stay deleted (T-80).
Then the **required re-cut** per PROCEDURE §6 (after the carry point, or at the structural stop if needed):
`rebase-261216/set` from `rebase-261216/up`, `apply-all.sh`, resolve block by block in the SOURCE tree
(never hand-edit patches), require `set` tree == `carry` tree, then `make-patches.sh`, `make-release.sh`,
`validate-set.sh`, `check-rung-file-sets.py`, `check-credit.sh`. Note HOP-9 added one delivery file
`ggml/src/ggml-cuda/ggml-cuda-instrument.cuh` (shared temporary instrumentation counters; `preserve.py`
counts 1 188 delivery-added files) — it will need a block assignment in the re-cut. Ask the maintainer before
any block-structure change; no new block/renumbering without approval.

Per-hop ladder on the final HOP-10 tree: `preserve.py --before f5b4584c7 c3465177e --after c873d177e <new
carry tip>`; `~/bin/build-llama-rocm`; coherence 4B Q8_0 3-GPU `-sm tensor` seed 42 (`1c5d32ac537d`);
`gate-prefill-logits.sh` canonical (`0.000017 / 99.922 %`, never `--record`); `test-backend-ops -o
FLASH_ATTN_EXT -o MUL_MAT -o MUL_MAT_ID` + touched ops; gates AGENTS names for touched files (`gate-tq`,
`gate-hc-fusions` with `HIP_VISIBLE_DEVICES=0,1,2`, `gate-ple-conv`, `gate-qwen4exp-quant-coherence`,
`gate-qsa-multiseq-purity`, `gate-meta-slot`, `gate-mixed-kv` if FA/tile touched, `gate-norm-rows-alias` for
BF16 rope/norm fusions); T-3/T-74 with left = delivery set tip `5c0a68813`; cross-arch 9B Q8_0 `aa6691ba9089`
on halo (fingon if GPU0 frees); `scripts/check-gpu-faults.sh`; record every PASS with
`scripts/gate-evidence.sh record --tree <tree>`.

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
