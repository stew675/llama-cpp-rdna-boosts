# HANDOFF — r400, Phase 4/5 (the GPU work): start here

Written 2026-12-01 at the end of session 13.  Read [`HANDOFF-r400.md`](HANDOFF-r400.md) for the brief's shape
(it is still the authority on *what* the release owes), then this file for *where it stands* — §2.1 and §2.2 of
that file are DONE, §2.3 is not.

---

## 1. State — verified, do not re-derive

| item | value |
|---|---|
| `~/llama.cpp` `master` | `81a22ceb7` — the snapshot tip, pristine, never commit on it |
| `rebase-261130/carry` | `de6e56f62`, tree **`ed8163a38`** — **the TREE ORACLE**, untouched this session |
| `rebase-261130/recut` | 19 commits from `81a22ceb7`, tip **`13bcd05d5`**, tree **`ed8163a38`** (exact) |
| `optional-0100` | `10afff56c` (parent `13bcd05d5`), tree `5f9a7dae4` |
| `optional-0101` | `51ef279e0` (parent `13bcd05d5`), tree `b9c60d96c` |
| `optional-both` | `13bcd05d5` + both, tree **`511324749`** (the cumulative `--include-optional-all` tree) |
| `release.json` | `v18-81a22ceb7-r400`, base `81a22ceb7`, `n_blocks` 18, `n_temporary` 1, `n_default` 19, `tip` `13bcd05d5`, `tree` `ed8163a38`, `optional_tree` `511324749`, per-artifact sha256 recorded |
| builds | `build-rocm` (default tree, build **12885**), `build-rocm-fa12` (0101 + `FA_QUANTS` extended by the three q8_0 mixed pairs), `build-rocm-famixed` (both optionals, default FA_QUANTS), `~/llama-scratch/build-rocm-optional` (gate-47 tree) |
| delivery repo | **NOTHING COMMITTED** by design: `patches/`, `release.json`, `rdna-boosts-all.patch`, `optional/*`, `patches/FILE-SET-RETIREMENTS.tsv`, `TODO.md`, `WORKLOG.md` and `wip/` are working-tree changes.  The release commit/tag/push waits for the maintainer's word (Phase 6) |

**`~/llama-scratch` holds `stash@{0}`** ("r400 gate-optional-build: parking pre-existing scratch changes") —
someone's earlier scratch work was stashed to let gate 47 run.  Do not drop it blindly; restore it with
`git -C ~/llama-scratch stash pop` when the scratch tree is free.

## 2. What is DONE (green, with the evidence)

* **Tree oracle exact**, block closure **0**, `check-block-closure.py` CLOSED.
* **`scripts/validate-set.sh` OK** — checksums, base tree, strict `git am` of all 19 (and of both optional
  artifacts on the default tree), conflict-marker scan, system headers, hygiene (check 11), the
  `<stdexcept>` clause, block closure, and check 9's file-set reconciliation (`0 unexplained, 284 explained`).
* **Whole-set `all` build at the re-cut tip** (`build-rocm`, build 12885) and **`check-shlib-symbols.sh` 29/29**.
* **`gate-optional-build.sh` (gate 47) PASS** on tree `511324749`.
* **`gate-mixed-kv.sh` (0101's own gate) PASS 14/14** — on `build-rocm-fa12`, i.e. a build whose
  `GGML_CUDA_FA_QUANTS` includes `q8_0-q4_0;q8_0-q5_0;q8_0-q5_1`.  **That build config is the artifact's
  requirement** (see 3.3) and it is the config the gate must be run on.
* `check-windows-paths.sh`, `check-windows-portability.sh --diff-from 81a22ceb7`, `check-credit.sh`.

## 3. What is LEFT, and the three things that will bite

### 3.1 Phase 4 — the MTP four-axis gate (the brief's §2.2; run it BEFORE anything is tagged)

`benchmarks/mtp-adaptive-methodology.md`, Protocol A, **four axes = reasoning / prose / code / recall**, `-n 3000`
(floor 2000), seed 42, temp 0, `--reasoning on` for the reasoning axis only, `--spec-type draft-mtp` vs `none` on
the same build, and (the r319 rule) the whole protocol on **3 devices `-sm tensor`** for **both** cache types
(bf16 and q8_0).  Pass: `-lv 4`'s `draft acceptance` / `acc per pos` **>= ~0.45 at pos 1 on prose** (0.0 = a
verify/logit divergence, not tuning) and `draft-mtp` Generation t/s **>= `none`** on every axis.  The exact
command line is in `HANDOFF-r400.md` §2.2.  Record `-n` with every number, put the table in `benchmarks/` and
the WORKLOG.  Alongside: `scripts/gate-spec-purity.sh` (q8_0 + bf16 manifests + its `--control`) and
`llama-batched-bench -npl 1,4,8`.

Harness: `HIP_VISIBLE_DEVICES=0,1,2`; text arms take **no `-lv`**, census arms `-lv 4`, never `-lv 3`;
`--single-turn --no-display-prompt`; everything inside `timeout`; `-t 8`; never benchmark in parallel; a
fresh-process comparison needs `ROCBLAS_USE_HIPBLASLT=0`; a MoE A/B needs `MOE_EXPERT_HEATMAP=load`.

### 3.2 Phase 5 — the rest of the H2 ladder (`MANIFESTS.md` → Release gates)

The four coherence text arms (`1c5d32ac537d` 4B 1 GPU `-sm layer`; `1c5d32ac537d` 4B 3 GPU `-sm tensor`;
`9d322259ff60` 27B UD-Q4_K_XL 2 GPU; `627b2ebd7792` 35B-A3B `-ncmoe 24` 2 GPU **and** 3 GPU `-sm tensor`; flint
`8ec5510e801e` on `-sm layer` / `-sm relaxed-tensor`), `scripts/gate-prefill-logits.sh` (`-0.000000` / 100 %),
the op matrix on **one** device with `-j 8` (`FLASH_ATTN_EXT`, `MUL_MAT` 2876, `MUL_MAT_ID` 1097), `check-gpu-faults.sh`,
`check-gen-docs.sh`, `check-offline-tests.sh` (gate 49), `preserve.py` PASS, and T-50's `nm -D` check (must NOT
find `..._tile_shall_use_sparse` while `..._mma_f16_shall_use_sparse` is present).

### 3.3 The three things that will bite

1. **0101 needs a build config.**  With the default `GGML_CUDA_FA_QUANTS` the three mixed pairs are NOT compiled,
   and 0101 then (correctly) stages both operands to f16 — so the mixed arms of its gate cannot be exercised and
   the gate will "pass" vacuously.  Build with
   `EXTRA_CMAKE_FLAGS='-DGGML_CUDA_FA_QUANTS=q4_0-q4_0;q4_1-q4_1;q5_0-q5_0;q5_1-q5_1;q8_0-q8_0;bf16-bf16;f16-f16;iq4_nl-iq4_nl;f8_e4m3-f8_e4m3;q8_0-q4_0;q8_0-q5_0;q8_0-q5_1'`
   (that is `build-rocm-fa12`).  Document it in `optional/mixed-kv/README.md` if it is not there yet.
2. **The re-cut's reconstruction is `recut-tools/rebuild_chain.py`, and it is now line-attribution based.**  If a
   future oracle changes, re-read that file's header: `OWNER`, `DELETE`, `FLOOR` and the introducer walk are the
   whole method.  Two traps it already absorbed: `git merge-file` drops definitions (T-2 — do not go back to it),
   and the walk must be seeded from the OLD BASE or block 0000 owns every file's upstream body.
3. **`check-rung-file-sets.py`'s transition label.**  `validate-set.sh` calls it with no `--old`, so it compares
   against the newest **tag**; the r400 rows are therefore labelled `v18-919794500-r383`.  When r400 is tagged,
   the *next* release's rows must use `v18-81a22ceb7-r400`, and the 14 rows whose `from` is an older release stay
   expired-but-harmless.

## 4. Open items the maintainer already has

* **`TODO` #411** — prune the FA instance set to the pairs a cache can reach (V ≤ K, no f16/bf16 mixing): 31 of
  81 pairs, 1987 -> ~837 instance files.  **Deferred on purpose**: it is a packaging and re-base-surface win, NOT
  a build-time win (the default build compiles only the 9 diagonal pairs), and it is a tree-wide change that
  would have invalidated this cut.  The three coordinated edits are named in the row.
* **`TODO` #410** — `LLAMA_SEQPAR` declines under `-sm relaxed-tensor`; stays declining (a census line says so).
* The r400 re-cut carried **no** behavioural change to the delivery's kernels: every difference from r385 is
  upstream's, the block partition, or one of the two optional artifacts.

## 5. Docs still owed at the cut (Phase 3's item 7, not started)

`patches/README.md` (block 0004's instance-set note — the typed per-pair set and the 12 retired per-head names;
block 0007's fact that it now carries the FIVE split definitions; block 0001's `common.cuh` carry-only content),
`MANIFESTS.md` / `BASELINE.md` current-state headers (base `81a22ceb7`, the 19/18/1 counts),
`README.md`'s consumer section for r400 (a major restructure plus a large upstream re-base), `INVARIANTS.md`
(the `PER_DEVICE` boundary measurement; `0300`'s arch gate relaxing exactly the amax row; the 0101 guard's
`tile_type_op` F16-override trap), `CONTRIBUTORS.md` unchanged (block 0009's authorship is preserved in the
re-cut), `optional/mixed-kv/README.md` (the build configuration the artifact needs).
Then: the release commit, the tag `v18-81a22ceb7-r400`, `main` merged and pushed, `scripts/fork-refresh.sh
--build --gates --push` (personal fork only, prove `gh api .../branches/rdna-boosts --jq .commit.sha` ==
`release.json.tip`), the radiance worker's images, and `scripts/build-containers.sh --verify-only`.
