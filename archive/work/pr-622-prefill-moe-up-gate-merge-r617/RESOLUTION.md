# RESOLUTION — PR #622, prefill MoE up+gate split merge to unlock the backend pair fusion, promoted r619

**Status: PROMOTED (2026-12-23, r619).**  Contributor PR #622 (`@zhq445078388`) adds a pure planner header
`ggml-sched-moe-merge-plan.h` and merges same-layer prefill `MUL_MAT_ID` up+gate pairs that share activation
input (`src1`) and routing ids (`src2`) into one split in `ggml_backend_sched_split_graph`, so the existing
`ggml_cuda_mul_mat_q_pair_try_fuse` (`pair=`) fires under `-cmoe` on identity and staged/overflow tables.
`down` (different `src1`), a re-staged weight (PR #186), routing ids computed in the split (issue #129) and a
layer change still split; `GGML_SCHED_PREFILL_MOE_MERGE=1` default ON, `=0` restores the legacy per-op layout.
The Meta `stage_input` form declines a ring slot already claimed by a pending entry in the same split (a merged
split with two host weights at `stage_n_slots == 1`) so the caller takes the normal copy path.

**Assessment.**  Sound and accurate on the mechanism.  The submission's Windows 11 / 2x/1x R9700 arms are theirs;
Linux ROCm 10.2 / gfx1201 validation was completed here.  On Qwen4-35B-A3B UD-Q4_K_XL (`-cmoe -lme auto`, `-lv 4`)
the prefill reserve split count drops `120 -> 81` (-39, one per layer for the 40-layer model) with `pair=39/0`
in_place (1-GPU identity) and `pair=0/39` staged (`MOE_EXPERT_CACHE_MIB=4096`); 2-device `-sm tensor` reads
`pair=78/0` in_place and `pair=0/78` staged (also `GGML_SCHED_PIPELINE_BUFS=1` clean, `pair=0/78`), 2-device
`-sm layer` staged `pair=0/39`, and `GGML_SCHED_PREFILL_MOE_MERGE=0` restores `splits=120/42`, `pair=0/0`.  Greedy
text is identical across the merge arms on every shape.  Prefill-logit A/B against `=0` is **0.000000 / 100.000 %**
(base PPL 5.4640) on both the 1-GPU identity and `MOE_EXPERT_CACHE_MIB=4096` staged points, and **0.000000 / 100.000 %**
(base PPL 5.4290) on the 2-device `-sm tensor` point; the point is non-vacuous (`pair=40/0` vs `0/0`, splits `82` vs `122`).

**Integration adaptation.**  Folded into block `0012` (no block added/renumbered/retired): the new pure header,
the `ggml-backend.cpp` split merge, the `ggml-backend-meta.cpp` pending-slot guard, and the new offline
`tests/test-sched-moe-merge-plan.cpp` (CMake-registered).  **One slab arming defect was exposed by the merge and
fixed:** the merged prefill graph on the 2-device `-sm tensor` gate shape now fits the existing narrow compute
buffer, so the graph allocator did not re-place a wide view and the idle `set_stage_region()` call had cleared
`s.stage_region`; `h2d_stage_buffer` returned NULL and the Meta `stage_input` in-place transport never engaged
(`gate-stage-keepup` section G failed with `set=0`).  `ggml_cuda_slab_stage_set()` now re-derives the requested
stage region on the narrow -> wide transition when `stage_region == 0`, so `llama_context` sees
`slab_stage_region() > 0` and drops the narrow compute buffer even when the merged prefill graph fits in it; section G
reads `set=468 served=468 declined=0` and the full gate passes A-G.  The submission's patch and README are preserved
verbatim here.

**Validation (r619 tree `2427045b597f715a356cdbf7bc5dad911cac6b92`, derived tip `56ec7dbf8`, release
`v20-6a72ead81-r619`).**  `validate-set.sh` PASS (strict 21/21, tree match, closure 4 within ratchet 32, rung 0
unexplained / 0 moved / 2 new, hub churn 0, credit 0 debt, check 14 OK); whole-set `all` build rc 0;
`test-sched-moe-merge-plan` PASS; `check-shlib-symbols.sh` 16/16; `check-gen-docs.sh` OK;
`check-windows-portability.sh` clean; `check-offline-tests.sh` PASS (4 environment-exempt); canonical
`gate-prefill-logits.sh` **0.000000 / 100.000 %**; MoE identity/staged/tensor A/B vs `GGML_SCHED_PREFILL_MOE_MERGE=0`
**0.000000 / 100.000 %**; `gate-host-pool.sh` **60/60** (`ref`/`dio`/`nodisk`/`fail`/`late`/`pinlate`/`pin0`/`tsplit`/
`tsplitnosink` all `156 chars sha=83d058e8af9c`); `gate-stage-keepup.sh` PASS A-G (`set=468 served=468 declined=0`);
`gate-sched-prefetch.sh` PASS; `gate-two-lane-prefill.sh` PASS 15/15; `gate-moe-promise.sh` PASS (`seq` + `fault`
`595 chars sha=c16ca3874bc2`); `gate-moe-residency-repro.sh --quick` PASS (claim 4/4 `86b796d314e3`, rows-host 4/4,
acceptance 0.68836); `gate-spec-purity.sh --no-probe --no-four-axis` PASS (`7faa30b876f7` / `9fde951db8b9`);
`gate-meta-slot.sh` PASS (`plain`/`mtp_fused`/`plain_chain` `568 chars sha=50ef4385ff0b`); `gate-gather-mask.sh` 10/10;
`gate-fusion-alias-copy.sh` PASS; `gate-host-expert-text.sh --quick` PASS (`337 chars sha=bed4f0c88454`);
`test-backend-ops -o MUL_MAT_ID` 1793/1793; coherence Qwen3.5-4B Q8_0 n24 `111 chars sha=7e6229b260f6` on 1 GPU and
3-GPU tensor; cross-arch carrier builds rc 0 on gfx1100 (`fingon`, tree `2427045b`, `test-sched-moe-merge-plan` PASS,
9B coherence `116 chars sha=0fcee4c7c9cb`) and gfx1151 (`radiance`, tree `2427045b`, `test-sched-moe-merge-plan` PASS,
4B coherence `111 chars sha=7e6229b260f6`); GPU journal clean over the gate windows.  Full measurement record:
`benchmarks/2026-12-23-pr622-prefill-moe-up-gate-merge.md`.

Submission files: `README.md`, `0001-ggml-sched-merge-prefill-MoE-up-gate-splits-to-unloc.patch`.

Record: `WORKLOG.md` 261223.030; `patches/README.md` 261223.030; `INVARIANTS.md` r619; `CONTRIBUTORS.md`;
`DIAGNOSTIC.md` §2; `scripts/numeric-defaults.tsv`; block `0012`; release `v20-6a72ead81-r619`.
