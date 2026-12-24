# PR #622 — prefill MoE up+gate split merge (r619)

**Submission.** PR #622 (`@zhq445078388`, base `v20-6a72ead81-r617`, applies cleanly to r618/r619): pure planner
`ggml/src/ggml-sched-moe-merge-plan.h`; `ggml_backend_sched_split_graph` merges same-layer prefill `MUL_MAT_ID`
up+gate pairs sharing activation input (`src1`) and routing ids (`src2`), so `ggml_cuda_mul_mat_q_pair_try_fuse`
(`pair=`) fires under `-cmoe`.  `down` (different `src1`), re-staged weight (PR #186), routing ids computed in the
split (issue #129) and layer change still split.  `GGML_SCHED_PREFILL_MOE_MERGE=1` default ON, `=0` legacy layout.
Meta `stage_input` declines a ring slot already claimed by a pending entry in the same split.

**Host fold.** Block `0012` (no block added/renumbered/retired); new offline test
`tests/test-sched-moe-merge-plan.cpp`; slab adaptation in `ggml_cuda_slab_stage_set` (re-derive the requested stage
region on the narrow->wide transition when the idle `set_stage_region` cleared it, so a merged prefill graph that fits
the narrow compute buffer still places a wide view and arms the Meta `stage_input` transport).

**Claim/mechanism check (Linux gfx1201 / ROCm 10.2; final tree `2427045b597f715a356cdbf7bc5dad911cac6b92`).**
Qwen4-35B-A3B UD-Q4_K_XL, `-cmoe -lme auto`, `-lv 4`:

| arm | splits (reserve pp/tg) | prefill fusions | text / KLD vs `MERGE=0` |
|---|---:|---|---|
| 1 GPU identity, `MERGE=0` | `120 / 42` | `pair=0/0` | baseline |
| 1 GPU identity, default | `81 / 42` (-39) | `pair=39/0` in_place | identical text; KLD `0.000000 / 100.000 %` (base PPL 5.4640) |
| 1 GPU `MOE_EXPERT_CACHE_MIB=4096`, default | `81 / 42` | `pair=0/39` staged | identical text; KLD `0.000000 / 100.000 %` (base PPL 5.4640) |
| 2-device `-sm tensor` identity, default | `81 / 42` | `pair=78/0` in_place | identical text; KLD `0.000000 / 100.000 %` (base PPL 5.4290) |
| 2-device `-sm tensor`, staged `MIB=8192`, default | `81 / 42` | `pair=0/78` staged | text identical; `GGML_SCHED_PIPELINE_BUFS=1` also `pair=0/78` clean |
| 2-device `-sm layer`, staged `MIB=8192`, default | `82 / 43` | `pair=0/39` staged | text identical |

The 40-layer Qwen4 model sees `-39` splits (one per layer; the submission's `-47` is its 48-layer Flash-Next model).
`llama-bench -p 1024 -n 64 -r 2 -b 2048 -ub 2048 -sm none` on Qwen4 Q4_K_XL 1 GPU (`-ncmoe 40`, pins
`ROCBLAS_USE_HIPBLASLT=0 MOE_EXPERT_HEATMAP=load`, interleaved ABBA): identity pp1024 ~4200 -> ~4325 t/s (+2-3 %),
tg64 flat (~93 t/s); staged partial-pool runs also read identical text and pair fusion active.  The submission's
Windows 11 / 2x/1x R9700 arms (+2.19..+9.95 % PP) remain theirs.

**Adaptation discovered by the gate.**  `gate-stage-keepup.sh` section G initially failed (`set=0 served=0`) on the
Qwen3.6-35B-A3B Q4_K_M 2-device `-sm tensor` shape: the merged prefill graph now fits the existing narrow compute
buffer, so no wide `work_alloc` re-placed a wide view and the stage region stayed cleared; `h2d_stage_buffer` refused
the slot and the scheduler fell back to used-expert staging.  The slab fix above restores the Meta `stage_input`
in-place transport: section G reads `set=468 served=468 declined=0`, and the full gate passes A-G.

**Validation.**  `validate-set.sh` PASS; whole-set `all` build rc 0; `test-sched-moe-merge-plan` PASS;
`check-shlib-symbols.sh` 16/16; `check-gen-docs.sh` OK; `check-windows-portability.sh` clean;
`check-offline-tests.sh` PASS (4 environment-exempt); canonical `gate-prefill-logits.sh` `0.000000 / 100.000 %`;
MoE identity/staged/tensor A/B vs `GGML_SCHED_PREFILL_MOE_MERGE=0` `0.000000 / 100.000 %`; `gate-host-pool.sh` 60/60;
`gate-stage-keepup.sh` PASS A-G; `gate-sched-prefetch.sh` PASS; `gate-two-lane-prefill.sh` PASS 15/15;
`gate-moe-promise.sh`, `gate-moe-residency-repro.sh --quick`, `gate-spec-purity.sh --no-probe --no-four-axis`,
`gate-meta-slot.sh`, `gate-gather-mask.sh` 10/10, `gate-fusion-alias-copy.sh`, `gate-host-expert-text.sh --quick`,
`test-backend-ops -o MUL_MAT_ID` 1793/1793 PASS; coherence 4B `111 chars sha=7e6229b260f6` (1/3 GPU); cross-arch
carrier builds rc 0 on gfx1100 (`fingon`, 9B `116 chars sha=0fcee4c7c9cb`) and gfx1151 (`radiance`, 4B
`111 chars sha=7e6229b260f6`), both `test-sched-moe-merge-plan` PASS; GPU journal clean.

Record: `WORKLOG.md` 261223.030; `patches/README.md` 261223.030; `INVARIANTS.md` r619; `CONTRIBUTORS.md`; `DIAGNOSTIC.md` §2; `scripts/numeric-defaults.tsv`; archive `archive/work/pr-622-prefill-moe-up-gate-merge-r617/`.
