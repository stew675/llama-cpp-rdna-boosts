# HANDOFF — D103 (`A135`, `62d6c8cb3`): status, and the prompt for the next session

**Status: DECIDED, not implemented.**  The ladder is clean at `rebase-261130/carry` = `8b9a7f94c` (tree
`6b49c8aec`), no `MERGE_HEAD`, no half-resolved merge, no branch created.  The resolution is `DECISIONS.md`
§"D103 — THE RESOLUTION"; the position paragraph is `COLD-START.md`'s first section.  This file exists so the
next session's opening prompt is one paste away — **the prompt itself is the fenced block below** (it is also
reproduced in `WORKLOG.md` 261130.014's closing note).

Why the handoff: the merge is one function (`ggml_backend_sched_copy_input`) with 5 conflict regions and a
correctness contract (`which copies must report an async host read`) that took a full session to establish and
is now written down.  Nothing is in flight; nothing needs undoing.

```text
CONTINUE the r383 delivery re-base campaign — hop 2, the D103 merge (A135), then resume the climb.

Work in ~/llama-cpp-rdna-boosts (branch rebase-261130) and ~/llama.cpp.  Do NOT push, tag or publish images —
a hop is not a release.  Do not re-litigate any closed decision.

READ FIRST, IN THIS ORDER

1. wip/upstream-rebase-261130/COLD-START.md — the position paragraph is current and states the next action.
2. wip/upstream-rebase-261130/DECISIONS.md — §"D103 — THE RESOLUTION": the per-region resolution, the bool
   contract, and the pre-merge reference shas.  That section, not this prompt, is the authority.
   D103's "the STOP, characterised" above it explains why it is a decision at all.
3. wip/upstream-rebase-261130/README.md §0, §0.1, §0.2 — the directive, THE DIRECTION RULE ("we ADD upstream, we
   never REPLACE the delivery") and preserve.py.
4. wip/upstream-rebase-261130/LEDGER.md — the A080-A134 rows (4 unions: A089, A102, A106, A131), the `fixups`
   row, the `retire` row, the A135 row, "the climb's three findings", and the carried-forward obligations.
5. wip/upstream-rebase-261130/TRAPS.md Part 1 (merge mechanics) and Part 3 (measured facts).
6. INVARIANTS.md r385 (why a resolution can be silently incomplete, and the T-6 positional-shift trap) and
   r384-wip (the reverse-delta attribution method, for the next B).

STATE (verify in 30 seconds)

  ~/llama.cpp master                  = 81a22ceb7bf3026860664cc08d8918849c7ad65d   (pristine; never commit on it)
  rebase-261130/carry                 = 8b9a7f94c   (tree 6b49c8aec)   <- clean, no MERGE_HEAD
  rebase-261130/recut                 = aa463c85b   (tree 2026bee3d)    <- hop 2's re-cut, one hop stale by design
  delivery repo HEAD                  = the 261130.014 addendum commits
  release.json                        = v18-d35dc4d9e-r385, base d35dc4d9e, tip 7f4b20cca, tree 2026bee3d
                                        (patches/ and release.json are UNCHANGED by the A work, D110)
  build                               = current at carry (build-rocm, green)

If `git status --short` shows unmerged paths, a MERGE_HEAD or an `am` in flight, stop and repair first.

THE TASK

1. `git merge --no-ff --no-edit 62d6c8cb3` — it conflicts in ONE file, ggml/src/ggml-backend.cpp, 5 regions.
   Resolve exactly as DECISIONS.md §"D103 — THE RESOLUTION" says.  The three things to get right:
   * the signature becomes `bool ... copy_input(sched, split, input, ggml_backend_sched_copy_state & st)` (both
     sides' change), and upstream's fast path goes in as an early `return true` branch BEFORE the delivery's
     input branch;
   * the delivery's whole `else { ... }` block (pipeline in-place consume, Meta stage_input ring, the five
     moe_cache_* hooks, the pruned copy_experts, the set_tensor_async tail) stays whole with every `return;` ->
     `return false;` — those sources are the read-only host expert master / model weights, not per-ubatch host
     buffers;
   * `host_read_pending |= ggml_backend_sched_copy_input(sched, split, input, st);`
2. RE-ADD the `pipeline_parallel` synchronize in src/llama-context.cpp's process_ubatch reuse path that upstream
   deletes (D103 sub-question 2: the delivery's async-input ring does not cover the destination side).
3. Build `~/bin/build-llama-rocm` (the all profile).  Then run the evidence table in D103's resolution:
   4B 1-GPU -sm layer and 3-GPU -sm tensor -> 100 chars sha=1c5d32ac537d; the 27B 2-device -sm layer
   pipeline-parallel arm -> 91 chars sha=9d322259ff60 (its -lv 4 census must still say "pipeline parallelism
   enabled", sched copies = 4); the 35B-A3B -ncmoe 24 -sm layer arm -> 89 chars sha=627b2ebd7792; the
   set_tensor_async snapshot guarantee with GGML_CUDA_ASYNC_INPUT=0 as the control at -ub 1 and -ub 8 (N repeats,
   one sha); decode t/s on 3 shapes with GGML_CUDA_ASYNC_INPUT_BATCH=0 as the control;
   scripts/gate-prefill-logits.sh; scripts/check-gpu-faults.sh.
4. Record: the ledger A135 row (PORT, union, with the numbers), D103 -> DECIDED with the evidence, a WORKLOG.md
   entry (today's date, YYMMDD.VVV), COLD-START.md's position paragraph.  Commit the delivery repo's docs (no
   patch/release.json change -> no revision, D110).
5. Then continue the climb from A136: one merge per step, a ledger row each, preserve.py at the hop, and the
   whole-set build after any union that touches a delivery-owned function (INVARIANTS.md r385).  The next OPEN
   decision is D104 (ord 159, 94a1e4b72, the FA data-loading refactor — the campaign's largest single port), so
   the ladder stops around A158.  An OPEN entry at your stop point means STOP AND ASK, with the collision
   characterised (probe, measure its shape, git merge --abort, write "the STOP, characterised", ask).

HARNESS (unchanged)

One source path (~/llama.cpp, ~/bin/build-llama-rocm, the all profile — never a second worktree; ccache keys on
the path).  Pin HIP_VISIBLE_DEVICES on every arm (0 / 0,1 / 0,1,2).  Text/hash arms take no -lv; census arms take
-lv 4; never -lv 3.  llama-cli needs --single-turn --no-display-prompt and everything goes inside timeout.  Never
benchmark in parallel; -t 8.  Pin MOE_EXPERT_HEATMAP=load on a MoE A/B and ROCBLAS_USE_HIPBLASLT=0 on a
fresh-process comparison.  Never set EXTRA_CMAKE_FLAGS=-DCMAKE_HIP_FLAGS=... .

DO NOT

- Do not push, tag, publish or build container images; do not force-push rdna-boosts.
- Do not retire the pipeline_parallel bracket or re-add GGML_SCHED_EVENTS — both are decided (D103).
- Do not "simplify" the delivery's copy_input paths away because upstream's are cleaner: the staging transport,
  the Meta stage ring and the expert ladder are measured mechanisms (PROCEDURE §0, AGENTS rule 13).
- Do not hand-edit patches/; regenerate, and fix attribution with git rebase -i.
- The next B owes the FILE-SET-RETIREMENTS.tsv row for the retired GGML_SCHED_EVENTS (block 0000).

Report findings to the maintainer before any delivery-affecting commit, and stop and ask at a D104 stop.
```
