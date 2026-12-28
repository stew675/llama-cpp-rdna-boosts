# HANDOFF — campaign `upstream-rebase-261227`

**Updated 2026-12-28: campaign climb COMPLETE through snapshot `96585a55b`, final re-cut prepared and verified;
promotion awaits the maintainer's approval.**  If this file and `LEDGER.md` disagree, the ledger wins.

## 0. One-line state

HOP-0/1/2/3/4 are DONE.  Final delivery set re-cut on pristine `96585a55b` at tree
**`83bb8dc837e473ca18a4c1e861b620f4b2fc17fc`** (set tip `a02ef6e47`; derived release tip `b72faa48b`);
`release.json` is **`v20-96585a55b-r677`** (base `96585a55b`, base_tree
`df62369cce6e7bd3ca402a48988487746f25455c`, 20 official + 0300 = 21 blocks, 0 optional, block structure
unchanged).  `rebase-261227/up` = `96585a55b`; `rebase-261227/carry` tree == set tree; `main` and `rdna-boosts`
untouched (`rdna-boosts` still `6a7539b8c`).  No release, tag, push, fork-branch refresh, container publish or
`main` merge happened.  **Promotion is the maintainer's decision (D603 OPEN).**

| | |
|---|---|
| delivery repo branch | `rebase-261227` (records commit pending at handoff; not merged; `main` = `v20-9c6a37dab-r674`) |
| `~/llama.cpp` | clean on `rebase-261227/set` = `a02ef6e47` (tree `83bb8dc8`); `up` = `96585a55b`; `carry` tree == `83bb8dc8`; `rdna-boosts` untouched `6a7539b8c` |
| release.json | `v20-96585a55b-r677`; base `96585a55b`; base_tree `df62369c...`; tree `83bb8dc8...`; tip `b72faa48b` |
| build | `build-rocm` whole-set `all` rc 0 at tree `83bb8dc8` |
| blockers | ALL GREEN: `gate-hc-base-copy` (block 0006 cache zombie-reuse fix + attributed anchor `a6aa7c878368`), `gate-gdn-epi` (`GPU_MERGED=0,1,2`), `gate-hc-fusions`, `gate-kv-residency`, `gate-prefill-fairness`, `gate-prefill-duty`, `gate-fast-topk-penalties` (library pin added) |
| final-tree checks | validate-set PASS, rung OK (0 unexplained/moved/new), credit PASS, gen-docs OK, shlib 16/16, offline tests PASS (4 env-exempt), check-groups 41244 PASS, coherence `7e6229b260f6` (1 GPU + 3-GPU tensor), canonical KLD 0.000000/100%, FA 8095/8095 x3, width probe PASS |

## 1. What was resolved this session

- **`gate-hc-base-copy`**: failure reproduced on r674 (pre-existing, not re-base).  Text anchor moves attributed by
  release bisect to r537 (PR #513 Q8_1 block sum), r567 (audit A2 Q8_0-up fused HC mixer), r584 (issue #592
  few-row WMMA W=9..16) -> new anchor `a6aa7c878368`.  Census dead pile attributed to r549 PR #550's eager
  `pool_stack_kill` on overlap invalidation; fixed in block `0006` (zombie-mark + per-stream best-fit buffer
  reuse, foreign streams zombie-only, all released at graph end).  Full gate PASS; evidence on tree `1339d5f6`.
- **`gate-gdn-epi` merged arms**: the Qwen4 Q8_0 56.7 GiB model needs the gate's `GPU_MERGED=0,1,2` pin; PASS.
- **Unrun gates**: `gate-hc-fusions`, `gate-kv-residency`, `gate-prefill-fairness`, `gate-prefill-duty` PASS,
  recorded on tree `1339d5f6`.
- **HOP-3 remaining**: `a83f1919f` (compiler guard union, preserve FA 7742) and `fd36a77cf` (sampling union keeps
  delivery fast path/penalty arm/census; upstream candidate path gated on `!fast && fast_k > 0`; gate pin).  PASS.
- **HOP-4**: 6 SYCL/OpenCL/GDN commits carried; fixed upstream HOP-4 GDN test cases' positional signature drift
  against the delivery `test_gated_delta_net` (`K=1` explicit) in block `0000`; final re-cut at `96585a55b`.
- Records: `WORKLOG.md` 261228.001, `INVARIANTS.md` r676/r677, `GREEDY-PURITY.md` §138/§139, `patches/README.md`
  261228.001, campaign `LEDGER.md`/`DECISIONS.md`/`NEXT-SESSION-PROMPT.md`.

## 2. Exact next actions

1. **Maintainer approval gate**: present the campaign result and the two review findings for a decision before
   any promotion:
   - block `0006` fix (PR #550 cache zombie-buffer reuse; no new knob, arithmetic unchanged);
   - block `0014` sampling union + `gate-fast-topk-penalties.sh` `ROCBLAS_USE_HIPBLASLT=0` pin (T-23);
   - block `0000` GDN test-case signature mapping + `gate-hc-base-copy.sh` anchor update.
   Confirm whether to promote `rebase-261227` (`v20-96585a55b-r677`) to `main` and run the release
   sequence (tag, fork `rdna-boosts` refresh, off-host container build + verify).  **Do not tag/push/merge
   before that approval.**
2. If promotion approved: merge `rebase-261227` to `main`, tag `v20-96585a55b-r677`, push to delivery origin,
   run `scripts/fork-refresh.sh --push --yes`, wait for the radiance worker container build and run
   `scripts/build-containers.sh --verify-only`, record release evidence/actions in WORKLOG.
3. No open code blockers.  Keep `~/llama.cpp` clean; no push to upstream `ggml-org/llama.cpp`.

## 3. Notes

- Evidence recorded on tree `1339d5f6...` for the six blocker gates; final tree `83bb8dc8...` differs from it by
  HOP-3/HOP-4 upstream commits and the test-only signature fix.  Final-tree mechanical/ladder checks above are
  PASS; if a promotion reviewer wants every gate re-recorded on `83bb8dc8...`, run them on the final tree first.
- BF16 remains opt-in (`--act-type bf16`); default F32 canonical 0.000000/100%; numeric register unchanged (68 rows).
