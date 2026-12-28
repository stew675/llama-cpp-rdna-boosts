# HANDOFF — campaign `upstream-rebase-261227`

**Updated 2026-12-28: campaign RELEASED as `v20-96585a55b-r677`; campaign archived to `archive/work/upstream-rebase-261227/`.**  Off-host container build on `radiance` was in progress at archive time; `scripts/build-containers.sh --verify-only` is owed when the worker reports.  Follow-ups are `TODO.md` #502-#505.  If this file and `LEDGER.md` disagree, the ledger wins.

## 0. One-line state

HOP-0/1/2/3/4 are DONE and the release was promoted on the maintainer's approval (D603).  Final delivery set
re-cut on pristine `96585a55b` at tree **`83bb8dc837e473ca18a4c1e861b620f4b2fc17fc`** (set tip `a02ef6e47`;
derived release tip `b72faa48b`); `release.json` is **`v20-96585a55b-r677`** (base `96585a55b`, base_tree
`df62369cce6e7bd3ca402a48988487746f25455c`, 20 official + 0300 = 21 blocks, 0 optional, block structure
unchanged).  `main` merged/tagged/pushed at `18b57b8d`; personal fork `rdna-boosts` refreshed and pushed to
`b72faa48b`; off-host container build on `radiance` in progress at archive time (`--verify-only` owed).  Follow-ups
`TODO.md` #502-#505.  The tag stays at `18b57b8d`; post-release records follow on `main` (see `WORKLOG.md`
261228.002).

| | |
|---|---|
| delivery repo | `main` merged at `18b57b8d`, tagged `v20-96585a55b-r677`, pushed; `rebase-261227` merged |
| `~/llama.cpp` | clean on `rdna-boosts` = `b72faa48b` (tree `83bb8dc8`) after fork refresh; `up` = `96585a55b`; `carry` tree == `83bb8dc8` |
| release.json | `v20-96585a55b-r677`; base `96585a55b`; base_tree `df62369c...`; tree `83bb8dc8...`; tip `b72faa48b` |
| build | `build-rocm` whole-set `all` rc 0 at tree `83bb8dc8` |
| release | `v20-96585a55b-r677` tagged/pushed; fork `rdna-boosts` pushed `b72faa48b`; containers in progress (`--verify-only` owed) |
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

1. When the `radiance` worker reports `v20-96585a55b-r677` pushed, run `scripts/build-containers.sh --verify-only`
   locally and record the result in `WORKLOG.md` (issue #364: a push exit status is not resolution proof).
2. Work the filed follow-ups `TODO.md` #502-#505 (#502 cross-arch final tree, #503 final-tree gate evidence /
   gate-16 shapes / BF16 candidate arms, #504 MTP four-axis final tree, #505 `GGML_SYCL_DNN_DETERMINISTIC` docs
   or scope decision).  Keep `~/llama.cpp` clean; no upstream pushes.
