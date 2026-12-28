# Prompt for the next session — `upstream-rebase-261227`: promotion decision for the final re-cut at `96585a55b`

The climb is COMPLETE through snapshot `96585a55b`; do not start more carries.  Read `AGENTS.md`,
`wip/upstream-rebase-261227/{README.md,DECISIONS.md,LEDGER.md,HANDOFF.md}` and verify state:

- `git -C ~/llama.cpp status --porcelain` empty; no CHERRY_PICK_HEAD/MERGE_HEAD; `origin/master` == `96585a55b`.
- `rebase-261227/set` == `a02ef6e47`; tree `83bb8dc837e473ca18a4c1e861b620f4b2fc17fc`; `rebase-261227/up` ==
  `96585a55b`; `rebase-261227/carry` tree == `83bb8dc8`; `rdna-boosts` untouched `6a7539b8c`; delivery `main`
  still `v20-9c6a37dab-r674`.
- Delivery repo branch `rebase-261227` carries `release.json` = `v20-96585a55b-r677` (base `96585a55b`, base_tree
  `df62369cce6e7bd3ca402a48988487746f25455c`, tip `b72faa48b`, tree `83bb8dc8...`, 21 default blocks, 0 optional).

**Blockers are green**: `gate-hc-base-copy` (block 0006 cache zombie-reuse fix, anchor `a6aa7c878368` attributed to
r537/r567/r584), `gate-gdn-epi` (`GPU_MERGED=0,1,2`), `gate-hc-fusions`, `gate-kv-residency`,
`gate-prefill-fairness`/`duty`, `gate-fast-topk-penalties` (hipBLASLt pin added), HOP-3 `a83f1919f`/`fd36a77cf`,
HOP-4 SYCL/OpenCL/GDN, and the HOP-4 test-signature union fix (`K=1` explicit in block 0000).  Final-tree checks
PASS: validate-set, rung, credit, gen-docs, shlib 16/16, offline tests (4 env-exempt), `test-backend-ops
--check-groups` 41244, coherence, canonical KLD 0.000000/100%, FA 8095/8095, width probe.

**Next action (maintainer approval gate, D603 OPEN):** present the three review findings (block 0006 PR #550
cache regression fix, block 0014 sampling union + gate pin, block 0000 test-case signature mapping + gate anchor)
and ask whether to promote `rebase-261227` (`v20-96585a55b-r677`) to `main` and run the release sequence
(tag, push, `fork-refresh.sh --push`, off-host container build + `--verify-only`).  Do NOT tag, push, merge to
`main`, refresh `rdna-boosts` or publish containers without explicit approval; never push to upstream
`ggml-org/llama.cpp`.  Leave `~/llama.cpp` clean at every stop.
