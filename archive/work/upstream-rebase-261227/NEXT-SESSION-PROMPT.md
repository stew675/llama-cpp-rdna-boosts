# Prompt for the next session — `upstream-rebase-261227` follow-ups after the `v20-96585a55b-r677` release

The campaign is RELEASED and archived under `archive/work/upstream-rebase-261227/`.  `main` carries
`v20-96585a55b-r677` (tag at `18b57b8d`, tree `83bb8dc837e473ca18a4c1e861b620f4b2fc17fc`, tip `b72faa48b`); the
personal fork `rdna-boosts` carries `b72faa48b`.

First verify state:

- `git -C ~/llama.cpp status --porcelain` empty; no CHERRY_PICK_HEAD/MERGE_HEAD.
- Delivery repo `main` at the release-actions commit (tag `v20-96585a55b-r677` at `18b57b8d`); `origin/master`
  in `~/llama.cpp` == `96585a55b`.

**Release follow-ups (filed in `TODO.md`):**

- **#502** final-tree cross-arch validation on `fingon` (gfx1100) and `halo` (gfx1151): whole-set `all` build +
  coherence on tree `83bb8dc8` (same-seed references `7e6229b260f6` 4B / `0fcee4c7c9cb` 9B), journal clean.
- **#503** final-tree gate evidence re-record on `83bb8dc8`: the six blocker gates (`gate-hc-base-copy`,
  `gate-gdn-epi` with `GPU_MERGED=0,1,2`, `gate-hc-fusions`, `gate-kv-residency`, `gate-prefill-fairness`,
  `gate-prefill-duty`), the extra MANIFESTS gate-16 shapes, and the BF16 opt-in candidate point (`0.000783 /
  98.696 %`) / on-off arms.
- **#504** MTP four-axis Protocol A on the final tree (`benchmarks/mtp-adaptive-methodology.md`).
- **#505** catalogue upstream `GGML_SYCL_DNN_DETERMINISTIC` in `ENVIRONMENT.md`/`DIAGNOSTIC.md` or record it as
  upstream/SYCL out-of-scope.

**Container verification owed.**  The off-host `radiance` worker was still building `v20-96585a55b-r677` at
archive time (`~/.cache/rdna-containers/build-v20-96585a55b-r677.log`); once it reports, run
`scripts/build-containers.sh --verify-only` and record the result in `WORKLOG.md`.  Do not run the full 11-arch
image build on the primary box.  Never push to upstream `ggml-org/llama.cpp`.
