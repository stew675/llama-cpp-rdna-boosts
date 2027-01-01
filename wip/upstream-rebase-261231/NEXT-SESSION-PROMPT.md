# Prompt for the next session — continue campaign `upstream-rebase-261231` (rebase v20-96585a55b-r722 onto upstream snapshot `2836c22f3`)

You are continuing an upstream llama.cpp re-base of the delivery patch set (`~/llama-cpp-rdna-boosts`)
onto the 2027-01-01 snapshot `2836c22f3`, tracked by GitHub issue
https://github.com/stew675/llama-cpp-rdna-boosts/issues/710.  Work by the maintainer's ping-pong ladder:
carry upstream commits one at a time onto the delivery union tree until a structural conflict; at a
structural stop, re-cut the delivery patch set at that upstream point, validate, commit/push the delivery
repo (a rung), then continue.

## State at handoff (2027-01-01, HOP-6 done)

- Campaign record: `wip/upstream-rebase-261231/` — read `README.md`, `PROCEDURE.md`, `TRAPS.md`,
  `HOP-PLAN.md`/`HOP-PLAN.tsv`, `CONFLICT-MAP.tsv`, `LEDGER.md`, `HANDOFF.md`, `DECISIONS.md` first.
  Binding method + trap lists are carried from `archive/work/upstream-rebase-261227/` and its
  predecessors; read those `PROCEDURE.md`/`TRAPS.md` before acting.
- Delivery repo branch: `rebase-270101` (current campaign branch; `main` unchanged, `rdna-boosts` untouched
  at `42ffd8504`).  `WORKLOG.md` top entry is `270101.003`; `TODO` #513 holds three Q2-deferred capabilities,
  and **TODO #514** (maintainer-requested) follows up the HOP-6 canonical KLD regression
  (`0.000000 / 100.000 %` -> `0.000709 / 98.941 %` from upstream `12994e6f6`'s FA F16 rescale).
- `~/llama.cpp`:
  - `master` = `2836c22f3` (pristine mirror; never carries delivery code; never push to upstream).
  - `rebase-261231/up` = hop upstream anchor (currently `12994e6f6`).
  - `rebase-261231/carry` at `b310e8d63` (tree `db3d9ffec50bedd7b6f9860d5d3b2dcc179b9972`), clean, built
    (`build-rocm` rc 0).  No cherry-pick/MERGE_HEAD in progress.
  - `rdna-boosts` = `42ffd8504` (released r722 tip; do not touch until promotion).
- **111 of 139 commits carried** in 6 hops (HOP-1..HOP-6); every hop green: `preserve.py` PASS (0 LOST,
  FA 7742), build rc 0 on gfx1201/gfx1100/gfx1151, coherence `7e6229b260f6`, KLD PASS (HOP-6
  `0.000709 / 98.941 %` from upstream #36325 rescale), FA `8243/8243`, width probe PASS, shlib 16/16,
  `gate-gqa6-fold` PASS on gfx1100, GPU journals clean.  Evidence rows recorded on tree `db3d9ff...`.
- **No structural re-cut has happened yet** — the delivery patch set is still the r722 set on `96585a55b`;
  `release.json` is unchanged.  HOP-6 carry fixups (listed in HANDOFF.md) must be folded into blocks at the
  re-cut.
- **HOP-6 KLD regression — TODO #514.**  The maintainer is not happy that canonical KLD moved from
  `0.000000 / 100.000 %` to `0.000709 / 98.941 %` at HOP-6 (upstream `12994e6f6` F16-accumulator rescale,
  threshold 2.0).  Treat #514 as a priority follow-up: ablate/instrument `fattn_limit_KQ_sum`, make the
  rescale overflow-driven (or otherwise restore bit-exact canonical logits) while keeping F16-overflow
  safety, width purity, FA matrix and gfx1100 `gate-gqa6-fold`; if any default-on movement remains it needs
  a `scripts/numeric-defaults.tsv` row and the maintainer's numeric-policy decision before acceptance.  Do
  not re-litigate that the gate itself passed — it is the delta from 0.000000 that the maintainer objects to.

## What to do next

1. **HOP-7**: `git -C ~/llama.cpp branch -f rebase-261231/up 87e4d57f6` then
   `~/llama-cpp-rdna-boosts/wip/upstream-rebase-261231/tools/hop.sh 12994e6f6..87e4d57f6`
   (ordinals 113-137 per HOP-PLAN.tsv: mostly jinja/mtmd/metal/vulkan/opencl plus DFly2 quantized KV `7d9b57b78`
   and vulkan MoE-cache ops `621e704f5`).  Then **HOP-8** (`87e4d57f6..2836c22f3`, ordinals 138-139:
   `9965d267d` graph arenas per topology — expected structural stop — and `2836c22f3` opencl Adreno fix).
2. **Per-hop ritual** (PROCEDURE.md §3–§5): carry with `tools/hop.sh`, resolve each conflict per Q1/Q2/Q3
   (read both sides `git show :2:` / `:3:`; enumerate lines; never whole-file `--ours`/`--theirs`; never
   resurrect `fusion.cu/.cuh`; port upstream hunks into `ggml-cuda-try-fuse.*` where the delivery moved
   them), then run:
   - `tools/preserve.py --before <prev up> <prev carry> --after <this up> <this carry>` — LOST = STOP.
   - `~/bin/build-llama-rocm` (rc 0 required).
   - coherence: 4B Q8_0 3-GPU tensor (`111 chars sha=7e6229b260f6`); cross-arch `ssh fingon` (gfx1100) 9B
     `0fcee4c7c9cb`, `ssh halo` (gfx1151) 4B `7e6229b260f6`.
   - `bash ~/llama-cpp-rdna-boosts/scripts/gate-prefill-logits.sh` (must be within 0.005 / >=98 %; and keep
     watching the exact value against the 0.000000/100 % baseline until TODO #514 is resolved).
   - `./build-rocm/bin/test-backend-ops -o FLASH_ATTN_EXT`; `scripts/check-shlib-symbols.sh`;
     `scripts/check-gen-docs.sh`; plus the gate AGENTS.md names for what the hop touched.
   - record PASS rows with `scripts/gate-evidence.sh record --tree <tree> --gate <gate> --verdict PASS --note "..."`.
   - Update `LEDGER.md`/`HANDOFF.md`/`NEXT-SESSION-PROMPT.md`, commit campaign records on `rebase-270101`,
     post a progress comment to GitHub issue #710.
3. **At the first structural conflict**: abort before staging (`git cherry-pick --abort && rm -f
   $(git rev-parse --git-dir)/hop-range`), record, move `rebase-261231/up` to that commit, create
   `rebase-261231/set` fresh via `RDNA_BRANCH=rebase-261231/set bash scripts/apply-all.sh ~/llama.cpp
   ~/llama-cpp-rdna-boosts`, resolve each block in the source tree, re-cut with `scripts/make-patches.sh`,
   `scripts/make-release.sh`, `scripts/validate-set.sh`, `scripts/check-rung-file-sets.py`,
   `scripts/check-credit.sh`; set tree must equal carry tree; commit and push the rung to the delivery repo.
   Fold the HOP-6 fixups into their owning blocks during this re-cut.
4. **At the tip (HOP-8 done)**: only with explicit maintainer approval, merge into `main`, run
   `scripts/fork-refresh.sh` (personal fork `rdna-boosts` only, never upstream), cut the next tag, publish
   GitHub Release, verify containers with `scripts/build-containers.sh --verify-only` once the off-host
   worker reports the tag pushed.

## Critical rules / standing traps

- **Direction:** ADD upstream's new features to the delivery; never replace delivery features with
  upstream's.  Union beats choice; delivery override presumed load-bearing (evidence bar: op-level
  measurement).  Never drop delivery code without measurement + maintainer decision (DECISIONS.md).
- Q2 deferrals already recorded (do not re-litigate): `8899c4972` MMVQ config refactor, `333ab2e26` HIP
  WMMA mmq-few rewrite, `0447d8f3f` fusion label parity — TODO #513.  TODO #514 is the KLD regression
  follow-up (not a Q2 deferral): it is open and must be resolved or explicitly accepted by the maintainer.
- `fusion.cu`/`fusion.cuh` stay deleted; port upstream hunks into `ggml-cuda-try-fuse.*`.
- Upstream `llama_moe_cache` stays separate/dormant from the delivery CUDA expert cache.
- No `--ours`/`--theirs` on files; never `git apply` concatenated series; use `scripts/apply-all.sh`.
- Text arms no `-lv`; census arms `-lv 4`; pin `HIP_VISIBLE_DEVICES`; `ROCBLAS_USE_HIPBLASLT=0` on
  fresh-process comparisons; never benchmark in parallel.
- Leave `~/llama.cpp` clean at every checkpoint.  Never push to upstream `ggml-org/llama.cpp`.
- TODO items need maintainer confirmation first (AGENTS.md rule 16); #513 is authorized.
- WORKLOG dated header uses today's real local date `YYMMDD.VVV`, roll over the previous day at first entry.
