# Prompt for the next session — continue campaign `upstream-rebase-261231` (rebase v20-96585a55b-r722 onto upstream snapshot `2836c22f3`)

You are continuing an upstream llama.cpp re-base of the delivery patch set (`~/llama-cpp-rdna-boosts`)
onto the 2027-01-01 snapshot `2836c22f3`, tracked by GitHub issue
https://github.com/stew675/llama-cpp-rdna-boosts/issues/710.  Work by the maintainer's ping-pong ladder:
carry upstream commits one at a time onto the delivery union tree until a structural conflict; at a
structural stop, re-cut the delivery patch set at that upstream point, validate, commit/push the delivery
repo (a rung), then continue.

## State at handoff (2027-01-01, end of session 1)

- Campaign record: `wip/upstream-rebase-261231/` — read `README.md`, `PROCEDURE.md`, `TRAPS.md`,
  `HOP-PLAN.md`/`HOP-PLAN.tsv`, `CONFLICT-MAP.tsv`, `LEDGER.md`, `HANDOFF.md`, `DECISIONS.md` first.
  Binding method + trap lists are carried from `archive/work/upstream-rebase-261227/` and its
  predecessors; read those `PROCEDURE.md`/`TRAPS.md` before acting.
- Delivery repo branch: `rebase-261231` (local; `main` unchanged, `rdna-boosts` untouched at `42ffd8504`).
  Its `WORKLOG.md` top entry is `270101.001`; `TODO` #513 holds three Q2-deferred upstream capabilities.
- `~/llama.cpp`:
  - `master` = `2836c22f3` (pristine mirror; never carries delivery code; never push to upstream).
  - `rebase-261231/up` = hop upstream anchor (currently `4943bdb97`).
  - `rebase-261231/carry` at `17db5c759` (tree `2fa132693d7562f68d0d56d7c64ad1e341dc4470`), clean, built
    (`build-rocm` rc 0).  No cherry-pick/MERGE_HEAD in progress.
  - `rdna-boosts` = `42ffd8504` (released r722 tip; do not touch until promotion).
- **98 of 139 commits carried** in 5 hops (HOP-1..HOP-5); every hop green on the local ladder:
  `preserve.py` PASS (0 LOST, FA 7742), build rc 0, coherence `7e6229b260f6` (4B 111 chars, 3-GPU
  tensor), canonical `gate-prefill-logits.sh` 0.000000 / 100.000 %, `FLASH_ATTN_EXT` pass, width probe
  PASS, `check-shlib-symbols.sh` 16/16, GPU journals clean.  Per-hop trees are in `LEDGER.md` and
  `scripts/gate-evidence.sh` has the PASS rows.
- **No structural re-cut has happened yet** — the delivery patch set is still the r722 set on `96585a55b`;
  `carry` is a union tree.  `release.json` is unchanged.

## What to do next

1. **HOP-6**: `git -C ~/llama.cpp branch -f rebase-261231/up 12994e6f6` then
   `~/llama-cpp-rdna-boosts/wip/upstream-rebase-261231/tools/hop.sh 4943bdb97..12994e6f6`
   (ordinals 100-112).
   - First commit is `f9400339c` **DFly2 native drafting** (15 shared files: `common/speculative.cpp`,
     `src/llama-context.{cpp,h}`, `src/llama-graph.{cpp,h}`, `src/llama-model.cpp`, `src/llama-cparams.h`,
     `common/arg.cpp`, `common/common.{cpp,h}`, `src/models/*`, `tests/test-llama-archs.cpp`, ...) —
     **expect the first structural stop / ping-pong re-cut here**.  Union upstream's native DFly2 drafting
     with the delivery's adaptive MTP and NEVER drop the delivery MTP bucketing budget / defaults; when in
     doubt favour the delivery mechanism + add upstream's capability (Q1/Q2 in PROCEDURE.md §0); ask the
     maintainer (DECISIONS.md) before anything that would delete/disable a delivery arm.
   - Remaining ordinals in HOP-6: `625e27c65` server yield worker, `d2b107c85` Anthropic streaming,
     `4a1463166` mtmd Granite Docling V2, SYCL, `75a8b7209`/`328e4c927` vulkan, `f48be4fe7` mtmd image
     batching, `7d9b57b78` DFly2 quantized KV/mmproj (this is HOP-7 actually per HOP-PLAN.tsv — always
     follow `HOP-PLAN.tsv`), `12994e6f6` CUDA FA F16 accumulator overflow.
   - Then **HOP-7** (`12994e6f6..87e4d57f6`? verify boundaries in `HOP-PLAN.tsv`, ordinals 113-137) and
     **HOP-8** (ordinals 138-139: `9965d267d` graph arenas per topology — likely second structural stop —
     and `2836c22f3` opencl Adreno fix).
   - Verify the exact HOP-6/7/8 ranges from `wip/upstream-rebase-261231/HOP-PLAN.tsv` before running
     `hop.sh` (ranges are `prev_last..this_hop_last`).
2. **Per-hop ritual** (PROCEDURE.md §3–§5): carry with `tools/hop.sh`, resolve each conflict per Q1/Q2/Q3
   (read both sides `git show :2:` / `:3:`; enumerate lines; never whole-file `--ours`/`--theirs`; never
   resurrect `fusion.cu/.cuh`; port upstream hunks into `ggml-cuda-try-fuse.*` where the delivery moved
   them), then run:
   - `tools/preserve.py --before <prev up> <prev carry> --after <this up> <this carry>` — a `LOST` line is
     a STOP.
   - `~/bin/build-llama-rocm` (rc 0 required).
   - coherence: `HIP_VISIBLE_DEVICES=0,1,2 ./build-rocm/bin/llama-cli -m
     /llm/models/Qwen3.5/4B/Q8_0/Qwen3.5-4B-Q8_0.gguf -ngl 99 -sm tensor -mg 0 -c 4096 -p "The capital of
     France is" -n 24 --seed 42 --temp 0 --no-display-prompt --single-turn` + `extract-generated.py`
     (expected `111 chars sha=7e6229b260f6`).
   - `bash ~/llama-cpp-rdna-boosts/scripts/gate-prefill-logits.sh` (expected 0.000000 / 100.000 %).
   - `./build-rocm/bin/test-backend-ops -o FLASH_ATTN_EXT`; `scripts/check-shlib-symbols.sh` when symbols
     moved; plus the gate AGENTS.md → *Pick the gate for what you changed* names.
   - record PASS rows with `scripts/gate-evidence.sh record --tree <tree> --gate <gate> --verdict PASS
     --note "..."`.
   - Update `LEDGER.md`/`HANDOFF.md`, commit campaign records on delivery branch `rebase-261231`.
   - Post a progress comment to GitHub issue #710 (`gh issue comment 710 --repo
     stew675/llama-cpp-rdna-boosts --body-file ...`).
3. **At the first structural conflict** (expected `f9400339c`):
   - `git cherry-pick --abort && rm -f $(git rev-parse --git-dir)/hop-range` (safe before staging).
   - Record the stop in `LEDGER.md`/`HANDOFF.md`, move `rebase-261231/up` to that upstream commit, create
     `rebase-261231/set` fresh from `up` via `RDNA_BRANCH=rebase-261231/set bash scripts/apply-all.sh
     <~/llama.cpp> <~/llama-cpp-rdna-boosts>`, resolve each block that refuses to apply in the source tree
     (never hand-edit committed `.patch` files), re-cut with `scripts/make-patches.sh`,
     `scripts/make-release.sh`, `scripts/validate-set.sh`, `scripts/check-rung-file-sets.py`,
     `scripts/check-credit.sh`, then commit and push the re-cut delivery patch set to the delivery repo
     (a rung on the ladder; pushing only after the maintainer's standing authorization for the delivery
     repo / step-6 rung — ask if unsure).  `set` tree must equal `carry` tree.
   - Then continue the climb from the new baseline.
4. **At the tip (HOP-8 done)**: only with explicit maintainer approval, merge `rebase-261231` into `main`,
   run `scripts/fork-refresh.sh` (personal fork `rdna-boosts` only, never upstream), cut the next tag,
   publish GitHub Release, verify containers with `scripts/build-containers.sh --verify-only` once the
   off-host worker reports.

## Critical rules / standing traps

- **Direction:** ADD upstream's new features to the delivery; never replace the delivery's features with
  upstream's.  Union beats choice; a delivery override is presumed load-bearing (evidence bar is an
  op-level measurement, not a gate ladder).  Never drop delivery code without a measurement and the
  maintainer's decision (record in `DECISIONS.md`, ask).
- Already made Q2 decisions (do not re-litigate; keep unless measured otherwise): `8899c4972` MMVQ config
  refactor (delivery MMVQ authoritative), `333ab2e26` HIP WMMA mmq-few rewrite (delivery kernel+quantizer
  authoritative) — both in `TODO` #513 with the owed A/B.  `0447d8f3f` fusion debug API partially ported
  (remaining labels owed, TODO #513(c)).
- `fusion.cu`/`fusion.cuh` are delivery-deleted; upstream changes to them are ported into
  `ggml-cuda-try-fuse.{cu,cuh}` and the files stay deleted (`git rm -f`).
- Upstream's `llama_moe_cache` stays separate/dormant from the delivery CUDA expert cache (D402/D302).
- No `--ours`/`--theirs` on files; never `git apply` the concatenated series; use `scripts/apply-all.sh`.
- Text arms: no `-lv`; census arms `-lv 4`; pin `HIP_VISIBLE_DEVICES` (`0,1,2`) on multi-device arms;
  `ROCBLAS_USE_HIPBLASLT=0` on fresh-process comparisons; never benchmark in parallel.
- `~/llama.cpp` must be left clean (no pending cherry-pick/merge) at every checkpoint.
- Never push to upstream `ggml-org/llama.cpp`; only the delivery repo and personal fork
  `git@github.com:stew675/llama.cpp.git` (`rdna-boosts` only).
- Remote boxes: `ssh fingon` (gfx1100/RDNA3) and `ssh halo` (gfx1151/RDNA3.5) for cross-arch arms when a
  hop touches a kernel those arches select or a default-on path.
- TODO items: no new TODO without maintainer confirmation (AGENTS.md rule 16); #513 is already
  maintainer-authorized.  WORKLOG dated header uses today's real local date `YYMMDD.VVV`, roll over the
  previous day at the first entry of a new day.

Start by reading `wip/upstream-rebase-261231/HANDOFF.md`, `LEDGER.md`, `PROCEDURE.md`, `HOP-PLAN.tsv`, and
`~/llama-cpp-rdna-boosts/WORKLOG.md` top entry `270101.001`, then proceed with HOP-6.
