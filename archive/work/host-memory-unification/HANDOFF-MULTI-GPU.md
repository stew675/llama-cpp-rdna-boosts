# Handoff — multi-GPU integration and final release of `host-memory-unification`

> **Completion (2026-12-31, r715):** this handoff is complete.  The source patch was rebased onto r714
> (`base` `96585a55b`, old tip `b45b1a552`) and folded into blocks `0001`/`0002`/`0012`/`0013`/`0014`/`0016`/`0019`;
> the final delivery is release `v20-96585a55b-r715` (derived tip `3119cddc6`, tree `b6599f4b591c2d27c4bbe70d8f13845c1e24967c`).
> Multi-GPU/APU validation and owed items are in `WORKLOG.md` 261231.020 and `INVARIANTS.md` r715.  The
> historical text below is the handoff as written before r714 was published; its provisional r712 fold was
> never shipped.

**Read first:** `AGENTS.md` (policy), then `archive/work/host-memory-unification/RESULTS-implementation.md`
(single-GPU validation record and known owed items), `IMPLEMENTATION-PLAN.md` §5 (the eight approved decisions;
do not re-litigate), and `CENSUS.md` / `RESULTS-u0-verification.md` (background).

**State handed over (2026-12-31):** the campaign was implemented and single-GPU validated on a 1 x R9700
(gfx1201, ROCm 10.2.0) box and folded into the *then-current* release chain for verification. The delivery
`main` has since moved (r712/r713 are on `main`; **r714 is being published by another host**), so the branch's
provisional `release.json`/`patches/`/`rdna-boosts-all.patch` (marked `v20-96585a55b-r712` against the old r711
chain) are **NOT** the final delivery set. The source implementation is preserved independently as a patch in
this campaign directory and must be rebased/folded against the latest `main` release before promotion.

## Artifacts in this campaign directory

| artifact | value |
|---|---|
| `host-memory-unification.patch` | the complete source implementation delta (21 files, +1 820 / −811), `git format-patch` of fork commit `9367d39ce` whose parent is old release tip `3fbdec9e1` (old tree `a0ae2727969025a4e8f4adddc2b3b0dce5614ce2`; provisional r712 fold tree `b7b3ceaf6bf9881bd1628cac883197fd42748e62`; final r715 tree `b6599f4b591c2d27c4bbe70d8f13845c1e24967c`) |
| patch sha256 | `4e90051a6ef4511b5ffcd0b5390e93d7f1b857a2e877d188feb6726c80b302d2` (recompute after any edit) |
| `RESULTS-implementation.md` | single-GPU U1/U2 results, gate results, box-limited/owed findings |
| `HANDOFF-MULTI-GPU.md` | this file |
| delivery-branch companions | `scripts/check-host-alloc.py` (new), `scripts/validate-set.sh` (check 16 wired), `scripts/README.md`, `ENVIRONMENT.md`/`DIAGNOSTIC.md` §87 + §17.0, `INVARIANTS.md` r715 entry, `patches/README.md` 261231.020 amendment, `WORKLOG.md` 261231.020, `wip/CAMPAIGNS.md` archive note; all are on branch `host-memory-unification` in the delivery repo |

The provisional block patches on the branch are useful as a reference for the fold result, but **do not apply
them to current `main` and do not keep the branch's `release.json`**: re-cut from the latest release chain.

## Step 0 — wait for r714 and prepare a clean integration branch

1. In the delivery repo, fetch and start from latest `main` **after r714 is published** (do not assume r714 is
   the final number if another release lands before you integrate):
   ```bash
   git fetch origin
   git checkout main && git pull --ff-only origin main
   git log --oneline --decorate -5
   ```
   Note the current release metadata: `jq . release.json` (`base`, `tip`, `tree`, block counts). Determine the
   next delivery revision from tags — numeric revision only, never `sort -V`:
   ```bash
   git tag --list 'v*-r*' | sed 's/.*-r//' | sort -n | tail -1   # NEXT_REV = that + 1
   ```
   Read the latest WORKLOG entry / `AGENTS.md` for the exact current release procedure. If `release.json.base`
   has moved from `96585a55b`, also follow the re-base policy in `BASELINE.md`/`AGENTS.md` before folding.
2. Ensure the fork checkout (`~/llama.cpp`, or the fork path being used) has current `main`/release commits and
   is clean. Do not push to upstream `ggml-org/llama.cpp`; the only permitted push targets are
   `github.com:stew675/llama-cpp-rdna-boosts` and `git@github.com:stew675/llama.cpp.git` (`rdna-boosts` branch
   only, and `~/llama.cpp`'s bare `git push` targets upstream — never run it).

## Step 1 — rebase the source implementation onto the latest release tree

1. Materialise the **latest** release applied tree in a clean fork worktree/branch at `release.json.base` with
   `scripts/apply-all.sh` from the latest delivery `main`; confirm the applied tip/tree equals current
   `release.json.tip`/`.tree`. (Do not reuse the old `3fbdec9e1` / `b7b3ceaf…` chain.)
2. Apply the campaign source patch onto that tree:
   ```bash
   git apply --3way <delivery>/archive/work/host-memory-unification/host-memory-unification.patch
   ```
   (or `git am -3` into a WIP commit). Resolve conflicts against r712/r713/r714 changes. Files our patch
   touches that later releases also touched are the likely conflicts: `ggml/src/ggml-cuda/ggml-cuda.cu`,
   `ggml/src/ggml-cuda/common-context.cuh`, `ggml/src/ggml-cuda/moe-expert-cache.cu`,
   `ggml/src/ggml-cuda/allreduce*.cu`, `ggml/src/ggml-cuda/gtt-expert-store.cu`,
   `ggml/src/ggml-cuda/mtp-greedy.cu`, `src/models/qwen4exp.cpp`, `src/llama-model-loader.cpp`,
   `ggml/src/ggml-backend-impl.h`, `ggml/src/ggml-backend.cpp`, `common/common.cpp`. Keep the latest release's
   changes and re-apply the host-allocation migration on top; do not drop r712/r713/r714 code. Read our patch
   carefully for every resolved hunk (the allocator is in `ggml/src/ggml-host-alloc.{h,cpp}`; its callers must
   stay on the unified API).
3. Build a clean fork checkout of the rebased tree (`~/bin/build-llama-rocm`), confirm it compiles, and smoke a
   small model (`Qwen3.5-4B-Q8_0`). Commit the rebased source tree as a WIP commit on a local branch; record its
   tree SHA.

## Step 2 — fold into the latest block chain and re-cut the delivery set

1. Create a clean fold repo at the latest `release.json.base` (e.g. `git clone --shared <fork> ~/llama-fold &&
   git -C ~/llama-fold checkout <release.json.base>`).
2. Run `scripts/fold-into-blocks.py` with the latest release tip as `--old-tip` and the rebased WIP tip as
   `--new-tip`. The explicit owners from the campaign development fold are still needed for files no old block
   touches (verify with a plan-only run first; if the latest chain now touches them, follow the tool's error):
   ```bash
   scripts/fold-into-blocks.py --repo <fork> \
     --base <release.json.base> --old-tip <latest release tip> \
     --new-tip <rebased WIP tip> --out-repo ~/llama-fold \
     --owner ggml/src/CMakeLists.txt=0001 \
     --owner ggml/src/ggml-host-alloc.cpp=0001 \
     --owner ggml/src/ggml-host-alloc.h=0001
   ```
   A full fold plan-only run prints the owner map; confirm no file lands in `0300` and the final tree matches
   the WIP tree. If any file would be forced into `0300`, stop and resolve (do not fold into a temporary block;
   report/ask per `AGENTS.md`).
3. Export the new patch set from `~/llama-fold` with `scripts/make-patches.sh ~/llama-fold <base> <fold tip>`,
   then write `release.json` with `scripts/make-release.sh --release v20-<base>-r<NEXT_REV> --fork <fork>`
   (never hand-edit hashes; let the derivation set `.tip`/`.tree`). Do **not** reuse the branch's provisional
   `v20-96585a55b-r712`.
4. Run the structural checks before any GPU work:
   `scripts/validate-set.sh` (must PASS, including the new check 16 `scripts/check-host-alloc.py`),
   `scripts/check-credit.sh --strict`, `scripts/check-patch-whitespace.sh`,
   `scripts/check-block-syntax.py`, `scripts/check-block-closure.py`,
   `scripts/check-rung-file-sets.py`, `scripts/check-hub-header-churn.py`.

## Step 3 — port the delivery-level companion changes and update provisional numbers

Take the non-generated companion changes from the `host-memory-unification` branch (or cherry-pick them onto
latest `main` and resolve conflicts):

* `scripts/check-host-alloc.py` (new; executable) and its wiring in `scripts/validate-set.sh` check 16
  (plus the header-comment check entry and `scripts/README.md` row).
* `ENVIRONMENT.md` §17.0 paragraph (unified loader staging default; `LLAMA_LOAD_ANON_MLOCK` retired) and
  §86 pointer; `DIAGNOSTIC.md` §17.0 retired row / `MOE_HOST_POOL_ALLOC` note and §86
  (`GGML_HOST_ALLOC_DRIVER`).
* `INVARIANTS.md` r715 entry; `patches/README.md` 261231.020 amendment; `WORKLOG.md` 261231.020 entry;
  `wip/CAMPAIGNS.md` archive note; this campaign directory (`archive/work/host-memory-unification/`).
* `patches/` / `rdna-boosts-all.patch` / `release.json` must be the **new** fold output from Step 2, not the
  branch's provisional r712 versions.

Replace every provisional reference to revision `r712`, tree `b7b3ceaf6bf9881bd1628cac883197fd42748e62`, and
tip `106b239fa` in the docs/campaign record with the actual new revision/tree/tip (search:
`grep -rn "r712\|b7b3ceaf\|106b239fa\|v20-96585a55b-r712" ENVIRONMENT.md DIAGNOSTIC.md INVARIANTS.md WORKLOG.md patches/README.md scripts/README.md archive/work/host-memory-unification/`).
Keep the historical `RESULTS-implementation.md` single-GPU measurement numbers, but add the final tree/revision
and the multi-GPU results to the WORKLOG entry; add a new dated WORKLOG entry for the integration/release if
required by the current day-rollover rule.

## Step 4 — validation on the multi-GPU host

Run the gates required for a release plus the explicit multi-GPU/owed arms from
`RESULTS-implementation.md` and plan §3. One arm at a time, `HIP_VISIBLE_DEVICES` pinned, no `-lv` on text/rate
arms, two runs within 2 % for rate arms, `ROCBLAS_USE_HIPBLASLT=0` on fresh-process A/B, `MOE_EXPERT_HEATMAP=load`
on MoE arms, and `scripts/check-gpu-faults.sh` over every gate's logs.

**Structural / build:**
* `scripts/validate-set.sh` PASS (strict 21/21, tree match, rung reconciliation, host-alloc scan clean).
* Whole-set build `~/bin/build-llama-rocm`; `scripts/check-shlib-symbols.sh` on the `all` build.
* Other configuration build: `BUILD_DIR=build-rocm-alt EXTRA_CMAKE_FLAGS="-DGGML_HIP_NO_VMM=ON -DGGML_HIP_RCCL=OFF"
  ~/bin/build-llama-rocm`; `scripts/check-shlib-symbols.sh --dir ~/llama.cpp/build-rocm-alt/bin`.
* `scripts/check-gen-docs.sh` (only needed if any option/help changed; not expected here), `check-windows-portability.sh`,
  `check-system-headers.py`, `check-macro-brace-init.py`.

**Multi-device / APU arms owed from the single-GPU session:**
* `scripts/gate-kv-residency.sh` full (the 4 multi-device attendance-pool assertions that need >=2 devices and
  the per-device counter blocks; window/stage/sstale/restore single-device arms already pass).
* `scripts/gate-moe-cache-cli.sh` full (2-device tensor and 3-device layer translation arms). Provision
  `PREFIX_BIN` for the pre-fix negative-control arm if available (`~/.cache/rdna-boosts/pre-fix-r506/llama-cli`);
  if unavailable record the SKIP explicitly (do not turn it into a vacuous pass).
* `scripts/gate-prefill-logits.sh --device 0,1,2 --sm tensor` (allreduce / `allreduce-hip.cu` host mappings need
  multi-device tensor split) plus same-seed greedy text **per device count** (`-sm layer` 1/2/3 and `-sm tensor`
  2/3) against the release anchors; use the current tree's expected anchors (single-GPU anchor for the current
  base was `246 chars sha=b9fb42a81e6f` on the 27B Q4_K_XL prose12 recipe — verify against latest main).
* If an APU (gfx1151) box is reachable: `scripts/gate-uma-experts.sh` (GTT expert store 5.7; APU-only, inert on
  discrete). If not reachable, state it as owed on its box in the WORKLOG.
* Windows validation remains unavailable on the Linux multi-GPU host: state clearly in the WORKLOG that the
  driver-pool fallback behind the same API (decision 6) is not validated there.

**Regression gates to re-run on the final rebased tree** (especially if conflict resolution touched their
area; single-GPU results in `RESULTS-implementation.md` are the baseline):
* `gate-prefill-logits.sh` canonical + host-expert point (`Qwen4 GSQ-RCO-Q4_K_S -ncmoe 40 -lme mirror`, pins
  `MOE_EXPERT_HEATMAP=load,ROCBLAS_USE_HIPBLASLT=0,MOE_EXPERT_CACHE_MIB=4096`, `--ctx 1024 --chunks 1 --ub 512`)
  + windowed `--ab "LLAMA_KV_STAGE=0" --extra "--kv-window 256"`.
* U1 load-mode matrix again on the final tree if loader/ring conflicts were resolved:
  every `--load-mode` (`auto`/`mmap`/`mmap+mlock`/`buffered`/`mlock`/`none`/`dio`) at 24.7 t/s ±2 % and one
  text; `lm/overlap.py` >=86 %; load wall-time unified vs driver vs mmap
  (`LLAMA_LOAD_ANON_MLOCK` is retired/ignored; the old 27B recipe is in
  `archive/work/adaptive-kv-stream-comparison/`).
* `gate-state-pipe.sh`, `gate-embeddings.sh`, `gate-host-pool.sh` (64/64),
  `gate-host-expert-text.sh`, `gate-moe-residency-repro.sh`, `gate-graph-replay-width.sh`,
  `gate-host-read-transport.sh` (33/33 incl. mlock-hole/nohole), `gate-ple-advise-once.sh`,
  `gate-mtp-dev-rows.sh`, `gate-mtp-hnorm.sh`, `gate-qsa-multiseq-purity.sh`.
* Lazy-mode text identity (`--lazy-mode on --lazy-size 1024` vs `off`, Qwen4 Q4_K_M) and a host-expert
  `-lm auto` vs `-lm mmap+mlock` text/KLD pair (Batch 4b pin replacement); if the dormant C-API pin path can
  be exercised, verify the real mlock pin (`VmLck` / smaps `Mlocked`), not a file-backed registration.
* Rate pair on the host-expert decode arm (`-ncmoe 8`, plus a multi-token arm) using
  `llama-bench -p 512 -n 64` and `-p 2048 -n 128`, and `llama-batched-bench -npl 1,4,8`; remember the short
  tg64 arm was noisy on the single-GPU box, so report the spread rather than over-claiming.
* Record PASS rows with `scripts/gate-evidence.sh record --tree <release.json.tree> ...` as gates pass (gate
  4b/6/7/8 etc per the current `MANIFESTS.md`).

## Step 5 — report, promote, tag and publish (follow current `AGENTS.md` + `MANIFESTS.md`)

1. **Report findings before committing/tagging the delivery** (AGENTS.md: report findings before shipping;
   ask before any new block or TODO item). The campaign adds no new block/renumber and no TODO; the one new
   env var is the diagnostic `GGML_HOST_ALLOC_DRIVER`, and `LLAMA_LOAD_ANON_MLOCK` is retired. If conflict
   resolution or multi-GPU validation finds a new issue, stop and ask — do not file a TODO without approval.
2. Commit the final delivery set on the delivery repo (`main`), with `release.json`, regenerated `patches/`,
   `rdna-boosts-all.patch`, updated docs/WORKLOG/`INVARIANTS.md`/`patches/README.md`/campaign record.
3. Tag the release with the next numeric revision: annotated tag `v20-<base>-r<NEXT_REV>`, push the delivery
   repo `main` and tag to `origin` (`git@github.com:stew675/llama-cpp-rdna-boosts.git`).
4. Refresh the personal fork branch per `AGENTS.md`/`scripts/fork-refresh.sh`:
   `ALLOW_REMOTE=https://github.com/stew675/llama.cpp.git scripts/fork-refresh.sh --repo ~/llama.cpp --build --gates --push --yes`
   (permitted target is the personal fork only, branch `rdna-boosts`; never upstream `ggml-org/llama.cpp`).
   Verify `gh api repos/stew675/llama.cpp/branches/rdna-boosts --jq .commit.sha` equals `release.json.tip`.
5. Container images are published off-host by the `radiance` worker watcher
   (`scripts/container-watch.sh` → tag's `scripts/build-containers.sh --push --prune`); after it reports pushed,
   run `scripts/build-containers.sh --verify-only` and record the result. Do not run the full image build on
   the primary box during a release.
6. Publish the GitHub Release assets per the current WORKLOG release-entry pattern, and add the dated
   release/integration WORKLOG entry (including all gate evidence and owed-on-other-box items).

## Known facts / pitfalls to carry forward

* Allocator default on Linux/HIP: owned anonymous `mmap` + `MADV_HUGEPAGE` + `mlock` + `HostRegister(Portable|Mapped)`,
  no pre-fault; unregister → munlock → munmap; mlock failure is a non-fatal WARN; Windows/driver diagnostic uses
  the driver pool behind the same API. VMM host spill (`cuMemCreate(HOST)`) stays excluded.
* `LLAMA_LOAD_ANON_MLOCK` is retired (ignored); the async upload ring is kept on the unified backing.
* `GGML_HOST_ALLOC_DRIVER=1` is the only global driver-pool diagnostic; per-site
  `LLAMA_KV_STAGE_HOSTALLOC`, `MOE_HOST_POOL_ALLOC`, `LLAMA_KV_STAGE_MLOCK`, `MOE_EXPERT_GTT_MLOCK` remain.
* `scripts/check-host-alloc.py` allowlist: allocator itself, `batch-copy.cu` non-HIP helper, file-backed
  `llama-mmap.cpp`/`llama-kv-cache.cpp`, VMM host spill, and `host-alloc-allow` line markers on the CUDA hook
  implementation. Do not add a file-backed registration to the allowlist; the mapped-weights pin is real mlock.
* The provisional branch release is `v20-96585a55b-r712` against old r711 chain; **main now has a different
  r712, r713, and r714 imminent** — never reuse that number or tree; re-cut as above.
* Single-GPU validation details and exact anchors/hashes are in `RESULTS-implementation.md`.
