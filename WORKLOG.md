# WORKLOG — the dated delivery record

**Today's entries are here, newest first.  Every earlier day is in [`archive/worklog/`](archive/worklog/), one
file per day (`WORKLOG-YYYYMMDD.md`, newest first inside the file), and the table at the end of this file indexes
them.**  That keeps the current day in front of you without a second place to look for it, and the record still
has exactly one entry point.

**Recording work.**  Add the entry at the top of this file with the id `YYMMDD.VVV`: `YYMMDD` is the real local
calendar date, and `VVV` is a per-date sequence that increases in file order, so the topmost entry of a day
carries the highest number.  Never invent or extrapolate a future date, and never reuse an id.

**At the first entry of a new day**, move the previous day's entries into
`archive/worklog/WORKLOG-<that day>.md` (file header in the same form as its neighbours) and add its row to the
index below.  That is the whole roll-over: one move, one row.

A reference written `WORKLOG.md` 261124.012 means entry `261124.012` — it is in this file if it is today's,
otherwise look its day up in the index.

## 261212.027 (after r504) -- branch audit and prune: 48 local refs and 3 `origin` refs held nothing outstanding, and 9 refs were deliberately kept

**Scope.**  The delivery repo only: local branches and `origin`.  A contributor's fork is somebody else's
repository and is not a pruning target here.  **No patch artifact changed**, so `scripts/validate-set.sh` is not
owed; the checks this change owes are its own (the WORKLOG id and order, and the refs the entry names).

**The oracle is not `git cherry` alone.**  A delivery fold re-authors or re-cuts a contributor's diff, so a
contributor's commit and the delivery's copy of it rarely share a patch-id: a `pr-*` branch reading "unique:1" is
the normal state of a PR that landed.  The evidence used instead was (a) ancestry of `main`, (b) patch-id equality
where it does hold, and (c) the PR's own state from the API, which is what decides a pickup branch.

**Local: 57 -> 9 branches.**  Deleted 48, each with its content recoverable from somewhere that survives:

| group | count | why nothing is outstanding |
|---|---:|---|
| ancestors of `main` | 20 | the commits are *in* `main` |
| patch-id-equal to `main` | 4 | the same diff is in `main` |
| `pr-*` pickup branches | 35 | every one maps to a **closed** PR (34 distinct PRs, `pr312` and `pr312-head` share #312; checked per branch against the API: 10 merged, 24 closed unmerged); a head is restorable with `git fetch origin pull/NNN/head`, whose refs GitHub keeps |

(The groups overlap in the total: 11 of the 35 pickup branches were also ancestors or patch-equal.)

**`origin`: 13 -> 10.**  Deleted `campaign/mixed-ce-allreduce` (ancestor of `main`), `wip/adaptive-kv-stage`
(patch-id equal) and `wip/state-stage-per-device` (ancestor).  Fifteen further remote-tracking refs had already
been pruned by `git fetch --prune origin` before the audit: they were no longer on `origin` at all.

**Kept, deliberately** -- these still hold commits that are in no other ref:

* `baseline/` x 6 -- documented historical checkpoints (`archive/docs/baseline-history.md` names each one).  Four
  are ancestors of `main` and one is patch-equal, so pruning them would lose no content, but they are published
  reference anchors and retiring them is a documentation decision, not hygiene.
* `mixed-split-boundary` (5 unique) -- its campaign record is in `archive/work/mixed-split-boundary/`, but the
  prototype commits exist nowhere else.
* `wip/host-memory-unification` (13 unique) and `wip/prefill-transport-pingpong` (16 unique) -- archived campaign
  records exist for both, and each still carries prototype commits.

**Local-only branches kept, then pushed -- no ref in this clone is now single-copy** (they were unmerged with no
remote; none is referenced by a current record): `wip-hc-docs-pre-rebase` (27 unique, 2026-11-27, docs from before
the r383 layer re-base), `wip/moe-gather-persistent` (6, 2026-10-02), `wip-kv-cache-q8-write` (2) and
`wip-mrope-rope-fusion` (2) (2026-10-17), and `wip-gdn-conv-snapshot-fold`, `wip-gdn-l2-norm-pair`,
`wip-spec-batch-budget` (1 each, 2026-10-16/17).  **Amendment, after this entry's commit:** the maintainer's
instruction was to back them up rather than delete them, so all seven were pushed to `origin` under their own
names on the same day and every one of the eight remaining local branches now reads `IN SYNC` against its
`origin` counterpart (`wip/host-memory-unification` was already there and unchanged).  They are old scratch refs
with no record pointing at them: backed up, still not deleted, and deleting them remains the maintainer's call.

**Two closed-campaign refs re-examined after the prune, and what they turned out to hold.**  `wip/prefill-transport-pingpong`
(16 unique) is the flash-next-prefill campaign, **PROMOTED at r369 and archived**: `archive/work/flash-next-prefill/`
carries the whole record including the branch's final export (`experiments/0013-stage-slot-depth.patch`,
`0013-revert-wide-aux.patch`), so the ref is a superseded snapshot and holds nothing outstanding.  `mixed-split-boundary`
(5 unique) is **PROMOTED at r467, register EMPTY, record CLOSED**: its unique commits are campaign record only, and
main's `archive/work/mixed-split-boundary/README.md` (966 lines) is a superset of the branch's `wip/` form (479
lines) -- the branch's one branch-only material is the pre-promotion defect register (rows A-H), i.e. the form the
seven shipping changes were cut from, not work still owed.  Neither was deleted here; both are candidates.

**Amendment 2.**  The maintainer's decision on the three refs above: prune the two closed campaigns and keep
`wip/host-memory-unification`.  `origin/wip/prefill-transport-pingpong` (`b40148ee`) and
`origin/mixed-split-boundary` (`829944e3`) are deleted, so `origin` is 15 branches and they are `main` plus the six
`baseline/` checkpoints plus the eight backed-up `wip` refs.  `wip/host-memory-unification` is **kept, and it is not
a superseded ref**: no successor campaign was created for its subject.  Its off-script phase was recast *in place*
(the branch's own `77cde56b` says the campaign was re-founded on its real premise, with a CORRECTION to the
load-mode decode coupling), and `wip/CAMPAIGNS.md` still carries it as an OPEN campaign -- one host allocator API,
already four times in-tree under three names, with nothing implemented and no block proposed.  Its tip also records
what the campaign still owns after the r458 prefetch pass became delivery: the allocator premise, the D2H shape and
the Windows copy-engine cost.

## 261212.026 (after r504) -- the FA rebuild tax is the *policy* layer, not the KV pair matrix: `wip/fa-tu-decoupling/` opens with the measurement and the split design

**The maintainer's question, 2026-12-12:** the paired FA instance TUs are a standing development-speed problem, and
the ask was to find the files they all depend on that force a rebuild after almost every small change, on the view
that those files should be stable.  **They are not stable, and they are not kernel files:** they are the delivery's
*runtime policy* headers, and they are inside the kernel instantiations' include cone.

**Measured** on the r502 default tree (`build-rocm`, `gfx1150`, `Unix Makefiles`) by touching a header and counting
the objects the build system says it would rebuild (`wip/fa-tu-decoupling/tools/rebuild-matrix.sh`, mtime restored
under a `trap`):

| header touched | objects | of which FA instance TUs | delivery-owned |
|---|---:|---:|---|
| `common.cuh` | **315** (whole backend) | 171 | 1937 added lines / 107 hunks |
| `vecdotq.cuh` | 207 | 171 | 637 / 32 |
| `fattn-common.cuh` | 178 | **171** | 1831 / 119 |
| `fattn-rdna.cuh` | 178 | **171** | 700 / 17 (the file is delivery-created) |
| `fattn.cuh` | 178 | **171** | 19 / 2 (**of 26 lines**) |
| `fattn-mma-f16.cuh` | 158 | 157 | 1505 / 128 |
| `fattn-tile.cuh` | 9 | 8 | 999 / 99 |
| `fattn.cu` (dispatcher) | **1** | 0 | — |

A 26-line policy header costs the same rebuild as a 3400-line kernel header, because the set is decided by the
include graph and not by the size of the edit.  Per-TU costs (single-threaded, ccache bypassed,
`tools/tu-cost.sh`): tile pair TU **120.6 s / 773 MB RSS / 17.8 MB object**; MMA `q8_0` slice 64.7 s; `f16` slice
14.0 s; band fetch-ahead slice 5.3 s.  A policy edit invalidating the 171 instance TUs is therefore ~5-6 thousand
CPU-seconds, i.e. roughly 6-8 min of wall at `-j16` *(derived from those two tables; a single measured rebuild is
`S0`'s job)*.

**Why.** `DECL_FATTN_*_CASE` instantiates `…_case()`, which is not the kernel but the **launcher** that computes the
config and calls `launch_fattn` (32 references in `fattn-tile.cuh`).  So every per-pair TU compiles a launcher copy
for its shape, which is what drags `fattn-common.cuh` — and through its line 286 include, the delivery's whole policy
layer — into all 171.  The contrast with the base is stark and it is **not** a structure upstream got right:
`TYPES_KV_TILE_MMA = ["GGML_TYPE_F16"]` at `8e821c729`, i.e. upstream compiles tile and MMA for **one** pair and maps
every other cache type to F16 at run time.  The pair × shape instance set is the delivery's native-read feature, and
that trade is not in question here — only the coupling that makes a policy edit pay for it.

**The campaign.** `wip/fa-tu-decoupling/` (staged on branch `campaign/fa-tu-decoupling`, merged to `main` at r504;
written at r502 as `261212.019`, renumbered on merge because `main` had written `.019`-`.025` in the meantime) designs
a three-layer split — kernel
*shapes* (cold, constexpr), runtime *policy* (hot, never reachable from an instance TU), *launcher* (hot, one TU per
family) — as a ladder: `S0` instruments + baseline; **`S1` policy-header split (the 80/20: 178 → ~4 objects, no
upstream refactor)**; `S2` narrow `common.cuh`'s delivery free functions; `S3`/`S4` the kernel/launcher TU split
(tile then MMA) which enters `launch_fattn` and is therefore gated on the maintainer's decision; `S5` upstream PR and
a one-commit deletion of our copy.  The re-base constraint is the design driver: new files over edits, every edit in
an upstream file recorded as an additive row in `SEAMS.tsv` with the base it was cut against, upstream's path kept
compiled and reachable as the control (with a dispatch census so "the new path never ran" fails loudly), and the
existing factory pattern (`…_band_fetch_ahead_kernel<…>()`) generalised rather than a mechanism invented.  The
alternatives this repo already measured are recorded in `DESIGN.md` §F7 so they are not re-derived: merging TUs
(509 s dispatch TU), `__noinline__` loaders (−43 % build, −1.5…2.5 % prefill), runtime KV-type dispatch (236 → 304 s).

**Not done, deliberately:** no new KV pair and no `0101` promotion (the pair-cost arithmetic is restated in
`DESIGN.md` §F6 so that decision stands on its own); no block, no renumbering, no `TODO.md` item; no source change on
any `~/llama.cpp` branch.  **No gate is owed** — this campaign is docs plus two tools.  Owed next: the `S0` baseline
re-run on `gfx1201`, one *measured* end-to-end rebuild after touching `fattn-rdna.cuh`, and the `D1`/`D2` answers.
## 261212.025 (after r504) -- issue #494: upstream's MoE-cache command line and this delivery's cache are two engines, and their overlap aborts (no delivery change; a campaign and two doc rows)

**No patch artifact moved**, so `scripts/validate-set.sh` is not owed: `wip/moe-cache-translation/` (new: `README.md`,
`DIAGNOSIS.md`, `OPTION-MAP.md`, `PLAN.md`), a row in `wip/CAMPAIGNS.md`, and one row each in `ENVIRONMENT.md` §1.2
and `DIAGNOSTIC.md` §1.2 (the latter a pointer).  The set was staged on branch `campaign/moe-cache-translation` and
merged to `main` at r504, at the maintainer's instruction.  **Renumbered on merge:** it was written at r501 as
`261212.018`, and `main` had written `.018`-`.024` in the meantime, so it takes the next free id and the position at
the top of the day.  No `TODO` item was filed (the maintainer's call).  Tree: `release.json.tree` (`eb4c8f3b2`, r501);
measurements on this box's working chain at `71be0fa5c`.

**The report.**  `@geekyjackson` (RX 7900 XTX, gfx1100, 24 GiB, Qwen4-35B-A3B UD-Q6_K_XL + BF16 engram) sets
`--moe-cache-mib 5000 --moe-cache-cpu-share 1.0` with `MOE_EXPERT_CACHE_MIB=0`, and `llama-server` aborts in warmup at
`ggml-backend.cpp:3904` (`GGML_ASSERT(id >= 0 && id < n_expert)`).  The maintainer's initial reply pointed at the
name clash and asked for the translation and a campaign.

**What it is.**  Two unrelated engines share the name.  `--moe-cache-mib` / `--moe-cache-cpu-share` drive upstream's
`llama_moe_cache` (`src/llama-moe-cache.cpp`); `MOE_EXPERT_CACHE_MIB` drives block `0008`'s arena.  With
`cpu_share > 0` upstream adds a **second** routed op per layer whose ids are `GET_ROWS(cpu_map, ids)`, where
`cpu_map` holds **-1** for every expert that arm does not compute (its kernels are built for that: `mmid.cu` and
`mmvq-moe.cu` zero a skipped slot).  Block `0007`'s host-expert offload relaxation keeps every host-expert
`MUL_MAT_ID` on the GPU at any width, so that arm is scheduled there; block `0000`'s
`ggml_backend_sched_copy_input` then reads the routing to build the used-expert set and aborts on the -1.  That is
exactly `D208`'s premise ("no graph in this tree emits an `id == -1`") meeting the graph that falsifies it.

**Reproduced here** (gfx1201, one R9700, Qwen3.6-35B-A3B UD-Q4_K_M, `--moe-cache-mib 5000 --load-mode none
-c 65536`, `-p "The capital of France is" -n 8 --seed 42 --temp 0 --no-display-prompt --single-turn`, `-lv 4` where a
census was wanted), a 2x2 on the one variable that matters:

| `MOE_EXPERT_CACHE_MIB` | placement | `--moe-cache-cpu-share 1.0` |
|---|---|---|
| `0` | `--cpu-moe` | **abort**, same assert, same line |
| `0` | `-ncmoe 40` | **abort**, core dumped |
| unset (`auto`) | `--cpu-moe` | runs |
| unset (`auto`) | `-ncmoe 40` | runs |

The trigger is the delivery's cache being **off**, not the arch, the model family or the placement spelling.  Both
running arms read one greedy text with `--moe-cache-cpu-share 1.0` and `0.0` (**110 chars, `461ca8cd0e88`**), so with
the arena active upstream's CPU arm is absorbed rather than computed: accidentally safe, semantically confusing, and
not a state to recommend.  Which of the delivery's copy-path early-outs does the absorbing is **not yet named** and
is the campaign's P1; the arena reports `tables=0` in that state, so it is not a residency effect.

**Two side measurements that frame the mapping.**  With upstream's engine on (`--moe-cache-mib 1024`, share 0) the
delivery's exit census reads `tables=0, slots=0, resident=0.0 MiB` while upstream reports `1022.39 MiB ... 518 + 41
slots (5.5 % residency)`, i.e. "both engines on" is one engine owning the tables and no gate covers it.  On the same
shape with the arena alone, `auto` sized **18662.0 MiB of 18662.0 MiB (100 % residency)**, 120 tables / 30720 slots,
136 t/s prompt and 111 t/s generation against upstream's 5.5 % at 8.6 / 19.2.  Smoke figures from a 9-token prompt,
not benchmarks; the residency difference is the point.

**The mapping recorded** (the reply's table, and now the docs'): `--cpu-moe` / `-ncmoe N` unchanged (the host tier
both engines serve); `--moe-cache-mib N` -> `MOE_EXPERT_CACHE_MIB=<MiB>` (per device, against upstream's total split,
so the numbers are not interchangeable); `--moe-cache-cpu-share` -> **no equivalent** (nearest arm
`MOE_EXPERT_CACHE_MIB=0`, and the in-between CPU-miss arm was measured negative, `wip/moe-cpu-overlap/`).

**Filed.**  `wip/moe-cache-translation/` is the scoping campaign, four files: `README.md` (the problem, the target
state, the decisions, the reading order, the rules), `DIAGNOSIS.md` (the mechanism with line references, the 2x2, the
unnamed masking path, the constraints, the open questions), `OPTION-MAP.md` (the four surfaces, what each option does,
the mapping table, the precedence rules, the corrected recipes, whether upstream's engine stays CLI-reachable) and
`PLAN.md` (P0 the mapping decision, P1 name the masking path, P2 the -1 fix: `0000`'s readback plus, preferably,
`0007`'s offload decision, with the negative-id census as the non-vacuity, P3 the option surface: recommended
translate `--moe-cache-mib`, refuse `--moe-cache-cpu-share` with a message naming the two real arms, WARN when both
engines are requested, P4 the new `scripts/gate-moe-cache-cli.sh` with a pre-fix arm that must FAIL or the gate is
vacuous, P5 docs, P6 the cut, plus a risk register and a definition of done).  Five decisions are the maintainer's,
including whether upstream's engine stays CLI-reachable
after a translation (today `--moe-cache-mib` is the only CLI way to it; `test-llama-archs` sets
`llama_context_params.moe_cache_size` directly, so the engine stays tested either way).

**Two findings reported, not acted on.**  (1) `COMMUNITY-CONFIG.md`'s "Repeat it yourself" block and its `-ncmoe`
tables set `MOE_EXPERT_CACHE_DEVMAP`, which `ENVIRONMENT.md` §1.2 lists as **deleted and ignored** since r40, and the
tables' numbers were measured while it was real, so removing it would silently rewrite a recipe: the maintainer's
call, not a drive-by edit.  (2) Issue #494 carries `not-a-bug`: the configuration is invalid, but the abort is the
delivery's, and the campaign record says so; the label is a candidate for revisiting.

**Answered on the issue** (`#issuecomment-7662789414`, `#issuecomment-7662815395`): the mapping, why it aborts, and a
corrected configuration for the reporter's box (drop both upstream flags and the `MOE_EXPERT_CACHE_MIB=0` override,
keep `--cpu-moe`, let `auto` size the arena, ~18 GiB available on their shape), with the `-lv 4` lines that prove the
right engine is serving; then the gfx1201 reproduction and the 2x2.  No fix is being shipped yet and nothing was
asked of the reporter.

## 261212.024 (r504) -- the release actions: tag, delivery push, CI green, fork re-cut (tip `07497e8ba`, tree `087e6633`), PR #493 closed

**Tagged and pushed** `v19-8e821c729-r504` (annotated, on `c9730f95`), `main` fast-forwarded to the same commit
(`f80188c6..c9730f95`).  CI green on both: `Release patch set` 17 s and `Validate delivery set` success on the tag,
`Validate delivery set` success on `main`; the GitHub Release carries `patches.tar.gz`, `rdna-boosts-all.patch`,
`release.json` and `SHA256SUMS`.

**Fork re-cut and published.**  `scripts/fork-refresh.sh` re-cut `rdna-boosts` from `patches/` at `8e821c729`, asserted
the applied tree `087e6633` against `release.json`, the 20-block count and the reproducible tip `07497e8ba`, then the
branch was force-pushed to the **personal fork only**.  `gh api repos/stew675/llama.cpp/branches/rdna-boosts` now reads
`07497e8ba` = `.tip`.  It ran **without** `--build --gates`: this tree was already built and gated here (the four gate
rows are in `scripts/gate-evidence.sh` for it), and `--build --gates` is only for a refresh that is the *first* build
of a tree.

**Transport note (environmental, same as r503).**  This session again had no usable SSH path to GitHub (no agent
socket, and the key was refused), so both pushes went over HTTPS with the `gh` credential helper supplied as a one-shot
`-c credential.helper='!gh auth git-credential'` on the command itself.  That is deliberately different from r503's
temporary `origin` rewrite: no remote is modified this time.  The fork's force-push pinned the expected pre-state
explicitly (`--force-with-lease=rdna-boosts:cff255d21`) rather than relying on a tracking ref that an explicit URL does
not have.

**PR #493 closed** with a reply (no em dashes) recording: the fold at block `0016` and why not `0002`; the measured
table with the platform note (accuracy direction reproduces, magnitudes are WDDM-local, their 99th-percentile and
median figures recorded as theirs); that the wire stays below the 98.0 % same-top-p floor here in both forms so it
remains opt-in; the new `scripts/gate-q8ce-single.sh` and what it grades; the `CONTRIBUTORS.md` row and the archived
campaign; and that it is **closed rather than merged** because the mechanism already ships as a block amendment, so
merging would add a `wip/` copy of an applied patch (`wip/` is not a delivery source).  Their multi-arch compile check
is recorded as theirs, and the doubled `wip/wip/` path is noted as a nit.

**Container images are the radiance worker's, and they are VERIFIED.**  Its watcher picked the new tag up at 23:30
local (`new release v19-8e821c729-r504 ...; building (attempt 1/3)`) after finishing the r503 build at 23:22, reported
`v19-8e821c729-r504 pushed` at 23:35 (the layer cache from r503 made it minutes, not the hour r503 cost) and has read
`up to date (v19-8e821c729-r504)` since.  `scripts/build-containers.sh --verify-only` then confirmed it on the registry
rather than trusting the worker's exit status (the GitHub issue #364 lesson: a moving tag can still carry the previous
release): all 6 tags resolve at `sha256:cd2bb10a010a` -- `full-rocm-10.2`, `full-rocm-10.2-8e821c729`,
`full-rocm-10.2-v19-8e821c729-r504`, `rocm-10.2`, `rocm-10.2-v19-8e821c729-r504`, `latest` -- every moving tag
carries this release, and the collective module covers all eleven image architectures.  Nothing was built on the
primary box.

## 261212.023 (r504) -- PR #493 folded in: the `q8ce` wire takes the 2-rank single exchange, with the instrument the wire never had

**Delivery change on top of r503 (new revision `r504`, not tagged).**  Contributor PR
[#493](https://github.com/stew675/llama-cpp-rdna-boosts/pull/493) (`@zhq445078388`) refutes its own PR B (the
`fp8ce` + 32-point-Hadamard wire loses to `q8ce` at the identical 34 B / 32 width, 4.9x / 2.8x mean KLD) and
substitutes the **2-rank single-exchange form for `q8ce`**, the form `ce` has had since r272 (`TODO` #461).  The
change is 58 added lines in `ggml-cuda.cu`; **tree `087e6633`, tip `07497e8ba`** (`release.json` re-derived by
`make-release.sh` from an `apply-all.sh` at `8e821c729`, not typed).

**Where it landed, and why not block `0002`.**  The all-reduce layer is `0002`, but the hunk's guard
(`ggml_cuda_ar_ce_single_applies`) and the bf16 single-exchange caller beside it are block **`0016`**'s, since the
collective module took them out of `ggml-cuda.cu` -- `git log -S` names `0016` for the predicate and `0001` for the
function.  Folding into `0002` reads as a new closure inversion and the ratchet may never grow, so the hunk went at
the rung that owns the symbol (the rule that relocated the #488 glue hunks).  **`check-block-closure.py`: 11 before,
11 after.**  Tip tree = old tree + the payload exactly (`git diff cff255d21..07497e8ba` = 58 insertions, 1 file).

**The instrument came first, because the wire had none.**  `scripts/gate-q8ce-single.sh`: no script in `scripts/`
had ever mentioned `q8ce`, so a change that makes the wire serve a *different form* at `n == 2` had nothing that
could see it (the wire already diverges from `ce`, so no text hash can).  Arms: **A1** the q8ce default vs a base
recorded from the PRE-change build (must be non-zero -- a zero means the form did not serve); **A2**
`GGML_CUDA_AR_CE_SINGLE=0` vs its own pre-change base (must be 0.000000 / 100.000 %, the kill switch's contract);
**A3** the `-lv 4` census, which must print `all-reduce: q8ce 2-rank single-exchange arm -- ONE peer transfer` by
default and NOT under the switch, with the wire's own line in both -- absent means FAIL, loudly, because that line
is the only non-vacuity evidence; **B** 3 ranks must be bit-identical (KLD + greedy text), the form is `n == 2`;
**C** the default chain and `GGML_CUDA_ALLREDUCE=ce` must be bit-identical; **D** the publishable numbers.

**Measured (2 devices `0,2`, `-sm tensor`, 27B Q8_0, ctx 512 / 10 chunks, `ROCBLAS_USE_HIPBLASLT=0`; every arm
repeatable to 6 dp, bases recorded from the pre-change build):**

| arm | mean KLD | same top p | pp2048 (2 dev) |
|---|---:|---:|---:|
| `q8ce` default, vs its PRE-change `q8ce` base (A1) | 0.000564 | 98.235 % | -- |
| `q8ce` + `AR_CE_SINGLE=0`, vs its pre-change base (A2) | **-0.000000** | **100.000 %** | -- |
| 3-rank `q8ce`, vs the pre-change 3-rank base (B1) | **-0.000000** | **100.000 %** | -- |
| default chain / `ce`, 2 ranks (C1/C2) | **0.000000** | **100.000 %** | 2446 t/s (`ce`) |
| `q8ce` single exchange, vs `ce` (D1) | **0.000569** | **98.549 %** | **2544 t/s** (+4.0 % vs `ce`) |
| `q8ce` two-phase wire, vs `ce` (D2) | 0.000583 | 98.196 % | 2511 t/s (+1.3 % over the two-phase form) |

**What the numbers say, and what they refuse to say.**  The change is a real rounding change and it is slightly
better: -2.4 % mean KLD, **+0.35 pp same-top-p**, +1.3 % pp2048 over the form it replaces.  The contributor's
+0.31 pp of top-p direction reproduces; their -7 % mean KLD (-9 % in the r496-style reading) does not, and their
+13-21 % speed is their WDDM peer round trip (it reads +1.3 % over the form it replaces here).  **The wire stays
BELOW the 98.0 % same-top-p floor in both forms**, so `q8ce` remains an opt-in approximation and can never be a
default; the floor was not touched.

**A trap this session hit and the record keeps.**  The base ARM is part of the point: at this shape `q8ce` reads
**0.000583** against the DEFAULT chain, **0.000569** against `ce`, and **0.000564** against its own pre-change self.
A first cut of the gate recorded its bases with `--record` **without `--ab`**, which records the DEFAULT arm, so every
q8ce base looked like `ce` and the numbers were meaningless; the gate now names every base file after its arm and the
header says why.

**Gates, all on tree `087e6633` and all recorded in `scripts/gate-evidence.sh` (`check --gate <all>` answers ok):**
`gate-q8ce-single` **14/14 PASS**; `gate-prefill-logits` **0.000000 / 100.000 %** at the canonical point (the default
path is untouched); `check-offline-tests` **PASS** (4 environment-exempt); `gate-optional-build` (gate 47) **PASS**
(cumulative optional tree `6fd4453b`, both artifacts re-cut against the new default tree, all target builds, 16
shared libs resolve).  `validate-set.sh` **green** (applied tree = `release.json.tree`, 0 unexplained rungs, credit
0 debt), `check-credit.sh` green, rung reconciliation 0 unexplained.  Note the optional re-cuts and 19 patches whose
`From <sha>` line moved: a re-export from the canonical apply refreshes those ids by construction (the bodies are
identical), which is why the whole `patches/` set shows as modified.

**The r496 row is corrected, not silently re-measured.**  That entry credited `q8ce` with 0.000586 / 98.196 % "and
passes".  On this point the two-phase wire reads 0.000583 / 98.196 % against `ce` -- i.e. the mean KLD reproduces and
the top-p is below the floor, so the "passes" half was wrong (an amendment line now says so in place); the 0.000586 /
98.196 % pair is what a `q8ce`-vs-`AR_CE_SINGLE=0` base reads, which is a different point.  `q8ce` stays below the
98.0 % floor today and after this change.

**Not done here (the maintainer's release sign-off):** no tag, no push, no `fork-refresh.sh`, no container images.
**Also owed:** the gate has no arch-specific arm (the form is rank-count gated, not arch gated), so there is no
non-RDNA4 arm to run -- `halo` is a single-device APU and `fingon`'s two gfx1100 cards sit one release behind this
tree.  The cross-arch claim stays compile-level.

## 261212.022 (after r503) -- PR #493 assessed on this box: the `q8ce` 2-rank single exchange is a real (small) win here, and `fp8ce` is refuted

**No delivery change.**  Contributor PR [#493](https://github.com/stew675/llama-cpp-rdna-boosts/pull/493)
(`@zhq445078388`) answers the r496 ruling on PR B in the negative and then substitutes a different change: the
`fp8ce` wire they were asked to build (with a 32-point Hadamard rotation) **loses** to the shipped `q8ce` at the
identical 34 B / 32 wire, 4.9x on mean KLD at equal reduce-scatter + all-gather (0.001047 vs 0.005115) and 2.8x at
equal single exchange (0.000970 vs 0.002718).  That closes the `fp8ce` direction as a negative result.  What they
propose instead is the **2-rank single-exchange form for `q8ce`**, which `ce` already has (TODO #461): quantize
each rank's whole contribution ONCE, one peer transfer, dequantize own + peer and sum in FP32.

**Why it must improve the numerics, by construction.**  Today the q8 path is guarded out of that form
(`if (!comm_ctx->ce_wire_q8 && ggml_cuda_ar_ce_single_applies(...))`), so it runs phase 0 (quantize own
contribution), 1b (**re-quantize** the reduced chunk), 2a (all-gather), 2b (dequantize): **two q8 roundings per
element** and two peer transfers.  The new form removes the second rounding and the second transfer, and both
ranks sum the same two dequantized blocks in FP32, so cross-rank bit-identity is preserved either way.

**Measured here, not taken from their table** (2 devices `0,2`, `-sm tensor`, 27B Q8_0, ctx 512 / 10 chunks,
`ROCBLAS_USE_HIPBLASLT=0`, against a `GGML_CUDA_ALLREDUCE=ce` bf16 base):

| arm | mean KLD | same top p | pp2048 (2 dev) |
|---|---:|---:|---:|
| `q8ce` today (r503, unpatched) | 0.000923 ± 0.000074 | 97.294 ± 0.321 % | 2570 t/s (2574 / 2567) |
| `q8ce` + #493 single exchange | **0.000840 ± 0.000042** | **97.647 ± 0.300 %** | **2609 t/s** (2610 / 2608) |

So **KLD -9.0 %, same-top-p +0.35 pp, and +1.5 % prefill**, with the run-to-run spread tightening by a third.
Non-vacuity: the arm's own `-lv 4` line (`all-reduce: q8ce 2-rank single-exchange arm -- ONE peer transfer ...`)
appears exactly once in the run, so the form really served the reduction.  The speed number is much smaller than
their +13.4 % because that figure is a WDDM artifact (a peer round trip is a display-driver round trip there, which
is the same story as their #465/#473/#475 series); the accuracy number is platform-independent, which is why ours
is 9 % where theirs is 7 %.

**Two things this measurement settles, and one it does not.**  It settles that the improvement is real here and not
a port artifact, and that our baseline (0.000923) is already better than their claimed post-patch figure
(0.000970), so their before/after pair is not ours.  It does **not** make the wire gate-passing: 97.647 % is still
below the 98.0 % same-top-p floor, so `q8ce` remains an opt-in approximation either way (it can never be a
default: the lossless bf16 chain is).  The r496 row that credited `q8ce` with 0.000586 / 98.196 % does not
reproduce on r503 at the same nominal point (0.000923 / 97.294 %, and the ubatch is not the variable: default and
`-b 2048 -ub 2048` read identical to 6 dp), so that row wants correcting when the wire is next graded.

**Landing it (a separate session, and a block `0002` amendment).**  It changes the form an *existing* opt-in wire
serves at `n == 2`, so it is the maintainer's block decision, not a gate outcome.  Before it lands the delivery
owes the instrument it does not have: **no script in `scripts/` mentions `q8ce` at all**, so the all-reduce gate
row (same-seed greedy text, the prefill-within-1 % check, the `GGML_CUDA_AR_CE_SINGLE=0` non-vacuity arm, the KLD
between arms, and the `-lv 4` teardown naming the form) has to be written first, plus one `DIAGNOSTIC.md` line
saying `GGML_CUDA_AR_CE_SINGLE` now governs the q8ce wire too.

## 261212.021 (r503) -- the release actions: tag, delivery push, CI green, fork re-cut (tip `cff255d21`, tree `73c425e5f`), PR #492 closed

**Tagged and pushed** `v19-8e821c729-r503` (annotated, on `77551e42`), `main` fast-forwarded to the same commit,
and the fork's `rdna-boosts` re-cut with `scripts/fork-refresh.sh --build --gates --push`: the tool rebuilt at
`8e821c729`, ran the coherence/MTP-note and prefill-logit gates (**mean KLD 0.000000 / same top p 100.000 %**),
confirmed `rdna-boosts` carries `.tip` (`cff255d21`) and tree `73c425e5f`, and pushed the personal fork only.
`gh api repos/stew675/llama.cpp/branches/rdna-boosts` now reads `cff255d21` = `.tip`.

**Two transport notes, both environmental.**  This session had no SSH key available (`SSH_AUTH_SOCK` unset, no
private key in `~/.ssh`), so the delivery push and the fork's `force-with-lease` went over HTTPS with the `gh`
token, and `origin` in both checkouts was switched to the HTTPS URL for the duration and restored to the
documented `git@github.com:...` form afterwards (credential helper removed, verified).  The effect is identical;
the transport is not.  And `fork-refresh.sh --push` prompts for confirmation, so the push itself was run as the
exact `git push --force-with-lease origin rdna-boosts` the tool prints after its own tree/tip check, rather than
re-running the whole build with `--yes`.

**CI green** on both pushes: `Validate delivery set` (2m2s) and `Release patch set` (16s) on the tag, and the
same validate job on `main`.

**PR #492 closed** with a reply recording what was verified (per-type census, chain equivalence, the per-type
costs, and the coverage-cuts-both-ways measurement that moves the mixed `UD-Q4_K_M` row from +10.2 % to +36.7 %),
the four layout checks done by hand (the `Q5_K` `qh` bit pairing, the `IQ4_XS` scale pairing, the `IQ4_NL`
codebook constants byte for byte, the per-type K alignment), and the two nit-level notes (the doubled `wip/wip/`
path, and `phi-4 IQ4_XS` never reaching the fused lane).  #488 was closed the same way on 2026-12-12.  #491 and
#493 remain open for their own sessions.

**Container images** are the radiance worker's, from its cron watcher (`*/10`, last line `up to date (r502)` at
22:10): it picks the new tag up on its next run and runs that tag's `build-containers.sh --push --prune`.
`scripts/build-containers.sh --verify-only` is owed once it reports, and nothing was built on the primary box.

## 261212.020 (r503) -- PR #492 folded in: the FP8 dense arm reaches `Q5_K`, `IQ4_XS` and `IQ4_NL`, and its mixed-quant cost rises with the coverage

**Delivery change on top of 261212.019, same release (`r503`, not yet tagged).**  Contributor PR
[#492](https://github.com/stew675/llama-cpp-rdna-boosts/pull/492) (`@zhq445078388`, the follow-up they filed on
top of their own #488) extends the opt-in RDNA4 FP8 E4M3 dense arm to the three remaining block layouts, so it
now serves `Q4_K`, `Q5_K`, `Q6_K`, `Q8_0`, `IQ4_XS` and `IQ4_NL`.  **Tree `73c425e5f`, tip `3a6a0081f`**; the
change is `mmb.cu` only, so it lands entirely in block `0006` this time (no glue hunks in later blocks).

**What it costs.**  ctx 512 / 10 chunks, 1 device, against each model's switch-off base: `Q5_K` **0.009683 /
93.80 %**, `IQ4_NL` **0.009282 / 92.59 %**, `IQ4_XS` **0.006584 / 94.55 %** -- every one above the limit, so the
default stays off.  The fused lane still reproduces the unfused FP8 chain bit-for-bit on both new types that
reach it (`Q5_K` -0.000000 / 100.000 %, `IQ4_NL` 0.000000 / 100.000 %), which is what says the new scale builder
and tile loaders agree.

**Coverage cuts both ways, and that is the finding of record.**  This box's dynamic `UD-Q4_K_M` used to decline
its `Q5_K`/`IQ4_XS` layers and read 0.006269 / 94.08 %; it now serves them (`dense=948(q4k=279,q5k=339,q6k=72,
q80=24,iq4xs=219,iq4nl=15)`, `type=0`) and reads **0.010258 / 93.41 %**.  On the speed side the same file moves
from **+10.2 %** (1367.63 → 1507.66 t/s pp2048) to **+36.7 %** (1388.09 → 1898.48), which is the case the mixed
quants actually live in -- so this is the change that makes the arm interesting for 4-bit usage, not just for
`Q8_0`/`Q6_K`.  So on a mixed quant the extension buys
more speed and charges more for it in the same change; on a pure file it is coverage that was simply missing.
The `type=` fallback bucket in the census is now nearly empty on k-quant files, which is the point of the change.

**A closure edge the fold introduced, found and fixed.**  Folding #488 had left two glue hunks (the
`buffer_free` and `host_buffer_free` invalidation calls) in blocks `0000`/`0001`, one rung earlier than the
symbol they call: `check-block-closure.py` read **13** violations against the r502 baseline of **11**.  The
hunks are now in `0006`, where `mmb.cuh` declares the symbol, the count is back to **11**, and the tip tree did
not move (`73c425e5f` before and after).  Worth recording because the ratchet (32) would have hidden it: the
policy is that a re-cut may not GROW the count, and this one had.

**Gates on `73c425e5f`.**  `gate-mmb-fp8.sh` **PASS** with six cost rows and both `-sm tensor` arms (2 devices
2382 launches, 3 devices 3573, one census per rank); `gate-prefill-logits.sh` **PASS** at mean KLD `0.000000` /
same top p `100.000 %` for the switch-off path; **gfx1151 and gfx1100 inertness PASS** again on builds of this
tree (`gemms=0`, text `b2db551df1f9` and `fa04ca1a9853`); `validate-set.sh` green (strict apply to `73c425e5f`,
optional artifacts re-derived: `0100` alone `2ee652112`, `0101` alone `6038524c9`, cumulative `1b14e9bd8`);
credit 0 debt; rung reconciliation 0 unexplained.  `check-offline-tests.sh` **PASS** and gate 47 **PASS**
(cumulative optional tree `1b14e9bd8`, `all` target, 16/16 libs resolve) on this tree, and
`scripts/gate-evidence.sh check` answers `ok` for all four.  Nothing is owed except the maintainer's sign-off.

## 261212.019 (r503) -- PR #488 folded in: the RDNA4 FP8 E4M3 dense arm is IN the delivery, opt-in and default-OFF, with a cost-record gate (blocks `0006` + `0007` + `0011` + `0012` + `0016`)

**Delivery change, no tag/push yet.**  Contributor PR [#488](https://github.com/stew675/llama-cpp-rdna-boosts/pull/488)
(`@zhq445078388`, the PR A of the split the r496 review asked for) is folded into the block chain: **tree
`058c798c6`, tip `97821586e`**, all 20 default patches regenerated, both optional artifacts re-derived on the new
tree (`0100` alone `a7866c741`, `0101` alone `ca82987b9`, cumulative `739ff009c`), `release.json` = r503.  The
`patches/README.md` 261212.019 amendment carries the design; this entry carries the numbers and the verdict.

**What it is.**  A native RDNA4 (`gfx1200`/`gfx1201`) 16x16x16 FP8 **E4M3** WMMA dense GEMM and a fused dense
`gate+up+SwiGLU` tile for `Q4_K`/`Q6_K`/`Q8_0`, behind `GGML_CUDA_MMB_FP8=1` — **default OFF, and it can never be
otherwise.**  This is the first *documented lossy* arm to live inside a block, on the same footing as
`GGML_CUDA_ALLREDUCE=q8ce`, and its instrument is a **cost-record** gate: the default arm stays bit-identical and
the enabled arm records what it costs.

**The cost, measured here** (ctx 512 / 10 chunks, 1 device, `ROCBLAS_USE_HIPBLASLT=0`): `Q4_K_M` (this box's
`UD-Q4_K_M`) **0.006269 / 94.078 %**, `Q6_K` **0.008985 / 92.980 %**, `Q8_0` **0.008394 / 92.431 %**, and a 4B
`Q8_0` **0.018511 / 92.04 %** — against the `0.005` / `98.0 %` prefill-logit limit, so it fails it in every
weight class and the cost grows as the model shrinks.

**The review's open Q4_K_M row is ANSWERED, and it was never a measurement error.**  The review read **+7.7 %**
where the submission read **+55 %**: the primary box's `Qwen3.8-27B-UD-Q4_K_M.gguf` is a dynamic quant, and its
`Q5_K`/`IQ4_NL`/`IQ4_XS` layers are declined by `mmb_fp8_wtype_ok()` (census `fallback=708
type=420(q5_K,iq4_nl,iq4_xs)`), while the submission's pure `Q4_K`+`Q6_K` file routes every dense GEMM.  The
census's `declined_type=` is the instrument that makes this visible, and the amendment records it.  The
`shape=` bucket is the GDN per-head `ssm_alpha`/`ssm_beta` pair at `M=32` (probed with a temporary `fprintf`, not
guessed) — correctly declined, and the census now splits it into `m_lt_128`/`k_not_mult`/`noncontig`/`rows` so a
reader does not have to repeat that probe.

**What the review changed before the fold.**  Device from the calling context (`ctx.device`) instead of
`ggml_cuda_get_device()`; `mmb_enabled_for_device()` tested **before** FP8 admission (the first cut had it after, so
`GGML_CUDA_MMB=0` left FP8 on); a `g_mmb_fp8_wscale` lifetime (keyed on device/buffer/data/bytes/M/K/type,
invalidated from five buffer hooks); the E4M3 subnormal floor documented instead of "zero clipping"; the census
under the existing `GGML_CUDA_MMB_LOG=1` with its fallbacks split by **reason**; `git format-patch` framing.  The
delivery's own additions: a **capture stand-down** (`ggml_backend_cuda_context::capturing` — the arm allocates
lazily and `cudaMalloc` is illegal inside a capture), the census's `shape=` reason split, cross-reference comments
tying each of the three dequant copies to the helper it mirrors, and a gate whose model paths and multi-GPU arm
derivation actually work on this box.

**Where the hunks landed (a block is a LAYER).**  `0006` carries the kernel, `mmb.cu`/`mmb.cuh`, the context
census call, the buffer/host-buffer free hooks and `takes_mmq`; `0007` the `ggml_cuda_mul_mat` dispatch; `0011` the
fused-GLU admission in `ggml_cuda_gate_up_pair_try_fuse()`; `0012` the GTT-store and host-map free hooks (those
blocks introduce those buffers); `0016` the async-input write hooks and the three graph-optimize call sites.
Closure stays clean: every glue hunk calls `0006`'s own symbols.

**Gates.**  `scripts/gate-mmb-fp8.sh` (new) **PASS** on the 3-device box: default arm bit-identical
(`97799798a6b1`) and silent; `FP8=1` 1191 launches with `glu_pairs=189`; `GLU=0` keeps `dense=1191` and stops only
the fused lane; `MMB=0` reads `gemms=0` with `mmb_off=912`; the fused lane reproduces the unfused FP8 chain
(`KLD 0.000000` / `top-p 100.000 %`); the sub-128-token prompt is inert with no census line; `short_t=1726` is the
non-vacuity evidence that decode was declined; `-sm tensor` on 2 devices (`0,2`) and 3 devices (`0,1,2`) censuses
once per rank (2382 / 2907 launches); the kernel journal is clean.  **Both non-RDNA4 directions PASS**: gfx1151
on `halo` (`gemms=0`, text `b2db551df1f9`, no census) and gfx1100 on `fingon` (`gemms=0`, text
`fa04ca1a9853`), each on a build of the same tree, both with a clean kernel journal — so the switch really is
inert on the two RDNA3 devices the delivery validates, and `non_rdna4=0` in the census is explained rather than
ignored (there the pre-existing MMB tile already serves those GEMMs, so the FP8 decline path is never reached).  `scripts/validate-set.sh` **green** (strict apply to `058c798c6`, both optional artifacts on
their trees, credit 0 debt, rung reconciliation 0 unexplained / 3 new, closure clean, Windows portability clean);
`check-windows-portability.sh` and `check-windows-paths.sh` clean over the payload.

**And the two the tree still owed.**  `scripts/gate-prefill-logits.sh` on the **switch-off default path**:
**mean KLD 0.000000 / same-top-p 100.000 %** against the gfx1201 base (ctx 512, chunks 40) — the arm is dormant
when the switch is off, including the `ggml_cuda_mul_mat` dispatch it touches.  `scripts/check-offline-tests.sh`:
**OFFLINE_TESTS=PASS**, the default set materialised at `8e821c729` with strict `git am`, one CPU-only test build,
`ctest` green (4 environment-exempt: two need `torch`, one `jinja2`, one `git-lfs`; the delivery's five are in
the pass).  **Plus gate 47**, which the amendment owes because it touches `ggml/src/ggml-cuda/ggml-cuda.cu` — a file
optional `0100` patches: `scripts/gate-optional-build.sh` **OPTIONAL_BUILD=PASS** on the cumulative tree
`739ff009c` (`all` target, 16/16 shared libs resolve).  Both artifacts also still apply strictly to the new
default tree, so `validate-set` check 8 and gate 47 agree.  Their own behaviour gates (`gate-mixed-kv.sh`,
`gate-two-lane-prefill.sh`) are *not* re-run here: neither artifact's content changed, so what r502 measured is
still what ships; only the base tree they are cut against moved.  **All four gates now carry PASS evidence on
`058c798c6`** (`scripts/gate-evidence.sh check` answers `ok` for `mmb-fp8`, `prefill-logits`, `offline-tests` and
`optional-build`).

**Throughput, measured on the idle box afterwards** (`benchmarks/2026-12-12-pr488-mmb-fp8.md`, `-b 2048 -ub 2048
-fa 1 -r 3 -t 8`, `ROCBLAS_USE_HIPBLASLT=0` pinned, 27B, pp2048): `Q8_0` **1494.18 -> 2029.84 (+35.9 %)**,
`Q6_K` **1078.46 -> 1712.85 (+58.8 %)** and `UD-Q4_K_M` **1367.63 -> 1507.66 (+10.2 %)** on 1 device; `Q8_0`
**+32.8 %** at 2 devices and **+16.8 %** at 3, `UD-Q4_K_M` **+8.7 %** and **+6.3 %**.  Decode is flat and on the
same kernels (`20.53 -> 20.53` Q8_0, `33.59 -> 33.62` Q4_K_M).  The Q6_K row is the largest because the pinned
baseline is MMQ: **with the library default (`ROCBLAS_USE_HIPBLASLT` unset) the same three rows read +35.6 %,
+21.0 % and +7.6 %**, because the r483 hipBLASLt route then serves the Q6_K/Q4_K baseline while the FP8 number
itself does not move (1712.85 / 1707.09 / 1714.09) — so the pinned row is the mechanism claim and the unset row is
the product claim.  `scripts/check-hipblaslt-lottery.sh` reads **NO-CHOICE** on this line (one candidate per call,
320 calls, 8 fresh starts, one logits hash), so the pin is a portability precaution here and not a load-bearing
one.  The Q4_K_M row is
smaller here than the submission's pure-Q4_K file for the reason the census prints.

**A MoE target is a poor trade, measured.**  On `Qwen4-35B-A3B` (256 experts, top-8) the arm converts attention
and the shared expert and never the routed bank (census `gemms=134 dense=106(q80=106) glu_pairs=14`, per device,
against 1203 on the dense 27B): pp2048 **+6.3 %** pinned / **+5.0 %** at the library default, for mean KLD
**0.049023 / 88.863 %** under a 3-device layer split and **0.047054 / 87.882 %** under a 2-device tensor split.  So
six to eight times the dense cost for a sixth of the dense gain, because the slice a MoE leaves to a dense path is
the attention one.  Recorded in the benchmark file and the campaign record; the routed bank's lever stays
`MOE_KQ_F16`, which is what PR #491 extends.

**Not done, and not mine to do: the release itself.**  No tag, no push, no `fork-refresh.sh`, no container build —
those are the maintainer's sign-off, and the throughput arms (`llama-bench pp2048`, the `-b 2048 -ub 2048` A/B
per weight class) belong on the idle box with the rest of the release ladder rather than in the review.

## 261212.018 (r502) -- `TODO` #390 retired: the pair's host-expert livelock was the staging pipeline, and what is left is SHARED EXPERT-CACHE STATE -- refused by construction, and now gated

**Release r502** (`v19-8e821c729-r502`): the **default tree `eb4c8f3b2` and tip `71be0fa5c` do not move** -- this
release re-cuts **one optional artifact** (`0100-two-lane-prefill`, sha256
`73bd26a79a23a991311e5197a9561c1448594f23159956818fbd1435c1a7976a`, tree alone `4fae0d012`, cumulative with
`0101` `fae273d43`) and adds `scripts/gate-two-lane-prefill.sh` (gate 67).  `0101` is untouched.

**The row.**  `TODO` #390: `optional/two-lane-prefill` (`0100`) *livelocks* on a host-expert tier, because a pair
shares its backends between the two lanes while the staging transport's slots are per BACKEND -- and its re-entry
recipe was "partition the slots per lane (a lane offset, depth <= 2 each) and make the ids readback lane-local".
The status cell said the pair is refused on that tier since r369, which is honest, so the question was whether the
refusal is still needed and whether the recipe is the fix.

**What is actually true on the r501 tree** -- measured with the refusal removed (3 x R9700 gfx1201, 35B-A3B Q8_0,
`-sm layer -ot 'blk\.0\.attn_q\.weight=ROCm0'`, `MOE_EXPERT_HEATMAP=load` + `ROCBLAS_USE_HIPBLASLT=0` pinned,
`llama-bench pp2048 -b 2048 -ub 2048 -r 3`, A B B A, `-ts` dropped -- see below):

| arm | 1 lane | 2 lanes | |
|---|---|---|---|
| device-resident experts | 7240.1 / 7189.5 t/s | **8447.0 / 8379.6 t/s** | **+17.1 %** -- the artifact still earns its win |
| `-ncmoe 40` (host-expert tier) | 6907.3 / 6932.8 t/s | 6122.7 / 6107.4 t/s | **-11.8 %**, and the bench shapes ABORT |

1. **The livelock is already gone, and it was never the reason to refuse.**  The r369 port turned the staging
   pipeline OFF for a pair (`sched->pipe_on = false`, one INFO line) because its slots are per backend.  With the
   pipeline off the pair runs on the host-expert tier -- `llama-cli` even completes (4441 t/s against 4271) -- so
   the item's premise ("the slots alias, so partition them") no longer describes the state.
2. **What bites is the routed expert ENGINE, which no lane can own half of.**  The pair asserts
   `sched_a->backends[i] == sched_b->backends[i]`, so the expert cache's arena, its per-table expert -> slot maps,
   its in-place admission and its take-over promises are shared by both lanes.  Two interleaved lanes admit into
   ONE arena and both rewrite the ids a consumer reads: the shipped recipe cannot fix this (a second 24 GiB arena
   does not fit), and the measured consequence is the -11.8 % above plus
   `GGML_ASSERT(id >= 0 && id < n_expert)` in the scheduler's used-expert readback with real `[gfxhub] page fault`
   entries in the kernel journal for that pid.  An unpinned residency prior is worse (one arm read 961 t/s against
   6907 and then faulted), and `llama-cli` completing is exactly why a refusal must not depend on a shape that
   happens to survive.
3. **The refusal's predicate was narrower than the mechanism.**  `--moe-cache-mib` (upstream's `llama_moe_cache`)
   is the same class -- a per-backend slot map a host weight carries -- and the pair armed on it with no guard at
   all.  Widened at r502 to `cparams.moe_cache_size > 0`, and the WARN now names both
   (`host_experts = %d, moe_cache = %d`).

**What changed.**  `0100`'s arm gate keeps the refusal and widens it; its comment carries the measured mechanism
instead of the r369 livelock anecdote.  **`scripts/gate-two-lane-prefill.sh`** (gate 67) is the artifact's gate and
pins the whole class: the pair must ENGAGE in the one reachable layout (census + one greedy text across lanes 1/2);
`-sm tensor`, the host-expert tier and `--moe-cache-mib` must all be REFUSED with no enable line and the
single-lane answer; and the kernel journal must be clean over the gate's window (an arm that faults but prints the
right line is the defect).  **`--self-test`** requires a build *without* the refusal and rejects it: on the r501
artifact **4 of 14 checks fail**, and the pair arms on both refused tiers -- which is what makes the gate
non-vacuous.

**Gates** (all on the r502 optional build, tree `fae273d43`): `gate-two-lane-prefill.sh` **PASS 14/14** on gate
47's build, and its `--self-test` **rejects** the pre-r502 build (4 of 14 fail); **gate 47**
(`gate-optional-build.sh`) **PASS** (`fae273d43`, `all` target built, 16/16 shared libs resolve);
`scripts/validate-set.sh` **green** (strict apply to `eb4c8f3b2`, both optional artifacts on their recorded trees,
the cumulative order `fae273d43`, credit OK, rung reconciliation 0 unexplained, closure within the ratchet); the
default tree is untouched, so the default ladder's evidence carries forward on `eb4c8f3b2`
(`scripts/gate-evidence.sh check` reports `gate-prefill-logits` **ok** for it), and the default path was re-measured
on the optional build anyway: `gate-prefill-logits.sh` reads **mean KLD 0.000000** (limit 0.005) against the r501
base -- bit-inert, because this cut moves only the arm gate and its log line.

**Also fixed in flight (found while establishing the above).**

* **A GPU fault costs the box more than the fault.**  Each one wrote a `gpucore.<pid>.gpu` **60-72 GiB** into the
  CWD -- two of them filled `/home` to 100 % with no obvious culprit -- and KFD then leaked the dead process's
  whole VRAM allocation (3 x 31.5 GiB, `No KFD PIDs currently running`, kernel:
  `VM memory stats ... non-zero when fini`).  `scripts/check-gpu-faults.sh`'s header now says both, with the two
  switches that matter: `HSA_DISABLE_COREDUMP_ON_EXCEPTION=1` (dump off, fault still visible) and
  `sudo rocm-smi --gpureset -d <n>` (recovery -- no reboot needed).  The new gate sets the first for every arm.
* **`-sm layer -ts a,b,c` is not inert on this tree**: it puts the whole model in ONE buffer on the first card
  (35B-A3B Q8_0: `allocating 34667.78 MiB on device 0`, load fails; the same model loads on 3 cards without
  `-ts`).  `0100`'s README arms all quote `-ts 1,1,1` (inert on the trees that recorded them), so the README now
  says to drop it, the reachable layout is `-sm layer -ot <pattern>` alone, and the gate uses that.
* **Step numbering drift, reported not renumbered:** gate numbers **62** and **66** are each claimed by two
  different gates (`gate-gdn-folds.sh`/`gate-cache-ram.sh`, and `gate-gdn-conv-norm-wave.sh`/
  `gate-cublas-residency.sh`).  A renumber would have to edit dated records (`INVARIANTS.md` r496, today's r489
  entry), so the new gate takes the next free number (**67**) and the collision is left to the maintainer.

**Records.**  `optional/two-lane-prefill/README.md` (new top bullet + *The r502 re-cut* + the `-ts` note + the
refused-tier row), `optional/README.md`, `MANIFESTS.md` gate 67, `AGENTS.md`'s gate table, `scripts/README.md`,
`INVARIANTS.md` r502, `TODO.md` (#390 removed), `scripts/check-gpu-faults.sh` header, `release.json`.

**Release actions (r502).**  Commit + tag `v19-8e821c729-r502` pushed to `origin`, and CI is **green** on both
(`Validate delivery set` on `main` and on the tag, `Release patch set` on the tag) -- the tag is what the worker
watcher polls for.  **The fork needed no re-cut**: the default tree did not move, so `rdna-boosts` already carries
`.tip` `71be0fa5c` (`gh api repos/stew675/llama.cpp/branches/rdna-boosts --jq .commit.sha` reads
`71be0fa5c294…`, and a deterministic re-cut of an unchanged tree reproduces that id by construction) -- compare
trees, never wall clocks.  Images: the source tree is identical to r501's, so the worker's rebuild of this tag is
the same content (`CONTAINERS.md`); `scripts/build-containers.sh --verify-only` against the worker's result is the
check owed once it reports.

## 261212.017 (r501) -- `TODO` #388 retired: the tensor split consumes its staged slots IN PLACE, and the Meta drain's guard now outlives the launches it protects

**Release r501** (`v19-8e821c729-r501`, tip `71be0fa5c`, tree `eb4c8f3b2`): one block amendment (`0012`), no re-base,
no file moved out of a block, both optional artifacts re-cut onto the new tree.

**The row.**  `TODO` #388 said the `-sm tensor` split gets the staging transport's depth, region and selector but not
its **fill-ahead** and **in-place consume**.  Re-assessed on the r500 tree: the fill-ahead half is closed on
measurement (a fourth staging buffer is worth 0.0 % on this form -- r497's depth-4 experiment), and the in-place half
turned out to be blocked by a **lifecycle defect**, not by the expert cache.

**What was actually wrong (two defects, both pre-existing).**

1. **The drain and its `stage_guard` were scoped inside `if (needs_rebuild)`** in
   `ggml_backend_meta_graph_compute`, which closes ~380 lines *before* the subgraph launch loop.  So the guard
   restored `simple_tensor->data` before the consuming graphs were launched: the consumer always read the
   never-filled split input.  That is the `3333…`/`////` corruption the 2026-11-27 campaign recorded and attributed to
   the cache (the receipt in `wip/tensor-split-stage-overlap/`), and it is also why an in-place *overlap* of the drain
   could never work.  A graph the scheduler REUSED was never drained at all -- benign for a static host weight, but
   the slot's bytes are only guaranteed for the pass that staged them.
2. **In place needs a CACHE-side answer.**  A routed expert table's consumer does not read `simple_tensor->data`: it
   asks `moe_cache_get_table`, which answers with the arena or a remap.  The transport now registers the ring slot as
   an **identity view** of the table (`moe_cache_pass_view`, a new appended iface hook, keyed on the tensor pointer the
   transport repoints as well as on the table); the cache serves it before every other branch -- any width, any
   residency state, even a table whose own fills failed -- because the slot IS the table's identity geometry
   (`stage_input` compacts each device's whole slice with expert `e` at `e * expert_bytes`).  A geometry it cannot
   express (a fused multi-range or padded slot) declines and the transport drains as before.

**Measured** (2 cards `-sm tensor`, Flash-Next IQ3_XXS, 89k prompt, `-ub 8192`, pinned mirror, rotating ABBA, n=2-3,
per-arm spread 0.0-0.2 %, `pswpout` flat): in place against the drain **+1.53 %** at 39.9 % coverage (3063.6 vs
3017.3) and **+2.90 %** at 60.0 % (3198.4 vs 3108.3).  The in-place/gather curve reads +7.9 / +2.1 / -1.6 / -5.1 % at
39.9 / 60.0 / 69.9 / 80.0 % coverage and its linear crossover is **≈ 62.7 µs/token**, against the shipped 66 µs
threshold -- so **the drain copy was not what set the form's crossover** and `GGML_SCHED_STAGE_EXPOSE_US_SPLIT` stays
66, with the default picking the winner at every measured point.  Census on the same shape: `staged in-place:
set=3102 served=3102 declined=0` (every staged chunk served, none falling back to a copy).

**Purity.**  One greedy text hash across in-place / drain / gather on two shapes (field shape `97a8c2a4929b`, gate
shape `e2dde701fc04`); the canonical prefill-logit point 0.000000 / 100.000 %.  The `--ab
"GGML_STAGE_META_INPLACE=0"` KLD point reads -0.000000 but its ppl shape never carves the region (`set=0`), so it is
recorded as a general point and **not** as transport evidence.

**Also corrected, in the records this row owns.**  `DIAGNOSTIC.md`'s `GGML_STAGE_META_REDIRECT` row said the blind
redirect corrupts because the cache ignores the slot: the measured cause was the guard's scope (the redirect reads
the same text once the guard lives long enough), so the row now says what the arm actually is.  `ENVIRONMENT.md` and
`DIAGNOSTIC.md` §31 said the `stage_input` form "pays one extra device-to-device copy" -- it does not any more, and the
`EXPOSE_US_SPLIT` rows now say the copies were not what set that constant.  `AGENTS.md`'s staging row and
`MANIFESTS.md` gate 10 name section G.

**Gates, all on tree `eb4c8f3b2`** (`scripts/gate-evidence.sh`): `gate-stage-keepup` **PASS** (sections A-G; G is new:
`set=234 served=234 declined=0` on the small MoE, the kill switch restoring `set=0`, one text hash across the three
arms; A-D and F ran at `NCMOE=40` to bound the pinned pool on this box -- same text hash `bfe4242c6a53` as the r500
record, so the slot form is untouched), and **section G FAILS on the pre-r501 build** for the right reasons (no
in-place census, no in-place line, and the kill switch has nothing to restore) while the text oracle passes on both.
`gate-host-pool` **61/61** on the field host set (a first attempt on the small MoE failed 9 *arm-vacuous* guards -- the
shape cannot reach the pool's pressure arms -- so the run that counts is the field one), `gate-moe-promise` **PASS**
(stale=8352 non-vacuous, fault arm 240/240 repaired, same text), `gate-prefill-logits` **PASS** (0.000000 / 100 %),
**gate 47** **PASS** (cumulative optional tree `c9b008a2`, `all` target, 16/16 shared libs resolve) and
`gate-mixed-kv` **12/12** on the artifact's own FA quant set.  `check-shlib-symbols.sh` 16/16.
`scripts/validate-set.sh` **green** (strict apply to tree `eb4c8f3b2`, rung reconciliation, closure 11 within the
ratchet of 32, rung syntax at its 76 baseline, credit 0 debt).

**Both optional artifacts were re-cut** onto the new default tree: `0101`'s diff is byte-identical (`git patch-id`
compared, only its exported commit id and `index` lines moved), `0100`'s hunk CONTEXT in `ggml-backend-impl.h` moved
because `0012` now appends a field exactly where it patches -- its own `+`/`-` lines are unchanged.  New sha256
`904b2887…` / `6678f9b6…`, trees `285f8a71` / `084e0798`, cumulative `c9b008a2`.

**The campaign** `wip/tensor-split-stage-overlap/` is done and moved to
`archive/work/tensor-split-stage-overlap/` (its `README.md` keeps the two root causes, with the drain-scope one now
written the way the measurement found it); `wip/CAMPAIGNS.md` records the closure and no stub is left behind.

## 261212.016 (r500) -- `TODO` #471 retired: the r381 fill-floor verdict is per DEVICE, and a decline wins over the pair

The r381 fill floor asked a question about a LINK (`slab_transport_fill_keepup`, one 2 MiB pinned probe per card) and
spent the answer on a **process-wide** decision, from **one** latch (`static int g_transport_fill_verdict`, first
device to ask wins, the rest never probed).  On a mixed-link pair that is an enumeration order, not a rule: measured on
the r499 tree with the floor raised between this box's two cards (`GGML_SCHED_STAGE_FILL_GBPS=15`, pair `0,1`), the
pair printed **one** fill check (device 0, **19.8 GB/s** -> "at or above it") and carved `transport_req=1.32 GiB` on
**both** devices, while card 1 **alone** at the same floor read **11.4 GB/s** -> `BELOW it` -> `0.00 GiB`.  The cost of
the latent half is the r381 class: an un-hideable fill becomes the critical path of every split and the region's VRAM is
paid twice (eviction, then refill after the drop).  It is latent here only because the shipping floor (10) sits under
this box's x4 card (11.4-13.8 measured); it is active on the r381 reporter's box, whose fill is 7.9.

**The fix (block `0012`, `TODO` #471).**  `g_transport_fill_memo` holds `verdict[device]` (`-1` unknown) plus a sticky
process-wide `declined`; a KEEP latches only for the card that measured it, a DECLINE latches for the whole process.
The carve answer stays asked once (`g_transport_zero_carve` -- it takes the expert cache's mutex), so the latch gained
one **escalation** branch: a later device's decline flips it, and the device's own region request then reads 0 so the
following `ggml_cuda_slab_set_stage_region(0)` withdraws the request for every slab.  Every preflight runs at model load
before any slab exists, so the escalation lands before a carve is taken.  **One part of the row's sketch turned out to
be unnecessary**: because a decline wins there is no mixed carve/no-carve outcome left to express, so the region
request did **not** need a device argument -- its single process-wide value is already the minimum across the devices
that kept.

**Measured after the fix** (same arms): the pair reads `BELOW it` (device 1 probed at 11.4 GB/s) with
`transport_req=0.00 GiB` on **both**, in **both** enumeration orders (`0,1` and `1,0`), and on the original
`-sm tensor` shape (20.0 / 12.0 -> `0.00` / `0.00`).  The fast card ALONE at that floor still carves `1.32 GiB`; the
pair at the shipping floor of 10 (25.0 / 13.8) still carves on both, so the delivery's own arms are untouched by
construction (a GATE, not a re-tuning).

**The instrument the row asked for, and the negative control.**  `scripts/gate-stage-keepup.sh` could not see this
class: its arm B forces EVERY device to decline (`GGML_SCHED_STAGE_FILL_GBPS=999`), so the latch never disagrees with
itself.  New **section F**: each card is measured ALONE first, the floor is DERIVED between the two fills (so the arm
travels to any mixed pair instead of hard-coding this box's ~19/~11.4), and then the pair must read
`transport_req=0.00` on EVERY device with `BELOW it` printed -- against three non-vacuity controls (the same pair at
`GGML_SCHED_STAGE_FILL_GBPS=1` carves on both, the fast card alone carves at the derived floor, the slow card alone
declines).  A homogeneous pair (fills within `MIX_MIN_DIFF` percent) SKIPS with the number and does not pass.  On the
**pre-fix** build F FAILS exactly the two defect assertions (`the pair still carved somewhere: dev=0:1.32 dev=1:1.32`,
`no device reported BELOW it`) and passes all three controls -- which is what makes the arm evidence.  A `SECTIONS=`
selector was added so one section can be re-run (the negative control is `SECTIONS=F`).

**Gates run (tree `bd83e431a`, all recorded in `scripts/gate-evidence.sh`).**  `gate-stage-keepup.sh` **22/22 PASS**
on the fast card (A-F) and **22/22 PASS** on the slow card (`DEV=1`, fill 11.7 GB/s, A-F); same-seed greedy text is
one hash on every arm (`bfe4242c6a53`, and `4c86f56df048` for section E's layer pair), **including across the pre-fix
and post-fix builds** (the pre-fix `SECTIONS=A` arm reads the same `bfe4242c6a53`), which is gate 10's "default
configuration's greedy text unchanged".  `gate-host-pool.sh` **61/61 PASS** (every arm one text `83d058e8af9c`, the
`pinlate` KLD point -0.000000 / 100 %).  `gate-prefill-logits.sh` **PASS**: mean KLD **0.000000**, same-top-p
**100.000 %** (canonical point, 27B Q8_0, 3 devices `-sm layer`).  `validate-set.sh` **green** (checksums, fresh-tarball
strict apply to the tree, both optional artifacts alone and cumulatively, rung reconciliation **0 unexplained**,
`check-credit.sh` 0 debt, block closure within the ratchet, rung syntax scan at its 76 baseline, system headers, tree
hygiene).  Both optional artifacts were **re-cut onto the new tree** (their own diffs unchanged), so **gate 47**
(`gate-optional-build.sh`) is owed and **PASS** -- cumulative tree `690c36f4`, the `all` target, one build -- and
`0101`'s own gate `gate-mixed-kv.sh` **12/12 PASS** on that build (FA `7750/7750` default, `7734/7734` on both kill
switches, three width-purity rows, three texts, both refusals, journal clean).  `check-shlib-symbols.sh` 16/16,
`check-gen-docs.sh` and the two Windows checks green; the whole-set `all` build is the tree built and gated.

**Records.**  `INVARIANTS.md` r500 (and r497 item 4 corrected in place: the follow-up is done);
`patches/README.md` block `0012` (261212.016 amendment); `benchmarks/2026-12-12-stage-select-per-form.md` §8 (the
before/after table); `MANIFESTS.md` gate 10 (the pair arm and the per-device pass criterion); `ENVIRONMENT.md` §31 /
`DIAGNOSTIC.md` §31 (the floor's pair semantics, no new variable); `TODO.md` #471 retired (the row and its detail
section removed, the handle kept in the numbering note so dated records still resolve); `AGENTS.md` / `scripts/README.md`
gate rows (section F).  **Found and fixed on the way:** `patches/README.md`'s block index carried a `+/−/files`
column that had drifted from the patches themselves for several releases (e.g. block `0016` read `+15336 / −4549`
against the shipped `+16717 / −4798`); all twenty rows are now re-derived from `git format-patch`'s own diffstat, so
the index is checkable against `patches/` rather than against memory.  Release:
`v19-8e821c729-r500`, tree `bd83e431aa35c5b175fe3701c53d7555a986abf9`, tip `c90e407c2`, optional trees `69a65d09b` /
`7b971110e`, optional-all `690c36f4`.

## 261212.015 (r499) -- `TODO` #382 retired: the tool-text protection tokenizes the prompt's INPUT PARTS, and the vision server was not reading the prompt the census described

`TODO` #382 was the design debt behind block `0016`'s r357 tool-text protection: the chat renderer already marks every
span of the prompt that came from the request (`common_chat_prompt_part::is_input`, from `jinja::MARK_INPUT`) and
nothing consumed it, so a tool result's special-token strings had to be wrapped in two noncharacters (U+FDD0/U+FDD1)
before the template and re-tokenized by hand.  r499 takes the redesign, in two halves.

**The tokenizer half (block `0012`).**  `llama_vocab::tokenize` gains an overload carrying a set of byte spans
(`text_spans`, `std::vector<std::pair<size_t,size_t>>`), exposed as `llama_tokenize_text_spans` in the staging header
`src/llama-ext.h` (upstream's `include/llama.h` does not move) and as a `common_tokenize(...)` overload beside the
existing one.  Inside `tokenizer_st_partition` a match that **overlaps** a span is not a match and the search resumes
past it: everything outside the spans is tokenized exactly as before, the characters are untouched, and only what
becomes a token changes.  The two designs #382 named both fail on contact: `parse_special = false` still matches
USER_DEFINED tokens (a `<think>`, a `</tool_call>`), and per-PART `tokenize()` calls re-run the SPM / Gemma4
`add_space_prefix` logic and insert a space the client never sent -- which is exactly why r357's workaround had to
require byte-level BPE.

**The server half (block `0016`).**  `oaicompat_chat_params_parse()` computes the byte spans of the prompt's input
parts and tokenizes the whole prompt once with them; the token array is the prompt.  Deleted with the marks: the
insertion, the intactness heuristic (`tool_text_marks_intact`), the hand-rolled `tool_text_tokenize*` pair, the
client-mark strip, and the **second template render** (`/apply-template` 4 ms default vs 4 ms switch-off with a forged
118-byte tool result).  The space fallback survives only where the spans cannot reach -- a request that **carries
media** (the prompt stays a string for mtmd) and the legacy `--jinja`-off route (it renders its own prompt and marks
nothing) -- and is still keyed on the request's media, never on the server having an mmproj.

**Coverage, measured on the gate (56/56 PASS, 0 skipped, tree `b195df052`):** the five probes that used to be
forgeable now read the template's own special-token count -- tool result 20 (switch off 25), tool-call arguments 20
(25), an assistant reply 26 (30), a USER message **10** (15: `#383`'s "by design" case, covered for free), a
USER_DEFINED `<tool_response>` in an assistant reply 26 (28).  Every probe's `/apply-template` text is byte-identical to
the switch-off arm, every probe's `usage.prompt_tokens` equals its census `prompt_tokens`, and a `gemma4` vocab (not
byte-level BPE) keeps a `<mask>` in user text at the template's own 7 special tokens against 9 with the switch off, the
text unchanged -- the class r357 had to break with a space, which moved the text.  A client's own U+FDD0/U+FDD1 are now
kept in BOTH arms, because there is no mark space to defend.

**A defect found on the way, and the instrument that would have caught it at r357.**  On a server started with an
mmproj, `handle_completions_impl()` took the mtmd branch FIRST (`chat_session.has_template()`), which re-tokenized the
session's prompt string and **ignored the token array** the parse function had produced.  A TEXT-ONLY request on a
vision server therefore ran the unprotected prompt: measured on the r498 build, the census said 383 tokens and
`/apply-template` showed the protected text while the model received **390** (stock 360) -- the forged strings as real
tokens *plus* the mark characters as text, i.e. worse than the kill switch.  Both of the gate's r357 oracles were
computed inside the parse function, so both were green.  The fix is one condition (`prompt.is_array()` takes the
generic path); the instrument is the new gate arm that compares the server's own `usage.prompt_tokens` with the census
(381 == 381 on the vision server now, and every text-arm probe too).  This is `INVARIANTS.md` r499 item 2.

**One behaviour change to state**: an assistant's control-token string echoed back by a client is now kept as text
under `--special` as well (r357 exempted assistant text there).  The characters are identical; the token ids are not, so
a prompt cache stops matching that tail.  That is the uniform rule the redesign asks for, and `DIAGNOSTIC.md` §26 says
so.

**Records.**  `INVARIANTS.md` r499; `patches/README.md` blocks `0012` and `0016` (261212.015 amendment);
`DIAGNOSTIC.md` / `ENVIRONMENT.md` §26; `MANIFESTS.md` gate 43 (rewritten: nine arms); `scripts/gate-tool-text.sh`
(rewritten, 56 arms, plus a `gemma4` model option and a `--no-gemma` skip); `TODO.md` #382 retired, `#383` amended to
the limitations that remain (meaning-level injection, the realtime endpoint, media and the legacy route).  `#382`'s
credit is unchanged: the protected-string enumeration, the space fallback and the census are @overdoingism's (PR #360,
`archive/work/tool-text/` keeps the r357 measurements and the submitter's record, with a header note that the mechanism
is history).  Release: `v19-8e821c729-r499`, tree `b195df052a3a8b099103c6e36711f1211b9e6dd0`, tip `db4af87e0`;
`scripts/validate-set.sh` green (checksums, fresh-tarball strict apply, file-set reconciliation 0 unexplained, credit),
gate 47 (`gate-optional-build.sh`) PASS on the cumulative optional tree `6e46b4690` after both optional artifacts were
rebased onto the new default tree, `gate-mixed-kv.sh` **12/12 PASS** on that build (0101's own gate), gate 49
(`check-offline-tests.sh`, upstream's ctest on a CPU-only tree) PASS with its four documented environment exemptions,
and `check-shlib-symbols.sh` / `check-windows-portability.sh` / `check-gen-docs.sh` green.

## 261212.014 (r498) -- `TODO` #395 retired: the batched state copy has ONE destination (block `0012`), and the shapes the deleted single region served are region 0 of the packed set

`TODO` #395 scheduled this deletion one release after r379 flipped the per-device default, so the kill switch could
run a release first.  It has (r380-r497).  What is gone: **`LLAMA_STATE_STAGE_PER_DEVICE`** (and its `DIAGNOSTIC.md`
§4 row), `llama_context::state_stage()` and `buf_state_stage`, and the single-region branches of
`llama_io_write_host::flush_async` / `llama_io_read_host::flush_async` -- ~250 lines removed against ~120 added, all
in block `0012`.

**The deletion had to keep two shapes, and it does so with the same code rather than a second copy of it.**  A
non-split output device (one GPU, and `-sm layer`, where `dev_output()` is not the Meta device) is now **one region on
the output device's own pinned host type** -- logically r96's buffer -- and `state_stage_dev_begin` builds **one
`n_rows == 1` slice per window** there: the copy is exactly the one whole-window 1-D read/write the deleted branch
issued, the group and event plans are unchanged, and the census calls it the `one-row` class.  `llama_state_copy_staged`
(the r157 device-state band) reads region 0, as it read the single region.  A flush that genuinely declines (plan
missing / not adding up, a window the split cannot read, an allocation failure, no host buffer type -- a CPU-only
context) falls to the **per-tensor** path (`ggml_backend_tensor_get_n`/`set_n`) that `LLAMA_STATE_ASYNC=0` and the
`_MAX_MIB` cap always used, so no new code carries it.

**The row's own open question is answered by a census, not an argument -- both `ggml_cuda_rows_to_host` arms keep
callers.**  With the state destination packed, the state flush issues **480 `arm=tight` and 0 `arm=per-row`** on the
2-device split arm (`tight 40 + one-row 360` per flush x 3 flushes), and **no `d2h:` line at all** on a non-split
flush.  `per-row` is live from the **output/logits read**: `d2h: dev N 'result_output' arm=per-row` **130 times per
gate arm** on 35B-A3B + DFlash2 (a 2-4 row verify batch at pitches 496640/993280).  `staged` is what the
**synchronous** arms use (120 reads -- the per-tensor `get_tensor_n` -> 2-D getter route and the KV region helper).
Neither arm may be deleted on the strength of a state-path census (the r379-wip lesson, re-used here).

**Correctness, with real models on the established gates** (all on gfx1201 / ROCm 10.2):

* `scripts/gate-state-pipe.sh` canonical 2-device `-sm tensor` (35B-A3B UD-Q4_K_M): **PASS**, 5/5 restored cycles
  byte-identical on all five arms, save+load **0.38x** the synchronous arm (15.6 vs 40.7 ms; r497 shipped 0.36x).
  `KV_WINDOW=4096`: **PASS**, **0.43x**.  `-sm layer` 2 devices: **PASS** (1.01-1.28x, identical bytes).  1 device:
  **PASS** (`state stage: not a split, 1 region, 80 whole-window piece(s)`, 0.98x).  35B-A3B + DFlash2 speculator:
  **PASS**, 0.28x.
* **Long context, multi-request** (27B Q8_0 dense, 3 devices `-sm tensor`, `-c 61440`, q8_0 KV, `--cache-ram`, the
  shipped 58 691-token `prompts/long-context-70k.txt`): five requests -- cold prefill, a cache-prefix extension (a
  state restore), a displacing prompt, then the first two re-sent (two more restores).  The r497 build and the r498
  build read the **same five hashes** (`aff06ada6a66`, `4cae59542b3e`, `a0dfa9a72f0a`, then `aff06ada6a66` and
  `4cae59542b3e`), the same `prompt_n`/`cache_n` (58691/0, 17/58687, 533/0, 4/58687, 17/58687) -- and the 960-char
  answer was READ: it names all twelve wikitext articles (Boulter, Du Fu, "Kiss You"/One Direction, the Ise-class,
  Rifenburg, the 1933 Treasure Coast hurricane, Naktong Bulge, Hed PE, ironclads, Little Gidding, Portage to San
  Cristobal, Temnospondyli) and truncates only where the token budget ends.  With the batched path forced
  (`LLAMA_STATE_ASYNC_MAX_MIB=16384`) the same arm save+restores a **2 100.9 MiB** state (128 pieces, 8 groups, 3
  regions, 196.85 ms at 12.4 GiB/s; restore 155.76 ms) and reads the **same five hashes** -- i.e. the packed
  destination, the per-tensor path and the r497 build are one answer at the largest state a release ships.
* **The same arm at 5 246 tokens on the non-split shape** (35B-A3B UD-Q4_K_M, 2 devices `-sm layer`, `-c 16384`,
  `--cache-ram`; 3 requests, 2 restores): byte-identical to r497 (`5b9329153b51`, `4a7677317ea2`, `5b9329153b51`).
  The `-nkvo` + `-sm tensor` pair is REFUSED AT LOAD identically by both builds (`ggml-backend-meta.cpp:1718` split
  axis assert), so the declaration that shape would exercise is not reachable either way.
* `scripts/gate-ckpt-reuse.sh` (Qwen3.5-4B, 5 257-token prompt, 4 requests, hybrid checkpoints): **PASS** on the new
  build AND on the r497 build, and the four request texts are byte-identical across the two (`prompt_n` 5257/9/8/7
  with `cache_n` 0/5253/5258/5262 -- the restores really happened).
* Same-seed greedy coherence vs the r497 build, byte-identical on six arms: 4B 1 GPU `1c5d32ac537d`, 4B 3 GPU
  `-sm tensor` and 4B 2 GPU `-sm layer` the same hash, 27B 3 GPU `-sm tensor` `da2e2d192e21`, 35B-A3B 2 GPU
  `-sm tensor -ncmoe 10` `627b2ebd7792` and the same with `--spec-type draft-dflash2` `627b2ebd7792`.
* `scripts/gate-prefill-logits.sh`: **0.000000 / 100.000 %** on tree `f107e8af2`.
* `tests/test-llama-context` on 2 devices `-sm tensor`: `cp_h`/`cp_d`/`cp_h_s`/`cp_d_s`/`rt`/`state_load`/`frag`/
  `rollback*`/`replay`/`shared`/`clear`/`ps`/`noalloc`/`rot` OK; on `-sm layer` 18/18.  One pre-existing limitation is
  visible only on the tensor arm: `rf` (the corrupted-restore case) sets `opts.fa = DISABLED` on purpose, so
  `-sm tensor` cannot create its context ("SPLIT_MODE_TENSOR requires flash_attn to be enabled") -- the case's own
  design, not the state path, and the CPU CI arm runs it.
  `tests/test-backend-meta-plan` 26/26 (both directions), `test-backend-tensor`, `test-kv-cache`, `test-fp8-kv`,
  `test-arg-parser`, `test-recurrent-state-depth*` all pass on the CPU build; only `test-kv-cache-scales` (needs
  `torch`, allowed by `check-offline-tests.sh`) fails.

**Docs.**  `DIAGNOSTIC.md` §4 (the switch's row deleted; the `LLAMA_STATE_TIMING` row now describes `state stage:
region N: dest ...`, the non-split line and the one-row-class read that leaves no `d2h:` line), `ENVIRONMENT.md` §4
(`LLAMA_STATE_ASYNC_MAX_MIB`: regions per device, per-tensor decline), `MANIFESTS.md` gate 10 (its (f) control is now
the shape SET -- the 2-device split, `-sm layer`, 1 device -- graded against the synchronous arm, because there is no
switch left to turn the old path on), `AGENTS.md`'s state-save gate row, `patches/README.md` block `0012` (the
261212.014 amendment and the `330+319` line counts), `INVARIANTS.md` r498, `TODO.md` #395 removed and recorded closed.

## 261212.013 (r497) -- `TODO` #471 filed at the maintainer's instruction: the r381 fill-floor verdict is one bit for the whole PROCESS

The finding recorded in `INVARIANTS.md` r497 item 4 and `benchmarks/2026-12-12-stage-select-per-form.md` §4 was
filed as a forward-looking item on the maintainer's instruction (their call, 2026-12-12: this one is worth tracking,
unlike the depth question).  Substance, which the row carries:

* `slab_transport_fill_keepup()` (`ggml-cuda.cu`) keeps its verdict in ONE `static int g_transport_fill_verdict` and
  returns early once it is set, so on a mixed-link pair the first device to ask answers for both and no other device is
  probed -- while the region, the slots and the fill are all per device, and every other pair-wide answer in this
  transport is already taken over the slowest child (`stage_h2d_gbps` and `slab_stage_slots` both return the min).
* Reproduced on this box (r497 tree) with the floor raised between the two cards' fill rates
  (`GGML_SCHED_STAGE_FILL_GBPS=15`, pair `0,1`): device 0 fill **18.7 GB/s** -> keep, device 1 **never probed**, the run
  **carves** (`transport_req=0.40 GiB` on both, `transport buffers: 3 -> 2`); the SAME card alone at the same floor
  reads fill **11.5 GB/s** -> "BELOW it" -> `transport_req=0.00 GiB` and gathers.  The answer follows enumeration order
  (`-dev`/`HIP_VISIBLE_DEVICES`), not the hardware.  Latent at the shipping floor of 10 (this box's x4 fills at 11.5);
  active whenever the slow member is under the floor, and its cost is the r381 class on that half.
* `scripts/gate-stage-keepup.sh` cannot see it (arm B forces EVERY device to decline, so the latch never disagrees);
  the arm the fix owes is two cards with different fills and a floor between them, `transport_req=0.00` on both plus a
  fast-card-alone non-vacuity arm.

Fix sketch (per-device verdict + a sticky process-wide `declined` that wins + a per-device keep memo; then the
process-wide `ggml_cuda_slab_set_stage_region()` request has to become per device or the minimum) is in `TODO.md` §471.
The next free handle is `#472`.

## 261212.012 (r497) -- the depth-4 experiment: a fourth staging buffer is worth nothing on either tier (no delivery change)

Post-tag measurement of the depth question the #387 investigation raised (`GGML_SCHED_PIPE_MAX_BUFS` is 4, the env is
clamped to 0..3, and a host MoE layer is three splits, so depth 3 never has a next-layer fill in flight).  A scratch
build widened the clamps to 4 (4 lines, not shipped) and the arms were run at pinned depths, steady-state seconds per
ubatch, Flash-Next 89k `-ub 8192`:

* **One device (slot form, where the pipeline primes):** 39.9 % 2516/2519 (depth 3) against 2509/2518 (depth 4),
  59.9 % 2548 against 2521, 79.9 % 2532 against 2548, and on the half-rate x4 card 2105 against 2130 -- i.e.
  **-1.1 % .. +1.2 %**, run noise, for a region that grows 1350 -> 1800 MiB.
* **Two cards `-sm tensor` (where `pipe_on` is OFF and the Meta form primes nothing):** 39.8 % 3210 against 3203,
  79.9 % 3533 against 3533 -- **0.0 %**, for a region that grows 810 -> 1080 MiB.

So the depth is not what limits the crossover: the slot form's fill-ahead is already saturated at three splits of
lead, and the `stage_input` form has no fill-ahead to deepen.  The levers that would move it are `TODO` #388's
per-split drain + `stage_prefilled` flag, or a layer-granular fill (which needs the layer-sized unit REVIEW #24
removed) -- and each owes its own re-measurement of the 38/66 us/token crossovers.  Numbers in
`benchmarks/2026-12-12-stage-select-per-form.md` §7; the scratch branch was deleted and the build restored to the
release tree `a72fbbff9`.

## 261212.011 (r497) -- release actions: tag, delivery push, CI green, fork re-cut (tip `4382b1c4c`), images are the worker's backlog

Tag **`v19-8e821c729-r497`** on `e2d7d2f4`, pushed with `main` to `origin`
(`github.com:stew675/llama-cpp-rdna-boosts`); CI green on both workflows (`Validate delivery set` on `main` and on
the tag, `Release patch set` on the tag).

Fork refresh (`scripts/fork-refresh.sh --push --yes`): 20 default patches applied strictly at `8e821c729`, applied
tree == `release.json.tree` (`a72fbbff9`), applied tip **`4382b1c4c`** == `release.json.tip`, force-with-lease pushed
to `git@github.com:stew675/llama.cpp.git` (lease read the previous `276a757c6`).  Honest freshness read:
`gh api repos/stew675/llama.cpp/branches/rdna-boosts --jq .commit.sha` reads `4382b1c4c` -- the branch's NEWEST commit
is authored 2026-11-29 (block `0300`), which is the reproducibility contract, not staleness.

**`scripts/gate-evidence.sh check` could not read its own documented comma list** (found answering this release's
runbook: `--gate gate-stage-keepup,gate-host-pool,...` read as ONE gate name and answered OWED for four recorded
PASSes -- it fails loud, never silently green, but it would have re-bought the ladder).  The `--gate` argument is now
split on commas; repeated `--gate` still works.  Scripts-only, no patch artifact and no gate owed.

**Container images: built off-host and VERIFIED.**  `radiance`'s cron watcher picked the tag up on its next tick
(`11:20:02 new release v19-8e821c729-r497 (last built: v19-8e821c729-r496); building (attempt 1/3)`) and reported
`11:40:02 up to date (v19-8e821c729-r497)` -- the 11-arch build finished in ~20 minutes, not the 90 the estimate
allowed.  Verified on this box, because a push's exit status is not proof (issue #364):
`scripts/build-containers.sh --verify-only` reads **6/6 tags PRESENT** (`full-rocm-10.2`, `rocm-10.2`, `latest` and
the three pinned `-v19-8e821c729-r497` / `-8e821c729` forms, all `sha256:0a6857e2dec9`), every moving tag carries
this release, and the `full-rocm-10.2` module covers all eleven architectures (gfx1030-gfx1201).

## 261212.010 (r497) -- `TODO` #387 retired: the stage-vs-gather crossover is a property of the staging FORM, measured on three shapes

**Release r497** (`v19-8e821c729-r497`, tip `4382b1c4c`, tree `a72fbbff9`): one block amendment (`0012`), no re-base,
no file moved out of a block.  The row asked for a per-tier calibration of `GGML_SCHED_STAGE_EXPOSE_US`; the
investigation found the remaining defect somewhere else, in the r375 MEASURED rule.

**What was wrong.**  Above the expert-cache band on a `-sm tensor` split, `fill bytes / gather read` measures
**1.10x-1.35x at every coverage** (the staged fill and the device gather move about the same exposed set), so the
rule's `> 2.0x` gather band is never reached and the shipped default staged up to full residency.  Measured on the
r496 tree (2 cards, 89k prompt, `-ub 8192`, steady-state seconds per ubatch, arms `GGML_SCHED_DEVGATHER=0|2`): staging
wins at 60 % coverage (73.5 µs/token exposure, **+3.0 %**) and the gather wins at 70/80/90 % (55/37/19 µs,
**+0.8/+4.8/+8.7 %**) -- the default paid 4-9 % in the band where the gather is better.  The crossover differs by FORM
because the Meta backend's `stage_input` has no fill-ahead and pays one extra device-to-device copy: measured
**62/67/70 µs/token** on Flash-Next IQ3_XXS (40.9 GiB host set), Qwen4-35B-A3B Q8_0 (28.7 GiB) and Qwen4-35B-A3B
UD-Q4_K_XL (19.9 GiB), against the slot form's unchanged 38.

**The fix** reads three bands: `fill <= gather read` stages (the one-device tier, 0.13x-0.72x, where staging is
+12.6 %/+18.7 % at 56 %/45 % and an exposure-only rule would have gathered), `fill > GGML_SCHED_STAGE_FILL_RATIO`
gathers, and in the degenerate band the form-calibrated exposure decides.  `GGML_SCHED_STAGE_EXPOSE_US` (38) keeps the
slot form; `GGML_SCHED_STAGE_EXPOSE_US_SPLIT` (66, new) is the `stage_input` form's.  The `-lv 4` decision line now
prints the ratio band and the exposure with the form and its threshold.

**Measured effect of the shipped change** (2-card tensor split, steady-state): 80 % coverage **3376 -> 3552 t/s
(+5.2 %)**, 90 % **3413 -> 3707 (+8.6 %)**, 70 % 3327 -> 3359 (+1 %), <= 60 % unchanged; Qwen4-35B-A3B Q8_0
+2.4 %/+5.3 % at 60/70 %; one device and `-sm layer` decisions unchanged (the three one-device points keep their
staged verdict through the ratio band).  A transport change is bit-identical by construction: `gate-stage-keepup`
reads one text hash across its default / forced-decline / kill-switch arms, and the prefill-logit point reads
**KLD 0.000000 / 100.000 %**.

**Evidence on tree `a72fbbff9`** (`scripts/gate-evidence.sh`): `gate-stage-keepup` PASS (sections A-E, the layer-split
slot events intact at depth 3), `gate-host-pool` PASS (61/61), `gate-prefill-logits` PASS.  `scripts/validate-set.sh`
OK (strict apply, tree equality, the 76-rung syntax ratchet unmoved, both optional artifacts still apply strictly and
their re-derived trees are recorded).

**Also recorded from the same investigation** (no code change): a mixed x16 + x4 pair selects its transport on the
MINIMUM link (14.4 GB/s, the x4 card) and staging wins there by **+14.4 %** at 39.8 % coverage, which is the right
model because every staged chunk must land before its split's consumer.  The r381 fill-rate FLOOR, by contrast, latches
its verdict per PROCESS and in the mixed run probed device 0 only -- a pair whose slow card is below the floor would
still carve; that is a follow-up, not this change.  And the pipeline's depth counts SPLITS (a host MoE layer is three
of them, so depth 3 lands flush on a layer boundary and the "compute layer L while L+1/L+2 stream in" intent needs
`splits_per_layer + 1` or a layer-granular fill, with `GGML_SCHED_PIPE_MAX_BUFS` = 4 and the env clamped to 0..3):
reported for the maintainer's follow-up, deliberately not folded into a threshold fix calibrated for the shipped
structure.

`benchmarks/2026-12-12-stage-select-per-form.md` carries the curves and the memory hygiene (`pswpout +0` per arm);
`INVARIANTS.md` r497; `ENVIRONMENT.md` §2/§31 and `DIAGNOSTIC.md` §31 for the new variable; `patches/README.md`
block `0012` (261212.010).

## 261212.009 (r496) -- PR #488 assessed and HELD with a split: the FP8 dense GEMM accepted in principle into block 0006 default-off behind a cost-record gate, the all-reduce wire re-aimed at `fp8ce`

**No delivery change, no release, nothing in `patches/`.**  Contributor PR
[#488](https://github.com/stew675/llama-cpp-rdna-boosts/pull/488) (`@zhq445078388`, `wip/rdna4-fp8-dense-and-ar-r493/`)
proposes two opt-in patches cut at r493: **A**, a native RDNA4 FP8 E4M3 WMMA dense GEMM and fused dense
`gate+up+SwiGLU` for Q4_K/Q6_K/Q8_0 weights (`mmb.cu`, `mmb.cuh`, one fusion hunk in `ggml-cuda-try-fuse.cu`), and
**B**, a configurable chunk size and block count plus a wave32 FP8 wire on the internal chunked all-reduce kernel
(`allreduce-hip.cu`).  It was assessed against the r495 tree and the applicability re-checked at the r496 tree
`1de856c4e`: both patches apply with an 18-line offset in `mmb.cu` and **no fuzz**, and r496 moved **none** of the
four files they touch.  Two review comments are on the PR (a `CHANGES_REQUESTED` review, then the split plan); this
entry is the record so the next round starts from the numbers.

**What is right with it.**  The GEMM is real work and the decode, needle and arithmetic claims are honest (decode
flat, tg128 33.82 -> 33.85).  It stacks with what we ship: `GGML_CUDA_ALLREDUCE=q8ce` plus `GGML_CUDA_MMB_FP8=1`
reads **2599 t/s** on a 2-device 27B Q4_K_M prefill with `-b 2048 -ub 2048`, against 2450 for the wire alone and
2379 for the default.  The default arm is byte-identical to the release build (prose prompt, `d765fa744575` on
both).  Both patches also **compile** for gfx1100 and gfx1151 (both changed TUs, compile-only), so the
non-RDNA4 builds are not broken.

`llama-bench pp2048 -fa 1 -b 2048 -ub 2048 -r 3`, Qwen3.8-27B, r495 + the arm (`89d300562`):

| arm | default | patch A | delta | the PR's table |
|---|---|---|---|---|
| 1 GPU Q4_K_M | 1422.7 | 1532.3 | **+7.7 %** | +37.4 % |
| 1 GPU Q6_K | 1390.1 | 1732.8 | **+24.7 %** | +21.1 % |
| 1 GPU Q8_0 | 1478.1 | 2022.4 | **+36.8 %** | +39.5 % |
| 2 GPU `0,2` Q4_K_M | 2379 | 2488 | +4.6 % | (part of +93.3 %) |
| 3 GPU `0,1,2` Q4_K_M | 2367 | 2488 | +5.1 % | |

**Why A cannot be default-on: it fails the purity limit, in both weight classes we measured, by a margin.**
`gate-prefill-logits.sh --ab "GGML_CUDA_MMB_FP8=1"` at ctx 512 / 10 chunks, 1 device: Q8_0 **mean KLD 0.007256 /
same-top-p 94.47 %** and Q4_K_M **0.005306 / 95.77 %**, against 0.005 / 98.0 %.  The contributor's own numbers agree
(0.0076 / 95.3 % for Q8_0).  That is the cost of an E4M3 weight and activation path, not a defect, and it is also
the proof that the arm ran: neither patch adds a census, so KLD movement is the only non-vacuity evidence that exists
(finding: the census must go under the existing `GGML_CUDA_MMB_LOG=1`).  The **Q4_K_M speed row does not reproduce**
(+7.7 % against +37.4 %) while the arm demonstrably engaged, and the contributor's Q4_K_M **baseline** (1641.9) sits
15 % above our vanilla (1422.7) while their Q8_0/Q6_K baselines agree with ours, so that one row needs the full
environment disclosed before it is believed.

**Why B is not a Linux lever at all, and is weaker than the wire we ship.**  The switch sits on the internal
chunked kernel.  The Linux/HIP default sends large tensors to the **copy-engine arm** (`all-reduce: no host-resident
experts -- large tensors use the copy-engine arm`), so the internal kernel serves only decode-sized tensors and a
1 MiB threshold never fires: 2- and 3-device perplexity is **identical to 4 decimal places** with and without
`GGML_CUDA_AR_FP8_THRESHOLD`.  Forced onto the chain B was written for (`GGML_CUDA_ALLREDUCE=internal`, which is the
**Windows** default), the claim does reproduce, and the win is the wire, not the buffer:

| 2 devices `0,2`, Q4_K_M, pp2048 | t/s |
|---|---|
| default (copy engine, bf16 wire) | 2379 |
| `GGML_CUDA_ALLREDUCE=internal` (bf16, 1 MiB, 8 blocks) | 1301 |
| internal + `GGML_CUDA_AR_FP8_THRESHOLD=1048576` | 2354 (+81 %) |
| internal + `AR_BUF_MIB=16` + `AR_BLOCKS=16` (bf16 wire) | 1277 (-1.8 %) |
| internal + `AR_BUF_MIB=16` + `AR_BLOCKS=16` + FP8 wire | 2444 (+88 %) |

At the same gate point (Q8_0, 2 devices, ctx 512, ch10) the wire we already ship is **better on both counts**:
`GGML_CUDA_ALLREDUCE=q8ce` reads **mean KLD 0.000586 / same-top-p 98.196 %** at 1.0625 B/elem and passes, while B's
E4M3 wire (no rotation, one scale per 512 values) reads **0.001403 / 97.647 %** at 1.008 B/elem and fails the 98 %
floor.  The default chain is the reference itself: default vs `GGML_CUDA_ALLREDUCE=ce` reads **0.000000 / 100.000 %**.
So B duplicates an existing lever on the wrong chain and loses the accuracy argument by 2.4x for 5 % of bytes.

**Amendment (261212.023, r504): that `q8ce` row is stale in one half.**  Re-measured on r503/r504 at the same nominal
point, `q8ce` (two-phase wire) reads **mean KLD 0.000583 / same-top-p 98.196 %** against a `ce` base -- the KLD
reproduces, the "and passes" does not: **98.196 % is BELOW the 98.0 % floor** this entry's own limit sets, so `q8ce`
is an opt-in approximation that fails the same-top-p floor and can never be a default (the lossless bf16 chain is the
reference).  The 0.000586 / 98.196 % pair is what a `q8ce`-against-`AR_CE_SINGLE=0` base reads, i.e. a different
point, not this one.  Do not quote 0.000586 as this wire's cost against `ce`.

**The decision (the maintainer's ruling, 2026-12-12: split the PR).**  Two PRs.  **A** comes into `patches/` as part
of block `0006` **default-off**, with the gate that enables it: a **cost-record** gate (default arm bit-identical, the
enabled arm's KLD recorded) rather than a purity gate, because the arm cannot clear 0.005.  The contributor owns the
work so only light adapting is left on re-submission: the census under `GGML_CUDA_MMB_LOG`, the kill-switch order
(`GGML_CUDA_MMB=0` must stop the FP8 path, which it does **not** today because the FP8 test precedes `mmb_enabled()`
in `ggml_cuda_mmb_supported_mm()`), `scripts/gate-mmb-fp8.sh` (default text identity, the recorded cost point, all
three weight types, fused-versus-chain equivalence, sub-128-token inertness, 2 and 3 devices, other-architecture
inertness plus a multi-architecture compile), the `ENVIRONMENT.md`/`DIAGNOSTIC.md` entries (`MMB_FP8_GLU` defaults to
**1**, not 0), the `patches/README.md` note, the campaign record moving to `archive/work/`, the context device in
the predicate instead of `ggml_cuda_get_device()` (the empty kernel branch writes nothing on a foreign device), and a
lifetime rule for `g_mmb_fp8_wscale` (keyed on a raw data pointer today, freed only in the context destructor).  **B**
returns as its own PR as `GGML_CUDA_ALLREDUCE=fp8ce` on the copy-engine chain **with the Hadamard rotation** and a
head-to-head against `q8ce`, or is dropped to a Windows-only buffer-tuning note.

**Next action.**  Await the re-submission.  On PR A: apply the arm to the current tip, run `scripts/validate-set.sh`,
the whole-set build and the release ladder with the switch **off**, and grade the contributor's fault the way the
table above does.  Full command record: the two comments on PR #488.

## 261212.008 (r496) -- the release actions: tag, delivery push, CI green, fork re-cut -- issue #485 answered and closed

`v19-8e821c729-r496` tagged on `4d08a8ae` (the promotion commit) and pushed with the tag.  CI is **success on all
three runs**: `Validate delivery set` on `main` (2 m 9 s) and on the tag (2 m 1 s), and `Release patch set` on the tag
(16 s).

`scripts/fork-refresh.sh --yes --push` re-cut the personal fork's `rdna-boosts` branch at `.base` from `patches/` and
pushed it (`b5a1e088d...276a757c6`, force-with-lease): the applied tree `1de856c4e` **equals `release.json.tree`**, the
applied tip is `276a757c6`, and `gh api repos/stew675/llama.cpp/branches/rdna-boosts --jq .commit.sha` reads
`276a757c698853758a4df1470cd03c5478ffc062`, `.tip` exactly.

**The container images are the worker's, as for r493/r495.**  `radiance` is still working through the backlog, so this
release does not wait on it: `scripts/build-containers.sh --verify-only` is owed when the queue reaches
`rocm-10.2-v19-8e821c729-r496`, and the module's arch list is read inside the image rather than off the tag list
(r463/r467).

**Issue #485 is answered and closed** on @sigmaSd's report, without quoting the maintainer's ruling: the reply gives
the per-context breakdown, the two bounded values and their kill switches, the measured 180 -> 132 MiB (and 75.2 ->
27.2 on an APU), what was deliberately NOT taken (the small-GEMM kernel and the reason it was refuted via the MMB arm,
the mmproj padding script as a model-side change, `HSA_SCRATCH_SINGLE_LIMIT` as a ROCr variable with a hang next to
it), and that `GGML_CUDA_Q6K_MMQ` stays an opt-in because its numerics drift can never be the default (quality over
speed; the switch is theirs to set).

**One decision recorded rather than taken.**  The Q6_K-on-RDNA3 band was the reporter's item 1b and is the one lever
that would remove rocBLAS from a text arm as well, but flipping its default is a purity decision, not a memory fix: the
maintainer's ruling (2026-12-12) is that the drift keeps it opt-in for good.  Nothing in this release changes its
default or its documentation beyond the existing entry.

## 261212.007 (r496) -- issue #485: the cuBLAS handle's 97 MiB per context is bounded to 49 (`GGML_CUDA_CUBLAS_WS_MIB`, `GGML_CUDA_ROCBLAS_DEVMEM_MIB`), which is 48 MiB back on a vision + text run

**The report** (@sigmaSd, RX 7600 XT 16 GiB, gfx1102, Qwen4-35B-A3B IQ3_XXS + a Q8_0 mmproj, `-ub 256`): 15 806 MiB
resident after load, peak 16 328 of 16 368 MiB -- 40 MiB of headroom on a request with a 2k-token image and a 9.3k-token
prompt.  He attributed ~300 MiB to rocBLAS (a handle created twice, "32 MiB of workspace each, plus rocBLAS's kernel
library"), the mmproj's f16 FFN (4304 wide, so it cannot be Q8_0 and goes to rocBLAS), and `HSA_SCRATCH_SINGLE_LIMIT`,
and offered his own fork's patches.  Reproduced here with his instrument: `wip/vram-headroom-audit/hipalloc-trace.so`
under the same shape on gfx1201.

**What the trace says** (one card, BF16 mmproj + Qwen4-35B-A3B IQ3_XXS, `-c 4096 -b 512 -ub 256`, image + prompt).  Two
contexts reach cuBLAS -- the mtmd clip context (the vision tower's f16/bf16 GEMMs at `T` = the whole image, 4256
tokens, `M` = 4304: exactly the FFN he padded) and the text context -- and each one's FIRST GEMM allocates, for the
life of that context: **32 MiB inside librocblas** (rocBLAS's own device memory), **25 + 8 MiB inside libhipblaslt**,
**32 MiB for llama.cpp's own `cublasSetWorkspace` buffer**.  97 MiB per context, **180 MiB measured for the pair**
(110 + 70), inside a 522 MiB request transient on a card with 40 MiB to spare.  A text-only arm of the same model
reaches cuBLAS **zero** times, so the vision path is what pulls the libraries in for this workload.

**The change.**  The two members the delivery owns are bounded, both default-on with a `=0` kill switch:
`GGML_CUDA_CUBLAS_WS_MIB` (llama.cpp's workspace, 32 -> **8**) and `GGML_CUDA_ROCBLAS_DEVMEM_MIB` (exported as
`ROCBLAS_DEVICE_MEMORY_SIZE` from the backend's init, rocBLAS's own 32 -> **8**; a user's own export always wins).
Both were measured value-neutral before the default moved.  Nothing else in the 97 MiB is ours (hipBLASLt's 33 is not
controllable).

**Measured** (the gate's arms, `scripts/gate-cublas-residency.sh`): per-context first-GEMM drops **110 + 70 = 180 MiB
-> 86 + 46 = 132 MiB** on gfx1201, **43.1 + 32.1 = 75.2 -> 19.1 + 8.1 = 27.2 MiB** on gfx1151 -- **48 MiB either way**,
which is the saving the issue's arithmetic needed.  One greedy text in all three arms on both boxes (`ba15f3f0692a` /
`f0c0aad09d78`), the cublas-heavy vision encode flat (396 vs 398 ms; 162 vs 161 ms on the APU), and the prefill-logit
point that reaches the RDNA4 dense `Q4_K`/`Q6_K` hipBLASLt route (`--ub 2048`, UD-Q4_K_XL) reads **KLD 0.000000 /
100.000 %** between 32/32 and 8/8 -- the smaller workspace did not change a kernel on this ROCm line, which is the
purity question a workspace size really poses.  The kill-switch arm (`=0`, `=0`) reports `0.0` / `0` and takes exactly
the pre-r496 bytes, so both directions are recoverable.

**The APU arm is the one that had to be checked**, because an APU does not run the slab/cache sequence on GTT: gfx1151
reads `slab=0 mapped=0.0 outside_max=0.0` in **both** arms and its context-exit `free` moves by exactly the 48 MiB
(64 315.9 -> 64 363.9 MiB).  The change allocates two plain `hipMalloc`s in the cublas path and exports one variable
at init; it touches no slab, pool or GTT accounting.

**Refuted on the way** (and worth the record): routing the vision tower's bf16 GEMMs to MMB
(`GGML_CUDA_MMB_BF16_DENSE=1`) does remove the libraries -- and raises the peak by **869 MiB** (13 994 -> 14 863 MiB)
through the bf16-only output marks and the activation cache.  A residency fix must be measured on the PEAK, not on the
library's own line.  The reporter's third item (`HSA_SCRATCH_SINGLE_LIMIT`, a ROCr variable he saw a GPU hang next to)
is not ours to default and is not shipped as one.

**Where it landed.**  Block `0001` (the CUDA backend scaffolding layer: `common.cuh`'s `cublas_handle()` and
`ggml_cuda_init()`), no later block's symbol in the hunks.  Gate 66 is the verification; `validate-set.sh`, the
whole-set `all` build, `check-shlib-symbols.sh` on `all` and on `GGML_HIP_NO_VMM=ON GGML_HIP_RCCL=OFF` (a header
declares both functions for every configuration), `check-windows-portability.sh` (`setenv` is POSIX-only: the Windows
branch uses `_putenv_s` behind `#if defined(_WIN32)`), and `check-gen-docs.sh` (no option moves -- these are
environment variables) are the ladder.

## 261212.006 (r495) -- the release actions: tag, delivery push, CI green, fork re-cut -- and the container images left to the worker's backlog

`v19-8e821c729-r495` tagged on `bda45571` (the promotion commit) and pushed to the delivery repo with the tag.  CI is
**success on all three runs**: `Validate delivery set` on `main` (2 m 21 s) and on the tag (1 m 31 s), and `Release
patch set` on the tag (17 s), which publishes `patches.tar.gz` (3 162 049 bytes), `rdna-boosts-all.patch` (9 704 865),
`release.json` and `SHA256SUMS`.

`scripts/fork-refresh.sh --yes --push` re-cut the personal fork's `rdna-boosts` branch at `.base` from `patches/` and
pushed it (`2d4f1a90c...b5a1e088d`, force-with-lease): the applied tree `4ad826410` **equals `release.json.tree`**, the
applied tip is `b5a1e088d`, and `gh api repos/stew675/llama.cpp/branches/rdna-boosts --jq .commit.sha` reads
`b5a1e088dcbecf9625bf1f7e3a10102a18ba316f` -- `.tip` exactly.

**The container images are the worker's and are NOT awaited.**  `radiance` is backlogged working through earlier
releases, so this release does not wait on it: the tag is picked up when the queue reaches it, and
`scripts/build-containers.sh --verify-only` is owed at that point (a push's exit status is not proof, and the
r463/r467 module incident is why the verification reads inside the image rather than trusting the tag list).  PR #484
was answered and closed again in this session.

## 261212.005 (r495) -- PR #484's review fold-in, item 4: the `MOE_HOST_POOL_RAM_PCT=0` WARN could not fire (blocks `0008`/`0012`) -- and the seven `git am` blank-line-at-EOF warnings are gone

**The report.**  `@zhq445078388` verified r493 on Windows (`tree 8a3d3ea70`, 2x R9700, Adrenalin 26.11.2 / ROCm 10.0)
with the four-arm ablation the r493 entry asked for, and found one real defect among the review's own fold-ins: with
`MOE_HOST_POOL_RAM_PCT=0` (and `MOE_HOST_POOL_WIN32_SHM_PCT` left at its default 70) the auto-sized pool went
**uncapped to 365/512 slots (71.3 %)** and tripped a GPU TDR during pre-warm (`unspecified launch failure` in
`cuda_h2d_gbps`, `0xC0000409`) **without printing the WARN the r493 review had added for exactly that arm**.  Their
diagnosis is exact: `pool_clamp_slots_to_ram()` early-returned on `g_pool_ram_pct <= 0` (`moe-expert-cache.cu:3213`),
which is upstream of both WARNs -- the one in `pool_ram_cap_locked()` that says the ceiling switch takes the Windows
non-local reservation cap with it, and the explicit-budget one naming `AvailableForReservation`.  A diagnostic guarded
by the condition it reports on.  Their suggested fix (`#484` comment 7652008558) is to drop `g_pool_ram_pct <= 0` from
that early return, and their case trace is right: `pool_ram_cap_locked()` returns 0 for `RAM_PCT <= 0`, so every
return value is unchanged and only the WARNs become reachable.

**The fix, as shipped.**  `0008`: the early return is now only for there being nothing to size
(`slots <= 0 || host_bytes == 0`), with a comment saying why the ceiling switch must NOT be part of it.  `0012`: the
`pool_ram_cap_locked() <= 0` comment now names both reasons it can be non-positive.  Both WARNs are reachable from
every path: no explicit budget (WARN + the ceiling off, exactly as documented), an explicit `-lme N`/`MOE_HOST_POOL_MIB`
budget with `RAM_PCT=0` (the `AvailableForReservation` WARN, which the early return also hid), and `RAM_PCT > 0`
(unchanged).  The alternative the reporter offered -- keep the Windows `MOE_HOST_POOL_WIN32_SHM_PCT` cap live when
`RAM_PCT=0` -- is not taken: `RAM_PCT=0` means "no ceiling" and its WARN already says the platform cap goes with it,
so the delivered arm is their primary fix, and the log-wording nit they noted (a Windows ceiling tighter than `RAM_PCT`
still printing "scaled by ... by MOE_HOST_POOL_RAM_PCT") is left for the next Windows arm rather than changed blind
from Linux.

**The blank-line warnings, cleaned at the rung that introduced each.**  `git am` had been printing seven
`new blank line at EOF` warnings on every apply of the set (`0000` x3, `0003`, `0004`, `0012`, `0015`) and six of the
lines survived to the tip -- `src/llama-model.cpp` carried **four** trailing blank lines from rung `0012`,
`src/llama-context-mask.cpp` and `src/llama-expert-gtt.cpp` one each.  The re-cut rebuilds the ladder so that every
rung's version of the seven affected files is its previous content with the trailing blank lines removed; where a
blank was serving as the SEAM between two blocks' content the later block's added block starts with it, so **the tip
tree moves only by the six deleted lines** (`git diff` of the r494 and r495 tip trees = exactly those three files,
4 + 1 + 1 lines) and every rung keeps its shape.  Verified per file and per rung (all seven files equal "old rung
content minus trailing blanks" at all 20 rungs) and by applying the regenerated set: **0 blank-line warnings**.

**Release.**  `v19-8e821c729-r495`, base `8e821c729`, tip `b5a1e088d`, tree `4ad82641053fd6501d25865e4a1606364facaf7c`,
optional trees `c9c3ecf01` / `d2743256b`, optional-all `1c80dbd98`; both optional artifacts re-cut onto the new tree
(their own diffs unchanged).  Blocks `0008` and `0012` carry the fix; `Co-authored-by: yikuaier <445078388@qq.com>`
stays on both from r493.

**Gates run.**  `validate-set.sh` **green**: strict apply from a fresh tarball to tree `4ad826410`, both optional
artifacts alone and cumulatively, the Windows portability scan, `check-credit.sh` 0 debt, the rung reconciliation
**0 unexplained / 0 moved / 0 new**, block closure **11** within the ratchet 32, the rung syntax scan at its 76
baseline, system headers and tree hygiene clean.  The whole-set `all` build at the tip.  **Linux neutrality** (the
only instrument that can see this change, since its whole behavioural delta is inside `#if defined(_WIN32)`):
same-seed greedy text on the host-expert pool arm (Qwen3.6-35B-A3B UD-Q4_K_M, `-ncmoe 40 --host-experts pool -c 2048`,
32 tokens, seed 42, temp 0, `HIP_VISIBLE_DEVICES=0`, `ROCBLAS_USE_HIPBLASLT=0`, `MOE_EXPERT_HEATMAP=load`) reads
**`4ac3a523160f` in all four runs** -- ceiling on and `RAM_PCT=0`, on the r494 build and on this one -- and the `-lv 4`
RESOLVED-layout census is the same line in both arms (`18662.0 MiB` derived budget, `256/256` slots, MIRROR), with no
"host pool RAM ceiling" line under `RAM_PCT=0` exactly as before the change.

`gate-host-pool.sh` **PASS 61/61** (Qwen3.6-35B-A3B Q8_0, `-ncmoe 48`, `MOE_EXPERT_CACHE_MIB=8192`, GPU 0 with the
`tsplit` pair on `0,2`): every arm one text `4ac3a523160f` except the documented `pinlate` mixture, whose criterion is
the arm's own KLD point (passed); `tsplit` builds its pool and matches `tsplitnosink`.  Because both optional artifacts
were re-cut onto the new tree, **gate 47** (`gate-optional-build.sh`) is owed and **PASS**: the cumulative tree
`1c80dbd98`, the `all` target, 16/16 shared libraries resolving every symbol — and `0101`'s own gate
(`gate-mixed-kv.sh --build` on that build) **PASS 12/12** (`FLASH_ATTN_EXT` 7750/7750 default, 7734/7734 on both
kill-switch arms, width purity, three texts, both refusals).  `check-shlib-symbols.sh` 16/16 on the default build; the
GPU journal is clean across the whole session's arms.  Evidence rows are on the tree (`scripts/gate-evidence.sh`).

**Not verified here, and whose it is.**  The WARN actually firing is a Windows-HIP line: no gate in this repo builds
it, and the change is platform-neutral code, so the r479 preprocessor-equality instrument does not apply (the token
stream legitimately moved).  The reporter offered to verify whatever ships, so that arm is theirs, recorded as theirs.

**Records.**  `INVARIANTS.md` r495 (three items); `patches/README.md` the `261212.005` amendment; `ENVIRONMENT.md`
§1.2.1 (the `RAM_PCT=0` sentence now holds); `optional/*/README.md` (both r495 re-cuts); `WORKLOG.md` this entry.

## 261212.004 (r494) -- the release actions: tag, delivery push, CI green, fork re-cut -- and the container images left to the worker

`v19-8e821c729-r494` tagged on `0f7db799` (the promotion commit) and pushed to the delivery repo with the tag.  CI is
**success on all three runs**: `Validate delivery set` on `main` (1 m 43 s) and on the tag (1 m 41 s), and `Release
patch set` on the tag (24 s), which publishes `patches.tar.gz`, `rdna-boosts-all.patch`, `release.json` and
`SHA256SUMS`.

`scripts/fork-refresh.sh --yes --push` re-cut the personal fork's `rdna-boosts` branch at `.base` from `patches/` and
pushed it: the applied tree `a271f5457` **equals `release.json.tree`**, the applied tip is `2d4f1a90c`, and
`gh api repos/stew675/llama.cpp/branches/rdna-boosts --jq .commit.sha` reads `2d4f1a90cc476ebaf3ffeed0add52625cb46f931`
-- `.tip` exactly.  The same tree was produced independently on three machines (this box, `fingon`, `halo`), which is
the deterministic-apply contract holding.

**The images are the worker's job and are in flight, not published.**  `radiance` picked the tag up and is building
`rocm-10.2-v19-8e821c729-r494` (the ROCm 10.2 line is the only published one); the build takes about an hour, so
`scripts/build-containers.sh --verify-only` is owed once the worker reports -- a push's exit status is not proof, and
the r463/r467 module incident is why the verification reads inside the image rather than trusting the tag list.  r493's
images landed at 10:52 UTC (its own `OWED` note is therefore cleared).

## 261212.003 (r494) -- contributor PR #486 promoted: the routed-expert f16 GEMM becomes the default (+12 % prefill, decode flat), with its occupancy work and a fused gate+up+SwiGLU

**The PR.**  Four modular RDNA4 prefill patches (contributor `@zhq445078388`, submitted against r492 as plain
diffs): an F32 `mmb_f32split` tile selection for a small grid (the 256-expert router GEMM launched 8 workgroups on
64 CUs at T=512), an RDNA4 dense-Q8_0 small-M rule that drops the MMQ J tile to 64 when the 128x128 grid has fewer
than `2*nsm` workgroups, the f16 routed-expert GEMM's occupancy work (single-buffered `ytile`, 33.9 -> 16.9 KiB LDS;
a `has_t1` skip that keeps J=32) plus a fused `{MUL_MAT_ID(gate), MUL_MAT_ID(up), GLU(SwiGLU)}` kernel, and `float4`
fast paths for `dsv4_hc_pre_f32` and the unary op kernels.  **All four are bit-identical** in both configurations —
one greedy text at `MOE_KQ_F16` unset (`dfb2ddc7488d`) and at `=1` (`77a9714f8e55`, `GLU=1` == `GLU=0`), and
prefill-logits KLD `-0.000000 / 100.000 %`; the tile/J rules reorder nothing (the `f32split` K accumulation and
MMQ's K reduction are untouched by a tile width), which is why they are neutral by construction and not by luck.

**The decision that made it a release.**  `GGML_CUDA_MOE_KQ_F16` flips to **on** (`=0` is the kill switch).  It was
opt-in only because nothing measured it, never because it was worse: the f16 kernel reads each Q4_K / Q5_K / Q6_K
value as f16 and accumulates in f32 with no integer per-sub-block scaling, so its product is *closer to f32* than
MMQ's int8 one.  Measured here (Qwen4-35B-A3B UD-Q4_K_XL, wikitext, 40x512): **PPL 6.4835 against 6.5028**, i.e.
lower, and the delta sits inside that point's +-0.17 standard error, so what is established is "not worse" plus a
construction argument in the better direction.  The maintainer's decision (2026-12-12) is to ship it on; the gate
that now owns it is `gate-prefill-logits.sh --ab "GGML_CUDA_MOE_KQ_F16=0"`.

**Numbers** (gfx1201, 2 devices `-sm layer -fa 1`, no `-ub`/`-lzm` tuning; `benchmarks/r494-moe-kq-f16-and-prefill-tiles.md`):
pp512 3268.8 -> 3598.4 (**+10.1 %**), pp2048 3328.1 -> 3732.3 (**+12.1 %**), tg128 77.69 -> 77.83 (flat).
`llama-batched-bench -npl 1,4,8`: pp2048 +10.0 / +11.2 / +10.8 %, tg flat at every batch.  Of the total, the four
submitted hunks are worth **+3.6 %** pp2048 on their own (measured with the kill switch on) and the f16 default the
rest; the triple fusion alone is +0.7 %, so the bulk is the LDS/`has_t1` occupancy work — the PR's own headline
(+20.7 %) is one row moving `-ub 512 -> 768`, `-lzm off` and `MOE_KQ_F16=1` at once and does not transfer.

**Cross-arch arms** (the `nsm` rule is a WGP count, so the thresholds land differently): r493 -> r494 text is
byte-identical on **gfx1151** (`49e4925220a7`, 20 WGPs: pp512 +1.5 %, pp2048 +2.6 %, tg flat) and on **gfx1100**
(`8e439c4467d8`, 48 WGPs: pp512 +8.6 %, pp2048 -0.4 % i.e. noise, tg flat); the census there reads
`f16=0 f16_declined=156 f16_glu=0`, so the f16 kernel and the fusion — both `GGML_CUDA_CC_IS_RDNA4`-only — are
correctly INERT on RDNA3/RDNA3_5 and the default flip cannot reach those boxes.

**Where it landed, and why there.**  By the repo's last-toucher rule, not by feature block: `0006` (the
`mmq-moe-kq-f16` kernel, its census increment and the default flip), `0012` (`mmq.cu`'s J rule and fuse site,
`unary.cu`, `dsv4-hc.cu`), `0016` (`mmb.cu`'s tile rule, the census print).  Folding into `0006`/`0007`/`0010` was
tried first and **does not apply**: the fused-GLU call site sits on the r491 `moe_cache_fusion_serve` shape, which
does not exist at rung `0006`, so the fold would drag later-block infrastructure down the ladder — the exact
closure violation `scripts/check-block-closure.py` exists for.

**Three corrections made in flight** (review findings, fixed rather than filed): the value-neutral fusion had **no
oracle**, so the census gains `f16_glu` (slot 7; `MOE_KQ_CENSUS` line); `moe_cache_fusion_serve` is handed the
**gate node** rather than the GLU node, so the expert-cache layer is still derived from a `MUL_MAT_ID` name; and the
plain-diff files were re-cut to `git format-patch` form so `git am`-based flows take them.

**Gate ladder, all on tree `a271f5457`** (`gate-evidence.sh` rows): `validate-set.sh` **PASS** (20 default blocks
applied at `8e821c729`, 2 optional artifacts re-cut, tree derived = tree built); the whole-set `all` build; gate 47
`gate-optional-build.sh` **PASS**; `check-rung-file-sets.py` **PASS** (0 unexplained losses, 1 new env var);
`check-credit.sh`; `check-shlib-symbols.sh` **PASS** (16 libraries); `check-gen-docs.sh` **PASS**; `test-backend-ops
-o MUL_MAT_ID` **1515/1515** and `140/140` with `f16=36 f16_declined=30` (the f16 path is REACHED, so the op oracle
really grades it), unary f32 ops green; `gate-prefill-logits.sh` **PASS** — 0.000000/100.000 % for the four hunks,
and for the flip `--ab "GGML_CUDA_MOE_KQ_F16=0" --family-switch --allow-control-pass` reads **0.024373 / 94.941 %**
against a same-kernel ubatch control of **0.028083 / 93.882 %** (§46: the excess is the point's, not the switch's —
this wikitext point is at base PPL 8.04, an unconfident one).  Decode side: `--spec-type none` == `draft-mtp`
(`3eecb420ca5e`, acceptance 0.75862, i.e. the speculator really ran), and `llama-batched-bench -npl 1,4,8` flat.
**The prefill base was re-recorded at r494** (the canonical 35B point), because a value-changing default makes the
r493 base the wrong reference; the old -> new divergence is the 0.024373 above.

**Owed, and it is not hidden here.**  The r493-vs-r494 four-axis (`R`/`P`/`C`/`K` with `draft-mtp`) was run and its
texts DIFFER at every axis — which is what a value-changing default does, and it means a *cross-build* four-axis
comparison is **not decidable** after this change (acceptance is measured on a diverged stream); the arm that is
decidable, the within-build purity plus the flat decode rate, passed.  The container images are the worker's
(CONTAINERS.md), and `-sm tensor` was not part of these arms (all of them are the CLI's own `layer` split).

## 261212.002 (r493) -- the release actions: tag, delivery push, fork re-cut, CI green -- and the container images still owed, because the worker is on the previous release

`v19-8e821c729-r493` tagged on `82150883` (the promotion commit) and pushed to the delivery repo with the tag; CI on both
runs **success** (`Validate delivery set` on `main` and on the tag, `Release patch set` publishing `patches.tar.gz`,
`rdna-boosts-all.patch`, `release.json` and `SHA256SUMS`).  `scripts/fork-refresh.sh --yes --push` re-cut the personal
fork's `rdna-boosts` branch at `.base` from `patches/` and pushed it -- applied tree `8a3d3ea70` **equals
`release.json.tree`**, and `gh api repos/stew675/llama.cpp/branches/rdna-boosts` reads **`be4796182`**, i.e.
`release.json.tip` exactly.  That is the whole fork contract: tree equality plus the recorded tip.

**The images are OWED, not published.**  The off-host worker (`radiance`) is still building the previous release, so this
release's tags do not exist yet and `scripts/build-containers.sh --verify-only` was not waited on (the maintainer's
call, 2026-12-12).  The watcher polls by tag creation date, so r493 is queued behind it; **the obligation stands and is
recorded here**: after the worker reports, `--verify-only` must read every expected tag resolving **and** grade the
published `/app/libggml-multi-ar.so` against the image's own arch label (r463/r467 each shipped a one-architecture
module under tags that resolved).  A push's exit status is not proof, and this entry does not claim the images.

## 261212.001 (r493) -- contributor PR #484 PROMOTED into blocks `0001`, `0007`, `0008`: the Windows WDDM single-GPU MoE expert cache (slab default, the `~0ULL` aperture sum, and the pinned pool's `AvailableForReservation` cap)

**The submission.**  `@zhq445078388`'s `wip/win32-wddm-moe-cache-defaults-r491/` (the fifth of their WDDM series after
#465/#466/#473/#475): with a host-offloaded MoE (`-ncmoe 48`) a Windows run died **twice in sequence** out of the box.
`GGML_CUDA_SLAB=1` access-violated inside `amdhip64_7.dll` (`hipMemSetAccess() + 0x3F`, `0xC0000005`, 11.8 s in), and
with the slab off the auto-sized pinned host pool (`85 % of MemAvailable`, ~39.4 GiB) crossed the adapter's WDDM
NON_LOCAL `AvailableForReservation` (~24.0 GiB), where `hipHostMalloc(portable + mapped)` does **not** fail cleanly for
the `g_pinned_off` latch -- it stalls ~19 s and trips a GPU TDR (`hipErrorLaunchFailure`, `current device: -1`).  Three
changes, all inside `#if defined(_WIN32) && defined(GGML_USE_HIP)`: default `GGML_CUDA_SLAB` to 0 on Windows HIP,
guard the `CommitLimit == ~0ULL` sentinel of the WDDM 3.x system-memory aperture segment (the sum it produced was
`~100 %` of physical RAM minus one byte: 8190 + 56710 MiB on a 64 GiB box) and replace it with a
`D3DKMTQueryVideoMemoryInfo(NON_LOCAL)` budget/reservation query, and clamp the derived pool budget to a new
`MOE_HOST_POOL_WIN32_SHM_PCT` (default 70).

**What was verified here, and what is theirs.**  The patch applies cleanly to **r492 as well as r491** (`git apply
--check -v -C3`, 0 offset).  The claim "zero Linux or CUDA tokens" is **true and proved, not asserted**: `clang -E` on
all three TUs before/after, in **both** passes (host and `+ -Xclang -fcuda-is-device`), is byte-equal apart from
`__LINE__` (1756 -> 1758 in one `ggml_abort`) -- the r479 instrument, which is the only one that can see this class.
The slab's new default is **narrow**: `g_slab_armed` is set only from `ggml_backend_cuda_device_moe_cache_preflight`,
so the slab is armed only for a host-resident-expert model, i.e. exactly the configuration that crashes, and no other
Windows run loses it.  The `70` default is a **measured margin, not an optimum**: the reporter's own knife-edge sweep
(a 64 GiB box, `AvailableForReservation` 24002 MiB) passed at 22.15 GiB of shared use and TDR'd at 22.26 GiB, i.e. the
cliff is `AvailableForReservation - ~1.85 GiB` of ROCm pinned caches; at their measured ~1.95 GiB of overhead beyond
the pool, 70 % (peak ~18.1 GiB) leaves ~4.1 GiB below the cliff where 85 % would leave ~0.4 GiB.  **An 80 % arm is
owed** if anyone wants to price the coverage the margin costs; it is their hardware to run it on.

**The review changed six things** (`archive/work/win32-wddm-moe-cache-defaults-r493/RESOLUTION.md` has the list):
`ggml_hip_win_shared_mem_info()` was **replaced** rather than kept as a wrapper (its contract changed and it has one
caller); the `~0ULL` sentinels are guarded on the **new** figures too (a driver sentinel there feeds an int64 MiB
multiply -- the same bug class one layer down); the exit census is re-worded (it printed "ALL processes ... commit
limit" over a per-process group **budget**); `MOE_HOST_POOL_RAM_PCT=0` no longer **silently** takes the crash guard
with it (it returns before the clamp; one WARN now says so); an explicit `-lme N` budget -- honoured in full by r278's
rule -- gets one WARN naming `AvailableForReservation` when it is above it, because on WDDM the failure mode is a TDR
and not the clean refusal that rule was written for; and an exhausted reservation now says so instead of collapsing the
pool to the 1-byte cap in silence.

**Placement (the promotion re-cut).**  `0001` carries the slab default (where the env switch is introduced); the
`wddm-mem.cu` hunks landed at `0007`, the rung whose context last holds that region (the MANIFESTS recipe's "retried
at each later rung and the landing rung is reported"); `0008` carries the pool cap, the declaration and the census,
whose content the pool budget belongs to.  A first attempt put the function's **body** at `0001` and its head at
`0007` -- the tip tree was right and `validate-set.sh` stayed green, and the rung was a mixed function that would not
compile (`moe-expert-cache.cu` is EXCLUDED from the rung syntax scan, so nothing would have said so).  The rebuild
places hunks in **groups** and the chain was re-cut; `git write-tree` on the release tip plus the same diff matches
the chain tip tree byte for byte.

**Release.**  `v19-8e821c729-r493`, base `8e821c729`, tip `be4796182`, tree `8a3d3ea70`, optional trees `43d262885` /
`bd5089f49`, optional-all `51c87a9a9`.  `Co-authored-by: yikuaier <445078388@qq.com>` on the `0001`, `0007` and
`0008` commits.

**Gates run.**  `validate-set.sh` **green** (strict apply from a fresh tarball to tree `8a3d3ea70`; both optional
artifacts alone and cumulatively on the new tree; the Windows portability scan; `check-credit.sh` 0 debt; the rung
reconciliation **0 unexplained, 1 new** -- the new env var; block closure 11 within the ratchet 32; the rung syntax
scan at its 76 baseline; system headers and tree hygiene clean).  The whole-set `all` build at that tree.
`check-gen-docs.sh` ok and `check-shlib-symbols.sh` 16/16.  **Coherence**: three same-seed greedy arms read the r492
build's text exactly -- 4B 1 GPU `b065f37593b3`, 27B Q8_0 3-device `-sm tensor` `da2e2d192e21`, 35B-A3B UD-Q4_K_M
host-expert pool (`-ncmoe 24`, `MOE_EXPERT_HEATMAP=load`, `ROCBLAS_USE_HIPBLASLT=0`) `4ac3a523160f`, one hash each on
both builds.  **Prefill logits**: the base was recorded from the r492 build at the canonical 35B-A3B UD-Q4_K_M point and
the candidate reads **mean KLD -0.000000 / same-top-p 99.990 %**, identical to the base's own self-compare.  GPU
journal clean over every arm's window.

`scripts/gate-optional-build.sh` (**gate 47**) **PASS**: both optional artifacts were re-cut, so the cumulative tree
owed its BUILD -- tree `51c87a9a9`, `all` target, 16/16 shared libraries resolving every symbol.

`gate-host-pool.sh` **61/61 at GPU0 and 61/61 at GPU 0,2** (2 devices, `-sm tensor`, `MOE_EXPERT_CACHE_MIB=8192`,
Qwen3.6-35B-A3B Q8_0, `-ncmoe 48`): every arm one text `4ac3a523160f` except the documented `pinlate` mixture, and the
`tsplit` pair builds a 30 982.5 MiB pinned pool with `SINK=1 == SINK=0` on the same split.  A first run of the gate with
a **substitute** model (35B-A3B UD-Q4_K_M, `-ncmoe 24`, no arena MIB) read 51/60 with nine arm-vacuity FAILs -- no
demote on that shape's decode band, no latch bounce, no placement-queue census -- and one cold-cache run of the
canonical shape read 60/61 (the `pinlate` census, the documented mixed-fault arm) before passing 61/61 fresh; both are
the model's vacuity and the cold page cache, not this tree, and the preprocessor proof is what says the tree cannot
have moved either.

`scripts/gate-mixed-kv.sh` (**optional artifact `0101`'s own gate**, on the re-cut optional build with the artifact's
second FA quant set) **PASS 12/12**: `FLASH_ATTN_EXT` 7750/7750 default and 7734/7734 on both kill-switch arms, width
purity bit-identical for q8_0/q8_0 and both mixed pairs, three greedy texts, both refusals, journal clean.

**`TODO` closed.**  "No handle -- the Windows pinned-host ceiling has no cap, only a measurement (r223)" is removed: the
cap exists now, derived from the driver's own figure rather than from the model that entry refuted.

**Records.**  `INVARIANTS.md` r493 (four items); `patches/README.md` the `261212.001` amendment; `ENVIRONMENT.md`
§1.2.1 (`MOE_HOST_POOL_WIN32_SHM_PCT`, with the margin arithmetic) and `DIAGNOSTIC.md` §1.3 (the slab's Windows
default); `CONTRIBUTORS.md` (`co-author`); `archive/work/win32-wddm-moe-cache-defaults-r493/` (SUBMISSION +
RESOLUTION + the as-submitted patch); `WORKLOG.md` 261211.* rolled over to
`archive/worklog/WORKLOG-20261211.md`.

## Archive index — days before today

| day | entries | ids | file |
|---:|---:|---|---|
| 2026-12-11 | 22 | `261211.001-261211.022` | [`WORKLOG-20261211.md`](archive/worklog/WORKLOG-20261211.md) |
| 2026-12-10 | 25 | `261210.001-261210.025` | [`WORKLOG-20261210.md`](archive/worklog/WORKLOG-20261210.md) |
| 2026-12-09 | 10 | `261209.001-261209.010` | [`WORKLOG-20261209.md`](archive/worklog/WORKLOG-20261209.md) |
| 2026-12-08 | 17 | `261208.001-261208.017` | [`WORKLOG-20261208.md`](archive/worklog/WORKLOG-20261208.md) |
| 2026-12-07 | 29 | `261207.001-261207.029` | [`WORKLOG-20261207.md`](archive/worklog/WORKLOG-20261207.md) |
| 2026-12-06 | 22 | `261206.001-261206.022` | [`WORKLOG-20261206.md`](archive/worklog/WORKLOG-20261206.md) |
| 2026-12-05 | 9 | `261205.001-261205.009` | [`WORKLOG-20261205.md`](archive/worklog/WORKLOG-20261205.md) |
| 2026-12-04 | 17 | `261204.001-261204.017` | [`WORKLOG-20261204.md`](archive/worklog/WORKLOG-20261204.md) |
| 2026-12-03 | 16 | `261203.001-261203.016` | [`WORKLOG-20261203.md`](archive/worklog/WORKLOG-20261203.md) |
| 2026-12-02 | 20 | `261202.001-261202.020` | [`WORKLOG-20261202.md`](archive/worklog/WORKLOG-20261202.md) |
| 2026-12-01 | 11 | `261201.001-261201.010` | [`WORKLOG-20261201.md`](archive/worklog/WORKLOG-20261201.md) |
| 2026-11-30 | 27 | `261130.001-261130.040` | [`WORKLOG-20261130.md`](archive/worklog/WORKLOG-20261130.md) |
| 2026-11-29 | 41 | `261129.001-261129.040` | [`WORKLOG-20261129.md`](archive/worklog/WORKLOG-20261129.md) |
| 2026-11-28 | 23 | `261128.001-261128.023` | [`WORKLOG-20261128.md`](archive/worklog/WORKLOG-20261128.md) |
| 2026-11-27 | 27 | `261127.001-261127.027` | [`WORKLOG-20261127.md`](archive/worklog/WORKLOG-20261127.md) |
| 2026-11-26 | 10 | `261126.001-261126.010` | [`WORKLOG-20261126.md`](archive/worklog/WORKLOG-20261126.md) |
| 2026-11-25 | 16 | `261125.001-261125.016` | [`WORKLOG-20261125.md`](archive/worklog/WORKLOG-20261125.md) |
| 2026-11-24 | 17 | `261124.001-261124.017` | [`WORKLOG-20261124.md`](archive/worklog/WORKLOG-20261124.md) |
| 2026-11-23 | 27 | `261123.001-261123.027` | [`WORKLOG-20261123.md`](archive/worklog/WORKLOG-20261123.md) |
| 2026-11-22 | 40 | `261122.001-261122.040` | [`WORKLOG-20261122.md`](archive/worklog/WORKLOG-20261122.md) |
| 2026-11-21 | 22 | `261121.001-261121.022` | [`WORKLOG-20261121.md`](archive/worklog/WORKLOG-20261121.md) |
| 2026-11-20 | 7 | `261120.001-261120.007` | [`WORKLOG-20261120.md`](archive/worklog/WORKLOG-20261120.md) |
| 2026-11-19 | 8 | `261119.001-261119.008` | [`WORKLOG-20261119.md`](archive/worklog/WORKLOG-20261119.md) |
| 2026-11-18 | 12 | `261118.001-261118.012` | [`WORKLOG-20261118.md`](archive/worklog/WORKLOG-20261118.md) |
| 2026-11-17 | 9 | `261117.001-261117.009` | [`WORKLOG-20261117.md`](archive/worklog/WORKLOG-20261117.md) |
| 2026-11-16 | 8 | `261116.001-261116.008` | [`WORKLOG-20261116.md`](archive/worklog/WORKLOG-20261116.md) |
| 2026-11-15 | 9 | `261115.001-261115.010 (9; .003 absent)` | [`WORKLOG-20261115.md`](archive/worklog/WORKLOG-20261115.md) |
| 2026-11-14 | 10 | `261114.001-261114.010` | [`WORKLOG-20261114.md`](archive/worklog/WORKLOG-20261114.md) |
| 2026-11-13 | 16 | `261113.001-261113.016` | [`WORKLOG-20261113.md`](archive/worklog/WORKLOG-20261113.md) |
| 2026-11-12 | 10 | `261112.001-261112.010` | [`WORKLOG-20261112.md`](archive/worklog/WORKLOG-20261112.md) |
| 2026-11-11 | 37 | `261111.001-261111.037` | [`WORKLOG-20261111.md`](archive/worklog/WORKLOG-20261111.md) |
| 2026-11-10 | 14 | `261110.001-261110.014` | [`WORKLOG-20261110.md`](archive/worklog/WORKLOG-20261110.md) |
| 2026-11-09 | 12 | `261109.001-261109.012` | [`WORKLOG-20261109.md`](archive/worklog/WORKLOG-20261109.md) |
| 2026-11-08 | 17 | `261108.001-261108.017` | [`WORKLOG-20261108.md`](archive/worklog/WORKLOG-20261108.md) |
| 2026-11-07 | 14 | `261107.001-261107.014` | [`WORKLOG-20261107.md`](archive/worklog/WORKLOG-20261107.md) |
| 2026-11-06 | 22 | `261106.001-261106.022` | [`WORKLOG-20261106.md`](archive/worklog/WORKLOG-20261106.md) |
| 2026-11-05 | 20 | `261105.001-261105.020` | [`WORKLOG-20261105.md`](archive/worklog/WORKLOG-20261105.md) |
| 2026-11-04 | 8 | `261104.001-261104.008` | [`WORKLOG-20261104.md`](archive/worklog/WORKLOG-20261104.md) |
| 2026-11-03 | 15 | `261103.001-261103.015` | [`WORKLOG-20261103.md`](archive/worklog/WORKLOG-20261103.md) |
| 2026-11-02 | 22 | `261102.001-261102.020` | [`WORKLOG-20261102.md`](archive/worklog/WORKLOG-20261102.md) |
| 2026-11-01 | 20 | `261101.001-261101.021 (20; .006 absent)` | [`WORKLOG-20261101.md`](archive/worklog/WORKLOG-20261101.md) |
| 2026-10-31 | 16 | `261031.001-261031.016` | [`WORKLOG-20261031.md`](archive/worklog/WORKLOG-20261031.md) |
| 2026-10-30 | 9 | `261030.001-261030.009` | [`WORKLOG-20261030.md`](archive/worklog/WORKLOG-20261030.md) |
| 2026-10-29 | 8 | `261029.001-261029.008` | [`WORKLOG-20261029.md`](archive/worklog/WORKLOG-20261029.md) |
| 2026-10-28 | 14 | `261028.001-261028.014` | [`WORKLOG-20261028.md`](archive/worklog/WORKLOG-20261028.md) |
| 2026-10-27 | 11 | `261027.001-261027.011` | [`WORKLOG-20261027.md`](archive/worklog/WORKLOG-20261027.md) |
| 2026-10-26 | 8 | `261026.001-261026.008` | [`WORKLOG-20261026.md`](archive/worklog/WORKLOG-20261026.md) |
| 2026-10-25 | 17 | `261025.001-261025.017` | [`WORKLOG-20261025.md`](archive/worklog/WORKLOG-20261025.md) |
| 2026-10-24 | 12 | `261024.001-261024.012` | [`WORKLOG-20261024.md`](archive/worklog/WORKLOG-20261024.md) |
| 2026-10-23 | 6 | `261023.001-261023.006` | [`WORKLOG-20261023.md`](archive/worklog/WORKLOG-20261023.md) |
| 2026-10-22 | 12 | `261022.001-261022.012` | [`WORKLOG-20261022.md`](archive/worklog/WORKLOG-20261022.md) |
| 2026-10-21 | 16 | `261021.001-261021.016` | [`WORKLOG-20261021.md`](archive/worklog/WORKLOG-20261021.md) |
| 2026-10-20 | 15 | `261020.001-261020.015` | [`WORKLOG-20261020.md`](archive/worklog/WORKLOG-20261020.md) |
| 2026-10-19 | 15 | `261019.001-261019.015` | [`WORKLOG-20261019.md`](archive/worklog/WORKLOG-20261019.md) |
| 2026-10-18 | 10 | `261018.001-261018.010` | [`WORKLOG-20261018.md`](archive/worklog/WORKLOG-20261018.md) |
| 2026-10-17 | 8 | `261017.001-261017.008` | [`WORKLOG-20261017.md`](archive/worklog/WORKLOG-20261017.md) |
| 2026-10-16 | 12 | `261016.001-261016.012` | [`WORKLOG-20261016.md`](archive/worklog/WORKLOG-20261016.md) |
| 2026-10-15 | 6 | `261015.001-261015.006` | [`WORKLOG-20261015.md`](archive/worklog/WORKLOG-20261015.md) |
| 2026-10-14 | 8 | `261014.001-261014.008` | [`WORKLOG-20261014.md`](archive/worklog/WORKLOG-20261014.md) |
| 2026-10-13 | 7 | `261013.001-261013.007` | [`WORKLOG-20261013.md`](archive/worklog/WORKLOG-20261013.md) |
| 2026-10-12 | 7 | `261012.001-261012.007` | [`WORKLOG-20261012.md`](archive/worklog/WORKLOG-20261012.md) |
| 2026-10-11 | 18 | `261011.001-261011.018` | [`WORKLOG-20261011.md`](archive/worklog/WORKLOG-20261011.md) |
| 2026-10-10 | 4 | `261010.001-261010.004` | [`WORKLOG-20261010.md`](archive/worklog/WORKLOG-20261010.md) |
| 2026-10-09 | 3 | `261009.001-261009.003` | [`WORKLOG-20261009.md`](archive/worklog/WORKLOG-20261009.md) |
| 2026-10-08 | 10 | `261008.001-261008.010` | [`WORKLOG-20261008.md`](archive/worklog/WORKLOG-20261008.md) |
| 2026-10-07 | 9 | `261007.001-261007.009` | [`WORKLOG-20261007.md`](archive/worklog/WORKLOG-20261007.md) |
| 2026-10-06 | 7 | `261006.001-261006.007` | [`WORKLOG-20261006.md`](archive/worklog/WORKLOG-20261006.md) |
| 2026-10-05 | 16 | `261005.001-261005.016` | [`WORKLOG-20261005.md`](archive/worklog/WORKLOG-20261005.md) |
| 2026-10-04 | 8 | `261004.001-261004.008` | [`WORKLOG-20261004.md`](archive/worklog/WORKLOG-20261004.md) |
| 2026-10-03 | 2 | `261003.001-261003.002` | [`WORKLOG-20261003.md`](archive/worklog/WORKLOG-20261003.md) |
| 2026-10-02 | 8 | `261002.001-261002.008` | [`WORKLOG-20261002.md`](archive/worklog/WORKLOG-20261002.md) |
| 2026-10-01 | 1 | `261001.001-261001.001` | [`WORKLOG-20261001.md`](archive/worklog/WORKLOG-20261001.md) |
| 2026-09-30 | 3 | `260930.001-260930.003` | [`WORKLOG-20260930.md`](archive/worklog/WORKLOG-20260930.md) |
| 2026-09-29 | 5 | `260929.001-260929.005` | [`WORKLOG-20260929.md`](archive/worklog/WORKLOG-20260929.md) |
| 2026-09-28 | 6 | `260928.001-260928.006` | [`WORKLOG-20260928.md`](archive/worklog/WORKLOG-20260928.md) |
| 2026-09-27 | 6 | `260927.001-260927.006` | [`WORKLOG-20260927.md`](archive/worklog/WORKLOG-20260927.md) |
| 2026-09-26 | 4 | `260926.001-260926.004` | [`WORKLOG-20260926.md`](archive/worklog/WORKLOG-20260926.md) |
| 2026-09-25 | 9 | `260925.001-260925.009` | [`WORKLOG-20260925.md`](archive/worklog/WORKLOG-20260925.md) |
| 2026-09-24 | 1 | `260924.001-260924.001` | [`WORKLOG-20260924.md`](archive/worklog/WORKLOG-20260924.md) |
| 2026-09-22 | 3 | `260922.001-260922.003` | [`WORKLOG-20260922.md`](archive/worklog/WORKLOG-20260922.md) |
| 2026-09-21 | 12 | `260921.001-260921.012` | [`WORKLOG-20260921.md`](archive/worklog/WORKLOG-20260921.md) |
| 2026-09-20 | 2 | `260920.001-260920.002` | [`WORKLOG-20260920.md`](archive/worklog/WORKLOG-20260920.md) |
| 2026-09-19 | 3 | `260919.001-260919.003` | [`WORKLOG-20260919.md`](archive/worklog/WORKLOG-20260919.md) |
| 2026-09-18 | 7 | `260918.001-260918.007` | [`WORKLOG-20260918.md`](archive/worklog/WORKLOG-20260918.md) |
| 2026-09-17 | 2 | `260917.001-260917.002` | [`WORKLOG-20260917.md`](archive/worklog/WORKLOG-20260917.md) |
| 2026-09-16 | 2 | `260916.001-260916.002` | [`WORKLOG-20260916.md`](archive/worklog/WORKLOG-20260916.md) |
| 2026-09-15 | 7 | `260915.001-260915.007` | [`WORKLOG-20260915.md`](archive/worklog/WORKLOG-20260915.md) |
| 2026-09-14 | 2 | `260914.001-260914.002` | [`WORKLOG-20260914.md`](archive/worklog/WORKLOG-20260914.md) |
| 2026-09-13 | 7 | `260913.001-260913.007` | [`WORKLOG-20260913.md`](archive/worklog/WORKLOG-20260913.md) |
| 2026-09-12 | 17 | `260912.001-260912.017` | [`WORKLOG-20260912.md`](archive/worklog/WORKLOG-20260912.md) |
| 2026-09-11 | 11 | `260911.001-260911.011` | [`WORKLOG-20260911.md`](archive/worklog/WORKLOG-20260911.md) |

**Follow-up the same day (261128.002, docs/CI).**  The release note's block range was hardcoded `0000-0015` in
`.github/workflows/release.yml` and had been wrong since r356 (blocks `0016`/`0017` shipped while every release note
said otherwise); it is DERIVED from `n_blocks` now, and this tag's published body was corrected by hand to
`0000-0017`.  Found while reading the r375 release page.

**And one wording nit in r375's own code comment, for the next cut** (not worth a revision on its own):
`ggml-backend.cpp`'s measured-rule note says "a ratio near 1 on RDMA-class links and on the x8 box, against ~9 on
the reporter's PCIe 3.0 x16 box".  "RDMA-class" is the wrong term for a PCIe link and the ~9 is INFERRED from his
gather being 38 % faster, not measured; the honest form is "a ratio near 1 on our PCIe5 links ... against a value
well above 2 (his gather wins by 38 %, so the fill must move several times what it reads)".  `INVARIANTS.md` and
`ENVIRONMENT.md` already say it that way.
