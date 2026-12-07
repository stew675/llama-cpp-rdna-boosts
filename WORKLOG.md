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


## 261206.022 (r444) -- the 261206 re-base's HOP-8 re-cut is DONE: `patches/` and `release.json` describe the union tree and `0301` is retired (a staged cut in the climb; the release tag waits for the end of the re-base)

**The delivery set is regenerated** (`patches/` + `release.json`) so the block set again describes the tree the
campaign is carrying.  This is the ladder's normal staged cut -- the set is re-cut at every structural stop and the
delivery repo is updated as the climb proceeds; the release tag (and the fork refresh and the container publish) are
taken when the whole re-base is complete and tested, not per rung.  The climb continues at HOP-9.
Campaign record: [`wip/upstream-rebase-261206/`](wip/upstream-rebase-261206/) `LEDGER.md` → *The HOP-8 re-cut*; the
per-block landing table is `patches/README.md` → *The r444 re-cut*.

| item | value |
|---|---|
| revision / base / base tree | **`r444`** (the staged cut's number, `release.json`) / `c59af87cb` / `5938a94de3` |
| tip / tree | **`dcbe46b7a`** (the deterministic `apply-all` value, reproduced in a fresh clone) / **`e5fa872a44c51f31a72335d5a87df11602a5a4a1`** = **the carry tree, byte for byte** |
| default set | **19 patches** = 18 official `0000`-`0017` + temporary `0300`; `n_default` 20 -> 19, `n_temporary` 2 -> 1 |
| optional | both **re-cut** on the new tree: `0100` sha `68fb919b2fe6…` tree `9a03eed7a1…`, `0101` sha `d4883da1b247…` tree `0932589633…`, cumulative `1e4ea5aef73c…` |
| `0301` | **retired** (D201, `TODO` #426 closed): its two `src/models/qwen4exp.cpp` adaptations were ported into block `0010` **first** (the dense branch falls through to the MTP head; the `std::max<int64_t>(n_expert_used, 1)` guard), then the block was deleted |

**The re-cut.**  19 block patches replayed on `c59af87cb`, resolved block by block with the carry tree as the
oracle.  The technique that made it a day's work instead of a week's: for a file a **later** block also touches, a
block's rung is the carry file with that later block's hunks **reverse-applied**
(`git apply -R --3way --include=<file>`), which is exact by construction -- four files needed it
(`server-context.cpp`, `qwen4exp.cpp`, `unary.cu`, `llama-kv-region.cpp`), including the one where block `0000`
moves a 4134-line struct out of a file and block `0016` re-adds a 5344-line one.  **Thirteen carry-chain deltas
had to be folded back** into blocks `0004`/`0007`/`0010`/`0011`/`0012`/`0014`/`0016` -- the three HOP-6/HOP-7 fixes
(`f824199cb`, `1f2a5241f`, and `5ca14aabb`, which the base absorbed: the PLE conv placement hint is `MUL_MAT`
there), the HOP-3 HC16 producer slot, the HOP-4 Pascal DP4A row, the HOP-5 `should_use_mmq_few` `dst` argument at
four call sites, the HOP-7 Inkling `depth_mix` union, the short-conv `past_is_cell` fix, upstream #32309's
shared-cell SWA eviction ported into `find_slot_ring`, and `0301`'s two adaptations.  **None of them is visible to
`preserve.py`, to a text gate or to `validate-set.sh`** -- only the tree-equality test at the end sees them
(`INVARIANTS.md` r444).

**Gates** (recorded against tree `e5fa872a` with `gate-evidence.sh`):

| # | arm | verdict | evidence |
|---|---|---|---|
| 1 | `validate-set.sh` | **PASS** | 19 default patches strict on a fresh tarball at `c59af87cb`, applied tree `e5fa872a`; both optional re-cuts apply strictly and reproduce their trees; closure + per-rung syntax + credit + file-set reconciliation all green |
| 2 | `check-rung-file-sets.py` | **PASS** | **0 unexplained** (0 loss / 0 gone / 0 shrunk), 785 explained by a decision row, 3 moved, 424 rows from another transition; the 4 new rows are D201's |
| 3 | `check-credit.sh --strict` | **PASS** | 41 handles in `patches/README.md`, 85 rows, **0 debt**; the `@ngxson` row moved `0301` -> block `0010` with form `author` -> `register` |
| 4 | `check-gen-docs.sh` | **PASS** | the three generated docs match `llama-gen-docs` |
| 5 | `check-shlib-symbols.sh` | **PASS** | 24/24 shared libraries resolve every symbol (`all` build at the set tree) |
| 6 | gate 47 (`gate-optional-build.sh`) | **PASS** | the cumulative optional tree `1e4ea5ae` compiles (`all`) -- the artifacts changed, so the build was owed |
| 7 | the hop's own ladder on `e5fa872a` | **PASS** (carried) | coherence `1c5d32ac537d`, prefill KLD `0.000000` / `100.000 %`, FA `7754/7754`, `gate-ple-conv` PASS (the D201 port), **Qwen4 loads and generates `791f304ef947`**, faults clean -- a PASS is a fact about a TREE, so the re-cut inherits them rather than re-buying them |
| 8 | cross-arch text | **PASS** | 9B Q8_0 1 GPU `-sm layer`: **`aa6691ba9089`** on `fingon` (gfx1100) and `halo` (gfx1151), both rebuilt at tree `e5fa872a` |
| 9 | the `all` build | **PASS** | `~/bin/build-llama-rocm` at the set tree |

**The optional artifacts' gates (`TODO` #442, CLOSED here).**  `gate-mixed-kv.sh` refused to run because the pair it
exists for (`q8_0` K with `q4_0` or `q5_1` V) is not in the delivery's **default** `GGML_CUDA_FA_QUANTS` list, so
every arm would have been vacuous.  Fixed rather than owed: the gate now takes **`--build`**, builds the artifact's
own quant set itself (`<the 7 default diagonals>;q8_0-q4_0;q8_0-q5_1`) into `build-rocm-mixedkv` and runs the arms
-- one command, no hand-built tree -- while a default build is still *refused* rather than passed vacuously.
**Measured: `12/12 PASS`** on the re-cut artifact (optional tree `1e4ea5ae`): `FLASH_ATTN_EXT`
`7742/7742` default, `7726/7726` `GGML_CUDA_FA_KV_MIXED=0`, `7726/7726` `GGML_CUDA_FA_KV_NATIVE=0`; width purity
`maxdiff 0` for `q8_0/q8_0`, `q8_0/q5_1`, `q8_0/q4_0`; three 32-token greedy texts one per pair; both refusals
(a non-256 head, a qwen4exp QSA shape); kernel journal clean.  The
list names only **live** types: r443 retired `q4_1`/`q5_0`, so neither can be a diagonal or a mixed operand (a stale
name is a configure error, which is the point of `AGENTS.md` T-6); `q4_0`/`q5_1` are still first-class FA types in
the delivery's set (`ggml/CMakeLists.txt`'s default list and `FA_TYPES` both carry them).
**`TODO` #442 is closed too**: gate 47 now runs `check-shlib-symbols.sh` over its own build and fails on an
unresolved symbol -- the r443 hole, where a `.so` with ten undefined `…tile_case<…,q8_0,{q4_0,q5_1}>` symbols linked
green and only died at the artifact gate's first arm.  Negative-tested on a synthetic `.so` with an undefined symbol
(exit 1, the symbol named).  Its first run **found a real one**: a *stale* `libllama-common.so.1.1.0` left in the
reused scratch `bin/` (the soname's patch level moves with the build), so the gate clears the versioned libraries
before building -- the check judges the libraries THIS build produced.

**Owed / open**: `TODO` #449 (a model-load arm for a `supports_op` narrowing), #444 (the fixture abort keeps
`gate-fused-probe-splits` at `REPORTED`), #446, #445, #443 (the `gate-arch-variants` re-buy at the next major
checkpoint); **the dense Qwen4 half of D201 is a review read** (no dense checkpoint on this box); the `0100`
artifact's **delivery option stays active** (its `extract_outputs()` union keeps the two-lane prefill -- nothing was
proven faster upstream, so it is not withdrawn).

**Tools/lessons** recorded in the campaign: `TRAPS.md` T-75 (a re-cut conflict is not a hop conflict -- derive the
rung), T-76 (`pkill -f build-llama-rocm` kills the remote builds), T-77 (a temporary block's retirement needs four
file-set rows, and a retired-block row in `CONTRIBUTORS.md` makes `check-credit.sh` exit 2 silently).

## 261206.021 (HOP-8 CARRIED, NOT CLOSED) -- all 169 upstream commits are on the carry chain (`c63741289`, tree `e5fa872a`); qwen4 landed, `0301` is now redundant, and the REQUIRED re-cut is the next action

**No delivery-set change** (`patches/`, `release.json` are still r443).  Campaign record:
[`wip/upstream-rebase-261206/`](wip/upstream-rebase-261206/) `LEDGER.md` HOP-8.

**Carried.**  `45b896262..c59af87cb`, 11 commits: **10 carried + `74e7f4465` (qwen4, #33626) SKIPPED as
genuinely empty**.  The whole commit is already in the delivery tree via block `0301` except
`src/models/qwen4exp.cpp`, whose three conflict hunks resolve to the delivery's adapted file (D201's two
adaptations: the dense-branch fall-through to the MTP head and the `n_ff_exp` guard); `git diff :2:` after
the resolution is **empty**, so no upstream capability was dropped.  The opencl split, the hexagon conv
moves, the ggml/llama version bumps, the RPC fix and the batch-concat CUDA change all applied silently.

**Guard: PASS with one accounted phantom.**  Functions 7 709 / 13 / 171 / 529 unchanged, 0 LOST; "files the
delivery adds" 1 169 -> **1 168** because `models/templates/Qwen4-35B-A3B.jinja` is now added by *upstream*
too.  The file is present in the tree (verified); it has left the *delivery-added* set, which is exactly the
`0301` retirement D201 names.  `T-3` has 0 new delivery-side misses against `5ca14aabb`, and the per-line
T-74 check has 0 new misses (only the pre-existing 35 `test-backend-ops.cpp` FA re-expressions).

**Ladder on tree `e5fa872a`:** coherence `1c5d32ac537d`; prefill KLD `0.000000` / `100.000 %`; FA
**7754/7754**; `gate-ple-conv.sh` PASS with the HOP-2 texts `b7776643c85d` / `ff201093826f` /
`36fe028f0a23`; **Qwen4-35B-A3B Q8_0 loads and generates again** (greedy `sha=791f304ef947`) -- the HOP-7
`5ca14aabb` placement-hint fix holds; faults clean.

**The REQUIRED re-cut is NOT run.**  `~/llama.cpp` is clean at `rebase-261206/carry` = `c63741289`,
`rebase-261206/up` = `c59af87cb`, and no `rebase-261206/set` exists.  The cut (apply the 19 blocks, delete
`0301` and port its two `qwen4exp.cpp` adaptations into `0010`, fold `1f2a5241f`->`0007`,
`f824199cb`->`0004`, `5ca14aabb`->`0000`, then `make-patches`/`make-release`/`validate-set`/
`check-rung-file-sets`/`check-credit`) is the whole of the next session.

---

## 261206.020 (HOP-7 closed, `TODO` #449) -- 19 commits carried; the plan's T-6 predictions did not materialise, and a HOP-6 `supports_op` regression that stopped Qwen4 from loading was found and fixed

**No delivery-set change** (`patches/`, `release.json` are untouched -- r443): the fix rides the carry chain as
`5ca14aabb` and is owed to block `0000` at the HOP-8 re-cut.  Campaign record:
[`wip/upstream-rebase-261206/`](wip/upstream-rebase-261206/) [`LEDGER.md`](wip/upstream-rebase-261206/LEDGER.md)
HOP-7 row; state: carry tip `5ca14aabb`, tree `496f0abfd`, branch `rebase-261206/carry`.

**Carried.**  `ee4671584..45b896262`, 19 commits (rows 84-102).  17 applied silently; **2 resolved, both
union**: `994cc45e3` (#33507) keeps upstream's `VEC = 4` / 192-thread vectorised `depth_mix_f32` **and** the
delivery's preloading `depth_mix_pre_f32` at its measured 256 threads (its own `pre_block_size` and launch
params, so its `n <= 3072` band is bit-for-bit what it was); `ff37ac728` (#33389) keeps the delivery's
`concat_transposed_src1_dim0` **and** upstream's `concat_non_cont_copy_elem` / `concat_non_cont_flat`, with
`concat_cuda`'s `use_flat` dispatch auto-merged.  Guard **PASS** at the r443 counts (7 709 / 1 169 / 13 / 171 /
529, 0 LOST).  `T-3` 15/73 `DIFFERS`, and the only new delivery-side misses are the 6 `inkling2.cu` lines the
union re-expresses, all named.

**The plan was wrong about both `ggml` commits, and that is worth recording.**  `8c447d583` ("ggml : add
internal ops") **adds no `ggml_op` enum value** -- it adds `GGML_INTERNAL_OP_PARAMS`, `ggml_internal_op_id()`
and the CPU `ggml_internal_saxpy` on the existing `GGML_OP_CUSTOM` -- so there was no T-6 value to append after
and no positional initialiser moved.  `a89559540` is a **1-line `ggml-backend.cpp` plan fix** plus a test; it
does **not** touch `ggml_op_can_inplace`/`GGML_GLU_INPLACE`, so `gate-glu-inplace.sh` was not owed.

**The finding: HOP-6 stopped Qwen4 from loading.**  `gate-ple-conv.sh` (HOP-7's owed arm for the flat CONCAT)
died at load: `failed to find a compatible buffer type for tensor blk.1.ple_conv1d.weight`.  The weight is
**F16 `[4, 8192]`**; the delivery's `LLM_TENSOR_PLE_CONV1D` placement hint is `GGML_OP_SSM_CONV` (stale since
the r441 fold replaced `ggml_ssm_conv` with a cast + per-tap `ggml_mul`, and D205 kept it when it declined
`7dca4a8da`).  HOP-6's `3fcb10c06` (#33190) made **both** probes reject it -- CUDA's `SSM_CONV` went from
`ne[1] % 128 == 0` (HOP-5, accepts F16) to `src0 F32 && src1 F32`, and the CPU gained `SSM_CONV` in its "every
input read as F32" reject -- so no buft was left.  HOP-6's claim that the BF16 gate "disables nothing in the
delivery" is falsified for this tensor: it checked the kernels, not the loader's placement probe, and no ladder
arm loaded a Qwen4 model.  The fix (`5ca14aabb`, the maintainer's call): the hint takes upstream's own value,
**`GGML_OP_MUL_MAT`** -- the union D205 should have taken (graph stands, hint follows upstream).  Measured:
`gate-ple-conv.sh` PASS on 3 device arms x 3 repeats, texts **byte-identical to the HOP-2 baseline**
`b7776643c85d` / `ff201093826f` / `36fe028f0a23`, the fold fires, both r441 switches inert.

**Ladder (tree `496f0abfd`, 7/7 PASS, recorded with `gate-evidence.sh`):** coherence `1c5d32ac537d`;
prefill KLD `0.000000` / `100.000 %` against the existing base; `FLASH_ATTN_EXT` **7754/7754**;
`gate-ple-conv.sh` PASS; `gate-inkling-decode.sh` PASS (gfx1201 censuses 27/3/1, control inert, op oracle
44/4/37/10); cross-arch 9B `aa6691ba9089` on gfx1201 / gfx1100 (`fingon`) / gfx1151 (`halo`); faults clean.
`validate-set.sh` not owed (no re-cut), `gate-glu-inplace.sh` not owed (not touched).  `TODO` **#449** opened:
the per-hop ladder needs a model-load arm when a `supports_op` narrowing lands.

**Operational note** (the maintainer, this session): the `fingon` and `halo` builds are started **in
parallel** from now on -- each is ~10-12 min and they were being serialised.

---

## 261206.019 -- the rest of the climb is CARRY-ONLY: HOP-7's checkpoint re-cut is NOT cut, HOP-8's required re-cut is the only one (the maintainer's ruling, 2026-12-06)

**No delivery change, no gate owed** (records only).  Plan ruling.

The maintainer's direction for the remainder of `wip/upstream-rebase-261206/` (2026-12-06): **carry the
ladder through to HOP-8's required re-cut** and cut nothing in between.  `HOP-PLAN.md` flags HOP-7
(`ee4671584..45b896262`) as a *checkpoint* -- an insurance re-cut, not a structural stop -- and that flag is
now **declined**: the checkpoint's only job is early carry↔set drift detection (`TRAPS.md` T-25), and the
`T-3` line-multiset proof plus the `preserve.py` guard already read that drift at every hop (81 of the
campaign's 83 carried commits have been checked that way, twice against the delivery's own tip `90075cb0a`).

**What that changes:** nothing about a hop's verification -- the per-hop gate ladder (`PROCEDURE.md` §5.1) still
runs at the end of every hop, and every PASS is still recorded against the tree with
`scripts/gate-evidence.sh record`.  It changes only *when the block set is rebuilt*: once, at HOP-8, where
`0301` retires anyway (D201) and the set-level obligations (`apply-all.sh`, `make-patches.sh`,
`make-release.sh`, `validate-set.sh`, `check-rung-file-sets.py`, `check-credit.sh`) are paid in one pass.

**Two carry commits are owed to that re-cut** and must not be lost in it:

* `1f2a5241f` -- `tests/test-backend-ops.cpp`: upstream's parameter positions restored in
  `test_flash_attn_ext`, the delivery's `derived` trio appended (T-6) → **block `0007`**;
* `f824199cb` -- `ggml/src/ggml-cuda/fattn-common.cuh`: the fully-masked-group FA bitmap gated on
  `mask->ne[2] == 1` (`TODO` #448) → **block `0004`**.

Both are recorded in `LEDGER.md` (HOP-6 row) and in `HANDOFF.md` §5, and both are **delivery code**, so a
re-cut that rebuilds the set from `patches/` without them loses a correctness fix and a test binding.

---

## 261206.018 (HOP-6 closed, `TODO` #448) -- the multi-mask-head FA skip: the fully-masked-group bitmap was built from ONE head and applied to all of them, so 15 prefill cases were skipping visible cells; fixed, FA matrix 7754/7754, HOP-6 DONE

**No delivery-set change** (`patches/`, `release.json` are untouched): the fix rides the carry chain as
`f824199cb` and is owed to block `0004` at the HOP-8 re-cut.  Campaign record:
[`wip/upstream-rebase-261206/`](wip/upstream-rebase-261206/) [`LEDGER.md`](wip/upstream-rebase-261206/LEDGER.md)
HOP-6 row.

**The defect.**  `flash_attn_mask_to_KV_blocks` (block `0004`'s fully-masked-KV-group skip, issue #48)
classifies every (stream, query tile, FATTN_KQ_STRIDE group) from **one** head's mask -- its pointer carries
the batch stride `s33` but never the mask head stride `s32` -- and the tile kernel then leaves that group out
for **every** head.  With `mask->ne[2] == 1` (one mask shared by all Q heads) that is exact, which is why no
model here ever saw it.  With a per-head mask -- upstream #32217's Inkling 2 form -- a group that is fully
`-INF` for head 0 can be live for head 1, so the skip drops **visible** cells.

**Why it was invisible for months.**  The delivery's `test_flash_attn_ext` had its own `derived` /
`derived_hole` / `mask_hole` parameters inserted AHEAD of upstream's `q_head_padding` / `mask_heads` /
`mask_padded` (block `0007`), so every positional `mask_heads` argument bound into a `bool` slot and the 195
`mask_heads>1` cases ran as one degenerate pair.  HOP-6's test-only fix (`1f2a5241f`, upstream's parameters
keep their positions, the delivery's trio appended) restored the binding -- and the same drift was what made
upstream's new `..., 0, 3` cases bind `3` to `derived`, leaving Q unpadded and tripping #33172's new
`q->nb[1] % 16 == 0` assert, which **aborted the whole FA matrix at graph build**.

**Attribution before the fix.**  `test-backend-ops -o FLASH_ATTN_EXT -p "mask_heads=[248]"` read 29/44;
`GGML_CUDA_FA_STAGE_PROBE=1` named `kernel=TILE` and showed the split is `Q->ne[1]` (1/3/8 pass, 35 and 1024
fail) -- exactly where `kq_block_skip_packed` engages (`Q->ne[1] > 8 || band_skip`), with `nr23=[4,2]` and
`nh=2` so a KV-head-index slip and a per-head-mask skip are distinguishable; the error magnitudes (0.09-0.29
against a 5e-4 bar) are whole masked cells, not rounding.

**The fix** (the maintainer's call, 2026-12-06): `mask->ne[2] == 1` joins `kq_block_skip_packed`'s condition,
the same predicate `scan_mask` already uses for the packed-mask scan.  Single-head masks -- every delivery
model -- are untouched, and the comment records that a per-head bitmap (bits per (stream, head, tile, group),
with the tile kernel's lookup indexing by `head0`) is the shape a future multi-head-mask model would need.

**`TODO` #427 is CLOSED by this hop too.**  Its port (`111f42974`, the short-conv `past_is_cell` form) is
carried into `ggml-cuda-try-fuse.cu`, and its nominated instrument -- "`GGML_CUDA_FUSE_TRACE` /
`GGML_CUDA_CONV_DEBUG` must show the fold firing" -- **does not exist**: the matcher has no trace hook and
`GGML_CUDA_CONV_DEBUG` belongs to the GDN conv folds.  The oracle that does exist is stronger:
`test-backend-ops -o SHORT_CONV`'s cases carry `fusion_test_nodes()` (a declining matcher FAILS the arm) and
the `in_place=1` shapes are exactly the aliased `past == cell` case, **82/82 per device**.

**Verification on the fixed tree `34294d7e`** (7 PASS rows, `gate-evidence.sh show --tree 34294d7e`): FA
matrix **7754/7754** per device (was 7739/7754) and `-p "mask_heads=[248]"` **44/44**; coherence
**`1c5d32ac537d`** and the canonical prefill-logit KLD **0.000000 / 100.000 %** -- both unchanged, i.e. the
gate is inert for the single-head masks every model builds; `SHORT_CONV` **82/82**; `check-shlib-symbols`
16/16; cross-arch 9B `aa6691ba9089` on gfx1201/gfx1100/gfx1151; kernel journal and every log clean.  Guard
PASS at the r443 counts.  **HOP-6 is DONE: 83 of 169 carried.**

---

## 261206.017 (HOP-6 of the 261206 re-base) -- 17 more upstream commits carried and green on every arm but the FA matrix, where a T-6 drift in the delivery's OWN FA test surfaced 15 pre-existing `mask_heads>1` prefill failures; hop HELD OPEN for the maintainer

**No delivery change: `patches/`, `release.json` and `rdna-boosts-all.patch` are untouched** (no re-cut; the
checkpoint stays deferred to HOP-8).  One **delivery fix** rides the carry chain (`1f2a5241f`, test-only).
Campaign record: [`wip/upstream-rebase-261206/`](wip/upstream-rebase-261206/) [`LEDGER.md`](wip/upstream-rebase-261206/LEDGER.md)
HOP-6 row and the `work/hop-6/` logs.

**The carry.** `800ae7e23..ee4671584`, 17 commits → carry tip `1f2a5241f`, tree **`09e08ab51`**.  Thirteen
applied silently; four commits / seven hunks were resolved, **all union**:

* `3fcb10c06` (#33190, **the BF16 `supports_op` gate** -- `TRAPS.md` T-65).  `ggml-cpu.cpp` keeps the
  delivery's `KV_POOL` and `FLASH_ATTN_QSA` cases beside upstream's new input-type rules; `ggml-cuda.cu`
  takes upstream's `Q must be F32` into the delivery's FA line and keeps `FLASH_ATTN_QSA` / `KV_POOL` /
  `INDEXER_*`, while upstream's four `CROSS_ENTROPY`/`OPT_STEP_*` labels are dropped **there** because
  upstream moved them into its new "every input F32" group earlier in the same switch (keeping them would
  duplicate a case label).  **T-65 answered by evidence, not by assertion**: every op the commit narrows has
  a kernel that already asserts the very type it now demands (`softmax.cu`, `sum.cu`, `argsort.cu`, `norm.cu`,
  `pad.cu`), and the one BF16-capable kernel -- `RMS_NORM` -- stays permitted with `op->type == src0->type`.
  The delivery's BF16 arithmetic lives in hc/MMB kernel *choices*, not in these ops.
* `111f42974` (#33504, **the short conv when `past` is the state cell** -- `TRAPS.md` T-60, `TODO` #427).
  `fusion.cu` is a modify/delete and stays deleted; the three hunks are ported by hand into
  `ggml-cuda-try-fuse.cu` (`one_run`, `past_is_cell`, the loop's `continue`, `args.run = one_run ? Ts : 1;`).
* `0df40737c` (#33519) `tests/test-llama-archs.cpp`: upstream's `bool pos_invariant` keeps upstream's
  **position** and the delivery's `lazy_buf_size` follows it, with the delivery's positional caller naming the
  slot (`/*pos_invariant =*/ false, lazy_buf_size`) -- the T-4 trap here is real, because a `size_t` binds to
  a `bool` silently.
* `c17655bce` (#33172, vulkan kv rows): upstream's `kv_active` zeroing **plus** the delivery's `any_mask`
  branch in `flash_attn.comp`; `GATHER_KV` merged into the delivery's `stage_v` / direct-`coopMatLoad` guards
  in `flash_attn_cm1.comp`, with the staging predicate joining upstream's `kv_active`/`v_col` requirement to
  the delivery's dead-column rule (the gfx11 WMMA sign leak stays closed).

**Verification.**  Guard **PASS** at the r443 counts (7 709 / 1 169 / 13 / 171 / 529, 0 LOST).  `T-3`: 56 of 69
shared files identical, and **only 10 lines are missing in total across the 13 `DIFFERS`, every one named**
(HOP-5's two `dst` re-expressions, `args.run` rewritten by #33504 itself, the `flash_attn_cm1.comp` union, the
`pos_invariant` pair); `ggml-cuda.cu`'s apparent 38 are 21 unique texts of which 19 are the delivery's own
moves, each verified present verbatim.  Build `all` ok; coherence **`1c5d32ac537d`**; prefill-logit KLD
**0.000000** / **100.000 %**; `check-shlib-symbols` 16/16; `check-gpu-faults` clean.

**#33504's oracle is a test case, not a census.**  `TODO` #427 named `GGML_CUDA_FUSE_TRACE` /
`GGML_CUDA_CONV_DEBUG` as the observation, but **`ggml_cuda_try_fuse_short_conv` has no trace hook at all** and
`GGML_CUDA_CONV_DEBUG` belongs to the GDN conv folds -- so that instrument does not exist.  What does exist is
better: `test-backend-ops -o SHORT_CONV`, whose `test_short_conv` cases carry `fusion_test_nodes()` (the harness
asserts the fusion RAN) **and** the new `in_place=1` "past read in place from the state cell" shapes.  It reads
**82/82 per device**, so the fusion matches, the aliased kernel is arithmetically right, and a matcher that
still declined would have failed the arm.

**The finding that holds the hop open.**  The FA matrix reads **7739/7754** per device: 15 unique cases fail
the CPU comparison (ERR 0.09-0.29 against a 5e-4 bar), and every one of them is a **prefill** shape with
`mask_heads > 1` (`nb=35, permute=[0,2,1,3], mask_heads=2/8`; and `nh=1, nb=1024, mask_heads=4`), while **all
150 decode-shaped `mask_heads` cases pass**.  It is **not a HOP-6 regression**; it is a pre-existing delivery
defect that had never been reachable, because the delivery's `test_flash_attn_ext` had its own
`derived`/`derived_hole`/`mask_hole` parameters inserted AHEAD of upstream's `q_head_padding`/`mask_heads`/
`mask_padded` (block `0007`), so the multi-mask-head cases bound `mask_heads` into a `bool` slot and ran as one
degenerate pair -- and that same drift made upstream's new `…, 0, 3` cases bind `3` to `derived`, leaving the Q
head dim unpadded, which with #33172's new `q->nb[1] % 16 == 0` assert **aborts the whole FA matrix at graph
build**.  Both halves are fixed by one test-only change: upstream's parameters keep their positions and the
delivery's trio is **appended** (T-6), with the delivery's 41 positional call sites re-read one by one.  That
is `1f2a5241f`, it is owed to block `0007` at the HOP-8 re-cut, and the defect it exposes is `TODO` **#448**.

**Awaiting the maintainer**: (a) fix `#448` now (attribute the prefill kernel with
`GGML_CUDA_FA_STAGE_PROBE=1`, then the mask-head indexing), (b) land the signature fix as it is and close the
hop with #448 carried, or (c) re-scope.  Nothing is pushed to the fork; the delivery set is unchanged.

---

## 261206.016 -- `TODO` #447 is RETRACTED the same day: RPC is upstream's code and the delivery does not extend it, so an RPC-coverage arm is not a delivery obligation

**No delivery change, no gate owed** (records only).  Scope ruling, 2026-12-06.

HOP-5 carried upstream #32532 (`cdaf1d9e8`, `rpc : add SUPPORTS_OP command`) and the session opened `TODO`
**#447** for "no delivery arm exercises an RPC backend", i.e. it proposed to owe the delivery a test of
upstream's new `RPC_CMD_SUPPORTS_OP` command and of the `ggml_backend_dev_graph_preprocess` hook that
`llama_context::graph_reserve()` now calls.  **That was the wrong frame and the row is withdrawn.**

The delivery does **not** build on RPC.  It carries `ggml/include/ggml-rpc.h`, `ggml/src/ggml-rpc/` and the
`llama-rpc-server` tool exactly as upstream writes them, with **one** documented divergence: the
`RPC_PROTO_PATCH_VERSION` constant (the delivery's `12`, because the fork's op table diverges from upstream's
and a peer must refuse a mismatch).  Nothing in `patches/` adds an RPC feature, an RPC knob or an RPC
scheduling rule, and no delivery gate has ever reached an RPC device.  So:

* **upstream's RPC behaviour is upstream's to validate**, and a defect there is reported upstream or carried
  through a re-base — not paid for with a delivery arm;
* a delivery-grade RPC arm would have to stand up `llama-rpc-server` on one box and drive it from another,
  which measures *upstream's transport*, and it would be vacuous on every configuration this repo validates
  (`TRAPS.md` T-10);
* what the re-base must keep doing is the narrow thing it already does: **carry `ggml-rpc*` verbatim and
  re-apply only the patch-version constant** (`LEDGER.md` HOP-5, `HANDOFF.md` §3).

**Handle accounting.**  `#447` is permanently **VOID** and is never reused, per the standing policy.  It is
recorded in `TODO.md` → *Handle numbering* with this reason, and the next free handle is **#448**.  The HOP-5
ledger row now reads *owed: nothing new*, and `HANDOFF.md` §3 carries the scope rule so the next session does
not re-open the class.

---

## 261206.015 (HOP-5 of the 261206 re-base) -- 13 more upstream commits: the decision-model API refactor and the `mul_mat` scale-argument rename carried as unions, the NVFP4 few-row rows proved UNREACHABLE on gfx1201 rather than skipped, the ladder green at 12 recorded arms; 66 of 169 carried

**No delivery change: `patches/`, `release.json` and `rdna-boosts-all.patch` are untouched** -- HOP-5 is not a
structural stop and the checkpoint re-cut stays deferred to HOP-8 (D201/`WORKLOG.md` 261206.014).  Campaign
record: [`wip/upstream-rebase-261206/`](wip/upstream-rebase-261206/) [`LEDGER.md`](wip/upstream-rebase-261206/LEDGER.md)
HOP-5 row and the `work/hop-5/` logs.

**The carry.** `92f76e5c5..800ae7e23`, 13 commits, onto the HOP-4 tree -> carry tip **`4d5bd6759`**, tree
**`4abad34d7e8f470fdd2ff3a5278cda53df83294b`**.  Ten applied silently; three commits, five hunks, were
resolved -- **all union, no decision**:

* `08dc1cea9` (#33305, **decision-model API refactor**) -- `llama_decision_order` /
  `set_decision_order` / `set_decision_group` became `llama_pool_span_type` / `set_pool_span` /
  `set_attn_scope`.  That rename is **upstream's own** and nothing in the delivery called those symbols, so it
  goes through whole; the delivery's `llama_set_embeddings_nextn_from` (declaration in `src/llama-ext.h`,
  wrapper in `src/llama-context.cpp`) is kept beside upstream's new span/pool API.
* `94f17f659` (#32610, **few-row MMQ for NVFP4**) -- `ggml/src/ggml-cuda/fusion.cu` is a **modify/delete**
  (`TRAPS.md` T-60): the delivery deleted the file in block `0011` and moved its content into
  `ggml-cuda-try-fuse.cu` / `ggml-cuda.cu`.  Upstream's two hunks are call-site updates to
  `ggml_cuda_should_use_mmq_few()`'s new `dst` argument; their delivery counterparts live in `ggml-cuda.cu`
  (`ggml_cuda_should_fuse_mul_mat_q`, `ggml_cuda_mul_mat_takes_mmq`) and were updated there, the file staying
  deleted.  The delivery's MMVQ **dense-band promotion** block is kept intact and takes the same `dst`
  argument.  `T-4`'s signature-drift class then paid: the same parameter reaches **`mmvq.cu`'s two
  delivery-only callers** (files upstream's commit never touches) and the merged ssm gate/beta matcher passes
  its own node (`ba`).  `ggml_cuda_mul_mat_q_few()`'s new `fusion` argument cannot reach the delivery's AMD
  WMMA arm -- `scale_fold` needs an NVFP4 `src0`, which that arm declines.
* `9e213cd93` (#33384, **no `__restrict__` in the FA vec helpers with PDL**) -- upstream **moves** the
  `GGML_CUDA_RESTRICT` definition off the PDL block; the delivery's `ggml_cuda_nt_load` sits where it lands, so
  the union keeps both and the macro stays defined once.  On HIP `GGML_CUDA_USE_PDL` is undefined, so the
  macro is `__restrict__` exactly as before: that commit is a no-op here, and the FA matrix is its control.
* `cdaf1d9e8` (#32532, **rpc `SUPPORTS_OP`**) -- the one **delivery-wins constant**:
  `RPC_PROTO_PATCH_VERSION` stays **`12`**.  The fork's op table diverges from upstream's, so the value must
  stay non-zero for a peer to refuse a mismatch (the delivery's own comment states the invariant); upstream's
  reset to `0` is its own business at its MAJOR 10 -> 11 bump, which is taken.  A future re-base that
  "tidies" this to upstream's value would make a delivery client silently accept an upstream server.

**The rename that had to be read, not assumed.**  `800ae7e23` (#33431) renames `ggml_mul_mat_ext` /
`ggml_mul_mat_id_ext`'s scale **argument names** (`scale_weight` -> `scale_a`, `scale_as`, ...) across
`ggml.h`, `ggml.c` and `ggml-cpu.c`.  It is `T-66`/`T-51`'s class -- a global rename whose risk lives in
*positional* call sites -- and it is **inert here**: a parameter name cannot move a positional caller, and a
tree-wide grep finds no `scale_weight` / `scale_activations` identifier anywhere the delivery writes (its call
sites pass positionally, and `ggml_get_src_scale()` already indexes by operand).

**Verification.**  Guard `PASS`, exit 0, at the r443 counts (7 709 / 1 169 / 13 / 171 / 529, 0 LOST,
0 RENAMED).  `PROCEDURE` §3.3: 13 of 13 carried — count and subject set identical, **11 content-identical and
exactly the 2 resolved commits differing** (`patch-id` not used, `T-72`).  The `T-3` line multiset against the
delivery tip `90075cb0a`: **51 of 62 shared files identical**, and all 11 `DIFFERS` graded at **0 delivery
lines lost** (four of them are the `dst`-argument re-expressions, named one by one; `unary.cu` 11 are HOP-3's
accounted strided-signature re-expressions, with the HC16 `dst16`/`store_f32` producer slot re-confirmed
present).  The per-line delivery-`+` presence check reads **0 non-verbatim lines** across all 64 files the hop
touched (`TRAPS.md` T-74).

**The ladder, 12 PASS rows recorded against tree `4abad34d7`** (`scripts/gate-evidence.sh show --tree
4abad34d7`): coherence `1c5d32ac537d` (== HOP-4); prefill-logit KLD `0.000000` / same-top-p `100.000 %` against
the existing base; `test-backend-ops -o FLASH_ATTN_EXT` **7754/7754** (identical to HOP-4); `MUL_MAT`
**2966/2966**, `MUL_MAT_ID` **1099/1099**, `GET_ROWS` **263/263**, `XIELU` 4/4 + `LEAKY_RELU` 11/11 (per ROCm
backend); `check-shlib-symbols` 16/16 libraries; `gate-ckpt-reuse.sh` PASS on a resumed 27B + DFlash2
(`draft-dflash2`) run — 3 restored checkpoints kept, text byte-identical, which is the arm #33373's replay
branch needs; cross-arch 9B `aa6691ba9089` on gfx1201/gfx1100/gfx1151; kernel journal and every log clean.

**The finding worth the record: the NVFP4 few-row path is unreachable on gfx1201, proved rather than
skipped.**  #32610 adds NVFP4 rows to `ggml_cuda_mmq_few_min_ncols()` and a whole NVFP4 quantizer, but every
one of them sits **after** the delivery's `mmq_few_use_wmma(cc)` early return (true on RDNA3/RDNA4), and
upstream's own NVFP4 branch requires `blackwell_mma_available(cc)`; `mmq_few_wmma_supported()` has no NVFP4.
So the reachable effect here is exactly four call-site signatures.  The oracle is therefore
`test-logits-width-probe RS=0` — 27B Q4_K_XL, W=1..8 at P=32, P=1024, P=4096 **and** the 256-cell boundary arm
(P=4348): every row `maxdiff_vs_W8=0`, `width_purity=PASS` — plus the MUL_MAT/ID matrices, never a "new kernel
is faster" claim.

**Also recorded.**  Nothing new is owed.  The RPC question this hop raised was settled the same session and is
its own entry (`261206.016`): **RPC is upstream's code**, the delivery diverges only in
`RPC_PROTO_PATCH_VERSION`, and an RPC-coverage arm is therefore not a delivery obligation.  `check-offline-tests.sh` was **not**
run and is **not owed**: it clones `release.json.base` and applies `patches/`, so it measures r443, not a carry
tree, until the HOP-8 re-cut.  `gate-mmb-hc16.sh` is not owed (this hop does not touch `unary.cu`).

---

## 261206.014 (HOP-4 of the 261206 re-base) -- 9 more upstream commits: the mask-less MMA FA dispatch for AMD, measured 4.4-4.6x at op level; the checkpoint re-cut DEFERRED by ruling; 53 of 169 carried

**No delivery change: `patches/`, `release.json` and `rdna-boosts-all.patch` are untouched.**  HOP-4 is
flagged a *checkpoint* re-cut, and the maintainer ruled it **carry-only** on 2026-12-06: the checkpoint buys
early carry↔set drift detection, but HOP-8 is a **required** re-cut anyway (the `0301` retirement plus the two
`qwen4exp` adaptation ports), so the set-level obligations (`apply-all.sh`, `make-patches.sh`,
`make-release.sh`, `validate-set.sh`, `check-rung-file-sets.py`, `check-credit.sh`) are paid once, there.
`release.json` therefore still names r443.  Campaign record:
[`wip/upstream-rebase-261206/`](wip/upstream-rebase-261206/) [`LEDGER.md`](wip/upstream-rebase-261206/LEDGER.md)
HOP-4 row and the `work/hop-4/` logs.

**The carry.** `6d0716cff..92f76e5c5`, 9 commits, onto the HOP-3 tree -> carry tip **`9d10455f3`**, tree
**`2cce521b52949794652eb8e36cf55351b5277be1`**.  Six applied silently; three were unions:

* `30b900181` (#32930, **mask-less attention takes the AMD WMMA kernel**) -- two files: the kernel's AMD
  launch guard keeps the delivery's `DKQ > 576` head cap and takes upstream's removal of `ncols2 == 1`, so
  the wide `(ncols1 = 64, ncols2 = 1)` launch becomes legal; the chooser gains upstream's branch
  (`amd_wmma_available && !mask && head <= 256 && n_q >= 128`) **after** the delivery's band-WMMA and
  spec-verify rules (so the delivery's decode/verify-band precedence stands) and gated on the delivery's own
  `wmma_256` escape hatch.  The delivery's `get_ncols2` already returns `1` for a mask-less op (`use_gqa_opt`
  is false), so the launcher was already building the wide launch -- nothing on AMD had ever selected it.
* `509468d5a` (#25479, **Pascal DP4A mmvq nwarps**) -- upstream's row is **appended** to the delivery's
  `mmvq_parameter_table_id` in `mmvq.cuh` (never inserted after `GENERIC`, so no enumerator's value shifts,
  `TRAPS.md` T-6), with the host selector beside the delivery's other arch rows and the `calc_nwarps` /
  `calc_rows_per_block` rows in `mmvq.cu`.  Inert here: the selector is `GGML_CUDA_CC_IS_NVIDIA`-gated and
  Pascal is not in the served set.

**The measurement that matters.**  This is `TRAPS.md` T-67's class -- a change to *which kernel a shape takes*
-- so a text hash is blind to it.  The instrument is the op-level A/B on the shape the change serves
(gfx1201, f16 K/V, `kv = nq = 5776`, mask-less):

| head | the new branch (MMA) | `GGML_CUDA_FA_WMMA_256=0` (the pre-hop TILE) | |
|---|---|---|---|
| 72 | **4306 µs** | 18906 µs | **4.39x** |
| 40 | **2947 µs** | 13567 µs | **4.60x** |

with the selection proved by the census (`GGML_CUDA_FA_STAGE_PROBE=1` reads `MMA_F16` by default and `TILE`
with the escape hatch), and the same branch firing on gfx1100 and gfx1151.  The canonical prefill-logit point
stays **0.000000 / 100.000 %**: a mask-less op is not what a decoder prefill builds, so the delivery's own
shapes do not move.

**Verification.** Guard PASS at the r443 counts (7 709 / 1 169 / 13 / 171 / 529, 0 LOST, 0 RENAMED). T-3: 27
of 35 shared files identical; `fattn.cu` 1 (upstream's own removed line), `fattn-mma-f16.cuh` 2 (the single
guard line), `mmvq.cu` 2 (a brace line's diff anchoring) and `unary.cu` 16 (HOP-3's accounted
re-expressions) -- the per-line presence check reads **0 non-verbatim delivery `+` lines** in every resolved
file.  Build `all` ok; coherence **`1c5d32ac537d`** == HOP-3; FA matrix **7754/7754** per ROCm backend, 0
FAILED, **identical to HOP-3** (the correctness table's mask-less cases stop at `nb=65`); 9B cross-arch
`aa6691ba9089` on gfx1201/gfx1100/gfx1151; GPU faults clean.  Every PASS is recorded against tree `2cce521b5`.

**One row owed: `TODO` #446.**  The wide `(64,1)` WMMA launch had **never executed on AMD** before this hop,
and nothing on this box gives it a CPU reference: `test-backend-ops perf` runs the vision shapes but
`MODE_PERF` validates nothing, the correctness table has no mask-less `nb >= 128` case, and there is no
vision GGUF on the fleet.  The row names the two ways to close it (a correctness case -- a delivery test
change, so at a re-cut -- or a vision/mtmd text arm across the escape hatch), and says explicitly that the
timing A/B alone does not close it.

**Carried so far: 53 of 169.**  Next: HOP-5, `92f76e5c5..800ae7e23` (13 commits, **heavy**: the
decision-model API refactor and the global `mul_mat` scale-argument rename, `TRAPS.md` T-4/T-66).

## 261206.013 (HOP-3 of the 261206 re-base) -- 13 more upstream commits: two unions, no decision, the ladder green including the unary strided path on gfx1151; 44 of 169 carried

**No delivery change: `patches/`, `release.json` and `rdna-boosts-all.patch` are untouched** (HOP-4 is the
first checkpoint re-cut). Campaign record: [`wip/upstream-rebase-261206/`](wip/upstream-rebase-261206/)
[`LEDGER.md`](wip/upstream-rebase-261206/LEDGER.md) HOP-3 row and the `work/hop-3/` logs.

**The carry.** `8f24c2288..6d0716cff`, 13 commits, onto the HOP-2 tree -> carry tip **`30d85c72c`**, tree
**`07dd9237831a1dfd9a87c6d2e0adb3dfab87bbd3`**.  Eleven applied silently; two were unions:

* `441d04598` (#33404) -- upstream's `queue_results.terminate()` is added **after** the delivery's
  deferred-task `send_error` loop and `abort_all_slots()`, so a reader gets its error and the queue is then
  closed; the two exits that used to hang on a SIGTERM stay fixed.
* `6fd26a7ea` (#33322) -- upstream's DST byte strides are threaded through `unary_op_kernel_strided`, **and**
  the delivery's HC16 `dst16`/`store_f32` producer-slot arguments survive at all four signature/launch/call
  sites, with upstream's `src0 && dst contiguous` dispatch (a strided DST must take the strided path -- that
  is the issue #431 shape).

**Verification.** Guard PASS at the r443 counts (7 709 / 1 169 / 13 / 171 / 529, 0 LOST, 0 RENAMED). T-3:
27 of 33 shared files identical as a delivery-line multiset; of the 6 `DIFFERS`, five have **0 delivery lines
missing** and `unary.cu` has 16, **every one of which was accounted for by name** as a signature/launch
re-expression forced by upstream's four added parameters. Build `all` ok. Coherence **`1c5d32ac537d`** ==
HOP-2. Ladder: prefill KLD **0.000000 / 100.000 %** (existing base), FA matrix **7754/7754** per ROCm backend
(+21 = #33427's kv_rows cases), the **unary op matrix 281/281** per backend (450 of the cases are the `v=1`
non-contiguous + `inplace=1` arms that take the new dst-strided path), `gate-fused-probe-splits`' seven
`--kv-unified` server arms with texts **identical to HOP-2's** (so #33427 is text-neutral on the rows arm),
`check-gen-docs` `ok` (the `repetition_penalty` alias changes no doc), cross-arch 9B `aa6691ba9089` on
gfx1201/gfx1100/gfx1151, GPU faults clean. Every PASS is recorded against tree `07dd92378`.

**`gate-mmb-hc16.sh` PASS on `halo` (gfx1151)** -- the gate that pins the HC16 producer slot, and the reason
this hop is not just a text check: default == `GGML_CUDA_MMB_HC16=1` (`8e0ebf8cde80`) and the fault-injection
arm still reproduces the pre-r426 corruption (`32729886f35d`), so the arm is not vacuous.  It is the only
instrument that can see the class below, and it cannot run on gfx1201 (the gate refuses a non-gfx1151 device).

**One finding, recorded as `TRAPS.md` T-74.**  The first resolution pass at `unary.cu` took upstream's new
dispatch condition and lost the **whole HC16 producer-slot setup block** that shared that conflict region
(`dst16`/`store_f32` reservation).  Nothing else would have caught it: the build is green, the FA matrix does
not touch it, and the guard tracks names rather than bodies -- the defect is an *unfilled producer slot*,
which is issue #431's wrong-answer class.  The per-line delivery-`+` presence check saw it, and the block was
restored verbatim before the commit.  **Rule for later hops: run that check per file, before `git add`, and
account for every missing line by name.**

**Carried so far: 44 of 169.**  Next: HOP-4, `6d0716cff..92f76e5c5` (9 commits, the `#32930` maskless-MMA FA
dispatch for RDNA -- a text-blind kernel-selection change -- and the campaign's first **checkpoint re-cut**).

## 261206.012 (HOP-2 of the 261206 re-base) -- 10 more upstream commits onto the carry tree: three unions, ONE commit DECLINED (D205, the qwen4exp PLE conv), the per-hop ladder green; 31 of 169 carried

**No delivery change: `patches/`, `release.json` and `rdna-boosts-all.patch` are untouched** (no structural
stop this hop), so this entry also records campaign progress. The campaign record is
[`wip/upstream-rebase-261206/`](wip/upstream-rebase-261206/): [`LEDGER.md`](wip/upstream-rebase-261206/LEDGER.md)
HOP-2 row, [`DECISIONS.md`](wip/upstream-rebase-261206/DECISIONS.md) D205 and the `work/hop-2/` logs.

**The carry.** `e89795bf7..8f24c2288`, 10 commits, onto the HOP-1 tree -> carry tip **`89fc06088`**, tree
**`19e6d743f62204ab5c37cbed4f7fce8098a23852`**. Six applied silently; **three** were unions and **one** was
declined:

* `713fee7fb` (#33382) -- upstream's `kv_quantized` cparam and its `16*n_layer_all` node-budget term are
  added **inside** the delivery's `graph_max_nodes()`, beside `memory->graph_extra_entries()` (the two
  accounting rules coexist; `gate-node-budget.sh` PASS on 4 arms).
* `5b1ba66b5` (#32520) -- upstream's `kv_rows` **vec**-kernel capability is added inside the delivery's own
  `mma_rows` gate, with the delivery's `return` line kept byte-for-byte. The path stays **opt-in and OFF**
  (`LLAMA_KV_ROWS_DISABLE=1`, `INVARIANTS.md` r359). Non-vacuity: `GGML_CUDA_FA_STAGE_PROBE=1` reads
  f16 -> `MMA_F16` (unchanged) and bf16/q8_0 -> **`VEC`** (the new path), each at 5e-4 NMSE vs CPU, on
  gfx1201 **and** on `fingon`/`halo` (3/3 each).
* `ce94c097b` (#32309) -- upstream's shared-SWA-cell reuse rule is ported **into the delivery's relocated
  `find_slot_ring()`** (`src/llama-kv-region.cpp`); the delivery's `llama-kv-cache.cpp` refactor stands and
  upstream's added lines there show as removed in the carry diff *by design*. `gate-kv-residency.sh` 67/0.
* `7dca4a8da` (#33380) -- **DECLINED (D205)**.  Upstream's "simplify the PLE conv graph" replaces the 4-tap
  `CONT`/`TRANSPOSE`/`MUL`/`ADD` chain (which r441's `ple_conv_check` matches) with `im2col` + one
  `MUL_MAT` over a 3-D weight, so carrying it would make `GGML_CUDA_PLE_CONV_FROM_CONCAT` dead on qwen4exp
  and `gate-ple-conv.sh` vacuous.  Measured alive before the decline (`mechanism: C=8192 T=2 H=9 K=4 dil=3`,
  3 arms x 3 repeats, bit-identical to the unfused reference).  The commit stays on the chain as an **empty
  commit** recording the refusal, so a later session cannot read it as missed.  The maintainer's ruling:
  the delivery's measured code is not dropped because upstream reshaped its own; the hybrid-matcher vs
  retire question is `TODO` **#445**.

**Verification.** Guard (`preserve.py`) **PASS** at the r443 baseline counts 7 709 / 1 169 / 13 / 171 / 529,
0 LOST, 0 RENAMED, blind spot by hand 49 `fattn-vec-instance` TUs. T-3 line multiset: 20 of 24 shared files
byte-identical as a delivery-line multiset, the other 4 with **0 delivery lines missing** (one is upstream's
own removed line, three are the relocate/decline by design); 0 missing in every file the hop touched. Build
`all` ok. Coherence **`1c5d32ac537d`** == HOP-1 (twice). Ladder: prefill KLD **0.000000 / 100.000 %**
against the *existing* base, FA matrix **7733/7733** (+12 = upstream's new kv_rows cases), node budget,
kv-residency, spec-purity and ple-conv PASS, cross-arch 9B `aa6691ba9089` on gfx1201/gfx1100/gfx1151, GPU
faults clean.  Every PASS is recorded against the tree with `scripts/gate-evidence.sh`.

**Two findings, both recorded.**  (1) **`TODO` #444** -- `test-llama-archs -a <arch>` **aborts** for 9 fixture
arches in `ggml_cuda_pool_vmm::free` from `bf16_src1_buf_del` inside `ggml_cuda_mul_mat_id`;
`GGML_CUDA_BF16_SRC1_CACHE=0` clears it, so it is the **r414 LIFO class at a second site**.  Attributed to the
HOP-1 tree (identical frames) => **pre-existing, not this re-base**.  It costs `gate-fused-probe-splits.sh` its
fixture ladder (its seven server arms pass), which is why that gate is recorded `REPORTED`, not `PASS`.
(2) A **tooling nuance** worth not re-deriving: `git patch-id --stable` differs for a cleanly-applied commit
whose `+`/`-` content is byte-identical, because the id folds in the `index` blob hashes and hunk offsets --
4 of this hop's 6 clean carries read "different" that way.  Compare the `^[+-]` content, then the patch-id.

**Carried so far: 31 of 169.**  Next: HOP-3, `8f24c2288..6d0716cff` (13 commits, low-medium).

## 261206.011 (HOP-1 of the 261206 re-base) -- 21 of 169 upstream commits carried onto the r443 set: one conflict (`ggml-backend-reg.cpp`, the HRX backend) resolved as a pure union, the guard green at the r443 baseline, and the per-hop gate ladder 7/7 green with NO movement in any text hash

**No delivery change: `patches/`, `release.json` and `rdna-boosts-all.patch` are untouched** (the climb only
re-cuts at a structural stop), so this entry records campaign progress, not a release. The campaign record is
[`wip/upstream-rebase-261206/`](wip/upstream-rebase-261206/): [`LEDGER.md`](wip/upstream-rebase-261206/LEDGER.md)
HOP-1 row and the `work/hop-1/` logs.

**The carry.** `81a22ceb7..e89795bf7`, 21 commits, onto the r443 delivery tree -> carry tip `d4177c5a4`, tree
**`1318610e40cf7725fbe0023b9158c60dd20f974e`**. 20 of the 21 applied silently; exactly **one** conflicted, as
sized beforehand: `ggml/src/ggml-backend-reg.cpp` against upstream `616c931e4` (the experimental HRX backend,
#32700), whose two hunks add `#include "ggml-hrx.h"`, `register_backend(ggml_backend_hrx_reg())` and
`ggml_backend_load_best("hrx", …)` **on the same line** the delivery had replaced with its own per-arch
variant loader (`ggml_backend_load_all_variants("hip", …)`, r401). Resolution: **union** -- upstream's three
HRX additions in, the delivery's loader and its filter order untouched, the `hrx` line placed after the hip
line. The resolved file differs from the r443 file by exactly those added lines and nothing else. HRX is
`GGML_HRX=OFF` by default, so the built configuration does not change.

**T-3 (read every auto-merged hunk), done twice.** The 12 files both sides touched were read hunk by hunk
(`llama-arch.cpp` +2 Clef rows, `llama-model.cpp` +2 LFM3 prism.hadamard, `models.h`/`qwen35.cpp` the Clef
`has_lm_head()` split, and the sycl/opencl/vulkan/hexagon/test-backend-ops capability additions), and then
checked mechanically: for **all 13** shared files the delivery's own added/removed **line multiset is identical**
whether measured `base->r443` or `upstream->carry`, with **zero** delivery lines missing. The delivery's edits in
the four other backends are `ggml_backend_device_i` positional initialisers whose struct upstream did not
touch this hop (no T-6 field shift).

**The guard** (`preserve.py`, `--before 81a22ceb7 90075cb0a`, `--after e89795bf7 carry`): **PASS**, exit 0,
**7 709 FA instances / 1 169 files / 13 CLI options / 171 `#define`s / 529 environment variables — identical to
the r443 baseline**, 0 LOST, 0 RENAMED. The untracked vec blind spot was checked by hand (49
`fattn-vec-instance` TUs; the hop does not touch `fattn-vec.cuh`).

**The per-hop ladder** (`PROCEDURE.md` §5.1, the maintainer's D204: every hop closes on a green ladder).
`validate-set.sh` is not owed (no re-cut). Every verdict recorded against tree `1318610e` with
`scripts/gate-evidence.sh record`:

| arm | verdict |
|---|---|
| coherence, same-seed greedy text vs HOP-0 | **PASS** — 4B Q8_0, 3 GPU `-sm tensor`, no `-lv`: 100 chars **`sha=1c5d32ac537d`** (identical to HOP-0) |
| `gate-prefill-logits.sh`, canonical point, existing base | **PASS** — mean KLD `0.000000`, same-top-p `100.000 %` (**no `--record`**) |
| `test-backend-ops -o FLASH_ATTN_EXT` | **PASS** — `7721/7721` on all four backends, no `FAIL`/`NaN` |
| the gate for what the hop touched | **PASS** — the hop's only delivery-backend change is upstream `019951ec4` (#33187, one thread per row for `soft_max`/`sum_rows` on short rows), whose op-level oracle `test-backend-ops -o SOFT_MAX,SUM_ROWS` reads **`256/256`**. `gate-arch-variants.sh` is **not** owed: the delivery's variant loader, arch filter and `ggml_backend_score()` export were not moved |
| cross-arch text | **PASS** — 9B Q8_0, 1 GPU: gfx1201 / gfx1100 (`fingon`) / gfx1151 (`halo`) all **101 chars `sha=aa6691ba9089`** |
| `check-gpu-faults.sh` | **PASS** — local journal and logs clean; both remote boxes clean over their arm windows |
| `check-shlib-symbols.sh` (extra; a new registration path) | **PASS** — 16/16 libraries resolve, same count as r443 |

**A tool defect this hop paid for, and fixed.** `wip/upstream-rebase-261206/tools/hop.sh --continue` was a
**no-op stub**: its resume path looped over an empty commit list, so it printed `carried -- tree <sha>` and
exited **0** while the cherry-pick was still pending and 10 of the 21 commits had not been carried. The pick
was finished by hand and the rest carried with a second range; `hop.sh` is now fixed in three parts -- it
records the hop's range in `.git/hop-range` and `--continue` completes the pick **and** carries the remainder;
an empty pick is skipped and recorded (`skipped=<sha>`) while a pick git *refuses* (a merge commit) is
reported and never skipped; and **`carried -- tree` is printed only after the tool has verified that every
commit of the range carries its `-x` trailer or a skip record** (otherwise exit 2, listing what is missing).
Verified on four throwaway repositories. `PROCEDURE.md` §3/§3.3 now carry the contract and the mechanical
"all commits carried" proof (count + subject set + per-commit `patch-id`), and `TRAPS.md` T-70 records why
`git log <range> --not <carry>` is never empty after a cherry-pick carry.

**`gate-arch-variants.sh` is not owed by this hop** (the variant loader, its arch filter and
`ggml_backend_score()` are byte-identical; only one `ggml_backend_load_best("hrx", …)` line was added).  The
maintainer's ruling (2026-12-06) is to re-buy it at the **next major checkpoint**, tracked as `TODO` **#443**.

**Next: HOP-2**, `e89795bf7..8f24c2288` (10 commits, the first spine hop; `HOP-PLAN.md`). 21 of 169 carried.


## 261206.010 (r443, amended before the tag) -- r443's owed gate ladder run GREEN, and the optional `0101` artifact's build wiring fixed: it shipped a `libggml-hip` with ten undefined tile-case symbols, so the artifact could not run at all

**No default-tree change; the r443 default tree is still `947a214520b899e70bb085fd06f68257e1643c6f` (tip
`90075cb0a`).**  r443 was released by construction only (no hardware ladder), so it is **untagged**; this entry
closes that debt and amends the one artifact the ladder found broken, which is why the release string stays
`v18-81a22ceb7-r443` rather than opening an r444 for an untagged release.

**The ladder (tree `947a2145`, `~/llama.cpp/build-rocm`, 3x gfx1201 unless stated).**

| arm | verdict |
|---|---|
| coherence reference (none existed at r443) | 4B Q8_0, 3 GPU `-sm tensor`, `--seed 42 --temp 0`, no `-lv`: **100 chars `sha=1c5d32ac537d`** (identical on 1 GPU; the HOP-1 reference from here on) |
| `test-backend-ops -o FLASH_ATTN_EXT` | **PASS `7721/7721`**, no `FAIL`/`NaN` -- includes **771** `q4_1`/`q5_0` cases (F16 staging) and **7** `f8_e4m3` cases |
| `gate-prefill-logits.sh` (canonical) | **PASS** mean KLD `0.000000`, same-top-p `100.000 %` |
| `gate-gqa6-fold.sh` | **PASS** -- RDNA4 refusal proven (census 0 in both arms), text identical, `FLASH_ATTN_EXT` `hsk=256 nr23=[6,1]` `4/4` in both arms, both KLD arms `0.000000` / `100.000 %` |
| `q4_1` / `q5_0` cache staging | **PASS** -- both read `sha=1c5d32ac537d` (the f16 arm's text, as expected for a staged pair) and both log `no FlashAttention MMA kernel compiled for K/V types q4_1-q4_1 / q5_0-q5_0, converting K and V to f16` at `-lv 2` |
| cross-arch text (`fingon` gfx1100, `halo` gfx1151) | **PASS** -- Qwen3.5-9B Q8_0, 1 GPU: gfx1201 / gfx1100 / gfx1151 all **101 chars `sha=aa6691ba9089`** |
| `gate-mixed-kv.sh` (optional `0101`) | **FAIL on the shipped r443 cut, PASS 12/12 after the fix below** |
| `check-shlib-symbols.sh` (default build) | **PASS**, 16/16 libraries resolve |
| GPU-fault journal | clean in every gate window |

**Two tooling corrections the ladder forced, both recorded where they bite.**

1. **A prefill-logit base that predates the `-ch<N>` tag is not found.**  `gate-gqa6-fold.sh` passes
   `--chunks 2`, so `gate-prefill-logits.sh` looks for a `…-ch2-…` base; the 27B `UD-IQ3_S` `kv=q8_0 ub=1` base
   here was recorded 2026-11-29, **before** that tag existed (its `.meta` says `chunks=2`).  Arm C failed for a
   naming reason with arms A/B/D already green.  Fixed as a **records** fix (renamed the base file; **no
   `--record`**, the base is still a previous release's) and the rerun is green.
2. **`scripts/gate-mixed-kv.sh` still named the retired `q5_0`** in its arm-0 pair precondition, its printed
   `EXTRA_CMAKE_FLAGS` example (which also named the retired diagonals `q4_1-q4_1;q5_0-q5_0`, a configure error
   since r443) and its width-purity/text pair list -- so on the r443 artifact it would have refused its own
   supported build and then failed its `q5_0` arms for the wrong reason.  Now `q8_0-q4_0` / `q8_0-q5_1` and
   `q8_0 q5_1 q4_0`; `scripts/README.md` and `MANIFESTS.md` (gate 21's note) carried the same stale list and now
   agree.

**The `0101` defect and its fix (artifact only; no block, no default-tree file).**  The optional-applied build
linked a `libggml-hip` with **ten undefined** `ggml_cuda_flash_attn_ext_tile_case<hs,dv,q8_0,{q4_0,q5_1}>`
symbols, so `test-backend-ops` died with `symbol lookup error` in the gate's **first** arm.  Two independent
causes: (i) the pair's tile TUs were named `fattn-tile-instance-dkq256-dv256-q8_0-<type_v>.cu`, which
`ggml_cuda_fattn_instances()`'s `fattn-tile-instance-<type_K>-<type_V>*` glob **never matches** (so they were
never compiled -- and `common.cmake`'s comment claiming the glob picks them up was false); (ii) they carried head
256 only, while `ggml_cuda_flash_attn_ext_tile_switch_head_size()` instantiates the whole head-size switch for
whatever pair it is called with.  **Nothing caught it**: a shared library may carry undefined symbols, so the tree
linked, `all` built and gate 47 reported PASS.

The fix is the delivery's own per-pair typed-instance form: **one TU per pair**, named
`fattn-tile-instance-q8_0-<type_v>.cu` (the glob form), carrying **every head size the switch names** (12, the
same set and DKQ->DV overrides the diagonal TUs carry), generated by the artifact's own `generate_cu_files.py`.
`fattn-tile.cu`'s mixed arm is unchanged -- it keeps `tile_switch_head_size`, which is now fully satisfied, so a
later widening of the pair needs no edit at the call site.

**Re-cut and verified:** `0101-mixed-kv.patch` sha256 `0551cc12ae57…`, tree alone `88f28be5…`, cumulative with
`0100` `f036207f…`; `scripts/validate-set.sh` **green** (check 8 re-derived both trees, strict apply);
`scripts/gate-optional-build.sh` **PASS** (`2 artifacts, tree f036207ff9…, all target`); `nm -u` on the optional
build **0** undefined tile-case symbols; `scripts/check-shlib-symbols.sh` **green** on that build;
`scripts/gate-mixed-kv.sh` **12/12** (three `FLASH_ATTN_EXT` arms `7709/7709`, `7693/7693`, `7693/7693`; three
width-purity pairs `maxdiff 0`; three 32-token text arms; both refusals; fault scan clean).  This is the first
hardware run the artifact has had since r421.

**Owed, forward-looking:** `TODO` **#442** -- gate 47 builds the optional tree but never *resolves* it, which is
the hole this defect fell through; the fix is a `check-shlib-symbols.sh` run inside `gate-optional-build.sh`,
negative-tested on the r443 cut `f9455b24…`.

## 261206.009 (r443) -- release **v18-81a22ceb7-r443**: the FA instance set is now EXACTLY what the dispatcher can select -- 876 unreachable tile instances and the retired `q4_1` / `q5_0` K/V types

**Default tip `90075cb0a`, default tree `947a214520b899e70bb085fd06f68257e1643c6f`**, base unchanged (`81a22ceb7`,
base tree `b12c13b2`).  Optional artifacts re-cut on the new tree: `0100` sha `f6b3b78869d8` (tree `4ba24a52`) alone,
`0101` sha `ca64a4df77a7` (tree `84b5a417`) alone, cumulative `5e223512` -- and **`0101` is a real change this time**
(below).

**What landed (block `0004`).**  The generator emitted the tile family's whole 9x9 `(type_K, type_V)` product, but
`ggml_cuda_fattn_tile_kv_native_type` requires **both** operands to name the same native type, so a mixed K/V cache
falls to the F16 staging path and **no launcher can ever select a mixed tile pair**: 72 pairs x 12 heads = 864
instances nothing could reach.  The ninth diagonal is dead too -- `ggml_cuda_fattn_tile_type` has no `f8_e4m3` native
arm and no BF16/F16 mapping -- 12 more.  **876 in all, which is exactly the count the re-base guard reports as
unreachable dead weight** (`wip/upstream-rebase-261206/tools/preserve.py`, HOP-0).

The same change retires the **`q4_1` and `q5_0` K/V types**, which is the file-set half of `TODO` #411 (r401 narrowed
the *compiled default* and left the instances in the tree).  Both are measured to be dominated by their neighbours on
both axes (`benchmarks/2026-12-05-kv-type-size-speed-quality.md`: q4_1 by iq4_nl, 11 % more KV for a 34 % higher KLD
at depth; q5_0 by q5_1, smaller, better quality and 2.4 % faster decode at d98304).  Their 32 pairs go from every
family: 32 tile, 32 vec, 672 mma, 32 band.

**811 instance files deleted; block `0004` goes 1876 -> 1121 instance TUs (+21379/-62 -> +12183/-258 lines).**  **No
reachable instance is removed and no surviving instance file changes** -- verified: the regenerated tree differs from
the r442 one only by the deletions and the 7 edited files, so the compiled default is byte-identical by construction.
The only file dropped from the compiled set is the dead `f8_e4m3` tile TU.  `GGML_CUDA_FA_QUANTS` naming a retired
type is now a **configure error that lists the valid set** (7 types), instead of a later "template instance does not
exist"; a `-ctk q4_1` / `-ctv q5_0` **cache** still runs, on the F16 staging path with the existing warning, exactly
as it already did on any build whose list omitted it.  The device-side dequant arms for Q5_0 **stay**: `optional/0101`
instantiates `<Q8_0, Q5_0>` for its mixed arm.

**Build system.**  `ggml/cmake/common.cmake`'s `FA_TYPES` drops to the 7, and the tile-TU requirement is scoped to
the combinations the tile dispatcher can select (`FA_TILE_TYPES`, derived from `FA_TYPES` by the same rule the
generator uses), so a mixed pair no longer needs a tile instance.  `generate_cu_files.py` derives `TILE_TYPES_KV`
from `TYPES_KV` rather than holding a second list, so the generator and the build system cannot drift -- a mismatch
fails loudly at configure (a required TU is missing) or in `preserve.py` (a TU nothing can select).  `docs/build.md`
and `ggml/CMakeLists.txt` now state the retirement.

**`optional/0101` is re-cut and FIXED (two things).**  (1) **`q5_0` is no longer a mixed V type** (the maintainer's
decision): with `q5_0` retired, `GGML_CUDA_FA_Q8_0_Q5_0` no longer exists, so `FATTN_TILE_MIXED_CASE(Q5_0)` could not
compile.  The mixed set is `q8_0` K with `q4_0` or `q5_1` V.  (2) **A pre-existing defect**: the shipped artifact
referenced `SOURCE_FATTN_TILE_MIXED` in its generator loop but never defined it, so `generate_cu_files.py` raised
`NameError` and the artifact could not regenerate its own instance TUs -- and the three
`fattn-tile-instance-dkq256-dv256-q8_0-<tv>.cu` files it needs were never checked in either, so the artifact only
worked if those TUs happened to be present from an older tree.  The template is defined and the two surviving TUs are
part of the cut.

**Chain placement (the `MANIFESTS.md` *Promotion re-cut* mechanics).**  855 units: `0004` 841 (the deletions plus
`ggml/CMakeLists.txt`, `fattn-tile.cuh`, `fattn-vec.cuh`, `fattn-mma-f16.cuh`), `0012` 3 (`generate_cu_files.py`,
`fattn.cu`, `fattn-tile.cu`), `0016` 2 (`common.cmake`, `fattn-rdna.cuh`), `0017` 1 (`docs/build.md`), `0000` 2 and
`0001` 8.  Each file lands at the **earliest rung that accepts it**, which is the documented rule: the tip's text of
`fattn.cu`/`generate_cu_files.py` only exists from `0012` on, and `common.cmake`/`fattn-rdna.cuh` from `0016`.  The
chain reproduces the verified tree **exactly** (`947a2145`).

**Verified:** `scripts/validate-set.sh` **green** -- artifact checksums, fresh-tarball strict apply (tree `947a2145`
== `release.json.tree`), both optional artifacts strict and the cumulative order, Windows portability, the credit
register, `check-rung-file-sets.py` **0 unexplained / 783 explained by a decision row**, block closure, and the rung
parse check.  `patches/FILE-SET-RETIREMENTS.tsv` gains **783 rows** under `v18-81a22ceb7-r442` (one per retired TU).

**Gate 47 PASS:** `scripts/gate-optional-build.sh` built the cumulative optional tree -- `OPTIONAL_BUILD=PASS
(2 artifacts, tree 1f831c3b107492ab1a45fc7e1a3e52dd1ab64f99, all target)`, 278 s -- which is the gate that ships the
`0101` re-cut a build (issue #371's class), and it is the first time `0101` could build at all (the `NameError`).

**Gates still owed -- this release is NOT tagged:** `scripts/gate-prefill-logits.sh` (the FA family), the
`test-backend-ops -o FLASH_ATTN_EXT` matrix, `scripts/gate-gqa6-fold.sh`, `scripts/gate-mixed-kv.sh` on the new
`0101` (its `q5_0` arm is gone, so re-read the gate's arm list), the `q4_1`/`q5_0` **F16-staging** text arm, and the
cross-arch arms on gfx1100 (`ssh fingon`) and gfx1151 (`ssh halo`).  The code change is verified by construction --
no surviving instance file changes -- but "by construction" is not a gate run.

**Operational note.**  `scripts/scratch-tree.sh` configures only when the build dir's cache is ABSENT, so a scratch
build dir created before r443 still pins `q4_1-q4_1;q5_0-q5_0` and now fails the configure with CMake's "unknown
type" (loud, but the provenance is not obvious).  It is annotated there; the fix is to delete the build dir.
`~/bin/build-llama-rocm`'s default list moved to the 7 pairs in the same change (it is not part of this repo).

## 261206.008 -- the 2026-12-06 re-base campaign is OPEN: r442 onto `8e821c729`, 169 commits, by ping-pong ladder (no code change, no release cut)

**Campaign: [`wip/upstream-rebase-261206/`](wip/upstream-rebase-261206/README.md).**  The maintainer snapshotted
the latest upstream into `stew675/llama.cpp`'s `master` on 2026-12-06 (`8e821c729`); this entry opens the ladder
that carries the delivery onto it and records the measurements the plan is built on.  Nothing in `patches/`
changed, nothing was built, and no release was cut.

**The delta, measured.**  `git log --reverse 81a22ceb7..8e821c729` = **169 commits**, 824 files,
**+146 547 / −74 554**.  The delivery touches 2 171 files against the current base, **90** of them are touched
by upstream too, and **92 of the 169 commits** touch at least one.  A wholesale merge (`git merge-tree
97fade180 8e821c729`) conflicts on **29 files only** — 28 content plus the one `modify/delete` on
`ggml/src/ggml-cuda/fusion.cu`, which the delivery deleted in block `0011` when it renamed that code to
`ggml-cuda-try-fuse.cu`.  That is materially better than the r400 climb's 146 colliding files, so the ladder
here is about *attribution and verifiability*, not rescue; it is eleven hops
([`HOP-PLAN.tsv`](wip/upstream-rebase-261206/HOP-PLAN.tsv), carry ranges checked to sum to 169).

**The three risks the maintainer named, and what the campaign does with each.**

1. **`0301` (Qwen4, upstream PR #33626) is now upstream's.** `74e7f4465` is commit #103 of the delta, byte-for-byte
   the PR the block back-ported, and **four more `qwen4exp` commits follow it** (`7dca4a8da`, `a105b1924`,
   `0a069810e`, `db7654fe6`).  So `0301` retires — but it is **not a plain delete**: its two `qwen4exp.cpp`
   adaptations (the dense branch falling through to the MTP head, because the delivery creates the `nextn`
   tensors inside `load_block` where upstream creates them outside; and the
   `std::max<int64_t>(n_expert_used, 1)` guard on `n_ff_exp`) are ported into block `0010` first
   (`DECISIONS.md` D201).  Checked: `conversion/qwen4exp.py` was already byte-identical, and
   `src/llama-vocab.cpp`'s only difference is the delivery's own `_l` local renames — neither is a `0301` delta.
2. **Two MoE caches, one name.** Upstream's `src/llama-moe-cache.cpp` grows a **pipelined direct-I/O read path**
   (`2ed8d0971`, +471 lines) while the delivery's engine is the device-side slab
   (`ggml/src/ggml-cuda/moe-expert-cache.*`, block `0008`).  They stay **two engines** (`D202`, `TRAPS.md` T-62);
   the delivery's only two touches on upstream's file (`llm_split_mode_is_tensor_like` for `0300`'s relaxed
   tensor split, and the `GGML_OP_RESHAPE` `n_used` cross-check from #33133) are re-applied on top.
3. **`qwen4exp` — the delivery's heaviest rewrite (`+2 511 / −394`) against five upstream commits.**  The
   delivery's graph wins by default, but two upstream changes are **adoptions on merit, not conflicts**
   (`D203`): `a105b1924` reshapes the MTP `eh_proj` from `n_tokens` 3-D matmuls of `hc` columns into **one**
   matmul over `hc*n_tokens` (the delivery still passes the 3-D concat at `qwen4exp.cpp:1483`), and
   `0a069810e` normalises the MTP hidden input over the full `hc*n_embd` width (an alignment fix against
   vLLM/SGLang with a reported draft-acceptance gain).  Both owe a measurement before they ship.

**A delivery defect found while sizing the delta (recorded as `TODO` #427).** `111f42974` (#33504) fixes
upstream's short-conv fusion, which "never matched in decode" once the recurrent states became read in place
from the cache — the conv `past` aliases the cell, and the overlap check rejected it.  **The delivery has the
same bug**: `ggml/src/ggml-cuda/ggml-cuda-try-fuse.cu:3153` at `97fade180` reads
`args.run = cur_in_place || Ts <= 8 ? Ts : 1;` with no `past_is_cell`, i.e. the pre-fix form, so the Inkling 2
short-conv fusion is dead in decode here too.  It is an *add*, not a decision, and it is text-blind — the oracle
is the `GGML_CUDA_FUSE_TRACE` / `GGML_CUDA_CONV_DEBUG` census, not a hash (`TRAPS.md` T-60).

**The guard is armed and baselined.** `tools/preserve.py` (carried from the archived 261130 campaign) runs on
this delta: at `81a22ceb7 → 97fade180` the delivery's owned surface is **13 697 FA quant instances, 1 952 added
files, 13 CLI options, 171 `#define`s and 529 environment variables**, exit 0.  It also reports **876 FA tile
instances that are unreachable at every point** — pre-existing dead weight, not a loss, opened as `TODO` #428
for a later decision (they attack the 422-vs-152 HIP TU build cost of `#418`).

**State left behind.**  `~/llama.cpp` has two local branches — `rebase-261206/carry` at `97fade180` (the
delivery tip; the ladder climbs it) and `rebase-261206/up` at `e89795bf7` (HOP-1's upstream anchor) — the
working tree is clean, nothing was pushed, and `origin/master` was only fetched.  **HOP-1 is staged**:
`tools/hop.sh --dry 81a22ceb7..e89795bf7` resolves 21 commits with no refusal.  The next session starts at
[`wip/upstream-rebase-261206/HANDOFF.md`](wip/upstream-rebase-261206/HANDOFF.md) and carries HOP-1; there are
**no open decisions blocking it**.

## 261206.007 (r442) -- release **v18-81a22ceb7-r442**: contributor PR #438 promoted into blocks `0007` / `0012` -- the pipeline's stage-slot events belong to the backend that owns the slot

**Default tip `97fade180`, default tree `8c3e722fa3b52c6e08f4790977624210de7faf90`**, base unchanged (`81a22ceb7`,
base tree `b12c13b2`).  Optional artifacts re-cut on the new tree: `0100` sha `3ede78508bad` (tree `4397f4ff`) alone, `0101` sha `bceb345b65bf` (tree `62aee039`) alone, cumulative `24b15749` -- and `0100` was a REAL reconciliation this time, not an offset
shift (below).

**What landed (contributor PR #438, `@briansp2020`; 2 hunks in `ggml/src/ggml-backend.cpp`, both amendments to
existing blocks).**  The pipeline's ring slots are per BACKEND (`stage_buffer`/`stage_upload`/`stage_wait`) while the
slot INDEX is shared by the graph, so on a `-sm layer` split with an **odd depth** the two devices' backends alternate
a slot.  `sched->pipe_backend[b]` -- the backend of the slot's last *successful* fill, set only after `stage_buffer()`
returns a slot -- therefore named the other device on every second fill, and after a REFUSED fill it still named
whichever device filled last:

1. **`0007` -- the FILL's wait** named that backend, so it bound a cross-device stream event and never ordered
   against its own slot's last reader.  It now waits on `split->backend_id`'s free event (the backend whose slot
   memory the fill is about to write).  Owning line: the `stage_buffer(...)` call is first introduced by this block.
2. **`0012` -- the consumer's FREE record** named it too, while the recording stream is the consuming split's own.
   It now records `split_backend_id`'s.  Owning line: the record's current form (under `sched_pipe_unrepoint`'s
   comment block) is this block's; the hunk refuses at `0000`, where that form does not exist yet, and lands at the
   first rung that accepts it -- reported, never dropped (`MANIFESTS.md` -> *Promotion re-cut*).

Both hunks are one contract: a slot's free event is recorded by its consumer and waited on by its next filler, both
on the backend that owns the slot memory.  One device (one backend) and `-sm tensor` (the pipeline declines for a
backend that stages via `stage_input`) are unchanged, which is why every pre-existing arm stayed green.

**Why the PR was accepted although it could not reproduce its own crash on stock** (it says so, and it is right):
1. **The cross-device WAIT is live on stock r441 with no refusal at all** -- 2 devices `-sm layer`, Qwen3.6-35B-A3B
   UD-Q4_K_M host experts (`-ncmoe 99`, `MOE_EXPERT_CACHE_MIB=2048`), depth 3: 117 staged splits and **9 fills
   waiting on the other device's event** in one prefill (instrumented r441 census).  At an odd depth that is every
   second fill, so the submission's "a cross-device stream wait in the normal case" understates it.
2. **Injecting ONLY the refused-fill condition reproduces the abort on stock r441**: a scratch `h2d_stage_buffer`
   returning NULL on device 1 (no other change) gives `ROCm error: invalid resource handle`, `current device: 1, in
   function ggml_backend_cuda_event_record` -- the reporter's line, at the first long prompt.
3. **Same arm with the fix**: `refused_fills=108 free_records=234 cross_device_record=0 cross_device_wait=0`, no
   fault, text equal to `GGML_SCHED_PIPELINE=0`.
4. **Text-neutral**: one hash on all five arms -- pristine r441 pipeline on/off, r442 pipeline on, r442 + refused
   fill (pipeline on and off): `206 chars sha=4c86f56df048`.
5. The refusal is a **designed** state (the transport region is carved per device when that device's wide view is
   placed, so the pass before the placement refuses by design), not a corner case.

**Not shipped, by the maintainer's decision (2026-12-06): a per-device refusal hook.**  The delivery stays
hook-free, so the gate pins the SHAPE and the TEXT and the abort stays the review's injection.  Recorded in
`INVARIANTS.md` r442 and in the gate's own header so the next session does not re-open it.

**Gates.**  `validate-set.sh` green (tree `8c3e722fa`, 2 optional artifacts, credit, file-sets `0 unexplained / 0
new` -- a promotion must not grow its reading, `check-block-closure` unchanged at the 2 pre-existing block-`0000`
edges); the whole-set `all` build; `check-gen-docs.sh` and `check-shlib-symbols.sh` (21/21) on the r442 tree;
`check-windows-*` (in `validate-set`); **gate 47** `gate-optional-build.sh` **PASS** on cumulative tree `24b15749`
(287 TUs, and the artifact's own check: `LLAMA_PREFILL_LANES` present in the optional build, **0** in the default);
`gate-stage-keepup.sh` **PASS** -- sections A-D unchanged (probe 19.2 / 18.7 GB/s, decline `transport_req 0.00 GiB`,
`work=` 5120 -> 1280 MiB, evictions 3698 -> 188 MiB, one text `bfe4242c6a53`) **plus the new section E** (2 devices,
depth 3: 117 host-weight splits at 3 buffers, one text `df3ab1a2efb8` on/off, no GPU fault); `gate-host-pool.sh` **PASS** (61/61 checks, 13 arms, one text per split -- `83d058e8af9c` on the pool arms, `e8e834bc572a` on the `tsplit` pair -- and the `pinlate` mixture arm at mean KLD `-0.000000` / same-top-p 100.000 %);
`gate-prefill-logits.sh` mean KLD **0.000000** / same-top-p **100.000 %** on the default tree and on the
optional-applied tree, against a base recorded the same day from the r441 build; coherence `1c5d32ac537d` on 2 and
3 devices `-sm tensor` (identical to the r441 build and to the delivery's dense-4B anchor); `check-gpu-faults.sh`
clean.

**The optional `0100` validation the promotion owed.**  `0100-two-lane-prefill` rewrites the very block the fix
edits, and its hunk for that region kept the OLD record line, so the re-cut needed a real two-line reconciliation
(the fixed line plus the artifact's own `sched->pipe_host`/`sched->splits` refactor).  Verified rather than assumed:
the re-cut tree (`4397f4ff`) differs from r441's `0100` tree (`41be250a`) by **exactly the fix's two hunks** and
nothing else; it applies strictly; `validate-set` check 8 re-derives both optional trees and the cumulative one;
gate 47 builds it; and on that build the artifact behaves as its record says -- default path inert on `-sm tensor`
(3 devices 4B Q8_0 text `6541eadb9041` for lanes unset and `=2`, the arm gate naming `n_gpu = 1`), the reachable
layout (`-sm layer -ts 1,1,1 -ot 'blk\.0\.attn_q\.weight=ROCm0' -b 2048 -ub 2048`, 35B-A3B Q8_0) engages
(`two-lane prefill enabled (LLAMA_PREFILL_LANES)`) and reads **one** greedy text `e2dde701fc04` for lanes unset /
`=2` -- the artifact's own recorded anchor -- with prefill 5415 -> 5993 t/s (single runs, no claim), and the
optional-applied tree reads KLD 0.000000 on the default path.

**Credit.**  `CONTRIBUTORS.md` gains a `register` row for `@briansp2020` (PR #438); no block trailer, per the
r383 rule.  The submission's `wip/layer-stage-event-r434/` record moved **whole** to
[`archive/work/layer-stage-event-r434/`](archive/work/layer-stage-event-r434/README.md) with its own PR banner and
the delivery's verification; it is not kept in `wip/` as a stub.  Patch notes: `patches/README.md` blocks `0007`
and `0012`; the class's gate row: `MANIFESTS.md` "Verification per block" + `scripts/README.md`;
`INVARIANTS.md` r442.


## 261206.006 -- `TODO` #403 is CLOSED: the typed-instance port's `q8_0` prefill loss is real, reproduced on a same-day control, and localised to the GENERATED CODE (no code change, no release cut)

**Investigation + records only; `patches/` is untouched, so this owes no release gate and cuts no tag.**  The row was
filed at D104 because the port's 134-shape A/B was not neutral *and* had no same-day control build (`AGENTS.md` rule
13).  Both halves are now settled -- see
[`archive/work/upstream-rebase-261130/Q8-PREFILL-FOLLOWUP.md`](archive/work/upstream-rebase-261130/Q8-PREFILL-FOLLOWUP.md)
and its evidence table `fa134-ab-261206.tsv`.

1. **Same-day control recorded (the row's own first step).**  The pre-port r383 FA structure (`2ab780e9b`) and the
   current release tree (`e2abacd0e` / r441) rebuilt the same day in the one warm source path (`~/llama-scratch`, ROCm
   10.2.0, gfx1201, one R9700), 134-shape `FLASH_ATTN_EXT` perf matrix, runs **alternated A/B x3**.  The control reads
   the campaign's 2026-11-30 baseline back at **124/133 shapes within +-2 %** (8 faster, 1 slower, worst 1.039x), so
   the original single-run baseline could not have invented a 10 % reading, and this box's day-to-day state is worth
   ~+-3-4 % on this matrix.
2. **The loss is real, and narrower than the row's wording.**  Current/pre-port: **49 of 133 shapes >2 % faster**
   (best **0.798x** -- the f16 prefill at hsk 256/128 the S9 read predicted), 66 within +-2 %, **18 >2 % slower** --
   but the 18 split into two classes.  The four hsk 128 `q8_0` `nb` 1/4 "losses" (1.11-1.18x) are **noise**: both arms
   scatter 15-19 % on those 87-116 us ops and a focused rerun reverses the ordering.  The signal is the row's own
   pair, `q8_0` hsk 256 GQA 8 kv 32768, focused and alternating, tight to <1 %: `nb=1024` **14.09 -> 15.24 ms
   (1.082x)**, `nb=2048` **26.89 -> 29.60 ms (1.101x)** -- i.e. the delivery's pre-port form is the fast one there,
   and the slow one on ~50 other shapes.
3. **Localised: it is the generated machine code, not the structure.**  `rocprofv3` on the nb=2048 shape: **same
   kernel instance** (`<256,256,8,8,...>` vs the same template with `(ggml_type)8,(ggml_type)8`), **same grid
   (16384,8)**, same workgroup, **same 256 VGPR**, same LDS, same config row, same `parallel_blocks = 8`, and the port
   spills **less** (432 vs 624 B) -- so occupancy and the row's "one-arm instance" candidate are refuted.  It is not
   the `q8_0` native loader either: `GGML_CUDA_FA_KV_NATIVE=0` keeps the loss (35.17 -> 37.83 ms).  The compute loop's
   source is line-identical apart from the post-D104 staged-prefix select (`n_stage == 0` on every default run), and
   `mma_tile_sizes` / the config row / the `ncols2` rule / the sched-fence structure are identical.  What remains is
   how the typed instantiation is scheduled **at the 256-VGPR cap**: a compiler outcome of the restructure, with no
   knob.  The only fix path is a *tuning* change -- an RDNA4 head-256 prefill-row A/B (r372's RDNA3_0 precedent) --
   which moves the prefill arithmetic and owes the KLD point + greedy text per arch.  Recorded as the re-entry, not
   started.
4. **The dead instance sets are decided NOT to be removed, and the record says why.**  Re-verified today: only the
   **tile** family is dead (`ggml_cuda_fattn_native_ggml_type()` has no `F8_E4M3` case and `FATTN_TILE_CASE(TK)`
   instantiates `<TK,TK>` only), while **mma/vec mixed and `f8_e4m3` pairs are reachable** and stay.  Cost of leaving
   them: **1 TU** at the shipped default and 72 TUs at the dev-only `GGML_CUDA_FA_QUANTS=all`; runtime cost **zero**.
   The change needs a tile-specific define split (the `GGML_CUDA_FA_<TK>_<TV>` defines are shared by all three
   families), and a mistake there degrades *silently* into F16 tile staging -- a release risk bought for seconds of
   build time.  Re-entry: the next touch of the FA instance generator / `ggml_cuda_fattn_instances()`.
5. **`TODO` #403 is retired** (row and section removed; the handle stays permanent in the records that cite it), and
   the campaign ledger's `A159` obligation is discharged in `LEDGER.md`.

## 261206.005 -- release cycle: the ubatch cost guard, the one-build rule for gate 47, and the ordering contract (no release cut)

**Tooling only; no block, no tag.**  r441's cycle took ~2 h of wall clock after the "go", and two of those hours
were avoidable in kind, not in degree:

1. **`gate-prefill-logits.sh` gains a ubatch cost guard.**  A perplexity chunk of `CTX` tokens runs `ceil(CTX/UB)`
   forward passes, so the ub-1 release point at the canonical 40 chunks is **20 480 single-token passes** -- measured
   **8m09s for one record+self-compare arm** (Gemma4-26B-A4B Q8_0, 3 devices `-sm layer`), and it was a *default*.
   Unless `--chunks`/CHUNKS is given explicitly, any `--ub < 8` now scales `CHUNKS` to `UB_PASS_BUDGET` (default
   2048) passes, tags the base `-ch<N>` (so a scaled point can never be compared against a 40-chunk base -- the
   compatibility check compares `chunks` too), and prints the pass count in the header.  Validated: 4B Q8_0
   `--ub 1` now reads `chunks 40 -> 4`, base `…-ub1-ch4…`, 2 048 scored tokens, mean KLD `-0.000001`, 13 s;
   `--chunks 1` and an explicit chunk count are unchanged (`1 chunks x 512 = 512`, 35 s).
2. **`MANIFESTS.md` -> "Release cycle: order, concurrency and cost"** (new): only the DEFAULT tree owes the ladder
   and only once; **gate 47 is one BUILD, never a second ladder** (model-free, own build dir -> run it beside the
   text/mechanism arms, never beside a timing arm); the fork refresh owes the re-cut + `.tree`/`.tip` equality +
   push, with `--build --gates` only when it is the *first* build of that tree; and a 9-step order table with the
   parallelism each step allows.  `AGENTS.md` gets the summary, the gate-47 wording in its optional-artifact row
   ("one BUILD, never a second gate ladder"), and a pointer to the section.

3. **The promotion mechanics are documented and TODO #441 tracks the tool.**  Folding a contribution into the
   blocks was hand-rolled a third time (r437, r440, r441) at ~40 min of mechanics, and two hand runs were wasted on
   it this cycle (a `git apply` whose stale index made `git commit --amend` commit nothing, and a first placement
   rule that put the merged `ssm_beta_alpha` fold's hunks in block `0010` where block `0011`'s patch rewrites them).
   `MANIFESTS.md` -> **Promotion re-cut** now carries the 5-step recipe those three runs converged on (rebase the
   input onto the tip FIRST, split, place by the block that owns the line, `git add -A` + author-date committer,
   verify the tip tree, then re-cut the optional artifacts before the first `validate-set.sh`) with r441's own
   `hunk -> rung` table as the worked example.  A `promote-patch.py` was attempted twice in this session and
   deleted rather than shipped: automatic placement is unsafe for the reason above (a hunk's text can match an
   EARLY rung that a LATER block's patch rewrites), so the tool's useful scope is "take the placement table as
   input, own the mechanics" -- `TODO.md` #441 has that scope and its acceptance test.

4. **Gate evidence is now keyed by the tree, so a release stops re-buying the review.**  The structural waste was
   not any single slow gate: it was that a gate's PASS was a fact about a session, so the cycle re-ran the whole
   ladder on results the assessment had produced an hour earlier.  `scripts/gate-evidence.sh` is the ledger
   (`record --tree <tree> --gate <gate> --verdict PASS --note ...`, `check --tree <tree> --gate ...` for what the
   shipped tree still owes, `show`/`list` for the record); `MANIFESTS.md`'s release-cycle rule 0 makes it the
   entry point ("only the gates `check` reports OWED"), and r441's own rows are recorded against tree
   `d16de8fc…` (13 gates: hc-fusions, gdn-epi, ple-conv, alias-copy, lora-fusion, the beta-multiseq suite, the
   HC op oracles on two arches, shlib, gen-docs, windows, prefill-logits, the optional build and validate-set).
   A re-cut changes the tree hash and owes everything again -- correct, because the tree is the artifact, and the
   ledger's whole point is that the *next* promotion which does not re-cut what those gates measured can cite them.

Recorded so the next cycle can be judged against it: a decode-sized release should be **~35-45 min** on this box
with that order.  The r441 assessment itself (four patches, three model classes, three arches, requants) is a
*review* cost and is not part of the cycle -- but the ub-1 point it ran was, and that is what the guard removes.

## 261206.004 (r441) -- release **v18-81a22ceb7-r441**: contributor PR #437 promoted into blocks `0010` / `0012` / `0011` / `0016` -- four bit-identical Qwen4-35B-A3B decode folds

**Default tip `e2abacd0e`, default tree `d16de8fcad995e9dd44dc0bc9145166848aeaae6`**, base unchanged (`81a22ceb7`,
base tree `b12c13b2`).  Optional artifacts re-cut on the new tree: `0100` sha `56943339…` (tree `41be250a` alone),
`0101` sha `6f40252f…` (tree `b76a1069` alone), cumulative `ad553062` -- pure parent/offset re-cuts, both patches
byte-identical to the r440 cut apart from ids (validate-set check 8, gate 47 builds `ad553062`).

**What landed (contributor PR #437, `@briansp2020`; file-set reconciliation reads 0 unexplained / 8 new).**
1. **`0010`** -- the BF16 `GGML_OP_HC_MIX` arm's low rank-**256** admission (`hc_mix_bf16_up_collapse` /
   `_collapse2` take the mmvf block size as a template value; rank 320 unchanged; `n_embd >= 1024` and
   `hc_dim % 512 == 0` in the graph gate / `supports_op` / launcher) and the **shared-expert gate folded into the
   combine + mix** (`hc_shg_sig` recomputes the gate as the replaced launch's own 256-thread block, with
   `GGML_CUDA_FUSE_HC_SHEXP_GATE` / `GGML_CUDA_HC_SHEXP_LOG`).  The BF16 arm's up kernel joins the r432 census
   (`up=bf16-lowrank256` / `up=bf16-band320`, stand-down `LLAMA_HC_MIX_BF16=0`) -- **this was the PR's one real
   gap**: the rank-256 BF16 admission is invisible in the text and was invisible in the census, i.e. exactly the
   vacuity class the r432 census exists for.
2. **`0012`** -- the PLE conv reads its window from the CONCAT when the conv-state CPY is the only hazard
   (`from_concat`: the tail writer fills the whole concat before the state CPY in graph order, the allocator holds
   it until the conv output), and **decode takes the fold** (`GGML_CUDA_PLE_CONV_MIN_T`, default 1; the old
   `T >= 256` had no correctness reason).  A BF16 conv weight is accepted; `GGML_CUDA_PLE_CONV_FROM_CONCAT=0`
   restores the declining matcher.  Also `qwen4exp.cpp`'s `build_hc_mix` BF16 gate (item 1's model side).
3. **`0011`** -- the **merged `ssm_beta_alpha` gate/beta fold** (`ggml_cuda_gate_beta_merged_try_fuse`: the two
   row halves of qwen4exp's `[K, 2H]` weight through the existing folds, Q8_0 via `ggml_cuda_op_ssm_gate_beta`
   with the merged row count for `small_m`, BF16/F32 via `mul_mat_vec_f` with the new `gb_beta_sig` epilogue;
   `GGML_CUDA_FUSE_GATE_BETA_MERGED`).  **This is a deviation from the agreed mapping**: `0005` was proposed, but
   the mmvq row-scoped picker (`mmvq_rdna3_0_small_m_weight`, `-S` -> `0007`), the include block (`0008`) and the
   `ggml_cuda_try_fuse` dispatcher hook (`0011`) all first exist at `0011`, and placing the fold earlier leaves a
   block whose call has no matching signature.  The whole feature therefore lands in `0011` (the fusion-extension
   layer, i.e. a dispatcher matcher), one coherent commit.
4. **`0016`** -- the two `graph_optimize` alloc-dep registrations (shared-expert gate: inputs alive until the
   combine; merged gate/beta: `y` alive until the SIGMOID).  `graph_optimize`'s fusion alloc-dep loop is first
   introduced in `0016`, which is why the hunks are there rather than with their features.

**Why the layer placement is where it is.**  The r383 re-cut did not keep a feature's parts together: the BF16
launcher + combine kernels are `0010` while `build_hc_mix`'s gate is `0012`; the PLE conv matcher's current shape is
`0012` (not `0007`); the merged fold's machinery is `0011`; the alloc-dep loop is `0016`.  Each hunk was placed in
the block that owns the line it edits (a feature split would leave a block with an unresolved call), then
`check-block-closure.py` re-read (2 pre-existing block-`0000` edges, inside the ratchet, unchanged from r440) and
`check-rung-file-sets.py --old v18-81a22ceb7-r440` read **0 unexplained / 0 loss / 0 moved / 8 new**.

**Gates (final tree; the scratch build IS the shipped content).**  `gate-hc-fusions.sh` **PASS on both hc
classes** (rank-256 Q8_0 3 devices `-sm tensor`: census `lowrank256-rows8` / control `silu-dot-generic`, hard arms
one text `426 05c06ce6270b`; rank-256 all-BF16-hc: census `bf16-lowrank256`, control silent, hard arms
`438 d5131c94c574`, plus the new shared-expert section on both).  `gate-ple-conv.sh` (new, gate 57) **PASS**
(`PLE_CONV_DIRECT` fires, silent on the reference, 3 repeats fused == reference, both switches inert).
`gate-gdn-epi.sh` **PASS** (F32 arm unchanged `22bfcf93c0ab`; new `merged` arm fires
`gate_beta_merged decode/verify q8_0` and is bit-identical at `-ub 2/4/8/512`).  `gate-fusion-alias-copy.sh`,
`gate-lora-fusion.sh`, `test-fusion-gate-beta-multiseq` 77/77, `HC_MIX` 40/40 (gfx1201) / 52/52 (gfx1100),
`HC_COMBINE` 20/20, `HC_COMBINE_MIX` 18/18, `check-shlib-symbols.sh` 24/24, `check-windows-portability.sh`,
`check-windows-paths.sh`, `check-gen-docs.sh`, `gate-optional-build.sh` **PASS** (`ad553062`, all target),
`gate-prefill-logits.sh` canonical point **PASS** (mean KLD `-0.000000` / top-p 100.000 % against a base recorded
from the r440 build), `validate-set.sh` **GREEN**.

**Bit-identity (the claim).**  `llama-perplexity --kl-divergence` at `--ub 1` and `--ub 8` on three classes --
Qwen4-35B-A3B Q8_0 (0002/0003/0004), a rank-256 **all-BF16-hc** requant (0001+0003) and a merged-**BF16-`ssm_beta_alpha`**
requant (0004's BF16 arm) -- reads mean KLD `-0.000000` with each arm's **max exactly equal to that model's own
off-vs-off floor** (0.000065 / 0.000058 / 0.000069).  Text: r440 == default == each kill switch == all-off on short
and ~2K prompts, `draft-mtp n2`, `-sm tensor` and `-sm layer`; PLE-conv arms stable over 3 repeats.  Cross-arch: the
delivery default's text is unmoved -- gfx1100 UD-IQ4_NL `333 fbcf169a7d57` (= the r432 anchor, and the merged fold
fires there on the RDNA3_0 `small_m` path), gfx1151 Q8_0 `331 356f123cd26e` (= the r432 anchor), Flash-Next
GSQ-IQ3_XXS (rank 320) text identical and perf flat.

**Performance (`tg128`, interleaved rounds).**  Qwen4 Q8_0 3x gfx1201 `-sm tensor` **94.97 -> 97.91 t/s (+3.1 %)**;
the all-BF16-hc rank-256 class **76.1 -> 87.0 (+14.3 %)** on 3x gfx1201 and **107.8 -> 134.8 (+25.0 %)** on one
gfx1100 card (`-ncmoe 24`, a Q4_K_M requant) -- against the PR's own +23.2 % for that class; Flash-Next rank 320
flat.  The BF16 classes were measured on **requants of the local Q8_0 file** (`--tensor-type …=bf16`), because no
Qwen4 GGUF in this fleet keeps `hc_*`/`ssm_beta_alpha` off Q8_0 (`INVARIANTS.md` r441 fact 2).

**Records.**  `DIAGNOSTIC.md` §45 (+ the `ENVIRONMENT.md` pointer), `INVARIANTS.md` r441, `MANIFESTS.md` gate 57,
`AGENTS.md`'s gate table, `patches/README.md` blocks `0010`/`0011`/`0012`/`0016`, `CONTRIBUTORS.md` (PR #437,
`register`), the campaign record at `archive/work/qwen4-decode-r434/` (PR banner, contributor's logs kept verbatim;
`wip/` carries no stub), `wip/CAMPAIGNS.md` banner.  New gate: `scripts/gate-ple-conv.sh`; new arms in
`scripts/gate-hc-fusions.sh` (BF16 class + shared-expert section) and `scripts/gate-gdn-epi.sh` (`merged` family).

## 261206.003 (r440) -- release **v18-81a22ceb7-r440**: the issue #440 sizing fixes (record above), folded into the four blocks that own the code, with the optional artifacts re-cut on the new tree

The set is the r439 chain with the fix **amended into the four owning blocks** (`0001`, `0008`, `0012`, `0014`) by
rebasing the four fixup commits onto them -- **default tip `0d2629cb7`, default tree
`91d350c750351502ee5735b09092c3c433f2c0b5`**, which differs from r439's `5ac23338` in exactly the four files of the
fix (`common/common.cpp`, `ggml-cuda-slab.cu`, `ggml-cuda-vmm.h`, `moe-expert-cache.cu`).

**The recorded tip is the FORK's, not the working chain's** (`0d2629cb7`, from `scripts/fork-refresh.sh`; the working
chain in `~/llama.cpp` carries a different commit id for the same tree `91d350c7`, because a rebase re-stamps the
committer dates and `apply-all.sh` pins them from the author dates -- `AGENTS.md`'s four traps, (a)).

**Why amend rather than `recut-chain.py` (measured, and the reason the decision is written down).**  A re-cut re-derives
line ownership for the WHOLE chain, and on this tree it perturbs attribution it did not need to touch: the re-cut chain
read **83** unbalanced rung versions against r439's 76 (a ratchet REGRESSION), moved 130 files/symbols, and needed
seven new decision rows.  The amend path leaves every other block's attribution byte-identical: **76** (no growth, no
new debt), `check-rung-file-sets.py --old v18-81a22ceb7-r439` reads **0 unexplained / 0 moved / 1 new** (the new
`getenv("GGML_CUDA_SLAB_RESERVE_MIB")` read in the message), and the 7 rows the re-cut attempt needed were removed
again rather than shipped as a record of churn that did not happen.  `recut-chain.py` is still the right tool when the
CHAIN is what needs repairing (r439); for folding a fix into blocks that already exist on a chain whose attribution is
already clean, an amend-and-rebase keeps the delivery's diff honest.

`optional/` re-cut against the new default tree: `0100` tree `26140375` (sha256 `e98324c83b5c57c4...`), `0101`
tree `28161388` (sha256 `861400def4c93707...`), cumulative `8f0f8cef`; **gate 47 PASS** (`all` target, 2 artifacts,
tree `8f0f8cef`).  Neither artifact touches a file of the fix.

**Published.**  Tag `v18-81a22ceb7-r440` on `c1a73e4f`; the GitHub Release carries `rdna-boosts-all.patch`,
`patches.tar.gz`, `release.json` and `SHA256SUMS` (re-cut once: the first draft was built from the tag that still
named the working chain's tip, so the tag was re-pushed with `.tip` = the fork's).  `scripts/fork-refresh.sh --build
--gates --push` on a fresh clone of the fork: **`rdna-boosts` re-cut, tree `91d350c7` matches, build OK,
`check-shlib-symbols.sh` OK (16/16 libs), pushed `0d2629cb7`**.  `scripts/build-containers.sh --verify-only`: **all 6
tags for r440 resolve and every moving tag carries this release** (`full-rocm-10.2` `sha256:c3d0412725d3`).
`scripts/validate-set.sh` green on the applied tree `91d350c7` (20 default + 2 optional, 76 unbalanced rung
versions, `0 unexplained` vs r439).

## 261206.002 (r440) -- issue #440 fixed: an embedded MTP head's draft reserve is DERIVED (not the flat 3584 MiB), the slab's fit failure prints the ladder, and the transport region YIELDS to the expert cache

**The report.**  `icocoon` on a 24 GiB RX 7900 XTX / 32 GiB RAM / Windows box, Qwen4-35B-A3B `UD-Q4_K_XL`, MTP n2:
decode 85.6 -> 37-49 t/s, and the log showed the slab declining plus `moe_cache_disable_streaming` without ever
connecting them.  Their ask was one clause in the log; the measurement underneath it was three defects.

**Reproduced on the same card class** (this box's device 0 is an RX 7900 XTX, gfx1100, 24 560 MiB, and the free-VRAM
numbers land within a few hundred MiB of their log), on the r439 tree with Qwen4-35B-A3B `UD-Q4_K_M` and
`-ncmoe N -c 32768 -ctk q8_0 -ctv q8_0 -fa on -b 2048 -ub 512`, MTP n2 where named.  Their arm B is exactly
reproduced: `-ncmoe 5` + MTP printed `keeping the flat 3584 MiB draft reserve (no draft GGUF ...)` and then
`the movable-boundary slab was armed ... but could not be created`.

**The three defects, and what each cost.**

| # | defect | measurement |
|---|---|---|
| 1 | `common_draft_reserve_derive` required an ACTIVE `--spec-draft-kv-window` before deriving, so a window-less **embedded MTP head** kept the flat 3584 MiB constant -- which is the FIELD draft's footprint and includes **2 647 MiB of a separate draft's WEIGHTS** that an embedded head does not have (it runs the target's) | aux 3584 -> 1068 MiB, arena **3 042.8 -> 5 545.3 MiB** (41.8 -> 76.2 % residency), decode **102.9 -> 113.0 t/s (+9.8 %)**, prefill **1 231 -> 1 383 t/s (+12.4 %)**, text identical (`1fd947851197`) |
| 2 | the decline named `GGML_CUDA_SLAB_RESERVE_MIB` -- the ladder's shape, not its terms -- so the binding term (another feature's reserve) was invisible | the message now prints free / reserve (headroom + draft/aux) / work / floor / transport and the `MIN_ARENA_MIB` value that would have fitted; on the reporter's own arithmetic that is `1019`, the number they offered to measure |
| 3 | the **transport region** (the prefill staging ring) was a term in the fit test, so on a card with no room for both it took the whole expert cache | `-ncmoe 4`: slab DECLINED (STREAMING, 73.4 t/s) -> region yielded, **arena 2 212.9 MiB / 98.4 % residency / 96.7 t/s (+32 %)**, same text.  This is the reporter's `GGML_SCHED_STAGE=0` work-around on issue #117, now the default trade |

**Also fixed while in there (the maintainer's own annoyance):** the priming sizing leaves the part of the reserve the
model did not need unmapped for the whole run (r74: `slab_extend` before the first wide prefill's graph exists is the
`hipGraphInstantiate` abort), and nothing said so -- which is what made `MOE_EXPERT_CACHE_SIZE_AT_PRIME=0` read as
mandatory.  It now logs the withheld size with the knob that reclaims it.  After (1) the withheld amount is ~1 GiB
rather than ~3.4 GiB: 5 545.3 -> 6 483.8 MiB of arena and 112.5 -> 117.4 t/s (+4 %) at `-ncmoe 14`, i.e. the knob is
a real trade now, not a workaround for a double charge.

**A/B method, worth re-using:** the pre-change arms were reproduced on the SAME binary with
`MOE_EXPERT_CACHE_AUX_RESERVE_MIB=3584` (an explicit override of exactly the old flat constant), so no second build
was needed and ccache/absolute-path effects cannot enter the comparison.  Every arm, including the streaming one,
produced the identical greedy text.

**Blocks:** `0014` (the draft reserve), `0012` (the slab's fit test and the transport yield), `0008` (the priming
notice), `0001` (the `ggml_cuda_slab_reclaimable` declaration).  No new block, no renumbering.
`INVARIANTS.md` r440, `ENVIRONMENT.md` §1.3.1, `DIAGNOSTIC.md` §1.3, `COMMUNITY-CONFIG.md` (the new
"speculator on a host-expert config" section), `CONTRIBUTORS.md` (@icocoon, register).

**Verification.**  Same-seed greedy text `1fd947851197` (128 tokens, Qwen4-35B-A3B UD-Q4_K_M) on every arm: the
derived-reserve default, the flat-reserve control, the priming/deferred pair, the transport yield, `GGML_SCHED_STAGE=0`
and the STREAMING arm -- so the slab/no-slab and transport on/off paths are text-identical.
`scripts/gate-host-pool.sh --no-faults` (13 arms, Flash-Next GSQ IQ3_XXS, `-ncmoe 48`, the tensor-split arms on
`-sm tensor`) **PASSED** with every arm on `de61b9b1bed7`.

**One instrument fix, found while cutting it.**

1. `scripts/recut-chain.py` validated `--out-repo` at the point the chain is MATERIALISED, i.e. after its ~7 minutes
   of blame and repair: a missing `git init` (or a dirty worktree, or a clone without the base) failed seven minutes
   in.  It is now validated in `main()` before the scan (measured: 44 ms to the same error), and `--help` says the
   repo must exist, be clean and carry the base.
   (The same session also learned something worth keeping: on a chain whose attribution is already clean, a re-cut
   costs more than it buys.  See 261206.003.)

## 261206.001 (r439) -- TODO #422 is closed: the block-rung repair is APPLIED (option (b)), the shipped set reads 76 unparseable rung versions instead of 422, and the tip tree is byte-identical to r438's

**The decision and what it cost.**  The maintainer chose option (b) at r438's close: apply the repair and accept the
file-set churn.  The repair re-attributes ownership of individual lines between blocks, so a block no longer carries
exactly the lines it carried in r438 -- but **the delivery's content does not move an inch**: the re-cut chain's last
rung is byte-identical to the input tip (tree `5ac23338dd11fdef48c7867999fb1c7ae661235a`, asserted twice: by
`recut-chain.py`'s end-to-end check and by `apply-all.sh` on a fresh checkout).  Everything below is about *which block
introduces a line*, never *what the set contains*.

**The measurement.**

| instrument | r438 | r439 |
|---|---|---|
| `scripts/check-block-syntax.py` (validate-set check 13, the gate) | **422** | **76** |
| `recut-chain.py`'s own scan (its oracle: C-family files, its own lexer) | 422 | 53 |
| `check-block-closure.py` (inversions: an earlier block using a later block's symbol) | 0 | **2** (ratchet 32) |
| tip tree | `5ac23338` | `5ac23338` |

The two syntax numbers differ because the tool's lexer and the gate's lexer disagree about 9 C-family files (they
`bracket_map` differently on raw strings / digit separators); the tool therefore EXCLUDES them and the gate counts
their rungs.  **The gate's 76 is the number of record** and the ratchet; the tool's 53 is its own floor and is
quoted here only to say the two instruments are not the same one.  The residual class is named: a construct the
delivery REPLACES (a base opener deleted at one block, its substitute added at another, the closer surviving
unchanged) whose pieces are not bracket-paired in either file, plus the 9 lexer-disagreement files and 4
preprocessor-conditional false positives the gate lists as EXCLUDED.

**The repair, as shipped** (`scripts/recut-chain.py`; the rules are ordered as the tool runs them):

| rule | what it does |
|---|---|
| R1-R4 (r438) | atomic replacement, structural closure, targeted pair repair, deletion-pair closure |
| **R7 pair atomicity** | every bracket pair's two ENDS carry the same block, merged with union-find because a `} else {` line closes one pair and opens the next.  This is the pass that makes a rung *provably* balanced: with both ends present or both absent, the running depth is just "open pairs whose closer is not reached yet".  A component spanning more than one construct (`RECUT_GROUP_SPAN`, default 400 lines) is a bracket CHAIN, not a construct, and is left to the oracle -- without that cap a file's whole body falls into one component and the file lands in the last block that touched it |
| **R9 removal atomicity** | a base construct the delivery removes disappears at ONE rung (the last block that touches it), so no rung in between holds the tail of a construct whose head is gone -- the metres-deep dangling the `fattn-*`/`mmvq` rungs showed |
| **R8 replacement atomicity** | a deletion and the substitution of the line it replaced take one block, found through the diff's EQUAL-region correspondence (`Entry.match`) |
| **R6 construct closure** | last resort: the enclosing top-level construct is brought to / deferred to the rung where it is complete |
| **R2(c) symbol deferral** | a line arrives with the block that defines the symbols it uses -- the r383 methodology's rule, driven by `check-block-closure.py`'s own findings (`RECUT_DEFER_TSV`).  This is what took the inversions from **41 to 2** |
| the oracle (R5) | per-file greedy over bracket-sign-filtered candidates, accepted only on a strict decrease of the file's unbalanced-rung count (`RECUT_STRICT=1`; the default also allows an equal-count move into an unseen state, which wanders further for no gain) |

**Tool defects found and fixed while applying it** (all in the tool, none in the delivery): the oracle's first cut
was O(n^2) per violation and never finished on a 7000-line file (it now ranks candidates by bracket sign and line
distance and is capped); `show()` decoded blobs in Python text mode, so a captured log with bare-CR line endings read
253 lines to `blame`'s 11; an EMPTY file has zero lines, not one (the re-cut deleted `.gitmodules`, `py.typed` and two
more before that was fixed); and **a non-C text file must be owned per LINE, not byte-copied whole at its first
rung** -- the byte-copy is what pulled the generated `tools/*/README.md` into block `0000` and produced 29 of the
original 41 closure inversions.  A file is byte-copied now only if it is BINARY; the bracket oracle still applies
only to the C family (markdown tables and CMake lists are not nesting).

**The cost, recorded.**  `patches/FILE-SET-RETIREMENTS.tsv` gains **124 decision rows** for the r438 -> r439
transition (122 `file` + 2 `env`): 122 files whose lines moved from the block that carried them to the block that
owns the completed construct, and 2 env names (`LLAMA_RS_REPLAY`, `LLAMA_SHARE_SLOT_REV`) whose r438 block `0012`
added-then-a-later-block-removed read the re-cut collapses into neither.  `patches/BLOCK-CLOSURE-ALLOW.tsv` stays
EMPTY: the 2 surviving inversions are within the ratchet (32) and the r383 register's own rule says a row is for a
DELIBERATE edge, which these are not -- the next cut drives them to 0.  The syntax ratchet in
`scripts/check-block-syntax.py` is lowered `422 -> 76`.

**Gates.**  `scripts/validate-set.sh` green (checksums, strict apply on a fresh tarball, block-syntax 76, file-set 0
unexplained, closure 2 <= 32, credit, system-symbol closure, tree hygiene); the `all` build at the tip
(`~/bin/build-llama-rocm`); `scripts/check-shlib-symbols.sh` 16/16 libraries with every symbol resolved;
`scripts/check-offline-tests.sh` over the 154-model CPU test build -- the only failures are `test-quant-type-selection`
(`TODO` #414) and the four environment-exempt tests, and `test-llama-context` reads **0 failed of 154** (152 passed, 2
skipped); a same-seed greedy arm on Qwen3.5-4B Q8_0; `scripts/check-gpu-faults.sh` clean on both the journal window
and the run log.  Because the optional artifacts were re-cut, the **gate-47** arm ran too
(`scripts/gate-optional-build.sh`, a fresh `--path` because the shared scratch worktree carried another session's
leftover edits): the cumulative optional tree `08d083df` builds the `all` target -- `OPTIONAL_BUILD=PASS`.  `gate-prefill-logits.sh` is **not owed**: the tip tree is byte-identical, so no kernel or graph
content moved -- the re-cut changes the patch text, never the built artifact.

**What changed:** `patches/` (all 20 re-exported from a fresh canonical chain, `.tip` `5d8bba0a4`), `rdna-boosts-all.patch`,
`optional/` (both re-cut against the new default tip; their trees are unchanged: `bf7a5ada` / `e5247558`, all-tree
`08d083df`), `release.json` (`v18-81a22ceb7-r439`), `scripts/recut-chain.py` (the five rules above, the diagnostic
modes and the fixes), `scripts/check-block-syntax.py` (ratchet 76), `patches/FILE-SET-RETIREMENTS.tsv` (124 rows),
`patches/README.md` (the r439 note), `INVARIANTS.md` r439, `TODO.md` (#422 retired), `scripts/README.md`, and this entry.  `wip/block-rung-closure/` is
DELETED -- the campaign is finished and the rule is that a finished campaign leaves no stub: the tool is the
deliverable and it lives in `scripts/recut-chain.py`, with its rules in its own `--help` header.

---

---

## Archive index — days before today

| day | entries | ids | file |
|---:|---:|---|---|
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
