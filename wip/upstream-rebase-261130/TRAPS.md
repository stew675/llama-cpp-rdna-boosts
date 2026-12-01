# TRAPS — carried forward from the abandoned campaign, plus the measured facts

**Read this before the first merge.**  Everything here was paid for once.  The abandoned campaign
(`wip/upstream-rebase-261129/`) was **wrong about its method** and is not climbed again — but its *scars* are
real and are reproduced here so they are not re-earned.  Where a fact was measured, the measurement is named;
re-deriving it is not caution, it is waste.

The rule: **a trap that has bitten twice is recorded here, not in a session's memory.**

---

## Part 1 — merge mechanics (all have bitten)

**T-1 · The archetype conflict: upstream adds a row, the delivery keeps its own table.**
`e3c3f666a` (upstream commit #2) adds `MMVQ_PARAMETERS_RDNA1` to upstream's `mmvq_parameter_table_id` enum and
a `get_vdr_mmvq()` table in `mmvq.cu`; the delivery replaced both with `mmvq-rdna.cuh`.  The resolution is
**not** "take upstream's table": it is *add upstream's RDNA1 row to the delivery's table*.  Expect 30-40 of
these in phase A.  They are mechanical, they take two minutes each, and getting the direction wrong here is
how the campaign drifts.

**T-2 · `git merge-file` silently drops whole definitions.**  The abandoned campaign's R08 lost three delivery
helper *definitions* (`ggml_cuda_should_fuse_mul_q8_1`, `ggml_cuda_find_mul_q8_1_matmul`,
`ggml_cuda_topk_moe_fusion_disabled`) whose call sites survived — it builds green by luck or fails at link.
**After every text-level merge, grep every relocated symbol back in by name.**  `preserve.py` catches a lost
*name*; it cannot catch a lost *body* under a surviving name.

**T-3 · An auto-merged hunk can be semantically wrong, and the build cannot see it.**  Two of the abandoned
campaign's five R05 defects compiled fine and produced wrong numbers.  Named instances: `n_rs_batch`/`n_pend`
(R03), `need_f16` on a BF16 instance (R04), `gqa_ratio_eff`/pointer arithmetic (R05), a `return;` in a `bool`
function (R06), a `T_y`-typed `src1` reaching an F32-only kernel and a `warp_reduce_sum` lane-0 flag (R07).
**Read every hunk in every file both sides touched**, even the ones git resolved by itself.

**T-4 · Signature drift is where the silent bugs live.**  Parameter order, a `bool` return becoming `void`, a
`static` becoming shared, the same default argument in two declarations, a `const void *` where the delivery
wanted `const float *`.  (`src1_d` is just `(const float *) src1->data` — prefer the tensor when the new API
takes `const void *`.)

**T-5 · `git merge --abort` after staging a resolution does not do what you think.**  Abort is safe *before*
you `git add` a resolution; after, use `git reset --hard <tip>`.  And `git merge --no-commit` leaves no
sequencer state, so the abort refuses.  The abandoned campaign's `~/llama.cpp` was found with **10 unmerged
paths, an empty `.git/MERGE_HEAD` and a cherry-pick in progress** — an abandoned mid-flight resolution.
**Never leave a merge half-resolved.**

**T-6 · Positional struct initialisers shift** when upstream inserts a field mid-struct.  **Append, always**,
and re-read every positional initialiser in the files you touched.

**T-7 · A `#define` nobody owns** (`GGML_SCHED_STAGE_SLOTS`) compiles only because a comment says "8".  Grep
the name; if it is defined nowhere, that is a dropped definition (T-2), not a default.

**T-8 · `generate_cu_files.py` is manual and its output is committed.**  Run it **from**
`ggml/src/ggml-cuda/template-instances/`; only the intended instance files may appear in `git status`.  25 of
the 146 shared files are instances — never hand-merge one.

**T-9 · The FA_QUANTS CMake cache does not follow `ggml/CMakeLists.txt`.**  `GGML_CUDA_FA_QUANTS` is a
`CACHE STRING`, so an existing `build-rocm` keeps the old list.  If an instance looks "missing", check
`build-rocm/CMakeCache.txt` before the source.

**T-10 · A gate can be VACUOUS and read green.**  If the arm a gate tests belongs to a later block, the gate
proves nothing.  `fused=0 declined=0`, `error: invalid argument: --host-experts`, an absent census line — all
**VACUOUS**, never "pass".  Every delivery arm must be shown to **fire**, not merely to compile.

**T-11 · The `--version` stamp is the HEAD at build time.**  Build *after* the commit/`--continue`, not during.

**T-12 · GPU faults drop `gpucore.*.gpu` (~240 MB) in the cwd.**  `git status --short` before `git add -A`.

**T-13 · A pristine (no-delivery) upstream build may hang on its first GPU compute** on this ROCm line: the
VMM/address-reserve path, which the delivery's block 0001 reverts.  A pristine oracle build therefore needs
`-DGGML_HIP_NO_VMM=ON`.  Do not use one of the delivery binaries as the "upstream" side of an A/B.

---

## Part 2 — harness traps (repeat offenders)

**T-20 · `-lv` is chosen by the arm.**  Text/hash arms take **no `-lv`** (the same stream carries the text);
census/mechanism arms take **`-lv 4`**.  **`-lv 3` is the trap** — it corrupts the hash *and* still hides the
ggml censuses, because `LLAMA_LOG_INFO` maps to `LOG_LEVEL_TRACE`.

**T-21 · Pin `HIP_VISIBLE_DEVICES`.**  The 9950X3D's iGPU is enumerated as a HIP device; the delivery builds
gfx1201 only, so an unpinned multi-device arm aborts at load with `ROCm error: invalid kernel file` — which
looks exactly like a defect in the change under test.  `0` / `0,1` / `0,1,2`.

**T-22 · Large artifacts never go in `/tmp`** (tmpfs, 46 GiB shared with the model page cache).  KLD bases
live in `~/.cache/rdna-boosts/gates`.

**T-23 · A fresh-process comparison needs `ROCBLAS_USE_HIPBLASLT=0`** on that run only (§44: the per-start
solution lottery), and a MoE A/B needs the residency prior pinned (`MOE_EXPERT_HEATMAP=load`), because
residency selects the kernel set and the sets are not bit-identical.

**T-24 · Never benchmark in parallel; size `-t 8`** so the GPU IRQ cores stay free.

**T-25 · `test-backend-ops` modes:** default = correctness, `perf` = timing, `support` = probes.  `-o <op>`,
`-p <regex>` matched against the case's `vars()` string.

**T-26 · Greedy text is a per-device-count reference** on a tensor split.  Cross-device-count text is *not* a
purity gate on the MoE tensor split (`INVARIANTS.md`); judge a build change within one device count.

---

**T-46 · A graph/state hop's regression is invisible to every kernel switch -- bisect by REBUILD, and take the
exclusions seriously (measured 2026-11-30 at `A219`).**  Upstream's in-place recurrent-state read turned the 35B-A3B
GDN-hybrid greedy text from `627b2ebd7792` into degenerate output, and *five* plausible mechanisms were wrong:
`GGML_CUDA_GDN_CHUNKED=0`, `GGML_CUDA_GDN_CHUNKED_BF16=0`, `LLAMA_RS_REPLAY=1` and `GGML_CUDA_DISABLE_GDN_CPY=1`
all read the same wrong text (those switches reach *kernels*; the defect lives in graph shape and graph reuse), and
forcing `in_place = false` does not restore it either -- it ABORTS, because `from_cache && !in_place` is a path that
never existed before the hop, and the pre-hop reader never saw the cache at all.  Two rules: **(1)** bisect a text
move by *rebuilding* the previous carry (`git checkout --detach <prev> && ~/bin/build-llama-rocm`, ~10 min) before
believing any switch; **(2)** when a switch-based exclusion fails, write it into the decision entry -- the next
session must not re-run it.  A corollary for the merge itself: an upstream hop that adds a `can_reuse` condition is
a *runtime* change to the delivery's graph-reuse decisions even when every kernel is untouched, so read the five
`can_reuse` bodies as part of the resolution, not as incidental context.

**T-46's postscript (session 8, `A219` LANDED).**  The localiser was not a switch at all but a **1-bit selector on the
graph builder** (`build_rs`: 0 = the pre-hop gathered reader, 1 = `from_cache` + move cpy, 2 = the new default), then
the same idea one level down: *which state tensor* is read in place (the conv state `cache_r_l*` breaks, the ssm state
`cache_s_l*` does not) and *which fusion* is enabled (`GGML_CUDA_DISABLE_CONV_FUSION=1` fixed it,
`GGML_CUDA_DISABLE_SSM_PRESCAN=1` / `_SSM_CONV_IN=1` / `GGML_CUDA_FUSE_CPY_BATCH=0` did not).  Check an arm's control
before believing its result: the alleged "restore the pre-hop reader" that still moved the text had left
`state_copy = inp->s_copy_rows` in place, which is zero-length while `rs_in_place` is true, so it read a 0-row gather
and could never have passed.  The mechanism was a **half-folded** conv (the `CONCAT` folded, the snapshot `CPY` not),
i.e. a fold's ELIGIBILITY -- which is exactly why no kernel switch could see it.  `INVARIANTS.md` `r385` (hop 3)
carries the rule.

**T-47 · Upstream can change what a `src[]` SLOT MEANS, and every delivery matcher that reads it is then wrong
(measured 2026-11-30 at `A221`).**  `a38695013` moved the weight scale onto the matmul operand, so `src[2]` on a dense
`MUL_MAT` is now the **weight scale** while on `MUL_MAT_ID` it is still **ids** (`ggml_get_src_scale()` is `src[2+i]`
dense / `src[3+i]` id).  Nine delivery sites read `up->src[2]` as ids; the first symptom was an
`ids->type == I32` abort inside the fusion dispatcher on upstream's own new `MUL_MAT_FUSION` rows, which is what a
`src[]`-slot change looks like: **not a compile error and not a text move** -- an assert on a shape this box's models
never build.  Two rules: **(1)** when a hop adds or re-orders an operand, grep the whole tree for the slot it moved into
(`src[2]`, `src[3]`) and classify every reader before believing a green build; **(2)** a delivery *fold* that does not
thread the new operand must DECLINE rather than run without it -- `ggml_cuda_mm_scaled()` is that predicate here, and it
is why `MUL_MAT_FUSION` went 108 failures -> 1614/1614 with no number moving on an unscaled model.

**T-47's postscript.**  `scripts/check-shlib-symbols.sh` earned its keep twice in this campaign (`A221`'s
`ggml_cuda_should_fuse_mul_mat_q` signature change: the build and the whole set "succeeded" while `libggml-hip.so`
carried an undefined symbol and every consumer's link would have failed).  **A green build is not a green link**: run it
after any change to a signature that is declared in a header and called from another TU.

## Part 3 — MEASURED MECHANISM FACTS (do not re-derive, do not trade away)

These were paid for at op level.  They bind the direction question in `PROCEDURE.md` §0: a resolution that
undoes one of these is a *replacement*, whatever it looks like.

**T-30 · The FA row-list loader is TWO instantiations, and that is worth up to 8×.**  The delivery's
`fattn-mma-f16.cuh` carries its K/V tile loader twice: the dense arm inline and select-free, and the `kv_rows`
row-list arm as a `__noinline__` device function — the delivery's own comment: *"`__noinline__` on purpose …
letting the compiler inline BOTH specialisations into one loop costs 16 B/thread of scratch and 25 % of the
kernel"* (`TODO` #302).  Replacing both with one implementation plus an unconditional `indices ? indices[k] : k`
is **correct and looks free** — it is not: a data-dependent row index stops the addressing being affine and
the compiler gives up the `ggml_cuda_unroll<6>` load ladder.  Measured op-level on gfx1201, 134-shape
`FLASH_ATTN_EXT` matrix: **38 shapes faster with the delivery structure**, best **8.0×** (hsk 128, GQA 4,
kv 65536, nb 4096, f16: 1560 → 196 ms), q8_0 deep prefill **2.15×**, f16 pp4096 **1.33×**, every decode shape
unchanged.  **The gate ladder did not see it**: same text, FA correctness matrix, prefill-KLD and `llama-bench
pp2048` (−0.6 %, noise).  Source: `wip/upstream-rebase-261129/RUNGS.md` §R05.8, `INVARIANTS.md` r383.

**T-31 · `gqa_ratio_eff` ≠ `ncols2` in the four mma-vs-tile thresholds.**  They differ for GQA 5/6/7/12/20
(`ncols2` is the box — 8 for GQA 5 — where `gqa_ratio_eff` is the largest power of two dividing the ratio,
i.e. 1).  Substituting upstream's `ncols2` measured **neutral** (median 1.000, 122/134 within ±2 %), so the
delivery's form stays — "nothing measurable argued for the deviation" is the rule, in both directions.

**T-32 · Native BF16 K/V *and* native BF16 arithmetic are both required.**  Block 0004 adds a native-BF16
tile/MMA path and the `v_dot2_f32_bf16` path; upstream's typed-instance mechanism implements **f16 only**
(`generate_cu_files.py`: `TYPES_KV_TILE_MMA = ["GGML_TYPE_F16"]`).  Upstream building the *mechanism* is not
subsumption of the *path*.  A BF16 KV cache without the native math arm is a correctness/precision
regression, not a simplification.

**T-33 · A BF16 `src1` reaching a kernel that reads `const float *` computes garbage, silently.**  The
delivery's GLU/swiglu quantizers and the `vb` kernel are F32-only.  Guards go in as predicates **and**
asserts (`GGML_ASSERT(!swiglu || src1->type == GGML_TYPE_F32)`, `std::is_same_v<T_y, float>`), and the fusion
predicate must refuse BF16 for those arms.  Upstream's `09c141064` (BF16 src1) is exactly the commit that
makes this reachable.

**T-34 · `GGML_MAX_SRC` is 11, and the delivery's derived kq mask owns `src[8..10]`.**  Upstream's indexed-bias
work also wants `src[6..8]`; the split was decided at R05 (bump to 11, derived form at the top).  Any
resolution that takes upstream's bias slot layout wholesale collides with the delivery's mask.

**T-35 · The padded GQA-6 fold is an INSTANTIATION, not a copy.**  Block 0004's fold (`fattn-tile-gqa6-fold.cuh`,
`ncols2 = 8`) must stay a separate instantiation; folding it into the copy is the T-30 class of loss.  It is
RDNA3_0-only, so it **cannot be validated on this box** — `gate-gqa6-fold.sh` on gfx1201 proves only the
*refusal*.  That is OWED, not passed.

**T-36 · The mma instance structure is one untyped TU per shape with a runtime type-pair dispatch.**  Upstream
`94a1e4b72` instantiates per (K,V) type pair.  The delivery's structure was chosen deliberately; keep it and
add the quantized/BF16 pairs as *dispatch targets*, do not explode the TU count.  (`TODO` #396 keeps the
per-rows kernel-instantiation question alive after the release.)

**T-37 · A BF16 `q_global` tile-prefill path is unreachable on RDNA2 by construction** — the guard is kept as
an invariant; do not "fix" it into reach.

**T-38 · The IQ3_S MMB dense prefill abort (B1) is a known, accepted, hoisted defect** (`TODO` #397), not a
re-base regression.  It surfaces whenever a UD-quant shape reaches the MMB dense path; the abandoned campaign
worked around it with `GGML_CUDA_MMB=0`.  Do not chase it inside a hop.

**T-39 · The width probe FAIL and the two "premise was false" findings.**  (a) The abandoned campaign's R06/R07
width probe stayed FAIL through two rungs and was **not** owned by the block it was blamed on — do not assume a
red probe is the current hop's.  (b) Two `DECISIONS.md` premises there were simply wrong (D10's "pre-MROPE
only", and "upstream's `add_alloc_deps` is a superset"); **verify a decision's premise against the tree before
acting on it.**

---

## Part 4 — the traps this campaign adds (found 2026-11-30 while scoping)

**T-40 · 148 of 269 upstream commits collide, and 25 of the shared files are generated FA instances.**  Do not
size the work off the commit count, and do not hand-merge an instance (`T-8`).

**T-41 · Upstream *split* `ggml-cuda.cu`** (199 insertions vs **2 379** deletions in the shared file set).
Every delivery seam that lives in `ggml-cuda.cu` (the dispatcher, the launch sites, the fusion entry) has to be
**re-homed**, not re-written — and a re-home that quietly changes the call order is a placement change
(`T-30`'s class, invisible to every gate).

**T-42 · The snapshot is a moving target.**  `master` was ff'd to `81a22ceb7` on 2026-11-30; the abandoned
campaign laddered at `db1165480`, which is 22 commits behind it — so **none of its rung numbers are a valid
comparison for this campaign** and three of those 22 commits are real collisions (SCOPE §4).  Pin the snapshot;
if it moves, re-run `scope.sh` before touching a conflict.

**T-43 · `preserve.py`'s `--after <upstream>` must be the LADDER POSITION, never `master`'s tip.**  The script's
model is "carry == upstream-at-that-commit + the delivery", so the pair has to be the commit the carry tree is
actually based on (`--after c94333133 2ab780e9b`), not the campaign's pinned snapshot tip (`--after 81a22ceb7 …`).
Measured 2026-11-30 at `A158`: with the tip, the diff pairs the delivery's own instance files with upstream's
**not-yet-carried** typed ones, git reports them as renames, and `--diff-filter=A` + `parts[1]` reads them as four
phantom "files the delivery adds" losses (plus two env names whose `getenv` lines realign), i.e. a **FAIL on a clean
hop**.  With the ladder position the same tree reads **0 lost**.  A `LOST` line is still a stop — but check the
`--after` upstream before acting on it.

**T-44 · `preserve.py`'s pairing can report PHANTOM losses after a big upstream MOVE.**  Measured 2026-11-30 at
`A185`: upstream's *CUDA: move the fusion code out of ggml-cuda.cu* moved ~2400 lines between files, and under the
correct pairing (`--after b671865c7 <carry>`) two environment names the delivery still carries --
`GGML_CUDA_ALLREDUCE` and `GGML_CUDA_GRAPH_CHUNK_SIZE` -- read **LOST**, while the tree has both `getenv(...)`
lines at the **same line numbers** as before the merge.  Cause: the tool takes the delivery surface from `+` lines
of `git diff <upstream> <carry>`; once upstream's own text lines up with the delivery's identical `getenv(...)`
lines, git reports them as context instead of an addition, so the name drops out of the surface on **both** sides
(the env count moves 485 -> 483 on each side, 0 lost).  The control that settles it: re-run with `--after` at the
**previous** ladder position, which inflates the surface with upstream's own delta and must read PASS (`485/485`)
-- it did.  So: **a LOST line after a big move is checked against the tree first** (grep the name), then with the
previous-position control, and only then treated as a loss.  This is T-43's class (the pairing, never the tree).

**T-45 · Dropping upstream's `fusion.cu` creates a standing MAPPING obligation (measured at `A185`).**  This tree
does not carry upstream's `ggml/src/ggml-cuda/fusion.cu`/`fusion.cuh` (block 10's `ggml-cuda-try-fuse.cu`/:cuh is
the one dispatcher -- A185, `INVARIANTS.md`).  Consequence: **every later upstream commit that edits `fusion.cu`
is a PORT, not a merge** -- its new arms must be re-homed into `ggml-cuda-try-fuse.cu` with the delivery's own
predicates, and `git` will otherwise resurrect upstream's file as a new file (which is what it does at `A196`).
A merge that "applies cleanly" and adds `fusion.cu` back is the failure mode: it makes a SECOND dispatcher, so
check `git status` for that path on every hop from `A185` on.

**T-48 · A hop can drop a whole DEFINITION and still build, run and pass every gate — and a hop can enable a kernel
the op matrix cannot see (both measured 2026-11-30 at `A239`).**  Two defects in one clean, conflict-free merge, both
invisible to the instruments the ladder had been using:

1. **A dropped definition.**  git kept upstream's `static quantize_mmq_few_id_q8_1_cuda<src_t>` template and dropped
   the **public wrapper** that selects `src_t`, so `mmq-few.cu`'s call had no definition and `libggml-hip.so.1.1.1`
   carried an undefined symbol — **18 of 29 shared libraries failed** `scripts/check-shlib-symbols.sh` while the
   whole-set build, both H0 arms, `MUL_MAT` (2876/2876) and `MUL_MAT_ID` (1097/1097) were **all green**.  lld permits an
   undefined symbol in a `.so`; only a consumer's `ld.bfd` link would have broken (`T-47`'s postscript, issue #353).
   **Rule: run `check-shlib-symbols.sh` on EVERY hop, not only when a declared signature changes** — a merge is
   exactly where a definition goes missing.  And after a merge of a file with several definitions, sweep the *names*
   (a `grep` over upstream's definitions vs the merged file's), which is `T-2` made mechanical.
2. **An op matrix that cannot see the kernel.**  The same hop moved a guard, so the few-row MMQ path became live on
   RDNA for the first time; on gfx1201 it turned a delivery-validated Q4_K model's greedy text from `9d322259ff60`
   into degenerate output while **every** `MUL_MAT` case passed, because the matrix builds the shapes the *test file*
   names and not the shapes a *model* builds.  **Rule: for a new or newly-reachable kernel the oracle is the same-seed
   greedy text on a real model of the weight class it claims, on the box that ships** (`INVARIANTS.md` `r386-wip`);
   and when the text moves, a **1-bit selector on the new dispatch** (`mmq_few_use_wmma` forced false, one line,
   rebuilt) names the mechanism in one run — `T-46`'s rule applied to a dispatch.  A `MUL_MAT`-green / text-red pair
   is `T-10`'s vacuous pass wearing a different hat.
Both are recorded as `DECISIONS.md` D112 (resolved: the arm is RDNA3_5 only, the RDNA4 layout is `TODO` #406) — the
traps are the general form, and they apply to the rest of this ladder.

**T-49 · Making a warp reduction `lane-0-only` silently makes every UNGUARDED shared-memory write of its result a
write race (measured 2026-11-30 at `A242`).**  Upstream's `ec3dac264` adds an `only_lane0_is_used` template parameter
to `warp_reduce_sum` and passes it at twelve call sites; at every site *every lane still executes* the code that
publishes the value.  On wave32 that is invisible -- upstream's own impl returns the full butterfly's result for
`width == 32` whatever the flag says, so all lanes agree and the race is benign.  On **wave64** (`width == 64`, where
the flag finally changes the code) only lane 0 holds the sum, and `buf[tid/warp_size] = sum` becomes 31 lanes writing
garbage into the slot lane 0 depends on.  Upstream fixed exactly this in `mmvf.cu` in the same commit (`if (tid %
warp_size == 0)` before the write, its commit message says why) but left the two `mmvq` sites unguarded -- so this is
a class, not a one-off.  **The rule: at every lane-0-only reduction, find the publish site and guard it to one write
per warp** (`tid % warp_size == 0`), which is behaviour-identical on wave32 and the only correct form on wave64.  This
box cannot run a wave64 arm, so the defect would have been invisible here until a CDNA user hit it (`GREEDY-PURITY.md`
§20's cross-backend-consistency rule, applied to a reduction instead of a KV type).

**T-49's corollary -- the promotion instrument.**  A reduction-order change is **text-blind**: the `A242` arm
reproduced `1c5d32ac537d` / `627b2ebd7792` / `9d322259ff60` byte-identically at 1, 2 and 3 devices while its prefill
KLD read **0.000643 / 98.980 %** against a base taken on the delivery's order (`-0.000000` / `100.000 %` on the
default).  So for a reduction change, same-seed greedy text is a *regression* check and nothing more; the two
instruments that decide it are the **KLD point** (non-vacuity *and* legitimacy in one number) and an **op-level
perf A/B per device count** -- and the KLD point doubles as the cheap proof that the arm is really compiled in, which
is otherwise hard to show for a device-side macro (`INVARIANTS.md` `r387-wip`).

**T-50 · "Inert on this arch" must be a COMPILE-TIME property of the dispatch, and it must be proved at the symbol
level -- a runtime `cc` predicate is an opinion (measured 2026-12-01 at `A255`).**  Upstream's GCN sparse tile arm
(`bb5aacd61`) arrives with two gates of its own: `ggml_cuda_flash_attn_ext_tile_shall_use_sparse` starts with
`GGML_CUDA_CC_IS_GCN(cc)`, and the kernel body is `#ifndef GCN -> NO_DEVICE_CODE`.  Both are *runtime* or *body-level*:
neither stops the compiler from **instantiating** `flash_attn_tile<..., use_sparse = true>` on an RDNA build, so the arm
sits in the binary waiting for a predicate edit that no gate on this box would see (an RDNA-only validation box cannot
run the arm, so it cannot be falsified here -- exactly the state `A239`/`D112` was in, one dispatch over).  The port
therefore wrapped the **dispatch** and the `may_use_sparse`/`shall_use_sparse` pair in
`#if defined(GGML_USE_HIP) && defined(GCN)`, which makes the arm *uninstantiable* off-GCN, and left upstream's
`#ifndef GCN` guard as the loud failure mode if that gate is ever widened (a `NO_DEVICE_CODE` abort beats a silent wrong
answer, but only if the guard stays where it is).

**The proof is a symbol, not an assertion.**  `nm -D` on the gfx1201 `libggml-hip.so` must find the arm's entry point
**absent** while its sibling (here the pre-existing `..._mma_f16_shall_use_sparse`) is present -- a one-line check that
distinguishes "compiled out" from "compiled in and not selected".  Do this whenever a port adds an arch-gated arm, and
re-do it after anyone touches either guard.  Corollary for the record: when the arm's selection is *width-dependent* in
any case (here `DQK == 256 && gqa_ratio == 2` tests `Q->ne[1] == 1`), the purity question is real but **unanswerable on
the wrong arch** -- write it down as owed (`TODO` #409) instead of "fixing" it blind.

**T-51 · A RENAME hop is a port with two traps: the positional initialiser it shifts out of order, and the helper it
silently obsoletes (measured 2026-12-01 at `A260`/`A262`).**  Two hops in one session were "just renames" and both bit.

1. **A new trailing parameter on a fixture with a long positional constructor.**  `A260` added `mask_padded` to
   `test_flash_attn_ext` and upstream's own new rows passed their arguments in *upstream's* order
   (`n_kv_max, q_head_padding, mask_heads, mask_padded`).  The delivery's constructor has three more parameters
   (`derived`, `derived_hole`, `mask_hole`) in front of those, so the same text reads as `mask_hole = true,
   q_head_padding = 1` -- a *different test that still passes*, which is the worst kind.  Nine rows were rewritten
   (`0, false, false, false, 0, 1, true`).  **Rule: when a hop adds or reorders a constructor parameter, diff every
   argument list the hop itself adds against the delivery's declaration, not against upstream's** (T-6's rule, but the
   fixture is where it now bites, and a wrong fixture is invisible to every gate).
2. **An upstream helper that subsumes a delivery helper.**  `A262` renamed the indexed-bias API and moved the delivery's
   `ggml_validate_flash_attn_ext_indexed_bias` body into a `static ggml_flash_attn_ext_set_bias_validate` -- same checks,
   generalised, with the dense case explicitly refused.  Keeping both would have left two validators that can disagree.
   **Rule: grep the delivery helper's NAME across the whole tree before porting around it**; if upstream's replacement
   is the same predicate, delete the delivery's and rewrite its call sites to upstream's predicates, and say so in the
   ledger (here three sites: the CUDA chooser's bias guard, the CPU support check and the CPU reference's assert).

**The technique that worked, for the next rename hop:** take the delivery's file whole (`git checkout --ours`), protect
the identifiers that must NOT be renamed (here `ggml_flash_attn_ext_has_indexed_bias` and the delivery's validator),
apply the rename with one scripted pass, restore the protected names, then hand-fix the struct bodies whose FIELD names
moved.  33 conflict markers became 4 hand edits, and the compile found the two real drifts (`bias_table` in
`llama-graph.cpp`, the arity of `build_attn_mha`).  This is not a relaxation of the "never resolve a region wholesale"
rule: the resolutions were enumerated by hand first, and the script only carries out the enumeration.
