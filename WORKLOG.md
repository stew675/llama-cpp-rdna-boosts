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




## 261205.009 (r438) -- TODO #425 is not a flaky test: block `0016` re-stubbed the conv-state rollback writer that block `0012` restores, and six models never round-tripped a rollback; TODO #422's instrument and repair tool land

**The measurement the row never had.**  `TODO` #425 was opened on a `test-llama-context` failure that looked
load-dependent, then corrected (r421) to "deterministic on this box, treat as an accepted limitation".  The A/B
nobody had run is the one that decides it: the same CPU-only test build, the same 154 generated models, the same
test source --

| tree | `test-llama-context` |
|---|---|
| upstream base `81a22ceb7` | **154 / 154** |
| delivery tip r437 | **148 / 154** -- `rollback` and `replay` only, on `inkling2-moe`, `lfm2`, `lfm2moe`, `lfm3`, `nemotron_h`, `nemotron_h_moe` |

So it is a delivery regression, not a flake, and not an accepted limitation: the six are exactly the architectures
on the **snapshot** rollback form (mamba/SSM, shortconv, Inkling 2) rather than the delta-net replay form.

**The cause is a rung defect, not a missing feature.**  r437's PR #436 *does* restore
`llm_graph_context::build_conv_state_store`'s `[TAG_RECURRENT_ROLLBACK_SPLITS]` body -- but only in **block
`0012`'s** tree.  **Block `0016`** (the *server* layer, which has no business touching that function) carries a
hunk that deletes it again, so every rung from `0016` on -- the *shipped* tip included -- is back to the r417 stub
(`GGML_UNUSED(n_cols);`), where a rollback depth means the conv-state slots are never written and a rollback
replays a stale conv history.  A block tree is only built at the tip, so no build, gate or release check could see
it: this is `TODO` #422's defect class reaching the release.

**The fix.**  Block `0016`'s tree keeps upstream's writer (the base version, which is what a snapshot-form rung can
compile -- r437's `share_slot_rev` variant is block `0012`'s and depends on members a `0016`-rung tree does not
have).  Blocks `0017`..`0301` rebase on top unchanged, so the delta is one function and the delivery's own gated
shapes (qwen35 / qwen4exp / clover / KDA -- the replay whitelist) never reach it: their graphs are byte-identical.
`test-llama-context` reads **154 / 154**, and the whole 19-case suite is green.

**TODO #422's instrument and repair tool.**  (a) `scripts/check-block-syntax.py`, now `validate-set.sh` **check
13**: it lexes every text file each block rung CHANGES (comments, strings, raw strings and char literals stripped)
and fails on negative or leftover bracket nesting, as a **ratchet** (fail on growth, `BLOCK_SYNTAX_STRICT=1` =
zero) with an explicit EXCLUDED list for files whose tip version does not balance (preprocessor conditionals), so a
shrinking oracle is visible rather than passing silently.  It reads **422** on this set (~12 s), which is the r383
re-cut's residue.  (b) `scripts/recut-chain.py`, the repair: per-line ownership from blame plus a provenance replay
of the chain's own diffs, then atomic-replacement / structural-closure / bracket-pair repair, materialising the
rungs with the original messages, authors and dates.  It is verified end to end -- the last rung's tree equals the
input tip tree **byte for byte** -- and takes 422 -> 287 on the r436 chain.  Its residual is one class (a deletion
that vacates a slot whose replacement lands in a later block) and it is **not applied**: it moves which block
CREATES some files, which needs `patches/FILE-SET-RETIREMENTS.tsv` decision rows and is a block-structure call.
`wip/block-rung-closure/README.md` is the handover (R5, the sequence, and the caveat that the repair fixes
*syntax*, never a semantic loss like the one above).

**#418's levers measured, and three of the five closed** (`benchmarks/2026-12-05-build-cost-levers.md`): the
`fattn-mma-f16` **tiling axis is already reachability-pruned** -- every emitted `(head, ncols1, ncols2)` is
selectable and every TU carries at least one reachable head, so no TU can be dropped (the head-size skips in
`generate_cu_files.py` *are* the prune); `light`+`server` are already collapsed into the single published `full`
image (r402); the runtime stage's `rocblas/library` comes from the ROCm dev base.  `GGML_CPU_ALL_VARIANTS` is
**forced, not a choice**: upstream rejects `GGML_BACKEND_DL=ON` without it, and r401's per-arch `ggml-hip` library
needs `GGML_BACKEND_DL` -- measured 17 objects / 1.3 s without the pair against 252 / 91.4 s with it (warm ccache),
i.e. ~12 % of one arch's cold HIP compile for CPU portability the container needs.

**What changed:** `src/llama-graph.cpp` (block `0016`), `patches/` (20 re-cut), `rdna-boosts-all.patch`,
`optional/0100` + `optional/0101` re-cut against the new default tree, `release.json` (`.tip` `e091df00c`, tree
`5ac23338`), `scripts/check-block-syntax.py`, `scripts/recut-chain.py`, `scripts/validate-set.sh` (check 13),
`benchmarks/2026-12-05-build-cost-levers.md`, `wip/block-rung-closure/`, this entry.  Gates: `validate-set.sh`
green (incl. check 13 at its ratchet), `test-llama-context` 154/154 on a CPU test build, the `all` build at the tip,
`check-shlib-symbols.sh`.

## 261205.008 (r437) -- PR #436: the GDN replay graph gets its conv fold back, the conv takes `x` as a row view of a merged qkv+z projection, and the pending-input gathers run as one launch (blocks `0012` / `0011` / `0001`)

**The contribution.**  Contributor PR #436 (`@briansp2020`; the record is `archive/work/gdn-replay-decode-r434/`) carried three items on the
delta-net decode graph plus a fourth that was dropped at promotion.  Accepted (all **bit-identical**):
1. the**conv fold takes the rs_replay CONCAT form** -- r417's replay graph builds the window as
   `CONT(TRANSPOSE(GET_ROWS(history, rep_cols)))`, so the CONCAT's next node is the `SSM_CONV` itself and
   `gdn_conv_check` (which required a tail `VIEW`) declined in **every** GDN layer;
2. **`x` is the transposed tensor itself** -- a whole tensor, or a **row view at offset 0** of an F32 root: qwen4exp
   merges the GDN qkv and z projections, so the conv input is a row view of the wider GEMV output and the matcher read
   `tr->view_src` and declined on its width in every layer of *decode, verify and prefill*;
3. **the pending-input gathers batched** -- up to four consecutive F32 `GET_ROWS` that share one index tensor run as one
   `k_get_rows_batch_f32` (`ggml_cuda_get_rows_batch_try_fuse`, last in the dispatcher).
Dropped: the PR's part 1b, a relaxation of `ggml_cuda_gdn_beta_sigmoid_try_fuse`'s `uses == 1` guard to allow a
beta-sigmoid whose second reader is the pending-store CPY's `VIEW`.

**Part 1b was dropped because it cannot fire on this tree, and the finding is the interesting part.**  Instrumented
(`PR436_DEBUG` counters on the matcher, five shapes × six speculator configurations on Qwen4 / Qwen3.6-35B / 27B):
`uses == 2` is **never** observed.  The graph really does carry `VIEW(beta_sigmoid) -> CPY(cache_spgb)` after the GDN
in the 2-token verify ubatch (dumped), but `ggml_node_get_use_count` reads **1** for the sigmoid -- the pending store's
view does not raise it -- so the *existing* `uses == 1` fold already fires there and its kernel already writes the
pending beta store (`in_dst[3]`); and on **qwen4exp** the pre-sigmoid beta is a **non-contiguous** row view of the
merged gate/beta projection (1 260/1 260 visits), which the function's own pre-check rejects before any reader logic,
in every band.  So the PR's premise ("the second reader makes the fold decline") does not hold on r434/r436, and its
per-part number was measured on their build, which includes the unmerged #437 (the merged gate/beta launch, which is
what would make that presig contiguous).  Shipping an env-gated relaxation no arm can reach is the r431 class
(`INVARIANTS.md` r437 fact 2); the PR is being answered on GitHub with this evidence and the offer to re-take it if
#437 lands.

**Accuracy of the other claims.**  Verified, not taken on trust: the census (`ssm_conv_f32` 990 -> 0 with
`gdn_conv_direct_kernel` 990 and 897 `k_get_rows_batch_f32` launches on a Qwen4 MTP-3 arm, rocprofv3, total launches
78 444 -> 74 880 = -4.5 % against the PR's -5.4 % on its own model/quant), the exactness (greedy text byte-identical
on six arms -- Qwen4 Q8_0 3-device plain/MTP-3/5 246-token prefill, Qwen3.6-35B Q8_0 3-device plain/MTP-3,
Qwen3.8-27B dense, plus the non-GDN Gemma4-26B and SSM Inkling-2-Mini controls -- and both kill switches restoring
the **stock text and the stock launch census**, 78 444 launches on the nose), and the prefill numerics (mean KLD
0.000000 / 100.000 % at `--ub 1`, `--ub 4` and on the merged-qkvz 3-device `tensor` point, against
`GGML_CUDA_DISABLE_FUSION=1`; `test-logits-width-probe` PASS with identical hashes at P=3584 and P=4096).  The **speed**
claim is directionally right and smaller here than on the PR's box: gfx1201 3x R9700 Q8_0 gives **tg128 +2.4 %**
(92.97 -> 95.13 t/s, 2 alternating pairs) and **MTP-3 decode +2.6 %** (98.2 -> 100.7 t/s, 3 pairs), qwen35moe MTP-3
+0.9 %, gfx1151 neutral, gfx1100 see the gate record; **prefill is flat** on every shape measured -- the first
5 246-token pair read +7.2 % and three further pairs did not reproduce it (`INVARIANTS.md` r437 fact 4).

**Where the hunks went.**  A block is a layer and the intermediate trees are not compilable, so the fold follows the
lines: block `0001` takes the two context fields the graph loop publishes (`gdn_gather_index_cur` / `_mode_cur`),
block `0011` (the fusion extension) takes `ggml_cuda_get_rows_batch_try_fuse` **and** the loop's publish, and block
`0012` takes the conv matcher/kernels and the `x_root` alloc dep (the lines `gdn_conv_check` and
`ggml_backend_cuda_graph_optimize` live in).  Closure stays CLOSED, the rung reconciliation reports 3 new env vars
and 0 losses, and the released tree is byte-identical to the assessed arm (`cba2f78f1`).

**Credit.**  `Co-authored-by: bsp2020 <bsp2020@gmail.com>` in all three blocks' messages, and a `CONTRIBUTORS.md` row
(`co-author`, PR #436).

**Gate record (r437).**  *(1) Coherence (same-seed greedy text, stock r436 vs the arm)*: byte-identical on
gfx1201 -- Qwen4-35B-A3B Q8_0 3-dev `-sm tensor` plain (`ecad54757071`), MTP-3 (`bb3b4803436c`) and the
5 246-token prompt (`67f99d5f326f`); Qwen3.6-35B-A3B Q8_0 3-dev plain (`4ac3a523160f`) and MTP-3
(`cf7f8b23f404`); Qwen3.8-27B UD-Q4_K_XL (`1acb04bd9104`, plain and MTP); the non-GDN control Gemma4-26B-A4B
(`d4313ad642b8`) and the SSM control Inkling-2-Mini (`ea2d3cb249f3`); all three kill switches together reproduce the
stock text **and** the stock launch census (78 444).  On **gfx1100** (fingon, Qwen4 UD-Q4_K_M, one card): plain
`b852ecc74ade` and MTP-3 `d486030fb5df` on both arms, `tg128` **121.8 -> 127.7 t/s (+4.9 %)** and `pp512`
+1.6 %.  On **gfx1151** (halo, Qwen3.6-35B Q8_0, `-sm layer`): plain `cf7f8b23f404`, MTP-3 `265c381dbc11`, 5 k
prefill `86b7f9b5aa80` on both arms, and benching flat (tg128 56.48 -> 56.52, pp512 2 085 -> 2 081) -- expected, since
`conv_verify` keeps the decode-band conv fold RDNA4/RDNA3_0-only.  *(2) MTP four-axis* (Qwen3.6-35B Q8_0 3-dev,
`-n 3000`, P/C/K/R): `plain == draft-mtp == the other arm` on every axis (`61dd0f088b35`, `90cb5651796d`,
`ae29dad625bc`, `6e50a7ebf469`), MTP arms +1.5..1.6 %.  *(3) `llama-batched-bench -npl 1,4,8`* (Qwen4 Q8_0 3-dev):
flat, TG 73.5 / 253.0 / 399.1 -> 75.0 / 254.5 / 398.6.  *(4) Prefill logits*: 0.000000 mean KLD / 100.000 % top-p at
`--ub 1` **and** `--ub 4` on the canonical 27B point (base recorded from the **stock r436** build) and on the
merged-qkvz Qwen4 3-device `tensor` point against `GGML_CUDA_DISABLE_FUSION=1`.  *(5) `test-logits-width-probe`*
P=3584 and P=4096: PASS with identical hashes on both arms (27B; Qwen4 at 3584).  *(6)* `gate-lora-fusion.sh` PASS
(the LoRA delta survives the fused chain and the fusions still fire without an adapter) and
`gate-fusion-alias-copy.sh` PASS (the leaf-copy decline, the fused anchor unmoved, one logit class).
*(7) `check-offline-tests.sh`*: **the six failures are the r436 baseline's own** -- re-run from a `b5e5a495` worktree
(the previous release, no PR in it) the identical set fails at the identical test ids (`test-tokenizers-ggml-vocabs`
#16, `test-llama-context` #38, `test-jinja-py` #43, `test-conversion-fp8` #44, `test-kv-cache-scales` #45,
`test-quant-type-selection` #80), so **none of them is this change's** (it cannot be: the whole patch is
`ggml/src/ggml-cuda/`, which a `-DGGML_HIP=OFF -DGGML_CUDA=OFF` tree never compiles).  The two non-exempt ones
(`test-llama-context`'s `lfm2`/`inkling2` `comp_padding`/`rollback_bound`/`replay` cells and
`test-quant-type-selection`) are a **pre-existing debt in the delivery, tracked separately** -- this entry records
that the r437 tree does not add to it.  *(8)* `check-shlib-symbols.sh`: all 24 shared libraries resolve every symbol
(no conditional guard was added, so the second VMM configuration is not owed).  *(9)* `check-gen-docs.sh` green
against the canonical tree (no option added or reordered).  *(10)* `validate-set.sh` green: fresh-tarball strict
apply at `81a22ceb7` -> tree `cba2f78f1`, credit register 41 handles / 81 rows / 0 debt, rung reconciliation
22 -> 22 blocks with 3 new env vars and 0 losses, block closure **CLOSED**, system-header and Windows-portability
lints clean.  *(11)* `gate-optional-build.sh` PASS (both optional artifacts on the new tree, cumulative tree
`29ba73b32`, `all` target).  *(12)* `check-gpu-faults.sh` clean on all three boxes over this window, and the whole
set builds in the `all` profile as the arm.

**Release.**  `v18-81a22ceb7-r437`, canonical tree `cba2f78f1`, `release.json.tip` = `234b251ad` (the tip the
fork's `rdna-boosts` branch carries, re-cut by `scripts/fork-refresh.sh --build --gates --push`; the gate run
there read mean KLD 0.000000 / 100.000 % against the r436-recorded base, and the push is `782350283 -> 234b251ad`).
The optional artifacts were re-cut onto the new tree (`0100`/`0101`, cumulative tree `29ba73b32`) and their build
gate passes.  Container images: the worker on `radiance` builds them from the tag (`CONTAINERS.md`); verify with
`scripts/build-containers.sh --verify-only` once it reports.

**The campaign record.**  PR #436 is merged, and its `wip/gdn-replay-decode-r434/` copy moved whole to
[`archive/work/gdn-replay-decode-r434/`](archive/work/gdn-replay-decode-r434/README.md) with a PROMOTED banner that names
what was taken and what was dropped (its patch file is the r434 submission, kept as the record, not as an applicable
artifact); no stub is left in `wip/`, and `wip/CAMPAIGNS.md` carries the promotion.

Record: `patches/README.md` (blocks `0001`/`0011`/`0012`), `DIAGNOSTIC.md` §44, `ENVIRONMENT.md` §44,
`INVARIANTS.md` r437, `AGENTS.md` (the pick-the-gate row), `CONTRIBUTORS.md`, PR #436.

## 261205.007 (r436) -- issue #439: the GTT store's fit arithmetic charged every resident weight to system RAM, so a Windows/WDDM box with a fixed VRAM carve-out was refused a model the adapter could hold

**The report.**  GitHub issue #439 (`@dolmario`): Ryzen AI Max+ 395 / Radeon 8060S (**gfx1151**), Windows 11, ROCm
10.1 from the `rocm-sdk` wheels, release **r435**, **32 GB set as dedicated VRAM in the BIOS** on a 64 GB box.
`llama-completion -m <Qwen4-35B-A3B UD-Q4_K_XL> -ngl 999 -fa on -c 4096` dies at load: `GTT expert store: this
model's weights (33983.7 MiB) do not fit in RAM (10737.2 MiB available, 9663.5 MiB is the ceiling they may occupy)`
-- while the backend reports **44920 MiB of adapter memory**.  No switch got past it: `-lzm on` re-read
22997.1 MiB and refused the same way, `MOE_EXPERT_GTT=0` reached the *other* refusal (the streaming one), and
`-lme auto` answered `the GTT store is a POSIX/mmap shape and needs one address for host and device`.  With a local
patch that skips the check the model loads and answers correctly (51.5 t/s decode against Vulkan's 50.4 on the same
file), and they sent the working patch plus the diagnosis: on WDDM the check should test what the DEVICE can hold,
not what system RAM can.

**Reproduced here, and the number that decides it.**  This box is gfx1151 on Linux, so the reporter's *ceiling* was
reproduced rather than the box: a bind-mounted `/proc/meminfo` with `MemAvailable` = 10 737 MiB and
`RLIMIT_MEMLOCK` unlimited (as it is on Windows) inside a mount namespace, and the same model
(Qwen4-35B-A3B **UD-IQ4_NL**).  The pre-fix refusal reads **30991.7 MiB against a 9664.0 MiB ceiling**, i.e. the
reporter's line with our shard's number; `-lzm on` reads 20005.1 MiB and refuses too (r434's shape).  The reason the
ceiling is wrong is the platform: on Linux an APU's device allocation is a **GTT page**, i.e. the same system RAM
`MemAvailable` describes, so charging every resident weight there is CORRECT and the fix must not touch it; on
Windows/WDDM the frame buffer is a **dedicated segment** the firmware carves out at boot, which `MemAvailable`
excludes and the CPU cannot allocate from, so charging a device-placed weight there is what refuses a load the
adapter can hold.

**The fix, in four parts (no new block).**

1. **A device query, because only the backend knows.**  `ggml_backend_dev_mem_pool_separate()` + the
   `mem_pool_separate` iface callback (block `0000`): does a weight PLACED ON THIS DEVICE come out of a pool of its
   own?  Block `0001` answers: **true** for a discrete card's VRAM and for an integrated device under Windows/WDDM,
   **false** for an integrated device on Linux/amdgpu (GTT).  A backend that does not answer reads as false, i.e.
   today's assumption -- the guard-preserving direction, since the other default would let an unknown backend drop
   the over-commit guard.
2. **A two-pool charge with an overflow term** (block `0015`'s plan, block `0012`'s placement record).  The plan
   charges the weights the load places on a GPU device to the device pool's free memory, and the host-placed weights
   plus `max(0, device_placed - 90 % of device_free)` to 90 % of `MemAvailable` -- that last term is what keeps the
   guard: a model larger than the device pool spills into RAM and is charged there.  `load_tensors` records the
   placement it already resolved (`layer_on_device` per file weight layer, plus `output_on_device` for the output
   layer and an appended MTP/nextn head) BEFORE the plan runs, and `weights_resident_bytes` returns the device part
   from the same `keep` as its resident total, so the plan and the load cannot disagree about which tensors count.  A
   weight whose placement is not known (the input embedding, the PLE/Engram table -- `dev_input` is the CPU by
   default) is charged to the host pool: over-charging can only refuse a load.
3. **A separate pool declines the STORE, with one line instead of two misleading ones.**  The resident tier buys
   nothing there (a device buffer IS that pool, already resident and directly addressable) and the ARENA needs ONE
   registered host region that host and device both address, which WDDM does not have -- so `-lme` on Windows was
   being answered with a message about `mmap`.  The decline is the loader's now, it fires BEFORE the arena is
   attempted (so the reporter's `-lme auto` arm gets one true line and never the address-shape refusal), and
   `set_host_experts_umem` says the same thing instead of claiming the device's memory is a shared pool.
   `MOE_EXPERT_GTT=0` still returns silently, byte for byte.
4. **`MOE_EXPERT_GTT_DEV_POOL`** (diagnostic, `DIAGNOSTIC.md` §20): forces either answer, which is what makes the
   WDDM arithmetic reachable on a UMA box (and the pre-#439 arithmetic reproducible on a WDDM one).  It is the only
   knob this adds, and it is an A/B arm, not a policy.

**What the reporter's DEFAULT arm still does, and why that is correct.**  It is still refused.  Their model keeps a
~11 GiB PLE/Engram table on the HOST by design (`per_layer_token_embd` gets the CPU buffer type), and an 11.6 GiB
resident total cannot fit a 9.66 GiB ceiling -- r434 reached the same conclusion for `-lzm off` on a memory-tight
APU.  What changed is that the refusal now names the right fixes (`--lazy-mode on`, which is the arm that then
loads; `-ot per_layer_token_embd.weight=ROCm0`; a smaller quant) instead of firing on the TOTAL against RAM.  Their
`-lzm on` arm is the one this fixes, and their `-lme auto` arm no longer gets a platform message that reads like a
defect.

**Exactness.**  Every arm's greedy text is unchanged where nothing moved: the whole block-15 gate reads
**575 chars sha=4f29f1e4a4d6** (`off`/`ref`/`resident`/`budget`/`lmeauto`/`lock`/`pfoff`/`pfcp`/`inplace`/`shapefit`/
`fault`/`pfverify`), the lazy pair **610 chars sha=dd4c2604de5c**, and the new `devpool*` arms read the lazy pair's
text.  The r434 arithmetic is untouched: `lazyon` 20005.1 MiB resident + 10986.6 MiB on demand == `lazyoff`'s
30991.7 MiB, to the printed digit.  On the forced-separate arm at the reporter's ceiling the plan reads **19 330.2
MiB into the device pool and 674.9 MiB into RAM** for a 20 005.1 MiB resident model; the forced-SHARED arm at the
same ceiling reproduces the pre-fix refusal byte for byte (it IS the pre-fix code path, so no second binary is
needed to A/B it), and a **1 GiB** ceiling still refuses -- the guard survives.

**Release r436** -- `v18-81a22ceb7-r436`, base `81a22ceb7` (unchanged, no re-base), official blocks **18** + temporary
`0300`/`0301` = 20 default, tree `b73d481023f1d3c9166913c0ab6c2bec7bb2136c`, tip `782350283`.  Four amendments inside
existing blocks (`0000`, `0001`, `0012`, `0015`), so a consumer's apply order does not change and no block was added
or renumbered.  The optional artifacts needed a **re-cut** this time -- `0100` appends its own iface member and
registration to the two files issue #439 amends at the same end of the same struct, and the merge was a conflict at
the append point only (both kept, the delivery's first); `0100` alone `a35807da4`, `0101` alone `2897e60f4`,
cumulative `0c513306c`.

**Gates (this box, gfx1151 Strix Halo, ROCm 10.2).**

| gate | result |
|---|---|
| `scripts/gate-uma-experts.sh --quick --no-ram` (the change's gate) | **PASS 54/55**, every arm's text unchanged (`575 chars sha=4f29f1e4a4d6` on `off`/`ref`/`resident`/`budget`/`lmeauto`/`lock`/`pfoff`/`pfcp`/`inplace`/`shapefit`/`fault`/`pfverify`, `610 chars sha=dd4c2604de5c` on the lazy pair and on the four `devpool*` arms), `devpool` reading 19 330.2 MiB into the device pool against 674.9 MiB into RAM.  The one red is P4e's fill-drain census (`ref: a fill waited >= 1 ms (10)`), and it is the run's own contention: the same arm on an idle box reads `longest drain 164 us, 8 fill(s) waited >= 100 us, 0 >= 1 ms`, this run (executed beside a 16-core build) reads `2890 us, 82, 10` -- a 17x drain on identical code, and the two earlier full runs of this gate on this code path are 54/4 of 55/55 green.  Re-run on a quiet box before quoting P4e's answer again |
| `scripts/gate-prefill-logits.sh` | **PASS**: mean KLD **0.000000**, same-top-p **99.990 %** (base `rocm-10.2.0-gfx1151`, candidate build `195580514`) |
| `scripts/validate-set.sh` | **PASS** -- strict fresh-tarball apply of 20 default + 2 optional patches, tree `b73d48102`, both optional artifacts re-cut and strict on the new tree (`0100` -> `a35807da4`, `0101` -> `2897e60f4`, cumulative `0c513306c`), Windows portability 2131 files, credit 39 handles / 81 rows / **0 debt**, rung file sets **0 unexplained** (files 2171, defines 217, envs **563 -> 564**, options 13 -- the one new env var), system-header closure OK, tree hygiene OK, closure **0 violations** |
| `scripts/check-gen-docs.sh` | **PASS** (`llama-gen-docs`, tip `195580514`; no option added, so the three generated docs do not move) |
| `scripts/check-shlib-symbols.sh` | **PASS** (24 libraries in `build-rocm/bin`, every symbol resolved -- the new exported `ggml_backend_dev_mem_pool_separate` included) |
| `scripts/gate-optional-build.sh` | **PASS** on both targets (cumulative tree `0c513306c`, `gfx1201` 722 s and `gfx1151`) |
| `scripts/gate-mixed-kv.sh` on the optional build | **PASS on the artifact's own arms, 2 arms red and NOT this change**: `FLASH_ATTN_EXT` 7653/7653 (default), 7629/7629 (`FA_KV_MIXED=0`), 7629/7629 (`FA_KV_NATIVE=0`), the `q8_0/q8_0` greedy text arm, the QSA refusal and the kernel journal all pass.  Red: the **width-purity** probe (`q8_0/q8_0`, W=1..8 vs W=8 maxdiff 0.26) on this box's SINGLE-device `SPLIT=tensor` configuration -- the gate is written for the 3-device split it defaults to and this arm has never run on one device; the pair it probes is a diagonal one the artifact does not touch, and the comparison is width-vs-width, not K/V type.  Red: the unrelated-heads refusal arm, whose `Ling-3.0-tiny` fixture does not exist on this box.  Named, not attributed, not silently skipped |
| the `all` build at the tip | **PASS** (`~/bin/build-llama-rocm`) |
| `scripts/check-gpu-faults.sh` | clean (run by the UMA gate over its own arms, and by the prefill-logit gate) |

Not run this release, with the reason: the MTP four-axis protocol (no decode kernel, fusion or speculator moved --
this is the loader's memory arithmetic), `check-offline-tests.sh` (no option added or reordered in `common/arg.cpp`,
no upstream runtime policy replaced), the per-block build walker (a bisect tool), and `gate-host-pool.sh` (the
discrete tier's plan is untouched: the query answers true there but nothing consumes it, and `plan_gtt_expert_store`
is IGPU-only).

**Credit** `CONTRIBUTORS.md`: @dolmario, blocks `0000`/`0001`/`0012`/`0015`, issue #439, `register` (the layer-block
form; the report, the working local patch and the diagnosis that the check should test the device are theirs).

**Re-cut artefacts.**  `patches/` (all 20 re-exported; `0000`, `0001`, `0012` and `0015` changed content, the other
sixteen differ only in their `From <sha>` line), `rdna-boosts-all.patch`, both optional artifacts (re-cut),
`release.json`.  The re-cut tree was checked byte-for-byte against the tree the gates ran on
(`b73d48102` before and after).

## 261205.006 (no release) -- PR #419 (model-scan): the in-engine form is declined and ported to the standalone pre-flight tool `utilities/model-scan/`, with the tail read bounded and the template half a labelled static lint

**The submission.**  `@overdoingism` resubmitted the model-scan work as PR #419: `wip/model-scan/` (two
`git am` patches, scans off by default) and `upstream/model-scan/` (the same code cut against
`ggml-org/llama.cpp` `75d911fff`, scans on by default).  It refuses a GGUF holding bytes after its data
section, non-zero padding, or encoded metadata, and a chat template that injects commands.  Nothing in
`patches/` is touched by it.

**What reproduced here.**  Both wip patches `git am` cleanly on the r435 tip (`122e314a3`, offsets only), the
ROCm `all` build is clean, and `test-model-scan` / `test-chat` / `test-chat-template` / `test-gguf`
pass.  Same-seed greedy text (Qwen3.5-4B Q8_0, 1 GPU, temp 0) is identical with the scans on and off
(`7e6229b260f6`).  The corpus is clean: **122 GGUFs parse with 0 findings** (the three `StewFP8`
experiments are non-contiguous and the loader refuses them too), 75 embedded templates and the 19 262-byte
`qwen-chat-template.jinja` lint clean, and the scan costs **+8.8-11.0 ms on a 17.5 ms header parse plus
1.3-1.5 ms of template scan** -- inside the submission's own band.  The upstream form applies to
`75d911fff` with the claimed applied tree `1cf21959` and passes its CPU tests; its scan code is
line-for-line the wip form's.  The Malspark 2026-11-27 report it cites is real and matches.

**Why it is not integrated in the engine.**  Two measured problems and one placement decision.
(a) The tail rule read a trailing run of zeros to EOF: a 2 GiB zero tail costs **0.59 s** here, on a load
that would otherwise not read the tail at all -- an attacker-controlled stall.  (b) The template half is
a sample of a program's input space: a 336-byte template that assembles the command from fragments and
only injects when `messages|length > 1` passes the engine's scan and renders a real forged system
directive in a normal two-message chat (the probes are one message).  (c) A rule tweak in the engine
means new `ggml`/`llama`/`mtmd` public API and a re-cut of the whole delivery; a script owns the same
rules with no ABI and no release coupling.  The maintainer's decision: **decline the in-engine form, and
port the work to a standalone pre-flight tool** so the contributor's rules and fixtures are used rather
than dropped.

**What shipped.**  [`utilities/model-scan/`](../utilities/model-scan/README.md) -- Python 3, stdlib only:
the ported file rules, the tail **bounded at 1 MiB** (a longer tail is a finding whatever it holds: the gap
is the tell, and `--trust-tail` demotes it), split-series expansion, `--json`, `--corpus`, an opt-in
**static** template lint behind an explicit banner, `selftest.py` (every fixture built in a temp dir,
including the two cases the lint is expected to MISS), and `scan-then-run` as a pre-load wrapper.  Measured
on this box: **122 clean / 0 findings / 3 UNKNOWN, max trailing zeros 14 bytes** over 122 GGUFs + 7 split
parts, 0.27 s and ~64 MiB RSS per model (125 files in 22 s), 84 `models/templates` + the local custom
template clean.  Credit is in `CONTRIBUTORS.md` (**register**) and the tool's README.

**No delivery change.**  No block, no `patches/` change, no `release.json` regeneration, no gate (nothing
in `patches/` moves and no check reads `utilities/`), and therefore no revision tag: this is an `r435`-era
record, not a release.  The PR is answered on GitHub with the measurements, the two blockers, the port,
the two corrections the submission needs (upstream's `AGENTS.md` at `75d911fff` **allows** AI-generated
code and requires `Assisted-by:`, not the `Co-authored-by:` its commits carry; and a new option owes the
three generated `tools/*/README.md`), and the request that the author review the port and propose the
load-time hook its README specifies.


## 261205.005 (r435) -- PR #432: the RDNA3_0 verify-band two-row policy extended to IQ3_S / IQ3_XXS / IQ2_S (block `0003`) -- +8.6 % batched decode at B=4, +12 % at B=8, +6.2 % MTP at draft depth 4, bit-identical

**The submission.**  `@icocoon` filed six lines (`calc_rows_per_block_weight()`, `mmvq-rdna-params.cuh`) as a PR at the
maintainer's request, on the back of issue #425's fix (which they confirmed on their box): the RDNA3_0 two-rows-per-block
verify-band rule gives Q4_K / Q5_K / IQ4_XS / Q6_K two rows at `ncols_dst` 2..8, and leaves **IQ3_S, IQ3_XXS and
IQ2_S** at one row — on their mostly-IQ3_S 27B those three are ~5.6 GiB of the weight bank the rule does not cover.
They filed it as a **proposal to test**, not a win: carried since r235 across seven re-bases, `reapplied and compiled`
every time, never measured, and they said so rather than implying a number.

**Every claim checked, one corrected in each direction.**  Right: the type list the rule covers; `_vdr4_dense` exists for
Q4_K / Q5_K / Q6_K only; rows are a row-block decomposition, so W = 1..8 stay bit-identical; the patch applies at
`81a22ceb7` (and on the r434 tree, `git apply --check` clean).  Wrong in the safe direction: they expected "little or
nothing" because the dense dot product is what makes the K-quant rows pay — measured **-18..-28 % per affected launch**,
because the win is that a block reads its two weight **rows** once as well as the q8_1 columns, which that argument does
not predict.  Wrong, and this one would have wasted the arm: their test recipe (`llama-bench` `-p`/`-n` 2..8 tokens) is
**vacuous** — `llama-bench` decodes one token per step at every `-n`, so `ncols_dst` never leaves 1, the rule never
fires, and the sweep reads flat in *both* arms.  The instruments that reach the band are `llama-batched-bench -npl`, an
MTP `draft-mtp` verify batch, or `test-backend-ops perf` at `ne11` 2..8.

**Op level** (`test-backend-ops perf -o MUL_MAT`, gfx1100, ROCm 10.2, the 27B's own shapes, us/call one row -> two,
n = 2/4/8): IQ3_S `10240x5120` **30.50/42.10/65.42 -> 24.80/31.78/47.67**, `17408x5120` 49.28/70.65/111.52 ->
40.08/52.26/80.31, `5120x17408` 49.80/69.59/114.15 -> 40.67/52.56/83.41; IQ2_S -15..-21 %; IQ3_XXS -9..-20 % (the
weakest — its dot product is the most expensive).  `n = 1` flat in every row, as it must be.  **End to end**: UD-IQ3_S
27B, `llama-batched-bench -npp 16 -ntg 32 -npl 1,2,4,8`, q8_0 KV, 3 rounds: **B=1 52.92 -> 52.87 (flat), B=2 94.84 ->
96.50 (+1.7 %), B=4 153.04 -> 166.16 (+8.6 %), B=8 202.81 -> 227.21 (+12.0 %)**; MTP decode (GQS-RCO-IQ3_S-mtp,
`-n 400`, 3 alternating rounds) **+3.3 %** at `n_max` 2 and **+6.2 %** at `n_max` 4; plain tg128 54.81 -> 54.74 and
pp512 1128.1 -> 1132.2 (noise).

**Bit-identity.**  `test-logits-width-probe RS=0` worst maxdiff **0** at P = 8 / 32 / 1024 (both builds); same-seed
greedy text identical on both arms and both models (142 `37d23b4253ec`, 262 `746d616a4ee9`, merged-model plain and
draft-mtp `d01f4cd4167a`); MTP draft acceptance counts identical (16/22 at `n_max` 2, 20/28 at `n_max` 4, mean len 3.86);
`test-backend-ops test` vs CPU 72/72 OK over the new shapes.

**What the review added (folded into the amendment).**  (a) The **census**, because a launch-shape rule is otherwise
unobservable: `GGML_MMVQ_RDNA3_TWO_ROWS_TRACE=1` now also prints `MMVQ_RDNA3_WEIGHT_RPB type=.. nrows=.. cols=.. K=..
rpb=2` for every RDNA3_0 launch that takes rpb > 1 — one MTP run on the merged 27B reads **115 lines** (21 IQ3_S, 21
IQ3_XXS, 12 IQ2_S shapes, plus the rule's existing Q4_K/Q6_K/IQ4_XS ones, and the **1024-row floor** the guard imposes).
(b) A comment that carries the numbers and the *corrected* mechanism (weight-row traffic, not the dense dot).
(c) `DIAGNOSTIC.md` §43's census sentence, `patches/README.md`'s `0003` note, `INVARIANTS.md` r435,
`benchmarks/2026-12-05-r435-rdna3-iq-two-row.md`, and the `CONTRIBUTORS.md` row (co-author).  **No new block, no
renumbering, no new env var and no kill switch** — it is the same kind of compile-time table row as the Q4_K/Q5_K/
IQ4_XS/Q6_K entries beside it, and the file's rows have never carried an env switch.

**Release ladder** (tree `ee9b69be7`, canonical tip `122e314a3`, base `81a22ceb7` unchanged — a re-cut, not a re-base):

| gate | result |
|---|---|
| `scripts/validate-set.sh` | **PASS** — strict fresh-tarball apply (tree `ee9b69be7`), both optional artifacts alone green (`0100 c12c70595`, `0101 ada1d1a8d`, cumulative `4edb02adf`), Windows portability 2131 files, credit 39 handles / 79 rows / 0 debt, rung file sets **0 unexplained** vs r433, system-header closure OK, tree hygiene OK, closure **0 violations** |
| the `all` build at the tip (`~/bin/build-llama-rocm`, gfx1100 / ROCm 10.2) | **PASS** (653 files, no warnings from the changed TU) |
| coherence, same-seed greedy text | **identical**: r434 build vs r435 build, short + 900-byte prompts, plain and MTP, merged model plain == draft-mtp; MTP acceptance counts identical |
| `test-logits-width-probe RS=0` (the band's oracle) | **PASS** at P = 8 / 32 / 1024, worst maxdiff **0** |
| `llama-batched-bench -npl 1,2,4,8` (the verify-width instrument) | **PASS** — B=1 unchanged, B=2/4/8 all better (the §above) |
| `scripts/gate-prefill-logits.sh` | **PASS 0.000000 / 100.000 %** — base recorded from the r434 build (`79a21bc99`, PPL 5.9311), candidate `9447ef539` |
| `scripts/gate-optional-build.sh` (gate 47) | **PASS** — cumulative optional tree `4edb02adf`, `all` target, 622 s |
| `scripts/check-shlib-symbols.sh` | **PASS** — 24/24 libraries resolve every symbol |
| `scripts/check-gen-docs.sh` | **PASS** (no option moved) |
| `scripts/check-gpu-faults.sh` | **clean** — kernel journal 100 min + the text, MTP and census logs |
| **not run, with the reason** | the MTP four-axis protocol: no drafting, sampling or numerics change — text **and** acceptance counts are identical, and the verify-band axis is what `llama-batched-bench` measures directly.  gfx1151/gfx1201 arms: the rule is a compile-time table row gated on `MMVQ_PARAMETERS_RDNA3_0` plus a host-side census, adding no arch guard, no instantiation and no shared predicate, so it is inert there by construction (the census prints nothing).  `check-offline-tests.sh`: no option added/reordered and no upstream runtime policy replaced.  `gate-mixed-kv.sh`: the optional artifacts' bytes are unchanged (only re-based onto the new default tree) and the amendment touches no file they patch |

**Publishing.**  The fork branch was refreshed and force-pushed to `122e314a3` (tree `ee9b69be7`, 20 commits, checked
by `scripts/fork-refresh.sh --build --gates --push`), the delivery tag is `v18-81a22ceb7-r435`, and the images were built
off-host by the `radiance` watcher: `scripts/build-containers.sh --verify-only` reads **6/6 tags PRESENT** on
`sha256:4018d688740a`, every moving tag carrying this release.

**Re-cut artefacts.**  `patches/` (all 20 re-exported; `0003` amended — its message carries the r435 paragraph and
`Co-authored-by: icocoon <17640822+icocoon@users.noreply.github.com>`; the other 19 changed only in their `From` line,
because the amendment re-cut the chain), `rdna-boosts-all.patch`, `release.json` (`.tip 122e314a3`, `.tree ee9b69be7`,
optional trees `c12c70595`/`ada1d1a8d`, `optional_tree 4edb02adf`), `INVARIANTS.md` r435, `patches/README.md` `0003`,
`CONTRIBUTORS.md`, `DIAGNOSTIC.md` §43, and `benchmarks/2026-12-05-r435-rdna3-iq-two-row.md`.

**A measurement trap for the record.**  Two runs of the same 12 GiB model on one 24 GiB card OOM — and a HIP OOM at
`llama_init_from_model` looks exactly like a change-specific abort (`failed to allocate buffer for kv cache`, then a
core dump from the retry).  It happened once here because two arms were started from one tool call; the plain-on-merged
model arm was re-run alone and read the same hash as the draft-mtp arm.  One GPU, one arm at a time.

**Follow-up found while publishing r435: a re-run of the release workflow fixed the ASSETS but not the NOTE.**
The "Create or update the GitHub Release" step clobbered the assets on the update path and only passed `--notes` on the
create path, so the first tag push's body stayed in place after the corrected `release.yml` re-ran — r435 briefly
carried a tarball that ships `optional/` beside a note that still said "the temporary block `0300`".  The update path
now runs `gh release edit --title ... --notes "$notes"` too, and this tag's body was corrected by hand with the derived
text.  A release note is an artifact like the others: a workflow that can rewrite one of them on a re-run has to be able
to rewrite all of them.

## 261205.004 (r434) -- issue #435: the GTT store's fit check counted the FILE, so a Qwen4 split's on-demand PLE shard refused a 30 GiB APU; and `MOE_EXPERT_GTT=0` now removes the store's brakes

**The report.**  GitHub issue #435 (`@wouldntyouknow`): Ryzen 9 7940HS / Radeon 780M (**gfx1103**, built from source
with `-DGPU_TARGETS=gfx1103`), 30 GiB RAM on a UMA box (512 MiB carve-out, 26 GiB GTT), ROCm 10.2, `ulimit -l` at the
distro default of **8 MiB**, release **r432**.  Qwen4-35B-A3B split in two: shard 1 is the model (881 tensors,
14.16 GiB), shard 2 is `per_layer_token_embd.weight` alone (10.73 GiB).  `llama-cli -ngl 99 -lzm on -fa on -c 4096
-p "The capital of France is" -n 20 --seed 42 --temp 0` dies at load: `GTT expert store: this model cannot run with an
unlocked store` with **weights 25485.3 MiB**, MemAvailable 20062.1 MiB, the 90 % ceiling 18055.9 MiB, **shortfall
7429.4 MiB**, RLIMIT_MEMLOCK 8.0 MiB.  `MOE_EXPERT_GTT=0 MOE_EXPERT_GTT_MLOCK=0` only moves it to the *next*
refusal (`this model's weights ... do not fit in RAM ... streaming is not available here`).  Upstream Vulkan loads
the same files in ~14.7 GiB of GTT with ~0.6 GiB of the PLE shard resident.  They also sent the diagnosis and a
working local fix: `plan_gtt_expert_store` sums every tensor in `weights_map`, the `TENSOR_READ_LAZY` PLE table
included, and `MOE_EXPERT_GTT=0` is only consulted after the lock policy has already thrown.  Their numbers with the
fix (gfx1103, `llama-bench -lzm on -fa 1`, 3 reps, against upstream Vulkan b12977): **pp512 469 vs 345, pp2048 500 vs
357, tg128 28.1 vs 24.7**, seeded output identical.

**Reproduced here, exactly.**  This box is gfx1151 (Strix Halo, 123 GiB), so the reporter's ceiling was reproduced
rather than the box: a bind-mounted `/proc/meminfo` with `MemAvailable` = 26 GiB inside a mount namespace, plus
`ulimit -l 8192`, and the same model (Qwen4-35B-A3B **UD-IQ4_NL**: shard 1 20.1 GiB, shard 2 the 10.73 GiB PLE
table).  Pre-fix, **both** report paths fire: the lock policy reads `weights 31558.1 MiB`, ceiling 23961.6 MiB,
`shortfall 7596.5 MiB`, and with the store switched off the streaming check refuses with the wrong advice
(`-lme` was not given, which the operator would have passed).  Post-fix the same binary reports **20005.1 MiB
resident of 23961.6 MiB** with `(of which 10986.6 MiB is read on demand ... and is NOT resident)`, declines the store
(the correct branch: the model fits, so the tier is an optimisation) and runs.  The 566.4 MiB between the old and new
resident total is `blk.40.*`, an in-file MTP/nextn head the default load skips.

**The fix, in two halves plus one found on the way.**

1. **The fit arithmetic counts what a load makes RESIDENT, not the file** (block `0012`'s loader, consumed by block
   `0015`'s plan).  `weights_resident_bytes()` asks a mode cascade that `lazy_read::add()` shares (`whole_gate`), so
   the plan that decides what stays resident and the load that decides what to read row by row cannot drift: `on`/`auto`
   charge a `TENSOR_READ_LAZY` table 0 (its rows come from the read-only model mapping, i.e. reclaimable page cache),
   the managed reader charges its `LLAMA_LAZY_BUF_MB` buffer, and `off`/`mlock`/`mlockr` charge the whole table
   because they make it resident (measured: at the same ceiling both read 30991.7 MiB and still refuse, which is
   correct, because 30.9 GiB really cannot fit 23.96 GiB).  The arch is asked, not the name: gemma3n builds the same
   `per_layer_token_embd.weight` as a whole resident table, so a name-only test would UNDER-count it, the dangerous
   direction; a marking the predicate does not know is counted as resident with one warning.  The excluded bytes are
   printed on the decline/refusal lines, which is what makes the arithmetic checkable from a log.
2. **`MOE_EXPERT_GTT=0` removes every brake the STORE adds** (kept after asking: the maintainer's call was to keep
   this half).  It was read only at the store's open, so it could not avoid a lock-policy refusal that fires first.
   It is now read at the top of the plan and removes the sizing, the lock policy and the arena.  It does **not**
   remove the over-commit refusal for a model whose resident weights do not fit and that has nowhere to stream from
   (that guard is not a property of the store: 2026-10-19 measured 121 GiB resident + 13 GiB swap on a 123 GiB box),
   and that refusal now names the switch instead of advising `-lme`.
3. **An in-file MTP/nextn head the load does not ask for is not charged either** (same class, found while reading the
   same loop): with `load_mtp` false and a trunk present, `blk.<n_layer>` and up are `TENSOR_SKIP`.  Guarded on a
   trunk existing, because a STANDALONE drafter file is all head and excluding the only tensors a file has would
   switch the fit check off.

**Exactness.**  Same-seed greedy text, `prompts/code-python.txt`, `-n 32`: **`651 chars sha=0a6147fd1039`** on the
ceiling arm (`-lzm on`), the `off` arm, the `MOE_EXPERT_GTT=0 MOE_EXPERT_GTT_MLOCK=0` arm, the unconstrained arm, and
the **r433 build** at full memory.  The dense anchor `Qwen3.5-4B Q8_0` reads **`1c5d32ac537d`**, unchanged.  The lazy
arm's gate text is `610 chars sha=dd4c2604de5c` and `lazyon == lazyoff`.

**Release r434** -- `v18-81a22ceb7-r434`, base `81a22ceb7` (unchanged, no re-base), official blocks **18** + temporary
`0300`/`0301` = 20 default, tree `8e669436875a9991269306d41a8c49345b6d9dcb`, tip `79a21bc99`.  Two amendments inside
existing blocks (`0012`, `0015`), so a consumer's apply order does not change and no block was added or renumbered.
The optional artifacts were **not** re-cut (neither touches `llama-model-loader.*` or `llama-expert-gtt.cpp`), so
their sha256 is unchanged while the trees they produce move with the default tree: `0100` alone `2553b43ec`, `0101`
alone `5a0fc0110`, cumulative `81777b081f20e89b8976fa038990fc3266beaa36`, all re-derived by `validate-set.sh` check 8
and built by gate 47.

**Gates (this box, gfx1151 Strix Halo, ROCm 10.2).**

| gate | result |
|---|---|
| `scripts/gate-uma-experts.sh` (the change's gate) | **PASS 60/60, 0 failures** -- every arm one text `575 chars sha=4f29f1e4a4d6`, `ram` (123.4 GiB of weights, `-lme 60`) completes `570 chars sha=4cc5ad1b40a4`, `nolme` refuses; the new `lazyon`/`lazyoff` pair reads 20005.1 MiB resident with a 10986.6 MiB on-demand note against `lazyoff`'s 30991.7 MiB (the sum matches to the printed digit), one text; the pre-fix binary fails the three arithmetic checks (it prints no note at all) |
| the issue's own arms (26 GiB ceiling, 8 MiB lock) | **both pre-fix refusals reproduced** (`weights 31558.1 MiB`, `shortfall 7596.5 MiB`; then the streaming check with the `-lme` advice), **both arms run on the fixed build** with text `0a6147fd1039`; `-lzm off`/`mlock` still refuse at that ceiling, which is the correct answer, and so does `-lzm auto`, which
resolves to `off` on an iGPU under the default `--load-mode auto` (it reads 30991.7 MiB) -- the exclusion is
what the mode really does, not what the operator typed |
| `scripts/gate-prefill-logits.sh` | **PASS**: mean KLD **0.000000**, same-top-p **99.990 %** (base `rocm-10.2.0-gfx1151`, candidate build `79a21bc99`) |
| `scripts/validate-set.sh` | **PASS** -- strict fresh-tarball apply of 20 default + 2 optional patches, tree `8e6694368`, optional trees re-derived, Windows portability 2131 files, credit 38 handles / 78 rows / **0 debt**, rung file sets **0 unexplained** (files 2171, defines 217, envs 563, options 13 -- all unchanged), system-header closure OK, tree hygiene OK, closure **0 violations** |
| `scripts/check-gen-docs.sh` | **PASS** (`llama-gen-docs`, tip `79a21bc99`; no option added, so the three generated docs do not move) |
| `scripts/check-shlib-symbols.sh` | **PASS** (24 libraries in `build-rocm/bin`, every symbol resolved) |
| the `all` build at the tip | **PASS** |
| `scripts/check-gpu-faults.sh` | clean (run by the UMA gate over its own arms, and by the prefill-logit gate) |

Not run this release, with the reason: the MTP four-axis protocol (no decode kernel, fusion or speculator moved; the
paths this change can reach are the two refusals, and every arm's text is identical), `check-offline-tests.sh` (no
option added or reordered in `common/arg.cpp` and no upstream runtime policy replaced), the per-block build walker (a
bisect tool), and `gate-host-pool.sh` (the discrete tier's plan is untouched: `host_experts_total_bytes` is built from
the `exps` tensors only and has no fit-total comparison).

**Named, not fixed: the `--fit` pass still charges the PLE table in full.**  The fit's own model measurement is a
`no_alloc` probe load, where the marked table is created under the lazy reader's CPU buffer type and therefore reads
as its full 10.7 GiB in the fit's host row.  That estimate is **conservative** (it can only make the fit decline to
expand something it could have), it lands in the host row rather than the device row, and it moved no decision on the
reporter's shape: with `-ngl`/`-c` unset at the same ceiling the fit projects 43928 MiB against 121465 MiB free and
changes nothing.  Fixing it means exposing per-tensor residency to `common/fit.cpp`, which is a design change, not a
rider on a bug fix.

**Found and fixed while publishing (`.github/workflows/release.yml`).**  Two defects in the release packaging, both
older than this release and neither visible in CI's own green:
(a) `patches.tar.gz` carried `patches/` only while `SHA256SUMS` also listed `optional/*/01xx-*.patch`, so a
consumer's `sha256sum -c SHA256SUMS` on an extracted tarball reported two "No such file" failures, i.e. a broken
release by the only check it ships; the tarball now carries `optional/` and the assemble step verifies its own
`SHA256SUMS` before the upload, so a listed-but-unpacked artifact fails the release instead of the consumer;
(b) the release note's block line was hand-written and still said "plus the temporary block `0300`" fourteen releases
after `0301` joined the default apply (at r420), which made the note disagree with `N_DEFAULT`; the temporary blocks
are derived from `patches/03xx-*.patch` now.  r434's own assets were regenerated with the fixed recipe and re-uploaded
(`patches.tar.gz`, `SHA256SUMS`) and its note corrected, then re-verified from a fresh download: 24/24 checksums OK
and every patch's sha256 equal to `release.json`'s recorded value.  The workflow fix itself takes effect on the next
tag (a tag's workflow is read from the tagged tree).

**Container images.**  Built and pushed off-host by the `radiance` watcher (it polled the tag at 09:50 and reported
`pushed` at 09:54, ROCm 10.2, the one `full` image); `scripts/build-containers.sh --verify-only` reads **PRESENT for
all six tags** (`full-rocm-10.2`, `rocm-10.2`, `latest` and their base/release forms), every one of them
`sha256:932fb37c561b`, i.e. the moving tags carry THIS release and not r433's digest.

**Closed.**  The reporter was answered on the issue with the numbers above (including the `-lzm auto` caveat)
once r434 was tagged and the fork branch re-pushed, and #435 was closed as completed.

**Credit** `CONTRIBUTORS.md`: @wouldntyouknow, blocks `0012`/`0015`, issue #435, `register` (the layer-block form;
`patches/README.md`'s block notes carry the issue, which is what `check-credit.sh` checks).

**Re-cut artefacts.**  `patches/` (all 20 re-exported; `0012` and `0015` changed content, the other eighteen differ
only in their `From <sha>` line), `rdna-boosts-all.patch`, `release.json`.  Two rebase conflicts, both the same
one-line comment `0016` contributes to `llama-model-loader.h`'s `private:` block, resolved by keeping it beside the
new `whole_t` enum; the re-cut tree was then checked byte-for-byte against the tree the gates ran on
(`8e6694368` before and after).

## 261205.003 (no release) -- the Windows small-copy tax is a PLATFORM cost, not a portable one: nothing ships, the regime and the host-memory shape go to the `host-memory-unification` campaign

**The report.**  GitHub issue #434 (`@Radu0120`): r421, native Windows HIP (TheRock 10.3), RX 7900 XTX / gfx1100,
Qwen4-35B-A3B UD-IQ4_XS on one card, the stock `--n-cpu-moe N` path.  Per decoded token, per CPU-expert layer, two small
D2H copies feed the CPU split and one small H2D returns its output, and on Windows HIP every small copy pays ~40-70 us
of copy-engine handoff on top of the stream round trip: their micro-bench of one CPU-layer round trip reads 331 us with
DMA copies, 245 us with the copies done by a KERNEL through a pinned host range's device alias, and 232 us with no
transfer at all.  Their patch is two opt-in knobs, 183 lines over two files: `GGML_CUDA_ZC` (small copies through the
alias as a kernel) and `GGML_SCHED_FASTXFER` (skip 0-byte split inputs; fence async host-read inputs with an event
instead of a full backend sync; batch a CPU split's D2H inputs and sync once), +9 % decode at `-ncmoe 3` on 32k and
+6 % at `-ncmoe 0` with a draft, text byte-identical in every arm.

**What reproduces here, and what does not.**  The reporter's diagnosis is right and its *shape* is not the one their
patch names (`INVARIANTS.md`'s `no release` entry of this date has the table and the pins; gfx1201 / ROCm 10.2.0, 1 x R9700, 2026-12-05):

1. **The handoff does not reproduce on Linux.**  The same round trip is 28.8 us (DMA) / 32.0 us (kernel) / 27.9 us (no
   transfer) at 4 KiB, so the marginal transfer cost is 0.98 us with DMA and 4.14 us with a kernel copy, and two
   enqueued copies cost 5.9 us against 11.7 us.  Porting the `GGML_CUDA_ZC` arm would therefore be a ~4x regression on
   the copy it accelerates, on every Linux arm the delivery validates.  `GGML_CUDA_ZC`'s H2D half already ships in the
   delivery and has since the async-input ring: a pinned ring, its device alias, and ONE batch copy kernel for up to 64
   uploads (`ggml_cuda_ain_batch_kernel`, `GGML_CUDA_ASYNC_INPUT_BATCH`, default on) is the same trick in its batched
   form.  The reporter's box is the one to ask whether that path arms there at all (`-lv 4` prints `device ring:
   batched graph-input uploads on` when `cudaHostGetDevicePointer` works).
2. **The shape does transfer, and it is the campaign's.**  16 KiB, same box: a D2H into pinned host memory is 20.6 us
   against 31.9 us into pageable (`malloc`) host memory, and 16 copies batched into pinned slots behind one sync are
   5.0 us each.  That is `wip/host-memory-unification`'s lever in its latency-bound regime, and the campaign's §1 census
   had no row for it: `ggml_backend_cuda_get_tensor_async` is a bare `cudaMemcpyAsync` with no bounce and no residency
   rule, the one site where a pageable destination is the default, while its synchronous neighbours have bounced
   through the pin chunk since `GGML_CUDA_BOUNCE_MIN`.
3. **Their scheduler bits are measurable here and are not worth an ordering change at r432.**  The 0-byte inputs are
   real (33 in a 32-token `-ncmoe 8` decode).  The full backend synchronize is real too and bigger than expected: 2 per
   decoded token, 133 of them and 539 ms of host time across a 64-token decode, because our async-upload ring
   snapshots a host source at issue and nothing in the backend interface can say so, so the scheduler is right to be
   conservative.  Removing the drain was implemented and measured: **0.0 % end to end** (tg128 105.39 +- 0.43 against
   105.42 +- 0.58 t/s, pp512 4871 +- 213 against 4915 +- 197) because the GPU is the limit and the host waits elsewhere.
   A full-stream drain removed for a host that then waits on the same GPU is not a fix, and an ordering change in the
   hottest scheduler path is not worth a 0.0 % arm on this box.  It is recorded as the campaign's U7, where the ring
   is being re-shaped and the contract has to survive.

**Decision (the maintainer, 2026-12-05):** the campaign is the fix and it is already planned; nothing from issue #434
enters `patches/` at this point.  What the issue changes is the campaign, not the delivery: `wip/host-memory-unification/`
gains a second regime (latency-bound small copies, with the table above), a census row and a rung (**U7**) for the D2H
read direction, the platform axis (a Windows conclusion does not transfer, and the two Windows boxes we can reach are
how an arm gets measured there), and the ring's **snapshot-at-issue** contract as a constraint on U1.  The reporter's
patch stays Windows-local; if they attach the diff it becomes a `beta/` candidate for those two boxes (never in the
default apply), not a block.  `wip/CAMPAIGNS.md`'s row and `CONTRIBUTORS.md` are updated, and no `release.json` field
moves: this entry is documents only.  It was cut on the r432 tree and pushed after the r433 release above (which a
second host cut from the same r432 base for the KV-type campaign), so its r432-era statements hold; it claims **no
revision tag**, because nothing in the delivery moved and a revision number must not be spent on documents.  Its
engineering record is `INVARIANTS.md`'s `no release` entry of the same date.

**Owed.**  U7 in the campaign (the read direction's shape policy and the contract's interface statement); a reply to
the reporter with the numbers above and the campaign pointer; and, if they attach the diff, a `beta/` staging pass.

## 261205.002 (r433) -- the FA pair set is cut to the types that earn a pair: q4_1 and q5_0 dropped on a size/speed/quality measurement, and the band's fetch-ahead cannot rescue iq4_nl (REFUTED)

**Why.**  The delivery had compiled **nine** diagonal `GGML_CUDA_FA_QUANTS` pairs since r404 (and the container
five) -- chosen on the image's size budget and on issue #412's depth-loss alarm, never on a measurement of the
*types themselves*.  This entry settles it with one: bytes, decode speed at depth, and logit divergence per KV
cache type, on this box (`benchmarks/2026-12-05-kv-type-size-speed-quality.md` carries the tables and the
protocols).

**What was measured** (Qwen3.5-4B Q8_0 / wikitext, 16,374 scored tokens, mean KLD against a `-ctk f16` base of
the same build, at two cache depths; 27B Q4_K_M on 2 x R9700 `-sm tensor` for speed):

| type | bpw | mean KLD @2k | @16k | tg128 @d98304 |
|---|---:|---:|---:|---:|
| q8_0 | 8.5 | 0.000772 | 0.000920 | **27.73** |
| q5_1 | 6.0 | 0.002067 | 0.002779 | 26.60 |
| iq4_nl | 4.5 | 0.005893 | 0.007427 | 25.22 |
| q4_1 | 5.0 | -- | 0.009983 | 27.49 |
| q5_0 | 5.5 | -- | 0.005957 | 25.98 |
| q4_0 | 4.5 | 0.006136 | 0.011377 | 27.43 |
| f16 | 16 | 0 | 0 | 25.04 |

Three findings drove the cut: (1) divergence **compounds with depth and faster for the coarser types**
(q4_0 +85 % from 2k to 16k, iq4_nl +26 %, q8_0 +19 %); (2) **iq4_nl beats q4_0 at identical size** and the gap
widens with depth (+35 % at 16k), so the 4.5-bpw choice is a quality choice, not a wash; (3) **q4_1 and q5_0 are
dominated** -- q4_1 carries 11 % more KV than iq4_nl for a 34 % higher KLD at the same speed, q5_0 is beaten by
q5_1 on size, quality *and* 2.4 % decode.  PPL was tried first and is noise-limited at this class (+-0.18 at 65k
tokens); it mis-ranked iq4_nl, and the KLD is the number that stands (`INVARIANTS.md` r433).

**The refuted follow-up.**  `archive/work/fa-band-fetch-ahead-quant/` tested whether iq4_nl's -8 % decode at 98k
was a missing kernel variant (the band's `fetch-ahead` was instantiated for q8_0 only).  Prototype: a pair
predicate replacing the hard-coded `Q8_0` in `fattn-mma-f16.cuh` plus 3 iq4_nl TUs, symbols verified in the
`.so`.  Result **+1.1 %** (25.46 +- 0.01 against 25.18 +- 0.02, interleaved `-r 5`, text byte-identical,
prefill flat): the variant hides DRAM latency for raw K/V bytes, so it pays where rows are large (q8_0 272 B,
~13 %) and not where the kernel is dequant-bound (144 B, ~1 %).  Reverted; closing that gap needs a cheaper
iq4_nl dequant, not a variant toggle.

**The change.**  Block `0000` (`ggml/CMakeLists.txt`'s default) is now the **seven** pairs
`q4_0-q4_0;q5_1-q5_1;q8_0-q8_0;bf16-bf16;f16-f16;iq4_nl-iq4_nl;f8_e4m3-f8_e4m3`, with the reason in a comment
beside it; block `0017` re-adds the matching `docs/build.md` row.  Both dropped pairs keep every instance TU in
the tree (`-DGGML_CUDA_FA_QUANTS=q4_1-q4_1` restores them) and degrade to the documented F16-staging fallback
with a one-time warning -- verified: a `-ctk q4_1 -ctv q4_1` run prints the tile dispatcher's warning at `-lv 2`
and generates normally.  The image's five-pair set is unchanged (`CONTAINERS.md`, `.devops/rdna-rocm.Dockerfile`
comments updated to the new source set).  The r404 rule stands and is why the cut stops at two.

**Trap hit and recorded.**  The first export was cut from a `~/llama.cpp` chain still at r431 (the box had been
measuring on it while `main` moved to r432), so it silently dropped r432's block-0010 amendment -- `HC_UP_FUSE_K1`,
`HC_UP_ROWS8`, `GGML_CUDA_HC_UP_CENSUS` and 8 lines of its `test-backend-ops.cpp` hunk -- while the tree check
passed, because canonical apply and working chain agreed with each other.  **Gate 38 (`check-rung-file-sets.py`)
was the only thing that saw it** (`3 LOSS + 1 SHRUNK`); the chain was rebuilt from the current `patches/` at the
base and the cut redone.  `INVARIANTS.md` r433 item 8.

**Build cost** (gfx1201-only, same box/command set): **220 -> 172** FA template TUs, **363 -> 315** `ggml-cuda`
TUs, `libggml-hip.so` **641.0 -> 505.6 MB** (401.9 MB at the image's five), a clean `~/bin/build-llama-rocm`
7m47s / 118 min CPU.  The per-pair defines are target-global, so any change to the set invalidates ccache for
the whole backend -- a set decision is made once, not iterated.

**Verification.**  `release.json` regenerated (`v18-81a22ceb7-r433`, tip `22fef3835`, tree
`f7786681a90d0de15eac29d181be97a82e4645a6`, optional tree `addb58c2099969ca1371bdcda70a37b3c08117c5`);
`scripts/validate-set.sh` green (both optional artifacts still apply strictly on the new tree with their
sha256 unchanged, and check 8 re-verified their new trees); `scripts/check-rung-file-sets.py` 0 unexplained
(217 defines, 563 envs, 13 options preserved); block closure CLOSED; `check-shlib-symbols.sh` OK on all 16
libraries of the new build.


## 261205.001 (r432) -- issue #433: the qwen4exp fused up+collapse path takes low rank 256, and combine→mixer steps over weight VIEW nodes -- +13.0 % gfx1100, +7.4 % gfx1201, +5.4 % gfx1151 decode

**The contribution.**  `@mrkucuk` filed issue #433 with both halves as one patch against r423, already bit-exact on
their box (a W7800, gfx1100, ROCm 7.14): 32 unit cases, 1k/32k teacher-forced logits at 1- and 4-token batches with
graphs on and off, six greedy server texts plain and MTP2, a 500k-token haystack, and the Flash-Next/Qwen3.8
controls.  Their reading was that the patch is arch-generic, not a W7800 fix, and it is: the kernels are plain ALU
code on `QI8_0`/`VDR` constants that no arch overrides.

1. **The quantize-once up path admitted low rank 320 only.**  `hc_mix_up_collapse_q8`, its preload gate and the
   pre-quantized `v` all required `blocks_up == 10` (Flash-Next's 320).  Qwen4-35B-A3B is 256, i.e. `blocks_up == 8`
   and `calc_rpb(8) == 8` (`QI8_0` is 8, so `n_groups = 8*32*2/8 = 64`), so its 81 mixers per decode token took the
   generic `hc_mix_up_silu_dot<8, 8>` plus a separate collapse launch.  The rpb-8 row is reduced one warp per row with
   `lane = 4*kblock + phase` — the same tree as the rpb-16 reference blocks of `hc_mix_up_collapse_q8` (items
   `8*warp + g` and `8*warp + g + 64` map to rows `warp` and `warp + 8`) — so templating that kernel on `(BPR, MAXI)`
   and instantiating 8/2 is bit-identical, and `hc_mix_up_collapse_q8_rows8` (one `(row, phase)` per thread, the
   butterfly's g-levels in registers, two lane xors for the phase levels) takes the 320 kernel's place at 256.
   `GGML_CUDA_HC_UP_PRELOAD=0` stands the shape down; `GGML_CUDA_HC_UP_ROWS=0` selects the templated kernel.
2. **`ggml_cuda_hc_combine_mix_try_fuse` looked only at `nodes[i + 1]`.**  A post-#31028 GGUF stores
   `[hc_down | hc_inject]` as ONE tensor and `qwen4exp.cpp` slices it with two `ggml_view_2d`, so those VIEW nodes sit
   between HC_COMBINE and HC_MIX and only the head mixer fused: **1 of 80** combines per token.  The matcher steps over
   `ggml_cuda_is_view_or_noop()` non-empty nodes — the idiom `hyperconn.cu`/`gated_delta_net.cu` already use — and
   returns `k - i`, so the bit-identical `hc_mix_combine_rms_gamma_q8` serves **79 of 80**.
   `GGML_CUDA_FUSE_HC_COMBINE_MIX=0` still disables it.

Folded into **block `0010`** as one amendment (no new block, no renumbering, the maintainer's rule).  Block `0010` owns
`hc-mix.cu` and already touches `tests/test-backend-ops.cpp`, so the new op cases go there too.

**What the review added (all in the amendment).**  (a) **The `-DGGML_HIP_WARP_REDUCE_UPSTREAM` fallback**, which the
report itself names as the one condition `rows8` (and, latently, the 320 `rows`) does not survive: both keep the
butterfly in registers, i.e. the offsets 16,8,4,2,1 order of the RDNA DPP arm and the plain `__shfl_xor` fallback,
while that arm applies 1,2,4,8,16 and moves the last bits.  A build with it now takes the reference-block emulation
(which calls `warp_reduce_sum<32>`, i.e. whatever arm is compiled) instead of relying on a comment.  (b) **An
up-kernel census**, `GGML_CUDA_HC_UP_CENSUS=1` (INFO, `-lv 4`, one line per `(up kernel, n_tokens)`): every up kernel
this op can pick is bit-identical to the generic one, so an admission that silently stops matching reads the same
text — that is exactly how the shape went unexercised in the first place — and a bench delta is not reproducible
enough to be the oracle.  (c) **The op oracle at the shape**: `test-backend-ops` gains `2048/4/256` `HC_MIX` and
`HC_COMBINE_MIX` cases (40/40 and 18/18 now, from 30/30 and 13/13), so the new instantiation is graded against the CPU
reference by somebody other than the reporter.  (d) **`gate-hc-fusions.sh` gains the census arms** — the default must
name the class's own kernel (`up=lowrank256-rows8` at 256, `up=band320-fused` at 320) and the
`GGML_CUDA_HC_UP_PRELOAD=0` control must read the generic path with no fused line, graded against the file's own
`lowrank:` line (the `--types` helper now prints it) so a file with neither low rank reports instead of passing
vacuously.

**Exactness, re-measured here.**  Same-seed greedy text is **byte-identical to the r431 build in every arm** on all
three arches: gfx1201 3× `-sm tensor` on Qwen4-35B-A3B **Q8_0** (merged layout) `325 chars sha=ff201093826f` for plain, in-model
`draft-mtp` at n2 and n7, `PRELOAD=0`, `UP_ROWS=0`, `FUSE_HC_COMBINE_MIX=0` and `HC_UP_FUSE=0`; a 5.3k-token prompt
`218 chars sha=23ba4df84d86` for the default and all three kill switches; gfx1100 on **UD-IQ4_NL** `333 chars
sha=fbcf169a7d57` for plain, in-model MTP n7, an external `-md` MTP head, and the same three switches; gfx1151 on
the same **Q8_0** file `331 chars sha=356f123cd26e` for plain, in-model MTP n7, an external head and all three
switches.  **Draft
acceptance is identical to the last digit** (`0.19101 (17 accepted / 89 generated)`, `mean len 2.21`, per-position
`(0.786, 0.214, 0.071, 0.071, 0.071)` on both builds) — the cheapest proof that the whole verify band 1..8 is
unchanged.  The census proves each kernel really ran (`lowrank256-rows8` at nt 1,2,3,4,5,7,8; `lowrank256-emulated`
with `UP_ROWS=0`; `silu-dot-generic` with `PRELOAD=0`).

**Speed (interleaved, 3 rounds, `-r 5` (`-r 3` on gfx1151); the control is the same binary with both switches off).**  `tg128`, medians;
A = default, B = `GGML_CUDA_HC_UP_PRELOAD=0` (matcher only), C = B plus `GGML_CUDA_FUSE_HC_COMBINE_MIX=0` (pre-r432):

| box / shape | depth | A | B | C | A vs C |
|---|---:|---:|---:|---:|---:|
| gfx1100 7900 XTX, UD-IQ4_NL `-ncmoe 39` | 0 | **120.66** | 109.67 | 106.74 | **+13.0 %** |
| gfx1100 | 16384 | **104.52** | 95.46 | 93.98 | **+11.2 %** |
| gfx1201 3×, Q8_0 `-sm tensor` | 0 | **93.05** | 88.75 | 86.65 | **+7.4 %** |
| gfx1201 3× | 32768 | **82.23** | 78.31 | 76.60 | **+7.3 %** |
| gfx1151 Strix Halo, Q8_0 | 0 | **48.35** | 46.38 | 45.86 | **+5.4 %** |
| gfx1151 | 8192 | **46.35** | 44.57 | 44.09 | **+5.1 %** |

The matcher is +2.7 %/+1.6 % (gfx1100), +2.4 %/+2.2 % (gfx1201) and +1.1 %/+1.1 % (gfx1151) of it, the
low-rank-256 up path the rest.  Round spreads are under 0.5 % (gfx1100 A 118.53/120.66/120.72 and
104.05/104.52/104.75 against C 106.61/106.74/106.86 and 94.63/93.77/93.98; gfx1151 A 48.35/48.33/48.38 and
46.35/46.35/46.36 against C 45.86/45.85/45.89 and 44.07/44.09/44.09).  Rule 5's batched arm
(`-npl 1,4,8`, `-npp 512 -ntg 32`, 3 GPU `-sm tensor`): TG **60.70 / 244.53 / 390.41** against the control's
**57.65 / 212.00 / 313.62** (+5.3 / +15.3 / +24.5 %) with prefill flat (757/2915/3069 vs 768/2915/3061).  The report's +12-18 %/+11 % on a single W7800/Q8_0 is the same class on a device count where the
mixers are a larger share of the step.  Prefill is untouched by construction (both halves serve at most 8 tokens) and
the release's prefill-logit point is bit-identical.

**Release r432** — `v18-81a22ceb7-r432`, base `81a22ceb7` (unchanged, no re-base), official blocks **18** + temporary
`0300`/`0301` = 20 default, tree `28abd80ee9c95c471284a6da8269950f87ba7558`, tip `3067bb442`.  One amendment inside an
existing block, so a consumer's apply order does not change.  The optional artifacts were **not** re-cut (r432 touches
neither one's files): both still apply strictly on the new tree, so their sha256 is unchanged and only the producing
trees move -- `0100` alone `12840d042`, `0101` alone `28324352b`, cumulative `f5d2d671f`, all re-derived by
`validate-set.sh` check 8 and the cumulative tree built by gate 47.  **The container images were built off-host by
the worker** (`radiance`), and `scripts/build-containers.sh --verify-only` reads `PRESENT` for all six tags
(`full-rocm-10.2`, `rocm-10.2`, `latest` and their base/release forms), every one of them `sha256:a051ebff34bf`, i.e.
the moving tags carry THIS release.  Tier 1 CI is green on the tag (both the Validate and Release workflows).

**Gates (this box, gfx1201, ROCm 10.2, unless a box is named).**

| gate | result |
|---|---|
| `scripts/gate-hc-fusions.sh` (the change's gate) | **PASS on all three arches** -- gfx1201 (3 devices `-sm tensor`) `426 05c06ce6270b`, gfx1100 (1 device `-ncmoe 39`) `480 0b9ea5e9d394`, gfx1151 (1 device) `436 ee06dbd93f92`; every hard arm one text per box, the default == an explicit state, the numeric arms at their documented separation; census `up=lowrank256-rows8` + `up=silu-dot-generic` on the control on each; no GPU fault |
| `scripts/gate-hc-fusions.sh` on **Flash-Next** (`lowrank: 320`, 3 devices `-sm tensor`) | **PASS with the recorded anchors** (`fusedmixer/meta`), i.e. the 320 class and the band path are bit-identical to r431; census `up=band320-fused` |
| `test-backend-ops -o HC_MIX / HC_COMBINE / HC_COMBINE_MIX` | **40/40, 20/20, 18/18** on gfx1201, gfx1100 **and** gfx1151 (was 30/30, 20/20, 13/13 before the new shape cases) |
| `scripts/validate-set.sh` | **PASS** -- strict fresh-tarball apply, 20 default + 2 optional patches, optional trees re-derived and verified, Windows portability 2131 files, credit 37 handles / 76 rows / 0 debt, rung file sets **0 unexplained** (files 2164→2171, defines 214→217, envs 562→563 = the new census variable), system-header closure OK, tree hygiene OK, closure **0 violations** |
| `scripts/gate-prefill-logits.sh` | **PASS**: mean KLD 0.000000, same-top-p 100.000 % |
| `scripts/gate-optional-build.sh` (47) | **PASS** -- cumulative optional tree `f5d2d671f`, `all` target, 22 s (`0100`/`0101` apply strictly on the new tree, so their sha256 is unchanged) |
| `scripts/check-shlib-symbols.sh` | **PASS** (16 libraries, every symbol resolved) |
| `scripts/check-gen-docs.sh` | **PASS** (`llama-gen-docs`, tip `3067bb442`) |
| the `all` build at the tip | **PASS** |
| coherence, dense non-HC model | Qwen3.5-4B Q8_0 reads **`7e6229b260f6`** on 1 device and on 3 devices `-sm tensor`, the anchor recorded since r361 |
| `llama-batched-bench -npl 1,4,8` | TG +5.3 / +15.3 / +24.5 %, prefill flat (see the speed table) |
| `scripts/check-gpu-faults.sh` | clean (run by all three gate-hc-fusions runs, the 320 run and the prefill-logit gate over their own arms) |

Not re-run this release, with the reason: the MTP four-axis protocol (every arm is bit-identical by construction --
the census proves the same kernel runs, the text is unchanged on all three arches, and the draft-acceptance counts are
identical to the last digit, which is the verify band's own oracle), `check-offline-tests.sh` (no option added or
reordered in `common/arg.cpp` and no upstream runtime policy replaced), and the per-block build walker (a bisect
tool).  gfx1151 was **measured, not assumed**: the Q8_0 file runs there, the change is +5.4 %/+5.1 %, its census fires,
and its op oracles and its gate run pass -- which is also what confirms the report's reading that the patch is
arch-generic (plain ALU code over `QI8_0`/`VDR` constants, no arch branch).

**Not done, deliberately: a keep-at-Q8_0 rule for qwen4exp `hc_*` in `llama-quant.cpp`.**  The report notes that a plain
`Q4_K_M` requant would quantize the `hc_attn_*` tensors with the rest, which puts the file in the gate's CHAIN mixer
class and makes both fused paths unreachable (unsloth's UD recipes keep them at Q8_0; `llama-quant` has no `qwen4exp`
rule).  That changes what `llama-quantize` produces for every qwen4exp file and adds ~0.6 % of params at Q8_0, so it
needs its own re-quantized validation and the maintainer's call -- not a silent rider on a bug-fix release.

**Credit** `CONTRIBUTORS.md`: @mrkucuk, block `0010`, issue #433, `register` (the layer-block form; the block message
names them and `patches/README.md`'s block note carries the PR/issue, which is what `check-credit.sh` checks).

**Re-cut artefacts.**  `patches/` (all 20 re-exported; only `0010` changed content -- the other nine differ in their
`From`/index lines), `rdna-boosts-all.patch`, `release.json` (`.tree 28abd80ee`, `.tip` below, optional trees
re-derived), `patches/README.md` block `0010`, `CONTRIBUTORS.md`, `INVARIANTS.md` r432, `DIAGNOSTIC.md` §7.7 (the
census + the widened `UP_ROWS`/`UP_PRELOAD` rows), `ENVIRONMENT.md` §7.7, `MANIFESTS.md` gate row, `AGENTS.md`'s gate
table, `scripts/README.md`, `scripts/gate-hc-fusions.sh`, both optional READMEs, and
`benchmarks/2026-12-05-hc-lowrank256.md`.

---

## Archive index — days before today

| day | entries | ids | file |
|---:|---:|---|---|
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
