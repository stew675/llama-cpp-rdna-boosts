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




## 261204.017 (r431) -- issue #422's per-model `env` in a router preset (block `0017`), the staged-repoint restore the #423 measurements found (block `0012`), and the Inkling 2 Mini community config (issue #423)

**Issue #422 -- per-model environment in the router (`env` preset option).**  `@mjohanning99` and `@kapitalmouse`
submitted it as two self-contained patches (issue #422): the `env` option end to end, and the refusal of `env`
in a preset.ini downloaded from an HF repo.  Folded into **block `0017`** (the CLI/args surface + the generated
docs, F6/F7) as one amendment, no new block: the option is defined in `common/arg.cpp`, read by
`common/preset.cpp`, applied by `tools/server/server-models.{cpp,h}` and `server-models-sched.cpp`, and pinned by
`tests/test-preset.cpp` (a new upstream-style test, `ctest -R test-preset` green).

* A preset section may carry `env = NAME=VALUE` repeated; the entries are packed into one pseudo-option
  (`__PRESET_ENV`) and unpacked before a child is spawned, so one router runs models with different `GGML_*`
  settings.  `env = !NAME` removes an inherited variable, `env = NAME=` sets it empty, `[*]` and a model section
  merge **per variable** (the model wins), and `to_ini()` writes one line per entry so `GET /models` shows what a
  model will run with.  The router's own `LLAMA_SERVER_ROUTER_PORT`/`LLAMA_SERVER_ROLE` are refused, as are
  malformed names; every other preset option stays single-valued (a key defined twice in one section is now
  refused at load instead of silently taking the last value).
* A preset.ini that came from a Hugging Face repo may not carry `env` **at all** -- a remote file could otherwise
  set `LD_PRELOAD` in every child.
* The maintainer's additions: an `env` line that reaches a program which cannot re-exec itself (single-model mode,
  the system `config.ini`) is **ignored with a WARN** instead of silently doing nothing, and `tools/server/README.md`
  documents the option (including that the entries are echoed by `GET /models`, so no secrets).  No variable is
  added to `ENVIRONMENT.md`/`DIAGNOSTIC.md`: `env` is a preset key, not an environment variable.
* Verified end to end on the router: a three-section preset applied to a live child (`/proc/<pid>/environ` carries
  the global value, the model's override, the empty value, and has the `!NAME` variable removed), the cascade and
  the round trip by the unit test, `check-gen-docs.sh` clean (preset-only args are not in the generated tables).

**Found while measuring for issue #423, fixed in the same release (block `0012`): the pipeline's staged repoint
was never undone.**  `ggml_backend_sched_copy_input` points a split input's copy tensor into the staging ring for
the pass that consumes it, and nothing put the pointer back: the copy tensor is a PERSISTENT scheduler tensor, so
the next pass that does **not** stage that table copied into the ring's address -- outside the tensor's own buffer
-- and the upload failed (`hipMemcpyAsync: invalid argument`) or landed in a slot being filled for another table.
The entry now records the pointer it overwrote and `sched_pipe_unrepoint()` restores it once the split's compute is
ENQUEUED; `pipe_cur` is -1 for a split the pipeline does not stage, so a serial split can neither read nor repoint
a buffer that another split filled.

* Reachable in a documented configuration: `MOE_EXPERT_CACHE_MIB=0` (the cache-off kill switch) with host experts
  aborted on the FIRST prefill -- 35B-A3B Q4_K_M `-ncmoe 20 -p 64/-p 512` and Inkling IQ3_S `-ncmoe 6`, on every
  build up to r430.  The default (auto arena) masked it because the take-over serves the routed op and the copy
  never runs, which is why no gate saw it: none of them disables the cache.
* Verified: the crash arm now runs (pp512 1345 t/s, `tg64` 35.5), the default configuration is **bit-identical and
  speed-identical** -- the same-seed greedy text on Inkling IQ3_S `-ncmoe 6`, 35B-A3B `-ncmoe 20` at `-ub 2048` and
  `-ub 512`, a resident dense 4B, and a 3-GPU `-sm tensor` and `-sm layer` split (every hash unchanged); 53.23
  against 53.30 t/s and 105.85 against 105.80.
* A regression arm ships with this release: `gate-host-pool.sh` gains **`cacheoff`**
  (`MOE_EXPERT_CACHE_MIB=0`), which must run without a fault, must print **no** expert-cache arena line (the
  non-vacuity check -- with the switch ignored the arm would be the cache-on path again) and must give `ref`'s
  text byte for byte.  The delivery's gates never disabled the cache before this, which is why nothing saw it.

**Issue #423 -- the Inkling 2 Mini community config, and why the reported grid read as it did.**
`COMMUNITY-CONFIG.md` gains a per-shape section for `inkling2_loop` (GSQ-RCO IQ3_S, 10.63 GiB) measured here on one
R9700, gfx1201, ROCm 10.2 (`-t 8`, `-b/-ub 2048`, `-p 512 -n 128 -r 2`):

| arm | device (ctx 4096) | host experts | pp512 | tg128 | tg128 @ d16k |
|---|---:|---:|---:|---:|---:|
| resident | 10001 MiB | 0 | 1817 | 56.9 | 51.7 |
| `-ncmoe 6` (last 6 = the non-looping tail) | 7591 MiB | 2410 MiB | 1783 | 53.2 | 48.3 |
| `LLAMA_HOST_EXPERTS_FROM_END=0 -ncmoe 6` (first 6) | 8300 MiB | 1701 MiB | 1779 | 53.3 | 43.1 |
| `-ncmoe 7` | 7161 MiB | 2840 MiB | 1590 | 18.3 | |
| `-ncmoe 8` | 6771 MiB | 3230 MiB | 1460 | 11.7 | |
| `-ncmoe 12` | 5141 MiB | 4860 MiB | 1065 | 4.7 | |
| `-ot '[18|19|20-24].ffn_(up|down|gate)_exps=CPU'` (the same 6 layers, CPU backend) | | 2551 MiB | | 9.2 | |

The rules the section states: the host-expert TIER is worth **5.8x** decode over an `-ot ...=CPU` override of the
same layers (the override hands the routed op to the CPU backend); `-ncmoe` counts weight layers and takes the last
N, and only the non-looping groups (0-5, 18-23) are cheap to host, so **N <= 6** -- the looped weight layers 6-17
are visited three times per token and `-ncmoe 7` costs 53.2 -> 18.3 t/s.

The reporter's anomaly is that pattern family, not a kernel defect: `-ot` compiles to `std::regex_search`, an
**unanchored** match, and `[0-5]` is a character class, so `[0-5].ffn_(up|down|gate)_exps` hosts **16** layers
(0-5, 10-15, 20-23, 2642 MiB -- the same bytes the report quoted for "first 6"), six of them looped; `[0-9]` matches
**all 24** (4100 MiB, the report's "first 10"); and `[19|20-24]` is 5 layers, not 6.  Nothing reproduced here: on
this box those arms are monotone and the [0-5] arm's 9.2 t/s is simply what 16 hosted layers cost.  The section
documents the trap and the anchored spelling (`blk\.(0|1)\.`).

**Release r431** -- `v18-81a22ceb7-r431`, base `81a22ceb7`, official blocks unchanged at **18** (+ the temporary
`0300`/`0301` = 20 default), tree `97ed70e88`, tip `46188a79d`.  Both amendments are inside existing blocks (**no
new block, no renumbering**, the maintainer's decision), so a consumer's apply order does not change.  The optional
artifacts were re-cut onto the new tree: `0100` needed a **re-port**, not a re-cut -- its `ggml-backend.cpp` hunks
share the scheduler region this release corrects -- `sha256 dfbb2e89d`, tree `970a15a36` alone / `9ebf8ba3d`
cumulative; `0101` re-cut mechanically (`b5f40e4c8`, tree `b9f81f981`).  `scripts/validate-set.sh` green (checksums,
fresh-tarball strict apply, file-set reconciliation 2171 files / 215 defines, credit register, closure 0).

**Gates (this box, gfx1201, ROCm 10.2).**

| gate | result |
|---|---|
| coherence (same-seed greedy text, pre/post) | **identical** on 4 single-device arms (Inkling IQ3_S `-ncmoe 6` 141 chars `e15b8efb94c7`, 35B-A3B `-ncmoe 20` at `-ub 2048` and `-ub 512` 139 chars `e2dde701fc04`, dense 4B `d2ffb97ccb76`) and on 3-GPU `-sm tensor` and `-sm layer` (`e2dde701fc04` both) |
| `validate-set.sh` | PASS (base 81a22ceb7, 18 + 2 = 20 default, 2 optional, tree `97ed70e8`) |
| `check-gen-docs.sh` | PASS |
| `check-offline-tests.sh` (49) | RED on the two PRE-EXISTING failures only -- `test-quant-type-selection` (`TODO` #414) and `test-llama-context`'s `rollback`/`replay` group (`TODO` #425), the same set r421/r422/r430 recorded, plus the four environment-exempt ones.  No new failure; `test-preset` (new) and `test-arg-parser` pass |
| `gate-host-pool.sh` (21) | **PASS 61/61**, including the NEW `cacheoff` arm (text `83d058e8af9c` == `ref`, no arena line) |
| `gate-stage-keepup.sh` | **PASS** (12 checks; all three arms one text `bfe4242c6a53`) |
| `gate-prefill-logits.sh` | **PASS**: mean KLD 0.000000, same-top-p 100.000 % |
| `gate-optional-build.sh` (47) | **PASS** (cumulative optional tree `9ebf8ba3d`, `all` target -- owed because the `0100` re-cut edits the function block `0012` now corrects) |
| the `all` build at the tip | PASS |
| `check-shlib-symbols.sh` | PASS (16 libraries, every symbol resolved) |
| `check-gpu-faults.sh` | clean (run by `gate-host-pool.sh` and `gate-prefill-logits.sh` over their own arms) |

Not re-run this release, with the reason: the MTP four-axis protocol and `gate-spec-*` (no drafting, sampling or
numerics change -- the scheduler fix restores a host-side pointer and moves no value), `gate-loop-layer-split.sh`
(the repeated-layer placement is untouched; the Inkling arms above run it), and the per-arch arms on gfx1100/gfx1151
(the change is inert without the HIP staging transport -- `sched->pipe_on` is false everywhere else, and the same-seed
text is unchanged on every arm here).

## 261204.016 (r430) -- PR #429: the Inkling 2 decode set (three bit-identical fusions + two RDNA3_0 launch-shape items) into blocks `0011`/`0003`/`0001` -- +11.2 % gfx1201, +7.3 % gfx1100, +1.5 % gfx1151

**The contribution.**  `@briansp2020` sent five small self-contained patches (`wip/inkling-decode-r420/`, now `archive/work/inkling-decode-r420/`): (1)
`depth_mix_pre_f32`, the decode depth mix with every lane's loads of all rows issued before any add; (2) the Inkling loop
controller reading its cross-pass message column in place out of the depth-mix output (folding the `CONT` away); (3) a
`FILL` followed by an independent right `PAD` (the per-layer zero attention sinks and the padded relative-bias table) as
one launch; (4) the RDNA4 two-rows-per-block Q8_0 rule extended to RDNA3_0, with the row concat's even-segment
condition; (5) `ggml_cuda_rdna3_wave_stall_pad()`, the narrow gfx1100 wave-band pad.  Folded as amendments to the layer
blocks that own the code -- **no new block, no renumbering** (the maintainer's decision): the three fusions and their
kernels into `0011`, the two mmvq items into `0003`, the pad helper into `0001`.  All five apply ALONE and stacked on
r429's tree.

**Every claim re-measured here, and the headline is bigger than the submission's.**  gfx1201 (R9700, Inkling-2-Mini
**Q8_0**, `-fa 1 -ub 2048`, 3 alternating rounds): tg128 **41.28 -> 45.89 t/s (+11.2 %)**, pp512 flat (1831 -> 1823,
noise); the submission read +4.3 % (Q8_K_XL) / +7.0 % (IQ4_XS) on its own R9700.  gfx1100 (7900 XTX, **UD-Q4_K_M**,
which the maintainer fetched when the 26 GiB Q8_0 file would not fit 24 GiB): **55.82 -> 59.90 (+7.3 %)**, of which the
two mmvq items are **+3.1 %**; the submission's +7.6 % / +3.7 % / +1.2 % reproduce in magnitude.  gfx1151: the depth
mix alone **+1.5 %** (28.14 -> 28.56) and `0002`+`0003` **+0.6 %**, so **RDNA3_5 joins the depth mix's default set** on
this delivery's own measurement (the r428 precedent).

**Exactness.**  The one claim the submission could not show was the depth mix's bit-identity (it says its per-call
compare "is not in these logs"), so a test-only per-call byte compare was written for the review: both kernels into two
buffers, host `memcmp` on `ctx.stream()` -- **3097 calls, 0 mismatches** on gfx1201 (B 1-4, Q 1/3/4, T 1-8), with a
**plain-vs-plain control at 0 over 1193** (the control is what makes the number readable: a synchronous `cudaMemcpy`
on the legacy stream does not order against a non-blocking `ctx.stream()`, and a first attempt that used one reported
every arm as different).  Text: identical across default / each switch off / all five off on Inkling (Q8_0 on gfx1201,
Q4_K_M on gfx1100, Q8_0 on gfx1151), on gemma-4-26B-A4B and Qwen3.8-27B (gfx1201 and gfx1100), on a 5246-token prompt,
and on Inkling at 1 GPU and 2 GPUs `-sm layer` (373/378 chars; `-sm tensor` is refused by upstream for `inkling2_loop`,
so the split arm is the layer split).  Op level: `DEPTH_MIX` 22/22, `LOOP_CTRL` 4/4, `PAD` 37/37, `FILL` 10/10 on every
box.

**What the review added (all folded into the amendment).**  (a) **Censuses for the two RDNA3_0 items** -- the submission
shipped them with none, saying so for `0004`, which leaves a rule that stopped firing reading the same text; they now
print under `GGML_MMVQ_RDNA3_TWO_ROWS_TRACE=1` and the existing `GGML_CUDA_GRID_STALL_PAD_DEBUG=1`.  (b) The
`FILL`+`PAD` **kernel moved out of `ggml-cuda-try-fuse.cu`** (F4 is "arms only, no kernels", and a raw `<<<>>>` launch
in the dispatcher TU bypassed `ggml_cuda_kernel_launch`) into `inkling2.cu` as `ggml_cuda_op_fill_pad()`.  (c)
`INT_MAX` got its `<climits>` (an MSVC build hazard; `validate-set.sh`'s system-header check is what would have caught
it on a clang box only by luck).  (d) The **correction of one claim**: the PR says #397/r413 "made the pad RDNA4-only
and dropped the gfx1100 case without noticing" -- r413 was the same submitter's PR, folded deliberately on a measured
gfx1100 cost (an extra block is a tail round), and the new helper is a different, narrower rule.  The block message
says so.  (e) The five new variables are catalogued (`DIAGNOSTIC.md` §43, `ENVIRONMENT.md` §43 pointer), the
`GGML_CUDA_MMVQ_ROW_CONCAT` row gained the RDNA3_0 even-segment condition, `patches/README.md` has the three block
notes, and `CONTRIBUTORS.md`/the block messages carry the co-authorship.

**A measurement trap worth recording.**  With Inkling-2-Mini **Q8_0** on gfx1100 neither RDNA3_0 item fires at all (0
census lines): the whole dense stack is Q8_0 and the row concat stacks it into one ~201k-row launch, so the rule's
1024..4096-row window never matches (a probe showed the only Q8_0 single-column launch was 201024 rows).  With the
UD-Q4_K_M file the Q8_0 tensors are the attention projections (1024/2304/3072 rows at K 2304/3072) and both fire: 3
`MMVQ_RDNA3_TWO_ROWS` shapes and 576 `mmvq_rdna3_wave_pad` lines at `grid=(384,1,1) block=(32,8,1): 3072 waves of
3072`.  **A zero-census RDNA3_0 arm is a statement about the quant, not about the rule** -- and the gate's D section
needs a sub-Q8 file for that reason.  (The first Q4_K_M delivery to fingon was a truncated/stitched 16.6 GB file whose
sha256 did not match HF's; the empty generation it produced is what gave it away, and the gate's arm was re-run on the
verified file.)

**Release ladder** (tree `59fe2968e`, canonical tip `f57597c2b`, base `81a22ceb7` unchanged -- a re-cut, not a
re-base):

| gate | result |
|---|---|
| `scripts/validate-set.sh` | **PASS** -- strict fresh-tarball apply (tree `59fe2968e`), both optional artifacts re-cut and alone/cumulative green (`0100 1b0a06fa`, `0101 29e7f5e3`, cumulative `63b9f142e`), Windows portability 2124 files, credit 35 handles / 71 rows / 0 debt, rung file sets **0 unexplained** (blocks 22->22, files 2162->2164, envs 556->562, **6 new**), system-header closure OK, tree hygiene OK, closure **0 violations** |
| `scripts/gate-inkling-decode.sh` (gate 56, the change's gate) | **PASS on all three boxes** -- gfx1201: 5 text arms one hash, census 27/3/1, control 0/0/0, op oracle 22/22 + 4/4 + 37/37 + 10/10, RDNA3_0 items inert, journal clean; gfx1100: 6 text arms `189 chars sha=ae21fc72ff36`, **two-row 3 + wave-pad 576 lines**, text identical with both off; gfx1151: 5+1 arms one hash, RDNA3_0 items inert |
| `scripts/gate-grid-stall-pad.sh` (gate 23) | **PASS** (the new helper is a second mechanism; the gfx1201 pad's own default is untouched) |
| `scripts/gate-prefill-logits.sh` | **PASS 0.000000 / 100.000 %** -- base recorded from the r429 build (`96265d6dd`), candidate `f57597c2b`; journal and logs clean |
| `scripts/gate-optional-build.sh` (gate 47) | **PASS** -- cumulative optional tree `63b9f142e`, `all` target, 420 s |
| the `all` build at the tip (`~/bin/build-llama-rocm`) | **PASS** |
| `scripts/check-shlib-symbols.sh` | **PASS** -- 16/16 libraries resolve every symbol |
| `scripts/check-gen-docs.sh` | **PASS** (no option moved) |
| coherence, same-seed greedy text | Inkling one hash per box (see the gate above); gemma-4-26B-A4B and Qwen3.8-27B unchanged on gfx1201 and gfx1100; Inkling layer-split 1 and 2 GPUs unchanged |
| gfx1100 regression (the two RDNA3_0 items touch the shared mmvq path) | gemma-4-26B-A4B QAT Q4_K_XL tg128 **169.50 -> 168.93 (-0.34 %, every pair)**, Qwen3.8-27B NVFP4 **+0.2 %** (neutral) -- the submission's own -0.3 % reproduces; accepted as measured |
| **not run, with the reason** | `check-offline-tests.sh` (gate 49): no option added/reordered and no upstream runtime policy replaced.  The MTP four-axis protocol: no drafting, sampling or numerics change -- every arm is bit-identical by construction and by measurement.  `-sm tensor` arms for Inkling: upstream refuses `LLAMA_SPLIT_MODE_TENSOR` for `inkling2_loop` |

**Re-cut artefacts.**  `patches/` (all 20 re-exported; `0001`, `0003` and `0011` amended -- their messages carry the
r430 paragraphs and `Co-authored-by: bsp2020 <bsp2020@gmail.com>`), `rdna-boosts-all.patch`, both optional artifacts
re-cut onto the new tree, `release.json` (`.tip f57597c2b`, `.tree 59fe2968e`, `optional_tree 63b9f142e`),
`DIAGNOSTIC.md` §43 + `ENVIRONMENT.md` §43, `INVARIANTS.md` r430, `patches/README.md` blocks `0011`/`0003`/`0001`,
`CONTRIBUTORS.md` (one row, `co-author`), `MANIFESTS.md` gate 56, `scripts/README.md`, `AGENTS.md`'s gate table, and
`scripts/gate-inkling-decode.sh`.




## 261204.015 (r429) -- `gate-mixed-kv.sh` has never printed a verdict since r287: `set -u` and a `$T0` that was `$t0` aborted it at the fault check

Found while running optional `0101`'s own gate on the r428 optional build (the r428 amendment re-cut both optional
artifacts, so the artifact's gate was owed).  All thirteen of its arms passed -- `FLASH_ATTN_EXT` in three modes
(7717/7717, 7693/7693, 7693/7693), the W=1..8 width purity of q8_0/q8_0 and the three mixed pairs, four text arms,
two refusals -- and then the script died with `line 257: T0: unbound variable` and exit 1: the fault arm prints
`$T0`, the script sets `$t0` at line 113, and `set -uo pipefail` turns the typo into a crash.  It has been there
since the gate landed (r287, PR #312), so the gate has read red-by-crash on every run, including the r317/r287
records that cite it -- the verdict line was never produced, only the per-arm lines above it.

Fixed (`$T0` -> `$t0`), and the gate now reads **PASS: 14/14 checks** on the r428 optional build
(`BUILD=~/llama-scratch/build-rocm-fa12`, the mixed-pair configuration the gate requires) with its kernel-journal
arm included.  No patch, no tree and no fork branch changes with this: `release.json` keeps `.tip 96265d6dd` /
`.tree bfcbe3ff5` and the same per-artifact hashes, and the release exists so the fixed script is what a tag
carries.  Note for the next optional-artifact run: the gate needs a build configured with the mixed FA pairs
(`FA_QUANTS='...;q8_0-q4_0;q8_0-q5_0;q8_0-q5_1'`) -- the default build and `gate-optional-build.sh`'s build are
not that configuration, and the gate refuses them with the recipe rather than running vacuously.



## 261204.014 (r428) -- three more gemma4 decode fusions from PR #402: the attention tail, the V path and the next layer's input norm, each as one launch (block `0011`)

**The contribution.**  PR #402 (@briansp2020) adds three default-on, bit-identical, one-token-graph fusions on
top of #396 (r411): (1) `rms_norm_hub_f32` runs the post-attention norm + residual, the router input and the two
FFN input norms with their Q8_1 rows as ONE launch, with a `graph_optimize` reorder that moves those two FFN
norms behind the router MUL so the matcher can see them; (2) the plain V norm is deferred behind the Q chain so
V, K and Q project in one row-concat launch, and the pair launch itself normalizes the raw V row for heads of at
most 256 columns and writes both the norm's output and the cache row; (3) `rms_norm3_f32` also runs the NEXT
layer's input norm and its Q8_1 rows for one row.  Folded into block `0011` as an amendment; the contributor
keeps the block's `Co-authored-by:` trailer and a `CONTRIBUTORS.md` row.

**The review found the PR accurate on every claim it made, and short of the delivery's own bar in one place.**
Re-measured here at r428, on the stock r427 build and the PR build: tg128 **+13.0 %** gfx1201 (131.08 -> 148.15),
**+15.7 %** gfx1100 (168.99 -> 195.59), **+3.2 %** gfx1151 (52.61 -> 54.31), pp512 flat everywhere, **698 -> 499
kernel launches per token**; the contributor's own gfx1100 +9.0 % / R9700 +7.4 % are conservative (their model is
MXFP4, ours QAT Q4_K_XL).  Exactness: the contributor's test-only per-call byte compare reads **0 mismatches** on
all three arches (hub 667 / norm4 667 / vfold 575 calls on gfx1201 at 30 k tokens; 203/203/175 at 3.5 k on
gfx1100 and gfx1151, and 203/203 with a q8_0 cache), and text is byte-identical across default / switches-off /
each switch on the MoE gemma4 (both splits), a dense gemma4, a non-gemma4 control, a q8_0 cache and the MTP head.
**What was missing: not one non-vacuity census and no gate arm** -- a bit-identical fusion that stops firing
reads the same text as one that runs, which is the r411 (`GREEDY-PURITY.md` §116) lesson.  Added here: `NORM_HUB
ORDER` (the reorder, per graph build, deliberately NOT deduped because its first graph predates the common
logger) + `NORM_HUB FUSE`, `NORM4 FUSE`, `VNORM FOLD` (under the existing `QK_PAIR_CENSUS`), and the gate arms
that fire them, stand each of the four switches down, compare eight text arms per split, and keep the dense and
control arms inert.

**One default changed on this box's own measurement.**  The contributor gated the arch defaults to the two arches
they had bit-compared (RDNA3_0, RDNA4).  gfx1151 was bit-compared here with their test patch (0 mismatches) and
measures +3.2 %, so **RDNA3_5 joins the default set**; RDNA2/CDNA and the non-AMD backends stay off (`=1` is the
escape hatch, `=0` the kill switch), because a contraction difference there is a last-bit answer change and nobody
has compared it.  The contributor's reasoning stands for the arches it excludes.

**The gate owns its own flake now.**  The first extended run read `0.001035` mean KLD on the `-sm tensor`
prefill-logit point and 0.000000 on a re-run: the MoE expert heat-map sidecar is WRITTEN at exit, so an unpinned
two-process arm re-seeds a different arena and selects a different MoE kernel set (`GREEDY-PURITY.md` §89).  Every
arm of `gate-gemma4-decode-fusions.sh` now pins `MOE_EXPERT_HEATMAP=load` (the KLD arm through
`gate-prefill-logits.sh --pin`), and the gate's own header records why.

**Also in this release.**  The rung/file-set reconciliation reads 0 loss / 0 gone / 0 shrunk and 7 new (the six
env vars and the block's new content); `validate-set.sh`, the Windows portability scan, `check-credit.sh` (32
handles / 70 rows / 0 debt), `check-shlib-symbols.sh` (16/16), `check-gen-docs.sh`, `gate-prefill-logits.sh`
(0.000000) and the extended `gate-gemma4-decode-fusions.sh` (27 PASS) are green, and the prefill-logit gate also
carries the pin.  Both optional artifacts were re-cut onto the new default tree (`0100` 82e90c3df, `0101`
3977e1559, cumulative 0f379c532) and `gate-optional-build.sh` compiles the cumulative tree.  The honest scope:
the fusions are ONE-token graphs, so a batched decode (`-np 4/8`) is a multi-row graph and sees +3.3 % / +0.3 %
(`llama-batched-bench`), never the single-stream number.  Record:
[`benchmarks/2026-12-04-gemma4-decode2-fusions.md`](benchmarks/2026-12-04-gemma4-decode2-fusions.md).

## 261204.013 (r427) -- published: tag `v18-81a22ceb7-r427`, both CI workflows green, the fork branch at `bdee3b5b4`, the six image tags on one digest, and issue #420 answered and closed

The r427 release commit `8bab87e5` was tagged `v18-81a22ceb7-r427` (annotated) and pushed; both of the tag's
workflows read success (`Validate delivery set`, and `Release patch set`, which published `patches.tar.gz`,
`rdna-boosts-all.patch`, `release.json` and `SHA256SUMS`), as did `Validate delivery set` on `main`.
`scripts/fork-refresh.sh --gates --push --yes` re-cut `rdna-boosts` from the patches at `release.json.base`,
confirmed tree `d992dbd27` and tip `bdee3b5b4`, ran the shared-library symbol check (16/16), the coherence gate and
the prefill-logit gate (PASS against the recorded base), and force-pushed the personal fork
(`6d2678960 -> bdee3b5b4`, force-with-lease); `gh api repos/stew675/llama.cpp/branches/rdna-boosts --jq .commit.sha`
reads `bdee3b5b42d16382362d5eee19e43d0251923d8b`, equal to `.tip`.  The worker watcher on `radiance` picked the tag
up on its 16:10 tick and pushed in 5 min 23 s; `scripts/build-containers.sh --verify-only` reports **all 6 tags
PRESENT on one digest** (`sha256:e4b1ef110d6e`), the moving tags (`latest`, `rocm-10.2`, `full-rocm-10.2`) carrying
this release.  `check-gen-docs.sh` ok against `bdee3b5b4`; `check-credit.sh` 32 handles / 70 rows / 0 debt.
Issue #420 answered and closed as completed, with the measured
before/after table, the `-ts` spelling change for repeat-layer models, and the honest scope of the win (the split
buys fit and sane balance, never single-sequence throughput).


## 261204.012 (r427) — a layer split divides the layers that CARRY weights, not the cache slots: Inkling 2 Mini's 24 blocks run 12 of them three times, so the default split put every weight on one card (GitHub issue #420)

**The report.** @mjohanning99 measured Inkling 2 Mini (RX 9070 + RX 7900 GRE, IQ3_S) at 374 / 18.6 t/s
(pp2048 / tg128) on the default two-card layer split against 1463 / 58.2 on the 9070 alone, and a 15.9 GB
Q4_K_XL that "did not fit at all" on the pair.  They diagnosed it exactly right: `inkling2_loop` has 24 layers
with weights, layers 6-17 run three times, so `n_layer_all` is 48 cache slots, and `load_tensors()` shared the 48
SLOTS over the devices -- slots 0-23 (every weight layer, then the output layer) on the first card, slots 24-47
(the repeated passes' KV/conv state, over weights that live on the first card) on the second.  They supplied a
`layer_weights(il)` hook and the loader change, and named `metis16` as the same shape.

**Reproduced here** (gfx1201 x2, R9700 pair, Inkling-2-Mini Q8_0, q8_0 KV, `-fit off`, llama-bench pp2048/tg128
at depth 0), and it is worse than the report on a larger quant:

| arm | prompt | decode | model buffers |
|---|---|---|---|
| 1 card | 1718.30 +- 1.29 | 39.41 +- 0.21 | 26050 MiB on one card |
| 2 cards, default split, PRE-fix | 940.12 +- 1.26 | 18.73 +- 0.07 | 25581 + 469 MiB |
| 2 cards, `-ts 5.5,43.5`, PRE-fix (the report's workaround) | 1654.34 +- 2.16 | 39.29 +- 0.22 | (a boundary outside the loop) |
| **2 cards, default split, fixed** | **1580.53 +- 1.00** | **35.49 +- 0.03** | **13861 + 12190 MiB** |

The pre-fix pair also failed a compute-buffer allocation on the second test (`ggml_backend_cuda_buffer_type_alloc_buffer:
allocating 6726.46 MiB on device 0: cudaMalloc failed: out of memory`, then `failed to allocate ROCm0 buffer of size
6412008064`): the whole pipeline was squeezed onto one card.  Placement log: `load_tensors: layer N assigned to device`
now names 24 placement units and every looped slot reads `load_tensors: slot N reads weights layer M on device D`.

**The fix (block `0012`).**  `llama_model::layer_weights(int il)` -- `il` for every model that visits each layer
once, `layer_phys(il)` / `il % n_layer_phys` for `inkling2_loop` / `nanbeige` / `metis16`.  `load_tensors()` resolves
one device per placement UNIT (the layers that carry weights, then the output layer) and maps each cache slot onto
the unit whose weights it reads; `n_layer_weights()` is the count, so `-ngl`, `tensor-split` and the
`offloaded N/M` line all speak weight layers (`-ngl 13` reads `offloaded 13/25`, was `13/49`), and `--fit` asks the
same count through the new `llama_model_n_layer_weights()` (`common/fit.cpp`).  `-ncmoe`'s tail bound was the same
class of defect and is fixed with it: it asked for `blk.36..47` on a 24-block file and hosted **nothing** (`-ncmoe 4`
now hosts `blk.20..23`, verified with `GGML_STAGE_TRACE=1`).  `LLAMA_LAYER_WEIGHTS=0` is the pre-r427 placement
(`DIAGNOSTIC.md` §42) and is what makes the gate a positive oracle.

**The honest scope of the win.**  A layer split cannot make ONE sequence faster than one card: the layers are a
serial chain and each split boundary costs a copy plus a synchronize, so the ceiling is "the pair matches one card".
Measured: 0.92x the prefill and 0.90x the decode of one card, against 0.55x / 0.47x before.  A dense 27B Q4_K_XL
reads the same on both builds (1 card 1385 / 31.6, 2 cards 1335 / 26.6, pre-fix 1340 / 26.1), i.e. this change moves
only the repeated-layer placement.  What the fix BUYS is that any split behaves sensibly and that a file (or a
context) too big for one card fits two -- the reporter's Q4_K_XL case.

**Regression arms (2 GPUs, r426 build vs r427 build, one hash per arm).**  Qwen3.5-9B Q8_0: `-sm layer` and
`-sm tensor` both `bd53993610fc` on both builds.  Qwen3.6-35B-A3B UD-Q4_K_M (a 40-layer MoE with NO loops): `-sm
tensor` `b68f9d767515` and `-sm layer` `227f7a044de0` on both builds, and `-ncmoe 4` still hosts `blk.36..39`.  Inkling
2 Mini: 1 device == 2 devices default split == `-ts 13,12` (the same partition, spelled in weight units) at 283 chars
`1cf69424a03a`, two repeats each, with the heat map pinned; the kill-switch arm reads 269 chars `95d4cec16c80`, because
the misplacement also changes which device runs attention (`resolve_fused_ops: layer N is assigned to device ROCm1 but
Flash Attention is assigned to device ROCm0` on the pre-fix arm, none on the fixed one).  Greedy text is a
per-device-count reference here (`prompts/reasoning.txt` at `-n 48` reads 744 chars on 1 device and 745 on 2 on the
FIXED build, with the expert cache pinned off as well) -- so the gate compares one placement against itself, not 1
device against 2.

**Gate 55, `scripts/gate-loop-layer-split.sh`** (new): placement (every looped slot on its weights layer's device,
>= 25 % of the larger card's model bytes on the smaller one), the attention-device probe (0 cross-device FA warnings,
>= 1 on the kill switch), `-ngl 13` counting weight layers with the right slots on the CPU, the `-ts` spelling of the
default partition reading the same text across N repeats, and no GPU fault.  Negative-tested on the r426 binary:
6 failing checks.  PASS on the r427 tree with the numbers above.

**Also delivered with it.**  `validate-set.sh` green (applied tree `d992dbd27`, tip `bdee3b5b4`, both optional
artifacts re-cut onto the new tree: `0100` alone `ba3ae7e12`, `0101` alone `1ec023d90`, cumulative `c19b99dfd`;
the file-set reconciliation reports 0 loss / 0 gone / 0 shrunk and the one new env var).
`check-shlib-symbols.sh` 16/16 (the new public accessor is unconditional, so both configurations link).
`upstream/loop-layer-split/` carries the same change for unadulterated llama.cpp (without the env kill switch), because
this is upstream's code and upstream's bug.

**Credit.** @mjohanning99 supplied the diagnosis, the hook and the loader hunks; the delivery's part is the two
other repeated-layer architectures (`nanbeige`, `metis16`), the `n_layer_weights()` counting that `-ngl`,
`-tensor-split` and `--fit` need, the `-ncmoe` bound, the kill switch and the gate.  `CONTRIBUTORS.md` (`register`),
block `0012`'s note, `INVARIANTS.md` r427.

## 261204.011 (r426) -- published: tag `v18-81a22ceb7-r426`, both CI workflows green, the fork branch at `6d2678960`, and the container images verified

The r426 release commit `4326ffff` was tagged `v18-81a22ceb7-r426` (annotated) and pushed with the branch; the
tag's own runs both read success (`Validate delivery set` and `Release patch set`, which published
`patches.tar.gz`, `rdna-boosts-all.patch`, `release.json` and `SHA256SUMS` as release assets).  `scripts/fork-refresh.sh
--push --yes` re-cut `rdna-boosts` from the patches at `release.json.base` and force-pushed it to the personal fork
(`ae9886222 -> 6d2678960`, force-with-lease); `gh api repos/stew675/llama.cpp/branches/rdna-boosts --jq .commit.sha`
reads `6d2678960`, equal to `release.json.tip`, and the applied tree is the recorded
`76be2c24844b4a274de811dc5d99946748d43a84`.

The `radiance` worker watcher (cron, `rdna-container-watch.sh`) picked the tag up on its next tick, built the ROCm
10.2 line and pushed it in **4 min 30 s** (warm ccache and base images; the r425 build took 60 min cold) --
`build-v18-81a22ceb7-r426.log` in `~/.cache/rdna-containers/`.  `scripts/build-containers.sh --verify-only` then read
all **6** tags PRESENT with one digest (`sha256:c419a8e53222`), i.e. `latest`, `rocm-10.2`, `full-rocm-10.2`, their
`-81a22ceb7` aliases and both `-v18-81a22ceb7-r426` tags carry this release -- the check that r354-r358 would have
failed (issue #364), because a push's exit status is not proof.

## 261204.010 (r426) -- MMB HC16's corruption is FIXED: the strided UNARY producer published its BF16 slot and never filled it (issue #431); HC16 stays OFF by default because it is a numerics arm

**What was actually wrong.**  r425 shipped HC16 off on RDNA3_5 to stop issue #431's long-prefill corruption, and left
the cause open (`TODO` #427).  The cause is one producer: `ggml_cuda_op_unary` reserves the HC16 BF16 producer slot
(`ggml_cuda_mmb_reserve_auto` publishes `(root, data, n)`) and then, for a **non-contiguous** source, launches
`unary_op_kernel_strided` -- which since upstream PR #29781 split the unary kernels took neither `dst16` nor
`store_f32`.  The slot was published and never written, and the consumer GEMM (`mmb_bf16_activation`, keyed on
root/data/n) read **uninitialised memory** instead of converting the F32.  It is reachable on every qwen4exp prefill
because the merged `hc_down|hc_inject` layout (upstream #31028) makes `build_hc_mix` slice a row view and `ggml_silu`
of that view the HC gate GEMM's activation.  The delivery's producer support predates #29781's kernel split, so this
is an integration gap, not re-base damage; the merged layout is what made it reachable.

**How it was found (and what the campaign's hypothesis missed).**  An instrumented build showed the mark/slot crossing
to be *consistent*: every consumer hit its slot, no miss, no elided F32 re-converted.  The instrument that worked was
a bisect: with the F32 elision fully disabled the corruption is unchanged, and with the marking pass disabled it is
gone -- so the **copy** path was broken, not the elision, and a per-op filter named the UNARY producer.  That detail
is `INVARIANTS.md` r426 point 1, because it is the transferable lesson: for this class, bisect the producer, do not
trace the marks.

**The fix (block `0007` amendment).**  `unary_op_kernel_strided` takes `dst16`/`store_f32` and performs the same
`if (store_f32) dst[i] = ...; if (dst16) dst16[i] = unary_f2bf(v);` as the contiguous kernel (a strided *source*
still has a linear destination), and `ggml_cuda_op_unary` passes both for F16/BF16/F32.  Neutral when HC16 is off:
verified against the pre-fix binary on Qwen3.5-4B (identical greedy text).  `GGML_CUDA_MMB_HC16_SKIP_FILL`
(`DIAGNOSTIC.md` §10) keeps the pre-fix behaviour available as a fault-injection arm.

**The gate is now a positive oracle.**  `scripts/gate-mmb-hc16.sh` was re-cut in the same change, because the r425
version passed *because* `=1` corrupted and would have gone vacuous: `default` coherent (226 chars), `=1` coherent
**and byte-identical to the default** (sha `8e0ebf8cde80`), the `fault` arm (`SKIP_FILL=1`) corrupts (77 chars,
64 x `3` -- the r425 signature), the short raw control coherent, GPU journal clean.

**Numerics: the divergence is exactly one rounding, and HC16 stays OFF.**  The fused pre op reads the RNE-rounded
BF16 `xn`, worth mean KLD **0.015575 / 95.259 %** on the pinned point at ctx 1024.  An oracle arm (F32 `xn` rounded
in-register with the same RNE helper) reads **0.000000 / 100.000 %** against the shipped arm, so the machinery is
exact; a genuine same-kernel control (`-ub 1024` vs `512`, MMB on in both) reads 0.012270 / 95.886 %, i.e. the
divergence is the point's reordering band plus ~0.003.  By the maintainer's decision a divergent-numerics feature is
never a default, so `mmb_arch_cfg.hc16` stays 0 on every arch and the fix ships for the **opt-in** arm.

**Corrected win (the r425 +6.1 % was a 557-token arm measured on the corrupt build).**  Prompt eval, gfx1151
Qwen4-35B-A3B Q8_0, interleaved pairs: **73,466 tokens +4.4 %** (`=1` 1456.6/1450.9 vs `=0` 1392.0/1392.3 t/s),
**5268 tokens +8.5 %** (1404.0/1388.7 vs 1315.0/1260.0), 557 tokens +0.9 % (noise).  At 73K a bit-identical variant
(copies kept, pre op on F32) is +0.8 %, so the BF16 read is worth +3.6 %.

**Ladder.**  `validate-set.sh` green (applied tree `76be2c24844b4a274de811dc5d99946748d43a84`, optional trees
re-derived: 0100 `d1b95384`, 0101 `60b9fb09`, both `032fa89d`; the rung check reads 1 new env = the fault hook);
`check-rung-file-sets.py` 0 loss/gone/shrunk; credit and shlib scans clean; neutrality with HC16 off proved against
the pre-fix binary; the 73,466-token raw arm is coherent with `=1` (was 64 x `3`).  The full `all` build of the
amended tip is the release's own step (`fork-refresh.sh`).

**Records.**  `INVARIANTS.md` r426; `patches/README.md` blocks `0006` (the r425 note corrected: the cause was not
this block) and `0007` (the amendment); `DIAGNOSTIC.md` §10 (`GGML_CUDA_MMB_HC16` re-stated as an opt-in numerics arm
plus `GGML_CUDA_MMB_HC16_SKIP_FILL`); `MANIFESTS.md` gate 54 and the block-`0007` verification row;
`scripts/README.md`; `TODO` #427 closed; `archive/work/hc16-slot-lifetime/README.md` §9 (the bisect table, the oracle, every
measurement) with the unary fix and the re-cut gate as artifacts.  GitHub issue #431 carries the user-facing answer.

## 261204.009 -- wip: `hc16-slot-lifetime/` opened, the campaign to fix the HC16 slot/mark lifetime and re-enable it after r425 shipped it OFF

r425 (261204.008) made the HC16 marking passes read the per-device policy and set the RDNA3_5 arch row to 0, which
stops issue #431's long-prefill corruption but gives up the measured **+6.1 % prompt eval** the old arm held.  The
real defect -- the `DSV4_HC_PRE` consumer reading a BF16 producer slot the producer did not write for the long /
continuation graph -- is not localised, so it is now a self-contained campaign rather than an open thread:
[`archive/work/hc16-slot-lifetime/`](archive/work/hc16-slot-lifetime/README.md), indexed in `wip/CAMPAIGNS.md`.

The handover carries the code map (`ggml-cuda.cu`'s two marking passes, `mmb.cu`'s slot/mark lifetime, `dsv4-hc.cu`'s
consumer), the r425 measurements and bisect eliminations, a census plan for the producer/consumer/slot crossing, the
preferred fix order (consumer fallback -> slot identity -> mark lifetime), the verification ladder that must turn
`scripts/gate-mmb-hc16.sh` into a **positive** oracle (`=1` coherent and equal to `=0`), the ~+6.1 % measurement it
owes, and the guardrails (the first marking block does not fire; a true no-spec run and a long one-shot prefill both
reproduce; gfx1201 never reaches the arm).  `TODO` #427 stays open until the campaign's Step 5.  Nothing is applied
to `patches/`; HC16 remains OFF by default.

## 261204.008 (r425) — Qwen4-35B-A3B on gfx1151: a long prefill read a run of ONE character from the first decoded token (GitHub issue #431), fixed by shipping MMB **HC16 OFF on RDNA3_5** — the two HC16 marking passes now read the per-device policy instead of a hardcoded default

**The report.**  `@stew675`'s own Qwen4-35B-A3B Q8_0 `runme` on **gfx1151** (Strix Halo, 1 GPU) returned a run of `/`
after a ~71K-token prefill; reproduced here as **64 × `3`** from the first decoded token on the canonical
`prompts/prose-rdna-boosts.txt` chat (5268 tokens) and on a 73,458-token raw prompt, at every seed-42 greedy setting.
Shorter prompts are coherent.  Filed as **GitHub issue #431** before the bisect, because a second reporter
(`@mjohanning99`, a 7900 GRE + 9070 tensor split) reported the same shape; that report is **not yet confirmed as this
class** — the thread asks for the release and whether r424 changed it, and a tensor-split arm is not reachable on this
one-GPU box.

**The bisect, and what it excluded.**  MTP on/off, `-ub` 512/2048/3072, 1 vs 2 slots, `--kv-unified` on/off, f16/q8_0
KV, `LLAMA_FUSED_HC_MIX=0/1`, `--ctx-size 8192` vs 262144, `--load-mode none`, `--lazy-mode off`,
`LLAMA_QSA_OFF=1` (dense, no indexer), forced dense QSA decode, `GGML_CUDA_QSA3=0`, `LLAMA_KQ_MASK_DERIVED=0`,
`GGML_CUDA_GDN_CHUNKED=0`, `GGML_CUDA_FA_KV_NATIVE=0`, `GGML_CUDA_DISABLE_GRAPHS=1`, `GGML_CUDA_MMB_ROUTED=0`,
`GGML_CUDA_MMB_DENSE=0`, `GGML_CUDA_MMB_F32SPLIT=0`, `GGML_CUDA_MMB_TALL=0`, `GGML_CUDA_MMB_CACHE=0`,
`GGML_CUDA_MMB_HC16=0` and no-spec all failed to fix it; **`GGML_CUDA_MMB=0` and `GGML_CUDA_MMB_HC16=0` both did**.
A ~600-token prompt is coherent; a chat whose user content is a >=512-token continuation chunk, a 5268-token chat and a
73,458-token raw prompt all fail, and the failure survives on a single-context graph, so it is a **long-prefill HC16**
defect, not the QSA arm, not the MTP draft and not continuation-only.

**The mechanism.**  The qwen4exp hc gate is a dense MUL_MAT `[K=320, M=10240]`.  On gfx1151 MMB's HC16 path writes a
BF16 side copy into a pinned producer slot and skips the F32 output; the fused `DSV4_HC_PRE` consumer reads the slot.
With HC16 on, a long prefill's first decoded token is a run of one character.  The two HC16 marking passes in
`ggml_backend_cuda_graph_optimize` read `getenv("GGML_CUDA_MMB_HC16")` with their **own default of 1**, so the arch
row alone could not have switched the feature off: the fix reads `ggml_cuda_mmb_hc16()` (the per-device policy, env
override first) in both passes and the RDNA3_5 arch row is 0.  `GGML_CUDA_MMB_HC16=1` remains the A/B control and
still reproduces the corruption.  The exact slot/mark lifetime is **not** localised (the first marking block does not
fire; the activation-slot path does) — `TODO` #427.

**The change.**  Block `0006` (three files): `mmb.cu` (the per-device `hc16` row is 0 and `ggml_cuda_mmb_hc16()` is
exported), `mmb.cuh`, and `ggml-cuda.cu` (both marking passes call the wrapper, replacing the hardcoded env default).
New gate **54** `scripts/gate-mmb-hc16.sh`: the shipped default must be coherent (non-empty, no run of 8), the
`GGML_CUDA_MMB_HC16=1` arm must reproduce the corruption (run >= 32 — the non-vacuity control, no pre-fix binary
needed), and a short raw control with `=1` must be coherent; it refuses a non-gfx1151 device or a non-qwen4exp file
so it cannot pass vacuously.  `MANIFESTS.md` gate 54, `scripts/README.md`, `DIAGNOSTIC.md` §10, `INVARIANTS.md` r425,
`TODO` #427, `patches/README.md` block `0006`.

**Verified.**  `gate-mmb-hc16.sh` **PASS** on the r425 tip: default `226 chars`, no run; `GGML_CUDA_MMB_HC16=1`
`77 chars` with a **64**-character run of `3`; short control `266 chars` coherent; every arm's log free of
abort/fault, GPU journal clean.  The 73,458-token raw arm reads coherent text on the default and `3`s with `=1`.
Cost of the correction, measured on a 557-token raw arm (2 interleaved pairs): HC16 on **1033.07 / 1033.86 t/s** vs
the shipped off **976.03 / 971.47** — the control is **+6.1 %** prompt eval, so this is a correctness trade, not a
win.  The whole-set `all` build is clean; `scripts/validate-set.sh` green (tree `87b7962e`, the 2 optional artifacts
re-derived at `c8cc1d79` / `c9c42bde`, cumulative `46e3a3e9`); the per-block walker is not owed (r332).

**Release.**  `v18-81a22ceb7-r425`, base `81a22ceb7`, 18 official + 2 temporary = 20 default blocks, 2 optional,
tree **`87b7962e5f997cdef4d2fcae4476d905011b7424`**, default tip **`ae9886222`** (the canonical re-cut from `patches/`; the working chain in `~/llama.cpp` was `5140ffeb7`, same tree), optional tree
`46e3a3e9e212a515d5c599dcd378e69b4966be6a`.  The tag/publication steps (release assets, fork refresh, worker image
push) follow the r424 sequence; the fork tip and the 6/6 image tags are checked after they run, never inferred from a
push exit status.

## 261204.007 (r424 published) -- tag, four assets, both CI runs green, the fork tip read back, and 6/6 image tags on one digest

**Published `v18-81a22ceb7-r424`** (tree `7e6c4de5edbc080c935ba50b3094b1a198f4260c`, default tip
`d3f15dad0c00a1f0d46d40f61fda566bbc18c52a`; `rdna-boosts-all.patch` sha256
`4142c95a8c57897ae0b8aa81d97de5056c0606142cfca2e20df85b0ec1a2dc95`):

* Tag pushed; the `Release patch set` workflow completed in **24 s** and attached the four assets --
  `rdna-boosts-all.patch` (downloaded back and equal to `release.json`, sha256 `4142c95a8c57`), `patches.tar.gz`,
  `release.json`, `SHA256SUMS`.
* `Validate delivery set` green on both `main` (`8ae13707`) and the tag -- tier 1 re-ran the strict apply on a fresh
  tarball, the Windows lints, the credit register (32 handles, 69 rows), the file-set reconciliation (1 new: the
  `LLAMA_META_VIEW_SLOT_ROLE` diagnostic, 0 unexplained) and the block closure.
* **Fork branch read back**: `gh api repos/stew675/llama.cpp/branches/rdna-boosts --jq .commit.sha` =
  `d3f15dad0c00a1f0d46d40f61fda566bbc18c52a` = `release.json.tip`, after `scripts/fork-refresh.sh --build --gates
  --push --yes` re-cut it from `81a22ceb7` (lease read `5cd9881e3`) and matched the tree.
* **Container images published off-host** by the `radiance` watcher and **verified to resolve**:
  `scripts/build-containers.sh --verify-only` reads **6/6 tags PRESENT at one digest, `sha256:ece897ba0846`** -- both
  the release tags (`full-rocm-10.2-v18-81a22ceb7-r424`, `rocm-10.2-v18-81a22ceb7-r424`) and every moving tag
  (`full-rocm-10.2`, `rocm-10.2`, `full-rocm-10.2-81a22ceb7`, `latest`), so the moving tags moved off r423's
  `sha256:15a6f4e5700f`.  The verify is the proof, not the worker's exit status (GitHub issue #364).

* **GitHub issue #430 answered and closed.**  The reply names the mechanism, states that the fused mixer keeps its
  default (nothing disabled, no kernel changed), and carries the measured arms: default `plain` == default
  `draft-mtp` byte-identical, the `LLAMA_FUSED_HC_MIX=0` pair likewise, and the pre-fix role slot incoherent.  It also
  says why `scripts/gate-spec-purity.sh` could not have caught this (its model's hc tensors are the separate layout,
  so nothing is ever registered).  Closed after the maintainer confirmed it by hand on the release build (no
  `LLAMA_FUSED_HC_MIX=0` workaround, and faster); the reporter's 2x gfx1100 box is the outstanding outside arm, offered
  in the reply but not owed -- the defect reproduces on 2x gfx1201 here.  `@vineetskumar`'s row is in
  `CONTRIBUTORS.md`.

**Gate 49 (offline ctest) stays RED on exactly the two pre-existing tests** -- `test-quant-type-selection`
(`TODO` #414) and `test-llama-context` (`TODO` #425, deterministic on this box: 148 passed / 6 failed of 154 in the
`rollback`/`replay` groups) -- plus the four environment-exempt python/vocab tests.  No new failure: the pair is the
same set r421/r422/r423 recorded.

**Record.** This entry; 261204.006 (the fix and its verification); the gate table in `MANIFESTS.md` (gate 53);
`patches/README.md` block `0016`.

## 261204.006 (r424) — MTP read incoherent on Qwen4 under a 2-GPU `-sm tensor` split (GitHub issue #430), fixed by making the Meta backend's view slot a CONTEXT IDENTITY: the merged-layout hc weight views are the delivery's only per-graph view of a model-buffer tensor, and a target plus an in-model draft shared one pair of view containers

`@vineetskumar` reported Qwen4-35B-A3B Q8_0 going incoherent with `--spec-type draft-mtp` under a two-GPU `-sm tensor`
split, with the isolation matrix that made it a bug rather than a near-tie: coherent on `-sm layer`, without a
speculator, and with n-gram only; incoherent with MTP alone, at draft depth 1, with graphs disabled and with
`GGML_CUDA_ALLREDUCE=none`; and **coherent with `LLAMA_FUSED_HC_MIX=0`**, matching plain decoding byte for byte over
192 tokens.  Reproduced here on 2x gfx1201 (his box is 2x gfx1100): `The isT isT isT` from the first verify step, the
same text under every mixer sub-kernel arm, the same text with the slab, the narrow-2 routing and CUDA graphs off, and
the plain/verify width probe clean — i.e. the values were right in every graph a single context built.

**Mechanism.**  A `-sm tensor` multi-device is ONE "Meta" backend over the sub-devices, and a view llama builds over a
tensor living in a MODEL (Meta) buffer is registered in a per-BUFFER rotating pair of "compute" containers **keyed by
the view's address**.  The buffer is the model's, so every context built on it shares the containers, and the backend
keeps one pair per VIEW SLOT on the "one live graph" assumption.  The slot was derived from a ROLE
(`ggml_backend_meta_set_view_slot(alt ? 1 : 0)`, posted only from `sched_alt_select`, and only after its
"already in this state" early return), so a target and its in-model MTP draft both posted slot 0.  The addresses a
graph-local view is registered at are recycled by the next graph of the same shape, so the pointer-keyed lookup does
not miss — it SUCCEEDS and hands back the other context's per-device tensors.  The trigger is `build_hc_mix`'s slice of
a post-#31028 **merged-layout** GGUF (`hc_*_down_inject`, so `w_down == nullptr` and the mixer slices `w_down_f` /
`w_inject_f` per graph): the delivery's only per-graph view over a model-buffer tensor.  The chain GEMMs the merged
tensor whole and `ggml_cont`s only a *result* slice, which is exactly why `LLAMA_FUSED_HC_MIX=0` hid it — and why
`scripts/gate-spec-purity.sh`, whose claim is "a speculator may not change the model's own text", passed through it
(its model is a separate-tensor hc file, so no registration happens).

**Fix, block `0016`** — the withdrawn block 17's repair, ported (`wip/prefill-decode-arms-v2/steps/STEP-4-...` +
`STEP-7e-...`; `INVARIANTS.md` r355-wip / r806 are the same defect seen from that campaign): `thread_local` slot,
8 slots (four context pairs) from a process-wide allocator released in `~llama_context`, each context owning
`meta_slot_base`/`+1`, and the slot bound in `sched_reserve()`, in `sched_alt_select()` **before** its early return,
and at the top of `graph_compute()`.  `LLAMA_META_VIEW_SLOT_ROLE=1` posts the pre-fix role slot as a
bug-reproduction diagnostic so the new gate's non-vacuity arm needs no pre-fix build.  Not a fusion change: the fused
mixer stays on by default, as the maintainer asked.

**Verified** (Qwen4-35B-A3B Q8_0, 2 devices `-sm tensor`, `--spec-draft-n-max 2`, bf16 KV, seed 42, temp 0,
`-n 256`, spread-aware via `scripts/textbasin.sh`): the default `plain` == default `draft-mtp` **byte-identical**
(`605 chars sha=90e87cad6783`), and the `LLAMA_FUSED_HC_MIX=0` pair likewise (`499 chars sha=101eef03d01e`); the
role-slot arm reads `513 chars sha=7b43be841b7c`, in none of those basins, so the arm is not vacuous.  The fused arm
and the chain are a documented **numeric arm pair** (`INVARIANTS.md` r309) and therefore read *different* texts on a
correct build — at `-n 32` all three agree (`156 chars sha=ecad54757071`) and by `-n 64` they separate (chain 311
`4de875d5fea8` vs fused 337 `775c76112e0f`, `gate-hc-fusions.sh` on this very file, which now classifies it as
`FUSED-capable mixer (merged hc_attn_down_inject Q8_0, post-#31028 layout)` — a class no box here could previously
produce), so the gate states purity per configuration instead of asserting fused == chain.  Also: the 3-device arm
reads one text across `plain`/`draft-mtp`; `-sm layer` untouched; the server path (`/completion`, 2 slots,
`--cache-idle-slots`, `--no-kv-unified`, `-ot per_layer_token_embd.weight=ROCm0`) answers coherently; the Flash-Next
GSQ-RCO IQ3_S + external shared MTP head shape (3 devices `-sm tensor -mg 0`, the campaign's own reproducer) keeps
`plain` == `draft-mtp` (`176 chars sha=a9f95990b8ee`); `gate-spec-purity.sh` PASSes 3-device `-sm tensor` (both
caches, four axes, both width-probe prefixes); `fork-refresh.sh --build --gates` PASS (tree `7e6c4de5`, shlib symbols,
coherence, prefill-logit **0.000000 / 100.000 %**); `gate-optional-build.sh` (gate 47) PASS on the cumulative tree;
GPU journal clean.  New gate `scripts/gate-meta-slot.sh` (gate 53) — it refuses a separate-tensor, non-hc or
single-device runtime rather than pass vacuously.
`scripts/validate-set.sh` green (2 optional artifacts mechanically re-cut; the rung reconciliation reads 1 new env var,
`LLAMA_META_VIEW_SLOT_ROLE`, documented in `DIAGNOSTIC.md` §3).

## 261204.005 (r423 published) — tag, four assets, both CI runs green, the fork tip read back, the worker's 6/6 image tags on one digest, and PR #427 merged, answered and de-stubbed

**Published `v18-81a22ceb7-r423`** (tree `86d8e75efedfdf3de8746998e7206354877bfed8`, default tip
`5cd9881e36bc45b012deea83eea654dc27e0c323`):

* Tag pushed; the `Release patch set` workflow completed in **26 s** and attached the four assets -- `rdna-boosts-all.patch`
  (sha256 `1c191851572fab71b3b03521addb8fa29cbdb6eb1ebc7ddd74501eebaafeae44`, read back from the release and equal to
  `release.json`), `patches.tar.gz`, `release.json`, `SHA256SUMS`.
* `Validate delivery set` green on both `main` (`c479565c`, 1 m 53 s) and the tag (1 m 48 s) -- tier 1 re-ran the strict
  apply on a fresh tarball, the Windows lints, the credit register (31 handles, 68 rows), the file-set reconciliation
  (2 new, 0 unexplained) and the block closure.
* **Fork branch read back**: `gh api repos/stew675/llama.cpp/branches/rdna-boosts --jq .commit.sha` =
  `5cd9881e36bc45b012deea83eea654dc27e0c323` = `release.json.tip`.  `scripts/fork-refresh.sh --build --gates --push
  --yes` re-cut it from `81a22ceb7`, matched the tree, re-ran the build, `check-shlib-symbols.sh` (16/16), the coherence
  arm (4B `1c5d32ac537d`) and the prefill-logit gate (**0.000000 / 100.000 %**) before the force-with-lease push (lease
  read `52122ad41`).
* **Container images published off-host** by the `radiance` watcher: it picked the tag up on its 08:20 poll and pushed
  at **08:24:17**.  **Verified to resolve** -- `build-containers.sh --verify-only` reads **6/6 tags PRESENT** at one
  digest, `sha256:15a6f4e5700f`, with every moving tag (`full-rocm-10.2`, `rocm-10.2`, `latest`) carrying this release
  and so moved off r422's `8fafedb8ffeb`.
* **PR #427 merged** (`--rebase`, so the contributor's own commit is in the history) and **answered** with the
  assessment, the reproduced/not-reproduced split and the two fold changes.  Because the promotion landed *before* the
  merge, the `wip/ple-advise-once/` copy the merge brought in was removed in the next commit
  (`ple-advise-once: the merged wip/ copy goes -- the record is archive/work/ple-advise-once/`), so no stub is left
  behind; that commit's CI is green (1 m 43 s) and the merged-wip commit's run was auto-cancelled by concurrency, which
  is expected for two pushes a minute apart.

**Not outstanding for this release.**  Gate 49 remains RED on the same two PRE-EXISTING tests (`TODO` #414,
`TODO` #425) as r421/r422, with no new failure; the submitter's full cgroup pressure arms are owed nothing here
because the counter's cgroup behaviour was verified directly (`INVARIANTS.md` r423 fact 2).

**Record.**  This entry; the r423 gate table and the delivery mechanics in 261204.004; PR #427's comment thread.

## 261204.004 (r423) — the host PLE gather hints each table page once (block `0012` amendment, contributor PR #427): 34 % of the `madvise` calls dropped, and a submitted 3-4 % that reads 0.7-1.0 % here

`@overdoingism` submitted (`wip/ple-advise-once`, PR #427) a patch for the **qwen4exp host-table PLE gather**:
`llm_graph_input_ple::set_input()` called `madvise(MADV_WILLNEED)` once per gathered row group, ~33k calls per
2048-token ubatch, which is 15-25 ms of host time per ubatch once the pages are resident — serial, ahead of the gather
fan-out, i.e. while the GPUs idle between ubatches.  The patch keeps **one bit per page** on the model and gives each
page once, forgetting the marks whenever `/proc/vmstat` reports file-page reclaim (or cannot), so a box short of RAM
keeps the per-row path `wip/ple-residency` measured as load-bearing (removing that loop costs 40 % of prefill).

**The assessment split in two, and the split is the record.**  The mechanism reproduced exactly: 32 704 calls in the
first 2048-token ubatch, 34 % of the calls dropped (84 848 -> 55 772 on a 5 268-token prompt), one reset (the first
batch), the decode cut real (496 calls / 0 skipped on a decode-shaped arm, identical with the switch off), and one text
everywhere — against the stock arm and against `LLAMA_PLE_ADVISE_ONCE=0`.  What did **not** reproduce is the size.
Their 2.4 % (no draft) / 3.0-3.4 % (`draft-mtp`) on a 10.7 GiB Q4_K_XL arm is 4-5x what this box reads on
Qwen4-35B-A3B Q8_0, 3 GPUs `-sm layer`, `prompts/prose-rdna-boosts.txt`:

| arm | stock | patched | delta |
|---|---|---|---|
| 5 268-token prompt, warm | 1849.0 / 1843.6 / 1848.7 ms | 1837.3 / 1834.7 / 1831.8 ms | **-0.68 %** |
| 21k-token prompt, **cold** page cache | 6657.0 / 6642.4 ms | 6584.1 / 6584.1 ms | **-0.99 %** |
| + `draft-mtp n3` | 2028.9 / 2037.9 / 2040.1 ms | 2021.3 / 2019.5 / 2023.7 / 2025.0 ms | **-0.65 %** |
| Flash-Next GSQ-RCO-IQ3_S, one R9700 `-sm tensor` | 3755.3 / 3728.1 ms | 3778.1 / 3712.3 ms | ±0 (noise) |
| Flash-Next, 21k prompt, heat map pinned | 12769 / 12705 / 11862 ms | 12684 / 12755 / 11822 ms | ±0.4 % (bimodal) |

Per-call cost here is ~0.5 us against their 0.73 us, and the 26.8 GiB Flash-Next arm — the delivery's own
PLE-on-CPU shape — reads **neutral** because its 3.7-12 s prefill hides the 15-90 ms saved.  So the release claims the
direction and the deltas above, never their numbers (`INVARIANTS.md` r423 fact 5).

**The design's safety net was verified, not assumed.**  The reset reads the kernel's reclaim counters, so it only
works if cgroup reclaim moves them: a 1 GiB `--user` scope reading 8 GiB of file data moved `pgsteal_file` by
1 820 229 pages on this kernel (6.x), which is consistent with the submitter's 5-8 resets per run under a 3.3-3.6 GB
`MemoryMax` and with stock's decode in their pressure arms.  Their cgroup arms in full were not re-run here (no limit
that the 60 GB Q8_0 arm survives provokes pressure: the PLE pages a prompt touches are ~120 MB).

**Two defects fixed in the fold.**  (1) The submission enabled the marks on `__linux__ || __APPLE__` while
`ple_reclaim_count()` returns `UINT64_MAX` off Linux, so every prompt batch on macOS cleared the whole bitmap
(336-856 KiB memset) and still hinted every row — a cost with no possible benefit, on the one platform where a mark
could never be forgotten.  The bitmap block is `#if defined(__linux__)` now and the Apple arm keeps the per-row loop it
shipped with.  (2) `LLAMA_PLE_CENSUS=1` prints a teardown `fprintf`, which `extract-generated.py` does not filter, so it
lands inside a `llama-cli --single-turn` text span and changes the hash while the text is byte-identical (measured:
that line was the whole diff) — the census is not a text arm, and the gate keeps them as two runs.  The census's
`rows skipped` also counted page-aligned row *groups*, so it says `calls skipped`.

**The kill switch stays** (`LLAMA_PLE_ADVISE_ONCE=0`): it is the gate's only non-vacuous control arm on the same tree
(`>= 1.25x` the calls; measured 1.53x), and reachability of the path is invisible to text, so a `--lazy-mode mlock`-less
box under pressure needs the bisect knob.  The maintainer questioned it and it is kept on that reasoning.

**So it is gated.**  `scripts/gate-ple-advise-once.sh` (`MANIFESTS.md` gate 52) — four arms on one tree (`ref`, `off`,
`dec`/`decoff` below the 4096-row cut): one text per prompt pair, `calls skipped > 0` on a >= 4096-row batch (a box
that serves the table from VRAM fails loudly instead of passing green), `resets after reclaim >= 1` (the first batch
always resets, so this is the only arm that proves the counter is read), the switch at `0` skipped and >= 1.25x the
calls, and the sub-cut arm inert; plus `--self-test`, which must reject the pre-amendment census.  **PASS 13/13** on the
amended tree (`ref` 29 076 of 84 352 skipped at a 32 768-row batch, 1 reset).

**Delivery mechanics.**  Block `0012` is amended (a re-cut, no new block: +99 / -3 lines in `models.h` and
`qwen4exp.cpp`, `+17289 / -84` over 168 files for the block) and its message now names the amendment and PR #427.
`release.json` moves to `v18-81a22ceb7-r423`: default tip `5cd9881e36bc45b012deea83eea654dc27e0c323`, tree
`86d8e75efedfdf3de8746998e7206354877bfed8`; the optional artifacts were re-cut against the new default tree (`0100` alone
`07124095f46642aed47d1704988a9fc0467977ff`, `0101` alone `f2d370d2cec2f010f4e6dfc96f7c178806efeb79`, cumulative
`dab0f00537fe1ce2508fe9ddd7f357e64e544856` = `optional_tree`).

**The ladder (r423).**

| gate | result |
|---|---|
| `scripts/validate-set.sh` | **GREEN** -- 20 default blocks, applied tree `86d8e75efedfdf3de8746998e7206354877bfed8` = `release.json.tree`; 2 162 files / 213 `#define`s / 547 envs (+2) / 13 options reconciled against r422 with **0 unexplained**; Windows portability 2 122 files clean; credit 31 handles / 68 rows; optional `0100 07124095f…` / `0101 f2d370d2c…` / cumulative `dab0f0053…`; block closure 0 |
| `check-rung-file-sets.py` (38) | inside validate-set: **0 loss / 0 gone / 0 shrunk / 0 moved, 2 new** (the two env vars) |
| whole-set `all` build at the tip | **OK** (`5cd9881e3`) |
| `check-shlib-symbols.sh` | **16/16**, every symbol resolved |
| `check-gen-docs.sh` | **ok** at `5cd9881e3` (no option added) |
| coherence, 4B 3-GPU `-sm tensor` | `100 chars sha=1c5d32ac537d` -- the r422 anchor, i.e. the change is inert outside qwen4exp |
| `gate-ple-advise-once.sh` (52) | **PASS 13/13** (`ref` 29 076 of 84 352 calls skipped at a 32 768-row batch, 1 reset; `off` 84 352 / 0 / 0 at 1.53x; `dec`/`decoff` 496 / 0 at a 208-row batch and identical; one text per pair; `--self-test` rejects the pre-amendment census) |
| `gate-prefill-logits.sh` | **0.000000 / 100.000 %** against the r422 gfx1201 base |
| `gate-optional-build.sh` (47) | **PASS** -- cumulative tree `dab0f00537fe1ce2508fe9ddd7f357e64e544856` builds the `all` target |
| `check-offline-tests.sh` (49) | **RED on the two PRE-EXISTING tests only** -- `test-quant-type-selection` (`TODO` #414) and `test-llama-context`'s `rollback`/`replay` group (`148 passed, 6 failed of 154`, `TODO` #425), the same set r421/r422 recorded; no new failure |
| MTP Protocol A (qwen4exp + its MTP head) | **PASS** -- `draft-mtp n3` **58.0 t/s** against plain **51.2**, and the two texts **identical** (`873 chars sha=3375d94c9e5d`) |
| not run, with the reason | the submitter's cgroup pressure arms (no `MemoryMax` that the 60 GB Q8_0 arm survives provokes reclaim -- the PLE pages a prompt touches are ~120 MB; the counter's cgroup behaviour was verified directly instead, fact 2); `gate-mixed-kv.sh` (`0101` is unchanged and its own gate, on the `build-rocm-fa12` build) |
| GPU faults | `check-gpu-faults.sh` clean on every gate above (each runs it over its own window) |

**Docs.**  `DIAGNOSTIC.md` §4 (`LLAMA_PLE_ADVISE_ONCE` kill switch, `LLAMA_PLE_CENSUS` diagnostic; `ENVIRONMENT.md`
§4's pointer covers both because neither is an opt-in), `patches/README.md` block 12 (the r423 note + the block's
counts), `INVARIANTS.md` **r423** (six facts: bit-identity is not the evidence, the reclaim reset is what makes it
safe under pressure and the counter does move for cgroup reclaim, the marks have to be Linux-only, the 4096-row cut is
what keeps decode off the `/proc` read, the size is smaller here than claimed, and the census is not a text arm),
`MANIFESTS.md` gate 52, `scripts/README.md` + `AGENTS.md` (the picker row), `CONTRIBUTORS.md`
(`@overdoingism`, PR #427, `register`), `archive/work/ple-advise-once/`.

**Record.**  `INVARIANTS.md` r423; `patches/README.md` block 12 (the r423 note, the block's counts and the
`qwen4exp.cpp` row); `MANIFESTS.md` gate 52; `scripts/gate-ple-advise-once.sh` + `scripts/README.md` + `AGENTS.md` (the
gate-picker row); `DIAGNOSTIC.md` §4 (`LLAMA_PLE_ADVISE_ONCE`, `LLAMA_PLE_CENSUS`; `ENVIRONMENT.md` §4's pointer
covers them); `CONTRIBUTORS.md` (`@overdoingism`, PR #427, `register`); `archive/work/ple-advise-once/` (the submission,
the re-measurement and the reproduced/not-reproduced split); the PR itself, merged and closed against this release.

## 261204.003 (r422 published) — tag, four assets, both CI runs green, the fork tip read back, the worker's 6/6 image tags on this release's digest, and both issues answered and closed

**Published `v18-81a22ceb7-r422`** (tree `17c83014b56261e5d1f5eb7f5c509fb5f55e4de1`, default tip
`52122ad4111e2bf2148b77beda4c11724e985893`):

* Tag pushed; the `Release patch set` workflow completed in **23 s** and attached the four assets
  (`rdna-boosts-all.patch` sha256 `5e4568beb652c609f0c1b28797438188081d64c7bf127c5c870d52b06a6aad21`, matching
  `release.json`; `patches.tar.gz`, `release.json`, `SHA256SUMS`).
* `Validate delivery set` green on **both** `main` and the tag (1 m 52 s / 2 m 44 s) -- tier 1 re-ran the strict
  apply on a fresh tarball, the Windows lints (with this release's mlock rule), the credit register (31 handles,
  67 rows) and the file-set reconciliation.
* **Fork branch read back**: `gh api repos/stew675/llama.cpp/branches/rdna-boosts --jq .commit.sha` =
  `52122ad4111e2bf2148b77beda4c11724e985893` = `release.json.tip`.  `scripts/fork-refresh.sh --build --gates --push
  --yes` re-cut it from `81a22ceb7`, matched the tree, and re-ran the build, the shlib symbol check (16/16), the
  coherence arm (4B `1c5d32ac537d`) and the prefill-logit gate (**0.000000 / 100.000 %**, kernel journal clean)
  before the force-with-lease push.
* **Container images published off-host** by the `radiance` watcher (picked the tag up on its 07:10 poll and pushed
  at 07:15:39), and **verified to resolve**: `build-containers.sh --verify-only` reads **6/6 tags PRESENT** at one
  digest, `sha256:8fafedb8ffeb`, with every moving tag (`full-rocm-10.2`, `rocm-10.2`, `latest`) carrying this
  release and so moved off r421's `c169b1a181a1`.
* **GitHub issues #425 (@icocoon) and #426 (@GoldenLeafBird)** answered with the diagnosis and the fix, then closed
  as completed.  Both replies name the tag to rebuild from, state plainly that no Windows runner exists here (so
  their build is the confirmation), and ask for the trace if anything else stops the compiler.

No TODO row was filed: both fixes are complete in this release and nothing is owed on either.

## 261204.002 (release `v18-81a22ceb7-r422`) — two Windows-only defects fixed and the lint that should have caught one of them: an ordinal fed to a table-position accessor (GitHub issue #425), and a `mlock` whose gate sat on the `munmap` below it (GitHub issue #426)

**What ships.**  Two Windows-only fixes, both unreachable in a Linux build, cut into the blocks that own the
code: block **`0001`** (`ggml/src/ggml-cuda/wddm-mem.cu`) and block **`0014`** (`ggml/src/ggml-cuda/ggml-cuda.cu`).
No kernel, no dispatch, no default moves; tree `17c83014b56261e5d1f5eb7f5c509fb5f55e4de1`, default tip
`52122ad4111e2bf2148b77beda4c11724e985893`, still 18 official + `0300` + `0301` = **20** default patches.

**#425: `wddm_luid()` was translated in the wrong direction.**  The reporter's box (Windows, iGPU gfx1036 as
`ROCm0` beside an RX 7900 XTX as `ROCm1`, one-arch `GPU_TARGETS=gfx1100` source build) aborted at
`GGML_ASSERT(device >= 0 && device < info.device_count)` on `--list-devices` **and** on every model load, and
pinning `HIP_VISIBLE_DEVICES=1` was the only way to run.  The per-arch device-table filter (r401) is not at fault
and was left alone: that library has no gfx1036 kernels, so serving the iGPU would abort with
`invalid kernel file` instead.  What broke is that r410's sweep pushed `wddm_luid()`'s argument through
`ggml_cuda_get_physical_device()` although both of its callers read the id from `hipGetDevice()`, i.e. it was
*already* a runtime ordinal; on a one-entry filtered table the ordinal 1 became the assert's argument.  `cudaMemGetInfo`
is `ggml_hip_mem_get_info` on Windows, which is why the abort reached `--list-devices` and the loader with one cause.
The ordinal is now passed straight to `hipGetDeviceProperties()`, and the per-LUID cache stays ordinal-keyed.

**#426: the `#if defined(__linux__)` was on the failure path, not on the call.**  Block `0014`'s
`LLAMA_KV_STAGE_MLOCK` block guarded the `munmap` *below* itself, so `mlock`/`strerror`/`errno` compiled on Windows
(this file includes `<cerrno>`/`<cstring>`/`<sys/mman.h>` only under `!defined(_WIN32)`) and stopped the build at
`ggml-cuda.cu:3779`.  The guard now wraps the whole `!hostalloc` block, `cudaHostRegister` included: off Linux that
branch does not `mmap`, it allocates through `cudaMallocHost`, which is exactly the driver-pool buffer the
`LLAMA_KV_STAGE_HOSTALLOC` arm gets -- already pinned and device-mapped, so there is nothing to lock and nothing to
register.  That also repairs a silent disable: `hipHostRegister` on an already-registered pool buffer is refused and
the grow path declines the mirror on that refusal, so the streamed KV's mirror could never be created on Windows.

**The instrument, because a reporter's build log was the only detector for a second time.**
`scripts/check-windows-portability.sh` carried `mmap`/`munmap` but not `mlock`/`munlock`/`madvise`, so the r421 tree
scanned **clean**.  The mmap family is now in its POSIX call list, and the `_POSIX_*` option-group macros are matched
by prefix instead of enumerated -- the enumerated set lacked `_POSIX_MEMLOCK_RANGE`, which made upstream's own guarded
`mlock` in `src/llama-mmap.cpp` read as a delivery defect the moment `mlock` could be reported (a false finding, the
direction that wastes a review).  Negative control: the script reports exactly `ggml-cuda.cu:3779 (mlock)` on the
r421 tree and nothing on this one; its `--self-test` still passes.

**Verified (this box, gfx1201; both edits are inert in a Linux build, so the arms are the set's anchors).**
`validate-set.sh` green (strict apply on a fresh tarball, tree, 20 + 2 artifact sha256, Windows lints, credit, file-set
reconciliation against r420 with **0 unexplained**, block closure 0, system headers); the whole set builds (`all`);
coherence **4B Q8_0 1 GPU `1c5d32ac537d`** (the recorded anchor), **27B UD-Q4_K_XL 2 GPU `-sm tensor` `d45e2221805a`**
and **3 GPU `-sm tensor` `019844e4b185`** (both recorded), plain == `draft-mtp` on one text
(`113 chars 1acb04bd9104`); prefill-logit **mean KLD 0.000000 / same-top-p 100.000 %** with the kernel journal clean;
`check-gen-docs.sh` and `check-shlib-symbols.sh` (16/16 libraries) green; gate 47 `gate-optional-build.sh` PASS on
the cumulative optional tree.

**Arch boxes.**  gfx1100 (`fingon`, 7900 XTX, the reporter's arch): the set applies strictly and produces exactly
the recorded tip/tree, the **whole set builds** with `GGML_CUDA_DEVICE_ARCHES="gfx1100"` (the reporter's build shape),
`--list-devices` reads `ROCm0: AMD Radeon RX 7900 XTX (gfx1100)` and a 9B Q8_0 arm decodes
(`101 chars aa6691ba9089`; that box's model set has no 4B/27B-UD, so this arm carries no oracle).  gfx1151 (`halo`):
the set builds and the 4B anchor reads `1c5d32ac537d`.

**Optional artifacts: mechanical re-cut only.**  Both `01xx` patches were re-cut against the new default tree
(`0100` sha256 `f8f72ed09910eaabd7e9326e28df391ba9cd1fd756ceca4e83da1e5be6d36461`, alone tree `c79e2bd8…`; `0101`
sha256 `4512c4d31bef1a69243bfad7a404a31e480de85e207931368cee0ae1689ceb02`, alone tree `211d4141…`; cumulative
`ef60e632738fca0ecd1665cd4cc55cceeac7db41`), and their hunk bodies are byte-identical to r421's -- only hunk offsets
moved where block `0014`'s line count changed.  `0101`'s own gate (`gate-mixed-kv.sh`) was not re-run for that reason.

**Record.**  `INVARIANTS.md` r422, `patches/README.md` blocks `0001`/`0014` (and the r410 sentence that named
`wddm_luid` as translated is corrected there), `DIAGNOSTIC.md` §17.0 (`LLAMA_KV_STAGE_MLOCK` is Linux-only).  Both
issues answered and closed; nothing was added to `TODO.md` (no follow-up is owed).

## 261204.001 (release `v18-81a22ceb7-r421`) — the overlapped KV stage folded into blocks `0014`/`0012`, and the mixed-KV fallback that could WEDGE a release now refuses the pair instead of staging it

**What ships.**  The `adaptive-kv-stream-comparison` campaign's staged transport, folded into **block `0014`**
(the stage: a pinned `thp` mirror of a windowed cache's spill, a per-device ring filled one KV layer ahead by the
copy engine, and the FA launcher handing the kernel the staged prefix so its row fetch is a device read) and
**block `0012`** (the loader's own staging path, `LLAMA_LOAD_ANON_MLOCK`, **implied by a windowed run and by
nothing else** — `common_init_from_params()` sets it when `--kv-window != 0` unless the user did, so a
non-windowed run loads through exactly the path that shipped before).  The stage is selected **iff the graph owes
no all-reduce** (a single GPU or a `-sm layer` split): a row (`-sm tensor`) split reads its spill in place on every
card in parallel and the stage is a measured loss there (−15 % at W 8192, −24 % at W 32768, −9 % on a QSA shape),
invariant across ring depth, mirror pinning, the address alias and all five all-reduce arms.

**The re-base this release needed.**  r420 (`0301`, the Qwen4 model family) shipped while the promotion was in
flight, so the two amended blocks were re-cut onto that set: the default apply is now **18 official + `0300` +
`0301` = 20 patches**, rung tree `5f69677874748ab1…`, fork tip `f06ae95414ed9d79…`.  `check-rung-file-sets`
against r419 reads **0 unexplained (0 loss, 0 gone, 0 shrunk), 16 new** (the stage's env vars and defines), block
closure **0**, credit 29 handles / 65 rows / 0 debt.

**Measured (this box, gfx1201; the campaign's own numbers are in the archived record).**  Dense 27B at 63 k,
`-ub/-b 1024`: windowed staged **15.1 t/s** against **10.4** in place (+45 %), one text `b9fb42a81e6f`; `-lm dio`
reads **15.1** through the implied loader arm and **10.8** with `LLAMA_LOAD_ANON_MLOCK=0` (the 0.66 ratio the
campaign measured on both boxes), one text in both; the loader prints its anon-mlock line **0 times** without a
window and twice with one (the implication's scope is not vacuous).  The window's cost message now divides by what
the attention **reaches** (`min(tail, indexer_top_k)`) instead of the whole spill: a QSA cache was overstated by
an order of magnitude.

**Coherence against r420** (built from r420's own tree `687f847924a6…`): 27B 1 GPU `e2cea6fa6670`, 4B 1 GPU
`be904e86f248`, 27B 3-GPU `-sm tensor` `829eede953a8` — identical on both builds.  MTP: the **purity point** on the
windowed arm reads `plain` == `draft-mtp --spec-draft-n-max 7` == `e2cea6fa6670` (31.2 / 59.8 t/s), and the canonical
dense Protocol A arm reads `draft-mtp` **51.8 t/s** against plain **30.9** with **identical text**
(`12331 chars sha=eace21fc3399`) — the purity property the protocol protects.  The four ACCEPTANCE axes beyond that
are not quoted (the CLI does not print the rate at its default threshold); the property that matters for a
read-transport change is the identical text, which both arms and the KLD points above carry.

**The failure mode this release also fixes (`TODO` #421, retired).**  `optional/mixed-kv`'s f16-staging fallback for
a mixed K/V pair with **no compiled instance** wrote past its staged arena and aborted with
`HSA_STATUS_ERROR_MEMORY_FAULT` in `dequantize_block<..., dequantize_q4_0>` at head 256 on gfx1201 — and the process
then **spun** (measured 2026-12-04: 32 min at 100 % CPU, killed by hand).  It is reachable on any build whose
`GGML_CUDA_FA_QUANTS` is the default (the nine diagonal pairs), which is exactly what `gate-optional-build.sh`
builds, so a release could read a vacuous "pass" or hang.  Three changes: `ggml_cuda_fattn_tile_kv_mixed_ok()` now
requires the pair's instance to be **compiled** (`GGML_CUDA_FA_Q8_0_Q4_0 != 0` …, from `GGML_CUDA_FA_QUANTS`);
`ggml_cuda_flash_attn_ext_supported()` **refuses** an uncompiled mixed pair, so the op takes the CPU backend
(`test-backend-ops` prints `not supported [ROCm0]` and the matrix passes **7693/7693**, no fault, no wedge); and the
fallback itself is **deleted** (a defence-in-depth `GGML_ABORT` remains, unreachable).  `GGML_CUDA_FA_KV_MIXED=0` now
declines the pair to the CPU rather than staging it.  `scripts/gate-mixed-kv.sh` gained **arm 0**: it reads the
target build's `CMakeCache.txt` and refuses a `GGML_CUDA_FA_QUANTS` without `q8_0-q4_0`/`q8_0-q5_0`/`q8_0-q5_1`
(exit 2, printing the exact `EXTRA_CMAKE_FLAGS`/`build-rocm-fa12` command), so neither failure mode can recur.  On
the artifact's supported configuration (`build-rocm-fa12`) the gate reads **14/14 PASS**; on the default-quants build
it now refuses to run.

| gate | result |
|---|---|
| `scripts/validate-set.sh` | **GREEN** — 20 default patches apply strictly at `81a22ceb7` to tree `5f6967787474…`, 2 optional artifacts, rung reconciliation and closure clean, credit 0 debt |
| `all` build at the tip | **PASS**, zero errors (also the `NO_VMM` configuration: `GGML_HIP_NO_VMM=ON`) |
| coherence vs r420 | **identical** on 27B 1 GPU, 4B 1 GPU and 27B 3-GPU tensor (hashes above) |
| `gate-prefill-logits.sh` | default **0.000000 / 100.000 %**; windowed A/B (`--ab "LLAMA_KV_STAGE=0" --kv-window 256`) **0.000000 / 100.000 %** at one device and at three (`-sm tensor`) |
| `gate-kv-residency.sh` | **PASS** (window + pool, resident and forced-miss arms) |
| `gate-kv-admit.sh` | **PASS** (fit/overlap/defer/full/fullfit/fullstream/spin/self-test) |
| `check-shlib-symbols.sh` | **16/16** (VMM) and **24/24** (`NO_VMM`) |
| `check-gen-docs.sh` | **ok** at `8a5261b24` |
| `gate-optional-build.sh` (47) | **PASS**, cumulative tree `f0cfc40d72…` (0100 `5df7c60477…`, 0101 `c87a2e8a76…`) |
| `gate-mixed-kv.sh` | **14/14 PASS** on `build-rocm-fa12`; **refused (exit 2)** on a default-quants build |
| `check-offline-tests.sh` (49) | **RED on 2 tests, both PRE-EXISTING** and neither this release's: `test-quant-type-selection` (`TODO` #414) and `test-llama-context`'s 6-model `rollback`/`replay` group (`148 passed, 6 failed of 154`), which reproduces **identically** on the r419 and r420 builds |
| MTP Protocol A (canonical dense arm) | **PASS** — `draft-mtp` **51.8 t/s** against plain **30.9**, and the two texts are **identical** (`12331 chars sha=eace21fc3399`), which is the purity property the protocol exists to protect; the acceptance rate is not printed at the CLI's default threshold, and the windowed purity point above reads the same text as the resident arm |
| not run, with the reason | `gate-host-pool.sh` (no placement predicate moved); `gate-stage-keepup.sh` (block 09's scheduler transport is untouched — this stage is the KV read path, not the expert fill); the optional `0100` artifact's own gates (it is unchanged and its tree is recorded) |
| GPU faults | `check-gpu-faults.sh` clean on every gate above (each one runs it over its own window) |

**Docs.**  `ENVIRONMENT.md` §17.0 (the stage, its two tuning knobs, the loader implication) and `DIAGNOSTIC.md`
§17.0 (`LLAMA_KV_STAGE` kill switch, `_MLOCK`, `_DEBUG`, `_VERIFY`, `_MIRROR_FAULT`, `_ALIAS`, `_HOSTALLOC`,
`_POISON`, `_NO_SERVE`, `GGML_CUDA_FA_STAGE_PROBE`, `LLAMA_LOAD_ANON_MLOCK`); `INVARIANTS.md` **r421** (six facts:
the all-reduce rule, the per-card parallel in-place read, per-device HIP events, the reach-based cost model, the
loader/H2D orthogonality, and the 27B `-ub 1024` rule); `patches/README.md` blocks `0012`/`0014`; `TODO` #421
retired.  The campaign record moved **whole** to `archive/work/adaptive-kv-stream-comparison/` (no stub), with the
dated records' `wip/` paths fixed and `wip/CAMPAIGNS.md`'s row replaced by a dated promotion block.

**Decisions (maintainer, 2026-12-04).**  D1 as implemented above; **D2** the tensor-split fan-out does **not** ship
(it is exact and a measured loss, and the all-reduce rule already makes it dead code); **D3** S3-b's two-span
prefill convert does **not** ship (−0.05 %/−0.1 %, a wash); **D4** the window's cost message is fixed.  No
`CONTRIBUTORS.md` row: the design is the delivery's own and the study it was compared against is not code.
Observed-but-not-a-decision: the two rocprofv3 traces in the record were filtered to their last 2.0 s and gzipped
(247 MiB -> 4.2 MiB) at the maintainer's instruction; the blobs remain in the two earlier commits' history, and
reclaiming them would need a history rewrite.

**Credit** `Co-authored-by:` none — this is the maintainer's own campaign and implementation.

---

## Archive index — days before today

| day | entries | ids | file |
|---:|---:|---|---|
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
