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

## 261201.004 (no release) — issue #406 fixed (and gated), the container arch matrix widened to 15 arches, and the re-cut's first probe (two findings)

Session 12, second batch.  `patches/` and `release.json` untouched; `carry` moved to **`34a97ca2f`** (tree
`3f8f8aa25`), which is now the re-cut's tree oracle.

**Issue #406 ([@Nyshone](https://github.com/Nyshone)) — a missing `#include <stdexcept>`, and the class behind it.**
Block 0014's `src/llama-kv-region.cpp` throws `std::runtime_error` without the include: libstdc++/libc++ reach it
transitively, the MSVC STL does not, so a Windows HIP build stops with `no member named 'runtime_error' in namespace
'std'`.  The audit the report prompted is decidable — *a file the delivery ADDS that names a `std::*_error` without the
include* — and found exactly one more, block 0015's `src/llama-expert-gtt.cpp`.  Both fixed, and
**`scripts/check-windows-portability.sh` now fails on the class** (added files only), self-tested both ways: the gate
fails when the include is removed and passes with it.  `CONTRIBUTORS.md` row + `patches/README.md` notes on 0014/0015.
Build green, shlib 29/29, 4B text `1c5d32ac537d` unchanged.

**Issue #404 — the container images now carry 15 architectures** (`.devops/rdna-rocm.Dockerfile`): Instinct
`gfx908/90a/942/950`, RDNA2 `gfx1030`, RDNA3 `gfx1100-1103`, RDNA3.5 `gfx1150-1153`, RDNA4 `gfx1200/1201`.  Every name
is in BOTH ROCm lines' LLVM target lists (7.14.1 and 10.2, checked with `-mcpu=help`), so one list serves both; the
reason each row is there is the issue's own (a device with no code object aborts on its first kernel launch — #404's
Phoenix `gfx1102` iGPU, #158's RDNA2), and `GCN` stays defined only for GCN4/GCN5, so the CDNA rows do **not** switch
block `0300`'s neighbour (the `A255` sparse tile arm) on.  `build-containers.sh` now logs the matrix it really built
(an arch-less build used to print no arch at all, which is what made "does this image carry gfx1102?" unanswerable),
and `README.md`/`CONTAINERS.md` carry the matrix with each row's validation status.  Cost: 15 ISA variants instead of 6,
~1.5-2x a cold fat build — one more reason the build stays off-host.

**The re-cut was started and stopped cleanly (nothing half-applied).**  `rebase-261130/recut` is back at `81a22ceb7`;
tooling is in `wip/upstream-rebase-261130/recut-tools/`.  Two findings, both `LEDGER.md` §"Phase 3":

1. **A split definition across two blocks that no gate can see.**  `ggml/src/ggml.c`: block `0000` adds the BODY of
   `ggml_flash_attn_ext_add_kq_derived` and block `0007` adds its signature line — so block `0000`'s own tree is not a
   compilable TU, and nothing noticed (no per-block build since r332; the closure checker asks about symbols, not about a
   definition's head).  It is the `T-2` class, in a shipped patch.  The cut must put the whole function in `0007`; no byte
   of the final tree changes.
2. **Block `0000` alone meets 8 conflicted files** (105 of the set's 563 files moved upstream in the 190-commit delta).
   The probe's mechanics are recorded: diff3 conflicts make the delivery delta replayable, a single-block file can be
   taken from the oracle whole, and an "upstream added the equivalent" conflict is decided by the oracle (e.g.
   `server_prompt_cache::load` already exists at the new base, so block `0000` must not add a copy).

**The re-cut's second pass (same session) found three more things, and they are why it is not finished.**
`recut-tools/rebuild_chain.py` now builds the 19 commits from the oracle's per-layer states (state after block N =
oracle minus the later blocks' additions), and the chain reaches **only 19 files** away from the oracle.  Findings:
**(1)** the carry tree carried **four `gpucore.*.gpu` dumps (1.78 GB)** that the `A204` fixup staged with
`git add -A` -- removed on `carry` (`de6e56f62`, new tree `ed8163a38`), and they would have shipped (`preserve.py`
counts them as files the delivery adds); **(2)** **1845 FA instance TUs** are in the carry tree but in no patch and
not in the base -- `generate_cu_files.py` run in the carry tree reproduces them **exactly** (0 changes), so the carry
set is the current code's intended set and the r385 patches predate it: they are block `0004`'s layer and the re-cut
must carry them; **(3)** the 19 residual files are exactly "carry-only content no patch carries" -- `mmq_few_use_wmma()`
(D112), the `A242` arm (which the state machine absorbs into block `0000` instead of `0001`),
upstream's `fusion.cu`/`fusion.cuh` deletion (T-45), the `A262` metrics union, one line in two `.cu` files and 13
stale `fattn-tile-instance-f16-f16-*` TUs the chain must not create.  The list is in
`wip/upstream-rebase-261130/recut-tools/BLOCK-0000-NOTES.md`.

**Still owed before the tag:** the 19-block re-cut + attribution (incl. the `0007` repair above, and the `A242` arm into
block `0001`), the two optional artifacts re-cut (both currently FAIL to apply — verified), `make-patches`/`make-release`
(`v18-81a22ceb7-r400`, D113), `validate-set.sh`, the H2 gate ladder, the fork refresh and the off-host images.

---

## 261201.003 (no release) — the last seven hops (`A263`-`A269`) reach the snapshot tip, and `D108`'s `0300` refresh is done; the `B` re-cut is next and is NOT authorised yet

Session 12.  No release artifact touched: `patches/` and `release.json` are still `v18-d35dc4d9e-r385` (D110 -- an
`A`-only section moves no patch, and the `0300` refresh is a carry-chain change that the re-cut will attribute).

**The ladder is at the tip.**  Seven hops carried: `A263` = `9fde456d3` (Metal short-row soft_max/sum_rows -- CLEAN, its
one overlap file `tests/test-backend-ops.cpp` taking upstream's single `test_mean {4,37,2,3}` row, **read against the
delivery's constructor rather than upstream's**, which is T-51's rule applied where it bit last session);
`A264`/`A265`/`A266`/`A267` CLEAN (vendored stb-image, the jinja `count=0` fix, BERT dense projections, Qwen3-ASR
context placement -- the last two read hunk by hunk, and `common/chat.{h,cpp}` read a delta of **zero** against
upstream, so nothing of the delivery's moved); `A268` = `a346a49f8` (`get_yarn_attn_factor`) a **UNION** -- one
conflict region in `src/llama-model.cpp` that is pure adjacency misalignment (the delivery's `mtp_draft_vocab` block
sits exactly where upstream inserts the new virtual), both kept, and `src/llama-context.cpp` carries no delivery delta
in the yarn block so upstream's refactor lands verbatim with identical arithmetic for every arch; `A269` = `81a22ceb7`
(WebGPU) CLEAN.  `carry` = **`e6411480e`**, tree `02f6bc237`, and `git rev-list --count --no-merges master ^carry` = **0**.

**`D108`'s `0300` refresh (Phase 2) found a real defect and closed it.**  `0300`'s arch gate tested
`== LLAMA_SPLIT_MODE_TENSOR`, so `-sm relaxed-tensor` skipped `llm_arch_supports_sm_tensor()` **wholesale** -- every
refused arch (ALiBi models, a state tensor with no split state, an unsupported fused op) was admitted under the relaxed
mode for reasons it does not relax.  It now gates both modes through `llm_split_mode_is_tensor_like()` and relaxes
exactly one row, the MoE amax rescale's (`llm_arch_mmid_down_bf16()`); controls: flint loads under relaxed-tensor, flint
still refuses under `-sm tensor` *with* the amax hint, and `inkling2` (refused, non-amax) now refuses under
relaxed-tensor with the mode named.  `llama-bench`'s own `-sm` parser and `split_mode_str()` (which `GGML_ABORT`ed on an
unknown mode) never knew the mode, so the relaxation could not be measured with the delivery's own instrument; both do
now.  A temporary probe then **proved the mode's mechanism non-vacuous**: on flint, 2 devices, 374 `PER_DEVICE` tensors
are produced at their `POOL_1D` sites, and 0 nodes mix a single-device (`NONE`) source with a `PER_DEVICE` one -- so a
speculative widening of the meta backend's compatibility check was **measured as never firing and reverted**, with the
boundary recorded in the enum comment and the assert left as the loud failure mode (T-50's shape).  `0300` stays
**TEMPORARY** and is not renumbered.

**Gate (at `83e57a260`, tree `0407e1800`):** whole-set build green (`build 13067`), `check-shlib-symbols.sh` **29/29**,
`preserve.py` PASS on every hop **and** on the refresh, all six text arms reproduce -- `1c5d32ac537d` (4B Q8_0, 1 GPU
`-sm layer` **and** 3 GPU `-sm tensor`), `9d322259ff60` (27B UD-Q4_K_XL, 2 GPU), `627b2ebd7792` (35B-A3B `-ncmoe 24`,
2 GPU `-sm layer` **and** 3 GPU `-sm tensor`), flint `8ec5510e801e` under `-sm layer`, `-sm relaxed-tensor` and
`-sm relaxed-tensor LLAMA_MOE_AMAX_SKIP=1` -- prefill KLD **0.000000 / 100.000 %**, `FLASH_ATTN_EXT` **7721/7721**,
`MUL_MAT` **2876/2876**, `MUL_MAT_ID` **1097/1097**, `MEAN`/`SOFT_MAX`/`SUM_ROWS` green, GPU faults clean.  T-50's symbol
check still holds at the tip (no `..._tile_shall_use_sparse`, the mma one present); no `fusion.cu` in the tree.

**One finding left to the maintainer (`TODO` #410).**  `src/models/qwen4exp.cpp`'s `LLAMA_SEQPAR` gate tests
`split_mode() != LLAMA_SPLIT_MODE_TENSOR`, so the delivery's sequence-parallel prefill declines under
`-sm relaxed-tensor` although the two modes place weights identically.  Converting it is mechanically right by the
helper's own rule but would **engage an unvalidated delivery feature** on a mode it was never measured on, so it keeps
its declines-with-a-census default.

**Release naming closed (`DECISIONS.md` D113, the maintainer, 2026-12-01): this release is
`v18-81a22ceb7-r400`** -- not the tag rule's `r384` and not the per-hop `r386`; the revision is set explicitly and
`r386`-`r399` are never issued.

**Where it stopped: Phase 3, the `B` re-cut (D110) -- NOT started, and it is a release action.**  It owes: `patches/`
re-cut onto the new baseline with the tree oracle equal to `02f6bc237` (well, to the re-cut's own `T`) and
`check-block-closure.py` 0; the `FILE-SET-RETIREMENTS.tsv` rows carried from the previous handovers (the 261 old
per-(head,type) instance names, upstream's 21 typed f16-f16 mma files, the retired `GGML_SCHED_EVENTS`, the 512-head
build-order hoist); placing the two delivery predicates that now live only in the carry chain into the blocks that own
their files (`mmq_few_use_wmma()`, D112, block 07's `mmq-few.cu`; and the `A242` warp-reduction arm's selection in
`common.cuh` if it is kept); `make-release.sh` + `validate-set.sh` green, `preserve.py` and `check-shlib-symbols.sh` green
on the re-cut tree; then the fork branch refresh and the off-host images verified with `--verify-only`.  The `main`
branch's two `README.md` edits are **already in** the campaign branch (`git log HEAD..main` is empty, `README.md`
byte-identical), re-checked for the cut.

---

## 261201.002 (no release) — `A256`-`A262` carried (two unions, one rename port, four clean): the ladder is at `A262`, seven hops from the snapshot tip

Session 11 continued.  No release artifact touched: `patches/` and `release.json` are still `v18-d35dc4d9e-r385` (D110 —
an `A`-only section moves no patch).

**Carried, all `PASS`:** `A256` = `57577675a` (server `--json-schema`, a UNION on `server_chat_params`);
`A257`/`A258`/`A259`/`A261` clean (kv arg parser, Anthropic timings, Metal pipeline lookup, SYCL f8 device code);
`A260` = `2f94007cc` (Vulkan FA row tile, a UNION in the test fixture); `A262` = `aa631e031` (the FA bias API rename, a
PORT).  `carry` = **`1acb17eb1`**, tree `a9d4c44da`, build `13052`, `preserve.py` PASS on every hop, shlib 29/29, GPU
faults clean.

**Two things earned their own trap (`TRAPS.md` T-51).**  (1) `A260` added a trailing `mask_padded` to
`test_flash_attn_ext` and upstream's nine new rows passed their positional arguments in *upstream's* order, which the
delivery's longer constructor reads as a **mask hole** plus a padded head — a different test that still passes.  All nine
were rewritten to the delivery's order; that is T-6's first real instance in this campaign and it bit in the *fixture*,
where no gate can see it.  (2) `A262`'s rename moved the delivery's
`ggml_validate_flash_attn_ext_indexed_bias` body into upstream's `set_bias_validate` — same predicate, generalised — so
the delivery helper is gone and its three call sites read upstream's `has_bias`/`bias_is_indexed` pair.  The port itself
was done by taking the delivery's CUDA files whole and applying upstream's rename in one scripted pass with the
must-not-rename identifiers protected: **33 conflict markers became 4 hand edits**, and the compile found the two real
drifts (`bias_table` in `llama-graph.cpp`, `build_attn_mha`'s new arity).

**A harness finding worth more than a hop's wall-clock.**  `test-backend-ops -o FLASH_ATTN_EXT` was being run with
`HIP_VISIBLE_DEVICES=0,1,2`, which re-runs the **whole** case set once per visible backend for nothing — the matrix is
per-device and identical on the same arch.  One device plus `-j 8` (correctness mode accepts parallel workers) turns
~20 minutes into ~2 (`2066` cases in `34 s` on a `hsk=128` filter; the full `7721` in ~2 min).  Ops gating should pin
**one** device; only the text/KLD arms need the real device count.

**Gate:** `FLASH_ATTN_EXT` **7721/7721** (0 FAIL), H0 `1c5d32ac537d` / `627b2ebd7792`, 27B UD-Q4_K_XL
`9d322259ff60`, prefill KLD `-0.000000` / 100.000 %, whole-set build green.

**Where it stopped: `A262`, seven hops from the snapshot tip** — `9fde456d3`, `f6621d0ad`, `89bfabaf8`, `808d1fed5`,
`2924a0e26`, `a346a49f8`, `81a22ceb7`.  Two are expected to collide (`263` Metal soft_max, one file; `268`
`get_yarn_attn_factor`, four files).  Then the last hop owes `D108`'s refresh of `0300` (it stays TEMPORARY) and the
`B` re-cut (D110), which is the next release-side work.  Handed off in `wip/upstream-rebase-261130/COLD-START.md`.

---

## 261201.001 (no release) — `D109` answered: `A243`-`A254` carried clean, and `A255` = `bb5aacd61` lands as a PORT with the GCN sparse tile arm INERT on RDNA

Session 11 continued, after the maintainer took `D109`.  No release artifact touched: `patches/` and `release.json` are
still `v18-d35dc4d9e-r385`.

**`D109` is DECIDED — carry it as a port, and make the arm inert on RDNA** (the maintainer's ruling, recorded in
substance in `DECISIONS.md` D109).  The reasoning is the scope policy's own shape: the arm is a **GCN** capability
(upstream's host predicate already requires `GGML_CUDA_CC_IS_GCN(cc)` and its kernel body is `#ifndef GCN ->
NO_DEVICE_CODE`), this repo validates RDNA only, and the hazard is not a wrong arm but an **unselected yet instantiated**
one that a later predicate edit could reach unmeasured — the `A239`/`D112` state, one dispatch over.

**`A243`-`A254` are carried, all twelve CLEAN** (one ledger block): Metal ADD-chain fusion, two vendored `cpp-httplib`
bumps, the tokenizer UTF-8 speedup, `--chunks` in the KLD tool, a Gemma4 label, two WebGPU commits, MiniCPM5 MoE, a
Python FP8 converter warning and an `mtmd` fix.  Four of them touch a file the delivery also owns and were read hunk by
hunk (T-3): `918fe468d` (the KLD tool — a no-op for the gate, proven by the gate reading `-0.000000` at the tip),
`e18d1b215` (`llama-model.cpp`, an additive arch row), `84250b88e` (`vendors/hip.h`, the `CU_CHECK` shadowing fix, and
it is **live here** because VMM is ON in the primary build) and `f6d944f6d`.  Twelve `preserve.py` PASS, build
`13036`, shlib 29/29.

**`A255` = `bb5aacd61` (`ggml-cuda: Add GCN HIP sparse fattn`, #30370) is CARRIED as `215ad121c`, tree `14c6072b2`, a
PORT.**  The delivery already owned the sparse machinery on the shared side — `fattn-common.cuh`'s
`use_sparse`/`KV_indirection` tile loader and the mma-f16 sparse path — so the hop threads upstream's `use_sparse`
through the **delivery's** tile stack (`flash_attn_tile`/`_iter`/`_iter_KQ`, the kernel's `rows`/`list`/`k_VKQ_max`, and
the oob-check branch) instead of taking upstream's shape of that code.  Two deviations from upstream's literal hunks,
both recorded: the K tile's `KV_indirection` is `use_kv_rows || use_sparse` (the delivery drives that slot from the row
list, not from `indexed_bias`), and a **sparse load diverts to the indirection-capable staged loader** — the delivery's
native (V4) arm has no indirect form — with `need_f16_K/V` and `kv_native_cap = FATTN_KV_NATIVE_NONE` forced to match,
because a staging buffer the native branch fills but the staged branch reads is the Issue #30 item 2 trap.

**Inert on RDNA is now a compile-time property, and it is proved by a symbol.**  Three gates: the **dispatch** and the
`may_use_sparse`/`shall_use_sparse` pair are compiled only under `defined(GGML_USE_HIP) && defined(GCN)`, so an RDNA
build never instantiates `flash_attn_tile<..., use_sparse = true>` at all; upstream's `#ifndef GCN` `NO_DEVICE_CODE`
guard stays as the loud failure if that gate is ever widened; and the runtime `GGML_CUDA_CC_IS_GCN(cc)` test stays for a
multi-arch binary.  `nm -D` on the gfx1201 `libggml-hip.so` finds the pre-existing
`ggml_cuda_flash_attn_ext_mma_f16_shall_use_sparse` and **no** `..._tile_shall_use_sparse` — the arm's only entry point
is compiled out.  That check is the general rule now (`TRAPS.md` **T-50**).

**Gate ladder:** whole-set build green (`build 13038`), `FLASH_ATTN_EXT` **7703/7703** (7681 + upstream's 22 new rows,
0 FAIL on 3 devices), H0 `1c5d32ac537d` / `627b2ebd7792` on `-sm layer` **and** the 3-GPU `-sm tensor` arms, 27B
UD-Q4_K_XL `9d322259ff60`, `gate-prefill-logits.sh` `-0.000000` / 100.000 %, `preserve.py` PASS,
`check-shlib-symbols.sh` 29/29, `check-gpu-faults.sh` clean.

**Owed, parked rather than fixed blind (`TODO` #409):** the arm has no GCN box here to validate it on, and one of its
selection rules is width-dependent (`DQK == 256 && gqa_ratio == 2` tests `Q->ne[1] == 1`), which is `GREEDY-PURITY.md`
invariant 1's shape — a purity question **only on GCN**, and the instrument that would settle it cannot reach the arm on
RDNA because the arm does not exist there.

**Also answered for the record (the all-reduce default, asked while this hop was queued):** an unset
`GGML_CUDA_ALLREDUCE` (or `auto`) on Linux/HIP is **not** either butterfly — it is the r165 dual-arm chain: the
**internal** host-staged pipeline for decode/verify-sized tensors (below 131072 elements at 2 and 3 ranks, 262144 at
>= 4) and, for large (prefill) tensors, **the copy-engine arm** when the model keeps experts on the device, or the
**RCCL ring** when it offloads them to host memory.  The device count does not change the algorithm, only that
crossover constant.  Measured on this box with `-lv 4`: dense 4B `-sm tensor` reads *"no host-resident experts -- large
tensors use the copy-engine arm"* at 2 **and** 3 GPUs; 35B-A3B `-ncmoe 24` reads *"host-resident experts -- large
tensors use the RCCL ring"* at 2 **and** 3.  `ENVIRONMENT.md` §6 already documents it this way.

---

## Archive index — days before today

| day | entries | ids | file |
|---:|---:|---|---|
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
