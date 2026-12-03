# CONTRIBUTORS — who owns what in this delivery

**This file is the register of external contributions.**  `AGENTS.md` makes it mandatory: a patch derived from a PR
or from a fix suggested in an issue report is **co-owned** by the person who supplied it, and the credit is recorded
here *and* carried by the patch itself.  It exists because this repo is a patch set: a contributor's diff is almost
always adapted to fit the block structure, so the commit that ships is usually written (and committed) by the
maintainer — which used to leave their name alone on work that was not theirs alone.

## How the credit actually travels (the mechanism)

**r383 (2026-11-29) — the maintainer's decision: this register IS the record.**  The layer re-cut renumbers the
blocks so that a block is a *layer* (`LAYER_MAP` §7: 0000-0017 + 0300), and every layer block mixes lines from
several of the old feature blocks — a per-block `Co-authored-by:` would have to name most of this file on several
blocks at once, which is noise, not credit.  So the r383 set carries **no per-block trailers**, and a row's credit
form is **`register`**: recorded here, no trailer claimed (it is neither debt nor a trailer claim that
`scripts/check-credit.sh` could verify).  Two forms are still real in the shipped patches: **`author`** where a
block IS whole-cloth one person's work (block `0009`, the TQ1_0/TQ2_0 path of contributor PR #358 — a `From:` line,
no message noise), and the **optional artifacts'** trailers, which survive verbatim because those commits were
carried through the re-cut unchanged.  The block a row names today is the LAYER block that carries the
contribution's code, with the r382 feature block recorded beside it for provenance.

The three forms below are what the policy used before r383, and what a future contribution would use again if the
maintainer re-adopts trailers (the mechanism is intact — `scripts/make-patches.sh` exports a block commit's message
verbatim):

| form | where it lives | what a consumer / GitHub sees |
|---|---|---|
| **author** | the block commit's `From:` line, which `git format-patch` writes from the commit's AUTHOR | `git log --format=%an` names them; GitHub shows their avatar as the commit's author on the fork branch and in every `git am`-ed clone.  `scripts/apply-all.sh` pins the COMMITTER to the series identity and stamps the committer date from the author date, so the author is the one that matters — and the tip stays reproducible. |
| **`Co-authored-by:`** | the block commit's message body, i.e. the `.patch` body | GitHub renders the commit with **both** authors; `git log` and `git shortlog -sne` count them.  `git am` preserves it verbatim, so it is in every consumer's history, not just in this repo. |
| **`Reported-by:` / `Suggested-by:`** | the same place | text only (GitHub does not link it), but greppable, and it is the honest form when the contribution was a diagnosis or a proposed fix rather than code. |

`scripts/make-patches.sh` exports the block commits' messages verbatim, so **a trailer added to a block commit is in
`patches/NNNN-*.patch` for ever after** (see "Debt" below for the rows that predate this policy).

## Code contributions that landed

`credit` = the form the shipped patch carries **today** (`author`, `co-author`, `reported`, `suggested`,
`none`), and `as "<identity>"` where the trailer spells the name differently from the handle: `author`, `co-author`, or **`none`** (a debt row — the
policy is to add the trailer at the next message re-cut that touches the block; the mechanism is a `git commit
--amend` of that block's message, which changes the patch's sha256 and the recorded `.tip` but **not its tree**).

| contributor | contribution | landed in | evidence | credit |
|---|---|---|---|---|
| [@overdoingism](https://github.com/overdoingism) | TQ1_0 / TQ2_0 (ternary) weights on the GPU — `MUL_MAT`, `GET_ROWS`, the dequantise rows | block `0009` (r382 `0017`) | PR #358 | **author** ✅ |
| [@overdoingism](https://github.com/overdoingism) | the server's tool-text protection (a tool result's special-token strings stay TEXT) | block `0016` (r382 `0012`) | PR #360 | **register** ✅ |
| [@overdoingism](https://github.com/overdoingism) | an FFN's GLU may take the memory of its gate (in-place fold) | block `0000` (r382 `0000`) | PR #334, item 1 of 3 | **register** ✅ |
| [@briansp2020](https://github.com/briansp2020) | the hybrid HIP all-reduce's original contribution | block `0002` (r382 `0001`) | existing trailer | **register** ✅ |
| [@briansp2020](https://github.com/briansp2020) | BF16 dense weights take MMB while hipBLASLt is off | block `0006` (r382 `0006`) | PR #340 | **register** ✅ *as "brian"* |
| [@briansp2020](https://github.com/briansp2020) | the NVFP4 dequant with the E2M1 table in registers (`mmb_fp4_lut4`) and the NVFP4 block prefetched in `load_regs`, with the exhaustive exactness argument and the three-arch measurement | block `0006` (r382 `0006`) | PR #379 | **register** ✅ *as "brian"* |
| [@briansp2020](https://github.com/briansp2020) | the same register-table dequant extended to MXFP4 (an E8M0 scale has no significand, so the product is exact too), with the per-scale-code exactness check and the measurement that says RDNA4's mask makes it inert there; the hunks sit in the blocks that own each line (the function and launch sites here, `0012`'s dispatch/row-byte terms, `0016`'s switch comment) | block `0006` | PR #395 | **register** ✅ |
| [@briansp2020](https://github.com/briansp2020) | the qwen4exp hyper-connection chain's original contribution | block `0010` (r382 `0011`) | existing trailer | **register** ✅ *as "brian"* |
| [@briansp2020](https://github.com/briansp2020) | the opt-in `-of tp-ffn-even` even FFN split, and the `--optional-features` tag layer | block `0014` (r382 `0009`) | PR #342 | **register** ✅ |
| [@briansp2020](https://github.com/briansp2020) | sequence parallelism — the qwen4exp hyper-connection chain, token-split | block `0010` (r382 `0012`) | PR #315 | **register** ✅ |
| [@briansp2020](https://github.com/briansp2020) | the server's KV admission: the max-min fair share, the reply reserve, the deferral | block `0016` (r382 `0016`) | PR #370 | **register** ✅ |
| [@briansp2020](https://github.com/briansp2020) | the attendance pool's stale-KV drop (`ggml_kv_pool_drop`) | block `0014` (r382 `0014`) | PR #369 | **register** ✅ |
| [@briansp2020](https://github.com/briansp2020) | the KV full stop — a reply that outgrows its reserve ends with a length stop instead of an HTTP 500, the prompt-fill cap that keeps the batch from splitting, and the repro | block `0016` (r382 `0016`) | PR #372 | **register** ✅ |
| [@briansp2020](https://github.com/briansp2020) | the max-min prompt share divides the PASS's budget (`budget_before`), so two prompting slots get 1024/1024 instead of 1365/682; plus the analysis, the repro and the `-lv 5` evidence | block `0016` (r382 `0016`) | PR #376 | **register** ✅ |
| [@briansp2020](https://github.com/briansp2020) | with the lazy idle slots OFF, save and clear the idle slots BEFORE the prompt-cache restore (the eager pass ran after the launch, so a restore failed for want of cells and re-prefilled the whole prompt, or landed above the idle slots' cells and kept that offset); plus the two-agent repro and the eight-arm table | block `0016` (r382 `0012`) | PR #380 | **register** ✅ |
| [@briansp2020](https://github.com/briansp2020) | Windows host memory — the WDDM free figure and the working-set release of an uploaded mapping | block `0012` (r382 `0009`/`0011`/`0012`/`0014`) | PR #269 | **register** ✅ |
| [@briansp2020](https://github.com/briansp2020) | the scheduler/slab/offload series (the async input ring, the wide-band redirect, the sizing rules, … — the per-feature landings are in `archive/docs/patch-notes-history.md`) | block `0001` (r382 `0002`/`0005`/`0010`) | PRs #169 #177 #182 #194 #253 #256 #266 #267 #335 #337, and others | **register** ✅ |
| [@burnoutIA](https://github.com/burnoutIA) | the VERIFY band's WMMA `iu8` matvec family (opt-in `--wmma-verify`) | block `0003` (r382 `0007`) | PR #317 | **register** ✅ |
| [@burnoutIA](https://github.com/burnoutIA) | the fused MoE / k-quant decode contributions that carried this trailer | block `0007` (r382 `0008`/`0010`) | existing trailers | **register** ✅ |
| [@slavap](https://github.com/slavap) | the cross-backend input copy ordered on a PER-COPY event (one event per copy, so a queued wait is never re-bound) | block `0012` (r382 `0012`) | PR #268 | **register** ✅ |
| [@slavap](https://github.com/slavap) | two-lane prefill — `LLAMA_PREFILL_LANES` | `optional/two-lane-prefill` (`0100`) | PRs #268 #279 #284 #296 #301 | **co-author** ✅ |
| [@mjohanning99](https://github.com/mjohanning99) | the hybrid all-reduce's original contribution | block `0002` (r382 `0001`) | existing trailer | **register** ✅ *as "Marvin Johanning"* |
| [@mjohanning99](https://github.com/mjohanning99) | the dense Q5_K VDR-4 dot product, and the opt-in RDNA3 Q6_K MMQ band | block `0003` (r382 `0007`) | issue #374 | **register** ✅ |
| [@DanoPTT](https://github.com/DanoPTT) | the dense **Q6_K** VDR-4 dot product (32 elements per call, one integer chain per sub-block), RDNA4 build-time opt-in `-DGGML_HIP_RDNA4_Q6K_DENSE_VDR4`, default off | block `0003` (r382 `0007` + `0010`) | PR #386 | **register** ✅ *as "DanoPTT"* |
| [@overdoingism](https://github.com/overdoingism) | the shared-expert down epilogue's rounding: `__fmul_rn(...) + c` is contracted into an fma on HIP, so the epilogue rounded once where the chain it replaces rounds three times (diagnosis from the source plus the emitted ISA, with the two ways out spelled out) | block `0006` (r382 `0008`) | issue #377 | **register** ✅ |
| [@mjohanning99](https://github.com/mjohanning99) | the S2 exact top-k fast path now reproduces a penalty instead of standing down | block `0014` (r382 `0012`) | issue #366 | **register** ✅ |
| [@mjohanning99](https://github.com/mjohanning99) | mixed K/V cache types (K `q8_0` with V `q4_0`/`q5_0`/`q5_1` on 256-wide attention) | `optional/mixed-kv` (`0101`) | PR #312 | **co-author** ✅ |
| [@kapojko](https://github.com/kapojko) | the padded GQA-6 tile fold: six real query heads in one padded eight-column block (`ncols1 1, ncols2 8`) for head-256/GQA-6/native-q8_0 at width 1..8, as a self-contained kernel TU so no ordinary tile instantiation moves — the isolation rework the R1-R6 review asked for, plus the decode-width evidence, the added `test-backend-ops` coverage and the RDNA3_0 arch gate | block `0004` (r382 `0005`) | PR #362 | **register** ✅ *as "Yuriy Kapoyko"* |
| [@noctrex](https://github.com/noctrex) | the RDNA3_0 `mmb_arch_defaults` row stands the routed MoE (`MUL_MAT_ID`) prefill down (`c.routed = 0`): the delivery's block-13 MMQ ids path already does it better on gfx1100, plus the depth-curve campaign, the dense-MMB controls and the negative on IQ4_XS decode | block `0006` (r382 `0006`) | issue #385 | **register** ✅ |
| [@mjohanning99](https://github.com/mjohanning99) | head-256 prefill attention under a tensor split must not pad a GQA lane: the split-aware `ncols2` rule picks 8 for a group of 6, so a quarter of the prefill KQ/VKQ work is padding. The report supplied the switch, the RDNA3 half's diagnosis (spills, the `#31746` pointer, the two-arm mixed-pair reasoning) and every number in the table, including the perplexity/KLD controls | block `0004` (r382 `0005`) | issue #381 | **register** ✅ *as "Marvin Johanning"* |
| [@martino2k6](https://github.com/martino2k6) | issue #400, both halves of the same class: (a) `uses_dft()` omitted `DRAFT_DFLASH2`/`DRAFT_LILICORR`, so `--spec-type draft-dflash2 -md <head>` loaded no drafter at all (found by them 2026-11-28, amended into block 0009 at r379), and (b) the draft `target_layers` pre-size kept a SECOND type allow-list naming only DFLASH/DSPARK, so the strict spellings attached but took the re-allocating path - their `git apply`-verified two-line diff plus the `-lv 4` prediction of how to see it fire; and the same-run repro of "a dead `-md` costs decode", which localised `need_n_rs_seq()` answering `n_max` from the enabled TYPE alone (r406) | block `0014` (r382 `0002`/`0009`) | issue #400 | **reported** ✅ |
| [@ravel7524](https://github.com/ravel7524) | RDNA3 (gfx1100) head-256 prefill: Q streamed from shared memory, one K and one V batch per iteration and a sched barrier per WMMA — register spills 720 VGPRs / 1312 B scratch to 30 / 128 B, the attention call 10.16 -> 6.98 ms | block `0004` (r382 `0005`) | upstream PR [ggml-org/llama.cpp#31746](https://github.com/ggml-org/llama.cpp/pull/31746) | **register** ✅ |
| [@jstamagal](https://github.com/jstamagal) | three RDNA2 (`gfx1030`) items: the FA tile-cap removal, the one-warp narrow `RMS_NORM`, the `H * n_seqs` GDN chunked gate and the rows-abreast MoE K walk (`RDNA2`-gated) | blocks `0004`/`0005`/`0006` (r382 `0005`/`0008`/`0010`) | PR #338 | **register** ✅ |
| [@RikshaDriver](https://github.com/RikshaDriver) | the three kq-mask fills that lacked their sibling's buffer guard | block `0004` (r382 `0005`) | PR #222 / issue #221 | **register** ✅ |
| [@briansp2020](https://github.com/briansp2020) | **the batched state copy's destination is the defect** — PR #375 measured the per-row path (one queued 1-D copy per token row, 207 408 of them on a 226.5 MiB state, 99 % of the save's enqueue), showed a 4-6x win from moving the interleave into the copy, and its `0001` is the reason the copy layer was **ruled out** as the place to fix it: the fix had to move the DESTINATION.  `archive/work/state-stage-per-device/` exists because of that report, its step-0 census measures the diagnosis it supplied, and nothing of its code ships (the campaign beats the same numbers with a packed per-device destination and no host callback; the campaign's split-plan change (block `0009`) and the `d2h:` census (block `0014`) were prompted by the same report, and block `0012` carries the `Reported-by:` trailer) | block `0012` (r382 `0012`) | PR #375 | **register** ✅ |
| [@briansp2020](https://github.com/briansp2020) | **issue #407's conv-fold race**: traced the qwen4exp `-sm tensor` non-repeatability to `conv_out` sharing memory with `x` (the tile k / tile k-1 read as `y`), named the 128-token tiling as the mechanism, and supplied two of the shipped hunks -- the compute-time overlap decline in the matcher and dropping `__restrict__` from the kernel's `state` because a snapshot destination may BE that row.  The root cause turned out to be one level down (a pre-allocation matcher reading `data` pointers, which under the Meta backend all share one sentinel) and the dep ending one node early; the report is what made both visible | block `0010` | issue #407 | **register** ✅ |
| [@briansp2020](https://github.com/briansp2020) | **issue #408's missing operand**: showed that the MoE down + weighted-reduction fold's output depends on tensor layout on gemma4, isolated it to the fold's eligibility checks (a `graph_optimize` reorder flipping one layer), and named the mechanism -- the down's per-expert weight scale is applied inside the matmul since upstream `a38695013` while the fold applies its own multiply after the dot product.  No code of theirs ships; the diagnosis is the whole finding (a 25 % decode-PPL error that every text arm passed) | block `0006` | issue #408 | **register** ✅ |
| [@d32768](https://github.com/d32768) | the masked-V HIP fixes and the FA prefill staging arena bound | block `0004` (r382 `0005`) | PR #181, PR #198 | **register** ✅ |
| [@Nyshone](https://github.com/Nyshone) | the Q8_1 MUL fusion's reader count ignored VIEWS, so a LoRA's delta was computed from a buffer nobody wrote — reported with the guard analysis and a one-hunk patch (the shipped form is the shared helper plus the census line) | block `0011` (r382 `0010`) | issue #331 | **register** ✅ |
| Simon Teixidor | the MTP draft vocabulary subset (`--spec-draft-mtp-vocab N`) | block `0013` (r382 `0013`) | existing trailer | **register** ✅ |
| Laurent Zuijdwijk | the MTP draft vocabulary subset | block `0013` (r382 `0013`) | existing trailer | **register** ✅ |
| Martino B | the MTP draft vocabulary subset | block `0013` (r382 `0013`) | existing trailer | **register** ✅ |

## Reports and diagnoses (their code is not in the tree, but the fix is theirs)

These are credited with `Reported-by:`/`Suggested-by:` at the next re-cut and are named in the block's
`patches/README.md` note **today**.  A report that produced a delivery change is an ownership claim: it is the
diagnosis, and often the patch was written against it.

| contributor | what they found / asked for | changed | evidence | credit |
|---|---|---|---|---|
| [@DanoPTT](https://github.com/DanoPTT) | the Flash-Next prefill deficit and the streamed-slot comparison that started `wip/flash-next-prefill`; issue #368's reserve/stand-down shape (an r369 block-10 amendment); #237, #278, #291, #363, #365, #138, #45 | block `0001` (r382 `0010`) | issues #45 #138 #237 #278 #291 #363 #365 #368 | **register** ✅ |
| [@hermeticvm](https://github.com/hermeticvm) | the cache-off host-tier GPU page fault (issue #272) — reproduced, then fixed | block `0013` (r382 `0002`) | issue #272 | **register** ✅ |
| [@jstamagal](https://github.com/jstamagal) | the BF16 `RMS_NORM` + `MUL` (+ `ADD`) abort (PR #339) — it reproduced a real r324-r327 defect, already gone at the r328 re-base | block `0007` (r382 `0010`) | PR #339 | **register** ✅ |
| [@plchldr](https://github.com/plchldr) | the `-sm layer` host-expert garbage-prefill report that produced the event-ordering fix | block `0008` (r382 `0009`) | issue #33 | **register** ✅ |
| [@tazmaniax](https://github.com/tazmaniax) | the gfx1100 `-lme`/GTT report behind `TODO` #347 | block `0015` (r382 `0015`) | issue #347 | **register** ✅ |
| [@tazmaniax](https://github.com/tazmaniax) | issue #401: the gfx1100 head-256 attention text move pinned to r372's row (identical first 36 tokens, token 37 the pivot) and isolated with a one-header revert, plus the request for a documented opt-out — r405 ships the `GGML_HIP_FA_RDNA3_Q256_REG` escape with their revert as the arm it reproduces | block `0004` | issue #401 | **suggested** as "Chris Webb" ✅ |
| [@tazmaniax](https://github.com/tazmaniax) | issue #403: the dense Q5_K VDR-4 text move isolated to r368's dot product, with the 811 008 scaled-integer checks that proved both forms exact against a scalar decoder and the one-block rounding difference that made the change a K-partition move rather than a bug — the measurement the r405 VDR-2 escape and the corrected kernel comment rest on | block `0003` | issue #403 | **suggested** as "Chris Webb" ✅ |
| [@xxyygt](https://github.com/xxyygt) | the MoE device-remap findings folded into the cache's decode path | block `0008` (r382 `0009`) | issue #219 | **register** ✅ |
| [@a-n-t-0](https://github.com/a-n-t-0) | the original issue-#30 prefill reproduction | block `0004` (r382 `0005`) | issue #30 | **register** ✅ |
| [@autopeasant](https://github.com/autopeasant) | two offline ctests still encoded upstream's mixed-K/V rule while the delivery refuses a mixed pair on every model (`test-kv-cache`'s diagnostic, `test-fp8-kv`'s `K=f8_e4m3`/`V=f16` arm) -- reported with the exact command and the upstream control, and made the same reporter's tree green.  The sweep over the rest of the suite then found block 14's windowless device lookup and block 12's zero-length state copy, and block 14's long-first abbreviation pair | block `0012` (r382 `0010`) | issue #382 | **register** ✅ |
| [@julianlam](https://github.com/julianlam) | **the published image carried no code object for his Phoenix APU**, and the diagnosis was the whole defect: a `gfx1102` iGPU used for the mmproj beside a discrete card aborted with `ROCm error: invalid kernel file`, and he found the cause by comparing the delivery image's `AMDGPU_TARGETS` list (6 arches) against upstream's `rocm.Dockerfile` list (which carries `gfx1101`/`gfx1102`).  The matrix is 15 arches at r400, and the builder now logs the matrix it really built | `.devops/rdna-rocm.Dockerfile`, `scripts/build-containers.sh` | issue #404 | **register** ✅ |
| [@slavap](https://github.com/slavap) | the `gfx1103` request (Ryzen Z1 Extreme / Z1) that widened the same matrix, with an offer to verify the image and bench it on that hardware (compiled, unvalidated here, so a report from it is informational) | `.devops/rdna-rocm.Dockerfile` | issue #404 | **register** ✅ |
| [@julianlam](https://github.com/julianlam) | **issue #413: `--list-devices` shows `ROCm0` twice on r400+** -- reported the regression against r383 with the two-line output (`ROCm0: ... 760M (gfx1103)` beside `ROCm0: ... R9700 (gfx1201)`), the detail that decides it (the first listed device is the iGPU, so that is what a load picks, and `-e ROCR_VISIBLE_DEVICES=1` is his workaround), and the question that made it a bug rather than a cosmetic one: whether the second GPU is still addressable.  It is not: `ggml_backend_dev_by_name()` takes the first match, so `-dev ROCm0` resolved to the iGPU and `-dev ROCm1` failed with `invalid device` on a one-device-per-architecture box.  The trace was ours (r401's per-arch libraries each renumber the devices they serve from zero), the shape was reproduced here with a gfx1036 library beside the gfx1201 one, and `scripts/gate-arch-variants.sh` arm 6 now pins it -- no code of theirs ships | block `0001` (`ggml-cuda.cu`, the device name) | issue #413 | **register** |
| [@julianlam](https://github.com/julianlam) | **issue #415: a hard abort at model load on the r408 image, and the diagnosis that named the right contract** -- `ROCm error: invalid configuration argument` at `ggml-cuda.cu:154` inside a `mul_mat_vec_q` launch on his eGPU (iGPU `gfx1103` at HIP 0, card at HIP 1), plus the two candidate fix directions and the reason only one of them is real ("`ggml_cuda_get_device()` must return an index into `info.devices[]`"), and the observation that r408's gate arm could not see it because it never LAUNCHED on the filtered table.  The crash reproduced here byte for byte and both the accessor and `scripts/gate-arch-variants.sh` arm 7 follow that direction -- no code of theirs ships | blocks `0001`/`0002`/`0006`/`0008` (`ggml-cuda.cu`, `allreduce-hip.cu`, `mmb.cu`, `moe-expert-cache.cu`, `common.cuh`) | issue #415 | **register** |
| [@Nyshone](https://github.com/Nyshone) | **a missing `#include <stdexcept>` in a delivery-added file** -- `src/llama-kv-region.cpp`'s `throw std::runtime_error` compiles on libstdc++/libc++ (both reach `<stdexcept>` transitively) and fails on Windows with the MSVC STL (`no member named 'runtime_error' in namespace 'std'`), reported with the exact toolchain, the failing line and the one-line fix.  The audit it prompted found the same defect in `src/llama-expert-gtt.cpp`, and `scripts/check-windows-portability.sh` now fails on the class | block `0014` (the file) + `0015` (`llama-expert-gtt`) | issue #406 | **register** ✅ |
| [@En3Tho](https://github.com/En3Tho) | **issue #412's r401 -> r403 decode regression** -- reported that a fresh build went from 70-100 t/s to 40-70 t/s "at 100k+ prompt tokens" against a two-day-old build, on 2x RX 9070 XT with `-sm tensor`, and supplied the one thing that made it decidable: the model (Qwen3.8-27B Q4_K_M) and the r383/r403 base pair.  The trace is ours (a q4_0/q4_1/q5_0/iq4_nl KV cache lost its compiled FA pair in r401 and stages both operands to f16 on every attention op: -22.4 % decode at d98304, flat at d0), and the report is what surfaced it -- no code of theirs ships | block `0000` (the `GGML_CUDA_FA_QUANTS` default) + `0017` (the `docs/build.md` row) | issue #412 | **register** |
| [@Nyshone](https://github.com/Nyshone) | **the arch-variant loader's `path::native()` used as a narrow string** -- `ggml_backend_variant_serves` and the arch-probe skip mix `std::filesystem::path::native()` (a `std::wstring` under `_WIN32`, where `path::value_type` is `wchar_t`) with `std::string`/`const char *`, so a Windows build stops on four lines; reported with the toolchain, every failing line and a verified `.string()` patch.  The shipped form converts through the file's own `path_str()` helper (u8string, C++20-safe) and compares the probe name as a path, and `scripts/check-windows-portability.sh` now fails on the class with a `--self-test` | block `0001` (`ggml-backend-reg.cpp`) | issue #409 | **register** ✅ |
| [@DanoPTT](https://github.com/DanoPTT) | **the independent confirmation of issue #409 on a second Windows toolchain** (ROCm SDK 10.0 clang + MSVC STL 14.44 / VS 2022, gfx1201, Ninja, at r401 **and** r402), plus the `path_str()` suggestion: `path::string()` converts through the active ANSI code page, so a backend directory under a non-ASCII profile path could throw or come out mangled, while `path_str()` keeps UTF-8 and is the file's own idiom.  Verified to build and run on an R9700; their build is `GGML_BACKEND_DL=OFF`, so it exercises the compile fix and not the variant-selection path | block `0001` (`ggml-backend-reg.cpp`) | issue #409 | **register** ✅ |
| [@DanoPTT](https://github.com/DanoPTT) | **issue #398, the MoE gather's used-expert bitmap lost on gfx1201 + Windows, and the fix** -- their campaign localised a NaN prefill (~1 start in 4, 90k prompt, `-ub 8192`, mirror pool) to the bitmap that `moe_cache_gather_mask_kernel` builds and the gather reads one kernel later: host writes ruled out with a +-4 KB watch, stream order proven with device clock stamps, the async batch kernel's argument struct verified in-kernel, ids intact, a private per-gather buffer still failing, `hipDeviceMallocUncached` still failing, and the same 64 B allocated FINE-GRAINED passing 14/14.  The shipped form is their `gather_mask_malloc` with the delivery's env-var/`WARN`-fail-soft shape, and the gate (`scripts/gate-gather-mask.sh`) pins the memory type and the used test's answer-neutrality on this box, where the bug does not reproduce | block `0012` (`moe-expert-cache.cu`) | issue #398 | **register** ✅ |

## Debt, and how it is paid

* **No trailer debt at r383 (2026-11-29).**  The rows read **1 author, 42 register, 0 debt**: the re-cut dropped the
  per-block trailers by the maintainer's decision (see the mechanism section above), and every row is satisfied by
  this register plus the block it names.  `--strict` is green, so a contribution that arrives without a row still
  fails the check immediately.
* **Trailer debt history: CLEARED at r370 (2026-11-27).**  The 25 contributions that were shipped without a trailer were
  paid in one **message-only re-cut**: every block's message gained the trailer the row records (`Co-authored-by:`
  for code, `Reported-by:`/`Suggested-by:` for a report), so **all 19 block trees are byte-identical to r369**
  (`diff` of the two chains' tree lists is empty) while the patch sha256s and `release.json.tip` moved.  The
  register now reads **1 author, 24 co-author, 7 reported, 1 suggested, 0 none**, and `scripts/check-credit.sh
  --strict` is wired into `validate-set.sh`, so a future contribution cannot land uncredited.
* **Unattributed**: the docs name these contributions without the person's handle — fill them in when it is known
  rather than leaving the credit with the PR number alone:
  * PR #298 — the copy-engine `q8ce` all-reduce chain concept (blocks `0001`).
  * PR #344 — the DeepSeek-V4 hyper-connection band kernels (block `0011`).

## Adding a row (do this in the same change that lands the work)

1. Name the person in the block's `patches/README.md` note with their PR/issue — that is the note a consumer reads.
2. Add a row here with `landed in`, `evidence` and the `credit` form you actually put in the patch (not the one you
   intend to).
3. Put the credit in the patch: `git commit --amend` the block commit with
   `Co-authored-by: Name <email>` (or `Reported-by:`/`Suggested-by:`), using the identity from their commits when
   known.  For a contribution that IS whole-cloth a block, make them the block's **author** instead
   (`git commit --amend --author="…"`), as block `0017` does.  Never strip an existing trailer, and never rewrite
   someone's authorship at a re-cut.
4. `scripts/check-credit.sh` enforces the mechanical half: every handle named in `patches/README.md` has a row here,
   every row's claimed `credit` form is really in the named patch, and no row names a block that does not exist.
