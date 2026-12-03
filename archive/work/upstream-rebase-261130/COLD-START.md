# COLD-START — resume in five minutes

A new session, no memory of the last one.  Read in this order; do not skip to the commands.

1. [`README.md`](README.md) §0 — the directive (in substance).  **§0.1 is the direction rule:
   we ADD upstream, we do not REPLACE the delivery**; §0.2 is the guard that makes it mechanical.  Nothing below
   makes sense without it.
2. [`PROCEDURE.md`](PROCEDURE.md) §0 — the three questions for a conflict, and the `preserve.py` guard.
3. [`LEDGER.md`](LEDGER.md) — the first row that is not `DONE` is where you start.
4. [`DECISIONS.md`](DECISIONS.md) — **any `OPEN` entry at or before your stop point means STOP AND ASK**;
   there is nothing to do until the maintainer answers.
5. [`TRAPS.md`](TRAPS.md) Part 1 (merge mechanics) and Part 3 (the measured facts).  Parts 2 and 4 as needed.

---

## START HERE for the r400 release

**[`HANDOFF-r400.md`](HANDOFF-r400.md) is the session-13 brief** -- state, the 19 residual files with their owners,
the MTP four-axis requirement, the H2 gate ladder and the tag/push/image/`main` sequence.  The sections below are the
climb's history.

## Where the ladder is right now (2026-12-01, session 12) — **the ladder is AT THE SNAPSHOT TIP; `A196`-`A269` carried, `D108`'s `0300` refresh landed, and the NEXT ACTION is Phase 3 = the `B` re-cut (D110), which is a RELEASE ACTION and needs the maintainer's word first**

**`A263`-`A269` are carried, all `PASS`** (six clean, one union), and `carry` = **`83e57a260`**, tree **`0407e1800`**,
clean, no `MERGE_HEAD`, rebuilt green (**`build 13067`**).  `git rev-list --count --no-merges master ^carry` = **0**.

| hop | upstream | what | how |
|---|---|---|---|
| `A263` | `9fde456d3` | metal short-row soft_max/sum_rows | clean -- the one overlap file is `test-backend-ops.cpp` and it is upstream's single `test_mean {4,37,2,3}` row, read against the DELIVERY's constructor (T-51) |
| `A264` | `f6621d0ad` | vendor stb-image-2.34 | clean |
| `A265` | `89bfabaf8` | jinja `replace` with `count=0` | clean |
| `A266` | `808d1fed5` | BERT dense output projections | clean |
| `A267` | `2924a0e26` | Qwen3-ASR context placement | clean (`common/chat.*` carry a delta of zero against upstream) |
| `A268` | `a346a49f8` | model: `get_yarn_attn_factor` | **UNION**: one conflict region in `src/llama-model.cpp` that is pure adjacency misalignment (the delivery's `mtp_draft_vocab` block sits where upstream inserts the new virtual) -- both kept; `llama-context.cpp`'s yarn block has no delivery delta, so upstream's refactor lands verbatim |
| `A269` | `81a22ceb7` | webgpu mat-vec workgroup | clean -- **the snapshot tip** |

**`D108`'s `0300` refresh is done as `83e57a260` (a delivery commit, not an upstream carry).**  It found a real defect:
`0300`'s arch gate tested `== LLAMA_SPLIT_MODE_TENSOR`, so `-sm relaxed-tensor` skipped `llm_arch_supports_sm_tensor()`
**wholesale**.  It now gates both modes through `llm_split_mode_is_tensor_like()` and relaxes exactly one row -- the MoE
amax rescale's (`llm_arch_mmid_down_bf16()`) -- with `llama-bench`'s own `-sm` parser/`split_mode_str()` taught the mode
(they `GGML_ABORT`ed on it, so the relaxation could not be measured with the delivery's instrument).  A temporary probe
proved the mode **non-vacuous** on flint (374 `PER_DEVICE` tensors, 0 `NONE`+`PER_DEVICE` mixes) and a speculative
compatibility widening was measured as never firing and **reverted**.  `0300` stays **TEMPORARY**, not renumbered.
Details: `LEDGER.md` §"Phase 2", `DECISIONS.md` D108.

**Phase 3 has STARTED and is NOT finished** (`LEDGER.md` §"Phase 3 — in progress"): the `git am` probe met block
`0000`'s 8 conflicted files, the run was aborted cleanly (`recut` = `81a22ceb7`), and the tooling + the two findings
(a **split definition** across blocks `0000`/`0007` in `ggml.c`; 105 of 563 touched files moved upstream) are in
`recut-tools/` and the ledger.  **The tree oracle is now `3f8f8aa25`** (`carry` = `34a97ca2f`).  Issue #406 (missing
`<stdexcept>` in two delivery-added files) and the container arch matrix (issue #404, 15 arches) are DONE.

**NEXT ACTION — Phase 3, the `B` re-cut at the tip (D110), for release `v18-81a22ceb7-r400` (`DECISIONS.md` D113:
the revision is set explicitly -- `r386`-`r399` are never issued).  It is RELEASE-side work: report first, then wait.**  It owes
`patches/` re-cut onto `81a22ceb7` with the tree oracle equal to the re-cut's own `T` and `check-block-closure.py` **0**;
the `FILE-SET-RETIREMENTS.tsv` rows from the earlier handovers (the 261 old per-(head,type) instance names, upstream's 21
typed f16-f16 mma files, the retired `GGML_SCHED_EVENTS`, the 512-head build-order hoist); the two delivery predicates
that live only in the carry chain placed in the blocks that own their files (`mmq_few_use_wmma()`, D112, in block 07's
`mmq-few.cu`; and the `A242` warp-reduction arm's selection in `common.cuh` **if it is kept** -- D107 promotes it only on
a measured win, which came back empty); `make-release.sh` + `validate-set.sh` green; `preserve.py` and
`check-shlib-symbols.sh` green on the re-cut tree; then `scripts/fork-refresh.sh --build --gates --push` (personal fork
only) and `scripts/build-containers.sh --verify-only` after the off-host worker has pushed the images.  **The `main`
branch's two `README.md` edits are already in this branch** (`git log HEAD..main` empty) -- re-check at the cut.

**Gate at the tip:** build `13067`; `preserve.py` PASS (per hop and on the refresh); `check-shlib-symbols.sh` **29/29**;
all six text arms -- `1c5d32ac537d` (4B 1 GPU `-sm layer`), `1c5d32ac537d` (4B 3 GPU `-sm tensor`), `9d322259ff60` (27B
2 GPU), `627b2ebd7792` (35B-A3B `-ncmoe 24` 2 GPU **and** 3 GPU `-sm tensor`), flint `8ec5510e801e` (`-sm layer`,
`-sm relaxed-tensor`, and with `LLAMA_MOE_AMAX_SKIP=1`); prefill KLD **0.000000 / 100.000 %**; `FLASH_ATTN_EXT`
**7721/7721**, `MUL_MAT` **2876/2876**, `MUL_MAT_ID` **1097/1097**, `MEAN`/`SOFT_MAX`/`SUM_ROWS` green (one device,
`-j 8`); GPU faults clean; T-50's symbol check holds; no `fusion.cu`.

**The one open finding is the maintainer's, not a stop: `TODO` #410** -- `src/models/qwen4exp.cpp`'s `LLAMA_SEQPAR` gate
tests `!= LLAMA_SPLIT_MODE_TENSOR`, so seqpar declines under `-sm relaxed-tensor`; converting it would engage an
unvalidated delivery feature, so it was left declining with a census line.

## Where the ladder was at session 11's close (2026-12-01 — superseded by the section above)
 — **`A196`-`A262` carried and green; SEVEN hops from the snapshot tip, no OPEN decision in the way**

**`A256`-`A262` are carried, all `PASS`** (two unions, one port, four clean).  `carry` = **`1acb17eb1`**, tree
**`a9d4c44da`**, build **`13052`**, clean, no `MERGE_HEAD`.

| hop | upstream | what | how |
|---|---|---|---|
| `A256` | `57577675a` | server `--json-schema` to chat parsing | UNION: `json_schema` appended to `server_chat_params` + its positional initialiser (T-6) |
| `A257` | `9fcc40d3d` | kv arg parser shared with llama-bench | clean |
| `A258` | `9a278b02b` | Anthropic `/v1/messages` timings | clean |
| `A259` | `57d0c6217` | Metal pipeline cache lookup | clean |
| `A260` | `2f94007cc` | Vulkan FA row-tile fold | UNION in the **test fixture** only (see T-51) |
| `A261` | `bf062c601` | SYCL f32->f8_e4m3 device code | clean |
| `A262` | `aa631e031` | **FA bias API rename + generalisation** | PORT (see below) |

**`A262` is the session's port.**  Upstream renamed `fattn_indexed_bias` -> `fattn_bias_indexed` (fields
`table`/`indices` -> `bias`/`bias_idxs`), `add_indexed_bias` -> `set_bias`, `has_indexed_bias` ->
`bias_is_indexed`, `add_sinks` -> `set_sinks`, and made `set_bias` express a DENSE bias -- which its own
`set_bias_validate` refuses outright, so the indexed form stays the only reachable one.  The delivery's CUDA files were
taken whole with upstream's rename applied in one scripted pass (protected identifiers: the two API names and the
delivery's validator), then the struct fields and four hand edits: **33 conflict markers became 4 hand edits.**  The
delivery's `ggml_validate_flash_attn_ext_indexed_bias` is **gone** -- upstream's `set_bias_validate` is the same
predicate, generalised -- and its three call sites read upstream's `has_bias`/`bias_is_indexed` pair.  `build_attn_mha`
gained `bias`/`bias_idxs` and lost `kq_b`; the derived-mask lookup in `llama-graph.cpp` now guards on `bias`.

**Two traps recorded (`TRAPS.md` T-51), both from rename hops:** (1) `A260`'s nine new test rows passed positional
arguments in *upstream's* order, which the delivery's longer `test_flash_attn_ext` constructor reads as a mask **hole**
-- rewritten to `0, false, false, false, 0, 1, true`; (2) an upstream helper that subsumes a delivery helper must
replace it, not sit beside it.  Both are invisible to every gate, which is why they are written down.

**NEXT ACTION — climb the last seven hops, in order:** `9fde456d3`, `f6621d0ad`, `89bfabaf8`, `808d1fed5`, `2924a0e26`,
`a346a49f8`, `81a22ceb7` (the snapshot tip).  `CONFLICT-MAP.tsv` predicts two collisions: **ord 263** (`9fde456d3`,
Metal `soft_max`/`sum_rows`, 1 file) and **ord 268** (`a346a49f8`, `get_yarn_attn_factor`, 4 files).  Bash loop:
`for c in <list>; do git merge --no-ff --no-edit $c || break; done` with `preserve.py` per hop.  Then:
1. **`D108`'s refresh of `0300`** at the last hop (it stays TEMPORARY, not retired; upstream's own placement refusals
   added in the delta take `llm_split_mode_is_tensor_like()`, the `A182` precedent).
2. **The `B` re-cut** (D110) -- which is the release-side work, and it owns the `FILE-SET-RETIREMENTS.tsv` rows, the two
   delivery predicates that now live only in the carry chain (`mmq_few_use_wmma()` from D112 and, if it is kept, the
   `A242` warp-reduction arm's selection), `make-release.sh` / `validate-set.sh`, the fork-branch refresh and the
   off-host images.
3. Then the session can stop: nothing is pushed, nothing is tagged.

**HARNESS — the one efficiency change this session found.**  The op matrix is **per-device and identical on the same
arch**, so pin **ONE** device and use the parallel worker: `HIP_VISIBLE_DEVICES=0 test-backend-ops -j 8 -o FLASH_ATTN_EXT`
(2066 cases in **34 s** on an `hsk=128` filter, the full 7721 in ~2 min) instead of `HIP_VISIBLE_DEVICES=0,1,2` without
`-j` (~7 min, i.e. 3x the cases for no extra information).  Only the **text** and **KLD** arms need the real device
count (`0`, `0,1`, `0,1,2`).  `-p <regex>` narrows further, and `perf` mode skips the CPU reference when only timings
are wanted.  Everything else in the harness is unchanged (no `-lv` on a hash arm, `-lv 4` on a census arm, never `-lv 3`,
`--single-turn --no-display-prompt`, everything inside `timeout`, never benchmark in parallel).

## Where the ladder was at session 11's mid-point (2026-11-30 — superseded by the section above)

**Session 11 carried three more hops.**  `A240` = `3cadf644b` (upstream's own `AGENTS.md`/`CONTRIBUTING.md` rework) and
`A241` = `16f090f92` (Python server-test fixtures) were both **CLEAN**, as `CONFLICT-MAP.tsv` said they would be (neither
has an overlap file); one ledger block, `preserve.py` PASS per hop.

**`A242` = `ec3dac264` is CARRIED as `2fc11715e` (tree `cc967b1b2`) — a PORT, and the arm it adds was NOT promoted.**
This was `D107`, whose premise the previous session had already corrected: the commit is the **warp-level** sum
reduction (DPP + `ds_swizzle`), not the inter-GPU collective of block `0002`, and the delivery already owned that
function.  So the hop is the T-1 archetype: **one** templated body (`warp_reduce_sum_impl<T, width,
only_lane0_is_used>`) with exactly one implementation compiled per build -- the delivery's DPP XOR butterfly the default
(offsets 16,8,4,2,1, still `__shfl_xor`'s own order and still bit-identical to it), upstream's ddp/`ds_swizzle` arm
behind `-DGGML_HIP_WARP_REDUCE_UPSTREAM` (offsets 1,2,4,8,16 -- a different fp32 association), and `__shfl_xor` still
reachable and still winning over the arm via `-DGGML_HIP_NO_DPP_XOR`.  Upstream's capabilities were added to all three
(the lane-0 parameter, width 64, the `float2` form, the twelve lane-0 call sites, `vendors/hip.h`'s primitives).
**`D107`'s promotion criterion came back empty**: op level 0.998-1.002 at 2 and 3 GPUs, and end to end `tg128`
**-0.86 %** at 2 GPUs / +0.08 % at 3 -- so the default did not move and nothing was traded away.  Three conflicts
(`common.cuh`, `mmvf.cu`, and `mmvq.cu` where git misaligned two functions because the delivery had moved
`mul_mat_vec_q_moe` to `mmvq-moe.cu`); two recorded deviations from upstream's literal hunks (upstream's own
one-write-per-warp rule applied to the two `mmvq` sites it left unguarded -- `TRAPS.md` **T-49** -- and its redundant
extra reduce not taken).  **The reusable finding, `INVARIANTS.md` `r387-wip`:** a reduction-order change is
**text-blind** (all three H0/K-quant references reproduced byte-identically at 1-3 devices) while its prefill KLD reads
**0.000643 / 98.980 %** -- so the KLD point is both the oracle and the proof that a device-side macro arm is compiled in.

**Nothing is half-merged:** `carry` = `2fc11715e`, clean, rebuilt green (`build 13012`), the CLI on the box is the
delivery DEFAULT (the temporary 1-bit arm selector was reverted and re-gated to `-0.000000` / 100.000 % /
`1c5d32ac537d`).  `MUL_MAT` 2876/2876, `MUL_MAT_ID` 1097/1097, `FLASH_ATTN_EXT` 7681/7681, `check-shlib-symbols.sh`
29/29, `preserve.py` PASS.

**NEXT ACTION — STOP AND ASK: `D109` = `bb5aacd61` (ord 255, "ggml-cuda: Add GCN HIP sparse fattn", 3 files
+146/-14) is still OPEN.**  It is a structural question (a new FA kernel family on the delivery's dispatch), it is a
maintainer's decision, and this session stopped there deliberately.  Do not climb past ord 255 until it is answered.
After it the queue is `115deee8e`, `cbb7652cd`, `a43d06ef9`, `918fe468d`, `db1165480`, … and the last hop owes `D108`'s
refresh of `0300` (**it stays TEMPORARY**; upstream's own placement refusals added in the delta take
`llm_split_mode_is_tensor_like()`, per the `A182` precedent).

## Where the ladder was at session 10's close (superseded by the section above)

**Session 10 carried seven clean hops (`A223`-`A229`), then three ports/small hops: `A230` = `786da8594` (mma FA
`ncols2` consistency -- a DISPATCH PORT, behaviour-neutral, KLD `-0.000000`), `A231`-`A237` CLEAN, `A238` =
`dc8e7ebf5` (TP single-device assignment -- a PORT with six hand-resolved regions in the delivery's Meta backend, both
H0 arms plus the 3-GPU `-sm tensor` arms unchanged, KLD `-0.000000`), and then caught `A239`.

**`A239` = `8d19519d4` (HIP few-row MMQ with WMMA) is the campaign's most instructive hop, and it is CARRIED as a
PORT with two findings.**  It moves a guard, so the few-row path went live on RDNA for the first time.  On the arch it
was tuned for (gfx1151, `ssh halo`) it is correct and up to **2.4x** faster at n=4..8; on the delivery's PRIMARY arch
(gfx1201) it turned the 27B UD-Q4_K_XL greedy text into degenerate output **with `MUL_MAT` reading 2876/2876 green**.
`D112` was put to the maintainer, who took option 1 (safest): **the WMMA arm is RDNA3_5 only** and the RDNA4 layout
follow-up is **`TODO` #406**, whose instrument is `GGML_CUDA_MMQ_FEW_WMMA=1` (`DIAGNOSTIC.md` §34/§34.1).  The same hop also
hid a **dropped definition** (18 of 29 shared libraries carried an undefined symbol while the build, every arm and
the op matrix were green) -- `check-shlib-symbols.sh` found it and it is fixed; **run it on every hop, it is not
optional**.

**`A238`/`A239` are also the reason to read `D108` now rather than at ord 269:** it is **DECIDED (2026-11-30) --
`0300` is NOT retired**, it stays the temporary relaxation (option 1: keep and refresh), with `flint` measured
byte-identical to `-sm layer` on 2 devices as the evidence.

**`rebase-261130/carry` = `d1d25ba48`**, tree from `A238`, rebuilt green (`build 13002`), no `MERGE_HEAD`.  That is
`A238` (`dc8e7ebf5`, the TP single-device port) on top of the whole `A196`-`A237` carry (three of them ports:
`A196`, `A204`, `A221`, `A230` and `A238`).
Twenty-seven hops are carried -- three of them ports (`A196`, `A204`, `A221`):

* **`A196`** (`0e4e925e8`, the Inkling 2 chain fusions) is the T-45 port: its 608 lines of fusion arms were re-homed
  **byte-identically** into `ggml-cuda-try-fuse.cu` (block 10's dispatcher) behind the four ordering-critical
  early-outs, with `inkling2.cu`/`inkling2.cuh` and the `l2_clip` kernel landing exactly as upstream wrote them.
  Non-vacuity was proved with a temporary probe (16/4/70/22/4 launches, one per registered case) before it was
  removed -- `test-backend-ops`' `OK` alone is the shape of a vacuous result.
* **`A204`** (`2a335259c`, FA with indexed bias) is the hard port: upstream's mechanism re-expressed inside the
  delivery's FA stack (every delivery operand appended after upstream's, the mask+bias taken at the delivery's own
  site so it is applied **once**, `fattn_normalize` inside the KV-chunk partial structure, the native arm and the
  padded GQA-6 fold kept, `94a1e4b72`'s CDNA-only mfma guard on the 64-column tile restored).  A biased op is pinned
  to the **F16-staged tile pair** (`ggml_cuda_fattn_tile_type_op`, used by the dispatcher *and* the node's scratch
  sizing) -- see `TODO` #404 (now an accepted limitation, not a bug) and the `A204`/`fixups` ledger rows.  The first
  cut of that pin forced staging *without* the matching scratch predicate and wrote past an unreserved scratch.

**`A219` = `7b74cb92d` is CARRIED (`c62cbb381`), and its mechanism was not a kernel.**  The merge resolves in one place
(`build_rs`'s call gains upstream's `in_place, from_cache`; the delivery's `s_copy_extra` block stays verbatim) and
builds, but the **35B-A3B (GDN hybrid + MoE) H0 arm regressed to degenerate text** (`4299d0132d2d`) while the 4B dense
arm was unchanged.  Session 7 excluded every kernel mechanism (`D111`'s evidence block) and session 8 found the real
one with a **1-bit selector on the graph builder**:

| probe | reading |
|---|---|
| `build_rs` mode 0 (pre-hop gathered reader) / mode 2 (the `A219` default) | `627b2ebd7792` / `4299d0132d2d` — the reader **is** the delta (session 7's "restore still moves it" had left a 0-row gather) |
| in place for the **conv** state only / for the **ssm** state only | degenerate / `627b2ebd7792` — it is `build_conv_state`'s read |
| `GGML_CUDA_DISABLE_CONV_FUSION=1`, `GGML_CUDA_FUSE_GDN_CONV_VERIFY=0` | both restore the reference — the delivery's **GDN conv fold** |
| `GGML_CUDA_CONV_DEBUG=1` | `snap=0` in place, `snap=1` before the hop: the fold declined **only its snapshot leg** |

The delivery's conv fold refuses a snapshot destination that overlaps the state, and in place the destination *is* the
state row — so the `CONCAT` was folded (the state columns never materialize) while the snapshot `CPY` stayed in the
graph, writing the row the conv reads **between** the read and the conv.  The fix (two predicates in `gdn-conv.cu`, no
kernel change): the fold **takes** the destination that IS the state row (the kernel reads each channel's three taps
before it writes the write-back), and the match **declines entirely** when the fold cannot be taken, so the diagnostic
arm and any refused shape fall back to the chain (which materializes the `CONCAT` before the store — upstream's
`build_rs` rule).  Measured: H0 `627b2ebd7792` / `1c5d32ac537d` on `-sm layer` and `-sm tensor`, all four fold arms
identical, `GATED_DELTA_NET` 112/112, `_CACHE_FUSION` 17/17, prefill-logit KLD -0.000000 / top-p 100.000 %,
`check-shlib-symbols.sh` 29/29, `preserve.py` PASS.  Rule recorded: `INVARIANTS.md` `r385` (hop 3), `TRAPS.md` T-46's
postscript.

**`A221`/D106 = `a38695013` (`ggml: support quant scales for fp8 and nvfp4` #28898) is CARRIED (`e1e307c98`).**  The
maintainer's ruling — correctness first, then performance; the delivery's mechanism where it exists, else upstream's —
read against the commit in the cheap direction: upstream applies the scale as a **post-pass on the matmul output**
(`mul_mat_scale_dense/_id`), skipping it when the NVFP4 epilogue folded it, so **no delivery kernel learns new
arithmetic** and every validated (unscaled) path is untouched by construction.  12 paths / 18 regions, the full seam
table in `DECISIONS.md` D106.  Two seams the decision did not predict, both found by upstream's own new test rows:
`src[2]` changed *meaning* on a dense `MUL_MAT` (weight scale, not ids — 9 sites op-guarded), and none of the delivery's
fused arms applies the scale, so `ggml_cuda_mm_scaled()` **declines the fusion** for a scaled matmul (the plain chain +
upstream's scale pass is exact; the fused fast path is `TODO` #405).  Measured: whole set builds, `MUL_MAT` 2876/2876,
`MUL_MAT_ID` 1097/1097, `MUL_MAT_FUSION` 1614/1614, `GATED_DELTA_NET` 112/112, KLD -0.000000 / top-p 100.000 %,
`check-shlib-symbols` 29/29, `preserve.py` PASS, H0 arms identical.

**Nothing is half-merged:** `carry` = `2fc11715e` (the `A242` port, on the `A240`/`A241` batch on `A239` + its two
fixups), clean, rebuilt green (`build 13012`), both H0 arms plus the 3-GPU `-sm tensor` arms and 27B UD-Q4_K_XL
`9d322259ff60` reproduced, `MUL_MAT` 2876/2876, `MUL_MAT_ID` 1097/1097, `FLASH_ATTN_EXT` 7681/7681,
`check-shlib-symbols.sh` 29/29, `preserve.py` PASS, `gate-prefill-logits.sh` -0.000000 / 100.000 %.
**Next action: STOP AND ASK — `D109` = `bb5aacd61` (ord 255, "ggml-cuda: Add GCN HIP sparse fattn", 3 files
+146/-14) is OPEN**, a structural question about a new FA kernel family on the delivery's dispatch, so it is the
maintainer's decision and nothing may be cut past it.  After the answer the queue is `115deee8e`, `cbb7652cd`,
`a43d06ef9`, `918fe468d`, `db1165480`, …, and the last hop's other work is `D108`'s refresh (the `0300` relaxation is
NOT retired — it stays temporary and is refreshed against upstream's rule, with upstream's own
refusals taking `llm_split_mode_is_tensor_like()` per the `A182` precedent).  The `A239` validator trees for a re-check
live on `halo` under `~/rdna-rebase-a239/` (pre `d1d25ba48`, post `c8d13d576` and the landed tree were built there at
one path; re-extract + `touch` the changed files + `~/bin/build-llama-rocm` is ~1.5 min).  `A242` needs no halo arm:
the arm's only arch-specific behaviour is the width-64 path, which neither box reaches, and the delivery's own butterfly
is unchanged.

**Branch and state block for a cold session (verified at session-12 close, 2026-12-01):**  `master` = `81a22ceb7`
(pristine; the ladder has REACHED it -- 0 commits remain) · `rebase-261130/carry` = **`83e57a260`**, tree
**`0407e1800`** (the `0300` refresh on `A269`…`A196`), clean, green (`build 13067`), no `MERGE_HEAD` · last upstream
commit carried **`81a22ceb7`** (`A269`) · `release.json` = **`v18-d35dc4d9e-r385`**, base `d35dc4d9e`, tree
`2026bee3d` (**UNCHANGED** -- `patches/` and `release.json` move only at the next `B`) · the `A263`-`A269` merge commits
are `97ba5a582`…`e6411480e` and the refresh is `83e57a260` · decisions CLOSED = D100-D112.

**The superseded state at session-11 close:** `master` = `81a22ceb7`
(pristine, never commit on it -- it IS the snapshot tip this ladder is climbing to) · `rebase-261130/carry` =
**`1acb17eb1`**, tree **`a9d4c44da`**, clean, green (`build 13052`), no `MERGE_HEAD` · last upstream commit carried
**`aa631e031`** (`A262`); **the next upstream commit is `9fde456d3`**, and **seven hops remain to `81a22ceb7`** ·
`rebase-261130/a242-try` = `2fc11715e`, `rebase-261130/a243-try` = the branch the `A255` merge was made on (both
ancestors) · `rebase-261130/a239-try` = `c8d13d576` (the pre-fixup `A239` merge, kept as `D112`'s evidence) ·
`rebase-261130/a219-try` = `8ec4700e2` · `rebase-261130/a219-port` = `c62cbb381` · `rebase-261130/d104-port` =
`f233a3137` · `rebase-261130/d106-port` = `e1e307c98` · `rebase-261130/recut` = `aa463c85b` (hop 2's re-cut, stale
**by design** -- the next re-cut is the next `B`, D110) · **`release.json` = `v18-d35dc4d9e-r385`, base `d35dc4d9e`,
tip `7f4b20cc...`, tree `2026bee3d` (UNCHANGED: `patches/` and `release.json` move only at the next B)** · `build-rocm`
present and green at `1acb17eb1` (`build 13052`) · the `A242` measurement arm was a temporary 1-bit source edit, reverted;
`git status` in `~/llama.cpp` is clean and the CLI on the box is the delivery DEFAULT · the delivery repo
(`~/llama-cpp-rdna-boosts`) is on branch **`rebase-261130`** with campaign record commits that are **NOT pushed**, which
is expected (**not** detached).

**The second box (`ssh halo`, gfx1151 / RDNA3_5, Ryzen AI MAX+ 395, ROCm 10.2.0-gfx1151, `-DGGML_HIP_NO_VMM`).**
`~/rdna-rebase-a239/tree` is the EXACT landed tree of `b64d45120` (from `git archive`, built green, `16/16` libs
resolve, greedy text `aa6691ba9089`, the few-row WMMA arm live at ~103-106 us for 4..8 columns).
`~/rdna-rebase-a239/archives/` holds the three trees used for the `A239` A/B -- `pre-a239.tar.zst` (`d1d25ba48`),
`post-a239.tar.zst` (`c8d13d576`) and `landed.tar.zst` (`b64d45120`) -- so any control is one `tar -xf` + `touch` of
the changed files + `~/bin/build-llama-rocm` (~1.5 min with a warm ccache; a cold path is ~14 min).  Swap trees in
place and keep the build dir (`-DGGML_HIP_NO_VMM` comes from halo's own script).  halo shares `/llm/models`, has 16
cores and a warm ccache (~46 % hits) -- it is the ONLY box here that can run an RDNA3_5 arm, and `A239`'s 2.4x win is
invisible on gfx1201.

If `git status --short` shows unmerged paths, a `MERGE_HEAD` or an `am` in flight, stop and repair first
(`git reset --hard <tip>` is the safe one -- `TRAPS.md` T-5).

**Do not re-ask, they are settled:** D110, D102, D103, D104 (both rulings bind: the 134-shape A/B is accepted as
measured -- `TODO` #403 owns the q8_0 follow-up -- and `preserve.py` judges function + reachability), D105 (option 1,
landed), the `optional/` re-cut at every hop, and the docs convention (decisions recorded in substance, never
quoted).

## Where the ladder was at the end of the hop-1 carry session (2026-11-30, superseded by the section above)

`rebase-261130/carry` = **`bdb21c448`** = ord **`A073`** (`239242322` `ggml: compact bias on the existing
FLASH_ATTN_EXT`), tree `ebe249334` — the campaign's first structural stop, **resolved by decision D101 = option A**
(the fork's `FLASH_ATTN_EXT` slots moved to `src[8..10]`, `GGML_MAX_SRC` 10 -> 12, upstream's bias keeps
`src[6..7]`).  **Next action: Phase B, the re-cut at `P` = `239242322`** — the method and the ownership map are in
`LEDGER.md` §"B1 — the re-cut, how far the probe got"; the probe was aborted cleanly, so `rebase-261130/recut`
does not exist and nothing is half-applied.
`A001`-`A072` are carried and green (72 merges, 10 of them ports; `preserve.py` **PASS**, a per-merge line-level
check **PASS**, `llama-cli`/`llama-bench` build at A072).  **`A073` (`239242322`, FA compact bias) is the first
structural stop: D101 is OPEN and the ladder is stopped there** — the collision was probed and aborted, its shape
is in `DECISIONS.md` D101 ("the STOP, characterised") and the ledger's `A073` row.  No `recut` branch exists yet
and nothing is half-resolved.  Do not climb past A073 until the maintainer answers D101.

---

## The 30-second state check

```bash
cd ~/llama.cpp
git log --oneline -1 master                       # the pinned snapshot (81a22ceb7 at campaign start)
git log --oneline -1 rebase-261130/carry          # the climb's tip: 83e57a260 (the 0300 refresh on A269 ... A196)
git rev-parse rebase-261130/carry^{tree}          # 0407e1800 (NOT release.json.tree: an A-only section moves no patch)
git rev-list --count --no-merges master ^rebase-261130/carry   # 0 -- the ladder is AT the snapshot tip
git log --oneline -1 rebase-261130/a219-try        # the pre-fix A219 attempt: 8ec4700e2
jq -r '.release,.base,.tip,.tree' ~/llama-cpp-rdna-boosts/release.json   # v18-d35dc4d9e-r385 / d35dc4d9e / 7f4b20cca / 2026bee3d
cd ~/llama-cpp-rdna-boosts
git log --oneline -1                             # the delivery repo's record commit (261201.002)
./wip/upstream-rebase-261130/scope.sh             # ~5 min; re-measures the surface, rewrites the TSVs
```

If `master` moved since the ledger's last entry: `git merge --ff-only origin/master`, re-run `scope.sh`,
append the new tail to `SCOPE.md` §4, and keep climbing — the ladder is **ordinal**-based, so new commits are
simply more `A` steps at the end.

If `carry`'s tree does **not** match the ledger's recorded tree, the last session left a half-resolved state:

```bash
git status --short          # any unmerged path or a MERGE_HEAD means: finish it or reset it, never leave it
git rev-parse -q --verify MERGE_HEAD && echo "a merge is in progress"
```

---

## The commands, in one block

```bash
# --- Phase A: carry one upstream commit -------------------------------------
cd ~/llama.cpp && git checkout rebase-261130/carry
next=$(git rev-list --reverse --no-merges master ^rebase-261130/carry | head -1)
git log --oneline -1 "$next"                      # confirm it is the next ordinal in CONFLICT-MAP.tsv
git merge --no-ff --no-edit "$next"
#   clean        -> ledger row CLEAN, next commit
#   mechanical   -> resolve by UNION / delivery+capability (PROCEDURE §0), commit, ledger row PORT
#   structural   -> resolve by hand (that resolution is the oracle), commit, ledger row STOP, go to B

# --- Phase B: re-cut at the stop commit P -----------------------------------
T=$(git rev-parse rebase-261130/carry^{tree}); P=$(git rev-parse rebase-261130/carry)
git checkout -B rebase-261130/recut "$P"
for f in ~/llama-cpp-rdna-boosts/patches/*.patch; do
  GIT_EDITOR=true git am -3 "$f" || break         # resolve, git add, GIT_EDITOR=true git am --continue
done
test "$(git rev-parse HEAD^{tree})" = "$T" && echo "TREE ORACLE OK" || echo "TREE ORACLE MISMATCH"
python3 ~/llama-cpp-rdna-boosts/scripts/check-block-closure.py    # must print 0

# --- Phase C: artifacts, guard, validate, commit ---------------------------
cd ~/llama-cpp-rdna-boosts
./wip/upstream-rebase-261130/preserve.py --before <up_before> <carry_before> --after <P> rebase-261130/recut
scripts/make-patches.sh && scripts/make-release.sh && scripts/validate-set.sh
git add -A && git commit -m "rebase hop <n>: re-cut at <P> ..."
cd ~/llama.cpp && git checkout rebase-261130/carry && git reset --hard rebase-261130/recut
```

(Phase C's `git reset --hard` is safe and expected: the recut tree **is** `T`, only the ancestry moves.)

---

## Things that will make you think something is broken when it is not

| symptom | truth |
|---|---|
| `master`'s tip is dated 2026-11-30 but the delivery's `rdna-boosts` branch looks months old | the fork's commits are stamped from their author dates by design (`AGENTS.md` → Pushing policy trap (d)) |
| a pristine (no-delivery) build hangs on its first GPU compute | the VMM/address-reserve path the delivery reverts; build it with `-DGGML_HIP_NO_VMM=ON` (T-13) |
| a multi-device arm aborts at load with `ROCm error: invalid kernel file` | an unpinned `HIP_VISIBLE_DEVICES` picked up the iGPU (T-21) |
| the width probe reads FAIL | a known, un-owned, hoisted defect — not necessarily your hop (T-39a) |
| an IQ3_S / UD-quant prefill aborts | the known MMB dense-prefill defect `TODO` #397, not a re-base regression (T-38) |
| `preserve.py` reports a lost env var / file / `#define` | **that is a replacement.**  Revert the resolution; do not `--accept` it without a decision (D100) |
| `git am -3` stops on `0000` | expected: the strict apply cannot match on a moved base.  `-3` is the path |
| a block "applies but the tree disagrees" | the hunk landed in the wrong layer; fix with `git rebase -i` on the 19-commit chain, never by editing a patch file |

---

## Where the campaign's own history lives

* `LEDGER.md` — every step, with the preserved/gates verdicts.
* `DECISIONS.md` — the register; `OPEN` = a stop.
* `SCOPE.md` §4 — the snapshot's tail, appended whenever `master` moves.
* `WORKLOG.md` (delivery repo) — the dated record; this campaign's entries are `261130.003` onward.
* `wip/upstream-rebase-261129/` — the abandoned campaign.  **Read it for its traps only**
  (distilled into `TRAPS.md`); do not follow its method, and do not treat its rung numbers as a comparison
  (its base is 22 commits behind this campaign's snapshot, `TRAPS.md` T-42).
