# TASKS — patch-set restructure

**Resume point: [`COLD-START.md`](COLD-START.md)** — where the campaign stands, in one page.

Ordered. **A task is not started until the one before it is accepted.** Every task states its acceptance
test; "it looks right" is not an acceptance test anywhere in this campaign.

Recall the two standing constraints, repeated here because a restructure is exactly where they get violated:

* **Delivery code is presumed load-bearing.** A patch exists because it is *up to 3× faster* than upstream's
  version; the burden of proof is on removal, never on the code (`HANDOVER-R08.md` → STANDING DIRECTIVE,
  reproduced in `HANDOVER-R09.md`, and `AGENTS.md` rule 13).
* **This campaign changes no behaviour.** Only placement. The acceptance for every task is measured against
  the pristine r382 reference (T1), and the campaign-wide criterion is bit-identity (`ACCEPTANCE.md`).

---

## T1 — Establish and freeze the pristine r382 reference  ·  **MANDATORY FIRST, BLOCKS EVERYTHING**

> **Status 2026-11-29: EXECUTED, awaiting the maintainer's acceptance.**  The reference tree is
> `~/llama-r382-ref` (tip `a3ca9de0a`, tree `c1d8dbbb…`, both == `release.json`), the binaries are
> `~/llama-r382-ref/build-rocm/bin-r382-ref`, the measured values are in `ACCEPTANCE.md` §1/§1a and the
> provenance, determinism runs and three findings (F1 `MUL_MAT_ID` 1077/1077 ≠ the pre-filled 1097/1097;
> F2 the width probe's "MMB on == off" claim; F3 the KLD base overwrite) are in `T1-REFERENCE.md`.
> `patches/`, `release.json`, `optional/` and `beta/` are **frozen** until T2 is accepted.

Nothing in this campaign may proceed until the reference exists, is built, and its numbers are recorded. This
is the oracle for every later task; if the oracle is wrong, the whole campaign is worthless.

**Inputs:** `release.json` in this repo (the single source of truth), `scripts/apply-all.sh`,
`scripts/validate-set.sh`, `scripts/make-patches.sh`.

Known-good values from `release.json` today — verify them, do not assume them:

| field | value |
|---|---|
| `base` | `919794500` |
| `tip` | `a3ca9de0a` |
| `tree` | `c1d8dbbb438697b961dd768d3b80a448f12c8fa5` |
| `n_blocks` | 18 (official `0000`-`0017`) |
| `n_temporary` | 1 (`0300`) |
| `n_default` | 19 |
| `n_optional` | 2 (`0100`, `0101`) |
| `optional_tree` | `48c99ffec33c350f97a37c6ffe959ca080b427a1` |

**Procedure**

1. **A clean checkout at the exact base, in a path that is not `~/llama.cpp`** (that tree is the parked
   ladder and must not be disturbed). Suggested: `~/llama-r382-ref`.
   ```bash
   git clone <llama.cpp mirror or the local upstream clone> ~/llama-r382-ref
   cd ~/llama-r382-ref && git checkout 919794500
   git rev-parse HEAD^{tree}          # must equal release.json.base_tree
   ```
2. **Apply the set with the sanctioned tool only** — never `git apply` the concatenated series
   (`AGENTS.md`, "What NOT to do"):
   ```bash
   bash ~/llama-cpp-rdna-boosts/scripts/apply-all.sh .
   ```
   `apply-all.sh` prints `Applied tip: <sha>`. Record it. It **must** equal `release.json.tip`
   (`a3ca9de0a`); the tree **must** equal `release.json.tree`. If either differs, stop — the committed
   patches are not the release, and that is a finding for the maintainer before any restructuring.
3. **Validate the artifact set**: `bash ~/llama-cpp-rdna-boosts/scripts/validate-set.sh` must be green
   (sha256 per artifact, fresh-tarball strict apply, file-set reconciliation, credit check,
   windows paths/portability, generated docs).
4. **Build** with the canonical script (`~/bin/build-llama-rocm` → `build-rocm`, ROCm 10.2.0, gfx1201,
   VMM on). Confirm the FA instance set in the CMake **cache** names
   `…;q8_0-q8_0;bf16-bf16;f16-f16;iq4_nl-iq4_nl;f8_e4m3-f8_e4m3` (a cache value does not follow
   `ggml/CMakeLists.txt`).
5. **Snapshot the binaries**: `build-rocm/bin-r382-ref`. This directory is the reference for every
   behavioural comparison in the campaign — keep it for the campaign's whole life.
6. **Record the reference numbers** in `ACCEPTANCE.md` (filling its table), at minimum:
   * 4B `Qwen3.5-4B-Q8_0`, 1 GPU, `-sm layer`, `-p "The capital of France is" -n 20 --seed 42 --temp 0
     --no-display-prompt --single-turn` → expected `100 chars sha=1c5d32ac537d`;
   * 35B-A3B `Qwen3.6-35B-A3B-Q8_0`, **2 GPUs** `-sm tensor`, 5246-token prose prompt, same flags →
     expected `82 chars sha=923e256a18a4` (pin `HIP_VISIBLE_DEVICES=0,1`);
   * prefill-logit KLD **recorded from this build** into
     `~/.cache/rdna-boosts/gates/…` with `scripts/gate-prefill-logits.sh --record`;
   * the width probe (`test-logits-width-probe`, 27B UD-Q4_K_M, `P=4096`, `ubatch=512`,
     `GGML_CUDA_MMB=0`) — r382 is the build that **PASSES** `width_purity`; record the full output;
   * `test-backend-ops -o MUL_MAT_ID` (expect `1097/1097`);
   * `--version` (commit id) of every binary in the snapshot.
7. **Freeze**: from this moment, no edit to `patches/`, `release.json`, `optional/` or `beta/` until T2 is
   accepted. Announce the freeze in `WORKLOG.md`.

**Acceptance for T1**

* tree == `release.json.tree` and tip == `release.json.tip`, both verified on this machine;
* `validate-set.sh` green;
* `bin-r382-ref` exists and is complete;
* every number in `ACCEPTANCE.md`'s table is filled from *this* build, not copied from a record;
* the four reference texts and the KLD base are reproducible in a second run (re-run the text arms once to
  prove determinism; `ROCBLAS_USE_HIPBLASLT=0` on any fresh-process comparison, `INVARIANTS.md` §44).

**Trap:** `~/llama.cpp` is the parked ladder and `~/llama-scratch` is unrelated WIP. Neither is the reference.
A reference taken from either is a false oracle.

---

## T2 — Layer map and approval  ·  needs T1

> **Status 2026-11-29: ACCEPTED — the maintainer approved §7's block numbering.**
> Deliverable: [`LAYER-MAP.md`](LAYER-MAP.md) (rule, decisions D-A/D-B/D-C, per-layer owned content and seam
> surface, the 5 real inversions + 9 hosted moves + 7 deferrable late-bound lookups (§5, with the
> upstream-forced vs delivery-authored split), the 32 block violations mapped to the layer that must own each
> symbol first, and the proposed numbering), with the generated assignment in
> [`LAYER-MAP-TABLES.md`](LAYER-MAP-TABLES.md).  Instruments: `INVENTORY-tools/{measure.py, LAYER-RULES.tsv,
> layer_closure.py, closure_classify.py, render_map.py}`.  Measured: **574 files / 1 590 symbols, 0
> unassigned**; **80** upward layer references = 58 legal seams + 5 inversions + 9 hosted + 7 late-bound
> + 1 helper.  The 5 inversions are one mechanism in one header (LAYER-MAP §5.1) and are paid in T4's
> expert-cache step; no separate campaign is needed.

Produce the complete **layer → content** map (`FOUNDATIONS.md` §3): every file and every delivery function
in the r382 tree assigned to exactly one layer `F0..F7`, with the layer's *public seam surface* named (the
headers it exposes to later layers).

Acceptance: a reviewer can point at any delivery symbol and say which layer owns it; no symbol is
unassigned; no layer's seam surface names a later layer's symbol by hand-inspection of the map.

Then **ask the maintainer to approve the layer → block numbering** (`AGENTS.md` rule 14: block structure is
the maintainer's decision). No re-cut happens before that approval.

## T3 — Ship the seam scaffolding (no content moves yet)  ·  needs T2

> **Status 2026-11-29: ACCEPTED (maintainer, 2026-11-29).**  The scaffolding is one header (`struct
> ggml_cuda_moe_cache_ops` + its install point in `ggml-cuda-moe-cache-hooks.cuh`, declarations only — the two
> real inversions' contract), the anchor list is now a **generated, checked** artifact
> (`INVENTORY-tools/SEAMS-ANCHORS.tsv`, 58 anchors, `seam-anchors.py --check` = 58/58 in place), and the single
> fusion entry point is asserted single by `grep -c`.  Development tree: `~/llama-restructure` (branch
> `restructure`, commit `7b1062a7d`).  **Bit-identity verified against `bin-r382-ref`**: arms 1/2/3, prefill KLD
> `0.000000 / 100.000 %`, width probe `PASS` with all 18 arm lines byte-identical; the layer closure read is
> unchanged at 80.

Create the delivery-owned seam headers and the extension points, still empty, so the moves in T4 are
mechanical:

* one delivery header per layer that later layers call into (mirroring `mmvq-rdna.cuh`'s contract:
  *"returns 0 when the configuration is not ours"*);
* the single dispatcher **extension** point in `fusion.cu` (see `SEAMS.md` §3 — upstream's `ggml_cuda_try_fuse`
  keeps its body; the delivery gains exactly one call line);
* the stable anchor list (`SEAMS.md` §4): for each upstream function the delivery touches, the anchor line,
  the seam call's form, and the grep that proves it is still in place.

Acceptance: the tree builds and is **bit-identical** to `bin-r382-ref` (nothing has moved), and
`check-block-closure.py` reports zero violations for the scaffolding.

## T4 — Move kernel families into their own TUs, one family at a time  ·  needs T3

> **Status 2026-11-29: ACCEPTED (maintainer).  All of it is executed: the expert-cache step, the GDN step, the
> nine hosted pairs, the gate re-baseline and the measurement that the family moves proper are no-ops.**  Dev tree `~/llama-restructure` commit `33989ec9c`.  All 12 inversion
> call sites are paid through the T3 seam table, filled per entry as decided: the engine installs its six from a
> file-scope initialiser in `moe-expert-cache.cu`, the FA family installs `fattn_kv_pair_native_host` from
> `fattn.cu` (guarded on `GGML_CUDA_NO_FA`, where no staging arena exists), `ggml_backend_cuda_fattn_stage_bound`
> answers **0** without that row, and `ggml-cuda-slab.cu` no longer includes `moe-expert-cache.h`.  Measured
> against `bin-r382-ref`: build green; the three text arms `1c5d32ac537d` / `1c5d32ac537d` / `923e256a18a4`;
> prefill-logit `0.000000 / 100.000 %`; `gate-host-pool.sh` 13 arms 59/59 with `takeover=0`; `gate-moe-promise.sh`
> `broken=0 repaired=0 stale=1152` (fault arm repairs 240/240, text `c0e7e91d84c4`); **layer closure 80 → 75,
> INVERT 5 → 0** (= 58 seams + 9 hosted + 7 late-bound + 1 helper); seam anchors 58/58.  The FA row's own proof
> is a direct dlopen probe (all seven rows installed, the FA row answering the launcher's real predicate), because
> its only consumer is the `--fit` staging bound and no text arm can see it.  Record: `WORKLOG.md` 261129.021;
> `LAYER-MAP.md` §5.1 marked paid.
>
> **Hosted-pair debt CLOSED (2026-11-29, dev tree `d04cd31ba`; WORKLOG 261129.023): all 9 of 9 paid.**  The GDN
> family TU `ggml-cuda-gdn-arms.{cu,cuh}` carries all five GDN entry points; the MWR fold's two knobs are taken at
> arm time and carried in the context (`ctx.mwr_fold_contract` / `_log`), so `mmvq.cu` no longer names the reduction
> family; the TQ trit decoder moved from `common.cuh` to `dequantize.cuh` (F2); and the shared sigmoid-mul-add
> predicate moved to a new F2 header `fusion-predicates.cuh`.  Gates: `gate-gdn-epi.sh`, `gate-tq.sh` (18/18),
> `gate-host-pool.sh` (59/59), `gate-prefill-logits.sh`, `gate-mwr-exact.sh` (green except its **aged pre-r324
> anchor** — RED on the pristine reference too, opened as `TODO` #399), plus the text arms.
>
> **The layer-closure number is patch-derived and cannot see a definition move** (WORKLOG 261129.022's finding): it
> reads 71 and the residual rows are artifacts, verified by grep.  Do not chase them; T6/T7 own the index.
>
> **The family moves proper are measured to be (almost) no-ops, and the measurement is the deliverable**
> (261129.025).  `grep`-and-index over the tree: every F3 family already has its own TU (`fattn-*`, `gated_delta_net*`/
> `gdn-conv*`, `mmb*`/`topk-moe*`/`moe-weighted-reduction*`, `tq.cu`, `dsv4-hc*`, `ple-conv*`, `norm*`, `unary*`), and
> `LAYER-MAP` §4 already says the 279 `template-instances/*.cu` "need no moves, only the right block".  The one
> family code still living in an F2 TU is the GDN **SSM prescan kernels + their launchers** in `mmvq.cu`
> (`ssm_op_softplus/sigmoid`, `ssm_gate_beta_fused_q8_0`, `ssm_conv_l2_gatebeta_fused`, `ggml_cuda_op_ssm_*`), and
> that placement is *dependency-bound on purpose*: the launchers must compute the same `nwarps`/`rows_per_block` as
> the dense mmvq weight launch they replace (`mmvq-rdna-params.cuh`'s own comment says so), and
> `calc_nwarps`/`calc_rows_per_block` are upstream-derived functions in `mmvq.cu` — exposing them widens the re-base
> surface for no measured benefit (rule 13).  **So T4's remaining work is not a move**; it is the block assignment of
> the files that already sit in the right layer (T7), with the op-level A/B (noise floor recorded: 7/301 shapes
> beyond ±3 % on an identical binary) wherever a placement does change codegen.  The 7 late-bound lookups (§5.3)
> stay deferred.

> **Original scope note (2026-11-29, session 1).**
> Measuring its call sites before editing corrected the layer map's own count, and the correction is a
> finding: the F1→F3 surface is **73 call sites in 3 files**, not 5 in 2 files.
>
> | file (F1) | F3 functions | sites | class |
> |---|---:|---:|---|
> | `ggml-cuda.cu` | 50 | 61 | **legal seams** — one line per op, each arriving with its family's block |
> | `ggml-cuda-moe-cache-hooks.cu` | 4 | 6 | **inversions** (`source_pageable` ×3, `upload_pageable`, `serves_in_place`, `fattn_kv_pair_native_host`) |
> | `ggml-cuda-slab.cu` | 3 | 6 | **inversions** (`evict_slab_range` ×4, `residency`, `resident_bytes`) |
>
> So the debt to pay is **12 call sites over 7 functions in 2 files** (the map said 5, because
> `moe_cache_residency` / `moe_cache_resident_bytes` were never in the symbol index — `measure.py`'s FUNC
> regex misses a declaration whose return type sits on the previous line; hardening that is owed to T6).
>
> **DECIDED 2026-11-29 (maintainer, option 1 + rule R3):** the table's *shape* is a foundation (F1), and each
> entry is **filled by the layer that owns it** — the engine fills six, the FA family fills
> `fattn_kv_pair_native_host` at its own init.  That means **per-entry setters** (a partial install is a
> legitimate state, not a half-working struct swap), and each consumer defines its "producer not present"
> answer explicitly: `ggml_backend_cuda_fattn_stage_bound` answers **0** when the pointer is absent, because a
> build without the FA family has no staging arena to reserve — the same answer as the native-pair branch, so
> the shipped build is bit-identical and the FA-less build is merely inert.
>
> **The hazard this replaced:** installing the whole struct at once with `fattn_kv_pair_native_host = nullptr`.  That pointer answers `ggml_backend_cuda_fattn_stage_bound`, and a null
> entry there would make it report a non-zero bound again — issue #367's flat reserve, **eight layers of
> offload on a 12 GiB card**.  A table is therefore complete-or-absent: either the FA family (F3) also installs
> that one pointer when it initialises, or the hooks TU keeps that single call direct until the FA step lands.
> *(A first attempt took the naive route and was reverted rather than built; the development tree is back at the
> T3 commit `7b1062a7d`.)*
>
> **Step plan (1 session + gates):** extend the T3 table to 7 entries (done in the reverted attempt, 10 minutes
> of work), have the engine install it (file-scope initialiser so it precedes any model load), add the FA
> pointer from the FA family's init, rewrite the 10 call sites with a "not ours" branch, then
> `gate-host-pool.sh`, `gate-moe-promise.sh`, `gate-prefill-logits.sh` and the text arms — all of which must be
> identical to `bin-r382-ref`.

For each family in `FOUNDATIONS.md` `F3`: `git mv`/split the code into its own TU + header, leave the seam
calls behind. **Verbatim moves.** Per family: build, text arms, and — where the family's code is hot — an
op-level A/B (`test-backend-ops perf`) proving the new TU is not slower than the old placement. The
r383 campaign's R05 lesson is exactly this class: a *placement* change cost up to 8× once.

Acceptance per family: bit-identity (or a measured, maintainer-approved explanation), plus `NM`-level
symbol-set equality for the family's TU (`ACCEPTANCE.md` §3).

**Added at T2's acceptance (2026-11-29): T4 also pays the dependency debt this campaign measured.**
* in the **expert-cache step**: the 5 real inversions (`LAYER-MAP.md` §5.1 — one hook table in the F1 header,
  one registration function, five call-site rewrites), acceptance = `gate-host-pool.sh`,
  `gate-moe-promise.sh`, `gate-prefill-logits.sh` and the text arms, all identical to `bin-r382-ref`;
* in the **GDN/MoE/TQ steps**: the 9 hosted moves (§5.2), of which the GDN arms in `mmvq.cu` are the one
  place an **op-level A/B** is mandatory (`RUNGS.md` §R05.8);
* the 7 late-bound plugin lookups (§5.3) are **explicitly deferred** — no dependency, no gate, and the tidy
  (a generic buft/capability query) is not part of this campaign.

## T5 — Move the runtime features and the model/loader seams  ·  ✅ **DONE 2026-11-29** (declared by the maintainer)

> **Status 2026-11-29 (session 3): IN PROGRESS — 11 slices, 2 442 delivery lines moved into FOUR seam TUs.**
> 0014 streamed KV is COMPLETE (`llama-kv-cache.cpp` 5094 → 3197); `llama-model-loader.cpp` 3783 → 2488;
> `llama-context.cpp` 7986 → 7603; new TUs `llama-kv-region` / `llama-expert-tier` / `llama-state-pipe` /
> `llama-context-seams`.  `T5-INVENTORY.md` §5 is the per-slice log (what moved, its interface cost, its gate);
> `COLD-START.md` §3 has the re-measured remainder and the three doors measurement has CLOSED.
> The decision that opened the task: **path (a), move the large F5/F6 bodies feature-by-feature** (the maintainer:
> "it keeps the features self-contained and will make future rebasing far more mechanical ... more work now, but less
> work in future"), T5 then T6 then T7.  First move: **0014 streamed KV**.  The measurement below is what the
> sequencing was chosen from.  [`T5-INVENTORY.md`](T5-INVENTORY.md) is the
> scope: **9 356 added lines in 7 upstream F5/F6 files**, by block/feature, and two results that change the
> task's shape.  (1) **T5 pays no layer debt** — the closure read has no F5/F6 upward reference except the 7
> late-bound lookups (§5.3, deferred), so this is a *re-base-surface* task, which is the maintainer's call and
> not a gate outcome.  (2) **`common/arg.cpp` is already in the sanctioned seam form** (11 registrations, 8 small
> handler lambdas, 124 help-text lines) and its contention is inherent — upstream's `arg.cpp` is the only
> registration point, so there is nothing to move there.  The bodies that remain are the least-gated code in the
> delivery (`llama-context.cpp` 3249, `model-loader.cpp` 2659, `kv-cache.cpp` 2035), where a move is a
> re-expression under rule 13 and owes its feature's gate plus a measured A/B.  The inventory's recommendation:
> move only the self-contained, gated features (0014 streamed KV, then 0015 GTT store) and record why the
> interleaved bodies stay.

Same discipline for `F5`/`F6` (streamed KV, GTT store, server, speculator, CLI/args, model/graph/context).
These are the areas with the worst contention (`common/arg.cpp` 11 blocks, `src/llama-context.cpp` 11,
`src/llama-model.cpp` 10); the seam form for them is *one option registration line + one handler call*, and
the handler lives in a delivery TU.

Acceptance: bit-identity; `scripts/gen-docs` regenerated and the generated docs byte-identical to the
reference's (`tools/{cli,completion,server}/README.md`); `check-offline-tests.sh` green.

## T6 — Finish and wire the closure checker  ·  ✅ **DONE 2026-11-29** (ratchet; T7 drives it to 0)

> **Status 2026-11-29: `scripts/check-block-closure.py` + `validate-set.sh` check 11, and the instrument was
> CORRECTED on 2026-11-29 (T7 decision 0b) -- the baseline is 32, not 49; see the checker's docstring for the 26
> false rows and the 9 hidden ones.**  The checker moved out of
> `wip/` into `scripts/` (it is a delivery check now) and runs on every `validate-set.sh`; it is **ADVISORY by
> default** because the r382 set reads **32 violations** (49 until the 2026-11-29 correction, decision 0b) and
> zeroing them is T7's acceptance test -- flipping the default to strict belongs in T7's commit, not in one that
> would redden every push in between.
> **RATCHET (2026-11-29, the maintainer's decision):** the default fails only when the count **grows**
> (`RATCHET_VIOLATIONS = 32`), so a NEW inversion fails immediately while the pre-existing 32 do not redden every
> push; `--strict` = zero is T7's acceptance form (`BLOCK_CLOSURE_STRICT=1`).  WORKLOG 261129.029/261129.030.

`check-block-closure.py` must fail when **any** block references, from a later block:

* a header the later block creates;
* a function/variable the later block defines;
* a **struct field** or `#define` the later block adds to a shared header (this is what actually bit us:
  `pipe_n_ent`, `moe_cache_in_place`, `GGML_SCHED_STAGE_SLOTS`, `SPLIT_AXIS_PER_DEVICE`);
* an **env var** or **CLI option** the later block introduces.

Seed it with the violations this campaign measured (`INVENTORY.md` §3); it must report exactly those on the
current `patches/` and zero on the restructured set. Wire it into `scripts/validate-set.sh` (and therefore
CI) so the property cannot regress.

Acceptance: red on the r382 set with the known list; green on the restructured set; a synthetic
one-line violation of each of the four classes is caught.

## T7 — Re-cut the patch set from the layers  ·  needs T4, T5, T6, and the maintainer's numbering

> **Status 2026-11-29: step 1 (the block split) is DONE; the chain's numbering is DECIDED -- LAYER BLOCKS.**  The
> maintainer, 2026-11-29: *"I 100% confirm layer based blocks as it is the only way we're going to be able to easily do
> rebases against upstream in future. We will be dropping the current block categorizations as a matter of necessity.
> We can still broadly label them according to the features that they have at their highest level even if the
> infrastructure to support those features may be defined in the foundational patch blocks."*  So the chain is cut on
> `LAYER-MAP.md` §7 (`18` official + `0300`, **19 patch files**), each patch spanning many TUs exactly as a layer does,
> and a TU may receive hunks from several blocks.  Today's web-block ids are the attribution oracle inside `patches/`
> only.  The closure ratchet is re-baselined to the honest count (decision 0b) -- the instrument had been hiding every
> symbol whose definition a later block *moved*.
>
> T5 moved delivery code into four TUs that follow the *feature*; the blocks follow a *different* line, so each TU
> had to be split along block lines before anything could be cut (a block's patch may not carry another block's code,
> or the closure checker fails).  Attribution measured from `patches/` (which block's added lines first define each
> symbol).  **Executed 2026-11-29, dev tree `f4fb459d4 (tag `t7-restructured`)`** -- see the row set in `T5-INVENTORY.md` §5 (T7 rows) and
> `WORKLOG.md` 261129.035 for the gates:
>
> | file | block | was |
> |---|---|---|
> | `src/llama-kv-region.cpp` (1 408) | 0014 | 2 062 |
> | `src/llama-kv-mask.cpp` (295, NEW) | 0005 | — |
> | `src/llama-kv-park.cpp` (394, NEW) | 0012 | — |
> | `src/llama-expert-tier.cpp` (534) | 0009 | 1 333 |
> | `src/llama-expert-gtt.cpp` (701, NEW) | 0015 | — |
> | `src/llama-loader-mlock.cpp` (149, NEW) | 0000 | — |
> | `src/llama-context-seams.cpp` (105) | 0009 (+0012's `verify_batch_width`) | 157 |
> | `src/llama-context-mask.cpp` (70, NEW) | 0005 | — |
> | `src/llama-state-pipe.cpp` (307) | 0012 | clean already |
>
> Two attribution corrections came out of it, both from `patches/` rather than from the table below:
> **`set_host_experts_umem` is introduced by 0014, not 0015**, and **`verify_batch_width` by 0012, not 0005**.  Both
> are *later*-block code, so each stays inside the file its own block does not create (a later block amending an
> earlier block's file is legal, and is the pattern the r382 set already uses); *earlier*-block code in a later
> block's file is what forced the four extractions.  The original table is kept below as the measurement it was.
>
> **The numbering question is ANSWERED (layer blocks).**  What it costs, in one paragraph: a file is one block's, but
> a **function body carries several blocks' lines** (four measured later-block amendments of an earlier block's
> function), so each block's commit is a set of `+` lines and the chain is built by line-level attribution; only three
> layers span several blocks and need an explicit sub-table (**F1** -> 0001/0002, **F3** -> 0004..0010 by kernel family,
> **F6** -> 0014/0015/0016/0017), which `INVENTORY-tools/LAYER-RULES.tsv` + `measure.py`'s `PATH_LAYER` already almost
> express.  Rung "all owners" must reproduce `~/llama-restructure`'s tree byte for byte; rung "none" must reproduce
> `919794500`.
>
> Attribution measured from `patches/` (which block's added lines first define each symbol):
>
> | TU | belongs to | split needed |
> |---|---|---|
> | `src/llama-state-pipe.cpp` (307) | **0012** | none — clean |
> | `src/llama-kv-region.cpp` (2 062) | 0014 (provider, pool, window, `find_slot_ring`, `get_n_kv_used`) + **0005** (`kq_mask_derivable*`, `set_input_kq_derived`) + **0012** (parking: `park_*`, `seq_park`, `seq_unpark`, `can_park`) | **3-way split** |
> | `src/llama-expert-tier.cpp` (1 333) | 0009 (host master/pool: `host_expert_buft`, `host_expert_selected`, `plan_host_expert_placement`, `report_*`) + **0015** (`plan_gtt_expert_store`, `set_host_experts_umem`) + 0000's `mlock_ranges` | **2-3-way split** |
> | `src/llama-context-seams.cpp` (136) | 0009 (`sched_alt_*`) + **0005** (`kq_mask_kvs`, `kq_mask_packed_reachable`, `verify_batch_width`) | **2-way split** |
>
> The ten functions T5 *invented* (`kv_region_buft_pick`, `kv_pool_mirror_setup`, `kv_pool_layer_tables`,
> `kv_pool_init_tables`, `kv_memory_breakdown`, `find_slot_ring`, `seq_rm_scan`, `park_refresh_if_any`,
> `park_give_up_copy`, `park_give_up_batch`) appear in no patch: they are extracted **statements**, so each inherits
> the block whose code it implements (0014 for the pool/window/ring, 0012 for the parking ones).
>
> **The split surfaces ONE block inversion, and the measurement RANKS the options (corrected 2026-11-29: it is one,
> not two).**  Parking is a **0012** feature *end to end* -- its mechanism (`park_*`, `seq_park`, `can_park` in
> `llama-kv-cache.cpp`) **and** its callers (`common/common.cpp`'s `common_memory::seq_park`/`can_park` and the
> server's `LLAMA_SERVER_PARK_IDLE_SLOTS`) are all added by patch 0012.  The other direction is **legal**: 0014's
> `get_n_kv_used`/`seq_rm_scan`/`find_slot_ring` reading `park_bound` is a later block reading an earlier one.  So
> exactly one illegal edge exists: **`park_move` (0012) calls `kv_pool_invalidate` (0014)**.
>
> * **(a) parking into 0014 -- REJECTED by measurement:** the callers include `common/` and the server (F6), so the
>   mechanism cannot move without either the reverse inversion or a block that mixes a KV-placement layer with
>   server code.
> * **(b) move the `park_bound` readers down into 0012 -- pointless:** those references are already legal, and moving
>   `get_n_kv_used`/`find_slot_ring` down would put window/ring code in a lower rung where nothing calls it (dead
>   code in that rung -- the anti-pattern the closure rule exists for).
> * **(c) ONE allowlist row** in `patches/BLOCK-CLOSURE-ALLOW.tsv`: `0012 | kv_pool_invalidate | parking rewrites
>   cells in place, so the pool's residency claims must be dropped (0014); the row records a layering constraint that
>   no re-ordering removes without making the pool writer-driven (a 0014 design change with its own gate)`.
>   `--strict` still reads **0 unexplained**, so the ratchet still reaches zero.
> * **(d) the layering-clean fix, and the only one that would remove even that row:** make the pool **writer-driven**
>   -- 0014's resolver notices a rewritten cell (a cell/epoch stamp) instead of being told.  Real design work on 0014
>   with a correctness risk and only `gate-kv-residency` to see it; a follow-up, not a re-cut step.
>
> **Recommendation: (c) now, (d) as a `TODO` if the pool's invalidation ever needs revisiting.**  (c) is the least
> debt because it keeps every block's *contents* honest and costs one documented row -- the register's purpose --
> instead of moving a default-on server feature across layers.
>
> **The split is DONE (2026-11-29).**  The measurement it produced, beyond the splits themselves: the seam TUs also
> carried **three later-block amendments** (0014's `kv_region || kv_pool_page` decline inside 0012's `seq_park`, 0015's
> `plan_gtt_expert_store` call inside 0009's `plan_host_expert_placement`, and 0009's `host_experts_available_bytes`
> plus 0015's `LLAMA_LAZY_MLOCK_RESERVE_MIB` reserve block inside 0000's `mlock_ranges`).  None is an inversion -- a
> later block amending an earlier block's function is legal -- but they are the proof that a *function body* can
> carry several blocks' lines, i.e. **the chain cannot be cut by file ownership alone**: each block's commit is a set
> of `+` lines, and line-level attribution is the chain's real work.  That is the same finding as T5's "fragments are
> the seam", seen from the cutting side.
>
> Remaining steps: **the numbering decision (above)** → the block chain at `release.json.base` → `make-patches.sh` →
> `make-release.sh` → `validate-set.sh` + `check-rung-file-sets.py` per rung → **`BLOCK_CLOSURE_STRICT=1` zero**.

> **T7 STEP 3 TAIL — the cut's closure is 234 → 20, by attribution only (2026-11-29).**  `chain.py --fixpoint`
> (default 8, converges in 1) applies the two rules the campaign already states: **R2(c)** — a line that mentions a
> later block's symbol arrives with that block (the latest one when it touches several, which is the only legal
> ordering for such a line) — and **LAYER-MAP §6** — a `#define`/field/member declaration moves DOWN to the earliest
> block that reads it.  Round 1: 5792 use lines + 103 declarations moved; round 2: nothing.  **The cut's closure reads
> 20** (FIELD 17, HEADER 1, SYMBOL 2) and **the chain's tip tree is still `585cce84…`** — ownership moved, not one
> byte of content.  The residue is four named clusters, all of the same two shapes (name reuse in a PARAMETER
> position — the collision class the checker already fixed for locals — and a declaration that must move to its
> earliest user); see `chain-report.txt` "STAGE 3 TAIL".  **Nothing there is a re-cut or a block-structure decision.**
> **T7 STEP 3 (the chain) IS CUT — 2026-11-29.**  `INVENTORY-tools/chain_build.py` materialises the rung trees from the
> attribution and proves both ends; `~/llama-recut` holds them as **19 commits, one per layer block**.  Measured:
> base tree `91694166…` (== `release.json.base_tree`), chain tip tree **`585cce84…` == the restructured tree**, and
> the **19 exported patches apply with `git am` in order and land on that same tree** (20 commits incl. the base).
> Two end proofs pass at 0 mismatches over 596 touched files: rung "all owners" == tip, rung "no owners" == base.
> Three bugs were caught *by* those proofs (a `-a,0` off-by-one displacing one line in 152 files, a dropped trailing
> newline in every created file, and a mode-only change with no hunk) — which is exactly why the tip proof
> reconstructs at the 0300 rung instead of returning the tip verbatim.  The cut's own closure reads **205 rows**
> (5 DEFINE + 45 FIELD + 155 SYMBOL), i.e. the cluster table above.  Rung sizes are in `chain-report.txt`.
> **T7 STEP 3a (pay the surface) — MEASURED, and the plan is per-cluster, not a vtable.**  `chain-report.txt`'s
> "STAGE 3a" section is the measurement: the 195 remaining rows are ~8 clusters with different instruments, not one
> problem.  The two that matter: **13 of the 0001→0008 site(s) are splices inside UPSTREAM functions** (R2(c)
> anchors — attribution, no code), and the rest of that cluster are delivery shims that *cannot* leave
> `ggml-cuda.cu` because they touch the private `ggml_backend_cuda_device_context` (a map row, no code).  Only the
> **36 DEFINE/FIELD/HEADER rows need code**, and they are placement moves (`LAYER-MAP.md` §6: the `#define`, struct
> field or `#include` must be *defined* by the layer that must own it first), i.e. no behaviour change.
> **The "finish the hook table" recommendation is CORRECTED by the measurement**: the hook table's job is the
> *questions* F1 asks about F3's state (T4 paid those, §5.1), not the engine's *operational* API — a 39-row vtable
> would add a second declaration of that API, lose the compiler's signature checking, and would **not** reduce the
> re-base surface at all (the call lines stay where they are).  Three global attribution rules were tried and are
> rejected with numbers: `--r2c` 212→374, `--func-owner` 212→219, and the shim BLOCK-MAP rows alone 212→195 (kept).
> **T7 STEP 2 (the attribution instrument) IS BUILT — 2026-11-29.**  `INVENTORY-tools/chain.py` + `BLOCK-MAP.tsv`:
> the whole-set diff `919794500..f4fb459d4 (tag `t7-restructured`)` (587 files, 105 040 insertions, 7 152 deletions) is attributed line by
> line against `patches/` by EXACT content (the restructure's verbatim moves make that exact), with the
> resolution order content -> same file -> enclosing definition -> file, and R2(c) seam lines taken from
> `SEAMS-ANCHORS.tsv` (a dispatcher call line arrives with the CALLEE's block).  Result: **105 040 added + 7 152
> removed lines attributed, 0 with no block** (369 of them are the restructure's own comments, owned by their
> file's block; 655 are upstream lines the restructure moved).  `measure.py` now knows the nine seam TUs' layers
> (they postdate the map) and `BLOCK-MAP.tsv`'s 47 rules are the layer -> block table (only F1/F2/F3/F4/F5/F6 need
> sub-rows; F0 and F7 are 1:1).
>
> **The closure read on that attribution is the open question, not a failure:** it reads **212** rows, against the
> patch-mode 32 -- and the difference is one mechanism.  A layer cut puts every *seam line* (the dispatcher's
> `#include` and call into a family) in the F1 file, so the earlier block appears to reference the later one; R2(c)
> says the line arrives with the callee's block, which is exactly how the r382 patches were cut (each family's patch
> adds its own dispatch lines).  The enumerated anchor list (58) covers part of that surface; the rest
> (`moe_cache_*` calls, the `#include` lines of every family header) is the same shape but unenumerated.  **A
> general "any mentioned later symbol claims the line" rule was measured and REJECTED: 212 -> 374**, because a line
> that mentions an F5 API symbol as well cascades into the wrong block (kept behind `--r2c` as the record).  So the
> fork is: **extend the enumerated anchors to every seam include/call line** (mechanical, reviewable, ~150 rows), or
> **leave those lines with their file's block and treat the 212 as the cut's worklist** (per-case decisions).
> Asked, not assumed.
> Two under-reporting gaps in `scripts/check-block-closure.py` were found while doing this and are owed before the
> strict run can be trusted: (i) a name that appears on **any** patch's *context* line is subtracted as "upstream",
> so a delivery symbol whose definition was *moved* by a later patch is invisible to the check
> (`host_experts_available_bytes` and `plan_gtt_expert_store` are both defined by a patch and both vanish this way --
> the first is 0009's and is read by 0000, the second is 0015's and is called from 0009, so the direction that matters
> was only decidable by reading the `+` lines, not by the 49); and (ii) the checker measures `patches/` only, so the
> five new TUs are measured by nothing until the re-cut exists.  Neither is a defect of the split; both are a
> precondition for "0 unexplained" meaning what it says.

`scripts/make-patches.sh` from a canonical fork rebuilt at `release.json.base`, one commit per approved
block, in layer order. Then `scripts/make-release.sh` (never hand-edit hashes), `validate-set.sh`,
`check-rung-file-sets.py` per rung **and** on the whole set, and a `FILE-SET-RETIREMENTS.tsv` row for every
file that genuinely disappears (a move within the delivery is *not* a retirement).

Acceptance: strict apply from `919794500` in order, one commit per LAYER block; every rung applies; the tip tree
equals `~/llama-restructure`'s; `check-rung-file-sets.py` per rung; closure checker zero unexplained; bit-identity per
`ACCEPTANCE.md`; the reference `bin-r382-ref` still matches every arm.

## T7 — session 5 (2026-11-29): the tail is CLOSED and the delivery is re-cut

| step | state | evidence |
|---|---|---|
| 3a the last 18 closure rows | ✅ **0** | 6 by the checker's `PARAM_RE` second scope (r382 baseline 32 → 31), 1 by `chain.py`'s include-target rule (a header the RESTRUCTURE created has no r382 creator, so the include arrives with the cut's own first-appearance block), 12 by `LINE-OWNERS.tsv` — a reviewed per-line table applied after the fixpoint.  Ownership only: the chain still reconstructs `585cce84…` |
| 4.1 delivery-convention subjects | ✅ already the chain's form | `BLOCKS.tsv` labels; `rdna-boosts: block NNNN: <label>` |
| 4.2 `make-patches.sh` | ✅ 19 patches + the net patch | `~/llama-recut c5a8c66 t7-chain`; `apply-all.sh` on a clean base applies strictly and lands on `585cce84…`, applied tip `40fcedf6e` |
| 4.3 `make-release.sh` | ✅ `v18-919794500-r383` | `.tip` `40fcedf6e`, `.tree` `585cce84…`, `.optional_tree` `d64dbd85…` |
| 4.4 rung file sets | ✅ reconciled | 3 LOSS rows (all add-then-remove / no-op pairs inside r382) + a new **`renumber` decision kind** for this transition |
| 4.5 `validate-set.sh` | ✅ green, and **`BLOCK_CLOSURE_STRICT=1` green** (0 unexplained) | the credit decision: trailers dropped, `CONTRIBUTORS.md` is the register (`register` form), block 0009 keeps the `author` form via `BLOCKS.tsv`'s optional 4th column (WORKLOG 261129.040 §1) |
| 4.6 optional / beta re-cut | ✅ 0100 + 0101 re-cut, both applying, the cumulative tree **builds** (`gate-optional-build.sh` PASS) and `0101`'s gate reads 14/14; the two-arm server moved back to `wip/prefill-decode-arms/` (never applied) | `beta/` is empty; STATUS block in the moved README (WORKLOG 261129.040 §2) |
| 4.7 build + gates | ✅ | build green 0 warnings; text `1c5d32ac537d`/`1c5d32ac537d`/`923e256a18a4`; KLD `0.000000`/`100 %`; layer closure 66 |
| 4.8 docs | ✅ | `patches/README.md` rewritten as a per-block CONTENT reference (inventory + knobs + notes + gate per block; the r382 per-feature notes moved to `archive/docs/patch-notes-history.md` with the `old -> new` map), `README.md`'s block table, `MANIFESTS.md` apply order, `AGENTS.md` numbering + credit + layout, `INVARIANTS.md` (r383), `TODO` #397/#400 closed, `CONTRIBUTORS.md` re-pointed |

The `BLOCK-CLOSURE-ALLOW.tsv` row is now **vacuous** (R2(c) moved the `kv_pool_invalidate()` calls to 0014; the cut
reads 0 with `--allow /dev/null`), so it is deleted with the decision recorded, per that file's own rule.

## T7 — session close-out (2026-11-29): what the next session picks up

The chain is cut and proven; the closure is 18 and the residue is enumerated.  `COLD-START.md` §3a has the six
clusters with the fix for each (one line's owner or one `BLOCK-MAP.tsv` row per fix), §3b has the Stage-4 order, and
§2 has the reproduce-from-nothing command block (~25 s).  Trees are pinned by **tags**: `t7-restructured`
(`~/llama-restructure`) and `t7-chain` (`~/llama-recut`); both carry tree `585cce84…`.

## T8 — Close the campaign

* `AGENTS.md`: the layer rule, the seam rule, the closure check, and the block-numbering note.
* `INVARIANTS.md`: the measured facts (block 09's non-closure, the `STAGE_SLOTS` undefined-by-all-patches
  case, the 15-block `ggml-cuda.cu` contention) as *historical* entries with the restructure as the fix.
* `patches/README.md`: per-block notes re-stated by layer.
* `TODO` **#397** (the block-layer hoist) → closed, "done by construction"; `TODO` #104 unchanged.
* `MANIFESTS.md`: the release gate list gains the closure check; `CONTAINERS.md`, `README.md` unaffected.
* `WORKLOG.md` entry; move the campaign record to `archive/work/patch-restructure/` **only when the
  follow-up re-base has consumed it**, not at T8 — the layer map is that campaign's input.
* Start `wip/upstream-rebase-r383-restructured/` T1 (a fresh pristine reference at the *new* upstream point)
  and hand the layer map to it.
