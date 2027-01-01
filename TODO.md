# rdna-boosts TODO / follow-up tracker

Cross-project tracker so important state survives context compaction.

## Using this file

**Forward-looking only.**  This file lists open work, items waiting on someone else, accepted limitations
and parked ideas.  **A closed or resolved item is not kept here** — it is one dated entry in
[`WORKLOG.md`](WORKLOG.md) — today's entries at its top, earlier days under `archive/worklog/` — plus the
campaign record that entry points to (`archive/work/<campaign>/`).
Details never live here: they live in `AGENTS.md`, `patches/README.md`, `MANIFESTS.md`, `WORKLOG.md`,
`GREEDY-PURITY.md`, `ENVIRONMENT.md`, `wip/*` and `benchmarks/`.

**How this file is organised.**  The **index table** is the only list: every **OPEN**, **PARKED** or
**WAITING** handle appears there exactly once, in handle order, and nothing else does.  **A row is a pointer**: a
short subject, its kind and its status, plus `— §NNN` when the item needs more.  The evidence, the numbers, the next
actions and the re-entry condition live in that row's `### NNN.` section under *Open Item Details*, in the same
handle order.  A row never states a status its section disagrees with, and a closed item leaves both (the record is
a `WORKLOG.md` entry plus the campaign it points at).

**Accepted limitations** — deliberately not fixed, do not re-report — come last, as `### #NNN — subject`
entries, and they are **not** rows: an accepted limitation is not open work, so listing it in the table would
be the one place a "status" could read as a task.  The handle stays in the heading where one was ever
allocated (a dated record that cites it still resolves, and a re-entry condition needs a name); an entry that
never had one says `### No handle — …`.  Each entry names its re-entry condition, where it has one, and the
records it points at (`WORKLOG.md`, the campaign, the `benchmarks/` or `archive/work/` file).

**Numbers are never reused.**  `#NN` is a permanent handle: an old `WORKLOG.md` entry that cites `TODO #74`
still means the same subject after that item is closed and removed from this file.  New items append.


## The open list

**Next free handle: `#515`** — take this number for a new row and increment this line.  It is a bookmark, not an
item: it has no row and no detail section, and the number is a real handle the moment a row takes it.

| # | subject | kind | status |
|---|---|---|---|
| **378** | the two-arm server corrupts output under heavy concurrent load | beta candidate / correctness | **OPEN** — suspect 1 (the attendance pool's stale pages) is fixed at r363; suspect 2 (the pair itself) still needs a reproducer — §378 |
| **441** | a `promote-patch.py` tool that executes a promotion re-cut's mechanics from a hand-written placement table | tooling / parked | **PARKED** — the placement judgement stays manual; two automation attempts failed on it — §441 |
| **472** | native FP8 E4M3 for RDNA4: an FP8 weight type (`GGML_TYPE_F8_E4M3`) plus its WMMA GEMM, the activation staging, `GET_ROWS` and the HF conversion path | parked project (feature) (`wip/fp8-support/`) | **PARKED** — builds and is RDNA4-gated, gate 2 fails (0.69x Q8_0); nothing in `patches/` — §472 |
| **508** | BF16 server-MTP short-arm regression vs F32: prefill -3.6 %, MTP decode -11.4 % on Qwen4 Q4_K_M + external MTP head despite identical output/acceptance | investigation / perf finding | **OPEN** — reproducing on r685 and deciding/fixing is owed before BF16 server-MTP can be called at parity — §508 |
| **511** | Q4KW Path B prefill gap (~3-4 % relative to the old repacked Path A on Q4_K; still +16-22 % vs stock) | performance follow-up / deferred optimization (`archive/work/q4kw-rdna4-general/`) | **OPEN** — maintainer decision 2026-12-29: defer the repacked-layout prefill gap; Path B (stock decode parity + quant freedom) is the selected design and the gap is only relative to Path A, not stock — §511 |
| **513** | upstream-rebase-261231 follow-ups: (a) A/B/op-level evaluation of upstream's rewritten HIP WMMA mmq-few kernel (`333ab2e26`, CDNA MFMA + RDNA improvements) vs the delivery's WMMA mmq-few kernel; (b) evaluate upstream's MMVQ config refactor (`8899c4972`: per-arch `mmvq-config-*.cuh`, `k_mode` small-K, `prefetch_dist`) vs delivery MMVQ tables; (c) complete the `ggml_cuda_fusion_count` label set in `ggml-cuda-try-fuse.cu` for `test-fusion` baseline parity | rebase follow-up / measurement | **OPEN** — owed by the 2026-12-31..2027-01-01 upstream re-base (campaign `wip/upstream-rebase-261231`, HOP-2/HOP-4/HOP-5 kept the delivery kernels; no delivery code dropped) — §513 |
| **514** | upstream-rebase-261231 HOP-6 KLD regression: canonical `gate-prefill-logits.sh` moved from `0.000000 / 100.000 %` (HOP-5) to `0.000709 / 98.941 %` after porting upstream `12994e6f6` FA F16-accumulator rescale (`FATTN_KQ_SUM_LIMIT`) | rebase follow-up / numeric investigation | **OPEN (fix landed, awaiting maintainer sign-off)** — accumulator-driven trigger ported (scan after row sum 8.0, rescale at VKQ > 8192) restores **0.000000 / 100.000 %**; width probe/FA/gqa6 green; tree 8b48e496 (r723 re-cut); WORKLOG 270101.004 — §514 |

**Two allocation mistakes are on the record, and both are left in place because renumbering would break the dated
records** (the commit messages that cite them are immutable).  The r187-r189 sessions allocated `#190`-`#196` (and
`#218`) as if the sequence had run past `#119`; they are `#120`-`#127` wherever the file was later corrected.  The
2026-11-02 session allocated `#268`/`#269` out of sequence in the same way.  Neither set is reusable.

---

## Open Item Details

One `### NNN.` section per row above, in handle order: what the item is, the evidence and numbers behind its
status, the next action, and its re-entry condition.  A row needing none of that has no section here.

---

### 378. The two-arm server's corruption under heavy load — SUSPECT 1 is the attendance pool's stale pages (fixed at r363)

**What the row is.**  The two-arm server is FROZEN and not delivered: `archive/work/prefill-decode-arms/artifact-r382/`
is its code reproduction and `wip/prefill-decode-arms-v2/` is the campaign that would replace it.  Under heavy
concurrent load it corrupts its own output, and that is the campaign's last known open defect — which is why the
artifact ships as a BETA rather than as a block.  **Re-entry:** any pair run whose text differs from the
single-context server at the same seed, or a `state-split`/`arms` gate failure that is not reproducible on the
pair-off arm.

**The observation (2026-11-24).**  Pair ON, pushed hard: output corrupted.  No reproducer, no captured failing run,
no localisation; the same build passes its crash/split-state/text/gate ladders.  It is why the artifact ships BETA.

**SUSPECT 1 = the delivery's pool, not the pair (r363, 2026-11-25).**  Block 14's writer rule re-filled a resident
pool page only when the batch that wrote it also RESOLVED (the decode band), so a batch that wrote the KV mirror
without resolving — a prefill chunk, the QSA dense/shortcut arm — left the resident copy holding the PREVIOUS
request's bytes, and the pool served them (GitHub PR #369, `WORKLOG.md` 261125.010, `INVARIANTS.md` r363).  A
two-arm server under concurrent prefill + decode re-prefills cells another slot left resident constantly, so the
shape fits without any pair-specific race.  **The pool was ENABLED in the corruption run:**
`LLAMA_KV_REGION_POOL=N` / `--kv-region-pool N` is the same switch as `--kv-attendance-pool on` — the numeric size
is accepted and IGNORED since r247, the placement is not — and this box's Flash-Next IQ4_NL `runme` sets
`LLAMA_KV_REGION_POOL=32768`.  Measured on the delivery alone: two requests over a shared prefix read 225-228 M
mismatching words on the r362 tree with a wrong answer, `bad 0` and the resident-sparse arm's text with
`ggml_kv_pool_drop`; 217 M on gfx1100 (`fingon`), same fix, same equality (`WORKLOG.md` 261125.011).  So the pool
alone is SUFFICIENT to corrupt an answer.

**SUSPECT 2 lost a mechanism at the r369 port (2026-11-27, `WORKLOG.md` 261127.023).**  The pair no longer shares the
staged transport: `llama_context_disable_staged_transport()` puts both arms on the plain whole-table/gather transport,
because r369's pipeline slots, transport region and Meta ring are backend state booked per scheduler — so the
slot-aliasing and the release race are gone *by construction*.  That removes a whole candidate mechanism for a
two-arm-only corruption, and a re-test should start from the ported artifact (nothing published was ever affected,
and the port also measures 33 % faster prefill on the pair's host-expert arm).

**THE EXPERIMENT that closes or splits this item** (the artifact applies strictly on the r363 tree — applied tree
`c1d50b664`; `archive/work/prefill-decode-arms/artifact-r382/README.md`): build r362+beta and r363+beta, run the load shape that
corrupted with `--kv-attendance-pool on LLAMA_KV_POOL_VERIFY=1` on both, and read the teardown `bad` counter plus
the same-seed text against the pool-off arm.  r362 `bad > 0` and r363 `bad 0` with identical pool-off text means
the corruption was this defect; what remains is SUSPECT 2 — a pair defect with no reproducer.  **Record the shape
with the run** (request pattern, `-np`, `-c`, `cache_prompt`): that record is what this item has always lacked.

---

### 441. A `promote-patch.py` tool for folding a contribution into the blocks — the mechanics, not the judgement

**What it is.**  Promotion is the one release step still done by hand: split the contributor's rebased diff into
hunks, place each hunk in the block that owns the line it edits, `git add -A` + amend with the committer date
stamped from the author date, and verify the tip tree.  r437, r440 and r441 each re-derived it (~40 min of
mechanics per promotion, plus one abandoned attempt at r440 and two wasted runs at r441).  `MANIFESTS.md` ->
*Promotion re-cut* now carries the recipe; a script that executes steps 3-4 (given the placement table) would
remove the rest.

**Why it is not written yet.**  Two automation attempts on r441 failed on the same thing: "the earliest rung whose
text the hunk matches" is *not* a safe automatic rule -- the merged `ssm_beta_alpha` fold's hunks match block
`0010`'s text, but placing them there makes block `0011`'s patch stop applying (it rewrites the same region), so
the chain has to be rebuilt by hand-verified placement.  A useful tool therefore takes the placement table as
input (the judgement) and owns only the mechanics: split, order, late-fallback, determinism, tree verification,
and the `hunk -> rung` table for the block notes.  The failed `--check` runs are in this entry's WORKLOG.

**Acceptance.**  Fed r441's own table it reproduces tree `d16de8fc` byte for byte, and its placement table matches
the shipped `patches/README.md` notes.

---

### 472. Native FP8 E4M3 for RDNA4 — a weight type, parked behind a GEMM regression (campaign `wip/fp8-support/`)

**Why it exists.**  Single-request prefill is 70-81 % `mul_mat_q`, so the vLLM gap is a GEMM problem, and the int8
MMQ is epilogue-bound (~57 TFLOPS against Q8_0's 83 and F16's 107).  FP8 tensor cores need no int8 dequant epilogue;
gfx1201's fp8 WMMA peak is ~171-370 TFLOP/s-class against the int8 MMQ's ~41.5 T-MAC/s.  llama.cpp has **no FP8
weight type at all**, so today's "75 % of vLLM" comparison is engine *and* precision — and the `cllm` port already
measured **+13-17 % prefill over Q8_0** on a 4B / gfx1201.

**What exists.**  `wip/fp8-support/patches/` = the original 23-commit `cllm` series (provenance, `~/cllm` tip
`7c17faffc`); `patches-rebased/` = 13 commits / 37 files / +5374-12 on the r9 base, with the 10 superseded commits
(chunked GDN, ssm-conv, perf docs — block 02 ships a newer GDN) dropped.  The campaign's own files are
`README.md`, `PLAN.md`, `HANDOVER.md` and `RESULTS-2026-09-26-rebase-gate.md`.  The port is `GGML_TYPE_F8_E4M3` (43),
`ggml-cuda/fp8.cu` (`mul_mat_fp8_wmma`: CTA 128x64, 8 warps, `GROUP_M=4` pid swizzle, 16x16x128 tiles,
register-staged, repacked weights; `quantize_fp8` staging and a `dot4` GEMV for decode), HF `safetensors` loading,
the `--outtype fp8_e4m3` converter, a CPU quant + `GET_ROWS` (bit-exact vs CPU) and RDNA4 gating (compile-time
`RDNA4` + runtime `CC_IS_RDNA4`, scalar fallback otherwise).

**Where it stopped (gate 2 fails).**  4B, `pp512`, gfx1201, same box: Q8_0 **8146 ± 221** against `F8_E4M3`
**5607 ± 15** — 0.69x where `cllm` had 1.16x.  The delivery's MMB/GEMM work had meanwhile taken Q8_0 up 32 %
while the fp8 WMMA path did not follow it, so what inverted is the ratio, not the fp8 kernel.  The fp8 path runs
~65 TFLOP/s against the ~77 the old notes recorded on the same source, and `fp8_repack_weights` takes 7.3 % as if
it ran per call (it is meant to be a lazy one-time layout change cached on the context).

**Next actions** (`wip/fp8-support/PLAN.md`, in order).  (1) Interleaved A/B of `mul_mat_fp8_wmma` on the re-based
tree against `~/cllm` at the same `pp512`, to isolate codegen from launch configuration; (2) fix/confirm the repack
caching (target its 7.3 % to ~0); (3) re-run the 4B gate (fp8 must beat Q8_0 again); (4) only then convert
`/llm/models/Qwen3.8/27B/FP8/` and measure `pp8192` against the int8 baselines (Q8_0 1371 / Q6_K 975 / Q4_K_XL
1254 t/s), which is the number that decides the campaign; (5) lift AITER's gfx1201 `A8W8_BLOCKSCALE` tiles /
`GROUP_SIZE_M` / `kpack` (target `mul_mat_fp8_wmma` >= 110 TFLOP/s effective; AITER's Triton reaches 121-137 against
our 77-98).

**Risk / the correctness cliff.**  HF fp8 (per-tensor/per-channel weight scales, dynamic per-token activations) ->
the 128-block `block_f8_e4m3` grid, where a wrong scale mapping produces plausible-but-wrong text.  The oracle is
PPL against the vLLM fp8 record (fp8 6.2250 vs Q8_0 6.2464) plus the prefill-logit KLD, never a text hash alone.

**Not the same thing as r503's FP8 GEMM.**  This row is a weight type and a model-conversion path.  The r503
opt-in `GGML_CUDA_MMB_FP8` E4M3 dense GEMM (default off) is a compute path for int-quantized weights and does not
supersede it.

**Record.**  This section replaces the deleted `#116` body (2026-12-11, no `WORKLOG` entry); re-issued as **`#472`**
at the maintainer's instruction 2026-12-13 (`WORKLOG.md` 261213.002) — the subject is parked, not dead.  The
campaign record lives in the `wip/fp8-support/` directory, which `AGENTS.md`'s WIP rules keep out of the delivery.


### 508. BF16 server-MTP short-arm regression vs F32 on Qwen4 Q4_K_M + external MTP head

**Finding.**  On the r685 campaign build (gfx1201, Qwen4 Q4_K_M + `mtp-Qwen4-35B-A3B-Q4_0.gguf`, server shape
`--spec-type draft-mtp --spec-draft-n-max 2`, ctx 8192, q8_0 KV, port 18038), the BF16 run (`act_type = bf16`,
0 declines) was **prefill -3.6 %** (4125.05 vs 4279.10 t/s) and **MTP decode -11.4 %** (149.16 vs 168.39 t/s)
against the F32 control on the short prompt, despite identical output and identical draft acceptance (0.86022).
Plain `llama-bench` was not regressed (Qwen4 Q4_K_M F32 pp512 4155.87 / tg32 96.46 vs BF16 4196.89 / 97.86;
+1.0 % / +1.45 %).  The local `/llm/models/Qwen4` has no GSQ-RCO-IQ3_S directory, so Q4_K_M + the external MTP
head was used.  Details: `archive/work/bf16-activation-perf/MEASUREMENTS.md` §18, `WORKLOG.md` 261228.030.

**Next action.**  Reproduce the short-arm server+MTP shape on the r685 tree (fresh server per arm, no concurrent
GPU jobs), confirm whether the -11.4 % decode / -3.6 % prefill is the external MTP head's path under BF16 vs the
target; profile the MTP draft/verify short arm (kernel census + `-lv 4` `act_type` lines) against F32 and either
fix the regression with a `gate-prefill-logits`/MTP four-axis + server parity arm, or record a measured
accepted-limitation with the decision.  Do not mark BF16 server-MTP at parity until this closes.

**Re-entry.**  Any BF16 server+MTP short-arm measurement, or a user report of BF16 MTP decode being slower than
F32 with equal acceptance.  Record: `WORKLOG.md` 261228.030/031.

### 511. Q4KW Path B prefill gap versus the old repacked layout (~3-4 %)

**Status.**  Opened at the maintainer's request on 2026-12-29 for the r693 WIP campaign
`archive/work/q4kw-rdna4-general/`.  Q4KW's selected Path B (layout-preserving prefill reading original
`block_q4_K`/`block_q5_K`/`block_q6_K` weights directly, stock decode `T <= 32`) trades ~3-4 % of the old
repacked Path A's Q4_K prefill gain for bit-identical stock decode and removal of the in-place
`sizeof(q4kw_tile) == 16*sizeof(block_q4_K)` constraint: Glimmer INT4-Q4_K pp512 stock 1462.12 -> Path B
1772.61 t/s (+21.2 %) versus Path A's 1827.90 (+25.4 %).  The gap is **only relative to the repacked Path A**, not
to stock: Path B remains +16-22 % prefill over stock (pp2048/pp8192 included) and is the design carried for
Q4_K/Q5_K/Q6_K breadth.  Path A still lost ~2.8 % plain `tg128` (its T=1-specialized tuning reached -0.6 %),
so Path B's stock decode parity is the trade the campaign chose.  Not a blocker for the campaign or promotion.

**Next action / re-entry.**  Optional Path B optimization: reduce non-coalesced original-layout per-lane weight
reads (shared-staged raw block load or a layout-neutral coalescing pass / tile retune).  Re-run family-switch
prefill KLD, width probe, greedy text, `llama-bench` pp512/2048/8192 and `tg128` parity on Glimmer/Swift/Qwen3.8;
no numeric or decode regression is acceptable.  WIP only — nothing in `patches/` or `release.json`.

**Record.**  `archive/work/q4kw-rdna4-general/README.md` (session 5 Path A-vs-B measurements), `WORKLOG.md`
261229.026/.027/.028.

---

### 513. upstream-rebase-261231 follow-ups — three upstream capability deltas kept out of the delivery (measurements owed)

Raised by the 2026-12-31..2027-01-01 upstream re-base onto `2836c22f3` (campaign `wip/upstream-rebase-261231`, carry tree through HOP-5 at `4943bdb97`).  All three are Q2 resolutions (delivery mechanism kept, delivery code not dropped); each needs a measurement or a mechanical completion before upstream's version can be called equivalent.

- **(a) HIP WMMA mmq-few rewrite (`333ab2e26`)** — upstream rewrites the WMMA few-row MMQ kernel family (`mul_mat_q_few_wmma` → `mmq_few_hip_*`) and ports it to CDNA MFMA, with a new src1 quantize layout (`quantize_mmq_few_hip_q8_1_cuda`) and narrow order variants.  The delivery keeps its own WMMA few-row kernel family (wide/multi, few-waves, RDNA3/3.5/4 tuning) and its quantizer.  Owed: an **op-level** A/B (`test-backend-ops perf -o MUL_MAT_ID`, few-row WMMA shapes on gfx1201/gfx1100/gfx1151) plus `test-backend-ops` correctness at the shapes each side serves; adopt only with a measured win and a full shelf of gates.
- **(b) MMVQ config refactor (`8899c4972`)** — upstream splits the MMVQ configuration into per-arch `mmvq-config-*.cuh` headers with a `ggml_cuda_mmvq_config` struct (`nthreads/occupancy/I/J/vdr/prefetch_dist/k_mode`), adds small-K `k_mode` and GB10 prefetch, and templates `vecdotq.cuh` `vec_dot_*` on `vdr`.  The delivery keeps its own MMVQ kernel/config (`calc_nwarps`/`calc_rows_per_block`, `mmvq-rdna-params.cuh`, `mmvq-vecdot.cuh`).  Owed: evaluate upstream's new RDNA config rows / small-K `k_mode` / `prefetch_dist` rows against the delivery's measured tables (decode + verify widths, `test-backend-ops perf -o MUL_MAT`/`MUL_MAT_ID`), and only then consider adopting the struct.
- **(c) `test-fusion` parity** — upstream's `0447d8f3f` adds the fusion debug API and ~45 `ggml_cuda_fusion_count` labels.  The API, proc addresses, `graph.disable_fusion` guard and the main labels are ported into `ggml-cuda-try-fuse.cu`; the remaining label sites (RMS/NORM chains, DSV4 post, SSM_CONV state cast, etc.) are not yet all ported.  Owed: complete the labels so `test-fusion` stats match the upstream shape (no AMD CSV baseline exists; CUDA.csv is NVIDIA-only).

### 514. upstream-rebase-261231 HOP-6 KLD regression — the upstream #36325 FA F16-accumulator rescale moves canonical prefill logits

Raised by the maintainer after HOP-6 (campaign `wip/upstream-rebase-261231`, carry tree `db3d9ffec50bedd7b6f9860d5d3b2dcc179b9972` at `b310e8d63`, upstream `12994e6f6`).

**Observation.**  The canonical `scripts/gate-prefill-logits.sh` point was **0.000000 / 100.000 %** on every hop through HOP-5 (tree `2fa132693...`).  At HOP-6 it reads **0.000709 mean KLD / 98.941 % same-top-p** — still inside the gate limits (0.005 / 98.0 %) but a real numeric move from an upstream commit rather than the delivery's own arithmetic.  The cause is upstream `12994e6f6` (`FATTN_KQ_SUM_LIMIT 2.0f` / `fattn_limit_KQ_sum`: raise `KQ_max` by `log(2)` whenever the softmax row sum exceeds 2, halving the F16 VKQ accumulators).  HOP-6 ported it into `fattn-common.cuh`, `fattn-tile.cuh`, `fattn-mma-f16.cuh` and the padded GQA-6 fold copy, and fixed a width-purity regression (unconditional rescaling of fully-masked trailing tiles made boundary W=4 vs W=8 maxdiff 0.159474; now rescale only when the tile has a visible cell; width probe flat+boundary maxdiff 0 PASS).

**Why it matters / open questions.**  (1) A threshold of row-sum `2.0` fires on ordinary long-context tiles, so this is not a rare overflow guard: it changes the F16 VKQ scaling/rounding path broadly and needs either a bit-exact delivery or an overflow-driven trigger that only engages near the F16 accumulator limit (e.g. when the actual accumulator/row sum approaches the half-precision range) so normal prefill logits stay identical to the HOP-5 baseline.  (2) It is a **default-on** arithmetic change, so if it remains default-on it must comply with the delivery's default-on numeric policy (`scripts/numeric-defaults.tsv` row + `GREEDY-PURITY.md` §46 / family-switch or numerical-exception decision under the client's thresholds); it is not currently classified there because the re-cut/release has not happened.  (3) Establish an A/B instrument: either a kill switch for the rescale (`fattn_limit_KQ_sum` gated on an env) or compare against the pre-HOP-6 FA path at the canonical point and width probe; confirm whether upstream unmodified also moves the same metric, and whether the move is purely F16 VKQ rounding or any KQ_max/FATTN_KQ_MAX_OFFSET interaction.

**Next action.**  Instrument/ablate the rescale condition at the canonical KLD point (`--model Qwen3.8-27B-Q8_0`, `--ctx 512 --chunks 40`, gfx1201) and width probe; design a trigger that preserves the upstream F16-overflow protection without firing on normal-range row sums (or prove the minimal condition that keeps 0.000000 / 100.000 % on the canonical point), run `test-backend-ops -o FLASH_ATTN_EXT`, `gate-gqa6-fold.sh` on gfx1100, `gate-spec-purity.sh`, and the width probe; record the result in `scripts/numeric-defaults.tsv` if any default-on logit movement remains, and get the maintainer's decision before accepting it.

**Update 2027-01-01 (WORKLOG 270101.004).**  Fix implemented: the F16 VKQ accumulator is scanned only after the row sum passes 8.0 and KQ_max gains log(2) only when an element exceeds 8192.0 (1/8 of F16 max), replacing the >2.0 row-sum trigger.  Canonical `gate-prefill-logits.sh` on tree `8b48e496...` reads **0.000000 / 100.000 %**; width probe flat+boundary maxdiff 0; FLASH_ATTN_EXT 8243/8243; gfx1100 `gate-gqa6-fold` PASS.  No default-on logit movement remains, so no `numeric-defaults.tsv` row is needed.  TODO #514 is left OPEN only for the maintainer's confirmation to close.

**Re-entry:** before the re-cut/release tags the delivery's FA numeric path, or any change to `fattn_limit_KQ_sum` / FA tile/mma/fold accumulation.  Record: `WORKLOG.md` 270101.002-004, `wip/upstream-rebase-261231/LEDGER.md` HOP-6..HOP-8 rows, `gate-evidence.sh` tree `db3d9ff...`/`8b48e496...`.

---

## Accepted limitations (deliberately not fixed — do not re-report)

These are closed or accepted: no work is owed, and no row above tracks them (see *How this file is
organised*).  A handle is kept in the heading where one was ever allocated, so the dated records that cite
it still resolve and a re-entry condition has a name; the ones that never had a handle say `No handle`.

### #411 — (closed r401, amended r404) the four delivery-added FA pairs in the IMAGE's default

**r401** (the maintainer's ruling, 2026-12-01) cut `GGML_CUDA_FA_QUANTS`' default from nine pairs to upstream's
five (`q5_1` kept; `q4_0`, `q4_1`, `q5_0`, `iq4_nl` removed) for the image's size budget.  **r404 put the nine
back in the SOURCE default and left the five to the container** (`.devops/rdna-rocm.Dockerfile`'s
`FA_QUANTS_IMAGE`): the cut was a packaging decision, and as a source default it handed every q4_0/q4_1/q5_0/
iq4_nl user the f16-staging fallback -- measured **-22.4 % decode at d98304** and issue #412's report
(`INVARIANTS.md` r404, `CONTAINERS.md`).  Owner of the CMake line: block `0000`; the instances and the dispatch:
block `0004`.  Nothing is owed.

**Not taken, and not owed: the emitted-file prune the row also proposed** (31 of 81 `V <= K` pairs, 1987 -> ~837
instance files, ~1150 deletions, patch set 2154 -> ~1000).  It is a packaging / re-base-surface win with **no
build-time effect** (the default build never compiled the 72 mixed pairs), so it is not a release blocker.  If it
is ever wanted, re-issue it as a new handle and it needs three coordinated edits -- a bits-per-weight filter in
`generate_cu_files.py` (the `iq4_nl`/`q4_0` 4.5 tie keeps both directions), the `all` branch of
`ggml_cuda_fattn_instances()` in `ggml/cmake/common.cmake` (it `FATAL_ERROR`s when a listed combination has no
TU), and `patches/FILE-SET-RETIREMENTS.tsv` rows for the dropped names -- then the re-cut with
`check-rung-file-sets.py`, a default-`GGML_CUDA_FA_QUANTS` build and one `=all` build.  **Re-entry:** a build-time
reason for the prune appears, or an upstream re-base wants the file surface smaller.

### #282 — the mid-run latch's MIXTURE is a ~1e-5 path difference, and it is gated on the LOGITS (retired r299)

`MOE_HOST_POOL_PIN_FAULT=late` leaves a run with the pools it built before the refusal serving and the rest of the
tier stood down, so some ops take the cache path and the rest the scheduler's.  That mixture is a different fp32
association order, and it flips one near-tie token in a 32-token greedy run on some layouts -- **not wrong bytes**:
measured under the field-shape latch **mean KLD 0.000001 / max 0.000051 / same-top-p 100.000 %** (limits
0.005 / 98 %), while the wholesale arms stay byte-identical to `ref` on every build.  Nothing is owed: the
byte-identical *text* assertion was simply the wrong instrument for a mixed state, so `gate-host-pool.sh` now gates
`pinlate` on the KLD (base recorded in-run from the `ref` config) and keeps the text assertion for the wholesale
arms.  The arm itself was also repaired -- sizing moved to registration, so its `g_sized`-only latch had degenerated
to 1 pool of 141 and 2 served ops, and `late` now waits for the first routed op.  **Re-entry:** a mixture whose KLD
leaves 0.005 / 98 %, or one that produces a wrong answer rather than a different near-tie.  Record:
[`benchmarks/2026-11-16-pinlate-mixture-logits.md`](benchmarks/2026-11-16-pinlate-mixture-logits.md), `WORKLOG.md`
261116.006, `INVARIANTS.md` r299, `GREEDY-PURITY.md` §95.

### #141 — the eager take-over's bound is a CAPPED ARENA x a sub-complement pool (retired r274)

`moe_cache_update_host` declines the whole routed op when a pool-backed table is neither a pinned master
(`table_cold_ok`) nor covered by its pool (`pool_covers_table`) and the arena holds fewer than `n_used * n_tok`
slots.  Measured on r273 (2 devices, 35B-A3B Q4_K_M `-ncmoe 40 -lme 8` = 43.8 % coverage):
`MOE_EXPERT_CACHE_MIB=2048` (53 slots/table) reads **46.1 tg** at `-npl 8` against **102.8** for the cache being
off; `2560` (67 slots) fixes `-npl 8` (**134.2**) but not `-npl 16` (**66.2** vs 149.0 off), and the band top needs
**5120** (134 slots, **289.9**).  The row's own premise was wrong: the sub-complement host budget alone does not
reach the band — at the **default** arena the same `-lme 8` arm is the fastest measured (**298.7 / 384.0**, `0`
declines), because auto sizing clamps each table at `n_experts` (256 here).  Both knobs are needed at once, i.e.
asking too much of too little.

**The answers, in order** (cheaper than a cold-source redesign, and why nothing is owed): `MOE_EXPERT_CACHE_MIB=0`
is 2.2x faster than the declining arm; or `-lme auto` (the covering mirror) / `--host-experts pinned` (exempt by
construction); or recover the capped VRAM with block 14's streaming KV (`--kv-window`, `--kv-attendance-pool`).
Not shipped on purpose: a WARN for the cell (a code change and a gate for a configuration the delivery does not
validate, when `decline_all`/`takeover=` already name it at `-lv 4`).

**Re-entry condition:** a real operator report on a supported configuration, or a campaign that lowers the band's
need on its own merits (a legal cold source for a neither-tier expert — the `#273`/gather side of the same
population).  Record: [`benchmarks/2026-11-12-eager-takeover-arena-bound.md`](benchmarks/2026-11-12-eager-takeover-arena-bound.md);
`WORKLOG.md` 261112.010; `ENVIRONMENT.md` (`MOE_EXPERT_CACHE_MIB`); `INVARIANTS.md` r274.

### #319 / #320 / #321 — the APU store's refusal band, the drafter's head budget, and "the MTP draft is not reproducible" (retired r284)

**#319 (the lock policy's refusal).**  The band it named -- a clamp that covers the RAM shortfall but not one slot
per expert table -- turns out to be **unreachable for any model more than one slot-set over RAM**, and the real
tier minimum is `max(one slot per expert table, the cache's own floor)`; the loader tested the first alone, so a
clamp in between let the arena decline and then reported *"the arena is unavailable on this device"*.  The loader
now asks the backend for the floor (`ggml_backend_dev_gtt_store_arena_min`) and refuses with the number to raise;
the four measured arms on `halo` (refusal at `-lme 1`, refusal under a 1 GiB clamp, and `-lme 3` **running**) are in
`INVARIANTS.md` r284.  Refusing inside the band is **necessary**, and an operator whose clamp is below it has two
documented escapes (raise `ulimit -l`, or `MOE_EXPERT_GTT_MLOCK=0`, which bypasses the lock policy so the arena is
reclaimable rather than reserved).  Nothing is owed.

**#320 (sizing the store for a separate drafter's head).**  Parked by the maintainer (r263) and **retired
unimplemented**: the head is pinned *outside* the `-lme` budget on purpose, its bytes are metadata overhead read on
every draft step, so a store sized to include it would trade that away; making it budget-visible is a `common`/
`--fit` term with no measurement behind it and nothing depending on it.  No course of action, so no item.

**#321 ("an MTP draft over 2 devices is not reproducible").**  The attribution was wrong: it is **not** the draft
path and not a race.  A run's greedy text depends on the **expert cache's residency**, i.e. on the persisted
`.moe-heatmap` prior: with the drafter model *loaded* (not used) on a 2-device `-sm layer` split, one prior state
gives `7ca535e1da91` and another `7a3474cbe5f1`, each reproducible within its own state, and
`MOE_EXPERT_PREFILL_IN_PLACE=0` collapses the two (the r258/r266 in-place arm serves a fully resident table from the
arena and stands its fusions down, so residency selects the kernel set).  The consequence is a *comparison* rule, not
a driver fix: a text comparison across processes pins the cache state, exactly as it pins
`ROCBLAS_USE_HIPBLASLT=0`.  `scripts/gate-kv-residency.sh` now forces `MOE_EXPERT_HEATMAP=load` and its multi-device
section is green on the same assertions (`b08d3dbcb1e9` x3, per-device counters intact).  **Still open on the record,
and deliberately not an item:** the two arms are documented as reading the same bytes, so their *magnitude* is
unmeasured (`llama-perplexity` cannot load a drafter, which is the state that produces the partial residency);
re-entry is a prefill-logit arm that can, and a measurement above the 0.005 tolerance.  The chosen way to remove the
coupling -- teach the prefill fusions the in-place contract -- was implemented in r297 and **refuted**: those
fusions cannot fire for a cache-managed table at all, so the coupling was never theirs (`INVARIANTS.md` r297).
**CLOSED r298:** what r297 then blamed -- the in-place prefill *read* (`TODO` #335, #336) -- was a **stale alias**
resolving a sibling ROLE's arena, and the read itself measures KLD 0.000000 / top-p 100.000 % against the staged arm.
The comparison rule stands (pin the prior); the residency-to-text coupling it was written for does not.
Record: [`benchmarks/2026-11-16-in-place-read-alias-role.md`](benchmarks/2026-11-16-in-place-read-alias-role.md),
[`benchmarks/2026-11-14-residency-reproducibility.md`](benchmarks/2026-11-14-residency-reproducibility.md),
`INVARIANTS.md` r284 + r298, `GREEDY-PURITY.md` §89 (corrected) + §94.

### #300 — the attendance pool is NOT supported on a shared host/device pool (an APU) (retired r264)

The pool buys device memory back by keeping the authoritative KV in a **pinned host mirror**, so it only has a
meaning where the host and the device are **separate tiers**.  On an APU they are one: the KV is already in the
memory the GPU reads, there is nothing to buy back, and the two-tier resolve has no model to be correct against
(measured 2026-11-08: a *fully resident* pool still reported ~93 M byte mismatches against its own mirror, and each
run gave a different text).  The cache therefore refuses the request with **one** WARN and leaves the KV as it is;
the resident **window** (`--kv-window`) and the sparse decode arm *are* supported there and validated on gfx1151.
This is not a defect to re-report.  **Re-entry:** a *discrete* device, or a future tier whose mirror really is a
second memory pool.  Record: `WORKLOG.md` 261111.033, `INVARIANTS.md` r264, `scripts/gate-kv-residency.sh`.

### #275 — a prefill-dominated multi-slot mix (`-npl 4`, `-npl 8`) is slower with `MOE_HOST_POOL_RANK=decode` (r224)

The decode ranking is a **single-user** win and its sign inverts under `llama-batched-bench`'s prefill-dominated
mix: on the frozen real-world prior at `-lme 36`, `-npl 4` prefill is 1144.69 t/s against 1292.88 for `combined`
(**-11.5 %**), and one `-npl 8` rep measured -21 % in total (memory was not the cause: `MemAvailable` stayed at
40 GiB).  Accepted because a single-user stream is the common case, and the workaround is documented rather than
hidden: **`MOE_HOST_POOL_RANK=combined`** restores the pre-r224 ranking while keeping the demote, and that is the
setting for a deployment whose traffic is parallel slots.  The demote itself is safe in every cell measured
(+5.3 % single-stream, +1.8 / -0.9 / +0.3 % at npl 1/4/8).  Record: `WORKLOG.md` 261106.012 + the r224 entry,
`archive/work/host-expert-split/HANDOVER.md` §4.3, `ENVIRONMENT.md` (`MOE_HOST_POOL_RANK`).

### No handle — block 15's GTT tier does not reach a multi-device split, or Windows, or a discrete box

Three limits of the same tier, recorded together because they are one hardware story:

* **Multi-device is untested, not merely unclaimed.**  The per-device budget, the per-device head subtraction and
  the free-bytes query have never seen a `-sm tensor` / `-sm layer` split across APUs, and the prefill-stream hook
  declines by geometry on a slice (by construction, not by measurement).  Every box in this repo's validation set
  is one APU or discrete cards, so the gap cannot be closed here.  **Re-entry: a multi-APU host.**
* **Windows: the tier declines by design.**  The single-address premise does not hold on WDDM, so the run keeps
  the previous behaviour (one WARN).  Nothing forecloses an arm later — the platform part is one `mmap`+`register`
  function — and that is the re-entry.
* **The `llama-batched-bench -npl 1,4,8` width arm is NOT owed for this tier.**  It was owed for a discrete box,
  but the store/arena is **inert on a discrete GPU by measurement** (forced-on envs produce zero `GTT` lines:
  `plan_gtt_expert_store()` is only reached from the UMA branch, `gtt_store_open()` is never called, and
  `moe_cache_prefill_stream()` declines on `!g_gtt_arena`), so that arm cannot witness this tier there.  The width
  arm's own subject is decode width (blocks 12/14) and it lives in the MTP protocol, not here.  Record:
  `archive/work/apu-expert-gtt/MEASUREMENTS.md` §27.1 and §28.

### #343 — Q5_K / Q6_K / IQ4_XS `ssm_alpha` projections: closed r551 by the Q6_K requant gate PASS

**Accepted limitation (r304; CLOSED r551).**  The Q6_K requant `/llm/models/Qwen3.6/35B-A3B/Q6_K/Qwen3.6-35B-A3B-UD-Q6_K-requant.gguf` (all 60 `ssm_alpha`/`ssm_beta` tensors Q6_K) fired `gdn_epi: decode q6_K` / `verify q6_K` and passed the bit-identity arms at -ub 2/4/8/512; record `WORKLOG.md` 261217.023, `archive/work/todo-480-q6k-requant/`.  Historical text:  Block 10's GDN gate/beta epilogue takes `Q4_K`, `Q5_K`, `Q6_K`, `IQ4_XS` and
`MXFP4` (`mmvq_gdn_epi_type`), but neither this box nor the contributor's has a GDN GGUF whose
`ssm_alpha`/`ssm_beta` are `Q5_K`, `Q6_K` or `IQ4_XS`, so those three quant types run the same code path
*untested* by anything: the class survey in `DIAGNOSTIC.md` §7.1 covers Q8_0 (most files), F32 (the UD and
`Q6_K` files), `Q4_K` (lmstudio-community's 35B-A3B Q4_K_M) and `IQ4_NL` (which the epilogue declines by type,
so it is the reorder-only control).  What would close it: any GDN-architecture GGUF quantized by llama.cpp's own
`llama-quantize` from a UD-Q4_K_* source with `--token-embedding-type`/default rules (a `Q6_K` requant is the
cheapest), then `scripts/gate-gdn-epi.sh MODEL_Q=<that file>` — the gate's mechanism check is what would catch a
wrong `qk`/`vdr` in the ksplit body for that type (the arithmetic is the body's, shared with `Q4_K`, and the
per-row dot product is unchanged by construction).  Do not add a KLD arm for it before the mechanism line is
observed: an arm that never fires passes vacuously.  The same gap is recorded in the r304 release entry and in
the PR #322 reply, so it is a stated limitation, not a claim.

### No handle — a merged-layout (`hc_*_down_inject`) qwen4exp GGUF with Q8_0 hc weights is untested (r313)

**Accepted limitation** (r313, contributor PR #326).  Block 11's Q8_0 hyper-connection mixer covers the
**separate-tensor** UD layout (`hc_attn_down`/`hc_attn_up` Q8_0, inject F32 or Q8_0), which is what every UD file
on this box is and what `scripts/gate-hc-fusions.sh` and `test-backend-ops` were run against (`UD-Q4_K_XL`,
`test-backend-ops -o HC_COMBINE_MIX` 13/13 with the Q8_0 arms).  A **post-#31028 merged** file (`hc_*_down_inject`
as ONE tensor) takes the same kernels through two `ggml_view_2d` row views of the merged tensor, and the kernels
address every weight row packed at `ggml_row_size(ne[0])`, which a row view preserves -- so the path is
structurally identical to the separate-tensor one -- but **no such GGUF exists here or at the contributor's**, and
the synthetic merged-HC fixture (`tests/test-llama-archs.cpp`, the r303 arm) is F32 with `hc_lr 8`, so it never
reaches the fused op at all.  What would close it: any merged-layout UD flash-next GGUF whose hc weights are Q8_0
(`scripts/gate-hc-fusions.sh MODEL.gguf`, whose class line then says `FUSED-capable ... merged`, with
`SOFT_EXPECT=""`), or a fixture that can emit Q8_0 rows for the merged tensor and pass the fused gating
(`hc == 4`, `hc_lr == 320`).  `LLAMA_FUSED_HC_MIX=0` is the reference for anyone holding such a file; the same
gap is recorded in `archive/work/hc-mix-q8/README.md` and in the PR #326 reply, so it is a stated limitation, not
a claim.

### #404 — a biased FA op stages F16 by design (the native tile read is not exercised with the bias)

**Accepted limitation, not a defect** (r385 re-base, `A204`).  `ggml_cuda_fattn_tile_type_op()` pins an indexed-bias
op to the **F16-staged** tile pair, which is upstream's own configuration for a biased op: every biased shape reads
the CPU result (`FLASH_ATTN_EXT` 7666 OK / 0 FAIL), and every non-biased shape keeps the native q8_0/q4_0/bf16 read
untouched.  The combination that is *not* supported is native-read + bias, which measured NaN before the pin
(`hs=128 nh=2 gqa=3 kv=768 nb=7 n_stream=2 sinks=1`, exact-size K/V; `GGML_CUDA_FA_KV_NATIVE=0`, i.e. the f16 pair,
reads the CPU result).  No delivery model is an indexed-bias op, so the unmeasured win is only worth chasing if
Inkling-2-class models become a validated shape: then the work is the checked-form native row window plus a
`FLASH_ATTN_EXT -p "n_bins=[1-9]"` arm on the native pair.  `WORKLOG.md` 261130.031, the `A204`/`fixups` ledger rows.

### #393 — `draft-lilicorr` has no arm on this box: the type is now loadable, the driver is unexercised (r378)

**Accepted limitation** (r378 amendment, `WORKLOG.md` 261128.022).  `uses_dft()` now names `draft-dflash2` and
`draft-lilicorr` (block 09 amendment), so `--spec-type draft-lilicorr -md <head>` loads its drafter instead of being
ignored -- but there is **no LiliCorr head on this box**, so only the DFlash2 half of the fix has an arm
(`--spec-type draft-dflash2 -md Qwen3.6-35B-A3B-DFlash2-Q8_0.gguf` -> `draft acceptance = 0.95833`, text equal to the
`-md`-alone auto-detect arm and to the plain no-drafter arm).  What would close it: any LiliCorr (or DFlash/DFlash2-with-
scorer) GGUF, then the same four-arm shape -- `--spec-type draft-lilicorr -md <head>`, `-md` alone, `--spec-type none
-md`, and no `-md` -- with identical greedy text on the first three and the `none` arm's one WRN; the drafting arm must
show a `draft acceptance` line and `DFlash target features`.  Nothing else is owed: the predicate is a list over
implementations that already shipped, and the delivery builds and validates with it.

### No handle — TQ1_0 / TQ2_0 (`MUL_MAT_ID`, draft decoding, a non-AVX2 CPU reference)

Block 17's `MUL_MAT_ID` is **not implemented**: a TQ (ternary) MoE keeps its expert tables on the CPU backend by
design, so such a model runs half on the GPU.  Draft/MTP decoding with a TQ model is untested (a speculator's TQ
weight would go through the same `MUL_MAT`, but no TQ model with an MTP head exists here), and the block's
bit-identity is stated against the **x86 AVX2** CPU path only — an ARM build accumulates in another order, so the
oracle itself does not exist there.  Re-entry: a TQ MoE GGUF (then `MUL_MAT_ID` is a feature, with the same
`gate-tq.sh` oracle extended to the routed form), a TQ model with a draft head, or an ARM box whose
`test-backend-ops` TQ run can be compared.  `scripts/gate-tq.sh` reports the first two as not covered rather than
skipping them silently, and `patches/README.md` block 17 names all three.

### #383 — the tool-text protection does not cover meaning-level injection or the realtime endpoint (r357, AMENDED r499)

**Accepted limitation** (r357, contributor PR #360; amended at r499 when `#382` shipped).  The protection keeps a
special-token string that arrives as CHARACTERS in a request body as text, across every input span of the rendered
prompt: a tool result, a tool call's arguments, an assistant's own content/reasoning, and -- since r499 -- `user` and
`system` text (the r357 role-scoped limit is gone; measured on gate 43, the forged turn in a `user` message keeps the
template's own 10 special tokens instead of 15).  What no tokenizer can stop, and this file records rather than tracks:

* **meaning-level injection.**  With the protection on, a forged "second tool result" is plain words inside the one real
  tool result, and the model can still choose to follow them (`archive/work/tool-text/`).  The defence is client-side:
  tool permissions, confirmation before side effects, least privilege.
* **`server-realtime.cpp`** builds its own chat session and never reaches `oaicompat_chat_params_parse()`.  Re-entry:
  that endpoint gaining a chat-template path of its own.

Two documented degradations remain, both narrow: a **request that carries media** takes the space fallback (the prompt
must stay a string for mtmd, which tokenizes it itself), so its tool data is broken with one inserted space
(`< |im_end|>`); and the legacy `--jinja`-off route renders its own prompt, marks nothing, and takes the same fallback.
A **non-BPE vocab is no longer degraded** (r499: the spans reach a `gemma4` vocab with the text byte-identical).  A
single-character protected string is unsplittable by either mechanism -- no vocab in fleet has one (checked with
`llama_vocab_get_attr`: Qwen3.8 0/33, Gemma4 0/24, a Llama-3 vocab 0/256).  Re-entry for the fallback: a client-side
escape on a media request, or mtmd taking a per-part tokenization.

Record: `patches/README.md` block `0016`, `MANIFESTS.md` gate 43, `DIAGNOSTIC.md` §26, `INVARIANTS.md` r499,
`archive/work/tool-text/`.

### No handle — k-quant indexer keys stay on the indexer score chain

**Accepted limitation** (KV-residency campaign close, 2026-12-31; `archive/work/kv-residency-cleanup/RESOLUTION.md`,
`archive/work/kv-residency/HANDOVER.md` §12.6, `archive/work/kv-residency/BA-POOL-DESIGN.md` §10.3).  The fused
indexer scorer and the derived indexer pool serve the quantized key types whose block size divides `idx_dim`
(128): `q8_0`, the `q4`/`q5` family and `iq4_nl`.  k-quant indexer keys (`q6_k` etc.) stay on the indexer
score chain because their 256-element superblock does not divide 128, so a row is not a whole number of blocks
and the loader cannot serve them.  Re-entry: an indexer key layout whose block size divides `idx_dim`, or a
loader that can handle a partial superblock; then the same fused-vs-chain text/KLD arm on that key type.

### #509 — BF16-weight (`wtype 2`) HC gates stay on cuBLAS/`DSV4_HC_PRE` rather than the fused `hc_gate_mix` path

**Accepted limitation (design gap by construction, closed 2026-12-31; `WORKLOG.md` 261231.013).**  The r685
BF16-stream `hc_gate_mix` fusion (`LLAMA_HC_GATEMIX_BF16`, default on) admits only the exact `IQ4_NL`/`Q8_0`
INT8-WMMA weight path (`wtype <= 1`) with BF16 `pre`/`xn`/`dst`; BF16 hc-gate weights (`wtype 2`) stay on the
unfused cuBLAS GEMM + `DSV4_HC_PRE` fallback.  The 600-token Qwen4 Q4_K_M BF16 census reads `hc_gate_mix: ...
calls=40 (bf16_stream=40, i8_exact=40) wtype=(iq4_nl=0, q8_0=40, bf16=0)`, leaving the 39-40 `hc_ffn_up`
BF16-weight gates on the fallback.  A BF16-WMMA gate kernel is not chain-exact: a temporary admission of
`hc_gate_mix_kernel<4,2,true>` behind `LLAMA_HC_GATEMIX=2` matched the known 600-token greedy anchor
`54c4744ca136` but measured **0.017727 mean KLD / 94.510 % same-top-p** against the unfused BF16 default on the
Qwen4 Q4_K_M `gate-prefill-logits.sh` point (`--extra "--act-type bf16" --ctx 512 --chunks 4`, base PPL
5.4802), and **0.021550 / 95.000 %** against the pinned `ROCBLAS_USE_HIPBLASLT=0` default (base PPL 5.5222).
The r568 exact-order BF16 dense kernel's arithmetic is itself a different family from the shipping hipBLASLt
BF16 GEMM (**0.023316 / 93.824 %**), so no chain-exact fused arithmetic is available against the library
kernel; the fused path was not added.  BF16 hc-gate weights also remain opt-in `LLAMA_HC_GATEMIX=2` by policy
(`ENVIRONMENT.md` §10.9, `DIAGNOSTIC.md` §10.10), and the F32-stream BF16-weight path stays the documented
numeric arm.  **Re-entry:** a chain-exact BF16-WMMA gate arithmetic proposal (or a measured prefill win that
justifies a maintainer-approved family switch with its numeric-register row).  Record:
`archive/work/bf16-activation-perf/MEASUREMENTS.md` §17, `INVARIANTS.md` r685/r711, `WORKLOG.md`
261228.029/031 + 261231.013.
