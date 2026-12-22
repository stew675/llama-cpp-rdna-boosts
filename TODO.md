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

**Next free handle: `#496`** — take this number for a new row and increment this line.  It is a bookmark, not an
item: it has no row and no detail section, and the number is a real handle the moment a row takes it.

| # | subject | kind | status |
|---|---|---|---|
| **378** | the two-arm server corrupts output under heavy concurrent load | beta candidate / correctness | **OPEN** — suspect 1 (the attendance pool's stale pages) is fixed at r363; suspect 2 (the pair itself) still needs a reproducer — §378 |
| **441** | a `promote-patch.py` tool that executes a promotion re-cut's mechanics from a hand-written placement table | tooling / parked | **PARKED** — the placement judgement stays manual; two automation attempts failed on it — §441 |
| **472** | native FP8 E4M3 for RDNA4: an FP8 weight type (`GGML_TYPE_F8_E4M3`) plus its WMMA GEMM, the activation staging, `GET_ROWS` and the HF conversion path | parked project (feature) (`wip/fp8-support/`) | **PARKED** — builds and is RDNA4-gated, gate 2 fails (0.69x Q8_0); nothing in `patches/` — §472 |
| **474** | correctness-divergence audit follow-up (campaign `archive/work/correctness-audit-2026-12-15/`): triage the Tier A items, fix or decide A8 (non-RDNA4 generic BF16 MMB dense), reconcile the record contradictions and set the default-on numeric policy | correctness audit / policy | **OPEN** — A1 resolved at r564 (fused Q6_K hc mixer made bit-identical to the unfused chain and kept default ON; default vs chain and `LLAMA_HC_MIX_Q6K=0` vs chain both 0.000000 / 100.000 % on gfx1201/gfx1100/gfx1151, greedy text identical, width probe maxdiff 0, `gate-hc-fusions.sh` PASS; tg128 +44.8/+28.8/+5.8 % vs `=0`); A3 resolved at r566 (DSV4_HC_PRE/_POST and the post+rms kernel made bit-identical to the chain via explicit RN mul/add and non-contracted collapses; Qwen4 UD-Q4_K_XL/UD-IQ4_XS layer+tensor default/pre/post/rms0 all 0.000000 / 100.000 % PASS, Flash-Next IQ4_NL PROJFIX 10- and 40-chunk and BF16-hc GSQ-IQ3_XXS 10-chunk 0.000000 / 100.000 %, `dsv4_pre_op`/`dsv4_post_op` HARD in `gate-hc-fusions.sh` PASS both splits, post+rms census non-vacuous; exactness cost within noise; opt-in HC16 producer arm remains separate); A4 resolved at r565 (exact INT8-WMMA k-quant routed-expert path default ON, Q4_K/Q5_K/Q6_K; default vs chain 0.000000 / 100.000 % on Qwen4 UD-Q4_K_XL and all-Q6_K Qwen3.6; old divergent f16 arm still opt-in `GGML_CUDA_MOE_KQ_F16=1` at 0.007674 / 97.434 %; +5.3 %/+4.9 % pp512/pp2048 over r564 exact chain, -3.5 %/-3.8 % vs old f16 opt-in; the r555 opt-in revert is superseded); A8 resolved at r556 and its Option B exact gfx11 dense path landed default-on at r557 (default PASS -0.000005 / 100.000 % on gfx1100/gfx1151); A7 resolved at r558 and default extended to RDNA3_0 at r559 (exact gfx11 routed MMB IQ4_NL/IQ4_XS path default on gfx1100/gfx1151, other routed types stand down to stock MMQ; default PASS -0.000004 / 100.000 % on both, 1617/1617 `MUL_MAT_ID`; `MMB_ROUTED=0` is the exact fallback); A2 resolved at r567 (Q8_0-up fused hc mixer bit-identical to the chain default ON: Qwen4 UD-Q4_K_XL in-domain ub8 layer/tensor and STEW675 lowrank-320 -0.000000 / 100.000 %, remote gfx1100/gfx1151 0.000000 / 100.000 %, greedy text identical, width probe maxdiff 0, `gate-hc-fusions.sh` PASS both splits with `mix_op` HARD and census `band320-rows-exact`, cost -1.0 % Qwen4 / +1.2 % STEW675 / -4.4 % gfx1151, BF16-vs-Q8_0 table reconciled; `RESOLUTION-A2.md`); A5 RESOLVED at r569 (exact F32 seqpar gather wire default ON, bit-identical to `LLAMA_SEQPAR=0` across the A5 matrix 0.000000 / 99.990-100.000 %; Qwen4 shared-expert F32 gate fixed with the `ggml_mul_mat_set_full_tokens` full-batch MMB dispatch hint; `LLAMA_SEQPAR_GATHER_BF16=1` kept as opt-in lossy A/B arm; gate-seqpar re-cut PASS, canonical 0.000017 / 99.922 %, validate-set PASS, released as `v20-c4b6890f8-r569` (tag on `f7469e21`, derived tip `617e05cec`, tree `416d7fdd…`, fork refreshed, issue #558 closed) — `archive/work/correctness-audit-2026-12-15/RESOLUTION-A5.md` / `benchmarks/2026-12-19-seqpar-f32-exact.md`); A6 RESOLVED at r568 (exact-order GSU1 + GSU3 BF16 dense MMB kernels in block 0006 + block 0000 load-time stderr hint, pinned KLD 0.000000 / 99.992 % PASS with candidate .kld byte-identical to the pinned stock base, hipBLASLt-on 0.000000 / 100.000 %, legacy arm reproduces 0.011824 / 96.638 %, greedy all arms `638 chars sha=9bd5ee1fc23e`, width probe PASS maxdiff 0, canonical gate 0.000017 / 99.922 %, remotes A8 -0.000005 / 100.000 % and greedy unchanged, exact prefill 2537.4 t/s vs stock 2145.1 (+18.3 %) / old WMMA 3109.6 (-18.4 %); WMMA/dot2 near-exact arms FAIL ~0.013 and were removed; the hint fires by default in llama-cli/perplexity/server on the pinned Flash-Next point, is silent on every negative arm and gfx11, and changes no arithmetic (pinned 0.000000 / 99.992 %, canonical 0.000017 / 99.922 %); final tree 22c63e23 / tip 2601c33a0 / release.json v20-c4b6890f8-r568, validate-set PASS, tagged and pushed — see `RESOLUTION-A6.md` / `benchmarks/2026-12-19-mmb-bf16-exact-order.md`); r567 container verify at 03:52 FAILED 3/6 (r567 tags missing, worker inspection/retry needed); §6 recommendations outstanding — §474 |
| **483** | D403 follow-up: op-level A/B measurement of upstream `79513e8fb` attention-output-gate strided-view hunk on qwen4exp (delivery graph kept) | measurement / correctness policy | **OPEN** — delivery graph (`ggml_cont_2d` gate + 2-D mul) remains the default per D403; the op-level A/B of the upstream hunk is still owed — §483 |
| **484** | D407: upstream `9eb67f8fe` sparse-tile FA enablement on RDNA3/4 and CDNA1 vs the delivery GCN-only r401/D109 invariant | upstream rebase / decision | **OPEN** — delivery keeps the GCN-only compile-time gates; op-level/FA-matrix measurement and maintainer decision on whether to change the invariant are still open — §484 |
| **485** | `gate-ffn-even-split` 2-device Flash-Next reference anchors went stale on the `6a72ead81` base (`bb750d655dde`/`f9165b1a6bb7` vs recorded `26b5705fa653`/`499b43e3d185`) | gate policy / anchors | **OPEN** — mechanism, four spellings, inertness and refusal/discovery PASS; the two text anchors need a documented re-record (or confirmation that the move is the expected rebase re-baseline, not an arithmetic regression) — §485 |
| **486** | `gate-loop-layer-split` section B positive control: `LLAMA_LAYER_WEIGHTS=0` printed no cross-device FA warning on the new base while placement bytes/`-ngl`/`-ts`/text PASS | gate policy / positive control | **OPEN** — either the fused-op probe warning path changed on `6a72ead81` or the control needs updating; placement and text assertions are green — §486 |
| **487** | `gate-spec-draft-window` logs a benign `failed to find a memory slot for batch of size 2048` warning in both arms while all 6 text, multimodal ring and auto-policy checks PASS | gate policy / genuine investigation | **OPEN** — determine whether the warning is harmless retry noise or a scheduler regression, then narrow the hard grep oracle or fix scheduling — §487 |
| **488** | `gate-park-idle-slots` `E != E1` failure (pinned `ROCBLAS_USE_HIPBLASLT=0` + `MOE_EXPERT_HEATMAP=load`) | gate policy / pre-existing failure | **OPEN** — A–D, park/unpark tracing and post-concurrency compaction PASS; the solo-prefix continuation check fails on this box and reproduces on r578; accept as a documented limitation or investigate the concurrent-prefix/solo-compaction oracle — §488 |
| **489** | `gate-moe-promise` `fault` arm intermittent HIP capture abort (exit 134, `operation failed due to a previous error during capture`) | genuine reliability / gate policy | **OPEN** — `seq` arm PASS (`broken=0 repaired=0 stale=2304`, text identical); the `MOE_EXPERT_TAKEOVER_FAULT=1` repair fill intermittently aborts on this box (INVARIANTS r562 item 4, TODO #386 class); localise or make the fault arm robust — §489 |
| **490** | `gate-moe-cache-cli` F control SKIP (exit 3): no pre-fix `llama-cli` binary at `~/.cache/rdna-boosts/pre-fix-r506/llama-cli` | gate prerequisite / accepted limitation | **OPEN** — A–E PASS; F cannot prove non-vacuity without the pre-fix binary; provision the control at the pinned path or record as an accepted environment limitation — §490 |
| **491** | gfx1151 default `test-recurrent-state-depth` (with the #589 + #576 test tree) has 7 failures from the reference-band width1↔2 kernel switch: `n_rs_seq=1..7`, `rollback=n_rs_seq`, max diff ~0.149–0.164 | test reference-band / gate policy | **OPEN** — `LLAMA_TEST_RS_EXACT_BAND=all` PASS (0 failures) on gfx1151 and default PASS (0) on gfx1100; gfx1151 default `n_rs_seq=1..7 rollback=n_rs_seq` failures are unchanged pre/post the FA block `0000` diagonal-path fix and are not the FA bug; decide whether to extend the #589 reference-band width table per arch/model (or use `all` on gfx1151) before promoting #589 — §491 |
| **492** | discussion #600: HIGH-SPEED.md overstates the one-liner on mixed-architecture `-sm tensor` splits (`GGML_CUDA_ALLREDUCE=q8ce` is unavailable there) and omits the small-ubatch/accuracy caveats | docs / HIGH-SPEED contract | **OPEN** — the mixed path serves `multi-ar`/`mixedce`, not `q8ce`; the reporter's RDNA3+RDNA4 `-sm tensor` runs therefore had no q8ce; also document that the one-liner can regress at `-ub 256` and that lossy cost reaches 2.39x plain KLD on RDNA4 single-card — §492 |
| **493** | HIGH-SPEED one-liner small-ubatch regressions on RDNA4 dense lossy arms (`-ub 256`, especially Q8_0 single-card `-24.9 %`; I8-over-FP8 precedence and the 128-token admission floor) | performance / opt-in tuning | **OPEN** — large-ubatch recovery is confirmed (Qwen4 tensor ub2048 +12.4 %, Glimmer layer ub2048 +9.4 %), but at ub256 HIGH-SPEED is median -2.9 % (min -14.4 %) and -24.9 % on single-card gfx1201 Q8_0; investigate arm admission/precedence/tuning or document `-ub >= 512` as the intended regime — §493 |
| **494** | discussion #600: attribute and close the r512→r584 default prefill regression (Glimmer layer ub2048 -17.15 %, Qwen4-35B -12.5 % while upstream +9.9 %) | performance / exactness cost / report response | **OPEN** — likely the r555–r569 exactness replacements (A4 exact routed -3.5/-3.8 %, A6 exact BF16 dense -18.4 % pinned, A5 exact F32 seqpar wire ~4-7 % below lossy BF16) plus upstream rebase (-6.3 % on the Glimmer point); reproduce on the maintained tree, confirm the attribution, check for any remaining exact-path recovery beyond `wip/seqpar-gather-overlap/`, and answer discussion #600 — §494 |
| **495** | evaluate a lossy 8-bit wire for mixed-architecture all-reduce (`q8ce` equivalent for the `mixedce`/`multi-ar` mixed path) or record it as an accepted limitation | feature decision / mixed-arch all-reduce | **OPEN** — reporter suggested enabling q8ce on multi-arch all-reduce; the mixed domain currently runs `multi-ar` or `mixedce` with bf16 (or `GGML_CUDA_AR_MIXED_CE_WIRE=fp32`), and `GGML_CUDA_ALLREDUCE` arms are refused there; measure a q8 wire with a cost-record gate or decide not to, and keep ENVIRONMENT/DIAGNOSTIC/HIGH-SPEED consistent — §495 |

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

---

### 474. Correctness-divergence audit follow-up (campaign `archive/work/correctness-audit-2026-12-15/`)

**What it is.**  The forward-looking half of the two correctness-divergence audits: the original audit at r527
(`archive/work/correctness-audit-2026-12-15/AUDIT.md`) and the re-audit at r542 (`AUDIT-r542.md`).  The r528-r542 period
fixed several live default-on divergences (r531 few-row WMMA removal, r537 Q8_1 block-sum correction,
r530/r532/r533 RDNA4 exact dense paths, r536 exact gatemix and the r538/r540/r541/r542 correctness fixes), but
left the original Tier A items and every policy recommendation open, and added one new default-on finding.

**What remains open (after r568, tree `22c63e23e9cc4595624eac1f8581c36ef3354720`).**

* **A2 is RESOLVED at r567** — `LLAMA_FUSED_HC_MIX` (Q8_0-up fused hc mixer) now replays the unfused chain bit for
  bit and stays default ON (`LLAMA_FUSED_HC_MIX=0` chain fallback); Qwen4 UD-Q4_K_XL in-domain ub8 layer/tensor and
  Flash-Next STEW675 lowrank-320 0.000000 / 100.000 %, gfx1100/gfx1151 0.000000 / 100.000 %, greedy identical,
  `mix_op` HARD in `gate-hc-fusions.sh` for exact Q8_0/Q6_K classes, BF16-vs-Q8_0 record contradiction reconciled;
  cost -1.0 % Qwen4 / +1.2 % STEW675 / -4.4 % gfx1151.  Record: `archive/work/correctness-audit-2026-12-15/RESOLUTION-A2.md`.

* **A5 is RESOLVED at r569 (2026-12-19; released as `v20-c4b6890f8-r569`; campaign archived to `archive/work/correctness-audit-2026-12-15/`)** — `LLAMA_SEQPAR`'s
  shipped gather wire is now the **exact F32 wire** (default ON, bit-identical to `LLAMA_SEQPAR=0`: 0.000000 /
  99.990-100.000 % across the Flash-Next ub512..4096 / 3-device / `LLAMA_SEQPAR_RS=0` / relaxed-tensor / ce /
  model matrix and the Qwen4-35B-A3B UD-Q4_K_XL / UD-IQ4_XS / Q8_0 points), with the old bf16 wire kept as the
  opt-in lossy A/B arm (`LLAMA_SEQPAR_GATHER_BF16=1`, round-only control `GGML_SEQPAR_GATHER_ROUND=1`).  The
  matrix found a Qwen4 divergence (0.020393 / 94.608 % at ub512) caused by the F32 shared-expert gate crossing
  the MMB `min_t` token-count floor on the token-split local slice; fixed by `ggml_mul_mat_set_full_tokens`
  (block `0000`) read by `ggml_cuda_mmb_supported_mm` (block `0006`) and marked in `build_layer_ffn` (block
  `0012`).  Per-site BF16 wire was explored and declined (attention 0.012924, FFN 0.012326, both 0.012732 KLD).
  Performance (interleaved): F32 default +8.8-9.0 % over OFF on 2 devices, +4.3-5.4 % on 3, 4.1-4.8 % / 7.1-7.3 %
  below bf16; batched-bench prefill +5.4/11.0/11.4 % with decode flat.  The remaining ~4 % is PCIe link bytes —
  new campaign `wip/seqpar-gather-overlap/` (overlap; structural byte ideas documented there; PEER trade
  declined per r165, no xGMI/NVLink).  Gates: `gate-seqpar.sh` re-cut PASS, canonical `gate-prefill-logits.sh`
  0.000017 / 99.922 % PASS, whole-set build rc 0, `validate-set.sh` PASS (tree
  `416d7fddd6d26a52b2faab1138f8a5f9c68ac614`, derived tip `617e05cec`), rung 0, closure 0, syntax 66, shlib 16/16,
  gen-docs OK, GPU journal clean.  Record: `RESOLUTION-A5.md`, `benchmarks/2026-12-19-seqpar-f32-exact.md`,
  `INVARIANTS.md` r569.
* **A6 is RESOLVED at r568** — the RDNA4 pinned-mode BF16 dense MMB path
  (`GGML_CUDA_MMB_BF16_DENSE` / `TINY_BF16_XH`) now uses exact-order FP32-FMA kernels in block `0006`
  (`mmb.cu` only): `mmb_bf16_exact_kernel` replays the measured `MT64x32x8_SE_AMAS2...GSU1` order (64x128 8x8
  128-thread large tile / 64x64 4x4 256-thread small-grid tile) and `mmb_bf16_exact_gsu3_kernel` replays
  `MT128x32x16_SE...GSU3` + `PostGSU3`; the measured boundary is `M>64` or `M==64&&T<128` or `K<768` -> GSU1,
  `M<=64&&K>=768` -> GSU3, `T<=64` declined to stock.  Pinned default vs pinned stock base **0.000000 / 99.992 %
  PASS** with the candidate `.kld` byte-identical to the base (stock-vs-stock identical; 99.992 % is the gate's
  uint16 base top-tie artifact), hipBLASLt-on **0.000000 / 100.000 %**, legacy arm (`BF16_LEGACY=1`) reproduces
  0.011824 / 96.638 % with `TINY_M_BF16`/`TINY_BF16_XH` live, census 0/160/0, greedy all arms `638 chars
  sha=9bd5ee1fc23e`, width probe PASS maxdiff 0 with stock hashes, `MUL_MAT` 3070/3071, canonical 0.000017 /
  99.922 %, remotes A8 -0.000005 / 100.000 % with greedy `922 29c25dbc361b` / `1026 4166b4906a48`, exact prefill
  2537.4 t/s vs stock 2145.1 (+18.3 %) / old WMMA 3109.6 (-18.4 %); WMMA/dot2 near-exact arms failed ~0.013 and
  were removed (`A6-exact-opt-wip.patch` is the record).  The r568 follow-up adds a block-`0000` load-time
  `warn:` hint on stderr for the `GGML_CUDA_MMB_BF16_LEGACY=1` trade-off: present by default in
  `llama-cli`/`llama-perplexity`/`llama-server` and on a 2-device `-sm tensor` Meta setup, silent with hipBLASLt
  on/unset, `BF16_DENSE=0`, `BF16_LEGACY=0|1`, `GGML_CUDA_MMB=0`, `GGML_CUDA_MMB_BF16W=0`, `-ngl 0`, on
  Qwen3.5-4B Q8_0 and on gfx1100/gfx1151; no arithmetic change (final tree pinned 0.000000 / 99.992 %, canonical
  0.000017 / 99.922 %, greedy local `638 9bd5ee1fc23e` / remote `922 29c25dbc361b` / `1026 4166b4906a48`).
  Final `patches/` and `release.json` regenerated as `v20-c4b6890f8-r568` (tree `22c63e23...`, tip
  `2601c33a0`, validate-set PASS), tagged and pushed.  Record:
  `archive/work/correctness-audit-2026-12-15/RESOLUTION-A6.md`, `A6-CHECKPOINT.md`,
  `benchmarks/2026-12-19-mmb-bf16-exact-order.md`, `INVARIANTS.md` r568, `WORKLOG.md` 261219.005.
* **A3 is RESOLVED at r566** — `LLAMA_FUSED_DSV4_HC_PRE` / `_POST` (and the `DSV4_HC_POST -> RMS_NORM -> MUL` fused
  kernel) now use explicit RN mul/add and the chain's non-contracted collapse; Qwen4 UD-Q4_K_XL and UD-IQ4_XS
  in-domain layer/tensor default, PRE-only, POST-only and `GGML_CUDA_HC_POST_RMS=0` all read 0.000000 / 100.000 %
  against their chain bases; Flash-Next IQ4_NL PROJFIX 10-/40-chunk and BF16-hc GSQ-IQ3_XXS 10-chunk all
  0.000000 / 100.000 %; `dsv4_pre_op`/`dsv4_post_op` are HARD arms in `gate-hc-fusions.sh` (PASS on tensor and
  layer, post+rms census non-vacuous); greedy 256 identical default vs chain on those classes/splits; exactness
  cost within noise.  The opt-in HC16 producer-slot arm (`GGML_CUDA_MMB_HC16=1`, 0.015575 / 95.259 %) remains a
  separate numerics arm and stays off by default.  Record: `archive/work/correctness-audit-2026-12-15/RESOLUTION-A3.md`,
  `benchmarks/2026-12-18-dsv4-hc-pre-post-exact.md`, `INVARIANTS.md` r566.
* **A1 is RESOLVED at r564** — the fused Q6_K hc mixer (`LLAMA_HC_MIX_Q6K`) is now bit-identical to the unfused chain
  and stays default ON (`=0` kill-switch); default vs chain and `=0` vs chain both 0.000000 / 100.000 % on
  gfx1201/gfx1100/gfx1151, greedy 256-token text identical, width probe maxdiff 0, `gate-hc-fusions.sh` PASS with
  non-vacuous census, tg128 +44.8/+28.8/+5.8 % vs `=0`.  Record:
  `archive/work/correctness-audit-2026-12-15/RESOLUTION-A1.md`, `benchmarks/2026-12-18-hc-mix-q6k-exact.md`,
  `INVARIANTS.md` r564.
* **A7 is RESOLVED at r558** — on RDNA3/RDNA3_5 the routed MMB path now serves only exact per-32
  `Q8_1 x IQ4_NL/IQ4_XS` INT8-WMMA GEMM and fused `gate+up+SwiGLU` kernels; other routed types stand down to
  stock MMQ.  On gfx1151 the r557 default read 0.017507 / 97.764 %, r558/r559 default reads -0.000004 / 100.000 %
  vs `GGML_CUDA_MMB_ROUTED=0`, `MUL_MAT_ID` 1617/1617, and prefill is +12.7/+12.9/+13.1 % over the stock
  fallback (+2.6/-0.2/+0.2 % vs r557 default, pp2048 parity); at r559 the default extends to gfx1100
  (gate -0.000004 / 100.000 %, pp2048/4096 +7.2/+7.5 % vs stock).  Record:
  `archive/work/correctness-audit-2026-12-15/RESOLUTION-A7.md`, `benchmarks/2026-12-18-rdna3-mmb-exact-routed.md`,
  `archive/work/rdna3-mmb-exact-routed/`, `INVARIANTS.md` r558.
* **A4 is RESOLVED at r565** — exact INT8-WMMA k-quant routed-expert path (Q4_K / Q5_K / Q6_K) default ON, with the
  exact `quantize_mmq_q8_1` quantization and MMQ accumulation order, J=32/J=64 non-GLU tiles and fused
  gate+up+SwiGLU.  Confident Qwen4 UD-Q4_K_XL and all-Q6_K Qwen3.6 points read 0.000000 / 100.000 % vs the exact
  chain; the old divergent f16 arm stays opt-in (`GGML_CUDA_MOE_KQ_F16=1`) and still reproduces 0.007674 / 97.434 %;
  `GGML_CUDA_DISABLE_MOE_KQ_GEMM=1` restores stock routed MMQ.  Measured +5.3 % / +4.9 % pp512/pp2048 over the r564
  exact chain and -3.5 % / -3.8 % below the old f16 opt-in (decode flat); the r555 opt-in revert was a holding
  action and is superseded.  Record: `archive/work/correctness-audit-2026-12-15/RESOLUTION-A4-EXACT.md` (and the r555
  history in `RESOLUTION-A4.md`), `benchmarks/2026-12-18-moe-kq-f16-exact-default.md`, `INVARIANTS.md` r565.
* **A8 is RESOLVED at r556** — the non-RDNA4 generic BF16 MMB dense path was default-on and measured FAIL on
  both gfx1100 and gfx1151 (Q5_0 0.015982 / 96.848 %; Q6_K residual 0.002015 / 97.923 %; IQ3_S same class).
  It is now opt-in (`GGML_CUDA_MMB_DENSE=1` restores the pre-S10 path): default vs same-tree `MMB=0` is
  -0.000005 / 100.000 % PASS on both boxes and the opt-in arm preserves 0.015982 / 96.848 %; perf cost
  recorded.  Record: `archive/work/correctness-audit-2026-12-15/RESOLUTION-A8.md`,
  `benchmarks/2026-12-18-rdna3-mmb-bf16-dense-default-off.md`, `archive/work/rdna3-mmb-bf16-precision/`,
  `INVARIANTS.md` r556.  **Option B landed at r557**: the exact per-32 `Q8_1 x INT8-WMMA` dense path is
  default ON on gfx1100/gfx1151 for Q5_0/Q8_0/IQ4_NL/IQ3_S (gfx11 16-byte WMMA fragment), default vs `MMB=0`
  is -0.000005 / 100.000 % PASS on both, the old BF16 tile stays opt-in under `GGML_CUDA_MMB_DENSE=1` with its
  0.015982 / 96.848 % cost, and prefill beats both r556 default and the old BF16 path on both boxes; the
  routed MMB skipped-slot zeroing was fixed in the same block 0006 amendment.  Record:
  `archive/work/rdna3-mmb-exact-dense/`, `benchmarks/2026-12-18-rdna3-mmb-exact-dense.md`, `INVARIANTS.md` r557.
* **Record contradictions (§5 of both audits)** — the DSV4 pre/post table is reconciled by class/point/arm at
  r566 (`benchmarks/2026-12-18-dsv4-hc-pre-post-exact.md` §2); the Q8_0 fused mixer (0.0226 / 93.9 % on
  UD-Q4_K_XL at ub 8, Q8_0-up class) vs the BF16-hc 0.000000 / 100 % inject reading is reconciled and its Q8_0-up
  arm is now exact at r567 (`benchmarks/2026-12-19-hc-mix-q8-exact.md` §1); the `q8ce` "below the 98.0 % floor" sentence
  against 98.196 -> 98.549 %; `TINY_BF16_XH` default-on vs `HC16` default-off; `MOE_KQ_F16`'s RDNA4-only reach
  in its table row.  (The `MOE_KQ_F16` hunk-purity-vs-flip contradiction is resolved by r555.)
* **§6 recommendations not implemented** — no explicit default-on numeric policy, no Tier A triage for the
  remaining items, no gate instrumentation requiring a default-on over-limit mechanism to name its exception.

**Next actions.**  (1) A6 is signed off and released as `v20-c4b6890f8-r568` (exact-order GSU1+GSU3 plus the
block-`0000` load-time hint; `RESOLUTION-A6.md`); **A5 is resolved at r569 (local tree ready for maintainer
sign-off)** — exact F32 seqpar gather wire default ON, bit-identical to `LLAMA_SEQPAR=0` across the matrix,
Qwen4 shared-expert full-token MMB dispatch hint, BF16 wire opt-in only (`RESOLUTION-A5.md`,
`benchmarks/2026-12-19-seqpar-f32-exact.md`, `A5-final-261219.log`); the r568 container images were verified 6/6
after the tag (261219.006; r567's watcher attempt 2 also succeeded at 05:03:44 and closed issue #570); keep #558
open until A5 is released.  (2) Write the default-on numeric policy and
resolve the r536 `BF16 never default-on` arch scoping.  (3) Reconcile the remaining record contradictions (§5)
and `MOE_KQ_F16`'s reach row.  (4) Add the evidence-instrumentation check from recommendation 4.  (5) Decide
whether the documented issue-#538 `--kv-unified` prefix placement residual remains accepted, and close the
cross-arch validation gaps on r542 (gfx1100/gfx1151 not run for r541/r542; r536 generalized gatemix validated on
two models).

**Acceptance / re-entry.**  Each Tier A item has a recorded decision in the owning doc and the default/exception
matches it; A8 is fixed or explicitly accepted on both gfx11 boxes with measurements; the §5 contradictions are
reconciled in one table per item; and the policy plus instrumentation exist and are cited by the next audit.

**Record.**  `archive/work/correctness-audit-2026-12-15/AUDIT.md` (r527), `AUDIT-r542.md` (r542), `README.md`, `A6-CHECKPOINT.md`,
`RESOLUTION-A1.md` (r564), `RESOLUTION-A3.md` (r566), `RESOLUTION-A4.md` (r555 holding), `RESOLUTION-A4-EXACT.md` (r565), `RESOLUTION-A6.md` (r568), `RESOLUTION-A8.md` (r556); `benchmarks/2026-12-19-mmb-bf16-exact-order.md`; `archive/work/rdna3-mmb-bf16-precision/README.md`;
`WORKLOG.md` 261215.001-.034, 261218.006, 261218.008, 261218.010-.011, 261218.031;
`benchmarks/2026-12-18-moe-kq-f16-default-revert.md`, `benchmarks/2026-12-18-moe-kq-f16-exact-default.md`,
`benchmarks/2026-12-18-dsv4-hc-pre-post-exact.md`,
`benchmarks/2026-12-18-rdna3-mmb-bf16-dense-default-off.md`, `benchmarks/2026-12-18-rdna3-mmb-exact-dense.md`.

### 483. D403 follow-up — op-level A/B of upstream `79513e8fb` attention-output-gate strided-view hunk on qwen4exp

**What the row is.** D403 keeps the delivery's `qwen4exp.cpp` graph as the default: the upstream `79513e8fb` /
`b1a7b2a9a` attention-output-gate change (apply `sigmoid(gate)` to the strided view, drop the `cont`) is carried
for upstream-owned architectures but is **not** adopted in `qwen4exp.cpp`.  The op-level A/B measurement of that
hunk on qwen4exp was owed at HOP-9 and remained owed through HOP-11/12/13 and the r579 release.

**Evidence / status.** `archive/work/upstream-rebase-261220/DECISIONS.md` D403 (HOP-9, HOP-11, HOP-12/13 outcomes);
`archive/work/upstream-rebase-261220/LEDGER.md` HOP-9 item #116.  qwen4exp MTP target text stays `21760620d4ab`; no
delivery arm or knob was removed.

**Next action.** Build an A/B that swaps only the qwen4exp attention-output-gate hunk (strided view, no `cont`)
against the delivery graph and measure it op-level (`test-backend-ops` / kernel census) and with the prefill-logit
KLD point, before deciding whether to adopt.  **Re-entry:** a qwen4exp graph change that touches the attention
output gate, or the maintainer asking for the measurement.

**Record.** `DECISIONS.md` D403; `TODO.md` #483; r579 worklog entry (261221.001).

### 484. D407 — upstream `9eb67f8fe` sparse-tile FA enablement on RDNA3/4 and CDNA1 vs the delivery GCN-only invariant

**What the row is.** Upstream `9eb67f8fe` (HOP-8, #101) optimises the sparse-tile masking kernel and adds a HIP
sparse-tile dispatch heuristic for RDNA3/4 and CDNA1, including removing the GCN-only guard in the kernel body.
The delivery invariant r401/D109 deliberately compiles the sparse-tile arm out of RDNA builds (GCN-only
compile-time gates; no `..._tile_shall_use_sparse` symbol in RDNA `.so`).  HOP-8 wrapped upstream's new dispatch
in the same `defined(GGML_USE_HIP) && defined(GCN)` guard and carried the shared mask-kernel/MMA improvements.

**Evidence / status.** `INVARIANTS.md` r401/D109; `archive/work/upstream-rebase-261220/DECISIONS.md` D407 (still OPEN);
HOP-8 outcome in `LEDGER.md`.  No maintainer decision or measurement has funded the RDNA/CDNA sparse-tile path.

**Next action.** The maintainer decides whether to fund an op-level/FA-matrix measurement of upstream's
RDNA3/4/CDNA sparse-tile path; if it wins, change the GCN-only invariant with the measurement recorded.  Until
then the existing GCN-only invariant is the deliverable default.  **Re-entry:** a maintainer decision on D407, or
an upstream change that alters the sparse-tile guards.

**Record.** `DECISIONS.md` D407; `TODO.md` #484; r579 worklog entry (261221.001).

### 485. `gate-ffn-even-split` reference anchors went stale on the `6a72ead81` base

**What the row is.** `scripts/gate-ffn-even-split.sh` checks the default and `-of tp-ffn-even` 2-device
Flash-Next host-expert greedy text against recorded anchors `26b5705fa653` and `499b43e3d185` (r485).  On
final tree `075df07d` the gate's mechanism, four switch spellings, refusal/discovery and 3-device inertness arms
all PASS, but the default arm reads `bb750d655dde` and the opt-in arm `f9165b1a6bb7`.  The gate's own header says
a deliberate change to the 2-device Flash-Next text owes a re-record here; the `6a72ead81` re-base moved the
text (or the multi-add fusion alias fix changed a previously racy in-place fusion path), so the anchors are
stale.  The r579 release recorded the gate as REPORTED rather than updating it.

**Evidence.** `WORKLOG.md` 261221.001; `~/.cache/rdna-boosts/evidence/075df07d.../gate-ffn-even-split.json`;
`scripts/gate-ffn-even-split.sh`; `MANIFESTS.md` gate 37.

**Next action.** Re-derive the two hashes on the final tree with the pins (`MOE_EXPERT_HEATMAP=load`,
`ROCBLAS_USE_HIPBLASLT=0`), confirm the move is the expected re-base re-baseline (compare against the pre-fix
tree or confirm the alias fix path is the only change), update `EXPECT_DEFAULT` / `EXPECT_TAG` in the gate with a
dated record, and re-run the gate.  **Re-entry:** any change to `get_split_granularity`'s FFN branch, the
`-of` handler, or the 2-device Flash-Next text.

**Record.** `TODO.md` #485; r579 gate evidence (REPORTED).

### 486. `gate-loop-layer-split` section B positive control has no cross-device FA warning on the new base

**What the row is.** `scripts/gate-loop-layer-split.sh` on Inkling-2-Mini Q8_0 (two devices `-sm layer`) checks
(A) every repeated-layer cache slot sits on its weights' device and the smaller card carries >= 25 % of the
larger card's bytes, (B) the fused-op probe prints no cross-device Flash-Attention warning on the fixed arm and
at least one warning on the `LLAMA_LAYER_WEIGHTS=0` kill-switch control, (C) `-ngl`/`-ts` count weight layers,
(D) the two placements read one text, (E) GPU journal clean.  On final tree `075df07d` sections A (87 % vs 1 %
bytes), C (`offloaded 13/25`, partition match), D (identical text), and E PASS; section B's fixed arm reports
Flash Attention enabled with 0 warnings, but the kill-switch arm also reports 0 warnings, failing only the
non-vacuity control.  The r579 release recorded it as REPORTED.

**Evidence.** `WORKLOG.md` 261221.001; `/tmp/tmp.RFLFq3mQcZ` logs (gate run); `MANIFESTS.md` gate 55;
`INVARIANTS.md` r427.

**Next action.** Determine why the `LLAMA_LAYER_WEIGHTS=0` placement no longer reaches the cross-device FA probe
warning on `6a72ead81` (compare `resolve_fused_ops`/`dev_layer` probe behavior and the warning condition in
`src/llama-context.cpp` against r578), then either update the positive-control oracle to a reachable mechanism or
fix the probe so the control is non-vacuous.  **Re-entry:** a change to the repeated-layer layer split, the
fused-op probe, or the FA device resolution warning.

**Record.** `TODO.md` #486; r579 gate evidence (REPORTED).

### 487. `gate-spec-draft-window` logs `failed to find a memory slot for batch of size 2048` while all checks pass

**What the row is.** On final tree `075df07d`, `scripts/gate-spec-draft-window.sh` PASSes all 6 `win == win0`
text arms, the multimodal ring fallback, the auto-policy/startup arms, the per-sequence cache sizing and the GPU
journal, but its hard log grep (`failed to find a memory slot`) fires in both `win` and `win0` target logs
(`batch of size 2048`).  The requests all answered successfully (`steps.json` has `error: null`), so the line is
currently either a harmless slot-placement retry warning or an unreported scheduler issue; the gate treats it as
a hard failure, making the gate RED despite green functional checks.  The r579 release recorded it as REPORTED.

**Evidence.** `WORKLOG.md` 261221.001; `/tmp/tmp.tbXQyZTm0k/{win,win0}/log.txt`; `MANIFESTS.md` gate 17;
`INVARIANTS.md` r200/r218/r246.

**Next action.** Reproduce the warning with `-lv 4`/`GGML_SCHED_DEBUG` on the 2-slot unified-cache shape, identify
which context/slot attempt logs it and whether a fallback succeeds, then either fix the scheduler path (or
suppress an expected retry line) or narrow the gate's hard oracle while keeping the text/ring/acceptance checks.
**Re-entry:** any change to `gate-spec-draft-window`, `--spec-draft-kv-window`, or unified-KV slot placement.

**Record.** `TODO.md` #487; r579 gate evidence (REPORTED).

### 488. `gate-park-idle-slots` `E != E1` pre-existing failure on the pinned host-expert shape

**What the row is.** `scripts/gate-park-idle-slots.sh` (pinned `ROCBLAS_USE_HIPBLASLT=0`,
`MOE_EXPERT_HEATMAP=load`) on Flash-Next 3-GPU tensor/traces 8 park/6 unpark moves, passes A–D park == lazyoff,
and traces post-concurrency solo compaction, but fails the `E != E1` check (compaction changed the cached prefix
continuation).  The same failure reproduces on the r578 baseline `fe15904dd` and HOP-4 with the same pin, so it
is pre-existing on this box and not a r579 regression.  The r579 release recorded it as REPORTED.

**Evidence.** `WORKLOG.md` 261221.001; `archive/work/upstream-rebase-261220/LEDGER.md` HOP-5/HOP-10 notes; `INVARIANTS.md`
r427/park notes; `MANIFESTS.md` gate 8/57.

**Next action.** Decide whether this is an accepted limitation for this box or an oracle defect: reproduce with
the concurrent pair trace and inspect whether compaction legitimately changes the cached-prefix continuation or
whether the reference should be `E == lazyoff` / a spread-aware basin comparison; update the gate's criterion or
record an accepted limitation with its re-entry condition.  **Re-entry:** any change to idle-slot parking,
solo compaction, or the unified-KV cell placement.

**Record.** `TODO.md` #488; r579 gate evidence (REPORTED).

### 489. `gate-moe-promise` `fault` arm intermittent HIP capture abort

**What the row is.** `scripts/gate-moe-promise.sh` `seq` arm PASSes on final tree `075df07d` (`no repair line`,
`broken=0 repaired=0 stale=2304`, S1/S2 identical), but the `fault` arm (`MOE_EXPERT_TAKEOVER_FAULT=1` on an
identity arena, 0,1,2 `-sm layer -lme 8`) exits 134 with a HIP capture error
(`operation failed due to a previous error during capture` / `ggml_cuda_kernel_launch`).  `INVARIANTS.md` r562
item 4 records the same failure as pre-existing intermittency (the same command fails with the PR #543 changes
reverted; the `seq` arm and all other release gates pass), and it belongs to the `TODO #386` class (that handle
is closed/no longer an open TODO row).  The r579 release recorded it as REPORTED.

**Evidence.** `WORKLOG.md` 261221.001; `/tmp/tmp.aRJQlur1Kv/fault/log.txt`;
`INVARIANTS.md` r562 item 4; `MANIFESTS.md` gate 34.

**Next action.** Reproduce under `GGML_CUDA_DISABLE_GRAPHS=1` and/or with the capture path simplified to
localise whether this is a graph-capture event/lifetime bug in the fault fill or an expected unsupported capture
sequence; make the gate's fault arm deterministic (or add a graph-off fallback if the capture shape is the flake)
while preserving the `broken=repaired` byte-for-byte repair assertion.  **Re-entry:** any change to the MoE
take-over promise, `moe_cache_repair_copy`, or the capture/fault hooks.

**Record.** `TODO.md` #489; r579 gate evidence (REPORTED); `INVARIANTS.md` r562 item 4.

### 490. `gate-moe-cache-cli` F pre-fix control SKIP (no `pre-fix-r506` binary)

**What the row is.** `scripts/gate-moe-cache-cli.sh` A–E PASS on final tree `075df07d` (parse-time translation
notices, `--moe-cache-mib` division on 1/3/2 devices, explicit env precedence, `--moe-cache-cpu-share` ignored
with the named `GGML_OP_OFFLOAD_MIN_BATCH`, negative-id readback arms, and the fixed build's reporter shape), but
the F arm `control-neg` SKIPs with exit 3 because the pre-fix `llama-cli` binary is absent at
`~/.cache/rdna-boosts/pre-fix-r506/llama-cli`; the gate refuses to pass the negative control vacuously.  The
r579 release recorded it as REPORTED.

**Evidence.** `WORKLOG.md` 261221.001; `scripts/gate-moe-cache-cli.sh` F-arm; `MANIFESTS.md` gate 68;
`INVARIANTS.md` r507.

**Next action.** Provision the pinned pre-fix r506 `llama-cli` at the gate's expected path (or set `PREFIX_BIN`
where a saved control exists) and re-run the gate so `control-neg` proves the readback assert; alternatively
record the missing control as an accepted environment limitation with its re-entry condition.  **Re-entry:** any
change to the MoE-cache CLI translation, or availability of a pre-r507 binary.

**Record.** `TODO.md` #490; r579 gate evidence (REPORTED).


### 491. gfx1151 default `test-recurrent-state-depth` has 7 pre-existing reference-band failures (`n_rs_seq=1..7, rollback=n_rs_seq`)

**What the row is.**  With the combined PR #589 + #576 `test-recurrent-state-depth.cpp` test tree on gfx1151
(`halo`, Qwen3.8-27B UD-Q4_K_XL), the default reference-band setting (`LLAMA_TEST_RS_EXACT_BAND` unset = `8,32`)
fails 7 cases: `n_rs_seq=1..7` with `rollback=n_rs_seq`, max diff `0.148797..0.163889` (the verify-shape cases).
`LLAMA_TEST_RS_EXACT_BAND=all` reads 0 failures on gfx1151, and gfx1100 (`fingon`, 27B GSQ-RCO IQ3_S) default
reads 0.  These failures existed before the FA head-256 WMMA non-causality fix (unchanged pre/post it) and are
attributed to the #589 test's narrow-prefix reference crossing the width1↔2 kernel switch on that arch/model,
not to the FA block `0000` diagonal-path fix.

**Evidence.**  `WORKLOG.md` 261221.035; `wip/fa-rdna3-head256-noncausal/README.md`; `INVARIANTS.md` r588 item 3;
gfx1151 runs on `halo` (default 7 failures, `EXACT_BAND=all` 0) and gfx1100 runs on `fingon` (default 0).
`tests/test-recurrent-state-depth.cpp` top comment documents that the kernel-switch width table is per arch and
per weight type and that `all` is the arch-neutral same-width check.  PR #589 is still a WIP contribution, not
folded into `patches/`.

**Next action.**  Before promoting PR #589, decide whether to extend the per-arch/per-weight-type reference-band
table for gfx1151's Qwen3.8 27B shape (or have gfx1151 use `LLAMA_TEST_RS_EXACT_BAND=all` / record the switch
point) and document the arm; alternatively record the gfx1151 default as an accepted test-reference-band
limitation with its re-entry condition.  **Re-entry:** any change to the #589 same-width reference logic, the
MMVF/MMVQ width floors on gfx1151, or promotion of PR #589.

**Record.** `TODO.md` #491 (filed 2026-12-21 with maintainer approval); `WORKLOG.md` 261221.035/.036;
`wip/fa-rdna3-head256-noncausal/README.md`.


### 492. discussion #600: HIGH-SPEED.md mixed-architecture `q8ce` and caveat corrections

**What the row is.**  The r512→r584 multi-arch report (`discussions/600`, @kapitalmouse) found that the
`HIGH-SPEED.md` copy-paste one-liner is not fully effective on a mixed-architecture `-sm tensor` split and that
its trade-offs need to be stated more precisely.  The mixed-arch path in `patches/0016` (r454/r461) serves the
`multi-ar` module or `mixedce`, because `ce`/`q8ce`/`internal` launch kernels that do not exist for a foreign
architecture; a non-`auto` `GGML_CUDA_ALLREDUCE` value logs
`GGML_CUDA_ALLREDUCE=<arm> is not available for a split across backend libraries` and the mixed arm runs
instead.  `ENVIRONMENT.md` §6 and `DIAGNOSTIC.md` §46 already document the unavailability, but `HIGH-SPEED.md`
currently says only that the same line is "safe on every supported box" and that the multi-GPU arm is inert on a
single device; it does not say that `q8ce` is unavailable on a mixed-arch tensor split.

**Evidence (report, r584 / r512→r584).**  The reporter's mixed RDNA4 (RX 9070 XT, gfx1201) + RDNA3 (RX 7900 XTX,
gfx1100) runs used `-sm tensor`, so `q8ce` was a no-op there; the same report measured HIGH-SPEED correctness
cost at `0.92x–2.39x` plain KLD (the 2.39x is minicpm-2b on single-card gfx1201: 0.000954 → 0.002278, same-top-p
98.24 → 96.67 %), and its prefill table shows the one-liner is not uniformly positive at `-ub 256`.

**Next action (docs).**  Update `HIGH-SPEED.md` to state the mixed-architecture `-sm tensor` constraint (where
`GGML_CUDA_ALLREDUCE=q8ce` is unavailable and the mixed transport is `multi-ar`/`mixedce` with its own wire),
add the measured accuracy ratio/range and the ubatch caveat, and point to `ENVIRONMENT.md` §6 /
`DIAGNOSTIC.md` §46 for the mixed-arch arm table.  No delivery patch change is implied by this row.

**Record.**  `TODO.md` #492 (filed 2026-12-22 with maintainer approval); discussion #600; `WORKLOG.md`
261222.014; `patches/0016` (mixed-architecture comm domain); `ENVIRONMENT.md` §6; `DIAGNOSTIC.md` §46.

### 493. HIGH-SPEED one-liner small-ubatch regressions on RDNA4 dense lossy arms

**What the row is.**  In the report's prefill grid the HIGH-SPEED one-liner is a win at `-ub 512`/`2048` on most
model/split combinations, but at `-ub 256` it is negative overall (median `-2.92 %`, range `-14.44 %..+0.82 %`)
and worst on single-card gfx1201 Q8_0 (`minicpm-2b ROCm0 -ub 256`: 10981 → 8242 t/s, `-24.9 %`; `-ub 512` also
`-6.7 %`, while `-ub 2048` is `+14.5 %`).  Multi-GPU minicpm layer Q8_0 at ub256 is `-11.6 %`/`-14.4 %`.  The
`HIGH-SPEED.md` one-liner enables both `GGML_CUDA_MMB_FP8=1` and `GGML_CUDA_MMB_I8=1`; the document itself records
that I8 takes precedence over FP8 when both are set, and that FP8 is faster on Q8_0 / `UD-Q4_K_M`.  Both arms
admit from `T >= 128` (`GGML_CUDA_MMB_FP8_MIN_T` / `GGML_CUDA_MMB_I8_MIN_T`), so `-ub 256` launches them, and the
legacy BF16 dense arm (`GGML_CUDA_MMB_BF16_LEGACY=1`, RDNA4 + pinned `ROCBLAS_USE_HIPBLASLT=0`) is also in the
one-liner.  This row separates the tuning decision from the documentation correction in #492.

**Evidence.**  Discussion #600 appendix (r584 vs r584-hs grid, 104 rows: `-ub 256` highs and lows as above);
`ENVIRONMENT.md` §§10.2–10.4 (`MIN_T=128`, I8-over-FP8 precedence); `HIGH-SPEED.md` "RDNA4 dense note";
`benchmarks/2026-12-12-pr488-mmb-fp8.md` and `benchmarks/2026-12-13-pr497-mmb-i8.md` (large-ubatch cost/record
points; no `-ub 256` cost record yet).

**Next action.**  Reproduce on gfx1201 at `-ub 128/256/512/2048` with the one-liner parsed arm-by-arm (FP8 only,
I8 only, both, BF16 legacy, and the `q8_0` model shape) to identify which arm causes the small-ubatch loss, then
either adjust admission/precedence or tuning (with its cost-record gate) or document the intended `-ub >= 512`
regime and the arm-precedence workaround in `HIGH-SPEED.md`.  **Re-entry:** any change to `MMB_FP8`/`MMB_I8`
admission or precedence, or to the HIGH-SPEED guidance.

**Record.**  `TODO.md` #493 (filed 2026-12-22 with maintainer approval); discussion #600; `HIGH-SPEED.md`;
`ENVIRONMENT.md` §§10.2–10.4; `WORKLOG.md` 261222.014.

### 494. discussion #600: attribute and close the r512→r584 default prefill regression

**What the row is.**  The report measures two large fork-vs-fork prefill drops from r512 to r584:
Glimmer `pp2048 -ub 2048 -sm layer`: 1662.49 → 1377.36 t/s (`-17.15 %`; upstream itself 1327.53 → 1306.72,
`-6.3 %`; HIGH-SPEED reaches 1607, `+12.3 %` over r584); Qwen4-35B: 3723.94 → 3258.43 (`-12.5 %`) while upstream
improved 2990 → 3288 (`+9.9 %`); HIGH-SPEED recovers Qwen4 tensor ub2048 `+12.4 %` (3582 → 4025, within 1.5 % of
r512).  r512→r584 spans the r555–r569 correctness-audit resolutions that made the default exact paths bit-identical
and moved the old lossy arms to opt-in: A4 exact routed-expert 3.5–3.8 % below the old f16 arm; A6 exact-order
BF16 dense 18.4 % below the legacy WMMA arm (pinned mode); A5 exact F32 seqpar gather wire ~4.1–7.3 % below the
BF16 wire on the recorded points; plus the upstream rebase's own movement.  Glimmer/Qwen4 dense layers also recover
under the HIGH-SPEED lossy arms.

**Next action.**  Reproduce the two points on the maintained tree (or the reporter's models where available),
record the arm-by-arm A/B (default vs each opt-in lossy arm vs the recorded r512 build where practical), confirm
that the regression is the documented exactness cost plus upstream rebase and not an unintended kernel regression,
and state the attribution in the discussion response.  Check whether any exact-path recovery remains beyond the
open `wip/seqpar-gather-overlap/` (A6's scalar FMA ceiling and A4's exact-cost record are already measured);
record anything new in `benchmarks/`.  **Re-entry:** any change to A4/A5/A6 default arithmetic, `gate-prefill-logits`,
or a new measurement of the r512→r584 points.

**Record.**  `TODO.md` #494 (filed 2026-12-22 with maintainer approval); discussion #600; `RESOLUTION-A4-EXACT.md`,
`RESOLUTION-A5.md`, `RESOLUTION-A6.md`; `benchmarks/2026-12-18-moe-kq-f16-exact-default.md`,
`benchmarks/2026-12-19-seqpar-f32-exact.md`, `benchmarks/2026-12-19-mmb-bf16-exact-order.md`; `WORKLOG.md`
261222.014.

### 495. evaluate a lossy 8-bit wire for mixed-architecture all-reduce (`mixedce`/`multi-ar`)

**What the row is.**  The reporter noted that `q8ce` is a no-op on their mixed-architecture `-sm tensor` build and
suggested either updating `HIGH-SPEED.md` or enabling q8ce for multi-architecture all-reduce.  Today the mixed-arch
comm domain (`patches/0016`, r454/r461) runs the `multi-ar` module when available, else `mixedce` over a peer DMA
with a bf16 wire (`GGML_CUDA_AR_MIXED_CE_WIRE=fp32` selects FP32); `ce`/`q8ce`/`internal` are refused on a mixed
set because their kernels do not exist for a foreign architecture.  A mixed-arch lossy 8-bit wire would need its
own implementation (the `q8ce` Hadamard/`q8_0` wire lives in the hosting library's copy-engine path) and a
cost-record gate, or an explicit decision to keep the mixed path exact-only.

**Next action.**  Decide whether to prototype/measure a q8 wire for `mixedce` (and/or the `multi-ar` module) against
the mixed FP32/bf16 arms with a cost-record gate (KLD + pp2048 on a homogeneous oracle, since mixed greedy text is
not reproducible), or record the mixed-arch exact-only wire as an accepted limitation.  Until a decision, keep
`HIGH-SPEED.md` explicit that `GGML_CUDA_ALLREDUCE=q8ce` does not cover mixed-architecture splits (see #492).
**Re-entry:** any change to the mixed comm transport or its wire, or a reporter request for a lossy mixed-arch
arm.

**Record.**  `TODO.md` #495 (filed 2026-12-22 with maintainer approval); discussion #600; `patches/0016`
(mixed-architecture comm domain); `ENVIRONMENT.md` §6 / §46; `DIAGNOSTIC.md` §46; `WORKLOG.md` 261222.014.

---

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
