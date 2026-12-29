# PLAN — NemoChonk STEP 6 leftovers and STEP 7

This is the continuation plan for the remaining NemoChonk work after the archived campaign
(`archive/work/nemochonk-prefill/`, closed 2026-12-27).  The archived campaign's `PLAN.md` holds the full
STEP 0-5 history and its `MEASUREMENTS.md` §§1-§33 the evidence; everything promoted through r667 is in the
delivery and is NOT redone here (see `README.md` "What is already in the delivery").

Work order: re-profile the **current** delivery tree first, then pick the biggest remaining item; every item
must name its instrument, its oracle (exact or family-switch) and its kill switch/census before it is proposed.

**Progress (2026-12-28, r684 — see `MEASUREMENTS.md` §§1-§8).**  The delivery moved to
`v20-96585a55b-r684` (PR #682 folded into blocks `0000`/`0001`/`0004`/`0007`/`0012`/`0016`); the 32K/131K
profiles were re-taken on that tree and the STEP 6 buckets are decomposed and closed with reasons (§2/§6).
STEP 7 items 1-3 are measured: 262144 residency at `-ub 8192/12288/16384` + the `runme` shape (§5), and the full
long-context prefill comparison vs STEP 0 (§3: production default pp32768/131072/299008 = 4795.94 / 4353.41 /
3824.59 tok/s vs 2936.17 / 1867.92 / 1070.0 = **+63 %/+133 %/+258 %**; comparison pin +22 %/+50 %/+109 %).  Item
4 (r667 MTP follow-up) is settled in §4: fixed MTP-3 beats plain at 131K/261K and stays the `runme` default;
adaptive is a minor depth-only option.  The only code item implemented is 6B (`ffn_act_f32` F32-store elision),
WIP on `~/llama.cpp` branch `wip/nemochonk-followup-r684` with backup
`patches/0001-ffn-act-f32-elide-on-bf16-producer.patch` (§6.1).  A later 2026-12-28 W2 session added six
exact WIP patches (`patches/0002`-`0007`, `MEASUREMENTS.md` §9): top-k filter sample/gather tuning, balanced
indexer concat tree + uint4 concat, HC-norm F32-store elision (paired prefill A/B +3.0 % pp32768, +3.2 %
pp131072; all exact on anchors; WIP only, `~/llama.cpp` restored to r684).  Remaining: promotion decision for
0001-0007, structural prefill items (FA sparse/GDN scan/routed tail/router F32), FP4-L2..L6/decode leads, and
closeout (maintainer decision).

---

## STEP 6 — remaining NemoChonk graph overhead (P6)

**Priority:** P6.  **Expected leverage:** moderate.  The shipping-default 32K profile (~7.16 s kernel on the
r655-era tree, `profiles/32k-prod-step22-convfront-s8191-r655/`) decomposes as:

| bucket | ms | % |
|---|---:|---:|
| routed MXFP4/MoE (`mmb_routed_exact` ~1447 incl. tails, `ffn_act_q8_1` 345, `mul_mat_vec_q_moe` tails 144, `moe_weighted_reduction` 54) | ~2020 | ~28 |
| dense hipBLASLt (`Cijk_...`, incl. ~870 ms GDP 6 projections) | ~1760 | ~24.5 |
| GDP conv+front fused (371.7 = qk 256.3 + v 115.4) + scan 272 + kkt 177 + tail 43 | ~864 | ~12 |
| indexer (`li_topk_filter` 593 + sample 52.5 + radix ~106 + fallback/map/special ~35) | ~800 | ~11 |
| attention FA (+ sparse indices ~27) | ~553 | 7.7 |
| fused hc read/write + norm + BF16 copy (`nmx_hc_read_norm_prefill_f32<true>` 453 + `<false>` 90) | ~542 | 7.5 |
| `ffn_act_f32` 86 / MoE output add `k_bin_bcast` 67 / fillBuffer 81 / concat 43 / convert 24 / norm 25 | ~326 | 4.5 |
| other / staging / fills | ~450 | ~6 |

**Re-profile on the current tree first** (r668-r670 changed blocks `0006`/`0012`); the numbers above are the
r655-era baseline.

### 6A. Indexer side kernels

`cap_cols` is 6144 vs observed 32K `cand_max` 4625 / mean 3817; the 131K candidate distribution is unmeasured;
the radix select runs over ~38 % `-INF` padding.  Decode-path headroom from the archived §32.5: combine
`part_scores`/`part_idx` into one candidate struct to halve merge traffic, try a multi-block decode select
without extra launches.  Instrument: `LLAMA_NEMOCHONK_INDEXER_TOPK_CENSUS=1` (never on a timing arm; with
`GGML_CUDA_DISABLE_GRAPHS=1` for decode-width shapes), rocprofv3 kernel trace, `gate-prefill-logits.sh`.
Oracle: exact (same selected set / tie rule; exact rows `r656-nemochonk-indexer-*`/`r667-nemochonk-decode-indexer`).

### 6B. `ffn_act_f32` BF16-only path

When its F32 output has no other consumer, the F32 result is written and then converted (~16 GB F32 stores ≈
29 ms at 32K).  Census/kill switch per the existing `GGML_CUDA_FFN_ACT_BF16_PRODUCER` pattern; exact.

### 6C. MoE output add `k_bin_bcast` (67 ms)

Fold into the latent-up GEMM epilogue (or a MatMul+Bias epilogue) if the shapes match; census + exact.

### 6D. Routed MXFP4 / down dense geometry and tails, attention FA, hc norm

Re-profile the routed/down tails and the FA/hc buckets on the current tree; prefer bit-identical fusions
already present in the fork, hooked for this model; only add a fusion where its share is proven and its oracle
is exact/equivalence.

### 6E. PLAN STEP 6's open items

1. **Exact fast dense BF16 prefill**: the pinned comparison shows 393 BF16 tensors (7.9–8.0 GiB) on the
   exact-order FP32-FMA path when `ROCBLAS_USE_HIPBLASLT=0` (1,412 vs 2,789 tok/s at 8K before any
   NemoChonk-specific change).  Do not default the lossy legacy WMMA path (`GGML_CUDA_MMB_BF16_LEGACY=1`,
   ~0.0118 KLD / 96.6 % top-p — diagnostic only); investigate an exact-order faster dense kernel, or confirm the
   production default (hipBLASLt allowed) is the right answer and record the pin as comparison-only.  If it
   belongs to the general dense path, record it as a delivery item with its own gate ladder.
2. **Shared expert / routed overlap**: `build_moe()` runs the shared dense FFN and the routed experts; check
   graph ordering / stream overlap and whether the shared expert can be overlapped or its gate folded (verify
   with censuses what already fires on NemoChonk; do not duplicate enabled work).
3. **Dense / wide-residual / HC fusions**: profile the remaining norm / read / write / HC ops in `everything
   else`; enumerate launch counts and kernel times; prefer bit-identical fusions already in the fork.
4. **Router**: `ffn_gate_inp` over 512 experts and top-10 — check existing `topk_moe`/router kernels fire at
   prefill widths (existing censuses); adapt generic machinery rather than adding model-specific code.
5. **Wide residual / latent projections**: `ffn_latent_down`, `ffn_latent_up`, `shared_w1/w2` — measure their
   share before touching them.

### Oracles / gates (STEP 6)

Per item: the same profile instrument (rocprofv3 kernel trace, paired runs), exact or family-switch oracle,
same-seed text (`gate-nemochonk-decode.sh` / pinned anchors), `gate-prefill-logits.sh` (plus a decode-width
`--ub 1` point if the item moves decode arithmetic), kill switch + census, `validate-set.sh`,
`check-shlib-symbols.sh`, cross-arch builds/coherence (`fingon` gfx1100, `halo` gfx1151) for any promoted item.
Report findings/open questions before any delivery-affecting change; the maintainer approves block changes.

### Exit criteria (STEP 6)

`everything else` share at 32K/131K is decomposed on the current tree, and any remaining large item has either
a measured fix or is explicitly closed with a reason.

---

## STEP 7 — residency, long-context tuning and closeout (P7)

**Priority:** P7.  **Expected leverage:** carries the gains into release-shaped arms and validates them.

1. **Memory / expert residency at large context**:
   - measure VRAM use (dense + KV + masks + expert cache/arena) at `-ctx 262144`, `-kv q8_0`, `-ub` 8192 /
     12288 / 16384;
   - verify the slab/expert arena stays sized for decode when prefill uses a large ubatch (existing
     `bimodal-slab` findings / `MOE_EXPERT_CACHE_STEADY_REARM`); check `--fit` / `--kv-window` /
     `MOE_EXPERT_CACHE_MIB` interactions;
   - ensure the host-expert set is placed appropriately on this 93 GiB box (`-lme auto` / `mirror`; the r667
     covering-pool partial repair and the r666 cgroup-aware placement are already in) and measure copy
     bandwidth / overlap.
2. **Prefetch**: consider next-layer likely-expert prefetch from the heat prior / prompt routing share if host
   copies still serialize; measure with/without and keep it simple if the copy is already overlapped by wide
   ubatch.
3. **Full long-context benchmark**: 131K / 297K prompt reading, short chat decode, deep-context decode, MTP-3
   on the fixed prompts and seeds; compare against the STEP 0 baseline
   (`archive/work/nemochonk-prefill/MEASUREMENTS.md` §2).  Record both production-default and comparison-pin
   arms.  Use `prompts/prompt-261000.txt` (261,091 tokens, prefix of `prompt-299008.txt`, sha256 `855486c9…`)
   for depth arms that leave room for `-n 512` inside `-c 262144`.  Deep-context timing needs `-n >= 512`.
4. **Deep-context MTP / adaptive follow-up** (from the r667 release): the §31 recommendation
   (`draft-mtp-adaptive --spec-draft-n-max 3 --spec-draft-n-min-adaptive 1`) and the server `runme` fixed
   `draft-mtp --spec-draft-n-max 3` predate r667's decode sparse attention and partial repair.  Re-measure
   fixed MTP-3 vs plain vs adaptive at 131K and 262K `-n 512`, same greedy text per prompt, and decide the
   server `runme` / documented recommendation.
5. **Promotion preparation** (maintainer's go-ahead first; no new/renumbered block without approval):
   - cut each validated item into its owning block(s) (likely `0004`/`0005`/`0006`/`0007`/`0010`/`0012`/`0016`,
     depending on lines);
   - add/update gates and records: `scripts/validate-set.sh`, `gate-prefill-logits.sh`, same-seed text,
     `check-gen-docs.sh` if options/help changed, `check-credit.sh` if credit rows change, `INVARIANTS.md`,
     dated `benchmarks/` record, `WORKLOG.md` 261227.02x, `patches/README.md`;
   - cross-arch build checks (gfx1100/gfx1151 as available) and cross-backend consistency for shared files;
   - update `ENVIRONMENT.md` / `DIAGNOSTIC.md` and `scripts/numeric-defaults.tsv` for any new switch or
     arithmetic change.
6. **Closeout**: if promoted or closed, move to `archive/work/nemochonk-followup/` with a resolution record,
   update `wip/CAMPAIGNS.md`, leave no stub in `wip/`.

### Oracles / gates (STEP 7)

The general release ladder (`MANIFESTS.md` → Release gates): `validate-set.sh`, coherence, MTP four-axis /
`llama-batched-bench -npl 1,4,8`, `gate-prefill-logits.sh`, `gate-nemochonk-decode.sh` (91),
`gate-moe-devremap-partial.sh` (88), `gate-host-pool.sh`, `gate-moe-residency-repro.sh`,
`check-shlib-symbols.sh`, `test-recurrent-state-depth`, cross-arch builds/coherence, GPU journal clean, and
`scripts/gate-evidence.sh record` against the tree.  Anchors: pinned 8K `77e8cc853f26` (Q8_K_XL) /
`c9756d944848` (Q4_K_XL, MXFP4), short `6ef84c3c8334` / `bf979aeb58c4`, 131K `n=64` `271c568b23d5`, 8K/32K
logits `0.000000`, 32K KLD `0.000570 / 98.968 %`, MTP 8K plain == draft-mtp `77e8cc853f26`, 299K reserve numbers
(`HANDOVER.md`).

### Exit criteria (STEP 7)

Long-context prefill on this model is materially faster than the STEP 0 baseline with all correctness gates
green; every adopted mechanism has a kill switch / census / oracle; records and benchmark commands are in the
campaign; promotion is a maintainer decision.

---

## FP4 / decode leads

See `FP4-LEADS.md`: `FP4-L1` is **refuted** (do not retry); `FP4-L2`..`FP4-L6` are unmeasured leads, ranked by
fit.  Re-profile the current tree before choosing among L2/L3 (the r667 decode fixes removed the dense-attention
depth cost).

## Do not do

Refuted / closed in the archived campaign: stacked GDP six-projection GEMM; rectangular scan alone; in-place
Q8_1 into the SQR buffer; up-epilogue fusion in split A; `GGML_SCHED_PIPELINE_BUFS=3`; front-fold zero-pad
write elision alone; further scan BV tuning after BV=32; STEP 4 bits 2/3; STEP 5 bit 1; `FP4-L1`; deep-context
measurements at `-n 64`; `-ncmoe 24-28` (wrecks prefill/262K); `GGML_CUDA_MMVQ_ROW_CONCAT=0` (-5.5 % decode).
