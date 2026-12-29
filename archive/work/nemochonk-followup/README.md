# NemoChonk STEP 6 leftovers + STEP 7 campaign

> **ARCHIVED (2026-12-28, r686): this campaign is CLOSED and preserved as the record.**  The seven W2 WIP
> candidates were squashed and promoted into existing blocks `0007`/`0011`/`0012`/`0016` in
> `v20-96585a55b-r686` (tree `018ea339f5ad3ca5cbe64a345e356daf2dcb45a5`, derived tip `8ae973615`); the directory
> moved whole from `wip/nemochonk-followup/` to `archive/work/nemochonk-followup/` (no stub).  See
> [`RESOLUTION.md`](RESOLUTION.md) for what shipped, gates, measurements and open limitations; the WIP backup
> patches under `patches/` are the historical r684-based handover state (the promotion fold also fixed two census
> dedup flags, see RESOLUTION).
>

**Status: ARCHIVED (2026-12-28, r686); was OPEN (opened 2026-12-27; re-baselined on r684 2026-12-28).**  This campaign carries the **remaining** NemoChonk work from the closed
prefill/decode campaign archived at [`archive/work/nemochonk-prefill/`](../nemochonk-prefill/README.md)
(see its [`RESOLUTION.md`](../nemochonk-prefill/RESOLUTION.md)).  Nothing is in `patches/` from
this campaign yet and no `TODO.md` handle is taken.

**What is already in the delivery (do not redo it).**  The delivery tree (`origin/main`, release
`v20-9c6a37dab-r670`, base `9c6a37dab`) already carries the promoted parts of the old campaign:

- `v20-9c6a37dab-r656` (blocks `0000`/`0004`/`0005`/`0006`/`0007`/`0010`/`0012`/`0016`): sparse top-k attention,
  filtered/streamed indexer + exact top-k, STEP 3 staging fixes, RDNA4 exact MXFP4 grouped routed experts +
  tail tiling, STEP 5 bits 0+2, STEP 6 bits 0-12, derived causal kq mask (+2 % host compute-buffer margin).  All
  default ON behind named kill switches (`DIAGNOSTIC.md`/`ENVIRONMENT.md` §70, `scripts/numeric-defaults.tsv`
  rows `r656-nemochonk-*`).  Refuted and excluded: STEP 4 bits 2/3, STEP 5 bit 1.
- `v20-9c6a37dab-r657` (block `0012`): decode-width filtered-indexer collapse fix.
- `v20-9c6a37dab-r667` (blocks `0008`/`0010`/`0012`): covering host-pool partial repair
  (`MOE_HOST_POOL_PARTIAL_REPAIR`), decode-width fused lightning indexer (`LLAMA_NEMOCHONK_DECODE_INDEXER`),
  decode/verify-width `kv_rows` sparse attention (`LLAMA_NEMOCHONK_DECODE_SPARSE`).  `DIAGNOSTIC.md`/`ENVIRONMENT.md`
  §71, numeric rows `r667-*`, `GREEDY-PURITY.md` §133, gates 88 (`pool-*` arms) and 91
  (`scripts/gate-nemochonk-decode.sh`).

**What this campaign is for.**  The work the archived campaign did not finish:

1. **STEP 6 leftovers** — the remaining NemoChonk graph/kernel overhead on the shipping-default profile
   (shipping-default 32K profile ~7.16 s kernel): indexer side kernels, `ffn_act_f32` BF16-only path, MoE output
   add `k_bin_bcast`, routed MXFP4/down dense geometry and tails, attention FA, hc norm, and PLAN STEP 6's listed
   items (exact fast dense BF16 prefill, shared-expert/routed overlap, dense/wide-residual/HC fusions, router
   `topk_moe` at prefill widths, wide residual/latent projections).
2. **STEP 7** — long-context residency / prefetch / expert-cache interaction at large `-ub`, deep-context decode
   and MTP tuning, the full long-context benchmark against the STEP 0 baseline, promotion preparation and closeout.
3. **FP4/decode leads** `FP4-L2`..`FP4-L6` from `FP4-LEADS.md` (`FP4-L1` is **refuted** — do not retry it).
4. **r667 follow-up** — re-measure deep-context MTP (`draft-mtp` fixed vs `draft-mtp-adaptive`, `-n >= 512` at
   131K/262K) on the r667 tree, where the decode sparse attention changed the §31 trade-off, and decide the
   server `runme` / recommendation (the old recommendation and the server's fixed MTP-3 predate r667).

**Model / box.** One AMD Radeon AI PRO R9700 (`gfx1201`, 32 GiB), Ryzen 7 9800X3D, 93 GiB RAM, ROCm 10.2, idle box.
Models under `/llm/models/NemoChonk/Nano-95B-A7B-Preview/`:
`Q8_K_XL/` (BF16 dense, two shards), `Q4_K_XL/` (Q8_0 dense, two shards, MTP `mtp-...-Q8_0.gguf`), `MXFP4/`
(single MXFP4 file + MXFP4 draft head).  Large artifacts live under `~/.cache/rdna-boosts/nemochonk-prefill/`,
never `/tmp`.

**Hygiene (same rules as the old campaign).** One GPU job at a time; `HIP_VISIBLE_DEVICES=0`; `timeout` on every
run; no parallel benchmarks.  `llama-cli` text/hash arms take **no `-lv`**; census/mechanism arms take **`-lv 4`**
(never `-lv 3`).  Fresh-process text/logits/KLD/MTP comparisons pin `MOE_EXPERT_HEATMAP=load
ROCBLAS_USE_HIPBLASLT=0`; production-default perf arms have no `ROCBLAS_USE_HIPBLASLT` pin.  Deep-context timing
must use `-n >= 512` (`n=64` was warm-up skewed).  Do not import external engine source.  Do not add/modify a
delivery block or `TODO.md` item without the maintainer's approval; report findings before any delivery-affecting
commit.  Never push `~/llama.cpp` upstream.

**Where to start.** `HANDOVER.md` (current state, anchors, remaining work, continuation prompt),
`MEASUREMENTS.md` (2026-12-28 r684 re-baseline: anchors, 32K/131K profiles, long-context prefill vs STEP 0,
r667 deep-context MTP follow-up, 262144 residency, STEP 6 decomposition/closures, the 6B WIP),
`PLAN.md` (STEP 6/7 plan with oracles and exit criteria), `FP4-LEADS.md` (L2-L6 + refuted L1), `NEXT-SESSION-PROMPT.md`
(the optimization continuation prompt; maintainer wants more gains before promoting anything), and the archived
record `archive/work/nemochonk-prefill/MEASUREMENTS.md` §§21-§33.  `prompts/` and `tools/` are copies of the
harness material needed to reproduce the archived measurements; `patches/` holds the local WIP backup(s) cut
against r684.

**Progress (2026-12-28, r684).**  The delivery moved to `v20-96585a55b-r684` (PR #682 NemoChonk prefill series,
blocks `0000`/`0001`/`0004`/`0007`/`0012`/`0016`), which removed the old mask/score materialisation and long-row
radix cost.  On r684: 32K/131K profiles are decomposed (`MEASUREMENTS.md` §2), long-context prefill is
**+63 %/+133 %/+258 %** vs the STEP 0 baseline at 32K/131K/299K production default (`-ub 8192`, Q8_K_XL; pinned
+22 %/+50 %/+109 %) (§3), the r667 deep-context MTP follow-up is measured and the fixed MTP-3 `runme` decision is
settled (§4: fixed MTP-3 +22 %/+13 % at 131K/261K, adaptive +1-3 % at depth but -4.5 % short, so fixed MTP-3
stays the recommendation), and the `-ctx 262144` large-`-ub` residency arms are recorded (§5: depth-flat compute
buffer, mirror 36.5/34.2/30.3 % arena at ub 8192/12288/16384, runme 45.1 %).  STEP 6 leftovers are decomposed and
closed with reasons except the `ffn_act_f32` F32-store elision, implemented as a bit-identical WIP on local
branch `wip/nemochonk-followup-r684` (`patches/0001-ffn-act-f32-elide-on-bf16-producer.patch`, §6.1).  FP4-L2..L6
remain unmeasured leads.  Nothing is in `patches/` (delivery) yet and no `TODO.md` handle is taken.

**Progress (2026-12-28, W2 later session).**  No delivery files touched; six exact WIP patches added on
local branch `wip/nemochonk-followup-r684` (`patches/0002`-`0007`, on top of the 6B `0001`):
coalesced/margined top-k filter sample, float4 + 8-block/row top-k gather, balanced indexer concat tree,
uint4 `concat_cont`, and HC-norm F32-store elision when the BF16 src1 cache serves every consumer.  Measured
targeted kernel deltas at 131K: top-k filter trio **-357 ms (-28 %)**, indexer concat **-168 ms (-66 %)**,
HC norm **-200 ms (-9.2 %)**; 6B `ffn_act_f32` **-98 ms (-30 %)**; paired `llama-bench` A/B production shape:
**+3.0 % pp32768, +3.2 % pp131072**.  All exact on the anchors (including 131K Q4 gate 91 `271c568b23d5`
and 32K/131K Q8 default == all-off); full record, censuses, switches, oracle checks and owed gates in
`MEASUREMENTS.md` §9 and `patches/README.md`.  Decode-only profile correction recorded in §9: routed and
dense decode are at the HBM roofline; the old fillBuffer/gather decode shares were startup/prefill.
`~/llama.cpp` restored to `rdna-boosts` r684 (`build-rocm` rebuilt).  Promotion / archive remain the
maintainer's decision.
