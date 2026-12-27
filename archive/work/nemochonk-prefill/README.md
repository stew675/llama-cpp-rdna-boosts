# NemoChonk prefill campaign — long-context prompt reading and decode for llama.cpp on RDNA4

**Scope note:** the directory name is historical; this campaign covers NemoChonk prefill **and** decode/verify
(including the MXFP4 host-expert/CPU path and MTP verify width).  The prefill work is STEP 0-7 in `PLAN.md`;
the decode/FP4 leads are in `FP4-LEADS.md`.

> **ARCHIVED (2026-12-27): this campaign is CLOSED and preserved as the record.**  Promoted and released: the
> prefill subset in `v20-9c6a37dab-r656` (2026-12-26), the r657 decode-indexer fallback fix (block `0012`), and the
> decode promotion in `v20-9c6a37dab-r667` (2026-12-27: covering host-pool partial repair, decode-width fused
> lightning indexer, `kv_rows` sparse decode attention).  The remaining work (STEP 6 leftovers, STEP 7, unmeasured
> FP4/decode leads L2-L6, r667 deep-context MTP follow-up) moved to the NEW campaign
> [`wip/nemochonk-step6-step7/`](../../../wip/nemochonk-step6-step7/README.md).  See [`RESOLUTION.md`](RESOLUTION.md).
> Nothing here is applied automatically; there is no stub in `wip/`.

**Status (historical, as of the r656 close): OPEN — validated subset promoted and released in
`v20-9c6a37dab-r656` (2026-12-26); remaining STEP 6 leftovers + STEP 7 stay in this campaign.**  The promoted subset (STEP 1-3, STEP 4/4b, STEP 5 bits 0+2, STEP 6
bits 0-12, derived causal kq mask; refuted STEP 4 bits 2/3 and STEP 5 bit 1 excluded) now lives in the delivery
blocks `0000`/`0004`/`0005`/`0006`/`0007`/`0010`/`0012`/`0016`, default ON behind named `FEATURE=0` kill
switches (`DIAGNOSTIC.md`/`ENVIRONMENT.md` §70, `scripts/numeric-defaults.tsv` rows `r656-nemochonk-*`); release
`v20-9c6a37dab-r656` (base `9c6a37dab`, derived tip `73de104ef`, tree
`a597a4b88d26eccda3db9ce0f240b45127350ee9`, main commit `f046b583`) is tagged/pushed and the personal fork's
`rdna-boosts` branch is refreshed (`73de104ef`).  No block is proposed and no `TODO.md` handle is taken.

**What this directory holds now (post-promotion):** the documentation and evidence of what was done
(`README.md`, `HANDOVER.md`, `MEASUREMENTS.md` §§1-24, `results/`, and the delivery record
`benchmarks/2026-12-26-nemochonk-prefill-promotion.md`) plus the material for the remaining work (`PLAN.md`,
`HANDOVER.md`, `FP4-LEADS.md`, `prompts/`, `tools/`).  **Added 2026-12-27:** `FP4-LEADS.md` records new
FP4/decode and host-expert leads (CPU-miss MXFP4, weight-stationary multi-token verify, decode-width grouped
expert chain, opt-in FP8-WMMA prompt arm, NVFP4 planes/calibration, FP4 KV), with delivery file pointers,
proposed changes and validation/oracle notes.  These are research notes, not measurements yet, and the campaign rules
(including Rule 1, independent implementation) still apply.

**Decode baseline on the MXFP4 pack (§27, 2026-12-27):** the downloaded
`/llm/models/NemoChonk/Nano-95B-A7B-Preview/MXFP4/` pack has MXFP4 routed experts (56 tensors) but a **Q8_0
dense trunk** (394 Q8_0 + 80 BF16 + 518 F32), unlike Q8_K_XL's BF16 dense; its 8K pinned/default/MTP-3 text
anchor is `110 chars sha=c9756d944848`.  Plain decode baseline is ~63.7 t/s (`-ub 512`) / ~68.8 t/s
(`-ub 8192`) on `tg128`; short-prompt MTP-3 is 81.7 vs 61.7 t/s plain (+32 %).  `MOE_CPU_MISS_POOL=auto`
currently does not arm on this model (MXFP4 unsupported by the pool).  Decode kernel profiles show plain
decode is dominated by dense Q8_0 MMVQ (63 %), and MTP-3 decode-only is dense Q8_0 MMVQ 55.9 % + routed
MXFP4 26.8 % (the 144.7 ms `moe_cache_gather_kernel` in that trace is prompt-prefill staging, not decode);
details, commands, anchors and gotchas are in `MEASUREMENTS.md` §27.  **FP4-L1 (MXFP4 in `MOE_CPU_MISS_POOL`) was implemented and refuted for this**
  **shape in §28**: the pool arms cleanly but slows plain and MTP decode, because the 84 %-hit cache leaves
  overlapped host fills while the per-MoE-op publish/wait overhead is exposed; the WIP commit is on
  `~/llama.cpp` branch `wip/nemochonk-decode` (`78b161d82`), nothing was promoted.  The historical WIP backup patch directory and the spent promotion prompt
were removed at release — nothing here is applied automatically and the promoted code lives in the delivery;
the old WIP cuts are recoverable from git history at commits `5402d8124` / `24202254`.

**2026-12-27 continuation (§30):** the campaign branch was rebased onto delivery `origin/main` `d8787639`
(r664, which carries the issue #669 STEP3 stage-first width floor and split-after-down fix) and pushed.
The new `/llm/models/NemoChonk/Nano-95B-A7B-Preview/Q4_K_XL/` pack (56 MXFP4 routed + 394 Q8_0 dense + 598 F32,
MTP Q8_0 head) has the same 8K anchor `110 chars sha=c9756d944848`; short-prompt decode reads 62.6 plain /
73.9 MTP-3 on `-lme mirror` (65.0 / 81.6 on the deprecated pinned master), `tg128` 66.00 / 70.92 t/s
(`-ub 512` / `8192`, pinned).  **Host-pool decode finding:** `-lme mirror`/`auto`/`N` are pool-backed covering
mirrors; their async cold map made the routed up `mul_mat_vec_q_moe<MXFP4>` kernel ~1.9x slower at the MTP
verify width (MXFP4 MTP-3 81.3 pinned vs 73.5 mirror).  A WIP fix on `~/llama.cpp` branch
`wip/nemochonk-decode-r664` (`99b5a5cf9`) routes partial covering pools through the sub-mirror current-routing
repair path (`MOE_HOST_POOL_PARTIAL_REPAIR=0` restores the old path): MXFP4 mirror plain 61.0 -> 62.5 and
MTP-3 73.5 -> 79.6 (+8.3 %); Q4_K_XL mirror 62.6 -> 64.0 and MTP-3 73.9 -> 79.5 (+7.6 %); text/8K anchors
unchanged.  It is WIP only — no delivery patch or `TODO.md` change; details in `MEASUREMENTS.md` §30.

**2026-12-27 continuation 2 (§31):** the campaign branch was rebased onto r665 (`origin/main` `806e185a`,
release `v20-9c6a37dab-r665`, tree `0fe53d25…`, tip `f610b2f7c`) and `~/llama.cpp` refreshed to that tree and
rebuilt.  The §30.4 host-pool partial-repair WIP was re-cut onto r665 as `wip/nemochonk-decode-r665`
(`7a5c3201b`) and reproduces its short-prompt gains (Q4_K_XL mirror plain 64.1 / MTP-3 79.4 at n=512;
MXFP4 MTP-3 79.4; 8K pinned anchor `c9756d944848`); still unpromoted.  **Deep-context decode/MTP** on
Q4_K_XL `-lme mirror -c 262144` at `-n 512` (n=64 was warm-up skewed): 65K plain 56.2 / MTP-3 63.2; 131K
plain 52.8 / MTP-3 52.5 / MTP-1 56.8 / adaptive 56.4; 262K plain 46.3 / MTP-3 42.4 / MTP-1 47.6 / adaptive
47.5 t/s, same greedy text per prompt.  Fixed MTP-3 loses 8.4 % at 262K; `draft-mtp-adaptive --spec-draft-n-max
3 --spec-draft-n-min-adaptive 1` or MTP-1 recovers.  Both main DSA layers and the MTP draft use sparse
top-2048 attention; the O(N) cost is the **indexer**, which at decode/verify width falls back to the dense
reference scan (r657) and is multiplied by verify width 4 on the 8 DSA layers.  Limiting the draft context to
the last 8192 tokens (`--spec-draft-kv-window 8192` / `LLAMA_MTP_INGEST_TAIL=8192`) does not fix generation
(42.0-42.2 vs 42.4); ingest tail only recovers prompt speed (2003 -> 2230 t/s).  Next candidate: a decode-width
KV-parallel filtered indexer.  New prompt `prompts/prompt-261000.txt` (261,091 tok); details in
`MEASUREMENTS.md` §31.

**2026-12-27 continuation 3 (§32):** the depth decode cost was the r657 **dense attention over all KV at
  decode/verify width** (1.85 ms/token at 131K plain; 3.20 ms/token at MTP-3 verify width), not just the
dense indexer (~1.01 ms/token).  New WIP branch `~/llama.cpp` `wip/nemochonk-indexer-r665` (`710f774b5`,
three files) restores a decode-width fused lightning indexer (warp-cooperative score/filter, parallel merge,
4-bit ballot sorted select) and routes `n_tokens <= 8` through the existing `kv_rows` compact-mask sparse
attention form, skipping the argsort when the fused sorted select supplies sorted rows.  Switches:
`LLAMA_NEMOCHONK_DECODE_INDEXER=0`, `LLAMA_NEMOCHONK_DECODE_SPARSE=0`.  Q4_K_XL production A/B at `-n 512`:
131K plain **59.2 vs 54.9** (+7.8 %), 131K MTP-3 **63.1 vs 52.6** (+20.0 %), 262K plain **56.4 vs 47.8**
(+18.0 %), 262K MTP-3 **61.4 vs 42.1** (+45.8 %); indexer fused == dense reference (59.2 vs 59.1 plain,
63.1 vs 62.9 MTP); short decode/text unchanged.  Op oracle, 8K anchors, 131K pinned text and 8K/32K
prefill logits all green; nothing promoted (decode sparse rows attention needs a numeric family-switch
record + maintainer decision).  Details `MEASUREMENTS.md` §32.

**Post-promotion fix (§25, r657):** the r656 filtered indexer collapsed at decode width (one block per layer scanning all KV; 65K decode 19.6 t/s) and decode skipped the top-k mask; block `0012` now uses the fused indexer only at `tokens >= 64` and the dense top-k mask fallback at `n_tokens <= 8` (65K decode 64.4 t/s, 131K 57.1 t/s, plain == MTP-3, prefill logits 0.000000/100.000 % vs r656).  The campaign stays OPEN for STEP 6 leftovers + STEP 7.  **Latest historical validation (§22, r655 base):** pinned 8K text `77e8cc853f26`, production-default 8K
`c9756d944848`, 8K/32K logits 0.000000, 32K KLD 0.000570 / 98.968 % PASS against the r646 base, MTP and
rs-depth PASS, decode unchanged, 299K pinned compute buffer 4420.72 MiB + host 491.09 MiB and arena 17502.6
MiB > 8225.3 MiB floor; 32K 4379.7 -> 4511.5 tok/s (+3.01 % vs STEP6=4095), 131K 3245.7 -> 3302.0 (+1.73 %),
64K flat; paired 32K kernel profile 7362.1 -> 7164.4 ms (-2.69 %, conv+front 586.3 -> 371.6 ms).  The release
promotion and post-release record are `MEASUREMENTS.md` §23-§24.

## Goal

Close the large prefill gap for Mistral 5 NemoChonk (`nemochonk` architecture) on RDNA4 (`gfx1201`) in
llama.cpp, without changing model quality and without importing or porting code from another engine.  The
target is to make long prompt reading competitive with a model-specific engine by fixing the **generic
llama.cpp execution path** where it does expensive work for NemoChonk:

- sparse top-k attention that is currently executed as **dense attention with a dense mask** over all KV cells;
- an indexer that materialises and top-k-selects **full score rows**;
- per-ubatch host-expert staging/copying with no cross-chunk expert batching;
- RDNA4 MXFP4 routed experts going through generic MMQ/fallback paths instead of a dedicated grouped/WMMA
  kernel;
- generic GDP/recurrent execution with a padded square state and unfused projections;
- remaining dense/shared-expert/wide-residual overhead.

This is a **model-specific prefill campaign on the delivery tree**, not a new engine and not a block proposal.
Every step must earn its own measurement and gate; anything that touches the delivery later is a normal block
amendment and is asked for first.

## Model and box

- Model: `/llm/models/NemoChonk/Nano-95B-A7B-Preview/Q8_K_XL/`
  - `NemoChonk-Nano-95B-A7B-Preview-UD-Q8_K_XL-00001-of-00002.gguf` + `-00002-of-00002.gguf`
  - architecture `nemochonk`; 40 blocks (plus separate MTP Q8_0 head `mtp-NemoChonk-...-Q8_0.gguf`)
  - 3072 hidden, 3-stream wide residual, 32 GDP layers (`24 heads`, `dk=128`, `dv=64`, `conv_k=4`,
    Householder `r=3`), 8 DSA/MQA layers (`16 Q / 1 KV`, `d=256`, 4 indexer heads, `top_k=2048`), 4 dense
    layers, 28 MoE layers (`512 experts`, top-10, `latent=768`, `inter=4096`, shared expert 1)
  - routed experts are **MXFP4**: 56 tensors, 47.92 GB (28 layers × 512 experts × up/down); dense trunk is
    BF16/F32 (≈8–10 GB).  Total model ≈54 GiB on disk.
- Box: one AMD Radeon AI PRO R9700 (`gfx1201`, 32 GiB), Ryzen 7 9800X3D, 93 GiB RAM, ROCm 10.2,
  `~/llama.cpp/build-rocm`.
- Fork checkout: `~/llama.cpp` at the delivery tree; never push it to upstream, never apply `wip/` code to it
  without the maintainer's go-ahead.

## Baseline already measured (2026-12-25, one R9700, idle box, Q8_K_XL)

All arms used `-ngl 99 -ncmoe 40 -fa on -ctk q8_0 -ctv q8_0 -b 8192` and `-p <prompt> -n 0 -r 1`; host
experts auto-pinned (`-lme auto` resolves to the full 48 GB set on this 93 GiB box).  **These are short/mid
prompt points** (8K/32K); a controlled 131K/297K baseline is STEP 0.

| shape | `-ub 2048` | `-ub 4096` | `-ub 8192` |
|---|---:|---:|---:|
| `pp8192`, default (hipBLASLt allowed) | 1,919 tok/s | — | **2,789 tok/s** |
| `pp32768`, default | 1,748 tok/s | — | **2,480 tok/s** |
| `pp8192`, `ROCBLAS_USE_HIPBLASLT=0` (comparison pin) | — | 1,363 tok/s (ub4096) | 1,412 tok/s |
| `pp8192`, pin + `GGML_CUDA_MMB_BF16_LEGACY=1` | — | — | 2,728 tok/s |

Other observations from the same sweep (pin arm, `pp8192`, `-ub 8192`):

| arm | tok/s | reading |
|---|---:|---|
| pin baseline | 1,412 | exact-order FP32-FMA dense BF16 path for 393 tensors / 7.9 GiB when hipBLASLt is pinned |
| `GGML_CUDA_MMB_BF16_LEGACY=1` | 2,728 | lossy legacy WMMA dense path (warning says ~0.0118 KLD / 96.6 % top-p on Flash-Next) — **diagnostic only, not a default** |
| `GGML_CUDA_GDN_CHUNKED=0` | 1,341 | chunked GDN is active and worth ~5 % at 8K |
| `GGML_CUDA_GDN_CHUNKED_BF16=0` | 1,271 | BF16 chunked GDN is worth ~10 % at 8K |
| `GGML_CUDA_DISABLE_MMQ_ROUTED=1` | 1,409 | routed compact dispatch is not the short-prompt bottleneck at this shape |

**Do not compare across the pin by accident.**  `ROCBLAS_USE_HIPBLASLT=0` is the delivery's determinism pin for
fresh-process comparisons, not the production throughput setting; under it the exact-order dense BF16 path is
nearly 2× slower at short context.  The campaign's Step 0 records both the production-default baseline and
the pinned comparison baseline at long context.

The user-visible symptom to attack is long-context prompt reading: roughly 1.5k tok/s at 129K on this model
with the current generic NemoChonk path, while the model's routed-expert count and memory bandwidth suggest
much more is available.  The plan's priorities are ordered by expected leverage and by measurement
dependencies.

## Priority summary

| priority | step | item | expected leverage |
|---|---|---|---|
| **P0** | `PLAN.md` STEP 0 | Baseline, instruments, per-phase/per-op profile at 8K/32K/131K, long-context prompt file, censuses | measurement first; no code |
| **P1** | STEP 1 | **True sparse top-k attention** for NemoChonk DSA/MQA layers (no dense `[n_kv,T]` mask + dense FA over all keys) | very large at 32K–300K |
| **P2** | STEP 2 | **Filtered indexer + ordered top-k** (sample/bound/candidate/top-k) with exact-top-k oracle | large at 32K–300K |
| **P3** | STEP 3 | **Expert batching / prompt-pass amortisation**: wider ubatch first, then layer-major multi-chunk MoE pass and copy/compute overlap | ~40–50 % already visible from ubatch width alone; larger if copies serialise |
| **P4** | STEP 4 | **RDNA4 MXFP4 grouped expert kernel** (packed MXFP4, register dequant, BF16 WMMA, tiled activations, fused activation) | large expert compute win |
| **P5** | STEP 5 | **GDP/recurrent prefill**: rectangular `128×64` state, fused 6-in-1 projections, fused conv+SiLU, Householder-3 block/chunk recurrence | moderate–large (32 layers) |
| **P6** | STEP 6 | Remaining NemoChonk graph overhead: dense/shared-expert/wide-residual fusions, shared-expert overlap, exact fast BF16 dense path | moderate |
| **P7** | STEP 7 | Residency / prefetch / expert cache interaction at large `-ub`; long-context tuning and final gate ladder | carries the gains into release-shaped arms |

**Added 2026-12-27:** `FP4-LEADS.md` extends the FP4 work beyond prefill into decode/verify and the host-expert
CPU path (`FP4-L1` MXFP4 in `MOE_CPU_MISS_POOL`, `FP4-L2` weight-stationary multi-token MXFP4 MMVQ,
`FP4-L3` decode-width grouped NemoChonk FFN chain, `FP4-L4` opt-in FP8-WMMA prompt arm, `FP4-L5` NVFP4
planes/calibrated packing, `FP4-L6` FP4 KV).  It is not yet measured; the measurement order and oracles are
in that file.

## Rules for this campaign

1. **Independent work.**  This campaign is designed from the model architecture, the delivery code and our
   own measurements.  Do not copy, vendor, adapt, diff-apply or cite another engine's source code; no
   external engine references are needed for any step.
2. **Measurement first, oracle declared before code.**  Every step starts with a baseline number at the shape
   it serves and names its oracle (text identity, prefill-logit KLD point, op-level maxdiff/NMSE, kernel
   census, or performance at fixed correctness).  An end-to-end `llama-bench` delta alone is not enough for a
   kernel/fusion change: use op-level shapes too.
3. **Quality first.**  Keep the default path bit-identical where the change is arithmetic-neutral.  A
   mechanism that changes arithmetic is a family-switch with a recorded KLD point and the maintainer's
   decision; never relax a test tolerance.  Do not enable the lossy legacy dense path by default.
4. **A census always.**  Any matcher/fusion/dispatch must print a non-vacuity line (or be paired with an
   op-level test) so a no-op cannot look like a win.  Kill switches are `FEATURE=0` (default on) where a
   feature is safe and beneficial.
5. **WIP discipline.**  Nothing in this directory is applied to `~/llama.cpp` unless the maintainer explicitly
   asks for a specific item.  Work on a separate `~/llama.cpp` branch, keep the delivery patch set clean, and
   do not open, close or renumber `TODO.md` items without approval.
6. **Hygiene.**  Pin `HIP_VISIBLE_DEVICES=0` on this one-card box; never run two GPU jobs in parallel; use
   `timeout` on every run; `llama-cli --single-turn` (and `--no-display-prompt` when scripted); no `-lv` for
   text/hash arms and `-lv 4` for censuses; pin `MOE_EXPERT_HEATMAP=load` and
   `ROCBLAS_USE_HIPBLASLT=0` for fresh-process text comparisons; large artifacts go under
   `~/.cache/rdna-boosts/`, never `/tmp` (tmpfs).

## Index

- [`PLAN.md`](PLAN.md) — detailed multi-step plan (STEP 0–7), with files, experiments, implementation notes,
  oracles and exit criteria.
- [`HANDOVER.md`](HANDOVER.md) — live handover for a fresh session: start here, with the first commands and the
  reading order.
- [`FP4-LEADS.md`](FP4-LEADS.md) — FP4/decode and host-expert investigation leads (`FP4-L1`..`FP4-L6`), delivery
  pointers, expected effects, measurement order and negative lessons (added 2026-12-27, no measurements yet).

## Definition of done (campaign level)

- A controlled long-context baseline (131K/297K) and a reproducible per-phase profile exist for this model on
  this box.
- P1 and P2 make the DSA layers genuinely sparse/filtered and pass exactness gates (top-k set identity, logits
  / KLD, same-seed text, op tests).
- P3/P4/P5 each have a measured win at fixed correctness, with the winning mechanism behind a
  default-on/`=0` kill-switch pair (or a documented family-switch decision for any arithmetic change).
- P6/P7 close the remaining overhead and record a release-shaped long-context benchmark.
- Any promotable piece is cut into the owning block only after the maintainer's approval, with
  `validate-set.sh`, `gate-prefill-logits.sh`, same-seed text, `check-gen-docs.sh` (if options/help changed),
  cross-arch build checks and an updated `INVARIANTS.md` / `benchmarks/` record.  If an item is refuted, its
  numbers and harness stay here/moved on archive close, so the next session does not repeat it.
