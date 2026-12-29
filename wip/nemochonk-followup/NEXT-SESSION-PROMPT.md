# NEXT-SESSION-PROMPT — nemochonk-followup optimization continuation (2026-12-28)

Copy the prompt below into a fresh session.  Current state: delivery `v20-96585a55b-r684`, campaign
still OPEN, **nothing promoted since the re-baseline**.  The maintainer's instruction (2026-12-28):
**"I'd like to see more gains achieved before promoting anything."**  So this session is WIP
optimization only — no delivery `patches/`, `release.json`, block structure or `TODO.md` changes
without an explicit maintainer decision, and report findings before any delivery-affecting commit.

The saved 6B WIP patch is `wip/nemochonk-followup/patches/0001-ffn-act-f32-elide-on-bf16-producer.patch`
(sha256 `16858e7367ff131784d2dd2c6f0ccf09e2be83bca25cfc2091894b2fc2ee7f02`, git-diff of local
`~/llama.cpp` branch `wip/nemochonk-followup-r684` commit `e0f521f1f` on top of r684 `dc4e2bfc4`).

---

## Prompt for the new session

Continue the **NemoChonk optimization** work of campaign `wip/nemochonk-followup/` in
`/home/stew675/llama-cpp-rdna-boosts` on box `radix` (one Radeon AI PRO R9700 `gfx1201`, 32 GiB,
93 GiB RAM, ROCm 10.2, idle box, one GPU job at a time).  The maintainer wants **more measured
gains before promoting anything**, so this session develops and measures WIP candidates only; do
not edit delivery `patches/`, `release.json`, block structure or `TODO.md` without explicit
approval.  Report findings before any delivery-affecting commit and never push `~/llama.cpp`
upstream.

**Read first (in this order):**
1. `AGENTS.md` — delivery policy, hygiene, WIP/default-on/oracle rules, report-before-shipping.
2. `wip/nemochonk-followup/README.md`, `HANDOVER.md` (UPDATE 2026-12-28), `MEASUREMENTS.md`
   §§1-§8 (all current r684 measurements + the STEP 6 closures + the 6B WIP), `PLAN.md`,
   `FP4-LEADS.md`.
3. `wip/nemochonk-followup/patches/0001-ffn-act-f32-elide-on-bf16-producer.patch`.
4. Historical evidence only as needed: `archive/work/nemochonk-prefill/MEASUREMENTS.md` §§21-§33.

**Current delivery / build state:**
- Delivery `v20-96585a55b-r684`, base `96585a55b`, tree
  `f4c5770791f208be505f9009efb1f0f67ad87397`, derived tip `dc4e2bfc4`.
- `~/llama.cpp` is on branch `rdna-boosts` at `dc4e2bfc4` and `build-rocm` is built at that tree.
  The 6B WIP is already on local branch `~/llama.cpp` `wip/nemochonk-followup-r684` (`e0f521f1f`,
  one commit on top of r684) and backed up at the patch path above.  Continue from it
  (`git switch wip/nemochonk-followup-r684`, or make a new branch off it); keep the single
  long-lived source path `~/llama.cpp` and build dir `build-rocm` (ccache keys on the absolute path).
  When done, restore `~/llama.cpp` to `rdna-boosts` and rebuild `llama-cli llama-bench`.
- Never pass `EXTRA_CMAKE_FLAGS=-DCMAKE_HIP_FLAGS=...`; fast loop is
  `cmake --build build-rocm --target llama-cli llama-bench -j 16`.

**Hygiene / oracle rules (mandatory):**
- One GPU job at a time; `HIP_VISIBLE_DEVICES=0`; `timeout` on every run; never run benchmarks in
  parallel.  Large artifacts/logs/traces under `~/.cache/rdna-boosts/nemochonk-followup/`, never `/tmp`.
- `llama-cli` text/hash arms take **no `-lv`**; census/mechanism arms take **`-lv 4`** (never `-lv 3`).
- Fresh-process text/logits/KLD/MTP comparisons pin `MOE_EXPERT_HEATMAP=load ROCBLAS_USE_HIPBLASLT=0`;
  production perf arms have **no** `ROCBLAS_USE_HIPBLASLT` pin.
- Deep-context decode/MTP timing needs `-n 512` (never `-n 64`); plain arms must omit `-md` (it
  auto-enables draft-mtp even with `--spec-type none`).
- Model files under `/llm/models/NemoChonk/Nano-95B-A7B-Preview/{Q8_K_XL,Q4_K_XL,MXFP4}/`; prompts in
  `wip/nemochonk-followup/prompts/` (never edit shipped prompt files).
- Keep an oracle declared before coding: exact where arithmetic-neutral (bit-identical chain, same
  text/logits/KLD 0.000000) or `family-switch` with a recorded KLD point where rounding moves; always
  add a census and a `FEATURE=0` kill switch (a beneficial feature defaults ON in the WIP, with the
  switch restoring the old path).  Do not drop or re-express existing delivery code without an
  op-level A/B (AGENTS rule 13).
- Gate/fault hygiene: `scripts/check-gpu-faults.sh --since "2 hours ago"` after runs; anchors below.

**Anchors on r684 (verified; logs `~/.cache/rdna-boosts/nemochonk-followup/logs/anchor-*`):**
- Q8_K_XL 8K pinned (`MOE_EXPERT_HEATMAP=load ROCBLAS_USE_HIPBLASLT=0`, `-ngl 99 -ncmoe 40
  --host-experts auto -fa on -ctk q8_0 -ctv q8_0 -b/-ub 8192 -c 12288 -f prompt-8192.txt -n 20 --seed 42 --temp 0`):
  `117 chars sha=77e8cc853f26`.
- Q4_K_XL 8K pinned (`-lme mirror --load-mode dio`): `110 chars sha=c9756d944848`.
- Q4_K_XL short (`"Write three short sentences about the ocean." -n 128`): `593 chars sha=6ef84c3c8334`.
- Q8_K_XL 8K production default (no hipBLASLt pin, `-lme auto`): `110 chars sha=c9756d944848`.
- MXFP4 short (`-lme mirror --load-mode dio`, same short prompt `-n 128`): `591 chars
  sha=bf979aeb58c4` (historical anchor, confirm if touching MXFP4 pack).
- r684 deep-context MTP-3 text (Q4_K_XL mirror, `-c 262144 -n 512`): 131K `2300 chars
  sha=e5fc36247ad8`; 261K `a7203bbb804a`; plain == fixed MTP-3 == adaptive per prompt.  Older r667
  `n=64`/`n=512` hashes (`271c568b23d5`, `efaa7f631349`, etc.) are historical, re-check first.

**Current measured profile on r684 (from `MEASUREMENTS.md` §§2/7):**

Prefill (Q8_K_XL, production default, 32K / 131K kernel totals 6637.9 / 28108.2 ms):
- dense hipBLASLt GEMMs `Cijk_*`: 25.0 % / 23.6 %
- routed MXFP4 grouped `mmb_routed_exact*`: 23.2 % / 22.0 % (131K largest single kernel 4583.8 ms)
- GDN (conv/front/scan/kkt/tail): 12.8 % / 11.8 %
- attention FA/mask: 8.3 % / 11.4 % (`flash_attn_ext_f16` 531 / 3111 ms)
- HC prefill read/norm `nmx_hc_read_norm_prefill_f32*`: 8.2 % / 7.8 %
- routed act+Q8_1 `mmb_ffn_act_q8_1_kernel`: 5.9 % / 5.7 %
- indexer: 4.0 % / 8.3 % (top-k filter/gather/score; 131K `top_k_filter_sample+gather` 1110 ms,
  `qsa_indexer_gfx12_batch` 1018 ms)
- everything else <= 1.7 % (fillBuffer 1.7 %/0.3 %, mmb_f32split 1.7/1.6, MoE other 1.4/1.0,
  ffn_act_f32 1.3/1.2, concat 1.3/1.5, mmvf 1.2/0.3, k_bin_bcast 1.0/1.0, host staging 0.7/0.3).

Decode/verify (Q4_K_XL mirror, production default, short prompt `-n 128`, rocprofv3, relative shares —
profiling slows footer t/s, use shares; logs/traces `profiles/decode-{plain,mtp3}-r684/`):
- dense Q8_0 MMVQ `mul_mat_vec_q_ksplit`: **58.0 % plain / 47.3 % MTP-3**
- routed MXFP4 `mul_mat_vec_q_moe<MXFP4,...>`: **15.8 % plain / 26.3 % MTP-3** (single largest routed
  kernel `mul_mat_vec_q_moe<(ggml_type)39, 2, false>` = 319.3 ms = **25.9 % of MTP-3 decode**;
  plain splits over `<...,2,false>` 8.7 % and `<...,4,true>` 7.1 %)
- host-expert staging `moe_cache_gather_kernel`: 5.3 % / 5.8 %
- `fillBufferUnAligned`: **4.9 % / 6.0 %**
- norm 3.3/2.1, mmvf 3.0/2.0, GDN decode 2.2/2.9, mmq 1.9/2.7, router `topk_moe` 1.5/0.9,
  attention 0.4/0.4.

**6B WIP already done (keep as a candidate, do not promote yet):**
- `ffn_act_f32_kernel` F32-store elision when its only reader is a BF16 `MUL_MAT` served by the cuBLAS
  `bf16_src1_cache` path; adds `ggml_cuda_mul_mat_uses_bf16_src1_cache()` in `mm.cu`/`mm.cuh`,
  `bool write_dst` on `ggml_cuda_ffn_act_f32`, census `NEMOCHONK_STEP6 ffn_act_bf16_elide_f32`, kill
  switch existing `GGML_CUDA_FFN_ACT_BF16_PRODUCER=0`.
- Op-level at 32K: `ffn_act_f32_kernel` 86.6 -> 66.9 ms over the same 256 launches (-23 % of the
  kernel; ~0.3 % of 32K kernel time).  End-to-end profile delta was inside run variance; if you keep
  working on it, add an elision-only kill switch or paired repeats to measure the real end-to-end
  delta, and note the helper duplicates dispatch conditions (a refactor risk if ever promoted).
  Owes `gate-prefill-logits.sh`, `gate-host-pool.sh`, `gate-nemochonk-decode.sh`, cross-arch
  (`fingon` gfx1100, `halo` gfx1151), `validate-set.sh` if promotion is ever approved.

**Optimization targets, ranked by measured headroom (verify with a fresh profile before coding):**
1. **Decode/verify routed MXFP4 (FP4-L2/L3), the biggest decode lever** — 25.9 % of MTP-3 decode in
   `mul_mat_vec_q_moe<MXFP4,2,false>` (`ggml/src/ggml-cuda/mmvq-moe.cu`, MXFP4 instantiation around
   `:854`, launch `:540+`).  Investigate a weight-stationary multi-token MXFP4 variant (decode/verify
   width 1/2/4/8, NemoChonk shapes up `768->4096` and down `4096->768`, 512 experts top-10) and/or a
   decode-width grouped up->relu2->Q8_1->down chain (FP4-L3).  Keep the per-token dot order
   bit-identical to the existing MMVQ path if possible (op-level fixed-row vs CPU/GPU reference at
   NemoChonk dims, `tools/mmid-bench` + `test-backend-ops -o MUL_MAT_ID`); otherwise declare a
   family-switch with KLD.  First measure the op shapes with `tools/mmid-bench`/a microbench before
   writing the kernel.  Also check plain decode's `<...,4,true>` kernel (7.1 %).
2. **Decode `fillBufferUnAligned` (4.9-6.0 %, ~74 ms/128 tokens) + host staging (5.3-5.8 %)** — find
   what the 262/269 fills are (use `GGML_SCHED_DEBUG=2`/census/trace order; likely KV/mask/scratch or
   padding) and whether they can be skipped/fused; `moe_cache_gather_kernel` 52 launches (~67 ms) in
   the short decode trace — check whether staging is on the critical path or can be overlapped/reduced.
3. **Prefill routed MXFP4 + activation (28-29 % combined)** — profile `mmb_routed_exact*` tile
   geometry/occupancy/tails/down-vs-up shapes on 32K/131K; do NOT redo the archived refuted
   up-epilogue fusion in split A.  Look for occupancy/tail/L2 scheduling wins; oracle exact.
4. **Prefill dense hipBLASLt (24-25 %)** — decompose the `Cijk_*` variants by shape (GDP six
   projections ~870 ms at 32K from §13.2, shared expert, dense trunk, latent projections) with
   `GGML_SCHED_DEBUG`/microbench; test whether a delivery route (e.g. exact MMB BF16 dense with
   `ROCBLAS_USE_HIPBLASLT=0`-style exact order) actually beats hipBLASLt on NemoChonk shapes.  Keep the
   production default hipBLASLt where it wins; never default the lossy legacy WMMA BF16 path; stacked
   GDP GEMM is already refuted (same FLOPs/traffic/launch count).
5. **Prefill indexer (4-8 %)** — `top_k_filter_sample+gather` 1110 ms @131K and
   `qsa_indexer_gfx12_batch` 1018 ms; try vectorized/coalesced scoring and filter gather, sample-size/
   threshold tuning, or the carried §32.5 decode-width leads (combine `part_scores`/`part_idx` struct
   to halve merge traffic, multi-block decode select).  Oracle: exact selected set/top-k; census
   `LLAMA_NEMOCHONK_INDEXER_TOPK_CENSUS=1`; note this is exact and the prefill filter landed in r684.
6. **GDN 12 % / HC read+norm 8 % / FA 8-11 %** — take a kernel-level per-shape profile (existing
   `gdn_bf16_scan_cuda<32>` 1040 ms, `nc_gdn_conv_front_qk` 968 ms, `gdn_bf16_kkt` 703 ms,
   `nmx_hc_read_norm_prefill_f32<true>` 1816 ms, `flash_attn_ext_f16` 3111 ms at 131K).  Prefer
   bit-identical fusions already present in the fork or memory-traffic reduction; beware archived
   refutations (below).
7. **Smaller measured items**: `ffn_act_f32` (6B WIP), `k_bin_bcast` (1.0 %, general residual adds),
   `mmb_f32split` (1.6 %), `concat_cont` (1.3-1.5 %), `fillBuffer` prefill (1.7 %/0.3 %), `ffn_act_f32`
   at 131K 345.9 ms.  FP4-L4 opt-in FP8-WMMA W4A8 prefill is a later lead; FP4-L5 NVFP4 is not in this
   model; FP4-L6 FP4 KV is later/optional.

**Do not redo (refuted/closed in the archived campaign or on r684):** stacked GDP six-projection GEMM;
rectangular GDN scan alone; in-place Q8_1 into the SQR buffer (up output aliases it); up-epilogue
fusion in split A; `GGML_SCHED_PIPELINE_BUFS=3`; front-fold zero-pad write elision alone; further scan
BV tuning after BV=32; STEP 4 bits 2/3; STEP 5 bit 1; **FP4-L1** (MXFP4 in `MOE_CPU_MISS_POOL`);
deep-context measurements at `-n 64`; `-ncmoe 24-28` (wrecks prefill/262K); `GGML_CUDA_MMVQ_ROW_CONCAT=0`
(-5.5 % decode); defaulting `GGML_CUDA_MMB_BF16_LEGACY=1` lossy WMMA.

**Method / definition of done for each candidate:**
- Re-profile first on the current branch/build; pick by measured share, not by guess.
- Declare the oracle (exact vs family-switch) and the census/kill switch before coding.
- Implement WIP on a local `~/llama.cpp` branch (off `wip/nemochonk-followup-r684` or a fresh branch
  off `rdna-boosts`); measure with an **op-level** instrument (kernel trace, `test-backend-ops`, a
  microbench) plus the model oracle; one GPU job at a time.
- Keep the default path exact where arithmetic-neutral; a beneficial feature gets a census and an
  env kill switch (default ON in the WIP, `=0` restores old).  Update/record in
  `wip/nemochonk-followup/MEASUREMENTS.md` (new dated section) and save the patch as
  `wip/nemochonk-followup/patches/NNNN-<name>.patch` with a README note of its commit, oracle,
  measured gain and owed gates.  Never put it in delivery `patches/` without the maintainer's
  explicit approval; never create/modify a `TODO.md` item without approval.
- Run `scripts/check-gpu-faults.sh --since "2 hours ago"` and keep the GPU journal clean.
- Before finishing the session: restore `~/llama.cpp` `rdna-boosts` at r684 and rebuild, update the
  campaign docs (`MEASUREMENTS.md`, `HANDOVER.md`/`README.md`, `WORKLOG.md` entry if delivery-adjacent,
  `wip/CAMPAIGNS.md` row), and report the measured gains/open questions to the maintainer.
- Closeout/archive to `archive/work/nemochonk-followup/` remains a maintainer decision once enough
  gains are in and promotion is approved.
