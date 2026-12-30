# Promotion proposal — FA long-KV prefill + WP4/WP5/WP6 decode (WIP, NOT APPLIED)

Status: **proposal only, nothing folded, no delivery file changed, nothing tagged/pushed/built as a
container.**  Updated 2026-12-30 from the WIP campaign tree `~/llama.cpp:fa-longkv-exp` at
**`715220af5`**, rebased onto the **r700** delivery tip `d3d092784` (delivery `main`
`6bfdaaa8e`, release `v20-96585a55b-r700`, upstream base `96585a55b`, delivery tree
`f2f159bce894043d547a86c224d77160bc9eef59`).  The four campaign commits on r700 are `6a993fe22`
(WP0/WP1.1), `26674a972` (WP2), `cb2ba07f9` (WP4/WP5), `715220af5` (WP6); the campaign diff is
byte-identical to the r697 snapshots (sha256 `a076655c9843155397c6f3a151f2835dfc82323646e0ff5b1fe97f0790452e1c`).
Requires the maintainer's decisions in §1 before any delivery-affecting commit.

## 1. Approval requests (blocking)

1. **Promote the campaign set, or a subset?**  The validated prefill changes (WP1.1 exact native
   q8_0 read + WP2 head-512/GQA-8 PP kernel), the WP4/WP5 exact decode changes, the WP6 dense
   shared-FFN GEGLU→down Q8_1 publish (exact), and dense Q4_0 VDR4 are ready for the fold.
   **VDR4's numeric blocker is resolved by a passing calibrated point (item 2 below)** — the
   campaign tree has been rebased onto r700 and re-validated there (`results/wp7-vdr4-calibration-and-r700-rebase.md`).
2. **Dense Q4_0 VDR4 numeric decision (resolved to Option A — a valid family-switch point).**  The
   archived WP5 ub4 record (`-0.000000 / 100.000 %`) is not reproducible; clean VDR4 at the archived
   point (`--ctx 2048 --chunks 2 --ub 4 --kv q8_0`) reads **0.003554 / 97.801 %** vs the WP2 base,
   while the proper same-kernel fallback control is **0.000000 / 100.000 %** (WP2 output is
   ubatch-independent at this point; base/control files byte-identical).  That archived point still
   fails the 98.0 % top-p floor and is **not** proposed as the record.  A sweep of in-domain points
   (`results/wp7-vdr4-calibration-and-r700-rebase.md` §2) found two passing points that meet both
   absolute limits, the primary being **P1 `--ctx 4096 --chunks 1 --ub 4 --kv q8_0`**:
   base PPL **1.5824**, same-kernel control **0.000000 / 100.000 %** (control base PPL 1.5824,
   byte-identical base/control), candidate mean KLD **0.001863**, same-top-p **98.730 %**, candidate
   PPL 1.5802; VDR2-off at the same point reads 0.000000 / 100.000 % (proving the point reaches
   VDR4).  Re-recorded on the r700 base (fallback build `26674a972`): base PPL 1.5824, base/control
   sha256 `5ee74cb7…` (identical to the r697 base), candidate `715220af5` **0.001863 / 98.730 %**
   PASS.  Secondary passing point: `--ctx 2048 --chunks 2 --ub 4 --kv f16` base PPL 1.4517,
   **0.002582 / 98.289 %**.  **Ask:** accept P1 as VDR4's recorded **family-switch** point (it is
   within the absolute limits, so no exception is needed), or drop VDR4.  An exact VDR4 preserving
   VDR2's reduction tree with one-lane-per-block is not achievable (analysis in
   `results/wp7-vdr4-calibration-and-r700-rebase.md` §3): the mapping itself defines the reduction
   tree.  Dropping VDR4 costs ≈ −55 us/token (profile) / ~1 % decode; the exact WP5/WP6 changes
   remain.
3. **Kill switch for dense Q4_0 VDR4.**  There is currently none (`#if defined(RDNA4)` in
   `mmvq-vecdot.cuh`).  **Ask approval to add a kill switch env var** (proposed
   `GGML_CUDA_Q4_0_VDR4`, default on, `=0` restores the stock VDR-2 `vec_dot_q4_0_q8_1`; would be
   the `knob`/A/B arm for the VDR4 row and documented in `DIAGNOSTIC.md`; no `ENVIRONMENT.md`
   entry if it is a pure kill switch, with the shared-section pointer).  Do not add it without
   approval.  The r697 two-tree evidence temporarily used a local revert of `mmvq-vecdot.cuh` as
   the VDR4-off probe; that edit was not committed.
4. **WP1.1 kill switch.**  `ggml_cuda_fa_prefill_stages(cc, head_dim)` is an unconditional exact
   predicate (no new env planned; `GGML_CUDA_FA_KV_NATIVE=0`/`GGML_CUDA_FA_STAGE_MAX_MB` remain
   diagnostics).  Confirm whether promotion should keep it unconditional (like r697's exact
   switches) or add a kill switch (would need approval).
5. **WP0 test cases.**  The campaign adds Gemma4-shaped cases to
   `tests/test-backend-ops/attention.cpp` (head-512 GQA-8 fullmask/causal/derived + SWA head-256
   perf/correctness) and `tests/test-backend-ops/gemm.cpp` (Q4_0 dense/MoE shapes, Q6_K lm_head).
   Confirm they should be part of the fold (recommended: they are the op oracle that found/guards
   the work) or dropped as WIP-only.
6. **Do not tag, push, refresh `rdna-boosts`, or build containers** until the maintainer approves
   the folded release/tag instruction (AGENTS Pushing policy).

## 2. Changes to promote (WIP commits on r700 `d3d092784` → `715220af5`)

| WIP work | code files | class / numeric status |
|---|---|---|
| **WP1.1** RDNA4 native q8_0 prefill read for head > 256 (`ggml_cuda_fa_prefill_stages`) | `fattn-common.cuh`, `fattn.cu` | **exact** (KLD 0.000000/100 %, bit-identical; FA hsk512 13/13) |
| **WP2** head-512/GQA-8 dedicated RDNA4 PP prefill kernel (`pp_attn_q512`, 57,856 B LDS, 256 VGPR, 0 B scratch, behind `GGML_CUDA_PP_ATTN`) | `fattn-prefill-rdna4.cu`, `fattn-prefill-rdna4.cuh`, `fattn.cu` | **family switch / approved exception**: 0.007057 / 98.110 % vs control 0.012379 / 97.198 %, base PPL 2.1436; maintainer policy approval 2026-12-30 recorded in `HANDOVER.md` |
| **WP4/WP5 exact decode** flattened MoE lean schedule, single-warp weighted down fold, dead `mul_mat_scale_id` skip, GLU→Q8_1 for MoE down | `mmvq-moe.cu`, `mm.cu`, `mmvq.cu`, `ggml-cuda-try-fuse.cu` | **exact** (existing switches: `GGML_CUDA_MOE_ROWS_ABREAST`, `GGML_CUDA_MWR_FOLD`/`_EXACT`/`_FOLD_FIRST`, `GGML_CUDA_MOE_GLU_Q8`, `GGML_CUDA_FUSE_GLU_Q8_1`); with VDR4 off the archived ub4 point reads -0.000000 / 100.000 % vs WP2 (WP7 §1); WP6's dense Q8_1 has its own ub1 −0.000000 / 100.000 % A/B |
| **WP5 §5** dense RDNA4 Q4_0 VDR4 | `vecdotq.cuh`, `mmvq-vecdot.cuh` | **family-switch PASS at P1**: base PPL 1.5824, control 0.000000/100.000 % (PPL 1.5824), candidate **0.001863 / 98.730 %**; archived point 0.003554 / 97.801 % remains a fail; §1.2/§1.3 decisions still needed (kill switch) |
| **WP6** dense shared FFN gate+up+GEGLU publishes down Q8_1 | `mmvq-ksplit-body.inc`, `mmvq.cu`, `mmvq.cuh`, `ggml-cuda-try-fuse.cu` | **exact** (existing `GGML_CUDA_FUSE_GLU_Q8_1=0` kill switch; KLD −0.000000 / 100.000 % at ub1; greedy identical; width probe PASS) |
| **WP0** model-shaped op cases | `tests/test-backend-ops/attention.cpp`, `tests/test-backend-ops/gemm.cpp` | test coverage; off-switch not applicable; §1.5 |
| **WP1.2** generic head-512 config sweep | — | experiments only (temporary hook removed, not in any commit); nothing to fold |

WP1.1+WP2 end-to-end vs Vulkan (r697 campaign tree record `results/wp2-pp-attn-head512.md`):
pp512/pp8192 @ d0 5530.10/6232.22 vs Vulkan 5838.31/6062.17; @ d16384 4259.98/4841.25 vs
4002.68/4458.49; @ d65536 2666.71/2928.67 vs 2403.72/2507.41.  Post-WP5/WP6 decode on the r697
campaign tree: Gemma4 tg128 d0/d16384/d65536 160.62/141.59/122.29 t/s (VDR4 on, WP7 §5) vs VDR4
off 159.09/140.09/121.17; WP5 record 159.20/143.45/124.13 vs Vulkan 175.43/154.01/127.90.  Full
`llama-bench` on the r700 campaign tree is owed with the folded-tree promotion ladder.

**r700 rebase validation (WP7 §4):** pure r700 and the r700 campaign tree fix the r697 few-row WMMA
Q8_1 cache-key bug (PR #689, r698): Qwen3.8-27B UD-Q4_K_M now reads coherent text
(**139 chars sha=ad1333a99867**; the old r697 `a753000294c9` hash was the degenerate all-`3` output).
Gemma4 greedy unchanged **761 chars sha=a0d3f5e2fdc5**; r700 tree width probe PASS maxdiff 0,
`MUL_MAT` Q4_0 131/131, `MUL_MAT_ID` Q4_0 146/146, VDR4 P1 KLD 0.001863/98.730 % PASS.

## 3. Block mapping — fold into existing layer blocks, no new block/renumber

Plan-only run on the r700 chain (nothing written; exact owner map; new folded tree
`a0b43c0c7c27a`):

```bash
python3 scripts/fold-into-blocks.py --repo ~/llama.cpp --base 96585a55b \
  --old-tip d3d092784 --new-tip 715220af5
# fold plan: 14 path(s) from 21 old block rung(s); old tip d3d092784 -> new tree a0b43c0c7c27a
```

| block | files |
|---|---|
| `0003` | `ggml/src/ggml-cuda/mmvq-vecdot.cuh` |
| `0004` | `ggml/src/ggml-cuda/fattn-common.cuh`, `ggml/src/ggml-cuda/fattn-prefill-rdna4.cu`, `ggml/src/ggml-cuda/fattn-prefill-rdna4.cuh` |
| `0006` | `tests/test-backend-ops/gemm.cpp` |
| `0007` | `ggml/src/ggml-cuda/vecdotq.cuh` |
| `0012` | `ggml/src/ggml-cuda/mm.cu`, `ggml/src/ggml-cuda/mmvq-ksplit-body.inc`, `ggml/src/ggml-cuda/mmvq-moe.cu`, `ggml/src/ggml-cuda/mmvq.cuh` |
| `0014` | `ggml/src/ggml-cuda/mmvq.cu` |
| `0016` | `ggml/src/ggml-cuda/fattn.cu`, `ggml/src/ggml-cuda/ggml-cuda-try-fuse.cu`, `tests/test-backend-ops/attention.cpp` |

(If VDR4 is dropped, delete those two files' hunks before the fold; if an env var is added for
VDR4, the changed files stay in `0003`/`0007` plus the new env documentation in `0017`/docs as
appropriate — ask maintainers/settle via the normal fold plan.)

Fold recipe (preserving fold, never `recut-chain.py`; delivery r700 worktree):

```bash
git clone --shared ~/llama.cpp ~/llama-fold && git -C ~/llama-fold checkout 96585a55b
python3 scripts/fold-into-blocks.py --repo ~/llama.cpp --base 96585a55b \
  --old-tip d3d092784 --new-tip 715220af5 --out-repo ~/llama-fold --fix-whitespace
# then export blocks with make-patches.sh and derive release.json with make-release.sh
```

Before folding: fix the stale WP2 comments in `fattn-prefill-rdna4.cu` (`PP2_GROUPS` says
"5 row groups ... 10 warps" and `PP2_BQ` says "10 query tokens per block"; final geometry is 4
groups / 8 warps / BQ 8 tokens).  r698-r700's own gates/notes are already in the r700 base.

## 4. Required `scripts/numeric-defaults.tsv` rows

Proposed rows (final revision id taken from the promotion tag, next numeric revision after r700):

1. **`rNN-fa-prefill-native-q8`** — `GGML_CUDA_FA_KV_NATIVE` / unconditional shape predicate,
   class **`exact`**, gate `--record`/two-tree A/B on Gemma4 in-domain prefill point; base PPL
   2.1436, same/same, `0.000000 / 100.000 %`; note FA hsk512 13/13, KLD base path
   `~/.cache/rdna-boosts/gates/fa-longkv/...-kvq8_0-ch3...kld`; blocks `0004`.
2. **`rNN-fa-pp-attn-head512`** — `GGML_CUDA_PP_ATTN`, class **`exception`** (maintainer policy
   decision 2026-12-30: approved future promotion of this head-512 prefill family switch despite
   the 0.005 absolute mean-KLD limit on this model), gate mode `--family-switch`:
   `gate-prefill-logits.sh --family-switch --allow-control-pass --ab "GGML_CUDA_PP_ATTN=0" --model
   /llm/models/Gemma4/26B-A4B-QAT/gemma-4-26B_q4_0-it.gguf --corpus
   prompts/fa-family-switch-gemma4-26B-A4B.txt --ctx 2048 --chunks 3 --kv q8_0 --pin
   ROCBLAS_USE_HIPBLASLT=0`; base_ppl `2.1436`, control_ppl `2.1458`, mean_kld `0.007057`,
   same_top_p `98.110`, severity `hard`, decision cites the maintainer's approval + this campaign;
   block `0004`.
3. **`rNN-wp5-wp6-decode-exact`** — existing kill switches (`GGML_CUDA_MOE_ROWS_ABREAST`,
   `GGML_CUDA_MWR_FOLD`, `GGML_CUDA_MWR_EXACT`, `GGML_CUDA_MOE_GLU_Q8`, `GGML_CUDA_FUSE_GLU_Q8_1`),
   class **`exact`**; gate evidence **owed** on the promotion tree against an r700 base at a point
   that excludes VDR4 (i.e. after VDR4 is dropped or its kill switch is at 0): expect `0.000000 /
   100.000 %`; WP6 dense publish already has `--ab "GGML_CUDA_FUSE_GLU_Q8_1=0"` at ub1 ctx512
   (`-0.000000 / 100.000 %`, base PPL 17.6185); r697 VDR2-off isolation at the archived ub4 point
   read -0.000000 / 100.000 %; blocks `0012`, `0014`, `0016`.
4. **`rNN-q4-0-vdr4-rdna4`** — `GGML_CUDA_Q4_0_VDR4` (proposed new kill switch; needs approval),
   class **`family-switch`** (no exception needed at P1): gate mode `--family-switch` command on
   the in-domain Gemma4 corpus:
   `gate-prefill-logits.sh --family-switch --model
   /llm/models/Gemma4/26B-A4B-QAT/gemma-4-26B_q4_0-it.gguf --corpus
   prompts/fa-family-switch-gemma4-26B-A4B.txt --ctx 4096 --chunks 1 --ub 4 --control-ub 2 --kv
   q8_0 --pin ROCBLAS_USE_HIPBLASLT=0`
   with base and control recorded from the fallback build (r700 + WP0/WP1.1/WP2); base_ppl
   `1.5824`, control_ppl `1.5824`, mean_kld `0.001863`, same_top_p `98.730`, severity `hard`,
   decision cites the WP7 record + maintainer approval; blocks `0003`/`0007`.  Evidence: base/control
   logits byte-identical (true control 0.000000/100.000 %, base sha256 `5ee74cb7…`), VDR2-off
   candidate reads 0.000000/100.000 % at the same point, VDR4 reads 0.001863/98.730 %; archived
   `--ctx 2048 --chunks 2 --ub 4 --kv q8_0` reads 0.003554/97.801 % (FAIL; do not record it);
   secondary passing point `--ctx 2048 --chunks 2 --ub 4 --kv f16` 0.002582/98.289 %.

`validate-set.sh` check 14 (`check-numeric-policy.py`) enforces the register/limits; a
`family-switch` row must carry numeric base/control PPL and stay within 0.005 / 98.0 %.

## 5. Promotion gate ladder (owed before any tag; evidence recorded with `gate-evidence.sh`)

Run on a clean folded candidate tree (new `release.json` tip/tree derived by `make-release.sh`, not
hand-edited).  Radix is one R9700 (gfx1201), so multi-device and cross-arch arms are **owed**
below.

**Fold/chain checks** (CPU-only first):
- `scripts/check-patch-whitespace.sh`, `scripts/check-block-syntax.py`,
  `scripts/check-block-closure.py`, `scripts/check-rung-file-sets.py` (preserving fold should be
  0 unexplained / 0 moved; new-env count only if a switch is added), `scripts/check-credit.sh`,
  `scripts/check-gen-docs.sh`, `scripts/check-windows-paths.sh`,
  `scripts/check-windows-portability.sh`, `scripts/check-macro-brace-init.py`,
  `scripts/check-hub-header-churn.py`, `scripts/validate-set.sh` (strict apply + tree + checks).
- New `scripts/numeric-defaults.tsv` rows pass `check-numeric-policy.py`.

**Builds / symbols / faults:**
- Clean whole-set `all` build at the tip (`~/bin/build-llama-rocm`, `CLEAN=1`), no
  `EXTRA_CMAKE_FLAGS`; `scripts/check-shlib-symbols.sh` (16/16); other-config builds for gate 40
  (`GGML_HIP_NO_VMM=ON`, `GGML_HIP_RCCL=OFF`) since shared guards are touched; `--version` shows
  the derived tip; `scripts/check-gpu-faults.sh` on the session/run logs.
- `scripts/gate-optional-build.sh` (0 optional → skip acceptable).

**Numeric / op oracles:**
- Canonical `scripts/gate-prefill-logits.sh` at the release point (canonical 0.000017/99.922 %
  class point or the release's recorded base) AND the Gemma4 family-switch point
  (`--family-switch --allow-control-pass --ab "GGML_CUDA_PP_ATTN=0" ... --ctx 2048 --chunks 3
  --kv q8_0`): 0.007057 / 98.110 % vs control 0.012379 / 97.198 %.
- Exact-change A/B(s) vs the r700 base with PP/VDR4 excluded (WP1.1 native read; WP5 MoE exact
  changes; WP6 dense GLU Q8_1 `GGML_CUDA_FUSE_GLU_Q8_1=0`): expect 0.000000 / 100 %.
- VDR4: record the P1 family-switch point on the folded tree with a fresh r700 fallback base
  (`--ctx 4096 --chunks 1 --ub 4 --kv q8_0`; expect 0.001863 / 98.730 %, base/control identical);
  the archived `--ctx 2048 --chunks 2 --ub 4 --kv q8_0` point remains a documented FAIL; if VDR4
  is dropped, confirm the archived point reads 0.000000 / 100 % without it.
- `test-backend-ops test -o FLASH_ATTN_EXT` full matrix (includes new head-512 GQA-8 / head-256
  SWA cases; head-256 GQA-6 regression subset 105/105, head-512 13/13), `test-backend-ops test -o
  MUL_MAT -p type_a=q4_0` **131/131** (plus q4_K/q5_K/q6_K/Q6_K as touched/shared), `-o
  MUL_MAT_ID -p type_a=q4_0` **146/146** (r700 campaign tree already 131/131 and 146/146), and
  `test-logits-width-probe` on Gemma4 and Qwen3.8-27B (flat + boundary, `worst maxdiff 0`; r700
  campaign tree PASS maxdiff 0).
- `scripts/gate-mwr-exact.sh` (weighted reduction fold), `scripts/gate-lora-fusion.sh` /
  `scripts/gate-moe-nonid-glu.sh` (GLU→Q8_1 / fusion dispatcher edges), `scripts/gate-glu-inplace.sh`
  if the allocator/fusion changes interact, `scripts/gate-spec-purity.sh` (decode/verify band,
  plain == draft-mtp; 3-device arm owed), `scripts/gate-fusion-alias-copy.sh` (fusion-window
  reader counts), `scripts/gate-norm-rows-alias.sh` only if norm-adjacent fusion paths move.
- `scripts/check-offline-tests.sh` (test-backend-ops changes; 4 env-exempt tests).

**End-to-end / coherence / MTP:**
- Gemma4 DESIGN §1 command (`p 512,8192`, `d 0,16384,65536`, `n 128`, `-r 2`) vs Vulkan reference,
  and Qwen3.8-27B cross-model command (`p 512`, `d 0,16384`, `n 128`, `-r 2`).  The r700 campaign
  tree's VDR4 on/off profile/bench on the r697 tree is in WP7 §5; a folded-tree bench is owed.
- Coherence: Qwen3.5-4B Q8_0 `-p "The capital of France is" -n 20` `111 chars
  sha=7e6229b260f6` on 1 GPU and 3-GPU `-sm tensor` (the 3-GPU arm is **owed** on radix);
  Gemma4 greedy `prompt512.txt` 64 tok `761 chars sha=a0d3f5e2fdc5` (r700 campaign tree verified);
  Qwen3.8-27B UD-Q4_K_M coherent greedy **139 chars sha=ad1333a99867** (r700 campaign tree; the
  old r697 `a753000294c9` all-`3` hash was the r697 few-row Q8_1 cache-key bug fixed at r698);
  MTP four-axis Protocol A (`benchmarks/mtp-adaptive-methodology.md`; `none == draft-mtp` on R/P/C/K;
  Gemma4 MTP draft is present at
  `/llm/models/Gemma4/26B-A4B-QAT/mtp-gemma-4-26B-A4B-it-Q4_0.gguf`, canonical Qwen3.6-35B-A3B
  also available) and `llama-batched-bench -npl 1,4,8` rc 0.
- `scripts/check-gpu-faults.sh` clean.

**Owed arms external to radix (single GPU, local-only):**
- 2/3-device `-sm tensor`/`-sm layer` coherence, `gate-spec-purity.sh` and any decode-width
  cross-device arm; `gate-prefill-logits.sh --device 0,1,2 --sm tensor` if PP/native read is
  reachable there.
- gfx1100/gfx1151 whole-set builds + coherence (PP head-512 and VDR4 are RDNA4-gated; WP5 MoE
  Q4_0 lean/weighted paths need the RDNA4 vs other-arch guard review), plus `gate-prefill-logits`
  and width probe on those boxes.
- Release/fork/containers only on the maintainer's explicit release instruction:
  `make-release.sh` (derives `.tip`/`.tree`), `fork-refresh.sh --build --gates` (personal fork
  `rdna-boosts` only, never upstream), `validate-set.sh`, tag, then the off-host worker watcher
  builds/pushes ROCm 10.2 containers and `build-containers.sh --verify-only` confirms tags resolve.

## 6. Docs updates at promotion

- **`DIAGNOSTIC.md`**: update `GGML_CUDA_PP_ATTN` row to cover the head-512/GQA-8 kernel and its
  family-switch record; update `GGML_CUDA_MOE_ROWS_ABREAST` (currently says "RDNA2 only" but it is
  active on RDNA4 since r697 and required by the WP5 lean kernel); update
  `GGML_CUDA_MWR_FOLD`/`_EXACT`/`_FOLD_FIRST` and `GGML_CUDA_MOE_GLU_Q8` notes for the WP5
  flattened/weighted lean schedules and dense GLU Q8_1 extension under `GGML_CUDA_FUSE_GLU_Q8_1`;
  add `GGML_CUDA_Q4_0_VDR4` (if approved) as an on-default kill switch and add the shared-section
  pointer in `ENVIRONMENT.md`.
- **`ENVIRONMENT.md`**: shared-section pointer if a kill switch section is touched; no new opt-in/tuning
  expected otherwise.
- **`INVARIANTS.md`**: new rNN entry (next delivery revision) with the WP1.1 exact facts, PP head-512
  kernel resources/performance + approved exception numbers/control, WP4/WP5 exact decode changes,
  VDR4 family-switch P1 record (base PPL 1.5824, control 0.000000/100.000 %, 0.001863/98.730 %;
  archived point 0.003554/97.801 % documented as fail; sweep and Option B non-achievability), WP6
  dense Q8_1 exactness + ub1 evidence, the stale-comment fixes, and the r700 rebase note (Qwen3.8
  degenerate r697 few-row Q8_1 cache-key bug fixed at r698; new coherent hash).
- **`GREEDY-PURITY.md`**: add the PP head-512 family-switch entry (approved exception, controls,
  op/width/greedy evidence) and the VDR4 family-switch entry at P1 (or the drop record); a short
  note on the exact dense GLU→Q8_1 publish.
- **`patches/README.md`**: amendment note with the block map, per-feature numbers/kill switches and
  the maintainer decisions; update layer sections for `0004` (native read + head-512 PP), `0003`/
  `0007` (VDR4 if kept), `0012`/`0014`/`0016` (WP5/WP6 decode).
- **`WORKLOG.md`**: dated entry at the top for the promotion, roll the previous day to
  `archive/worklog/` at the first entry of a new day, add its index row.
- **`CONTRIBUTORS.md`**: no external contribution in this campaign; no new rows unless the
  maintainer directs.
- **`release.json`**: regenerate via `make-release.sh` (or `fork-refresh.sh`); never hand-edit.
- **Prompt**: `prompts/fa-family-switch-gemma4-26B-A4B.txt` is already registered in
  `prompts/README.md` (sha256 `f698f20a...`); no new prompt.
