# A1 (`LLAMA_HC_MIX_Q6K`) — exact-fused Q6_K mixer checkpoint (2026-12-18)

**Status:** **CLOSED at r564** -- folded into blocks `0010` + `0012`, verified and recorded in
`RESOLUTION-A1.md`; this file is the r564 pre-fold checkpoint history.  No delivery block was added or renumbered.  The earlier
"revert default to opt-in" draft was abandoned (it cost ~30 % decode) and its delivery-repo diffs
were reverted; only this checkpoint + the WIP source patch/branch remain.

## Chosen item and outcome

Item **A1** (`LLAMA_HC_MIX_Q6K`, r514 Q6_K hc-up fused mixer, documented 0.0225-0.0239 / ~93.8 %
over the 0.005 / 98.0 % limits).  The session goal was posed as "if disabling restores passing
numerics, revert default"; disabling did restore `-0.000000 / 100.000 %` on all three arches, but
it cost ~30-45 % decode (gfx1201 tg128 75-76 vs old fused 111; gfx1100 103 vs 146; gfx1151 55 vs
61).  Maintainer direction: a ~30 % performance reduction needs a different solution.  The
implemented solution makes the **fused Q6_K mixer bit-identical to the unfused chain** and keeps
it default ON, so fidelity is restored without giving up the speed.

## Root causes found

The r514 fused Q6_K mixer was not bit-identical to the chain for three independent reasons:

1. **Down Q8_0 dot split/reduction.**  The chain dispatch (`mul_mat_vec_q_ksplit` with
   `calc_nwarps_weight(Q8_0,...)`) uses per-arch nwarps: **RDNA4 = 1, RDNA3_5 = 2, RDNA3_0 = 8**
   and its ksplit reduction (per-lane partials across warps, then `warp_reduce_sum<32>`).
   `hc_mix_down_dots_mt` hardcoded 8 warps and did warp reduction first; the changed association
   alone gave ~0.022 KLD after MoE routing amplification.
2. **Q6_K up dot entry point.**  On RDNA3_5 (and on generic/CUDA builds, or with
   `-DGGML_HIP_Q6K_DENSE_VDR1`), the chain selects `vec_dot_q6_K_q8_1` (generic VDR2 association),
   not `vec_dot_q6_K_q8_1_vdr2` (the HIP fast unpack used on RDNA3_0/RDNA4).  The fused kernel
   always called `_vdr2`, giving ~0.024 KLD on gfx1151 only.
3. **DSV4_HC_PRE FMA contraction.**  With the default `LLAMA_FUSED_DSV4_HC_PRE=1`, the chain
   collapse runs `dsv4_hc_pre_f32_vec4`/`dsv4_hc_pre`, whose `sum += xv * sigmoid(wr)` is FMA
   contracted; the fused mixer's collapse was `#pragma clang fp contract(off)`.  A separate lead:
   adding `#pragma clang fp contract(off)` to `dsv4_hc_pre` / `dsv4_hc_pre_f32_vec4` makes
   `DSV4_HC_PRE=1` bit-identical to `DSV4_HC_PRE=0` on gfx1201 (relevant to A3; NOT shipped here
   because it moves all qwen4exp default text/anchors).  The fused Q6_K path instead asks
   `ggml_hc_mix_set_dsv4_pre(dst_t, cparams.fused_dsv4_hc_pre)` (op param 3) and uses
   `__fmaf_rn` in that collapse when the chain would run DSV4_HC_PRE.

Non-causes eliminated: `GGML_CUDA_HC_DOWN_MT`, `HC_MIX_PIPE`, `HC_MIX_PREQ`, `HC_DONE_PERSIST`,
`HC_Q8_EPI`, combine fusion (`LLAMA_FUSED_HC_COMBINE`) and general CUDA matchers
(`GGML_CUDA_DISABLE_HC_FUSION`).

## WIP source state (in `~/llama.cpp`)

- Branch **`a1-exact-wip`**, commit `69b6f0d86a86b79bb14807a832ccd1bf325eebef`, tree
  `169d464e775b9494699e051c4d5498a46018b825` (one commit on top of local `rdna-boosts` HEAD
  `cf903ab00ceb77fea608c5bcae3cc0a9ac78a5b1`, which is the earlier amended block chain carrying
  the now-superseded default-off comment; `rdna-boosts` is checked out clean at `cf903ab00`).
- Saved diff vs `cf903ab00`: `archive/work/correctness-audit-2026-12-15/A1-exact-mixer-wip.patch`.
- Files changed (4):
  - `src/models/qwen4exp.cpp`: `LLAMA_HC_MIX_Q6K` default ON again (`=0` kill-switch); `up_q6k`
    requires Q8_0-or-null inject; calls `ggml_hc_mix_set_dsv4_pre(dst_t, cparams.fused_dsv4_hc_pre)`.
  - `ggml/include/ggml.h`, `ggml/src/ggml.c`: add `ggml_hc_mix_set_dsv4_pre()` (op param 3).
  - `ggml/src/ggml-cuda/hc-mix.cu`:
    - `hc_mix_down_dots_exact<NT,NW>`: chain-exact Q8_0 down dots for the Q6_K-up path, one row per
      block, per-arch NW 1/2/8, ksplit item mapping and reduction; also handles inject rows.
    - `hc_mix_quant_v_exact`: `silu(lo/hc)` + Q8_1 quantizer for the QV=false path (needed on
      RDNA3_5 / `HC_MIX_PIPE=0`).
    - `hc_mix_up_collapse_q8_rows8`: optional `dsv4_fma` collapse; Q6_K dot selects
      `vec_dot_q6_K_q8_1` on RDNA3_5/generic/VDR1 and `_vdr2` on RDNA3_0/RDNA4, matching the chain.
    - `ggml_cuda_op_hc_mix_q8`: exact path selected for `w_up` Q6_K on RDNA3_0/RDNA3_5/RDNA4;
      Q8_0-up mixer unchanged (A2 still open).
- Remote `fingon` (gfx1100) and `halo` (gfx1151) `~/llama-scratch` also carry the WIP source and
  were rebuilt (RC 0); local `~/llama.cpp/build-rocm` binaries were built from the WIP tree before
  `rdna-boosts` was checked out clean.

## Verified results (WIP source)

Reaching point: Qwen4-35B-A3B `UD-IQ4_XS`, `llama-perplexity -f wikitext-2-raw/wiki.test.raw
-c 512 -b 512 -ub 8 --chunks 64 -ngl 99 -fa on -lzm on`, `ROCBLAS_USE_HIPBLASLT=0`, default fused
vs chain base (`LLAMA_HC_MIX_Q6K=0`, same build/base recorded before the exact path):

| arch / box | default fused vs chain | verdict |
|---|---:|---|
| gfx1201 local (3 R9700, `HIP_VISIBLE_DEVICES=0,1,2`) | **0.000000 / 100.000 %** | PASS |
| gfx1100 `fingon` (1 device) | **-0.000000 / 100.000 %** | PASS |
| gfx1151 `halo` (1 device) | **-0.000000 / 100.000 %** | PASS |

- On halo, the 8-chunk discriminator confirmed: fused `LLAMA_FUSED_DSV4_HC_PRE=0` vs chain pre0 =
  **-0.000000 / 100.000 %**, and fused default (pre1) == chain pre1 exactly (both 0.025752 vs pre0,
  i.e. the pre-existing DSV4_HC_PRE that is A3).  Same on gfx1201 for both pre0/pre1.
- `scripts/gate-hc-fusions.sh` on UD-IQ4_XS default (pre1) **PASS** on gfx1201 (16:39 run) and
  gfx1100 (16:45 run): hard arms identical (`chain_chain`=464 `1dc9d7654a91` local; 462
  `dd4b8b6abb62` gfx1100), `mix_op`/`both_ops` coincide, `defaults == ops_no_post`, pipe/census
  ok, no GPU fault.  Halo gate after the final Q6K-dot fix is owed (pre-fix halo gate was PASS on
  the older default-off code).
- Performance (local gfx1201 single R9700, `llama-bench -ngl 99 -fa 1 -ctk q8_0 -ctv q8_0 -p 128
  -n 128 -r 2 --lazy-mode off`, interleaved default/off/off/default):
  default exact fused **97.39 / 104.48 tg128** (~101 mean) vs chain `LLAMA_HC_MIX_Q6K=0`
  **75.17 / 76.13** (~75.6) => **+34 %** decode retained; pp128 flat (~2030-2075).  Old divergent
  fused was ~111.6 tg128, so the exact path costs ~9 % vs the old divergent kernel and recovers
  the full ~30-45 % loss of the default-off revert.
- Earlier checks on the exact source: greedy 256-token text default == off, opt-in text differed
  (before exact path); width probe W=1..8 default/off PASS maxdiff 0 (before exact path, needs
  re-run on final exact default); `test-backend-ops -o HC_MIX / HC_COMBINE_MIX` 4/4 backends passed
  (before exact path, needs re-run).

## Remaining work to close A1 (definition of done)

1. Fold `a1-exact-wip` into the proper block(s) (likely block `0010` for `hc-mix.cu`/`ggml.c`
   setter and block `0012` for `qwen4exp.cpp`; run `check-block-closure.py` / block syntax; do not
   add/renumber a block).  Rebuild/rebase chain at `c4b6890f8`.
2. Re-run final gates on the folded tree and all three arches: full reaching-point KLD default vs
   `LLAMA_HC_MIX_Q6K=0` (already 0.000000/100 % on WIP; re-confirm after fold), greedy 256-token
   text default == off, width probe default vs off maxdiff 0, `test-backend-ops -o HC_MIX /
   HC_COMBINE_MIX`, `gate-hc-fusions.sh` on gfx1201/fingon/halo, canonical
   `gate-prefill-logits.sh`, `check-shlib-symbols.sh`, `check-gen-docs.sh`, check-gpu-faults,
   whole-set `all` build, `validate-set.sh`.  Remote perf benchmark (`llama-bench --lazy-mode off`)
   on gfx1100/gfx1151 for the cost/benefit record.
3. Docs/records need to be re-done for the **exact default-on** resolution (the earlier default-off
   docs edits were reverted): `DIAGNOSTIC.md` §59, `GREEDY-PURITY.md` §123, `ENVIRONMENT.md` §59,
   `patches/README.md` (new r564 amendment + block notes), `INVARIANTS.md` r564, `WORKLOG.md`
   `261218.027`, benchmark record `benchmarks/2026-12-18-hc-mix-q6k-exact.md`,
   `archive/work/correctness-audit-2026-12-15/RESOLUTION-A1.md`, campaign `README.md`, `TODO.md` #474
   status, `scripts/gate-hc-fusions.sh` comments (original restored; only comment diff was made and
   reverted).  `LLAMA_HC_MIX_Q6K` is now a default-on exact kill-switch, not an opt-in.
4. Regenerate `patches/` + `rdna-boosts-all.patch` + `release.json` for the new block tree
   (`r564` next revision), `validate-set.sh` PASS, `check-rung-file-sets.py --old
   v20-c4b6890f8-r563`, then release commit/tag/fork-refresh/containers after maintainer sign-off.
5. Carried-over discovery for a later session: `dsv4_hc_pre`/`dsv4_hc_pre_f32_vec4` lack
   `#pragma clang fp contract(off)` around `sum += xv * wv`; adding it makes DSV4_HC_PRE bit-exact
   with its plain chain on gfx1201 (relevant to A3; not shipped here to avoid moving all qwen4exp
   default text/anchors).

## Environment / commands used

- Base/reaching point base file local: `~/.cache/rdna-boosts/gates/a1-qwen4-iq4xs-wiki-ub8.kld`
  (chain, full 64 chunks).  Remote bases `~/gate529/base-a1/qwen4-iq4xs-wiki-ub8.kld` on both
  `fingon`/`halo`; halo 8-chunk chain-pre0 base `~/gate529/base-a1/ch8-chain-pre0.kld`.
- Logs: `~/gate-a1-local/` (local), `~/gate529/logs-a1/` (remote).
- Exact WIP source: branch `a1-exact-wip` in `~/llama.cpp` (commit `69b6f0d86`, tree
  `169d464e775b9494699e051c4d5498a46018b825`); diff saved beside this file.
