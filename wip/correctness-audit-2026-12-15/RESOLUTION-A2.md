# A2 resolution — the Q8_0-up fused hc mixer is exact (bit-identical to the chain) and default ON (r567, 2026-12-19)

**Item:** A2 of `AUDIT.md` / `AUDIT-r542.md` (`LLAMA_FUSED_HC_MIX`, the Q8_0-up fused hyper-connection mixer,
default-on at 0.0226 mean KLD / 93.9 % same-top-p on Qwen4 UD-Q4_K_XL at ub 8 on gfx1100, over the 0.005 / 98.0 %
limits).  The audit's record contradiction was between that Q8_0-up row and the `0.000000 / 100 %` "inject half"
row quoted in `GREEDY-PURITY.md` §61 / `INVARIANTS.md` r309.

**Finding.**  The two numbers are different classes, arms and points, and are now labelled as such: the
`0.0226 / 93.9 %` row is the **Q8_0-up fused mixer class** (Qwen4 UD-Q4_K_XL, Q8_0 down/inject + Q8_0 up, low rank
256) at wikitext `-c 512 -b 512 -ub 8 --chunks 64` on gfx1100; the `0.000000 / 100 %` row is the **BF16-hc class**
(Flash-Next GSQ-IQ3_XXS, BF16 hc weights/up, the BF16 mixer kernel family) at 20 × 512 wikitext `-sm tensor`, where
the fused and chain arms are rounding-level but still flip a greedy near-tie.  Different hc weight type, different up
kernel family and different point; neither is evidence about the other.

**Cause.**  The Q8_0-up fused path hardcoded an 8-warp down/inject reduction order (the chain's
`mul_mat_vec_q_ksplit` uses per-arch nwarps — RDNA4 1 for long K, RDNA3_5 2, RDNA3_0 8 — and a different reduction),
and for low rank 320 (10 Q8 blocks per row, Flash-Next) its rows reducer did not reproduce the chain's two-warp
ksplit mapping (warp 0 blocks 0..7, warp 1 lanes 0..7 blocks 8..9, added per-lane before the butterfly).  Low rank 256
(8 blocks, one warp) already matched the chain's warp butterfly.

**Fix (blocks `0010` + `0012`; no block added or renumbered; tree
`0808beb8a4b77cdc90955a557d5dc67ead85b4df`, derived tip `a4a57ac91`).**
* **Block `0010` (`ggml/src/ggml-cuda/hc-mix.cu`, `ggml/src/ggml.c`, `ggml/include/ggml.h`).**
  `hc_mix_down_dots_exact<NT, NW, BPR>` is shared by Q8_0-up and Q6_K-up with the chain's per-arch `exact_nw`
  (RDNA4 long-K 1 / short-K 8, RDNA3_5 2, RDNA3_0 8), gains an optional per-group `y_v` finisher (one 32-row
  completion counter; one warp quantizes `silu(lo/hc)` for every token with `hc_mix_quant_v_exact`'s arithmetic,
  saving a launch) and templates `BPR = 320` beside `BPR = 256`.  `hc_mix_up_collapse_q8_rows8` becomes
  `hc_mix_up_collapse_q8_exact<NT, QV, Q6K, BPR>` for BPR 8/10: at BPR 10 the lane value is
  `x[a] = d[a] + (a < 2 ? d[8+a] : 0)` before the chain's xor 16,8,4 / xor 2,1 butterfly; BPR 8 is unchanged.  The
  exact Q8_0 path is selected on the default fast shape (lowrank 256/320, inject null or Q8_0, `up_rows && fuse &&
  down_mt`, hc 4); the old Q8_0 A/B knobs (`GGML_CUDA_HC_UP_ROWS=0`, `_UP_PRELOAD=0`, `_MIX_PREQ=0`, `_UP_FUSE=0`,
  `_DOWN_MT=0`) still restore the previous kernels for A/B evidence, and `LLAMA_FUSED_HC_MIX=0` is the chain
  fallback.  The up census adds `band320-rows-exact`.  `ggml.h`/`ggml.c` comments updated.
* **Block `0012` (`src/models/qwen4exp.cpp`).**  Comment-only: `build_hc_mix` records that both the Q8_0-up (A2)
  and Q6_K-up (A1) fused mixers replay the chain bit for bit, with `LLAMA_FUSED_HC_MIX=0` the chain fallback for
  both and `LLAMA_HC_MIX_Q6K=0` for the Q6_K pair.

**Verification (tree `0808beb8a4b77cdc90955a557d5dc67ead85b4df`, derived tip `a4a57ac91`).**
* Qwen4-35B-A3B UD-Q4_K_XL in-domain (`prompts/kld-corpus-35b-in-domain.txt`, `--ctx 2048 --chunks 8 --ub 8`,
  base arm chain, base PPL 2.0112 layer / 2.0113 tensor): default vs chain **-0.000000 / 100.000 % PASS** on both
  2-device `-sm layer` and 3-device `-sm tensor` (pre-A2 baseline 0.007951 / 97.214 % and 0.007472 / 97.617 %).
* Flash-Next STEW675-IQ4_NL (Q8_0 up, low rank 320), wikitext `--ctx 512 --chunks 2 --ub 8`, 3-device `-sm layer`,
  base PPL 2.9821: **-0.000000 / 100.000 % PASS**.
* Remotes: `fingon` gfx1100 Qwen4 UD-Q4_K_M in-domain ctx 2048 ch 2 ub 8 **-0.000000 / 100.000 % PASS**;
  `halo` gfx1151 Qwen4 Q8_0 same point **0.000000 / 100.000 % PASS**.
* Greedy 256-token: Qwen4 UD-Q4_K_XL layer default == chain **1108 `9cf3ea554a81`** and tensor **971
  `ddf47480161c`**; STEW675 layer **436 `01e567764365`** and tensor **438 `f346d80be400`**; remotes `fingon`
  Q4_K_M **922 `29c25dbc361b`**, `halo` Q8_0 **1026 `4166b4906a48`** — default == chain on every arm.
* Oracles: `test-backend-ops -o HC_MIX -o HC_COMBINE_MIX` **23/23** on gfx1201 and both remotes;
  `test-logits-width-probe` Q4_K_XL `P=1024 ub=512` flat + boundary **PASS maxdiff 0**; census non-vacuous
  (`lowrank256-rows8 ... qv=1 w_up=q8_0` / `band320-rows-exact ... qv=0 w_up=q8_0`); `GGML_CUDA_HC_UP_PRELOAD=0`
  control reads `silu-dot-generic` / `band320-unfused`; canonical `gate-prefill-logits.sh` **0.000017 / 99.922 %**.
  `gate-hc-fusions.sh` STEW675 both split states PASS with `mix_op` **HARD** on the exact Q8_0/Q6_K fused-mixer
  classes (soft only for BF16), anchors `fusedmixer/local` chain/mix/all/ops_no_post all **436 `01e567764365`**
  and `fusedmixer/meta` all **438 `f346d80be400`**, post+rms census non-vacuous.  `validate-set.sh` PASS (strict
  21/21 tree `0808beb8…`, closure 0, block syntax 66 == ratchet); `check-rung-file-sets.py --old
  v20-c4b6890f8-r566` 0 unexplained / 1 new; `check-shlib-symbols.sh` 16/16; `check-gen-docs.sh` OK;
  `check-gpu-faults.sh` clean; whole-set `all` build rc 0.
* Performance (`--lazy-mode off`, interleaved old-divergent r566 vs exact r567): Qwen4 UD-Q4_K_XL 2-device layer
  tg64 75.33/75.28 vs 76.17/76.09 (**-1.1 %**), 3-device tensor 100.48/100.97 vs 101.63/101.85 (**-1.0 %**),
  prefill flat/noisy; STEW675 lowrank-320 3-device layer tg64 46.57/46.93 vs 46.10/46.26 (**+1.2 %**), pp512
  2555.53/2552.39 vs 2546.12/2534.37 (+0.5 %).  Remotes: `fingon` gfx1100 Q4_K_M tg64 134.38/134.15 vs
  131.44/134.22 (flat/slightly better, pp128 1696/1776 vs 1624/1790), `halo` gfx1151 Q8_0 tg64 47.17/47.12 vs
  49.30/49.30 (**-4.4 %**, pp128 880/866 vs 860/856 +1.7 %) — the iGPU exact-spread cost matches A1's -4.2 %.

Full record: `benchmarks/2026-12-19-hc-mix-q8-exact.md`; `INVARIANTS.md` r567; `DIAGNOSTIC.md` §7.4/§59;
`ENVIRONMENT.md` §7.4/§59; `GREEDY-PURITY.md` §61/§123; `patches/README.md` 261219.001; `WORKLOG.md` 261219.001;
raw logs `~/gate-a2-local/` and `~/gate529/{logs-a1,bases-a2}/a2-*`.

**A5–A6 and the remaining policy/record items remain open under `TODO` #474; this resolves A2 only.**
