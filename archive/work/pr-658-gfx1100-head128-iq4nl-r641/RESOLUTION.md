# PR #658 resolution -- RDNA3_0 head-128 GQA-16 attention also for iq4_nl K/V (r650, 2026-12-26)

**Outcome:** accepted, adapted and integrated into existing block `0016` (no block added, renumbered or
retired); **opt-in, default OFF** behind `GGML_CUDA_ATTN_RDNA3_IQ4NL=1` (the q8_0 arm stays default ON).
The PR branch was merged into `main` first (commit `1194421c`, `wip/gfx1100-head128-iq4nl-r641/`), giving the
submitter the formal merged-PR acknowledgement, then the adapted code was folded by line ownership and the
submission directory was moved whole here (no stub).

## What shipped

- `ggml/src/ggml-cuda/fattn-prefill-rdna3.cu` (block `0016`): the RDNA3_0-only head-128 GQA-16 WMMA
  attention kernel also reads `iq4_nl` K/V (K and V must have the same type; prefill `n_q >= 192`,
  decode/verify `n_q <= 8` with `K->ne[1] >= 64`).  The per-cache-type loader struct (`p3_src<GGML_TYPE_IQ4_NL>`)
  reads an 8-byte unit holding two 8-value halves of the row and looks up `kvalues_iq4nl` in registers with
  `v_perm_b32` (entries biased +128, the same idiom as `ggml_cuda_fattn_dequantize_iq4_nl_chunk` from r614);
  the score math, mask bias and fixed 96-part decode split are unchanged.  `GGML_CUDA_ATTN_RDNA3_IQ4NL` is
  value-gated (`1` enables, unset/`0` leaves the default path); the existing `GGML_CUDA_PP_ATTN_RDNA3` /
  `GGML_CUDA_DEC_ATTN_RDNA3` kill switches still disable the whole kernel.
- `tests/test-backend-ops/attention.cpp` (block `0016`): the r638 head-128 GQA-16 cases extended to `iq4_nl`
  (packed and derived masks, prefill/multi-stream) plus `iq4_nl` decode/verify widths 1/4/8 with both mask forms.

## Policy adaptation

The contributor's register table read iq4_nl prefill KLD 0.01332 / same-top-p 95.82 % and decode 0.01408 /
95.20 % vs switch off.  Reproduced independently on gfx1100 (`fingon`, Linux/ROCm 10.2, Glimmer 1.5 30B
UD-Q4_K_XL, `--kv iq4_nl`, default off vs `GGML_CUDA_ATTN_RDNA3_IQ4NL=1`): prefill `--ctx 2048 --chunks 8
--ub 1024` mean KLD **0.011273** / **95.601 %** (base PPL 5.4199), decode `--ctx 512 --chunks 8 --ub 8`
mean KLD **0.010155** / **94.608 %** (base PPL 7.6501).  Both exceed the delivery's default-on fidelity
limits (0.005 / 98.0 %), so the maintainer's decision (2026-12-26) is: ship as **opt-in, default OFF** and
document it in `HIGH-SPEED.md` as a speed-at-cost-of-fidelity mechanism.  Register rows
`r650-pp-attn-rdna3-iq4nl` / `r650-dec-attn-rdna3-iq4nl` are `opt-in` + `reported`.

## Validation (Linux / ROCm 10.2)

- gfx1100 (`fingon`): whole-set `all` build rc 0; gate **84** PASS (default-off iq4_nl text ==
  `GGML_CUDA_PP_ATTN_RDNA3=0`, opt-in width probe PASS with moved arm hashes, `test-backend-ops -o
  FLASH_ATTN_EXT -p iq4_nl` 398/398 with the opt-in on, full `FLASH_ATTN_EXT` matrix PASS); `llama-bench`
  `pp32768` `iq4_nl` **1051.11 -> 1136.12 t/s (+8.1 %)** on vs off (the contributor's +7 % order).
- gfx1201: whole-set `all` build rc 0; gate **84** PASS (opt-in inert on non-RDNA3_0); canonical
  `gate-prefill-logits.sh` **0.000000 / 100.000 %** (default off unchanged).
- gfx1151 (`halo`): whole-set `all` build rc 0; coherence and gate 84 non-RDNA3_0 inertness PASS.
- `scripts/check-offline-tests.sh` PASS (4 environment-exempt tests); `scripts/validate-set.sh` PASS (strict 21/21, tree `25f593e5d5885204cd6e305477eaa4ca7798f058`,
  closure 9 within ratchet 32, block syntax 74 within 76, rung 0 unexplained / 1 new env, hub churn 0,
  credit 0 debt, numeric register 37 rows).

The contributor's Windows 11 / ROCm 10.3a arms (64K..120K depth sweep and 4-token step timings) remain
theirs; the Linux reproduction verifies the mechanism, width purity, op matrix and the prefill speed order.
