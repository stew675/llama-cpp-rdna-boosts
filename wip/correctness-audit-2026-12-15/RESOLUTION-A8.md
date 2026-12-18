# A8 resolution — non-RDNA4 generic BF16 MMB dense reverts to opt-in (r556, 2026-12-18)

**Item:** A8 of `AUDIT-r542.md` (non-RDNA4 generic BF16 MMB dense path, default-on on RDNA3/RDNA3_5,
measured FAIL on both gfx1100 and gfx1151; deferred in `wip/rdna3-mmb-bf16-precision/` at r532).

**Finding.**  At the confident 27B Q5_0 GDN point (`prompts/kld-corpus-35b-in-domain.txt`, ctx 2048 x 8 chunks,
ub 2048, 1 device, `ROCBLAS_USE_HIPBLASLT=0`, base arm `GGML_CUDA_MMB=0`, base PPL 2.5097, base sha256
`1a152bba...`) the r555 default reads **mean KLD 0.015982 / same-top-p 96.848 %** on both `fingon` (gfx1100)
and `halo` (gfx1151), over the 0.005 / 98.0 % limits.  The separate `Q6_K output.weight` residual recorded
at r532 (0.002015 / 97.923 %) is the same generic tile serving every quantized type.

**Decision (per the session brief: revert the default when disabling restores passing numerics).**
The non-RDNA4 generic BF16 dense path is **opt-in** (`GGML_CUDA_MMB_DENSE=1` restores the pre-S10 gfx11 path,
`GGML_CUDA_MMB_DENSE_TYPES=<csv>` individual types; `=0` forces it off).  `mmb_dense_flag()` now defaults
false on every arch and `mmb_dense_tmask()` returns 0 on non-RDNA4 instead of `~0ull`; RDNA4's Q4_1 set,
the RDNA4 exact per-32 Q5_0/IQ3_S/Q8_0/IQ4_NL paths and the routed/HC paths are untouched.

**Verification (r556 tree `ece7480…`, derived tip `44bdd6682`; both gfx11 boxes):**
* default vs same-tree `GGML_CUDA_MMB=0`: **-0.000005 / 100.000 % PASS** on both boxes;
* `GGML_CUDA_MMB_DENSE=1` vs the same base: **0.015982 / 96.848 % FAIL** on both boxes (the recorded cost is
  preserved on the opt-in arm);
* `GGML_CUDA_MMB_LOG=1` generic dense launches: default 0, opt-in 80 (cap); greedy text default == `MMB=0` ==
  opt-in `595 chars sha=4851e9241294` on both; `test-backend-ops -o MUL_MAT type_a=q5_0` passed both;
* performance (`--lazy-mode off`, 2 interleaved rounds): gfx1100 pp512/2048/4096 **-1.9 / -3.6 / -3.5 %**,
  gfx1151 **-23.1 / -7.4 / -8.0 %** against the opt-in path;
* local RDNA4: canonical prefill-logit **0.000017 / 99.922 %**, `gate-mmb-fp8` and `gate-mmb-i8` PASS,
  `validate-set.sh` PASS, whole-set `all` build rc 0, `check-shlib-symbols.sh` 16/16, GPU journal clean.

Full measurements, reproduce commands and performance tables:
`benchmarks/2026-12-18-rdna3-mmb-bf16-dense-default-off.md`; `INVARIANTS.md` r556;
`DIAGNOSTIC.md` §10.2/§10.3; `ENVIRONMENT.md` §10.2/§10.7/§10.8; `patches/README.md` 261218.008;
`WORKLOG.md` 261218.008; `archive/work/rdna3-mmb-bf16-precision/`.

**A1-A3, A5-A7 and the policy/record work remain open** under `TODO` #474; this resolves A8 only.
