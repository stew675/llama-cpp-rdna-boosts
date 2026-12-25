# RESOLUTION — PR #636 integrated in r633

Accepted and folded into existing blocks `0001` + `0007` only; no block added, renumbered or retired.
Released as `v20-9c6a37dab-r633` (tree `07cd7a97e32c7e92e18aa5bcc6c72382027f9385`, derived tip `f725d04d9`).

**Assessment.** The mechanism is sound and the submitted patches applied cleanly to the r632 tree. The
contribution's gfx1100 measurements reproduce on Linux ROCm 10.2 (`fingon`, RX 7900 XTX) and the codegen-only
claim is confirmed: width probe P=4096 ub=512 KV=iq4_nl on and off has identical arm hashes, `MUL_MAT` for
Q4_K/Q5_K/Q6_K/IQ4_NL passes on/off, and Glimmer 1.5 30B Q4_K_XL + DFlash2 (`n_max 15`) reads one greedy text
(`918 chars sha=9c7d38614880`) and one acceptance (`89/89`, mean len 15.83) on/off.

**Broader applicability (investigated as requested).** The few-row MMQ WMMA occupancy limit (9 waves for
Q4_K/Q5_K/IQ4_NL, 6 for Q6_K) wins on RDNA3_5 (`halo`, gfx1151) and RDNA4 (`primary`, gfx1201) too:
Glimmer llama-bench pp9/pp12/pp16 read gfx1201 247.96/325.49/418.40 vs 215.29/283.18/364.76 t/s (+15.2 / +14.9 /
+14.7 %) and gfx1151 110.76/146.53/193.38 vs 97.30/128.88/170.18 t/s (+13.8 / +13.7 / +13.6 %). Q5_K_M, Q6_K
and IQ4_NL also gain on gfx1201/gfx1151 (or stay neutral); gfx1100 pp1..pp16 improves from pp2 (+3.4 %) to
pp16 (+15.3 %). The Q4_K MMVQ 6-wave arm is RDNA3_0-specific: enabling it on RDNA4/RDNA3_5 as-is regressed
W=1..8, and the submitted code hardcoded `MMVQ_PARAMETERS_RDNA3_0` while computing `rows-per-block` (which
broke gfx1201 width purity under a naive guard broadening); the integrated form computes the active device's
table id and keeps that arm RDNA3_0-only.

**Adaptations.**
1. Folded by owning block: `common-rdna-host.cuh` helper + census go to block `0001`; the few-row WMMA wide
   kernel, Q4_K MMVQ wide kernel and dispatch go to block `0007`.
2. The WMMA arm is enabled on RDNA3_0, RDNA3_5 and RDNA4; the wide kernel is a separate COPY so the existing
   <=8-column kernel's codegen is untouched. The Q4_K MMVQ arm stays RDNA3_0 only, with its `rows-per-block`
   lookup using the active device table.
3. Switch renamed to `GGML_CUDA_RDNA_FEW_WAVES` (the submission's `GGML_CUDA_RDNA3_FEW_WAVES` no longer
   describes the RDNA3.5/RDNA4 coverage); default on, `=0` restores the default-occupancy kernels. Added the
   presence-only `GGML_CUDA_RDNA_FEW_WAVES_LOG` census so a value-neutral kernel selection is observable.
4. Added gate **80** `scripts/gate-rdna-few-waves.sh` (census/kill-switch, op matrix, width probe on/off, DFlash
   greedy text, GPU journal) and registered the exact mechanism in `scripts/numeric-defaults.tsv`.
5. Documented in `DIAGNOSTIC.md` §66 / `ENVIRONMENT.md` §66; recorded in `INVARIANTS.md` r633,
   `CONTRIBUTORS.md` (`@Radu0120`, `register`), `patches/README.md`, `MANIFESTS.md`, `WORKLOG.md` 261225.007,
   `benchmarks/2026-12-25-pr636-rdna-few-waves.md`.

**Validation on the integrated tree (`07cd7a97e32c7e92e18aa5bcc6c72382027f9385`).** Gate 80 PASS on gfx1201
(`rdna-few-waves: mmq_few_wmma type=q4_K max_waves=9`, kill switch silent, MLU_MAT q4_K/q5_K/q6_K/iq4_nl
on/off 174/116/96/98, width probe identical, DFlash `9c7d38614880`, GPU journal clean); reaching prefill-logit
A/B vs `GGML_CUDA_RDNA_FEW_WAVES=0` `0.000000 / 100.000 %` (base PPL 10.5448), canonical `0.000000 / 100.000 %`;
`scripts/validate-set.sh` PASS; whole-set `all` build rc 0; `check-shlib-symbols.sh` 16/16;
`check-gen-docs.sh` PASS; cross-arch final builds on gfx1100 (`fingon`) and gfx1151 (`halo`); DFlash text and
acceptance identical on all three; full record `WORKLOG.md` 261225.007.
