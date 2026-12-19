# Correctness-divergence re-audit -- r542 (2026-12-15)

**Prior audit:** `AUDIT.md` (base `4c391996`, `v19-8e821c729-r527`).
**This audit:** release `v20-8e821c729-r542`, tree `a345d810baeaff9003d4f1e342f950b18703a34b`,
tip `e67e6526c` (commits `r528`-`r542`, i.e. everything landed after the prior audit's base).
**Scope:** a documentation audit of the current records. This re-audit re-reads the delivery's own
written records and current default initializers. No kernel was rebuilt, no gate was re-run, no
delivery file was changed. Where the records contradict each other, that is reported rather than
resolved by guess.

---

## 1. Summary

The period r528-r542 made real correctness progress. Several default-on divergences were **fixed
or retired**:

* the RDNA3_5 few-row MMQ WMMA exception (a width-dependent decode/verify violation) was deleted
  (`r531`);
* the Q8_1 block sum was corrected to `d * sum(q)` across every delivery Q8_1 writer (`r537`),
  closing a default-on fused-MoE divergence the original audit did not catch;
* RDNA4's default IQ4_NL, Q5_0 and IQ3_S dense paths were replaced with exact per-32 `Q8_1 x
  INT8-WMMA` paths (`r530`/`r532`/`r533`), retiring three default-on BF16 dense divergences on
  RDNA4;
* the legacy RDNA4 IQ4_NL `hc_gate_mix` BF16-epilogue divergence at `T >= 2048` was replaced by an
  exact INT8 path (`r536`), and BF16 gatemix was kept opt-in (`=2`) because it sits over the limits;
* a batch of non-numeric correctness fixes landed: alignment guards (`r528`), activation-cache key
  and capacity fixes (`r529`), issue #538's unified-KV compaction / GDN mixed-batch isolation /
  `--spec-type none` reset (`r540`), Win32 fixes (`r541`), and the test-only macro-brace fix and
  gate (`r542`).

**However, none of the original Tier A items (A1-A7) was triaged or changed.** All seven still have
their default-on setting and their over-limit record. One new default-on over-limit divergence
appeared in the records as a consequence of scoping the RDNA4 fixes: the **non-RDNA4 generic BF16
MMB dense path** (A8 below), measured FAIL on both gfx1100 and gfx1151 and deferred to
`wip/rdna3-mmb-bf16-precision/` with no `TODO.md` item. The original audit's documentation
contradictions are also all still open, and none of its §6 policy recommendations has been
implemented.

---

## 2. What changed since the prior audit (r527 -> r542)

### 2.1 Correctness fixes that retired default-on divergences or bugs

| Rev | Change | Correctness effect |
|---|---|---|
| r531 | RDNA3_5 few-row MMQ WMMA exception removed; RDNA WMMA arm and `GGML_CUDA_MMQ_FEW_WMMA` deleted | Fixed a live default-on width-band impurity the prior audit did not list: on r530 an unpinned width probe failed on gfx1151 (`Qwen3.6-27B-Q6_K` worst 0.172496 flat / 0.262796 boundary; `Qwen3.8-27B-UD-Q4_K_XL` 0.621185) because W=1..5 took MMVQ and W=6..8 took WMMA. After removal all three arches read PASS maxdiff 0. |
| r530, r532, r533 | Exact per-32 `Q8_1 x IQ4_NL` / `x Q5_0` / `x IQ3_S` INT8-WMMA dense GEMMs and fused GLU become default-on on RDNA4 (`GGML_CUDA_MMB_IQ4NL_I8`, `_Q50_I8`, `_IQ3S_I8`) | Replaced RDNA4 default BF16 dense paths that were over the limits (0.016157 IQ4_NL tall shape on the contributor's requant; 0.016190 / 97.654 % Q5_0; 0.031992 / 96.579 % IQ3_S) with exact paths (0.000000 / 100.000 % against `MMB=0`, fused chains 0.000001 / 100.000 %). **RDNA4 only**; non-RDNA4 is unchanged and is new finding A8. |
| r536 | Generalized `hc_gate_mix`: `LLAMA_HC_GATEMIX=1` default | On RDNA4 the exact `Q8_1 x INT8-WMMA` path serves IQ4_NL/Q8_0 with live F32 `xn` and fixes the legacy IQ4_NL BF16-epilogue divergence at `T >= 2048` (r535 default 83 chars `894070e522f7` vs mode 0 82 chars `7a8734a9f1a6`; r536 default == mode 0). RDNA4 BF16 stays opt-in `=2` because it reads 0.022542 / 94.706 % (over limits). On RDNA3/RDNA3_5 the generalized path is default-on at `mmb_min_t()` (512), measured neutral (`0.000001 / 100.000 %` gfx1151, `-0.000002 / 100.000 %` gfx1100, +3.5 / +1.7 % pp2048); RDNA3_0's gatemix default flips 0 -> 1. |
| r537 | Q8_1 block sum corrected to `d * sum(q)` across all delivery Q8_1 writers (blocks `0003`/`0004`/`0006`/`0007`/`0010`/`0011`) | Closed a default-on divergence the prior audit missed: the fused MoE gate/up+GLU 1-token path published the raw float sum, so down types reading `ds.y` (Q4_0/Q5_0 family) saw a different activation from the unfused path (Flash-Next UD-IQ4_XS: 0.014080 / max 0.316683 / same-top-p 94.118 % unpatched -> 0.000001 / max 0.000052 / 100.000 % fixed). The same-class sweep fixed eight further writers. HC-fusion anchors re-derived. |
| r528, r529 | Pointer-alignment guards for RDNA4 MoE/MMB predicates; activation cache keyed on `(root, data, K, T, kind)` with preserved `cap_bytes` | Robustness correctness (misaligned views decline to MMQ instead of issuing unaligned loads; stale cache entries/capacity shrinkage fixed). No arithmetic change. |
| r540 | Issue #538: unified-KV solo compaction, hybrid/GDN mixed-batch ubatch isolation, `--spec-type none` reset | Fixed solo-after-concurrent request divergence and recurrent-state batch dependence. Residual: a prefix computed while a neighbour is resident still carries the documented `--kv-unified` placement effect (`GREEDY-PURITY.md` §38); strict reproducibility still requires `--no-kv-unified`. |
| r534 | MTMD_MMAP: CPU multimodal projector mapped from its file, default on | Memory/IO change only, byte-identical reply; the submission's misalignment fallback abort was fixed in the fold. |
| r538 | GDN MTP verify-step launch folds (8 default-on kill switches) | Verified bit-identical by construction/measurement: text ON == all-off, width probe `maxdiff_vs_W8=0` on all three arches, KLD gate recorded. Not a divergence. |
| r539, r541, r542 | WDDM shared-memory accounting and TDR headroom guards; Win32 `compute_split` compile fix and WDDM non-P2P staged peer copies; `test-arg-parser` brace-init parenthesization plus `check-macro-brace-init.py` | Platform/test correctness. Linux-neutral (r541/r542 proved neutral by preprocessor/token stream or by test-only scope). |
| r535 | Optional `0100` two-lane prefill promoted to official block `0019`, **off by default** behind `--two-lane-prefill` / `-tlp` | No default numeric change; `optional/` is now empty. |

### 2.2 New default-on exact paths (delimiting the class; not divergences)

* `GGML_CUDA_MMB_IQ4NL_I8`, `_Q50_I8`, `_IQ3S_I8` (RDNA4) are exact controls measured at
  0.000000 / 100.000 % against stock MMQ, with fused-vs-unfused <= 0.000001.
* `LLAMA_HC_GATEMIX=1` RDNA4 IQ4_NL/Q8_0 path measured `-0.000000 / 100.000 %` (Flash-Next IQ4_NL)
  and `0.000001 / 100.000 %` (Qwen4 UD-Q4_K_XL) against `LLAMA_HC_GATEMIX=0`.
* The r538 GDN MTP verify folds read identical ON/OFF text and width-probe `maxdiff 0`.
* The r537 Q8_1 correction made the affected fused paths match the unfused/CPU reference.

---

## 3. Original Tier A findings: status at r542

**All seven remain default-on with their original over-limit records. None was triaged.** No
default initializer for A1-A7 changed between r527 and r542.

| ID | Mechanism | Default at r542 | Documented result | Status |
|---|---|---|---|---|
| A1 | `LLAMA_HC_MIX_Q6K` | **on** (`=0` chain; `patches/0012` static initializer returns true when unset) | KLD 0.0225-0.0239 / ~93.8 % | **OPEN, unchanged** (numeric arm / re-baseline, r514) |
| A2 | `LLAMA_FUSED_HC_MIX` | **on** (`cparams.fused_hc_mix = true`, env-overridable) | 0.0226 / 93.9 % on UD-Q4_K_XL; also 0.000000 / 100 % on BF16-hc for the inject half | **OPEN, unchanged**; the two readings are still unreconciled |
| A3 | `LLAMA_FUSED_DSV4_HC_PRE` / `_POST` | **on** / `meta_split_active` (split-dependent) | 0.021542 / 95.814 % (IQ4_NL 40 chunks), 0.027936 / 96.471 % (10 chunks); 0.013217 / 96.392 % and 0.013198 / 96.186 % on BF16-hc; 0.015568 / 96.451 % wikitext | **OPEN, unchanged.** r536's exact RDNA4 gatemix path should replace the divergent legacy epilogue on RDNA4 IQ4_NL/Q8_0 shapes where it fires, but the pre/post defaults, the split-dependent POST default and the older numeric-arm records remain for other classes/splits. |
| A4 | `GGML_CUDA_MOE_KQ_F16` | **on** since r494 (`=0` restores int8 MMQ) | Default flip A/B 0.024373 / 94.941 % at an unconfident point (base PPL 8.04) against control 0.028083 / 93.882 %; PPL direction only (6.4835 vs 6.5028, inside +-0.17 SE) | **OPEN, unchanged.** Still no confident-point KLD A/B. |
| A5 | `LLAMA_SEQPAR` | **on** Linux/non-Windows, **off** `_WIN32`; BF16 gather wire default | 0.014184 / 96.373 % (control 0.013587 / 96.225 %); F32 wire 0.010644 / 96.833 % but -2.1 % | **OPEN, unchanged** (documented family-switch + lossy wire trade) |
| A6 | `GGML_CUDA_MMB_TINY_BF16_XH` / `GGML_CUDA_MMB_BF16_DENSE` | **on** / **on** on RDNA4 while `ROCBLAS_USE_HIPBLASLT=0` | TINY 0.014143 / 96.402 %; pinned switch 0.013781 / 96.427 % | **OPEN, unchanged**; HC16 is still default-off with the explicit never-default rationale |
| A7 | `GGML_CUDA_MMB_ROUTED` | `0` on RDNA3_0/RDNA4, **`1` elsewhere** | IQ4_XS 0.007396 / 96.667 % (over limits, no worse than control 0.010867 / 93.333 %); IQ4_NL 0.001836 / 99.216 % | **OPEN, unchanged** |

---

## 4. New Tier A finding

### A8. Non-RDNA4 generic BF16 MMB dense path (RDNA3 / RDNA3_5) -- default-on, measured FAIL

* **Default:** on for non-RDNA4. `mmb_dense_flag()` is true there and `mmb_dense_tmask()` returns
  `~0ull`, so the generic BF16 dequantizing dense tile (`mmb_dense_kernel`) serves **every**
  quantized type (Q5_0, Q6_K, Q5_K, Q4_K, Q4_1, Q5_1, Q3_K, Q8_0, IQ*, MXFP4, NVFP4, ...). The
  r530/r532/r533 exact paths are RDNA4-only; the non-RDNA4 behaviour is unchanged from r531.
* **Documented result:** on a 27B Q5_0 requant (`-c 2048 --chunks 8 -ub 2048`, corpus
  `prompts/kld-corpus-35b-in-domain.txt`, `ROCBLAS_USE_HIPBLASLT=0`, base arm `GGML_CUDA_MMB=0`):
  - gfx1100 (`fingon`) and gfx1151 (`halo`) both read mean KLD **0.015982 / 96.848 %** (FAIL the
    0.005 / 98.0 % limits; base PPL 2.5097, identical base sha256 on both);
  - with Q5_0 already routed to MMQ, the `Q6_K output.weight` GEMM alone leaves a separate
    **0.002015 / 97.923 %** residual (under the 0.005 mean limit but under the 98.0 % top-p floor
    by 0.077) on both;
  - IQ3_S is the same class (the r533 record notes the generic BF16 IQ3_S path is unchanged on
    non-RDNA4).
* **Why not fixed:** routing Q5_0 to MMQ costs pp512/2048/4096 **-0.9 / -3.5 / -3.4 %** on gfx1100
  and **-19.8 / -8.7 / -8.9 %** on gfx1151; the maintainer scoped r532 to RDNA4 and deferred a fix
  to a follow-up session on the gfx11 boxes.
* **Record:** `wip/rdna3-mmb-bf16-precision/README.md` (OPEN, deferred 2026-12-15), `INVARIANTS.md`
  r532/r533, `WORKLOG.md` 261215.009/261215.011, `DIAGNOSTIC.md` §10.8/§10.9. **No `TODO.md` item
  exists** (correct per AGENTS.md: not created without approval).
* **Status:** **OPEN, new.** This is now the clearest live default-on divergence: it is measured
  FAIL on both non-RDNA4 delivery arches and is shipped by default today.

---

## 5. New Tier B / C items and watch notes

* **B9 (new, exact controls):** RDNA4 `GGML_CUDA_MMB_IQ4NL_I8`, `_Q50_I8`, `_IQ3S_I8` -- default-on,
  0.000000 / 100.000 % against stock MMQ, fused chains <= 0.000001. RDNA4-scoped.
* **B10 (new, default-on with a watch note):** `LLAMA_HC_GATEMIX=1` on RDNA3/RDNA3_5 generalized
  path uses BF16-WMMA arithmetic and is default-on at `T >= 512` (includes BF16-weight gatemix).
  Measured neutral only on two Qwen4 points (`0.000001 / 100.000 %` gfx1151, `-0.000002 / 100.000 %`
  gfx1100); the same arithmetic class as A8's non-RDNA4 BF16 dense debt. No KLD record on the
  gfx11 boxes beyond those two models.
* **B11 (new, exact):** r538 GDN MTP verify-step folds (8 default-on kill switches) -- bit-identical
  by measurement (text ON == all-off; width probe maxdiff 0; three arches).
* **B12 (new, exactness fix):** r537 Q8_1 block-sum correction -- now matches the unfused/CPU
  reference; hc-fusion anchors re-derived.
* **C12 (new, correctly opt-in):** `LLAMA_HC_GATEMIX=2` (RDNA4 BF16 and extended generalized arm)
  -- over limits at 0.022542 / 94.706 % on Flash-Next GSQ-RCO-IQ3_S, kept explicit opt-in; pinned
  `HLT=0` reads 0.000000. `--two-lane-prefill` / `-tlp` (block `0019`) is off by default.
* Original Tier B/C items B1-B8 and C1-C11 are unchanged in default and classification.

---

## 6. Documentation contradictions / open questions: status at r542

| # | Item | Status at r542 |
|---|---|---|
| 1 | DSV4 HC pre/post numbers disagree across records (0.021542/95.814 % and 0.027936/96.471 % on Flash-Next IQ4_NL vs 0.013217/96.392 %, 0.013198/96.186 %, 0.015568/96.451 % on BF16-hc/wikitext) | **STILL OPEN.** No reconciliation table by (class, point, arm). r536 adds a third measurement context (exact gatemix path on RDNA4 IQ4_NL/Q8_0) without reconciling the old rows. |
| 2 | Q8_0 fused mixer reported as 0.0226 / 93.9 % on UD-Q4_K_XL and as 0.000000 / 100.000 % on the BF16-hc class | **STILL OPEN.** Both citations remain; the class/arm distinction is still not explicit in the 0.0226 citation. |
| 3 | `GGML_CUDA_MOE_KQ_F16` has 0.000000 / 100 % for its four hunks and 0.024373 / 94.941 % for the default flip in the same release | **STILL OPEN.** `WORKLOG` 261212.001 still carries the flip A/B; the r494 benchmark table still carries only the hunk purity. No single table puts both together. |
| 4 | `DIAGNOSTIC.md` §6 `q8ce` row says the wire is "still BELOW the 98.0 % same-top-p floor either way" while quoting 98.196 -> 98.549 % against `ce` | **STILL OPEN.** Wording unchanged in both `DIAGNOSTIC.md` §6 and `INVARIANTS.md` r504; the quoted top-p values are above, not below, 98.0 %. |
| 5 | `GGML_CUDA_MMB_TINY_BF16_XH` default-on vs `GGML_CUDA_MMB_HC16` default-off ("a divergent-numerics feature is never a default") | **STILL OPEN.** The distinction (pinned-mode family switch vs HC16 numerics arm) is still not stated. r536 adds another arch-scoped use of the rule: its invariant says BF16 gatemix is never default-on on RDNA4 (over limits under `HLT=1`), while the RDNA3/RDNA3_5 generalized default includes the BF16 weight class. |
| 6 | `LLAMA_SEQPAR` default differs by platform (on non-Windows, off `_WIN32`) | **STILL OPEN, by design.** The platform reason is documented (`ENVIRONMENT.md` §21); consumers comparing default numerics across platforms can still get different answers. |
| 7 | `GGML_CUDA_MOE_KQ_F16` default is RDNA4-only in reach; docs rows do not state the reach beside the default | **PARTIALLY ADDRESSED.** The §53 prose in `ENVIRONMENT.md` and `DIAGNOSTIC.md` now names RDNA4, but the table row for `GGML_CUDA_MOE_KQ_F16` still does not state the arch reach beside its default. |

---

## 7. Recommendations from the prior audit: status

| Prior recommendation | Status at r542 |
|---|---|
| 1. Set one explicit policy for default-on numeric changes (approximate/lossy over limits => default-off; exact reordering => family-switch record; numeric arm => explicit maintainer exception) | **NOT DONE.** No policy edit in `AGENTS.md`, `GREEDY-PURITY.md` or `DIAGNOSTIC.md`. The contradiction between "default-on beneficial features" and "divergent-numerics is never a default" persists; A1-A7 remain. |
| 2. Triage Tier A explicitly (A1-A7: default-off or recorded exception) | **NOT DONE.** All seven unchanged. The new A8 was deferred into `wip/rdna3-mmb-bf16-precision/` by maintainer decision, with no TODO. |
| 3. Re-measure confident points for A2/A3/A4 and reconcile the contradictory records | **NOT DONE.** No new KLD/PPL table for A2/A3/A4; r536 measured the exact RDNA4 gatemix points only. |
| 4. Gate instrumentation: record command, base/control PPL, gate mode, hard-vs-reported per numeric arm; check that a default-on mechanism over limits names its exception | **NOT DONE.** New gates added in the period (`gate-mtmd-mmap.sh`, `gate-gdn-verify-folds.sh`, the long-prompt `gate-hc-fusions.sh` section, `check-macro-brace-init.py`) do not add this instrumentation or check. |
| 5. Keep the default-off list enforced | **DONE / holding.** Existing lossy arms remain off (`MMB_FP8`, `MMB_I8`, `q8ce`, `MOE_KQ_F16_IQ`, `MMB_HC16`, `WMMA_MMVQ`, `RMS_NORM_VEC`, etc.); the new RDNA4 BF16 gatemix arm is correctly opt-in (`=2`) and documented over limits; the new default-on dense arms are genuinely exact at 0.000000 / 100.000 %. The exception is A8 on non-RDNA4. |

---

## 8. What remains to be fixed / decided

1. **A8 (non-RDNA4 generic BF16 MMB dense).** Default-on and measured FAIL on both gfx1100 and
   gfx1151. Needs a decision on `wip/rdna3-mmb-bf16-precision/`: an exact gfx11 path (16-byte
   fragment layout), per-type MMQ fallback with its measured prefill cost, or a documented
   acceptance with calibrated limits. Until then it is the largest concrete default-on divergence
   in the delivery.
2. **Triage A1-A7.** For each: default-off (`=1` opt-in), or an explicit maintainer exception record
   with a confident-point KLD/PPL table and a visible switch. A4 additionally needs a confident-point
   flip A/B (the existing 0.024373 point has base PPL 8.04 and is explicitly unconfident).
3. **Write the default-on numeric policy (recommendation 1)** and resolve the "BF16 never default-on"
   arch scoping raised by r536 (RDNA4 opt-in vs RDNA3/3.5 default-on generalized path).
4. **Reconcile the documentation contradictions (§6.1-§6.5):**
   - one table per class/point/arm for DSV4 HC pre/post;
   - class/arm label on the Q8_0 fused mixer's two numbers;
   - one table pairing the r494 hunk purity (0.000000) with the default-flip A/B (0.024373);
   - fix the `q8ce` `DIAGNOSTIC.md` §6 / `INVARIANTS.md` r504 "below the 98.0 % floor" sentence or
     the numbers it cites;
   - state why `MMB_TINY_BF16_XH` is exempt from the HC16 never-default rule (pinned-mode family
     switch) and state `MOE_KQ_F16`'s RDNA4-only reach in its table row.
5. **Gate/evidence instrumentation (recommendation 4):** record the exact command, base PPL, control
   PPL, gate mode and hard-vs-reported per numeric arm, and add a check that a default-on mechanism
   whose recorded reaching point exceeds 0.005 / 98 % must name its exception.
6. **Issue #538 residual (documented, not a new defect):** a prefix computed under `--kv-unified`
   while a neighbour was resident still carries the §38 placement difference; strict reproducibility
   still needs `--no-kv-unified`. Decide whether that remains accepted.
7. **Validation debt on the current tree:** r541's record says cross-arch `fingon` was unreachable and
   `halo` was not run; r542 is test-only and did not run cross-arch either. The r538/r540 cross-arch
   arms were partial (gfx1100 unavailable in r540). `LLAMA_HC_GATEMIX=1`'s RDNA3/3.5 generalized
   default is validated on only two model points. These are the open validation gaps on r542.
8. **Housekeeping:** `archive/work/correctness-audit-2026-12-15/` is not indexed in `wip/CAMPAIGNS.md`
   (the original audit has no `WORKLOG.md` entry either); `rdna3-mmb-bf16-precision/` is indexed.

---

## 9. Boundary of this re-audit

* No file under `patches/`, `rdna-boosts-all.patch`, `release.json`, `optional/`, `beta/`,
  `benchmarks/`, `ENVIRONMENT.md`, `DIAGNOSTIC.md`, `GREEDY-PURITY.md`, `INVARIANTS.md`,
  `MANIFESTS.md`, `TODO.md`, `WORKLOG.md`, or `wip/CAMPAIGNS.md` was modified.
* Only this `archive/work/correctness-audit-2026-12-15/AUDIT-r542.md` file was created.
* Findings are based on the repository's own written records and current default initializers; no
  live measurement was re-run. Where the records disagree, that is recorded in §6.
