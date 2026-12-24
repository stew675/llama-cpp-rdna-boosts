# RESOLUTION — PR #624, script-balanced multilingual `--spec-draft-mtp-vocab` subset, promoted r623

**Status: PROMOTED (2026-12-24, r623).**  Contributor PR #624 (`@zhq445078388`) adds the pure planner
`src/llama-mtp-vocab-plan.h` (ASCII/Latin 50 %, CJK 45 %, other 5 % after control/user-defined and byte tokens,
legacy `id < N` prefix when the vocabulary has no CJK tokens or `LLAMA_MTP_VOCAB_BALANCED=0`) and wires it into the
untrimmed `--spec-draft-mtp-vocab N` subset builder, with the subset cache key `(n_keep, balanced, buft)` and a
batched `ggml_backend_tensor_get_n` row gather.  The `d2t`-trimmed arm is unchanged; `N = 0` (the default) changes
nothing.  Kill switch: `LLAMA_MTP_VOCAB_BALANCED=0` restores the legacy prefix selector.

**Assessment.**  Mechanism sound and claims substantially accurate.  The Chinese OOV/fallback fix reproduces on
the local Qwen3.8-27B tokenizer (248,320 rows: 140,071 ASCII / 55,571 CJK / 52,146 other / 289 fixed): at
`N = 98,304` the Chinese prompt OOV is 0/52 balanced vs 18/52 legacy (0 vs 1 fallback flips), and the 27B 1-GPU
decode reads 59.2 t/s balanced against 54.8 legacy-fallback / 54.6 full with identical greedy text.  The English/code
tradeoff is also real and matches the PR's own caveat: balanced acceptance 0.494 vs 0.531 legacy on the English prompt
(5.1 % OOV vs 0.0 %), and at `N = 65,536` the prose `last-64` OOV reaches 8/64 (12.5 %) and trips the fallback where
the legacy prefix does not.  The PR's -25.7 % draft time / +0.36 % net TG Windows 2x R9700 Flash-Next arms remain
theirs and were not reproduced here (different head/model shape); the 0-ULP text parity and the Chinese fallback fix
did.  The balance is a Han-CJK fix, not a general multilingual one: kana/Hangul/Cyrillic stay in the 5 % other bucket
and still fall back (>39 % OOV) in both arms.  Because the option itself stays default `N = 0` and the kill switch
keeps the legacy English/code arm reachable, it ships as the default selector inside the opt-in option.

**Integration adaptations.**  (1) Dropped the two comment-only hub-header edits (`include/llama.h`, `common/common.h`)
so `check-hub-header-churn.py` stays green.  (2) Added the model-free offline `tests/test-mtp-vocab-plan.cpp` (the
PR's standalone MSVC planner test was not in the submission) and registered it in ctest; extended
`tests/test-mtp-draft-vocab.cpp` for both modes.  (3) Folded by line ownership into existing blocks `0012`
(`llama-mtp-vocab-plan.h` + `src/llama-model.cpp`), `0013` (tests + CMake), `0017` (`common/arg.cpp` help) and `0019`
(generated `tools/cli/README.md` + `tools/server/README.md`); no block added/renumbered/retired.  (4) Documented the
kill switch and tradeoff in `DIAGNOSTIC.md` §3 / `ENVIRONMENT.md` §3; credit row in `CONTRIBUTORS.md` (`register`).

**Validation (tree `099216eaa4720b28f0ccb8eb922aa979c7df0688`, derived tip `197522eae`, release `v20-6a72ead81-r623`).**
`validate-set.sh` PASS (strict 21/21, tree match, closure 7 within ratchet 32, block syntax 63, rung 0 unexplained /
0 moved / 1 new env, hub churn 0, credit 0 debt, check 14 OK); whole-set `all` build rc 0; `test-mtp-vocab-plan` PASS;
`test-mtp-draft-vocab` PASS (58 OK rows, both modes); `check-shlib-symbols.sh` 16/16; `check-gen-docs.sh` OK;
`check-offline-tests.sh` PASS (4 environment-exempt); canonical `gate-prefill-logits.sh` **0.000000 / 100.000 %**;
`gate-spec-purity.sh --no-probe --no-four-axis` PASS (q8_0 `7faa30b876f7`, bf16 `9fde951db8b9`);
`gate-mtp-dev-rows.sh` PASS (`ef279d67a708`, acceptance 84/126); `gate-moe-residency-repro.sh --quick` PASS (claim
4/4 `86b796d314e3`, rows-host 4/4, evictions 9148, acceptance 0.68836); MTP four-axis Protocol A on Qwen3.6-35B-A3B
UD-Q4_K_M 1 GPU (`-n 3000`, `draft-mtp n3`) `none == draft-mtp` all axes (R `9416 9fb18591ceb1`, P `5678
3a40aac83d3b`, C `12771 f8763d74aa88`, K `2173 b99f18798b64`); `llama-batched-bench -npp 16 -ntg 32 -npl 1,4,8`
on Qwen3.8-27B Q8_0 3-GPU tensor rc 0 (TG 31.93 / 137.61 / 235.54 t/s); coherence Qwen3.5-4B Q8_0 n24 `111 chars
sha=7e6229b260f6` on 1 GPU and 3-GPU tensor; cross-arch carrier build + `test-mtp-vocab-plan` PASS on gfx1100
(`fingon`, 9B `116 chars sha=0fcee4c7c9cb`) and gfx1151 (`halo`, 4B `111 chars sha=7e6229b260f6`); GPU journal clean;
`gate-optional-build.sh` SKIP.  Full measurement/claims record: `benchmarks/2026-12-24-pr624-mtp-balanced-vocab.md`.

Submission files: `README.md`, `0001-mtp-balance-spec-draft-mtp-vocab-across-scripts-for-.patch` (original, 45,008 B,
SHA-256 `B21AF2DD8574DBE4C74282132A38CFDF6955C72EDE2FCAC93AE437D3DE222E50`).

Record: `WORKLOG.md` 261224.005; `patches/README.md` 261224.005; `INVARIANTS.md` r623; `CONTRIBUTORS.md`;
`DIAGNOSTIC.md` §3; `ENVIRONMENT.md` §3; `benchmarks/2026-12-24-pr624-mtp-balanced-vocab.md`; blocks `0012` / `0013` /
`0017` / `0019`; release `v20-6a72ead81-r623`.
