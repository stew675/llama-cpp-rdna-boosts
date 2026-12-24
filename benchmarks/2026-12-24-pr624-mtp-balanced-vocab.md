# PR #624 — script-balanced multilingual `--spec-draft-mtp-vocab` subset (r623)

**Submission.** PR #624 (`@zhq445078388`, base `v20-6a72ead81-r617`, wip patch 45,008 B, SHA-256
`B21AF2DD8574DBE4C74282132A38CFDF6955C72EDE2FCAC93AE437D3DE222E50`) archived under
`archive/work/pr-624-mtp-balanced-multilingual-draft-vocab-r617/`.  New pure planner `src/llama-mtp-vocab-plan.h`:
control/user-defined and byte tokens first (special beats unused), ordinary UNUSED skipped, remaining budget
water-filled 50 % ASCII/Latin / 45 % CJK / 5 % other in ascending token-id order; legacy `{id < n_keep} U special`
when `LLAMA_MTP_VOCAB_BALANCED=0`, weights are zero, or the vocabulary has no CJK bucket.  Cache key
`(n_keep, balanced, buft)`; scattered row copies gather through one `ggml_backend_tensor_get_n` call; `d2t` arm
unchanged.

**Host fold.**  Folded by line ownership into blocks `0012` (`llama-mtp-vocab-plan.h` + `src/llama-model.cpp`),
`0013` (`tests/test-mtp-draft-vocab.cpp` + new `tests/test-mtp-vocab-plan.cpp` + CMake), `0017` (`common/arg.cpp`
help text) and `0019` (regenerated `tools/cli/README.md` + `tools/server/README.md`).  No block added/renumbered/
retired.  Adaptations: dropped the two comment-only hub-header edits (`include/llama.h`, `common/common.h`) so
`check-hub-header-churn.py` stays green; added the model-free planner test (the PR's standalone MSVC test was not
shipped); documented the kill switch/tradeoff in `DIAGNOSTIC.md` §3 / `ENVIRONMENT.md` §3.

**Claim assessment (Linux gfx1201 / ROCm 10.2).**  Tokenizer: Qwen3.8 248,320 tokens = 140,071 ASCII / 55,571 CJK /
52,146 other / 289 fixed (33 special + 256 byte).  At `N = 98,304` balanced selects `ascii=49,009 cjk=44,106
other=4,900 fixed=289` (legacy 98,337 ids).  Prompt OOV and last-64 OOV:

| prompt | tokens | balanced out / last-64 | legacy out / last-64 |
|---|---:|---:|---:|
| Chinese instruction | 52 | **0 (0.0 %) / 0** | 18 (34.6 %) / 18 |
| English instruction | 39 | 2 (5.1 %) / 2 | 0 (0.0 %) / 0 |
| `prompts/prose-rdna-boosts.txt` | 5246 | 243 (4.6 %) / 5 | 10 (0.2 %) / 0 |
| `prompts/code-python.txt` | 533 | 18 (3.4 %) / 2 | 0 (0.0 %) / 0 |
| `prompts/recall.txt` | 551 | 11 (2.0 %) / 1 | 1 (0.2 %) / 0 |
| ru / ja / ko samples (N=98,304) | 63/52/60 | 39.7 / 48.1 / 45.0 % | 55.6 / 57.7 / 51.7 % |

At `N = 65,536` the prose last-64 reaches 8/64 (12.5 %) balanced (fallback trips) vs 3/64 (4.7 %) legacy — the
submission's own `EN_bal_65k` caveat reproduces.  Russian/Japanese/Korean remain above the 1/8 fallback threshold in
both arms: the balance is a Chinese/Han-CJK fix, not a general multilingual one (kana/Hangul/Cyrillic are the 5 %
other bucket).

**Text parity and throughput (Qwen3.8-27B UD-Q4_K_XL, 1 GPU, `GGML_CUDA_SLAB=0`, `-fa on -c 4096 -t 8 -n 128 --seed
42 --temp 0 --spec-type draft-mtp --spec-draft-n-max 4`).**  Greedy text is identical across full/legacy/balanced at
every N: English `580 chars sha=f5774d6b41f9`, Chinese `219 chars sha=6f30f48edf44` (0-ULP target parity; the target
verifies drafts).

| arm | Chinese acceptance | Chinese t/s | English acceptance | English t/s |
|---|---:|---:|---:|---:|
| full head (`N=0`) | 0.43956 (80/182) | 54.6 | 0.55063 (87/158) | 64.5 |
| legacy `N=98304` (falls back on zh) | 0.43956 (80/182) | 54.8 | 0.53086 (86/162) | 69.0 |
| balanced `N=98304` (default) | 0.43956 (80/182) | **59.2** (+8.4 % vs full) | 0.49412 (84/170) | 65.5 (+1.5 % vs full, −5.1 % vs legacy) |

At `N=65,536` balanced Chinese acceptance 0.42473 (79/186) 58.6 t/s vs legacy/full 0.43956 54.9/54.6; at `N=81,920`
Chinese balanced 0.43956 59.2 vs legacy 54.8; English balanced 0.49412 65.1 vs legacy 0.53086 67.9.  The submission's
Windows 11 / 2x R9700 Flash-Next IQ3_S + Q4_0 MTP arms (Chinese fallback 4/4 -> 0/4 at 81,920, draft `dur_g/call`
6.710 -> 4.985 ms −25.7 %, net TG +0.36 %) remain theirs; our dense 27B shape does not measure `dur_g/call`, but the
mechanism and the +0.36 %-class net ceiling agree with their own caveat.  Hence the option stays default `N = 0`
and `LLAMA_MTP_VOCAB_BALANCED=0` is kept as the English/code legacy arm.

**Validation (final tree `099216eaa4720b28f0ccb8eb922aa979c7df0688`, derived tip `197522eae`, release
`v20-6a72ead81-r623`; local gfx1201 unless noted).**  `validate-set.sh` PASS (strict 21/21, tree match, closure 7
within ratchet 32, syntax 63, rung 0 unexplained / 0 moved / 1 new env, hub churn 0, credit 0 debt, check 14 OK);
whole-set `all` build rc 0; `test-mtp-vocab-plan` PASS; `test-mtp-draft-vocab` PASS (58 OK rows, both modes);
`check-shlib-symbols.sh` 16/16; `check-gen-docs.sh` OK; `check-offline-tests.sh` PASS (4 environment-exempt);
canonical `gate-prefill-logits.sh` **0.000000 / 100.000 %**; `gate-spec-purity.sh --no-probe --no-four-axis` PASS
(q8_0 `7faa30b876f7`, bf16 `9fde951db8b9`); `gate-mtp-dev-rows.sh` PASS (`ef279d67a708`, acceptance 84/126);
`gate-moe-residency-repro.sh --quick` PASS (claim 4/4 `86b796d314e3`, rows-host 4/4, evictions 9148, acceptance
0.68836); MTP four-axis Protocol A on Qwen3.6-35B-A3B UD-Q4_K_M 1 GPU (`-n 3000`, `draft-mtp n3`, pins
`ROCBLAS_USE_HIPBLASLT=0 MOE_EXPERT_HEATMAP=load`): `none == draft-mtp` all axes (R `9416 9fb18591ceb1` 115.2 ->
219.8 t/s, P `5678 3a40aac83d3b` 112.8 -> 204.4, C `12771 f8763d74aa88` 115.2 -> 236.8, K `2173 b99f18798b64`
116.0 -> 256.5); `llama-batched-bench -npp 16 -ntg 32 -npl 1,4,8` Qwen3.8-27B Q8_0 3-GPU tensor rc 0 (TG 31.93 /
137.61 / 235.54 t/s); coherence Qwen3.5-4B Q8_0 n24 `111 chars sha=7e6229b260f6` on 1 GPU and 3-GPU tensor;
cross-arch carrier build + `test-mtp-vocab-plan` PASS on gfx1100 (`fingon`, 9B `116 chars sha=0fcee4c7c9cb`) and
gfx1151 (`halo`, 4B `111 chars sha=7e6229b260f6`); GPU journal clean since `2026-12-24 06:40:00`;
`gate-optional-build.sh` SKIP.
