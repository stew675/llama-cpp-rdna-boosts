# RESOLUTION — PR #576 promoted in r597

Promoted as `v20-6a72ead81-r597` (tree `eb8ae20d9c8f22cca5c2b41c119cdf35f778a198`, derived tip `05281540c`), folded by line ownership with its prerequisite PR #589 into existing blocks `0000` / `0005` / `0012` / `0014` / `0016` / `0017` / `0019`; no block added, renumbered or retired.

- **Default kept opt-in (`LLAMA_NGRAM_V2_REPLAY=1`, default off)** by the maintainer's decision of 2026-12-22 (memory cost, `-np 1`, wide-verify text movement; may flip later).
- **Integration bug fixed:** the r591 NemoChonk tensor-split rollback cap ran before the n-gram replay raise, so `--spec-type ngram-v2` alone with `LLAMA_NGRAM_V2_REPLAY=1` bypassed the 16-segment hard cap (`n_rs_seq` 0 -> 63).  The cap is now applied after the raise; the final window is capped and `llama_n_rs_seq_draft_cap` is set, so the server caps drafts at it.
- **Known minor finding (documented in `ENVIRONMENT.md` §3):** the replay depth request is made before the MoE arena's post-context band clamp, so on an active arena the context can allocate the unclamped depth while drafts are clamped to the band (memory over-provisioning, not a correctness issue).
- **Credit:** `@MrLordCat` (Chris, rdna-lab design/code, MIT) and `@katalystnord` (David, port/fit and #589 test reference) recorded in `CONTRIBUTORS.md` as `register`; `third_party/rdna-lab/` and the root `NOTICE` carry the MIT attribution.
- **Validation and release actions** are recorded in `WORKLOG.md` 261222.028, `patches/README.md` 261222.028 and `INVARIANTS.md` r597.
