# RESOLUTION — PR #626 promoted in r624

Accepted and folded into existing block `0014` by line ownership (`common/common.cpp`, `common/common.h`,
`tests/test-spec-type-exclusion.cpp`); no block added, renumbered or retired. Released as
`v20-6a72ead81-r624` (tree `95bc61362b25be8df27f7e9de50dc9046c5c452d`, derived tip `aedaa5fce`).

**Assessment.** Mechanism sound, claims accurate in direction and mechanism. The submitter's model
(Flash-Next UD-IQ4_XS) was removed from this box before reproduction; the mechanism, the gain direction and
the near-tie text caveat reproduce on the remaining Flash-Next GSQ-RCO-IQ3_S (see
`benchmarks/2026-12-24-pr626-ngram-mod-rollback.md`). The submitted patch is a `wip/` submission, not a
delivery block, and was re-cut onto the r623 tree as an amendment to block `0014` (the layer that owns
`need_n_rs_seq()` and the `common_init_result` context-params block).

**Adaptations.**
1. **ngram-mod alone is covered too.** The submission extended `need_n_rs_seq()` only inside the
   `needs_rs_seq` (model-drafter) branch, so `--spec-type ngram-mod` without a model drafter kept
   `n_rs_seq = 0` and still took the host-checkpoint path for every draft. `need_n_rs_seq()` is split into
   `n_rs_seq_model()` plus the ngram-mod share (when `COMMON_SPECULATIVE_TYPE_NGRAM_MOD` is enabled), so the
   share applies with or without a model drafter in the chain; `common_init_result` uses `n_rs_seq_model()`
   as the baseline to drop back to (the submitted code used the raw default `draft.n_max`, which would have
   set `n_rs_seq = 3` for an ngram-mod-only config when the share was dropped). `-np 4` on 2x R9700
   Flash-Next GSQ-RCO-IQ3_S, ngram-mod alone on `prompts/recall.txt`: `n_rs_seq 0 -> 15`, the one device
   rollback replaces the host checkpoint (`LLAMA_TRACE=1`: restore-checkpoint 1 -> 0), 214.5 -> 236.0 t/s
   (+10.0 %) with identical greedy text `7937fa9e814c`.
2. **Kill switch, default ON.** `LLAMA_SPEC_NGRAM_MOD_RS_SHARE=0` restores the model-drafter-only depth (and
   the pre-r624 checkpoint path for ngram-mod drafts), per the default-on policy; catalogued in
   `DIAGNOSTIC.md` §3. The share also drops when `min(n_min, n_max)` of ngram-mod exceeds the cap (a dense
   or slab-declined config keeps its model-drafter depth — no change on `--spec-type ngram-mod` default
   `n_max 64` at band 0) and the ubatch cap mirrors `llama_context`'s `n_batch`/`n_ctx`/`n_ubatch` clamp.
3. **Offline predicate test.** `tests/test-spec-type-exclusion.cpp` (already block `0014`'s) asserts
   `need_n_rs_seq()` for ngram-mod alone, the 15-token clamp, external model drafter + ngram-mod and embedded
   MTP; `common_init_result`'s band/ubatch cap and the kill switch are verified by the server/log arms in the
   benchmark record.
4. **One log line** (`common_init_result: ngram-mod rollback window n_rs_seq A -> B (MoE verify band N,
   ubatch U; LLAMA_SPEC_NGRAM_MOD_RS_SHARE=0 restores A)`) proves the arm that ran at `-lv 4`, and the
   `LLAMA_NGRAM_V2_REPLAY` log now reports the model-drafter depth via `n_rs_seq_model()`.

**Credit:** `@briansp2020` (`register`) row in `CONTRIBUTORS.md`; submission preserved here (no stub);
records in `WORKLOG.md`, `patches/README.md`, `INVARIANTS.md` r624, `GREEDY-PURITY.md` §129 and
`benchmarks/2026-12-24-pr626-ngram-mod-rollback.md`.
