# PR #626 — the ngram-mod share of the recurrent rollback window (r624, block 0014)

**Submission.** PR #626 (`@briansp2020`, base r612, applies on r618+; submission archived under
`archive/work/pr-626-ngram-mod-rollback-r618/`): `need_n_rs_seq()` also covers the ngram-mod draft length up
to the 15-token rollback bound, and `common_init_result` caps that share at the MoE verify band − 1 and
below the ubatch (`split_equal` keeps `n_rs_seq + 1` tail tokens) and drops it when ngram-mod drafts cannot
be that short (no band clamp: `n_min` 48). The mechanism: a server verify whose draft is longer than
`n_rs_seq` is not a device rollback target, so it saves a host checkpoint of the recurrent state before the
verify and restores + replays it on a partial accept; with ngram-mod clamped to 15 on a 16-token MoE verify
band (`LLAMA_SPEC_NGRAM_MOD_BAND_CLAMP`), the target's `n_rs_seq` stayed at the model drafter's 3 and every
15-token ngram-mod draft took the checkpoint path. Covering the ngram-mod draft up to 15 makes it a device
`seq_rm` rollback.

**Adaptations (host fold).** Folded into block `0014` only (line owner of `need_n_rs_seq()` and the
`common_init_result` block). `need_n_rs_seq()` split into `n_rs_seq_model()` + the ngram-mod share so it
covers `--spec-type ngram-mod` with **no** model drafter too (the submitted code kept the share inside the
`needs_rs_seq` branch and used default `draft.n_max` as the baseline); `LLAMA_SPEC_NGRAM_MOD_RS_SHARE=0`
kill switch (default ON, `DIAGNOSTIC.md` §3); the ubatch cap mirrors `llama_context`'s `n_batch`/`n_ctx`
clamp; one `-lv 4` log line names the arm; `tests/test-spec-type-exclusion.cpp` covers the predicate. No
block added/renumbered/retired; `common/common.cpp` + `common/common.h` + that test only.

**Host measurements (Linux gfx1201 / ROCm 10.2, 2 × R9700 `-sm tensor`, Flash-Next GSQ-RCO-IQ3_S + shared
Q4_K_M MTP head, `-c 32768 -b 2048 -ub 2048 -ctk q8_0 -ctv q8_0 --cache-ram 0 -ncmoe 48 --host-experts
pool -np 4`, pins `ROCBLAS_USE_HIPBLASLT=0 MOE_EXPERT_HEATMAP=load`, greedy seed 1, 1200-token cap).**
The submitter's IQ4_XS model was removed from this box before reproduction; this is the remaining
Flash-Next build. Rows are `tg t/s` per repo prompt; stock = r623, final = r624, kill = r624 with
`LLAMA_SPEC_NGRAM_MOD_RS_SHARE=0`. `-lv 4`: final logs `n_rs_seq 3 -> 15` (`MoE verify band 16, ubatch
2048`); kill logs `n_rs_seq = 3` and no window line.

| prompt | stock | final | kill switch | final text | stock/kill text |
|---|---:|---:|---:|---|---|
| code-python | 85.42 | 90.42 | 90.56 | `5054`/`5236` bytes `de7d0f0c4385` | `0093495042a3` |
| code-reasoning-mixed | 77.49 | 79.98 | 79.89 | `5608` `73e478ab5a9c` | same |
| reasoning | 81.81 | 85.32 | 85.11 | `3678` `4e979bbc49b6` | same |
| prose-rdna-boosts | 82.63 | 86.01 | 86.18 | `3664` `a44fcb35dded` | same |
| recall | 141.39 | **168.47** | 141.92 | `1761` `7937fa9e814c` | same |

- **Recall (the prompt where ngram-mod drafts dominate, mean accepted length 13.4):** kill switch
  141.92 -> final **168.47 t/s (+18.7 %)**, stock 141.39 -> **+19.2 %**, one greedy text `7937fa9e814c`,
  acceptance 460/471 in every arm. The other four prompts are MTP-dominated (mean accepted length ~3.4;
  ngram-mod drafts rarely match), so the aggregate across the five prompts is **+3.8 % vs kill switch**
  (85.11 -> 89.42 t/s weighted; +5.1 % vs stock, code-python's first-request spread dominates that delta).
- **Predicate/text:** kill switch restores the stock code-python text byte-for-byte; final moves it
  (`de7d0f0c4385`), a near-tie on the wide verify — the submitter reported the same code-prompt difference
  (`GREEDY-PURITY.md` §129). Text is identical on the other four.
- **ngram-mod alone (`--spec-type ngram-mod`, no `-md`, same server shape, 1000-token code/reasoning/prose
  and 498-token recall):** stock `n_rs_seq = 0` -> final `n_rs_seq = 15` (the log line names band 16);
  recall 214.51 -> **236.02 t/s (+10.0 %)**, one text `7937fa9e814c`, and `LLAMA_TRACE=1` shows the
  checkpoint restore 1 -> 0 while acceptance is 445/450 in both. On code-python the two arms also move the
  near-tie text (`cf8495ed9a0a` vs `2ddcf2330c3d`); reasoning/prose do not draft in either arm (flat).
- **Memory (same server, `-lv 4`):** RS buffer 246.82 -> 309.77 MiB; total `llama_memory_recurrent` size
  491.62 -> 615.62 MiB (4 cells, 48 layers, 4 seqs, `3 -> 15 rs_seq replay`). This is linear in the depth on
  the replay engine; a snapshot-engine arch holds `1 + n_rs_seq` state planes, so the raise costs more there
  (documented caveat in `DIAGNOSTIC.md` §3).
- **Controls:** on a dense model (no arena band) with `--spec-type ngram-mod` default `n_max 64`, the share
  is dropped in `common_init_result` and `n_rs_seq` stays 0 (no change and no log line); with
  `LLAMA_SPEC_NGRAM_MOD_RS_SHARE=0`, MTP+ngram-mod reads `n_rs_seq = 3` and stock text/rates.
- **Submitter's arms:** their Flash-Next UD-IQ4_XS 2x R9700 5-prompt `83.5 -> 97.3 t/s` at `-np 4`
  (and `90.8 -> 111.5` at `-np 1`, `LLAMA_NGRAM_V2_REPLAY=1` `109.2`) are theirs; the mechanism and sign
  reproduce here on the prompt that reaches ngram-mod partial accepts, the absolute aggregate depends on
  how much ngram-mod the prompts induce.

**Gates / records.** Whole-set `all` build rc 0; `validate-set.sh` PASS (strict 21/21, tree
`95bc61362b25be8df27f7e9de50dc9046c5c452d`, derived tip `aedaa5fce`, closure 7 within ratchet 32, syntax 63,
rung 0 unexplained / 1 new env, hub churn 1 code header `common/common.h`, credit 0 debt, check 14 OK);
`test-spec-type-exclusion` PASS; `check-shlib-symbols.sh` 16/16. Full gate evidence is in `WORKLOG.md`
261224.007 / `patches/README.md` 261224.007.
