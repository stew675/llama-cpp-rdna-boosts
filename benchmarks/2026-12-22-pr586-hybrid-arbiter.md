# 2026-12-22 — PR #586 hybrid n-gram + `draft-mtp`* EMA arbiter (`LLAMA_SPEC_HYBRID_ARBITER`, default on)

Linux gfx1201 / ROCm 10.2 measurements for contributor PR #586 (`@zhq445078388`), promoted in r600
(tree `810f2dcd5f968bc055c5447e36d9aee657daf44a`, derived tip `add64ceb4`).  The contributor's
Windows 11 / ROCm 10.0 arms remain theirs (`PR-SUBMISSION.md`).

## Arms (all greedy, seed 42, temp 0, no `-lv` on a text arm, `ROCBLAS_USE_HIPBLASLT=0`)

Model: `/llm/models/Qwen3.8/27B/Q4_K_XL/Qwen3.8-27B-UD-Q4_K_XL.gguf` (hybrid, embedded MTP head),
1 GPU (`HIP_VISIBLE_DEVICES=0`), `-ngl 99 -sm layer -c 16384 -n 400`, `--reasoning off`.

| Prompt | Arm | Generation t/s | Text |
|---|---|---:|---|
| `code-python` | pure `draft-mtp --spec-draft-n-max 4` | 87.8 | `2165 chars sha=d1f6b1929be4` |
| `code-python` | `ngram-simple,draft-mtp` `size_n 4 size_m 6` `ARBITER=0` | 79.9 | `2165 chars sha=d1f6b1929be4` |
| `code-python` | same chain, arbiter default | **87.3** (+9.3 % vs off) | `2165 chars sha=d1f6b1929be4` |
| `prose-rdna-boosts` | pure `draft-mtp --spec-draft-n-max 4` | 67.8 | `1380 chars sha=047d6a43c185` |
| `prose-rdna-boosts` | same ngram-simple chain, `ARBITER=0` | 61.0 | `1380 chars sha=047d6a43c185` |
| `prose-rdna-boosts` | same chain, arbiter default | **66.8** (+9.5 % vs off) | `1380 chars sha=047d6a43c185` |

The legacy unconditional n-gram-first priority costs ~9 % generation on both prompts; the arbiter
recovers the pure-MTP rate with byte-identical greedy text.

## Recall retention (`ngram-mod` + `draft-mtp-adaptive`)

`prompts/recall.txt`, same model/GPU, `-n 400`, `--spec-type ngram-mod,draft-mtp-adaptive
--spec-ngram-mod-n-match 45 --spec-draft-n-max 9 --spec-draft-n-start 9`:

| Arm | Generation t/s | Text |
|---|---:|---|
| pure `draft-mtp-adaptive --spec-draft-n-max 9` | 122.8 | `1793 chars sha=9d914f47aebb` |
| `ngram-mod,draft-mtp-adaptive` `ARBITER=0` | 380.9 | `1793 chars sha=9d914f47aebb` |
| same chain, arbiter default | **382.4** | `1793 chars sha=9d914f47aebb` |

The default `-lv 4` census reads `hybrid_arbiter: ngram_wins=6 mtp_wins=6 ... ngram_preempt_skipped=0`,
i.e. it keeps using the high-acceptance long n-gram drafts instead of suppressing them.  On
`code-python` the default census reads `ngram_wins=0 mtp_wins=91 ngram_preempt_skipped=12`.

## Gate

`scripts/gate-spec-hybrid-arbiter.sh` (gate 75) PASS 12/12: identical pure/off/default text on both
prompts + recall, default >= 1.02x off on code and prose, census non-vacuous (`skipped=12`,
`mtp_wins=91`), recall >= 0.95x off with `ngram_wins > 0`, pure/off logs inert/disabled, GPU journal clean.

## Notes

- The submission's `docs/speculative.md` example used `--draft-max 4`, a **removed** argument
  (`common/arg.cpp` aborts on it); integration changed it to `--spec-draft-n-max 4`, added `ngram-v2`
  to the type list and updated the precedence paragraph.  `MAX_POS` was raised 16 -> 64 to cover the
  delivery's default `ngram-v2` (63) and `ngram-mod` (64) draft widths; `ngram-v2` was added to
  `spec_type_is_ngram` in block `0014` (closure; the enum is introduced there).
- Drafter selection only: no target-graph or kernel arithmetic changes; all three arms read one greedy
  text.
