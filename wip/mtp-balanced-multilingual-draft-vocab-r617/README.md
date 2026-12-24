# Wave 1 PR-4: Script-Balanced Multilingual `--spec-draft-mtp-vocab` Subset (`M4-C2`)

Base: `v20-6a72ead81-r617` (`6a72ead81` + `rdna-boosts-all.patch` @ `a9dbc1af`, `tree d29c824d681e15d79e8c58552b49c83586ee690f`, `all_patch` SHA-256 `dad868e4c5ad3977cfd61b30979604f5a5ed02a4ed4f7848a976943ea0480292`)

Patch: `0001-mtp-balance-spec-draft-mtp-vocab-across-scripts-for-.patch`
- Size: `45,008` bytes
- SHA-256: `B21AF2DD8574DBE4C74282132A38CFDF6955C72EDE2FCAC93AE437D3DE222E50`
- Hygiene: pure LF, no BOM, 100% ASCII, `git diff --check` clean

## Problem

The existing `--spec-draft-mtp-vocab N` subset keeps the lowest `N` token ids (`id < N`) plus 33 special tokens. On multilingual vocabularies such as Qwen3.8 (248,320 tokens), CJK tokens sit at higher id ranges, so a 50K prefix subset misses `55-56/64` (`86-88%`) of tokens on Chinese prompts and immediately trips the full-vocab fallback (`4/4` requests).

## Mechanism

1. Adds pure planner header `src/llama-mtp-vocab-plan.h` that partitions the opt-in budget `N` across script buckets (`50%` ASCII / `45%` CJK / `5%` other) plus fixed special tokens.
2. Wires the balanced selector into `src/llama-model.cpp` (`LLAMA_MTP_VOCAB_BALANCED=1` default when `N > 0`; `=0` restores the legacy prefix selector).
3. Extends `tests/test-mtp-draft-vocab.cpp`, `common/arg.cpp`, `common/common.h`, `include/llama.h`, and CLI/server READMEs.
4. Keeps `--spec-draft-mtp-vocab` **default `0` (opt-in)**.

## Safety & Invariants

- Touches zero files under `ggml/`.
- Exact subset cap enforced (`65536/248320`, `32768/248320`, `81920/248320`).
- Existing runtime fallback (`subset -> full`) remains intact and lossless (`0-ULP` SHA-256 parity across all tested arms).
- Standalone MSVC `/W4 /WX` `test_pr4_vocab_plan.cpp`: `605/605` checks passed (`RC=0`), `--falsify` `RC=1`.
- Real-model `test-mtp-draft-vocab.exe` on `mtp-Qwen3.8-Flash-Next-Q4_0.gguf`: `PASS` (`RC=0`), `0` non-finite inside, `0` finite outside, `0` mismatches, `max |diff| = 0` for both balanced and legacy modes.

## Real-Silicon Verification (2x AMD Radeon AI PRO R9700, `gfx1201`)

Verified on `v20-6a72ead81-r604` (`2x IQ3_S -sm layer -ub 2048` MTP, `ctx=32768`, KV `q8_0`, `-fa on -np 1 -cmoe -lme auto --seed 42`, `temperature=0`, `--spec-type draft-mtp --spec-draft-n-max 4`).

| Arm | Mode & `N` | Head Rows / MiB (`q4_0`) | Composition (`ascii/cjk/other/fixed`) | Fallback Trips | OOV / 64 | TG mean / peak (t/s) | `dur_g`/call (ms) | Acc (%) | SHA-256 |
|---|---|---:|---|---:|---:|---:|---:|---:|---|
| `CN_full` | full (`0`) | 248,320 / full | full | 0/4 | n/a | 91.69 / 94.92 | 6.710 | 59.19% | baseline |
| `CN_legacy_50k` | legacy (`50000`) | 50,033 / 68.71 MiB | prefix + 33 | 4/4 (100%) | 55-56 | 94.05 / 96.69 | 6.564 | 59.19% | exact |
| `CN_bal_50k` | balanced (`50000`) | 50,000 / 68.66 MiB | `24857/22369/2485/289` | 4/4 (100%) | 8 | 91.02 / 97.13 | 5.791 | 55.22% | exact |
| `CN_bal_65k` | balanced (`65536`) | 65,536 / 90.00 MiB | `32624/29361/3262/289` | 1/4 (25%) | 8 | 90.10 / 99.50 | 5.050 | 55.85% | exact |
| `CN_bal_80k` | balanced (`81920`) | 81,920 / 112.50 MiB | `40817/36733/4081/289` | 0/4 (0%) | <8 | 92.02 / 97.08 | 4.985 (-25.7%) | 56.83% | exact |
| `EN_full` | full (`0`) | 248,320 / full | full | 0/3 | n/a | 105.31 / 105.36 | 6.415 | 67.68% | baseline |
| `EN_bal_65k` | balanced (`65536`) | 65,536 / 90.00 MiB | `32624/29361/3262/289` | 3/3 (100%) | 11 | 106.59 / 109.36 | 6.206 | 67.68% | exact |

## Guidance

- Default stays `0` (opt-in).
- On Chinese workloads with the `50/45/5` split, `N=81920` (112.50 MiB `q4_0`) achieves `0/4` fallbacks and `-25.7%` draft latency (`6.710 -> 4.985 ms/call`).
- On the tested English + C++20 code prompt, `EN_bal_65k` tripped `3/3` at `11/64` OOV because the `50%` ASCII quota gave only `32,624` ASCII rows; larger `N` or a tunable script ratio is left as an optional follow-up.


_Note: All real-silicon benchmarks above were collected on Windows 11 / 2x Radeon AI PRO R9700 / 64 GiB RAM (`v20-6a72ead81-r604` baseline); Linux ROCm 10.2 / `GGML_CUDA_SLAB=1` gates were not run on this host._
