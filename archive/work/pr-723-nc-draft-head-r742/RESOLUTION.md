# PR #723 resolution -- NemoChonk separate MTP draft head requantized in memory (r742, 2027-01-02)

**Submission.** Contributor PR #723 (`@briansp2020` / `bsp2020 <bsp2020@gmail.com>`, branch
`wip/draft-head-r735`), one commit adding the WIP campaign directory (`README.md`, `logs/summary.log`, and a
four-file patch cut against r735: `src/llama-model-loader.cpp/.h`, `src/llama-model.cpp`,
`src/models/nemochonk.cpp`).  Merged into `main` for merged-PR acknowledgement; the whole directory moved here
(no `wip/` stub).

**Outcome: accepted and integrated as an opt-in, draft-side in-memory requantization (`0012` + `0019`,
plus new narrow header `src/llama-loader-convert.h`).**  All submitted claims reproduced on Linux / ROCm 10.2
(gfx1201 2x R9700) except the contributor's 10-prompt table magnitude, which is recorded as theirs.

## What shipped

- `src/llama-loader-convert.h` *(new narrow header)*: `llama_model_tensor_convert_on_load(ml, name, type)` and
  `llama_model_tensor_has_converted(ml, ctx)`.
- `src/llama-model-loader.cpp`: `convert_on_load()` retypes a 2-D GGUF metadata tensor to the requested type
  before `create_tensor()` (the type/nb drive allocation), and `load_all_data()` detects any context tensor
  whose type differs from the GGUF tensor table and requantizes its rows from the file's type as it reads them.
  The original file type is read from the GGUF context (`gguf_get_tensor_type`), so no per-loader map is needed
  and `src/llama-model-loader.h` (a hub header) is untouched.
- `src/llama-model.cpp`: `load_tensors()` disables the host-pointer mmap buffer for a context owning a converted
  tensor (`!llama_model_tensor_has_converted(ml, ctx)`), because that buffer must not receive rewritten bytes.
- `src/models/nemochonk.cpp`: for a separate MTP draft file only (`nf.trunk`), `LLAMA_NC_DRAFT_HEAD=q3_K|q4_K|q5_K|q6_K`
  converts that draft file's `output.weight`; an unrecognised value warns and is ignored; the target model and
  the GGUF on disk are untouched.
- `scripts/gate-nc-draft-head.sh` (gate **102**): default text == `q4_K` text, default-census silence vs the
  `816 -> 432 MiB` conversion line, bogus-value warning/no-conversion, CPU-draft (`-ngld 0`) text/census,
  optional `PREFIX_BIN` negative control, GPU journal check.
- `ENVIRONMENT.md` §90 / `DIAGNOSTIC.md` §90 pointer; numeric row `r742-nc-draft-head` (`opt-in`).

## Claim verification (Linux / ROCm 10.2; local gfx1201 `soar` 2x R9700 `0,2`)

- **Conversion and memory:** `-lv 4` logs `load_all_data: output.weight converted from q8_0 to q4_K (816 -> 432 MiB)`;
  draft `Meta()` model buffer drops `1283.14 -> 1091.14 MiB` per device (same 384 MiB total saving; 192 MiB/GPU on
  2 devices).  `q3_K`/`q5_K`/`q6_K` load and log `330`/`528`/`630 MiB`.  Works under `--load-mode none` and
  `--load-mode dio` (converted branch reads through the file's aligned path), and with `-ngld 0` (CPU draft).
- **Text purity:** same-seed `--temp 0` greedy text identical between baseline r741, patched default and
  `LLAMA_NC_DRAFT_HEAD=q4_K` on `prompts/recall.txt` (256 tok, `1657 chars sha=cfee9efb508d`), `prompts/code-python.txt`
  (512 tok, `2720 chars sha=a8bf29e1d879`), a 393K-context prompt (`327 chars sha=781c478ae1b2`), and the gate's
  short prompt (`e5e5daf9dd3c`).  Draft acceptance moves slightly (recall 0.52189 off -> 0.53061 q4_K, mean len
  2.55 -> 2.58), as expected for draft-side weights; target logits are untouched.
- **Performance:** contributor's 10-prompt 2x R9700 table (greedy 120.3 -> 131.0 t/s, +8.9 %; sampled +7.1 %;
  89K +3.4 %; load 30 -> 33 s) is recorded as theirs.  On this box (`-sm tensor`, q8_0 KV, MTP n3, 2x gfx1201):
  recall 256 tok 130.3/130.7 off -> 134.2/135.4 t/s (+2.7..+3.9 %); code-python 512 tok interleaved
  130.9/130.5 off -> 130.0/130.5 (neutral); 393K-context 136.2 -> 140.3 t/s (+3.0 %); load ~+1-3 s.
- **Inertness/validation of the knob:** invalid value warns `LLAMA_NC_DRAFT_HEAD=bad ignored (expected q3_K, q4_K,
  q5_K or q6_K)` and converts nothing; unset path logs no conversion; non-NemoChonk (Qwen3.5-4B Q8_0) ignores the
  variable; strict gate 102 PASS with `PREFIX_BIN` pre-fix control (pre-fix logs no conversion); GPU journals clean.

## Polish on integration

The submitted patch added `std::map<...> converted` and two methods to `src/llama-model-loader.h` (a hub
header: 20-object rebuild cone and a closure inversion against block `0018`).  Reworked to the narrow
`src/llama-loader-convert.h` and to derive the original file type from the GGUF context (`gguf_get_tensor_type`)
instead of a side map: hub-header churn stays **0**, block `0012` owns the new header/loader/NemoChonk code and
block `0019` owns the `llama-model.cpp` guard by last-touch.  Also clarified the warning for an invalid value vs
an inapplicable/same-type tensor.  No block added/renumbered/retired, `0300` unchanged, no block message
amendment, no CLI option or `#define`.

## Placement and validation

Folded by `scripts/fold-into-blocks.py --fix-whitespace` onto r741 (`base` `2836c22f3`, old tip `7429c7795`,
new tip tree `ffe2d5d9e0f9ad3bd05429db9e91465e72840eef`): `0012` (`src/llama-loader-convert.h` explicit owner,
`src/llama-model-loader.cpp`, `src/models/nemochonk.cpp`), `0019` (`src/llama-model.cpp`).  Release
`v20-2836c22f3-r742`, derived tip `02772f817`, tree `ffe2d5d9e0f9ad3bd05429db9e91465e72840eef`.

Validation: `validate-set.sh` PASS (strict 21/21, tree match, whitespace OK, closure 22 within ratchet 32,
block syntax 73 within 76, rung 0 unexplained / 0 moved / 1 new file + 1 new env, hub churn 0, credit OK, numeric
120 rows, host-alloc clean); whole-set `all` builds rc 0 on gfx1201/gfx1100/gfx1151; `check-shlib-symbols.sh`
16/16 all three; `check-gen-docs.sh` OK; `check-offline-tests.sh` PASS; canonical `gate-prefill-logits.sh`
0.000000 / 100.000 % (default path unchanged); gate 102 PASS local (with `PREFIX_BIN` negative control + clean
journal), gfx1100 (`fingon`, 1 GPU `-sm none -ncmoe 40 -lme mirror`, GSQ IQ3_S + MXFP4 draft, `be898e8649d6`, all
arms incl. CPU) and gfx1151 (`halo`, 1 GPU `-sm none`, GSQ IQ3_S + Q8_0 draft, `be898e8649d6`, `CPU_ARM=0` skips the
CPU-draft arm because the APU `-ngld 0` arm aborts on the off arm too -- `GGML_ASSERT(ggml_backend_buft_is_cuda(buf->buft))`
at `ggml-cuda.cu:12104`, pre-existing/unrelated); coherence 4B `7e6229b260f6` local / gfx1151, gfx1100 9B
`0fcee4c7c9cb`; GPU journals clean all three.  Not run / theirs: Windows/MSVC, NVIDIA/CUDA compile, gfx1200
silicon, contributor's own 2x R9700 10-prompt table.
