# PR #723 -- NemoChonk separate MTP draft head requantized in memory (`LLAMA_NC_DRAFT_HEAD`, opt-in default OFF), r742 (2027-01-02)

**Submission.** Contributor PR #723 (`@briansp2020`), cut against r735.  `LLAMA_NC_DRAFT_HEAD=q3_K|q4_K|q5_K|q6_K`
requantizes a separate NemoChonk MTP draft file's Q8_0 `output.weight` (3072 x 262144, 816 MiB) while the draft
loads; the GGUF on disk, the target model and an embedded MTP head are untouched, and the target verifies every
draft with its own head so greedy text is identical.  Opt-in default OFF (lossy by construction; draft-side only).

**Delivery shape (r742).**  `src/llama-loader-convert.h` (new narrow header) + `src/llama-model-loader.cpp`
(`0012`, retype the GGUF metadata tensor before `create_tensor`, requantize rows from the GGUF tensor table's file
type in `load_all_data`); `src/models/nemochonk.cpp` (`0012`, separate draft file only, `nf.trunk`);
`src/llama-model.cpp` (`0019`, disable the host-pointer mmap buffer for a context with a converted tensor);
`scripts/gate-nc-draft-head.sh` (gate 102), `ENVIRONMENT.md`/`DIAGNOSTIC.md` §90, numeric row `r742-nc-draft-head`.

## Contributor measurements (r735, 2x R9700 gfx1201, ROCm 10.2, UD-Q4_K_XL + Q8_0 MTP, `-sm tensor`, q8_0 KV, n-max 3) -- theirs

| arm | off | `q4_K` | change |
|---|---:|---:|---:|
| 10 prompts x 500 tok, greedy (t/s) | 120.3 | 131.0 | +8.9 % |
| same prompts, default sampling, 3 seeds (t/s) | 115.2 | 123.4 | +7.1 % |
| time per step, greedy / sampled (ms) | 17.53 / 17.78 | 16.19 / 16.64 | -7.6 / -6.4 % |
| drafts accepted, greedy / sampled | 37.3 / 35.2 % | 37.7 / 35.4 % | |
| 256 tok after an 89K prompt, greedy (t/s) | 188.0 | 194.4 | +3.4 % |
| VRAM per GPU after load (MiB) | 31,119 | 30,927 | -192 |
| load (s) | 30 | 33 | +3 |

Greedy text identical on the 10-prompt and 89K arms; 15/15 tool-call runs both arms, 0 GPU faults; `-ngld 0`
(CPU draft) loads/runs with the same greedy text on a 4K prompt; `q3_K` ~1 % faster than `q4_K` on their r720
build, `q5_K`/`q6_K` gained less.

## Independent verification here (Linux / ROCm 10.2, local gfx1201 2x R9700 `0,2`, same model files)

- Conversion: `-lv 4` logs `load_all_data: output.weight converted from q8_0 to q4_K (816 -> 432 MiB)`; draft
  `Meta()` model buffer 1283.14 -> 1091.14 MiB per device (**-192 MiB/GPU**; 384 MiB total).  `q3_K` / `q5_K` /
  `q6_K` load and log 330 / 528 / 630 MiB.
- Text purity: greedy hash identical across baseline r741, patched default and `q4_K` on `prompts/recall.txt`
  256 tok (`1657 chars sha=cfee9efb508d`), `prompts/code-python.txt` 512 tok (`2720 chars sha=a8bf29e1d879`),
  393K context (`327 chars sha=781c478ae1b2`) and the gate's short prompt (`e5e5daf9dd3c`).
- Acceptance: recall 256 tok 0.52189 off -> 0.53061 `q4_K` (mean len 2.55 -> 2.58).
- Speed: recall 256 tok 130.3/130.7 off -> 134.2/135.4 `q4_K` t/s (**+2.7..+3.9 %**); code-python 512 tok
  interleaved off/q4k/q4k/off 130.9/130.5 -> 130.0/130.5 (**neutral**); 393K context 136.2 -> 140.3 t/s
  (**+3.0 %**).  The contributor's +8.9 % 10-prompt table is above as theirs.
- Knob arms: invalid value logs `LLAMA_NC_DRAFT_HEAD=bad ignored (expected q3_K, q4_K, q5_K or q6_K)` and
  converts nothing; unset logs no conversion; non-NemoChonk Qwen3.5-4B ignores it; `--load-mode none` and `dio`
  load the converted tensor; `-ngld 0` (CPU draft) logs the conversion and reads the same greedy text.
- Gate 102 `scripts/gate-nc-draft-head.sh` PASS with `PREFIX_BIN=/home/stew675/llama.cpp/build-rocm/bin-r741-base/llama-cli`
  (pre-fix default text equal and no conversion line); GPU journals clean.
- `validate-set.sh` PASS; whole-set `all` build rc 0 on gfx1201/gfx1100/gfx1151; `check-shlib-symbols.sh` 16/16 all
  three; canonical `gate-prefill-logits.sh` 0.000000 / 100.000 %; `check-gen-docs.sh` OK; `check-offline-tests.sh`
  PASS; coherence 4B `7e6229b260f6` local/gfx1151 and 9B `0fcee4c7c9cb` gfx1100; gate 102 PASS local (with
  `PREFIX_BIN`), gfx1100 (`fingon`: GSQ IQ3_S + MXFP4 draft, `be898e8649d6`, all arms) and gfx1151 (`halo`: GSQ
  IQ3_S + Q8_0 draft, `be898e8649d6`, `CPU_ARM=0` because the APU `-ngld 0` arm aborts on the off arm too at
  `ggml_backend_buft_is_cuda(buf->buft)`, unrelated); GPU journals clean all three.

Not run / theirs: Windows/MSVC, NVIDIA/CUDA compile, gfx1200 silicon, contributor's own 2x R9700 10-prompt table.
