# model-scan: refuse a model file holding data its loader never reads, and a chat template that injects commands

Written by Claude (AI).

**Upstream PR candidate, v4 prepared 2026-12-07** (v3: 2026-12-04). Cut against plain `ggml-org/llama.cpp` **`75d911fff`** (master, 2026-12-03). Applied tree: `8eb2d317`. `git am` is clean on a pristine `75d911fff`. **Not filed.**

`UPSTREAM-PR-model-scan.patch` holds two commits (`git am`); the second needs only the `model_scan` field and the option that the first adds. The patch sha256 is `5674867df7e7da05e832cbe259759982c21c1ff81302c535e7375346461fd9af`. The commits carry `Assisted-by:`, as llama.cpp's `AGENTS.md` asks.

v4 has the two changes of `wip/model-scan/` v4: a tail longer than 1 MiB is a finding without being read, and the template probes run in six shapes of conversation.

**Where it lives in the delivery:** nowhere yet. The same code, off by default, is the `wip/model-scan/` item, which is cut against the delivery tree. This re-cut differs from it in two ways:

- it does not carry the delivery's loader parameters (`host_experts_mode`, `host_experts_limit_gib`, `allow_nextn_cpu_offload`, `n_cpu_moe_from_end`);
- both scans are **on by default**: `--no-model-scan` / `LLAMA_ARG_MODEL_SCAN=0` turns them off.

The code of the scans is the same line for line. `wip/model-scan/README.md` describes what they check, why, the cost, the I/O census and the coverage. Read it first. This file only records what was run on this base.

## Validation on `75d911fff` (CPU build, GCC 13, Ryzen 9 3900X)

- `tests/test-model-scan` passes: the hand-made GGUF cases (with the 1 MiB tail cap), the template cases (with the four that wait for a shape of conversation), and all 85 templates in `models/templates`.
- `test-gguf`, `test-chat` and `test-chat-template` pass. With the scan on by default, `test-chat` scans templates 138 times on the way (75 different ones), all clean with v4's six shapes.
- **Coherence** (v3; v4 does not change what the model sees). Greedy output was compared for `llama-completion`, CPU, `Qwen3.8-2B-Q8_0`, `--temp 0`, 160 tokens: a plain completion, and one chat turn through the model's template. Three builds gave byte-identical text in both runs:
  - `75d911fff`;
  - `75d911fff` with the patch;
  - `75d911fff` with the patch and `--no-model-scan`.
- **Splits** (v3). Qwen3.8-2B split by `llama-gguf-split --split --split-max-size 900M --no-tensor-first-split` loads, and each split logs one clean line; its metadata split ends with 1 zero byte. With `MZ` appended to that split, the model is refused.
- The build adds no warnings in the files it touches.

## Not validated here

- No GPU build or run on this base. The GPU arms were run on the delivery tree (see `wip/model-scan/README.md`); the scan has no device code.
- Windows, other vocabularies and other templates: as in `wip/model-scan/README.md`.
- **Filing:** llama.cpp does not accept issues or pull requests written by AI, and this one is written by Claude. Whoever files it should re-run the validation above on the master of the day.
