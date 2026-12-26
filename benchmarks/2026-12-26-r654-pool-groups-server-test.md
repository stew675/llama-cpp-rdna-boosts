# r654 -- server `pool_groups` / `pool_unit` embeddings API validation (TODO #500)

Date: 2026-12-26.  Release `v20-9c6a37dab-r654`, tree
`0141444df7d464456b47c98cbd132e0107782031`, derived tip `e5ee0d7c2`.  No delivery code changed.

## Purpose

HOP-10 `aa23e8815` added the server embeddings pool span API (`pool_groups`, `pool_unit`, `tokens_byte_offsets`,
`parse_pool_groups`, `LLAMA_MAX_POOL_SPANS`, `task.pool` span/groups, and
`tools/server/tests/unit/test_embedding.py`).  The HOP-10 ladder verified the row-width contract
(`gate-embeddings.sh` 4/4) and the server admission/parking gates but did not run the new Python test module.
This record closes TODO #500 with that run on the final r654 tree.

## Run

Environment: gfx1201 / ROCm 10.2, `HIP_VISIBLE_DEVICES=0`, `N_GPU_LAYERS=99`,
`LLAMA_SERVER_BIN_PATH=~/llama.cpp/build-rocm/bin/llama-server`,
`LLAMA_CACHE=~/.cache/llama.cpp`, `PYTEST_WORKERS=1`.  The whole-set `all` build was rebuilt rc 0 on the r654
tree before the run.

The `bert-bge-small` fixture (`ggml-org-dev/bert-bge-small-GGUF`, `ggml-model-f16.gguf`) was pre-cached under
`LLAMA_CACHE`.  The upstream test directory was copied outside the checkout so that the session-wide
`ServerPreset.load_all()` warm-up fixture could be skipped for this single-module run (it otherwise downloads and
starts every server preset); no delivery or `~/llama.cpp` test source was modified.

```
cd <isolated copy of tools/server/tests>
LLAMA_CACHE=/home/stew675/.cache/llama.cpp \
LLAMA_SERVER_BIN_PATH=/home/stew675/llama.cpp/build-rocm/bin/llama-server \
N_GPU_LAYERS=99 HIP_VISIBLE_DEVICES=0 PYTEST_WORKERS=1 \
~/.venvs/llama-server-tests/bin/pytest -q unit/test_embedding.py
```

Result: **54 passed in 11.71 s** (exit 0).

## Coverage of the new API (18 cases)

- `test_embedding_pool_groups` parametrized over `mean`, `cls`, `last` (3/3): one range, disjoint ranges,
  overlapping groups, whole prompt, compared against per-token `pooling=none` rows.
- `test_embedding_pool_groups_whole_prompt` (1/1): the pooled whole-prompt vector equals the ungrouped pooling
  answer, using `/tokenize` with `add_special=true`.
- `test_embedding_pool_groups_byte` (1/1): `pool_unit=byte` ranges (taking token starts) equal the equivalent
  token ranges.
- `test_embedding_pool_groups_max_spans` (1/1): 64 one-token spans accepted with 64 output rows.
- `test_embedding_pool_groups_invalid` (12/12): unsupported pooling, `/v1/embeddings` endpoint, multi-input,
  empty `pool_groups`, empty group, empty range, past-end range, negative start, malformed range, bad
  `pool_unit`, token input with byte unit, and 65 spans all return HTTP 400 `invalid_request_error`.

The module's other 36 cases (single/multiple/mixed input, normalisation, base64, OpenAI client, usage, pooling
`none`, prompt-too-long, same-prompt reproducibility) also passed.  No interaction with the delivery row-width or
admission paths was observed; no fix was required.
