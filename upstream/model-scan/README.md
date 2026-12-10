# model-scan: refuse a model file holding data its loader never reads, and a chat template that injects commands

Written by Claude (AI), from contributor PR #419 (`@overdoingism`).

**Upstream PR candidate, v5 prepared 2026-12-10 in the delivery's r469 promotion** (v4: 2026-12-07, v3: 2026-12-04).
Cut against plain `ggml-org/llama.cpp` **`75d911fff`** (master, 2026-12-03).  Applied tree: **`c0397e5b`**.  `git am`
is clean on a pristine `75d911fff`.  **Not filed.**

`UPSTREAM-PR-model-scan.patch` holds two commits (`git am`); the second needs only the `model_scan` field and the
option that the first adds.  The patch sha256 is
`44420f08f0ea229ee768cd9c1757dbd0fc290c422fcbb6fee2e4730f892dacba`.  The commits carry `Assisted-by:`, as
llama.cpp's `AGENTS.md` asks, and **not** `Co-authored-by:`.

v5 is the delivery's **block `0018`** rule set: it adds the four metadata rules the delivery's promotion added to v4
(a bool array counted with the byte arrays and a bool value other than 0/1; any other array above 1 MiB unless its
length is the token count; a string array above 64 KiB except `tokens`/`merges`; a base64/length rule on key names),
with the same fixtures -- the "not 0 or 1" case is in-memory only, because `gguf_write_to_file` normalises a bool to
0/1.  v4's two changes are unchanged: a tail longer than 1 MiB is a finding without being read, and the template
probes run in six shapes of conversation.  The scans are **on by default**; `--no-model-scan` /
`LLAMA_ARG_MODEL_SCAN=0` turns them off.

**The delivery's block `0018` moved past this candidate at r472 (issue #468)** and this patch has not been
re-cut to match: both scans are opt-in with a switch each (`--model-scan`, `--chat-template-scan`), the
template findings are graded (`refusing` / `warning`) so a template the USER supplied only warns about the
heuristic half, and `--chat-template-trust <sha256>` pins a reviewed template.  A consumer comparing the two
forms should read `patches/README.md` block `0018` for the current shape; the rule set here is otherwise the
same.

**Where it lives in the delivery:** block `0018` since r469 (on by default), which also carries the loader hooks for
the delivery's own splits and mtmd.  This re-cut differs from the block in two ways:

- it does not carry the delivery's loader parameters (`host_experts_mode`, `host_experts_limit_gib`,
  `allow_nextn_cpu_offload`, `n_cpu_moe_from_end`);
- nothing else: the rule set is the block's.

`patches/README.md` block `0018` and `DIAGNOSTIC.md` §50 describe what the scans check, why, the cost, the I/O
census and the coverage.  This file only records what was run on this base.

## Validation on `75d911fff` (CPU build, this box, 2026-12-10)

- `tests/test-model-scan` passes: the hand-made GGUF cases (the tail cap, and the v5 metadata cases: bool array,
  numeric array, string array, key name, the per-token exemption, the in-memory bool value) and the template cases
  (with the four that wait for a shape of conversation), and all **85** templates in `models/templates`.
- `test-gguf`, `test-chat` and `test-chat-template` pass.  (`test-gguf-model-data` reports Not Run without its model
  fixture; unrelated to this patch.)  With the scan on by default, `test-chat` scans its templates on the way, all
  clean.
- No new warnings in the files the patch touches.

## Not validated here

- No GPU build or run on this base: the patch has no device code (the GPU arms of the delivery's block are in
  `patches/README.md` block `0018`).
- Windows, other vocabularies and other chat templates: as in block `0018`'s notes.
- **Filing:** llama.cpp's `AGENTS.md` at this base **allows** AI-generated code with disclosure; it asks for
  `Assisted-by:` in the commit messages (these commits carry it) and the PR template's AI-usage field.  Whoever files
  it should re-run the validation above on the master of the day.
