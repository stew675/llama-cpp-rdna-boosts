# spec-draft-mtp-vocab-relaunch — the r447 re-land's record and its `d2t` fixture

**Status: CLOSED at r447** (2026-12-07), **archived 2026-12-13.**  The feature landed in the blocks, so this
directory holds only the one artifact that is not reproducible from the repo alone: the **`d2t` fixture
generator** used to reach the two acceptance arms no file on this box can reach.  It left `wip/` on the
maintainer's decision (the campaign is closed and its one survivor is a tool, so `wip/` was claiming an open
campaign that is not one); the tool lives here unchanged and nothing in it is applied to a checkout.

Record: `WORKLOG.md` 261207.009 · decision: `archive/work/upstream-rebase-261206/DECISIONS.md` D207 (**AMENDED** — both
forms ship) · facts: `INVARIANTS.md` r447 · option: `ENVIRONMENT.md` §3 / `DIAGNOSTIC.md` §3 · per-block notes:
`patches/README.md` (`0012`, `0013`, `0014`, `0016`, `0017`).

## `make-d2t-fixture.py`

Builds an **MTP-only** draft GGUF from a stock model, for the `d2t` arms of the `--spec-draft-mtp-vocab` matrix:

```bash
python3 make-d2t-fixture.py /llm/models/Qwen3.5/4B/Q8_0/Qwen3.5-4B-Q8_0.gguf \
    ~/.cache/rdna-boosts/fixtures/qwen35-4b-d2t.gguf --rows 65536 --offset 1000
# arm A (the file's own d2t trim), census at -lv 4:
llama-cli -m <stock 4B> -md <fixture> -ngl 99 -sm layer --spec-type draft-mtp --spec-draft-n-max 7 -lv 4 ...
# arm B (a runtime subset OF the trimmed head, mapped through the table):
llama-cli -m <stock 4B> -md <fixture> -ngl 99 -sm layer --spec-type draft-mtp --spec-draft-n-max 7 \
    --spec-draft-mtp-vocab 32768 -lv 4 ...
```

What it writes: the source's metadata verbatim (so the speculator's vocab-compatibility check passes), the whole
NextN LAYER (its attn/ffn tensors are required even in an MTP-only file), `token_embd`, `output_norm`, then
`output.weight` = `--rows` rows of `token_embd` starting at `--offset`, and `d2t` = the I64 table naming that
mapping.  Nothing else is copied — and it must be MTP-only, because upstream applies the `d2t` trim only when
`nextn_flags().trunk != 0`: a full file's `output` is also the TARGET graph's head, which cannot be trimmed.

**The mapping is not the identity on purpose.**  Head row `j` is token `j + offset`, so a consumer that scatters
with the ROW index instead of the mapped id lands every logit on the wrong token and the draft acceptance collapses
(~0) — which is what makes the acceptance number, not the text, the oracle for the mapped arm (the target verifies
either way, so text is identical in every arm).

## Two findings the fixture surfaced (not fixed here)

1. **Upstream's `d2t` scatter aborts under this delivery's `-sm tensor`** —
   `ggml-backend-meta.cpp:1551 GGML_ASSERT(src_ss[0].axis != GGML_BACKEND_SPLIT_AXIS_1)`, at the draft context's
   `sched_reserve`.  Its 3-D `ggml_fill(1, n_vocab_full, n_outputs)` asks the meta backend for an axis-1 split,
   which the delivery refuses; the delivery's own subset scatter is 2-D and runs on the same split.  Pre-existing
   and upstream's code (nothing here had a `d2t` file to reach it with); workaround `-sm layer` / one device.
   `HANDOFF.md` carries it.
2. A `d2t` file whose MTP block ships its own `nextn.shared_head_head` would need the subset built from THAT head;
   today it is declined and the census names the `d2t` fallback (`INVARIANTS.md` r447 item 4).
