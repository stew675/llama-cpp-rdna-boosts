# `beta/server-text-reuse` — keep the prompt cache when a generated turn comes back re-tokenized

**One sentence:** when a client sends the model's own reply back as text (every agentic turn does), the server
tokenizes it canonically, but the model may have *sampled* another split of the same bytes; the token prefix then
ends inside that turn, a model with recurrent state falls back to the checkpoint before it, and the whole turn is
read again.  This patch takes the slot's cached tokens wherever they spell the same bytes.

> **Status (2026-12-13): beta candidate, RE-CUT against r513** (`v19-8e821c729-r513`, tree `ba30d475`; r513 smoke 2026-12-13 vs the r509 cut: identical decode text, draft acceptance and image fingerprint, same speed; r509 checks 2026-12-13, all seven candidates stacked, QFN: KLD gate vs the r473 cut 0 at widths 1/4/256/512 (placement and doorbell-only arms, explicit and companion defaults; run on `752d4ccb9`, before the guard-only audit fixups), then on the final tree: decode text md5 `b315f659`, wide-read fingerprint `bc428b8b` and image fingerprint `e4590df507bd` all equal to the r473 cut; no agentic pass on r509; this candidate's own self-test (`textreuse_test.py`) passed on the r509 build: A 988 = new tail, B no splice over a special token).  Earlier: re-cut against r473 on 2026-12-10 (`v19-8e821c729-r473`; first cut 2026-12-03 on r419).
> The re-cut adds one fix (2026-12-09, below): the splice ran on **no** prompt once an mmproj was loaded.  **Not
> re-run on r473**: the checks below ran on the r419 tree and on the dev commit `3779f5b0d` (r462).  Default
> **on**; `LLAMA_SERVER_TEXT_REUSE=0` turns it off.  Independent of the other candidates: it applies alone, and `../host-moe-doorbell/` shares its file only for two
> placement calls in `load_model` (the bug reproduces with the doorbell off).  Contributed by Andrew Ward (GitHub `ioctlLR`), who is the patch's author.
> Nothing here is part of `patches/`, `release.json` or `rdna-boosts-all.patch`.  Where it lands on promotion is the
> maintainer's decision; it is not asked for here.

## Files

| file | what | sha256 |
|---|---|---|
| `server-text-reuse.patch` | the candidate: `align_task_tokens()` in `tools/server/server-context.cpp`, called before slot selection; 1 file, +110 | `adc8dd62a1ff3b23b65ec5bee039674bc563f6f4053fa9804df4ddf9d05e6227` |
| `textreuse_test.py` | self-check against a running server (stdlib only): forces a non-canonical split, re-sends the text, checks what was evaluated | — |

`git am` on the r513 tip (`4dcf295bd`) -> tree **`7bace646d71442b0830114493257eec4e604e444`**.
`apply-all.sh --include-beta` applies it last of the seven candidates and gives **`30dae08e1db5dcff7e6bf977da57ed6d8eb72d9b`** (verified on a fresh checkout, 2026-12-14).

## Why

Seen in agentic use (Qwen3.8-Flash-Next, a hybrid GDN model): after a 10,148-token turn (long thinking + a bash
tool call), the next request re-read **10,346 tokens in 39.5 s**, and after a 20,242-token turn **20,280 tokens in
25 s**.  From the server's `f_keep`, the cache broke about 233 and 345 tokens into those turns' thinking, both inside
coined words.  A generate-then-re-send probe reproduced the mechanism: the model produced `chunk`+`Z`+`Near` where
the tokenizer gives `chunk`+`ZN`+`ear`.  The text is identical; the token ids are not.  (The two agentic breaks
were located, not traced to their exact tokens: the raw generated ids were not logged.)  On an attention-only model the
loss is just the tokens after the split; a recurrent model cannot roll back into the turn and returns to the last
checkpoint before it, so one sampled split costs the whole turn.  With `f_keep < 0.5` the server also saves the
old prompt state to the RAM cache first (3.6 s for a 19K-token state here).


## Fix in the re-cut: text reuse with an mmproj loaded (2026-12-09)

The splice returned early on `has_mtmd`, which means "the model has an mmproj", not "this prompt has an image".  So
on a server with an mmproj it never ran, and each re-sent reply that was tokenized differently was read again.
It now skips only when real media lies after the common prefix, reads tokens through `operator[]` (`get_tokens()`
asserts `!has_mtmd`), and splices in place.  Test (r462 dev commit `3779f5b0d`, mmproj loaded, four points of a real
agentic transcript; request A generates, B sends the reply back plus a tool result): tokens re-read in B 6,226
before, **70** after; file-write replies of 2,724 / 3,349 tokens re-read 2,742 / 3,367 before, 16 / 16 after.  Each
splice fixed a ~6-token split near the reply's end.
## How it works

Before `slot_sched.select()`, for the idle slot with the longest token prefix `p`:

1. Decode the new prompt's tokens from `p` on into bytes, noting where each token starts.
2. Walk the slot's cached tokens from `p` on while their bytes match.  A special token on either side (by vocab
   attribute: CONTROL, USER_DEFINED or UNKNOWN) must be the same token at the same byte offset, so a cached plain-text
   spelling of `<tool_call>` never stands in for the special token, and the other way round.
3. Stop at the last point that is **also a token boundary of the new prompt**, and splice: cached tokens up to
   there, then the request's own tokens from there.  Nothing is re-tokenized, so the request's tokenization rules
   (special-token parsing, the delivery's tool-text marking) are untouched for everything the cache does not cover.

Skipped for multimodal prompts.  Cost: one detokenization of the new prompt's tail and of the matching part of
the cache, per request.

## Variables

| variable | default | class | what it does |
|---|---|---|---|
| `LLAMA_SERVER_TEXT_REUSE` | on | A/B | `0` turns the splice off (token-prefix matching only, as in r419) |

## A/B (2026-12-13, all candidates stacked, r509 cut; the r513 cut gives the same text and speed)

1 x R9700 (gfx1201, 32 GiB), Ryzen 9 9950X3D, 60 GB RAM, ROCm 10.1.0.  Fresh server per arm per round, medians of the
warm rounds (first dropped), `ROCBLAS_USE_HIPBLASLT=0` on every arm, fixed expert map with `GGML_CUDA_HOST_MOE_ADAPT=0`
where placement is on.  QFN = Qwen3.8-Flash-Next UD-IQ4_XS (`-c 131072`, shared Q4_K_M MTP head); Qwen4 =
Qwen4-35B-A3B (unsloth Q8_0 / UD-Q4_K_XL, Q8_0 MTP head).

| model | baseline | result |
|---|---|---|
| QFN | `LLAMA_SERVER_TEXT_REUSE=0`, `textreuse_test.py` | split-turn re-send: **988 vs 3,039 tokens evaluated** (only the new tail); the special-token guard holds |


## Measured / verified (1 x R9700, Qwen3.8-Flash-Next UD-IQ4_XS, `-ncmoe 32`, MTP head, 128K q8_0; 2026-12-03)

* `textreuse_test.py` on the `--include-beta` tree (`0c43b735`).  **A**, a split 1138 tokens before the end of a
  4850-token cache: the re-send evaluates **1010** (the new tail) with the patch (log: `token prefix 3707 -> 4850`),
  **3062** with `LLAMA_SERVER_TEXT_REUSE=0`.  **B**, cached plain-text `<` + `tool_call>` against a re-sent special
  `<tool_call>`: no splice past it (3053 evaluated).  B failed on the first version of the guard, which tested for an
  empty plain-text piece: USER_DEFINED tokens render as text, so it spliced (1010).  Fixed before this cut.
* Purity: A3B same-seed greedy `llama-cli` (which runs the server code in this delivery) on `0c43b735` is
  identical to pure r419 (r419 cut; still identical on that cut's three-beta tree `6ec1b77e`).  A greedy run from a cold slot never
  reaches the splice; the patch changes only which tokens a warm re-send evaluates, not what it outputs for a given
  token sequence.
* Generate-then-re-send probe, 4 long tool-calling turns (0.7-13K tokens each), before the patch: at least 1 of the 4
  re-sends broke at a sampled split (`chunk`+`Z`+`Near`).  With the patch, 4 more turns: each re-send evaluated
  15-16 tokens (the tool result).  None of those 4 happened to contain a non-canonical split, so they show no
  regression but do not exercise the splice; `textreuse_test.py` does.

**Not run:** the container matrix, `-np > 1` with several idle slots competing (the splice picks the slot with the
longest token prefix, which `select()` then also picks in the common case), multimodal (skipped by design), and an
agentic run with the patch (the pre-patch run is the evidence above).

## Limits

* **Not the cache-ram path.**  Only the idle slots' live caches are matched; a state restored from `--cache-ram`
  is still matched by tokens.
* **One splice point.**  After the first byte mismatch the rest is the request's own tokens, as before.
* **Byte-level BPE assumption** (pieces decode independently).  For a vocab whose pieces do not, the byte walk
  simply finds less to splice; it cannot produce tokens that decode to other text, because every spliced token's
  bytes were matched.

## Credit

Patch author: Andrew Ward `<1795310+ioctlLR@users.noreply.github.com>` (the `From:` line), with
`Co-Authored-By: Claude Opus 5.5` in the message.  The `CONTRIBUTORS.md` row is for the maintainer to add at
promotion.
