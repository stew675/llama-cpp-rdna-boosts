# PR #713 resolution -- llama-server UTF-8 and stop-word token observation alignment (r729, 2027-01-01)

**Submission.** Contributor PR #713 (`@zhq445078388` / `yikuaier <445078388@qq.com>`, branch
`wip/fix-server-utf8-token-obs-r722`), one WIP patch `0001-fix-server-utf8-token-obs-r722.patch`
(4 files, +862/-52, cut against r722 and applying cleanly to the r728 tree), plus the campaign
`README.md` and a `wip/CAMPAIGNS.md` row.  Merged into `main` (`251b9442`) for formal merged-PR
acknowledgement and the whole directory moved here (no stub).

**Assessment -- accepted; sound correctness fix, with small polish.**  All claims in the PR body and
README check out against the code and reproduce on r728 vs r729.  On the normal sampling `/completion`
path, r728 dropped every token observation (`generated_token_probs`) whose token ended inside a
multi-byte UTF-8 sequence (`if (!incomplete) { ... slot.add_token(result); ... }`) and only emitted
tokens on the completing token's turn, so `completion_probabilities` came up short of the generated
token count and stream/non-stream disagreed.  It also sent a partial UTF-8 tail as raw bytes when
flushing (JSON `dump_safe` turned it into U+FFFD) and searched stop words only when no tail was
incomplete, so an unfinished tail could mask an earlier complete stop word.  The stop-word non-stream
observation trim subtracted `common_tokenize(stopping_word).size()` tokens by heuristic rather than the
tokens actually past the stop byte.  The observed base defects on `Qwen3.5-4B-Q8_0`, gfx1201, temp 0,
seed 42, `n_probs 5`:

| case | r728 tokens / probs | r729 tokens / probs | content r728 vs r729 |
| --- | --- | --- | --- |
| Chinese 128-token generation | 128 / 126 | 128 / 128 | byte-identical |
| mixed-script generation (`a²+b²=c², H₂O, 🚀🌟`) | 85 / 77 | 85 / 85 | byte-identical |
| `stop=["\n"]` first token | 1 / 0 (stop token listed) | 0 / 0 | identical (empty) |

The fix:
1. keeps every raw per-token observation and a cumulative `generated_token_end_bytes` prefix array
   (`add_token()` O(1), cleared in `reset()`; `generated_tokens_within()` O(log N) via `std::upper_bound`,
   `generated_token_bytes()` O(1));
2. makes `send_stream_observations()` advance `slot.n_sent_text` only through `validate_utf8(...)` for
   non-tail tokens, emit an empty-delta token observation for an incomplete lead-byte token instead of
   dropping it, and emit residual bytes past the last token boundary with `include_token = false`; the
   `flush_incomplete = true` tail flush is invoked only from `send_final_response()` on non-stop
   termination;
3. searches complete stop words on the valid UTF-8 prefix `[n_sent_text, valid_len)` even while a
   trailing sequence is incomplete, truncates to the stop boundary, records `stop_keep_bytes` /
   `stop_kept_tokens`, and skips the incomplete-defer override when a stop word clipped;
4. guards `STOP_TYPE_WORD` against the context-limit, indentation-limit and EOG stop-type overwrites;
5. trims non-stream `tokens`/`probs_output` on `STOP_TYPE_WORD` to the exact kept complete tokens
   (replacing the `common_tokenize(stopping_word)` count heuristic);
6. `tools/server/server-task.cpp`: emits an OpenAI chat `{"content": ""}` delta when a chunk has no
   text diff but carries logprobs, so an empty-delta token observation is not dropped.

**Polish and placement.**  The adapted patch initializes `empty_tkn.tok = LLAMA_TOKEN_NULL` (the struct
has no default initializers) and removes a redundant double `delta_text` assignment in `process_token`.
No logit or generation-content change, no new environment variable, CLI option, `#define` (outside the
test's `CHECK_U8`), hub-header edit, `TODO` or numeric-register row.  Last-touch ownership matches the
submission's target: `tools/server/server-context.cpp` -> block `0019`; `tools/server/server-task.cpp`
had no prior block owner and is assigned to block `0019` by explicit owner (same server feature layer);
`tests/CMakeLists.txt` -> block `0018`, and the new `tests/test-server-utf8-token-obs.cpp` -> block
`0018` by explicit owner.  The submitted test is a standalone Release-active state-machine mirror
(211 checks; seven `--legacy*` modes all RC=1), not linked production code; its production oracle is
the live `llama-server` HTTP A/B plus the cross-arch whole-set builds.  Added to the required offline
ctest list (`scripts/check-offline-tests.sh`, `scripts/README.md`, eleven delivery tests).  Known
baseline limits explicitly untouched: the realtime ASR synthetic-newline insertion path (no
`generated_token_end_bytes` entry) and the `n_indent` emit-before-truncate path.

**Live arms (gfx1201, ROCm 10.2, `Qwen3.5-4B-Q8_0`, temp 0, seed 42).**
- 7-case `/completion` stream/non-stream matrix (Chinese, emoji, `stop=[" "]`, `stop=["\n\n"]`,
  `stop=[" OZZZ"]`, `stop=["U+27FA"]`, plain): content byte-identical r728 vs r729; stream content ==
  non-stream content in every arm; observation counts aligned on r729; no U+FFFD in content.
- 54-point `n_predict` 1..12 x 3 stop sets x 2 Chinese prompts sweep: stream == non-stream on every
  point, no U+FFFD, every r729 arm has `len(tokens) == len(completion_probabilities)` when `n_probs > 0`.
- `/v1/chat/completions` streaming with `logprobs`/`top_logprobs` and `enable_thinking: false`:
  content byte-identical r728 vs r729; logprob chunks rise to one per generated token
  (58 -> 64 on a 64-token Chinese reply, 3 -> 6 on a 3-line stop reply) as the empty-delta fallback
  fires; non-stream chat unchanged.
- `tests/test-server-utf8-token-obs`: 211/211 PASS + all seven `--legacy*` RC=1 under `-DNDEBUG` on
  gfx1201, gfx1100 (`fingon`) and gfx1151 (`halo`) (Clang++ `-Wall -Wextra -Werror`).
- Whole-set `all` builds rc 0 on gfx1201, gfx1100 and gfx1151; `check-shlib-symbols.sh` 16/16 on all
  three; `check-gen-docs.sh` OK; canonical `gate-prefill-logits.sh` 0.000000 / 100.000 %.
- Full release ladder and cross-arch coherence results are in `WORKLOG.md` 270101.017 and
  `benchmarks/2027-01-01-pr713-server-utf8-token-obs.md`.

**Remaining notes (recorded, not claimed fixed).**  Realtime ASR sequence-restart separator insertions
and `n_indent` truncation stay baseline-limited as stated in the submission; the submitted unit test
mirrors the logic rather than compiling production code; the submitter's Windows 11 / MSVC arms remain
theirs.

**Records.**  `WORKLOG.md` 270101.017; `INVARIANTS.md` r729; `patches/README.md` 270101.017;
`CONTRIBUTORS.md` (PR #713, `register`); `MANIFESTS.md` r729 row;
`benchmarks/2027-01-01-pr713-server-utf8-token-obs.md`;
`archive/work/pr-713-server-utf8-token-obs-r729/`; `wip/CAMPAIGNS.md`.
