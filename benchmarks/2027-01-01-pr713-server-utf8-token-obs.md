# PR #713 — llama-server UTF-8 and stop-word token observation alignment (r729)

Contributor PR #713 (`@zhq445078388` / `yikuaier <445078388@qq.com>`), folded into blocks `0018` +
`0019` as a host-only correctness fix (no logit or generation-content change, no new env var, CLI
option, hub-header edit or block).  Merged into `main` (`251b9442`); submission archived at
`archive/work/pr-713-server-utf8-token-obs-r729/`; release `v20-2836c22f3-r729`
(tree `ca5b85cf36c4fc84d8c2d546fc38e41ab2dabf04`, derived tip `69f910e9d`).

## What was fixed

- `server_slot` now keeps a raw token observation for EVERY processed token (`generated_token_probs`
  and the cumulative `generated_token_end_bytes` array: `add_token()` O(1), `reset()` clears;
  `generated_tokens_within()` O(log N) via `std::upper_bound`, `generated_token_bytes()` O(1)).
- `send_stream_observations()` advances `n_sent_text` only through `validate_utf8(...)` for non-tail
  tokens, emits an empty-delta token observation for an incomplete lead-byte token instead of dropping
  the token, and emits residual bytes past the last token boundary with `include_token = false`;
  `flush_incomplete = true` is used only on the tail from `send_final_response()` on non-stop
  termination.
- `process_token()` searches complete stop words on the valid UTF-8 prefix `[n_sent_text, valid_len)`
  even while a trailing sequence is incomplete, truncates at the stop boundary and records exact
  `stop_keep_bytes` / `stop_kept_tokens`, skips the incomplete-defer override when clipped, and guards
  `STOP_TYPE_WORD` against context-limit / indentation-limit / EOG overwrites.
- The non-stream stop-word observation trim uses the exact kept complete tokens instead of the old
  `common_tokenize(stopping_word).size()` count heuristic.
- `tools/server/server-task.cpp`: OpenAI chat streaming emits `{"content": ""}` when a chunk has no
  text diff but does carry logprobs, so an empty-delta token observation is not dropped.

## Live base-vs-fix comparison (gfx1201 / ROCm 10.2, `Qwen3.5-4B-Q8_0`, temp 0, seed 42)

`llama-server` at `r728` (`build-rocm/bin-r728`) vs `r729` (tree `ca5b85cf`), `/completion` with
`n_probs 5`, `return_tokens true`, `cache_prompt false`:

| case | r728 tokens / probs | r729 tokens / probs | content r728 vs r729 | stream == non-stream on r729 |
| --- | --- | --- | --- | --- |
| Chinese 128-token generation | 128 / 126 | 128 / 128 | byte-identical | yes (128/128 both) |
| mixed-script (`a²+b²=c², H₂O, 🚀🌟`) | 85 / 77 | 85 / 85 | byte-identical | yes (85/85 both) |
| `stop=["\n"]` at first token | 1 / 0 | 0 / 0 | identical (empty) | yes (0/0 both) |
| `stop=[" "]` | 5 / 4 stream 5/5 | 4 / 4 | byte-identical | yes (4/4 both) |
| emoji paragraph | 60 / 60 | 60 / 60 | byte-identical | yes |
| `stop=[" OZZZ"]`, `n_predict=16` | 16 / 16 | 16 / 16 | byte-identical | yes |
| plain `The capital of France is` | 20 / — | 20 / — | byte-identical | yes |

- 54-point `n_predict` 1..12 x `stop` in {`\n`, ` `, `。`} x 2 Chinese prompts sweep: every r729 arm
  has stream content == non-stream content, no U+FFFD, and `len(tokens) == len(completion_probabilities)`
  when `n_probs > 0`; no mismatch between r728 and r729 content on any point.
- `/v1/chat/completions` streaming with `logprobs`/`top_logprobs` and
  `chat_template_kwargs: {"enable_thinking": false}`: content byte-identical r728 vs r729 (83 chars),
  chat logprob chunks rise to one per generated token (58 -> 64 on a 64-token Chinese reply; 3 -> 6 on a
  3-line stop reply) as the empty-delta fallback fires; non-stream chat content/logprobs unchanged.
- Before the patch: `server-context.cpp` dropped observations only when `!incomplete` and sent the
  whole accumulated delta on the completing token, which is the `128/126` and `85/77` deficit above.

## Offline unit test

`tests/test-server-utf8-token-obs.cpp` (Release-active, no plain `assert`, 211 checks):
- default: `211/211 PASS` on gfx1201 (`soar`), gfx1100 (`fingon`) and gfx1151 (`halo`) with
  `clang++ -std=c++17 -O2 -DNDEBUG -Wall -Wextra -Werror` (0 warnings);
- all seven falsification modes exit `RC=1` on all three boxes: `--legacy`, `--legacy-split-utf8`,
  `--legacy-early-emit`, `--legacy-drop-tail`, `--legacy-on2`, `--legacy-flush-split-utf8`,
  `--legacy-incomplete-mask-stop`;
- it is a standalone state-machine mirror, not linked production code; the production oracle is the
  live server HTTP A/B above plus the cross-arch builds/unit runs.  Added to the required offline
  ctest list (eleven delivery tests).

## Validated claim checklist

| claim | result here |
| --- | --- |
| patch applies cleanly on r728 / r729 tree | clean `git apply --check` on r728; folded with `--fix-whitespace` (no churn) into the release tree |
| unconditional raw token observation + O(1)/O(log N) cursor | code as described; 211-check mirror passes; live 128/128 and 85/85 |
| UTF-8-safe streaming flush (no split code point) | live content has 0 U+FFFD; mirror cases pass; all seven negative modes RC=1 |
| stop search on valid prefix with incomplete tail | mirror cases 10/11 pass; negative `--legacy-incomplete-mask-stop` RC=1 |
| STOP_TYPE_WORD preserved / tail flush on non-stop termination | mirror passes; `stop=["\n"]` 0/0 on r729 (r728 listed 1 stop token) |
| OpenAI chat empty-delta logprobs fallback | code present; live logprob chunks 58 -> 64 with identical content |
| no hub-header edit / no new env var / option / block | confirmed (only `tests/test-server-utf8-token-obs.cpp` adds its local `CHECK_U8` macro) |
| zero GPU/HIP kernels touched | confirmed (host C++ only; no `.cu`/`.cuh` change) |

## Release ladder (tree `ca5b85cf36c4fc84d8c2d546fc38e41ab2dabf04`, derived tip `69f910e9d`)

- `validate-set.sh` PASS (strict 21/21 fresh-tarball apply, tree match, whitespace OK, closure 22 within
  ratchet 32, block syntax 73 within 76, rung 0 unexplained / 0 moved / 1 new, hub churn 0, credit 67
  handles / 289 rows / 0 debt, numeric 118 rows).
- whole-set `all` builds rc 0 on gfx1201 (`soar`), gfx1100 (`fingon`), gfx1151 (`halo`);
  `check-shlib-symbols.sh` 16/16 on all three; `check-gen-docs.sh` OK; `check-offline-tests.sh` PASS
  (4 environment-exempt, `test-server-utf8-token-obs` required).
- canonical `gate-prefill-logits.sh` **0.000000 / 100.000 %** against the recorded gfx1201 base;
  `gate-moe-cpu-pool.sh` PASS (`e378db26a5fb` default/off/opt-in, fault arms 0-ULP, journal clean);
  `gate-host-pool.sh` **64/64** (`83d058e8af9c`, tsplit `e8e834bc572a`); `gate-moe-promise.sh` PASS
  (`c16ca3874bc2`); `gate-host-expert-text.sh` 3/3 (`339 chars sha=6081bf0ddec4`, pin
  `bed4f0c88454`); `gate-moe-residency-repro.sh --quick` PASS (`5b864cccc2a1`, evictions 9340,
  acceptance 0.67568); `gate-fusion-alias-copy.sh` PASS; `gate-state-pipe.sh` PASS;
  `gate-spec-purity.sh --no-probe --no-four-axis` PASS (q8_0 `0fc94bf844e5`, bf16 `9fde951db8b9`);
  `gate-moe-cache-cli.sh --no-prefix` PASS; `gate-optional-build.sh` SKIP (0 optional).
- MTP four-axis Protocol A (Qwen3.6-35B-A3B UD-Q4_K_M, 1 GPU, `-n 3000`, bf16 KV, `-b/-ub 1024`,
  draft-mtp n3 vs none) `none == draft-mtp` all axes: R `9274 87870767ff66`, P `6226 83c8ddd5aac7`,
  C `12654 8a6a5dbf15cb`, K `2173 b99f18798b64`; draft-mtp faster on all four (209.0 / 202.5 / 229.8 /
  250.5 vs 115.1 / 112.6 / 115.2 / 116.1 t/s).
- `llama-batched-bench -npp 16 -ntg 32 -npl 1,4,8` (27B Q8_0, 3-GPU tensor, q8_0 KV) rc 0, TG 31.19 /
  131.37 / 228.43 t/s.
- coherence 4B `111 chars sha=7e6229b260f6` (1-GPU layer and 3-GPU tensor), gfx1100 9B `116 chars
  sha=0fcee4c7c9cb` (`fingon`), gfx1151 4B `111 chars sha=7e6229b260f6` (`halo`); GPU journals clean
  on all three boxes.

## Not run / limits

- Windows 11 / MSVC / Ninja arms are the contributor's (`benchmarks`/PR body); not reproduced on Windows
  here.
- NVIDIA/CUDA compile: no NVIDIA host; the change is host-only C++ in two `tools/server/` files.
- Upstream's `tools/server/tests/unit` pytest modules need packages this box lacks (`pytest`, `openai`);
  the manual HTTP A/B matrix above substitutes.  The realtime ASR synthetic-newline insertion path and
  `n_indent` emit-before-truncate path stay baseline-limited as declared by the submission.

## Gate evidence

Recorded with `scripts/gate-evidence.sh` on tree `ca5b85cf36c4fc84d8c2d546fc38e41ab2dabf04` (22 rows:
`validate-set`, `build-all`, `check-credit`, `check-shlib-symbols`, `check-gen-docs`,
`check-offline-tests`, `coherence`, `cross-arch-coherence`, `gate-prefill-logits`, `gate-moe-cpu-pool`,
`gate-host-pool`, `gate-moe-promise`, `gate-host-expert-text`, `gate-moe-residency-repro`,
`gate-fusion-alias-copy`, `gate-state-pipe`, `gate-spec-purity`, `gate-moe-cache-cli`,
`gate-optional-build`, `mtp-four-axis`, `llama-batched-bench`, `test-server-utf8-token-obs`).  See
`WORKLOG.md` 270101.017.
