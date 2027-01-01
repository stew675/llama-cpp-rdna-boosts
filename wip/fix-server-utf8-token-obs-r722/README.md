# `llama-server` UTF-8 & Stop-Word Token Observation Alignment (`wip/fix-server-utf8-token-obs-r722`)

## Base & Fold Target
- **Base release**: `v20-96585a55b-r722` (canonical tree `dde18b77f21fffd1aec52ec9963cb477419cd3c7`)
- **Branch**: `wip/fix-server-utf8-token-obs-r722` (rebased from round 17e `utf8_token_observation.patch`)
- **Target fold block** (by last-touch ownership in `origin/main:patches/`):
  - `tools/server/server-context.cpp` -> block `0019`
  - `tools/server/server-task.cpp` -> upstream file (no prior block in `origin/main:patches/`)
  - `tests/CMakeLists.txt` -> block `0018`
  - `tests/test-server-utf8-token-obs.cpp` -> new standalone unit test (folded with `0018`)

## Summary
Fixes incomplete UTF-8 token observation drops, stop-word boundary misalignment, partial-stop/UTF-8 interaction bugs, premature multi-byte stop leakage, incomplete-tail masking of valid-prefix stop words, termination tail observation loss, and `O(N^2)` byte-cursor scanning on the normal sampling `/completion` path in `llama-server`:
1. **Unconditional raw observation + `O(1)`/`O(log N)` byte tracking**: `server_slot` maintains `generated_token_end_bytes` updated in `O(1)` inside `add_token()` and cleared in `reset()`. `generated_token_bytes()` is `O(1)` and `generated_tokens_within()` uses `std::upper_bound` (`O(log N)`), keeping normal-path streaming observation overhead strictly `O(N)`.
2. **UTF-8-safe streaming flush (`send_stream_observations(..., flush_incomplete = false)`)**: Never splits an incomplete multi-byte UTF-8 sequence when flushing held-back tokens (e.g., partial stop `"STOP"` followed by `[E2 9F]`, `[BA]`): each token advances `slot.n_sent_text` only through `validate_utf8(...)`, emitting `delta=""` with token/logprobs for incomplete lead bytes and the complete code point once finished. Even when `flush_incomplete = true` at non-stop termination, non-tail tokens (`!(flush_incomplete && i + 1 == n_obs && target == safe_send_bytes)`) still advance strictly through `validate_utf8(...)`, so already-complete cross-token code points (e.g., `stop=["U+27FA X"]`, `[E2 9F]`, `[BA]`, `[E2]`, `n_predict=3`) are emitted intact (`U+27FA` followed by only the trailing raw incomplete byte).
3. **Zero premature leakage before multi-byte stop resolution & valid-prefix stop search**: Removed premature `send_partial_response` emission inside the `if (incomplete)` branch. `process_token()` computes `valid_len = validate_utf8(slot.generated.text)` and searches complete stop words on the valid UTF-8 prefix (`[n_sent_text, valid_len)`) using `find_stopping_strings(str_valid, str_valid.size(), true)` even when `incomplete` is true, so trailing incomplete bytes (e.g., `[20 E2 9F]` with `stop=[" "]` or `[E2 9F]` + `[BA E2]` with `stop=["U+27FA"]`) cannot mask an earlier complete stop word. A match truncates both the stop word and any incomplete tail, sets `stop_keep_bytes` / `stop_kept_tokens` / `stop_word_clipped = true`, and skips the `if (incomplete && !stop_word_clipped)` defer override so `STOP_TYPE_WORD` and `has_next_token = false` are preserved.
4. **Termination tail flush & `STOP_TYPE_WORD` preservation**: Guards context-limit, indentation-limit, and EOG stop-type updates against overwriting an already-matched `STOP_TYPE_WORD`. In `send_final_response()`, when `stream && stop != STOP_TYPE_WORD`, flushes any pending partial-stop or trailing incomplete UTF-8 observations with `flush_incomplete = true`.
5. **OpenAI chat empty-delta logprobs fallback**: `server-task.cpp` emits a `{"content": ""}` delta when a chunk has no text delta yet carries logprobs.

## Scope & Known Baseline Limitations
- Correctness fix, always active; no new env var or CLI option added.
- **Covered scope**: normal sampling `/completion` streaming/non-streaming paths and the OpenAI chat empty-delta logprobs fallback in `server-task.cpp` (reviewed and host-compiled; not directly hit via HTTP in this suite).
- **Out of scope / baseline limits**: does not modify or claim coverage of the baseline `n_indent` emit-before-truncate path (which can truncate after bytes were already streamed) or the realtime ASR synthetic-newline insertion path (which inserts newlines directly without updating `generated_token_end_bytes`).
- Zero edits to `include/llama.h` or `common/common.h`.
- Zero edits to top-level `DIAGNOSTIC.md` or `ENVIRONMENT.md`.
- Host-only C++ change; zero HIP/CUDA device kernels modified.

## Patch Hygiene
- File: `0001-fix-server-utf8-token-obs-r722.patch`
- Size: `51973` bytes
- SHA-256: `cd0cdc3b6cd0669f27378d32e168ba4a3b15ed223c40ccd5649e84ac0ac59cc4`
- Diffstat: `4 files changed, 862 insertions(+), 52 deletions(-)`
- Format: pure LF (`CR=0`), no BOM, pure ASCII (`non_ascii=0`)
- `git diff --check`: `RC=0`
- Forward/reverse `git apply --check --whitespace=error` on `base-r722`: `RC=0` / `RC=0`
- All 15 ordered overlay combinations with frozen PR-4 and PR-6 (3 singles, 6 pairs, 6 triples) forward + reverse + byte-exact restore (`core.autocrlf=false`): `RC=0`

## Offline Release Unit Tests & Falsification
`tests/test-server-utf8-token-obs.cpp` uses explicit `#include <cstdint>` (and `<algorithm>`, `<cstddef>`, `<cstdio>`, `<cstring>`, `<string>`, `<vector>`) with Release-active `CHECK_U8()` macros (no bare `assert()`). Covers Cases 1-11:
- Split multi-byte UTF-8 (Chinese 3-byte, emoji 4-byte, `#657` `33267`/`118` pattern verifying `" "` then `U+27FA` emission and 2 pure-incomplete empty-delta chunks).
- Stop word on token boundary, interior stop word, and UTF-8 followed by stop word.
- Partial stop `"STOP"` adjacent to split UTF-8 `[53]`, `[E2 9F]`, `[BA]` (strict per-chunk UTF-8 validation and simulated `dump_safe` zero `U+FFFD`).
- Multi-byte stop word `U+27FA` at byte 0 and after visible prefix (`"hi"`), zero token/prob leakage.
- Partial stop `"S"` held back at `n_predict`, EOG, and context limit; `STOP_TYPE_WORD` preserved when EOG/ctx limit collide on the same token.
- Incomplete trailing UTF-8 at `n_predict` EOF flushed identically across stream and non-stream.
- 100,000-token stream linear step-count assertion (`scan_steps <= 2 * N`).
- `flush_incomplete` preserving already-complete cross-token UTF-8 (`stop=["U+27FA X"]`, `[E2 9F]`, `[BA]`, `[E2]`, `n_predict=3` -> `""`, `U+27FA`, `[E2]`, serialized `U+27FA` + `U+FFFD`).
- Incomplete trailing UTF-8 not masking valid-prefix complete stop words (`[20 E2 9F]` with `stop=[" "]`, `n_predict=1`; `[E2 9F]` + `[BA E2]` with `stop=["U+27FA"]`, `n_predict=2`; `"ok"` + `[20 E2 9F]` with `stop=[" "]`, `n_predict=2`).

Results (all with `-DNDEBUG`):
- **Clang++** (`-std=c++17 -O2 -DNDEBUG -Wall -Wextra -Werror`): 0 warnings, default `211/211 PASS (RC=0)`.
- **MSVC** (`/std:c++17 /EHsc /O2 /DNDEBUG /W4 /WX /utf-8`): 0 warnings, default `211/211 PASS (RC=0)`.
- **Ninja-built** `test-server-utf8-token-obs.exe` (SHA-256 `c55ab6bb6b7a7b387d1451b0ee570616e90a3836cabb1d8c8c4353aa46f761da`, `87552` B): default `211/211 PASS (RC=0)`.
- All 7 counterexample modes return **`RC=1`** identically on Clang++, MSVC, and Ninja binaries:
  - `--legacy` (`44 fails`, `RC=1`)
  - `--legacy-split-utf8` (`15 fails`, `RC=1`)
  - `--legacy-early-emit` (`12 fails`, `RC=1`)
  - `--legacy-drop-tail` (`21 fails`, `RC=1`)
  - `--legacy-on2` (`1 fail`, `RC=1`)
  - `--legacy-flush-split-utf8` (`4 fails`, `RC=1`)
  - `--legacy-incomplete-mask-stop` (`9 fails`, `RC=1`)

## Build & Host Warning Audit
- Isolated Ninja rebuild (`build_pr5.log`): `RC=0`.
- `llama-server-impl.dll` SHA-256: `8a562315b13b509dcb6bbb25e8cbbcdb5ed7a48e026eacceed95165a65063123` (`8731136` B).
- Host `clang++` untruncated audit (`BASE` vs `PR`, normalized warning sequence):
  - `tools/server/server-context.cpp`: `RC=0`, `0 == 0` warnings (`seq_equal=True`, `+0` new)
  - `tools/server/server-task.cpp`: `RC=0`, `0 == 0` warnings (`seq_equal=True`, `+0` new)

## Dual-R9700 (`gfx1201`) Real-Silicon Verification
Config: `Qwen4-35B-A3B Q4_K_M`, `-sm tensor -dev ROCm0,ROCm1 -ngl 99 -ncmoe 40 -fa on -t 8 -c 4096 -np 1 -lv 4`, `MOE_EXPERT_CACHE_MIB=1024`, `MOE_CPU_MISS_POOL=0`, read-only heatmap copy, `temperature=0`, `seed=42`, `cache_prompt=false`, `n_probs=5`, `return_tokens=true`, endpoint `/completion`. Both arms exited cleanly (`base_r722`: `stop_rc=0`, `mods_ok=True`; `pr5`: `stop_rc=0`, `mods_ok=True` via Win32 Toolhelp32 8/8 module path + SHA-256 verification matching `manifest.json`). `tokens_sha256` is SHA-256 of UTF-8 comma-joined decimal token IDs. All 6 `pr5` cases reported `max_lp_diff=0.0` and `fffd=0`.

| Case | Arm | `ns` tok/prob | `st` tok/prob | Bytes (`ns_c`/`ns_p`/`st_p`) | `c_eq` | `t_eq` | `p_eq` (top-5) | `fffd` | `stop_type` | `tokens_sha256` (`ns` / `st`) |
| --- | --- | --- | --- | --- | --- | --- | --- | ---: | --- | --- |
| `zh_utf8` | `base_r722` | `128/125` | `125/125` | `645/645/645` | `True` | `False` | `True` | `0` | `limit` | `4560e7a5ff4f0fae` / `3e3cd017e5a3a10b` |
| `zh_utf8` | `pr5` | `128/128` | `128/128` | `645/645/645` | `True` | `True` | `True` | `0` | `limit` | `4560e7a5ff4f0fae` / `4560e7a5ff4f0fae` |
| `stop_complexity` | `base_r722` | `20/18` | `20/20` | `87/85/87` | `True` | `True` | `False` | `0` | `word` | `e8fdcffb983e9064` / `e8fdcffb983e9064` |
| `stop_complexity` | `pr5` | `19/19` | `19/19` | `87/86/86` | `True` | `True` | `True` | `0` | `word` | `d499f85c1a1a692a` / `d499f85c1a1a692a` |
| `stop_newline` | `base_r722` | `39/38` | `39/39` | `191/191/191` | `True` | `True` | `False` | `0` | `word` | `bb49fbfe385048ca` / `bb49fbfe385048ca` |
| `stop_newline` | `pr5` | `38/38` | `38/38` | `191/191/191` | `True` | `True` | `True` | `0` | `word` | `c63ce7edf09a0959` / `c63ce7edf09a0959` |
| `split_529_544` | `base_r722` | `560/560` | `560/560` | `2002/2002/2002` | `True` | `True` | `True` | `0` | `limit` | `e422de7fe77f40de` / `e422de7fe77f40de` |
| `split_529_544` | `pr5` | `560/560` | `560/560` | `2002/2002/2002` | `True` | `True` | `True` | `0` | `limit` | `e422de7fe77f40de` / `e422de7fe77f40de` |
| `mb_stop_iff` | `base_r722` | `3/0` | `2/2` | `2/0/2` | `True` | `False` | `False` | `0` | `word` | `2f7581cec44f41bb` / `790429df1689ab73` |
| `mb_stop_iff` | `pr5` | `1/1` | `1/1` | `2/2/2` | `True` | `True` | `True` | `0` | `word` | `3635a91e3da857f7` / `3635a91e3da857f7` |
| `partial_stop_budget` | `base_r722` | `16/16` | `16/16` | `79/77/77` | `False` | `True` | `True` | `0` | `limit` | `7636d648eadb9123` / `7636d648eadb9123` |
| `partial_stop_budget` | `pr5` | `16/16` | `16/16` | `79/79/79` | `True` | `True` | `True` | `0` | `limit` | `7636d648eadb9123` / `7636d648eadb9123` |

Note:
- `mb_stop_iff` uses `stop=["U+27FA"]` and `partial_stop_budget` uses deterministic `stop=[" OZZZ"]`, `n_predict=16`.
- The two Stage 4 edge cases (`flush_incomplete` with pending complete cross-token UTF-8 + trailing incomplete byte, and valid-prefix stop word masked by incomplete tail bytes) are covered by offline unit test Cases 10 and 11 (both positive and `--legacy-*` counterexample modes) rather than this 6-case live `/completion` matrix.
