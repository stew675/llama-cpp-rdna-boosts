# server-prefill-ttft-srtf-r735

> `llama-server` concurrent prefill TTFT scheduler: SRTF completion-first prompt budgeting,
> completion-step duty exemption, starvation-group oldest-waiter-first ordering, and checkpoint
> tail-cut preservation (opt-in skip), rebased cleanly onto `v20-2836c22f3-r735`
> (canonical tree `df48f0f919c5d0f88aedf3748dd5c860dc2279d8`).
>
> **Kill-switch `LLAMA_SERVER_PREFILL_SRTF=0` restores the exact `r735` scheduler path (`SKIP_TAIL` also inert).**
> Top-level `ENVIRONMENT.md` and `DIAGNOSTIC.md` are intentionally untouched here.

## Base & Attribution

- Base release: `v20-2836c22f3-r735` (upstream base `2836c22f3`, base tree `a553bb5e775933583361db8f88d8ce9431acfbb2`, canonical tree `df48f0f919c5d0f88aedf3748dd5c860dc2279d8`, derived tip `3269a4673`).
- Patch artifact: `0001-server-prefill-ttft-srtf-r735.patch` (`180647` B, SHA-256 `662279fe2c8a460e4be881315d6b90611fe7e6a360a5d61a211a9113c041aed4`, pure `git diff`, 4 files).
- Disjoint from merged PR `#713` (UTF-8 token observation): `tools/server/server-context.cpp` edits stay strictly in the scheduler region, and `tools/server/server-task.cpp` is untouched.
- Zero hub header changes (`include/`, `ggml/include/`, `common/` untouched; only private header `tools/server/server-prefill-plan.h` added).
- Build and offline verification scope: **Windows ROCm / MSVCRT** (`gfx1201` build + Clang++/MSVC offline unit tests); Linux/macOS native builds were not executed on this host.
- Silicon verification scope: **Windows 11 / dual AMD Radeon AI PRO R9700 (`gfx1201`)** host across `10` concurrent `llama-server` runs (`c=4`, `n=256`, `--no-cache-prompt -cram 0 --no-context-shift`).

## Target Fold Blocks (per `r735`, 4 files, 0 hub headers)

| Block | File(s) | Summary |
|---|---|---|
| `0016` | `tools/server/server-context.cpp` (scheduler, admission, duty, wait-step accounting hunks) | Adds `LLAMA_SERVER_PREFILL_SRTF` / `STARVE` / `SKIP_TAIL` config and promotes `ckpt_short_tail` to a member; extends `prefill admission:` log with `srtf / starve / skip_tail`; adds `collect_prefill_reqs()` aligned with real fill eligibility (`prompt_fill_this_step()` / `can_batch_with()`), trailing-media-safe `remaining`, and completion-block flags (tail cut, user-message checkpoint boundary, active media step, optimistic prefix, early fill breaks); updates wait counters strictly from actual progress (`max(n_tokens_cur, n_past delta)`). |
| `0019` | `tools/server/server-prefill-plan.h` (new, 436 lines), `tools/server/server-context.cpp` (`#include`, `batchable()`, `completes_this_step`, `should_break_checkpoint_tail()` seam) | Pure C++17 zero-dependency planner: SRTF budget allocation with strict descending `wait_steps` ordering inside the starved group; `req_can_complete()` gating; duty decision helpers; `checkpoint_tail_blocks_completion()` and `user_message_ckpt_blocks_completion()` mirroring `r735` checkpoint invariants. |
| `0018` | `tests/test-server-prefill-ttft.cpp` (new, 2494 lines), `tests/CMakeLists.txt` (+3) | Release-active (`-DNDEBUG`) offline unit test (`435` checks) and `16` deterministic `--falsify-ttft-*` negative controls, registered alongside `test-server-utf8-token-obs.cpp` (`LABEL "main behavior"`). |

## New Environment Variables

| Variable | Default | Semantics |
|---|---|---|
| `LLAMA_SERVER_PREFILL_SRTF` | `1` (on unless `0`) | Master switch for SRTF completion-first prompt budgeting and completion-step duty exemption. `0` restores the exact `r735` scheduler path (`SKIP_TAIL` also inert). |
| `LLAMA_SERVER_PREFILL_SRTF_STARVE` | `4` (clamped `1..64`) | Consecutive steps with actual fill below `window / 4` (or `0`) before a slot enters the starved group, ordered strictly by descending `wait_steps` (oldest waiter first). |
| `LLAMA_SERVER_PREFILL_SRTF_SKIP_TAIL` | `0` (opt-in) | When `1` and SRTF is enabled, skips the `4`-token / `4+n_ubatch` near-tail checkpoint cut on completion steps. Does not bypass user-message checkpoint boundaries. `-ctxcp 0` naturally has no tail cut. |

## Key Invariants & Review Closure

Independent cross-family final sign-off passed with `0/0/0/0` (P0/P1/P2/P3):

1. **Starvation prevention**: starved slots (`wait_steps >= starve_limit`) are prioritized strictly by descending `wait_steps` instead of shortest remaining (`test_rotating_starvation` + `--falsify-ttft-starve-order`).
2. **Eligibility and actual-fill accounting**: `collect_prefill_reqs()` mirrors `iterate()` batch compatibility (`can_batch_with()` / `batchable()`), continuous batching, and KV room caps; wait counters update strictly from actual fill after the fill loop (`4` negative controls RC=1).
3. **Checkpoint and multimodal safety**: default `SRTF=1` preserves `r735` near-tail checkpoint cuts; tail cuts, optimistic prefix rollbacks, user-message checkpoint boundaries (`SKIP_TAIL=1` cannot bypass them), active multimodal chunks, and early fill breaks (`n_tokens_split`, `wait_shared`, `alora_invocation_start`) block completion-step duty exemption.
4. **Trailing pure-media slot retention**: `req.remaining` keeps media placeholders so slots whose remainder is media-only stay eligible for budget; `srtf_added` tracks `max(n_tokens_cur, n_past delta)` so pure-media progress clears/updates wait counts (`test_p3_trailing_media_drop` + `--falsify-ttft-trailing-media-drop`).

## Offline Verification Matrix (Windows Release, `-DNDEBUG`)

### Unit Tests (`tests/test-server-prefill-ttft.cpp`)

| Toolchain | Flags | Warnings | Positive | Negative (`16` `--falsify-ttft-*`) |
|---|---|---:|---|---|
| Clang++ Default (AMD clang 23.0.0) | `-std=c++17 -O3 -DNDEBUG -Wall -Wextra -Werror` | `0` | `checks=435 fails=0` (`RC=0`) | `16/16 RC=1` |
| Clang++ Scalar | same + `-mno-avx2 -mno-avx -mno-sse4.2` | `0` | `checks=435 fails=0` (`RC=0`) | `16/16 RC=1` |
| MSVC `cl.exe` 19.42 | `/nologo /utf-8 /std:c++17 /O2 /DNDEBUG /W4 /WX /EHsc` | `0` | `checks=435 fails=0` (`RC=0`) | `16/16 RC=1` |

Total: `3/3` positive runs `435/435` (`RC=0`), `48/48` negative controls `RC=1`:

- `--falsify-ttft-waterfill`: `checks=361 fails=20`
- `--falsify-ttft-no-duty-exempt`: `checks=335 fails=6`
- `--falsify-ttft-tail-cut`: `checks=409 fails=2`
- `--falsify-ttft-no-starvation`: `checks=435 fails=1`
- `--falsify-ttft-drip-starvation`: `checks=435 fails=1`
- `--falsify-ttft-killswitch-leak`: `checks=360 fails=18`
- `--falsify-ttft-starve-order`: `checks=435 fails=3`
- `--falsify-ttft-ignored-batch-compat`: `checks=435 fails=4`
- `--falsify-ttft-ignored-cont-batching`: `checks=435 fails=3`
- `--falsify-ttft-ignored-kv-room`: `checks=435 fails=4`
- `--falsify-ttft-planned-wait-reset`: `checks=435 fails=1`
- `--falsify-ttft-ignored-tail-duty`: `checks=435 fails=4`
- `--falsify-ttft-optimistic-prefix`: `checks=435 fails=9`
- `--falsify-ttft-user-msg-ckpt-duty`: `checks=435 fails=12`
- `--falsify-ttft-mtmd-short-tail-duty`: `checks=435 fails=13`
- `--falsify-ttft-trailing-media-drop`: `checks=435 fails=14`

### Production TU, System Headers, Patch & Release Build

- `tools/server/server-context.cpp` (with `server-prefill-plan.h`): Clang++ Default/Scalar `-fsyntax-only` `RC=0` with `0` warnings (`-Wno-unused-function` only suppresses pre-existing `common/jinja/` headers); MSVC `/W4 /c` `RC=0` with `0` warnings on changed lines (`60` pre-existing warnings in untouched lines/headers).
- `scripts/check-system-headers.py --diff-from HEAD~1`: `4` delivered files (`2` whole, `2` inserted lines), `3400` lines judged, `0` violations, `RC=0`.
- `git diff --check`: `RC=0`. Forward apply on clean `v20-2836c22f3-r735` tree (`df48f0f9`) and reverse apply (`-R`) with `core.autocrlf=false --check --whitespace=error`: both `RC=0`.
- ROCm Release (`gfx1201`, AMD clang 23.0.0, Ninja, OpenMP ON): only `llama-server-impl.dll` rebuilt (`12.94 s`, `1 == 1` warning, `+0` delta, `8/8` other core binaries byte-identical to `base_r735`).
  - `base_r735` `llama-server-impl.dll`: `8691712` B, SHA-256 `0A2F3846030E2BFA7025308BA5CCD7069DDA471FDDB4EECF53E64CC555A1DDAB`
  - `p03_ttft` `llama-server-impl.dll`: `8711680` B, SHA-256 `59EE7D27848BE7746AE873EFBBDF6C9726123FEB2B79D55DAB725AF5741D02B9`

## Silicon Verification on Dual-R9700 Host (`gfx1201`, Windows 11)

All `10/10` runs (`c=4`, `n=256`, `-c 65536 -ctk q8_0 -ctv q8_0 -fa on -b 4096 -ub 4096 -np 4 --no-cache-prompt -cram 0 --no-context-shift --seed 42`, `MOE_CPU_MISS_POOL=0`, `ROCBLAS_USE_HIPBLASLT=0`) passed Win32 Toolhelp32 loaded-module SHA-256 verification against `p03_ttft` `llama-server-impl.dll`, with `4/4` HTTP `200` completions per run, `remaining_process_count == 0`, unchanged read-only heatmap prior SHA-256, and verified `prefill admission:` flags (`srtf = off/on`, `skip_tail = off/on`).

- `M4b-1`: `Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S`, `2x` `-sm tensor`, `4x2048` tokens
- `M4b-2`: `Qwen3.8-Flash-Next-Q4_K_M`, `2x` `-sm layer`, `4x2048` tokens
- `M4b-1 starve`: `Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S`, `2x` `-sm tensor`, `1x4096 + 3x512` tokens

| Run | OK | TTFT min / med / max (ms) | Agg Dec sum (t/s) | Wave wall / Srv span (ms) | vs `SRTF0` (min / med / max / wall / span) |
|---|---|---|---:|---:|---|
| `T3_M4b1_SRTF0` | `4/4` | 2732.7 / 5146.6 / 5345.7 | 200.88 | 10703.0 / 9997.4 | baseline |
| `T3_M4b1_SRTF1` | `4/4` | 3250.0 / 4234.2 / 4357.4 | 205.31 (`+2.2%`) | 9750.0 / 9063.4 | `+18.9%` / `-17.7%` / `-18.5%` / `-8.9%` / `-9.3%` |
| `T3_M4b1_SRTF1_SKIP` | `4/4` | 1438.0 / 3726.4 / 4215.2 | 173.55 (`-13.6%`) | 10187.0 / 9447.8 | `-47.4%` / `-27.6%` / `-21.1%` / `-4.8%` / `-5.5%` |
| `T3_M4b1_SRTF1_ctxcp0` (`-ctxcp 0`) | `4/4` | 2195.4 / 3102.6 / 4097.2 | 186.21 (`-7.3%`) | 9500.0 / 8794.0 | `-19.7%` / `-39.7%` / `-23.4%` / `-11.2%` / `-12.0%` |
| `T3_M4b2_SRTF0` | `4/4` | 11049.5 / 14573.0 / 21594.3 | 34.66 | 47171.0 / 46392.9 | baseline |
| `T3_M4b2_SRTF1` | `4/4` | 9496.2 / 14237.4 / 14946.9 | 32.32 (`-6.8%`) | 46000.0 / 45194.0 | `-14.1%` / `-2.3%` / `-30.8%` / `-2.5%` / `-2.6%` |
| `T3_M4b2_SRTF1_SKIP` | `4/4` | 5670.8 / 8443.4 / 11996.0 | 33.40 (`-3.6%`) | 40328.0 / 39547.5 | `-48.7%` / `-42.1%` / `-44.4%` / `-14.5%` / `-14.8%` |
| `T3_M4b1_starve_SRTF0` | `4/4` | 1695.6 / 1696.1 / 4204.0 | 170.05 | 9484.0 / 8742.5 | baseline |
| `T3_M4b1_starve_SRTF1` | `4/4` | 3119.0 / 3347.3 / 3726.8 | 204.05 (`+20.0%`) | 9172.0 / 8447.9 | `+83.9%` / `+97.4%` / `-11.3%` / `-3.3%` / `-3.4%` |
| `T3_M4b1_starve_SRTF1_SKIP` | `4/4` | 1368.6 / 1369.2 / 3495.4 | 175.09 (`+3.0%`) | 8797.0 / 8036.0 | `-19.3%` / `-19.3%` / `-16.9%` / `-7.2%` / `-8.1%` |

- **End-to-end wave throughput vs per-request decode-sum trade-off**:
  - Every `SRTF1` / `SRTF1_SKIP` / `-ctxcp 0` arm reduced both client wave wall time (`-2.5%` to `-14.5%`) and server request-span (`-2.6%` to `-14.8%`, first request entry to last SSE final frame), improving end-to-end batch completion throughput (e.g., `M4b-2` `SRTF1_SKIP` `1024 / 39.55 s = 25.89 t/s` vs `SRTF0` `1024 / 46.39 s = 22.07 t/s`, `+17.3%`).
  - Because earlier-completing slots begin decoding while remaining slots are still prefilling, the sum of per-request server decode rates (`Agg Dec sum`) trades `-3.6%` (`M4b-2 SKIP`, all `4x256` full) / `-6.8%` (`M4b-2 SRTF1`) / `-13.6%` (`M4b-1 SKIP`) / `-7.3%` (`M4b-1 -ctxcp 0`) against the lower TTFT and faster wave completion. No same-protocol external engine comparison is claimed in this submission.
- **Anti-starvation (`1x4096 + 3x512`)**:
  - `SRTF0`: 3 short prompts `1695.6-1696.2 ms` (short-3 median `1695.97 ms`), long prompt `4204.0 ms`.
  - `SRTF1` (default, keeps near-tail checkpoint cut): 3 short prompts `3119.0-3574.9 ms` (short-3 median `3119.65 ms`, `+83.94%`; all-4 median `1696.1 -> 3347.3 ms`, `+97.4%`), long prompt `3726.8 ms` (`max -11.3%`, agg dec sum `170.05 -> 204.05 t/s`, `+20.0%`, server span `-3.4%`).
  - `SRTF1_SKIP` (opt-in skip tail cut): 3 short prompts `1368.6-1369.5 ms` (`-19.3%`), long prompt `3495.4 ms` (`-16.9%`), wave wall `8797.0 ms` (`-7.2%`, server span `-8.1%`), agg dec sum `170.05 -> 175.09 t/s` (`+2.96%`, long-request decode rate `56.17 -> 56.14 t/s`), `4/4` complete with `0` starvation deadlocks.
- **Caveats & scope**:
  - **Default `SRTF1` tail-cut trade-off**: keeping the 4-token near-tail checkpoint cut by default preserves checkpoint parity with `r735`, but on mixed short/long waves (`1x4096 + 3x512`) it defers short-prompt completion until their tail step (short-3 median `+83.94%`, all-4 median `+97.4%` vs `SRTF0`); enabling `LLAMA_SERVER_PREFILL_SRTF_SKIP_TAIL=1` eliminated that delay in the mixed-wave test (`-ctxcp 0` disables tail cuts in code and was measured on silicon only on uniform `M4b-1`).
  - **No cross-arm 0-ULP claim**: changing concurrent batch composition, ubatch splitting, and slot pairing changes floating-point reduction order, so per-request `text_sha256` differs across SRTF arms (and `2` single requests hit natural EOS: `T3_M4b1_SRTF1_SKIP` slot 1 at `237` tokens, `T3_M4b2_SRTF1` slot 1 at `229` tokens).
  - **Baseline trailing-media path & OS scope**: `DONE_PROMPT` handling for empty-batch pure trailing media matches `r735` verbatim and was not model-verified on GPU. Verification is Windows-only host and dual-R9700 silicon; Linux/macOS native builds were not run.
