# PR #707 -- context-checkpoint short-tail opt-in (`LLAMA_SERVER_CKPT_SHORT_TAIL`)

Contributor: `@briansp2020` (PR #707, branch `wip/ckpt-short-tail-r713`, base r713, also applying to r714 and
cleanly to r719).  Integrated into block `0019` (last-touch; feature layer `0016`) at r720
(`v20-96585a55b-r720`, tree `ee521a90307f4ad5ff54811cfc36ea1d8a8a613f`, derived tip `31760a518`).
Submission archived at `archive/work/pr-707-ckpt-short-tail-r720/`.

## Mechanism

On a hybrid/recurrent (or SWA) server with context checkpoints enabled (`--ctx-checkpoints > 0`, default 32), the
server stops 4 tokens before the end of a prompt to create a checkpoint, so the last 4 tokens run in a separate
forward pass plus a state copy.  `LLAMA_SERVER_CKPT_SHORT_TAIL=K` (opt-in; unset/`0` = off, the pre-change split)
skips that break when the prompt fill starts with at most `K` prompt tokens left.  The tokens run in one pass, a
fresh short prompt creates no checkpoint, a cached prefix + short tail creates a checkpoint at the start of the
tail, and an `mtmd` chunk in the same fill keeps the break.  A prompt that starts with more than K tokens left is
unchanged (same split, checkpoint at `n - 4`, text).  For a short prompt the chunking equals
`--ctx-checkpoints 0`; greedy text can therefore move on near-ties (a chunking change, like a different `-ub`).
Maintainer decision (2026-12-31): **opt-in default OFF**, documented in `ENVIRONMENT.md` §88.

## Contributor measurements (theirs, 2x R9700 gfx1201, ROCm 10.2, legacy pool, `-sm tensor`, MTP n-max 3, q8_0 KV,
`-c 131072 -kvu`; prompt time ms, median of 9 after warm-up)

Fresh prompts:

| new tokens | Nano stock r713 | `=64` | Qwen4-35B-A3B Q4_K_M stock r713 | `=64` |
|---|---|---|---|---|
| 6-7 | 82 | 39 | 72 | 33 |
| 21-25 | 88-91 | 43-51 | 85 | 46-53 |
| 32-33 | 95 | 54 | 91 | 53 |
| 84-89 (over limit) | 106 | 107 | 92 | 96 |
| 1,344-1,409 (over limit) | 301 | 296 | 239 | 239 |

Two chats of several thousand tokens, 12 one-line follow-ups: mean per follow-up 130 -> 113 ms (Nano),
207 -> 173 ms (Qwen4).  Text: most chat replies differed from stock at some point on both models; a short
single-prompt test matched stock `--ctx-checkpoints 0` exactly on both; with the default (`=0`) all replies and
single-prompt text matched stock.  The contributor did not run RDNA3, NVIDIA, images, or the VMM pool; a batch
containing an image keeps the current behaviour.  Their `logs/run.sh` did not pin `ROCBLAS_USE_HIPBLASLT=0`
(their unexplained 1-in-48 flip on a 3.8K prompt where the change is inert is the documented §44 library
lottery).

## Delivery validation (tree `ee521a90307f4ad5ff54811cfc36ea1d8a8a613f`, ROCm 10.2, pins `ROCBLAS_USE_HIPBLASLT=0`)

**Gate 97 `scripts/gate-ckpt-short-tail.sh`** (4 server arms per box: default unset, `=0`, `=64`,
`--ctx-checkpoints 0`; Qwen3.5-4B Q8_0 gfx1201, Qwen3.5-9B Q8_0 gfx1100, Qwen3.5-4B Q8_0 gfx1151):

| box / model | short-prompt median prompt_ms default -> `=64` | ratio | short text `=64` == ck0 | default == `=0` | over-threshold prompt |
|---|---|---|---|---|---|
| gfx1201 Qwen3.5-4B | 23.2 -> 10.1 | 2.30x | yes | yes | text + checkpoint `n - 4` unchanged |
| gfx1100 Qwen3.5-9B | 29.1 -> 13.5 | 2.15x | yes | yes | text + checkpoint `n - 4` unchanged |
| gfx1151 Qwen3.5-4B | 46.1 -> 24.0 | 1.92x | yes | yes | text + checkpoint `n - 4` unchanged |

Short prompts: 5, 26 and 34 tokens; over-threshold prompt: 270 tokens; `=64` skips the `n - 4` checkpoint for every
short prompt while default/`=0` create it; `--ctx-checkpoints 0` creates none; clean GPU journal on all three.

**Mechanism/timing spot checks on Qwen4-35B-A3B Q4_K_M (2 GPU `-sm tensor`, q8_0 KV, local r719 tree)**:
fresh short prompts (5/15/22/26 tokens) 78.4 -> 36.7 ms, 136.1 -> 92.7, 110.4 -> 68.2, 99.1 -> 56.1; 3 of 4
short-prompt greedy texts differ from stock and are byte-identical to `--ctx-checkpoints 0`; 84/168/487/1344-token
prompts on Qwen3.5-4B unchanged in timing and text.

**Determinism of the 3.8K-prompt flip**: Qwen4-35B-A3B Q4_K_M 2-GPU tensor, 4326-token prompt, 48-token greedy,
`ROCBLAS_USE_HIPBLASLT=0`: 5 fresh server starts (3 for `=64`, 2 for `=0`) x 3 requests all read one hash
`1e4d0e539d5f9054` in both arms -- the contributor's unpinned 1-in-48 flip did not reproduce.

**Numeric point** (`scripts/numeric-defaults.tsv` row `r720-ckpt-short-tail`, class `opt-in`): server-side
full-vocab final-prompt-token logprob probe on Qwen3.5-4B Q8_0 over 12 short prompts (`=64` vs `=0`): mean KLD
**0.000503**, same-top-p **100.000 %** (`archive/work/pr-707-ckpt-short-tail-r720/logs/kld-{0,64}.json`).
`llama-perplexity` does not use server context checkpoints, so `gate-prefill-logits.sh` cannot reach this code;
the canonical prefill-logit gate on the unchanged default is **0.000000 / 100.000 %**.

**Release gates**: `validate-set.sh` PASS (strict 21/21, tree match, closure 17/32, syntax 73/76, rung 0
unexplained / 0 moved / 1 new, hub churn 0, credit 67 handles / 284 rows / 0 debt, numeric 117 rows); whole-set
`all` builds rc 0 on gfx1201/gfx1100/gfx1151; `check-shlib-symbols.sh` 16/16 all three; `check-gen-docs.sh` OK;
`check-offline-tests.sh` PASS (4 env-exempt) all three; `gate-ckpt-reuse.sh` PASS; `gate-server-text-reuse.sh`
20/20; `gate-park-idle-slots.sh`, `gate-kv-admit.sh`, `gate-cache-ram.sh --quick` PASS; MTP four-axis Protocol A
`none == draft-mtp` (R `8910 2410a21f3f75`, P `5910 4ee8cc6513e5`, C `12666 cc067c8ccfd9`, K `2167 5ebd156073f6`);
`llama-batched-bench -npp 16 -ntg 32 -npl 1,4,8` rc 0 (TG 32.48 / 140.54 / 224.80 t/s); coherence 4B
`7e6229b260f6` (1/3 GPU), fingon 9B `0fcee4c7c9cb`, halo 4B `7e6229b260f6`; `gate-optional-build.sh` SKIP;
`build-containers.sh --check-module --force` 11/11 arches; GPU journals clean.
