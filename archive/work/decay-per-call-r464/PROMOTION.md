# PROMOTION.md — PR #443 into the delivery at r471

**Decision.** The maintainer's call (2026-12-10): take it, as a **policy/purity fix**, not as a throughput win.  The
LFRU decay clock counted routed IDs, so `MOE_EXPERT_CACHE_PERIOD` halved every `PERIOD / n_used` *tokens* at any call
width — a width-keyed policy, which the delivery does not ship elsewhere (`GREEDY-PURITY.md` §96-§99 hold the same
line for kernels).  The submission's revision states the unit correctly and brings the docs, the switch and the replay
model with it.  Measured on this box the change is neutral (see `benchmarks/2026-12-10-moe-decay-per-call.md`); the
submission's above-noise server cell did not reproduce.

## What shipped

* `ggml/src/ggml-cuda/moe-expert-cache.cu` — the submission's 13 hunks, verbatim in content.
* `ENVIRONMENT.md` §1.2 — the `MOE_EXPERT_CACHE_PERIOD` row, **generalised**: the unit is the CALL, so an `n_parallel`
  batched decode call stretches the token window exactly as an MTP verify call does (the submission's row said MTP only).
* `DIAGNOSTIC.md` §1.2 — the `MOE_EXPERT_CACHE_DECAY_PER_CALL` kill switch, with the claim **corrected**: "residency
  only, the output does not change" was an invariant the delivery cannot make (residency is an input to greedy text on
  a partial arena, §89); the row now states the measured arms and keeps the `MOE_EXPERT_HEATMAP=load` pin for text arms.
* `scripts/moe-trace-replay.py` — the submission's version (the shipped and pool models score the per-call clock;
  `--decay-per-call 0` scores the per-id clock).
* The submission's record — this directory, whole (README + `logs/` + the patch as submitted), unedited below the banner.
* `CONTRIBUTORS.md` — a `register` row (r383 policy: this is a layer block, not whole-cloth work, so no trailer).
* `benchmarks/2026-12-10-moe-decay-per-call.md`, `INVARIANTS.md` r471, `patches/README.md` blocks `0008`/`0012`.

## Hunk placement (the review judgement)

Rebuilt the chain from `patches/` at `8e821c729` and placed each hunk of the rebased diff (r470 tip + the submission's
patch = tree `2352624492c1`, the release tree) at the first rung whose text accepts it:

| rung | hunks | what |
|---|---|---|
| `0008` | 5 | the `dr_lag_nused` plumbing: the field, and its reset at every site that resets `dr_lag_n` / publishes a lag (`devremap_free_locked`, `devremap_alloc_locked`, the decline lambda, `publish`, `moe_cache_update_host`) |
| `0012` | 8 | the policy: `clock`'s doc + `dclock`/`last_ddecay`, the `g_period` unit + `g_decay_per_call` (its hunk context is `0012`'s exit-census globals), `parse_env`, `halve_counts_locked`/`decay_call_locked`, and the three call sites (`access_locked`'s decay removal, the eager pass-1 loop, the lagged remap loop) |

Why the policy group could not go to `0008`: its `g_period` hunk is anchored on globals `0012` introduces, and
**a declaration must not land later than its readers** — placing `g_decay_per_call` in `0012` while
`decay_call_locked` stayed in `0008` would have grown the block-closure inventory.  Moving the group together keeps
closure at its ratchet (10 violations, unchanged) and reproduces the measured tree exactly.

## Gates run on the shipped tree `2352624492c1`

`scripts/validate-set.sh` GREEN (strict apply, 20 patches, optional 2, file-set reconciliation 0 unexplained, closure
10 within the ratchet of 32, credit OK, tree `2352624492c1`); the submission's `gate-host-pool.sh` 61/61 at both
`GGML_MOE_DEVREMAP` arms (its own logs, this directory); the release's own re-runs are in `WORKLOG.md` 261210.012.

## Gate results on `2352624492c1` (2026-12-10)

| gate | verdict |
|---|---|
| `validate-set.sh` | GREEN — strict 20-patch apply, tree `2352624492c1`, optional 2 strict, file-set 0 unexplained / 1 new, closure 10 (ratchet 32, unchanged), credit OK, Windows lints clean |
| `gate-optional-build.sh` (47) | PASS at the cumulative tree `a5c7a672`; `check-shlib-symbols` clean |
| `gate-host-pool.sh` | **61/61** at `GGML_MOE_DEVREMAP=1` and **61/61** at `=0` (`MOE_EXPERT_CACHE_MIB=8192`) |
| `gate-host-expert-text.sh` | PASS 3/3 one text (`332 chars sha=248ba6052886`), library arm reported |
| MTP four-axis (Qwen3.6-35B-A3B Q8_0, auto arena, `-n 3000`) | text identical on all four axes r470 vs r471; `none == draft-mtp`; acceptance identical to 5 dp |
| `llama-batched-bench -npl 1,4,8` | REPORTED — neutral, no direction |
| `gate-prefill-logits.sh` (Gemma4-26B-A4B, 3 dev `-sm layer`) | PASS — mean KLD -0.000000, same-top-p 100.000 % |
| `check-gen-docs.sh`, `check-gpu-faults.sh` | clean |

**And the thing the submission's small-arena row could not say** (`INVARIANTS.md` r471 item 4): at `MOE_EXPERT_CACHE_MIB=8192` a
*speculator* arm reads two texts of the SAME build on stock r470 (`e8a81d5f6f52` / `9e4d95dad60c`), while 12288 and
the auto arena are stable and plain decode is stable even at 8192.  Pre-existing, pressure-thresholded, speculator-only
— recorded in `INVARIANTS.md` r471 item 4 with the evidence that rules out placement, the lagged remap, graph capture
and the CPU.  No `TODO` item was filed: the finding is fixed-or-asked, per `AGENTS.md` -> *TODO items need approval*.
