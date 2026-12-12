# The tensor split consumes its staged slots in place (r501, `TODO` #388)

**Question.** `TODO` #388: the `-sm tensor` split gets the staging transport's depth, region and selector but not
its **fill-ahead** and **in-place consume**.  Is either still worth anything on the r500 tree?

**Answer.** The fill-ahead half is worth nothing (measured: a fourth staging buffer is 0.0 % on this form —
`benchmarks/2026-12-12-stage-select-per-form.md` §7), and the **in-place consume is worth +1.5 % / +2.9 %** at the
coverages where the selector stages.  It was blocked by a lifecycle defect, not by physics: the Meta backend's drain
and its RAII guard lived *inside* the `needs_rebuild` block, which closes ~380 lines before the child graphs are
launched, so the guard restored the tensor pointers (and would have dropped any cache view) **before** the consumer
ran.  Every in-place attempt therefore read the never-filled split input, which is the `3333…`/`////` corruption the
2026-11-27 campaign recorded and attributed to the expert cache.  With the drain moved to the launch site and the
slot registered as the cache's **identity view** of the table, in-place is correct by construction.

## 0. Conditions

| | |
|---|---|
| box | 3 x R9700 gfx1201, ROCm 10.2.0, **idle** (a desktop session alone moves a multi-slot arm by ~12-15 %, AGENTS.md item 7 — two of the numbers below were first taken with a browser open and were discarded) |
| build | the fix in flight (tree from `release.json` + the block-`0012` amendment) |
| shape | the campaign's field shape: 89k prompt, 2 cards `-sm tensor`, `-ub 8192`, `NCMOE=48`, `HOSTEXP=pinned LME=mirror LAZY=off`, `MOE_EXPERT_HEATMAP=load`, `GGML_SCHED_DEVGATHER=0` (force staging) / `=2` (force gather) |
| unit | the `Prompt: N t/s` figure of `llama-cli` (the same unit the campaign's tables use) |
| arms | `in-place` = default, `drain` = `GGML_STAGE_META_INPLACE=0`, `gather` = `GGML_SCHED_DEVGATHER=2`, rotating ABBA (n = 2-3 per arm; per-arm spread 0.0-0.2 %) |
| memory | `pswpout` **flat** (`2136164` before and after every sweep) and the same for the whole ladder; no arm paged |

## 1. In place vs the drain copy (the change's own A/B)

Flash-Next GSQ-IQ3_XXS, host set 40 925 MiB; coverage = settled arena / host set.

| coverage (`MOE_EXPERT_CACHE_MIB`/device) | in place | drain (`GGML_STAGE_META_INPLACE=0`) | delta | n |
|---|---|---|---|---|
| 39.9 % (8192 MiB) | **3063.6** | 3017.3 | **+1.53 %** | 3 / 3 |
| 60.0 % (12288 MiB) | **3198.4** | 3108.3 | **+2.90 %** | 2 / 2 |

The census behind it (`-lv 4`, field shape at 39.9 %): `staged in-place: set=3102 served=3102 declined=0` — every
staged chunk registered a view and every routed read was served off a ring slot (no `declined`, i.e. no chunk fell
back to the copy).  The kill-switch arm reads `set=0 served=0` and the transport says it drains.

## 2. Where the crossover sits now (it did not move)

Same shape, both transports, one arm per coverage point; the `-lv 4` decision line's own exposure is quoted so the
µs figure is not a fit of mine.

| coverage | exposure | in place | gather | winner | selector (66 µs) |
|---|---|---|---|---|---|
| 39.9 % | 110.0 µs | **3063.6** | 2838.6 | staged **+7.9 %** | STAGE |
| 60.0 % | 73.2 µs | **3198.4** | 3133.8 | staged **+2.1 %** | STAGE |
| 69.9 % | 55.0 µs | 3239.6 | **3292.2** | gather +1.6 % | gather |
| 80.0 % | 36.8 µs | 3285.4 | **3452.2** | gather +5.1 % | gather |

A linear fit of (stage advantage, exposure) between the two middle points puts the crossover at **≈ 62.7 µs**
against r497's 62-70 µs and the shipped 66 µs threshold.  **So the drain copy was not what set the crossover**: it
was worth 1.5-2.9 % where staging runs, and the form's crossover is a property of the split itself (one fill per
device slice, issued at the split's copy-input point).  `GGML_SCHED_STAGE_EXPOSE_US_SPLIT` therefore stays 66, and
the r497 calibration needs no re-tuning — the campaign's step 5 ("re-calibrate the crossover") answers "no change".

## 3. Purity

The transport moves bytes, so both consume forms must read the same values:

* `scripts/gate-stage-keepup.sh` section G, small-MoE shape (2 cards, `-sm tensor`, partial arena): in-place,
  drain and gather all read **`sha=e2dde701fc04`** (one hash, three arms);
* the same three arms on the field shape (`-c 8192 -ub 4096`): **`sha=97a8c2a4929b`** on all three;
* `gate-prefill-logits` on the canonical point: **0.000000 / 100.000 %**;
* `gate-prefill-logits --ab "GGML_STAGE_META_INPLACE=0"` on a 2-card `-sm tensor` host-expert point: mean KLD
  **-0.000000**, same-top-p **99.976 %** — but that point (a `llama-perplexity` prefill at `-c 4096`) never carves
  the transport region and stages nothing (`set=0`), so it is **not** evidence about this change; the text identity
  above is.

The blind-redirect arm (`GGML_STAGE_META_REDIRECT=1`, which skips the cache view) reads the same text on every
coverage measured here, because the cache declines these prefill-width ops on a discrete box.  That is why the view
is registered rather than assumed: correctness must not rest on that decline (a prefill remap published by
`pf_in_place_locked`, or an identity table, would be served from the arena while the drain never filled the split
input).

## 4. What this does NOT close

* **The residual between the forms.**  The slot form crosses at 38 µs, the `stage_input` form at ~62.7 µs, and
  removing the copy did not move the latter.  What is left is the split's own shape (a fill per device slice with no
  pipeline), and the measured answer to "deepen it" is 0.0 % (a fourth buffer).  A layer-granular fill would need the
  layer-sized unit the review removed; it is not attempted here and nothing in this delivery depends on it.
* **The region carve timing.**  The first wide pass of a run still stages nothing (no region is carved yet, one
  `stage_buffer` WARN says so); that is the r362 layout rule, unchanged.
