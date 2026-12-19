# PR #575: rejected for promotion and closed (WIP DFlash cumulative-probability cut)

The submission (`wip/dflash-cum-cut-r573/` in PR #575, `@katalystnord`, base r573) adds two WIP patches for a
cumulative-probability draft cut (`LLAMA_DFLASH_P_CUM`, `LLAMA_DFLASH2_P_CUM`), both default off.  It was assessed
on r578 (`v20-c4b6890f8-r578`, base `c4b6890f8`) on gfx1201 / ROCm 10.2 and **not accepted for release
promotion**.  Reply posted at
[`#issuecomment-7876918619`](https://github.com/stew675/llama-cpp-rdna-boosts/pull/575#issuecomment-7876918619);
PR closed 2026-12-19.

## What was submitted

Two patches to `common/speculative.cpp` (r578 applies both cleanly):

* `0001-speculative-plain-DFlash-drafts-stop-where-the-chain.patch` (+14 lines): multiplies
  `cur_p->data[0].p` along a plain DFlash draft and breaks when the product falls below `LLAMA_DFLASH_P_CUM`.
* `0002-speculative-DFlash2-drafts-stop-where-the-chain-s-cu.patch` (+18 lines): multiplies the DFlash2 selector
  argmax probability along the lattice walk and breaks below `LLAMA_DFLASH2_P_CUM` (greedy only).

SHA-256 of the submitted files are recorded by the `.AS-SUBMITTED` copies here.

## Why it was rejected for promotion

1. **WIP-only and default-off.** The PR adds only `wip/dflash-cum-cut-r573/` files and no `wip/CAMPAIGNS.md` row,
   and both switches default to 0. Promotion would owe a default-on decision (a documented default threshold plus
   a kill switch, or a justified tuning default of 0), catalogue rows in `ENVIRONMENT.md` / `DIAGNOSTIC.md`, and
   a fold into block `0013` with the normal credit/archive records.
2. **The probability claim is inaccurate.** Plain DFlash's draft sampler chain is `top_k = 10` and the
   probabilities read from `cur_p` are renormalized over those 10 survivors; DFlash2 sums only over
   `selector_top_k` (16) candidates.  The product is therefore a top-k-conditioned estimate that overstates the
   true full-vocabulary acceptance probability, not "the chance that the whole draft is accepted".  The DFlash2
   switch is also silently ignored under probabilistic sampling.
3. **The verification is thin, stale and partly self-contradictory.**
   * The primary claim (+17 % on z-lab Qwen3.6-35B-A3B DFlash Q4_K_M) cannot be reproduced on this box: there is
     no plain DFlash head under `/llm/models/`, only DFlash2 heads.
   * The table omits `n_max` on rows 2-3; if row 2 is `n_max 15`, its 75.7 t/s does not lose to row 1's
     `n_max 7` 74.7 t/s, and it contradicts the patch commit message's 53.3 vs 73.1; if row 2 is `n_max 7`, the
     +17 % is not an `n_max 15` tail cut.
   * One run per row, while the submitter's own PR #574 README documents a ~10 t/s swing on the mixed prompt
     between identical runs (`33.3` to `43.4` t/s).
   * The DFlash2 +1.9 % figure is measured on r555.  A quick single-run r578 check on two local DFlash2 heads
     (27B UD-Q4_K_XL + DFlash2-Q4_K_M, 35B-A3B UD-Q4_K_M + DFlash2-Q8_0; greedy 512-token prose, `n_max 7`, one
     GPU) read identical text across unset / 0.3 / 0.5 (`4037cad3b983` and `c8ddb191ebcf`) and generation
     `69.0 -> 73.0/73.1 t/s` and `180.0 -> 191.4/195.0 t/s` (indicative only), not the cited +1.9 %.
   * No MTP four-axis protocol, no `llama-batched-bench -npl 1,4,8`, no multi-device or gfx1100/gfx1151 arms.
4. **Base tree.** The submission is cut against r573; the measurement and the record should be against the
   current release tree.

## What a revived submission would need

* Correct the probability description and the verification table/claims.
* Re-measure on the current tree with repeated/interleaved arms, the actual `n_max` per row, full commands,
  prompts and logs; include a reproducible plain DFlash arm or mark it as contributor-only.
* If kept as WIP: add the `wip/CAMPAIGNS.md` row and corrected README.
* If promoted: decide default-on/tuning value, docs and credit, fold into block `0013`, and run the promotion
  gates (same-seed text, MTP four-axis, `llama-batched-bench -npl 1,4,8`, multi-device, gfx1100/gfx1151).
