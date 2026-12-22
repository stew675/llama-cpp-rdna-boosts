# PR #576 / #589 — ngram-v2 drafter, opt-in deep replay and the test-reference fix (r597)

Promoted in `v20-6a72ead81-r597` (tree `eb8ae20d9c8f22cca5c2b41c119cdf35f778a198`, derived tip `05281540c`), folded into existing blocks `0000` + `0005` + `0012` + `0014` + `0016` + `0017` + `0019` with no new block.  Sources: PR #589 (`@katalystnord`, test reference + deep sweep) and PR #576 (`@MrLordCat` rdna-lab D169 design/code, `@katalystnord` port), archived at `archive/work/rs-depth-reference-r593/` and `archive/work/ngram-v2-replay-r593/`.

## Decisions

- **`LLAMA_NGRAM_V2_REPLAY` stays opt-in, default off** (maintainer decision 2026-12-22): 163 -> 367 MiB recurrent state on the 27B at depth 63, `-np 1` required, wide-verify (>16-row) arithmetic can move a near-tie, and the gain is setup-dependent (+1–3% on Qwen3.8/Qwen4, ~+8–10% where n-gram drafts are accepted on Qwen3.6).  May flip later.
- **PR #589 is promoted with #576**; its same-width reference default is `all`, answering TODO #491's gfx1151 `8,32` default (item closure awaits maintainer confirmation).
- **Credit:** `@MrLordCat` and `@katalystnord` recorded as `register` in `CONTRIBUTORS.md`; MIT attribution in `third_party/rdna-lab/` and `NOTICE`.

## Integration fixes / findings

1. **NemoChonk hard-cap ordering fixed.**  The r591 NemoChonk `-sm tensor` cap ran before the replay raise; with `--spec-type ngram-v2` alone `n_rs_seq` started at 0 so the cap was skipped and the raise lifted it to 63.  The cap now runs after the raise.  Verified on 3 x gfx1201 `-sm tensor` NemoChonk UD-Q4_K_XL: `n_rs_seq raised from 0 to 63` -> `NemoChonk under tensor split: recurrent rollback window 63 -> 4` -> final `n_rs_seq = 4`, rc 0.
2. **MoE band-clamp ordering caveat (documented).**  The replay depth request is made before the arena's post-context band clamp, so an active arena with replay on can allocate the unclamped depth while drafts are clamped to `band - 1` (memory over-provisioning, not wrong output).

## Validation (gfx1201 / ROCm 10.2 unless noted)

- `validate-set.sh` PASS: strict 21/21 apply, tree match, rung 0 unexplained / 6 new (2 options + 4 envs), closure 3 within ratchet 32, block syntax 63, hub churn 0 (2 code headers), credit 0 debt; whole-set `all` build rc 0; `check-shlib-symbols.sh` 16/16; `check-gen-docs.sh` OK; `check-offline-tests.sh` PASS (4 environment-exempt).
- `test-recurrent-state-depth`: default PASS 0 on gfx1201, gfx1100 (`fingon`) and gfx1151 (`halo`); deep `LLAMA_TEST_RS_DEPTHS=16,31,63 LLAMA_TEST_RS_ROLLBACKS=1,2,15,16,31,32,62,63` PASS 0 on all three, Phase D restore state 153.08..367.30 MiB at depth 63 (fingon/halo state 201.46..204.91 / 253.28..256.74 / 153.08..367.30 at 16/31/63).
- Coherence Qwen3.5-4B Q8_0 n24 `111 chars sha=7e6229b260f6` on 1 GPU and 3-GPU `-sm tensor` (and `halo`); `fingon` 27B Q5_0 n24 `109 chars sha=54e07e5a163c`.
- ngram-v2 text arms on Qwen3.8-27B GSQ-RCO IQ3_S (`-c 8192 -ctk q4_0 -ctv q4_0`):
  - zero-draft replay fix (reasoning, `-b/-ub 120 --spec-ngram-v2-n-match 256`, n=128): plain == `LLAMA_NGRAM_V2_REPLAY=1` `992 chars sha=bc6850210532`.
  - e0 prompt n=512: plain `1736 sha=e98b3f0df888`; n_max 7 + replay on == plain `1736 sha=e98b3f0df888`; default n_max 63 replay off `1862 sha=0de29ba872ba` / replay on `1768 sha=78353036f255` (the documented wide-verify near-tie trade; n=128 all arms matched plain `616 sha=da65b2ebdcad`).
  - `-lv 4` `ngram-v2` statistics fired (`#gen drafts = 4`, accepted 4).
- Server: `-np 1` logs `n_rs_seq raised from 0 to 63`; `-np 2` logs `LLAMA_NGRAM_V2_REPLAY=1 ignored ... needs a single slot` and keeps `n_rs_seq = 0`.
- `gate-prefill-logits.sh` **0.000000 / 100.000 %**; `gate-state-pipe.sh` PASS; `gate-ckpt-reuse.sh` PASS; `gate-spec-purity.sh --no-probe --no-four-axis` PASS (q8_0 + bf16 3-device tensor, plain == draft); `gate-moe-residency-repro.sh --quick --no-faults` PASS (claim 4/4 `86b796d314e3`, rows-host/pressure/trigger agree, `evictions=9235`, acceptance `0.68836`).
- MTP four-axis Protocol A on Qwen3.6-35B-A3B UD-Q4_K_M 3-GPU `-sm tensor` (`-n 3000`, `draft-mtp n3`): `none == draft-mtp` on all axes — R `9685 057b4fc0fc3b` acc 0.72718 (123.7 -> 228.9 t/s), P `5521 1dc620c6540b` 0.78487 (121.0 -> 238.0), C `12927 376929e0c778` 0.89248 (124.2 -> 266.4), K `2173 b99f18798b64` 0.98148 (124.6 -> 280.1).
- `llama-batched-bench -npp 16 -ntg 32 -npl 1,4,8` on Qwen3.8-27B Q8_0 (`q8_0` KV, 3-GPU tensor) rc 0, TG 32.03 / 136.85 / 233.52 t/s.
- Cross-arch carrier builds of tree `eb8ae20d9c8f22cca5c2b41c119cdf35f778a198` rc 0 on gfx1100 (`fingon`) and gfx1151 (`halo`), with default and deep `test-recurrent-state-depth` PASS 0.  GPU journal clean since 12:30 (full-journal `check-gpu-faults.sh` still flags the pre-existing 2026-12-20 23:16 fault, unrelated).
