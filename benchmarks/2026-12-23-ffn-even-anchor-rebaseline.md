# 2026-12-23 — `gate-ffn-even-split` 2-device Flash-Next anchors: re-base re-baseline, not the fusion alias fix (`TODO` #485, r605)

**Question.** `scripts/gate-ffn-even-split.sh` recorded `26b5705fa653` (default) / `499b43e3d185`
(`-of tp-ffn-even`) at r485. On the `6a72ead81` base (r579 tree `075df07d`) the same arms read
`bb750d655dde` / `f9165b1a6bb7`. Was that the expected re-base re-baseline, the multi-add fusion alias fix
(`3784507d3 -> 075df07d`), or an arithmetic regression?

**Instrument.** The gate's exact 2-device Flash-Next arm: `HIP_VISIBLE_DEVICES=0,2`, pins
`MOE_EXPERT_HEATMAP=load` and `ROCBLAS_USE_HIPBLASLT=0`, `llama-cli -m <Flash-Next GSQ-RCO IQ3_S shard 1>
-ngl 99 -sm tensor -ncmoe 47 -lme 47 -ub 4096 --load-mode dio -f prompts/prose-rdna-boosts.txt -n 128
--seed 42 --temp 0 --no-display-prompt --single-turn` (and `-of tp-ffn-even` on the opt-in arm). All arms
were run on gfx1201 / ROCm 10.2, one at a time, with the same prompt and pins.

| tree (base) | default text | `-of tp-ffn-even` text |
|---|---|---|
| r512 `0a1b92307` (base `8e821c729`, pre-r546) | `26b5705fa653` (r485 anchor) | `499b43e3d185` (r485 anchor) |
| r545 `5c0a68813` (base `8e821c729`, last old-base release) | `26b5705fa653` | `248118c66f6b` |
| r578 `fe15904dd` (base `c4b6890f8`) | `bb750d655dde` | `f9165b1a6bb7` |
| r579 pre-fix `3784507d3` (base `6a72ead81`) | `bb750d655dde` | `f9165b1a6bb7` |
| r605 `084a30d24` (base `6a72ead81`) | `bb750d655dde` | `f9165b1a6bb7` |

**Reading.**
- The r485 pair reproduces exactly on the pre-r546 base (`8e821c729`, r512), so the r485 record was valid on
  its own base and the test is reproducible here.
- The default arm is unchanged through r545 on the old base and moves on the re-base to `c4b6890f8`
  (r546); r578 already reads the new pair.
- The opt-in arm had already moved once on the old base between r512 and r545 (`248118c66f6b`), consistent
  with the r514–r541 default-on exact dense-prefill changes (Q8_0/IQ4_NL/IQ3_S/IQ5_0 INT8-WMMA defaults) which
  change which GEMM kernels a 320/320 split reaches; the re-base then moved it again to `f9165b1a6bb7`.
- The multi-add fusion alias fix was the only tree difference between `3784507d3` (pre-fix) and `075df07d`
  (r579 fixed: `git diff --stat` = `ggml-cuda-try-fuse.cu` only), and both trees read the same new pair, so
  the alias fix did **not** move this text.
- Therefore the move is the expected re-base re-baseline on the 2-device Flash-Next point, not an arithmetic
  regression of the delivery's FFN-split feature.

**Action.** `scripts/gate-ffn-even-split.sh` now records `EXPECT_DEFAULT=bb750d655dde` and
`EXPECT_TAG=f9165b1a6bb7` with the anchor history in its header (and the matching `scripts/README.md` row).
Re-run on tree `022b5305453e587d8095cf1bb26bfac32976ea43` / derived tip `084a30d24`:
`KEEPOUT=/tmp/gate-ffn-even-r605-final ./scripts/gate-ffn-even-split.sh` → **PASS** (default inert,
`128 -> 64 / 320 per device` mechanism, all four spellings equal the opt-in reference, refusal/discovery,
3-device `a2cdef23588f` scoped, no granularity line, GPU journal clean). `TODO.md` #485 is retired.
