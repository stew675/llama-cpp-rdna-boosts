# RESOLUTION — PR #630 promoted in r625

Accepted and folded into existing blocks `0000` + `0003` by line ownership (`mmvq.cu`,
`mmvq-rdna-params.cuh`); no block added, renumbered or retired.  Released as `v20-6a72ead81-r625`
(tree `2e191d7f32c50f0ad812cac19b8fbf1d11ec0d93`, derived tip `964b6842a`).

**Assessment.**  Sound and accurate.  Two bit-identical gfx1100 (RDNA3_0) launch-shape items at the MTP
verify width: Q8_0 rows per block (2 wide / 1 small_m, fallback floor 256 blocks) and the verify-width
dense row concat for RDNA3_0 Q8_0.  On `fingon` (RX 7900 XTX, ROCm 10.2, Qwen4-35B-A3B UD-Q4_K_XL — the
submission's exact two-part file) the width probe (P=2048 ub=512, UD-Q4_K_XL and Q4_K_M) reads the same
16-row hash table on every arm, server MTP-2 1024-token text/acceptance reproduces the submission's hashes
(`a73ba20d92e3` 381/568, `abe86d7d5261` 397/554), and 12 interleaved server loads read median 202.0 ->
205.45 -> 207.6 t/s sky (+1.7 / +2.8 %) and 195.3 -> 198.55 -> 200.25 t/s hash table (+1.7 / +2.5 %; 0002
adds +1.0 / +0.9 %), with every C and Q load above every S load.  MTP-3 +4.3 / +4.9 %, plain decode flat
(T=1 never reaches the changed path).  The contributor's 186.9 -> 192.8 / 184.9 -> 190.2 t/s (+3.2 / +2.9 %)
on ROCm 10.1 reproduces in direction and magnitude.

**Adaptations.**
1. The RDNA3_0 verify concat is also gated by `GGML_CUDA_MMVQ_ROW_CONCAT_VERIFY_Q8`, so `_Q8=0` really
   restores the pre-change RDNA3_0 launch (the submission used `_VERIFY` only).
2. `GGML_MMVQ_RDNA3_Q8_0_MIN_BLOCKS` moved into block `0000`'s `mmvq.cu` (its only two users are the
   launcher and matcher there); `_RPB_WIDE` / `_RPB_NARROW` stay with `calc_rows_per_block_weight()` in
   block `0003`.  Block closure stays at 7 (no new DEFINE inversion); rung reconciliation 0 unexplained /
   0 moved / 3 new defines.
3. `DIAGNOSTIC.md` §7.4/§64 widened to RDNA4 + RDNA3_0; no new env var, CLI option, block or gate script
   (width probe + server greedy + the existing `row_concat_verify:` / `MMVQ_RDNA3_WEIGHT_RPB` censuses are
   the oracles).  Credit row in `CONTRIBUTORS.md` (`register`); benchmark record
   `benchmarks/2026-12-24-pr630-gfx1100-q8-verify.md`; raw host log in `logs/fingon-r624.log`.
