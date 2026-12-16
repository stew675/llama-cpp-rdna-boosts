# `archive/work/qsa-verify-fused` — promotion record (PR #510, r543)

**Status: PROMOTED into official block `0012` at r543 (`v20-8e821c729-r543`).**  The submission was cut against
r513 (`beta/qsa-verify-fused/`), applied cleanly at r542 and r543, and was folded into block `0012`'s commit on
the r543 tree (no new block; 20 official + 1 temporary default patches unchanged in count).  The submission's
files are kept here as submitted: `README.md`, `BETA-TESTING.md` and
`qsa-verify-fused.patch.AS-SUBMITTED` (sha256 `90f1fb90bb70b6eb104c931342d7338c50b4ae539f31ebdfc0ffebaae0707b5f`,
matching its README).

**What it does.**  The fused `GGML_OP_INDEXER_SCORE` and the derived indexer-key cache now serve the whole
single-stream decode/verify band (`n_tps <= QSA_DECODE_BAND`, 8) instead of `n_tokens == 1` only: the score kernel
pools/norms/ropes a block vector once and scores it against every query token, derived pool rows use a
warp-per-row kernel (`GGML_CUDA_QSA_SCORE_WARP=0` restores the 256-thread kernel) that reproduces the 256-thread
kernel's arithmetic bit-for-bit, `ggml_indexer_score` takes `n_tps` (op param 15) and an optional NULL bias for the
derived-bias band, the derived cache advances on the band, and `seq_rm` keeps derived rows that end before the
edited position (`pool_invalidate_from`) for single-stream unranked groupings while other edits still drop the
pool.  `llama_graph_n_input_tensors` steps over a NULL source instead of stopping.

**Assessment and corrections.**  No correctness defect was found.  Verified claims: arms (a) warp-row vs
256-thread and (b) derived cache on vs off both read mean KLD 0.000000 / max 0.000060 (run floor) / same-top-p
100.000 % on Qwen4-35B-A3B Q4_K_M at ctx 8192 W=4 with `--kv-attendance-pool on`; arm (c) against the per-op chain
also read 0.000000 / 100.000 % here (the submission's README expected a small non-zero 0.000015 — a measurement
difference, not a defect).  Two corrections were applied at the fold: `GGML_CUDA_QSA_SCORE_WARP` was missing from
`DIAGNOSTIC.md` §8, and the PR's branch was stale against `main` (cut on r513, beta README from the r420-era
banner), so the submission was archived here and folded against r542 instead of merged directly.

**Validation here (gfx1201 primary, ROCm 10.2; gfx1100 `fingon` and gfx1151 `halo`).**  KLD arms at ctx 8192 W=4
and baseline-vs-patch at -ub 4/8/256 all 0.000000 / max 0.000060 / same-top-p 100.000 %; width purity W=1..8
maxdiff_vs_W8=0 at flat and 256-cell boundary prefixes on 1-GPU f16/q8_0, on a 3-GPU `-sm tensor` split, and on
gfx1151; multi-sequence unified-cache shapes S=2 W=1/4, S=4 W=2 and shared-prefix S=2 W=4 read bit-identical
derived-vs-mask and baseline logits (gfx1201 and gfx1151); MTP rollback (`n_max` 3 and 7) greedy text identical
across baseline, patched default, chain (`QSA_INDEXER_SCORE=0`), cache-off (`QSA_INDEXER_CACHE=0`) and
`QSA_SCORE_WARP=0`; a 4-slot unified MTP server ran concurrent requests without cross-slot leakage or faults;
gfx1100 Qwen4 IQ4_NL MTP sparse default == chain == cache-off (`060b4f489943`).  Speed on delivery shapes:
2-GPU layer Qwen4 Q4_K_M with attendance pool at ~57K depth 83.2/84.0 -> 90.4/91.4 t/s (+8.6/+8.9 %), identical
text; 3-GPU tensor Qwen4 Q8_0 sparse at ~8K 135.6 -> 146.4 t/s (+7.9 %), identical text (`070df858d7a9`).

**Fold.**  All seven patched files (`ggml/include/ggml.h`, `ggml/src/ggml.c`,
`ggml/src/ggml-cuda/indexer-score.cu`, `src/models/qwen4exp.cpp`, `src/llama-memory-hybrid-idx.{h,cpp}`,
`src/llama-context.cpp`) landed in block `0012` (the rung that owns the QSA graph/context and derived-cache lines);
blocks `0013`-`0300` replayed strictly; tree `eb1af7e317fc56fb5abe85a9435b3ebe999fcaaa`
(`release.json` r543).  Docs: `DIAGNOSTIC.md` §8, `ENVIRONMENT.md` §8, `patches/README.md` 261216.001,
`CONTRIBUTORS.md`, `INVARIANTS.md` r543, `WORKLOG.md` 261216.001.  Gate coverage extended:
`scripts/gate-qsa-multiseq-purity.sh` forces `LLAMA_QSA_DENSE_DECODE_UNTIL=0` for its default run and adds the
`2 4 2048` / `2 1 2048` verify-band shapes.
