# PR #704 -- QSA multi-stream prefill query stripping and non-contiguous `INDEXER_TOPK` view strides (r716, 2026-12-31)

**Submission.** Contributor PR #704 (`@zhq445078388` / `yikuaier <445078388@qq.com>`, branch
`wip/qsa-multistream-strip-r711`), one patch against r711
(`0001-qsa-multistream-strip-r711.patch`, sha256 `a63aed4a9796cecbda6e1499982b1f6c4474f26d5afb460f36222347e88d03a1`,
45 162 B, 5 files, +645/-37), applying cleanly to r712 and r715.  Enables `qwen4exp_query_strip` for
`n_stream > 1` (e.g. `-np 2` / `-np 3` without `--kv-unified`), keeps causal block trimming
single-stream only (`qwen4exp_score_key_limits` guards `n_stream == 1`), passes the per-strip `n_query`
to `lightning_indexer_op_supported`, and derives `q_pos`/`q_col`/`blk_idx`/`blk_tail`/`add_s1`/`add_ss`
strides from real byte strides (`nb[1..3]`) in both `ggml/src/ggml-cuda/indexer-topk.cu` and
`ggml/src/ggml-cpu/ops.cpp`.  Kill switch `LLAMA_QSA_SCORE_STRIP_MULTISTREAM=0` (default ON; also
honours `LLAMA_QSA_SCORE_STRIP=0`).  Adds `tests/test-qsa-multistream-strip.cpp` (policy + strided
model + `--falsify`) and its `tests/CMakeLists.txt` entry.

**Assessment.** Accepted.  The stride fix is the substantive part: on a multi-stream strip every
per-strip input really is a non-contiguous view (leading-token slices whose stream stride is the
root's full token count, not `n_query`; a row-sliced `blk_idx`; F16 4D mask / F32 3D bias token views),
and the old kernels assumed `s * n_tps`.  Causal block trimming is correctly restricted to
`n_stream == 1` (the `qsa_position_prefix` precondition already required it), so a multi-stream strip
scores full block width and is mathematically identical to the unstripped scorer.  The unit test as
submitted mirrored the policy and stride arithmetic rather than exercising production code; the
delivery replaced that gap with: (a) a real ggml-cpu `INDEXER_TOPK` oracle inside the same test that
runs the op on the production strided views and compares to contiguous copies of the same logical
inputs (pre-patch `ops.cpp` fails it at `additive_mode=0`), and (b) three strided-view cases in
`tests/test-backend-ops/fusion.cpp` (`INDEXER_TOPK` 14 -> 17 cases) so the GPU backend is compared
against the fixed CPU reference.  Also added a presence-only `LLAMA_QSA_SCORE_STRIP_DEBUG` census
(`QSA query strip: n_tps=... n_stream=... strip=... strips=...`), documented the switch/diagnostic
(`DIAGNOSTIC.md`/`ENVIRONMENT.md` §8), recorded numeric row `r716-qsa-multistream-strip` (`exact`),
and added gate **96** `scripts/gate-qsa-multistream-strip.sh`.

**Contributor's arms (as submitted; Windows 11, 2x R9700 gfx1201, `Qwen3.8-Flash-Next GSQ-RCO IQ3_S`,
`131K -np 2 -b/-ub 6144`, no `--kv-unified`).**

| arm | CompBuf | Arena | slots | low_free_warn |
|---|---:|---:|---:|---:|
| base r711 / OFF (`LLAMA_QSA_SCORE_STRIP_MULTISTREAM=0`) | 5433.56 MiB (2524.65 + 2908.91) | 39454.4 MiB | 60363 | 0.00 MiB |
| ON (default) | 5152.06 MiB (2383.94 + 2768.12, **-281.50 MiB**) | 39594.3 MiB (+139.9) | 60621 (+258) | 0 |

Their deterministic single-batch dual-stream parity (`n_stream=2`, `2500+2500` tokens, 3 strips
`1024+1024+452`, 96-token greedy): `base == pr2_off == pr2_on`; seq0 `text_sha256=3ea32686421e8b79...`,
`tokens_sha256=b840e3235f7e7031...`; seq1 `text_sha256=2b631ceebf2ab368...`,
`tokens_sha256=f12ca8517b2f920a...`; `INDEXER_TOPK` 14/14, `LIGHTNING_INDEXER` 374/374; 3-arch
(gfx1100/gfx1151/gfx1201) clang++ compile audit RC=0 with +0 new warnings; release (`-DNDEBUG`) unit
test PASS / `--falsify` RC=1 on Clang++/MSVC/Ninja.  Frozen prior SHA-256 unchanged.  The
`-281.50 MiB` compute-buffer delta was not independently re-timed on Linux here; the logits identity
and the reaching path were.

**Independent validation here (tree `cfc84c5a7745bab6d6196026a057281802d5703b`, gfx1201 `soar`, ROCm 10.2).**
- `test-qsa-multistream-strip` PASS; `--falsify` RC=1; the new CPU production oracle fails on the
  pre-patch `ops.cpp` (`FAIL: strided-view CPU INDEXER_TOPK differs from contiguous logical input
  (additive_mode=0)`).
- `test-backend-ops -b ROCm0 -o INDEXER_TOPK` **17/17** (14 + 3 strided cases); `LIGHTNING_INDEXER`
  **374/374**.
- `gate-prefill-logits.sh --ab "LLAMA_QSA_SCORE_STRIP_MULTISTREAM=0"` on Qwen4-35B-A3B UD-IQ4_XS,
  non-unified two-stream (`--ctx 4096 --chunks 2 --ub 4096 --extra "-b 8192 --no-kv-unified -ncmoe 40"`,
  pins `ROCBLAS_USE_HIPBLASLT=0,MOE_EXPERT_HEATMAP=load,LLAMA_QSA_SCORE_STRIP_DEBUG=1`):
  **-0.000000 / 100.000 %** (base PPL 7.2284; candidate census `n_tps=2048 n_stream=2 strip=1024
  strips=2`, base `strip=2048 strips=1`).
- Tail-strip point (`--ub 2050`, `n_tps=1025`, strips `1024+1`, pin also `LLAMA_QSA_DENSE_SHORTCUT=0`):
  **0.000000 / 100.000 %** (base PPL 7.2433 at ub=2060 / 7.2408 at ub=2050; candidate census
  `n_tps=1025 n_stream=2 strip=1024 strips=2`, base `strip=1025 strips=1`).
- Canonical `gate-prefill-logits.sh` **0.000000 / 100.000 %**; `gate-qsa-multiseq-purity.sh` **21/21**;
  coherence 4B Q8_0 `111 chars sha=7e6229b260f6` (1-GPU layer/tensor and 3-GPU layer/tensor); MTP
  four-axis Protocol A `none == draft-mtp` all axes (R `9274 87870767ff66`, P `6226 83c8ddd5aac7`,
  C `12654 8a6a5dbf15cb`, K `2173 b99f18798b64`; rates 113.9->209.8 / 112.1->199.7 / 114.6->232.1 /
  115.3->253.2 t/s); `llama-batched-bench -npp 16 -ntg 32 -npl 1,4,8` rc 0 (TG 31.90 / 138.41 /
  226.37 t/s); `check-gen-docs.sh` OK; `check-shlib-symbols.sh` 16/16.
- Gate 96 `scripts/gate-qsa-multistream-strip.sh` PASS (unit + falsify, op matrix, main and tail KLD
  exactness with strip census non-vacuity, GPU journal clean).

**Submission archive:** `archive/work/pr-704-qsa-multistream-strip-r716/`.
