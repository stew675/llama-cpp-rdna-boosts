# PR #706 -- QK rotate reorder for a VIEW Q and 2..8-token verify graphs, and the transposed CONCAT grid-z bound (r719, 2026-12-31)

**PR.**  `@briansp2020` / Brian, branch `wip/qk-rotate-verify-r713`, two patches cut against r713 (also applying
to r714): `0001` `ggml/src/ggml-cuda/ggml-cuda.cu` (`GGML_CUDA_QK_ROTATE_VERIFY`, VIEW-Q acceptance and 2..8-token
Hadamard deferral), `0002` `ggml/src/ggml-cuda/concat.cu` (`src1->ne[2] <= 65535` on the tiled transposed path).
Accepted and folded into blocks `0007` + `0019` (last-touch) with the delivery's comment/census/docs/numeric-row
polish; no new block, option or `#define`.

**Contributor evidence (recorded as theirs; not independently re-timed).**
- Qwen4-35B-A3B Q4_K_M + MTP n-max 3, 2x R9700 (gfx1201), Linux, ROCm 10.2, legacy pool, `-sm tensor`, q8_0 KV,
  greedy, two runs each in stock/patch/patch/stock order: 4K prompt 1,024 tokens 248.7/248.2 -> 250.0/250.3 t/s;
  100K prompt 512 tokens 156.5/155.9 -> 157.2/156.9 t/s (~0.5-0.7 %), same text.  NemoChonk Nano: same speed, same
  text.  The speed runs used the first commit only (the second adds one bounds check).
- `test-backend-ops -o CONCAT` on one R9700: stock r713 aborts after 215 cases with `ROCm error: invalid
  configuration argument` (avoided with `GGML_CUDA_CONCAT_VERIFY=0`); patched passes **254/254**.
- Full `test-backend-ops` on one R9700: 30,001/30,004 with the patch; stock (CONCAT switch off) gives the same 3
  pre-existing failures (`MUL_MAT_PREC_SRC1_BF16` x2, `POOL_2D` masked view).  No GPU faults in the server runs.
- Not run: RDNA3, NVIDIA, VMM pool.

**Delivery validation (tree `79fac28074a50735c6ddce158910d418eb685602`, derived tip `d962316b2`; gfx1201/gfx1100/gfx1151,
ROCm 10.2).**
- Mechanism / launch reduction (gfx1201, Qwen4-35B-A3B Q4_K_M, q8_0 KV, `-b 8 -ub 8`): rocprofv3 kernel trace
  reads default **210** `rms_norm_mul_rope_f32_qk_pair<false,float,float,256,1,false>` + **210** `fwht_cuda` vs
  `GGML_CUDA_QK_ROTATE_VERIFY=0` **0** pair + **420** `fwht_cuda` + **210+210** `rms_norm_mul_rope_f32<...,kv=0/1>`
  (17,980 vs 18,820 dispatches).  `GGML_CUDA_QK_PAIR_CENSUS=1 -lv 4` new `QK_ROTATE_VERIFY ARM` lines: Qwen4 +
  MTP-3 `-sm tensor` 2 GPUs **33** default vs **0** off; `-b 8 -ub 8` 1 GPU **30** vs **0**.
- Exactness: `gate-prefill-logits.sh --ab "GGML_CUDA_QK_ROTATE_VERIFY=0"` on Qwen4 Q4_K_M `--kv q8_0 --ctx 512
  --chunks 4 --ub 8 --pin "MOE_EXPERT_HEATMAP=load,ROCBLAS_USE_HIPBLASLT=0" --max-kld 0.000001 --min-top-p 99.99`
  reads **-0.000000 / 100.000 %** (base PPL 5.5421).  Greedy text: Qwen4 + MTP-3 2-GPU `-sm tensor` q8_0 KV
  default == off 2/2 (`266 chars sha=9d1f19ec133e`); Qwen4 `-ub 8` default == off (`147 chars sha=aa58b540d88e`).
  Canonical `gate-prefill-logits.sh` **0.000000 / 100.000 %**.  `gate-gemma4-decode-fusions.sh` **PASS** (all
  eight text arms one hash on both splits, dense neutral, census non-vacuous, prefill-logit exact fallback
  -0.000000 / 99.980 % layer and -0.000000 / 100.000 % tensor).  `gate-spec-purity.sh` **PASS** (q8_0 prose
  `94d1f9071ec4`, bf16 reasoning `9fde951db8b9`, all four axes both caches, width probe flat/boundary maxdiff 0).
- `test-backend-ops -o CONCAT` **254/254** on gfx1201 (`soar`), gfx1100 (`fingon`) and gfx1151 (`halo`).
- Release ladder: `validate-set.sh` PASS; whole-set `all` builds rc 0 all three; `check-shlib-symbols.sh` 16/16
  all three; `check-gen-docs.sh` OK; `check-offline-tests.sh` PASS (4 environment-exempt); MTP four-axis Protocol A
  (Qwen3.6-35B-A3B UD-Q4_K_M, 1 GPU, `-n 3000`, bf16 KV, `-b/-ub 1024`, pins, draft-mtp n3 vs none) `none ==
  draft-mtp` all axes (R `8910 2410a21f3f75`, P `5910 4ee8cc6513e5`, C `12666 cc067c8ccfd9`, K
  `2167 5ebd156073f6`, acceptance 0.75801/0.71993/0.87874/0.99462); `llama-batched-bench -npp 16 -ntg 32
  -npl 1,4,8` rc 0 (TG 33.01/143.46/231.10 t/s); coherence 4B `7e6229b260f6` (layer + 3-GPU tensor), fingon 9B
  `0fcee4c7c9cb`, halo 4B `7e6229b260f6`; `gate-optional-build.sh` SKIP; GPU journals clean.
- Not run: NVIDIA/CUDA (no NVIDIA host); the contributor's timing table was not re-timed.
