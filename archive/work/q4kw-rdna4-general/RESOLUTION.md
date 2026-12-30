# RESOLUTION — `q4kw-rdna4-general` promoted at r695

**Archived 2026-12-29 (release `v20-96585a55b-r695`).**  The campaign directory moved whole from
`wip/q4kw-rdna4-general/` to `archive/work/q4kw-rdna4-general/` with no stub; its records, snapshots and
`scripts/quick.sh` are preserved as written.

## What was promoted

The Path B layout-preserving RDNA4 dense prefill for **Q4_K / Q5_K / Q6_K** is in the delivery, **default ON**
(`GGML_CUDA_Q4KW=0` kill switch; `GGML_CUDA_Q4KW_GLU=0` / `GGML_CUDA_Q4KW_MULTI=0` A/B kills;
`GGML_CUDA_Q4KW_CENSUS=1` mechanism census):

* `T <= 32` is the untouched stock decode/verify path (bit-identical; decode ub4 KLD 0.000000 / 100.000 %);
* `T > 32` eligible dense `MUL_MAT`s read the original `block_q4_K`/`block_q5_K`/`block_q6_K` layout directly
  through FP16-WMMA prefill kernels, with fused same-type multi-projection and gate+up+SwiGLU prefill; no
  weight repack and no persistent cache (transient `f16_tile` pool scratch only);
* the narrow-width performance guard in `ggml_cuda_q4kw_should_use` keeps rejected widths on the exact stock
  path (>= 85 % useful columns in the 128-token cooperative tile and >= 64 blocks for real shapes; Q6_K only
  `T >= 256` and `T % 128 == 0`; the fused SwiGLU launch only for `T > 64`; tiny op-matrix fixtures < 4096
  weight blocks bypass the guard so the weighted census probe still exercises the kernels);
* Q8_0/IQ4_XS were dropped after measurement (stock RDNA4 paths faster); the remaining types were screened and
  closed in session 7 (IQ4_NL/IQ3_S/Q4_0/Q5_0 refuted by stock throughput, Q3_K dropped for partial coverage).

**Placement.**  Preserving last-touch fold with `scripts/fold-into-blocks.py` onto the r694 chain (`base`
`96585a55b`, old tip `c1bc3f069`, new tree `2baf972f658761236768066fd3b0f4f12f4fea1e`, derived tip
`6a9d56576`): block `0006` `tests/test-backend-ops/gemm.cpp` fixture; block `0007` `ggml/src/ggml-cuda/mmq-few.cuh`
+ new `ggml/src/ggml-cuda/q4kw-rdna4.cuh` (explicit owner); block `0012` `mm.cu`/`mmq.cu`/`norm.cu`; block `0016`
`ggml-cuda-try-fuse.cu`/`mmq-few.cu`.  No block added, renumbered or retired; block closure 17 within ratchet
32, block syntax 73 within 76, rung reconciliation 0 unexplained / 0 moved / 4 new envs.

**Credit / licence.**  Derived from ruuts' MIT `ruuts/muse-glimmer-1.5-r9700` (`q4kw-rdna4.cuh`), pinned
`2ed2860f10df725c62417565d2d5531d8effba7b`: `CONTRIBUTORS.md` `@ruuts` row updated, `NOTICE` and
`third_party/ruuts/README.md` scope extended (LICENSE unchanged, same upstream commit).

**Validation on tree `2baf972f658761236768066fd3b0f4f12f4fea1e` (local gfx1201 / ROCm 10.2):**
whole-set `all` build rc 0; `validate-set.sh` PASS; `check-shlib-symbols.sh` 16/16; `check-gen-docs.sh` OK;
`check-offline-tests.sh` PASS (4 env-exempt); `gate-optional-build.sh` SKIP (0 optional); canonical prefill-logit
gate 0.000017 / 99.922 % (Qwen3.8-27B Q8_0); Q4KW family-switch prefill KLD PASS on Qwen3.8 UD-Q4_K_M
0.000288 / 99.218 % (control 0.000433 / 99.088 %, base PPL 6.2275, control PPL 6.2326) and Q6_K
0.000127 / 99.479 % (control 0.000473 / 99.511 %); decode ub4 KLD 0.000000 / 100.000 % (control 0.000409 /
98.627 %); width probe PASS worst maxdiff 0 on UD-Q4_K_M / Q6_K / Swift Q4_K_S; weighted `MUL_MAT` fixture
3/3 on both eval shapes with default-ON census for Q4_K/Q5_K/Q6_K; `MUL_MAT` op matrix 528/528; coherence
4B Q8_0 111 chars `7e6229b260f6`; greedy full-prompt temp-0 hashes recorded (UD-Q4_K_M stock 601
`e1b97a9dc517` vs default 604 `ad02f05dd32c` near-tie flip, spec==plain per arm; Q6_K 536 `efad2aa9a83e` vs
537 `e058db857221`; Swift identical 536 `af6e47095399`); llama-bench UD-Q4_K_M pp512/2048/8192
+8.1/+8.7/+8.0 %, Q6_K +5.9/+5.6/+5.5 %, Swift Q4_K_S +16.5/+16.3/+16.2 %, tg128 parity; MTP four-axis
Protocol A `none == draft-mtp` all axes (acceptance 0.78/0.78/0.88/0.98); `llama-batched-bench -npl 1,4,8` rc 0;
`gate-glimmer-norms.sh`, `gate-lora-fusion.sh`, `gate-norm-rows-alias.sh` PASS; GPU journal clean.

**Residuals.**  Multi-device (`-sm tensor`/`-sm layer` 2+ devices) prefill KLD/text/server arms cannot be run on
this 1-GPU box and remain delegated to the gfx11/multi-device follower; gfx1100/gfx1151 execution and the gfx11
rebase onto this narrow-guarded header remain with that follower.  The deferred Path B prefill gap stays `TODO`
#511 (not a promotion blocker).  Routed MoE `MUL_MAT_ID` is out of Q4KW dense scope.

**Records.**  `WORKLOG.md` 261229.034; `patches/README.md` 261229.034; `DIAGNOSTIC.md` / `ENVIRONMENT.md` §81;
`GREEDY-PURITY.md` §147; `INVARIANTS.md` r695; `scripts/numeric-defaults.tsv` row `r695-q4kw`;
`release.json` `v20-96585a55b-r695`.
