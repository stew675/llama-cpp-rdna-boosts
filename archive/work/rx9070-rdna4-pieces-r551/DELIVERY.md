# Delivery fold notes — PR #554 (`wip/rx9070-rdna4-pieces-r551/`)

This submission was accepted for r553 and folded into the layer blocks.  The contributor's README and the four
`git format-patch` files above are the submission verbatim (cut against r551); the delivery re-cut is against r552
and is in `patches/` only.

## What landed, and where

| PR patch | delivery block(s) | what |
|---|---|---|
| `0001` + `0002` | `0003` | RDNA4 int8 WMMA accumulation (start each K block at the bits of `1.5 * 2^23`, subtract `12582912.0f` instead of `v_cvt_f32_i32`; exact for `|sum| <= 2^19`) and dense RDNA4 narrow-J (fewer than `nsm/4` tiles -> narrowest valid J; outputs keep K-block sum order). Bit-identical. |
| `0003` | `0004` + `0014` glue | `fattn-prefill-rdna4.cu/.cuh` — GQA-6 head-256 prefill attention over q8_0 K and q8_0/q4_0 V, `n_q >= 32` — **default ON on RDNA4**, `GGML_CUDA_PP_ATTN=0` is the kill switch (the previous tile/MMA dispatch); 21 `test-backend-ops` `FLASH_ATTN_EXT` cases. The `fattn.cu` include/call hunk is in block `0014`, the rung that owns the function's current lines. |
| `0004` | `0005` + `0012` glue | `gated_delta_net_chunked_hilo.cu` — **opt-in** (`GGML_CUDA_GDN_HILO=1`, default off) exact hi/lo bf16 chunked GDN prefill for RDNA4, S_v = 128, f32 q/k/v; replay ops stay on the other kernels. Header declaration and dispatch hunk are in block `0012`. |

No block was added or renumbered (21 default patches: 20 official + 0300).  `GGML_CUDA_PP_ATTN` is in
`DIAGNOSTIC.md` §8, `GGML_CUDA_PP_ATTN_MIN_Q` / `GGML_CUDA_PREFILL_CHUNK` in `ENVIRONMENT.md` §8, and
`GGML_CUDA_GDN_HILO` in `DIAGNOSTIC.md` §9.  Credit: `CONTRIBUTORS.md` row for `@katalystnord` (register).
The only change to the submission's code besides the fold placement is the default flip of `GGML_CUDA_PP_ATTN`
(`false` -> `true`, with its comments updated).

## Verification (gfx1201 R9700, ROCm 10.2 unless noted)

Tree `00234bdecdd079f5d923ed46226d9c5572dab8a9` (derived tip `cee87d33a`).

* `test-backend-ops`: `MUL_MAT` 3068/3068; `FLASH_ATTN_EXT` 7843/7843; `GATED_DELTA_NET` 118/118 on default and
  with `GGML_CUDA_GDN_HILO=1`; mixed-KV-quant variant build `FLASH_ATTN_EXT` 7872/7872.
* Coherence: Qwen3.8-27B IQ3_S `37d23b4253ec` and Qwen3.5-4B Q8_0 `7386359e5dac` == r552 (f16 KV); mixed
  q8_0/q4_0 KV build runs on both the default and kill-switch arms.
* `gate-prefill-logits.sh --family-switch --ab "GGML_CUDA_PP_ATTN=0" --kv q8_0 --ctx 2048 --chunks 10`: **PASS**,
  mean KLD 0.002208 / same-top-p 98.798 % (same-kernel ubatch control 0.002313 / 98.729 %; absolute limits
  0.005 / 98.0 % both pass); canonical prefill-logit 0.000017 / 99.922 %.
* `gate-spec-purity.sh`: **PASS** (plain == draft-mtp on q8_0 and bf16, 3-device `-sm tensor`, width probe
  maxdiff 0).
* `gate-gqa6-fold.sh`: arms A/B PASS on RDNA4 (arm C base absent; the fold is untouched).
* `validate-set.sh`: **OK** (strict 21/21 fresh tarball, tree match, closure 0, syntax 66 == ratchet, credit clean,
  rung 0 unexplained / 2 new); whole-set `all` build rc 0; GPU journal clean over the gate windows.
* Cross-arch: gfx1100 (`fingon`) and gfx1151 (`halo`) `all` builds rc 0; Qwen3.5-9B/4B default ==
  `GGML_CUDA_PP_ATTN=0` == `GGML_CUDA_GDN_HILO=1` (`0fcee4c7c9cb` / `7e6229b260f6`).
* Op-level accuracy of the opt-in hi/lo GDN kernel: NMSE ~1.5e-12 (~1e-6 RMS) against the f32 sequential kernel
  vs ~4.9e-7 (~1e-3 RMS) for the default single-pass bf16 kernel; ~0.9 % prefill cost (the PR's claim).
* It does **not** solve any Tier A/A8 item in `archive/work/correctness-audit-2026-12-15/`; it tightens B1
  (`GGML_CUDA_GDN_CHUNKED_BF16`, already inside the limits), so it ships opt-in rather than default-on.
* The PR's KV page-pool comparison was not ported: answered on the PR as not-in-this-release / needs a validated
  optional-or-block proposal with design notes first.

Record: `WORKLOG.md` 261218.001; `patches/README.md` 261218.001; `INVARIANTS.md` r553.
