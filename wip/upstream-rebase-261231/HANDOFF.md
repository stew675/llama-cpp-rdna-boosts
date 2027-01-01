# HANDOFF — campaign `upstream-rebase-261231`

**Updated 2027-01-01 (campaign complete: 139/139 upstream commits carried, final re-cut at `2836c22f3`,
r724 rung committed/pushed).**

`~/llama.cpp` clean: `master` `2836c22f3` (pristine mirror); `rebase-261231/up` `2836c22f3`;
`rebase-261231/carry` `88a870312` tree `08ba6133f4450d810ec0e6a0f680e43e4d66a09e`;
`rebase-261231/set` `53044d0bc` **same tree** (21 blocks on pristine `2836c22f3`);
`rdna-boosts` untouched `42ffd8504`.
Delivery repo branch `rebase-270101`: **r724 rung** committed/pushed:
`release.json` `v20-2836c22f3-r724`, base `2836c22f3`, base_tree `a553bb5e775933583361db8f88d8ce9431acfbb2`,
derived tip `53044d0bc`, tree `08ba6133f4450d810ec0e6a0f680e43e4d66a09e`, 20 official + `0300` = 21 default,
0 optional.

**Carried: 139 of 139 upstream commits** (HOP-1..HOP-8, last commit `2836c22f3`).

## Final hop (`2836c22f3`) — DONE
- `2836c22f3` opencl Adreno A6x q4_0 noshuffle GEMM parent-buffer fix (2 opencl files, no delivery overlap):
  carried clean via `tools/hop.sh 9965d267d..2836c22f3` (carry tip `88a870312`, tree `08ba6133...`).
- `tools/preserve.py --before 9965d267d 940f92319 --after 2836c22f3 88a870312` PASS (0 LOST; FA 7742,
  files 1240, CLI options 26, defines 278, env vars 761; 24 pre-existing unreachable tile instances).

## Final re-cut at `2836c22f3` — DONE
- 21-block set applied strictly onto pristine `2836c22f3` (`RDNA_BRANCH=rebase-261231/set
  RDNA_ALLOW_NEW_TREE=1 bash scripts/apply-all.sh`); set tip `53044d0bc`, tree `08ba6133...` == carry tree.
- `scripts/make-patches.sh ~/llama.cpp 2836c22f3 53044d0bc`: only the `From <sha>` line of the 21 patches
  moved (base change); `rdna-boosts-all.patch` byte-identical (sha256 `2ab147e56755e96a...`).
- `scripts/make-release.sh --base 2836c22f3 --base-tree a553bb5e775933583361db8f88d8ce9431acfbb2
  --release v20-2836c22f3-r724 --fork ~/llama.cpp` -> derived tip `53044d0bc`, tree `08ba6133...`.
- `validate-set.sh` PASS (strict 21/21, base tree OK, rung 0 unexplained / 0 loss / 0 gone / 0 shrunk /
  0 moved / 29 new, closure 22 within ratchet 32, block syntax 73 within 76, hub churn code-only, credit
  0 debt, numeric policy OK); `check-rung-file-sets.py` OK; `check-credit.sh` OK (67 handles / 285 rows).

## Validation on tree `08ba6133...` — ALL GREEN
- Local build rc 0 (`all` profile; opencl delta not compiled by the ROCm build — no OpenCL headers on this
  fleet; the change is upstream-verbatim in two opencl files no delivery block touches).
- Coherence Qwen3.5-4B Q8_0 3-GPU `-sm tensor -c 4096 -n 24`: `111 chars sha=7e6229b260f6`.
- Canonical `gate-prefill-logits.sh`: **0.000000 / 100.000 %** (GPU journal clean).
- `test-backend-ops -o FLASH_ATTN_EXT`: **8271/8271** x3 ROCm backends.
- `check-shlib-symbols.sh` 16/16; `check-gen-docs.sh` OK (`88a870312`); GPU journals + logs clean.
- Cross-arch final tree (synced via bundle to branch `rebase-261231-carry-r724`, tree `08ba6133...`, both
  build rc 0): `fingon` (gfx1100) 9B Q8_0 `116 chars sha=0fcee4c7c9cb`; `halo` (gfx1151) 4B Q8_0
  `111 chars sha=7e6229b260f6`; gfx1100 `gate-gqa6-fold.sh` PASS (census default=1 / kill-switch=0, text
  `ca199dcf8218` vs off `e1ab3bbfe2f8`, decode-width off/fold KLD `0.000001 / 100.000 %`, journal clean).
- Evidence recorded on tree `08ba6133...`: `build-all`, `validate-set`, `coherence`, `gate-prefill-logits`,
  `flash-attn-op-matrix`, `check-shlib-symbols`, `check-gen-docs`, `cross-arch-coherence`, `check-credit`,
  `gate-gqa6-fold` (fingon).

## Owed / next — RELEASE PROMOTION ONLY (needs explicit maintainer approval)
Nothing is owed in the carry; the campaign is complete.  At the tip only with explicit maintainer approval:
1. merge `rebase-270101` to `main`;
2. `scripts/fork-refresh.sh` (personal fork `rdna-boosts` ONLY, never upstream `ggml-org/llama.cpp`);
3. tag `v20-2836c22f3-r724` (r723 was the previous rung; last tag in the list is r722);
4. GitHub Release;
5. verify containers with `scripts/build-containers.sh --verify-only` after the radiance worker reports the
   tag pushed.

Open items: **TODO #513** (three Q2-deferred upstream capability A/Bs: (a) HIP WMMA mmq-few rewrite, (b) MMVQ
config refactor, (c) test-fusion label parity).  **TODO #514** closed on maintainer confirmation
(WORKLOG 270101.005).
