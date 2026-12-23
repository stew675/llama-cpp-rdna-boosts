# WORKLOG — the dated delivery record

**Today's entries are here, newest first.  Every earlier day is in [`archive/worklog/`](archive/worklog/), one
file per day (`WORKLOG-YYYYMMDD.md`, newest first inside the file), and the table at the end of this file indexes
them.**  That keeps the current day in front of you without a second place to look for it, and the record still
has exactly one entry point.

**Recording work.**  Add the entry at the top of this file with the id `YYMMDD.VVV`: `YYMMDD` is the real local
calendar date, and `VVV` is a per-date sequence that increases in file order, so the topmost entry of a day
carries the highest number.  Never invent or extrapolate a future date, and never reuse an id.

**At the first entry of a new day**, move the previous day's entries into
`archive/worklog/WORKLOG-<that day>.md` (file header in the same form as its neighbours) and add its row to the
index below.  That is the whole roll-over: one move, one row.

A reference written `WORKLOG.md` 261124.012 means entry `261124.012` — it is in this file if it is today's,
otherwise look its day up in the index.






## 261222.045 (r604) -- release actions: tag/push, GitHub Release assets, fork refresh; container watcher not waited on

**Release.**  `release.json` records `v20-6a72ead81-r604` (base `6a72ead81`, 20 official + 1 temporary = 21 default blocks, tree `81d773e329b5db177e24f4b66b87197ae3dfedb8`, derived tip `0cf1bb8f3`).  Release commit `bb0ec924` on `main` tagged annotated `v20-6a72ead81-r604` (tag object `389e7f03f702a61270f2af500c0d5a87a455641c`) and pushed to `origin main` + tag.  `Release patch set` workflow succeeded and published GitHub Release `v20-6a72ead81-r604`: `patches.tar.gz` (`f914f10e40897d5422eac7a3e4f6da36700432a6b29029f3ba9e731de988e982`), `rdna-boosts-all.patch` (`117b9badcd89bbada992f7e245b17838e164ff209acf8b4b4a5060402f64f658`), `release.json` (`1e3be9dddcd010d9a119db34178e5d36dfce23fb72fb8bda9acd954101a883c2`) and `SHA256SUMS` (`814b59d74acf5fe5e92070b3d227be4bcdaf4b56623140be8dcbd7943508c2da`); the tag-triggered `Validate delivery set` run was still in progress at this record's commit time.

**Fork refresh.**  `scripts/fork-refresh.sh --build --gates --push --yes`: strict 21/21 apply at base `6a72ead81`, tree `81d773e329b5db177e24f4b66b87197ae3dfedb8` match, applied tip `0cf1bb8f3` == `release.json.tip`, whole-set build rc 0, `check-shlib-symbols.sh` 16/16, coherence gate ran, canonical prefill-logit gate PASS **0.000000 / 100.000 %** (build `0cf1bb8f3`); force-with-lease push to `git@github.com:stew675/llama.cpp.git` at `0cf1bb8f349a5b38090c393ff1157c43c85460ce` (`gh api` reads the same); `~/llama.cpp` clean on `rdna-boosts` @ `0cf1bb8f3`.  Container images are built by the `radiance` tag watcher and were not waited on here; `scripts/build-containers.sh --verify-only` on radiance is owed when that build completes.

**Final state.**  `TODO` #474 is retired (row and detail section removed); all A1-A8 Tier A items and the §6 policy/record items are resolved/recorded, `v20-6a72ead81-r604` is tagged and the fork branch refreshed; delivery tree clean after this record commit on `main` (tag remains on `bb0ec924`).

## 261222.044 (r604) -- TODO #474 completed: exact gfx11 `hc_gate_mix` (BF16 opt-in everywhere), dead routed-MMB kernels removed, default-on numeric policy + register + check, audit record reconciliations; release `v20-6a72ead81-r604`

**Why this revision.**  The correctness-audit follow-up `TODO` #474 had one code item left (the r536 `BF16 never default-on` arch scoping) and three record/policy items (§6 recommendations: default-on numeric policy, gate/evidence instrumentation, remaining contradictions) plus the r541/r542 cross-arch validation gap.  All Tier A items A1-A8 were already resolved; this revision finishes the campaign and retires the item.

**Code (blocks `0012`, with block `0006`'s dead routed code retired in the same later layer).**  `ggml/src/ggml-cuda/mmb.cu`: `hc_gate_mix_i8_kernel` now uses the common `mmb_i8_*` fragment shim (`RDNA4 || RDNA3`), so `LLAMA_HC_GATEMIX=1` on RDNA3_0/RDNA3_5 is the **exact** per-32 `Q8_1 x {IQ4_NL, Q8_0}` INT8-WMMA path at `mmb_min_t()` (512); RDNA4 keeps its exact path, and the BF16 weight class stays explicit opt-in `LLAMA_HC_GATEMIX=2` on every arch (resolve the r536 `BF16 never default-on` scoping with no BF16-WMMA default).  The old divergent BF16 routed-MMB family (`mmb_routed_kernel`, `mmb_routed_glu_kernel`, their dispatchers and the routed `mmb_bf16_activation` materialization) is removed; `ggml_cuda_mmb_supported_mmid` / `ggml_cuda_mmb_routed_weight_ok` admit only the exact gfx11 `IQ4_NL`/`IQ4_XS` routed path, so RDNA4 has no routed MMB path (`MMB_ROUTED=1` inert).  No block added, renumbered or retired; no new env var.

**Policy/records.**  `AGENTS.md` gains *Default-on numeric policy (MANDATORY)* (classes exact / family-switch / exception / opt-in; over 0.005 / 98.0 % never default-on without a named maintainer exception; BF16/WMMA rounding not arch-scoped).  `scripts/numeric-defaults.tsv` is the per-mechanism register (exact command, gate mode, base/control PPL, KLD/top-p, hard-vs-reported, decision) and `scripts/check-numeric-policy.py` is `validate-set.sh` check 14 (self-test covers the classifier); `scripts/README.md` and `GREEDY-PURITY.md` §126 document it.  `q8ce` floor wording corrected in `DIAGNOSTIC.md` §6 and `INVARIANTS.md` r504 (r504 pair 98.196 -> 98.549 % is above 98.0 %; r503 vs-`ce` 0.000923 / 97.294 %, wired 0.000840 / 97.647 %, is the pair below it; wire stays opt-in as lossy either way); `GGML_CUDA_MOE_KQ_F16` reach stated beside its default (`DIAGNOSTIC.md` §53, `ENVIRONMENT.md` §53); `GGML_CUDA_MMB_TINY_BF16_XH` stated as inert on the r568 exact default / legacy-arm selector only, distinct from `GGML_CUDA_MMB_HC16`; issue-#538 `--kv-unified` prefix residual recorded as an accepted limitation (`GREEDY-PURITY.md` §38, `DIAGNOSTIC.md` park row); r541/r542 cross-arch gap closed (below).  Register re-records at r604: `GGML_CUDA_PP_ATTN` family-switch 0.001643 / 98.915 % (control 0.004031 / 98.856 %, base/control PPL 5.4443/5.4395); `GGML_CUDA_RDNA4_CUBLAS_KQUANT` 0.000482 / 99.120 % (control 0.000392 / 99.316 %, base/control PPL 6.2215/6.2195).

**Change and patches.**  Tree `81d773e329b5db177e24f4b66b87197ae3dfedb8`, derived tip `0cf1bb8f3`, release `v20-6a72ead81-r604`.  `scripts/validate-set.sh` PASS (strict 21/21, tree match, rung 0 unexplained / 0 new, closure 4 within ratchet, block syntax 63, hub churn 0, check 14 numeric policy OK, credit 0 debt).

**Validation (Linux gfx1201/ROCm 10.2 unless noted, tree `81d773e329b5db177e24f4b66b87197ae3dfedb8`).**  Whole-set `all` build rc 0; `check-shlib-symbols.sh` 16/16; `check-gen-docs.sh` OK; `check-offline-tests.sh` PASS (4 environment-exempt); canonical `gate-prefill-logits.sh` **0.000000 / 100.000 %**; `test-backend-ops -o DSV4_HC_PRE` **26/26** on gfx1201, gfx1100 (`fingon`) and gfx1151 (`halo`); `test-backend-ops -o MUL_MAT_ID` **1793/1793**; gatemix KLD vs `LLAMA_HC_GATEMIX=0` on Qwen4 `Q4_K_M` (Q8_0 hc weights) local gfx1201 **0.000000 / 100.000 %**, gfx1151 **-0.000001 / 100.000 %** (base PPL 5.5710 / 5.3767); default == off greedy text gfx1100 `92 chars sha=662d9f69626d`, gfx1151 `86 chars sha=cee1145b1645`, `hc_gate_mix:` census `i8_exact=79` Q8_0 on both; cross-arch carrier trees built rc 0 on gfx1100/gfx1151 with coherence 9B `0fcee4c7c9cb` / 4B `7e6229b260f6`; `gate-hc-fusions.sh` was not used as the gatemix oracle: its full default-model run on the 100 GB STEW675 file OOMs the single-device long-prompt arms here and its local anchor row is stale (`2913056a7b48` across every arm vs the recorded `01e567764365`), so the gatemix change is pinned by `test-backend-ops -o DSV4_HC_PRE` 26/26 on all three arches plus the KLD/text/census arms above; GPU journal clean.

**Records.**  `AGENTS.md`; `GREEDY-PURITY.md` §126 + §38; `DIAGNOSTIC.md` §6/§10.9/§10.10/§53/§38; `ENVIRONMENT.md` §10/§53; `INVARIANTS.md` r604 + r504 correction; `scripts/numeric-defaults.tsv`; `scripts/check-numeric-policy.py`; `scripts/validate-set.sh` check 14; `scripts/gate-hc-fusions.sh`; `scripts/gate-q8ce-single.sh`; `scripts/README.md`; `patches/README.md` 261222.044; `TODO.md` #474 retired; `release.json` `v20-6a72ead81-r604`.

## 261222.043 (r603) -- release actions: tag/push, GitHub Release assets, fork refresh; PR #608 commented and closed; container build in flight on radiance (not waited on)

**Release.**  `release.json` records `v20-6a72ead81-r603` (base `6a72ead81`, 20 official + 1 temporary = 21 default blocks, tree `122fd4469e6a57943923fd52ec9bd6ae6202158e`, derived tip `c593f7abb`).  Release commit `e84b9db6` on `main` tagged annotated `v20-6a72ead81-r603` (tag object `72afa4476d321b29403707472a399064871afb55`) and pushed to `origin main` + tag.  The tag-triggered `Validate delivery set` (`51230050286`), `Release patch set` (`51230050174`) and the `main` push validate (`51230047315`) all succeeded.  GitHub Release `v20-6a72ead81-r603` published `patches.tar.gz` (sha256 `378681cdbd116e21890a0b9cb74152462588a9e1eba72001c674c41c2a2481e8`), `rdna-boosts-all.patch` (`3d449e7d5cb2dcfe76965f7cfc25f24c14a9814083f24fd11ff1502526307054`), `release.json` (`9d2297e05aa671924f96bb3210cc2f549fd06f2ae3374d5d560d254d314dc426`) and `SHA256SUMS` (`38ffd3787484e03661803dc306c2a00f939b6be31b5359ac62988245e290b726`).

**Fork refresh.**  `scripts/fork-refresh.sh --build --gates --push --yes`: strict 21/21 apply at base `6a72ead81`, tree `122fd4469e6a57943923fd52ec9bd6ae6202158e` match, applied tip `c593f7abb` == `release.json.tip`, whole-set build rc 0, `check-shlib-symbols.sh` 16/16, coherence gate ran, prefill-logit gate PASS `0.000000 / 100.000 %` (build `c593f7abb`); force-with-lease push to `git@github.com:stew675/llama.cpp.git` at `c593f7abb4330da07152d3293ac16594585ca4f4`; `~/llama.cpp` clean on `rdna-boosts` @ `c593f7abb`.

**Containers (radiance worker).**  The watcher picked up tag `v20-6a72ead81-r603` at 20:40:01 and started the tag's own `scripts/build-containers.sh --push --prune --force` (log `/home/stew675/.cache/rdna-containers/build-v20-6a72ead81-r603.log`).  The maintainer stopped the wait while the build was still in flight (~52 % at commit time), so `scripts/build-containers.sh --verify-only` on radiance is still owed when it completes; no full container build was run on the primary box.

**PR / final state.**  PR #608 commented with the promotion summary and validation ([comment 7976912501](https://github.com/stew675/llama-cpp-rdna-boosts/pull/608#issuecomment-7976912501)) and closed.  Cross-arch carrier trees at tree `122fd4469e6a57943923fd52ec9bd6ae6202158e` built rc 0 on gfx1100 (`fingon`) and gfx1151 (`halo`); GPU journal clean locally since 20:05.  Delivery tree clean after this record commit on `main`.

## 261222.042 (r603) -- PR #608 promoted: router + topk-moe verify-width fold (512 experts/BF16/2..4 tokens, padded) and RDNA4 shared-expert-down co-launch; folded into blocks 0001 + 0004 + 0007 + 0011

**Assessment and decision.**  PR #608 (`@briansp2020`, register) extends the one-launch router `MUL_MAT` + `topk_moe` fold to 512 experts, BF16 router weights and 2..4 verify token columns on RDNA4 (plus F32 <= 256 experts at 2..4 tokens on RDNA3_0 under `GGML_CUDA_ROUTER_TOPK_RDNA3_VERIFY`), makes the fold pad past the gfx1201 grid-stall signature (`finisher == n_experts - 1`; padding block returns before logit/count), factors `mul_mat_vec_f`'s plain dot and cross-warp reduction into `ggml_cuda_mmvf_dot`/`ggml_cuda_mmvf_reduce`, moves the topk kernel body to `topk-moe-body.inc`/`topk-moe-dev.cuh`, and on RDNA4 512-expert F32-router layers co-launches the Q8_0 4-token shared-expert down projection as extra blocks of the router + topk launch.  **Accepted with integration polish; no block added, renumbered or retired.**  Claims reproduce on Linux gfx1201 / ROCm 10.2: Qwen3.6-35B-A3B UD-Q4_K_M 1 GPU MTP-3 default == `GGML_CUDA_ROUTER_TOPK=0` (`80343937fde1`), census 256-expert T=4 F32 **and BF16** folds + padded T=1; Flash-Next UD-IQ4_XS 2 GPU tensor `--n-cpu-moe 24` MTP-3 default == `SHEXP_DOWN=0` == `ROUTER_TOPK=0` (`36730348e926`), census 512-expert T=4 F32 fold + default co-launch; check mode 1000 calls/device with 0 mismatched words; Qwen4/NemoChonk unchanged (`aad7894a9cdf` / `7c30b7613866`).  **Default-on decision:** `GGML_CUDA_ROUTER_TOPK_SHEXP_DOWN` flipped to default on (`=0` kill switch) per the default-on policy after reproducing the benefit (Flash-Next MTP-3 server 88.37 t/s default vs 88.13 co-launch-off / 87.36 r601 = **+0.3 % / +1.2 %**; contributor +1.8..2.1 %), with its stderr line log-gated behind `GGML_CUDA_ROUTER_TOPK_LOG` so default runs stay stderr-clean.  **Integration polish:** added `router->src[0]` to the co-launch overlap check; `mmvf.cuh` includes `common-reduce.cuh` (warning-free build); kept the inline block-size pick in the router predicate (no block-0010 back-reference); `mmvq.cuh` includes `topk-moe.cuh` instead of forward-declaring its launch struct, so closure stays 4.

**Change and patches.**  Tree `122fd4469e6a57943923fd52ec9bd6ae6202158e`, derived tip `c593f7abb`, release `v20-6a72ead81-r603`.  Folded by line ownership with a minimal chain build (no `recut-chain.py` churn; original r602 block ownership preserved): block `0001` `ggml_cuda_grid_stall_pad` `quiet` param; block `0004` `mmvf.cuh` dot/reduce helpers + `common-reduce.cuh` include and `mmvf.cu` plain-dot/reduction; block `0007` `topk-moe.cu`/`topk-moe.cuh`, new `topk-moe-body.inc`/`topk-moe-dev.cuh`, and `mmvq-ksplit-body.inc` `MMVQ_KSPLIT_BLOCK_X` hook; block `0011` `ggml-cuda-try-fuse.cu` arm, `mmvq.cu` co-launch/check and `mmvq.cuh` declarations.  `patches/` + `rdna-boosts-all.patch` regenerated; `validate-set.sh` PASS (strict 21/21, tree match, rung 0 unexplained / 9 new, closure 4 within ratchet 32, block syntax 63, hub churn 1 code header `common-context.cuh` 19 tokens / predicted 249 dirty objects, credit 0 debt, Windows portability/macro-brace/system-headers/paths/tree-hygiene clean); `check-credit.sh` PASS.

**Validation (Linux gfx1201 / ROCm 10.2, tree `122fd4469e6a57943923fd52ec9bd6ae6202158e`).**  Whole-set `all` build rc 0 (0 warnings); `check-shlib-symbols.sh` 16/16; `check-gen-docs.sh` OK; `check-offline-tests.sh` PASS (4 environment-exempt); canonical `gate-prefill-logits.sh` **0.000000 / 100.000 %**; `--ub 4` exact-fallback A/B against `GGML_CUDA_ROUTER_TOPK=0` on Qwen3.6 UD-Q4_K_M **0.000000 / 100.000 %** (base PPL 5.1495); `scripts/gate-router-topk.sh` (gate 76) **PASS** (all census/switch/text/check arms, GPU journal clean); `gate-grid-stall-pad.sh` **PASS** (MoE probe 120 `router_topk_moe` pads, pad == pad0); `gate-fusion-alias-copy.sh` PASS (fused vs chain 0.000041 / 100.000 %, fold on/off same class, trace `FIRE router=1 experts=256 n_rows=2`); `gate-spec-purity.sh --no-probe --no-four-axis` PASS (q8_0 `7faa30b876f7` + bf16 `9fde951db8b9`, 3-device tensor); MTP four-axis Protocol A on Qwen3.6-35B-A3B UD-Q4_K_M 1 GPU (`-n 3000`, `draft-mtp n3`, bf16 KV) `none == draft-mtp` all axes (R `87870767ff66`, P `10f14bdc5bbc`, C `46a0796cda57`, K `b99f18798b64`); `llama-batched-bench -npl 1,4,8` rc 0 (TG 36.93 / 140.04 / 236.30 t/s); coherence Qwen3.5-4B Q8_0 `111 chars sha=7e6229b260f6` (1 GPU and 3-GPU tensor); cross-arch carrier builds rc 0 on gfx1100 (`fingon`, 9B `0fcee4c7c9cb`, Qwen3.6 IQ3_S MTP-3 default == `ROUTER_TOPK=0` == `RDNA3_VERIFY=0` `86b7f9b5aa80`, census T=4 folds by default and 0 under both switches) and gfx1151 (`halo`, 4B `7e6229b260f6`); GPU journal clean.  The contributor's Windows/gfx1201 arms remain theirs.

**Records.**  `DIAGNOSTIC.md` §7.4; `CONTRIBUTORS.md`; `patches/README.md` 261222.042; `INVARIANTS.md` r603; `benchmarks/2026-12-22-pr608-router-topk-verify-shexp.md`; `archive/work/pr-608-router-topk-shexp-r602/` (+ `RESOLUTION.md`); `scripts/gate-router-topk.sh` + `scripts/gate-grid-stall-pad.sh`; `scripts/README.md`; `MANIFESTS.md` gate 76; `release.json` `v20-6a72ead81-r603`; `WORKLOG.md` 261222.042.

## 261222.041 (r602) -- issue #610 published: main push, fork branch refresh, issue replied and closed; no tag or container build (configuration update only)

**Published.**  Commit `b0bcb6ae` on `main` pushed to `origin main` (`8e3a2d21..b0bcb6ae`).  `scripts/fork-refresh.sh --push --yes`: strict 21/21 apply at base `6a72ead81`, tree `3f2ea0d4bb68c9b00fce2f8520193cb40271b99f` match, applied tip `6c914fab7` == `release.json.tip`, force-with-lease push to `git@github.com:stew675/llama.cpp.git` at `6c914fab70e3530a3d680348a576cb03b6b118c0` (`gh api` reads the same); `~/llama.cpp` clean on `rdna-boosts` @ `6c914fab7`.

**No release tag / no image build.**  Per the maintainer's instruction this is a configuration update: no tag, no GitHub Release, no container image rebuild on the radiance worker (not waited on).  The r601 images predate the Dockerfile `-DGGML_HIP_NO_VMM=OFF` change and will pick it up on the next image build.

**Issue.**  Commented on issue #610 with the reproduced cause, fix, validation and Dockerfile answer ([comment 7975353914](https://github.com/stew675/llama-cpp-rdna-boosts/issues/610#issuecomment-7975353914)) and closed the issue.

## 261222.040 (r602, untagged configuration update, issue #610, @geekyjackson) -- static HIP builds declare `hsa-runtime64`; image build enables VMM (`GGML_HIP_NO_VMM=OFF`)

**Issue and reproduction.**  Issue #610 reports that a static project-library HIP build (`BUILD_SHARED_LIBS=OFF`, `GGML_BACKEND_DL=OFF`, `GGML_STATIC=OFF`, `GGML_HIP_NO_VMM=OFF`, `AMDGPU_TARGETS=gfx1100`, `GGML_CUDA_FA_QUANTS="f16-f16;q8_0-q8_0"`, target `llama-server`) on `rocm/dev-ubuntu-24.04:10.2.0-full` fails at the executable link with undefined `hsa_signal_store_relaxed@@ROCR_1` / `dsO missing from command line`; it also flags that `.devops/rdna-rocm.Dockerfile` does not pass `-DGGML_HIP_NO_VMM=OFF` although `BUILDING.md` recommends it.  Reproduced here on the r601 tree (`gfx1201` / ROCm 10.2, `build-static-r601`): compile completes 409/410 and `bin/llama-server` fails on the archive's ten HSA symbols from `ggml-cuda.cu.o` in `libggml-hip.a` (the link line has `libhipblas`, `librocblas`, `libamdhip64`, no `libhsa-runtime64`).  Root cause: block `0014` (r587) added direct ROCr/HSA SDMA KV-stage calls under Linux HIP; a shared `libggml-hip.so` inherited the HSA runtime through `libamdhip64`, but a static archive does not.

**Fix and configuration.**  Block `0014`'s `ggml/src/ggml-hip/CMakeLists.txt` now does `find_package(hsa-runtime64 REQUIRED)` and `target_link_libraries(ggml-hip PRIVATE hsa-runtime64::hsa-runtime64)` under `CMAKE_SYSTEM_NAME STREQUAL "Linux"` (the only platform where the HSA calls compile).  `.devops/rdna-rocm.Dockerfile` now passes `-DGGML_HIP_NO_VMM=OFF` in both configure sites (the per-arch `cmake_one` loop and the collective module), matching the delivery's build configuration in `BUILDING.md`; upstream's `ON` default compiled the VMM/host-expert-arena paths out of the image.  `patches/` + `rdna-boosts-all.patch` regenerated from the amended chain (only block `0014` gains the 10 CMake lines and block `0016` replays its module hunk context); `release.json` derives tree `3f2ea0d4bb68c9b00fce2f8520193cb40271b99f`, tip `6c914fab7`, release `v20-6a72ead81-r602` (no tag per the maintainer's configuration-update instruction).  `scripts/validate-set.sh` PASS (strict 21/21, tree match, checksums, rung 0 unexplained / 0 new, closure 4 within ratchet 32, block syntax 63, hub churn 0, credit 0 debt, Windows portability/macro-brace/system-headers/paths/tree-hygiene clean).

**Validation.**  Static reproduction shape after the fix: `llama-server` links rc 0, `llama-server --version` reads `build 13580, commit 52d344e3d`, `llama-cli` links rc 0 and coherence on Qwen3.5-4B Q8_0 reads `111 chars sha=7e6229b260f6`.  Shared `build-rocm` rebuild rc 0 in both configurations: `GGML_HIP_NO_VMM=ON` (all targets) and `GGML_HIP_NO_VMM=OFF` with `GGML_HIP_RCCL=ON` (the delivery/image config, `ggml-hip` + `llama-cli` + `llama-server`), the latter coherence `111 chars sha=7e6229b260f6`; `check-shlib-symbols.sh` 16/16 on both configurations.  No full container build was run and the radiance worker was not waited on.  The fix changes no kernel or runtime arithmetic.

**Records.**  `patches/README.md` 261222.040 + block `0014` note; `INVARIANTS.md` r602; `CONTRIBUTORS.md` register row for @geekyjackson (issue #610); `BUILDING.md` / `CONTAINERS.md` image note; `WORKLOG.md` 261222.040; `release.json` `v20-6a72ead81-r602`.

## 261222.039 (r601) -- release actions: tag/push, GitHub Release assets, fork refresh, container build launched on radiance; PR #607 commented and closed

**Release.**  `release.json` records `v20-6a72ead81-r601` (base `6a72ead81`, 20 official + 1 temporary = 21 default blocks, tree `2ee74f17d90fae648c1410a148828ae14ddc107f`, derived tip `52d344e3d`).  Release commit `3c695019` on `main` tagged annotated `v20-6a72ead81-r601` (tag object `324c2520ed57eedaa26ffebcbfc761539530f371`) and pushed to `origin main` + tag.  The tag-triggered `Validate delivery set` (`51215537382`), `Release patch set` (`51215537631`) and the `main` push validate (`51215534350`) all succeeded.  GitHub Release `v20-6a72ead81-r601` published `patches.tar.gz` (sha256 `3b207ac7d2c103a8eab1277804e9a55e1ea8d6c2fa10b1a9ed59401a10102fde`), `rdna-boosts-all.patch` (`f97d4b53547c4848e0848803b2c4128833d9b5761ea0382635ed227033f0a38b`), `release.json` (`51d7ebf7d280dfeae6aa95c3a37cfa387a46a77539e760e07c32e07bb7cd9827`) and `SHA256SUMS` (`63575d38a4d96f379e6e089c6f824a873a237241075bc2090e34a8cd2ad7ffe3`).

**Fork refresh.**  `scripts/fork-refresh.sh --build --gates --push --yes`: strict 21/21 apply at base `6a72ead81`, tree `2ee74f17d90fae648c1410a148828ae14ddc107f` match, applied tip `52d344e3d` == `release.json.tip`, whole-set build rc 0, `check-shlib-symbols.sh` 16/16, coherence gate ran, prefill-logit gate PASS `0.000000 / 100.000 %` (build `52d344e3d`) with GPU journal clean; force-with-lease push to `git@github.com:stew675/llama.cpp.git` at `52d344e3d6cacf920999dab6cb187588ceec32ce` (`gh api` reads the same); `~/llama.cpp` clean on `rdna-boosts` @ `52d344e3d`.

**Containers (radiance worker).**  The watcher was triggered with `FORCE_TAG=v20-6a72ead81-r601` (the tag was also pushed directly to the radiance checkout after a hung `git fetch --tags` on that box was cleared); it started the tag's own `scripts/build-containers.sh --push --prune --force` at 19:12:42 (log `/home/stew675/.cache/rdna-containers/build-v20-6a72ead81-r601.log`).  At the time this record was committed the build was still in flight (69 % compile, containers not yet pushed/verified); the maintainer asked not to wait, so `scripts/build-containers.sh --verify-only` on radiance is still owed when it completes.  No full container build was run on the primary box.

**Cross-arch / final state.**  gfx1100 (`fingon`) and gfx1151 (`halo`) carrier trees at tree `2ee74f17d90fae648c1410a148828ae14ddc107f` built rc 0; coherence `fingon` 9B `116 chars sha=0fcee4c7c9cb`, `halo` 4B `111 chars sha=7e6229b260f6`.  PR #607 commented with the promotion/validation summary ([comment 7974561958](https://github.com/stew675/llama-cpp-rdna-boosts/pull/607#issuecomment-7974561958)) and closed.  Delivery tree clean after this record commit on `main` (tag remains on `3c695019`); `~/llama.cpp` on `rdna-boosts` @ `52d344e3d`.

## 261222.038 (r601) -- PR #607 promoted: RDNA4 verify-width dense row concat (Q6_K/Q8_0) + NemoChonk GDN verify folds, folded into blocks 0000/0003/0005/0007/0011/0016

**Assessment and decision.**  PR #607 (`@briansp2020`, register) extends the dense row concat from one token to the MTP verify width (2..4 tokens) on RDNA4 for `Q6_K` and `Q8_0`, adds the Q6_K `attn_gate` (z) -> `attn_qkv` graph reorder, and extends the NemoChonk direct-form GDN gate/beta epilogue and q\|k\|v concat elision to the verify width.  The submission is sound and its claims reproduce: the three commits apply cleanly on r600 and build; on 2 × R9700 gfx1201 `-sm tensor` with NemoChonk UD-Q4_K_XL + Q8_0 MTP head (server MTP-3 greedy, 3×256-token chats) default reads 126.85 t/s vs 121.0 all-switches-off (**+4.8 %**, matching the contributor's +4.8 %), byte-identical text `1078 chars sha=84fbe95e4ca1`; `llama-cli` n=128 `704 chars sha=c5b81e2f3319` default == all-off == r600 stock.  Exactness: `--ub 4` prefill-logit A/B against all four switches off **-0.000000 / 100.000 %** on Qwen3.8-27B Q6_K (base PPL 5.7838; `qkvz_reorder:` and `row_concat_verify: q6_K` fire) and **0.000000 / 100.000 %** on Q8_0 (base PPL 5.7844); canonical **0.000000 / 100.000 %**; `test-logits-width-probe` P=4096/boundary PASS worst maxdiff 0; `gate-spec-purity.sh --no-probe --no-four-axis` PASS (q8_0 `7faa30b876f7` + bf16 `9fde951db8b9`, 3-device tensor); MTP four-axis Protocol A on Qwen3.6-35B-A3B UD-Q4_K_M 1 GPU (`-n 3000`, draft-mtp n3) `none == draft-mtp` all axes (R `9416 9fb18591ceb1`, P `5678 3a40aac83d3b`, C `12771 f8763d74aa88`, K `2173 b99f18798b64`; acceptance 0.75637); `llama-batched-bench -npl 1,4,8` rc 0 (TG 36.97 / 138.50 / 234.45 t/s).  The contributor's Windows/2× R9700 arms remain theirs.

**Integration polish.**  (1) Folded by line ownership into existing blocks `0000` (`mm.cuh` field, `mmvq.cu` launch/matcher/`verify_folds`/census), `0003` (`mmvq.cuh` `max_cols = 1` + `GGML_MMVQ_RDNA4_WEIGHT_RPB == 4` static_assert beside the macro), `0005` (Q8_0 2..4-column GDN epilogue condition, direct-form max-cols shape checks, `nemochonk.cpp` `ggml_build_forward_expand(gf, qkv)`), `0007` (`mmvq-ksplit-body.inc` per-segment column stride), `0011` (concat elision at 2..4 tokens + `row_concat_cat` tokens census), `0016` (`ggml-cuda.cu` `qkvz_reorder` + census); no block added, renumbered or retired.  (2) Moved `<cstring>` to the sorted system includes and corrected the `mm.cuh` comment for Q8_0.  (3) Added two census lines under `GGML_CUDA_GDN_EPI_LOG` (`row_concat_verify:` and `qkvz_reorder:`) so the new default-on paths are non-vacuous; added `DIAGNOSTIC.md` §7.4 rows (`GGML_CUDA_MMVQ_ROW_CONCAT_VERIFY`, `_Q8`, `_FOLDS`, `GGML_CUDA_GDN_QKVZ_REORDER`) and updated §7.4/§64 census/row-concat rows.  (4) Put the field in block `0000` and the static_assert in block `0003` so closure stayed at the pre-existing 4 (no new inversion).  (5) Extended `scripts/gate-nemochonk-tensor-split.sh` (gate 74) with the verify-width census/kill-switch arms on UD-Q4_K_XL and the Qwen3.8-27B Q6_K arm -> **PASS** (3-device Q8 plain/MTP `7237543b6dda`; 2-device Q4 default/all-off `7237543b6dda`, MTP-3 `7c30b7613866`; verify census `row_concat_verify: q8_0`, `gdn_epi: verify concat q8_0`, verify-width `row_concat_cat`; each switch stands its line down; Q6_K default == all-off `d6b95785f1b4`; GPU journal clean).  (6) **Pre-existing finding, fixed in flight with maintainer confirmation:** gate 70's `ng0` assertion counted *all* `gdn_ng:` lines; `GGML_CUDA_GDN_NG_REPLAY=0` governs the verify-width replay scan and the decode `tokens 1` line legitimately remains on Qwen4.  The gate now counts `gdn_ng: ... tokens > 1`, passes with `ng0` dropping the 2-token line to 0, and its Qwen4/Flash-Next texts read `6b43ef5bffed` / `69fa796f489b`.

**Change and patches.**  Tree `2ee74f17d90fae648c1410a148828ae14ddc107f`, derived tip `52d344e3d`, release `v20-6a72ead81-r601`.  `patches/` + `rdna-boosts-all.patch` regenerated from chain `6a72ead81..promo-r601`; `validate-set.sh` PASS (strict 21/21, tree match, rung 0 unexplained / 5 new env, closure 4 within ratchet 32, syntax 63, hub churn 1 code header (`mm.cuh`, 12 tokens added), credit 0 debt, Windows portability/macro-brace/system-headers/paths/tree-hygiene clean); `check-shlib-symbols.sh` 16/16; `check-gen-docs.sh` OK; `check-credit.sh` PASS; `check-offline-tests.sh` PASS (4 environment-exempt); `check-windows-paths.sh` safe 7124 paths.

**Cross-arch / final state.**  Carrier builds of tree `2ee74f17d9` on gfx1100 (`fingon`) and gfx1151 (`halo`) rc 0; coherence `fingon` 9B `116 chars sha=0fcee4c7c9cb`, `halo` 4B `111 chars sha=7e6229b260f6`; local coherence Qwen3.5-4B Q8_0 `111 chars sha=7e6229b260f6` (2-GPU tensor).  GPU journal clean across the local gate windows.  PR #607 is recorded in `CONTRIBUTORS.md` (`@briansp2020`, register) and `archive/work/pr-607-nemochonk-verify-concat-r601/`.

**Records.**  `DIAGNOSTIC.md` §7.4/§64; `CONTRIBUTORS.md`; `patches/README.md` 261222.038; `INVARIANTS.md` r601; `benchmarks/2026-12-22-pr607-nemochonk-verify-concat.md`; `archive/work/pr-607-nemochonk-verify-concat-r601/`; `scripts/gate-nemochonk-tensor-split.sh`; `scripts/gate-gdn-verify-folds.sh`; `scripts/README.md`; `MANIFESTS.md` gate 74 amendment; `WORKLOG.md` 261222.038.

## 261222.037 (no release, issue #606, @Radu0120) -- docs correction: gfx11 Q4_K dense BF16 is a real speed opt-in; issue #606 KLD data recorded

**Analysis.**  Issue #606 is a data-only report (no change requested) on `GGML_CUDA_MMB_DENSE_TYPES=q4_k` on gfx1100.  The arm is already the supported opt-in and the delivery default is unchanged (r556/A8 stays in force: the failing measurements were Q5_0 and Q6_K, not Q4_K).  The report shows the BF16 dense tile's mean KLD vs MMQ on Q4_K (0.00043-0.00177 across two models) is in the same band as MMQ's own `-ub 256` reordering sensitivity (0.00048-0.00052) and as both paths against a reporter fp64 reference, but it gives no same-top-p and the fp64 reference keeps MMQ's Q8_1 activations fixed.  It does not justify a default flip or an exact Q4_K kernel (bit-exact matching was +1-3 %; folded-m WMMA +16 % but same KLD band and slower than the tile).

**Docs correction (docs-only, no patch/default/block/release change).**  `HIGH-SPEED.md`: the "Other lossy switches" section no longer blanket-claims the generic BF16 dense tile is slower than exact defaults on gfx11; it now distinguishes the types with exact paths from Q4_K dense, adds `GGML_CUDA_MMB_DENSE_TYPES=q4_k` as a model-gated gfx11 high-speed opt-in with the issue #606 speed/KLD numbers (attributed as reporter data, not reproduced here) and the logit-moving caveat.  `INVARIANTS.md`: appended a no-release issue #606 entry recording the data, the A8 boundary and the rule.  `CONTRIBUTORS.md`: register row for @Radu0120 (issue #606, `register`).  No TODO item, env var, patch or tag changed.  `scripts/check-credit.sh` PASS.

**Records.**  `HIGH-SPEED.md`; `INVARIANTS.md` (no-release issue #606 entry); `CONTRIBUTORS.md`; `WORKLOG.md` 261222.037.

## 261222.036 (r600) -- release actions: tag/push, GitHub Release assets, fork refresh, container images on radiance; PR #586 commented and closed

**Release.**  `release.json` records `v20-6a72ead81-r600` (base `6a72ead81`, 20 official + 1 temporary = 21 default blocks, tree `810f2dcd5f968bc055c5447e36d9aee657daf44a`, derived tip `add64ceb4`).  Release commit `d7992117` on `main` tagged annotated `v20-6a72ead81-r600` (tag object `496a563c4601074aa9ae950b3fddddf64e57fef6`) and pushed to `origin main` + tag.  The tag-triggered `Validate delivery set` (`51199788351`), `Release patch set` (`51199788262`) and the `main` push validate (`51199782866`) all succeeded.  GitHub Release `v20-6a72ead81-r600` published `patches.tar.gz` (sha256 `c567c14e89b5c3fa61cfb38ccc5ce0ff35cc2721dd35211373eebec538195fe1`), `rdna-boosts-all.patch` (`86a9927d47597068438410d7daab61c70b17742f45634bdb28714b3d49f315ca`), `release.json` (`550a09a675533ce199fe4690bb36c785ecfb5bcc0bcfc32266ae94a95dc61af8`) and `SHA256SUMS` (`ac72170d170314a7cfaed6f2959c9b800109588d579a1f5bf995a4a85f3236f7`).

**Fork refresh.**  `scripts/fork-refresh.sh --build --gates --push --yes`: strict 21/21 apply at base `6a72ead81`, tree `810f2dcd5f968bc055c5447e36d9aee657daf44a` match, applied tip `add64ceb4` == `release.json.tip`, whole-set build rc 0, `check-shlib-symbols.sh` 16/16, coherence gate ran, prefill-logit gate PASS `0.000000 / 100.000 %` (build `add64ceb4`) with GPU journal clean; force-with-lease push to `git@github.com:stew675/llama.cpp.git` at `add64ceb4e9da10b132b279fbeb44487d6c537ac` (`gh api` reads the same); `~/llama.cpp` clean on `rdna-boosts` @ `add64ceb4`.

**Containers (radiance worker).**  Triggered the worker watcher on `radiance` (after the r599 image build in flight finished); it fetched tag `v20-6a72ead81-r600` and built/pushed the release images (started 17:40:28, pushed 17:45:30, log `/home/stew675/.cache/rdna-containers/build-v20-6a72ead81-r600.log`).  `scripts/build-containers.sh --verify-only` on `radiance` read **all 6 tags present**, every moving tag on digest `sha256:60c0265c91c5`, the module on `sha256:9f68dc619c71eac72a3edbbcec955bac7e852ef6ebbea1f6582047f63af0d874` covering all 11 image arches (`gfx1030 gfx1100 gfx1101 gfx1102 gfx1103 gfx1150 gfx1151 gfx1152 gfx1153 gfx1200 gfx1201`).  No full container build was run on the primary box.

**Cross-arch / final state.**  gfx1100 (`fingon`) and gfx1151 (`halo`) carrier trees at tree `810f2dcd5f968bc055c5447e36d9aee657daf44a` built rc 0; coherence `fingon` 9B `116 chars sha=0fcee4c7c9cb`, `halo` 4B `111 chars sha=7e6229b260f6`; `gate-spec-hybrid-arbiter.sh` also PASS on `fingon` (code x1.076, prose x1.214, recall x1.002) and on `halo` the default==pure text and recovery/recall arms pass while the legacy-off prose arm differs by the pre-existing gfx1151 verify-width near-tie (documented r598 class, not an arbiter regression).  PR #586 commented with the promotion/adaptation summary and closed.  Delivery tree clean after this record commit on `main` (tag remains on `d7992117`); `~/llama.cpp` on `rdna-boosts` @ `add64ceb4`.

## 261222.035 (r600) -- PR #586 promoted: hybrid n-gram + draft-mtp* EMA arbiter (`LLAMA_SPEC_HYBRID_ARBITER`, default on, `=0` kill switch); folded into blocks 0013 + 0014 + 0017

**Assessment and decision.**  PR #586 (`@zhq445078388`, `yikuaier <445078388@qq.com>`) adds a deterministic cost-aware EMA arbiter in `common/speculative.cpp` that activates only when both an n-gram speculator (`ngram-simple`, `ngram-map-k`, `ngram-map-k4v`, `ngram-v2`, `ngram-mod`, `ngram-cache`) and `draft-mtp` / `draft-mtp-adaptive` are configured in `--spec-type`: it compares draft-length-bucketed expected accepted n-gram tokens (1.05x draft-skip bonus) against MTP's per-position acceptance EMA, retains the n-gram candidate as a fallback if MTP returns nothing, and probes skipped n-gram hits every 16 steps.  **Accepted with integration polish; no block added, renumbered or retired.**  The contributor's claim reproduced on Linux gfx1201/ROCm 10.2 (`Qwen3.8-27B UD-Q4_K_XL`, 1 GPU, embedded MTP, `-n 400`, `ngram-simple` `size_n 4 size_m 6` + `draft-mtp n_max 4`): legacy arbiter-off reads 79.9 t/s (code-python) / 61.0 (prose) against pure draft-MTP 87.8 / 67.8, and the default arbiter reads 87.3 / 66.8 (+9.3 % / +9.5 % over legacy) with all three arms reading one greedy text (`2165 chars sha=d1f6b1929be4`, `1380 chars sha=047d6a43c185`).  Recall retention (`ngram-mod` `n-match 45` + `draft-mtp-adaptive` on `recall.txt`): pure/off/default one text (`1793 chars sha=9d914f47aebb`), default 382.4 vs off 380.9 t/s and `ngram_wins=6` in the default census; code-python default census `ngram_preempt_skipped=12 mtp_wins=91`; pure/off arms inert/disabled.  The contributor's Windows 11 / ROCm 10.0 arms remain theirs.

**Integration fixes.**  (1) Added `COMMON_SPECULATIVE_TYPE_NGRAM_V2` to `spec_type_is_ngram()` (the submission predates the r597 ngram-v2 delivery) and raised `MAX_POS` 16 -> 64 so the default ngram-v2 (63) and ngram-mod (64) draft widths are covered; the enum case lands in block `0014` for closure.  (2) Fixed the submission's `docs/speculative.md` example, which used the **removed** `--draft-max` argument (aborts in `common/arg.cpp`), to `--spec-draft-n-max`, added `ngram-v2` to the type list and updated the preceding "draftless decoding has higher precedence" paragraph.  (3) Removed the duplicate `<cstdlib>` include (block `0014` already provided it; block `0013` now adds the single sorted include and block `0014` no longer repeats it).  (4) Added `scripts/gate-spec-hybrid-arbiter.sh` (gate 75): default-on feature whose text-pure arms alone would pass vacuously.

**Change and patches.**  Tree `810f2dcd5f968bc055c5447e36d9aee657daf44a`, derived tip `add64ceb4`, release `v20-6a72ead81-r600`.  Block `0013` carries `spec_type_is_ngram`/`spec_type_is_mtp`, `spec_hybrid_arbiter_enabled`, `common_speculative_hybrid_arbiter` and the `common_speculative` init/begin/draft/accept/accept_partial/print_stats hooks; block `0014` carries the `COMMON_SPECULATIVE_TYPE_NGRAM_V2` case in `spec_type_is_ngram`; block `0017` carries `docs/speculative.md` (section + precedence + example fix).  `patches/` + `rdna-boosts-all.patch` regenerated from chain `6a72ead81..promo-r600`; `validate-set.sh` PASS (strict 21/21, tree match, rung 0 unexplained / 1 new env `LLAMA_SPEC_HYBRID_ARBITER`, closure 4 within ratchet 32 unchanged, block syntax 63, hub churn 0, credit 0 debt, Windows portability/macro-brace/system-headers/paths/tree-hygiene clean); `check-credit.sh` PASS.

**Validation (Linux gfx1201 / ROCm 10.2 unless noted, tree `810f2dcd5f968bc055c5447e36d9aee657daf44a`).**  Whole-set `all` build rc 0; `check-shlib-symbols.sh` 16/16; `check-gen-docs.sh` OK; `check-offline-tests.sh` PASS (4 environment-exempt); canonical `gate-prefill-logits.sh` **0.000000 / 100.000 %**; `gate-spec-purity.sh --no-probe --no-four-axis` PASS (q8_0 `7faa30b876f7` + bf16 `9fde951db8b9`, 3-device tensor); `gate-spec-hybrid-arbiter.sh` **PASS 12/12** with GPU journal clean (code 86.7 vs 77.8 t/s x1.114, prose 66.5 vs 60.8 x1.094, recall 379.3 vs 380.2 x0.998, census `ngram_preempt_skipped=12 mtp_wins=91`, recall `ngram_wins=6`).  MTP four-axis Protocol A on Qwen3.6-35B-A3B UD-Q4_K_M 1 GPU (`-n 3000`, `draft-mtp n3`) `none == draft-mtp` all axes (R `9416 9fb18591ceb1`, P `5678 3a40aac83d3b`, C `12771 f8763d74aa88`, K `2173 b99f18798b64`, identical to r599; MTP 1.77x/1.75x/1.99x/2.14x plain); `llama-batched-bench -npp 16 -ntg 32 -npl 1,4,8` on Qwen3.8-27B Q8_0 3-GPU tensor rc 0 (TG 24.81 / 132.48 / 213.73 t/s); coherence Qwen3.5-4B Q8_0 `111 chars sha=7e6229b260f6` on 1 GPU and 3-GPU `-sm tensor` (`none == draft-mtp`), host-expert/default path unchanged.  Cross-arch carrier builds of tree `810f2dcd` rc 0 on gfx1100 (`fingon`) and gfx1151 (`halo`), coherence `fingon` 9B `116 chars sha=0fcee4c7c9cb` and `halo` 4B `111 chars sha=7e6229b260f6`; `gate-spec-hybrid-arbiter.sh` also PASS on `fingon` (11 passed / 1 no-faults skip; code x1.076, prose x1.214, recall x1.002) and on `halo` the default == pure arm and the recovery/recall checks pass while the legacy-off prose arm differs by the pre-existing gfx1151 verify-width near-tie (default `68cc5d36338d` == pure; off `1daba798a353`; documented in r598 as the host/width class, not an arbiter regression).  GPU journal clean across local runs.

**Records.**  `DIAGNOSTIC.md` §3 (`LLAMA_SPEC_HYBRID_ARBITER`), `ENVIRONMENT.md` §3 pointer; `CONTRIBUTORS.md` register row for `@zhq445078388` (PR #586); `scripts/README.md` + `MANIFESTS.md` gate 75; `patches/README.md` 261222.035; `INVARIANTS.md` r600; `benchmarks/2026-12-22-pr586-hybrid-arbiter.md`; archived campaign `archive/work/pr-586-spec-hybrid-arbiter-r600/` (+ `RESOLUTION.md`, submission patch + README); `release.json` `v20-6a72ead81-r600`.

## 261222.034 (r599 follow-up) -- ubatch sweep: the prefill delegation gain is routing-sparsity dependent (+44.6 % prompt at -ub 128 to +2.5 % at -ub 2048)

Measured on the delivered r599 tree (`26c88d9fccdab307fad642c1ef60daaa14900bac`) on the 2-GPU layer host-expert shape: Qwen3.6-35B-A3B Q8_0, `-sm layer`, `-ncmoe 24 -lme 8`, `MOE_EXPERT_CACHE_MIB=2048`, `MOE_EXPERT_HEATMAP=load`, `ROCBLAS_USE_HIPBLASLT=0`, `prompts/prose-rdna-boosts.txt`, `-c 8192 -b 2048`, `-n 32`, two interleaved rounds per arm; default r599 vs all four switches off (`MOE_PREFILL_STAGE_USED=0 MOE_PREFILL_ZERO_COPY_L1=0 MOE_PREFILL_GATHER_STAGE_USED=0 MOE_HOST_POOL_STAGE_SPAN_PARALLEL=0`).  Prompt throughput (avg of 2 rounds): `-ub 128` 317.25 vs 219.45 t/s (**+44.6 %**), `-ub 256` 507.6 vs 396.05 (**+28.2 %**), `-ub 512` 810.2 vs 694.95 (**+16.6 %**), `-ub 1024` 1276.8 vs 1158.65 (**+10.2 %**), `-ub 2048` 1997.15 vs 1948.5 (**+2.5 %**).  Generation was neutral within noise (~31-34 t/s every arm) and every arm read the same text `139 chars sha=e2dde701fc04`.  `-lv 4` endpoints: at `-ub 128` the default path read `95846.0 MiB` / 90,208 experts through parallel spans (`prefill_stage_used calls=2829, delegated_from_gather=2829`) where all-off read `194138.9 MiB` / 182,719 experts serially (`device gather 2829 calls`, `parallel=off qd=1`) — roughly 2× the storage traffic; at `-ub 2048` the default read `15857.8 MiB` / 14,925 experts vs all-off `14629.6 MiB` / 13,769 experts (routing saturated, minimal difference).  Zero-copy L1 skipped `2829` arena copies (`101881.0 MiB`) at `-ub 128` and `207` (`10935.2 MiB`) at `-ub 2048`, `materialized=0`; `materialized` stays 0 on the supported path.  The sweep results were posted to PR #580: https://github.com/stew675/llama-cpp-rdna-boosts/pull/580#issuecomment-7971051508.  No code, patch or release change; the r599 tag remains on `18b27023`.

## 261222.033 (r599) -- PRs #580 + #585 + #587 promoted: MoE prefill span parallelism, whole-table used-expert staging, zero-copy L1 hot experts and conditional prefill gather delegation; folded into existing blocks 0006 + 0012

**Review and decisions.**  Contributor PRs #580 (`@zhq445078388`, `yikuaier <445078388@qq.com>`), #585 (two patches, same author) and #587 (same author) are accepted with minor integration polish and promoted into the existing layer blocks; no block added, renumbered or retired.  The stack adds four value-gated kill-switches, all default `1`: `MOE_HOST_POOL_STAGE_SPAN_PARALLEL` (PR #580), `MOE_PREFILL_STAGE_USED` + `MOE_PREFILL_ZERO_COPY_L1` (PR #585), and `MOE_PREFILL_GATHER_STAGE_USED` (PR #587).  **Scope finding:** `MOE_PREFILL_GATHER_STAGE_USED` is a conditional prefill delegation, not a wholesale replacement of device gather — it requires an unsplit (`split_axis < 0`) pageable pool-backed table with at least one disk-backed expert, above the decode-band token max; pinned-master gather, `-sm tensor` sliced gather, decode-band ops and 100% L1+L2 resident tables keep the legacy gather, and `=0` restores it everywhere.  The other three switches are prefill-only.  Review fixes: restored `ensure_ordered()` before the hybrid zero-copy L1 head-zero/record path, and validated each L2 pool slot index against `slot_state.size()` in #587's `has_disk_expert` scan.  **Gate correction:** `MOE_PREFILL_GATHER_STAGE_USED` made `scripts/gate-gather-mask.sh` vacuous (default read `delegated_from_gather=282` and no `device gather:`/bitmap lines), so the gate now pins `MOE_PREFILL_GATHER_STAGE_USED=0` on its three arms; the default delegation arm reads the same text (`160 chars sha=200edcd422c7`) and the pinned arms pass 10/10.  **Pre-existing finding:** `gate-moe-promise.sh`'s `fault` arm aborts intermittently on both r598 pre-change and r599 (2/3 PASS, 1/3 exit 134 in sequential repeat samples on both trees), not caused by this stack; its `seq` arm passes.

**Change and patches.**  Tree `26c88d9fccdab307fad642c1ef60daaa14900bac`, derived tip `69cb5b593`, release `v20-6a72ead81-r599`.  Block `0006` receives `moe-expert-cache.h`'s `moe_cache_l1_src` + three declarations and `mmb.cuh`, `mmq-config.cuh`, `mmq-moe-kq*`; block `0012` receives `moe-expert-cache.cu`, `ggml-cuda-moe-cache-hooks.cu`, `mm.cu`, `mmb.cu`, `mmq.cu`, `mmq.cuh`, `ggml-cuda-try-fuse.cu` and the header's `keep_prefill_l1` parameter on `moe_cache_fusion_serve`.  `scripts/make-patches.sh` + `scripts/make-release.sh --release v20-6a72ead81-r599` regenerated `patches/`, `rdna-boosts-all.patch` and `release.json`; `validate-set.sh` PASS (strict 21/21, tree match, rung 0 unexplained / 0 moved / 0 new, closure 4 within ratchet 32 — one new local-variable `arena_v` collision row between 0006 and 0012, not a real inversion, block syntax 63, hub churn 0, credit 0 debt, Windows portability/macro-brace/system-headers/paths/tree-hygiene clean).

**Validation (Linux gfx1201 / ROCm 10.2, tree `26c88d9fccdab307fad642c1ef60daaa14900bac`).**  Whole-set `all` build rc 0; `check-shlib-symbols.sh` 16/16; `check-gen-docs.sh` OK; `check-offline-tests.sh` PASS (4 environment-exempt); canonical `gate-prefill-logits.sh` **0.000000 / 100.000 %**; host-expert prefill-logit point (Flash-Next GSQ-IQ3_XXS, `--lazy-mode on`, pins `MOE_EXPERT_HEATMAP=load,ROCBLAS_USE_HIPBLASLT=0`, exact-fallback A/B against all four switches off) **0.000000 / 100.000 %** (base PPL 2.8522; new base recorded with the current `--lazy-mode on` value because `mlockr` was retired at r581); full `gate-host-pool.sh` **61/61** (`ref 156 chars sha=83d058e8af9c`, pinlate KLD 0.000000 / 100.000 %); full `gate-moe-residency-repro.sh` PASS (claim 8/8 `86b796d314e3`, rows-host 4/4, pressure/trigger agree, `evictions=9173`, acceptance 0.68836); `gate-gather-mask.sh` **10/10** after the gate correction; `gate-fusion-alias-copy.sh` PASS; `gate-moe-promise.sh` `seq` PASS (`broken=0 repaired=0 stale=2256`) with the pre-existing intermittent `fault` abort reproduced on r598; `gate-mwr-exact.sh` PASS; `test-backend-ops -o MUL_MAT_ID` **1793/1793** and `-o MUL_MAT` **3268/3268**; coherence Qwen3.5-4B Q8_0 `111 chars sha=7e6229b260f6` (1 GPU and 3-GPU tensor); host-expert Qwen3.6-35B-A3B Q8_0 2-GPU layer and 3-GPU tensor `104 chars sha=6d3d7b1cc2e0` default == all-switches-off; MTP four-axis Protocol A on Qwen3.6-35B-A3B UD-Q4_K_M 1 GPU (`-n 3000`, `draft-mtp n3`) `none == draft-mtp` all axes (R `9416 9fb18591ceb1` acc 0.80227, P `5678 3a40aac83d3b` acc 0.75637, C `12771 f8763d74aa88` acc 0.88649, K `2173 b99f18798b64` acc 0.98148); `llama-batched-bench -npp 16 -ntg 32 -npl 1,4,8` on Qwen3.8-27B Q8_0 3-GPU tensor rc 0 (TG 31.85 / 131.23 / 237.75 t/s); cross-arch carrier builds of tree `26c88d9f` rc 0 on gfx1100 (`fingon`, `test-moe-cache-plan` PASS, coherence 9B `116 chars sha=0fcee4c7c9cb`) and gfx1151 (`halo`, `test-moe-cache-plan` PASS, coherence 4B `111 chars sha=7e6229b260f6`); `check-gpu-faults.sh --since "2026-12-22 15:24:25"` clean (full-journal check still flags the pre-existing 2026-12-20 23:16 fault).

**Performance A/B (2-GPU layer host-expert shape, `-b 2048 -ub 2048`).**  Qwen3.6-35B-A3B Q8_0, `-ncmoe 24 -lme 8`, arena 2048 MiB, `MOE_EXPERT_HEATMAP=load`, `ROCBLAS_USE_HIPBLASLT=0`: medium prose (`-c 8192 -n 128`, two interleaved rounds) default prompt 1934 / 2011 t/s, gen 29.7 / 33.4 t/s; all-switches-off 1863 / 1958 t/s, gen 32.9 / 34.0 t/s; r598 1943 / 1961 t/s, gen 33.5 / 33.9 t/s; one text `504 chars sha=a2cdef23588f`.  Long prefill (`prompts/long-context-70k.txt`, 58 691 tokens, `-c 65536 -n 32`): default prompt 2019.7 / 2018.8 t/s, gen 30.9 / 32.4 t/s; off 1990.3 t/s / 31.5 t/s; r598 1989.6 t/s / 32.3 t/s; one text `143 chars sha=82df396a1b72`; `-lv 4` census non-vacuous (`prefill_stage_used calls=2001, delegated_from_gather=2001`, `prefill_zero_copy_l1=on arena_copies_skipped=2001 zc_hits=2001 materialized=0`, `coalesced prefill reads parallel=on qd=8 ring=32 ... 7465.0 ms waiting for a ring buffer`).  3-GPU tensor split (same model/flags, prose, `-c 8192 -n 64`, two interleaved rounds): default 993.5 / 1333.9 t/s prompt, 42.7 / 47.4 t/s gen; off 1041.0 / 1316.3 t/s prompt, 42.4 / 47.5 t/s gen; one text `262 chars sha=e9db5cb8db0b` (the delegation requires `split_axis < 0`, so tensor-split tables stay on the legacy gather).  The contributor's Windows 11 / ROCm 10.0 arms remain theirs.

**Records.**  `DIAGNOSTIC.md` §1.2/§1.2.1 rows for the four switches; `CONTRIBUTORS.md` register rows for PRs #580/#585/#587 (`@zhq445078388`); `patches/README.md` 261222.033; `INVARIANTS.md` r599; archived campaigns `archive/work/pr-580-moe-prefill-span-parallel-r599/`, `archive/work/pr-585-moe-prefill-stage-used-zero-copy-l1-r599/`, `archive/work/pr-587-moe-prefill-gather-delegate-r599/` (each with `RESOLUTION.md`), and the stack review handover under `archive/work/pr-580-585-587-stack-review-r599/`; `wip/pr-580-585-587-stack/` removed (no stub), `wip/CAMPAIGNS.md` banner updated; `scripts/gate-gather-mask.sh` pins the legacy gather; `scripts/README.md` and `benchmarks/prefill-logit-methodology.md` host-expert example updated to the current `--lazy-mode on` (the `mlockr` value was retired at r581).  No TODO item created or changed.

## 261222.032 (r598) -- release actions: tag/push, GitHub Release assets, fork refresh, container images on radiance; PR #590 commented and closed

**Release.**  `release.json` records `v20-6a72ead81-r598` (base `6a72ead81`, 20 official + 1 temporary = 21 default blocks, tree `a84b920ef45063157dc4101fa6fb61a766ae144c`, derived tip `68863f0af`).  Release commit `c8b139d4` on `main` tagged annotated `v20-6a72ead81-r598` (tag object `150bdcd9ceae0ded9df782ee686130b6ae8d1921`) and pushed to `origin main` + tag.  The tag-triggered `Validate delivery set` (`51160940942`) and `Release patch set` (`51160940790`) workflows and the `main` push validate (`51160937020`) all succeeded; GitHub Release `v20-6a72ead81-r598` published `patches.tar.gz` (sha256 `8a144cd38179fd15c1493f87919152643f23f0e7995c43f91f65a5ec53289289`), `rdna-boosts-all.patch` (`d90a7c37b7cdc540da1cfe7ce8fdc6c4ea3b1fff543273e817fc8862cb30f089`), `release.json` (`f489e60ddf06b7e96c03ea293998775cfae54598e67d89c9bb96ca2881e0818e`) and `SHA256SUMS` (`c68a0ec8f73c29d7eab67158a8aedd6335d8aef7489f0338edbf8925d9702ee8`).

**Fork refresh.**  `scripts/fork-refresh.sh --build --gates --push --yes`: strict 21/21 apply at base `6a72ead81`, tree `a84b920ef45063157dc4101fa6fb61a766ae144c` match, applied tip `68863f0af` == `release.json.tip`, whole-set build rc 0, `check-shlib-symbols.sh` 16/16, coherence gate ran, prefill-logit gate PASS `0.000000 / 100.000 %` with GPU journal clean; force-with-lease push to `git@github.com:stew675/llama.cpp.git` at `68863f0afa60c3546c037448d8c2f96a7af4960a` (`gh api` reads the same); `~/llama.cpp` clean on `rdna-boosts` @ `68863f0af`.

**Containers (radiance worker).**  Triggered the worker watcher on `radiance`; it fetched tag `v20-6a72ead81-r598` and built/pushed the release images (started 14:24:18, pushed 14:29:48, log `/home/stew675/.cache/rdna-containers/build-v20-6a72ead81-r598.log`); its own post-push verification read all 6 tags present on digest `sha256:87fa9a14f411` and the module covering all 11 arches.  `scripts/build-containers.sh --verify-only` on the primary box read **0 missing, 0 stale, 0 module-coverage, 0 unverifiable, 6/6 present**, every moving tag on `sha256:87fa9a14f411`, and the published module covers all 11 image arches (`gfx1030 gfx1100 gfx1101 gfx1102 gfx1103 gfx1150 gfx1151 gfx1152 gfx1153 gfx1200 gfx1201`).  No full container build was run on the primary box.

**Cross-arch / final state.**  gfx1100 (`fingon`) and gfx1151 (`halo`) carrier trees at tree `a84b920ef45063157dc4101fa6fb61a766ae144c` built rc 0; coherence 4B `7e6229b260f6` on `halo` and 9B `0fcee4c7c9cb` on `fingon`; DFlash2/plain-DFlash single-device text identity and rate gains re-verified on both (gfx1100 Qwen3.8 + DFlash2 `101.0 -> 110.9 t/s`, gfx1151 Glimmer + DFlash2 `29.8 -> 30.7 t/s`).  PR #590 commented with the promotion/adaptation summary and closed.  Delivery tree clean after this record commit on `main` (tag remains on `c8b139d4`); `~/llama.cpp` on `rdna-boosts` @ `68863f0af`.

## 261222.031 (r598) -- PR #590 promoted: DFlash and DFlash2 cumulative-probability draft cuts (`LLAMA_DFLASH_P_CUM` / `LLAMA_DFLASH2_P_CUM`), default on except under a Meta tensor split; folded into block `0013`

**Assessment and decision.**  PR #590 (`@katalystnord`, resubmission of #575, archived at `archive/work/dflash-cum-cut-r593/`) adds a cumulative-probability cut to the plain DFlash and DFlash2 draft loops in `common/speculative.cpp` (+62 lines).  The contributor's corrected probability description (top-k-conditioned heuristic, DFlash2 sampling notice), default `0.3` with `=0` kill switch, interleaved arms, logs and `wip/CAMPAIGNS.md` row were all present and sound; I kept the code and wording and adapted the default scoping after finding one multi-device regression: on a Meta tensor split a **variable draft length re-plans the target graph every step** (`-lv 4` 3-GPU Qwen3.6 + plain DFlash: `graph reallocs 48/32` default vs `2/2` cut off), costing -15..-25 % on 2/3-GPU Qwen3.8 + DFlash2 and -42 % on 3-GPU Qwen3.6 + plain DFlash, while text stayed identical.  **Maintainer decision:** exclude only tensor splits, not all multi-card runs — helper checks the target model's meta device (`llama_model_get_device` + `ggml_backend_dev_is_meta`); default `0.3` on single device and `-sm layer`, default `0` on `-sm tensor` / `-sm relaxed-tensor`, explicit env still overrides.

**Change and patches.**  No block added, renumbered or retired.  Block `0013` gains `common_dflash_p_cum` and the two draft-loop cuts (plus the DFlash2 probabilistic-sampling notice) in `common/speculative.cpp`; patches and `rdna-boosts-all.patch` regenerated from chain `6a72ead81..e15418e1e`; `release.json` records `v20-6a72ead81-r598` (base `6a72ead81`, 20 official + 1 temporary = 21 default blocks, tree `a84b920ef45063157dc4101fa6fb61a766ae144c`, derived tip `68863f0af`).  `validate-set.sh` PASS (strict 21/21, tree match, rung 0 unexplained, closure 3 within ratchet 32, block syntax 63, hub churn 0, credit 0 debt, Windows portability/macro-brace/system-headers/paths/tree-hygiene clean); `check-credit.sh` PASS.

**Validation (Linux gfx1201 / ROCm 10.2 unless noted, tree `a84b920ef45063157dc4101fa6fb61a766ae144c`).**  Whole-set `all` build rc 0; `check-shlib-symbols.sh` 16/16; `check-gen-docs.sh` OK; `check-offline-tests.sh` PASS (4 environment-exempt); canonical `gate-prefill-logits.sh` **0.000000 / 100.000 %**; `gate-spec-purity.sh --no-probe --no-four-axis` PASS (q8_0/bf16 3-device tensor); coherence Qwen3.5-4B Q8_0 n24 `111 chars sha=7e6229b260f6` on 1 GPU and 3-GPU `-sm tensor` (and `halo`); `fingon` 9B `116 chars sha=0fcee4c7c9cb`.  Text purity: 1-GPU and 3-GPU `-sm tensor` `none == DFlash/DFlash2 off == default` at `n_max 7`; wide `n_max 15` moves text across verify widths as documented.  Throughput (interleaved, 4 prompts x 512 tokens, 1 GPU unless noted): Qwen3.8-27B + DFlash2 `n_max 7` **+5.2 %** mean; Qwen3.6-35B-A3B + DFlash2 **+2.2 %**; Qwen3.6-35B-A3B + plain DFlash **+10.6 %** at `n_max 7` / **+33 %** at `n_max 15` (mixed prompt); Glimmer 30B + DFlash2 `n_max 15` **+3.9 %** mean; 3-GPU `-sm layer` +0.5..+5.6 %; 3-GPU `-sm tensor` default == cut off (`102.9` vs `102.5 t/s` Qwen3.8 DFlash2; `183.0` vs `183.1 t/s` Qwen3.6 plain DFlash).  gfx1100 (`fingon`): Qwen3.8 + DFlash2 **+9.8..10.2 %**; Qwen3.6 + plain DFlash **+6.9 %** (n7) / **+55 %** (n15).  gfx1151 (`halo`): Glimmer + DFlash2 n7 **+3.0..3.4 %**; Qwen3.6 + plain DFlash **+15.6 %** / **+37.7 %** (Qwen3.6 MoE text moves across draft arms on `halo`, pre-existing host/width class).  MTP four-axis Protocol A on Qwen3.6-35B-A3B UD-Q4_K_M 3-GPU `-sm tensor` (`-n 3000`, `draft-mtp n3`): `none == draft-mtp` all axes (R `9006 de3917b3f897` acc 0.77951, P `5899 5ebbf4de141c` 0.76598, C `12865 34decbea5e17` 0.88875, K `2173 b99f18798b64` 0.98148); `llama-batched-bench -npp 16 -ntg 32 -npl 1,4,8` Qwen3.8-27B Q8_0 3-GPU tensor rc 0 (TG 31.85 / 138.17 / 223.69 t/s); cross-arch carrier builds of tree `a84b920e` rc 0 on `fingon`/`halo`; GPU journal clean.

**Records.**  `DIAGNOSTIC.md` §3 (`LLAMA_DFLASH_P_CUM` / `LLAMA_DFLASH2_P_CUM`), `ENVIRONMENT.md` §3 pointer; `CONTRIBUTORS.md` register row for `@katalystnord` (PR #590); `patches/README.md` 261222.031; `INVARIANTS.md` r598; `benchmarks/2026-12-22-pr590-dflash-cum-cut.md`; archived campaign `archive/work/dflash-cum-cut-r593/` (+ `RESOLUTION.md`); `release.json` `v20-6a72ead81-r598`.

## 261222.030 -- TODO #491 closed (maintainer confirmation): PR #589's `LLAMA_TEST_RS_EXACT_BAND=all` default answers the gfx1151 reference-band question

The maintainer confirmed closing `TODO.md` #491.  PR #589 shipped in `v20-6a72ead81-r597` with the same-width reference default `all` (no per-arch/per-weight-type band table), and the final tree's `test-recurrent-state-depth` reads PASS 0 on gfx1151 (`halo`, Qwen3.8-27B Q5_0), gfx1100 (`fingon`) and gfx1201 (default and deep `16,31,63`), so the gfx1151 `n_rs_seq=1..7, rollback=n_rs_seq` reference-band failures no longer exist.  The index row and detail section were removed from `TODO.md` (a closed item is this WORKLOG entry), and the current-state references in `INVARIANTS.md` r597 / `patches/README.md` 261222.028 / `archive/work/rs-depth-reference-r593/RESOLUTION.md` now record the closure.  Docs-only change; no delivery patch, `release.json` or tag changed.

## 261222.029 (r597) -- release actions: tag/push, GitHub Release assets, fork refresh, container images on radiance; PRs #589 + #576 commented and closed

**Release.**  `release.json` records `v20-6a72ead81-r597` (base `6a72ead81`, 20 official + 1 temporary = 21 default blocks, tree `eb8ae20d9c8f22cca5c2b41c119cdf35f778a198`, derived tip `05281540c`).  Release commit `07d0d1e5` on `main` tagged annotated `v20-6a72ead81-r597` (tag object `c263076e9d8d31f384ee592a4e646c36ebebc011`) and pushed to `origin main` + tag.  The tag-triggered `Validate delivery set` (`51143344514`) and `Release patch set` (`51143344140`) workflows, and the `main` push validate (`51143336410`), all succeeded.  GitHub Release `v20-6a72ead81-r597` published `patches.tar.gz` (sha256 `9064de78de3fa54413458a8a2094d645fe1e1654a255a627758248ebfdf728fe`), `rdna-boosts-all.patch` (`1985cdcb744ff7af8e2bcc1c787b72d8bf244c7c2b444b4e261ae72a1143d934`), `release.json` (`ea8dbd5b74d566cf8db573c2366dc6b6dfd5c2abffdb6d8282e6dfff05f075e4`) and `SHA256SUMS` (`9b2bc9647c6c3d39d81a8e5c2dbd6b85aa7601add0377d48868287cb4a4082b2`).

**Fork refresh.**  `scripts/fork-refresh.sh --build --gates --push --yes`: strict 21/21 apply at base `6a72ead81`, tree `eb8ae20d9c8f22cca5c2b41c119cdf35f778a198` match, applied tip `05281540c` == `release.json.tip`, whole-set build rc 0, `check-shlib-symbols.sh` 16/16, coherence gate ran, prefill-logit gate PASS `0.000000 / 100.000 %` (build `05281540c`) with GPU journal clean since 13:01; force-with-lease push to `git@github.com:stew675/llama.cpp.git` at `05281540c8394120c57bac78429f2654947456de` (`gh api` reads the same); `~/llama.cpp` clean on `rdna-boosts` @ `05281540c`.

**Containers (radiance worker).**  Triggered the worker watcher on `radiance`; it fetched tag `v20-6a72ead81-r597` and built/pushed the release images (started 13:02:01, pushed 13:09:34, log `/home/stew675/.cache/rdna-containers/build-v20-6a72ead81-r597.log`).  `scripts/build-containers.sh --verify-only` on the primary box read **0 missing, 0 stale, 0 module-coverage, 0 unverifiable, 6/6 present**, every moving tag on digest `sha256:7fb89a25eb4a8dbe599656d22e8a2acdca01b9be6ab3e7207242ebb38dc55838`, and the published module covers all 11 image arches (`gfx1030 gfx1100 gfx1101 gfx1102 gfx1103 gfx1150 gfx1151 gfx1152 gfx1153 gfx1200 gfx1201`).  No full container build was run on the primary box.

**Cross-arch / final state.**  gfx1100 (`fingon`) and gfx1151 (`halo`) carrier trees at tree `eb8ae20d9c8f22cca5c2b41c119cdf35f778a198` built rc 0; `test-recurrent-state-depth` default and deep `16,31,63` both PASS 0 on both (27B Q5_0); coherence `halo` 4B `111 chars sha=7e6229b260f6`, `fingon` 27B Q5_0 `109 chars sha=54e07e5a163c`; GPU journal clean since 12:30 (the full-journal check still flags the pre-existing 2026-12-20 23:16 fault, unrelated).  PRs #589 and #576 were commented with the promotion summaries and closed.  Delivery tree clean after this record commit on `main` (tag remains on `07d0d1e5`); `~/llama.cpp` on `rdna-boosts` @ `05281540c`.

## 261222.028 (r597) -- PRs #589 + #576 promoted: ngram-v2 drafter and opt-in deep replay rollback folded into existing blocks; test-reference fix included; NemoChonk cap ordering fixed

**Review and decisions.**  PR #589 (`@katalystnord`, test-only) and PR #576 (`@MrLordCat` rdna-lab D169 design/code, `@katalystnord` port) assessed on r596: `#589` + `0001`-`0004` apply cleanly, build, pass the default and deep `test-recurrent-state-depth` gates, and reproduce the zero-draft fix and `n_max 7` parity.  Maintainer decisions (2026-12-22): keep `LLAMA_NGRAM_V2_REPLAY` **opt-in default off** (may flip later), include `#589` in the same release, and use `register` credit rows for `@MrLordCat` and `@katalystnord`.  **Integration fixes/findings:** (1) the r591 NemoChonk `-sm tensor` hard cap ran before the replay raise, so a `--spec-type ngram-v2`-only run with `LLAMA_NGRAM_V2_REPLAY=1` lifted `n_rs_seq` 0 -> 63 and bypassed the 16-segment cap; the cap now runs after the raise (3 x gfx1201 NemoChonk UD-Q4_K_XL log: raised 0 -> 63, then `NemoChonk under tensor split: recurrent rollback window 63 -> 4`, final `n_rs_seq = 4`, rc 0).  (2) The replay depth request is made before the post-context MoE arena band clamp, so an active arena can over-provision the context depth while drafts are clamped (memory only; documented in `ENVIRONMENT.md` §3).  (3) `TODO.md` #491 is answered by #589's `all` default; closing it awaits the maintainer's confirmation (left OPEN).

**Change and patches.**  No block added/renumbered/retired.  #589: `tests/CMakeLists.txt` comment -> block `0000`; `tests/test-recurrent-state-depth.cpp` -> block `0016` (last toucher).  #576 by line ownership/closure: `0005` (`gated_delta_net.cu` comment); `0012` (`include/llama.h` `n_rs_seq_replay`, `llama-context.cpp` raise + post-raise NemoChonk cap, `llama-memory-recurrent.{cpp,h}` live-range state format + `llama_rs_replay_keep`, `delta-net-base.cpp`); `0014` (`common/common.h` enum/params, `common/speculative.cpp` ngram-v2 impl + n-gram clamp, `common/common.cpp` replay-depth request); `0016` (test file); `0017` (`common/arg.cpp` options + `docs/speculative.md`); `0019` (generated `tools/cli/README.md` + `tools/server/README.md`, last official `arg.cpp` block).  `patches/` + `rdna-boosts-all.patch` regenerated from chain `6a72ead81..22ed57be7`; `release.json` records `v20-6a72ead81-r597` (base `6a72ead81`, tree `eb8ae20d9c8f22cca5c2b41c119cdf35f778a198`, derived tip `05281540c`).  `validate-set.sh` PASS (strict 21/21, tree match, rung 0 unexplained / 6 new = 2 options + 4 envs, closure 3 within ratchet 32, block syntax 63, hub churn 0 for 2 code headers, credit 0 debt, Windows portability/macro-brace/system-headers/paths/tree-hygiene clean); `check-credit.sh` PASS (193 rows).

**Validation (Linux gfx1201 / ROCm 10.2, tree `eb8ae20d9c8f22cca5c2b41c119cdf35f778a198`).**  Whole-set `all` build rc 0; `check-shlib-symbols.sh` 16/16; `check-gen-docs.sh` OK; `check-offline-tests.sh` PASS (4 environment-exempt).  `test-recurrent-state-depth` default PASS 0 on gfx1201 and on gfx1100 (`fingon`) / gfx1151 (`halo`) (Qwen3.8-27B Q5_0); deep `LLAMA_TEST_RS_DEPTHS=16,31,63` (Phase E + Phase D state save/restore, 153.08..367.30 MiB) PASS 0 on all three.  Coherence Qwen3.5-4B Q8_0 n24 `111 chars sha=7e6229b260f6` on 1 GPU and 3-GPU tensor (and `halo`); `fingon` 27B Q5_0 n24 `109 chars sha=54e07e5a163c`.  ngram-v2 27B GSQ-RCO IQ3_S arms: zero-draft replay plain == on `992 chars sha=bc6850210532`; e0 n=512 plain `1736 sha=e98b3f0df888` == `--spec-ngram-v2-n-max 7` + replay on, default 63 replay off `1862 sha=0de29ba872ba` / replay on `1768 sha=78353036f255` (wide-verify near-tie trade), n=128 all arms == plain `616 sha=da65b2ebdcad`, `-lv 4` drafts fired (4 generated, 4 accepted).  Server `-np 1` logs `n_rs_seq raised from 0 to 63`; `-np 2` logs the ignored warning and keeps `n_rs_seq = 0`.  Canonical `gate-prefill-logits.sh` **0.000000 / 100.000 %**; `gate-state-pipe.sh` PASS; `gate-ckpt-reuse.sh` PASS; `gate-spec-purity.sh --no-probe --no-four-axis` PASS (q8_0/bf16 3-device tensor); `gate-moe-residency-repro.sh --quick --no-faults` PASS (claim 4/4 `86b796d314e3`, rows-host/pressure/trigger agree, `evictions=9235`, acceptance `0.68836`).  MTP four-axis Protocol A Qwen3.6-35B-A3B UD-Q4_K_M 3-GPU tensor (`-n 3000`, `draft-mtp n3`): `none == draft-mtp` all axes (R `9685 057b4fc0fc3b` acc 0.72718, P `5521 1dc620c6540b` 0.78487, C `12927 376929e0c778` 0.89248, K `2173 b99f18798b64` 0.98148); `llama-batched-bench -npl 1,4,8` rc 0 (TG 32.03 / 136.85 / 233.52 t/s).  Cross-arch carrier builds of tree `eb8ae20d9c8f22cca5c2b41c119cdf35f778a198` rc 0 on `fingon`/`halo`; GPU journal clean since 12:30 (the full-journal check still flags the pre-existing 2026-12-20 23:16 fault).

**Records.**  `ENVIRONMENT.md` §3 (`LLAMA_NGRAM_V2_REPLAY`), `DIAGNOSTIC.md` §3 (`LLAMA_NGRAM_V2_REANCHOR`/`TRACE`) and §9 (`LLAMA_TEST_RS_*`); `NOTICE` + `third_party/rdna-lab/`; `CONTRIBUTORS.md` rows for `@MrLordCat` and `@katalystnord`; `patches/README.md` 261222.028; `INVARIANTS.md` r597; `benchmarks/2026-12-22-pr576-ngram-v2-replay.md`; archived campaigns `archive/work/ngram-v2-replay-r593/` and `archive/work/rs-depth-reference-r593/`; `wip/CAMPAIGNS.md` banner; `release.json` `v20-6a72ead81-r597`.

## 261222.027 (r596) -- release actions: tag/push, GitHub Release assets, fork refresh, container images on radiance; PRs #579 + #584 commented

**Release.**  `release.json` records `v20-6a72ead81-r596` (base `6a72ead81`, 20 official + 1 temporary = 21 default blocks, tree `8bc179090863b24c9587c5b43caec30d347f0ad6`, derived tip `582a894aa`).  Release commit `4abfbcae0` on `main` tagged annotated `v20-6a72ead81-r596` (tag object `6fcac001c8a06780bc68d31313b978d72dabca7a`) and pushed to `origin main` + tag.  The tag-triggered `Validate delivery set` and `Release patch set` workflows both succeeded (`51119514411` main, `51119516822` tag validate, `51119516951` release); GitHub Release `v20-6a72ead81-r596` published `patches.tar.gz` (sha256 `690a2b2ae78e0d2e04f69b63febbec19990e1096063eaf7ee7a8eb63a5116587`), `rdna-boosts-all.patch` (`07a7f3c4e5f0db4e84cc50132b7ca86a7d02f719a5aa33f2d55501e014d74f99`), `release.json` (`cdbc90217e3b27fa4c4913ce7e1ded497565f353086a0e0a616e73c306aef1fe`) and `SHA256SUMS` (`4b6dcac3c669defa6ec5f84e8aab307d47d6b74c05789a26b7436a65cbc3b7b3`).

**Fork refresh.**  `scripts/fork-refresh.sh --build --gates --push --yes`: strict 21/21 apply at base `6a72ead81`, tree `8bc179090863b24c9587c5b43caec30d347f0ad6` match, applied tip `582a894aa` == `release.json.tip`, whole-set build rc 0, `check-shlib-symbols.sh` 16/16, coherence gate ran, prefill-logit gate PASS `0.000000 / 100.000 %` (build `582a894aa`) with GPU journal clean; force-with-lease push to `git@github.com:stew675/llama.cpp.git` at `582a894aae68a95812170ed2aab7032adde441a9` (`gh api` reads the same); `~/llama.cpp` left clean on `rdna-boosts` @ `582a894aa`.

**Containers (radiance worker).**  Triggered the worker watcher on `radiance`; it fetched tag `v20-6a72ead81-r596` and built/pushed the release images (started 11:12:34, pushed 11:18:29, build log `/home/stew675/.cache/rdna-containers/build-v20-6a72ead81-r596.log`).  `scripts/build-containers.sh --verify-only` on the primary box read **0 missing, 0 stale, 0 module-coverage, 0 unverifiable, 6/6 present**, every moving tag on digest `sha256:4963a184ed97` (`5550283e1084397039c0c9f87249c9a4caa6b79af0cff6088c23e864c2414d75`), and the published module covers all 11 image arches (`gfx1030 gfx1100 gfx1101 gfx1102 gfx1103 gfx1150 gfx1151 gfx1152 gfx1153 gfx1200 gfx1201`).  No full container build was run on the primary box.

**Cross-arch / final state.**  gfx1100 (`fingon`) and gfx1151 (`halo`) carrier trees at tree `8bc179090863b24c9587c5b43caec30d347f0ad6` built rc 0 with `test-moe-cache-plan` PASS and coherence (`fingon` 9B `0fcee4c7c9cb`, `halo` 4B `7e6229b260f6`); primary GPU journal clean since 10:20.  PRs #579 and #584 were commented with the promotion summaries.  Delivery tree clean after this record commit on `main` (tag remains on `4abfbcae0`); `~/llama.cpp` on `rdna-boosts` @ `582a894aa`.

## 261222.026 (r596) -- PRs #579 + #584 promoted: sub-mirror device-remap fast path default ON and DEDUP wired into the devremap lag-replay/repair loops; folded into blocks 0008 + 0012

**Review and decisions.**  PR #579 (`@zhq445078388`, `yikuaier <445078388@qq.com>`) adds `GGML_MOE_DEVREMAP_SUBMIRROR` (default `1`, kill switch `=0`) to extend `GGML_MOE_DEVREMAP` to sub-mirror MoE tables for single-block decode/verify (`n_used * n_tok <= 256`, `t.slots >= n_used * n_tok`).  Default-ON follows the default-on policy: the contributor's Windows 11 WDDM arms are +31.05 % no-MTP / +7.02 % MTP with bit-exact greedy text and 0 timeouts, and it is inert on delivery mirror tables (`table_cold_ok || dr_pool_ok`).  **Scope correction:** it is not Windows-WDDM-only.  Only the WDDM comm flush and per-ms `hipStreamQuery` re-kick are `_WIN32`-guarded; on Linux a partial host pool (`Qwen3.6-35B-A3B Q8_0 -ncmoe 24 -lme 8`) reaches the path and the `-lv 4` teardown reads `device remap sub-mirror: submirror_hits=3902 submirror_repairs=847 submirror_fallbacks=0 (hit=82.16%, sync_free=100.00%, timeouts=0, enabled=1)`.  PR #584's summary named only the +11/-2 patch (`0002`), but the PR carries **two** patches: `0001` adds the pointer+length `moe_cache_dedup_ids` overload and wires `MOE_EXPERT_CACHE_DEDUP` into `devremap_prep_locked`'s lag replay, `0002` wires it into `devremap_submirror_miss_repair_locked`; both shipped (0002 depends on 0001's overload).  DEDUP stays opt-in default `0`, no new env variable; raw heat/decay/remap-output indexing is unchanged, so outputs are bit-identical.  No block created, renumbered or retired: block `0008` carries the kernel/flags/fields/submirror predicate/miss-repair/telemetry + `plan.h` overload hunks; block `0012` carries the 0012-owned host-pool `gen` increments, `devremap_prep_locked` map/lag-replay, `moe_cache_remap_dev` batch/submirror launch and the #584 dedup hunks; block `0016` only replayed its `dr_last_ids` field hunk context above the new 0008 fields.  The contributor's Windows-only arms are documented as their evidence, not claimed as run here.

**Change and patches.**  `patches/` regenerated with `scripts/make-patches.sh /home/stew675/promo-chain 6a72ead81 582a894aa`; `scripts/make-release.sh --release v20-6a72ead81-r596` derived tip `582a894aa` and tree `8bc179090863b24c9587c5b43caec30d347f0ad6`.  `validate-set.sh` PASS (strict 21/21, tree match, rung 0 unexplained / 4 new = 3 defines + `GGML_MOE_DEVREMAP_SUBMIRROR`, closure 3 within ratchet 32, syntax 63, hub churn 0, credit 0 debt, Windows portability/macro-brace/system-headers/paths/tree-hygiene clean); `check-block-closure.py` 3 (baseline unchanged); `check-rung-file-sets.py --old v20-6a72ead81-r595` 0 unexplained / 4 new.

**Validation (Linux gfx1201 / ROCm 10.2, tree `8bc179090863b24c9587c5b43caec30d347f0ad6`, derived tip `582a894aa`).**  Whole-set `all` build rc 0; `test-moe-cache-plan` 19/19 Release (`-DNDEBUG`); `test-backend-ops -o MUL_MAT_ID` 1793/1793 under `ROCm0`; `MOE_EXPERT_CACHE_SELFTEST=1 test-backend-ops -o ADD` 180/180; `check-shlib-symbols.sh` 16/16; `check-gen-docs.sh` OK; `check-credit.sh` PASS; coherence Qwen3.5-4B Q8_0 `111 chars sha=7e6229b260f6` on 1 GPU and 3-GPU `-sm tensor`; MoE host-expert coherence Qwen3.6-35B-A3B Q8_0 (`-ncmoe 24 -lme 8`, 1 GPU `-sm layer` and 3 GPU `-sm tensor`) `271 chars sha=8d733a56c740` across default / `GGML_MOE_DEVREMAP_SUBMIRROR=0` / `MOE_EXPERT_CACHE_DEDUP=1`, with `DEDUP=1` census `decode_dedup=on (raw=46296 uniq=42213 skipped=8.8%)`; canonical `gate-prefill-logits.sh` **0.000000 / 100.000 %**; full `gate-host-pool.sh` **61/61** (`ref 156 chars sha=83d058e8af9c`, pinlate KLD 0.000000 / 100.000 %); full `gate-moe-residency-repro.sh` PASS (claim 8/8 `86b796d314e3`, rows-host 4/4, pressure/trigger agree, `evictions=9230`, acceptance `0.68836`); `gate-gather-mask.sh` **10/10**; `gate-fusion-alias-copy.sh` PASS; `gate-moe-promise.sh` **seq arm PASS** (`broken=0 repaired=0 stale=2256`) while its `fault` arm aborts in the pre-existing shared-bounce/capture path — reproduced identically on the r595 tree `6447e2998` (and with `SUBMIRROR=0`) and therefore not caused by r596, reported as a pre-existing finding; MTP four-axis Protocol A on Qwen3.6-35B-A3B UD-Q4_K_M 1 GPU (`-n 3000`, `draft-mtp n3`) `none == draft-mtp` all axes: R `9416 chars 9fb18591ceb1` (acc 0.80227, 1.87x), P `5678 chars 3a40aac83d3b` (0.75637, 1.75x), C `12771 chars f8763d74aa88` (0.88649, 2.00x), K `2173 chars b99f18798b64` (0.98148, 2.15x); `llama-batched-bench -npp 16 -ntg 32 -npl 1,4,8` on Qwen3.8-27B Q8_0 `q8_0` KV rc 0 (TG 19.07 / 71.39 / 130.00 t/s); cross-arch carrier builds of tree `8bc17909` rc 0 on gfx1100 (`fingon`) and gfx1151 (`halo`) with `test-moe-cache-plan` PASS and coherence `fingon` 9B `116 chars sha=0fcee4c7c9cb` / `halo` 4B `111 chars sha=7e6229b260f6`; GPU journal clean since 10:20.

**Records.**  `DIAGNOSTIC.md` §1.2 (`GGML_MOE_DEVREMAP_SUBMIRROR` row; `MOE_EXPERT_CACHE_DEDUP` updated for the devremap loops); `ENVIRONMENT.md` §1.2 (`MOE_EXPERT_CACHE_DEDUP` updated); `patches/README.md` 261222.026 amendment; `CONTRIBUTORS.md` register row for @zhq445078388 covering PRs #579 + #584; `INVARIANTS.md` r596; `benchmarks/2026-12-22-pr579-584-submirror-devremap.md`; archived campaigns `archive/work/moe-submirror-devremap-fastpath-r576/` and `archive/work/moe-submirror-decode-dedup-synergy-r578/`; `wip/CAMPAIGNS.md` banners (no stub created/removed); `release.json` records `v20-6a72ead81-r596` (base `6a72ead81`, tree `8bc179090863b24c9587c5b43caec30d347f0ad6`, derived tip `582a894aa`).

## 261222.025 (r595) -- release actions: tag/push, GitHub Release assets, fork refresh, container images on radiance; PR #602 commented

**Release.**  `release.json` records `v20-6a72ead81-r595` (base `6a72ead81`, 20 official + 1 temporary = 21 default blocks, tree `3f87478df95b8fa1e4265e3eb6f436e7264d0300`, derived tip `6447e2998`).  Release commit `f1a3e5a3` on `main` tagged annotated `v20-6a72ead81-r595` (tag object `04b474c4`) and pushed to `origin main` + tag.  The tag-triggered `Validate delivery set` and `Release patch set` workflows both succeeded (`51106160042` on main, `51106164496`/`51106164582` on the tag); GitHub Release `v20-6a72ead81-r595` published `patches.tar.gz` (sha256 `5f7813fb40f52653399bfea15db740fb23be1ab13e5f4e6f684cb65900cbd13b`), `rdna-boosts-all.patch` (`f4f9c34d9aefda68ebfe89df628c095cc6bc7524913f61c8ead8d925b9b5e0c6`), `release.json` (`2fab4c8427d4cea9dce044f80be869c03ceaf647cf6930e1fb83a3e861ce9ed3`) and `SHA256SUMS` (`ef6d45a4aa2df22d1155958a1f47290a3885b2d4155f7dc6c6b257fab1ec3b66`).

**Fork refresh.**  `scripts/fork-refresh.sh --build --gates --push --yes`: strict 21/21 apply at base `6a72ead81`, tree `3f87478df95b8fa1e4265e3eb6f436e7264d0300` match, applied tip `6447e2998` == `release.json.tip`, whole-set build rc 0, `check-shlib-symbols.sh` 16/16, coherence gate ran, prefill-logit gate PASS `0.000000 / 100.000 %` (build `6447e2998`) with GPU journal clean; force-with-lease push to `git@github.com:stew675/llama.cpp.git` at `6447e29982630499502115dcbd9c6bc3d7ad1b9c` (`gh api` reads the same); `~/llama.cpp` left clean on `rdna-boosts` @ `6447e2998`.

**Containers (radiance worker).**  Triggered the worker watcher on `radiance`; it fetched tag `v20-6a72ead81-r595` and built/pushed the release images (started 10:13:37, pushed 10:19:18, build log `/home/stew675/.cache/rdna-containers/build-v20-6a72ead81-r595.log`).  `scripts/build-containers.sh --verify-only` on the primary box read **0 missing, 0 stale, 0 module-coverage, 0 unverifiable, 6/6 present**, every moving tag on digest `8c43c97b5a94`, and the published module covers all 11 image arches (`gfx1030 gfx1100 gfx1101 gfx1102 gfx1103 gfx1150 gfx1151 gfx1152 gfx1153 gfx1200 gfx1201`).  No full container build was run on the primary box.

**Cross-arch / final state.**  gfx1100 (`fingon`) and gfx1151 (`halo`) carrier trees at tree `3f87478df95b8fa1e4265e3eb6f436e7264d0300` built rc 0 with `test-moe-cache-plan` PASS and coherence (`fingon` 9B `0fcee4c7c9cb`, `halo` 4B `7e6229b260f6`); GPU journal clean since 09:39.  PR #602 was commented with the promotion summary.  Delivery tree clean after this record commit on `main` (tag remains on `f1a3e5a3`); `~/llama.cpp` on `rdna-boosts` @ `6447e2998` (tree `3f87478df95b8fa1e4265e3eb6f436e7264d0300`).

## 261222.024 (r595) -- PR #602 promoted: L1 marginal-mass MoE slot sizing default ON, eager decode routing-ID dedup opt-in; folded into blocks 0008 + 0012

**What changed (delivery patches + docs + release metadata).**  Promoted contributor PR #602 (`@zhq445078388`, campaign `wip/moe-l1-marginal-sizing-and-decode-dedup-r589/`) into the existing layers by line ownership: block `0008` gains `ggml/src/ggml-cuda/moe-expert-cache-plan.h`, `tests/test-moe-cache-plan.cpp`, the `tests/CMakeLists.txt` entry and 12 `moe-expert-cache.cu` hunks (initial sizing, shadow state, settle/re-arm helpers, report census); block `0012` gains the 6 `moe-expert-cache.cu` hunks whose context is block-0012-owned (`parse_env`, `settle_decide_locked`, `moe_cache_rearm`, `moe_cache_update_host`).  No block added, renumbered or retired.  The promoted defaults: **`MOE_EXPERT_CACHE_SIZING` default ON** (`moe_cache_sizing_default = true`; kill switch `=0` restores uniform), **`MOE_EXPERT_CACHE_DEDUP` opt-in default `0`** (Linux neutral where devremap serves most tables; Windows eager shape skips ~36 %; `devremap_prep_locked` wiring remains follow-up #584).  Includes the re-arm shortfall fix under `ggml_cuda_slab_enabled()` that scales all stood-down layer targets to the post-drop budget, preserving the r586 Windows heat-map persistence and `MOE_EXPERT_SEED=eager` default.  The WIP campaign moved to `archive/work/moe-l1-marginal-sizing-and-decode-dedup-r589/` (no stub) and its `wip/CAMPAIGNS.md` row was removed.

**Records.**  `DIAGNOSTIC.md` §1.2 has the `MOE_EXPERT_CACHE_SIZING` kill-switch row and the `MOE_EXPERT_CACHE_DEDUP` pointer; `ENVIRONMENT.md` §1.2 has the `MOE_EXPERT_CACHE_SLOTS` note and the `MOE_EXPERT_CACHE_DEDUP` opt-in row; `patches/README.md` 261222.024 amendment; `CONTRIBUTORS.md` row for `@zhq445078388` (`register`, PR #602); `INVARIANTS.md` r595; `release.json` records `v20-6a72ead81-r595` (base `6a72ead81`, tree `3f87478df95b8fa1e4265e3eb6f436e7264d0300`, derived tip `6447e2998`).

**Validation (Linux gfx1201 / ROCm 10.2, tree `3f87478df95b8fa1e4265e3eb6f436e7264d0300`).**  `validate-set.sh` PASS (strict 21/21, tree match, rung 0 unexplained / 1 new, closure 3 within ratchet 32, syntax 63, hub churn 0, credit 0 debt, Windows portability/macro-brace/system-headers/paths/tree-hygiene clean); whole-set `all` build rc 0; `test-moe-cache-plan` 19/19 Release (`-DNDEBUG`); `check-shlib-symbols.sh` 16/16; `check-gen-docs.sh` OK; coherence Qwen3.5-4B Q8_0 `111 chars sha=7e6229b260f6` on 1 GPU and 3-GPU `-sm tensor`; MoE coherence Qwen3.6-35B-A3B Q8_0 (`-ncmoe 24 -lme 8`, 1 GPU `-sm layer` and 3-GPU `-sm tensor`) `323 chars sha=6936fdf8f74d` across default / `SIZING=0` / `DEDUP=1`; canonical `gate-prefill-logits.sh` **0.000000 / 100.000 %**; full `gate-host-pool.sh` **61/61** (`ref 156 chars sha=83d058e8af9c`, pinlate KLD 0.000000 / 100.000 %, GPU journal clean); full `gate-moe-residency-repro.sh` PASS (claim 8/8 `86b796d314e3`, rows-host 4/4, pressure/trigger agree, `evictions=9067`, acceptance `0.68836`, GPU journal clean); MTP four-axis Protocol A on Qwen3.6-35B-A3B UD-Q4_K_M 1 GPU (`-n 3000`, `draft-mtp n3`) `none == draft-mtp` all axes: R `8701 chars 53d9ec81af61` (acc 0.71774, 1.71x), P `6013 chars e55df13b4a87` (0.77441, 1.78x), C `12785 chars b814b5809b16` (0.86998, 1.97x), K `2167 chars 5ebd156073f6` (0.99462, 2.16x); `llama-batched-bench -npp 16 -ntg 32 -npl 1,4,8` on Qwen3.8-27B Q8_0 `q8_0` KV rc 0 (TG 18.95 / 71.57 / 129.78 t/s); cross-arch carrier builds of tree `3f87478...` rc 0 on gfx1100 (`fingon`) and gfx1151 (`halo`) with `test-moe-cache-plan` PASS and coherence `fingon` 9B `116 chars sha=0fcee4c7c9cb` / `halo` 4B `111 chars sha=7e6229b260f6`; GPU journal clean since 09:39.  Gate-evidence rows recorded for the tree.

## 261222.023 -- PR #602 promotion handover recorded (fresh session)

Wrote `wip/moe-l1-marginal-sizing-and-decode-dedup-r589/HANDOVER.md` with the current WIP state (patch SHA
`93a17adc...`, re-arm shortfall fix `736a326f`), validation already completed, the remaining promotion steps
(block fold likely `0012`, default decisions for SIZING/DEDUP, delivery docs/credit/records, full release gate
ladder, release/fork/container steps), and quick-resume state. No delivery patch, block, release.json or tag
changed; repo clean on `main` @ `736a326f`; `~/llama.cpp` restored clean on `rdna-boosts` @ `50d9d8055`.

## 261222.022 -- PR #602 follow-up: cold-read regression root-caused to re-arm starvation and fixed in the WIP patch

**Root cause (gfx1201 / ROCm 10.2, 1x R9700, Flash-Next GSQ-RCO-IQ3_S, `-cmoe -lme auto -c 8192 -b/-ub 1024`, `draft-mtp n4`, `MOE_EXPERT_HEATMAP=load`).** The prefill -> decode drop hands the slab arena back smaller than the sizing budget (`~92-93%` of the requested bytes). `moe_cache_rearm()` re-armed stood-down layers one at a time in layer order, so the last layer absorbed the whole deficit: uniform sizing collapsed layer 47 from `235` to `74` slots, and `MOE_EXPERT_CACHE_SIZING=1` (which gives earlier layers more slots) collapsed it from `192` to `4` slots. Layer 47's 98% collapse raised `colds` 3427 -> 5503 and `cold-reads` 2372 -> 4538 MiB, which was the measured `-1.3%` TG regression (ablation: with `GGML_MOE_DEVREMAP=0` it is the same; not a devremap or DEDUP artifact).

**Fix (WIP patch only).** In `moe_cache_rearm()`, when the slab is enabled, compute the actual post-drop budget per device (`ggml_cuda_slab_arena_total(d) - g_size_hold[d]` minus bytes of intact tables whose layer is not being re-armed) and scale every stood-down layer's target by `min(1, available/requested)` before allocating.  Non-slab (Windows default) paths are untouched.  With the fix both runs have `arena alloc failures=0`, no `re-armed uniformly` shortfall, and identical greedy text (`508 chars sha=eb2d066d918d`).  Mirrored 2x2 ABBA: MTP `0/0` TG 51.18, `1/0` 52.12 (+1.8%), `1/1` 51.52 (noisy), `0/1` 51.10; PP +0.2..0.4%; no-MTP `0/0` TG 32.90, `1/0` 33.29 (+1.2%), `1/1` 33.36 (+1.4%).  The uniform baseline also improves (colds 3699 -> 2700, TG 50.96 -> 51.13) because re-arm no longer starves layer 47.  WIP patch updated (`sha256 93a17adc...`); WIP README/CAMPAIGNS updated.  Still opt-in `0` in WIP; no delivery patch/block/release changed.  `~/llama.cpp` restored to `rdna-boosts` @ `50d9d8055`.

## 261222.021 -- PR #602 merged as a collaborative WIP campaign (L1 marginal sizing + eager decode dedup): Linux validation pass, no delivery change

**What changed.** Reopened contributor PR #602 (the contributor had closed it after the prior review), pushed review fixes to the PR branch, and merged it as the `wip/moe-l1-marginal-sizing-and-decode-dedup-r589/` campaign on `main` (merge `cbfe5e90`; contributor commit `033c0bc8`, merge-base update `8e7f82b9`, fixup `d1c608aa`). The WIP patch is re-cut against r594 (`sha256 a5307f8c881adcfa554deeb09bd5d99a5b398a69f94efd8c3e0bb0f7deaed93c`): checks use a Release-active `CHECK()` macro (not `assert()`), `moe_cache_forget_all()` resets the new dedup/sizing census state, a no-op greedy plan returns `applied=false`, and the switch documentation lives in the WIP README only (top-level `DIAGNOSTIC.md` / `ENVIRONMENT.md` restored to the shipped text). Added the `wip/CAMPAIGNS.md` row. Windows functionality (the r586 heat-map persistence and the contributor's Windows 11 + R9700 evidence) is preserved unchanged. **No delivery patch, block, `release.json` or release tag changed.**

**Maintainer Linux validation (r594 tree, gfx1201 / ROCm 10.2, temp build off `50d9d8055`).** `test-moe-cache-plan` 19/19 with `-DNDEBUG`; `check-windows-portability`, `check-macro-brace-init` and `check-system-headers` clean on the added lines; same-seed MoE coherence Qwen3.6-35B-A3B Q8_0 (1 GPU `-sm layer`, 3 GPU `-sm tensor`, switches off/on) one text `d0b51bbdaadb` (1010 chars); `gate-prefill-logits.sh` PASS 0.000000 / 100.000 %; `gate-host-pool.sh --no-faults` 57/57; `gate-moe-residency-repro.sh --quick --no-faults` PASS (4/4 claim `86b796d314e3`, rows-host/pressure/trigger agree). Shape matrix on Flash-Next GSQ-RCO-IQ3_S (1x R9700, `ROCBLAS_USE_HIPBLASLT=0`, `MOE_EXPERT_HEATMAP=load`): no-MTP (`-c 32768 -b/-ub 2048`, n=64, mirrored) PP +0.4%, TG +0.8% (`SIZING=1/0`) / +1.3% (`1/1`), text identical; draft-mtp (`-c 8192 -b/-ub 1024`, n4, n=128, 2 reps/arm ABBA) PP +0.7%/0.9%, TG -0.8% (`1/0`) / -1.1% (`1/1`), cold-reads 2375 -> 4538 MiB (the marginal plan lowers fills but raises colds on this shape), text and acceptance `0.58278` identical. `DEDUP` is neutral on Linux: `device remap` serves most tables and only ~9% of eager IDs are skipped. **Disposition:** both switches stay opt-in `0` in WIP; no promotion (the Linux MTP shape loses small TG; a platform/shape default policy or the cold-read regression needs a maintainer decision), nothing in `patches/`, no TODO filed.

**Records:** `wip/CAMPAIGNS.md`, `wip/moe-l1-marginal-sizing-and-decode-dedup-r589/README.md`, `WORKLOG.md`; PR #602 updated with the fix commits and merged; `~/llama.cpp` restored to clean `rdna-boosts` @ `50d9d8055` and rebuilt.

## 261222.020 (r594) -- release actions: tag/push, GitHub Release assets, fork refresh; containers owed on radiance

**Release.**  `release.json` records `v20-6a72ead81-r594` (base `6a72ead81`, 20 official + 1 temporary = 21
default blocks, tree `214c8860def24c9cecad7f71194b4ddc725faa3b`, derived tip `50d9d8055`).  Release commit
`561bbae0` on `main` tagged annotated `v20-6a72ead81-r594` and pushed to `origin main` and the tag; the tag-triggered
GitHub Release published `patches.tar.gz` (sha256 `174c171db6b2abe301ea1ea5e29c77b3af9dab339e97ab2f67d7f4c2ccfd002b`),
`rdna-boosts-all.patch` (`5527e80df7827836e57df66582d1c4f998c46d65b1afbf3822e586b9e9e028a1`), `release.json`
(`12df134afbb6820780351322827ca2efaa833d826056f2ed1989935063f1a9bb`) and `SHA256SUMS`
(`4dd6a3fa12fdc23e1535777186f2f81e71caa4bacc2391a31b5ef9e7942ec1da`).  The `Release patch set` workflow succeeded
(`51082523139`); the two `Validate delivery set` pushes (`51082519695`, `51082523317`) were in progress at record
time.

**Validation.**  `scripts/validate-set.sh` PASS on the release tree: strict 21/21 apply, applied tree
`214c8860def24c9cecad7f71194b4ddc725faa3b` match, 0 unexplained rung changes / 2 new files (`mm-small-k.cu`,
`mm-small-k.cuh`), closure 3 within ratchet 32, block syntax 63, hub header churn 0, credit 0 debt, Windows
portability/paths/macro-brace/tree hygiene clean.  Whole-set `all` build rc 0; `check-shlib-symbols.sh` 16/16;
coherence Qwen3.5-4B Q8_0 `111 chars sha=7e6229b260f6`; canonical `gate-prefill-logits.sh` **0.000017 / 99.922 %**,
GPU journal clean.  Issue #605 read/mix/write test file at N = 6291456 under `ROCBLAS_USE_HIPBLASLT=0`: 3/3 OK
(pre-fix BF16 mix case failed NMSE 2.00068); `test-backend-ops test -o MUL_MAT -b ROCm0` under the same pin
3267/3268 (the one failure is the pre-existing wide f16 K=32 case outside small-K, passing with `=1`).

**Fork refresh.**  `scripts/fork-refresh.sh --build --gates --push --yes`: strict 21/21 apply at base `6a72ead81`,
tree `214c8860def24c9cecad7f71194b4ddc725faa3b` match, applied tip `50d9d8055` == `release.json.tip`, whole-set
build rc 0, shared-library symbol check 16/16, coherence gate ran, prefill-logit gate PASS `0.000017 / 99.922 %`
(build `50d9d8055`) with GPU journal clean; force-with-lease push to `git@github.com:stew675/llama.cpp.git` at
`50d9d805577cc2fd16c0350180be8a84ddf65769` (`gh api` reads the same); `~/llama.cpp` left clean on `rdna-boosts` @
`50d9d8055`.

**Containers (owed on radiance).**  `scripts/build-containers.sh --verify-only` after the tag read **3 missing, 0
stale, 0 module-coverage, 0 unverifiable, 3/6 present**: the two r594 tags are absent and the three moving tags still
carry digest `1948dea7a214`.  The radiance worker watcher was mid-build of r593 (started 07:30 CST) with r594 queued;
per the maintainer's instruction this release does not wait for it.  Re-run `--verify-only` once radiance catches up
and confirm all 6 tags resolve and the module covers the 11 arches.  No full container build was run on the primary
box.

**Final state.**  Delivery tree clean after this record commit on `main` (tag remains on `561bbae0`); `~/llama.cpp`
on `rdna-boosts` @ `50d9d8055` (tree `214c8860def24c9cecad7f71194b4ddc725faa3b`).

## 261222.019 (r594) -- issue #605: upstream small-K mul_mat path ported into block 0003, covering NemoChonk's BF16 mix at large ubatch with hipBLASLt off

**What changed (delivery patch: block `0003` amended; no new block, no renumbering; records/docs).**  Ported
upstream PR #35314 (`223a76a1`, `mm-small-k.cu`/`mm-small-k.cuh`) into the existing dispatch layer block `0003`,
beside the r591 tiny-K F32 arm: the new kernel takes 2-D `MUL_MAT` products with F32/F16/BF16 weights, K <= 8, at
most 16 rows in `src0`, F32 activations/output and contiguous K (strided rows/columns allowed), one thread per output
column.  `mm.cu` includes `mm-small-k.cuh` and calls the path after `ggml_cuda_mul_mat_tiny_k()` and before
`ggml_cuda_mul_mat_cublas()`, under `GGML_CUDA_TINY_K_MM == 1` (`=0` restores cuBLAS for both paths; `=2` remains
the tiny-K F32 bit-verify arm).  `tests/test-backend-ops/gemm.cpp` gains the upstream eval matrix (K in {1,2,3,5,8},
M in {1,3,16}, F32/F16/BF16, limits, strided view, weight scales), the issue #605 read/mix/write regression cases at
N = 6291456 and the NemoChonk perf shapes.

**Reproduction (issue #605, gfx1201 / ROCm 10.2).**  The report's exact 2048-token `hc_read` op (`F32 K=3 M=1
N=6291456`) already passed on r593 through the r591 tiny-K F32 arm, but the BF16 mix shape
(`hc_mix`, `BF16 K=3 M=3 N=6291456`, the weight type used in some quants) fell through to `cublasSgemm`: with
`ROCBLAS_USE_HIPBLASLT=0` it failed `test-backend-ops --test-file` at **NMSE 2.00068 > 0.0005** (the same shape
passed with `ROCBLAS_USE_HIPBLASLT=1`).  That is ROCm/rocm-libraries#14983 (wide gfx12 GEMMs past 65536 workgroups
leave output unwritten and still return success); at 2048 tokens N = 3072*2048 = 6291456.

**Verified (tree `214c8860def24c9cecad7f71194b4ddc725faa3b`, derived tip `50d9d8055`).**  With
`HIP_VISIBLE_DEVICES=0 ROCBLAS_USE_HIPBLASLT=0 LLAMA_TEST_SEED=12345` the issue read/mix/write test file passes
**3/3 OK** (the pre-fix mix case fails as above); `test-backend-ops test -o MUL_MAT -b ROCm0` reads **3267/3268**
(the one failure is the pre-existing wide f16 `m=16 n=2105344 k=32` case, outside small-K and passing with
`ROCBLAS_USE_HIPBLASLT=1`); whole-set `all` build rc 0; `validate-set.sh` PASS (strict 21/21, tree match, rung
reconciliation 0 unexplained / 2 new = the two new files, closure 3 within ratchet 32, block syntax 63, hub-header
churn 0, credit OK); `check-shlib-symbols.sh` 16/16; coherence Qwen3.5-4B Q8_0 `111 chars sha=7e6229b260f6`;
canonical `gate-prefill-logits.sh` **0.000017 / 99.922 %**; GPU journal clean.

**Placement and records.**  Block `0003` only (`mm.cu`, new `mm-small-k.{cu,cuh}`, `tests/test-backend-ops/gemm.cpp`);
no block added or renumbered; no new env knob (`GGML_CUDA_TINY_K_MM` now covers both paths, `DIAGNOSTIC.md` §64
updated).  `patches/README.md` 261222.019; `CONTRIBUTORS.md` rows for upstream @KI3P (Aman Gupta co-author) and issue
#605 reporter @DanoPTT; `INVARIANTS.md` r594; `benchmarks/2026-12-22-issue-605-small-k.md`; block `0003` commit
message r594 paragraph.  `release.json` records `v20-6a72ead81-r594` (base `6a72ead81`, 20 official + 1 temporary =
21 default blocks, tree `214c8860def24c9cecad7f71194b4ddc725faa3b`, derived tip `50d9d8055`).  Release actions in
`WORKLOG.md` 261222.020.

## 261222.018 -- discussion #600 update posted on mixed-arch q8 wire (#495 deferred on mixed-pair hardware)

**What changed (records only; no delivery patch, block, tree or gate change).**  Posted the discussion #600 update
on the mixed-architecture wire question (#discussioncomment-20628333): restated the assessment, the fresh forced
mixedce bf16/fp32 measurement, the decision to keep the mixed path exact-wire for now, and the future plan to
develop/validate the module-side q8 wire once the 7900 XTX (gfx1100) is moved back into the single-R9700 box for a
real gfx1201 + gfx1100 mixed pair (not now).  Updated `TODO.md` #495 (status OPEN, deferred on mixed-pair
hardware; future-plan re-entry) and `benchmarks/2026-12-22-mixed-ar-wire-assessment.md` (Future work section).

**Record.**  `TODO.md` #495; `benchmarks/2026-12-22-mixed-ar-wire-assessment.md`; `WORKLOG.md` 261222.018;
discussion #600.

## 261222.017 -- discussion #600 correctness follow-up in TODO #474; TODO #495 mixed-arch wire assessment (no mixed pair here)

**What changed (records + benchmark assessment only; no delivery patch, block, tree or gate change).**

* **TODO #474 updated with the report's correctness table.**  Added a reviewed-discussion bullet to the #474
  detail (and a short status-row note): the r512->r584 KLD table in discussion #600 is against upstream and
  improved on every r512 row (qwen3.8-27b tensor 0.000922 -> 0.000451, Glimmer 0.001468 -> 0.000473); the
  Qwen4-35B ~0.0147 / 94 % top-p and Qwen27B-layer 0.0030 / 97.45 % rows are upstream-relative family/ordering
  differences (present at r512 too), not the delivery's recorded-base prefill-logit gate (canonical 0.000017 /
  99.922 % at r593).  No new Tier A item or code change; record the upstream-relative comparison rule under
  #474's default-on numeric policy / record-reconciliation work.
* **TODO #495 assessed (still OPEN for the maintainer's accepted-limitation decision).**  Wrote
  `benchmarks/2026-12-22-mixed-ar-wire-assessment.md`.  Fresh homogeneous diagnostic measurement on 2x gfx1201
  (`Qwen3.8-27B Q8_0`, `-sm tensor`, `GGML_CUDA_AR_COMM_STREAM=1 GGML_CUDA_AR_MODULE=0`, pp2048/tg64):
  default 2749.12 / 36.17, mixedce bf16 2721.96 / 29.33, mixedce fp32 2367.14 / 29.32 t/s (bf16 wire +15.0 %
  prefill over fp32, decode-neutral; mixedce's decode gap is structural).  Code-path finding: the mixedce
  fallback stages/adds foreign ranks through public backend ops (`ggml_cpy` f32<->bf16, `ggml_add` bf16); generic
  ggml has no q8_0 add/Hadamard op for every backend, so mixedce cannot host q8 without new cross-backend ops.
  A q8 mixed wire is module-only (`multi-ar`): it requires porting/moving the q8ce kernels out of
  `ggml-cuda.cu` into the module source, extending/wire-selecting the module ABI (ABI 2 has no wire parameter),
  covering all three collective forms + q8 fallback rules, a cost-record gate, and real mixed-pair validation.
  This box has no usable mixed pair in the current build (gfx1201-only build; gfx1036 iGPU unserved), and
  mixedce bf16 already matches the homogeneous bf16 rounding class.  Recommendation recorded: keep the mixed
  path exact-wire (bf16 default/fp32 control), record q8 mixed wire as an accepted limitation/deferred feature;
  awaiting maintainer confirmation before moving #495 to accepted limitations.  No TODO added; no gate owed
  (records/benchmark assessment only).

**Record.**  `TODO.md` #474 updated and #495 assessment; `benchmarks/2026-12-22-mixed-ar-wire-assessment.md`;
`WORKLOG.md` 261222.017; discussion #600.

## 261222.016 -- discussion #600: TODO #494 resolved (r512->r584 prefill attribution; no deliverable regression reproduced)

**What changed (records + benchmark record only; no delivery patch, block, tree or gate change).**  Reproduced
and attributed the two prefill points from discussion #600 (@kapitalmouse) on exact release trees: upstream
8e821c729, r512 (`bc285e2d`, tip `0a1b92307`), r584 (`c66b4121`, tip `e02fdd77c`), r593 (`95406a8c`, tip
`7ff751287`), and upstream 6a72ead81 (`llama-bench` builds on ROCm 10.2.0, 2x gfx1201, `-ctk/ctv q8_0 -p 2048
-b 2048 -ub 2048 -r 3`, Glimmer `-sm layer -ts 16/24`, Qwen4 `-sm tensor -ts 16/24`).  Record:
`benchmarks/2026-12-22-discussion600-prefill-attribution.md`; `TODO.md` #494 closed.

* **Glimmer 30B UD-Q4_K_XL**: r512 1476.62 -> r584 1471.79 (-0.3 %) -> r593 1470.10 t/s; upstream 8e8 1344.47
  -> 6a7 1315.97 (-2.1 %).  HIGH-SPEED arms locally: FP8 2181.39 (+48.4 %), I8 2001.89 (+36.2 %), old
  one-liner 2007.30 (+36.5 %).  No r512->r584 default regression reproduced.
* **Qwen4-35B-A3B UD-Q4_K_XL**: r512 5805.97 -> r584 5836.13 (+0.5 %) -> r593 5857.87 t/s; upstream 8e8
  4078.05 -> 6a7 4202.84 (+3.1 %).  HIGH-SPEED old one-liner 6481.90 (+10.7 % over default).  Arm-by-arm on
  r593: old f16 routed (`MOE_KQ_F16=1`) +5.8 %, BF16 seqpar wire +4.4 %, FP8 dense +3.5 %, `q8ce` -2.0 % (not a
  win on this homogeneous pair).  No r512->r584 default regression reproduced.
* **Qwen3.6-35B-A3B UD-Q6_K all-Q6_K proxy**: r512 10355.58 -> r584 10166.79 (-1.8 %) -> r593 10191.37 t/s;
  `MOE_KQ_F16=1` 10522.85 (+3.2 %), HIGH-SPEED 11693.00 (+12.9 % over r593 default).  Not the reported -12.5 %.
* **Cross-arch spot check** on remote gfx1100 (`fingon`), Qwen4 Q4_K_S single-card pp2048 ub2048: r513 4414.21
  vs r593 4361.16 (-1.2 %), no RDNA3 single-arch regression.

**Attribution.**  The reported default regression does not reproduce on the maintained homogeneous gfx1201 box
(desktop session noted; repeat noise up to ~5-8 % on Qwen4).  The gap between default and HIGH-SPEED is the
documented opt-in exactness set: A4 exact routed k-quant (old f16 arm), A5 exact F32 seqpar wire (old BF16
wire), A6 exact BF16 dense pinned arm, and the RDNA4 FP8/I8 dense arms on Glimmer; locally all layers are
gfx1201, while on the reporter's mixed RDNA3+RDNA4 layer split only the gfx1201 layers can use RDNA4-only FP8/I8
(consistent with their +9.4 % Glimmer recovery vs +36-48 % here).  The reporter's note that `q8ce` became a no-op
with their multi-arch build by r584 also suggests their r512/r584 comparison may span a build-shape change (fat
multi-arch vs per-arch + multi-ar), which changes the mixed tensor all-reduce path; this is not a delivery code
regression observable here.  Exact-path recovery status: the only open recovery campaign remains
`wip/seqpar-gather-overlap/` (~4 % A5 F32 link gap); A4 residual 3.5-3.8 % is recorded exactness cost and the
exact path is +9.6-10.6 % over stock; A6 -18.4 % is at the measured scalar FMA ceiling with no exact WMMA
alternative; no other lead found.

**TODO state.**  #494 closed (row and detail removed; handle permanent).  #495 (mixed-arch lossy q8 wire decision)
remains OPEN; no new TODO filed.  No gate owed (records/benchmark only).

**Record.**  `TODO.md` #494 closed; `benchmarks/2026-12-22-discussion600-prefill-attribution.md`; `WORKLOG.md`
261222.016; discussion #600.

## 261222.015 -- discussion #600: TODO #492 and #493 resolved (HIGH-SPEED mixed-arch/ubatch guidance; I8 small-ubatch root cause measured)

**What changed (docs + benchmark record only; no delivery patch, block, tree or gate change).**
`TODO.md` #492 (HIGH-SPEED mixed-architecture `q8ce` and caveat corrections) and #493 (HIGH-SPEED small-ubatch
regressions) are resolved:

* **`HIGH-SPEED.md`** — the copy-paste one-liner drops `GGML_CUDA_MMB_I8=1`; added the mixed-architecture
  `-sm tensor` note (`GGML_CUDA_ALLREDUCE=q8ce` only applies to a homogeneous multi-GPU split; mixed splits run
  `multi-ar`/`mixedce` and report the arm unavailable, per `ENVIRONMENT.md` §6 / `DIAGNOSTIC.md` §46); updated the
  RDNA4 dense note with the measured I8 break-even and the `Q6_K`-at-`-ub 2048` optional use
  (`GGML_CUDA_MMB_I8_MIN_T=1024`), the ubatch guidance, the `q8ce` table row and the accuracy-cost range
  (0.92x-2.39x plain KLD, upper end RDNA4 single-card Q8_0).
* **`ENVIRONMENT.md` §10.4** — `GGML_CUDA_MMB_I8_MIN_T` row records that the default 128 is below I8's measured
  break-even at small ubatches and recommends `=1024` (or FP8) when using I8 there.
* **`benchmarks/2026-12-22-high-speed-ubatch.md`** — the measurement behind #493 on one gfx1201 (R9700), tree
  `7ff751287` / `95406a8c`, `llama-bench -p 2048 -n 0 -b 2048 -r 3 -t 8`:
  * root cause: `GGML_CUDA_MMB_I8=1` loses at small ubatch and takes precedence over FP8.  Qwen3.8-27B `Q8_0`:
    `pp2048 -ub 256` default 1566.67, FP8 1876.08 (+19.8 %), I8 1025.93 (-34.5 %), both 1017.04 (-35.1 %);
    `-ub 512` FP8 2049.09 (+22.5 %), I8 1426.29 (-14.7 %); I8 turns positive at `-ub 1024` (+5.2 %).
    `UD-Q4_K_XL`: `-ub 256` FP8 +29.4 %, I8 -23.1 %; `-ub 512` I8 neutral, FP8 +32.0 %.  `Q6_K`: `-ub 256`
    FP8 +48.4 %, I8 -8.7 %; I8 wins at `-ub 2048` 1921.06 vs default 1425.93 (+34.7 %) and FP8 1775.84 (+8.2 %).
  * full one-liner on `Q8_0 -ub 256`: old (with I8) 1013.27 (-35.3 % vs default), new (without I8) 1815.10
    (+15.8 %); pinned `ROCBLAS_USE_HIPBLASLT=0` is unchanged (999.20 / 1812.10).
  * FP8 is a win at every ubatch/weight type measured; I8 only earns its place from `-ub 1024`, with its big win
    on `Q6_K` at `-ub 2048`.
* **No delivery patch change:** the `GGML_CUDA_MMB_I8_MIN_T` default is still 128; raising it is a future
  delivery-patch decision (the doc recommendation is `=1024` or omit I8).  No gate owed (docs/benchmark record
  only); the existing FP8/I8 KLD cost records are unchanged and cited.

**TODO state.**  #492 and #493 closed (rows and detail sections removed; handles stay permanent).  #494 (r512->r584
prefill attribution) and #495 (mixed-arch lossy q8 wire decision) remain OPEN; next free handle #496.

**Record.**  `TODO.md` #492/#493 closed; `HIGH-SPEED.md`; `ENVIRONMENT.md` §10.4;
`benchmarks/2026-12-22-high-speed-ubatch.md`; `WORKLOG.md` 261222.015; discussion #600.

## 261222.014 -- discussion #600 triage: four TODO action items filed (HIGH-SPEED docs, small-ubatch tuning, exactness-cost attribution, mixed-arch q8 wire)

**What changed (records only; no delivery patch, block, tree or gate change).**  Read and triaged the
`r512=>r584 Multi-Arch Correctness & Speed Pass` report in
[discussion #600](https://github.com/stew675/llama-cpp-rdna-boosts/discussions/600) (@kapitalmouse), and filed
four `TODO.md` rows with the maintainer's approval (`#492`-`#495`, next free handle `#496`):

* **#492** — `HIGH-SPEED.md` corrections: `GGML_CUDA_ALLREDUCE=q8ce` is unavailable on a mixed-architecture
  `-sm tensor` split (the mixed path runs the `multi-ar` module or `mixedce`, per r454/r461 and `patches/0016`;
  `ENVIRONMENT.md` §6 / `DIAGNOSTIC.md` §46 already say so, HIGH-SPEED.md does not), plus the ubatch and
  accuracy caveats.
* **#493** — HIGH-SPEED one-liner small-ubatch regressions: at `-ub 256` the report reads median `-2.92 %`
  (range `-14.44..+0.82 %`), worst on single-card gfx1201 Q8_0 (`minicpm-2b` `-24.9 %`); the one-liner sets
  both `GGML_CUDA_MMB_I8=1` and `GGML_CUDA_MMB_FP8=1` (I8 precedence, 128-token floors) and `MMB_BF16_LEGACY`;
  reproduce arm-by-arm and tune/admit or document `-ub >= 512`.
* **#494** — r512→r584 default prefill regression attribution (Glimmer layer ub2048 `-17.15 %` with upstream
  itself `-6.3 %`; Qwen4-35B `-12.5 %` while upstream `+9.9 %`): likely the documented r555-r569 exactness costs
  (A4 `-3.5/-3.8 %`, A6 `-18.4 %` pinned, A5 `-4.1/-7.3 %` vs BF16) plus upstream rebase; HIGH-SPEED recovers
  Qwen4 tensor ub2048 `+12.4 %` and Glimmer layer ub2048 `+12.3 %`; confirm on the maintained tree and reply.
* **#495** — evaluate a lossy 8-bit wire for mixed-architecture all-reduce (`q8ce` equivalent for
  `mixedce`/`multi-ar`) or record it as an accepted limitation.

**Same-change fix.**  `ENVIRONMENT.md` §6's summary line still said only the RCCL ring can run on a mixed
`-sm tensor` split; r461 retired the mixed RCCL path and `mixedce`/`multi-ar` replaced it (`DIAGNOSTIC.md` §46
was already correct).  Corrected the line to name `multi-ar`/`mixedce` and keep the `ce`/`q8ce`/`internal`
unavailability warning.

**Report read.**  The r584 KLD table is against upstream (r584 improved vs r512 across the models, e.g.
qwen3.8-27b tensor 0.000922 → 0.000451, Glimmer 0.001468 → 0.000473); the delivery's own prefill-logit contract
is against a recorded base (canonical gate 0.000017 / 99.922 %), and Qwen4-35B's ~0.014 vs upstream is the
pre-existing family/rounding-order difference, not an r584 regression.  The report confirms mixed-arch `-sm
tensor` is still the standout delivery win (35-60 % decode on Qwen27B) and that HIGH-SPEED buys back the
lossy prefill paths at larger ubatch.

**No gate owed.**  Docs/records only (`TODO.md`, `WORKLOG.md`); no patch artifact, build, or GPU arm changed.

**Record.**  `TODO.md` #492-#495; `WORKLOG.md` 261222.014; discussion #600.

## 261222.013 (r593) -- release actions: tag/push, GitHub Release assets, fork refresh; containers owed on radiance

**Release.**  `release.json` records `v20-6a72ead81-r593` (base `6a72ead81`, 20 official + 1 temporary = 21 default
blocks, tree `95406a8cf31e0ece3912127f07a806b54a41866f`, derived tip `7ff751287`; no patch/block/tree change from
r592).  Release commit `a559a4a7` on `main` tagged annotated `v20-6a72ead81-r593` (tag object
`f16c7265ecfa1fdf1640140b202dc37ad6f04a1f`) and pushed to `origin main` and the tag; the tag-triggered GitHub
Release published `patches.tar.gz` (sha256 `707f5413f710a3774e7bce3ed04b7db6d894785db8263fe193002483d7f5bb92`),
`rdna-boosts-all.patch` (`204cd4f54da5df2385f7bd11d9740f05274060515c8a1af49b0ae65f838c6a82`), `release.json`
(`2204c142fc6c0f760728a362bf2947591a0bf0eee6bea6844ae05409d5803564`) and `SHA256SUMS`
(`277bbf932ba43acc5bd869a3c696a31067f59262c9ab741c2d880a20bc6f5a3d`) at 12:55:59Z.  The `Release patch set`
workflow succeeded (`51062894780`); the two `Validate delivery set` pushes (`51062891058`, `51062895188`) were
still in progress when this record was committed.

**Validation.**  `scripts/validate-set.sh` PASS on the working tree: strict 21/21 apply, applied tree
`95406a8cf31e0ece3912127f07a806b54a41866f` match, 0 unexplained rung changes, closure 3 within ratchet 32, hub
churn 0 (issues #571/#604 check), credit 0 debt, Windows portability/paths/macro-brace/tree hygiene clean.  The
patch tree is unchanged from r592, so r592's whole-set build and gate evidence on tree `95406a8c...` (WORKLOG
261222.010) carries forward; no new GPU gate was owed.  `check-hub-header-churn.py --self-test` OK, and the
issue #604 reproduction (comment-only `fattn-mma-f16.cuh` edit on a temp worktree) reads COSMETIC FAIL 136 objects
post-fix vs OK/0 changed pre-fix.

**Fork refresh.**  `scripts/fork-refresh.sh --push --yes`: strict 21/21 apply at base `6a72ead81`, tree
`95406a8cf31e0ece3912127f07a806b54a41866f` match, applied tip `7ff751287` == `release.json.tip`, force-with-lease
push to `git@github.com:stew675/llama.cpp.git` at `7ff7512876dd09ab26eda22c6415701aef77c8e0` (already up to date,
`gh api` reads the same); `~/llama.cpp` left clean on `rdna-boosts` @ `7ff751287`.  No rebuild was needed because
the tree is unchanged from r592.

**Containers (owed on radiance).**  `scripts/build-containers.sh --verify-only` after the tag read **3 missing, 0
stale, 0 module-coverage, 0 unverifiable, 3/6 present**: the two r593 tags are absent and the moving tags still carry
the r590 digest `01412ee6b798`.  The radiance worker is still catching up (r591/r592/r593 builds owed); per the
maintainer's instruction this release does not wait for it.  Re-run `--verify-only` once radiance catches up and
confirm all 6 tags resolve and the module covers the 11 arches.  No full container build was run on the primary box.

**Final state.**  Delivery tree clean after this record commit on `main` (tag remains on `a559a4a7`); `~/llama.cpp`
on `rdna-boosts` @ `7ff751287` (tree `95406a8cf31e0ece3912127f07a806b54a41866f`).

## 261222.012 (r593) -- issue #604: check 13 covers the r589 high-fan-out headers; host-vs-device placement boundary recorded

**What changed (scripts + records only; no delivery patch, block, tree or gate change).**
`scripts/check-hub-header-churn.py` (validate-set check 13) `HUB_HEADERS` extended with the nine headers the
reporter's r589 consumer build exposed, with the measured fan-out from that build: `fattn-mma-f16.cuh` (136
objects: 126 MMA instances + `fattn.cu` + band TUs), `quantize.cuh` (6), `common/common.h` (86),
`src/llama-graph.h` (39), `src/llama-model.h` (38), `src/llama-mmap.h` (27), `src/llama-model-loader.h` (20),
`src/llama-lazy-reader.h` (15), `src/models/models.h` (14).  A comment/whitespace-only edit to any of them is now
a COSMETIC FAIL in check 13 instead of silently buying the rebuild.  The script also prints the predicted
dirty-object sum for the changed headers (sum of the changed headers' individual cone counts, an upper bound
because cones overlap; `--old v580` prints 11 changed headers, 438 numeric plus wide `llama.h`) and names
`LLAMA_FORK=../llama.cpp-rdna` in its usage and missing-checkout message; `--self-test` covers the count parser
and the new header keys.

**Reproduction.**  Current script vs `--old v580` previously reported only `mm.cuh` and `llama.h`; after the fix it
reports all 11 changed headers with the predicted sum.  On a temp worktree with a one-comment change to the
block-0000 `fattn-mma-f16.cuh` patch, the pre-fix script read 0 changed / OK and the fixed script FAILS COSMETIC
(136 objects).  `--self-test` OK; working set vs r592 reads 0 changed (tree unchanged from r592).

**Docs (Ask 2).**  Appended `INVARIANTS.md` r593 recording the device-vs-host placement boundary: r508/r509's
header-declaration + `.cu`-body split is for host functions only; `flash_attn_ext_f16_vkq_scalar_h2/_f` (r588) and
`vkq_partial` are device template code and this build is non-relocatable (`-x hip --offload-arch=gfx1100 -c`, direct
clang++ link, no `-fgpu-rdc`/device link), so a device helper stays in its caller's TU; splitting
`fattn-mma-f16.cuh` into sub-headers does not shrink the 126-instance ccache manifest dependency; the
`__host__ __device__ constexpr` config tables are kernel shape and cannot move; an edit to `fattn-mma-f16.cuh` is
inherently a 136-object rebuild (`-ftime-report` 52.6 s instance ~85 % LLVM/AMDGPU codegen, ~11 % front end).
Updated `MANIFESTS.md` check 13, `scripts/README.md`, `scripts/validate-set.sh` comment/message, `AGENTS.md` gate
row, `CONTRIBUTORS.md` issue #604 register row.  No TODO filed.  Docs/scripts only -- no GPU gate or
`validate-set.sh` owed by this commit; the release will run `validate-set.sh` as usual.

## 261222.011 -- archive two completed campaigns: `upstream-rebase-261220/` and `kv-window-parity/`

**What changed (records only; no patch/delivery change).**  Both campaigns left `wip/` for `archive/work/` with no
stub, and the index in `wip/CAMPAIGNS.md` was updated:

- **`archive/work/upstream-rebase-261220/`** — closed at r579 (`v20-6a72ead81-r579`, 2026-12-21): HOP-0…HOP-13,
  final tree `075df07dfd9a080c06ada295992aed934ce84937`, tag/fork/container publish verified.  No outstanding
  campaign work; the two follow-ups are tracked separately as `TODO` `#483` (D403) and `#484` (D407).
- **`archive/work/kv-window-parity/`** — closed at r587/r590/r592: the main finding shipped as block `0014`
  (direct ROCr/HSA SDMA stage fills, default on, `LLAMA_KV_STAGE_HSA=0`, lossless, +33–37 % decode at 96K–240K),
  the r590 closeout validated it on gfx1201/gfx1100/gfx1151 and 2/3-device `-sm layer`, and r592 fixed issue #603
  (first fill in graph capture, block `0016`).  PR #598 was rejected and `--kv-stream` was not adopted; residual
  leads (Qwen3.8 q4_0 stage-dead, `--fit` shortfall, prefill path, remaining deep-spill gap to kv-stream) remain
  recorded in the campaign's `results/RESULTS.md`, no `TODO` handle taken.

**Path fixes.**  Live references updated: `TODO.md` `#483`/`#484`, `INVARIANTS.md` r579 record,
`benchmarks/2026-12-21-kv-stage-hsa.md`; archived worklog paths are historical locations and left as written.
Docs/records only — no gate or `validate-set.sh` owed.

## 261222.010 (r592) -- release actions: tag/push, GitHub Release assets, fork refresh, gates; containers owed on radiance

**Release.**  `release.json` records `v20-6a72ead81-r592` (base `6a72ead81`, 20 official + 1 temporary = 21 default
blocks, tree `95406a8cf31e0ece3912127f07a806b54a41866f`, derived tip `7ff751287`).  Release commit `2720fed1` on `main`
tagged annotated `v20-6a72ead81-r592` (tag object `493b90e39b2940665135064ed7f53a996a058bc9`) and pushed to `origin main`
and the tag; the tag-triggered GitHub Release published `patches.tar.gz`, `rdna-boosts-all.patch`, `release.json` and
`SHA256SUMS` (12:36:31Z).

**Fork refresh.**  `scripts/fork-refresh.sh --build --gates --push --yes`: strict 21/21 apply at base `6a72ead81`, tree
`95406a8cf31e0ece3912127f07a806b54a41866f` match, applied tip `7ff751287` == `release.json.tip`; whole-set build rc 0;
`check-shlib-symbols.sh` 16/16; coherence Qwen3.5-4B Q8_0 111 chars `sha=7e6229b260f6`; `gate-prefill-logits.sh` PASS
**mean KLD 0.000017 / same-top-p 99.922 %** (build `7ff751287`), GPU journal clean.  Force-with-lease push of
`rdna-boosts` to `git@github.com:stew675/llama.cpp.git` at `7ff7512876dd09ab26eda22c6415701aef77c8e0`; `gh api` reads the
same; `~/llama.cpp` left clean on `rdna-boosts` @ `7ff751287`.

**Containers (owed).**  `scripts/build-containers.sh --verify-only` after the tag read **3 missing, 0 stale, 0
module-coverage, 0 unverifiable, 3/6 present** (the two r592 tags absent and the moving tags still carrying the r590
digest `01412ee6b798`; r591 and r592 worker builds are owed).  Re-run `--verify-only` once `radiance` picks up
`v20-6a72ead81-r592`, and confirm all 6 tags resolve and the module covers the 11 arches.  No full container build was run
on the primary box.

**Final state.**  Delivery tree clean after this record commit; `~/llama.cpp` on `rdna-boosts` @ `7ff751287` (tree
`95406a8cf31e0ece3912127f07a806b54a41866f`); evidence ledger rows recorded for the tree (`gate-kv-residency`,
`gate-graph-replay-width`, `check-shlib-symbols`, `check-gen-docs`, `gate-prefill-logits`, `coherence`).

## 261222.009 (r592) -- issue #603: the KV stage's first fill can no longer run inside a graph capture (block 0016)

**What changed (block 0016, the rung that owns the graph-capture compatibility code; rebased onto r591's tree; no block
added or renumbered, no new env knob).**  `ggml_cuda_kv_stage_graphs_declined()` flipped only at the END of the first
fill and `graph_reused` short-circuited `ggml_cuda_graph_check_compability()`, so a graph shape first seen while the spill
boundary was still 0 and captured after the slide created the ring ran its first fill inside the capture: `ring_resize()`
does `cudaDeviceSynchronize()`, a device allocation and `cudaFree()`, and a dirty mirror refresh synchronises and copies
synchronously.  On the reporter's RX 9070 the allocation failed inside the capture (`the KV stage ring cannot allocate
16.00 MiB`), the capture was invalidated and the next launch aborted with `operation failed due to a previous error
during capture`.  The fix adds `ggml_cuda_kv_stage_graph_would_stage()` (backed by
`ggml_cuda_flash_attn_ext_stage_eligible()` in `fattn.cu`: MMA family, native-read width band, native-capable K/V and a
compiled pair, matching the launcher) to decline capture BEFORE the first fill, re-asks the decline on the reused-graph
path through `ggml_cuda_graph_kv_stage_declines()`, and makes `ggml_cuda_kv_stage_begin()` /`ggml_cuda_kv_stage_fill()`
refuse a capture and latch `g_kv_stage_capture_hit` so the next `graph_compute` runs direct.  The question is skipped when
`g_kv_stage_any` is false (no windowed KV) or after a fill, so the common paths pay nothing.

**Reproduction (R9700 gfx1201, ROCm 10.2, Qwen3.8-27B GSQ-RCO-IQ3_S-mtp, `--kv-window 12288`, q8_0 K/V, MTP n-max 4,
reporter's server command, `ROCBLAS_USE_HIPBLASLT=0`).**  A 16 139-token prompt ends at 16 135 cells, below the spill
threshold `12288 + 4 MiB/1088 B = 16 143`, so the first decode graph is captured before the ring exists and the next
batch creates it.  The pre-fix r590 binary did not abort on this R9700 (ROCm relaxed capture tolerated the sync+alloc),
but its log showed the illegal fill inside the capture (`capturing graph (n_tokens=5)` then `stage fill` lines) and its
greedy text differed from the stage-off reference (`437db28b47e597a3` vs `471e297ac15797a9`, 349 chars).  On r592 the
stage-on text is the stage-off text (`471e297ac15797a9`), the stage fills are direct HSA (`faults 0`, one pre-ring
capture and 174 direct computes).  Rates: 16 139-token arm pre-fix 72.95 -> r592 **75.99** t/s (stage off 77.07); deep
41 222-token arm 71.95 (r590) -> 71.55 t/s on r592 (stage off 56.17, +27 %); no-spill 13 562-token arm 100.81 t/s with
identical text and graph census (`direct=68 replay=75 capture=4 properties_changed=2`).  The 16 GB card was also emulated
with `gpu-ballast --leave-free 16`; the pre-fix binary still completed there on this driver.

**Gates on tree `95406a8cf31e0ece3912127f07a806b54a41866f` (derived tip `7ff751287`).**
`scripts/gate-kv-residency.sh --window-only --no-faults` PASS (stage `sref == shsa == ship 865b41ce941e`, staged N>0,
faults 0, HSA engine 0x2 available 0x3; window `be904e86f248`, 16 flips, 64 MiB host; `wselftest` PASS);
`scripts/gate-graph-replay-width.sh` PASS (w16 1200 tokens 669.4 t/s aggregate, 14 captures 9..16; w8 0; default
`d16 == d8` `483 chars sha=30cf5875d710`; pre-fill captures 21 / 0; faults clean); `scripts/validate-set.sh` PASS (strict
21/21, applied tree match, rung 0 unexplained / 0 new vs v20-6a72ead81-r591, closure 3/32, syntax 63, hub churn 0, credit
OK); `scripts/check-shlib-symbols.sh` 16/16; `scripts/check-gen-docs.sh` OK; whole-set `all` build rc 0.  Not measured
here: the reporter's own RX 9070 abort and the gfx1100/gfx1151 arms; the fix is architecture-independent and uses the
launcher's own predicates.

**Credit and records.**  @katalystnord (issue #603: the diagnosis, the capture/fill-guard proposal and the RX 9070
evidence) register row in `CONTRIBUTORS.md`; block 0016 commit message r592 paragraph; `patches/README.md` 261222.009;
`benchmarks/2026-12-22-kv-stage-capture-graphs.md`; `INVARIANTS.md` r592.  Release `v20-6a72ead81-r592` prepared in
`release.json` (tree `95406a8cf31e0ece3912127f07a806b54a41866f`, derived tip `7ff751287`).

## 261222.008 (r591) -- release actions: tag/push, GitHub Release assets, fork refresh, gates; container build owed on radiance

**Release.**  `release.json` records `v20-6a72ead81-r591` (base `6a72ead81`, 20 official + 1 temporary = 21 default blocks, tree `684c9009e93a15bfbb02af804057cadb9f427edb`, derived tip `f1df7059f`).  Release commit `b5fd6483` on `main` tagged annotated `v20-6a72ead81-r591` (tag object `e4bd7e824b0952fa6476a2ce45fa52701b1204bf`) and pushed to `origin main`, the tag, and `wip/nemochonk-tp-r591`; the tag-triggered GitHub Release published `patches.tar.gz`, `rdna-boosts-all.patch`, `release.json` and `SHA256SUMS` (12:16:42Z).

**Fork refresh.**  `scripts/fork-refresh.sh --build --gates --push --yes`: strict 21/21 apply at base `6a72ead81`, tree `684c9009e93a15bfbb02af804057cadb9f427edb` match, applied tip `f1df7059f` == `release.json.tip`; whole-set build rc 0; `check-shlib-symbols.sh` 16/16; coherence gate ran; `gate-prefill-logits.sh` PASS **0.000000 / 100.000 %** (build `f1df7059f`); GPU journal clean.  Force-with-lease push of `rdna-boosts` to `git@github.com:stew675/llama.cpp.git` at `f1df7059f97f2cdc18ffb0f748b53ac1a4e479ae`; `gh api` reads the same; `~/llama.cpp` left clean on `rdna-boosts` @ `f1df7059f`.

**Containers (owed).**  `scripts/build-containers.sh --verify-only` after the tag read **3 missing, 0 stale, 0 module-coverage, 0 unverifiable, 3/6 present** (the two r591 tags absent and the moving tags still carrying the r590 digest `01412ee6b798`; no r591 image to grade).  **Owed:** once the `radiance` worker picks up `v20-6a72ead81-r591`, re-run `scripts/build-containers.sh --verify-only` and confirm all 6 tags resolve and the module covers the 11 arches.  No full container build was run on the primary box.

**Final state.**  Delivery tree clean after this record commit; `~/llama.cpp` on `rdna-boosts` @ `f1df7059f` (tree `684c9009e93a15bfbb02af804057cadb9f427edb`); evidence ledger rows recorded for the tree (`gate-nemochonk-tensor-split`, `gate-grid-stall-pad`, `gate-mwr-exact`, `gate-prefill-logits`, `check-shlib-symbols`, `check-gen-docs`, `check-offline-tests`, `coherence`, `build`, `check-gpu-faults`).

## 261222.007 (r591) -- NemoChonk `-sm tensor` + RDNA4 decode folds folded into existing blocks; release records and gates

**Fold (PR #601 + review fix batch, @briansp2020, `register`).**  The 12-commit net (26 files, +1789/-37) is folded into existing blocks with no new/renumbered block, from a new canonical chain at base `6a72ead81`: `0000` split-hint API (`ggml-ext.h`, `ggml.c`, `ggml-backend-meta.cpp` split-axis CONCAT/hints, `ggml-backend.cpp` scheduler tiny-K count); `0003` tiny-K F32 matmul (`mm.cu`/`.cuh`) + `mmvf.cu` RDNA4 8-block pad; `0005` GDN unary tail/front + mmvq direct epi / row-concat type; `0006` FFN activation + mmvq `glu_q8_1_mmid_ok` + mmvq-moe RDNA4 reduction rows-per-block; `0007` unary GDN kernels/declarations (`gdn_ng_sq` lives there); `0010` HC write kernel (`mm.cu`/`.cuh`) + nemochonk HC write operand order; `0011` HC read/write-read norm kernels (`norm.cu`/`.cuh`) + conflict-free row-concat elision (`mmvq.cu`); `0012` GDN claim fix, HIP arch gate, rollback clamp/draft cap (`llama-context`/`-cparams`/`llama-ext`), NemoChonk split policy, split hints; `0016` try-fuse matchers/dispatcher, `ggml-cuda.cu` graph token count + optimize deps, server draft cap.  Placement adjusted from the review's suggested mapping only where line ownership/closure required it (try-fuse last official toucher `0016`; `gdn-conv` needs `gdn_conv_norm_pair` `0012`; row-concat uses `ggml_cuda_convert_lookup` `0011`; unary GDN needs `gdn_ng_sq` `0007`; HC norm needs `norm_q8_1_match` `0011`; graph token/optimize lines `0016`).  `ggml.h`/`include/llama.h` unchanged; closure 3 baseline (no new), block syntax 63, rung reconciliation 0 unexplained / 22 new, hub churn 0 (`mm.cuh` code only).

**Gates on final tree `684c9009e93a15bfbb02af804057cadb9f427edb` (gfx1201/ROCm 10.2, recorded in the evidence ledger).**  `gate-nemochonk-tensor-split.sh` (gate 74) **PASS 16/16** with journal clean (3-device Q8 plain/MTP `7237543b6dda`, clamp warning; 2-device Q4 all nine folds, default/all-off `7237543b6dda`, MTP-3 `7c30b7613866`; verify-off stands down; stderr clean; `test-llama-archs` 5/5, meta-plan 32/32).  `gate-grid-stall-pad.sh` **PASS** (pad 8 default; 4B `b065f37593b3`, 35B-A3B `4ac3a523160f`).  `gate-mwr-exact.sh` **PASS** after its stale `BEFORE_HASH` was deliberately re-baselined `7bc800478d8e` -> `175fec3fe943`: stock r590 (`9bb833378`) reads `175fec3fe943` on the before arm and `b3a7772c21b4` on the default arm, exactly as r591, so the move was not this PR; default == unfused `b3a7772c21b4`, dense `18d8b09cd3d3`, host-expert/scaled pass (script header records the evidence).  `gate-prefill-logits.sh` 0.000000 / 100.000 %; coherence Qwen3.5-4B Q8_0 `7e6229b260f6` (1 GPU and 3 GPU); whole-set `all` build rc 0; `check-shlib-symbols.sh` 16/16; `check-gen-docs.sh` OK; `check-offline-tests.sh` PASS; `validate-set.sh` PASS (strict 21/21, tree match, closure 3, syntax 63, rung 0 unexplained/22 new, hub churn 0, credit 0 debt, Windows lints clean); `build-containers.sh --check-module --force` covers all 11 arches; GPU journal clean since 05:55.

**Records/release.**  `release.json` records `v20-6a72ead81-r591` (`n_blocks=20`, `n_default=21`, tree `684c9009e93a15bfbb02af804057cadb9f427edb`, derived tip `f1df7059f`).  Updated `patches/README.md` 261222.007, `CONTRIBUTORS.md` (@briansp2020 PR #601 row), `INVARIANTS.md` r591, `MANIFESTS.md` gate-74 row, `ENVIRONMENT.md`/`DIAGNOSTIC.md` §64 block lists, `scripts/README.md` gate-74 status, `benchmarks/2026-12-22-pr601-nemochonk.md`.  Campaign moved whole from `archive/work/nemochonk-tensor-split/` to `archive/work/nemochonk-tensor-split/` and `wip/CAMPAIGNS.md` updated (no stub).  No new TODO filed.

## 261222.006 (wip) -- PR #601 fold validation on UD-Q4_K_XL + `gate-nemochonk-tensor-split.sh` PASS

**Model received.**  `UD-Q4_K_XL` (the quantized NemoChonk the folds need; main model 53.2 GB split, Q8_0 MTP head) downloaded to `/llm/models/NemoChonk/Nano-95B-A7B-Preview/UD-Q4_K_XL/`.

**Validation on `~/llama.cpp` `pr601-fix` (r590 + 11 PR patches + `15d84bb16` fixes), gfx1201 / ROCm 10.2.**
- 3-device UD-Q8_K_XL `-sm tensor`: plain == MTP-3 text `7237543b6dda` (`ROCBLAS_USE_HIPBLASLT=0 MOE_EXPERT_HEATMAP=load`), `--spec-draft-n-max 6 -lv 4` logs `recurrent rollback window 6 -> 4`; `test-llama-archs -a nemochonk` 5/5, `test-backend-meta-plan` 32/32.
- 2-device UD-Q4_K_XL: `GGML_CUDA_GDN_EPI_LOG=1` census fires **all** folds (`gdn_epi: decode q8_0`, `row_concat_cat: 1536 4608 2304`, `nc_gdn_front`, `nc_gdn_tail`, `ffn_act_q8_1` MUL_MAT + MUL_MAT_ID, `hc_read_norm_q8_1`, `hc_write_read_norm_q8_1`, `ggml_cuda_tiny_k`, `ggml_cuda_hc_write`).  Default == all-switches-off text `7237543b6dda` (and all 13 individual switch-off runs matched); MTP-3 default == all-off text `7c30b7613866`; `GGML_CUDA_NC_GDN_VERIFY=0` drops the 2-token front/tail lines; default stderr has no exit census lines.
- New gate `scripts/gate-nemochonk-tensor-split.sh` (gate **74**) PASS 16/16 (`--no-faults`; fault scan not run here).  `MASKS`/scripts README updated.  Nothing in `patches/` yet; the next unit is folding the series into the existing blocks (`0000/0001/0003/0005/0006/0007/0010/0012/0016`), then the release ladder (`validate-set.sh`, existing gates, `all` build, fork refresh, tag).

## 261222.005 (wip) -- PR #601 rejection retracted; collaborative fixes applied; awaiting UD-Q4_K_XL quant for fold gates

**Decision.**  Maintainer retracted the r261222.004 rejection and asked for the NemoChonk `-sm tensor` + RDNA4 decode fold series (PR #601, `@briansp2020`) to be landed collaboratively.  Posted the retraction/plan comment on PR #601 (`#issuecomment-7948068588`): we take the review fixes at our end, register the contribution in `CONTRIBUTORS.md`/block notes, and push the cleaned series for review before promotion.  Nothing in `patches/` or `release.json` changed yet.

**Fixes applied on `~/llama.cpp` branch `pr601-fix` (`f050543b8` + `15d84bb16`, exported as `archive/work/nemochonk-tensor-split/PR601-FIXES.diff`, 14 files +46/-29).**  (1) Explicit RDNA4 guards on the new GDN front/tail, GDN epi direct, row-concat-cat, tiny-K, HC write and HC write-read-norm paths; (2) `ggml_cuda_tiny_k_report` / `ggml_cuda_hc_write_report` gated behind `GGML_CUDA_GDN_EPI_LOG` (verify mode 2 still reports), so default stderr is clean and switch A/B text hashes are stable (UD-Q8_K_XL 3-GPU default == `GGML_CUDA_TINY_K_MM=0` == all-off: `7237543b6dda`); (3) `ggml_set_split_hint`/`ggml_get_split_hint` moved to `ggml-ext.h` and `llama_n_rs_seq_lowered` renamed `llama_n_rs_seq_draft_cap` in `src/llama-ext.h` with its contract fixed to the hard draft cap it implements; (4) `GGML_CUDA_MMVF_STALL_PAD=0` disables the site (`8` default, `1` old) and `ENVIRONMENT.md`/`DIAGNOSTIC.md` §64 documents all 14 new env vars.  Whole-set build `all` rc 0 on gfx1201/ROCm 10.2.

**Next action (blocked on model download).**  The maintainer is downloading `/llm/models/NemoChonk/Nano-95B-A7B-Preview/UD-Q4_K_XL/` (the quantized model the MMVQ/Q8_1 folds need; the local UD-Q8_K_XL is BF16 non-expert and cannot fire them).  Once complete: run the fold census/text/KLD arms on UD-Q4_K_XL, add `scripts/gate-nemochonk-tensor-split.sh` + fold arms + `test-backend-meta-plan` NemoChonk fixtures, run `gate-grid-stall-pad.sh` / `gate-mwr-exact.sh` + 3-GPU tensor-split evidence, fold the series into the existing delivery blocks, run `validate-set.sh` + release ladder, register credit and release.

## 261222.004 -- PR #601 review: NemoChonk `-sm tensor` + RDNA4 decode folds; not accepted as-is, corrections requested

**What was assessed.**  PR #601 (`@briansp2020`, branch `wip/nemochonk-tp-r586`, 11 patches + README/logs cut on stock r586) applied with plain `git am` onto the current r590 tree (`9bb833378`), built `all` rc 0 on gfx1201 / ROCm 10.2.  Assessed on 3 × R9700 with the local NemoChonk UD-Q8_K_XL + separate MTP Q8_0 head (the model the PR could not test on 3 devices), plus Qwen4-35B-A3B Q4_K_M `-sm tensor` against stock r590.

**What works and reproduced.**  3-GPU `-sm tensor` loads and runs: 32-token greedy decode **62.3 t/s** vs **33.3 t/s** `-sm layer` on the same prompt; `test-llama-archs -a nemochonk` 5/5 PASS incl. Meta 3-device, `test-backend-meta-plan` 32/32; MTP-3 and MTP+ngram-mod plain/MTP text identical (171 chars `5b900ba024a3` after stripping the census lines), `--spec-draft-n-max 6` logs `recurrent rollback window 6 -> 4` and caps drafts at 4; Qwen4 Q4_K_M 2-GPU `-sm tensor` text identical stock vs series (`337 chars 70cc01a03a95`); switch A/B on UD-Q8_K_XL (default vs every switch off) byte-identical generated text for all switches that fire.

**Why not accepted.**  (1) The PR's "folds 0005-0011 check for RDNA4 and do not fire there" claim is false: 0005 GDN front/tail only decline RDNA2/vec (fire on RDNA3/RDNA3_5/CUDA), 0005 GDN epi direct + row-concat elision unguarded (RDNA3_0 row concat enabled), 0004 tiny-K / hc write and 0009 write-only fusion unguarded (tiny-K on CUDA too) — unvalidated default-on paths on in-scope gfx1100/gfx1151 (must be RDNA4-gated or validated).  (2) Unconditional atexit census reports (`ggml_cuda_tiny_k_report`, `ggml_cuda_hc_write_report`) are not matched by `extract-generated.py`'s log-line filter: default vs `GGML_CUDA_TINY_K_MM=0` extracted `e6cff83e2503` vs `5b900ba024a3` with byte-identical text (171 chars) — any `2>&1` gate hash breaks; gate them behind a diagnostic env or `GGML_LOG_INFO`.  (3) On the delivery's only NemoChonk model (UD-Q8_K_XL: BF16 non-experts, MXFP4 routed) the MMVQ/Q8_1 folds in 0005/0006/0007/0009/0011 never fire; their evidence is on UD-Q4_K_XL (absent here), so gate/census on a firing shape is owed.  (4) Hub-header violation of r571: declarations added to `ggml.h` / `include/llama.h` instead of `ggml-ext.h` / `src/llama-ext.h`.  (5) 14 undocumented env vars and `GGML_CUDA_MMVF_STALL_PAD=0` behaves like `=1`; (6) `llama_n_rs_seq_lowered()` set even when not lowered; (7) no gate/test scripts/fixtures for new paths and no existing `gate-grid-stall-pad.sh`/`gate-mwr-exact.sh` evidence for 0008/0010 global default changes; (8) README nits (0001 does have the existing decode switch; 0008/0010 are global RDNA4 changes, not only NemoChonk folds).  Rollback clamp to 4 works but is a behavioural decision needing sign-off vs the plan's D1 options.

**Response and records.**  Replied on PR #601 (`#issuecomment-7947894262`, PR left open); added `archive/work/nemochonk-tensor-split/PR601-REVIEW.md`, updated `README.md` status and `wip/CAMPAIGNS.md`.  Nothing in `patches/`, `release.json`, blocks, gates or release changed; no TODO filed.

## 261222.003 (r590) -- release actions: tag/push, GitHub Release assets, fork refresh, build/gates; container build owed on radiance

**Release.**  `release.json` records `v20-6a72ead81-r590` (base `6a72ead81`, 20 official + 1 temporary = 21 default
blocks, tree `02583055faddabba762c6cfd6025ef18a80206bc`, derived tip `9bb833378`; same patch tree as r589).
Release commit `5c062bb6` (gate fix + closeout records + release.json) tagged annotated `v20-6a72ead81-r590` (tag
object `ab9eb3d7d0eb39cea03a2916c76e69430ca1fb89`) and pushed to `origin main` + tag; the tag-triggered GitHub
Release published with `patches.tar.gz`, `rdna-boosts-all.patch`, `release.json`, `SHA256SUMS`.

**Validation.**  `scripts/make-release.sh --release v20-6a72ead81-r590` derived tip `9bb833378` / tree
`02583055faddabba762c6cfd6025ef18a80206bc` from base `6a72ead81`; `scripts/validate-set.sh` PASS (strict 21/21,
tree match, 0 unexplained rung changes, closure 3 within ratchet 32, hub churn 0, credit 0 debt, Windows
portability/paths/macro-brace/tree hygiene clean).  `scripts/fork-refresh.sh --build --gates --push --yes`:
strict 21/21 apply at base `6a72ead81`, tree match, applied tip `9bb833378` == `release.json.tip`, whole-set build
rc 0, `check-shlib-symbols.sh` 16/16, coherence gate ran, prefill-logit gate PASS **0.000000 / 100.000 %**
(build `9bb833378`), GPU journal clean; force-with-lease push of `rdna-boosts` to
`git@github.com:stew675/llama.cpp.git` at `9bb833378b6e1228736170d5eff3e3ef7dcdb597` (tree
`02583055faddabba762c6cfd6025ef18a80206bc`), `gh api` reads the same; `~/llama.cpp` left clean on `rdna-boosts`
@ `9bb833378`.

**Containers (owed).**  `scripts/build-containers.sh --verify-only` right after the tag read **3 missing, 0
stale, 0 module-coverage, 0 unverifiable, 3/6 present** (the two r590 tags absent and the moving tags still
carrying the r589 digest).  **Owed:** once the `radiance` worker picks up `v20-6a72ead81-r590`, run
`scripts/build-containers.sh --verify-only` and confirm all 6 tags resolve and the module covers the 11 arches
(the worker's exit/push is not proof).

## 261222.002 (r590) -- promote the r587 validation closeout / `gate-kv-residency.sh` fix as r590 (gate + records only; patch tree unchanged from r589)

**Release.**  `release.json` records `v20-6a72ead81-r590` (base `6a72ead81`, 20 official + 1 temporary = 21 default
blocks, tree `02583055faddabba762c6cfd6025ef18a80206bc`, derived tip `9bb833378` -- the same patch tree as r589;
no patch, block, env or option changed since r589).  The revision carries the `scripts/gate-kv-residency.sh` fix
(on RDNA3_0 the stage arms pin `GGML_CUDA_FA_STAGE_MAX_MB=1` so prefill stays on the native MMA read and reaches
the stage; measured `SELFTEST_HOLD_VACUOUS_ARCHS` default `gfx1151 gfx1100 gfx1201`) and the r587 multi-host
validation records from 261222.001.

**Verification.**  `scripts/make-release.sh --release v20-6a72ead81-r590` derived tip `9bb833378` / tree
`02583055faddabba762c6cfd6025ef18a80206bc` from base `6a72ead81`; `scripts/validate-set.sh` PASS (strict 21/21,
tree match, 0 unexplained rung changes, closure 3 within ratchet 32, hub churn 0, credit 0 debt, Windows
portability/paths/macro-brace/hygiene clean).  Gate fix verified on the r587 boxes: full `gate-kv-residency.sh`
PASS on soar, `--window-only` PASS on halo and fingon (fresh forced-reach run after the pin: hash `865b41ce941e`,
engine `0x2`/`0x3`, staged `919/920`, faults 0).  Tree `02583055faddabba762c6cfd6025ef18a80206bc` is unchanged
from r589, so the r589 whole-set build and gate evidence carry forward.

**Records.**  `release.json`; `WORKLOG.md` 261222.002; gate fix + closeout records in 261222.001
(`scripts/gate-kv-residency.sh`, `MANIFESTS.md` gate 19, `benchmarks/2026-12-21-kv-stage-hsa.md`,
`patches/README.md` block `0014`, `INVARIANTS.md` r587, `scripts/README.md`).

## 261222.001 -- r587 validation closeout on soar/halo/fingon; `gate-kv-residency.sh` RDNA3_0 stage reachability pin + measured vacuous-hold arch list (no release)

**What changed (gate script + records only; rebased onto origin/main `a683a26d` r589).**  `scripts/gate-kv-residency.sh`:
on RDNA3_0 (`gfx1100-1103`) the stage arms now pin the existing `GGML_CUDA_FA_STAGE_MAX_MB=1` cap, because on that
arch the default shape's decode FA uses TILE (which ignores `fattn_kv_stage_t`) and prefill uses MMA_F16 with an
F16 arena copy (`use_native=false`), so the overlapped stage is unreachable under the default env -- the cap keeps
prefill on the native MMA read and makes the stage/HSA arms non-vacuous.  RDNA3_5 and RDNA4 are left on their
default env (they already reach the stage).  The `SELFTEST_HOLD_VACUOUS_ARCHS` default is now
`gfx1151 gfx1100 gfx1201` -- hold-off PASS was measured on gfx1151 (2026-11-08) and on gfx1100/gfx1201 (2026-12-21,
ROCm 10.2); the gate was not otherwise loosened.  No patch, block, `release.json`, tag or release changed.

**Multi-host r587 validation (tag `v20-6a72ead81-r587`, tree `ec4b49712c861298375e5a5d4556868c08fc94c1`, tip
`e1c8ee3d4`; strict apply + build rc 0 on all three hosts, ROCm 10.2.0).**
- **`soar` 3×gfx1201:** full `gate-kv-residency.sh` PASS (window/stage/pool/pstale/multi-device pool; stage hash
  `865b41ce941e`, engine `0x2` available `0x3`, staged `639/640`, faults 0).  Manual `-sm layer`: 3-device
  `sref`/default/`HSA=0` hash `040c67f10773`, engines `0x2`/`0x3` on devices 0/1/2, staged `191/192`, `255/256`,
  `191/192`, faults 0; 2-device hash `865b41ce941e`, engines `0x2`/`0x3` on 0/1, staged `319/320`, faults 0.
  `-sm tensor`: 3-device at `-ncmoe 0` (default `-ncmoe 22` is refused at load because the host-expert split axis
  is degenerate over 3 devices) and 2-device at `-ncmoe 22` both decline the row-split stage (`KV stage is declined
  under a row-split KV`, staged 0) and read resident==spill (`040c67f10773` / `865b41ce941e`), faults 0.
  `gate-kv-window-split.sh` PASS; `gate-prefill-logits.sh` **0.000000 / 100.000 %**; `gate-state-pipe.sh` PASS;
  `check-shlib-symbols.sh` 16/16.
- **`halo` gfx1151** (Qwen3.6 Q4_K_M non-UD substitute; UD absent): `gate-kv-residency.sh --window-only` PASS;
  stage hash `865b41ce941e`, engine `0x1` available `0x1`, staged `919/920`, faults 0; window hash
  `be904e86f248`; `wselftest0` PASS hold-off (documented gfx1151); `gate-prefill-logits.sh` **0.000571 /
  98.892 %**; `check-shlib-symbols.sh` 16/16.  Forced HSA-unavailable fallback (preload returning engine mask 0):
  one WARN `no SDMA engine for H2D; falling back to the HIP copy stream`, same hash `865b41ce941e`, staged
  `919/920`, faults 0.
- **`fingon` gfx1100** (stage Qwen3.6 UD-Q4_K_M; window `MODEL_WIN` substituted Qwen3.8-27B-UD-Q4_K_M because the
  4B and 27B Q8_0 files are absent): fresh `gate-kv-residency.sh --window-only` after the gate fix PASS; stage
  hash `865b41ce941e`, engine `0x2` available `0x3`, staged `919/920`, faults 0; window hash `2eef5f75fb9d`;
  `wselftest0` PASS hold-off (gfx1100); `gate-prefill-logits.sh` not runnable (no recorded base under
  `~/.cache/rdna-boosts/gates`); `check-shlib-symbols.sh` 16/16.
- All three GPU journals clean.  `soar` and `halo` old logs re-graded with the fixed gate and the default arch
  list: PASS.

**Records.** `scripts/gate-kv-residency.sh`; `scripts/README.md`; `MANIFESTS.md` gate 19;
`benchmarks/2026-12-21-kv-stage-hsa.md` (closeout table); `patches/README.md` block `0014` r587 note;
`INVARIANTS.md` r587 item 4; `WORKLOG.md` 261222.001 (this entry); `archive/worklog/WORKLOG-20261221.md`
(previous day rolled over).

## Archive index — days before today

| day | entries | ids | file |
|---:|---:|---|---|
| 2026-12-21 | 38 | `261221.001-261221.038` | [`WORKLOG-20261221.md`](archive/worklog/WORKLOG-20261221.md) |
| 2026-12-20 | 13 | `261220.001-261220.013` | [`WORKLOG-20261220.md`](archive/worklog/WORKLOG-20261220.md) |
| 2026-12-19 | 37 | `261219.001-261219.037` | [`WORKLOG-20261219.md`](archive/worklog/WORKLOG-20261219.md) |
| 2026-12-18 | 32 | `261218.001-261218.032` | [`WORKLOG-20261218.md`](archive/worklog/WORKLOG-20261218.md) |
| 2026-12-17 | 26 | `261217.001-261217.028 (26; .010/.024 absent)` | [`WORKLOG-20261217.md`](archive/worklog/WORKLOG-20261217.md) |
| 2026-12-16 | 19 | `261216.001-261216.019` | [`WORKLOG-20261216.md`](archive/worklog/WORKLOG-20261216.md) |
| 2026-12-15 | 34 | `261215.001-261215.034` | [`WORKLOG-20261215.md`](archive/worklog/WORKLOG-20261215.md) |
| 2026-12-14 | 28 | `261214.001-261214.028` | [`WORKLOG-20261214.md`](archive/worklog/WORKLOG-20261214.md) |
| 2026-12-13 | 25 | `261213.001-261213.025` | [`WORKLOG-20261213.md`](archive/worklog/WORKLOG-20261213.md) |
| 2026-12-12 | 27 | `261212.001-261212.027` | [`WORKLOG-20261212.md`](archive/worklog/WORKLOG-20261212.md) |
| 2026-12-11 | 22 | `261211.001-261211.022` | [`WORKLOG-20261211.md`](archive/worklog/WORKLOG-20261211.md) |
| 2026-12-10 | 25 | `261210.001-261210.025` | [`WORKLOG-20261210.md`](archive/worklog/WORKLOG-20261210.md) |
| 2026-12-09 | 10 | `261209.001-261209.010` | [`WORKLOG-20261209.md`](archive/worklog/WORKLOG-20261209.md) |
| 2026-12-08 | 17 | `261208.001-261208.017` | [`WORKLOG-20261208.md`](archive/worklog/WORKLOG-20261208.md) |
| 2026-12-07 | 29 | `261207.001-261207.029` | [`WORKLOG-20261207.md`](archive/worklog/WORKLOG-20261207.md) |
| 2026-12-06 | 22 | `261206.001-261206.022` | [`WORKLOG-20261206.md`](archive/worklog/WORKLOG-20261206.md) |
| 2026-12-05 | 9 | `261205.001-261205.009` | [`WORKLOG-20261205.md`](archive/worklog/WORKLOG-20261205.md) |
| 2026-12-04 | 17 | `261204.001-261204.017` | [`WORKLOG-20261204.md`](archive/worklog/WORKLOG-20261204.md) |
| 2026-12-03 | 16 | `261203.001-261203.016` | [`WORKLOG-20261203.md`](archive/worklog/WORKLOG-20261203.md) |
| 2026-12-02 | 20 | `261202.001-261202.020` | [`WORKLOG-20261202.md`](archive/worklog/WORKLOG-20261202.md) |
| 2026-12-01 | 11 | `261201.001-261201.010` | [`WORKLOG-20261201.md`](archive/worklog/WORKLOG-20261201.md) |
| 2026-11-30 | 27 | `261130.001-261130.040` | [`WORKLOG-20261130.md`](archive/worklog/WORKLOG-20261130.md) |
| 2026-11-29 | 41 | `261129.001-261129.040` | [`WORKLOG-20261129.md`](archive/worklog/WORKLOG-20261129.md) |
| 2026-11-28 | 23 | `261128.001-261128.023` | [`WORKLOG-20261128.md`](archive/worklog/WORKLOG-20261128.md) |
| 2026-11-27 | 27 | `261127.001-261127.027` | [`WORKLOG-20261127.md`](archive/worklog/WORKLOG-20261127.md) |
| 2026-11-26 | 10 | `261126.001-261126.010` | [`WORKLOG-20261126.md`](archive/worklog/WORKLOG-20261126.md) |
| 2026-11-25 | 16 | `261125.001-261125.016` | [`WORKLOG-20261125.md`](archive/worklog/WORKLOG-20261125.md) |
| 2026-11-24 | 17 | `261124.001-261124.017` | [`WORKLOG-20261124.md`](archive/worklog/WORKLOG-20261124.md) |
| 2026-11-23 | 27 | `261123.001-261123.027` | [`WORKLOG-20261123.md`](archive/worklog/WORKLOG-20261123.md) |
| 2026-11-22 | 40 | `261122.001-261122.040` | [`WORKLOG-20261122.md`](archive/worklog/WORKLOG-20261122.md) |
| 2026-11-21 | 22 | `261121.001-261121.022` | [`WORKLOG-20261121.md`](archive/worklog/WORKLOG-20261121.md) |
| 2026-11-20 | 7 | `261120.001-261120.007` | [`WORKLOG-20261120.md`](archive/worklog/WORKLOG-20261120.md) |
| 2026-11-19 | 8 | `261119.001-261119.008` | [`WORKLOG-20261119.md`](archive/worklog/WORKLOG-20261119.md) |
| 2026-11-18 | 12 | `261118.001-261118.012` | [`WORKLOG-20261118.md`](archive/worklog/WORKLOG-20261118.md) |
| 2026-11-17 | 9 | `261117.001-261117.009` | [`WORKLOG-20261117.md`](archive/worklog/WORKLOG-20261117.md) |
| 2026-11-16 | 8 | `261116.001-261116.008` | [`WORKLOG-20261116.md`](archive/worklog/WORKLOG-20261116.md) |
| 2026-11-15 | 9 | `261115.001-261115.010 (9; .003 absent)` | [`WORKLOG-20261115.md`](archive/worklog/WORKLOG-20261115.md) |
| 2026-11-14 | 10 | `261114.001-261114.010` | [`WORKLOG-20261114.md`](archive/worklog/WORKLOG-20261114.md) |
| 2026-11-13 | 16 | `261113.001-261113.016` | [`WORKLOG-20261113.md`](archive/worklog/WORKLOG-20261113.md) |
| 2026-11-12 | 10 | `261112.001-261112.010` | [`WORKLOG-20261112.md`](archive/worklog/WORKLOG-20261112.md) |
| 2026-11-11 | 37 | `261111.001-261111.037` | [`WORKLOG-20261111.md`](archive/worklog/WORKLOG-20261111.md) |
| 2026-11-10 | 14 | `261110.001-261110.014` | [`WORKLOG-20261110.md`](archive/worklog/WORKLOG-20261110.md) |
| 2026-11-09 | 12 | `261109.001-261109.012` | [`WORKLOG-20261109.md`](archive/worklog/WORKLOG-20261109.md) |
| 2026-11-08 | 17 | `261108.001-261108.017` | [`WORKLOG-20261108.md`](archive/worklog/WORKLOG-20261108.md) |
| 2026-11-07 | 14 | `261107.001-261107.014` | [`WORKLOG-20261107.md`](archive/worklog/WORKLOG-20261107.md) |
| 2026-11-06 | 22 | `261106.001-261106.022` | [`WORKLOG-20261106.md`](archive/worklog/WORKLOG-20261106.md) |
| 2026-11-05 | 20 | `261105.001-261105.020` | [`WORKLOG-20261105.md`](archive/worklog/WORKLOG-20261105.md) |
| 2026-11-04 | 8 | `261104.001-261104.008` | [`WORKLOG-20261104.md`](archive/worklog/WORKLOG-20261104.md) |
| 2026-11-03 | 15 | `261103.001-261103.015` | [`WORKLOG-20261103.md`](archive/worklog/WORKLOG-20261103.md) |
| 2026-11-02 | 22 | `261102.001-261102.020` | [`WORKLOG-20261102.md`](archive/worklog/WORKLOG-20261102.md) |
| 2026-11-01 | 20 | `261101.001-261101.021 (20; .006 absent)` | [`WORKLOG-20261101.md`](archive/worklog/WORKLOG-20261101.md) |
| 2026-10-31 | 16 | `261031.001-261031.016` | [`WORKLOG-20261031.md`](archive/worklog/WORKLOG-20261031.md) |
| 2026-10-30 | 9 | `261030.001-261030.009` | [`WORKLOG-20261030.md`](archive/worklog/WORKLOG-20261030.md) |
| 2026-10-29 | 8 | `261029.001-261029.008` | [`WORKLOG-20261029.md`](archive/worklog/WORKLOG-20261029.md) |
| 2026-10-28 | 14 | `261028.001-261028.014` | [`WORKLOG-20261028.md`](archive/worklog/WORKLOG-20261028.md) |
| 2026-10-27 | 11 | `261027.001-261027.011` | [`WORKLOG-20261027.md`](archive/worklog/WORKLOG-20261027.md) |
| 2026-10-26 | 8 | `261026.001-261026.008` | [`WORKLOG-20261026.md`](archive/worklog/WORKLOG-20261026.md) |
| 2026-10-25 | 17 | `261025.001-261025.017` | [`WORKLOG-20261025.md`](archive/worklog/WORKLOG-20261025.md) |
| 2026-10-24 | 12 | `261024.001-261024.012` | [`WORKLOG-20261024.md`](archive/worklog/WORKLOG-20261024.md) |
| 2026-10-23 | 6 | `261023.001-261023.006` | [`WORKLOG-20261023.md`](archive/worklog/WORKLOG-20261023.md) |
| 2026-10-22 | 12 | `261022.001-261022.012` | [`WORKLOG-20261022.md`](archive/worklog/WORKLOG-20261022.md) |
| 2026-10-21 | 16 | `261021.001-261021.016` | [`WORKLOG-20261021.md`](archive/worklog/WORKLOG-20261021.md) |
| 2026-10-20 | 15 | `261020.001-261020.015` | [`WORKLOG-20261020.md`](archive/worklog/WORKLOG-20261020.md) |
| 2026-10-19 | 15 | `261019.001-261019.015` | [`WORKLOG-20261019.md`](archive/worklog/WORKLOG-20261019.md) |
| 2026-10-18 | 10 | `261018.001-261018.010` | [`WORKLOG-20261018.md`](archive/worklog/WORKLOG-20261018.md) |
| 2026-10-17 | 8 | `261017.001-261017.008` | [`WORKLOG-20261017.md`](archive/worklog/WORKLOG-20261017.md) |
| 2026-10-16 | 12 | `261016.001-261016.012` | [`WORKLOG-20261016.md`](archive/worklog/WORKLOG-20261016.md) |
| 2026-10-15 | 6 | `261015.001-261015.006` | [`WORKLOG-20261015.md`](archive/worklog/WORKLOG-20261015.md) |
| 2026-10-14 | 8 | `261014.001-261014.008` | [`WORKLOG-20261014.md`](archive/worklog/WORKLOG-20261014.md) |
| 2026-10-13 | 7 | `261013.001-261013.007` | [`WORKLOG-20261013.md`](archive/worklog/WORKLOG-20261013.md) |
| 2026-10-12 | 7 | `261012.001-261012.007` | [`WORKLOG-20261012.md`](archive/worklog/WORKLOG-20261012.md) |
| 2026-10-11 | 18 | `261011.001-261011.018` | [`WORKLOG-20261011.md`](archive/worklog/WORKLOG-20261011.md) |
| 2026-10-10 | 4 | `261010.001-261010.004` | [`WORKLOG-20261010.md`](archive/worklog/WORKLOG-20261010.md) |
| 2026-10-09 | 3 | `261009.001-261009.003` | [`WORKLOG-20261009.md`](archive/worklog/WORKLOG-20261009.md) |
| 2026-10-08 | 10 | `261008.001-261008.010` | [`WORKLOG-20261008.md`](archive/worklog/WORKLOG-20261008.md) |
| 2026-10-07 | 9 | `261007.001-261007.009` | [`WORKLOG-20261007.md`](archive/worklog/WORKLOG-20261007.md) |
| 2026-10-06 | 7 | `261006.001-261006.007` | [`WORKLOG-20261006.md`](archive/worklog/WORKLOG-20261006.md) |
| 2026-10-05 | 16 | `261005.001-261005.016` | [`WORKLOG-20261005.md`](archive/worklog/WORKLOG-20261005.md) |
| 2026-10-04 | 8 | `261004.001-261004.008` | [`WORKLOG-20261004.md`](archive/worklog/WORKLOG-20261004.md) |
| 2026-10-03 | 2 | `261003.001-261003.002` | [`WORKLOG-20261003.md`](archive/worklog/WORKLOG-20261003.md) |
| 2026-10-02 | 8 | `261002.001-261002.008` | [`WORKLOG-20261002.md`](archive/worklog/WORKLOG-20261002.md) |
| 2026-10-01 | 1 | `261001.001-261001.001` | [`WORKLOG-20261001.md`](archive/worklog/WORKLOG-20261001.md) |
| 2026-09-30 | 3 | `260930.001-260930.003` | [`WORKLOG-20260930.md`](archive/worklog/WORKLOG-20260930.md) |
| 2026-09-29 | 5 | `260929.001-260929.005` | [`WORKLOG-20260929.md`](archive/worklog/WORKLOG-20260929.md) |
| 2026-09-28 | 6 | `260928.001-260928.006` | [`WORKLOG-20260928.md`](archive/worklog/WORKLOG-20260928.md) |
| 2026-09-27 | 6 | `260927.001-260927.006` | [`WORKLOG-20260927.md`](archive/worklog/WORKLOG-20260927.md) |
| 2026-09-26 | 4 | `260926.001-260926.004` | [`WORKLOG-20260926.md`](archive/worklog/WORKLOG-20260926.md) |
| 2026-09-25 | 9 | `260925.001-260925.009` | [`WORKLOG-20260925.md`](archive/worklog/WORKLOG-20260925.md) |
| 2026-09-24 | 1 | `260924.001-260924.001` | [`WORKLOG-20260924.md`](archive/worklog/WORKLOG-20260924.md) |
| 2026-09-22 | 3 | `260922.001-260922.003` | [`WORKLOG-20260922.md`](archive/worklog/WORKLOG-20260922.md) |
| 2026-09-21 | 12 | `260921.001-260921.012` | [`WORKLOG-20260921.md`](archive/worklog/WORKLOG-20260921.md) |
| 2026-09-20 | 2 | `260920.001-260920.002` | [`WORKLOG-20260920.md`](archive/worklog/WORKLOG-20260920.md) |
| 2026-09-19 | 3 | `260919.001-260919.003` | [`WORKLOG-20260919.md`](archive/worklog/WORKLOG-20260919.md) |
| 2026-09-18 | 7 | `260918.001-260918.007` | [`WORKLOG-20260918.md`](archive/worklog/WORKLOG-20260918.md) |
| 2026-09-17 | 2 | `260917.001-260917.002` | [`WORKLOG-20260917.md`](archive/worklog/WORKLOG-20260917.md) |
| 2026-09-16 | 2 | `260916.001-260916.002` | [`WORKLOG-20260916.md`](archive/worklog/WORKLOG-20260916.md) |
| 2026-09-15 | 7 | `260915.001-260915.007` | [`WORKLOG-20260915.md`](archive/worklog/WORKLOG-20260915.md) |
| 2026-09-14 | 2 | `260914.001-260914.002` | [`WORKLOG-20260914.md`](archive/worklog/WORKLOG-20260914.md) |
| 2026-09-13 | 7 | `260913.001-260913.007` | [`WORKLOG-20260913.md`](archive/worklog/WORKLOG-20260913.md) |
| 2026-09-12 | 17 | `260912.001-260912.017` | [`WORKLOG-20260912.md`](archive/worklog/WORKLOG-20260912.md) |
| 2026-09-11 | 11 | `260911.001-260911.011` | [`WORKLOG-20260911.md`](archive/worklog/WORKLOG-20260911.md) |
