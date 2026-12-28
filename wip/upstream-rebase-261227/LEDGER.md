# LEDGER — one row per hop

The record of the climb.  A hop is closed only when its row is complete (`PROCEDURE.md` §8).

**Policy: the gate ladder runs at the end of EVERY hop.**  Every PASS is recorded against the TREE
(`scripts/gate-evidence.sh record --tree <tree>`), so a later release re-runs only what the tree owes.

**Columns.** `guard` = `preserve.py`'s verdict (`PASS` / `LOST:n`).  `coherence` = same-seed greedy text hash
versus the previous hop's tree (`-c 4096 -n 24` Qwen3.5-4B Q8_0 3-GPU `-sm tensor`, no `-lv`), or `MOVED` + the
gate that sanctioned it.  `re-cut` = `–` (no structural stop) / `set==carry` / a defect reference.  `gates` = the
gates this hop ran.

| hop | carry range | commits | carry tree | guard | build | coherence | re-cut | gates | status |
|---|---|---|---|---|---|---|---|---|---|
| **HOP-0** | baseline `6a7539b8c` (r674) | – | `3a418d240` | – | ok (`all` at r674 release) | `7e6229b260f6` (4B Q8_0 3-GPU, `-c 4096 -n 24`) | – | inherited r674 release evidence | **DONE** (baseline) |
| **HOP-1** | `9c6a37dab..e7f360d90` | 15 | `845307a01` | PASS (0 LOST) | ok (`all`) | `7e6229b260f6` == HOP-0 | – (no re-cut) | KLD `0.000000 / 100.000 %`; FA `8062/8062` x3; coherence 1 GPU + 3-GPU; gpu-faults clean; T-3 shared files OK; evidence recorded on `845307a01` | **DONE** 2026-12-27 |
| **HOP-2** | `e7f360d90..3c13a6e30` | 14 | `f43133ac9` | PASS (0 LOST) | ok (`all`) | `7e6229b260f6` == HOP-1 | – (no re-cut) | KLD `0.000000 / 100.000 %`; FA `8095/8095` x3; MUL_MAT `4053/4053` ROCm0; width probe PASS; `gate-moe-cache-cli` arms A-E PASS (F pre-fix control SKIP: no pre-r507 binary); cross-arch fingon/halo build+coherence PASS; gpu-faults clean; T-3 shared files OK; evidence recorded on `f43133ac9` | **DONE** 2026-12-27 |
| **HOP-3** | `3c13a6e30..fd36a77cf` | 4 | `d3f65ddb2` (set/carry union at fa78; set tip `b1af49c60`) | PASS for c757 (LOST 0); preserve on union tree TBD | ok (`all`, set tree `d3f65ddb2`) | `7e6229b260f6` (1 GPU + 3-GPU tensor) | **re-cut at `fa786e7e9`, set==union tree `d3f65ddb2`** | KLD `0.000000 / 100.000 %`; BF16 candidate `0.000783 / 98.696 %`; MUL_MAT `4126/4126`; MUL_MAT_ID `1805/1805`; width probe PASS; validate-set/rung/credit/gen-docs/shlib/offline PASS; FA/gates see detail | **PARTIAL/DONE through `fa786e7e9` union + re-cut 2026-12-27; remaining `a83f1919f` + `fd36a77cf` pending** |
| **HOP-4** | `fd36a77cf..96585a55b` | 6 | `83bb8dc8` (final set/carry tree) | PASS (0 LOST) | ok (`all`) | `7e6229b260f6` == HOP-3 | **final re-cut at `96585a55b`** | guard PASS (FA 7742); build `all` rc 0; coherence 1 GPU + 3-GPU tensor; final-tree checks validate-set/rung/credit/gen-docs/shlib/offline/check-groups PASS; evidence see below | **DONE** 2026-12-28 |

---

## HOP-0 — baseline (r674, `6a7539b8c`)

| item | value |
|---|---|
| delivery release | `v20-9c6a37dab-r674` |
| delivery base / tip / tree | `9c6a37dab` / `6a7539b8c` / `3a418d240bc807831cc34eeebfbc3a6ee7e140e4` |
| blocks | 21 default = 20 official (`0000`–`0019`) + temporary `0300`; optional none |
| new upstream snapshot | `96585a55b` (`origin/master`, 2026-12-27, `96585a55b40f7262bffabb0093e13ed3de24f4e7`) |
| delta to carry | 39 commits, 118 files, +6 887 / −1 298 |
| shared files / wholesale conflicts | 37 / 11 |
| delivery repo branch | `rebase-261227` (keep `main` stable; merge at promotion) |
| `~/llama.cpp` at open | branch `rdna-boosts`, tip `6a7539b8c`, working tree clean; `master` ff'd `9c6a37dab..96585a55b` |

**Setup done at open (2026-12-27):**
- fetched `origin/master` (`9c6a37dab..96585a55b`, 39 commits), fast-forwarded local `master` to `96585a55b`;
- created `rebase-261227/up` = `96585a55b` (pristine snapshot) and `rebase-261227/carry` = `6a7539b8c`
  (r674 delivery tree, clean); `rdna-boosts` untouched at `6a7539b8c`;
- generated `CONFLICT-MAP.tsv` (37 shared files), `HOP-PLAN.tsv` (39 commits, 4 hops),
  `work/wholesale-merge-conflicts.txt` (11 conflicts) with `tools/scope.py`;
- copied and adapted `tools/{hop.sh,preserve.py,scope.py}` from `archive/work/upstream-rebase-261224/tools/`;
- wrote `README.md`, `PROCEDURE.md`, `HOP-PLAN.md`, `TRAPS.md`, `DECISIONS.md`, `LEDGER.md`, `HANDOFF.md`.

---

## HOP-1 — warm-up CPU/OpenCL/SYCL/Vulkan (`9c6a37dab..e7f360d90`) — DONE 2026-12-27

- **Commits:** 15 carried, all with `-x` trailers; carry tip `32f169297491ba0f4a0f797f15b335bf4ca3c700`,
  tree `845307a01204c2a140b8268772b48f7187ae481e`.
- **Conflicts:** one, `db5c03862` in `ggml/src/ggml-vulkan/vulkan-shaders/flash_attn_cm1.comp`: union —
  took upstream's `Lf[r + vec_idx] += float(Pf[vec_idx])` cast and kept the delivery's `col_live[col] = 1`
  liveness block; the other upstream cast (`Lf[r] += float(Pf)`) auto-merged.  No delivery line lost.
- **Guard:** `preserve.py --before 9c6a37dab 6a7539b8c --after e7f360d90 845307a01` **PASS** (LOST 0; FA 7742
  unchanged, files 1233, options 25, defines 244, env 722; 24 pre-existing unreachable tile instances noted).
- **T-3:** all 7 shared files touched in the hop have identical delivery `+/-` line multisets (`OK`).
- **Gates:** build `all` rc 0; coherence Qwen3.5-4B Q8_0 111 chars `sha=7e6229b260f6` on 1 GPU and 3-GPU
  `-sm tensor` (`-c 4096 -n 24`, no `-lv`) == HOP-0; canonical `gate-prefill-logits.sh` **0.000000 /
  100.000 %** (Qwen3.8-27B Q8_0, GPU faults clean); `test-backend-ops -o FLASH_ATTN_EXT` **8062/8062** x3 ROCm
  backends; `check-gpu-faults.sh` clean.  Evidence recorded for tree `845307a01204c2a140b8268772b48f7187ae481e`:
  `coherence`, `gate-prefill-logits`, `flash-attn-op-matrix`.
- **Cross-arch:** not run — hop touched no HIP/CUDA kernel or default-on HIP path (OpenCL/SYCL/Vulkan, CPU
  arch asm, gemma4 split graph, server/mtmd/tests); `gemma4.cpp` change is a multi-device contiguity fix.

---

## HOP-2 — SYCL/OpenCL/Vulkan, granite residual skip, `--moe-cache-fit` fix, CUDA strided-batched GEMM (`e7f360d90..3c13a6e30`) — DONE 2026-12-27

- **Commits:** 14 carried, all with `-x` trailers; carry tip `8d23049703a6a253157e3b95d4aaad0bf8ad26ce`,
  tree `f43133ac90da80325f5c61878d6f574788cea75a`.
- **Conflicts:** none (all auto-merged).  Key shared-file semantic checks (T-3): `common/common.cpp`
  (`3bc92c891` 8-retry MoE-cache-fit loop + larger reduction present, delivery `common_moe_cache_fit`
  upstream-cache-dormant hunk kept; D402); `src/llama-graph.cpp` (`358311e5f` granite `f_embedding_scale != 1.0f`
  condition present); `ggml/src/ggml-cuda/mm.cu` (`3c13a6e30` `cublasGemmStridedBatchedEx` per-dim-3 hunk present
  in the delivery void-impl; delivery MMQ/MMB/quantize paths untouched); `tests/test-backend-ops/gemm.cpp` new
  BF16 broadcast dim-3 case present (line 2003); SYCL/OpenCL/Vulkan and attention/gemm test additions present
  with delivery cases preserved.  T-3 delivery line multisets identical on all 37 shared files.
- **Guard:** `preserve.py --before e7f360d90 32f169297 --after 3c13a6e30 8d2304970` **PASS** (LOST 0; FA 7742,
  files 1233, options 25, defines 244, env 722; 24 pre-existing unreachable tile instances).
- **Gates:** build `all` rc 0; coherence Qwen3.5-4B Q8_0 `111 chars sha=7e6229b260f6` (3-GPU `-sm tensor`,
  `-c 4096 -n 24`, no `-lv`) == HOP-1; canonical `gate-prefill-logits.sh` **0.000000 / 100.000 %**
  (Qwen3.8-27B Q8_0, GPU journal clean); `test-backend-ops -o FLASH_ATTN_EXT` **8095/8095** x3 ROCm backends;
  `test-backend-ops -b ROCm0 -o MUL_MAT` **4053/4053** (includes the new strided-batched dim-3 case);
  `test-logits-width-probe` P=4096/512 KV=q8_0 4B `width_purity=PASS` (worst maxdiff 0);
  `gate-moe-cache-cli.sh` arms A-E **PASS 42/42** (F pre-fix control **SKIP**: no pre-r507 build available, E3
  non-vacuity PASS; log `/tmp/gate-moecache-hop2.log`); `check-gpu-faults.sh` clean.
- **Cross-arch:** `fingon` (gfx1100) fetched bundle, whole-set `all` build rc 0, coherence 9B Q8_0
  `116 chars sha=0fcee4c7c9cb`; `halo` (gfx1151) fetched bundle, whole-set `all` build rc 0, coherence 4B Q8_0
  `111 chars sha=7e6229b260f6`.  Evidence recorded for tree `f43133ac90da80325f5c61878d6f574788cea75a`:
  `coherence`, `gate-prefill-logits`, `flash-attn-op-matrix`, `mul-mat-op-matrix`, `width-probe`,
  `gate-moe-cache-cli`, `cross-arch-coherence`.

---

## HOP-3 — STOPPED at `fa786e7e9` (structural conflict) — 2026-12-27

**Carried on `rebase-261227/carry` (also branch `rebase-261227/hop3-c757`, tip `a2c4435cc`,
tree `6fae22ba2cf7e8810c18826d17acb8cdbae8cd9a`; guard PASS, LOST 0):** `c75707e2f` (CUDA skinny mul_mat,
NVIDIA-only) was resolved cleanly by union: `ggml/src/ggml-cuda/mm.cu` gained `#include "mm-small-m.cuh"` and upstream's
`GGML_CUDA_CC_IS_NVIDIA(cc)` gemv16/small-M dispatch block placed after the delivery MMB block and before
`ne67_mmvf`/`use_mmq_few`, keeping every delivery MMB/MMQ/MMF/MMQ-few band and `mm-small-k.cuh` include.
Resolution tree `6fae22ba2cf7e8810c18826d17acb8cdbae8cd9a`; `preserve.py --before 3c13a6e30 8d2304970 --after
c75707e2f a2c4435cc` **PASS** (LOST 0, FA 7742, files 1233, options 25, defines 244, env 722).  **Not yet
built/validated** — the hop stopped on the next commit; it will be built and validated as part of the
`fa786e7e9` ping-pong union (or first on the union tree).  Carry is at `a2c4435cc`, clean; `rebase-261227/up` is
at `fa786e7e9`.  **D602 APPROVED 2026-12-27**: proceed with the ping-pong re-cut at `fa786e7e9` and the BF16
activation union/cleanup.  See `NEXT-SESSION-PROMPT.md`.

**Structural conflict at `fa786e7e9` (`--act-type bf16`, 24 files, 20 shared):** 7 content conflicts on the
carry branch — `src/llama-context.cpp`, `src/llama-context.h`, `src/llama-cparams.h`,
`src/models/delta-net-base.cpp`, `src/models/qwen35.cpp`, `src/models/qwen35moe.cpp`,
`src/models/qwen4exp.cpp` (`mm.cu` auto-merged after the `c757` resolution).  The conflicts are structural, not
few-line unions:

- `src/llama-context.cpp`: upstream splits `graph_reserve` into `graph_build_reserve` + wrapper and adds
  `act_type_req/act_type`; the delivery's `graph_reserve` carries `packed_kq_mask`, `reserve_injection`, `lane`
  and the node-budget check + two-lane scheduler reset.  Union requires porting the upstream split inside the
  delivery signature/body.
- `src/models/qwen4exp.cpp`: upstream's `qwen4exp_compute_type`/`to_type` BF16 activation plumbing conflicts
  with the delivery's fused HC mixer/residual paths, its `build_layer_ffn(cur, il, cur_full, reduce_scatter)`
  signature and its own `build_qsa_sel`/`build_qsa_sel_no_mem` region — the delivery graph is the default
  (D403) and must not be replaced; the upstream BF16 capability must be added around it.
- `src/models/delta-net-base.cpp`: upstream BF16 `win` cast + `cols = concat(win, x, 1)` conflicts with the
  delivery's commented/reshaped conv-window path; union must keep the delivery snap path and add the BF16 cast.
- `src/models/qwen35.cpp` / `qwen35moe.cpp`: upstream adds the logits-F32 `ggml_set_compute_type`/LM-head block
  at the MTP head; delivery's MTP/draft graph must be checked so the block is not duplicated/lost.
- `llama-context.h` / `llama-cparams.h`: additive `act_type_msg` / `act_type_req`+`act_type` fields — simple
  appends after delivery fields.

This is the structural stop named in `README.md` §2(a)/`TRAPS.md` T-300.  Per the maintainer's ping-pong
procedure, the next step is to move pristine `rebase-261227/up` to `fa786e7e9` (already there) and re-cut the
delivery blocks onto it one at a time, resolving each block's conflicts with the delivery approach as priority
and upstream's BF16 activation capability added around it, then validate the full delivery feature set and re-cut
the delivery patch set at that baseline.  **That re-cut/union is an OPEN maintainer decision (D602) — no
delivery patch file or `release.json` was changed.**


## HOP-3 — ping-pong re-cut at `fa786e7e9` and BF16 activation union (D602 APPROVED) — DONE 2026-12-27 (remaining HOP-3 commits pending)

- **Method.**  Ping-pong per `PROCEDURE.md` §6: `rebase-261227/set` created fresh from pristine
  `rebase-261227/up` (`fa786e7e9`) with `RDNA_ALLOW_NEW_TREE=1 RDNA_BRANCH=rebase-261227/set
  scripts/apply-all.sh ~/llama.cpp ~/llama-cpp-rdna-boosts`; strict `git am` failed at block 0000, the series
  retried with `git am -3`, and every block conflict was resolved in the source tree (never by editing a
  committed `.patch`).  Conflicts resolved by union: block 0000 (`flash_attn_cm1.comp` cast/liveness,
  `graph_build_reserve`/`graph_reserve` split kept with delivery `packed_kq_mask`/`reserve_injection`/`lane`
  and node-budget + two-lane reset, qwen4exp compute-type), 0003 (`flash_attn_cm1.comp` if/cast), 0004
  (`kq_mask_packed_reachable` declaration), 0007 (`qwen4exp` pin comment), 0012 (mm.cu include + dispatch,
  `llama-context.cpp` graph split, `llama-cparams.h` fields, `delta-net-base.cpp` BF16 window cast + delivery
  conv path, `llama-context.h` signature, `qwen4exp.cpp` compute-type/fused HC/`build_layer_ffn`/`build_qsa_sel*`),
  0013 (`qwen35`/`qwen35moe` MTP logits F32 + delivery `mtp_draft` branch), 0014/0018 (`common.h` fields),
  0019 (`llama-context.h` kq comment).
- **BF16 union/cleanup (D602).**  `resolve_act_type()` no longer declines tensor-like splits (`-sm tensor` and
  `-sm relaxed-tensor` use the Meta all-child `supports_op` probe); delivery host-MoE tiers and the delivery MoE
  arena are supported via `llm_graph_f32_act()` (only upstream dormant `moe_cache_size > 0` declines); two-lane
  `-tlp`, KV window/streaming/attendance, multi-device `-sm layer` and MTP contexts carry the resolved type; clean
  documented WARN declines remain for unsupported arch, LoRA, eval callbacks, un-offloaded KV, CPU layers,
  non-LoRA host-memory matmul weights and upstream `llama_moe_cache`.  F32-only delivery BF16 paths are guarded
  off on BF16 operands (MMB BF16-dense/FP8/I8/NVFP4 reject BF16 src1/dst; BF16 producer/src1 cache require F32;
  qwen4exp fused `ggml_hc_mix`/`ggml_hc_combine` require F32 streams and fall back to upstream's BF16 unfused
  chain); `GGML_CUDA_MMB_HC16` stays opt-in OFF and the other BF16 switches stay independently selected.
  `ggml_cuda_mul_mat_via_type` now also yields MMB's pool-stack caches (`ggml_cuda_mmb_yield_caches`) after its
  inner F32 matmul, fixing a `Qwen3.8-27B-Q8_0` BF16 prefill `pool free OUT OF ORDER` abort (isolated by
  `GGML_CUDA_MMB=0`).  BF16 remains opt-in/default F32; numeric register row `r675-act-type-bf16` records the
  canonical candidate point **0.000783 mean KLD / 98.696 % same-top-p** (base PPL 5.9322).
- **Re-cut.**  `patches/` + `rdna-boosts-all.patch` regenerated with `scripts/make-patches.sh ~/llama.cpp
  fa786e7e9 <set-tip>`; `release.json` derived with `scripts/make-release.sh --base fa786e7e9 --base-tree
  333dc63d1f9df1617629ee63e9ba4f5a3db38c69 --release v20-fa786e7e9-r675 --fork ~/llama.cpp`: derived tip
  **`7fdb4fafd`**, tree **`d3f65ddb27e0be2a851e00b125c5c83cb3a84339`** (set branch tip `b1af49c60`), 20 official
  + 1 temporary = 21 default blocks, 0 optional, block structure unchanged.  Campaign branch only: no
  release/tag/push/containers/main merge.
- **Validation on tree `d3f65ddb27e0be2a851e00b125c5c83cb3a84339` (gfx1201 / ROCm 10.2).**  Whole-set `all`
  build rc 0; default coherence Qwen3.5-4B Q8_0 `111 chars sha=7e6229b260f6` 1-GPU and 3-GPU `-sm tensor`;
  canonical `gate-prefill-logits.sh` **0.000000 / 100.000 %**; BF16 candidate canonical point **0.000783 /
  98.696 %** PASS; `test-backend-ops -o MUL_MAT` **4126/4126**, `-o MUL_MAT_ID` **1805/1805**;
  `test-logits-width-probe` P=4096 ub=512 q8_0 `width_purity=PASS` (flat + boundary maxdiff 0);
  `FLASH_ATTN_EXT` matrix log `/tmp/fa_rocm0.log` (see final gate row below); BF16 on/off arms pass for
  dense/FA/GDN (Qwen3.5-4B), qwen35moe (Qwen3.6-35B-A3B), qwen4exp (Qwen4-35B-A3B IQ4_XS, 1/2-device tensor/layer,
  KV window, attendance pool), Flash-Next GSQ-RCO IQ3_S (2-device tensor + `-ncmoe`) and Qwen3.8-27B NVFP4;
  `--act-type`/`LLAMA_ARG_ACT_TYPE` precedence verified; `-tlp` with `-ot` disabling pipeline parallelism logs
  `two-lane prefill enabled` under BF16; delivery-switch off arms (`GDN_CHUNKED_BF16=0`, `MMB_BF16_DENSE=0`,
  `HC_MIX_BF16=0`, `BF16_PRODUCER=0`, `BF16_SRC1_CACHE=0`, `HC_BLK16=1`/`RES16=1`, `MOE_AMAX_SKIP=1`,
  `FUSE_GATE_BETA_BF16=0`) exit 0.  `validate-set.sh` PASS (strict 21/21 fresh tarball, tree match, closure 17
  within 32, syntax 73, rung 0 unexplained, hub churn OK, numeric 68 rows); `check-rung-file-sets.py` OK (0
  unexplained / 0 moved / 0 new); `check-credit.sh` PASS (66 handles / 258 rows / 0 debt); `check-gen-docs.sh`
  PASS; `check-shlib-symbols.sh` 16/16; `check-offline-tests.sh` PASS (4 env-exempt).  Additional gates:
  `gate-lora-fusion` PASS, `gate-two-lane-prefill` PASS 14/14, `gate-moe-residency-repro --quick` PASS,
  `gate-fusion-alias-copy` PASS.  **OPEN BLOCKERS (red, unchecked):** `gate-hc-base-copy` FAIL — default
  text anchor moved `a6aa7c878368` vs `e52f27fb3492` and census dead=40/551.1 MiB retained 619.2/649.6 MiB
  per device > 512 MiB with `hc=0 mmb=2 bf16=1` (cache-off 569.2/599.6 MiB); must attribute against the new
  upstream base/HOP-2 vs r674 before any anchor/code change; `gate-gdn-epi` FAIL only in `merged` arms
  because the default 35 063 MiB Qwen4 Q8_0 OOMs a 32 GiB card (`f32`/`q4k` arms pass `22bfcf93c0ab` at
  ub 2/4/8/512) — environment, not code.  `gate-hc-fusions`, `gate-kv-residency`,
  `gate-prefill-fairness`/`duty` not run; `gate-fast-topk-penalties` pending `fd36a77cf`.
- **Record commits on delivery repo `rebase-261227`:** BF16 union/cleanup + records (see WORKLOG 261227.039,
  INVARIANTS r675, GREEDY-PURITY §137, ENVIRONMENT/DIAGNOSTIC §4, numeric register row `r675-act-type-bf16`,
  `patches/README.md` 261227.039).  Evidence recorded with `scripts/gate-evidence.sh record --tree
  d3f65ddb27e0be2a851e00b125c5c83cb3a84339` (see HANDOFF).  **Next:** carry remaining HOP-3 commits `a83f1919f`
  (nvcc unroll workaround; compiler guard must not change HIP codegen) and `fd36a77cf` (sampling top-k from
  logits; keep delivery exact top-k fast path; run `gate-fast-topk-penalties.sh`), then HOP-4 `fd36a77cf..96585a55b`
  and final re-cut.


---

## HOP-3 remaining (`a83f1919f`, `fd36a77cf`) -- DONE 2026-12-28

- `rebase-261227/carry` rebuilt from pristine `fa786e7e9` + the r676 block set (set tree `1339d5f6...`).
- **`a83f1919f`** (nvcc unroll workaround): `fattn-common.cuh` conflict resolved by keeping the delivery BF16 tile-load
  zero block and adding `(void) 0;`; all 12 workaround sites present; `preserve.py --before fa786e7e9 c4afff869
  --after fd36a77cf HEAD` PASS (LOST 0, FA 7742, files 1233, options 25, defines 244, env 722).  Whole-set `all`
  build rc 0; FA op matrix 8095/8095 x3; canonical KLD 0.000000/100%; width probe P=4096 ub=512 q8_0 PASS.
- **`fd36a77cf`** (sampling top-k from logits): `common/sampling.cpp` union keeps the delivery fast path/penalty
  arm/census and `GGML_LF_FAST_TOPK=0` full oracle; upstream `k_first` / `common_sampler_top_k_logits` is used only
  when `!fast && fast_k > 0`; `gate-fast-topk-penalties.sh` PASS after adding the missing `ROCBLAS_USE_HIPBLASLT=0`
  fresh-process pin (T-23; measured flakiness without it).  `test-sampling`/`test-backend-sampler`/`test-chat` PASS.
- `preserve.py` PASS; FA 7742 unchanged; coherence `7e6229b260f6` (1 GPU + 3-GPU tensor).

## HOP-4 (`fd36a77cf..96585a55b`, 6 SYCL/OpenCL/GDN commits) -- DONE 2026-12-28

- All 6 carried cleanly (`4eb33e71b`, `4c6c272c6`, `b8f8ff2d6`, `6ef95e020`, `27f9abaa5`, `96585a55b`);
  `preserve.py --before fd36a77cf 85ed6e556 --after 96585a55b HEAD` PASS (LOST 0, FA 7742).  Whole-set `all` build
  rc 0; coherence `7e6229b260f6` (3-GPU tensor).

## Blockers resolved (2026-12-28)

1. **`gate-hc-base-copy`**: r674 reproduces the failure byte-for-byte -> pre-existing delivery history, not the
   re-base.  Release bisect attributes the text anchor moves (`e52f27fb3492` -> `f9f7ff2685ed` at r537 PR #513 ->
   `35bf3ef78c6c` at r567 audit A2 -> `a6aa7c878368` at r584 issue #592) and the census dead pile to r549 PR #550's
   eager `pool_stack_kill` on overlap invalidation (r548 passes; r549 reads `dead=57/573.9 MiB`).  Fixed in block
   `0006`: zombie-mark + per-stream best-fit buffer reuse, foreign streams never killed, all released at graph end.
   Gate ANCHOR updated to `a6aa7c878368` with attribution chain; full gate PASS (`mmb=4 bf16=1 dead<=1`, retained
   123.1/123.1/114.1 MiB/dev; cache-off `bf16=0`; `MUL_MAT_ID` 119/119).  Evidence recorded on tree `1339d5f6...`.
2. **`gate-gdn-epi`**: PASS with `GPU_MERGED=0,1,2` (Qwen4 Q8_0 56.7 GiB loads across 3 cards; merged decode/verify
   lines fire; on/off text identical `460950466c59`/`1930cee16d4c`).  Evidence recorded on `1339d5f6...`.
3. **Unrun gates**: `gate-hc-fusions` PASS (hard arms `446 2913056a7b48`, all censuses green), `gate-kv-residency`
   PASS (window/stage/pool/multi-device `5fe6a1bd77a4`), `gate-prefill-fairness` PASS (dense 4B full), `gate-prefill-duty`
   PASS (dense 4B full); all recorded on `1339d5f6...`.

## FINAL RE-CUT at `96585a55b` (2026-12-28, release `v20-96585a55b-r677`; awaiting maintainer approval)

- Set chain rebuilt on pristine `96585a55b`: block `0000` and `0014` conflicts resolved to the proven carry union;
  `tests/test-backend-ops/recurrent.cpp` upstream HOP-4 GDN cases mapped to the delivery `test_gated_delta_net`
  signature (`K=1` explicit, `correlated`/flags/g_min restored), fixing `test-backend-ops-groups` (`K=0` assert);
  `test-backend-ops --check-groups` PASS 41 244.  Set tip `a02ef6e47`, tree
  `83bb8dc837e473ca18a4c1e861b620f4b2fc17fc` == carry tree; `release.json`: base `96585a55b`, base_tree
  `df62369cce6e7bd3ca402a48988487746f25455c`, derived tip `b72faa48b`, tree `83bb8dc837e473ca18a4c1e861b620f4b2fc17fc`,
  20 official + 0300 = 21 default, 0 optional.
- Final-tree checks: `validate-set.sh` PASS (strict 21/21 fresh tarball, tree match, whitespace OK, rung 0
  unexplained/moved/new, closure 17 within 32, syntax 73 within 76, credit 0 debt, numeric 68 rows),
  `check-rung-file-sets.py` OK, `check-credit.sh` PASS, `check-gen-docs.sh` OK, `check-shlib-symbols.sh` 16/16,
  whole-set `all` build rc 0, coherence `7e6229b260f6` (1 GPU + 3-GPU tensor), canonical KLD 0.000000/100%,
  FA 8095/8095 x3, width probe PASS, `gate-fast-topk-penalties` PASS, `test-sampling`/`test-backend-sampler`/
  `test-chat` PASS, `check-offline-tests.sh` PASS (4 env-exempt), `test-backend-ops --check-groups` PASS.
- **No release, tag, push, fork refresh, container publish or `main` merge.**  Promotion is the maintainer's
  decision (`DECISIONS.md` D603 open).
