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
| **HOP-3** | `3c13a6e30..fa786e7e9` | 1+1 | `6fae22ba2` (carry `a2c4435cc`) | PASS for c757 (LOST 0) | not yet (awaiting union) | not yet | — | — | **STOPPED 2026-12-27 at `fa786e7e9` (structural, 7 conflicts)** — `c75707e2f` union carried on `rebase-261227/carry` (formerly `hop3-c757`); D602 **APPROVED** 2026-12-27 for ping-pong re-cut; fresh session takes `NEXT-SESSION-PROMPT.md` |
| **HOP-4** | `fd36a77cf..96585a55b` | 6 | — | — | — | — | — | — | pending (final re-cut) |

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
