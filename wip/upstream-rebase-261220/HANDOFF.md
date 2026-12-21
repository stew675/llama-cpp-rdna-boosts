# HANDOFF — campaign complete, release pending maintainer sign-off

**Rewritten at the end of the HOP-12/HOP-13/FINAL RE-CUT session, 2026-12-20.** If this file and `LEDGER.md`
disagree, the ledger wins.

## 0. The one-line state

**Campaign `upstream-rebase-261220` is COMPLETE: HOP-0 … HOP-13 carried and green, the REQUIRED FINAL RE-CUT
is DONE at snapshot `6a72ead81` (11 commits newer than the original `18e1bd7e5`, #166–#176).  No release, tag,
`rdna-boosts` fork refresh or container publish was performed — those await the maintainer's explicit sign-off.**

| | |
|---|---|
| delivery set | FINAL re-cut on base `6a72ead81`, base_tree `ad1374cb99ebff22069537737abc469c39f47fc1`, **canonical tip `3784507d3308564fb2ef34d84ec79963008a82ac`**, **tree `9e8d095f499694ab497652ed1d7ba0204e2bca35` == carry tree**, 21 default blocks (20 official `0000`–`0019` + temporary `0300`), 0 optional; release string inherited `v20-c4b6890f8-r578` (no tag cut) |
| final upstream snapshot | `6a72ead81` (`origin/master`; `master` ff'd) — snapshot moved from `18e1bd7e5` to `6a72ead81` during the session (HOP-13) |
| carry branch | `rebase-261220/carry` @ `436e087ab994ad67988afe938140c1fcf74840c2` (tree `9e8d095f499694ab497652ed1d7ba0204e2bca35`), clean, build matches |
| set branch | `rebase-261220/set` @ `3784507d3308564fb2ef34d84ec79963008a82ac` (tree `9e8d095f…`, base `6a72ead81`) |
| up branch | `rebase-261220/up` @ `6a72ead8115d17ffe8d37bd32d49cd1135548f96` |
| carried | `c4b6890f8..6a72ead81`: 176 commits (HOP-1..HOP-13; `2d69dd657` #42 carried at HOP-1, skipped in HOP-3) |
| branch layout in `~/llama.cpp` | `master` = `6a72ead81`; `rebase-261220/up` = `6a72ead81`; `rebase-261220/carry` = `436e087ab`; `rebase-261220/set` = `3784507d3`; `rdna-boosts` untouched = `fe15904dd`; working tree clean on carry |
| delivery repo branch | `rebase-261220` (campaign records + final re-cut committed; `main` stable) |
| evidence | **final tree `9e8d095f499694ab497652ed1d7ba0204e2bca35`** recorded: validate-set, preserve, build, coherence `1c5d32ac537d`, KLD `0.000000/100.000%`, FA 7999/7999, MUL_MAT 3136/3136, MUL_MAT_FUSION 2096/2096, MUL_MAT_ID 1793/1793, iq2_s 49/49, width probe, gate-tq 18/18, mtmd/chat/batch/arg-parser/server-component/llama-archs/check-groups/gen-docs/offline-tests/shlib 16/16/check-module/tokenizer (REPORTED), `cross-arch-fingon`, `cross-arch-halo`, plus the two in-flight fixes. Earlier trees `59750de94`…`db9ae7934` also have evidence. |
| remotes | `fingon` (gfx1100) and `halo` (gfx1151) both at final carry `436e087ab` / tree `9e8d095f`, built and green (9B `aa6691ba9089`; FA 7943/7943; width probe PASS); personal fork backup branches `rebase-261220/carry` and `rebase-261220/up` pushed |

## 1. What was done this session

- **HOP-12 (`1e74fb875..18e1bd7e5`, 15 commits, #151–#165):** carried (`norm.cu` union `__launch_bounds__` +
  delivery template params; `mmq.cuh` iq2_xs union delivery 4-arg util funcs + D4 q8_0 vec_dot); all other
  commits auto-merged additive; guard PASS; build/ladder green (tree `98a0be0f`, carry `4ba3a272e`).
- **HOP-13 (`18e1bd7e5..6a72ead81`, 11 commits, #166–#176) — new upstream snapshot:** carried; `mmvq.cu` union
  kept all delivery MMVQ mechanisms and took upstream's shared `mmvq_has_fusion` + single inline launch;
  `mmq.cuh` iq2_s union as iq2_xs; all others additive (GPT-NeoX, Quark, OpenCL/hexagon/convert).
- **Two in-flight correctness fixes (HOP-13 tip commit in carry; block 0006 in set):**
  1. `common-rdna-host.cuh` `ggml_cuda_mm_scale_foldable`: routed `MUL_MAT_ID` per-tensor (scalar) NVFP4
     weight scales are declined (kernel indexes `x_scale[channel_x]` and asserts per-expert length); fixed the
     pre-existing HOP-11 upstream #33745 `gate_up_only` abort in `MUL_MAT_FUSION` (now 2096/2096).
  2. `mmvq-moe.cu`: added `GGML_CUDA_MMVQ_MOE_INSTANTIATE(GGML_TYPE_TQ1_0/TQ2_0)` — missing explicit
     instantiations left undefined symbols in `libggml-hip.so` from HOP-7's TQ union (GNU ld.bfd consumer link
     failure); `check-shlib-symbols` now 16/16 and `gate-tq` 18/18.
- **FINAL RE-CUT at `6a72ead81`:** 21-block chain reconstructed from HOP-7 set ownership + `recut-chain.py`
  (RECUT_DEFER_TSV 1 edge), tree byte-identical to carry `9e8d095f`; 3 HOP-13 attribution rows added to
  `patches/BLOCK-CLOSURE-ALLOW.tsv` (HOP-7 rows kept); patches/`rdna-boosts-all.patch`/`release.json`
  regenerated; `validate-set.sh` and all set checks PASS.
- **Final ladder:** local gfx1201, fingon gfx1100, halo gfx1151 all green on final tree `9e8d095f`; all PASS
  evidence recorded.  Full details and the HOP-12/13 conflict/fix record are in `LEDGER.md`.

## 2. Open items / what the maintainer should know before sign-off

- **Release is NOT cut:** no tag, no `rdna-boosts` fork refresh, no container publish; release string stays
  `v20-c4b6890f8-r578` unless the maintainer directs a new one.  `release.json` is at base `6a72ead81`, tip
  `3784507d3`, tree `9e8d095f`, 20 official + 1 temporary = 21 default, 0 optional.
- **D401 TQ:** delivery block `0009` remains the active TQ path; upstream CUDA/metal TQ additions are additive
  and inert on AMD; `gate-tq` 18/18 PASS.  No retirement.
- **D403 qwen4exp:** delivery graph kept; the op-level measurement of upstream `79513e8fb` strided-gate hunk is
  still owed (no TODO filed); qwen4exp MTP sidecar target text unchanged (`21760620d4ab` from HOP-9/11).
- **D407 OPEN:** upstream RDNA/CDNA sparse-tile FA enablement stays GCN-only/inert on RDNA per r401/D109.
- **Pre-existing known issues (not regressions):** `test-llama-archs gemma4` abort (INVARIANTS r486 item 4,
  reproduces on HOP-11 `6410c5db0`); `ctest test-tokenizers-ggml-vocabs` git-lfs pointer-file failure
  (environment-exempt, REPORTED); pytest absent (Python router tests not runnable; stdlib arm used).  Final
  tree was not re-gated through every model-level MANIFESTS gate (e.g. MTP four-axis, gate-hc-fusions,
  gate-ple-conv, gate-qsa, server gates); those were run at their HOPs on earlier trees and remain for the
  maintainer's release sign-off if a full pre-tag re-run is wanted.
- **Filesystem state:** `~/llama.cpp` clean on `rebase-261220/carry` @ `436e087ab`; `master` = `6a72ead81`;
  `rdna-boosts` untouched @ `fe15904dd`; no MERGE_HEAD/CHERRY_PICK_HEAD.  Personal fork backup branches
  `rebase-261220/carry`/`rebase-261220/up` pushed to `origin` (`stew675/llama.cpp`); delivery repo branch
  `rebase-261220` pushed to `origin`.
