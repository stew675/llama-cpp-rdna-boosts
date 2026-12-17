# HANDOFF — read this first in a new session

**Rewritten at the end of every session.** If this file and `LEDGER.md` disagree, the ledger wins and this file
is stale — fix it before starting.

---

## 0. The one-line state

**Campaign opened 2026-12-16 on branch `rebase-261216` of the delivery repo. New upstream snapshot `c4b6890f8`
(348 commits ahead of base `8e821c729`). HOP-0..HOP-10 are DONE (299/348 commits). HOP-10 closed 2026-12-17**
(35 commits `f5b4584c7..c873d177e` carried; width-purity regression fixed in the delivery verify-band Q8_1 norm
fusions, upstream crop `c34136877` kept). Next: **HOP-11 `c873d177e..191ce2bbe` (30 commits, #301–#330)**.

| | |
|---|---|
| carry tip | `2959a86efbaee1105d9c2648c2d292ae62327d34`, tree `71fce1bc35ba287bb06d323ab3ecdffc03851a02`, clean, build matches |
| delivery set | re-cut on `c873d177e`: `rebase-261216/set` tip `a9aafa115`, tree `71fce1bc`; `patches/` 21 blocks, `release.json` base `c873d177e`, derived tip `bf67005c3`, tree `71fce1bc`, release string inherited `v20-8e821c729-r545`; 20 official `0000`–`0019` + temporary `0300`, no optional |
| new upstream snapshot | `c4b6890f8` (`origin/master`, 2026-12-16) |
| campaign branches (in `~/llama.cpp`) | `rebase-261216/carry` = `2959a86ef` (tree `71fce1bc`, clean); `rebase-261216/up` = `c873d177e`; `rebase-261216/set` = `a9aafa115` (tree `71fce1bc`); `rdna-boosts` untouched |
| delivery repo branch | `rebase-261216` (keep `main` stable; merge back only at the end) |
| remote boxes | halo/fingon branch `hop10b-check-261216` @ `2959a86ef` (tree `71fce1bc`, builds rc 0, 9B `aa6691ba9089`); older `hop10-check-261216` still at `2addad486` |
| evidence | all HOP-10 PASSes recorded for full tree `71fce1bc35ba287bb06d323ab3ecdffc03851a02` (`coherence`, `gate-prefill-logits`, FA/MUL_MAT/MUL_MAT_ID/touched ops, `gate-tq`, `gate-qsa-multiseq-purity`, `gate-qwen4exp-quant-coherence`, `gate-ple-conv`, `gate-norm-rows-alias`, `gate-meta-slot`, `gate-hc-fusions`, `gate-mixed-kv`, `gate-spec-purity`, `check-shlib-symbols`, `cross-arch-9b`, `gpu-faults`, `validate-set`, `check-rung-file-sets`, `check-block-closure`, `check-credit`) |

## 1. THE NEXT ACTION — HOP-11 (`c873d177e..191ce2bbe`, 30 commits) — carry, resolve, build, ladder, close

Read `LEDGER.md` HOP-10 close and `DECISIONS.md` / `TRAPS.md` as needed. HOP-11 is **carry-only** unless a
structural stop appears (HOP-12 is the next REQUIRED re-cut). Setup:

```bash
cd ~/llama.cpp
git status                       # clean, on rebase-261216/carry @ 2959a86ef
git rev-parse --verify 191ce2bbe^{commit} || git fetch origin   # fetch only if missing; do NOT push
git branch -f rebase-261216/up 191ce2bbe
git merge-tree --write-tree --name-only rebase-261216/carry 191ce2bbe \
  | awk 'NR==1{next} /^$/{exit} {print}' > \
  ~/llama-cpp-rdna-boosts/wip/upstream-rebase-261216/work/hop-11-conflicts.txt
wc -l < ~/llama-cpp-rdna-boosts/wip/upstream-rebase-261216/work/hop-11-conflicts.txt
git rev-list --count c873d177e..191ce2bbe   # expect 30
wip/upstream-rebase-261216/tools/hop.sh c873d177e..191ce2bbe \
  # (run from the delivery repo path, or invoke the script with its absolute path; it operates in ~/llama.cpp)
```

HOP-11 risks (from `HOP-PLAN.md`):
* `d316259b1` share a draft context's compute buffers with its target — `llama-context`, `ggml-alloc`,
  `ggml-backend`; block `0013`/`0019` draft ownership vs delivery MTP; **T-87**. Union, never replace the
  delivery's draft-context adoption rule.
* `f8b2ea0be` use prefill scratch as MoE cache during decode — upstream MoE cache stays separate/dormant
  (**D302**); keep delivery's two adaptations (`llm_split_mode_is_tensor_like`, grep `sel` cross-check).
* `94f0743eb` CPU quantized/asymmetric KV tiled FA — keep `gate-mixed-kv` parity.
* `96ffc6887` fuse BF16 residual into MMVQ/MMVF — `fusion.cu` stays deleted (port into
  `ggml-cuda-try-fuse.cu`, **T-80**); BF16 first-class (**T-82**), keep HOP-8 BF16-result convention.
* `3f4c934b9` BF16 for `SSM_CONV` and q/k/v of `GATED_DELTA_NET` — 13 shared files; delivery GDN/BF16 union;
  run op matrix + `gate-gdn-epi.sh` (`gate-ple-conv`, `gate-hc-fusions` if touched).
Also watch `d27708782` (BF16 RMS_NORM rows 2049–4096) and any `norm.cu` change: re-run the width probe /
`gate-spec-purity` if the verify-band norm path is touched.

Then the per-hop ladder (PROCEDURE §5.1): build `all`, coherence 4B Q8_0 3-GPU seed42 (expect
`1c5d32ac537d` unless a sanctioning gate moves it), `gate-prefill-logits.sh` canonical (expect 0.000017 /
99.922%), `test-backend-ops` FLASH_ATTN_EXT + touched ops, the gates AGENTS.md names for what changed,
cross-arch 9B on halo/fingon (expect `aa6691ba9089`), `check-shlib-symbols.sh`, `check-gpu-faults.sh`, and
record every PASS with `scripts/gate-evidence.sh record --tree <full tree>`. Then close HOP-11 in `LEDGER.md`,
rewrite this file for HOP-12 (`191ce2bbe..c4b6890f8`, 18 commits, REQUIRED final re-cut), add a WORKLOG entry
on the real date (roll the day over to `archive/worklog/WORKLOG-20261217.md` if a new day), and commit the
campaign records on delivery branch `rebase-261216`.

## 2. HOP-10 fix detail (kept for reference)

* Root cause: `ggml_cuda_op_add_rms_norm_q8_1` / `ggml_cuda_op_rms_norm_q8_1` (verify-band Q8_1 norm fusions)
  had no `graph_optimize` alloc deps and no memory-range check. The allocator's last-use rule is computed on
  the UNFUSED graph, so the crop commit `c34136877` (kept) changed buffer packing and the fused kernel's MUL
  output partially overlapped an ADD operand it reads (W=8 measured `dst = b + 138240`; rows 6/7 raced across
  thread blocks).
* Fix blocks: `0007` (`norm_q8_1_ranges_ok()` + `add_rms` check + `ggml-backend-impl.h` include in `norm.cu`),
  `0011` (check in `ggml_cuda_norm_q8_1_try_fuse`), `0016` (`graph_optimize` alloc deps for both patterns in
  `ggml-cuda.cu`). All fusions still fire (0 declines after deps). Details appended to
  `work/hop-10-width-purity-finding.txt`; `gate-mixed-kv.sh --build` must be run with `LLAMA_SRC=~/llama.cpp`
  (the default `~/llama-scratch` is a stale separate tree, NOT the current source).
* Recut caveat for maintainer sign-off before any release/tag/push: 12 files deferred wholesale to block 0000,
  82 file-set rows in `patches/FILE-SET-RETIREMENTS.tsv` + 227 closure rows in
  `patches/BLOCK-CLOSURE-ALLOW.tsv`; final tree byte-identical to carry. Do not release/tag/push without sign-off.

## 3. Standing rules (short form)

* **Delivery wins unless a measurement says otherwise**; union is default; never `--ours`/`--theirs` a region;
  never drop delivery code without asking. `fusion.cu/.cuh` stay deleted (port upstream hunks into
  `ggml-cuda-try-fuse.cu`, T-80). Upstream MoE cache stays separate/dormant (D302). `qwen4exp` delivery wins
  (D303). `0301` retired (D301). BF16 first-class (T-82), keep HOP-8 BF16-result convention.
* Text/hash arms: no `-lv`; census arms: `-lv 4`; never `-lv 3`. Pin `HIP_VISIBLE_DEVICES` (incl.
  `gate-hc-fusions` 3-GPU). Cap blocking commands with `timeout`. `llama-cli` always `--single-turn
  --no-display-prompt`. Never push upstream; only the personal fork `stew675/llama.cpp` (not on this branch's
  hop work).
* Preserve HOP-6..HOP-10 unions: scheduler `hv_tensor_split_ids`; per-split copy-name parser; server tool-text
  guards; MMVF `ne11_mmvf`+`nchannels_y`; signed-Q8 `mmq_i8x4`; `STOP_TYPE_LIMIT_CONTEXT`; EAGLE3/DFLASH-only
  encoder-width guard; convert-scratch+prop_extra; norm `has_dst16`+`T_convert`; type-aware tile config/GQA-6
  q8_0; NCCL fallback+small heuristic+`nchannels_y`; HOP-9 shared headers
  (`ggml-cuda-instrument.cuh`/`mm.cuh`/`mmq-config.cuh`/`fattn-vec-quant.cuh`/CMake FA_QUANTS); HOP-10
  `common.cuh` split into `common-{arch,context,fastdiv,float,launch,math,reduce}.cuh`, BF16 rope/CPY union,
  RDNA2 MMVQ NAVI21 + RDNA3_5/RDNA4_M split, staged uploads; verify-band norm Q8_1 alloc deps + range net.
* Owed/follow-up items filed in `TODO.md` (2026-12-17): `#475` `test-backend-sched` view case; `#476` D303 PLE
  direct-conv measurement; `#477` D303 QSA row-list measurement; `#478` clef-2 text gap; `#479` HOP-10 re-cut
  attribution sign-off + `patches/README.md` block notes; `#480` `gate-gdn-epi` Q4_K model arm; `#481`
  `gate-moe-promise.sh` fault arm (pre-existing); `#482` final re-cut `check-gen-docs.sh`. Also `TODO #443`
  (`gate-arch-variants.sh` at the next major checkpoint) and `#474` (correctness audit) remain pre-existing.
  D304 is resolved. Fingon gfx1100 9B arm CLOSED.
* `~/llama.cpp` clean on `rebase-261216/carry` @ `2959a86ef`; `rebase-261216/set` @ `a9aafa115` (same tree
  `71fce1bc`). Temporary: local branch `hop10b-check-261216` (at `2959a86ef`), `~/llama-scratch` at a stale
  tree, `/tmp/hop10b-*` logs; do not confuse `rebase-261216/raw` or scratch with `set`.
