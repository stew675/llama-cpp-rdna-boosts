# HANDOFF — read this first in a new session

**Rewritten at the end of every session.** If this file and `LEDGER.md` disagree, the ledger wins and this file
is stale — fix it before starting.

---

## 0. The one-line state

**Campaign opened 2026-12-16 on branch `rebase-261216` of the delivery repo.** New upstream snapshot
`c4b6890f8` (348 commits ahead of base `8e821c729`). **HOP-0..HOP-9 are DONE** (264/348 commits). **HOP-10 is
IN PROGRESS, recut DONE, ladder RUN, but BLOCKED on a width-purity regression** (35/35 commits `f5b4584c7..c873d177e`
carried; 299/348 total): carry tip `2addad486c5bde622275d16ed9cf9a12b846f486`, tree
`41e70b45c2685cfe053aebad8a0c614de2256281`. `preserve.py` PASS; `all` build ok; coherence 4B Q8_0 3-GPU
`-sm tensor` seed 42 `1c5d32ac537d` == HOP-9; KLD 0.000017 / 99.922%; op matrices/gates green (see §3);
**`gate-mixed-kv.sh --build` FAILS its q8_0/q8_0 width-purity arm** on tree `41e70b45c`. Do NOT close HOP-10.

| | |
|---|---|
| delivery set | re-cut on base `c873d177e`: patches/ 21 blocks, release.json base `c873d177e`, derived tip `c58f4c8c2`, tree `41e70b45c`, release string inherited `v20-8e821c729-r545`, 20 official `0000`–`0019` + temporary `0300`, no optional, no `0301` (WORKLOG 261217.003's `05c4bd1fa` was stale; fresh derivation reads `c58f4c8c2`) |
| new upstream snapshot | `c4b6890f8` (`origin/master`, 2026-12-16) |
| campaign branches (in `~/llama.cpp`) | `rebase-261216/carry` = `2addad486` (tree `41e70b45c`, build matches, clean); `rebase-261216/up` = `c873d177e`; `rebase-261216/set` = `da4869356` (tree `41e70b45c`); `rdna-boosts` untouched |
| delivery repo branch | `rebase-261216` (keep `main` stable; merge back at the very end) |
| remote boxes | halo/fingon branch `hop10-check-261216` @ `2addad486` (tree `41e70b45c`), builds rc 0; 9B `aa6691ba9089` PASS on gfx1201/halo gfx1151/fingon gfx1100 — fingon GPU0 is FREE now and its long-owed gfx1100 arm is CLOSED |
| evidence | tree `41e70b45c`: many PASS rows recorded (see §3); gate-mixed-kv NOT recorded (failed); preserve not a gate row |

## 1. THE NEXT ACTION — fix the HOP-10 width-purity regression, then re-run the ladder and close

Read `work/hop-10-width-purity-finding.txt` first. Summary:

* Trigger: `test-logits-width-probe` on Qwen3.8-27B Q4_K_M (`qwen35`, hybrid GDN+attention, IMROPE), 3 GPUs
  `-sm tensor`, `FA=1 KV=q8_0 KVV=q8_0`, P=1500/ub=512 (gate default) or P=256/512 (fast repro) fails
  nondeterministically at W=7 vs W=8 (W=8 rows 6/7 vary run to run; rows 0..5 and W=7 row 6 stable). Single GPU,
  `-sm layer`, 2-GPU tensor pass (3/3); 4B passes; 3-GPU tensor fails. Command:
  ```bash
  cd ~/llama.cpp && HIP_VISIBLE_DEVICES=0,1,2 SPLIT=tensor FA=1 KV=q8_0 KVV=q8_0 \
    ./build-rocm/bin/test-logits-width-probe \
    /llm/models/Qwen3.8/27B/Q4_K_M/Qwen3.8-27B-UD-Q4_K_M.gguf \
    ~/llama-cpp-rdna-boosts/prompts/prose-rdna-boosts.txt 256 512
  ```
* Bisect: HOP-8 `6564f0f23` PASS 3/3; HOP-9 `c3465177e` FAIL; HOP-9 structural `fa8173bb0` PASS; `d773b1f4c`
  PASS; **`c34136877` (`models: qwen35/qwen35moe: move inp_out_ids crop before wo in last layer`, upstream #34046)
  FAIL 3/3** — introduced in HOP-9 and missed because HOP-9 ran no width probe.
* Fusions: `GGML_CUDA_DISABLE_FUSION=1`, `GGML_CUDA_FUSE_Q8_1_VERIFY=0`, `GGML_CUDA_FUSE_ADD_RMS_Q8=0`,
  `GGML_CUDA_DISABLE_NORM_Q8_1=1` each PASS 3/3. Many others tested and do NOT fix (full matrix in the finding
  file). Lead: the moved crop inserts GET_ROWS on last-layer attention `cur`/`gate` before sigmoid+MUL+`wo`, and
  the verify-band Q8_1 activation fusions (`ggml_cuda_op_unary_mul_q8_1`, `ggml_cuda_op_add_rms_norm_q8_1`,
  `ggml_cuda_op_rms_norm_q8_1`, Q8_1 cache/arena in `common-context.cuh`) interact badly under 3-device tensor
  split. Exact site/root cause not isolated; `Q8_1_VERIFY=0` is a superset (all three call
  `ggml_cuda_should_fuse_mul_mat_vec_q(..., true)`), so squeeze the intersection and inspect
  `unary.cu:655-730`, `norm.cu:1365-1430`, `try-fuse.cu:6029` plus the Q8_1 cache lifetime/aliasing.
* Fix in the carry tree (source tree in `~/llama.cpp`, amend the owning carried commit or fold a fix into the
  carry tip as the campaign does), then re-cut the delivery set on `c873d177e` (`RDNA_BRANCH=rebase-261216/set`,
  patches/ release.json regenerate, tree == new carry tree) because the tree moves.
* Then re-run the full HOP-10 ladder on the new tree: preserve, build, coherence, KLD, FA/MUL_MAT/MUL_MAT_ID +
  touched ops, all gates incl. **`gate-mixed-kv.sh --build`** and **`gate-spec-purity.sh`** (width probe), cross-arch
  9B on halo/fingon, shlib, faults; record each PASS against the new tree with `gate-evidence.sh record --tree <full tree>`.
* On green: close HOP-10 in `LEDGER.md`, rewrite this file for HOP-11 (`c873d177e..191ce2bbe`), add WORKLOG,
  commit campaign records on delivery branch `rebase-261216`.

## 2. Blocker detail / files

* `work/hop-10-width-purity-finding.txt`: repro, bisect, kill-switch matrix.
* `work/hop-10-t3.txt`, `work/hop-10-t74.txt`: T-3/T-74 line checks (left = old delivery set tip `5c0a68813`);
  reviewed: 40 newly absent old lines are all intended re-expressions (rope BF16 template `rope.cu/.cuh`,
  dsv4-hc call wrap, mmvq RDNA2/NAVI21 table, plus `mmq.cuh` `#include "common.cuh"` split); no delivery
  capability lost; preserve.py PASS corroborates.
* Recut caveat for maintainer review (unchanged): 12 files deferred wholesale to block 0000 for syntax closure,
  82 file-set rows in `patches/FILE-SET-RETIREMENTS.tsv` + 227 closure rows in `patches/BLOCK-CLOSURE-ALLOW.tsv`;
  final tree byte-identical to carry. Must be reported before any release/tag/push.

## 3. HOP-10 validation already recorded on tree `41e70b45c` (all PASS)

`coherence` (`1c5d32ac537d`), `gate-prefill-logits` (0.000017/99.922%), `test-backend-ops-flash-attn-ext`
7817/7817, `test-backend-ops-mul-mat` 3067/3067, `test-backend-ops-mul-mat-id` 1596/1596,
`test-backend-ops-hop10-ops` (ROPE 714, ROPE_CPY/RMS_NORM_MUL_ROPE 508, RMS_NORM 121, DSV4_HC_PRE 26/POST 29/
COMB 11/WEIGHTS 12, HC_MIX 62, HC_COMBINE_MIX 23, GATED_DELTA_NET 112, PAD 39), `gate-tq` 18/18,
`gate-qsa-multiseq-purity` 21/21, `gate-qwen4exp-quant-coherence`, `gate-ple-conv`, `gate-norm-rows-alias`,
`gate-meta-slot`, `gate-hc-fusions` (3-GPU, hard chain `01e567764365`), `check-shlib-symbols` 16/16,
`cross-arch-9b` (`aa6691ba9089` on gfx1201 + halo gfx1151 + fingon gfx1100), `gpu-faults` (local + remote
journals/logs clean), `validate-set`, `check-rung-file-sets`, `check-block-closure`, `check-credit`.
**NOT recorded**: `gate-mixed-kv` (FAIL), `gate-spec-purity` (not yet run).

## 4. Standing rules (short form)

* **Delivery wins unless a measurement says otherwise**; union is default; never `--ours`/`--theirs` a region;
  never drop delivery code without asking. `fusion.cu/.cuh` stay deleted (port upstream hunks into
  `ggml-cuda-try-fuse.cu`, T-80). Upstream MoE cache stays separate/dormant (D302). `qwen4exp` delivery wins
  (D303). `0301` retired (D301). BF16 first-class (T-82), keep HOP-8 BF16-result convention.
* Text/hash arms: no `-lv`; census arms: `-lv 4`; never `-lv 3`. Pin `HIP_VISIBLE_DEVICES` (incl.
  `gate-hc-fusions` 3-GPU). Cap blocking commands with `timeout`. `llama-cli` always `--single-turn
  --no-display-prompt`. Never push upstream.
* Preserve HOP-6..HOP-10 unions: scheduler `hv_tensor_split_ids`; per-split copy-name parser; server tool-text
  token-array guards; MMVF `ne11_mmvf`+`nchannels_y`; signed-Q8 `mmq_i8x4`; `STOP_TYPE_LIMIT_CONTEXT`;
  EAGLE3/DFLASH-only encoder-width guard; convert-scratch+prop_extra; norm `has_dst16`+`T_convert`; type-aware
  tile config/GQA-6 q8_0; NCCL fallback+small heuristic+`nchannels_y`; HOP-9 shared
  `ggml-cuda-instrument.cuh`/`mm.cuh`/`mmq-config.cuh`/`fattn-vec-quant.cuh`/CMake FA_QUANTS defines; HOP-10
  `common.cuh` split into `common-{arch,context,fastdiv,float,launch,math,reduce}.cuh`, BF16 rope/CPY union,
  RDNA2 MMVQ NAVI21 + RDNA3_5/RDNA4_M split, staged uploads.
* Pre-existing owed: `gate-moe-promise.sh` fault arm; `test-backend-sched` view case; D303 PLE direct-conv /
  QSA row-list measurements; `gate-gdn-epi` q4k model absent; final re-cut `check-gen-docs.sh`; clef-2 text arm
  (no clef-2 GGUF here). **Fingon gfx1100 9B arm is now CLOSED** (GPU0 free, `aa6691ba9089` PASS).
* `WORKLOG.md` today is 2026-12-17; entries `261217.001–261217.004` are in `WORKLOG.md`; earlier day
  `archive/worklog/WORKLOG-20261216.md` (19 entries). Temporary worktrees under `~/recut-*` and `/tmp/recut-derive`
  exist from the re-cut; do not confuse with carry/set.
