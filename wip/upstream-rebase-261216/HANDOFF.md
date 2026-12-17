# HANDOFF — read this first in a new session

**Rewritten at the end of the 2026-12-17 session.** If this file and `LEDGER.md` disagree, the ledger wins.

## 0. The one-line state

**Campaign `upstream-rebase-261216` HOP-0..HOP-12 are DONE; the 21-block set is re-cut at `c4b6890f8` (tree
`823d2080`) and the ladder is green. RELEASE IS STOPPED FOR MAINTAINER SIGN-OFF — no tag, no fork push, no container
publish was performed.**

| | |
|---|---|
| carry tip | `402c8b7beb28d2a840812e1e8a19bba783de8d1d`, tree `823d2080b8ee66c26d271090a3b601591092d192`, clean, build matches |
| delivery set | `rebase-261216/set` tip `738b2ce1436b2262819477a0ad179aab7ec70d52`, tree `823d2080` (== carry); `patches/` 21 blocks, `release.json` base `c4b6890f8`, derived tip `e21971323`, tree `823d2080`, `n_blocks` 20 / `n_temporary` 1 / `n_default` 21 / `n_optional` 0, release string inherited `v20-8e821c729-r545` |
| branches in `~/llama.cpp` | `rebase-261216/carry` = `402c8b7be`; `rebase-261216/set` = `738b2ce14`; `rebase-261216/up` = `c4b6890f8`; backup `rebase-261216/set-hop10` = `a9aafa115`; `rdna-boosts` untouched (`5c0a68813`) |
| remote boxes | halo/fingon branch `hop12-check-261216` = `402c8b7be` (tree `823d2080`), builds rc0, 9B text `aa6691ba9089`; bundle was local (not a fork push) |
| evidence | final tree `823d2080`: validate-set, check-rung-file-sets, check-block-closure 0, check-credit, check-gen-docs, cross-arch-9b, gate-spec-purity, test-backend-sched. Runtime gates run on tree `d1b84ccf` (identical code; final tree differs only by test-only `tests/test-backend-sched.cpp`): coherence `1c5d32ac537d`, KLD 0.000017/99.922%, host-expert KLD -0.000000/100%, FA 7822/7822, MUL_MAT 3068/3068, MUL_MAT_ID 1609/1609, gate-inkling-decode, 7 server gates, gate-host-pool 61/61, gate-gather-mask 10/10, gate-moe-promise PASS both arms, gate-qwen4exp-quant-coherence, gate-ple-conv, gate-qsa-multiseq-purity 21/21, gate-hc-fusions 3-GPU, gate-meta-slot, gate-mtp-dev-rows/hnorm/ckpt-reuse, qwen4 greedy `bb3b4803436c`, shlib 16/16, gpu-faults clean |
| delivery repo branch | `rebase-261216` (records + re-cut committed; `main` left stable) |

## 1. Release / next action — STOP AND ASK FIRST

Before any release/tag/push obtain maintainer sign-off on:
* **TODO #479** re-cut attribution caveat: 12 wholesale block-0000 files from HOP-10 remain; `patches/FILE-SET-RETIREMENTS.tsv` has 77 applied decision rows and `patches/BLOCK-CLOSURE-ALLOW.tsv` 219 rows (stale rows pruned; block closure 0); final tree byte-identical to carry. `patches/README.md` has the new 261217.008 amendment notes.
* **D301 adaptation placement:** no `0301`, 21/1, both D201 `qwen4exp.cpp` adaptations present in tree and set, but they reside in block `0012`'s qwen4exp loader segment (same as HOP-10), not block `0010` as D201 wording said — confirm accepted or ask for reattribution.
* TODO decisions: #475 (`test-backend-sched` expectation adapted to delivery r327 rule), #481 (`gate-moe-promise` fault arm now PASS both arms), #482 (`check-gen-docs` PASS); #476/#477 unmeasured/parked; #478 clef-2 no GGUF; #480 Q4_K ssm_alpha no model; #443 `gate-arch-variants.sh` — `build-dl` finished (rc 0, `/tmp/hop12-build-dl.rc`, tree `823d2080`); the foreign gfx1100 build was stopped before finishing at the checkpoint, so build it (or take `fingon:~/llama.cpp/build-rocm/bin/libggml-hip.so`) and run `scripts/gate-arch-variants.sh --build ~/llama.cpp/build-dl --foreign-lib <gfx1100 lib>`.
* Do NOT tag, push the fork, or publish images without explicit go-ahead. Never push upstream.

## 2. HOP-12 carry/re-cut summary

18 upstream commits `191ce2bbe..c4b6890f8` carried (+2 tip fixups: host `tiles_by_col` in `mm_id_retile_kernel`; `test-backend-sched` split expectation). `preserve.py` PASS; build ok; coherence `1c5d32ac537d`. Key unions: `571cefad8` server disk cache (delivery slot-sched/parking/compaction + upstream disk cache; `pop_oldest` save/pop with recycle ordering kept), `b3f8560b5` MUL_MAT_ID tile-by-col/hash quantizer adapted to delivery per-expert retile/512-expert/2-dst paths, `ad745b609` depth-mix hunk ported to `ggml-cuda-try-fuse.cu` (fusion.cu stays deleted), `6d44fea7e` qwen4 Dflash2 attention tap path unioned with delivery qwen4exp graph (D303), upstream MoE cache separate/dormant (D302). `gate-meta-slot.sh` role arm now also disables compute-buffer sharing (`LLAMA_SHARE_COMPUTE_BUFFERS=0`). Full details in `LEDGER.md` HOP-12 and `WORKLOG.md` 261217.008.

## 3. Temporary files / branches

`~/llama.cpp` clean on `rebase-261216/carry` @ `402c8b7be`; `rebase-261216/set` @ `738b2ce14` tree `823d2080`; `rebase-261216/set-hop10` backup; `hop12-check-261216` local/remote test branch; `/tmp/hop12-*` logs and bundle; `/home/stew675/recut12-{raw,out,out2}` re-cut working repos (audit trail); local `build-dl`/`build-gfx1100` builds in flight at record time. Do not confuse `rdna-boosts` with the campaign branches.
