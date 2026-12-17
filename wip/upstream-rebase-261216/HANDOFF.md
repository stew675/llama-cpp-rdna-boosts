# HANDOFF — read this first in a new session

**Rewritten at the end of every session.** If this file and `LEDGER.md` disagree, the ledger wins and this file
is stale — fix it before starting.

---

## 0. The one-line state

**Campaign opened 2026-12-16 on branch `rebase-261216` of the delivery repo. New upstream snapshot `c4b6890f8`
(348 commits ahead of base `8e821c729`). HOP-0..HOP-11 are DONE (all 30 HOP-11 commits carried plus one tip
fixup). HOP-11 closed 2026-12-17 on carry tip `2cbc677fe`, tree `61c8eb5a8`. Next: HOP-12
`191ce2bbe..c4b6890f8` (18 commits, REQUIRED final re-cut).**

| | |
|---|---|
| carry tip | `2cbc677feec7eb91afdbe901dce29540a2765c97`, tree `61c8eb5a8b018c750967f2d394f8bf83e62c0b8a`, clean, build matches |
| delivery set | still the HOP-10 set: `rebase-261216/set` tip `a9aafa115`, tree `71fce1bc`; `patches/` 21 blocks, `release.json` base `c873d177e`, derived tip `bf67005c3`, tree `71fce1bc`, release string inherited `v20-8e821c729-r545`; **HOP-12 must re-cut on `c4b6890f8`** |
| new upstream snapshot | `c4b6890f8` (`origin/master`, 2026-12-16) |
| campaign branches (in `~/llama.cpp`) | `rebase-261216/carry` = `2cbc677fe` (tree `61c8eb5a8`, clean); `rebase-261216/up` = `191ce2bbe`; `rebase-261216/set` = stale HOP-10 `a9aafa115`; `rdna-boosts` untouched; temporary local test branch `hop11-check-261216` = `2cbc677fe` |
| delivery repo branch | `rebase-261216` (keep `main` stable; merge back only at the end) |
| remote boxes | halo/fingon branch `hop11-check-261216` fetched from the local delta bundle (no fork push), tree `61c8eb5a8`; see §4 for cross-arch result |
| evidence | HOP-11 PASSes recorded for tree `61c8eb5a8b018c750967f2d394f8bf83e62c0b8a`: `coherence`, `gate-prefill-logits`, `test-backend-ops-flash-attn-ext` (7822/7822), `test-backend-ops-mul-mat-id` (1597/1597), `test-backend-ops-hop11-ops` (GDN 118, SSM_CONV 77, RMS_NORM 121), `gate-gdn-epi`, `gate-mtp-dev-rows`, `gate-mtp-hnorm`, `gate-ckpt-reuse`, `gate-mixed-kv` (14/14), `check-shlib-symbols` (16/16), `gpu-faults` |

## 1. THE NEXT ACTION — HOP-12 (`191ce2bbe..c4b6890f8`, 18 commits, REQUIRED final re-cut)

Read `LEDGER.md` HOP-11 close, `DECISIONS.md` HOP-11 amendment, `TRAPS.md` and `HOP-PLAN.md` HOP-12. Setup:

```bash
cd ~/llama.cpp
git status                       # clean, on rebase-261216/carry @ 2cbc677fe
git rev-parse --verify c4b6890f8^{commit} || git fetch origin   # fetch only if missing; do NOT push
git branch -f rebase-261216/up c4b6890f8
git merge-tree --write-tree --name-only rebase-261216/carry c4b6890f8 \
  | awk 'NR==1{next} /^$/ {exit} {print}' > \
  ~/llama-cpp-rdna-boosts/wip/upstream-rebase-261216/work/hop-12-conflicts.txt
git rev-list --count 191ce2bbe..c4b6890f8   # expect 18
~/llama-cpp-rdna-boosts/wip/upstream-rebase-261216/tools/hop.sh 191ce2bbe..c4b6890f8
```

HOP-12 risks (from HOP-PLAN.md):
* `571cefad8` server disk cache (+660 slot-sched/context) — block `0016` owns server admission/parking/reuse;
  **T-86**; union, keep delivery scheduler/admission/knobs and run the server gates (`gate-kv-admit`,
  `gate-park-idle-slots`, `gate-cache-ram`, `gate-prefill-fairness`, `gate-prefill-duty`,
  `gate-server-text-reuse`, `gate-prefill-progress`).
* `b3f8560b5` Optimize MUL_MAT_ID for MOE cache — **T-85 / D302**: inspect whether it is upstream cache
  internals or reaches the delivery routed-expert path; do not route the delivery cache through upstream's or
  move delivery MMQ/MMVF band boundaries without the width probe (`test-logits-width-probe RS=0`,
  `GREEDY-PURITY.md` §118).
* `ad745b609` Inkling 2 depth mix fusion independent of tensor layout — block `0011`/`inkling2.*`;
  `gate-inkling-decode.sh`.
* `6d44fea7e` qwen4 Dflash2 support — **D303**: delivery `qwen4exp.cpp` wins; union capability, measure/record
  owed items; keep the two D201 adaptations in block `0010` (dense-branch fall-through to shared-loop MTP head;
  `n_ff_exp = std::max<int64_t>(n_expert_used, 1)`).
* `c4b6890f8` moe-cache per-device expert binding — upstream engine stays separate/dormant (D302).
* `859587afd` server typed answers/options d1-2B/d1-Omni-2B; `cb892788b` loader mmap prefetch guard — T-1/union.
* Also watch `1f073164f`/`d27708782` norm changes: re-run width probe / `gate-spec-purity` if the verify-band
  norm path is touched.

Then the per-hop ladder (PROCEDURE §5.1): `preserve.py` for `191ce2bbe..c4b6890f8`, build `all`, coherence 4B
Q8_0 3-GPU seed42 (expect `1c5d32ac537d`), `gate-prefill-logits.sh` canonical (expect 0.000017 / 99.922%),
`test-backend-ops` FA + touched ops, gates AGENTS.md names for what changed, cross-arch 9B on halo/fingon
(expect `aa6691ba9089`), `check-shlib-symbols.sh`, `check-gpu-faults.sh`; record every PASS with
`scripts/gate-evidence.sh record --tree <full tree>`. Run GPU/benchmark gates **sequentially**, never in parallel.

### HOP-12 REQUIRED final re-cut at `c4b6890f8`

Build the 21-block set from `rebase-261216/up` (`c4b6890f8`), require `rebase-261216/set` tree == carry tree,
regenerate `patches/`, `rdna-boosts-all.patch`, `release.json` (expect base `c4b6890f8`, `n_default` 21,
`n_temporary` 1, no optional unless a decision changes it), run `validate-set.sh`,
`check-rung-file-sets.py`, `check-block-closure.py`, `check-credit.sh`, and the full final ladder plus:
* `is D301 retired` proof: no `0301`, `n_default`/`n_temporary` 21/1, block `0010` still has both D201
  `qwen4exp.cpp` adaptations; Qwen4-35B-A3B greedy-text arm on the re-cut tree.
* D302/D303 proof obligations: host-pool/gather-mask/host-expert KLD, `gate-moe-promise.sh` decision (#481),
  `gate-qwen4exp-quant-coherence`, `gate-ple-conv`, `gate-qsa-multiseq-purity`, `gate-hc-fusions`,
  `gate-meta-slot`, `gate-mtp-*` as touched, `TODO` #476/#477 decisions if D303 measurements are taken.
* `TODO #482`: run `scripts/check-gen-docs.sh` on the final tree; if it fails, regenerate docs into the last
  OFFICIAL block touching `common/arg.cpp` (never temporary `0300`), then re-run `validate-set.sh`.
* `TODO #479`: HOP-10 re-cut attribution caveat (12 wholesale block-0000 files, 82 file-set rows + 227 closure
  allowlist rows; final tree byte-identical to carry) still needs maintainer review **before any release/tag/push**;
  also update `patches/README.md` block notes for HOP-10/11/12 changes and run `check-credit.sh`.
* `TODO #443`: `gate-arch-variants.sh` is due at the next major checkpoint (the final release); decide/run it.
* `TODO #475` (`test-backend-sched` host-weight view case) and `#478` (clef-2 GGUF gap) remain open/waiting;
  `#480` Q4_K `ssm_alpha` model absent; `#481` pre-existing `gate-moe-promise.sh` fault arm needs a decision.

Before any release/tag/push: report the HOP-10 re-cut attribution caveat/F32-result convention/other findings,
obtain maintainer sign-off, and do not push to upstream.

## 2. HOP-11 resolution details (kept for reference)

* `4f0f9685e` kv idle-slot test union (lazy/parking tests + upstream `wait_for_tag`/slots assertions).
* `d316259b1` shared draft/target compute buffers union (`ggml-alloc.c` / `ggml-backend.cpp` / `llama-context.*`):
  delivery chunk-quantised allocation + probe/layout-valid/drop-buffers + alt/lane/meta schedulers kept; upstream
  shared pool/generation/child scheduler added; `drop_buffers` bumps pool gen; `needs_realloc` combines
  `layout_valid` with NULL-buffer check; `sched_alt_select` creates a second child when sharing is available.
* `f8b2ea0be` upstream MoE cache prefill-scratch borrow carried on the upstream side, dormant by default (D302);
  `sched_shared_parent` refuses sharing when the parent's borrow is active; `kv_pool_bytes` kept.
* `4530d1c83` per-expert contiguous `tile_spec` indexing ported into delivery `mm_ids_write_tile_spec` (generic
  and 512-expert fast path share the writer).
* `96ffc6887` BF16 residual fusion matcher/guards ported into `ggml-cuda-try-fuse.cu`; **kernel BF16-bias write-back
  omitted** because the delivery does not carry the `T_dst` result template (HOP-8 resolves BF16 MUL_MAT results
  through the dispatch-level F32 temporary and guards fused matvec paths to F32 result/bias). Fixup `2cbc677fe`
  reverts the MMVF/MMVQ hunks after the build caught dangling `T_dst`.
* `3f4c934b9` BF16 SSM_CONV/GDN union: `T` template threaded through `gated_delta_net.cu`, `gated-delta-net-mma.*`,
  `ssm-conv.cu`; all delivery arms kept (`NG`, beta-sigmoid fusion, deferred gather `s_ids`, replay, prologue,
  fixed-D tail, chunked prefill). Chunked prefill is F32-q/k/v only (`if constexpr (T == float)`); BF16 q/k/v takes
  sequential/MMA; prologue stays F32-only; `fusion.cu` SSM_CONV checks ported to `ggml-cuda-try-fuse.cu`; new BF16
  tests adapted to delivery's `K` arg.
* Other commits auto-merged (d277 BF16 RMS_NORM dispatch, 94f CPU tiled FA, Vulkan/Metal/RPC/SYCL/CI/UI).
* A note on process: I accidentally ran `gate-gdn-epi` and the MTP gates as parallel tool calls (GPU contention/OOM);
  those runs were invalid and rerun sequentially. **Never run two GPU/benchmark arms concurrently.**

## 3. Standing rules (short form)

* **Delivery wins unless a measurement says otherwise**; union is default; never `--ours`/`--theirs` a region;
  never drop delivery code without asking. `fusion.cu/.cuh` stay deleted (port upstream hunks into
  `ggml-cuda-try-fuse.cu`, T-80). Upstream MoE cache stays separate/dormant (D302). `qwen4exp` delivery wins
  (D303). `0301` retired (D301). BF16 first-class (T-82), HOP-8 BF16-result convention: dispatch-level F32
  temporary + custom fused matvec paths F32-result only.
* Text/hash arms: no `-lv`; census arms: `-lv 4`; never `-lv 3`. Pin `HIP_VISIBLE_DEVICES` (incl.
  `gate-hc-fusions` 3-GPU). Cap blocking commands with `timeout`. `llama-cli` always `--single-turn
  --no-display-prompt`. **Never run GPU/benchmark arms in parallel** (sequentially on an idle box). `~/bin/build-llama-rocm`
  must be run from `~/llama.cpp`; binaries live in `~/llama.cpp/build-rocm/bin/`.
* `gate-mixed-kv.sh --build` must be run with `LLAMA_SRC="$HOME/llama.cpp"` (its default `~/llama-scratch` is a
  stale separate tree). `gate-mixed-kv` without `--build` needs `BUILD="$HOME/llama.cpp/build-rocm-mixedkv"`.
* `gate-gdn-epi.sh` merged arm needs `GPU=0,1,2 GPU_MERGED=0,1,2 Q_ARM=0` on this box (Q4_K model absent as #480).
* Never push upstream; only the personal fork `stew675/llama.cpp` is a permitted push target — but **stop and ask
  before any push to the fork**, and do not create/renumber a delivery block without maintainer approval.
* Preserve HOP-6..HOP-11 unions: scheduler `hv_tensor_split_ids`; per-split copy-name parser; server tool-text
  guards; MMVF `ne11_mmvf`+`nchannels_y`; signed-Q8 `mmq_i8x4`; `STOP_TYPE_LIMIT_CONTEXT`; EAGLE3/DFLASH-only
  encoder-width guard; convert-scratch+prop_extra; norm `has_dst16`+`T_convert`; type-aware tile config/GQA-6
  q8_0; NCCL fallback+small heuristic+`nchannels_y`; HOP-9 shared headers; HOP-10 `common.cuh` split and BF16
  rope/CPY union, RDNA2 NAVI21 + RDNA3_5/RDNA4_M split, staged uploads; HOP-11 shared-buffer union, BF16 GDN/SSM
  template with F32 chunked guard, mmid per-expert tiles, 96ff F32-result convention.
* Owed/follow-up items in `TODO.md` (2026-12-17): `#475` `test-backend-sched` view case; `#476` D303 PLE direct
  conv measurement; `#477` D303 QSA row-list measurement; `#478` clef-2 text gap; `#479` HOP-10 re-cut attribution
  sign-off + `patches/README.md` block notes; `#480` `gate-gdn-epi` Q4_K model arm; `#481` `gate-moe-promise.sh`
  fault arm (pre-existing); `#482` final re-cut `check-gen-docs.sh`. `TODO #443` (`gate-arch-variants.sh` at next
  major checkpoint) and `#474` remain pre-existing. D304 is resolved.

## 4. Cross-arch HOP-11 status

Remote delta bundle (no fork push) copied to halo/fingon; branch `hop11-check-261216` at `2cbc677fe`, tree
`61c8eb5a8`. Builds were still running when the local records were committed; see the worklog/LEDGER
HOP-11 section or `gate-evidence.sh show` for the recorded result. If the remote arm did not finish, run:

```bash
# poll (parallel remote boxes are separate machines):
ssh halo   'cat /tmp/hop11-build.rc /tmp/hop11-9b.rc 2>/dev/null; tail -3 /tmp/hop11-build.log'
ssh fingon 'cat /tmp/hop11-build.rc /tmp/hop11-9b.rc 2>/dev/null; tail -3 /tmp/hop11-build.log'
# copy /tmp/hop11-9b.txt back and hash with scripts/extract-generated.py; expect aa6691ba9089
```

## 5. Temporary files / branches

`~/llama.cpp` clean on `rebase-261216/carry` @ `2cbc677fe`; `rebase-261216/set` still HOP-10 `a9aafa115`
(stale until HOP-12 re-cut); local temp branch `hop11-check-261216`, `build-rocm-mixedkv`, `/tmp/hop11-*` logs,
`/tmp/hop11-delta.bundle`; do not confuse `rebase-261216/raw` or scratch with `set`.
