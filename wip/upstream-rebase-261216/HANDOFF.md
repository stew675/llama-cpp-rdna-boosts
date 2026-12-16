# HANDOFF — read this first in a new session

**Rewritten at the end of every session.** If this file and `LEDGER.md` disagree, the ledger wins and this file
is stale — fix it before starting.

---

## 0. The one-line state

**Campaign opened 2026-12-16 on branch `rebase-261216` of the delivery repo.** The new upstream snapshot is
`c4b6890f8` (348 commits ahead of our base `8e821c729`, 146 shared files, 55 wholesale conflicts). **HOP-0,
HOP-1, HOP-2, HOP-3, HOP-4 and HOP-5 are DONE** (140/348 upstream commits carried): HOP-5 carry tip
`bb6de8b31`, tree `d30a741fb827a69b73c197611daf4a4f69645892`; guard PASS, build ok, coherence
`1c5d32ac537d` == HOP-4, HOP-5 ladder green on the final tree (gfx1201; partial cross-arch), evidence
recorded against tree `d30a741fb8`. **Next: HOP-6** (`757b728aa..e578dffa8`, 35 commits; structural check:
server service mode `.sock`, cohere-transcribe-2.0, grow scheduler in place).

| | |
|---|---|
| delivery set | `v20-8e821c729-r545`, tip `5c0a68813`, tree `263860adbb3ed340387c919573c44a448387682d`, 20 official `0000`–`0019` + temporary `0300`, no optional, **no `0301`** |
| new upstream snapshot | `c4b6890f8` (`origin/master`, 2026-12-16); `master` in `~/llama.cpp` ff'd to it |
| campaign branches (in `~/llama.cpp`) | `rebase-261216/carry` = delivery tip + carry chain, tip `bb6de8b31` (tree `d30a741fb8`); `rebase-261216/up` = `757b728aa` (HOP-5 anchor; move to `e578dffa8` for HOP-6); `rebase-261216/set` = not cut; `rdna-boosts` = released fork branch (untouched) |
| delivery repo branch | `rebase-261216` (keep `main` stable; merge back at the very end) |
| remote boxes | `hop5-check-261216` on both `fingon` and `halo` = `bb6de8b31`, both built OK; verified 9B Q8_0 `aa6691ba9089` on `halo` (gfx1151) and locally on gfx1201; **`fingon` gfx1100 arm owed** (resident llama-server on GPU0) |

## 1. THE NEXT ACTION — start HOP-6 (`757b728aa..e578dffa8`, 35 commits)

Work in `~/llama.cpp` on `rebase-261216/carry` (clean, tip `bb6de8b31`). Follow `PROCEDURE.md` §2–§5:

```bash
cd ~/llama.cpp
git status --short && git rev-parse --abbrev-ref HEAD   # clean, rebase-261216/carry
git branch -f rebase-261216/up e578dffa8
git merge-tree --write-tree --name-only rebase-261216/carry e578dffa8 \
  | awk 'NR==1{next} /^$/{exit} {print}' > /home/stew675/llama-cpp-rdna-boosts/wip/upstream-rebase-261216/work/hop-6-mergetree.txt
wc -l < /home/stew675/llama-cpp-rdna-boosts/wip/upstream-rebase-261216/work/hop-6-mergetree.txt
git rev-list --count 757b728aa..e578dffa8
cd /home/stew675/llama-cpp-rdna-boosts
wip/upstream-rebase-261216/tools/hop.sh 757b728aa..e578dffa8
```

HOP-6's known-risk commits (`HOP-PLAN.md`): `ab8c2a34c` server service mode / control endpoint via `.sock`
(`server-context.cpp`, slot-sched, models; block `0016` union; server gates), `7bc939427` mtmd/model
cohere-transcribe-2.0 (16 shared files, model/arch tables; T-1), `2ce91a907` ggml grow the scheduler in place
(`ggml-backend.cpp`, alloc; block `0019` touches; two-lane/scheduler gates). Carry then validate the hop's
spine gates + cross-arch on `fingon`/`halo` (check `fingon` GPU0 availability first), record evidence, and
close HOP-6 in LEDGER/WORKLOG/HANDOFF.

## 2. Verify the state in two minutes

```bash
cd ~/llama.cpp && git status --short | wc -l
git rev-parse --abbrev-ref HEAD                         # rebase-261216/carry
git log --oneline -3 rebase-261216/carry
git rev-parse rebase-261216/carry^{tree}                 # d30a741fb827a69b73c197611daf4a4f69645892
cd ~/llama-cpp-rdna-boosts && git branch --show-current   # rebase-261216
grep -n '^| \*\*HOP-5' wip/upstream-rebase-261216/LEDGER.md
```

Note: the build output in `~/llama.cpp` is **`build-rocm/bin/llama-cli`** (not `build/bin` or `build-rocm/bin`).
The `all` profile is `~/bin/build-llama-rocm`.

## 3. Standing rules (short form)

* **Delivery wins unless a measurement says otherwise**; union is the default; never `--ours`/`--theirs` a
  region; never drop delivery code without asking.
* `fusion.cu`/`fusion.cuh` are deleted in the delivery — port upstream `fusion.cu` hunks into
  `ggml-cuda-try-fuse.cu` (T-80).
* Upstream's MoE cache stays separate and dormant (`--moe-cache-mib` default off); delivery's CUDA cache is
  primary (D302).
* `qwen4exp`: delivery wins; measure upstream additions (D303). `0301` is already retired (D301). HOP-5 left
  the upstream direct PLE conv branch and the QSA row-list branch out of qwen4exp (delivery fold / QSA path
  stays); generic backend/tests/op code carried — see D303 amendment and §4.
* BF16 is first-class; upstream BF16 changes union, never narrow (T-82).
* **Per-split host weight copy names** (from `759d43c1e`) are `s<N>#<backend>#<source>`; the delivery's
  MoE-cache role parser (`sem_role`/`sem_role_matches`) and Meta split-state stripper accept both that and
  `<backend>#<source>#<index>`. Do not lose that parser compatibility in later hops.
* Text/hash arms: no `-lv`; census arms: `-lv 4`; never `-lv 3`. Pin `HIP_VISIBLE_DEVICES`. Cap every
  potentially blocking command with `timeout`. `llama-cli` always `--single-turn --no-display-prompt`.
* Credentials/remote: personal fork only `git@github.com:stew675/llama.cpp.git`; never push upstream.
* Remote boxes: `ssh fingon` (gfx1100, 24 GiB; **GPU0 is occupied by an unrelated resident llama-server
  (PID 154354, port 8033) — do not kill it; check `rocm-smi` before 9B/cross-arch arms**) and `ssh halo`
  (gfx1151). Start remote builds in parallel with `setsid nohup ssh … &`, never `pkill -f build-llama-rocm`.
  Temp branches `hop5-check-261216` are on both boxes (tip `bb6de8b31`, built).
* Delivery repo work stays on branch `rebase-261216`; merge back to `main` only at the very end.
* `WORKLOG.md` dated headers `YYMMDD.VVV`; today's block at top; roll over previous day to
  `archive/worklog/`.

## 4. Owed / open

* HOP-0..HOP-5 are recorded in `LEDGER.md` with evidence on trees `162f53fa` / `2a48329d` / `2283177634` /
  `5777c308` / `d30a741fb8` (`gate-evidence.sh list --tree d30a741fb8` shows the HOP-5 ladder).
* **`gate-moe-promise.sh` fault arm is a pre-existing failure:** on the HOP-4 tree too, the
  `MOE_EXPERT_TAKEOVER_FAULT=1` 3-device identity-arena arm aborts during capture (exit 134, "ROCm error:
  operation failed due to a previous error during capture"); its `seq` arm passes (no repairs, stale=2304/2592,
  text repeat identical). Not caused by HOP-5; needs a look before relying on that arm as a release gate.
* **Upstream `test-backend-sched` new `test_host_weight_read_by_several_splits` "view" case** expects 3 splits;
  the delivery's r327 split rule (`split->n_inputs > 0`) yields 2 (output and copy-count checks pass). 6/692
  failures (ROCm0/1/2 x tensor_len 2/4096), all that case; upstream test vs delivery's intentional rule; not a
  release gate but decide whether the test or the behaviour is adapted.
* **`fingon` gfx1100 cross-arch 9B arm owed:** GPU0 used 23.5/24 GiB by a resident `llama-server` (started
  ~16:21, Qwen4-35B-A3B on port 8033), so the 9B Q8_0 load OOMs. gfx1201 local and `halo` gfx1151 both read
  `101 chars sha=aa6691ba9089`. Retry when GPU0 is free.
* **`d820375bd` direct depthwise PLE conv:** generic `GGML_OP_CONV_2D_DW` BF16 support + tests + probe/enum/
  cparams carried, but qwen4exp's `fused_conv_2d_dw` branch is not adopted (cparams left false) — it displaced
  the r441 fold and failed `gate-ple-conv.sh`. Op-level / end-to-end A/B owed before any adoption (D303
  amendment).
* **`d521ac526` QSA K/V row-list selection:** delivery's `build_qsa_top_k`/derived-visibility path kept; upstream
  qwen4exp `sel_group`/`sel_rows`/`build_qsa_sel` branch not integrated (delivery has no `build_qsa_sel`).
  Generic `ggml_internal_top_k_rows` op + CPU/CUDA kernels + tests carried (57/57). If row lists are wanted for
  the dense fallback, it is a D303 measurement/promotion.
* **`test-llama-archs`** bare invocation dumped core on this box (probably needs `-a <arch>`/args); `test-moe-cache-ops`
  reports 14/14 not supported on both backends (compile-time internal-cache-op path off) and exits 0. Not hop
  gates; check before quoting them.
* **Allocator view-parent reuse (866dc60a3, HOP-3):** new upstream allocator reuses a view parent's buffer for
  a fused output where the unfused graph released the source earlier. A fusion that reads an external source to
  its last node needs an `add_alloc_dep` entry in the `ggml_cuda_graph_optimize` prepass (otherwise the
  range check declines it, changing the arithmetic path). HOP-3 added deps for the depth-mix (`mix()`) no-norm
  window and the loop-controller windows in `ggml-cuda.cu`; when a later hop touches a fusion, diff current vs
  reverted-allocator `GGML_CUDA_FUSE_TRACE=1` `ALIAS` lines to catch new declines.
* **Inkling FILL+PAD + upstream rel-bias union (HOP-4):** `src/models/inkling2.cpp` builds/expands the shared
  zero FILL immediately before the PAD, and `ggml-cuda-try-fuse.cu`'s FILL+PAD matcher serves both FILL+PAD and
  the following rel-bias chain in one four-node window. When a later hop reorders the Inkling graph or edits
  PAD/FILL, keep the pair adjacent and run `gate-inkling-decode.sh` (both censuses must fire and every switch
  arm must read one text).
* **HOP-4 Inkling text changed vs HOP-3** (`a66a65c1beb9` on gfx1201, `4f1ee3639a53` on gfx1100/gfx1151)
  because upstream's rel-bias fusion is full-FP32 in k order and documented not bit-identical to the unfused
  `MUL_MAT`; within-box switch arms are identical and the cross-arch 9B oracle remains `aa6691ba9089`.
* **`gate-gdn-epi.sh` q4k arm:** the box still lacks a K-quant `ssm_alpha` GGUF at the gate's `MODEL_Q` path,
  so the q4k arm remains `REPORTED` (f32 + merged arms PASS on tree `2283177634` / `5777c308` with `GPU=0,1,2
  GPU_MERGED=0,1,2 Q_ARM=0`).
* `gate-hc-fusions.sh` box rule: the 95 GB default model's census arms pin `${HIP_VISIBLE_DEVICES:-0}` and
  OOM on one 32 GiB card; run the gate with `HIP_VISIBLE_DEVICES=0,1,2`.
* All later hops: see `LEDGER.md` / `HOP-PLAN.md`.
