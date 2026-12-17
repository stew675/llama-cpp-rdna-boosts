# HANDOFF — read this first in a new session

**Rewritten at the end of every session.** If this file and `LEDGER.md` disagree, the ledger wins and this file
is stale — fix it before starting.

---

## 0. The one-line state

**Campaign opened 2026-12-16 on branch `rebase-261216` of the delivery repo.** The new upstream snapshot is
`c4b6890f8` (348 commits ahead of our base `8e821c729`, 146 shared files, 55 wholesale conflicts). **HOP-0
through HOP-7 are DONE** (210/348 upstream commits carried): HOP-7 carry tip `5cc63c365`, tree
`3eecfb79744e6fc0d7ad19a4e9c7513548c5dfb2`; guard PASS, build ok, coherence `1c5d32ac537d` == HOP-6, HOP-7
ladder green on the final tree (gfx1201; halo cross-arch; fingon arm owed), evidence recorded against tree
`3eecfb79`. **Next: HOP-8** (`e68935ee8..f6b187654`, 30 commits; known risks: q8_1 rows of RMS_NORM*w, FA
tile q4_0/q8_0 K/V, BF16 MUL_MAT/MUL_MAT_ID result — spine).

| | |
|---|---|
| delivery set | `v20-8e821c729-r545`, tip `5c0a68813`, tree `263860adbb3ed340387c919573c44a448387682d`, 20 official `0000`–`0019` + temporary `0300`, no optional, **no `0301`** |
| new upstream snapshot | `c4b6890f8` (`origin/master`, 2026-12-16); `master` in `~/llama.cpp` ff'd to it |
| campaign branches (in `~/llama.cpp`) | `rebase-261216/carry` = delivery tip + carry chain, tip `5cc63c365` (tree `3eecfb79`); `rebase-261216/up` = `e68935ee8` (HOP-7 anchor; move to `f6b187654` for HOP-8); `rebase-261216/set` = not cut; `rdna-boosts` = released fork branch (untouched) |
| delivery repo branch | `rebase-261216` (keep `main` stable; merge back at the very end) |
| remote boxes | `halo`: `hop7-check-261216` = `5cc63c365` (tree `3eecfb79`), built OK, 9B Q8_0 `aa6691ba9089` verified (gfx1151). `fingon`: `hop7-check-261216` = `5cc63c365` (tree `3eecfb79`), built OK with `JOBS=4`; **gfx1100 9B arm still owed** — GPU0 occupied by unrelated resident `llama-server` (23.5/24 GiB, PID 154354, port 8033; do not kill it) |

## 1. THE NEXT ACTION — start HOP-8 (`e68935ee8..f6b187654`, 30 commits)

Work in `~/llama.cpp` on `rebase-261216/carry` (clean, tip `5cc63c365`). Follow `PROCEDURE.md` §2–§5:

```bash
cd ~/llama.cpp
git status --short && git rev-parse --abbrev-ref HEAD   # clean, rebase-261216/carry
git branch -f rebase-261216/up f6b187654
git merge-tree --write-tree --name-only rebase-261216/carry f6b187654 \
  | awk 'NR==1{next} /^$/{exit} {print}' > /home/stew675/llama-cpp-rdna-boosts/wip/upstream-rebase-261216/work/hop-8-mergetree.txt
wc -l < /home/stew675/llama-cpp-rdna-boosts/wip/upstream-rebase-261216/work/hop-8-mergetree.txt
git rev-list --count e68935ee8..f6b187654
cd /home/stew675/llama-cpp-rdna-boosts
wip/upstream-rebase-261216/tools/hop.sh e68935ee8..f6b187654
```

HOP-8's known-risk commits (`HOP-PLAN.md`): `8d406b03c` CUDA write q8_1 rows of RMS_NORM*w (`norm.cu`,
`quantize.cu`, `mmvq.cu`, `mmvf.cu`; delivery norm fusions/fold matchers; census/op matrix),
`fe1563f36` CUDA use q4_0 and q8_0 K/V in tile kernel (16 new FA instances + `generate_cu_files.py`, block
`0004`, `gate-mixed-kv.sh` T-88), `77e37107f` ggml let MUL_MAT and MUL_MAT_ID write a BF16 result (33 shared
files, `supports_op`/BF16 plumbing; T-82 broad union; model-load + op matrix). Carry then validate the spine
gates + cross-arch on `fingon`/`halo` (check `fingon` GPU0 availability first), record evidence against the
final tree, and close HOP-8 in LEDGER/WORKLOG/HANDOFF/DECISIONS as applicable.

## 2. Verify the state in two minutes

```bash
cd ~/llama.cpp && git status --short | wc -l
git rev-parse --abbrev-ref HEAD                         # rebase-261216/carry
git log --oneline -3 rebase-261216/carry
git rev-parse rebase-261216/carry^{tree}                 # 3eecfb79744e6fc0d7ad19a4e9c7513548c5dfb2
cd ~/llama-cpp-rdna-boosts && git branch --show-current   # rebase-261216
grep -n '^| \*\*HOP-7' wip/upstream-rebase-261216/LEDGER.md
```

Note: the build output in `~/llama.cpp` is **`build-rocm/bin/llama-cli`**. The `all` profile is
`~/bin/build-llama-rocm`.

## 3. Standing rules (short form)

* **Delivery wins unless a measurement says otherwise**; union is the default; never `--ours`/`--theirs` a
  region; never drop delivery code without asking.
* `fusion.cu`/`fusion.cuh` are deleted in the delivery — port upstream `fusion.cu` hunks into
  `ggml-cuda-try-fuse.cu` (T-80).
* Upstream's MoE cache stays separate and dormant (`--moe-cache-mib` default off); delivery's CUDA cache is
  primary (D302).
* `qwen4exp`: delivery wins; measure upstream additions (D303). `0301` is already retired (D301). HOP-5 left
  the upstream direct PLE conv branch and the QSA row-list branch out of qwen4exp (delivery fold / QSA path
  stays); generic backend/tests/op code carried — see D303 amendments and §4. HOP-7 added the
  `cb(xn, "norm", il)` layer-device naming on the delivery's unfused chain only and scoped the upstream
  dflash/qwen4 encoder-width check to EAGLE3/DFLASH (qwen4exp in-model MTP drafts have no `target_layer_ids`).
* **BF16 is first-class**; upstream BF16 changes union, never narrow (T-82). HOP-8 is a BF16 spine hop
  (`77e37107f` MUL_MAT/MUL_MAT_ID BF16 results): keep every delivery `supports_op`/predicate/table row and
  prove with `test-backend-ops` + model-load arm.
* **Per-split host weight copy names** (from `759d43c1e`) are `s<N>#<backend>#<source>`; the delivery's
  MoE-cache role parser (`sem_role`/`sem_role_matches`) and Meta split-state stripper accept both that and
  `<backend>#<source>#<index>`. Do not lose that parser compatibility in later hops.
* **HOP-6 scheduler growth in place (`2ce91a907`)**: `ggml_backend_sched_set_graph_size()` owns all scheduler
  table allocation/growth and preserves the delivery block-0019 per-tensor split-id array
  (`hv_tensor_split_ids`, allocated/initialised to `-1`/freed in the helper). If a later hop changes scheduler
  growth or adds per-tensor scheduler arrays, extend that helper rather than the constructor; upstream
  intentionally drops the compute-buffer copies on growth while keeping backend assignments.
* **HOP-6 server service mode (`ab8c2a34c` + follow-ups)**: `tools/server/server-models.cpp` keeps BOTH the
  delivery's `apply_env()` under `SERVER_ROLE_INSTANCE` and upstream's `spawn_env` loop before the router-port
  env. Service routes live only on the `.sock`; `--service-sock` is a new option in `common/arg.cpp`.
  HOP-7 `8ea3a8cca` added `--no-chat-input-special`; `handle_completions_impl` keeps the delivery
  `!prompt.is_array()`/`prompt.is_string()` tool-text-protection guards with upstream's `tokenize_chat_prompt`,
  and `handle_count_tokens` keeps `body_parsed.at("prompt")` + `json_is_array_of_numbers(prompt)` token-array
  counting beside upstream's `tokenize_chat_prompt`. `check-gen-docs.sh` PASSES at HOP-7 (both options doc'd).
* **Signed Q8 / MMVF HOP-7 unions**: `mmvf.cuh` keeps `ggml_cuda_mmvf_block_size` + widened
  `ggml_cuda_should_use_mmvf(..., nchannels_y = 1)`, `ggml-cuda.cu` passes `ne11_mmvf, ..., ne12*ne13`;
  `quantize.cu` uses `mmq_i8x4` + `ggml_cuda_memcpy_1<4>` stores in `quantize_mmq_q8_1`,
  `quantize_mmq_few_store` and the delivery-only `quantize_mmq_q8_1_swiglu` kernel.
* `STOP_TYPE_LIMIT` was split by `f5a555cce` into `STOP_TYPE_LIMIT_{TOKEN,CONTEXT,INDENTATION,TIME}`; the
  delivery-only `kv_full_stop` victim uses `STOP_TYPE_LIMIT_CONTEXT`.
* Text/hash arms: no `-lv`; census arms: `-lv 4`; never `-lv 3`. Pin `HIP_VISIBLE_DEVICES`. Cap every
  potentially blocking command with `timeout`. `llama-cli` always `--single-turn --no-display-prompt`.
  `gate-hc-fusions.sh` census arms pin `${HIP_VISIBLE_DEVICES:-0}` and need `HIP_VISIBLE_DEVICES=0,1,2` on
  the 95 GB model. `gate-moe-promise.sh` fault arm is a pre-existing failure; `test-backend-sched` has 6/692
  pre-existing view-case failures (delivery r327 split rule).
* Credentials/remote: personal fork only `git@github.com:stew675/llama.cpp.git`; never push upstream.
* Remote boxes: `ssh fingon` (gfx1100, 24 GiB; **GPU0 occupied by unrelated resident llama-server, do not
  kill it; check `rocm-smi` before 9B/cross-arch arms**) and `ssh halo` (gfx1151). Start remote builds in
  parallel with `setsid nohup ssh … &`, never `pkill -f build-llama-rocm`; on fingon build with `JOBS=4`
  (box unstable under full-parallel load). Temp branches `hop7-check-261216` are on both boxes (tip
  `5cc63c365`, tree `3eecfb79`, both built OK; updating a checked-out branch needs `git checkout --detach HEAD`
  before `git fetch <bundle> +refs/heads/rebase-261216/carry:refs/heads/hop7-check-261216`).
* Delivery repo work stays on branch `rebase-261216`; merge back to `main` only at the very end.
* `WORKLOG.md` dated headers `YYMMDD.VVV`; today's block at top (last id `261216.016`); roll over previous day
  to `archive/worklog/` at the first entry of a new day.

## 4. Owed / open

* HOP-0..HOP-7 are recorded in `LEDGER.md` with evidence on trees `162f53fa` / `2a48329d` / `2283177634` /
  `5777c308` / `d30a741fb8` / `830309a7` / `3eecfb79` (`gate-evidence.sh show --tree 3eecfb79` shows the
  HOP-7 ladder: coherence, prefill-logits, FA 7793/7793, MUL_MAT 3039/3039, LIGHTNING_INDEXER 374/374,
  `gate-tool-text` 56/56, `gate-meta-slot` PASS, `gate-hc-fusions` PASS, `gate-qwen4exp-quant-coherence`
  PASS, `gate-ple-conv` PASS, test-arg-parser/test-chat/test-server-component, check-gen-docs, shlib,
  cross-arch-9b, GPU faults).
* **`gate-moe-promise.sh` fault arm is a pre-existing failure:** on the HOP-4 tree too, the
  `MOE_EXPERT_TAKEOVER_FAULT=1` 3-device identity-arena arm aborts during capture (exit 134, "ROCm error:
  operation failed due to a previous error during capture"); its `seq` arm passes (no repairs, stale=2304/2592,
  text repeat identical). Not caused by HOP-5/6/7; needs a look before relying on that arm as a release gate.
* **Upstream `test-backend-sched` new `test_host_weight_read_by_several_splits` "view" case** expects 3 splits;
  the delivery's r327 split rule (`split->n_inputs > 0`) yields 2 (output and copy-count checks pass). 6/692
  failures (ROCm0/1/2 x tensor_len 2/4096), all that case; reproduced identically on tree `830309a7` (and
  unchanged code path at HOP-7). Upstream test vs delivery's intentional rule; not a release gate but decide
  whether the test or the behaviour is adapted.
* **`fingon` gfx1100 cross-arch 9B arm owed:** GPU0 used 23.5/24 GiB by a resident `llama-server` (Qwen4-35B-A3B
  on port 8033, PID 154354), so the 9B Q8_0 load OOMs. gfx1201 local and `halo` gfx1151 both read
  `101 chars sha=aa6691ba9089` on tree `3eecfb79`. Retry when GPU0 is free; `fingon` branch
  `hop7-check-261216` is updated to `5cc63c365` and built OK.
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
* **`gate-meta-slot.sh` HOP-7 finding (fixed):** upstream `c0c90515a`'s target-layer encoder-width check was
  auto-merged inside the delivery-extended `EAGLE3 || DFLASH || QWEN4EXP` block and rejected the in-model
  qwen4exp MTP draft (`draft 2048 != target 0`). Guarded to EAGLE3/DFLASH; gate PASSES on the final tree.
* **Generated docs:** `check-gen-docs.sh` PASSES at HOP-7 (`--service-sock` and `--no-chat-input-special`
  documented); the final re-cut still owes a regeneration after any later `common/arg.cpp` change.
* All later hops: see `LEDGER.md` / `HOP-PLAN.md`.
