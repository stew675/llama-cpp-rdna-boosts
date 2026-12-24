# PR #623 — decode graph retention, M4-D device h ping-pong and exact greedy device argmax (r622)

**Submission.** PR #623 (`@zhq445078388`, base `v20-6a72ead81-r617`, tree `d29c824d`), three commits/cherry-pickable
patches archived under `archive/work/pr-623-mtp-graph-retention-device-h-greedy-argmax-r617/`: (1) `ggml-cuda`
decode graph retention (`ggml_cuda_graph_node_match` buffer-handle-free node compare plus `prop_bufs` buffer metadata,
full node/source structural key, 256-entry LRU map cap in `graph-cache-lru.h`, plain-`cudaFree` graph memory
generation, multi-token width check before the key); (2) M4-D device-resident 2-slot `h_nextn` ping-pong with Meta
wrapper compatibility for `-sm tensor`; (3) MTP-CHAIN Phase 1 exact greedy device argmax kernel (`mtp-greedy.cu`,
mapped pinned host poll, multi-lane `-sm tensor` merge with strict lowest-global-id tie-break and NaN/+Inf poisoning).

**Host fold.** Folded by line ownership into blocks `0001` (`graph-cache-lru.h`, `graph.cuh`), `0013`
(`common/speculative.cpp`, `mtp-greedy.{cu,cuh}`, `llama-mtp-helpers.h`, MTP `llama-context`/`llama-graph`/`llama-ext`
hunks, `tests/test-mtp-helpers.cpp`) and `0016` (`ggml-cuda.cu` retention hunks + greedy include/proc-address
exposure).  No block added/renumbered/retired.  Adaptations: M4-D log line renamed from `... h_nextn buffer size` to
`M4-D draft ping-pong buffer size` (fixes `gate-mtp-dev-rows.sh` mistaking the draft ping-pong buffer for the target
`h_nextn` buffer on the host arm); fast-greedy single-device path explicitly declines views/non-contiguous/multi-row
logits; `temp` eligibility is `temp <= 0.0f` (NaN excluded); offline test added.

**Functional verification (Linux gfx1201 / ROCm 10.2, tree `6cd9b357f7e30415dd4e595b8da8dc8bc50caa4a`, derived tip
`527d029b7`).**  Qwen3.5-4B Q8_0 `--spec-type draft-mtp --spec-draft-n-max 3`, greedy seed 42: M4-D yes, greedy path
ready (1 lane on one GPU, 2 lanes on 2-GPU `-sm tensor`, 3 lanes on 3-GPU `-sm tensor`); default vs
`LLAMA_MTP_DRAFT_DEV_H=0 LLAMA_MTP_DEV_GREEDY=0` read identical text `220 chars sha=6ff72e08d38b` and acceptance
33/40 (0.82500) on all three device counts.  Flash-Next GSQ-RCO-IQ3_S + shared `-md` Q4_K_M MTP, 3-GPU `-sm tensor`,
`-c 2048 -n 16`: M4-D yes, 3 lanes, default vs off identical `89 chars sha=b564304f8c3d`, acceptance 4/7 both.
`--spec-draft-mtp-vocab 4096` and `--spec-draft-p-min 0.5` keep identical acceptance 23/24 (the latter disables the
fast path by design); `--spec-draft-p-min 0` enables it.  Two-slot server smoke (`-np 2 --kv-unified`, 4B): M4-D
buffer 4 rows (2*n_seq_max), both concurrent requests completed, acceptance 15/23 each, no abort.

**Performance (Linux gfx1201; the submission's Windows 11 / 2x R9700 arms remain theirs).**  Single-run llama-cli A/B
on Qwen3.8-27B UD-Q4_K_XL, `-f prompts/prose-rdna-boosts.txt -n 128 --seed 42 --temp 0`, pins
`ROCBLAS_USE_HIPBLASLT=0`: 2-GPU `-sm layer` default 53.8 t/s vs all-off 53.4 t/s, text `530 chars
sha=28197357bdb6` both; 3-GPU `-sm tensor` default 90.7 t/s vs off 91.4 t/s, text `534 chars sha=7b54a1ae72b3` both —
flat within single-run noise on this box.  A 4B `-sm layer` `GGML_CUDA_GRAPH_TRACE=1` run read identical
`direct=31 replay=93 capture=6 properties_changed=0` both arms (`gate-graph-replay-width.sh` is the graph-cache
release oracle and PASSes).  The submission's reported Windows gains (`-sm layer` draft median 6.332 -> 5.581 ms,
verify 28.586 -> 27.465 ms; `-sm tensor` `dur_g/call` 6.0458 -> 5.7741 ms) were not reproduced/claimed here.

**Validation (final tree, local gfx1201 unless noted).**  `validate-set.sh` PASS (strict 21/21, tree match, closure 6
within ratchet 32, block syntax 63, rung 0 unexplained / 0 moved / 6 new envs, hub churn 1 code header
`src/llama-graph.h`, credit 0 debt, check 14 OK); whole-set `all` build rc 0; `test-mtp-helpers` PASS (ROCm and CPU);
`check-shlib-symbols.sh` 16/16; `check-gen-docs.sh` OK; `check-offline-tests.sh` PASS (4 environment-exempt);
`gate-prefill-logits.sh` **0.000000 / 100.000 %**; `gate-meta-slot.sh` PASS (`568 chars sha=50ef4385ff0b`,
non-vacuity `547 chars sha=a3165603391a`); `gate-mtp-dev-rows.sh` PASS (`ef279d67a708`, acceptance 84/126 both,
device buffer yes/no); `gate-graph-replay-width.sh` PASS; `gate-spec-purity.sh --no-probe --no-four-axis` PASS
(q8_0 `7faa30b876f7`, bf16 `9fde951db8b9`); `gate-moe-residency-repro.sh --quick` PASS (claim 4/4 `86b796d314e3`,
rows-host 4/4, evictions 9158, acceptance 0.68836); MTP four-axis Protocol A on Qwen3.6-35B-A3B UD-Q4_K_M 1 GPU
(`-n 3000`, `draft-mtp n3`, pins `ROCBLAS_USE_HIPBLASLT=0 MOE_EXPERT_HEATMAP=load`): `none == draft-mtp` on all axes
(R `9416 9fb18591ceb1` 219.4/114.8 t/s, P `5678 3a40aac83d3b` 204.5/112.8, C `12771 f8763d74aa88` 237.1/115.4, K
`2173 b99f18798b64` 256.1/116.1); `llama-batched-bench -npp 16 -ntg 32 -npl 1,4,8` on Qwen3.8-27B Q8_0 3-GPU tensor
rc 0 (TG 32.53 / 136.75 / 236.15 t/s); coherence Qwen3.5-4B Q8_0 n24 `111 chars sha=7e6229b260f6` on 1 GPU and
3-GPU tensor; cross-arch carrier builds at tree `6cd9b35` rc 0 with `test-mtp-helpers` PASS and coherence on gfx1100
(`fingon`, 9B `116 chars sha=0fcee4c7c9cb`) and gfx1151 (`halo`, 4B `111 chars sha=7e6229b260f6`); GPU journal clean
over the gate windows; `gate-optional-build.sh` SKIP.
