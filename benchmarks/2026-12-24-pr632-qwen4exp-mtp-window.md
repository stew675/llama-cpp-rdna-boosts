# PR #632 — qwen4exp sparse-MTP draft KV window (r626)

**Submission.**  PR #632 (`@briansp2020`, base r618, applies on r625; submission archived under
`archive/work/pr-632-qwen4exp-mtp-window-r618/`).  With Qwen4 (`qwen4exp`) and the default sparse MTP
draft (`LLAMA_MTP_SPARSE` on), `create_memory` built the draft's `llama_memory_hybrid_idx` (attention +
indexer cache) before `create_memory_attn`'s window logic, so `--spec-draft-kv-window auto|N` was silently
ignored: neither the granted INFO nor the declined WARN printed and the draft cache stayed `-c` cells.
The patch routes a granted window to the plain KV cache with dense draft attention (the indexer cache has
no window and only the plain cache can be a ring), logs the reroute beside the window-geometry INFO, keeps
the sparse hybrid-idx cache at full `-c` cells with the same declined WARN when the window is declined,
and makes `graph_mtp` follow the memory type `create_memory` actually built (`dynamic_cast` to
`llama_memory_hybrid_idx_context`) instead of re-deciding from the env.  `--spec-draft-kv-window 0`
(default) is unchanged.

**Platform and reproduction.**  Linux gfx1201 (`radix`, R9700, ROCm 10.2) and the submission's gfx1100
ROCm 10.1 box.  Final tree `fda7ab6baf6a329b3fc09a48bc8dd72a846dc201` (derived tip `e5dd868ca`), model
Qwen4-35B-A3B UD-IQ4_XS (embedded MTP, the submission's model class), greedy seed 42, `q8_0` K/V.

**New gate — gate 77 `scripts/gate-qwen4exp-mtp-window.sh` (PASS).**  Qwen4-35B-A3B UD-IQ4_XS, 1 GPU,
`-c 8192 --kv-unified`, MTP-2, `prose-rdna-boosts.txt`, 64-token reply:

| arm | log/census | draft reserve | greedy text | draft acceptance |
|---|---|---|---|---|
| default (`window 0`) | sparse hybrid-idx memory; **no** window INFO/WARN | `kv cells 8192` | `198 chars sha=f798027a6384` | `0.56897 (33/58)` |
| grant (`window 1024`) | reroute INFO + geometry INFO `1024 / 1536 of 8192 cells`; no hybrid-idx; only target indexer cache (1 `creating indexer` line) | `kv cells 1536, MTP draft window` | `198 chars sha=f798027a6384` | `0.38571 (27/70)` |
| reference (`LLAMA_MTP_SPARSE=0`, window 1024) | plain-cache geometry INFO; no hybrid-idx | `kv cells 1536, MTP draft window` | `198 chars sha=f798027a6384` | `0.38571 (27/70)` — identical to grant |
| declined N (`window 8192`) | declined WARN names N; sparse hybrid-idx stays; 2 indexer caches; no grant/geometry INFO | `kv cells 8192` | `198 chars sha=f798027a6384` | `0.56897 (33/58)` — identical to default |
| declined auto (`-c 67584 -np 2`, auto) | declined WARN names the 65536-cell cap; sparse stays; no grant/geometry INFO | — | `198 chars sha=f798027a6384` | — |

0 abort strings; GPU journal clean over the gate window.  The granted arm matches the sparse-off+window
reference on **text and exact acceptance counts**, which is the check that the reroute is the same memory
and graph rather than a coincidentally similar answer.

**Larger-context arm (`-c 131072`, 1 GPU, `--kv-unified`, `q8_0` K/V, MTP-2, 256-token reply on
`prose-rdna-boosts.txt`).**  All arms text `742 chars sha=d6e28ed56682`, 0 faults:

| arm | draft KV cache | device free VRAM (breakdown) | draft acceptance |
|---|---|---|---|
| default (window 0) | 136.00 MiB attention + 17.00 MiB indexer = **153.00 MiB** | 10,379 MiB | `0.77000 (154/200)` |
| grant (window 1024) | **1.59 MiB** (1536 cells, no indexer cache) | 10,593 MiB (**+214 MiB**) | `0.54959 (133/242)` |
| sparse-off + window 1024 | 1.59 MiB | 10,593 MiB | `0.54959 (133/242)` — identical to grant |
| declined N (131072) | 153.00 MiB | 10,379 MiB | `0.77000 (154/200)` |

The window below the prompt depth costs draft acceptance (0.770 -> 0.550), exactly the documented cost of
`--spec-draft-kv-window`; it never moves the target's text, and the grant arm equals sparse-off+window
exactly.  The submission's 7900 XTX ROCm 10.1 VRAM delta 21,953 -> 21,675 MiB reproduces in mechanism and
direction (their host shape reports a larger total delta than this one's 214 MiB); their three text hashes
and acceptance counts remain theirs.

**Separate `-md` head check.**  Qwen4-35B-A3B Q4_K_M + its separate `mtp-Qwen4-35B-A3B-Q4_0.gguf` head,
`-c 8192`, `--spec-draft-kv-window 1024`: logs the granted reroute and the plain-cache geometry line (draft
cache 1536 cells), while the draft reserve still conservatively charges the full 8192 cells (the
`shares_model` guard is unchanged).  This disproves `ENVIRONMENT.md` §17.2's old "only an embedded MTP
head" claim for a separate qwen4exp head; docs and `common/draft-reserve.cpp`'s comment are corrected.

**Integration adaptations.**
1. Folded into existing block `0014` only: `src/models/qwen4exp.cpp` (include `llama-ext.h`, the
   `create_memory` window branch/comment, `graph_mtp`'s `dynamic_cast` + comment) and
   `common/draft-reserve.cpp` (comment only); no block added, renumbered or retired.
2. Added `scripts/gate-qwen4exp-mtp-window.sh` (gate 77) and documented it in `MANIFESTS.md` /
   `scripts/README.md`; no existing gate reached this path.
3. Corrected the submission's "logged in one INFO line": a granted reroute prints one reroute INFO plus the
   existing window-geometry INFO (two lines); `ENVIRONMENT.md` §17.2 and §3 say so.
4. Corrected the separate `-md` head/reserve claim in `ENVIRONMENT.md` §17.2 and `common/draft-reserve.cpp`;
   the reserve's over-charge for a separate head is safe and deliberately left unchanged.
5. No new env var, CLI option, define or TODO item; closure stays 7 within ratchet 32, syntax 63, rung
   reconciliation 0 unexplained / 0 moved / 0 new, hub churn 0, credit 0 debt, check 14 OK.

**Gates (local gfx1201 / ROCm 10.2 unless noted, tree `fda7ab6baf6a329b3fc09a48bc8dd72a846dc201`).**
`validate-set.sh` PASS (strict 21/21, tree match, closure 7 within ratchet 32, syntax 63, rung 0
unexplained / 0 moved / 0 new, hub churn 0, credit 0 debt, check 14 OK); whole-set `all` build rc 0;
`check-shlib-symbols.sh` 16/16; `check-gen-docs.sh` OK; `check-credit.sh` PASS; `check-offline-tests.sh`
PASS (4 environment-exempt); `gate-qwen4exp-mtp-window.sh` (gate 77) **PASS**; `gate-spec-draft-window.sh`
(gate 17) **PASS** (all 6 steps win==win0 byte-identical, mtmd ring fallback 135 chars, all
auto/default policy arms); canonical `gate-prefill-logits.sh` **0.000000 / 100.000 %**;
`gate-spec-purity.sh --no-probe --no-four-axis` PASS (q8_0 `7faa30b876f7`, bf16 `9fde951db8b9`, 3-device
tensor); `gate-spec-gdn-split.sh` PASS (one prefill tail 16, all four texts `02c3e328c0ca`, `n_rs_seq`
0/4/15/4); `gate-mtp-dev-rows.sh` PASS (`ef279d67a708`, acceptance 84/126 both, `h_nextn` buffer yes/no);
`gate-mtp-hnorm.sh` PASS (`5794 chars sha=d21d66073e43`, acceptance 0.72917 / 0.72002);
`gate-moe-residency-repro.sh --quick` PASS (claim 4/4 `86b796d314e3`, rows-host 4/4, pressure/trigger agree,
evictions 9154, acceptance 0.68836); coherence Qwen3.5-4B Q8_0 n24 `111 chars sha=7e6229b260f6` on 1 GPU and
3-GPU `-sm tensor`; MTP four-axis Protocol A on Qwen3.6-35B-A3B UD-Q4_K_M 1 GPU (`-n 3000`, `draft-mtp
n3`, pins `ROCBLAS_USE_HIPBLASLT=0 MOE_EXPERT_HEATMAP=load`) `none == draft-mtp` all axes (R `9416
9fb18591ceb1` acc 0.80227, P `5678 3a40aac83d3b` 0.75637, C `12771 f8763d74aa88` 0.88649, K `2173
b99f18798b64` 0.98148); `llama-batched-bench -npp 16 -ntg 32 -npl 1,4,8` on Qwen3.8-27B Q8_0 3-GPU tensor
rc 0 (TG 38.53 / 141.70 / 234.60 t/s); cross-arch carrier builds rc 0 on gfx1100 (`fingon`, coherence 9B
`116 chars sha=0fcee4c7c9cb`) and gfx1151 (`halo`, coherence 4B `111 chars sha=7e6229b260f6`); GPU journal
clean; `gate-optional-build.sh` SKIP (0 optional artifacts).
