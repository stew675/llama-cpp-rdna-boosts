# RESOLUTION — PR #611, moe-cache hygiene/telemetry and MTP tail-skip, promoted r610

**Status: PROMOTED (2026-12-23, r610).**  Contributor PR #611 (`@zhq445078388`) carries three
standalone commits on r604: the decode `expert H2D traffic` MiB/token denominator fix (a decode-policy
per-table token census replacing the graph-capture-blind dispatch census, with both logged), zero-write
heat-map hygiene (read-only/disabled/clean skip D2H and writes; no header-only stub; `MIN_DELTA=1024`,
`EXIT_ONLY=0`, debounce default `600 s`), a Windows HIP commit-headroom guard before implicit pinned
growth (`MOE_HOST_POOL_COMMIT_HEADROOM_MIB`, default `4096 MiB`), and the output-neutral qwen4exp MTP
nextn-tail skip (`LLAMA_QWEN4EXP_MTP_SKIP_TAIL2`, default on; accepts both `LLM_GRAPH_TYPE_DEFAULT`
and `_DECODER`; reserve keeps the full tail; `allow_reuse` keys on the skip).

**Assessment.**  Sound and accurate.  The three commits apply cleanly on r604 and, in order, on r609;
the claims reproduce on Linux gfx1201 / ROCm 10.2: the telemetry line on the MoE host-expert shape
reads `expert H2D traffic: ... over ~38 tokens = 278.10 MiB/token [token source: decode policy;
decode calls ~33; dispatch-census estimate ~4 tokens]`; the heat-map read-only load leaves the
sidecar dir empty (0 writes); the MTP tail skip fires on a qwen4exp server arm
(`LLAMA_QWEN4EXP_MTP_SKIP_TAIL2 active: skipping unused full-row layer-tail export (n_tokens=1870,
pos=[0..1869])`) and `=0` does not, with identical text (`87 chars sha=0749c3633d065461`) and
acceptance (`13/28 = 0.46429`).  The contributor's Windows 11 / 2x R9700 arms remain theirs.

**Integration adaptations.**  (1) Folded by current line ownership into blocks `0012` (all
`moe-expert-cache.cu` hunks except the `report_locked()` denominator/log, plus all `llama-context.cpp`,
`llama-graph.{cpp,h}` and `models/qwen4exp.cpp` hunks) and `0016` (the `report_locked()` hunk, whose
lines are block-0016-owned); the submission named `0008`/`0012`/`0013`, but those lines no longer live
there and no block was added, renumbered or retired.  (2) Kept the PR's default-on policy (tail skip
on with `=0` kill switch; heat-map debounce `600`, `MIN_DELTA=1024`, `EXIT_ONLY=0`; Windows commit
headroom `4096 MiB`, `0` disables) and documented the new variables in `ENVIRONMENT.md` §1.2/§1.2.1
and `DIAGNOSTIC.md` §1.2/§3.  (3) Verified the Win32-only branch with the Windows-target parser and
Linux preprocessor neutrality; no Windows hardware here, so the contributor's Windows probes remain
theirs.

**Found along the way (pre-existing, not PR-caused).**  `scripts/gate-host-pool.sh` initially read **59/61**
on this tree: its `pinlate` text arm (`MOE_HOST_POOL_PIN_FAULT=late`) reported no latch line and 0
pre-latch fills because the shared per-device bounce ring is pre-allocated during prefill (0 regrows)
before `g_routed_op_seen`; the same two failures reproduce on the r609 baseline build (`1498f8c70`,
`pinlate` reads shared 8 entries / 0 regrows), so the arm was vacuous on the current model-sidecar
state and is a pre-existing gate defect, not a regression of this PR.  Fixed in the gate: both the text and KLD mixture
arms pin `MOE_HOST_POOL_SHARED_BOUNCE=0` so the per-table ring reaches the latch deterministically
(the shared ring's own latch path is not reached by this shape); full gate **61/61**.

**Validation (tree `0727acf0a8ca964a94cf0b335238589054f7489a`, derived tip `c25678986`).**
Whole-set `all` build rc 0; `validate-set.sh` PASS; `check-shlib-symbols.sh` 16/16;
`check-gen-docs.sh` OK; `check-offline-tests.sh` PASS; canonical `gate-prefill-logits.sh`
**0.000000 / 100.000 %**; `test-arg-parser` OK; `test-llama-archs -a qwen4exp` 4/4;
`test-backend-ops -o MUL_MAT_ID` 1793/1793; `gate-mtp-dev-rows.sh` PASS (text `ef279d67a708`,
acceptance 84/126 both arms, device buffer yes/no); `gate-mtp-hnorm.sh` PASS (text `d21d66073e43`
across plain/grouped/whole-width; acceptance moves 0.72917 / 0.72002); `gate-moe-residency-repro.sh
--quick` PASS (claim 4/4 `86b796d314e3`, rows-host 4/4, pressure/trigger agree, evictions 9177,
acceptance 0.68836); `gate-moe-promise.sh --seq-only` PASS (`broken=0 repaired=0 stale=2304`);
`gate-spec-purity.sh --no-probe --no-four-axis` PASS (q8_0 `7faa30b876f7`, bf16 `9fde951db8b9`, 3-device
tensor); MTP four-axis Protocol A on Qwen3.6-35B-A3B UD-Q4_K_M 1 GPU (`-n 3000`, `draft-mtp n3`)
`none == draft-mtp` all axes (R `87870767ff66`, P `83c8ddd5aac7`, C `8a6a5dbf15cb`, K `b99f18798b64`);
`llama-batched-bench -npp 16 -ntg 32 -npl 1,4,8` on Qwen3.8-27B Q8_0 3-GPU tensor rc 0 (TG 32.59 /
138.80 / 235.65 t/s); coherence Qwen3.5-4B Q8_0 n24 `111 chars sha=7e6229b260f6` on 1 GPU and 3-GPU
tensor; host-expert Qwen3.6-35B-A3B Q8_0 2-GPU layer and 3-GPU tensor `139 chars sha=e2dde701fc04`;
cross-arch builds/coherence on gfx1100 (`fingon`, 9B `0fcee4c7c9cb`) and gfx1151 (`halo`, 4B
`7e6229b260f6`); GPU journal clean over the gate windows.

Record: `WORKLOG.md` 261223.013; `INVARIANTS.md` r610; `patches/README.md` 261223.013;
`benchmarks/2026-12-23-pr611-moe-cache-hygiene.md`; `CONTRIBUTORS.md`; blocks `0012` + `0016`.
