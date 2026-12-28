# DECISIONS — inherited policy and the questions this climb may open

The full prior registers are binding and live at
[`archive/work/upstream-rebase-261224/DECISIONS.md`](../../../archive/work/upstream-rebase-261224/DECISIONS.md)
(D401–D407, D501–D504) and its predecessors (`...-261220/DECISIONS.md` D401–D407, `...-261216/DECISIONS.md`
D201–D303).  Their rulings carry forward unless this delta changes the facts.  A row marked **OPEN** is a
stop-and-ask under `AGENTS.md` rules 12/13/14.

---

## Carried policy (binding without re-asking)

- **D401** — TQ1_0/TQ2_0: delivery block `0009` stays the active path; never renumber/replace/narrow delivery TQ
  types, predicates or instances.  No TQ commit in this delta; verify only.
- **D402** — Upstream's `src/llama-moe-cache.{cpp,h}` stays separate and dormant; the delivery CUDA slab/expert
  cache (block `0008`) is the primary default path.  Union CLI/fit plumbing (`3bc92c891`) without changing
  delivery defaults or routing expert access through upstream's engine.
- **D403** — `qwen4exp`: delivery graph is the default (QSA derived visibility, PLE conv fold, hc fusions, DFlash
  taps, MTP head); upstream graph changes are adopted only with op-level/four-axis A/B.  `fa786e7e9` touches
  `qwen4exp.cpp` for BF16 activations — union capability, never replace the delivery graph.
- **D404** — Delivery tests in `tests/test-backend-ops/` are preserved; port upstream test additions and keep
  every delivery test/hook.
- **D405** — NextN hidden width and `n_embd_out_impl` row width both stay; widen, never rename/narrow.
- **D406** — Server scheduling: delivery admission/full-stop/parking priority; upstream additions unioned where
  they do not displace a delivery mechanism.
- **D407** — Sparse-tile FA / RDNA tuning: delivery FA gates/instances/bands stay; union upstream FA work only
  where compatible (`fa786e7e9`, `a83f1919f` in this delta).
- **D501–D504** — KV streaming/residency priority; Inkling 2 delivery decode fusions priority; additive
  backend/model families; embeddings contract and server pool API.  Details in the archived 261224 register.

---

## Questions this climb may open

### D601 — BF16 activations (`--act-type bf16`, `fa786e7e9`) vs delivery BF16/default numerics

**Context.**  Upstream adds an opt-in BF16 activation type across 20 shared files, including `llama_cparams`,
context/graph, models and CLI.  The delivery already ships native BF16 K/V and BF16 arithmetic on its own
gates/defaults.

**Carried rule (proposed, verify at HOP-3).**  Upstream's capability is opt-in (`--act-type bf16`, default not
moved) and must be unioned without replacing or narrowing any delivery BF16 path, default-on numeric arm or
generated-doc option.  If the union would require a choice between an upstream default and a delivery default,
STOP and ask; do not silently pick.  No measurement here is assumed — an op-level numeric read is owed for any
path whose default moves.

**Status:** WATCH — no decision needed yet; resolve at HOP-3 if the conflict is structural.

### D602 — OPEN: ping-pong re-cut at `fa786e7e9` (`--act-type bf16` structural stop)

**Question for the maintainer.**  HOP-3 stopped at `fa786e7e9` with 7 structural conflicts (see `LEDGER.md`
HOP-3): `llama-context.{cpp,h}` graph-reserve split + cparams fields, `delta-net-base.cpp` BF16 conv-window,
`qwen35.cpp`/`qwen35moe.cpp` logits-F32 MTP block, and `qwen4exp.cpp` BF16 compute-type plumbing against the
delivery's fused HC mixer/residual and `build_layer_ffn(..., cur_full, reduce_scatter)` graph.

**Proposed union (needs approval).**  Follow the ping-pong procedure: keep `rebase-261227/up` at `fa786e7e9`,
create `rebase-261227/set` from pristine `fa786e7e9` via `scripts/apply-all.sh`, resolve each delivery block
that refuses to apply in the source tree, keeping every delivery mechanism/default (D403 qwen4exp graph, delivery
HC fusions, two-lane scheduler, node-budget check, MTP graph) as priority and adding upstream's opt-in BF16
activation capability around it (`act_type_req`/`act_type`, `qwen4exp_compute_type`/`to_type`, BF16 conv-window
cast, logits-F32 head).  `--act-type bf16` remains opt-in and default paths stay F32; no delivery BF16 path or
numeric default is narrowed.  Then validate all features and re-cut `patches/` + `release.json` at `fa786e7e9`
on the campaign branch (not `main`/release) before continuing to `a83f1919f`/`fd36a77cf` and the rest of the
climb.

**Status:** **APPROVED 2026-12-27 — EXECUTED 2026-12-27** (see `LEDGER.md` HOP-3 and `WORKLOG.md` 261227.039):
ping-pong re-cut performed at `fa786e7e9`; set tree `d3f65ddb27e0be2a851e00b125c5c83cb3a84339`, `release.json`
re-cut to `v20-fa786e7e9-r675` on the campaign branch only (no release/tag/push/main merge).  BF16 union/cleanup
implemented: tensor/relaxed-tensor splits supported; host-MoE/MoE arena supported via `llm_graph_f32_act()`;
two-lane/KV streaming/attendance/MTP carry the resolved type; F32-only delivery BF16 paths guarded off on BF16
operands (qwen4exp fused HC mixer/combine falls back to upstream BF16 chain); `--act-type bf16` stays opt-in and
default F32 unchanged (`0.000000 / 100.000 %`); BF16 candidate `0.000783 / 98.696 %`; `scripts/numeric-defaults.tsv`
row `r675-act-type-bf16`.  Original question/direction follows.  Direction recorded: union upstream's opt-in BF16 activation capability with the delivery's
BF16-activation environment variables/switches, and use this integration as an opportunity to clean up how those
activation knobs are selected and activated, covering the corner cases (tensor split, host-resident MoE cache,
two-lane prefill, streaming KV, host weights, and the delivery's BF16 producer/cache/dense/legacy arms).  Keep
every delivery mechanism/default priority, `--act-type bf16` opt-in, and no delivery BF16 path or numeric
default narrowed; any new default-on/lossy arm still follows the numeric-default policy and gates.  No release,
tag, push, `main` merge or block structure change is approved by this row.


### D603 — OPEN: promotion/release approval for `v20-96585a55b-r677`

**Question for the maintainer.**  The climb reached `96585a55b`: final re-cut tree
`83bb8dc837e473ca18a4c1e861b620f4b2fc17fc` (set tip `a02ef6e47`, derived tip `b72faa48b`, release
`v20-96585a55b-r677`, base `96585a55b`) with all blockers green and final-tree checks PASS.  Promotion
(merge `rebase-261227` to `main`, tag, push, fork `rdna-boosts` refresh, off-host containers) is the
maintainer's decision (`AGENTS.md` authorization stop).  Findings to review: block `0006` MMB cache
zombie-buffer reuse fix (PR #550 regression, arithmetic unchanged), block `0014` sampling union +
`gate-fast-topk-penalties.sh` hipBLASLt pin, block `0000` GDN test-case signature mapping and
`gate-hc-base-copy.sh` attributed anchor (`a6aa7c878368`).  **Status:** **APPROVED 2026-12-28 — EXECUTED 2026-12-28**: merged `rebase-261227` to `main`, tagged/pushed `v20-96585a55b-r677`, refreshed and pushed the personal fork `rdna-boosts` (`b72faa48b`), off-host container build on `radiance` in progress (`scripts/build-containers.sh --verify-only` owed once the worker reports).  Campaign archived to `archive/work/upstream-rebase-261227/`.
