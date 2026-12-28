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
