# DECISIONS — the open questions this climb must carry, and the ones it inherits

The previous campaign's register is
[`archive/work/upstream-rebase-261216/DECISIONS.md`](../../archive/work/upstream-rebase-261216/DECISIONS.md)
(D201/D203 `0301` retired, D302 MoE cache separate, D303 qwen4exp delivery wins, plus the HOP-1…HOP-12
carry notes). Its rulings carry forward unless this delta changes the facts.

A row marked **OPEN** is a stop-and-ask under `AGENTS.md` rules 12/13/14: do not commit a resolution that
settles it without the maintainer's answer. A row marked **CARRIED** records the inherited policy and the
question this delta asks about it.

---

## D401 — CARRIED / OPEN question: upstream CUDA TQ1_0/TQ2_0 support beside delivery block `0009`

**Context.** `775593b4b` (HOP-7) adds upstream CUDA support for TQ1_0/TQ2_0 (589 lines, 19 files). Delivery
block `0009` is the whole-cloth TQ1_0/TQ2_0 path from contributor PR #358 with its own kernels, authorship
trailer and `gate-tq.sh` (`LLAMA_TEST_OP_NMSE=1` must read exactly 0 on every value, three-arm text identity,
census non-vacuity, non-TQ neutrality).

**Carried policy.** Never replace, renumber or narrow the delivery's TQ types/predicates/instances; keep the
contributor authorship and credit (`CONTRIBUTORS.md`, `scripts/check-credit.sh`).

**Question for the maintainer.** If both support TQ1_0/TQ2_0 on CUDA/HIP and can coexist (e.g. upstream's
new load-path/instance table as an additional route while the delivery's kernel family stays the default),
is the desired outcome the union with a census naming which ran, or should upstream's support be kept
unreachable/inert on the delivery path? Any competing dispatch hunk is a stop-and-ask.

**Maintainer's ruling (2026-12-20).** Measure both implementations. If upstream's TQ path is at least as
performant as the delivery's, retire the delivery's version (the measurement is reported and the drop is
recorded; do not replace on performance parity unattested by an op-level/end-to-end measurement). Until that
measurement exists, keep the delivery's TQ path and its `gate-tq.sh` oracle.
**HOP-7 outcome (tree `7dc8e8b3`, 2026-12-20).** Upstream `775593b4b` is unioned additively and **inert on AMD**:
upstream's own `ggml_cuda_should_use_mmq()` sets `mmq_supported = !GGML_CUDA_CC_IS_AMD(cc)` for TQ1_0/TQ2_0, and
delivery `supports_op` / `ggml_cuda_mul_mat` routes TQ MUL_MAT to `tq.cu` on HIP (upstream's MMQ/MMVQ TQ arms are
not dispatched; GET_ROWS uses the delivery kq path).  No competing dispatch existed to choose between, so **no
delivery TQ code was retired**; block `0009` stays the active path.  Measurement report: delivery TQ
`gate-tq.sh` **PASS 18/18** (NMSE exactly 0 on 61 MUL_MAT + 16 GET_ROWS, three-arm text identity, census
default/fuse-off/CPU-off, dense neutrality); upstream path could not be measured as an arm on this box without a
temporary dispatch switch because its AMD guard and the delivery `supports_op` shadow it.  Keep delivery TQ;
upstream's CUDA TQ support (convert/dequantize/vecdotq/mmq/mmvq/load-tiles/configs/instances) remains as an
additional capability.  **Status:** CARRIED — no retirement; delivery TQ path is the default and is gate-green.

---

## D402 — CARRIED (policy): upstream MoE cache stays separate and dormant

**Ruling (carried from D202/D302, the maintainer's decision recorded in substance 2026-12-16/17).**
Upstream's host-side expert cache (`src/llama-moe-cache.cpp`/`.h`) and the delivery's CUDA slab/expert cache
(`ggml/src/ggml-cuda/moe-expert-cache.{cu,h}`, block `0008`) are **two engines**, kept separate. Upstream's
engine stays whole and dormant (`--moe-cache-mib` default off; the delivery's CUDA cache is the primary
default path). Do not route the delivery's expert access through upstream's cache, share its residency
policy, or let it change `-lme`/`--host-experts` placement.

**This delta adds:** `4fd791031` (Gate/Up/Swiglu hunk in upstream's cache), `0c93da0d7` (`--moe-cache-fit`:
upstream's CLI/fit/context plumbing across 18 shared files), `000778bff` (in-graph lookup after experts
pinned). **Adaptation:** keep the delivery's two edits in `src/llama-moe-cache.cpp`
(`llm_split_mode_is_tensor_like(model.split_mode())` and the `GGML_OP_RESHAPE` `sel` cross-check); union the
CLI/help/fit plumbing without changing delivery defaults; inspect `4fd791031` so it does not leak into the
delivery fusion dispatcher. **Status:** CARRIED (no new approval needed unless a hunk would change the
delivery default or route).

---

## D403 — CARRIED (policy): `qwen4exp` delivery wins; measure genuine additions

**Ruling (carried from D201/D203).** `0301` stays retired (`n_blocks` 20 / `n_temporary` 1 / `n_default` 21,
no `0301` in `patches/`). The delivery's `qwen4exp.cpp` graph is the default: QSA derived visibility, PLE conv
fold, hc fusions, DFlash layer-input taps, MTP head.

**This delta's upstream `qwen4exp.cpp` commits:** `858a5fe92` (reject PLE metadata with overlapping head
ranges — additive validation, keep), `77ea610b2` (NextN width, see D405), `b8cf501a3` (create_memory move, T-102),
`79513e8fb` (attention output gate on strided view, drop `cont` — **measure op-level** against the delivery
graph before adopting; keep both arms and record owed measurement if not measurable now).

**Status:** CARRIED. No default may be replaced without an op-level measurement.

---

## D404 — CARRIED (policy): `test-backend-ops` split — delivery tests are re-homed, none dropped

**Context.** `ef5421c58` deletes `tests/test-backend-ops.cpp` and splits it per op group; the delivery adds
test cases/harness hooks in blocks `0000`, `0004`, `0006`.

**Ruling.** Port every delivery test/hook into the new group file (`common.{cpp,h}`, `fusion.cpp`,
`attention.cpp`, `gemm.cpp`, `other.cpp`) rather than resurrecting the old file or dropping cases. The
re-cut's block attribution of those tests follows the new files. **Status:** CARRIED (a resolution rule, not
a feature choice; the block structure is unchanged).

---

## D405 — CARRIED / OPEN question: NextN hidden-state width vs `n_embd_out` vs `n_embd_out_impl`

**Context.** `77ea610b2` (HOP-6) separates the NextN hidden-state width from `n_embd_out` across 15 files. The
delivery carries `n_embd_out_impl` and the `gate-embeddings.sh` row-width contract (r486).

**Carried policy.** Keep both capabilities: add upstream's field/plumbing without renaming, removing or
narrowing the delivery's `n_embd_out_impl`/embeddings behaviour.

**Question for the maintainer.** If the two widths cannot be represented without a single canonical field
(e.g. upstream renames `n_embd_out` semantics in `llama_hparams` and the delivery's `n_embd_out_impl` is a
runtime graph width), confirm the union shape: keep `n_embd_out_impl` as the graph-produced width and add
upstream's separate NextN width alongside it.

**Maintainer's ruling (2026-12-20).** Keep both capabilities, and verify there are no correctness issues:
run `gate-embeddings.sh`, an MTP/NextN model-load + decode arm, and the prefill-logit/coherence oracles.
**Union shape taken at HOP-6 (tree `bd295c793`).** Both widths are kept: `qwen4exp.cpp`/`deepseek4.cpp` set
`n_embd_out_impl = n_embd_nextn_impl = hc_mult * n_embd`; `deepseek41.cpp` sets `n_embd_out_impl = n_embd` and
`n_embd_nextn_impl = 0`.  `n_embd_nextn()` is the wide NextN width and `n_embd_out()` remains wide, so the
delivery `embd_row`/`gate-embeddings.sh` row-width contract and its non-vacuity hold.  Verification: coherence
`1c5d32ac537d` == HOP-0..5, prefill-logits KLD `0.000000 / 100.000 %`, `gate-embeddings.sh` 4/4 PASS
(`n_embd=2048`, `n_embd_out=8192`), Qwen4-35B-A3B Q4_K_M MTP sidecar decode target text `21760620d4ab` == no-MTP.
**Status:** CARRIED — union implemented and correctness verified at HOP-6.

---

## D406 — CARRIED (policy): server scheduling union has the delivery's priority

**Context.** `7de71dc21` (shared-prefix prompt across slots, HOP-5) and `a537382b2` (pause/recompute when the
unified KV cache is full, HOP-8) land on delivery block `0016`'s admission / KV full-stop / parking /
slot-scheduler code; `bc90d5510`, `3e3b48794`, `075e6c75d` also touch the server surface.

**Ruling.** Make **one** union scheduling site with the delivery's admission, victim rule, `n_batch_fill` cap,
parking and reuse ordering taking priority; add upstream's new capability where it does not displace a
delivery arm. Do not drop a delivery gate arm; run `gate-kv-admit.sh` (and `--self-test`),
`gate-park-idle-slots.sh`, `gate-cache-ram.sh`, `gate-prefill-fairness.sh`, `gate-prefill-duty.sh`,
`gate-server-text-reuse.sh`, `gate-prefill-progress.sh` and `test-server-component`.

**Status:** CARRIED. (If a conflict would require choosing upstream's preempt state machine *instead of* a
delivery full-stop rule, that is a Q3 stop-and-ask under this row.)

---

## Open questions to add as the climb discovers them

Append here with the next free `D4xx` number. Each row must name the exact question, the evidence, what a
fix would touch, and the maintainer's answer once given.
