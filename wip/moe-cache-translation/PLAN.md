# Plan: steps, oracles and the cut

Companion to [`README.md`](README.md).  Read [`DIAGNOSIS.md`](DIAGNOSIS.md) (why it aborts, and what is not yet
named) and [`OPTION-MAP.md`](OPTION-MAP.md) (what each option means) first: this file assumes them.

Nothing here starts before **P0** is answered.  The answer changes which blocks move, so a session that starts at
P2 without P0 is the one way to waste the ladder.

---

## P0: the decisions (the maintainer's, not a gate outcome) -- **now has the measurement it was missing**

`COEXISTENCE.md` answers the question P0 was really asking ("is the upstream cache even functional here, and what does
it cost?").  Measured on this box: upstream's engine works **only** with the delivery's arena off (370/51.7 t/s against
the delivery's 1133/117.5 and the pure-CPU 313/22.7), it **refuses `-sm tensor`** at context init, and with both
engines enabled the delivery's arena registers, fills and pins everything while serving **0-117** ops against 1234, for
a 3-14x loss.  So option **D (keep both, fix the crash)** legitimises the worst-measured state; **A** (translate) and
**B** (refuse) both have a basis; **C** (warn) needs those numbers in the WARN.  One attribution is still owed before C/D
could ship: why the collapse is 14x (the pool and the #323 relaxation are excluded; the per-op `moe_cache_enabled()`
gates remain).

## P0: the decisions (the maintainer's, not a gate outcome)

Five questions, in the order they unblock each other:

1. **The surface shape.**  Translate `--moe-cache-mib` to the delivery's arena (A), refuse the upstream cache
   options (B), warn and document only (C), or keep both surfaces and only fix the crash (D)?  The campaign's
   recommendation is **D first, then A for `--moe-cache-mib` and B for `--moe-cache-cpu-share`, with C's WARN kept
   for "both engines requested".**  Rationale: `--moe-cache-mib` has a true equivalent and an unambiguous intent;
   `--moe-cache-cpu-share` has none, so any mapping would be fiction.
2. **Does upstream's engine stay CLI-reachable** after a translation?  Today `--moe-cache-mib` is the only CLI path
   to it; the C API and `tests/test-llama-archs.cpp` reach it directly.  If it must stay reachable, a translation
   needs an explicit escape option (`--moe-cache-engine upstream`), which is a new option and therefore a decision
   in itself (`OPTION-MAP.md` §5 lists the three answers).
3. **One block or two for the crash fix.**  A readback-only fix is `0000`.  A semantic fix ("never offload an op
   whose routing is a host map's lookup") is `0000` + `0007` and a re-cut.  The second is the honest shape; the
   first is cheaper and makes the semantic half disappear.
4. **A `TODO.md` handle**, if the campaign is to be tracked there.  None has been filed: `AGENTS.md` makes that the
   maintainer's call, and an agent filing one instead of asking is how findings become churn.
5. **The issue's label.**  #494 carries `not-a-bug`: the *configuration* is unsupported, but the *abort* is the
   delivery's.  Relabel or leave, and record the answer.

Exit: the four answers in this file (a short "decided" block at the bottom), plus the mapping shape.

---

## P1: name the masking path (measurement only, no code) -- **DONE, 2026-12-13**

**Result: there is no masking early-out.  The CPU arm is never BUILT while the delivery's arena is enabled.**
Upstream's `get_cpu_map()` asks `ggml_backend_offload_op()` with a bare `MUL_MAT_ID` probe (no `src[0]`), and block
`0008`'s cache-band clause answers `true` for it.  With the arena off the same probe falls to the generic workload-size
rule (`get_op_batch_size(op) >= GGML_OP_OFFLOAD_MIN_BATCH`) and answers `false`, so the chain is built -- and the real
op, which carries its `src[0]` host-expert weight, is then offloaded at any width by the #323 clause.  That mismatch is
the defect.  It is reachable through `moe_cache_enabled() == false`: the supported `MOE_EXPERT_CACHE_MIB=0` arm, plus
an unparseable value such as `auto`, which `atoll` reads as `0`.

The evidence (graph counts, the temporary-instrumentation reading, the honoured `GGML_MOE_HOST_OFFLOAD=0` arm) is
[`DIAGNOSIS.md`](DIAGNOSIS.md) §3.4 and §4; open questions 1-4 close there.  Three consequences for the steps below:

* **The delivery's own CPU arm for a routed op is by WORKLOAD SIZE, not by expert.**  That is the generic
  `GGML_OP_OFFLOAD_MIN_BATCH` rule (default 32 rows); there is no per-expert CPU arm anywhere in the delivery.  The
  #323 relaxation is what removes the width gate for a host-expert routed op, and that is exactly why upstream's
  per-expert `--moe-cache-cpu-share` has no home here: it selects *which experts* the CPU computes, a decision the
  delivery does not make.  A mapping must not invent one (`OPTION-MAP.md` §3 stands: no equivalent).
* **P2's candidates are unchanged, their costs are not.**  The tolerant half (skip `id < 0`) is no longer protection
  for a foreign graph only: it fixes a **supported** configuration, so it is owed whatever P0 answers.  The semantic
  half has a named detector (the probe/real-op inconsistency) instead of a heuristic.
* **P4's `share1-on` arm is graded by upstream's census, not by text**: with the arena on the option must read
  `(0 on the CPU)` on every pass, and both share arms read one text (measured).

**The original method below is kept as the record of what was run.**

**Goal.**  Say exactly which delivery early-out consumes the input copy when the arena is active, so the "arena on"
cell of the 2x2 is explained rather than assumed.  Until this is answered, "with the cache on it is inert" is an
observation about one shape, not a property.

**Method.**  Re-run the two running arms of `DIAGNOSIS.md` §3.1 with the copy-path censuses on:

```bash
M=/llm/models/Qwen3.6/35B-A3B/Q4_K_M/Qwen3.6-35B-A3B-UD-Q4_K_M.gguf
BASE="-ngl 99 -m $M --cpu-moe --load-mode none --moe-cache-mib 5000 --moe-cache-cpu-share 1.0 \
      --ctx-size 8192 -p 'The capital of France is' -n 24 --seed 42 --temp 0 \
      --no-display-prompt --single-turn -lv 4"
GGML_SCHED_DEBUG=2 HIP_VISIBLE_DEVICES=0 ./build-rocm/bin/llama-cli $BASE          > /tmp/p1-arena-on.log 2>&1
GGML_SCHED_DEBUG=2 HIP_VISIBLE_DEVICES=0 MOE_EXPERT_CACHE_MIB=0 ./build-rocm/bin/llama-cli $BASE  # abort, control
```

Read from the first log: the `takeover=` / `expert access:` census, any `staged in-place:` line, any
`moe_cache_pass_view`/gather line, and the `GGML_SCHED_DEBUG=2` split listing (which backend each split landed on,
and whether the host table's input copy was staged or taken over).  Cross-check the second arm's split listing: it
must show the readback running for the same input.

**Also measured in P1** (open questions 2 and 4 of `DIAGNOSIS.md`): a shape where upstream's cache really fills
(`--moe-cache-mib 512`, a 32k-context prompt, `-n 200`), so "inert" is not an artefact of a cache that never filled;
and a re-scan for every `GET_ROWS` of a host `I32` map that can reach a routed op, to confirm `cpu_ids` is the only
foreign source of a negative id.

**Exit.**  One paragraph added to `DIAGNOSIS.md` §4 naming the path, with the log lines, plus the two answers above.
No delivery change.  **[DONE 2026-12-13]**: `DIAGNOSIS.md` §3.4 + §4, no delivery change, open questions 1-4 closed.

---

## P2: the crash (one block, or two)

**Goal.**  The reporter's shape runs, coherent, on both placements, with the CPU arm either honoured (semantic fix)
or clearly declined (tolerant fix), and a census that proves which.

Two candidates (`DIAGNOSIS.md` §5 has the constraints, `README.md` §4 the trade-offs):

* **Tolerant (`0000` only).**  The used-expert readback skips `id < 0` (the set to stage/upload is unaffected by an
  expert this arm does not own) and keeps the upper-bound assert (`id >= n_expert` is still a bug).  A pass whose ids
  are all negative stages nothing.  Census: count the negative ids skipped, per pass, at `-lv 4`. Kill switch:
  value-gated, e.g. `GGML_SCHED_IDS_NEGATIVE=0` restores the assert (a bisect arm, never a supported mode).
* **Semantic (`0000` + `0007`).**  `device_offload_op` answers "never offload" for a `MUL_MAT_ID` whose ids are a
  `GET_ROWS` of a host `I32` map (the layer's `cpu_map`), so upstream's CPU arm lands on the CPU as it intends, at
  every width.  The detector must be proven on the graph, not assumed (`DIAGNOSIS.md` §5); a "has a sibling" or
  "came from a host map" heuristic with no gate is a T-30 waiting to happen.

The campaign's position: ship **both**, semantic first, tolerant second, because the tolerant half is what protects a
graph the delivery did not build.

**Updated by P1 (2026-12-13).**  That premise is wrong in one respect: the graph is one the delivery's own default
rebuilds once its arena is off, so the tolerant half protects a **supported** configuration, not a foreign edge.  It
also cannot be a value-gated arm alone -- the negative id must be counted per table so the gate can prove the arm ran.
The semantic half's detector is now named: the bare probe and the real op must be answered by one predicate, because
the delivery's own CPU arm is a **workload-size** rule (`GGML_OP_OFFLOAD_MIN_BATCH`) and the #323 relaxation is the
only thing that overrides it for a host-expert routed op.  Both halves keep the P2 order; P0 picks which ships first.

**Files.**  `ggml/src/ggml-backend.cpp` (the readback), `ggml/src/ggml-cuda/ggml-cuda.cu` (the offload decision),
`ggml/include/ggml-backend.h` only if a census counter is added to an iface.  No change to `src/llama-moe-cache.cpp`
(upstream's engine is kept whole, D202).

**Oracle.**  In this order, on the failing shape and its controls:

1. The 2x2 of `DIAGNOSIS.md` §3.1: all four cells run, both placements, `--moe-cache-cpu-share 1.0` and `0.0`.
2. `test-backend-ops -o MUL_MAT_ID` (upstream's skipped-slot (`-1`) cases are in the matrix since HOP-11, and the
   delivery's own `mmvq-moe` guard was landed for them).  Green before and after; this is the kernel contract the
   host-side change must not contradict.
3. Same-seed greedy text: the cache-off arm against the same build with `--moe-cache-mib` removed, and (tolerant fix)
   against the pre-fix build where it ran at all.  Pins: `MOE_EXPERT_HEATMAP=load`, `ROCBLAS_USE_HIPBLASLT=0` on
   fresh-process comparisons, no `-lv` on a text arm.
4. The census: the negative-id count is `> 0` on the fix arm and `0` on the `cpu-share 0` control (the non-vacuity).
5. `scripts/check-gpu-faults.sh` over the run window (a skipped slot that is mis-indexed is a fault, not a value
   error).

**Second arch.**  gfx1100 if the reporter can run the fix's arm, never as a precondition: the diagnosis already has
their log and this box's gfx1201 abort.

**Exit.**  The 2x2 green on both placements, the op matrix green, one text per arm, the census proving the arm
existed, and the block(s) recorded.

---

## P3: the surface (per P0's answer)

### If A (translate `--moe-cache-mib`)

`common/arg.cpp` (block `0017`): the option sets the delivery's arena instead of `params.moe_cache_size`, with
`OPTION-MAP.md` §4's precedence rules (explicit `MOE_EXPERT_CACHE_MIB` wins; `=0` is a request for off and is never
overridden; `--moe-cache-mib 0` is "no request"; both env spellings handled).  Its help text must say "the delivery's
per-device arena; the value is applied per device (upstream split a total across devices)" and name
`MOE_EXPERT_CACHE_MIB`.  If P0 chose to keep upstream's engine reachable, the escape option is added here too.

### If B (refuse `--moe-cache-cpu-share`, and optionally `--moe-cache-mib`)

The message must contain: what the option does upstream, that this delivery has no such arm, and the two real arms
(`MOE_EXPERT_CACHE_MIB` unset/`auto`, and `MOE_EXPERT_CACHE_MIB=0`), and it must fire only for `> 0` (never for the
default).  A refusal is a runtime policy that replaces an upstream one, so `scripts/check-offline-tests.sh` (gate 49)
is owed, and `test-arg-parser` must stay green.

### If C (warn only)

A WARN (not INFO) when both engines are requested, naming which one is serving: the delivery's census reads
`tables=0` in that state, so the WARN has a fact to print.  Plus the `ENVIRONMENT.md` rows (already drafted at r501).

**Owed for any of the three:** `scripts/check-gen-docs.sh` (the three generated docs, folded into the last official
block that touches `common/arg.cpp`, never `0300`), `scripts/check-offline-tests.sh`, and `scripts/validate-set.sh`
at the cut.

---

## P4: the gate (`scripts/gate-moe-cache-cli.sh`)

The oracle for everything above, in the delivery's gate style: it prints its arms, refuses to pass vacuously, and
has a negative control.

| arm | shape | criterion |
|---|---|---|
| `default` | no upstream options, `--cpu-moe`, arena `auto` | the delivery's census shows `tables>0`; one text hash; the arena line prints |
| `mib` | `--moe-cache-mib 1024` | per P0: either the arena takes 1024 and the delivery's census shows tables (translated), or the run refuses with the two-arm message; the arm must print WHICH engine claimed the tables |
| `share0` | `--moe-cache-cpu-share 0` (with and without `--moe-cache-mib`) | identical to `default`: the option is a no-op |
| `share1-off` | `MOE_EXPERT_CACHE_MIB=0 --moe-cache-mib 1024 --moe-cache-cpu-share 1.0`, `--cpu-moe` **and** `-ncmoe N` | no abort; runs; coherent; the negative-id census `> 0` (tolerant fix) or the CPU arm's census (semantic fix) |
| `share1-on` | the same with the arena `auto` | no abort; text agrees with `share1-off` where the option is inert, or the divergence is the documented one (P1's finding) |
| `control-neg` | the **pre-fix** build on `share1-off` | must FAIL (the assert).  Without this arm the gate is vacuous, exactly like `gate-cublas-residency.sh`'s pre-r496 control |
| `text` | every running arm | one greedy text, no `-lv`, pinned heat prior and no hipBLASLt lottery across fresh processes |

Also stated in the gate's header: this class cannot be graded by text alone (the option is inert when the engine
masks it), so the census lines are the oracle and the text is the regression guard.

---

## P5: docs

* `ENVIRONMENT.md` §1.2: the `--moe-cache-mib` row (amended at r501) and the `--moe-cache-cpu-share` row (new
  at r501); adjust the wording to P0's answer.
* `DIAGNOSTIC.md` §1.2: the pointer (drafted at r501); add the new switch (`GGML_SCHED_IDS_NEGATIVE`) if the
  tolerant half lands, in both files at the shared section number.
* `patches/README.md`: the note for each block touched (`0000`, `0007`/`0008`, `0017`), with the census and the
  measurement record.
* `README.md` and `COMMUNITY-CONFIG.md`: point at the arena as the cache to use ("the MoE cache is
  `MOE_EXPERT_CACHE_MIB`; `--moe-cache-mib` is upstream's engine and is not recommended").  **Do not bundle the
  `COMMUNITY-CONFIG.md` stale-`MOE_EXPERT_CACHE_DEVMAP` finding** into this change (`DEVMAP` is deleted and ignored
  since r40, and the tables were measured while it was real): it is a separate decision.
* `WORKLOG.md`: the day's entry on the branch that cuts it, and the index row when the day rolls over.

---

## P6: the cut and the record

1. The code lands on the fork's working chain (`~/llama.cpp`), built and gated there.
2. The blocks touched are re-cut through `scripts/apply-all.sh` + `scripts/make-patches.sh` from a canonical chain at
   `release.json.base`; `scripts/make-release.sh` derives `.tip`/`.tree` (never hand-typed).
3. `scripts/check-rung-file-sets.py` per rung, then the whole set (a re-cut may not drop a file, define or option).
4. `scripts/validate-set.sh`; then the release ladder in `MANIFESTS.md` (`gate-host-pool.sh`,
   `gate-prefill-logits.sh` on the host-expert shape, `gate-moe-residency-repro.sh` because residency selects the
   kernel set, the coherence arms and `check-shlib-symbols.sh`).
5. `WORKLOG.md`, `patches/README.md`, `ENVIRONMENT.md`/`DIAGNOSTIC.md`, the campaign row in `wip/CAMPAIGNS.md`
   (this directory is deleted when the campaign is promoted, closed or refuted, per the no-stub rule), and the issue
   #494 reply.
6. Revisions: the delivery track is `previous release + 1` at the release; this campaign's own work uses the
   parallel `rNN-wip` track and never consumes a delivery number.

---

## Risk register

| risk | why it bites | mitigation |
|---|---|---|
| translating silently reinterprets the option | total-vs-per-device and slot-map-vs-arena are different promises | the per-device wording in `--help`, the load-time line, and `ENVIRONMENT.md`; the gate's `mib` arm prints which engine claimed |
| the refusal breaks a working script | someone runs `--moe-cache-mib` today | fire only on the combination, print the replacement; consider a one-release WARN before a hard refusal (P0) |
| tolerating `id < 0` hides a real out-of-range id | the readback is the only host-side range check | keep the upper bound an assert; census the skipped count; `test-backend-ops -o MUL_MAT_ID` on both sides |
| the semantic fix regresses the #323 win | the relaxation was landed for 17..31-token prompts (2.2 -> 102.5 t/s) | the decline must be specific (a host-map routing source), and the gate must include that short-prompt shape |
| "arena on is inert" is really "not reached on this shape" | the masking path is unnamed until P1 | P1 before code; the filling-shape arm; the `share1-on` gate arm |
| two blocks and a re-cut | file-set/closure bookkeeping | `check-rung-file-sets.py --rung`, then the whole set; a deliberate retirement goes in `patches/FILE-SET-RETIREMENTS.tsv` |
| the op matrix's `-1` cases are WDDM/graphs sensitive | HOP-11 recorded `1504-1506/1506` with capture arms failing (#453) | run with `GGML_CUDA_DISABLE_VERIFY_GRAPHS=1` as the direct arm and record the capture arm as reported, not as a pass |

---

## Definition of done

* P0's answers are recorded here, and the surface decision is implemented and documented.
* The reporter's shape runs on the delivery's engine and, per P0, either runs or refuses cleanly on upstream's.
* The gate exists, prints its arms, passes on the fixed tree and **fails on the pre-fix build**.
* The op matrix, the text arms, the censuses and the release ladder are recorded against a tree in the WORKLOG.
* The issue is answered with what shipped, and the campaign record is closed out (archived or promoted) rather than
  left as a stub.
* If the campaign is refuted (e.g. P0 answers C and the crash fix is accepted as the whole of it), the record says
  so in one line and moves to `archive/work/moe-cache-translation/`.

---

## Status

| step | state |
|---|---|
| P0 | **DECIDED 2026-12-13** (the maintainer): the delivery's engine is the only supported one, upstream's is dormant with no CLI path, `--moe-cache-mib` translated as a split-proportional total, `--moe-cache-cpu-share` ignored with a WARN, no `TODO` handle, no outstanding items |
| P1 | **done 2026-12-13**: the CPU arm is not built while the arena is enabled; the probe/real-op inconsistency is the
           defect; open questions 1-4 closed (`DIAGNOSIS.md` §3.4, §4, §6) |
| P1b | **done 2026-12-13**: [`COEXISTENCE.md`](COEXISTENCE.md) -- functional only with the arena off, tensor splits
            refused, both-on costs 3-14x with the delivery's cache inert; the 14x attribution is owed |
| P2 | not started -- owed whatever P0 answers (the crash is on a supported configuration) |
| P3 | **decided**; implementation merged into P2's step list above (P3 and P2 are one change now) |
| P4 | not started (specified above) |
| P5 | partially drafted at r501 (`ENVIRONMENT.md` §1.2 rows, `DIAGNOSTIC.md` §1.2 pointer, `WORKLOG.md` 261212.025) |
| P6 | not started |

---

## P0 -- DECIDED (2026-12-13, the maintainer)

The direction, in substance (not a quotation):

1. **This delivery's MoE cache is the only supported engine**, because it predates upstream's and is the part of the
   delivery that is validated here.  Running both is not a supported mode; when the patches are applied, upstream's
   `llama_moe_cache` must be **dormant at all times**, with no viable run-time path to it from a delivery run.  It stays
   compiled and present (the C API and `tests/test-llama-archs.cpp` keep driving it), which is what makes it dormant
   rather than dead code.
2. **`--moe-cache-mib N` is translated into this delivery's cache, not refused.**  It is a **total**, divided across the
   devices that actually hold host-expert cache in proportion to the tensor split, because users arrive with upstream's
   option and this delivery's cache is what they want.  A **warning** says that the option sizes the delivery's cache.
   `0` means the cache disabled, as it does upstream (`MOE_EXPERT_CACHE_MIB=0`).  An explicit `MOE_EXPERT_CACHE_MIB`
   (per device) wins, with a warning that the environment overrode the command line.
3. **`--moe-cache-cpu-share F` is accepted and ignored**, with a **warning** for any value above `0` that says it has no
   effect here and names `GGML_OP_OFFLOAD_MIN_BATCH` (printing its current value) as the supported way to choose how much
   routed work the CPU does.  That is the delivery's real CPU/GPU cut: by workload size, per device.
4. **`GGML_OP_OFFLOAD_MIN_BATCH` is therefore a documented knob**, because the delivery now points users at it
   (`ENVIRONMENT.md` §2, tuning; cross-referenced from `DIAGNOSTIC.md` §2's `GGML_MOE_HOST_OFFLOAD` row).
5. **No `TODO.md` handle**: the campaign's definition of done is *no outstanding item*.  Anything that would have to be
   filed is fixed in this campaign or is not owed at all.  The owed **14x attribution is dropped with the state it
   described**: with upstream's engine dormant from the command line, the "both engines on" run no longer exists.
6. **The `-1` readback defence still lands** (`0000`): the C API keeps the engine reachable for an embedder, so a graph
   can still carry `-1`.  That is deliberate framing, not a foreign-graph excuse.
7. **Issue #494 is answered after the campaign completes**, with the policy and the compatibility direction, and the
   `not-a-bug` label revisited at the same time.  Draft: [`ISSUE-494-REPLY.md`](ISSUE-494-REPLY.md).

**Defaults taken from P1/P1b's proposals, none of them objected to, and each cheap to change if wrong:** the parse-time
WARN plus a translation-time `-lv 4` line (because `llama-cli` runs at ERROR and would not show a WARN emitted after
arg parsing); the below-floor ABORT with per-device shares and the minimum total in the message; a share weighting by
each device's host-expert bytes (`-sm tensor`'s per-device population to be verified in code, with "devices that own
routed ops" as the fallback); and the equal treatment of `--moe-cache-mib 0` as the disable mapping.

### The implementation shape (P2/P3 merged, in this order)

1. **`0017` (`common/arg.cpp` + generated docs).**  `--moe-cache-mib` stops setting `params.moe_cache_size`; it records a
   *total* (a new `common_params` field) and emits the parse-time WARN.  `--moe-cache-cpu-share` forces `0` and emits
   the ignore-WARN (`> 0` only) naming `GGML_OP_OFFLOAD_MIN_BATCH` and its current value.  Same for both env spellings.
   Regenerate `tools/*/README.md` (`scripts/check-gen-docs.sh`), which is why this is the last official block that
   touches `arg.cpp`.
2. **`0012` (the arena's sizing path).**  Accept the total, divide it by the split's host-expert bytes per device, abort
   below 2048 MiB/device with the numbers, and print the translation line.  **Do not** change
   `MOE_EXPERT_CACHE_MIB`'s per-device semantics.  The `--fit` estimate (`common/fit.cpp`) must see the same number, or
   the margin and the arena disagree.
3. **`0000` (the readback).**  Skip `id < 0` for the used-expert set, keep the upper-bound assert, count the skips per
   table at `-lv 4`, and give it a value-gated bisect arm (restores the assert).
4. **`scripts/gate-moe-cache-cli.sh`** with arms: `default`; `mib` (translated, WARN + `tables>0`, arena takes the
   per-device shares); `mib0` (cache off, no abort); `mib-env`; `mib-both` (env wins + WARN); `share0` (no WARN);
   `share1` (WARN names `GGML_OP_OFFLOAD_MIN_BATCH` and prints the value, text identical to `default`); `tensor`
   (`-sm tensor` with `--moe-cache-mib`, must now work); and `control-neg`, the **pre-fix** build on the reporter's shape,
   which must FAIL.
5. **Docs**: `ENVIRONMENT.md` §1.2 rows rewritten to the decided meaning, §2 gains `GGML_OP_OFFLOAD_MIN_BATCH`; the
   `DIAGNOSTIC.md` cross-reference; `patches/README.md` notes for `0017`/`0012`/`0000`; `README.md` and
   `COMMUNITY-CONFIG.md` point at the arena; the campaign row; `WORKLOG.md`.
6. **The cut**: re-cut the three blocks through `apply-all.sh` + `make-patches.sh`, `make-release.sh` (derived
   `.tip`/`.tree`), `check-rung-file-sets.py` per rung, `validate-set.sh`, then the release ladder.  **Ask the maintainer
   before the re-cut lands** (block amendments are theirs).
7. **Then** post [`ISSUE-494-REPLY.md`](ISSUE-494-REPLY.md).
